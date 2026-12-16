//! Engine-agnostic NLI scoring harness shared by every inference engine (ORT, burn/wgpu).
//!
//! The only engine-specific step is the raw transformer forward pass, expressed as the
//! [`RawForward`] trait: given a padded batch of token rows, return the raw 3-way logits. Everything
//! else — premise windowing, pair tokenization, token-budget batching, softmax, the `entail_index`
//! pick, and the per-hypothesis MAX-pool — lives here and is driven by the same code for every
//! engine, so two engines pointed at the same model cannot diverge in anything but the forward
//! itself. This is what makes cross-engine parity hold by construction (spec §2.1/§4).

use tokenizers::Tokenizer;

/// Fallback max sequence length (tokens) used for premise windowing when the model/tokenizer don't
/// expose one. BERT-family NLI models are near-universally trained at 512.
pub const DEFAULT_MAX_SEQ_LEN: usize = 512;

/// Default per-batch token budget for the batched planner (`plan_batches`): a batch is filled
/// greedily while `rows_in_batch * max_len_in_batch <= NLI_BATCH_TOKENS`. Overridable via
/// `GLOSSA_NLI_BATCH_TOKENS` (see [`parse_batch_budget_tokens`]).
///
/// Default = one max-length row per batch, i.e. effectively sequential — deliberate for the CPU
/// execution provider (a bigger tensor is a net loss on CPU; the k-fold win is a GPU property).
/// Raise the env var (e.g. `16384`) for a GPU build. The batching path is parity-tested at any
/// budget; only the default is tuned to not regress CPU.
pub const NLI_BATCH_TOKENS: usize = DEFAULT_MAX_SEQ_LEN;

/// Hard cap on rows per batch, independent of the token budget (guards against pathologically many
/// short rows building one huge batch).
pub const NLI_BATCH_MAX_ROWS: usize = 64;

/// A process-global load-once cache with a per-key BUILD lock.
///
/// The naive shape — check the map, drop the lock, build, re-lock, `or_insert` — leaves everyone
/// sharing one instance, but two threads that miss together both build a full model and one result
/// is thrown away. For these engines that is two sets of weights and two GPU sessions transiently
/// live, which on a card already shared with an LLM is the spike that fails. Holding the map's lock
/// across the build would instead serialize loads of DIFFERENT models, which is worse.
///
/// So: a second map of per-key mutexes. A thread that misses takes its key's build lock, re-checks
/// the cache (whoever held the lock before it may have just filled the entry), and only then
/// builds. Threads wanting other keys are unaffected.
///
/// `build` must do everything that has to happen BEFORE an entry becomes visible — including
/// validating it. Publishing first and checking afterwards leaves a failed entry for the next
/// caller to hit, which is a defect this cache exists partly to prevent.
pub struct LoadOnce<K, V> {
    entries: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<K, std::sync::Arc<V>>>>,
    builds: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<K, std::sync::Arc<std::sync::Mutex<()>>>>,
    >,
}

impl<K: std::hash::Hash + Eq + Clone, V> LoadOnce<K, V> {
    pub const fn new() -> Self {
        Self {
            entries: std::sync::OnceLock::new(),
            builds: std::sync::OnceLock::new(),
        }
    }

    /// The cached value for `key`, building it with `build` if absent. `what` names the cache in
    /// the message a poisoned mutex produces.
    pub fn get_or_try_init<F>(
        &self,
        key: K,
        what: &str,
        build: F,
    ) -> anyhow::Result<std::sync::Arc<V>>
    where
        F: FnOnce() -> anyhow::Result<std::sync::Arc<V>>,
    {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};
        let entries = self.entries.get_or_init(|| Mutex::new(HashMap::new()));
        let poisoned = || anyhow::anyhow!("{what} cache mutex poisoned");

        if let Some(v) = entries.lock().map_err(|_| poisoned())?.get(&key) {
            return Ok(Arc::clone(v));
        }

        let build_lock = {
            let builds = self.builds.get_or_init(|| Mutex::new(HashMap::new()));
            let mut guard = builds.lock().map_err(|_| poisoned())?;
            Arc::clone(
                guard
                    .entry(key.clone())
                    .or_insert_with(|| Arc::new(Mutex::new(()))),
            )
        };
        let _building = build_lock.lock().map_err(|_| poisoned())?;

        if let Some(v) = entries.lock().map_err(|_| poisoned())?.get(&key) {
            return Ok(Arc::clone(v));
        }

        let built = build()?;
        entries
            .lock()
            .map_err(|_| poisoned())?
            .insert(key, Arc::clone(&built));
        Ok(built)
    }
}

impl<K: std::hash::Hash + Eq + Clone, V> Default for LoadOnce<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

/// The largest batch budget the planner can actually spend: [`NLI_BATCH_MAX_ROWS`] full-length
/// rows. A configured budget above this is silently equivalent to it, so a caller announces the
/// clamp rather than leave an operator believing a number that does nothing.
pub const MAX_USEFUL_BATCH_TOKENS: usize = NLI_BATCH_MAX_ROWS * DEFAULT_MAX_SEQ_LEN;

/// `Some(effective)` when a configured budget exceeds what the planner can spend, `None` when it
/// is within range. Pure, so the arithmetic is checked without a device.
pub fn budget_beyond_planner(batch_tokens: Option<usize>) -> Option<usize> {
    batch_tokens
        .filter(|&n| n > MAX_USEFUL_BATCH_TOKENS)
        .map(|_| MAX_USEFUL_BATCH_TOKENS)
}

/// ONNX Runtime intra-op threads per session.
///
/// One is what has always shipped, and it is a policy in both directions: a single-threaded
/// session cannot saturate a machine and cannot use one either. The value that is actually right
/// has never been measured against anything, so this preserves today's behaviour and exists to be
/// turned by someone who has measured. Note the two in-process engines each take their own, and
/// two counts oversubscribe the same cores additively.
pub const DEFAULT_INTRA_THREADS: usize = 1;

/// Read the `GLOSSA_NLI_BATCH_TOKENS` override, falling back to [`NLI_BATCH_TOKENS`] when unset,
/// unparsable, or zero.
pub fn parse_batch_budget_tokens() -> usize {
    std::env::var("GLOSSA_NLI_BATCH_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(NLI_BATCH_TOKENS)
}

/// The raw transformer forward — the ONLY engine-specific step. Given a padded batch of `n` rows,
/// each `seq` tokens long (row-major flat arrays of length `n * seq`; padded positions carry
/// `attention_mask == 0`), return the raw 3-way NLI logits, row-major, length `n * 3`. No softmax:
/// the harness owns softmax and the `entail_index` pick. Fail-open: return `Err`, never panic.
pub trait RawForward {
    fn forward_logits(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
        token_type_ids: &[i64],
        n: usize,
        seq: usize,
    ) -> anyhow::Result<Vec<f32>>;
}

/// One `(window, hypothesis)` row queued for batched execution, tagged with the index of the
/// hypothesis it belongs to (for the MAX-pool in [`entail`]).
pub struct Row {
    pub hyp_idx: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
}

/// P(entail) of each hypothesis against `premise`, one `f32` in `[0, 1]` per hypothesis, using
/// `fwd` for the raw forward. Builds every `(window, hypothesis)` row, plans them into
/// token-budgeted batches, runs each batch through `fwd`, softmaxes, picks `entail_index`, and
/// MAX-pools per hypothesis. Engine-agnostic: ORT and burn share this exact code.
pub fn entail(
    fwd: &dyn RawForward,
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    batch_budget_tokens: usize,
    entail_index: usize,
    premise: &str,
    hypotheses: &[&str],
) -> anyhow::Result<Vec<f32>> {
    if hypotheses.is_empty() {
        return Ok(Vec::new());
    }
    if entail_index >= 3 {
        anyhow::bail!("entail_index {entail_index} out of range for 3-way NLI logits");
    }

    let mut rows: Vec<Row> = Vec::new();
    for (hyp_idx, hypothesis) in hypotheses.iter().enumerate() {
        let windows = premise_windows(tokenizer, max_seq_len, premise, hypothesis)?;
        for window in &windows {
            let (input_ids, attention_mask, token_type_ids) =
                encode_row(tokenizer, max_seq_len, window, hypothesis)?;
            rows.push(Row {
                hyp_idx,
                input_ids,
                attention_mask,
                token_type_ids,
            });
        }
    }

    let mut out = vec![0.0f32; hypotheses.len()];
    if rows.is_empty() {
        return Ok(out);
    }

    let lens: Vec<usize> = rows.iter().map(|r| r.input_ids.len()).collect();
    let batches = plan_batches(&lens, batch_budget_tokens, NLI_BATCH_MAX_ROWS);
    for batch in &batches {
        let scores = run_batch(fwd, &rows, batch, entail_index)?;
        for (&row_idx, &score) in batch.iter().zip(scores.iter()) {
            let hyp_idx = rows[row_idx].hyp_idx;
            if score > out[hyp_idx] {
                out[hyp_idx] = score;
            }
        }
    }
    Ok(out)
}

/// Pad one batch of `rows` (referenced by index) to the batch's max length, run it through `fwd`,
/// softmax each row's logits, and return the `entail_index` probability per row (in `batch` order).
/// Padding fills all three tensors with `0`; the zeroed `attention_mask` masks padded positions out
/// of self-attention, so the pad filler never reaches the logits.
pub fn run_batch(
    fwd: &dyn RawForward,
    rows: &[Row],
    batch: &[usize],
    entail_index: usize,
) -> anyhow::Result<Vec<f32>> {
    let n = batch.len();
    let seq = batch
        .iter()
        .map(|&i| rows[i].input_ids.len())
        .max()
        .unwrap_or(0);

    let mut input_ids = vec![0i64; n * seq];
    let mut attention_mask = vec![0i64; n * seq];
    let mut token_type_ids = vec![0i64; n * seq];
    for (row_pos, &row_idx) in batch.iter().enumerate() {
        let row = &rows[row_idx];
        let offset = row_pos * seq;
        let len = row.input_ids.len();
        input_ids[offset..offset + len].copy_from_slice(&row.input_ids);
        attention_mask[offset..offset + len].copy_from_slice(&row.attention_mask);
        token_type_ids[offset..offset + len].copy_from_slice(&row.token_type_ids);
    }

    let logits = fwd.forward_logits(&input_ids, &attention_mask, &token_type_ids, n, seq)?;
    if logits.len() != n * 3 {
        anyhow::bail!(
            "expected {} = {n} row(s) * 3-way NLI logits, got {} value(s) from the forward",
            n * 3,
            logits.len()
        );
    }

    let mut scores = Vec::with_capacity(n);
    for k in 0..n {
        let probs = softmax3([logits[k * 3], logits[k * 3 + 1], logits[k * 3 + 2]]);
        scores.push(probs[entail_index]);
    }
    Ok(scores)
}

/// The raw cross-encoder forward for reranking — the ONLY engine-specific step. Given a padded
/// batch of `n` (query, passage) pair rows, each `seq` tokens long (row-major flat arrays of
/// length `n * seq`; padded positions carry `attention_mask == 0`), return one raw relevance
/// logit per row, length `n`. No `token_type_ids`: XLM-R-family cross-encoders take two inputs
/// only and feed a zero segment internally. Fail-open: return `Err`, never panic.
pub trait RerankForward {
    fn forward_logits(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
        n: usize,
        seq: usize,
    ) -> anyhow::Result<Vec<f32>>;
}

/// One relevance score per passage (higher = more relevant), in the same order as `passages`,
/// using `fwd` for the raw forward. Tokenizes each `(query, passage)` pair — the caller's tokenizer
/// performs the real longest-first truncation to `max_seq_len` (so the query survives), identical
/// across engines; the `ids.truncate(max_seq_len)` below is a defensive clamp, not the primary
/// truncation. Plans the rows into token-budgeted batches via the shared [`plan_batches`], pads each
/// batch, runs `fwd`, and concats the scores back into input order. Engine-agnostic: ORT and burn
/// share this exact code.
pub fn rerank(
    fwd: &impl RerankForward,
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    batch_budget_tokens: usize,
    query: &str,
    passages: &[&str],
) -> anyhow::Result<Vec<f32>> {
    if passages.is_empty() {
        return Ok(Vec::new());
    }

    // One row per (query, window) pair, tagged with the passage it belongs to — the same shape
    // `entail` uses for hypotheses. A passage that already fits yields exactly one window, so a
    // corpus of short passages costs precisely what it did before windowing.
    let mut owner: Vec<usize> = Vec::new();
    let mut rows: Vec<Vec<i64>> = Vec::new();
    for (passage_idx, &passage) in passages.iter().enumerate() {
        for window in premise_windows(tokenizer, max_seq_len, passage, query)? {
            let encoding = tokenizer
                .encode((query, window), true)
                .map_err(|e| anyhow::anyhow!("rerank tokenize: {e}"))?;
            let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
            ids.truncate(max_seq_len);
            owner.push(passage_idx);
            rows.push(ids);
        }
    }

    let lens: Vec<usize> = rows.iter().map(|r| r.len()).collect();
    // NEG_INFINITY, not 0.0: these are logits and an irrelevant passage scores around -11, so a
    // zero-initialised pool would report 0.0 for everything merely irrelevant and invent a tie at
    // the top of the list. Every passage contributes at least one window, so no sentinel survives.
    let mut scores = vec![f32::NEG_INFINITY; passages.len()];
    for batch in plan_batches(&lens, batch_budget_tokens, NLI_BATCH_MAX_ROWS) {
        let seq = batch.iter().map(|&i| rows[i].len()).max().unwrap_or(0);
        let n = batch.len();
        let mut ids = vec![0i64; n * seq];
        let mut mask = vec![0i64; n * seq];
        for (row_pos, &row_idx) in batch.iter().enumerate() {
            let offset = row_pos * seq;
            let row = &rows[row_idx];
            for (t, &v) in row.iter().enumerate() {
                ids[offset + t] = v;
                mask[offset + t] = 1;
            }
        }
        let out = fwd.forward_logits(&ids, &mask, n, seq)?;
        if out.len() != n {
            anyhow::bail!("rerank forward returned {} scores, expected {n}", out.len());
        }
        for (row_pos, &row_idx) in batch.iter().enumerate() {
            let passage_idx = owner[row_idx];
            if out[row_pos] > scores[passage_idx] {
                scores[passage_idx] = out[row_pos];
            }
        }
    }
    Ok(scores)
}

/// Split `premise` into overlapping token windows so each `(window, hypothesis)` pair fits within
/// `max_seq_len`. Returns the whole premise as a single window when it already fits.
pub fn premise_windows<'p>(
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    premise: &'p str,
    hypothesis: &str,
) -> anyhow::Result<Vec<&'p str>> {
    let hyp_len = tokenizer
        .encode(hypothesis, false)
        .map_err(|e| anyhow::anyhow!("hypothesis tokenize: {e}"))?
        .get_ids()
        .len();

    // Probe the pair post-processor's special-token overhead without guessing token names — works
    // whether the export is BERT-style (`[CLS] A [SEP] B [SEP]`) or RoBERTa-style.
    let probe_len = tokenizer
        .encode(("", hypothesis), true)
        .map_err(|e| anyhow::anyhow!("pair-overhead probe tokenize: {e}"))?
        .get_ids()
        .len();
    let overhead = probe_len.saturating_sub(hyp_len);

    let budget = max_seq_len.saturating_sub(hyp_len).saturating_sub(overhead);
    if budget == 0 {
        anyhow::bail!(
            "hypothesis ({hyp_len} tokens) + special tokens ({overhead}) already fill \
             max_seq_len ({max_seq_len}); no room for any premise window"
        );
    }

    let premise_enc = tokenizer
        .encode(premise, false)
        .map_err(|e| anyhow::anyhow!("premise tokenize: {e}"))?;
    let ids = premise_enc.get_ids();
    if ids.is_empty() || ids.len() <= budget {
        return Ok(vec![premise]);
    }

    // Overlapping windows, stride ~75% of budget, so a fact near a window boundary is still fully
    // inside at least one window.
    let offsets = premise_enc.get_offsets();
    let stride = (budget * 3 / 4).max(1);
    let mut windows = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + budget).min(ids.len());
        let byte_start = offsets[start].0;
        let byte_end = offsets[end - 1].1;
        let safe_start = floor_char_boundary(premise, byte_start);
        let safe_end = floor_char_boundary(premise, byte_end);
        if safe_start < safe_end {
            if let Some(window) = premise.get(safe_start..safe_end) {
                windows.push(window);
            }
        }
        if end == ids.len() {
            break;
        }
        start += stride;
    }
    Ok(windows)
}

/// Tokenize `(window_text, hypothesis)` as a pair and return `(input_ids, attention_mask,
/// token_type_ids)`, defensively truncated to `max_seq_len`.
pub fn encode_row(
    tokenizer: &Tokenizer,
    max_seq_len: usize,
    window_text: &str,
    hypothesis: &str,
) -> anyhow::Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
    let encoding = tokenizer
        .encode((window_text, hypothesis), true)
        .map_err(|e| anyhow::anyhow!("pair tokenize: {e}"))?;

    let mut input_ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
    let mut attention_mask: Vec<i64> = encoding
        .get_attention_mask()
        .iter()
        .map(|&x| x as i64)
        .collect();
    let mut token_type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&x| x as i64).collect();

    if input_ids.len() > max_seq_len {
        input_ids.truncate(max_seq_len);
        attention_mask.truncate(max_seq_len);
        token_type_ids.truncate(max_seq_len);
    }
    Ok((input_ids, attention_mask, token_type_ids))
}

/// Partition row indices `0..lens.len()` into batches by a token budget, minimizing padding. Rows
/// are visited in ascending length order and greedily added while
/// `(rows_in_batch + 1) * max_len <= budget_tokens` and under `max_rows`; a row longer than the
/// budget gets its own over-budget batch. Every index appears in exactly one batch. Pure.
pub fn plan_batches(lens: &[usize], budget_tokens: usize, max_rows: usize) -> Vec<Vec<usize>> {
    if lens.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..lens.len()).collect();
    order.sort_by_key(|&i| lens[i]);

    let mut batches = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_max_len = 0usize;

    for idx in order {
        let len = lens[idx];
        let candidate_max = cur_max_len.max(len);
        let fits = !cur.is_empty()
            && (cur.len() + 1) * candidate_max <= budget_tokens
            && cur.len() < max_rows;
        if fits {
            cur.push(idx);
            cur_max_len = candidate_max;
        } else {
            if !cur.is_empty() {
                batches.push(std::mem::take(&mut cur));
            }
            cur.push(idx);
            cur_max_len = len;
        }
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

/// Round `idx` down to the nearest UTF-8 char boundary of `s` (clamped to `s.len()`).
pub fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Numerically stable softmax over exactly 3 logits.
pub fn softmax3(logits: [f32; 3]) -> [f32; 3] {
    let max = logits[0].max(logits[1]).max(logits[2]);
    let exps = [
        (logits[0] - max).exp(),
        (logits[1] - max).exp(),
        (logits[2] - max).exp(),
    ];
    let sum: f32 = exps.iter().sum();
    [exps[0] / sum, exps[1] / sum, exps[2] / sum]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The point of the per-key build lock: two threads missing together must BUILD once, not
    /// merely end up sharing once. Counting builds is the only way to see the difference — both
    /// designs return the same instance, and only one of them loads the weights twice.
    #[test]
    fn concurrent_misses_build_once_per_key() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        static CACHE: LoadOnce<&'static str, usize> = LoadOnce::new();
        let builds = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Barrier::new(4));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let builds = Arc::clone(&builds);
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || {
                    gate.wait(); // maximise the overlap
                    CACHE
                        .get_or_try_init("k", "test", || {
                            builds.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(30));
                            Ok(Arc::new(7usize))
                        })
                        .unwrap()
                })
            })
            .collect();

        let got: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(builds.load(Ordering::SeqCst), 1, "built more than once");
        for v in &got {
            assert!(Arc::ptr_eq(v, &got[0]), "every caller gets one instance");
            assert_eq!(**v, 7);
        }
    }

    /// A failed build must leave nothing behind: the next caller has to try again, not inherit an
    /// entry that never validated.
    #[test]
    fn a_failed_build_is_not_cached() {
        static CACHE: LoadOnce<&'static str, usize> = LoadOnce::new();
        assert!(CACHE
            .get_or_try_init("bad", "test", || anyhow::bail!("nope"))
            .is_err());
        assert!(CACHE
            .get_or_try_init("bad", "test", || anyhow::bail!("still nope"))
            .is_err());
        let ok = CACHE
            .get_or_try_init("bad", "test", || Ok(std::sync::Arc::new(1usize)))
            .expect("a later good build succeeds");
        assert_eq!(*ok, 1);
    }

    /// A budget above what the planner can spend is not an error, but it is not the number the
    /// operator wrote either — the caller announces the effective value, and this pins when.
    #[test]
    fn a_budget_beyond_the_planner_reports_its_effective_value() {
        assert_eq!(budget_beyond_planner(None), None);
        assert_eq!(budget_beyond_planner(Some(4096)), None, "well inside range");
        assert_eq!(
            budget_beyond_planner(Some(MAX_USEFUL_BATCH_TOKENS)),
            None,
            "exactly the maximum is not beyond it"
        );
        assert_eq!(
            budget_beyond_planner(Some(MAX_USEFUL_BATCH_TOKENS + 1)),
            Some(MAX_USEFUL_BATCH_TOKENS)
        );
    }

    #[test]
    fn plan_batches_covers_every_index_exactly_once() {
        let lens = [10, 5000, 3, 100, 8000, 1, 50, 6000];
        let batches = plan_batches(&lens, 8192, 64);
        let mut seen = vec![false; lens.len()];
        for batch in &batches {
            for &idx in batch {
                assert!(!seen[idx], "index {idx} appeared in more than one batch");
                seen[idx] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "not every index was covered: {seen:?}"
        );
    }

    #[test]
    fn plan_batches_respects_budget_except_a_lone_overbudget_row() {
        let lens = [100, 200, 300, 9000, 50];
        let budget = 1000;
        let batches = plan_batches(&lens, budget, 64);
        for batch in &batches {
            let max_len = batch.iter().map(|&i| lens[i]).max().unwrap();
            let total = batch.len() * max_len;
            if batch.len() == 1 && lens[batch[0]] > budget {
                continue;
            }
            assert!(
                total <= budget,
                "batch {batch:?} violates budget: {total} > {budget}"
            );
        }
    }

    #[test]
    fn plan_batches_honors_max_rows() {
        let lens = vec![10usize; 200];
        let max_rows = 16;
        let batches = plan_batches(&lens, 1_000_000, max_rows);
        for batch in &batches {
            assert!(
                batch.len() <= max_rows,
                "batch of {} rows exceeds {max_rows}",
                batch.len()
            );
        }
    }

    #[test]
    fn plan_batches_empty_input_yields_no_batches() {
        let lens: [usize; 0] = [];
        assert!(plan_batches(&lens, 8192, 64).is_empty());
    }

    #[test]
    fn plan_batches_groups_short_rows_away_from_a_long_row() {
        let mut lens = vec![10usize; 20];
        lens.push(500);
        let long_idx = lens.len() - 1;
        let batches = plan_batches(&lens, 1000, 64);
        let long_batch = batches
            .iter()
            .find(|b| b.contains(&long_idx))
            .expect("long row batched");
        assert!(
            long_batch.len() <= 2,
            "long row batched with too many shorts: {long_batch:?}"
        );
    }

    #[test]
    fn softmax3_sums_to_one_and_is_shift_invariant() {
        let a = softmax3([1.0, 2.0, 3.0]);
        let b = softmax3([101.0, 102.0, 103.0]);
        assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x - y).abs() < 1e-5,
                "softmax not shift-invariant: {a:?} vs {b:?}"
            );
        }
    }
}

#[cfg(test)]
mod rerank_tests {
    use super::*;
    use std::path::Path;

    /// Mock forward: score a row by its real (non-padding) token count, i.e.
    /// `sum(attention_mask)` — deterministic, per-row real work (not a constant), and provably
    /// order-sensitive: a longer passage tokenizes to more real tokens, so it must score higher.
    struct LenFwd;
    impl RerankForward for LenFwd {
        fn forward_logits(
            &self,
            ids: &[i64],
            mask: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            let mut out = Vec::with_capacity(n);
            for r in 0..n {
                out.push(mask[r * seq..(r + 1) * seq].iter().sum::<i64>() as f32);
            }
            let _ = ids;
            Ok(out)
        }
    }

    /// A deterministic tokenizer built in-process, so the windowing math is tested in CI rather
    /// than only on a machine that happens to have a model staged. One word = one token, pairs are
    /// `[CLS] A [SEP] B [SEP]`, so a budget is countable by hand.
    fn tiny_tokenizer() -> Tokenizer {
        // Built from the same JSON shape a real `tokenizer.json` uses, because the crate's builder
        // wants its own hash-map type; this way the test depends only on the public file format.
        let mut vocab =
            String::from("\"[UNK]\":0,\"[CLS]\":1,\"[SEP]\":2,\"q\":3,\"hit\":4,\"pad\":5");
        for i in 0..32u32 {
            vocab.push_str(&format!(",\"w{i}\":{}", 6 + i));
        }
        let spec = format!(
            r#"{{
              "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
              "normalizer": null,
              "pre_tokenizer": {{"type": "Whitespace"}},
              "post_processor": {{
                "type": "TemplateProcessing",
                "single": [
                  {{"SpecialToken": {{"id": "[CLS]", "type_id": 0}}}},
                  {{"Sequence": {{"id": "A", "type_id": 0}}}},
                  {{"SpecialToken": {{"id": "[SEP]", "type_id": 0}}}}
                ],
                "pair": [
                  {{"SpecialToken": {{"id": "[CLS]", "type_id": 0}}}},
                  {{"Sequence": {{"id": "A", "type_id": 0}}}},
                  {{"SpecialToken": {{"id": "[SEP]", "type_id": 0}}}},
                  {{"Sequence": {{"id": "B", "type_id": 1}}}},
                  {{"SpecialToken": {{"id": "[SEP]", "type_id": 1}}}}
                ],
                "special_tokens": {{
                  "[CLS]": {{"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]}},
                  "[SEP]": {{"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}}
                }}
              }},
              "decoder": null,
              "model": {{"type": "WordLevel", "vocab": {{{vocab}}}, "unk_token": "[UNK]"}}
            }}"#
        );
        spec.parse::<Tokenizer>().expect("tiny tokenizer")
    }

    /// Mock forward that pays attention to CONTENT: a row scores 5.0 when it carries the `hit`
    /// token (id 4) and -7.0 otherwise. Both are negative-or-positive on purpose, so a MAX-pool
    /// that initialises at zero cannot pass.
    struct HitFwd;
    impl RerankForward for HitFwd {
        fn forward_logits(
            &self,
            ids: &[i64],
            _mask: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            Ok((0..n)
                .map(|r| {
                    if ids[r * seq..(r + 1) * seq].contains(&4) {
                        5.0
                    } else {
                        -7.0
                    }
                })
                .collect())
        }
    }

    /// A passage longer than the window must be scored by its BEST window, not by whatever fits
    /// in the first one. Measured on the pilot corpus: with `max_seq_len = 512` the chunker's own
    /// 512-token cap means 18% of chunks lose their tail, and a page-sized chunk would lose a
    /// third of itself — always the end, because the tokenizer truncates right. NLI has windowed
    /// its premise from the start; the reranker truncated, which is the same bug in the other
    /// half of the engine.
    #[test]
    fn a_passage_longer_than_the_window_is_scored_by_its_best_window() {
        let t = tiny_tokenizer();
        // Budget per window: max_seq_len 12 - query 1 token - 3 specials = 8 tokens.
        let mut words: Vec<String> = (0..20).map(|i| format!("w{i}")).collect();
        words.push("hit".to_string()); // the answer sits at the very END
        let long = words.join(" ");
        let short = "w0 w1 w2".to_string();

        let scores =
            rerank(&HitFwd, &t, 12, NLI_BATCH_TOKENS, "q", &[&long, &short]).expect("rerank");

        assert_eq!(
            scores[0], 5.0,
            "the window holding `hit` must set the passage score, got {:?}",
            scores
        );
        assert_eq!(
            scores[1], -7.0,
            "a passage without `hit` keeps the low score"
        );
    }

    /// The MAX-pool must start from negative infinity, not 0.0: reranker outputs are LOGITS, and
    /// on the pilot corpus the irrelevant ones sit near -11. A zero-initialised pool would report
    /// 0.0 for every passage that is merely irrelevant, inventing a tie at the top of the list.
    #[test]
    fn max_pool_keeps_a_negative_best_score_instead_of_clamping_to_zero() {
        let t = tiny_tokenizer();
        let long = (0..20)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");

        let scores = rerank(&HitFwd, &t, 12, NLI_BATCH_TOKENS, "q", &[&long]).expect("rerank");

        assert_eq!(
            scores[0], -7.0,
            "negative logits survive the pool: {:?}",
            scores
        );
    }

    /// Load the tokenizer from `RERANK_MODEL_DIR`, or `None` when the env var is unset (the
    /// caller then skips — mirrors `reranker_scores_relevant_above_irrelevant` in `lib.rs`, so CI
    /// without the staged model stays green).
    fn env_tokenizer() -> Option<Tokenizer> {
        let dir = std::env::var("RERANK_MODEL_DIR").ok()?;
        let tokenizer_path = Path::new(&dir).join("tokenizer.json");
        Some(
            Tokenizer::from_file(&tokenizer_path)
                .unwrap_or_else(|e| panic!("tokenizer load ({}): {e}", tokenizer_path.display())),
        )
    }

    /// Real-model smoke (env-gated): sanity case where the passages already happen to sort by
    /// length in input order (both land in one batch, batch order == input order). Proves the
    /// basic shape/monotonicity but NOT scatter-back — see
    /// `rerank_scatters_scores_back_to_original_index_across_batch_reorder` below for that.
    #[test]
    fn rerank_returns_one_score_per_passage_in_order() {
        let Some(t) = env_tokenizer() else {
            return;
        };

        let scores = rerank(
            &LenFwd,
            &t,
            DEFAULT_MAX_SEQ_LEN,
            NLI_BATCH_TOKENS,
            "q",
            &["short", "a much longer passage here"],
        )
        .unwrap();
        assert_eq!(scores.len(), 2);
        assert!(scores[1] > scores[0]);
    }

    /// Real-model smoke (env-gated): the load-bearing property `rerank` must have is that scores
    /// come back mapped to their ORIGINAL passage index, not in whatever order `plan_batches`
    /// visited the rows internally. `plan_batches` always sorts rows ascending by token length
    /// before batching, so feeding passages in a length order that DIVERGES from input order
    /// (long, medium, short) forces `plan_batches` to visit them as (short, medium, long) inside
    /// the single batch they all fit in — i.e. `row_pos != row_idx` for every row. A correct
    /// scatter-back (`scores[row_idx] = out[row_pos]`) recovers the true per-passage order; a bug
    /// that instead concatenated `out` positionally (e.g. `scores.extend(out)`, batch-visitation
    /// order) would place the short passage's small score at index 0 and the long passage's large
    /// score at index 1, flipping the `scores[1] > scores[0]` relation this test asserts on the
    /// middle passage and breaking the `scores[0] > scores[2]` relation below.
    #[test]
    fn rerank_scatters_scores_back_to_original_index_across_batch_reorder() {
        let Some(t) = env_tokenizer() else {
            return;
        };

        let medium = "a medium length passage used for testing token counts in this unit test";
        let long = "a substantially longer passage than the medium one, containing considerably \
                     more words in order to guarantee that its token count clearly exceeds every \
                     other passage in this test case by a wide margin";
        let short = "short";
        // Input order: medium (0), long (1), short (2) — NOT length-sorted (long > medium > short
        // in real length, but sits at index 1, not last).
        let scores = rerank(
            &LenFwd,
            &t,
            DEFAULT_MAX_SEQ_LEN,
            NLI_BATCH_TOKENS,
            "q",
            &[medium, long, short],
        )
        .unwrap();
        assert_eq!(scores.len(), 3);
        // Longest passage (index 1) must score highest, shortest (index 2) lowest, medium (index
        // 0) in between — proves each score landed on its own original index, not the
        // length-sorted batch-visitation position.
        assert!(
            scores[1] > scores[0],
            "long passage (idx 1) should outscore medium (idx 0): {scores:?}"
        );
        assert!(
            scores[0] > scores[2],
            "medium passage (idx 0) should outscore short (idx 2): {scores:?}"
        );
    }
}
