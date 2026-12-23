use crate::index::store::{DocIndex, RankedHit};
use crate::retrieve::config::RerankConfig;
use std::path::Path;

/// Backend-agnostic cross-encoder scorer: one relevance score per passage, same length + order as
/// `passages`. Higher = more relevant. Implemented in-process (`retrieve::rerank_engine`) and, later,
/// over HTTP.
pub trait Reranker {
    fn rerank(&self, query: &str, passages: &[&str]) -> anyhow::Result<Vec<f32>>;
    /// Whether `rerank`'s numbers are raw logits. In-process engines are, and keep the default; the
    /// HTTP reranker answers from its backend (`tei|kbi|vllm|llamacpp` yes, `cohere|jina` no), see
    /// `http_scorer::client`. Only a logit source gets a `rel_rerank`: a probability we did not
    /// compute is not one we can vouch for.
    fn emits_logits(&self) -> bool {
        true
    }
}

/// `1 / (1 + e^-x)` in f32. Saturation is asymmetric, because it comes from f32's own limits: the
/// result is exactly 1.0 once `e^-x` falls below the ulp of 1 (x >~ 17), but reaching exactly 0.0
/// needs `e^-x` to overflow to infinity (x <~ -88). In between, a very negative logit reads as a
/// tiny positive probability rather than zero, which is the honest reading of "almost certainly
/// irrelevant".
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Test double: returns `scores` positionally. A length mismatch with `passages` is what exercises
/// the fail-open path in `rerank_hits`.
pub struct MockReranker {
    pub scores: Vec<f32>,
}
impl Reranker for MockReranker {
    fn rerank(&self, _q: &str, _p: &[&str]) -> anyhow::Result<Vec<f32>> {
        Ok(self.scores.clone())
    }
}

pub struct RerankInfo {
    /// True only when the cross-encoder actually scored the pool and the returned hits are in ITS
    /// order. A configured reranker that failed at runtime reports `false` + a [`RerankInfo::fallback`]
    /// reason — the hits are then plain BM25 and every consumer that reads this field is told so.
    pub reranked: bool,
    pub pool: usize,
    /// Why the reranker did not apply, when one WAS configured and failed at runtime. `None` covers
    /// both "no reranker configured" and "rerank applied", which `reranked` already distinguishes.
    pub fallback: Option<String>,
    /// Hits DROPPED because their document was still stale after the refresh loop gave up.
    ///
    /// A caller with other hits drops them silently; a caller left with NOTHING must say so. The
    /// distinction matters because `mcp.rs` fires the graph-recovery pointer on an empty result —
    /// telling an agent the corpus holds nothing on its query, when matches were found and
    /// discarded, is a different defect from omitting a caveat.
    pub dropped_stale: usize,
}

/// What [`rerank_hits`] actually did. Returned alongside the hits because the two cases are
/// indistinguishable from the hits alone: a fail-open returns BM25 order, which is exactly what a
/// reranker that scored the pool in BM25 order would also return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RerankOutcome {
    /// The cross-encoder scored the whole pool; the hits carry its order and its scores.
    Applied,
    /// The scorer errored or returned the wrong number of scores. The hits are the BM25 order,
    /// trimmed. Carries the reason, so a caller can report it instead of discarding it.
    FailedOpen(String),
}

/// How much of a [`rerank_passage`] may be provenance rather than text. Roughly a quarter of the
/// scorer's 512-token window once a non-Latin script is counted, so the body it introduces still
/// dominates the input even for a pathologically deep heading breadcrumb.
const MAX_PROVENANCE_CHARS: usize = 200;

/// Extra candidates fetched beyond the window on the NO-reranker path, so a slot freed by a
/// collapsed duplicate can be refilled rather than lost. The reranked path needs none: it already
/// fetches `pool_size` (20–50 in practice) and trims afterwards.
///
/// Small on purpose. Duplicates are rare — 22 window slots of 277 on a forms corpus, and 0 of 3949
/// on a document corpus — so the point is to cover the ordinary case of a document filed twice,
/// not to guarantee a full window against a corpus that is mostly copies.
const DEDUP_BACKFILL_MARGIN: usize = 5;

/// The text the cross-encoder scores for one hit: the chunk's own provenance, then its body.
///
/// Shape: `<folder> / <folder> / <file stem>`, then ` > <location>` when the chunker recorded one,
/// then a blank line, then the body **verbatim**. The body is what `read`, snippets and offsets all
/// resolve to, so this string is built for scoring only and never written anywhere.
///
/// Why the provenance helps: a page-per-chunk PDF reaches the scorer as bare prose with no hint of
/// which manual it belongs to. Measured over 175 cases — +2.3pp whole-chain coverage and +4.6pp
/// any-of at a window of 10, 5 cases gained against 1 lost. Controls settle the mechanism: a
/// constant word costs ~1pp, a name from an unrelated document costs the same, and a name from a
/// sibling document gains nearly as much as the true one. The model reads the prefix's TOPIC, so
/// this must be the hit's own path — a guessed or defaulted one is actively harmful.
///
/// `location` is whatever its extractor stored: a heading breadcrumb for Markdown and Office, a row
/// range for CSV, `(image)` for an image indexed by name. It is passed through unfiltered by
/// choice: an allow-list of "worthy" location shapes is a policy table with no owner, and every
/// extractor added later falls out of it silently. Length is the one thing that IS bounded, see
/// [`MAX_PROVENANCE_CHARS`].
pub fn rerank_passage(path: &str, location: &str, body: &str) -> String {
    let normalized = path.replace('\\', "/");
    let mut parts: Vec<&str> = normalized.split('/').filter(|s| !s.is_empty()).collect();
    if let Some(file) = parts.pop() {
        // Drop a real extension only, and only when a name is left behind: `guide.pdf` loses
        // `.pdf`, while `report.v1_5` (underscore), `.gitignore` (too long), `file.` (nothing after
        // the dot) and `.png` (nothing before it) all keep their basename whole. Without the
        // `stem` check, a basename that is only an extension would collapse to an empty segment —
        // dropping the provenance entirely, or leaving a doubled separator before the location.
        let stem = file
            .rsplit_once('.')
            .filter(|(stem, ext)| {
                !stem.is_empty()
                    && !ext.is_empty()
                    && ext.len() <= 5
                    && ext.chars().all(|c| c.is_ascii_alphanumeric())
            })
            .map_or(file, |(stem, _)| stem);
        parts.push(stem);
    }
    let mut head = parts.join(" / ");
    if !location.is_empty() {
        if !head.is_empty() {
            head.push_str(" > ");
        }
        head.push_str(location);
    }
    if head.is_empty() {
        return body.to_string();
    }
    // The provenance must never crowd out the text it introduces. The scorer's window is fixed
    // (512 tokens) and truncation drops the END of the passage, while a heading breadcrumb has no
    // depth limit of its own — it is as deep as the document. Cutting here eats the deepest
    // headings first and always leaves the document path, the part the measurement credits.
    if let Some((cut, _)) = head.char_indices().nth(MAX_PROVENANCE_CHARS) {
        head.truncate(cut);
        head.push('…');
    }
    format!("{head}\n\n{body}")
}

/// Reorder `pool` by a fresh cross-encoder score and keep the top `top_n`. The returned hits carry
/// the RERANK score in `RankedHit.score` (so the trace + eval `ranked_sources` reflect rerank order —
/// see plan Global Constraints). Fail-open: any scorer error or a score/length mismatch returns the
/// BM25 order (trimmed to `top_n`) unchanged, together with a [`RerankOutcome::FailedOpen`] naming
/// the cause. Pure — logging the failure belongs to the caller (see [`retrieve_with`]).
pub fn rerank_hits(
    idx: &DocIndex,
    query: &str,
    pool: Vec<RankedHit>,
    rr: &dyn Reranker,
    top_n: usize,
) -> (Vec<RankedHit>, RerankOutcome) {
    // Chunk text from the index's stored body (no disk re-parse). An unresolvable chunk gets "" and
    // sinks; it never panics. The bodies are kept as well as the passages: the passage carries a
    // provenance prefix, so the SAME document filed in two folders produces two different
    // passages — only the bodies can tell that it is one text (see [`collapse_same_text`]).
    let bodies: Vec<String> = pool
        .iter()
        .map(|h| {
            idx.read_chunk_by_ord(&h.path, h.ord)
                .ok()
                .flatten()
                .map(|c| c.body)
                .unwrap_or_default()
        })
        .collect();
    let texts: Vec<String> = pool
        .iter()
        .zip(&bodies)
        .map(|(h, body)| rerank_passage(&h.path, &h.location, body))
        .collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let reason = match rr.rerank(query, &refs) {
        Ok(scores) if scores.len() == pool.len() && scores.iter().all(|s| s.is_finite()) => {
            let logits = rr.emits_logits();
            let mut order: Vec<usize> = (0..pool.len()).collect();
            // Descending by score; stable so equal scores keep BM25 order.
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            // Collapse over the WHOLE ranked pool before trimming, so a slot freed by a duplicate
            // is taken by the next distinct document rather than left empty.
            let ranked: Vec<(RankedHit, String)> = order
                .into_iter()
                .map(|i| {
                    let mut h = pool[i].clone();
                    h.score = scores[i]; // rerank logit becomes the reported score
                                         // rel_bm25 is NOT touched: it is the pool's reading and stays so.
                    h.rel_rerank = logits.then(|| sigmoid(scores[i]));
                    (h, bodies[i].clone())
                })
                .collect();
            let mut hits = collapse_same_text(ranked);
            hits.truncate(top_n);
            return (hits, RerankOutcome::Applied);
        }
        // A non-finite score would sort unpredictably (`total_cmp` orders NaN, but not usefully)
        // and would become a NaN probability. Fail open instead, naming the value.
        Ok(scores) if scores.len() == pool.len() => {
            let bad = scores
                .iter()
                .find(|s| !s.is_finite())
                .copied()
                .unwrap_or(f32::NAN);
            format!(
                "scorer returned a non-finite score ({bad}) for a pool of {}",
                pool.len()
            )
        }
        Ok(scores) => format!(
            "scorer returned {} score(s) for a pool of {}",
            scores.len(),
            pool.len()
        ),
        Err(e) => e.to_string(),
    };
    // Fail-open: BM25 order, with the cause carried out rather than dropped. Duplicates still
    // collapse — that is not the reranker's doing and does not depend on it having worked.
    let mut hits = collapse_same_text(pool.into_iter().zip(bodies).collect());
    hits.truncate(top_n);
    (hits, RerankOutcome::FailedOpen(reason))
}

/// Normalised form two chunks must share to count as the same text: whitespace runs collapsed to
/// one space and the ends trimmed. Nothing else — no case folding, no punctuation stripping, no
/// similarity. At 100% identity not a word is lost by keeping one copy, which is why this needs no
/// threshold and carries no constant; collapsing NEAR-duplicates was measured and lost badly
/// (FCR 36.0 -> 24.0 at K=10), because it threw away adjacent pages and quote-plus-source pairs.
fn same_text_key(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Keep the first of each group of byte-identical chunks, recording the dropped ones on the
/// survivor's [`RankedHit::same_text`].
///
/// The same document filed in two folders answers a query twice with the same words, and the
/// second copy costs a slot of the window that a different document could have used. Order is
/// preserved and nothing is reordered: the FIRST occurrence wins, which is the better-ranked one.
///
/// EMPTY text never collapses. A scan-only PDF keeps one empty chunk per physical page (so every
/// page stays addressable for OCR and `page_image`), and an office file can hold several blank
/// sections; treating those as "the same text" would collapse a scanned manual to a single page
/// and lose the rest from every result it appears in.
fn collapse_same_text(ranked: Vec<(RankedHit, String)>) -> Vec<RankedHit> {
    let mut out: Vec<RankedHit> = Vec::with_capacity(ranked.len());
    let mut first_at: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (hit, text) in ranked {
        let key = same_text_key(&text);
        if key.is_empty() {
            out.push(hit);
            continue;
        }
        match first_at.get(&key) {
            Some(&i) => out[i].same_text.push(format!("{}#{}", hit.path, hit.ord)),
            None => {
                first_at.insert(key, out.len());
                out.push(hit);
            }
        }
    }
    out
}

/// How a retrieval refreshes a stale hit instead of serving or refusing it.
///
/// Not an `Option`: every caller must decide, and `Worker::inline` exists precisely so a CLI or eval
/// caller has something real to pass. An `Option` here would invite `None`, and a `None` silently
/// loses stale-hit protection on the path `eval/src/fcr.rs` states its own contract as measuring.
pub struct Refresher<'a> {
    pub worker: &'a crate::index::worker::Worker,
    /// The whole search's budget, not per iteration.
    pub budget: std::time::Duration,
}

/// How many times the loop may refetch. A second round that still finds stale documents means the
/// corpus is being written; a third is generous. The cap is what stops a corpus under continuous
/// write from spinning a search forever.
const STALE_ROUNDS: usize = 3;

/// The document paths a pool touches, deduplicated — `stale_among` answers per DOCUMENT, and a pool
/// holds many chunks of the same one.
fn pool_docs(pool: &[RankedHit]) -> Vec<String> {
    let mut v: Vec<String> = pool.iter().map(|h| h.path.clone()).collect();
    v.sort();
    v.dedup();
    v
}

/// Fetch the pool, refreshing any stale document in it, and report what is STILL stale.
///
/// Checking the POOL rather than the returned hits is the whole point: a document whose stale text
/// ranks it out of the top-k never reaches the hits, so checking only the hits never stats it and
/// the caller gets results that should have included it.
///
/// `idx.reload()` is a step, not an implementation detail. Omitting it is not a degradation but an
/// inversion — the loop would re-read the same committed state, conclude nothing can be refreshed,
/// and drop everything it was built to save.
fn fresh_pool(
    idx: &DocIndex,
    refresher: &Refresher<'_>,
    mut fetch: impl FnMut() -> anyhow::Result<Vec<RankedHit>>,
) -> anyhow::Result<(Vec<RankedHit>, Vec<String>)> {
    let pool = fetch()?;
    // No budget, no refresh — and no SWEEP either. Every pool document costs a `stat` (52 ms apiece
    // on the measured share), so a caller that cannot wait must not pay for the measurement it
    // could not act on. This is the recovery probe's path.
    if refresher.budget.is_zero() {
        return Ok((pool, Vec::new()));
    }
    let deadline = std::time::Instant::now() + refresher.budget;
    let mut pool = pool;
    // ONE sweep per round, carried out of the loop as the answer. Sweeping again afterwards made it
    // four sweeps for three rounds — at the 200-document ceiling and 52 ms per stat that is ~41 s of
    // filesystem work for a query whose whole budget is 3 s.
    let mut stale = refresher.worker.stale_among(&pool_docs(&pool));
    for _ in 0..STALE_ROUNDS {
        if stale.is_empty() {
            break;
        }
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }
        refresher.worker.submit_and_wait(
            crate::index::worker::Job::Documents(stale.clone()),
            crate::index::worker::Priority::Urgent,
            left,
        );
        // `stale` is REPLACED only after a successful reload and refetch. Taking it before the
        // submission left it empty on the break below, so documents known to be stale were reported
        // as clean and SERVED stale — a fail-open exactly where the rule is to drop.
        if idx.reload().is_err() {
            break;
        }
        pool = fetch()?;
        stale = refresher.worker.stale_among(&pool_docs(&pool));
    }
    Ok((pool, stale))
}

/// Fetch + (optionally) rerank. With `reranker = None` this is `search_filtered(limit)` verbatim
/// (today's path). With a reranker, fetch `pool_size.max(limit)` candidates, rerank, and trim to
/// `limit`. Returns the hits plus a `RerankInfo` for the caller's trace.
///
/// A hit whose document could not be refreshed inside the budget is DROPPED — silently when other
/// hits remain. A caller left with nothing says so (see `mcp.rs`): telling an agent the corpus holds
/// nothing on its query, when matches were found and discarded, is a different defect from omitting
/// a caveat.
#[allow(clippy::too_many_arguments)]
pub fn retrieve_with(
    idx: &DocIndex,
    query: &str,
    limit: usize,
    glob: Option<&str>,
    file_type: Option<&str>,
    scope: Option<&str>,
    reranker: Option<&dyn Reranker>,
    pool_size: usize,
    refresher: &Refresher<'_>,
) -> anyhow::Result<(Vec<RankedHit>, RerankInfo)> {
    match reranker {
        Some(rr) => {
            let (pool, still_stale) = fresh_pool(idx, refresher, || {
                idx.search_filtered(query, pool_size.max(limit).max(1), glob, file_type, scope)
            })?;
            let n = pool.len();
            let (mut hits, outcome) = rerank_hits(idx, query, pool, rr, limit.max(1));
            let before = hits.len();
            hits.retain(|h| !still_stale.contains(&h.path));
            let dropped_stale = before - hits.len();
            // A reranker that dies at runtime used to be invisible: the hits silently became BM25
            // while `reranked` still said true. Say it on stderr AND in the info, so neither a user
            // watching a session nor a measurement harness mistakes BM25 order for rerank order.
            let fallback = match outcome {
                RerankOutcome::Applied => None,
                RerankOutcome::FailedOpen(reason) => {
                    eprintln!("rerank failed, falling back to BM25 order: {reason}");
                    Some(reason)
                }
            };
            if fallback.is_none() && !rr.emits_logits() {
                // Once per process: the list IS in rerank order, but no probability travels with
                // it, so a consumer looking for `rel_rerank` knows why it is absent.
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    eprintln!(
                        "rerank: this backend returns a normalized score, not a logit, so hits carry no rel_rerank (order is unaffected)"
                    );
                });
            }
            Ok((
                hits,
                RerankInfo {
                    reranked: fallback.is_none(),
                    pool: n,
                    fallback,
                    dropped_stale,
                },
            ))
        }
        None => {
            // Fetch a little deeper than the window so a slot freed by a duplicate can be
            // backfilled: taking exactly `limit` would make collapsing SHORTEN the result
            // instead of improving it. `rel_bm25` is unaffected — it divides by the list maximum,
            // and the maximum is the top hit either way.
            let want = limit.max(1);
            let (pool, still_stale) = fresh_pool(idx, refresher, || {
                idx.search_filtered(
                    query,
                    want.saturating_add(DEDUP_BACKFILL_MARGIN),
                    glob,
                    file_type,
                    scope,
                )
            })?;
            let before = pool.len();
            let pool: Vec<RankedHit> = pool
                .into_iter()
                .filter(|h| !still_stale.contains(&h.path))
                .collect();
            let dropped_stale = before - pool.len();
            let n = pool.len();
            let bodies: Vec<String> = pool
                .iter()
                .map(|h| {
                    idx.read_chunk_by_ord(&h.path, h.ord)
                        .ok()
                        .flatten()
                        .map(|c| c.body)
                        .unwrap_or_default()
                })
                .collect();
            let mut hits = collapse_same_text(pool.into_iter().zip(bodies).collect());
            hits.truncate(want);
            Ok((
                hits,
                RerankInfo {
                    reranked: false,
                    pool: n,
                    fallback: None,
                    dropped_stale,
                },
            ))
        }
    }
}

/// Config-driven retrieval: resolves `[rerank]` from `glossa_dir` and either reranks the BM25 pool
/// or returns plain BM25 (the default). The single entry shared by `tools::search`, the eval search
/// arm, and the `kb search` CLI so all three agree on order.
#[allow(clippy::too_many_arguments)]
pub fn retrieve(
    idx: &DocIndex,
    glossa_dir: &Path,
    query: &str,
    limit: usize,
    glob: Option<&str>,
    file_type: Option<&str>,
    scope: Option<&str>,
    refresher: &Refresher<'_>,
) -> anyhow::Result<(Vec<RankedHit>, RerankInfo)> {
    let cfg = RerankConfig::resolve(glossa_dir);
    warn_http_scorer_missing(&cfg);
    let reranker = resolve_reranker(&cfg);
    retrieve_with(
        idx,
        query,
        limit,
        glob,
        file_type,
        scope,
        reranker.as_deref(),
        cfg.pool_size,
        refresher,
    )
}

/// Say when a compute knob was configured on a path that cannot honour it.
///
/// Batching and threading belong to the SERVER for every `scorer = "http"` backend, so a
/// client-side `batch_tokens` / `intra_threads` does nothing there. Dropping it in silence is how
/// the device keys on this path became a trap; this is one line on stderr instead.
///
/// Gated like its call sites: without `http-scorer` there is no remote path to warn about, and an
/// ungated definition is dead code in the no-default-features build.
#[cfg(feature = "http-scorer")]
fn warn_if_compute_knobs_inert(cfg: &RerankConfig) {
    if crate::retrieve::config::compute_knobs_inert(
        cfg.scorer.as_deref(),
        cfg.batch_tokens,
        cfg.intra_threads,
    ) {
        eprintln!(
            "[rerank] batch_tokens / intra_threads are in_process settings and do nothing with \
             scorer = \"http\" (backend {}); tune that server instead",
            cfg.backend
        );
    }
}

/// What to say when `[rerank]` asks for the remote reranker and this binary has no client to reach
/// it with. `None` when the configuration asks for anything else.
///
/// Without the `http-scorer` feature the http branch of `resolve_reranker` compiles away, so
/// `scorer = "http"` falls through to the `model_dir` test, returns `None`, and search keeps its
/// lexical order. That is the right fallback and the wrong silence — and unlike the verifier,
/// which has said so since `gate::http_scorer_missing_message`, this path said nothing at all.
/// MEASURED on the pilot's deployed `none`-row binary (2026-12-16): with `scorer = "http"` aimed
/// at a listener on the same host, `kb` sent no request and printed no line, while `kbx` from an
/// engine row sent `POST /rerank` to that very port. The operator had configured a reranker, got
/// BM25, and had nothing to read.
#[cfg(not(feature = "http-scorer"))]
fn http_scorer_missing_message(cfg: &RerankConfig) -> Option<String> {
    (cfg.enabled && cfg.scorer.as_deref() == Some("http")).then(|| {
        format!(
            "[rerank] scorer = \"http\" but this binary was built without the `http-scorer`              feature: there is no client to reach {}, so results keep their lexical order.              Rebuild with `--features http-scorer` to use it.",
            cfg.endpoint.as_deref().unwrap_or("the configured endpoint")
        )
    })
}

/// With the feature compiled in there is nothing to report: the branch exists and handles it.
#[cfg(feature = "http-scorer")]
fn http_scorer_missing_message(_cfg: &RerankConfig) -> Option<String> {
    None
}

/// Print [`http_scorer_missing_message`] ONCE per process: `retrieve` runs per search, and a line
/// repeated per search is a line an operator learns to scroll past.
fn warn_http_scorer_missing(cfg: &RerankConfig) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if let Some(message) = http_scorer_missing_message(cfg) {
        ONCE.call_once(|| eprintln!("{message}"));
    }
}

/// Build the in-process reranker from `[rerank]`, or `None` (=> plain BM25, fail-open). Any load
/// error (bad path, corrupt export, missing runtime) logs and downgrades to `None`.
#[cfg(all(
    any(feature = "nli", feature = "nli-dynamic"),
    not(feature = "nli-burn")
))]
pub fn resolve_reranker(cfg: &RerankConfig) -> Option<Box<dyn Reranker>> {
    #[cfg(feature = "http-scorer")]
    if cfg.enabled && cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        match crate::http_scorer::client::new_ureq_reranker(
            endpoint,
            cfg.timeout_ms,
            cfg.api_key.clone(),
            &cfg.backend,
            cfg.model.clone(),
        ) {
            Ok(r) => return Some(Box::new(r)),
            Err(e) => {
                eprintln!("remote rerank backend invalid: {e}");
                return None;
            }
        }
    }
    if !cfg.is_active() {
        return None;
    }
    let dir = cfg.model_dir.as_ref()?;
    // Must run before anything touches `ort` — the same pre-check the NLI gate makes, and for the
    // same reason: a dylib path that names nothing panics inside `ort`'s lazy init and the next
    // touch aborts, which would take `kb search` down instead of merely costing it the reranker.
    // Fail open to BM25 order, which is what every other reranker load failure does here.
    if let Some(bad) = crate::gate::ort_dylib_unavailable() {
        eprintln!(
            "[rerank] ORT_DYLIB_PATH names a file that does not exist ({}) and no ONNX Runtime \
             sits beside the binary; skipping the reranker rather than risking the process — \
             results keep their lexical order",
            bad.display()
        );
        return None;
    }
    // Same two steps as the verifier's gate: say which thing is missing when the provider was asked
    // for but is not in this build, and resolve its options before a session exists.
    let vitisai = if cfg
        .execution_providers
        .first()
        .is_some_and(|p| p == "vitisai")
    {
        if !glossa_nli::has_vitisai() {
            eprintln!(
                "[rerank] device = \"vitisai\" but this binary was built without the \
                 `nli-vitisai` feature: the provider cannot be registered, so the reranker would \
                 run on the CPU — skipping it instead. Use a build that carries it (the `rocm` row)."
            );
            return None;
        }
        match glossa_nli::vitisai_opts_from_env(None, &cfg.vitisai_cache) {
            Ok(opts) => Some(opts),
            Err(e) => {
                eprintln!("[rerank] device = \"vitisai\": {e} — skipping the reranker");
                return None;
            }
        }
    } else {
        None
    };
    match glossa_nli::InProcessReranker::load(
        dir,
        &cfg.execution_providers,
        cfg.ep_device,
        cfg.ep_mem_limit_mb,
        cfg.batch_tokens,
        cfg.intra_threads,
        vitisai.as_ref(),
    ) {
        Ok(r) => Some(Box::new(r)),
        Err(e) => {
            eprintln!("rerank scorer load failed ({}): {e}", dir.display());
            None
        }
    }
}

/// burn/wgpu engine (mirrors `gate::resolve_scorer`'s burn arm): `[rerank]` active + `model_dir`
/// set => a real `InProcessBurnReranker`. Execution-provider config is ignored — the burn backend
/// selects its own device. Same fail-open contract: any load error downgrades to `None` (plain
/// BM25), never propagated.
#[cfg(feature = "nli-burn")]
pub fn resolve_reranker(cfg: &RerankConfig) -> Option<Box<dyn Reranker>> {
    #[cfg(feature = "http-scorer")]
    if cfg.enabled && cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        match crate::http_scorer::client::new_ureq_reranker(
            endpoint,
            cfg.timeout_ms,
            cfg.api_key.clone(),
            &cfg.backend,
            cfg.model.clone(),
        ) {
            Ok(r) => return Some(Box::new(r)),
            Err(e) => {
                eprintln!("remote rerank backend invalid: {e}");
                return None;
            }
        }
    }
    if !cfg.is_active() {
        return None;
    }
    let dir = cfg.model_dir.as_ref()?;
    // The burn engines take no budget/thread parameter yet, so a configured one does nothing here.
    // Say it: the remote path is not the only place these can be set and ignored, and silence in
    // the second place is the same trap as silence in the first.
    if crate::retrieve::config::any_compute_knob_set(cfg.batch_tokens, cfg.intra_threads) {
        eprintln!(
            "[rerank] batch_tokens / intra_threads are not read by the burn engine; \
             GLOSSA_NLI_BATCH_TOKENS is the only batch control it honours"
        );
    }
    match glossa_nli::InProcessBurnReranker::load(dir) {
        Ok(r) => Some(Box::new(r)),
        Err(e) => {
            eprintln!("rerank (burn) scorer load failed ({}): {e}", dir.display());
            None
        }
    }
}

/// No engine feature on => no in-process reranker even compiled; always plain BM25.
#[cfg(not(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn")))]
pub fn resolve_reranker(cfg: &RerankConfig) -> Option<Box<dyn Reranker>> {
    #[cfg(feature = "http-scorer")]
    if cfg.enabled && cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        match crate::http_scorer::client::new_ureq_reranker(
            endpoint,
            cfg.timeout_ms,
            cfg.api_key.clone(),
            &cfg.backend,
            cfg.model.clone(),
        ) {
            Ok(r) => return Some(Box::new(r)),
            Err(e) => {
                eprintln!("remote rerank backend invalid: {e}");
                return None;
            }
        }
    }
    #[cfg(not(feature = "http-scorer"))]
    let _ = cfg;
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Chunk;
    use std::path::PathBuf;

    use crate::index::worker::{Job, Priority, Worker};
    use std::sync::Arc;
    use std::time::Duration;

    /// A real on-disk corpus, indexed the real way, so `stale_among` has manifest signatures to
    /// compare against. The chunk-only fixture above cannot go stale: nothing was ever on disk.
    fn disk_corpus(docs: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, body) in docs {
            std::fs::write(dir.path().join(name), body).unwrap();
        }
        crate::index::store::index_dir(dir.path(), true).unwrap();
        dir
    }

    fn open(dir: &std::path::Path) -> DocIndex {
        DocIndex::open_or_create(dir).unwrap()
    }

    fn inline_worker(dir: &std::path::Path) -> Worker {
        Worker::inline(crate::index::worker::single_root(dir), dir.to_path_buf())
    }

    fn refresher<'a>(w: &'a Worker, ms: u64) -> Refresher<'a> {
        Refresher {
            worker: w,
            budget: Duration::from_millis(ms),
        }
    }

    fn plain_search(idx: &DocIndex, q: &str, limit: usize, r: &Refresher<'_>) -> Vec<RankedHit> {
        retrieve_with(idx, q, limit, None, None, None, None, 0, r)
            .unwrap()
            .0
    }

    /// For the chunk-only fixtures: nothing in those indexes was ever written to disk, so
    /// `manifest.files` holds no signature for them and `stale_among` answers nothing. The
    /// refresher is still real — there is no opt-out, by design.
    fn noop_refresher(dir: &std::path::Path) -> Worker {
        inline_worker(dir)
    }

    /// Acceptance 1: serving a stale hit is wrong and refusing it is wrong. The text comes back
    /// FRESH, with no caveat.
    #[test]
    fn a_stale_hit_is_served_fresh_rather_than_refused() {
        let dir = disk_corpus(&[("a.md", "# A\n\nalpha mentions torque\n")]);
        std::fs::write(dir.path().join("a.md"), "# A\n\nalpha mentions pressure\n").unwrap();
        let idx = open(dir.path());
        let w = inline_worker(dir.path());

        // The query term survives the edit, so the hit IS in the pool — a pool-based refresh can
        // only reach a document the stale text still matches. What must come back fresh is the
        // document's body around it.
        let hits = plain_search(&idx, "alpha", 5, &refresher(&w, 3000));
        let a = hits
            .iter()
            .find(|h| h.path == "a.md")
            .expect("the document is still a hit");
        assert!(
            a.snippet.contains("pressure") && !a.snippet.contains("torque"),
            "served from the FRESH text, with no caveat: {a:?}"
        );
    }

    /// Acceptance 2, and the reason the loop sits at the POOL: a document whose STALE text ranks it
    /// outside the window never reaches the hits, so checking only the hits never stats it and the
    /// caller gets results that should have included it.
    #[test]
    fn a_stale_document_outside_the_hits_but_inside_the_pool_is_refreshed_and_can_rank_in() {
        // Four short filler documents that mention the term three times each, plus one long
        // document that mentions it ONCE — deep in the pool, well outside a window of two.
        let filler = "# F

zeta zeta zeta filler
";
        let buried = "# Late

this document is mostly about other subjects entirely and only                       mentions zeta a single time in passing among many unrelated words
";
        let dir = disk_corpus(&[
            ("f0.md", filler),
            ("f1.md", filler),
            ("f2.md", filler),
            ("f3.md", filler),
            ("late.md", buried),
        ]);

        // On disk it is now the best answer there is. Only a refresh driven by the POOL can promote
        // it: one driven by the returned hits never stats it, because it is not among them.
        std::fs::write(
            dir.path().join("late.md"),
            "# Late

zeta zeta zeta zeta zeta zeta zeta zeta zeta zeta
",
        )
        .unwrap();
        let idx = open(dir.path());
        let w = inline_worker(dir.path());

        let before = idx.search_filtered("zeta", 2, None, None, None).unwrap();
        assert!(
            !before.iter().any(|h| h.path == "late.md"),
            "sanity: on its stale text it is NOT in the window: {before:?}"
        );

        let hits = plain_search(&idx, "zeta", 2, &refresher(&w, 3000));
        assert!(
            hits.iter().any(|h| h.path == "late.md"),
            "refreshed from inside the pool, it ranks into the window: {hits:?}"
        );
    }

    /// Acceptance 3: a hit that cannot be refreshed inside the budget is DROPPED, and the call
    /// returns rather than hanging. Needs a spawned worker — an inline one has no queue to be held
    /// up in, and ignores the budget by design.
    #[test]
    fn a_hit_that_cannot_be_refreshed_in_the_budget_is_dropped_and_the_call_returns() {
        let dir = disk_corpus(&[("a.md", "# A\n\nalpha original\n")]);
        std::fs::write(dir.path().join("a.md"), "# A\n\nalpha edited\n").unwrap();
        let idx = open(dir.path());
        let w = Worker::spawn(
            crate::index::worker::single_root(dir.path()),
            dir.path().to_path_buf(),
        );

        // Hold the worker so the urgent refresh cannot be served inside the budget.
        let g = Arc::new(crate::index::worker::Gate::default());
        let held = w.submit(Job::Block(g.clone()), Priority::Urgent);
        g.wait_until_entered();

        let t0 = std::time::Instant::now();
        let hits = plain_search(&idx, "alpha", 5, &refresher(&w, 150));
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "the call returned promptly: {:?}",
            t0.elapsed()
        );
        assert!(
            !hits.iter().any(|h| h.path == "a.md"),
            "the unrefreshable hit is dropped rather than served stale: {hits:?}"
        );
        g.release();
        held.wait(Duration::from_secs(10));
    }

    /// A deleted document must be dropped, never served from the stale chunk the old snapshot still
    /// holds.
    #[test]
    fn a_deleted_document_is_dropped_from_the_results_not_served_from_its_stale_chunk() {
        let dir = disk_corpus(&[
            ("a.md", "# A\n\nalpha text\n"),
            ("b.md", "# B\n\nalpha text too\n"),
        ]);
        std::fs::remove_file(dir.path().join("a.md")).unwrap();
        let idx = open(dir.path());
        let w = inline_worker(dir.path());

        let hits = plain_search(&idx, "alpha", 5, &refresher(&w, 3000));
        assert!(
            !hits.iter().any(|h| h.path == "a.md"),
            "the deleted document is gone: {hits:?}"
        );
        assert!(
            hits.iter().any(|h| h.path == "b.md"),
            "its neighbour still answers: {hits:?}"
        );
    }

    /// The data-loss guard where it would actually bite: a note and a stale document in one pool.
    /// Notes share this index and its `path` field, so a refresh that treated a note as a stale
    /// document would hand it to a `Documents` job and delete it.
    #[test]
    fn a_note_in_the_pool_survives_a_search_that_refreshes_a_stale_document_beside_it() {
        let dir = disk_corpus(&[("a.md", "# A\n\nalpha original\n")]);
        std::fs::create_dir_all(dir.path().join(".glossa").join("notes")).unwrap();
        std::fs::write(
            dir.path().join(".glossa").join("notes").join("n1.md"),
            "a note about alpha\n",
        )
        .unwrap();
        crate::index::store::reindex_note_locked(dir.path(), "n1.md").unwrap();
        std::fs::write(dir.path().join("a.md"), "# A\n\nalpha edited\n").unwrap();

        let idx = open(dir.path());
        let w = inline_worker(dir.path());
        plain_search(&idx, "alpha", 10, &refresher(&w, 3000));

        let after = open(dir.path());
        assert!(
            after
                .search("alpha", 50)
                .unwrap()
                .iter()
                .any(|h| h.path == "n1.md"),
            "the note is still in the index after a search that refreshed its neighbour"
        );
    }

    /// A corpus under continuous write must not spin a search forever. Three rounds, then answer
    /// with what is there.
    #[test]
    fn the_loop_runs_at_most_three_times_under_continuous_write() {
        let dir = disk_corpus(&[("a.md", "# A\n\nalpha text\n")]);
        let idx = open(dir.path());
        let w = Worker::spawn(
            crate::index::worker::single_root(dir.path()),
            dir.path().to_path_buf(),
        );
        w.force_stale_for_test();

        let t0 = std::time::Instant::now();
        let _ = plain_search(&idx, "alpha", 5, &refresher(&w, 10_000));
        assert!(
            t0.elapsed() < Duration::from_secs(9),
            "it stopped at the cap rather than spinning out the budget: {:?}",
            t0.elapsed()
        );
        let runs = w
            .completed_for_test()
            .iter()
            .filter(|j| j.starts_with("Documents["))
            .count();
        assert_eq!(
            runs, STALE_ROUNDS,
            "exactly three refresh rounds, then stop"
        );
    }

    /// The `None` arm is the DEFAULT — a corpus with no `[rerank]` config is plain BM25 — so it
    /// needs the refresh as much as the reranked one. This covers the reranked arm.
    #[test]
    fn the_reranked_arm_refreshes_too() {
        let dir = disk_corpus(&[("a.md", "# A\n\nalpha mentions torque\n")]);
        std::fs::write(dir.path().join("a.md"), "# A\n\nalpha mentions pressure\n").unwrap();
        let idx = open(dir.path());
        let w = inline_worker(dir.path());
        let rr = MockReranker { scores: vec![1.0] };

        let (hits, _) = retrieve_with(
            &idx,
            "alpha",
            5,
            None,
            None,
            None,
            Some(&rr),
            10,
            &refresher(&w, 3000),
        )
        .unwrap();
        let a = hits
            .iter()
            .find(|h| h.path == "a.md")
            .expect("the reranked arm returns the hit");
        assert!(
            a.snippet.contains("pressure"),
            "the reranked arm refreshes its pool too: {a:?}"
        );
    }

    // Build a 3-chunk doc so search returns 3 hits with known ords (1=alpha, 2=beta, 3=gamma).
    fn idx_with_pages() -> (tempfile::TempDir, DocIndex) {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let sec = |loc: &str, t: &str| {
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec![loc.into()],
                t.into(),
            )
        };
        idx.write_chunks(&[
            sec("A", "alpha swap"),
            sec("B", "beta swap"),
            sec("C", "gamma swap"),
        ])
        .unwrap();
        (dir, idx)
    }

    struct ByPath;
    impl Reranker for ByPath {
        fn rerank(&self, _q: &str, passages: &[&str]) -> anyhow::Result<Vec<f32>> {
            // Score by a substring marker present in each passage. gamma > beta > alpha, and
            // alpha gets a negative logit to exercise sign handling in the ordering.
            Ok(passages
                .iter()
                .map(|p| {
                    if p.contains("gamma") {
                        3.0
                    } else if p.contains("beta") {
                        2.0
                    } else {
                        -1.0
                    }
                })
                .collect())
        }
    }

    // Scores a passage only when it carries the chunk's provenance ahead of the body, so this
    // double fails unless the prefix actually reaches the scorer.
    struct ByProvenance;
    impl Reranker for ByProvenance {
        fn rerank(&self, _q: &str, passages: &[&str]) -> anyhow::Result<Vec<f32>> {
            Ok(passages
                .iter()
                .map(|p| if p.starts_with("d > C\n\n") { 5.0 } else { 1.0 })
                .collect())
        }
    }

    #[test]
    fn rerank_passage_leads_with_the_document_path() {
        assert_eq!(
            rerank_passage("manuals/plc/setup guide.pdf", "", "the body"),
            "manuals / plc / setup guide\n\nthe body"
        );
    }

    #[test]
    fn rerank_passage_normalizes_windows_separators() {
        assert_eq!(
            rerank_passage(r"manuals\plc\guide.pdf", "", "b"),
            "manuals / plc / guide\n\nb"
        );
    }

    #[test]
    fn rerank_passage_appends_whatever_location_the_chunker_recorded() {
        // The heading breadcrumb for Markdown/Office…
        assert_eq!(
            rerank_passage("notes/ops.md", "Networking > Gateways", "b"),
            "notes / ops > Networking > Gateways\n\nb"
        );
        // …and, deliberately unfiltered, every other extractor's own label. An allow-list of
        // "good" shapes would be a policy table that each new extractor silently falls out of.
        assert_eq!(
            rerank_passage("data/hosts.csv", "rows 201-300", "b"),
            "data / hosts > rows 201-300\n\nb"
        );
        assert_eq!(
            rerank_passage("diagrams/wiring.png", "(image)", "wiring"),
            "diagrams / wiring > (image)\n\nwiring"
        );
    }

    #[test]
    fn rerank_passage_keeps_the_body_verbatim() {
        let body = "  leading and trailing whitespace, and\na newline\n";
        let got = rerank_passage("a/b.md", "H", body);
        assert_eq!(got, format!("a / b > H\n\n{body}"));
        assert!(got.ends_with(body), "body was altered: {got:?}");
    }

    #[test]
    fn rerank_passage_strips_only_a_real_extension() {
        assert_eq!(rerank_passage("readme", "", "b"), "readme\n\nb");
        // `.v1_5` is not an extension (underscore), so the name stays whole.
        assert_eq!(rerank_passage("report.v1_5", "", "b"), "report.v1_5\n\nb");
    }

    #[test]
    fn rerank_passage_keeps_a_basename_that_is_only_an_extension() {
        // `.png` has no name in front of the dot, so stripping would leave an empty segment: the
        // provenance would vanish entirely, or double its separator once a folder is involved.
        assert_eq!(rerank_passage(".png", "", "b"), ".png\n\nb");
        assert_eq!(
            rerank_passage("diagrams/.png", "(image)", "b"),
            "diagrams / .png > (image)\n\nb"
        );
    }

    #[test]
    fn rerank_passage_caps_the_provenance_so_it_cannot_crowd_out_the_body() {
        // A breadcrumb is as deep as its document, and the scorer's window cuts the END of the
        // passage, so an uncapped head would truncate away the body it introduces. Multi-byte
        // headings also prove the cut lands on a character boundary rather than panicking.
        let deep = (1..40)
            .map(|i| format!("Überschrift {i}"))
            .collect::<Vec<_>>()
            .join(" > ");
        let got = rerank_passage("manuals/guide.md", &deep, "the body");
        assert!(
            got.starts_with("manuals / guide > Überschrift 1 > "),
            "document path lost: {got:?}"
        );
        assert!(got.ends_with("\n\nthe body"), "body lost: {got:?}");
        let head = got.split("\n\n").next().unwrap();
        assert!(
            head.chars().count() <= MAX_PROVENANCE_CHARS + 1,
            "head not capped: {} chars",
            head.chars().count()
        );
    }

    #[test]
    fn rerank_passage_without_a_path_is_the_body_alone() {
        assert_eq!(rerank_passage("", "", "just the body"), "just the body");
    }

    #[test]
    fn rerank_hits_scores_the_passage_with_its_provenance() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &ByProvenance, 10);
        assert_eq!(outcome, RerankOutcome::Applied);
        assert_eq!(
            out[0].location, "C",
            "the scorer never saw the provenance prefix"
        );
        assert_eq!(out[0].score, 5.0);
    }

    #[test]
    fn rerank_hits_reorders_by_descending_score() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &ByPath, 10);
        assert_eq!(outcome, RerankOutcome::Applied);
        let bodies: Vec<String> = out
            .iter()
            .map(|h| idx.read_chunk_by_ord(&h.path, h.ord).unwrap().unwrap().body)
            .collect();
        assert!(
            bodies[0].contains("gamma")
                && bodies[1].contains("beta")
                && bodies[2].contains("alpha"),
            "unexpected order: {bodies:?}"
        );
    }

    #[test]
    fn rerank_hits_carries_rerank_score_into_hit_score() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let (out, _) = rerank_hits(&idx, "swap", pool, &ByPath, 10);
        assert_eq!(out[0].score, 3.0); // top hit's score is the rerank logit, not BM25
    }

    #[test]
    fn rerank_hits_trims_to_top_n() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let (out, _) = rerank_hits(&idx, "swap", pool, &ByPath, 2);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn rerank_hits_fails_open_on_length_mismatch() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let expected = pool.clone();
        // MockReranker returns too few scores -> fail open to BM25 order.
        let (out, outcome) =
            rerank_hits(&idx, "swap", pool, &MockReranker { scores: vec![1.0] }, 10);
        assert_eq!(
            out.iter().map(|h| h.ord).collect::<Vec<_>>(),
            expected.iter().map(|h| h.ord).collect::<Vec<_>>()
        );
        // The count mismatch names both numbers: "3 scores for a pool of 1" and its reverse are
        // different defects, and a reason that says only "mismatch" cannot tell them apart.
        let RerankOutcome::FailedOpen(reason) = outcome else {
            panic!("a short score vector must not report Applied");
        };
        assert!(
            reason.contains('1') && reason.contains('3'),
            "reason should carry both lengths: {reason}"
        );
    }

    struct FailingReranker;
    impl Reranker for FailingReranker {
        fn rerank(&self, _q: &str, _p: &[&str]) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("boom")
        }
    }

    #[test]
    fn rerank_hits_fails_open_on_scorer_error() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let expected = pool.clone();
        // FailingReranker always errors -> fail open to BM25 order.
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &FailingReranker, 10);
        assert_eq!(
            out.iter().map(|h| h.ord).collect::<Vec<_>>(),
            expected.iter().map(|h| h.ord).collect::<Vec<_>>()
        );
        assert_eq!(
            outcome,
            RerankOutcome::FailedOpen("boom".to_string()),
            "the scorer's own error text is what makes a runtime failure diagnosable"
        );
    }

    #[test]
    fn retrieve_with_reports_not_reranked_when_the_scorer_dies() {
        let (_d, idx) = idx_with_pages();
        // The defect this pins: a reranker that loads and then fails on every call (what the
        // DirectML build does) used to return `reranked: true` with BM25 hits, so a broken engine
        // reported success and a measurement harness read its control arm as its treatment arm.
        let (hits, info) = retrieve_with(
            &idx,
            "swap",
            2,
            None,
            None,
            None,
            Some(&FailingReranker),
            50,
            &refresher(&noop_refresher(_d.path()), 0),
        )
        .unwrap();
        let base = idx.search_filtered("swap", 2, None, None, None).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.ord).collect::<Vec<_>>(),
            base.iter().map(|h| h.ord).collect::<Vec<_>>(),
            "serving still fails open to BM25 — that part is deliberate"
        );
        assert!(
            !info.reranked,
            "a failed rerank must not claim to have ranked"
        );
        assert_eq!(info.fallback.as_deref(), Some("boom"));
    }

    #[test]
    fn retrieve_with_reports_reranked_and_no_fallback_when_the_scorer_works() {
        let (_d, idx) = idx_with_pages();
        let (_hits, info) = retrieve_with(
            &idx,
            "swap",
            2,
            None,
            None,
            None,
            Some(&ByPath),
            50,
            &refresher(&noop_refresher(_d.path()), 0),
        )
        .unwrap();
        assert!(info.reranked);
        assert_eq!(info.fallback, None);
    }

    #[test]
    fn retrieve_with_none_reranker_is_identity() {
        let (_d, idx) = idx_with_pages();
        let (out, info) = retrieve_with(
            &idx,
            "swap",
            2,
            None,
            None,
            None,
            None,
            50,
            &refresher(&noop_refresher(_d.path()), 0),
        )
        .unwrap();
        let base = idx.search_filtered("swap", 2, None, None, None).unwrap();
        assert_eq!(
            out.iter().map(|h| h.ord).collect::<Vec<_>>(),
            base.iter().map(|h| h.ord).collect::<Vec<_>>()
        );
        assert!(!info.reranked);
    }

    #[test]
    fn retrieve_with_pool_smaller_than_limit_still_fills_limit() {
        let (_d, idx) = idx_with_pages();
        // pool_size 1 but limit 3 -> fetch max(1,3)=3, still return up to 3.
        let (out, _info) = retrieve_with(
            &idx,
            "swap",
            3,
            None,
            None,
            None,
            Some(&ByPath),
            1,
            &refresher(&noop_refresher(_d.path()), 0),
        )
        .unwrap();
        assert_eq!(out.len(), 3);
    }

    // Runs identically with the ORT engine feature ON or OFF: with it off `resolve_reranker` is
    // the always-`None` stub; with it on, `cfg.is_active()` hits the function's own early return
    // (an inactive config is off by default). Either way this proves the fail-open default.
    #[test]
    fn resolve_reranker_none_when_inactive() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::retrieve::config::RerankConfig::resolve(dir.path()); // off by default
        assert!(resolve_reranker(&cfg).is_none());
    }

    // Same as above but named for the burn build (runs identically under `--features nli-burn`,
    // where `resolve_reranker` is the burn arm — its own `cfg.is_active()` early return still
    // fires for an inactive config).
    #[test]
    fn resolve_reranker_none_when_inactive_burn_build() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::retrieve::config::RerankConfig::resolve(dir.path());
        assert!(resolve_reranker(&cfg).is_none());
    }

    /// Measured on the pilot's deployed `none`-row binary (2026-12-16): with
    /// `[rerank] scorer = "http"` pointed at a listener it could reach, the process sent NOTHING
    /// and printed nothing, while `kbx` from an engine row sent `POST /rerank` to the same port.
    /// The verifier side already says this (`gate::http_scorer_missing_message`); the reranker
    /// stayed silent, so an operator who configured a remote reranker saw plain BM25 and no hint.
    #[cfg(not(feature = "http-scorer"))]
    #[test]
    fn a_build_without_the_http_client_says_so_when_rerank_asks_for_it() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("ontology.toml"),
            "[rerank]
enabled=true
scorer=\"http\"
endpoint=\"http://gpu:8080\"
",
        )
        .unwrap();
        let mut cfg = crate::retrieve::config::RerankConfig::resolve(&g);
        let msg = http_scorer_missing_message(&cfg).expect("must report it");
        assert!(
            msg.contains("http-scorer"),
            "names the missing feature: {msg}"
        );
        assert!(msg.contains("http://gpu:8080"), "names the endpoint: {msg}");

        cfg.scorer = Some("in_process".into());
        assert!(
            http_scorer_missing_message(&cfg).is_none(),
            "only the configuration that asks for HTTP is affected"
        );
        cfg.scorer = None;
        assert!(http_scorer_missing_message(&cfg).is_none());
    }

    #[cfg(feature = "http-scorer")]
    #[test]
    fn resolve_reranker_builds_http_when_enabled_http_and_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("ontology.toml"),
            "[rerank]\nenabled=true\nscorer=\"http\"\nendpoint=\"http://gpu:8080\"\n",
        )
        .unwrap();
        let cfg = crate::retrieve::config::RerankConfig::resolve(&g);
        assert!(resolve_reranker(&cfg).is_some());
    }

    #[cfg(feature = "http-scorer")]
    #[test]
    fn resolve_reranker_fails_open_to_none_on_unknown_backend() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        // http + endpoint set, but a typo'd backend -> invalid wire shape -> fail-open to BM25.
        std::fs::write(
            g.join("ontology.toml"),
            "[rerank]\nenabled=true\nscorer=\"http\"\nendpoint=\"http://gpu:8080\"\n\
             backend=\"vlm\"\n",
        )
        .unwrap();
        let cfg = crate::retrieve::config::RerankConfig::resolve(&g);
        assert!(resolve_reranker(&cfg).is_none());
    }

    #[test]
    fn retrieve_without_config_matches_search_filtered() {
        let (_d, idx) = idx_with_pages();
        let dir = tempfile::tempdir().unwrap(); // no [rerank] ontology -> inactive
        let (out, info) = retrieve(
            &idx,
            dir.path(),
            "swap",
            2,
            None,
            None,
            None,
            &refresher(&noop_refresher(dir.path()), 0),
        )
        .unwrap();
        let base = idx.search_filtered("swap", 2, None, None, None).unwrap();
        assert_eq!(
            out.iter().map(|h| h.ord).collect::<Vec<_>>(),
            base.iter().map(|h| h.ord).collect::<Vec<_>>()
        );
        assert!(!info.reranked);
    }

    #[test]
    fn resolve_reranker_none_when_enabled_but_model_dir_missing() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        // enabled + in_process but points at a nonexistent model dir -> load fails -> None
        // (fail-open).
        std::fs::write(
            g.join("ontology.toml"),
            "[rerank]\nenabled=true\nscorer=\"in_process\"\nmodel_dir=\"/no/such/dir\"\n",
        )
        .unwrap();
        let cfg = crate::retrieve::config::RerankConfig::resolve(&g);
        assert!(resolve_reranker(&cfg).is_none());
    }

    /// The reranker's probability rides on every reranked hit; the native score and the order are
    /// untouched, and the BM25 reading the pool carried in survives the rerank unchanged.
    #[test]
    fn rerank_sets_rel_rerank_and_keeps_rel_bm25_from_the_pool() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let bm25_by_ord: std::collections::HashMap<u64, f32> =
            pool.iter().map(|h| (h.ord, h.rel_bm25)).collect();
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &ByPath, 10);
        assert_eq!(outcome, RerankOutcome::Applied);
        for h in &out {
            let p = h.rel_rerank.expect("reranked by a logit scorer");
            assert!((0.0..=1.0).contains(&p), "{p}");
            assert_eq!(
                p,
                sigmoid(h.score),
                "rel_rerank is sigmoid of the native logit"
            );
            assert_eq!(
                h.rel_bm25, bm25_by_ord[&h.ord],
                "pool value kept, not recomputed"
            );
        }
        // Same order as sorting by the native score (sigmoid is monotone).
        let scores: Vec<f32> = out.iter().map(|h| h.score).collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
    }

    #[test]
    fn sigmoid_is_a_probability_that_preserves_order() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(7.35) - 0.9994).abs() < 1e-3, "{}", sigmoid(7.35));
        assert!(sigmoid(-11.04) < 2e-5, "{}", sigmoid(-11.04));
        assert_eq!(sigmoid(20.0), 1.0, "f32 saturates to exactly 1 above ~17");
        // The other end is NOT symmetric: exactly 0.0 needs e^-x to overflow f32 (x <~ -88).
        assert!(
            sigmoid(-20.0) > 0.0 && sigmoid(-20.0) < 1e-8,
            "{}",
            sigmoid(-20.0)
        );
        assert_eq!(
            sigmoid(-100.0),
            0.0,
            "f32 reaches exactly 0 only past the exp overflow"
        );
        assert!(sigmoid(1.0) > sigmoid(0.9));
    }

    /// A scorer whose numbers are not logits (the hosted Cohere/Jina APIs) still orders the pool,
    /// but no probability is invented for it.
    struct NoLogits;
    impl Reranker for NoLogits {
        fn rerank(&self, _q: &str, p: &[&str]) -> anyhow::Result<Vec<f32>> {
            Ok((0..p.len()).map(|i| 0.9 - 0.1 * i as f32).collect())
        }
        fn emits_logits(&self) -> bool {
            false
        }
    }

    #[test]
    fn a_non_logit_scorer_orders_but_leaves_rel_rerank_none() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &NoLogits, 10);
        assert_eq!(outcome, RerankOutcome::Applied);
        assert!(out.iter().all(|h| h.rel_rerank.is_none()), "{out:?}");
        assert!(out.iter().all(|h| h.rel_bm25 > 0.0));
    }

    /// Fail-open keeps the BM25 pool's readings and sets nothing.
    #[test]
    fn fail_open_keeps_rel_bm25_and_sets_no_rel_rerank() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let expected: Vec<(u64, f32)> = pool.iter().map(|h| (h.ord, h.rel_bm25)).collect();
        let short = MockReranker { scores: vec![1.0] }; // wrong count -> fail-open
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &short, 10);
        assert!(matches!(outcome, RerankOutcome::FailedOpen(_)));
        assert_eq!(
            out.iter().map(|h| (h.ord, h.rel_bm25)).collect::<Vec<_>>(),
            expected
        );
        assert!(out.iter().all(|h| h.rel_rerank.is_none()));
    }

    /// A NaN must never reach the sort or become a probability.
    #[test]
    fn a_non_finite_score_fails_the_rerank_open() {
        let (_d, idx) = idx_with_pages();
        let pool = idx.search_filtered("swap", 10, None, None, None).unwrap();
        let n = pool.len();
        assert!(n >= 2, "fixture must give a pool to corrupt");
        let mut scores = vec![1.0; n];
        scores[0] = f32::NAN;
        let bad = MockReranker { scores };
        let expected_ords: Vec<u64> = pool.iter().map(|h| h.ord).collect();
        let (out, outcome) = rerank_hits(&idx, "swap", pool, &bad, 10);
        match outcome {
            RerankOutcome::FailedOpen(reason) => {
                assert!(reason.contains("non-finite"), "{reason}")
            }
            other => panic!("expected fail-open, got {other:?}"),
        }
        assert_eq!(
            out.iter().map(|h| h.ord).collect::<Vec<_>>(),
            expected_ords,
            "BM25 order kept"
        );
        assert!(out.iter().all(|h| h.rel_rerank.is_none()));
    }

    /// The measured case: one document filed in two folders answers with the same words, costing a
    /// slot of the window that a different document could have used. 22 of 277 slots on a real
    /// forms corpus; 0 of 3949 on the kb-abac question set, so there is nothing to regress there.
    #[test]
    fn identical_text_keeps_one_slot_and_carries_the_other_path() {
        let hit = |path: &str, ord: u64| RankedHit {
            path: path.to_string(),
            location: String::new(),
            file_type: "md".into(),
            ord,
            snippet: String::new(),
            score: 1.0,
            rel_bm25: 1.0,
            rel_rerank: None,
            same_text: Vec::new(),
        };
        let out = collapse_same_text(vec![
            (hit("a/form.md", 1), "the  same\nwords".to_string()),
            (hit("b/form.md", 1), "the same words".to_string()),
            (hit("c/other.md", 2), "something else".to_string()),
        ]);

        assert_eq!(out.len(), 2, "the copy is gone: {out:?}");
        assert_eq!(out[0].path, "a/form.md", "the better-ranked copy survives");
        assert_eq!(
            out[0].same_text,
            vec!["b/form.md#1"],
            "and answers for the one it stands in for"
        );
        assert_eq!(out[1].path, "c/other.md", "the unrelated hit is untouched");
        assert!(out[1].same_text.is_empty());
    }

    /// The edge that would have been a data-loss bug: a scan-only PDF keeps ONE EMPTY chunk per
    /// physical page, so empty text must never be treated as "the same text" — collapsing it would
    /// reduce a scanned manual to a single page in every result it appears in.
    #[test]
    fn empty_chunks_never_collapse_into_each_other() {
        let page = |ord: u64| RankedHit {
            path: "scan.pdf".to_string(),
            location: String::new(),
            file_type: "pdf".into(),
            ord,
            snippet: String::new(),
            score: 1.0,
            rel_bm25: 1.0,
            rel_rerank: None,
            same_text: Vec::new(),
        };
        let out = collapse_same_text(vec![
            (page(1), String::new()),
            (page(2), "   \n  ".to_string()),
            (page(3), String::new()),
        ]);

        assert_eq!(out.len(), 3, "every physical page stays addressable");
        assert!(out.iter().all(|h| h.same_text.is_empty()));
    }

    #[test]
    fn the_normalisation_is_whitespace_only() {
        assert_eq!(same_text_key(" a \n b\t c "), "a b c");
        assert_ne!(
            same_text_key("Case"),
            same_text_key("case"),
            "no case folding: different text is different"
        );
        assert_ne!(
            same_text_key("a, b"),
            same_text_key("a b"),
            "no punctuation stripping either"
        );
    }

    /// Acceptance, end to end through the production entry: two files whose text is identical plus
    /// one unrelated file. The window must spend one slot on the pair, name the dropped copy on the
    /// survivor's struct, and give the freed slot to the third document.
    #[test]
    fn retrieve_collapses_a_duplicate_and_backfills_the_freed_slot() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let doc = |path: &str, text: &str| {
            Chunk::nested(PathBuf::from(path), "md".into(), vec![], text.into())
        };
        idx.write_chunks(&[
            doc("one/form.md", "swap the valve before service"),
            doc("two/form.md", "swap the valve before service"),
            doc("three/other.md", "swap the filter after service"),
        ])
        .unwrap();

        // Window of 2: without collapsing, the two copies fill it and the third document — a
        // different answer to the same query — never appears.
        let (hits, info) = retrieve_with(
            &idx,
            "swap service",
            2,
            None,
            None,
            None,
            None,
            0,
            &refresher(&noop_refresher(dir.path()), 0),
        )
        .unwrap();

        assert!(!info.reranked, "this is the plain BM25 path");
        let paths: Vec<&str> = hits.iter().map(|h| h.path.as_str()).collect();
        assert_eq!(hits.len(), 2, "the window is still full: {paths:?}");
        assert_eq!(
            paths.iter().filter(|p| p.ends_with("form.md")).count(),
            1,
            "one slot for the pair, not two: {paths:?}"
        );
        assert!(
            paths.contains(&"three/other.md"),
            "the freed slot went to the third document: {paths:?}"
        );
        let survivor = hits.iter().find(|h| h.path.ends_with("form.md")).unwrap();
        assert_eq!(
            survivor.same_text.len(),
            1,
            "the dropped copy travels on the struct, not only in rendered text: {:?}",
            survivor.same_text
        );
        assert!(survivor.same_text[0].ends_with("form.md#1"));
    }
}
