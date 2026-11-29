//! `kbx build` stage 1 — agentic STATED fact-extraction over a single document (Task 5 of the
//! `kbx build` pipeline). Later stages (cross-doc merge, generalization, ...) live alongside
//! this module as siblings once they land.
//!
//! This module also wires all four stages into `run_build` (Task 10) — the orchestrator behind
//! the `kbx build` subcommand.

pub mod candidates;
pub mod chunks;
pub mod extract;
pub mod finalize;
pub mod incremental;
pub mod judge;

pub use candidates::{candidate_groups, CandidateGroup};
pub use chunks::chunk_text;
pub use extract::{extract_doc, ExtractStats};
pub use finalize::finalize;
pub use incremental::{compute_delta, drop_doc_nodes, Delta};
pub use judge::{judge_group, run_judge, JudgeStats};

use crate::backend::accounting::{
    cache_is_estimated, reset_resamples, reset_tokens, token_summary,
};
use crate::backend::progress::StatusTicker;
use crate::checkpoint::Checkpoint;
use crate::lab::LabConfig;
use crate::parallel::{run_units_parallel, GraphWriter};
use crate::workspace::KbxPaths;
use anyhow::{Context, Result};
use clap::ValueEnum;
use glossa::graph::ontology::Ontology;
use glossa::graph::store::GraphStore;
use glossa::index::store::DocIndex;
use indicatif::ProgressBar;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Fallback for `chunks_per_round` when neither a CLI flag nor `lab.toml`'s `[tuning]
/// chunks_per_round` overrides it. Single source of truth `run_build` resolves against AND this
/// module's own default-value test asserts against, so drift between the two can't happen
/// silently (mirrors `reason::run::DEFAULT_FANOUT_MAX`'s rationale).
const DEFAULT_CHUNKS_PER_ROUND: usize = 3;

/// Fallback worker-pool size for the extract stage when neither `--jobs` nor `lab.toml`'s
/// `[tuning] jobs_build` overrides it. Same single-source-of-truth rationale as
/// `DEFAULT_CHUNKS_PER_ROUND`.
const DEFAULT_JOBS: usize = 3;

/// Which stage(s) of the build pipeline a `kbx build` invocation should run. `All` (the clap
/// default) runs every stage, in pipeline order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BuildStage {
    Extract,
    Candidates,
    Judge,
    Finalize,
    All,
}

/// CLI-level options for `kbx build`, folded from `Cmd::Build`'s clap fields.
#[derive(Debug, Clone)]
pub struct BuildOpts {
    pub stage: BuildStage,
    /// Restrict extraction to a single document (its structural-graph `Document` node id, i.e.
    /// its corpus-relative path).
    pub doc: Option<String>,
    /// Only extract the first N enumerated documents.
    pub limit: Option<usize>,
    /// Bypass the incremental extract-list narrowing: extract EVERY enumerated document (not
    /// just NEW/CHANGED) and clear the run's judge checkpoint first, so every candidate pair is
    /// re-judged too — a true full rebuild. Gone-doc nodes are still dropped either way (see
    /// `run_build`'s extract stage) since a gone doc never comes back.
    pub force: bool,
    /// Skip units (documents for extract, pairs for judge) already recorded done in the build
    /// checkpoint.
    pub resume: bool,
    /// Never draw the progress bar, even on a TTY.
    pub no_progress: bool,
    /// Size guard (stage 3, prompt-fit not recall): cap the number of facts fed to a single
    /// group-judge model call. A group whose entity has more member facts than this is judged on
    /// only the first `bridge_max_facts` (deterministic order), with the truncation logged — see
    /// `judge::cap_facts`. `0` is treated as "no cap".
    pub bridge_max_facts: usize,
    /// Feed the images `read` returns (page rasters / embedded figures) to the extraction model
    /// as vision input, so scanned/image-only content can still yield grounded facts. OFF by
    /// default: the text-only extraction path stays byte-identical to today, and images are large
    /// on the wire. Threaded straight into `extract_doc`.
    pub vision: bool,
    /// Sampling temperature for the extract-stage model call. Higher values trade determinism for
    /// recall breadth over ambiguous/underspecified passages.
    pub build_temp: f64,
    /// Number of chunks folded into a single extract-stage model call (prompt-fit knob, mirrors
    /// `bridge_max_facts` for the judge stage). `None` defers to `lab.toml`'s `[tuning]
    /// chunks_per_round`, then `DEFAULT_CHUNKS_PER_ROUND` (3) — resolved in `run_build`.
    pub chunks_per_round: Option<usize>,
    /// Agent-loop round cap for the extract stage (per document round). `None` defers to
    /// `lab.toml`'s `[tuning] max_rounds`, then `build::extract::DEFAULT_MAX_ROUNDS` (30) —
    /// resolved in `run_build`.
    pub max_rounds: Option<usize>,
    /// Worker-pool size for the extract stage. `None` defers to `lab.toml`'s `[tuning]
    /// jobs_build`, then `DEFAULT_JOBS` (3) — resolved in `run_build`. Stored for now; the
    /// worker pool itself lands in a later task (see `parallel::run_units_parallel`).
    pub jobs: Option<usize>,
    /// One-off reasoning-scope denylist substrings from `--exclude` (repeatable), MERGED with
    /// `lab.toml`'s durable `[tuning] reasoning_exclude`.
    pub exclude: Vec<String>,
    /// Reasoning-scope allowlist substrings from `--only` (repeatable): when non-empty, mine ONLY
    /// docs whose path contains one of these (after `--exclude`). Empty = every non-excluded doc.
    pub only: Vec<String>,
}

impl Default for BuildOpts {
    fn default() -> Self {
        BuildOpts {
            stage: BuildStage::All,
            doc: None,
            limit: None,
            force: false,
            resume: false,
            no_progress: false,
            bridge_max_facts: 0,
            vision: false,
            build_temp: 0.8,
            chunks_per_round: None,
            max_rounds: None,
            jobs: None,
            exclude: Vec::new(),
            only: Vec::new(),
        }
    }
}

/// indicatif progress bar over `len` units — delegates to the shared `glossa::cli_fmt::progress_bar`
/// factory (hidden when `no_progress` is set or stderr isn't a TTY). A `StatusTicker` (started by
/// the caller) owns BOTH `{prefix}` — the live debounced activity word at the front, replacing any
/// static stage label — and `{msg}` — the ETA + token/resample "service" counters — for the loop's
/// scope, redrawn on its own timer so `{msg}` renders after the elapsed/ETA time.
fn progress_bar(len: usize, no_progress: bool) -> ProgressBar {
    glossa::cli_fmt::progress_bar(len as u64, no_progress)
}

/// Corpus-relative paths of every structural `Document` node in the graph, sorted for
/// deterministic enumeration order (sqlite row order isn't guaranteed).
pub(crate) fn enumerate_docs(g: &GraphStore) -> Result<Vec<String>> {
    let mut docs: Vec<String> = g
        .all_nodes()
        .context("listing nodes to enumerate documents")?
        .into_iter()
        .filter(|n| n.node_type == "Document")
        .map(|n| n.id)
        .collect();
    docs.sort();
    Ok(docs)
}

/// The document part of a `MENTIONS` edge target: a raw `<path>#<ord>` string with the ordinal
/// peeled off the RIGHT, falling back to the whole string when there is no `#` at all.
///
/// One function because three modules used to carry this line each (`candidates`, `chunks`,
/// `incremental`) and they had DRIFTED: two peeled from the right, one from the left, which
/// truncates any path containing a `#`. The split also hid a behaviour difference — `candidates`
/// read only a node's first `MENTIONS` edge while `incremental` read them all — so keep the
/// peeling in one place and the differing per-caller shape (set vs list) at the call site.
pub(crate) fn mention_doc(target: &str) -> String {
    target
        .rsplit_once('#')
        .map(|(path, _)| path.to_string())
        .unwrap_or_else(|| target.to_string())
}

/// Per-doc progress weight for the extract bar: `doc`'s indexed chunk count from `chunk_counts`
/// (built via `DocIndex::iter_chunks`, keyed by the same corpus-relative path `enumerate_docs`
/// uses for Document node ids — both derive from the same `Chunk::doc_path`, so a doc present in
/// the index matches exactly). Falls back to `1` — never `0` — when `doc` is absent from the map
/// (an empty document, or one not yet indexed), so the bar always advances instead of stalling.
pub(crate) fn extract_doc_weight(doc: &str, chunk_counts: &HashMap<String, usize>) -> usize {
    chunk_counts.get(doc).copied().unwrap_or(1).max(1)
}

/// Total progress units for the extract bar = sum of each doc's chunk weight (`extract_doc_weight`)
/// over `docs` — a 20-chunk doc advances the bar by 20, not 1, so `[pos/len]`/elapsed/ETA track
/// actual extraction work instead of a per-document tick. Empty `docs` sums to `0`; the caller
/// guards the bar length with `.max(1)` so a length-0 bar can't stall indicator progress.
pub(crate) fn extract_total_chunks(
    docs: &[String],
    chunk_counts: &HashMap<String, usize>,
) -> usize {
    docs.iter()
        .map(|d| extract_doc_weight(d, chunk_counts))
        .sum()
}

/// How much of a `run_build` pass actually did — the outcome of the incremental gate plus the
/// judge stage, inspectable by callers (tests, the CLI summary) instead of only printed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuildReport {
    /// Corpus-relative paths of every document `extract_doc` actually ran over this pass, in
    /// enumeration order. Empty when the Extract stage didn't run at all (e.g. `--stage judge`).
    pub docs_extracted: Vec<String>,
    /// Candidate groups the Judge stage actually sent to the model this pass (mirrors
    /// `JudgeStats::judged`; a group already checkpointed from a prior run doesn't count). Zero
    /// when the Judge stage didn't run at all.
    pub groups_judged: usize,
}

/// Model-free selection of which docs `run_build`'s extract stage processes this pass:
/// `force` bypasses the delta entirely — every doc in `all_docs`; otherwise NEW ∪ CHANGED from
/// `delta`, restricted to (and order-preserving from) `all_docs` so a doc the delta names but
/// `all_docs` no longer enumerates can't sneak into the extract list. Pure and model-free by
/// design — the one piece of the incremental-gate logic this task can unit-test without a live
/// model (`--stage extract` itself cannot be).
pub fn plan_extract(delta: &Delta, force: bool, all_docs: &[String]) -> Vec<String> {
    if force {
        return all_docs.to_vec();
    }
    let wanted: HashSet<&String> = delta.new.iter().chain(delta.changed.iter()).collect();
    all_docs
        .iter()
        .filter(|d| wanted.contains(d))
        .cloned()
        .collect()
}

/// Clear a build run's persistent checkpoint (`run_dir/done/`) — `--force`'s "true full rebuild"
/// half: without this, the judge stage's `judge:{a}#{b}` marks from a prior run would keep every
/// already-judged pair skipped even though the caller asked to redo everything. A no-op when the
/// checkpoint dir doesn't exist yet (first-ever build).
fn clear_checkpoint(run_dir: &Path) -> Result<()> {
    let done_dir = run_dir.join("done");
    if done_dir.exists() {
        std::fs::remove_dir_all(&done_dir)
            .with_context(|| format!("clearing checkpoint {}", done_dir.display()))?;
    }
    Ok(())
}

/// Orchestrate the `kbx build` pipeline over the corpus at `paths.root`: extract -> candidates ->
/// judge -> finalize, running only the stage(s) `opts.stage` selects (`All` runs all four in
/// order). Execution order: resolve the ontology (never fails — defaults when no
/// `ontology.toml`), ensure the corpus is indexed (structural `Document`/`Section` nodes + chunks
/// that every stage depends on), open the build checkpoint, then run each selected stage in turn.
/// `lab.toml` and the `builder.md`/`bridge.md` prompts are LAZY-loaded, one per stage, only when
/// that stage is actually selected: Extract needs `lab` + `builder.md`; Judge needs `lab` +
/// `bridge.md`; Candidates and Finalize need neither. This means `--stage finalize` or
/// `--stage candidates` runs on an indexed corpus with no `.glossa/kbx/` prompt files present at
/// all — only Extract/Judge (which call a model) require a scaffolded workspace.
/// Reasoning-scope filter over the doc list. `exclude` = denylist: drop any doc whose corpus-relative
/// path CONTAINS an exclude substring (generic vendor refs — never mined into the reasoning graph).
/// `only` = allowlist: when non-empty, keep ONLY docs matching an `only` substring (scope a build/
/// densify to a subset). Exclude wins over only. Returns `(kept_docs, dropped_count)`; both empty is a
/// no-op. Substring match mirrors `kb graph prune --source`, so one pattern cleans an old graph and
/// scopes a fresh build.
pub(crate) fn apply_reasoning_scope(
    docs: Vec<String>,
    exclude: &[String],
    only: &[String],
) -> (Vec<String>, usize) {
    if exclude.is_empty() && only.is_empty() {
        return (docs, 0);
    }
    let before = docs.len();
    let kept: Vec<String> = docs
        .into_iter()
        .filter(|d| !exclude.iter().any(|p| d.contains(p)))
        .filter(|d| only.is_empty() || only.iter().any(|p| d.contains(p)))
        .collect();
    let dropped = before - kept.len();
    (kept, dropped)
}

pub fn run_build(paths: KbxPaths, opts: BuildOpts) -> Result<BuildReport> {
    let ontology = Ontology::load_or_default(&paths.root);

    // Incremental — a no-op if the corpus is already fully indexed. Guarantees the structural
    // Document/Section nodes and chunks that extraction/candidates/judge all depend on exist.
    glossa::index::store::index_dir(&paths.root, false).context("indexing corpus")?;

    // Build state lives under a single, stable `runs/build/` dir: unlike `kbx eval`'s per-tag
    // run history, one corpus has exactly one in-progress build to resume/checkpoint.
    let run_dir = paths.runs.join("build");
    // `--force` = a true full rebuild: clear the checkpoint BEFORE it's (re)opened below, so
    // every `judge:{a}#{b}` (and `extract:{doc}`) mark from a prior run is gone and nothing gets
    // skipped.
    if opts.force {
        clear_checkpoint(&run_dir).context("clearing build checkpoint for --force")?;
    }
    let cp = Checkpoint::open(&run_dir).context("open build checkpoint")?;
    let mut report = BuildReport::default();

    let run_extract = matches!(opts.stage, BuildStage::All | BuildStage::Extract);
    let run_candidates_stage = matches!(opts.stage, BuildStage::All | BuildStage::Candidates);
    let run_judge_stage = matches!(opts.stage, BuildStage::All | BuildStage::Judge);
    let run_finalize_stage = matches!(opts.stage, BuildStage::All | BuildStage::Finalize);

    if run_extract {
        let lab = LabConfig::load_at(&paths.lab)
            .with_context(|| format!("loading {}", paths.lab.display()))?;
        let builder_md = std::fs::read_to_string(&paths.builder)
            .with_context(|| format!("reading {}", paths.builder.display()))?;

        // Precedence: CLI flag > lab.toml `[tuning]` > built-in default (see `crate::lab::resolve`).
        let chunks_per_round = crate::lab::resolve(
            opts.chunks_per_round,
            lab.tuning.chunks_per_round,
            DEFAULT_CHUNKS_PER_ROUND,
        );
        let max_rounds = crate::lab::resolve(
            opts.max_rounds,
            lab.tuning.max_rounds,
            extract::DEFAULT_MAX_ROUNDS,
        );
        // Worker-pool size for the extract stage: CLI > lab.toml `[tuning] jobs_build` > 3,
        // clamped to at least 1 — drives the per-doc extract loop below via `run_units_parallel`.
        let jobs = crate::lab::resolve(opts.jobs, lab.tuning.jobs_build, DEFAULT_JOBS).max(1);

        // A fresh, short-lived handle, dropped immediately after enumeration — the real
        // extraction-loop `GraphStore` (shared via `GraphWriter` across the worker pool) is opened
        // fresh below, once the delta/drop step has run.
        let mut docs = {
            let g = GraphStore::open(&paths.root).context("open graph store to enumerate docs")?;
            enumerate_docs(&g)?
        };

        // Reasoning-scope denylist: drop generic-reference docs BEFORE extraction so they never
        // become reasoning nodes (the CODESYS-SDK-as-junk-Resolutions problem). Substring match on
        // the corpus-relative path, matching `kb graph prune --source`. `build` is the sole creator
        // of grounded terminals from docs, so excluding here also scopes `reason`/`distil`.
        // Config denylist + any one-off `--exclude`, then the optional `--only` allowlist.
        let exclude: Vec<String> = lab
            .tuning
            .reasoning_exclude
            .iter()
            .chain(&opts.exclude)
            .cloned()
            .collect();
        let only: Vec<String> = lab
            .tuning
            .reasoning_only
            .iter()
            .chain(&opts.only)
            .cloned()
            .collect();
        let dropped;
        (docs, dropped) = apply_reasoning_scope(docs, &exclude, &only);
        if dropped > 0 {
            eprintln!(
                "kbx build: reasoning-scope dropped {dropped} document(s) (exclude={exclude:?} only={only:?})"
            );
        }

        // Incremental gate: compute the new/changed delta against the reasoning graph already
        // built, narrow `docs` to the FINAL extract list (NEW ∪ CHANGED, or every enumerated doc
        // under `--force`) via `plan_extract`, THEN apply `--doc`/`--limit`. This gate is a pure
        // SPEED optimization — it decides only what to re-visit, NEVER what to remove.
        //
        // `build` ONLY CONSTRUCTS. It never deletes graph nodes — not for GONE docs, not for
        // CHANGED docs, not under `--force`. An earlier design dropped a doc's reasoning nodes
        // up front (before extraction, non-atomically) so a re-extract would replace them; a run
        // killed/crashed between the drop and the re-extract then lost those nodes for good, and a
        // delta that mis-flagged unchanged docs turned an accidental `kbx build` into a silent
        // wipe of the whole reasoning layer. Removing stale/dangling/orphaned nodes is the job of
        // `kb graph doctor`/`prune` alone — explicit, gated, opt-in (see `graph::doctor`). Build
        // is idempotent-additive: `ops::graph_upsert` writes by node key, so a re-visit tops up
        // what's missing without duplicating, and an edited doc's now-stale nodes surface in
        // doctor's `stale`/`dangling` buckets for a deliberate cleanup — never here.
        let idx = DocIndex::open_or_create(&paths.root).context("open doc index for delta")?;
        let g = GraphStore::open(&paths.root).context("open graph store for delta")?;
        let delta = compute_delta(&paths.root, &idx, &g)?;
        drop(g);

        docs = plan_extract(&delta, opts.force, &docs);
        if let Some(d) = &opts.doc {
            docs.retain(|p| p == d);
        }
        if let Some(n) = opts.limit {
            docs.truncate(n);
        }

        // Extraction shares ONE `GraphStore` (wrapped in a `GraphWriter`) across every worker in
        // the pool, instead of each document opening its own connection against `graph.sqlite` —
        // mirrors `reason::run::run_reason_at`'s `GraphWriter` wiring (Task 4). `idx` (opened above
        // for the delta) is reused as-is: reads go straight through it (tantivy's `IndexReader` is
        // safe for concurrent readers, no lock needed — unlike `GraphStore`'s reads, which funnel
        // through its own connection mutex; see `GraphWriter::store`'s doc comment).
        let g = Arc::new(GraphStore::open(&paths.root).context("open graph store for extract")?);
        let writer = GraphWriter::new(Arc::clone(&g), paths.root.clone());

        // Weight the bar by chunk, not by document: a huge document is otherwise one tick and
        // the bar/ETA lie on a mixed-size corpus. `idx` (opened above for the delta) already has
        // every indexed chunk, keyed by the same corpus-relative path as `docs`' entries (see
        // `extract_doc_weight`) — one extra `iter_chunks` pass builds the count map up front.
        let mut chunk_counts: HashMap<String, usize> = HashMap::new();
        idx.iter_chunks(|path, _ord, _kind, _text| {
            *chunk_counts.entry(path.to_string()).or_default() += 1;
        })
        .context("counting chunks per doc for extract-bar weights")?;
        let total_chunks = extract_total_chunks(&docs, &chunk_counts);

        reset_tokens();
        reset_resamples();
        let pb = progress_bar(total_chunks.max(1), opts.no_progress);
        // One static stage word at the front for the whole extract pass; the ticker owns only
        // `{msg}` (ETA + tokens/resamples).
        pb.set_prefix("building");
        let ticker = StatusTicker::start(&pb);

        // Pre-filter (single-threaded, order-preserving): a doc already recorded done under
        // `--resume` is skipped and accounted for in the bar right here — identical to what the
        // old sequential loop did inline — BEFORE any doc is handed to the worker pool. The pool
        // then only ever sees docs that must actually run, so `is_done`'s checkpoint read never
        // needs to be reasoned about under concurrency (mirrors `reason::run::run_reason_at`'s
        // pre-filter).
        let mut to_run: Vec<String> = Vec::with_capacity(docs.len());
        for doc in &docs {
            let unit_id = format!("extract:{doc}");
            if opts.resume && cp.is_done(&unit_id) {
                pb.inc(extract_doc_weight(doc, &chunk_counts) as u64);
                continue;
            }
            to_run.push(doc.clone());
        }

        // `lmstudio_chat` reads the sampling temperature from `KB_EVAL_TEMP`; set it ONCE here,
        // before the worker pool is spawned below — every worker calls `extract_doc` with the
        // SAME `opts.build_temp` for the whole run, so a single write covers them all. Setting it
        // per-worker (the old placement, inside `extract_doc`) would race N threads on a
        // process-global env var, which is UB even though every writer agrees on the value.
        std::env::set_var("KB_EVAL_TEMP", opts.build_temp.to_string());

        // Each doc's progress is driven entirely by `extract_doc`'s own per-round callback plus
        // the gap top-up below, so `run_units_parallel`'s own post-work `pb.inc(weight)` must be a
        // no-op here (`weight` always 0) — unlike `reason`'s seed loop, which has no sub-unit
        // granularity and so lets `run_units_parallel` own the bar entirely. `--jobs 1` runs this
        // same closure inline, in `docs` order, byte-for-byte the old sequential loop.
        let results = run_units_parallel(
            to_run,
            jobs,
            &pb,
            |_doc| 0u64,
            |doc: &String| -> Result<(String, ExtractStats)> {
                // Advance the bar WITHIN the doc via extract_doc's per-round callback (real chunks
                // covered), so a large doc on a slow model shows steady motion instead of sitting
                // at one value until it finishes. `covered` tracks what the callback advanced so
                // the per-doc total can be reconciled to this doc's weight below.
                let w = extract_doc_weight(doc, &chunk_counts) as u64;
                let mut covered = 0u64;
                let stats = extract_doc(
                    &lab,
                    &builder_md,
                    &ontology,
                    doc,
                    opts.build_temp,
                    chunks_per_round,
                    opts.vision,
                    max_rounds,
                    &writer,
                    &idx,
                    |n| {
                        covered += n;
                        pb.inc(n);
                    },
                    |line| pb.println(line),
                )
                .with_context(|| format!("extracting {doc}"))?;
                cp.mark(&format!("extract:{doc}"), "done")
                    .with_context(|| format!("marking extract:{doc} done"))?;
                // Top up any gap so the bar stays aligned to this doc's weight even when covered
                // ordinals differ from the chunk count (indicatif clamps a slight overshoot).
                if covered < w {
                    pb.inc(w - covered);
                }
                Ok((doc.clone(), stats))
            },
        )?;

        let mut total = ExtractStats::default();
        for (doc, stats) in results {
            total.nodes += stats.nodes;
            total.mentions += stats.mentions;
            report.docs_extracted.push(doc);
        }
        drop(ticker); // stop before finish_and_clear so it can't redraw a message onto a cleared bar
        pb.finish_and_clear();
        // Doc count lives ONLY in the trailing `docs_extracted` summary pair (kbx.rs) — this line
        // reports the detail that summary doesn't carry (chunks/nodes/mentions), not the doc total.
        println!(
            "extract: {} chunk(s), {} node(s), {} mention edge(s)",
            total_chunks, total.nodes, total.mentions
        );
        let footnote = if cache_is_estimated() {
            " (cache estimated from prompt re-send)"
        } else {
            ""
        };
        println!("tokens: {}{footnote}", token_summary());
    }

    if run_candidates_stage || run_judge_stage {
        // Re-open fresh: extraction (if it ran above) wrote through its own connections.
        let g = GraphStore::open(&paths.root).context("open graph store for candidates/judge")?;
        let groups = candidate_groups(&g).context("computing cross-doc candidate groups")?;
        if run_candidates_stage {
            let total_facts: usize = groups.iter().map(|gr| gr.members.len()).sum();
            println!(
                "candidates: {} cross-doc group(s), {} fact(s)",
                groups.len(),
                total_facts
            );
        }

        if run_judge_stage {
            let lab = LabConfig::load_at(&paths.lab)
                .with_context(|| format!("loading {}", paths.lab.display()))?;
            let bridge_md = std::fs::read_to_string(&paths.bridge)
                .with_context(|| format!("reading {}", paths.bridge.display()))?;

            let idx = DocIndex::open_or_create(&paths.root).context("open doc index")?;
            reset_tokens();
            reset_resamples();
            let pb = progress_bar(groups.len(), opts.no_progress);
            // One static stage word at the front for the whole judge pass; the ticker owns only
            // `{msg}` (ETA + tokens/resamples).
            pb.set_prefix("judging");
            let ticker = StatusTicker::start(&pb);
            let stats = run_judge(
                &paths.root,
                &lab,
                &bridge_md,
                &g,
                &idx,
                &groups,
                &cp,
                &pb,
                opts.bridge_max_facts,
            )
            .context("judging candidate groups")?;
            drop(ticker); // stop before finish_and_clear so it can't redraw a message onto a cleared bar
            pb.finish_and_clear();
            // Judged-group count lives ONLY in the trailing `groups_judged` summary pair (kbx.rs)
            // — this line reports the link count, which the summary doesn't carry.
            println!("judge: {} link(s)", stats.linked);
            let footnote = if cache_is_estimated() {
                " (cache estimated from prompt re-send)"
            } else {
                ""
            };
            println!("tokens: {}{footnote}", token_summary());
            report.groups_judged = stats.judged;
        }
    }

    if run_finalize_stage {
        let summary = finalize(&paths.root).context("finalizing build")?;
        println!("{summary}");
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossa::graph::store::{Edge, Node, Provenance};
    use glossa::graph::MENTIONS;

    /// The `#` that matters is the LAST one. A path containing its own `#` was truncated by the
    /// left-split copy this function replaced, which silently made two mentions of one document
    /// look like mentions of two.
    #[test]
    fn mention_doc_peels_the_ordinal_from_the_right() {
        assert_eq!(mention_doc("docs/spec.md#12"), "docs/spec.md");
        assert_eq!(mention_doc("docs/C#/notes.md#3"), "docs/C#/notes.md");
        // No ordinal at all: the whole string is the document.
        assert_eq!(mention_doc("docs/spec.md"), "docs/spec.md");
    }

    /// A tiny indexed corpus with one grounded `Fact` node — deliberately WITHOUT scaffolding
    /// `.glossa/kbx/` (no lab.toml, no builder/bridge prompts). Since the lazy-load fix,
    /// Finalize/Candidates need neither, so this is exactly the fixture that proves it: only
    /// Extract/Judge (out of scope here — both need a live model endpoint) would fail against it.
    fn synthetic_corpus() -> (tempfile::TempDir, KbxPaths) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("d.md"), "# Title\n\nGrounded chunk body.\n").unwrap();
        let paths = KbxPaths::for_root(root.to_path_buf());
        assert!(
            !paths.kbx_dir.exists(),
            "fixture must have no .glossa/kbx workspace scaffolded"
        );
        glossa::index::store::index_dir(root, true).unwrap();

        let g = GraphStore::open(root).unwrap();
        let prov = Provenance {
            source_path: "d.md".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 1,
        };
        g.put_node(&Node {
            id: "f1".into(),
            node_type: "Fact".into(),
            label: "n1".into(),
            aliases: vec!["n1".into()],
            prov: prov.clone(),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f1".into(),
            to: "d.md#1".into(),
            edge_type: MENTIONS.into(),
            prov,
        })
        .unwrap();
        drop(g);

        (dir, paths)
    }

    #[test]
    fn build_opts_defaults() {
        let o = BuildOpts::default();
        assert_eq!(
            o.chunks_per_round, None,
            "unset — resolved against lab/default in run_build"
        );
        assert_eq!(
            o.max_rounds, None,
            "unset — resolved against lab/default in run_build"
        );
        assert_eq!(
            o.jobs, None,
            "unset — resolved against lab/default in run_build"
        );
        assert!((o.build_temp - 0.8).abs() < 1e-9);
    }

    /// Precedence resolver's contract at `run_build`'s exact call sites, for both knobs this
    /// stage resolves: a CLI value wins outright; absent that, `lab.toml`'s `[tuning]` value wins;
    /// absent both, the built-in default (`DEFAULT_CHUNKS_PER_ROUND` / `extract::DEFAULT_MAX_ROUNDS`).
    #[test]
    fn chunks_per_round_and_max_rounds_resolve_cli_over_lab_over_default() {
        use crate::lab::resolve;
        assert_eq!(DEFAULT_CHUNKS_PER_ROUND, 3);
        assert_eq!(resolve(Some(9), Some(6), DEFAULT_CHUNKS_PER_ROUND), 9);
        assert_eq!(resolve(None, Some(6), DEFAULT_CHUNKS_PER_ROUND), 6);
        assert_eq!(
            resolve(None, None, DEFAULT_CHUNKS_PER_ROUND),
            DEFAULT_CHUNKS_PER_ROUND
        );

        assert_eq!(extract::DEFAULT_MAX_ROUNDS, 30);
        assert_eq!(resolve(Some(50), Some(40), extract::DEFAULT_MAX_ROUNDS), 50);
        assert_eq!(resolve(None, Some(40), extract::DEFAULT_MAX_ROUNDS), 40);
        assert_eq!(
            resolve(None, None, extract::DEFAULT_MAX_ROUNDS),
            extract::DEFAULT_MAX_ROUNDS
        );
    }

    /// `jobs`' own precedence mirrors `chunks_per_round`/`max_rounds`': CLI > lab.toml `[tuning]
    /// jobs_build` > `DEFAULT_JOBS` (3), then `.max(1)` so `--jobs 0` never spawns zero workers.
    #[test]
    fn jobs_resolves_cli_over_lab_over_default_and_clamps_zero_to_one() {
        use crate::lab::resolve;
        assert_eq!(DEFAULT_JOBS, 3);
        assert_eq!(resolve(Some(9), Some(6), DEFAULT_JOBS).max(1), 9);
        assert_eq!(resolve(None, Some(6), DEFAULT_JOBS).max(1), 6);
        assert_eq!(resolve(None, None, DEFAULT_JOBS).max(1), DEFAULT_JOBS);
        assert_eq!(resolve(Some(0), Some(6), DEFAULT_JOBS).max(1), 1);
    }

    #[test]
    fn run_build_finalize_stage_runs_without_error() {
        // No `.glossa/kbx/` at all (see `synthetic_corpus`) — Finalize must not touch lab.toml/
        // builder.md/bridge.md, so this run must succeed anyway.
        let (_dir, paths) = synthetic_corpus();
        let opts = BuildOpts {
            stage: BuildStage::Finalize,
            doc: None,
            limit: None,
            force: false,
            resume: false,
            no_progress: true,
            bridge_max_facts: 40,
            vision: false,
            build_temp: 0.8,
            chunks_per_round: Some(3),
            max_rounds: None,
            jobs: None,
            exclude: Vec::new(),
            only: Vec::new(),
        };
        run_build(paths, opts).unwrap();
    }

    #[test]
    fn run_build_candidates_stage_computes_cross_doc_groups() {
        // No `.glossa/kbx/` here either — Candidates must not touch lab.toml/builder.md/
        // bridge.md, so this run must succeed with none of them present.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("a.md"), "# A\n\nAlpha body.\n").unwrap();
        std::fs::write(root.join("b.md"), "# B\n\nBeta body.\n").unwrap();
        let paths = KbxPaths::for_root(root.to_path_buf());
        assert!(!paths.kbx_dir.exists());
        glossa::index::store::index_dir(root, true).unwrap();

        let g = GraphStore::open(root).unwrap();
        let prov = |src: &str| Provenance {
            source_path: src.into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 1,
        };
        g.put_node(&Node {
            id: "f1".into(),
            node_type: "Fact".into(),
            label: "shared".into(),
            aliases: vec!["shared".into()],
            prov: prov("a.md"),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f1".into(),
            to: "a.md#1".into(),
            edge_type: MENTIONS.into(),
            prov: prov("a.md"),
        })
        .unwrap();
        g.put_node(&Node {
            id: "f2".into(),
            node_type: "Fact".into(),
            label: "shared".into(),
            aliases: vec!["shared".into()],
            prov: prov("b.md"),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f2".into(),
            to: "b.md#1".into(),
            edge_type: MENTIONS.into(),
            prov: prov("b.md"),
        })
        .unwrap();
        drop(g);

        let opts = BuildOpts {
            stage: BuildStage::Candidates,
            doc: None,
            limit: None,
            force: false,
            resume: false,
            no_progress: true,
            bridge_max_facts: 40,
            vision: false,
            build_temp: 0.8,
            chunks_per_round: Some(3),
            max_rounds: None,
            jobs: None,
            exclude: Vec::new(),
            only: Vec::new(),
        };
        run_build(paths, opts).unwrap();

        // The stage itself only prints; verify the underlying mechanical grouping it drives
        // directly, over the same fixture.
        let g = GraphStore::open(root).unwrap();
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].entity, "shared");
    }

    /// `--stage extract` calls a live model, so `run_build` itself can't be unit-tested for the
    /// incremental gate. `plan_extract` is the pure, model-free decision it delegates to —
    /// exercised directly here per Task 12's test ruling. Case: a synthetic delta with one
    /// CHANGED doc selects only that doc, dropping the unchanged one.
    #[test]
    fn plan_extract_selects_changed_only() {
        let delta = Delta {
            new: vec![],
            changed: vec!["b.md".to_string()],
            gone: vec![],
        };
        let all_docs = vec!["a.md".to_string(), "b.md".to_string()];
        assert_eq!(
            plan_extract(&delta, false, &all_docs),
            vec!["b.md".to_string()]
        );
    }

    /// NEW docs (not just CHANGED) are included in the non-force selection.
    #[test]
    fn plan_extract_includes_new_docs() {
        let delta = Delta {
            new: vec!["c.md".to_string()],
            changed: vec!["b.md".to_string()],
            gone: vec![],
        };
        let all_docs = vec!["a.md".to_string(), "b.md".to_string(), "c.md".to_string()];
        assert_eq!(
            plan_extract(&delta, false, &all_docs),
            vec!["b.md".to_string(), "c.md".to_string()]
        );
    }

    #[test]
    fn reasoning_scope_drops_only_excluded_substrings() {
        let docs = vec![
            "PLC/product-manual.pdf".to_string(),
            "Runtime/Codesys/CODESYS Control V3 Manual.pdf".to_string(),
            "Runtime/Codesys/CodesysCheatSheet.pdf".to_string(),
            "IVK/device-guide.pdf".to_string(),
        ];
        let (kept, dropped) = apply_reasoning_scope(
            docs.clone(),
            &["CODESYS Control V3".into(), "CheatSheet".into()],
            &[],
        );
        assert_eq!(dropped, 2);
        assert_eq!(kept, vec!["PLC/product-manual.pdf", "IVK/device-guide.pdf"]);
        // Empty exclude + empty only is a no-op (every doc kept).
        let (kept2, dropped2) = apply_reasoning_scope(docs.clone(), &[], &[]);
        assert_eq!((kept2.len(), dropped2), (docs.len(), 0));
        // `only` allowlist keeps just the matching docs (few to list vs excluding everything else).
        let (kept3, _) = apply_reasoning_scope(docs.clone(), &[], &["PLC/".into()]);
        assert_eq!(kept3, vec!["PLC/product-manual.pdf"]);
        // Exclude wins over only when a doc matches both.
        let (kept4, _) =
            apply_reasoning_scope(docs.clone(), &["CheatSheet".into()], &["Codesys".into()]);
        assert_eq!(kept4, vec!["Runtime/Codesys/CODESYS Control V3 Manual.pdf"]);
    }

    /// `--force` bypasses the delta entirely: every enumerated doc, even ones the delta doesn't
    /// name as new/changed at all (a fully unchanged corpus still gets a full re-extract).
    #[test]
    fn plan_extract_force_selects_all() {
        let delta = Delta::default(); // nothing new/changed/gone
        let all_docs = vec!["a.md".to_string(), "b.md".to_string()];
        assert_eq!(plan_extract(&delta, true, &all_docs), all_docs);
    }

    /// `--force`'s other half: clearing the persistent checkpoint so a pair judged in a prior run
    /// isn't silently skipped. `clear_checkpoint` must make a previously-marked pair report
    /// `!is_done` again on the next `Checkpoint::open`.
    #[test]
    fn force_clears_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let run_dir = dir.path().join("runs").join("build");
        let cp = Checkpoint::open(&run_dir).unwrap();
        cp.mark("judge:a#b", "yes").unwrap();
        assert!(cp.is_done("judge:a#b"));

        clear_checkpoint(&run_dir).unwrap();

        let cp2 = Checkpoint::open(&run_dir).unwrap();
        assert!(!cp2.is_done("judge:a#b"));
    }

    /// `clear_checkpoint` must be a no-op (not an error) when the run has never checkpointed
    /// anything yet — the first-ever `--force` build on a fresh corpus.
    #[test]
    fn clear_checkpoint_noop_when_absent() {
        let dir = tempfile::tempdir().unwrap();
        let run_dir = dir.path().join("runs").join("build");
        assert!(!run_dir.exists());
        clear_checkpoint(&run_dir).unwrap();
    }

    // ---- Fix round 1 (drop-scoping bugs found in review) ----

    /// A minimal `.glossa/kbx/lab.toml` + `builder.md` scaffold: just enough for `run_build`'s
    /// Extract stage to load its lab config/prompt. No model call happens unless `extract_doc` is
    /// actually invoked, which the regression tests below avoid by narrowing `--doc` to a path
    /// that matches no enumerated document — the final extract list ends up empty, so the loop
    /// body (the only thing that would call a live model) never runs, while the delta/drop wiring
    /// this fix touches still executes for real inside `run_build` itself.
    fn scaffold_lab_and_builder(paths: &KbxPaths) {
        std::fs::create_dir_all(&paths.kbx_dir).unwrap();
        std::fs::write(
            &paths.lab,
            "[model]\nendpoint = \"http://unused\"\nmodel = \"unused\"\n",
        )
        .unwrap();
        std::fs::write(&paths.builder, "unused builder prompt").unwrap();
    }

    /// Regression fixture: a.md's reasoning node carries a current `file_sig` (unchanged), b.md's
    /// is stale (changed), and a third node is grounded only to a doc that was never indexed
    /// (gone) — mirrors `incremental.rs`'s own `unchanged_new_changed_gone_delta` fixture style.
    fn delta_regression_corpus() -> (tempfile::TempDir, KbxPaths) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("a.md"), "# A\n\nAlpha body.\n").unwrap();
        std::fs::write(root.join("b.md"), "# B\n\nBeta body.\n").unwrap();
        glossa::index::store::index_dir(root, true).unwrap();

        let paths = KbxPaths::for_root(root.to_path_buf());
        scaffold_lab_and_builder(&paths);

        let prov = |src: &str, file_sig: Option<glossa::index::manifest::FileSig>| Provenance {
            source_path: src.into(),
            range: None,
            file_sig,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 1,
        };

        let g = GraphStore::open(root).unwrap();

        let sig_a = glossa::index::store::file_sig(&root.join("a.md")).unwrap();
        g.put_node(&Node {
            id: "f_a".into(),
            node_type: "Fact".into(),
            label: "f_a".into(),
            aliases: vec!["f_a".into()],
            prov: prov("a.md", Some(sig_a)),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f_a".into(),
            to: "a.md#1".into(),
            edge_type: MENTIONS.into(),
            prov: prov("a.md", Some(sig_a)),
        })
        .unwrap();

        let stale_sig = glossa::index::manifest::FileSig {
            mtime_secs: 1,
            size: 999_999,
        };
        g.put_node(&Node {
            id: "f_b".into(),
            node_type: "Fact".into(),
            label: "f_b".into(),
            aliases: vec!["f_b".into()],
            prov: prov("b.md", Some(stale_sig)),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f_b".into(),
            to: "b.md#1".into(),
            edge_type: MENTIONS.into(),
            prov: prov("b.md", Some(stale_sig)),
        })
        .unwrap();

        g.put_node(&Node {
            id: "f_gone".into(),
            node_type: "Fact".into(),
            label: "f_gone".into(),
            aliases: vec!["f_gone".into()],
            prov: prov("doc_gone.md", None),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "f_gone".into(),
            to: "doc_gone.md#1".into(),
            edge_type: MENTIONS.into(),
            prov: prov("doc_gone.md", None),
        })
        .unwrap();
        drop(g);

        (dir, paths)
    }

    /// SAFETY INVARIANT: `build` ONLY constructs — it must NEVER delete graph nodes. A GONE doc
    /// (referenced by the graph but absent from the corpus) and a CHANGED doc both keep every one
    /// of their reasoning nodes across an ordinary build AND a `--force` build. Removing stale /
    /// dangling / orphaned nodes is `kb graph doctor`/`prune`'s job alone; an accidental (or
    /// force) `kbx build` must be structurally incapable of wiping the reasoning layer — the exact
    /// data-loss bug this guards against. `--doc nonexistent.md` empties the extract list so no
    /// live model is called; the delta/plan wiring still executes for real inside `run_build`.
    #[test]
    fn run_build_never_deletes_nodes() {
        for force in [false, true] {
            let (_dir, paths) = delta_regression_corpus();
            let root = paths.root.clone();

            let opts = BuildOpts {
                stage: BuildStage::Extract,
                doc: Some("nonexistent.md".to_string()),
                limit: None,
                force,
                resume: false,
                no_progress: true,
                bridge_max_facts: 40,
                vision: false,
                build_temp: 0.8,
                chunks_per_round: Some(3),
                max_rounds: None,
                jobs: None,
                exclude: Vec::new(),
                only: Vec::new(),
            };
            let report = run_build(paths, opts).unwrap();
            assert!(report.docs_extracted.is_empty());

            let g = GraphStore::open(&root).unwrap();
            assert!(
                g.get_node("f_gone").unwrap().is_some(),
                "GONE doc's node must SURVIVE build (force={force}) — deletion is doctor's job, not build's"
            );
            assert!(
                g.get_node("f_b").unwrap().is_some(),
                "CHANGED doc's node must survive build (force={force})"
            );
            assert!(g.get_node("f_a").unwrap().is_some());
        }
    }

    #[test]
    fn extract_total_chunks_weighs_by_real_chunk_count() {
        // The whole point: a 20-chunk doc must weigh 20, not 1.
        let docs = vec!["docA.md".to_string(), "docB.md".to_string()];
        let mut counts: HashMap<String, usize> = HashMap::new();
        counts.insert("docA.md".to_string(), 3);
        counts.insert("docB.md".to_string(), 20);
        assert_eq!(extract_total_chunks(&docs, &counts), 23);
    }

    #[test]
    fn extract_total_chunks_falls_back_to_one_for_absent_doc() {
        let docs = vec!["docA.md".to_string()];
        let counts: HashMap<String, usize> = HashMap::new();
        assert_eq!(
            extract_total_chunks(&docs, &counts),
            1,
            "a doc missing from chunk_counts must fall back to weight 1, never 0"
        );
    }

    #[test]
    fn extract_total_chunks_empty_docs_is_zero() {
        // The bar-length call site guards this with `.max(1)` so a zero-length bar can't stall.
        let docs: Vec<String> = Vec::new();
        let counts: HashMap<String, usize> = HashMap::new();
        assert_eq!(extract_total_chunks(&docs, &counts), 0);
    }

    /// Corroborates the assumption `extract_doc_weight` relies on: `DocIndex::iter_chunks`'
    /// `path` and the `Document` node id `enumerate_docs` returns are the SAME corpus-relative
    /// string (both derive from `Chunk::doc_path.to_string_lossy()` over the same discovery
    /// pass — see `write_chunks`). If they didn't match, `extract_doc_weight`
    /// would silently fall back to 1 for every real doc and reintroduce the exact per-document
    /// stepping this task removes. docA.md has 3 headed sections (-> 3 chunks); docB.md is one
    /// short section (-> 1 chunk).
    #[test]
    fn iter_chunks_path_matches_document_node_id_for_multi_chunk_doc() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("docA.md"),
            "# One\n\nFirst body.\n\n# Two\n\nSecond body.\n\n# Three\n\nThird body.\n",
        )
        .unwrap();
        std::fs::write(root.join("docB.md"), "# Solo\n\nOnly body.\n").unwrap();
        glossa::index::store::index_dir(root, true).unwrap();

        let g = GraphStore::open(root).unwrap();
        let docs = enumerate_docs(&g).unwrap();
        drop(g);
        assert_eq!(docs, vec!["docA.md".to_string(), "docB.md".to_string()]);

        let idx = DocIndex::open_or_create(root).unwrap();
        let mut chunk_counts: HashMap<String, usize> = HashMap::new();
        idx.iter_chunks(|path, _ord, _kind, _text| {
            *chunk_counts.entry(path.to_string()).or_default() += 1;
        })
        .unwrap();

        assert_eq!(
            chunk_counts.get("docA.md").copied(),
            Some(3),
            "iter_chunks path must match the Document node id (docA.md) directly"
        );
        assert_eq!(chunk_counts.get("docB.md").copied(), Some(1));
        assert_eq!(extract_doc_weight("docA.md", &chunk_counts), 3);
        assert_eq!(extract_total_chunks(&docs, &chunk_counts), 4);
    }
}
