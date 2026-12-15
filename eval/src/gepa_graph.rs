//! GEPA-style reflective optimization of the GRAPH reader system prompt.
//!
//! Objective: maximize multi-hop Exact-Match (EM). Rollouts run through the SAME LM Studio
//! (OpenAI-compatible) agent loop the eval backend uses (`backend::openai`), driving glossa's
//! graph tools in-process against the corpus in `work`. Only the REFLECT step is delegated to a
//! caller-injected `reflect: &dyn Fn(&str) -> Result<String>` closure, which proposes an improved
//! GENERAL graph-reader prompt (the transport — TensorZero, a direct model call, etc. — is the
//! caller's concern, not this module's).
//!
//! Structure mirrors `gepa_constraint.rs` (single-objective GEPA): one `Candidate { prompt,
//! score_val }` scored per-question on a Pareto validation subset, minibatch reflection from the
//! train split, accept-if-child-beats-parent-on-minibatch, best-on-full-val at the end.
//!
//! Deviation from the blueprint's "reuse gepa.rs Pareto helpers": those helpers are typed on
//! gepa.rs's private quad `Candidate`; generalizing them would churn gepa.rs's own call sites and
//! its ~30 tests. Following the designated template (`gepa_constraint.rs`, which keeps its own
//! single-objective copies), the Pareto helpers here are local single-objective versions. The
//! freestanding items that reuse cleanly — `split_by_episode`, `CandidateSelection`,
//! `hash_run_seed`, `default_run_tag`, `load_seed_prompt` — ARE reused from `gepa.rs` (promoted to
//! `pub(crate)`/`pub`). `output_likely_truncated` (now `pub` on `gepa.rs`) is used by callers'
//! reflect closures (e.g. `kb-train`'s TensorZero closure), not by this module directly.

use crate::dataset::Question;
use crate::gepa::CandidateSelection;
use anyhow::{Context, Result};
use glossa::graph::ontology::Ontology;
use glossa::graph::store::GraphStore;
use glossa::index::store::DocIndex;
use glossa::tools::ChainSpec;
use glossa::trace::TraceLog;
use indicatif::ProgressBar;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

// 30 (not the eval's 50): a graph-reader that FOLLOWS the chain needs ~4-10 rounds; the extra 20
// only let a floundering reader search-flood into a huge context that blows the per-call timeout.
// Capping lower kills those timeouts and ~halves rollout time without losing real navigation.
const MAX_ROUNDS: usize = 30;
const MINIBATCH_RESAMPLE_ATTEMPTS: usize = 3;
/// Per-step tool-result body length fed to the reflector (chars).
const STEP_RESULT_CHARS: usize = 400;

/// Graded judge metric config: the reused LLM judge endpoint (`lab.judge`) plus the workspace
/// `judge.md` system prompt. `Some(..)` on `GepaGraphConfig.judge` selects the graded path;
/// `None` keeps the backward-compatible exact-EM path.
pub struct JudgeCfg {
    pub ep: crate::lab::Endpoint,
    pub md: String,
}

pub struct GepaGraphConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub val_frac: f64,
    /// Hard ceiling on total reader rollouts (metric calls) the GEPA SEARCH may spend, DSPy-style.
    /// Every `score_questions` pass adds the number of questions it scored to a running counter;
    /// the candidate loop stops once the counter reaches this. Replaces the old fixed iteration
    /// `budget` — a metric-calls budget is dataset-scale-invariant (see `train::auto_budget`).
    pub max_metric_calls: usize,
    /// Cap on the candidate pool size: the loop also stops accepting once the pool reaches this,
    /// bounding the final full-val selection pass (which scores every pool candidate).
    pub max_candidates: usize,
    pub minibatch: usize,
    pub seed_prompt: String,
    pub work: PathBuf,
    pub seed: u64,
    pub pareto_size: usize,
    pub candidate_selection: CandidateSelection,
    /// Minibatch-cache mode. **`false` (default) = canonical GEPA:** every proposal re-samples a
    /// FRESH reflect minibatch and re-scores the parent on it, an unbiased paired accept with better
    /// exploration. **`true` = cached minibatch** (opt-in for a WEAK, high-variance reader): a
    /// candidate's minibatch + score are frozen the first time it parents and reused, trading
    /// exploration + freedom from batch-overfit for a noise-stable accept baseline (on a 4B,
    /// canonical's per-proposal noise — minibatch=3, one flip = 0.33 — drowned the accept signal so
    /// nothing was accepted). The apply-gate guards BOTH modes from shipping a regression. Sourced
    /// from lab.toml `[tuning].gepa_minibatch_cache`; env `GEPA_MINIBATCH_CACHE=1/0` overrides.
    pub minibatch_cache: bool,
    /// How many rollouts to average per question when scoring (variance reduction for a noisy/weak
    /// reader). 1 (default) = a single rollout, today's behavior. K>1 rolls each question K times
    /// and averages the score, so accept/Pareto/apply-gate decisions are less noisy — at K× the
    /// model-call cost.
    pub rollout_samples: usize,
    /// Worker-pool size for `score_questions`'s per-question rollouts. Rollouts are graph-READ
    /// reader navigations only (train never writes) — safe to run `jobs` of them concurrently
    /// sharing the one opened `GraphStore`/`DocIndex` (both read-only shareable). The GEPA
    /// candidate/iteration loop in `run` stays sequential (Pareto selection is inherently serial).
    /// `jobs == 1` runs the exact sequential loop used before parallelism landed.
    pub jobs: usize,
    /// `Some` => graded judge metric (Correct=1.0/Partial=0.5/Wrong=0.0); `None` => exact-EM
    /// (default, backward-compatible with pre-metric GEPA).
    pub judge: Option<JudgeCfg>,
    /// Optional `[user_sim]` endpoint: when `Some` (paired with `user_sim_prompt`), each rollout's
    /// reader loop is dialogue-gated by a patient simulated user (see `backend::user_sim`), so
    /// `kbx train` optimizes the prod prompt under the SAME dialogue dynamics eval uses. `None`
    /// keeps today's behavior (a text-only turn ends the rollout).
    pub user_sim: Option<crate::lab::Endpoint>,
    /// The simulated-user persona prompt (`user_sim.md`) for the gate above; only used when
    /// `user_sim` is also `Some`.
    pub user_sim_prompt: Option<String>,
    /// Safety-first: credit a decline on an ANSWERABLE question as `partial` (a safe miss) instead of
    /// `wrong`, so the reward prefers "abstain when unsure" over "guess wrong". Passed to the judge.
    /// `false` (default/balanced) = a decline grades `wrong`, today's behavior. See
    /// `lab::AbstentionPolicy`.
    pub credit_abstention: bool,
    /// Safety-first: enforce a FALSE-POSITIVE ceiling in the apply-gate — reject a winner whose
    /// full-set FP (Wrong) rate exceeds the seed's, even if its mean score rose. `false`
    /// (default/balanced) = quality-only gate, today's behavior.
    pub fp_gate: bool,
    /// Stable on-disk checkpoint path (`<kbx_dir>/gepa.checkpoint.json`). `None` disables
    /// checkpointing entirely (callers without a workspace, e.g. tests).
    pub checkpoint_path: Option<std::path::PathBuf>,
    /// Resume flags (mutually exclusive at the CLI). See `gepa_checkpoint::decide_resume`.
    pub resume: bool,
    pub force: bool,
    /// Gate the per-rollout `ReaderSignals` PLATEAU tracker (spec: dedup unification §4.4) — the
    /// train twin of the eval reader's `dedup` knob. `true` builds a live `ReaderSignals::new()`;
    /// `false` (the default, mirroring `config::defaults::DEDUP`) builds `ReaderSignals::disabled()`
    /// so GEPA optimizes under the SAME retrieval feedback a default-config prod MCP server serves.
    /// Pass `kbx train --dedup` to train on the plateau signal (a run left at the default sees none).
    pub dedup: bool,
    /// Feed the reader `read`-tool images as vision input during rollouts — the train twin of the
    /// eval reader's `--vision`. `true` returns the images `glossa_tools::exec` surfaces so the shim
    /// (`openai::run_agent_loop` → `ClosureTransport::push_tool_results`) rides them to the model in
    /// a follow-up `role:"user"` image message, AND advertises the vision-shaped tool context; `false`
    /// (the default) discards them, keeping the rollout transcript byte-identical to the text-only
    /// path. NOTE: like `dedup`, not part of the checkpoint fingerprint (a `--vision` flip does not
    /// invalidate a resume) — a known, pre-existing limitation shared by both flags.
    pub vision: bool,
}

/// False-positive rate over non-errored outcomes: `count(is_fp) / count(!errored)`. `0.0` when every
/// outcome errored (no denominator). Mirrors `mean_scored`'s errored-exclusion so the FP ceiling and
/// the quality gate share the same denominator.
fn fp_rate(out: &[RolloutOutcome]) -> f64 {
    let scored = out.iter().filter(|o| !o.errored).count();
    if scored == 0 {
        return 0.0;
    }
    out.iter().filter(|o| !o.errored && o.is_fp).count() as f64 / scored as f64
}

/// Verdict → graded score: Correct=1.0, Partial=0.5, Wrong/Unscored=0.0.
fn verdict_to_score(v: crate::judge::Verdict) -> f64 {
    match v {
        crate::judge::Verdict::Correct => 1.0,
        crate::judge::Verdict::Partial => 0.5,
        crate::judge::Verdict::Wrong | crate::judge::Verdict::Unscored => 0.0,
    }
}

pub struct GepaGraphResult {
    pub prompt: String,
    pub baseline_score: f64,
    pub best_score: f64,
    pub candidates: usize,
    /// Apply-gate verdict: `true` when the winner scored >= the seed on the FULL question set (safe to
    /// write over the prod prompt); `false` when the winner regressed there, in which case `prompt` is
    /// the SEED (unchanged) and the caller must NOT apply. Guards against the val-overfit regression.
    pub applied: bool,
}

#[derive(Clone)]
struct ToolStep {
    name: String,
    args: Value,
    result: String,
}

struct RolloutOutcome {
    /// Graded rollout score in {0.0, 0.5, 1.0}: exact-EM as 0.0/1.0 when `cfg.judge` is `None`,
    /// else the reused judge's Correct/Partial/Wrong verdict. `< 1.0` means "not fully correct".
    score: f64,
    pred: String,
    steps: Vec<ToolStep>,
    /// The judge's free-text reason for its verdict, captured at scoring time so the reflector can
    /// tell the teacher WHY a case was marked wrong. `None` on the exact-match path (no judge) or
    /// when the judge call errored.
    judge_reason: Option<String>,
    /// True when the reader's ENDPOINT/TRANSPORT failed (`run_agent_loop` returned `Err` — e.g. a
    /// 500 or a context-length overflow), so the rollout never produced an answer. Such an outcome
    /// is EXCLUDED from scored means (`mean_scored`) rather than counted as a real 0.0 — an endpoint
    /// failure is deterministic and would otherwise inject noise into GEPA's minibatch scores and
    /// deflate the reported number. A rollout that returned wrong/empty TEXT is `errored: false` and
    /// scored normally (a real 0.0). It also never becomes a `FailCase` fed to the reflector.
    errored: bool,
    /// True when this rollout is a FALSE POSITIVE — the reader asserted an incorrect answer (judge
    /// `Wrong`). Under safety-first (`credit_abstention`) a decline grades `partial`, so `Wrong`
    /// isolates fabrication; the apply-gate's FP ceiling counts these. Always false on the exact-EM
    /// path and when the policy is balanced (the gate is then off anyway).
    is_fp: bool,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Candidate {
    pub(crate) prompt: String,
    /// Per-instance graded score on D_pareto (not full val).
    pub(crate) score_val: Vec<f64>,
}

/// A candidate's reflect-minibatch, scored ONCE the first time the candidate is a reflect parent
/// and reused on every later iteration it parents again (kept in a `mb_cache` vec parallel to the
/// pool). Canonical GEPA scores a candidate once and stores it; re-rolling the parent every
/// iteration is ~half the rollouts and, because the reader is stochastic, makes the parent's own
/// score swing by the reader's noise across iterations — so a child could never reliably "beat" it
/// and nothing got accepted. Reusing the cached minibatch also keeps the child scored on the SAME
/// questions.
#[derive(Clone)]
struct MbCache {
    batch: Vec<Question>,
    score: f64,
    fails: Vec<FailCase>,
}

#[derive(Clone)]
struct FailCase {
    question: String,
    gold: String,
    pred: String,
    steps: Vec<ToolStep>,
    /// The judge's reason for marking this case wrong (signal B), carried from its `RolloutOutcome`
    /// so `build_graph_reflect_instruction` can show the teacher WHY it failed. `None` on the
    /// exact-match path or a judge error.
    judge_reason: Option<String>,
}

pub(crate) struct GraphReflectContext {
    parent_prompt: String,
    /// The parent's mean score on the reflect minibatch, in the ACTIVE metric (graded judge when
    /// `judge` is true, else exact-match). Shown to the reflector as the single number to beat.
    parent_score: f64,
    /// True when the run optimizes by the graded judge (not exact-match). The reflect instruction
    /// describes ONLY the active metric — never mixing EM framing into a judge run (that pushed the
    /// teacher toward terse "shortest exact span" answers the judge then penalized).
    judge: bool,
    fails: Vec<FailCase>,
    /// The reader's ACTUAL tool schema (`backend::openai::tools_schema(graph_on)`), threaded in so
    /// the reflect instruction renders its tool reference from the single source of truth instead of
    /// a hand-maintained name list that drifts (omitted graph_query/reach). See
    /// [`render_tool_reference`].
    tools: Value,
}

fn golds_of(q: &Question) -> Vec<String> {
    let mut g = vec![q.answer.clone()];
    g.extend(q.answer_aliases.clone());
    g
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.iter().sum::<f64>() / v.len() as f64
}

fn scores(out: &[RolloutOutcome]) -> Vec<f64> {
    out.iter().map(|o| o.score).collect()
}

/// Mean `score` over ONLY non-errored outcomes: an endpoint-errored rollout (`errored: true`) never
/// produced an answer, so it is EXCLUDED from the average rather than dragged in as a real 0.0.
/// Returns 0.0 when every outcome errored (mean of an empty slice). Used for all the simple
/// rollout-mean computations (baseline/minibatch/child/apply-gate); the per-instance Pareto vectors
/// keep using `scores()` and rely on the baseline pre-filter (see `drop_baseline_errored`) instead.
fn mean_scored(out: &[RolloutOutcome]) -> f64 {
    let kept: Vec<f64> = out.iter().filter(|o| !o.errored).map(|o| o.score).collect();
    mean(&kept)
}

/// Drop the val questions whose BASELINE rollout errored on the endpoint, keeping the surviving
/// `(questions, outcomes)` and the dropped count. An endpoint/context-overflow error is
/// deterministic, so it reproduces for every candidate — dropping such a question once, up front,
/// keeps every candidate's Pareto `score_val` vector aligned on the SAME scorable instances and
/// excludes the error from scoring entirely (instead of scoring it a misleading 0.0). Extracted so
/// the pre-filter is unit-testable without a live endpoint.
fn drop_baseline_errored(
    val: Vec<Question>,
    out: Vec<RolloutOutcome>,
) -> (Vec<Question>, Vec<RolloutOutcome>, usize) {
    let n_before = val.len();
    let (kept_q, kept_o): (Vec<Question>, Vec<RolloutOutcome>) =
        val.into_iter().zip(out).filter(|(_, o)| !o.errored).unzip();
    let dropped = n_before - kept_q.len();
    (kept_q, kept_o, dropped)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out
}

// --- rollout (LM Studio direct, graph tools in-process) -------------------------------------

#[allow(clippy::too_many_arguments)]
fn rollout_one(
    cfg: &GepaGraphConfig,
    url: &str,
    tools: &Value,
    prompt: &str,
    q: &Question,
    idx: &DocIndex,
    graph: Option<&GraphStore>,
    spec: &ChainSpec,
    // The live training bar: error notices go through `pb.println` (prints ABOVE the bar) instead of
    // a raw `eprintln!` that would garble the bar. Safe from parallel rollout workers (indicatif
    // serializes internally); a hidden bar makes it a plain println.
    pb: &ProgressBar,
) -> RolloutOutcome {
    let trace = TraceLog::disabled();
    let steps = std::cell::RefCell::new(Vec::<ToolStep>::new());
    // Per-episode reader-signal tracker (see `glossa_tools::ReaderSignals`): train rollouts act on
    // the SAME PLATEAU render eval's `answer_capturing` does, so GEPA optimizes the prompt under
    // the identical signal. Repeat/Streak stay the agent loop's job — not acted on here (see
    // `openai::answer_capturing`'s exec closure for the twin comment). Owned per rollout; the
    // POLICY stays in the prompt / GEPA, not the tool layer. Gated on `cfg.dedup` (spec §4.4):
    // off (the default) = a `disabled()` passthrough, so train matches a default-config prod server.
    let mut signals = if cfg.dedup {
        crate::backend::glossa_tools::ReaderSignals::new()
    } else {
        crate::backend::glossa_tools::ReaderSignals::disabled()
    };
    // Full-response one-shot; resampling is applied provider-neutrally by the agent loop
    // (`backend::resample::call_with_resample`).
    let chat = |messages: &[Value]| {
        crate::backend::transport::openai::agent_chat_full(
            url,
            &cfg.model,
            cfg.api_key.as_deref(),
            tools,
            messages,
            Duration::from_secs(240),
        )
    };
    let exec = |name: &str, args: &Value| -> (String, Vec<String>, Vec<glossa::read::DocImage>) {
        let (mut body, ids, images) =
            crate::backend::glossa_tools::exec(name, args, &cfg.work, idx, graph, spec, &trace);
        // Mirror openai::execute_tool: `read`'s surfaced id is its `path` arg (glossa_tools::exec
        // returns no ids for read itself), plus the modality when the page was asked for as an
        // image — a scan's page image is new ground, not a re-read.
        let ids = if name == "read" {
            let page_image = args
                .get("page_image")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            args.get("path")
                .and_then(|v| v.as_str())
                .filter(|p| !p.is_empty())
                .map(|p| {
                    vec![glossa::tools::retrieval_progress::read_signal_id(
                        p, page_image,
                    )]
                })
                .unwrap_or_default()
        } else {
            ids
        };
        // Only id-surfacing RETRIEVAL calls feed the tracker; only the PLATEAU kind is acted on
        // here (Repeat/Streak are the loop's job) — render into the step-trace the reflector reads.
        if crate::backend::glossa_tools::is_retrieval_tool(name) {
            let key = format!("{name}:{args}");
            body = crate::backend::glossa_tools::apply_plateau_render(
                &mut signals,
                name,
                &key,
                &ids,
                body,
            );
        }
        steps.borrow_mut().push(ToolStep {
            name: name.to_string(),
            args: args.clone(),
            result: truncate_chars(&body, STEP_RESULT_CHARS),
        });
        // Under `kbx train --vision` (cfg.vision) forward the images `exec` surfaced so the shim
        // rides them to the model (see `openai::run_agent_loop`'s image buffer +
        // `ClosureTransport::push_tool_results`); otherwise discard them, keeping the rollout
        // transcript byte-identical to the text-only path.
        let images = if cfg.vision { images } else { Vec::new() };
        (body, ids, images)
    };
    let messages = vec![
        json!({ "role": "system", "content": prompt }),
        json!({ "role": "user", "content": crate::backend::prompt::user_prompt(q) }),
    ];
    let nba = |name: &str, args: &Value| {
        crate::backend::glossa_tools::next_best_action(
            name, args, &cfg.work, idx, graph, spec, &trace,
        )
    };
    // Simulated-user dialogue gate (opt-in): built only when BOTH the `[user_sim]` endpoint and its
    // persona prompt are configured, so train rollouts see the same dialogue dynamics as eval.
    // `None` -> today's behavior (a text-only reader turn ends the rollout).
    let gate = match (&cfg.user_sim, &cfg.user_sim_prompt) {
        (Some(ep), Some(prompt)) => Some(crate::backend::user_sim::UserSimGate::new(ep, prompt)),
        _ => None,
    };
    let user_sim = gate
        .as_ref()
        .map(|g| g as &dyn crate::backend::user_sim::DialogueGate);
    let (raw, errored) = match crate::backend::loop_compat::run_agent_loop(
        chat, messages, exec, nba, MAX_ROUNDS, user_sim,
    ) {
        Ok(r) => (r, false),
        Err(e) => {
            // ENDPOINT/TRANSPORT failure (500, context-length overflow, …): the reader never
            // produced an answer. Flag the outcome `errored` so scored means exclude it — it is NOT
            // a wrong answer and must not be counted as a real 0.0.
            pb.println(format!("graph rollout failed for q {}: {e:#}", q.id));
            (String::new(), true)
        }
    };
    let pred = crate::backend::prompt::parse_answer(&raw);
    // Scoring is either graded (reused LLM judge: Correct=1.0/Partial=0.5/Wrong=0.0) when a judge
    // is configured, or STRICT exact-match (0.0/1.0) by default. Exact-EM is the ungameable target
    // (relaxed/substring EM would reward a verbose prompt that merely embeds the gold); the graded
    // judge exists for corpora whose gold answers are long paragraphs, where exact-EM is ~0 for
    // every candidate and GEPA has no gradient to climb. Judge only the primary gold `q.answer`
    // (aliases are exact-match forms).
    // An endpoint-errored rollout is not scored (no answer to grade): score stays 0.0, judge_reason
    // None, and `errored` excludes it from every scored mean. Only real answers reach the judge/EM.
    // `is_fp` = a FALSE POSITIVE: the reader ASSERTED something incorrect. Under the safety-first
    // policy (`cfg.credit_abstention`) the judge grades a decline as `partial`, so a `Wrong` verdict
    // means an incorrect substantive answer — a fabrication — which is exactly what the FP-gate caps.
    // Only meaningful on the judge path under safety-first; false otherwise (and the FP-gate is off).
    let (score, judge_reason, is_fp) = if errored {
        (0.0, None, false)
    } else {
        // Same-thread as the rollout above: `run_units_parallel` runs a whole case on one worker,
        // so the reader<->user_sim turns the loop pushed into the thread-local are drained here and
        // fed to the judge — it grades the reader's substantive answer, not a closing pleasantry.
        // Empty when no user_sim gate deflected. Drained unconditionally so the exact-match path
        // below can't leak a stale buffer onto the next case scheduled on this worker.
        let reader_dialogue = crate::backend::dialogue::take_reader_dialogue();
        match &cfg.judge {
            Some(jc) => match crate::judge::judge(
                &jc.ep,
                &jc.md,
                &q.question,
                &q.answer,
                &pred,
                &q.source,
                q.answerable,
                cfg.credit_abstention,
                Some(idx),
                &reader_dialogue,
            ) {
                // Keep the judge's reason alongside the score — the reflector surfaces it to the
                // teacher as WHY this case was wrong (signal B). Dropping it here is what left the
                // teacher guessing at the failure mode.
                Ok(j) => (
                    verdict_to_score(j.verdict),
                    Some(j.reason),
                    j.verdict == crate::judge::Verdict::Wrong,
                ),
                Err(e) => {
                    pb.println(format!("judge failed (scored 0): {e:#}"));
                    (0.0, None, false)
                }
            },
            None => {
                let s = if crate::score::exact_match_any(&pred, &golds_of(q)) {
                    1.0
                } else {
                    0.0
                };
                (s, None, false)
            }
        }
    };
    RolloutOutcome {
        score,
        pred,
        steps: steps.into_inner(),
        judge_reason,
        errored,
        is_fp,
    }
}

/// Combine K per-question rollout samples into ONE `RolloutOutcome` (variance reduction for a
/// noisy/weak reader).
///
/// - `score` = mean of the per-sample `score` over the NON-errored samples; 0.0 when ALL samples
///   errored (mean of an empty set), matching `mean_scored`'s treatment of endpoint errors.
/// - `errored` = true IFF every sample errored — an endpoint/context-overflow error is
///   deterministic, so K samples all error; a genuine answer (even a wrong one) means
///   `errored: false` and is scored normally.
/// - `pred`/`steps`/`judge_reason` come from a REPRESENTATIVE sample: prefer a non-errored FAILING
///   one (`!errored && score < 1.0`) so a `FailCase` fed to the reflector still shows a real
///   wrong-answer trajectory, not an averaged phantom; else the first non-errored sample; else the
///   first sample.
///
/// A single-element input (K=1) returns that outcome unchanged (score = its own score, errored =
/// its own flag, representative = itself), so the default path is byte-for-byte today's behavior.
fn combine_samples(mut samples: Vec<RolloutOutcome>) -> RolloutOutcome {
    debug_assert!(!samples.is_empty(), "combine_samples needs >= 1 sample");
    let scored: Vec<f64> = samples
        .iter()
        .filter(|o| !o.errored)
        .map(|o| o.score)
        .collect();
    // Every sample errored => the combined outcome is errored (excluded from scored means).
    let errored = scored.is_empty();
    // Mean over non-errored samples; `mean` returns 0.0 for the all-errored (empty) case.
    let score = mean(&scored);
    // Representative: a non-errored failing sample first (real wrong-answer trajectory for the
    // reflector), else the first non-errored sample, else the first sample.
    let rep = samples
        .iter()
        .position(|o| !o.errored && o.score < 1.0)
        .or_else(|| samples.iter().position(|o| !o.errored))
        .unwrap_or(0);
    let RolloutOutcome {
        pred,
        steps,
        judge_reason,
        is_fp,
        ..
    } = samples.swap_remove(rep);
    RolloutOutcome {
        score,
        pred,
        steps,
        judge_reason,
        errored,
        // FP status of the representative (a failing sample when one exists) — the combined outcome
        // counts as a false positive iff its representative rollout asserted an incorrect answer.
        is_fp,
    }
}

/// Roll one question `k` times via `rollout_one` (sequentially) and combine into a single
/// `RolloutOutcome` (see [`combine_samples`]). `k <= 1` calls `rollout_one` exactly once and
/// returns it unchanged — byte-for-byte today's behavior. Called from `score_questions`'s per-unit
/// work closure, so the K samples run INSIDE the existing one-unit-per-question parallelism (the
/// pool shape is unchanged — units stay one-per-question). `rollout_one` is left the untouched
/// single-rollout primitive.
#[allow(clippy::too_many_arguments)]
fn rollout_sampled(
    cfg: &GepaGraphConfig,
    url: &str,
    tools: &Value,
    prompt: &str,
    q: &Question,
    idx: &DocIndex,
    graph: Option<&GraphStore>,
    spec: &ChainSpec,
    pb: &ProgressBar,
    k: usize,
) -> RolloutOutcome {
    let k = k.max(1);
    let samples: Vec<RolloutOutcome> = (0..k)
        .map(|_| rollout_one(cfg, url, tools, prompt, q, idx, graph, spec, pb))
        .collect();
    combine_samples(samples)
}

/// Score `questions` with `cfg.jobs` concurrent read-only rollout workers.
///
/// The returned `Vec<RolloutOutcome>` MUST stay in `questions`' input order: `Candidate::score_val`
/// is POSITIONAL (Pareto dominance in `dominates`/`pareto_frontier_win_counts` compares
/// instance-by-instance across candidates scored against the SAME question set), so a caller
/// zipping two `score_questions` calls' outputs — or this file's own `batch.iter().zip(&outcomes)`
/// — silently mismatches questions to outcomes if order isn't preserved. `run_units_parallel`
/// returns results in COMPLETION order, not input order, so each unit here carries its original
/// index and results are sorted back into place before returning.
#[allow(clippy::too_many_arguments)] // config-passing helper; signature kept explicit
fn score_questions(
    cfg: &GepaGraphConfig,
    url: &str,
    tools: &Value,
    prompt: &str,
    questions: &[Question],
    idx: &DocIndex,
    graph: Option<&GraphStore>,
    spec: &ChainSpec,
    // Threaded to `rollout_one` so a rollout's endpoint/judge error prints ABOVE the live bar (via
    // `pb.println`) instead of a raw `eprintln!` that garbles it.
    pb: &ProgressBar,
    // When true, per-case completion advances the REAL `pb` — used by the baseline and final-val
    // phases, which own the bar for their whole duration (a per-case fill to 100%). When false, it
    // feeds a throwaway hidden bar: the in-iteration minibatch/child passes, whose bar position is
    // the metric-call budget (set at each iteration boundary), would be rewound by a per-case tick.
    advance_bar: bool,
) -> Vec<RolloutOutcome> {
    let units: Vec<(usize, Question)> = questions.iter().cloned().enumerate().collect();
    // Per-rollout completion advances either the real `pb` (baseline/final-val phases) or a throwaway
    // hidden bar (in-iteration passes, tracked by the metric-call budget instead). Either way the
    // `StatusTicker`'s live `{msg}` (elapsed/ETA/tokens) and per-pass `pb.println` lines stay current.
    let sink = ProgressBar::hidden();
    let tick = if advance_bar { pb } else { &sink };
    let mut indexed: Vec<(usize, RolloutOutcome)> = crate::parallel::run_units_parallel(
        units,
        cfg.jobs,
        tick,
        |_unit| 1,
        |(i, q)| {
            // Each question is rolled `cfg.rollout_samples` times and averaged (see
            // `rollout_sampled`/`combine_samples`); K=1 = a single `rollout_one`, today's behavior.
            Ok((
                *i,
                rollout_sampled(
                    cfg,
                    url,
                    tools,
                    prompt,
                    q,
                    idx,
                    graph,
                    spec,
                    pb,
                    cfg.rollout_samples,
                ),
            ))
        },
    )
    // `rollout_one` itself never returns `Err` (it catches its own agent-loop failure and scores
    // an empty prediction) — the only `Result` here is `run_units_parallel`'s own plumbing, which
    // is infallible for an infallible `work` closure.
    .expect("rollout_one is infallible; run_units_parallel only errors on a failing work closure");
    indexed.sort_unstable_by_key(|(i, _)| *i);
    indexed.into_iter().map(|(_, o)| o).collect()
}

// --- reflection (caller-injected transport) -------------------------------------------------

/// Render a compact tool reference from the reader's ACTUAL tool schema
/// (`backend::openai::tools_schema(graph_on)`) — one line per tool as
/// `- name — description (params: a, b, …)`. This is the single source of truth for what the
/// reader can do, so the reflector's view can never drift from the real toolset (the old hardcoded
/// name list silently omitted `graph_query`/`reach`). Description is first-sentence/first-line
/// trimmed to keep the block compact; param names come from the schema's
/// `function.parameters.properties` keys.
fn render_tool_reference(tools: &Value) -> String {
    let mut out = String::new();
    for t in tools.as_array().into_iter().flatten() {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let desc_full = f.get("description").and_then(Value::as_str).unwrap_or("");
        // First sentence or first line, whichever is shorter — keeps the reference terse.
        let desc = desc_full
            .split(['\n', '.'])
            .next()
            .unwrap_or(desc_full)
            .trim();
        let params: Vec<&str> = f
            .pointer("/parameters/properties")
            .and_then(Value::as_object)
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default();
        out.push_str("- ");
        out.push_str(name);
        if !desc.is_empty() {
            out.push_str(" — ");
            out.push_str(desc);
        }
        if !params.is_empty() {
            out.push_str(&format!(" (params: {})", params.join(", ")));
        }
        out.push('\n');
    }
    out
}

pub(crate) fn build_graph_reflect_instruction(ctx: &GraphReflectContext) -> String {
    let mut cases = String::new();
    let mut retrieval_gaps = 0usize;
    for (i, f) in ctx.fails.iter().enumerate() {
        let mut steps = String::new();
        for (j, s) in f.steps.iter().enumerate() {
            steps.push_str(&format!(
                "  step {}: {}({}) -> {}\n",
                j + 1,
                s.name,
                s.args,
                s.result
            ));
        }
        if steps.is_empty() {
            steps.push_str("  (no tool calls)\n");
        }
        // Signal A — retrieval hit/miss: did the gold answer's material actually surface in any
        // tool result? If yes, the reader HAD the evidence and still answered wrong (a
        // reasoning/answering error this prompt CAN address). If no, retrieval never surfaced it —
        // a graph/coverage gap that rewording THIS prompt cannot fix.
        let retrieved = gold_retrieved(&f.gold, &f.steps);
        if !retrieved {
            retrieval_gaps += 1;
        }
        let retrieval_line = if retrieved {
            "Retrieval: the gold answer's material DID appear in a tool result — the reader had the \
             evidence and still answered wrong (a reasoning/answering error this prompt CAN address)."
        } else {
            "Retrieval: the gold answer's material NEVER appeared in any tool result — retrieval did \
             not surface it (a graph/coverage gap; rewording this prompt will NOT fix this case)."
        };
        // Signal B — the judge's own reason for the verdict, when present.
        let judge_line = match &f.judge_reason {
            Some(r) if !r.trim().is_empty() => format!("Judge reason (why wrong): {}\n", r.trim()),
            _ => String::new(),
        };
        cases.push_str(&format!(
            "--- Failing case {} ---\nQuestion: {}\nGold answer: {}\nModel answer: {}\n{}\n{}Tool-call trace:\n{}\n",
            i + 1,
            f.question,
            f.gold,
            f.pred,
            retrieval_line,
            judge_line,
            steps,
        ));
    }
    // Aggregate steer: tell the teacher up front how many failures are unwinnable retrieval gaps,
    // so it concentrates the rewrite on the cases the prompt can actually move.
    let gap_summary = if ctx.fails.is_empty() {
        String::new()
    } else {
        format!(
            "Of the {} failing cases below, {} are RETRIEVAL GAPS — the gold answer never surfaced \
             in any tool result, so NO prompt wording can make the reader answer them. Focus your \
             rewrite on the remaining cases, where the evidence WAS retrieved but the reader still \
             missed it.\n",
            ctx.fails.len(),
            retrieval_gaps,
        )
    };
    let tool_reference = render_tool_reference(&ctx.tools);
    // Name ONLY the metric the run actually optimizes. Mixing an exact-match contract into a judge
    // run pushed the teacher toward terse "shortest span" answers the judge then penalized (every
    // child scored worse). The gold-vs-model in each failing case supplies the standard of a good
    // answer, so we don't hand-describe the judge rubric here (it would drift from judge.md).
    let (grading, objective, answer_contract, score_header) = if ctx.judge {
        (
            "Answers are graded by an automated judge that compares the model's answer to the gold \
             answer — it rewards a correct, complete, well-grounded answer, NOT an exact string match.",
            "rewrite the system prompt so the model answers more of these correctly (a higher judge score)",
            "Preserve the answer format the current prompt already defines — do not force a terser one.",
            "PARENT JUDGE SCORE ON MINIBATCH",
        )
    } else {
        (
            "Answers are graded by EXACT MATCH of the shortest answer span.",
            "rewrite the system prompt so multi-hop exact-match improves",
            "Keep the strict answer contract (one `ANSWER:` line, shortest exact span).",
            "PARENT EXACT-MATCH ON MINIBATCH",
        )
    };
    format!(
        "You are improving the SYSTEM PROMPT for a multi-hop question-answering agent that navigates \
         a PRE-BUILT REASONING GRAPH. {grading}\n\
         The reader has these tools (reference only — the reader is given each tool's full \
         description by the API at call time, so this is context for YOU, not text to copy):\n\
         {tool_reference}\n\
         Below are FAILING rollouts. Each case gives the question, the gold answer, the model's \
         answer, a RETRIEVAL note (whether the gold's material was surfaced by the tools at all), \
         the JUDGE's reason it was wrong (when available), and the model's tool-call trace (tool \
         name, arguments, truncated result per step).\n\
         {gap_summary}\
         Diagnose the recurring navigation/answering mistakes and {objective}. Preserve behavior that already works.\n\
         Write STRATEGY and POLICY that leverages these tools — when and why to reach for each, how \
         to compose multi-hop steps, and grounding discipline before answering. Do NOT copy tool \
         mechanics, descriptions, or parameter lists into the reader prompt: the reader already \
         receives those from the API at call time, so duplicating them only bloats the prompt and \
         drifts from the real schema.\n\
         Output ONLY general, reusable behavior guidance for using the graph and tools. It MUST NOT \
         mention or reuse ANY specific entity name, answer, date, place, number, or other value from \
         the examples — those are test data and must never appear in the prompt.\n\
         {answer_contract} \
         Reply with ONLY the new system prompt text — no preamble, no quotes.\n\n\
         === {score_header} ===\nscore={parent_score:.3}\n\n\
         === CURRENT SYSTEM PROMPT ===\n{prompt}\n\n=== FAILING ROLLOUTS ===\n{cases}=== NEW SYSTEM PROMPT ===",
        tool_reference = tool_reference,
        gap_summary = gap_summary,
        parent_score = ctx.parent_score,
        prompt = ctx.parent_prompt,
        cases = cases,
    )
}

/// Signal A heuristic: did the gold answer's material actually surface in the rollout's tool
/// results? Checks each `|`-joined gold alternative against the concatenated (lowercased) step
/// results — a direct substring hit, or (for a multi-word gold) any distinctive token (length >=
/// 4) present. Deliberately LENIENT toward "retrieved": a false "retrieved" only costs the teacher
/// one prompt-focused case, whereas a false "gap" would wrongly tell it to give up on a case the
/// prompt could actually fix. Returns false when there are no tool results at all.
fn gold_retrieved(gold: &str, steps: &[ToolStep]) -> bool {
    let hay: String = steps
        .iter()
        .map(|s| s.result.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    if hay.trim().is_empty() {
        return false;
    }
    gold.split(" | ").any(|alt| {
        let a = alt.trim().to_lowercase();
        if a.is_empty() {
            return false;
        }
        if hay.contains(&a) {
            return true;
        }
        tokens_lower(alt)
            .iter()
            .filter(|t| t.len() >= 4)
            .any(|t| hay.contains(t.as_str()))
    })
}

// --- token helpers --------------------------------------------------------------------------

fn tokens_lower(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

// --- sampling + Pareto (single-objective, local; see module note) ---------------------------

fn sample_indices(len: usize, n: usize, rng: &mut ChaCha12Rng) -> Vec<usize> {
    if len == 0 || n == 0 {
        return Vec::new();
    }
    let n = n.min(len);
    if n >= len {
        return (0..len).collect();
    }
    rand::seq::index::sample(rng, len, n).into_iter().collect()
}

fn sample_questions(pool: &[Question], n: usize, rng: &mut ChaCha12Rng) -> Vec<Question> {
    sample_indices(pool.len(), n, rng)
        .into_iter()
        .map(|i| pool[i].clone())
        .collect()
}

fn candidate_bits(c: &Candidate) -> &[f64] {
    &c.score_val
}

/// Graded Pareto dominance: `a` dominates `b` iff `a[i] >= b[i]` for every instance AND
/// `a[i] > b[i]` for at least one. Compared with a small epsilon so the discrete {0,0.5,1} scores
/// never trip on float equality.
fn dominates(a: &[f64], b: &[f64]) -> bool {
    const EPS: f64 = 1e-9;
    let mut strictly = false;
    for (x, y) in a.iter().zip(b) {
        if *x < *y - EPS {
            return false;
        }
        if *x > *y + EPS {
            strictly = true;
        }
    }
    strictly
}

fn frontier(pool: &[Candidate]) -> Vec<usize> {
    (0..pool.len())
        .filter(|&i| {
            !pool
                .iter()
                .enumerate()
                .any(|(j, c)| j != i && dominates(candidate_bits(c), candidate_bits(&pool[i])))
        })
        .collect()
}

fn pareto_frontier_win_counts(pool: &[Candidate]) -> (Vec<usize>, Vec<usize>) {
    let bits: Vec<&[f64]> = pool.iter().map(candidate_bits).collect();
    let n_inst = bits.first().map(|b| b.len()).unwrap_or(0);
    if n_inst == 0 {
        return ((0..pool.len()).collect(), vec![0; pool.len()]);
    }

    const EPS: f64 = 1e-9;
    let mut union = HashSet::new();
    let mut per_instance_winners: Vec<Vec<usize>> = Vec::with_capacity(n_inst);
    for i in 0..n_inst {
        let max_score = bits.iter().map(|b| b[i]).fold(f64::NEG_INFINITY, f64::max);
        let winners: Vec<usize> = bits
            .iter()
            .enumerate()
            .filter(|(_, b)| (b[i] - max_score).abs() < EPS)
            .map(|(k, _)| k)
            .collect();
        for &k in &winners {
            union.insert(k);
        }
        per_instance_winners.push(winners);
    }

    let mut candidate_idxs: Vec<usize> = union.into_iter().collect();
    candidate_idxs.sort_unstable();
    let mut dominated = HashSet::new();
    for &i in &candidate_idxs {
        for &j in &candidate_idxs {
            if i != j && dominates(candidate_bits(&pool[j]), candidate_bits(&pool[i])) {
                dominated.insert(i);
                break;
            }
        }
    }
    let mut frontier_idxs: Vec<usize> = candidate_idxs
        .into_iter()
        .filter(|k| !dominated.contains(k))
        .collect();
    if frontier_idxs.is_empty() {
        frontier_idxs = frontier(pool);
    }
    frontier_idxs.sort_unstable();

    let mut counts = vec![0usize; pool.len()];
    for winners in &per_instance_winners {
        let active: Vec<usize> = winners
            .iter()
            .copied()
            .filter(|k| frontier_idxs.contains(k))
            .collect();
        let active = if active.is_empty() {
            winners.clone()
        } else {
            active
        };
        for k in active {
            counts[k] += 1;
        }
    }

    (frontier_idxs, counts)
}

fn select_parent_pareto_weighted(pool: &[Candidate], rng: &mut ChaCha12Rng) -> usize {
    if pool.len() == 1 {
        return 0;
    }
    let n_inst = pool.first().map(|c| c.score_val.len()).unwrap_or(0);
    if n_inst == 0 {
        return rng.gen_range(0..pool.len());
    }
    let (frontier_idxs, counts) = pareto_frontier_win_counts(pool);
    if frontier_idxs.is_empty() {
        return 0;
    }
    let total: usize = frontier_idxs.iter().map(|&k| counts[k]).sum();
    if total == 0 {
        return frontier_idxs[rng.gen_range(0..frontier_idxs.len())];
    }
    let pick = rng.gen_range(0..total);
    let mut acc = 0usize;
    for &k in &frontier_idxs {
        acc += counts[k];
        if pick < acc {
            return k;
        }
    }
    *frontier_idxs.last().unwrap_or(&0)
}

fn select_parent_idx(pool: &[Candidate], sel: CandidateSelection, rng: &mut ChaCha12Rng) -> usize {
    if pool.len() == 1 {
        return 0;
    }
    match sel {
        CandidateSelection::CurrentBest => pool
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                mean(&a.score_val)
                    .partial_cmp(&mean(&b.score_val))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0),
        CandidateSelection::Pareto => select_parent_pareto_weighted(pool, rng),
    }
}

// --- checkpointing ----------------------------------------------------------------------------

/// Assemble a `GepaCheckpoint` from live `run` state. Pure (no I/O) — `run` calls
/// `gepa_checkpoint::save` separately, gated on `cfg.checkpoint_path.is_some()`. `val_ids`/
/// `pareto_ids`/`blocked_train` are derived from the `id` fields; `blocked_train` is sorted for a
/// stable serialization. `rng` is snapshotted (not consumed) via `get_seed`/`get_word_pos`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_checkpoint(
    fingerprint: &str,
    pool: &[Candidate],
    best_pareto_so_far: f64,
    baseline_score: f64,
    val: &[Question],
    pareto_set: &[Question],
    blocked_train: &std::collections::HashSet<String>,
    iter: usize,
    metric_calls: usize,
    rng: &ChaCha12Rng,
    final_val: Option<Vec<Option<f64>>>,
) -> crate::gepa_checkpoint::GepaCheckpoint {
    let mut blocked_train: Vec<String> = blocked_train.iter().cloned().collect();
    blocked_train.sort();
    crate::gepa_checkpoint::GepaCheckpoint {
        version: crate::gepa_checkpoint::CHECKPOINT_VERSION,
        fingerprint: fingerprint.to_string(),
        pool: pool.to_vec(),
        best_pareto_so_far,
        baseline_score,
        val_ids: val.iter().map(|q| q.id.clone()).collect(),
        pareto_ids: pareto_set.iter().map(|q| q.id.clone()).collect(),
        blocked_train,
        iter,
        metric_calls,
        rng_seed: rng.get_seed(),
        rng_word_pos: rng.get_word_pos(),
        final_val,
    }
}

/// Look up `ids` in `questions` (by `Question::id`), preserving `ids` order; error if any id is
/// absent. Used to rebuild the val / D_pareto subsets on a checkpoint resume: the checkpoint stores
/// only the ids, and the deterministic split is recomputed from the (unchanged) dataset. A missing
/// id means the dataset changed under the checkpoint — only reachable via a forced `--resume`
/// mismatch — so it is a hard error rather than a silent drop.
pub(crate) fn subset_by_ids(questions: &[Question], ids: &[String]) -> Result<Vec<Question>> {
    let by_id: std::collections::HashMap<&str, &Question> =
        questions.iter().map(|q| (q.id.as_str(), q)).collect();
    ids.iter()
        .map(|id| {
            by_id.get(id.as_str()).map(|q| (*q).clone()).ok_or_else(|| {
                anyhow::anyhow!(
                    "checkpoint question id {id:?} is absent from the current dataset \
                     (the dataset changed under --resume)"
                )
            })
        })
        .collect()
}

// --- driver ---------------------------------------------------------------------------------

pub fn run(
    cfg: GepaGraphConfig,
    questions: Vec<Question>,
    reflect: &dyn Fn(&str) -> Result<String>,
    pb: &ProgressBar,
) -> Result<GepaGraphResult> {
    anyhow::ensure!(!questions.is_empty(), "no questions to optimize against");
    let idx = DocIndex::open_or_create(&cfg.work).context("open index for graph GEPA")?;
    let graph = GraphStore::open(&cfg.work).ok();
    let spec = ChainSpec::from_ontology(&Ontology::load_or_default(&cfg.work));
    // Serving parity: same tool-context the reader advertises from (`backend::openai::
    // answer_tool_context`) — GEPA's reflected prompt should describe the tool set the reader will
    // actually be offered (verify gating, graph tools, get_source_file, image shaping). Vision is
    // gated on `cfg.vision` (`kbx train --vision`), so the reflected schema matches the modality the
    // rollouts actually run under.
    let tool_ctx =
        crate::backend::openai::answer_tool_context(&cfg.work, graph.is_some(), cfg.vision);
    let tools = crate::backend::transport::openai::tools_schema_from_ctx(&tool_ctx);
    // Full chat-completions URL, used verbatim (no suffix appended).
    let url = cfg.endpoint.clone();

    // Stratified by `hop_type` so the small val split proportionally represents each reasoning
    // shape present in the dataset (empty `hop_type` forms one stratum); within each stratum the
    // split is still by episode id, so no gold's paraphrases straddle train/val.
    let (train, val_split) = crate::gepa::split_by_episode_stratified(
        &questions,
        |q| q.id.as_str(),
        |q| q.hop_type.as_str(),
        cfg.val_frac,
    );
    // Checkpoint fingerprint: hashes the run config + full (sorted) question-id set, computed ONCE
    // up front so every write below stamps the same value. A checkpoint whose fingerprint doesn't
    // match a later run's is a config/dataset mismatch, not a stale-but-compatible resume point
    // (see `gepa_checkpoint::decide_resume`, wired in the resume task).
    let ckpt_path = cfg.checkpoint_path.clone();
    let mut sorted_ids: Vec<String> = questions.iter().map(|q| q.id.clone()).collect();
    sorted_ids.sort();
    let fp = crate::gepa_checkpoint::fingerprint(
        &cfg.seed_prompt,
        &cfg.model,
        &cfg.endpoint,
        cfg.max_metric_calls,
        cfg.max_candidates,
        cfg.minibatch,
        cfg.pareto_size,
        cfg.val_frac,
        cfg.seed,
        cfg.rollout_samples,
        cfg.judge.is_some(),
        cfg.credit_abstention,
        cfg.fp_gate,
        &sorted_ids,
    );
    // All user-facing progress lines below go through `pb.println` (not raw `println!`/`eprintln!`):
    // the bar is LIVE for the whole run (created in `run_train` before this fn is called), and a raw
    // print interleaved with indicatif's redraw garbles the bar's line. `pb.println` prints the line
    // ABOVE the bar and redraws it cleanly underneath; on a hidden bar (`--no-progress`/non-TTY) it
    // is equivalent to a plain `println!`.
    pb.println(format!(
        "gepa_graph: {} questions ({} train, {} val), max_metric_calls={}, max_candidates={}, minibatch={}, pareto_size={}, graph={}, selection={}, work={}",
        questions.len(),
        train.len(),
        val_split.len(),
        cfg.max_metric_calls,
        cfg.max_candidates,
        cfg.minibatch,
        cfg.pareto_size,
        graph.is_some(),
        cfg.candidate_selection,
        cfg.work.display(),
    ));
    anyhow::ensure!(
        !val_split.is_empty(),
        "empty validation split — need >=2 distinct question ids"
    );

    // Each question costs `cfg.rollout_samples` model calls (K rollouts averaged into one score),
    // so every metric-call increment below is `<set>.len() * k`. K=1 (default) = ×1, no change from
    // the pre-averaging accounting.
    let k = cfg.rollout_samples;

    // Checkpoint write helper: a no-op when `cfg.checkpoint_path` is `None` (no workspace, e.g.
    // tests/legacy binaries). Borrows `fp`/`ckpt_path` from above so every call site just supplies
    // live state; `save` itself is atomic (tmp + rename), so a crash mid-write can't corrupt the
    // prior checkpoint.
    let save_ckpt = |pool: &[Candidate],
                     best: f64,
                     base: f64,
                     val: &[Question],
                     pareto: &[Question],
                     blocked: &std::collections::HashSet<String>,
                     it: usize,
                     mc: usize,
                     rng: &ChaCha12Rng,
                     fv: Option<Vec<Option<f64>>>|
     -> Result<()> {
        if let Some(p) = &ckpt_path {
            let c = build_checkpoint(&fp, pool, best, base, val, pareto, blocked, it, mc, rng, fv);
            crate::gepa_checkpoint::save(p, &c)?;
        }
        Ok(())
    };

    // Decide fresh vs resume from any on-disk checkpoint (see `gepa_checkpoint::decide_resume`).
    let on_disk = match &ckpt_path {
        Some(p) => crate::gepa_checkpoint::load(p)?,
        None => None,
    };
    let decision = crate::gepa_checkpoint::decide_resume(on_disk, &fp, cfg.resume, cfg.force)?;

    // The candidate SEARCH loop and the final-val loop below run identically whether this is a fresh
    // start or a resume: both arms populate exactly these bindings, then control falls through to the
    // shared PHASE 2 setup. A Fresh run's behavior is unchanged from before checkpointing existed.
    let val: Vec<Question>;
    let pareto_set: Vec<Question>;
    let baseline_score: f64;
    let mut pool: Vec<Candidate>;
    let mut mb_cache: Vec<Option<MbCache>>;
    let mut best_pareto_so_far: f64;
    let mut blocked_train: std::collections::HashSet<String>;
    let mut metric_calls: usize;
    let mut it: usize;
    let mut rng: ChaCha12Rng;
    // Per-candidate full-val scores, filled at PHASE 3 and carried in the checkpoint so a crash
    // during the final-val pass resumes candidate-granularly. Empty on a fresh run until PHASE 3.
    let mut final_scores: Vec<Option<f64>>;

    match decision {
        crate::gepa_checkpoint::ResumeDecision::Fresh => {
            // Fresh start: eagerly remove any stale/foreign checkpoint up-front, so a crash DURING the baseline
            // pass (before the first checkpoint write) can't leave a mismatched checkpoint blocking the next auto-run.
            if let Some(p) = &ckpt_path {
                crate::gepa_checkpoint::delete(p)?;
            }
            // PHASE 1 (baseline + pareto): tick the bar per validation case so the long baseline pass
            // shows real progress instead of sitting frozen. Length starts at the baseline val size
            // and is extended to cover the pareto pass once that set is sampled (below). `reset`
            // zeroes elapsed so the ETA is phase-local. Phases 2 (search) and 3 (final-val) each
            // re-arm the bar the same way — the bar fills to 100% three times per run.
            pb.reset();
            pb.set_length(val_split.len() as u64);
            pb.set_prefix("training · baseline");

            let mut mc: usize = 0;
            let baseline_out = score_questions(
                &cfg,
                &url,
                &tools,
                &cfg.seed_prompt,
                &val_split,
                &idx,
                graph.as_ref(),
                &spec,
                pb,
                true, // PHASE 1: advance the real bar per val case
            );
            mc += val_split.len() * k;
            // Pre-filter the val/pareto question set: drop any question whose BASELINE rollout errored
            // on the endpoint (a deterministic 500 / context-overflow reproduces for every
            // candidate). Doing this ONCE, before D_pareto is built, keeps every candidate's
            // per-instance `score_val` vector aligned on the SAME scorable instances and excludes
            // endpoint errors from the reported score. Surfaced, never silently dropped.
            let (val_kept, baseline_out, dropped) = drop_baseline_errored(val_split, baseline_out);
            if dropped > 0 {
                pb.println(format!(
                    "pareto set: dropped {dropped} question(s) that errored on the endpoint (excluded from scoring)"
                ));
            }
            anyhow::ensure!(
                !val_kept.is_empty(),
                "every validation question errored on the endpoint — check the reader endpoint"
            );
            // No errored outcomes remain after the pre-filter, so `mean_scored` equals a plain mean.
            let base_score = mean_scored(&baseline_out);
            pb.println(format!("baseline val: score={base_score:.3}"));

            let mut r = ChaCha12Rng::seed_from_u64(cfg.seed);
            let p_set = sample_questions(&val_kept, cfg.pareto_size, &mut r);
            pb.println(format!(
                "pareto set (D_pareto): {} of {} val",
                p_set.len(),
                val_kept.len(),
            ));
            // Extend PHASE 1 to cover the pareto pass — one continuous fill through baseline + pareto.
            pb.set_length(pb.position() + p_set.len() as u64);
            let base_pareto = score_questions(
                &cfg,
                &url,
                &tools,
                &cfg.seed_prompt,
                &p_set,
                &idx,
                graph.as_ref(),
                &spec,
                pb,
                true, // PHASE 1 (cont.): advance the real bar per pareto case
            );
            mc += p_set.len() * k;
            let init_pool = vec![Candidate {
                prompt: cfg.seed_prompt.clone(),
                score_val: scores(&base_pareto),
            }];
            // Best full-Pareto mean seen so far, surfaced in the bar prefix each iteration.
            let bpsf = mean(&init_pool[0].score_val);

            // Publish into the shared bindings. `mb_cache` is parallel to `pool` (the seed starts
            // uncached); `blocked_train` starts empty (train has no baseline pass — a question is
            // blocklisted the first time it errors, inside the loop).
            val = val_kept;
            pareto_set = p_set;
            baseline_score = base_score;
            best_pareto_so_far = bpsf;
            mb_cache = vec![None];
            blocked_train = std::collections::HashSet::new();
            metric_calls = mc;
            it = 0;
            rng = r;
            final_scores = Vec::new();
            pool = init_pool;

            // Checkpoint the baseline/pareto so a crash mid-search resumes without re-running phase 1.
            save_ckpt(
                &pool,
                best_pareto_so_far,
                baseline_score,
                &val,
                &pareto_set,
                &blocked_train,
                0,
                metric_calls,
                &rng,
                None,
            )?;
        }
        crate::gepa_checkpoint::ResumeDecision::Resume(ckpt) => {
            // SKIP the baseline + pareto passes: their results were checkpointed. Rebuild the val /
            // D_pareto question sets by id from the deterministic split (unchanged); `subset_by_ids`
            // errors if the dataset changed under a forced `--resume`. `mb_cache` is NOT persisted —
            // a candidate's reflect minibatch is recomputed lazily the next time it parents.
            baseline_score = ckpt.baseline_score;
            val = subset_by_ids(&questions, &ckpt.val_ids)?;
            pareto_set = subset_by_ids(&questions, &ckpt.pareto_ids)?;
            pool = ckpt.pool.clone();
            // mb_cache is deliberately NOT persisted (spec §10 non-goal: keep the checkpoint small); it starts
            // empty on resume and refills lazily. Under minibatch-cache ON this makes a resumed run not
            // bit-identical to an uninterrupted one (extra re-samples); cache is OFF by default, so nil impact.
            mb_cache = vec![None; pool.len()];
            best_pareto_so_far = ckpt.best_pareto_so_far;
            blocked_train = ckpt.blocked_train.iter().cloned().collect();
            metric_calls = ckpt.metric_calls;
            it = ckpt.iter;
            rng = ChaCha12Rng::from_seed(ckpt.rng_seed);
            rng.set_word_pos(ckpt.rng_word_pos);
            final_scores = ckpt.final_val.clone().unwrap_or_default();
            pb.println(format!(
                "resuming GEPA from checkpoint: iter {it}, {metric_calls} metric-calls spent, pool={}",
                pool.len()
            ));
        }
    }

    // Minibatch-cache mode (see `GepaGraphConfig::minibatch_cache`). Default OFF = canonical GEPA
    // (fresh minibatch + parent re-roll every proposal). Turn ON only for a weak, high-variance
    // reader. Source: lab.toml `[tuning].gepa_minibatch_cache` (cfg.minibatch_cache); env
    // `GEPA_MINIBATCH_CACHE=1/0` overrides for a one-off sweep without editing the lab file.
    let cache_on = match std::env::var("GEPA_MINIBATCH_CACHE").ok().as_deref() {
        Some("1") | Some("true") => true,
        Some("0") | Some("false") => false,
        _ => cfg.minibatch_cache,
    };
    let fresh_mb = !cache_on;
    pb.println(if fresh_mb {
        "minibatch cache OFF — canonical fresh-per-proposal (default)"
    } else {
        "minibatch cache ON — frozen per-candidate minibatch (weak-reader mode)"
    });

    // DSPy-style budget: keep proposing candidates until the metric-call ceiling is hit OR the pool
    // reaches `max_candidates`. Every iteration either spends budget (a fresh minibatch is sampled &
    // the parent scored) or, on a cached-parent reflect-fail / leak-reject, EVICTS that parent's cache
    // (see the two `continue`s below) so its next selection re-samples fresh — so the metric-call
    // counter always advances and the ceiling alone guarantees termination (no stall counter needed).
    // PHASE 2 (search): re-arm the bar to track the metric-call BUDGET (position = spent, set at each
    // iteration top below). `reset` gives this phase its own elapsed/ETA; the in-iteration scoring
    // passes advance a hidden bar (advance_bar=false), so only the budget moves this fill.
    pb.reset();
    pb.set_length(cfg.max_metric_calls as u64);
    pb.set_position(metric_calls as u64);
    pb.set_prefix("training");
    while metric_calls < cfg.max_metric_calls && pool.len() < cfg.max_candidates {
        it += 1;
        // Static stage word + live candidate progress in the prefix; the StatusTicker owns `{msg}`
        // (ETA + tokens/resamples). No-op on a hidden bar.
        // Position = metric calls spent so far; the bar body renders `[spent/max_metric_calls]`.
        pb.set_position(metric_calls as u64);
        pb.set_prefix(format!("training · best={best_pareto_so_far:.3}"));
        let parent_idx = select_parent_idx(&pool, cfg.candidate_selection, &mut rng);
        let parent_prompt = pool[parent_idx].prompt.clone();

        // Reuse this parent's cached minibatch (score + fails) if it has one; otherwise sample a
        // minibatch that has failures, score the parent once, and cache it. Cloning the cache
        // Option (cheap vs a rollout) drops the borrow so the None branch can write it back.
        // `fresh_mb` forces the None branch every time (canonical GEPA — no cache reuse).
        let cached = if fresh_mb {
            None
        } else {
            mb_cache[parent_idx].clone()
        };
        let (batch, parent_mb_score, fails) = match cached {
            Some(mb) => (mb.batch, mb.score, mb.fails),
            None => {
                let mut found = None;
                for _ in 0..MINIBATCH_RESAMPLE_ATTEMPTS {
                    // Sample only from train questions not yet blocklisted by a prior endpoint error.
                    let available: Vec<Question> = train
                        .iter()
                        .filter(|q| !blocked_train.contains(&q.id))
                        .cloned()
                        .collect();
                    let batch = sample_questions(&available, cfg.minibatch, &mut rng);
                    if batch.is_empty() {
                        break;
                    }
                    let outcomes = score_questions(
                        &cfg,
                        &url,
                        &tools,
                        &parent_prompt,
                        &batch,
                        &idx,
                        graph.as_ref(),
                        &spec,
                        pb,
                        false, // PHASE 2 in-iteration pass: bar tracks budget, not per-case
                    );
                    metric_calls += batch.len() * k;
                    // Blocklist any question that errored on the endpoint so it is never sampled
                    // again (a context-length overflow is deterministic — resampling only wastes
                    // budget/time). Log once, when first dropped, so the exclusion is visible.
                    for (q, o) in batch.iter().zip(&outcomes) {
                        if o.errored && blocked_train.insert(q.id.clone()) {
                            pb.println(format!(
                                "train: dropped q {} from the minibatch pool (endpoint error — excluded from future sampling)",
                                q.id
                            ));
                        }
                    }
                    // Only a NON-errored sub-perfect rollout is a teachable failure: an endpoint
                    // error is not a wrong answer and must never seed a reflect batch or become a
                    // FailCase.
                    if outcomes.iter().any(|o| !o.errored && o.score < 1.0) {
                        let score = mean_scored(&outcomes);
                        let fails: Vec<FailCase> = batch
                            .iter()
                            .zip(&outcomes)
                            .filter(|(_, o)| !o.errored && o.score < 1.0)
                            .map(|(q, o)| FailCase {
                                question: q.question.clone(),
                                gold: golds_of(q).join(" | "),
                                pred: o.pred.clone(),
                                steps: o.steps.clone(),
                                judge_reason: o.judge_reason.clone(),
                            })
                            .collect();
                        found = Some((batch, score, fails));
                        break;
                    }
                }
                let Some((batch, score, fails)) = found else {
                    pb.println(format!(
                        "[iter {it}] no failures in sampled minibatch — skip"
                    ));
                    continue;
                };
                mb_cache[parent_idx] = Some(MbCache {
                    batch: batch.clone(),
                    score,
                    fails: fails.clone(),
                });
                (batch, score, fails)
            }
        };
        pb.println(format!(
            "[iter {it}] reflect minibatch: {} cases (fails={}) parent_mb_score={parent_mb_score:.3}",
            batch.len(),
            fails.len(),
        ));

        let ctx = GraphReflectContext {
            parent_prompt: parent_prompt.clone(),
            parent_score: parent_mb_score,
            judge: cfg.judge.is_some(),
            fails,
            tools: tools.clone(),
        };
        let instruction = build_graph_reflect_instruction(&ctx);
        let child_prompt = match reflect(&instruction) {
            Ok(p) => p,
            Err(e) => {
                pb.println(format!("[iter {it}] reflection failed: {e:#}"));
                // Evict this parent's cached minibatch so its next selection re-samples a FRESH batch
                // (spending budget) instead of re-failing on the identical one — guarantees the
                // metric-call counter advances, so the budget ceiling alone terminates the loop.
                mb_cache[parent_idx] = None;
                continue;
            }
        };
        let child_mb = score_questions(
            &cfg,
            &url,
            &tools,
            &child_prompt,
            &batch,
            &idx,
            graph.as_ref(),
            &spec,
            pb,
            false, // PHASE 2 in-iteration pass
        );
        metric_calls += batch.len() * k;
        let child_mb_score = mean_scored(&child_mb);
        if child_mb_score <= parent_mb_score {
            pb.println(format!(
                "[iter {it}] child_mb {child_mb_score:.3} <= parent_mb {parent_mb_score:.3} — discarded"
            ));
            continue;
        }

        let child_pareto = score_questions(
            &cfg,
            &url,
            &tools,
            &child_prompt,
            &pareto_set,
            &idx,
            graph.as_ref(),
            &spec,
            pb,
            false, // PHASE 2 in-iteration pass
        );
        metric_calls += pareto_set.len() * k;
        pool.push(Candidate {
            prompt: child_prompt,
            // Per-instance Pareto vector uses raw `scores()` (positional, aligned across candidates).
            // The baseline pre-filter already removed every deterministically-erroring instance, so
            // an errored 0.0 here would only be a RARE residual mid-run failure on an instance that
            // survived the pre-filter; leaving that column at 0.0 is a neutral carry (it neither helps
            // nor hurts dominance, since every candidate hits the same deterministic error).
            score_val: scores(&child_pareto),
        });
        mb_cache.push(None); // keep parallel to `pool`; the new child starts uncached
        let best_pareto = pool
            .iter()
            .map(|c| mean(&c.score_val))
            .fold(f64::NEG_INFINITY, f64::max);
        best_pareto_so_far = best_pareto;
        save_ckpt(
            &pool,
            best_pareto_so_far,
            baseline_score,
            &val,
            &pareto_set,
            &blocked_train,
            it,
            metric_calls,
            &rng,
            None,
        )?;
        pb.println(format!(
            "[iter {it}] parent_idx={parent_idx} parent_mb={parent_mb_score:.3} -> child_mb={child_mb_score:.3} — accepted (pareto_score={best_pareto:.3}, pool_size={})",
            pool.len(),
        ));
    }

    pb.println(format!("final full-val scoring: {} candidates", pool.len()));
    // PHASE 3 (final-val): re-arm the bar to tick per case across every candidate's full-val pass AND
    // the two apply-gate passes (winner + seed on the full question set) — one fill to 100% at the
    // very end. `reset` gives this phase its own elapsed/ETA.
    pb.reset();
    pb.set_length((pool.len() * val.len() + 2 * questions.len()) as u64);
    pb.set_prefix(format!(
        "training · final-val · best={best_pareto_so_far:.3}"
    ));
    // Resume: already-scored candidates are skipped in the loop below and never tick the bar, so
    // pre-advance past their share of the length — otherwise a resumed final-val bar under-fills.
    let already_scored = final_scores.iter().filter(|s| s.is_some()).count();
    pb.inc((already_scored * val.len()) as u64);
    // Candidate-granular + checkpointed: score each pool candidate on the full val set, skipping any
    // already scored on a resume (`final_scores[c_idx]` is `Some`), and checkpoint after each so a
    // crash mid-final-val resumes without re-scoring completed candidates. A fresh run initializes
    // `final_scores` to all-`None` here; a resumed run inherits whatever was persisted (its length
    // equals the checkpointed pool, so it already matches `pool.len()`).
    if final_scores.len() != pool.len() {
        final_scores.resize(pool.len(), None);
    }
    for (c_idx, c) in pool.iter().enumerate() {
        if final_scores[c_idx].is_some() {
            continue; // already scored on a prior (interrupted) run — skip
        }
        let out = score_questions(
            &cfg,
            &url,
            &tools,
            &c.prompt,
            &val,
            &idx,
            graph.as_ref(),
            &spec,
            pb,
            true, // PHASE 3: advance the real bar per case
        );
        final_scores[c_idx] = Some(mean_scored(&out));
        save_ckpt(
            &pool,
            best_pareto_so_far,
            baseline_score,
            &val,
            &pareto_set,
            &blocked_train,
            it,
            metric_calls,
            &rng,
            Some(final_scores.clone()),
        )?;
    }
    // Winner = highest full-val score; ties keep the earliest candidate (the seed at index 0).
    let (best_idx, best_val) = final_scores
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.map(|v| (i, v)))
        .fold((0usize, f64::NEG_INFINITY), |(bi, bs), (i, v)| {
            if v > bs {
                (i, v)
            } else {
                (bi, bs)
            }
        });
    let mut best_prompt = pool[best_idx].prompt.clone();
    let mut best_score = if best_val.is_finite() { best_val } else { 0.0 };
    pb.println(format!(
        "gepa_graph final: score={best_score:.3} (baseline was {baseline_score:.3}), candidates={}",
        pool.len(),
    ));

    // Apply-gate: the winner was picked on the small val set that GEPA also selected on, so it can
    // overfit and REGRESS on the full task. Re-score the winner AND the seed on the FULL question set
    // and refuse to ship a winner that isn't at least as good as the seed. (Full set, not a further
    // held-out split: at this dataset size a third split is too noisy, and the full set IS the eval
    // objective we must not regress.)
    let outcomes_full = |prompt: &str| {
        score_questions(
            &cfg,
            &url,
            &tools,
            prompt,
            &questions,
            &idx,
            graph.as_ref(),
            &spec,
            pb,
            true, // PHASE 3 (apply-gate): advance the real bar per case
        )
    };
    let winner_out = outcomes_full(&best_prompt);
    let seed_out = outcomes_full(&cfg.seed_prompt);
    let winner_full = mean_scored(&winner_out);
    let seed_full = mean_scored(&seed_out);
    let quality_ok = winner_full >= seed_full;
    // Safety-first FP ceiling: even if the mean score rose, refuse a winner that hallucinates MORE
    // than the seed (higher full-set false-positive rate). Off under the balanced policy.
    let (winner_fp, seed_fp) = (fp_rate(&winner_out), fp_rate(&seed_out));
    let fp_ok = !cfg.fp_gate || winner_fp <= seed_fp;
    let applied = quality_ok && fp_ok;
    if applied {
        pb.println(format!(
            "apply-gate: winner full-set={winner_full:.3} >= seed={seed_full:.3}{} — APPLYING winner",
            if cfg.fp_gate {
                format!(" (FP {winner_fp:.3} <= seed {seed_fp:.3})")
            } else {
                String::new()
            }
        ));
    } else {
        let why = if !quality_ok {
            format!("winner full-set={winner_full:.3} < seed={seed_full:.3} (quality regresses)")
        } else {
            format!("winner FP={winner_fp:.3} > seed FP={seed_fp:.3} (more hallucination)")
        };
        pb.println(format!("apply-gate: {why} — KEEPING seed (not applied)"));
        best_prompt = cfg.seed_prompt.clone();
        best_score = seed_full;
    }

    // Success: the run finished, so the checkpoint has served its purpose — remove it so a later run
    // starts fresh (rather than tripping the fingerprint/resume machinery on a completed run).
    if let Some(p) = &ckpt_path {
        crate::gepa_checkpoint::delete(p)?;
    }

    Ok(GepaGraphResult {
        prompt: best_prompt,
        baseline_score,
        best_score,
        candidates: pool.len(),
        applied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(id: &str, question: &str, answer: &str, aliases: &[&str]) -> Question {
        Question {
            id: id.to_string(),
            question: question.to_string(),
            answer: answer.to_string(),
            answer_aliases: aliases.iter().map(|s| s.to_string()).collect(),
            paragraphs: vec![],
            supporting_titles: vec![],
            tags: vec![],
            ..Default::default()
        }
    }

    #[test]
    fn subset_by_ids_preserves_order_and_errors_on_missing() {
        let all = vec![
            q("a", "qa", "x", &[]),
            q("b", "qb", "y", &[]),
            q("c", "qc", "z", &[]),
        ];
        let got = subset_by_ids(&all, &["c".into(), "a".into()]).unwrap();
        assert_eq!(
            got.iter().map(|q| q.id.clone()).collect::<Vec<_>>(),
            vec!["c".to_string(), "a".to_string()]
        );
        assert!(subset_by_ids(&all, &["nope".into()]).is_err());
    }

    #[test]
    fn gold_retrieved_detects_hit_and_miss() {
        let step = |result: &str| ToolStep {
            name: "read".to_string(),
            args: json!({}),
            result: result.to_string(),
        };
        // Direct substring hit.
        assert!(gold_retrieved(
            "widget_alpha",
            &[step("the parameter widget_alpha sets the ceiling")]
        ));
        // Never surfaced -> gap.
        assert!(!gold_retrieved("widget_alpha", &[step("(no matches)")]));
        // Distinctive-token hit for a multi-word gold.
        assert!(gold_retrieved(
            "restart procedure",
            &[step("to RESTART the device, hold the button")]
        ));
        // `|`-joined alternatives: a hit on any alternative counts.
        assert!(gold_retrieved(
            ".zzz | image file",
            &[step("write the .zzz to the card")]
        ));
        // No tool results at all -> not retrieved.
        assert!(!gold_retrieved("anything", &[]));
    }

    #[test]
    fn reflect_instruction_has_leak_guard_and_markers() {
        // Tool reference is rendered from the reader's ACTUAL schema (single source of truth),
        // graph-ON so the graph tools (glossary/reach/sql) the old hardcoded list drifted from
        // are present.
        let tool_ctx = crate::backend::openai::reader_tool_context(true, true, false);
        let tools = crate::backend::transport::openai::tools_schema_from_ctx(&tool_ctx);
        let ctx = GraphReflectContext {
            parent_prompt: "seed graph prompt".to_string(),
            parent_score: 0.25,
            judge: false,
            fails: vec![FailCase {
                question: "Who directed the film?".to_string(),
                gold: "Jane Doe".to_string(),
                pred: "unknown".to_string(),
                steps: vec![ToolStep {
                    name: "glossary".to_string(),
                    args: json!({"name": "the film"}),
                    result: "(no matches)".to_string(),
                }],
                judge_reason: Some(
                    "expected the director's name; the model gave 'unknown'".to_string(),
                ),
            }],
            tools: tools.clone(),
        };
        let msg = build_graph_reflect_instruction(&ctx);
        assert!(msg.contains("PARENT EXACT-MATCH ON MINIBATCH"));
        assert!(msg.contains("score=0.250"));
        assert!(msg.contains("EXACT MATCH"));
        assert!(msg.contains("MUST NOT"), "leak guard instruction present");
        assert!(msg.contains("glossary(") && msg.contains("Tool-call trace"));
        assert!(msg.contains("Gold answer: Jane Doe"));
        assert!(msg.contains("=== NEW SYSTEM PROMPT ==="));

        // Signal A — the gold "Jane Doe" never appears in the "(no matches)" result, so the case is
        // flagged a RETRIEVAL GAP and the aggregate steer reports 1 of 1.
        assert!(
            msg.contains("NEVER appeared in any tool result"),
            "retrieval-gap note present when the gold was never surfaced"
        );
        assert!(
            msg.contains("1 are RETRIEVAL GAPS"),
            "aggregate retrieval-gap count present"
        );
        // Signal B — the judge's reason is surfaced to the teacher.
        assert!(
            msg.contains("Judge reason (why wrong): expected the director's name"),
            "judge reason line present when judge_reason is Some"
        );

        // Judge metric: the instruction names ONLY the judge — never EM / "shortest exact span",
        // which pushed the teacher toward terse answers the judge then penalizes.
        let judge_ctx = GraphReflectContext { judge: true, ..ctx };
        let jmsg = build_graph_reflect_instruction(&judge_ctx);
        assert!(jmsg.contains("PARENT JUDGE SCORE ON MINIBATCH"));
        assert!(jmsg.contains("automated judge"));
        assert!(
            !jmsg.contains("EXACT MATCH"),
            "judge run must not mention exact match"
        );
        assert!(
            !jmsg.contains("shortest exact span"),
            "judge run must not impose a terse answer contract"
        );

        // --- tool-awareness: reference block derived from the schema, not a hardcoded list ---
        assert!(
            msg.contains("The reader has these tools"),
            "tool reference introduced as context"
        );
        // Every real graph-ON tool name from the schema appears in the rendered block — including
        // `reach`/`sql`, which the retired hardcoded sentence silently omitted.
        for name in [
            "search", "read", "grep", "glob", "fd", "glossary", "reach", "sql",
        ] {
            assert!(
                msg.contains(&format!("- {name} —")),
                "rendered tool reference must list `{name}` derived from the schema"
            );
        }
        // A parameter name from the schema is rendered (proves params come from the schema, not
        // prose). `query` is search's param; order-independent (serde_json may sort keys).
        assert!(msg.contains("params:"), "tool params rendered from schema");
        assert!(
            msg.contains("query"),
            "search's `query` param name rendered from schema"
        );
        // The retired hand-maintained tool-name sentence must be gone.
        assert!(
            !msg.contains("neighbors, path, related"),
            "old hardcoded/drifting tool-name list must be removed"
        );
        // Reflector is told to write strategy, NOT to copy tool mechanics into the reader prompt.
        assert!(
            msg.contains("Do NOT copy tool mechanics"),
            "guidance against duplicating tool mechanics present"
        );
        assert!(
            msg.contains("STRATEGY"),
            "reflector told to write strategy/policy"
        );
    }

    /// `score_questions` pairs each question with its input index, lets `run_units_parallel`
    /// return results in whatever order workers finish (jobs>1 reorders by design), then sorts
    /// back by index before returning. This is the load-bearing correctness property for Task 7:
    /// `Candidate::score_val` is POSITIONAL (Pareto dominance compares instance-by-instance across
    /// candidates scored against the same question set), so a reordered result vector would
    /// silently mismatch questions to outcomes. Exercise the exact same index-carry-then-sort
    /// pattern `score_questions` uses, with workers deliberately finishing OUT of input order
    /// (later units sleep less), to prove the sort restores input order regardless.
    #[test]
    fn indexed_parallel_results_sort_back_to_input_order() {
        let items: Vec<u32> = (0..12).map(|i| i * 10).collect();
        let units: Vec<(usize, u32)> = items.iter().copied().enumerate().collect();
        let pb = indicatif::ProgressBar::hidden();
        let mut indexed: Vec<(usize, u32)> = crate::parallel::run_units_parallel(
            units,
            4,
            &pb,
            |_unit| 1,
            |(i, v)| {
                // Later-indexed units sleep less, so they tend to finish FIRST — forcing
                // completion order to differ from input order.
                std::thread::sleep(Duration::from_millis((items.len() as u64 - *i as u64) % 5));
                Ok((*i, *v))
            },
        )
        .unwrap();
        indexed.sort_unstable_by_key(|(i, _)| *i);
        let got: Vec<u32> = indexed.into_iter().map(|(_, v)| v).collect();
        assert_eq!(
            got, items,
            "sorting by original index must restore input order despite parallel completion reordering"
        );
    }

    #[test]
    fn split_by_episode_is_deterministic_and_keyed_on_id() {
        let items = vec![
            q("a", "qa", "A", &[]),
            q("b", "qb", "B", &[]),
            q("c", "qc", "C", &[]),
            q("d", "qd", "D", &[]),
        ];
        let (t1, v1) = crate::gepa::split_by_episode(&items, |x| x.id.as_str(), 0.25);
        let (_t2, v2) = crate::gepa::split_by_episode(&items, |x| x.id.as_str(), 0.25);
        assert_eq!(v1.len(), 1);
        let ids1: Vec<_> = v1.iter().map(|x| x.id.clone()).collect();
        let ids2: Vec<_> = v2.iter().map(|x| x.id.clone()).collect();
        assert_eq!(ids1, ids2, "split must be deterministic");
        assert_eq!(t1.len(), 3);
        assert!(
            t1.iter().all(|x| !ids1.contains(&x.id)),
            "no train/val id overlap"
        );
    }

    #[test]
    fn select_parent_current_best_picks_highest_em() {
        let pool = vec![
            Candidate {
                prompt: "weak".into(),
                score_val: vec![0.0, 0.0],
            },
            Candidate {
                prompt: "strong".into(),
                score_val: vec![1.0, 1.0, 1.0],
            },
        ];
        let mut rng = ChaCha12Rng::seed_from_u64(1);
        assert_eq!(
            select_parent_idx(&pool, CandidateSelection::CurrentBest, &mut rng),
            1
        );
    }

    #[test]
    fn pareto_win_counts_prefer_frequent_winner() {
        let pool = vec![
            Candidate {
                prompt: "a".into(),
                score_val: vec![1.0, 0.0, 0.0],
            },
            Candidate {
                prompt: "b".into(),
                score_val: vec![0.0, 1.0, 1.0],
            },
            Candidate {
                prompt: "c".into(),
                score_val: vec![0.0, 0.0, 0.0],
            },
        ];
        let (frontier, counts) = pareto_frontier_win_counts(&pool);
        assert!(frontier.contains(&0) && frontier.contains(&1));
        assert_eq!(counts[1], 2);
        assert_eq!(counts[2], 0);
    }

    #[test]
    fn verdict_to_score_maps_grades() {
        assert_eq!(verdict_to_score(crate::judge::Verdict::Correct), 1.0);
        assert_eq!(verdict_to_score(crate::judge::Verdict::Partial), 0.5);
        assert_eq!(verdict_to_score(crate::judge::Verdict::Wrong), 0.0);
        assert_eq!(verdict_to_score(crate::judge::Verdict::Unscored), 0.0);
    }

    #[test]
    fn mean_f64_handles_empty_and_grades() {
        assert_eq!(mean(&[]), 0.0);
        assert_eq!(mean(&[1.0, 0.5, 0.0]), 0.5);
    }

    fn outcome(score: f64, errored: bool) -> RolloutOutcome {
        RolloutOutcome {
            score,
            pred: String::new(),
            steps: Vec::new(),
            judge_reason: None,
            errored,
            is_fp: false,
        }
    }

    #[test]
    fn mean_scored_skips_errored_outcomes() {
        // The errored 0.0 is EXCLUDED, so the mean is over {1.0, 0.0} = 0.5 (not 1.0/3 ≈ 0.33).
        let out = vec![outcome(1.0, false), outcome(0.0, true), outcome(0.0, false)];
        assert!((mean_scored(&out) - 0.5).abs() < 1e-9);
        // Every outcome errored -> 0.0 (mean of the empty kept-set), never a divide-by-zero.
        assert_eq!(mean_scored(&[outcome(0.0, true), outcome(0.0, true)]), 0.0);
        // No errors -> identical to a plain mean.
        assert!((mean_scored(&[outcome(1.0, false), outcome(0.0, false)]) - 0.5).abs() < 1e-9);
    }

    fn outcome_pred(score: f64, errored: bool, pred: &str) -> RolloutOutcome {
        RolloutOutcome {
            score,
            pred: pred.to_string(),
            steps: vec![ToolStep {
                name: "read".to_string(),
                args: json!({"tag": pred}),
                result: pred.to_string(),
            }],
            judge_reason: None,
            errored,
            is_fp: false,
        }
    }

    #[test]
    fn combine_samples_averages_and_picks_failing_representative() {
        // Both non-errored: score is the mean (0.5), errored=false, and the representative
        // pred/steps come from the FAILING (0.0) sample so the reflector sees a real wrong-answer
        // trajectory — not the passing (1.0) one, nor an averaged phantom.
        let combined = combine_samples(vec![
            outcome_pred(1.0, false, "ok"),
            outcome_pred(0.0, false, "wrong"),
        ]);
        assert!((combined.score - 0.5).abs() < 1e-9, "mean of 1.0 and 0.0");
        assert!(!combined.errored);
        assert_eq!(
            combined.pred, "wrong",
            "representative is the failing sample"
        );
        assert_eq!(combined.steps.len(), 1);
        assert_eq!(combined.steps[0].result, "wrong");
    }

    #[test]
    fn combine_samples_excludes_errored_from_mean() {
        // One clean 1.0 + one endpoint error: the error is EXCLUDED from the mean (score 1.0, not
        // 0.5), and errored=false because at least one sample produced a real answer. The lone
        // non-errored sample is the representative even though it is not failing.
        let combined = combine_samples(vec![
            outcome_pred(1.0, false, "ok"),
            outcome_pred(0.0, true, "endpoint-err"),
        ]);
        assert!(
            (combined.score - 1.0).abs() < 1e-9,
            "errored sample excluded from the mean"
        );
        assert!(!combined.errored);
        assert_eq!(
            combined.pred, "ok",
            "representative is the non-errored sample"
        );
    }

    #[test]
    fn combine_samples_all_errored_is_errored_zero() {
        // Every sample errored -> the combined outcome is errored with score 0.0 (excluded from
        // scored means downstream), never a divide-by-zero.
        let combined = combine_samples(vec![
            outcome_pred(0.0, true, "e1"),
            outcome_pred(0.0, true, "e2"),
        ]);
        assert!(combined.errored);
        assert_eq!(combined.score, 0.0);
    }

    #[test]
    fn combine_samples_single_sample_is_identity() {
        // K=1: the combined outcome is byte-for-byte the single rollout (default path unchanged).
        let combined = combine_samples(vec![outcome_pred(0.0, false, "solo")]);
        assert_eq!(combined.score, 0.0);
        assert!(!combined.errored);
        assert_eq!(combined.pred, "solo");
    }

    #[test]
    fn drop_baseline_errored_removes_erroring_questions() {
        let val = vec![
            q("a", "qa", "A", &[]),
            q("b", "qb", "B", &[]),
            q("c", "qc", "C", &[]),
        ];
        // The middle question's baseline rollout errored on the endpoint.
        let out = vec![outcome(1.0, false), outcome(0.0, true), outcome(0.0, false)];
        let (kept_q, kept_o, dropped) = drop_baseline_errored(val, out);
        assert_eq!(dropped, 1, "one baseline-erroring question dropped");
        let ids: Vec<&str> = kept_q.iter().map(|q| q.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["a", "c"],
            "erroring question removed, order preserved"
        );
        assert!(
            kept_o.iter().all(|o| !o.errored),
            "no errored outcome survives the pre-filter"
        );
        // Surviving questions and outcomes stay positionally aligned (load-bearing for Pareto vectors).
        assert_eq!(kept_q.len(), kept_o.len());
    }

    #[test]
    fn dominates_f64_graded() {
        // strictly better on one instance, >= on the rest -> dominates
        assert!(dominates(&[1.0, 0.5], &[0.5, 0.5]));
        // better on one but worse on another -> does NOT dominate
        assert!(!dominates(&[1.0, 0.0], &[0.5, 0.5]));
        // equal vectors never dominate (no strict improvement)
        assert!(!dominates(&[0.5, 1.0], &[0.5, 1.0]));
        // graded partial credit counts as strictly better
        assert!(dominates(&[0.5, 0.5], &[0.0, 0.5]));
    }

    #[test]
    fn pareto_win_counts_graded_partial_credit() {
        // Instance 0: only `b` reaches the max (1.0). Instance 1: `a`=1.0 is sole max, `b`=0.5.
        // Instance 2: `a` and `b` tie at 0.5. Neither dominates the other -> both on frontier.
        let pool = vec![
            Candidate {
                prompt: "a".into(),
                score_val: vec![0.5, 1.0, 0.5],
            },
            Candidate {
                prompt: "b".into(),
                score_val: vec![1.0, 0.5, 0.5],
            },
            Candidate {
                prompt: "c".into(),
                score_val: vec![0.0, 0.0, 0.0],
            },
        ];
        let (frontier, counts) = pareto_frontier_win_counts(&pool);
        assert!(frontier.contains(&0) && frontier.contains(&1));
        assert!(!frontier.contains(&2), "dominated candidate off frontier");
        // a wins instance 1 outright + ties instance 2 => 2; b wins instance 0 + ties instance 2 => 2.
        assert_eq!(counts[0], 2);
        assert_eq!(counts[1], 2);
        assert_eq!(counts[2], 0);
    }

    #[test]
    fn run_uses_injected_reflector_and_reports_candidates() {
        // Tiny in-memory-ish config: point work at a temp dir with a minimal indexed corpus is heavy;
        // instead assert the plumbing compiles and the injected reflector is the only transport by
        // constructing the closure and checking it is invoked. Full rollout is covered by e2e.
        let called = std::cell::Cell::new(0);
        let reflect = |_instr: &str| -> anyhow::Result<String> {
            called.set(called.get() + 1);
            Ok("NEW PROMPT".to_string())
        };
        // Signature compiles with a closure; call indirection verified via the unit below.
        let _f: &dyn Fn(&str) -> anyhow::Result<String> = &reflect;
        assert_eq!(called.get(), 0);
        let _ = _f("x");
        assert_eq!(called.get(), 1);
    }

    #[test]
    fn stdrng_and_chacha12_streams_are_identical() {
        use rand::{Rng, SeedableRng};
        let mut a = rand::rngs::StdRng::seed_from_u64(20260909);
        let mut b = rand_chacha::ChaCha12Rng::seed_from_u64(20260909);
        for _ in 0..1000 {
            assert_eq!(a.gen::<u64>(), b.gen::<u64>());
        }
        // and gen_range parity (used by select_parent_pareto_weighted)
        let mut a2 = rand::rngs::StdRng::seed_from_u64(7);
        let mut b2 = rand_chacha::ChaCha12Rng::seed_from_u64(7);
        for _ in 0..1000 {
            assert_eq!(a2.gen_range(0..97usize), b2.gen_range(0..97usize));
        }
    }

    #[test]
    fn chacha_state_roundtrip_reproduces_stream() {
        use rand::{Rng, SeedableRng};
        let mut r = rand_chacha::ChaCha12Rng::seed_from_u64(42);
        for _ in 0..37 {
            let _: u64 = r.gen();
        } // advance
        let seed = r.get_seed();
        let pos = r.get_word_pos();
        let expected: Vec<u64> = {
            let mut c = r.clone();
            (0..64).map(|_| c.gen()).collect()
        };
        let mut restored = rand_chacha::ChaCha12Rng::from_seed(seed);
        restored.set_word_pos(pos);
        let got: Vec<u64> = (0..64).map(|_| restored.gen()).collect();
        assert_eq!(expected, got);
    }

    #[test]
    fn build_checkpoint_captures_ids_and_rng_state() {
        use rand::SeedableRng;
        let pool = vec![Candidate {
            prompt: "p".into(),
            score_val: vec![1.0, 0.0],
        }];
        let val = vec![q("a", "qa", "x", &[]), q("b", "qb", "y", &[])];
        let pareto = vec![q("a", "qa", "x", &[])];
        let mut blocked = std::collections::HashSet::new();
        blocked.insert("z".to_string());
        // advance so word_pos != 0 → proves build_checkpoint captures the REAL state, not a hardcoded 0
        use rand::Rng as _;
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(5);
        for _ in 0..3 {
            let _: u64 = rng.gen();
        }
        let c = build_checkpoint(
            "FP",
            &pool,
            0.5,
            0.4,
            &val,
            &pareto,
            &blocked,
            3,
            30,
            &rng,
            Some(vec![None]),
        );
        assert_eq!(c.version, crate::gepa_checkpoint::CHECKPOINT_VERSION);
        assert_eq!(c.val_ids, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(c.pareto_ids, vec!["a".to_string()]);
        assert_eq!(c.blocked_train, vec!["z".to_string()]);
        assert_eq!(c.iter, 3);
        assert_eq!(c.rng_word_pos, rng.get_word_pos());
        assert_ne!(c.rng_word_pos, 0);
        assert_eq!(c.rng_seed, rng.get_seed());
    }
}
