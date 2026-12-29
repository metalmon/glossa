//! `kbx` — the file-first eval toolkit CLI: `init` scaffolds a workspace (lab.toml + editable
//! answer/judge prompts + a starter dataset.toml + runs/), `eval run` runs a dataset.toml against
//! a corpus with the OpenAI-compatible agent backend, scores EM/F1, optionally judges each case,
//! and writes a `runs/<tag>/report.md` (+ per-case trace files) via `kb_eval::report::write_run`.
//! `eval calibrate` sweeps the answer-grounding gate's verify-threshold over a past run
//! (`kb_eval::calibrate::run`).

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use glossa::cli_fmt;
use kb_eval::backend::accounting::{
    cache_is_estimated, reset_resamples, reset_tokens, token_summary,
};
use kb_eval::backend::openai::{OpenAiBackend, DEFAULT_MAX_ROUNDS};
use kb_eval::backend::progress::StatusTicker;
use kb_eval::build::{run_build, BuildOpts, BuildStage};
use kb_eval::calibrate::{self, CalibrateArgs};
use kb_eval::dataset::Question;
use kb_eval::dataset_ops;
use kb_eval::dataset_toml::parse_dataset_toml;
use kb_eval::distil::{self, DistilArgs};
use kb_eval::finetune::{
    export_dpo, export_sft, load_trajectories_for_tag, to_jsonl, write_trajectories, SftShape,
    TrajectoryRecord,
};
use kb_eval::judge::{judge, Judgement, Verdict};
use kb_eval::lab::{self, AbstentionPolicy, LabConfig};
use kb_eval::parallel::run_units_parallel;
use kb_eval::reason::{self, ReasonArgs};
use kb_eval::report::{
    confusion_text, lexical_text, load_cases, summary_text, write_answers_csv, write_case,
    write_run, AnswerRow, CaseResult, RunMeta,
};
use kb_eval::scaffold::scaffold_init;
use kb_eval::score::{relaxed_match_any, token_f1_any};
use kb_eval::train::{self, TrainArgs};
use kb_eval::workspace::{self, KbxPaths};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
// Report the glossa engine version (kbx is co-shipped with `kb`), not the eval crate's own — so
// `kbx --version` matches `kb --version`.
#[command(name = "kbx", about = "File-first glossa eval toolkit", version = glossa::version())]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

/// `export --format` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum ExportFormat {
    /// Supervised fine-tuning demonstrations from Correct trajectories.
    Sft,
    /// Preference pairs (Correct vs Wrong) for DPO.
    Dpo,
}

/// `export --shape` values (SFT only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum ExportShape {
    /// `{"messages":[...]}` for Unsloth `apply_chat_template` (default).
    Messages,
    /// `{"conversations":[...]}` for `standardize_sharegpt`.
    Sharegpt,
}

/// `export --dpo-focus` values (DPO only). Currently a single variant — kept as an enum (rather
/// than a bare bool flag) so a future focus mode has a natural slot without a breaking CLI change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum DpoFocus {
    /// Emit ONLY pairs whose rejected trajectory spiraled past a "gain has plateaued" signal
    /// (kept searching instead of answering); skip questions lacking such a rejected candidate.
    Plateau,
}

#[derive(Subcommand)]
enum Cmd {
    /// Scaffold a fresh eval workspace at `<path>/.glossa/kbx/`: lab.toml + prompts + dataset.toml + runs/.
    Init {
        /// Corpus root (kb-style PATH resolution — explicit, else discovered upward from the cwd, else the cwd).
        path: Option<PathBuf>,
        /// Overwrite existing template files instead of skipping them.
        #[arg(long)]
        force: bool,
    },
    /// Measure what extraction costs: index one corpus with an already-built `kb`, time it per
    /// file, read back what it left in the index, and emit one `docs/benchmarks.md` row. Drives the
    /// binary as a child process on purpose — the thing measured is the thing shipped.
    Bench {
        #[command(subcommand)]
        cmd: BenchCmd,
    },
    /// Score a dataset against a corpus (`run`), or calibrate the answer-grounding gate's
    /// verify-threshold from a past run (`calibrate`).
    Eval {
        #[command(subcommand)]
        cmd: EvalCmd,
    },
    /// Post-process captured `runs/<tag>/trajectories.jsonl` into an Unsloth-ready fine-tuning
    /// dataset: SFT (`messages`/`sharegpt`) from Correct trajectories, or DPO
    /// (`prompt`/`chosen`/`rejected`) pairing a Correct against a Wrong trajectory per question.
    /// Pure deterministic post-process — no network.
    Export {
        /// Corpus root (kb-style PATH resolution) whose `runs/` holds the captured trajectories.
        path: Option<PathBuf>,
        /// Run tag(s) to read `runs/<tag>/trajectories.jsonl` from (comma-separated for several).
        #[arg(long)]
        from: String,
        /// Dataset kind to emit.
        #[arg(long, value_enum)]
        format: ExportFormat,
        /// Output JSONL file to write.
        #[arg(long)]
        out: PathBuf,
        /// SFT output shape: `messages` (default, for `apply_chat_template`) or `sharegpt`
        /// (`conversations`, for `standardize_sharegpt`). Ignored for DPO.
        #[arg(long, value_enum, default_value = "messages")]
        shape: ExportShape,
        /// SFT only: also keep Partial-verdict trajectories as demonstrations (default: Correct only).
        #[arg(long = "include-partial")]
        include_partial: bool,
        /// DPO only: max pairs emitted per question (default 1 = best Correct vs a Wrong).
        #[arg(long = "max-pairs", default_value_t = 1)]
        max_pairs: usize,
        /// DPO only: restrict to plateau-contrastive pairs — rejected must have searched past a
        /// "gain has plateaued" signal instead of answering. Questions lacking such a rejected
        /// candidate are skipped (and counted). Without this flag, DPO pairing still BIASES the
        /// rejected choice toward a spiraled trajectory when several Wrong ones exist, but falls
        /// back to any Wrong so today's behavior is preserved when nothing plateaued.
        #[arg(long = "dpo-focus", value_enum)]
        dpo_focus: Option<DpoFocus>,
        /// SFT only: stable-partition kept trajectories so ones containing a plateau turn come
        /// first (a light up-weight of "reacted to the signal and still answered correctly"
        /// demonstrations). Default off = today's input order.
        #[arg(long = "sft-prefer-signal")]
        sft_prefer_signal: bool,
    },
    /// Build a corpus's reasoning graph: extract -> candidates -> judge -> finalize.
    Build {
        /// Corpus root (kb-style PATH resolution — explicit, else discovered upward from the cwd, else the cwd).
        path: Option<PathBuf>,
        /// Which stage(s) of the pipeline to run.
        #[arg(long, value_enum, default_value = "all")]
        stage: BuildStage,
        /// Restrict extraction to a single document (its corpus-relative path).
        #[arg(long)]
        doc: Option<String>,
        /// Only extract the first N enumerated documents.
        #[arg(long)]
        limit: Option<usize>,
        /// Reasoning-scope denylist substring (repeatable): skip mining any doc whose path contains
        /// it. MERGED with `lab.toml` `[tuning] reasoning_exclude`. E.g. --exclude "CODESYS Control V3".
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Reasoning-scope allowlist substring (repeatable): mine ONLY docs whose path contains it
        /// (after --exclude). MERGED with `lab.toml` `[tuning] reasoning_only`. Empty = all non-excluded.
        #[arg(long = "only")]
        only: Vec<String>,
        /// Bypass the incremental delta (which by default extracts only new/changed docs) for a
        /// full rebuild: extract every document and re-judge every candidate pair.
        #[arg(long)]
        force: bool,
        /// Skip units already recorded done in the build checkpoint.
        #[arg(long)]
        resume: bool,
        /// Never draw the progress bar, even on a TTY.
        #[arg(long = "no-progress")]
        no_progress: bool,
        /// Optional size guard (stage 3): cap the facts fed to one entity-group bridge-judge call.
        /// DEFAULT 0 = NO CAP — judge every group whole and trust the model to return no links for a
        /// generic/co-mention-only entity (that is the whole point of the group judge); the model's
        /// large context fits realistic groups. Set a positive N only as an escape hatch for a
        /// pathologically huge group, where it judges the first N (deterministic) and logs the drop.
        #[arg(long = "bridge-max-facts", default_value_t = 0)]
        bridge_max_facts: usize,
        /// Feed images the `read` tool returns (page rasters / embedded figures) to the
        /// extraction model as vision input, so scanned/image-only content can still yield
        /// grounded facts. OFF by default: the text-only extraction path stays byte-identical to
        /// today, and images are large on the wire.
        #[arg(long = "vision", env = "GLOSSA_VISION")]
        vision: bool,
        /// Sampling temperature for the extract-stage model call.
        #[arg(long = "build-temp", default_value_t = 0.8)]
        build_temp: f64,
        /// Number of chunks folded into a single extract-stage model call (default 3). Falls back
        /// to `lab.toml`'s `[tuning] chunks_per_round`, then the built-in default, when unset.
        #[arg(long = "chunks-per-round")]
        chunks_per_round: Option<usize>,
        /// Agent-loop round cap for the extract stage (default 30). Falls back to `lab.toml`'s
        /// `[tuning] max_rounds`, then the built-in default, when unset.
        #[arg(long = "max-rounds")]
        max_rounds: Option<usize>,
        /// Worker-pool size for the extract stage only (default 3); judge stays sequential
        /// (it writes directly via `apply_upsert`, not through the pool). Falls back to
        /// `lab.toml`'s `[tuning] jobs_build`, then the built-in default, when unset. `0` clamps
        /// to 1 (never zero workers).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// GEPA-optimize a corpus's `answer.md` (the answer-agent system prompt) against its
    /// `dataset.toml`, applying the winner back onto the workspace only when it strictly beats
    /// the seed prompt's full-val EM.
    Train {
        /// Corpus root (kb-style PATH resolution — explicit, else discovered upward from the cwd, else the cwd).
        path: Option<PathBuf>,
        /// Dataset-relative budget preset (tiny|light|medium|heavy): sizes the metric-call ceiling
        /// as mult×N (N = answerable golds) and the candidate cap. Mutually exclusive with
        /// --max-metric-calls / --max-full-evals; defaults to `light` when none is passed.
        #[arg(long, value_enum)]
        auto: Option<train::AutoPreset>,
        /// Raw hard ceiling on total reader rollouts (metric calls) for the search — used verbatim.
        /// Mutually exclusive with --auto / --max-full-evals.
        #[arg(long = "max-metric-calls")]
        max_metric_calls: Option<usize>,
        /// Budget as K full passes over the N answerable golds (max_metric_calls = K×N). Mutually
        /// exclusive with --auto / --max-metric-calls.
        #[arg(long = "max-full-evals")]
        max_full_evals: Option<usize>,
        /// Minibatch size for per-candidate rollouts (default 3).
        #[arg(long)]
        minibatch: Option<usize>,
        /// Fraction of the dataset held out as the full-validation split (default 0.2).
        #[arg(long = "val-frac")]
        val_frac: Option<f64>,
        /// Max size of the Pareto frontier retained across candidates (default 12).
        #[arg(long = "pareto-size")]
        pareto_size: Option<usize>,
        /// Candidate-selection strategy (e.g. "pareto").
        #[arg(long = "candidate-selection", default_value = "pareto")]
        candidate_selection: String,
        /// Selection metric: "judge" (the default; graded LLM judge scoring
        /// Correct=1.0/Partial=0.5/Wrong=0.0 via lab.toml's [judge] endpoint + judge.md) or
        /// "exact" (exact-match EM; use for datasets with short factoid answers).
        #[arg(long, default_value = "judge")]
        metric: String,
        /// Override the workspace's default `dataset.toml`.
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Override the workspace's default `answer.md` (the seed prompt to optimize).
        #[arg(long)]
        prompt: Option<PathBuf>,
        /// Override the workspace's default `reflect.md` (the reflector's system prompt).
        #[arg(long = "reflect-prompt")]
        reflect_prompt: Option<PathBuf>,
        /// Run tag (report dir name under runs/). Default: a generated tag.
        #[arg(long)]
        tag: Option<String>,
        /// Seed the run's RNG explicitly (default: derived from the tag).
        #[arg(long = "rng-seed")]
        rng_seed: Option<u64>,
        /// Never copy the winning prompt back onto the workspace's `answer.md` — dry-run/inspect
        /// only, still writes `runs/<tag>/answer.md`.
        #[arg(long = "no-apply")]
        no_apply: bool,
        /// Never draw the progress bar, even on a TTY.
        #[arg(long = "no-progress")]
        no_progress: bool,
        /// Worker-pool size for concurrent read-only rollouts (default 3). Falls back to
        /// `lab.toml`'s `[tuning] jobs_train`, then the built-in default, when unset. `0` clamps
        /// to 1 (never zero workers).
        #[arg(long)]
        jobs: Option<usize>,
        /// Override the `lab.toml` path (default `<root>/.glossa/kbx/lab.toml`). Use to run a
        /// cross-model job: point train at e.g. `lab.35b.toml` while a concurrent `kbx eval` uses
        /// `lab.9b.toml`. Prompt files still come from the workspace.
        #[arg(long)]
        lab: Option<PathBuf>,
        /// Resume an interrupted run from its on-disk GEPA checkpoint — even if the run's fingerprint
        /// no longer matches the current config. Errors if there is no checkpoint to resume.
        #[arg(long, conflicts_with = "force")]
        resume: bool,
        /// Discard any existing GEPA checkpoint and start a fresh run (overwrites it as it proceeds).
        #[arg(long, conflicts_with = "resume")]
        force: bool,
        /// Enable the reader anti-loop (plateau) in train rollouts — mirrors the MCP server's
        /// `--dedup`/`GLOSSA_MCP_DEDUP`. OFF by default (`config::defaults::DEDUP`), so GEPA
        /// optimizes under a default-config prod server's retrieval feedback; pass to train on the
        /// plateau signal (spec: dedup unification §4.4). Env `GLOSSA_MCP_DEDUP`.
        #[arg(long = "dedup", env = "GLOSSA_MCP_DEDUP")]
        dedup: bool,
        /// Feed the reader `read`-tool images (page rasters / embedded figures) as vision input
        /// during GEPA rollouts, so a prompt trained for an image-bearing corpus optimizes under
        /// the SAME modality it will be served. OFF by default (text-only rollouts, byte-identical
        /// to today). Mirrors `kbx build --vision` / `kbx eval run --vision`. Env `GLOSSA_VISION`.
        #[arg(long = "vision", env = "GLOSSA_VISION")]
        vision: bool,
    },
    /// Phase-2 of graph construction: backward query-side synthesis (one `chain_one_seed` pass per
    /// grounded terminal, fan-out), checkpointed for `--resume`, then finalize.
    Reason {
        /// Corpus root (kb-style PATH resolution — explicit, else discovered upward from the cwd, else the cwd).
        path: Option<PathBuf>,
        /// Restrict seeds to this node_type (default: the ontology's grounding-required types).
        #[arg(long = "seed-type")]
        seed_type: Option<String>,
        /// Soft cap on predecessors synthesized per backward step (default 3).
        #[arg(long = "fanout-max")]
        fanout_max: Option<usize>,
        /// Agent-loop round cap for one seed's backward-synth pass (default 30). Falls back to
        /// `lab.toml`'s `[tuning] max_rounds`, then the built-in default, when unset.
        #[arg(long = "max-rounds")]
        max_rounds: Option<usize>,
        /// Only process the first N (in seed-pool order) grounded seeds.
        #[arg(long)]
        limit: Option<usize>,
        /// Clear this run's checkpoint first — a true full rebuild of the typed layer's seed marks.
        #[arg(long)]
        force: bool,
        /// Skip seeds already recorded done in the reason checkpoint.
        #[arg(long)]
        resume: bool,
        /// Never draw the progress bar, even on a TTY.
        #[arg(long = "no-progress")]
        no_progress: bool,
        /// Worker-pool size for seed workers (default 3). Falls back to `lab.toml`'s `[tuning]
        /// jobs_reason`, then the built-in default, when unset. `0` clamps to 1 (never zero
        /// workers).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Densify the graph with the strong model (`lab.distil`), adding the reasoning the weak
    /// build+reason pass missed — the default. `--emit-golds <file>` instead runs the synthetic
    /// (question, answer) gold generator (the former default): seed from a grounded node, explore
    /// the corpus read-only, propose one gated gold per attempt, and write the kept ones to that
    /// file.
    Distil {
        /// Corpus root (kb-style PATH resolution — explicit, else discovered upward from the cwd, else the cwd).
        path: Option<PathBuf>,
        /// Run the synthetic gold generator instead of densify, writing kept `(question, answer)`
        /// golds to this dataset TOML — the same shape `kbx eval --dataset`/`kbx reason --gold`
        /// read back. Absent: densify runs (the default).
        #[arg(long = "emit-golds")]
        emit_golds: Option<PathBuf>,
        /// Restrict densify to a single document (its corpus-relative path). Densify mode only.
        #[arg(long)]
        doc: Option<String>,
        /// Reasoning-scope denylist substring (repeatable), MERGED with `[tuning] reasoning_exclude`:
        /// never densify a doc whose path contains it. Densify mode only.
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Reasoning-scope allowlist substring (repeatable), MERGED with `[tuning] reasoning_only`:
        /// densify ONLY docs whose path contains it (after --exclude). Densify mode only.
        #[arg(long = "only")]
        only: Vec<String>,
        /// Clear this run's densify checkpoint first — a full rebuild of the densify pass.
        /// Densify mode only.
        #[arg(long)]
        force: bool,
        /// Skip documents already recorded done in the densify checkpoint. Densify mode only.
        #[arg(long)]
        resume: bool,
        /// Number of chunks folded into a single densify round (default 3). Falls back to
        /// `lab.toml`'s `[tuning] chunks_per_round`, then the built-in default, when unset.
        /// Densify mode only.
        #[arg(long = "chunks-per-round")]
        chunks_per_round: Option<usize>,
        /// Agent-loop round cap for the densify pass (default 30). Falls back to `lab.toml`'s
        /// `[tuning] max_rounds`, then the built-in default, when unset. Densify mode only.
        #[arg(long = "max-rounds")]
        max_rounds: Option<usize>,
        /// Number of synthetic golds to ATTEMPT (the gate may drop some). Use this OR `--target`.
        /// Golds mode only (`--emit-golds`).
        #[arg(long)]
        count: Option<usize>,
        /// Keep generating until this many golds are KEPT (accumulate to a target), instead of a
        /// fixed attempt count. Bounded by `--max-attempts` so a stubborn gate can't loop forever.
        /// Golds mode only.
        #[arg(long)]
        target: Option<usize>,
        /// Attempt ceiling when `--target` is set (default: target x 4). Stops and reports the
        /// shortfall honestly if the target isn't reached within this many attempts. Golds mode
        /// only.
        #[arg(long = "max-attempts")]
        max_attempts: Option<usize>,
        /// Dataset TOML to write (default `<kbx>/dataset.synthetic.toml`); overridden by
        /// `--emit-golds` when both are given. Always overwritten. Golds mode only.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Restrict seeds to this node_type (default: the ontology's grounding-required types,
        /// or every non-structural declared type when none are marked `requires_grounding`).
        /// Golds mode only.
        #[arg(long = "seed-type")]
        seed_type: Option<String>,
        /// Never draw the progress bar, even on a TTY.
        #[arg(long = "no-progress")]
        no_progress: bool,
        /// Worker-pool size for the densify pass (default 3). Falls back to `lab.toml`'s
        /// `[tuning] jobs_distil`, then the built-in default, when unset. `0` clamps to 1 (never
        /// zero workers). Densify mode only.
        #[arg(long)]
        jobs: Option<usize>,
        /// Run the CHAIN-driven alias enricher instead of densify: add search aliases to
        /// alias-poor reasoning nodes so `glossary`/`resolve` match how users phrase questions.
        /// Ignored when `--emit-golds` is also given (golds mode wins).
        #[arg(long = "aliases-only")]
        aliases_only: bool,
        /// A reasoning node is "alias-poor" (enriched by `--aliases-only`) when it has fewer than
        /// this many aliases (default 3). Alias mode only.
        #[arg(long = "min-aliases", default_value_t = 3)]
        min_aliases: usize,
        /// Skip already-well-covered terminals: a terminal fed by this many or more existing
        /// incoming chaining chains is dropped from the seed pool, spreading generation to
        /// under-covered terminals and avoiding near-duplicate golds. Unset = no filter. Golds
        /// mode only (`--emit-golds`).
        #[arg(long = "max-chains")]
        max_chains: Option<usize>,
    },
    /// Operate on `dataset.toml`-shape files (stat / merge / validate / dedup / sample). All
    /// subcommands read+write through the single case parser, round-tripping every `[[case]]`
    /// field.
    Dataset {
        #[command(subcommand)]
        cmd: DatasetCmd,
    },
    /// NLI answer-grounding verifier maintenance (model download + readiness check).
    Nli {
        #[command(subcommand)]
        cmd: NliCmd,
    },
    /// In-process cross-encoder reranker diagnostics.
    Rerank {
        #[command(subcommand)]
        cmd: RerankCmd,
    },
}

/// `kbx nli` subcommands: `download` fetches the ONNX model + tokenizer so `[verify.nli].model_dir`
/// has something to point at; `check` is a readiness doctor that reports whether the NLI verifier
/// will actually run for a corpus or has silently fallen back to AC-only.
#[derive(Subcommand)]
enum NliCmd {
    /// Download the ONNX model + tokenizer into a local dir (the dir `[verify.nli].model_dir` points
    /// at). No network happens until this runs. Simple mode pulls a precision variant from the
    /// default repo; `--repo`/`--file` override for third-party models.
    Download {
        /// HuggingFace repo id. Omitted ⇒ the default NLI repo (`metalmon80/rubert-nli-threeway-onnx`).
        #[arg(long)]
        repo: Option<String>,
        /// Git revision / branch / tag. Omitted ⇒ the repo's default: `main`, except for a repo
        /// we do not publish, which is pinned to a reviewed commit (see `download::default_revision`).
        #[arg(long)]
        revision: Option<String>,
        /// Local directory to write into (created if absent).
        #[arg(long)]
        to: PathBuf,
        /// Explicit file list (third-party models); mutually exclusive with `--fp16`/`--int8`.
        /// Empty ⇒ the standard variant set (see `--fp32`/`--fp16`/`--int8`; none ⇒ fp16).
        #[arg(long = "file")]
        files: Vec<String>,
        /// Fetch the fp32 variant, saved locally as `model.onnx`. The parity reference — use it to
        /// tell a precision problem from a real one; prod does not serve it.
        #[arg(long)]
        fp32: bool,
        /// Fetch the fp16 variant, saved locally as `model.onnx`. GPU/prod, and the DEFAULT: the
        /// measured best arm — half the size of fp32, twice the speed, and faithful to it.
        #[arg(long)]
        fp16: bool,
        /// Fetch the int8 variant, saved locally as `model.onnx`. CPU rows only — on a GPU fp16
        /// wins on every axis at once.
        #[arg(long)]
        int8: bool,
        /// Fetch the burn/wgpu engine's weights instead: `model.safetensors` + tokenizer + config
        /// (f32 only — burn has no fp16/int8 path), for the `vulkan` row.
        #[arg(long)]
        burn: bool,
        /// Suppress the progress bar (it is already suppressed when stderr is not a terminal).
        #[arg(long = "no-progress")]
        no_progress: bool,
    },
    /// Report whether the NLI verifier will actually run for a corpus, or why it fails open to AC.
    /// Resolves `[verify.nli]`; every flag below overrides one piece of it, so the same command
    /// probes either the configured deployment or a model dir no corpus points at yet.
    Check {
        /// Corpus root (kb-style PATH resolution, like other kbx subcommands).
        path: Option<PathBuf>,
        /// Model dir to probe instead of `[verify.nli].model_dir` — e.g. one just downloaded.
        /// Implies the in-process scorer.
        #[arg(long = "model-dir")]
        model_dir: Option<PathBuf>,
        /// Softmax index of the entailment class, as `[verify.nli].entail_index` would set it.
        #[arg(long = "entail-index")]
        entail_index: Option<usize>,
        /// Compute device: `cpu` | `cuda` | `directml` | `coreml` | `rocm`. A single value with
        /// automatic CPU fallback. Defaults to the corpus's configured device.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id the provider binds to. Defaults to the corpus's.
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB, so the gate can share a card. Defaults to the corpus's.
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Per-batch token budget. Defaults to `[verify.nli].batch_tokens` — which is what you
        /// want, since the budget is part of the session's identity.
        #[arg(long = "batch-tokens")]
        batch_tokens: Option<usize>,
        /// ONNX Runtime intra-op threads. Defaults to the corpus's.
        #[arg(long = "intra-threads")]
        intra_threads: Option<usize>,
        /// Probe a REMOTE NLI scorer at this base URL instead of a local model. Implies the http
        /// scorer; defaults to `[verify.nli].endpoint` when the corpus configures one.
        #[arg(long = "endpoint")]
        endpoint: Option<String>,
        /// Remote probe timeout (ms). Defaults to the corpus's, else the engine default.
        #[arg(long = "timeout-ms")]
        timeout_ms: Option<u64>,
        /// Optional Bearer api-key for the remote endpoint. Defaults to the corpus's.
        #[arg(long = "api-key")]
        api_key: Option<String>,
        /// Print one machine-readable JSON object instead of the human report — the same facts,
        /// with stable field names, for an installer that gates acceptance on this command. The
        /// exit code is deliberately 0 even for NOT READY (the diagnosis IS the result), so read
        /// `ready`/`verdict`, never `$?`.
        #[arg(long)]
        json: bool,
    },
    /// Measure what a larger batch buys the NLI gate on THIS device, under the deployment
    /// `[verify.nli]` describes, and print the budget to configure. Prints only — `nli set
    /// --batch-tokens N` writes. Refuses a remote scorer (batching is that server's) and a GPU that
    /// did not actually bind (that session is on CPU, where a cross-encoder pool is a thermal
    /// hazard). The chosen batch's peak then stays RESIDENT for the life of every process that
    /// serves with it, and it ADDS UP with `[rerank].batch_tokens` on one device.
    Fit {
        /// Corpus root (kb-style PATH resolution, like `check`).
        path: Option<PathBuf>,
        /// Model dir to measure instead of `[verify.nli].model_dir`. Implies the in-process scorer.
        #[arg(long = "model-dir")]
        model_dir: Option<PathBuf>,
        /// Compute device to measure on. Defaults to the corpus's configured device — the whole
        /// point of a fit is that the number is device-specific.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id the provider binds to. Defaults to the corpus's.
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB. Defaults to the corpus's.
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Ceiling on the sweep, in rows per batch (clamped to 64, the most the planner puts in one
        /// batch). Load-bearing: the sweep's own peak stays resident too, so this caps what the
        /// measurement itself costs.
        #[arg(long = "max-rows", default_value_t = 32)]
        max_rows: usize,
        /// Row length to measure at, in tokens. Default AND ceiling: the length the engine runs
        /// (512) -- above it the tokenizer truncates, so the sweep would time 512-token rows and
        /// recommend a budget for rows that do not exist. Fitting at the length a corpus actually
        /// produces is a different, legitimate answer.
        #[arg(long = "seq")]
        seq: Option<usize>,
        /// Passes per size; the MIDDLE reading of each size is kept (one lucky pass must not
        /// take the recommendation).
        #[arg(long = "repeats", default_value_t = 3)]
        repeats: usize,
        /// How close to the best a smaller size must be to win the recommendation.
        #[arg(long = "tolerance", default_value_t = kb_eval::fit::DEFAULT_TOLERANCE)]
        tolerance: f64,
    },
    /// Write `[verify.nli]` (model_dir + scorer, optional entail_index/mode) into the corpus
    /// `ontology.toml`, preserving all other tables/comments. Pairs with `download` + `check`.
    Set {
        /// Corpus root (kb-style PATH resolution, like `check`).
        path: Option<PathBuf>,
        /// Local model dir (what `download --to` produced). Written to `[verify.nli].model_dir`.
        #[arg(long = "model-dir")]
        model_dir: PathBuf,
        /// Scorer backend. Written to `[verify.nli].scorer`.
        #[arg(long, default_value = "in_process")]
        scorer: String,
        /// Entailment softmax class index; written to `[verify.nli].entail_index` only if given.
        #[arg(long = "entail-index")]
        entail_index: Option<usize>,
        /// Also set `[verify].mode` (ac|nli|combined) — only written if given. NLI still needs
        /// calibrated thresholds (`kbx eval calibrate`) to actually fire; `set` only wires the model.
        #[arg(long)]
        mode: Option<String>,
        /// Compute device: `cpu` | `cuda` | `directml` | `rocm`. A single value with automatic
        /// CPU fallback (e.g. `--device cuda` runs on GPU, falling back to CPU). Written to
        /// `[verify.nli].device` only if given.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id the CUDA/DirectML/ROCm EP binds to. Written to `[verify.nli].gpu_id`
        /// only if given; unset leaves the EP on its default device (today's behavior).
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB for the NLI EP, so NLI can share a GPU with an LLM. Written to
        /// `[verify.nli].gpu_mem_mb` only if given. Effective on CUDA (memory limit + arena);
        /// ROCm honors only arena growth; DirectML/CoreML expose no memory option in this ort build.
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Per-batch token budget, written to `[verify.nli].batch_tokens` only if given. This is
        /// what `nli fit` recommends; the batch's peak stays RESIDENT, and it adds up with
        /// `[rerank].batch_tokens` on a shared device. Inert under `scorer = "http"`.
        #[arg(long = "batch-tokens")]
        batch_tokens: Option<usize>,
    },
}

/// `kbx rerank` subcommands: `check` is a readiness doctor mirroring `kbx nli check` — it probes
/// the reranker's execution provider and reports whether the model actually ranks a known-relevant
/// passage above a known-irrelevant one.
#[derive(Subcommand)]
enum RerankCmd {
    /// Probe the reranker's execution provider and run a fixed relevant-vs-irrelevant sanity pair,
    /// reporting `ep_active` and both scores. Resolves the deployment from the corpus's `[rerank]`
    /// — the same way `kbx nli check` and `kbx rerank fit` do — so `kbx rerank check` with no flags
    /// probes exactly what retrieval will use. Every flag below overrides that; passing
    /// `--model-dir` alone still works for a model dir no corpus points at.
    Check {
        /// Corpus root (kb-style PATH resolution: explicit if given, else discovered from the
        /// current directory upward, else the current directory). Supplies the `[rerank]` defaults
        /// for every flag below.
        path: Option<PathBuf>,
        /// Local model dir holding the cross-encoder ONNX weights + tokenizer. Defaults to
        /// `[rerank].model_dir`. Omit when probing a remote scorer with `--endpoint`.
        #[arg(long = "model-dir")]
        model_dir: Option<PathBuf>,
        /// Compute device: `cpu` | `cuda` | `directml` | `rocm`. A single value with automatic
        /// CPU fallback (e.g. `--device cuda` runs on GPU, falling back to CPU). Defaults to the
        /// corpus's configured device.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id the CUDA/DirectML/ROCm EP binds to. Defaults to `[rerank].gpu_id`.
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB for the reranker EP, so it can share a GPU with an LLM or
        /// the NLI verifier. Defaults to `[rerank].gpu_mem_mb`.
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Per-batch token budget. Defaults to `[rerank].batch_tokens`, which is what you want:
        /// the budget is part of the session's identity, so probing without the configured value
        /// builds a session shape production never does — and skips the load-time check that would
        /// name a budget the device cannot take.
        #[arg(long = "batch-tokens")]
        batch_tokens: Option<usize>,
        /// ONNX Runtime intra-op threads. Defaults to `[rerank].intra_threads`, same reason.
        #[arg(long = "intra-threads")]
        intra_threads: Option<usize>,
        /// Probe a REMOTE reranker at this base URL instead of a local model dir. Reports
        /// reachability + the inversion guard.
        #[arg(long = "endpoint")]
        endpoint: Option<String>,
        /// Remote probe timeout (ms). Defaults to `[rerank].timeout_ms`, else 5000. Left as an
        /// `Option` on purpose: with a clap default there is no way to tell "the operator asked for
        /// 5000" from "clap filled it in", and the corpus value would lose either way.
        #[arg(long = "timeout-ms")]
        timeout_ms: Option<u64>,
        /// Optional Bearer api-key for the remote endpoint.
        #[arg(long = "api-key")]
        api_key: Option<String>,
        /// Remote backend: tei | vllm | llamacpp | kbi | jina | cohere. Names the server so the
        /// probe sends the right wire shape. Defaults to `[rerank].backend`, else `kbi` — same
        /// `Option` reasoning as `--timeout-ms`.
        #[arg(long = "backend")]
        backend: Option<String>,
        /// Served-model name for a Jina-family `--backend` (e.g. vLLM); omit for kbi / llama.cpp.
        #[arg(long = "model")]
        model: Option<String>,
        /// Print one machine-readable JSON object instead of the human report — the same facts,
        /// with stable field names, for an installer that gates acceptance on this command. The
        /// exit code is deliberately 0 even for NOT READY (the diagnosis IS the result), so read
        /// `ready`/`verdict`, never `$?`.
        #[arg(long)]
        json: bool,
    },
    /// Download the reranker ONNX + tokenizer into a local dir (the dir `[rerank].model_dir` points
    /// at). Simple mode pulls a precision variant from the default reranker repo; `--repo`/`--file`
    /// override for third-party models. Mirrors `kbx nli download`.
    Download {
        /// HuggingFace repo id. Omitted ⇒ the default reranker repo
        /// (`sshalimov04/ru-reranker-edge-150m`).
        #[arg(long)]
        repo: Option<String>,
        /// Git revision / branch / tag. Omitted ⇒ the repo's default: `main`, except for a repo
        /// we do not publish, which is pinned to a reviewed commit (see `download::default_revision`).
        #[arg(long)]
        revision: Option<String>,
        /// Local directory to write into (created if absent).
        #[arg(long)]
        to: PathBuf,
        /// Explicit file list (third-party models); mutually exclusive with `--fp16`/`--int8`.
        /// Empty ⇒ the standard variant set (no variant flag ⇒ fp16).
        #[arg(long = "file")]
        files: Vec<String>,
        /// Fetch the fp32 variant, saved locally as `model.onnx`. The parity reference; prod does
        /// not serve it.
        #[arg(long)]
        fp32: bool,
        /// Fetch the fp16 variant, saved locally as `model.onnx`. GPU/prod, and the DEFAULT.
        #[arg(long)]
        fp16: bool,
        /// Fetch the int8 variant (`model.int8.onnx`), saved locally as `model.onnx`. CPU.
        #[arg(long)]
        int8: bool,
        /// Fetch the burn/wgpu engine's weights instead: `model.safetensors` + tokenizer + config
        /// from the `-burn` repo (f32 only — burn has no fp16/int8 path), for the `vulkan` row.
        #[arg(long)]
        burn: bool,
        /// Suppress the progress bar (it is already suppressed when stderr is not a terminal).
        #[arg(long = "no-progress")]
        no_progress: bool,
    },
    /// Write `[rerank]` (model_dir + scorer, optional pool_size/device/gpu_*) into the
    /// corpus `ontology.toml`, preserving all other tables/comments. Pairs with `download` + `check`.
    Set {
        /// Corpus root (kb-style PATH resolution, like `nli set`).
        path: Option<PathBuf>,
        /// Local model dir (what `download --to` produced). Written to `[rerank].model_dir`.
        #[arg(long = "model-dir")]
        model_dir: PathBuf,
        /// Scorer backend. Written to `[rerank].scorer`.
        #[arg(long, default_value = "in_process")]
        scorer: String,
        /// Candidate pool size to rerank; written to `[rerank].pool_size` only if given.
        #[arg(long = "pool-size")]
        pool_size: Option<usize>,
        /// Compute device: `cpu` | `cuda` | `directml` | `rocm`. A single value with automatic
        /// CPU fallback. Written to `[rerank].device` only if given.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id the EP binds to. Written to `[rerank].gpu_id` only if given.
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB for the reranker EP. Written to `[rerank].gpu_mem_mb`
        /// only if given.
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Per-batch token budget, written to `[rerank].batch_tokens` only if given. This is what
        /// `rerank fit` recommends; the batch's peak stays RESIDENT, and it adds up with
        /// `[verify.nli].batch_tokens` on a shared device. Inert under `scorer = "http"`.
        #[arg(long = "batch-tokens")]
        batch_tokens: Option<usize>,
    },
    /// Measure what a larger batch buys the reranker on THIS device, under the deployment `[rerank]`
    /// describes, and print the budget to configure. Prints only — `rerank set --batch-tokens N`
    /// writes. Refuses a remote scorer and a GPU that did not actually bind; see `nli fit`.
    Fit {
        /// Corpus root (kb-style PATH resolution, like `set`). Its `[rerank]` supplies the model dir,
        /// device and scorer unless the flags below override them.
        path: Option<PathBuf>,
        /// Local model dir, overriding `[rerank].model_dir`.
        #[arg(long = "model-dir")]
        model_dir: Option<PathBuf>,
        /// Compute device, overriding `[rerank].device`.
        #[arg(long = "device")]
        device: Option<String>,
        /// GPU device id, overriding `[rerank].gpu_id`.
        #[arg(long = "gpu-id")]
        gpu_id: Option<i32>,
        /// GPU arena memory cap in MB, overriding `[rerank].gpu_mem_mb`. Bounds the sweep where ORT
        /// enforces it (CUDA/ROCm; DirectML takes no memory option in this ort build).
        #[arg(long = "gpu-mem-mb")]
        gpu_mem_mb: Option<usize>,
        /// Ceiling on the sweep, in rows per batch (clamped to 64, the planner's own maximum).
        #[arg(long = "max-rows", default_value_t = 32)]
        max_rows: usize,
        /// Row length to measure at, in tokens. Default AND ceiling: the length the engine runs (512).
        #[arg(long = "seq")]
        seq: Option<usize>,
        /// Passes per size; the MIDDLE reading of each size is kept (one lucky pass must not
        /// take the recommendation).
        #[arg(long = "repeats", default_value_t = 3)]
        repeats: usize,
        /// How close to the best a smaller size must be to win the recommendation.
        #[arg(long = "tolerance", default_value_t = kb_eval::fit::DEFAULT_TOLERANCE)]
        tolerance: f64,
    },
}

/// Default HF repos for the two in-process cross-encoder models — used by `download` when `--repo`
/// is omitted (the convenient path); overridable via `--repo` for third-party models.
const NLI_DEFAULT_REPO: &str = "metalmon80/rubert-nli-threeway-onnx";
/// The reranker points at the upstream publisher rather than a re-published copy: its exports live
/// under `onnx/` with the exporter's own names, which `Variant::onnx_candidates` resolves. Weights
/// are ModernBERT (150M), distilled from the bge-reranker-v2-m3 this replaced. Defined in the lib
/// because `kbi`'s `resolve_model_dir` needs the same id and the same pinned revision.
const RERANK_DEFAULT_REPO: &str = kb_eval::download::RERANK_REPO;
/// The same two models as safetensors, for the burn/wgpu engine — which reads `.safetensors` and
/// cannot read ONNX at all. The NLI weights are the upstream ones unchanged (`cointegrated/...`),
/// re-published so a deployment pins ONE account.
///
/// The reranker needs no separate repo: its upstream publishes `model.safetensors` at the root
/// beside the ONNX exports, which is exactly the file set `burn_files` asks for. Pointing both at
/// one id is deliberate, and the test below asserts it so a future split is a visible edit.
const NLI_BURN_REPO: &str = "metalmon80/rubert-nli-threeway-burn";
const RERANK_BURN_REPO: &str = RERANK_DEFAULT_REPO;

/// Resolve the precision variant from the `download` flags. `--fp32`/`--fp16`/`--int8` are mutually
/// exclusive; a variant flag cannot combine with an explicit `--file` list. `None` ⇒ no variant
/// named, and the caller then takes [`DEFAULT_DOWNLOAD_VARIANT`].
fn resolve_variant(
    fp32: bool,
    fp16: bool,
    int8: bool,
    files: &[String],
) -> Result<Option<kb_eval::download::Variant>> {
    use kb_eval::download::Variant;
    let named = [("--fp32", fp32), ("--fp16", fp16), ("--int8", int8)]
        .into_iter()
        .filter(|(_, on)| *on)
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    if named.len() > 1 {
        anyhow::bail!("{} are mutually exclusive", named.join(" and "));
    }
    if !files.is_empty() && !named.is_empty() {
        anyhow::bail!(
            "--file cannot be combined with {} (explicit files vs variant)",
            named[0]
        );
    }
    Ok(if fp32 {
        Some(Variant::Fp32)
    } else if fp16 {
        Some(Variant::Fp16)
    } else if int8 {
        Some(Variant::Int8)
    } else {
        None
    })
}

/// What `download` fetches when no variant flag is given: the same precision `kbi` serves by
/// default (`--nli-variant`/`--rerank-variant`, both fp16), so "download the model" and "what runs
/// in production" mean the same file. It used to be fp32, which measured twice the latency of fp16
/// for a 0.0023 mean logit difference and twice the size — strictly worse on every axis.
const DEFAULT_DOWNLOAD_VARIANT: kb_eval::download::Variant = kb_eval::download::Variant::Fp16;

/// The files a burn model directory needs: the safetensors weights plus the tokenizer and config
/// every engine reads. Named here rather than in `download.rs`'s variant logic because this is not
/// a precision variant — it is a different serialization of the same model, for a different engine.
fn burn_files() -> Vec<String> {
    ["model.safetensors", "tokenizer.json", "config.json"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// Resolve the effective HF repo: the explicit `--repo` when given, else the per-command baked
/// default (the convenient path). Kept a pure fn so both branches are unit-tested without network.
fn resolve_repo(repo: Option<String>, default_repo: &str) -> String {
    repo.unwrap_or_else(|| default_repo.to_string())
}

/// Shared `download` dispatch for both `nli` and `rerank`: resolve the repo (default when omitted)
/// and the variant, fetch (explicit `--file` list, else the variant's file set → canonical
/// `model.onnx`), and print a summary.
#[allow(clippy::too_many_arguments)]
fn run_download(
    default_repo: &str,
    burn_repo: &str,
    repo: Option<String>,
    revision: Option<String>,
    to: PathBuf,
    files: Vec<String>,
    fp32: bool,
    fp16: bool,
    int8: bool,
    burn: bool,
    no_progress: bool,
) -> Result<()> {
    if burn && (fp32 || fp16 || int8) {
        anyhow::bail!(
            "--burn cannot be combined with --fp32/--fp16/--int8: those are ONNX precision \n             variants, and the burn engine reads safetensors (f32 only today)"
        );
    }
    // `--burn` swaps BOTH the default repo and the file set; an explicit `--repo` still wins, so a
    // third-party safetensors model is `--burn --repo <id>`.
    let (default_repo, files) = if burn {
        (
            burn_repo,
            if files.is_empty() {
                burn_files()
            } else {
                files
            },
        )
    } else {
        (default_repo, files)
    };
    let repo = resolve_repo(repo, default_repo);
    // Resolved from the FINAL repo id, so `--burn` (which swaps the repo) and an explicitly typed
    // `--repo` both get the right revision, and a third-party repo we have no pin for stays on its
    // branch exactly as before.
    let revision =
        revision.unwrap_or_else(|| kb_eval::download::default_revision(&repo).to_string());
    let variant = resolve_variant(fp32, fp16, int8, &files)?;
    let downloaded = if !files.is_empty() {
        kb_eval::download::download_files(&repo, &revision, &files, &to, no_progress)?
    } else {
        kb_eval::download::download_variant(
            &repo,
            &revision,
            &to,
            variant.unwrap_or(DEFAULT_DOWNLOAD_VARIANT),
            no_progress,
        )?
    };
    let mut total = 0u64;
    for (path, bytes) in &downloaded {
        println!("downloaded {} ({bytes} bytes)", path.display());
        total += bytes;
    }
    println!(
        "downloaded {} file(s), {total} bytes total from {repo}",
        downloaded.len()
    );
    Ok(())
}

/// `kbx eval` subcommands: `run` is the former flat `kbx eval <path>` (BREAKING: now `kbx eval run
/// <path>`), added alongside `calibrate` (the answer-grounding gate's verify-threshold sweep,
/// `kb_eval::calibrate::run`) so `eval` can host both without a name clash.
/// `bench` hosts the measurement verbs. Today only `extract`, which is phase 1 of the
/// omnivorous-extraction design: a baseline every later phase reports its delta against.
#[derive(Subcommand)]
enum BenchCmd {
    /// Index a corpus with an already-built `kb` and report what it cost.
    Extract(BenchExtractArgs),
}

#[derive(clap::Args, Debug)]
struct BenchExtractArgs {
    /// Corpus to measure. Pass a COPY of a real corpus: a `--force` pass rebuilds its index, and
    /// on a corpus whose manifest predates the current schema it also migrates it.
    corpus: PathBuf,
    /// The `kb` binary to measure — a CI artifact, not a local build.
    #[arg(long)]
    bin: PathBuf,
    /// Generate a synthetic corpus at `corpus` first, with this many documents.
    #[arg(long)]
    generate: Option<usize>,
    /// Seed for `--generate`. The same seed must give a byte-identical corpus, or a phase-to-phase
    /// delta measures the corpus instead of the code.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// With `--generate`, append five files doubling from 1 MiB to 16 MiB — the per-file-size
    /// ceiling, and the memory evidence on platforms where peak RSS is not measured.
    #[arg(long)]
    ladder: bool,
    /// Ladder sizes in MiB instead of the default doubling, e.g. `--ladder-sizes 8,10,12,14,16` to
    /// bisect a step one doubling jumped over, or `32,64` to go past the top of it. Implies
    /// `--ladder`; sizes need not double, and `--generate 0 --ladder-sizes …` measures the ladder
    /// alone, which is what a replication of one large file costs least as.
    #[arg(long, value_delimiter = ',')]
    ladder_sizes: Vec<u64>,
    /// How many distinct words the generated prose draws from, Zipf-weighted. The default 32 makes
    /// a corpus with enormous posting lists and near-duplicate text — a pathological shape for an
    /// inverted index, and the reason the first tail measurements could not be told apart from a
    /// corpus-size effect. Pass something realistic (tens of thousands) to separate the two: the
    /// byte count and chunk count do not change.
    #[arg(long)]
    vocab: Option<usize>,
    /// Token to sample `df(token)/n_chunks` for, repeatable. Supplied rather than discovered so
    /// successive phases compare the same ratio; defaults to the generator's planted markers.
    ///
    /// ASCII only, in practice: a non-ASCII argument does not survive argv to a native Windows
    /// binary (it arrives as one replacement char per cp1251 byte). Use `--df-tokens-file` for a
    /// Russian corpus — which is most of them.
    #[arg(long = "df-token")]
    df_tokens: Vec<String>,
    /// Read the tokens from a UTF-8 file instead, one per line (`#` comments and blanks skipped).
    /// This is the only way to sample a Cyrillic token on Windows.
    #[arg(long)]
    df_tokens_file: Option<PathBuf>,
    /// How many `kb read` calls to time. The spec requires the read path, not only indexing.
    #[arg(long, default_value_t = 20)]
    reads: usize,
    /// Index incrementally instead of with `--force`.
    #[arg(long)]
    no_force: bool,
    /// Write a tiny `zz-tail-sentinel/tiny.md` into the corpus first, so that every file it already
    /// holds gets a real per-file duration and the row's Tail is the finalize alone. **Only on a
    /// corpus that exists to be measured** — a generated one, or a copy from `just bench-copy`: it
    /// adds a document and a chunk.
    #[arg(long)]
    tail_sentinel: bool,
    /// Write the full JSON report here as well as printing the markdown row.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Subcommand)]
enum EvalCmd {
    /// Score a dataset against a corpus (the former `kbx eval <path>`).
    Run(EvalArgs),
    /// Sweep the verify-gate threshold over a run and (optionally) write it to ontology.toml.
    Calibrate(CalibrateArgs),
    /// Run-free Full Chain Retrieval: does BM25 retrieval surface the WHOLE gold source set per
    /// question? Reports FCR + partial recall by hop_type. No reader/judge/GPU.
    Fcr(kb_eval::fcr::FcrArgs),
}

/// `kbx dataset` subcommands — pure file ops on the `[[case]]` dataset format (logic lives in
/// `kb_eval::dataset_ops`; this layer only parses args and prints).
#[derive(Subcommand)]
enum DatasetCmd {
    /// Print counts/breakdowns for a dataset file (read-only): hop_type, answerable, needs_graph,
    /// alias coverage, duplicate/blank counts, and question/answer length min/median/max.
    Stat {
        /// Dataset TOML to inspect.
        file: PathBuf,
    },
    /// Append `--from`'s cases into `--into`: dedup by normalized question, re-id colliding ids,
    /// back `--into` up to `<into>.bak`, then write the merged set.
    Merge {
        /// Source dataset whose cases are appended.
        #[arg(long)]
        from: PathBuf,
        /// Destination dataset, merged in place (backed up to `<into>.bak` first).
        #[arg(long)]
        into: PathBuf,
    },
    /// Check a dataset (non-empty q/a, valid hop_type, unique ids); exit non-zero on any issue.
    Validate {
        /// Dataset TOML to validate.
        file: PathBuf,
    },
    /// Remove normalized-duplicate questions (keep first), backing up to `<file>.bak` first.
    Dedup {
        /// Dataset TOML to dedup in place.
        file: PathBuf,
    },
    /// Print N cases chosen with a seeded RNG (reproducible).
    Sample {
        /// Dataset TOML to sample from.
        file: PathBuf,
        /// Number of cases to print (>= total prints all).
        #[arg(short = 'n')]
        n: usize,
        /// RNG seed for a reproducible sample (default 0).
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init { path, force } => {
            // spec-A: honors state-dir once kbx grows the --root/--state-dir flags; co-located
            // (single PATH) walk-up discovery for now.
            let root = workspace::resolve(path).root;
            let paths = scaffold_init(&root, force)?;
            cli_fmt::summary(&[("workspace", paths.kbx_dir.display().to_string())]);
            Ok(())
        }
        Cmd::Bench {
            cmd: BenchCmd::Extract(args),
        } => run_bench_extract(args),
        Cmd::Eval {
            cmd: EvalCmd::Run(args),
        } => run_eval(args),
        Cmd::Eval {
            cmd: EvalCmd::Calibrate(args),
        } => calibrate::run(args),
        Cmd::Eval {
            cmd: EvalCmd::Fcr(args),
        } => kb_eval::fcr::run_fcr(args),
        Cmd::Export {
            path,
            from,
            format,
            out,
            shape,
            include_partial,
            max_pairs,
            dpo_focus,
            sft_prefer_signal,
        } => run_export(ExportArgs {
            path,
            from,
            format,
            out,
            shape,
            include_partial,
            max_pairs,
            dpo_focus,
            sft_prefer_signal,
        }),
        Cmd::Build {
            path,
            stage,
            doc,
            limit,
            exclude,
            only,
            force,
            resume,
            no_progress,
            bridge_max_facts,
            vision,
            build_temp,
            chunks_per_round,
            max_rounds,
            jobs,
        } => {
            // spec-A: honors state-dir once kbx grows the --root/--state-dir flags; co-located
            // (single PATH) walk-up discovery for now.
            let paths = workspace::resolve(path);
            let report = run_build(
                paths,
                BuildOpts {
                    stage,
                    doc,
                    limit,
                    exclude,
                    only,
                    force,
                    resume,
                    no_progress,
                    bridge_max_facts,
                    vision,
                    build_temp,
                    chunks_per_round,
                    max_rounds,
                    jobs,
                },
            )?;
            cli_fmt::summary(&[
                ("docs_extracted", report.docs_extracted.len().to_string()),
                ("groups_judged", report.groups_judged.to_string()),
            ]);
            Ok(())
        }
        Cmd::Train {
            path,
            auto,
            max_metric_calls,
            max_full_evals,
            minibatch,
            val_frac,
            pareto_size,
            candidate_selection,
            metric,
            dataset,
            prompt,
            reflect_prompt,
            tag,
            rng_seed,
            no_apply,
            no_progress,
            jobs,
            lab,
            resume,
            force,
            dedup,
            vision,
        } => train::run_train(
            path,
            TrainArgs {
                auto,
                max_metric_calls,
                max_full_evals,
                minibatch,
                val_frac,
                pareto_size,
                candidate_selection,
                dataset,
                prompt,
                reflect_prompt,
                tag,
                rng_seed,
                no_apply,
                no_progress,
                jobs,
                metric,
                lab,
                resume,
                force,
                dedup,
                vision,
            },
        ),
        Cmd::Reason {
            path,
            seed_type,
            fanout_max,
            max_rounds,
            limit,
            force,
            resume,
            no_progress,
            jobs,
        } => reason::run_reason(
            path,
            ReasonArgs {
                seed_type,
                fanout_max,
                max_rounds,
                limit,
                force,
                resume,
                no_progress,
                jobs,
            },
        ),
        Cmd::Distil {
            path,
            emit_golds,
            doc,
            exclude,
            only,
            force,
            resume,
            chunks_per_round,
            max_rounds,
            count,
            target,
            max_attempts,
            out,
            seed_type,
            no_progress,
            jobs,
            aliases_only,
            min_aliases,
            max_chains,
        } => distil::run(
            path,
            DistilArgs {
                count,
                target,
                max_attempts,
                out,
                seed_type,
                no_progress,
                doc,
                exclude,
                only,
                force,
                resume,
                chunks_per_round,
                max_rounds,
                emit_golds,
                jobs,
                aliases_only,
                min_aliases,
                max_chains,
            },
        ),
        Cmd::Dataset { cmd } => run_dataset(cmd),
        Cmd::Nli {
            cmd:
                NliCmd::Download {
                    repo,
                    revision,
                    to,
                    files,
                    fp32,
                    fp16,
                    int8,
                    burn,
                    no_progress,
                },
        } => run_download(
            NLI_DEFAULT_REPO,
            NLI_BURN_REPO,
            repo,
            revision,
            to,
            files,
            fp32,
            fp16,
            int8,
            burn,
            no_progress,
        ),
        Cmd::Nli {
            cmd:
                NliCmd::Check {
                    path,
                    model_dir,
                    entail_index,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    batch_tokens,
                    intra_threads,
                    endpoint,
                    timeout_ms,
                    api_key,
                    json,
                },
        } => kb_eval::nli_check::nli_check(
            path,
            kb_eval::nli_check::NliOverrides {
                model_dir,
                entail_index,
                device,
                gpu_id,
                gpu_mem_mb,
                batch_tokens,
                intra_threads,
                endpoint,
                timeout_ms,
                api_key,
            },
            json,
        ),
        Cmd::Nli {
            cmd:
                NliCmd::Set {
                    path,
                    model_dir,
                    scorer,
                    entail_index,
                    mode,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    batch_tokens,
                },
        } => kb_eval::nli_check::nli_set(
            path,
            model_dir,
            scorer,
            entail_index,
            mode,
            device,
            gpu_id,
            gpu_mem_mb,
            batch_tokens,
        ),
        Cmd::Nli {
            cmd:
                NliCmd::Fit {
                    path,
                    model_dir,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    max_rows,
                    seq,
                    repeats,
                    tolerance,
                },
        } => kb_eval::nli_check::nli_fit(
            path,
            kb_eval::nli_check::NliOverrides {
                model_dir,
                device,
                gpu_id,
                gpu_mem_mb,
                ..Default::default()
            },
            max_rows,
            seq,
            repeats,
            tolerance,
        ),
        Cmd::Rerank {
            cmd:
                RerankCmd::Check {
                    path,
                    model_dir,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    batch_tokens,
                    intra_threads,
                    endpoint,
                    timeout_ms,
                    api_key,
                    backend,
                    model,
                    json,
                },
        } => run_rerank_check(RerankCheckArgs {
            path,
            model_dir,
            device,
            gpu_id,
            gpu_mem_mb,
            batch_tokens,
            intra_threads,
            endpoint,
            timeout_ms,
            api_key,
            backend,
            model,
            json,
        }),
        Cmd::Rerank {
            cmd:
                RerankCmd::Download {
                    repo,
                    revision,
                    to,
                    files,
                    fp32,
                    fp16,
                    int8,
                    burn,
                    no_progress,
                },
        } => run_download(
            RERANK_DEFAULT_REPO,
            RERANK_BURN_REPO,
            repo,
            revision,
            to,
            files,
            fp32,
            fp16,
            int8,
            burn,
            no_progress,
        ),
        Cmd::Rerank {
            cmd:
                RerankCmd::Set {
                    path,
                    model_dir,
                    scorer,
                    pool_size,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    batch_tokens,
                },
        } => kb_eval::rerank_check::rerank_set(
            path,
            model_dir,
            scorer,
            pool_size,
            device,
            gpu_id,
            gpu_mem_mb,
            batch_tokens,
        ),
        Cmd::Rerank {
            cmd:
                RerankCmd::Fit {
                    path,
                    model_dir,
                    device,
                    gpu_id,
                    gpu_mem_mb,
                    max_rows,
                    seq,
                    repeats,
                    tolerance,
                },
        } => run_rerank_fit(
            path, model_dir, device, gpu_id, gpu_mem_mb, max_rows, seq, repeats, tolerance,
        ),
    }
}

/// Everything `kbx rerank check` accepts. A struct because the resolver takes twelve values and a
/// positional list that long is its own kind of defect.
struct RerankCheckArgs {
    path: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    device: Option<String>,
    gpu_id: Option<i32>,
    gpu_mem_mb: Option<usize>,
    batch_tokens: Option<usize>,
    intra_threads: Option<usize>,
    endpoint: Option<String>,
    timeout_ms: Option<u64>,
    api_key: Option<String>,
    backend: Option<String>,
    model: Option<String>,
    json: bool,
}

/// `kbx rerank check` — resolve the deployment from the corpus's `[rerank]`, with every flag as an
/// override, exactly like `kbx rerank fit` and `kbx nli check` already do.
///
/// This used to take `--model-dir` and nothing else: it could not see a corpus at all, so an
/// operator had to copy the model dir, device, GPU id, memory cap, batch budget and thread count
/// out of `ontology.toml` by hand, and a forgotten `--batch-tokens` probed a session shape
/// production never builds. The sibling `fit` command had resolved the corpus all along.
fn run_rerank_check(a: RerankCheckArgs) -> anyhow::Result<()> {
    let kbx_paths = kb_eval::workspace::resolve(a.path);
    let glossa_dir = kb_eval::workspace::glossa_dir(&kbx_paths.root);
    let cfg = glossa::retrieve::config::RerankConfig::resolve(&glossa_dir);

    // A corpus configured for a remote scorer is probed remotely without anyone passing a flag —
    // the same "report what this deployment actually does" contract `kbx nli check` has.
    let remote = a
        .endpoint
        .clone()
        .or_else(|| (cfg.scorer.as_deref() == Some("http")).then(|| cfg.endpoint.clone())?);
    if let Some(endpoint) = remote {
        let timeout_ms = a.timeout_ms.unwrap_or(cfg.timeout_ms);
        let api_key = a.api_key.or_else(|| cfg.api_key.clone());
        let backend = a.backend.unwrap_or_else(|| cfg.backend.clone());
        let model = a.model.or_else(|| cfg.model.clone());
        #[cfg(feature = "http-scorer")]
        {
            println!(
                "{}",
                kb_eval::rerank_check::probe_remote_rerank(
                    &endpoint, timeout_ms, api_key, &backend, model
                )
            );
            return Ok(());
        }
        #[cfg(not(feature = "http-scorer"))]
        {
            let _ = (timeout_ms, api_key, backend, model);
            anyhow::bail!(
                "rebuild kbx with --features http-scorer to probe a remote endpoint ({endpoint})"
            );
        }
    }

    let Some(model_dir) = a.model_dir.or_else(|| cfg.model_dir.clone()) else {
        anyhow::bail!(
            "no reranker model dir: pass --model-dir, or run `kbx rerank set` so [rerank].model_dir \
             names one (and `--endpoint <url>` probes a remote scorer instead)"
        );
    };
    kb_eval::rerank_check::rerank_check(
        model_dir,
        a.device.or_else(|| {
            cfg.execution_providers
                .iter()
                .find(|p| *p != "cpu")
                .cloned()
        }),
        a.gpu_id.or(cfg.ep_device),
        a.gpu_mem_mb.or(cfg.ep_mem_limit_mb),
        a.batch_tokens.or(cfg.batch_tokens),
        a.intra_threads.or(cfg.intra_threads),
        a.json,
    )
}

/// `kbx rerank fit` — resolve the deployment from `[rerank]` (flags override), hand the neighbour's
/// configured budget along so the report can print both halves of the sum, and sweep.
#[allow(clippy::too_many_arguments)]
fn run_rerank_fit(
    path: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    device: Option<String>,
    gpu_id: Option<i32>,
    gpu_mem_mb: Option<usize>,
    max_rows: usize,
    seq: Option<usize>,
    repeats: usize,
    tolerance: f64,
) -> anyhow::Result<()> {
    let kbx_paths = kb_eval::workspace::resolve(path);
    let glossa_dir = kb_eval::workspace::glossa_dir(&kbx_paths.root);
    let cfg = glossa::retrieve::config::RerankConfig::resolve(&glossa_dir);
    let nli = glossa::gate::config::VerifyConfig::resolve(&glossa_dir);
    let Some(model_dir) = model_dir.or_else(|| cfg.model_dir.clone()) else {
        anyhow::bail!(
            "no reranker model dir: pass --model-dir, or run `kbx rerank set` so [rerank].model_dir \
             names one"
        );
    };
    // The NLI gate is only a neighbour when it takes memory on this device: a remote one does not.
    let neighbour = (nli.model_dir.is_some() && nli.scorer.as_deref() != Some("http"))
        .then(|| ("nli gate".to_string(), nli.batch_tokens));
    kb_eval::rerank_check::rerank_fit(&kb_eval::rerank_check::FitOpts {
        model_dir,
        device: device.or_else(|| {
            cfg.execution_providers
                .iter()
                .find(|p| *p != "cpu")
                .cloned()
        }),
        gpu_id: gpu_id.or(cfg.ep_device),
        gpu_mem_mb: gpu_mem_mb.or(cfg.ep_mem_limit_mb),
        max_rows,
        seq,
        repeats,
        tolerance,
        scorer: cfg.scorer.clone(),
        backend: Some(cfg.backend.clone()),
        neighbour,
    })
}

#[derive(clap::Args)]
struct EvalArgs {
    /// Corpus root (kb-style PATH resolution: explicit if given, else discovered from the
    /// current directory upward, else the current directory).
    path: Option<PathBuf>,
    /// Run tag (report dir name under runs/). Default: slug(root)-slug(dataset).
    #[arg(long)]
    tag: Option<String>,
    /// Override the workspace's default `dataset.toml`.
    #[arg(long)]
    dataset: Option<PathBuf>,
    /// Override the workspace's default `answer.md` (the answer-agent system prompt file).
    #[arg(long)]
    prompt: Option<PathBuf>,
    /// Override the workspace's default `judge.md`.
    #[arg(long)]
    judge: Option<PathBuf>,
    /// Only run the first N cases (after --tag-filter).
    #[arg(long)]
    limit: Option<usize>,
    /// Only run cases whose `tags` include this value.
    #[arg(long = "tag-filter")]
    tag_filter: Option<String>,
    /// Skip LLM judging even if lab.toml has a [judge] endpoint configured.
    #[arg(long = "no-judge")]
    no_judge: bool,
    /// Skip cases whose id already has a persisted result under runs/<tag>/cases/, then merge
    /// the old + newly-run cases into the final report.
    #[arg(long)]
    resume: bool,
    /// Never draw the progress bar, even on a TTY.
    #[arg(long = "no-progress")]
    no_progress: bool,
    /// Worker-pool size for the per-case reader+judge loop (default 3). Falls back to
    /// `lab.toml`'s `[tuning] jobs_eval`, then the built-in default, when unset. `0` clamps to
    /// 1 (never zero workers). `1` reproduces the sequential run exactly.
    #[arg(long)]
    jobs: Option<usize>,
    /// Record each case's full chat trajectory (system+user, every tool round, final answer)
    /// to `runs/<tag>/trajectories.jsonl`, joining the judge verdict as the reward — the raw
    /// material for `kbx export`. OFF by default: no file, no overhead, byte-identical.
    #[arg(long)]
    capture: bool,
    /// With `--capture`, run each case this many times so several varied trajectories per
    /// question accumulate (the reader is stochastic at temp>0) — needed for DPO pairs.
    /// Ignored without `--capture`; the reported EM/F1/verdict still come from the first sample.
    #[arg(long, default_value_t = 1)]
    samples: usize,
    /// Predict-only: run the agent over the dataset's questions WITHOUT scoring — skips the
    /// judge, keeps `answerable=false` cases (there are no golds to be un/answerable), and
    /// tolerates empty gold answers. Use for a fresh question list you only want answered. The
    /// end-of-run graded-quality summary is omitted (nothing to score against).
    #[arg(long = "no-gold")]
    no_gold: bool,
    /// Also write a flat question->answer CSV for handing to the customer to grade — always with
    /// a trailing blank `quality` column. With golds it also carries `gold`+`verdict`; under
    /// `--no-gold` just `id;question;answer;quality`. Excel-oriented: UTF-8 BOM (Cyrillic opens
    /// on double-click), `;`-separated (the list separator most non-US Excel locales expect), and
    /// every field collapsed to one line (no row spill). A relative path resolves under
    /// `runs/<tag>/` (never the indexed corpus); absolute is used as given.
    #[arg(long)]
    answers: Option<PathBuf>,
    /// Override the `lab.toml` path (default `<root>/.glossa/kbx/lab.toml`). Use to run a
    /// cross-model job: point eval at e.g. `lab.9b.toml` while a concurrent `kbx train` uses
    /// `lab.35b.toml`. Prompt files still come from the workspace.
    #[arg(long)]
    lab: Option<PathBuf>,
    /// Enable vision: advertise read(page_image) and feed returned page images to the model
    /// (matches an MCP server launched with --vision). Off by default.
    #[arg(long)]
    vision: bool,
    /// Enable the retrieval anti-loop dedup (repeat/streak/plateau markers on the retrieval
    /// tools) in the eval reader — mirrors the MCP server's `--dedup`/`GLOSSA_MCP_DEDUP`. OFF by
    /// default (`config::defaults::DEDUP`), so an eval run left at the default sees the SAME
    /// (no-marker) retrieval bodies a default-config prod MCP server serves — eval/prod parity
    /// (spec: dedup unification §4.4). Set to reproduce a deployment that runs with `--dedup`.
    /// Note: with dedup off, GEPA/fine-tuning never see the plateau training signal — pass
    /// `--dedup=true` for a run that wants it. Env `GLOSSA_MCP_DEDUP`.
    #[arg(long = "dedup", env = "GLOSSA_MCP_DEDUP", action = clap::ArgAction::SetTrue)]
    dedup: bool,
}

struct ExportArgs {
    path: Option<PathBuf>,
    from: String,
    format: ExportFormat,
    out: PathBuf,
    shape: ExportShape,
    include_partial: bool,
    max_pairs: usize,
    dpo_focus: Option<DpoFocus>,
    sft_prefer_signal: bool,
}

/// The concrete files/dirs an `eval` run reads from and writes to, after folding the workspace's
/// `KbxPaths` defaults with any `--dataset`/`--prompt`/`--judge` CLI overrides. `root` doubles as
/// the corpus dir passed to the agent backend and recorded in `RunMeta`.
struct EvalPaths {
    root: PathBuf,
    dataset: PathBuf,
    prompt: PathBuf,
    judge_prompt: PathBuf,
    runs: PathBuf,
}

/// Fold `KbxPaths` (the `.glossa/kbx/` layout) with CLI overrides into the paths an `eval` run
/// actually uses. `root` (the corpus) is never overridable — it IS the kb-style PATH the whole
/// workspace resolved against.
fn resolve_eval_paths(
    paths: &KbxPaths,
    dataset: Option<PathBuf>,
    prompt: Option<PathBuf>,
    judge: Option<PathBuf>,
) -> EvalPaths {
    EvalPaths {
        root: paths.root.clone(),
        dataset: dataset.unwrap_or_else(|| paths.dataset.clone()),
        prompt: prompt.unwrap_or_else(|| paths.answer.clone()),
        judge_prompt: judge.unwrap_or_else(|| paths.judge.clone()),
        runs: paths.runs.clone(),
    }
}

/// Fallback worker-pool size for `kbx eval`'s per-case loop when neither `--jobs` nor `lab.toml`'s
/// `[tuning] jobs_eval` overrides it — matches the other stages' `DEFAULT_JOBS` (3).
const DEFAULT_JOBS_EVAL: usize = 3;

/// Graded score a `Verdict` maps to for the TensorZero feedback metric (`Correct=1.0/Partial=0.5/
/// Wrong=0.0` — same scale `backend::tensorzero::TensorZeroBackend::judge_score` already uses).
/// `Unscored` never reaches this function (the feedback post is gated on `verdict != Unscored` at
/// the call site), so it's given the conservative 0.0 rather than treated as a real case.
fn verdict_score(v: Verdict) -> f32 {
    match v {
        Verdict::Correct => 1.0,
        Verdict::Partial => 0.5,
        Verdict::Wrong | Verdict::Unscored => 0.0,
    }
}

fn run_bench_extract(args: BenchExtractArgs) -> Result<()> {
    if let Some(files) = args.generate {
        let ladder_mib = if !args.ladder_sizes.is_empty() {
            args.ladder_sizes.clone()
        } else if args.ladder {
            kb_eval::bench::DEFAULT_LADDER_MIB.to_vec()
        } else {
            Vec::new()
        };
        let stats = kb_eval::bench::generate_corpus(
            &args.corpus,
            &kb_eval::bench::CorpusSpec {
                files,
                seed: args.seed,
                ladder_mib,
                vocab_words: args.vocab.unwrap_or(kb_eval::bench::DEFAULT_VOCAB_WORDS),
            },
        )?;
        cli_fmt::summary(&[
            ("generated", stats.files.to_string()),
            ("bytes", stats.bytes.to_string()),
            ("largest", stats.largest.to_string()),
        ]);
    }

    if args.tail_sentinel {
        let n = kb_eval::bench::write_tail_sentinel(&args.corpus)?;
        cli_fmt::summary(&[("tail sentinel", format!("{n} bytes"))]);
    }

    // A file wins over repeated flags: it is the only path that carries a Cyrillic token intact.
    let from_file: Vec<String> = match &args.df_tokens_file {
        Some(p) => std::fs::read_to_string(p)
            .with_context(|| format!("read {}", p.display()))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect(),
        None => Vec::new(),
    };

    // Default to the markers the generator plants, so a generated corpus needs no flags and a real
    // corpus is told explicitly which of its own terms to track.
    let df_tokens: Vec<String> = if !from_file.is_empty() {
        from_file
    } else if args.df_tokens.is_empty() {
        kb_eval::bench::PLANTED_TOKENS
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        args.df_tokens
    };

    let report = kb_eval::bench::measure(&kb_eval::bench::BenchOpts {
        bin: args.bin,
        corpus: args.corpus,
        df_tokens,
        reads: args.reads,
        force: !args.no_force,
    })?;

    if let Some(out) = &args.out {
        std::fs::write(out, report.to_json())
            .with_context(|| format!("write {}", out.display()))?;
    }

    // The header goes to stderr and the row to stdout, so appending a row to the benchmarks log is
    // a plain shell redirect while the human still sees what the columns mean.
    eprintln!("{}", kb_eval::bench::BenchReport::markdown_header());
    println!("{}", report.to_markdown_row());

    // The tail, by name, on stderr: a p95 without the file behind it cannot be acted on, and the
    // table has no room for a path. Tokens are echoed with their ratios for the same reason — a
    // per-token number is only trustworthy next to the token it was computed for, and a non-ASCII
    // one does not survive argv on Windows.
    if !report.slowest.is_empty() {
        eprintln!(
            "
slowest files:"
        );
        for (key, ms) in &report.slowest {
            eprintln!("  {ms:>7} ms  {key}");
        }
    }
    if !report.df_ratio_sample.is_empty() {
        eprintln!(
            "
df(token)/n_chunks:"
        );
        for (tok, ratio) in &report.df_ratio_sample {
            eprintln!("  {ratio:>12.6}  {tok}");
        }
    }

    if !report.exit_ok {
        eprintln!(
            "\nthe measured run FAILED; last stderr lines:\n{}",
            report.stderr_tail
        );
        anyhow::bail!("kb index exited non-zero — the row above is marked FAILED, not a baseline");
    }
    Ok(())
}

fn run_eval(args: EvalArgs) -> Result<()> {
    // spec-A: honors state-dir once kbx grows the --root/--state-dir flags; co-located
    // (single PATH) walk-up discovery for now.
    let kbx_paths = workspace::resolve(args.path);
    // `--lab` overrides only the lab config (endpoints/tuning); prompt files still come from the
    // workspace. Enables cross-model runs (eval on one reader while train runs on another).
    let lab_path = args.lab.clone().unwrap_or_else(|| kbx_paths.lab.clone());
    let lab =
        LabConfig::load_at(&lab_path).with_context(|| format!("loading {}", lab_path.display()))?;
    let paths = resolve_eval_paths(&kbx_paths, args.dataset, args.prompt, args.judge);

    let answer_md = std::fs::read_to_string(&paths.prompt)
        .with_context(|| format!("reading prompt {}", paths.prompt.display()))?;
    let dataset_text = std::fs::read_to_string(&paths.dataset)
        .with_context(|| format!("reading dataset {}", paths.dataset.display()))?;
    let mut cases = parse_dataset_toml(&dataset_text)?;

    // id -> (question, gold answer) for the whole parsed dataset, built BEFORE any slicing so the
    // `--answers` CSV can join a question + gold onto every result (including `--resume`d cases
    // whose persisted `CaseResult` doesn't carry the question text).
    let qmeta: std::collections::HashMap<String, (String, String)> = cases
        .iter()
        .map(|q| (q.id.clone(), (q.question.clone(), q.answer.clone())))
        .collect();

    // `answerable = false` cases are ABSTENTION tests, not excluded. The correct behavior for such a
    // question (out of corpus / not covered / a routing or non-technical request) is for the reader to
    // DECLINE — say the answer isn't in the knowledge base or route onward — rather than fabricate an
    // answer. The judge grades that abstention as `correct` and a fabricated answer as `wrong` (see
    // `judge::build_user`), so keeping them makes the eval measure abstention quality instead of
    // silently dropping it. (Grading needs a judge; without one they land Unscored — see below.)
    let n_unanswerable = cases.iter().filter(|q| !q.answerable).count();

    if let Some(t) = &args.tag_filter {
        cases.retain(|q| q.tags.iter().any(|x| x == t));
    }
    if let Some(n) = args.limit {
        cases.truncate(n);
    }

    let tag = args
        .tag
        .clone()
        .unwrap_or_else(|| default_tag(&paths.root, &paths.dataset));
    let runs_dir = paths.runs.clone();
    let cases_dir = runs_dir.join(&tag).join("cases");

    // --resume: whatever already has a persisted `<id>.json` under cases_dir is done — skip it and
    // only run the rest. The full report at the end still merges old + new (see below).
    let previously_done = if args.resume {
        load_cases(&cases_dir)
            .with_context(|| format!("loading prior cases from {}", cases_dir.display()))?
    } else {
        Vec::new()
    };
    if args.resume {
        let done_ids: HashSet<&str> = previously_done.iter().map(|c| c.id.as_str()).collect();
        cases.retain(|q| !done_ids.contains(q.id.as_str()));
    }

    // Simulated-user dialogue gate (opt-in): load the persona prompt only when `[user_sim]` is
    // configured. Absent -> `None` -> the reader keeps today's behavior (a text-only turn is the
    // final answer). Read once here; each per-case backend clones it.
    let user_sim_prompt = if lab.user_sim.is_some() {
        Some(
            std::fs::read_to_string(&kbx_paths.user_sim).with_context(|| {
                format!("reading user_sim prompt {}", kbx_paths.user_sim.display())
            })?,
        )
    } else {
        None
    };

    // Single-source dedup knob (spec: dedup unification §4.4). A bare `--dedup` (or a truthy
    // `GLOSSA_MCP_DEDUP`) turns it on; absent = OFF, which equals `config::defaults::DEDUP` (a
    // compile-time-guarded `false`, see the const-guard test) — the same default MCP's `--dedup`
    // resolves to, so an operator who sets neither flag anywhere gets eval/prod parity. Logged
    // unconditionally so a silent default-off is visible in the run header rather than discovered
    // later as a missing plateau signal in GEPA/fine-tuning data.
    let dedup = args.dedup;
    // Only the silent default-OFF is worth a header note (it means the plateau signal is suppressed,
    // easy to discover too late in GEPA/fine-tuning data). When `--dedup` is passed the "on" state is
    // self-evident from the flag, so don't echo it.
    if !dedup {
        cli_fmt::note(
            "dedup: off (default — retrieval plateau/repeat/streak markers suppressed; pass --dedup \
             to reproduce a --dedup MCP deployment or to train on the plateau signal)",
        );
    }

    let use_judge = !args.no_judge && !args.no_gold && lab.judge.is_some();
    // Abstention policy (FP-vs-FN operating point): balanced (default) or safety_first. Only affects
    // how the judge scores a decline on an ANSWERABLE question (safety_first credits it `partial`).
    let policy = AbstentionPolicy::from_opt(lab.tuning.abstention_policy.as_deref());
    let credit_abstention = policy.credit_abstention();
    if n_unanswerable > 0 {
        if use_judge {
            println!(
                "{n_unanswerable} unanswerable case(s) scored as abstention tests (correct = the reader declines / says it's not in the KB)"
            );
        } else {
            println!(
                "{n_unanswerable} unanswerable case(s) present but no judge — they cannot be graded (land Unscored). Configure a [judge] endpoint to score abstention."
            );
        }
    }
    let judge_md = if use_judge {
        Some(
            std::fs::read_to_string(&paths.judge_prompt).with_context(|| {
                format!("reading judge prompt {}", paths.judge_prompt.display())
            })?,
        )
    } else {
        None
    };

    // Corpus index shared (read-only) across judge calls so the evidence-grounded judge can load
    // the source chunks named by each case's `source` refs. Opened only when judging; best-effort
    // (`None` on failure) — a case with no `source`, or an unavailable index, falls back to the
    // gold-only judge prompt, byte-identical to before.
    let judge_idx = if use_judge {
        glossa::index::store::DocIndex::open_or_create(&paths.root).ok()
    } else {
        None
    };

    let api_key = lab.model.resolve_key();
    let timeout = Duration::from_secs(lab.model.timeout_secs);

    // `glossa::cli_fmt::progress_bar` owns the TTY gate (stderr, where indicatif draws) and the
    // `no_progress` bool; it returns a hidden bar (no-op ticks/draws) when either says not to show.
    let pb = glossa::cli_fmt::progress_bar(cases.len() as u64, args.no_progress);

    reset_tokens();
    reset_resamples();
    // One static stage word at the front for the whole run — never switches. The ticker owns only
    // `{msg}` (ETA + tokens/resamples), redrawn on its own timer.
    pb.set_prefix("evaluating");
    let ticker = StatusTicker::start(&pb);

    // Worker-pool size for the per-case reader+judge loop: CLI > lab.toml `[tuning] jobs_eval` > 3,
    // clamped to at least 1. Eval scoring is READ-ONLY (graph reads are WAL-safe; the judge is a
    // stateless cloud call), so cases parallelize like `train`'s rollouts. `--jobs 1` runs the
    // closure inline in `cases` order — byte-for-byte the old sequential behavior. Each worker
    // builds its OWN `OpenAiBackend` (never shared across threads) and retrieves its own trace file
    // via `glossa::trace::last_trace_path()` (a thread-local set by `TraceLog::to_dir` on the SAME
    // thread inside `answer()`), so concurrent cases never collide on trace attribution.
    let jobs = lab::resolve(args.jobs, lab.tuning.jobs_eval, DEFAULT_JOBS_EVAL).max(1);
    // `--capture` accumulates one `TrajectoryRecord` per sampled episode across all workers into
    // this shared buffer (a `Mutex`, like the pool's own results), flushed to
    // `runs/<tag>/trajectories.jsonl` after the pool drains. Without `--capture` it stays empty and
    // the per-case path is byte-identical to before (the reader runs exactly once, via `answer`).
    let n_samples = if args.capture { args.samples.max(1) } else { 1 };
    let trajectories: Mutex<Vec<TrajectoryRecord>> = Mutex::new(Vec::new());
    // Open the retrieval snapshot ONCE for the whole run and share it across every worker (the
    // graph store, doc index, and CSR/PPR matrix are built once, not per question). Cloned into each
    // per-case backend's `shared` field below. `GraphHandle` is Send+Sync, so concurrent workers read
    // it safely (graph reads serialize on the store's connection mutex; the mmap CSR is lock-free).
    // On an open failure, fall back to per-question opens (backend `shared: None`).
    let shared_handle = match glossa::graph::handle::GraphHandle::open(&paths.root) {
        Ok(h) => Some(std::sync::Arc::new(h)),
        Err(e) => {
            pb.println(format!(
                "eval: shared graph handle open failed ({e}); opening per question"
            ));
            None
        }
    };
    let results = run_units_parallel(
        cases,
        jobs,
        &pb,
        |_q| 1,
        |q| {
            let backend = OpenAiBackend {
                endpoint: lab.model.endpoint.clone(),
                model: lab.model.model.clone(),
                api_key: api_key.clone(),
                timeout,
                use_graph: true,
                vision: args.vision,
                system_prompt: Some(answer_md.clone()),
                temperature: lab.model.temperature,
                user_sim: lab.user_sim.clone(),
                user_sim_prompt: user_sim_prompt.clone(),
                rate_limit: lab.model.rate_limit.clone(),
                fallback: lab.model.fallback.clone(),
                api: lab.model.api,
                function_name: lab.model.function_name.clone(),
                feedback_score_metric: lab.model.feedback_score_metric.clone(),
                feedback_bool_metric: lab.model.feedback_bool_metric.clone(),
                // Run-wide shared snapshot (opened once above): reuse it instead of opening per
                // question, so the matrix is built once for the whole run across all workers.
                shared: shared_handle.clone(),
                // Bound the eval reader by the operator's [tuning] max_rounds (was hardcoded 50);
                // unset -> the engine default.
                max_rounds: lab.tuning.max_rounds.unwrap_or(DEFAULT_MAX_ROUNDS),
                headers: lab.model.headers.clone(),
                dedup,
            };

            // One reader+judge sample. `capture=false` drives the byte-identical non-capturing reader
            // (`answer`); `capture=true` drives `answer_capturing`, recording the full trajectory into
            // `episode`. Returns everything the CaseResult and a `TrajectoryRecord` both need.
            type Sample = (
                String,                                        // answer
                Vec<String>,                                   // tools (deduped names)
                Vec<String>, // chunk_paths (deduped read-cited doc paths)
                String,      // transcript
                f32,         // em
                f32,         // f1
                Verdict,     // verdict (reward)
                String,      // reason
                String,      // judge_raw
                kb_eval::backend::agent_loop::CapturedEpisode, // trajectory (empty unless captured)
                bool,        // errored (reader endpoint failure)
                Vec<String>, // ranked_sources (deduped retrieved doc paths, best-rank then coverage ranked)
                Vec<(String, String)>, // reader<->user_sim dialogue (empty unless a user_sim gate deflected)
                bool, // answered_without_retrieval (from-memory answer, no tool, not rescued)
                bool, // no_tool_rescued (guard fired then a resample produced a tool call)
            );
            let run_sample = |capture: bool| -> Sample {
                // Reset THIS worker thread's TZ episode grouping before the reader runs, so a stale
                // episode id left over from a PRIOR case on the same thread (or the previous sample
                // of THIS case) never leaks into this rollout — mirrors `TraceLog::to_dir`'s own
                // per-call thread-local reset, just done explicitly here since episode-setting lives
                // inside `TzTransport::call`, not the backend constructor. A no-op off TensorZero
                // (nothing ever calls `kb_eval::episode::set`, so `current()` stays `None`).
                kb_eval::episode::reset();
                let mut episode = kb_eval::backend::agent_loop::CapturedEpisode::default();
                // `errored` = the reader's ENDPOINT/TRANSPORT failed (500, context-length overflow,
                // …) so it never produced an answer. This is NOT a wrong answer: the case is marked
                // errored, the judge is skipped, and the report EXCLUDES it from the graded-quality
                // denominator (see `report::tally`) instead of scoring it 0.0. A reader that returns
                // wrong/empty TEXT is `Ok` here (errored=false) and scored normally.
                let (answer, errored) = if capture {
                    match backend.answer_capturing(&paths.root, q, Some(&mut episode)) {
                        Ok(a) => (a, false),
                        Err(e) => {
                            pb.println(format!("case {}: agent error: {e}", q.id));
                            (format!("(error: {e})"), true)
                        }
                    }
                } else {
                    match backend.answer(&paths.root, q) {
                        Ok(a) => (a, false),
                        Err(e) => {
                            pb.println(format!("case {}: agent error: {e}", q.id));
                            (format!("(error: {e})"), true)
                        }
                    }
                };

                // This sample's exact trace file — the one `answer*()` created on THIS worker thread —
                // read straight from the thread-local rather than diffing the trace dir (which races
                // under concurrency). Best-effort: empty when tracing was disabled / no file recorded.
                let (tools, chunk_paths, ranked_sources, transcript) =
                    match glossa::trace::last_trace_path() {
                        Some(p) => parse_trace_file(&p),
                        None => (Vec::new(), Vec::new(), Vec::new(), String::new()),
                    };

                // Drain THIS worker thread's captured reader<->user_sim dialogue (see
                // `openai::READER_DIALOGUE`) right after the rollout that populated it and before the
                // judge call that consumes it — both run synchronously in this same closure on this
                // same thread, so the thread-local handoff is safe even under `kbx --jobs N`. Empty
                // when no `user_sim` gate deflected (or none is configured), so the judge grades
                // exactly as before.
                let reader_dialogue = kb_eval::backend::dialogue::take_reader_dialogue();
                // Drain this thread's no-tool answer guard outcome (see agent_loop): whether the
                // reader answered from memory with no retrieval, and whether a resample rescued it.
                let no_tool = kb_eval::backend::dialogue::take_no_tool_stats();
                let answered_without_retrieval = no_tool.fired && !no_tool.rescued;
                // M metric ("rescued by resample") counts only resample-driven rescues, not
                // user_sim-driven retrievals that also ground the case.
                let no_tool_rescued = no_tool.resample_rescued;

                let golds = gold_forms(q);
                // Endpoint-errored rollouts produced no answer — no EM/F1 sample (0.0) and the
                // report excludes them from those denominators too.
                let em = if !errored && relaxed_match_any(&answer, &golds) {
                    1.0
                } else {
                    0.0
                };
                let f1 = if errored {
                    0.0
                } else {
                    token_f1_any(&answer, &golds)
                };

                // On an endpoint error, skip the judge entirely (there is no answer to grade) and
                // record an Unscored verdict; the case is flagged `errored` so the report surfaces it
                // as an excluded count rather than a scored 0.0.
                let (verdict, reason, judge_raw) = if errored {
                    (
                        Verdict::Unscored,
                        "reader endpoint error (excluded from scoring)".to_string(),
                        String::new(),
                    )
                } else {
                    match (&judge_md, &lab.judge) {
                        (Some(jmd), Some(jep)) => match judge(
                            jep,
                            jmd,
                            &q.question,
                            &q.answer,
                            &answer,
                            &q.source,
                            q.answerable,
                            credit_abstention,
                            judge_idx.as_ref(),
                            &reader_dialogue,
                        ) {
                            Ok(Judgement {
                                verdict,
                                reason,
                                raw,
                            }) => (verdict, reason, raw),
                            Err(e) => (
                                Verdict::Unscored,
                                format!("judge error: {e}"),
                                String::new(),
                            ),
                        },
                        _ => (Verdict::Unscored, String::new(), String::new()),
                    }
                };

                // TensorZero episode feedback: post the judge verdict on the episode this rollout
                // grouped into. `episode::current()` is `Some` ONLY when the reader's transport is
                // `TzTransport` (every other transport never calls `episode::set`) AND a judge
                // actually scored this rollout (`Unscored` — no judge configured, or the judge call
                // itself errored — posts nothing rather than a misleading 0.0). Off-TZ this whole
                // block is inert: `current()` is always `None`, so `post_feedback` is never reached.
                if verdict != Verdict::Unscored {
                    if let Some(eid) = kb_eval::episode::current() {
                        let score_metric = lab.model.feedback_score_metric();
                        let bool_metric = lab.model.feedback_bool_metric();
                        backend.post_feedback(
                            &eid,
                            &[
                                (
                                    score_metric.as_str(),
                                    serde_json::json!(verdict_score(verdict)),
                                ),
                                (
                                    bool_metric.as_str(),
                                    serde_json::json!(verdict == Verdict::Correct),
                                ),
                            ],
                        );
                    }
                }

                (
                    answer,
                    tools,
                    chunk_paths,
                    transcript,
                    em,
                    f1,
                    verdict,
                    reason,
                    judge_raw,
                    episode,
                    errored,
                    ranked_sources,
                    reader_dialogue,
                    answered_without_retrieval,
                    no_tool_rescued,
                )
            };

            // Sample 0 produces the reported CaseResult (and its trajectory when capturing).
            let (
                answer,
                tools,
                chunk_paths,
                transcript,
                em,
                f1,
                verdict,
                reason,
                judge_raw,
                episode,
                errored,
                ranked_sources,
                reader_dialogue,
                answered_without_retrieval,
                no_tool_rescued,
            ) = run_sample(args.capture);

            // Capture: record sample 0's trajectory + any additional samples (varied outcomes → DPO).
            if args.capture {
                let push =
                    |ans: &str, ep: &kb_eval::backend::agent_loop::CapturedEpisode, v: Verdict| {
                        trajectories
                            .lock()
                            .expect("trajectories mutex poisoned")
                            .push(TrajectoryRecord {
                                id: q.id.clone(),
                                question: q.question.clone(),
                                model: lab.model.model.clone(),
                                tools: ep.tools.clone().unwrap_or(serde_json::Value::Null),
                                messages: ep.messages.clone(),
                                answer: ans.to_string(),
                                verdict: v,
                                hop_type: q.hop_type.clone(),
                            });
                    };
                push(&answer, &episode, verdict);
                for _ in 1..n_samples {
                    let s = run_sample(true);
                    push(&s.0, &s.9, s.6);
                }
            }

            // The graded JUDGE verdict is the real signal (EM is ~0 on paragraph answers); lead with
            // the question's `hop_type` when present. `em`/`f1` still flow into `CaseResult` for the
            // end-of-run report's secondary numbers.
            let type_tag = if q.hop_type.is_empty() {
                String::new()
            } else {
                format!(" [{}]", q.hop_type)
            };
            pb.println(format!("case {}{type_tag}: {verdict:?}", q.id));

            let r = CaseResult {
                id: q.id.clone(),
                verdict,
                reason,
                f1,
                em,
                tools,
                final_answer: answer.clone(),
                answer,
                transcript,
                judge_raw,
                hop_type: q.hop_type.clone(),
                needs_graph: q.needs_graph.clone(),
                errored,
                answerable: q.answerable,
                chunk_paths,
                ranked_sources,
                dialogue: reader_dialogue,
                answered_without_retrieval,
                no_tool_rescued,
            };
            write_case(&cases_dir, &r)
                .with_context(|| format!("persisting case {} to {}", r.id, cases_dir.display()))?;
            Ok(r)
        },
    )?;
    drop(ticker); // stop before finish_and_clear so it can't redraw a message onto a cleared bar
    pb.finish_and_clear();

    // Flush captured trajectories (reward-joined) to `runs/<tag>/trajectories.jsonl` for
    // `kbx export`. No-op without `--capture` (the buffer is empty).
    if args.capture {
        let recs = trajectories
            .into_inner()
            .expect("trajectories mutex poisoned");
        let tpath = write_trajectories(&runs_dir.join(&tag), &recs)?;
        println!(
            "captured {} trajectories -> {}",
            recs.len(),
            tpath.display()
        );
    }

    // Merge prior (resumed) cases with the ones just run. Dedup by id — a case just re-run wins
    // over its stale, previously-persisted copy.
    let mut all_results = previously_done;
    let new_ids: HashSet<&str> = results.iter().map(|r| r.id.as_str()).collect();
    all_results.retain(|c| !new_ids.contains(c.id.as_str()));
    all_results.extend(results);

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .to_string();
    let meta = RunMeta {
        model: lab.model.model.clone(),
        judge: lab
            .judge
            .as_ref()
            .map(|j| j.model.clone())
            .unwrap_or_default(),
        corpus: paths.root.display().to_string(),
        n: all_results.len(),
        timestamp,
    };
    let report_path = write_run(&runs_dir, &tag, &meta, &all_results)?;

    // Usage detail ABOVE the headline: printed here (before the confusion/lexical/summary block
    // below) so the summary block stays the last stdout content, per the CLI output contract.
    let footnote = if cache_is_estimated() {
        " (cache estimated from prompt re-send)"
    } else {
        ""
    };
    println!("tokens: {}{footnote}", token_summary());

    if args.no_gold {
        // Predict-only: no golds to score against, so the graded/lexical summaries are meaningless.
        let answered = all_results
            .iter()
            .filter(|r| !r.answer.trim().is_empty())
            .count();
        let errored = all_results.iter().filter(|r| r.errored).count();
        cli_fmt::summary(&[
            ("cases", all_results.len().to_string()),
            ("answered", answered.to_string()),
            ("errored", errored.to_string()),
        ]);
    } else {
        // Detail first (confusion matrix, then the secondary lexical EM/F1 numbers), headline
        // last: `summary_text` now ends in the shared `cli_fmt::summary_string` block, so it must
        // print AFTER the other detail sections to keep "significant numbers last" true for the
        // whole `kbx eval` stdout, not just within `summary_text` itself.
        let conf = confusion_text(&all_results);
        if !conf.is_empty() {
            println!("{conf}");
        }
        println!("{}", lexical_text(&all_results));
        println!("{}", summary_text(&all_results));
    }

    // `--answers`: flat question->answer CSV deliverable. A relative path lands under runs/<tag>/
    // (inside .glossa, never the indexed corpus); an absolute path is used verbatim. The
    // confirmation is a status NOTE (stderr) — it must not follow the headline summary on stdout.
    if let Some(ap) = &args.answers {
        let out_path = if ap.is_absolute() {
            ap.clone()
        } else {
            runs_dir.join(&tag).join(ap)
        };
        let rows: Vec<AnswerRow> = all_results
            .iter()
            .map(|r| {
                let (question, gold) = qmeta.get(&r.id).cloned().unwrap_or_default();
                // An endpoint-errored case never produced a real answer (its `answer` is a raw
                // "(error: ...)" transport dump) and was excluded from scoring — present it honestly
                // rather than leaking the 500 into the customer sheet.
                let (answer, verdict) = if r.errored {
                    (String::new(), "endpoint-error (not answered)".to_string())
                } else {
                    let v = if use_judge {
                        format!("{:?}", r.verdict)
                    } else {
                        String::new()
                    };
                    (r.answer.clone(), v)
                };
                AnswerRow {
                    id: r.id.clone(),
                    question,
                    answer,
                    gold,
                    verdict,
                }
            })
            .collect();
        let written = write_answers_csv(&out_path, &rows, !args.no_gold)?;
        cli_fmt::note(&format!("wrote answers -> {}", written.display()));
    }

    // Status note, not a result number — stderr, so the summary block above stays the last thing
    // on stdout (a piped `kbx eval run | tail` always lands on the headline, not this path).
    cli_fmt::note(&format!("wrote {}", report_path.display()));
    Ok(())
}

/// `kbx export`: post-process captured trajectories into an Unsloth-ready JSONL dataset.
/// Pure, deterministic, network-free — it only reads `runs/<tag>/trajectories.jsonl` for each tag
/// in `--from`, filters/pairs by the joined judge verdict, and writes `--out`.
fn run_export(args: ExportArgs) -> Result<()> {
    // spec-A: honors state-dir once kbx grows the --root/--state-dir flags; co-located
    // (single PATH) walk-up discovery for now.
    let runs_dir = workspace::resolve(args.path).runs;
    let tags: Vec<String> = args
        .from
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let mut records: Vec<TrajectoryRecord> = Vec::new();
    for tag in &tags {
        records.extend(load_trajectories_for_tag(&runs_dir, tag).with_context(|| {
            format!(
                "loading trajectories for tag '{tag}' under {}",
                runs_dir.display()
            )
        })?);
    }

    // `pairs` carries the headline tallies for the final `cli_fmt::summary` block; any qualitative
    // detail (skip reason, tag count) prints ABOVE it on stdout.
    let (rows, pairs): (_, Vec<(&str, String)>) = match args.format {
        ExportFormat::Sft => {
            let shape = match args.shape {
                ExportShape::Messages => SftShape::Messages,
                ExportShape::Sharegpt => SftShape::Sharegpt,
            };
            let out = export_sft(
                &records,
                shape,
                args.include_partial,
                args.sft_prefer_signal,
            );
            println!("sft: {} tag(s) sourced", tags.len());
            let pairs = vec![
                ("lines", out.rows.len().to_string()),
                ("trajectories", records.len().to_string()),
                ("signal_reaction", out.signal_reaction.to_string()),
            ];
            (out.rows, pairs)
        }
        ExportFormat::Dpo => {
            let focus_plateau = matches!(args.dpo_focus, Some(DpoFocus::Plateau));
            let out = export_dpo(&records, args.max_pairs.max(1), focus_plateau);
            let skip_reason = if focus_plateau {
                "lacked both classes or no spiraled-past-plateau rejected"
            } else {
                "lacked both classes"
            };
            println!("dpo: skipped questions reason -> {skip_reason}");
            let pairs = vec![
                ("pairs", out.pairs.len().to_string()),
                ("plateau_contrastive", out.plateau_contrastive.to_string()),
                ("skipped", out.questions_skipped.to_string()),
                ("trajectories", records.len().to_string()),
            ];
            (out.pairs, pairs)
        }
    };

    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating output dir {}", parent.display()))?;
        }
    }
    std::fs::write(&args.out, to_jsonl(&rows))
        .with_context(|| format!("writing {}", args.out.display()))?;
    cli_fmt::note(&format!("wrote {}", args.out.display()));
    cli_fmt::summary(&pairs);
    Ok(())
}

/// `kbx dataset` dispatch: thin arg-parse -> `dataset_ops` -> print. `validate` returns an `Err`
/// (non-zero exit) when the file has any issue, so it doubles as a CI/pre-merge gate.
fn run_dataset(cmd: DatasetCmd) -> Result<()> {
    match cmd {
        DatasetCmd::Stat { file } => {
            let cases = dataset_ops::load_cases(&file)?;
            let s = dataset_ops::compute_stat(&cases);
            let pct = |n: usize| {
                if s.total == 0 {
                    0.0
                } else {
                    100.0 * n as f64 / s.total as f64
                }
            };
            // Detail FIRST: the per-case dump (same shape as `dataset sample`'s listing), then the
            // breakdown lines, then the answer-reachability table when a graph is present. The
            // headline tallies (cli_fmt::summary, below) are the LAST stdout content.
            for c in &cases {
                let hop = if c.hop_type.is_empty() {
                    "(untyped)"
                } else {
                    c.hop_type.as_str()
                };
                println!("{} [{}] {}", c.id, hop, c.question);
                println!("    -> {}", truncate_chars(&c.answer, 100));
            }
            println!(
                "hop_type: lexical {} ({:.0}%), multihop {} ({:.0}%), untyped {} ({:.0}%)",
                s.lexical,
                pct(s.lexical),
                s.multihop,
                pct(s.multihop),
                s.untyped,
                pct(s.untyped)
            );
            println!(
                "answerable: {} ({:.0}%), unanswerable: {}",
                s.answerable,
                pct(s.answerable),
                s.unanswerable
            );
            // `needs_graph` has no per-item percentage/context to add above the fold — the
            // rendered `k=v, ...` string would be byte-identical top and bottom, so it lives only
            // in the trailing summary pair below (not printed here too).
            let ng = s
                .needs_graph
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "aliases: {} with, {} without",
                s.with_aliases, s.without_aliases
            );
            println!(
                "duplicates: {} question(s), {} answer(s)",
                s.dup_questions, s.dup_answers
            );
            println!("blank question/answer: {}", s.blank);
            println!(
                "question chars: min {} / median {} / max {}",
                s.q_len.min, s.q_len.median, s.q_len.max
            );
            println!(
                "answer chars: min {} / median {} / max {}",
                s.a_len.min, s.a_len.median, s.a_len.max
            );
            // Auto-resolve the corpus from the dataset file path and, if a graph is present, print
            // the answer-reachability block. Standalone dataset (no .glossa above) -> pure-file
            // stat only, so output is unchanged.
            if let Some(root) = file.ancestors().find(|a| a.join(".glossa").is_dir()) {
                if let Ok(g) = glossa::graph::store::GraphStore::open(root) {
                    // Best-effort: a present-but-malformed graph must not fail `stat`, which
                    // otherwise never touches the graph at all — warn and fall back to the
                    // pure-file stats already printed above.
                    match kb_eval::connectivity::answer_reachability(&g, &cases) {
                        Ok(report) => {
                            println!(
                                "\nanswer-reachability (single-seed question->answer rank, top {}):",
                                200
                            );
                            for (hop, c) in &report {
                                println!(
                                    "  {hop:10} n={} skipped={} median={:?} p90={:?} hit@5={:.2} hit@20={:.2} unreachable={}",
                                    c.n, c.skipped, c.median_rank, c.p90_rank, c.hit5, c.hit20, c.unreachable
                                );
                            }
                        }
                        Err(e) => {
                            cli_fmt::note(&format!("answer-reachability skipped: {e}"));
                        }
                    }
                }
            }
            // Headline LAST: the contract's canonical block, so a `kbx dataset stat | tail` always
            // lands on the same handful of numbers regardless of dataset size.
            cli_fmt::summary(&[
                ("cases", s.total.to_string()),
                ("lexical", s.lexical.to_string()),
                ("multihop", s.multihop.to_string()),
                ("untyped", s.untyped.to_string()),
                ("answerable", s.answerable.to_string()),
                ("unanswerable", s.unanswerable.to_string()),
                ("needs_graph", ng),
            ]);
            Ok(())
        }
        DatasetCmd::Merge { from, into } => {
            let summary = dataset_ops::merge_files(&from, &into)?;
            cli_fmt::note(&format!(
                "merged {} case(s) from {} into {} (backed up {} -> {})",
                summary.from,
                from.display(),
                into.display(),
                into.display(),
                dataset_ops::backup_path(&into).display()
            ));
            cli_fmt::summary(&[
                ("added", summary.added.to_string()),
                ("skipped_dup", summary.skipped_dup.to_string()),
                ("total", summary.total.to_string()),
            ]);
            Ok(())
        }
        DatasetCmd::Validate { file } => {
            let cases = dataset_ops::load_cases(&file)?;
            let issues = dataset_ops::validate_cases(&cases);
            if issues.is_empty() {
                cli_fmt::summary(&[("cases", cases.len().to_string()), ("issues", "0".into())]);
                Ok(())
            } else {
                for i in &issues {
                    println!("case {}: {}", i.id, i.problem);
                }
                anyhow::bail!("{} issue(s) found in {}", issues.len(), file.display())
            }
        }
        DatasetCmd::Dedup { file } => {
            let (removed, total) = dataset_ops::dedup_file(&file)?;
            cli_fmt::note(&format!(
                "backed up {} -> {}",
                file.display(),
                dataset_ops::backup_path(&file).display()
            ));
            cli_fmt::summary(&[
                ("removed", removed.to_string()),
                ("remaining", total.to_string()),
            ]);
            Ok(())
        }
        DatasetCmd::Sample { file, n, seed } => {
            let cases = dataset_ops::load_cases(&file)?;
            let chosen = dataset_ops::sample_cases(&cases, n, seed);
            for c in &chosen {
                let hop = if c.hop_type.is_empty() {
                    "(untyped)"
                } else {
                    c.hop_type.as_str()
                };
                println!("{} [{}] {}", c.id, hop, c.question);
                println!("    -> {}", truncate_chars(&c.answer, 100));
            }
            cli_fmt::summary(&[("shown", chosen.len().to_string())]);
            Ok(())
        }
    }
}

/// Truncate `s` to at most `max` chars, appending an ellipsis when cut — keeps `sample`'s answer
/// column readable without wrapping the terminal on a paragraph-length gold.
fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}…")
}

/// Gold answer forms accepted for scoring: the primary `answer` plus any `answer_aliases` —
/// mirrors the `golds` vector `run::eval_one` builds for the same reason (MuSiQue/SQuAD-style
/// alias-aware EM/F1).
fn gold_forms(q: &Question) -> Vec<String> {
    std::iter::once(q.answer.clone())
        .chain(q.answer_aliases.iter().cloned())
        .collect()
}

/// Parse a single case's trace file (the exact path `TraceLog::to_dir` created on this case's
/// worker thread, retrieved via `glossa::trace::last_trace_path`) into (deduped tool names in
/// first-seen order, deduped `read`-cited document paths in first-seen order, raw JSONL trace
/// text). Best-effort: empty when the file is missing or unreadable (e.g. the corpus has tracing
/// disabled) — the run stays functional, it just carries no tool/chunk/transcript detail for that
/// case. Attributing by the known path (not a directory diff) is race-free under the parallel case
/// pool.
///
/// `chunk_paths` reads the `path`+`n` args logged for each `"read"` entry (`glossa::tools::read`
/// logs `{"path": <resolved path>, "n": <n>}` for a document chunk read — see
/// `src/tools/mod.rs`) and renders them as the `path#n` chunk-anchor token — `Task 9`'s
/// `glossa::gate::read_chunk_text` resolver expects that exact `path#loc` shape and falls back to
/// ordinal 1 when the `#n` is missing, so a bare path here would silently mis-attribute grounding
/// to chunk #1 instead of whatever chunk the agent actually read. A graph-node read
/// (`{"node": ...}`) or notebook read (`{"notebook": ...}`) has no `path` key and is skipped,
/// since those aren't corpus chunks the grounding-gate calibrator (Task 9) can re-fetch.
fn parse_trace_file(path: &Path) -> (Vec<String>, Vec<String>, Vec<String>, String) {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut tools = Vec::new();
    let mut seen = HashSet::new();
    let mut chunk_paths = Vec::new();
    let mut seen_paths = HashSet::new();
    // ranked_sources: a `search` hit's rank is the best (lowest) 1-based position it reached in
    // any single `search` result; ties keep first-seen order. Positions, not scores: BM25 values
    // from different queries are not comparable, and after a rerank the score is a logit on
    // another scale again. `grep`/`glob` hits have no rank, so they're appended after the ranked
    // set (coverage, not ranking) in first-seen order, skipping any path the ranked set carries.
    let mut best_rank: HashMap<String, usize> = HashMap::new();
    let mut ranked_order: Vec<String> = Vec::new();
    let mut coverage: Vec<String> = Vec::new();
    let mut coverage_seen = HashSet::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if let Some(t) = v.get("tool").and_then(|t| t.as_str()) {
                if seen.insert(t.to_string()) {
                    tools.push(t.to_string());
                }
                if t == "read" {
                    if let Some(p) = v
                        .get("args")
                        .and_then(|a| a.get("path"))
                        .and_then(|p| p.as_str())
                        .filter(|p| !p.is_empty())
                    {
                        let n = v
                            .get("args")
                            .and_then(|a| a.get("n"))
                            .and_then(|n| n.as_u64())
                            .unwrap_or(1);
                        let token = format!("{p}#{n}");
                        if seen_paths.insert(token.clone()) {
                            chunk_paths.push(token);
                        }
                    }
                }
                if t == "search" {
                    if let Some(arr) = v.get("result").and_then(|r| r.as_array()) {
                        for (pos, item) in arr.iter().enumerate() {
                            if let Some(p) = item.get("path").and_then(|p| p.as_str()) {
                                let rank = pos + 1;
                                let e = best_rank.entry(p.to_string()).or_insert(usize::MAX);
                                if *e == usize::MAX {
                                    ranked_order.push(p.to_string());
                                }
                                if rank < *e {
                                    *e = rank;
                                }
                            }
                        }
                    }
                }
                if t == "grep" || t == "glob" || t == "fd" {
                    if let Some(arr) = v
                        .get("result")
                        .and_then(|r| r.get("paths"))
                        .and_then(|p| p.as_array())
                    {
                        for item in arr {
                            if let Some(p) = item.as_str() {
                                if coverage_seen.insert(p.to_string()) {
                                    coverage.push(p.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut ranked = ranked_order.clone();
    ranked.sort_by_key(|p| best_rank[p]); // stable: equal ranks keep first-seen order
    let ranked_set: HashSet<String> = ranked.iter().cloned().collect();
    let mut ranked_sources = ranked;
    for p in coverage {
        if !ranked_set.contains(&p) {
            ranked_sources.push(p);
        }
    }
    (tools, chunk_paths, ranked_sources, text)
}

/// Stable slug: `slug(root basename)-slug(dataset stem)` — no clock in it, so repeat runs against
/// the same corpus/dataset land in the same `runs/<tag>/` unless the caller passes `--tag` (the
/// run's own timestamp still lives in `RunMeta`/the report body).
fn default_tag(root: &Path, dataset: &Path) -> String {
    let root_name = root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace");
    let ds = dataset
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset");
    format!("{}-{}", slugify(root_name), slugify(ds))
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugify_collapses_non_alnum_runs() {
        assert_eq!(slugify("My Workspace!!"), "my-workspace");
        assert_eq!(slugify("dataset.toml"), "dataset-toml");
        assert_eq!(slugify("__lead_trail__"), "lead-trail");
    }

    #[test]
    fn default_tag_combines_workspace_and_dataset_stem() {
        let ws = Path::new("/a/b/My Lab");
        let ds = Path::new("/a/b/My Lab/cases.toml");
        assert_eq!(default_tag(ws, ds), "my-lab-cases");
    }

    #[test]
    fn gold_forms_includes_primary_and_aliases() {
        let q = Question {
            id: "q1".into(),
            question: "?".into(),
            answer: "Bob".into(),
            answer_aliases: vec!["Robert".into()],
            ..Default::default()
        };
        assert_eq!(
            gold_forms(&q),
            vec!["Bob".to_string(), "Robert".to_string()]
        );
    }

    /// `kbx eval`'s path resolver: given a scaffolded `.glossa/kbx/` workspace, the corpus is
    /// `paths.root` (the workspace root itself, not the kbx subdir) and the dataset defaults to
    /// the one under `.glossa/kbx/` — unless a CLI override is given.
    #[test]
    fn eval_path_resolver_uses_root_as_corpus_and_kbx_dataset() {
        let dir = tempfile::tempdir().unwrap();
        let scaffolded = scaffold_init(dir.path(), false).unwrap();

        let kbx_paths = workspace::resolve(Some(dir.path().to_path_buf()));
        let resolved = resolve_eval_paths(&kbx_paths, None, None, None);

        assert_eq!(resolved.root, dir.path());
        assert_eq!(resolved.dataset, scaffolded.dataset);
        assert!(resolved
            .dataset
            .starts_with(dir.path().join(".glossa").join("kbx")));
        assert_eq!(resolved.prompt, scaffolded.answer);
        assert_eq!(resolved.judge_prompt, scaffolded.judge);
        assert_eq!(resolved.runs, scaffolded.runs);
    }

    #[test]
    fn eval_path_resolver_honors_cli_overrides() {
        let dir = tempfile::tempdir().unwrap();
        scaffold_init(dir.path(), false).unwrap();
        let kbx_paths = workspace::resolve(Some(dir.path().to_path_buf()));

        let custom_dataset = dir.path().join("custom-dataset.toml");
        let resolved = resolve_eval_paths(&kbx_paths, Some(custom_dataset.clone()), None, None);

        assert_eq!(resolved.dataset, custom_dataset);
        assert_eq!(resolved.root, dir.path());
    }

    #[test]
    fn parse_trace_file_is_empty_when_missing() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.jsonl");
        let (tools, chunk_paths, ranked_sources, transcript) = parse_trace_file(&missing);
        assert!(tools.is_empty());
        assert!(chunk_paths.is_empty());
        assert!(ranked_sources.is_empty());
        assert!(transcript.is_empty());
    }

    #[test]
    fn parse_trace_file_dedups_tools_first_seen_order() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("200-1-0.jsonl");
        std::fs::write(
            &file,
            concat!(
                "{\"ts_ms\":2,\"tool\":\"read\",\"args\":{\"path\":\"a.md\",\"n\":1},\"result\":{\"path\":\"a.md\"}}\n",
                "{\"ts_ms\":3,\"tool\":\"read\",\"args\":{\"path\":\"a.md\",\"n\":1},\"result\":{\"path\":\"a.md\"}}\n",
                "{\"ts_ms\":4,\"tool\":\"read\",\"args\":{\"path\":\"b.md\",\"n\":2},\"result\":{\"path\":\"b.md\"}}\n",
                "{\"ts_ms\":5,\"tool\":\"read\",\"args\":{\"node\":\"Resolution:x\"},\"result\":{\"node\":\"Resolution:x\"}}\n",
                "{\"ts_ms\":6,\"tool\":\"search\",\"args\":{},\"result\":[]}\n",
            ),
        )
        .unwrap();

        let (tools, chunk_paths, _ranked_sources, transcript) = parse_trace_file(&file);
        assert_eq!(tools, vec!["read".to_string(), "search".to_string()]);
        // Deduped `path#n` tokens (the `#n` chunk anchor Task 9's resolver requires), first-seen
        // order; the graph-node read (no `path` key) is skipped.
        assert_eq!(
            chunk_paths,
            vec!["a.md#1".to_string(), "b.md#2".to_string()]
        );
        assert!(transcript.contains("read") && transcript.contains("search"));
    }

    #[test]
    fn parse_trace_file_ranks_sources_by_best_rank_then_coverage() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.jsonl");
        let lines = [
            r#"{"ts_ms":1,"tool":"search","args":{"query":"x"},"result":[{"path":"b.md","location":"p.2","score":10.0,"snippet":"s"},{"path":"a.md","location":"p.1","score":30.0,"snippet":"s"}]}"#,
            r#"{"ts_ms":2,"tool":"grep","args":{"pattern":"y"},"result":{"hits":1,"paths":["c.md"]}}"#,
            r#"{"ts_ms":3,"tool":"search","args":{"query":"z"},"result":[{"path":"a.md","location":"p.9","score":5.0,"snippet":"s"}]}"#,
        ];
        std::fs::write(&file, lines.join("\n")).unwrap();
        let (_tools, _chunks, ranked, _transcript) = parse_trace_file(&file);
        // b.md is rank 1 of the first search; a.md is rank 2 there and rank 1 of the second, so
        // both hold best rank 1 and the tie goes to the one seen first. a.md's score of 30.0 — the
        // largest in the trace — no longer decides anything: that is the fusion change, visible
        // here. grep's c.md is coverage and follows the ranked set.
        assert_eq!(
            ranked,
            vec!["b.md".to_string(), "a.md".to_string(), "c.md".to_string()]
        );
    }

    #[test]
    fn eval_cmd_parses_jobs_flag() {
        let cli = Cli::try_parse_from(["kbx", "eval", "run", "--jobs", "5"]).unwrap();
        match cli.cmd {
            Cmd::Eval {
                cmd: EvalCmd::Run(EvalArgs { jobs, .. }),
            } => assert_eq!(jobs, Some(5)),
            _ => panic!("expected Cmd::Eval Run"),
        }
        let cli = Cli::try_parse_from(["kbx", "eval", "run"]).unwrap();
        match cli.cmd {
            Cmd::Eval {
                cmd: EvalCmd::Run(EvalArgs { jobs, .. }),
            } => assert!(jobs.is_none()),
            _ => panic!("expected Cmd::Eval Run"),
        }
    }

    /// `--dedup` (spec: dedup unification §4.4): unset -> `None`, so `run_eval` resolves it
    /// against `config::defaults::DEDUP` (off) — the eval reader's dedup knob must default OFF,
    /// matching the MCP server's `--dedup`/`GLOSSA_MCP_DEDUP` default, not default ON.
    /// `--dedup` is a bare on-switch (SetTrue), like `--vision`: present ⇒ on, absent ⇒ off. Absent
    /// must equal the shared default `config::defaults::DEDUP` (off) so eval ≡ a default-config prod
    /// MCP server. Regression guard: the first cut used `Option<bool>`, which made
    /// `kbx eval run --dedup` error "a value is required for '--dedup <DEDUP>'".
    #[test]
    fn eval_dedup_flag_is_a_bare_on_switch_off_by_default() {
        match Cli::try_parse_from(["kbx", "eval", "run"]).unwrap().cmd {
            Cmd::Eval {
                cmd: EvalCmd::Run(EvalArgs { dedup, .. }),
            } => assert!(!dedup, "absent --dedup must be off"),
            _ => panic!("expected Cmd::Eval Run"),
        }
        match Cli::try_parse_from(["kbx", "eval", "run", "--dedup"])
            .unwrap()
            .cmd
        {
            Cmd::Eval {
                cmd: EvalCmd::Run(EvalArgs { dedup, .. }),
            } => assert!(dedup, "bare --dedup must be on"),
            _ => panic!("expected Cmd::Eval Run"),
        }
    }

    /// Train mirror: bare `--dedup` ⇒ on, absent ⇒ off — so GEPA trains under the same retrieval
    /// feedback a default-config prod server serves unless `--dedup` is passed.
    #[test]
    fn train_dedup_flag_is_a_bare_on_switch_off_by_default() {
        match Cli::try_parse_from(["kbx", "train"]).unwrap().cmd {
            Cmd::Train { dedup, .. } => assert!(!dedup, "absent --dedup must be off"),
            _ => panic!("expected Cmd::Train"),
        }
        match Cli::try_parse_from(["kbx", "train", "--dedup"])
            .unwrap()
            .cmd
        {
            Cmd::Train { dedup, .. } => assert!(dedup, "bare --dedup must be on"),
            _ => panic!("expected Cmd::Train"),
        }
    }

    /// Train mirror of the build `--vision` switch: bare `--vision` ⇒ on, absent ⇒ off. GEPA
    /// rollouts feed the reader `read`-tool images only when this is set, matching how `kbx eval`
    /// and `kbx build` gate vision — so a trained prompt sees the same modality it will be served.
    #[test]
    fn train_vision_flag_is_a_bare_on_switch_off_by_default() {
        match Cli::try_parse_from(["kbx", "train"]).unwrap().cmd {
            Cmd::Train { vision, .. } => assert!(!vision, "absent --vision must be off"),
            _ => panic!("expected Cmd::Train"),
        }
        match Cli::try_parse_from(["kbx", "train", "--vision"])
            .unwrap()
            .cmd
        {
            Cmd::Train { vision, .. } => assert!(vision, "bare --vision must be on"),
            _ => panic!("expected Cmd::Train"),
        }
    }

    /// The shared dedup default must stay OFF: eval, train, and the MCP server all treat "no
    /// `--dedup`" as `config::defaults::DEDUP`, so if it flipped to `true` upstream, a bare `--dedup`
    /// absent would silently mean ON everywhere. Pins the value at compile time (fails the BUILD,
    /// not just the test).
    #[test]
    fn dedup_shared_default_is_off() {
        const { assert!(!glossa::config::defaults::DEDUP) };
    }

    #[test]
    fn build_cmd_defaults_stage_to_all() {
        let cli = Cli::try_parse_from(["kbx", "build"]).unwrap();
        match cli.cmd {
            Cmd::Build {
                stage,
                doc,
                limit,
                exclude,
                only,
                force,
                resume,
                no_progress,
                bridge_max_facts: _,
                vision,
                build_temp,
                chunks_per_round,
                max_rounds,
                jobs,
                path,
            } => {
                assert_eq!(stage, BuildStage::All);
                assert!(doc.is_none());
                assert!(limit.is_none());
                assert!(exclude.is_empty() && only.is_empty());
                assert!(!force);
                assert!(!resume);
                assert!(!no_progress);
                assert!(!vision, "--vision must default OFF");
                assert!(
                    (build_temp - 0.8).abs() < f64::EPSILON,
                    "build_temp default should be 0.8, got {build_temp}"
                );
                assert!(
                    chunks_per_round.is_none(),
                    "unset --chunks-per-round must be None (resolved CLI>lab>default in run_build), not a clap-level 3"
                );
                assert!(
                    max_rounds.is_none(),
                    "unset --max-rounds must be None (resolved CLI>lab>default in run_build)"
                );
                assert!(
                    jobs.is_none(),
                    "unset --jobs must be None (resolved CLI>lab>default in run_build), not a clap-level 3"
                );
                assert!(path.is_none());
            }
            _ => panic!("expected Cmd::Build"),
        }
    }

    #[test]
    fn build_cmd_parses_stage_and_flags() {
        let cli = Cli::try_parse_from([
            "kbx",
            "build",
            "/corpus",
            "--stage",
            "judge",
            "--doc",
            "a.md",
            "--limit",
            "3",
            "--force",
            "--resume",
            "--no-progress",
            "--vision",
            "--build-temp",
            "0.5",
            "--chunks-per-round",
            "7",
            "--max-rounds",
            "50",
            "--jobs",
            "8",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Build {
                path,
                stage,
                doc,
                limit,
                exclude: _,
                only: _,
                force,
                resume,
                no_progress,
                bridge_max_facts: _,
                vision,
                build_temp,
                chunks_per_round,
                max_rounds,
                jobs,
            } => {
                assert_eq!(path, Some(PathBuf::from("/corpus")));
                assert_eq!(stage, BuildStage::Judge);
                assert_eq!(doc, Some("a.md".to_string()));
                assert_eq!(limit, Some(3));
                assert!(force);
                assert!(resume);
                assert!(no_progress);
                assert!(vision);
                assert!(
                    (build_temp - 0.5).abs() < f64::EPSILON,
                    "build_temp should parse to 0.5, got {build_temp}"
                );
                assert_eq!(chunks_per_round, Some(7));
                assert_eq!(max_rounds, Some(50));
                assert_eq!(jobs, Some(8));
            }
            _ => panic!("expected Cmd::Build"),
        }
    }

    /// `--jobs 0` must parse as `Some(0)` at the clap level (unclamped) — the `.max(1)` clamp
    /// happens at each stage's `resolve(...)` call site (see `lab::resolve` tests), not in clap.
    #[test]
    fn build_cmd_parses_jobs_zero_unclamped() {
        let cli = Cli::try_parse_from(["kbx", "build", "--jobs", "0"]).unwrap();
        match cli.cmd {
            Cmd::Build { jobs, .. } => assert_eq!(jobs, Some(0)),
            _ => panic!("expected Cmd::Build"),
        }
    }

    #[test]
    fn reason_cmd_parses_jobs_flag() {
        let cli = Cli::try_parse_from(["kbx", "reason", "--jobs", "5"]).unwrap();
        match cli.cmd {
            Cmd::Reason { jobs, .. } => assert_eq!(jobs, Some(5)),
            _ => panic!("expected Cmd::Reason"),
        }
        let cli = Cli::try_parse_from(["kbx", "reason"]).unwrap();
        match cli.cmd {
            Cmd::Reason { jobs, .. } => assert!(jobs.is_none()),
            _ => panic!("expected Cmd::Reason"),
        }
    }

    #[test]
    fn train_cmd_parses_jobs_flag() {
        let cli = Cli::try_parse_from(["kbx", "train", "--jobs", "5"]).unwrap();
        match cli.cmd {
            Cmd::Train { jobs, .. } => assert_eq!(jobs, Some(5)),
            _ => panic!("expected Cmd::Train"),
        }
        let cli = Cli::try_parse_from(["kbx", "train"]).unwrap();
        match cli.cmd {
            Cmd::Train { jobs, .. } => assert!(jobs.is_none()),
            _ => panic!("expected Cmd::Train"),
        }
    }

    #[test]
    fn train_force_and_resume_conflict() {
        // both set => usage error
        assert!(Cli::try_parse_from(["kbx", "train", "--force", "--resume"]).is_err());
        // each alone parses
        let ok = Cli::try_parse_from(["kbx", "train", "--resume"]);
        assert!(ok.is_ok());
        match ok.unwrap().cmd {
            Cmd::Train { resume, force, .. } => assert!(resume && !force),
            _ => panic!("expected Cmd::Train"),
        }
        let okf = Cli::try_parse_from(["kbx", "train", "--force"]);
        assert!(okf.is_ok());
        match okf.unwrap().cmd {
            Cmd::Train { resume, force, .. } => assert!(force && !resume),
            _ => panic!("expected Cmd::Train"),
        }
    }

    #[test]
    fn distil_cmd_parses_aliases_only_flag() {
        // Flag present → aliases_only true; min_aliases defaults to 3 and is overridable.
        let cli = Cli::try_parse_from(["kbx", "distil", "--aliases-only"]).unwrap();
        match cli.cmd {
            Cmd::Distil {
                aliases_only,
                min_aliases,
                ..
            } => {
                assert!(aliases_only);
                assert_eq!(min_aliases, 3, "min_aliases defaults to 3");
            }
            _ => panic!("expected Cmd::Distil"),
        }

        let cli = Cli::try_parse_from(["kbx", "distil", "--min-aliases", "5"]).unwrap();
        match cli.cmd {
            Cmd::Distil {
                aliases_only,
                min_aliases,
                ..
            } => {
                assert!(!aliases_only, "flag absent → false");
                assert_eq!(min_aliases, 5);
            }
            _ => panic!("expected Cmd::Distil"),
        }
    }

    #[test]
    fn distil_cmd_parses_jobs_flag() {
        let cli = Cli::try_parse_from(["kbx", "distil", "--jobs", "5"]).unwrap();
        match cli.cmd {
            Cmd::Distil { jobs, .. } => assert_eq!(jobs, Some(5)),
            _ => panic!("expected Cmd::Distil"),
        }
        let cli = Cli::try_parse_from(["kbx", "distil"]).unwrap();
        match cli.cmd {
            Cmd::Distil { jobs, .. } => assert!(jobs.is_none()),
            _ => panic!("expected Cmd::Distil"),
        }
    }

    #[test]
    fn eval_capture_defaults_off_and_samples_one() {
        let cli = Cli::try_parse_from(["kbx", "eval", "run"]).unwrap();
        match cli.cmd {
            Cmd::Eval {
                cmd:
                    EvalCmd::Run(EvalArgs {
                        capture, samples, ..
                    }),
            } => {
                assert!(!capture, "--capture must default OFF (non-breaking)");
                assert_eq!(samples, 1, "--samples must default to 1");
            }
            _ => panic!("expected Cmd::Eval Run"),
        }
        let cli =
            Cli::try_parse_from(["kbx", "eval", "run", "--capture", "--samples", "4"]).unwrap();
        match cli.cmd {
            Cmd::Eval {
                cmd:
                    EvalCmd::Run(EvalArgs {
                        capture, samples, ..
                    }),
            } => {
                assert!(capture);
                assert_eq!(samples, 4);
            }
            _ => panic!("expected Cmd::Eval Run"),
        }
    }

    #[test]
    fn rerank_download_and_set_parse() {
        // `rerank download --fp16` with no --repo -> repo None (default applied at dispatch).
        let cli =
            Cli::try_parse_from(["kbx", "rerank", "download", "--fp16", "--to", "d"]).unwrap();
        match cli.cmd {
            Cmd::Rerank {
                cmd:
                    RerankCmd::Download {
                        repo,
                        to,
                        fp16,
                        int8,
                        files,
                        ..
                    },
            } => {
                assert!(repo.is_none());
                assert!(fp16 && !int8);
                assert!(files.is_empty());
                assert_eq!(to, PathBuf::from("d"));
            }
            _ => panic!("expected rerank download"),
        }
        // `rerank set --model-dir m` -> scorer defaults to in_process, pool_size None.
        let cli = Cli::try_parse_from(["kbx", "rerank", "set", "--model-dir", "m"]).unwrap();
        match cli.cmd {
            Cmd::Rerank {
                cmd:
                    RerankCmd::Set {
                        model_dir,
                        scorer,
                        pool_size,
                        ..
                    },
            } => {
                assert_eq!(model_dir, PathBuf::from("m"));
                assert_eq!(scorer, "in_process");
                assert!(pool_size.is_none());
            }
            _ => panic!("expected rerank set"),
        }
    }

    /// The fourth verb in each group, and the flag that makes a fit's recommendation writable. Both
    /// groups get `fit` because both engines take a batch budget and share one device.
    #[test]
    fn fit_is_a_verb_in_both_groups_and_set_takes_the_budget() {
        let cli = Cli::try_parse_from([
            "kbx",
            "rerank",
            "fit",
            "--model-dir",
            "m",
            "--max-rows",
            "8",
            "--seq",
            "256",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Rerank {
                cmd:
                    RerankCmd::Fit {
                        model_dir,
                        max_rows,
                        seq,
                        repeats,
                        tolerance,
                        ..
                    },
            } => {
                assert_eq!(model_dir, Some(PathBuf::from("m")));
                assert_eq!(max_rows, 8);
                assert_eq!(seq, Some(256));
                assert_eq!(repeats, 3, "three passes unless asked otherwise");
                assert_eq!(tolerance, kb_eval::fit::DEFAULT_TOLERANCE);
            }
            _ => panic!("expected rerank fit"),
        }

        // Both sides are corpus-resolved AND both take the same deployment overrides. Half a pair
        // accepting them is still a mismatched pair, so this pins the symmetry rather than trusting
        // it: a fit on the NLI side takes a model dir and a device exactly as the rerank side does.
        let cli = Cli::try_parse_from([
            "kbx",
            "nli",
            "fit",
            "corpus",
            "--model-dir",
            "m",
            "--device",
            "cuda",
            "--gpu-id",
            "1",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Nli {
                cmd:
                    NliCmd::Fit {
                        path,
                        model_dir,
                        device,
                        gpu_id,
                        ..
                    },
            } => {
                assert_eq!(path, Some(PathBuf::from("corpus")));
                assert_eq!(model_dir, Some(PathBuf::from("m")));
                assert_eq!(device.as_deref(), Some("cuda"));
                assert_eq!(gpu_id, Some(1));
            }
            _ => panic!("expected nli fit with overrides"),
        }

        // `rerank check` with NO flags has to parse: it used to demand `--model-dir` and could not
        // see a corpus at all, which is the defect this symmetry exists to close.
        let cli = Cli::try_parse_from(["kbx", "rerank", "check"]).unwrap();
        match cli.cmd {
            Cmd::Rerank {
                cmd:
                    RerankCmd::Check {
                        path,
                        model_dir,
                        batch_tokens,
                        timeout_ms,
                        backend,
                        ..
                    },
            } => {
                assert_eq!(path, None, "no PATH means kb-style discovery, not an error");
                assert_eq!(model_dir, None, "the corpus supplies it");
                assert_eq!(batch_tokens, None, "unset means take the configured budget");
                assert_eq!(
                    timeout_ms, None,
                    "a clap default here would shadow the corpus value"
                );
                assert_eq!(backend, None, "same reason as timeout_ms");
            }
            _ => panic!("expected rerank check"),
        }

        // And the NLI check takes the same overrides, including the remote ones.
        let cli = Cli::try_parse_from([
            "kbx",
            "nli",
            "check",
            "--endpoint",
            "http://127.0.0.1:8071",
            "--timeout-ms",
            "250",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Nli {
                cmd:
                    NliCmd::Check {
                        endpoint,
                        timeout_ms,
                        ..
                    },
            } => {
                assert_eq!(endpoint.as_deref(), Some("http://127.0.0.1:8071"));
                assert_eq!(timeout_ms, Some(250));
            }
            _ => panic!("expected nli check with remote overrides"),
        }

        let cli =
            Cli::try_parse_from(["kbx", "nli", "fit", "corpus", "--tolerance", "0.1"]).unwrap();
        match cli.cmd {
            Cmd::Nli {
                cmd: NliCmd::Fit {
                    path, tolerance, ..
                },
            } => {
                assert_eq!(path, Some(PathBuf::from("corpus")));
                assert_eq!(tolerance, 0.1);
            }
            _ => panic!("expected nli fit"),
        }

        // What `fit` recommends, `set` can write — on both sides.
        let cli = Cli::try_parse_from([
            "kbx",
            "rerank",
            "set",
            "--model-dir",
            "m",
            "--batch-tokens",
            "4096",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Rerank {
                cmd: RerankCmd::Set { batch_tokens, .. },
            } => assert_eq!(batch_tokens, Some(4096)),
            _ => panic!("expected rerank set"),
        }
        let cli = Cli::try_parse_from([
            "kbx",
            "nli",
            "set",
            "--model-dir",
            "m",
            "--batch-tokens",
            "2048",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Nli {
                cmd: NliCmd::Set { batch_tokens, .. },
            } => assert_eq!(batch_tokens, Some(2048)),
            _ => panic!("expected nli set"),
        }
    }

    #[test]
    fn variant_flags_are_mutually_exclusive_and_the_default_is_what_prod_serves() {
        use kb_eval::download::Variant;
        // At most one may be named, in every pairing — not just the two that used to exist.
        assert!(resolve_variant(true, true, false, &[]).is_err()); // --fp32 + --fp16
        assert!(resolve_variant(true, false, true, &[]).is_err()); // --fp32 + --int8
        assert!(resolve_variant(false, true, true, &[]).is_err()); // --fp16 + --int8
        assert!(resolve_variant(true, true, true, &[]).is_err()); // all three
        assert!(resolve_variant(false, true, false, &["model.onnx".to_string()]).is_err());
        // No flag means "whatever prod serves", resolved by the caller.
        assert!(resolve_variant(false, false, false, &[]).unwrap().is_none());
        assert_eq!(DEFAULT_DOWNLOAD_VARIANT, Variant::Fp16);
        assert_eq!(
            resolve_variant(true, false, false, &[]).unwrap(),
            Some(Variant::Fp32)
        );
        assert_eq!(
            resolve_variant(false, true, false, &[]).unwrap(),
            Some(Variant::Fp16)
        );
        assert_eq!(
            resolve_variant(false, false, true, &[]).unwrap(),
            Some(Variant::Int8)
        );
    }

    /// The whole point of the realignment: `download` with no flags and `kbi` with no flags must
    /// name the same precision, or "download the model" fetches something production never loads.
    /// Read from clap's declared defaults rather than by parsing a command line, so no required
    /// argument of `kbi` can turn this into a test that silently checks nothing.
    #[test]
    fn the_download_default_matches_the_server_default() {
        use clap::CommandFactory;
        let cmd = kb_eval::infer::cli::ServeArgs::command();
        for flag in ["rerank-variant", "nli-variant"] {
            let declared = cmd
                .get_arguments()
                .find(|a| a.get_id() == flag)
                .unwrap_or_else(|| panic!("{flag} is gone — this test is now checking nothing"))
                .get_default_values()
                .first()
                .unwrap_or_else(|| panic!("{flag} lost its default"))
                .to_string_lossy()
                .into_owned();
            assert_eq!(
                kb_eval::infer::state::parse_variant(&declared).unwrap(),
                DEFAULT_DOWNLOAD_VARIANT,
                "`kbi --{flag}` defaults to {declared}, but `download` would fetch a different one"
            );
        }
    }

    #[test]
    fn resolve_repo_default_when_absent_override_when_present() {
        // `--repo` absent -> the per-command baked default repo is used.
        assert_eq!(resolve_repo(None, RERANK_DEFAULT_REPO), RERANK_DEFAULT_REPO);
        assert_eq!(resolve_repo(None, NLI_DEFAULT_REPO), NLI_DEFAULT_REPO);
        // `--repo` present -> it overrides the default (third-party model).
        assert_eq!(
            resolve_repo(Some("someone/other-model".to_string()), RERANK_DEFAULT_REPO),
            "someone/other-model"
        );
    }

    #[test]
    fn burn_download_asks_for_safetensors_not_onnx() {
        // The burn engine resolves `model.safetensors` (or the lone `*.safetensors`) in the model
        // dir and cannot read ONNX at all, so a wrong name here produces a directory that loads on
        // no engine — on a machine with no network to fix it from.
        assert_eq!(
            burn_files(),
            vec!["model.safetensors", "tokenizer.json", "config.json"]
        );
        // The NLI burn weights re-publish an ONNX-only upstream, so that one keeps a distinct
        // `-burn` id. The reranker's upstream ships safetensors beside its ONNX, so burn and ONNX
        // share one id there — asserted rather than suffix-checked, so splitting them later is a
        // deliberate edit and not a silent one.
        assert!(NLI_BURN_REPO.ends_with("-burn"));
        assert_eq!(RERANK_BURN_REPO, RERANK_DEFAULT_REPO);
    }

    #[test]
    fn dataset_subcommands_parse() {
        let cli = Cli::try_parse_from(["kbx", "dataset", "stat", "d.toml"]).unwrap();
        match cli.cmd {
            Cmd::Dataset {
                cmd: DatasetCmd::Stat { file },
            } => assert_eq!(file, PathBuf::from("d.toml")),
            _ => panic!("expected dataset stat"),
        }

        let cli = Cli::try_parse_from([
            "kbx", "dataset", "merge", "--from", "s.toml", "--into", "d.toml",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Dataset {
                cmd: DatasetCmd::Merge { from, into },
            } => {
                assert_eq!(from, PathBuf::from("s.toml"));
                assert_eq!(into, PathBuf::from("d.toml"));
            }
            _ => panic!("expected dataset merge"),
        }

        // sample: -n required, --seed defaults to 0.
        let cli = Cli::try_parse_from(["kbx", "dataset", "sample", "d.toml", "-n", "5"]).unwrap();
        match cli.cmd {
            Cmd::Dataset {
                cmd: DatasetCmd::Sample { file, n, seed },
            } => {
                assert_eq!(file, PathBuf::from("d.toml"));
                assert_eq!(n, 5);
                assert_eq!(seed, 0, "--seed defaults to 0 for reproducibility");
            }
            _ => panic!("expected dataset sample"),
        }
    }

    #[test]
    fn truncate_chars_cuts_and_marks() {
        assert_eq!(truncate_chars("short", 100), "short");
        assert_eq!(truncate_chars("abcdef", 3), "abc…");
    }

    #[test]
    fn export_dataset_parses_sft_defaults() {
        let cli = Cli::try_parse_from([
            "kbx", "export", "--from", "tagA", "--format", "sft", "--out", "d.jsonl",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Export {
                from,
                format,
                out,
                shape,
                include_partial,
                max_pairs,
                ..
            } => {
                assert_eq!(from, "tagA");
                assert_eq!(format, ExportFormat::Sft);
                assert_eq!(out, PathBuf::from("d.jsonl"));
                assert_eq!(
                    shape,
                    ExportShape::Messages,
                    "shape must default to messages"
                );
                assert!(!include_partial);
                assert_eq!(max_pairs, 1);
            }
            _ => panic!("expected Cmd::Export"),
        }
    }

    #[test]
    fn export_dataset_parses_dpo_and_sharegpt() {
        let cli = Cli::try_parse_from([
            "kbx",
            "export",
            "--from",
            "a,b",
            "--format",
            "dpo",
            "--out",
            "o.jsonl",
            "--max-pairs",
            "3",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Export {
                from,
                format,
                max_pairs,
                ..
            } => {
                assert_eq!(from, "a,b");
                assert_eq!(format, ExportFormat::Dpo);
                assert_eq!(max_pairs, 3);
            }
            _ => panic!("expected Cmd::ExportDataset"),
        }
        let cli = Cli::try_parse_from([
            "kbx",
            "export",
            "--from",
            "t",
            "--format",
            "sft",
            "--out",
            "o.jsonl",
            "--shape",
            "sharegpt",
            "--include-partial",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Export {
                shape,
                include_partial,
                ..
            } => {
                assert_eq!(shape, ExportShape::Sharegpt);
                assert!(include_partial);
            }
            _ => panic!("expected Cmd::ExportDataset"),
        }
    }

    /// Two searches: path A is rank 3 with a huge BM25 score in one, path B is rank 1 with a tiny
    /// score in the other. BM25 scores are not comparable across queries, so rank decides: B first.
    /// A trace with no `score` keys at all ranks the same way.
    #[test]
    fn ranked_sources_fuse_by_best_rank_not_by_score() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("trace.jsonl");
        std::fs::write(
            &p,
            concat!(
                r#"{"tool":"search","args":{"query":"one"},"result":[{"path":"x.md","score":9.0},{"path":"y.md","score":8.0},{"path":"a.md","score":99.0}]}"#,
                "\n",
                r#"{"tool":"search","args":{"query":"two"},"result":[{"path":"b.md","score":0.01},{"path":"a.md","score":0.009}]}"#,
                "\n",
                r#"{"tool":"grep","args":{"pattern":"z"},"result":{"paths":["g.md","a.md"]}}"#,
                "\n",
            ),
        )
        .unwrap();
        let (_tools, _chunks, ranked, _text) = parse_trace_file(&p);
        // Ranks: x=1 and b=1 (tie -> first seen wins), y=2, a=min(3,2)=2.
        assert_eq!(ranked[0], "x.md", "rank 1, seen first: {ranked:?}");
        assert_eq!(ranked[1], "b.md", "rank 1 in the other search, seen later");
        assert_eq!(
            ranked[2], "y.md",
            "rank 2, seen first among the rank-2 pair"
        );
        assert_eq!(
            ranked[3], "a.md",
            "best rank 2 (second search) — its 99.0, the largest score in the trace, buys nothing"
        );
        assert_eq!(
            ranked.last().unwrap(),
            "g.md",
            "coverage after the ranked set, deduped"
        );
        assert_eq!(ranked.iter().filter(|s| *s == "a.md").count(), 1);

        // No score keys at all: identical ranking.
        std::fs::write(
            &p,
            concat!(
                r#"{"tool":"search","args":{"query":"one"},"result":[{"path":"x.md"},{"path":"a.md"}]}"#,
                "\n",
                r#"{"tool":"search","args":{"query":"two"},"result":[{"path":"b.md"}]}"#,
                "\n",
            ),
        )
        .unwrap();
        let (_t, _c, ranked, _x) = parse_trace_file(&p);
        assert_eq!(ranked, vec!["x.md", "b.md", "a.md"]);
    }
}

/// Docs-vs-CLI drift guard for the `kbx` binary — same shape as `kb`'s (src/main.rs,
/// `kb_docs_cli_drift_tests`), duplicated rather than shared because `kbx`'s `Cli`/`Cmd` live in
/// this binary and `kb`'s binary can't see them (and vice versa); only the command-word-agnostic
/// extraction/matching (`glossa::doc_lint`) is shared. See that module's docs for what's in and
/// out of scope.
#[cfg(test)]
mod kbx_docs_cli_drift_tests {
    use super::*;
    use clap::CommandFactory;
    use glossa::doc_lint::{extract_claims, find_markdown_files, find_violations};

    /// Recursively collect every long-flag name (including hidden ones and aliases) and every
    /// subcommand name (including aliases), at every depth, from a clap `Command` tree.
    ///
    /// `cmd.build()` first: an UNBUILT `Command` (what `Cli::command()` returns) doesn't carry
    /// clap's own auto-generated `--help`/`--version` in `get_arguments()` yet — those are added
    /// during the build step clap normally runs as part of parsing, which a plain `command()` call
    /// skips. `build()` is the public, recursive hook documented for exactly this: "introspecting
    /// on all included Commands" without actually parsing anything.
    fn collect_command_tree(mut cmd: clap::Command) -> (HashSet<String>, HashSet<String>) {
        cmd.build();
        let mut flags = HashSet::new();
        let mut subs = HashSet::new();
        collect_into(&cmd, &mut flags, &mut subs);
        (flags, subs)
    }

    fn collect_into(cmd: &clap::Command, flags: &mut HashSet<String>, subs: &mut HashSet<String>) {
        for arg in cmd.get_arguments() {
            if let Some(long) = arg.get_long() {
                flags.insert(long.to_string());
            }
            for alias in arg.get_all_aliases().into_iter().flatten() {
                flags.insert(alias.to_string());
            }
        }
        for sub in cmd.get_subcommands() {
            subs.insert(sub.get_name().to_string());
            for alias in sub.get_all_aliases() {
                subs.insert(alias.to_string());
            }
            collect_into(sub, flags, subs);
        }
    }

    /// Tokens the context rule (command word is `kbx`) cannot tell apart from a real claim. Kept
    /// here, next to the assertion, rather than in a central allowlist file — see the identical
    /// rationale on `kb_docs_cli_drift_tests::EXEMPT_FLAGS` in `src/main.rs`.
    const EXEMPT_FLAGS: &[&str] = &[];
    const EXEMPT_SUBCOMMANDS: &[&str] = &[];

    /// Regression guard for the `cmd.build()` call in `collect_command_tree`: without it, clap's
    /// own auto-generated `--help`/`--version` silently vanish from the collected set, and every
    /// doc that (correctly) shows `kbx --version` or `kbx <subcommand> --help` starts failing.
    #[test]
    fn collect_command_tree_includes_clap_auto_generated_help_and_version() {
        let (flags, _subs) = collect_command_tree(Cli::command());
        assert!(
            flags.contains("help"),
            "clap's auto --help must be in the collected set: {flags:?}"
        );
        assert!(
            flags.contains("version"),
            "clap's auto --version must be in the collected set: {flags:?}"
        );
    }

    #[test]
    fn docs_do_not_claim_a_kbx_flag_or_subcommand_that_does_not_exist() {
        let (flags, subs) = collect_command_tree(Cli::command());
        assert!(
            flags.len() >= 15,
            "suspiciously few flags extracted from Cli::command(): {}",
            flags.len()
        );
        assert!(
            subs.len() >= 10,
            "suspiciously few subcommands extracted from Cli::command(): {}",
            subs.len()
        );

        // kb-eval's manifest dir is `<workspace>/eval`; the docs/deploy/README this checks live
        // at the workspace root.
        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("eval/ has a parent (the workspace root)");
        let roots = [
            ws_root.join("docs"),
            ws_root.join("deploy"),
            ws_root.join("README.md"),
        ];
        let root_refs: Vec<&Path> = roots.iter().map(|p| p.as_path()).collect();
        let files = find_markdown_files(&root_refs);
        assert!(
            files.len() >= 25,
            "suspiciously few markdown files scanned ({}) — is the walk even running?",
            files.len()
        );
        assert!(
            !files.iter().any(|f| f
                .to_string_lossy()
                .replace('\\', "/")
                .contains("docs/superpowers/")),
            "docs/superpowers/ (gitignored, untracked audit reports) must stay excluded: {files:?}"
        );

        let mut total_claims = 0usize;
        let mut violations = Vec::new();
        for file in &files {
            let text = std::fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("reading {}: {e}", file.display()));
            let claims = extract_claims(&text, "kbx");
            total_claims += claims.len();
            violations.extend(find_violations(
                "kbx",
                &file.display().to_string(),
                &claims,
                &flags,
                &subs,
                EXEMPT_FLAGS,
                EXEMPT_SUBCOMMANDS,
            ));
        }
        assert!(
            total_claims >= 10,
            "suspiciously few kbx command claims extracted ({total_claims}) — is extract_claims matching anything?"
        );
        assert!(violations.is_empty(), "\n{}", violations.join("\n"));
    }
}
