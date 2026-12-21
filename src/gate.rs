//! Answer-grounding gate (model-free). See docs/superpowers/specs/2026-09-06-answer-grounding-gate-design.md
pub mod config;
pub mod df;
pub mod df_cache;
pub mod nli;
#[cfg(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn"))]
pub mod nli_engine;
pub mod question;
pub mod score;
pub mod token;

pub use config::{VerifyConfig, VerifyMode};
pub use score::{decide, score, Bucket, Decision, GateOutcome, GateScore};

/// Resolve a `path#loc` citation to its chunk text, using the SAME extraction path the `read`
/// MCP tool uses (`crate::tools::read`, which `src/mcp.rs::read_common` calls). `glossa_dir` is the
/// corpus `.glossa` dir; the document index opens from its parent. The `#<n>` anchor is parsed by
/// `crate::tools::read` itself (via `parse_path_anchor`), so we hand it the whole `path#loc` token
/// as the path with a placeholder ordinal. Model-free, images off, tracing disabled — this is the
/// one resolver shared by the runtime gate (Task 6), the eval arm (Task 7), and calibration (Task 9),
/// so all three tokenize identical chunk text. When a path fails to resolve, `crate::tools::read`
/// returns its human-readable "not found / out of range" text rather than erroring; that text flows
/// through unchanged (mirroring exactly what a reader would have read).
pub fn read_chunk_text(glossa_dir: &std::path::Path, path_loc: &str) -> anyhow::Result<String> {
    let root = glossa_dir.parent().unwrap_or(glossa_dir);
    let idx = crate::index::store::DocIndex::open_or_create(root)?;
    read_chunk_text_from_index(root, &idx, path_loc)
}

fn read_chunk_text_from_index(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    path_loc: &str,
) -> anyhow::Result<String> {
    let out = crate::tools::read(
        root,
        idx,
        None,
        path_loc,
        1,
        false,
        &crate::trace::TraceLog::disabled(),
    );
    Ok(out.text)
}

/// Resolve `chunk_paths` (via [`read_chunk_text`]), score, and decide — the shared core between
/// the MCP `verify` handler (`src/mcp.rs`, Task 6) and the eval-side `verify` tool arm (Task 7).
/// The MCP handler further projects this outcome by serving profile (`project_verify`); the eval
/// side and calibration (Task 9) consume the outcome directly via [`verify_json`].
pub fn verify_outcome(
    glossa_dir: &std::path::Path,
    answer: &str,
    chunk_paths: &[String],
) -> anyhow::Result<(GateOutcome, usize)> {
    let cfg = VerifyConfig::resolve(glossa_dir);
    let scorer = resolve_scorer(&cfg);
    verify_outcome_with_scorer(glossa_dir, answer, chunk_paths, scorer.as_deref())
}

/// What to say when the configuration asks for the remote scorer and this binary has no client to
/// reach it with. `None` when the configuration asks for anything else.
///
/// Without the `http-scorer` feature the http branch of `resolve_scorer` compiles away, so
/// `scorer = "http"` falls through to the `in_process` test, returns `None`, and the gate fails
/// open to AC-only. That is the right fallback and the wrong silence: the operator configured a
/// remote verifier, got a local approximation, and sees a green gate either way. Measured on a
/// deployed binary without the feature: twelve probes with the endpoint pointed at a dead port
/// returned byte-identical scores and decisions, and no `reason` the remote path can produce ever
/// appeared. The neighbouring ORT branch already reports its own missing runtime, and
/// `docs/configuration.md` promises as much for the reranker's backend key — "A typo is rejected
/// (fail-open to plain BM25), not silently mis-sent".
#[cfg(not(feature = "http-scorer"))]
fn http_scorer_missing_message(cfg: &VerifyConfig) -> Option<String> {
    (cfg.scorer.as_deref() == Some("http")).then(|| {
        format!(
            "[verify.nli] scorer = \"http\" but this binary was built without the `http-scorer` \
             feature: there is no client to reach {}, so the gate falls back to AC-only. Rebuild \
             with `--features http-scorer` to use it.",
            cfg.endpoint.as_deref().unwrap_or("the configured endpoint")
        )
    })
}

/// With the feature compiled in there is nothing to report: the branch exists and handles it.
#[cfg(feature = "http-scorer")]
fn http_scorer_missing_message(_cfg: &VerifyConfig) -> Option<String> {
    None
}

/// Print [`http_scorer_missing_message`] ONCE per process. `resolve_scorer` runs per verify
/// request, and a line repeated per request is a line an operator learns to scroll past.
fn warn_http_scorer_missing(cfg: &VerifyConfig) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if let Some(message) = http_scorer_missing_message(cfg) {
        ONCE.call_once(|| eprintln!("{message}"));
    }
}

/// Say when a compute knob was configured on a path that cannot honour it — the NLI counterpart of
/// `retrieve::rerank::warn_if_compute_knobs_inert`. A remote scorer batches and threads on its own
/// side, so a client-side setting does nothing there, and silence is exactly what made the device
/// keys on this path a trap.
#[cfg(feature = "http-scorer")]
fn warn_if_compute_knobs_inert(cfg: &VerifyConfig) {
    if crate::retrieve::config::compute_knobs_inert(
        cfg.scorer.as_deref(),
        cfg.batch_tokens,
        cfg.intra_threads,
    ) {
        eprintln!(
            "[verify.nli] batch_tokens / intra_threads are in_process settings and do nothing \
             with scorer = \"http\"; tune that server instead"
        );
    }
}

/// Detect a configured-but-absent ONNX Runtime dylib WITHOUT letting `ort` touch it. `ort`'s lazy
/// init panics on a bad path, which poisons its internal mutex for the life of the process (the
/// next touch panics again, this time where unwinding is forbidden, which aborts) — so this must
/// run BEFORE any call into `ort`, never after.
///
/// Deliberately narrow (see `docs/superpowers/specs/2026-11-29-nli-dylib-failure-is-not-an-abort-
/// design.md`): only rejects a value that looks like a path (contains a path separator) and names a
/// file that does not exist. An unset/empty var, or a bare name like `"onnxruntime.dll"`, is left
/// alone — `ort` resolves that through `LoadLibraryExW`'s standard search order (starting with the
/// executable's own directory), which is a legitimate, working configuration (verified on the
/// machine that hit this bug: `scorer = loaded`, `ep_active = cuda`). A naive `is_file()` on a bare
/// name would resolve it against the current directory and wrongly reject that install.
pub fn ort_dylib_unavailable() -> Option<std::path::PathBuf> {
    ort_dylib_unavailable_beside(ort_dylib_beside_exe())
}

/// [`ort_dylib_unavailable`], with the fallback runtime supplied rather than discovered, so the
/// repair below is testable without a real dylib next to the test binary.
fn ort_dylib_unavailable_beside(beside: Option<std::path::PathBuf>) -> Option<std::path::PathBuf> {
    let val = std::env::var("ORT_DYLIB_PATH").ok()?;
    if !val.contains('/') && !val.contains('\\') {
        return None; // bare name: ort's own search order handles it, don't second-guess it
    }
    let path = std::path::PathBuf::from(val);
    if path.is_file() {
        return None;
    }
    // The value names nothing. On a machine where another product's installer injects it — the
    // case this exists for — obeying it costs us the engine for no reason: our own deployment
    // ships the runtime beside the binary, which is exactly what `ort` would have found had the
    // variable been unset. Repoint it and carry on.
    //
    // The variable is what `ort` reads at lazy init, so the repair has to land there. It is this
    // process's own environment, never anything persisted, and it is self-limiting: once set, the
    // path exists and this branch cannot fire again.
    // No fallback runtime: the value stands as unavailable. `None` here would mean "usable", and
    // a caller trusting that would let `ort` touch the bad path — the abort this guard prevents.
    let Some(beside) = beside else {
        return Some(path);
    };
    eprintln!(
        "[nli] ORT_DYLIB_PATH names a file that does not exist ({}); using the ONNX Runtime \
         beside the binary instead ({})",
        path.display(),
        beside.display()
    );
    std::env::set_var("ORT_DYLIB_PATH", &beside);
    None
}

/// The ONNX Runtime shipped next to our own executable — where every deployment of ours puts it,
/// and what `ort` resolves a bare name to through the platform's own search order.
fn ort_dylib_beside_exe() -> Option<std::path::PathBuf> {
    let name = if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    let path = std::env::current_exe().ok()?.parent()?.join(name);
    path.is_file().then_some(path)
}

/// Build the runtime NLI scorer from `[verify.nli]`, or `None` (=> AC-only, fail-open — spec 4).
/// `scorer = "in_process"` + feature `nli` compiled in + `model_dir` set => a real `InProcessNli`;
/// any load error (bad path, corrupt export, missing ort runtime) is logged and downgraded to
/// `None` rather than propagated, so a broken model directory never takes the gate down — it just
/// falls back to AC-only. With neither the `nli` nor `nli-dynamic` feature on this is the stub
/// below, so `verify_outcome`'s behaviour is byte-for-byte unchanged from before this scorer
/// existed.
#[cfg(all(
    any(feature = "nli", feature = "nli-dynamic"),
    not(feature = "nli-burn")
))]
pub fn resolve_scorer(cfg: &VerifyConfig) -> Option<Box<dyn nli::NliScorer>> {
    warn_http_scorer_missing(cfg);
    #[cfg(feature = "http-scorer")]
    if cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        return Some(Box::new(crate::http_scorer::client::new_ureq_nli(
            endpoint,
            // The glossa kbi pre-resolves entailment (applies the model's entail_index
            // server-side) and emits a single "entailment" class at index 0, so the client reads 0.
            0,
            cfg.timeout_ms,
            cfg.api_key.clone(),
        )));
    }
    if cfg.scorer.as_deref() != Some("in_process") {
        return None;
    }
    let dir = cfg.model_dir.as_ref()?;
    // Must run before anything touches `ort` — see `ort_dylib_unavailable`'s doc comment for why
    // there is no catching this after the fact.
    if let Some(path) = ort_dylib_unavailable() {
        eprintln!(
            "[verify.nli] ORT_DYLIB_PATH names a file that does not exist ({}); refusing to load \
             the ONNX Runtime (a bad path panics inside its lazy init and poisons it for the life \
             of the process) — falling back to AC-only",
            path.display()
        );
        return None;
    }
    // The VitisAI provider needs AMD's vaip_config.json and a cache directory before the session
    // exists. Resolution failing is loud and then falls back to AC-only, like every other load
    // failure in this function — `kbx nli check` is what turns that into a verdict.
    let vitisai = if cfg
        .execution_providers
        .first()
        .is_some_and(|p| p == "vitisai")
    {
        // Say which of the two things is missing. Without this, a binary built without the
        // provider reported whatever came next — typically an unset RYZEN_AI_PATH — and sent the
        // operator hunting an environment variable for a problem that is the build.
        if !glossa_nli::has_vitisai() {
            eprintln!(
                "[verify.nli] device = \"vitisai\" but this binary was built without the \
                 `nli-vitisai` feature: the provider cannot be registered, so scoring would run on \
                 the CPU — falling back to AC-only. Use a build that carries it (the `rocm` row)."
            );
            return None;
        }
        match glossa_nli::vitisai_opts_from_env(None, &cfg.vitisai_cache) {
            Ok(opts) => Some(opts),
            Err(e) => {
                eprintln!("[verify.nli] device = \"vitisai\": {e} — falling back to AC-only");
                return None;
            }
        }
    } else {
        None
    };
    match glossa_nli::InProcessNli::load(
        dir,
        cfg.entail_index,
        &cfg.execution_providers,
        cfg.execution_provider_device,
        cfg.execution_provider_mem_limit_mb,
        cfg.batch_tokens,
        cfg.intra_threads,
        vitisai.as_ref(),
    ) {
        Ok(s) => Some(Box::new(s)),
        Err(e) => {
            eprintln!("nli scorer load failed ({}): {e}", dir.display());
            None
        }
    }
}

/// burn/wgpu engine (Plan 4): `scorer = "in_process"` + `model_dir` set => a real
/// `InProcessBurnNli` (loads `tokenizer.json` + a `.safetensors` weights file; the GPU vs CPU
/// backend is the compiled `nli-burn-vulkan`/`nli-burn-cpu` feature). Execution-provider config is
/// ignored — the burn backend selects its own device. Same fail-open contract: any load error
/// downgrades to `None` (AC-only), never propagated.
#[cfg(feature = "nli-burn")]
pub fn resolve_scorer(cfg: &VerifyConfig) -> Option<Box<dyn nli::NliScorer>> {
    warn_http_scorer_missing(cfg);
    #[cfg(feature = "http-scorer")]
    if cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        return Some(Box::new(crate::http_scorer::client::new_ureq_nli(
            endpoint,
            // The glossa kbi pre-resolves entailment (applies the model's entail_index
            // server-side) and emits a single "entailment" class at index 0, so the client reads 0.
            0,
            cfg.timeout_ms,
            cfg.api_key.clone(),
        )));
    }
    if cfg.scorer.as_deref() != Some("in_process") {
        return None;
    }
    let dir = cfg.model_dir.as_ref()?;
    // See `retrieve::rerank`'s burn arm: the burn engines take no budget/thread parameter, so a
    // configured one does nothing and must not be swallowed.
    if crate::retrieve::config::any_compute_knob_set(cfg.batch_tokens, cfg.intra_threads) {
        eprintln!(
            "[verify.nli] batch_tokens / intra_threads are not read by the burn engine; \
             GLOSSA_NLI_BATCH_TOKENS is the only batch control it honours"
        );
    }
    match glossa_nli::InProcessBurnNli::load(dir, cfg.entail_index) {
        Ok(s) => Some(Box::new(s)),
        Err(e) => {
            eprintln!("nli (burn) scorer load failed ({}): {e}", dir.display());
            None
        }
    }
}

/// No engine feature on => no in-process scorer is even compiled; always `None` (AC-only).
#[cfg(not(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn")))]
pub fn resolve_scorer(cfg: &VerifyConfig) -> Option<Box<dyn nli::NliScorer>> {
    warn_http_scorer_missing(cfg);
    #[cfg(feature = "http-scorer")]
    if cfg.scorer.as_deref() == Some("http") {
        warn_if_compute_knobs_inert(cfg);
        let endpoint = cfg.endpoint.clone()?;
        return Some(Box::new(crate::http_scorer::client::new_ureq_nli(
            endpoint,
            // The glossa kbi pre-resolves entailment (applies the model's entail_index
            // server-side) and emits a single "entailment" class at index 0, so the client reads 0.
            0,
            cfg.timeout_ms,
            cfg.api_key.clone(),
        )));
    }
    #[cfg(not(feature = "http-scorer"))]
    let _ = cfg;
    None
}

/// Same as [`verify_outcome`], plus an optional NLI scorer. `None` ⇒ model-free (today's
/// behaviour). Plan 2 supplies a real `&dyn NliScorer`; the mode/short-circuit lives here (spec 4).
pub fn verify_outcome_with_scorer(
    glossa_dir: &std::path::Path,
    answer: &str,
    chunk_paths: &[String],
    scorer: Option<&dyn nli::NliScorer>,
) -> anyhow::Result<(GateOutcome, usize)> {
    let cfg = VerifyConfig::resolve(glossa_dir);
    let df = df_cache::cached_df(glossa_dir)?;
    let root = glossa_dir.parent().unwrap_or(glossa_dir);
    let idx = crate::index::store::DocIndex::open_or_create(root)?;
    let chunks: Vec<String> = chunk_paths
        .iter()
        .map(|p| read_chunk_text_from_index(root, &idx, p))
        .collect::<anyhow::Result<_>>()?;
    let ac = score(answer, &chunks, &df, cfg.rare_df_frac);
    let answer_tokens = token::tokenize(answer).len();
    // Always compute NLI when the mode is ready for it — no AC-serve short-circuit. Under the
    // z-score consensus (spec §4 rev.5) a low-AC/high-NLI answer can still serve (z = zac + znli
    // > threshold), so skipping the scorer whenever AC alone doesn't serve would make that path
    // unreachable. Combined readiness is `is_combined_ready()` (calibrated combined stats), NOT
    // `is_nli_ready()` (nli thresholds) — the two modes are calibrated independently.
    let need_nli = scorer.is_some()
        && match cfg.mode {
            VerifyMode::Ac => false,
            VerifyMode::Nli => cfg.is_nli_ready(),
            VerifyMode::Combined => cfg.is_combined_ready(),
        };
    if need_nli && cfg.nli_thresholds_defaulted {
        // Once per process: the mode is live and gating, but on a prior rather than on this
        // corpus's own data. Said out loud because the defaults err toward abstaining, so the
        // symptom is lost coverage — which looks like the model being bad rather than unmeasured.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!(
                "verify: NLI thresholds are DEFAULTS, not calibrated for this corpus — run \
                 `kbx eval calibrate` once a graded run exists. They are deliberately strict, so \
                 coverage is a floor, not a measurement."
            );
        });
    }
    let nli_val = if need_nli {
        nli::nli_score(answer, &chunks, &df, &cfg, scorer.unwrap())
    } else {
        None
    };
    let outcome = score::decide_modes(ac, nli_val, &cfg, answer_tokens);
    Ok((outcome, chunk_paths.len()))
}

/// The full Editor/Full diagnostic JSON shape (8 fields: decision, score, bucket, threshold,
/// rare-token counts, the ungrounded tokens, chunk count). The SINGLE builder of this shape,
/// shared by [`verify_json`] (eval side + calibration) and the MCP handler's Editor/Full
/// projection (`src/mcp.rs::project_verify`), so the diagnostic shape can't drift between the two
/// surfaces. This carries the Editor-only internals (threshold/bucket/rare counts) and the full
/// `o.reason`-free diagnostic; the Reader profile gets a trimmed shape with a short static reason
/// (see `src/mcp.rs::project_verify`), not this full diagnostic.
pub fn full_diagnostic_json(o: &GateOutcome, n_chunks: usize) -> serde_json::Value {
    let decision = match o.decision {
        Decision::Serve => "serve",
        Decision::Abstain => "abstain",
    };
    serde_json::json!({
        "decision": decision,
        "score": o.score.grounding,
        "bucket": if matches!(o.score.bucket, Bucket::Single) { "single" } else { "multi" },
        "threshold": o.threshold,
        "rare_total": o.score.rare_total,
        "rare_ungrounded": o.score.rare_ungrounded,
        "ungrounded_tokens": o.score.ungrounded_tokens,
        "n_chunks": n_chunks,
    })
}

/// The Editor/Full diagnostic JSON for the eval-side `verify` executor and calibration (Task 9) —
/// neither has a serving-profile concept, so this always returns the full diagnostic (built by the
/// shared [`full_diagnostic_json`], mirroring `src/mcp.rs::project_verify`'s `Editor | Full` arm).
pub fn verify_json(
    glossa_dir: &std::path::Path,
    answer: &str,
    chunk_paths: &[String],
) -> anyhow::Result<serde_json::Value> {
    let (o, n_chunks) = verify_outcome(glossa_dir, answer, chunk_paths)?;
    Ok(full_diagnostic_json(&o, n_chunks))
}

/// The SINGLE builder of the Reader-profile verify JSON — shared by `src/mcp.rs::project_verify`'s
/// Reader arm and the eval executor (`eval/.../glossa_tools.rs`). Byte-identical to the shape the
/// live Reader client gets today (4 keys incl. `score`); do NOT add editor internals here.
pub fn reader_verify_json(o: &GateOutcome, _n_chunks: usize) -> serde_json::Value {
    let decision = match o.decision {
        Decision::Serve => "serve",
        Decision::Abstain => "abstain",
    };
    serde_json::json!({
        "decision": decision,
        "score": o.score.grounding,
        "reason_short": reader_reason_short(o),
        "ungrounded_tokens": o.score.ungrounded_tokens,
    })
}

/// A synthetic Reader response for "verify is not available here" (disabled/uncalibrated). The
/// answering prompt keys on `reason_short == "uncalibrated"` to treat verify as unavailable and fall
/// back to its own CHECK (NOT an abstain). Same 4-key shape as `reader_verify_json`.
pub fn reader_uncalibrated_json() -> serde_json::Value {
    serde_json::json!({
        "decision": "abstain",
        "score": 0.0,
        "reason_short": "uncalibrated",
        "ungrounded_tokens": [],
    })
}

/// A SHORT, static machine reason for the Reader profile (no ungrounded-token prose). Moved here
/// from `src/mcp.rs` so the eval side and the live server share one mapping.
pub(crate) fn reader_reason_short(o: &GateOutcome) -> &'static str {
    match o.decision {
        Decision::Serve => "grounded",
        Decision::Abstain => {
            if o.reason.starts_with("ungrounded specifics") {
                "ungrounded"
            } else if o.reason.starts_with("empty") {
                "empty answer"
            } else if o.reason == "uncalibrated" {
                "uncalibrated"
            } else if o.reason == "unentailed" {
                "unentailed"
            } else {
                "below threshold"
            }
        }
    }
}

#[cfg(test)]
mod resolve_scorer_tests {
    use super::*;
    use std::path::PathBuf;

    fn base_cfg() -> VerifyConfig {
        VerifyConfig {
            enabled: true,
            rare_df_frac: 0.03,
            min_answer_tokens: 10,
            threshold_single: None,
            threshold_multi: None,
            mode: VerifyMode::Ac,
            nli_threshold_single: None,
            nli_threshold_multi: None,
            nli_thresholds_defaulted: false,
            combined_single: None,
            combined_multi: None,
            scorer: None,
            model_dir: None,
            entail_index: 0,
            execution_providers: vec!["cpu".into()],
            execution_provider_device: None,
            execution_provider_mem_limit_mb: None,
            vitisai_cache: std::path::PathBuf::from("/nonexistent/vitisai-cache"),
            batch_tokens: None,
            intra_threads: None,
            endpoint: None,
            timeout_ms: 5000,
            api_key: None,
        }
    }

    /// A build that cannot speak HTTP must SAY so when the configuration asks it to. Without the
    /// feature the http branch compiles away, `scorer = "http"` falls through to the `in_process`
    /// test and the gate fails open to AC-only — and the operator sees a green gate either way.
    /// Measured by a peer on this machine's deployed binary: twelve probes with the endpoint moved
    /// to a dead port returned byte-identical scores and decisions, because nothing was ever sent.
    #[cfg(not(feature = "http-scorer"))]
    #[test]
    fn a_build_without_the_http_client_says_so_when_the_config_asks_for_it() {
        let mut cfg = base_cfg();
        cfg.scorer = Some("http".into());
        cfg.endpoint = Some("http://gpu:8080".into());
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
    fn resolve_scorer_builds_http_when_scorer_http_and_endpoint_set() {
        let mut cfg = base_cfg();
        cfg.scorer = Some("http".into());
        cfg.endpoint = Some("http://gpu:8080".into());
        assert!(resolve_scorer(&cfg).is_some());
    }

    #[cfg(feature = "http-scorer")]
    #[test]
    fn resolve_scorer_none_when_http_but_no_endpoint() {
        let mut cfg = base_cfg();
        cfg.scorer = Some("http".into());
        cfg.endpoint = None;
        assert!(resolve_scorer(&cfg).is_none());
    }

    // Runs identically with the `nli` feature ON or OFF: with it off `resolve_scorer` is the
    // always-`None` stub; with it on, `cfg.scorer.is_none()` hits the function's own early return.
    // Either way this proves the fail-open default (no scorer configured => AC-only).
    #[test]
    fn none_scorer_yields_no_runtime_scorer() {
        let cfg = base_cfg();
        assert!(resolve_scorer(&cfg).is_none());
    }

    // Same reasoning as above, but for an unrecognised (or not-yet-built, e.g. "http") scorer
    // name: never a runtime scorer regardless of feature state.
    #[test]
    fn unrecognized_scorer_name_yields_no_runtime_scorer() {
        let mut cfg = base_cfg();
        cfg.scorer = Some("http".to_string());
        assert!(resolve_scorer(&cfg).is_none());
    }

    // With the `nli`/`nli-dynamic` feature ON, `scorer = "in_process"` but no `model_dir` must
    // still fail open rather than panic on the `?` — this is the "configured wrong" fail-open path
    // (vs. simply unconfigured above).
    #[cfg(any(feature = "nli", feature = "nli-dynamic"))]
    #[test]
    fn in_process_without_model_dir_yields_no_runtime_scorer() {
        let mut cfg = base_cfg();
        cfg.scorer = Some("in_process".to_string());
        assert!(resolve_scorer(&cfg).is_none());
    }

    // `ORT_DYLIB_PATH` is process-global, so every test touching it takes `TEST_ENV_LOCK` (same
    // discipline as `gate::config`'s tests) and restores whatever was there before it ran.
    fn with_ort_dylib_path<T>(val: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("ORT_DYLIB_PATH").ok();
        match val {
            Some(v) => std::env::set_var("ORT_DYLIB_PATH", v),
            None => std::env::remove_var("ORT_DYLIB_PATH"),
        }
        let out = f();
        match prev {
            Some(v) => std::env::set_var("ORT_DYLIB_PATH", v),
            None => std::env::remove_var("ORT_DYLIB_PATH"),
        }
        out
    }

    /// The regression guard that matters most: this machine's WORKING configuration (unset, or the
    /// bare default name `ort` resolves when unset) must never be rejected. `ort` hands a bare name
    /// to `LoadLibraryExW`, which uses Windows' standard search order (starting with the exe's own
    /// directory) — a naive `is_file()` check against the current directory would wrongly reject it.
    #[test]
    fn ort_dylib_unavailable_allows_unset_and_bare_name() {
        with_ort_dylib_path(None, || {
            assert_eq!(
                ort_dylib_unavailable(),
                None,
                "unset must never be rejected"
            );
        });
        with_ort_dylib_path(Some("onnxruntime.dll"), || {
            assert_eq!(
                ort_dylib_unavailable(),
                None,
                "a bare name is ort's own search order, not ours to second-guess"
            );
        });
    }

    #[test]
    fn ort_dylib_unavailable_rejects_a_named_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("deleted-dir").join("onnxruntime.dll");
        with_ort_dylib_path(Some(missing.to_str().unwrap()), || {
            assert_eq!(
                ort_dylib_unavailable_beside(None),
                Some(missing.clone()),
                "nothing beside the binary to fall back to"
            );
        });
    }

    /// The case this machine actually hit: the value is injected by ANOTHER product's installer
    /// and names a directory that no longer exists, while our own deployment carries the runtime
    /// next to the binary. Losing the engine over someone else's stale variable is not acceptable,
    /// so the dangling value is replaced rather than obeyed.
    #[test]
    fn a_dangling_dylib_path_is_repaired_from_the_runtime_beside_the_binary() {
        let dir = tempfile::tempdir().unwrap();
        let beside = dir.path().join("onnxruntime.dll");
        std::fs::write(&beside, b"not a real dylib, just needs to exist").unwrap();
        let missing = dir.path().join("deleted-dir").join("onnxruntime.dll");

        with_ort_dylib_path(Some(missing.to_str().unwrap()), || {
            assert_eq!(
                ort_dylib_unavailable_beside(Some(beside.clone())),
                None,
                "usable after the repair, so no caller sees it as unavailable"
            );
            // `ort` reads the variable itself at lazy init, so the repair has to land THERE and
            // not merely be returned to us.
            assert_eq!(
                std::env::var("ORT_DYLIB_PATH").ok().map(PathBuf::from),
                Some(beside.clone()),
                "the variable now names the runtime we found"
            );
        });
    }

    /// A value that is merely wrong must not be overwritten when it is WORKING: repair fires only
    /// for a path that names nothing.
    #[test]
    fn an_existing_dylib_path_is_never_replaced_by_the_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let configured = dir.path().join("configured.dll");
        std::fs::write(&configured, b"exists").unwrap();
        let beside = dir.path().join("onnxruntime.dll");
        std::fs::write(&beside, b"also exists").unwrap();

        with_ort_dylib_path(Some(configured.to_str().unwrap()), || {
            assert_eq!(ort_dylib_unavailable_beside(Some(beside)), None);
            assert_eq!(
                std::env::var("ORT_DYLIB_PATH").ok().map(PathBuf::from),
                Some(configured.clone()),
                "the operator's own working choice stands"
            );
        });
    }

    #[test]
    fn ort_dylib_unavailable_accepts_an_existing_path() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("onnxruntime.dll");
        std::fs::write(&real, b"not a real dylib, just needs to exist").unwrap();
        with_ort_dylib_path(Some(real.to_str().unwrap()), || {
            assert_eq!(ort_dylib_unavailable(), None);
        });
    }

    /// The headline test: a configured-but-unloadable dylib must make `resolve_scorer` fail open
    /// (`None`) rather than ever touching `ort` — which is what aborts the process (see
    /// `ort_dylib_unavailable`'s doc comment). Runs identically regardless of which NLI engine
    /// feature (if any) is compiled in: the ort-backed arm takes the new pre-check branch; the
    /// burn/no-feature arms were already `None` here by construction (no model files in an empty
    /// tempdir), so every build config proves the same "no panic" claim.
    #[test]
    fn resolve_scorer_none_and_no_panic_when_dylib_names_a_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = base_cfg();
        cfg.scorer = Some("in_process".to_string());
        cfg.model_dir = Some(dir.path().to_path_buf());
        let missing = dir.path().join("deleted-dir").join("onnxruntime.dll");
        with_ort_dylib_path(Some(missing.to_str().unwrap()), || {
            assert!(resolve_scorer(&cfg).is_none());
        });
    }
}

#[cfg(test)]
mod reader_projection_tests {
    use super::*;
    use serde_json::json;

    // A minimal Serve outcome and an Abstain-uncalibrated outcome, built without touching decide().
    fn serve_outcome() -> GateOutcome {
        GateOutcome {
            decision: Decision::Serve,
            threshold: Some(0.8),
            reason: "grounded".into(),
            score: GateScore {
                // Exactly representable in both f32 and f64 — avoids a float-precision mismatch
                // between the f32 struct field and the f64 JSON literal in the assertion below
                // (0.9 is NOT exact in f32, so `json!(0.9)` would spuriously fail).
                grounding: 0.5,
                bucket: Bucket::Single,
                rare_total: 3,
                rare_ungrounded: 0,
                ungrounded_tokens: vec![],
            },
            nli: None,
        }
    }

    #[test]
    fn reader_reason_short_reports_unentailed() {
        let o = GateOutcome {
            decision: Decision::Abstain,
            threshold: Some(0.8),
            reason: "unentailed".into(),
            score: GateScore {
                grounding: 0.5,
                bucket: Bucket::Single,
                rare_total: 3,
                rare_ungrounded: 0,
                ungrounded_tokens: vec![],
            },
            nli: Some(0.1),
        };
        assert_eq!(reader_reason_short(&o), "unentailed");
    }

    #[test]
    fn reader_verify_json_has_exactly_four_keys_incl_score() {
        let v = reader_verify_json(&serve_outcome(), 1);
        let obj = v.as_object().unwrap();
        let mut keys: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
        keys.sort();
        assert_eq!(
            keys,
            ["decision", "reason_short", "score", "ungrounded_tokens"]
        );
        assert_eq!(v["decision"], "serve");
        assert_eq!(v["score"], json!(0.5));
        assert_eq!(v["reason_short"], "grounded");
        assert_eq!(v["ungrounded_tokens"], json!([]));
    }

    #[test]
    fn reader_uncalibrated_json_signals_uncalibrated() {
        let v = reader_uncalibrated_json();
        assert_eq!(v["reason_short"], "uncalibrated");
        // shape parity with reader_verify_json: same four keys
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        keys.sort();
        assert_eq!(
            keys,
            ["decision", "reason_short", "score", "ungrounded_tokens"]
        );
    }
}

#[cfg(test)]
mod verify_json_tests {
    use super::*;
    use crate::model::Chunk;
    use std::path::PathBuf;

    fn write_calibrated_ontology(root: &std::path::Path) {
        let g = root.join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("ontology.toml"),
            "[verify]\nenabled = true\n[verify.threshold]\nsingle = 0.8\nmulti = 0.9\n",
        )
        .unwrap();
    }

    #[test]
    fn verify_chunk_reader_reuses_index_for_multiple_citations() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("a.md"),
                "md".into(),
                String::new(),
                "first source".into(),
            ),
            Chunk::labelled(
                PathBuf::from("b.md"),
                "md".into(),
                String::new(),
                "second source".into(),
            ),
        ])
        .unwrap();

        assert!(read_chunk_text_from_index(dir.path(), &idx, "a.md#1")
            .unwrap()
            .contains("first source"));
        assert!(read_chunk_text_from_index(dir.path(), &idx, "b.md#1")
            .unwrap()
            .contains("second source"));
    }

    /// Behaviour change from the sidecar era: `verify_json` used to need a `.glossa/df` sidecar to
    /// score at all and errored outright without one. `DfTable` now answers from the tantivy index
    /// instead (`gate::df_cache::cached_df`), and a corpus that has never been `kb index`ed simply
    /// has no index to read — `cached_df` treats that as an empty table rather than an error (and
    /// does so without creating one; see `df_cache::cached_df`'s doc comment). So this no longer
    /// errors: every token in the answer is rare (df==0 on an empty table) and ungrounded, which
    /// the uncalibrated-fail-closed path turns into an `abstain`, not a `Result::Err`.
    #[test]
    fn verify_json_abstains_without_any_index_yet() {
        let dir = tempfile::tempdir().unwrap();
        write_calibrated_ontology(dir.path());
        let glossa_dir = dir.path().join(".glossa");
        let out = verify_json(&glossa_dir, "some answer", &[]).unwrap();
        assert_eq!(out["decision"], "abstain");
    }

    /// On a never-indexed corpus with no chunk_paths, an answer with no rare tokens (per an empty
    /// DF table every token counts as rare — df==0) still yields a well-formed diagnostic JSON
    /// with the expected keys, uncalibrated-fail-closed decision aside.
    #[test]
    fn verify_json_shape_has_diagnostic_keys() {
        let dir = tempfile::tempdir().unwrap();
        write_calibrated_ontology(dir.path());
        let glossa_dir = dir.path().join(".glossa");
        let out = verify_json(&glossa_dir, "", &[]).unwrap();
        for key in [
            "decision",
            "score",
            "bucket",
            "threshold",
            "rare_total",
            "rare_ungrounded",
            "ungrounded_tokens",
            "n_chunks",
        ] {
            assert!(out.get(key).is_some(), "missing key {key}: {out}");
        }
    }
}
