//! `kbx nli check`: a readiness doctor for the NLI answer-grounding verifier. `[verify.nli]`'s
//! design fails open (any missing piece silently falls back to AC-only, see
//! `glossa::gate::resolve_scorer`'s doc comment), which is exactly the problem — a deployment can
//! believe NLI is protecting it while it silently isn't. This module gathers the observable facts
//! and turns them into a single ordered verdict so that silence becomes a diagnosis.
//!
//! Split like `download.rs`: [`nli_verdict`] is a PURE function over [`NliFacts`] (unit-tested, no
//! IO); [`nli_check`] is the thin wrapper that gathers the facts (config resolution, filesystem
//! probes, an optional model load + sanity entailment) and prints the report.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use glossa::gate::config::VerifyConfig;

/// The observable facts about NLI readiness for one corpus, gathered by [`nli_check`] and judged
/// by [`nli_verdict`].
pub struct NliFacts {
    /// `[verify] mode`, normalized to `"ac"` | `"nli"` | `"combined"`.
    pub mode: String,
    /// Whether THIS kbx binary was built with the `nli` feature (`cfg!(feature = "nli")`) — not a
    /// corpus property, but a build-time fact that gates everything else.
    pub feature_built: bool,
    /// `[verify.nli] scorer` as configured (`Some("in_process")` is the only value that resolves
    /// today).
    pub scorer: Option<String>,
    /// `[verify.nli] model_dir` as configured.
    pub model_dir: Option<PathBuf>,
    /// `model_dir` exists AND contains both `model.onnx` and `tokenizer.json`.
    pub model_dir_exists: bool,
    /// `ORT_DYLIB_PATH` is set AND the path it names exists on disk.
    pub dylib_set: bool,
    /// `glossa::gate::resolve_scorer(&cfg).is_some()` — a scorer actually loaded.
    pub scorer_built: bool,
    /// Outcome of the language-agnostic lexical-identity sanity probe run against a loaded scorer
    /// (see [`Probe`]).
    pub probe: Probe,
}

/// Outcome of `nli_check`'s language-agnostic lexical-identity sanity probe: `entail(premise,
/// [identical, disjoint])` over one hard-coded pair whose "support" hypothesis is IDENTICAL to the
/// premise and whose "contra" hypothesis shares no tokens with it (NATO-phonetic tokens). `NotRun`
/// when no scorer resolved, so the probe never fired. `Errored` when the `entail()` call itself
/// returned `Err` (session, tokenizer, or output-shape failure) — this DOES block READY, since it
/// proves a loaded scorer can't actually run inference. `Ran { identity_ge_disjoint }` proves the
/// opposite: session, tokenizer, and 3-way output all work end to end. The bool inside `Ran` GATES
/// READY (see [`nli_verdict`]): a well-trained model of any language should rank the identical
/// hypothesis above the disjoint one, so a `false` is a miswired scorer (wrong entail_index, wrong
/// weights, a backend that failed mid-forward) rather than a language mismatch — and a scorer that
/// computes the wrong answer is not ready, however cleanly it loaded.
#[derive(Debug, Clone, PartialEq)]
pub enum Probe {
    NotRun,
    Errored(String),
    Ran { identity_ge_disjoint: bool },
}

/// Judge [`NliFacts`] into a `(ready, verdict_line)` pair. READY only when every gate passes, in
/// this order (the returned line names the FIRST one that fails): mode isn't `ac` -> feature `nli`
/// is built -> scorer is `"in_process"` -> `model_dir` is configured -> `model_dir` has both model
/// files -> a scorer actually loaded -> the sanity probe RAN without error -> that probe put
/// identity at or above disjoint. (`ORT_DYLIB_PATH` is NOT a gate — see the note at the
/// `scorer_built` check.) The identity-vs-disjoint comparison WAS advisory-only; it is a gate now,
/// because an acceptance check on a machine nobody can reach has nothing else to tell a scorer that
/// computes from a scorer that merely loaded. Pure — no IO, no panics; safe to call with
/// any combination of facts (including ones
/// that couldn't co-occur in practice, e.g. `probe: Probe::Ran { .. }` with `scorer_built: false`).
pub fn nli_verdict(f: &NliFacts) -> (bool, String) {
    if f.mode == "ac" {
        return (
            false,
            "not ready: mode is ac (verifier runs AC-only; set [verify] mode = \"nli\" or \
             \"combined\" to use NLI)"
                .to_string(),
        );
    }
    if !f.feature_built {
        return (
            false,
            "not ready: feature nli not built (rebuild kbx with --features nli)".to_string(),
        );
    }
    if f.scorer.as_deref() != Some("in_process") {
        return (
            false,
            format!(
                "not ready: scorer is {} (expected \"in_process\")",
                f.scorer
                    .as_deref()
                    .map(|s| format!("{s:?}"))
                    .unwrap_or_else(|| "unset".to_string())
            ),
        );
    }
    if f.model_dir.is_none() {
        return (
            false,
            "not ready: no model_dir configured ([verify.nli] model_dir)".to_string(),
        );
    }
    if !f.model_dir_exists {
        return (
            false,
            "not ready: model_dir missing model weights and/or tokenizer.json (run `kbx nli \
             download`)"
                .to_string(),
        );
    }
    // NB: `ORT_DYLIB_PATH` is NOT gated here. A `download-binaries` build links the ONNX Runtime
    // into the binary, so the scorer loads with the var unset; and a `load-dynamic` build that
    // genuinely can't find the runtime simply fails `InProcessNli::load` -> `scorer_built == false`,
    // caught below. `dylib_set` stays an INFORMATIONAL line in the printed report, never a gate.
    if !f.scorer_built {
        return (
            false,
            "not ready: scorer failed to load (ORT runtime missing? see the load-failure log line \
             above; a load-dynamic build needs ORT_DYLIB_PATH)"
                .to_string(),
        );
    }
    match &f.probe {
        // A probe that RAN but put identity BELOW disjoint is a scorer that loaded and computes
        // wrong — it used to print that as an advisory line under a READY verdict, which is the one
        // shape an acceptance check cannot act on. Measured on an Astra VM whose software Vulkan
        // device could not allocate a 350 MB buffer: the wgpu worker thread panicked, the panic did
        // not reach the main thread, and the report said `scorer = loaded` + `READY` while the
        // numbers were nonsense. `rerank check` has always failed its own inversion guard this way;
        // this is the same rule for the same kind of evidence.
        Probe::Ran {
            identity_ge_disjoint: false,
        } => (
            false,
            "not ready: sanity probe ran but identity scored BELOW disjoint — the scorer is loaded \
             and computing WRONG (miswired entail_index, wrong weights, or a backend that failed \
             mid-forward)"
                .to_string(),
        ),
        Probe::Ran { .. } => (true, "READY".to_string()),
        Probe::Errored(msg) => (
            false,
            format!("not ready: scorer loaded but inference failed: {msg}"),
        ),
        Probe::NotRun => (
            false,
            "not ready: sanity probe did not run (no scorer loaded)".to_string(),
        ),
    }
}

/// Where the amdxdna driver publishes the NPU's own facts. `fw_version` and `vbnv` (the device
/// name, e.g. `NPU Strix Halo`) both live here — measured on the prod machine, so no vendor tool
/// is needed to read them.
const NPU_SYSFS: &str = "/sys/class/accel/accel0/device";

/// The NPU firmware version, or `None` when there is no NPU (or no driver bound to one).
///
/// Reported because a stale firmware is the one failure this whole path hides best: on 1.0.0.166
/// the provider registered, the session built, the command went to the NPU and never came back —
/// and `dmesg` said nothing at all. A version in the report is what turns that day into a minute.
fn npu_firmware(sysfs_device_dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(sysfs_device_dir.join("fw_version")).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// The `ep_active` line for one requested device. Pure, so the wording is pinned by tests rather
/// than by reading a report.
///
/// `vitisai` gets its own three states because the generic ones lie about it: the VitisAI provider
/// is never in the dispatch list (see `glossa_nli`'s `compiled_gpu_name`), so a build without the
/// feature, or a registration that failed, both come out of the probe as "nothing to probe" — which
/// renders as plain CPU and is indistinguishable from a CPU-only deployment. That is exactly the
/// silence `kbx nli check` exists to break.
///
/// `registered` means the provider was appended and the session built. It is NOT proof that any
/// subgraph landed on the NPU: only ORT's own INFO line (`Actually running on NPU <n>`) says how
/// many did, and the probe cannot see it, so the label points the operator there instead of
/// claiming more than it knows.
// Unused on the `none` row, which compiles no engine and has no provider to report. Deliberately
// an allow rather than a fourth copy of the per-engine feature list: those lists are exactly how
// `nli-vitisai` came to be missing from the report in the first place.
#[allow(dead_code)]
pub(crate) fn ep_active_label(
    device: &str,
    compiled: bool,
    registered: bool,
    reason: Option<&str>,
) -> String {
    if device != "vitisai" {
        return format!("{device} (initialized)");
    }
    match (compiled, registered) {
        (false, _) => "cpu (vitisai requested but not compiled in — rebuild with --features \
                       nli-vitisai)"
            .to_string(),
        // The reason is carried IN the line, not left to "see the error above": the three failures
        // this covers — RYZEN_AI_PATH unset, a missing vaip_config.json, a cache dir that cannot be
        // used — produce no other output, so a label that points at an error nobody printed is a
        // dead end for the one person reading it.
        (true, false) => match reason {
            Some(why) => format!("cpu (vitisai requested, provider failed to register: {why})"),
            None => "cpu (vitisai requested, provider failed to register)".to_string(),
        },
        (true, true) => "vitisai (registered; ORT's \"Actually running on NPU <n>\" log line says \
                         how many subgraphs landed on the NPU)"
            .to_string(),
    }
}

/// Whether `dir` holds the model weights THIS engine needs: the burn engine loads a
/// `.safetensors` file (Plan 4), the ORT engine loads `model.onnx`. `tokenizer.json` is checked
/// separately by the caller (both engines need it).
#[cfg(any(feature = "nli-burn", feature = "nli-burn-cpu"))]
fn model_weights_present(dir: &Path) -> bool {
    if dir.join("model.safetensors").is_file() {
        return true;
    }
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.filter_map(|e| e.ok()).any(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
        })
    })
}

#[cfg(not(any(feature = "nli-burn", feature = "nli-burn-cpu")))]
fn model_weights_present(dir: &Path) -> bool {
    // Mirror `resolve_model_file`: `model.onnx`, else any lone `*.onnx` (e.g. `model.fp16.onnx`,
    // the recommended fp16 download). Checking only `model.onnx` false-negatived an fp16-only dir
    // even though the ORT engine loads it fine.
    if dir.join("model.onnx").is_file() {
        return true;
    }
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.filter_map(|e| e.ok()).any(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
        })
    })
}

/// Human label for the compiled inference engine, shown in the `check` report.
fn engine_label() -> &'static str {
    #[cfg(feature = "nli-burn")]
    {
        "burn-wgpu (vulkan)"
    }
    #[cfg(all(feature = "nli-burn-cpu", not(feature = "nli-burn")))]
    {
        "burn (ndarray/cpu)"
    }
    #[cfg(not(any(feature = "nli-burn", feature = "nli-burn-cpu")))]
    {
        "ort"
    }
}

/// `kbx nli check <path>`: resolve the corpus's `[verify.nli]` config the same way the runtime gate
/// does, gather [`NliFacts`], print a readable block, then the verdict from [`nli_verdict`].
/// Printing the diagnosis IS the deliverable — a non-ready verdict is not a process error, so this
/// always returns `Ok(())` (a resolution/IO failure while gathering facts still propagates).
/// Probe a remote NLI endpoint (`scorer = "http"`): score one generic entailing-vs-contradicting
/// hypothesis pair (NO corpus values) and report reachability. Fail-open — a transport error yields
/// an UNREACHABLE line, never a panic.
#[cfg(feature = "http-scorer")]
pub fn probe_remote_nli(
    endpoint: &str,
    entail_index: usize,
    timeout_ms: u64,
    api_key: Option<String>,
) -> String {
    use glossa::gate::nli::NliScorer;
    let n = glossa::http_scorer::client::new_ureq_nli(
        endpoint.to_string(),
        entail_index,
        timeout_ms,
        api_key,
    );
    match n.entail(
        "A man is playing a guitar on a stage.",
        &[
            "A person is playing a musical instrument.",
            "Nobody is making any music.",
        ],
    ) {
        Ok(s) if s.len() == 2 => format!(
            "remote = tei @ {endpoint} reachable (P(entail): entailing={:.2} contradicting={:.2})",
            s[0], s[1]
        ),
        Ok(s) => format!(
            "remote = tei @ {endpoint} BAD RESPONSE ({} scores, expected 2)",
            s.len()
        ),
        Err(e) => format!("remote = tei @ {endpoint} UNREACHABLE: {e}"),
    }
}

/// Flag overrides for the deployment `kbx nli check` / `kbx nli fit` report on. The corpus's
/// `[verify.nli]` supplies every default; each `Some` here replaces one piece of it.
///
/// Exists so the two `nli` commands accept what the two `rerank` ones always did. Half a pair
/// taking overrides is still a mismatched pair, just differently — and the asymmetry showed up as
/// "this command cannot probe a model dir no corpus points at", which is a real thing to want when
/// you have just downloaded one.
#[derive(Default)]
pub struct NliOverrides {
    pub model_dir: Option<PathBuf>,
    pub entail_index: Option<usize>,
    pub device: Option<String>,
    pub gpu_id: Option<i32>,
    pub gpu_mem_mb: Option<usize>,
    pub batch_tokens: Option<usize>,
    pub intra_threads: Option<usize>,
    pub endpoint: Option<String>,
    pub timeout_ms: Option<u64>,
    pub api_key: Option<String>,
}

impl NliOverrides {
    /// Fold the overrides into an already-resolved config, so the rest of the command reads one
    /// config and cannot forget a flag. `--endpoint` and `--model-dir` also decide the scorer,
    /// because asking to probe one is asking for that path rather than whatever the file says.
    fn apply(self, cfg: &mut VerifyConfig) -> Result<()> {
        // Read before the fields move: the refusal below weighs what the CLI asked for against the
        // device that actually ends up selected.
        let (cli_gpu_id, cli_gpu_mem_mb) = (self.gpu_id, self.gpu_mem_mb);
        if let Some(d) = self.model_dir {
            cfg.model_dir = Some(d);
            cfg.scorer = Some("in_process".to_string());
        }
        if let Some(i) = self.entail_index {
            cfg.entail_index = i;
        }
        if let Some(dev) = self.device {
            cfg.execution_providers = glossa::config_util::expand_device(Some(&dev));
        }
        if self.gpu_id.is_some() {
            cfg.execution_provider_device = self.gpu_id;
        }
        if self.gpu_mem_mb.is_some() {
            cfg.execution_provider_mem_limit_mb = self.gpu_mem_mb;
        }
        if self.batch_tokens.is_some() {
            cfg.batch_tokens = self.batch_tokens;
        }
        if self.intra_threads.is_some() {
            cfg.intra_threads = self.intra_threads;
        }
        if let Some(ep) = self.endpoint {
            cfg.endpoint = Some(ep);
            cfg.scorer = Some("http".to_string());
        }
        if let Some(t) = self.timeout_ms {
            cfg.timeout_ms = t;
        }
        if self.api_key.is_some() {
            cfg.api_key = self.api_key;
        }
        // Hard refusal at the CLI, where a human typed the flag. The resolver only warns and drops
        // (it is fail-open by construction), but a flag you passed and we ignored reads exactly
        // like a flag we honored — so here it is an error. Config-sourced knobs are already gone
        // by this point, so this never fires twice for the same value.
        if let Some(device) = cfg.execution_providers.first() {
            glossa::config_util::reject_device_options(device, cli_gpu_id, cli_gpu_mem_mb)?;
        }
        Ok(())
    }
}

/// `json` swaps the human report for one machine-readable object (see the `--json` branch below);
/// every fact is the same, computed the same way.
pub fn nli_check(path: Option<PathBuf>, overrides: NliOverrides, json: bool) -> Result<()> {
    let kbx_paths = crate::workspace::resolve(path);
    let glossa_dir = crate::workspace::glossa_dir(&kbx_paths.root);
    let mut cfg = VerifyConfig::resolve(&glossa_dir);
    overrides.apply(&mut cfg)?;
    let cfg = cfg;

    let mode = match cfg.mode {
        glossa::gate::VerifyMode::Ac => "ac",
        glossa::gate::VerifyMode::Nli => "nli",
        glossa::gate::VerifyMode::Combined => "combined",
    }
    .to_string();

    // Remote HTTP scorer: report endpoint reachability instead of a local model/EP probe (same
    // "make a silent fallback visible" intent as the `ep_active` line for the in-process path).
    if cfg.scorer.as_deref() == Some("http") {
        // The remote path has no local model, no weights and no execution provider to report, so
        // its object carries the three fields that do exist rather than nulls for the rest. An
        // installer keys off `scorer_configured` to know which shape it is holding.
        if json {
            let reachable = cfg.endpoint.is_some();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "command": "nli-check",
                    "ready": reachable,
                    "verdict": if reachable {
                        "remote scorer configured — see `endpoint`"
                    } else {
                        "not ready: scorer=http but no [verify.nli].endpoint is set"
                    },
                    "mode": mode,
                    "engine": engine_label(),
                    "scorer_configured": "http",
                    "endpoint": cfg.endpoint,
                }))?
            );
            return Ok(());
        }
        println!("mode           = {mode}");
        println!("scorer         = http");
        match cfg.endpoint.as_deref() {
            Some(ep) => {
                #[cfg(feature = "http-scorer")]
                println!(
                    "{}",
                    probe_remote_nli(ep, cfg.entail_index, cfg.timeout_ms, cfg.api_key.clone())
                );
                #[cfg(not(feature = "http-scorer"))]
                println!("remote = tei @ {ep} (this kbx build lacks the http-scorer client; rebuild with --features http-scorer to probe)");
            }
            None => println!("=> NOT READY: scorer=http but no [verify.nli].endpoint is set"),
        }
        return Ok(());
    }

    let model_dir_exists = cfg
        .model_dir
        .as_ref()
        .is_some_and(|d| model_weights_present(d) && d.join("tokenizer.json").is_file());

    let scorer = glossa::gate::resolve_scorer(&cfg);

    // Read the variable AFTER resolving the scorer, never before: resolving repairs a value that
    // names nothing by repointing it at the runtime beside the binary
    // (`glossa::gate::ort_dylib_unavailable`). Read first, the report says `(MISSING)` about a path
    // nothing is using while the scorer sits there loaded — an operator chasing that spends their
    // time on a problem that is already solved.
    let dylib_path = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from);
    let dylib_set = dylib_path.as_ref().is_some_and(|p| p.exists());

    let scorer_built = scorer.is_some();
    let probe = match &scorer {
        None => Probe::NotRun,
        // Language-agnostic lexical-identity smoke test: a premise entails an IDENTICAL hypothesis
        // (trivially, in any language) more than a token-disjoint one. `identity_ge_disjoint` should
        // hold for any working scorer regardless of the model's language; a `false` points at a
        // miswired scorer (e.g. a wrong entail_index that inverts the classes) or a degenerate model,
        // not a language mismatch. Uses NATO-phonetic tokens (an international, language-neutral set).
        Some(s) => match s.entail(
            "alpha bravo charlie delta",
            &["alpha bravo charlie delta", "november oscar papa quebec"],
        ) {
            Ok(scores) if scores.len() >= 2 => Probe::Ran {
                identity_ge_disjoint: scores[0] > scores[1],
            },
            // `entail()` returns one score per hypothesis (2 here); an `Ok` with fewer values
            // would mean the crate's own length contract broke — treat it like an error rather
            // than silently guess a comparison result.
            Ok(scores) => Probe::Errored(format!(
                "sanity probe returned {} score(s), expected 2",
                scores.len()
            )),
            Err(e) => Probe::Errored(e.to_string()),
        },
    };

    let facts = NliFacts {
        mode,
        // Any kb-eval feature that compiles the NLI engine counts — the GPU builds enable it via
        // `nli-cuda`/`nli-directml`/... (which route through glossa's `nli-dynamic`), NOT kb-eval's
        // own `nli`, so checking `nli` alone would misreport a GPU build as "feature not built".
        feature_built: cfg!(any(
            feature = "nli",
            feature = "nli-cpu",
            feature = "nli-cuda",
            feature = "nli-directml",
            feature = "nli-coreml",
            feature = "nli-rocm",
            feature = "nli-vitisai",
            feature = "nli-burn",
            feature = "nli-burn-cpu",
        )),
        scorer: cfg.scorer.clone(),
        model_dir: cfg.model_dir.clone(),
        model_dir_exists,
        dylib_set,
        scorer_built,
        probe,
    };

    // Captured rather than printed where it is computed: `--json` must report the same value the
    // human block shows, and the probe below is the only place that knows it. `unused_mut` because
    // a build with no engine feature never reaches the assignment.
    #[allow(unused_mut)]
    let mut ep_active: Option<String> = None;

    // GPU execution-provider probe: the serving scorer is fail-open (no `.error_on_failure()`), so a
    // CUDA/DirectML build that can't load its runtime silently runs on CPU with no signal. This
    // STRICT probe (`glossa_nli::probe_gpu_ep`) rebuilds a minimal session with `.error_on_failure()`
    // to report whether the configured GPU EP ACTUALLY initialized. Only reachable when the real ORT
    // scorer path is compiled — i.e. the features that pull in the direct `glossa-nli` dep (plain
    // `nli`/default builds don't, and are CPU-only anyway) — and only run when the model weights
    // exist to build a session from.
    #[cfg(any(
        feature = "nli-directml",
        feature = "nli-coreml",
        feature = "nli-cpu",
        feature = "nli-cuda",
        feature = "nli-rocm",
        feature = "nli-vitisai",
        feature = "nli-burn",
        feature = "nli-burn-cpu",
    ))]
    if let Some(md) = cfg.model_dir.as_ref().filter(|d| model_weights_present(d)) {
        // The probe is a SECOND entry into `ort`, and it runs after the report above has already
        // said the scorer could not load. Without this guard it touches a dangling dylib path and
        // takes the process with it: `ort`'s lazy init panics, the next touch panics where
        // unwinding is forbidden, and the abort kills the very command an operator runs to find
        // out what is wrong. (Measured: `kbx nli check` printed its whole report and then aborted.)
        ep_active = Some(if let Some(bad) = glossa::gate::ort_dylib_unavailable() {
            format!(
                "(not probed — ORT_DYLIB_PATH names {} and no ONNX Runtime sits beside the \
                 binary; probing would abort this process)",
                bad.display()
            )
        } else if cfg!(any(feature = "nli-burn", feature = "nli-burn-cpu")) {
            // An execution provider is an ORT concept; the burn engine has none, so its
            // `probe_gpu_ep` is a stub returning `Ok(None)` — which this report used to render as
            // "cpu (no GPU EP configured)" on a build whose engine was running on Vulkan. Say what
            // is true instead: the backend is chosen by the feature set, named on the engine line.
            "(n/a — the burn backend selects its own device; see `engine`)".to_string()
        } else {
            // The resolution error is KEPT, not dropped: it is the only thing that names the
            // missing variable, path or directory, and the vitisai branch below puts it in the
            // label. Dropping it left the operator with "see the error above" and no error above.
            let (vitisai, vitisai_err) = if cfg
                .execution_providers
                .first()
                .is_some_and(|p| p == "vitisai")
            {
                match glossa_nli::vitisai_opts_from_env(None, &cfg.vitisai_cache) {
                    Ok(opts) => (Some(opts), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            } else {
                (None, None)
            };
            let probed = glossa_nli::probe_gpu_ep(
                md,
                cfg.entail_index,
                &cfg.execution_providers,
                cfg.execution_provider_device,
                cfg.execution_provider_mem_limit_mb,
                vitisai.as_ref(),
            );
            // `vitisai` never reaches the generic arms honestly: it is not in the dispatch list, so
            // a build without the feature comes back as `Ok(None)` and would render as plain CPU.
            if cfg
                .execution_providers
                .first()
                .is_some_and(|p| p == "vitisai")
            {
                // Either failure can be the one that matters: the options never resolved, or the
                // provider itself refused. Whichever happened, its text goes in the line.
                let reason = vitisai_err
                    .clone()
                    .or_else(|| probed.as_ref().err().map(|e| e.to_string()));
                ep_active_label(
                    "vitisai",
                    // Asked of the crate that owns the feature, never of this one: a dependent can
                    // enable the provider without enabling its own same-named feature.
                    glossa_nli::has_vitisai(),
                    matches!(probed, Ok(Some(_))),
                    reason.as_deref(),
                )
            } else {
                match probed {
                    Ok(Some(ep)) => format!("{ep} (initialized)"),
                    Ok(None) => "cpu (no GPU EP configured)".to_string(),
                    Err(e) => {
                        // On failure the probe can't return the EP name, so label it from the
                        // requested provider list (first non-cpu entry) to match "cuda REQUESTED
                        // but FAILED".
                        let requested = cfg
                            .execution_providers
                            .iter()
                            .find(|p| p.as_str() != "cpu")
                            .map(String::as_str)
                            .unwrap_or("gpu");
                        format!("{requested} REQUESTED but FAILED to init -> running on CPU: {e}")
                    }
                }
            }
        });
    }

    // `--json`: the same facts, with field names an installer can key off. It exists because the
    // acceptance check on a customer machine has to decide, not read — and the human block's
    // wording is the only other signal (the command exits 0 even when it reports NOT READY, so the
    // exit code says nothing). Keys here are a contract: add, never rename.
    if json {
        let (ready, verdict) = nli_verdict(&facts);
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "command": "nli-check",
                "ready": ready,
                "verdict": verdict,
                "mode": facts.mode,
                "engine": engine_label(),
                "feature_built": facts.feature_built,
                "scorer_configured": facts.scorer,
                "scorer_loaded": facts.scorer_built,
                "model_dir": facts.model_dir.as_ref().map(|d| d.display().to_string()),
                "model_dir_ok": facts.model_dir_exists,
                "ort_dylib_path": dylib_path.as_ref().map(|p| p.display().to_string()),
                "ort_dylib_exists": facts.dylib_set,
                "ep_active": ep_active,
                // `null` on every machine without an NPU, which is most of them. Present because
                // the Volt installer gates acceptance on this command, and a stale NPU firmware
                // fails in a way nothing else in the report can see (see `npu_firmware`).
                "npu_firmware": npu_firmware(Path::new(NPU_SYSFS)),
                "sanity": match &facts.probe {
                    Probe::Ran { .. } => "ran",
                    Probe::Errored(_) => "errored",
                    Probe::NotRun => "skipped",
                },
                "sanity_error": match &facts.probe {
                    Probe::Errored(m) => Some(m.clone()),
                    _ => None,
                },
                "identity_ge_disjoint": match &facts.probe {
                    Probe::Ran { identity_ge_disjoint } => Some(*identity_ge_disjoint),
                    _ => None,
                },
                "batch_tokens": cfg.batch_tokens,
            }))?
        );
        return Ok(());
    }

    println!("mode           = {}", facts.mode);
    println!("engine         = {}", engine_label());
    println!(
        "feature nli    = {}",
        if facts.feature_built {
            "built"
        } else {
            "NOT built"
        }
    );
    println!(
        "scorer         = {}",
        facts.scorer.as_deref().unwrap_or("(unset)")
    );
    match &facts.model_dir {
        Some(d) => println!(
            "model_dir      = {} (exists: {})",
            d.display(),
            if facts.model_dir_exists {
                "weights + tokenizer.json present"
            } else {
                "NO — missing model weights and/or tokenizer.json"
            }
        ),
        None => println!("model_dir      = (unset)"),
    }
    if let Some(id) = cfg.execution_provider_device {
        println!("gpu_id      = {id}");
    }
    if let Some(mb) = cfg.execution_provider_mem_limit_mb {
        println!("gpu_mem_mb     = {mb} MB");
    }
    // The JSON has carried `ep_active` all along and the human block did not, which left the one
    // reader who cannot grep — a person running this on a customer machine — without the line that
    // says whether the accelerator is actually in play.
    if let Some(ep) = &ep_active {
        println!("ep_active      = {ep}");
    }
    if let Some(fw) = npu_firmware(Path::new(NPU_SYSFS)) {
        println!("npu_firmware   = {fw}");
    }
    println!(
        "ORT_DYLIB_PATH = {}",
        match &dylib_path {
            Some(p) if facts.dylib_set => format!("{} (exists)", p.display()),
            Some(p) => format!("{} (MISSING)", p.display()),
            None => "(unset)".to_string(),
        }
    );
    println!(
        "scorer         = {}",
        if facts.scorer_built {
            "loaded"
        } else {
            "not loaded"
        }
    );
    // Which thresholds are in force, and whether anyone measured them. A corpus with no
    // calibration data now gets conservative defaults instead of a silently inert NLI mode, so the
    // one thing an operator must be able to see is which of the two they have — the defaults err
    // toward abstaining, and coverage compared against a calibrated corpus is not comparable.
    if cfg.mode != glossa::gate::VerifyMode::Ac {
        let fmt_thr =
            |t: Option<f32>| t.map_or_else(|| "(unset)".to_string(), |v| format!("{v:.2}"));
        println!(
            "nli thresholds = single {} / multi {}{}",
            fmt_thr(cfg.nli_threshold_single),
            fmt_thr(cfg.nli_threshold_multi),
            if cfg.nli_thresholds_defaulted {
                " — DEFAULT, not calibrated for this corpus: run `kbx eval calibrate` once a \
                 graded run exists. Multi-hop entailment measured near chance, so a multi-hop \
                 corpus should not rely on the default."
            } else {
                " (calibrated)"
            }
        );
    }
    match &facts.probe {
        Probe::Ran {
            identity_ge_disjoint,
        } => println!(
            "sanity         = ran (identity>=disjoint: {identity_ge_disjoint})  [language-agnostic \
             lexical check; false suggests a miswired scorer (e.g. wrong entail_index), not a \
             language mismatch]"
        ),
        Probe::Errored(msg) => println!("sanity         = ERRORED: {msg}"),
        Probe::NotRun => println!("sanity         = (skipped — no scorer loaded)"),
    }

    // The budget belongs in this report for the same reason `rerank check` prints it: it is part of
    // the session's identity, so a READY verdict is only about the configuration named here. The
    // pointer at `fit` is the whole discoverability plan — the default stays at one row per batch,
    // because taking ~300 MB per engine unasked was reverted once already, and the command people
    // already run is where they learn a larger one is measurable.
    if facts.scorer.as_deref() == Some("in_process") {
        println!(
            "batch_tokens   = {}",
            cfg.batch_tokens.map_or_else(
                || "unset (one row per batch)".to_string(),
                |n| n.to_string()
            )
        );
        println!("               (`kbx nli fit` measures what a larger batch_tokens buys here)");
    }

    let (_, verdict) = nli_verdict(&facts);
    println!("=> {verdict}");
    Ok(())
}

/// `kbx nli fit` — measure what a larger batch buys for the NLI gate on this device, in the
/// deployment the corpus describes, and print the budget to configure.
///
/// Resolves `[verify.nli]` rather than taking a model dir, because the gate is a corpus-level
/// decision and the neighbour whose memory it shares (`[rerank]`) is configured there too. Refuses a
/// remote scorer and a provider that did not bind, for the reasons in `fit_refusal`.
pub fn nli_fit(
    path: Option<PathBuf>,
    overrides: NliOverrides,
    max_rows: usize,
    seq: Option<usize>,
    repeats: usize,
    tolerance: f64,
) -> Result<()> {
    let kbx_paths = crate::workspace::resolve(path);
    let glossa_dir = crate::workspace::glossa_dir(&kbx_paths.root);
    let mut cfg = VerifyConfig::resolve(&glossa_dir);
    overrides.apply(&mut cfg)?;
    let cfg = cfg;
    let rerank = glossa::retrieve::config::RerankConfig::resolve(&glossa_dir);

    // Any GPU-capable engine, which is the four ORT execution providers plus the burn engine on
    // its Vulkan backend. `nli-burn-cpu` is deliberately absent: it is the NdArray CI backend, and
    // a fit on the CPU is refused below for the same reason a CPU ORT build is.
    #[cfg(any(
        feature = "nli-directml",
        feature = "nli-coreml",
        feature = "nli-cpu",
        feature = "nli-cuda",
        feature = "nli-rocm",
        feature = "nli-vitisai",
        feature = "nli-burn",
    ))]
    {
        use crate::fit::{fit_refusal, fit_report, select, sweep, NliTarget, SweepOpts};

        let Some(model_dir) = cfg.model_dir.clone() else {
            anyhow::bail!(
                "no [verify.nli].model_dir in this corpus: run `kbx nli download` and `kbx nli set` first"
            );
        };
        // Same guard as the probe in `check`: a dangling dylib path aborts the process rather
        // than erroring, so it must never reach `ort`. Treated as "no GPU bound", which is what
        // an unprobeable runtime means for the fit.
        if let Some(bad) = glossa::gate::ort_dylib_unavailable() {
            anyhow::bail!(
                "ORT_DYLIB_PATH names {} and no ONNX Runtime sits beside the binary, so the \
                 execution provider cannot be probed; fix the runtime path before fitting",
                bad.display()
            );
        }
        // Resolved once and handed to both the probe and the load, so the fit measures the session
        // it will actually serve with.
        let vitisai = if cfg
            .execution_providers
            .first()
            .is_some_and(|p| p == "vitisai")
        {
            Some(glossa_nli::vitisai_opts_from_env(None, &cfg.vitisai_cache)?)
        } else {
            None
        };
        let ep_bound = matches!(
            glossa_nli::probe_gpu_ep(
                &model_dir,
                cfg.entail_index,
                &cfg.execution_providers,
                cfg.execution_provider_device,
                cfg.execution_provider_mem_limit_mb,
                vitisai.as_ref(),
            ),
            Ok(Some(_))
        );
        if let Some(why) = fit_refusal(cfg.scorer.as_deref(), None, ep_bound) {
            anyhow::bail!("refusing to fit: {why}");
        }
        let seq = crate::fit::effective_seq(seq, glossa_nli::harness::DEFAULT_MAX_SEQ_LEN);
        let tolerance = crate::fit::sanitize_tolerance(tolerance);
        let max_rows = max_rows.clamp(1, glossa_nli::harness::NLI_BATCH_MAX_ROWS);
        // One row per batch at load: the sweep hands each size in explicitly.
        let engine = glossa_nli::load_nli(
            &model_dir,
            cfg.entail_index,
            &cfg.execution_providers,
            cfg.execution_provider_device,
            cfg.execution_provider_mem_limit_mb,
            None,
            None,
            vitisai.as_ref(),
        )?;
        let samples = sweep(
            &NliTarget {
                engine: &engine,
                seq,
            },
            &SweepOpts {
                max_rows,
                seq,
                repeats,
                tolerance,
            },
        )?;
        let outcome = select(&samples, tolerance);
        let hint = outcome.as_ref().map(|o| {
            format!(
                "kbx nli set --model-dir {} --batch-tokens {}",
                model_dir.display(),
                crate::fit::budget_tokens(o.chosen, seq)
            )
        });
        // The reranker is the neighbour whether or not it is in process: if it is remote it takes no
        // VRAM here, which is why an unset budget and an absent engine print differently.
        let neighbour = rerank
            .enabled
            .then(|| ("reranker".to_string(), rerank.batch_tokens))
            .filter(|_| rerank.scorer.as_deref() != Some("http"));
        print!(
            "{}",
            fit_report(
                "nli gate",
                seq,
                outcome.as_ref(),
                neighbour
                    .as_ref()
                    .map(|(name, tokens)| (name.as_str(), *tokens)),
                hint.as_deref(),
                // `kbx` never applies: it prints, and `set` writes.
                false,
            )
        );
        // Part 1 added this announcement for exactly this case: a budget above what the planner can
        // spend behaves as the largest it can, so a recommendation nobody can act on gets a note
        // rather than silence.
        if let Some(o) = outcome.as_ref() {
            let tokens = crate::fit::budget_tokens(o.chosen, seq);
            if let Some(effective) = glossa_nli::harness::budget_beyond_planner(Some(tokens)) {
                println!(
                    "  note         {tokens} exceeds what the planner can spend; it behaves as {effective}"
                );
            }
        }

        Ok(())
    }
    #[cfg(not(any(
        feature = "nli-directml",
        feature = "nli-coreml",
        feature = "nli-cpu",
        feature = "nli-cuda",
        feature = "nli-rocm",
        feature = "nli-vitisai",
        feature = "nli-burn",
    )))]
    {
        let _ = (cfg, rerank, max_rows, seq, repeats, tolerance);
        anyhow::bail!(
            "this build has no GPU engine compiled in, and a fit on CPU is refused (known answer, \
             and a thermal hazard): rebuild with one of --features nli-cuda, nli-directml, \
             nli-rocm, nli-coreml, or nli-burn (Vulkan, any vendor)"
        )
    }
}

/// `kbx nli set <path> --model-dir <dir> [--scorer ...] [--entail-index N] [--mode ...]
/// [--device D] [--gpu-id N] [--gpu-mem-mb N]`: resolve the glossa dir the same way [`nli_check`]
/// does, then write
/// `[verify.nli]` into the corpus `ontology.toml` via [`write_nli_config`] and print what was
/// written + a `kbx nli check` hint. Completes the `download` -> `set` -> `check` workflow so a user
/// never hand-edits TOML. `device` is written only when given (mirrors
/// `entail_index`/`mode`/`gpu_id`'s `Option` "only if given" convention).
#[allow(clippy::too_many_arguments)]
pub fn nli_set(
    path: Option<PathBuf>,
    model_dir: PathBuf,
    scorer: String,
    entail_index: Option<usize>,
    mode: Option<String>,
    device: Option<String>,
    gpu_id: Option<i32>,
    gpu_mem_mb: Option<usize>,
    batch_tokens: Option<usize>,
) -> Result<()> {
    let kbx_paths = crate::workspace::resolve(path);
    let glossa_dir = crate::workspace::glossa_dir(&kbx_paths.root);
    write_nli_config(
        &glossa_dir,
        &model_dir,
        &scorer,
        entail_index,
        mode.as_deref(),
        device.as_deref(),
        gpu_id,
        gpu_mem_mb,
        batch_tokens,
    )?;

    let ontology_path = glossa_dir.join("ontology.toml");
    println!(
        "wrote [verify.nli] scorer = {scorer:?}, model_dir = {} -> {}",
        model_dir.display(),
        ontology_path.display()
    );
    if let Some(ei) = entail_index {
        println!("wrote [verify.nli] entail_index = {ei}");
    }
    if let Some(m) = &mode {
        println!("wrote [verify] mode = {m:?}");
    }
    if let Some(d) = &device {
        println!("wrote [verify.nli] device = {d:?}");
    }
    if let Some(id) = gpu_id {
        println!("wrote [verify.nli] gpu_id = {id}");
    }
    if let Some(mb) = gpu_mem_mb {
        println!("wrote [verify.nli] gpu_mem_mb = {mb}");
    }
    println!("run `kbx nli check` to confirm readiness.");
    Ok(())
}

/// Write `[verify.nli].{scorer,model_dir}` (+ `entail_index` when given, + `[verify].mode` when
/// given, + `device` when given, + `gpu_id` when given, + `gpu_mem_mb` when
/// given) into `<glossa_dir>/ontology.toml`, preserving every
/// other table/comment. Mirrors `calibrate::write_threshold`'s established preserve-other-keys
/// pattern: parse the existing file (or start from an empty document when absent) into a
/// `toml_edit::DocumentMut`, mutate only the keys this function owns, then write the whole
/// document back. Does NOT touch `[verify.nli.threshold]` (calibration's own keys) or any other
/// table. `device` is written as a single TOML string; `None` leaves the key untouched.
#[allow(clippy::too_many_arguments)]
pub fn write_nli_config(
    glossa_dir: &Path,
    model_dir: &Path,
    scorer: &str,
    entail_index: Option<usize>,
    mode: Option<&str>,
    device: Option<&str>,
    gpu_id: Option<i32>,
    gpu_mem_mb: Option<usize>,
    batch_tokens: Option<usize>,
) -> Result<()> {
    use toml_edit::{value, DocumentMut, Item, Table};

    let path = glossa_dir.join("ontology.toml");
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let mut doc: DocumentMut = existing
        .parse()
        .with_context(|| format!("parsing {}", path.display()))?;

    if doc.get("verify").is_none() {
        doc["verify"] = Item::Table(Table::new());
    }
    let verify = doc["verify"]
        .as_table_mut()
        .context("[verify] is not a table")?;

    if let Some(m) = mode {
        verify["mode"] = value(m);
    }

    if verify.get("nli").is_none() {
        verify["nli"] = Item::Table(Table::new());
    }
    let nli = verify["nli"]
        .as_table_mut()
        .context("[verify.nli] is not a table")?;
    nli["scorer"] = value(scorer);
    // toml_edit escapes Windows backslashes in the emitted string; this round-trips back through
    // `VerifyConfig::resolve`'s `String` -> `PathBuf` unchanged.
    nli["model_dir"] = value(model_dir.display().to_string());
    if let Some(ei) = entail_index {
        nli["entail_index"] = value(ei as i64);
    }
    if let Some(d) = device {
        nli["device"] = value(d);
    }
    if let Some(id) = gpu_id {
        nli["gpu_id"] = value(id as i64);
    }
    if let Some(mb) = gpu_mem_mb {
        nli["gpu_mem_mb"] = value(mb as i64);
    }
    // Written only when given, like every other optional key here: an unset budget means one row
    // per batch, which is the conservative default a fit exists to challenge, not to assume.
    if let Some(bt) = batch_tokens {
        nli["batch_tokens"] = value(bt as i64);
    }

    std::fs::create_dir_all(glossa_dir)?;
    std::fs::write(&path, doc.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_firmware_reads_the_driver_sysfs_entry() {
        // Measured on the prod machine: the amdxdna driver publishes
        // /sys/class/accel/accel0/device/fw_version (1.1.2.65 there) and `vbnv` beside it, so the
        // version needs no vendor tool. It is reported because a stale firmware is exactly what
        // cost a day of the spike: the NPU accepted the command and never returned, and dmesg said
        // nothing at all.
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(npu_firmware(dir.path()), None);
        std::fs::write(dir.path().join("fw_version"), b"1.1.2.65\n").unwrap();
        assert_eq!(npu_firmware(dir.path()).as_deref(), Some("1.1.2.65"));
    }

    /// The feature plumbing is three crates deep and a row can enable the provider without
    /// enabling its own same-named feature. A build that advertises the NPU and does not carry it
    /// reports a registered provider from its probe while its serving path refuses to load — which
    /// is what shipped once. This pins the two together.
    #[cfg(feature = "nli-vitisai")]
    #[test]
    fn the_row_that_enables_vitisai_really_carries_the_provider() {
        assert!(
            glossa_nli::has_vitisai(),
            "kb-eval's `nli-vitisai` must reach glossa-nli's own `nli-vitisai`"
        );
    }

    #[test]
    fn ep_active_carries_the_reason_a_registration_failed() {
        // The three failures behind this label print nothing else, so the line has to hold the
        // reason itself: RYZEN_AI_PATH unset, a missing vaip_config.json, an unusable cache dir.
        let s = ep_active_label("vitisai", true, false, Some("RYZEN_AI_PATH is not set"));
        assert!(s.contains("RYZEN_AI_PATH is not set"), "{s}");
        assert!(s.contains("failed to register"), "{s}");
    }

    #[test]
    fn ep_active_says_vitisai_is_not_compiled_in_rather_than_plain_cpu() {
        let s = ep_active_label(
            "vitisai", /*compiled=*/ false, /*registered=*/ false, None,
        );
        assert!(s.contains("vitisai"), "{s}");
        assert!(s.contains("not compiled in"), "{s}");
        assert_ne!(s, "cpu");
        assert_ne!(s, "cpu (no GPU EP configured)");
    }

    #[test]
    fn ep_active_distinguishes_a_failed_registration_from_a_live_provider() {
        let failed = ep_active_label("vitisai", true, false, None);
        assert!(failed.contains("failed to register"), "{failed}");
        assert!(failed.starts_with("cpu"), "{failed}");

        let live = ep_active_label("vitisai", true, true, None);
        assert!(live.starts_with("vitisai"), "{live}");
        // Registration is not proof that a subgraph landed on the NPU: only ORT's own INFO line
        // says how many did, so the label points there instead of overclaiming.
        assert!(live.contains("Actually running on NPU"), "{live}");
    }

    #[test]
    fn ep_active_label_leaves_other_devices_to_the_existing_wording() {
        assert_eq!(
            ep_active_label("cuda", true, true, None),
            "cuda (initialized)"
        );
    }

    #[test]
    fn cli_refuses_the_gpu_knobs_vitisai_cannot_honor() {
        // Both inputs come from the overrides themselves, so the resolved config — and therefore
        // the environment — cannot change the outcome.
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();

        let mut cfg = VerifyConfig::resolve(&g);
        let err = NliOverrides {
            device: Some("vitisai".to_string()),
            gpu_id: Some(0),
            ..Default::default()
        }
        .apply(&mut cfg)
        .unwrap_err()
        .to_string();
        assert!(err.contains("gpu_id"), "{err}");

        let mut cfg = VerifyConfig::resolve(&g);
        assert!(NliOverrides {
            device: Some("vitisai".to_string()),
            ..Default::default()
        }
        .apply(&mut cfg)
        .is_ok());
    }

    fn ready_facts() -> NliFacts {
        NliFacts {
            mode: "nli".to_string(),
            feature_built: true,
            scorer: Some("in_process".to_string()),
            model_dir: Some(PathBuf::from("/models/rubert-nli")),
            model_dir_exists: true,
            dylib_set: true,
            scorer_built: true,
            probe: Probe::Ran {
                identity_ge_disjoint: true,
            },
        }
    }

    #[test]
    fn all_good_and_probe_ran_is_ready() {
        let (ready, line) = nli_verdict(&ready_facts());
        assert!(ready);
        assert_eq!(line, "READY");
    }

    #[test]
    fn probe_ran_but_identity_below_disjoint_blocks() {
        // The shape measured on a GPU-less Astra VM: everything loaded, the probe ran, and the
        // numbers came back inverted because the wgpu worker could not allocate its buffer. This
        // used to report READY, which is the one answer an acceptance check must never get here.
        //
        // This REPLACES `probe_ran_with_false_comparison_is_still_ready`, which asserted exactly the
        // opposite and existed to keep the comparison advisory. The reversal is deliberate: that
        // reading was written before anything consumed the verdict as a decision, and a scorer that
        // computes the wrong answer is not ready however cleanly it loaded.
        let mut f = ready_facts();
        f.probe = Probe::Ran {
            identity_ge_disjoint: false,
        };
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("computing WRONG"), "line was: {line}");
    }

    #[test]
    fn mode_ac_blocks_first() {
        let mut f = ready_facts();
        f.mode = "ac".to_string();
        // Also break a later gate to prove mode is checked FIRST regardless.
        f.feature_built = false;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("mode is ac"), "line was: {line}");
    }

    #[test]
    fn combined_mode_is_accepted_like_nli() {
        let mut f = ready_facts();
        f.mode = "combined".to_string();
        let (ready, _) = nli_verdict(&f);
        assert!(ready);
    }

    #[test]
    fn feature_not_built_blocks() {
        let mut f = ready_facts();
        f.feature_built = false;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("feature nli not built"), "line was: {line}");
    }

    #[test]
    fn scorer_not_in_process_blocks() {
        let mut f = ready_facts();
        f.scorer = Some("http".to_string());
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("scorer is"), "line was: {line}");
    }

    #[test]
    fn no_model_dir_blocks() {
        let mut f = ready_facts();
        f.model_dir = None;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("no model_dir"), "line was: {line}");
    }

    #[test]
    fn model_dir_missing_files_blocks() {
        let mut f = ready_facts();
        f.model_dir_exists = false;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("model_dir missing"), "line was: {line}");
    }

    #[test]
    fn dylib_unset_does_not_block_when_scorer_loaded() {
        // A download-binaries build links the runtime in, so the scorer loads with ORT_DYLIB_PATH
        // unset. `check` must NOT report not-ready on the env var alone when the scorer actually
        // loaded and the probe ran — that was a stale load-dynamic-era assumption.
        let mut f = ready_facts();
        f.dylib_set = false;
        let (ready, line) = nli_verdict(&f);
        assert!(
            ready,
            "dylib_set=false must not block a loaded+running scorer; line: {line}"
        );
        assert_eq!(line, "READY");
    }

    #[test]
    fn scorer_failed_to_load_blocks() {
        let mut f = ready_facts();
        f.scorer_built = false;
        f.probe = Probe::NotRun;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("scorer failed to load"), "line was: {line}");
    }

    #[test]
    fn probe_errored_blocks() {
        let mut f = ready_facts();
        f.probe = Probe::Errored("onnx session returned no outputs".to_string());
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(line.contains("inference failed"), "line was: {line}");
        assert!(
            line.contains("onnx session returned no outputs"),
            "line was: {line}"
        );
    }

    #[test]
    fn probe_not_run_blocks_when_scorer_somehow_built() {
        // Synthetic combination (wouldn't occur via nli_check's own wiring, since the probe only
        // runs when a scorer loaded) — the pure function still handles it deterministically.
        let mut f = ready_facts();
        f.probe = Probe::NotRun;
        let (ready, line) = nli_verdict(&f);
        assert!(!ready);
        assert!(
            line.contains("sanity probe did not run"),
            "line was: {line}"
        );
    }

    /// `write_nli_config` round-trips model_dir/scorer/entail_index/mode into a fresh
    /// `ontology.toml` (mirrors `calibrate::write_threshold_roundtrips_into_ontology`) — and, since
    /// substring-checking the raw TOML doesn't prove the RUNTIME gate can read it back, this also
    /// resolves the written config the same way `nli_check`/the runtime gate do
    /// (`VerifyConfig::resolve`) and asserts the parsed fields match what was written.
    #[test]
    fn write_nli_config_roundtrips_into_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa"); // write_nli_config writes <glossa_dir>/ontology.toml
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            Some(2),
            Some("nli"),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("[verify.nli]"));
        assert!(o.contains("scorer = \"in_process\""));
        assert!(o.contains("model_dir"));
        assert!(o.contains("rubert-nli"));
        assert!(o.contains("entail_index = 2"));
        assert!(o.contains("mode = \"nli\""));
        // Not touched.
        assert!(!o.contains("[verify.nli.threshold]"));

        // Real round-trip: resolve through the same path the runtime gate uses.
        let cfg = VerifyConfig::resolve(&glossa);
        assert_eq!(cfg.scorer.as_deref(), Some("in_process"));
        assert_eq!(cfg.model_dir, Some(PathBuf::from("/models/rubert-nli")));
        assert_eq!(cfg.entail_index, 2);
        assert_eq!(cfg.mode, glossa::gate::VerifyMode::Nli);
    }

    /// `model_dir` written as a literal Windows path (backslashes) round-trips unchanged through
    /// `toml_edit`'s string escaping and back out through `VerifyConfig::resolve`'s `PathBuf`
    /// parsing — this is a path-string test, not a locale/Cyrillic one (kept English-only).
    #[test]
    fn write_nli_config_roundtrips_windows_path() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        let win_path = PathBuf::from(r"C:\models\rubert-nli");
        write_nli_config(
            &glossa,
            &win_path,
            "in_process",
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let cfg = VerifyConfig::resolve(&glossa);
        assert_eq!(cfg.model_dir, Some(win_path));
    }

    /// Omitting `entail_index`/`mode` writes neither key — `set` only wires what was given.
    #[test]
    fn write_nli_config_omits_unset_optional_fields() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        write_nli_config(
            &glossa,
            Path::new("/models/x"),
            "in_process",
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("scorer = \"in_process\""));
        assert!(!o.contains("entail_index"));
        assert!(!o.contains("gpu_id"));
        assert!(!o.contains("mode ="));
        assert!(!o.contains("device ="));
    }

    /// `write_nli_config` must preserve unrelated existing content in `ontology.toml`, not clobber
    /// it — same rationale as `calibrate::write_threshold_preserves_other_tables`.
    #[test]
    fn write_nli_config_preserves_other_tables() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        std::fs::create_dir_all(&glossa).unwrap();
        std::fs::write(
            glossa.join("ontology.toml"),
            "# a hand-authored comment\n[types.symptom]\nlabel = \"Symptom\"\n\
             [verify.nli.threshold]\nsingle = 0.5\nmulti = 0.6\n",
        )
        .unwrap();
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("a hand-authored comment"));
        assert!(o.contains("[types.symptom]"));
        assert!(o.contains("label = \"Symptom\""));
        // Existing calibrated NLI thresholds must survive a `set` write untouched.
        assert!(o.contains("[verify.nli.threshold]"));
        assert!(o.contains("single = 0.5"));
        assert!(o.contains("multi = 0.6"));
        // And the new keys landed alongside them.
        assert!(o.contains("scorer = \"in_process\""));
        assert!(o.contains("rubert-nli"));
    }

    /// `write_nli_config`'s `device` param writes a single `device` string under `[verify.nli]`
    /// and round-trips through `VerifyConfig::resolve` (the runtime gate's own read path), which
    /// expands `"cuda"` to `["cuda", "cpu"]` (auto-CPU fallback) — extends
    /// `write_nli_config_roundtrips_into_ontology` for the device key.
    #[test]
    fn write_nli_config_device_roundtrips_into_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            Some("cuda"),
            None,
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("device = \"cuda\""));

        let cfg = VerifyConfig::resolve(&glossa);
        assert_eq!(
            cfg.execution_providers,
            vec!["cuda".to_string(), "cpu".to_string()]
        );
    }

    /// `write_nli_config`'s `gpu_id` param writes `[verify.nli].gpu_id` and round-trips
    /// through `VerifyConfig::resolve` (the runtime gate's read path); `None` writes no key.
    #[test]
    fn write_nli_config_ep_device_roundtrips_into_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            None,
            Some(1),
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("gpu_id = 1"));

        let cfg = VerifyConfig::resolve(&glossa);
        assert_eq!(cfg.execution_provider_device, Some(1));
    }

    /// What `nli fit` recommends has to be writable, and by the same `set` that writes everything
    /// else: the key round-trips through the resolver the gate itself reads, and an unset budget
    /// writes no key at all (one row per batch stays the default).
    #[test]
    fn write_nli_config_batch_tokens_roundtrips_into_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            None,
            None,
            None,
            Some(4096),
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("batch_tokens = 4096"), "{o}");
        assert_eq!(VerifyConfig::resolve(&glossa).batch_tokens, Some(4096));

        let bare = dir.path().join("bare");
        write_nli_config(
            &bare,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(bare.join("ontology.toml")).unwrap();
        assert!(!o.contains("batch_tokens"), "unset writes no key: {o}");
    }

    /// `write_nli_config`'s `gpu_mem_mb` param writes `[verify.nli].gpu_mem_mb` and
    /// round-trips through `VerifyConfig::resolve`; `None` writes no key.
    #[test]
    fn write_nli_config_ep_mem_limit_mb_roundtrips_into_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let glossa = dir.path().join(".glossa");
        write_nli_config(
            &glossa,
            Path::new("/models/rubert-nli"),
            "in_process",
            None,
            None,
            None,
            None,
            Some(512),
            None,
        )
        .unwrap();
        let o = std::fs::read_to_string(glossa.join("ontology.toml")).unwrap();
        assert!(o.contains("gpu_mem_mb = 512"));

        let cfg = VerifyConfig::resolve(&glossa);
        assert_eq!(cfg.execution_provider_mem_limit_mb, Some(512));
    }
}
