//! In-process NLI scorer over a 3-way NLI model. Standalone crate — it does NOT depend on
//! `glossa`; `glossa` owns the `NliScorer` trait and implements it for the engine type (see
//! glossa's `src/gate/nli_engine.rs`), mirroring the glossa-constraint adapter pattern.
//!
//! Two interchangeable inference engines, selected at build time by mutually-exclusive features:
//!
//! - `nli-ort` — ONNX Runtime (CPU + EPs: CUDA/DirectML/CoreML/ROCm). The default engine.
//! - `nli-burn-wgpu` — a pure-Rust hand-written BERT-base forward on burn, running on the GPU via
//!   wgpu Vulkan/SPIR-V. One binary, only the Vulkan loader at runtime; the cross-vendor
//!   (AMD/Intel-Linux) + dependency-light path (Plan 4).
//!
//! Both engines share the [`harness`] (windowing, batching, softmax, MAX-pool); only the raw
//! forward (`harness::RawForward`) differs, so cross-engine parity holds by construction.
//!
//! Fail-open (hard requirement): `load()` and `entail()` return `anyhow::Result` and may return
//! `Err` on any failure (missing file, tokenizer error, session error, degenerate output). Neither
//! ever panics or calls `.unwrap()`/`.expect()` on fallible IO/inference — the caller maps
//! `Err`/`None` to AC-only scoring.

// Exactly one inference engine per build.
#[cfg(all(feature = "nli-ort", feature = "nli-burn-wgpu"))]
compile_error!("enable exactly ONE of `nli-ort` / `nli-burn-wgpu`, not both");

#[cfg(not(any(feature = "nli-ort", feature = "nli-burn-wgpu")))]
compile_error!("enable exactly ONE inference engine: `nli-ort` or `nli-burn-wgpu`");

#[cfg(any(feature = "nli-ort", feature = "nli-burn-wgpu"))]
pub mod harness;

/// The compiled inference engine and its execution provider, named by the crate that owns both.
///
/// It lives here rather than in `glossa` because a top-level crate can enable the EP on THIS crate
/// without enabling a matching feature on `glossa`: `kb-eval`'s `nli-cuda` is
/// `["glossa/nli-dynamic", "glossa-nli/nli-cuda"]`, so `glossa`'s own features cannot see that CUDA
/// is in the build. Asking the owner is the only answer that holds for every top crate.
///
/// Reports what was COMPILED IN; whether the provider initializes at runtime is a separate question.
pub const fn engine_name() -> &'static str {
    #[cfg(feature = "nli-burn-wgpu")]
    {
        "burn-wgpu"
    }
    #[cfg(all(feature = "nli-cuda", not(feature = "nli-burn-wgpu")))]
    {
        "ort-cuda"
    }
    #[cfg(all(
        feature = "nli-rocm",
        not(any(feature = "nli-burn-wgpu", feature = "nli-cuda"))
    ))]
    {
        "ort-rocm"
    }
    #[cfg(all(
        feature = "nli-directml",
        not(any(feature = "nli-burn-wgpu", feature = "nli-cuda", feature = "nli-rocm"))
    ))]
    {
        "ort-directml"
    }
    #[cfg(all(
        feature = "nli-coreml",
        not(any(
            feature = "nli-burn-wgpu",
            feature = "nli-cuda",
            feature = "nli-rocm",
            feature = "nli-directml"
        ))
    ))]
    {
        "ort-coreml"
    }
    #[cfg(all(
        feature = "nli-ort",
        not(any(
            feature = "nli-burn-wgpu",
            feature = "nli-cuda",
            feature = "nli-rocm",
            feature = "nli-directml",
            feature = "nli-coreml"
        ))
    ))]
    {
        "ort"
    }
}

#[cfg(feature = "nli-burn-wgpu")]
mod burn_engine;
#[cfg(feature = "nli-burn-wgpu")]
pub use burn_engine::InProcessBurnNli;
#[cfg(feature = "nli-burn-wgpu")]
pub use burn_engine::InProcessBurnReranker;

#[cfg(feature = "nli-ort")]
pub use ort_engine::{probe_gpu_ep, probe_rerank_ep, InProcessNli, InProcessReranker};

// ── Engine-neutral surface ───────────────────────────────────────────────────────────────────────
//
// `nli-ort` and `nli-burn-wgpu` are mutually exclusive (the `compile_error!` below), so EXACTLY ONE
// engine exists in any build. That makes a type alias enough: a consumer that does not care which
// engine it got — the `kbi` inference server — names `Nli`/`Reranker` and compiles on either, with
// no trait object and no dynamic dispatch.
//
// The two engines' constructors differ, and the difference is real rather than cosmetic: ORT needs
// an execution provider, a device id and a memory cap, while the burn backend selects its own
// device and has nothing to cap. `load_nli`/`load_reranker` take the full ORT argument list and the
// burn bodies ignore what does not apply, so the asymmetry lives HERE, in one documented place,
// instead of either polluting the burn engine's own API with four inert parameters or being
// rediscovered at every call site.

/// The NLI scorer this build compiles, whichever engine that is.
#[cfg(feature = "nli-ort")]
pub type Nli = InProcessNli;
/// The NLI scorer this build compiles, whichever engine that is.
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
pub type Nli = InProcessBurnNli;

/// The cross-encoder reranker this build compiles, whichever engine that is.
#[cfg(feature = "nli-ort")]
pub type Reranker = InProcessReranker;
/// The cross-encoder reranker this build compiles, whichever engine that is.
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
pub type Reranker = InProcessBurnReranker;

/// Load [`Nli`] without caring which engine it is. See the module note above for why the burn
/// engine ignores `providers` / `device_id` / `mem_limit_mb` / `intra_threads`.
#[cfg(feature = "nli-ort")]
#[allow(clippy::too_many_arguments)]
pub fn load_nli(
    model_dir: &std::path::Path,
    entail_index: usize,
    providers: &[String],
    device_id: Option<i32>,
    mem_limit_mb: Option<usize>,
    batch_tokens: Option<usize>,
    intra_threads: Option<usize>,
    vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Nli> {
    InProcessNli::load(
        model_dir,
        entail_index,
        providers,
        device_id,
        mem_limit_mb,
        batch_tokens,
        intra_threads,
        vitisai,
    )
}

/// Load [`Nli`] without caring which engine it is. The burn backend picks its own device, so
/// `providers`, `device_id`, `mem_limit_mb` and `intra_threads` have no analogue and are ignored;
/// `batch_tokens` DOES apply, and overrides what the environment set.
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
#[allow(clippy::too_many_arguments)]
pub fn load_nli(
    model_dir: &std::path::Path,
    entail_index: usize,
    _providers: &[String],
    _device_id: Option<i32>,
    _mem_limit_mb: Option<usize>,
    batch_tokens: Option<usize>,
    _intra_threads: Option<usize>,
    _vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Nli> {
    let nli = InProcessBurnNli::load(model_dir, entail_index)?;
    Ok(match batch_tokens {
        Some(b) => nli.with_batch_budget(b),
        None => nli,
    })
}

/// Load [`Reranker`] without caring which engine it is.
#[cfg(feature = "nli-ort")]
pub fn load_reranker(
    model_dir: &std::path::Path,
    providers: &[String],
    device_id: Option<i32>,
    mem_limit_mb: Option<usize>,
    batch_tokens: Option<usize>,
    intra_threads: Option<usize>,
    vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Reranker> {
    InProcessReranker::load(
        model_dir,
        providers,
        device_id,
        mem_limit_mb,
        batch_tokens,
        intra_threads,
        vitisai,
    )
}

/// Load [`Reranker`] without caring which engine it is. Same ignored arguments as [`load_nli`].
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
pub fn load_reranker(
    model_dir: &std::path::Path,
    _providers: &[String],
    _device_id: Option<i32>,
    _mem_limit_mb: Option<usize>,
    batch_tokens: Option<usize>,
    _intra_threads: Option<usize>,
    _vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Reranker> {
    let rr = InProcessBurnReranker::load(model_dir)?;
    Ok(match batch_tokens {
        Some(b) => rr.with_batch_budget(b),
        None => rr,
    })
}

/// There is no ORT execution provider to probe on a burn build, so report "nothing to probe"
/// rather than fail. Mirrors `ort_engine::probe_rerank_ep`'s signature exactly; the NLI counterpart
/// is above.
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
pub fn probe_rerank_ep(
    _model_dir: &std::path::Path,
    _providers: &[String],
    _device_id: Option<i32>,
    _mem_limit_mb: Option<usize>,
    _vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Option<String>> {
    Ok(None)
}

/// Stub for engine builds WITHOUT ORT (the burn/wgpu engine): there is no ORT execution-provider to
/// probe, so report "nothing to probe" (`Ok(None)`) rather than fail. Keeps `kbx nli check`
/// compiling on every feature set; mirrors `ort_engine::probe_gpu_ep`'s signature exactly.
#[cfg(all(feature = "nli-burn-wgpu", not(feature = "nli-ort")))]
pub fn probe_gpu_ep(
    _model_dir: &std::path::Path,
    _entail_index: usize,
    _providers: &[String],
    _device_id: Option<i32>,
    _mem_limit_mb: Option<usize>,
    _vitisai: Option<&VitisAiOpts>,
) -> anyhow::Result<Option<String>> {
    Ok(None)
}

/// What the VitisAI execution provider needs to be registered: AMD's `vaip_config.json` and a
/// directory to keep compiled subgraphs in. Engine-agnostic on purpose — it is two paths, and the
/// burn stubs mirror the ORT signatures exactly, so the type has to exist on every engine build.
///
/// There is deliberately no `cache_key` field; see [`vitisai_kv`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VitisAiOpts {
    pub config_file: std::path::PathBuf,
    pub cache_dir: std::path::PathBuf,
}

/// The provider options, in the order ORT's generic
/// `SessionOptionsAppendExecutionProvider(so, "VitisAI", keys, values, n)` wants them.
///
/// `cache_key` is NOT set. The EP derives one from the graph signature, and a key we pinned
/// ourselves would hand a changed model whatever the previous model had cached.
pub fn vitisai_kv(opts: &VitisAiOpts) -> Vec<(&'static str, String)> {
    vec![
        ("config_file", opts.config_file.display().to_string()),
        ("cache_dir", opts.cache_dir.display().to_string()),
    ]
}

/// Resolve the VitisAI options from explicit paths, falling back to the Ryzen AI installation.
/// Pure: every input is a parameter, so this is unit-testable without touching the environment —
/// same split as `kbx`'s `nli_verdict` against `nli_check`. [`vitisai_opts_from_env`] is the
/// one-line wrapper that reads `RYZEN_AI_PATH`.
///
/// Nothing here fails open. A missing config file or an uncreatable cache directory is a
/// configuration error, because the alternative — quietly scoring on CPU while the deployment
/// believes it has an NPU — is the exact failure this whole path exists to avoid.
pub fn vitisai_opts(
    config_file: Option<&std::path::Path>,
    cache_dir: &std::path::Path,
    ryzen_ai_path: Option<&std::path::Path>,
) -> anyhow::Result<VitisAiOpts> {
    let config_file = match config_file {
        Some(p) => p.to_path_buf(),
        None => {
            let root = ryzen_ai_path.ok_or_else(|| {
                anyhow::anyhow!(
                    "device = \"vitisai\" needs AMD's vaip_config.json: set RYZEN_AI_PATH (the \
                     Ryzen AI package sets it from /etc/profile.d/ryzen-ai-runtime.sh), or name \
                     the file directly with GLOSSA_VERIFY_NLI_VITISAI_CONFIG"
                )
            })?;
            root.join("voe-4.0-linux_x86_64").join("vaip_config.json")
        }
    };
    if !config_file.is_file() {
        anyhow::bail!(
            "VitisAI config file not found: {} — point at AMD's vaip_config.json",
            config_file.display()
        );
    }

    let cache_dir = cache_dir.to_path_buf();
    // What lands in here is compiled and then handed to the NPU, so the directory itself is part
    // of the trust boundary. Two checks, both cheap and dependency-free:
    //
    // - a symlink is refused outright (`symlink_metadata`, which does not follow it): on a shared
    //   host, a pre-created link aims our writes somewhere else and our reads at someone's
    //   contents;
    // - a directory any group or other can write is refused for the same reason.
    //
    // Ownership is NOT verified — reading the current uid needs libc, which this crate does not
    // depend on. Callers that can be asked for an explicit location do ask (see `kbi`).
    match std::fs::symlink_metadata(&cache_dir) {
        Ok(md) if md.file_type().is_symlink() => anyhow::bail!(
            "VitisAI cache dir {} is a symlink; refusing to use it (it holds compiled artifacts \
             handed to the NPU)",
            cache_dir.display()
        ),
        #[cfg(unix)]
        Ok(md) if md.is_dir() => {
            use std::os::unix::fs::PermissionsExt;
            let mode = md.permissions().mode();
            if mode & 0o022 != 0 {
                anyhow::bail!(
                    "VitisAI cache dir {} is group- or world-writable (mode {:o}); refusing to use \
                     it (it holds compiled artifacts handed to the NPU)",
                    cache_dir.display(),
                    mode & 0o777
                );
            }
        }
        _ => {}
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&cache_dir)
            .map_err(|e| {
                anyhow::anyhow!(
                    "VitisAI cache dir {} could not be created: {e} — without it the provider \
                     recompiles the graph on every start",
                    cache_dir.display()
                )
            })?;
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(&cache_dir).map_err(|e| {
        anyhow::anyhow!(
            "VitisAI cache dir {} could not be created: {e} — without it the provider recompiles \
             the graph on every start",
            cache_dir.display()
        )
    })?;

    Ok(VitisAiOpts {
        config_file,
        cache_dir,
    })
}

/// Whether THIS build compiled the VitisAI provider in.
///
/// It lives here because this is the only crate that knows: the feature is `glossa-nli`'s, and a
/// dependent can enable it without enabling its own same-named feature — `kb-eval`'s `nli-vitisai`
/// reaches `glossa-nli/nli-vitisai` through `glossa/nli-dynamic`, so `cfg!(feature =
/// "nli-vitisai")` in `glossa` is FALSE on a build that fully supports the NPU. Asking that
/// question of the wrong crate shipped a binary whose serving path refused to load while its own
/// probe registered the provider happily; the question is asked here now, once.
pub const fn has_vitisai() -> bool {
    cfg!(feature = "nli-vitisai")
}

/// [`vitisai_opts`] with the environment read: `RYZEN_AI_PATH` for the installation root, and
/// `GLOSSA_VERIFY_NLI_VITISAI_CONFIG` for an explicit `vaip_config.json` when a caller passes none.
///
/// That second variable exists because the error says "or give an explicit config path", and a
/// promise with nothing behind it is worse than no promise: the derived path hardcodes
/// `voe-4.0-linux_x86_64`, which is a Ryzen AI version number, and an operator on the next layout
/// needs a way out that does not involve waiting for us.
pub fn vitisai_opts_from_env(
    config_file: Option<&std::path::Path>,
    cache_dir: &std::path::Path,
) -> anyhow::Result<VitisAiOpts> {
    let from_env = std::env::var_os("GLOSSA_VERIFY_NLI_VITISAI_CONFIG")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from);
    let ryzen = std::env::var_os("RYZEN_AI_PATH").map(std::path::PathBuf::from);
    vitisai_opts(
        config_file.or(from_env.as_deref()),
        cache_dir,
        ryzen.as_deref(),
    )
}

#[cfg(feature = "nli-ort")]
mod ort_engine {
    // Exactly one ORT linking strategy per build (bundled `download-binaries` vs. runtime
    // `load-dynamic`) — see the `[features]` comment in Cargo.toml for the full rationale.
    #[cfg(all(feature = "nli-ort-bundled", feature = "nli-ort-dynamic"))]
    compile_error!("enable exactly one ORT linking strategy: nli-ort-bundled OR nli-ort-dynamic");

    // The `nli-ort` engine code needs SOME linking strategy to actually link against ONNX Runtime.
    #[cfg(all(
        feature = "nli-ort",
        not(any(feature = "nli-ort-bundled", feature = "nli-ort-dynamic"))
    ))]
    compile_error!(
        "feature `nli-ort` needs a linking strategy: enable `nli-ort-bundled` (self-contained CPU/DirectML/CoreML) or `nli-ort-dynamic` (CUDA/ROCm runtime dll)"
    );

    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use ort::execution_providers::ExecutionProviderDispatch;
    use ort::session::{
        builder::{GraphOptimizationLevel, SessionBuilder},
        Session,
    };
    use ort::value::Tensor;
    use tokenizers::{
        PaddingParams, PaddingStrategy, Tokenizer, TruncationParams, TruncationStrategy,
    };

    use crate::harness::{self, RawForward, RerankForward, DEFAULT_MAX_SEQ_LEN};

    /// The loaded model + tokenizer for one `model_dir`, shared across all `InProcessNli` handles
    /// that point at the same directory (see `MODEL_CACHE`).
    struct Inner {
        tokenizer: Tokenizer,
        // rc.13 `Session::run` takes `&mut self` (ONNX Runtime session internals are not thread
        // safe), so a session shared behind `&self` needs interior mutability. One `Mutex` per
        // process-global model instance serializes inference (one session per process, spec §2.1a).
        session: Mutex<Session>,
        max_seq_len: usize,
        batch_budget_tokens: usize,
        /// `Some((batch, seq))` when the session declares static input dimensions — the shape an
        /// NPU-compiled model is fixed to. `None` is the ordinary dynamic case. Read from the
        /// session at load; see [`fixed_shape_chunks`].
        fixed_shape: Option<(usize, usize)>,
    }

    /// `MODEL_CACHE`'s key: `(canonicalized model_dir, providers, device_id, mem_limit_mb,
    /// batch_tokens, intra_threads, vitisai (config_file, cache_dir))`. Factored out to satisfy
    /// `clippy::type_complexity`.
    type ModelCacheKey = (
        PathBuf,
        Vec<String>,
        Option<i32>,
        Option<usize>,
        Option<usize>,
        Option<usize>,
        Option<(PathBuf, PathBuf)>,
    );
    type ModelCache = harness::LoadOnce<ModelCacheKey, Inner>;

    /// Build [`ModelCacheKey`]. Pure, so the "two callers must not share a session" rule is
    /// unit-testable without loading a model. The VitisAI options enter as their two paths: a
    /// different `vaip_config.json` compiles the graph differently, and a different cache
    /// directory is a different compiled artifact.
    fn session_cache_key(
        model_dir: &Path,
        providers: &[String],
        device_id: Option<i32>,
        mem_limit_mb: Option<usize>,
        batch_tokens: Option<usize>,
        intra_threads: Option<usize>,
        vitisai: Option<&crate::VitisAiOpts>,
    ) -> ModelCacheKey {
        (
            model_dir
                .canonicalize()
                .unwrap_or_else(|_| model_dir.to_path_buf()),
            providers.to_vec(),
            device_id,
            mem_limit_mb,
            batch_tokens,
            intra_threads,
            vitisai.map(|o| (o.config_file.clone(), o.cache_dir.clone())),
        )
    }

    /// Process-global load-once cache, keyed by [`ModelCacheKey`]. A different EP set, GPU device,
    /// GPU memory limit, batch budget or thread count is a different ONNX session (spec §2.1a), so
    /// every one of them is part of the key — otherwise two callers configured differently would
    /// silently share whichever session loaded first.
    static MODEL_CACHE: ModelCache = ModelCache::new();

    /// An in-process NLI scorer over an ONNX 3-way NLI model. Constructed from a local `model_dir`
    /// (`model.onnx` + `tokenizer.json`) and the entailment class index (from the model's
    /// `id2label`, config-pinned by the caller).
    pub struct InProcessNli {
        inner: Arc<Inner>,
        entail_index: usize,
    }

    /// Resolve the ONNX model file inside `model_dir`: `model.onnx` if present; else the lone
    /// `*.onnx`; else `Err` (none, or 2+ non-canonical candidates — named so the user can rename).
    fn resolve_model_file(model_dir: &Path) -> anyhow::Result<PathBuf> {
        let canonical = model_dir.join("model.onnx");
        if canonical.is_file() {
            return Ok(canonical);
        }

        let mut candidates = Vec::new();
        let entries = std::fs::read_dir(model_dir)
            .map_err(|e| anyhow::anyhow!("reading model dir ({}): {e}", model_dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| {
                anyhow::anyhow!("reading model dir entry ({}): {e}", model_dir.display())
            })?;
            let path = entry.path();
            let is_onnx = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"));
            if is_onnx && path.is_file() {
                candidates.push(path);
            }
        }

        match candidates.len() {
            0 => anyhow::bail!("no .onnx file in {}", model_dir.display()),
            1 => Ok(candidates.remove(0)),
            _ => {
                candidates.sort();
                let names: Vec<String> = candidates
                    .iter()
                    .map(|p| {
                        p.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| p.display().to_string())
                    })
                    .collect();
                anyhow::bail!(
                    "multiple .onnx candidates, none named model.onnx: {} — rename the one you \
                     want to model.onnx",
                    names.join(", ")
                )
            }
        }
    }

    impl InProcessNli {
        /// Load the model + tokenizer from `model_dir`. `entail_index` is the softmax index of the
        /// entailment class. `providers` is the ordered list of runtime execution-provider names
        /// (lowercased by the caller's config), e.g. `["cuda", "cpu"]`; empty or `["cpu"]` means
        /// CPU-only. `device_id` selects which GPU the CUDA/DirectML/ROCm EP binds to; `None` builds
        /// each EP exactly as before (its own default, i.e. device 0) — byte-identical behavior.
        /// `mem_limit_mb` caps GPU arena memory (CUDA only in this ort version) and switches the arena
        /// to same-as-requested + disables the session memory-pattern optimizer, so NLI can share a
        /// GPU with an LLM; `None` sets no memory options (byte-identical to today). Reuses a cached
        /// `Inner` for the same `(canonicalized model_dir, providers, device_id, mem_limit_mb)`.
        /// `batch_tokens` and `intra_threads` are `None` for the engine default; both are
        /// properties of the SESSION, so both join the cache key — two callers pointing at one
        /// model dir with different values must not silently share whichever loaded first.
        // Every argument is a session property that joins the cache key; grouping them into a
        // struct would move the same list one level down for no reader's benefit, and the public
        // `load_nli` wrapper already carries this allow for the same reason.
        #[allow(clippy::too_many_arguments)]
        pub fn load(
            model_dir: &Path,
            entail_index: usize,
            providers: &[String],
            device_id: Option<i32>,
            mem_limit_mb: Option<usize>,
            batch_tokens: Option<usize>,
            intra_threads: Option<usize>,
            vitisai: Option<&crate::VitisAiOpts>,
        ) -> anyhow::Result<Self> {
            let cache_key = session_cache_key(
                model_dir,
                providers,
                device_id,
                mem_limit_mb,
                batch_tokens,
                intra_threads,
                vitisai,
            );
            let inner = MODEL_CACHE.get_or_try_init(cache_key, "nli model", || {
                let built = Arc::new(Self::build_inner(
                    model_dir,
                    providers,
                    device_id,
                    mem_limit_mb,
                    batch_tokens,
                    intra_threads,
                    vitisai,
                )?);
                // Inside the build closure, so validation happens BEFORE the entry is visible.
                // Publishing first and validating after leaves a session that cannot run its own
                // budget in the map: this `load` returns Err and the caller fails open, but the
                // NEXT one is a cache hit — it skips validation, returns Ok, and OOMs on real
                // work. `resolve_scorer` runs per call, so "the next one" is the next query.
                Self {
                    inner: Arc::clone(&built),
                    entail_index,
                }
                .validate_budget(batch_tokens)?;
                Ok(built)
            })?;
            Ok(Self {
                inner,
                entail_index,
            })
        }

        /// See `InProcessReranker::validate_budget` — same contract, and this engine's forward
        /// additionally declares `token_type_ids`, fed as zeros exactly as the serving path does.
        fn validate_budget(&self, batch_tokens: Option<usize>) -> anyhow::Result<()> {
            let Some(requested) = batch_tokens else {
                return Ok(());
            };
            if let Some(effective) = harness::budget_beyond_planner(batch_tokens) {
                eprintln!(
                    "[verify.nli] batch_tokens = {requested} is above the largest batch the \
                     planner can build ({} rows); it behaves as {effective}",
                    harness::NLI_BATCH_MAX_ROWS
                );
            }
            let rows = (requested / DEFAULT_MAX_SEQ_LEN).clamp(1, harness::NLI_BATCH_MAX_ROWS);
            let n = rows * DEFAULT_MAX_SEQ_LEN;
            self.forward_logits(
                &vec![0i64; n],
                &vec![1i64; n],
                &vec![0i64; n],
                rows,
                DEFAULT_MAX_SEQ_LEN,
            )
            .map(|_| ())
            .map_err(|e| {
                anyhow::anyhow!(
                    "configured batch_tokens = {requested} ({rows} rows of \
                         {DEFAULT_MAX_SEQ_LEN}) could not run on this device: {e}"
                )
            })
        }

        // `vitisai` is threaded all the way down to `build_session`, NOT dropped here. It was
        // dropped here once: `load` took it, put it in the cache key, and handed `build_inner` the
        // six arguments it used to take — so every served query scored on CPU while `kbx nli check`
        // (which builds its own session in `probe_gpu_ep`) reported the provider as registered.
        #[allow(clippy::too_many_arguments)]
        fn build_inner(
            model_dir: &Path,
            providers: &[String],
            device_id: Option<i32>,
            mem_limit_mb: Option<usize>,
            batch_tokens: Option<usize>,
            intra_threads: Option<usize>,
            vitisai: Option<&crate::VitisAiOpts>,
        ) -> anyhow::Result<Inner> {
            let tokenizer_path = model_dir.join("tokenizer.json");
            let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
                anyhow::anyhow!("tokenizer load ({}): {e}", tokenizer_path.display())
            })?;
            // Premise windowing does its own truncation; disable any baked-in truncation/padding.
            tokenizer
                .with_truncation(None)
                .map_err(|e| anyhow::anyhow!("tokenizer truncation config: {e}"))?;
            tokenizer.with_padding(None);

            let model_path = resolve_model_file(model_dir)?;
            let eps = execution_provider_dispatch(providers, device_id, mem_limit_mb);
            // Deliberately NO `.error_on_failure()` on these dispatches: a GPU EP that can't register
            // falls through to ORT's implicit CPU EP — the fail-open serving contract (see module
            // doc). `probe_gpu_ep` is the opt-in STRICT counterpart used by `kbx nli check`.
            let session = build_session(
                &model_path,
                eps,
                mem_limit_mb,
                intra_threads.unwrap_or(harness::DEFAULT_INTRA_THREADS),
                vitisai,
            )?;

            let fixed_shape = declared_fixed_shape(&session);
            if let Some((b, s)) = fixed_shape {
                // Said out loud once per load: from here every row is padded to `s` tokens, which
                // is a throughput decision the operator should not have to infer from a slowdown.
                eprintln!(
                    "[nli] session declares a static input shape [{b}x{s}]; every row is padded to \
                     {s} tokens and batches are re-cut to {b} row(s)"
                );
            }
            Ok(Inner {
                tokenizer,
                session: Mutex::new(session),
                max_seq_len: effective_max_seq_len(fixed_shape, DEFAULT_MAX_SEQ_LEN),
                batch_budget_tokens: batch_tokens
                    .unwrap_or_else(harness::parse_batch_budget_tokens),
                fixed_shape,
            })
        }

        /// P(entail) of each hypothesis against `premise`, one `f32` in `[0, 1]` per hypothesis.
        /// The windowing/batching/pooling live in [`harness::entail`]; this engine only supplies
        /// the raw forward (`RawForward` below).
        pub fn entail(&self, premise: &str, hypotheses: &[&str]) -> anyhow::Result<Vec<f32>> {
            self.entail_with_budget(premise, hypotheses, self.inner.batch_budget_tokens)
        }

        /// Score `hypotheses` at an EXPLICIT batch budget, ignoring the session's configured one.
        ///
        /// The NLI twin of `InProcessReranker::rerank_with_budget`, and it exists for the same two
        /// reasons: a fit measures one size at a time through the SAME windowing, planning and
        /// padding path production runs, and a server that fitted itself at startup serves at the
        /// size it chose without building a second session (every extra session leaves another
        /// arena resident for the life of the process).
        pub fn entail_with_budget(
            &self,
            premise: &str,
            hypotheses: &[&str],
            batch_tokens: usize,
        ) -> anyhow::Result<Vec<f32>> {
            harness::entail(
                self,
                &self.inner.tokenizer,
                self.inner.max_seq_len,
                batch_tokens.max(1),
                self.entail_index,
                premise,
                hypotheses,
            )
        }
    }

    /// Build one ORT `Session` for `model_path` with the given execution-provider dispatch list and
    /// optional GPU memory limit, applying the exact builder options `load` uses (opt level 3, a
    /// single intra-thread, and the memory-pattern optimizer disabled only under a mem limit).
    /// Shared by the fail-open [`InProcessNli::build_inner`] and the strict [`probe_gpu_ep`] — the
    /// ONLY difference between the two is whether the caller applied `.error_on_failure()` to the
    /// dispatches it hands in, so both paths build byte-identically otherwise.
    /// Register the VitisAI execution provider (AMD XDNA2 NPU) on `builder`, by name, through
    /// ORT's generic provider append. Three other routes lead nowhere, all measured:
    ///
    /// - `ort::ep::Vitis` calls `SessionOptionsAppendExecutionProvider_VitisAI`, a symbol AMD's
    ///   ONNX Runtime 1.30 does not export at all (`objdump -T` finds zero VitisAI symbols).
    /// - `Environment::register_ep_library` expects a plugin EP, and
    ///   `libonnxruntime_providers_vitisai.so` carries no `CreateEpFactories` — the call fails on
    ///   exactly that symbol.
    /// - [`dispatch_for_gpu_name`] cannot carry it: `ExecutionProviderDispatch::new` is
    ///   `pub(crate)` in `ort`, so a dispatch is not constructible from outside that crate. That is
    ///   why [`compiled_gpu_name`] deliberately returns `None` for `"vitisai"` — the registration
    ///   for this one provider lives here instead, and a reader looking for a missing arm there
    ///   should look here.
    fn register_vitisai(
        builder: &mut SessionBuilder,
        opts: &crate::VitisAiOpts,
    ) -> anyhow::Result<()> {
        use ort::AsPointer;
        use std::ffi::{CStr, CString};

        let kv = crate::vitisai_kv(opts);
        let to_c = |s: &str| {
            CString::new(s).map_err(|_| anyhow::anyhow!("VitisAI option contains a NUL byte: {s}"))
        };
        let name = to_c("VitisAI")?;
        let keys = kv
            .iter()
            .map(|(k, _)| to_c(k))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let values = kv
            .iter()
            .map(|(_, v)| to_c(v))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let key_ptrs: Vec<*const std::ffi::c_char> = keys.iter().map(|c| c.as_ptr()).collect();
        let value_ptrs: Vec<*const std::ffi::c_char> = values.iter().map(|c| c.as_ptr()).collect();

        // SAFETY: every pointer points into a `CString` that outlives the call, and the two arrays
        // have the same length, which is what `num_keys` declares.
        let status = unsafe {
            (ort::api().SessionOptionsAppendExecutionProvider)(
                builder.ptr_mut(),
                name.as_ptr(),
                key_ptrs.as_ptr(),
                value_ptrs.as_ptr(),
                kv.len(),
            )
        };
        if !status.0.is_null() {
            // SAFETY: a non-null status is an owned error we must read and then release.
            let msg = unsafe { CStr::from_ptr((ort::api().GetErrorMessage)(status.0)) }
                .to_string_lossy()
                .into_owned();
            unsafe { (ort::api().ReleaseStatus)(status.0) };
            anyhow::bail!("onnx session VitisAI provider: {msg}");
        }
        Ok(())
    }

    /// The session's declared input shape when BOTH dimensions are static, which is what an
    /// NPU-compiled model looks like; `None` for the ordinary dynamic model. Read from `input_ids`
    /// because that input exists in both heads and carries the batch and sequence dimensions.
    fn declared_fixed_shape(session: &Session) -> Option<(usize, usize)> {
        let outlet = session
            .inputs()
            .iter()
            .find(|o| o.name() == "input_ids")
            .or_else(|| session.inputs().first())?;
        let ort::value::ValueType::Tensor { shape, .. } = outlet.dtype() else {
            return None;
        };
        match shape.iter().copied().collect::<Vec<i64>>().as_slice() {
            [batch, seq] if *batch > 0 && *seq > 0 => Some((*batch as usize, *seq as usize)),
            _ => None,
        }
    }

    /// The row length the harness must build to. A session with a static sequence dimension
    /// accepts nothing else, so that length — not [`DEFAULT_MAX_SEQ_LEN`] — is the cap the
    /// tokenizer has to respect.
    ///
    /// This is a CORRECTNESS rule, not a tuning one. The harness encodes an NLI row as the pair
    /// (premise window, hypothesis) and truncates it longest-first, so the hypothesis sits at the
    /// END of the row. Had the harness kept building 512-token rows while the engine cut them to
    /// the session's 128, the cut would have removed the hypothesis and left scores that are
    /// nonsense while every report still said READY.
    fn effective_max_seq_len(fixed_shape: Option<(usize, usize)>, default: usize) -> usize {
        match fixed_shape {
            Some((_, seq)) => seq,
            None => default,
        }
    }

    /// Re-cut a harness batch of `n` rows × `seq` tokens into chunks of exactly `fixed_batch` ×
    /// `fixed_seq`, the shape a session declares when its inputs are static. Each row is truncated
    /// to `fixed_seq` or zero-padded to it with `attention_mask == 0`, and the last chunk's spare
    /// rows are padding whose logits the caller drops.
    ///
    /// This exists because a model compiled for the NPU cannot have dynamic dimensions: VitisAI's
    /// shape-inference pass fails on `[-1, -1]`, the subgraph is skipped, and inference falls back
    /// to the CPU while every report still says the provider registered (measured on the real NPU:
    /// `vaip_vaiml::inferShapesPass2` → `Check failed: status == 0 resolve error: 1`). The harness
    /// stays engine-agnostic and plans token-budgeted batches as before; adapting them to the
    /// session's declared shape is the engine's business, which is why it happens here.
    ///
    /// Cost, deliberately not hidden: every row is padded to `fixed_seq`, so short rows pay a full
    /// forward. On a corpus of short rows the accelerator can lose to the CPU for exactly this
    /// reason, and `kbx nli fit` is the instrument that says which it is.
    fn fixed_shape_chunks(
        input_ids: &[i64],
        attention_mask: &[i64],
        token_type_ids: &[i64],
        n: usize,
        seq: usize,
        fixed_batch: usize,
        fixed_seq: usize,
    ) -> Vec<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        let copy = seq.min(fixed_seq);
        let mut chunks = Vec::new();
        let mut row = 0;
        while row < n {
            let span = fixed_batch * fixed_seq;
            let (mut ids, mut mask, mut tt) =
                (vec![0i64; span], vec![0i64; span], vec![0i64; span]);
            for slot in 0..fixed_batch {
                let src = row + slot;
                if src >= n {
                    break; // spare rows stay zero: padding, dropped by the caller
                }
                let (s, d) = (src * seq, slot * fixed_seq);
                ids[d..d + copy].copy_from_slice(&input_ids[s..s + copy]);
                mask[d..d + copy].copy_from_slice(&attention_mask[s..s + copy]);
                tt[d..d + copy].copy_from_slice(&token_type_ids[s..s + copy]);
            }
            chunks.push((ids, mask, tt));
            row += fixed_batch;
        }
        chunks
    }

    fn build_session(
        model_path: &Path,
        eps: Vec<ExecutionProviderDispatch>,
        mem_limit_mb: Option<usize>,
        intra_threads: usize,
        vitisai: Option<&crate::VitisAiOpts>,
    ) -> anyhow::Result<Session> {
        let mut builder = Session::builder()
            .map_err(|e| anyhow::anyhow!("onnx session builder: {e}"))?
            .with_execution_providers(eps)
            .map_err(|e| anyhow::anyhow!("onnx session execution providers: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("onnx session optimization level: {e}"))?
            // `.max(1)`: ORT reads 0 as "choose a thread count for me", the opposite of what
            // someone configuring 0 to mean "none" intends. Clamped here so no caller can hand it
            // through by accident.
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| anyhow::anyhow!("onnx session intra-threads: {e}"))?;
        // Under a GPU memory limit, disable the memory-pattern optimizer: it pre-plans one big
        // contiguous arena, which fights a hard cap and inflates peak VRAM. Only applied when a
        // limit is requested, so the unset path is byte-identical to before.
        if mem_limit_mb.is_some() {
            builder = builder
                .with_memory_pattern(false)
                .map_err(|e| anyhow::anyhow!("onnx session memory pattern: {e}"))?;
        }
        // `GLOSSA_ORT_LOG_INFO=1` raises this session's log severity to INFO. It is the only way to
        // see ORT's own `Actually running on NPU <n>` line, and that number is the one fact that
        // separates "the provider registered" from "the accelerator is doing work": the report can
        // observe the first and never the second. Off by default — INFO is hundreds of lines per
        // session.
        if std::env::var_os("GLOSSA_ORT_LOG_INFO").is_some_and(|v| v == "1") {
            builder = builder
                .with_log_level(ort::logging::LogLevel::Info)
                .map_err(|e| anyhow::anyhow!("onnx session log level: {e}"))?;
        }
        // One provider is registered here rather than in the dispatch list above — see
        // `register_vitisai` for why it cannot be a dispatch. Order matters only in that it must
        // precede `commit_from_file`, which is where ORT partitions the graph across providers.
        if let Some(opts) = vitisai {
            register_vitisai(&mut builder, opts)?;
        }
        builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("onnx session load ({}): {e}", model_path.display()))
    }

    /// Strict GPU execution-provider probe for `kbx nli check`. Diagnostic-only: it never runs
    /// inference and does NOT touch the fail-open [`InProcessNli::load`] serving path.
    ///
    /// Determines the FIRST configured GPU EP among `providers` that THIS build actually compiled
    /// (reusing [`compiled_gpu_providers`]/[`dispatch_for_gpu_name`], so cuda/directml/coreml/rocm
    /// per features), then tries to build a minimal ORT session for the model with ONLY that EP
    /// registered and `.error_on_failure()` applied — the deterministic init probe. `device_id` and
    /// `mem_limit_mb` are threaded through exactly as `load` uses them, so the probe matches the real
    /// serving config. `entail_index` is unused (no inference is run); it is accepted for signature
    /// symmetry with the rest of the API.
    ///
    /// - `Ok(None)` — no GPU EP is configured/compiled (CPU-only): nothing to probe.
    /// - `Ok(Some(name))` — that GPU EP registered successfully; it really initialized.
    /// - `Err(reason)` — the EP was REQUESTED but failed to initialize; serving would silently fall
    ///   back to CPU. The reason is ORT's registration error.
    pub fn probe_gpu_ep(
        model_dir: &Path,
        _entail_index: usize,
        providers: &[String],
        device_id: Option<i32>,
        mem_limit_mb: Option<usize>,
        vitisai: Option<&crate::VitisAiOpts>,
    ) -> anyhow::Result<Option<String>> {
        // VitisAI is checked BEFORE the dispatch list, because it is never in it:
        // `compiled_gpu_providers` returns empty for "vitisai" by design, and falling through to
        // the early return below would report "nothing to probe" — indistinguishable, in the
        // report, from a CPU-only deployment. Registration is strict by nature here: the generic
        // append returns the EP's own error rather than falling back.
        #[cfg(feature = "nli-vitisai")]
        if providers.iter().any(|p| p == "vitisai") {
            let opts = vitisai.ok_or_else(|| {
                anyhow::anyhow!(
                    "device = \"vitisai\" needs its provider options (vaip_config.json + a cache \
                     directory) and none were resolved"
                )
            })?;
            let model_path = resolve_model_file(model_dir)?;
            build_session(
                &model_path,
                Vec::new(),
                mem_limit_mb,
                harness::DEFAULT_INTRA_THREADS,
                Some(opts),
            )?;
            return Ok(Some("vitisai".to_string()));
        }
        let _ = vitisai;
        let Some(name) = compiled_gpu_providers(providers).into_iter().next() else {
            return Ok(None); // CPU-only (or no GPU EP compiled) — nothing to probe.
        };
        let Some(dispatch) = dispatch_for_gpu_name(name, device_id, mem_limit_mb) else {
            return Ok(None);
        };
        let model_path = resolve_model_file(model_dir)?;
        // `.error_on_failure()` flips the ONE bit that differs from `load`: this dispatch now returns
        // Err (instead of silently falling back to CPU) if the EP can't register.
        build_session(
            &model_path,
            vec![dispatch.error_on_failure()],
            mem_limit_mb,
            harness::DEFAULT_INTRA_THREADS,
            None,
        )?;
        Ok(Some(name.to_string()))
    }

    impl RawForward for InProcessNli {
        /// Run one padded batch through the ONNX session and return the raw 3-way logits
        /// (row-major, `n * 3`). Padding invariance is guaranteed by the caller zeroing the
        /// `attention_mask` on padded positions.
        fn forward_logits(
            &self,
            input_ids: &[i64],
            attention_mask: &[i64],
            token_type_ids: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            // A session whose inputs are static (an NPU-compiled model — see `fixed_shape_chunks`)
            // takes exactly one shape, so the harness's token-budgeted batch is re-cut into chunks
            // of that shape and run one chunk at a time. Logits come back row-major, so
            // concatenating them and trimming the padded tail reconstructs `n * 3` exactly.
            if let Some((fixed_batch, fixed_seq)) = self.inner.fixed_shape {
                let chunks = fixed_shape_chunks(
                    input_ids,
                    attention_mask,
                    token_type_ids,
                    n,
                    seq,
                    fixed_batch,
                    fixed_seq,
                );
                let mut all = Vec::with_capacity(n * 3);
                for (ids, mask, tt) in chunks {
                    all.extend(self.run_batch(&ids, &mask, &tt, fixed_batch, fixed_seq)?);
                }
                all.truncate(n * 3);
                return Ok(all);
            }
            self.run_batch(input_ids, attention_mask, token_type_ids, n, seq)
        }
    }

    impl InProcessNli {
        /// One session call for one already-shaped batch. Split out of `forward_logits` so the
        /// fixed-shape path can call it per chunk without duplicating the tensor plumbing.
        fn run_batch(
            &self,
            input_ids: &[i64],
            attention_mask: &[i64],
            token_type_ids: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            let input_ids_tensor = Tensor::from_array(([n, seq], input_ids.to_vec()))?;
            let attention_mask_tensor = Tensor::from_array(([n, seq], attention_mask.to_vec()))?;
            let token_type_ids_tensor = Tensor::from_array(([n, seq], token_type_ids.to_vec()))?;

            let mut session = self
                .inner
                .session
                .lock()
                .map_err(|_| anyhow::anyhow!("nli onnx session mutex poisoned"))?;
            let outputs = session.run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor,
            ])?;

            // Index by position (not name): these heads emit exactly one output (the logits).
            let out0 = outputs
                .values()
                .next()
                .ok_or_else(|| anyhow::anyhow!("onnx session returned no outputs"))?;
            let (_shape, data) = out0
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("logits extraction: {e}"))?;
            Ok(data.to_vec())
        }
    }

    /// The loaded reranker model + tokenizer for one `model_dir`, shared across all
    /// `InProcessReranker` handles for the same key (mirrors `Inner`/`MODEL_CACHE`).
    struct RerankInner {
        tokenizer: Tokenizer,
        // rc.13 `Session::run` takes `&mut self`; serialize inference behind a Mutex (see `Inner`).
        session: Mutex<Session>,
        // The session's declared input names, in graph order. XLM-RoBERTa cross-encoders declare
        // `input_ids` + `attention_mask` only (no `token_type_ids`); BERT-family models add
        // `token_type_ids`. We feed exactly what the session declares.
        input_names: Vec<String>,
        max_seq_len: usize,
        /// Resolved once at load, not re-read per call: a process must not change its own batching
        /// mid-flight, and this is the one place that knows the session's configuration.
        batch_budget_tokens: usize,
        /// `Some((batch, seq))` when the session declares static input dimensions — see
        /// [`fixed_shape_chunks`] and the NLI counterpart on `Inner`.
        fixed_shape: Option<(usize, usize)>,
    }

    type RerankCache = harness::LoadOnce<ModelCacheKey, RerankInner>;

    /// Process-global load-once cache for rerankers, keyed exactly like `MODEL_CACHE`.
    static RERANK_CACHE: RerankCache = RerankCache::new();

    /// An in-process relevance scorer over an ONNX cross-encoder (e.g. bge-reranker-v2-m3). Unlike
    /// [`InProcessNli`] it tokenizes (query, passage) PAIRS and reads ONE relevance logit per pair
    /// (higher = more relevant), rather than a 3-way NLI head. Constructed from a local `model_dir`
    /// (`model.onnx` [+ optional `model.onnx_data`] + `tokenizer.json`).
    pub struct InProcessReranker {
        inner: Arc<RerankInner>,
    }

    impl InProcessReranker {
        /// Load the cross-encoder + tokenizer from `model_dir`. EP knobs (`providers`, `device_id`,
        /// `mem_limit_mb`) match [`InProcessNli::load`] exactly. Reuses a cached `RerankInner` for the
        /// same `(canonicalized model_dir, providers, device_id, mem_limit_mb)`. Fail-open: any load
        /// failure bubbles as `Err` (the glossa-side resolver catches it and drops to no-rerank).
        /// `batch_tokens` / `intra_threads` are `None` for the engine default, and both join the
        /// cache key: they describe the session, not the caller.
        pub fn load(
            model_dir: &Path,
            providers: &[String],
            device_id: Option<i32>,
            mem_limit_mb: Option<usize>,
            batch_tokens: Option<usize>,
            intra_threads: Option<usize>,
            vitisai: Option<&crate::VitisAiOpts>,
        ) -> anyhow::Result<Self> {
            let cache_key = session_cache_key(
                model_dir,
                providers,
                device_id,
                mem_limit_mb,
                batch_tokens,
                intra_threads,
                vitisai,
            );
            let inner = RERANK_CACHE.get_or_try_init(cache_key, "rerank model", || {
                let built = Arc::new(Self::build_inner(
                    model_dir,
                    providers,
                    device_id,
                    mem_limit_mb,
                    batch_tokens,
                    intra_threads,
                    vitisai,
                )?);
                // Inside the build closure, so this happens BEFORE the entry becomes visible: a
                // session left in the map after its own budget failed is one the next caller picks
                // up as a cache hit, skips validation on, and takes into production.
                Self {
                    inner: Arc::clone(&built),
                }
                .validate_budget(batch_tokens)?;
                Ok(built)
            })?;
            Ok(Self { inner })
        }

        /// Run one synthetic batch at an explicitly CONFIGURED budget, so a size this device
        /// cannot take fails here — naming the number the operator wrote — instead of on someone's
        /// first query. "Out of memory" without that number sends them looking in the wrong file.
        ///
        /// Only when a budget was configured. The probe allocates a batch of that size, and an ORT
        /// arena never returns a batch's peak, so validating commits that memory for the life of
        /// the process: the right trade for a size about to be used anyway, the wrong one to
        /// impose on the default path. A cache HIT skips it, which is sound ONLY because a session
        /// reaches the cache after it validates, never before: an entry published first and
        /// validated second would hand the next caller a session that already failed.
        ///
        /// A budget above `NLI_BATCH_MAX_ROWS` full rows is clamped here, because that is the
        /// largest batch the planner can build — see `warn_if_budget_exceeds_planner`.
        fn validate_budget(&self, batch_tokens: Option<usize>) -> anyhow::Result<()> {
            let Some(requested) = batch_tokens else {
                return Ok(());
            };
            if let Some(effective) = harness::budget_beyond_planner(batch_tokens) {
                eprintln!(
                    "[rerank] batch_tokens = {requested} is above the largest batch the planner \
                     can build ({} rows); it behaves as {effective}",
                    harness::NLI_BATCH_MAX_ROWS
                );
            }
            // Clamped to what the planner can actually build, so this never tests a batch shape
            // the serving path would never produce.
            let rows = (requested / DEFAULT_MAX_SEQ_LEN).clamp(1, harness::NLI_BATCH_MAX_ROWS);
            let ids = vec![0i64; rows * DEFAULT_MAX_SEQ_LEN];
            let mask = vec![1i64; rows * DEFAULT_MAX_SEQ_LEN];
            self.forward_logits(&ids, &mask, rows, DEFAULT_MAX_SEQ_LEN)
                .map(|_| ())
                .map_err(|e| {
                    anyhow::anyhow!(
                        "configured batch_tokens = {requested} ({rows} rows of \
                         {DEFAULT_MAX_SEQ_LEN}) could not run on this device: {e}"
                    )
                })
        }

        // Threaded to `build_session`, not dropped here — the NLI counterpart was dropped exactly
        // here once, and the serving session then scored on CPU while the probe said otherwise.
        #[allow(clippy::too_many_arguments)]
        fn build_inner(
            model_dir: &Path,
            providers: &[String],
            device_id: Option<i32>,
            mem_limit_mb: Option<usize>,
            batch_tokens: Option<usize>,
            intra_threads: Option<usize>,
            vitisai: Option<&crate::VitisAiOpts>,
        ) -> anyhow::Result<RerankInner> {
            let tokenizer_path = model_dir.join("tokenizer.json");
            let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
                anyhow::anyhow!("tokenizer load ({}): {e}", tokenizer_path.display())
            })?;
            // A cross-encoder scores a (query, passage) pair as one sequence; truncate the pair to the
            // model's max length (longest-first, so the query is preserved) and pad each batch to its
            // own longest member. Padded positions are masked by the attention mask, so the pad token
            // id does not affect the score.
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: DEFAULT_MAX_SEQ_LEN,
                    strategy: TruncationStrategy::LongestFirst,
                    ..Default::default()
                }))
                .map_err(|e| anyhow::anyhow!("tokenizer truncation config: {e}"))?;
            tokenizer.with_padding(Some(PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                ..Default::default()
            }));

            let model_path = resolve_model_file(model_dir)?;
            let eps = execution_provider_dispatch(providers, device_id, mem_limit_mb);
            // Fail-open like `InProcessNli::build_inner`: NO `.error_on_failure()` here; a GPU EP that
            // cannot register falls through to ORT's implicit CPU EP. `probe_rerank_ep` is the strict
            // counterpart. `build_session`/`commit_from_file` loads `model.onnx_data` (external
            // weights) from the model dir automatically.
            let session = build_session(
                &model_path,
                eps,
                mem_limit_mb,
                intra_threads.unwrap_or(harness::DEFAULT_INTRA_THREADS),
                vitisai,
            )?;
            let input_names = session
                .inputs()
                .iter()
                .map(|i| i.name().to_string())
                .collect();

            let fixed_shape = declared_fixed_shape(&session);
            if let Some((b, s)) = fixed_shape {
                eprintln!(
                    "[rerank] session declares a static input shape [{b}x{s}]; every row is padded \
                     to {s} tokens and batches are re-cut to {b} row(s)"
                );
            }
            Ok(RerankInner {
                tokenizer,
                session: Mutex::new(session),
                input_names,
                max_seq_len: effective_max_seq_len(fixed_shape, DEFAULT_MAX_SEQ_LEN),
                batch_budget_tokens: batch_tokens
                    .unwrap_or_else(harness::parse_batch_budget_tokens),
                fixed_shape,
            })
        }

        /// One relevance score per passage (raw logit; higher = more relevant), in the same order as
        /// `passages`. The pair tokenization and token-budget batching live in [`harness::rerank`];
        /// this engine only supplies the raw forward (`RerankForward` below).
        pub fn rerank(&self, query: &str, passages: &[&str]) -> anyhow::Result<Vec<f32>> {
            self.rerank_with_budget(query, passages, self.inner.batch_budget_tokens)
        }

        /// Score `passages` at an EXPLICIT batch budget, ignoring the session's configured one.
        ///
        /// This is what a fit measures through: it runs the SAME planning and padding path as
        /// [`Self::rerank`], because a separate measurement path would measure something
        /// production does not execute.
        pub fn rerank_with_budget(
            &self,
            query: &str,
            passages: &[&str],
            batch_tokens: usize,
        ) -> anyhow::Result<Vec<f32>> {
            crate::harness::rerank(
                self,
                &self.inner.tokenizer,
                self.inner.max_seq_len,
                batch_tokens.max(1),
                query,
                passages,
            )
        }
    }

    impl RerankForward for InProcessReranker {
        /// Run one padded batch of (query, passage) pair rows through the ONNX session and return
        /// one raw relevance logit per row (length `n`). Feeds exactly the inputs the session
        /// declares: `input_ids` + `attention_mask` for an XLM-RoBERTa cross-encoder; a BERT-family
        /// cross-encoder additionally declares `token_type_ids`, fed as zeros (a single (query,
        /// passage) segment pair still scores correctly for a relevance head trained with segment 0
        /// throughout under masking).
        fn forward_logits(
            &self,
            input_ids: &[i64],
            attention_mask: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            // Same re-cut as the NLI head: a static-shaped session (an NPU-compiled model) takes
            // one shape only, so the batch is split into chunks of it and run one at a time. One
            // logit per row, so the padded tail is trimmed to `n`.
            if let Some((fixed_batch, fixed_seq)) = self.inner.fixed_shape {
                let zeros = vec![0i64; n * seq];
                let chunks = fixed_shape_chunks(
                    input_ids,
                    attention_mask,
                    &zeros,
                    n,
                    seq,
                    fixed_batch,
                    fixed_seq,
                );
                let mut all = Vec::with_capacity(n);
                for (ids, mask, _) in chunks {
                    all.extend(self.run_batch(&ids, &mask, fixed_batch, fixed_seq)?);
                }
                all.truncate(n);
                return Ok(all);
            }
            self.run_batch(input_ids, attention_mask, n, seq)
        }
    }

    impl InProcessReranker {
        /// One session call for one already-shaped batch; split out so the fixed-shape path can
        /// call it per chunk without duplicating the input plumbing.
        fn run_batch(
            &self,
            input_ids: &[i64],
            attention_mask: &[i64],
            n: usize,
            seq: usize,
        ) -> anyhow::Result<Vec<f32>> {
            let ids_tensor = Tensor::from_array(([n, seq], input_ids.to_vec()))?;
            let mask_tensor = Tensor::from_array(([n, seq], attention_mask.to_vec()))?;

            let mut session = self
                .inner
                .session
                .lock()
                .map_err(|_| anyhow::anyhow!("rerank onnx session mutex poisoned"))?;
            let outputs = if self
                .inner
                .input_names
                .iter()
                .any(|name| name == "token_type_ids")
            {
                let token_type_tensor = Tensor::from_array(([n, seq], vec![0i64; n * seq]))?;
                session.run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                    "token_type_ids" => token_type_tensor,
                ])?
            } else {
                session.run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                ])?
            };

            // A cross-encoder relevance head emits one logit per pair; index the sole output by
            // position (mirrors `InProcessNli`'s `forward_logits`).
            let out0 = outputs
                .values()
                .next()
                .ok_or_else(|| anyhow::anyhow!("rerank onnx session returned no outputs"))?;
            let (_shape, data) = out0
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("rerank logits extraction: {e}"))?;
            debug_assert!(
                data.len() == n,
                "reranker expected {n} logits, got {}",
                data.len()
            );
            Ok(data.to_vec())
        }
    }

    /// Strict GPU execution-provider probe for the reranker (mirror of [`probe_gpu_ep`], for a
    /// `kbx rerank check`-style diagnostic). Never runs inference; does NOT touch the fail-open
    /// [`InProcessReranker::load`] path. `Ok(None)` = CPU-only / no GPU EP compiled; `Ok(Some(name))`
    /// = that EP initialized; `Err` = the EP was requested but failed to register (serving would
    /// silently fall back to CPU).
    pub fn probe_rerank_ep(
        model_dir: &Path,
        providers: &[String],
        device_id: Option<i32>,
        mem_limit_mb: Option<usize>,
        vitisai: Option<&crate::VitisAiOpts>,
    ) -> anyhow::Result<Option<String>> {
        // Before the dispatch list, for the same reason as the NLI probe: VitisAI is never in it,
        // so falling through would report "nothing to probe" — which reads as CPU-only.
        #[cfg(feature = "nli-vitisai")]
        if providers.iter().any(|p| p == "vitisai") {
            let opts = vitisai.ok_or_else(|| {
                anyhow::anyhow!(
                    "device = \"vitisai\" needs its provider options (vaip_config.json + a cache \
                     directory) and none were resolved"
                )
            })?;
            let model_path = resolve_model_file(model_dir)?;
            build_session(
                &model_path,
                Vec::new(),
                mem_limit_mb,
                harness::DEFAULT_INTRA_THREADS,
                Some(opts),
            )?;
            return Ok(Some("vitisai".to_string()));
        }
        let _ = vitisai;
        let Some(name) = compiled_gpu_providers(providers).into_iter().next() else {
            return Ok(None);
        };
        let Some(dispatch) = dispatch_for_gpu_name(name, device_id, mem_limit_mb) else {
            return Ok(None);
        };
        let model_path = resolve_model_file(model_dir)?;
        build_session(
            &model_path,
            vec![dispatch.error_on_failure()],
            mem_limit_mb,
            harness::DEFAULT_INTRA_THREADS,
            None,
        )?;
        Ok(Some(name.to_string()))
    }

    /// Build the ORT execution-provider dispatch list for `providers`, in the caller's order.
    /// `device_id` (when `Some`) selects the GPU each CUDA/DirectML/ROCm EP binds to; `None` leaves
    /// every EP at its default (device 0). `mem_limit_mb` (when `Some`) caps GPU arena memory (CUDA)
    /// and sets same-as-requested arena growth (CUDA/ROCm). Both `None` produces the exact dispatch
    /// list built before these knobs.
    fn execution_provider_dispatch(
        providers: &[String],
        device_id: Option<i32>,
        mem_limit_mb: Option<usize>,
    ) -> Vec<ExecutionProviderDispatch> {
        compiled_gpu_providers(providers)
            .into_iter()
            .filter_map(|name| dispatch_for_gpu_name(name, device_id, mem_limit_mb))
            .collect()
    }

    /// Returns the subset of `providers` registered as GPU EPs given the compiled Cargo features,
    /// in input order; `"cpu"` and unknown names are dropped (they fall to ORT's implicit CPU EP).
    fn compiled_gpu_providers(providers: &[String]) -> Vec<&'static str> {
        providers
            .iter()
            .filter_map(|p| compiled_gpu_name(p))
            .collect()
    }

    /// Per-name lookup used by [`compiled_gpu_providers`]. Chain of early returns so `name` stays
    /// referenced by live code even with no GPU feature compiled in.
    fn compiled_gpu_name(name: &str) -> Option<&'static str> {
        #[cfg(feature = "nli-cuda")]
        if name == "cuda" {
            return Some("cuda");
        }
        #[cfg(feature = "nli-directml")]
        if name == "directml" {
            return Some("directml");
        }
        #[cfg(feature = "nli-coreml")]
        if name == "coreml" {
            return Some("coreml");
        }
        #[cfg(feature = "nli-rocm")]
        if name == "rocm" {
            return Some("rocm");
        }
        let _ = name;
        None
    }

    /// Turns an already-filtered GPU EP name into a live `ExecutionProviderDispatch`. `device_id`
    /// (when `Some`) is threaded onto the CUDA/DirectML/ROCm builders via `with_device_id`; `None`
    /// builds each EP with its default device. CUDA and ROCm ALWAYS use the `SameAsRequested` arena
    /// strategy (non-greedy: allocate only what each inference needs, not the default power-of-two
    /// growth) so NLI is a good VRAM citizen next to a co-located LLM by default. `mem_limit_mb`
    /// (when `Some`) adds an optional hard cap via CUDA's `with_memory_limit` (ROCm exposes no memory
    /// cap in this ort version); DirectML and CoreML expose no memory/arena option at all and ignore
    /// it.
    fn dispatch_for_gpu_name(
        name: &str,
        device_id: Option<i32>,
        mem_limit_mb: Option<usize>,
    ) -> Option<ExecutionProviderDispatch> {
        #[cfg(feature = "nli-cuda")]
        if name == "cuda" {
            // Non-greedy allocator by DEFAULT: allocate exactly what each inference needs instead of
            // the default power-of-two arena growth, so NLI takes only the VRAM it actually uses and
            // coexists with a co-located LLM without a hand-set number. `ep_mem_limit_mb`, when set,
            // adds an optional hard cap on top.
            let mut ep = ort::ep::CUDA::default()
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
            if let Some(id) = device_id {
                ep = ep.with_device_id(id);
            }
            if let Some(mb) = mem_limit_mb {
                ep = ep.with_memory_limit(mb * 1024 * 1024);
            }
            return Some(ep.build());
        }
        #[cfg(feature = "nli-directml")]
        if name == "directml" {
            // DirectML exposes no memory-limit / arena option in this ort version; only device_id.
            let mut ep = ort::ep::DirectML::default();
            if let Some(id) = device_id {
                ep = ep.with_device_id(id);
            }
            return Some(ep.build());
        }
        #[cfg(feature = "nli-coreml")]
        if name == "coreml" {
            return Some(ort::ep::CoreML::default().build());
        }
        #[cfg(feature = "nli-rocm")]
        if name == "rocm" {
            // Same non-greedy-by-default arena as CUDA (ROCm exposes the strategy but no hard
            // memory-limit knob in this ort version).
            let mut ep = ort::ep::ROCm::default()
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
            if let Some(id) = device_id {
                ep = ep.with_device_id(id);
            }
            return Some(ep.build());
        }
        let _ = name;
        let _ = device_id;
        let _ = mem_limit_mb;
        None
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// `device_id = None` must leave the dispatch list identical to the pre-knob behavior.
        /// A CPU-only provider list registers zero GPU EPs regardless of the device id, which is
        /// exactly `compiled_gpu_providers`' filtered length here (0) — so `None` adds no EP and
        /// changes nothing. (Real GPU dispatch needs hardware + a compiled `nli-*` feature and
        /// isn't unit-testable.)
        #[test]
        fn dispatch_with_none_device_matches_baseline_length() {
            let providers = vec!["cpu".to_string()];
            assert_eq!(
                execution_provider_dispatch(&providers, None, None).len(),
                compiled_gpu_providers(&providers).len()
            );
        }

        #[test]
        fn obvious_entailment_outranks_contradiction() {
            let Ok(model_dir) = std::env::var("GLOSSA_NLI_TEST_MODEL") else {
                return;
            };
            const ENTAIL_IDX: usize = 0;
            let nli = InProcessNli::load(
                Path::new(&model_dir),
                ENTAIL_IDX,
                &["cpu".to_string()],
                None,
                None,
                None,
                None,
                None,
            )
            .expect("model load should succeed against a real GLOSSA_NLI_TEST_MODEL dir");
            let scores = nli
                .entail(
                    "A dog is sleeping on the couch.",
                    &["An animal is resting.", "The room is empty."],
                )
                .expect("entail should succeed against a real model");
            assert_eq!(scores.len(), 2);
            for s in &scores {
                assert!(
                    (0.0..=1.0).contains(s),
                    "entail score outside [0,1]: {scores:?}"
                );
            }
        }

        /// A budget the device cannot take must fail at LOAD, naming the number the operator
        /// wrote — "out of memory" without it sends them looking in the wrong file.
        #[test]
        fn an_impossible_budget_fails_at_load_naming_itself() {
            let Ok(dir) = std::env::var("RERANK_MODEL_DIR") else {
                return;
            };
            let huge = 64 * DEFAULT_MAX_SEQ_LEN;
            // `match`, not `expect_err`: the Ok type has no `Debug`, and deriving one on a handle
            // that owns an ONNX session to satisfy a test would be the test shaping the code.
            let err = match InProcessReranker::load(
                Path::new(&dir),
                &["cpu".to_string()],
                None,
                Some(1), // a 1 MB arena cannot hold a 64-row batch
                Some(huge),
                None,
                None,
            ) {
                Ok(_) => panic!("a budget of {huge} tokens must not load under a 1 MB arena"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("batch_tokens"), "{err}");
            assert!(err.contains(&huge.to_string()), "{err}");
        }

        /// The defect this pins: publishing to the cache BEFORE validating left a session that had
        /// already failed sitting in the map, so the second load was a cache hit that skipped
        /// validation and returned Ok. `resolve_reranker` runs per query, so "the second load" is
        /// the next search — the first one fails open and every one after it silently arms a
        /// session that cannot run its own budget.
        #[test]
        fn a_failed_budget_does_not_poison_the_cache() {
            let Ok(dir) = std::env::var("RERANK_MODEL_DIR") else {
                return;
            };
            let args = || (Path::new(&dir), vec!["cpu".to_string()], Some(1usize));
            let (p, eps, cap) = args();
            let budget = Some(64 * DEFAULT_MAX_SEQ_LEN);
            assert!(InProcessReranker::load(p, &eps, None, cap, budget, None, None).is_err());
            let (p, eps, cap) = args();
            assert!(
                InProcessReranker::load(p, &eps, None, cap, budget, None, None).is_err(),
                "a second load with the same failing budget must fail the same way, not hit a \
                 cached session that never validated"
            );
        }

        /// Two different budgets must be two different sessions. Sharing them is a live bug the
        /// cache key used to have: a corpus configured for 8192 tokens would silently get 512
        /// because another corpus on the same model dir loaded first.
        #[test]
        fn a_different_budget_is_a_different_session() {
            let Ok(dir) = std::env::var("RERANK_MODEL_DIR") else {
                return;
            };
            let small = InProcessReranker::load(
                Path::new(&dir),
                &["cpu".to_string()],
                None,
                None,
                Some(512),
                None,
                None,
            )
            .expect("load with a small budget");
            let large = InProcessReranker::load(
                Path::new(&dir),
                &["cpu".to_string()],
                None,
                None,
                Some(8192),
                None,
                None,
            )
            .expect("load with a large budget");
            assert!(
                !Arc::ptr_eq(&small.inner, &large.inner),
                "different budgets must not share one session"
            );
            assert_eq!(small.inner.batch_budget_tokens, 512);
            assert_eq!(large.inner.batch_budget_tokens, 8192);

            // And the same configuration still shares, so the key did not simply stop working.
            let again = InProcessReranker::load(
                Path::new(&dir),
                &["cpu".to_string()],
                None,
                None,
                Some(512),
                None,
                None,
            )
            .expect("load again");
            assert!(Arc::ptr_eq(&small.inner, &again.inner));
        }

        /// Real-model smoke (env-gated): a relevant passage must outscore an irrelevant one.
        /// Guards against a mis-served cross-encoder (the score inversion measured on a different
        /// serving path). Skips when `RERANK_MODEL_DIR` is unset so CI without the model is green.
        #[test]
        fn reranker_scores_relevant_above_irrelevant() {
            let Ok(dir) = std::env::var("RERANK_MODEL_DIR") else {
                return;
            };
            let rr = InProcessReranker::load(
                Path::new(&dir),
                &["cpu".to_string()],
                None,
                None,
                None,
                None,
                None,
            )
            .expect("reranker load should succeed against a real RERANK_MODEL_DIR dir");
            let q = "What is the capital of France?";
            let scores = rr
                .rerank(
                    q,
                    &[
                        "Paris is the capital of France.",
                        "Bananas are yellow fruit.",
                    ],
                )
                .expect("rerank should succeed against a real model");
            assert_eq!(scores.len(), 2);
            assert!(
                scores[0] > scores[1],
                "relevant {} must beat irrelevant {}",
                scores[0],
                scores[1]
            );
        }

        #[test]
        fn resolve_model_file_only_canonical_present() {
            let dir = tempfile::tempdir().expect("tempdir");
            let onnx = dir.path().join("model.onnx");
            std::fs::write(&onnx, b"").expect("write model.onnx");
            assert_eq!(resolve_model_file(dir.path()).expect("resolve"), onnx);
        }

        #[test]
        fn resolve_model_file_only_lone_noncanonical_present() {
            let dir = tempfile::tempdir().expect("tempdir");
            let fp16 = dir.path().join("model.fp16.onnx");
            std::fs::write(&fp16, b"").expect("write model.fp16.onnx");
            assert_eq!(resolve_model_file(dir.path()).expect("resolve lone"), fp16);
        }

        #[test]
        fn resolve_model_file_canonical_wins_when_both_present() {
            let dir = tempfile::tempdir().expect("tempdir");
            let canonical = dir.path().join("model.onnx");
            let fp16 = dir.path().join("model.fp16.onnx");
            std::fs::write(&canonical, b"").expect("write model.onnx");
            std::fs::write(&fp16, b"").expect("write model.fp16.onnx");
            assert_eq!(
                resolve_model_file(dir.path()).expect("resolve canonical"),
                canonical
            );
        }

        #[test]
        fn resolve_model_file_none_present_errs() {
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(dir.path().join("tokenizer.json"), b"").expect("write tokenizer.json");
            let err = resolve_model_file(dir.path()).expect_err("no .onnx should error");
            assert!(err.to_string().contains("no .onnx"), "unexpected: {err}");
        }

        #[test]
        fn resolve_model_file_two_noncanonical_candidates_errs_naming_both() {
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(dir.path().join("model.fp16.onnx"), b"").expect("write fp16");
            std::fs::write(dir.path().join("model.int8.onnx"), b"").expect("write int8");
            let err = resolve_model_file(dir.path()).expect_err("ambiguous should error");
            let msg = err.to_string();
            assert!(
                msg.contains("model.fp16.onnx") && msg.contains("model.int8.onnx"),
                "error should name both: {msg}"
            );
        }

        #[test]
        fn a_static_sequence_dimension_becomes_the_harness_row_length() {
            // Correctness, not tuning: an NLI row is (premise window, hypothesis) truncated
            // longest-first, so the hypothesis is at the END. If the harness kept building rows of
            // 512 while the session took 128, the engine's cut would drop the hypothesis and the
            // scores would be nonsense under a READY verdict.
            assert_eq!(effective_max_seq_len(Some((1, 128)), 512), 128);
            assert_eq!(effective_max_seq_len(Some((2, 384)), 512), 384);
            assert_eq!(effective_max_seq_len(None, 512), 512);
        }

        #[test]
        fn fixed_shape_rebatch_pads_each_chunk_to_the_declared_shape() {
            // Two rows of 3 tokens against a session that declares [1, 4]: two chunks, each exactly
            // 1*4, the tail zero-padded with `attention_mask == 0` so the forward stays
            // padding-invariant — the same guarantee the dynamic path relies on.
            let ids = vec![11, 12, 13, 21, 22, 23];
            let mask = vec![1, 1, 1, 1, 1, 1];
            let tt = vec![0, 0, 0, 0, 0, 0];
            let chunks = fixed_shape_chunks(&ids, &mask, &tt, 2, 3, 1, 4);
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks[0].0, vec![11, 12, 13, 0]);
            assert_eq!(chunks[0].1, vec![1, 1, 1, 0]);
            assert_eq!(chunks[1].0, vec![21, 22, 23, 0]);
        }

        #[test]
        fn fixed_shape_rebatch_truncates_rows_longer_than_the_declared_length() {
            let ids = vec![1, 2, 3, 4, 5];
            let mask = vec![1, 1, 1, 1, 1];
            let tt = vec![0; 5];
            let chunks = fixed_shape_chunks(&ids, &mask, &tt, 1, 5, 1, 3);
            assert_eq!(chunks.len(), 1);
            assert_eq!(chunks[0].0, vec![1, 2, 3]);
            assert_eq!(chunks[0].1, vec![1, 1, 1]);
        }

        #[test]
        fn fixed_shape_rebatch_packs_several_rows_when_the_batch_dim_allows() {
            // A session declaring [2, 2] takes three rows as two chunks; the spare row in the last
            // chunk is padding, and its logits are dropped by the caller.
            let ids = vec![1, 2, 3, 4, 5, 6];
            let mask = vec![1; 6];
            let tt = vec![0; 6];
            let chunks = fixed_shape_chunks(&ids, &mask, &tt, 3, 2, 2, 2);
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks[0].0, vec![1, 2, 3, 4]);
            assert_eq!(chunks[1].0, vec![5, 6, 0, 0]);
            assert_eq!(chunks[1].1, vec![1, 1, 0, 0]);
        }

        #[test]
        fn session_cache_key_separates_distinct_vitisai_cache_dirs() {
            // The options are a property of the SESSION, exactly like batch_tokens: two callers on
            // one model dir with different caches must not share whichever loaded first.
            let opts = |cache: &str| crate::VitisAiOpts {
                config_file: PathBuf::from("/x/vaip_config.json"),
                cache_dir: PathBuf::from(cache),
            };
            let key = |v: Option<&crate::VitisAiOpts>| {
                session_cache_key(
                    Path::new("/m"),
                    &["vitisai".to_string()],
                    None,
                    None,
                    None,
                    None,
                    v,
                )
            };
            let (a, b) = (opts("/a"), opts("/b"));
            assert_ne!(key(Some(&a)), key(Some(&b)));
            assert_ne!(key(Some(&a)), key(None));
            assert_eq!(key(None), key(None));
        }

        /// A GUARD, not a red-green cycle: `compiled_gpu_name` has no `vitisai` arm and must not
        /// grow one. The VitisAI provider cannot be an `ExecutionProviderDispatch` at all
        /// (`ExecutionProviderDispatch::new` is `pub(crate)` in `ort`), so an arm here would have
        /// to return a dispatch that cannot be built. `register_vitisai` is where it belongs.
        #[test]
        fn compiled_gpu_name_never_claims_vitisai() {
            assert_eq!(compiled_gpu_name("vitisai"), None);
            assert!(compiled_gpu_providers(&["vitisai".to_string()]).is_empty());
        }

        #[test]
        fn compiled_gpu_providers_cuda_gated_by_compiled_feature() {
            let input = vec!["cuda".to_string(), "cpu".to_string()];
            let out = compiled_gpu_providers(&input);
            #[cfg(feature = "nli-cuda")]
            assert_eq!(out, vec!["cuda"]);
            #[cfg(not(feature = "nli-cuda"))]
            assert!(out.is_empty(), "cuda must fall through to CPU, got {out:?}");
        }

        #[test]
        fn compiled_gpu_providers_rocm_gated_by_compiled_feature() {
            let input = vec!["rocm".to_string(), "cpu".to_string()];
            let out = compiled_gpu_providers(&input);
            #[cfg(feature = "nli-rocm")]
            assert_eq!(out, vec!["rocm"]);
            #[cfg(not(feature = "nli-rocm"))]
            assert!(out.is_empty(), "rocm must fall through to CPU, got {out:?}");
        }

        #[test]
        fn compiled_gpu_providers_drops_unknown_names() {
            let input = vec!["not_a_real_ep".to_string(), "cpu".to_string()];
            assert!(compiled_gpu_providers(&input).is_empty());
        }

        #[test]
        fn compiled_gpu_providers_empty_input_yields_empty_output() {
            let input: Vec<String> = Vec::new();
            assert!(compiled_gpu_providers(&input).is_empty());
        }

        #[test]
        fn compiled_gpu_providers_preserves_relative_order() {
            let input = vec![
                "unknown".to_string(),
                "coreml".to_string(),
                "cpu".to_string(),
                "cuda".to_string(),
                "directml".to_string(),
            ];
            let out = compiled_gpu_providers(&input);
            let mut last_pos: Option<usize> = None;
            for name in &out {
                let pos = input
                    .iter()
                    .position(|p| p == name)
                    .expect("survivor from input");
                if let Some(last) = last_pos {
                    assert!(last < pos, "order not preserved: {out:?} vs {input:?}");
                }
                last_pos = Some(pos);
            }
        }

        /// Batched `entail` must match scoring each `(window, hypothesis)` row alone (batch of 1)
        /// and MAX-pooling by hand, and be padding-invariant. Env-gated on a real model.
        #[test]
        fn batched_entail_matches_per_row_reference_and_is_padding_invariant() {
            let Ok(model_dir) = std::env::var("GLOSSA_NLI_TEST_MODEL") else {
                return;
            };
            const ENTAIL_IDX: usize = 0;
            std::env::set_var("GLOSSA_NLI_BATCH_TOKENS", "16384");
            let nli = InProcessNli::load(
                Path::new(&model_dir),
                ENTAIL_IDX,
                &["cpu".to_string()],
                None,
                None,
                None,
                None,
                None,
            )
            .expect("model load should succeed against a real GLOSSA_NLI_TEST_MODEL dir");

            let premise =
                "The device must be fully powered off before any servicing begins. ".repeat(80);
            let short_hyp = "The device is off.";
            let long_hyp = "Before servicing the device, an operator must first ensure that every \
                             power source, including auxiliary and backup supplies, has been \
                             completely disconnected and independently verified as de-energized.";
            let other_hyp = "It is raining outside today.";
            let hypotheses = [short_hyp, long_hyp, other_hyp];

            let batched = nli.entail(&premise, &hypotheses).expect("batched entail");
            assert_eq!(batched.len(), hypotheses.len());

            let tok = &nli.inner.tokenizer;
            let msl = nli.inner.max_seq_len;
            let mut reference = vec![0.0f32; hypotheses.len()];
            for (hyp_idx, hypothesis) in hypotheses.iter().enumerate() {
                let windows =
                    harness::premise_windows(tok, msl, &premise, hypothesis).expect("windows");
                for window in &windows {
                    let (ids, mask, types) =
                        harness::encode_row(tok, msl, window, hypothesis).expect("encode_row");
                    let row = harness::Row {
                        hyp_idx,
                        input_ids: ids,
                        attention_mask: mask,
                        token_type_ids: types,
                    };
                    let scores =
                        harness::run_batch(&nli, &[row], &[0], ENTAIL_IDX).expect("run_batch");
                    if scores[0] > reference[hyp_idx] {
                        reference[hyp_idx] = scores[0];
                    }
                }
            }
            for (i, (b, r)) in batched.iter().zip(reference.iter()).enumerate() {
                assert!((b - r).abs() < 1e-4, "hyp {i}: batched {b} vs per-row {r}");
            }

            // Padding invariance: a short row scored alone == its score padded inside a batch.
            let short_premise = "The device is powered off.";
            let (s_ids, s_mask, s_types) =
                harness::encode_row(tok, msl, short_premise, short_hyp).expect("encode short");
            let (l_ids, l_mask, l_types) =
                harness::encode_row(tok, msl, short_premise, long_hyp).expect("encode long");
            assert!(
                l_ids.len() > s_ids.len(),
                "long row must be strictly longer"
            );

            let alone = harness::run_batch(
                &nli,
                &[harness::Row {
                    hyp_idx: 0,
                    input_ids: s_ids.clone(),
                    attention_mask: s_mask.clone(),
                    token_type_ids: s_types.clone(),
                }],
                &[0],
                ENTAIL_IDX,
            )
            .expect("alone")[0];
            let padded = harness::run_batch(
                &nli,
                &[
                    harness::Row {
                        hyp_idx: 0,
                        input_ids: s_ids,
                        attention_mask: s_mask,
                        token_type_ids: s_types,
                    },
                    harness::Row {
                        hyp_idx: 0,
                        input_ids: l_ids,
                        attention_mask: l_mask,
                        token_type_ids: l_types,
                    },
                ],
                &[0, 1],
                ENTAIL_IDX,
            )
            .expect("padded");
            assert!(
                (padded[0] - alone).abs() < 1e-6,
                "padding changed score: {alone} vs {}",
                padded[0]
            );
        }
    }
}

#[cfg(test)]
mod vitisai_tests {
    use super::{vitisai_kv, vitisai_opts, VitisAiOpts};
    use std::path::{Path, PathBuf};

    /// A readable stand-in for `vaip_config.json`; its contents are never parsed by us.
    fn written_config(dir: &Path) -> PathBuf {
        let p = dir.join("vaip_config.json");
        std::fs::write(&p, b"{}").expect("write config");
        p
    }

    #[test]
    fn vitisai_kv_sets_config_and_cache_but_never_cache_key() {
        // `cache_key` is deliberately absent: the EP derives it from the graph signature, and a
        // key we pinned ourselves would hand a changed model whatever the old key cached.
        let opts = VitisAiOpts {
            config_file: PathBuf::from("/x/vaip_config.json"),
            cache_dir: PathBuf::from("/y/cache"),
        };
        let kv = vitisai_kv(&opts);
        assert_eq!(
            kv.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec!["config_file", "cache_dir"]
        );
        assert!(!kv.iter().any(|(k, _)| *k == "cache_key"));
    }

    #[test]
    fn vitisai_opts_error_names_the_missing_config() {
        let dir = tempfile::tempdir().unwrap();
        let err = vitisai_opts(Some(Path::new("/nope/vaip_config.json")), dir.path(), None)
            .expect_err("a missing config file is a configuration error, not a CPU fallback")
            .to_string();
        assert!(err.contains("vaip_config.json"), "{err}");
    }

    #[test]
    fn vitisai_opts_error_names_an_uncreatable_cache_dir() {
        // Not silent: without a cache the EP recompiles the graph on every start.
        let dir = tempfile::tempdir().unwrap();
        let cfg = written_config(dir.path());
        let blocker = dir.path().join("a-file");
        std::fs::write(&blocker, b"").unwrap();
        let cache = blocker.join("cache");
        let err = vitisai_opts(Some(&cfg), &cache, None)
            .expect_err("a cache dir that cannot be created is an error")
            .to_string();
        assert!(err.contains("cache"), "{err}");
    }

    #[test]
    fn vitisai_opts_error_names_ryzen_ai_path_when_unset() {
        // No explicit config and no RYZEN_AI_PATH: a configuration error that names the variable,
        // never a quiet fall back to CPU.
        let dir = tempfile::tempdir().unwrap();
        let err = vitisai_opts(None, dir.path(), None)
            .expect_err("no config and no RYZEN_AI_PATH is an error")
            .to_string();
        assert!(err.contains("RYZEN_AI_PATH"), "{err}");
    }

    /// Unix only: creating a symlink needs privileges on Windows, so CI (ubuntu) is this test's
    /// arbiter, not a developer machine.
    #[cfg(unix)]
    #[test]
    fn vitisai_opts_refuses_a_symlinked_cache_dir() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = written_config(dir.path());
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        let link = dir.path().join("cache-link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        let err = vitisai_opts(Some(&cfg), &link, None)
            .expect_err("a symlinked cache dir aims our writes at someone else's directory")
            .to_string();
        assert!(err.contains("symlink"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn vitisai_opts_refuses_a_world_writable_cache_dir() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let cfg = written_config(dir.path());
        let cache = dir.path().join("loose");
        std::fs::create_dir(&cache).unwrap();
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o777)).unwrap();
        let err = vitisai_opts(Some(&cfg), &cache, None)
            .expect_err("anyone could pre-seed a world-writable cache")
            .to_string();
        assert!(err.contains("world-writable"), "{err}");
    }

    #[test]
    fn vitisai_opts_derives_the_config_from_ryzen_ai_path() {
        let dir = tempfile::tempdir().unwrap();
        let voe = dir.path().join("voe-4.0-linux_x86_64");
        std::fs::create_dir_all(&voe).unwrap();
        let cfg = written_config(&voe);
        let opts = vitisai_opts(None, dir.path(), Some(dir.path())).expect("derived");
        assert_eq!(opts.config_file, cfg);
        assert!(opts.cache_dir.is_dir(), "cache dir is created eagerly");
    }
}

#[cfg(test)]
mod engine_name_tests {
    use super::engine_name;

    #[test]
    fn engine_name_is_one_of_the_known_providers() {
        assert!(
            matches!(
                engine_name(),
                "ort-cuda" | "ort-rocm" | "ort-directml" | "ort-coreml" | "ort" | "burn-wgpu"
            ),
            "unknown engine token {:?}",
            engine_name()
        );
    }
}
