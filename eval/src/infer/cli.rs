//! `kbi` serve arguments (serve is the default — bare `kbi <flags>`). Pure clap struct (no ORT),
//! so it compiles in every build.
use std::path::{Path, PathBuf};

use clap::Args;

/// The precision `kbi` serves when no `--*-variant` is given. Named, not spelled twice in the
/// attributes below, because `kbx download`'s own default is asserted against THIS constant: the
/// convenient download path must fetch what production loads, and a copied literal is how those two
/// drift apart without anything failing.
pub const DEFAULT_VARIANT: &str = "fp16";

/// Flags for the `kbi` server (serve is the default) — and, via the service runner, the installed service.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Local NLI model dir (skips download). If absent and `--nli-repo` is set, the variant is
    /// fetched into the cache dir.
    #[arg(long = "nli-model-dir")]
    pub nli_model_dir: Option<PathBuf>,
    /// HF repo to auto-download the NLI model from when `--nli-model-dir` is absent.
    #[arg(long = "nli-repo")]
    pub nli_repo: Option<String>,
    /// NLI precision variant to fetch: fp32|fp16|int8 (default fp16, prod).
    #[arg(long = "nli-variant", default_value = DEFAULT_VARIANT)]
    pub nli_variant: String,
    /// Local reranker model dir (skips download).
    #[arg(long = "rerank-model-dir")]
    pub rerank_model_dir: Option<PathBuf>,
    /// HF repo to auto-download the reranker from when `--rerank-model-dir` is absent.
    #[arg(long = "rerank-repo")]
    pub rerank_repo: Option<String>,
    /// Reranker precision variant: fp32|fp16|int8 (default fp16).
    #[arg(long = "rerank-variant", default_value = DEFAULT_VARIANT)]
    pub rerank_variant: String,
    /// Cache dir for auto-downloaded models and for the NPU's compiled subgraphs. Default: a
    /// per-user location (`$XDG_CACHE_HOME/glossa`, `%LOCALAPPDATA%\glossa`, or
    /// `$HOME/.cache/glossa`) — never a shared temp path, because what lands here is loaded and
    /// executed. On a deployment with a models directory of its own, point this at it.
    #[arg(long = "cache-dir")]
    pub cache_dir: Option<PathBuf>,
    /// Entailment softmax class index for the NLI model (from its id2label).
    #[arg(long = "nli-entail-index", default_value_t = 0)]
    pub entail_index: usize,
    /// Bind address. Default 127.0.0.1:8071 — NOT 8080 (that is the Glossa MCP's own default).
    #[arg(long, env = "GLOSSA_INFER_BIND", default_value = "127.0.0.1:8071")]
    pub bind: String,
    /// Device: `cpu` | `cuda` | `directml` | `rocm` | `vitisai` (default: `cpu`). Naming a GPU
    /// device adds an automatic CPU fallback (e.g. `--device cuda` runs on the GPU, falling back to
    /// CPU). `vitisai` is the AMD XDNA2 NPU: its compiled subgraphs go under `--cache-dir` (or
    /// `GLOSSA_VERIFY_NLI_VITISAI_CACHE`), and it takes neither `--gpu-id` nor `--gpu-mem-mb`.
    #[arg(long = "device")]
    pub device: Option<String>,
    /// GPU device id the provider binds to.
    #[arg(long = "gpu-id")]
    pub gpu_id: Option<i32>,
    /// GPU arena memory cap (MB) for the provider.
    #[arg(long = "gpu-mem-mb")]
    pub gpu_mem_mb: Option<usize>,
    /// Per-batch token budget for the reranker session (default: one row per batch). A batch's peak
    /// stays RESIDENT for the life of the process, so this is a memory decision, not only a speed
    /// one; `kbi fit` measures what it buys on this device.
    #[arg(long = "rerank-batch-tokens")]
    pub rerank_batch_tokens: Option<usize>,
    /// Per-batch token budget for the NLI session (default: one row per batch). Two engines on one
    /// card cost the SUM of their batch peaks.
    #[arg(long = "nli-batch-tokens")]
    pub nli_batch_tokens: Option<usize>,
    /// Measure the batch budget on this device at startup — after the socket binds, while /health is
    /// still 503 — and serve at what it finds. Writes nothing: a server that fits itself must not
    /// mutate anything on disk. Costs the sweep's own peak, which stays resident.
    #[arg(long = "fit")]
    pub fit: bool,
    /// Ceiling on the startup sweep, in rows per batch.
    #[arg(long = "fit-max-rows", default_value_t = 32)]
    pub fit_max_rows: usize,
    /// Bearer api-key required on every request (except /health, /ready).
    #[arg(long = "api-key", env = "GLOSSA_INFER_API_KEY")]
    pub api_key: Option<String>,
    /// File whose first non-comment line is the Bearer api-key.
    #[arg(long = "api-key-file")]
    pub api_key_file: Option<PathBuf>,
    /// Allow a non-loopback bind without an api-key (otherwise refused).
    #[arg(long, env = "GLOSSA_INFER_INSECURE")]
    pub insecure: bool,
    /// TLS certificate chain (PEM). Set together with `--tls-key` to serve HTTPS; certs hot-reload
    /// on file change. A TLS bind satisfies the non-loopback interlock (auth-at-transport).
    #[arg(long = "tls-cert", env = "GLOSSA_INFER_TLS_CERT")]
    pub tls_cert: Option<PathBuf>,
    /// TLS private key (PEM). Required together with `--tls-cert`.
    #[arg(long = "tls-key", env = "GLOSSA_INFER_TLS_KEY")]
    pub tls_key: Option<PathBuf>,
    /// Client-CA bundle (PEM): require and verify client certificates (mTLS). Ignored without TLS.
    #[arg(long = "tls-client-ca", env = "GLOSSA_INFER_TLS_CLIENT_CA")]
    pub tls_client_ca: Option<PathBuf>,
    /// Hard cap on concurrent in-flight requests; over it ⇒ HTTP 429. Unset ⇒ no cap (requests
    /// queue on the model session).
    #[arg(long = "max-concurrency")]
    pub max_concurrency: Option<usize>,
    /// Max request body size (bytes).
    #[arg(long = "max-body-bytes", default_value_t = 4 * 1024 * 1024)]
    pub max_body_bytes: usize,
    /// Allowed `Host` header value(s); repeat to allow several. Empty ⇒ any Host (default). A
    /// request whose Host is not on a non-empty list gets 403 (DNS-rebinding / Host-confusion guard).
    #[arg(long = "allowed-host")]
    pub allowed_host: Vec<String>,
    /// CORS allowed origin(s); repeat to allow several. Empty ⇒ permissive (`Any`, no credentials).
    #[arg(long = "cors-allow-origin")]
    pub cors_allow_origin: Vec<String>,
    /// Per-request timeout in seconds; a request exceeding it gets HTTP 408 (default 60). The 408
    /// is returned to the client, but in-flight model compute (a `spawn_blocking` forward pass) is
    /// not cancellable and runs to completion, so a timeout frees the response, not the GPU.
    #[arg(long = "request-timeout-secs", default_value_t = 60)]
    pub request_timeout_secs: u64,
    /// Internal: launched under the Windows Service control manager.
    #[arg(long = "windows-service", hide = true)]
    pub windows_service: bool,
    /// Internal: the SCM service name.
    #[arg(long = "service-name", hide = true)]
    pub service_name: Option<String>,
}

/// The per-user cache root, chosen from whichever of the three locations the platform sets. Pure,
/// so the choice is pinned by a test rather than by the machine running it.
///
/// There is deliberately no fallback to the shared temp dir. What lands here is model weights —
/// files this process loads and executes — and a predictable path under a world-writable directory
/// can be pre-created as a symlink or pre-seeded by any other user on the host. Better to refuse
/// and name `--cache-dir` than to download several hundred megabytes somewhere anyone can reach.
fn default_cache_dir_from(
    xdg_cache_home: Option<&Path>,
    local_app_data: Option<&Path>,
    home: Option<&Path>,
) -> anyhow::Result<PathBuf> {
    if let Some(p) = xdg_cache_home {
        return Ok(p.join("glossa"));
    }
    if let Some(p) = local_app_data {
        return Ok(p.join("glossa"));
    }
    if let Some(p) = home {
        return Ok(p.join(".cache").join("glossa"));
    }
    anyhow::bail!(
        "no per-user cache directory could be determined (XDG_CACHE_HOME, LOCALAPPDATA and HOME \
         are all unset): pass --cache-dir. Downloaded model weights are loaded and executed, so \
         they are not written to a shared location."
    )
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

impl ServeArgs {
    /// The download cache dir: explicit `--cache-dir`, else the per-user default (see
    /// [`default_cache_dir_from`]). Fallible, because "nowhere safe to put it" is an answer.
    pub fn cache_dir(&self) -> anyhow::Result<PathBuf> {
        if let Some(d) = self.cache_dir.clone() {
            return Ok(d);
        }
        default_cache_dir_from(
            env_path("XDG_CACHE_HOME").as_deref(),
            env_path("LOCALAPPDATA").as_deref(),
            env_path("HOME")
                .or_else(|| env_path("USERPROFILE"))
                .as_deref(),
        )
    }

    /// The RESOLVED Bearer key (see [`resolve_key`]). Use its `.is_some()` for the interlock's
    /// `has_auth` — a named-but-empty `--api-key-file` must NOT count as auth.
    pub fn effective_auth(&self) -> anyhow::Result<Option<String>> {
        resolve_key(self.api_key.as_deref(), self.api_key_file.as_deref())
    }

    /// Validated TLS paths: `Some((cert, key, client_ca))` only when BOTH `--tls-cert` and
    /// `--tls-key` are given (optionally with `--tls-client-ca` for mTLS); giving only one is a
    /// config error. `None` ⇒ plain HTTP. Returns paths (not `glossa::tls::TlsFiles`) so this stays
    /// in the always-compiled clap struct — the `glossa::tls` type is only referenced in the
    /// feature-gated serve path, which builds `TlsFiles` from these paths.
    #[allow(clippy::type_complexity)]
    pub fn tls_paths(&self) -> anyhow::Result<Option<(PathBuf, PathBuf, Option<PathBuf>)>> {
        match (&self.tls_cert, &self.tls_key) {
            (Some(cert), Some(key)) => Ok(Some((
                cert.clone(),
                key.clone(),
                self.tls_client_ca.clone(),
            ))),
            (None, None) => Ok(None),
            _ => anyhow::bail!("--tls-cert and --tls-key must be given together"),
        }
    }
}

/// Resolve the Bearer key: inline `--api-key` wins; else the first non-blank, non-`#` line of
/// `--api-key-file`. A key-file that is named but resolves empty is a config ERROR (`Err`) — not a
/// silent "no auth", which would let the non-loopback interlock pass on a public bind.
pub fn resolve_key(
    api_key: Option<&str>,
    api_key_file: Option<&std::path::Path>,
) -> anyhow::Result<Option<String>> {
    if let Some(k) = api_key {
        return Ok(Some(k.to_string()));
    }
    let Some(f) = api_key_file else {
        return Ok(None);
    };
    let content = std::fs::read_to_string(f)?;
    match content
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
    {
        Some(k) => Ok(Some(k.to_string())),
        None => anyhow::bail!(
            "--api-key-file {} has no key (every line blank or a # comment)",
            f.display()
        ),
    }
}

/// Build the [`glossa::service::ServiceSpec`] for a `kbi` service: the given serve flags
/// (repos/device/bind/…) — `kbi` serves by default, so there is NO `serve` prefix. The
/// `--windows-service`/`--service-name` flags are **not** baked in: they are what an SCM-launched
/// process routes on, and `ServiceSpec::scm_launch_args` adds them at install time on Windows, so a
/// systemd unit's `ExecStart` stays the plain serve command line. `program` is the `kbi` executable
/// path.
pub fn infer_service_spec(
    name: &str,
    program: PathBuf,
    serve_args: &[String],
) -> glossa::service::ServiceSpec {
    let args: Vec<String> = serve_args.to_vec();
    glossa::service::ServiceSpec {
        name: name.to_string(),
        display_name: format!("Glossa kbi ({name})"),
        description: format!("Glossa kbi — NLI + reranker HTTP scorer ({name})"),
        program,
        args,
        watchdog: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_key_bails_on_empty_or_comment_only_file() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("k.txt");
        std::fs::write(&f, "# just a comment\n\n   \n").unwrap();
        assert!(resolve_key(None, Some(&f)).is_err());
    }

    #[test]
    fn resolve_key_reads_first_real_line() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("k.txt");
        std::fs::write(&f, "# c\nsekret\nignored\n").unwrap();
        assert_eq!(
            resolve_key(None, Some(&f)).unwrap(),
            Some("sekret".to_string())
        );
    }

    #[test]
    fn resolve_key_inline_wins_and_none_when_absent() {
        assert_eq!(resolve_key(Some("k"), None).unwrap(), Some("k".to_string()));
        assert_eq!(resolve_key(None, None).unwrap(), None);
    }

    #[test]
    fn infer_service_spec_bakes_serve_and_service_flags() {
        let s = infer_service_spec(
            "glossa-scorer",
            "C:/bin/kbi.exe".into(),
            &[
                "--rerank-repo".into(),
                "sshalimov04/ru-reranker-edge-150m".into(),
                "--bind".into(),
                "127.0.0.1:8071".into(),
            ],
        );
        // kbi serves by default — NO `serve` prefix; the baked args start with the serve flags.
        assert!(!s.args.iter().any(|a| a == "serve"));
        assert!(s.args.starts_with(&[
            "--rerank-repo".to_string(),
            "sshalimov04/ru-reranker-edge-150m".to_string()
        ]));
        // Not baked into the spec: added per-platform at install time (a systemd unit must not
        // carry a flag that turns off signal handling).
        assert!(!s.args.iter().any(|a| a == "--windows-service"));
        let scm = s.scm_launch_args();
        assert!(scm.iter().any(|a| a == "--windows-service"));
        assert!(scm
            .windows(2)
            .any(|w| w == ["--service-name", "glossa-scorer"]));
    }

    #[test]
    fn the_default_cache_dir_is_per_user_and_never_a_shared_temp_path() {
        use std::path::Path;
        let xdg = Path::new("/home/u/.cache");
        let lad = Path::new("C:/Users/u/AppData/Local");
        let home = Path::new("/home/u");
        assert_eq!(
            default_cache_dir_from(Some(xdg), None, Some(home)).unwrap(),
            xdg.join("glossa")
        );
        assert_eq!(
            default_cache_dir_from(None, Some(lad), None).unwrap(),
            lad.join("glossa")
        );
        assert_eq!(
            default_cache_dir_from(None, None, Some(home)).unwrap(),
            home.join(".cache").join("glossa")
        );
        // With nothing to derive from it is an ERROR, not a fixed path under the shared temp dir:
        // what lands in this directory is model weights, which are loaded and executed, and on a
        // multi-user host anyone can pre-create or pre-seed a predictable temp path.
        let err = default_cache_dir_from(None, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--cache-dir"), "{err}");
        assert!(!err.contains("temp"), "{err}");
    }
}
