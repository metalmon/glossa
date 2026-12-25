//! glossa — a document search engine: index a corpus, retrieve from it, read what a hit points at,
//! and keep the index current without writing that loop yourself.
//!
//! This crate is both the library behind the `kb` binary and a library a host can embed. The
//! difference is one cargo feature: `server` carries the MCP/HTTP surface and its async runtime, and
//! a host that has its own runtime takes `default-features = false` instead.
//!
//! **Start at `docs/embedding.md`** — what a host gets, what it has to do itself, and the two
//! arguments that are easy to pass wrong.
//!
//! The four things a host does:
//!
//! - **Index**: [`index::store::index_dir`], or [`index::store::index_dir_at`] for several roots or
//!   a state directory off the corpus.
//! - **Retrieve**: [`retrieve::rerank::retrieve`] — the entry `kb search`, the MCP `search` tool and
//!   the eval harness all share, so all three agree on order.
//! - **Read**: [`read::read_doc_text`], [`read::nth_chunk`], [`read::extract_images`].
//! - **Stay fresh**: [`index::freshness::Freshness`], and with the `watch` feature
//!   [`index::watch::start`] so an edit reaches the index in seconds rather than at the interval.

pub mod audit;
pub mod cli_fmt;
pub mod config;
pub mod config_util;
pub mod convert;
pub mod default_ignore;
// Test infrastructure, not product API: it must be `pub` because integration tests link this
// library as an external crate (so they cannot see `#[cfg(test)]` items) and `kbx` lives in a
// different crate entirely — three call sites that can only share code through public surface.
#[doc(hidden)]
pub mod doc_lint;
pub mod extract;
pub mod fdq;
pub mod fs_detect;
pub mod gate;
pub mod glob;
pub mod graph;
pub mod grep;
pub mod http_scorer;
pub mod index;
pub mod json_util;
pub mod mcp_auth;
pub mod model;
pub mod ontology_templates;
pub mod prompts;
pub mod query;
pub mod read;
pub mod retrieve;
pub mod root;
pub mod search;
pub mod serve_guard;
pub mod tables;
pub mod tools;
pub mod trace;
pub mod walk;

// The server half. Everything here exists to run `kb mcp`/`kb serve` (or the Windows service that
// wraps them), and all of it is async — these are the modules that pull in tokio, rmcp, axum and
// tower. A build without `server` is a library for indexing, retrieval and the graph; `tools` and
// its registry stay available, because the agent tools are not the transport that serves them.
#[cfg(feature = "server")]
pub mod conn_cap;
#[cfg(feature = "server")]
pub mod http_metrics;
// NOT behind `server`, except for its one tokio-dependent function (see the module). `tracing` is
// not behind the feature either, so glossa emits events for an embedded host — but with the whole
// module gated, that host could reach neither `RELOAD_HANDLE` nor `apply_from_file`, and so could
// not change the level of those events at runtime. The cost was real: a host linked glossa with no
// subscriber at all, and every warning glossa writes — "holding stale index (possible unmounted
// network share)" included — went nowhere.
pub mod logreload;
#[cfg(feature = "server")]
pub mod mcp;
#[cfg(feature = "server")]
pub mod sdnotify;
#[cfg(feature = "server")]
pub mod service;
#[cfg(feature = "server")]
pub mod service_cli;
#[cfg(feature = "server")]
pub mod session_idle;
#[cfg(feature = "server")]
pub mod tz_export;

#[cfg(feature = "notebook")]
pub mod notebook;

#[cfg(feature = "constraint")]
pub mod constraint_adapter;

#[cfg(feature = "tls")]
pub mod tls;

/// Version string shown by `kb --version` / `kbx --version`, with the compiled NLI inference engine
/// AND its execution provider appended, so a binary self-reports exactly which build it is:
/// `ort-cuda`, `ort-directml`, `ort-coreml`, `ort` (CPU), `burn-wgpu`, or `none`.
///
/// The EP is part of this string on purpose. `release.yml` ships two different Windows prod
/// artifacts from the same platform — `engine: ort` (`--features nli-directml`) and
/// `engine: cuda13` (`--features nli-cuda`) — and both used to print the identical
/// `(nli engine: ort)`. The deploy procedure's "verify `--version` before the swap" step therefore
/// could not tell them apart, so a DirectML build could silently replace a CUDA one and downgrade
/// GPU inference with nothing in the output to show it. Runtime EP selection still belongs to
/// `kbx nli check`; this reports what was COMPILED IN.
/// Whether THIS build of glossa carries the reasoning graph.
///
/// A downstream crate cannot answer this with `cfg!(feature = "graph")` — that asks about its own
/// features, not ours — so it has to be exported. Without it a dependent hardcodes `true` and is
/// right only until someone sets `default-features = false` on glossa, at which point the constant
/// becomes a silent lie about the tool surface it builds.
pub const HAS_GRAPH: bool = cfg!(feature = "graph");

pub fn version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| format!("{} (nli engine: {})", env!("CARGO_PKG_VERSION"), engine()))
}

/// Ask the crate that OWNS the execution provider. glossa's own features cannot see the EP: a top
/// crate may enable it on `glossa-nli` while enabling only `nli-dynamic` here — which is exactly how
/// `kb` printed `ort-cuda` and `kbx` printed plain `ort` from the same cuda13 artifact.
///
/// Every EP feature on this crate implies one of these three (`nli-cuda`/`nli-rocm` => `nli-dynamic`,
/// `nli-directml`/`nli-coreml` => `nli`; see `[features]` in Cargo.toml), so this gate is exactly the
/// set of builds in which `glossa-nli` is linked at all.
#[cfg(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn"))]
fn engine() -> &'static str {
    glossa_nli::engine_name()
}
#[cfg(not(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn")))]
fn engine() -> &'static str {
    "none"
}

/// Serializes tests that mutate process-global environment variables (`std::env::set_var`/
/// `remove_var`). Rust runs tests concurrently in one process, so without this they race.
/// `into_inner()` recovers the guard if a holder panicked (a failed test must not poison it).
/// Every env-mutating test must hold this for its whole body:
/// `let _env = crate::TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());`
#[cfg(test)]
pub(crate) static TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert!(!version().is_empty());
    }

    /// Review Focus 5: with no NLI feature the glossa-nli dep is not linked at all, so `version()`
    /// must fall back rather than call into a crate that is absent.
    #[cfg(not(any(feature = "nli", feature = "nli-dynamic", feature = "nli-burn")))]
    #[test]
    fn version_engine_is_none_without_an_nli_feature() {
        assert!(version().ends_with("(nli engine: none)"), "{}", version());
    }

    /// The engine suffix must always be present and must name one of the known engines. A missing
    /// or mistyped `cfg` arm would otherwise surface only as a deploy-time surprise — which is the
    /// exact failure this string exists to prevent (two Windows prod artifacts that printed the
    /// same `ort` and could silently replace one another).
    #[test]
    fn version_names_a_known_engine() {
        let v = version();
        let (_, engine) = v
            .split_once("(nli engine: ")
            .unwrap_or_else(|| panic!("version must carry the engine suffix: {v}"));
        let engine = engine.trim_end_matches(')');
        assert!(
            matches!(
                engine,
                "ort-cuda"
                    | "ort-rocm"
                    | "ort-directml"
                    | "ort-coreml"
                    | "ort"
                    | "burn-wgpu"
                    | "none"
            ),
            "unknown engine token {engine:?} in version string {v:?}"
        );
    }
}
