use crate::graph::ontology::Ontology;
use crate::graph::store::GraphStore;
#[cfg(test)]
use crate::index::store::index_dir;
use crate::root::Root;
use base64::Engine as _;
use parking_lot::Mutex;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock as Content, ProtocolVersion, ResourceContents, ServerCapabilities,
    ServerInfo,
};
use rmcp::{tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Process-global count of tool-handler panics caught by the dispatch barrier (rare event).
/// Rendered by `metrics_text` as `glossa_tool_panics_total`. A static (not a server field) so
/// every cloned per-session `GlossaServer` shares the same count.
static TOOL_PANICS: AtomicU64 = AtomicU64::new(0);

/// Build `search`'s per-hit anti-loop signal ids: the stable, distinct `path#ord` — the same
/// copy-ready chunk reference the result body renders. `location` is display-only and now empty
/// for PDF/split-text chunks, so keying on it would collapse every PDF hit's id to `""` and
/// Hard ceiling on a `search` window, whatever the caller asks for.
///
/// Retrieval now `stat`s every pool document to decide whether it is stale — 52 ms apiece on the
/// measured share — so an unbounded window turns one query into minutes of filesystem work. The
/// configured default stays whatever `search_limit_or_default` says; this only stops an outlier.
const MAX_SEARCH_LIMIT: usize = 200;

/// What a lazy reindex managed before `read`/`get_source_file` take their snapshot.
///
/// The middle row of the spec's drop rule. `search` can DROP a hit it cannot refresh because it has
/// others; `read` has only the chunk it was asked for, so dropping it would be refusing to answer.
/// It answers from the stale chunk instead — and SAYS SO, because an answer presented as current
/// when it is not is the one outcome worse than a caveat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Freshness {
    /// Either unchanged on disk, or reindexed before the answer was taken.
    Fresh,
    /// Changed on disk and NOT reindexed in time — a peer held the lock, the budget ran out, or the
    /// file could not be stat'd at all.
    StaleUnrefreshed,
}

impl Freshness {
    fn from_refresh(done: &crate::index::worker::Done, rel: &str) -> Self {
        match done {
            // `Ran` with the document in `held` means the batch declined to touch it (a transient
            // read failure), so the served chunk is still the old one.
            crate::index::worker::Done::Ran(o) if !o.held.iter().any(|h| h == rel) => {
                Freshness::Fresh
            }
            _ => Freshness::StaleUnrefreshed,
        }
    }

    /// The caveat to append, or empty when there is nothing to say.
    pub(crate) fn caveat(self) -> &'static str {
        match self {
            Freshness::Fresh => "",
            Freshness::StaleUnrefreshed => {
                "\n\n⚠ this document changed on disk and could not be re-indexed in time — the text above is the previously indexed version"
            }
        }
    }
}

/// degenerate the Repeat/Streak tracker.
fn search_signal_ids(hits: &[crate::index::store::RankedHit]) -> Vec<String> {
    hits.iter()
        .map(|h| format!("{}#{}", h.path, h.ord))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Reader,
    Editor,
    Full,
}

#[derive(Clone)]
pub struct GlossaServer {
    /// The corpus roots this server reads from (content: search/grep/read/glossary evidence).
    roots: Vec<Root>,
    /// Base directory for on-disk state: `.glossa/` (index, graph store, notes, locks). May be
    /// separate from every corpus root (network-share corpus + local state) or, in the back-compat
    /// co-located default, identical to the single root's path.
    state_base: PathBuf,
    /// The serving profile (Reader/Editor/Full). Stored because the `verify` handler projects its
    /// response by profile (terse for Reader, full diagnostic for Editor/Full); `new()` also uses it
    /// to gate tool visibility.
    profile: Profile,
    tool_router: ToolRouter<Self>,
    trace: crate::trace::TraceLog,
    /// Set when a freshen reindexed something — derived layer (closure/SIMILAR +
    /// community/centrality) is stale until debounced `generalize` runs (off the read hot path).
    dirty: Arc<AtomicBool>,
    /// Epoch-ms of the last indexing change — the debounce clock for the maintenance loop.
    last_change: Arc<AtomicU64>,
    /// Raised by a filesystem watcher when something changed on disk; read by the maintenance loop,
    /// which pulls its next pass in rather than running one here. Present in every build — see
    /// `index::freshness::EventFlag` — and never raised when nothing watches.
    event_flag: crate::index::freshness::EventFlag,
    /// Count of in-flight synchronous `freshen_now` calls (concurrent read tools + the startup
    /// warm-up). A counter, not a flag, so overlapping freshens don't clear each other early —
    /// surfaced as the `glossa_indexing` metrics gauge (1 when any freshen is running).
    indexing: Arc<AtomicUsize>,
    /// Transient network-read failures observed on the LAST freshen pass (gauge — overwritten each
    /// pass by `freshen_now`, not accumulated).
    transient_failures_last_pass: Arc<AtomicU64>,
    /// Cumulative permanent read/parse skips since process start (counter — monotonically added by
    /// `freshen_now` from each pass's `IndexStats::permanent_skips`).
    permanent_skips_total: Arc<AtomicU64>,
    /// Roots currently held back by the Task 8 empty-mount guard (gauge — overwritten each pass by
    /// `freshen_now` from `IndexStats::empty_mount_holds`).
    empty_mount_holds: Arc<AtomicU64>,
    /// Set true once the FIRST freshen completes; surfaced as `glossa_index_warm` and consumed by
    /// ops docs (queries may return empty until then).
    index_warm: Arc<AtomicBool>,
    /// Raised when the process is shutting down, so an in-flight pass unwinds instead of being
    /// waited out or killed. Lives on the server rather than in the loop because the `Freshener`
    /// that reads it is built with the server, and because SIGHUP's pass gets the same courtesy.
    stop: Arc<AtomicBool>,
    /// Why the last freshen pass did not complete, when it did not — `Contended` or `Failed`.
    ///
    /// Exists because `index_warm` alone cannot tell "no pass has completed YET" from "passes keep
    /// failing", and those need opposite words: the first clears itself, the second does not, and
    /// telling a caller to be patient about a broken mount is the same inverted answer this gate is
    /// here to prevent. Cleared by a pass that runs.
    last_pass_failure: Arc<Mutex<Option<String>>>,
    /// Runs the freshness pass. Built for a BACKGROUND pass: discovery to convergence, no wait for
    /// the index lock, and the stop flag above — see `maintenance_loop`, which is now the only
    /// thing that drives it on a schedule, and SIGHUP, which drives it on demand.
    ///
    /// This face passes `None` as the reader to swap, because `mark_dirty` below does the swap AND
    /// stamps the debounce clock the loop waits on before `generalize`; handing the reader here as
    /// well would open a second `DocIndex` per changed pass for nothing.
    ///
    /// The prose that used to sit here described a `last_freshen_ms` field that no longer exists
    /// and a behaviour that no longer happens — a per-read-tool window gating a stat-walk on every
    /// call. Both went when freshness moved off the serving path.
    freshener: Arc<crate::index::freshen::Freshener>,
    /// When true, `read` tool strips all image content from responses.
    no_image: bool,
    /// Mirrors `ToolContext::graph_on` (`!flags.no_graph`): whether the graph-backed surface is
    /// live for this server. Needed OUTSIDE the catalog because one non-graph tool now reads the
    /// graph: a zero-result `search` may point at it (`recovery::graph_pointer_for_empty_search`).
    /// Without this, `--no-graph` would keep the pointer running and the flag would leak again, the
    /// way `graph_stats` already does.
    graph_on: bool,
    /// In-process cache of `manifest.json`, invalidated by the file's mtime.
    /// The one indexing worker for this process. Every write to the index goes through it, so the
    /// eight sites that used to each decide what to do about a held `index.lock` now submit work
    /// and learn what happened to it.
    worker: Arc<crate::index::worker::Worker>,
    /// How long a call that must have the FRESH text waits for its own refresh — see
    /// [`crate::index::worker::read_refresh_budget`], which this snapshots at construction.
    ///
    /// A field rather than a call at each site because `GLOSSA_READ_REFRESH_MS` is process-wide:
    /// a test that shrank it to prove the bound is honoured also shrank it for every sibling test
    /// running in parallel, and `TEST_ENV_LOCK` only serializes tests that take it — the ones that
    /// merely READ env-dependent behaviour do not. With the budget on the server, such a test sets
    /// its own and poisons nothing.
    read_budget: Duration,
    /// HTTP request metrics (streamable-http): shared with the axum middleware, rendered by
    /// `metrics_text`. Inert under stdio (no middleware records into it).
    http: Arc<crate::http_metrics::HttpMetrics>,
    /// Per-SESSION anti-loop signal tracker (repeat/streak/plateau) over the retrieval tools —
    /// see `crate::tools::retrieval_progress::ReaderSignals`. One stdio process IS one session,
    /// so `new()` here is already correct; the streamable-http factory (`main.rs`,
    /// `serve_streamable_http`) must give each NEW session its own fresh tracker rather than
    /// sharing this `Arc` via `clone()` — see the factory closure's override there.
    pub signals: Arc<Mutex<crate::tools::retrieval_progress::ReaderSignals>>,
    /// Whether the anti-loop dedup is active for this server (`--dedup`). When false (the default),
    /// `apply_signals` is a pure pass-through and the `signals` tracker is never consulted. A
    /// per-call `raw` arg bypasses even when this is true (display/programmatic fetches).
    pub dedup_enabled: bool,
    /// The shared retrieval snapshot ([`crate::graph::handle::GraphHandle`]): the graph store, doc
    /// index, and pre-warmed CSR, built once and swapped on a corpus change (RCU). Every read tool
    /// loads it lock-free instead of re-opening per call. An `Arc` around the `ArcSwapOption` is
    /// essential: the streamable-http factory `clone()`s this whole struct per session (see
    /// `main.rs::serve_streamable_http`), so ONLY an `Arc` cell is shared across all sessions — a
    /// bare `ArcSwapOption` field would give each session its own, defeating the shared handle.
    /// `empty()` at startup; built lazily on first `handle()` (keeps `new()` infallible). The handle
    /// self-freshens (live SQLite reads; self-invalidating PPR/CSR caches; auto-reloading tantivy
    /// reader), so it is built once and never proactively rebuilt on the request path.
    cell: Arc<arc_swap::ArcSwapOption<crate::graph::handle::GraphHandle>>,
    /// Serializes the ONE-TIME lazy build of `cell` (double-checked in `handle()`), so a burst of
    /// concurrent first requests builds a single handle instead of each opening the store/index (and,
    /// under `engine = mmap`, racing on the CSR file writes). Uncontended after the first build — the
    /// hot path is a lock-free `cell.load_full()` and never touches this mutex.
    build_lock: Arc<Mutex<()>>,
    /// mtime-gated cache of the parsed `.glossa/ontology.toml` (§3). `mtime` and `ont` are published
    /// together as ONE `Arc<OntologyCacheEntry>` swap so a concurrent reader can never observe a new
    /// mtime paired with a stale `Ontology` (or vice versa) — seeing the entry at all means both
    /// fields came from the same `store()`. See `ontology()` for the re-check-after-parse protocol.
    ontology_cache: Arc<arc_swap::ArcSwapOption<OntologyCacheEntry>>,
}

/// One atomically-published snapshot of the ontology cache: the file mtime (secs) a parse observed
/// immediately BEFORE parsing, paired with the `Ontology` that parse produced. Never published unless
/// a re-stat immediately AFTER the parse still reads the same mtime (R-C6) — otherwise the file
/// changed mid-parse and the parsed value is stale, so it is handed to the caller but not cached.
struct OntologyCacheEntry {
    mtime: u64,
    ont: Arc<Ontology>,
}

#[cfg(test)]
thread_local! {
    /// Test-only seam (fix-round-1 regression guard): lets a test deterministically simulate "the
    /// ontology file changed between the pre-parse stat and the post-parse re-stat" — the interleaving
    /// that used to let a stale parse win the cache — without racing real threads. `None` (the
    /// default) is a no-op; each test that installs a hook is responsible for clearing it afterward.
    /// Thread-local because the libtest harness runs every `#[test]` on its own thread, so tests that
    /// don't touch this never observe another test's hook.
    static ONTOLOGY_AFTER_PARSE_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        std::cell::RefCell::new(None);
}

#[cfg(test)]
fn run_ontology_after_parse_hook() {
    ONTOLOGY_AFTER_PARSE_HOOK.with(|h| {
        if let Some(f) = h.borrow_mut().as_mut() {
            f();
        }
    });
}

/// Launch-time tool-gating flags, bundled so `GlossaServer::new` doesn't grow a tail of positional
/// bools. All default off (every capability on); each `no_*` withholds one. Set from CLI args.
#[derive(Clone, Copy, Default)]
pub struct ServerFlags {
    /// Withhold the graph-authoring/navigation tools and `purge` (`--no-graph`). NOT a read-only
    /// switch: `graph_stats` carries no graph gate and still answers, and notebook writes
    /// (`note`/`del`) are gated separately and survive it too.
    pub no_graph: bool,
    /// Withhold image delivery from `read` (images are opt-in via `--vision`).
    pub no_image: bool,
    /// Withhold `get_source_file` (original-file delivery is opt-in via `--source-file`).
    pub no_source_file: bool,
    /// Enable the retrieval anti-loop dedup (`--dedup`, env `GLOSSA_MCP_DEDUP`). Off by default —
    /// see `config::defaults::DEDUP`. When off, `apply_signals` is a pure pass-through.
    pub dedup: bool,
}

impl GlossaServer {
    pub fn new(
        roots: Vec<Root>,
        state_base: PathBuf,
        profile: Profile,
        trace: bool,
        flags: ServerFlags,
    ) -> Self {
        let mut router = Self::tool_router();
        // Single source of truth for the advertised surface: build the launch context and let the
        // tool catalog (src/tools/registry.rs) decide which routes stay and how their schemas are
        // shaped. This replaces the per-site profile / no_graph / no_source_file / no_image / verify /
        // notebook-cfg / constraint-cfg disable blocks and the tool-set constants that used to live
        // here — every gate below is now encoded in the catalog's `Gate`/`Shape` metadata.
        let (ctx, nli_dylib_missing) = {
            use crate::tools::registry::{FeatureSet, Tier, ToolContext};
            let glossa_dir = state_base.join(".glossa");
            let cfg = crate::gate::VerifyConfig::resolve(&glossa_dir);
            let nli_dylib_missing = cfg.nli_scorer_known_unavailable();
            let ctx = ToolContext {
                profile: match profile {
                    Profile::Reader => Tier::Reader,
                    Profile::Editor => Tier::Editor,
                    Profile::Full => Tier::Full,
                },
                graph_on: !flags.no_graph,
                // `mode = "ac"` needs no scorer and is unaffected (`nli_scorer_known_unavailable`
                // is false for it). A corpus asking for nli/combined whose in-process scorer can't
                // load — the dylib-missing case this fix is for — must not advertise `verify`: the
                // gate would silently run ac-only while reporting the configured mode (owner's call,
                // 2026-11-29 — see docs/superpowers/specs/2026-11-29-nli-dylib-failure-is-not-an-abort-design.md).
                verify_available: cfg.enabled && cfg.is_calibrated() && !nli_dylib_missing,
                no_source_file: flags.no_source_file,
                no_image: flags.no_image,
                features: FeatureSet {
                    notebook: cfg!(feature = "notebook"),
                    constraint: cfg!(feature = "constraint"),
                    graph: cfg!(feature = "graph"),
                },
            };
            (ctx, nli_dylib_missing)
        };
        // Fail-closed exposure for the answer-grounding gate: `verify` is in the catalog (advertised
        // in every profile) but the catalog's Verify gate WITHHOLDS it until the corpus both enables
        // it and has a calibrated threshold. An uncalibrated `verify` could only ever return
        // `abstain` (`gate::decide` fails closed), so serving the route would be misleading — keep
        // the operator-facing warning here so the reason is still logged.
        if !ctx.verify_available {
            if nli_dylib_missing {
                tracing::warn!(
                    "[verify] disabled: {}",
                    crate::gate::ort_dylib_unavailable()
                        .map(|p| format!(
                            "ORT_DYLIB_PATH names a file that does not exist ({}) — fix the path \
                             or unset it; the gate runs ac-only until then (see `kbx nli check`)",
                            p.display()
                        ))
                        .unwrap_or_else(|| {
                            "the configured NLI scorer's ONNX Runtime dylib is unavailable"
                                .to_string()
                        })
                );
            } else {
                tracing::warn!(
                    "[verify] disabled: enable it (`[verify].enabled`) and calibrate a threshold \
                     (`[verify.threshold]`) first"
                );
            }
        }
        // Disable every compiled route the catalog does not keep for this context …
        let keep = crate::tools::registry::available_names(&ctx);
        let all: Vec<String> = router.map.keys().map(|k| k.to_string()).collect();
        for name in all {
            if !keep.contains(name.as_str()) {
                // disable_route takes `impl Into<Cow<'static, str>>`; pass the owned
                // String by value (Cow::Owned) — a &String borrow isn't 'static.
                router.disable_route(name);
            }
        }
        // … then override each kept Reader-tier route's input schema with the shaped CORE schema
        // (this subsumes the old one-off `no_image` patch that dropped `read`'s image fields).
        for rt in crate::tools::registry::resolve_tools(&ctx) {
            if let Some(route) = router.map.get_mut(rt.name) {
                let new_schema: rmcp::model::JsonObject =
                    serde_json::from_value(rt.core_schema).unwrap_or_default();
                route.attr.input_schema = Arc::new(new_schema);
            }
        }
        let trace = if trace {
            crate::trace::TraceLog::to_dir(&state_base)
        } else {
            crate::trace::TraceLog::disabled()
        };
        // Built before the literal moves `roots`/`state_base` into their fields.
        let stop = Arc::new(AtomicBool::new(false));
        // Three deliberate departures from the serving defaults, now that nobody waits on a pass:
        // - `until_converged`: the 3 s discovery budget exists to bound SERVING latency. Here it
        //   would only stop discovery short of the corpus, so a new file would surface after
        //   however many ticks discovery needs to reach its directory rather than after one.
        // - a lock timeout of zero: a serving call waits 3 s because it has one chance; the loop has
        //   a next tick, so waiting buys nothing and costs 3 s per tick against a peer that holds
        //   the lock for minutes. A contended tick is then one failed `try_lock`.
        // - the stop flag, so shutdown unwinds an in-flight pass instead of waiting it out.
        // SIGHUP shares all three, because it shares this `Freshener`. For the zero wait that is a
        // visible change -- "forcing a freshen" now answers "busy" at once instead of after 3 s --
        // and it is the better answer: against a peer holding the lock for minutes the wait failed
        // too, and the operator can press again.
        let dirty = Arc::new(AtomicBool::new(false));
        let last_change = Arc::new(AtomicU64::new(0));
        let cell: Arc<arc_swap::ArcSwapOption<crate::graph::handle::GraphHandle>> =
            Arc::new(arc_swap::ArcSwapOption::empty());
        let worker = Arc::new(crate::index::worker::Worker::spawn(
            roots.clone(),
            state_base.clone(),
        ));
        // `on_committed` carries `mark_dirty`'s WHOLE contract: the `last_change` stamp, the `dirty`
        // flag and the reader refresh. Only `dirty` gates the graph generalize pass (read at
        // `maintenance_due`, cleared in `run_maintenance`), so a hook wired to the reader swap alone
        // would stop generalize FOREVER with no symptom at the seam.
        //
        // It captures the three Arcs rather than a clone of the server: the worker is owned BY the
        // server, so a hook holding the server would be a cycle — the worker would never drop and
        // its thread would never join.
        {
            let dirty = dirty.clone();
            let last_change = last_change.clone();
            let cell = cell.clone();
            worker.on_committed(Arc::new(move || {
                last_change.store(crate::trace::now_ms(), Ordering::Relaxed);
                dirty.store(true, Ordering::Relaxed);
                if let Some(h) = cell.load_full() {
                    if let Err(e) = h.refresh_idx() {
                        tracing::warn!(
                            "search index refresh after an indexing job failed (serving may be stale until the next change): {e:#}"
                        );
                    }
                }
            }));
        }
        let freshener = Arc::new(
            crate::index::freshen::Freshener::new(roots.clone(), &state_base)
                .until_converged()
                .with_lock_timeout(std::time::Duration::ZERO)
                .with_cancel(stop.clone())
                // Route the pass through the worker: it then holds `index.lock` for the pass AND
                // for a search's urgent refresh, so the refresh cancels the pass instead of
                // spinning against it. Without this the two are separate lock-takers in one
                // process and the waiting search loses.
                .with_worker(worker.clone()),
        );
        // Built before the literal below moves `roots` and `state_base` into it.
        Self {
            roots,
            state_base,
            profile,
            tool_router: router,
            trace,
            dirty,
            last_change,
            event_flag: crate::index::freshness::EventFlag::new(),
            indexing: Arc::new(AtomicUsize::new(0)),
            transient_failures_last_pass: Arc::new(AtomicU64::new(0)),
            permanent_skips_total: Arc::new(AtomicU64::new(0)),
            empty_mount_holds: Arc::new(AtomicU64::new(0)),
            index_warm: Arc::new(AtomicBool::new(false)),
            stop: stop.clone(),
            last_pass_failure: Arc::new(Mutex::new(None)),
            freshener,
            no_image: flags.no_image,
            graph_on: !flags.no_graph,
            worker,
            read_budget: crate::index::worker::read_refresh_budget(),
            http: Arc::new(crate::http_metrics::HttpMetrics::default()),
            signals: Arc::new(Mutex::new(
                crate::tools::retrieval_progress::ReaderSignals::new(),
            )),
            dedup_enabled: flags.dedup,
            cell,
            build_lock: Arc::new(Mutex::new(())),
            ontology_cache: Arc::new(arc_swap::ArcSwapOption::empty()),
        }
    }

    /// The single `.glossa` anchor for all on-disk state (index, graph store, notes, locks) — the
    /// same value every STATE-side call in this file resolves against.
    pub fn state_dir(&self) -> &Path {
        &self.state_base
    }

    /// The first configured corpus root — used for logging / co-located link scope. Falls back to
    /// `state_base` if somehow there are none (defensive; every real server has at least one root).
    pub fn primary_root(&self) -> &Path {
        self.roots
            .first()
            .map(|r| r.path.as_path())
            .unwrap_or(&self.state_base)
    }

    /// The shared retrieval snapshot, built on first use and cached. Every request loads the SAME
    /// `Arc` lock-free; the bundled components self-freshen (see [`crate::graph::handle::GraphHandle`]),
    /// so a held snapshot serves current data. Shared across streamable-http sessions because the
    /// cell is an `Arc` cloned with the server.
    fn handle(&self) -> anyhow::Result<Arc<crate::graph::handle::GraphHandle>> {
        if let Some(h) = self.cell.load_full() {
            return Ok(h);
        }
        // Cold: serialize the one-time build so concurrent first requests don't each open the
        // store/index (or, under mmap, race on the CSR file writes). Double-checked: re-read the cell
        // under the lock in case another thread built it while we waited.
        let _guard = self.build_lock.lock();
        if let Some(h) = self.cell.load_full() {
            return Ok(h);
        }
        let h = Arc::new(crate::graph::handle::GraphHandle::open_at(
            &self.roots,
            &self.state_base,
        )?);
        self.cell.store(Some(h.clone()));
        Ok(h)
    }

    /// Shared HTTP metrics handle — the streamable-http middleware records requests into it and
    /// `metrics_text` renders it.
    pub fn http_metrics(&self) -> Arc<crate::http_metrics::HttpMetrics> {
        self.http.clone()
    }

    /// Run `f` against the in-process manifest cache, reloading it when `manifest.json`'s mtime advanced
    /// (one `stat`; a full parse only when something reindexed). Backs both baseline lookups.
    /// The blocking half of the `search` handler: open the snapshot, refresh any stale document in
    /// the pool, and answer. Runs under `spawn_blocking` because the refresh waits.
    fn search_blocking(
        &self,
        a: SearchArgs,
    ) -> anyhow::Result<(
        crate::tools::ToolOut,
        Vec<crate::index::store::RankedHit>,
        usize,
    )> {
        let h = self.handle()?;
        let glossa_dir = self.state_base.join(".glossa");
        // Clamp the caller-supplied window. Every hit in the pool costs a `stat` in `stale_among`
        // — 52 ms apiece on the measured share — so an agent asking for thousands would turn one
        // query into minutes of filesystem work under the index lock.
        let limit = a
            .limit
            .unwrap_or_else(|| crate::retrieve::config::search_limit_or_default(&glossa_dir))
            .min(MAX_SEARCH_LIMIT);
        let answer = crate::tools::search::answer(
            &h.idx(),
            &glossa_dir,
            &a.query,
            limit,
            a.glob.as_deref(),
            a.file_type.as_deref(),
            &self.trace,
            a.scope.as_deref(),
            &self.refresher(),
        );
        let dropped = answer.rerank.as_ref().map_or(0, |r| r.dropped_stale);
        Ok(match &answer.failed {
            Some(e) => (crate::tools::tool_failure(e.clone()), Vec::new(), dropped),
            None => (
                crate::tools::tool_answer(crate::tools::search::render_for_agent(&answer)),
                answer.hits,
                dropped,
            ),
        })
    }

    /// How a retrieval refreshes a stale hit. One worker, the configured search budget.
    fn refresher(&self) -> crate::retrieve::rerank::Refresher<'_> {
        crate::retrieve::rerank::Refresher {
            worker: &self.worker,
            budget: crate::index::worker::search_refresh_budget(),
        }
    }

    fn with_manifest<T>(&self, f: impl FnOnce(&crate::index::manifest::Manifest) -> T) -> T {
        // Through the WORKER's cache. This used to be a second cache of its own, over the same file
        // and gated on the same mtime — so every change was parsed twice, and the spec had asked
        // for one cache on the worker handle that every caller shares.
        self.worker.with_manifest(f)
    }

    /// Manifest signature for a corpus document `rel`, or `None`.
    fn baseline_sig(&self, rel: &str) -> Option<crate::index::manifest::FileSig> {
        self.with_manifest(|m| m.files.get(rel).copied())
    }

    /// Manifest signature for a notebook note `rel` (key relative to `.glossa/notes`), or `None`.
    fn baseline_note_sig(&self, rel: &str) -> Option<crate::index::manifest::FileSig> {
        self.with_manifest(|m| m.notes.get(rel).copied())
    }

    /// If `path` is an indexed corpus document whose on-disk signature differs from the manifest
    /// baseline, reindex just that file (best-effort: skip if another process holds the lock — the
    /// edit will be caught on a later read/explicit index). Cheap: resolves the path, one `stat`, one
    /// cache lookup; only touches the index when the file actually changed.
    fn lazy_reindex_if_changed(&self, path: &str) -> Freshness {
        let Ok(idx) =
            crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
        else {
            return Freshness::Fresh;
        };
        let Some(rel) = idx.canonical_document_path(path) else {
            return Freshness::Fresh; // not a corpus doc (note/graph id/garbage)
        };
        if idx.file_type_of(&rel).ok().flatten().as_deref() == Some("note") {
            // Notebook note: pick up an external in-place content edit (freshen's dir-mtime gate
            // misses it). Best-effort — skip if another process holds the lock.
            let abs = self.state_base.join(".glossa").join("notes").join(&rel);
            let Ok(cur) = crate::index::store::file_sig(&abs) else {
                // The note changed in a way we cannot read. Say so rather than answer as if fresh.
                return Freshness::StaleUnrefreshed;
            };
            if self.baseline_note_sig(&rel) == Some(cur) {
                return Freshness::Fresh; // unchanged
            }
            // Submit and WAIT FOR THE WORK. This runs synchronously before `read`/`get_source_file`
            // take their index snapshot, so an early return would have `read` serve the stale chunk
            // it had just queued. The worker fires `mark_dirty` through `on_committed`.
            //
            // On `read_refresh_budget`, not the SEARCH budget: the three seconds of the latter are
            // a ceiling on how long one hit may hold up a result set, and applying them here made
            // `read` answer from the index with a caveat whenever a commit ran slow. It stays
            // bounded, though — this waiter holds a blocking thread — so a wait behind a long
            // rebuild still ends in the caveat rather than accumulating waiters.
            let done = self
                .worker
                .submit(
                    crate::index::worker::Job::Notes(vec![rel.clone()]),
                    crate::index::worker::Priority::Urgent,
                )
                .wait(self.read_budget);
            return Freshness::from_refresh(&done, &rel);
        }
        let abs = idx.doc_file(&rel);
        let Ok(cur) = crate::index::store::file_sig(&abs) else {
            return Freshness::StaleUnrefreshed;
        };
        if self.baseline_sig(&rel) == Some(cur) {
            return Freshness::Fresh; // unchanged
        }
        // The read budget, for the reason spelled out in the note branch above.
        let done = self
            .worker
            .submit(
                crate::index::worker::Job::Documents(vec![rel.clone()]),
                crate::index::worker::Priority::Urgent,
            )
            .wait(self.read_budget);
        Freshness::from_refresh(&done, &rel)
    }

    /// Return the list of enabled tools (for config generation — not test-only).
    pub fn tool_specs(&self) -> Vec<rmcp::model::Tool> {
        self.tool_router.list_all()
    }

    /// Feed one retrieval call into the per-session anti-loop tracker and apply its render
    /// decision to `body`. `tool` is the tool name, `key` a stable identity for THIS call
    /// (`format!("{tool}:{args_json}")` or equivalent), `ids` the result-ids it surfaced. Only
    /// the retrieval tools (`is_retrieval_tool`) should call this.
    ///
    /// `ResultRender::Full` passes `body` through unchanged; `ReplaceWith` drops the (redundant)
    /// body entirely and returns just the neutral marker — the context-bloat fix for an exact
    /// repeat or a fully-drained plateau; `OnlyNew` appends the marker to `body` (a filtered
    /// re-render is only wired for `search`, which has per-hit ids to filter by — see `search`'s
    /// handler; every other retrieval tool renders a single opaque string with no clean
    /// per-id split, so it falls back to appending here too).
    fn apply_signals(
        &self,
        tool: &str,
        key: &str,
        ids: Vec<String>,
        raw: bool,
        nba_term: Option<&str>,
        body: String,
    ) -> String {
        use crate::tools::retrieval_progress::{ResultRender, SignalKind};
        // Dedup off (the default) or an explicit `raw`/display call: pure pass-through, the tracker
        // is untouched in both directions (it neither reads nor writes state). See the dedup design
        // spec §4.2/§4.4 — `raw` bypasses even when dedup is enabled.
        if !self.dedup_enabled || raw {
            return body;
        }
        let outcome = self.signals.lock().observe(tool, key, &ids);
        match outcome.render {
            ResultRender::Full => body,
            ResultRender::OnlyNew { marker, .. } => format!("{body}{marker}"),
            // A dropped body is where a GOVERNED reader gets a recovery response instead of the bare
            // (already-seen) body. Repeat → next-best-action fan-out; Streak → the unproductive
            // steer; a drained Plateau stays the neutral observation marker. Both surfaces call the
            // same `crate::tools::recovery`, so a reader sees identical feedback in eval and prod.
            //
            // Dropping the body — rather than merely leading with the steer — is the owner's
            // decision, and it has a known cost worth writing down so it is not "fixed" again. An
            // MCP connection is pooled per AGENT ALIAS and a spawned subagent inherits its
            // parent's alias, so two subagents sampling the same task share one connection and one
            // tracker; the second sample's identical query then reads as a repeat and gets this
            // response instead of results. Nothing here can tell that apart — the protocol carries
            // no caller identity — so the separation belongs upstream, where it is clean:
            //   * delegate the samples to DISTINCT agent aliases, each granted the same endpoint
            //     by its own bundle: different alias, different pooled connection, different
            //     tracker. Over streamable-http that is one more session against one server
            //     process, and `serve_streamable_http`'s factory already hands every new session a
            //     fresh tracker (`src/main.rs`); over stdio it is another child and another open
            //     index;
            //   * or pass `raw` on the sampling calls, which bypasses this path entirely;
            //   * or leave `--dedup` off, as it is by default.
            ResultRender::ReplaceWith { marker } => match outcome.kind {
                Some(SignalKind::Repeat) => self.repeat_recovery(tool, nba_term),
                Some(SignalKind::Streak) => crate::tools::recovery::unproductive_steer(tool),
                _ => marker,
            },
        }
    }

    /// Next-best-action response for a repeated governed call: fan the fixated `term` across the
    /// complementary tools using the live index/graph/spec. Falls back to the neutral nudge when
    /// there is no fan-out term (an id/path/SQL repeat) or the snapshot is unavailable.
    fn repeat_recovery(&self, tool: &str, nba_term: Option<&str>) -> String {
        match nba_term {
            Some(term) => match self.handle() {
                Ok(h) => {
                    let spec = crate::tools::ChainSpec::from_ontology(&self.ontology());
                    let glossa_dir = self.state_base.join(".glossa");
                    crate::tools::recovery::next_best_action(
                        tool,
                        term,
                        &h.idx(),
                        &glossa_dir,
                        Some(&h.graph),
                        &spec,
                        &self.trace,
                        // A ZERO budget: this is a recovery probe reached from a SYNC method
                        // several frames below an async handler, so it must not block the runtime
                        // the way `search` would. With no budget the loop refreshes nothing and
                        // simply drops a stale hit — the right trade for a probe whose job is to
                        // suggest alternatives, not to be authoritative.
                        &crate::retrieve::rerank::Refresher {
                            worker: &self.worker,
                            budget: std::time::Duration::ZERO,
                        },
                    )
                }
                Err(_) => crate::tools::recovery::repeat_nudge(tool),
            },
            None => crate::tools::recovery::repeat_nudge(tool),
        }
    }

    /// Synchronous, sublinear freshness before serving a read: gate a full scan behind the cheap
    /// directory-mtime signature, index under the cross-process lock if the tree changed, then serve.
    /// Best-effort — indexing errors never fail the tool. Runs on the blocking pool so the async
    /// worker is not stalled, but the handler awaits it so the served index reflects the current tree.
    pub async fn freshen_now(&self) -> crate::index::freshen::Outcome {
        // Task 10 (D2): min-rescan interval — absorbs SMB/NFS attribute-cache lag and caps the
        // per-query stat-walk cost on this hot read path. A gated call is a pure no-op: it does
        // not touch `indexing`/the failure gauges, so it never masks the T6 (mid-copy) or T8
        // (empty-mount) dirsig holds, which live inside the walk this skips entirely.
        // The window is checked HERE, before the gauges, and again inside `freshen`: a gated call
        // must not move `indexing`, or it would mask the T6 (mid-copy) and T8 (empty-mount) dirsig
        // holds that live inside the walk it skips.
        if !self.freshener.due_now() {
            return crate::index::freshen::Outcome::Skipped;
        }
        self.indexing.fetch_add(1, Ordering::AcqRel);
        let f = self.freshener.clone();
        // `None`: the reader swap for this face is `mark_dirty`, which also stamps the debounce
        // clock the maintenance loop waits on. Handing the reader to `freshen` as well would open
        // a second `DocIndex` per changed pass for nothing. Because of that `None` this face has to
        // be TOLD whether a refresh is owed — `corpus_changed()` alone answers "did this pass do
        // work", which is false exactly when a PEER PROCESS did the indexing and our reader is the
        // one left behind.
        let res = tokio::task::spawn_blocking(move || f.freshen_reporting_refresh(None)).await;
        self.indexing.fetch_sub(1, Ordering::AcqRel);
        // The outcome is RETURNED, not just logged: the maintenance loop needs it to decide
        // whether a filesystem event was spent. Only `Ran` spends one; a join that panicked is
        // reported as a failure rather than swallowed, for the same reason.
        let Ok((outcome, refresh_owed)) = res else {
            return crate::index::freshen::Outcome::Failed(
                "the freshness pass panicked on the blocking pool".to_string(),
            );
        };
        {
            if let crate::index::freshen::Outcome::Ran(stats) = &outcome {
                self.transient_failures_last_pass
                    .store(stats.transient_failures as u64, Ordering::Relaxed);
                if stats.permanent_skips > 0 {
                    self.permanent_skips_total
                        .fetch_add(stats.permanent_skips as u64, Ordering::Relaxed);
                }
                self.empty_mount_holds
                    .store(stats.empty_mount_holds as u64, Ordering::Relaxed);
            }
            if refresh_owed {
                self.mark_dirty();
            }
            // A pass that COMPLETED warms the index; one that was contended or failed did not look
            // at the corpus at all. This used to be unconditional, with a comment calling an
            // *attempted* freshen good enough — which reported a built index on a corpus that had
            // never been indexed, because `Contended` and `Failed` reached this line too. The flag
            // is read by `first_pass_notice` to decide whether a read tool's empty answer is a
            // claim about the corpus or an admission that nothing has been looked at yet.
            match &outcome {
                crate::index::freshen::Outcome::Ran(_) => {
                    *self.last_pass_failure.lock() = None;
                    self.index_warm.store(true, Ordering::Relaxed);
                }
                crate::index::freshen::Outcome::Contended => {
                    tracing::info!("freshen pass contended: a peer holds the index lock");
                    *self.last_pass_failure.lock() =
                        Some("another process holds the index lock".to_string());
                }
                crate::index::freshen::Outcome::Failed(e) => {
                    // The DETAIL goes to the log; the client gets a CATEGORY. An `anyhow` chain
                    // carries absolute host paths -- the tantivy meta-file errors in CI show the
                    // whole verbatim-prefixed path -- and this surface deliberately exposes none:
                    // doc keys are relative, and `fd`'s own description says of absolute paths "we
                    // have none to offer". Nothing is lost by withholding it, because a caller
                    // cannot act on a mount error and the operator, who can, reads the log. Flagged
                    // as an information disclosure on review; the shorter sentence is also the more
                    // useful one for a model.
                    tracing::warn!(error = %e, "freshen pass failed");
                    *self.last_pass_failure.lock() = Some(
                        "the freshness pass is failing; the server log has the reason".to_string(),
                    );
                }
                // We stopped it ourselves. It touches NEITHER piece of state, and the reasons
                // differ: `index_warm` stays un-set because no pass completed, and
                // `last_pass_failure` stays clear because a cancellation is not a failure — storing
                // one would tell the next caller "passes are failing", which is a diagnosis an
                // operator acts on and a state that does not clear itself. A clean shutdown must
                // not arm that alarm. Logged because a pass that stops needs to be visible: the
                // operator sees why the process took a moment to exit.
                crate::index::freshen::Outcome::Cancelled => {
                    tracing::info!("freshen pass cancelled; nothing was written");
                }
                // The window gated this call; it says nothing about whether a pass has ever run, so
                // it must not touch either piece of state.
                crate::index::freshen::Outcome::Skipped => {}
            }
        }
        outcome
    }

    /// The flag a filesystem watcher raises to pull the next freshness pass in.
    ///
    /// Handed out rather than taken as a constructor argument because the watcher is built AFTER the
    /// server — it needs the resolved roots to decide which of them are watchable.
    pub fn event_flag(&self) -> crate::index::freshness::EventFlag {
        self.event_flag.clone()
    }

    /// Set once the first freshen completes — see `index_warm`'s field doc.
    pub fn mark_index_warm(&self) {
        self.index_warm.store(true, Ordering::Relaxed);
    }

    /// Mark the derived graph layer stale (a freshen reindexed something) and stamp the change time —
    /// the debounce clock the maintenance loop waits on before running `generalize`.
    pub fn mark_dirty(&self) {
        self.last_change
            .store(crate::trace::now_ms(), Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
        // A corpus change just landed. The graph store's SQLite reads are live (WAL) and its PPR/CSR
        // caches self-invalidate on the DB file signature, so we do NOT rebuild the whole handle here
        // (that would run heavy open + a possible O(N+E) CSR build inline on this async task). But the
        // tantivy search reader does NOT reliably see a commit made through freshen's separate `Index`
        // — its background auto-reload rides tantivy's filesystem watcher, which is dead on the network
        // folders we target. So swap in a freshly-opened `DocIndex` (watcher-independent, retry-hardened)
        // instead. A failed refresh is logged, never silently swallowed, so stale serving is observable.
        //
        // Read "does NOT reliably see" strictly: it is the BACKGROUND auto-reload that fails there.
        // An explicit `DocIndex::reload()` does see another instance's commit — it re-reads the
        // committed metas directly. The reopen is chosen for the retry path and the propagated
        // error, not because reloading is incapable. Spelled out because this clause was misread
        // exactly that way, and a design was built on the misreading.
        if let Some(h) = self.cell.load_full() {
            if let Err(e) = h.refresh_idx() {
                tracing::warn!("search index refresh after freshen failed (serving may be stale until next change): {e:#}");
            }
        }
    }

    /// Debounce decision: run the generalize pass only when the graph is `dirty` AND no further
    /// indexing change has landed for at least `debounce_ms` (the corpus has settled). Pure so it is
    /// unit-testable without timers.
    fn maintenance_due(dirty: bool, last_change_ms: u64, now_ms: u64, debounce_ms: u64) -> bool {
        dirty && now_ms.saturating_sub(last_change_ms) >= debounce_ms
    }

    /// Recompute the DERIVED graph layer (closure/SIMILAR edges + community/centrality) from what is
    /// currently stored — the same non-destructive pass as the `graph_generalize` tool. Best-effort.
    /// Cross-process singleton: multiple editor instances are expected, so the pass is guarded by an
    /// advisory try-lock on `.glossa/generalize.lock`. If another editor holds it, this round is
    /// skipped (the holder refreshes the shared graph for everyone). The lock releases when `_lock`
    /// drops (function exit / process death).
    fn run_generalize(&self) {
        use fs4::FileExt;
        let lock_path = self.state_base.join(".glossa").join("generalize.lock");
        let Ok(_lock) = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
        else {
            return;
        };
        match _lock.try_lock() {
            Ok(()) => {}      // acquired — we are the one editor running the pass this round
            Err(_) => return, // held or lock error → skip
        }
        let Ok(g) = GraphStore::open(&self.state_base) else {
            return;
        };
        let ont = self.ontology();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // `graph_generalize` renders both outcomes as prose, so the only way this loop can tell a
        // failing pass from a working one is to look at what came back. Dropping it with `let _ =`
        // meant a pass that failed on every maintenance cycle was silent — no log, no metric.
        let outcome = crate::graph::ops::graph_generalize(&g, &ont, now);
        if outcome.starts_with("graph_generalize error:") {
            tracing::warn!(outcome = %outcome, "background generalize pass failed");
        } else {
            tracing::debug!(outcome = %outcome, "background generalize pass");
        }
        let _ = FileExt::unlock(&_lock);
    }

    /// Readiness probe: the index and graph at `root` can be opened (the server can serve). Backs the
    /// streamable-http `/ready` endpoint.
    pub fn readiness(&self) -> bool {
        crate::index::store::DocIndex::open_or_create(&self.state_base).is_ok()
            && GraphStore::open(&self.state_base).is_ok()
    }

    /// Return the parsed ontology, re-parsing only when `ontology.toml`'s mtime advanced (§3).
    /// Preserves auto-reload (edits picked up on the next access after mtime moves) with no repeat
    /// parse. `mtime` and the parsed `Ontology` are swapped in together as one `OntologyCacheEntry`
    /// (never as two separately-updated fields), so a concurrent reader either sees the old pair or
    /// the new pair — never a new mtime next to a stale `Ontology`.
    ///
    /// R-C6: a parse is published to the cache ONLY if a re-stat taken immediately after parsing still
    /// shows the SAME mtime the parse started from. Without this, two racing accesses — one that reads
    /// an old mtime and starts a slow parse, one that reads a newer mtime and finishes a fast parse —
    /// could let the slow (stale) parse overwrite the fast (fresh) one (last-writer-wins). When the
    /// re-stat disagrees, the file changed mid-parse: this caller still gets the value it just parsed,
    /// but the cache is left untouched, so the next access reparses the newer content instead of
    /// serving a torn pairing.
    pub fn ontology(&self) -> Arc<Ontology> {
        // Ontology lives under the LOCAL state base (Plan A), never a corpus root.
        let p = self.state_base.join(".glossa").join("ontology.toml");
        let stat = |p: &Path| -> u64 {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0)
        };
        let cur = stat(&p);
        if let Some(entry) = self.ontology_cache.load_full() {
            if entry.mtime == cur {
                return entry.ont.clone();
            }
        }
        let parsed = Arc::new(Ontology::load_or_default(&self.state_base));
        // Test-only seam: lets a test simulate a writer racing the parse (fix-round-1 regression
        // guard) without real thread interleaving. No-op (empty hook) in every other test and in
        // release/production builds, which don't compile this call at all.
        #[cfg(test)]
        run_ontology_after_parse_hook();
        let after = stat(&p);
        if after == cur {
            self.ontology_cache.store(Some(Arc::new(OntologyCacheEntry {
                mtime: after,
                ont: parsed.clone(),
            })));
        }
        parsed
    }

    /// Prometheus text-exposition metrics for `/metrics`: index size, graph size, and whether the
    /// derived layer is stale. (Request-rate/latency are left to the HTTP access log / gateway.)
    ///
    /// **A scrape observes; it does not create.** Both stores' constructors bring their storage into
    /// existence — `DocIndex::open_or_create_at` does `create_dir_all` + `Index::create_in_dir`, and
    /// `GraphStore::open` creates the sqlite file and its whole schema — so the obvious spelling of
    /// this function made a monitoring poll write to a corpus that had never been indexed. A corpus
    /// with no index reports zero, which is what `glossa_index_warm` is for distinguishing.
    pub fn metrics_text(&self) -> String {
        let chunks = if crate::index::store::DocIndex::exists(&self.state_base) {
            crate::index::store::DocIndex::open_or_create(&self.state_base)
                .ok()
                .and_then(|idx| idx.index.reader().ok().map(|r| r.searcher().num_docs()))
                .unwrap_or(0)
        } else {
            0
        };
        let (nodes, edges) = if GraphStore::exists(&self.state_base) {
            match GraphStore::open(&self.state_base) {
                Ok(g) => (g.node_count().unwrap_or(0), g.edge_count().unwrap_or(0)),
                Err(_) => (0, 0),
            }
        } else {
            (0, 0)
        };
        let dirty = self.dirty.load(Ordering::Relaxed) as u8;
        let indexing = (self.indexing.load(Ordering::Relaxed) > 0) as u8;
        let transient = self.transient_failures_last_pass.load(Ordering::Relaxed);
        let permanent = self.permanent_skips_total.load(Ordering::Relaxed);
        let empty_mount = self.empty_mount_holds.load(Ordering::Relaxed);
        let tool_panics = TOOL_PANICS.load(Ordering::Relaxed);
        let index_warm = self.index_warm.load(Ordering::Relaxed) as u8;
        format!(
            "# HELP glossa_up 1 if the server is running\n\
             # TYPE glossa_up gauge\nglossa_up 1\n\
             # HELP glossa_index_chunks Indexed chunks in the tantivy index\n\
             # TYPE glossa_index_chunks gauge\nglossa_index_chunks {chunks}\n\
             # HELP glossa_graph_nodes Knowledge-graph nodes\n\
             # TYPE glossa_graph_nodes gauge\nglossa_graph_nodes {nodes}\n\
             # HELP glossa_graph_edges Knowledge-graph edges\n\
             # TYPE glossa_graph_edges gauge\nglossa_graph_edges {edges}\n\
             # HELP glossa_graph_dirty Derived layer stale (1) or fresh (0)\n\
             # TYPE glossa_graph_dirty gauge\nglossa_graph_dirty {dirty}\n\
             # HELP glossa_indexing A freshen (freshen_now) is in progress (1) or idle (0)\n\
             # TYPE glossa_indexing gauge\nglossa_indexing {indexing}\n\
             # HELP glossa_index_transient_failures_last_pass Transient network-read failures on the last freshen\n\
             # TYPE glossa_index_transient_failures_last_pass gauge\nglossa_index_transient_failures_last_pass {transient}\n\
             # HELP glossa_index_permanent_skips Cumulative permanent read/parse skips since start\n\
             # TYPE glossa_index_permanent_skips counter\nglossa_index_permanent_skips {permanent}\n\
             # HELP glossa_index_empty_mount_holds Corpus roots currently held stale by the empty-mount guard\n\
             # TYPE glossa_index_empty_mount_holds gauge\nglossa_index_empty_mount_holds {empty_mount}\n\
             # HELP glossa_tool_panics_total Tool-handler panics caught by the dispatch barrier\n\
             # TYPE glossa_tool_panics_total counter\nglossa_tool_panics_total {tool_panics}\n\
             # HELP glossa_index_warm 1 once the initial index freshen has completed\n\
             # TYPE glossa_index_warm gauge\nglossa_index_warm {index_warm}\n{http}",
            http = self.http.render(),
        )
    }

    /// Background maintenance: after indexing changes settle (debounce), run ONE `generalize` pass to
    /// refresh the derived layer — off the read hot path, never per-file. Spawned once by `kb mcp`.
    /// Exits promptly when `cancel` fires (graceful shutdown), so the loop never outlives the server.
    pub async fn maintenance_loop(self, cancel: tokio_util::sync::CancellationToken) {
        const DEBOUNCE_MS: u64 = 5_000;
        const POLL_MS: u64 = 1_000;
        // Freshness runs on EVERY profile; the heavy `generalize` only on an indexer. That split is
        // what `main.rs` used to express by not spawning this loop at all for a Reader -- which
        // would have left a Reader permanently stale once the per-call pass went away, since the
        // per-call pass was the ONLY thing keeping one current. The gate belongs here, over the
        // half it actually describes.
        let generalize_here = self.profile != Profile::Reader;
        // First pass immediately: the startup `freshen_now` spawns this replaces were exactly that
        // tick, and waiting an interval before the first one would serve an empty index for minutes.
        let mut next_pass_at = tokio::time::Instant::now();
        // The event floor is measured from the end of the last ATTEMPT and derived from the cost of
        // the last pass that RAN. Both start as "now" / zero, which is right: the first pass is
        // immediate, so there is nothing to bound against yet.
        let mut last_attempt_end = next_pass_at;
        let mut last_ran_cost = Duration::ZERO;
        // The token cannot interrupt `freshen_now().await` -- `select!` only chooses between
        // branches, and the pass is inside one. So translate the token into the flag the pass
        // itself checks: shutdown then unwinds the pass, `freshen_now` returns, and the loop's own
        // `select!` sees the token on its next turn and breaks.
        {
            let stop = self.stop.clone();
            let cancel = cancel.clone();
            tokio::spawn(async move {
                cancel.cancelled().await;
                stop.store(true, Ordering::Relaxed);
            });
        }
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_millis(POLL_MS)) => {}
            }

            // A filesystem event pulls the next pass in — as `min`, so it can only ever move a pass
            // EARLIER. Measured from the end of the last ATTEMPT and floored at
            // `event_floor(last_ran_cost)`: an attempt that went nowhere still spends its share of
            // the bound, or a `Contended` outcome plus a raised flag would spin against a peer's
            // lock at this loop's poll rate.
            if self.event_flag.is_raised() {
                let earliest = last_attempt_end
                    + crate::index::freshness::event_floor(
                        last_ran_cost,
                        Duration::from_millis(crate::index::store::min_rescan_ms()),
                    );
                if earliest < next_pass_at {
                    next_pass_at = earliest;
                }
            }

            if tokio::time::Instant::now() >= next_pass_at {
                // Take BEFORE the pass: clearing after would lose an edit that landed, during the
                // pass, in a directory the pass had already walked.
                let had_event = self.event_flag.take();
                let started = std::time::Instant::now();
                let outcome = self.freshen_now().await;
                last_attempt_end = tokio::time::Instant::now();
                if matches!(outcome, crate::index::freshen::Outcome::Ran(_)) {
                    last_ran_cost = started.elapsed();
                } else if had_event {
                    // Skipped, Contended, Failed or Cancelled: the edit is still un-walked, so the
                    // wake-up this attempt consumed is still owed.
                    self.event_flag.put_back();
                }
                // Re-timed from THIS attempt's elapsed time whatever the outcome, which is what this
                // loop has always done. The library's `run_loop` re-times only on `Ran`; that
                // asymmetry is older than the event path and the design says to leave it rather than
                // change the scheduled cadence while adding the event one. `last_ran_cost` is
                // tracked separately because the event floor must be derived from a pass that
                // actually measured something.
                next_pass_at = last_attempt_end + Self::next_interval(started.elapsed());
            }

            // `generalize` AFTER the pass, in the same sequential loop, so it reads an index the
            // pass has finished with rather than one being rewritten -- and so the debounce below
            // is correct by construction, because the `last_change` stamp it waits on comes from
            // the pass above rather than from a race with it.
            if !generalize_here {
                continue;
            }
            if !Self::maintenance_due(
                self.dirty.load(Ordering::Relaxed),
                self.last_change.load(Ordering::Relaxed),
                crate::trace::now_ms(),
                DEBOUNCE_MS,
            ) {
                continue;
            }
            // Clear BEFORE running so a change landing during the pass re-arms it for the next round.
            self.dirty.store(false, Ordering::Relaxed);
            let me = self.clone();
            let _ = tokio::task::spawn_blocking(move || me.run_generalize()).await;
        }
    }

    /// How long to wait before the next freshness pass, from what the last one COST, at the duty
    /// share [`crate::index::store::freshen_duty_pct`] reports — the operator's
    /// `[retrieval].freshen_duty_pct` if they set one, otherwise the default 2 %.
    ///
    /// This loop and the library's [`crate::index::freshness::Freshness::run`] are two by design,
    /// and the reason is `generalize`'s own cadence rather than the pass's: `mark_dirty` fires from
    /// the `index` tool and from the indexing worker's `on_committed` hook — so from every `read`
    /// that queues an urgent job — not only from this loop's pass. The `POLL_MS` tick plus
    /// `DEBOUNCE_MS` is that second, faster schedule. Folding this onto `run`, which wakes only to
    /// run a pass, would make a document indexed by a `read` wait for the next PASS to have its
    /// derived layer rebuilt — up to the one-hour ceiling instead of about five seconds. (The
    /// sequencing of `generalize` after the pass is a real benefit but does not require a second
    /// loop; an after-pass hook would give that much. The cadence is what requires it.) But
    /// the arithmetic was two as well, each with its own duty constant, its own clamps and its own
    /// copy of the tests. `interval_for` is the one derivation now; why the share is the knob and
    /// why both ends are clamped is documented there, once.
    fn next_interval(last_pass: Duration) -> Duration {
        crate::index::freshness::interval_for(last_pass, crate::index::store::freshen_duty_pct())
    }

    /// Test convenience: the pre-split single-root shape — one co-located root that is both the sole
    /// corpus root and the state base — so existing test call sites don't each need to spell out a
    /// `vec![Root { .. }]` for a `roots`/`state_base` split they aren't exercising.
    #[cfg(test)]
    fn new_for_test(root: PathBuf, profile: Profile, trace: bool, flags: ServerFlags) -> Self {
        Self::new(
            vec![Root {
                label: String::new(),
                path: root.clone(),
            }],
            root,
            profile,
            trace,
            flags,
        )
    }

    #[cfg(test)]
    pub fn enabled_tools(&self) -> Vec<String> {
        self.tool_router
            .list_all()
            .iter()
            .map(|t| t.name.to_string())
            .collect()
    }
}

/// The tool arg structs live in `tools::args` (shared with the tool registry, which
/// derives the non-MCP surfaces' schemas from them); the handlers below name them unqualified.
pub(crate) use crate::tools::args::{
    Empty, GlobArgs, GlossaryArgs, GraphQueryArgs, GrepArgs, ReachArgs, ReadArgs, SearchArgs,
    SourceFileArgs, VerifyArgs,
};

fn internal(e: anyhow::Error) -> McpError {
    McpError::internal_error(e.to_string(), None)
}

/// The ten index-backed READ tools, by MCP name — the ones whose "nothing found" is a claim about
/// the corpus and therefore a lie while the first index is still being built.
///
/// `glob` and `fd` are in the list for a reason worth stating, because it reads the other way: they
/// answer from the INDEX, not from the filesystem (`tools::glob` calls `glob::glob_docs(idx, ..)`,
/// `tools::fd` walks `idx.iter_chunks` plus the manifest), so their "(no documents match)" and
/// "(nothing matched)" are the same inverted answer as an empty `search`. The two WRITE tools
/// (`graph_upsert`, `graph_delete`) are deliberately absent: a write that resolves nothing says so
/// about its own target, not about the corpus.
const FIRST_PASS_GATED_TOOLS: [&str; 10] = [
    "search",
    "read",
    "get_source_file",
    "glossary",
    "related",
    "neighbors",
    "reach",
    "grep",
    "glob",
    "fd",
];

/// What to append to a read tool's reply while no freshness pass has completed, if anything.
///
/// Pure so it is unit-testable without a server, the same reason `maintenance_due` is — the wiring
/// at `call_tool` is then two lines that cannot hold a decision of their own.
///
/// Two states, not one, and the difference is the whole point. "No pass has completed" is a
/// transient truth that clears itself. "Passes keep failing" does not clear, and saying "still
/// building" forever would be the same inverted answer in a new costume: a caller would read
/// patience where it should read a broken mount or a peer holding the lock. So a failure is
/// reported AS a failure, with its reason.
fn first_pass_notice(tool: &str, warm: bool, last_failure: Option<&str>) -> Option<String> {
    if warm || !FIRST_PASS_GATED_TOOLS.contains(&tool) {
        return None;
    }
    Some(match last_failure {
        None => "note: the index is still being built — no freshness pass has completed yet, \
                   so an empty or short result does not mean the corpus lacks these terms"
            .to_string(),
        Some(reason) => format!(
            "note: the index is NOT being built — freshness passes are failing and none has \
             completed, so results are incomplete for a reason that will not clear on its \
             own: {reason}"
        ),
    })
}

/// Run a tool-dispatch future under a panic barrier. A panic (from either transport, which both
/// dispatch through the same `ServerHandler`) is converted to a generic `McpError` — the panic
/// payload is NEVER surfaced to the client — plus a `warn!` and a `glossa_tool_panics_total` bump.
/// Paired with `parking_lot` locks (Task 1) so a panic mid-lock does not poison shared state.
async fn run_with_panic_barrier<F>(
    name: &str,
    fut: F,
) -> Result<rmcp::model::CallToolResponse, McpError>
where
    F: std::future::Future<Output = Result<rmcp::model::CallToolResponse, McpError>>,
{
    use futures::FutureExt as _;
    match std::panic::AssertUnwindSafe(fut).catch_unwind().await {
        Ok(res) => res,
        Err(_panic) => {
            TOOL_PANICS.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(target: "glossa", tool = %name, "tool handler panicked; returning internal error");
            Err(McpError::internal_error("internal error", None))
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct IndexArgs {
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(description = "rebuild the whole index from scratch (was the `reindex` tool)")]
    force: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "reindex just this one indexed document path (from grep/read), instead of the whole corpus"
    )]
    path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DoctorArgs {
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "also delete incomplete (off-spine/degenerate) nodes; default false (report-only)"
    )]
    prune_incomplete: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "also delete ungrounded nodes (last resort; prefer re-grounding); default false (report-only)"
    )]
    prune_ungrounded: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "also delete dangling nodes (last resort; prefer restoring the terminal); default false (report-only)"
    )]
    prune_dangling: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "also delete stale nodes (source drifted; last resort — prefer re-syncing/rebuilding the source); default false (report-only)"
    )]
    prune_stale: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "apply the non-destructive repair: re-point the groundings (MENTIONS + provenance) of relocated or relabeled documents — the report's `relinkable` group — onto their live targets, deleting nothing. Backs up graph.sqlite first. Cannot be combined with any prune_* in one call. Default false (report-only)"
    )]
    relink: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct RelatedArgs {
    #[serde(default)]
    #[schemars(
        description = "reasoning-node id from a `glossary` line (e.g. `sym:...`) — call after glossary to find alternate/similar cases"
    )]
    node: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "document path, exactly as shown in a search result (use with `n` instead of `node`)"
    )]
    path: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u64_loose"
    )]
    #[schemars(description = "chunk number — the n in a `path#n` reference from a search result")]
    n: Option<u64>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "show the graph as it was valid on this date (ISO-8601); a related node outside its validity interval is hidden. Timeless nodes are always shown. Filters the surrounding related nodes only, not the anchor `node` itself."
    )]
    as_of: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    scope: Option<String>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app, not the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct NeighborsArgs {
    #[serde(default)]
    #[schemars(description = "graph node id (from a `glossary` line, e.g. `sym:...`)")]
    node: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "document path from a search result (use with `n` instead of `node`)"
    )]
    path: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u64_loose"
    )]
    #[schemars(description = "chunk number from a search/read (use with `path`)")]
    n: Option<u64>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_vec_string_loose"
    )]
    #[schemars(
        description = "keep only these edge/relation types (e.g. REFERENCES); omit for all"
    )]
    edge_types: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(description = "which edges: `out`, `in`, or `both` (default `both`)")]
    direction: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "show the graph as it was valid on this date (ISO-8601); a neighbor outside its validity interval is hidden. Timeless nodes are always shown. Filters the surrounding neighbors only, not the anchor `node` itself."
    )]
    as_of: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    scope: Option<String>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app, not the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct NameArg {
    name: String,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    scope: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GraphStatsArgs {
    #[serde(default)]
    #[schemars(
        description = "document source_path: list that document's owned non-structural nodes and all outgoing edges (doc is scope only; ontology-independent)"
    )]
    doc: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "node id: instead of the summary, return EVERYTHING about that one node — id, type, label, aliases, and every outgoing/incoming edge"
    )]
    node: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[allow(dead_code)]
struct ConstraintSolveArgs {
    #[schemars(description = "Source document source_path (which document's constraints to load)")]
    source_path: String,
    #[schemars(description = "mode: validate | infer | check")]
    mode: String,
    #[serde(default)]
    #[schemars(description = "field assignments for validation mode (JSON object of field→value)")]
    assignment: Option<std::collections::HashMap<String, serde_json::Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[allow(dead_code)]
struct GraphBuildArgs {
    #[schemars(
        description = "Document owner source_path — compiles every *.csp limit table under .glossa/notes/<doc>/ into the constraint graph (same as kb graph build)"
    )]
    doc: String,
    #[serde(default)]
    #[schemars(
        description = "Optional directory of .csp files; default is the document's notebook mirror"
    )]
    tables_dir: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct NoteArgs {
    #[schemars(description = "Indexed document path from grep/read (#n stripped server-side)")]
    doc: String,
    #[schemars(
        description = "Note filename with extension — free-form; choose any extension that fits the content (e.g. `.md` for a report or table, `.txt` for a jotting). Special case: `.csp` is a validated limit table (tab-separated rows, first line = column headers) used only by the constraint-graph workflow (graph_build) — do not reach for it for ordinary notes"
    )]
    file: String,
    #[schemars(
        description = "Full file content (replaces the note if it exists, unless append=true). Free-form content is stored as-is. Only a `.csp` note is validated on write: the reply echoes the parsed columns and row count, and a malformed table (empty header cell, ragged row) is rejected without writing"
    )]
    content: String,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "Add to the existing file instead of replacing it. For a `.csp`, content is data rows placed under the existing header (repeating the header line is fine — it is deduplicated); for other files, content is appended as-is. Pass JSON boolean true (string \"true\" is also accepted)."
    )]
    append: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct NotebookPathArgs {
    #[schemars(
        description = "Notebook note path as `fd` lists it (<document>/<file>; document includes extension)"
    )]
    path: String,
}

#[derive(Debug, JsonSchema)]
struct GraphUpsertArgs {
    #[serde(default)]
    nodes: Vec<crate::graph::ops::UpsertNode>,
    #[serde(default)]
    edges: Vec<crate::graph::ops::UpsertEdge>,
    #[serde(skip, default)]
    parse_notes: Vec<String>,
}

impl<'de> serde::Deserialize<'de> for GraphUpsertArgs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let v = serde_json::Value::deserialize(deserializer)?;
        let (nodes, edges, parse_notes) = crate::graph::ops::parse_upsert_payload(&v);
        Ok(Self {
            nodes,
            edges,
            parse_notes,
        })
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GraphDeleteEdge {
    #[schemars(description = "label of the source node")]
    from: String,
    #[schemars(description = "the edge type, e.g. RESOLVED_BY")]
    edge_type: String,
    #[schemars(description = "label of the target node")]
    to: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GraphDeleteArgs {
    #[serde(default)]
    #[schemars(description = "labels of reasoning nodes to remove")]
    nodes: Vec<String>,
    #[serde(default)]
    edges: Vec<GraphDeleteEdge>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GraphUpdateNode {
    #[schemars(description = "current label of the node to edit")]
    label: String,
    #[serde(default)]
    #[schemars(description = "new label, if renaming")]
    new_label: Option<String>,
    #[serde(default)]
    #[schemars(description = "new node type, if changing it")]
    new_type: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_vec_string_loose"
    )]
    #[schemars(
        description = "search aliases to ADD to this node (extra phrasings users might type) — appended in place, never creating a node/edge"
    )]
    add_aliases: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GraphUpdateArgs {
    #[serde(default)]
    nodes: Vec<GraphUpdateNode>,
    // The model commonly sends a SINGLE update FLAT — {label, new_label, new_type} — instead of
    // wrapping it in `nodes`. Accept that shape too rather than silently updating nothing.
    #[serde(default)]
    #[schemars(
        description = "single-update shortcut: current label of the node to edit (alternative to `nodes`)"
    )]
    label: Option<String>,
    #[serde(default)]
    new_label: Option<String>,
    #[serde(default)]
    new_type: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_vec_string_loose"
    )]
    #[schemars(
        description = "single-update shortcut: search aliases to ADD to the node named by `label`"
    )]
    add_aliases: Option<Vec<String>>,
}

impl GraphUpdateArgs {
    /// Node updates from either accepted shape: the canonical `nodes: [...]`, or a single flat
    /// `{label, new_label?, new_type?}`. Empty only when neither was provided.
    fn into_updates(self) -> Vec<crate::graph::agent::NodeUpdate> {
        use crate::graph::agent::NodeUpdate;
        if !self.nodes.is_empty() {
            self.nodes
                .into_iter()
                .map(|n| NodeUpdate {
                    label: n.label,
                    new_label: n.new_label,
                    new_type: n.new_type,
                    add_aliases: n.add_aliases.unwrap_or_default(),
                })
                .collect()
        } else if let Some(label) = self.label {
            vec![NodeUpdate {
                label,
                new_label: self.new_label,
                new_type: self.new_type,
                add_aliases: self.add_aliases.unwrap_or_default(),
            }]
        } else {
            vec![]
        }
    }
}

/// Map a text-only tool result onto a `CallToolResult`, carrying its broken/answered flag across.
///
/// The same line `read_common` draws, for the three tools that have no images to ride along: a
/// store that failed goes back with `isError` because content is indistinguishable from an answer,
/// while an empty result and a rejected query are answers and stay successful content. See
/// `tools::ToolOut`.
fn text_result(out: crate::tools::ToolOut) -> CallToolResult {
    let content = vec![Content::text(out.text)];
    if out.error {
        CallToolResult::error(content)
    } else {
        CallToolResult::success(content)
    }
}

// `read_common` takes nine positional arguments. Keep this attribute ON it — inserting anything
// between the two silently moves the allow to the new item and reds `-D warnings`.
#[allow(clippy::too_many_arguments)]
fn read_common(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    g: Option<&GraphStore>,
    path: &str,
    n: u64,
    page_image: bool,
    include_images: bool,
    trace: &crate::trace::TraceLog,
    wrap_text: impl FnOnce(String) -> String,
) -> CallToolResult {
    let mut out = crate::tools::read(root, idx, g, path, n, page_image, trace);
    out.text = wrap_text(out.text);
    // A file-backed failure (a PDF page that would not render) goes back with `isError`, never as
    // plain content: content is indistinguishable from an answer, and a weak reader quotes the
    // failure note to the user as one. The chunk text rides along inside that error — see
    // `tools::ToolOut`.
    let is_error = out.error;
    let mut content = Vec::new();
    // Images ride out as JPEG: base64-PNG is what overflows the stdio JSON-RPC frame on
    // figure-heavy pages, and JPEG is far smaller. `to_jpeg` passes real JPEGs through untouched.
    if page_image {
        if !out.text.is_empty() {
            content.push(Content::text(out.text));
        }
        for img in out.images {
            let img = crate::read::to_jpeg(img);
            let b64 = base64::engine::general_purpose::STANDARD.encode(&img.bytes);
            content.push(Content::image(b64, img.mime));
        }
    } else {
        content.push(Content::text(out.text));
        if include_images {
            for img in out.images {
                let img = crate::read::to_jpeg(img);
                let b64 = base64::engine::general_purpose::STANDARD.encode(&img.bytes);
                content.push(Content::image(b64, img.mime));
            }
        }
    }
    if is_error {
        CallToolResult::error(content)
    } else {
        CallToolResult::success(content)
    }
}

/// Project a `get_source_file` outcome into its MCP reply: the provenance/error line, then the
/// delivered file as an embedded resource when there is one.
///
/// An unreachable or unrenderable file answers with `isError`, never as a one-line value the reader
/// can cite — the guidance arms (wrong path, reasoning node, over cap) stay successful content; see
/// `tools::SourceFileOut`. Split out of the tool handler so this mapping is reachable on its own:
/// the handler's own path runs `freshen_now`/`lazy_reindex_if_changed` first, and the failure it
/// reports (a file the index has and the disk will not read) cannot be staged portably on CI.
fn source_file_result(out: crate::tools::SourceFileOut) -> CallToolResult {
    let is_error = out.error;
    let mut content = vec![Content::text(out.text)];
    if let Some(f) = out.file {
        let b64 = base64::engine::general_purpose::STANDARD.encode(&f.bytes);
        content.push(Content::resource(
            ResourceContents::blob(b64, f.filename).with_mime_type(f.mime),
        ));
    }
    if is_error {
        CallToolResult::error(content)
    } else {
        CallToolResult::success(content)
    }
}

/// Project a gate outcome into the JSON the `verify` tool returns, by serving profile. Reader gets a
/// terse verdict (decision + score + one-line reason) so a weak reader isn't tempted to reinterpret
/// the internals; Editor/Full get the full diagnostic (bucket, threshold, rare-token counts, the
/// ungrounded tokens, chunk count) for calibration and debugging.
fn project_verify(
    profile: Profile,
    o: &crate::gate::GateOutcome,
    n_chunks: usize,
) -> serde_json::Value {
    match profile {
        // Reader gets: decision, score, a SHORT static reason (no token prose), and the
        // ungrounded tokens as their OWN structured field — so the answering agent can drop or
        // reground the unsupported specific and re-verify. The Editor-only internals
        // (threshold/bucket/rare_total/rare_ungrounded) stay out of the Reader arm. Built by the
        // one shared builder so this can't drift from the eval-side executor.
        Profile::Reader => crate::gate::reader_verify_json(o, n_chunks),
        // Editor/Full get the full diagnostic (incl. the ungrounded token list), built by the one
        // shared builder so the shape can't drift from the eval/calibration side (`gate::verify_json`).
        Profile::Editor | Profile::Full => crate::gate::full_diagnostic_json(o, n_chunks),
    }
}

#[tool_router]
impl GlossaServer {
    // keep in sync with registry::DESC_SEARCH (rmcp's #[tool(description=…)] rejects a
    // non-literal path expr; the mcp_advertised_set_matches_catalog_full_profile test enforces byte-equality).
    #[tool(
        description = "Full-text search over the knowledge base — natural-language keywords (morphology-aware, BM25-ranked), NOT a regex. Returns ranked hits, one per line as `path#n · label · snippet`. Open a hit with `read(path#n)` — copy that leading token exactly as shown; the same token is what a node's `source_path` takes to ground it. Scope with optional glob/file_type filters; for an exact token or code use `grep` instead. Hits are ranked best-first — the top few usually contain the answer, so read those rather than running many searches."
    )]
    async fn search(
        &self,
        Parameters(a): Parameters<SearchArgs>,
    ) -> Result<CallToolResult, McpError> {
        let key = format!("search:{a:?}");
        // Retrieval now WAITS, up to the search budget, for a stale hit to be reindexed — so it may
        // not run on the tokio task. `mcp.rs:1775-1778` calls a sleeping lock-wait on an async task
        // "the textbook form of the mistake", and this is the same mistake with a different sleep.
        // `spawn_blocking` rather than `block_in_place`: the Windows-service path builds a
        // CURRENT-THREAD runtime (`service.rs:245`), where `block_in_place` panics.
        let me = self.clone();
        let args = a.clone();
        let (mut out, hits, dropped_stale) =
            tokio::task::spawn_blocking(move || me.search_blocking(args))
                .await
                .map_err(|e| internal(anyhow::anyhow!("search task failed: {e}")))?
                .map_err(internal)?;
        let h = self.handle().map_err(internal)?;
        // Nothing in the text: the reasoning graph may still name this. Appended only here, on
        // `search` only, and only when the graph is live — see
        // `recovery::graph_pointer_for_empty_search` for the measurements that drew those lines
        // (zero results is a `grep` phenomenon, non-emptiness alone is near-worthless, and the
        // `edges_labeled` probe owns the latency tail). `raw` is a display call and stays verbatim.
        // `cfg!` as well as the flag: a build without the graph would otherwise parse the ontology
        // and query an empty stub on EVERY search that found nothing, for an answer that cannot
        // exist.
        // `dropped_stale == 0` is the drop rule's last row: a result emptied by DROPPING already
        // says so in its own text, and firing the graph pointer on top would tell the agent the
        // corpus holds nothing on a query where matches were found and discarded.
        if hits.is_empty()
            && dropped_stale == 0
            && self.graph_on
            && cfg!(feature = "graph")
            && !a.raw.unwrap_or(false)
        {
            let spec = crate::tools::ChainSpec::from_ontology(&self.ontology());
            if let Some(pointer) = crate::tools::recovery::graph_pointer_for_empty_search(
                &h.idx(),
                Some(&h.graph),
                &spec,
                &a.query,
                &self.trace,
            ) {
                out.text.push_str(&pointer);
            }
        }
        let ids: Vec<String> = search_signal_ids(&hits);
        out.text = self.apply_signals(
            "search",
            &key,
            ids,
            a.raw.unwrap_or(false),
            Some(a.query.as_str()),
            out.text,
        );
        Ok(text_result(out))
    }

    // keep in sync with registry::DESC_READ (see search's comment above for why this is a literal).
    #[tool(
        description = "Read material by reference. Usually a document chunk: pass the copy-ready `path#n` token exactly as a search/grep/read result showed it (or `path` plus chunk number `n` separately; for PDFs `n` is the page). It returns the chunk's WHOLE text — for a large chunk that is a lot, and a table in its middle is easy to under-read; when you only need a value or its table, `grep` that value with `context` and read just the window instead. If a PDF table page is hard to read as text, call read again with `page_image: true` to return a 200 DPI JPEG instead (requires the server started with --vision). Returns the full text plus prev/next chunk references, also `path#n`; if `n` is out of range the reply states the valid range. That same `path#n` token is what a node's `source_path` takes to ground it — an ungrounded query-side node should OMIT `source_path` entirely. You may ALSO pass a graph NODE id (e.g. a Resolution id like `res:4506ffa9` from a `glossary` line) as `path` on its own — it returns that node plus every evidence chunk it and its 1-hop chain MENTION, each labelled with where it came from. The `#n` after a document path is a page number (PDF) or a heading from a search/grep result; a node handle goes in `path` by itself rather than appended after a `#`. If you do append a node handle to a document path, read still resolves it to that node's grounded chunk."
    )]
    async fn read(&self, Parameters(a): Parameters<ReadArgs>) -> Result<CallToolResult, McpError> {
        // Off the async task: `lazy_reindex_if_changed` now SUBMITS AND WAITS (up to the search
        // budget) so `read` cannot serve the stale chunk it just queued — and a wait on a tokio
        // task is the mistake `mcp.rs` already names a few lines below. On the Windows-service
        // CURRENT-THREAD runtime it would stall the whole server.
        let freshness = {
            let me = self.clone();
            let path = a.path.clone();
            tokio::task::spawn_blocking(move || me.lazy_reindex_if_changed(&path))
                .await
                .unwrap_or(Freshness::Fresh)
        };
        let h = self.handle().map_err(internal)?;
        let page_image = !self.no_image && a.page_image.unwrap_or(false);
        let include_images = !self.no_image && a.include_images.unwrap_or(true);
        let raw = a.raw.unwrap_or(false);
        // Tracked id = what was actually read, so distinct chunks/nodes are distinct: `path#n` for a
        // chunk (a bare `path` gets the `#n` appended); a node handle in `path` collapses to itself.
        // This is what keeps `read(doc#2)` and `read(doc#6)` from folding into one id under dedup.
        // A display/canvas call passes `raw:true`, which bypasses the tracker entirely (spec §4.3).
        let key = if a.path.contains('#') {
            a.path.clone()
        } else {
            format!("{}#{}", a.path, a.n)
        };
        Ok(read_common(
            &self.state_base,
            &h.idx(),
            Some(&h.graph),
            &a.path,
            a.n as u64,
            page_image,
            include_images,
            &self.trace,
            // Governed like the other retrieval tools: an agent re-reading identical refs trips the
            // anti-loop, but a `raw` display fetch (and every call when dedup is off) passes straight
            // through — `apply_signals` short-circuits on `raw`/`!dedup_enabled`.
            //
            // Before that, a page with no text layer gets told how to SEE it. The advice only makes
            // sense where this layer knows two things `tools::read` cannot: that this server was
            // started with image delivery available (`--vision`, i.e. `!no_image`), and that the
            // caller did not already ask for the image. Gated on PDF because that is what
            // `page_image` renders — on any other type it would be advice that cannot be followed.
            |body| {
                let body = if !self.no_image
                    && !page_image
                    && body.contains(crate::tools::NO_TEXT_FRAGMENT)
                    && a.path
                        .split('#')
                        .next()
                        .unwrap_or(&a.path)
                        .to_lowercase()
                        .ends_with(".pdf")
                {
                    format!(
                        "{body}\n(no text layer — if this page is a scan, read it again with \
                         page_image: true to get the rendered page as an image)"
                    )
                } else {
                    body
                };
                // LAST RESORT, not the plan. The refresh above normally lands and the text is
                // fresh; this fires only when it could not — a peer process held the lock past the
                // budget, or the file could not be stat'd at all. `read` serves one chunk and has
                // nothing else to return, so it answers from the previously indexed text and says
                // so: an answer presented as current when it is not is worse than a caveat.
                let body = format!("{body}{}", freshness.caveat());
                self.apply_signals("read", &key, vec![key.clone()], raw, None, body)
            },
        ))
    }

    // keep in sync with registry::DESC_VERIFY (see search's comment above for why this is a literal;
    // the mcp_advertised_set_matches_catalog_full_profile test enforces byte-equality with the catalog constant).
    #[tool(
        description = "Check text against the knowledge base. WITH chunk_paths: gate whether the answer is grounded in those cited chunks (serve/abstain) — pass the final answer and the chunk paths it rests on. WITHOUT chunk_paths: check whether the text's terms exist in the KB vocabulary and get did-you-mean suggestions for unknown/misspelled ones."
    )]
    async fn verify(
        &self,
        Parameters(a): Parameters<VerifyArgs>,
    ) -> Result<CallToolResult, McpError> {
        let glossa_dir = self.state_base.join(".glossa");
        let paths = a.chunk_paths.unwrap_or_default();
        // No chunks ⇒ chunk-free mode: check the text's terms against the KB vocabulary
        // (did-you-mean for unknown/misspelled query terms) rather than grounding an answer.
        if paths.is_empty() {
            // A build with no graph has no vocabulary to check against, and reporting EVERY content
            // term as unknown is an inverted answer — worse than an error, because the caller reads
            // "none of your terms are in the knowledge base" when the truth is "this build cannot
            // tell". The same hazard with the feature ON — a corpus that never ran `generalize` —
            // now lives in `check_question` itself (ledger B5), which is where the vocabulary is
            // actually known; this branch stays only because the stub store cannot be queried at
            // all. Both answer in the SAME shape, so a caller has one field to read rather than two.
            if !cfg!(feature = "graph") {
                let report = crate::gate::question::QuestionReport {
                    terms: Vec::new(),
                    unavailable: Some(
                        "this build has no knowledge graph, so question terms cannot be checked \
                         against a vocabulary; pass chunk_paths to ground an answer instead, which \
                         needs no graph",
                    ),
                };
                let json = serde_json::to_value(report)
                    .map_err(|e| McpError::internal_error(format!("verify: {e}"), None))?;
                return Ok(CallToolResult::success(vec![Content::json(json)?]));
            }
            let h = self.handle().map_err(internal)?;
            let report = crate::gate::question::check_question(&h.graph, &a.text)
                .map_err(|e| McpError::internal_error(format!("verify: {e}"), None))?;
            let json = serde_json::to_value(report)
                .map_err(|e| McpError::internal_error(format!("verify: {e}"), None))?;
            return Ok(CallToolResult::success(vec![Content::json(json)?]));
        }
        let (outcome, n_chunks) = crate::gate::verify_outcome(&glossa_dir, &a.text, &paths)
            .map_err(|e| McpError::internal_error(format!("verify: {e}"), None))?;
        let json = project_verify(self.profile, &outcome, n_chunks);
        Ok(CallToolResult::success(vec![Content::json(json)?]))
    }

    #[tool(
        description = "Deliver the ORIGINAL source file behind a citation to the user for source attribution — NOT for reading its text (use `read` for content). Pass the document `path` from a search/grep result and, for a PDF, the cited page `n`. Returns the file as an embedded resource the client can preview or download, plus a one-line note of what was delivered. A large PDF is delivered as just the cited page (still a real, text-bearing PDF); an oversize non-PDF, or an oversize ref with no page, returns guidance to cite a specific PDF page. Read-only; available in every profile when the server is started with `--source-file`. The file is delivered as its author wrote it. Pass `as_pdf: true` to convert a DOCX to PDF for a client that renders .docx poorly The original always opens."
    )]
    async fn get_source_file(
        &self,
        Parameters(a): Parameters<SourceFileArgs>,
    ) -> Result<CallToolResult, McpError> {
        // Off the async task: `lazy_reindex_if_changed` now SUBMITS AND WAITS (up to the search
        // budget) so `read` cannot serve the stale chunk it just queued — and a wait on a tokio
        // task is the mistake `mcp.rs` already names a few lines below. On the Windows-service
        // CURRENT-THREAD runtime it would stall the whole server.
        let freshness = {
            let me = self.clone();
            let path = a.path.clone();
            tokio::task::spawn_blocking(move || me.lazy_reindex_if_changed(&path))
                .await
                .unwrap_or(Freshness::Fresh)
        };
        let h = self.handle().map_err(internal)?;
        let max = a
            .max_bytes
            .unwrap_or(crate::tools::DEFAULT_SOURCE_MAX_BYTES);
        let mut out = crate::tools::get_source_file(
            &h.idx(),
            Some(&h.graph),
            &a.path,
            a.n.map(u64::from),
            max,
            a.as_pdf.unwrap_or(false),
        );
        // Same last resort as `read`, for the same reason — appended to the line that already
        // states what was delivered, so the model cites honestly.
        if !out.error {
            out.text.push_str(freshness.caveat());
        }
        Ok(source_file_result(out))
    }

    // keep in sync with registry::DESC_GLOSSARY (see search's comment above for why this is a literal).
    #[tool(
        description = "Resolve a concept (a symptom, error, component or task in a few words) to graph nodes. A reasoning node prints its `id [type] label` followed by its full chain — cause → resolution — each with a `read(path#n)` anchor, so ONE call gives you the likely fix. The line may also show `· comm N · pr …` — the problem cluster id. After a hit, call `related(<that node id>)` to list alternate and related cases before searching again. Structural Section/Document nodes show their `path#n` anchor — that same token grounds a node's `source_path` (omit `source_path` entirely for an ungrounded query-side node). Empty result = nothing matches yet. Morphology-aware over labels/aliases. Also call it before creating a node, to REUSE an existing one."
    )]
    async fn glossary(
        &self,
        Parameters(a): Parameters<GlossaryArgs>,
    ) -> Result<CallToolResult, McpError> {
        let h = self.handle().map_err(internal)?;
        let spec = crate::tools::ChainSpec::from_ontology(&self.ontology());
        let stale = crate::tools::StaleChecker::new(self.roots.clone());
        let key = format!("glossary:{a:?}");
        let body = crate::tools::glossary_with_query(
            &h.idx(),
            &h.graph,
            &a.name,
            Some(a.query.as_str()).filter(|s| !s.is_empty()),
            &spec,
            &self.trace,
            a.as_of.as_deref(),
            Some(&stale),
            a.scope.as_deref(),
        );
        let ids = crate::tools::retrieval_progress::extract_node_ids(&body);
        let body = self.apply_signals(
            "glossary",
            &key,
            ids,
            a.raw.unwrap_or(false),
            Some(a.name.as_str()),
            body,
        );
        Ok(CallToolResult::success(vec![Content::text(body)]))
    }

    #[tool(
        description = "Broaden a `glossary` hit — list OTHER solved cases linked to the same node. Call AFTER `glossary` when the cause→resolution chain is close but not quite right, you want alternates, or before running another search. Pass the reasoning-node `node` id copied from the glossary line (the token before `[Symptom]`/`[Cause]`/`[Resolution]`, e.g. `sym:...`), or a chunk `path` + `n`. Each line is prefixed and has a `read(path#n)` anchor: `SIMILAR` — paraphrase cases that share evidence; `COMMUNITY` — other nodes in the same problem cluster (same `comm N` as the glossary suffix), top by centrality. Empty → try another glossary term or fall back to search/grep. For the node's OWN chain, use `glossary` — not related."
    )]
    async fn related(
        &self,
        Parameters(a): Parameters<RelatedArgs>,
    ) -> Result<CallToolResult, McpError> {
        let h = self.handle().map_err(internal)?;
        let stale = crate::tools::StaleChecker::new(self.roots.clone());
        let key = format!("related:{a:?}");
        let body = crate::tools::related(
            &h.idx(),
            &h.graph,
            a.node.as_deref(),
            a.path.as_deref(),
            a.n,
            &self.trace,
            a.as_of.as_deref(),
            Some(&stale),
            a.scope.as_deref(),
        );
        let ids = crate::tools::retrieval_progress::extract_node_ids(&body);
        let body = self.apply_signals("related", &key, ids, a.raw.unwrap_or(false), None, body);
        Ok(CallToolResult::success(vec![Content::text(body)]))
    }

    #[tool(
        description = "List a node's DIRECT structural edges (its actual typed relationships — e.g. what it REFERENCES, what CONSTRAINS it), one hop, each with the real edge direction (-> outgoing, <- incoming) and a `read(path#n)` anchor. Pass a `node` id (from `glossary`) or a chunk `path`+`n`. Filter with `edge_types` (relation names) and `direction` (out/in/both). This is FACTUAL graph structure — for fuzzy 'similar cases' use `related`; for how two nodes connect (possibly across documents) use `reach`. Empty => no such edges."
    )]
    async fn neighbors(
        &self,
        Parameters(a): Parameters<NeighborsArgs>,
    ) -> Result<CallToolResult, McpError> {
        let h = self.handle().map_err(internal)?;
        let direction = a.direction.as_deref().unwrap_or("both");
        let stale = crate::tools::StaleChecker::new(self.roots.clone());
        let key = format!("neighbors:{a:?}");
        let body = crate::tools::neighbors(
            &h.idx(),
            &h.graph,
            a.node.as_deref(),
            a.path.as_deref(),
            a.n,
            a.edge_types.as_deref(),
            direction,
            &self.trace,
            a.as_of.as_deref(),
            Some(&stale),
            a.scope.as_deref(),
        );
        let ids = crate::tools::retrieval_progress::extract_node_ids(&body);
        let body = self.apply_signals("neighbors", &key, ids, a.raw.unwrap_or(false), None, body);
        Ok(CallToolResult::success(vec![Content::text(body)]))
    }

    // keep in sync with registry::DESC_REACH (see search's comment above for why this is a literal).
    #[tool(
        description = "Cross-document reasoning bridge — the ONE traversal tool, two directions. Omit `to` for DISCOVERY: walk `relation` forward from `from`, crossing document boundaries on shared mentions (the bridge, on by default), and return every node reached as a candidate answer — use this to resolve a relational multi-hop instead of inferring it from prose. Pass `to` for VERIFY: does a grounded path from `from` to that specific candidate exist (a self-check on an answer you already produced)? `relation` fuzzy-matches an ontology edge type (omit = all chaining relations, undirected). Each hop prints its real edge direction (--REL--> / <--REL--) with a `read(path#n)` anchor, or `↝ bridged on \"<term>\"` where the reasoning crossed a document — never a silent jump; that same `path#n` token grounds a node's `source_path` (omit it for an ungrounded query-side node). Give `from`/`to` as node ids (from `glossary`) or as `from_path`+`from_n` / `to_path`+`to_n` chunk refs. `max_depth` defaults to 6 (max 12); `bridge` defaults to true (false = graph-only, in-document connectivity — this reproduces the old `path` tool). For a node's own direct edges use `neighbors`."
    )]
    async fn reach(
        &self,
        Parameters(a): Parameters<ReachArgs>,
    ) -> Result<CallToolResult, McpError> {
        let h = self.handle().map_err(internal)?;
        let ont = self.ontology();
        let key = format!("reach:{a:?}");
        let body = crate::tools::reach(
            &h.idx(),
            &h.graph,
            &ont,
            a.from.as_deref(),
            a.from_path.as_deref(),
            a.from_n,
            a.relation.as_deref(),
            a.to.as_deref(),
            a.to_path.as_deref(),
            a.to_n,
            a.max_depth.unwrap_or(6),
            a.bridge.unwrap_or(true),
            &self.trace,
            a.scope.as_deref(),
        );
        let ids = crate::tools::retrieval_progress::extract_node_ids(&body);
        let body = self.apply_signals("reach", &key, ids, a.raw.unwrap_or(false), None, body);
        Ok(CallToolResult::success(vec![Content::text(body)]))
    }

    #[tool(
        description = "Update the index + structural graph. No args: incremental over the whole knowledge base. force=true: full rebuild from scratch. path=<doc>: reindex just that one document (picks up an in-place edit)."
    )]
    async fn index(
        &self,
        Parameters(a): Parameters<IndexArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = std::time::Instant::now();
        if let Some(p) = a.path.as_deref() {
            /// What the blocking half decided, so the async half can phrase it.
            enum OneFile {
                NotIndexed,
                Busy(String),
                Done(String),
            }
            // Everything here is blocking: a tantivy open, a lock wait that SLEEPS up to 3s, and
            // the extraction itself. Running it on the async worker parked that worker for the
            // whole of it — a `std::thread::sleep` inside an async fn is the textbook form of the
            // mistake, and it sat 13 lines above a `spawn_blocking` that got it right.
            let roots = self.roots.clone();
            let base = self.state_base.clone();
            let want = p.to_string();
            let worker = self.worker.clone();
            let read_budget = self.read_budget;
            let outcome = tokio::task::spawn_blocking(move || -> anyhow::Result<OneFile> {
                let idx = crate::index::store::DocIndex::open_or_create_at(&roots, &base)?;
                let Some(rel) = idx.canonical_document_path(&want) else {
                    return Ok(OneFile::NotIndexed);
                };
                // The hand-rolled lock loop that used to live here is gone: the worker owns the
                // lock and answers contention ONE way. The wait is the READ budget, not the search
                // one: the caller asked for this exact file to be indexed, and three seconds made a
                // busy worker answer "ask again" while the job it was asked for was already
                // running.
                match worker
                    .submit(
                        crate::index::worker::Job::Documents(vec![rel.clone()]),
                        crate::index::worker::Priority::Urgent,
                    )
                    .wait(read_budget)
                {
                    crate::index::worker::Done::Ran(_) => Ok(OneFile::Done(rel)),
                    // `Contended` is a peer PROCESS holding the lock; `TimedOut` is our own worker
                    // still busy with it. Both mean the same thing to the caller: ask again.
                    crate::index::worker::Done::Contended
                    | crate::index::worker::Done::TimedOut
                    | crate::index::worker::Done::Cancelled => Ok(OneFile::Busy(rel)),
                    // `Passed` answers a Pass or a Rebuild, never a `Documents` job — getting one
                    // here would be a worker bug, so it is reported as a failure rather than
                    // quietly rendered as success.
                    other => {
                        tracing::warn!("single-file reindex of {rel}: {other:?}");
                        Err(anyhow::anyhow!(
                            "reindexing {rel} failed; the server log has the reason"
                        ))
                    }
                }
            })
            .await
            .map_err(|e| internal(anyhow::anyhow!("index task failed to run: {e}")))?
            .map_err(internal)?;
            let (rel, done) = match outcome {
                OneFile::NotIndexed => {
                    return Ok(CallToolResult::success(vec![Content::text(format!(
                        "not an indexed document: {p}"
                    ))]))
                }
                OneFile::Busy(rel) => (rel, false),
                OneFile::Done(rel) => (rel, true),
            };
            if done {
                // No `mark_dirty()` here: the worker fires it through `on_committed` for every job
                // that actually wrote, so doing it again would only re-swap the reader.
                return Ok(CallToolResult::success(vec![Content::text(format!(
                    "reindexed {rel} in {}",
                    crate::cli_fmt::format_elapsed(started.elapsed())
                ))]));
            }
            return Ok(CallToolResult::success(vec![Content::text(format!(
                "index busy (another process is indexing), try again: {rel}"
            ))]));
        }
        let forced = a.force.unwrap_or(false);
        // A whole-corpus pass is minutes on a real corpus — measured at 294 s before the graph
        // pairing fix and 43 s after, on 37k chunks. Either number is far too long to hold a tokio
        // worker, and `run_generalize` below already knew that.
        let roots = self.roots.clone();
        let base = self.state_base.clone();
        // Through the worker, like every other write: it is the only lock-taker on a server path,
        // so a rebuild and a search's urgent refresh queue against each other instead of fighting
        // over `index.lock`. `Urgent` because somebody asked for this one explicitly.
        let worker = self.worker.clone();
        let s = tokio::task::spawn_blocking(move || {
            let _ = (&roots, &base);
            // `wait_for_completion`, like the freshness pass: the caller asked for this rebuild
            // explicitly and wants its counts, and a search budget is not a bound on how long a
            // whole-corpus pass may take. Reporting `contended: true` on a timeout would also be a
            // lie — contention is a PEER holding the lock, not our own worker still working.
            match worker
                .submit(
                    crate::index::worker::Job::Rebuild { force: forced },
                    crate::index::worker::Priority::Urgent,
                )
                .wait_for_completion()
            {
                crate::index::worker::Done::Passed(stats) => Ok(stats),
                crate::index::worker::Done::Contended => Ok(crate::index::store::IndexStats {
                    contended: true,
                    ..Default::default()
                }),
                // The reason goes to the LOG, not to the client: a store error carries paths and
                // internals an agent has no use for and should not be handed.
                crate::index::worker::Done::Failed(e) => {
                    tracing::warn!("rebuild failed: {e}");
                    Err(anyhow::anyhow!(
                        "the rebuild failed; the server log has the reason"
                    ))
                }
                other => {
                    tracing::warn!("rebuild did not complete: {other:?}");
                    Err(anyhow::anyhow!("the rebuild did not complete"))
                }
            }
        })
        .await
        .map_err(|e| internal(anyhow::anyhow!("index task failed to run: {e}")))?
        .map_err(internal)?;
        // A pass that never ran has nothing to report and nothing to mark: saying
        // "indexed: 0 added" to a caller who asked for a pass is an inverted answer, and
        // `mark_dirty` would stamp a change time for a change that did not happen. The single-file
        // form of this tool already answers contention this way.
        if s.contended {
            return Ok(CallToolResult::success(vec![Content::text(
                "index busy: another process is indexing this corpus — nothing was done. \
                 Retry in a few seconds.",
            )]));
        }
        self.mark_dirty();
        let mut generalize_note = "";
        if forced {
            // CLI parity (`kb index --force` also re-runs generalize): refresh the derived layer
            // (SIMILAR/closure/communities/node_meta) right away after a full rebuild instead of
            // waiting for the debounced maintenance loop. Use the server's lock-safe path — same
            // spawn_blocking pattern as `maintenance_loop` — so this coordinates via
            // `.glossa/generalize.lock` instead of racing other editors. Best-effort: quietly
            // skipped if another editor already holds the lock.
            let me = self.clone();
            let _ = tokio::task::spawn_blocking(move || me.run_generalize()).await;
            generalize_note = ", generalized derived layer";
        }
        Ok(CallToolResult::success(vec![Content::text(format!(
            "indexed: {} added, {} removed, {} unchanged in {}{}",
            s.added,
            s.removed,
            s.unchanged,
            crate::cli_fmt::format_elapsed(started.elapsed()),
            generalize_note
        ))]))
    }

    #[tool(description = "Resolve a name to existing graph node ids (entity resolution).")]
    async fn resolve(
        &self,
        Parameters(a): Parameters<NameArg>,
    ) -> Result<CallToolResult, McpError> {
        let h = self.handle().map_err(internal)?;
        let g = &h.graph;
        let ids = g.resolve(&a.name).map_err(internal)?;
        // `GraphStore::resolve` returns bare ids with no path info, so scope is applied here in
        // the handler (after resolve returns) rather than in the store fn — see task brief.
        let scope_glob = crate::tools::compile_scope(a.scope.as_deref())
            .map_err(|e| internal(anyhow::anyhow!(e)))?;
        let filtered: Vec<String> = ids
            .into_iter()
            .filter(|id| {
                crate::tools::in_scope(
                    scope_glob.as_ref(),
                    crate::tools::owning_doc(g, id).as_deref(),
                )
            })
            .collect();
        Ok(CallToolResult::success(vec![Content::text(
            filtered.join("\n"),
        )]))
    }

    #[tool(
        description = "Return the knowledge-base ontology as JSON: parameters, constraints, relations, and graph-building patterns. Call first to learn valid node/edge shapes before graph_upsert."
    )]
    async fn get_ontology(
        &self,
        Parameters(_): Parameters<Empty>,
    ) -> Result<CallToolResult, McpError> {
        let ont = self.ontology();
        Ok(CallToolResult::success(vec![Content::text(
            crate::graph::ontology_export::export_pretty(&ont),
        )]))
    }

    #[cfg_attr(not(feature = "constraint"), allow(dead_code))]
    #[tool(
        description = "CSP solver for constraint graphs. Modes: validate, infer, check. Returns actionable feedback when the problem is empty or assignment keys miss Field labels."
    )]
    async fn constraint_solve(
        &self,
        Parameters(_a): Parameters<ConstraintSolveArgs>,
    ) -> Result<CallToolResult, McpError> {
        #[cfg(feature = "constraint")]
        {
            let a = _a;
            let g = GraphStore::open(&self.state_base).map_err(internal)?;
            let ont = self.ontology();
            let problem = crate::constraint_adapter::load_problem(&g, &ont, Some(&a.source_path))
                .map_err(|e| McpError::internal_error(e.to_string(), None))?;

            let mode = match a.mode.as_str() {
                "validate" => glossa_constraint::SolveMode::Validate,
                "infer" => glossa_constraint::SolveMode::Infer,
                "check" => glossa_constraint::SolveMode::Check,
                other => {
                    return Err(McpError::internal_error(
                        format!("unknown mode '{other}': use validate | infer | check"),
                        None,
                    ));
                }
            };

            let assignment: Vec<(String, serde_json::Value)> =
                a.assignment.unwrap_or_default().into_iter().collect();
            let assignment =
                crate::constraint_adapter::resolve_assignment_fields(&g, &problem, &assignment);

            let result = glossa_constraint::solver::solve(&problem, mode, &assignment);

            return Ok(CallToolResult::success(vec![Content::text(
                crate::constraint_adapter::format_solve_feedback(
                    &problem,
                    &result,
                    &assignment,
                    &a.source_path,
                ),
            )]));
        }

        #[cfg(not(feature = "constraint"))]
        {
            Err(McpError::internal_error(
                String::from(
                    "constraint feature is not enabled. Build glossa with --features constraint",
                ),
                None,
            ))
        }
    }

    #[cfg_attr(not(feature = "constraint"), allow(dead_code))]
    #[cfg_attr(not(feature = "constraint"), allow(unused_variables))]
    #[tool(
        description = "Compile all .csp limit tables for doc into the constraint graph (kb graph build). On success: capability scan and per-Field shapes; on failure: compiler-style errors with file/row/field hints. Fix tables with read/note, then call again."
    )]
    async fn graph_build(
        &self,
        Parameters(args): Parameters<GraphBuildArgs>,
    ) -> Result<CallToolResult, McpError> {
        crate::audit::security_event("write", "tool_invoke", "invoked", "-", "graph_build");
        #[cfg(feature = "constraint")]
        {
            let idx =
                crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
                    .map_err(internal)?;
            let g = GraphStore::open(&self.state_base).map_err(internal)?;
            let ont = self.ontology();
            let tables_dir = args.tables_dir.as_deref().map(std::path::Path::new);
            let msg =
                crate::tools::graph_build(&self.state_base, &idx, &g, &ont, &args.doc, tables_dir);
            return Ok(CallToolResult::success(vec![Content::text(msg)]));
        }
        #[cfg(not(feature = "constraint"))]
        {
            Err(McpError::internal_error(
                String::from(
                    "constraint feature is not enabled. Build glossa with --features constraint",
                ),
                None,
            ))
        }
    }

    #[tool(
        description = "Create/update reasoning nodes and directed edges. A GROUNDED node (backed by document evidence) needs a human-readable `label`, `node_type`, and `source_path` set to the exact `path#n` token a search/grep/read result showed you — the same copy-ready reference, unchanged: just the path, `#`, and the INTEGER chunk number, nothing appended (no clause like `4.1`, no note in parentheses). An UNGROUNDED node — a query-side/entry node with no document backing — must OMIT `source_path` entirely; do not invent or guess a value for it. Reference endpoints in `edges` the same way: by label, or a document section as that same `path#n` token. When two nodes share a label but differ in type, a bare label is ambiguous — reference the endpoint by its node id (shown on every graph tool line) or qualify it as `Type:label` (e.g. `Symptom:cache`). To wire an edge to a node you are creating in THIS SAME call, give that node a short `id` handle (e.g. `\"n1\"`) and reference it from an edge's `from`/`to` by that handle — handles are call-scoped, must be unique within the call, and are not persisted; the response returns each handle's real id so you can reference the created node in LATER calls. The response lists written node ids and resolved edges. Send a node and edges that reference it in the same call."
    )]
    async fn graph_upsert(
        &self,
        Parameters(a): Parameters<GraphUpsertArgs>,
    ) -> Result<CallToolResult, McpError> {
        crate::audit::security_event("write", "tool_invoke", "invoked", "-", "graph_upsert");
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let ont = self.ontology();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let (nodes, edges, parse_notes) = (a.nodes, a.edges, a.parse_notes);
        let res = crate::graph::lock::with_graph_write_lock(
            &self.state_base,
            std::time::Duration::from_secs(5),
            || {
                Ok(crate::graph::ops::graph_upsert(
                    &idx, &g, &ont, nodes, edges, now, "agent",
                ))
            },
        );
        let message = match res {
            Ok(out) if parse_notes.is_empty() => out.message,
            Ok(out) => format!("{}\n{}", parse_notes.join("\n"), out.message),
            Err(e) => e.to_string(),
        };
        Ok(CallToolResult::success(vec![Content::text(message)]))
    }

    #[tool(
        description = "Remove reasoning nodes/edges from the graph by label — use it to delete a node or relation you added by mistake or that is no longer valid. Deleting a node also removes edges touching it."
    )]
    async fn graph_delete(
        &self,
        Parameters(a): Parameters<GraphDeleteArgs>,
    ) -> Result<CallToolResult, McpError> {
        crate::audit::security_event("write", "tool_invoke", "invoked", "-", "graph_delete");
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let refs: Vec<crate::graph::agent::EdgeRef> = a
            .edges
            .into_iter()
            .map(|e| crate::graph::agent::EdgeRef {
                from: e.from,
                edge_type: e.edge_type,
                to: e.to,
            })
            .collect();
        let nodes = a.nodes;
        let msg = match crate::graph::lock::with_graph_write_lock(
            &self.state_base,
            std::time::Duration::from_secs(5),
            || Ok(crate::graph::ops::graph_delete(&idx, &g, nodes, refs)),
        ) {
            Ok(m) => m,
            Err(e) => e.to_string(),
        };
        Ok(CallToolResult::success(vec![Content::text(msg)]))
    }

    #[tool(
        description = "Edit an existing graph node in place — change its label or type, and/or ADD search aliases to it (`add_aliases`: extra phrasings users might type), while keeping its id and all its edges (delete-and-recreate would drop the edges). `add_aliases` only appends to an existing node; it never creates a node or edge. Identify the node by its label. To correct an edge, remove it with graph_delete and add the right one with graph_upsert."
    )]
    async fn graph_update(
        &self,
        Parameters(a): Parameters<GraphUpdateArgs>,
    ) -> Result<CallToolResult, McpError> {
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let updates = a.into_updates();
        let msg = match crate::graph::lock::with_graph_write_lock(
            &self.state_base,
            std::time::Duration::from_secs(5),
            || Ok(crate::graph::ops::graph_update(&g, updates)),
        ) {
            Ok(m) => m,
            Err(e) => e.to_string(),
        };
        Ok(CallToolResult::success(vec![Content::text(msg)]))
    }

    #[tool(
        description = "Recompute the graph's DERIVED layer from what is currently stored: transitive-closure edges, SIMILAR links, communities and centrality (these surface in `glossary`/`related`). Non-destructive — it never deletes or merges nodes. Run it after a batch of edits to refresh the derived view."
    )]
    async fn graph_generalize(
        &self,
        Parameters(_): Parameters<Empty>,
    ) -> Result<CallToolResult, McpError> {
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let ont = self.ontology();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // Non-destructive (shared with the eval enricher → identical output).
        Ok(CallToolResult::success(vec![Content::text(
            crate::graph::ops::graph_generalize(&g, &ont, now),
        )]))
    }

    #[tool(
        description = "Diagnose graph health: the four doubts — ungrounded nodes (a requires-grounding node with no live MENTIONS), stale nodes (the source file backing a node has changed since it was recorded), incomplete nodes (off-spine / degenerate, on no complete reasoning chain), and dangling nodes (a query-side node whose chain reaches no live grounded terminal). Report-only by default. relink is the non-destructive repair: it re-points the groundings (MENTIONS + provenance) of relocated or relabeled documents — the report's `relinkable` group — onto the live structural nodes they now live under, so nodes that only LOOK ungrounded stop being reported as such. It deletes nothing and backs up graph.sqlite first. It never touches the `ambiguous` group (two live candidates) or the `orphans` group (no candidate at all) — those need a human, which is why some nodes still remain reported after a successful relink. relink cannot be combined with any prune_* in one call and such a call is refused: the prune is computed from the report taken BEFORE relink ran, so it would delete the very nodes relink just re-grounded. The right order is relink alone first, then a separate graph_doctor call to prune what genuinely remains. The deletions — prune_incomplete / prune_ungrounded / prune_dangling / prune_stale, each opt-in — are a last resort: prefer relink, restoring the terminal, or re-syncing/rebuilding the source over deleting. prune_ungrounded is refused outright, even on its own (no relink requested), while the report's `relinkable` group is non-empty — those nodes are relocated/relabeled docs a plain relink call would fix for free, so call relink first instead. This never blocks on `ambiguous` or `orphans` alone, since relink can't fix either. The response includes the relinked and pruned counts."
    )]
    async fn graph_doctor(
        &self,
        Parameters(a): Parameters<DoctorArgs>,
    ) -> Result<CallToolResult, McpError> {
        let relink = a.relink.unwrap_or(false);
        let prune_incomplete = a.prune_incomplete.unwrap_or(false);
        let mut prune_ungrounded = a.prune_ungrounded.unwrap_or(false);
        let mut prune_dangling = a.prune_dangling.unwrap_or(false);
        let mut prune_stale = a.prune_stale.unwrap_or(false);
        // Refuse the combo BEFORE any work — opening the store, diagnosing, backing up, relinking
        // or pruning. Same predicate the CLI refuses on (`relink_prune_conflict`), so the two entry
        // points cannot drift on the rule: a prune in the same call runs against the report taken
        // before relink, and would delete exactly the nodes relink just re-grounded.
        if crate::graph::doctor::relink_prune_conflict(
            relink,
            prune_incomplete,
            prune_ungrounded,
            prune_dangling,
            prune_stale,
        ) {
            return Err(McpError::invalid_params(
                "relink cannot be combined with any prune_* in one call: relink re-grounds nodes \
                 that the prune (computed from the report taken before relink ran) would then \
                 delete. Call graph_doctor with relink alone first, then call it again to prune \
                 what genuinely remains.",
                None,
            ));
        }
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let ont = self.ontology();
        let report = crate::graph::doctor::doctor(&g, &ont, &self.roots).map_err(internal)?;
        let mut out = crate::graph::ops::fmt_doctor_report(&report);
        if relink && !report.relink.relinkable.is_empty() {
            // Non-destructive, but `apply_relink` rewrites edges/provenance in place and there is
            // no undo command — take the same restore point the CLI takes, via the same function.
            crate::graph::doctor::backup_before_relink(&self.state_base).map_err(internal)?;
            let applied =
                crate::graph::doctor::apply_relink(&g, &report.relink).map_err(internal)?;
            out.push_str(&format!(
                "relinked: repointed={} duplicates_dropped={}\n",
                applied.repointed, applied.dropped
            ));
        }
        // Mass-wipe guards (ontology-mismatch symptom): refuse a destructive bucket that would wipe
        // the reasoning layer wholesale. Same checks the CLI applies; MCP never force-overrides.
        let mut refusals: Vec<String> = Vec::new();
        if prune_ungrounded {
            if let Some(reason) = crate::graph::doctor::bucket_prune_risk(
                report.ungrounded.len(),
                "ungrounded",
                &report,
                &g,
                &ont,
            ) {
                prune_ungrounded = false;
                refusals.push(reason);
            }
        }
        if prune_stale {
            if let Some(reason) = crate::graph::doctor::bucket_prune_risk(
                report.stale.len(),
                "stale",
                &report,
                &g,
                &ont,
            ) {
                prune_stale = false;
                refusals.push(reason);
            }
        }
        if prune_dangling {
            if let Some(reason) = crate::graph::doctor::dangling_prune_risk(&report, &g, &ont) {
                prune_dangling = false;
                refusals.push(reason);
            }
        }
        if prune_incomplete || prune_ungrounded || prune_dangling || prune_stale {
            let (inc, ung, dang, stale) = crate::graph::doctor::prune(
                &g,
                &report,
                &crate::graph::doctor::PruneOpts {
                    incomplete: prune_incomplete,
                    ungrounded: prune_ungrounded,
                    dangling: prune_dangling,
                    stale: prune_stale,
                },
            )
            .map_err(internal)?;
            out.push_str(&format!(
                "pruned: incomplete={inc} ungrounded={ung} dangling={dang} stale={stale}\n"
            ));
        }
        for reason in refusals {
            out.push_str(&format!(
                "prune REFUSED: {reason}. A human can override with: kb graph doctor <path> --prune-<bucket> --force\n"
            ));
        }
        Ok(CallToolResult::success(vec![Content::text(out)]))
    }

    #[tool(
        description = "Universal graph statistics. Default (summary) mode: node counts by type and edge counts by relation, plus a per-community overview (each community's size and up to eight nodes ranked by centrality: `id [type] label`, PageRank). Pass a document (its path — under `doc` OR `node`, resolved leniently) to list that document's owned non-structural nodes (`source_path` scope only) with all outgoing edges (type → target label or path#n). Ontology-independent. Pass `node` (a node id) to switch to node-inspection mode: everything about that one node — id, type, label, aliases, and every outgoing/incoming edge with the neighbour's label."
    )]
    async fn graph_stats(
        &self,
        Parameters(a): Parameters<GraphStatsArgs>,
    ) -> Result<CallToolResult, McpError> {
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        // Lenient doc resolution: an argument that names a DOCUMENT — whether under
        // `doc` or `node`, and even if slightly mistyped — routes to that document's
        // owned-node inventory (+ MENTIONS), so `graph_stats("<doc>")`
        // works regardless of the arg key. A `node` that is a real graph-node id still
        // gets node-inspection.
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        let doc = a
            .doc
            .as_deref()
            .map(|d| {
                idx.canonical_document_path(d)
                    .unwrap_or_else(|| d.to_string())
            })
            .or_else(|| {
                a.node
                    .as_deref()
                    .and_then(|s| idx.canonical_document_path(s))
            });
        if let Some(doc) = doc {
            let mut out = crate::tools::graph_stats(&g);
            out.push('\n');
            out.push_str(&crate::tools::checklist_coverage_report(&g, &doc));
            return Ok(CallToolResult::success(vec![Content::text(out)]));
        }
        if let Some(id) = a.node.as_deref() {
            return Ok(CallToolResult::success(vec![Content::text(
                crate::tools::node_inspect(&g, id),
            )]));
        }
        Ok(CallToolResult::success(vec![Content::text(
            crate::tools::graph_stats(&g),
        )]))
    }

    // keep in sync with registry::DESC_SQL (see search's comment above for why this is a literal;
    // `sql_tool_description_matches_registry_desc_sql` below fails the build if these drift).
    #[tool(
        description = "Run a read-only SQL SELECT over the reasoning graph to compute/aggregate/rank/filter/traverse-by-join over facts and edges; an empty query returns the schema. Tables: nodes(id, node_type, label), edges(efrom, edge_type, eto), node_validity(node_id, valid_from, ...), edges_labeled(src_label, edge_type, dst_label, efrom, eto). This is SQLite (read-only SELECT). LIKE is case-insensitive incl. Cyrillic; ILIKE is accepted and treated as LIKE; no trailing ';' needed."
    )]
    async fn sql(
        &self,
        Parameters(a): Parameters<GraphQueryArgs>,
    ) -> Result<CallToolResult, McpError> {
        let g = GraphStore::open(&self.state_base).map_err(internal)?;
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        let key = format!("sql:{a:?}");
        let body = crate::tools::sql(&idx, &g, &a.sql, &self.trace);
        let ids = crate::tools::retrieval_progress::extract_node_ids(&body);
        let body = self.apply_signals("sql", &key, ids, a.raw.unwrap_or(false), None, body);
        Ok(CallToolResult::success(vec![Content::text(body)]))
    }

    // keep in sync with registry::DESC_GREP (see search's comment above for why this is a literal).
    #[tool(
        description = "Find an exact string in the text — a code, identifier, parameter name, or a value (e.g. `maxTsdr`, `M6`, `250`). ripgrep regex supported; smart-case. Use it whenever you know a precise token to locate (beats keyword `search`; for fuzzy/conceptual lookup use `search`). TO READ A TABLE, grep one of its values with `context` set to ~20-40: the reply then carries that many lines around each hit — a focused window onto the table — so you get the whole column in one call without reading the entire chunk. Returns a `path#n` heading per chunk, then that chunk's lines — `: line` for a match, `- line` for a context line; the heading is the citation to copy, and runs of blank context lines collapse to one. Reach for `read(path#n)` only when you actually need a whole chunk, not to locate a value; that same `path#n` token is what a node's `source_path` takes to ground it. `.` STOPS AT THE END OF A LINE, so `A.*B` matches only within one line — a chunk is a whole page or section, so two things you want are usually on different lines: pass `multiline: true` to match across them. Other flags mirror ripgrep: -i/-F/-w, -o only-matching, -n line-number, -c count, -m max-count, -U multiline."
    )]
    async fn grep(&self, Parameters(a): Parameters<GrepArgs>) -> Result<CallToolResult, McpError> {
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        let opts = crate::grep::GrepOpts {
            ignore_case: a.ignore_case.unwrap_or(false),
            fixed: a.fixed.unwrap_or(false),
            word: a.word.unwrap_or(false),
            // Explicit `glob` wins; otherwise `path` scopes the search to that one document.
            glob: a
                .glob
                .or_else(|| a.path.as_deref().map(crate::grep::path_to_glob)),
            file_type: a.file_type,
            // -A/-B take precedence over the shared -C on their respective side.
            before: a.before.or(a.context).unwrap_or(0),
            after: a.after.or(a.context).unwrap_or(0),
            only_matching: a.only_matching.unwrap_or(false),
            line_number: a.line_number.unwrap_or(false),
            count: a.count.unwrap_or(false),
            max_count: a.max_count,
            multiline: a.multiline.unwrap_or(false),
            line_cap: None,
            path: a.path,
            scope: a.scope,
        };
        Ok(text_result(crate::tools::grep(
            &self.state_base,
            &idx,
            &a.pattern,
            &opts.with_default_context(),
            &self.trace,
            &self.refresher(),
        )))
    }

    // keep in sync with registry::DESC_GLOB (see search's comment above for why this is a literal).
    #[tool(
        description = "List knowledge-base documents whose path matches a ripgrep `-g` glob (e.g. `*` or `**/*` for all documents, or `*<name-fragment>*` to find a file by name). Returns one `path  (N chunks)` per line — use it to discover what documents exist or find a file by name, then `read(path, n)` or scope a `search`/`grep` to it. N is the document's last page/section number; every page 1..N is addressable (blank pages return empty text)."
    )]
    async fn glob(&self, Parameters(a): Parameters<GlobArgs>) -> Result<CallToolResult, McpError> {
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        Ok(text_result(crate::tools::glob(
            &idx,
            &a.pattern,
            &self.trace,
        )))
    }

    // keep in sync with registry::DESC_FD (see search's comment above for why this is a literal).
    #[tool(
        description = "Find documents and FOLDERS in the knowledge base by name, extension, type, depth, size or modification date, using `fd`'s syntax — the fastest way to see what a corpus holds and where. `pattern` is a REGEX matched against the NAME with smart case (no upper-case letter = case-insensitive); `path` scopes to a key prefix INSIDE the corpus. Returns one doc key per line, or detail columns under `list_details` (kind, date, size, chunk count for a file or document count for a folder, and `(note)` / `(not indexed)` markers). Notebook notes are listed too and marked `(note)`: an `ocr.md` note carries a scanned document's text layer, so it is content rather than an aside — exclude them by name (`exclude: '*/ocr.md'`) if you want only the walked files. Deliberate differences from fd: `full_path` matches the stored doc key (fd matches an absolute path — we have none to offer); `max_depth` counts key segments after the root label; dates are a file's last WRITE and there is no creation-date filter (a copied corpus would report the copy time); `type` has only `f` and `d`, because symlinks, permissions and emptiness are filesystem facts this never reads; and there is no exec, no print0, no absolute-path and no hidden/no-ignore switch — what the indexer skipped is not in the corpus. For text inside documents use `search` or `grep`."
    )]
    async fn fd(
        &self,
        Parameters(a): Parameters<crate::fdq::Flags>,
    ) -> Result<CallToolResult, McpError> {
        let idx = crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
            .map_err(internal)?;
        Ok(text_result(crate::tools::fd(
            &idx,
            &self.roots,
            &self.state_base,
            &a,
            &self.trace,
        )))
    }

    #[cfg_attr(not(feature = "notebook"), allow(dead_code))]
    #[tool(
        description = "Create, fully replace, or (with append=true) extend a notebook note bound to an indexed document. Notes are free-form: pick any extension (e.g. `.md`) that fits the content. Without append, an existing file is OVERWRITTEN; pass append=true to add to it. The `.csp` extension is a special validated limit-table format (tab-separated rows, first line = column headers) used only by the constraint-graph workflow — don't use it for ordinary notes. Use `fd`/read/del afterward with the note path `fd` shows (`<document>/<file>`)."
    )]
    async fn note(&self, Parameters(a): Parameters<NoteArgs>) -> Result<CallToolResult, McpError> {
        crate::audit::security_event("write", "tool_invoke", "invoked", "-", "note");
        #[cfg(feature = "notebook")]
        {
            let idx =
                crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
                    .map_err(internal)?;
            let msg = crate::tools::note(
                &self.state_base,
                &idx,
                &a.doc,
                &a.file,
                &a.content,
                a.append.unwrap_or(false),
            );
            return Ok(CallToolResult::success(vec![Content::text(msg)]));
        }
        #[cfg(not(feature = "notebook"))]
        {
            Err(McpError::internal_error(
                String::from(
                    "notebook feature is not enabled. Build glossa with --features notebook",
                ),
                None,
            ))
        }
    }

    #[cfg_attr(not(feature = "notebook"), allow(dead_code))]
    #[tool(
        description = "Delete a notebook note by path (the `<document>/<file>` path `fd` lists)."
    )]
    async fn del(
        &self,
        Parameters(a): Parameters<NotebookPathArgs>,
    ) -> Result<CallToolResult, McpError> {
        crate::audit::security_event("write", "tool_invoke", "invoked", "-", "del");
        #[cfg(feature = "notebook")]
        {
            let idx =
                crate::index::store::DocIndex::open_or_create_at(&self.roots, &self.state_base)
                    .map_err(internal)?;
            let msg = crate::tools::del_note(&self.state_base, &idx, &a.path);
            return Ok(CallToolResult::success(vec![Content::text(msg)]));
        }
        #[cfg(not(feature = "notebook"))]
        {
            Err(McpError::internal_error(
                String::from(
                    "notebook feature is not enabled. Build glossa with --features notebook",
                ),
                None,
            ))
        }
    }

    #[tool(description = "Delete the index + graph for the knowledge base.")]
    async fn purge(&self, Parameters(_): Parameters<Empty>) -> Result<CallToolResult, McpError> {
        let g = self.state_base.join(".glossa");
        if g.exists() {
            std::fs::remove_dir_all(&g).map_err(|e| internal(e.into()))?;
        }
        Ok(CallToolResult::success(vec![Content::text(
            "purged .glossa",
        )]))
    }
}

// Must use the instance router — bare `#[tool_handler]` defaults to
// `Self::tool_router()` (a fresh router), so profile `disable_route` never reaches tools/list.
/// The two MCP prompts this server advertises, with their `list_prompts` descriptions.
/// Extracted so unit tests can check the catalog without constructing a `RequestContext`
/// (rmcp's `Peer::new` is crate-private, so the trait method itself isn't unit-callable here).
fn prompt_catalog() -> Vec<rmcp::model::Prompt> {
    vec![
        rmcp::model::Prompt::new(
            "reader",
            Some(
                "How to answer questions over this corpus using its reasoning graph and \
                 full-text tools.",
            ),
            None,
        ),
        rmcp::model::Prompt::new(
            "editor",
            Some(
                "How to build and maintain this corpus's reasoning graph with read + \
                 graph_upsert.",
            ),
            None,
        ),
    ]
}

/// `get_prompt`'s name-matching logic, extracted for the same reason as `prompt_catalog`.
fn resolve_prompt(name: &str) -> Result<(&'static str, &'static str), McpError> {
    match name {
        "reader" => Ok((crate::prompts::READER, "Answer over the corpus")),
        "editor" => Ok((crate::prompts::EDITOR, "Build/edit the reasoning graph")),
        other => Err(McpError::invalid_params(
            format!("unknown prompt '{other}'; available: reader, editor"),
            None,
        )),
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for GlossaServer {
    // Panic barrier (R-C2): hand-written so a tool panic becomes a clean McpError instead of
    // tearing down stdio / poisoning HTTP session state. Mirrors the rmcp-macros 3.1.2 generated
    // body (ToolCallContext::new + tool_router.call) — see the compile-guard test below, which
    // fails loudly if either rmcp internal changes on a version bump.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, McpError> {
        let name = request.name.clone(); // capture BEFORE `request` moves into ToolCallContext
        let tcc = rmcp::handler::server::tool::ToolCallContext::new(self, request, context);
        let mut res = run_with_panic_barrier(&name, self.tool_router.call(tcc)).await;
        // The first-pass notice rides here, at the ONE dispatch point, rather than in each of the
        // ten read handlers: this is where the tool's NAME is known, and it is already where the
        // panic barrier puts a cross-cutting concern. Appended as its own content block so no
        // existing reply text changes — notably not the `grep`/`glob` renderings, which are
        // deliberately byte-compatible with the shell tools a person pipes `kb grep` into.
        // `CallToolResponse` is an enum, not a struct: only a COMPLETE result is an answer about the
        // corpus, so an `InputRequired` carries no notice.
        if let Ok(rmcp::model::CallToolResponse::Complete(out)) = res.as_mut() {
            let note = first_pass_notice(
                &name,
                self.index_warm.load(Ordering::Relaxed),
                self.last_pass_failure.lock().as_deref(),
            );
            if let Some(note) = note {
                out.content.push(Content::text(note));
            }
        }
        res
    }

    fn get_info(&self) -> ServerInfo {
        let mut info = ServerInfo::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_prompts()
                .build(),
        );
        info.protocol_version = ProtocolVersion::V_2025_06_18;
        info.server_info.name = "glossa".into();
        info.server_info.version = env!("CARGO_PKG_VERSION").into();
        info.instructions = Some("glossa File-First knowledge-base search. `search` takes BM25 keywords (morphology-aware), returns hits led by a copy-ready `path#n` token; `read(path#n)` opens that chunk.".into());
        info
    }

    fn list_prompts(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::service::RoleServer>,
    ) -> impl std::future::Future<Output = Result<rmcp::model::ListPromptsResult, McpError>>
           + rmcp::service::MaybeSendFuture
           + '_ {
        let r = rmcp::model::ListPromptsResult {
            prompts: prompt_catalog(),
            ..Default::default()
        };
        std::future::ready(Ok(r))
    }

    fn get_prompt(
        &self,
        request: rmcp::model::GetPromptRequestParams,
        _context: rmcp::service::RequestContext<rmcp::service::RoleServer>,
    ) -> impl std::future::Future<Output = Result<rmcp::model::GetPromptResponse, McpError>>
           + rmcp::service::MaybeSendFuture
           + '_ {
        let (text, desc) = match resolve_prompt(request.name.as_str()) {
            Ok(pair) => pair,
            Err(e) => return std::future::ready(Err(e)),
        };
        let mut r = rmcp::model::GetPromptResult::default();
        r.messages = vec![rmcp::model::PromptMessage::new_text(
            rmcp::model::Role::User,
            text,
        )];
        r.description = Some(desc.to_string());
        std::future::ready(Ok(r.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Proves parking_lot's `Mutex` does not poison when a panic unwinds while the guard is held —
    /// this is the exact semantic Task 2's panic barrier depends on (a std `Mutex` would poison here
    /// and every subsequent `.lock()` behind the barrier would panic forever).
    #[test]
    fn parking_lot_mutex_survives_a_panic_while_held() {
        let m = std::sync::Arc::new(parking_lot::Mutex::new(0u32));
        let m2 = m.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = m2.lock();
            *g += 1;
            panic!("boom while holding the guard");
        }));
        assert!(r.is_err(), "the closure must have panicked");
        // std::sync::Mutex would now be poisoned; parking_lot is not — this must not hang/panic.
        let g = m.lock();
        assert_eq!(
            *g, 1,
            "the mutation before the panic is visible and the lock is usable"
        );
    }

    /// Proves the dispatch barrier (R-C2): a panicking tool future yields `Err(McpError)` instead of
    /// unwinding, a normal future passes through untouched, and only the panic increments the counter.
    // `TOOL_PANICS` is a process-global atomic bumped by EVERY barrier panic, including the sibling
    // `panic_barrier_does_not_poison_a_parking_lot_lock`; without serializing, a concurrent sibling
    // panic lands between this test's `before` snapshot and its `before + 1` assert and flakes it.
    // The guard is held across `.await` on purpose (current-thread `#[tokio::test]`, never crosses
    // threads) so the whole delta measurement is exclusive.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn panic_barrier_converts_panic_and_counts() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = TOOL_PANICS.load(Ordering::Relaxed);
        // panicking branch
        let err = run_with_panic_barrier("boom_tool", async { panic!("kaboom") }).await;
        assert!(
            err.is_err(),
            "a panicking tool must yield Err(McpError), not unwind"
        );
        assert_eq!(TOOL_PANICS.load(Ordering::Relaxed), before + 1);
        // happy branch passes through untouched and does NOT bump the counter
        let ok = run_with_panic_barrier("ok_tool", async {
            Ok::<_, McpError>(rmcp::model::CallToolResult::success(vec![]).into())
        })
        .await;
        assert!(ok.is_ok());
        assert_eq!(TOOL_PANICS.load(Ordering::Relaxed), before + 1);
    }

    /// End-to-end no-poisoning proof: a panic mid-`parking_lot`-guard inside the barrier leaves the
    /// lock usable for the next call — the barrier + Task 1's non-poisoning locks compose safely.
    // Serialized against `panic_barrier_converts_panic_and_counts`: this test bumps the shared
    // process-global `TOOL_PANICS` atomic, so it must not run concurrently with that test's exact
    // delta measurement. Guard held across `.await` on purpose (current-thread runtime).
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn panic_barrier_does_not_poison_a_parking_lot_lock() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let m = std::sync::Arc::new(parking_lot::Mutex::new(0u32));
        let m2 = m.clone();
        let _ = run_with_panic_barrier("locker", async move {
            let mut g = m2.lock();
            *g += 1;
            panic!("panic while holding the guard");
        })
        .await;
        // If parking_lot poisoned (it does not), this would deadlock/panic. It must not.
        assert_eq!(*m.lock(), 1);
    }

    /// Compile-guard for the rmcp internals `call_tool` depends on: fails to COMPILE if
    /// `ToolCallContext::new` or `ToolRouter::call` drift on an rmcp bump. Never actually invoked —
    /// the two rmcp types can't be constructed here — it exists purely to type-check the signatures.
    #[test]
    fn rmcp_dispatch_api_is_stable_compile_guard() {
        // `unreachable!()` stand-ins are typed-only placeholders (this fn is never called, per the
        // doc comment above) so the resulting divergence and "unused" bindings are expected, not bugs.
        #[allow(
            dead_code,
            unreachable_code,
            unused_variables,
            clippy::diverging_sub_expression
        )]
        fn _ctx_new(s: &GlossaServer) {
            let _: rmcp::handler::server::tool::ToolCallContext<'_, GlossaServer> =
                rmcp::handler::server::tool::ToolCallContext::new(
                    s,
                    unreachable!() as rmcp::model::CallToolRequestParams,
                    unreachable!() as rmcp::service::RequestContext<rmcp::RoleServer>,
                );
        }
        #[allow(
            dead_code,
            unreachable_code,
            unused_variables,
            clippy::diverging_sub_expression
        )]
        fn _router_call(r: &ToolRouter<GlossaServer>) {
            let tcc: rmcp::handler::server::tool::ToolCallContext<'_, GlossaServer> =
                unreachable!();
            let _fut: std::pin::Pin<
                Box<
                    dyn std::future::Future<
                        Output = Result<rmcp::model::CallToolResponse, McpError>,
                    >,
                >,
            > = Box::pin(r.call(tcc));
        }
    }

    /// Write a `.glossa/ontology.toml` under `root` that both enables the answer-grounding gate and
    /// declares calibrated thresholds, so `GlossaServer::new` keeps the `verify` route live (no env,
    /// no process-global state — race-free across parallel tests).
    fn write_verify_enabled_ontology(root: &std::path::Path) {
        let g = root.join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("ontology.toml"),
            "[verify]\nenabled = true\n[verify.threshold]\nsingle = 0.8\nmulti = 0.9\n",
        )
        .unwrap();
    }

    /// Task 5 spec test (R-C6): `ontology()` parses `.glossa/ontology.toml` once and reuses the same
    /// `Arc` across repeat accesses while the file's mtime is unchanged, then re-parses into a fresh
    /// `Arc` reflecting new content once the mtime advances — auto-reload is preserved, but only one
    /// parse happens per mtime value.
    #[test]
    fn ontology_cache_reparses_only_on_mtime_change() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(g.join("ontology.toml"), "[verify]\nenabled = true\n").unwrap();
        // 5-arg ctor (Plan A): single empty-label root, state_base = the temp dir.
        // (Bind a PathBuf without shadowing `dir` — the TempDir guard must outlive the test.)
        let base = dir.path().to_path_buf();
        let s = GlossaServer::new(
            vec![crate::root::Root {
                label: String::new(),
                path: base.clone(),
            }],
            base.clone(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        );
        let a = s.ontology();
        let b = s.ontology();
        assert!(
            Arc::ptr_eq(&a, &b),
            "unchanged mtime → cached Arc reused (no re-parse)"
        );
        // bump mtime strictly forward (filetime, as the freshen tests do) and change content
        std::fs::write(g.join("ontology.toml"), "[verify]\nenabled = false\n").unwrap();
        let future =
            filetime::FileTime::from_unix_time(filetime::FileTime::now().unix_seconds() + 5, 0);
        filetime::set_file_mtime(g.join("ontology.toml"), future).unwrap();
        let c = s.ontology();
        assert!(
            !Arc::ptr_eq(&a, &c),
            "mtime bump → re-parsed into a fresh Arc"
        );
    }

    /// Fix-round-1 regression guard (R-C6): if the ontology file changes AFTER a parse's pre-stat but
    /// BEFORE that parse finishes, the cache must not be updated with the now-stale parse — publishing
    /// it would pair a caller-visible-later mtime with content that was already superseded when it was
    /// produced (the "last-writer-wins" bug fix-round-1 found: a slow parse of old content overwriting
    /// a fast parse of new content). Simulates the interleaving deterministically via the
    /// `ONTOLOGY_AFTER_PARSE_HOOK` seam instead of racing real threads.
    #[test]
    fn ontology_cache_does_not_publish_a_parse_the_file_outran() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        let ontology_path = g.join("ontology.toml");
        std::fs::write(&ontology_path, "[verify]\nenabled = true\n").unwrap();
        let base = dir.path().to_path_buf();
        let s = GlossaServer::new_for_test(base, Profile::Reader, false, ServerFlags::default());

        // Capture the ORIGINAL mtime (T0) up front, so it can be forced back after the race below —
        // reproducing, deterministically, what a wrongly-cached (T0, stale-content) entry would look
        // like to a LATER, unrelated caller once the OS clock's coarse granularity (or a second write
        // landing in the same tick) makes the file's real mtime coincide with T0 again despite the
        // content having moved on. A test that only checks "the very next access reparses" cannot
        // catch the bug this guards: after a naive (pre-fix) store, the next real stat reads a mtime
        // that NATURALLY differs from the wrongly-cached one and self-heals by reparsing anyway — the
        // wrongly-cached entry only bites a caller whose stat happens to land back on the same value,
        // which this test forces on purpose.
        let t0 = filetime::FileTime::from_last_modification_time(
            &std::fs::metadata(&ontology_path).unwrap(),
        );

        // Fires once, right after `ontology()` finishes parsing the ORIGINAL ("enabled = true")
        // content but before it re-stats: rewrite the file with new content and a strictly later
        // mtime, exactly as a concurrent writer would mid-parse.
        let hook_path = ontology_path.clone();
        ONTOLOGY_AFTER_PARSE_HOOK.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || {
                std::fs::write(&hook_path, "[verify]\nenabled = false\n").unwrap();
                let future = filetime::FileTime::from_unix_time(
                    filetime::FileTime::now().unix_seconds() + 5,
                    0,
                );
                filetime::set_file_mtime(&hook_path, future).unwrap();
            }));
        });
        let raced = s.ontology();
        ONTOLOGY_AFTER_PARSE_HOOK.with(|h| *h.borrow_mut() = None);
        // This caller still gets what it actually parsed (the pre-race content) …
        assert_eq!(
            raced.verify_enabled(),
            Some(true),
            "caller sees the value it parsed, race or not"
        );

        // … but the race must have left the cache UNTOUCHED (the fix's after != cur re-check refuses
        // to publish it), rather than a pre-fix build naively storing (T0, "enabled = true") under the
        // PRE-parse mtime it read before the hook ran. Force the file's real mtime back to T0 — content
        // stays "enabled = false" from the race — and confirm a fresh access reparses to the CURRENT
        // content instead of serving whatever the race might have left cached under T0.
        filetime::set_file_mtime(&ontology_path, t0).unwrap();
        let next = s.ontology();
        assert_eq!(
            next.verify_enabled(),
            Some(false),
            "cache must not serve a parse the file outran, even under a later mtime collision"
        );
    }

    /// Task 9 spec test: the three failure/hold gauges/counter render into `/metrics` under their
    /// documented names, independent of `freshen_now` (set directly on the atomics here).
    #[test]
    fn metrics_text_reports_failure_counters() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.transient_failures_last_pass.store(2, Ordering::Relaxed);
        srv.permanent_skips_total.store(5, Ordering::Relaxed);
        srv.empty_mount_holds.store(1, Ordering::Relaxed);
        let text = srv.metrics_text();
        assert!(text.contains("glossa_index_transient_failures_last_pass 2"));
        assert!(text.contains("glossa_index_permanent_skips 5"));
        assert!(text.contains("glossa_index_empty_mount_holds 1"));
    }

    /// A monitoring scrape must observe, not create. Both stores' constructors bring their storage
    /// into existence, so the obvious spelling of `metrics_text` wrote an index and a graph schema
    /// into a corpus that had never been indexed — found by review, and cheap to pin: after a
    /// scrape of an untouched directory, nothing has appeared on disk.
    #[test]
    fn a_metrics_scrape_creates_neither_index_nor_graph() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        );
        let text = srv.metrics_text();
        assert!(text.contains("glossa_index_chunks 0"), "{text}");
        assert!(text.contains("glossa_graph_nodes 0"));
        assert!(
            !dir.path().join(".glossa").join("graph.sqlite").exists(),
            "the scrape created a graph store"
        );
        assert!(
            !crate::index::store::DocIndex::exists(dir.path()),
            "the scrape created an index"
        );
        // The strongest form of the claim: the scrape left no trace at all.
        assert!(
            !dir.path().join(".glossa").exists()
                || std::fs::read_dir(dir.path().join(".glossa"))
                    .map(|mut d| d.next().is_none())
                    .unwrap_or(false),
            "the scrape wrote something under .glossa"
        );
    }

    /// Task 7 spec test: `GlossaServer` reads corpus content from `roots` but every on-disk write
    /// (index, graph store) lands under `state_base` — never under the corpus root.
    #[test]
    fn server_reads_corpus_but_writes_only_state() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "server body text").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // handle() builds under state_base only
        let _h = srv.handle().unwrap();
        // Only the real store writes `graph.sqlite`; the stub never touches disk (by design).
        #[cfg(feature = "graph")]
        assert!(state.path().join(".glossa").join("graph.sqlite").exists());
        assert!(!corpus.path().join(".glossa").exists());
        assert_eq!(srv.state_dir(), state.path());
        assert_eq!(srv.primary_root(), corpus.path());
    }

    /// Integration-level proof of the dylib-safety fix (2026-11-29): a corpus configured for
    /// `combined` mode with an in-process scorer whose `ORT_DYLIB_PATH` names a file that does not
    /// exist must not advertise `verify` — and building the server must not panic/abort, which is
    /// the whole point (touching `ort` with that path is what aborts the process). Flipping the var
    /// to unset — today's actual working configuration — must bring `verify` back, given the AC
    /// thresholds are calibrated.
    #[test]
    fn verify_withheld_when_nli_dylib_missing_and_restored_when_unset() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let glossa_dir = state.path().join(".glossa");
        std::fs::create_dir_all(&glossa_dir).unwrap();
        let model_dir = corpus.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            glossa_dir.join("ontology.toml"),
            format!(
                "[verify]\nenabled=true\nmode=\"combined\"\n\
                 [verify.threshold]\nsingle=0.8\nmulti=0.9\n\
                 [verify.nli]\nscorer=\"in_process\"\nmodel_dir=\"{}\"\n",
                model_dir.display().to_string().replace('\\', "/")
            ),
        )
        .unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let prev_dylib = std::env::var("ORT_DYLIB_PATH").ok();
        let missing = corpus.path().join("deleted-dir").join("onnxruntime.dll");
        std::env::set_var("ORT_DYLIB_PATH", missing.to_str().unwrap());
        let srv = GlossaServer::new(
            roots.clone(),
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        assert!(
            !srv.tool_specs().iter().any(|t| t.name == "verify"),
            "verify must be withheld while the configured dylib is unreachable"
        );
        std::env::remove_var("ORT_DYLIB_PATH");
        let srv2 = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        assert!(
            srv2.tool_specs().iter().any(|t| t.name == "verify"),
            "unset ORT_DYLIB_PATH is today's working configuration and must not withhold verify"
        );
        match prev_dylib {
            Some(v) => std::env::set_var("ORT_DYLIB_PATH", v),
            None => std::env::remove_var("ORT_DYLIB_PATH"),
        }
    }

    /// `mode = "ac"` needs no scorer at all, so it must keep advertising `verify` even with a
    /// hopelessly broken `ORT_DYLIB_PATH` lying around in the environment.
    #[test]
    fn verify_available_for_ac_mode_regardless_of_dylib() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let glossa_dir = state.path().join(".glossa");
        std::fs::create_dir_all(&glossa_dir).unwrap();
        std::fs::write(
            glossa_dir.join("ontology.toml"),
            "[verify]\nenabled=true\n[verify.threshold]\nsingle=0.8\nmulti=0.9\n",
        )
        .unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let prev_dylib = std::env::var("ORT_DYLIB_PATH").ok();
        let missing = corpus.path().join("deleted-dir").join("onnxruntime.dll");
        std::env::set_var("ORT_DYLIB_PATH", missing.to_str().unwrap());
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        assert!(srv.tool_specs().iter().any(|t| t.name == "verify"));
        match prev_dylib {
            Some(v) => std::env::set_var("ORT_DYLIB_PATH", v),
            None => std::env::remove_var("ORT_DYLIB_PATH"),
        }
    }

    /// Carry-forward (Task 5 left this for Task 7): a live server's `freshen_now` must drive the
    /// multi-root primitive over EVERY configured root, not just the primary — otherwise a change
    /// under a SECONDARY root is silently invisible to a running server until the next full
    /// `index(force=true)`. Two roots, write under the second one, freshen, then confirm the new
    /// file is searchable.
    // Holds `TEST_ENV_LOCK` across `.await` points on purpose: the guard must serialize this
    // test's `GLOSSA_MIN_RESCAN_MS` env mutation against sibling tests for the WHOLE body, and
    // `#[tokio::test]` runs on a current-thread runtime so the std guard never crosses threads.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn freshen_now_picks_up_a_change_under_the_secondary_root() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // This test issues two back-to-back `freshen_now` calls with no elapsed time between
        // them — disable the Task 10 (D2) min-rescan gate so the second call actually re-walks
        // rather than being skipped as "too soon since the last attempt".
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        let root_a = tempfile::tempdir().unwrap();
        let root_b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root_a.path().join("a.md"), "alpha content").unwrap();
        let roots = vec![
            Root {
                label: "a".into(),
                path: root_a.path().into(),
            },
            Root {
                label: "b".into(),
                path: root_b.path().into(),
            },
        ];
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.freshen_now().await; // establish the baseline dirsig over both (empty `b`) roots
                                 // Now write a NEW file under the SECONDARY root only.
        std::fs::write(root_b.path().join("beta.md"), "beta secondary content").unwrap();
        srv.freshen_now().await;
        let h = srv.handle().unwrap();
        let hits = h.idx().search("beta", 10).unwrap();
        assert!(
            hits.iter().any(|hit| hit.path.contains("beta.md")),
            "freshen_now must pick up a change under the secondary root, got: {hits:?}"
        );
        std::env::remove_var("GLOSSA_MIN_RESCAN_MS");
    }

    /// Regression guard for the search-reader staleness bug: a long-lived server caches ONE
    /// `GraphHandle` (built at first use) for its whole lifetime. When a corpus file lands AFTER
    /// that handle was opened, a `freshen_now` on the SAME server must make the new file visible to
    /// searches served through that SAME cached handle — not only to a freshly re-opened reader.
    /// The pre-existing `freshen_now_picks_up_a_change_under_the_secondary_root` test masks this by
    /// building the handle AFTER the write; here we open it BEFORE, exactly as a daemon does.
    // Holds `TEST_ENV_LOCK` across `.await` points on purpose: the guard must serialize this
    // test's `GLOSSA_MIN_RESCAN_MS` env mutation against sibling tests for the WHOLE body, and
    // `#[tokio::test]` runs on a current-thread runtime so the std guard never crosses threads.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn search_same_handle_sees_file_added_after_open() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Two back-to-back freshens with no elapsed time — open the min-rescan gate so the second
        // actually re-walks instead of being skipped as "too soon".
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "alpha content").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // Establish the baseline dirsig AND build+cache the long-lived handle NOW, before the change.
        srv.freshen_now().await;
        let h = srv.handle().unwrap();
        assert!(
            h.idx()
                .search("alpha", 10)
                .unwrap()
                .iter()
                .any(|hit| hit.path.contains("a.md")),
            "sanity: the pre-change file is visible through the cached handle"
        );
        // A NEW file lands AFTER the handle was opened (the daemon keeps serving from `h`).
        std::fs::write(corpus.path().join("beta.md"), "beta latecomer content").unwrap();
        srv.freshen_now().await; // freshen the SAME server → must refresh the cached handle's reader
        let hits = h.idx().search("latecomer", 10).unwrap();
        assert!(
            hits.iter().any(|hit| hit.path.contains("beta.md")),
            "a live daemon's cached search reader must see a file added after open, got: {hits:?}"
        );
        std::env::remove_var("GLOSSA_MIN_RESCAN_MS");
    }

    /// Task 10 (D2) spec test: a second `freshen_now` call within `GLOSSA_MIN_RESCAN_MS` of the
    /// first must skip the stat-walk entirely (serve the current index, no-op) — proven by
    /// the freshener's clock staying unchanged across the gated call. Once the window elapses, the
    /// gate opens again and the next call DOES update the clock.
    // Holds `TEST_ENV_LOCK` across `.await` points on purpose: the guard must serialize this
    // test's `GLOSSA_MIN_RESCAN_MS` env mutation against sibling tests for the WHOLE body, and
    // `#[tokio::test]` runs on a current-thread runtime so the std guard never crosses threads.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn freshen_min_rescan_skips_within_window() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The FIRST call does real (cold) work — open_or_create the index/graph store, walk the
        // (empty) corpus. On a loaded CI box that cold start has exceeded THREE SECONDS, which is
        // what made this test flaky twice: the window had to outlast the cold call, and a window
        // chosen by guess outlasts it until the day it does not.
        //
        // So the window is no longer waited out. Ten minutes is past any plausible cold start, and
        // the second half of the test — that the gate OPENS once the window has elapsed — is now
        // expressed by SHRINKING the window to zero rather than by sleeping until a 3 s one
        // expires. The two assertions are the same two as before ("inside ⇒ gated", "outside ⇒
        // not gated"), with the second no longer conflating "time passed" with "window elapsed",
        // and the test no longer spends 3.3 s of every CI run asleep.
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "600000");
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );

        srv.freshen_now().await;
        let after_first = srv.freshener.last_ms();
        assert_ne!(
            after_first, 0,
            "the first (ungated) call stamps the freshener clock"
        );

        srv.freshen_now().await; // immediately again — well inside the ten-minute window
        assert_eq!(
            srv.freshener.last_ms(),
            after_first,
            "a call within the min-rescan window is gated — the stat-walk clock is untouched"
        );

        // Past the window, reached by moving the window rather than the clock.
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        srv.freshen_now().await;
        assert_ne!(
            srv.freshener.last_ms(),
            after_first,
            "once the window elapses the gate opens and the next call re-walks"
        );

        std::env::remove_var("GLOSSA_MIN_RESCAN_MS");
    }

    #[test]
    fn verify_in_registry() {
        assert!(crate::tools::registry::catalog()
            .iter()
            .any(|m| m.name == "verify"));
    }

    #[test]
    fn verify_exposed_in_all_profiles_when_calibrated() {
        for p in [Profile::Reader, Profile::Editor, Profile::Full] {
            let dir = tempfile::tempdir().unwrap();
            write_verify_enabled_ontology(dir.path());
            let names = GlossaServer::new_for_test(
                dir.path().to_path_buf(),
                p,
                false,
                ServerFlags::default(),
            )
            .enabled_tools();
            assert!(
                names.contains(&"verify".to_string()),
                "verify missing in {p:?} when enabled+calibrated"
            );
        }
    }

    #[test]
    fn verify_fail_closed_when_uncalibrated() {
        // No [verify.threshold] (a bare tempdir has no ontology) ⇒ withheld from every profile.
        for p in [Profile::Reader, Profile::Editor, Profile::Full] {
            let dir = tempfile::tempdir().unwrap();
            let names = GlossaServer::new_for_test(
                dir.path().to_path_buf(),
                p,
                false,
                ServerFlags::default(),
            )
            .enabled_tools();
            assert!(
                !names.contains(&"verify".to_string()),
                "verify must be fail-closed (hidden) in {p:?} when uncalibrated"
            );
        }
    }

    /// Spec §6: the Reader projection carries a SHORT static `reason_short` (never the
    /// "ungrounded specifics: <token list>" prose from `o.reason`) plus the ungrounded tokens as a
    /// STRUCTURED field (so the agent can reground and re-verify). The Editor-only internals
    /// (threshold/bucket/rare_total/rare_ungrounded) must stay out of the Reader arm.
    #[test]
    fn reader_projection_short_reason_keeps_structured_tokens() {
        use crate::gate::{Bucket, Decision, GateOutcome, GateScore};
        let o = GateOutcome {
            decision: Decision::Abstain,
            score: GateScore {
                grounding: 0.4,
                rare_total: 2,
                rare_ungrounded: 1,
                ungrounded_tokens: vec!["gsd-driver".into(), "step7".into()],
                bucket: Bucket::Single,
            },
            threshold: Some(0.8),
            reason: "ungrounded specifics: gsd-driver, step7".into(),
            nli: None,
        };
        let reader = project_verify(Profile::Reader, &o, 1);
        // tokens travel as their own structured field
        let toks = reader["ungrounded_tokens"].as_array().expect("token field");
        assert_eq!(
            toks.len(),
            2,
            "reader must keep structured tokens: {reader}"
        );
        // reason_short is a short static label, NOT the comma-joined token prose
        let rs = reader["reason_short"].as_str().unwrap();
        assert_eq!(rs, "ungrounded");
        assert!(
            !rs.contains(',') && !rs.contains("specifics") && !rs.contains("step7"),
            "reason_short leaked the token prose: {rs}"
        );
        // Editor-only internals must NOT appear in the Reader arm
        for k in ["threshold", "bucket", "rare_total", "rare_ungrounded"] {
            assert!(
                reader.get(k).is_none(),
                "reader must not carry Editor-only field '{k}': {reader}"
            );
        }
        // Editor keeps the full diagnostic incl. the token list + internals.
        let editor = project_verify(Profile::Editor, &o, 1);
        assert!(editor["ungrounded_tokens"].as_array().is_some());
        assert!(editor.get("threshold").is_some());
    }

    #[test]
    // `sql` is a `Gate::Graph` tool: a graph-less build correctly never advertises it, so there is
    // no live description to compare against. The drift this guards is a source-literal drift that
    // the default build (and CI's default row) catches.
    #[cfg(feature = "graph")]
    fn sql_tool_description_matches_registry_desc_sql() {
        // The rmcp #[tool(description = "…")] attribute requires a literal, so the `sql` tool's
        // description is duplicated by hand between here and registry::DESC_SQL — this test is
        // the guard that keeps the two copies from silently drifting apart.
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Full,
            false,
            ServerFlags::default(),
        );
        let specs = srv.tool_specs();
        let sql_tool = specs
            .iter()
            .find(|t| t.name.as_ref() == "sql")
            .expect("sql tool registered");
        assert_eq!(
            sql_tool.description.as_deref(),
            Some(crate::tools::registry::DESC_SQL),
            "mcp.rs's #[tool(description=…)] literal for `sql` has drifted from registry::DESC_SQL"
        );
    }

    #[test]
    fn arg_structs_accept_stringified_primitives() {
        // LLM/MCP clients sometimes JSON-encode primitives as strings; every arg field must coerce.
        let r: ReadArgs =
            serde_json::from_str(r#"{"path":"a.pdf","n":"8","page_image":"true"}"#).unwrap();
        assert_eq!(r.n, 8);
        assert_eq!(r.page_image, Some(true));

        let s: SourceFileArgs =
            serde_json::from_str(r#"{"path":"a.pdf","n":"3","max_bytes":"1024","raw":"true"}"#)
                .unwrap();
        assert_eq!(s.n, Some(3));
        assert_eq!(s.max_bytes, Some(1024));
        assert_eq!(s.raw, Some(true));

        let se: SearchArgs =
            serde_json::from_str(r#"{"query":"x","limit":"5","scope":"docA.md"}"#).unwrap();
        assert_eq!(se.limit, Some(5));
        assert_eq!(se.scope, Some("docA.md".to_string()));

        let ix: IndexArgs = serde_json::from_str(r#"{"force":"true","path":"a.md"}"#).unwrap();
        assert_eq!(ix.force, Some(true));
        assert_eq!(ix.path, Some("a.md".to_string()));

        let da: DoctorArgs = serde_json::from_str(
            r#"{"prune_incomplete":"true","prune_ungrounded":"false","prune_dangling":"true","prune_stale":"true"}"#,
        )
        .unwrap();
        assert_eq!(da.prune_incomplete, Some(true));
        assert_eq!(da.prune_ungrounded, Some(false));
        assert_eq!(da.prune_dangling, Some(true));
        assert_eq!(da.prune_stale, Some(true));

        // Absent optionals stay None (report-only default).
        let da2: DoctorArgs = serde_json::from_str(r#"{}"#).unwrap();
        assert_eq!(
            (
                da2.prune_incomplete,
                da2.prune_ungrounded,
                da2.prune_dangling,
                da2.prune_stale
            ),
            (None, None, None, None)
        );

        let g: GrepArgs = serde_json::from_str(
            r#"{"pattern":"x","ignore_case":"true","context":"20","multiline":"1","scope":"docA.md"}"#,
        )
        .unwrap();
        assert_eq!(g.ignore_case, Some(true));
        assert_eq!(g.context, Some(20));
        assert_eq!(g.multiline, Some(true));
        assert_eq!(g.scope, Some("docA.md".to_string()));

        let ne: NeighborsArgs = serde_json::from_str(
            r#"{"node":"sym:x","n":"3","edge_types":"REFERENCES","direction":"out","as_of":"2022","scope":"somedoc.pdf"}"#,
        )
        .unwrap();
        assert_eq!(ne.n, Some(3));
        assert_eq!(ne.edge_types, Some(vec!["REFERENCES".to_string()]));
        assert_eq!(ne.direction, Some("out".to_string()));
        assert_eq!(ne.as_of, Some("2022".to_string()));
        assert_eq!(ne.scope, Some("somedoc.pdf".to_string()));

        // as_of also accepts a bare JSON number (a model writing a year unquoted).
        let ne2: NeighborsArgs = serde_json::from_str(r#"{"node":"sym:x","as_of":2022}"#).unwrap();
        assert_eq!(ne2.as_of, Some("2022".to_string()));

        let gl: GlossaryArgs =
            serde_json::from_str(r#"{"name":"loss","query":"why is the connection lost","as_of":"2022-06-01","scope":"somedoc.pdf"}"#).unwrap();
        assert_eq!(gl.as_of, Some("2022-06-01".to_string()));
        assert_eq!(gl.query, "why is the connection lost");
        assert_eq!(gl.scope, Some("somedoc.pdf".to_string()));

        let re: RelatedArgs =
            serde_json::from_str(r#"{"node":"sym:x","as_of":2022,"scope":"somedoc.pdf"}"#).unwrap();
        assert_eq!(re.as_of, Some("2022".to_string()));
        assert_eq!(re.scope, Some("somedoc.pdf".to_string()));

        let ra: ReachArgs = serde_json::from_str(
            r#"{"from":"sym:a","to":"sym:b","from_n":"1","to_n":"2","max_depth":"9","relation":"located","bridge":"false","scope":"somedoc.pdf"}"#,
        )
        .unwrap();
        assert_eq!(ra.from_n, Some(1));
        assert_eq!(ra.to_n, Some(2));
        assert_eq!(ra.max_depth, Some(9));
        assert_eq!(ra.relation, Some("located".to_string()));
        assert_eq!(ra.bridge, Some(false));
        assert_eq!(ra.scope, Some("somedoc.pdf".to_string()));

        // relation also accepts a bare JSON number (mirrors as_of above); bridge accepts a bare bool.
        let ra2: ReachArgs =
            serde_json::from_str(r#"{"from":"sym:a","relation":2022,"bridge":true}"#).unwrap();
        assert_eq!(ra2.relation, Some("2022".to_string()));
        assert_eq!(ra2.bridge, Some(true));

        // Native JSON types still deserialize; absent optionals stay None.
        let r2: ReadArgs = serde_json::from_str(r#"{"path":"a.pdf","n":2}"#).unwrap();
        assert_eq!((r2.n, r2.page_image), (2, None));

        // `sql` is a plain required-with-default string: missing -> "", present -> the value.
        let gq: GraphQueryArgs = serde_json::from_str(r#"{}"#).unwrap();
        assert_eq!(gq.sql, "");
        let gq2: GraphQueryArgs =
            serde_json::from_str(r#"{"sql":"select count(*) from nodes"}"#).unwrap();
        assert_eq!(gq2.sql, "select count(*) from nodes");
    }

    #[test]
    fn empty_param_schema_has_properties() {
        // no-arg tools (graph_generalize/purge) must expose an explicit
        // `properties: {}` — LM Studio's tools validator 400s when it is absent.
        let v = serde_json::to_value(schemars::schema_for!(Empty)).unwrap();
        assert!(
            v.get("properties").map(|p| p.is_object()).unwrap_or(false),
            "Empty schema must carry an object `properties`: {v}"
        );
    }

    #[test]
    fn graph_upsert_args_deserialize_from_json() {
        let json =
            r#"{"nodes":[{"node_type":"Document","label":"a","source_path":"a.md"}],"edges":[]}"#;
        let a: GraphUpsertArgs = serde_json::from_str(json).unwrap();
        assert_eq!(a.nodes.len(), 1);
        assert_eq!(a.nodes[0].label, "a");
        assert!(a.nodes[0].id.is_none(), "no id handle given → None");
        assert!(a.edges.is_empty());
    }

    #[test]
    fn graph_upsert_args_parse_node_id_handle() {
        // A node may carry a call-scoped `id` handle; an edge references it by that handle.
        // The loose deserializer also accepts a non-string primitive coerced to a string.
        let json = r#"{
            "nodes":[
                {"id":"n1","node_type":"Symptom","label":"A","source_path":"a.md"},
                {"id":2,"node_type":"Resolution","label":"B","source_path":"a.md"}
            ],
            "edges":[{"from":"n1","edge_type":"RESOLVED_BY","to":"n2","source_path":"a.md"}]
        }"#;
        let a: GraphUpsertArgs = serde_json::from_str(json).unwrap();
        assert_eq!(a.nodes.len(), 2);
        assert_eq!(a.nodes[0].id.as_deref(), Some("n1"));
        assert_eq!(
            a.nodes[1].id.as_deref(),
            Some("2"),
            "loose deser coerces a numeric handle to a string"
        );
        assert_eq!(a.edges.len(), 1);
        assert_eq!(a.edges[0].from, "n1");
    }

    #[test]
    fn baseline_sig_caches_until_manifest_mtime_moves() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let s1 = srv.baseline_sig("a.md");
        assert!(s1.is_some(), "known file has a baseline sig");
        assert_eq!(srv.baseline_sig("a.md"), s1, "repeat lookup is stable");
        assert_eq!(srv.baseline_sig("missing.md"), None, "unknown file -> None");
        // After a real reindex the manifest mtime advances → cache picks up the new sig.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("a.md"), b"# A\nx changed bigger\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        assert_eq!(
            srv.baseline_sig("a.md"),
            Some(crate::index::store::file_sig(&dir.path().join("a.md")).unwrap()),
            "cache reloaded after mtime bump"
        );
    }

    #[tokio::test]
    async fn graph_upsert_reports_busy_when_graph_lock_held() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // Another process holds the agent-graph write lock.
        std::fs::create_dir_all(dir.path().join(".glossa")).unwrap();
        let held = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.path().join(".glossa").join("graph.lock"))
            .unwrap();
        held.try_lock().unwrap();
        let out = srv
            .graph_upsert(Parameters(GraphUpsertArgs {
                nodes: vec![],
                edges: vec![],
                parse_notes: vec![],
            }))
            .await
            .unwrap();
        assert!(
            format!("{out:?}").contains("retry"),
            "graph_upsert must surface the busy message, not run under contention: {out:?}"
        );
        fs4::FileExt::unlock(&held).unwrap();
    }

    /// The contract the ledger's finding is about: a file-backed failure reaches the agent as
    /// `isError`, not as a content string it cannot tell apart from an answer.
    #[test]
    fn read_page_image_failure_answers_with_is_error_and_the_chunk_text() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("sample.pdf"),
            include_bytes!("../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        // Indexed, then gone from disk: the chunk text survives, the render cannot.
        std::fs::remove_file(dir.path().join("sample.pdf")).unwrap();

        let out = read_common(
            dir.path(),
            &idx,
            None,
            "sample.pdf",
            1,
            true,
            false,
            &crate::trace::TraceLog::disabled(),
            |t| t,
        );

        assert_eq!(out.is_error, Some(true), "{out:?}");
        let rendered = format!("{:?}", out.content);
        assert!(rendered.contains("failed to render"), "{rendered}");
        assert!(rendered.contains("glossa sample"), "{rendered}");
    }

    /// `search`, `grep` and `glob` all hand their result back through `text_result`, so this is
    /// the whole mapping from `ToolOut.error` to `isError` for the three of them: a store that
    /// failed goes back as a tool error, and an empty result or a rejected pattern as plain
    /// content. Which arms set the flag is pinned next to those arms, in
    /// `tools::tests::a_failed_search_grep_or_glob_is_a_tool_error_not_an_answer` and its two
    /// content-side companions.
    #[test]
    fn a_failed_text_tool_maps_to_is_error() {
        let failed = text_result(crate::tools::ToolOut {
            text: "search error: index closed".into(),
            images: Vec::new(),
            error: true,
        });
        assert_eq!(failed.is_error, Some(true), "{failed:?}");
        assert_eq!(failed.content.len(), 1);

        for text in ["(no results)", "(no documents match — …)", "grep error: …"] {
            let answered = text_result(crate::tools::ToolOut {
                text: text.into(),
                images: Vec::new(),
                error: false,
            });
            assert_eq!(answered.is_error, Some(false), "{answered:?}");
        }
    }

    /// The same contract on the other half of `get_source_file`: the reply the tool handler hands
    /// back carries `isError` for an unreachable file, and stays successful when a file was
    /// delivered. This drives the handler's whole body bar its arg plumbing.
    #[test]
    fn unreachable_source_file_answers_with_is_error_not_content() {
        let failed = source_file_result(crate::tools::SourceFileOut {
            text: "source file for a.pdf is not readable on disk (…)".into(),
            file: None,
            error: true,
        });
        assert_eq!(failed.is_error, Some(true), "{failed:?}");
        assert_eq!(failed.content.len(), 1, "no file rides out on a failure");

        let delivered = source_file_result(crate::tools::SourceFileOut {
            text: "delivered whole file: a.pdf".into(),
            file: Some(crate::tools::SourceBlob {
                filename: "a.pdf".into(),
                mime: "application/pdf".into(),
                bytes: b"%PDF-1.4".to_vec(),
            }),
            error: false,
        });
        assert_eq!(delivered.is_error, Some(false), "{delivered:?}");
        assert_eq!(
            delivered.content.len(),
            2,
            "note plus the embedded resource"
        );
    }

    #[tokio::test]
    async fn read_picks_up_an_in_place_edit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\noldbody\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // In-place edit (no dir-mtime change → B1 freshen alone would miss it).
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("a.md"), b"# A\nnewbody freshtoken\n").unwrap();
        // A read of the edited doc triggers the lazy per-file reindex.
        let _ = srv
            .read(Parameters(ReadArgs {
                path: "a.md".into(),
                n: 1,
                page_image: None,
                include_images: None,
                raw: None,
            }))
            .await;
        // Now it is searchable.
        let out = srv
            .search(Parameters(SearchArgs {
                query: "freshtoken".into(),
                limit: None,
                glob: None,
                file_type: None,
                scope: None,
                raw: None,
            }))
            .await
            .unwrap();
        assert!(
            format!("{out:?}").contains("a.md"),
            "in-place edit picked up after reading the file"
        );
    }

    #[tokio::test]
    async fn read_picks_up_an_in_place_edit_under_secondary_root() {
        // Task 9 carry-forward (c): the `read` tool's lazy single-file reindex
        // (`index_one_file_locked_at`) must resolve a SECONDARY labeled root's doc via its
        // `<label>/<relpath>` key (`doc_file`), not join the edit onto `roots[0]`.
        let root_a = tempfile::tempdir().unwrap();
        let root_b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root_a.path().join("a.md"), b"# A\nalpha\n").unwrap();
        std::fs::write(root_b.path().join("b.md"), b"# B\noldbody\n").unwrap();
        let roots = vec![
            Root {
                label: "a".into(),
                path: root_a.path().into(),
            },
            Root {
                label: "b".into(),
                path: root_b.path().into(),
            },
        ];
        crate::index::store::index_dir_at(&roots, state.path(), true).unwrap();
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // In-place edit of the SECONDARY root's file (no dir-mtime change — a plain freshen alone
        // would miss it; only the per-file lazy reindex catches this).
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(root_b.path().join("b.md"), b"# B\nnewbody freshtoken\n").unwrap();
        // Read it by its stored (labeled) key — triggers the lazy per-file reindex.
        let _ = srv
            .read(Parameters(ReadArgs {
                path: "b/b.md".into(),
                n: 1,
                page_image: None,
                include_images: None,
                raw: None,
            }))
            .await;
        let out = srv
            .search(Parameters(SearchArgs {
                query: "freshtoken".into(),
                limit: None,
                glob: None,
                file_type: None,
                scope: None,
                raw: None,
            }))
            .await
            .unwrap();
        assert!(
            format!("{out:?}").contains("b.md"),
            "in-place edit under a SECONDARY root must be picked up after reading the file: {out:?}"
        );
    }

    #[cfg(feature = "notebook")]
    #[tokio::test]
    async fn read_picks_up_an_external_note_edit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // Create the note via the tool (write-through indexes it).
        srv.note(Parameters(NoteArgs {
            doc: "doc.md".into(),
            file: "n.csp".into(),
            content: "oldtoken\n".into(),
            append: None,
        }))
        .await
        .unwrap();
        // Edit the note file EXTERNALLY (bypassing the tool) — dir mtime of notes/doc.md changes only on
        // add/remove, not on a content edit, so freshen alone would miss it.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(
            dir.path()
                .join(".glossa")
                .join("notes")
                .join("doc.md")
                .join("n.csp"),
            b"newtoken freshnote",
        )
        .unwrap();
        // A read of the note triggers the lazy note reindex.
        let _ = srv
            .read(Parameters(ReadArgs {
                path: "doc.md/n.csp".into(),
                n: 1,
                page_image: None,
                include_images: None,
                raw: None,
            }))
            .await;
        let out = srv
            .search(Parameters(SearchArgs {
                query: "freshnote".into(),
                limit: None,
                glob: None,
                file_type: None,
                scope: None,
                raw: None,
            }))
            .await
            .unwrap();
        assert!(
            format!("{out:?}").contains("doc.md/n.csp"),
            "external note edit picked up after reading the note"
        );
    }

    // ---- per-session retrieval signals (repeat/streak/plateau) --------------------------------

    #[tokio::test]
    async fn search_exact_repeat_returns_replace_with_marker() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha content here\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags {
                dedup: true,
                ..Default::default()
            },
        );
        let mk = || SearchArgs {
            query: "alpha".into(),
            limit: None,
            glob: None,
            file_type: None,
            scope: None,
            raw: None,
        };
        let out1 = srv.search(Parameters(mk())).await.unwrap();
        let text1 = format!("{out1:?}");
        assert!(
            text1.contains("a.md"),
            "first call should surface the real hit, not a marker: {text1}"
        );

        // A governed exact-repeat gets the shared recovery response (same as the eval loop): a
        // next-best-action fan-out across the complementary tools, or — when nothing complementary
        // comes back on this tiny corpus — the neutral repeat nudge. Either way the redundant body
        // is dropped and the reader is pushed off the dead query.
        //
        // Keeping the body (steer first, results after) was tried and REJECTED by the owner: the
        // context saved on a weak model is the point of this path. The consequence is real and
        // belongs upstream, not here — two subagents sampling one task share a pooled connection
        // and therefore this tracker, so sampling must use distinct agent aliases, `raw`, or
        // `--dedup` off. See `apply_signals`.
        let out2 = srv.search(Parameters(mk())).await.unwrap();
        let text2 = format!("{out2:?}");
        assert!(
            text2.contains("already called") && !text2.contains("alpha content here"),
            "an exact-repeat search must return the recovery response, not the re-dumped body: {text2}"
        );
    }

    #[tokio::test]
    async fn search_streak_of_zero_new_varied_calls_emits_marker() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha content here\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags {
                dedup: true,
                ..Default::default()
            },
        );
        let mk = |q: &str| SearchArgs {
            query: q.to_string(),
            limit: None,
            glob: None,
            file_type: None,
            scope: None,
            raw: None,
        };
        // Three DISTINCT queries, each surfacing zero hits (zero ids): `ReaderSignals::STREAK_K`
        // (3) consecutive varied zero-new calls must fire the streak signal on the third.
        let _ = srv.search(Parameters(mk("nomatch-one"))).await.unwrap();
        let _ = srv.search(Parameters(mk("nomatch-two"))).await.unwrap();
        let out3 = srv.search(Parameters(mk("nomatch-three"))).await.unwrap();
        let text3 = format!("{out3:?}");
        assert!(
            text3.contains("no new information"),
            "the third consecutive zero-new varied search must carry the shared streak steer: {text3}"
        );
    }

    #[tokio::test]
    async fn http_factory_style_session_reset_does_not_leak_signals() {
        // Mirrors the streamable-http factory closure in `main.rs::serve_streamable_http`: a NEW
        // session clones the server (sharing index caches etc.) but must get its OWN fresh
        // `signals` tracker — never the same `Arc` as another session.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha content here\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let base = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags {
                dedup: true,
                ..Default::default()
            },
        );
        let mk = || SearchArgs {
            query: "alpha".into(),
            limit: None,
            glob: None,
            file_type: None,
            scope: None,
            raw: None,
        };

        // Put `base`'s tracker into a "just saw this exact call" state.
        let _ = base.search(Parameters(mk())).await.unwrap();

        // A second "session" built the way the http factory builds one: clone, then swap in a
        // brand-new tracker (NOT `base.signals.clone()`, which would share the Arc).
        let mut session2 = base.clone();
        session2.signals = std::sync::Arc::new(parking_lot::Mutex::new(
            crate::tools::retrieval_progress::ReaderSignals::new(),
        ));

        // The identical call on the FRESH session must be a first-ever call (Full render, real
        // hits) — NOT flagged Repeat, which is what would happen if `signals` were still shared
        // between the two sessions.
        let out = session2.search(Parameters(mk())).await.unwrap();
        let text = format!("{out:?}");
        assert!(
            text.contains("a.md") && !text.contains("identical query already run this session"),
            "a fresh session's tracker must not see the base session's prior call: {text}"
        );

        // Meanwhile the ORIGINAL session's own repeat detection is untouched by session2's call.
        let out_base_repeat = base.search(Parameters(mk())).await.unwrap();
        assert!(
            format!("{out_base_repeat:?}").contains("already called"),
            "the original session's own repeat detection must still work: {out_base_repeat:?}"
        );
    }

    #[tokio::test]
    async fn dedup_off_by_default_no_marker_on_repeat() {
        // ServerFlags::default() has dedup=false, so even an exact repeat renders Full.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha content here\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let mk = || SearchArgs {
            query: "alpha".into(),
            limit: None,
            glob: None,
            file_type: None,
            scope: None,
            raw: None,
        };
        let _ = srv.search(Parameters(mk())).await.unwrap();
        let out2 = srv.search(Parameters(mk())).await.unwrap();
        let t = format!("{out2:?}");
        assert!(
            t.contains("a.md") && !t.contains("already called"),
            "dedup off by default: an exact repeat must render Full (no recovery response): {t}"
        );
    }

    #[tokio::test]
    async fn raw_true_bypasses_dedup_even_when_enabled() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha content here\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags {
                dedup: true,
                ..Default::default()
            },
        );
        let mk = || SearchArgs {
            query: "alpha".into(),
            limit: None,
            glob: None,
            file_type: None,
            scope: None,
            raw: Some(true),
        };
        let _ = srv.search(Parameters(mk())).await.unwrap();
        let out2 = srv.search(Parameters(mk())).await.unwrap();
        let t = format!("{out2:?}");
        assert!(
            t.contains("a.md") && !t.contains("already called"),
            "raw:true must never trigger the anti-loop, even under dedup=true: {t}"
        );
    }

    #[tokio::test]
    async fn read_governed_repeat_and_raw_bypass_and_distinct_chunk_id() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("d.md"),
            b"# H1\nfirst chunk body\n\n# H2\nsecond chunk body\n",
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags {
                dedup: true,
                ..Default::default()
            },
        );
        let rd = |n: u32, raw: Option<bool>| ReadArgs {
            path: "d.md".into(),
            n,
            include_images: None,
            page_image: None,
            raw,
        };
        // First read of #1: Full body.
        let _ = srv.read(Parameters(rd(1, None))).await.unwrap();
        // Adjacent identical read of #1 under dedup: governed → recovery response (body dropped).
        // `read` has no fan-out term, so this is the neutral repeat nudge ("already called").
        let out2 = srv.read(Parameters(rd(1, None))).await.unwrap();
        assert!(
            format!("{out2:?}").contains("already called"),
            "a governed exact-repeat read must return the recovery response: {out2:?}"
        );
        // Reading #2 (a DIFFERENT chunk id `d.md#2`) is not the same key → not a repeat, returns body.
        let out3 = srv.read(Parameters(rd(2, None))).await.unwrap();
        assert!(
            !format!("{out3:?}").contains("already called"),
            "a distinct chunk id must NOT be treated as a repeat (path#n id fix): {out3:?}"
        );
        // A raw read never triggers the anti-loop, even under dedup, and never touches tracker state.
        let out_raw = srv.read(Parameters(rd(1, Some(true)))).await.unwrap();
        let tr = format!("{out_raw:?}");
        assert!(
            tr.contains("first chunk body") && !tr.contains("already called"),
            "raw read returns content with no recovery response: {tr}"
        );
    }

    #[test]
    fn search_args_raw_loose_deser() {
        // `raw` is accepted (loose-deser, string "true" too) even though it is not advertised.
        let a: SearchArgs = serde_json::from_str(r#"{"query":"q","raw":"true"}"#).unwrap();
        assert_eq!(a.raw, Some(true));
        let b: SearchArgs = serde_json::from_str(r#"{"query":"q"}"#).unwrap();
        assert_eq!(b.raw, None);
    }

    #[test]
    fn raw_field_is_not_advertised_on_retrieval_tools() {
        // The per-call anti-loop carve-out `raw` must never surface in tools/list — else a governed
        // reader could set it and escape the anti-loop. (`get_source_file` has its OWN, intentional,
        // advertised `raw` for original-file delivery, so scope this to the retrieval tools.)
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Full,
            false,
            ServerFlags::default(),
        );
        let retrieval = [
            "search",
            "read",
            "glossary",
            "related",
            "neighbors",
            "reach",
            "sql",
        ];
        for t in srv.tool_specs() {
            if !retrieval.contains(&t.name.as_ref()) {
                continue;
            }
            let schema = serde_json::to_string(&t.input_schema).unwrap();
            assert!(
                !schema.contains("\"raw\""),
                "retrieval tool {} must not advertise `raw`: {schema}",
                t.name
            );
        }
    }

    #[test]
    fn graph_upsert_args_move_edge_from_nodes() {
        let json = r#"{"nodes":[{"node_type":"Enum","label":"T","source_path":"a.md","aliases":["1"]},{"from":"fld:t","edge_type":"CONSTRAINED_BY","to":"T","source_path":"a.md"}],"edges":[]}"#;
        let a: GraphUpsertArgs = serde_json::from_str(json).unwrap();
        assert_eq!(a.nodes.len(), 1);
        assert_eq!(a.edges.len(), 1);
        assert_eq!(a.edges[0].edge_type, "CONSTRAINED_BY");
        assert!(!a.parse_notes.is_empty());
    }

    #[test]
    fn graph_update_args_accept_nested_and_flat() {
        // canonical nested shape
        let nested: GraphUpdateArgs = serde_json::from_str(
            r#"{"nodes":[{"label":"old","new_label":"new","new_type":"Resolution"}]}"#,
        )
        .unwrap();
        let u = nested.into_updates();
        assert_eq!(u.len(), 1);
        assert_eq!(u[0].label, "old");
        assert_eq!(u[0].new_label.as_deref(), Some("new"));
        assert!(u[0].add_aliases.is_empty(), "no add_aliases given → empty");

        // FLAT shape the model commonly sends — must be accepted, not silently dropped
        let flat: GraphUpdateArgs =
            serde_json::from_str(r#"{"label":"old","new_label":"new","new_type":"Resolution"}"#)
                .unwrap();
        let u = flat.into_updates();
        assert_eq!(u.len(), 1, "a flat single update must yield one NodeUpdate");
        assert_eq!(u[0].label, "old");
        assert_eq!(u[0].new_type.as_deref(), Some("Resolution"));

        // add_aliases threads through BOTH shapes; the loose deser also accepts a single
        // comma-joined string (client sends primitives loosely).
        let nested_al: GraphUpdateArgs =
            serde_json::from_str(r#"{"nodes":[{"label":"old","add_aliases":["a","b"]}]}"#).unwrap();
        assert_eq!(
            nested_al.into_updates()[0].add_aliases,
            vec!["a".to_string(), "b".to_string()]
        );
        let flat_al: GraphUpdateArgs =
            serde_json::from_str(r#"{"label":"old","add_aliases":"a, b"}"#).unwrap();
        assert_eq!(
            flat_al.into_updates()[0].add_aliases,
            vec!["a".to_string(), "b".to_string()],
            "a single comma-joined string must split into aliases"
        );

        // genuinely empty → no updates (ops layer reports the clear message)
        let empty: GraphUpdateArgs = serde_json::from_str(r#"{}"#).unwrap();
        assert!(empty.into_updates().is_empty());
    }

    #[tokio::test]
    async fn read_by_number_returns_body_and_footer() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("d.md"), b"# A\nalpha\n# B\nbravo\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let path = "d.md".to_string(); // canonical key: corpus-root-relative

        let out = srv
            .read(Parameters(ReadArgs {
                path,
                n: 1,
                include_images: Some(false),
                page_image: None,
                raw: None,
            }))
            .await
            .unwrap();
        let text = format!("{:?}", out);
        assert!(text.contains("alpha"), "body present: {text}");
        assert!(
            text.contains("#2") || text.contains("next"),
            "footer offers next: {text}"
        );
    }

    #[tokio::test]
    async fn grep_tool_finds_literal_across_chunks() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("d.md"), b"# A\nmaxTsdr 3000\n# B\nother\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let out = srv
            .grep(Parameters(GrepArgs {
                pattern: "maxTsdr".into(),
                path: None,
                ignore_case: None,
                fixed: None,
                word: None,
                glob: None,
                file_type: None,
                scope: None,
                context: None,
                before: None,
                after: None,
                only_matching: None,
                line_number: None,
                count: None,
                max_count: None,
                multiline: None,
            }))
            .await
            .unwrap();
        assert!(format!("{:?}", out).contains("maxTsdr"));
        assert!(format!("{:?}", out).contains("d.md#")); // carries the copy-ready path#n read key
    }

    #[tokio::test]
    async fn glob_tool_lists_documents() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("MODULE.md"),
            "# A\none\n# B\ntwo\n".as_bytes(),
        )
        .unwrap();
        std::fs::write(dir.path().join("Other.md"), "# A\none\n".as_bytes()).unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let out = format!(
            "{:?}",
            srv.glob(Parameters(GlobArgs {
                pattern: "*MODULE*".into()
            }))
            .await
            .unwrap()
        );
        assert!(out.contains("MODULE"), "lists the matching doc: {out}");
        assert!(!out.contains("Other"), "excludes non-matching: {out}");
    }

    #[tokio::test]
    async fn glob_tool_recursive_lists_nested_docs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("top.md"), "# A\none\n".as_bytes()).unwrap();
        std::fs::write(
            dir.path().join("sub").join("nested.md"),
            "# A\ntwo\n".as_bytes(),
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let out = format!(
            "{:?}",
            srv.glob(Parameters(GlobArgs {
                pattern: "**/*".into()
            }))
            .await
            .unwrap()
        );
        assert!(out.contains("top.md"), "lists top-level: {out}");
        assert!(out.contains("nested"), "lists nested: {out}");
    }

    #[test]
    fn maintenance_due_only_when_dirty_and_quiet() {
        // never when clean
        assert!(!GlossaServer::maintenance_due(false, 0, 10_000, 5_000));
        // dirty but changes still arriving (within the debounce window) → wait
        assert!(!GlossaServer::maintenance_due(true, 8_000, 10_000, 5_000));
        // dirty and quiet for >= the debounce window → run
        assert!(GlossaServer::maintenance_due(true, 2_000, 10_000, 5_000));
    }

    #[tokio::test]
    async fn maintenance_loop_stops_on_cancel() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let cancel = tokio_util::sync::CancellationToken::new();
        cancel.cancel(); // pre-cancelled → the loop must return promptly, not hang
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            srv.maintenance_loop(cancel),
        )
        .await
        .expect("maintenance_loop honored cancel");
    }

    #[test]
    #[cfg(feature = "graph")]
    fn run_generalize_populates_node_meta() {
        use crate::graph::store::{Node, Provenance};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nintro\n## B\nbody b\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        // generalize scopes community/centrality to the REASONING subgraph (structural Document/
        // Section nodes are excluded), so seed a reasoning node for the pass to annotate.
        {
            let g = GraphStore::open(dir.path()).unwrap();
            g.put_node(&Node {
                id: "sym:x".into(),
                node_type: "Symptom".into(),
                label: "link loss".into(),
                aliases: vec![],
                prov: Provenance {
                    source_path: "a.md".into(),
                    range: None,
                    file_sig: None,
                    origin: "agent".into(),
                    confidence: 0.8,
                    created_at: 1,
                },
            })
            .unwrap();
        }
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.run_generalize();
        let g = GraphStore::open(dir.path()).unwrap();
        assert!(
            g.node_meta("sym:x").unwrap().is_some(),
            "generalize pass populated node_meta (community/centrality) for the reasoning node"
        );
    }

    #[test]
    fn readiness_true_and_metrics_render() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nhello world\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        assert!(srv.readiness(), "index + graph open → ready");
        let m = srv.metrics_text();
        assert!(m.contains("glossa_up 1"), "metrics: {m}");
        assert!(m.contains("glossa_index_chunks"), "metrics: {m}");
        assert!(m.contains("glossa_graph_nodes"), "metrics: {m}");
        assert!(m.contains("glossa_graph_dirty"), "metrics: {m}");
    }

    /// The notice fires for every index-backed READ tool while no pass has completed, and for
    /// nothing else. `glob` and `fd` are the ones worth pinning: they read the index, so their
    /// "(no documents match)" is the same inverted answer as an empty `search`, which is easy to
    /// forget because their names suggest a filesystem walk.
    #[test]
    fn every_read_tool_says_the_index_is_still_building() {
        for tool in FIRST_PASS_GATED_TOOLS {
            let n = first_pass_notice(tool, false, None)
                .unwrap_or_else(|| panic!("{tool} must carry the notice while un-warm"));
            assert!(n.contains("still being built"), "{tool}: {n}");
        }
    }

    /// A write tool resolving nothing says that about its own target, not about the corpus, so it
    /// must not carry a corpus-wide caveat. Nor must anything else outside the ten.
    #[test]
    fn write_and_unlisted_tools_carry_no_notice() {
        for tool in [
            "graph_upsert",
            "graph_delete",
            "note",
            "del",
            "index",
            "verify",
        ] {
            assert_eq!(
                first_pass_notice(tool, false, None),
                None,
                "{tool} is not a read tool whose emptiness is a claim about the corpus"
            );
        }
    }

    /// Once a pass has completed the notice stops, for every tool — otherwise the gate would be a
    /// permanent hedge rather than a statement about a known state.
    #[test]
    fn a_warm_index_carries_no_notice() {
        for tool in FIRST_PASS_GATED_TOOLS {
            assert_eq!(first_pass_notice(tool, true, None), None, "{tool}");
            assert_eq!(
                first_pass_notice(tool, true, Some("stale reason")),
                None,
                "{tool}: a completed pass clears the reason too"
            );
        }
    }

    /// Passes that keep FAILING must not be reported as patience. "Still being built" clears itself;
    /// a broken mount or a peer holding the lock does not, and telling a caller to wait for it is
    /// the same inverted answer in a new costume.
    #[test]
    fn failing_passes_are_reported_as_failing_not_as_building() {
        let n = first_pass_notice(
            "search",
            false,
            Some("another process holds the index lock"),
        )
        .expect("un-warm with a failure still notices");
        assert!(n.contains("NOT being built"), "{n}");
        assert!(
            n.contains("another process holds the index lock"),
            "the category must reach the caller: {n}"
        );
        // Only CATEGORIES may be sent. An `anyhow` chain carries absolute host paths and stays in
        // the log (see `freshen_now`'s `Failed` arm); this pins that the two strings this surface
        // can actually produce carry no host detail, so a later edit cannot quietly widen them.
        for reason in [
            "another process holds the index lock",
            "the freshness pass is failing; the server log has the reason",
        ] {
            let sent = first_pass_notice("search", false, Some(reason)).expect("notices");
            assert!(
                !sent.contains(":\\") && !sent.contains("/home/") && !sent.contains("/Users/"),
                "no host path may reach a client: {sent}"
            );
        }
        assert!(
            !n.contains("still being built"),
            "must not also claim patience: {n}"
        );
    }

    /// The interval is the corpus's own cost times a constant, so the SHARE of wall time spent
    /// asking "did anything change" is what stays fixed — 2% — rather than a period someone picked.
    /// The loop actually RUNS a pass.
    ///
    /// This exists because it did not, for one commit: removing the per-handler
    /// `self.freshen_now().await` by text substitution also matched inside the loop's own, more
    /// deeply indented call, and nothing caught it -- the code compiled, every other test passed,
    /// and the handlers had just stopped freshening themselves. A loop whose body silently does
    /// nothing is the worst shape this change can take, because the symptom is "search is fast and
    /// wrong".
    ///
    /// Asserted through `index_warm`, which only a COMPLETED pass sets, so it cannot pass on a loop
    /// that merely spins.
    #[tokio::test]
    async fn the_loop_runs_a_pass() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(
            corpus.path().join("a.md"),
            b"# A
alpha
",
        )
        .unwrap();
        let srv = GlossaServer::new_for_test(
            corpus.path().to_path_buf(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        );
        assert!(
            !srv.index_warm.load(Ordering::Relaxed),
            "precondition: nothing has indexed yet"
        );
        let cancel = tokio_util::sync::CancellationToken::new();
        let task = tokio::spawn(srv.clone().maintenance_loop(cancel.clone()));
        // The first tick is immediate; the poll interval is 1 s, so this is a generous bound.
        for _ in 0..100 {
            if srv.index_warm.load(Ordering::Relaxed) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        cancel.cancel();
        let _ = task.await;
        assert!(
            srv.index_warm.load(Ordering::Relaxed),
            "the loop must run a pass to completion — on a Reader profile too, which is \
             the instance that has nothing else to freshen it"
        );
    }

    /// The server's interval is the LIBRARY's derivation at the default duty, not a second copy of
    /// it. What the interval must actually be — the duty share, both clamps, and the floor clearing
    /// `min_rescan_ms` — is pinned once, beside that derivation in `index::freshness`; this is the
    /// wiring, and the wiring is the part that can rot.
    ///
    /// Two schedulers existed here, each with its own `next_interval` and its own copy of these
    /// tests: the server's loop and the library service an embedding host runs. Both loops are real
    /// and stay (they sequence `generalize` differently), but the arithmetic is one function now.
    /// The knob reaches the server's loop. This is the wiring, and the wiring is what can rot: the
    /// duty was a constant here, so the one deployment that needs it — a corpus whose roots are all
    /// network shares, where a watcher can never help — could not change it.
    #[test]
    fn the_servers_interval_honours_the_duty_knob() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let restore = std::env::var("GLOSSA_FRESHEN_DUTY_PCT").ok();
        let pass = Duration::from_secs(69);

        std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", "10");
        let got = GlossaServer::next_interval(pass);

        match restore {
            Some(v) => std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", v),
            None => std::env::remove_var("GLOSSA_FRESHEN_DUTY_PCT"),
        }

        assert_eq!(
            got,
            crate::index::freshness::interval_for(pass, 10),
            "the server must derive its interval at the duty the operator set"
        );
        assert_ne!(
            got,
            crate::index::freshness::interval_for(pass, crate::index::freshness::DEFAULT_DUTY_PCT),
            "and must not fall back to the constant it used to carry"
        );
    }

    #[test]
    fn the_servers_interval_is_the_librarys_derivation_at_the_default_duty() {
        // Holds the lock and clears the variable: now that the server READS the duty knob, this
        // assertion is about the default and only holds when nothing has set it. Without the lock a
        // sibling setting it concurrently would make this flake.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let restore = std::env::var("GLOSSA_FRESHEN_DUTY_PCT").ok();
        std::env::remove_var("GLOSSA_FRESHEN_DUTY_PCT");
        for pass in [
            Duration::from_millis(5),
            Duration::from_secs(2),
            Duration::from_secs(60),
            Duration::from_secs(600),
        ] {
            assert_eq!(
                GlossaServer::next_interval(pass),
                crate::index::freshness::interval_for(
                    pass,
                    crate::index::freshness::DEFAULT_DUTY_PCT
                ),
                "the server must derive its interval from the library, not re-derive it"
            );
        }
        if let Some(v) = restore {
            std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", v);
        }
    }

    #[test]
    fn index_warm_gauge_flips_on_mark() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new(
            vec![crate::root::Root {
                label: String::new(),
                path: dir.path().to_path_buf(),
            }],
            dir.path().to_path_buf(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        );
        assert!(
            srv.metrics_text().contains("glossa_index_warm 0"),
            "cold server: index_warm gauge starts at 0"
        );
        srv.mark_index_warm();
        assert!(
            srv.metrics_text().contains("glossa_index_warm 1"),
            "mark_index_warm flips the gauge to 1"
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn run_generalize_skips_when_lock_held() {
        use crate::graph::store::{Node, Provenance};
        use fs4::FileExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nintro\n## B\nbody b\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        {
            let g = GraphStore::open(dir.path()).unwrap();
            g.put_node(&Node {
                id: "sym:x".into(),
                node_type: "Symptom".into(),
                label: "link loss".into(),
                aliases: vec![],
                prov: Provenance {
                    source_path: "a.md".into(),
                    range: None,
                    file_sig: None,
                    origin: "agent".into(),
                    confidence: 0.8,
                    created_at: 1,
                },
            })
            .unwrap();
        }
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );

        // Another editor holds the cross-process generalize lock.
        let lock_path = dir.path().join(".glossa").join("generalize.lock");
        let holder = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        FileExt::try_lock(&holder).unwrap();

        // Lock held → this instance must SKIP the pass (no derived layer written).
        srv.run_generalize();
        assert!(
            GraphStore::open(dir.path())
                .unwrap()
                .node_meta("sym:x")
                .unwrap()
                .is_none(),
            "lock held → generalize skipped, no node_meta"
        );

        // Release → next run proceeds.
        FileExt::unlock(&holder).unwrap();
        srv.run_generalize();
        assert!(
            GraphStore::open(dir.path())
                .unwrap()
                .node_meta("sym:x")
                .unwrap()
                .is_some(),
            "lock free → generalize ran, node_meta written"
        );
    }

    #[test]
    fn profile_gates_tool_visibility() {
        let root = std::path::PathBuf::from(".");
        let reader = GlossaServer::new_for_test(
            root.clone(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        )
        .enabled_tools();
        assert!(reader.contains(&"search".to_string()) && reader.contains(&"read".to_string()));
        assert!(!reader.contains(&"note".to_string()) && !reader.contains(&"del".to_string()));
        assert!(
            !reader.contains(&"index".to_string())
                && !reader.contains(&"graph_upsert".to_string())
                && !reader.contains(&"purge".to_string())
        );
        assert!(!reader.contains(&"write".to_string()));

        let editor = GlossaServer::new_for_test(
            root.clone(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        )
        .enabled_tools();
        #[cfg(feature = "notebook")]
        assert!(editor.contains(&"note".to_string()));
        // Every PRESENCE assertion below is for a `Gate::Graph` tool, so it is gated per-assertion
        // (not whole-test): a graph-less build correctly advertises none of them, while the ABSENCE
        // assertions — the profile boundary this test is really about — must still hold there.
        #[cfg(feature = "graph")]
        assert!(editor.contains(&"index".to_string()) && editor.contains(&"resolve".to_string()));
        #[cfg(feature = "graph")]
        assert!(
            editor.contains(&"graph_generalize".to_string()),
            "editor exposes the non-destructive generalize tool"
        );
        #[cfg(feature = "graph")]
        assert!(
            editor.contains(&"graph_stats".to_string()),
            "editor exposes graph stats"
        );
        #[cfg(feature = "graph")]
        assert!(editor.contains(&"sql".to_string()), "editor exposes sql");
        #[cfg(feature = "graph")]
        assert!(
            editor.contains(&"graph_doctor".to_string()),
            "editor exposes the report-only graph_doctor tool"
        );
        #[cfg(all(feature = "constraint", feature = "graph"))]
        assert!(
            editor.contains(&"graph_build".to_string()),
            "editor exposes graph_build with constraint feature"
        );
        assert!(!editor.contains(&"purge".to_string()));
        assert!(
            !reader.contains(&"graph_generalize".to_string()),
            "reader cannot generalize"
        );
        assert!(
            !reader.contains(&"graph_stats".to_string()),
            "reader cannot graph_stats"
        );
        // sql (formerly graph_query) is read-only and moved INTO the reader set.
        #[cfg(feature = "graph")]
        assert!(reader.contains(&"sql".to_string()), "reader can run sql");
        // Low-level / rarely-reached read tools are withheld from Reader to cut tool-choice clutter.
        assert!(
            !reader.contains(&"resolve".to_string())
                && !reader.contains(&"neighbors".to_string())
                && !reader.contains(&"related".to_string()),
            "reader does not get the decluttered read tools"
        );
        assert!(
            !reader.contains(&"graph_doctor".to_string()),
            "reader cannot graph_doctor"
        );

        let full =
            GlossaServer::new_for_test(root.clone(), Profile::Full, false, ServerFlags::default())
                .enabled_tools();
        // Ungated: Full allows every Reader tool, in any build.
        assert!(full.contains(&"search".to_string()));
        #[cfg(feature = "graph")]
        assert!(full.contains(&"purge".to_string()));
        #[cfg(feature = "notebook")]
        assert!(full.contains(&"note".to_string()) && full.contains(&"del".to_string()));

        // resolve is a low-level primitive: kept for editor/full, withheld from Reader (a tool the
        // reader never calls in practice — clutter that muddies tool choice).
        assert!(
            !reader.contains(&"resolve".to_string()),
            "reader does not get resolve"
        );
        #[cfg(feature = "graph")]
        for prof in [&editor, &full] {
            assert!(
                prof.contains(&"resolve".to_string()),
                "editor/full keep resolve"
            );
        }

        let ng = GlossaServer::new_for_test(
            root,
            Profile::Editor,
            false,
            ServerFlags {
                no_graph: true,
                ..Default::default()
            },
        )
        .enabled_tools();
        assert!(ng.contains(&"search".to_string()) && ng.contains(&"read".to_string()));
        assert!(!ng.contains(&"related".to_string()) && !ng.contains(&"graph_upsert".to_string()));
        // `index` used to be in that list, and it was wrong to be: `--no-graph` withholds the GRAPH
        // surface, and indexing is not it. A host that wants a corpus kept current without a graph
        // had no way to ask for a pass. Asserted here as well as in the registry's own test because
        // this is the SERVER's view of the catalog, which is what a client actually sees.
        assert!(
            ng.contains(&"index".to_string()),
            "--no-graph must still offer a way to reindex"
        );
    }

    // This withholding IS how "the tool does not apply here" is signalled for a corpus started
    // without `--source-file`: the tool is absent from the advertised set, so no call can be made
    // and nothing has to be reported as a failure.
    #[test]
    fn source_file_flag_gates_get_source_file() {
        let root = std::path::PathBuf::from(".");
        // On by default (every profile) …
        let on = GlossaServer::new_for_test(
            root.clone(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        )
        .enabled_tools();
        assert!(
            on.contains(&"get_source_file".to_string()),
            "get_source_file is available by default"
        );
        // … and withheld when the --source-file opt-in is off (no_source_file), any profile.
        let off = GlossaServer::new_for_test(
            root,
            Profile::Full,
            false,
            ServerFlags {
                no_source_file: true,
                ..Default::default()
            },
        )
        .enabled_tools();
        assert!(
            !off.contains(&"get_source_file".to_string()),
            "no_source_file withholds get_source_file"
        );
    }

    #[tokio::test]
    async fn search_sees_a_file_added_after_startup() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );

        // File added AFTER the server exists (as an external agent would).
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("b.md"), b"# B\nbravo\n").unwrap();

        // The MECHANISM changed and the promise did not. `search` no longer runs a pass of its own
        // -- that is the whole point of this change, and without the loop below the file would
        // never appear -- so the loop is what has to find it, with nobody asking. Retargeted rather
        // than deleted: a file an external agent drops in must still become searchable, which is
        // the property this test was always about.
        //
        // Added BEFORE the loop starts so the first tick (immediate, by design) picks it up. A file
        // added later would wait out the derived interval, whose 60 s floor is not something a test
        // should sit through -- and pinning `GLOSSA_FRESHEN_INTERVAL_MS` to dodge that would make a
        // process-global env var race every other test in this binary.
        let cancel = tokio_util::sync::CancellationToken::new();
        let loop_task = tokio::spawn(srv.clone().maintenance_loop(cancel.clone()));

        let mut text = String::new();
        for _ in 0..100 {
            let out = srv
                .search(Parameters(SearchArgs {
                    query: "bravo".into(),
                    limit: None,
                    glob: None,
                    file_type: None,
                    scope: None,
                    raw: None,
                }))
                .await
                .unwrap();
            text = format!("{out:?}");
            if text.contains("b.md") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        cancel.cancel();
        let _ = loop_task.await;
        assert!(
            text.contains("b.md"),
            "the loop must make an externally added file searchable, with no tool call \
             asking for it: {text}"
        );
    }

    #[tokio::test]
    async fn index_tool_reindexes_a_single_edited_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\noriginaltoken\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        std::fs::write(dir.path().join("a.md"), b"# A\nrewritetoken\n").unwrap();
        srv.index(Parameters(IndexArgs {
            force: None,
            path: Some("a.md".into()),
        }))
        .await
        .unwrap();
        let out = srv
            .search(Parameters(SearchArgs {
                query: "rewritetoken".into(),
                limit: None,
                glob: None,
                file_type: None,
                scope: None,
                raw: None,
            }))
            .await
            .unwrap();
        assert!(
            format!("{out:?}").contains("a.md"),
            "single-file index made the edit searchable"
        );
    }

    // CLI parity (`kb index --force` also re-runs generalize): a forced MCP `index` must leave the
    // derived layer populated, not stale until the debounced maintenance loop happens to catch up.
    #[tokio::test]
    #[cfg(feature = "graph")]
    async fn index_tool_force_true_runs_generalize() {
        use crate::graph::store::{Node, Provenance};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nintro\n## B\nbody b\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        // generalize scopes community/centrality to the REASONING subgraph, so seed a reasoning
        // node for the pass to annotate (mirrors run_generalize_populates_node_meta).
        {
            let g = GraphStore::open(dir.path()).unwrap();
            g.put_node(&Node {
                id: "sym:x".into(),
                node_type: "Symptom".into(),
                label: "link loss".into(),
                aliases: vec![],
                prov: Provenance {
                    source_path: "a.md".into(),
                    range: None,
                    file_sig: None,
                    origin: "agent".into(),
                    confidence: 0.8,
                    created_at: 1,
                },
            })
            .unwrap();
        }
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.index(Parameters(IndexArgs {
            force: Some(true),
            path: None,
        }))
        .await
        .unwrap();
        assert!(
            GraphStore::open(dir.path())
                .unwrap()
                .node_meta("sym:x")
                .unwrap()
                .is_some(),
            "force=true index ran generalize inline, node_meta populated"
        );
    }

    // Companion: force=false must NOT trigger the inline generalize — the debounced
    // maintenance_loop owns the incremental path, so a plain index leaves node_meta untouched.
    #[tokio::test]
    async fn index_tool_force_false_does_not_run_generalize() {
        use crate::graph::store::{Node, Provenance};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nintro\n## B\nbody b\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        {
            let g = GraphStore::open(dir.path()).unwrap();
            g.put_node(&Node {
                id: "sym:x".into(),
                node_type: "Symptom".into(),
                label: "link loss".into(),
                aliases: vec![],
                prov: Provenance {
                    source_path: "a.md".into(),
                    range: None,
                    file_sig: None,
                    origin: "agent".into(),
                    confidence: 0.8,
                    created_at: 1,
                },
            })
            .unwrap();
        }
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.index(Parameters(IndexArgs {
            force: Some(false),
            path: None,
        }))
        .await
        .unwrap();
        assert!(
            GraphStore::open(dir.path())
                .unwrap()
                .node_meta("sym:x")
                .unwrap()
                .is_none(),
            "force=false must not run the inline generalize (debounced loop owns incremental)"
        );
    }

    #[test]
    fn path_tool_is_gone_reach_replaces_it() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let names: Vec<String> = srv
            .tool_specs()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        // `reach` is a `Gate::Graph` tool — present only in a graph-capable build. The point of the
        // test (the OLD `path` name is gone for good) holds in every build, so gate per-assertion.
        #[cfg(feature = "graph")]
        assert!(names.contains(&"reach".to_string()), "reach tool present");
        assert!(!names.contains(&"path".to_string()), "path tool removed");
    }

    #[test]
    fn mcp_advertised_set_matches_catalog_full_profile() {
        // The single guard that keeps `src/mcp.rs` and the tool catalog (src/tools/registry.rs)
        // from drifting: what the live server advertises must be EXACTLY what the catalog resolves
        // for the same context (not merely a superset), and every schema-bearing (Reader-tier)
        // catalog tool must match the advertised route's description and CORE schema.
        use crate::tools::registry::{
            available_names, catalog, normalize_for_test, FeatureSet, Tier, ToolContext,
        };
        let dir = tempfile::tempdir().unwrap();
        // `verify` is fail-closed: hidden from the live router until the corpus enables+calibrates
        // it. Write an ontology that does both so the FULL surface includes `verify` here.
        write_verify_enabled_ontology(dir.path());
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Full,
            false,
            ServerFlags::default(),
        );

        // (a) advertised name set == catalog resolution for the matching context, EXACTLY.
        let advertised: std::collections::BTreeSet<String> = srv
            .tool_specs()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        // Full profile, graph on, verify on/calibrated (ontology above), no flags withheld,
        // features per this build.
        let ctx = ToolContext {
            profile: Tier::Full,
            graph_on: true,
            verify_available: true,
            no_source_file: false,
            no_image: false,
            features: FeatureSet {
                notebook: cfg!(feature = "notebook"),
                constraint: cfg!(feature = "constraint"),
                graph: cfg!(feature = "graph"),
            },
        };
        let expected: std::collections::BTreeSet<String> = available_names(&ctx)
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(
            advertised, expected,
            "MCP advertised set must equal the catalog's resolution"
        );

        // (b)+(c) description + CORE-schema parity for every schema-bearing catalog tool that THIS
        // build actually resolves. A tool gated out of the build (e.g. every `Gate::Graph` tool
        // under `--no-default-features`) is correctly absent from `tool_specs()`, so demanding a
        // spec for it would fail on the capability being absent rather than on real drift — and (a)
        // above already proves the two SETS are equal.
        let specs: std::collections::HashMap<String, rmcp::model::Tool> = srv
            .tool_specs()
            .into_iter()
            .map(|t| (t.name.to_string(), t))
            .collect();
        for m in catalog().into_iter().filter(|m| expected.contains(m.name)) {
            if let (Some(schema), Some(desc)) = (m.schema.as_ref(), m.desc) {
                let spec = specs
                    .get(m.name)
                    .unwrap_or_else(|| panic!("MCP missing {}", m.name));
                assert_eq!(
                    spec.description.as_deref(),
                    Some(desc),
                    "desc drift for {}",
                    m.name
                );
                // rmcp carries `input_schema` as an `Arc<JsonObject>`; normalize it the same way
                // the catalog normalizes a `schemars` schema, then compare the CORE shapes.
                let route_schema = serde_json::Value::Object((*spec.input_schema).clone());
                assert_eq!(
                    &normalize_for_test(&route_schema),
                    schema,
                    "core-schema drift for {}",
                    m.name
                );
            }
        }
    }

    #[test]
    fn every_compiled_route_is_in_catalog() {
        // Completeness in the OTHER direction from the equality check above: that test compares the
        // LIVE (post-disable) advertised set against the catalog, so a compiled `#[tool]` route that
        // is missing from the catalog would be silently disabled in `new()` and vanish from BOTH
        // sides of the equality — undetected. Here we take the FULL compiled route set from a fresh
        // `GlossaServer::tool_router()` (before any disabling) and assert each route name is present
        // in `catalog()`, so a newly added route that nobody registered in the catalog fails loudly.
        use crate::tools::registry::catalog;
        use std::collections::HashSet;
        let catalog_names: HashSet<&'static str> = catalog().iter().map(|m| m.name).collect();
        let router = GlossaServer::tool_router();
        for k in router.map.keys() {
            // `k` is a `Cow<'static, str>`; deref to `&str` so `HashSet<&'static str>::contains`
            // (T = `&'static str`, Q = `str`, `&str: Borrow<str>`) matches on the string value.
            let name: &str = k;
            assert!(
                catalog_names.contains(name),
                "compiled route `{name}` is missing from catalog() — add it to \
                 src/tools/registry.rs (otherwise it is silently disabled and drops out of the \
                 parity check)"
            );
        }
    }

    #[test]
    fn reindex_tool_is_gone_index_remains() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let names: Vec<String> = srv
            .tool_specs()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        // `index` carries `Gate::Graph` in the catalog, so it is absent from a graph-less build's
        // advertised set; the OLD `reindex` name must be gone in every build.
        #[cfg(feature = "graph")]
        assert!(names.contains(&"index".to_string()), "index tool present");
        assert!(
            !names.contains(&"reindex".to_string()),
            "reindex tool removed"
        );
    }

    // Slow (~3s): holds the index lock for the handler's whole bounded-wait deadline to force
    // the timeout path. Verifies the message is honest — no fabricated "reindexed" success, and
    // no mark_dirty() side effect — when another process keeps the lock the entire time.
    #[tokio::test]
    async fn index_tool_path_reports_busy_when_lock_never_frees() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\noriginaltoken\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // Another process holds the index lock for the whole handler call.
        let _holder = crate::index::lock::try_index_lock(dir.path()).unwrap();
        let out = srv
            .index(Parameters(IndexArgs {
                force: None,
                path: Some("a.md".into()),
            }))
            .await
            .unwrap();
        let text = format!("{out:?}");
        assert!(text.contains("busy"), "reports busy: {text}");
        assert!(
            !text.contains("reindexed"),
            "must not claim success while the lock stayed held: {text}"
        );
    }

    // Regression for the note-skip in `lazy_reindex_if_changed`: a notebook-note path handed to
    // `read` must be served as a note, not swept into a corpus reindex. Before the explicit
    // `file_type_of(&rel) == Some("note")` check, this only worked by accident (the mis-resolved
    // `root.join(rel)` for a note doesn't exist, so `file_sig` errored and the handler bailed).
    #[cfg(feature = "notebook")]
    #[tokio::test]
    async fn read_of_notebook_note_does_not_reindex_it_as_a_corpus_doc() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\noriginal\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.note(Parameters(NoteArgs {
            doc: "a.md".into(),
            file: "summary.md".into(),
            content: "note-marker-content".into(),
            append: None,
        }))
        .await
        .unwrap();

        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        assert_eq!(
            idx.file_type_of("a.md/summary.md").unwrap().as_deref(),
            Some("note"),
            "note indexed as file_type=note before read"
        );

        let out = srv
            .read(Parameters(ReadArgs {
                path: "a.md/summary.md".into(),
                n: 1,
                include_images: None,
                page_image: None,
                raw: None,
            }))
            .await
            .unwrap();
        let text = format!("{out:?}");
        assert!(
            text.contains("note-marker-content"),
            "read must serve the note content, not a corpus-doc miss: {text}"
        );

        // The lazy reindex-on-read must leave the note alone — still file_type=note, not
        // clobbered by a corpus reindex of "a.md/summary.md".
        assert_eq!(
            idx.file_type_of("a.md/summary.md").unwrap().as_deref(),
            Some("note"),
            "read of a note path must not turn it into a corpus-doc chunk"
        );
    }

    #[test]
    fn list_prompts_returns_exactly_reader_and_editor() {
        let catalog = prompt_catalog();
        let names: Vec<&str> = catalog.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["reader", "editor"]);
    }

    #[test]
    fn get_prompt_reader_returns_reader_text() {
        let (text, _desc) = resolve_prompt("reader").expect("reader prompt must resolve");
        assert_eq!(text, crate::prompts::READER);
    }

    #[test]
    fn get_prompt_editor_returns_editor_text() {
        let (text, _desc) = resolve_prompt("editor").expect("editor prompt must resolve");
        assert_eq!(text, crate::prompts::EDITOR);
    }

    #[test]
    fn get_prompt_unknown_name_is_invalid_params() {
        let err = resolve_prompt("nope").expect_err("unknown prompt name must error");
        assert_eq!(err.code, rmcp::model::ErrorCode::INVALID_PARAMS);
        assert!(
            err.message.contains("nope"),
            "error message should name the bad prompt: {}",
            err.message
        );
    }

    #[test]
    fn get_info_advertises_prompts_capability() {
        let dir = tempfile::tempdir().unwrap();
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Full,
            false,
            ServerFlags::default(),
        );
        let info = srv.get_info();
        assert!(
            info.capabilities.prompts.is_some(),
            "get_info must advertise the prompts capability once enabled"
        );
    }

    /// `search`'s anti-loop signal ids must key on `path#ord`, not `location` — post-refactor
    /// PDF/split-text chunks all ground with `location=""`, which used to collapse every PDF
    /// hit's signal id to the same empty string and degenerate the Repeat/Streak tracker.
    #[test]
    fn search_signal_ids_are_distinct_for_empty_location_pdf_hits() {
        use crate::index::store::RankedHit;
        let hits = vec![
            RankedHit {
                path: "d.pdf".into(),
                location: String::new(),
                file_type: "pdf".into(),
                ord: 1,
                snippet: String::new(),
                score: 1.0,
                rel_bm25: 1.0,
                rel_rerank: None,
                same_text: Vec::new(),
            },
            RankedHit {
                path: "d.pdf".into(),
                location: String::new(),
                file_type: "pdf".into(),
                ord: 2,
                snippet: String::new(),
                score: 1.0,
                rel_bm25: 1.0,
                rel_rerank: None,
                same_text: Vec::new(),
            },
        ];
        let ids = search_signal_ids(&hits);
        assert_eq!(ids, vec!["d.pdf#1".to_string(), "d.pdf#2".to_string()]);
        assert_ne!(ids[0], ids[1], "distinct ord must yield distinct ids");
    }

    // ---- graph_doctor's non-destructive repair (`relink`) over MCP -------------------------
    //
    // The CLI has had `--relink` since the doctor shipped; MCP had only the four prunes, so an
    // agent told to "prefer re-grounding over deleting" had no tool to do it with. These pin the
    // MCP half: the plan is applied and counted, the relink+prune combo is refused by the SAME
    // predicate the CLI refuses on, the shared backup is taken, and the two groups that need a
    // human (`ambiguous`, `orphans`) are left exactly as they were.

    /// The same ontology `tests/graph_doctor_it.rs` uses — proven to parse, so `self.ontology()`
    /// cannot silently fall back to the default (which would classify nothing as grounding-required
    /// and quietly empty the relink plan this test is about).
    // Only the graph-gated `graph_doctor_*` tests below use these fixtures.
    #[cfg(feature = "graph")]
    const RELINK_ONT: &str = r#"
[entities.Symptom]
props = ["name"]
[entities.Cause]
props = ["name"]
[entities.Resolution]
props = ["name"]
requires_grounding = true
[entities.Section]
props = ["name"]
[relations.CAUSED_BY]
from = ["Symptom"]
to = ["Cause"]
[relations.RESOLVED_BY]
from = ["Cause", "Symptom"]
to = ["Resolution"]
[relations.MENTIONS]
from = ["Symptom", "Resolution"]
to = ["Section"]
[validation]
strict = false
[reasoning]
spines = [{ anchor = "Symptom", relations = ["CAUSED_BY", "RESOLVED_BY"] }]
"#;

    /// One graph carrying all three relink outcomes at once:
    /// * `res:a` MENTIONS the dead `m.pdf#1`, whose filename#section tail matches exactly ONE live
    ///   node (`plc/m.pdf#1`) — the relocated/relabeled doc, i.e. **relinkable**;
    /// * `res:b` MENTIONS the dead `x.pdf#1`, whose tail matches TWO live nodes — **ambiguous**;
    /// * `res:c` MENTIONS the dead `z.pdf#9`, whose tail matches nothing live — **orphan**.
    ///
    /// Seeded through `put_node`/`put_edge` rather than `upsert`: a MENTIONS edge to a target that
    /// has no node is exactly the shape doctor/relink exist to repair, and `upsert`'s edge
    /// validation would reject it (the same bypass `graph::doctor`'s own tests use).
    #[cfg(feature = "graph")]
    fn seed_relink_graph(base: &std::path::Path) {
        use crate::graph::store::{Edge, Node, Provenance};
        std::fs::create_dir_all(base.join(".glossa")).unwrap();
        std::fs::write(base.join(".glossa").join("ontology.toml"), RELINK_ONT).unwrap();
        let prov = |p: &str| Provenance {
            source_path: p.into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 1,
        };
        let g = GraphStore::open(base).unwrap();
        for (id, ty, src) in [
            ("res:a", "Resolution", "m.pdf"),
            ("res:b", "Resolution", "x.pdf"),
            ("res:c", "Resolution", "z.pdf"),
            ("plc/m.pdf#1", "Section", "plc/m.pdf"),
            ("a/x.pdf#1", "Section", "a/x.pdf"),
            ("b/x.pdf#1", "Section", "b/x.pdf"),
        ] {
            g.put_node(&Node {
                id: id.into(),
                node_type: ty.into(),
                label: id.into(),
                aliases: vec![],
                prov: prov(src),
            })
            .unwrap();
        }
        for (from, to, src) in [
            ("res:a", "m.pdf#1", "m.pdf"),
            ("res:b", "x.pdf#1", "x.pdf"),
            ("res:c", "z.pdf#9", "z.pdf"),
        ] {
            g.put_edge(&Edge {
                from: from.into(),
                to: to.into(),
                edge_type: crate::graph::MENTIONS.into(),
                prov: prov(src),
            })
            .unwrap();
        }
    }

    #[cfg(feature = "graph")]
    fn relink_args(relink: bool) -> DoctorArgs {
        DoctorArgs {
            prune_incomplete: None,
            prune_ungrounded: None,
            prune_dangling: None,
            prune_stale: None,
            relink: Some(relink),
        }
    }

    #[cfg(feature = "graph")]
    fn text_of(r: &CallToolResult) -> String {
        r.content
            .iter()
            .filter_map(|c| c.as_text().map(|t| t.text.clone()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    #[cfg(feature = "graph")]
    async fn graph_doctor_relink_applies_the_plan_and_reports_the_counts() {
        let dir = tempfile::tempdir().unwrap();
        seed_relink_graph(dir.path());
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let out = text_of(
            &srv.graph_doctor(Parameters(relink_args(true)))
                .await
                .unwrap(),
        );
        assert!(
            out.contains("relinked: repointed=1 duplicates_dropped=0"),
            "the response must report apply_relink's own counts: {out}"
        );
        let edges = GraphStore::open(dir.path()).unwrap().all_edges().unwrap();
        assert!(
            edges
                .iter()
                .any(|e| e.from == "res:a" && e.to == "plc/m.pdf#1"),
            "res:a's grounding must now point at the live node"
        );
        assert!(
            !edges.iter().any(|e| e.to == "m.pdf#1"),
            "the dead target must be gone"
        );
    }

    #[tokio::test]
    #[cfg(feature = "graph")]
    async fn graph_doctor_refuses_relink_combined_with_any_prune() {
        let dir = tempfile::tempdir().unwrap();
        seed_relink_graph(dir.path());
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        // Each prune flag, one at a time: `relink_prune_conflict` must reject all four.
        for i in 0..4 {
            let mut args = relink_args(true);
            match i {
                0 => args.prune_incomplete = Some(true),
                1 => args.prune_ungrounded = Some(true),
                2 => args.prune_dangling = Some(true),
                _ => args.prune_stale = Some(true),
            }
            let err = srv
                .graph_doctor(Parameters(args))
                .await
                .expect_err("relink + a prune in one call must be refused");
            assert!(
                err.message.contains("relink alone first"),
                "the refusal must name the right order (flag {i}): {}",
                err.message
            );
        }
        // The refusal happens before any work, so nothing was relinked or deleted.
        let edges = GraphStore::open(dir.path()).unwrap().all_edges().unwrap();
        assert_eq!(edges.len(), 3, "a refused call must change nothing");
        assert!(edges.iter().any(|e| e.to == "m.pdf#1"));
    }

    #[tokio::test]
    #[cfg(feature = "graph")]
    async fn graph_doctor_relink_backs_up_the_graph_first() {
        let dir = tempfile::tempdir().unwrap();
        seed_relink_graph(dir.path());
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let _ = srv
            .graph_doctor(Parameters(relink_args(true)))
            .await
            .unwrap();
        // `backup_before_relink` is shared with the CLI; assert its artifact, not the call.
        let backups: Vec<String> = std::fs::read_dir(dir.path().join(".glossa"))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("graph.sqlite.pre-relink-"))
            .collect();
        assert_eq!(
            backups.len(),
            1,
            "relink over MCP must leave exactly one restore point (there is no undo command): \
             saw {backups:?}"
        );
    }

    #[tokio::test]
    #[cfg(feature = "graph")]
    async fn graph_doctor_relink_leaves_ambiguous_and_orphans_untouched() {
        let dir = tempfile::tempdir().unwrap();
        seed_relink_graph(dir.path());
        let srv = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        let _ = srv
            .graph_doctor(Parameters(relink_args(true)))
            .await
            .unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let edges = g.all_edges().unwrap();
        // res:b is ambiguous (two live candidates) and res:c is an orphan (none): both keep their
        // dead edge, and their provenance is not rewritten either.
        assert!(
            edges.iter().any(|e| e.from == "res:b" && e.to == "x.pdf#1"),
            "the ambiguous node's edge must survive a relink"
        );
        assert!(
            edges.iter().any(|e| e.from == "res:c" && e.to == "z.pdf#9"),
            "the orphan's edge must survive a relink"
        );
        assert_eq!(
            g.get_node("res:b").unwrap().unwrap().prov.source_path,
            "x.pdf"
        );
        assert_eq!(
            g.get_node("res:c").unwrap().unwrap().prov.source_path,
            "z.pdf"
        );
        assert_eq!(edges.len(), 3, "relink deletes nothing here");
    }

    /// With `--dedup` off (the default) the tracker is never consulted at all, so no agent can
    /// affect another's results through it.
    #[test]
    fn with_dedup_off_a_repeat_is_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let s = GlossaServer::new_for_test(
            dir.path().to_path_buf(),
            Profile::Reader,
            false,
            ServerFlags::default(),
        );
        let body = "a.md#1 · Intro · the valve is closed before service";
        let ids = vec!["a.md#1".to_string()];

        for _ in 0..3 {
            let out = s.apply_signals(
                "search",
                "search:valve",
                ids.clone(),
                false,
                None,
                body.into(),
            );
            assert_eq!(out, body);
        }
    }

    /// The last resort, and only that: when the refresh genuinely cannot happen — here a PEER
    /// process holds `index.lock` for longer than the budget — `read` still answers, from the
    /// previously indexed text, and SAYS SO. Serving it as though it were current is the one
    /// outcome worse than a caveat.
    // `TEST_ENV_LOCK` is held across the awaits on purpose: it is what serializes this
    // test's env mutation against sibling tests for the WHOLE body, and `#[tokio::test]`
    // runs on a current-thread runtime so the std guard never crosses threads.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn read_says_so_when_it_could_not_refresh_and_serves_the_indexed_text() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        // A short budget so the test does not sit out three seconds against the held lock.
        std::env::set_var("GLOSSA_SEARCH_REFRESH_MS", "150");
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha original body\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.freshen_now().await;
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha rewritten body\n").unwrap();

        // Stand in for a peer process that will not let go.
        let _peer = crate::index::lock::try_index_lock(state.path())
            .expect("the test holds the lock, standing in for a peer");

        let out = srv
            .read(Parameters(ReadArgs {
                path: "a.md".into(),
                n: 1,
                include_images: Some(false),
                page_image: Some(false),
                raw: Some(true),
            }))
            .await
            .expect("read still answers");
        let text = format!("{:?}", out.content);
        assert!(
            text.contains("original"),
            "it answers from the indexed text rather than refusing: {text}"
        );
        assert!(
            text.contains("could not be re-indexed in time"),
            "and says that is what it did: {text}"
        );
        std::env::remove_var("GLOSSA_SEARCH_REFRESH_MS");
    }

    /// What the whole worker exists for, on the READ face: a document edited on disk is read with
    /// its NEW text, not its indexed one. `read` serves one chunk and has nothing to fall back on,
    /// so "refresh it and answer" is the behaviour — the stale-with-a-caveat row of the drop rule is
    /// the last resort when even that cannot be done, not the plan.
    // `TEST_ENV_LOCK` is held across the awaits on purpose: it is what serializes this
    // test's env mutation against sibling tests for the WHOLE body, and `#[tokio::test]`
    // runs on a current-thread runtime so the std guard never crosses threads.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn read_serves_the_fresh_text_of_a_document_edited_on_disk() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha original body\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        srv.freshen_now().await;

        // Edit in place. A dir-mtime pass cannot see this at all — the directory's mtime does not
        // move — so the only thing that can answer correctly is the per-document refresh `read`
        // does before it takes its snapshot.
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha rewritten body\n").unwrap();

        let out = srv
            .read(Parameters(ReadArgs {
                path: "a.md".into(),
                n: 1,
                include_images: Some(false),
                page_image: Some(false),
                raw: Some(true),
            }))
            .await
            .expect("read answers");
        let text = format!("{:?}", out.content);
        assert!(
            text.contains("rewritten"),
            "read must serve the FRESH text: {text}"
        );
        assert!(
            !text.contains("original"),
            "and not the indexed one: {text}"
        );
    }

    /// Both halves of `read`'s wait contract.
    ///
    /// It is bounded: each waiter holds a blocking thread, so an unbounded wait behind a long
    /// `Job::Rebuild` — which has no cancellation checkpoint — would let waiters pile up for as
    /// long as the rebuild runs. Past the budget the stale-with-a-caveat answer is the honest one,
    /// and without this nothing proves the bound is wired at all.
    ///
    /// And the bound is `read`'s OWN, an order of magnitude above the search budget. That is the
    /// defect this branch shipped and CI caught: pointing `read` at the three seconds that bound a
    /// search's stale hit made it answer with the caveat whenever a commit ran slow. The assertion
    /// below reads the constructed value rather than shrinking a process-wide variable, because
    /// doing the latter is what made `read_picks_up_an_in_place_edit` fail on both platforms.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn read_says_so_rather_than_waiting_past_its_own_budget() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", "0");
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha original body\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        let mut srv = GlossaServer::new(
            roots,
            state.path().to_path_buf(),
            Profile::Editor,
            false,
            ServerFlags::default(),
        );
        assert!(
            srv.read_budget >= crate::index::worker::search_refresh_budget() * 10,
            "read's budget is its own and far above the search budget, not equal to it: {:?}",
            srv.read_budget
        );
        // Set on THIS server rather than through `GLOSSA_READ_REFRESH_MS`: that variable is
        // process-wide, so shrinking it here would shrink it for every sibling test running in
        // parallel. A queued job cannot be picked up, run and committed inside one millisecond.
        srv.read_budget = Duration::from_millis(1);
        srv.freshen_now().await;

        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha rewritten body\n").unwrap();

        let out = srv
            .read(Parameters(ReadArgs {
                path: "a.md".into(),
                n: 1,
                include_images: Some(false),
                page_image: Some(false),
                raw: Some(true),
            }))
            .await
            .expect("read answers");
        let text = format!("{:?}", out.content);
        assert!(
            text.contains("could not be re-indexed in time"),
            "past its budget read says so instead of waiting on: {text}"
        );
    }
}
