use glossa::index::store::DocIndex;
use glossa::trace::TraceLog;
use serde_json::{json, Value};

/// Relocated to core `glossa` (pure move, no behavior change) — see
/// `glossa::tools::retrieval_progress` for the struct/fn docs and the moved unit tests. Re-exported
/// here so existing call sites (`crate::backend::glossa_tools::RetrievalProgress`, `::is_retrieval_tool`,
/// `::extract_node_ids`) keep resolving unchanged. `ReaderSignals`/`ResultRender`/`SignalKind` are the
/// superset tracker (repeat+streak+plateau) the eval reader wrappers (`backend::openai::answer_capturing`,
/// `gepa_graph::rollout_one`) act on for the PLATEAU kind only — see their `exec` closures.
pub use glossa::tools::retrieval_progress::{
    extract_node_ids, is_retrieval_tool, ReaderSignals, ResultRender, RetrievalProgress, SignalKind,
};

/// Apply ONE retrieval tool call's [`ReaderSignals::observe`] outcome to its result `body`, acting
/// ONLY on the [`SignalKind::Plateau`] kind — Repeat/Streak are left untouched (the agent loop's own
/// pre-exec dedup / unproductive-streak guard handles those; acting on them here too would double
/// up). Factored out of `backend::openai::answer_capturing` and `gepa_graph::rollout_one`'s `exec`
/// closures (both call this identically) so the render decision is unit-testable without a live
/// model. `key` is the caller's stable `(tool,args)` identity (typically `format!("{name}:{args}")`).
///
/// - [`ResultRender::ReplaceWith`] (a drained plateau: this call surfaced nothing new) drops the
///   body entirely and returns just the marker — re-dumping already-seen content is pure bloat.
/// - [`ResultRender::OnlyNew`] (the call still turned up a little new ground) appends the marker to
///   the existing body.
/// - [`ResultRender::Full`], or any non-Plateau kind (including `None`), leaves `body` unchanged.
pub fn apply_plateau_render(
    signals: &mut ReaderSignals,
    name: &str,
    key: &str,
    ids: &[String],
    body: String,
) -> String {
    // dedup=off (spec: dedup unification §4.4): a `ReaderSignals::disabled()` tracker is a pure
    // passthrough — `observe` is never called, so `seen`/`window`/`streak`/`last_key` are left
    // untouched (a later call with `dedup=true`, or a later governed call in the same episode,
    // still counts every id as new).
    if !signals.is_enabled() {
        return body;
    }
    let out = signals.observe(name, key, ids);
    if out.kind != Some(SignalKind::Plateau) {
        return body;
    }
    match out.render {
        ResultRender::ReplaceWith { marker } => marker,
        ResultRender::OnlyNew { marker, .. } => {
            let mut body = body;
            body.push_str(&marker);
            body
        }
        ResultRender::Full => body,
    }
}

/// An inline worker and the refresher over it, for a harness call that has an index and a state dir.
///
/// The harness measures "the same path `tools::search` and `kb search` take" (see `fcr.rs`), so it
/// must carry the same stale-hit protection. `Worker::inline` runs the refresh on this thread.
pub fn inline_refresher(
    idx: &DocIndex,
    state_base: &std::path::Path,
) -> glossa::index::worker::Worker {
    glossa::index::worker::Worker::inline(idx.roots.clone(), state_base.to_path_buf())
}

#[cfg(test)]
mod reader_signal_render_tests {
    use super::*;

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// A drained plateau (the firing call itself surfaces zero new ids) renders `ReplaceWith`:
    /// `apply_plateau_render` must feed back JUST the marker, not `body + marker` — the bloat fix.
    /// Call sequence mirrors `retrieval_progress`'s own
    /// `reader_signals_plateau_fires_replace_with_on_zero_new`: q1 seeds >= E ids, q2/q3 are
    /// zero-new (arming the window), q4's zero-new call ticks the unproductive streak to K=3 first
    /// (Streak takes precedence over Plateau in the SAME call), and q5 — with the window now fully
    /// drained — is where Plateau actually fires.
    #[test]
    fn drained_plateau_replaces_body_with_marker_only() {
        let mut signals = ReaderSignals::new();
        assert_eq!(
            apply_plateau_render(
                &mut signals,
                "search",
                "search:q1",
                &ids(&["a", "b", "c"]),
                "hit-list body".into()
            ),
            "hit-list body",
            "no signal yet on the seeding call"
        );
        assert_eq!(
            apply_plateau_render(&mut signals, "search", "search:q2", &[], "body 2".into()),
            "body 2"
        );
        assert_eq!(
            apply_plateau_render(&mut signals, "search", "search:q3", &[], "body 3".into()),
            "body 3"
        );
        // Call 4: Streak fires here (K=3 consecutive zero-new calls) — this helper ignores
        // non-Plateau kinds, so the body must still pass through untouched.
        assert_eq!(
            apply_plateau_render(&mut signals, "search", "search:q4", &[], "body 4".into()),
            "body 4",
            "Streak kind must not alter the body (only Plateau is acted on here)"
        );
        // Call 5: the prior window has fully drained to all-zero and this call is zero-new too ->
        // Plateau fires with ReplaceWith. The fed-back body must be ONLY the marker.
        let rendered = apply_plateau_render(
            &mut signals,
            "search",
            "search:q5",
            &[],
            "body 5 (should be dropped)".into(),
        );
        assert!(
            rendered.starts_with("\n\n[retrieval:"),
            "rendered: {rendered}"
        );
        assert!(
            rendered.contains("gain has plateaued"),
            "rendered: {rendered}"
        );
        assert!(
            !rendered.contains("body 5"),
            "a drained plateau must NOT retain the redundant body: {rendered}"
        );
    }

    /// When the firing call still surfaces a little new ground, `OnlyNew` appends the marker to
    /// the existing body rather than replacing it. Same q1..q4 setup as above; q5 brings one
    /// genuinely new id (`d`) alongside an already-seen one (`a`).
    #[test]
    fn plateau_with_some_new_ids_appends_marker_to_body() {
        let mut signals = ReaderSignals::new();
        apply_plateau_render(
            &mut signals,
            "search",
            "search:q1",
            &ids(&["a", "b", "c"]),
            String::new(),
        );
        apply_plateau_render(&mut signals, "search", "search:q2", &[], String::new());
        apply_plateau_render(&mut signals, "search", "search:q3", &[], String::new());
        let _ = apply_plateau_render(&mut signals, "search", "search:q4", &[], String::new()); // streak claims this one
        let rendered = apply_plateau_render(
            &mut signals,
            "search",
            "search:q5",
            &ids(&["d", "a"]), // one genuinely new + one already-seen
            "genuinely new hit".to_string(),
        );
        assert!(
            rendered.starts_with("genuinely new hit"),
            "rendered: {rendered}"
        );
        assert!(
            rendered.contains("gain has plateaued"),
            "rendered: {rendered}"
        );
    }

    /// No signal fired (a productive run) leaves the body byte-identical.
    #[test]
    fn no_signal_leaves_body_unchanged() {
        let mut signals = ReaderSignals::new();
        let rendered = apply_plateau_render(
            &mut signals,
            "search",
            "search:q1",
            &ids(&["a"]),
            "unchanged".into(),
        );
        assert_eq!(rendered, "unchanged");
    }

    /// `ReaderSignals::disabled()` (the eval-side `dedup=false` default, spec §4.4) makes
    /// `apply_plateau_render` a pure passthrough: even a call sequence that WOULD drain a plateau
    /// under `new()` renders the body verbatim, AND — because `observe` is never invoked — the
    /// tracker's `seen` footprint stays at 0 the whole way through (a following call, if the run
    /// were ever switched to `dedup=true`, would still count every one of these ids as new).
    #[test]
    fn disabled_tracker_is_a_stateless_passthrough() {
        let mut signals = ReaderSignals::disabled();
        assert_eq!(signals.seen_count(), 0);
        // Same q1..q5 sequence as `drained_plateau_replaces_body_with_marker_only`, which fires
        // ReplaceWith on q5 under `new()`. Under `disabled()`, every call must render the body
        // verbatim — no marker, ever — and never touch `seen`.
        assert_eq!(
            apply_plateau_render(
                &mut signals,
                "search",
                "search:q1",
                &ids(&["a", "b", "c"]),
                "hit-list body".into()
            ),
            "hit-list body"
        );
        assert_eq!(
            signals.seen_count(),
            0,
            "a disabled tracker must not fold ids into `seen`"
        );
        for (key, body) in [
            ("search:q2", "body 2"),
            ("search:q3", "body 3"),
            ("search:q4", "body 4"),
        ] {
            assert_eq!(
                apply_plateau_render(&mut signals, "search", key, &[], body.into()),
                body,
                "disabled tracker must never alter the body"
            );
        }
        let rendered = apply_plateau_render(
            &mut signals,
            "search",
            "search:q5",
            &[],
            "body 5 (must survive)".into(),
        );
        assert_eq!(
            rendered, "body 5 (must survive)",
            "a disabled tracker must never replace the body with a marker, even on what would be \
             a drained plateau under new()"
        );
        assert_eq!(
            signals.seen_count(),
            0,
            "state (seen/window/streak/last_key) must be untouched across the whole sequence"
        );
    }

    /// Repeat and Streak kinds are NOT acted on here — even though they render `ReplaceWith`
    /// internally, `apply_plateau_render` must leave the body alone for those kinds (the agent
    /// loop owns them), only ever touching the body for `Plateau`.
    #[test]
    fn repeat_and_streak_kinds_are_ignored_body_untouched() {
        let mut signals = ReaderSignals::new();
        apply_plateau_render(
            &mut signals,
            "search",
            "same-key",
            &ids(&["a"]),
            String::new(),
        );
        // Identical key -> Repeat internally, but body must be untouched by this helper.
        let rendered = apply_plateau_render(
            &mut signals,
            "search",
            "same-key",
            &ids(&["a"]),
            "repeat body".into(),
        );
        assert_eq!(
            rendered, "repeat body",
            "Repeat kind must not alter the body here"
        );

        let mut signals2 = ReaderSignals::new();
        apply_plateau_render(&mut signals2, "search", "k0", &ids(&["a"]), String::new());
        let mut last = String::new();
        for i in 0..ReaderSignals::STREAK_K {
            last = apply_plateau_render(
                &mut signals2,
                "search",
                &format!("k{}", i + 1),
                &[],
                format!("streak body {i}"),
            );
        }
        assert_eq!(
            last,
            format!("streak body {}", ReaderSignals::STREAK_K - 1),
            "Streak kind must not alter the body here"
        );
    }
}

/// Run a BM25 search (optionally scoped by path glob / file_type); model-facing numbered text + titles.
///
/// Takes a borrowed `DocIndex` so the caller opens it once per question and reuses it (with its
/// cached reader) across every search/read in the episode, instead of reopening per tool call.
#[allow(clippy::too_many_arguments)]
pub fn run_search(
    idx: &DocIndex,
    glossa_dir: &std::path::Path,
    query: &str,
    limit: usize,
    glob: Option<&str>,
    file_type: Option<&str>,
    trace: &TraceLog,
    scope: Option<&str>,
) -> (String, Vec<String>) {
    // The eval harness has no error channel to the model — a tool result is one string — so a
    // broken store arrives here as its message text, exactly as before. The MCP surface is where
    // the `isError` flag matters.
    let worker = inline_refresher(idx, glossa_dir.parent().unwrap_or(glossa_dir));
    let refresher = glossa::retrieve::rerank::Refresher {
        worker: &worker,
        budget: glossa::index::worker::search_refresh_budget(),
    };
    let (out, hits) = glossa::tools::search(
        idx, glossa_dir, query, limit, glob, file_type, trace, scope, &refresher,
    );
    (out.text, hits.iter().map(|h| h.location.clone()).collect())
}

/// List documents matching a shell glob; one `path  (N chunks)` per line.
pub fn run_glob(idx: &DocIndex, pattern: &str, trace: &TraceLog) -> (String, Vec<String>) {
    let body = glossa::tools::glob(idx, pattern, trace).text;
    (body, Vec::new())
}

/// Parse the model's `n` argument: a JSON integer, or any string we strip to its digits
/// (e.g. "p.7" -> 7). None if no digits are present.
fn parse_n(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    let s: String = v.as_str()?.chars().filter(|c| c.is_ascii_digit()).collect();
    s.parse::<u64>().ok()
}

/// Read a chunk OR a reasoning node: full text + the chunk's images (for the vision model). `graph`
/// makes `read` omnivorous — a node id resolves to the node + its evidence chunks. `root` is the
/// corpus/notebook root (feature-gated: a doc-scoped notebook path is served from there).
/// When `page_image` is true (PDF only), returns a page raster instead of chunk text/embeds.
pub fn run_read(
    root: &std::path::Path,
    idx: &DocIndex,
    graph: Option<&glossa::graph::store::GraphStore>,
    path: &str,
    n: u64,
    page_image: bool,
    trace: &TraceLog,
) -> (String, Vec<glossa::read::DocImage>) {
    let out = glossa::tools::read(root, idx, graph, path, n, page_image, trace);
    (out.text, out.images)
}

/// Run a ripgrep-style exact/regex search over the extracted text; one line per match `path:#n: line`.
/// `root` is the corpus/notebook root (feature-gated: a doc-scoped notebook path is served from there).
pub fn run_grep(
    root: &std::path::Path,
    idx: &DocIndex,
    pattern: &str,
    opts: glossa::grep::GrepOpts,
    trace: &TraceLog,
) -> (String, Vec<String>) {
    // The same inline refresher `run_search` builds, for the same reason: a matched document whose
    // text has moved on disk is repaired before the answer reaches the model, rather than evaluated
    // against text that no longer exists.
    let worker = inline_refresher(idx, root);
    let refresher = glossa::retrieve::rerank::Refresher {
        worker: &worker,
        budget: glossa::index::worker::search_refresh_budget(),
    };
    (
        glossa::tools::grep(root, idx, pattern, &opts, trace, &refresher).text,
        Vec::new(),
    )
}

/// Dispatch a tool by name. Returns (result string for the model, ids surfaced for the
/// unproductive-streak novelty tracker, images from read). The ids are search hit locations for
/// `search`, and — for the graph tools (glossary/related/neighbors/reach/sql) —
/// `path#ord` read-anchor ids scraped from the rendered body via [`extract_node_ids`]; `read`
/// itself returns none here (its caller in `openai::execute_tool` uses the `path` arg instead).
/// `root` is the corpus/notebook root, threaded through to `read` for notebook-file serving.
pub fn exec(
    name: &str,
    args: &Value,
    root: &std::path::Path,
    idx: &DocIndex,
    graph: Option<&glossa::graph::store::GraphStore>,
    spec: &glossa::tools::ChainSpec,
    trace: &TraceLog,
) -> (String, Vec<String>, Vec<glossa::read::DocImage>) {
    // The raw_arguments fallback (TZ hands back a JSON *string* when the model's args didn't match
    // the tool schema, e.g. a float where an int was required) would make field lookups see empty
    // values. Parse it back to an object so path/n/query/… resolve.
    let parsed;
    let args = if let Some(s) = args.as_str() {
        parsed = serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}));
        &parsed
    } else {
        args
    };
    match name {
        "search" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let glob = args.get("glob").and_then(|v| v.as_str());
            let file_type = args.get("file_type").and_then(|v| v.as_str());
            let scope = args.get("scope").and_then(|v| v.as_str());
            // The agent index was opened from `root`; its `.glossa` dir carries any `[rerank]`
            // config (none by default -> plain BM25, identical to before).
            let glossa_dir = root.join(".glossa");
            // The depth MUST come from the same resolver the MCP server and the CLI use
            // (`mcp.rs`, `main.rs` — see `retrieve::config::search_limit_or_default`: "Every entry
            // point MUST go through this rather than keeping a fallback of its own"). This arm kept
            // its own fallback of 10 against production's 50, and because `retrieve_with` sizes the
            // rerank pool as `pool_size.max(limit)`, that was a five-times-smaller candidate set —
            // a different top, not merely fewer rows. Every FCR and retrieval@k number this harness
            // has produced was measured at that depth.
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or_else(|| glossa::retrieve::config::search_limit_or_default(&glossa_dir));
            let (body, titles) = run_search(
                idx,
                &glossa_dir,
                query,
                limit,
                glob,
                file_type,
                trace,
                scope,
            );
            (body, titles, Vec::new())
        }
        "glob" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let (body, titles) = run_glob(idx, pattern, trace);
            (body, titles, Vec::new())
        }
        "fd" => {
            // Deserialized into the SAME struct the MCP tool takes, so this surface cannot accept
            // a flag the server does not (or the reverse). `titles` is empty here exactly as it is
            // for `glob`; coverage comes from the trace's `paths`.
            //
            // A payload the struct refuses is an answer about the REQUEST, not a reason to run
            // the default query: defaulting would list the whole corpus and never say the
            // arguments were discarded. The MCP path rejects the same payload at deserialization.
            let body = match serde_json::from_value::<glossa::fdq::Flags>(args.clone()) {
                Ok(flags) => glossa::tools::fd(idx, &idx.roots, root, &flags, trace).text,
                Err(e) => format!("fd: cannot read these arguments: {e}"),
            };
            (body, Vec::new(), Vec::new())
        }
        "read" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let n = args.get("n").and_then(parse_n).unwrap_or(0);
            let page_image = args
                .get("page_image")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let (text, imgs) = run_read(root, idx, graph, path, n, page_image, trace);
            (text, Vec::new(), imgs)
        }
        "grep" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path_arg = args.get("path").and_then(|v| v.as_str()).map(String::from);
            let usize_arg = |k: &str| args.get(k).and_then(|v| v.as_u64()).map(|n| n as usize);
            let bool_arg = |k: &str| args.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
            let context = usize_arg("context");
            let opts = glossa::grep::GrepOpts {
                ignore_case: bool_arg("ignore_case"),
                fixed: bool_arg("fixed"),
                word: bool_arg("word"),
                // Explicit `glob` wins; otherwise `path` scopes the search to that one document.
                glob: args
                    .get("glob")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .or_else(|| path_arg.as_deref().map(glossa::grep::path_to_glob)),
                file_type: args
                    .get("file_type")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                // -A/-B override the shared -C on their respective side.
                before: usize_arg("before").or(context).unwrap_or(0),
                after: usize_arg("after").or(context).unwrap_or(0),
                only_matching: bool_arg("only_matching"),
                line_number: bool_arg("line_number"),
                count: bool_arg("count"),
                max_count: usize_arg("max_count"),
                multiline: bool_arg("multiline"),
                line_cap: None,
                path: path_arg,
                scope: args.get("scope").and_then(|v| v.as_str()).map(String::from),
            };
            let (body, titles) = run_grep(root, idx, pattern, opts.with_default_context(), trace);
            (body, titles, Vec::new())
        }
        "glossary" => {
            let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("");
            // Optional: the full question, so the composed neighbourhood ranks by its terms.
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            // Loose like the MCP surface: a JSON string or a bare number both work.
            let as_of: Option<String> = args.get("as_of").and_then(|v| {
                glossa::json_util::deserialize_opt_string_loose(v)
                    .ok()
                    .flatten()
            });
            let body = match graph {
                Some(g) => glossa::tools::glossary_with_query(
                    idx,
                    g,
                    name,
                    query,
                    spec,
                    trace,
                    as_of.as_deref(),
                    None,
                    None,
                ),
                None => "(graph unavailable)".to_string(),
            };
            let ids = extract_node_ids(&body);
            (body, ids, Vec::new())
        }
        "related" => {
            let node = args
                .get("node")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let n = args.get("n").and_then(parse_n);
            let as_of: Option<String> = args.get("as_of").and_then(|v| {
                glossa::json_util::deserialize_opt_string_loose(v)
                    .ok()
                    .flatten()
            });
            let body = match graph {
                Some(g) => glossa::tools::related(
                    idx,
                    g,
                    node,
                    path,
                    n,
                    trace,
                    as_of.as_deref(),
                    None,
                    None,
                ),
                None => "(graph unavailable)".to_string(),
            };
            let ids = extract_node_ids(&body);
            (body, ids, Vec::new())
        }
        "neighbors" => {
            let node = args
                .get("node")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let n = args.get("n").and_then(parse_n);
            // Loose like the MCP surface: a JSON array, a single string, or a comma-separated
            // string all resolve to the same Vec<String> (some models send `edge_types:"REFERENCES"`).
            let edge_types: Option<Vec<String>> = args.get("edge_types").and_then(|v| {
                glossa::json_util::deserialize_opt_vec_string_loose(v)
                    .ok()
                    .flatten()
            });
            let direction = args
                .get("direction")
                .and_then(|v| v.as_str())
                .unwrap_or("both");
            let as_of: Option<String> = args.get("as_of").and_then(|v| {
                glossa::json_util::deserialize_opt_string_loose(v)
                    .ok()
                    .flatten()
            });
            let body = match graph {
                Some(g) => glossa::tools::neighbors(
                    idx,
                    g,
                    node,
                    path,
                    n,
                    edge_types.as_deref(),
                    direction,
                    trace,
                    as_of.as_deref(),
                    None,
                    None,
                ),
                None => "(graph unavailable)".to_string(),
            };
            let ids = extract_node_ids(&body);
            (body, ids, Vec::new())
        }
        "reach" => {
            let from = args
                .get("from")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let from_path = args
                .get("from_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let from_n = args.get("from_n").and_then(parse_n);
            let relation = args
                .get("relation")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let to = args
                .get("to")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let to_path = args
                .get("to_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let to_n = args.get("to_n").and_then(parse_n);
            // Loose like from_n/to_n above: accepts a numeric string ("9") as well as an integer.
            let max_depth = args
                .get("max_depth")
                .and_then(parse_n)
                .map(|n| n as usize)
                .unwrap_or(6);
            let bridge = args.get("bridge").and_then(|v| v.as_bool()).unwrap_or(true);
            let body = match graph {
                Some(g) => {
                    let ont = glossa::graph::ontology::Ontology::load_or_default(root);
                    glossa::tools::reach(
                        idx, g, &ont, from, from_path, from_n, relation, to, to_path, to_n,
                        max_depth, bridge, trace, None,
                    )
                }
                None => "(graph unavailable)".to_string(),
            };
            let ids = extract_node_ids(&body);
            (body, ids, Vec::new())
        }
        "get_source_file" => {
            // Mirrors src/mcp.rs's `get_source_file` handler, minus the delivered file bytes:
            // eval has no ZeroClaw/ACP client downstream to receive `SourceFileOut::file`, so we
            // return only the model-facing provenance/error text (`SourceFileOut::text`) — that's
            // the same string the model would read off the real MCP tool result.
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let n = args.get("n").and_then(parse_n);
            let max_bytes = args
                .get("max_bytes")
                .and_then(parse_n)
                .unwrap_or(glossa::tools::DEFAULT_SOURCE_MAX_BYTES);
            let raw = args.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
            let out = glossa::tools::get_source_file(idx, graph, path, n, max_bytes, raw);
            (out.text, Vec::new(), Vec::new())
        }
        "graph_stats" => {
            let body = match graph {
                Some(g) => glossa::tools::graph_stats(g),
                None => "(graph unavailable)".to_string(),
            };
            (body, Vec::new(), Vec::new())
        }
        "get_ontology" => {
            // Mirrors src/mcp.rs's `get_ontology` handler: pretty-print the corpus ontology.
            let ont = glossa::graph::ontology::Ontology::load_or_default(root);
            (
                glossa::graph::ontology_export::export_pretty(&ont),
                Vec::new(),
                Vec::new(),
            )
        }
        "sql" => {
            // `sql` is inherently a string (mirrors the real MCP `GraphQueryArgs`); empty/absent
            // returns the schema instead of running a query.
            let sql = args.get("sql").and_then(|v| v.as_str()).unwrap_or("");
            let body = match graph {
                Some(g) => glossa::tools::sql(idx, g, sql, trace),
                None => "(graph unavailable)".to_string(),
            };
            let ids = extract_node_ids(&body);
            (body, ids, Vec::new())
        }
        "resolve" => {
            // entity resolution — a Reader tool, so present in EVERY profile; both answer_hotpot
            // and enrich can call it. Without this branch it fell through to "unknown tool".
            let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let body = match graph {
                Some(g) => match g.resolve(name) {
                    Ok(ids) => ids.join("\n"),
                    Err(e) => format!("resolve error: {e}"),
                },
                None => "(graph unavailable)".to_string(),
            };
            (body, Vec::new(), Vec::new())
        }
        "verify" => {
            // Answer-grounding gate (model-free): resolve chunk_paths -> score -> decide, via the
            // SAME `glossa::gate` core the MCP `verify` tool uses (`src/mcp.rs`), so eval runs and
            // the live server agree. Reuses the loose vec-of-string deser (mirrors `VerifyArgs`)
            // since some models send `chunk_paths` as a single string / comma-joined string.
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let chunk_paths: Vec<String> = args
                .get("chunk_paths")
                .and_then(|v| {
                    glossa::json_util::deserialize_opt_vec_string_loose(v)
                        .ok()
                        .flatten()
                })
                .unwrap_or_default();
            let glossa_dir = root.join(".glossa");
            let cfg = glossa::gate::VerifyConfig::resolve(&glossa_dir);
            let body = if !(cfg.enabled && cfg.is_calibrated()) {
                // Serving parity: an uncalibrated/disabled verify is withheld on the live server.
                glossa::gate::reader_uncalibrated_json().to_string()
            } else if chunk_paths.is_empty() {
                // Chunk-free mode parity: check the text's terms against the KB vocabulary
                // (did-you-mean), same as the MCP `verify` handler (src/mcp.rs).
                match glossa::graph::store::GraphStore::open(root) {
                    Ok(g) => match glossa::gate::question::check_question(&g, text) {
                        Ok(r) => serde_json::to_string(&r)
                            .unwrap_or_else(|e| format!("verify error: {e}")),
                        Err(e) => format!("verify error: {e}"),
                    },
                    Err(e) => format!("verify error: {e}"),
                }
            } else {
                match glossa::gate::verify_outcome(&glossa_dir, text, &chunk_paths) {
                    Ok((o, n)) => glossa::gate::reader_verify_json(&o, n).to_string(),
                    Err(e) => format!("verify error: {e}"),
                }
            };
            (body, Vec::new(), Vec::new())
        }
        other => (format!("unknown tool: {other}"), Vec::new(), Vec::new()),
    }
}

/// The default next-best-action: a plain nudge. Used when no text intent can be fanned out — the
/// model is told the repeat is a dead end and to switch tool or query.
pub fn repeat_nudge(name: &str, _args: &Value) -> String {
    // One definition, in core — shared with the MCP server so a repeat reads identically.
    glossa::tools::recovery::repeat_nudge(name)
}

/// Steer fed back when the reader has strung together `UNPRODUCTIVE_STREAK_K` calls that each
/// surfaced nothing NEW — even though the calls themselves varied (different tool, different
/// args). This is the over-search-spiral case `repeat_nudge`/`next_best_action` don't catch:
/// there's no identical repeat to dedup, just many different probes landing on the same already-seen
/// ground, headed for the round cap and a garbage final answer. Fires once per streak (the caller
/// resets its counter after using this), not on every call past the threshold.
pub fn unproductive_steer(name: &str) -> String {
    // One definition, in core — shared with the MCP server so a streak reads identically.
    glossa::tools::recovery::unproductive_steer(name)
}

/// Next-best-action on a stuck (repeated) call — thin wrapper over the shared core
/// [`glossa::tools::recovery::next_best_action`] so the eval reader sees the SAME fan-out a
/// governed MCP client does (spec: dedup unification). `root` is the agent index dir — its
/// `.glossa` supplies the fan-out search's `[rerank]` config (none by default -> plain BM25).
#[allow(clippy::too_many_arguments)]
pub fn next_best_action(
    name: &str,
    args: &Value,
    root: &std::path::Path,
    idx: &DocIndex,
    graph: Option<&glossa::graph::store::GraphStore>,
    spec: &glossa::tools::ChainSpec,
    trace: &TraceLog,
) -> String {
    match glossa::tools::recovery::repeated_term(name, args) {
        Some(term) => {
            let glossa_dir = root.join(".glossa");
            let worker = inline_refresher(idx, root);
            let refresher = glossa::retrieve::rerank::Refresher {
                worker: &worker,
                budget: glossa::index::worker::search_refresh_budget(),
            };
            glossa::tools::recovery::next_best_action(
                name,
                &term,
                idx,
                &glossa_dir,
                graph,
                spec,
                trace,
                &refresher,
            )
        }
        None => glossa::tools::recovery::repeat_nudge(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossa::index::store::DocIndex;
    use glossa::model::Chunk;
    use glossa::trace::TraceLog;
    use std::path::PathBuf;

    // `repeated_term`/`looks_empty` moved to `glossa::tools::recovery` (shared with the MCP server);
    // their unit tests live there now.

    #[test]
    fn read_accepts_integer_or_digit_string_and_returns_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("d.pdf"),
            "pdf".into(),
            "p.7".into(),
            "seventh page".into(),
        )])
        .unwrap();
        let trace = TraceLog::disabled();

        // integer n
        let out = exec(
            "read",
            &json!({"path": "d.pdf", "n": 7}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(out.contains("seventh"), "got: {out}");
        // stray string "p.7" -> digit-strip fallback -> 7
        let out2 = exec(
            "read",
            &json!({"path": "d.pdf", "n": "p.7"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(out2.contains("seventh"), "digit-strip fallback: {out2}");
    }

    /// The harness must resolve search depth the way the server does. It kept its own fallback of
    /// 10 while `mcp.rs` and `main.rs` both resolve `search_limit_or_default` (50 by default), and
    /// because `retrieve_with` sizes the rerank pool as `pool_size.max(limit)` that was a
    /// five-times-smaller candidate set, i.e. a different top rather than a shorter list. Every
    /// FCR and retrieval@k number this harness produced was measured at the wrong depth, and
    /// nothing could catch it: the two surfaces share no type, and the parity test covers names.
    ///
    /// 12 chunks, no `limit` argument, no `ontology.toml` — so the shared default (50) applies and
    /// all 12 must come back. At the old fallback exactly 10 did.
    #[test]
    fn search_without_an_explicit_limit_uses_the_same_depth_as_the_server() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let chunks: Vec<Chunk> = (1..=12)
            .map(|i| {
                Chunk::labelled(
                    PathBuf::from(format!("d{i}.md")),
                    "md".into(),
                    String::new(),
                    format!("needle chunk number {i}"),
                )
            })
            .collect();
        idx.write_chunks(&chunks).unwrap();
        let trace = TraceLog::disabled();

        let (body, _ids, _imgs) = exec(
            "search",
            &json!({"query": "needle"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        );

        let hits = (1..=12)
            .filter(|i| body.contains(&format!("d{i}.md")))
            .count();
        assert_eq!(
            hits, 12,
            "all 12 hits must come back at the shared default depth \
             (`search_limit_or_default` = 50); a fallback of its own caps this at 10.\nbody:\n{body}"
        );
    }

    /// `exec("verify", ...)` must have a real arm — not fall through to "unknown tool: verify".
    /// A bare tempdir has no ontology.toml, so `VerifyConfig::resolve` comes back
    /// disabled/uncalibrated by default; the arm withholds the diagnostic (serving parity)
    /// rather than erroring or mis-routing.
    #[test]
    fn verify_arm_dispatches() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let trace = TraceLog::disabled();
        let out = exec(
            "verify",
            &json!({"text": "x", "chunk_paths": []}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(!out.contains("unknown tool"), "got: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["reason_short"], "uncalibrated", "got: {out}");
    }

    /// Gate off (no `[verify]` enabled / no thresholds) → the arm returns the uncalibrated
    /// signal, mirroring the live server's withholding.
    #[test]
    fn verify_arm_uncalibrated_when_gate_off() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let trace = TraceLog::disabled();
        let out = exec(
            "verify",
            &json!({"text": "anything", "chunk_paths": []}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["reason_short"], "uncalibrated", "got: {out}");
    }

    #[test]
    fn grep_tool_finds_exact_token_via_exec() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // ord = seq now (no "p.N" parsing); a real PDF chunk carries no page label.
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("d.pdf"),
            "pdf".into(),
            String::new(),
            "parameter maxTsdr equals 3000".into(),
        )])
        .unwrap();
        let trace = TraceLog::disabled();
        let out = exec(
            "grep",
            &json!({"pattern": "maxTsdr"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(out.contains("maxTsdr"), "got: {out}");
        // 1st (and only) written chunk -> seq 1 -> ord 1. The read key is the block HEADING now
        // (`grep::render_grouped`), so it is a line of its own rather than a per-line prefix.
        assert!(
            out.lines().any(|l| l == "d.pdf#1"),
            "carries path#n read key: {out}"
        );
    }

    #[test]
    fn grep_path_arg_scopes_to_one_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("a.pdf"),
                "pdf".into(),
                "p.1".into(),
                "Density F24".into(),
            ),
            Chunk::labelled(
                PathBuf::from("b.pdf"),
                "pdf".into(),
                "p.1".into(),
                "Density F60".into(),
            ),
        ])
        .unwrap();
        let trace = TraceLog::disabled();
        let out = exec(
            "grep",
            &json!({"pattern": "Density", "path": "a.pdf#1"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(out.contains("a.pdf"), "scoped hit present: {out}");
        assert!(!out.contains("b.pdf"), "other document excluded: {out}");
    }

    #[test]
    fn fd_with_unreadable_arguments_says_so_instead_of_listing_everything() {
        // Defaulting a malformed payload would run the EMPTY query — every file and folder in the
        // corpus — and never say the arguments had been discarded. The MCP path rejects the same
        // payload at deserialization; this surface must not be more forgiving in the wrong
        // direction.
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("secret.pdf"),
            "pdf".into(),
            "p.1".into(),
            "body".into(),
        )])
        .unwrap();
        let trace = TraceLog::disabled();
        let out = exec(
            "fd",
            &json!({"pattern": {"re": "x"}}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            out.contains("cannot read these arguments"),
            "a refused payload must be named: {out}"
        );
        assert!(
            !out.contains("secret.pdf"),
            "and must NOT fall back to listing the corpus: {out}"
        );
    }
    #[test]
    fn glob_and_scoped_search_via_exec() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("TEMPLATE.pdf"),
                "pdf".into(),
                "p.1".into(),
                "hot swap".into(),
            ),
            Chunk::labelled(
                PathBuf::from("Other.pdf"),
                "pdf".into(),
                "p.1".into(),
                "hot swap".into(),
            ),
        ])
        .unwrap();
        let trace = TraceLog::disabled();
        let g = exec(
            "glob",
            &json!({"pattern": "*TEMPLATE*"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(g.contains("TEMPLATE") && !g.contains("Other"), "glob: {g}");
        let s = exec(
            "search",
            &json!({"query": "swap", "glob": "*TEMPLATE*"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            s.contains("TEMPLATE") && !s.contains("Other"),
            "scoped search: {s}"
        );
    }

    #[test]
    fn glossary_with_graph_and_without() {
        let dir = tempfile::tempdir().unwrap();
        // Write a small markdown file so the indexer has content to build a graph from.
        std::fs::write(dir.path().join("note.md"), "# Hello\n\nsome content\n").unwrap();
        glossa::index::store::index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        let trace = TraceLog::disabled();

        // Unknown name -> "(no matches)" when a real graph is present
        let result = exec(
            "glossary",
            &json!({"name": "zzz-nomatch"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert_eq!(result, "(no matches)", "expected no matches, got: {result}");

        // graph = None -> "(graph unavailable)" regardless of args
        let result_no_graph = exec(
            "glossary",
            &json!({"name": "zzz-nomatch"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert_eq!(result_no_graph, "(graph unavailable)");
    }

    /// Parity: MCP surface (tools::related directly) and eval surface (exec dispatch) must
    /// produce identical output for the same (idx, graph, path, n). Both call the shared fn.
    #[test]
    fn related_mcp_and_eval_parity() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("p.md"), "# Alpha\nintro\n## Beta\nbody\n").unwrap();
        glossa::index::store::index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        let trace = TraceLog::disabled();
        let path = "p.md".to_string(); // canonical key: corpus-root-relative

        // MCP path: call shared fn directly (same call as src/mcp.rs handler).
        let mcp_out = glossa::tools::related(
            &idx,
            &g,
            None,
            Some(&path),
            Some(1),
            &trace,
            None,
            None,
            None,
        );
        // Eval path: dispatch through exec().
        let eval_out = exec(
            "related",
            &json!({"path": path, "n": 1}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;

        assert_eq!(
            mcp_out, eval_out,
            "MCP and eval surfaces must render identically"
        );
        // This plain corpus has no reasoning graph, so there are no SIMILAR cross-links.
        assert_eq!(
            mcp_out, "(no related cases)",
            "generalization neighbors on a graph-less corpus: {mcp_out}"
        );
    }

    /// `get_source_file` was advertised in the generated TZ tool lists but had no `exec` arm
    /// (fell through to "unknown tool"). Confirm it now resolves a real corpus file and mirrors
    /// the MCP handler's model-facing provenance text.
    #[test]
    fn get_source_file_via_exec_delivers_provenance_text() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), b"hello source file").unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("note.txt"),
            "txt".into(),
            "1".into(),
            "hello source file".into(),
        )])
        .unwrap();
        let trace = TraceLog::disabled();

        let out = exec(
            "get_source_file",
            &json!({"path": "note.txt"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(out.contains("delivered whole file: note.txt"), "got: {out}");

        // Unknown path -> the same not-found provenance text `get_source_file` returns directly
        // (not "unknown tool: get_source_file", which is what the missing arm used to produce).
        let missing = exec(
            "get_source_file",
            &json!({"path": "does-not-exist.pdf"}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            !missing.starts_with("unknown tool"),
            "must dispatch, not fall through: {missing}"
        );
    }

    /// `.glossa/ontology.toml` enabling `[verify]` with calibrated thresholds — mirrors
    /// `src/mcp.rs`'s test helper of the same name, so `verify` resolves as available and its
    /// exec arm doesn't withhold on the uncalibrated path.
    fn write_verify_enabled_ontology(root: &std::path::Path) {
        let g = root.join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("ontology.toml"),
            "[verify]\nenabled = true\n[verify.threshold]\nsingle = 0.8\nmulti = 0.9\n",
        )
        .unwrap();
    }

    /// `get_ontology` was advertised in Task 3 as a Reader-tier agent-facing tool (the catalog
    /// entry in `glossa::tools::registry`) but `exec` had no arm for it — it fell through to
    /// "unknown tool: get_ontology". Confirm it now returns the same pretty-printed ontology
    /// JSON the MCP `get_ontology` handler returns.
    #[test]
    fn get_ontology_via_exec_returns_pretty_ontology() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let trace = TraceLog::disabled();

        let (body, ids, imgs) = exec(
            "get_ontology",
            &json!({}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        );
        assert!(ids.is_empty());
        assert!(imgs.is_empty());
        assert!(!body.starts_with("unknown tool"), "got: {body}");
        // export_pretty of the default ontology is valid, structured JSON.
        let v: serde_json::Value = serde_json::from_str(&body).expect("ontology is JSON");
        assert!(
            v.is_object() || v.is_array(),
            "ontology export is structured JSON, got: {body}"
        );
    }

    /// Executor-coverage guard: every Reader-tier tool `resolve_tools` advertises for a
    /// graph-on, verify-calibrated deployment (the same surface Task 3 wired the catalog for)
    /// must have a real `exec` arm. This is what would have caught the `get_ontology` gap
    /// before it shipped, and catches the next one the same way.
    #[test]
    fn every_reader_tool_has_an_exec_arm() {
        use glossa::tools::registry::resolve_tools;

        let dir = tempfile::tempdir().unwrap();
        write_verify_enabled_ontology(dir.path()); // so `verify` is in the set
        std::fs::write(dir.path().join("note.md"), "# Hello\n\nsome content\n").unwrap();
        glossa::index::store::index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        let spec = glossa::tools::ChainSpec::default();
        let trace = TraceLog::disabled();

        let ctx = crate::backend::openai::reader_tool_context(true, true, false);
        for t in resolve_tools(&ctx) {
            let (body, _ids, _imgs) = exec(
                t.name,
                &json!({}),
                dir.path(),
                &idx,
                Some(&g),
                &spec,
                &trace,
            );
            assert!(
                !body.starts_with("unknown tool:"),
                "no exec arm for advertised tool {}",
                t.name
            );
        }
    }

    fn prov() -> glossa::graph::store::Provenance {
        glossa::graph::store::Provenance {
            source_path: "p.md".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.8,
            created_at: 1,
        }
    }
    fn gnode(id: &str) -> glossa::graph::store::Node {
        glossa::graph::store::Node {
            id: id.into(),
            node_type: "Entity".into(),
            label: id.into(),
            aliases: Vec::new(),
            prov: prov(),
        }
    }
    fn gedge(from: &str, rel: &str, to: &str) -> glossa::graph::store::Edge {
        glossa::graph::store::Edge {
            from: from.into(),
            to: to.into(),
            edge_type: rel.into(),
            prov: prov(),
        }
    }

    /// Finding 2: `neighbors`' `edge_types` must accept a single string or a comma-separated
    /// string, not just a JSON array — some models send `edge_types:"CONSTRAINED_BY"`. Before the
    /// fix, `.as_array()` silently dropped that filter (both edge types would show up).
    #[test]
    fn neighbors_edge_types_accepts_single_string_and_csv() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        for id in ["a", "b", "c"] {
            g.put_node(&gnode(id)).unwrap();
        }
        g.put_edge(&gedge("a", "REFERENCES", "b")).unwrap();
        g.put_edge(&gedge("c", "CONSTRAINED_BY", "a")).unwrap();
        let trace = TraceLog::disabled();

        let array_form = exec(
            "neighbors",
            &json!({"node": "a", "edge_types": ["CONSTRAINED_BY"]}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            array_form.contains("CONSTRAINED_BY") && !array_form.contains("REFERENCES"),
            "got: {array_form}"
        );

        let single_string = exec(
            "neighbors",
            &json!({"node": "a", "edge_types": "CONSTRAINED_BY"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert_eq!(
            single_string, array_form,
            "single string must filter identically to array"
        );

        let csv_string = exec(
            "neighbors",
            &json!({"node": "a", "edge_types": "CONSTRAINED_BY, NOPE"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert_eq!(
            csv_string, array_form,
            "comma-separated string must filter identically"
        );
    }

    /// `sql` dispatch: empty `sql` returns the schema (mirrors the real MCP tool's
    /// "empty query returns the schema" contract); no graph falls back to the same
    /// "(graph unavailable)" text every other graph tool arm returns.
    #[test]
    fn graph_query_dispatch_empty_sql_returns_schema() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        let trace = TraceLog::disabled();

        let with_graph = exec(
            "sql",
            &json!({"sql": ""}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            !with_graph.is_empty(),
            "empty sql should return the schema help text"
        );
        assert!(with_graph.contains("sql"), "got: {with_graph}");

        let no_graph = exec(
            "sql",
            &json!({"sql": ""}),
            dir.path(),
            &idx,
            None,
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert_eq!(no_graph, "(graph unavailable)");
    }

    /// Finding 2: `reach`'s `max_depth` must accept a numeric string ("9"), not just a JSON
    /// integer. Build a chain longer than the default depth (6) so the test only passes when the
    /// string is actually parsed rather than silently falling back to the default.
    #[test]
    fn reach_max_depth_accepts_numeric_string() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        let ids = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7"]; // 7 hops, over the default cap of 6
        for id in ids {
            g.put_node(&gnode(id)).unwrap();
        }
        for w in ids.windows(2) {
            g.put_edge(&gedge(w[0], "REFERENCES", w[1])).unwrap();
        }
        let trace = TraceLog::disabled();

        // Default max_depth (6) is too shallow for a 7-hop chain.
        let default_depth = exec(
            "reach",
            &json!({"from": "n0", "to": "n7"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            default_depth.starts_with("no grounded path"),
            "expected default depth to be too shallow: {default_depth}"
        );

        // A numeric-string max_depth must be parsed (not dropped to the default 6).
        let string_depth = exec(
            "reach",
            &json!({"from": "n0", "to": "n7", "max_depth": "10"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(
            string_depth.contains("--REFERENCES-->"),
            "numeric-string max_depth must extend the search: {string_depth}"
        );
    }

    /// `tools_schema(true)`/`exec` parity guard (mirrors [[mcp-tool-add-rename-eval-sites]]):
    /// `reach` must dispatch to a real result, and the removed `path` name must fall through to
    /// "unknown tool" rather than silently misrouting.
    #[test]
    fn reach_dispatches_and_path_is_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = glossa::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&gnode("n0")).unwrap();
        g.put_node(&gnode("n1")).unwrap();
        g.put_edge(&gedge("n0", "REFERENCES", "n1")).unwrap();
        let trace = TraceLog::disabled();

        let reach_out = exec(
            "reach",
            &json!({"from": "n0", "to": "n1"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(reach_out.contains("--REFERENCES-->"), "got: {reach_out}");

        let path_out = exec(
            "path",
            &json!({"from": "n0", "to": "n1"}),
            dir.path(),
            &idx,
            Some(&g),
            &glossa::tools::ChainSpec::default(),
            &trace,
        )
        .0;
        assert!(path_out.starts_with("unknown tool"), "got: {path_out}");
    }
}
