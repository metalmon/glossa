//! The `related`, `neighbors` and `reach` tools: moving through the graph.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

/// `as_of` (when `Some`), normalized via `temporal::normalize_point`, drops any SIMILAR/COMMUNITY
/// endpoint outside its authored validity interval (`GraphStore::visible_at`); a timeless node
/// (no validity row) is always shown. This filters the *surrounding* graph only — the anchor node
/// itself (resolved from `node`/`path`+`n`) is always looked up and its related nodes computed
/// regardless of the anchor's own validity window. `stale` (when `Some`) flags any drifted-source
/// endpoint with an inline `⚠ stale` marker. `scope` (when `Some`), a bare document path or glob,
/// drops any surrounding endpoint whose owning document ([`owning_doc`]) doesn't match — same
/// filtering-the-surrounding-graph-only rule as `as_of`; an unattributable endpoint is dropped too.
#[allow(clippy::too_many_arguments)]
pub fn related(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    let (id, note) = match resolve_node_ref(idx, g, node, path, n, None) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return format!("as_of error: {e}"),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let visible = |nid: &str| {
        at.as_deref()
            .is_none_or(|a| g.visible_at(nid, a).unwrap_or(true))
            && in_scope(scope_glob.as_ref(), owning_doc(g, nid).as_deref())
    };
    let mut seen = std::collections::HashSet::new();
    let mut lines = Vec::new();
    for e in g.outgoing(&id).unwrap_or_default() {
        if e.edge_type == "SIMILAR" && visible(&e.to) && seen.insert(e.to.clone()) {
            lines.push(format!(
                "SIMILAR  {}{}{}",
                endpoint_ref(idx, g, &e.to),
                meta_suffix(g, &e.to, stale),
                read_anchor(idx, g, &e.to)
            ));
        }
    }
    for e in g.incoming(&id).unwrap_or_default() {
        if e.edge_type == "SIMILAR" && visible(&e.from) && seen.insert(e.from.clone()) {
            lines.push(format!(
                "SIMILAR  {}{}{}",
                endpoint_ref(idx, g, &e.from),
                meta_suffix(g, &e.from, stale),
                read_anchor(idx, g, &e.from)
            ));
        }
    }
    if let Ok(Some(meta)) = g.node_meta(&id) {
        if let Some(comm) = meta.community {
            if let Ok(siblings) = g.community_siblings(comm, &id, COMMUNITY_TOP_LIMIT) {
                for (sib_id, _) in siblings {
                    if visible(&sib_id) && seen.insert(sib_id.clone()) {
                        lines.push(format!(
                            "COMMUNITY  {}{}{}",
                            endpoint_ref(idx, g, &sib_id),
                            meta_suffix(g, &sib_id, stale),
                            read_anchor(idx, g, &sib_id),
                        ));
                    }
                }
            }
        }
    }
    let body = if lines.is_empty() {
        "(no related cases)".to_string()
    } else {
        lines.join("\n")
    };
    let out = prepend_note(note, body);
    // Log the rendered body (what the reader sees), not just counts — see glossary wrapper.
    trace.log("related", json!({"id": id}), json!({ "body": out }));
    out
}
/// One structural-neighbor line: `<EDGE_TYPE> <arrow>  <endpoint><meta><read-anchor>`.
/// `forward=true` prints `->` (an outgoing edge), `false` prints `<-` (incoming).
#[allow(clippy::too_many_arguments)]
fn edge_line(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    edge_type: &str,
    forward: bool,
    endpoint_id: &str,
    stale: Option<&StaleChecker>,
) -> String {
    let arrow = if forward { "->" } else { "<-" };
    format!(
        "{:<16}{}  {}{}{}",
        edge_type,
        arrow,
        endpoint_ref(idx, g, endpoint_id),
        meta_suffix(g, endpoint_id, stale),
        read_anchor(idx, g, endpoint_id),
    )
}
/// Structural 1-hop neighbors: the node's actual typed edges (e.g. REFERENCES, CONSTRAINED_BY),
/// each with its real direction. `direction` filters to outgoing (`"out"`), incoming (`"in"`) or
/// both; `edge_types` (when set) keeps only those relation names. `as_of` (when `Some`),
/// normalized via `temporal::normalize_point`, drops any endpoint outside its authored validity
/// interval (`GraphStore::visible_at`); a timeless endpoint (no validity row) is always shown.
/// This filters the *surrounding* graph only — the anchor node itself (resolved from
/// `node`/`path`+`n`) is always looked up and its edges enumerated regardless of the anchor's own
/// validity window. `stale` (when `Some`) flags any drifted-source endpoint with an inline
/// `⚠ stale` marker. `scope` (when `Some`), a bare document path or glob, drops any surrounding
/// endpoint whose owning document ([`owning_doc`]) doesn't match — same filtering-the-surrounding-
/// graph-only rule as `as_of`; an unattributable endpoint is dropped too.
#[allow(clippy::too_many_arguments)]
pub fn neighbors(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    edge_types: Option<&[String]>,
    direction: &str,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    let (id, note) = match resolve_node_ref(idx, g, node, path, n, None) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return format!("as_of error: {e}"),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let visible = |nid: &str| {
        at.as_deref()
            .is_none_or(|a| g.visible_at(nid, a).unwrap_or(true))
            && in_scope(scope_glob.as_ref(), owning_doc(g, nid).as_deref())
    };
    let want = |et: &str| edge_types.is_none_or(|ts| ts.iter().any(|t| t == et));
    let mut lines = Vec::new();
    if direction != "in" {
        for e in g.outgoing(&id).unwrap_or_default() {
            if want(&e.edge_type) && visible(&e.to) {
                lines.push(edge_line(idx, g, &e.edge_type, true, &e.to, stale));
            }
        }
    }
    if direction != "out" {
        for e in g.incoming(&id).unwrap_or_default() {
            // A self-loop (from == id) is both outgoing and incoming; when the outgoing pass also
            // ran (direction "both") it was already printed, so don't emit it a second time.
            if e.from == id && direction != "in" {
                continue;
            }
            if want(&e.edge_type) && visible(&e.from) {
                lines.push(edge_line(idx, g, &e.edge_type, false, &e.from, stale));
            }
        }
    }
    let body = if lines.is_empty() {
        "(no structural edges)".to_string()
    } else {
        lines.join("\n")
    };
    let out = prepend_note(note, body);
    // Log the rendered body (what the reader sees), not just an edge count — see glossary wrapper.
    trace.log(
        "neighbors",
        json!({"id": id, "direction": direction}),
        json!({ "body": out }),
    );
    out
}
/// Default bridge budget when `bridge=true`: one cross-document hop covers almost all real
/// multi-hops; a bigger budget compounds fuzzy-match error, so it is not exposed as a caller knob
/// here — `bridge_budget >= 2` stays an explicit `traverse::reach` call, not the reader surface
/// (design spec §7.5).
const DEFAULT_REACH_BRIDGE_BUDGET: usize = 1;
/// The cross-document reasoning primitive (design spec §6): one traversal, two directions.
/// `to` omitted (all three `to_*` args empty) is **discovery/answering** — walk `relation` forward
/// from `from`, crossing document boundaries on shared salient mentions, and return every node it
/// reaches as a candidate answer; no answer is supplied by the caller. `to` given is
/// **verification** — does a grounded path from `from` to that specific candidate exist? Same BFS
/// engine (`crate::graph::traverse::reach`) both ways, `to` is simply optional.
///
/// `relation` fuzzy-matches an ontology edge type (`None` ⇒ all `chaining`-role relations,
/// undirected). `bridge` toggles the cross-document bridge: `false` ⇒ bridge_budget 0 (graph-only,
/// role-filtered, forward-first — no silent doc-crossing); `true` ⇒
/// [`DEFAULT_REACH_BRIDGE_BUDGET`]. `max_depth` is clamped to `[1, 12]`.
///
/// Render (spec §6/§7.5 transparency MUST): every discovered/verified path is a hop chain — the
/// `from` node's glossary-style handle, then one indented line per hop. An in-graph edge hop
/// renders with an arrow (`--REL-->` / `<--REL--`, the old `path` tool's convention); a
/// cross-document **bridge hop** renders as `↝ bridged on "<term>" (conf 0.NN)` so the reader
/// always sees WHERE and on what mention the reasoning crossed a document — never a silent jump.
/// Discovery with nothing found, or verify with no grounded path, returns a plain-English message
/// instead of an empty body. `scope` (when `Some`), a bare document path or glob: (1) narrows a
/// fuzzy NAME resolution of `from`/`to` to in-scope candidates ([`resolve_node_ref`]'s `scope`
/// param — an exact id or `path`+`n` ref is unaffected, it's already precise), and (2) drops any
/// discovered/verified hop-chain whose TERMINAL node's owning document ([`owning_doc`]) doesn't
/// match, before rendering — this reproduces `grep`'s doc-scoping for cross-document reasoning
/// without adding a per-hop gate (out of scope for this primitive; see module docs).
#[allow(clippy::too_many_arguments)]
pub fn reach(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    ont: &crate::graph::ontology::Ontology,
    from_node: Option<&str>,
    from_path: Option<&str>,
    from_n: Option<u64>,
    relation: Option<&str>,
    to_node: Option<&str>,
    to_path: Option<&str>,
    to_n: Option<u64>,
    max_depth: usize,
    bridge: bool,
    trace: &TraceLog,
    scope: Option<&str>,
) -> String {
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let (from, note_from) =
        match resolve_node_ref(idx, g, from_node, from_path, from_n, scope_glob.as_ref()) {
            Ok(x) => x,
            Err(m) => return format!("from: {m}"),
        };
    // `to` is optional: this is discovery mode only when the caller supplied no `to_*` ref at all.
    // Only attempt to resolve `to` when one was actually given, so a discovery call never sees a
    // spurious "to: ..." resolution error.
    let to_requested =
        to_node.is_some_and(|s| !s.trim().is_empty()) || (to_path.is_some() && to_n.is_some());
    let (to, note_to) = if to_requested {
        match resolve_node_ref(idx, g, to_node, to_path, to_n, scope_glob.as_ref()) {
            Ok((id, note)) => (Some(id), note),
            Err(m) => return format!("to: {m}"),
        }
    } else {
        (None, None)
    };
    let notes: Vec<String> = [note_from, note_to].into_iter().flatten().collect();
    let note = (!notes.is_empty()).then(|| notes.join("\n"));
    let depth = max_depth.clamp(1, 12);
    let budget = if bridge {
        DEFAULT_REACH_BRIDGE_BUDGET
    } else {
        0
    };

    let body = match crate::graph::traverse::reach(
        g,
        ont,
        &from,
        relation,
        to.as_deref(),
        depth,
        budget,
    ) {
        Ok(mut res) => {
            // Filter rendered terminal/bridge endpoints: drop any hop-chain whose last node isn't
            // in scope. Discovery mode drops out-of-scope targets; verify mode's single path (if
            // its terminal — the requested `to` — falls out of scope) empties `paths`, so
            // `render_reach_result` naturally reports "no grounded path" rather than showing it.
            if let Some(m) = scope_glob.as_ref() {
                res.paths.retain(|hops| {
                    hops.last()
                        .is_some_and(|h| in_scope(Some(m), owning_doc(g, &h.node).as_deref()))
                });
            }
            let rendered = render_reach_result(idx, g, &from, to.as_deref(), relation, depth, &res);
            // Log the rendered body (what the reader sees), not just counts — see glossary wrapper.
            trace.log(
                "reach",
                json!({"from": from, "to": to, "relation": relation, "bridge": bridge}),
                json!({ "body": rendered }),
            );
            rendered
        }
        Err(e) => format!("reach error: {e}"),
    };
    prepend_note(note, body)
}
/// One hop-chain of a [`reach`] result: the anchor node's handle, then one indented line per hop —
/// shared by discovery (one chain per discovered target) and verify (the single found path).
fn render_reach_chain(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    hops: &[crate::graph::traverse::Hop],
) -> String {
    use crate::graph::traverse::HopVia;
    let mut out = Vec::with_capacity(hops.len());
    for (i, h) in hops.iter().enumerate() {
        if i == 0 {
            out.push(format!(
                "{}{}",
                endpoint_ref(idx, g, &h.node),
                read_anchor(idx, g, &h.node)
            ));
            continue;
        }
        let arrow = match h.via.as_ref().expect("non-first reach hop has via") {
            HopVia::Edge {
                edge_type,
                forward: true,
            } => format!("--{edge_type}-->"),
            HopVia::Edge {
                edge_type,
                forward: false,
            } => format!("<--{edge_type}--"),
            HopVia::Bridge { term, confidence } => {
                format!("↝ bridged on \"{term}\" (conf {confidence:.2})")
            }
        };
        out.push(format!(
            "  {}  {}{}",
            arrow,
            endpoint_ref(idx, g, &h.node),
            read_anchor(idx, g, &h.node)
        ));
    }
    out.join("\n")
}
/// Render a [`crate::graph::traverse::ReachResult`]: verify-mode (`to = Some`) shows the single
/// grounding path, or a "no grounded path" message when none closes; discovery mode (`to = None`)
/// shows one hop chain per discovered target (blank-line separated), capped at
/// [`REACH_MAX_CHAINS`], or a "no reachable targets" message when the walk finds nothing.
///
/// Mirrors `glossary`'s `GLOSSARY_MAX_ENTRIES`: the same count, the same "… N more" shape, because
/// it is the same hazard — one graph tool filling a reader's whole context from a dense neighborhood.
const REACH_MAX_CHAINS: usize = 6;
fn render_reach_result(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    from: &str,
    to: Option<&str>,
    relation: Option<&str>,
    depth: usize,
    res: &crate::graph::traverse::ReachResult,
) -> String {
    match to {
        Some(target) => match res.paths.first() {
            Some(hops) => render_reach_chain(idx, g, hops),
            None => format!("no grounded path from {from} to {target} within depth {depth}"),
        },
        None => {
            if res.paths.is_empty() {
                format!(
                    "no reachable targets from {from} along {} within depth {depth}",
                    relation.unwrap_or("any chaining relation")
                )
            } else {
                // Capped like `glossary`'s entry list, and for the same reason: discovery with no
                // `relation` walks every chaining edge, the traversal budget alone is
                // `REACH_MAX_VISITED` (512) nodes, and an uncapped render is how a single graph
                // call once produced a 638 KB reply that overflowed the reader's context. The
                // marker names the overflow and what to do about it instead of hiding it.
                let mut chains: Vec<String> = res
                    .paths
                    .iter()
                    .take(REACH_MAX_CHAINS)
                    .map(|hops| render_reach_chain(idx, g, hops))
                    .collect();
                if let Some(extra) = res.paths.len().checked_sub(REACH_MAX_CHAINS) {
                    if extra > 0 {
                        chains.push(format!(
                            "… {extra} more target(s) — narrow this with `relation` (one ontology \
                             edge type) or a smaller `max_depth`."
                        ));
                    }
                }
                chains.join("\n\n")
            }
        }
    }
}

// Every test here builds a real graph (nodes/edges via `GraphStore`) and asserts on its
// content, so the whole suite is gated with the graph feature rather than test-by-test.
#[cfg(all(test, feature = "graph"))]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;

    use crate::trace::TraceLog;

    use crate::graph::ontology::Ontology;
    use crate::graph::store::GraphStore;
    use crate::tools::testdata::*;

    #[test]
    fn related_shows_similar_generalization_for_a_node_id() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        assert!(
            out.contains("SIMILAR")
                && out.contains("Update module firmware")
                && out.contains("Program the controller"),
            "{out}"
        );
        // it must NOT walk the causal spine — that is glossary's job
        assert!(
            !out.contains("CAUSED_BY") && !out.contains("[Resolution]"),
            "related is generalization only: {out}"
        );
    }
    #[test]
    fn related_shows_community_siblings_after_generalize() {
        let (_d, i) = idx();
        let (_gd, g) = two_component_reasoning_graph();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:a"), None, None, &t, None, None, None);
        assert!(
            out.contains("COMMUNITY"),
            "expected community siblings: {out}"
        );
        assert!(
            out.contains("cau:a") || out.contains("res:a"),
            "same-component siblings: {out}"
        );
        assert!(
            !out.contains("sym:b") && !out.contains("cau:b") && !out.contains("res:b"),
            "other component excluded: {out}"
        );
        assert!(!out.contains("sym:a  [Symptom]"), "self excluded: {out}");
    }
    #[test]
    fn related_dedups_similar_from_community_section() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let ont = Ontology::parse(REASONING_ONT).unwrap();
        let opts = crate::graph::generalize::apply::Opts::from_ontology(&ont, 100);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        assert!(
            out.contains("SIMILAR") && out.contains("Update module firmware"),
            "{out}"
        );
        let community_lines: Vec<_> = out.lines().filter(|l| l.starts_with("COMMUNITY")).collect();
        assert!(
            !community_lines
                .iter()
                .any(|l| l.contains("Update module firmware")
                    || l.contains("Program the controller")),
            "SIMILAR nodes must not repeat in COMMUNITY: {out}",
        );
    }
    #[test]
    fn related_community_sorted_by_pagerank() {
        use crate::graph::store::NodeMeta;
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        g.replace_node_meta(&[
            (
                "sym:loss".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.9),
                    degree: Some(3),
                },
            ),
            (
                "cau:tsdr".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.2),
                    degree: Some(1),
                },
            ),
            (
                "res:set".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.7),
                    degree: Some(2),
                },
            ),
            (
                "tsk:upd".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.5),
                    degree: Some(1),
                },
            ),
            (
                "tsk:prog".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.1),
                    degree: Some(1),
                },
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        let community_lines: Vec<_> = out.lines().filter(|l| l.starts_with("COMMUNITY")).collect();
        assert_eq!(
            community_lines.len(),
            2,
            "limit excludes SIMILAR dupes, top-2 by pr after SIMILAR taken: {out}"
        );
        assert!(
            community_lines[0].contains("res:set"),
            "highest pr sibling first: {out}"
        );
        assert!(
            community_lines[1].contains("cau:tsdr"),
            "second by pr: {out}"
        );
    }
    #[test]
    fn neighbors_lists_typed_edges_with_direction_and_filter() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        for id in ["a", "b", "c"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        g.put_edge(&edge("a", "REFERENCES", "b")).unwrap();
        g.put_edge(&edge("c", "CONSTRAINED_BY", "a")).unwrap();

        let both = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(both.contains("REFERENCES") && both.contains("->"));
        assert!(both.contains("CONSTRAINED_BY") && both.contains("<-"));

        let out = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "out",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(out.contains("REFERENCES") && !out.contains("CONSTRAINED_BY"));

        let filtered = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            Some(&["CONSTRAINED_BY".to_string()]),
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(filtered.contains("CONSTRAINED_BY") && !filtered.contains("REFERENCES"));

        let empty = neighbors(
            &idx,
            &g,
            Some("b"),
            None,
            None,
            Some(&["NOPE".to_string()]),
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(empty, "(no structural edges)");
    }
    #[test]
    fn neighbors_both_dedups_self_loop() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("a", "Entity", "a")).unwrap();
        // A self-loop is both an outgoing and an incoming edge of `a`.
        g.put_edge(&edge("a", "LINKS", "a")).unwrap();

        // `both` must not print the self-loop twice.
        let both = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(
            both.matches("LINKS").count(),
            1,
            "self-loop rendered twice: {both}"
        );

        // Direction-scoped views still show it once, with the matching arrow.
        let out = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "out",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(out.matches("LINKS").count(), 1);
        assert!(out.contains("->"));
        let inc = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "in",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(inc.matches("LINKS").count(), 1);
        assert!(inc.contains("<-"));
    }
    /// Discovery with no `relation` now answers, so its render needs the same flood guard
    /// `glossary` has: at most [`REACH_MAX_CHAINS`] chains, then a marker that says how many were
    /// left out and how to narrow it.
    #[test]
    fn reach_tool_discovery_caps_chains_and_says_how_many_more() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let ont = crate::graph::ontology::Ontology::default();
        g.put_node(&node("hub", "Entity", "hub")).unwrap();
        let spokes = REACH_MAX_CHAINS + 3;
        for i in 0..spokes {
            let id = format!("s{i}");
            g.put_node(&node(&id, "Entity", &id)).unwrap();
            g.put_edge(&edge("hub", "LEADS_TO", &id)).unwrap();
        }

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("hub"), // from_node
            None,        // from_path
            None,        // from_n
            None,        // relation — OMITTED, the documented default
            None,        // to_node — omitted, so this is discovery
            None,        // to_path
            None,        // to_n
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            !out.starts_with("no reachable targets"),
            "the default call must answer: {out}"
        );
        assert_eq!(
            out.matches("--LEADS_TO-->").count(),
            REACH_MAX_CHAINS,
            "capped at REACH_MAX_CHAINS chains: {out}"
        );
        assert!(
            out.contains(&format!("… {} more target(s)", spokes - REACH_MAX_CHAINS)),
            "names the overflow: {out}"
        );
    }
    #[test]
    fn reach_tool_renders_chain_with_arrows_and_no_path_message() {
        // `reach(relation=None, bridge=false)` reproduces the old `path` tool's rendering exactly
        // (spec §6: `path` is a strict subset of `reach`).
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let ont = crate::graph::ontology::Ontology::default();
        for id in ["a", "b", "c", "d", "e"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        // "e" is left isolated (no edges) — the "no path" case needs a real but unreachable node.
        g.put_edge(&edge("a", "REFERENCES", "b")).unwrap();
        g.put_edge(&edge("b", "REFERENCES", "c")).unwrap();
        // Edge points d->c; reaching d from c means traversing it against its stored
        // direction, so this hop must render as a reverse arrow (`<--...--`).
        g.put_edge(&edge("d", "CONSTRAINED_BY", "c")).unwrap();

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("c"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(out.contains("--REFERENCES-->"), "got: {out}");
        // first line is the `from` node, no arrow prefix
        assert!(out.lines().next().unwrap().contains("a"), "got: {out}");

        let reverse = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("d"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            reverse.contains("<--CONSTRAINED_BY--"),
            "expected a reverse-direction hop: {reverse}"
        );

        let none = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("e"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(none.starts_with("no grounded path"), "got: {none}");

        // max_depth is clamped to [1,12]; 999 must not panic and still finds it.
        let clamped = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("c"),
            None,
            None,
            999,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(clamped.contains("--REFERENCES-->"));
    }
    #[test]
    fn reach_tool_discovery_bridges_and_renders_target_handle_with_bridge_hop() {
        // docA fact mentions salient term "Xanthium" and dead-ends in-doc (only a grounding edge);
        // docB has a same-mention node with a chaining REL edge to the answer. `bridge=true` must
        // discover it across docs; the render must show the bridge hop with its term + confidence
        // AND the discovered target as a glossary-style handle. `bridge=false` must not cross.
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();
        reach_dnode(&g, "A_fact", "Xanthium", "docA.md");
        reach_dnode(&g, "A_ent", "Local note", "docA.md");
        g.put_edge(&edge("A_fact", "MENTIONS", "A_ent")).unwrap(); // grounding, not a chain hop
        reach_dnode(&g, "B_T", "Xanthium", "docB.md");
        reach_dnode(&g, "Target", "The Answer", "docB.md");
        g.put_edge(&edge("B_T", "REL", "Target")).unwrap();
        reach_fillers(&g, 25);

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            None,
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            out.contains("Target"),
            "expected the discovered target handle, got: {out}"
        );
        assert!(
            out.contains("[Entity]"),
            "expected a glossary-style handle, got: {out}"
        );
        assert!(
            out.contains("↝ bridged on \"Xanthium\""),
            "expected an explicit bridge hop naming its term, got: {out}"
        );
        assert!(
            out.contains("conf 0."),
            "expected a bridge confidence value, got: {out}"
        );

        let no_bridge = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            None,
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            !no_bridge.contains("Target"),
            "bridge=false must not discover a cross-doc target, got: {no_bridge}"
        );
        assert!(
            no_bridge.starts_with("no reachable targets"),
            "expected a clear no-targets message, got: {no_bridge}"
        );
    }
    #[test]
    fn reach_tool_verify_mode_returns_path_or_no_grounded_path() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();
        reach_dnode(&g, "A_fact", "Xanthium", "docA.md");
        reach_dnode(&g, "B_T", "Xanthium", "docB.md");
        reach_dnode(&g, "Target", "The Answer", "docB.md");
        g.put_edge(&edge("B_T", "REL", "Target")).unwrap();
        // Only co-mentioned via a different, unrelated term — never chaining-connected.
        reach_dnode(&g, "Distractor", "Unrelated", "docC.md");
        reach_fillers(&g, 25);

        // A grounded candidate: reach discovers and returns the bridged path.
        let hit = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            Some("Target"),
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(hit.contains("Target"), "got: {hit}");
        assert!(
            hit.contains("↝ bridged on"),
            "verify path should show the bridge hop, got: {hit}"
        );

        // A candidate with no chaining path to it — no grounded path, not a silent empty body.
        let miss = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            Some("Distractor"),
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            miss.starts_with("no grounded path"),
            "expected a clear no-grounded-path message, got: {miss}"
        );
    }
    #[test]
    fn neighbors_scope_narrows_to_owning_document_and_glob_and_unattributable() {
        // Two synthetic documents; a shared "root" entity with a structural edge to one endpoint
        // grounded (via MENTIONS) in each document, plus one endpoint with NO owning document.
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        g.put_node(&node("ent:root", "Entity", "Root")).unwrap();
        g.put_node(&node("ent:in_a", "Entity", "In docA")).unwrap();
        g.put_node(&node("ent:in_b", "Entity", "In docB")).unwrap();
        g.put_node(&node("ent:none", "Entity", "Ungrounded"))
            .unwrap();
        g.put_edge(&edge("ent:in_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("ent:in_b", "MENTIONS", "sec:docB"))
            .unwrap();
        // ent:none has no MENTIONS edge at all — unattributable.
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:in_a"))
            .unwrap();
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:in_b"))
            .unwrap();
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:none"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — every endpoint shows.
        let all = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            None,
        );
        assert!(
            all.contains("ent:in_a") && all.contains("ent:in_b") && all.contains("ent:none"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned endpoint remains.
        let scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("ent:in_a"), "{scoped}");
        assert!(!scoped.contains("ent:in_b"), "{scoped}");
        assert!(
            !scoped.contains("ent:none"),
            "unattributable endpoint must be excluded once scope is set: {scoped}"
        );

        // Glob: "doc*" matches both documents — the unattributable endpoint stays excluded.
        let glob_scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("doc*"),
        );
        assert!(
            glob_scoped.contains("ent:in_a") && glob_scoped.contains("ent:in_b"),
            "{glob_scoped}"
        );
        assert!(!glob_scoped.contains("ent:none"), "{glob_scoped}");

        // Non-matching glob: nothing survives.
        let none_scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("nomatch*"),
        );
        assert_eq!(none_scoped, "(no structural edges)", "{none_scoped}");
    }
    #[test]
    fn related_scope_narrows_to_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        g.put_node(&node("ent:root", "Entity", "Root")).unwrap();
        g.put_node(&node("ent:in_a", "Entity", "In docA")).unwrap();
        g.put_node(&node("ent:in_b", "Entity", "In docB")).unwrap();
        g.put_edge(&edge("ent:in_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("ent:in_b", "MENTIONS", "sec:docB"))
            .unwrap();
        g.put_edge(&edge("ent:root", "SIMILAR", "ent:in_a"))
            .unwrap();
        g.put_edge(&edge("ent:root", "SIMILAR", "ent:in_b"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline.
        let all = related(&idx, &g, Some("ent:root"), None, None, &t, None, None, None);
        assert!(
            all.contains("ent:in_a") && all.contains("ent:in_b"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned SIMILAR case remains.
        let scoped = related(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("ent:in_a"), "{scoped}");
        assert!(!scoped.contains("ent:in_b"), "{scoped}");
    }
    #[test]
    fn reach_scope_filters_discovered_targets_by_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        for id in ["reach_start", "reach_target_a", "reach_target_b"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        g.put_edge(&edge("reach_target_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("reach_target_b", "MENTIONS", "sec:docB"))
            .unwrap();
        g.put_edge(&edge("reach_start", "REFERENCES", "reach_target_a"))
            .unwrap();
        g.put_edge(&edge("reach_start", "REFERENCES", "reach_target_b"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — discovery finds both targets. Discovery mode only
        // records a target when `relation` is explicit (`traverse::reach`'s undirected
        // `relation=None` connectivity mode records no targets at all), so pass one here.
        let all = reach(
            &idx,
            &g,
            &ont,
            Some("reach_start"),
            None,
            None,
            Some("REFERENCES"),
            None,
            None,
            None,
            6,
            false,
            &t,
            None,
        );
        assert!(
            all.contains("reach_target_a") && all.contains("reach_target_b"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned target chain survives.
        let scoped = reach(
            &idx,
            &g,
            &ont,
            Some("reach_start"),
            None,
            None,
            Some("REFERENCES"),
            None,
            None,
            None,
            6,
            false,
            &t,
            Some("docA.md"),
        );
        assert!(scoped.contains("reach_target_a"), "{scoped}");
        assert!(!scoped.contains("reach_target_b"), "{scoped}");
    }

    // ── node_ref / MENTIONS-expansion (ord-single-key) tests ───────────────
}
