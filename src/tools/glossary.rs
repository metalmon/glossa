//! The `glossary` tool: a concept resolved to reasoning nodes and their chains.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

/// Walk a reasoning node's full spine chain (e.g. Symptom → Cause → Resolution, or Task →
/// Resolution) by following outgoing edges whose type is one of `spine_rels`, transitively. Each
/// hop is one indented line `→ REL  [Type] label  — read <anchor>`; deeper hops indent further.
/// `seen` breaks cycles. SIMILAR/structural edges are intentionally skipped — they belong to
/// `related`, not the answer chain.
#[allow(clippy::too_many_arguments)]
fn chain_lines(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    id: &str,
    spec: &ChainSpec,
    depth: usize,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
    at: Option<&str>,
    stale: Option<&StaleChecker>,
) {
    // Bound the walk: without a cap, a densely-connected reasoning graph (many facts sharing
    // entities) lets a single glossary call render its whole connected component — hundreds of KB
    // that overflow the reader's context. A depth cap plus a total-line budget keep the chain
    // useful and small on any graph; sparse graphs (short chains) are unaffected.
    const MAX_CHAIN_DEPTH: usize = 5;
    const MAX_CHAIN_LINES: usize = 12;
    if depth >= MAX_CHAIN_DEPTH || out.len() >= MAX_CHAIN_LINES {
        return;
    }
    for e in g.outgoing(id).unwrap_or_default() {
        if out.len() >= MAX_CHAIN_LINES {
            return;
        }
        if !spec.spine_rels.iter().any(|r| r == &e.edge_type) {
            continue;
        }
        if !seen.insert(e.to.clone()) {
            continue;
        }
        if let Some(a) = at {
            if !g.visible_at(&e.to, a).unwrap_or(true) {
                continue;
            }
        }
        let Ok(Some(node)) = g.get_node(&e.to) else {
            continue;
        };
        let indent = "    ".repeat(depth + 1);
        out.push(format!(
            "{indent}→ {}  [{}]  {}{}{}",
            e.edge_type,
            node.node_type,
            node.label,
            meta_suffix(g, &node.id, stale),
            read_anchor(idx, g, &node.id),
        ));
        chain_lines(idx, g, &node.id, spec, depth + 1, seen, out, at, stale);
    }
}
/// Resolve a name/term to graph nodes and render each with its full reasoning chain.
/// Structural nodes (Section/Document) show their `(path#ord)` anchor. A reasoning node
/// (Symptom/Cause/Task/…) shows its `id [type] label` then, walked from it along the ontology's
/// spine relations, the whole chain to the Resolution — so ONE `glossary` call surfaces the
/// cause and the fix, each with a `read` anchor. SIMILAR/community links live in `related`.
/// Empty → `"(no matches)"`. `as_of` (when `Some`), normalized via `temporal::normalize_point`,
/// hides any resolved node (and any chain hop) outside its authored validity interval
/// (`GraphStore::visible_at`); a timeless node (no validity row) is always shown. `stale` (when
/// `Some`), flags any resolved node (or chain hop) whose source has drifted since grounding with
/// an inline `⚠ stale` marker — advisory only, never hides the node. `scope` (when `Some`), a bare
/// document path or glob, drops any resolved entry (and any composed candidate) whose owning
/// document ([`owning_doc`]) doesn't match; an unattributable entry is dropped too.
#[allow(clippy::too_many_arguments)]
/// Back-compat wrapper: `glossary` without a ranking query. Composed candidates fall back to
/// ranking by the entity name.
pub fn glossary(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    glossary_with_query(idx, g, name, None, spec, trace, as_of, stale, scope)
}
/// Look an entity up. `query` (when the caller has it — e.g. the full question) ranks the composed
/// neighbourhood by the question's own terms, not just the entity name; `None` ranks by the name.
#[allow(clippy::too_many_arguments)]
pub fn glossary_with_query(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    glossary_with_query_counted(idx, g, name, query, spec, trace, as_of, stale, scope).0
}
/// Same as [`glossary_with_query`], but also returns how many entity matches actually survived the
/// `as_of`/`scope` filtering and were rendered (the same `visible` set the body is built from) — the
/// CLI's `graph glossary` summary count needs THIS number, not an independent unfiltered `resolve()`
/// re-query, which would overstate the count whenever `--as-of`/`--scope` narrows what's shown.
#[allow(clippy::too_many_arguments)]
pub fn glossary_with_query_counted(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> (String, usize) {
    // Log the FULL rendered body (what the reader actually sees), not just an id count — otherwise a
    // trace is a black box and a mislabeled/mis-grounded chain terminal is invisible. Bodies are
    // already bounded by the entry/depth caps inside. Wrapper captures every return path of _inner.
    let (body, shown) = glossary_with_query_inner(idx, g, name, query, spec, as_of, stale, scope);
    trace.log(
        "glossary",
        json!({ "name": name, "query": query }),
        json!({ "body": body }),
    );
    (body, shown)
}
/// Returns `(rendered body, count of entity matches actually shown)` — the count is the same
/// `visible` set (post `as_of`/`scope` filtering) the body renders, never a wider or independent
/// query, so a caller's headline count can never drift from what's printed above it.
#[allow(clippy::too_many_arguments)]
fn glossary_with_query_inner(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> (String, usize) {
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return (format!("as_of error: {e}"), 0),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return (e, 0),
    };
    match g.resolve(name) {
        Ok(ids) => {
            if ids.is_empty() {
                return ("(no matches)".to_string(), 0);
            }
            // A very common entity can be an alias on many facts; rendering each fact's full spine
            // chain floods the reader's context (a hub entity ballooned to hundreds of lines). Cap
            // the number of entry facts we expand — `resolve` returns them best-first, so the head
            // is the most relevant — and note the remainder so the reader knows to narrow the query.
            const GLOSSARY_MAX_ENTRIES: usize = 6;
            let visible: Vec<&String> = ids
                .iter()
                .filter(|id| {
                    at.as_deref()
                        .is_none_or(|a| g.visible_at(id, a).unwrap_or(true))
                        && in_scope(scope_glob.as_ref(), owning_doc(g, id).as_deref())
                })
                .collect();
            let visible_len = visible.len();
            let truncated = visible_len.saturating_sub(GLOSSARY_MAX_ENTRIES);
            let mut lines: Vec<String> = visible
                .into_iter()
                .take(GLOSSARY_MAX_ENTRIES)
                .map(|id| match g.get_node(id) {
                    Ok(Some(node)) => {
                        let base = format!("{}  [{}]  {}", node.id, node.node_type, node.label);
                        match node_ref(&node) {
                            // Structural node (Section/Document): show its anchor. A common entity
                            // whose name exactly matches a section title short-circuits `resolve` to
                            // this stub alone (the exact-label fast path never reaches BM25), so ALSO
                            // surface the reasoning nodes grounded (MENTIONS) to this chunk —
                            // otherwise a lookup of e.g. "Sun" yields a bare pointer and no facts.
                            Some(r) => {
                                let stub =
                                    format!("{base}  —  {r}{}", meta_suffix(g, &node.id, stale));
                                let grounded: Vec<String> = g
                                    .incoming(&node.id)
                                    .unwrap_or_default()
                                    .into_iter()
                                    .filter(|e| e.edge_type == crate::graph::MENTIONS)
                                    .filter_map(|e| g.get_node(&e.from).ok().flatten())
                                    .filter(|n| node_ref(n).is_none()) // reasoning nodes only
                                    .take(8)
                                    .map(|n| {
                                        let line = format!(
                                            "{}  [{}]  {}{}",
                                            n.id,
                                            n.node_type,
                                            n.label,
                                            read_anchor(idx, g, &n.id)
                                        );
                                        // Expand this fact's reasoning chain inline (the same
                                        // rendering a direct node match gets), so the next fact in
                                        // a multi-hop path is visible in this one call — the reader
                                        // never has to pass a node id to neighbors/path.
                                        let mut seen = std::collections::HashSet::new();
                                        seen.insert(node.id.clone());
                                        seen.insert(n.id.clone());
                                        let mut chain = Vec::new();
                                        chain_lines(
                                            idx,
                                            g,
                                            &n.id,
                                            spec,
                                            0,
                                            &mut seen,
                                            &mut chain,
                                            at.as_deref(),
                                            stale,
                                        );
                                        if chain.is_empty() {
                                            line
                                        } else {
                                            format!("{line}\n{}", chain.join("\n"))
                                        }
                                    })
                                    .collect();
                                if grounded.is_empty() {
                                    stub
                                } else {
                                    format!("{stub}\n{}", grounded.join("\n"))
                                }
                            }
                            // reasoning node: append its spine chain (cause → resolution) inline
                            None => {
                                // The `— read` anchor (MENTIONS grounding) is the actionable source
                                // pointer. When it exists, drop the separate `@owner`: showing a
                                // second, possibly different document (the node's nominal owner vs
                                // the grounded doc — e.g. a component doc vs the standard it cites)
                                // made agents read the wrong one. Fall back to `@owner` only for an
                                // ungrounded node, where it is the only pointer to a document.
                                let anchor = read_anchor(idx, g, &node.id);
                                let owner =
                                    if node.prov.source_path.is_empty() || !anchor.is_empty() {
                                        String::new()
                                    } else {
                                        format!("  @{}", node.prov.source_path)
                                    };
                                let head = format!(
                                    "{base}{owner}{}{anchor}",
                                    meta_suffix(g, &node.id, stale)
                                );
                                let mut seen = std::collections::HashSet::new();
                                seen.insert(node.id.clone());
                                let mut chain = Vec::new();
                                chain_lines(
                                    idx,
                                    g,
                                    &node.id,
                                    spec,
                                    0,
                                    &mut seen,
                                    &mut chain,
                                    at.as_deref(),
                                    stale,
                                );
                                if chain.is_empty() {
                                    head
                                } else {
                                    format!("{head}\n{}", chain.join("\n"))
                                }
                            }
                        }
                    }
                    _ => id.clone(),
                })
                .collect();
            if lines.is_empty() {
                ("(no matches)".to_string(), 0)
            } else {
                if truncated > 0 {
                    lines.push(format!(
                        "… {truncated} more fact(s) name this entity — narrow the query or use reach/sql to pick the one you need."
                    ));
                }
                // Composed neighborhood via Personalized PageRank: seed a random walk with restart
                // from the question's lexical hits (resolve over the node index) plus this entity,
                // and surface the top non-structural nodes it reaches by CONNECTIVITY — the multi-hop
                // target the reader would otherwise walk to by hand. Ontology-blind (the walk reads
                // no edge/node types), so a terminal answer that shares no words with the question
                // still floats up, and hubs disperse without a df cap.
                if let Ok(cands) =
                    crate::graph::compose::compose_hybrid(g, name, query.unwrap_or(name), 20)
                {
                    let shown: std::collections::HashSet<&str> =
                        ids.iter().map(|s| s.as_str()).collect();
                    let extra: Vec<String> = cands
                        .iter()
                        .filter(|c| !shown.contains(c.id.as_str()))
                        .filter(|c| in_scope(scope_glob.as_ref(), owning_doc(g, &c.id).as_deref()))
                        .map(|c| {
                            // Show the node's ACTUAL type, whatever the ontology calls it — never a
                            // hardcoded "Fact".
                            let ty = g
                                .get_node(&c.id)
                                .ok()
                                .flatten()
                                .map(|n| n.node_type)
                                .unwrap_or_default();
                            format!(
                                "{}  [{ty}]  {}{}",
                                c.id,
                                c.label,
                                read_anchor(idx, g, &c.id)
                            )
                        })
                        .collect();
                    if !extra.is_empty() {
                        lines.push(
                            "— composed (reachable from here via the reasoning graph) —"
                                .to_string(),
                        );
                        lines.extend(extra);
                    }
                }
                (lines.join("\n"), visible_len)
            }
        }
        Err(e) => (format!("glossary error: {e}"), 0),
    }
}

// Every test here builds a real graph (nodes/edges via `GraphStore`) and asserts on its
// content, so the whole suite is gated with the graph feature rather than test-by-test.
#[cfg(all(test, feature = "graph"))]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;

    use crate::trace::TraceLog;

    use crate::graph::store::{GraphStore, Node, Provenance};
    use crate::tools::testdata::*;

    #[test]
    fn glossary_as_of_omits_node_outside_validity_window() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        // sym:loss is authored as valid only 2020-01-01 .. 2023-12-31.
        g.upsert_validity(
            "sym:loss",
            &crate::graph::store::NodeValidity {
                valid_from: Some(crate::graph::temporal::normalize_from("2020-01-01").unwrap()),
                valid_to: Some(crate::graph::temporal::normalize_to("2023-12-31").unwrap()),
                valid_from_raw: Some("2020-01-01".into()),
                valid_to_raw: Some("2023-12-31".into()),
            },
        )
        .unwrap();
        let t = TraceLog::disabled();
        // No as_of: node is visible as usual.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        assert!(out.contains("[Symptom]"), "{out}");
        // as_of after the validity window: the node is filtered out entirely.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            Some("2024-01-01"),
            None,
            None,
        );
        assert_eq!(out, "(no matches)", "{out}");
        // as_of inside the window: still visible.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            Some("2022-06-01"),
            None,
            None,
        );
        assert!(out.contains("[Symptom]"), "{out}");
    }
    #[test]
    fn glossary_renders_full_chain_in_one_call() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        // entry node + the whole chain to the resolution, surfaced by a SINGLE call
        assert!(
            out.contains("[Symptom]") && out.contains("Bus link dropout"),
            "{out}"
        );
        assert!(
            out.contains("→ CAUSED_BY")
                && out.contains("[Cause]")
                && out.contains("Low respTimeout"),
            "{out}"
        );
        assert!(
            out.contains("→ RESOLVED_BY")
                && out.contains("[Resolution]")
                && out.contains("Change respTimeout"),
            "{out}"
        );
        // SIMILAR is no longer part of glossary — it moved to related
        assert!(
            !out.contains("SIMILAR"),
            "glossary must not show SIMILAR: {out}"
        );
    }
    #[test]
    fn glossary_chain_is_ontology_driven() {
        // No spine relations configured → glossary shows only the node head, no chain.
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let empty = ChainSpec {
            spine_rels: Vec::new(),
        };
        let out = glossary(&i, &g, "Bus link dropout", &empty, &t, None, None, None);
        assert!(out.contains("[Symptom]"), "{out}");
        assert!(
            !out.contains("CAUSED_BY") && !out.contains("RESOLVED_BY"),
            "no spines → no chain: {out}"
        );
    }
    #[test]
    fn glossary_marks_stale_source() {
        // A grounded node whose stored file_sig no longer matches its source file (drifted
        // AFTER grounding) → glossary flags it inline with "⚠ stale". A node grounded against a
        // source that hasn't changed → no marker, even when the same StaleChecker is used.
        let (_d, i) = idx();
        let root = tempfile::tempdir().unwrap();
        let drifted_path = root.path().join("drifted.md");
        let fresh_path = root.path().join("fresh.md");
        std::fs::write(&drifted_path, b"v1").unwrap();
        std::fs::write(&fresh_path, b"unchanged").unwrap();
        let drifted_sig = crate::index::store::file_sig(&drifted_path).unwrap();
        let fresh_sig = crate::index::store::file_sig(&fresh_path).unwrap();

        let g = GraphStore::open(root.path()).unwrap();
        let mk_prov = |source_path: &str, sig| Provenance {
            source_path: source_path.into(),
            range: None,
            file_sig: Some(sig),
            origin: "agent".into(),
            confidence: 0.8,
            created_at: 1,
        };
        g.put_node(&Node {
            id: "sym:drift".into(),
            node_type: "Symptom".into(),
            label: "Drifted symptom".into(),
            aliases: Vec::new(),
            prov: mk_prov("drifted.md", drifted_sig),
        })
        .unwrap();
        g.put_node(&Node {
            id: "sym:fresh".into(),
            node_type: "Symptom".into(),
            label: "Fresh symptom".into(),
            aliases: Vec::new(),
            prov: mk_prov("fresh.md", fresh_sig),
        })
        .unwrap();

        // Drift drifted.md AFTER grounding; fresh.md is left untouched.
        std::fs::write(&drifted_path, b"v2-longer-content").unwrap();

        let t = TraceLog::disabled();
        let stale = StaleChecker::new(vec![crate::root::Root {
            label: String::new(),
            path: root.path().to_path_buf(),
        }]);

        let out = glossary(
            &i,
            &g,
            "Drifted symptom",
            &ChainSpec::default(),
            &t,
            None,
            Some(&stale),
            None,
        );
        assert!(out.contains("⚠ stale"), "expected stale marker: {out}");

        let out = glossary(
            &i,
            &g,
            "Fresh symptom",
            &ChainSpec::default(),
            &t,
            None,
            Some(&stale),
            None,
        );
        assert!(!out.contains("⚠ stale"), "unexpected stale marker: {out}");

        // No checker at all (as production callers that lack a root may pass) → no marker either.
        let out = glossary(
            &i,
            &g,
            "Drifted symptom",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            !out.contains("⚠ stale"),
            "stale check must be opt-in: {out}"
        );
    }
    #[test]
    fn glossary_resolves_alias_and_returns_sentinel_on_miss() {
        let (_dir, g) = graph_fixture();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();
        // "org:acme" is type Organization (unknown to node_ref) → falls back to raw id
        let result = glossary(
            &idx,
            &g,
            "ACME",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            result.contains("org:acme"),
            "expected node id in result, got: {result}"
        );
        assert_eq!(
            glossary(
                &idx,
                &g,
                "nonesuch",
                &ChainSpec::default(),
                &t,
                None,
                None,
                None
            ),
            "(no matches)"
        );
    }
    #[test]
    fn glossary_omits_similar_derived_meta_even_after_generalize() {
        // community/pagerank/degree are SIMILAR-derived — they belong to `related`, not glossary's
        // reasoning surface. glossary must NOT surface them even once node_meta is populated.
        let (_dir, g) = graph_fixture();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();

        let opts = crate::graph::generalize::apply::Opts::defaults(1);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();

        let after = glossary(
            &idx,
            &g,
            "ACME",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            after.contains("org:acme"),
            "still shows the node id: {after}"
        );
        assert!(
            !after.contains("comm ") && !after.contains(" pr ") && !after.contains(" deg "),
            "glossary must not surface SIMILAR-derived community/pagerank/degree: {after}"
        );
    }
    #[test]
    fn glossary_shows_reasoning_node_edges() {
        use crate::graph::store::{Edge, GraphStore, Node, Provenance};
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();
        let prov = || Provenance {
            source_path: "c.md".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 1.0,
            created_at: 1,
        };
        let node = |id: &str, ty: &str, label: &str| Node {
            id: id.into(),
            node_type: ty.into(),
            label: label.into(),
            aliases: vec![],
            prov: prov(),
        };
        g.put_node(&node("sym:loss", "Symptom", "Link dropout"))
            .unwrap();
        g.put_node(&node("cau:maxtsdr", "Cause", "Low respTimeout"))
            .unwrap();
        g.put_edge(&Edge {
            from: "sym:loss".into(),
            to: "cau:maxtsdr".into(),
            edge_type: "CAUSED_BY".into(),
            prov: prov(),
        })
        .unwrap();

        // glossary on the Symptom walks the spine and surfaces the connected Cause inline,
        // so the agent sees the causal chain without a separate call.
        let out = glossary(
            &idx,
            &g,
            "Link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        assert!(out.contains("sym:loss"), "shows the matched node id: {out}");
        assert!(
            out.contains("→ CAUSED_BY") && out.contains("[Cause]"),
            "walks the CAUSED_BY hop: {out}"
        );
        assert!(
            out.contains("Low respTimeout"),
            "shows the connected Cause label: {out}"
        );
    }

    // Structural chunk-navigation tests (NEXT/CHILD/PARENT/PREV/REFERENCES, node_meta on a
    // section) were removed when `related` became the generalization view (SIMILAR cross-links);
    // adjacent-chunk navigation now lives in `read`'s prev/next footer. The generalization
    // behavior is covered by `related_shows_similar_generalization_for_a_node_id` and the
    // MCP≡eval parity test in eval/src/backend/glossa_tools.rs.
    #[test]
    fn glossary_renders_section_nodes_as_path_ord() {
        use crate::index::store::index_dir;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("g.md"),
            b"# Intro\nhello\n## Details\nworld\n",
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        // "Intro" is a Section node; glossary should render it as "path#1 · Intro".
        let result = glossary(
            &idx,
            &g,
            "Intro",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(result.contains("#1"), "section rendered with ord: {result}");
        assert!(result.contains("Intro"), "section label present: {result}");

        assert_eq!(
            glossary(
                &idx,
                &g,
                "nonexistentzzz",
                &ChainSpec::default(),
                &t,
                None,
                None,
                None
            ),
            "(no matches)"
        );
    }
    #[test]
    fn glossary_surfaces_facts_grounded_to_a_matched_section() {
        use crate::index::store::index_dir;

        // A common entity ("Sun") whose name exactly matches a section title. `resolve`'s
        // exact-label fast path returns ONLY that Section stub (never reaching BM25), so the
        // reasoning facts grounded to that chunk would be hidden. glossary must surface them.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Sun\nThe Sun is a star.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        // The Section node id "Sun" resolves to (e.g. "g.md#1") — ground a reasoning fact to it.
        let sec_id = g.resolve("Sun").unwrap().into_iter().next().unwrap();
        g.put_node(&node(
            "fact:aristarchus",
            "Fact",
            "Heliocentrism was proposed as early as the 3rd century BC by Aristarchus",
        ))
        .unwrap();
        g.put_edge(&edge("fact:aristarchus", "MENTIONS", &sec_id))
            .unwrap();

        let out = glossary(&idx, &g, "Sun", &ChainSpec::default(), &t, None, None, None);
        assert!(
            out.contains("3rd century BC"),
            "fact grounded to the matched section must surface, not just the stub: {out}"
        );
    }
    #[test]
    fn glossary_expands_leads_to_of_section_grounded_facts() {
        use crate::index::store::index_dir;

        // A multi-hop answer lives one LEADS_TO away from an entity's own fact. When a common
        // entity name ("Sun") matches a Section, glossary surfaces the facts grounded to it — and
        // must ALSO expand their outgoing LEADS_TO one hop, so a weak reader sees the next fact in
        // its FIRST glossary call, without having to feed a node id to neighbors/path (which it
        // hallucinates). Same chain rendering the direct-node match already gets.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Sun\nThe Sun is a star.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        let sec_id = g.resolve("Sun").unwrap().into_iter().next().unwrap();
        // A fact grounded to the "Sun" section ...
        g.put_node(&node(
            "fact:sun-center",
            "Fact",
            "The Sun is the star at the center of the Solar System",
        ))
        .unwrap();
        g.put_edge(&edge("fact:sun-center", "MENTIONS", &sec_id))
            .unwrap();
        // ... that LEADS_TO the answer fact (owned by another document).
        g.put_node(&node(
            "fact:origin",
            "Fact",
            "Heliocentrism was proposed as early as the 3rd century BC by Aristarchus",
        ))
        .unwrap();
        g.put_edge(&edge("fact:sun-center", "LEADS_TO", "fact:origin"))
            .unwrap();

        // Real readers drive glossary with the ontology's spine (LEADS_TO here), not the empty
        // default — that is the spec under which the chain must expand.
        let spec = ChainSpec {
            spine_rels: vec!["LEADS_TO".to_string()],
        };
        let out = glossary(&idx, &g, "Sun", &spec, &t, None, None, None);
        assert!(
            out.contains("3rd century BC"),
            "glossary must expand the LEADS_TO neighbour of a section-grounded fact so the next \
             hop is visible in the first call, no node id needed: {out}"
        );
    }
    #[test]
    fn glossary_scope_narrows_grounded_entries_to_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        // Two facts sharing the exact same label — `resolve` returns both (label_norm match).
        g.put_node(&node("fact:a", "Fact", "Shared term")).unwrap();
        g.put_node(&node("fact:b", "Fact", "Shared term")).unwrap();
        g.put_edge(&edge("fact:a", "MENTIONS", "sec:docA")).unwrap();
        g.put_edge(&edge("fact:b", "MENTIONS", "sec:docB")).unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — both facts surface.
        let all = glossary(
            &idx,
            &g,
            "Shared term",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(all.contains("fact:a") && all.contains("fact:b"), "{all}");

        // scope=docA.md: only the docA-grounded fact surfaces.
        let scoped = glossary(
            &idx,
            &g,
            "Shared term",
            &ChainSpec::default(),
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("fact:a"), "{scoped}");
        assert!(!scoped.contains("fact:b"), "{scoped}");
    }
}
