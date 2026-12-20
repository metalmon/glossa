//! The `graph_stats`, node-inspection and `sql` tools: the graph described and queried.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

fn stats_example_line(
    g: &crate::graph::store::GraphStore,
    id: &str,
    meta: &crate::graph::store::NodeMeta,
) -> String {
    match g.get_node(id) {
        Ok(Some(n)) => {
            let pr = meta
                .pagerank
                .map(|p| format!("  · pr {p:.3}"))
                .unwrap_or_default();
            format!("  {}  [{}]  {}{}", n.id, n.node_type, n.label, pr)
        }
        _ => format!("  {id}"),
    }
}
/// Domain-independent breakdown of the graph: how many nodes of each `node_type`
/// and how many edges of each `edge_type` exist. Nothing here is hardcoded to a
/// domain — the type/relation names come from whatever ontology populated the
/// store (e.g. `nodes: Enum 8, Field 10, Section 40 | edges: CONSTRAINED_BY 8,
/// CONTAINS 40, MENTIONS 10`).
pub fn graph_type_counts(g: &crate::graph::store::GraphStore) -> String {
    use std::collections::BTreeMap;
    let mut node_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut edge_types: BTreeMap<String, usize> = BTreeMap::new();
    for n in g.all_nodes().unwrap_or_default() {
        *node_types.entry(n.node_type).or_default() += 1;
    }
    for e in g.all_edges().unwrap_or_default() {
        *edge_types.entry(e.edge_type).or_default() += 1;
    }
    let join = |m: &BTreeMap<String, usize>| {
        if m.is_empty() {
            "(none)".to_string()
        } else {
            m.iter()
                .map(|(k, v)| format!("{k} {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    format!(
        "by type — nodes: {} | edges: {}",
        join(&node_types),
        join(&edge_types)
    )
}
/// Universal "everything about one node" view: identity (`id`, `node_type`,
/// `label`, `aliases`) plus every OUTGOING and INCOMING edge with the other
/// endpoint's label. Fully domain-independent — used by `graph_stats(node=…)`.
pub fn node_inspect(g: &crate::graph::store::GraphStore, id: &str) -> String {
    let node = match g.get_node(id) {
        Ok(Some(n)) => n,
        Ok(None) => return format!("node {id}: not found"),
        Err(e) => return format!("node {id}: error: {e}"),
    };
    let label_of = |other: &str| match g.get_node(other) {
        Ok(Some(n)) => n.label,
        _ => "?".to_string(),
    };
    let aliases = if node.aliases.is_empty() {
        "—".to_string()
    } else {
        node.aliases.join(", ")
    };
    // Node ids are label-only, so always show the owner document — otherwise the
    // same field label across standards is indistinguishable in the head.
    let doc = if node.prov.source_path.is_empty() {
        "—"
    } else {
        node.prov.source_path.as_str()
    };
    let mut out = format!(
        "node {}\ntype: {}\ndoc: {}\nlabel: {}\naliases: {}",
        node.id, node.node_type, doc, node.label, aliases
    );
    let edges = g.all_edges().unwrap_or_default();
    let mut outgoing: Vec<String> = edges
        .iter()
        .filter(|e| e.from == node.id)
        .map(|e| format!("  -{}-> {} ({})", e.edge_type, e.to, label_of(&e.to)))
        .collect();
    let mut incoming: Vec<String> = edges
        .iter()
        .filter(|e| e.to == node.id)
        .map(|e| format!("  {} ({}) -{}->", e.from, label_of(&e.from), e.edge_type))
        .collect();
    outgoing.sort();
    incoming.sort();
    out.push_str(&format!("\noutgoing ({}):", outgoing.len()));
    out.push_str(&if outgoing.is_empty() {
        "\n  —".to_string()
    } else {
        format!("\n{}", outgoing.join("\n"))
    });
    out.push_str(&format!("\nincoming ({}):", incoming.len()));
    out.push_str(&if incoming.is_empty() {
        "\n  —".to_string()
    } else {
        format!("\n{}", incoming.join("\n"))
    });
    out
}
/// Graph node/edge counts and, when `node_meta` exists, a per-community overview with up to
/// [`COMMUNITY_TOP_LIMIT`] example nodes ranked by PageRank. Detail (type breakdown, per-community
/// examples) prints first; a trailing `cli_fmt::summary_string` block carries the headline counts
/// (`nodes`, `edges`, `communities`) last, per the CLI output contract.
pub fn graph_stats(g: &crate::graph::store::GraphStore) -> String {
    let nodes = g.node_count().unwrap_or(0);
    let edges = g.edge_count().unwrap_or(0);
    let mut out = graph_type_counts(g);
    // No top-level "communities: N" / "communities: (none)" headline here — that count lives
    // only in the trailing `cli_fmt::summary_string` block below. When there ARE communities,
    // the per-community breakdown (id, size, top examples) is genuine detail and stays; it just
    // no longer repeats the total that introduces it.
    let communities = if g.node_meta_count().unwrap_or(0) == 0 {
        0
    } else {
        let sizes = g.community_sizes().unwrap_or_default();
        for (comm, size) in &sizes {
            out.push_str(&format!("\n\ncomm {comm}  ({size} nodes)"));
            for (id, meta) in g
                .community_top_nodes(*comm, COMMUNITY_TOP_LIMIT)
                .unwrap_or_default()
            {
                out.push('\n');
                out.push_str(&stats_example_line(g, &id, &meta));
            }
        }
        sizes.len()
    };
    out.push('\n');
    out.push_str(&crate::cli_fmt::summary_string(&[
        ("nodes", nodes.to_string()),
        ("edges", edges.to_string()),
        ("communities", communities.to_string()),
    ]));
    out
}
/// Doc-scoped inventory for `graph_stats(doc=…)`: non-structural nodes owned by
/// `doc` (`source_path`) with all outgoing edges. Ontology-independent.
pub fn checklist_coverage_report(g: &crate::graph::store::GraphStore, doc: &str) -> String {
    match crate::graph::ops::doc_owned_inventory(g, doc) {
        Ok(Some(inv)) => {
            let mut lines = vec![format!("owned({doc}): {} nodes", inv.nodes.len())];
            for n in &inv.nodes {
                lines.push(format!("{}  [{}]  {}", n.id, n.node_type, n.label));
                for e in &n.outgoing {
                    lines.push(format!("  {} → {}", e.edge_type, e.to));
                }
            }
            lines.join("\n")
        }
        Ok(None) => format!("owned({doc}): (none)"),
        Err(e) => format!("owned({doc}): error: {e}"),
    }
}
/// Fuzzy read-only SQL query over the reasoning graph. Traces the call and delegates to
/// `crate::graph::query::run`, which handles empty queries (returns schema), fuzzy literal
/// resolution, and rendering.
pub fn sql(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    sql: &str,
    trace: &TraceLog,
) -> String {
    let body = crate::graph::query::run(g, idx, sql);
    trace.log("sql", json!({"sql": sql}), json!({"result": body}));
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;

    use crate::trace::TraceLog;

    // Only used by the two gated tests below (the smoke test uses the fully-qualified path).
    #[cfg(feature = "graph")]
    use crate::graph::store::GraphStore;
    use crate::tools::testdata::*;

    #[test]
    #[cfg(feature = "graph")]
    fn graph_stats_lists_communities_with_top_examples() {
        use crate::graph::store::NodeMeta;
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        for n in [
            node("sym:a", "Symptom", "Fieldbus loss"),
            node("sym:b", "Symptom", "Modbus timeout"),
        ] {
            g.put_node(&n).unwrap();
        }
        g.replace_node_meta(&[
            (
                "sym:a".into(),
                NodeMeta {
                    community: Some(0),
                    pagerank: Some(0.9),
                    degree: Some(2),
                },
            ),
            (
                "sym:b".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.5),
                    degree: Some(1),
                },
            ),
        ])
        .unwrap();
        let out = graph_stats(&g);
        assert!(
            out.contains("nodes: 2") && out.contains("communities: 2"),
            "{out}"
        );
        assert!(
            out.contains("comm 0  (1 nodes)") && out.contains("Fieldbus loss"),
            "{out}"
        );
        assert!(
            out.contains("comm 1  (1 nodes)") && out.contains("Modbus timeout"),
            "{out}"
        );
        // The "communities" headline count appears exactly once — in the trailing summary, not
        // duplicated as a top-of-output header above the per-community breakdown.
        assert_eq!(
            out.matches("communities:").count(),
            1,
            "communities count must appear exactly once (bottom summary only):\n{out}"
        );
    }
    #[test]
    #[cfg(feature = "graph")]
    fn graph_stats_without_meta_shows_none() {
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        g.put_node(&node("sym:x", "Symptom", "X")).unwrap();
        let out = graph_stats(&g);
        // No community metadata at all: the body has no communities section, just the trailing
        // summary carrying "communities: 0".
        assert!(
            out.contains("nodes: 1") && out.contains("communities: 0"),
            "{out}"
        );
        assert_eq!(
            out.matches("communities:").count(),
            1,
            "communities count must appear exactly once (bottom summary only):\n{out}"
        );
    }
    #[test]
    fn graph_query_wrapper_smoke_test() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();

        // Add a couple of nodes to the graph
        g.put_node(&node("n1", "Entity", "First")).unwrap();
        g.put_node(&node("n2", "Entity", "Second")).unwrap();

        let t = TraceLog::disabled();

        // Empty call should return schema (contains "nodes(")
        let result = sql(&idx, &g, "", &t);
        assert!(
            result.contains("nodes("),
            "empty query should return schema: {result}"
        );

        // Real query should return something
        let query = "SELECT id, label FROM nodes LIMIT 1";
        let result = sql(&idx, &g, query, &t);
        assert!(!result.is_empty(), "query should return results: {result}");
    }

    // ── `scope` doc-filter tests ────────────────────────────────────────────
}
