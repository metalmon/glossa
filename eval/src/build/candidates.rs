//! `kbx build` stage 2 — mechanical cross-document candidate GROUPING (Task 6, entity-group
//! redesign).
//!
//! Purely mechanical: no model calls, no judgment. Groups non-structural graph nodes by shared
//! NORMALIZED ALIAS ONLY (per spec — alias-only is validated as sufficient on the pilot
//! reference; `apply_upsert` already globally dedups nodes by normalized (label, node_type) at
//! write time, so folding the label into this key would only additionally catch accidental
//! cross-node-TYPE label collisions, widening the candidate set beyond the validated scope) and
//! keeps only entities whose nodes are grounded (over ALL their `MENTIONS` edges — see
//! [`grounding_docs`], and note that the same global dedup named above is exactly why one node
//! can carry mentions in several documents) in ≥2 DISTINCT documents — a same-doc match is not a
//! cross-doc candidate.
//!
//! Unlike the retired pairwise design (which exploded each such entity into C(n,2) cross-doc node
//! PAIRS for a separate model call each), this stage emits ONE GROUP per cross-doc entity holding
//! every one of its member node ids. The judge (stage 3, `judge::judge_group`) then makes a single
//! model call per group, passing it every member fact at once and letting the model return an
//! arbitrary set of directed links among them — no frequency cap is needed here to bound
//! combinatorial cost, since there's no pairwise explosion left to bound; the model itself is
//! trusted to resolve a generic, many-document entity to "no links" (see `bridge.md`). A group's
//! own SIZE (fact count fed to one model call) is instead bounded downstream by
//! `--bridge-max-facts`, a prompt-fit guard, not a recall guard.

use anyhow::Result;
use glossa::graph::store::{normalize_label, GraphStore};
use glossa::graph::{MENTIONS, STRUCTURAL_NODES};
use std::collections::{BTreeMap, BTreeSet};

/// A mechanically-proposed cross-document candidate GROUP: every node id sharing a normalized
/// alias/label, grounded across ≥2 distinct documents. `entity` is the normalized shared key;
/// `members` is deduped and in deterministic (sorted) order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateGroup {
    pub entity: String,
    pub members: Vec<String>,
}

/// EVERY document a node is grounded in: the path part (before `#`) of each of its `MENTIONS`
/// edge targets. Empty when the node has no `MENTIONS` edge — an ungrounded node can't anchor a
/// cross-doc candidate.
///
/// One node routinely has mentions in SEVERAL documents, so taking only the first edge loses
/// documents. `apply_upsert` merges nodes by normalized (label, node_type) — within the write
/// batch and then against the persistent graph via `find_by_label_type`, which is keyed on
/// `(label_norm, node_type)` with no document scoping at all — while `extract_doc` runs once per
/// document. So the same label harvested from documents A and B is ONE node carrying two
/// `MENTIONS` edges (both survive: the edges primary key is `(efrom, edge_type, eto)` and the
/// targets differ). Reducing that node to one arbitrary document, as this used to, hid a group's
/// real cross-document span and dropped it at the `< 2` test below.
///
/// That merge is NOT a defect to be undone. It is the graph's other way of saying "one entity,
/// two documents" — by node IDENTITY rather than by an edge. Note what it does and does not buy:
/// the fact is in the graph, but there is no edge, so there is no edge TYPE and no model
/// judgment, and such a relation can never be shown as a reasoned link between A and B. That is
/// a product question about what the link graph is for, not a licence to change the dedup here.
fn grounding_docs(g: &GraphStore, node_id: &str) -> Result<BTreeSet<String>> {
    Ok(g.outgoing(node_id)?
        .iter()
        .filter(|e| e.edge_type == MENTIONS)
        .map(|e| super::mention_doc(&e.to))
        .collect())
}

/// Mechanically group non-structural nodes by shared normalized ALIAS (label is intentionally
/// excluded from the key — see module docs), keeping only entities whose nodes span ≥2 distinct
/// grounding documents, and emit one `CandidateGroup` per such entity holding every member node id
/// (deduped, deterministic order). No frequency cap: an entity spanning many documents still
/// yields exactly one group and one model call — the group judge decides what (if anything) links,
/// so there is no C(n,2) explosion left to bound here.
pub fn candidate_groups(g: &GraphStore) -> Result<Vec<CandidateGroup>> {
    // key -> node_id -> its grounding documents. Nested BTrees so both the emission order and the
    // member order are deterministic regardless of sqlite row order, and so a node reached twice
    // (two aliases normalizing alike) dedups without a separate pass.
    let mut by_key: BTreeMap<String, BTreeMap<String, BTreeSet<String>>> = BTreeMap::new();

    for node in g.all_nodes()? {
        if STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
            continue;
        }
        let docs = grounding_docs(g, &node.id)?;
        if docs.is_empty() {
            continue;
        }
        for alias in &node.aliases {
            by_key
                .entry(normalize_label(alias))
                .or_default()
                .entry(node.id.clone())
                .or_default()
                .extend(docs.iter().cloned());
        }
    }

    let mut out = Vec::new();
    for (entity, members) in by_key {
        // Union over every member's every grounding document — a single merged node spanning two
        // documents counts as spanning two.
        let distinct_docs: BTreeSet<&str> =
            members.values().flatten().map(|d| d.as_str()).collect();
        if distinct_docs.len() < 2 {
            continue;
        }
        // A group of ONE member can now reach this point (one merged node, two documents). That
        // is deliberate and costs nothing: `judge::judge_group` skips a group with fewer than two
        // surviving facts as `no-members` before any model call, because links are directed edges
        // BETWEEN members and a lone member has no partner. Do not "optimize" that guard away —
        // it is what keeps this case free.
        out.push(CandidateGroup {
            entity,
            members: members.into_keys().collect(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossa::graph::store::{Edge, Node, Provenance};
    use std::collections::HashSet;

    /// A fresh in-memory-equivalent `GraphStore` over a leaked temp dir (test-only; the OS temp
    /// dir is never cleaned up, mirroring the throwaway dirs other graph unit tests use).
    fn mem_graph() -> GraphStore {
        let dir = tempfile::tempdir().unwrap().keep();
        GraphStore::open(&dir).unwrap()
    }

    /// Insert a non-structural (`Fact`) node with the given aliases, plus a `MENTIONS` edge
    /// grounding it at `mention` (a `path#pos` reference — the doc is the part before `#`).
    fn put_fact(
        g: &GraphStore,
        id: &str,
        label: &str,
        aliases: impl IntoIterator<Item = &'static str>,
        mention: &str,
    ) {
        let doc = mention.split('#').next().unwrap_or(mention);
        let prov = Provenance {
            source_path: doc.to_string(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 1,
        };
        g.put_node(&Node {
            id: id.into(),
            node_type: "Fact".into(),
            label: label.into(),
            aliases: aliases.into_iter().map(|a| a.to_string()).collect(),
            prov: prov.clone(),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: id.into(),
            to: mention.into(),
            edge_type: MENTIONS.into(),
            prov,
        })
        .unwrap();
    }

    /// Ground an already-inserted node at one more place, i.e. give it a second `MENTIONS` edge.
    /// This is the shape `apply_upsert`'s label merge produces when `extract_doc` harvests the
    /// same label from two documents.
    fn add_mention(g: &GraphStore, id: &str, mention: &str) {
        let doc = mention.split('#').next().unwrap_or(mention);
        g.put_edge(&Edge {
            from: id.into(),
            to: mention.into(),
            edge_type: MENTIONS.into(),
            prov: Provenance {
                source_path: doc.to_string(),
                range: None,
                file_sig: None,
                origin: "agent".into(),
                confidence: 0.9,
                created_at: 1,
            },
        })
        .unwrap();
    }

    /// The defect this stage had: a MERGED node — one node, mentions in two documents — plus a
    /// second node sharing its alias in only one of them is a real cross-document candidate, and
    /// reading just the merged node's FIRST `MENTIONS` edge hid that. Whether the first edge
    /// happens to name `a.md` or `b.md` is sqlite row order, so the old code dropped this group
    /// on the `a.md` draw and kept it on the `b.md` draw — the recall this fix restores.
    #[test]
    fn a_merged_node_contributes_every_document_it_mentions() {
        let g = mem_graph();
        put_fact(&g, "merged", "Pump A", ["pump"], "a.md#1");
        add_mention(&g, "merged", "b.md#7");
        put_fact(&g, "other", "Pumping unit A", ["pump"], "a.md#3");
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(
            groups.len(),
            1,
            "'pump' spans a.md and b.md once the merged node's second mention counts: {groups:?}"
        );
        assert_eq!(groups[0].entity, "pump");
        let members: HashSet<&str> = groups[0].members.iter().map(|s| s.as_str()).collect();
        assert_eq!(members, ["merged", "other"].into_iter().collect());
    }

    /// A lone merged node reaches the output with a single member. The judge skips it for free
    /// (`facts.len() < 2` → `no-members`, no model call), so admitting it costs nothing — but the
    /// `< 2` document test must not silently swallow it either, because the same union is what
    /// makes the two-member case above work.
    #[test]
    fn a_lone_merged_node_spans_its_own_two_documents() {
        let g = mem_graph();
        put_fact(&g, "merged", "Pump A", ["pump"], "a.md#1");
        add_mention(&g, "merged", "b.md#7");
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].members, vec!["merged".to_string()]);
    }

    /// Two mentions of one node in the SAME document are still one document: no group.
    #[test]
    fn two_mentions_in_one_document_are_not_a_span() {
        let g = mem_graph();
        put_fact(&g, "merged", "Pump A", ["pump"], "a.md#1");
        add_mention(&g, "merged", "a.md#9");
        put_fact(&g, "other", "Pumping unit A", ["pump"], "a.md#3");
        assert!(candidate_groups(&g).unwrap().is_empty());
    }

    #[test]
    fn cross_doc_alias_yields_one_group_with_all_members() {
        let g = mem_graph();
        put_fact(&g, "f1", "n1", ["X"], "a.md#1");
        put_fact(&g, "f2", "n2", ["X"], "b.md#1");
        put_fact(&g, "f3", "n3", ["X"], "c.md#1");
        put_fact(&g, "f4", "n4", ["Y"], "b.md#1"); // unrelated single-doc-only alias so far
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(groups.len(), 1, "only 'X' spans >=2 docs");
        assert_eq!(groups[0].entity, "x");
        let members: HashSet<&str> = groups[0].members.iter().map(|s| s.as_str()).collect();
        assert_eq!(members, ["f1", "f2", "f3"].into_iter().collect());
    }

    #[test]
    fn same_doc_only_alias_yields_no_group() {
        // Two nodes sharing an alias but grounded in the SAME doc must not group.
        let g = mem_graph();
        put_fact(&g, "f1", "n1", ["X"], "a.md#1");
        put_fact(&g, "f2", "n2", ["X"], "a.md#2");
        let groups = candidate_groups(&g).unwrap();
        assert!(groups.is_empty());
    }

    #[test]
    fn groups_and_members_are_in_deterministic_order() {
        let g = mem_graph();
        // Insert out of alphabetical order to prove the BTreeMap/sort gives stable output.
        put_fact(&g, "f_z", "z", ["Z"], "b.md#1");
        put_fact(&g, "f_z2", "z", ["Z"], "a.md#1");
        put_fact(&g, "f_a", "a", ["A"], "b.md#1");
        put_fact(&g, "f_a2", "a", ["A"], "a.md#1");
        let groups = candidate_groups(&g).unwrap();
        let entities: Vec<&str> = groups.iter().map(|gr| gr.entity.as_str()).collect();
        assert_eq!(entities, vec!["a", "z"], "groups sorted by entity key");
        let z_group = groups.iter().find(|gr| gr.entity == "z").unwrap();
        assert_eq!(z_group.members, vec!["f_z".to_string(), "f_z2".to_string()]);
    }

    #[test]
    fn shared_label_alone_does_not_group_without_a_shared_alias() {
        // Two cross-doc nodes with the SAME label but DISJOINT aliases must not group — grouping
        // is alias-only, per spec (label is not folded into the key).
        let g = mem_graph();
        put_fact(&g, "f1", "shared", ["X"], "a.md#1");
        put_fact(&g, "f2", "shared", ["Y"], "b.md#1");
        let groups = candidate_groups(&g).unwrap();
        assert!(groups.is_empty());
    }

    #[test]
    fn structural_nodes_are_excluded() {
        // A structural Document node sharing a label with a cross-doc Fact must not seed a
        // candidate — structural nodes carry no reasoning content.
        let g = mem_graph();
        put_fact(&g, "f1", "shared", ["shared"], "a.md#1");
        put_fact(&g, "f2", "shared", ["shared"], "b.md#1");
        g.put_node(&Node {
            id: "doc:c".into(),
            node_type: "Document".into(),
            label: "shared".into(),
            aliases: vec![],
            prov: Provenance {
                source_path: "c.md".into(),
                range: None,
                file_sig: None,
                origin: "agent".into(),
                confidence: 0.9,
                created_at: 1,
            },
        })
        .unwrap();
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(groups.len(), 1);
        assert!(!groups[0].members.iter().any(|m| m == "doc:c"));
    }

    #[test]
    fn no_frequency_cap_a_many_doc_entity_still_yields_one_group() {
        // The retired pairwise design pruned aliases spanning "too many" docs to bound C(n,2)
        // noise. The group design has no such cap: a many-doc entity still yields exactly one
        // group (one model call) — the judge, not a mechanical cap, decides what links.
        let g = mem_graph();
        for (i, doc) in ["a.md", "b.md", "c.md", "d.md", "e.md", "f.md"]
            .iter()
            .enumerate()
        {
            put_fact(&g, &format!("f{i}"), "n", ["X"], &format!("{doc}#1"));
        }
        let groups = candidate_groups(&g).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].members.len(), 6);
    }
}
