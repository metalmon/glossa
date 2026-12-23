use crate::graph::store::{Edge, GraphStore, Node, Provenance};
use crate::index::manifest::FileSig;
use crate::model::Chunk;

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Deterministic Section node id for a chunk location within a document.
pub fn section_id(path: &str, location: &str) -> String {
    format!("{path}#{location}")
}

fn structural_prov(src_path: &str, sig: FileSig) -> Provenance {
    Provenance {
        source_path: src_path.to_string(),
        range: None,
        file_sig: Some(sig),
        origin: "auto-structural".into(),
        confidence: 1.0,
        created_at: now_secs(),
    }
}

/// Put the Document node for `path` (idempotent).
pub fn build_document(g: &GraphStore, path: &str, sig: FileSig) -> anyhow::Result<()> {
    g.with_conn(|c| build_document_c(c, path, sig))
}

/// Put one Section node + CONTAINS edge for a chunk.
pub fn build_section(g: &GraphStore, chunk: &Chunk, ord: u64, sig: FileSig) -> anyhow::Result<()> {
    g.with_conn(|c| build_section_c(c, chunk, ord, sig))
}

/// Link two consecutive sections in document order: prev -NEXT-> cur and cur -PREV-> prev.
pub fn link_sequential(
    g: &GraphStore,
    prev_id: &str,
    cur_id: &str,
    sig: FileSig,
    src_path: &str,
) -> anyhow::Result<()> {
    g.with_conn(|c| link_sequential_c(c, prev_id, cur_id, sig, src_path))
}

/// Link a child section to its nearest ancestor: child -PARENT-> parent and parent -CHILD-> child.
pub fn link_parent(
    g: &GraphStore,
    child_id: &str,
    parent_id: &str,
    sig: FileSig,
    src_path: &str,
) -> anyhow::Result<()> {
    g.with_conn(|c| link_parent_c(c, child_id, parent_id, sig, src_path))
}

/// Link a document to another document it explicitly references.
pub fn link_reference(
    g: &GraphStore,
    src_doc: &str,
    dst_doc: &str,
    sig: FileSig,
) -> anyhow::Result<()> {
    g.with_conn(|c| link_reference_c(c, src_doc, dst_doc, sig))
}

// The `_c` forms below are the real bodies; the five functions above are one-call bridges that take
// the store's connection and delegate. Two forms exist because `GraphStore::conn` guards a
// NON-REENTRANT mutex: a rebuild running inside `rebuild_document_in_txn` already holds it, so it
// must write over the transaction's `&Connection` and cannot call anything that asks for the guard
// again. One body per write, so the two forms cannot drift.

pub(crate) fn build_document_c(
    c: &rusqlite::Connection,
    path: &str,
    sig: FileSig,
) -> anyhow::Result<()> {
    GraphStore::put_node_c(
        c,
        &Node {
            id: path.to_string(),
            node_type: "Document".into(),
            label: path.to_string(),
            aliases: vec![],
            prov: structural_prov(path, sig),
        },
    )
}

pub(crate) fn build_section_c(
    c: &rusqlite::Connection,
    chunk: &Chunk,
    ord: u64,
    sig: FileSig,
) -> anyhow::Result<()> {
    let path = chunk.doc_path.to_string_lossy().to_string();
    let mut prov = structural_prov(&path, sig);
    prov.range = Some(chunk.location.display());
    // Section id is the 1-based ordinal (`#n` -- the same key read/grep/search show the agent), so a
    // numeric `path#n` from resolve_section_ref always matches. The heading stays as the node label
    // (and prov range) for display and hierarchy breadcrumbs.
    let sec_id = section_id(&path, &ord.to_string());
    GraphStore::put_node_c(
        c,
        &Node {
            id: sec_id.clone(),
            node_type: "Section".into(),
            label: chunk.location.display(),
            aliases: vec![],
            prov: prov.clone(),
        },
    )?;
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: path,
            to: sec_id,
            edge_type: "CONTAINS".into(),
            prov,
        },
    )
}

pub(crate) fn link_sequential_c(
    c: &rusqlite::Connection,
    prev_id: &str,
    cur_id: &str,
    sig: FileSig,
    src_path: &str,
) -> anyhow::Result<()> {
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: prev_id.to_string(),
            to: cur_id.to_string(),
            edge_type: "NEXT".into(),
            prov: structural_prov(src_path, sig),
        },
    )?;
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: cur_id.to_string(),
            to: prev_id.to_string(),
            edge_type: "PREV".into(),
            prov: structural_prov(src_path, sig),
        },
    )
}

pub(crate) fn link_parent_c(
    c: &rusqlite::Connection,
    child_id: &str,
    parent_id: &str,
    sig: FileSig,
    src_path: &str,
) -> anyhow::Result<()> {
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: child_id.to_string(),
            to: parent_id.to_string(),
            edge_type: "PARENT".into(),
            prov: structural_prov(src_path, sig),
        },
    )?;
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: parent_id.to_string(),
            to: child_id.to_string(),
            edge_type: "CHILD".into(),
            prov: structural_prov(src_path, sig),
        },
    )
}

pub(crate) fn link_reference_c(
    c: &rusqlite::Connection,
    src_doc: &str,
    dst_doc: &str,
    sig: FileSig,
) -> anyhow::Result<()> {
    GraphStore::put_edge_c(
        c,
        &Edge {
            from: src_doc.to_string(),
            to: dst_doc.to_string(),
            edge_type: "REFERENCES".into(),
            prov: structural_prov(src_doc, sig),
        },
    )
}

/// Nearest existing ancestor of `location` among the per-file `seen` (location → sec_id) map:
/// the longest breadcrumb prefix (split on `LOCATION_SEP`) that has a Section node. None for
/// top-level / PDF.
pub fn nearest_ancestor(
    seen: &std::collections::HashMap<String, String>,
    location: &str,
) -> Option<String> {
    let segs: Vec<&str> = location.split(crate::model::LOCATION_SEP).collect();
    for k in (1..segs.len()).rev() {
        let prefix = segs[..k].join(crate::model::LOCATION_SEP);
        if let Some(id) = seen.get(&prefix) {
            return Some(id.clone());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_ancestor_picks_longest_existing_prefix() {
        let mut seen = std::collections::HashMap::new();
        seen.insert("A".to_string(), "id:A".to_string());
        seen.insert("A > B".to_string(), "id:AB".to_string());
        // child "A > B > C": nearest is "A > B"
        assert_eq!(
            nearest_ancestor(&seen, "A > B > C").as_deref(),
            Some("id:AB")
        );
        // gap: "A" exists but "A > X" does not -> child "A > X > Y" falls back to "A"
        assert_eq!(
            nearest_ancestor(&seen, "A > X > Y").as_deref(),
            Some("id:A")
        );
        // top-level has no ancestor
        assert_eq!(nearest_ancestor(&seen, "A"), None);
        // PDF page (no " > ")
        assert_eq!(nearest_ancestor(&seen, "p.3"), None);
    }
}
