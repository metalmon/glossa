//! `graph::store` with `feature = "graph"` OFF: the same public types, methods and constants as
//! `store.rs`, but with no `rusqlite` dependency and nothing written to or read from
//! `graph.sqlite`. Every method answers the emptiest value its return type allows — `open` never
//! touches disk, so a graph-less build pointed at a corpus with an existing `graph.sqlite` leaves
//! it untouched (see "Accepted consequences" in
//! `docs/superpowers/specs/2026-12-21-graph-cargo-feature-design.md`).
//!
//! `csr()` and `ppr_transition()` are the two exceptions: `CsrTransition` holds three `Mmap`s plus
//! an `fst::Map<Mmap>` (`csr.rs`), so there is no empty value to construct without mapping real
//! files. Both return `Err` naming the cause instead of silently serving less, so a GRAPH caller
//! fails loudly here. The one convenience caller — `GraphHandle::open_at`'s CSR pre-warm — does not
//! ask for one in this build: the handle is the shared snapshot behind `search`/`read`/…, and an
//! absent capability must not present as a broken one.
//!
//! Signatures are copied verbatim from `store.rs` so the two cannot drift in shape — a method
//! missing here is a build failure in the feature-off row, because the 26 other `src/graph/`
//! submodules call it too.

use crate::graph::ontology::Ontology;
use crate::index::manifest::FileSig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

// Derives are copied verbatim from `store.rs` — NO `Default` — so the trait surface is identical
// in both builds and a caller cannot compile against one and fail on the other.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Provenance {
    pub source_path: String,
    pub range: Option<String>,
    pub file_sig: Option<FileSig>,
    pub origin: String,
    pub confidence: f32,
    pub created_at: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Node {
    pub id: String,
    pub node_type: String,
    pub label: String,
    pub aliases: Vec<String>,
    pub prov: Provenance,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub edge_type: String,
    pub prov: Provenance,
}

pub fn edge_key(from: &str, edge_type: &str, to: &str) -> String {
    format!("{from}\u{0}{edge_type}\u{0}{to}")
}

/// Normalize a label for deduplication: lowercase, trim, collapse runs of whitespace to a single
/// space. Pure string work, no store dependency, so this is the same real implementation in both
/// builds.
pub fn normalize_label(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodeMeta {
    pub community: Option<i64>,
    pub pagerank: Option<f64>,
    pub degree: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct NodeValidity {
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub valid_from_raw: Option<String>,
    pub valid_to_raw: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgentLayerDeleteStats {
    pub nodes_removed: usize,
    pub edges_removed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveKind {
    ExactLabel,
    Ranked,
}

/// Holds only the `.glossa` path, computed (never created) so [`GraphStore::gdir`] keeps working
/// for callers that locate the sibling `ontology.toml` from it (`ppr::sim_weight`/`spine_weight`,
/// Stands in for `rusqlite::Connection`, which does not exist in a build without the `graph`
/// feature. The `_c` write forms in `graph::build` are written against it so ONE body serves both
/// builds.
pub type Connection = ();

/// `ppr::bridge_mode`) — the one piece of state this build still needs, despite having no store.
pub struct GraphStore {
    gdir: std::path::PathBuf,
}

impl GraphStore {
    /// Always `false`: this build never creates or reads `graph.sqlite`, so there is nothing it
    /// would call "existing" even if a file happens to sit there (an earlier graph-capable run's
    /// leftover) — see the stub's module doc.
    pub fn exists(_dir: &Path) -> bool {
        false
    }

    /// Never touches disk: no directory is created, no file is read or written. This is what
    /// keeps an existing `graph.sqlite` byte-for-byte untouched in a graph-less build.
    pub fn open(dir: &Path) -> anyhow::Result<GraphStore> {
        Ok(GraphStore {
            gdir: dir.join(".glossa"),
        })
    }

    /// The `.glossa` directory, kept (not opened) for the same reason the real store keeps it:
    /// callers resolve the sibling `ontology.toml` from `gdir().parent()`.
    pub(crate) fn gdir(&self) -> &std::path::Path {
        &self.gdir
    }

    pub fn ppr_transition(&self) -> anyhow::Result<std::sync::Arc<crate::graph::ppr::Transition>> {
        anyhow::bail!("this build has no graph store (feature \"graph\" is off)")
    }

    pub fn csr(&self) -> anyhow::Result<std::sync::Arc<crate::graph::csr::CsrTransition>> {
        anyhow::bail!("this build has no graph store (feature \"graph\" is off)")
    }

    pub fn put_node(&self, _node: &Node) -> anyhow::Result<()> {
        Ok(())
    }

    /// `graph::build`'s writes exist in a `_c` form over a borrowed connection, so a document's
    /// rebuild can run inside one transaction (`GraphStore::conn` guards a NON-reentrant mutex in
    /// the real store, so a function taking `&GraphStore` cannot be called from inside one). With
    /// the feature off there is no connection and nothing to guard, so [`Connection`] is the unit
    /// type and these answer the emptiest value their return type allows, like every other stub.
    pub(crate) fn with_conn<R>(&self, f: impl FnOnce(&Connection) -> R) -> R {
        f(&())
    }

    pub(crate) fn put_node_c(_c: &Connection, _node: &Node) -> anyhow::Result<()> {
        Ok(())
    }

    pub(crate) fn put_edge_c(_c: &Connection, _edge: &Edge) -> anyhow::Result<()> {
        Ok(())
    }

    pub(crate) fn delete_auto_by_source_c(
        _c: &Connection,
        _source_path: &str,
    ) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn rebuild_document_in_txn(
        &self,
        doc_key: &str,
        build: impl FnOnce(&Connection) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        // Mirrors the real one: delete the document's auto rows, then rebuild them. Both are no-ops
        // here, but calling the delete keeps the stub's SHAPE the same as the store it stands in
        // for — and it is what makes `delete_auto_by_source_c` reachable in this build rather than
        // dead code the no-server clippy gate rejects.
        Self::delete_auto_by_source_c(&(), doc_key)?;
        build(&())
    }

    pub fn get_node(&self, _id: &str) -> anyhow::Result<Option<Node>> {
        Ok(None)
    }

    pub fn put_edge(&self, _edge: &Edge) -> anyhow::Result<()> {
        Ok(())
    }

    pub fn node_count(&self) -> anyhow::Result<u64> {
        Ok(0)
    }

    pub fn edge_count(&self) -> anyhow::Result<u64> {
        Ok(0)
    }

    pub fn earliest_by_valid_from(&self, _candidates: &[String]) -> anyhow::Result<Option<String>> {
        Ok(None)
    }

    pub fn run_select(&self, _sql: &str, _max_rows: usize) -> anyhow::Result<Vec<Vec<String>>> {
        Ok(Vec::new())
    }

    pub fn edge_type_vocab(&self) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn edge_exists_like(
        &self,
        _src_like: Option<&str>,
        _edge_type: Option<&str>,
        _dst_like: Option<&str>,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    pub fn select_columns(&self, _sql: &str) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn delete_by_source(&self, _source_path: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_agent_table_compile_layer(
        &self,
        _doc: &str,
        _edge_types: &[String],
        _node_types: &[String],
    ) -> anyhow::Result<AgentLayerDeleteStats> {
        Ok(AgentLayerDeleteStats::default())
    }

    pub fn delete_auto(&self) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_auto_by_source(&self, _source_path: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_auto_by_target(&self, _target: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_by_type(&self, _node_type: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn ids_of_type(&self, _node_type: &str) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn ids_of_type_grounded_in(
        &self,
        _node_type: &str,
        _source_substr: &str,
    ) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn all_edges(&self) -> anyhow::Result<Vec<Edge>> {
        Ok(Vec::new())
    }

    pub fn delete_edges_by_origin(&self, _origin: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn merge_nodes(&self, _canonical: &str, _dups: &[String]) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_nodes(&self, _ids: &[String]) -> anyhow::Result<usize> {
        Ok(0)
    }

    /// No rows to repoint: a build without the graph feature stores none. The indexing pass calls
    /// this on every label rename regardless, so the stub answers rather than the caller branching.
    pub fn rename_key_prefix(&self, _from: &str, _to: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn replace_node_meta(&self, _rows: &[(String, NodeMeta)]) -> anyhow::Result<()> {
        Ok(())
    }

    pub fn node_meta(&self, _id: &str) -> anyhow::Result<Option<NodeMeta>> {
        Ok(None)
    }

    pub fn node_community(&self, _id: &str) -> anyhow::Result<Option<i64>> {
        Ok(None)
    }

    pub fn community_siblings(
        &self,
        _comm: i64,
        _exclude_id: &str,
        _limit: usize,
    ) -> anyhow::Result<Vec<(String, NodeMeta)>> {
        Ok(Vec::new())
    }

    pub fn upsert_validity(&self, _node_id: &str, _v: &NodeValidity) -> anyhow::Result<()> {
        Ok(())
    }

    pub fn validity_for(&self, _node_id: &str) -> anyhow::Result<Option<NodeValidity>> {
        Ok(None)
    }

    /// A node with no validity row is always visible — same "no restriction found" semantics as
    /// the real store, matching trivially because this store has no rows at all.
    pub fn visible_at(&self, _node_id: &str, _at: &str) -> anyhow::Result<bool> {
        Ok(true)
    }

    pub fn node_meta_count(&self) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn community_sizes(&self) -> anyhow::Result<Vec<(i64, usize)>> {
        Ok(Vec::new())
    }

    pub fn community_top_nodes(
        &self,
        _comm: i64,
        _limit: usize,
    ) -> anyhow::Result<Vec<(String, NodeMeta)>> {
        Ok(Vec::new())
    }

    pub fn outgoing(&self, _from: &str) -> anyhow::Result<Vec<Edge>> {
        Ok(Vec::new())
    }

    pub fn incoming(&self, _to: &str) -> anyhow::Result<Vec<Edge>> {
        Ok(Vec::new())
    }

    pub fn all_nodes(&self) -> anyhow::Result<Vec<Node>> {
        Ok(Vec::new())
    }

    pub fn node_metas(
        &self,
        _ids: &[&str],
    ) -> anyhow::Result<std::collections::HashMap<String, (String, String)>> {
        Ok(HashMap::new())
    }

    pub fn find_by_label(&self, _label: &str) -> anyhow::Result<Option<String>> {
        Ok(None)
    }

    pub fn ids_by_label_norm(&self, _label: &str) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn update_node(
        &self,
        _id: &str,
        _new_label: Option<&str>,
        _new_type: Option<&str>,
    ) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn add_aliases(&self, _id: &str, _new: &[String]) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn find_by_label_type(
        &self,
        _label: &str,
        _node_type: &str,
    ) -> anyhow::Result<Option<String>> {
        Ok(None)
    }

    pub fn delete_node(&self, _id: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn delete_edge(&self, _from: &str, _edge_type: &str, _to: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn repoint_mentions(
        &self,
        _from: &str,
        _old_to: &str,
        _new_to: &str,
    ) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn set_source_path(&self, _id: &str, _new_source_path: &str) -> anyhow::Result<usize> {
        Ok(0)
    }

    pub fn upsert(&self, _ont: &Ontology, _nodes: &[Node], _edges: &[Edge]) -> anyhow::Result<()> {
        Ok(())
    }

    pub fn resolve(&self, _name: &str) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }

    pub fn resolve_ranked(&self, _name: &str) -> anyhow::Result<(Vec<String>, ResolveKind)> {
        Ok((Vec::new(), ResolveKind::Ranked))
    }

    /// Nothing is salient in a store that holds no terms at all.
    pub fn term_is_salient(&self, _term: &str) -> anyhow::Result<bool> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stub_answers_empty_and_leaves_an_existing_graph_file_alone() {
        let d = tempfile::tempdir().unwrap();
        let sqlite = d.path().join(".glossa").join("graph.sqlite");
        std::fs::create_dir_all(sqlite.parent().unwrap()).unwrap();
        std::fs::write(&sqlite, b"not a database, and must stay that way\n").unwrap();

        let g = GraphStore::open(d.path()).expect("the stub opens anything");
        assert_eq!(g.node_count().unwrap(), 0);
        assert!(g.get_node("res:whatever").unwrap().is_none());
        assert!(g.all_nodes().unwrap().is_empty());
        assert!(g.outgoing("x").unwrap().is_empty());
        assert_eq!(g.delete_auto_by_source("a.md").unwrap(), 0);
        g.put_node(&Node {
            id: "res:whatever".into(),
            node_type: "Resource".into(),
            label: "whatever".into(),
            aliases: vec![],
            prov: Provenance {
                source_path: "a.md".into(),
                range: None,
                file_sig: None,
                origin: "agent".into(),
                confidence: 1.0,
                created_at: 0,
            },
        })
        .expect("a write is a successful no-op");

        assert_eq!(
            std::fs::read(&sqlite).unwrap(),
            b"not a database, and must stay that way\n",
            "a graph-less build must not touch an existing graph file"
        );
    }

    #[test]
    fn the_two_methods_that_cannot_be_empty_return_an_error() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        // `CsrTransition` holds three mmaps; there is no empty value to hand back.
        assert!(
            g.csr().is_err(),
            "csr() must fail loudly in a graph-less build"
        );
        assert!(g.ppr_transition().is_err());
    }

    /// `csr()` failing loudly must NOT propagate into `GraphHandle::open_at`: the handle is the
    /// shared snapshot behind `search`/`read`/`grep`/…, so a `?` on the CSR pre-warm turned an
    /// absent graph into a broken server (`-32603 "this build has no graph store"` from tools the
    /// build still advertised). The handle opens here, and its lexical half actually works.
    #[test]
    fn graph_handle_open_at_works_without_a_graph_store() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha lexical body\n").unwrap();
        crate::index::store::index_dir(dir.path(), false).unwrap();
        let roots = [crate::root::Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        let h = crate::graph::handle::GraphHandle::open_at(&roots, dir.path())
            .expect("an absent graph store must not break the shared retrieval snapshot");
        // The `expect` above IS the assertion that matters: `open_at` pre-warms the CSR, the stub's
        // `csr()` errs by design, and a `?` there would turn an absent graph into a broken
        // `search`/`read`. This test used to check a `csr: None` field as a proxy; the field is
        // gone (nothing read it), so the behaviour is checked directly instead.
        assert!(
            !h.idx().search("alpha", 10).unwrap().is_empty(),
            "the handle still serves real lexical results"
        );
    }

    /// Review Focus 3: indexing itself does not depend on the graph — `index_dir`'s document-index
    /// and manifest writes go through unaffected; only the graph side effects are no-ops.
    #[test]
    fn index_dir_still_indexes_a_one_file_corpus_without_a_graph() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nbody\n").unwrap();
        let stats = crate::index::store::index_dir(dir.path(), false).unwrap();
        assert_eq!(stats.added, 1);
        let m = crate::index::manifest::Manifest::load(dir.path());
        assert!(
            m.files.contains_key("a.md"),
            "manifest entry written for the indexed file"
        );
    }
}
