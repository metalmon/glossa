//! The `note`, `del` and `graph_build` tools: the notebook, and what compiles out of it.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent; this one needs none of them.

/// Notebook: create, replace, or (with `append`) extend a note bound to an indexed document.
#[cfg(feature = "notebook")]
pub fn note(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    doc: &str,
    file: &str,
    content: &str,
    append: bool,
) -> String {
    crate::notebook::note(root, idx, doc, file, content, append)
}
#[cfg(feature = "notebook")]
pub fn del_note(root: &std::path::Path, idx: &crate::index::store::DocIndex, path: &str) -> String {
    crate::notebook::del(root, idx, path)
}
/// Compile agent `.csp` limit tables for `doc` into the constraint graph (`kb graph build`).
#[cfg(feature = "constraint")]
pub fn graph_build(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    g: &crate::graph::store::GraphStore,
    ont: &crate::graph::ontology::Ontology,
    doc: &str,
    tables_dir: Option<&std::path::Path>,
) -> String {
    use crate::notebook::{mirror_dir_for_doc, notes_root};
    use crate::tables::{count_csp_files, format_graph_build_output, tables_to_graph};

    if count_csp_files(root, doc) == 0 {
        return "graph_build FAILED\n  no .csp files — materialize tables on step 2 first\n  fix: note(doc, file=\"….csp\", content=…) then graph_build again\n".into();
    }
    let tables = tables_dir
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| notes_root(root).join(mirror_dir_for_doc(doc)));
    format_graph_build_output(tables_to_graph(idx, g, ont, doc, &tables))
}

#[cfg(test)]
mod tests {}
