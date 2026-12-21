//! Single source of truth for the agent tools' model-facing output. Both the MCP server
//! (src/mcp.rs) and the kb-eval harness call these so prod and eval render identically.

pub(crate) mod args;
pub mod recovery;
pub mod registry;
pub mod retrieval_progress;

// The per-tool modules below hold one tool each. Each is public, because a tool is more
// than its default rendering — the command line asks `grep` for DATA and renders it its
// own way. Every entry point is also re-exported, so no existing caller in `mcp.rs`,
// `main.rs` or the eval crate moves: `tools::grep` names the module and the function
// both, in their separate namespaces.
pub mod discover;
pub mod glossary;
pub mod graph_meta;
pub mod graph_nav;
pub mod grep;
pub mod notes;
pub mod read;
pub mod search;
pub mod source;
pub use discover::{fd, glob};
pub use glossary::{glossary, glossary_with_query, glossary_with_query_counted};
pub use graph_meta::{checklist_coverage_report, graph_stats, node_inspect, sql};
pub use graph_nav::{neighbors, reach, related};
pub use grep::grep;
#[cfg(feature = "constraint")]
pub use notes::graph_build;
#[cfg(feature = "notebook")]
pub use notes::{del_note, note};
pub use read::{format_chunk_body, read};
pub use search::search;
pub use source::{get_source_file, SourceBlob, SourceFileOut, DEFAULT_SOURCE_MAX_BYTES};

use crate::grep::GrepOpts;
use crate::index::store::{DocIndex, RankedHit};
use crate::trace::TraceLog;
use serde_json::json;

/// Indexed document path suggestions for a failed path lookup. First a literal basename
/// substring glob (`*<base>*`); when that finds nothing — because the model swapped the
/// filename's spaces for underscores, or mangled a word — fall back to ranking every indexed
/// basename by how many word-tokens it shares with the failed basename, so a near-miss still
/// surfaces the real file. Up to 3 suggestions.
pub fn document_path_hints(idx: &DocIndex, path: &str) -> String {
    let base = path.rsplit(['\\', '/']).next().unwrap_or(path);
    if base.len() < 4 {
        return String::new();
    }
    let mut hints: Vec<String> = crate::glob::glob_docs(idx, &format!("*{base}*"))
        .map(|hits| hits.into_iter().take(3).map(|(p, _)| p).collect())
        .unwrap_or_default();
    if hints.is_empty() {
        hints = token_overlap_hints(idx, base);
    }
    crate::cli_fmt::format_did_you_mean(&hints)
}

/// Lowercased alphanumeric word-tokens of a filename, extension and 1-char tokens dropped —
/// the unit of comparison for a mangled-path suggestion, so a space/underscore swap or a
/// single wrong word still shares most tokens with the real name.
fn path_tokens(name: &str) -> std::collections::HashSet<String> {
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    stem.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

/// Rank indexed documents by word-token overlap with a failed basename `base`. Returns up to
/// 3 paths (best-first) whose basename shares the most tokens — at least 2, or all of them
/// when `base` has fewer than 2 tokens; empty when nothing meaningfully overlaps. Only a hint,
/// so a loose match is fine; the exact/tolerant lookup already ran and missed.
fn token_overlap_hints(idx: &DocIndex, base: &str) -> Vec<String> {
    let want = path_tokens(base);
    if want.is_empty() {
        return Vec::new();
    }
    let min_shared = want.len().clamp(1, 2);
    let all = match crate::glob::glob_docs(idx, "*") {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut scored: Vec<(usize, String)> = all
        .into_iter()
        .filter_map(|(p, _)| {
            let cand = p.rsplit(['\\', '/']).next().unwrap_or(&p);
            let shared = path_tokens(cand).intersection(&want).count();
            (shared >= min_shared).then_some((shared, p))
        })
        .collect();
    // Most overlap first; path order as a deterministic tiebreak.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(3).map(|(_, p)| p).collect()
}

/// Is `key` shaped like a document key — a plain relative path that cannot escape a corpus root?
///
/// `doc_file_in` resolves a key with `root.join(key)`, and `Path::join` REPLACES the base when the
/// argument is absolute. A key reaching us from a tool argument is attacker-controlled, so without
/// this guard `C:\Windows\win.ini` or `/etc/shadow` would be joined to nothing and statted as-is —
/// an existence oracle for the whole filesystem. On Windows a UNC key (`\\host\share\x`) is worse
/// than an oracle: merely statting it opens an SMB connection to `host`, which hands that host an
/// NTLM handshake.
///
/// Keeping only `Component::Normal` rejects all of it at once — absolute paths (`RootDir`), drive
/// and UNC prefixes (`Prefix`), and `..` (`ParentDir`) — and that is exactly the shape a real doc
/// key has. Callers that fail this check fall back to the path-agnostic message.
fn is_corpus_relative_key(key: &str) -> bool {
    let p = std::path::Path::new(key);
    !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Resolve `key` to the corpus file it names, or `None` when it names anything outside the corpus.
///
/// The shape check above is necessary but NOT sufficient, because it validates a different string
/// from the one that gets joined. `doc_file_in` splits a labelled key at its first `/` and joins
/// only the remainder, so `lab/C:/Windows/win.ini` passes as a whole — a drive letter is a `Prefix`
/// only at the START of a path, and mid-path it is an ordinary component — while its remainder
/// `C:/Windows/win.ini` is drive-absolute and replaces the root. `lab//etc/passwd` is the same
/// trick without a drive: `components()` collapses the doubled separator, so the whole key looks
/// plain, and the remainder `/etc/passwd` is rooted.
///
/// Checking the RESOLVED path against the roots closes that gap, because it tests what was
/// actually consumed rather than what was inspected. `starts_with` is lexical, which is exactly
/// right here: the shape check has already removed `..`, so no surviving key can climb back out,
/// and nothing has to exist on disk for the test to be sound.
fn resolved_corpus_file(idx: &DocIndex, key: &str) -> Option<std::path::PathBuf> {
    if !is_corpus_relative_key(key) {
        return None;
    }
    let f = crate::index::store::doc_file_in(&idx.roots, key);
    idx.roots
        .iter()
        .any(|r| f.starts_with(&r.path))
        .then_some(f)
}

/// The not-found message for `read`/`get_source_file`.
///
/// Two different situations reach here and they need different advice. When the path is simply
/// wrong, "check the path" plus a did-you-mean list is the help. When the file is actually THERE
/// on disk, that same advice sends the reader hunting a typo that does not exist: the path is
/// right and the document was never indexed — an ignore rule, an extraction that skipped it, or a
/// `--scan -u` hit reaching past the index. `read` deliberately serves indexed documents only
/// (raw off-disk files are `kb cat`'s job), so naming that case is the whole fix; retyping the
/// path never resolves it.
fn path_not_found(idx: &DocIndex, path: &str) -> String {
    if resolved_corpus_file(idx, path).is_some_and(|f| f.is_file()) {
        return format!(
            "{path} exists on disk but is not indexed — `read` serves indexed documents only (check your ignore rules)"
        );
    }
    format!(
        "no document indexed at {path} — check the path from a search/glob result{}",
        document_path_hints(idx, path)
    )
}

/// What a text-returning tool produced: the model text, plus (for `read`) the file's images for
/// vision models. Shared by `read`, `search`, `grep` and `glob`; `images` is empty for the three
/// that never carry one.
///
/// `error` says the call FAILED rather than returned a value, so the MCP layer can set `isError`.
/// It is reserved for the store failing to do what was asked: a file the index promises and the
/// disk cannot produce (a PDF page that will not render), or a tantivy/index operation that came
/// back `Err`. A failure returned as plain content is indistinguishable from an answer, and a weak
/// reader relays it as one.
///
/// Two neighbouring shapes are NOT errors. A tool that simply does not apply (`page_image` on a
/// non-PDF or on a reasoning node) is answered, just not with an image — and an EMPTY result is an
/// answer too: zero hits, zero matches, no document matching a glob all say something true about
/// the corpus. Nor are the tolerant arms — an out-of-range chunk clamps, a mangled path gets
/// did-you-mean hints, a pattern the regex engine refuses comes back with how to rewrite it — each
/// of which names something the agent can change about its next call; erroring there is what makes
/// a small model loop.
#[derive(Default)]
pub struct ToolOut {
    pub text: String,
    pub images: Vec<crate::read::DocImage>,
    pub error: bool,
}

/// A call the STORE could not perform — a tantivy search, an index walk or a range lookup that
/// returned `Err`. The one classifier for all four text tools (`read`, `search`, `grep`, `glob`):
/// the line sits in the same place for each, so it is drawn once here.
///
/// Broken, by the same line `get_source_file` draws: the guidance arms tell the agent how to ask
/// again and succeed (a clamped ordinal, a mangled path with did-you-mean hints, a regex to
/// rewrite), while this one says the store itself failed and no rephrasing helps. Returned as
/// content it reads exactly like an answer — the failure mode [`gather_mentions`] already names,
/// where a thin-but-confident result is the worst of the three outcomes. The text is unchanged;
/// only the flag is new.
fn tool_failure(text: String) -> ToolOut {
    ToolOut {
        text,
        images: Vec::new(),
        error: true,
    }
}

/// Text the tool actually produced — a hit list, an empty-result note, a rewrite hint. Everything
/// that is not [`tool_failure`] goes back through here, so the two are read side by side.
fn tool_answer(text: String) -> ToolOut {
    ToolOut {
        text,
        images: Vec::new(),
        error: false,
    }
}

/// The phrase a chunk with no extractable text renders with. Exposed so a caller that knows
/// something this layer cannot — whether image delivery is even available on this server — can
/// recognise that case and add the advice that only makes sense then, without matching on a
/// literal it might drift from.
pub const NO_TEXT_FRAGMENT: &str = "no extractable text";

/// A notebook file is addressed doc-scoped as `<doc>/<file>`: it has a path separator and a
/// note-file suffix. Corpus paths (a bare doc, a search result) don't match, so they skip the
/// notebook probe entirely.
#[cfg(feature = "notebook")]
pub fn looks_like_notebook_path(path: &str) -> bool {
    path.contains('/')
        && matches!(
            std::path::Path::new(path)
                .extension()
                .and_then(|e| e.to_str()),
            Some("csp" | "md" | "txt" | "json")
        )
}

/// Render a graph node as a copy-ready reference string.
/// Section  → `"path#ord · label"` (bare `"path#ord"` when `label` is empty), ord taken from the
/// node id's `#`-suffix (`None` if the id has no parseable `#ord` suffix).
/// Document → `"path  (document)"`.
/// Other    → `None` (caller decides whether to skip or fall back to the raw id).
fn node_ref(node: &crate::graph::store::Node) -> Option<String> {
    let tp = node.prov.source_path.as_str();
    match node.node_type.as_str() {
        "Section" => {
            let ord = node
                .id
                .rsplit_once('#')
                .and_then(|(_, o)| o.parse::<u64>().ok())?;
            if node.label.is_empty() {
                Some(format!("{}#{}", tp, ord))
            } else {
                Some(format!("{}#{} · {}", tp, ord, node.label))
            }
        }
        "Document" => Some(format!("{}  (document)", tp)),
        _ => None,
    }
}

/// Advisory check for a grounded node's source having drifted since grounding: compares the
/// stored `Provenance.file_sig` against a fresh `crate::index::store::file_sig` re-stat of the
/// source file, resolved against `roots` via the same label-aware `doc_file_in` logic `DocIndex`
/// uses (a node grounded in a SECONDARY root's document must re-stat under that root, not the
/// primary one). Re-stat results are cached per `source_path` for the life of the checker (one per
/// tool call — many nodes typically share a doc). Same comparison as
/// `graph::generalize::hygiene::stale_nodes`, single-node form: a `None` stored sig, or a
/// missing/unreadable source, is never stale.
pub struct StaleChecker {
    roots: Vec<crate::root::Root>,
    cache: std::cell::RefCell<
        std::collections::HashMap<String, Option<crate::index::manifest::FileSig>>,
    >,
}

impl StaleChecker {
    pub fn new(roots: Vec<crate::root::Root>) -> Self {
        Self {
            roots,
            cache: Default::default(),
        }
    }

    pub fn is_stale(&self, node: &crate::graph::store::Node) -> bool {
        let Some(stored) = node.prov.file_sig else {
            return false;
        };
        let cur = *self
            .cache
            .borrow_mut()
            .entry(node.prov.source_path.clone())
            .or_insert_with(|| {
                let abs = crate::index::store::doc_file_in(&self.roots, &node.prov.source_path);
                crate::index::store::file_sig(&abs).ok()
            });
        matches!(cur, Some(cur) if cur != stored)
    }
}

/// Compact community/centrality/staleness annotation. The community/centrality part is drawn
/// from `node_meta` (populated by `kb graph generalize` / auto-run at the end of `reindex`) and
/// is "" when no meta exists yet, so output is byte-identical on graphs that haven't been
/// generalized. When `stale` is `Some` and the node's source has drifted (`StaleChecker::is_stale`),
/// `⚠ stale` is appended regardless of `node_meta` state. Format:
/// `"  · comm 3 · pr 0.142 · deg 5 · ⚠ stale"` — only the parts that are present.
fn meta_suffix(
    g: &crate::graph::store::GraphStore,
    id: &str,
    stale: Option<&StaleChecker>,
) -> String {
    // community / pagerank / degree are SIMILAR-derived (generalize) — they belong to the `related`
    // cross-case view, not the reasoning surface. Dropped here so glossary/related edge lines stay
    // a thin grounded chain (they also bloated the reader's context). Staleness stays: it is a
    // grounding-integrity signal, not a similarity metric.
    let mut parts = Vec::new();
    if let Some(sc) = stale {
        if let Ok(Some(node)) = g.get_node(id) {
            if sc.is_stale(&node) {
                parts.push("⚠ stale".to_string());
            }
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("  · {}", parts.join(" · "))
    }
}

/// The ontology-derived knob the reasoning tools need: which relations form the spines, so
/// `glossary` can walk a node's full chain. Built once per call from `Ontology` by each surface
/// (MCP + eval) so both render identically. (The evidence anchor is the fixed `graph::MENTIONS`
/// contract — not configured here.)
pub struct ChainSpec {
    pub spine_rels: Vec<String>,
}

impl ChainSpec {
    pub fn from_ontology(ont: &crate::graph::ontology::Ontology) -> Self {
        ChainSpec {
            spine_rels: ont.spine_relations(),
        }
    }
}

impl Default for ChainSpec {
    /// No spines — `glossary` prints just the node head. Used by callers/tests that don't drive
    /// the reasoning chain.
    fn default() -> Self {
        ChainSpec {
            spine_rels: Vec::new(),
        }
    }
}

/// Render the far node of an edge: its `(path#ord)` anchor for a section/document, else
/// `id  [type]  label`. Used by `related` to show related cases.
fn endpoint_ref(_idx: &DocIndex, g: &crate::graph::store::GraphStore, nid: &str) -> String {
    match g.get_node(nid) {
        Ok(Some(node)) => match node_ref(&node) {
            Some(r) => r,
            None => format!("{}  [{}]  {}", node.id, node.node_type, node.label),
        },
        _ => nid.to_string(),
    }
}

/// The read anchor for a reasoning node: follow its `MENTIONS` edge (the fixed evidence contract)
/// to a Section and render the section's `(path#ord · label)`, so the agent can `read(path, ord)`
/// for the detail behind the node. Empty string when the node mentions no indexed section.
pub(crate) fn read_anchor(
    _idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    id: &str,
) -> String {
    for e in g.outgoing(id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Ok(Some(sec)) = g.get_node(&e.to) {
            if let Some(r) = node_ref(&sec) {
                return format!("   — read {r}");
            }
        }
    }
    String::new()
}

/// The document that "owns" `id`, for `scope` filtering: a Section/Document node's own
/// `prov.source_path`; any other (reasoning) node follows its `MENTIONS` edge to a
/// Section/Document node and uses THAT path. `None` when no owning document resolves — e.g. a
/// purely ungrounded query-side node with no MENTIONS — which [`in_scope`] treats as out of scope.
pub fn owning_doc(g: &crate::graph::store::GraphStore, id: &str) -> Option<String> {
    let node = g.get_node(id).ok().flatten()?;
    if matches!(node.node_type.as_str(), "Section" | "Document") {
        return Some(node.prov.source_path.clone());
    }
    for e in g.outgoing(id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Ok(Some(sec)) = g.get_node(&e.to) {
            if matches!(sec.node_type.as_str(), "Section" | "Document") {
                return Some(sec.prov.source_path);
            }
        }
    }
    None
}

/// True when `doc` (a node's owning-document path, if any — see [`owning_doc`]) matches the
/// compiled `scope` glob. `None` glob = always true (no scope set — unchanged behaviour). `None`
/// doc with a set glob = false: an unattributable node isn't "material belonging to this
/// document", so it is filtered out.
pub fn in_scope(glob: Option<&globset::GlobMatcher>, doc: Option<&str>) -> bool {
    match glob {
        None => true,
        Some(m) => doc.is_some_and(|d| crate::glob::path_matches(m, d)),
    }
}

/// Compile a `scope` MCP/CLI argument (a bare document path or a real glob) once per call,
/// mirroring how `grep`'s `path` is scoped: [`crate::grep::path_to_glob`] turns a plain path into
/// `**/<p>` (and strips a trailing `#n`) while a value already carrying glob metacharacters passes
/// through unchanged; [`crate::glob::compile_glob`] then compiles it. `None`/empty/
/// whitespace-only `scope` compiles to `Ok(None)` — no filtering, identical to omitting it.
pub fn compile_scope(scope: Option<&str>) -> Result<Option<globset::GlobMatcher>, String> {
    match scope.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(s) => crate::glob::compile_glob(&crate::grep::path_to_glob(s))
            .map(Some)
            .map_err(|e| format!("scope error: {e}")),
    }
}

/// The generalization layer around a node: its SIMILAR cross-links — the shared-evidence
/// "related cases" written by the generalize pass — plus same-community siblings (other reasoning
/// nodes in the same connected component, top by PageRank). The target is either an explicit
/// reasoning-node `id` (copied from a `glossary` line) or a chunk `(path, n)` that resolves to
/// its Section node. Each related node renders with a `read` anchor. No links →
/// `"(no related cases)"`. (Spine chains live in `glossary`; this is the cross-case view.)
/// Top community siblings / stats examples per cluster (PageRank-ranked).
const COMMUNITY_TOP_LIMIT: usize = 8;

/// Resolve a tool's target node from either an explicit `node` id or a `(path, n)` chunk ref —
/// the shared entry-point for `related` / `neighbors` / `path`. `#0` is tolerated as `#1`
/// (models write 0 out of habit). Err holds a ready-to-return user message.
/// Resolve a tool's target node to `(id, note)`. An exact node id is used as-is (`note = None`).
/// Otherwise the string is treated as a name and resolved fuzzily via the same resolver `glossary`
/// uses — small models can't reliably reproduce a hashed id, so they may pass the label/entity
/// instead. Any such substitution returns a `note` so the caller can surface "searched X → used Y"
/// and it is never a silent swap.
///
/// `scope` (when set) narrows a fuzzy NAME resolution to candidates whose owning document matches:
/// the first in-scope hit is preferred over `resolve`'s plain best-first order, falling back to the
/// unrestricted best hit only when NONE of the candidates are in scope (so a scoped `reach` anchor
/// lookup never hard-fails just because its best-ranked namesake lives in another document). An
/// explicit node id or a `(path, n)` chunk ref is used as-is regardless of scope — the caller
/// already pinned it precisely.
fn resolve_node_ref(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    scope: Option<&globset::GlobMatcher>,
) -> Result<(String, Option<String>), String> {
    if let Some(nid) = node.filter(|s| !s.trim().is_empty()) {
        let nid = nid.trim();
        // Exact node id → use it, no note.
        if matches!(g.get_node(nid), Ok(Some(_))) {
            return Ok((nid.to_string(), None));
        }
        // Not an id we hold: treat it as a name and resolve fuzzily. Report the substitution.
        if let Ok(hits) = g.resolve(nid) {
            let chosen = match scope {
                Some(m) => hits
                    .iter()
                    .find(|h| in_scope(Some(m), owning_doc(g, h).as_deref()))
                    .cloned()
                    .or_else(|| hits.first().cloned()),
                None => hits.into_iter().next(),
            };
            if let Some(hit) = chosen {
                let label = g
                    .get_node(&hit)
                    .ok()
                    .flatten()
                    .map(|x| x.label)
                    .unwrap_or_default();
                let note =
                    format!("note: \"{nid}\" is not a node id — resolved it to {hit} ({label})");
                return Ok((hit, Some(note)));
            }
        }
        return Err(format!(
            "no node matches \"{nid}\" as an id or a name — copy an id or entity from a glossary/search line"
        ));
    }
    if let (Some(p), Some(nn)) = (path, n) {
        let nn = if nn == 0 { 1 } else { nn };
        return match idx.chunk_exists(p, nn) {
            Ok(true) => Ok((crate::graph::build::section_id(p, &nn.to_string()), None)),
            Ok(false) => Err(format!(
                "no chunk #{nn} in {p}; chunk numbers start at #1 — take it from a search/grep/read"
            )),
            Err(e) => Err(format!("resolve error: {e}")),
        };
    }
    Err("need a node id (from glossary) or a (path, n) chunk".to_string())
}

/// Prepend a resolution `note` (from [`resolve_node_ref`]) to a tool's body, so a fuzzy id
/// substitution is always visible to the caller.
fn prepend_note(note: Option<String>, body: String) -> String {
    match note {
        Some(n) => format!("{n}\n{body}"),
        None => body,
    }
}

#[cfg(test)]
pub(crate) mod testdata {
    // Only needed by the graph-gated fixtures below (`ChainSpec` via `spine_spec`, etc.) —
    // gated with them to avoid an unused-import error in a feature-off build.
    #[cfg(feature = "graph")]
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;

    // Only needed by the graph-gated fixtures below.
    #[cfg(feature = "graph")]
    use crate::graph::ontology::Ontology;
    use crate::graph::store::{Edge, GraphStore, Node, Provenance};
    use std::path::PathBuf;

    pub(crate) fn idx() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("MODULE.pdf"),
            "pdf".into(),
            "p.7".into(),
            "response timeout param equals 3000".into(),
        )])
        .unwrap();
        (d, i)
    }
    pub(crate) fn pdf_corpus() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        (d, i)
    }
    pub(crate) fn docx_corpus() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        let mut doc = rdocx::Document::new();
        doc.add_paragraph("Integration fixture paragraph one.");
        doc.add_paragraph("Integration fixture paragraph two.");
        let bytes = doc.to_bytes().unwrap();
        std::fs::write(d.path().join("report.docx"), &bytes).unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        (d, i)
    }
    pub(crate) fn prov() -> Provenance {
        Provenance {
            source_path: "d.pdf".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.8,
            created_at: 1,
        }
    }
    pub(crate) fn node(id: &str, ty: &str, label: &str) -> Node {
        Node {
            id: id.into(),
            node_type: ty.into(),
            label: label.into(),
            aliases: Vec::new(),
            prov: prov(),
        }
    }
    pub(crate) fn edge(from: &str, rel: &str, to: &str) -> Edge {
        Edge {
            from: from.into(),
            to: to.into(),
            edge_type: rel.into(),
            prov: prov(),
        }
    }
    /// A graph with one full causal spine (Symptom→Cause→Resolution) plus two SIMILAR tasks
    /// hanging off the Symptom (the generalization layer).
    pub(crate) fn reasoning_graph() -> (tempfile::TempDir, GraphStore) {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        for n in [
            node("sym:loss", "Symptom", "Bus link dropout"),
            node("cau:tsdr", "Cause", "Low respTimeout"),
            node("res:set", "Resolution", "Change respTimeout to 3000"),
            node("tsk:upd", "Task", "Update module firmware"),
            node("tsk:prog", "Task", "Program the controller"),
        ] {
            g.put_node(&n).unwrap();
        }
        for e in [
            edge("sym:loss", "CAUSED_BY", "cau:tsdr"),
            edge("cau:tsdr", "RESOLVED_BY", "res:set"),
            edge("sym:loss", "SIMILAR", "tsk:upd"),
            edge("sym:loss", "SIMILAR", "tsk:prog"),
        ] {
            g.put_edge(&e).unwrap();
        }
        (d, g)
    }
    // Only called from glossary.rs's tests, which are entirely gated with the graph feature —
    // gated with them to avoid dead code in a feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) fn spine_spec() -> ChainSpec {
        ChainSpec {
            spine_rels: vec!["CAUSED_BY".into(), "RESOLVED_BY".into()],
        }
    }
    // Only consumed by `two_component_reasoning_graph` below and by graph_nav.rs's (entirely
    // gated) tests; gated with them to avoid dead code in a feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) const REASONING_ONT: &str = r#"
[entities.Symptom]
props = ["name"]
[entities.Cause]
props = ["name"]
[entities.Resolution]
props = ["name"]
[entities.Section]
props = ["name"]
[relations.CAUSED_BY]
from = ["Symptom"]
to = ["Cause"]
[relations.RESOLVED_BY]
from = ["Cause", "Symptom"]
to = ["Resolution"]
[relations.MENTIONS]
from = ["Symptom"]
to = ["Section"]
[validation]
strict = false
[reasoning]
spines = [{ anchor = "Symptom", relations = ["CAUSED_BY", "RESOLVED_BY"] }]
closure = [["CAUSED_BY", "RESOLVED_BY", "RESOLVED_BY"]]
"#;
    // Only called from graph_nav.rs's tests, which are entirely gated with the graph feature —
    // gated with them to avoid dead code in a feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) fn two_component_reasoning_graph() -> (tempfile::TempDir, GraphStore) {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        let ont = Ontology::parse(REASONING_ONT).unwrap();
        let nodes = [
            node("sym:a", "Symptom", "Bus link dropout"),
            node("cau:a", "Cause", "Low respTimeout"),
            node("res:a", "Resolution", "Raise respTimeout"),
            node("sym:b", "Symptom", "Modbus poll timeout"),
            node("cau:b", "Cause", "Wrong baud"),
            node("res:b", "Resolution", "Change port speed"),
        ];
        let edges = [
            edge("sym:a", "CAUSED_BY", "cau:a"),
            edge("cau:a", "RESOLVED_BY", "res:a"),
            edge("sym:b", "CAUSED_BY", "cau:b"),
            edge("cau:b", "RESOLVED_BY", "res:b"),
        ];
        g.upsert(&ont, &nodes, &edges).unwrap();
        let opts = crate::graph::generalize::apply::Opts::from_ontology(&ont, 100);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();
        (d, g)
    }
    /// Add `n` distinct filler nodes so the corpus is large enough that a df=2 mention clears the
    /// `reach` salience/IDF gate (mirrors `traverse::tests::fillers`).
    // Only called from graph_nav.rs's tests, which are entirely gated with the graph feature —
    // gated with them to avoid dead code in a feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) fn reach_dnode(g: &GraphStore, id: &str, label: &str, doc: &str) {
        g.put_node(&Node {
            id: id.into(),
            node_type: "Entity".into(),
            label: label.into(),
            aliases: vec![],
            prov: Provenance {
                source_path: doc.into(),
                range: None,
                file_sig: None,
                origin: "agent".into(),
                confidence: 1.0,
                created_at: 0,
            },
        })
        .unwrap();
    }
    // Only called from graph_nav.rs's tests, which are entirely gated with the graph feature —
    // gated with them to avoid dead code in a feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) fn reach_fillers(g: &GraphStore, n: usize) {
        for i in 0..n {
            reach_dnode(
                g,
                &format!("rfiller{i}"),
                &format!("Fillerword{i}"),
                "filler.md",
            );
        }
    }
    // GRAPH_ONT / graph_prov / graph_fixture are only called from glossary.rs's tests, which
    // are entirely gated with the graph feature — gated with them to avoid dead code in a
    // feature-off build.
    #[cfg(feature = "graph")]
    pub(crate) const GRAPH_ONT: &str = r#"
[entities.Organization]
props = ["name"]
[entities.Document]
props = []
[relations.PARTY_TO]
from = ["Organization"]
to = ["Document"]
[validation]
strict = true
"#;
    #[cfg(feature = "graph")]
    pub(crate) fn graph_prov() -> Provenance {
        Provenance {
            source_path: "contract.docx".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 0,
        }
    }
    #[cfg(feature = "graph")]
    pub(crate) fn graph_fixture() -> (tempfile::TempDir, GraphStore) {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(GRAPH_ONT).unwrap();
        let org = Node {
            id: "org:acme".into(),
            node_type: "Organization".into(),
            label: "Acme Corp".into(),
            aliases: vec!["ACME".into()],
            prov: graph_prov(),
        };
        let doc = Node {
            id: "contract.docx".into(),
            node_type: "Document".into(),
            label: "contract.docx".into(),
            aliases: vec![],
            prov: graph_prov(),
        };
        let edge = Edge {
            from: "org:acme".into(),
            to: "contract.docx".into(),
            edge_type: "PARTY_TO".into(),
            prov: graph_prov(),
        };
        g.upsert(&ont, &[org, doc], &[edge]).unwrap();
        (dir, g)
    }
    /// A structural Section node grounding attribution for `owning_doc`: a reasoning node
    /// MENTIONS-ing this section is attributed to `doc`.
    pub(crate) fn section_node(id: &str, doc: &str, label: &str) -> Node {
        Node {
            id: id.into(),
            node_type: "Section".into(),
            label: label.into(),
            aliases: Vec::new(),
            prov: Provenance {
                source_path: doc.into(),
                range: None,
                file_sig: None,
                origin: "auto-structural".into(),
                confidence: 1.0,
                created_at: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testdata::*;
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;

    /// A store failure reports a tool error, not content. This pins the shared helper every
    /// tool draws that classification from — which is why it lives here, not in one tool's
    /// module: `search`, `grep`, `glob`, `fd` and `read` all end their `Err` arm with it.
    ///
    /// Staging a real tantivy `Err` means corrupting a live index, which is not portable across CI
    /// runners, so the three sites are covered by construction: each `Err` arm is the single
    /// expression `tool_failure(format!("<tool> error: {e}"))`, and this pins what that produces —
    /// the message unchanged, the flag set. `text_result` in `src/mcp.rs` turns that flag into
    /// `isError`, pinned there by `a_failed_text_tool_maps_to_is_error`.
    #[test]
    fn tool_failure_sets_the_error_flag_and_keeps_the_message() {
        for text in [
            "search error: index closed",
            "grep error: chunk walk failed",
            "glob error: chunk walk failed",
        ] {
            let out = tool_failure(text.to_string());
            assert!(out.error, "{}", out.text);
            assert_eq!(out.text, text);
            assert!(out.images.is_empty());
        }
    }

    use std::path::PathBuf;

    #[test]
    #[cfg(feature = "graph")]
    fn resolve_node_ref_prefers_explicit_node_id() {
        use crate::index::store::index_dir;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Doc\nSome text.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("fact:x", "Fact", "Some fact")).unwrap();

        // An explicit, existing node id resolves to itself with no note.
        let (id, note) = resolve_node_ref(&idx, &g, Some("fact:x"), None, None, None).unwrap();
        assert_eq!(id, "fact:x");
        assert!(note.is_none());
        // Missing both node and (path, n) is an error.
        assert!(resolve_node_ref(&idx, &g, None, None, None, None).is_err());
    }
    #[test]
    #[cfg(feature = "graph")]
    fn resolve_node_ref_fuzzy_resolves_name_and_reports_it() {
        use crate::index::store::index_dir;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Doc\nSome text.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node(
            "fact:helio",
            "Fact",
            "Heliocentrism was proposed in the 3rd century BC",
        ))
        .unwrap();

        // A weak model can't reproduce a hashed id, so it passes the name instead. It must resolve
        // to the node AND report the substitution — never a silent swap.
        let (rid, rnote) =
            resolve_node_ref(&idx, &g, Some("Heliocentrism"), None, None, None).unwrap();
        assert_eq!(rid, "fact:helio", "resolved the name to the node");
        let rnote = rnote.expect("a fuzzy substitution must be reported");
        assert!(
            rnote.contains("Heliocentrism") && rnote.contains("fact:helio"),
            "note names both the query and the chosen node: {rnote}"
        );

        // A genuine miss is an error, not a wrong node silently returned.
        assert!(resolve_node_ref(&idx, &g, Some("zzz-nope-xyz"), None, None, None).is_err());
    }
    #[test]
    fn path_hints_recover_underscored_and_mangled_basename() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        // The real (spaced) PDF, plus underscore-named siblings that mislead the model into
        // regularizing the spaced name and — separately — mistyping one word's ending.
        for p in [
            "Updated manuals/Guide for setup and programming ACME PLC_v_1_12.pdf",
            "v_3.0/1_1_overview.htm",
            "v_3.0/2_2_appearance.htm",
        ] {
            i.write_chunks(&[Chunk::labelled(
                PathBuf::from(p),
                "pdf".into(),
                "p.1".into(),
                "x".into(),
            )])
            .unwrap();
        }
        // Model swapped spaces for underscores AND mistyped programming → programing;
        // the literal `*base*` glob finds nothing, so the token-overlap fallback must still name
        // the real file (7 of 8 tokens overlap).
        let hint = document_path_hints(
            &i,
            "Updated manuals/Guide_for_setup_and_programing_ACME_PLC_v_1_12.pdf",
        );
        assert!(
            hint.contains("Guide for setup and programming ACME PLC_v_1_12.pdf"),
            "token-overlap hint should surface the real spaced file: {hint}"
        );
        // A basename that shares no real tokens with any indexed doc yields no suggestion.
        assert_eq!(document_path_hints(&i, "totally_unrelated_xyzzy.txt"), "");
    }
    #[test]
    fn node_ref_section_renders_bare_path_ord_when_label_empty() {
        let n = section_node("d.pdf#5", "d.pdf", "");
        assert_eq!(node_ref(&n).as_deref(), Some("d.pdf#5"));
    }
    #[test]
    fn node_ref_section_renders_path_ord_label_when_label_present() {
        let n = section_node("d.md#2", "d.md", "Introduction");
        assert_eq!(node_ref(&n).as_deref(), Some("d.md#2 · Introduction"));
    }
}
