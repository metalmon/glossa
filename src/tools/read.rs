//! The `read` tool: a chunk, a notebook note, or a graph node's evidence.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

/// Collect `(attribution, path, ord)` for every section node `nid` MENTIONS, de-duplicated via `seen`.
fn gather_mentions(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    nid: &str,
    attr: &str,
    seen: &mut std::collections::HashSet<(String, u64)>,
    out: &mut Vec<(String, String, u64)>,
) -> anyhow::Result<()> {
    for e in g.outgoing(nid).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Some((p, frag)) = e.to.split_once('#') {
            if let Ok(ord) = frag.parse::<u64>() {
                // A failing probe is NOT "that chunk is absent". `chunk_exists` fails when the
                // index itself cannot be searched, and the same searcher serves every probe in
                // this loop — so one failure means the whole evidence set is unknowable, not that
                // one mention went missing. Swallowing it returned a thin glossary that looks
                // complete, which is the worst of the three outcomes: a loud error is recoverable,
                // a thin-but-honest set would be too, a thin set claiming to be whole is not.
                if idx.chunk_exists(p, ord)? && seen.insert((p.to_string(), ord)) {
                    out.push((attr.to_string(), p.to_string(), ord));
                }
            }
        }
    }
    Ok(())
}
/// Resolve a graph node handle the model appended to a `read` path. Accepts the exact id
/// (`res:4506ffa9`) and, when the `<abbrev>:` prefix was dropped (`4506ffa9`), a unique suffix match
/// against `*:<handle>`. Returns `None` when nothing matches or the bare suffix is ambiguous (two
/// nodes share the hash tail), so a guess never reads the wrong node.
fn resolve_node_handle(
    g: &crate::graph::store::GraphStore,
    handle: &str,
) -> Option<crate::graph::store::Node> {
    let handle = handle.trim();
    if handle.is_empty() {
        return None;
    }
    if let Ok(Some(n)) = g.get_node(handle) {
        return Some(n);
    }
    // Prefix dropped: match an id ending in ":<handle>", but only when the handle carries no ':'
    // of its own and the match is unambiguous.
    if !handle.contains(':') {
        if let Ok(nodes) = g.all_nodes() {
            let needle = format!(":{handle}");
            let mut hits = nodes.into_iter().filter(|n| n.id.ends_with(&needle));
            let first = hits.next();
            if hits.next().is_none() {
                return first;
            }
        }
    }
    None
}
/// Omnivorous read of a graph NODE: the node's own line, plus every chunk it AND its 1-hop reasoning
/// neighbours MENTION — each labelled with where it came from. Reading a Resolution gives its fix
/// chunk; reading a Symptom also pulls the Cause/Resolution evidence one hop along the chain.
/// An index failure while collecting a node's evidence is reported, not absorbed — see the comment
/// in [`gather_mentions`] for why a thin-but-confident evidence set is the worst outcome.
fn evidence_error(e: anyhow::Error) -> ToolOut {
    tool_failure(format!("read error: {e}"))
}
fn read_node(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: crate::graph::store::Node,
) -> ToolOut {
    let mut seen = std::collections::HashSet::new();
    let mut chunks: Vec<(String, String, u64)> = Vec::new();
    // the node's own evidence
    if let Err(e) = gather_mentions(idx, g, &node.id, "MENTIONS", &mut seen, &mut chunks) {
        return evidence_error(e);
    }
    let label_of = |nid: &str| {
        g.get_node(nid)
            .ok()
            .flatten()
            .map(|n| n.label)
            .unwrap_or_else(|| nid.to_string())
    };
    // 1-hop reasoning neighbours (outgoing →, incoming ←), skipping the MENTIONS-to-section links.
    for e in g.outgoing(&node.id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS && !e.to.contains('#') {
            if let Err(err) = gather_mentions(
                idx,
                g,
                &e.to,
                &format!("via → {} {}", e.edge_type, label_of(&e.to)),
                &mut seen,
                &mut chunks,
            ) {
                return evidence_error(err);
            }
        }
    }
    for e in g.incoming(&node.id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS && !e.from.contains('#') {
            if let Err(err) = gather_mentions(
                idx,
                g,
                &e.from,
                &format!("via ← {} {}", e.edge_type, label_of(&e.from)),
                &mut seen,
                &mut chunks,
            ) {
                return evidence_error(err);
            }
        }
    }
    let mut text = format!("{}  [{}]  {}", node.id, node.node_type, node.label);
    if let Ok(Some(v)) = g.validity_for(&node.id) {
        let from_disp = v.valid_from_raw.as_deref().unwrap_or("(open)");
        let to_disp = v.valid_to_raw.as_deref().unwrap_or("(open)");
        let now = crate::graph::temporal::epoch_to_rfc3339((crate::trace::now_ms() / 1000) as i64);
        let superseded = g
            .incoming(&node.id)
            .unwrap_or_default()
            .iter()
            .any(|e| e.edge_type == "SUPERSEDES");
        let status = crate::graph::temporal::status(
            v.valid_from.as_deref(),
            v.valid_to.as_deref(),
            superseded,
            &now,
        );
        let status_str = match status {
            crate::graph::temporal::Status::Future => "future",
            crate::graph::temporal::Status::Current => "current",
            crate::graph::temporal::Status::Expired => "expired",
            crate::graph::temporal::Status::Superseded => "superseded",
        };
        text.push_str(&format!(
            "\nvalid:  {from_disp} .. {to_disp}\nstatus: {status_str}"
        ));
    }
    if chunks.is_empty() {
        text.push_str("\n(no source chunk linked to this node)");
    }
    let mut images = Vec::new();
    for (attr, p, ord) in &chunks {
        if let Ok(Some(c)) = idx.read_chunk_by_ord(p, *ord) {
            text.push_str(&format!(
                "\n\n── {attr} · {p}#{ord} ──\n{}",
                format_chunk_body(*ord, &c.body)
            ));
        }
        images.extend(
            crate::read::extract_images(&idx.doc_file(p), *ord, usize::MAX).unwrap_or_default(),
        );
    }
    ToolOut {
        text,
        images,
        error: false,
    }
}
/// Split a copy-ready `path#<digits>` chunk reference into its document path and chunk ordinal.
///
/// Public because a host that checks a reference BEFORE calling `read` — "is this inside a folder
/// the user included?" — has to split it the same way, and a second implementation diverges. One
/// already did: on `Док/а.md#1a` glossa says "a path with no anchor" and an embedder said "error".
///
/// The rule, exactly, so it can be matched rather than guessed:
/// - the split is the LAST `#`, which is what makes paths containing spaces or `#` safe;
/// - the character after it must be an ASCII digit, and the WHOLE remainder must parse as a `u64`;
/// - anything else is `None` — not an error. `C#_notes.md` and `а.md#1a` are both just paths.
///
/// Mirrors `store::strip_section_anchor`'s digit-only rule, and returns the path with the anchor
/// stripped by that same function, so the two never disagree.
pub fn parse_path_anchor(path: &str) -> Option<(String, u64)> {
    let pos = path.rfind('#')?;
    if !path[pos + 1..].starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let n: u64 = path[pos + 1..].parse().ok()?;
    Some((crate::index::store::strip_section_anchor(path), n))
}
/// How much of an OCR note a single page's read may carry. The note is the whole document's text
/// layer in one piece, so this is a window onto it, not the thing itself — the reply says so and
/// names the note so the rest is one call away. Sized to be useful on a page-sized scan while
/// staying far below what a long volume would otherwise dump into a reader's context.
#[cfg(feature = "notebook")]
const OCR_SUBSTITUTE_MAX: usize = 8000;
/// The text to serve in place of a page that has no extractable text, when the document's OCR note
/// exists. `None` when there is no note (or no notebook feature), leaving the bare marker.
///
/// Labelled on purpose: the note is notebook content covering the WHOLE document, not this page's
/// extracted text, and a reader that cannot tell the two apart would cite a page for a sentence
/// that may sit twenty pages away.
#[cfg(feature = "notebook")]
fn ocr_substitute(root: &std::path::Path, idx: &DocIndex, doc: &str) -> Option<String> {
    let note = crate::notebook::resolve_note_by_document(root, idx, doc, "ocr.md").ok()?;
    if !note.abs_path.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(&note.abs_path).ok()?;
    let rel = &note.rel_path;
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let shown: String = text.chars().take(OCR_SUBSTITUTE_MAX).collect();
    let tail = if shown.chars().count() < text.chars().count() {
        format!("\n… truncated — read `{rel}` for the whole text layer")
    } else {
        String::new()
    };
    Some(format!(
        "(no extractable text on this page — showing the document's text layer from `{rel}`, \
         which covers the WHOLE document, not this page)\n{shown}{tail}"
    ))
}
/// Without the `notebook` feature there is no note space to read from.
#[cfg(not(feature = "notebook"))]
fn ocr_substitute(_root: &std::path::Path, _idx: &DocIndex, _doc: &str) -> Option<String> {
    None
}
/// Human-readable body for a chunk whose stored text may be empty (blank PDF page).
pub fn format_chunk_body(ord: u64, body: &str) -> String {
    if body.trim().is_empty() {
        format!("(page #{ord} — {NO_TEXT_FRAGMENT})")
    } else {
        body.to_string()
    }
}
/// Read chunk `n` of `path`: full stored body + a unified prev/next footer, plus extracted images
/// (empty if the source file is absent — body still comes from the index). No truncation. Omnivorous:
/// if `path` is a graph NODE id, returns that node + its (1-hop) evidence chunks (see `read_node`).
/// Also serves notebook files (feature-gated): a doc-scoped path like `<doc>/<file>` is probed
/// against the agent's on-disk notebook before falling through to the corpus read below.
pub fn read(
    root: &std::path::Path,
    idx: &DocIndex,
    graph: Option<&crate::graph::store::GraphStore>,
    path: &str,
    n: u64,
    page_image: bool,
    trace: &TraceLog,
) -> ToolOut {
    // The canonical copy-ready chunk reference every search/grep/read result leads with is the
    // single token `path#n`. A model that copies it verbatim passes it here as `path` with no
    // separate `n` — parse the trailing `#<digits>` anchor and prefer its ordinal over the `n`
    // arg (a real second arg is still honored when `path` carries no anchor), then strip the
    // anchor so downstream resolution sees a clean document path.
    let owned_path;
    let (path, n) = match parse_path_anchor(path) {
        Some((stripped, anchored_n)) => {
            owned_path = stripped;
            (owned_path.as_str(), anchored_n)
        }
        None => (path, n),
    };
    #[cfg(feature = "notebook")]
    if looks_like_notebook_path(path) {
        if page_image {
            return ToolOut {
                text: format!("page_image is only supported for PDF (got {path})"),
                ..Default::default()
            };
        }
        if let Ok((rel, body)) = crate::notebook::read_note(root, idx, path) {
            trace.log(
                "read",
                json!({ "notebook": path }),
                json!({ "notebook": rel }),
            );
            return ToolOut {
                text: format!("{rel}\n{body}"),
                ..Default::default()
            };
        }
    }
    // Omnivorous: a REASONING node id off a glossary line reads as the node + its evidence. A
    // structural node id IS a document path (e.g. a Document's id is its path), so it falls through
    // to the normal document read below.
    if let Some(g) = graph {
        if let Ok(Some(node)) = g.get_node(path) {
            if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                if page_image {
                    return ToolOut {
                        text: format!("page_image is only supported for PDF (got {path})"),
                        ..Default::default()
                    };
                }
                trace.log("read", json!({ "node": path }), json!({ "node": path }));
                return read_node(idx, g, node);
            }
        }
        // Tolerant: the model sometimes appends a graph node handle to a document path
        // (`doc.pdf#res:4506ffa9`, or with the `<abbrev>:` prefix dropped as `doc.pdf#4506ffa9`) —
        // a normal chunk read can't find that, so resolve the trailing `#handle` to its node and
        // read that node (its grounded chunk) instead of failing. A numeric `#n` is a real page and
        // is left to the document read below.
        if let Some((_, suffix)) = path.rsplit_once('#') {
            let numeric = !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit());
            if !numeric {
                if let Some(node) = resolve_node_handle(g, suffix) {
                    if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                        // Mirror the raw-node-id path above: a node render has no page image.
                        if page_image {
                            return ToolOut {
                                text: format!("page_image is only supported for PDF (got {path})"),
                                ..Default::default()
                            };
                        }
                        trace.log(
                            "read",
                            json!({ "node_via_hash": path }),
                            json!({ "node": node.id }),
                        );
                        return read_node(idx, g, node);
                    }
                }
            }
        }
    }
    // Try the exact path first. If the document isn't found, the model may have mangled the path
    // (e.g. collapsed a double space when copying it) — resolve it tolerantly and retry once.
    let (path, chunk, resolved_ord): (String, _, u64) = match idx.read_chunk_by_ord(path, n) {
        Ok(Some(c)) => (path.to_string(), c, n),
        Ok(None) => match idx.last_chunk_ord(path) {
            // Document exists; the chunk number is out of range. Rather than return an error a
            // small model loops on (it reuses a chunk number from another doc — a 1-chunk file
            // has no #3), CLAMP to the valid range and read that chunk. Its own header shows the
            // real ordinal, so the model sees what it actually got.
            Ok(Some(max)) => {
                let ord = n.clamp(1, max);
                match idx.read_chunk_by_ord(path, ord) {
                    Ok(Some(c)) => (path.to_string(), c, ord),
                    _ => return ToolOut {
                        text: format!("no chunk #{n} in {path} — this document has {max} chunks (read #1..#{max})"),
                        ..Default::default()
                    },
                }
            }
            // No exact path match — try a tolerant resolve, then retry once.
            Ok(None) => match idx.canonical_document_path(path) {
                Some(real) => match idx.read_chunk_by_ord(&real, n) {
                    Ok(Some(c)) => (real, c, n),
                    _ => {
                        let text = match idx.last_chunk_ord(&real) {
                            Ok(Some(max)) => format!("no chunk #{n} in {real} — this document has {max} chunks (read #1..#{max})"),
                            _ => path_not_found(idx, path),
                        };
                        return ToolOut {
                            text,
                            ..Default::default()
                        };
                    }
                },
                None => {
                    return ToolOut {
                        text: path_not_found(idx, path),
                        ..Default::default()
                    }
                }
            },
            Err(e) => {
                return tool_failure(format!(
                    "no chunk #{n} in {path} (range lookup failed: {e})"
                ))
            }
        },
        Err(e) => return tool_failure(format!("read error: {e}")),
    };
    let path = path.as_str();
    trace.log("read", json!({"path": path, "n": n}), json!({"path": path}));
    let doc_path = idx.doc_file(path);
    if page_image {
        let ext = doc_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext != "pdf" {
            return ToolOut {
                text: format!("page_image is only supported for PDF (got {path})"),
                ..Default::default()
            };
        }
        let images = match crate::read::render_pdf_page(&doc_path, resolved_ord) {
            Ok(Some(img)) => vec![img],
            _ => Vec::new(),
        };
        // The ext check above has already answered "no page image applies here". Reaching this
        // point means the document IS a PDF and its page still would not render — the file moved,
        // was truncated, or the renderer choked. That is a failure, and it goes back as one.
        //
        // For some PDFs this is a STANDING state, not a one-off: `render_pdf_page` folds a
        // `render_page` Err into `Ok(None)`, so a document whose text extracts fine but whose
        // content stream the renderer cannot draw errors on every page, on every call, for as long
        // as it is indexed. That is the honest answer — the image genuinely never comes — and the
        // chunk text below is what keeps such a document readable rather than merely broken.
        //
        // It carries the chunk text anyway: the body comes from the index, not from the missing
        // file, so we HAVE what the agent asked to read and dropping it bought nothing. The agent
        // gets the content it can use plus an unambiguous signal that the image did not come.
        if images.is_empty() {
            return ToolOut {
                text: format!(
                    "page_image: failed to render {path}#{resolved_ord} — returning the chunk text instead\n── {path}#{resolved_ord} ──\n{}",
                    format_chunk_body(resolved_ord, &chunk.body)
                ),
                images,
                error: true,
            };
        }
        return ToolOut {
            text: format!("page_image {path}#{resolved_ord}"),
            images,
            error: false,
        };
    }
    let footer = match (chunk.prev, chunk.next) {
        (Some(p), Some(nx)) => format!("\n\n‹ prev {path}#{p} · next {path}#{nx} ›"),
        (None, Some(nx)) => format!("\n\n‹ start of document · next {path}#{nx} ›"),
        (Some(p), None) => format!("\n\n‹ prev {path}#{p} · end of document ›"),
        (None, None) => String::new(),
    };
    let images =
        crate::read::extract_images(&doc_path, resolved_ord, usize::MAX).unwrap_or_default();
    let body = format_chunk_body(resolved_ord, &chunk.body);
    // A page with no text layer is where a reader gives up, and it is also where the corpus most
    // often DOES hold the answer: a scanned document's text lives in its `ocr.md` note — a separate
    // space that nothing here used to point at, so the only route to it was for the model to think
    // of `fd` on its own. Serve that text here instead of the emptiness (owner's call).
    //
    // Two things make the substitution honest rather than a swap. It is LABELLED, because the note
    // is notebook content, not this document's extracted text, and a node that grounds to this
    // chunk still grounds to a body whose real state is "no extractable text". And it is capped,
    // because the note holds the WHOLE document's text layer as one piece (see the comment in
    // `fdq::sources`), not this page's — so on a long scan an uncapped substitution would answer a
    // one-page read with the entire volume.
    let body = if body.contains(NO_TEXT_FRAGMENT) {
        ocr_substitute(root, idx, path).unwrap_or(body)
    } else {
        body
    };
    // Lead with THIS chunk's own copy-ready `path#n` — the token to reuse as a node's source_path
    // or to `read` again. Without it a reader only sees the prev/next footer and has to infer the
    // current ref (the number between them).
    // Name the substitution when the clamp above actually moved the ordinal. The header alone
    // implies it, but only to a reader who compares it against what they asked for — a caller
    // validating a locator by "did the read succeed?" gets a false confirmation and treats a bogus
    // `path#N` as real. (That is not hypothetical: it nearly wrote unreachable golds into the eval
    // dataset, which would have depressed FCR for a reason unrelated to retrieval.) The clamp
    // itself stays: erroring here is what makes a small model loop.
    let clamp_note = if resolved_ord != n {
        format!("note: #{n} is out of range for this document — showing #{resolved_ord} instead\n")
    } else {
        String::new()
    };
    ToolOut {
        text: format!(
            "{clamp_note}── {path}#{resolved_ord} ──\n{}{}",
            body, footer
        ),
        images,
        error: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use crate::trace::TraceLog;
    use std::path::PathBuf;

    use crate::graph::store::GraphStore;
    // `Edge`/`Node` are only used by the gated `read_reasoning_node_id_unchanged` test below.
    #[cfg(feature = "graph")]
    use crate::graph::store::{Edge, Node};
    use crate::tools::testdata::*;

    /// A corpus whose PATH is Cyrillic and contains a space, round-tripping search -> ref -> read.
    ///
    /// Every path in this suite was ASCII until now; the Cyrillic we had lived in document TEXT,
    /// which exercises the tokenizer and nothing about path handling. The embedder (Volt) reported
    /// the gap from the field: its corpora sit at Cyrillic roots with human-chosen labels, and its
    /// first run broke on a reference like `Договоры/договор поставки.md#1` — not in the index, but
    /// in the code that PARSES the reference afterwards, because it split on whitespace. Ours
    /// splits on the last `#` (`parse_path_anchor`), which is space-safe; this test pins that, and
    /// pins that a Cyrillic directory name survives indexing and comes back as a usable reference.
    /// The published contract of [`parse_path_anchor`], pinned case by case because a second
    /// implementation now has to match it. The cases that actually diverged, or would: a bare
    /// path, a `#` that is part of the FILENAME, and a tail that starts with a digit but is not a
    /// number — the last is what an embedder turned into an error while glossa reads it as a plain
    /// path.
    #[test]
    fn the_published_anchor_rule_is_last_hash_then_a_whole_number() {
        assert_eq!(
            parse_path_anchor("Договоры/договор поставки.md#1"),
            Some(("Договоры/договор поставки.md".to_string(), 1)),
            "a space in the path is irrelevant: the split is the LAST #"
        );
        assert_eq!(
            parse_path_anchor("a#b/c.md#12"),
            Some(("a#b/c.md".to_string(), 12)),
            "an earlier # belongs to the path"
        );
        assert_eq!(parse_path_anchor("Док/а.md"), None, "no anchor at all");
        assert_eq!(
            parse_path_anchor("C#_notes.md"),
            None,
            "a # inside a filename is not an anchor"
        );
        assert_eq!(
            parse_path_anchor("Док/а.md#1a"),
            None,
            "starts with a digit but is not a number: a path, NOT an error"
        );
        assert_eq!(
            parse_path_anchor("Док/а.md#"),
            None,
            "an empty anchor is not an anchor"
        );
    }

    #[test]
    fn a_cyrillic_path_with_a_space_round_trips_from_search_into_read() {
        let d = tempfile::tempdir().unwrap();
        let sub = d.path().join("Подпапка с пробелом");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(
            sub.join("смета №7.md"),
            "# Смета

вертоград подрядчику на территорию
",
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        // Indexed at all: a Cyrillic directory + file name must reach the term dictionary.
        let found = crate::tools::search::answer(
            &i,
            &d.path().join(".glossa"),
            "вертоград",
            10,
            None,
            None,
            &TraceLog::disabled(),
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &crate::index::worker::Worker::inline(
                    crate::index::worker::single_root(d.path()),
                    d.path().to_path_buf(),
                ),
                budget: std::time::Duration::from_millis(0),
            },
        );
        assert_eq!(
            found.failed,
            None,
            "search must not fail: {found:?}",
            found = found.failed
        );
        assert_eq!(
            found.hits.len(),
            1,
            "one hit expected, got {:?}",
            found.hits.len()
        );
        assert!(
            found.hits[0].path.contains("смета"),
            "the hit must name the Cyrillic file: {}",
            found.hits[0].path
        );

        // The copy-ready reference a model pastes back, space and all.
        let reference = "Подпапка с пробелом/смета №7.md#1";
        let out = read(
            d.path(),
            &i,
            None,
            reference,
            0,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            out.text.contains("вертоград"),
            "the reference must resolve to the chunk body: {}",
            out.text
        );
    }

    #[test]
    fn read_page_image_returns_pdf_page_jpeg_without_chunk_body() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(out.text, "page_image sample.pdf#1");
        assert!(!out.text.contains("glossa sample"));
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].mime, "image/jpeg");
        assert!(out.images[0].bytes.starts_with(b"\xff\xd8"));
        assert!(!out.error, "a rendered page is not a failure");
    }
    /// A file-backed failure must not come back looking like a value: the agent cannot tell a
    /// failure note from an answer, and a weak reader relays it as one.
    #[test]
    fn read_page_image_render_failure_is_a_tool_error_that_still_carries_the_chunk_text() {
        let (d, i) = pdf_corpus();
        // The index keeps the chunk text; the file the renderer needs is gone.
        std::fs::remove_file(d.path().join("sample.pdf")).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert!(
            out.error,
            "an unrenderable page is a tool error: {}",
            out.text
        );
        assert!(out.images.is_empty());
        assert!(
            out.text
                .starts_with("page_image: failed to render sample.pdf#1"),
            "{}",
            out.text
        );
        // Error WITH text: the body came from the index, not the missing file, so there is no
        // reason to drop what the agent asked to read.
        assert!(out.text.contains("glossa sample"), "{}", out.text);
    }
    /// An index read that failed is broken, not a value — the same classification the file-backed
    /// failures get. `evidence_error` is the node-evidence site (`gather_mentions` returning Err);
    /// `tool_failure` is the classifier the two in-line index arms of `read` return through (a
    /// range lookup and a chunk read that came back Err), neither of which can be staged portably
    /// without corrupting a live tantivy index.
    #[test]
    fn an_index_read_failure_is_a_tool_error_not_an_answer() {
        let out = evidence_error(anyhow::anyhow!("searcher unavailable"));
        assert!(out.error, "{}", out.text);
        assert_eq!(out.text, "read error: searcher unavailable");
        assert!(out.images.is_empty());

        let out = tool_failure("no chunk #3 in a.pdf (range lookup failed: io)".into());
        assert!(out.error, "{}", out.text);
        assert_eq!(out.text, "no chunk #3 in a.pdf (range lookup failed: io)");
    }
    /// The tolerant arms are NOT failures: an out-of-range ordinal clamps and a mangled path gets
    /// did-you-mean hints, both deliberately recoverable in-band. Erroring there is what makes a
    /// small model loop, so the new flag must not leak onto them.
    #[test]
    fn the_tolerant_read_arms_stay_content_not_errors() {
        let (d, i) = pdf_corpus();
        let t = TraceLog::disabled();

        let clamped = read(d.path(), &i, None, "sample.pdf", 99, false, &t);
        assert!(clamped.text.contains("out of range"), "{}", clamped.text);
        assert!(!clamped.error, "a clamp is a value, not a failure");

        let unknown = read(d.path(), &i, None, "nope.pdf", 1, false, &t);
        assert!(
            unknown.text.contains("no document indexed"),
            "{}",
            unknown.text
        );
        assert!(!unknown.error, "a wrong path is guidance, not a failure");
    }
    /// A page with no text layer serves its document's OCR note instead, when one exists. Without
    /// this the reader sees only "no extractable text" and has to invent the idea of looking for a
    /// note — the text is right there in the notebook, addressed `<doc>/ocr.md`.
    #[cfg(feature = "notebook")]
    #[test]
    fn read_empty_page_serves_the_ocr_text_layer_when_there_is_one() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("scan.pdf"),
            "pdf".into(),
            "p.1".into(),
            String::new(), // a scanned page: addressable, no text layer
        )])
        .unwrap();
        let t = TraceLog::disabled();

        // No note yet: the body says what it is, and promises nothing that does not exist.
        let before = read(d.path(), &i, None, "scan.pdf", 1, false, &t).text;
        assert!(
            before.contains(NO_TEXT_FRAGMENT),
            "empty page still says so: {before}"
        );
        assert!(
            !before.contains("ocr.md"),
            "nothing to point at, so nothing is offered: {before}"
        );

        crate::notebook::note(d.path(), &i, "scan.pdf", "ocr.md", "recognised text", false);
        let after = read(d.path(), &i, None, "scan.pdf", 1, false, &t).text;
        assert!(
            after.contains("recognised text"),
            "serves the text layer instead of the emptiness: {after}"
        );
        assert!(
            after.contains("scan.pdf/ocr.md"),
            "names where it came from: {after}"
        );
        assert!(
            after.contains("WHOLE document"),
            "and says the text is not this page's: {after}"
        );
    }
    /// The substitution is a window, not the note: an OCR layer is the whole document in one piece,
    /// so a one-page read must not answer with an entire volume.
    #[cfg(feature = "notebook")]
    #[test]
    fn read_caps_the_ocr_substitution_and_says_where_the_rest_is() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("big.pdf"),
            "pdf".into(),
            "p.1".into(),
            String::new(),
        )])
        .unwrap();
        // A filler letter that appears nowhere in the substitution's own labels, so counting it
        // measures the cap and nothing else.
        let long = "z".repeat(OCR_SUBSTITUTE_MAX + 500);
        crate::notebook::note(d.path(), &i, "big.pdf", "ocr.md", &long, false);
        let out = read(
            d.path(),
            &i,
            None,
            "big.pdf",
            1,
            false,
            &TraceLog::disabled(),
        )
        .text;
        assert!(out.contains("truncated"), "says it is cut");
        assert!(
            out.matches('z').count() == OCR_SUBSTITUTE_MAX,
            "and cuts at the cap, not before or after"
        );
        assert!(
            out.contains("big.pdf/ocr.md"),
            "pointing at the note for the rest"
        );
    }
    #[test]
    fn read_page_image_clamps_out_of_range_ord_to_last_page() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            99,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(out.text, "page_image sample.pdf#1");
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].mime, "image/jpeg");
    }
    /// An out-of-range ord is clamped on purpose (erroring makes a small model loop), but the
    /// substitution must be NAMED, not merely implied by the header. A caller validating a
    /// `path#N` locator by "did the read succeed?" otherwise gets a false confirmation and treats
    /// a bogus reference as real.
    #[test]
    fn read_names_the_clamp_when_the_ord_was_out_of_range() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("one.md"), b"# Only\nsingle chunk body\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "one.md",
            99,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            out.text.contains("#99 is out of range"),
            "the clamp must be stated, not inferred: {}",
            out.text
        );
        assert!(
            out.text.contains("showing #1 instead"),
            "and it must say what was served instead: {}",
            out.text
        );
        assert!(out.text.contains("── one.md#1 ──"), "{}", out.text);

        // An in-range read stays byte-identical to before — no note, nothing prepended.
        let ok = read(
            d.path(),
            &i,
            None,
            "one.md",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            ok.text.starts_with("── one.md#1 ──"),
            "a valid read must not gain a note: {}",
            ok.text
        );
    }
    /// A non-PDF chunk has no page image to give: the tool does not apply. That stays plain
    /// content — turning it into a failure would be the same defect wearing the other hat.
    #[test]
    fn read_page_image_on_a_non_pdf_is_not_applicable_not_an_error() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("sample.md"), b"# Sample\nglossa sample\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.md",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(
            out.text,
            "page_image is only supported for PDF (got sample.md)"
        );
        assert!(out.images.is_empty());
        assert!(!out.error, "not applicable is not a failure");
    }
    #[test]
    fn read_empty_pdf_page_returns_success_with_label() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.1".into(),
                "alpha".into(),
            ),
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.2".into(),
                String::new(),
            ),
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.3".into(),
                "charlie".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "d.pdf", 2, false, &t);
        assert!(!out.text.contains("no chunk"), "must succeed: {}", out.text);
        assert!(out.text.contains("(page #2"), "blank label: {}", out.text);
        assert!(
            out.text.contains("prev d.pdf#1") && out.text.contains("next d.pdf#3"),
            "footer: {}",
            out.text
        );
    }
    #[cfg(feature = "notebook")]
    #[test]
    fn read_serves_notebook_file_by_doc_scoped_path() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        // The notebook resolves a note's doc-scoped path against an INDEXED document (same
        // validation `note`/`ls` use), so register the doc before writing a note under it.
        let doc = "some_std.docx";
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from(doc),
            "docx".into(),
            "p.1".into(),
            "placeholder".into(),
        )])
        .unwrap();
        // create a notebook file under the doc's mirror
        crate::notebook::note(dir.path(), &idx, doc, "sizes.csp", "D\n50\n63\n", false);
        let out = read(
            dir.path(),
            &idx,
            None,
            "some_std.docx/sizes.csp",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            out.text.contains("50") && out.text.contains("63"),
            "got: {}",
            out.text
        );
        // a non-notebook, non-corpus path still errors as before
        let miss = read(
            dir.path(),
            &idx,
            None,
            "no/such/thing",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            miss.text.contains("no document indexed") || miss.text.contains("not found"),
            "got: {}",
            miss.text
        );
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_of_node_shows_validity_and_status() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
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
        let out = read(_d.path(), &i, Some(&g), "sym:loss", 1, false, &t);
        assert!(
            out.text.contains("valid:  2020-01-01 .. 2023-12-31"),
            "{}",
            out.text
        );
        // "now" (real system time) is long past the 2023-12-31 valid_to.
        assert!(out.text.contains("status: expired"), "{}", out.text);
    }
    #[test]
    fn read_of_node_without_validity_row_omits_status() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = read(_d.path(), &i, Some(&g), "sym:loss", 1, false, &t);
        assert!(!out.text.contains("valid:"), "{}", out.text);
        assert!(!out.text.contains("status:"), "{}", out.text);
    }
    #[test]
    #[cfg(feature = "graph")]
    fn resolve_node_handle_exact_and_unique_suffix() {
        let (_gd, g) = reasoning_graph();
        // exact id
        let exact = resolve_node_handle(&g, "res:set").expect("exact id resolves");
        assert_eq!(exact.id, "res:set");
        // bare suffix with the "<abbrev>:" prefix dropped, unambiguous
        let by_suffix = resolve_node_handle(&g, "set").expect("unique suffix resolves");
        assert_eq!(by_suffix.id, "res:set");
    }
    #[test]
    fn resolve_node_handle_ambiguous_suffix_is_none() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&node("res:dup", "Resolution", "A resolution"))
            .unwrap();
        g.put_node(&node("sym:dup", "Symptom", "A symptom"))
            .unwrap();
        assert!(resolve_node_handle(&g, "dup").is_none());
    }
    #[test]
    fn resolve_node_handle_no_match_and_empty_are_none() {
        let (_gd, g) = reasoning_graph();
        assert!(resolve_node_handle(&g, "nope").is_none());
        assert!(resolve_node_handle(&g, "").is_none());
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_resolves_node_handle_appended_to_path() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let direct = read(_d.path(), &i, Some(&g), "res:set", 1, false, &t);
        assert!(direct.text.contains("res:set"), "{}", direct.text);
        let via_handle = read(
            _d.path(),
            &i,
            Some(&g),
            "whatever.pdf#res:set",
            1,
            false,
            &t,
        );
        assert!(
            via_handle.text.contains("res:set") && via_handle.text.contains("Change respTimeout"),
            "{}",
            via_handle.text
        );
        // the #handle route and the direct node id route land on the exact same render
        assert_eq!(direct.text, via_handle.text);
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_leaves_numeric_page_suffix_to_document() {
        let (_d, i) = idx();
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        // A node whose id ends in a digit-only tail: a bare "#3" WOULD suffix-match ":3" if the
        // numeric guard were absent, so this fixture makes the guard load-bearing (the test would
        // fail if the guard were deleted, instead of passing vacuously).
        g.put_node(&node("res:3", "Resolution", "Numeric tail node"))
            .unwrap();
        let t = TraceLog::disabled();
        // whatever.pdf doesn't exist in this corpus — a numeric #3 must be treated as a page
        // anchor on the (missing) document, never hijacked into the res:3 node render.
        let out = read(_d.path(), &i, Some(&g), "whatever.pdf#3", 1, false, &t);
        assert!(
            !out.text.contains("Numeric tail node"),
            "numeric #n must not hijack a node: {}",
            out.text
        );
        // The SAME node is reachable by its non-numeric handle — proving the miss above is the
        // numeric guard, not a resolution failure.
        let via_handle = read(_d.path(), &i, Some(&g), "whatever.pdf#res:3", 1, false, &t);
        assert!(
            via_handle.text.contains("Numeric tail node"),
            "a non-numeric handle to the same node must resolve: {}",
            via_handle.text
        );
    }
    #[test]
    fn read_does_not_hijack_structural_node_suffix() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        g.put_node(&node("term:foo", "Term", "Some term")).unwrap();
        let t = TraceLog::disabled();
        let out = read(
            _d.path(),
            &i,
            Some(&g),
            "whatever.pdf#term:foo",
            1,
            false,
            &t,
        );
        assert!(
            !out.text.contains("Some term"),
            "a structural node (Term) must not be hijacked via #handle: {}",
            out.text
        );
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_is_omnivorous_over_reasoning_node_ids() {
        let (_d, i) = idx(); // MODULE.pdf's only chunk (ord=1) = "response timeout param equals 3000"
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        g.put_node(&node("res:fix", "Resolution", "Change respTimeout to 3000"))
            .unwrap();
        g.put_edge(&edge("res:fix", "MENTIONS", "MODULE.pdf#1"))
            .unwrap();
        let t = TraceLog::disabled();
        // reading the NODE id returns the node line + the evidence chunk it MENTIONS, attributed.
        let out = read(_d.path(), &i, Some(&g), "res:fix", 1, false, &t).text;
        assert!(
            out.contains("[Resolution]") && out.contains("Change respTimeout"),
            "node header: {out}"
        );
        assert!(
            out.contains("── MENTIONS · MODULE.pdf#1 ──"),
            "attributed evidence header: {out}"
        );
        assert!(
            out.contains("response timeout param equals 3000"),
            "evidence body: {out}"
        );
        // a plain doc path still reads the chunk (not treated as a node).
        let doc = read(_d.path(), &i, Some(&g), "MODULE.pdf", 1, false, &t).text;
        assert!(
            doc.contains("response timeout param equals 3000") && !doc.contains("── MENTIONS"),
            "doc read unchanged: {doc}"
        );
    }
    /// A file that is on disk but absent from the index must say so. The old message sent the
    /// reader to "check the path from a search/glob result" — advice that cannot work, because the
    /// path is already right. `--scan -u` reaches files the index excludes, so a user can hold a
    /// perfectly valid `path#N` for a document `read` will never serve.
    #[test]
    fn read_says_an_unindexed_file_is_unindexed_not_mistyped() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("indexed.md"),
            "md".into(),
            vec!["S".into()],
            "body".into(),
        )])
        .unwrap();
        std::fs::write(d.path().join("excluded.md"), b"# T\nbody\n").unwrap();

        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "excluded.md", 1, false, &t).text;
        assert!(
            out.contains("exists on disk but is not indexed"),
            "a present-but-unindexed file must be named as such: {out}"
        );
        assert!(
            !out.contains("check the path"),
            "the path is correct, so do not send the reader looking for a typo: {out}"
        );
        // A genuinely wrong path keeps the did-you-mean advice, which is the right help there.
        let missing = read(d.path(), &i, None, "nope.md", 1, false, &t).text;
        assert!(
            missing.contains("no document indexed at nope.md"),
            "absent file keeps the original message: {missing}"
        );
    }
    /// The not-found message must never become a filesystem oracle. `doc_file_in` resolves a key
    /// with `root.join(key)`, and `Path::join` REPLACES the base for an absolute argument — so an
    /// absolute key, a drive/UNC prefix or a `..` escape would be statted outside the corpus and
    /// the reply would report whether it exists. On Windows a UNC key is worse still: the stat
    /// itself opens an SMB connection and hands that host an NTLM handshake. These keys must take
    /// the path-agnostic branch, whatever is or isn't on disk there.
    #[test]
    fn an_escaping_key_is_never_statted_outside_the_corpus() {
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.md"), b"x").unwrap();
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("indexed.md"),
            "md".into(),
            vec!["S".into()],
            "body".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();

        // An absolute path to a file that really does exist, outside every root.
        let abs = outside.path().join("secret.md");
        let out = read(d.path(), &i, None, &abs.display().to_string(), 1, false, &t).text;
        assert!(
            !out.contains("exists on disk"),
            "an absolute key must not reveal whether its target exists: {out}"
        );

        // `..` escapes are refused by shape, not by where they happen to land.
        assert!(!is_corpus_relative_key("../secret.md"));
        assert!(!is_corpus_relative_key("a/../../secret.md"));
        assert!(is_corpus_relative_key("a/b/doc.md"));
        // UNC and drive prefixes exist only on Windows; on unix the same bytes are an ordinary
        // (odd) filename with no network meaning, and `Prefix` never appears.
        #[cfg(windows)]
        {
            assert!(!is_corpus_relative_key(r"\\host\share\x"));
            assert!(!is_corpus_relative_key(r"C:\Windows\win.ini"));
        }
    }
    /// The shape check alone is not enough, and this is the case that proves it. `doc_file_in`
    /// splits a labelled key at its first `/` and joins only the REMAINDER, so the string it
    /// consumes is not the string the shape check inspected: `a/<absolute path>` passes as a whole
    /// — mid-path, a drive letter or a leading separator is an ordinary component, and
    /// `components()` even collapses the doubled separator — while the remainder is absolute and
    /// replaces the root outright. Only testing the RESOLVED path catches it.
    #[test]
    fn a_labelled_key_cannot_smuggle_an_absolute_path_past_the_shape_check() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.md");
        std::fs::write(&secret, b"x").unwrap();

        let root_a = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = vec![crate::root::Root {
            label: "a".into(),
            path: root_a.path().to_path_buf(),
        }];
        let i = DocIndex::open_or_create_at(&roots, state.path()).unwrap();

        let key = format!("a/{}", secret.display());
        assert!(
            is_corpus_relative_key(&key),
            "the shape check passes this key — that is exactly the gap: {key}"
        );
        assert!(
            resolved_corpus_file(&i, &key).is_none(),
            "but it resolves outside every root, so it must not be statted: {key}"
        );
        assert!(
            !read(
                root_a.path(),
                &i,
                None,
                &key,
                1,
                false,
                &TraceLog::disabled()
            )
            .text
            .contains("exists on disk"),
            "and the reply must not reveal that the smuggled target exists"
        );
    }
    #[test]
    fn read_returns_full_body_and_unified_footer() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let big = "X".repeat(5000); // > old 4000-char cap
        i.write_chunks(&[
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S1".into()],
                big.clone(),
            ),
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S2".into()],
                "second".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "d.md", 1, false, &t);
        assert!(out.text.contains(&big), "full body, no cap"); // not truncated
        assert!(out.text.contains("next d.md#2") && !out.text.contains("end of document"));
        assert!(out.text.contains("‹ start of document · next d.md#2 ›")); // unified footer (MCP wording)
                                                                           // Out-of-range read CLAMPS to the valid range and returns that chunk (here the last,
                                                                           // #2 = "second") instead of an error the model loops on.
        let oor = read(d.path(), &i, None, "d.md", 99, false, &t).text;
        assert!(oor.contains("second"), "clamped to last chunk: {oor}");
        // A wrong path reports that the document isn't indexed.
        assert!(read(d.path(), &i, None, "nope.md", 1, false, &t)
            .text
            .contains("no document indexed at nope.md"));
    }
    #[test]
    fn read_accepts_copy_ready_path_hash_n_token() {
        // A model that copies the canonical `path#n` reference from a search/grep/read result
        // straight into `read`'s single `path` arg (no separate `n`) must land on the same
        // chunk as the classic two-arg form.
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S1".into()],
                "first chunk".into(),
            ),
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S2".into()],
                "second chunk".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let via_token = read(d.path(), &i, None, "d.md#2", 0, false, &t);
        let via_split = read(d.path(), &i, None, "d.md", 2, false, &t);
        assert_eq!(
            via_token.text, via_split.text,
            "token form must match split form"
        );
        assert!(
            via_token.text.contains("second chunk"),
            "{}",
            via_token.text
        );
        // the `n` arg is ignored when the anchor is present — the anchor wins.
        let anchor_wins = read(d.path(), &i, None, "d.md#1", 99, false, &t);
        assert!(
            anchor_wins.text.contains("first chunk"),
            "{}",
            anchor_wins.text
        );
    }
    #[test]
    fn read_tolerates_collapsed_whitespace_in_path() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        // Real file name has a double space; the model copies it back with a single space.
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("dir/Safety Manual -  1_0_3.pdf"),
            "pdf".into(),
            "p.1".into(),
            "safety body".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "dir/Safety Manual - 1_0_3.pdf",
            1,
            false,
            &t,
        ); // single space
        assert!(
            out.text.contains("safety body"),
            "resolved despite collapsed double space: {}",
            out.text
        );
        // Doubled / swapped separators (model over-escapes `\\` or uses `\`) also resolve
        // via normalize_path() inside resolve_path.
        let out2 = read(
            d.path(),
            &i,
            None,
            "dir\\\\Safety Manual - 1_0_3.pdf",
            1,
            false,
            &t,
        );
        assert!(
            out2.text.contains("safety body"),
            "resolved despite doubled backslash: {}",
            out2.text
        );
    }
    #[test]
    fn read_tolerates_spurious_leading_prefix() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("Archive DB\\doc.pdf"),
            "pdf".into(),
            "p.1".into(),
            "body text".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "kb-manual\\Archive DB\\doc.pdf",
            1,
            false,
            &t,
        );
        assert!(
            out.text.contains("body text"),
            "strip spurious prefix: {}",
            out.text
        );
    }
    #[test]
    fn read_suggests_path_on_total_miss() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("Archive DB\\Calibration Guide PLCModule 2025.pdf"),
            "pdf".into(),
            "p.1".into(),
            "x".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "kb-manual\\PLCModule 2025.pdf",
            1,
            false,
            &t,
        )
        .text;
        assert!(out.contains("did you mean"), "hint on miss: {out}");
        assert!(out.contains("Calibration"), "suggest real path: {out}");
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_reasoning_node_id_unchanged() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&Node {
            id: "sym:test".into(),
            node_type: "Symptom".into(),
            label: "Test".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("evidence.md"),
            "md".into(),
            vec!["S1".into()],
            "evidence body".into(),
        )])
        .unwrap();
        // ord is the chunk's sequence position (1), not its (display-only) location label.
        g.put_edge(&Edge {
            from: "sym:test".into(),
            to: "evidence.md#1".into(),
            edge_type: "MENTIONS".into(),
            prov: prov(),
        })
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, Some(&g), "sym:test", 1, false, &t).text;
        assert!(out.contains("evidence body"), "reasoning node read: {out}");
    }
    #[test]
    #[cfg(feature = "graph")]
    fn read_page_image_rejects_reasoning_node_id() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&node("sym:test", "Symptom", "Test")).unwrap();

        let out = read(
            d.path(),
            &i,
            Some(&g),
            "sym:test",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(
            out.text,
            "page_image is only supported for PDF (got sym:test)"
        );
        assert!(out.images.is_empty());
        assert!(
            !out.error,
            "a node has no page image; that is not a failure"
        );
    }
    #[test]
    #[cfg(feature = "graph")]
    fn gather_mentions_surfaces_existing_chunk_and_filters_missing() {
        let dir = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(dir.path()).unwrap();
        i.write_chunks(&[crate::model::Chunk::labelled(
            "d.pdf".into(),
            "pdf".into(),
            String::new(),
            "x".into(),
        )])
        .unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("fact:x", "Fact", "x")).unwrap();
        g.put_edge(&edge("fact:x", "MENTIONS", "d.pdf#1")).unwrap();
        g.put_edge(&edge("fact:x", "MENTIONS", "d.pdf#99")).unwrap();

        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        gather_mentions(&i, &g, "fact:x", "MENTIONS", &mut seen, &mut out).unwrap();

        assert_eq!(
            out,
            vec![("MENTIONS".to_string(), "d.pdf".to_string(), 1u64)]
        );
    }
}
