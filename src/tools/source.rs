//! The `get_source_file` tool: the original file delivered as a resource.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

/// Default per-file delivery cap for `get_source_file`, matching ZeroClaw's ACP `deliver_file`
/// limit (10 MB). Bytes above this degrade to a page slice or a structured error.
pub const DEFAULT_SOURCE_MAX_BYTES: u64 = 10 * 1024 * 1024;
/// The deliverable source artifact: original bytes (or an extracted PDF page) plus a display name.
/// Never carries provenance text — that rides on `SourceFileOut::text`.
pub struct SourceBlob {
    pub filename: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}
/// Result of resolving a citation to its backing file. `text` is the model-facing provenance or
/// error line (never base64); `file` is the deliverable when resolution succeeded within the cap.
///
/// `error` says the call FAILED rather than returned a value, so the MCP layer can set `isError`.
/// Unlike [`ToolOut`] there is nothing to fall back on here — the tool's whole output IS the file —
/// so a disk/render failure returns the note alone, but marked. The guidance arms stay plain
/// content, because each one tells the agent how to ask again and succeed: a wrong path with
/// did-you-mean hints, a reasoning node that backs several files, an over-cap file that wants a
/// specific page. Those are answers; "the index has this file and the disk does not" is not.
pub struct SourceFileOut {
    pub text: String,
    pub file: Option<SourceBlob>,
    pub error: bool,
}
/// Resolve a citation reference to its backing corpus file, for delivery to the client as a
/// cited source (not for reading its text — that is `read`).
///
/// `path` is a document path (as from search/grep) or a structural node id; a *reasoning* node id
/// is rejected — it backs evidence in possibly several documents, not one file. `n` is the cited
/// page (1-based, PDF), used for provenance and for the over-cap page slice.
///
/// `as_pdf` asks for a DOCX to be converted. It is OFF by default, and the default outlived the
/// reason it was introduced for: `rdocx` 0.1.2 did not implement `<w:sdt>`, so every content
/// control's text was absent from the PDF — 77% of a real memo, in the case that prompted this.
/// **0.18 renders them, flat and nested, both measured** (`convert::docx_pdf`), so that reason is
/// gone and the warning with it. Off stays off for a plainer one: the author's own file is what
/// the author wrote, every client opens it, and a conversion re-lays the document out with its own
/// pagination rather than Word's. Whoever asks for that accepts it.
///
/// Delivery: the whole file when it is `<= max_bytes`; otherwise, for a page-scoped PDF, the cited
/// page extracted as its own PDF (text preserved, no rasterization); otherwise a structured error
/// asking for a specific PDF page. `text` always states what was delivered so the model cites honestly.
pub fn get_source_file(
    idx: &DocIndex,
    graph: Option<&crate::graph::store::GraphStore>,
    path: &str,
    n: Option<u64>,
    max_bytes: u64,
    as_pdf: bool,
) -> SourceFileOut {
    // Two shapes of no-file. `err` is guidance the agent can act on (see `SourceFileOut`);
    // `unavailable` is a file the index promises and the disk cannot produce, which is a tool
    // failure and must not read as a value.
    let err = |text: String| SourceFileOut {
        text,
        file: None,
        error: false,
    };
    let unavailable = |text: String| SourceFileOut {
        text,
        file: None,
        error: true,
    };

    // A reasoning node backs no single source file — steer to a document path/page instead.
    if let Some(g) = graph {
        if let Ok(Some(node)) = g.get_node(path) {
            if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                return err(format!(
                    "{path} is a reasoning node, not a source file — pass the document path (and page) from its `read` anchor instead"
                ));
            }
        }
    }

    // Resolve to a real indexed document, tolerant of a mangled path (same as `read`).
    let real = match idx.read_chunk_by_ord(path, 1) {
        Ok(Some(_)) => path.to_string(),
        _ => match idx.canonical_document_path(path) {
            Some(r) => r,
            None => return err(path_not_found(idx, path)),
        },
    };

    let doc_path = idx.doc_file(&real);
    let mut bytes = match std::fs::read(&doc_path) {
        Ok(b) => b,
        Err(e) => {
            return unavailable(format!(
                "source file for {real} is not readable on disk ({e}) — the index has it but the file may have moved"
            ))
        }
    };
    let mut name = real.rsplit(['\\', '/']).next().unwrap_or(&real).to_string();
    let ext = std::path::Path::new(&real)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let page_note = n.map(|p| format!(" (cited page {p})")).unwrap_or_default();

    // DOCX is converted only when asked. Clients do render .docx inconsistently, which is why this
    // exists; opt-in because the original is the file its author wrote and conversion re-lays it
    // out with its own pagination. (It was opt-in for a sharper reason once -- 0.1.2 dropped
    // `<w:sdt>` content wholesale, three quarters of one real memo -- and 0.18 fixed that, flat and
    // nested, both measured.) A conversion error is non-fatal: fall back to the original bytes with
    // a note.
    let mut convert_note: Option<String> = None;
    if ext == "docx" && as_pdf {
        match crate::convert::docx_pdf::docx_to_pdf(&bytes) {
            Ok(pdf) if (pdf.len() as u64) <= max_bytes => {
                let stem = name.strip_suffix(".docx").unwrap_or(&name).to_string();
                let pages = crate::convert::docx_pdf::pdf_page_count(&pdf)
                    .map(|p| format!("{p} pages"))
                    .unwrap_or_else(|| "the full document".to_string());
                // The content-control warning that used to hang off this note is GONE, because the
                // thing it warned about was fixed: `rdocx` 0.1.2 dropped everything inside a
                // `<w:sdt>` (measured: 0 of 7 words on a wrapped fixture, and 77% of one real
                // memo), and 0.18 renders them -- flat AND five-deep nested, both measured against
                // the same fixture with the same instrument. Keeping a note that says "that text is
                // MISSING" would now be telling the caller something false, which is worse than
                // saying nothing: an agent reads it and avoids `as_pdf` for no reason.
                convert_note = Some(format!(
                    "{real} was converted to PDF for delivery (you asked for PDF). Returned: {stem}.pdf, {pages}."
                ));
                bytes = pdf;
                name = format!("{stem}.pdf");
            }
            Ok(_) => {
                // The converted PDF is over the cap. Don't deliver an over-cap artifact; keep the
                // original .docx so the under-cap whole-file path can still deliver it (the file
                // was deliverable before this feature). The default already returns the original.
                convert_note = Some(format!(
                    "{real} converted to a PDF larger than the {max_bytes}-byte cap; delivering the original .docx instead."
                ));
            }
            Err(e) => {
                convert_note = Some(format!(
                    "PDF conversion of {real} failed; returning the original .docx bytes unchanged. Reason: {e}."
                ));
            }
        }
    }
    let size = bytes.len() as u64;

    // Whole file when it fits. The mime comes from `extract::sniff`, which reads the BYTES being
    // delivered: a `.doc` that is really an OOXML package goes out as docx rather than as
    // application/msword, which is what every client showed before. After a successful conversion
    // the delivered bytes ARE a generated PDF, and they say so themselves.
    if size <= max_bytes {
        return SourceFileOut {
            text: convert_note
                .unwrap_or_else(|| format!("delivered whole file: {real}{page_note}")),
            file: Some(SourceBlob {
                mime: crate::extract::sniff(&name, &bytes).mime.to_string(),
                filename: name,
                bytes,
            }),
            error: false,
        };
    }

    // Over cap: a page-scoped PDF degrades to the cited page as its own PDF (text preserved).
    if ext == "pdf" {
        let Some(page) = n else {
            return err(format!(
                "{real} is {size} bytes, over the {max_bytes}-byte cap — pass the cited page `n` to deliver just that page as a PDF"
            ));
        };
        return match slice_pdf_page(&doc_path, page) {
            Ok(sliced) if (sliced.len() as u64) <= max_bytes => {
                let stem = name.strip_suffix(".pdf").unwrap_or(&name);
                SourceFileOut {
                    text: format!(
                        "delivered page {page} of {real} as a PDF (original {size} bytes exceeds the {max_bytes}-byte cap)"
                    ),
                    file: Some(SourceBlob {
                        filename: format!("{stem}-p{page}.pdf"),
                        mime: "application/pdf".to_string(),
                        bytes: sliced,
                    }),
                    error: false,
                }
            }
            Ok(sliced) => err(format!(
                "page {page} of {real} is still {} bytes, over the {max_bytes}-byte cap — cite a lighter page",
                sliced.len()
            )),
            // The file is a PDF the index has, and the page it cites will not come out of it:
            // unrenderable, same family as a missing file.
            Err(e) => unavailable(format!("could not extract page {page} of {real}: {e}")),
        };
    }

    err(format!(
        "{real} is {size} bytes, over the {max_bytes}-byte cap, and is not a PDF — cite a specific PDF page for a lighter extract"
    ))
}
/// Extract 1-based PDF page `page` into its own single-page PDF (bytes). Text and vector content
/// are preserved (no rasterization). Errors if the page is out of range or the PDF can't be edited.
fn slice_pdf_page(doc_path: &std::path::Path, page: u64) -> anyhow::Result<Vec<u8>> {
    let mut ed = pdf_oxide::editor::DocumentEditor::open(doc_path)
        .map_err(|e| anyhow::anyhow!("open PDF: {e}"))?;
    let count = ed.current_page_count();
    let idx0 = page.saturating_sub(1) as usize;
    if idx0 >= count {
        anyhow::bail!("page {page} out of range (document has {count} pages)");
    }
    ed.extract_pages_to_bytes(&[idx0])
        .map_err(|e| anyhow::anyhow!("extract page: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;

    use crate::tools::testdata::*;

    /// The default delivers the author's own file.
    ///
    /// It used to convert DOCX to PDF unasked, on the theory that clients render .docx
    /// inconsistently. The theory held; the conversion did not. `rdocx` 0.1.2 had no notion of
    /// `<w:sdt>` — Word's content controls, a standard OOXML element since 2007 — so everything
    /// inside one was silently absent from the PDF. Measured on a customer corpus: 77% of one
    /// memo's text lived inside five content controls, and 94 of its 99 documents carry them.
    /// Losing three quarters of a document is worse than any rendering inconsistency, and the
    /// loss was invisible — the PDF looked like a short document rather than a broken one.
    ///
    /// That specific loss is FIXED (0.18 renders content controls, flat and nested, both measured),
    /// but this test is about the DEFAULT, not about the converter: the author's own file is what
    /// gets delivered unless somebody asks otherwise. Conversion stays opt-in.
    #[test]
    fn a_docx_is_delivered_untouched_unless_pdf_is_asked_for() {
        let (_d, i) = docx_corpus();
        let out = get_source_file(
            &i,
            None,
            "report.docx",
            None,
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(
            f.mime, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "the author's own bytes, not a conversion"
        );
        assert_eq!(f.filename, "report.docx");
        assert!(!f.bytes.starts_with(b"%PDF"));
        assert!(
            !out.text.contains("converted"),
            "nothing was converted, so the note must not say so: {}",
            out.text
        );
    }

    #[test]
    fn get_source_file_converts_to_pdf_only_when_asked() {
        let (_d, i) = docx_corpus();
        let out = get_source_file(
            &i,
            None,
            "report.docx",
            None,
            DEFAULT_SOURCE_MAX_BYTES,
            true,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.mime, "application/pdf");
        assert!(f.filename.ends_with(".pdf"));
        assert!(f.bytes.starts_with(b"%PDF"));
        assert!(out.text.contains("converted"));
    }
    /// The defect this closes, reported from a customer corpus whose document-management system
    /// exports docx under the old extension: the delivered bytes were a Word package and the mime
    /// said `application/msword`, so every client — not only one — showed the file wrongly. The
    /// mime now comes from the bytes being delivered.
    #[test]
    fn a_doc_named_file_holding_a_docx_is_delivered_as_docx() {
        let d = tempfile::tempdir().unwrap();
        let mut doc = rdocx::Document::new();
        doc.add_paragraph("Exported under the old extension.");
        std::fs::write(d.path().join("export.doc"), doc.to_bytes().unwrap()).unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = get_source_file(
            &i,
            None,
            "export.doc",
            None,
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.filename, "export.doc", "the name is untouched");
        assert_eq!(
            f.mime, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "the mime describes the bytes, not the extension"
        );
    }

    #[test]
    fn get_source_file_over_cap_conversion_falls_back_to_original_docx() {
        let (d, i) = docx_corpus();
        let docx = std::fs::read(d.path().join("report.docx")).unwrap();
        let pdf = crate::convert::docx_pdf::docx_to_pdf(&docx).unwrap();
        // Only meaningful when the converted PDF is heavier than the source docx.
        if pdf.len() as u64 > docx.len() as u64 {
            let max = docx.len() as u64; // PDF over cap, original docx fits (==)
            let out = get_source_file(&i, None, "report.docx", None, max, true);
            let f = out.file.expect("original docx delivered as fallback");
            assert_eq!(f.filename, "report.docx");
            assert_eq!(
                f.mime,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            );
            assert!(f.bytes.starts_with(b"PK"), "docx is a zip archive");
            assert!(out.text.contains("original .docx"));
        }
    }
    #[test]
    fn get_source_file_delivers_whole_pdf_under_cap() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.filename, "sample.pdf");
        assert_eq!(f.mime, "application/pdf");
        assert!(f.bytes.starts_with(b"%PDF"));
        assert!(out.text.contains("whole file"));
    }
    #[test]
    fn slice_pdf_page_yields_a_valid_pdf() {
        let d = tempfile::tempdir().unwrap();
        let pdf = d.path().join("sample.pdf");
        std::fs::write(&pdf, include_bytes!("../../tests/fixtures/sample.pdf")).unwrap();
        // The core runtime check: pdf_oxide extracts page 1 into its own real PDF (text preserved).
        let bytes = slice_pdf_page(&pdf, 1).expect("extract page 1");
        assert!(bytes.starts_with(b"%PDF"));
        assert!(bytes.len() > 100);
        // Out-of-range page is an error, not a panic.
        assert!(slice_pdf_page(&pdf, 9999).is_err());
    }
    #[test]
    fn get_source_file_over_cap_pdf_delivers_page_slice() {
        let (d, i) = pdf_corpus();
        let pdf = d.path().join("sample.pdf");
        let whole = std::fs::read(&pdf).unwrap().len() as u64;
        let slice_len = slice_pdf_page(&pdf, 1).unwrap().len() as u64;
        // Only assert the slice-delivery branch when the fixture allows it (a single page smaller
        // than the whole file); the slicer itself is covered above regardless.
        if slice_len < whole {
            let out = get_source_file(&i, None, "sample.pdf", Some(1), slice_len, false);
            let f = out.file.expect("page slice delivered");
            assert_eq!(f.mime, "application/pdf");
            assert!(f.filename.ends_with("-p1.pdf"));
            assert!(f.bytes.starts_with(b"%PDF"));
            assert!(out.text.contains("page 1"));
        }
    }
    #[test]
    fn get_source_file_cap_below_page_size_errs_not_panics() {
        let (_d, i) = pdf_corpus();
        // A cap smaller than even one extracted page → structured error, no file (never a panic).
        let out = get_source_file(&i, None, "sample.pdf", Some(1), 10, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("cap"));
    }
    #[test]
    fn get_source_file_over_cap_pdf_without_page_asks_for_one() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(&i, None, "sample.pdf", None, 10, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("cited page"));
    }
    #[test]
    fn get_source_file_over_cap_non_pdf_errs() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("notes.md"),
            "# Title\n\nplenty of text here\n",
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let out = get_source_file(&i, None, "notes.md", Some(1), 4, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("not a PDF"));
    }
    #[test]
    fn get_source_file_unknown_path_errs() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(
            &i,
            None,
            "nope.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(out.file.is_none());
        assert!(out.text.contains("no document indexed"));
    }
    /// The ledger's case: the index promises a file the disk cannot produce. That is a failure,
    /// not a one-line value for the reader to cite.
    #[test]
    fn get_source_file_unreachable_target_is_a_tool_error() {
        let (d, i) = pdf_corpus();
        std::fs::remove_file(d.path().join("sample.pdf")).unwrap();

        let out = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );

        assert!(out.file.is_none());
        assert!(out.error, "an unreachable source file is a tool error");
        assert!(out.text.contains("not readable on disk"), "{}", out.text);
    }
    /// The guidance arms stay successful content: each one tells the agent how to ask again.
    #[test]
    fn get_source_file_guidance_arms_are_content_not_errors() {
        let (_d, i) = pdf_corpus();

        // Wrong path: did-you-mean hints, actionable.
        let unknown = get_source_file(
            &i,
            None,
            "nope.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(!unknown.error, "{}", unknown.text);

        // Over the cap with no page: asks for a page.
        let over = get_source_file(&i, None, "sample.pdf", None, 10, false);
        assert!(!over.error, "{}", over.text);

        // Delivered file: plainly not an error.
        let ok = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(ok.file.is_some());
        assert!(!ok.error);
    }
}
