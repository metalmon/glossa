use crate::extract::Extractor;
use crate::model::Chunk;
use std::path::Path;

/// Share of a page's letters that must sit in U+0100–U+02FF before the page's text is refused.
///
/// No script indexes words there. Latin Extended-A/B and the spacing modifiers hold the diacritic
/// forms of Latin scripts, and in every real one of those the MAJORITY of letters are still plain
/// ASCII — a Czech line measures around a quarter, and even the heavily-accented languages keep
/// their consonant skeletons in ASCII or in Latin-1. A page where four letters in five live in that
/// range is not a page in some language we failed to anticipate; it is a decoder that emitted
/// numbers as characters.
const LATIN_EXT_LETTER_SHARE_REFUSED: f32 = 0.8;

/// Letters a page needs before its text is judged at all. A heading, a page number and a stamp
/// caption can legitimately be a handful of accented characters, and refusing those would be the
/// same silent text loss this guard exists to prevent — in our own code this time.
const MIN_LETTERS_TO_JUDGE: usize = 64;

/// Whether a page's text is numbers wearing characters rather than text.
///
/// The failure this catches, measured on two real documents: a decoder that could not resolve a
/// code to a character emitted the raw value as a code point instead. The character COUNT was
/// right — 24 849 and 15 946, matching a reference extractor exactly — and every character was
/// wrong, all of them in U+0100–U+02FF with no Cyrillic at all. Indexed, such a page is
/// unfindable by its own words AND pollutes document frequencies, de-duplication and the graph
/// with tokens no query will ever contain; and because the Latin text and digits on the page
/// survive, the document still answers to some searches and looks like it works.
///
/// Returns false for a page too short to judge, and for any page whose letters are mostly
/// elsewhere. It measures LETTERS only: digits, punctuation and whitespace say nothing about
/// whether a decoding succeeded, and a table of figures is mostly those.
fn text_is_glyph_soup(text: &str) -> bool {
    let mut letters = 0usize;
    let mut latin_ext = 0usize;
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        letters += 1;
        if matches!(c, '\u{0100}'..='\u{02FF}') {
            latin_ext += 1;
        }
    }
    letters >= MIN_LETTERS_TO_JUDGE
        && latin_ext as f32 > LATIN_EXT_LETTER_SHARE_REFUSED * letters as f32
}

pub struct PdfExtractor;

impl Extractor for PdfExtractor {
    fn file_types(&self) -> &'static [&'static str] {
        &["pdf"]
    }

    fn extract(&self, path: &Path, bytes: &[u8]) -> anyhow::Result<Vec<Chunk>> {
        use pdf_oxide::PdfDocument;

        // Any PDF parser can panic on a malformed file; catch it so indexing survives. One class
        // still escapes this: a cyclic NAMED DESTINATION in the outline recurses until the stack
        // dies, and a stack overflow aborts rather than unwinding. The cyclic `/First` that used to
        // do the same is fixed in the pinned fork; the named-destination path is not. See
        // `MAX_DEPTH` in `pdf_outline.rs` for the exact shape and the fix.
        let owned = bytes.to_vec();
        let path_buf = path.to_path_buf();
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || -> Vec<Chunk> {
                let doc = match PdfDocument::from_bytes(owned) {
                    Ok(doc) => doc,
                    Err(_) => return Vec::new(),
                };
                let page_count = doc.page_count().unwrap_or(0) as u32;
                if page_count == 0 {
                    return Vec::new();
                }

                // The author's own bookmark tree, read once per file: a page's heading path is
                // whichever outline entry it falls under. A document with no outline yields an
                // empty map, and every chunk below keeps the empty label it has always had.
                let paths = crate::extract::pdf_outline::paths_by_ord(
                    &crate::extract::pdf_outline::flatten_outline(&doc),
                    page_count,
                );

                let mut out = Vec::with_capacity(page_count as usize);
                let mut refused = 0usize;
                for i in 0..page_count as usize {
                    let mut text = doc.extract_text(i).unwrap_or_default();
                    // A page whose text is numbers wearing characters is dropped to empty rather
                    // than indexed: it keeps its chunk, so the page's position (ord) still
                    // addresses it and the file reads exactly like one with no text layer. Better
                    // a page that is honestly empty than one that answers to no query and poisons
                    // every corpus-wide count. See `text_is_glyph_soup`.
                    if text_is_glyph_soup(&text) {
                        text.clear();
                        refused += 1;
                    }
                    out.push(Chunk::nested(
                        path_buf.clone(),
                        "pdf".into(),
                        paths.get(&(i as u32 + 1)).cloned().unwrap_or_default(),
                        text,
                    ));
                }
                // ONE line per FILE carrying the total, not one per page: the page count is the
                // document's to choose, so a per-page line would let one file buy a log-write
                // storm, and the total is the more useful half anyway — how much of the document
                // went dark, rather than where it first did.
                if refused > 0 {
                    tracing::warn!(
                        "pdf: {refused} of {page_count} page(s) of {} extracted as undecoded \
                         glyph values, not text — indexed empty rather than as garbage",
                        path_buf.display()
                    );
                }

                out
            }));

        let out = caught.unwrap_or_default();
        if !out.is_empty() {
            return Ok(out);
        }

        // Layer 3: only unparseable PDFs (open failure, zero pages, or a caught panic) reach this
        // filename fallback. Parseable scan-only PDFs keep one empty chunk per physical page
        // (position is ord, not a label).
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document")
            .to_string();
        // Both channels on purpose. The `eprintln!` is the operator's line in a terminal; the
        // tracing event is the only way an EMBEDDED host learns of it, and until now there was none
        // — a host that captures the subscriber saw nothing at all here, while the only other
        // evidence was `pdf_oxide`'s own error, which carries no path and so cannot be acted on.
        // Reported by one such host, which had silenced that logger and was then blind to the file.
        //
        // Reached only by an UNPARSEABLE pdf (open failure, zero pages, a caught panic). A scan-only
        // pdf that parses keeps one empty chunk per page and never arrives here, so a corpus of
        // scans does not warn once per file.
        eprintln!("  · no text layer, indexed by filename: {}", path.display());
        tracing::warn!(
            path = %path.display(),
            "pdf could not be parsed; indexed by FILENAME only, so its text is not searchable"
        );
        Ok(vec![Chunk::labelled(
            path.to_path_buf(),
            "pdf".into(),
            "(no-text)".into(),
            name,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape measured on two real documents: every letter a value in U+0100–U+02FF, the count
    /// right and the characters wrong. Built from escapes so the fixture carries no corpus text.
    #[test]
    fn a_page_of_glyph_values_is_refused() {
        // 70 letters, all Latin Extended — above MIN_LETTERS_TO_JUDGE and far above the share.
        let soup = "\u{0135}".repeat(70);
        assert!(text_is_glyph_soup(&soup));
        // Interleaving digits and punctuation changes nothing: only letters are counted, and a
        // page of figures is mostly non-letters.
        let with_digits: String = soup.chars().flat_map(|c| [c, '1', ' ', '.']).collect();
        assert!(text_is_glyph_soup(&with_digits));
    }

    /// Real text in those scripts must survive, because refusing it would be exactly the silent
    /// loss this guard exists to stop — ours instead of the decoder's.
    #[test]
    fn real_text_is_not_refused() {
        // Diacritic-heavy Latin: the accented letters are a minority, as in every real one.
        let czech = "P\u{0159}\u{00ed}\u{0161}ern\u{011b} \u{017e}lu\u{0165}ou\u{010d}k\u{00fd} \
                     k\u{016f}\u{0148} \u{00fa}p\u{011b}l \u{010f}\u{00e1}belsk\u{00e9} \u{00f3}dy, \
                     a ten k\u{016f}\u{0148} op\u{011b}t \u{00fa}p\u{011b}l velmi stra\u{0161}n\u{011b}";
        assert!(!text_is_glyph_soup(czech));
        // Cyrillic: not in the range at all.
        let cyrillic = "\u{0410}".repeat(200);
        assert!(!text_is_glyph_soup(&cyrillic));
        // Plain ASCII prose.
        assert!(!text_is_glyph_soup(
            "The quick brown fox jumps over the lazy dog, and then does it again for good measure."
        ));
    }

    /// Too few letters to judge: a stamp caption or a page number may legitimately be a handful of
    /// accented characters, and a verdict on that is a guess.
    #[test]
    fn a_short_page_is_never_refused() {
        let short = "\u{0135}".repeat(MIN_LETTERS_TO_JUDGE - 1);
        assert!(!text_is_glyph_soup(&short));
        assert!(!text_is_glyph_soup(""));
        // One more letter and the same page is refused — the floor is a floor, not a slope.
        let long = "\u{0135}".repeat(MIN_LETTERS_TO_JUDGE);
        assert!(text_is_glyph_soup(&long));
    }

    /// Just under the share must pass, just over must fail — otherwise the threshold is decoration.
    #[test]
    fn the_share_threshold_is_the_boundary_it_claims() {
        // 100 letters: 80 Latin Extended is NOT above 0.8, 81 is.
        let at = format!("{}{}", "\u{0135}".repeat(80), "a".repeat(20));
        assert!(!text_is_glyph_soup(&at));
        let over = format!("{}{}", "\u{0135}".repeat(81), "a".repeat(19));
        assert!(text_is_glyph_soup(&over));
    }

    /// A parseable PDF with physical pages and no text layer or outline — the no-outline shape
    /// every assertion below was written against.
    fn blank_pdf(page_count: usize) -> Vec<u8> {
        crate::extract::pdf_outline::fixture::pdf_with_outline(page_count, &[], &[])
    }

    #[test]
    fn scan_only_pdf_keeps_one_empty_chunk_per_page() {
        // A parseable scan has physical pages but no text layer. Those page stubs are required
        // so page_image can address every page; only unparseable PDFs use the filename fallback.
        let chunks = PdfExtractor
            .extract(Path::new("three-page-scan.pdf"), &blank_pdf(3))
            .unwrap();

        assert_eq!(chunks.len(), 3, "expected physical page stubs: {chunks:?}");
        for chunk in chunks.iter() {
            assert!(
                chunk.location.display().is_empty(),
                "no p.N label: {chunk:?}"
            );
            assert!(
                chunk.text.is_empty(),
                "blank page must stay empty: {chunk:?}"
            );
        }
    }

    #[test]
    fn pdf_chunks_have_empty_location_one_per_page_in_order() {
        let bytes = blank_pdf(3);
        let chunks = PdfExtractor.extract(Path::new("d.pdf"), &bytes).unwrap();
        assert_eq!(chunks.len(), 3);
        assert!(
            chunks.iter().all(|c| c.location.display().is_empty()),
            "no p.N label"
        );
        // Order is page order: index i is page i+1 (ord == page downstream).
    }

    #[test]
    fn indexes_blank_pdf_page_as_empty_chunk() {
        let bytes = include_bytes!("../../tests/fixtures/three-page-blank-middle.pdf");
        let chunks = PdfExtractor
            .extract(Path::new("three-page-blank-middle.pdf"), bytes)
            .unwrap();
        assert_eq!(
            chunks.len(),
            3,
            "expected one chunk per physical page, got: {chunks:?}"
        );
        assert!(
            chunks.iter().all(|c| c.location.display().is_empty()),
            "no p.N label"
        );
        assert!(
            chunks[1].text.trim().is_empty(),
            "blank middle page must be indexed with empty body"
        );
        assert!(chunks[0].text.contains("page one"));
        assert!(chunks[2].text.contains("page three"));
    }

    /// Regression: real-world standards PDFs have physically blank separator pages (p.4).
    #[test]
    fn local_sample_extract_includes_blank_page_four() {
        let path = std::path::Path::new("kb-local/sample_spec.pdf");
        if !path.exists() {
            return;
        }
        let bytes = std::fs::read(path).unwrap();
        let chunks = PdfExtractor.extract(path, &bytes).unwrap();
        assert_eq!(
            chunks.len(),
            21,
            "expected 21 physical pages, got {}",
            chunks.len()
        );
        // Page identity is index order (ord downstream): page 4 is chunks[3].
        let p4 = &chunks[3];
        assert!(
            p4.text.trim().is_empty(),
            "p.4 must be empty, got {:?}",
            p4.text
        );
    }

    #[test]
    fn local_sample_reindex_puts_page_four_in_index() {
        use crate::index::store::{index_dir, DocIndex};
        let kb = std::path::Path::new("kb-local");
        let pdf = kb.join("sample_spec.pdf");
        if !pdf.exists() {
            return;
        }
        index_dir(kb, true).unwrap();
        let idx = DocIndex::open_or_create(kb).unwrap();
        let hit = idx.read_chunk_by_ord("sample_spec.pdf", 4).unwrap();
        assert!(hit.is_some(), "ord #4 must exist in index after reindex");
        assert!(hit.unwrap().body.trim().is_empty());
    }

    #[test]
    fn unparseable_pdf_is_indexed_by_filename_not_dropped() {
        // Garbage body: must NOT panic and must NOT be dropped — indexed by filename instead.
        let bytes = b"%PDF-1.4\ngarbage not a real pdf";
        let chunks = PdfExtractor.extract(Path::new("bad.pdf"), bytes).unwrap();
        assert_eq!(chunks.len(), 1, "one filename fallback chunk");
        assert_eq!(chunks[0].location.display(), "(no-text)");
        assert_eq!(chunks[0].file_type, "pdf");
        assert!(
            chunks[0].text.contains("bad"),
            "fallback chunk text should be the filename stem, got: {}",
            chunks[0].text
        );
    }

    #[test]
    fn extracts_text_from_pdf_fixture() {
        let bytes = include_bytes!("../../tests/fixtures/sample.pdf");
        let chunks = PdfExtractor
            .extract(Path::new("sample.pdf"), bytes)
            .unwrap();
        assert_eq!(chunks.len(), 1, "single-page fixture → one page chunk");
        assert_eq!(chunks[0].file_type, "pdf");
        assert!(chunks[0].location.display().is_empty(), "no p.N label");
        assert!(
            chunks[0].text.contains("glossa sample"),
            "expected fixture marker text, got: {}",
            chunks[0].text
        );
    }

    #[test]
    fn extracts_table_content_as_flat_text() {
        let bytes = include_bytes!("../../tests/fixtures/table.pdf");
        let chunks = PdfExtractor.extract(Path::new("table.pdf"), bytes).unwrap();
        // Layout-text is the only path: a table is flattened to readable rows on page 1 (its cell
        // VALUES are preserved). We deliberately do NOT run pdf_oxide's structured table detector
        // — it mis-detected multi-column prose as tables and mangled the words. Page identity is
        // ord (index order) downstream; location carries no page label.
        assert!(chunks[0].location.display().is_empty(), "no p.N label");
        let joined = chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        for cell in ["Parametr", "Znachenie", "Tsvet", "Siniy"] {
            assert!(
                joined.contains(cell),
                "table cell '{cell}' missing from:\n{joined}"
            );
        }
    }

    #[test]
    fn concurrent_pdf_extract_does_not_panic() {
        use std::thread;
        let bytes = include_bytes!("../../tests/fixtures/sample.pdf");
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let b = bytes.to_vec();
                thread::spawn(move || {
                    PdfExtractor.extract(Path::new("sample.pdf"), &b).unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn an_outlined_pdf_chunk_carries_its_heading_path() {
        use crate::extract::pdf_outline::fixture::{pdf_with_outline, Mark};
        let bytes = pdf_with_outline(3, &[Mark::at("A", 0).with(vec![Mark::at("A.1", 1)])], &[]);

        let chunks = PdfExtractor
            .extract(Path::new("manual.pdf"), &bytes)
            .unwrap();

        assert_eq!(chunks[0].location.display(), "A");
        assert_eq!(chunks[1].location.display(), "A > A.1");
        assert!(chunks[1].location.is_nested(), "{:?}", chunks[1].location);
        assert_eq!(
            chunks[2].location.display(),
            "A > A.1",
            "a page with no bookmark of its own stays in the section it falls under"
        );
    }

    #[test]
    fn a_pdf_without_an_outline_is_unchanged() {
        // The regression guard for the two thirds of documents this feature must not touch:
        // `Chunk::nested` returns `Label("")` for an empty path, which is exactly today's value.
        let chunks = PdfExtractor
            .extract(Path::new("bare.pdf"), &blank_pdf(3))
            .unwrap();

        assert_eq!(chunks.len(), 3);
        for chunk in &chunks {
            assert!(
                chunk.location.display().is_empty() && !chunk.location.is_nested(),
                "{:?}",
                chunk.location
            );
        }
    }

    #[test]
    fn a_scan_only_pdf_with_an_outline_gets_paths_on_empty_chunks() {
        // Spec §1: a scanned manual becomes navigable before any OCR exists. These fixture pages
        // have no text layer at all, so the chunks are empty and still placed.
        use crate::extract::pdf_outline::fixture::{pdf_with_outline, Mark};
        let bytes = pdf_with_outline(2, &[Mark::at("Appendix A", 0)], &[]);

        let chunks = PdfExtractor.extract(Path::new("scan.pdf"), &bytes).unwrap();

        assert_eq!(chunks.len(), 2, "one chunk per physical page: {chunks:?}");
        assert!(chunks.iter().all(|c| c.text.is_empty()), "{chunks:?}");
        assert_eq!(chunks[0].location.display(), "Appendix A");
        assert_eq!(chunks[1].location.display(), "Appendix A");
    }

    #[test]
    fn an_unparseable_pdf_keeps_its_no_text_label() {
        // The layer-3 fallback is ONE chunk for the whole document, so "a chunk is a page" is
        // false there and it never receives a path.
        let chunks = PdfExtractor
            .extract(Path::new("broken.pdf"), b"not a pdf at all")
            .unwrap();

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].location.display(), "(no-text)");
    }

    /// Prints, for every PDF under a directory, what the extractor sees and what we end up
    /// indexing: the per-page text-vs-OCR verdicts, how many pages are a picture of the whole
    /// sheet, whether the document is a scan, and the characters the chunks carry.
    ///
    /// This is the instrument that settled the scanned-text question, and it stays because the
    /// claim it checks is about real documents and cannot be made by a fixture: a document that
    /// is only pictures must index NO characters, and one that merely draws a page as a picture
    /// must keep all of them. A no-op unless `GLOSSA_OCR_SCAN=<dir>` names a directory to walk.
    ///
    /// It prints failures rather than skipping them. An earlier version used `let Ok(..) else
    /// continue` and a corpus with live readers on it silently dropped one file from a 221-entry
    /// listing, which is also why `entries.flatten()` below deserves suspicion: it discards an
    /// entry it cannot read and says nothing.
    #[test]
    fn ocr_classification_scan() {
        use pdf_oxide::extractors::auto::PageKind;
        use pdf_oxide::PdfDocument;

        let Ok(root) = std::env::var("GLOSSA_OCR_SCAN") else {
            return;
        };

        let mut stack = vec![std::path::PathBuf::from(&root)];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    != Some("pdf".to_string())
                {
                    continue;
                }
                let bytes = match std::fs::read(&path) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        println!("READ-FAILED {e} {}", path.display());
                        continue;
                    }
                };
                let doc = match PdfDocument::from_bytes(bytes) {
                    Ok(doc) => doc,
                    Err(e) => {
                        println!("OPEN-FAILED {e} {}", path.display());
                        continue;
                    }
                };
                let cls = match doc.classify_document() {
                    Ok(cls) => cls,
                    Err(e) => {
                        println!("CLASSIFY-FAILED {e} {}", path.display());
                        continue;
                    }
                };
                let mut counts = [0usize; 5];
                for k in &cls.pages {
                    counts[match k {
                        PageKind::TextLayer => 0,
                        PageKind::Scanned => 1,
                        PageKind::ImageText => 2,
                        PageKind::Mixed => 3,
                        PageKind::Empty => 4,
                        _ => 4,
                    }] += 1;
                }
                // How much of the document is picture, page by page. A single full-page figure in
                // an authored manual makes a MAX read 1.00, so this counts pages rather than
                // taking an extreme — the count is what separates a scan from a manual.
                let sheets = (0..cls.pages.len())
                    .filter(|p| doc.page_is_raster_sheet(*p).unwrap_or(false))
                    .count();
                // What the indexer actually gets, end to end.
                let chunks = PdfExtractor
                    .extract(&path, &std::fs::read(&path).unwrap_or_default())
                    .unwrap_or_default();
                let chars: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
                println!(
                    "is_scan={} chars={chars} pages={} sheets={sheets} text={} scanned={} imgtext={} mixed={} empty={} ocr={} {}",
                    doc.is_raster_scan(),
                    cls.pages.len(),
                    counts[0],
                    counts[1],
                    counts[2],
                    counts[3],
                    counts[4],
                    cls.pages_needing_ocr.len(),
                    path.display()
                );
            }
        }
    }
}
