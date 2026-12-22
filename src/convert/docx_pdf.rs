//! DOCX → PDF conversion via the pure-Rust `rdocx` layout engine.
//!
//! Used by `get_source_file` to deliver Word documents as PDF (many clients render
//! `.docx` inconsistently). Conversion is fully in-memory; callers treat any error as
//! "return the original bytes instead", so this module never panics past its boundary.

/// Convert DOCX bytes to PDF bytes, entirely in memory.
///
/// `rdocx` parses the DOCX, lays it out (its own pagination — not Word's), and renders a
/// real, text-bearing PDF. Any parse/layout error, or a panic inside the layout engine, is
/// surfaced as `Err` so the caller can fall back to the original file.
pub fn docx_to_pdf(bytes: &[u8]) -> anyhow::Result<Vec<u8>> {
    // rdocx's layout/shaping can panic on pathological input, like other document parsers in
    // this crate (see extract/pdf.rs); contain it so a bad DOCX never aborts the request.
    let owned = bytes.to_vec();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        move || -> anyhow::Result<Vec<u8>> {
            let doc = rdocx::Document::from_bytes(&owned)
                .map_err(|e| anyhow::anyhow!("parse docx: {e}"))?;
            let pdf = doc
                .to_pdf()
                .map_err(|e| anyhow::anyhow!("render pdf: {e}"))?;
            Ok(pdf)
        },
    ));
    match caught {
        Ok(res) => res,
        Err(_) => anyhow::bail!("docx layout engine panicked"),
    }
}

/// Best-effort page count of an in-memory PDF, for the delivery note. Returns `None` if the
/// PDF can't be parsed (the note then omits the count rather than failing).
pub fn pdf_page_count(pdf: &[u8]) -> Option<usize> {
    let owned = pdf.to_vec();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        pdf_oxide::PdfDocument::from_bytes(owned)
            .ok()?
            .page_count()
            .ok()
    }))
    .ok()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid DOCX in memory so the test needs no committed binary fixture.
    fn tiny_docx() -> Vec<u8> {
        let mut d = rdocx::Document::new();
        d.add_paragraph("Hello from the conversion test fixture.");
        d.add_paragraph("A second paragraph so the document has real content.");
        d.to_bytes().expect("serialize docx")
    }

    #[test]
    fn converts_valid_docx_to_pdf() {
        let docx = tiny_docx();
        let pdf = docx_to_pdf(&docx).expect("convert docx to pdf");
        assert!(pdf.starts_with(b"%PDF"), "output must be a real PDF");
        assert!(
            pdf_page_count(&pdf).unwrap_or(0) >= 1,
            "PDF must have at least one page"
        );
    }

    #[test]
    fn malformed_docx_is_err_not_panic() {
        let junk = b"this is definitely not a docx archive";
        assert!(
            docx_to_pdf(junk).is_err(),
            "garbage input must return Err, never panic"
        );
    }
}

/// Whether a DOCX contains structured document tags (`<w:sdt>`) — Word's content controls.
///
/// It exists because `rdocx` 0.1.2 did not implement them — `sdt` appeared nowhere in it, so
/// everything inside one was absent from a rendered PDF. Measured on a customer document: 960 of
/// its 1,250 characters — 77% — lived inside five content controls, and 94 of that corpus's 99
/// .docx files carry them.
///
/// **0.18 renders them, flat AND nested — both measured, and the warning is retired.** Wrapping the
/// fixture's whole body in one content control loses the entire document under 0.1.2 (0 of 7 words)
/// and converts intact under 0.18; the FIVE-DEEP nested shape — the one the customer document
/// actually had, and the one a changelog claim is not evidence for — keeps >=90% of its words
/// through the same instrument. The second measurement is what this comment used to say it was
/// waiting for, so the `as_pdf` note no longer carries a content-control warning: saying "that text
/// is MISSING" would now be false, and an agent that reads it avoids conversion for no reason.
///
/// The predicate stays, with no caller inside the crate, for two reasons. It is the precondition of
/// both fidelity tests — they must prove the rewrite inserted what they claim before measuring what
/// happened to it — and it is a reasonable thing for an embedding host to ask of a document. If
/// `rdocx` ever regresses here, those two tests fail, which is why they assert word coverage rather
/// than "it converted".
///
/// A missing or unreadable `word/document.xml` answers `false`: a file we cannot open is a problem
/// the conversion itself will report.
pub fn has_content_controls(bytes: &[u8]) -> bool {
    let Ok(mut zip) = zip::ZipArchive::new(std::io::Cursor::new(bytes)) else {
        return false;
    };
    let Ok(mut doc) = zip.by_name("word/document.xml") else {
        return false;
    };
    let mut xml = String::new();
    use std::io::Read;
    if doc.read_to_string(&mut xml).is_err() {
        return false;
    }
    xml.contains("<w:sdt>") || xml.contains("<w:sdt ")
}

#[cfg(test)]
mod sdt_tests {
    use super::*;
    use std::io::Write;

    /// Builds the one part the detector reads. `rdocx` cannot write a content control — not
    /// implementing them is the defect — so the fixture is assembled here rather than generated.
    fn docx_with_body(body: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut z = zip::ZipWriter::new(std::io::Cursor::new(&mut buf));
            let opts: zip::write::FileOptions<'_, '_, ()> = zip::write::FileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            z.start_file("word/document.xml", opts).unwrap();
            write!(
                z,
                r#"<?xml version="1.0"?><w:document xmlns:w="x"><w:body>{body}</w:body></w:document>"#
            )
            .unwrap();
            z.finish().unwrap();
        }
        buf
    }

    #[test]
    fn a_content_control_is_detected_and_a_plain_paragraph_is_not() {
        let plain = docx_with_body("<w:p><w:r><w:t>just a paragraph</w:t></w:r></w:p>");
        assert!(
            !has_content_controls(&plain),
            "a document with no content control must not be flagged"
        );

        let with_sdt = docx_with_body(
            "<w:sdt><w:sdtContent><w:p><w:r><w:t>inside a control</w:t></w:r></w:p></w:sdtContent></w:sdt>",
        );
        assert!(
            has_content_controls(&with_sdt),
            "the text inside this one would be missing from a converted PDF"
        );
    }

    /// Everything `extract_file` finds, lowercased with every non-alphanumeric character removed.
    ///
    /// Collapsed to one run rather than kept as words because a layout engine re-wraps and
    /// HYPHENATES: the first version of this test compared word sets and failed on Windows only,
    /// reporting `fixture` and `neutral` missing -- both seven letters, both split across a line
    /// break under different font metrics. That is re-wrapping, not loss, and a fidelity test that
    /// cannot tell them apart measures the font stack instead of the converter.
    fn flattened(path: &std::path::Path) -> String {
        let mut text = String::new();
        crate::extract::extract_file(path, &mut |c| text.push_str(&c.text))
            .unwrap_or_else(|e| panic!("extracting {}: {e:#}", path.display()));
        text.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect()
    }

    /// Collect every word `extract_file` finds in a document, lowercased.
    fn words_of(path: &std::path::Path) -> std::collections::BTreeSet<String> {
        let mut text = String::new();
        crate::extract::extract_file(path, &mut |c| {
            text.push(' ');
            text.push_str(&c.text);
        })
        .unwrap_or_else(|e| panic!("extracting {}: {e:#}", path.display()));
        text.split(|ch: char| !ch.is_alphanumeric())
            .filter(|w| w.chars().count() >= 4)
            .map(|w| w.to_lowercase())
            .collect()
    }

    /// The converted PDF carries the document's text.
    ///
    /// NOTHING asserted this before, and that is how a converter which drops everything inside a
    /// content control shipped: the only conversion test checked that the bytes start with `%PDF`,
    /// the mime type and the filename -- all three of which a converter returning a blank page
    /// passes. On one real memo the loss was 77% of the text, and on the corpus it came from, 94
    /// of 99 documents carry the construct that causes it.
    ///
    /// Measured as word COVERAGE rather than an exact match, because a layout engine legitimately
    /// changes whitespace, hyphenation and order -- but it may not lose vocabulary. The share is in
    /// the failure message, so a regression reports how much went missing rather than just that
    /// something did.
    /// The converted PDF carries the document's text.
    ///
    /// Nothing asserted fidelity before, and that is how a converter which drops everything inside
    /// a content control shipped: the only conversion test checked that the bytes start with
    /// `%PDF`, the mime type and the filename — all three of which a converter returning a blank
    /// page passes.
    ///
    /// It was `#[ignore]`d for a while because it FAILED, on a defect it found: under `rdocx`
    /// 0.1.2 the rendered text layer came out `sampleglossasampledocumentusedasaneutaaltestixtuae`
    /// — every `r` resolving to the wrong glyph and `fi` eaten by a ligature, so the page looked
    /// right to a human and extracted as garbage. Platform-dependent through font substitution,
    /// which is why Windows failed where Linux passed. Fixed by the upgrade to 0.18.
    ///
    /// Measured as word COVERAGE, and the rendered PDF flattened to one run of alphanumerics
    /// before comparing: a layout engine legitimately re-wraps and hyphenates, but it may not lose
    /// vocabulary. The share and a sample of the missing words are in the failure message, so a
    /// regression reports HOW MUCH went missing rather than only that something did.
    #[test]
    fn the_converted_pdf_keeps_the_document_s_words() {
        let docx = std::path::Path::new("tests/fixtures/sample.docx");
        if !docx.exists() {
            return; // fixture-less checkout; the other tests still cover the detector
        }
        let source = words_of(docx);
        assert!(
            source.len() >= 5,
            "fixture too thin to measure coverage with: {} words",
            source.len()
        );

        let bytes = std::fs::read(docx).unwrap();
        let pdf = docx_to_pdf(&bytes).expect("sample.docx converts");
        let tmp = tempfile::tempdir().unwrap();
        let pdf_path = tmp.path().join("converted.pdf");
        std::fs::write(&pdf_path, &pdf).unwrap();
        let rendered = flattened(&pdf_path);

        // Substring, not word membership: a word broken across a line survives in the flattened
        // run, so this still fails when text is genuinely GONE and no longer fails when it is
        // merely re-wrapped. It also separates the two: if a word is still reported missing after
        // this, the converter dropped it rather than hyphenated it.
        let kept = source.iter().filter(|w| rendered.contains(*w)).count();
        let share = kept as f64 / source.len() as f64;
        let lost: Vec<&str> = source
            .iter()
            .filter(|w| !rendered.contains(*w))
            .map(|s| s.as_str())
            .take(12)
            .collect();
        assert!(
            share >= 0.9,
            "conversion kept {kept}/{} words ({:.0}%); missing e.g. {lost:?}",
            source.len(),
            share * 100.0
        );
    }

    /// Rewrite `word/document.xml` inside a REAL docx, wrapping its whole body in `depth` NESTED
    /// content controls, and leave every other part byte-identical.
    ///
    /// Injecting into a known-good package rather than hand-building one is the whole point: a
    /// minimal docx assembled here might fail to convert for reasons unrelated to `<w:sdt>`, and
    /// then a negative result would prove nothing. This way exactly one thing differs.
    ///
    /// `depth` exists because one flat control and five nested ones are different claims, and the
    /// customer document that started this had FIVE nested. A changelog saying "nested supported"
    /// is a claim; this is the instrument that settles it.
    fn wrap_body_in_content_controls(docx: &[u8], depth: usize) -> Vec<u8> {
        use std::io::Read;
        let mut src = zip::ZipArchive::new(std::io::Cursor::new(docx)).unwrap();
        let mut out = Vec::new();
        {
            let mut z = zip::ZipWriter::new(std::io::Cursor::new(&mut out));
            let opts: zip::write::FileOptions<'_, '_, ()> = zip::write::FileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            for i in 0..src.len() {
                let mut f = src.by_index(i).unwrap();
                // `zip` 9 returns `Result<Cow<str>, _>` here: a name that is not valid UTF-8 is
                // an error rather than a lossy string. Unwrap in a test -- our own fixture's names
                // are ASCII, and a failure would mean the fixture, not the code under test.
                let name = f.name().expect("fixture entry names are UTF-8").to_string();
                let mut bytes = Vec::new();
                f.read_to_end(&mut bytes).unwrap();
                if name == "word/document.xml" {
                    let xml = String::from_utf8_lossy(&bytes).to_string();
                    let (open, close) = ("<w:body>", "</w:body>");
                    let a = xml.find(open).expect("a body") + open.len();
                    let b = xml.rfind(close).expect("a body end");
                    let mut inner = xml[a..b].to_string();
                    for _ in 0..depth {
                        inner = format!(
                            "<w:sdt><w:sdtPr/><w:sdtContent>{inner}</w:sdtContent></w:sdt>"
                        );
                    }
                    bytes = format!("{}{inner}{}", &xml[..a], &xml[b..]).into_bytes();
                }
                z.start_file(name, opts).unwrap();
                use std::io::Write;
                z.write_all(&bytes).unwrap();
            }
            z.finish().unwrap();
        }
        out
    }

    /// Does the converter keep the text INSIDE a content control?
    ///
    /// This is the defect that matters most on a real corpus: on one memo it was 77% of the text,
    /// and 94 of 99 documents in that corpus carry the construct. The detector test above only
    /// proves we can SEE a content control; nothing proved what conversion does with one, and a
    /// changelog claiming support is a claim, not a measurement.
    ///
    /// Same word-coverage instrument as the fidelity test, against the SAME document unwrapped, so
    /// the only difference between the two numbers is the content control itself.
    #[test]
    fn the_converted_pdf_keeps_text_inside_a_content_control() {
        let path = std::path::Path::new("tests/fixtures/sample.docx");
        if !path.exists() {
            return;
        }
        let plain = std::fs::read(path).unwrap();
        let wrapped = wrap_body_in_content_controls(&plain, 1);
        assert!(
            has_content_controls(&wrapped),
            "precondition: the rewrite actually inserted a content control"
        );

        let source = words_of(path);
        let pdf = docx_to_pdf(&wrapped).expect("the wrapped document still converts");
        let tmp = tempfile::tempdir().unwrap();
        let pdf_path = tmp.path().join("wrapped.pdf");
        std::fs::write(&pdf_path, &pdf).unwrap();
        let rendered = flattened(&pdf_path);

        let kept = source.iter().filter(|w| rendered.contains(*w)).count();
        let lost: Vec<&str> = source
            .iter()
            .filter(|w| !rendered.contains(*w))
            .map(|s| s.as_str())
            .take(12)
            .collect();
        assert!(
            kept * 10 >= source.len() * 9,
            "content control kept {kept}/{} words ({:.0}%); missing e.g. {lost:?}",
            source.len(),
            kept as f64 / source.len() as f64 * 100.0
        );
    }

    /// The measurement `has_content_controls`'s own doc comment says is owed, and the one that
    /// decides whether the `as_pdf` warning can be retired.
    ///
    /// The flat case is measured and passes; the customer document that started this had FIVE
    /// NESTED controls, which is a different claim. `rdocx`'s changelog says nested is supported —
    /// a changelog is a claim, not a measurement, and the warning was deliberately kept pending
    /// this. Five levels, same word-coverage instrument, same fixture, so the only thing that
    /// differs from the flat run is the nesting.
    #[test]
    fn the_converted_pdf_keeps_text_inside_nested_content_controls() {
        let path = std::path::Path::new("tests/fixtures/sample.docx");
        if !path.exists() {
            return;
        }
        let plain = std::fs::read(path).unwrap();
        let wrapped = wrap_body_in_content_controls(&plain, 5);
        assert!(
            has_content_controls(&wrapped),
            "precondition: the rewrite actually inserted content controls"
        );

        let source = words_of(path);
        let pdf = docx_to_pdf(&wrapped).expect("the nested-wrapped document still converts");
        let tmp = tempfile::tempdir().unwrap();
        let pdf_path = tmp.path().join("nested.pdf");
        std::fs::write(&pdf_path, &pdf).unwrap();
        let rendered = flattened(&pdf_path);

        let kept = source.iter().filter(|w| rendered.contains(*w)).count();
        let lost: Vec<&str> = source
            .iter()
            .filter(|w| !rendered.contains(*w))
            .map(|s| s.as_str())
            .take(12)
            .collect();
        assert!(
            kept * 10 >= source.len() * 9,
            "five nested content controls kept {kept}/{} words ({:.0}%); missing e.g. {lost:?}",
            source.len(),
            kept as f64 / source.len() as f64 * 100.0
        );
    }

    #[test]
    fn an_unreadable_package_is_not_flagged() {
        assert!(!has_content_controls(b"not a zip at all"));
        assert!(!has_content_controls(&docx_with_body("")[..4]));
    }
}
