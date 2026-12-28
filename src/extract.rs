use crate::model::Chunk;
use std::path::Path;

pub trait Extractor {
    /// Lower-case file extensions this extractor handles (e.g. `["md"]`).
    fn file_types(&self) -> &'static [&'static str];
    /// Extract a file's raw bytes into heading/section-scoped chunks.
    fn extract(&self, path: &Path, bytes: &[u8]) -> anyhow::Result<Vec<Chunk>>;
    /// Whether `extract` actually reads `bytes`. Extractors that key only off the PATH — images are
    /// indexed by filename, no pixels read — return `false` so `extract_file` skips reading the file
    /// body entirely. No point slurping a multi-MB (or huge scanned) image into memory to drop it.
    fn needs_bytes(&self) -> bool {
        true
    }
}

pub mod chart_splice;
pub mod chunk;
pub mod csv_tsv;
pub mod html;
pub mod image;
pub mod links;
pub mod markdown;
pub mod odf;
pub mod odf_chart;
pub mod office;
pub mod office_chunk;
pub mod office_table;
pub mod ooxml_chart;
pub mod pdf;
pub mod pdf_outline;
pub mod rtf;
pub mod rtf_chart;
pub mod text;

/// What a file turns out to be, once its bytes have been asked instead of its name.
pub struct Sniffed {
    /// What to show it as. `application/octet-stream` when the bytes say nothing and there is no
    /// usable name.
    pub mime: &'static str,
    /// The extension this file actually IS, which is what the rest of the pipeline keys off — so a
    /// `.doc` holding an OOXML package reports `docx`. Empty when the bytes cannot say and no name
    /// was given: `txt`, `md` and `csv` are the same bytes, and guessing between them would be
    /// worse than admitting it.
    pub ext: &'static str,
    /// Whether a real extractor would read TEXT out of these bytes. False for an image (indexed by
    /// filename, no pixels read) and for an unknown binary, which the catch-all would otherwise
    /// slurp as text and index as mojibake.
    pub extractable: bool,
}

/// Identify a file from its BYTES, with its name as a hint and nothing else consulted — no index,
/// no corpus, no filesystem, no feature flags. A file dropped into a chat has no document key and
/// sometimes no name at all, so this takes exactly what such a caller holds.
///
/// It exists because the rule "trust the body over the extension" was already settled here, on a
/// real corpus (see `office::format_for_bytes`: a document-management system exported docx files
/// under `.doc`, and 114 of 221 were lost), and a second copy of that rule elsewhere would diverge
/// at the first refinement of this one. Clients outside this crate call THIS.
///
/// `name` may be empty. Only the extension of it is read; a path is accepted for convenience.
pub fn sniff(name: &str, bytes: &[u8]) -> Sniffed {
    let claimed = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let doc = |mime, ext| Sniffed {
        mime,
        ext,
        extractable: true,
    };

    // 1. What the bytes say for themselves. A signature beats a name every time.
    if bytes.starts_with(b"%PDF-") {
        return doc("application/pdf", "pdf");
    }
    if let Some(f) = office::ooxml_format_from_package(bytes) {
        return match f {
            office_oxide::DocumentFormat::Xlsx => doc(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "xlsx",
            ),
            office_oxide::DocumentFormat::Pptx => doc(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "pptx",
            ),
            // `ooxml_format_from_package` only ever answers with these three.
            _ => doc(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "docx",
            ),
        };
    }
    if let Some(ext) = odf::odf_ext_from_package(bytes) {
        return match ext {
            "ods" => doc("application/vnd.oasis.opendocument.spreadsheet", "ods"),
            "odp" => doc("application/vnd.oasis.opendocument.presentation", "odp"),
            _ => doc("application/vnd.oasis.opendocument.text", "odt"),
        };
    }
    if rtf::looks_like_rtf(bytes) {
        return doc("application/rtf", "rtf");
    }
    // A legacy OLE2 container: a real `.doc`, `.xls` or `.ppt`. The container does not say WHICH
    // of the three, so here the name is the only evidence there is — and when it is absent or
    // claims something else, say what we actually know rather than pick one.
    if bytes.starts_with(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") {
        return match claimed.as_str() {
            "xls" => doc("application/vnd.ms-excel", "xls"),
            "ppt" => doc("application/vnd.ms-powerpoint", "ppt"),
            "doc" => doc("application/msword", "doc"),
            _ => Sniffed {
                mime: "application/x-ole-storage",
                ext: "",
                extractable: false,
            },
        };
    }
    for (magic, mime, ext) in [
        (&b"\x89PNG"[..], "image/png", "png"),
        (&b"\xff\xd8\xff"[..], "image/jpeg", "jpg"),
        (&b"GIF8"[..], "image/gif", "gif"),
        (&b"II*\x00"[..], "image/tiff", "tif"),
        (&b"MM\x00*"[..], "image/tiff", "tif"),
    ] {
        if bytes.starts_with(magic) {
            // Images ARE indexed — by filename, with no pixels read — so no text comes out of one.
            // An intake path needs that answer before it offers the file as a source.
            return Sniffed {
                mime,
                ext,
                extractable: false,
            };
        }
    }

    // 2. No signature matched. Either the format has none to find (text and its relatives), or the
    // file is damaged enough that its container no longer parses — and in both cases the name is
    // the only evidence left, so believe it. A truncated `.docx` is still a Word document to
    // whoever receives it, and saying `octet-stream` there would be less true, not more careful.
    match claimed.as_str() {
        "md" | "markdown" => return doc("text/markdown", "md"),
        "csv" => return doc("text/csv", "csv"),
        "tsv" => return doc("text/tab-separated-values", "tsv"),
        "html" | "htm" => return doc("text/html", "html"),
        "json" => return doc("application/json", "json"),
        "txt" => return doc("text/plain", "txt"),
        "pdf" => return doc("application/pdf", "pdf"),
        "rtf" => return doc("application/rtf", "rtf"),
        "docx" => {
            return doc(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "docx",
            )
        }
        "xlsx" => {
            return doc(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "xlsx",
            )
        }
        "xlsb" => {
            return doc(
                "application/vnd.ms-excel.sheet.binary.macroenabled.12",
                "xlsb",
            )
        }
        "pptx" => {
            return doc(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "pptx",
            )
        }
        "doc" => return doc("application/msword", "doc"),
        "xls" => return doc("application/vnd.ms-excel", "xls"),
        "ppt" => return doc("application/vnd.ms-powerpoint", "ppt"),
        "odt" => return doc("application/vnd.oasis.opendocument.text", "odt"),
        "ods" => return doc("application/vnd.oasis.opendocument.spreadsheet", "ods"),
        "odp" => return doc("application/vnd.oasis.opendocument.presentation", "odp"),
        // Images are named here for the same reason as above, and carry the same answer as their
        // signatures do: identified, but no text will come out of them.
        "png" | "jpg" | "jpeg" | "gif" | "tif" | "tiff" | "webp" | "bmp" => {
            let (mime, ext) = match claimed.as_str() {
                "png" => ("image/png", "png"),
                "gif" => ("image/gif", "gif"),
                "tif" | "tiff" => ("image/tiff", "tif"),
                "webp" => ("image/webp", "webp"),
                "bmp" => ("image/bmp", "bmp"),
                _ => ("image/jpeg", "jpg"),
            };
            return Sniffed {
                mime,
                ext,
                extractable: false,
            };
        }
        _ => {}
    }

    // 3. Nothing claimed and nothing recognised. Valid UTF-8 is readable text and the catch-all
    // would index it; anything else is a binary we would turn into mojibake, so say so.
    if std::str::from_utf8(bytes).is_ok() {
        Sniffed {
            mime: "text/plain",
            ext: "",
            extractable: true,
        }
    } else {
        Sniffed {
            mime: "application/octet-stream",
            ext: "",
            extractable: false,
        }
    }
}

/// Extract one file's chunks into `sink`. Whole-file binary/doc formats (md/office/pdf) are read
/// fully; csv/tsv/html and any other readable file stream from the path (constant memory).
/// A read that returned NOTHING while `stat` reported a size — two observations of one file that
/// contradict each other.
///
/// A type rather than a message, for the same reason as `RebuildDeclined`: the pass has to act on
/// it, and matching on error text is a contract nobody can see. `index_dir_at_locked` and the
/// freshness pass both treat it as a TRANSIENT read failure — the signature is not persisted and
/// the next pass retries — because the conditions that produce it (a cloud placeholder not yet
/// hydrated, a scanner or DLP filter holding the file, a share answering short) clear on their own
/// WITHOUT changing mtime or size. Recorded as a permanent skip, such a document never appears.
///
/// Raised where the contradiction is OBSERVED, which also removes a race: probing the file again
/// later, from the pass, asks a question whose answer may have changed in the seconds since — a
/// placeholder that finished hydrating would then read fine and be written off as permanent.
#[derive(Debug)]
pub struct EmptyRead {
    pub path: std::path::PathBuf,
    pub stat_len: u64,
}

impl std::fmt::Display for EmptyRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} read back empty while its size is {} bytes — the bytes did not arrive, so this is \
             a read failure rather than a broken document",
            self.path.display(),
            self.stat_len
        )
    }
}

impl std::error::Error for EmptyRead {}

pub fn extract_file(path: &Path, sink: &mut dyn FnMut(Chunk)) -> anyhow::Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    for ex in crate::walk::extractors() {
        if ex.file_types().contains(&ext.as_str()) {
            // Skip reading the file body for extractors that don't use it (images → name-only).
            let bytes = if ex.needs_bytes() {
                #[cfg(test)]
                if let Some(e) = crate::index::store::read_fault::take_read(path) {
                    return Err(anyhow::Error::from(e).context("extract_file read (injected)"));
                }
                std::fs::read(path)?
            } else {
                Vec::new()
            };
            // Zero bytes read: two different situations that a parser cannot tell apart, and that
            // must not share an outcome. Every extractor fails on an empty read at its own first
            // structural element — `.doc` reports "not a compound file: 0 bytes", `.docx` "Could
            // not find EOCD", `.pdf` "Catalog missing /Pages entry" — so a log full of EMPTY files
            // reads as a log full of CORRUPT files. Reported in production, where a noticeable
            // share of one customer's lines were this.
            //
            // `stat` is what separates them, and the separation decides whether a document's old
            // text stays searchable:
            //
            // - SIZE 0 — the file really is empty. Produce no chunks, exactly as the extractors did
            //   before this check existed: the caller deletes the document's old term and writes
            //   nothing back, so a file truncated to zero stops answering queries. Erroring here
            //   instead would make the pass record a permanent skip and KEEP the stale text for
            //   ever, which is the regression this comment exists to prevent a second time.
            // - SIZE > 0 — the read contradicts the stat. That is a read failure, not a document,
            //   and `EmptyRead` says so as a TYPE so the pass can hold the old content and retry.
            if ex.needs_bytes() && bytes.is_empty() {
                // Propagated, never defaulted. Of the two outcomes below only ONE deletes anything:
                // `Ok(())` writes no chunks, so the caller drops the document's old term and its
                // text stops answering queries. Taking that road on a stat we could not perform
                // would let a share hiccup erase a document — unknown recorded as "it is empty".
                // With `?` the io::Error reaches `is_transient`, and either road it takes from
                // there keeps the previously indexed content: retry, or a permanent skip that
                // re-extracts nothing.
                let stat_len = std::fs::metadata(path)?.len();
                if stat_len > 0 {
                    return Err(anyhow::Error::new(EmptyRead {
                        path: path.to_path_buf(),
                        stat_len,
                    }));
                }
                tracing::info!(path = %path.display(), "file is empty; it indexes with no text");
                return Ok(());
            }
            // Does the body say RTF while the extension says something else? Checked once, for
            // both ways the owning reader can decline the file.
            let rtf_body = ext != "rtf" && rtf::looks_like_rtf(&bytes);
            let chunks = match ex.extract(path, &bytes) {
                // Parsed, and produced nothing. Worse than an error, because there is nothing to
                // see: the file enters the manifest as indexed-and-empty, carries its signature,
                // and is never looked at again. If the bytes are RTF, this is the same mislabeled
                // file arriving by the other door.
                Ok(cs) if cs.is_empty() && rtf_body => rtf::RtfExtractor.extract(path, &bytes)?,
                Ok(cs) => cs,
                // The extension lied. A `.doc` that is really RTF is the common case — a producer
                // saved RTF under Word's old extension — and the reader that owns `.doc` refuses it
                // on the magic bytes, so the document is lost with a permanent skip. The general
                // sniff-on-failure dispatch belongs to the omnivorous design; this is the one shape
                // of it already costing documents.
                //
                // `e.context(..)` rather than a formatted message: the original error stays in the
                // chain, so `is_transient` can still see an io::Error underneath and retry instead
                // of recording a permanent skip.
                Err(e) if rtf_body => rtf::RtfExtractor
                    .extract(path, &bytes)
                    .map_err(|rtf_err| e.context(format!("rtf fallback also failed: {rtf_err}")))?,
                Err(e) => return Err(e),
            };
            for c in chunks {
                sink(c);
            }
            return Ok(());
        }
    }
    match ext.as_str() {
        "csv" | "tsv" => csv_tsv::stream(path, &ext, sink),
        "html" | "htm" => html::stream(path, &ext, sink),
        other => {
            let ft = if other.is_empty() { "txt" } else { other };
            text::stream_text(path, ft, sink)
        }
    }
}

#[cfg(test)]
mod sniff_tests {
    use super::*;
    use std::io::{Cursor, Write as _};

    /// A minimal package: the part names are what `ooxml_format_from_package` reads, and the
    /// content-type part is what it requires before believing them.
    fn ooxml(part: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default();
            for name in ["[Content_Types].xml", part] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(b"<x/>").unwrap();
            }
            zw.finish().unwrap();
        }
        buf
    }

    /// An ODF package declares itself in an entry named `mimetype`.
    fn odf(mime: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("mimetype", opts).unwrap();
            zw.write_all(mime.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        buf
    }

    const CFB: &[u8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1and then some";

    /// The case this exists for, and the one measured on a real corpus: the name says `.doc`, the
    /// bytes are an OOXML package, and every consumer must be told `docx`.
    #[test]
    fn a_docx_under_a_doc_name_reports_docx() {
        let s = sniff("export.doc", &ooxml("word/document.xml"));
        assert_eq!(s.ext, "docx");
        assert_eq!(
            s.mime,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        );
        assert!(s.extractable);
    }

    #[test]
    fn a_real_legacy_doc_keeps_its_name() {
        let s = sniff("old.doc", CFB);
        assert_eq!((s.ext, s.mime), ("doc", "application/msword"));
        assert!(s.extractable);
    }

    /// The container says OLE2 but not WHICH of the three legacy formats, so with no name there is
    /// nothing to report but the container — and nothing we could extract from a guess.
    #[test]
    fn a_legacy_container_without_a_name_admits_it_cannot_say() {
        let s = sniff("", CFB);
        assert_eq!((s.ext, s.mime), ("", "application/x-ole-storage"));
        assert!(!s.extractable);
    }

    #[test]
    fn signatures_beat_the_name_for_every_container() {
        assert_eq!(sniff("sheet.doc", &ooxml("xl/workbook.xml")).ext, "xlsx");
        assert_eq!(
            sniff("deck.xls", &ooxml("ppt/presentation.xml")).ext,
            "pptx"
        );
        assert_eq!(
            sniff("x.doc", &odf("application/vnd.oasis.opendocument.text")).ext,
            "odt"
        );
        assert_eq!(sniff("note.doc", br"{\rtf1 hi}").ext, "rtf");
        assert_eq!(sniff("scan.txt", b"%PDF-1.7\nrest").ext, "pdf");
    }

    /// An archive that is neither OOXML nor ODF must not be read as either — the package sniffs
    /// require their own evidence and this one has none.
    #[test]
    fn a_plain_zip_is_not_mistaken_for_a_document() {
        let mut buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("readme", opts).unwrap();
            zw.write_all(b"hello").unwrap();
            zw.finish().unwrap();
        }
        let s = sniff("bundle.zip", &buf);
        assert_eq!(s.ext, "");
        assert!(
            !s.extractable,
            "a zip of nothing in particular yields no text"
        );
    }

    /// An image is indexed by filename with no pixels read, so an intake path must learn that no
    /// text is coming before it offers the file as a source.
    #[test]
    fn an_image_is_identified_but_not_extractable() {
        let s = sniff("photo.png", b"\x89PNG\r\n\x1a\n");
        assert_eq!((s.ext, s.mime), ("png", "image/png"));
        assert!(!s.extractable);
    }

    /// A container damaged enough that it no longer parses is still what its name says it is, to
    /// whoever receives it. This is what lets `get_source_file` deliver a mime from the bytes
    /// without losing the answer the old extension table gave for a truncated file.
    #[test]
    fn a_damaged_container_keeps_the_name_s_answer() {
        // A real package's bytes are binary. A text filler would be read as text further down —
        // truthfully, because the catch-all would index it — and that is the next test's subject,
        // not this one's.
        let truncated = &b"PK\x03\x04\x14\x00\x00\x00\x08\x00\xff\xfe"[..];
        let s = sniff("report.docx", truncated);
        assert_eq!(
            s.mime,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        );
        assert_eq!(s.ext, "docx");
        assert!(
            s.extractable,
            "a real extractor owns .docx, so we would try"
        );

        // And the same file with no name at all gets no invented answer.
        let nameless = sniff("", truncated);
        assert_eq!(nameless.ext, "");
        assert!(!nameless.extractable);
    }

    /// Text formats share their bytes, so with no name this says "text" and refuses to invent an
    /// extension; with a name it believes it, because there is nothing else to go on.
    #[test]
    fn nameless_text_is_text_and_nameless_binary_is_not() {
        let t = sniff("", b"just some words\n");
        assert_eq!((t.ext, t.mime), ("", "text/plain"));
        assert!(t.extractable);

        let b = sniff("", b"\x00\x01\x02\xff\xfe");
        assert_eq!((b.ext, b.mime), ("", "application/octet-stream"));
        assert!(!b.extractable);

        assert_eq!(sniff("notes.md", b"# hi").ext, "md");
        assert_eq!(sniff("rows.csv", b"a,b").ext, "csv");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_doc_that_is_really_rtf_is_extracted_instead_of_skipped() {
        // The reported failure, end to end: a producer saves RTF under Word's old extension, the
        // reader that owns `.doc` refuses the magic bytes, and the document is lost to a permanent
        // skip. The bytes say what the file is; the extension does not get the last word.
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("mislabelled.doc");
        std::fs::write(
            &p,
            // A raw byte string: RTF is backslashes all the way down, and escaping them twice is
            // how a fixture stops resembling the file it stands for.
            br"{\rtf1\ansi{\stylesheet{\s1\outlinelevel0 heading 1;}}\pard\s1 Agreement\par\pard The body of the agreement.\par}",
        )
        .unwrap();
        let mut chunks = Vec::new();
        extract_file(&p, &mut |c| chunks.push(c)).expect("rtf bytes under a .doc name must index");
        assert!(!chunks.is_empty());
        assert!(
            chunks
                .iter()
                .any(|c| c.text.contains("body of the agreement")),
            "{:?}",
            chunks.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        // It is extracted AS rtf, so the row says what was really read.
        assert_eq!(chunks[0].file_type, "rtf");
    }

    #[test]
    fn a_doc_that_is_not_rtf_keeps_its_own_error() {
        // The fallback must not swallow the real reader's failure for a file that simply is a
        // broken `.doc`: `is_transient` walks the chain, so the cause has to survive.
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("broken.doc");
        // The OLE compound-file signature a real `.doc` starts with, and nothing usable after.
        let mut bytes = vec![0xD0u8, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
        bytes.extend_from_slice(b" not a document");
        std::fs::write(&p, &bytes).unwrap();
        let mut chunks = Vec::new();
        let e = extract_file(&p, &mut |c| chunks.push(c)).unwrap_err();
        assert!(
            !format!("{e:#}").contains("rtf fallback"),
            "a non-RTF file must not be reported as an RTF failure: {e:#}"
        );
    }

    #[test]
    fn extract_file_does_not_read_an_image_body() {
        // A .png path that does NOT exist on disk: if extract_file tried to read the body it would
        // error. Because ImageExtractor::needs_bytes() is false, the read is skipped and we still get
        // the name-based chunk — proving the (potentially huge) image body is never slurped.
        let mut chunks = Vec::new();
        extract_file(Path::new("no/such/Diagrams/bus_segment.png"), &mut |c| {
            chunks.push(c)
        })
        .expect("image extraction must not read (or need) the file body");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].file_type, "png");
        assert!(chunks[0].text.contains("bus") && chunks[0].text.contains("segment"));
    }
}
