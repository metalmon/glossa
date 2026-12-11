use anyhow::Context;
use std::path::Path;

/// Extract `path` and return its whole text, chunks joined in document order. No location
/// addressing: every real caller now identifies a chunk by ordinal (`nth_chunk` below) or reads
/// the whole document (`kb cat`); addressing a region by a human-readable label was a pre-ordinal
/// rudiment and nothing constructs one any more.
pub fn read_doc_text(path: &Path) -> anyhow::Result<String> {
    let mut chunks = Vec::new();
    crate::extract::extract_file(path, &mut |c| chunks.push(c))?;
    Ok(chunks
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Extract `path` and return the text of its 1-based Nth chunk — the same per-document ordinal
/// `search_chunks` assigns (Task 1). `None` when the file now has fewer chunks than `ord`: the file
/// changed since the hit was recorded, and the caller must say so rather than guess at a shifted
/// chunk. Errors on `ord == 0`: ordinals are 1-based, so 0 is never a "file changed" case — only
/// reachable from a hand-edited TSV.
pub fn nth_chunk(path: &Path, ord: u64) -> anyhow::Result<Option<String>> {
    anyhow::ensure!(ord != 0, "chunk ordinal 0 is invalid: ordinals are 1-based");
    let mut chunks = Vec::new();
    crate::extract::extract_file(path, &mut |c| chunks.push(c))
        .with_context(|| format!("reading {}", path.display()))?;
    let i = ord.checked_sub(1).and_then(|i| usize::try_from(i).ok());
    Ok(i.and_then(|i| chunks.into_iter().nth(i)).map(|c| c.text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_whole_document() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("d.md");
        std::fs::write(&p, b"# Intro\nalpha\n## Body\nbeta\n").unwrap();

        let whole = read_doc_text(&p).unwrap();
        assert!(whole.contains("alpha") && whole.contains("beta"));
    }

    #[test]
    fn reads_plain_txt_via_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("notes.txt");
        std::fs::write(&p, b"first line\nsecond line\n").unwrap();
        let out = read_doc_text(&p).unwrap();
        assert!(out.contains("first line") && out.contains("second line"));
    }

    #[test]
    fn reads_csv_via_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.csv");
        std::fs::write(&p, b"name,age\nbob,5\n").unwrap();
        let out = read_doc_text(&p).unwrap();
        assert!(out.contains("name,age") && out.contains("bob,5"));
    }
}

// ── Task 3: extract_images ────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub struct DocImage {
    pub mime: String,
    pub bytes: Vec<u8>,
}

/// Normalize an image to JPEG for transport. JPEG passes through untouched; anything else
/// (typically an embedded PNG figure) is decoded and re-encoded to JPEG. JPEG is dramatically
/// smaller on the wire than base64-PNG, which is what keeps a many-figure page from overflowing
/// the stdio JSON-RPC frame. Undecodable or unencodable bytes are returned unchanged (best effort —
/// never drop the figure). Alpha is flattened by dropping the channel (document figures are opaque).
pub fn to_jpeg(img: DocImage) -> DocImage {
    if img.mime == "image/jpeg" {
        return img;
    }
    let Ok(decoded) = image::load_from_memory(&img.bytes) else {
        return img;
    };
    let rgb = decoded.to_rgb8();
    let mut bytes = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 80);
    match enc.encode_image(&rgb) {
        Ok(()) => DocImage {
            mime: "image/jpeg".into(),
            bytes,
        },
        Err(_) => img,
    }
}

fn mime_for(name: &str) -> Option<&'static str> {
    let lower = name.to_lowercase();
    if lower.ends_with(".png") {
        Some("image/png")
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        Some("image/jpeg")
    } else if lower.ends_with(".gif") {
        Some("image/gif")
    } else if lower.ends_with(".bmp") {
        Some("image/bmp")
    } else if lower.ends_with(".webp") {
        Some("image/webp")
    } else if lower.ends_with(".tif") || lower.ends_with(".tiff") {
        Some("image/tiff")
    } else {
        None
    }
}

pub fn extract_images(path: &Path, page: u64, max: usize) -> anyhow::Result<Vec<DocImage>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "tif" | "tiff" => {
            if max == 0 {
                return Ok(Vec::new());
            }
            let bytes = std::fs::read(path)?;
            let mime = mime_for(&format!("x.{ext}")).unwrap_or("application/octet-stream");
            Ok(vec![DocImage {
                mime: mime.into(),
                bytes,
            }])
        }
        "pdf" => extract_pdf_page_images(path, page, max),
        "htm" | "html" => extract_html_images(path, max),
        // Legacy binary Office (OLE compound, not a zip): office_oxide scans
        // for OfficeArt BLIP records directly in the raw bytes. Not
        // paginated, so `page` doesn't apply here either (same as the zip
        // media path below). `.ppt` deliberately has no arm — office_oxide
        // extracts nothing from it — so it falls through to the
        // extract_zip_media no-op (not a zip either, so also empty).
        "doc" => {
            if max == 0 {
                return Ok(Vec::new());
            }
            let bytes = std::fs::read(path)?;
            Ok(legacy_ole_images_guarded(
                bytes,
                office_oxide::doc::images::extract_images,
                max,
            ))
        }
        "xls" => {
            if max == 0 {
                return Ok(Vec::new());
            }
            let bytes = std::fs::read(path)?;
            Ok(legacy_ole_images_guarded(
                bytes,
                office_oxide::xls::images::extract_images,
                max,
            ))
        }
        _ => extract_zip_media(path, max),
    }
}

/// Run an office_oxide legacy-OLE BLIP scanner (`doc::images::extract_images`
/// or `xls::images::extract_images`) under `catch_unwind`, then map the
/// result the same way as `legacy_ole_images`. These scanners run a fragile
/// CFB/OfficeArt parser over ARBITRARY user bytes and return a bare `Vec`
/// (not `Result`), with no panic guard of their own — any input the
/// vendored parser doesn't defensively validate would otherwise panic and
/// abort the whole index/read request. Same norm as
/// `src/extract/pdf.rs`'s `PdfDocument::from_bytes` guard ("Any PDF parser
/// can panic on a malformed file; catch it so indexing never aborts."): a
/// caught panic degrades to an empty image list for this file, never
/// propagates.
fn legacy_ole_images_guarded(
    bytes: Vec<u8>,
    extract: fn(&[u8]) -> Vec<office_oxide::cfb::blip::BlipImage>,
    max: usize,
) -> Vec<DocImage> {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || extract(&bytes)));
    legacy_ole_images(caught.unwrap_or_default(), max)
}

/// Map office_oxide's legacy-OLE BLIP images (.doc/.xls embedded pictures) to
/// our `DocImage`, keeping only raster formats the vision path can consume
/// (PNG/JPEG/BMP/TIFF) and skipping vector metafiles (EMF/WMF/PICT) and
/// unrecognized BLIP types — those would need rasterization first, out of
/// scope here. Caps at `max` RASTER images (vector/unknown BLIPs skipped
/// before the cap is applied, so they don't crowd out real images).
fn legacy_ole_images(images: Vec<office_oxide::cfb::blip::BlipImage>, max: usize) -> Vec<DocImage> {
    use office_oxide::cfb::blip::BlipFormat;
    images
        .into_iter()
        .filter(|im| {
            matches!(
                im.format,
                BlipFormat::Png | BlipFormat::Jpeg | BlipFormat::Dib | BlipFormat::Tiff
            )
        })
        .take(max)
        .map(|im| DocImage {
            mime: im.format.mime_type().to_string(),
            bytes: im.data,
        })
        .collect()
}

fn extract_pdf_page_images(path: &Path, page: u64, max: usize) -> anyhow::Result<Vec<DocImage>> {
    use pdf_oxide::extractors::ImageData;
    use pdf_oxide::PdfDocument;

    if max == 0 {
        return Ok(Vec::new());
    }
    let Some(page_index) = page.checked_sub(1).and_then(|p| usize::try_from(p).ok()) else {
        return Ok(Vec::new());
    };
    let Ok(document) = PdfDocument::open(path) else {
        return Ok(Vec::new());
    };
    let Ok(images) = document.extract_images(page_index) else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    for image in images {
        if out.len() >= max {
            break;
        }
        let (mime, bytes) = match image.data() {
            ImageData::Jpeg(bytes) => ("image/jpeg", bytes.clone()),
            ImageData::Raw { .. } => {
                let Ok(bytes) = image.to_png_bytes() else {
                    continue;
                };
                ("image/png", bytes)
            }
        };
        out.push(DocImage {
            mime: mime.into(),
            bytes,
        });
    }
    Ok(out)
}

/// Dots per inch for a rendered page image. The `read` tool's own description promises this
/// number, so it is the one place it is written down.
const PAGE_IMAGE_DPI: u32 = 200;

/// Render one PDF page (1-based) to a JPEG at [`PAGE_IMAGE_DPI`]. Empty on failure.
///
/// Every page goes through the rasterizer, which draws what the page draws. There used to be a
/// fast path that recognised "a single full-bleed embedded scan" and handed that image back
/// byte-for-byte, to skip a re-encode. It recognised the wrong pages: `extract_images` reports
/// only the rasters it decodes, so on a real scanned order it answered ONE while the page painted
/// eleven — a background JPEG under ten CCITT stamps and rules — and the page also carried a text
/// layer. The fast path returned the background alone, and an agent asking to look at that page
/// got a near-blank sheet with one legible line on it while a PDF viewer showed a full document.
///
/// The optimisation is not worth a second behaviour. It also quietly handed back whatever
/// resolution the scan had, which on that same order was 1240x1754 across A4 — 150 DPI, below what
/// this tool says it returns. One path means one promise: the page, drawn whole, at a known
/// resolution. A single-image scan finer than that is re-encoded rather than passed through, which
/// costs a little detail on a 300 DPI scan; nothing in the corpora measured when this was removed
/// took the fast path at better than 200 DPI, and the guard below keeps the result inside the MCP
/// frame.
pub fn render_pdf_page(path: &Path, page: u64) -> anyhow::Result<Option<DocImage>> {
    use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
    use pdf_oxide::PdfDocument;

    let Some(page_index) = page.checked_sub(1).and_then(|p| usize::try_from(p).ok()) else {
        return Ok(None);
    };
    let Ok(document) = PdfDocument::open(path) else {
        return Ok(None);
    };
    let mut options = RenderOptions::with_dpi(PAGE_IMAGE_DPI);
    options.format = ImageFormat::Jpeg;
    let Ok(image) = render_page(&document, page_index, &options) else {
        return Ok(None);
    };
    Ok(Some(DocImage {
        mime: "image/jpeg".into(),
        bytes: image.data,
    }))
}

fn extract_zip_media(path: &Path, max: usize) -> anyhow::Result<Vec<DocImage>> {
    if max == 0 {
        return Ok(Vec::new());
    }
    let file = std::fs::File::open(path)?;
    let mut archive = match zip::ZipArchive::new(file) {
        Ok(a) => a,
        Err(_) => return Ok(Vec::new()), // not a zip → no images
    };

    let mut out = Vec::new();
    for i in 0..archive.len() {
        if out.len() >= max {
            break;
        }
        use std::io::Read;
        let mut entry = match archive.by_index(i) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let Ok(name) = entry.name() else {
            continue;
        };
        if !(name.starts_with("word/media/")
            || name.starts_with("xl/media/")
            || name.starts_with("ppt/media/")
            // ODF (odt/ods/odp) stores embedded images under Pictures/ at
            // the zip root, not under an OOXML-style media/ subdirectory.
            || name.starts_with("Pictures/"))
        {
            continue;
        }
        let Some(mime) = mime_for(&name) else {
            continue;
        };
        let mut buf = Vec::new();
        if entry.read_to_end(&mut buf).is_err() {
            continue;
        }
        out.push(DocImage {
            mime: mime.into(),
            bytes: buf,
        });
    }
    Ok(out)
}

/// Extract images referenced by `<img>` tags in an HTML file.
///
/// Only local file paths are resolved; remote URLs (http/https/ftp) and
/// inline data URIs are silently skipped. Relative paths are resolved
/// relative to the HTML file's parent directory.
fn extract_html_images(path: &Path, max: usize) -> anyhow::Result<Vec<DocImage>> {
    if max == 0 {
        return Ok(Vec::new());
    }
    let html = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return Ok(Vec::new()),
    };
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut out = Vec::new();
    // Match <img ... src="..."> — captures the src attribute value.
    for cap in regex_captures_iter(r#"<img[^>]+src="([^"]+)""#, &html) {
        if out.len() >= max {
            break;
        }
        let src = &cap[1];
        // Skip remote URLs and inline data URIs.
        if src.starts_with("http://")
            || src.starts_with("https://")
            || src.starts_with("ftp://")
            || src.starts_with("data:")
        {
            continue;
        }
        let img_path = if std::path::Path::new(src).is_absolute() {
            std::path::PathBuf::from(src)
        } else {
            dir.join(src)
        };
        let Some(mime) = mime_for(img_path.to_str().unwrap_or("")) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(&img_path) else {
            continue;
        };
        out.push(DocImage {
            mime: mime.into(),
            bytes,
        });
    }
    Ok(out)
}

fn regex_captures_iter<'a>(pat: &'a str, text: &'a str) -> Vec<regex::Captures<'a>> {
    let re = regex::Regex::new(pat).unwrap();
    re.captures_iter(text).collect()
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use base64::Engine;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn make_docx_with_png(path: &Path, png: &[u8]) {
        let f = std::fs::File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = SimpleFileOptions::default();
        zw.start_file("word/document.xml", opts).unwrap();
        zw.write_all(b"<w:document/>").unwrap();
        zw.start_file("word/media/image1.png", opts).unwrap();
        zw.write_all(png).unwrap();
        zw.finish().unwrap();
    }

    #[test]
    fn extracts_png_media_from_office_zip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("withimg.docx");
        let png = b"\x89PNG\r\n\x1a\n-fake-png-bytes";
        make_docx_with_png(&p, png);

        let imgs = extract_images(&p, 1, 10).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].mime, "image/png");
        assert_eq!(imgs[0].bytes, png);

        // max cap respected
        assert_eq!(extract_images(&p, 1, 0).unwrap().len(), 0);
    }

    #[test]
    fn non_zip_returns_no_images() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("plain.md");
        std::fs::write(&p, b"# H\nhi\n").unwrap();
        assert!(extract_images(&p, 1, 10).unwrap().is_empty());
    }

    #[test]
    fn to_jpeg_reencodes_png_and_passes_jpeg_through() {
        // A real 2x2 PNG, encoded via the image crate so it actually decodes.
        let mut png = Vec::new();
        let src = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 120, 240]));
        image::DynamicImage::ImageRgb8(src)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();

        // PNG in -> JPEG out, and the output is itself a decodable image.
        let out = to_jpeg(DocImage {
            mime: "image/png".into(),
            bytes: png,
        });
        assert_eq!(out.mime, "image/jpeg");
        assert!(image::load_from_memory(&out.bytes).is_ok());

        // JPEG in -> returned byte-for-byte (no re-encode).
        let jpg = out.bytes.clone();
        let passthrough = to_jpeg(DocImage {
            mime: "image/jpeg".into(),
            bytes: jpg.clone(),
        });
        assert_eq!(passthrough.bytes, jpg);

        // Undecodable bytes -> returned unchanged (best effort, never dropped).
        let junk = DocImage {
            mime: "image/png".into(),
            bytes: b"not really a png".to_vec(),
        };
        assert_eq!(to_jpeg(junk.clone()), junk);
    }

    #[test]
    fn loose_image_returns_its_own_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("pic.png");
        let data = b"\x89PNG\r\n\x1a\nDATA";
        std::fs::write(&p, data).unwrap();
        let imgs = extract_images(&p, 1, 4).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].mime, "image/png");
        assert_eq!(imgs[0].bytes, data);
    }

    fn sample_pdf() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("sample.pdf")
    }

    #[test]
    fn extracts_png_media_from_odf_pictures_dir() {
        // ODF (odt/ods/odp) stores embedded images under Pictures/ at the zip
        // root, unlike OOXML's word/xl/ppt media/ subdirectories.
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("sample.odp");
        let imgs = extract_zip_media(&p, 10).unwrap();
        assert!(
            !imgs.is_empty(),
            "expected at least one image from Pictures/ in sample.odp"
        );
        assert!(
            imgs.iter().any(|i| i.mime == "image/png"),
            "expected a PNG image, got mimes: {:?}",
            imgs.iter().map(|i| &i.mime).collect::<Vec<_>>()
        );
    }

    #[test]
    fn extracts_png_from_legacy_doc() {
        // Legacy binary .doc (OLE compound, not a zip) stores embedded images
        // as OfficeArt BLIP records in the Data stream.
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("sample_legacy.doc");
        let imgs = extract_images(&p, 1, 10).unwrap();
        assert!(
            !imgs.is_empty(),
            "expected at least one embedded image in sample_legacy.doc"
        );
        assert!(
            imgs.iter().any(|i| i.mime == "image/png"),
            "expected a PNG image, got mimes: {:?}",
            imgs.iter().map(|i| &i.mime).collect::<Vec<_>>()
        );
    }

    #[test]
    fn extracts_png_from_legacy_xls() {
        // Legacy binary .xls (OLE compound, not a zip) stores embedded images
        // as OfficeArt BLIP records nested in MSODRAWINGGROUP records.
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("sample_legacy.xls");
        let imgs = extract_images(&p, 1, 10).unwrap();
        assert!(
            !imgs.is_empty(),
            "expected at least one embedded image in sample_legacy.xls"
        );
        assert!(
            imgs.iter().any(|i| i.mime == "image/png"),
            "expected a PNG image, got mimes: {:?}",
            imgs.iter().map(|i| &i.mime).collect::<Vec<_>>()
        );
    }

    #[test]
    fn legacy_doc_garbage_bytes_degrade_not_panic() {
        // office_oxide's legacy-OLE BLIP scanner runs a fragile CFB/OfficeArt
        // parser over arbitrary user bytes and returns a bare Vec (not
        // Result) with no panic guard of its own. A malformed/garbage .doc
        // must degrade to "no images", not panic and abort the whole
        // index/read request.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("garbage.doc");
        std::fs::write(&p, b"not a real ole doc at all, just garbage bytes").unwrap();
        let imgs = extract_images(&p, 1, 10).unwrap(); // must not panic
        assert!(
            imgs.is_empty(),
            "garbage bytes should yield no images, got {}",
            imgs.len()
        );
    }

    #[test]
    fn legacy_xls_garbage_bytes_degrade_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("garbage.xls");
        std::fs::write(&p, b"not a real ole doc at all, just garbage bytes").unwrap();
        let imgs = extract_images(&p, 1, 10).unwrap(); // must not panic
        assert!(
            imgs.is_empty(),
            "garbage bytes should yield no images, got {}",
            imgs.len()
        );
    }

    #[test]
    fn render_pdf_page_returns_jpeg_magic() {
        let image = render_pdf_page(&sample_pdf(), 1)
            .unwrap()
            .expect("sample PDF page 1 should render");
        assert_eq!(image.mime, "image/jpeg");
        assert!(image.bytes.starts_with(b"\xff\xd8"));
        assert!(image.bytes.len() > 100);
    }

    #[test]
    fn render_pdf_page_missing_page_is_none() {
        assert_eq!(render_pdf_page(&sample_pdf(), 99).unwrap(), None);
    }

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join(name)
    }

    #[test]
    fn a_scanned_page_is_drawn_whole_not_handed_back_as_its_background_image() {
        let p = fixture("order365.pdf");
        // Large scanned-PDF fixtures are kept local-only (untracked), so skip
        // when absent — e.g. a clean checkout or CI without the local fixtures.
        if !p.exists() {
            return;
        }
        let rendered = render_pdf_page(&p, 1)
            .unwrap()
            .expect("scan page 1 should render");
        assert_eq!(rendered.mime, "image/jpeg");
        assert!(rendered.bytes.starts_with(b"\xff\xd8"));
        // This page's embedded raster is NOT the page: it sits under stamps, rules and a text
        // layer, and returning it alone cost an agent everything else on the sheet. Handing back
        // the embedded bytes verbatim is exactly what must not happen again.
        let extracted = extract_images(&p, 1, 1).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_ne!(
            rendered.bytes, extracted[0].bytes,
            "the page image must be the rendered page, not its background raster"
        );
    }

    #[test]
    fn a_rendered_scan_page_fits_under_the_mcp_line_limit() {
        // Regression: 200 DPI PNG renders of these scan pages exceeded the
        // 4 MiB MCP stdio line limit and hung page_image calls. JPEG at the
        // same DPI is what keeps them inside it, which is what lets every page
        // go through the rasterizer rather than needing a pass-through path.
        let cap_bytes = 4 * 1024 * 1024;
        for name in ["order365.pdf", "order455.pdf", "pril1.pdf"] {
            let p = fixture(name);
            // Local-only (untracked) fixtures; skip any that are absent.
            if !p.exists() {
                continue;
            }
            let rendered = render_pdf_page(&p, 1)
                .unwrap()
                .expect("scan page 1 should render");
            let b64 = base64::engine::general_purpose::STANDARD.encode(&rendered.bytes);
            assert!(
                b64.len() < cap_bytes,
                "{name}: base64 page image {len} bytes exceeds {cap_bytes}",
                len = b64.len()
            );
        }
    }

    #[test]
    fn extract_images_from_pdf_soft_fails() {
        assert!(extract_images(&sample_pdf(), 1, 4).is_ok());
    }

    #[test]
    fn extract_html_images_returns_local_png() {
        let dir = tempfile::tempdir().unwrap();
        let png = b"\x89PNG\r\n\x1a\nfake-png";
        std::fs::write(dir.path().join("photo.png"), png).unwrap();
        std::fs::write(
            dir.path().join("page.htm"),
            r#"<html><body><img src="photo.png"></body></html>"#,
        )
        .unwrap();
        let imgs = extract_images(&dir.path().join("page.htm"), 1, 10).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].mime, "image/png");
        assert_eq!(imgs[0].bytes, png);
    }

    #[test]
    fn extract_html_images_skips_remote_urls() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("page.html"),
            r#"<img src="https://example.com/a.png"><img src="local.png">"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("local.png"), b"LOCAL").unwrap();
        let imgs = extract_images(&dir.path().join("page.html"), 1, 10).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].bytes, b"LOCAL");
    }

    #[test]
    fn extract_html_images_skips_data_uri() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("p.htm"),
            r#"<img src="data:image/png;base64,abc">"#,
        )
        .unwrap();
        assert!(extract_images(&dir.path().join("p.htm"), 1, 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn extract_html_images_max_zero_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"PNG").unwrap();
        std::fs::write(dir.path().join("p.htm"), r#"<img src="a.png">"#).unwrap();
        assert!(extract_images(&dir.path().join("p.htm"), 1, 0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn extract_zip_media_max_zero_does_not_open_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.docx");
        assert!(extract_images(&path, 1, 0).unwrap().is_empty());
    }

    #[test]
    fn extract_html_images_missing_file_skipped() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("p.htm"),
            r#"<img src="nope.png"><img src="also-nope.jpg">"#,
        )
        .unwrap();
        assert!(extract_images(&dir.path().join("p.htm"), 1, 10)
            .unwrap()
            .is_empty());
    }
}
