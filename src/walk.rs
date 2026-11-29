use crate::extract::image::ImageExtractor;
use crate::extract::markdown::MarkdownExtractor;
use crate::extract::office::OfficeExtractor;
use crate::extract::pdf::PdfExtractor;
use crate::extract::Extractor;
use crate::model::Chunk;
use ignore::WalkBuilder;
use std::path::Path;

pub fn extractors() -> Vec<Box<dyn Extractor>> {
    vec![
        Box::new(ImageExtractor),
        Box::new(MarkdownExtractor),
        Box::new(crate::extract::odf::OdfExtractor),
        Box::new(OfficeExtractor),
        Box::new(PdfExtractor),
        Box::new(crate::extract::rtf::RtfExtractor),
    ]
}

/// Well-known OS/editor junk that must never be indexed as corpus content: Windows thumbnail
/// caches and folder settings, macOS metadata, and MS Office temp/lock files. Matched by name
/// (case-insensitive) so they are dropped in any directory, keeping the corpus signature clean.
pub(crate) fn is_junk_file(name: &std::ffi::OsStr) -> bool {
    let n = name.to_string_lossy();
    let lower = n.to_ascii_lowercase();
    matches!(lower.as_str(), "thumbs.db" | "desktop.ini" | ".ds_store")
        || n.starts_with("~$") // MS Office temp/owner-lock files
        || n.starts_with("._") // macOS AppleDouble resource forks
}

/// The ignore/filter configuration EVERY walk in the tree must share: the full-corpus walk, the
/// dirsig mtime collector (`collect_dir_mtimes`) and the scoped per-directory rescan
/// (`scan_dir_delta_into`). They must agree or they disagree about which files exist — a dir can
/// then settle while its files are missing, or a file can be indexed by one pass and deleted by the
/// next.
///
/// Case-insensitivity is the part worth explaining. The seeded `.ignore` is a WHITELIST
/// (`default_ignore.rs`): every supported type is re-included by one `!*.ext` line, and with
/// case-sensitive matching `!*.pdf` does not re-include `REPORT.PDF`, so `*` keeps it and the file
/// is never walked at all — silently, because the walk is what drops it and no extractor is ever
/// asked. Found on a working corpus: four `.PDF` certificates on disk, absent from the manifest for
/// years. The trade is that a corpus's own hand-written exclusion becomes case-insensitive too;
/// that is the right way round, since the alternative loses documents, and it matches the
/// filesystem on the Windows deployments anyway.
pub(crate) fn configure_ignore(wb: &mut WalkBuilder, respect_ignore: bool) {
    wb.standard_filters(respect_ignore);
    wb.require_git(!respect_ignore);
    wb.ignore_case_insensitive(true);
}

/// Enumerate indexable files under `root` (gitignore-aware, skipping `.glossa` and OS/editor junk),
/// calling `visit` for each file path.
pub fn walk_files(
    root: &Path,
    glob: Option<&str>,
    respect_ignore: bool,
    visit: &mut dyn FnMut(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let matcher = match glob {
        Some(g) => Some(crate::glob::compile_glob(g)?),
        None => None,
    };
    let mut wb = WalkBuilder::new(root);
    configure_ignore(&mut wb, respect_ignore);
    wb.filter_entry(|e| e.file_name() != ".glossa" && !is_junk_file(e.file_name()));
    // `WalkBuilder` does not promise an order: it hands back `read_dir` order, which is the
    // filesystem's. On ext4 that is a hash layout that depends on the order the files were
    // CREATED, so two fresh checkouts of the same tree can enumerate one directory differently —
    // and a CI job starts with a fresh clone. That cost two runs on a test that took "the first
    // nested chart in the fixture tree" and got a different fixture than its base had.
    //
    // Sorting by file name makes a run's output reproducible, which is worth more than the sort
    // costs: the `+ file` lines come out in a comparable order, and nothing downstream has to
    // treat cross-file order as meaningful. Ordinals are unaffected either way — they are
    // assigned per document (`seq_by_path`), not across the walk.
    wb.sort_by_file_name(std::ffi::OsStr::cmp);
    for result in wb.build() {
        let entry = match result {
            Ok(e) => e,
            Err(e) => {
                // Stays a skip, deliberately: one unreadable file is not a failed corpus, and a
                // multi-root index must not lose three good roots because the fourth is a share
                // that is not mounted. Whether the ROOT itself is readable is the caller's
                // question — it knows the root's label and can report it per root. See
                // `root_is_readable` and `Delta::unreadable_roots`.
                eprintln!("skip (walk error): {e}");
                continue;
            }
        };
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let path = entry.path();
        if let Some(m) = &matcher {
            if !crate::glob::path_matches_fs(m, path) {
                continue;
            }
        }
        if let Err(e) = visit(path) {
            eprintln!("skip {}: {}", path.display(), e);
        }
    }
    Ok(())
}

/// Collect all chunks under `root` into a Vec (thin wrapper over the streaming pipeline; for `read`
/// and tests — `index_dir` streams instead).
pub fn collect_chunks(
    root: &Path,
    glob: Option<&str>,
    respect_ignore: bool,
) -> anyhow::Result<Vec<Chunk>> {
    let mut all = Vec::new();
    walk_files(root, glob, respect_ignore, &mut |path| {
        crate::extract::extract_file(path, &mut |c| all.push(c))
    })?;
    Ok(all)
}

#[cfg(test)]
mod cover_tests {
    use super::*;

    /// The seeded `.ignore` is a whitelist, so a case-sensitive match drops an UPPERCASE extension
    /// before any extractor is asked — the walk is what loses it, silently. Four `.PDF` files in
    /// a working corpus were missing from its manifest for exactly this reason.
    #[test]
    fn whitelisted_extension_is_matched_regardless_of_case() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(".ignore"),
            crate::default_ignore::DEFAULT_IGNORE,
        )
        .unwrap();
        std::fs::write(dir.path().join("lower.md"), b"# a\nalpha\n").unwrap();
        std::fs::write(dir.path().join("UPPER.MD"), b"# b\nbeta\n").unwrap();

        let mut seen: Vec<String> = Vec::new();
        walk_files(dir.path(), None, true, &mut |p| {
            seen.push(p.file_name().unwrap().to_string_lossy().into_owned());
            Ok(())
        })
        .unwrap();

        assert!(seen.contains(&"lower.md".to_string()), "got: {seen:?}");
        assert!(
            seen.contains(&"UPPER.MD".to_string()),
            "an uppercase extension must be whitelisted too, got: {seen:?}"
        );
    }

    #[test]
    fn collect_indexes_text_json_code_and_images() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), b"plain text alpha").unwrap();
        std::fs::write(dir.path().join("b.json"), br#"{"key":"jsonvalue"}"#).unwrap();
        std::fs::write(dir.path().join("c.rs"), b"fn beta() {}").unwrap();
        std::fs::write(dir.path().join("d.png"), [0x89, b'P', 0x00, 0x01]).unwrap();
        let chunks = collect_chunks(dir.path(), None, false).unwrap();
        let joined: String = chunks
            .iter()
            .map(|c| c.text.clone())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("alpha"));
        assert!(joined.contains("jsonvalue"));
        assert!(joined.contains("beta"));
        // the .png is indexed by name via ImageExtractor
        assert!(chunks.iter().any(|c| c.file_type == "png"));
    }

    /// An unreadable root yields zero files and no error here, ON PURPOSE: a multi-root index must
    /// not lose its good roots because one is an unmounted share. Detecting the unreadable root is
    /// `root_is_readable`'s job, and reporting it per label is `scan_delta`'s — this pins that the
    /// walker itself stays non-fatal so that split cannot be undone by accident.
    #[test]
    fn an_unreadable_root_is_not_fatal_to_the_walker() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no-such-corpus");

        let mut seen = 0usize;
        walk_files(&missing, None, false, &mut |_| {
            seen += 1;
            Ok(())
        })
        .expect("the walker reports nothing, it does not fail the whole pass");
        assert_eq!(seen, 0, "nothing could have been visited");
    }

    #[test]
    fn skips_os_and_office_junk_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("real.txt"), b"genuine corpus content").unwrap();
        // junk that must never be indexed
        std::fs::write(dir.path().join("Thumbs.db"), b"thumbnail cache junk").unwrap();
        std::fs::write(dir.path().join("desktop.ini"), b"[.ShellClassInfo] junk").unwrap();
        std::fs::write(dir.path().join(".DS_Store"), b"mac junk").unwrap();
        std::fs::write(dir.path().join("~$report.docx"), b"office lock junk").unwrap();
        std::fs::write(dir.path().join("._real.txt"), b"appledouble junk").unwrap();

        let mut seen: Vec<String> = Vec::new();
        walk_files(dir.path(), None, false, &mut |p| {
            seen.push(p.file_name().unwrap().to_string_lossy().into_owned());
            Ok(())
        })
        .unwrap();

        assert!(
            seen.contains(&"real.txt".to_string()),
            "real file must index"
        );
        for junk in [
            "Thumbs.db",
            "desktop.ini",
            ".DS_Store",
            "~$report.docx",
            "._real.txt",
        ] {
            assert!(!seen.contains(&junk.to_string()), "junk indexed: {junk}");
        }
    }
}
