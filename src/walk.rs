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

/// Whether a walked entry is HIDDEN: a leading-dot name on any platform, or the Windows
/// `FILE_ATTRIBUTE_HIDDEN`.
///
/// This lives in OUR filter rather than in the `ignore` crate's own `hidden` option, and that is the
/// whole point. `configure_ignore` does enable it, but the crate consults it only when no ignore
/// rule matched (`ignore-0.4.31/src/dir.rs`, `matched_dir_entry`) — and a `!*/` line, which every
/// whitelist in this idiom needs so the walk can descend, matches every directory as `Whitelist`.
/// So any corpus carrying its own `.ignore` with that line silently re-admits `AppData`, `.cargo`
/// and `.rustup`, and no file can express otherwise. Measured on one Windows profile over the 33
/// whitelisted extensions: 279,675 files with hidden trees, 22,410 without.
///
/// `metadata()` here is the cached directory-read metadata, not a fresh stat: Windows returns the
/// attributes with the listing, so the attribute test costs nothing per entry.
fn is_hidden_entry(e: &ignore::DirEntry) -> bool {
    e.file_name().to_string_lossy().starts_with('.') || has_hidden_attribute(e)
}

/// The Windows HIDDEN attribute, and `false` everywhere else.
///
/// Two definitions of one helper rather than a `#[cfg]` block inside the caller, because the caller
/// then reads the same on both platforms. The block form compiled to `if dotted { return true }
/// false` on Linux — `clippy::needless_bool`, which fires on the arm I never lint locally and so
/// reached CI.
#[cfg(windows)]
fn has_hidden_attribute(e: &ignore::DirEntry) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    e.metadata()
        .map(|md| md.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0)
        .unwrap_or(false)
}

#[cfg(not(windows))]
fn has_hidden_attribute(_e: &ignore::DirEntry) -> bool {
    false
}

/// The entry skips EVERY walk in this tree must apply identically: glossa's own state directory, OS
/// and editor junk, and hidden entries.
///
/// One function rather than a copy per walk, for the reason `configure_ignore` already gives: the
/// full-corpus walk, the dirsig collector and the scoped per-directory rescan must agree about which
/// files exist, or a directory settles while its files are missing. Three hand-copied closures had
/// already drifted once by the time the hidden rule was added — it would have been three edits, and
/// two of them easy to forget.
pub(crate) fn skip_entry(e: &ignore::DirEntry, skip_hidden: bool) -> bool {
    e.file_name() == ".glossa"
        || is_junk_file(e.file_name())
        || (skip_hidden && e.depth() > 0 && is_hidden_entry(e))
}

/// Whether a walk rooted at `root` is walking USER CONTENT, which is what the hidden rule is about.
///
/// A walk rooted INSIDE `.glossa` is walking glossa's own state — the notes mirror, specifically —
/// and a rule about which of the user's folders are documents has no business there. It is not a
/// nicety: a note's mirror directory is its document's KEY, so a root labelled `.config` keeps its
/// notes at `.glossa/notes/.config/...`, and a hidden rule applied to that walk makes the mirror
/// invisible. Invisible reads as DELETED — `scan_notes_delta` diffs the walk against the manifest —
/// so the agent's own notes would be dropped from the index by a rule written about `AppData`.
///
/// Decided from the root rather than from `respect_ignore`, which was the tempting proxy and is a
/// false one: two corpus walks in this file's own tests pass `false` for it.
pub(crate) fn walks_user_content(root: &Path) -> bool {
    !root
        .components()
        .any(|c| c.as_os_str() == std::ffi::OsStr::new(".glossa"))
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
    // Stated rather than inherited. `ignore` already defaults this to false, so nothing changes
    // today — but three things now DEPEND on it and none of them said so:
    //
    // - A corpus root is the boundary the operator consented to index. A symlink inside it can
    //   point at /etc, a home directory or another share, and following one silently widens what
    //   becomes searchable beyond what was agreed to.
    // - A symlink to an ancestor is an unbounded walk, and a symlink to a sibling indexes the same
    //   bytes under two keys.
    // - The filesystem watcher must watch exactly what this walks (`index::watch`), and notify
    //   follows symlinks by DEFAULT. Matching it against a default we never wrote down is matching
    //   it against nothing.
    //
    // A corpus whose documents genuinely live elsewhere adds that location as another ROOT, which
    // is explicit, appears in the startup log, and is classified for watchability on its own.
    wb.follow_links(false);
}

/// The file name, under `.glossa/`, of the type whitelist that used to be seeded into the corpus.
pub const STATE_IGNORE_NAME: &str = "ignore";

/// Compile the type whitelist that lives BESIDE the index (`<state_base>/.glossa/ignore`), with
/// `root` as the root its patterns resolve against. `None` when there is no such file.
///
/// It lives there so that indexing writes nothing into the corpus — the surprise this replaced was
/// `kb index` seeding a dotfile among someone's documents. The corpus's own `.ignore`/`.gitignore`
/// is untouched and still applies, through the walk's standard filters, at higher precedence.
///
/// `root` is passed explicitly rather than inferred, and that is the whole reason this is a
/// hand-built [`ignore::gitignore::Gitignore`] instead of `WalkBuilder::add_ignore`: that method
/// builds its matcher against the process's CURRENT WORKING DIRECTORY
/// (`ignore-0.4.31/src/walk.rs:790-799`), so an anchored pattern like `/vendor/` would mean
/// something different depending on where `kb` was launched from. Rooting it at the file's own
/// directory would be just as wrong in a quieter way: `/vendor/` would then address `.glossa/`.
pub fn state_ignore(root: &Path, state_base: &Path) -> Option<ignore::gitignore::Gitignore> {
    // A root that carries its own ignore file is governed by THAT file alone. Precedence between
    // the two is not symmetric and cannot be made so here: the walker's standard filters run
    // first, so a corpus-level IGNORE does beat this whitelist — but a corpus-level `!rule`
    // survives the walker only to be dropped by our own `filter_entry` afterwards. Reachable, and
    // it bit a real shape: in a multi-root corpus a fresh root seeds the SHARED file, and a second
    // root with its own `.ignore` (which `seed_if_absent` correctly declines to overwrite) would
    // then be type-whitelisted by a file written for its neighbour. Stepping aside restores what
    // was promised — a root with its own ignore file keeps using it, and it still wins.
    if root.join(".ignore").exists() || root.join(".gitignore").exists() {
        return None;
    }
    let file = state_base.join(".glossa").join(STATE_IGNORE_NAME);
    if !file.is_file() {
        return None;
    }
    let mut b = ignore::gitignore::GitignoreBuilder::new(root);
    // Case-insensitive for the SAME reason `configure_ignore` sets it on the walker, and it has to
    // be said again here: that setting governs the ignore files the walker reads itself, not a
    // matcher we build. Without this line `!*.pdf` stops re-including `REPORT.PDF`, `*` keeps it,
    // and the file is never walked — the exact silent loss that cost a real corpus four
    // certificates for years. Caught by `the_whitelist_stays_case_insensitive_after_the_move`.
    let _ = b.case_insensitive(true);
    // A malformed line is reported by `add`, and `build` still returns the globs that parsed. We
    // keep those rather than dropping the whole file: a typo in one line should cost that line,
    // not the entire type whitelist — losing the whitelist silently re-enables indexing binaries.
    if let Some(e) = b.add(&file) {
        eprintln!("ignore file {}: {e}", file.display());
    }
    match b.build() {
        Ok(gi) => Some(gi),
        Err(e) => {
            eprintln!("ignore file {} is unusable: {e}", file.display());
            None
        }
    }
}

/// Whether `path` is dropped by the state-dir whitelist. `None` matcher, or no matching rule, or a
/// whitelist (`!`) rule all keep the entry — only an explicit ignore drops it, which is what makes
/// the `*` + `!*.pdf` idiom include rather than exclude.
pub(crate) fn state_ignored(
    m: Option<&ignore::gitignore::Gitignore>,
    path: &Path,
    is_dir: bool,
) -> bool {
    m.is_some_and(|gi| gi.matched(path, is_dir).is_ignore())
}

/// Enumerate indexable files under `root` (gitignore-aware, skipping `.glossa` and OS/editor junk),
/// calling `visit` for each file path.
///
/// Returns **how many FILES the type whitelist excluded** — the number that turns "indexed, nothing
/// to find" into "every file in that folder was filtered", which is the difference between a user
/// who adds supported documents and one who concludes the product is broken. Zero when `state` is
/// `None`, which is a different thing entirely and is counted separately as
/// [`crate::index::store::IndexStats::unfiltered_roots`]: no filtering ATTEMPTED must never read as
/// nothing filtered.
///
/// Counted here rather than by a second walk because the whitelist is applied by the closure below,
/// which is ours — the `ignore` crate never sees it. Accurate rather than merely cheap because the
/// whitelist re-includes directories (`!*/`), so `filter_entry` never prunes a subtree under it and
/// every excluded file is offered individually; a whitelist written without that line would hide
/// files behind a pruned directory and undercount.
///
/// Returning it through the existing `Result` keeps all nine call sites compiling untouched: every
/// one of them is in statement position, and `usize` is not `#[must_use]`.
pub fn walk_files(
    root: &Path,
    glob: Option<&str>,
    respect_ignore: bool,
    state: Option<&ignore::gitignore::Gitignore>,
    visit: &mut dyn FnMut(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<usize> {
    let matcher = match glob {
        Some(g) => Some(crate::glob::compile_glob(g)?),
        None => None,
    };
    let mut wb = WalkBuilder::new(root);
    configure_ignore(&mut wb, respect_ignore);
    // The state-dir whitelist is evaluated HERE rather than handed to `WalkBuilder`, so its
    // patterns keep the corpus as their root — see `state_ignore`. Directories are offered to it
    // too (`is_dir`), which is what lets `!*/` keep the walk descending under a `*` rule.
    let state = state.cloned();
    // Shared with the closure `filter_entry` takes by value, so the count survives the walk.
    // `Arc<AtomicUsize>` rather than `Rc<Cell<_>>`: `WalkBuilder::filter_entry` demands
    // `Send + Sync + 'static` because the crate also drives parallel walks.
    let filtered = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let filtered_in = std::sync::Arc::clone(&filtered);
    let skip_hidden = walks_user_content(root);
    wb.filter_entry(move |e| {
        // Hidden is not content, and DEPTH 0 IS EXEMPT: a root the operator named is a root they
        // consented to, even when it is `.config`, `.voltd` or a share folder an administrator
        // marked hidden. Same answer `follow_links(false)` gives — content that genuinely lives in
        // such a place is added as its own ROOT, which is explicit and appears in the startup log.
        if skip_entry(e, skip_hidden) {
            return false;
        }
        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if state_ignored(state.as_ref(), e.path(), is_dir) {
            // FILES only: a directory the whitelist excludes is not a document anyone expected to
            // find, and counting both would mix two different numbers into one.
            if !is_dir {
                filtered_in.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return false;
        }
        true
    });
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
    Ok(filtered.load(std::sync::atomic::Ordering::Relaxed))
}

/// Collect all chunks under `root` into a Vec (thin wrapper over the streaming pipeline; for `read`
/// and tests — `index_dir` streams instead).
pub fn collect_chunks(
    root: &Path,
    glob: Option<&str>,
    respect_ignore: bool,
    state: Option<&ignore::gitignore::Gitignore>,
) -> anyhow::Result<Vec<Chunk>> {
    let mut all = Vec::new();
    walk_files(root, glob, respect_ignore, state, &mut |path| {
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
        walk_files(dir.path(), None, true, None, &mut |p| {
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
        let chunks = collect_chunks(dir.path(), None, false, None).unwrap();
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
        walk_files(&missing, None, false, None, &mut |_| {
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
        walk_files(dir.path(), None, false, None, &mut |p| {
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

/// The type whitelist now lives beside the index, so `kb index` writes nothing into the corpus.
/// These tests pin the three things that move with it: it still filters, it is rooted at the
/// CORPUS (not at the state dir, and not at the process's working directory), and a corpus's own
/// ignore file still decides.
#[cfg(test)]
mod state_ignore_tests {
    use super::*;

    fn corpus_and_state() -> (tempfile::TempDir, tempfile::TempDir) {
        (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap())
    }

    fn write_state_ignore(state: &Path, body: &str) {
        let g = state.join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(g.join("ignore"), body).unwrap();
    }

    fn walked(root: &Path, state: &Path) -> Vec<String> {
        let m = state_ignore(root, state);
        let mut seen = Vec::new();
        walk_files(root, None, true, m.as_ref(), &mut |p| {
            seen.push(p.file_name().unwrap().to_string_lossy().into_owned());
            Ok(())
        })
        .unwrap();
        seen.sort();
        seen
    }

    #[test]
    fn the_whitelist_filters_from_the_state_dir() {
        let (corpus, state) = corpus_and_state();
        std::fs::write(corpus.path().join("a.md"), b"# a\nalpha\n").unwrap();
        std::fs::write(corpus.path().join("setup.exe"), b"MZ binary").unwrap();
        write_state_ignore(state.path(), crate::default_ignore::DEFAULT_IGNORE);

        assert_eq!(walked(corpus.path(), state.path()), vec!["a.md"]);
        assert!(
            !corpus.path().join(".ignore").exists(),
            "nothing was written into the corpus"
        );
    }

    /// Rooted at the CORPUS. `WalkBuilder::add_ignore` would have rooted it at the process's
    /// working directory (`ignore-0.4.31/src/walk.rs:790-799`), and a `Gitignore` built from the
    /// file's own directory would root it at `.glossa/` — under either, an anchored pattern means
    /// something the author did not write.
    #[test]
    fn an_anchored_pattern_anchors_to_the_corpus() {
        let (corpus, state) = corpus_and_state();
        std::fs::create_dir_all(corpus.path().join("vendor")).unwrap();
        std::fs::write(corpus.path().join("vendor").join("x.md"), b"# x\n").unwrap();
        std::fs::write(corpus.path().join("keep.md"), b"# k\n").unwrap();
        write_state_ignore(state.path(), "/vendor/\n");

        let m = state_ignore(corpus.path(), state.path()).expect("a file exists");
        assert_eq!(m.path(), corpus.path(), "pattern root is the corpus");
        assert_eq!(
            walked(corpus.path(), state.path()),
            vec!["keep.md"],
            "an anchored pattern resolved against the corpus, so vendor/ is dropped"
        );
    }

    /// `*` + `!*/` is the whole whitelist idiom: forget that directories must be re-included and
    /// the walk never descends, which indexes NOTHING. A test that only counted skipped files
    /// would call that a pass.
    #[test]
    fn directories_are_still_descended() {
        let (corpus, state) = corpus_and_state();
        std::fs::create_dir_all(corpus.path().join("deep").join("er")).unwrap();
        std::fs::write(
            corpus.path().join("deep").join("er").join("buried.md"),
            b"# b\n",
        )
        .unwrap();
        write_state_ignore(state.path(), crate::default_ignore::DEFAULT_IGNORE);

        assert_eq!(walked(corpus.path(), state.path()), vec!["buried.md"]);
    }

    #[test]
    fn the_whitelist_stays_case_insensitive_after_the_move() {
        let (corpus, state) = corpus_and_state();
        std::fs::write(corpus.path().join("REPORT.PDF"), b"%PDF-1.4\n").unwrap();
        write_state_ignore(state.path(), crate::default_ignore::DEFAULT_IGNORE);

        assert_eq!(
            walked(corpus.path(), state.path()),
            vec!["REPORT.PDF"],
            "four certificates went missing from a real corpus on exactly this"
        );
    }

    /// The corpus's own file is the user's, and it already had its say: the walk's standard
    /// filters apply it before our matcher is consulted at all.
    #[test]
    fn a_corpus_ignore_file_still_decides() {
        let (corpus, state) = corpus_and_state();
        std::fs::write(corpus.path().join("secret.md"), b"# s\n").unwrap();
        std::fs::write(corpus.path().join("public.md"), b"# p\n").unwrap();
        std::fs::write(corpus.path().join(".ignore"), "secret.md\n").unwrap();
        // A permissive state-dir file must not resurrect what the corpus excluded.
        write_state_ignore(state.path(), "# nothing ignored here\n");

        assert_eq!(walked(corpus.path(), state.path()), vec!["public.md"]);
    }

    #[test]
    fn no_file_beside_the_index_is_no_filter() {
        let (corpus, state) = corpus_and_state();
        std::fs::write(corpus.path().join("anything.xyz"), b"data").unwrap();

        assert!(state_ignore(corpus.path(), state.path()).is_none());
        assert_eq!(walked(corpus.path(), state.path()), vec!["anything.xyz"]);
    }

    /// Finding from review: precedence between the two files is NOT symmetric. A corpus-level
    /// ignore beats this whitelist (the walker's standard filters run first), but a corpus-level
    /// A corpus with its OWN `.ignore` cannot re-admit hidden directories, and that is the whole
    /// reason the rule is in `skip_entry` rather than in the seeded whitelist.
    ///
    /// `!*/` is not optional in this idiom — without it a `*` rule stops the walk at the root — and
    /// the `ignore` crate consults its `hidden` option only when no rule matched, so that one line
    /// turns every directory into a `Whitelist` match and hidden is never tested. Before this rule
    /// a corpus `.ignore` therefore walked `AppData`, `.cargo` and `.rustup` while LOOKING like it
    /// had opted into nothing of the sort. On one Windows profile that was 279,675 whitelisted files
    /// against 22,410.
    #[test]
    fn a_corpus_whitelist_cannot_re_admit_a_hidden_directory() {
        let corpus = tempfile::tempdir().unwrap();
        // The idiom, written by hand the way a user would: ignore everything, keep directories so
        // the walk descends, re-include one type.
        std::fs::write(corpus.path().join(".ignore"), b"*\n!*/\n!*.md\n").unwrap();
        for d in ["visible", ".dotdir"] {
            std::fs::create_dir_all(corpus.path().join(d)).unwrap();
            std::fs::write(corpus.path().join(d).join("a.md"), b"# x\n").unwrap();
        }

        let mut seen: Vec<String> = Vec::new();
        walk_files(corpus.path(), None, true, None, &mut |p| {
            seen.push(
                p.strip_prefix(corpus.path())
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
            Ok(())
        })
        .unwrap();
        seen.sort();
        assert_eq!(
            seen,
            vec!["visible/a.md".to_string()],
            "a corpus `.ignore` with `!*/` re-admitted a hidden directory"
        );
    }

    /// `!rule` survived the walker only to be dropped by our own `filter_entry`. The shape that
    /// bit: a multi-root corpus where a fresh root seeds the SHARED whitelist and a second root
    /// with its own `.ignore` gets governed by a file written for its neighbour.
    #[test]
    fn a_root_with_its_own_ignore_file_is_not_governed_by_the_shared_whitelist() {
        let (corpus, state) = corpus_and_state();
        // The corpus re-includes a type the shared whitelist knows nothing about.
        std::fs::write(corpus.path().join(".ignore"), "*\n!*/\n!*.weird\n").unwrap();
        std::fs::write(corpus.path().join("kept.weird"), b"data").unwrap();
        write_state_ignore(state.path(), crate::default_ignore::DEFAULT_IGNORE);

        assert!(
            state_ignore(corpus.path(), state.path()).is_none(),
            "a root with its own file steps out of the shared whitelist entirely"
        );
        assert_eq!(
            walked(corpus.path(), state.path()),
            vec!["kept.weird"],
            "its own `!rule` decides, as it did before the whitelist moved"
        );
    }
}
