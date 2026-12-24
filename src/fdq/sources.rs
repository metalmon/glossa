//! The join: what the index knows (membership, chunk counts), what the manifest knows (a file's
//! mtime and size), and what `.glossa/dirsig` knows (which folders exist, and when each was last
//! seen to change).
//!
//! Three sources, because the tantivy schema holds no date and no size (`body`, `body_trigrams`,
//! `path`, `location`, `file_type`, `ord`, `gate_terms`) and the index cannot see a folder that
//! holds no indexed document. The ONE unit conversion in the tree lives here: `dirsig` stores
//! NANOSECONDS, `FileSig.mtime_secs` stores SECONDS.

use crate::fdq::query::EntryKind;
use crate::index::manifest::{FileSig, Manifest};
use crate::index::store::{index_is_stale, read_dirsig, DocIndex};
use crate::root::Root;
use std::collections::BTreeMap;
use std::path::Path;

/// `dirsig`'s unit. Divided out exactly once, here.
const NANOS_PER_SEC: u128 = 1_000_000_000;

/// One file or folder, with whatever the three sources could say about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The doc key for a file (`LABEL/relpath`, bare for a single unlabelled root), or the
    /// corpus-relative directory path for a folder (`""` is the corpus root itself).
    pub key: String,
    pub kind: EntryKind,
    /// Segments after the root label is stripped, so `-d` means the same thing on a bare and a
    /// labelled mount. Resolved here because this is where the roots are known; the filter is a
    /// pure function of the snapshot afterwards.
    pub depth: usize,
    /// A file's chunk count. The index stores the highest ordinal, and ordinals are `i + 1` and
    /// contiguous, so the two are the same number. `None` for a folder, and for a file the
    /// manifest walked but the index never took.
    pub chunks: Option<u64>,
    /// Unix SECONDS. `None` when no source holds one: a file with no manifest row, or a folder
    /// whose `dirsig` value is 0.
    pub mtime_secs: Option<u64>,
    /// Bytes, files only — no source holds a folder's size.
    pub size: Option<u64>,
    pub is_note: bool,
    /// False for a file the manifest knows but the index does not — walked, never indexed. The
    /// manifest keeps a permanently failing file's signature deliberately, so the next pass treats
    /// it as unchanged.
    pub indexed: bool,
    /// Folders only. False when `dirsig` holds 0 (a failed `stat`). A folder REVERTED by
    /// `settled_dirsig` keeps its previous value and cannot be told apart here, which is why a
    /// `--changed-*` filter on folders carries its caveat for all of them.
    pub mtime_is_settled: bool,
}

/// Every entry the corpus has, as of one manifest write.
#[derive(Debug)]
pub struct Snapshot {
    /// The manifest's `written_at`. Every `--changed-*` bound resolves against THIS, not
    /// wall-clock `now`, so a rate-gated freshen cannot answer about a different minute than it
    /// reports.
    pub as_of_secs: u64,
    /// The index was written by an older schema and has not been migrated.
    pub stale: bool,
    pub entries: Vec<Entry>,
}

/// Join the index, the manifest and `.glossa/dirsig` into one list, in doc-key order.
///
/// Notes are included and MARKED (`is_note`); filtering them out is the caller's default, not this
/// function's, so one source of truth serves both `--include-notes` states.
pub fn snapshot(idx: &DocIndex, roots: &[Root], state_base: &Path) -> anyhow::Result<Snapshot> {
    let manifest = Manifest::load(state_base);

    // Both facts from the term dictionary. This used to be `idx.iter_chunks`, which fetches each
    // chunk's whole stored record — body included — so a question about names and dates decompressed
    // every chunk's text in the corpus. The owner measured tens of seconds on `E:/`.
    let indexed: BTreeMap<String, (u64, bool)> = idx
        .doc_chunks()?
        .into_iter()
        .map(|d| (d.key, (d.chunks, d.is_note)))
        .collect();

    let mut entries: Vec<Entry> = Vec::with_capacity(indexed.len() + manifest.files.len());
    for (key, (chunks, is_note)) in &indexed {
        let sig = sig_for(&manifest, key, *is_note);
        entries.push(Entry {
            key: key.clone(),
            kind: EntryKind::File,
            depth: crate::fdq::query::key_depth(key, roots),
            chunks: Some(*chunks),
            mtime_secs: sig.map(|s| s.mtime_secs),
            size: sig.map(|s| s.size),
            is_note: *is_note,
            indexed: true,
            mtime_is_settled: true,
        });
    }
    for (key, sig) in &manifest.files {
        if indexed.contains_key(key) {
            continue;
        }
        entries.push(Entry {
            key: key.clone(),
            kind: EntryKind::File,
            depth: crate::fdq::query::key_depth(key, roots),
            chunks: None,
            mtime_secs: Some(sig.mtime_secs),
            size: Some(sig.size),
            is_note: false,
            indexed: false,
            mtime_is_settled: true,
        });
    }

    // The same for notes, from the other map. Without this a note the manifest knows but the
    // index lost is INVISIBLE, where the equivalent file is merely marked — and the note most
    // likely to fail indexing is a full OCR text layer, which the notebook stores as one chunk.
    // Losing that one silently is losing the only readable text the document has.
    for (key, sig) in &manifest.notes {
        if indexed.contains_key(key) {
            continue;
        }
        entries.push(Entry {
            key: key.clone(),
            kind: EntryKind::File,
            depth: crate::fdq::query::key_depth(key, roots),
            chunks: None,
            mtime_secs: Some(sig.mtime_secs),
            size: Some(sig.size),
            is_note: true,
            indexed: false,
            mtime_is_settled: true,
        });
    }

    for (key, sig) in read_dirsig(state_base).unwrap_or_default() {
        let Some(rel) = corpus_dir_key(&key, roots) else {
            continue;
        };
        let depth = crate::fdq::query::key_depth(&rel, roots);
        entries.push(Entry {
            key: rel,
            kind: EntryKind::Dir,
            depth,
            chunks: None,
            mtime_secs: dirsig_secs(sig.mtime_nanos),
            size: None,
            is_note: false,
            indexed: true,
            mtime_is_settled: sig.mtime_nanos != 0,
        });
    }

    // Key order, so one added document inserts one line and a caller diffing two answers sees
    // exactly that. The three sources are each ordered, but their concatenation is not.
    entries.sort_by(|a, b| a.key.cmp(&b.key).then(a.kind.cmp(&b.kind)));

    Ok(Snapshot {
        as_of_secs: manifest.written_at,
        stale: index_is_stale(&manifest),
        entries,
    })
}

/// Unix seconds now. Relative date bounds are measured back from THIS, not from the as-of: the
/// as-of is when the corpus state was last written, which can be months ago on a corpus nobody has
/// touched, and `--changed-within 1d` must mean the last day either way.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl Snapshot {
    /// The as-of to REPORT: the manifest's own `written_at`, or the wall clock when there is none
    /// (`true` in the second slot, so the caller can say the state's age is unknown).
    ///
    /// A manifest written before `written_at` existed, or one whose corpus has not changed since
    /// this version shipped, carries 0. It is a display fallback only — date bounds resolve
    /// against [`now_secs`], never against this.
    pub fn as_of_or_now(&self) -> (u64, bool) {
        if self.as_of_secs != 0 {
            return (self.as_of_secs, false);
        }
        (now_secs(), true)
    }
}

/// A note's signature lives in `manifest.notes`, a different map from `files`; a same-named row in
/// `files` must never be the one that answers.
fn sig_for<'a>(manifest: &'a Manifest, key: &str, is_note: bool) -> Option<&'a FileSig> {
    if is_note {
        manifest.notes.get(key)
    } else {
        manifest.files.get(key)
    }
}

/// A `dirsig` key, as the display key a caller can hand back as a path scope.
///
/// `dirsig` keys corpus directories `c:{rel}` for an unlabelled root and `c:{label}:{rel}` for a
/// labelled one; `n:{rel}` is the notebook's own tree and is not a corpus folder at all. The
/// display key puts the label back in front with a `/`, so a folder row is in the same space as
/// the file keys under it (`L/sub`, and `L` for a labelled root's own directory). An unrecognised
/// label is treated as part of the relative path — the same defensive fallback `split_doc_key`
/// uses for a key left behind by a since-removed root.
fn corpus_dir_key(key: &str, roots: &[Root]) -> Option<String> {
    let rest = key.strip_prefix("c:")?;
    if let Some((label, rel)) = rest.split_once(':') {
        if roots.iter().any(|r| r.label == label) {
            return Some(if rel.is_empty() {
                label.to_string()
            } else {
                format!("{label}/{rel}")
            });
        }
    }
    Some(rest.to_string())
}

/// The one nanosecond-to-second conversion. 0 is a failed `stat`, not a date in 1970.
fn dirsig_secs(nanos: u128) -> Option<u64> {
    if nanos == 0 {
        return None;
    }
    u64::try_from(nanos / NANOS_PER_SEC).ok()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::manifest::{FileSig, Manifest};
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    fn corpus() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    /// Takes bare folder dates: every fixture here is about the mtime half, which is the only half
    /// `fd` reads, so they say `1_700_000_000_000_000_000` and this builds the stored shape.
    fn put_dirsig(base: &Path, map: &BTreeMap<String, u128>) {
        let map: BTreeMap<String, crate::index::store::DirSig> = map
            .iter()
            .map(|(k, &mtime_nanos)| {
                (
                    k.clone(),
                    crate::index::store::DirSig {
                        mtime_nanos,
                        files: 0,
                    },
                )
            })
            .collect();
        let g = base.join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(g.join("dirsig"), serde_json::to_string(&map).unwrap()).unwrap();
    }

    fn chunk(key: &str, ft: &str) -> Chunk {
        Chunk::labelled(PathBuf::from(key), ft.into(), "S1".into(), "body".into())
    }

    fn sig(mtime_secs: u64, size: u64) -> FileSig {
        FileSig { mtime_secs, size }
    }

    fn find<'a>(s: &'a Snapshot, key: &str) -> &'a Entry {
        s.entries
            .iter()
            .find(|e| e.key == key)
            .unwrap_or_else(|| panic!("no entry for {key:?}: {:?}", s.entries))
    }

    fn snap(idx: &DocIndex, base: &Path) -> Snapshot {
        let roots = idx.roots.clone();
        snapshot(idx, &roots, base).unwrap()
    }

    /// `kb fd` answers about names, dates and sizes. It must not decompress a single chunk's text to
    /// do it — the owner measured tens of seconds on `E:/`, and the cost was one `iter_chunks` pass
    /// fetching every chunk's whole stored record for two fields.
    ///
    /// Wiring, not capability: the cheap primitive existed one commit before this and `snapshot`
    /// still went the expensive way.
    #[test]
    fn a_snapshot_reads_no_stored_record() {
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        // Three chunks for `two.md`, so the count is not trivially 1.
        idx.write_chunks(&[
            chunk("one.md", "md"),
            chunk("two.md", "md"),
            chunk("two.md", "md"),
            chunk("two.md", "md"),
        ])
        .unwrap();
        let before = crate::index::store::stored_fetch_probe::count();
        let s = snap(&idx, d.path());
        assert_eq!(
            crate::index::store::stored_fetch_probe::count(),
            before,
            "no chunk text may be read to answer a question about names and dates"
        );
        assert_eq!(
            find(&s, "two.md").chunks,
            Some(3),
            "and the chunk count is still right: {:?}",
            s.entries
        );
    }

    #[test]
    fn a_folders_nanosecond_mtime_is_converted_to_seconds_once() {
        // dirsig stores `d.as_nanos()`; FileSig stores seconds. Both sides must come back in
        // seconds, or `--changed-within` compares ~1.7e18 against ~1.7e9 and a rendered folder
        // date lands in the year 57 000 000 000.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        idx.write_chunks(&[chunk("sub/a.md", "md")]).unwrap();
        let mut m = Manifest::default();
        m.files
            .insert("sub/a.md".to_string(), sig(1_700_000_000, 11));
        m.save(d.path()).unwrap();
        put_dirsig(
            d.path(),
            &BTreeMap::from([
                ("c:".to_string(), 1_700_000_123_456_789_000u128),
                ("c:sub".to_string(), 1_700_000_000_000_000_000u128),
            ]),
        );

        let s = snap(&idx, d.path());
        assert_eq!(find(&s, "sub").mtime_secs, Some(1_700_000_000));
        assert_eq!(find(&s, "sub/a.md").mtime_secs, Some(1_700_000_000));
        // Truncating division, not rounding: 1_700_000_123.456… seconds.
        assert_eq!(find(&s, "").mtime_secs, Some(1_700_000_123));
    }

    #[test]
    fn a_real_index_pass_puts_folder_and_file_mtimes_in_the_same_era() {
        // The synthetic test above pins the arithmetic; this one pins the KEY SHAPES against the
        // real writer (the `c:` prefix and the relative path under it), which no hand-written map
        // can.
        let d = corpus();
        std::fs::create_dir_all(d.path().join("sub")).unwrap();
        std::fs::write(d.path().join("sub").join("a.md"), b"# A\nbody\n").unwrap();
        crate::index::store::index_dir(d.path(), false).unwrap();
        let idx = DocIndex::open_or_create(d.path()).unwrap();

        let s = snap(&idx, d.path());
        let file = find(&s, "sub/a.md").mtime_secs.expect("file mtime");
        let folder = find(&s, "sub").mtime_secs.expect("folder mtime");
        assert!(
            file.abs_diff(folder) < 86_400,
            "file {file} and folder {folder} are not in the same era"
        );
    }

    #[test]
    fn a_file_in_the_index_but_absent_from_the_manifest_does_not_panic() {
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        idx.write_chunks(&[chunk("orphan.md", "md")]).unwrap();

        let s = snap(&idx, d.path());
        let e = find(&s, "orphan.md");
        assert!(e.indexed, "it IS in the index");
        assert_eq!(e.mtime_secs, None, "no manifest row, no metadata");
        assert_eq!(e.size, None);
        assert_eq!(e.chunks, Some(1));
    }

    #[test]
    fn a_manifest_file_missing_from_the_index_is_reported_as_not_indexed() {
        // The walked-but-not-indexed state: the manifest keeps a permanently failing file's
        // signature deliberately, so the pass that follows treats it as unchanged.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        idx.write_chunks(&[chunk("ok.md", "md")]).unwrap();
        let mut m = Manifest::default();
        m.files.insert("ok.md".to_string(), sig(1_700_000_000, 9));
        m.files
            .insert("broken.pdf".to_string(), sig(1_700_000_000, 4096));
        m.save(d.path()).unwrap();

        let s = snap(&idx, d.path());
        let e = find(&s, "broken.pdf");
        assert!(!e.indexed, "walked, never indexed");
        assert_eq!(e.chunks, None, "nothing in the index to count");
        assert_eq!(e.size, Some(4096), "but the manifest knows its size");
        assert!(find(&s, "ok.md").indexed);
    }

    #[test]
    fn a_zero_dirsig_entry_is_marked_unsettled() {
        // A failed `stat` stores 0. A dir REVERTED by `settled_dirsig` keeps its previous value and
        // is indistinguishable in the file — which is why the folder-mtime caveat is emitted for
        // every `--changed-*` on a folder, not only for these.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        put_dirsig(
            d.path(),
            &BTreeMap::from([
                ("c:good".to_string(), 1_700_000_000_000_000_000u128),
                ("c:unstattable".to_string(), 0u128),
            ]),
        );

        let s = snap(&idx, d.path());
        assert!(find(&s, "good").mtime_is_settled);
        let bad = find(&s, "unstattable");
        assert!(!bad.mtime_is_settled);
        assert_eq!(bad.mtime_secs, None, "0 is not a date");
    }

    #[test]
    fn note_directories_are_not_listed_as_corpus_folders() {
        // `dirsig` holds the notebook's dirs under `n:`. Listing them as corpus folders would
        // contradict the note exclusion.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        put_dirsig(
            d.path(),
            &BTreeMap::from([
                ("c:real".to_string(), 1_700_000_000_000_000_000u128),
                ("n:notes-only".to_string(), 1_700_000_000_000_000_000u128),
            ]),
        );

        let s = snap(&idx, d.path());
        assert!(s.entries.iter().any(|e| e.key == "real"));
        assert!(
            !s.entries.iter().any(|e| e.key == "notes-only"),
            "an `n:` dir belongs to the notebook, not the corpus: {:?}",
            s.entries
        );
    }

    #[test]
    fn a_labelled_roots_folder_key_carries_its_label() {
        // `dirsig` writes `c:{label}:{rel}` for a labelled root. The row a caller sees has to be
        // in the same space as the file keys under it, which are `{label}/{rel}`.
        const NS: u128 = 1_700_000_000_000_000_000;
        let d = corpus();
        let roots = vec![Root {
            label: "L".to_string(),
            path: d.path().to_path_buf(),
        }];
        let idx = DocIndex::open_or_create_at(&roots, d.path()).unwrap();
        put_dirsig(
            d.path(),
            &BTreeMap::from([
                ("c:L:".to_string(), NS),
                ("c:L:sub/deep".to_string(), NS),
                ("c:unclaimed:x".to_string(), NS),
            ]),
        );

        let s = snapshot(&idx, &roots, d.path()).unwrap();
        assert!(s.entries.iter().any(|e| e.key == "L"), "{:?}", s.entries);
        assert!(
            s.entries.iter().any(|e| e.key == "L/sub/deep"),
            "{:?}",
            s.entries
        );
        // A label no root claims is not a label — the whole remainder is the path.
        assert!(
            s.entries.iter().any(|e| e.key == "unclaimed:x"),
            "{:?}",
            s.entries
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn note_metadata_comes_from_manifest_notes_not_files() {
        // Notes are real chunks in the same index with `file_type = "note"` and a bare key, but
        // their signatures live in `manifest.notes` — a different map from `files`.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        idx.write_chunks(&[chunk("doc.md/limits.csp", "note")])
            .unwrap();
        let mut m = Manifest::default();
        m.notes
            .insert("doc.md/limits.csp".to_string(), sig(1_700_000_777, 777));
        // A same-named row in `files` must NOT be the one that answers.
        m.files.insert("doc.md/limits.csp".to_string(), sig(1, 1));
        m.save(d.path()).unwrap();

        let s = snap(&idx, d.path());
        let e = find(&s, "doc.md/limits.csp");
        assert!(e.is_note);
        assert_eq!(e.size, Some(777), "from `notes`, not `files`");
        assert_eq!(e.mtime_secs, Some(1_700_000_777));
    }

    #[test]
    fn the_as_of_is_the_manifests_written_at() {
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        Manifest::default().save(d.path()).unwrap();

        let s = snap(&idx, d.path());
        assert!(
            s.as_of_secs >= before,
            "as-of {} predates the save at {before}",
            s.as_of_secs
        );
        assert!(!s.stale, "a fresh manifest is not stale");
    }

    #[test]
    fn a_dirsig_key_splits_for_both_shapes() {
        let bare: Vec<Root> = vec![];
        assert_eq!(
            corpus_dir_key("c:sub/deep", &bare).as_deref(),
            Some("sub/deep")
        );
        assert_eq!(corpus_dir_key("c:", &bare).as_deref(), Some(""));
        let labelled = vec![Root {
            label: "L".to_string(),
            path: PathBuf::from("/x"),
        }];
        assert_eq!(
            corpus_dir_key("c:L:sub/deep", &labelled).as_deref(),
            Some("L/sub/deep")
        );
        assert_eq!(corpus_dir_key("n:anything", &labelled), None);
    }

    #[test]
    fn an_as_of_of_zero_falls_back_to_now_and_says_it_did() {
        // A manifest with no `written_at` would otherwise resolve `--changed-within 1d` against 0,
        // saturate, and match the whole corpus without a word.
        let old = Snapshot {
            as_of_secs: 0,
            stale: false,
            entries: vec![],
        };
        let (secs, fell_back) = old.as_of_or_now();
        assert!(fell_back);
        assert!(secs > 1_700_000_000, "{secs} is not a wall-clock instant");

        let known = Snapshot {
            as_of_secs: 42,
            stale: false,
            entries: vec![],
        };
        assert_eq!(known.as_of_or_now(), (42, false));
    }

    #[test]
    fn a_labelled_mount_and_a_bare_one_describe_the_same_tree_identically() {
        // Spec acceptance 5, against the REAL writer rather than a hand-written map: the same tree
        // indexed bare and as `--root L=…` must give the same depths and the same relative paths.
        let bare_dir = corpus();
        std::fs::create_dir_all(bare_dir.path().join("sub/deep")).unwrap();
        std::fs::write(bare_dir.path().join("sub/deep/a.md"), b"# A\nx\n").unwrap();
        crate::index::store::index_dir(bare_dir.path(), false).unwrap();
        let bare_idx = DocIndex::open_or_create(bare_dir.path()).unwrap();
        let bare = snap(&bare_idx, bare_dir.path());

        let lab_dir = corpus();
        std::fs::create_dir_all(lab_dir.path().join("sub/deep")).unwrap();
        std::fs::write(lab_dir.path().join("sub/deep/a.md"), b"# A\nx\n").unwrap();
        let roots = vec![Root {
            label: "L".to_string(),
            path: lab_dir.path().to_path_buf(),
        }];
        crate::index::store::index_dir_at(&roots, lab_dir.path(), false).unwrap();
        let lab_idx = DocIndex::open_or_create_at(&roots, lab_dir.path()).unwrap();
        let lab = snapshot(&lab_idx, &roots, lab_dir.path()).unwrap();

        let shape = |s: &Snapshot| {
            let mut v: Vec<(String, usize)> = s
                .entries
                .iter()
                .map(|e| {
                    let rel =
                        e.key
                            .strip_prefix("L/")
                            .unwrap_or(if e.key == "L" { "" } else { &e.key });
                    (rel.to_string(), e.depth)
                })
                .collect();
            v.sort();
            v
        };
        assert_eq!(
            shape(&bare),
            shape(&lab),
            "bare {:?} vs labelled {:?}",
            bare.entries,
            lab.entries
        );
        // And the labelled keys really are label-prefixed, i.e. the test is not comparing nothing.
        assert!(
            lab.entries.iter().any(|e| e.key == "L/sub/deep/a.md"),
            "{:?}",
            lab.entries
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn a_note_the_manifest_knows_but_the_index_lost_is_still_listed() {
        // The same courtesy `files` already gets. It matters most for the note that is most
        // likely to fail indexing — a full OCR text layer, which the notebook stores as ONE
        // chunk — and a note that silently vanishes from the view is the worst outcome for a
        // document whose only readable text it was.
        let d = corpus();
        let idx = DocIndex::open_or_create(d.path()).unwrap();
        idx.write_chunks(&[chunk("doc.pdf/ok.md", "note")]).unwrap();
        let mut m = Manifest::default();
        m.notes
            .insert("doc.pdf/ok.md".to_string(), sig(1_700_000_000, 10));
        m.notes
            .insert("doc.pdf/ocr.md".to_string(), sig(1_700_000_000, 9_000_000));
        m.save(d.path()).unwrap();

        let s = snap(&idx, d.path());
        let lost = find(&s, "doc.pdf/ocr.md");
        assert!(lost.is_note, "a note, not a corpus file");
        assert!(!lost.indexed, "the index does not have it");
        assert_eq!(lost.chunks, None);
        assert_eq!(lost.size, Some(9_000_000), "the manifest knows its size");
        assert!(find(&s, "doc.pdf/ok.md").indexed);
    }
}
