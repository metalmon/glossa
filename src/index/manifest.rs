use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSig {
    pub mtime_secs: u64,
    pub size: u64,
}

fn default_index_schema_version() -> u32 {
    1
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub files: BTreeMap<String, FileSig>,
    /// Notebook note files under `.glossa/notes`, keyed by path relative to the notes root
    /// (`doc.md/limits.csp`). `#[serde(default)]` so manifests written before this field existed
    /// still load. Lets `scan_delta` notice notes written outside `note()`.
    #[serde(default)]
    pub notes: BTreeMap<String, FileSig>,
    /// Cross-document `(src, raw_target)` links collected on the last full pass whose target did
    /// not resolve to an indexed document. `#[serde(default)]` so manifests written before this
    /// field existed still load (empty = no known dangling links). Re-derived wholesale by every
    /// full `index_dir` pass (§`resolve_reference_links`), so a later pass that adds the missing
    /// target clears the entry automatically.
    #[serde(default)]
    pub unresolved_links: Vec<(String, String)>,
    #[serde(default = "default_index_schema_version")]
    pub index_schema_version: u32,
    /// Unix seconds at which this manifest was last written — the as-of an `fdq` answer reports,
    /// and what its `--changed-*` bounds are resolved against (never wall-clock `now`, or a
    /// rate-gated freshen answers about a different minute than it reports). Stamped by
    /// [`Manifest::save`] itself, so no call site can forget it. `#[serde(default)]` so manifests
    /// written before this field existed still load, with 0 meaning "unknown".
    #[serde(default)]
    pub written_at: u64,
    /// The corpus root IDENTITY this manifest was built from: sorted `(label, absolute path)`
    /// pairs.
    ///
    /// Exists so a pass can tell that the root set CHANGED, which the dirsig diff cannot be relied
    /// on to show: the dirsig may be missing or stale, and then a departed root produces no
    /// `removed` key at all and its documents are carried forward — searchable, for ever. A
    /// manifest key alone cannot answer it either, because `split_doc_key` returns an empty label
    /// both for a genuine bare-root key and for one whose label no longer resolves.
    ///
    /// The PATH is half the identity, and leaving it out was a hole: a root that keeps its label
    /// and changes its path produces an unchanged label set, so no full walk — while the old path's
    /// documents sit under the very keys the new path now writes. Labels collide; paths are what
    /// distinguish them.
    ///
    /// `#[serde(default)]` so manifests written before this field existed still load. An EMPTY
    /// vector means **unknown**, and unknown forces the full walk: a scoped pass cannot verify what
    /// it never looked at, and recording the current set after one would convert "we do not know"
    /// into "we checked" without checking. The cost is one WALK — a stat of the tree, not a
    /// re-extraction — once per deployment on upgrade; measured at ~69 s on the largest corpus here
    /// and 41 s of REINDEX on a 503-document one, so the walk alone is the cheaper half.
    #[serde(default)]
    pub root_identity: Vec<(String, String)>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            files: BTreeMap::new(),
            notes: BTreeMap::new(),
            unresolved_links: Vec::new(),
            index_schema_version: default_index_schema_version(),
            written_at: 0,
            root_identity: Vec::new(),
        }
    }
}

/// Where the manifest lives under a state base. `pub(crate)` because its MTIME is a signal two
/// other modules need — it is how a caller tells that the committed state advanced, including when
/// another PROCESS advanced it — and three hand-rolled `join(".glossa").join("manifest.json")`
/// chains is two too many.
pub(crate) fn manifest_path(dir: &Path) -> std::path::PathBuf {
    dir.join(".glossa").join("manifest.json")
}

/// The manifest's last-write time in nanoseconds since the epoch, or `0` when it cannot be read
/// (no manifest yet, or a transient share failure). Monotonic per write, so a caller can keep the
/// last value it saw and detect that SOMEBODY committed — itself, an earlier call, or a peer
/// process. Nanoseconds rather than [`FileSig`]'s seconds: two commits inside one second are
/// ordinary, and a second-granularity signal would miss the later one.
pub(crate) fn manifest_mtime_nanos(dir: &Path) -> u64 {
    std::fs::metadata(manifest_path(dir))
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

/// Atomically publish `data` to `path`: write a unique sibling temp file, then rename over the
/// target, so a concurrent reader never sees a half-written file. Retries a few times past a
/// transient Windows "Access is denied" (`ErrorKind::PermissionDenied`) — a just-created or
/// Defender-scanned file, or one briefly held open by a concurrent reader, can momentarily block
/// the rename. Mirrors the tantivy `with_writer_retry` backoff.
pub(crate) fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("f");
    let tmp = path.with_file_name(format!("{name}.tmp.{}", std::process::id()));
    let mut attempt = 0u32;
    loop {
        match std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path)) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < 5 && e.kind() == std::io::ErrorKind::PermissionDenied => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(u64::from(20 * attempt)));
            }
            Err(e) => return Err(e),
        }
    }
}

impl Manifest {
    pub fn load(dir: &Path) -> Manifest {
        let p = manifest_path(dir);
        match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
            Err(_) => Manifest::default(),
        }
    }

    /// Stamps [`Self::written_at`] with the current time, then publishes. `&mut self` so the
    /// stamp happens in the ONE place the file is written — every caller already holds the
    /// manifest mutably, and a per-call-site stamp is a list to forget an entry from.
    pub fn save(&mut self, dir: &Path) -> anyhow::Result<()> {
        self.written_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let p = manifest_path(dir);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Compact, not `to_string_pretty`. Measured 2026-12-22: the pretty form costs 191 bytes per
        // document (96 523 bytes for 504 entries on kb-test), and roughly half of that is newlines
        // and indentation — so a 100k-document corpus carries ~19 MB where ~10 MB says the same
        // thing, and every `Manifest::load` and `save` on the indexing path pays the difference
        // twice (read and write).
        //
        // The trade is readability: nothing in the tree parses this file as text or depends on its
        // layout (only `serde_json::from_str`, via `Manifest::load`), but a human debugging a corpus
        // can no longer eyeball it directly. `python -m json.tool` re-expands it; `jq` is not
        // installed on the maintainer's machine.
        let s = serde_json::to_string(self).context("serialize manifest")?;
        // Atomic publish (temp + rename, retrying past transient Windows Access-denied) so a
        // concurrent `Manifest::load` never reads a half-written file.
        atomic_write(&p, s.as_bytes()).with_context(|| format!("write manifest {p:?}"))?;
        Ok(())
    }

    /// True if the path is new or its signature differs from the recorded one.
    pub fn changed(&self, path: &str, sig: FileSig) -> bool {
        self.files.get(path) != Some(&sig)
    }

    /// Labels whose recorded path differs from the one configured now — their per-file signatures
    /// describe a DIFFERENT directory and must not be trusted to mean "unchanged".
    ///
    /// Why this is not paranoia: a signature is mtime plus size. Re-point a label from one copy of
    /// a tree to another — a restored backup, a second checkout, an rsync'd mirror — and a file at
    /// the same relative path can carry the same size and the same whole-second mtime while holding
    /// different bytes. It then reads as unchanged, is never re-extracted, and the index keeps
    /// serving the OLD directory's text under a key that now names the new one.
    ///
    /// A label the record does not mention at all is NOT included. Unknown earns a full walk, which
    /// is cheap and catches a dropped root; it does not earn distrusting every signature in the
    /// corpus, which would re-extract everything once per deployment on upgrade to clean a
    /// re-point that may never have happened.
    /// Labels the configuration RENAMED since this manifest was written, as `(old, new)`.
    ///
    /// A rename is the one root-set change that must not cost a re-extraction: the documents are
    /// the same documents at the same paths, only the label half of their keys moved. It is read
    /// off the identity rather than declared, because the configuration is the only place a label
    /// lives — a root is recorded here as `(label, absolute path)`, so a configured root whose PATH
    /// is already recorded under a DIFFERENT, now-departed label is a rename and nothing else.
    ///
    /// Deliberately narrow. Each of these disqualifies a candidate, and each is a case where
    /// "rename" would be a guess:
    /// - the new label is already recorded — then it is an existing root, not a new name;
    /// - two recorded roots share the path — then which one was renamed is unanswerable;
    /// - the old label is still configured — then the path gained a second root, which is an ADD;
    /// - two configured roots would rename the same old label — a split, not a rename;
    /// - a swap (`A`→`B` and `B`→`A`) — excluded by the first rule on both halves.
    ///
    /// A disqualified change is not refused, it is simply not a rename: the pass falls back to the
    /// full walk that reconciles any other root-set change.
    ///
    /// **The unlabeled root is never a side of a rename**, in either direction, so the bare ↔
    /// labeled move (a positional root going under `--root`, or coming back) still costs a full
    /// reconciliation. Its documents are keyed by their bare relative path, so the prefix that
    /// identifies them is the EMPTY one — it matches every key, including keys a previous,
    /// interrupted attempt already moved, which a resumed run then prefixes twice. Every other
    /// rename is idempotent precisely because its prefix stops matching once a key has moved, and
    /// that is the whole crash-safety argument; a direction that cannot have it does not get to
    /// borrow it.
    ///
    /// A label that could leave its own directory (`..`, absolute, or carrying a backslash) is not
    /// renameable either — the rename MOVES the notes mirror directory named after it.
    pub fn pending_label_renames(&self, current: &[(String, String)]) -> Vec<(String, String)> {
        use std::collections::HashSet;
        if self.root_identity.is_empty() {
            // Unknown identity (a manifest written before the field existed) cannot witness a
            // rename: every label reads as new. The full walk handles it, once, on upgrade.
            return Vec::new();
        }
        let recorded: HashSet<&str> = self.root_identity.iter().map(|(l, _)| l.as_str()).collect();
        let configured: HashSet<&str> = current.iter().map(|(l, _)| l.as_str()).collect();
        let mut renames: Vec<(String, String)> = Vec::new();
        for (label, path) in current {
            if recorded.contains(label.as_str()) {
                continue;
            }
            let mut at_path = self.root_identity.iter().filter(|(_, p)| p == path);
            let Some((old, _)) = at_path.next() else {
                continue;
            };
            if at_path.next().is_some() || configured.contains(old.as_str()) {
                continue;
            }
            if old.is_empty() || label.is_empty() {
                continue;
            }
            if !crate::root::label_is_path_safe(old) || !crate::root::label_is_path_safe(label) {
                continue;
            }
            renames.push((old.clone(), label.clone()));
        }
        // A split — two configured roots at the same path, so the same old label renamed twice —
        // leaves the second rename reading keys the first already moved. Not a rename.
        renames.sort();
        let mut by_old = renames.clone();
        by_old.dedup_by(|a, b| a.0 == b.0);
        if by_old.len() != renames.len() {
            return Vec::new();
        }
        renames
    }

    pub fn repointed_labels(
        &self,
        current: &[(String, String)],
    ) -> std::collections::HashSet<String> {
        current
            .iter()
            .filter(|(label, path)| {
                self.root_identity
                    .iter()
                    .any(|(l, p)| l == label && p != path)
            })
            .map(|(label, _)| label.clone())
            .collect()
    }
}

#[cfg(test)]
mod rename_detection_tests {
    use super::*;

    fn with_identity(pairs: &[(&str, &str)]) -> Manifest {
        Manifest {
            root_identity: pairs
                .iter()
                .map(|(l, p)| (l.to_string(), p.to_string()))
                .collect(),
            ..Default::default()
        }
    }

    fn current(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(l, p)| (l.to_string(), p.to_string()))
            .collect()
    }

    #[test]
    fn a_label_whose_path_is_already_recorded_under_a_departed_label_is_a_rename() {
        let m = with_identity(&[("docs", "/a"), ("specs", "/b")]);
        assert_eq!(
            m.pending_label_renames(&current(&[("guides", "/a"), ("specs", "/b")])),
            vec![("docs".to_string(), "guides".to_string())]
        );
    }

    #[test]
    fn a_root_at_a_new_path_is_an_addition_not_a_rename() {
        let m = with_identity(&[("docs", "/a")]);
        assert!(m
            .pending_label_renames(&current(&[("docs", "/a"), ("guides", "/c")]))
            .is_empty());
    }

    #[test]
    fn a_second_label_on_a_path_that_keeps_its_first_is_an_addition() {
        let m = with_identity(&[("docs", "/a")]);
        assert!(
            m.pending_label_renames(&current(&[("docs", "/a"), ("guides", "/a")]))
                .is_empty(),
            "the old label is still configured, so its documents are not going anywhere"
        );
    }

    #[test]
    fn a_swap_of_two_labels_is_not_a_rename() {
        let m = with_identity(&[("a", "/1"), ("b", "/2")]);
        assert!(
            m.pending_label_renames(&current(&[("b", "/1"), ("a", "/2")]))
                .is_empty(),
            "both new labels are already recorded, so neither half reads as a new name"
        );
    }

    #[test]
    fn a_split_of_one_label_into_two_is_not_a_rename() {
        let m = with_identity(&[("docs", "/a")]);
        assert!(
            m.pending_label_renames(&current(&[("x", "/a"), ("y", "/a")]))
                .is_empty(),
            "two configured roots at one path would rename the same documents twice"
        );
    }

    #[test]
    fn an_unknown_identity_witnesses_no_rename() {
        let m = Manifest::default();
        assert!(
            m.pending_label_renames(&current(&[("docs", "/a")]))
                .is_empty(),
            "a manifest written before the identity existed cannot tell a rename from a first pass"
        );
    }

    #[test]
    fn the_unlabeled_root_is_never_a_side_of_a_rename() {
        let out = with_identity(&[("", "/a")]);
        assert!(
            out.pending_label_renames(&current(&[("docs", "/a")]))
                .is_empty(),
            "the empty prefix matches every key, so a resumed attempt would prefix keys twice"
        );
        let back = with_identity(&[("docs", "/a")]);
        assert!(
            back.pending_label_renames(&current(&[("", "/a")]))
                .is_empty(),
            "and the way back is refused with it, so the rule is one rule and not a direction"
        );
    }

    /// The rename moves the notes mirror DIRECTORY named after the label, so a label that can
    /// address a directory above it is a write outside the corpus, not a rename.
    #[test]
    fn a_label_that_could_leave_its_own_directory_is_not_renameable() {
        for bad in ["..", "../up", "a/../..", "/abs", "back\\slash", "team/docs"] {
            let m = with_identity(&[("docs", "/a")]);
            assert!(
                m.pending_label_renames(&current(&[(bad, "/a")])).is_empty(),
                "renaming TO {bad:?} must not be read as a rename"
            );
            let m = with_identity(&[(bad, "/a")]);
            assert!(
                m.pending_label_renames(&current(&[("docs", "/a")]))
                    .is_empty(),
                "renaming FROM {bad:?} must not be read as a rename"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a manifest COSTS per document, pinned so a format regression cannot pass quietly.
    ///
    /// Measured 2026-12-24 on CI, three repeats per size on both platforms. The numbers, because
    /// the ledger had only an extrapolation from 504 entries and the decision rested on it:
    ///
    /// | docs | file | save (linux) | save (windows) | load (both) |
    /// |------|------|--------------|----------------|-------------|
    /// | 100k | 6.9 MB | 18 ms | 22 ms | 33-47 ms |
    /// | 1M | 70 MB | 0.15-0.20 s | **4.2-6.7 s** | 0.36-0.45 s |
    ///
    /// So JSON itself is not the cost anywhere: serialising and parsing are cheap, and reading 70 MB
    /// takes 0.4 s on both platforms (the server caches it by mtime besides). The one expensive
    /// operation is WRITING a large file on Windows — thirty times slower than Linux for identical
    /// bytes, which is a per-file cost we do not control except by writing less. At the sizes
    /// actually in view (tens of thousands of documents) there is no problem to fix: 18-24 ms.
    ///
    /// This test keeps the SIZE, not the timings: bytes-per-document reproduced across all six
    /// measurements, while the times vary threefold with runner load. The size is also what a real
    /// regression would move — reverting to `to_string_pretty` would roughly double it.
    #[test]
    fn a_manifest_costs_about_seventy_bytes_per_document() {
        let n = 100_000usize;
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::default();
        for i in 0..n {
            m.files.insert(
                format!("docs/sub{:03}/file{:07}.pdf", i % 500, i),
                FileSig {
                    mtime_secs: 1_700_000_000 + i as u64,
                    size: 4096 + i as u64,
                },
            );
        }
        m.save(dir.path()).unwrap();
        let bytes = std::fs::metadata(manifest_path(dir.path())).unwrap().len();
        let per = bytes as f64 / n as f64;
        assert!(
            (60.0..90.0).contains(&per),
            "about 70 bytes per document, compact: got {per:.0} ({bytes} bytes for {n}). Below 60              means the shape changed; above 90 means something re-expanded the JSON."
        );
        assert_eq!(
            Manifest::load(dir.path()).files.len(),
            n,
            "and it round-trips every entry"
        );
    }

    #[test]
    fn roundtrips_and_detects_change() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::default();
        m.files.insert(
            "a.md".into(),
            FileSig {
                mtime_secs: 10,
                size: 20,
            },
        );
        m.save(dir.path()).unwrap();

        let loaded = Manifest::load(dir.path());
        assert_eq!(
            loaded.files.get("a.md"),
            Some(&FileSig {
                mtime_secs: 10,
                size: 20
            })
        );
        assert!(!loaded.changed(
            "a.md",
            FileSig {
                mtime_secs: 10,
                size: 20
            }
        ));
        assert!(loaded.changed(
            "a.md",
            FileSig {
                mtime_secs: 11,
                size: 20
            }
        ));
        assert!(loaded.changed(
            "new.md",
            FileSig {
                mtime_secs: 1,
                size: 1
            }
        ));
    }

    #[test]
    fn save_is_atomic_temp_plus_rename() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::default();
        m.files.insert(
            "a.md".into(),
            FileSig {
                mtime_secs: 3,
                size: 4,
            },
        );
        m.save(dir.path()).unwrap();
        // No leftover temp file (pid-suffixed), and the manifest round-trips.
        let temps: Vec<_> = std::fs::read_dir(dir.path().join(".glossa"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp"))
            .collect();
        assert!(temps.is_empty(), "temp files cleaned up: {temps:?}");
        let loaded = Manifest::load(dir.path());
        assert_eq!(
            loaded.files.get("a.md"),
            Some(&FileSig {
                mtime_secs: 3,
                size: 4
            })
        );
        // Saving again over an existing file still works (rename overwrites).
        m.files.insert(
            "b.md".into(),
            FileSig {
                mtime_secs: 5,
                size: 6,
            },
        );
        m.save(dir.path()).unwrap();
        assert_eq!(Manifest::load(dir.path()).files.len(), 2);
    }

    #[test]
    fn atomic_write_publishes_and_leaves_no_temp() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        atomic_write(&p, b"first").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "first");
        // Rename over an existing target works.
        atomic_write(&p, b"second").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "second");
        // No temp siblings left behind.
        let temps: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(temps.is_empty(), "no temp files left: {temps:?}");
    }

    #[test]
    fn notes_roundtrip_and_default_to_empty() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::default();
        m.notes.insert(
            "doc.md/limits.csp".into(),
            FileSig {
                mtime_secs: 7,
                size: 9,
            },
        );
        m.save(dir.path()).unwrap();
        let loaded = Manifest::load(dir.path());
        assert_eq!(loaded.notes.len(), 1);
        assert_eq!(
            loaded.notes.get("doc.md/limits.csp"),
            Some(&FileSig {
                mtime_secs: 7,
                size: 9
            })
        );
        // A manifest written before the field existed still parses (notes = empty).
        let old = r#"{"files":{"a.md":{"mtime_secs":1,"size":2}},"index_schema_version":2}"#;
        let parsed: Manifest = serde_json::from_str(old).unwrap();
        assert!(parsed.notes.is_empty());
    }

    #[test]
    fn manifest_roundtrips_unresolved_links() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::default();
        m.unresolved_links.push(("a.md".into(), "b.md".into()));
        m.save(dir.path()).unwrap();
        assert_eq!(
            Manifest::load(dir.path()).unresolved_links,
            vec![("a.md".to_string(), "b.md".to_string())]
        );
        // Old manifest without the field still loads.
        let old = r#"{"files":{},"index_schema_version":2}"#;
        assert!(serde_json::from_str::<Manifest>(old)
            .unwrap()
            .unresolved_links
            .is_empty());
    }

    #[test]
    fn written_at_defaults_on_an_old_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join("manifest.json"),
            br#"{"files":{},"index_schema_version":1}"#,
        )
        .unwrap();
        let m = Manifest::load(dir.path());
        assert_eq!(m.written_at, 0, "an old manifest has no written-at");
        assert!(m.files.is_empty());
    }
}
