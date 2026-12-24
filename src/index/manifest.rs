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
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            files: BTreeMap::new(),
            notes: BTreeMap::new(),
            unresolved_links: Vec::new(),
            index_schema_version: default_index_schema_version(),
            written_at: 0,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What JSON actually costs at scale, measured on the real `Manifest::load`/`save` rather than
    /// extrapolated from 504 entries.
    ///
    /// The question it answers: whether the manifest needs a different format at all, and if so
    /// from how many documents. Synthetic on purpose — the largest manifest on the development
    /// machine is 96 KB, and the corpus with a 731 MB index carries a 6.7 KB one, because manifest
    /// size tracks DOCUMENTS and index size tracks CHUNKS.
    ///
    /// HARVEST RUN: the assertion below is deliberately impossible so the numbers reach the log —
    /// `cargo test` hides the output of a passing test and CI has no `--nocapture`. It is replaced
    /// by a real budget in the next commit.
    #[test]
    fn what_json_costs_at_scale() {
        let mut report = String::new();
        for n in [100_000usize, 300_000, 1_000_000] {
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
            // Split, because it decides which fix applies: if the cost is SERIALISING, a faster
            // format is enough; if it is WRITING 70 MB, only not rewriting the whole file helps —
            // an append-only log, or a store with single-row update.
            let t_ser = std::time::Instant::now();
            let json = serde_json::to_string(&m).unwrap();
            let ser = t_ser.elapsed();
            assert!(!json.is_empty());
            drop(json);
            let t0 = std::time::Instant::now();
            m.save(dir.path()).unwrap();
            let save = t0.elapsed();
            let bytes = std::fs::metadata(manifest_path(dir.path()))
                .map(|md| md.len())
                .unwrap_or(0);
            let t1 = std::time::Instant::now();
            let back = Manifest::load(dir.path());
            let load = t1.elapsed();
            assert_eq!(back.files.len(), n, "round-trip keeps every entry");
            report.push_str(&format!(
                "\n  {n:>9} docs: {bytes:>12} bytes | serialise {ser:>9.1?} | write {:>9.1?} | \
                 save(total) {save:>9.1?} | load {load:>9.1?}",
                save.saturating_sub(ser)
            ));
        }
        panic!("MANIFEST COST AT SCALE (harvest run, see this test's doc comment):{report}\n");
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
