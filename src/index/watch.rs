//! A filesystem watcher per LOCAL corpus root, behind the `watch` feature.
//!
//! Its entire output is one [`EventFlag`]. It does not index, does not scope a pass to the path an
//! event named, and does not decide anything about freshness — a freshness loop reads the flag and
//! pulls its next pass in, bounded by [`crate::index::freshness::event_floor`]. That division is the
//! design: **correctness stays with the pass, which converges on its own; this buys latency only.**
//!
//! **Local roots only.** Notifications are not delivered reliably over SMB or NFS — Windows
//! `ReadDirectoryChangesW` over UNC needs SMB 3.0+ at both ends, Samba's recursive notification is
//! recursive only at the SMB layer, and a Linux CIFS/NFS client gets nothing — and partial delivery
//! is worse than none, because it looks like it works. [`crate::fs_detect`] decides, and anything it
//! cannot recognise counts as not local.
//!
//! **A root that cannot be watched in full is not watched at all.** inotify registers one watch per
//! directory, so a large tree can exhaust `fs.inotify.max_user_watches`; a half-registered root
//! reports some directories and not others, which is the failure above by another route. Such a root
//! is dropped from the watch and reported, and the scheduled pass covers it exactly as before.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use notify::{RecursiveMode, Watcher};

use crate::fs_detect::{FsDetector, FsKind};
use crate::index::freshness::EventFlag;
use crate::root::Root;

/// What became of one root, for the startup log. Watchability is static for the process's life, so
/// this is reported once and is not a gauge.
#[derive(Debug, Clone)]
pub struct RootWatchReport {
    /// The root's label, or empty for an unlabelled single root.
    pub label: String,
    pub kind: FsKind,
    pub watched: bool,
    /// Why not, when `watched` is false and the reason is not simply "it is a network root".
    pub reason: Option<String>,
}

/// Holds the watch for the life of its owner; dropping it unregisters everything.
pub struct RootWatcher {
    /// `None` when no root was watchable, which is the normal case for an all-network corpus.
    _inner: Option<notify::RecommendedWatcher>,
}

/// Start watching every `Local` root, and report on all of them.
///
/// `state_base` is accepted but not watched: state is not corpus content. In the default layout it
/// lives INSIDE a root, which is why the event filter matters more than the root list — see
/// `event_is_corpus_content`.
pub fn start(
    roots: &[Root],
    state_base: &Path,
    flag: EventFlag,
    det: &dyn FsDetector,
) -> (RootWatcher, Vec<RootWatchReport>) {
    let _ = state_base;
    let mut reports = Vec::new();
    let mut to_watch = Vec::new();

    for r in roots {
        // ABSOLUTISED, like every other consumer of a root in this tree. Classifying `r.path` as
        // given answered `Unknown` for a perfectly local corpus whenever the root arrived relative
        // — `kb mcp latency-corpus` from its parent directory — because a relative path carries no
        // drive prefix to ask `GetDriveTypeW` about, and Linux `statfs` would resolve it against the
        // process's cwd instead of the root. Found by RUNNING the server, not by a test: the unit
        // tests all pass absolute temp paths, and the reviews read the function rather than its
        // caller.
        let path = crate::index::store::abs_root(&r.path);
        let kind = det.classify(&path);
        match kind {
            FsKind::Local => to_watch.push(path.clone()),
            FsKind::Network | FsKind::Unknown => {}
        }
        reports.push(RootWatchReport {
            label: r.label.clone(),
            kind,
            watched: matches!(kind, FsKind::Local),
            reason: match kind {
                FsKind::Local => None,
                FsKind::Network => Some(
                    "network filesystem: notifications are not delivered reliably there"
                        .to_string(),
                ),
                FsKind::Unknown => {
                    Some("filesystem not recognised; treated as not local".to_string())
                }
            },
        });
    }

    if to_watch.is_empty() {
        return (RootWatcher { _inner: None }, reports);
    }

    let handler_flag = flag.clone();
    // Set once the watcher first reports lost events, so the warning does not storm.
    let lost_reported = Arc::new(AtomicBool::new(false));
    // `Config::default()` subscribes to `CORE | ACCESS_OPEN | ACCESS_CLOSE` and follows symlinks.
    // Both defaults are wrong here, and the first is a self-trigger worse than the `.glossa` one:
    //
    // - **ACCESS_* must go.** `ACCESS_OPEN` becomes `inotify`'s `IN_OPEN`, so every file OPEN
    //   raises an event — and a pass opens every file it extracts. The watcher would drive itself
    //   through the corpus, which no path filter can stop because those are genuine corpus paths.
    //   `CORE` is create, remove and the three modify kinds: exactly the changes a pass would act on.
    // - **Symlinks must not be followed**, because the pass does not: `walk::configure_ignore` says
    //   so explicitly, and a corpus root is the boundary an operator consented to index. A followed
    //   symlink would put the watcher on directories the pass never visits — events for files that
    //   will never be indexed, and watch-limit pressure for nothing.
    let config = notify::Config::default()
        .with_event_kinds(notify::EventKindMask::CORE)
        .with_follow_symlinks(false);
    let watcher = notify::RecommendedWatcher::new(
        move |res: notify::Result<notify::Event>| match res {
            Ok(event) => {
                if !event_is_corpus_content(&event) {
                    return;
                }
                // Once, not per event: a watch limit exhausted under load produces a stream of
                // these, and the spec asks for the line once rather than repeating.
                if event.need_rescan() && !lost_reported.swap(true, Ordering::Relaxed) {
                    // Events were lost — a queue overflow, or a watch that died. Nothing to do: the
                    // scheduled pass covers this root anyway, which is the whole point of the watcher
                    // being advisory. An operator seeing this repeatedly is looking at an exhausted
                    // watch limit.
                    tracing::warn!(
                        "filesystem watcher lost events; the scheduled pass still covers it"
                    );
                }
                handler_flag.raise();
            }
            Err(e) => tracing::warn!(error = %e, "filesystem watcher error"),
        },
        config,
    );

    let mut watcher = match watcher {
        Ok(w) => w,
        Err(e) => {
            tracing::warn!(error = %e, "could not start the filesystem watcher; passes run on their schedule");
            for rep in reports.iter_mut().filter(|r| r.watched) {
                rep.watched = false;
                rep.reason = Some(format!("the watcher could not be created: {e}"));
            }
            return (RootWatcher { _inner: None }, reports);
        }
    };

    for path in &to_watch {
        if let Err(e) = watcher.watch(path, RecursiveMode::Recursive) {
            // Registration failed partway. Unregister this root rather than keep a partial watch:
            // reporting some directories and not others looks like it works.
            let _ = watcher.unwatch(path);
            // By INDEX: `reports` is pushed one per root in `roots` order, so the position is exact.
            // Looking it up by (label, path) was only safe because `resolve_roots_from` rejects
            // duplicate labels — a guarantee this code has no reason to depend on.
            if let Some(rep) = roots
                .iter()
                .position(|rr| &crate::index::store::abs_root(&rr.path) == path)
                .and_then(|i| reports.get_mut(i))
            {
                rep.watched = false;
                rep.reason = Some(describe_watch_failure(&e, path));
            }
        }
    }

    (
        RootWatcher {
            _inner: Some(watcher),
        },
        reports,
    )
}

/// Does this event concern something the freshness pass would actually walk?
///
/// **The day-one defect this exists for:** in the DEFAULT layout `state_base` IS the primary root
/// (`root.rs:288`), so state lives at `<root>/.glossa`. Every pass writes `<root>/.glossa/dirsig`,
/// including a pass that found nothing — that is the no-op fast path's whole job. The pass's own
/// walk never sees it, because `collect_dir_mtimes` rejects `.glossa` in `filter_entry`. A watcher
/// that does not would observe the pass it just caused: pass, event, pass, forever, at the duty
/// ceiling, with nobody editing anything.
///
/// **`.glossa/notes` is the exception**, because the pass DOES walk notes (`store.rs:2056`). A
/// blanket `.glossa` filter would drop an event the pass would have acted on, breaking the very rule
/// this function states. Notes written by the agent sync the manifest themselves and generate no
/// loop; a HAND-edited note is what the exception is for.
///
/// Matched by path COMPONENT, not by prefix. On Windows that is what makes `C:\x\.glossa\dirsig`
/// and `\\?\C:\x\.glossa\dirsig` answer alike without a normalisation step — a prefix comparison
/// would have to know every prefix form. `Path::components` is platform-dependent, so on Linux a
/// Windows-spelled string is one component and falls through as corpus content; a Linux process
/// never receives such a path from notify, which is why that costs nothing.
///
/// An event that names no path, or that says events were lost, counts as corpus content: we do not
/// know what changed, and the cost of being wrong is one pass.
fn event_is_corpus_content(event: &notify::Event) -> bool {
    if event.need_rescan() || event.paths.is_empty() {
        return true;
    }
    event.paths.iter().any(|p| path_is_corpus_content(p))
}

/// `true` unless the path lies inside a `.glossa` directory other than its `notes` subtree.
fn path_is_corpus_content(p: &Path) -> bool {
    let mut parts = p.components();
    while let Some(c) = parts.next() {
        if c.as_os_str() == ".glossa" {
            return matches!(parts.next(), Some(next) if next.as_os_str() == "notes");
        }
    }
    true
}

/// The operator-facing reason a root is not watched, with the inotify limit called out by name.
///
/// `ENOSPC` from `inotify_add_watch` is the watch limit and nothing else, so it is worth its own
/// sentence; everything else is reported verbatim. The remedy is NOT in here — it differs by
/// platform and by distribution, and a log line that names one distribution's path is wrong
/// everywhere else. `docs/configuration.md` carries it.
fn describe_watch_failure(e: &notify::Error, path: &Path) -> String {
    // ENOSPC is Linux's "watch limit reached" and nothing else. The raw code is NOT portable — 28 is
    // `ERROR_OUT_OF_PAPER` on Windows — so the arm is gated rather than guarded by the number alone,
    // and `ReadDirectoryChangesW` has no watch count to exhaust in the first place.
    #[cfg(target_os = "linux")]
    if matches!(&e.kind, notify::ErrorKind::Io(io) if io.raw_os_error() == Some(28)) {
        let limit = std::fs::read_to_string("/proc/sys/fs/inotify/max_user_watches")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        return format!(
            "the inotify watch limit was reached. A recursive watch needs one watch per directory, \
             {} for this root; fs.inotify.max_user_watches is {}. Index freshness is unaffected — \
             the background pass still detects changes under this root, including in-place edits; \
             only the delay before detection is longer. To raise the limit, see \
             docs/configuration.md.",
            dirs_at_least(path, limit),
            limit.map(|n| n.to_string()).as_deref().unwrap_or("unreadable"),
        );
    }
    let _ = path;
    format!("the watch could not be registered: {e}")
}

/// How many directories the watch would need, counted only as far as the operator's arithmetic
/// requires: **capped at the limit itself**.
///
/// Counting the whole tree here was the review's worst finding, and it was mine. This runs on the
/// STARTUP path, before the maintenance loop is spawned — and the error it explains fires precisely
/// when the tree is enormous, so an uncapped walk of 62 313 directories (~69 s measured on the E:
/// corpus) would block the server coming up, to print one approximate number nobody needs exactly.
/// "More than the limit" is the whole answer: an operator raising a limit needs to know it is
/// exceeded, not by how much.
#[cfg(target_os = "linux")]
fn dirs_at_least(path: &Path, limit: Option<usize>) -> String {
    let cap = match limit {
        Some(l) => l.saturating_add(1),
        // No limit to compare against: count a little anyway, so the message is not empty, but
        // never walk a large tree on this path.
        None => 10_000,
    };
    let mut n = 0usize;
    let mut stack = vec![path.to_path_buf()];
    while let Some(d) = stack.pop() {
        if n >= cap {
            return format!("more than {cap}");
        }
        let Ok(rd) = std::fs::read_dir(&d) else {
            // Unreadable: it still needs a watch, so count it and do not descend.
            n += 1;
            continue;
        };
        n += 1;
        for e in rd.flatten() {
            // `file_type` does not follow symlinks, matching `with_follow_symlinks(false)` above —
            // so this counts the same set the watcher asked for.
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                stack.push(e.path());
            }
        }
    }
    format!("about {n}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Poll for the flag rather than sleeping a fixed amount: an event arrives in milliseconds when
    /// it arrives at all, but a loaded CI runner can delay the delivery thread, and a fixed sleep
    /// turns that delay into a spurious failure.
    fn flag_raised_within(flag: &EventFlag, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            if flag.is_raised() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        false
    }

    struct Fake(FsKind);
    impl FsDetector for Fake {
        fn classify(&self, _path: &Path) -> FsKind {
            self.0
        }
    }

    fn root_at(path: &Path, label: &str) -> Root {
        Root {
            label: label.to_string(),
            path: path.to_path_buf(),
        }
    }

    /// The filter, as a pure function over paths — the cases the two live-watcher tests below
    /// demonstrate end to end, asserted here without a filesystem or a timing window.
    #[test]
    fn the_filter_drops_state_but_keeps_notes_and_corpus() {
        // Unix spellings only. `Path::components` is PLATFORM-dependent: on Linux a backslash is an
        // ordinary character, so `\\?\C:\corpus\.glossa\dirsig` is ONE component with no `.glossa`
        // in it and the filter rightly lets it through — a Linux process never receives such a path
        // from notify. The Windows spellings are asserted in the `#[cfg(windows)]` test below.
        for p in [
            "/corpus/a.md",
            "/corpus/sub/deep/b.md",
            "/corpus/.glossa/notes/n.md",
            "/corpus/.glossa/notes/sub/n.md",
        ] {
            assert!(
                path_is_corpus_content(Path::new(p)),
                "must be treated as corpus content: {p}"
            );
        }
        for p in [
            "/corpus/.glossa/dirsig",
            "/corpus/.glossa/manifest.json",
            "/corpus/.glossa/index/meta.json",
            "/corpus/.glossa/graph.sqlite-wal",
        ] {
            assert!(
                !path_is_corpus_content(Path::new(p)),
                "must be dropped, or the pass that wrote it wakes the next one: {p}"
            );
        }
    }

    /// The Windows spellings, where the component match earns its keep: `\\?\C:\x\.glossa\dirsig`
    /// and `C:\x\.glossa\dirsig` are the same directory, and a prefix comparison would have to know
    /// about every prefix form to say so. Windows-only because these are not paths anywhere else.
    #[test]
    #[cfg(windows)]
    fn the_filter_sees_through_every_windows_path_spelling() {
        for p in [
            r"C:\corpus\.glossa\dirsig",
            r"\\?\C:\corpus\.glossa\dirsig",
            r"C:\corpus\.glossa\index\segment.store",
            r"\\server\share\corpus\.glossa\manifest.json",
        ] {
            assert!(
                !path_is_corpus_content(Path::new(p)),
                "must be dropped whatever the spelling: {p}"
            );
        }
        for p in [
            r"C:\corpus\a.md",
            r"\\?\C:\corpus\.glossa\notes\n.md",
            r"C:\corpus\.glossa\notes\sub\n.md",
        ] {
            assert!(
                path_is_corpus_content(Path::new(p)),
                "must be kept whatever the spelling: {p}"
            );
        }
    }

    /// Both kinds appear in the report, and only the local one is watched.
    #[test]
    fn a_network_root_is_reported_unwatched_and_a_local_one_watched() {
        let dir = tempfile::tempdir().unwrap();
        let flag = EventFlag::new();

        let (_w, reports) = start(
            &[root_at(dir.path(), "local")],
            dir.path(),
            flag.clone(),
            &Fake(FsKind::Local),
        );
        assert_eq!(reports.len(), 1);
        assert!(reports[0].watched, "a local root is watched");

        let (_w2, reports2) = start(
            &[root_at(dir.path(), "share")],
            dir.path(),
            flag,
            &Fake(FsKind::Network),
        );
        assert!(!reports2[0].watched, "a network root is not watched");
        assert!(
            reports2[0].reason.is_some(),
            "and says why, or an operator has nothing to act on"
        );
    }

    /// A RELATIVE root still classifies by what it points at.
    ///
    /// The regression this pins was found by running `kb mcp latency-corpus` from the parent
    /// directory: the root arrived relative, the classifier saw no drive prefix, answered `Unknown`,
    /// and a perfectly local corpus went unwatched. Every other test here passes an absolute temp
    /// path, which is exactly why none of them caught it, and two reviews read the function instead
    /// of its caller.
    #[test]
    fn a_relative_root_is_classified_by_what_it_resolves_to() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("corpus");
        std::fs::create_dir_all(&sub).unwrap();
        // The process's current directory is global state, like an env var, and this test has to
        // move it to have a relative path mean anything. `TEST_ENV_LOCK` is the tree's one mutex for
        // exactly that kind of change, so it is taken here even though no variable is set.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = std::env::current_dir().unwrap();
        // The real detector, not the fake: the point is that the PATH reaches it in a usable form.
        std::env::set_current_dir(dir.path()).unwrap();
        let (_w, reports) = start(
            &[root_at(Path::new("corpus"), "")],
            Path::new("corpus"),
            EventFlag::new(),
            &crate::fs_detect::SysFsDetector,
        );
        std::env::set_current_dir(prev).unwrap();

        assert!(
            reports[0].watched,
            "a relative root on local disk must still be watched, got {:?}",
            reports[0]
        );
    }

    /// A path that cannot be registered leaves its root reported unwatched, not half-watched.
    #[test]
    fn a_root_whose_registration_fails_is_reported_unwatched_rather_than_half_watched() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("not-here");
        let (_w, reports) = start(
            &[root_at(&missing, "gone")],
            dir.path(),
            EventFlag::new(),
            &Fake(FsKind::Local),
        );
        assert!(
            !reports[0].watched,
            "a root whose watch could not be registered must be reported unwatched"
        );
        assert!(reports[0].reason.is_some(), "with a reason");
    }

    /// The day-one defect: in the DEFAULT layout the state directory lives inside the root, and
    /// every pass writes `<root>/.glossa/dirsig` — including a pass that found nothing. The pass's
    /// own walk excludes `.glossa`; a watcher that does not would observe the pass it caused, raise
    /// the flag, cause the next pass, and never stop.
    #[test]
    fn a_pass_writing_its_own_state_does_not_raise_the_flag() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), "# A\nbody\n").unwrap();
        let flag = EventFlag::new();
        let (_w, _reports) = start(
            &[root_at(dir.path(), "")],
            dir.path(),
            flag.clone(),
            &Fake(FsKind::Local),
        );
        // Let the watch register before writing.
        std::thread::sleep(std::time::Duration::from_millis(300));

        // Exactly what a pass does, and nothing else.
        let glossa = dir.path().join(".glossa");
        std::fs::create_dir_all(&glossa).unwrap();
        std::fs::write(glossa.join("dirsig"), "{}").unwrap();
        // A fixed wait, not a poll: this asserts an ABSENCE, and an event that was going to arrive
        // arrives in milliseconds. One second is generous for that and cheap for the suite.
        std::thread::sleep(std::time::Duration::from_secs(1));

        assert!(
            !flag.is_raised(),
            "a pass writing its own state must not wake the next pass, or the watcher drives \
             itself at the duty ceiling with nobody editing anything"
        );
    }

    /// The exception the filter needs: the pass DOES walk `.glossa/notes`, so dropping its events
    /// would break the rule the filter exists to enforce.
    #[test]
    fn a_hand_edited_note_does_raise_the_flag() {
        let dir = tempfile::tempdir().unwrap();
        let notes = dir.path().join(".glossa").join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        let flag = EventFlag::new();
        let (_w, _reports) = start(
            &[root_at(dir.path(), "")],
            dir.path(),
            flag.clone(),
            &Fake(FsKind::Local),
        );
        std::thread::sleep(std::time::Duration::from_millis(300));

        std::fs::write(notes.join("n.md"), "hand edited\n").unwrap();

        assert!(
            flag_raised_within(&flag, std::time::Duration::from_secs(5)),
            "a note edited by hand is corpus content the pass walks, so its event counts"
        );
    }
}
