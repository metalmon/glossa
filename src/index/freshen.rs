//! Freshness orchestration around [`crate::index::store::freshen_blocking_at`] — the part that
//! used to live in `GlossaServer::freshen_now` and therefore only existed when the `server` feature
//! was on.
//!
//! It is here because `freshen_blocking_at` is the easy half. The hard half is everything around
//! it: the min-rescan window that keeps a hot read path from paying a stat walk per request, and
//! the reader swap that has to follow a commit. An embedder that links glossa as a library (no
//! tokio, no axum, no port) had neither, and reimplemented the first while missing the second —
//! which looks exactly like "the index never updates", because serving keeps reading the handle it
//! opened at startup.
//!
//! Deliberately synchronous and transport-free: the server wraps it in its own `spawn_blocking`,
//! an embedder calls it inline. Counters come back as DATA ([`Outcome`]) rather than being written
//! into gauges in here — metrics belong to whichever face has them, and the embedder has none.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::index::store::IndexStats;
use crate::root::Root;

/// What one [`Freshener::freshen`] call did. `Ran` carries the pass statistics unchanged, so a
/// caller that has gauges can fill them and a caller that has none can ignore them.
///
/// Note what `Ran` does NOT tell you: `freshen_blocking_at` returns all-zero statistics both when
/// the directory signature matched (nothing to do, the cheap path) and when it walked and found
/// nothing. Distinguishing those needs a change inside that function; until then treat all-zero as
/// "no work was owed" and read [`Outcome::corpus_changed`] for the only question a caller must act
/// on.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The min-rescan window had not elapsed. Nothing was walked, nothing was stat'd, no gauge
    /// should move: a skipped call must not mask the mid-copy and empty-mount holds that live
    /// inside the walk it skipped.
    Skipped,
    /// The pass ran to a conclusion.
    Ran(IndexStats),
    /// The pass failed. Freshness is best-effort everywhere it is used, so the caller decides
    /// whether that is fatal; it never is for serving.
    Failed(String),
}

impl Outcome {
    /// Whether documents entered or left the index — the one fact a caller MUST act on, because a
    /// derived layer (graph staleness, caches) and anything holding its own reader are now behind.
    pub fn corpus_changed(&self) -> bool {
        match self {
            Outcome::Ran(s) => s.added + s.removed > 0,
            _ => false,
        }
    }
}

/// The reader a pass must refresh when the corpus changed.
///
/// A trait rather than a concrete handle because the two faces hold different things: the MCP
/// server has a `GraphHandle`, and an embedder that never touches the graph (`Tier::Reader`) holds
/// a bare `DocIndex`. Passing `None` to dodge the type mismatch would drop the swap — the exact
/// mistake this module exists to make impossible — so the obligation stays in the signature and
/// each face says, in three lines, how its reader is reopened.
pub trait ReaderSwap {
    /// Reopen the served index. Called ONLY after a pass that added or removed documents.
    fn refresh_reader(&self) -> anyhow::Result<()>;
}

impl ReaderSwap for crate::graph::handle::GraphHandle {
    fn refresh_reader(&self) -> anyhow::Result<()> {
        self.refresh_idx()
    }
}

/// Whether a freshen is owed, given the clock. Pure so the window is testable without sleeping:
/// `last_ms == 0` (never freshened) is always due.
pub fn due(now_ms: u64, last_ms: u64, window_ms: u64) -> bool {
    last_ms == 0 || now_ms.saturating_sub(last_ms) >= window_ms
}

/// Freshness for one corpus: owns the window, runs the pass, and swaps the served reader when the
/// corpus changed.
pub struct Freshener {
    roots: Vec<Root>,
    state_base: PathBuf,
    /// How long to wait for a PEER's index lock before giving up — not the discovery budget below.
    lock_timeout: Duration,
    /// Budget for DISCOVERY, not for the call: how long the scan may keep taking directories
    /// before it leaves the rest to the next pass. `None` reads
    /// `GLOSSA_FRESHEN_DEADLINE_MS` (3 s), which is right for freshness before serving — somebody
    /// is waiting on that answer. It is wrong for the first collection of a newly added folder,
    /// where nobody waits and a short budget turns a large folder into "indexing forever": each
    /// call grabs three seconds of directories and hands the rest back. One index, two jobs, and a
    /// process-wide environment variable cannot express both — hence a field.
    discovery_budget: Option<Duration>,
    last_ms: AtomicU64,
}

impl Freshener {
    pub fn new(roots: Vec<Root>, state_base: &Path) -> Self {
        Self {
            roots,
            state_base: state_base.to_path_buf(),
            lock_timeout: Duration::from_secs(3),
            discovery_budget: None,
            last_ms: AtomicU64::new(0),
        }
    }

    /// Override the peer-lock wait. The default matches what the MCP server has always passed.
    pub fn with_lock_timeout(mut self, t: Duration) -> Self {
        self.lock_timeout = t;
        self
    }

    /// Set the DISCOVERY budget (see the field). Pass a long one — or
    /// [`Freshener::until_converged`] — for first collection; leave it alone for serving.
    pub fn with_discovery_budget(mut self, t: Duration) -> Self {
        self.discovery_budget = Some(t);
        self
    }

    /// Let discovery run to convergence: no budget at all, for the job nobody is waiting on.
    /// Honest about what it costs — the pass returns when the corpus is swept, not sooner.
    pub fn until_converged(mut self) -> Self {
        self.discovery_budget = Some(Duration::from_secs(u32::MAX as u64));
        self
    }

    /// When the last pass started, in `trace::now_ms` units; `0` until the first one. Exposed
    /// because the window is the behaviour under test ("a gated call changes nothing") and a gauge
    /// in a server face wants the same number.
    pub fn last_ms(&self) -> u64 {
        self.last_ms.load(Ordering::Relaxed)
    }

    /// Is a pass owed right now? Exposed so a caller with gauges can decide whether to touch them
    /// BEFORE the pass starts — [`Freshener::freshen`] re-checks the same window, so a caller that
    /// skips this cannot accidentally lose it.
    ///
    /// A FRESH `Freshener` IS ALWAYS DUE (`last_ms == 0`), and that is a contract, not an accident:
    /// a face that constructs one per pass — to be certain the window never swallows a pass it
    /// owes — may treat [`Outcome::Skipped`] from such an instance as a broken invariant and fail
    /// loudly. `the_window_is_pure_and_a_first_call_is_always_due` pins it.
    pub fn due_now(&self) -> bool {
        due(
            crate::trace::now_ms(),
            self.last_ms.load(Ordering::Relaxed),
            crate::index::store::min_rescan_ms(),
        )
    }

    /// Run one pass if the window has elapsed, then — only when the corpus actually changed — swap
    /// `reader`'s `DocIndex` for a freshly opened one.
    ///
    /// The swap is in here on purpose. A commit made through freshen's own `Index` is not reliably
    /// visible to an already-open reader: tantivy's auto-reload rides a filesystem watcher that is
    /// dead on the network folders this engine targets. Leaving the swap to the caller is the one
    /// mistake that produces a silent, permanent "the index never updates", so the only way to get
    /// a pass is to hand over the reader that must follow it.
    ///
    /// `None` IS A SUPPORTED FORM, not a loophole, and both current faces use it for sound reasons:
    /// the server has not built its handle yet (it builds lazily) and runs its own richer hook
    /// afterwards; an embedder that opens the index per call has no long-lived reader to swap, so
    /// the next read is fresh by construction. Do not tighten this signature to demand a
    /// [`ReaderSwap`] — that would break the second case, where there is nothing to implement it
    /// over but a wrapper around "open it again". What `None` must never be is a way around the
    /// type when a long-lived reader DOES exist: that reader will not see the commit, because
    /// tantivy's auto-reload rides a filesystem watcher that is dead on the network folders this
    /// engine targets.
    pub fn freshen(&self, reader: Option<&dyn ReaderSwap>) -> Outcome {
        if !self.due_now() {
            return Outcome::Skipped;
        }
        self.last_ms
            .store(crate::trace::now_ms(), Ordering::Relaxed);

        let outcome = match crate::index::store::freshen_blocking_at_with_budget(
            &self.roots,
            &self.state_base,
            self.lock_timeout,
            self.discovery_budget,
        ) {
            Ok(stats) => Outcome::Ran(stats),
            Err(e) => Outcome::Failed(format!("{e:#}")),
        };

        if outcome.corpus_changed() {
            if let Some(h) = reader {
                if let Err(e) = h.refresh_reader() {
                    tracing::warn!(
                        "search index refresh after freshen failed \
                         (serving may be stale until the next change): {e:#}"
                    );
                }
            }
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_pure_and_a_first_call_is_always_due() {
        let w = 2000;
        assert!(due(0, 0, w), "never freshened must be due");
        assert!(due(5_000, 0, w), "last_ms 0 is due whatever the clock says");
        assert!(!due(1_000, 500, w), "inside the window");
        assert!(due(2_500, 500, w), "exactly at the window is due");
        assert!(due(9_000, 500, w), "past the window");
        // A clock that went backwards must not wedge the window shut forever.
        assert!(
            !due(100, 5_000, w),
            "saturating_sub keeps this a no-op, not a panic"
        );
    }

    #[test]
    fn corpus_changed_is_true_only_when_documents_moved() {
        let mut s = IndexStats::default();
        assert!(
            !Outcome::Ran(s.clone()).corpus_changed(),
            "a no-op pass changed nothing"
        );
        s.unchanged = 40;
        assert!(
            !Outcome::Ran(s.clone()).corpus_changed(),
            "re-seeing the same documents is not a change"
        );
        s.added = 1;
        assert!(
            Outcome::Ran(s.clone()).corpus_changed(),
            "an added document is"
        );
        let r = IndexStats {
            removed: 1,
            ..Default::default()
        };
        assert!(Outcome::Ran(r).corpus_changed(), "so is a removed one");
        assert!(!Outcome::Skipped.corpus_changed());
        assert!(!Outcome::Failed("x".into()).corpus_changed());
    }

    /// The reader is refreshed exactly when documents moved, and not otherwise.
    ///
    /// This is the contract the whole module exists for: an embedder that holds a bare `DocIndex`
    /// implements [`ReaderSwap`] over it and can no longer forget the step, the way a naive
    /// `index.reload()` on an already-open handle forgets it — that handle never sees a commit made
    /// through freshen's own `Index`. The "not otherwise" half matters too: reopening the index on
    /// every gated call would put a cold open on the hot read path.
    #[test]
    fn the_reader_is_refreshed_exactly_when_the_corpus_moved() {
        struct Counting(std::cell::Cell<usize>);
        impl ReaderSwap for Counting {
            fn refresh_reader(&self) -> anyhow::Result<()> {
                self.0.set(self.0.get() + 1);
                Ok(())
            }
        }

        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(
            corpus.path().join("note.md"),
            "# Note

барбарис
",
        )
        .unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = || {
            vec![Root {
                label: String::new(),
                path: corpus.path().to_path_buf(),
            }]
        };
        let seen = Counting(std::cell::Cell::new(0));

        let first = Freshener::new(roots(), state.path());
        assert!(
            first.freshen(Some(&seen)).corpus_changed(),
            "the first pass indexes the note"
        );
        assert_eq!(
            seen.0.get(),
            1,
            "a changed corpus refreshes the reader once"
        );

        // Second call on the SAME freshener: inside the window, so nothing runs.
        assert_eq!(first.freshen(Some(&seen)), Outcome::Skipped);
        assert_eq!(seen.0.get(), 1, "a gated call must not reopen the index");

        // A fresh clock, but the corpus has not moved: the pass runs and still must not refresh.
        let again = Freshener::new(roots(), state.path());
        let out = again.freshen(Some(&seen));
        assert!(
            !out.corpus_changed(),
            "nothing moved on the second pass: {out:?}"
        );
        assert_eq!(
            seen.0.get(),
            1,
            "an unchanged corpus must not reopen the index"
        );
    }

    /// The discovery budget must actually REACH the scan, and spending it must not cost the work.
    ///
    /// Two different jobs share this index: freshness before serving (somebody waits — short
    /// budget, leave the rest for next time) and the first collection of an added folder (nobody
    /// waits — run to convergence). A budget that is merely stored and never threaded through
    /// would leave the second job indexing three seconds at a time forever, which is what the
    /// embedder's user watched for four days. A zero budget is the cheapest way to see the lever
    /// move: the scan stops before it takes a single directory.
    ///
    /// The second half matters as much: the abandoned pass must NOT record the directory
    /// signature, or the next pass would take the fast path and the file would stay invisible —
    /// the same silent "indexed, honest" that a timed-out pass must never claim. Each `Freshener`
    /// carries its own window clock, so the second one is due immediately.
    #[test]
    fn the_discovery_budget_reaches_the_scan_without_losing_the_work() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(
            corpus.path().join("note.md"),
            "# Note

барбарис
",
        )
        .unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = || {
            vec![Root {
                label: String::new(),
                path: corpus.path().to_path_buf(),
            }]
        };

        let starved =
            Freshener::new(roots(), state.path()).with_discovery_budget(Duration::from_millis(0));
        match starved.freshen(None) {
            Outcome::Ran(s) => assert_eq!(
                s.added, 0,
                "a spent budget must stop discovery before the first directory: {s:?}"
            ),
            other => panic!("expected a pass, got {other:?}"),
        }

        let patient = Freshener::new(roots(), state.path());
        match patient.freshen(None) {
            Outcome::Ran(s) => assert_eq!(
                s.added, 1,
                "the abandoned pass must not have recorded the dirsig, or this finds nothing: {s:?}"
            ),
            other => panic!("expected a pass, got {other:?}"),
        }
    }

    #[test]
    fn a_first_pass_indexes_and_the_next_call_is_skipped_by_the_window() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("note.md"), "# Note\n\nбарбарис\n").unwrap();
        let state = tempfile::tempdir().unwrap();
        let f = Freshener::new(
            vec![Root {
                label: String::new(),
                path: corpus.path().to_path_buf(),
            }],
            state.path(),
        );

        match f.freshen(None) {
            Outcome::Ran(s) => assert_eq!(s.added, 1, "the first pass indexes the note: {s:?}"),
            other => panic!("expected a pass, got {other:?}"),
        }
        assert_eq!(
            f.freshen(None),
            Outcome::Skipped,
            "the window must swallow the immediate second call"
        );
    }
}
