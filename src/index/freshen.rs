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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::index::store::IndexStats;
use crate::root::Root;

/// What one [`Freshener::freshen`] call did. `Ran` carries the pass statistics unchanged, so a
/// caller that has gauges can fill them and a caller that has none can ignore them.
///
/// Note what `Ran` does NOT tell you: all-zero statistics mean both "the directory signature
/// matched, nothing to do" and "it walked and found nothing". Those two are interchangeable for
/// every caller — neither owes any follow-up — so they stay folded together, and
/// [`Outcome::corpus_changed`] answers the only question a caller must act on. What is NOT folded
/// in is `Contended`: there the pass did nothing at all and the index may still be behind.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The min-rescan window had not elapsed. Nothing was walked, nothing was stat'd, no gauge
    /// should move: a skipped call must not mask the mid-copy and empty-mount holds that live
    /// inside the walk it skipped.
    Skipped,
    /// The pass ran to a conclusion.
    Ran(IndexStats),
    /// Another process held `index.lock` for the whole lock timeout. **Nothing was walked and the
    /// index may still be behind** — unlike `Ran` with all-zero statistics, which means no work was
    /// owed. A caller that must converge calls again; a caller that only serves can ignore it, the
    /// peer is doing the work.
    Contended,
    /// The pass failed. Freshness is best-effort everywhere it is used, so the caller decides
    /// whether that is fatal; it never is for serving.
    Failed(String),
    /// The pass unwound because its caller asked it to stop, having written NOTHING.
    ///
    /// Distinct from [`Outcome::Failed`] on purpose, and the distinction is user-visible: a failure
    /// is a diagnosis an operator acts on and a state that does not clear itself, so reporting a
    /// clean shutdown as one would arm the wrong alarm and leave it armed. Costs the work done so
    /// far and nothing else.
    Cancelled,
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

/// A served [`DocIndex`](crate::index::store::DocIndex) with no graph beside it — the holder for a
/// host at `Tier::Reader`.
///
/// [`GraphHandle`](crate::graph::handle::GraphHandle) already is this, plus a graph; a host that
/// never opens the graph should not have to carry one to get a swappable reader, and until now it
/// had to write the seam itself. Which is worse than it sounds: the obvious seam —
/// `index.reload()` on the handle you already hold — does not work, because a commit made through
/// freshen's own `Index` reaches an open reader only through tantivy's filesystem watcher, and that
/// watcher is dead on the network folders this engine targets. The index has to be REOPENED. Both
/// handles do exactly that and nothing else.
///
/// Cheap to read and safe to share: serving takes an `Arc` snapshot, a swap never blocks a reader.
pub struct IndexHandle {
    idx: arc_swap::ArcSwap<crate::index::store::DocIndex>,
}

impl IndexHandle {
    /// Open the index under `state_base` across `roots` and hold it.
    pub fn open_at(roots: &[Root], state_base: &Path) -> anyhow::Result<Self> {
        Ok(Self::from_index(
            crate::index::store::DocIndex::open_or_create_at(roots, state_base)?,
        ))
    }

    /// Hold an index the caller already opened — the embedder's entry point, since that is the
    /// thing it has.
    pub fn from_index(idx: crate::index::store::DocIndex) -> Self {
        Self {
            idx: arc_swap::ArcSwap::from_pointee(idx),
        }
    }

    /// The index to serve this request from. Take it per request, not once at startup: that is the
    /// whole point of the swap.
    pub fn index(&self) -> std::sync::Arc<crate::index::store::DocIndex> {
        self.idx.load_full()
    }
}

impl ReaderSwap for IndexHandle {
    fn refresh_reader(&self) -> anyhow::Result<()> {
        let cur = self.idx.load();
        let fresh = crate::index::store::DocIndex::open_or_create_at(&cur.roots, &cur.state_base)?;
        self.idx.store(std::sync::Arc::new(fresh));
        Ok(())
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
    /// Asked between directory keys, per document, and per directory entry of the map walk — the
    /// three points a pass can unwind having written nothing. `None` means a pass that cannot be
    /// stopped, which is right for every face where nobody is waiting to shut down.
    cancel: Option<Arc<AtomicBool>>,
    last_ms: AtomicU64,
}

impl Freshener {
    pub fn new(roots: Vec<Root>, state_base: &Path) -> Self {
        Self {
            roots,
            state_base: state_base.to_path_buf(),
            lock_timeout: Duration::from_secs(3),
            discovery_budget: None,
            cancel: None,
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

    /// Give the pass a stop signal, checked at the three points it can unwind having written
    /// nothing. Without one, a pass runs to completion and a shutdown waits it out.
    pub fn with_cancel(mut self, flag: Arc<AtomicBool>) -> Self {
        self.cancel = Some(flag);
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

        // The closure form is what makes each check point reachable from a test (one that trips on
        // the Nth call); production hands it an atomic.
        let flag = self.cancel.clone();
        let check = flag.map(|f| move || f.load(Ordering::Relaxed));
        let outcome = match crate::index::store::freshen_blocking_reporting_at(
            &self.roots,
            &self.state_base,
            self.lock_timeout,
            self.discovery_budget,
            check.as_ref().map(|c| c as &(dyn Fn() -> bool + Sync)),
        ) {
            Ok(crate::index::store::PassOutcome::Ran(stats)) => Outcome::Ran(stats),
            // `Fresh` carries no statistics of its own and owes the caller nothing, so it reads as
            // a pass that ran and moved nothing — the shape every current caller already handles.
            Ok(crate::index::store::PassOutcome::Fresh) => Outcome::Ran(IndexStats::default()),
            Ok(crate::index::store::PassOutcome::Contended) => Outcome::Contended,
            Err(e) if crate::index::store::is_cancelled(&e) => Outcome::Cancelled,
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

    /// Restores `GLOSSA_MIN_RESCAN_MS` on drop, so a panicking test cannot leak its window into
    /// whatever runs next in the same binary.
    struct RescanWindow(Option<String>);
    impl Drop for RescanWindow {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("GLOSSA_MIN_RESCAN_MS", v),
                None => std::env::remove_var("GLOSSA_MIN_RESCAN_MS"),
            }
        }
    }
    fn pin_rescan_window(ms: &str) -> RescanWindow {
        let prev = std::env::var("GLOSSA_MIN_RESCAN_MS").ok();
        std::env::set_var("GLOSSA_MIN_RESCAN_MS", ms);
        RescanWindow(prev)
    }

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

    /// A peer that holds `index.lock` for the whole timeout is NOT "nothing was owed".
    ///
    /// The pass did nothing and the index may still be behind, so a caller that must converge has
    /// to call again — and `Ran(zeros)` cannot say that, because it means the same thing as a
    /// signature that already matched. The embedded host built a whole generation ledger outside
    /// the library to recover this one fact, and it twice produced an endless indexing loop.
    #[test]
    fn a_peer_holding_the_lock_is_reported_as_contention_not_as_a_quiet_pass() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("note.md"), "# Note\n\nбарбарис\n").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().to_path_buf(),
        }];

        // Hold the lock the pass needs, for longer than it is willing to wait for it.
        let held = crate::index::lock::try_index_lock(state.path()).expect("the lock starts free");

        let f = Freshener::new(roots, state.path()).with_lock_timeout(Duration::from_millis(50));
        let out = f.freshen(None);
        drop(held);

        assert_eq!(
            out,
            Outcome::Contended,
            "a pass that never owned the lock must say so, not report a quiet success"
        );
        assert!(
            !out.corpus_changed(),
            "and it must not claim the corpus moved"
        );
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
        // The window is wall-clock, and the pass it must outlast is a COLD first index. On a
        // loaded Windows CI runner in the release profile that pass exceeded the 2000 ms default,
        // so the "immediate" second call was already due and the assertion below flipped — twice,
        // on this very branch. Pin a window no pass can outrun; the test is about the gate, not
        // about how fast indexing happens to be.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _window = pin_rescan_window("600000");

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
        // The window is wall-clock, and the pass it must outlast is a COLD first index. On a
        // loaded Windows CI runner in the release profile that pass exceeded the 2000 ms default,
        // so the "immediate" second call was already due and the assertion below flipped — twice,
        // on this very branch. Pin a window no pass can outrun; the test is about the gate, not
        // about how fast indexing happens to be.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _window = pin_rescan_window("600000");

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
