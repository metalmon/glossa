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
    /// How long to wait for a PEER's index lock before giving up — not a budget for the walk, which
    /// `freshen_blocking_at` takes from `GLOSSA_FRESHEN_DEADLINE_MS` itself.
    lock_timeout: Duration,
    last_ms: AtomicU64,
}

impl Freshener {
    pub fn new(roots: Vec<Root>, state_base: &Path) -> Self {
        Self {
            roots,
            state_base: state_base.to_path_buf(),
            lock_timeout: Duration::from_secs(3),
            last_ms: AtomicU64::new(0),
        }
    }

    /// Override the peer-lock wait. The default matches what the MCP server has always passed.
    pub fn with_lock_timeout(mut self, t: Duration) -> Self {
        self.lock_timeout = t;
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
    /// a pass is to hand over the reader that must follow it. `None` is for a caller that has not
    /// opened one yet (the server builds its handle lazily).
    pub fn freshen(&self, reader: Option<&crate::graph::handle::GraphHandle>) -> Outcome {
        if !self.due_now() {
            return Outcome::Skipped;
        }
        self.last_ms
            .store(crate::trace::now_ms(), Ordering::Relaxed);

        let outcome = match crate::index::store::freshen_blocking_at(
            &self.roots,
            &self.state_base,
            self.lock_timeout,
        ) {
            Ok(stats) => Outcome::Ran(stats),
            Err(e) => Outcome::Failed(format!("{e:#}")),
        };

        if outcome.corpus_changed() {
            if let Some(h) = reader {
                if let Err(e) = h.refresh_idx() {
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
