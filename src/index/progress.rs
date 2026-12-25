//! Progress reporting for an indexing pass — the one thing a host embedding glossa asked for that
//! the library did not give it.
//!
//! `kb index` has always printed its own progress to stderr: a line per file, a named line per
//! phase. None of that is reachable from a library caller, who gets one `IndexStats` after the pass
//! is over — so a host with a UI could only show a spinner and hope. This module is the seam: a pass
//! reports `(done, total, phase)` to a sink the caller supplies, and `kb`'s own progress bar becomes
//! one consumer of it rather than the only one.
//!
//! **A sink must not block.** It is called from inside the pass, on the thread doing the work and
//! while the index lock is held, so a slow sink slows the pass and holds the lock longer. Send to a
//! channel, update an atomic, redraw a bar — do not do I/O of your own and do not call back into
//! glossa.

use std::sync::Arc;

/// What a pass is doing when it reports. Ordered as the pass runs them.
///
/// Not every phase occurs in every pass: a pass that finds nothing changed does [`Phase::Scanning`]
/// and stops, and [`Phase::Notes`] exists only in a build with the `notebook` feature. Treat the
/// sequence as "these in this order, some possibly absent", never as a fixed five steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Walking the roots to find what changed. `total` is unknown here — the walk is what discovers
    /// how many files there are, so there is nothing to divide by until it ends.
    Scanning,
    /// Extracting and indexing the changed files. This is the phase that takes the time, and the
    /// only one with a meaningful denominator from its first tick.
    Indexing,
    /// Resolving cross-document references. Counted in links, not files.
    Links,
    /// Indexing changed notebook notes (`notebook` feature only).
    Notes,
    /// Committing the tantivy writer. One step with no denominator, reported so a UI can say what
    /// the pause at the end is.
    Committing,
}

impl Phase {
    /// A short lowercase label, stable across releases — safe to put in a UI or a log line.
    pub fn label(self) -> &'static str {
        match self {
            Phase::Scanning => "scanning",
            Phase::Indexing => "indexing",
            Phase::Links => "resolving references",
            Phase::Notes => "notes",
            Phase::Committing => "committing",
        }
    }
}

/// One progress report.
///
/// `total` is an `Option` on purpose rather than a `0`-means-unknown sentinel: during
/// [`Phase::Scanning`] the denominator genuinely is not known yet, and [`Phase::Committing`] has
/// none at all. A caller that renders `done/total` should fall back to a spinner when it is `None`,
/// which is exactly what `kb`'s own bar does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub phase: Phase,
    /// Units finished in THIS phase — it restarts at 0 when the phase changes.
    pub done: u64,
    /// Units this phase will do in total, where that is knowable.
    pub total: Option<u64>,
}

impl Progress {
    /// A phase's first report: nothing done yet, so a UI can name the phase before any work lands.
    pub fn starting(phase: Phase, total: Option<u64>) -> Self {
        Self {
            phase,
            done: 0,
            total,
        }
    }
}

/// Where a pass reports to. An `Arc` rather than a borrowed `&dyn Fn` because the background
/// freshness service holds one across threads for its whole life; a one-shot caller clones it once
/// and pays nothing more.
pub type Sink = Arc<dyn Fn(Progress) + Send + Sync>;

/// Report to `sink` if there is one. Keeps the call sites inside the pass down to one line each and,
/// more to the point, keeps the `None` case free of a branch at every use.
#[inline]
pub(crate) fn report(sink: Option<&Sink>, p: Progress) {
    if let Some(s) = sink {
        s(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The sink contract, which the pass depends on and a host implements: every phase reports a
    /// `starting` tick before any work, `done` restarts per phase, and `None` means "no
    /// denominator" rather than "zero of them".
    #[test]
    fn a_sink_sees_each_phase_start_at_zero_and_an_unknown_total_as_none() {
        let seen: Arc<Mutex<Vec<Progress>>> = Arc::new(Mutex::new(Vec::new()));
        let got = seen.clone();
        let sink: Sink = Arc::new(move |p| got.lock().unwrap().push(p));

        report(Some(&sink), Progress::starting(Phase::Scanning, None));
        report(Some(&sink), Progress::starting(Phase::Indexing, Some(3)));
        report(
            Some(&sink),
            Progress {
                phase: Phase::Indexing,
                done: 1,
                total: Some(3),
            },
        );
        // No sink at all must be a no-op, not a panic: that is the path every existing caller takes.
        report(None, Progress::starting(Phase::Committing, None));

        let v = seen.lock().unwrap();
        assert_eq!(v.len(), 3, "the `None` sink reported nothing");
        assert_eq!(v[0].phase, Phase::Scanning);
        assert_eq!(v[0].total, None, "the walk has no denominator to give");
        assert_eq!(v[1].done, 0, "a phase starts at zero");
        assert_eq!(v[1].total, Some(3));
        assert_eq!(v[2].done, 1);
    }

    #[test]
    fn phase_labels_are_short_and_lowercase() {
        for p in [
            Phase::Scanning,
            Phase::Indexing,
            Phase::Links,
            Phase::Notes,
            Phase::Committing,
        ] {
            let l = p.label();
            assert!(!l.is_empty(), "{p:?} has no label");
            assert_eq!(l, l.to_lowercase(), "{p:?}'s label is not lowercase");
        }
    }
}
