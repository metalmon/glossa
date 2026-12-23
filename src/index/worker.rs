//! One indexing worker per process.
//!
//! `index.lock` is a cross-process advisory lock guarding index rebuilds, and before this module
//! eight production sites each decided for themselves what to do when it was held — six different
//! answers to one question, tuned separately, hours apart. Every freshness defect fixed on
//! 2026-12-21 was one of those branches answering wrongly.
//!
//! The worker gives the lock exactly two answers instead: `Urgent` spins to the caller's deadline,
//! `Scheduled` returns `Contended` and the maintenance clock retries on its next tick. Callers
//! submit WORK and learn what happened to it; nobody invents a contention policy.
//!
//! Design: `docs/superpowers/specs/2026-12-22-indexing-worker-design.md`.

use crate::index::store::BatchOutcome;
use crate::root::Root;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long a search may wait for a stale hit to be refreshed.
///
/// 3 s, and deliberately not a new number: it is the wait at every other place where a caller is
/// blocked while somebody waits for an answer — the `index` tool's wait for a peer's lock,
/// `Freshener`'s default `lock_timeout`, `freshen_blocking_at`, and `GLOSSA_FRESHEN_DEADLINE_MS`,
/// whose own doc says it is "right for freshness before serving — somebody is waiting on that
/// answer". Picking a fifth number here would repeat the defect this module exists to remove.
///
/// On the measured share (SMB 3.1.1, 100 Mbps, 2026-12-22) ten ordinary documents take ~1.0 s and
/// twenty ~1.9 s, so 3 s covers a twenty-document batch with headroom.
pub fn search_refresh_budget() -> Duration {
    Duration::from_millis(
        std::env::var("GLOSSA_SEARCH_REFRESH_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3000),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Somebody is waiting on this answer: spin for the lock to the caller's deadline.
    Urgent,
    /// Maintenance: if the lock is held, report `Contended` and let the next tick retry.
    Scheduled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Job {
    /// Reindex these corpus documents as ONE unit.
    Documents(Vec<String>),
    /// Reindex these notebook notes and record their manifest signatures.
    Notes(Vec<String>),
    /// A freshness pass over the corpus.
    Pass,
    /// A full rebuild.
    Rebuild { force: bool },
}

/// What happened to a submitted job.
#[derive(Debug, Clone, PartialEq)]
pub enum Done {
    /// A `Documents` or `Notes` batch ran.
    Ran(BatchOutcome),
    /// A `Pass` or `Rebuild` ran.
    Passed,
    /// The lock was held by another process and this job's priority does not wait for it.
    Contended,
    /// The caller stopped waiting. The job stays queued or running — a timeout ends the WAIT, not
    /// the WORK, so the next search sees the document fresh even though this one did not.
    TimedOut,
    /// The worker is stopping.
    Cancelled,
    Failed(String),
}

/// One indexing worker.
pub struct Worker {
    roots: Vec<Root>,
    state_base: PathBuf,
}

impl Worker {
    /// A worker with NO thread: `submit_and_wait` runs the job on the calling thread.
    ///
    /// For `kb search`, `kb index` and the eval harness — hosts that do not outlive one command.
    /// Its existence is what lets the refresher parameter be non-optional: without it those callers
    /// would pass `None` for the worker and silently lose stale-hit protection, and
    /// `eval/src/fcr.rs` states its own contract as measuring "the same path `tools::search` and
    /// `kb search` take".
    pub fn inline(roots: Vec<Root>, state_base: PathBuf) -> Worker {
        Worker { roots, state_base }
    }

    /// Submit `job` and wait up to `within` for it.
    ///
    /// An inline worker IGNORES `within` and runs the job to completion: it has no queue, so there
    /// is nowhere to leave the work, and abandoning it would mean a CLI search silently answering
    /// from stale text. The deadline exists to protect a SERVER from a wedged worker.
    pub fn submit_and_wait(&self, job: Job, priority: Priority, within: Duration) -> Done {
        let deadline = std::time::Instant::now() + within;
        match self.lock_for(priority, deadline) {
            Some(_guard) => self.run_job(job),
            None => Done::Contended,
        }
    }

    /// Take `index.lock`, waiting only as the priority allows.
    ///
    /// `Urgent` spins at the same 20 ms poll `freshen_blocking_reporting_at` uses; `Scheduled` takes
    /// one attempt. Both answer `None` rather than blocking indefinitely, which is the whole point:
    /// a peer that never releases costs one budget, not a hang.
    fn lock_for(
        &self,
        priority: Priority,
        deadline: std::time::Instant,
    ) -> Option<crate::index::lock::IndexLockGuard> {
        loop {
            if let Some(g) = crate::index::lock::try_index_lock(&self.state_base) {
                return Some(g);
            }
            if priority == Priority::Scheduled || std::time::Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Run one job with the lock already held. Shared by the inline form and the worker thread.
    fn run_job(&self, job: Job) -> Done {
        let r = match job {
            Job::Documents(rels) => {
                crate::index::store::index_documents_locked_at(&self.roots, &self.state_base, &rels)
                    .map(Done::Ran)
            }
            Job::Notes(rels) => {
                crate::index::store::reindex_notes_locked_at(&self.state_base, &rels).map(Done::Ran)
            }
            Job::Pass => self.run_pass(None),
            Job::Rebuild { force } => {
                crate::index::store::index_dir_at_locked(&self.roots, &self.state_base, force)
                    .map(|_| Done::Passed)
            }
        };
        match r {
            Ok(d) => d,
            Err(e) => Done::Failed(format!("{e:#}")),
        }
    }

    /// A freshness pass under the lock this worker already holds.
    ///
    /// The directory walk runs BEFORE the lock in `freshen_blocking_reporting_at` so a cancellation
    /// there costs only the walk; here the lock is already held for the whole job, so the walk runs
    /// inside it. The early return on an unchanged map is kept — it is what makes a pass over a
    /// fresh corpus cost one walk instead of a diff.
    fn run_pass(&self, cancel: crate::index::store::CancelCheck<'_>) -> anyhow::Result<Done> {
        let cur = crate::index::store::dir_mtime_map_at_cancellable(
            &self.roots,
            &self.state_base,
            cancel,
        )?;
        if crate::index::store::read_dirsig(&self.state_base).as_ref() == Some(&cur) {
            return Ok(Done::Passed);
        }
        let deadline = std::time::Instant::now()
            + Duration::from_millis(crate::index::store::freshen_deadline_ms());
        crate::index::store::freshen_pass_locked_at(
            &self.roots,
            &self.state_base,
            &cur,
            deadline,
            cancel,
        )
        .map(|_| Done::Passed)
    }
}

/// One root over `dir`, for a host that has only one.
pub fn single_root(dir: &Path) -> Vec<Root> {
    vec![Root {
        label: String::new(),
        path: dir.to_path_buf(),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn corpus(dir: &Path) {
        fs::write(dir.join("a.md"), "# A\n\nalpha beta gamma\n").unwrap();
        crate::index::store::index_dir(dir, true).unwrap();
    }

    fn searchable(dir: &Path, needle: &str, rel: &str) -> bool {
        crate::index::store::DocIndex::open_or_create(dir)
            .unwrap()
            .search(needle, 50)
            .unwrap()
            .iter()
            .any(|h| h.path == rel)
    }

    #[test]
    fn an_inline_worker_indexes_a_document_batch_on_the_calling_thread() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("a.md"), "# A\n\ndelta epsilon\n").unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        let done = w.submit_and_wait(
            Job::Documents(vec!["a.md".to_string()]),
            Priority::Urgent,
            Duration::from_secs(3),
        );

        match done {
            Done::Ran(o) => assert_eq!(o.indexed, vec!["a.md"], "the batch ran: {o:?}"),
            other => panic!("expected Ran, got {other:?}"),
        }
        assert!(
            searchable(dir.path(), "delta", "a.md"),
            "and the new text is searchable"
        );
    }

    /// An inline worker has no queue, so "a timeout ends the WAIT, not the WORK" has nowhere to
    /// leave the work. Abandoning it would mean a CLI search silently answering from stale text.
    #[test]
    fn an_inline_worker_runs_the_job_even_with_an_elapsed_deadline() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("a.md"), "# A\n\ndelta epsilon\n").unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        let done = w.submit_and_wait(
            Job::Documents(vec!["a.md".to_string()]),
            Priority::Urgent,
            Duration::ZERO,
        );

        assert!(
            matches!(done, Done::Ran(_)),
            "an elapsed deadline does not abandon the work: {done:?}"
        );
        assert!(searchable(dir.path(), "delta", "a.md"));
    }

    /// The worker holds `index.lock` for the whole job, and `fs4` advisory locks conflict WITHIN one
    /// process — so a pass that called the lock-taking `freshen_blocking_reporting_at` would ask for
    /// a lock this process already owns and get `Contended` back from itself.
    #[test]
    fn a_pass_runs_under_the_workers_own_lock_instead_of_reporting_contention_to_itself() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("b.md"), "# B\n\nzeta eta\n").unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        let done = w.submit_and_wait(Job::Pass, Priority::Urgent, Duration::from_secs(10));

        assert_eq!(done, Done::Passed, "the pass ran under our own lock");
        assert!(
            searchable(dir.path(), "zeta", "b.md"),
            "and picked up the new document"
        );
    }

    /// A peer that never lets go must cost one budget per call, not the 3 s default and not a hang.
    #[test]
    fn a_peer_holding_the_lock_bounds_urgent_by_the_callers_budget_not_by_the_default() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let _peer = crate::index::lock::try_index_lock(dir.path())
            .expect("the test holds the lock, standing in for a peer process");

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let done = w.submit_and_wait(
                Job::Documents(vec!["a.md".to_string()]),
                Priority::Urgent,
                Duration::from_millis(200),
            );
            let waited = t0.elapsed();
            assert_eq!(done, Done::Contended, "the peer holds it");
            assert!(
                waited < Duration::from_millis(900),
                "waited {waited:?}: the caller's 200 ms budget bounds it, not the 3 s default"
            );
        }
    }

    #[test]
    fn scheduled_work_does_not_wait_for_a_peer_at_all() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let _peer = crate::index::lock::try_index_lock(dir.path()).unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        let t0 = std::time::Instant::now();
        let done = w.submit_and_wait(Job::Pass, Priority::Scheduled, Duration::from_secs(5));
        assert_eq!(done, Done::Contended);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "Scheduled reports contention at once and leaves the retry to the next tick"
        );
    }

    #[test]
    fn the_search_refresh_budget_defaults_to_three_seconds_and_reads_its_env_knob() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("GLOSSA_SEARCH_REFRESH_MS").ok();
        unsafe { std::env::remove_var("GLOSSA_SEARCH_REFRESH_MS") };
        assert_eq!(search_refresh_budget(), Duration::from_millis(3000));
        unsafe { std::env::set_var("GLOSSA_SEARCH_REFRESH_MS", "250") };
        assert_eq!(search_refresh_budget(), Duration::from_millis(250));
        match prev {
            Some(v) => unsafe { std::env::set_var("GLOSSA_SEARCH_REFRESH_MS", v) },
            None => unsafe { std::env::remove_var("GLOSSA_SEARCH_REFRESH_MS") },
        }
    }
}
