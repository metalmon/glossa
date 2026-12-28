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
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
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

/// How long a call that must have the FRESH text — `read`, `get_source_file`, the `index` tool —
/// waits for its own refresh.
///
/// Much larger than [`search_refresh_budget`] because the two bound different things. A search
/// drops a stale hit and still answers from the others, so three seconds is a sensible ceiling on
/// how long one hit may hold up a result set. A read returns exactly the chunk it was asked for and
/// has nothing else to hand back, so the same three seconds bought a caveat instead of an answer
/// the moment a commit ran slow — which is what it did on a loaded CI runner.
///
/// It is still a bound, and deliberately: each waiter holds a blocking thread, so an unbounded wait
/// behind a long `Job::Rebuild` (which has no cancellation checkpoint) would let waiters accumulate
/// for as long as the rebuild runs. A minute is an order of magnitude above a one-document extract
/// and commit, so the normal case never reaches it; past it, the stale-with-a-caveat answer is the
/// honest one, and the job still finishes in the background for the next call.
pub fn read_refresh_budget() -> Duration {
    Duration::from_millis(
        std::env::var("GLOSSA_READ_REFRESH_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60_000),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Somebody is waiting on this answer: spin for the lock to the caller's deadline.
    Urgent,
    /// Maintenance: if the lock is held, report `Contended` and let the next tick retry.
    Scheduled,
}

#[derive(Debug, Clone)]
pub enum Job {
    /// Reindex these corpus documents as ONE unit.
    Documents(Vec<String>),
    /// Reindex these notebook notes and record their manifest signatures.
    Notes(Vec<String>),
    /// A freshness pass over the corpus, with the discovery budget its submitter asked for.
    ///
    /// The budget travels ON THE JOB because the job is what crosses the queue. It used to be
    /// hard-coded in `run_pass`, so `Freshener::until_converged()` was honoured on the no-worker
    /// branch and silently discarded on the worker one — and the server builds exactly
    /// `until_converged().with_worker(..)`, which made the only production caller of `Unbounded`
    /// the one caller that never got it.
    Pass {
        budget: crate::index::store::DiscoveryBudget,
    },
    /// A full rebuild.
    Rebuild { force: bool },
    /// Hold the worker until released, so an ordering assertion is deterministic.
    #[cfg(test)]
    Block(Arc<Gate>),
    /// Panic, to prove the thread survives one.
    #[cfg(test)]
    Panic,
    /// A pass that blocks at a known point and unwinds on the cancel flag, exactly as the real
    /// pass unwinds at its three `cancelled(cancel)` checkpoints. Lets the cancel path be asserted
    /// without racing a real pass's duration.
    #[cfg(test)]
    PassThatBlocks(Arc<Gate>),
}

impl Job {
    /// Stable label for the completion-order and pending-queue test accessors, and for a log line.
    fn label(&self) -> String {
        match self {
            Job::Documents(r) => format!("Documents[{}]", r.join(",")),
            Job::Notes(r) => format!("Notes[{}]", r.join(",")),
            Job::Pass { .. } => "Pass".into(),
            Job::Rebuild { force } => format!("Rebuild[force={force}]"),
            #[cfg(test)]
            Job::Block(_) => "Block".into(),
            #[cfg(test)]
            Job::Panic => "Panic".into(),
            #[cfg(test)]
            Job::PassThatBlocks(_) => "Pass".into(),
        }
    }

    /// Can a new submission of `other` be folded into this pending job?
    ///
    /// At most one `Pass` and one `Rebuild` may be pending; a pending `Documents`/`Notes` set is
    /// EXTENDED rather than queued twice. Without this a search under load queues one job per hit
    /// and the worker spends its life re-opening writers for sets it already holds.
    fn absorb(&mut self, other: &Job) -> bool {
        match (self, other) {
            (Job::Documents(a), Job::Documents(b)) | (Job::Notes(a), Job::Notes(b)) => {
                for r in b {
                    if !a.contains(r) {
                        a.push(r.clone());
                    }
                }
                a.sort();
                true
            }
            (Job::Pass { budget: a }, Job::Pass { budget: b }) => {
                // Widen, never narrow — the same rule as `Rebuild`'s `force` below.
                *a = a.widen(*b);
                true
            }
            (Job::Rebuild { force: a }, Job::Rebuild { force: b }) => {
                // A forced rebuild subsumes an unforced one; never the other way round.
                *a = *a || *b;
                true
            }
            _ => false,
        }
    }
}

/// A test-only hold point: the worker enters it, announces that it is in, and waits for release.
///
/// ONE mutex for both flags, with one condvar. Rust requires every thread waiting on a `Condvar` to
/// use the same mutex; a first version had `entered` and `released` behind separate mutexes sharing
/// a condvar, and the worker never woke from the release — the queue-coalescing test hung for the
/// full ten minutes instead of failing.
#[cfg(test)]
#[derive(Default, Debug)]
pub struct Gate {
    state: Mutex<GateState>,
    cv: Condvar,
}

#[cfg(test)]
#[derive(Default, Debug)]
struct GateState {
    entered: bool,
    released: bool,
}

#[cfg(test)]
impl Gate {
    fn enter_and_wait(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entered = true;
        self.cv.notify_all();
        // Bounded, and that bound is load-bearing: a test that fails an assertion BEFORE calling
        // `release` drops the Worker while unwinding, and `Drop` joins this thread. An unbounded
        // wait here turns such a failure into a hang, and a hung test reports nothing.
        let end = std::time::Instant::now() + Duration::from_secs(20);
        while !st.released {
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return;
            }
            st = self
                .cv
                .wait_timeout(st, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn wait_until_entered(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.entered {
            st = self
                .cv
                .wait_timeout(st, Duration::from_secs(20))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Wait for a release, giving way the moment `cancel` is raised. Returns whether it was
    /// released (true) rather than cancelled (false).
    fn wait_until_released_or_cancelled(&self, cancel: &std::sync::atomic::AtomicBool) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entered = true;
        self.cv.notify_all();
        let end = std::time::Instant::now() + Duration::from_secs(20);
        while !st.released {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return false;
            }
            if std::time::Instant::now() >= end {
                return true;
            }
            st = self
                .cv
                .wait_timeout(st, Duration::from_millis(20))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    pub fn release(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .released = true;
        self.cv.notify_all();
    }
}

/// What happened to a submitted job.
#[derive(Debug, Clone, PartialEq)]
pub enum Done {
    /// A `Documents` or `Notes` batch ran.
    Ran(BatchOutcome),
    /// A `Pass` or `Rebuild` ran, with what it moved. The statistics travel because `freshen_now`
    /// reports transient failures, permanent skips and empty-mount holds from them as metrics.
    Passed(crate::index::store::IndexStats),
    /// The lock was held by another process and this job's priority does not wait for it.
    Contended,
    /// The caller stopped waiting. The job stays queued or running — a timeout ends the WAIT, not
    /// the WORK, so the next search sees the document fresh even though this one did not.
    TimedOut,
    /// The worker is stopping.
    Cancelled,
    Failed(String),
}

/// Where a waiter reads its job's result. Shared by every caller whose submission was folded into
/// the same pending job.
#[derive(Default)]
struct Slot {
    done: Mutex<Option<Done>>,
    cv: Condvar,
}

impl Slot {
    fn fill(&self, d: Done) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = Some(d);
        self.cv.notify_all();
    }
}

/// A handle on submitted work.
pub struct Ticket {
    slot: Arc<Slot>,
}

impl Ticket {
    /// Wait up to `within` for the job to finish.
    ///
    /// `TimedOut` means the CALLER stopped waiting; the job stays queued or running, so the next
    /// search sees the document fresh even though this one did not. Cancelling it on timeout would
    /// be the worst of both — the caller waited and nothing came of it.
    pub fn wait(self, within: Duration) -> Done {
        let deadline = std::time::Instant::now() + within;
        let mut d = self.slot.done.lock().unwrap_or_else(|e| e.into_inner());
        while d.is_none() {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Done::TimedOut;
            }
            d = self
                .slot
                .cv
                .wait_timeout(d, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        d.clone().unwrap_or(Done::Cancelled)
    }

    /// Wait until the job finishes, however long it takes.
    ///
    /// For a caller that must have the RESULT — the freshness pass reports its statistics, warms
    /// `index_warm` and clears `last_pass_failure` from it — and whose own deadline bounds only how
    /// long to wait for a PEER's lock, not how long the work may take. `stop()` fills every pending
    /// slot with `Cancelled`, so a shutdown resolves this rather than hanging on it.
    pub fn wait_for_completion(self) -> Done {
        let mut d = self.slot.done.lock().unwrap_or_else(|e| e.into_inner());
        while d.is_none() {
            d = self
                .slot
                .cv
                .wait_timeout(d, Duration::from_millis(250))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        d.clone().unwrap_or(Done::Cancelled)
    }

    pub fn done(&self) -> bool {
        self.slot
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

struct Pending {
    job: Job,
    /// The priority it was QUEUED with. Carried because the thread decides how long to wait for a
    /// peer's lock from it: `Urgent` spins to the budget, `Scheduled` reports `Contended` at once
    /// and lets the next tick retry.
    priority: Priority,
    slot: Arc<Slot>,
}

#[derive(Default)]
struct Queue {
    urgent: VecDeque<Pending>,
    scheduled: VecDeque<Pending>,
    stopping: bool,
}

struct Shared {
    q: Mutex<Queue>,
    cv: Condvar,
    /// Raised to make a running pass unwind at its next checkpoint. The pass takes it as its
    /// `CancelCheck`, which is how `reindex_dirs_at_locked` already expects to be stopped.
    cancel: std::sync::atomic::AtomicBool,
    /// True while a `Pass` or `Rebuild` is running, so a submission knows whether there is anything
    /// to cancel. A `Documents` batch is never cancelled: it is short, and it is what an urgent
    /// caller is waiting for.
    pass_running: std::sync::atomic::AtomicBool,
    /// Jobs this worker finished, in order. Per-worker rather than process-global: tests run in
    /// parallel, and a shared log would mix another test's jobs into an ordering assertion.
    #[cfg(test)]
    completed: Mutex<Vec<String>>,
    /// How many times a cancelled pass has been re-queued. A counter, not a queue snapshot: the
    /// worker drains the re-queued pass immediately when nothing else is pending, so looking for it
    /// in the queue is a race.
    #[cfg(test)]
    requeues: std::sync::atomic::AtomicUsize,
}

/// The manifest, reloaded only when `manifest.json` advances.
///
/// `Manifest::load` is a full parse of every indexed file and a search now reads the manifest on
/// every query, so the gate is one `stat`. Lives on the worker handle rather than on the server so
/// one cache serves every caller — it was `GlossaServer::with_manifest` before, reachable only from
/// there.
#[derive(Default)]
struct ManifestCache {
    manifest: crate::index::manifest::Manifest,
    mtime_nanos: Option<u64>,
    /// How many times the manifest was actually PARSED, and how many stats `stale_among` made.
    /// Per-worker, because tests run in parallel and a process-global counter would mix them.
    #[cfg(test)]
    parses: usize,
    #[cfg(test)]
    stats: usize,
    /// Report every known document as stale, to exercise the retrieval loop under a corpus that is
    /// being written continuously — the case the three-round cap exists for.
    #[cfg(test)]
    always_stale: bool,
}

type CommitHook = Arc<dyn Fn() + Send + Sync>;

/// One indexing worker.
pub struct Worker {
    /// The corpus roots, replaceable while the worker runs.
    ///
    /// Behind an `ArcSwap` and shared with the thread's own handle, for the same two reasons as
    /// `on_commit` below: the spawned thread holds a `Worker` of its own, so a setter on the outer
    /// handle would otherwise never reach the half that does the work; and a pass must read a
    /// SNAPSHOT — one that changes under a running pass would walk one set and settle the dirsig of
    /// another.
    ///
    /// **Removing a root removes its documents — on the NEXT PASS, not on the call.** That pass
    /// detects a departed label as an unresolvable `removed` dir key and falls back to a full walk,
    /// which is the only path that reconciles it (`scan_scoped_delta_at` explains why the scoped
    /// one cannot). Correct for a folder a person took out of the settings; NOT what the
    /// empty-mount guard protects against, which is a root still in the set but listing nothing.
    /// A caller who means "stop watching but keep the documents" wants something this does not
    /// offer.
    ///
    /// Until that pass runs, a served reader answers from the set it was opened with — the reader
    /// swaps when a pass moves documents, and this pass does move them, so the swap follows it.
    /// There is no way to make the removal instant short of serving from a reader that is rebuilt
    /// on the call, which no face does.
    roots: Arc<arc_swap::ArcSwap<Vec<Root>>>,
    state_base: PathBuf,
    /// `None` for [`Worker::inline`], which has no thread and no queue.
    shared: Option<Arc<Shared>>,
    thread: Option<std::thread::JoinHandle<()>>,
    cache: Arc<Mutex<ManifestCache>>,
    /// Run after every job that committed. Carries `mark_dirty`'s WHOLE contract — reader refresh,
    /// `last_change`, and `dirty` — because only `dirty` gates the graph generalize pass. A hook
    /// wired to a reader swap alone would stop generalize forever, with no symptom at the seam.
    on_commit: Arc<Mutex<Option<CommitHook>>>,
    /// Where a pass reports `(done, total, phase)`, when a host asked for it.
    ///
    /// It lives HERE, next to `on_commit` and shared with the thread's own handle, because with a
    /// worker attached a pass runs on the worker — so a sink given only to the `Freshener` would
    /// report on the path a server does not take. Same shape as `on_commit` for the same reason:
    /// set after construction, read by whichever side runs the job.
    progress: Arc<Mutex<Option<crate::index::progress::Sink>>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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
        let roots = Arc::new(arc_swap::ArcSwap::from_pointee(roots));
        Worker {
            roots,
            state_base,
            shared: None,
            thread: None,
            cache: Arc::new(Mutex::new(ManifestCache::default())),
            on_commit: Arc::new(Mutex::new(None)),
            progress: Arc::new(Mutex::new(None)),
        }
    }

    /// A real worker thread, for a host that outlives one command.
    pub fn spawn(roots: Vec<Root>, state_base: PathBuf) -> Worker {
        // Construction cannot refuse and must not "recover": dropping the bad root would leave an
        // EMPTY set when it is the only one, and a pass over an empty set reads every document as a
        // departed label and deletes it. So this is loud and nothing else — the host has
        // `glossa::root::unusable_labels` to refuse its own input with its own error, which is the
        // only place a real refusal can live.
        for (label, why) in crate::root::unusable_labels(&roots) {
            tracing::error!(label = %label, reason = %why, "corpus root label {why}: its documents will be keyed under a label nothing can resolve. Check with `glossa::root::unusable_labels` before constructing");
        }
        let roots = Arc::new(arc_swap::ArcSwap::from_pointee(roots));
        let shared = Arc::new(Shared {
            q: Mutex::new(Queue::default()),
            cv: Condvar::new(),
            cancel: std::sync::atomic::AtomicBool::new(false),
            pass_running: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            completed: Mutex::new(Vec::new()),
            #[cfg(test)]
            requeues: std::sync::atomic::AtomicUsize::new(0),
        });
        let cache = Arc::new(Mutex::new(ManifestCache::default()));
        let on_commit: Arc<Mutex<Option<CommitHook>>> = Arc::new(Mutex::new(None));
        let progress: Arc<Mutex<Option<crate::index::progress::Sink>>> = Arc::new(Mutex::new(None));
        let runner = Worker {
            roots: roots.clone(),
            state_base: state_base.clone(),
            shared: Some(shared.clone()),
            thread: None,
            cache: cache.clone(),
            on_commit: on_commit.clone(),
            progress: progress.clone(),
        };
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("glossa-index-worker".into())
            .spawn(move || runner.drain(&s));
        match thread {
            Ok(t) => Worker {
                roots: roots.clone(),
                state_base,
                shared: Some(shared),
                thread: Some(t),
                cache,
                on_commit,
                progress,
            },
            // The thread could not start. Keeping `shared` would leave a worker that ACCEPTS work
            // and never drains it, so every indexing call becomes a silent timeout; degrade to the
            // inline form instead, which runs each job on its caller's thread.
            Err(e) => {
                tracing::warn!(
                    "indexing worker thread could not start ({e}); running jobs inline instead"
                );
                Worker {
                    roots: roots.clone(),
                    state_base,
                    shared: None,
                    thread: None,
                    cache,
                    on_commit,
                    progress,
                }
            }
        }
    }

    /// Queue `job` and return a handle on it. Coalesces into a pending job where it can.
    pub fn submit(&self, job: Job, priority: Priority) -> Ticket {
        let Some(shared) = self.shared.as_ref() else {
            // An inline worker has no queue: run it now and hand back a filled slot.
            let slot = Arc::new(Slot::default());
            slot.fill(self.run_job_guarded(
                job,
                priority,
                std::time::Instant::now() + search_refresh_budget(),
            ));
            return Ticket { slot };
        };
        let mut q = shared.q.lock().unwrap_or_else(|e| e.into_inner());
        if q.stopping {
            let slot = Arc::new(Slot::default());
            slot.fill(Done::Cancelled);
            return Ticket { slot };
        }
        if priority == Priority::Urgent
            && shared
                .pass_running
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            // A pass holds its writer to a single commit, so absorbing this document would make it
            // visible only when the whole pass commits. Cancel the pass instead; `drain` re-queues
            // it. After the pass's commit there is nothing left to cancel — every
            // `cancelled(cancel)` checkpoint precedes it — so a flag raised then is simply ignored
            // and the write sequence finishes, which is the "point of no return" rule.
            shared
                .cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let lane = match priority {
            Priority::Urgent => &mut q.urgent,
            Priority::Scheduled => &mut q.scheduled,
        };
        for p in lane.iter_mut() {
            if p.job.absorb(&job) {
                let slot = p.slot.clone();
                drop(q);
                shared.cv.notify_all();
                return Ticket { slot };
            }
        }
        let slot = Arc::new(Slot::default());
        lane.push_back(Pending {
            job,
            priority,
            slot: slot.clone(),
        });
        drop(q);
        shared.cv.notify_all();
        Ticket { slot }
    }

    /// Stop the worker: pending waiters are failed with `Cancelled` rather than hung.
    ///
    /// A running PASS is cancelled; a running BATCH is left to finish. The difference is the one
    /// this comment used to give as the reason for cancelling nothing: aborting a batch mid-way
    /// would need a cancel checkpoint the batch primitives do not have, and abandoning one between
    /// its commit and its manifest save would record documents as indexed that are not. A pass has
    /// those checkpoints — `cancelled(cancel)` in the map walk, the scoped scan and the indexing
    /// loop — and unwinds having written nothing, which is why urgent preemption already cancels it.
    ///
    /// So the flag is simply raised here, and the split falls out of who reads it: the pass's
    /// checkpoints do, and `Rebuild`/`Documents`/`Notes` do not (`index_dir_at_locked` takes no
    /// cancel at all). Nothing needed to distinguish them by label. Raising it after a pass has
    /// committed is harmless by the same "point of no return" rule preemption relies on — every
    /// checkpoint precedes the commit, so a late flag is ignored and the write sequence finishes.
    ///
    /// Asked for by a host that rebuilds the service when its set of folders changes: that means
    /// stop-and-join, and waiting out a pass it is about to discard anyway froze the settings it
    /// was in the middle of applying.
    pub fn stop(&self) {
        let Some(shared) = self.shared.as_ref() else {
            return;
        };
        let mut q = shared.q.lock().unwrap_or_else(|e| e.into_inner());
        q.stopping = true;
        // Before the queue is drained and before `notify_all`: a pass checking its next checkpoint
        // must see this, and nothing here can make it miss the flag once it is set.
        shared
            .cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let pending: Vec<Pending> = q.urgent.drain(..).collect();
        let pending: Vec<Pending> = pending.into_iter().chain(q.scheduled.drain(..)).collect();
        for p in pending {
            p.slot.fill(Done::Cancelled);
        }
        drop(q);
        shared.cv.notify_all();
    }

    /// Which of `docs` are stale — their manifest signature no longer matches what is on disk.
    ///
    /// A document is stale ONLY if `manifest.files` holds a signature for it. A pool path absent
    /// from it is not stale: it is a notebook note (notes share this index and its `path` field) or
    /// a document a peer is indexing right now. Answering otherwise hands every note to a
    /// `Documents` job, where absent-is-a-DELETE removes it from the index — so the safe direction
    /// costs one unrefreshed hit and the unsafe one costs the user their notes.
    ///
    /// A peer commit cannot be seen here at all: it leaves the manifest MATCHING the files. That
    /// signal is the manifest mtime, which `Freshener::freshen_reporting_refresh` already reports a
    /// refresh on, and which also gates this cache.
    pub fn stale_among(&self, docs: &[String]) -> Vec<String> {
        // Copy the signatures out and RELEASE the mutex before touching the filesystem. On the
        // measured share a stat is 52 ms, so holding the cache across a whole pool would block
        // every other caller of it for seconds — and the server's baseline lookups share this cache.
        let (recorded, forced) = {
            let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            self.reload_cache_if_advanced(&mut c);
            #[cfg(test)]
            {
                c.stats += docs
                    .iter()
                    .filter(|d| c.manifest.files.contains_key(*d))
                    .count();
            }
            let pairs: Vec<(String, crate::index::manifest::FileSig)> = docs
                .iter()
                .filter_map(|d| c.manifest.files.get(d).map(|s| (d.clone(), *s)))
                .collect();
            #[cfg(test)]
            let forced = c.always_stale;
            #[cfg(not(test))]
            let forced = false;
            (pairs, forced)
        };
        if forced {
            return recorded.into_iter().map(|(d, _)| d).collect();
        }
        let mut out = Vec::new();
        for (d, sig) in recorded {
            let abs = crate::index::store::doc_file_in(&self.roots.load(), &d);
            match crate::index::store::file_sig(&abs) {
                Ok(cur) if cur == sig => {}
                // A stat failure is a rename or a delete — the commonest stale hit of all. It may
                // also be a transient blip; the BATCH classifies that and holds rather than
                // deleting, which is where that decision belongs.
                _ => out.push(d),
            }
        }
        out
    }

    /// Read the manifest through the worker's cache — one `stat`, a parse only when something
    /// reindexed.
    ///
    /// The server's baseline lookups come through here rather than keeping a second cache of their
    /// own: two caches over one file, each gated on the same mtime, parse the same manifest twice
    /// for every change, and the spec asked for the cache to live on the worker handle "so every
    /// caller shares it".
    pub fn with_manifest<T>(&self, f: impl FnOnce(&crate::index::manifest::Manifest) -> T) -> T {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_cache_if_advanced(&mut c);
        f(&c.manifest)
    }

    fn reload_cache_if_advanced(&self, c: &mut ManifestCache) {
        let cur = crate::index::manifest::manifest_mtime_nanos(&self.state_base);
        if Some(cur) != c.mtime_nanos {
            c.manifest = crate::index::manifest::Manifest::load(&self.state_base);
            c.mtime_nanos = Some(cur);
            #[cfg(test)]
            {
                c.parses += 1;
            }
        }
    }

    /// Run `hook` after every job that committed.
    /// Report every pass this worker runs to `sink`.
    ///
    /// Mirrors [`on_committed`](Self::on_committed): set it once, before the work starts. The sink
    /// is called on the worker's own thread with `index.lock` held, so it must not block — see
    /// [`crate::index::progress`].
    pub fn with_progress(&self, sink: crate::index::progress::Sink) {
        *self.progress.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink);
    }

    /// Replace the corpus roots while the worker runs.
    ///
    /// A pass already in flight keeps the set it started with — it loaded a snapshot — and the next
    /// one uses the new set. See the field's documentation for what removing a root means: its
    /// documents leave the index on the next pass.
    pub fn set_roots(&self, roots: Vec<Root>) -> anyhow::Result<()> {
        // A label no part of this crate can read back would index documents under keys that resolve
        // to no root, so the swap is refused and the PREVIOUS set keeps being served. Dropping just
        // the bad root was the alternative and is worse: the next pass would read its documents as a
        // departed label and delete them, so a typo would cost a folder.
        //
        // The refusal is returned rather than only logged, and that is not decoration. A host that
        // calls this to REVOKE a root — access withdrawn, a share unshared — would otherwise be told
        // nothing and would believe the removal took effect while the old set kept answering
        // queries. Fail-open on a revocation is the one outcome this must not have.
        let unusable = crate::root::unusable_labels(&roots);
        if !unusable.is_empty() {
            let named: Vec<String> = unusable
                .iter()
                .map(|(label, why)| format!("'{label}' {why}"))
                .collect();
            anyhow::bail!(
                "refusing the root set and still serving the previous one: {}. Check a set with \
                 `glossa::root::unusable_labels` before handing it over",
                named.join("; ")
            );
        }
        self.roots.store(Arc::new(roots));
        Ok(())
    }

    pub fn on_committed(&self, hook: CommitHook) {
        *self.on_commit.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    }

    /// Did this outcome write anything? An empty batch opened no writer and saved no manifest, so
    /// there is nothing for a reader to refresh to.
    fn committed(d: &Done) -> bool {
        match d {
            Done::Ran(o) => !o.indexed.is_empty() || !o.removed.is_empty(),
            Done::Passed(_) => true,
            _ => false,
        }
    }

    /// Make `stale_among` report every known document as stale.
    #[cfg(test)]
    pub fn force_stale_for_test(&self) {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .always_stale = true;
    }

    #[cfg(test)]
    pub fn manifest_parses_for_test(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).parses
    }

    #[cfg(test)]
    pub fn stats_for_test(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).stats
    }

    /// Raise the cancel flag directly, to assert what a cancelled pass leaves behind without
    /// racing an urgent submission against the pass's first checkpoint.
    #[cfg(test)]
    pub fn cancel_for_test(&self) {
        if let Some(s) = self.shared.as_ref() {
            s.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            s.pass_running
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Jobs this worker finished, in order.
    #[cfg(test)]
    pub fn completed_for_test(&self) -> Vec<String> {
        self.shared
            .as_ref()
            .expect("spawned worker")
            .completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// How many times a cancelled pass has been re-queued.
    #[cfg(test)]
    pub fn requeues_for_test(&self) -> usize {
        self.shared
            .as_ref()
            .expect("spawned worker")
            .requeues
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The pending queue as labels, urgent lane first.
    #[cfg(test)]
    pub fn pending_for_test(&self) -> Vec<String> {
        let shared = self.shared.as_ref().expect("spawned worker");
        let q = shared.q.lock().unwrap_or_else(|e| e.into_inner());
        q.urgent
            .iter()
            .chain(q.scheduled.iter())
            .map(|p| p.job.label())
            .collect()
    }

    /// The worker thread: urgent lane first, then scheduled, blocking on the condvar when empty.
    fn drain(&self, shared: &Arc<Shared>) {
        loop {
            let next = {
                let mut q = shared.q.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(p) = q.urgent.pop_front().or_else(|| q.scheduled.pop_front()) {
                        break Some(p);
                    }
                    if q.stopping {
                        break None;
                    }
                    q = shared
                        .cv
                        .wait_timeout(q, Duration::from_millis(250))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            };
            // The queue lock is RELEASED here, before the job runs. Holding it across the job would
            // block every submission for the job's whole duration, and a panicking job would poison
            // it — wedging exactly what the panic handling below exists to prevent.
            let Some(p) = next else { return };
            let label = p.job.label();
            let is_pass = label == "Pass" || label.starts_with("Rebuild");
            // Captured before `p.job` moves: a cancelled pass is re-queued below and must keep the
            // budget it was asked for, or an unbounded first collection comes back as a 3 s one.
            let pass_budget = match &p.job {
                Job::Pass { budget } => Some(*budget),
                _ => None,
            };
            if is_pass {
                shared
                    .pass_running
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            // Waits for a PEER process as the job's own priority says: `Urgent` spins to the
            // budget, `Scheduled` reports `Contended` and leaves the retry to the next tick.
            let d = self.run_job_guarded(
                p.job,
                p.priority,
                std::time::Instant::now() + search_refresh_budget(),
            );
            if is_pass {
                shared
                    .pass_running
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                // Cleared on the way OUT, not the way in: the flag is only ever raised while a pass
                // is running, so this is where its life ends.
                shared
                    .cancel
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(test)]
            shared
                .completed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(label.clone());
            // A cancelled pass discarded its discovery and advanced no dirsig, so the work is owed
            // again. Re-queue it as Scheduled — the urgent batch that displaced it goes first.
            if d == Done::Cancelled && is_pass {
                let mut q = shared.q.lock().unwrap_or_else(|e| e.into_inner());
                if !q.stopping && !q.scheduled.iter().any(|p| p.job.label() == "Pass") {
                    q.scheduled.push_back(Pending {
                        job: Job::Pass {
                            budget: pass_budget
                                .unwrap_or(crate::index::store::DiscoveryBudget::EnvDefault),
                        },
                        priority: Priority::Scheduled,
                        slot: Arc::new(Slot::default()),
                    });
                    #[cfg(test)]
                    shared
                        .requeues
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            p.slot.fill(d);
        }
    }

    /// Take the lock, run the job, and contain a panic so the thread survives it.
    fn run_job_guarded(&self, job: Job, priority: Priority, deadline: std::time::Instant) -> Done {
        match self.lock_for(priority, deadline) {
            Some(_guard) => {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_job(job))) {
                    Ok(d) => d,
                    Err(e) => {
                        let what = e
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| e.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown".into());
                        Done::Failed(format!("the job panicked: {what}"))
                    }
                }
            }
            None => Done::Contended,
        }
    }

    /// Submit `job` and wait up to `within` for it.
    ///
    /// An inline worker IGNORES `within` and runs the job to completion: it has no queue, so there
    /// is nowhere to leave the work, and abandoning it would mean a CLI search silently answering
    /// from stale text. The deadline exists to protect a SERVER from a wedged worker.
    pub fn submit_and_wait(&self, job: Job, priority: Priority, within: Duration) -> Done {
        if self.shared.is_none() {
            // Inline: run it here. `within` still bounds how long we spin for a PEER's lock — what
            // it does NOT do is abandon the work once we hold it (see the doc comment).
            return self.run_job_guarded(job, priority, std::time::Instant::now() + within);
        }
        self.submit(job, priority).wait(within)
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
            Job::Documents(rels) => crate::index::store::index_documents_locked_at(
                &self.roots.load(),
                &self.state_base,
                &rels,
            )
            .map(Done::Ran),
            Job::Notes(rels) => {
                crate::index::store::reindex_notes_locked_at(&self.state_base, &rels).map(Done::Ran)
            }
            Job::Pass { budget } => {
                let flag = self.shared.as_ref().map(|s| &s.cancel);
                let f = move || flag.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
                self.run_pass(budget, Some(&f))
            }
            // The sink reaches this job too, and it is the one that needs it most: a rebuild is the
            // longest work the queue carries, so a host that lit its progress bar on the queue
            // watched it go dark for exactly the pass where somebody is waiting. Reported by an
            // embedded host that had wired the bar to `index_dir_at_locked_with_progress` and then
            // found one job of three ignoring it.
            Job::Rebuild { force } => crate::index::store::index_dir_at_locked_with_progress(
                &self.roots.load(),
                &self.state_base,
                force,
                self.progress
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref(),
            )
            .map(Done::Passed),
            #[cfg(test)]
            Job::Block(g) => {
                g.enter_and_wait();
                Ok(Done::Passed(crate::index::store::IndexStats::default()))
            }
            #[cfg(test)]
            Job::Panic => panic!("deliberate test panic"),
            #[cfg(test)]
            Job::PassThatBlocks(g) => {
                let flag = self.shared.as_ref().expect("a spawned worker");
                if g.wait_until_released_or_cancelled(&flag.cancel) {
                    Ok(Done::Passed(crate::index::store::IndexStats::default()))
                } else {
                    Err(crate::index::store::Cancelled.into())
                }
            }
        };
        let d = match r {
            Ok(d) => d,
            Err(e) if crate::index::store::is_cancelled(&e) => Done::Cancelled,
            Err(e) => Done::Failed(format!("{e:#}")),
        };
        if Self::committed(&d) {
            let hook = self
                .on_commit
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(h) = hook {
                h();
            }
        }
        d
    }

    /// A freshness pass under the lock this worker already holds.
    ///
    /// The directory walk runs BEFORE the lock in `freshen_blocking_reporting_at` so a cancellation
    /// there costs only the walk; here the lock is already held for the whole job, so the walk runs
    /// inside it. The early return on an unchanged map is kept — it is what makes a pass over a
    /// fresh corpus cost one walk instead of a diff.
    fn run_pass(
        &self,
        budget: crate::index::store::DiscoveryBudget,
        cancel: crate::index::store::CancelCheck<'_>,
    ) -> anyhow::Result<Done> {
        // ONE snapshot for the whole pass. Loading twice would let a `set_roots` between the map
        // walk and the reindex settle a dirsig computed over one set against documents walked from
        // another — the dirsig would then claim directories nobody looked at were current.
        let roots = self.roots.load_full();
        let cur =
            crate::index::store::dir_mtime_map_at_cancellable(&roots, &self.state_base, cancel)?;
        // `read_dirsig_announcing`, not `read_dirsig`: this gate bypasses
        // `freshen_blocking_reporting_at` entirely, so an upgrade met by a server with a worker
        // would otherwise be announced nowhere at all.
        if crate::index::store::read_dirsig_announcing(&self.state_base).as_ref() == Some(&cur) {
            // Already at the state we observed: nothing moved, and that is a pass that ran.
            return Ok(Done::Passed(crate::index::store::IndexStats::default()));
        }
        // The SUBMITTER's budget, resolved here against the clock. `None` is an unbounded walk and
        // is now reachable through the worker — it is what `Freshener::until_converged()` asks for,
        // and hard-coding `Some(..)` here is what threw that answer away.
        let deadline = budget.deadline_from(std::time::Instant::now());
        crate::index::store::freshen_pass_locked_at(
            &roots,
            &self.state_base,
            &cur,
            deadline,
            cancel,
            self.progress
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref(),
        )
        .map(Done::Passed)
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
        let done = w.submit_and_wait(
            Job::Pass {
                budget: crate::index::store::DiscoveryBudget::EnvDefault,
            },
            Priority::Urgent,
            Duration::from_secs(10),
        );

        assert!(
            matches!(done, Done::Passed(_)),
            "the pass ran under our own lock: {done:?}"
        );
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
        let done = w.submit_and_wait(
            Job::Pass {
                budget: crate::index::store::DiscoveryBudget::EnvDefault,
            },
            Priority::Scheduled,
            Duration::from_secs(5),
        );
        assert_eq!(done, Done::Contended);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "Scheduled reports contention at once and leaves the retry to the next tick"
        );
    }

    /// Hold the worker at a known point so an ordering assertion is not a race. Every concurrency
    /// test below drives this instead of corpus size or a sleep: on a tempdir every job finishes in
    /// microseconds, so "the urgent one finished first" against real work asserts scheduling luck.
    /// This project has already paid for that — a CI failure in both directions inside three
    /// minutes, where the local green run had passed on luck.
    fn gate() -> Arc<Gate> {
        Arc::new(Gate::default())
    }

    #[test]
    fn urgent_work_is_drained_before_scheduled_work() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("b.md"), "# B\n\nzeta\n").unwrap();
        fs::write(dir.path().join("c.md"), "# C\n\neta\n").unwrap();
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        let g = gate();
        let held = w.submit(Job::Block(g.clone()), Priority::Scheduled);
        g.wait_until_entered();
        let sched = w.submit(Job::Documents(vec!["b.md".into()]), Priority::Scheduled);
        let urgent = w.submit(Job::Documents(vec!["c.md".into()]), Priority::Urgent);
        g.release();

        assert!(matches!(
            held.wait(Duration::from_secs(10)),
            Done::Passed(_)
        ));
        assert!(matches!(urgent.wait(Duration::from_secs(10)), Done::Ran(_)));
        assert!(matches!(sched.wait(Duration::from_secs(10)), Done::Ran(_)));
        let order = w.completed_for_test();
        let (u, s) = (
            order.iter().position(|j| j == "Documents[c.md]"),
            order.iter().position(|j| j == "Documents[b.md]"),
        );
        assert!(
            u < s,
            "urgent drains first, whatever the push order: {order:?}"
        );
    }

    #[test]
    fn the_queue_keeps_one_pass_and_merges_pending_document_sets() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        let g = gate();
        let held = w.submit(Job::Block(g.clone()), Priority::Urgent);
        g.wait_until_entered();
        w.submit(
            Job::Pass {
                budget: crate::index::store::DiscoveryBudget::EnvDefault,
            },
            Priority::Scheduled,
        );
        w.submit(
            Job::Pass {
                budget: crate::index::store::DiscoveryBudget::EnvDefault,
            },
            Priority::Scheduled,
        );
        w.submit(Job::Documents(vec!["a.md".into()]), Priority::Scheduled);
        w.submit(Job::Documents(vec!["b.md".into()]), Priority::Scheduled);

        let pending = w.pending_for_test();
        assert_eq!(
            pending,
            vec!["Pass".to_string(), "Documents[a.md,b.md]".to_string()],
            "one Pass, and the two document sets merged into one job: {pending:?}"
        );
        g.release();
        held.wait(Duration::from_secs(10));
    }

    /// A panicking job must not wedge every later waiter. The part that is easy to get wrong is the
    /// queue mutex: a panic while it is held poisons it, and `.lock().unwrap()` afterwards wedges
    /// exactly what this test claims to prevent.
    #[test]
    fn a_panicking_job_fails_its_waiter_and_leaves_the_thread_able_to_run_the_next_job() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("a.md"), "# A\n\ndelta\n").unwrap();
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        let boom = w.submit(Job::Panic, Priority::Urgent);
        match boom.wait(Duration::from_secs(10)) {
            Done::Failed(m) => assert!(m.contains("panic"), "the waiter learns why: {m}"),
            other => panic!("expected Failed, got {other:?}"),
        }

        let after = w.submit(Job::Documents(vec!["a.md".into()]), Priority::Urgent);
        assert!(
            matches!(after.wait(Duration::from_secs(10)), Done::Ran(_)),
            "the thread survived and ran the next job"
        );
        assert!(searchable(dir.path(), "delta", "a.md"));
    }

    /// `stop` raises the cancel flag, which is what makes a RUNNING pass unwind instead of being
    /// waited out. A host rebuilds the service when its folder set changes, so stop-and-join sat
    /// through a pass it was about to discard.
    ///
    /// What is pinned is the flag, not a timing: the split between "pass cancels" and "batch
    /// finishes" falls out of who READS it — the pass's checkpoints do, and `index_dir_at_locked`
    /// takes no cancel at all — so a test that asserted the flag's effect on a batch would be
    /// asserting the absence of a parameter.
    /// The set is replaceable while the worker runs, and the setter must reach the THREAD's own
    /// handle — the half that does the work — not only the one the caller holds. They share one
    /// `ArcSwap`; a plain field would have left the thread on the old set with nothing to show for
    /// it, which is the shape of defect this is here to prevent.
    #[test]
    fn set_roots_is_seen_through_the_handle_the_thread_holds() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let other = tempfile::tempdir().unwrap();
        corpus(other.path());

        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());
        assert_eq!(w.roots.load().len(), 1, "built with one root");

        // Two roots need two LABELS: `single_root` makes an unlabeled one, and two unlabeled roots
        // write the same bare keys, so whichever walked last wins. `unusable_labels` refuses that
        // set now, and refusing it is the point — this test only ever needed the swap to be visible.
        let both = vec![
            Root {
                label: "first".into(),
                path: dir.path().to_path_buf(),
            },
            Root {
                label: "second".into(),
                path: other.path().to_path_buf(),
            },
        ];
        w.set_roots(both).unwrap();

        let seen = w.roots.load();
        assert_eq!(
            seen.len(),
            2,
            "the swap a pass loads must carry the new set; the thread reads this same `ArcSwap`"
        );
    }

    #[test]
    fn stop_raises_the_cancel_flag_a_running_pass_reads() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());
        let shared = w.shared.as_ref().expect("spawned worker").clone();

        assert!(
            !shared.cancel.load(std::sync::atomic::Ordering::Relaxed),
            "a fresh worker is not cancelling"
        );

        w.stop();

        assert!(
            shared.cancel.load(std::sync::atomic::Ordering::Relaxed),
            "stop must raise the flag the pass's `cancelled(cancel)` checkpoints read, or a              shutdown waits out a pass whose work is about to be thrown away"
        );
    }

    #[test]
    fn stopping_the_worker_fails_pending_waiters_with_cancelled_instead_of_hanging_them() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        let g = gate();
        let held = w.submit(Job::Block(g.clone()), Priority::Urgent);
        g.wait_until_entered();
        let queued = w.submit(Job::Documents(vec!["a.md".into()]), Priority::Scheduled);
        w.stop();
        g.release();

        assert_eq!(
            queued.wait(Duration::from_secs(10)),
            Done::Cancelled,
            "a pending waiter is failed, not hung"
        );
        held.wait(Duration::from_secs(10));
    }

    #[test]
    fn a_ticket_whose_worker_was_dropped_resolves_instead_of_blocking_forever() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());
        let g = gate();
        let held = w.submit(Job::Block(g.clone()), Priority::Urgent);
        g.wait_until_entered();
        let queued = w.submit(Job::Documents(vec!["a.md".into()]), Priority::Scheduled);

        g.release();
        drop(w);

        let t0 = std::time::Instant::now();
        let d = queued.wait(Duration::from_secs(10));
        assert!(
            matches!(d, Done::Cancelled | Done::Ran(_)),
            "a dropped worker resolves its tickets: {d:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(9),
            "and does not sit out the timeout"
        );
        held.wait(Duration::from_secs(1));
    }

    /// A pass holds its `IndexWriter` from the start to a single commit, so an urgent document
    /// absorbed into it would become visible only when the whole pass commits — exactly the wait the
    /// urgent caller cannot afford. There is no "wait for the current document" option either:
    /// finishing a document releases neither the lock nor the writer. So the pass is CANCELLED, the
    /// urgent batch runs with its own writer, and the pass is re-queued.
    #[test]
    fn an_urgent_document_cancels_a_running_pass_and_the_pass_is_re_queued() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("a.md"), "# A\n\ndelta\n").unwrap();
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        let g = gate();
        let pass = w.submit(Job::PassThatBlocks(g.clone()), Priority::Scheduled);
        g.wait_until_entered();

        // No release: the ONLY thing that can free this pass is the cancel flag.
        let urgent = w.submit(Job::Documents(vec!["a.md".into()]), Priority::Urgent);
        assert!(
            matches!(urgent.wait(Duration::from_secs(10)), Done::Ran(_)),
            "the urgent batch ran, so the pass gave way"
        );
        assert_eq!(
            pass.wait(Duration::from_secs(10)),
            Done::Cancelled,
            "and the pass reports that it was cancelled"
        );
        assert_eq!(
            w.requeues_for_test(),
            1,
            "the cancelled pass was queued again — counted, because the worker drains it at once              when nothing else is pending, so looking for it in the queue is a race"
        );
        assert!(searchable(dir.path(), "delta", "a.md"));
    }

    /// The price of answering a waiting search in one document's time instead of one pass's: a
    /// cancelled pass discards its discovery and advances no dirsig, so that work is paid again.
    /// Pinned so a later change cannot quietly start advancing it — which would make the next pass
    /// skip the directories this one never finished.
    /// Acceptance 1, end to end, and the test whose absence let the branch ship a worker that
    /// nothing submitted a pass to: a pass is RUNNING and holding `index.lock`, and a search's
    /// urgent document refresh must still get through. Before the freshen path was routed through
    /// the worker, the pass held the lock as a separate taker and this returned `Contended`.
    #[test]
    fn an_urgent_refresh_gets_through_while_a_pass_holds_the_lock() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(
            dir.path().join("a.md"),
            "# A

delta
",
        )
        .unwrap();
        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());

        // A pass that is inside the worker, holding the lock, and will only give way on cancel.
        let g = gate();
        let pass = w.submit(Job::PassThatBlocks(g.clone()), Priority::Scheduled);
        g.wait_until_entered();

        let done = w.submit_and_wait(
            Job::Documents(vec!["a.md".into()]),
            Priority::Urgent,
            Duration::from_secs(10),
        );
        assert!(
            matches!(done, Done::Ran(_)),
            "the refresh ran rather than losing the lock to the pass: {done:?}"
        );
        assert!(searchable(dir.path(), "delta", "a.md"));
        pass.wait(Duration::from_secs(10));
    }

    #[test]
    fn a_cancelled_pass_advances_no_dirsig_so_its_work_is_paid_again() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        let before = crate::index::store::read_dirsig(dir.path());
        fs::write(dir.path().join("b.md"), "# B\n\nzeta\n").unwrap();

        let w = Worker::spawn(single_root(dir.path()), dir.path().to_path_buf());
        w.cancel_for_test();
        let done = w
            .submit(
                Job::Pass {
                    budget: crate::index::store::DiscoveryBudget::EnvDefault,
                },
                Priority::Scheduled,
            )
            .wait(Duration::from_secs(10));

        assert_eq!(
            done,
            Done::Cancelled,
            "the pass unwound at its first checkpoint"
        );
        assert_eq!(
            crate::index::store::read_dirsig(dir.path()),
            before,
            "the dirsig did not advance, so the next pass re-diffs these directories"
        );
    }

    #[test]
    fn stale_among_names_only_the_documents_whose_signature_moved() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A\n\nalpha\n").unwrap();
        fs::write(dir.path().join("b.md"), "# B\n\nbeta\n").unwrap();
        crate::index::store::index_dir(dir.path(), true).unwrap();
        fs::write(dir.path().join("a.md"), "# A\n\nalpha and more\n").unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        assert_eq!(
            w.stale_among(&["a.md".to_string(), "b.md".to_string()]),
            vec!["a.md".to_string()]
        );
    }

    /// THE data-loss guard. A search pool contains NOTES as well as corpus documents — both live in
    /// the same index under the same `path` field — so a `stale_among` that answered "absent from
    /// the corpus root, therefore stale" would hand every note to a `Documents` job, where
    /// absent-is-a-DELETE removes it. A path not in `manifest.files` is never stale.
    #[test]
    fn stale_among_never_names_a_note_or_an_unknown_path() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A\n\nalpha\n").unwrap();
        crate::index::store::index_dir(dir.path(), true).unwrap();
        fs::create_dir_all(dir.path().join(".glossa").join("notes")).unwrap();
        fs::write(
            dir.path().join(".glossa").join("notes").join("n1.md"),
            "a note\n",
        )
        .unwrap();
        crate::index::store::reindex_note_locked(dir.path(), "n1.md").unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        let pool = [
            "n1.md".to_string(),
            "never-indexed.md".to_string(),
            "a.md".to_string(),
        ];
        assert!(
            w.stale_among(&pool).is_empty(),
            "a note and an unknown path are not stale, and a.md has not moved: {:?}",
            w.stale_among(&pool)
        );
    }

    /// `Manifest::load` is a full parse of every indexed file, and a search now reads the manifest
    /// on every query. The cache is gated on `manifest.json`'s mtime — one `stat` per call, a parse
    /// only when something reindexed.
    #[test]
    fn stale_among_parses_the_manifest_once_until_its_mtime_advances() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A\n\nalpha\n").unwrap();
        crate::index::store::index_dir(dir.path(), true).unwrap();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        w.stale_among(&["a.md".to_string()]);
        w.stale_among(&["a.md".to_string()]);
        assert_eq!(w.manifest_parses_for_test(), 1, "one parse for two calls");

        std::thread::sleep(Duration::from_millis(20));
        fs::write(dir.path().join("b.md"), "# B\n\nbeta\n").unwrap();
        crate::index::store::index_dir(dir.path(), true).unwrap();
        w.stale_among(&["a.md".to_string()]);
        assert_eq!(
            w.manifest_parses_for_test(),
            2,
            "and a reparse once the manifest advanced"
        );
    }

    /// One `stat` per document per call, and the loop above it runs at most three times. On the
    /// measured share that is 52 ms per small file, so a 200-document pool is already 10 s of stat —
    /// which is why the search budget bounds the LOOP and not just each submission.
    #[test]
    fn stale_among_over_a_large_pool_stats_each_document_once_per_call() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..40 {
            fs::write(dir.path().join(format!("d{i:02}.md")), "# D\n\nalpha\n").unwrap();
        }
        crate::index::store::index_dir(dir.path(), true).unwrap();
        let pool: Vec<String> = (0..40).map(|i| format!("d{i:02}.md")).collect();

        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        w.stale_among(&pool);
        assert_eq!(
            w.stats_for_test(),
            40,
            "one stat per document, not one per manifest lookup"
        );
    }

    #[test]
    fn the_commit_hook_fires_once_per_job_and_not_at_all_for_an_empty_one() {
        let dir = tempfile::tempdir().unwrap();
        corpus(dir.path());
        fs::write(dir.path().join("a.md"), "# A\n\ndelta\n").unwrap();

        let fired = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let f = fired.clone();
        let w = Worker::inline(single_root(dir.path()), dir.path().to_path_buf());
        w.on_committed(Arc::new(move || {
            f.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));

        w.submit_and_wait(
            Job::Documents(vec!["a.md".into()]),
            Priority::Urgent,
            Duration::from_secs(3),
        );
        assert_eq!(
            fired.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "a batch that wrote fires the hook once"
        );

        w.submit_and_wait(
            Job::Documents(vec![]),
            Priority::Urgent,
            Duration::from_secs(3),
        );
        assert_eq!(
            fired.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "an empty batch committed nothing, so it fires nothing"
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
