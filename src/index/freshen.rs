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
/// had to write the seam itself, and get it right: what fails on the network folders this engine
/// targets is RELYING ON THE WATCHER. Tantivy's default `ReloadPolicy::OnCommitWithDelay` picks up
/// another `Index`'s commit through a filesystem watch, and that watch does not work there, so a
/// handle that just waits never updates.
///
/// Note what is NOT true, because an earlier version of this comment said it and cost two revisions
/// of a design that believed it: **`index.reload()` on the handle you already hold DOES see the
/// commit.** It is `self.reader.reload()`
/// ([`DocIndex::reload`](crate::index::store::DocIndex::reload)), a direct re-read of the committed
/// metas — the watcher is only what would otherwise call it. These handles REOPEN instead for two
/// other reasons: the reopen goes through the transient-FS retry path, and it propagates its error
/// instead of swallowing it. Both matter on a flaky share; neither is "reload cannot see it".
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
    /// The corpus roots, replaceable while the service runs — behind an `ArcSwap` for the same
    /// reason as [`crate::index::worker::Worker`]'s: a pass must read one SNAPSHOT, and a set that
    /// changed under a running pass would walk one and settle the dirsig of another.
    roots: Arc<arc_swap::ArcSwap<Vec<Root>>>,
    state_base: PathBuf,
    /// How long to wait for a PEER's index lock before giving up — not the discovery budget below.
    lock_timeout: Duration,
    /// Budget for DISCOVERY, not for the call: how long the scan may keep taking directories
    /// before it leaves the rest to the next pass. `EnvDefault` reads
    /// `GLOSSA_FRESHEN_DEADLINE_MS` (3 s), which is right for freshness before serving — somebody
    /// is waiting on that answer. It is wrong for the first collection of a newly added folder,
    /// where nobody waits and a short budget turns a large folder into "indexing forever": each
    /// call grabs three seconds of directories and hands the rest back. One index, two jobs, and a
    /// process-wide environment variable cannot express both — hence a field.
    ///
    /// `Unbounded` is the third job, and [`Freshener::until_converged`] is how it is asked for:
    /// first collection, where leaving directories for "the next pass" means a large folder appears
    /// to index forever. Its only production caller is the background freshness service. It also
    /// takes the full `read_retries()` rather than the one-retry split — see
    /// [`crate::index::store::freshen_pass_locked_at`].
    discovery_budget: crate::index::store::DiscoveryBudget,
    /// Asked between directory keys, per document, and per directory entry of the map walk — the
    /// three points a pass can unwind having written nothing. `None` means a pass that cannot be
    /// stopped, which is right for every face where nobody is waiting to shut down.
    cancel: Option<Arc<AtomicBool>>,
    last_ms: AtomicU64,
    /// The manifest mtime this instance saw after its last pass; `0` until the first one. The
    /// served reader must follow the COMMITTED state, not merely this pass's own work, and those
    /// are different things the moment a second process indexes the same corpus.
    last_manifest_nanos: AtomicU64,
    /// Submit the pass through this worker instead of taking `index.lock` here.
    ///
    /// `Some` for the SERVER, where a search can be waiting on a document while a pass runs: the
    /// worker then holds the lock for both, and an urgent refresh cancels the pass instead of
    /// spinning against it. `None` for the CLI and the eval harness, where nothing else contends.
    worker: Option<Arc<crate::index::worker::Worker>>,
    /// Where a pass reports `(done, total, phase)`. Handed to the WORKER when there is one, since
    /// that is where the pass then runs — see [`Freshener::freshen`].
    progress: Option<crate::index::progress::Sink>,
}

impl Freshener {
    pub fn new(roots: Vec<Root>, state_base: &Path) -> Self {
        // Construction cannot refuse and must not "recover": dropping the bad root would leave an
        // EMPTY set when it is the only one, and a pass over an empty set reads every document as a
        // departed label and deletes it. So this is loud and nothing else — the host has
        // `glossa::root::unusable_labels` to refuse its own input with its own error, which is the
        // only place a real refusal can live.
        for (label, why) in crate::root::unusable_labels(&roots) {
            tracing::error!(label = %label, reason = %why, "corpus root label {why}: its documents will be keyed under a label nothing can resolve. Check with `glossa::root::unusable_labels` before constructing");
        }
        Self {
            roots: Arc::new(arc_swap::ArcSwap::from_pointee(roots)),
            state_base: state_base.to_path_buf(),
            lock_timeout: Duration::from_secs(3),
            discovery_budget: crate::index::store::DiscoveryBudget::EnvDefault,
            cancel: None,
            last_ms: AtomicU64::new(0),
            last_manifest_nanos: AtomicU64::new(0),
            worker: None,
            progress: None,
        }
    }

    /// Submit the pass through `worker` rather than taking `index.lock` here.
    ///
    /// The server sets this. Without it a background pass and a waiting search are two lock-takers
    /// in one process, and the search loses — the failure the worker exists to remove.
    pub fn with_worker(mut self, worker: Arc<crate::index::worker::Worker>) -> Self {
        self.set_worker(worker);
        self
    }

    /// Report every pass to `sink`.
    ///
    /// Order-independent with [`with_worker`](Self::with_worker): the sink is handed to the worker
    /// at submit time, not here, because WHERE the pass runs is what decides who must report it.
    pub fn with_progress(mut self, sink: crate::index::progress::Sink) -> Self {
        self.set_progress(sink);
        self
    }

    /// Replace the corpus roots while the service runs.
    ///
    /// Forwards to the worker when one is attached, because that is where the pass then runs — a
    /// set changed only here would be ignored by exactly the configuration a serving host uses.
    /// That asymmetry is the same one `with_progress` has to handle, and it is why both live on the
    /// `Freshener` rather than being set by the caller on each piece.
    ///
    /// A pass already in flight keeps the set it started with. Removing a root removes its
    /// documents on the NEXT pass, which takes a full walk to do it — see the worker's `roots`
    /// field for the mechanism and for what a served reader answers in the meantime.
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
        if let Some(w) = &self.worker {
            w.set_roots(roots.clone())?;
        }
        self.roots.store(Arc::new(roots));
        Ok(())
    }

    /// [`with_progress`](Self::with_progress) against a borrow — same reason as
    /// [`set_worker`](Self::set_worker).
    pub fn set_progress(&mut self, sink: crate::index::progress::Sink) {
        self.progress = Some(sink);
    }

    /// [`with_worker`](Self::with_worker) against a borrow instead of consuming `self`.
    ///
    /// It exists because [`crate::index::freshness::Freshness`] holds its `Freshener` behind an
    /// `Arc` and so cannot call a consuming builder on it. Without this, the one thing a host
    /// needed in order to use that service — handing it the worker, so the service's loop and a
    /// waiting read are not two contenders for one lock in one process — was unreachable, and an
    /// embedder reimplemented the service rather than accept the contention.
    pub fn set_worker(&mut self, worker: Arc<crate::index::worker::Worker>) {
        self.worker = Some(worker);
    }

    /// Did the committed state advance since this instance last looked? Records the new value
    /// either way, so the answer is "since MY last pass", not "since the file was written".
    ///
    /// The first call records a baseline and answers `false`: a freshly built `Freshener` sits
    /// beside a reader its caller has just opened, so there is nothing to catch up with — and a
    /// face that builds one PER PASS would otherwise reopen the index on every single pass, which
    /// is the cost this check exists to avoid.
    fn committed_state_advanced(&self) -> bool {
        let cur = crate::index::manifest::manifest_mtime_nanos(&self.state_base);
        let prev = self.last_manifest_nanos.swap(cur, Ordering::Relaxed);
        prev != 0 && cur > prev
    }

    /// Override the peer-lock wait. The default matches what the MCP server has always passed.
    pub fn with_lock_timeout(mut self, t: Duration) -> Self {
        self.lock_timeout = t;
        self
    }

    /// Set the DISCOVERY budget (see the field). Pass a long one — or
    /// [`Freshener::without_discovery_budget`] — for first collection; leave it alone for serving.
    pub fn with_discovery_budget(mut self, t: Duration) -> Self {
        self.discovery_budget = crate::index::store::DiscoveryBudget::Fixed(t);
        self
    }

    /// No discovery budget at all: the walk runs to completion, and the pass takes the full
    /// `read_retries()` rather than the one-retry split (see the field).
    ///
    /// For a face where leaving directories to "the next pass" leaves them to nobody — a one-shot
    /// CLI process — and for the job nobody is waiting on, first collection.
    pub fn without_discovery_budget(mut self) -> Self {
        self.discovery_budget = crate::index::store::DiscoveryBudget::Unbounded;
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
    ///
    /// The same thing as [`Freshener::without_discovery_budget`], kept as the name its three
    /// callers read well with. It used to set a sentinel of `u32::MAX` seconds, which was
    /// "unbounded" only in the sense that 136 years is a long deadline; it now says so in the type.
    pub fn until_converged(self) -> Self {
        self.without_discovery_budget()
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
        self.freshen_reporting_refresh(reader).0
    }

    /// [`Freshener::freshen`], plus whether a reader refresh is OWED — because this pass moved
    /// documents, or because the committed state advanced under it (a PEER PROCESS indexed the same
    /// corpus).
    ///
    /// For the caller that passes `reader: None` on purpose because its own swap does more
    /// ([`crate::mcp`]'s `mark_dirty`, which also stamps the generalize debounce). Such a caller
    /// must NOT gate that hook on [`Outcome::corpus_changed`] alone: that answers "did this pass do
    /// work", and a peer's commit is exactly the case where the answer is no and the reader is
    /// nonetheless behind.
    ///
    /// The answer travels with the call rather than through a field on `self`, which was the first
    /// shape tried and is wrong: two concurrent `freshen_now` calls would race to set and read it,
    /// and a pass the window skipped would leave the previous one's answer standing.
    pub fn freshen_reporting_refresh(&self, reader: Option<&dyn ReaderSwap>) -> (Outcome, bool) {
        if !self.due_now() {
            return (Outcome::Skipped, false);
        }
        self.last_ms
            .store(crate::trace::now_ms(), Ordering::Relaxed);

        let outcome = match self.worker.as_ref() {
            // THE point of the worker: a pass submitted through it holds `index.lock` as the
            // worker, so an urgent document refresh raised by a SEARCH cancels this pass and runs
            // instead of spinning out its budget against it. Taking the lock here directly — which
            // is what this did before — made the spec's first acceptance criterion unreachable: a
            // background pass and a waiting search were two processes fighting over one lock.
            //
            // `Scheduled`, because a pass is maintenance: if a PEER PROCESS holds the lock, report
            // contention and let the next tick retry rather than spinning.
            // `submit` + `wait_for_completion`, NOT `submit_and_wait(.., lock_timeout)`: this
            // face sets `lock_timeout` to ZERO (it has nothing to gain from waiting on a peer), and
            // using it as the RESULT wait returned `TimedOut` the instant the job was queued — so
            // every pass reported cancelled while running, the statistics vanished, and
            // `index_warm` never warmed. The deadline bounds the wait for a PEER's lock; it is not
            // a bound on how long the work may take.
            Some(w) => match {
                // The pass runs on the worker, so the worker is what must report it. Done here
                // rather than in a builder so the two can be set in either order; it is a mutex
                // write per pass, against a pass that walks a corpus.
                if let Some(sink) = &self.progress {
                    w.with_progress(sink.clone());
                }
                w
            }
            .submit(
                crate::index::worker::Job::Pass {
                    // THE fix: the budget this `Freshener` was built with, carried to the
                    // worker. `until_converged()` set it and the worker ignored it.
                    budget: self.discovery_budget,
                },
                crate::index::worker::Priority::Scheduled,
            )
            .wait_for_completion()
            {
                crate::index::worker::Done::Passed(stats) => Outcome::Ran(stats),
                crate::index::worker::Done::Contended => Outcome::Contended,
                crate::index::worker::Done::Cancelled => Outcome::Cancelled,
                // UNREACHABLE on this path, and kept separate rather than folded into the arm
                // above so it cannot be read as "these two mean the same thing". They do not:
                // `Cancelled` means nothing ran and nothing will; `TimedOut` means the CALLER
                // stopped waiting while the job stays queued or running and WILL land. We take
                // `wait_for_completion`, which has no deadline, so only `wait(within)` can produce
                // `TimedOut` — that is the read path, where it correctly becomes
                // `Freshness::StaleUnrefreshed` and a caveat, because the work continuing does not
                // help the answer being served right now.
                //
                // If anyone switches this call to `wait(..)`, this mapping becomes a lie before it
                // becomes reachable: it would report a stopped pass while the pass runs, which is
                // exactly the incident the comment above records — statistics vanished and
                // `index_warm` never warmed. Give it its own `Outcome` variant then, not this one.
                crate::index::worker::Done::TimedOut => Outcome::Cancelled,
                crate::index::worker::Done::Failed(e) => Outcome::Failed(e),
                crate::index::worker::Done::Ran(_) => Outcome::Ran(IndexStats::default()),
            },
            // No worker: the CLI and the eval harness, where nothing else contends for the lock.
            // The closure form is what makes each check point reachable from a test (one that trips
            // on the Nth call); production hands it an atomic.
            None => {
                let flag = self.cancel.clone();
                let check = flag.map(|f| move || f.load(Ordering::Relaxed));
                match crate::index::store::freshen_blocking_reporting_at_with_progress(
                    &self.roots.load(),
                    &self.state_base,
                    self.lock_timeout,
                    self.discovery_budget,
                    check.as_ref().map(|c| c as &(dyn Fn() -> bool + Sync)),
                    self.progress.as_ref(),
                ) {
                    Ok(crate::index::store::PassOutcome::Ran(stats)) => Outcome::Ran(stats),
                    // `Fresh` carries no statistics of its own and owes the caller nothing, so it
                    // reads as a pass that ran and moved nothing — the shape every current caller
                    // already handles.
                    Ok(crate::index::store::PassOutcome::Fresh) => {
                        Outcome::Ran(IndexStats::default())
                    }
                    Ok(crate::index::store::PassOutcome::Contended) => Outcome::Contended,
                    Err(e) if crate::index::store::is_cancelled(&e) => Outcome::Cancelled,
                    Err(e) => Outcome::Failed(format!("{e:#}")),
                }
            }
        };

        // `corpus_changed()` answers "did THIS pass move documents", and that is not the question
        // the reader cares about. When a PEER PROCESS indexed the corpus, the dirsig it wrote
        // already matches what we compute, so our pass reports `Fresh` — zero added, zero removed —
        // and the peer wrote the manifest too, so a per-document staleness check sees nothing wrong
        // either. Gating the swap on this pass's own work therefore serves an old tantivy snapshot
        // until a change WE make happens to move it, and multiple processes on one corpus is the
        // documented deployment (see `index::lock`'s header), not a corner. The manifest's mtime is
        // the cheap signal for "somebody committed" — one `stat` per pass, ~1.7 ms on a share.
        //
        // Evaluated BEFORE the `||` on purpose: the check records its baseline as a side effect, so
        // short-circuiting past it on a pass that DID move documents would leave the stored value
        // two passes stale and mis-answer the next one.
        let advanced = self.committed_state_advanced();
        let owed = outcome.corpus_changed() || advanced;
        if owed {
            if let Some(h) = reader {
                if let Err(e) = h.refresh_reader() {
                    tracing::warn!(
                        "search index refresh after freshen failed \
                         (serving may be stale until the next change): {e:#}"
                    );
                }
            }
        }
        (outcome, owed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wiring the branch shipped without, and the reason its whole cancel machinery was
    /// unreachable: a server Freshener must submit its pass TO THE WORKER, not take `index.lock`
    /// itself. With two lock-takers in one process a background pass and a waiting search fight
    /// over it and the search loses — the spec's first acceptance criterion.
    #[test]
    fn a_freshener_with_a_worker_submits_its_pass_to_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            "# A

alpha
",
        )
        .unwrap();
        crate::index::store::index_dir(dir.path(), true).unwrap();
        std::fs::write(
            dir.path().join("b.md"),
            "# B

beta
",
        )
        .unwrap();

        let worker = std::sync::Arc::new(crate::index::worker::Worker::spawn(
            crate::index::worker::single_root(dir.path()),
            dir.path().to_path_buf(),
        ));
        let f = Freshener::new(crate::index::worker::single_root(dir.path()), dir.path())
            .until_converged()
            .with_worker(worker.clone());

        let (outcome, _) = f.freshen_reporting_refresh(None);
        assert!(
            matches!(outcome, Outcome::Ran(_)),
            "the pass ran: {outcome:?}"
        );
        assert!(
            worker.completed_for_test().contains(&"Pass".to_string()),
            "and it ran THROUGH the worker: {:?}",
            worker.completed_for_test()
        );
    }

    /// A commit made by ANOTHER PROCESS must reach our served reader, and before this test nothing
    /// made it.
    ///
    /// The shape of the bug: a peer indexes the corpus, so the dirsig it writes already matches
    /// what our pass computes. Our pass therefore reports `PassOutcome::Fresh`, which flattens to
    /// `Ran(IndexStats::default())` — zero added, zero removed — so `corpus_changed()` is false and
    /// the swap below never runs. The manifest is fresh too (the peer wrote it), so a per-document
    /// staleness check sees nothing wrong either: the server keeps serving an old tantivy snapshot
    /// indefinitely, until a change WE make happens to move it. Multiple processes on one corpus is
    /// the documented deployment (`index::lock`'s own header), so this is the normal case, not a
    /// corner.
    #[test]
    fn a_peer_commit_reaches_our_reader_even_though_our_pass_finds_nothing() {
        // `GLOSSA_MIN_RESCAN_MS` is process-global and the suite runs in parallel in ONE binary, so
        // pinning it without this lock leaks the window into whatever else is mid-flight. Taken
        // BEFORE the pin, and held for the whole test: without it this test set the window to 0
        // under `a_first_pass_indexes_and_the_next_call_is_skipped_by_the_window`, which then saw
        // `Ran` where it demands `Skipped` — and that test's own window reached back and made this
        // one's second pass `Skipped`. Both failed in CI, in both directions, from one missing lock.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Every pass here must be owed, so the window cannot swallow the second one.
        let _w = pin_rescan_window("0");

        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), "# A\n\nalpha\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: corpus.path().to_path_buf(),
        }];

        // Our face indexes once and serves from a long-lived handle. The watcher is defeated so
        // this reproduces the network-share reality deterministically — with tantivy's default
        // `OnCommitWithDelay` the local watcher can fire mid-test and hide the defect.
        crate::index::store::index_dir_at(&roots, state.path(), false).unwrap();
        let mut served = crate::index::store::DocIndex::open_or_create_at(&roots, state.path())
            .expect("open the served index");
        served.defeat_watcher_for_test();
        let handle = IndexHandle::from_index(served);
        assert!(
            handle.index().search("beta", 10).unwrap().is_empty(),
            "sanity: the new document does not exist yet"
        );

        let f = Freshener::new(roots.clone(), state.path());
        // One pass with nothing to find, so the Freshener has observed the committed state once.
        // Without this the test would pass on a first-pass refresh rather than on the peer's.
        let (first, owed_first) = f.freshen_reporting_refresh(Some(&handle));
        assert!(!first.corpus_changed(), "nothing moved yet ({first:?})");
        assert!(
            !owed_first,
            "a quiet pass over an unchanged corpus owes no refresh"
        );

        // A PEER PROCESS adds a document and indexes it: index, manifest AND dirsig all advance —
        // which is exactly what leaves OUR next pass with nothing to do.
        std::fs::write(corpus.path().join("b.md"), "# B\n\nbeta\n").unwrap();
        crate::index::store::index_dir_at(&roots, state.path(), false).unwrap();

        let (out, owed) = f.freshen_reporting_refresh(Some(&handle));

        assert!(
            !out.corpus_changed(),
            "precondition: our pass found nothing to do, which is the whole problem ({out:?})"
        );
        // The contract `mcp::GlossaServer::freshen_now` depends on: it passes `reader: None` and
        // runs `mark_dirty` itself, so it is this boolean — not `corpus_changed()` — that has to be
        // true here, or the server face keeps the bug this test is about.
        assert!(
            owed,
            "a peer's commit must be REPORTED as owing a refresh ({out:?})"
        );
        assert!(
            !handle.index().search("beta", 10).unwrap().is_empty(),
            "a peer's commit must reach our reader even when our own pass moved nothing ({out:?})"
        );
    }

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

    /// A refused root set must be OBSERVABLE, not only logged. A host calls `set_roots` to revoke a
    /// root as well as to add one — access withdrawn, a share unshared — and a silent refusal would
    /// tell it nothing while the old set kept answering queries. Fail-open on a revocation is the one
    /// outcome this must not have, so the refusal is a `Result` and the previous set is still live.
    #[test]
    fn a_refused_root_set_is_returned_as_an_error_and_the_previous_set_still_serves() {
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let good = vec![Root {
            label: "docs".into(),
            path: corpus.path().to_path_buf(),
        }];
        let f = Freshener::new(good.clone(), state.path());

        let err = f
            .set_roots(vec![Root {
                label: "team/docs".into(),
                path: corpus.path().to_path_buf(),
            }])
            .expect_err("a label nothing can resolve must be refused, not accepted");
        assert!(err.to_string().contains("team/docs"), "{err}");
        assert_eq!(
            f.roots.load().as_ref(),
            &good,
            "the previous set must still be the one being served"
        );

        // And a usable set still applies, so the refusal is not a latch.
        let next = vec![Root {
            label: "guides".into(),
            path: corpus.path().to_path_buf(),
        }];
        f.set_roots(next.clone()).unwrap();
        assert_eq!(f.roots.load().as_ref(), &next);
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

    /// The builder the one-shot CLI face needs, proved through the same retry split Task 1 pinned
    /// on the free function: a bounded pass spends one retry on a transient read, an unbounded one
    /// spends the configured `read_retries()`, and two armed failures sit between the answers.
    ///
    /// `arm_read`, not `arm_stat`: the retry count wraps `index_file_into`, so it is the BODY read
    /// it governs. And the fault is armed on a NEW file, because an in-place edit does not move the
    /// directory's mtime and the dirsig fast path would answer `Fresh` with no pass at all.
    #[test]
    fn a_freshener_without_a_discovery_budget_passes_unbounded_down() {
        fn pass_with(unbounded: bool) -> crate::index::store::IndexStats {
            let a = tempfile::tempdir().unwrap();
            std::fs::write(a.path().join("doc.md"), "# D\nfirst body\n").unwrap();
            let state = tempfile::tempdir().unwrap();
            let roots = vec![Root {
                label: String::new(),
                path: a.path().into(),
            }];
            crate::index::store::index_dir_at(&roots, state.path(), true).unwrap();

            std::fs::write(a.path().join("late.md"), "late body").unwrap();
            let abs = crate::index::store::abs_root(a.path()).join("late.md");
            crate::index::store::read_fault::arm_read(&abs, 2, std::io::ErrorKind::TimedOut, None);
            let f = Freshener::new(roots, state.path());
            let f = if unbounded {
                f.without_discovery_budget()
            } else {
                f
            };
            let out = f.freshen(None);
            crate::index::store::read_fault::clear();
            match out {
                Outcome::Ran(s) => s,
                other => panic!("expected a pass that ran, got {other:?}"),
            }
        }

        let bounded = pass_with(false);
        assert_eq!(
            (bounded.added, bounded.transient_failures),
            (0, 1),
            "the default budget keeps the one-retry split: two failures hold the document"
        );

        let unbounded = pass_with(true);
        assert_eq!(
            (unbounded.added, unbounded.transient_failures),
            (1, 0),
            "without a budget the pass spends the full retry count and indexes it"
        );
    }
}
