//! The freshness SERVICE: keeping an index current, for a host that does not want to write the
//! loop itself.
//!
//! This is the library half of what `kb mcp` does in its maintenance loop, and it lives here rather
//! than on the server for a reason an embedding host put plainly: deciding WHEN to run a pass — and,
//! once a watcher exists, deciding which roots are watched and which are polled — is this library's
//! job, not the job of every product that embeds it. A host that re-derives that logic gets its own
//! blind spots and has to keep them in step with ours forever.
//!
//! **Two entry points, because two kinds of host need different things.**
//!
//! - [`Freshness::pass`] runs ONE pass and returns its outcome. For a host that already owns a loop
//!   and needs to interleave other work with it — `kb mcp` runs `generalize` after each pass, in
//!   the same sequence, so the derived layer reads an index the pass has finished with rather than
//!   one being rewritten.
//! - [`Freshness::run`] is the loop: pass, derive the next interval from what that pass cost, sleep,
//!   repeat until the stop flag is raised. For a host that just wants its corpus kept current.
//!
//! `run` is deliberately BLOCKING rather than async. `tokio` is an optional dependency pulled only
//! by the `server` feature, so the library half has no runtime at all, and a host that embeds glossa
//! should not have one imposed on it. Put `run` on a thread; a host that already has an async
//! runtime wraps it the way `kb mcp` does.
//!
//! **A watcher is not started for you.** This service reads an [`EventFlag`] in every build, but
//! nothing raises it unless something is watching — and `kb mcp` wires that up itself, in
//! `main.rs`, because the watcher needs the resolved roots. An embedding host that wants an edit to
//! pull the next pass in does the same three lines, with the `watch` feature on:
//!
//! ```ignore
//! let svc = Freshness::new(roots.clone(), state_base);
//! // Hold the watcher as long as the service runs: dropping it unregisters every watch.
//! let (_watcher, reports) = glossa::index::watch::start(
//!     &roots, state_base, svc.event_flag(), &glossa::fs_detect::SysFsDetector,
//! );
//! // `reports` says which roots are watched and which are not; log them once at startup.
//! ```
//!
//! Without it the loop behaves exactly as it did before watchers existed: passes on the schedule,
//! and the pass still converges on its own. That is the point of the flag being unconditional —
//! wiring a watcher is additive, and not wiring one costs only latency.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::index::freshen::{Freshener, Outcome, ReaderSwap};
use crate::root::Root;

/// The share of wall time a freshness loop spends asking "did anything change", when the caller
/// does not say otherwise.
pub const DEFAULT_DUTY_PCT: u32 = 2;

/// How long to wait after a pass that took `last_pass`, so that passes occupy `duty_pct` of wall
/// time. **The one derivation in the tree** — both loops call it: this module's [`Freshness::run`],
/// which an embedding host drives, and `GlossaServer`'s own maintenance loop, which sequences
/// `generalize` after each pass and therefore stays a separate loop. The loops are two by design;
/// the arithmetic must not be, or they drift and nothing notices.
///
/// `pass * (100/duty - 1)` makes `pass / (pass + interval)` equal the duty exactly, which is the
/// correct reading of "share of wall time" — not the sloppier `pass / interval`.
///
/// Both ends are clamped because neither extrapolates: a millisecond-cheap corpus would otherwise be
/// swept continuously, and one whose pass takes many minutes would drift past any useful lag. The
/// floor carries a second reason — it keeps the derived interval clear of the process-wide
/// `min_rescan_ms` (2 s), whose window `freshen` re-checks internally and which would otherwise
/// swallow passes with nothing in the log to say so.
pub fn interval_for(last_pass: Duration, duty_pct: u32) -> Duration {
    const FLOOR: Duration = Duration::from_secs(60);
    const CEILING: Duration = Duration::from_secs(3600);
    let factor = 100 / duty_pct.clamp(1, 50) - 1;
    last_pass.saturating_mul(factor).clamp(FLOOR, CEILING)
}

/// How long `generalize` waits after the last indexing change before refreshing the derived layer.
///
/// Lifted out of `GlossaServer::maintenance_loop`'s body, where it was a function-local const, so
/// that [`event_floor`] can clear it without writing 5 s twice. The server's loop is the only thing
/// that RUNS `generalize`; the floor only has to know the number.
pub const DEBOUNCE_MS: u64 = 5_000;

/// The shortest gap a filesystem event may force between the END of one pass attempt and the start
/// of the next.
///
/// An event does not run a pass; it pulls `next_pass_at` earlier, and never earlier than this.
/// Three terms, each of which an earlier draft of the design got wrong by leaving out:
///
/// - **`last_pass_cost * 3`** caps the duty at 25 % at any event rate. Without it a sustained writer
///   turns a 2 % duty into 100 % — the failure the interval's own 60 s floor exists to prevent,
///   re-created on every corpus. Three rather than one because a pass is not free to interrupt: it
///   holds the index lock through the worker, so a search's urgent refresh cancels it and the walk
///   is re-paid.
/// - **[`DEBOUNCE_MS`]**, or an event-driven cadence starves `generalize`: under a sustained writer
///   every pass moves documents, every `mark_dirty` re-stamps `last_change`, and `maintenance_due`
///   never comes true. Today's 60 s interval hides this entirely.
/// - **`min_rescan_ms`**, which gates the server's pass outright from the START of the previous one.
///   A pass rejected by it is a no-op that re-times the loop from `elapsed ~ 0` onto the 60 s
///   interval floor with the flag already spent, making an edit wait LONGER than with no watcher.
///   At the defaults this term is dead (2 s < 5 s); it is here for an operator who raises
///   `GLOSSA_MIN_RESCAN_MS` above `DEBOUNCE_MS + cost` on a slow share.
///
/// Note it takes the cost of the last pass that RAN. An attempt that went nowhere measured nothing,
/// and the floor is still counted from the end of that attempt — see the loop.
///
/// **`min_rescan` is a parameter, not a read.** An earlier draft called `min_rescan_ms()` in here,
/// which made the answer depend on a process-wide variable: two existing tests pin that variable to
/// 600 s and run in parallel, so this one's assertions saw their window and CI reported
/// `left: 600s, right: 5s`. `interval_for` beside it takes its duty as a parameter for the same
/// reason. The loops read the variable; the arithmetic stays pure.
pub fn event_floor(last_pass_cost: Duration, min_rescan: Duration) -> Duration {
    last_pass_cost
        .saturating_mul(3)
        .max(Duration::from_millis(DEBOUNCE_MS))
        .max(min_rescan)
}

/// "Something changed on disk" — raised by a filesystem watcher, read by a freshness loop.
///
/// Unconditional, not behind the `watch` feature: an `AtomicBool` costs nothing, both loops read it
/// in every build, and without a watcher nothing ever raises it. That keeps `#[cfg]` out of the
/// loops entirely, so a `--no-default-features` build cannot stop compiling because a flag vanished.
///
/// **The discipline is take-before, put-back-after.** [`take`](Self::take) snapshots and clears
/// BEFORE a pass runs. Clearing after would lose an edit that landed, during the pass, in a
/// directory the pass had already walked. A pass that did not `Ran` puts the event back — it
/// measured nothing and changed nothing, so the wake-up it consumed is still owed.
#[derive(Clone, Default)]
pub struct EventFlag(Arc<AtomicBool>);

impl EventFlag {
    pub fn new() -> Self {
        Self::default()
    }
    /// A watcher saw something. Idempotent: five events before one pass are one wake-up, which is
    /// why no debouncing crate is needed between the two.
    pub fn raise(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    /// Snapshot and clear, before a pass.
    pub fn take(&self) -> bool {
        self.0.swap(false, Ordering::Relaxed)
    }
    /// Return an event a pass did not spend.
    pub fn put_back(&self) {
        self.raise();
    }
    pub fn is_raised(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Keeps an index current for a set of corpus roots.
pub struct Freshness {
    freshener: Arc<Freshener>,
    /// Share of wall time the service may spend asking "did anything change", as a percentage.
    duty_pct: u32,
    /// Set to pin a fixed period and ignore `duty_pct` entirely.
    fixed_interval: Option<Duration>,
    stop: Arc<AtomicBool>,
    /// Raised by a watcher, read by the loop. Present in every build — see [`EventFlag`].
    event_flag: EventFlag,
}

impl Freshness {
    /// A service over `roots`, with state (index, manifest, dirsig, locks) under `state_base`.
    ///
    /// The pass is built the way a BACKGROUND pass should be, which differs from one somebody is
    /// waiting on in three ways: discovery runs to convergence (the 3 s budget exists to bound
    /// SERVING latency, and here it would only stop discovery short of the corpus), the index lock
    /// is not waited for (a serving call waits because it has one chance; a loop has a next tick),
    /// and the pass carries a stop flag so shutdown unwinds it instead of waiting it out.
    pub fn new(roots: Vec<Root>, state_base: &Path) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        Self {
            freshener: Arc::new(
                Freshener::new(roots, state_base)
                    .until_converged()
                    .with_lock_timeout(Duration::ZERO)
                    .with_cancel(stop.clone()),
            ),
            duty_pct: DEFAULT_DUTY_PCT,
            fixed_interval: None,
            stop,
            event_flag: EventFlag::new(),
        }
    }

    /// Share of wall time to spend on freshness, as a percentage. Default 2.
    ///
    /// A fixed PERIOD cannot be right for both a 200-document folder and a 62,313-directory share,
    /// and choosing one means choosing it wrong for one of them. What is constant across both is
    /// this share, so it is what the caller sets.
    pub fn with_duty_pct(mut self, pct: u32) -> Self {
        self.duty_pct = pct.clamp(1, 50);
        self
    }

    /// Pin a fixed period instead of deriving one, for a host that knows its own answer.
    pub fn with_interval(mut self, every: Duration) -> Self {
        self.fixed_interval = Some(every);
        self
    }

    /// Run every pass through `worker` instead of taking `index.lock` here.
    ///
    /// **Supply it whenever this process also SERVES reads.** Without it the loop takes the lock
    /// directly, so the loop and a read waiting on a document become two contenders for one lock
    /// inside one process — the case `Freshener`'s own documentation warns about, and the only
    /// reason this service was unusable to a host that serves and refreshes in the same process.
    /// An embedder hit exactly that, found no way to pass a worker in, and reimplemented the loop
    /// around `interval_for` rather than accept the contention; this method is the hole they fell
    /// into.
    ///
    /// Omit it for a process that only refreshes — a worker buys nothing where nothing competes.
    ///
    /// Call it before [`with_reader`](Self::with_reader), which consumes `self`.
    pub fn with_worker(mut self, worker: Arc<crate::index::worker::Worker>) -> Self {
        match Arc::get_mut(&mut self.freshener) {
            Some(f) => f.set_worker(worker),
            // Unreachable from a builder chain: `new` makes the only `Arc`, and nothing clones it
            // before `run`/`pass`. Reachable only by calling this AFTER the service started, where
            // it cannot take effect — the loop already holds its own clone. Say so loudly rather
            // than drop the worker and leave the caller believing the contention is gone, which is
            // precisely the belief this method exists to make true.
            None => tracing::error!(
                "with_worker was called after the service had already started; the worker was NOT                  applied and the loop will keep taking `index.lock` directly. Build the service                  fully before running it."
            ),
        }
        self
    }

    /// Report every pass to `sink` — `(done, total, phase)` as it runs.
    ///
    /// This is the service a host uses for the FIRST COLLECTION of a newly added folder, which is
    /// where progress actually matters: somebody added a network share and is watching a label.
    /// The phases carry different units by design — `Scanning` counts DIRECTORIES, the only measure
    /// that exists before the walk, and `Indexing` counts DOCUMENTS, known once the scan produced
    /// the delta. A pass that finds nothing changed reports no phase at all.
    ///
    /// Order-independent with [`with_worker`](Self::with_worker).
    pub fn with_progress(mut self, sink: crate::index::progress::Sink) -> Self {
        match Arc::get_mut(&mut self.freshener) {
            Some(f) => f.set_progress(sink),
            None => tracing::error!(
                "with_progress was called after the service had already started; no progress will                  be reported. Build the service fully before running it."
            ),
        }
        self
    }

    /// Replace the corpus roots while the service is RUNNING.
    ///
    /// Unlike [`with_worker`](Self::with_worker) and [`with_progress`](Self::with_progress), this
    /// takes `&self` and works after `run` has started — which is the whole point. Those two are
    /// build-time and reach through `Arc::get_mut`; roots change when a person adds or removes a
    /// folder, so they go through the `Freshener`'s own interior mutability instead.
    ///
    /// The pass in flight keeps the set it started with, and the next one uses the new set.
    /// **Removing a root removes its documents from the index on that next pass**, which takes a
    /// full walk to do it — correct for a folder taken out of a settings screen, and not what a
    /// caller who means "stop watching but keep the documents" wants. Until that pass, a served
    /// reader still answers from the old set.
    pub fn set_roots(&self, roots: Vec<Root>) -> anyhow::Result<()> {
        self.freshener.set_roots(roots)
    }

    /// Share an [`EventFlag`] with a filesystem watcher, so an edit pulls the next pass in.
    ///
    /// Without this the service still has a flag; nothing raises it, and the loop behaves exactly as
    /// it did before watchers existed. Call it before [`with_reader`](Self::with_reader), which
    /// consumes `self`.
    pub fn with_event_flag(mut self, flag: EventFlag) -> Self {
        self.event_flag = flag;
        self
    }

    /// The flag this service reads, for a host that wants to raise it from something other than the
    /// watcher this crate ships — an editor plugin, a queue, a test.
    pub fn event_flag(&self) -> EventFlag {
        self.event_flag.clone()
    }

    /// The reader to swap after a pass that moved documents.
    ///
    /// Omit it when every read opens the index afresh — then the next read is current by
    /// construction and there is nothing to swap. Supply it when a long-lived reader is served, or
    /// that reader will never see the commit: a pass commits through its own `Index`, and tantivy's
    /// auto-reload rides a filesystem watcher that is dead on the network folders this targets.
    pub fn with_reader(self, reader: Arc<dyn ReaderSwap + Send + Sync>) -> FreshnessWithReader {
        FreshnessWithReader {
            inner: self,
            reader,
        }
    }

    /// Run ONE pass and report what happened.
    ///
    /// For a host with its own loop. Blocks for the length of the pass, which on a large corpus is
    /// seconds to minutes — it walks directories and reindexes what moved.
    pub fn pass(&self) -> Outcome {
        self.freshener.freshen(None)
    }

    /// Keep the index current until `stop` is raised: pass, wait, repeat.
    ///
    /// The wait is [`interval_for`] at `with_duty_pct`, so the share of wall time spent stays put
    /// regardless of corpus size; the clamps and their reasons are documented there.
    ///
    /// Only a pass that RAN counts toward the next interval. A contended or skipped tick measures
    /// nothing and would otherwise collapse the interval to the floor.
    ///
    /// Raising `stop` both ends the loop and unwinds a pass already in flight, at one of the three
    /// points where a pass can stop having written nothing.
    pub fn run(&self, stop: &AtomicBool) {
        run_loop(
            stop,
            &self.event_flag,
            || self.pass(),
            |cost| self.next_interval(cost),
            |cost| self.event_floor_for(cost),
            |d, fl, s, f| self.sleep_interruptibly(d, fl, s, f),
        );
    }

    /// The stop flag this service hands to its passes. Share it with whatever decides the process
    /// is shutting down, so a `SIGTERM` unwinds a pass instead of waiting it out.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// The earliest a filesystem event may end a wait, after a pass that took `last_pass`.
    ///
    /// The process-wide `min_rescan_ms` is read HERE rather than inside `run_loop`, for the same
    /// reason `interval_for` takes its duty as a parameter: a loop that reads an ambient variable
    /// cannot be driven deterministically by a test, and two sibling tests pin that variable to
    /// 600 s. Twice now a version that read it one level down answered with their window.
    fn event_floor_for(&self, last_pass: Duration) -> Duration {
        event_floor(
            last_pass,
            Duration::from_millis(crate::index::store::min_rescan_ms()),
        )
    }

    /// How long to wait after a pass that took `last_pass`: [`interval_for`] at this service's
    /// duty, unless the caller pinned a fixed period.
    pub fn next_interval(&self, last_pass: Duration) -> Duration {
        self.fixed_interval
            .unwrap_or_else(|| interval_for(last_pass, self.duty_pct))
    }

    /// Sleep in slices so a raised stop flag is noticed promptly rather than at the end of an hour.
    /// Returns false when the caller asked to stop.
    /// `floor` is the earliest a raised flag may end this wait, measured from when it starts.
    fn sleep_interruptibly(
        &self,
        total: Duration,
        floor: Duration,
        stop: &AtomicBool,
        flag: &EventFlag,
    ) -> bool {
        const SLICE: Duration = Duration::from_millis(250);
        let mut left = total;
        let mut slept = Duration::ZERO;
        loop {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            // A raised flag ends the wait early on the same 250 ms turn `stop` is checked on — but
            // NOT before the floor. The flag that shortened this wait is still raised when the wait
            // begins (it is taken at the top of the next turn, after this returns), so a version
            // that ended on any raised flag returned on its first slice and never waited the floor
            // out at all: a sustained writer then ran passes back-to-back at 100 % duty, which is
            // the failure the floor exists to prevent. Found by a security review.
            //
            // No poll is added by any of this — the slice loop IS the poll, and 250 ms is already
            // the resolution of every wake-up here.
            if flag.is_raised() && slept >= floor {
                return true;
            }
            if left.is_zero() {
                return true;
            }
            let nap = left.min(SLICE);
            std::thread::sleep(nap);
            left -= nap;
            slept += nap;
        }
    }
}

/// The loop both faces share, so "only a pass that RAN re-times the interval" cannot drift apart
/// between them.
fn run_loop(
    stop: &AtomicBool,
    flag: &EventFlag,
    mut pass: impl FnMut() -> Outcome,
    mut interval: impl FnMut(Duration) -> Duration,
    floor_for: impl Fn(Duration) -> Duration,
    sleep: impl Fn(Duration, Duration, &AtomicBool, &EventFlag) -> bool,
) {
    let mut wait = Duration::ZERO; // the first pass is immediate
                                   // The cost of the last pass that RAN, which is what both the interval and the event floor are
                                   // derived from. An attempt that went nowhere measured nothing and must not re-time anything.
    let mut last_ran_cost = Duration::ZERO;
    loop {
        // The floor travels INTO the sleep rather than being folded into `wait` beforehand: the
        // flag that shortens a wait is still raised when that wait begins, so only the sleep can
        // tell "end early, the floor has passed" from "end immediately". One expression of the
        // rule, in the one place that can enforce it.
        let floor = floor_for(last_ran_cost);
        if !sleep(wait, floor, stop, flag) {
            return;
        }
        // Snapshot and clear BEFORE the pass. Clearing after would lose an edit that landed, during
        // the pass, in a directory the pass had already walked.
        let had_event = flag.take();
        let started = std::time::Instant::now();
        let outcome = pass();
        if matches!(outcome, Outcome::Ran(_)) {
            last_ran_cost = started.elapsed();
            wait = interval(last_ran_cost);
        } else {
            if had_event {
                // Skipped, Contended, Failed or Cancelled: the edit is still un-walked, so the
                // wake-up this attempt consumed is still owed. Without this a `Cancelled` pass — a
                // search's urgent refresh killing the walk — silently discards a real event.
                flag.put_back();
            }
            if wait.is_zero() {
                // `wait` starts at zero so the FIRST pass is immediate, and only a pass that `Ran`
                // ever replaces it. A loop whose passes never run — a peer holding the index lock
                // returns `Contended` every time — would therefore sleep zero and spin at full
                // speed, because `sleep` returns on `left.is_zero()` before the floor applies. The
                // floor is the right value: it is what bounds a pass rate here, and it changes
                // nothing once any pass has run. (Pre-dates the event path; the event path put
                // weight on it.)
                wait = floor;
            }
        }
        if stop.load(Ordering::Relaxed) {
            return;
        }
    }
}

/// A [`Freshness`] that swaps a served reader after a pass that moved documents.
///
/// A separate type rather than an `Option` field so the obligation is visible: the swap is the one
/// thing a caller cannot add later without the index silently never updating, and a type that
/// carries the reader cannot be constructed without one.
pub struct FreshnessWithReader {
    inner: Freshness,
    reader: Arc<dyn ReaderSwap + Send + Sync>,
}

impl FreshnessWithReader {
    /// As [`Freshness::pass`], and swaps the reader when the corpus changed.
    pub fn pass(&self) -> Outcome {
        self.inner.freshener.freshen(Some(self.reader.as_ref()))
    }

    /// As [`Freshness::run`].
    pub fn run(&self, stop: &AtomicBool) {
        run_loop(
            stop,
            &self.inner.event_flag,
            || self.pass(),
            |cost| self.inner.next_interval(cost),
            |cost| self.inner.event_floor_for(cost),
            |d, fl, s, f| self.inner.sleep_interruptibly(d, fl, s, f),
        );
    }

    /// As [`Freshness::stop_flag`].
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        self.inner.stop_flag()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svc(dir: &Path) -> Freshness {
        Freshness::new(
            vec![Root {
                label: String::new(),
                path: dir.to_path_buf(),
            }],
            dir,
        )
    }

    /// The share of wall time is what stays fixed, across three orders of magnitude of pass cost.
    /// Drive `run_loop` with a scripted pass and a sleep closure that records what it was asked to
    /// wait for, so the loop's arithmetic is observable without a clock or a corpus.
    ///
    /// `outcomes` is consumed one per turn; the loop is stopped when they run out.
    fn waits_for(
        outcomes: Vec<Outcome>,
        flag: &EventFlag,
        raise_during_pass: bool,
    ) -> Vec<Duration> {
        let stop = AtomicBool::new(false);
        let waits = std::cell::RefCell::new(Vec::new());
        let left = std::cell::RefCell::new(outcomes.into_iter());
        run_loop(
            &stop,
            flag,
            || match left.borrow_mut().next() {
                Some(o) => {
                    if raise_during_pass {
                        flag.raise();
                    }
                    o
                }
                None => {
                    stop.store(true, Ordering::Relaxed);
                    Outcome::Skipped
                }
            },
            |cost| interval_for(cost, DEFAULT_DUTY_PCT),
            // A FIXED min-rescan window, not the process-wide one: two sibling tests pin that
            // variable to 600 s, and a 600 s floor is larger than the interval, so `min` left the
            // wait untouched and this test saw no pull-in at all.
            |cost| event_floor(cost, Duration::from_secs(2)),
            |d, floor, _s, f| {
                // Record what the loop would actually wait: the scheduled wait, or the floor when
                // an event is pending, which is what the real sleep resolves these two into.
                waits
                    .borrow_mut()
                    .push(if f.is_raised() { d.min(floor) } else { d });
                true
            },
        );
        waits.into_inner()
    }

    /// The sleep itself must hold the floor, not just the arithmetic around it.
    ///
    /// Found by a security review of the previous commit. `run_loop` computed
    /// `wait = min(interval, event_floor(..))` and then slept — but the flag that caused the
    /// shortening is still raised when that sleep begins (it is cleared at the TOP of the next turn,
    /// after the sleep), so a sleep that ends early on any raised flag returned on its first slice
    /// and the floor was never waited out. Under a sustained writer that is a pass running
    /// back-to-back at 100 % duty: the exact failure the floor exists to prevent.
    #[test]
    fn a_raised_flag_does_not_end_the_sleep_before_the_floor() {
        let dir = tempfile::tempdir().unwrap();
        let svc = Freshness::new(
            vec![crate::root::Root {
                label: String::new(),
                path: dir.path().into(),
            }],
            dir.path(),
        );
        let stop = AtomicBool::new(false);
        let flag = EventFlag::new();
        flag.raise(); // already raised when the sleep begins — the case that broke

        let floor = Duration::from_millis(600);
        let t0 = std::time::Instant::now();
        let kept_going = svc.sleep_interruptibly(Duration::from_secs(30), floor, &stop, &flag);
        let slept = t0.elapsed();

        assert!(kept_going, "a floor-bounded wake-up is not a stop");
        assert!(
            slept >= floor,
            "an event may end the wait early, but not before the floor: slept {slept:?}"
        );
        assert!(
            slept < Duration::from_secs(5),
            "and it must not wait out the full scheduled interval either: slept {slept:?}"
        );
    }

    /// An event shortens the next wait, and to nothing below the floor.
    ///
    /// Compared against the SAME loop run without an event, not against an interval computed from a
    /// cost the scripted pass never took. The first version of this test did the latter and passed
    /// against a loop that ignored the flag entirely: the scripted pass returns instantly, so the
    /// loop waits `interval_for(~0)` = the 60 s interval floor, and 60 s satisfied both
    /// "less than `interval_for(10 s)`" and "at least the debounce" without any event being
    /// involved. CI caught it as a red that did not go red.
    #[test]
    fn an_event_pulls_the_next_pass_in_but_not_past_the_floor() {
        let scheduled = {
            let quiet = EventFlag::new();
            waits_for(vec![Outcome::Ran(Default::default())], &quiet, false)[1]
        };
        let pulled_in = {
            let flag = EventFlag::new();
            // The event arrives WHILE the pass runs, which is also the case the take-before
            // discipline exists for.
            waits_for(vec![Outcome::Ran(Default::default())], &flag, true)[1]
        };

        assert!(
            pulled_in < scheduled,
            "an event must pull the next pass in: scheduled {scheduled:?}, with an event \
             {pulled_in:?}"
        );
        assert!(
            pulled_in >= Duration::from_millis(DEBOUNCE_MS),
            "but never inside the floor, which bounds the duty and clears generalize's debounce, \
             got {pulled_in:?}"
        );
    }

    /// Only `Ran` spends the event. `Outcome` has five variants and the four others all leave the
    /// edit un-walked — `Cancelled` is the live one, a search's urgent refresh killing the walk.
    #[test]
    fn only_a_pass_that_ran_spends_the_event() {
        for outcome in [
            Outcome::Skipped,
            Outcome::Contended,
            Outcome::Failed("disk".into()),
            Outcome::Cancelled,
        ] {
            let flag = EventFlag::new();
            flag.raise();
            let _ = waits_for(vec![outcome.clone()], &flag, false);
            assert!(
                flag.is_raised(),
                "a pass that did not run must leave the event owed, got it spent for {outcome:?}"
            );
        }
        let flag = EventFlag::new();
        flag.raise();
        let _ = waits_for(vec![Outcome::Ran(Default::default())], &flag, false);
        assert!(!flag.is_raised(), "a pass that RAN spends the event");
    }

    /// The three gates a pulled-in pass has to clear, each demonstrated by a cost that makes it
    /// dominate. An event that lands a pass inside any of them is worse than no event at all.
    #[test]
    fn the_event_floor_clears_every_gate_a_pulled_in_pass_would_hit() {
        // A sub-second pass: DEBOUNCE_MS dominates. A ~1 s pass cadence re-stamps `last_change` on
        // every pass that moves a document, so `maintenance_due` never comes true and the derived
        // layer freezes for as long as writing continues.
        // 2 s is the `min_rescan_ms` default. Passed in rather than read, so two sibling tests that
        // pin that variable to 600 s cannot decide this one's answer — which is exactly what they
        // did before `event_floor` took it as a parameter.
        let min_rescan = Duration::from_secs(2);
        assert_eq!(
            event_floor(Duration::from_millis(100), min_rescan),
            Duration::from_millis(DEBOUNCE_MS),
            "below the generalize debounce, an event-driven cadence starves generalize"
        );

        // A 69 s pass (the measured 62,313-directory corpus): `cost * 3` dominates, capping the
        // duty at 25 %.
        assert_eq!(
            event_floor(Duration::from_secs(69), min_rescan),
            Duration::from_secs(207),
            "three times the cost is a 25 % duty ceiling at any event rate"
        );

        // Whatever the cost, the floor clears `min_rescan_ms`. That gate rejects the server's pass
        // outright, and a rejected pass re-times the loop from `elapsed ~ 0` onto the 60 s interval
        // floor with the flag already spent — slower than having no watcher.
        // And a window an operator raised above the other two terms dominates in turn.
        let wide = Duration::from_secs(600);
        assert_eq!(
            event_floor(Duration::from_millis(1), wide),
            wide,
            "a pass inside the min-rescan window is a no-op that costs the event, so the floor \
             must clear whatever window the operator set"
        );
    }

    /// An embedding host's explicit `with_duty_pct` must win over the ambient environment. The
    /// server reads `GLOSSA_FRESHEN_DUTY_PCT` because its duty was a constant with no other way in;
    /// this service takes its duty from its caller, and an environment variable set for some other
    /// part of the process must not silently retune a host that said what it wanted.
    ///
    /// Nothing fails today if someone wires the env var in here, which is why this exists.
    #[test]
    fn the_library_service_honours_its_caller_over_the_environment() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let restore = std::env::var("GLOSSA_FRESHEN_DUTY_PCT").ok();
        let dir = tempfile::tempdir().unwrap();
        let roots = vec![crate::root::Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        let pass = Duration::from_secs(10);

        std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", "50");
        let got = Freshness::new(roots, dir.path())
            .with_duty_pct(5)
            .next_interval(pass);

        match restore {
            Some(v) => std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", v),
            None => std::env::remove_var("GLOSSA_FRESHEN_DUTY_PCT"),
        }

        assert_eq!(
            got,
            interval_for(pass, 5),
            "the caller asked for 5 %, and 5 % is what it must get"
        );
    }

    /// What an operator GETS for a duty outside 1..50, since nothing rejects one and nothing logs
    /// one — `interval_for` clamps silently. Recorded rather than left to be discovered, now that
    /// the share is a knob an operator sets rather than a constant.
    ///
    /// The 50 % row is the most expensive state reachable by setting one number: the interval equals
    /// the pass, so the corpus is walked half of all wall time, indefinitely.
    #[test]
    fn the_duty_knob_is_clamped_at_both_ends_rather_than_rejected() {
        let pass = Duration::from_secs(69); // the measured 62,313-directory corpus
        assert_eq!(
            interval_for(pass, 0),
            interval_for(pass, 1),
            "0 % is taken as 1 %, which is a near-hour interval on any corpus"
        );
        assert_eq!(
            interval_for(pass, 200),
            interval_for(pass, 50),
            "200 % is taken as 50 %"
        );
        assert_eq!(
            interval_for(pass, 50),
            pass,
            "at 50 % the interval equals the pass: the corpus is walked half of all wall time"
        );
    }

    /// A period could not: the same number cannot serve a 200-document folder and a
    /// 62,313-directory share.
    #[test]
    fn the_duty_share_holds_whatever_a_pass_costs() {
        let dir = tempfile::tempdir().unwrap();
        let s = svc(dir.path());
        for secs in [2u64, 10, 60] {
            let pass = Duration::from_secs(secs);
            let got = s.next_interval(pass);
            let duty = pass.as_secs_f64() / (pass.as_secs_f64() + got.as_secs_f64());
            assert!(
                (duty - 0.02).abs() < 0.001,
                "pass {secs}s -> interval {got:?}, duty {duty}"
            );
        }
    }

    /// Both ends are clamped, because neither extrapolates. The floor matters twice over: it also
    /// keeps the derived interval clear of the process-wide `min_rescan_ms` window, which `freshen`
    /// re-checks internally and which would otherwise swallow passes with nothing in the log.
    #[test]
    fn both_ends_are_clamped() {
        let dir = tempfile::tempdir().unwrap();
        let s = svc(dir.path());
        assert_eq!(
            s.next_interval(Duration::from_millis(5)),
            Duration::from_secs(60)
        );
        assert_eq!(
            s.next_interval(Duration::from_secs(600)),
            Duration::from_secs(3600)
        );
        // Against the DEFAULT window (2000 ms, `store::min_rescan_ms`), written as a literal
        // rather than read from the getter. The getter reads `GLOSSA_MIN_RESCAN_MS`, which other
        // tests in this binary deliberately set to ten minutes -- reading it here made this
        // assertion depend on which sibling happened to be running, and it failed in CI for exactly
        // that reason. An assertion about OUR floor must not be a function of process-global state.
        const DEFAULT_WINDOW_MS: u64 = 2000;
        assert!(
            s.next_interval(Duration::from_millis(5))
                > Duration::from_millis(DEFAULT_WINDOW_MS * 2),
            "the floor must clear the default min-rescan window by a wide margin"
        );
    }

    /// A pinned period overrides the derivation outright — a host that knows its own answer is not
    /// second-guessed, and is not silently clamped into our floor either.
    #[test]
    fn a_pinned_interval_wins() {
        let dir = tempfile::tempdir().unwrap();
        let s = svc(dir.path()).with_interval(Duration::from_secs(5));
        assert_eq!(
            s.next_interval(Duration::from_secs(60)),
            Duration::from_secs(5)
        );
    }

    /// `run` returns promptly on a raised flag rather than sitting out the interval. Asserted
    /// against the FLOOR (60 s): a loop that slept the whole interval would hang this test, which
    /// is the failure worth catching -- a shutdown that waits an hour is indistinguishable from one
    /// that hung.
    #[test]
    fn run_stops_promptly_when_the_flag_is_raised() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), b"# A\nalpha\n").unwrap();
        let s = svc(corpus.path());
        let stop = s.stop_flag();
        let started = std::time::Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // Long enough for the first (immediate) pass to finish on a one-file corpus, so the
                // loop is in its sleep when the flag goes up.
                std::thread::sleep(Duration::from_millis(400));
                stop.store(true, Ordering::Relaxed);
            });
            s.run(&stop);
        });
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "run must notice the flag inside its sleep, not after the interval: {:?}",
            started.elapsed()
        );
    }

    /// The service indexes: one pass over a corpus with a file in it finds that file. Proves the
    /// background-shaped `Freshener` this builds is actually wired, not merely constructed.
    #[test]
    fn one_pass_indexes_the_corpus() {
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("a.md"), b"# A\nalpha\n").unwrap();
        let s = svc(corpus.path());
        match s.pass() {
            Outcome::Ran(stats) => assert_eq!(stats.added, 1, "the one document is indexed"),
            other => panic!("expected a pass that indexes, got {other:?}"),
        }
    }
}
