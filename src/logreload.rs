//! Runtime log-level reload. The tracing filter is a `reload::Layer` whose handle is kept here;
//! the desired level is read from a control file (`<state-dir>/.glossa/loglevel`, one line: a bare
//! level like `debug` or a full RUST_LOG-style filter). An mtime-poll task applies it everywhere
//! (incl. Windows); SIGHUP applies it immediately on unix. Re-reading $RUST_LOG would be useless —
//! a running process's env is fixed — so the file is the source of truth.
use std::sync::OnceLock;
use tracing_subscriber::{filter::EnvFilter, prelude::*, reload, Registry};

/// The reload handle the level is applied through. Set by [`install`] — but public and settable by
/// a host that builds its OWN subscriber, which an embedded one must: [`install`] writes to stderr,
/// and a windowed Windows build has no console to write to.
///
/// The type pins the shape: the reload layer has to sit directly on `Registry`, i.e. build it as
/// `Registry::default().with(reload::Layer::new(filter))` and add the writer layer after. Do that,
/// call `RELOAD_HANDLE.set(handle)`, and [`apply_from_file`] drives your subscriber exactly as it
/// drives ours.
pub static RELOAD_HANDLE: OnceLock<reload::Handle<EnvFilter, Registry>> = OnceLock::new();

/// Every log line's timestamp: RFC 3339 in LOCAL time, carrying its offset, to milliseconds —
/// `2026-12-28T16:12:57.672+03:00`.
///
/// The default is UTC, and UTC is correct for correlating machines — but the person reading a log is
/// usually reading their OWN machine's, and every line then costs them a subtraction against the
/// clock on the wall. Keeping the offset is what lets both be true: it matches the wall clock AND
/// says exactly which instant it is, so nothing is lost for whoever correlates it later.
/// Milliseconds because nobody reads the microseconds the default prints.
///
/// A const, shared with the test that pins the shape, so the two cannot drift.
const TS_FORMAT: &[time::format_description::BorrowedFormatItem<'static>] = time::macros::format_description!(
    "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:3]\
     [offset_hour sign:mandatory]:[offset_minute]"
);

/// The timer [`install`] gives the subscriber: [`TS_FORMAT`] against the local offset.
///
/// The offset is read ONCE, here, and that is not an optimisation. `time` refuses to determine the
/// local offset in a multi-threaded process — a sound refusal, since another thread can change the
/// environment underneath it — so a timer that asked per event would start returning nothing the
/// moment the server spawned its first worker, and a timestamp that silently disappears is worse
/// than one in the wrong zone. `install` runs before any thread of ours exists.
///
/// If the offset cannot be read at all, UTC. The line still carries an offset, now `+00:00`, so a
/// reader can see that it happened without being told.
fn local_timer() -> tracing_subscriber::fmt::time::OffsetTime<
    &'static [time::format_description::BorrowedFormatItem<'static>],
> {
    let offset = time::UtcOffset::current_local_offset().unwrap_or(time::UtcOffset::UTC);
    tracing_subscriber::fmt::time::OffsetTime::new(offset, TS_FORMAT)
}

/// Build and install the global subscriber with a reloadable EnvFilter layer. Best-effort: a second
/// install (tests) is ignored. `json` selects the JSON fmt layer (GLOSSA_LOG_FORMAT=json).
pub fn install(json: bool, default_filter: EnvFilter) {
    let (filter_layer, handle) = reload::Layer::new(default_filter);
    let _ = RELOAD_HANDLE.set(handle);
    // NOT `std::io::stderr`: a log line written while a progress bar is live tears it. This writer
    // routes through the bar's `suspend` when one is published — see `cli_fmt::BarAwareStderr`.
    let fmt = tracing_subscriber::fmt::layer()
        .with_writer(crate::cli_fmt::BarAwareStderr)
        .with_timer(local_timer());
    let subscriber = Registry::default().with(filter_layer);
    // json vs human: both wrap the SAME reload filter layer over Registry, so RELOAD_HANDLE's type
    // (`Handle<EnvFilter, Registry>`) is identical in both arms.
    if json {
        let _ = subscriber.with(fmt.json().flatten_event(true)).try_init();
    } else {
        let _ = subscriber.with(fmt).try_init();
    }
}

/// Parse the control file and apply it via the reload handle. Returns the applied directive.
/// A missing/empty file or a parse error is a no-op (returns None) — never crash on operator typo.
pub fn apply_from_file(path: &std::path::Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let directive = raw.trim();
    if directive.is_empty() {
        return None;
    }
    let filter = EnvFilter::try_new(directive).ok()?;
    let handle = RELOAD_HANDLE.get()?;
    handle.reload(filter).ok()?;
    Some(directive.to_string())
}

/// mtime-poll the control file (~5s) and apply on change. Cross-platform (the only reload trigger
/// on Windows). Stops with `cancel`.
///
/// The one part of this module that needs the `server` feature, and the reason is tokio, not the
/// server: it spawns onto an ambient runtime. An embedded host with no runtime polls the file on
/// its own schedule and calls [`apply_from_file`] — the rest of the module is available to it.
#[cfg(feature = "server")]
pub fn spawn_poll(path: std::path::PathBuf, cancel: tokio_util::sync::CancellationToken) {
    tokio::spawn(async move {
        let mut last: Option<std::time::SystemTime> = None;
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = tick.tick() => {
                    let cur = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
                    if cur != last {
                        last = cur;
                        if let Some(d) = apply_from_file(&path) {
                            tracing::info!("log level reloaded from control file: {d}");
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    /// The shape of every log line's timestamp, computed on a known instant rather than eyeballed
    /// on a live one — a format description is a string, and the only thing that proves it says
    /// what it means is formatting something whose answer is known in advance.
    ///
    /// Asserted against the SAME const the subscriber uses, so the two cannot drift.
    #[test]
    fn the_log_timestamp_is_rfc_3339_local_with_milliseconds() {
        let t = time::OffsetDateTime::from_unix_timestamp(1_798_463_577)
            .unwrap()
            .replace_nanosecond(672_530_000)
            .unwrap();
        let moscow = t.to_offset(time::UtcOffset::from_hms(3, 0, 0).unwrap());
        assert_eq!(
            moscow.format(super::TS_FORMAT).unwrap(),
            "2026-12-28T16:12:57.672+03:00",
            "local wall-clock time, and the offset that says which instant it is"
        );
        // The fallback when the offset cannot be read is UTC, and it is visibly UTC rather than
        // looking like a local time in the wrong zone.
        assert_eq!(
            t.to_offset(time::UtcOffset::UTC)
                .format(super::TS_FORMAT)
                .unwrap(),
            "2026-12-28T13:12:57.672+00:00"
        );
    }

    #[test]
    fn apply_from_file_parses_valid_and_rejects_garbage() {
        // Serialize on the crate-wide global-state lock: `install`/`reload` mutate the process-global
        // tracing subscriber + `RELOAD_HANDLE` (a `OnceLock`) shared by every test in this module.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("loglevel");
        // Order-independent: both assertions hold whether or not a sibling test already installed the
        // process-global RELOAD_HANDLE. An empty file returns None before any parse; a directive
        // EnvFilter genuinely rejects returns None at the `try_new(..).ok()?` parse gate — BEFORE the
        // handle is ever consulted. NB: EnvFilter is lenient — "not a level" parses as a bare *target*
        // directive and is ACCEPTED (so it applies once a handle exists, which used to flake this
        // test); a bogus LEVEL like "foo=notalevel" is what `try_new` actually rejects.
        std::fs::write(&p, "").unwrap();
        assert_eq!(super::apply_from_file(&p), None, "empty file is a no-op");
        std::fs::write(&p, "foo=notalevel").unwrap();
        assert_eq!(
            super::apply_from_file(&p),
            None,
            "an unparseable directive (invalid level) is rejected at the parse gate, no crash"
        );
        std::fs::write(&p, "  debug\n").unwrap();
        // A syntactically valid directive parses; whether it applies depends on a handle existing,
        // which the end-to-end `apply_from_file_reloads_via_installed_handle` below covers.
    }

    #[test]
    fn apply_from_file_reloads_via_installed_handle() {
        // Serialize on the crate-wide global-state lock: this test reloads the process-global
        // subscriber's shared filter, which siblings (e.g. spawn_poll) also mutate — running them
        // concurrently races on that single handle.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // `install` uses `try_init`, which is global-once-per-process; tolerate a prior init from
        // another test in this binary and only assert on the returned directive, never on global
        // filter state, so this stays isolated from other tests' subscriber.
        super::install(false, tracing_subscriber::EnvFilter::new("info"));
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("loglevel");
        std::fs::write(&p, "debug\n").unwrap();
        assert_eq!(
            super::apply_from_file(&p),
            Some("debug".to_string()),
            "a valid directive applies via the reload handle and returns the directive"
        );
    }

    #[test]
    fn missing_file_is_a_no_op() {
        // Held for parity with the other logreload tests: they all touch the process-global tracing
        // subscriber, so the whole module serializes on the shared lock.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("does-not-exist");
        assert_eq!(super::apply_from_file(&p), None);
    }

    // Holds `TEST_ENV_LOCK` across `.await` points on purpose: the guard must serialize this test's
    // reload of the process-global subscriber against sibling logreload tests for the WHOLE body, and
    // `#[tokio::test]` runs on a current-thread runtime so the std guard never crosses threads.
    //
    // Gated with the function it covers: `spawn_poll` is the module's only `server`-only part.
    #[cfg(feature = "server")]
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn spawn_poll_detects_the_control_file_and_applies_it() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Ensure a handle exists (idempotent: OnceLock.set is a no-op if another test in this
        // binary already installed one — we only assert on the effect of OUR reload below).
        super::install(false, tracing_subscriber::EnvFilter::new("info"));
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("loglevel");
        std::fs::write(&p, "warn\n").unwrap();
        let cancel = tokio_util::sync::CancellationToken::new();
        super::spawn_poll(p.clone(), cancel.clone());
        // `tokio::time::interval` fires its first tick immediately, so the poll loop's first
        // iteration (last=None vs cur=Some(mtime) — a "change" from the unset baseline) runs
        // without waiting out the 5s period; give the spawned task a moment to be scheduled.
        for _ in 0..50 {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            if super::RELOAD_HANDLE
                .get()
                .and_then(|h| h.with_current(|f| f.to_string()).ok())
                .as_deref()
                == Some("warn")
            {
                break;
            }
        }
        cancel.cancel();
        let applied = super::RELOAD_HANDLE
            .get()
            .expect("install() above set the handle")
            .with_current(|f| f.to_string())
            .unwrap();
        assert_eq!(
            applied, "warn",
            "the poll task's first tick detected the control file and applied it via the shared handle"
        );
    }
}
