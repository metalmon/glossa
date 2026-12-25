pub mod freshen;
pub mod freshness;
pub mod lock;
pub mod manifest;
pub mod multilang;
/// `(done, total, phase)` out of an indexing pass, for a host that renders its own progress.
pub mod progress;
pub mod store;
/// A filesystem watcher per local root. Behind `watch`; the flag it raises is unconditional.
#[cfg(feature = "watch")]
pub mod watch;
pub mod worker;
