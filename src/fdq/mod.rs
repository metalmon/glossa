//! An `fd`-shaped view of a corpus: which folders and files exist, filtered by name, extension,
//! type, depth, size and modification date, over the index and the persisted maps beside it —
//! never the filesystem.
//!
//! Design: `docs/superpowers/specs/2026-11-30-fd-and-file-finding-design.md`.

pub mod flags;
pub mod parse;
pub mod query;
pub mod render;
pub mod sources;

pub use flags::Flags;
pub use parse::{parse_size, parse_when, SizeBound};
pub use query::{CaseMode, DepthBound, EntryKind, MatchOpts, NameMatcher, Query, WhenBound};
pub use render::{run, Answer};
pub use sources::{now_secs, snapshot, Entry, Snapshot};
