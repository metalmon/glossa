use crate::graph::ontology::Ontology;
use crate::index::manifest::FileSig;
use anyhow::Context;
use rusqlite::functions::FunctionFlags;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
pub use rusqlite::Connection;
use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

/// Tables/views a `sql` SELECT may read. `run_select`/`select_columns` install
/// [`query_authorizer`] on the connection for the query, so SQLite denies any read of a table
/// outside this set — at prepare time, for every table access regardless of where it hides in the
/// statement (function args, window `OVER`, nested subqueries, CTE bodies). This is the
/// engine-level backstop the query module's syntactic table-walk cannot fully match.
const QUERY_TABLE_WHITELIST: &[&str] = &["nodes", "edges", "node_validity", "edges_labeled"];

/// Deny any read of a non-whitelisted table; allow everything else. Writes and DDL are already
/// blocked structurally upstream (only a single SELECT reaches execution), and the transient
/// objects SQLite builds for sorting/grouping must stay allowed — so this gates exactly one thing:
/// the table a `Read` touches.
fn query_authorizer(ctx: AuthContext<'_>) -> Authorization {
    match ctx.action {
        AuthAction::Read { table_name, .. }
            if !QUERY_TABLE_WHITELIST
                .iter()
                .any(|w| w.eq_ignore_ascii_case(table_name)) =>
        {
            Authorization::Deny
        }
        // Allow everything else. Write/DDL action codes only reach here inertly: both call sites
        // execute the SQL as a subquery (`SELECT * FROM (…)`) or prepare-and-read-columns only, so
        // SQLite rejects non-SELECT at prepare and no write ever runs. If a future call site
        // executes unwrapped SQL, this arm must gate writes too.
        _ => Authorization::Allow,
    }
}

/// Installs [`query_authorizer`] on a connection and clears it on drop, so the read-only gate is
/// scoped to one query call — the shared connection's other operations (writes, glossary) keep
/// full access.
struct QueryAuthzGuard<'c>(&'c Connection);
impl<'c> QueryAuthzGuard<'c> {
    fn install(c: &'c Connection) -> anyhow::Result<Self> {
        c.authorizer(Some(query_authorizer))
            .context("install query authorizer")?;
        Ok(Self(c))
    }
}
impl Drop for QueryAuthzGuard<'_> {
    fn drop(&mut self) {
        let _ = self
            .0
            .authorizer(None::<fn(AuthContext<'_>) -> Authorization>);
    }
}

/// Pure implementation of SQLite `LIKE` matching semantics, but Unicode-case-folded — plain
/// SQLite's built-in `like()` only case-folds ASCII, so e.g. Cyrillic `LIKE` is
/// case-*sensitive* there. Semantics: `%` matches any sequence of zero or more characters, `_`
/// matches exactly one character, every other pattern character matches literally; both `pattern`
/// and `text` are folded with Rust's `char::to_lowercase` before matching (correct 1:1 folding for
/// Cyrillic, not just ASCII). An optional `escape` char makes the *following* pattern character
/// literal when that character is `%`, `_`, or the escape character itself; an escape character
/// that precedes anything else (or is the pattern's last character) is treated leniently as a
/// literal character in its own right, matching SQLite's own lenient behavior. The registered
/// `like` SQL scalar function (see [`register_unicode_like`]) is a thin argument-order wrapper
/// around this.
fn like_match(pattern: &str, text: &str, escape: Option<char>) -> bool {
    #[derive(Clone, Copy)]
    enum Tok {
        Lit(char),
        AnyOne, // `_`
        AnySeq, // `%`
    }

    // Fold the escape char the same way, so e.g. a Unicode escape char still matches post-fold
    // (irrelevant for the conventional ASCII `\`, but keeps the rule uniform).
    let escape = escape.and_then(|c| c.to_lowercase().next());

    // Tokenize the lowered pattern into Lit/AnyOne/AnySeq, honoring `escape` as we go.
    let pat_lower: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let mut toks: Vec<Tok> = Vec::with_capacity(pat_lower.len());
    let mut i = 0;
    while i < pat_lower.len() {
        let c = pat_lower[i];
        if Some(c) == escape {
            if let Some(&next) = pat_lower.get(i + 1) {
                // The escape makes the following char literal, whatever it is.
                toks.push(Tok::Lit(next));
                i += 2;
                continue;
            }
            // Trailing escape with nothing to escape: lenient — the escape char itself is literal.
            toks.push(Tok::Lit(c));
            i += 1;
            continue;
        }
        toks.push(match c {
            '%' => Tok::AnySeq,
            '_' => Tok::AnyOne,
            other => Tok::Lit(other),
        });
        i += 1;
    }
    let text_lower: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();

    // Classic backtracking wildcard match: `%` tries every split point, `_`/Lit consume exactly
    // one char and recurse. `toks`/`text` are small (SQL literals, not user files), so the
    // exponential worst case never materializes in practice here.
    fn matches(toks: &[Tok], text: &[char]) -> bool {
        match toks.first() {
            None => text.is_empty(),
            Some(Tok::AnySeq) => {
                // Collapse a run of consecutive `%` — purely an optimization, changes no result.
                let mut rest = &toks[1..];
                while matches!(rest.first(), Some(Tok::AnySeq)) {
                    rest = &rest[1..];
                }
                (0..=text.len()).any(|split| matches(rest, &text[split..]))
            }
            Some(Tok::AnyOne) => !text.is_empty() && matches(&toks[1..], &text[1..]),
            Some(Tok::Lit(c)) => {
                matches!(text.first(), Some(t) if t == c) && matches(&toks[1..], &text[1..])
            }
        }
    }
    matches(&toks, &text_lower)
}

/// Register a Unicode-case-insensitive `like` scalar function on `conn`. SQLite compiles both
/// the `LIKE` operator and an explicit `like(...)` call to an invocation of a function literally
/// named `like`, so redefining it changes what the `LIKE` keyword itself does, app-wide on this
/// connection — this is also how `ILIKE` (rewritten to `LIKE` by the AST pass in `graph::query`)
/// ends up Unicode-case-insensitive without SQLite ever seeing the word "ILIKE".
///
/// ARG ORDER (the classic gotcha): SQLite invokes `like(pattern, string)` / `like(pattern,
/// string, escape)` for `string LIKE pattern [ESCAPE escape]` — arg0 is the pattern (the RHS of
/// `LIKE`), arg1 is the string being matched (the LHS), arg2 (if present) is the escape char. A
/// NULL pattern or string yields SQL NULL, per SQLite's own NULL-propagation rule for `LIKE`.
fn register_unicode_like(conn: &Connection) -> anyhow::Result<()> {
    conn.create_scalar_function(
        "like",
        -1, // variadic: called with 2 args for `LIKE`, 3 for `LIKE ... ESCAPE ...`
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| -> rusqlite::Result<Option<bool>> {
            if ctx.len() < 2 {
                return Err(rusqlite::Error::InvalidParameterCount(ctx.len(), 2));
            }
            let pattern: Option<String> = ctx.get(0)?;
            let text: Option<String> = ctx.get(1)?;
            let (Some(pattern), Some(text)) = (pattern, text) else {
                return Ok(None); // NULL in, NULL out
            };
            let escape_char = if ctx.len() >= 3 {
                let escape: Option<String> = ctx.get(2)?;
                escape.and_then(|s| s.chars().next())
            } else {
                None
            };
            Ok(Some(like_match(&pattern, &text, escape_char)))
        },
    )
    .context("register unicode-ci like()")?;
    Ok(())
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Provenance {
    pub source_path: String,
    pub range: Option<String>,
    pub file_sig: Option<FileSig>,
    pub origin: String, // "auto-structural" | "auto-lexical" | "agent" | "distil" | "curated"
    pub confidence: f32,
    pub created_at: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Node {
    pub id: String,
    pub node_type: String,
    pub label: String,
    pub aliases: Vec<String>,
    pub prov: Provenance,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub edge_type: String,
    pub prov: Provenance,
}

pub fn edge_key(from: &str, edge_type: &str, to: &str) -> String {
    format!("{from}\u{0}{edge_type}\u{0}{to}")
}

/// Normalize a label for deduplication: lowercase, trim, collapse runs of whitespace to a single space.
pub fn normalize_label(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Derived per-node attributes from the generalization pass (community id + centrality), stored in
/// the `node_meta` side table so they can be regenerated freely without touching `nodes`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NodeMeta {
    pub community: Option<i64>,
    pub pagerank: Option<f64>,
    pub degree: Option<i64>,
}

/// Authored (source-of-truth) validity interval for a node, stored in the `node_validity` side
/// table (1:1 with a node, by `node_id`). Unlike `node_meta`, this is NOT derived/regenerable —
/// it survives `generalize` and must be deleted explicitly whenever a node is deleted (no FK
/// cascade in this store).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NodeValidity {
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub valid_from_raw: Option<String>,
    pub valid_to_raw: Option<String>,
}

/// Count of nodes and edges removed by [`GraphStore::delete_agent_table_compile_layer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AgentLayerDeleteStats {
    pub nodes_removed: usize,
    pub edges_removed: usize,
}

/// How a [`GraphStore::resolve_ranked`] result was produced — and therefore whether its ORDER
/// carries information. `ExactLabel` results share one normalized label and are near-duplicates of
/// each other, emitted by SQLite with no `ORDER BY`; ranking them is reading meaning into a query
/// plan. `Ranked` results come from BM25 over the node index, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveKind {
    ExactLabel,
    Ranked,
}

pub struct GraphStore {
    conn: Mutex<Connection>,
    /// BM25 search view over node labels/aliases, for `resolve`'s fuzzy match. Derived from the
    /// node table and rebuilt lazily when it falls out of sync (see `resolve`).
    node_index: crate::graph::node_index::NodeIndex,
    /// The `.glossa` directory, kept for the on-disk PPR transition cache.
    gdir: std::path::PathBuf,
    /// Cached PPR transition (nodes+edges as a generic digraph). The in-memory copy is keyed by a
    /// CHEAP file signature — the (mtime, len) of `graph.sqlite` and its `-wal` — plus the `w_sim`
    /// bits (the matrix bakes in that weight), so a hot call is an O(1) stat + env read, not an
    /// O(nodes+edges) scan; the expensive content-signature scan runs only when the DB files or
    /// `w_sim` changed. The on-disk cache (`.glossa/ppr_transition.json`) is keyed by that content
    /// signature with `w_sim` folded in, so it survives the process and self-heals on a delete /
    /// in-place edit / re-index / `w_sim` change that a count would miss.
    ppr_transition: Mutex<PprTransitionCache>,
    /// Cached out-of-core CSR transition (the `mmap` engine). Keyed by the SAME cheap signature as
    /// `ppr_transition` — `(DB file signature, w_sim bits, w_spine bits)` — so a held instance (a
    /// shared `GraphHandle`) serves `csr()` in O(1) on the hot path: a file stat + weight read, not
    /// an O(nodes+edges) content-signature scan. The expensive content signature (which keys the
    /// on-disk `.csr`) is computed only on a cheap-key miss. Held as an `Arc` so a `GraphHandle` swap
    /// hands readers a stable snapshot. Empty until the first `csr()` under `engine = mmap`; stays
    /// empty forever under `in_memory` (that path returns early and never touches it).
    csr: Mutex<CsrCache>,
    /// Serializes the open-or-build of the CSR in [`csr()`](Self::csr) (double-checked against `csr`),
    /// so concurrent readers that miss the cache after the same corpus edit build the mmap files once
    /// instead of racing on the writes. Distinct from `csr` (which only guards the cache SLOT) and
    /// from any server-level handle lock. Contended only across a rebuild; the cache-hit path never
    /// takes it. In-process only — cross-process builds need a file lock (pre-flip hardening).
    csr_build: Mutex<()>,
}

/// Cache slot for the out-of-core CSR transition: `((DB file signature, w_sim bits, w_spine bits),
/// csr)` — the SAME cheap key as [`PprTransitionCache`], so `csr()` has an O(1) hot path. A named
/// alias so the field type stays clippy-clean (`type_complexity`).
type CsrCache = Option<(
    (DbFileSig, u32, u32),
    std::sync::Arc<crate::graph::csr::CsrTransition>,
)>;

/// Cache slot for the PPR transition matrix: `((DB file signature, w_sim bits, w_spine bits),
/// matrix)`. A named alias so the field type stays readable and clippy-clean (`type_complexity`) —
/// see `GraphStore::ppr_transition`. Both weight bits are in the key so a change to either
/// `w_sim`/`w_spine` (env or ontology) is an in-memory cache miss, matching `ppr::cache_sig`.
type PprTransitionCache = Option<(
    (DbFileSig, u32, u32),
    std::sync::Arc<crate::graph::ppr::Transition>,
)>;

/// Cheap freshness signature of the graph DB: (mtime_nanos, len) of `graph.sqlite` and its `-wal`
/// sidecar. Any commit changes the `-wal` (or the main file on checkpoint), so this catches writes
/// without reading a single row.
type DbFileSig = (u128, u64, u128, u64);

impl GraphStore {
    /// Is there a graph here already? `open` creates one — the directory, the sqlite file and the
    /// whole schema — so a read-only caller that only wants to report a count asks this first
    /// rather than bringing a graph into existence by looking at it.
    pub fn exists(dir: &Path) -> bool {
        dir.join(".glossa").join("graph.sqlite").is_file()
    }

    pub fn open(dir: &Path) -> anyhow::Result<GraphStore> {
        let gdir = dir.join(".glossa");
        std::fs::create_dir_all(&gdir).with_context(|| format!("create {gdir:?}"))?;
        let conn = Connection::open(gdir.join("graph.sqlite")).context("open sqlite")?;
        // Once per connection (not per-query, unlike the authorizer above) — overrides SQLite's
        // built-in ASCII-only-case-insensitive `like()` so `LIKE`/`ILIKE`-as-`LIKE` match
        // Cyrillic (and any other Unicode script) regardless of case.
        register_unicode_like(&conn)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS nodes (
               id TEXT PRIMARY KEY, node_type TEXT NOT NULL, label TEXT NOT NULL,
               aliases TEXT NOT NULL, source_path TEXT NOT NULL, range TEXT,
               file_sig TEXT, origin TEXT NOT NULL, confidence REAL NOT NULL, created_at INTEGER NOT NULL,
               label_norm TEXT NOT NULL DEFAULT '');
             CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
             CREATE INDEX IF NOT EXISTS idx_nodes_label_norm ON nodes(label_norm);
             CREATE TABLE IF NOT EXISTS edges (
               efrom TEXT NOT NULL, eto TEXT NOT NULL, edge_type TEXT NOT NULL,
               source_path TEXT NOT NULL, range TEXT, file_sig TEXT, origin TEXT NOT NULL,
               confidence REAL NOT NULL, created_at INTEGER NOT NULL,
               PRIMARY KEY (efrom, edge_type, eto));
             CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(efrom);
             CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(eto);
             CREATE TABLE IF NOT EXISTS node_meta (
               id TEXT PRIMARY KEY, community INTEGER, pagerank REAL, degree INTEGER);
             CREATE TABLE IF NOT EXISTS node_validity (
               node_id        TEXT PRIMARY KEY,
               valid_from     TEXT,
               valid_to       TEXT,
               valid_from_raw TEXT,
               valid_to_raw   TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_node_validity_from ON node_validity(valid_from);
             CREATE INDEX IF NOT EXISTS idx_node_validity_to   ON node_validity(valid_to);
             CREATE VIEW IF NOT EXISTS edges_labeled AS
               SELECT e.efrom AS efrom, e.eto AS eto, e.edge_type AS edge_type,
                      nf.label AS src_label, nt.label AS dst_label
               FROM edges e
               JOIN nodes nf ON nf.id = e.efrom
               JOIN nodes nt ON nt.id = e.eto;",
        )
        .context("init schema")?;
        let node_index =
            crate::graph::node_index::NodeIndex::open_or_create(dir).context("open node index")?;
        Ok(GraphStore {
            conn: Mutex::new(conn),
            node_index,
            gdir,
            ppr_transition: Mutex::new(None),
            csr: Mutex::new(None),
            csr_build: Mutex::new(()),
        })
    }

    /// The PPR transition for the current graph, keyed by a content signature. Served from the
    /// in-memory cache when the signature matches, else loaded from `.glossa/ppr_transition.json`
    /// when the persisted signature matches (survives the process), else built and persisted. The
    /// signature covers node ids + edge endpoints, so a delete / in-place edit / re-index — anything
    /// that changes the graph topology — forces a rebuild, unlike a count-only key.
    /// The graph's `.glossa` directory, rooted at the state base `GraphStore::open` was called with
    /// (not necessarily the corpus root). PPR reads it to resolve `[retrieval].sim_weight` from the
    /// sibling `ontology.toml` (`gdir.parent()/.glossa/ontology.toml`, i.e. `<state_base>/.glossa/ontology.toml`).
    pub(crate) fn gdir(&self) -> &std::path::Path {
        &self.gdir
    }

    pub fn ppr_transition(&self) -> anyhow::Result<std::sync::Arc<crate::graph::ppr::Transition>> {
        // Hot path: a cheap file stat + resolved-weight read. The persisted matrix bakes in `w_sim`
        // (edge weights are tier-scaled by it), so the key is (DB file signature, w_sim) — if neither
        // the DB files nor the resolved weight (env `GLOSSA_PPR_SIM_WEIGHT` > `[retrieval].sim_weight`
        // in ontology.toml > default) changed, the in-memory transition is still valid.
        let w_sim = crate::graph::ppr::sim_weight(&self.gdir);
        let w_spine = crate::graph::ppr::spine_weight(&self.gdir);
        let key = (self.db_filesig(), w_sim.to_bits(), w_spine.to_bits());
        if let Some((k, t)) = self
            .ppr_transition
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if *k == key {
                return Ok(t.clone());
            }
        }
        // Cold, or the DB / w_sim / w_spine changed: now the O(nodes+edges) content signature is worth
        // it, to validate the on-disk cache (which survives across processes, where mtime isn't
        // comparable). Fold both weights into it so a cache built at one pair is a miss at another.
        let csig = {
            let c = self.conn();
            crate::graph::ppr::cache_sig(Self::transition_sig(&c)?, w_sim, w_spine)
        };
        let arc = if let Some(t) = self.load_ppr_transition(csig) {
            std::sync::Arc::new(t)
        } else {
            let built = std::sync::Arc::new(crate::graph::ppr::build_transition(self)?);
            let _ = self.save_ppr_transition(csig, &built); // best-effort; a failed write just re-builds
            built
        };
        *self
            .ppr_transition
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((key, arc.clone()));
        Ok(arc)
    }

    /// The out-of-core CSR transition for the current graph — the sole PPR retrieval structure.
    /// Keyed by the same content signature as [`ppr_transition`](Self::ppr_transition): served from
    /// the in-memory `Arc` cache on a sig hit; else `mmap`'d from `.glossa/ppr_transition.<sig>.csr`
    /// when its stamped sig matches; else built once from the in-memory `Transition` (a one-time
    /// O(N+E) pass), then mmap'd. Load is O(1) — the OS pages in only the rows a query touches — so
    /// RSS is independent of corpus size.
    pub fn csr(&self) -> anyhow::Result<std::sync::Arc<crate::graph::csr::CsrTransition>> {
        use crate::graph::csr::CsrTransition;
        // Hot path: the same cheap key as `ppr_transition` — if neither the DB files nor the resolved
        // weights changed, the mmap'd CSR is still valid without an O(nodes+edges) scan.
        let w_sim = crate::graph::ppr::sim_weight(&self.gdir);
        let w_spine = crate::graph::ppr::spine_weight(&self.gdir);
        let key = (self.db_filesig(), w_sim.to_bits(), w_spine.to_bits());
        if let Some((k, c)) = self.csr.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if *k == key {
                return Ok(c.clone());
            }
        }
        // Miss: serialize the open-or-BUILD below so two concurrent readers that both miss right after
        // the same corpus edit don't both build. This mutex covers THIS process's threads; the
        // cross-PROCESS tier is `build_csr_locked`'s advisory file lock. Lock ordering is `csr_build`
        // -> (briefly) `csr` / `conn` -> build-lock, and nothing acquires those before `csr_build`,
        // so no cycle.
        let _build = self.csr_build.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check under the build lock: another thread may have just built for this exact key.
        if let Some((k, c)) = self.csr.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if *k == key {
                return Ok(c.clone());
            }
        }
        // Cold, or the DB / weights changed: now the content signature (which keys the on-disk `.csr`)
        // is worth computing. Open the on-disk CSR if its stamped sig matches (survives the process),
        // else build it from the in-memory transition (which itself loads-or-builds + persists the
        // JSON), then open.
        let csig = {
            let c = self.conn();
            crate::graph::ppr::cache_sig(Self::transition_sig(&c)?, w_sim, w_spine)
        };
        let csr = match CsrTransition::open(&self.gdir, csig)? {
            Some(c) => c,
            None => self.build_csr_locked(csig)?,
        };
        let arc = std::sync::Arc::new(csr);
        *self.csr.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, arc.clone()));
        Ok(arc)
    }

    /// Build (or adopt a just-published) CSR for `csig` under a CROSS-PROCESS advisory lock, so
    /// multiple processes on the same corpus (server + CLI, or several editor instances) don't each
    /// run the O(N+E) build or race on the part files. Blocks until it wins the lock, then re-checks
    /// on-disk first — a peer may have published while we waited. Best-effort locking: if the lock
    /// file can't be opened we degrade to a lockless build, which is still correct (per-process temp
    /// names + atomic rename + deterministic output make a concurrent build safe, just wasteful).
    /// The in-process `csr_build` mutex (held by the caller) already serializes THIS process's
    /// threads; this adds the cross-process tier.
    fn build_csr_locked(&self, csig: u64) -> anyhow::Result<crate::graph::csr::CsrTransition> {
        use crate::graph::csr::CsrTransition;
        use fs4::FileExt;
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(self.gdir.join("ppr_transition.build.lock"))
            .ok();
        // Try to win the advisory lock; if a peer process holds it (building the same sig), poll —
        // waiting for them to publish rather than duplicate the O(N+E) build. Bounded (~10s) so a
        // dead lock-holder never wedges us: on timeout we build anyway, which is still correct
        // (per-process temp names + atomic rename + deterministic output make a concurrent build safe).
        let mut holding = false;
        if let Some(f) = &lock_file {
            for _ in 0..50 {
                if f.try_lock().is_ok() {
                    holding = true;
                    break;
                }
                if CsrTransition::open(&self.gdir, csig)?.is_some() {
                    break; // a peer already published for this sig — adopt it, no build needed
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
        let result = (|| -> anyhow::Result<CsrTransition> {
            // Re-check on disk: a peer may have published while we waited for (or won) the lock.
            if let Some(c) = CsrTransition::open(&self.gdir, csig)? {
                return Ok(c);
            }
            let t = self.ppr_transition()?;
            CsrTransition::build(t.ids(), t.adj(), &self.gdir, csig)?;
            CsrTransition::open(&self.gdir, csig)?.context("CSR missing immediately after build")
        })();
        if holding {
            if let Some(f) = &lock_file {
                let _ = FileExt::unlock(f);
            }
        }
        result
    }

    /// (mtime_nanos, len) of `graph.sqlite` and its `-wal` sidecar; missing files read as (0, 0).
    fn db_filesig(&self) -> DbFileSig {
        let stat = |p: std::path::PathBuf| -> (u128, u64) {
            std::fs::metadata(&p)
                .ok()
                .map(|m| {
                    let mt = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    (mt, m.len())
                })
                .unwrap_or((0, 0))
        };
        let (mm, ml) = stat(self.gdir.join("graph.sqlite"));
        let (wm, wl) = stat(self.gdir.join("graph.sqlite-wal"));
        (mm, ml, wm, wl)
    }

    /// A content fingerprint of the graph's TOPOLOGY — a hash of every node `id` (id order) and
    /// every edge `(efrom, eto)` (endpoint order). Changes on any add, delete, endpoint rewrite, or
    /// re-index, so it catches drift a raw count misses. Deterministic (`DefaultHasher` has fixed
    /// keys), so it is comparable across process runs and can be persisted beside the cache. Node
    /// labels/types are deliberately excluded — the walk is ontology-blind, so relabeling a node
    /// without changing the topology does not require a rebuild.
    fn transition_sig(c: &rusqlite::Connection) -> anyhow::Result<u64> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut ns = c.prepare("SELECT id FROM nodes ORDER BY id")?;
        let mut nrows = ns.query([])?;
        while let Some(r) = nrows.next()? {
            let id: String = r.get(0)?;
            id.hash(&mut h);
        }
        0u8.hash(&mut h); // separator so a node id can't collide with an edge endpoint
        let mut es = c.prepare("SELECT efrom, eto FROM edges ORDER BY efrom, eto")?;
        let mut erows = es.query([])?;
        while let Some(r) = erows.next()? {
            let f: String = r.get(0)?;
            let t: String = r.get(1)?;
            f.hash(&mut h);
            t.hash(&mut h);
        }
        Ok(h.finish())
    }

    fn ppr_cache_path(&self) -> std::path::PathBuf {
        self.gdir.join("ppr_transition.json")
    }

    /// Load the persisted transition, but ONLY if it is both the current cache-shape `version` and
    /// the current content `sig`. A missing/mismatched `version` (old binary's cache, or the bogus
    /// probe in tests) or a weighted-shape parse failure returns `None` so the caller rebuilds —
    /// never silently misparsed into garbage weights.
    fn load_ppr_transition(&self, sig: u64) -> Option<crate::graph::ppr::Transition> {
        let bytes = std::fs::read(self.ppr_cache_path()).ok()?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let version = v.get("version").and_then(|x| x.as_u64())?;
        if version != crate::graph::ppr::TRANSITION_CACHE_VERSION as u64 {
            return None; // shape changed since this cache was written — rebuild
        }
        if v.get("sig")?.as_u64()? != sig {
            return None; // stale content — a rebuild will overwrite it
        }
        let ids: Vec<String> = serde_json::from_value(v.get("ids")?.clone()).ok()?;
        let adj: Vec<Vec<(usize, f32)>> = serde_json::from_value(v.get("adj")?.clone()).ok()?;
        Some(crate::graph::ppr::Transition::from_parts(ids, adj))
    }

    fn save_ppr_transition(
        &self,
        sig: u64,
        t: &crate::graph::ppr::Transition,
    ) -> anyhow::Result<()> {
        let v = serde_json::json!({
            "version": crate::graph::ppr::TRANSITION_CACHE_VERSION,
            "sig": sig,
            "ids": t.ids(),
            "adj": t.adj(),
        });
        std::fs::write(self.ppr_cache_path(), serde_json::to_vec(&v)?)?;
        Ok(())
    }

    // ── private helpers: take &Connection (no Mutex locking) ─────────────────

    fn row_to_node(row: &rusqlite::Row<'_>) -> rusqlite::Result<Node> {
        let aliases_json: String = row.get(3)?;
        let file_sig_json: Option<String> = row.get(6)?;
        let confidence: f64 = row.get(8)?;
        let created_at: i64 = row.get(9)?;
        let aliases: Vec<String> = serde_json::from_str(&aliases_json).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, Box::new(e))
        })?;
        let file_sig: Option<FileSig> = file_sig_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    6,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
        Ok(Node {
            id: row.get(0)?,
            node_type: row.get(1)?,
            label: row.get(2)?,
            aliases,
            prov: Provenance {
                source_path: row.get(4)?,
                range: row.get(5)?,
                file_sig,
                origin: row.get(7)?,
                confidence: confidence as f32,
                created_at: created_at as u64,
            },
        })
    }

    fn row_to_edge(row: &rusqlite::Row<'_>) -> rusqlite::Result<Edge> {
        let file_sig_json: Option<String> = row.get(5)?;
        let confidence: f64 = row.get(7)?;
        let created_at: i64 = row.get(8)?;
        let file_sig: Option<FileSig> = file_sig_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    5,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
        Ok(Edge {
            from: row.get(0)?,
            to: row.get(1)?,
            edge_type: row.get(2)?,
            prov: Provenance {
                source_path: row.get(3)?,
                range: row.get(4)?,
                file_sig,
                origin: row.get(6)?,
                confidence: confidence as f32,
                created_at: created_at as u64,
            },
        })
    }

    pub(crate) fn put_node_c(c: &Connection, node: &Node) -> anyhow::Result<()> {
        let aliases_json = serde_json::to_string(&node.aliases).context("ser aliases")?;
        let file_sig_json = node
            .prov
            .file_sig
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .context("ser file_sig")?;
        c.execute(
            "INSERT OR REPLACE INTO nodes \
             (id, node_type, label, aliases, source_path, range, file_sig, origin, confidence, created_at, label_norm) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            rusqlite::params![
                node.id,
                node.node_type,
                node.label,
                aliases_json,
                node.prov.source_path,
                node.prov.range,
                file_sig_json,
                node.prov.origin,
                node.prov.confidence as f64,
                node.prov.created_at as i64,
                normalize_label(&node.label),
            ],
        )
        .context("insert node")?;
        Ok(())
    }

    fn get_node_c(c: &Connection, id: &str) -> anyhow::Result<Option<Node>> {
        let mut stmt = c
            .prepare(
                "SELECT id, node_type, label, aliases, source_path, range, file_sig, origin, \
                 confidence, created_at FROM nodes WHERE id = ?1",
            )
            .context("prepare get_node")?;
        match stmt.query_row(rusqlite::params![id], Self::row_to_node) {
            Ok(n) => Ok(Some(n)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub(crate) fn put_edge_c(c: &Connection, edge: &Edge) -> anyhow::Result<()> {
        let file_sig_json = edge
            .prov
            .file_sig
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .context("ser edge file_sig")?;
        c.execute(
            "INSERT OR REPLACE INTO edges \
             (efrom, eto, edge_type, source_path, range, file_sig, origin, confidence, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                edge.from,
                edge.to,
                edge.edge_type,
                edge.prov.source_path,
                edge.prov.range,
                file_sig_json,
                edge.prov.origin,
                edge.prov.confidence as f64,
                edge.prov.created_at as i64,
            ],
        )
        .context("insert edge")?;
        Ok(())
    }

    fn all_nodes_c(c: &Connection) -> anyhow::Result<Vec<Node>> {
        // `ORDER BY id` makes row order deterministic across runs. The node-index rebuild
        // (`ensure_node_index_fresh`) assigns tantivy DocIds in exactly this iteration order, and
        // `TopDocs::order_by_score()` breaks a BM25 score tie by DocId — so an unordered SQLite scan
        // let two labels that tie on quantized fieldnorm flip their top-hit rank run to run (the
        // Windows-only `assignment_resolves_paraphrased_field_name` node-index flake). A stable id
        // order pins DocId assignment; the resolve ranking also tie-breaks on id (see `NodeIndex::search`).
        let mut stmt = c
            .prepare(
                "SELECT id, node_type, label, aliases, source_path, range, file_sig, origin, \
                 confidence, created_at FROM nodes ORDER BY id",
            )
            .context("prepare all_nodes")?;
        let rows = stmt
            .query_map([], Self::row_to_node)
            .context("query all_nodes")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.context("read node row")?);
        }
        Ok(out)
    }

    fn outgoing_c(c: &Connection, from: &str) -> anyhow::Result<Vec<Edge>> {
        let mut stmt = c
            .prepare(
                "SELECT efrom, eto, edge_type, source_path, range, file_sig, origin, \
                 confidence, created_at FROM edges WHERE efrom = ?1",
            )
            .context("prepare outgoing")?;
        let rows = stmt
            .query_map(rusqlite::params![from], Self::row_to_edge)
            .context("query outgoing")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.context("read edge row")?);
        }
        Ok(out)
    }

    /// All node ids whose normalized label equals `norm` — served by `idx_nodes_label_norm`
    /// (indexed exact lookup, O(log N)), used by the exact paths of `resolve`/`find_by_label*`.
    fn ids_by_label_norm_c(c: &Connection, norm: &str) -> anyhow::Result<Vec<String>> {
        let mut stmt = c
            .prepare("SELECT id FROM nodes WHERE label_norm = ?1")
            .context("prepare ids_by_label_norm")?;
        let rows = stmt
            .query_map(rusqlite::params![norm], |r| r.get::<_, String>(0))
            .context("query ids_by_label_norm")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.context("read id row")?);
        }
        Ok(out)
    }

    // ── public API ────────────────────────────────────────────────────────────

    /// Locks the sqlite connection, recovering from mutex poisoning.
    ///
    /// A tool handler can panic while holding this guard, and Spec C's dispatch panic barrier
    /// (`mcp::call_tool`'s `catch_unwind`) deliberately keeps the process alive. With a plain
    /// `.lock().unwrap()` that panic POISONS the `std::sync::Mutex`, and because the server caches
    /// its [`GraphHandle`](crate::graph::handle::GraphHandle) in an `ArcSwapOption` that is never
    /// rebuilt on error, EVERY subsequent graph call would fail for the life of the process — the
    /// exact availability outage the panic barrier exists to prevent. The connection itself stays
    /// structurally valid: sqlite state is transaction-scoped and a panic mid-write is rolled back
    /// on the next use, so recovering the guard via `into_inner()` is safe.
    #[inline]
    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn put_node(&self, node: &Node) -> anyhow::Result<()> {
        let c = self.conn();
        Self::put_node_c(&c, node)
    }

    pub fn get_node(&self, id: &str) -> anyhow::Result<Option<Node>> {
        let c = self.conn();
        Self::get_node_c(&c, id)
    }

    pub fn put_edge(&self, edge: &Edge) -> anyhow::Result<()> {
        let c = self.conn();
        Self::put_edge_c(&c, edge)
    }

    /// Run `f` with this store's connection, releasing the guard when it returns.
    ///
    /// `conn()` is private and hands out a `MutexGuard` over a NON-REENTRANT mutex, which is why
    /// every write has a `_c` form over `&Connection`: a function that takes `&GraphStore` and calls
    /// another that does the same deadlocks the moment one of them is invoked inside a transaction.
    /// This is the one-call bridge for the outer form, so each write has exactly one body.
    pub(crate) fn with_conn<R>(&self, f: impl FnOnce(&Connection) -> R) -> R {
        f(&self.conn())
    }

    /// Drop a document's auto-* rows and rebuild them in ONE transaction.
    ///
    /// `delete_auto_by_source` is three bare autocommit DELETEs, and the rebuild used to follow them
    /// unwrapped, so between the two the document had no structural rows — on every routine
    /// reindex, nothing cancelled. A reader on another connection saw the gap; a crash inside it
    /// left the document with no graph until something moved the file again.
    ///
    /// `build` gets the transaction's `&Connection`, so it must use the `_c` write forms
    /// (`graph::build::*_c`). Handing it `&GraphStore` instead would deadlock on the guard this
    /// call already holds.
    pub fn rebuild_document_in_txn(
        &self,
        doc_key: &str,
        build: impl FnOnce(&Connection) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let c = self.conn();
        let txn = c
            .unchecked_transaction()
            .context("begin document rebuild txn")?;
        Self::delete_auto_by_source_c(&txn, doc_key)?;
        build(&txn)?;
        txn.commit().context("commit document rebuild")
    }

    pub fn node_count(&self) -> anyhow::Result<u64> {
        let c = self.conn();
        let n: i64 = c
            .query_row("SELECT COUNT(*) FROM nodes", [], |r| r.get(0))
            .context("node_count")?;
        Ok(n as u64)
    }

    pub fn edge_count(&self) -> anyhow::Result<u64> {
        let c = self.conn();
        let n: i64 = c
            .query_row("SELECT COUNT(*) FROM edges", [], |r| r.get(0))
            .context("edge_count")?;
        Ok(n as u64)
    }

    /// Among `candidates`, the node with the earliest authored `valid_from` — a deterministic
    /// "when-first" judgment done by the graph instead of a weak reader. `valid_from` is stored
    /// normalized to a fixed-width ISO instant, so `ORDER BY valid_from` is chronological.
    /// Candidates without an authored `valid_from` are ignored; `None` when none has one (or the
    /// set is empty). The symmetric latest-of is `ORDER BY ... DESC`.
    pub fn earliest_by_valid_from(&self, candidates: &[String]) -> anyhow::Result<Option<String>> {
        if candidates.is_empty() {
            return Ok(None);
        }
        let c = self.conn();
        let placeholders = std::iter::repeat_n("?", candidates.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT node_id FROM node_validity \
             WHERE node_id IN ({placeholders}) AND valid_from IS NOT NULL \
             ORDER BY valid_from ASC LIMIT 1"
        );
        let got: Option<String> = c
            .query_row(&sql, rusqlite::params_from_iter(candidates.iter()), |r| {
                r.get(0)
            })
            .optional()
            .context("earliest_by_valid_from")?;
        Ok(got)
    }

    /// Run a read-only `SELECT` and return up to `max_rows` rows, each a `Vec<String>` of column
    /// values (NULL → empty string, numbers via `to_string`). The caller is responsible for having
    /// gated `sql` as read-only before calling — this method does not gate. The row cap is enforced
    /// deterministically by wrapping `sql` as a subquery, not by truncating the fetched result.
    pub fn run_select(&self, sql: &str, max_rows: usize) -> anyhow::Result<Vec<Vec<String>>> {
        let c = self.conn();
        let _authz = QueryAuthzGuard::install(&c)?;
        let wrapped = format!("SELECT * FROM ({sql}) LIMIT {max_rows}");
        let mut stmt = c.prepare(&wrapped).context("prepare run_select")?;
        let col_count = stmt.column_count();
        let rows = stmt
            .query_map([], |row| {
                let mut out = Vec::with_capacity(col_count);
                for i in 0..col_count {
                    let v: rusqlite::types::Value = row.get(i)?;
                    out.push(match v {
                        rusqlite::types::Value::Null => String::new(),
                        rusqlite::types::Value::Integer(n) => n.to_string(),
                        rusqlite::types::Value::Real(f) => f.to_string(),
                        rusqlite::types::Value::Text(s) => s,
                        rusqlite::types::Value::Blob(_) => "<blob>".to_string(),
                    });
                }
                Ok(out)
            })
            .context("query run_select")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Distinct `edge_type` values currently used in the graph — the real relation vocabulary
    /// that fuzzy relation matching resolves against.
    pub fn edge_type_vocab(&self) -> anyhow::Result<Vec<String>> {
        let rows = self.run_select("SELECT DISTINCT edge_type FROM edges", 200)?;
        Ok(rows
            .into_iter()
            .filter_map(|r| r.into_iter().next())
            .collect())
    }

    /// Whether at least one row of `edges_labeled` matches all of the given constraints
    /// (each `None` constraint is unconstrained/matches anything). `src_like`/`dst_like` are
    /// SQL `LIKE` patterns (e.g. `%Riverton%`) matched against the joined endpoint labels;
    /// `edge_type` is matched exactly. Used to check whether a candidate (src, relation, dst)
    /// assignment is actually backed by a real edge, not just lexically plausible.
    pub fn edge_exists_like(
        &self,
        src_like: Option<&str>,
        edge_type: Option<&str>,
        dst_like: Option<&str>,
    ) -> anyhow::Result<bool> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT 1 FROM edges_labeled \
                 WHERE (?1 IS NULL OR src_label LIKE ?1) \
                 AND (?2 IS NULL OR edge_type = ?2) \
                 AND (?3 IS NULL OR dst_label LIKE ?3) \
                 LIMIT 1",
            )
            .context("prepare edge_exists_like")?;
        let exists = stmt
            .query_row(rusqlite::params![src_like, edge_type, dst_like], |_| Ok(()))
            .optional()
            .context("query edge_exists_like")?
            .is_some();
        Ok(exists)
    }

    /// Column names for `sql`, in order. The caller is responsible for having gated `sql` as
    /// read-only before calling — this method does not gate.
    pub fn select_columns(&self, sql: &str) -> anyhow::Result<Vec<String>> {
        let c = self.conn();
        let _authz = QueryAuthzGuard::install(&c)?;
        let stmt = c.prepare(sql).context("prepare select_columns")?;
        Ok(stmt.column_names().into_iter().map(String::from).collect())
    }

    pub fn delete_by_source(&self, source_path: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        // Cascade first: drop edges that REFERENCE nodes from this source (regardless of the edge's
        // own source_path) so none is left dangling at a deleted node — same as delete_by_type.
        c.execute(
            "DELETE FROM edges WHERE efrom IN (SELECT id FROM nodes WHERE source_path = ?1) \
             OR eto IN (SELECT id FROM nodes WHERE source_path = ?1)",
            rusqlite::params![source_path],
        )
        .context("delete edges referencing source nodes")?;
        let ref_edges = c.changes() as usize;
        // node_validity is authored, source-of-truth data with no FK cascade — clean it up
        // while the node ids from this source are still resolvable, before the nodes go away.
        c.execute(
            "DELETE FROM node_validity WHERE node_id IN (SELECT id FROM nodes WHERE source_path = ?1)",
            rusqlite::params![source_path],
        )
        .context("delete node_validity by source")?;
        c.execute(
            "DELETE FROM nodes WHERE source_path = ?1",
            rusqlite::params![source_path],
        )
        .context("delete nodes by source")?;
        let nodes_deleted = c.changes() as usize;
        c.execute(
            "DELETE FROM edges WHERE source_path = ?1",
            rusqlite::params![source_path],
        )
        .context("delete edges by source")?;
        let edges_deleted = c.changes() as usize;
        Ok(nodes_deleted + ref_edges + edges_deleted)
    }

    /// Remove prior table-compile output for one document:
    /// - agent edges whose `edge_type` is in `edge_types` (only relations the compiler writes);
    /// - agent nodes whose `node_type` is in `node_types` (including Field — the compiler
    ///   recreates them on upsert; ids are deterministic from type+label).
    ///
    /// Edges the compiler does not write (e.g. `MENTIONS`) are never deleted, even when they
    /// touch a node being replaced. After Field is re-upserted under the same id they stay valid.
    /// Structural/index nodes are untouched. Scoped to `origin = 'agent'` ON PURPOSE: this is the
    /// constraint-table compiler's own re-write layer (`node_type`/`edge_type` restricted to the
    /// compiler's own Field/Enum/constraint-relation types), which `kbx distil` never writes —
    /// distil writes ontology reasoning types, an unrelated layer. Do not widen this to `distil`;
    /// the general doc-drop/re-extract paths (`delete_by_source`,
    /// `eval::build::incremental::drop_doc_nodes`) are already origin-agnostic and handle distil
    /// nodes correctly without this predicate's help.
    pub fn delete_agent_table_compile_layer(
        &self,
        doc: &str,
        edge_types: &[String],
        node_types: &[String],
    ) -> anyhow::Result<AgentLayerDeleteStats> {
        if edge_types.is_empty() && node_types.is_empty() {
            return Ok(AgentLayerDeleteStats::default());
        }
        let c = self.conn();
        let mut edges_removed = 0usize;

        if !edge_types.is_empty() {
            let in_list: String = (0..edge_types.len())
                .map(|i| format!("?{}", i + 2))
                .collect::<Vec<_>>()
                .join(", ");
            let mut params: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
            params.push(Box::new(doc.to_string()));
            for t in edge_types {
                params.push(Box::new(t.clone()));
            }
            c.execute(
                &format!(
                    "DELETE FROM edges WHERE source_path = ?1 AND origin = 'agent' \
                     AND edge_type IN ({in_list})"
                ),
                rusqlite::params_from_iter(params.iter().map(|p| p.as_ref())),
            )
            .context("delete table-compile edges by type")?;
            edges_removed += c.changes() as usize;
        }

        let mut nodes_removed = 0usize;
        if !node_types.is_empty() {
            let in_list: String = (0..node_types.len())
                .map(|i| format!("?{}", i + 2))
                .collect::<Vec<_>>()
                .join(", ");
            let mut params: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
            params.push(Box::new(doc.to_string()));
            for t in node_types {
                params.push(Box::new(t.clone()));
            }
            // node_validity is authored, source-of-truth data with no FK cascade — clean it up
            // with the exact same predicate, while the node ids are still resolvable, before the
            // nodes go away. These agent/table-compile nodes are exactly the category that can
            // carry authored validity.
            c.execute(
                &format!(
                    "DELETE FROM node_validity WHERE node_id IN \
                     (SELECT id FROM nodes WHERE source_path = ?1 AND origin = 'agent' \
                      AND node_type IN ({in_list}))"
                ),
                rusqlite::params_from_iter(params.iter().map(|p| p.as_ref())),
            )
            .context("delete node_validity for table-compile nodes")?;
            // Do not cascade-delete non-compiler edges (MENTIONS, …) off these nodes.
            c.execute(
                &format!(
                    "DELETE FROM nodes WHERE source_path = ?1 AND origin = 'agent' \
                     AND node_type IN ({in_list})"
                ),
                rusqlite::params_from_iter(params.iter().map(|p| p.as_ref())),
            )
            .context("delete table-compile nodes")?;
            nodes_removed = c.changes() as usize;
        }

        Ok(AgentLayerDeleteStats {
            nodes_removed,
            edges_removed,
        })
    }

    /// Delete only the layer the document walk rebuilds, preserving the agent/curated reasoning
    /// graph. Used by `index_dir` on `--force` and on a schema migration so a reindex rebuilds the
    /// structure from documents without destroying hand/agent-built knowledge. Returns count removed.
    ///
    /// The predicate names `auto-structural` exactly rather than matching `auto-%`. The generalize
    /// pass stamps its derived edges `auto-generalized` so that a reindex does not fight it
    /// (`generalize/apply.rs:4-6`) — and `LIKE 'auto-%'` matched those too, so every `--force` and
    /// every schema migration silently erased the layer it promised to leave alone.
    /// `auto-structural` is the only `auto-*` origin the walk writes (`graph/build.rs:22,40,55`);
    /// `auto-lexical` appears in the taxonomy comment above `Provenance` and has no producer.
    pub fn delete_auto(&self) -> anyhow::Result<usize> {
        let c = self.conn();
        // auto-* nodes never carry authored validity today, but clean up defensively so every
        // node-delete path is covered — no FK cascade in this store, and this stays correct if
        // that assumption ever changes.
        c.execute(
            "DELETE FROM node_validity WHERE node_id IN \
             (SELECT id FROM nodes WHERE origin = 'auto-structural')",
            [],
        )
        .context("delete node_validity for auto nodes")?;
        c.execute("DELETE FROM nodes WHERE origin = 'auto-structural'", [])
            .context("delete auto nodes")?;
        let nodes_deleted = c.changes() as usize;
        c.execute("DELETE FROM edges WHERE origin = 'auto-structural'", [])
            .context("delete auto edges")?;
        let edges_deleted = c.changes() as usize;
        Ok(nodes_deleted + edges_deleted)
    }

    /// Like `delete_by_source`, but only the `auto-*` layer for that path — agent/curated nodes and
    /// edges referencing the same document are preserved. Used by incremental indexing of a
    /// changed/removed file.
    pub fn delete_auto_by_source(&self, source_path: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        Self::delete_auto_by_source_c(&c, source_path)
    }

    /// [`GraphStore::delete_auto_by_source`] over a borrowed connection, so it can run inside the
    /// transaction [`GraphStore::rebuild_document_in_txn`] opens.
    pub(crate) fn delete_auto_by_source_c(
        c: &Connection,
        source_path: &str,
    ) -> anyhow::Result<usize> {
        // auto-* nodes never carry authored validity today, but clean up defensively so every
        // node-delete path is covered — no FK cascade in this store, and this stays correct if
        // that assumption ever changes.
        c.execute(
            "DELETE FROM node_validity WHERE node_id IN \
             (SELECT id FROM nodes WHERE source_path = ?1 AND origin LIKE 'auto-%')",
            rusqlite::params![source_path],
        )
        .context("delete node_validity for auto nodes by source")?;
        c.execute(
            "DELETE FROM nodes WHERE source_path = ?1 AND origin LIKE 'auto-%'",
            rusqlite::params![source_path],
        )
        .context("delete auto nodes by source")?;
        let nodes_deleted = c.changes() as usize;
        c.execute(
            "DELETE FROM edges WHERE source_path = ?1 AND origin LIKE 'auto-%'",
            rusqlite::params![source_path],
        )
        .context("delete auto edges by source")?;
        let edges_deleted = c.changes() as usize;
        Ok(nodes_deleted + edges_deleted)
    }

    /// Remove auto edges pointing AT `target` (incoming). Mirror of `delete_auto_by_source` for the
    /// `eto` endpoint. Edges only — auto NODES are keyed by `source_path`, not a target, so a doc's
    /// deletion cleans its own nodes via `delete_auto_by_source`; this cleans inbound REFERENCES that
    /// other docs authored, so no dangling edge points at a removed node.
    pub fn delete_auto_by_target(&self, target: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "DELETE FROM edges WHERE eto = ?1 AND origin LIKE 'auto-%'",
            rusqlite::params![target],
        )
        .context("delete auto edges by target")?;
        Ok(c.changes() as usize)
    }

    /// Delete every node of `node_type` plus all edges touching those nodes. Returns count removed.
    pub fn delete_by_type(&self, node_type: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "DELETE FROM edges WHERE efrom IN (SELECT id FROM nodes WHERE node_type = ?1) \
             OR eto IN (SELECT id FROM nodes WHERE node_type = ?1)",
            rusqlite::params![node_type],
        )
        .context("delete edges by type")?;
        let edges_deleted = c.changes() as usize;
        // node_validity is authored, source-of-truth data with no FK cascade — clean it up
        // while the node ids of this type are still resolvable, before the nodes go away.
        c.execute(
            "DELETE FROM node_validity WHERE node_id IN (SELECT id FROM nodes WHERE node_type = ?1)",
            rusqlite::params![node_type],
        )
        .context("delete node_validity by type")?;
        c.execute(
            "DELETE FROM nodes WHERE node_type = ?1",
            rusqlite::params![node_type],
        )
        .context("delete nodes by type")?;
        let nodes_deleted = c.changes() as usize;
        Ok(edges_deleted + nodes_deleted)
    }

    /// Ids of nodes of `node_type` whose GROUNDING — a `MENTIONS` edge to a node whose `source_path`
    /// contains `source_substr` — matches. Backs `graph prune --type T --source PAT`, for cleaning a
    /// semantic layer wrongly mined from a specific document (e.g. a generic vendor reference whose
    /// API/concept sections were reified as Resolutions). Substring match (`LIKE %pat%`), case per
    /// SQLite's Unicode `LIKE`. Delete the returned ids with [`delete_nodes`](Self::delete_nodes).
    /// All node ids of `node_type` (used by `graph prune --dry-run` to count a whole-type wipe).
    pub fn ids_of_type(&self, node_type: &str) -> anyhow::Result<Vec<String>> {
        let c = self.conn();
        let mut stmt = c
            .prepare("SELECT id FROM nodes WHERE node_type = ?1")
            .context("prepare ids_of_type")?;
        let ids = stmt
            .query_map(rusqlite::params![node_type], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()
            .context("collect ids_of_type")?;
        Ok(ids)
    }

    pub fn ids_of_type_grounded_in(
        &self,
        node_type: &str,
        source_substr: &str,
    ) -> anyhow::Result<Vec<String>> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT DISTINCT n.id FROM nodes n \
                 JOIN edges e ON e.efrom = n.id AND e.edge_type = 'MENTIONS' \
                 JOIN nodes s ON s.id = e.eto \
                 WHERE n.node_type = ?1 AND s.source_path LIKE ?2",
            )
            .context("prepare ids_of_type_grounded_in")?;
        let pat = format!("%{source_substr}%");
        let ids = stmt
            .query_map(rusqlite::params![node_type, pat], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()
            .context("collect ids_of_type_grounded_in")?;
        Ok(ids)
    }

    fn all_edges_c(c: &Connection) -> anyhow::Result<Vec<Edge>> {
        let mut stmt = c
            .prepare(
                "SELECT efrom, eto, edge_type, source_path, range, file_sig, origin, confidence, \
                 created_at FROM edges",
            )
            .context("prepare all_edges")?;
        let rows = stmt
            .query_map([], Self::row_to_edge)
            .context("query all_edges")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Every edge in the graph (used by the generalization pass to read topology).
    pub fn all_edges(&self) -> anyhow::Result<Vec<Edge>> {
        let c = self.conn();
        Self::all_edges_c(&c)
    }

    /// Delete every edge with this EXACT origin (e.g. `auto-generalized`) — lets the generalization
    /// pass clear ONLY its own derived edges before regenerating, unlike `delete_auto` which also
    /// drops the document-structural `auto-*` layer. Returns count removed.
    pub fn delete_edges_by_origin(&self, origin: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "DELETE FROM edges WHERE origin = ?1",
            rusqlite::params![origin],
        )
        .context("delete edges by origin")?;
        Ok(c.changes() as usize)
    }

    /// Collapse `dups` into `canonical`: fold each dup's label + aliases into the canonical node's
    /// aliases (deduped), rewrite every edge touching a dup to the canonical id (self-edges and
    /// resulting duplicates dropped), and delete the dup nodes (+ their `node_meta`). One transaction.
    /// Returns the number of dup nodes actually merged. Ids equal to `canonical` or absent are skipped.
    pub fn merge_nodes(&self, canonical: &str, dups: &[String]) -> anyhow::Result<usize> {
        use std::collections::HashSet;
        let dupset: HashSet<&str> = dups
            .iter()
            .map(|s| s.as_str())
            .filter(|d| *d != canonical)
            .collect();
        if dupset.is_empty() {
            return Ok(0);
        }
        let c = self.conn();
        let txn = c.unchecked_transaction().context("begin merge txn")?;
        let mut canon = match Self::get_node_c(&txn, canonical)? {
            Some(n) => n,
            None => return Ok(0),
        };
        let mut merged = 0usize;
        for dup in &dupset {
            let Some(dn) = Self::get_node_c(&txn, dup)? else {
                continue;
            };
            let mut incoming = vec![dn.label.clone()];
            incoming.extend(dn.aliases.clone());
            for a in incoming {
                let an = normalize_label(&a);
                if an.is_empty() || an == normalize_label(&canon.label) {
                    continue;
                }
                if canon.aliases.iter().any(|x| normalize_label(x) == an) {
                    continue;
                }
                canon.aliases.push(a);
            }
            merged += 1;
        }
        // rewrite edges touching any dup → canonical (re-insert dedups via INSERT OR REPLACE)
        for e in Self::all_edges_c(&txn)? {
            let from_dup = dupset.contains(e.from.as_str());
            let to_dup = dupset.contains(e.to.as_str());
            if !from_dup && !to_dup {
                continue;
            }
            txn.execute(
                "DELETE FROM edges WHERE efrom = ?1 AND edge_type = ?2 AND eto = ?3",
                rusqlite::params![e.from, e.edge_type, e.to],
            )
            .context("merge: delete old edge")?;
            let nf = if from_dup { canonical } else { e.from.as_str() };
            let nt = if to_dup { canonical } else { e.to.as_str() };
            if nf == nt {
                continue; // drop self-edge created by the rewrite
            }
            let mut ne = e.clone();
            ne.from = nf.to_string();
            ne.to = nt.to_string();
            Self::put_edge_c(&txn, &ne)?;
        }
        for dup in &dupset {
            txn.execute("DELETE FROM nodes WHERE id = ?1", rusqlite::params![dup])
                .context("merge: delete dup node")?;
            let _ = txn.execute(
                "DELETE FROM node_meta WHERE id = ?1",
                rusqlite::params![dup],
            );
            // mirror node_meta cleanup — no FK cascade in this store
            let _ = txn.execute(
                "DELETE FROM node_validity WHERE node_id = ?1",
                rusqlite::params![dup],
            );
        }
        Self::put_node_c(&txn, &canon)?;
        txn.commit().context("commit merge")?;
        Ok(merged)
    }

    /// Repoint every row that embeds a document key under label `from` to the same key under `to`,
    /// in one transaction. Returns the number of node rows moved.
    ///
    /// A document node's id is its document key (`label/rel`) or that key plus `#<ord>`, and its
    /// provenance carries the bare key, so renaming a label is a prefix rewrite over five columns
    /// and never touches what a node MEANS. Agent-authored nodes whose ids are not document keys
    /// carry no such prefix and are left alone; the ones grounded at a document do carry it and
    /// follow their document, which is the whole point of renaming instead of re-adding.
    ///
    /// `from` is matched with `substr`, not `LIKE`: a label may contain `_` or `%`, and `LIKE`
    /// would read both as wildcards. An empty `from` matches every row — that is the unlabeled root
    /// moving under a label, where every key gains the prefix.
    ///
    /// Ids are primary keys, so a rewrite that would collide with an existing row fails the whole
    /// transaction rather than merging two nodes.
    pub fn rename_key_prefix(&self, from: &str, to: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        let txn = c
            .unchecked_transaction()
            .context("begin rename_key_prefix txn")?;
        // (table, column) in an order that does not matter: this store has no foreign keys, and the
        // whole set moves or none of it does.
        let cols = [
            ("nodes", "id"),
            ("nodes", "source_path"),
            ("edges", "efrom"),
            ("edges", "eto"),
            ("edges", "source_path"),
            ("node_meta", "id"),
            ("node_validity", "node_id"),
        ];
        let mut moved = 0usize;
        for (table, col) in cols {
            let n = txn
                .execute(
                    &format!(
                        "UPDATE {table} SET {col} = ?2 || substr({col}, length(?1) + 1)                          WHERE substr({col}, 1, length(?1)) = ?1"
                    ),
                    rusqlite::params![from, to],
                )
                .with_context(|| format!("rename_key_prefix: {table}.{col}"))?;
            if (table, col) == ("nodes", "id") {
                moved = n;
            }
        }
        txn.commit().context("commit rename_key_prefix")?;
        Ok(moved)
    }

    /// Delete the given node ids plus every incident edge and `node_meta` row, in one transaction.
    /// Returns the number of node rows removed. Ids that don't exist are silently skipped.
    /// Used by the hygiene pass to cull degenerate reasoning chains before generalization.
    pub fn delete_nodes(&self, ids: &[String]) -> anyhow::Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let c = self.conn();
        let txn = c
            .unchecked_transaction()
            .context("begin delete_nodes txn")?;
        let mut removed = 0usize;
        for id in ids {
            txn.execute(
                "DELETE FROM edges WHERE efrom = ?1 OR eto = ?1",
                rusqlite::params![id],
            )
            .context("delete_nodes: incident edges")?;
            let _ = txn.execute("DELETE FROM node_meta WHERE id = ?1", rusqlite::params![id]);
            // mirror node_meta cleanup — no FK cascade in this store
            let _ = txn.execute(
                "DELETE FROM node_validity WHERE node_id = ?1",
                rusqlite::params![id],
            );
            removed += txn
                .execute("DELETE FROM nodes WHERE id = ?1", rusqlite::params![id])
                .context("delete_nodes: node")?;
        }
        txn.commit().context("commit delete_nodes")?;
        Ok(removed)
    }

    /// Replace ALL `node_meta` rows (community / centrality) with `rows` in one transaction —
    /// regenerated wholesale by each generalization run.
    pub fn replace_node_meta(&self, rows: &[(String, NodeMeta)]) -> anyhow::Result<()> {
        let c = self.conn();
        let txn = c.unchecked_transaction().context("begin node_meta txn")?;
        txn.execute("DELETE FROM node_meta", [])
            .context("clear node_meta")?;
        for (id, m) in rows {
            txn.execute(
                "INSERT OR REPLACE INTO node_meta (id, community, pagerank, degree) \
                 VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![id, m.community, m.pagerank, m.degree],
            )
            .context("insert node_meta")?;
        }
        txn.commit().context("commit node_meta")?;
        Ok(())
    }

    /// Derived attributes for a node, or None if the generalization pass hasn't recorded any.
    pub fn node_meta(&self, id: &str) -> anyhow::Result<Option<NodeMeta>> {
        let c = self.conn();
        let mut stmt = c
            .prepare("SELECT community, pagerank, degree FROM node_meta WHERE id = ?1")
            .context("prepare node_meta")?;
        match stmt.query_row(rusqlite::params![id], |r| {
            Ok(NodeMeta {
                community: r.get(0)?,
                pagerank: r.get(1)?,
                degree: r.get(2)?,
            })
        }) {
            Ok(m) => Ok(Some(m)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// A single node's community id from the generalization pass, or `None` if the node has no
    /// recorded `node_meta` row (never generalized) or its `community` column is NULL. Thin
    /// convenience wrapper over [`GraphStore::node_meta`] for callers (e.g. `reach`'s cross-document
    /// bridge) that only need the community id, not the full derived-attribute bundle.
    pub fn node_community(&self, id: &str) -> anyhow::Result<Option<i64>> {
        Ok(self.node_meta(id)?.and_then(|m| m.community))
    }

    /// Other reasoning nodes in the same community, sorted by PageRank (desc) then id (asc).
    pub fn community_siblings(
        &self,
        comm: i64,
        exclude_id: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, NodeMeta)>> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT id, community, pagerank, degree FROM node_meta \
                 WHERE community = ?1 AND id != ?2 \
                 ORDER BY pagerank DESC, id ASC LIMIT ?3",
            )
            .context("prepare community_siblings")?;
        let rows = stmt
            .query_map(rusqlite::params![comm, exclude_id, limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    NodeMeta {
                        community: r.get(1)?,
                        pagerank: r.get(2)?,
                        degree: r.get(3)?,
                    },
                ))
            })
            .context("query community_siblings")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Insert or replace the authored validity interval for a node (1:1 by `node_id`).
    pub fn upsert_validity(&self, node_id: &str, v: &NodeValidity) -> anyhow::Result<()> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO node_validity (node_id, valid_from, valid_to, valid_from_raw, valid_to_raw) \
             VALUES (?1, ?2, ?3, ?4, ?5) \
             ON CONFLICT(node_id) DO UPDATE SET \
               valid_from=excluded.valid_from, valid_to=excluded.valid_to, \
               valid_from_raw=excluded.valid_from_raw, valid_to_raw=excluded.valid_to_raw",
            rusqlite::params![node_id, v.valid_from, v.valid_to, v.valid_from_raw, v.valid_to_raw],
        )
        .context("upsert_validity")?;
        Ok(())
    }

    /// The authored validity interval for a node, or None if it has none recorded.
    pub fn validity_for(&self, node_id: &str) -> anyhow::Result<Option<NodeValidity>> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "SELECT valid_from, valid_to, valid_from_raw, valid_to_raw FROM node_validity WHERE node_id = ?1",
                rusqlite::params![node_id],
                |r| {
                    Ok(NodeValidity {
                        valid_from: r.get(0)?,
                        valid_to: r.get(1)?,
                        valid_from_raw: r.get(2)?,
                        valid_to_raw: r.get(3)?,
                    })
                },
            )
            .optional()
            .context("validity_for")?;
        Ok(row)
    }

    /// A node is visible at `at` if it has no validity row, or its interval covers `at`.
    pub fn visible_at(&self, node_id: &str, at: &str) -> anyhow::Result<bool> {
        match self.validity_for(node_id)? {
            None => Ok(true),
            Some(v) => {
                let from_ok = v.valid_from.as_deref().map(|f| f <= at).unwrap_or(true);
                let to_ok = v.valid_to.as_deref().map(|t| t >= at).unwrap_or(true);
                Ok(from_ok && to_ok)
            }
        }
    }

    /// Number of rows in `node_meta` (0 until generalize has run).
    pub fn node_meta_count(&self) -> anyhow::Result<usize> {
        let c = self.conn();
        let n: i64 = c
            .query_row("SELECT COUNT(*) FROM node_meta", [], |r| r.get(0))
            .context("node_meta_count")?;
        Ok(n as usize)
    }

    /// `(community_id, member_count)` sorted by community id ascending.
    pub fn community_sizes(&self) -> anyhow::Result<Vec<(i64, usize)>> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT community, COUNT(*) FROM node_meta \
                 WHERE community IS NOT NULL GROUP BY community ORDER BY community ASC",
            )
            .context("prepare community_sizes")?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)? as usize))
            })
            .context("query community_sizes")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Top nodes in a community by PageRank (desc), then id (asc).
    pub fn community_top_nodes(
        &self,
        comm: i64,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, NodeMeta)>> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT id, community, pagerank, degree FROM node_meta \
                 WHERE community = ?1 ORDER BY pagerank DESC, id ASC LIMIT ?2",
            )
            .context("prepare community_top_nodes")?;
        let rows = stmt
            .query_map(rusqlite::params![comm, limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    NodeMeta {
                        community: r.get(1)?,
                        pagerank: r.get(2)?,
                        degree: r.get(3)?,
                    },
                ))
            })
            .context("query community_top_nodes")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn outgoing(&self, from: &str) -> anyhow::Result<Vec<Edge>> {
        let c = self.conn();
        Self::outgoing_c(&c, from)
    }

    /// Edges pointing INTO `to` (`eto = to`). Used by export to capture inbound edges too.
    pub fn incoming(&self, to: &str) -> anyhow::Result<Vec<Edge>> {
        let c = self.conn();
        let mut stmt = c
            .prepare(
                "SELECT efrom, eto, edge_type, source_path, range, file_sig, origin, confidence, \
                 created_at FROM edges WHERE eto = ?1",
            )
            .context("prepare incoming")?;
        let rows = stmt
            .query_map(rusqlite::params![to], Self::row_to_edge)
            .context("query incoming")?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn all_nodes(&self) -> anyhow::Result<Vec<Node>> {
        let c = self.conn();
        Self::all_nodes_c(&c)
    }

    /// Batch `(node_type, label)` for only the given ids — one `SELECT ... WHERE id IN (…)` per chunk
    /// (chunked under SQLite's 999-bound-parameter limit). O(k) in the number of ids, NOT O(all
    /// nodes): the out-of-core replacement for `all_nodes()` when a caller only needs to label a
    /// bounded top-k (see `compose_ppr`). Missing ids are simply absent from the returned map.
    pub fn node_metas(
        &self,
        ids: &[&str],
    ) -> anyhow::Result<std::collections::HashMap<String, (String, String)>> {
        let mut out = std::collections::HashMap::with_capacity(ids.len());
        if ids.is_empty() {
            return Ok(out);
        }
        let c = self.conn();
        for chunk in ids.chunks(900) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql =
                format!("SELECT id, node_type, label FROM nodes WHERE id IN ({placeholders})");
            let mut stmt = c.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (id, nt, label) = row?;
                out.insert(id, (nt, label));
            }
        }
        Ok(out)
    }

    /// Return the id of the first node (any type) whose normalized label matches.
    pub fn find_by_label(&self, label: &str) -> anyhow::Result<Option<String>> {
        let c = self.conn();
        Ok(Self::ids_by_label_norm_c(&c, &normalize_label(label))?
            .into_iter()
            .next())
    }

    /// All node ids whose normalized label equals `normalize_label(label)` — indexed exact lookup
    /// (O(log N)). Lets callers resolve a label to existing node(s) without loading the whole graph.
    pub fn ids_by_label_norm(&self, label: &str) -> anyhow::Result<Vec<String>> {
        let c = self.conn();
        Self::ids_by_label_norm_c(&c, &normalize_label(label))
    }

    /// Update the `label` and/or `node_type` of the node with the given id in place.
    /// Only fields that are `Some` are updated. Returns rows changed (0 or 1).
    /// If both args are `None`, does nothing and returns 0.
    pub fn update_node(
        &self,
        id: &str,
        new_label: Option<&str>,
        new_type: Option<&str>,
    ) -> anyhow::Result<usize> {
        if new_label.is_none() && new_type.is_none() {
            return Ok(0);
        }
        let c = self.conn();
        match (new_label, new_type) {
            (Some(lbl), Some(typ)) => {
                c.execute(
                    "UPDATE nodes SET label = ?1, label_norm = ?2, node_type = ?3 WHERE id = ?4",
                    rusqlite::params![lbl, normalize_label(lbl), typ, id],
                )
                .context("update_node label+type")?;
            }
            (Some(lbl), None) => {
                c.execute(
                    "UPDATE nodes SET label = ?1, label_norm = ?2 WHERE id = ?3",
                    rusqlite::params![lbl, normalize_label(lbl), id],
                )
                .context("update_node label")?;
            }
            (None, Some(typ)) => {
                c.execute(
                    "UPDATE nodes SET node_type = ?1 WHERE id = ?2",
                    rusqlite::params![typ, id],
                )
                .context("update_node type")?;
            }
            (None, None) => unreachable!(),
        }
        Ok(c.changes() as usize)
    }

    /// Append search `new` aliases to node `id` in place, without creating anything. Each candidate
    /// is kept only if it is non-empty (after trimming), not equal (case-insensitively) to the
    /// node's own label, and not already present in its alias list (case-insensitive dedup,
    /// order-preserving). Persists via the same `put_node` serialization `get_node`/`put_node`
    /// already use. Returns 1 if the alias list changed, else 0 (unknown id, or nothing new to add).
    pub fn add_aliases(&self, id: &str, new: &[String]) -> anyhow::Result<usize> {
        let Some(mut node) = self.get_node(id)? else {
            return Ok(0);
        };
        let label_lc = node.label.to_lowercase();
        let before = node.aliases.len();
        for a in new {
            let a = a.trim();
            if a.is_empty() {
                continue;
            }
            let a_lc = a.to_lowercase();
            if a_lc == label_lc {
                continue;
            }
            if node.aliases.iter().any(|x| x.to_lowercase() == a_lc) {
                continue;
            }
            node.aliases.push(a.to_string());
        }
        if node.aliases.len() == before {
            return Ok(0);
        }
        self.put_node(&node)?;
        Ok(1)
    }

    /// Return the id of the first node with matching node_type and normalized label.
    pub fn find_by_label_type(
        &self,
        label: &str,
        node_type: &str,
    ) -> anyhow::Result<Option<String>> {
        let c = self.conn();
        let mut stmt = c
            .prepare("SELECT id FROM nodes WHERE label_norm = ?1 AND node_type = ?2 LIMIT 1")
            .context("prepare find_by_label_type")?;
        match stmt.query_row(rusqlite::params![normalize_label(label), node_type], |r| {
            r.get::<_, String>(0)
        }) {
            Ok(id) => Ok(Some(id)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Delete a node by id AND every edge that references it, plus its `node_meta`
    /// row (else graph_stats keeps reporting the node's community as a phantom).
    /// Returns (#nodes + #edges) removed.
    pub fn delete_node(&self, id: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "DELETE FROM edges WHERE efrom = ?1 OR eto = ?1",
            rusqlite::params![id],
        )
        .context("delete edges for node")?;
        let edges_deleted = c.changes() as usize;
        c.execute("DELETE FROM nodes WHERE id = ?1", rusqlite::params![id])
            .context("delete node")?;
        let nodes_deleted = c.changes() as usize;
        let _ = c.execute("DELETE FROM node_meta WHERE id = ?1", rusqlite::params![id]);
        // mirror node_meta cleanup — no FK cascade in this store
        let _ = c.execute(
            "DELETE FROM node_validity WHERE node_id = ?1",
            rusqlite::params![id],
        );
        Ok(nodes_deleted + edges_deleted)
    }

    /// Delete the single edge matching (from, edge_type, to). Returns changes().
    pub fn delete_edge(&self, from: &str, edge_type: &str, to: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "DELETE FROM edges WHERE efrom = ?1 AND edge_type = ?2 AND eto = ?3",
            rusqlite::params![from, edge_type, to],
        )
        .context("delete edge")?;
        Ok(c.changes() as usize)
    }

    /// Repoint a `MENTIONS` edge's target: `from` and the edge type stay fixed, `eto` moves from
    /// `old_to` to `new_to`. Used by `graph doctor --relink` to reconnect a reasoning node's
    /// grounding after its structural target relocated (folder move / corpus re-addressing)
    /// without touching the reasoning node itself. Returns the number of edge rows updated — 0 or
    /// 1, since `(efrom, edge_type, eto)` is the edges primary key so at most one row can match.
    pub fn repoint_mentions(
        &self,
        from: &str,
        old_to: &str,
        new_to: &str,
    ) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "UPDATE edges SET eto = ?1 WHERE efrom = ?2 AND eto = ?3 AND edge_type = ?4",
            rusqlite::params![new_to, from, old_to, crate::graph::MENTIONS],
        )
        .context("repoint MENTIONS edge")?;
        Ok(c.changes() as usize)
    }

    /// Rewrite a node's provenance `source_path`. `source_path` is a real column on `nodes` (see
    /// the schema in [`GraphStore::open`]), not part of a serialized blob, so this is a plain
    /// `UPDATE` rather than a read-modify-write of the `Provenance` struct. Used by
    /// `graph doctor --relink` to keep a relinked reasoning node's provenance pointing at the
    /// document's current key after [`repoint_mentions`](Self::repoint_mentions) moves its
    /// `MENTIONS` target — keeps grounding and the staleness (`file_sig`) check consistent.
    /// Returns the number of node rows updated (0 or 1 — `id` is the nodes primary key).
    pub fn set_source_path(&self, id: &str, new_source_path: &str) -> anyhow::Result<usize> {
        let c = self.conn();
        c.execute(
            "UPDATE nodes SET source_path = ?1 WHERE id = ?2",
            rusqlite::params![new_source_path, id],
        )
        .context("set node source_path")?;
        Ok(c.changes() as usize)
    }

    pub fn upsert(&self, ont: &Ontology, nodes: &[Node], edges: &[Edge]) -> anyhow::Result<()> {
        // Lock ONCE for the entire operation — helpers use _c variants to avoid deadlock.
        let c = self.conn();

        // Validate everything BEFORE writing anything.
        for n in nodes {
            // A node with empty provenance is normally the hallucination guard catching a
            // caller that never resolved a real document — reject it. But a type the
            // ontology does NOT mark `requires_grounding` (e.g. a query-side entry node)
            // may be created truly ungrounded on purpose (`graph_upsert` already enforces
            // the `requires_grounding` gate before nodes reach here) — don't re-reject that
            // deliberate case at the store layer.
            if n.prov.source_path.is_empty() && ont.requires_grounding(&n.node_type) {
                anyhow::bail!("node {:?} has empty provenance", n.id);
            }
            ont.validate_node(&n.node_type)
                .map_err(|e| anyhow::anyhow!(e))?;
        }
        let type_of = |id: &str, batch: &[Node]| -> Option<String> {
            batch
                .iter()
                .find(|n| n.id == id)
                .map(|n| n.node_type.clone())
                .or_else(|| Self::get_node_c(&c, id).ok().flatten().map(|n| n.node_type))
        };
        // Auto-correct a reversed edge: a relation's direction is unambiguous (e.g.
        // CONSTRAINED_BY is always Field->Enum), so if the declared direction is invalid
        // but the flipped one is valid, the model clearly meant this edge — swap its
        // endpoints instead of rejecting it and making it retry.
        let edges: Vec<Edge> = edges
            .iter()
            .map(|e| {
                let ft = type_of(&e.from, nodes).unwrap_or_default();
                let tt = type_of(&e.to, nodes).unwrap_or_default();
                if ont.validate_edge(&e.edge_type, &ft, &tt).is_err()
                    && ont.validate_edge(&e.edge_type, &tt, &ft).is_ok()
                {
                    let mut f = e.clone();
                    std::mem::swap(&mut f.from, &mut f.to);
                    f
                } else {
                    e.clone()
                }
            })
            .collect();
        for e in &edges {
            // Unlike a node, an edge has no ontology-level `requires_grounding` flag of its
            // own — the caller (`graph_upsert`, `ops.rs`) is the single gatekeeper that
            // decides when a document-backed source_path is required (e.g. MENTIONS always
            // resolves to a real path before it gets here) versus when an edge is a
            // query-side chaining link, ungrounded BY DESIGN, same as an ungrounded node.
            // So the store layer no longer blanket-rejects an edge for empty provenance.
            let ft = type_of(&e.from, nodes).unwrap_or_default();
            let tt = type_of(&e.to, nodes).unwrap_or_default();
            ont.validate_edge(&e.edge_type, &ft, &tt)
                .map_err(|e| anyhow::anyhow!(e))?;
        }

        // Write atomically.
        let txn = c.unchecked_transaction().context("begin upsert txn")?;
        for n in nodes {
            Self::put_node_c(&txn, n)?;
        }
        for e in &edges {
            Self::put_edge_c(&txn, e)?;
        }
        txn.commit().context("commit upsert")?;
        Ok(())
    }

    /// Resolve a name/term to graph node ids. Matching is fuzzy: a node hits when the query's
    /// stemmed terms are all present in its `label` or one of its `aliases` (same morphology
    /// pipeline as search), so word order and inflection don't matter. Exact (case-insensitive)
    /// label/alias equality is always honored too. NOTE: this is morphology- + order-tolerant,
    /// NOT transliteration-aware — a phonetic respelling in another script still won't match
    /// the Latin original.
    /// See [`resolve_ranked`](Self::resolve_ranked) when the ORDER of the result matters.
    pub fn resolve(&self, name: &str) -> anyhow::Result<Vec<String>> {
        Ok(self.resolve_ranked(name)?.0)
    }

    /// [`resolve`](Self::resolve) plus which path answered — see [`ResolveKind`]. Callers that
    /// weight results by position MUST use this: the exact-label path has no meaningful order.
    pub fn resolve_ranked(&self, name: &str) -> anyhow::Result<(Vec<String>, ResolveKind)> {
        let c = self.conn();
        // Fast path: exact (normalized) label match via the label_norm index — the common case
        // during enrichment. Returns ALL nodes sharing that normalized label (near-dups expected).
        let exact = Self::ids_by_label_norm_c(&c, &normalize_label(name))?;
        if !exact.is_empty() {
            return Ok((exact, ResolveKind::ExactLabel));
        }
        // Fuzzy fallback: BM25 over the node index. The agent asks in long natural phrases while
        // labels are short, so a strict `query ⊆ label` almost always misses; BM25 ranks nodes by
        // shared (morphology-stemmed) terms and rarity, best first.
        self.ensure_node_index_fresh(&c)?;
        Ok((self.node_index.search(name, 10)?, ResolveKind::Ranked))
    }

    /// True when `term` is a discriminating (rare, proper-noun-like) mention in the node index —
    /// the corpus-bridge false-positive gate (spec §7.5): a cross-document bridge should fire on a
    /// term like a specific name, never on ordinary vocabulary ("member", "district") that happens
    /// to recur everywhere. Ensures the node index is fresh first (same drift check as `resolve`),
    /// so a caller never gates on a stale df. Uses [`node_index::DEFAULT_SALIENCE_MAX_DF_RATIO`] —
    /// callers needing a different ratio should go through `NodeIndex::is_salient` directly.
    pub fn term_is_salient(&self, term: &str) -> anyhow::Result<bool> {
        let c = self.conn();
        self.ensure_node_index_fresh(&c)?;
        Ok(self.node_index.is_salient(
            term,
            crate::graph::node_index::DEFAULT_SALIENCE_MAX_DF_RATIO,
        ))
    }

    /// Rebuild the node index from the node table when it has drifted (count OR content signature
    /// changed) — the index is DERIVED, so any add/remove/in-place edit since the last rebuild must
    /// be picked up before a caller reads search results or df/salience off it. Count alone misses
    /// in-place content edits (an added alias, a bulk `\`->`/` id/path migration) — they change what
    /// a node reads as without changing how many there are — so this also compares a cheap content
    /// signature over (id, label, aliases), derived straight from SQLite so even a raw out-of-band
    /// UPDATE self-heals on the next call. Done under the connection lock, so concurrent callers
    /// can't race the rebuild.
    fn ensure_node_index_fresh(&self, c: &rusqlite::Connection) -> anyhow::Result<()> {
        let count: i64 = c
            .query_row("SELECT count(*) FROM nodes", [], |r| r.get(0))
            .context("count nodes")?;
        let sig = Self::node_content_sig(c)?;
        if self.node_index.num_docs() as i64 != count || self.node_index.built_sig() != Some(sig) {
            let docs: Vec<(String, Vec<String>)> = Self::all_nodes_c(c)?
                .into_iter()
                .map(|n| {
                    let mut texts = Vec::with_capacity(1 + n.aliases.len());
                    texts.push(n.label);
                    texts.extend(n.aliases);
                    (n.id, texts)
                })
                .collect();
            self.node_index.rebuild(&docs)?;
            self.node_index.set_built_sig(sig)?;
        }
        Ok(())
    }

    /// A cheap content fingerprint of the node table — a hash of every `(id, label, aliases)` in
    /// id order. Changes on any node add/remove AND on any in-place edit, so it catches drift the
    /// raw count misses. Deterministic (`DefaultHasher` has fixed keys), so it survives across
    /// process runs and can be persisted beside the index.
    fn node_content_sig(c: &rusqlite::Connection) -> anyhow::Result<u64> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut stmt = c.prepare("SELECT id, label, aliases FROM nodes ORDER BY id")?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let label: String = r.get(1)?;
            let aliases: String = r.get(2)?;
            id.hash(&mut h);
            label.hash(&mut h);
            aliases.hash(&mut h);
        }
        Ok(h.finish())
    }
}

#[cfg(test)]
mod upsert_tests {
    use super::*;
    use crate::graph::ontology::Ontology;

    fn agent_prov() -> Provenance {
        Provenance {
            source_path: "contract.docx".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 0,
        }
    }

    const ONT: &str = r#"
[entities.Organization]
props = ["name"]
[relations.PARTY_TO]
from = ["Organization"]
to = ["Document"]
[validation]
strict = true
"#;

    /// Nothing wrapped a document's graph rebuild: `index_file_into` dropped the document's auto
    /// rows with three bare autocommit DELETEs and only then wrote the new ones, so between them the
    /// document had no structural rows — on EVERY routine reindex, nothing cancelled. A concurrent
    /// reader on another connection sees the gap, and a crash inside it leaves the document with no
    /// graph at all.
    ///
    /// Spec Acceptance 6 says to test the TRANSACTION, not the window: the window has no sync point,
    /// and a before/after row count both passes today and is not an invariant, since removing
    /// sections legitimately reduces rows.
    #[test]
    fn a_documents_graph_rows_survive_a_failure_between_the_delete_and_the_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let sig = FileSig {
            mtime_secs: 1,
            size: 1,
        };
        crate::graph::build::build_document(&g, "d.md", sig).unwrap();
        crate::graph::build::link_reference(&g, "d.md", "other.md", sig).unwrap();
        let before = (g.node_count().unwrap(), g.edge_count().unwrap());
        assert!(
            before.0 > 0 && before.1 > 0,
            "sanity: the document has rows"
        );

        let err = g
            .rebuild_document_in_txn("d.md", |_c| anyhow::bail!("injected mid-rebuild failure"))
            .unwrap_err();
        assert!(
            err.to_string().contains("injected"),
            "the failure propagates: {err}"
        );
        assert_eq!(
            (g.node_count().unwrap(), g.edge_count().unwrap()),
            before,
            "the delete rolled back with the failed rebuild"
        );
    }

    /// The trap this task exists to avoid: `conn()` hands out a `MutexGuard` over a non-reentrant
    /// mutex, and `build_document` takes `&GraphStore` and asks for that guard again. A wrapper that
    /// held the guard across `build` would DEADLOCK rather than fail, so this test carries its own
    /// watchdog — a hang is the failure mode, and a hung test reports nothing.
    #[test]
    fn rebuilding_a_document_in_a_transaction_does_not_deadlock_on_the_store_mutex() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let g = GraphStore::open(dir.path()).unwrap();
            let sig = FileSig {
                mtime_secs: 1,
                size: 1,
            };
            crate::graph::build::build_document(&g, "d.md", sig).unwrap();
            g.rebuild_document_in_txn("d.md", |c| {
                crate::graph::build::build_document_c(c, "d.md", sig)?;
                crate::graph::build::link_reference_c(c, "d.md", "other.md", sig)
            })
            .unwrap();
            tx.send((g.node_count().unwrap(), g.edge_count().unwrap()))
                .unwrap();
        });
        let counts = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("rebuild_document_in_txn deadlocked on the store mutex");
        assert_eq!(counts, (1, 1), "the rebuild wrote through the transaction");
    }

    #[test]
    fn upsert_validates_and_resolve_finds_by_alias() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();

        let org = Node {
            id: "org:acme".into(),
            node_type: "Organization".into(),
            label: "Acme Corp".into(),
            // Multi-word alias exercises case-insensitive alias matching.
            aliases: vec!["Acme Holdings Ltd".into(), "ACME".into()],
            prov: agent_prov(),
        };
        let doc = Node {
            id: "contract.docx".into(),
            node_type: "Document".into(),
            label: "contract.docx".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        let edge = Edge {
            from: "org:acme".into(),
            to: "contract.docx".into(),
            edge_type: "PARTY_TO".into(),
            prov: agent_prov(),
        };
        g.upsert(&ont, &[org, doc], &[edge]).unwrap();

        assert_eq!(
            g.resolve("acme holdings ltd").unwrap(),
            vec!["org:acme".to_string()]
        );
        assert_eq!(g.resolve("ACME").unwrap(), vec!["org:acme".to_string()]);
    }

    #[test]
    fn resolve_rebuilds_when_alias_added_in_place() {
        // Adding an alias to an EXISTING node leaves the node count unchanged, so the old
        // count-gated rebuild would never pick it up. The content signature catches the in-place
        // edit and rebuilds, so the alias becomes searchable.
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let mk = |aliases: Vec<String>| Node {
            id: "org:acme".into(),
            node_type: "Organization".into(),
            label: "Acme Corp".into(),
            aliases,
            prov: agent_prov(),
        };
        g.upsert(&ont, &[mk(vec![])], &[]).unwrap();
        // First resolve builds the index; the not-yet-added alias must miss.
        assert!(g.resolve("Zephyrion").unwrap().is_empty());
        // Add the alias in place — count stays at one node.
        g.upsert(&ont, &[mk(vec!["Zephyrion".into()])], &[])
            .unwrap();
        // Signature drift must force a rebuild so the new alias resolves.
        assert_eq!(
            g.resolve("Zephyrion").unwrap(),
            vec!["org:acme".to_string()]
        );
    }

    #[test]
    fn update_node_keeps_label_norm_index_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let n = Node {
            id: "org:x".into(),
            node_type: "Organization".into(),
            label: "Old Name".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        g.upsert(&ont, &[n], &[]).unwrap();
        // exact lookup served by the label_norm index
        assert_eq!(g.resolve("Old Name").unwrap(), vec!["org:x".to_string()]);
        assert_eq!(
            g.find_by_label("old name").unwrap(),
            Some("org:x".to_string())
        );

        // rename → label_norm must follow, otherwise the index goes stale
        g.update_node("org:x", Some("New Name"), None).unwrap();
        assert_eq!(
            g.find_by_label("New Name").unwrap(),
            Some("org:x".to_string())
        );
        assert_eq!(g.find_by_label("Old Name").unwrap(), None);
        assert_eq!(g.resolve("new name").unwrap(), vec!["org:x".to_string()]);
    }

    #[test]
    fn add_aliases_appends_deduped_and_skips_label() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        g.upsert(
            &ont,
            &[Node {
                id: "org:x".into(),
                node_type: "Organization".into(),
                label: "Acme Corp".into(),
                aliases: vec!["ACME".into()],
                prov: agent_prov(),
            }],
            &[],
        )
        .unwrap();

        // "acme corp" == label (skip), "ACME" already present case-insensitively (skip),
        // "" empty (skip), "Acme Inc" is genuinely new (append). Net: one row changed.
        let changed = g
            .add_aliases(
                "org:x",
                &[
                    "acme corp".into(),
                    "ACME".into(),
                    "  ".into(),
                    "Acme Inc".into(),
                ],
            )
            .unwrap();
        assert_eq!(changed, 1, "the alias list changed once");
        let n = g.get_node("org:x").unwrap().unwrap();
        assert_eq!(
            n.aliases,
            vec!["ACME".to_string(), "Acme Inc".to_string()],
            "existing alias kept, only the genuinely new one appended, order preserved"
        );

        // A second call with nothing new (label + existing, case-varied) is a no-op → 0.
        let again = g
            .add_aliases("org:x", &["ACME CORP".into(), "acme inc".into()])
            .unwrap();
        assert_eq!(again, 0, "no genuinely new alias → no change");

        // Unknown id → 0, nothing created.
        assert_eq!(g.add_aliases("nope", &["x".into()]).unwrap(), 0);
    }

    #[test]
    fn resolve_fuzzy_matches_reordered_and_inflected() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let n = Node {
            id: "n:sync".into(),
            node_type: "Organization".into(),
            label: "Synchronization parameter spaces".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        g.upsert(&ont, &[n], &[]).unwrap();
        // Reordered + different inflection ("space" vs "spaces"): exact match
        // returns nothing, fuzzy (stemmed token subset) must find the node.
        assert_eq!(
            g.resolve("space synchronization").unwrap(),
            vec!["n:sync".to_string()]
        );
    }

    #[test]
    fn resolve_fuzzy_does_not_match_unrelated_terms() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let n = Node {
            id: "n:sync".into(),
            node_type: "Organization".into(),
            label: "Synchronization parameter spaces".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        g.upsert(&ont, &[n], &[]).unwrap();
        // A token NOT present in the label must not match (no shared term → BM25 returns nothing).
        assert!(g.resolve("motor temperature").unwrap().is_empty());
        // Empty / punctuation-only query must not match everything.
        assert!(g.resolve("   ").unwrap().is_empty());
    }

    #[test]
    fn resolve_matches_long_query_via_bm25() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let n = Node {
            id: "sym:loss".into(),
            node_type: "Organization".into(),
            label: "Periodic link loss with Siemens PLC over the bus".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        g.upsert(&ont, &[n], &[]).unwrap();
        // A long agent-style query carrying EXTRA words not in the label (problem, exchange, data):
        // the old strict `query ⊆ label` would miss it; BM25 ranks it by the shared terms and finds it.
        let hits = g
            .resolve("problem with periodic link loss over the bus data exchange")
            .unwrap();
        assert_eq!(
            hits,
            vec!["sym:loss".to_string()],
            "long query finds the node via BM25: {hits:?}"
        );
    }

    #[test]
    fn term_is_salient_gates_rare_mentions_over_common_words() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let mk = |id: &str, label: &str| Node {
            id: id.into(),
            node_type: "Organization".into(),
            label: label.into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        // Synthetic fixture: an invented rare mention ("Voltrixa") in 1 of 12 nodes (well under the
        // default 0.1 df/N ratio); "council" in all 12. The convenience method must gate exactly
        // like `NodeIndex::is_salient` does.
        let mut nodes = vec![mk("n:1", "Voltrixa addressed the council")];
        for i in 2..=12 {
            nodes.push(mk(&format!("n:{i}"), "The council convened again"));
        }
        g.upsert(&ont, &nodes, &[]).unwrap();

        assert!(
            g.term_is_salient("Voltrixa").unwrap(),
            "a term in 1/12 nodes is a discriminating mention"
        );
        assert!(
            !g.term_is_salient("council").unwrap(),
            "a term in 12/12 nodes is ordinary vocabulary, not bridge-worthy"
        );
    }

    #[test]
    fn upsert_rejects_undeclared_type_and_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        let bad = Node {
            id: "x".into(),
            node_type: "Alien".into(),
            label: "x".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        assert!(g.upsert(&ont, &[bad], &[]).is_err());
        assert_eq!(g.node_count().unwrap(), 0); // nothing written
    }

    #[test]
    fn upsert_rejects_empty_provenance_for_grounding_required_type() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        // Task 11: the store-level guard now scopes to `requires_grounding` types only —
        // a non-grounding type may legitimately have empty provenance (an ungrounded entry
        // node), so this test must use a type the ontology DOES mark `requires_grounding`
        // to still exercise the guard.
        const GROUNDED_ONT: &str = r#"
[entities.Resolution]
props = []
requires_grounding = true
[validation]
strict = true
"#;
        let ont = Ontology::parse(GROUNDED_ONT).unwrap();
        let mut p = agent_prov();
        p.source_path = String::new();
        let n = Node {
            id: "x".into(),
            node_type: "Resolution".into(),
            label: "x".into(),
            aliases: vec![],
            prov: p,
        };
        assert!(g.upsert(&ont, &[n], &[]).is_err());
    }

    #[test]
    fn upsert_allows_empty_provenance_for_non_grounding_type() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        // Ontology::default() declares no `requires_grounding` types, so an ungrounded
        // node of any type is accepted at the store layer (the model-facing gate in
        // `graph_upsert` is what enforces requires_grounding before nodes reach here).
        let ont = Ontology::default();
        let mut p = agent_prov();
        p.source_path = String::new();
        let n = Node {
            id: "x".into(),
            node_type: "Document".into(),
            label: "x".into(),
            aliases: vec![],
            prov: p,
        };
        assert!(g.upsert(&ont, &[n], &[]).is_ok());
    }

    /// Reason-fix: an edge has no `requires_grounding` flag of its own — a query-side
    /// chaining edge (e.g. Symptom -CAUSED_BY-> Cause) is ungrounded BY DESIGN, mirroring
    /// the node case above. Before this fix the store layer blanket-rejected ANY edge with
    /// empty provenance regardless of type, silently orphaning such edges even when
    /// `graph_upsert` (ops.rs) had already decided the empty source_path was legitimate.
    #[test]
    fn upsert_allows_empty_provenance_for_chaining_edge() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();
        let mut node_prov = agent_prov();
        node_prov.source_path = String::new();
        let a = Node {
            id: "sym:a".into(),
            node_type: "Symptom".into(),
            label: "a".into(),
            aliases: vec![],
            prov: node_prov.clone(),
        };
        let b = Node {
            id: "cau:a".into(),
            node_type: "Cause".into(),
            label: "b".into(),
            aliases: vec![],
            prov: node_prov.clone(),
        };
        let mut edge_prov = agent_prov();
        edge_prov.source_path = String::new();
        let e = Edge {
            from: "sym:a".into(),
            to: "cau:a".into(),
            edge_type: "CAUSED_BY".into(),
            prov: edge_prov,
        };
        assert!(g.upsert(&ont, &[a, b], &[e]).is_ok());
        let out = g.outgoing("sym:a").unwrap();
        assert!(
            out.iter()
                .any(|e| e.edge_type == "CAUSED_BY" && e.to == "cau:a"),
            "chaining edge with empty provenance must be written: {:?}",
            out
        );
    }

    #[test]
    fn resolve_ranked_reports_exact_label_matches_as_unranked() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(ONT).unwrap();
        // Three distinct nodes sharing ONE label: near-duplicates, no order among them. Built the
        // way the neighbouring resolve tests build nodes (`Node` literal + `upsert`), not through
        // an invented helper.
        let mk = |id: &str| Node {
            id: id.into(),
            node_type: "Organization".into(),
            label: "Widget".into(),
            aliases: vec![],
            prov: agent_prov(),
        };
        g.upsert(&ont, &[mk("n1"), mk("n2"), mk("n3")], &[])
            .unwrap();

        let (ids, kind) = g.resolve_ranked("Widget").unwrap();
        assert_eq!(ids.len(), 3, "{ids:?}");
        assert_eq!(kind, ResolveKind::ExactLabel);
        // The convenience wrapper must be unchanged for existing callers.
        assert_eq!(g.resolve("Widget").unwrap().len(), 3);
    }

    /// Review Focus 2: nothing matched on either path.
    #[test]
    fn resolve_ranked_on_no_match_is_empty_and_ranked() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        let (ids, kind) = g.resolve_ranked("nothing here").unwrap();
        assert!(ids.is_empty(), "{ids:?}");
        // An empty fuzzy result is still the fuzzy path — the caller must not treat it as exact.
        assert_eq!(kind, ResolveKind::Ranked);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prov() -> Provenance {
        Provenance {
            source_path: "a.md".into(),
            range: Some("Intro".into()),
            file_sig: None,
            origin: "auto-structural".into(),
            confidence: 1.0,
            created_at: 0,
        }
    }

    #[test]
    fn conn_lock_recovers_after_poisoning_panic() {
        // Spec C's dispatch panic barrier (`call_tool`'s `catch_unwind`) keeps the process alive when
        // a tool handler panics. If that panic fires while the connection `Mutex` guard is held, a
        // `std::sync::Mutex` is POISONED — and the server caches its `GraphHandle` in an
        // `ArcSwapOption` that is never rebuilt on error, so every later graph call would wedge for
        // the life of the process. Reproduce the poisoning through the SAME `catch_unwind` barrier the
        // daemon uses, then assert a subsequent read still succeeds instead of surfacing PoisonError.
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = g.conn.lock().unwrap();
            panic!("tool panicked mid-transaction while holding the connection lock");
        }));
        assert!(
            poisoned.is_err(),
            "the closure must have panicked to poison the lock"
        );
        assert!(
            g.conn.is_poisoned(),
            "a std::sync::Mutex must be poisoned after a panic-while-locked"
        );

        // The cached handle is reused as-is, so a subsequent graph read must still succeed — not
        // propagate the poisoned lock as a panic/Err.
        let n = g
            .node_count()
            .expect("node_count must recover from the poisoned lock, not fail");
        assert_eq!(n, 0, "a freshly opened store has no nodes");
    }

    #[test]
    fn node_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let n = Node {
            id: "a.md".into(),
            node_type: "Document".into(),
            label: "a.md".into(),
            aliases: vec![],
            prov: prov(),
        };
        g.put_node(&n).unwrap();
        assert_eq!(g.get_node("a.md").unwrap(), Some(n));
    }

    #[test]
    fn repoint_mentions_moves_edge_target_and_set_source_path_updates_column() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        // seed: res:a --MENTIONS--> m.pdf#1 (dead, pre-relabel key); a live node at the new key.
        g.put_node(&Node {
            id: "res:a".into(),
            node_type: "Resolution".into(),
            label: "res a".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        g.put_node(&Node {
            id: "plc/m.pdf#1".into(),
            node_type: "Section".into(),
            label: "section 1".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "res:a".into(),
            to: "m.pdf#1".into(),
            edge_type: crate::graph::MENTIONS.into(),
            prov: prov(),
        })
        .unwrap();

        let changed = g
            .repoint_mentions("res:a", "m.pdf#1", "plc/m.pdf#1")
            .unwrap();
        assert_eq!(changed, 1);

        let edges = g.all_edges().unwrap();
        assert!(edges.iter().any(|e| e.from == "res:a"
            && e.to == "plc/m.pdf#1"
            && e.edge_type == crate::graph::MENTIONS));
        assert!(!edges.iter().any(|e| e.to == "m.pdf#1"));

        // Repointing again (dead target already gone) is a no-op, not an error.
        let noop = g
            .repoint_mentions("res:a", "m.pdf#1", "plc/m.pdf#1")
            .unwrap();
        assert_eq!(noop, 0);

        let updated = g.set_source_path("res:a", "plc/m.pdf").unwrap();
        assert_eq!(updated, 1);
        let n = g.get_node("res:a").unwrap().expect("res:a still present");
        assert_eq!(n.prov.source_path, "plc/m.pdf");

        // Unknown id: no row to update.
        let none = g.set_source_path("res:missing", "plc/m.pdf").unwrap();
        assert_eq!(none, 0);
    }

    #[test]
    fn edge_persists_and_counts() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_edge(&Edge {
            from: "a.md".into(),
            to: "a.md#Intro".into(),
            edge_type: "CONTAINS".into(),
            prov: prov(),
        })
        .unwrap();
        assert_eq!(g.edge_count().unwrap(), 1);
    }

    #[test]
    fn edges_labeled_view_joins_endpoint_labels() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        for (id, label) in [
            ("f:a", "Riverton is a town"),
            ("f:b", "Riverton District is a district"),
        ] {
            g.put_node(&Node {
                id: id.into(),
                node_type: "Fact".into(),
                label: label.into(),
                aliases: vec![],
                prov: prov(),
            })
            .unwrap();
        }
        g.put_edge(&Edge {
            from: "f:a".into(),
            to: "f:b".into(),
            edge_type: "LOCATED_IN".into(),
            prov: prov(),
        })
        .unwrap();
        let c = g.conn.lock().unwrap();
        let (sl, rel, dl): (String, String, String) = c
            .query_row(
                "SELECT src_label, edge_type, dst_label FROM edges_labeled WHERE edge_type='LOCATED_IN'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            (sl.as_str(), rel.as_str(), dl.as_str()),
            (
                "Riverton is a town",
                "LOCATED_IN",
                "Riverton District is a district"
            )
        );
    }

    #[test]
    fn earliest_by_valid_from_picks_the_earliest_candidate() {
        // "When was X FIRST proposed?" is a temporal superlative — the judgment is min(valid_from),
        // a deterministic graph op, NOT a choice left to a weak reader (which reaches for the
        // famous later one). Two competing facts; the algorithm returns the earlier regardless of
        // prominence.
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        for (id, label) in [
            (
                "fact:early",
                "Heliocentrism was proposed as early as the 3rd century BC",
            ),
            (
                "fact:late",
                "A mathematically predictive heliocentric system was developed later",
            ),
        ] {
            g.put_node(&Node {
                id: id.into(),
                node_type: "Fact".into(),
                label: label.into(),
                aliases: vec![],
                prov: prov(),
            })
            .unwrap();
        }
        // valid_from normalized to fixed-width ISO → lexicographic order = chronological.
        g.upsert_validity(
            "fact:early",
            &NodeValidity {
                valid_from: Some(crate::graph::temporal::normalize_from("0001").unwrap()),
                valid_to: None,
                valid_from_raw: Some("3rd century BC".into()),
                valid_to_raw: None,
            },
        )
        .unwrap();
        g.upsert_validity(
            "fact:late",
            &NodeValidity {
                valid_from: Some(crate::graph::temporal::normalize_from("1543").unwrap()),
                valid_to: None,
                valid_from_raw: Some("16th century".into()),
                valid_to_raw: None,
            },
        )
        .unwrap();

        // Order of candidates must not matter — only valid_from decides.
        let candidates = vec!["fact:late".to_string(), "fact:early".to_string()];
        assert_eq!(
            g.earliest_by_valid_from(&candidates).unwrap().as_deref(),
            Some("fact:early"),
            "deterministic op returns the earliest, not the more prominent later fact"
        );
        // Nothing to decide on: no candidates, or none carries an authored valid_from.
        assert_eq!(g.earliest_by_valid_from(&[]).unwrap(), None);
        assert_eq!(
            g.earliest_by_valid_from(&["fact:novalidity".to_string()])
                .unwrap(),
            None
        );
    }

    #[test]
    fn run_select_returns_rows_capped() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        for id in ["a", "b", "c"] {
            g.put_node(&Node {
                id: id.into(),
                node_type: "Fact".into(),
                label: id.into(),
                aliases: vec![],
                prov: prov(),
            })
            .unwrap();
        }
        let rows = g.run_select("SELECT id FROM nodes ORDER BY id", 2).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec!["a".to_string()]);
        assert_eq!(
            g.select_columns("SELECT id, label FROM nodes").unwrap(),
            vec!["id", "label"]
        );
    }

    #[test]
    fn like_match_is_unicode_case_insensitive_cyrillic() {
        assert!(like_match("%калибровка%", "КАЛИБРОВКА аналоговых", None));
        assert!(like_match("КаЛибРовка", "калибровка", None));
    }

    #[test]
    fn like_match_is_case_insensitive_ascii() {
        assert!(like_match("%foo%", "a FOO b", None));
    }

    #[test]
    fn like_match_underscore_matches_exactly_one_char() {
        assert!(like_match("a_c", "abc", None));
        assert!(!like_match("a_c", "ac", None));
        assert!(like_match("_", "я", None));
    }

    #[test]
    fn like_match_percent_matches_any_sequence_incl_empty() {
        assert!(like_match("a%c", "ac", None));
        assert!(like_match("a%c", "abbbc", None));
        assert!(like_match("100%", "100", None));
    }

    #[test]
    fn like_match_literal_no_wildcard() {
        assert!(like_match("abc", "ABC", None));
        assert!(!like_match("abc", "abd", None));
    }

    #[test]
    fn like_match_escape_char_makes_next_char_literal() {
        assert!(like_match("100\\%", "100%", Some('\\')));
        assert!(!like_match("100\\%", "1005", Some('\\')));
        assert!(like_match("a\\_b", "a_b", Some('\\')));
        assert!(!like_match("a\\_b", "axb", Some('\\')));
    }

    #[test]
    fn run_select_uses_unicode_ci_like_on_the_live_connection() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&Node {
            id: "n:calib".into(),
            node_type: "Fact".into(),
            label: "КаЛибРовка Аналоговых".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        let rows = g
            .run_select(
                "SELECT label FROM nodes WHERE label LIKE '%калибровка%'",
                10,
            )
            .unwrap();
        assert_eq!(rows, vec![vec!["КаЛибРовка Аналоговых".to_string()]]);
    }

    #[test]
    fn run_select_authorizer_denies_non_whitelisted_table_reads() {
        // Engine-level backstop for sql: SQLite authorizes every table read at prepare
        // time, so a read of a non-whitelisted table is denied no matter where in the AST it
        // hides — closing the whack-a-mole that a syntactic table-walk cannot.
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&Node {
            id: "f:a".into(),
            node_type: "Fact".into(),
            label: "a".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();

        // Whitelisted reads work — including an ORDER BY that needs a transient sort, and the
        // edges_labeled view (which internally reads nodes+edges) — no false denials.
        assert!(g
            .run_select("SELECT id FROM nodes ORDER BY label", 5)
            .is_ok());
        assert!(g.select_columns("SELECT id FROM nodes").is_ok());
        assert!(g
            .run_select("SELECT src_label FROM edges_labeled", 5)
            .is_ok());

        // A direct read of a non-whitelisted table is denied.
        assert!(g.run_select("SELECT name FROM sqlite_master", 5).is_err());
        // ...and so are the reads a syntactic table-walk misses: a subquery inside a window
        // OVER clause, and a CTE that shadows a whitelisted name.
        assert!(g
            .run_select(
                "SELECT id, row_number() OVER (PARTITION BY (SELECT sql FROM sqlite_master LIMIT 1)) FROM nodes",
                5
            )
            .is_err());
        assert!(g
            .run_select(
                "WITH nodes AS (SELECT name FROM sqlite_master) SELECT name FROM nodes",
                5
            )
            .is_err());

        // The authorizer is scoped to the query call: a normal write on the shared connection
        // still works afterward (the hook was cleared).
        g.put_edge(&Edge {
            from: "f:a".into(),
            to: "f:a".into(),
            edge_type: "SELF".into(),
            prov: prov(),
        })
        .unwrap();
        assert_eq!(g.edge_count().unwrap(), 1);
    }

    /// The singular delete must also drop the node's `node_meta` row — stale meta
    /// made graph_stats report phantom community members after the agent's deletes.
    #[test]
    fn delete_node_singular_also_drops_meta() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&Node {
            id: "a".into(),
            node_type: "Symptom".into(),
            label: "a".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        g.replace_node_meta(&[(
            "a".into(),
            NodeMeta {
                community: Some(0),
                pagerank: Some(0.5),
                degree: Some(1),
            },
        )])
        .unwrap();

        g.delete_node("a").unwrap();
        assert!(g.get_node("a").unwrap().is_none());
        assert!(
            g.node_meta("a").unwrap().is_none(),
            "meta must not survive the node"
        );
        assert_eq!(g.node_meta_count().unwrap(), 0);
    }

    #[test]
    fn delete_nodes_cascades_edges_and_meta() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let mk = |id: &str| Node {
            id: id.into(),
            node_type: "Symptom".into(),
            label: id.into(),
            aliases: vec![],
            prov: prov(),
        };
        g.put_node(&mk("a")).unwrap();
        g.put_node(&mk("b")).unwrap();
        g.put_node(&mk("c")).unwrap();
        g.put_edge(&Edge {
            from: "a".into(),
            to: "b".into(),
            edge_type: "CAUSED_BY".into(),
            prov: prov(),
        })
        .unwrap();
        g.put_edge(&Edge {
            from: "b".into(),
            to: "c".into(),
            edge_type: "RESOLVED_BY".into(),
            prov: prov(),
        })
        .unwrap();
        g.replace_node_meta(&[(
            "a".into(),
            NodeMeta {
                community: Some(1),
                pagerank: Some(0.5),
                degree: Some(2),
            },
        )])
        .unwrap();

        let removed = g.delete_nodes(&["a".into()]).unwrap();
        assert_eq!(removed, 1);
        assert!(g.get_node("a").unwrap().is_none(), "node a deleted");
        assert!(
            g.get_node("b").unwrap().is_some() && g.get_node("c").unwrap().is_some(),
            "b, c survive"
        );
        assert_eq!(
            g.edge_count().unwrap(),
            1,
            "incident a->b gone, b->c survives"
        );
        assert!(g.node_meta("a").unwrap().is_none(), "a's meta gone");
        // empty / missing ids are no-ops
        assert_eq!(g.delete_nodes(&[]).unwrap(), 0);
        assert_eq!(g.delete_nodes(&["zzz".into()]).unwrap(), 0);
    }

    #[test]
    fn node_validity_roundtrip_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&Node {
            id: "res:x".into(),
            node_type: "Symptom".into(),
            label: "res:x".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();

        g.upsert_validity(
            "res:x",
            &NodeValidity {
                valid_from: Some("2020-01-01T00:00:00Z".into()),
                valid_to: Some("2023-12-31T23:59:59Z".into()),
                valid_from_raw: Some("2020".into()),
                valid_to_raw: Some("2023".into()),
            },
        )
        .unwrap();

        let v = g.validity_for("res:x").unwrap().unwrap();
        assert_eq!(v.valid_from.as_deref(), Some("2020-01-01T00:00:00Z"));
        assert_eq!(v.valid_to_raw.as_deref(), Some("2023"));

        assert!(g.visible_at("res:x", "2022-06-01T00:00:00Z").unwrap());
        assert!(!g.visible_at("res:x", "2024-06-01T00:00:00Z").unwrap());
        // a node with NO validity row is always visible
        assert!(g
            .visible_at("some:timeless", "2024-06-01T00:00:00Z")
            .unwrap());

        // deleting the node removes its validity row
        g.delete_nodes(&["res:x".into()]).unwrap();
        assert!(g.validity_for("res:x").unwrap().is_none());
    }

    /// `delete_by_type`/`delete_by_source` delete agent nodes too (which can carry authored
    /// validity), so they must clean up `node_validity` just like the per-id delete paths do —
    /// unlike `node_meta`, an orphaned `node_validity` row is never regenerated/self-healed.
    #[test]
    fn delete_by_type_removes_node_validity() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&Node {
            id: "agent:timed".into(),
            node_type: "Regulation".into(),
            label: "agent:timed".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        g.upsert_validity(
            "agent:timed",
            &NodeValidity {
                valid_from: Some("2020-01-01T00:00:00Z".into()),
                valid_to: None,
                valid_from_raw: None,
                valid_to_raw: None,
            },
        )
        .unwrap();
        assert!(g.validity_for("agent:timed").unwrap().is_some());

        g.delete_by_type("Regulation").unwrap();
        assert!(g.get_node("agent:timed").unwrap().is_none());
        assert!(
            g.validity_for("agent:timed").unwrap().is_none(),
            "node_validity must not be orphaned by delete_by_type"
        );
    }

    /// `delete_agent_table_compile_layer` deletes `origin = 'agent' AND node_type IN (...)`
    /// nodes — exactly the validity-bearing agent category — and must clean up `node_validity`
    /// too, or a table-compile re-run silently leaves a stale interval behind forever.
    #[test]
    fn delete_agent_table_compile_layer_removes_node_validity() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let agent_prov = Provenance {
            source_path: "doc.md".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 1.0,
            created_at: 0,
        };
        g.put_node(&Node {
            id: "agent:field:timed".into(),
            node_type: "Field".into(),
            label: "agent:field:timed".into(),
            aliases: vec![],
            prov: agent_prov,
        })
        .unwrap();
        g.upsert_validity(
            "agent:field:timed",
            &NodeValidity {
                valid_from: Some("2020-01-01T00:00:00Z".into()),
                valid_to: None,
                valid_from_raw: None,
                valid_to_raw: None,
            },
        )
        .unwrap();
        assert!(g.validity_for("agent:field:timed").unwrap().is_some());

        g.delete_agent_table_compile_layer("doc.md", &[], &["Field".to_string()])
            .unwrap();
        assert!(g.get_node("agent:field:timed").unwrap().is_none());
        assert!(
            g.validity_for("agent:field:timed").unwrap().is_none(),
            "node_validity must not be orphaned by delete_agent_table_compile_layer"
        );
    }

    /// Confirms `delete_by_source` — the general doc-drop path used on doc change/delete — is
    /// origin-AGNOSTIC: it drops a `distil`-origin node (kbx distil densification writer) exactly
    /// like an `agent`-origin one, with no predicate to maintain or widen. Both are grounded to
    /// the same `docA.md`.
    #[test]
    fn delete_by_source_drops_distil_origin_same_as_agent() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let prov = |origin: &str| Provenance {
            source_path: "docA.md".into(),
            range: None,
            file_sig: None,
            origin: origin.into(),
            confidence: 1.0,
            created_at: 0,
        };
        g.put_node(&Node {
            id: "agent:fact:one".into(),
            node_type: "Fact".into(),
            label: "Fact one".into(),
            aliases: vec![],
            prov: prov("agent"),
        })
        .unwrap();
        g.put_node(&Node {
            id: "distil:fact:two".into(),
            node_type: "Fact".into(),
            label: "Fact two".into(),
            aliases: vec![],
            prov: prov("distil"),
        })
        .unwrap();

        g.delete_by_source("docA.md").unwrap();

        assert!(
            g.get_node("agent:fact:one").unwrap().is_none(),
            "agent-origin node must be dropped"
        );
        assert!(
            g.get_node("distil:fact:two").unwrap().is_none(),
            "distil-origin node must be dropped exactly like agent-origin — delete_by_source has no origin filter"
        );
    }

    #[test]
    fn community_siblings_excludes_self_sorts_by_pagerank_and_respects_limit() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.replace_node_meta(&[
            (
                "self".into(),
                NodeMeta {
                    community: Some(3),
                    pagerank: Some(0.9),
                    degree: Some(5),
                },
            ),
            (
                "low".into(),
                NodeMeta {
                    community: Some(3),
                    pagerank: Some(0.1),
                    degree: Some(1),
                },
            ),
            (
                "mid".into(),
                NodeMeta {
                    community: Some(3),
                    pagerank: Some(0.5),
                    degree: Some(2),
                },
            ),
            (
                "high".into(),
                NodeMeta {
                    community: Some(3),
                    pagerank: Some(0.8),
                    degree: Some(4),
                },
            ),
            (
                "other".into(),
                NodeMeta {
                    community: Some(4),
                    pagerank: Some(1.0),
                    degree: Some(10),
                },
            ),
        ])
        .unwrap();

        let sibs = g.community_siblings(3, "self", 2).unwrap();
        assert_eq!(sibs.len(), 2);
        assert_eq!(sibs[0].0, "high");
        assert_eq!(sibs[1].0, "mid");
        assert!(sibs.iter().all(|(id, _)| id != "self" && id != "other"));
    }

    #[test]
    fn community_sizes_and_top_nodes() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        assert_eq!(g.node_meta_count().unwrap(), 0);
        g.replace_node_meta(&[
            (
                "a".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.9),
                    degree: Some(2),
                },
            ),
            (
                "b".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.1),
                    degree: Some(1),
                },
            ),
            (
                "c".into(),
                NodeMeta {
                    community: Some(2),
                    pagerank: Some(0.5),
                    degree: Some(3),
                },
            ),
        ])
        .unwrap();
        assert_eq!(g.node_meta_count().unwrap(), 3);
        let sizes = g.community_sizes().unwrap();
        assert_eq!(sizes, vec![(1, 2), (2, 1)]);
        let top = g.community_top_nodes(1, 1).unwrap();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].0, "a");
    }

    #[test]
    fn multiprocess_visibility() {
        // Two separate GraphStore handles on the same dir simulate two processes.
        // SQLite WAL must make a committed write visible to the second connection.
        let dir = tempfile::tempdir().unwrap();
        let writer = GraphStore::open(dir.path()).unwrap();
        let reader = GraphStore::open(dir.path()).unwrap();

        let n = Node {
            id: "vis:test".into(),
            node_type: "Document".into(),
            label: "visibility test".into(),
            aliases: vec![],
            prov: prov(),
        };
        writer.put_node(&n).unwrap();

        assert_eq!(reader.get_node("vis:test").unwrap(), Some(n));
        assert_eq!(reader.node_count().unwrap(), 1);
    }

    /// `delete_auto` must spare the generalization layer. `generalize/apply.rs` stamps its derived
    /// edges `auto-generalized` expressly so a reindex does not fight it; `delete_auto` matched
    /// `auto-%`, which included them, so every `--force` and every schema migration erased that
    /// layer in silence. Both directions are asserted: the structural layer still goes.
    #[test]
    fn delete_auto_spares_the_generalized_layer_and_still_drops_the_structural_one() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        let derived = || Provenance {
            source_path: "auto-generalized".into(),
            range: None,
            file_sig: None,
            origin: "auto-generalized".into(),
            confidence: 0.5,
            created_at: 0,
        };
        for (id, p) in [("s1", prov()), ("g1", derived()), ("g2", derived())] {
            g.put_node(&Node {
                id: id.into(),
                node_type: "Fact".into(),
                label: id.into(),
                aliases: vec![],
                prov: p,
            })
            .unwrap();
        }
        g.put_edge(&Edge {
            from: "g1".into(),
            to: "g2".into(),
            edge_type: "SIMILAR".into(),
            prov: derived(),
        })
        .unwrap();

        g.delete_auto().unwrap();

        assert!(
            g.get_node("s1").unwrap().is_none(),
            "the document-derived layer is what a reindex rebuilds, so it must go"
        );
        assert!(
            g.get_node("g1").unwrap().is_some() && g.get_node("g2").unwrap().is_some(),
            "generalized nodes survived a reindex"
        );
        assert_eq!(
            crate::graph::traverse::neighbors(&g, "g1", None, 1).unwrap(),
            vec!["g2".to_string()],
            "the derived SIMILAR edge survived a reindex"
        );
    }

    #[test]
    fn delete_auto_by_target_removes_incoming_auto_edges() {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        // A REFERENCES B (auto), authored by A (source_path = A).
        crate::graph::build::link_reference(
            &g,
            "a.md",
            "b.md",
            crate::index::manifest::FileSig {
                mtime_secs: 1,
                size: 1,
            },
        )
        .unwrap();
        assert!(!crate::graph::traverse::neighbors(&g, "a.md", None, 1)
            .unwrap()
            .is_empty());
        let n = g.delete_auto_by_target("b.md").unwrap();
        assert!(n >= 1, "one incoming auto edge removed");
        assert!(
            !crate::graph::traverse::neighbors(&g, "a.md", None, 1)
                .unwrap()
                .contains(&"b.md".to_string()),
            "A->B gone"
        );
    }

    fn fact(g: &GraphStore, id: &str, label: &str, aliases: &[&str]) {
        g.put_node(&Node {
            id: id.into(),
            node_type: "Fact".into(),
            label: label.into(),
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
            prov: prov(),
        })
        .unwrap();
    }

    fn link(g: &GraphStore, a: &str, b: &str) {
        g.put_edge(&Edge {
            from: a.into(),
            to: b.into(),
            edge_type: "LEADS_TO".into(),
            prov: prov(),
        })
        .unwrap();
    }

    #[test]
    fn stale_transition_cache_is_rebuilt_not_read() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        fact(&g, "a", "A", &[]);
        fact(&g, "b", "B", &[]);
        link(&g, "a", "b");
        // write a bogus/old cache: an int-adjacency shape (or a wrong version tag)
        let p = d.path().join(".glossa/ppr_transition.json");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, r#"{"version":0,"ids":["a","b"],"adj":[[1],[0]]}"#).unwrap();
        // reading must NOT panic/deserialize-into-garbage; it must rebuild the weighted transition.
        let t = g.ppr_transition().unwrap();
        assert_eq!(t.len(), 2);
        assert!(
            t.adj().iter().all(|row| row.iter().all(|(_, w)| *w > 0.0)),
            "rebuilt cache has weights, not the stale int shape"
        );
    }

    #[test]
    fn csr_built_and_reused_by_sig() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        fact(&g, "a", "A", &[]);
        fact(&g, "b", "B", &[]);
        fact(&g, "c", "C", &[]);
        link(&g, "a", "b");
        link(&g, "b", "c");

        let c1 = g.csr().unwrap(); // builds the CSR (mmap is the sole engine)
        let c2 = g.csr().unwrap(); // same sig → served from cache / on-disk mmap
        assert_eq!(c1.len(), c2.len());
        assert_eq!(c1.len(), 3, "3 nodes → 3 CSR rows");
    }

    #[test]
    fn node_metas_returns_only_requested() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        fact(&g, "a", "A", &[]);
        fact(&g, "b", "B", &[]);
        fact(&g, "c", "C", &[]);
        let m = g.node_metas(&["a", "c"]).unwrap();
        assert_eq!(m.len(), 2);
        assert!(m.contains_key("a") && m.contains_key("c") && !m.contains_key("b"));
        assert_eq!(m.get("a").unwrap(), &("Fact".to_string(), "A".to_string()));
        // Absent ids are silently dropped, not errors.
        assert!(g.node_metas(&["nope"]).unwrap().is_empty());
        assert!(g.node_metas(&[]).unwrap().is_empty());
    }
}
