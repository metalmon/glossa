use crate::index::manifest::{FileSig, Manifest};
use crate::index::multilang::{default_detector, multilang_analyzer};
use crate::model::{Chunk, Location};
use anyhow::Context;
use ignore::WalkBuilder;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use tantivy::collector::TopDocs;
use tantivy::schema::Value;
use tantivy::schema::{
    Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, INDEXED, STORED, STRING,
};
use tantivy::snippet::SnippetGenerator;
use tantivy::tokenizer::{LowerCaser, NgramTokenizer, TextAnalyzer};
use tantivy::{doc, Index, IndexReader, TantivyDocument, TantivyError};

/// Bump when the tantivy schema changes (triggers index-only rebuild via manifest migration).
// 4: Markdown chunks keep the heading line that opens them (it used to live in `location` only),
//    so every stored body changes and a stale index would keep headings unsearchable.
// 5: office_oxide 0.1.8 → 0.1.11 changes what `to_ir()` yields — most visibly, a legacy `.doc`
//    gains Table elements at all (its table structure used to be dropped silently). `file_sig` is
//    mtime+size, so an extractor upgrade alone never makes a file stale: without this bump an
//    existing index would serve the old, under-extracted bodies forever.
// 6: a sheet or slide name is now the first segment of its chunks' `location` (it used to be
//    dropped the moment the slide contained a heading), so two slides that open with the same
//    heading stop sharing one `location` — and `" > "` is the only thing the graph splits to
//    build PARENT/CHILD. Stored locations and the structural edges derived from them both change
//    for xlsx/xls/ods/pptx/ppt/odp; nothing makes those files stale on their own.
// 7: `location` stores the STRUCTURE (`serde_json::to_string(&Location)`) instead of its
//    rendering: `["Chapter 2","Limits"]` for a path, `"rows 12-40"` for a label. Every stored
//    location changes shape, and an index written at 6 holds a bare joined string that would
//    now read back as an empty label (see `stored_location`), so a stale index must rebuild.
// 8: two independent changes, either of which would owe a bump on its own.
//    (a) office_oxide 0.1.11 → =0.1.17 changes what `to_ir()` yields again, and this time the
//    headline is recall: `.xls` shared strings cut at a CONTINUE record boundary were misparsed,
//    so any workbook with more than roughly 8 KB of unique strings lost most of its text cells
//    (upstream reports 80 such files reading at 2-58% against other extractors). Also: `.doc`
//    gains tables, docx rows inside `w:ins`/`w:moveTo`/`w:customXml` are no longer dropped,
//    merged cells in xlsx/xlsb densify, PPTX SmartArt text is read, and `.xlsb` is extracted at
//    all. As at 5, `file_sig` is mtime+size, so an extractor upgrade never makes a file look
//    stale — without this bump a quiescent corpus keeps serving the under-extracted text
//    indefinitely, which is why the bump is not optional.
//    (b) an embedded chart's chunk now takes its own ordinal position where the chart occurs
//    (rtf/odt/odp/ods/docx) instead of being appended last, so every chunk address after a chart
//    moved. `path#N` is the canonical chunk address (`ord = i + 1`), so a stale index resolves
//    those addresses to the wrong chunks.
// 9: adds the `gate_terms` field (indexed via the gate's own `gate_term` tokenizer — see
//    `gate::token::gate_term_analyzer`), which `DfTable` now reads for its frequencies instead of
//    the old `.glossa/df` sidecar (a once-built aggregate that could only grow, never reflect an
//    incremental edit or removal; the sidecar writer has since been removed entirely). An index
//    written before 9 has no such field at all, so
//    `fields_from_schema`'s `schema.get_field("gate_terms")` would fail outright rather than just
//    serving stale bytes — this bump routes that into the existing reindex path instead.
pub const INDEX_SCHEMA_VERSION: u32 = 9;

/// True when `manifest` records a previously-populated index written at an older schema than
/// `INDEX_SCHEMA_VERSION`. Every read path (search, `location_for_ord`, grep) opens whatever
/// schema `meta.json` names without error — the migration that rebuilds a stale index only runs
/// inside `index_dir_at_locked` (`kb index` / the MCP `index` tool) — so a schema-6-and-older
/// index silently keeps serving old bytes under the new schema's decoding rules.
///
/// `!files.is_empty()` mirrors the guard `index_dir_at_locked` uses before refusing a migration:
/// a brand-new corpus has no manifest, so `Manifest::load` returns a default whose
/// `index_schema_version` is below `INDEX_SCHEMA_VERSION` — without this guard every never-indexed
/// corpus would warn, and noise in a warning is how real warnings get ignored.
pub fn index_is_stale(manifest: &Manifest) -> bool {
    manifest.index_schema_version < INDEX_SCHEMA_VERSION && !manifest.files.is_empty()
}

#[derive(Clone, Copy)]
pub struct Fields {
    pub body: Field,
    pub body_trigrams: Field,
    pub path: Field,
    pub location: Field,
    pub file_type: Field,
    pub ord: Field,
    /// Same chunk text as `body`, analyzed by the gate's OWN tokenizer (`gate::token::tokenize`,
    /// registered as `"gate_term"`) instead of `multilang` — see that field's doc comment at
    /// `build_schema` for why the two must stay separate. Indexed only, never stored: the gate
    /// wants term frequencies, never the text back.
    pub gate_terms: Field,
}

pub struct DocIndex {
    pub index: Index,
    pub fields: Fields,
    /// Corpus read anchors (abs, canonicalized paths). A stored doc key is `<label>/<relpath>`
    /// (empty label ⇒ bare relpath, back-compat) resolved against the matching root's `path` —
    /// see `doc_file`/`doc_key`. Multiple roots let one index span several corpus directories.
    pub roots: Vec<crate::root::Root>,
    /// Base directory for on-disk state (`.glossa/index`, manifest, etc); abs, canonicalized.
    /// Defaults to the sole corpus root for the back-compat co-located layout.
    pub state_base: PathBuf,
    /// Long-lived reader, reused across every search/read_chunk. Building a reader reopens the
    /// segments, so doing it once per call (rather than per query) is what made repeated tool
    /// calls on a shared index pay an open cost each time. Refreshed after writes via reload().
    reader: IndexReader,
}

fn build_schema() -> Schema {
    let mut sb = Schema::builder();
    let body_opts = TextOptions::default().set_stored().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("multilang")
            .set_index_option(IndexRecordOption::WithFreqsAndPositions),
    );
    sb.add_text_field("body", body_opts);
    let trigram_opts = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("trigram3")
            .set_index_option(IndexRecordOption::Basic),
    );
    sb.add_text_field("body_trigrams", trigram_opts);
    sb.add_text_field("path", STRING | STORED);
    // STORED and NOT indexed, unlike `path` above. Nothing queries a location: search runs over
    // `body`/`body_trigrams`, and every lookup that mentions a location (`location_for_ord`,
    // `search`) finds its document by `path`+`ord` and then READS this field out of the store.
    // Indexing it would only add postings for a JSON blob no query can usefully match.
    sb.add_text_field("location", STORED);
    sb.add_text_field("file_type", STRING | STORED);
    sb.add_u64_field("ord", INDEXED | STORED);
    // `DfTable`'s vocabulary field (schema 9). The gate's `tokenize` is deliberately NOT
    // `multilang`: it keeps dotted codes / extensions / protocol strings whole and never stems, so
    // `pp.19.00.00.00` is one token here and six under `multilang`, and "running" stays "running"
    // instead of becoming "run". Looking up a gate token against `body` would therefore read 0 for
    // almost every multi-part code and every inflected word — exactly the failure this field
    // exists to avoid. Indexed only (no `set_stored`): the gate only ever needs `doc_freq`.
    let gate_term_opts = TextOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("gate_term")
            .set_index_option(IndexRecordOption::Basic),
    );
    sb.add_text_field("gate_terms", gate_term_opts);
    sb.build()
}

fn fields_from_schema(schema: &Schema) -> anyhow::Result<Fields> {
    Ok(Fields {
        body: schema.get_field("body")?,
        body_trigrams: schema.get_field("body_trigrams")?,
        path: schema.get_field("path")?,
        location: schema.get_field("location")?,
        file_type: schema.get_field("file_type")?,
        ord: schema.get_field("ord")?,
        gate_terms: schema.get_field("gate_terms")?,
    })
}

/// The one place a location becomes stored bytes: JSON, via serde. A path stores as an array
/// (`["Chapter 2","Limits"]`) and a label as a string (`"rows 12-40"`), which is what makes the
/// segments recoverable — `Location::display` is deliberately irreversible, so a heading that
/// itself contains `LOCATION_SEP` cannot be told from two segments once joined.
///
/// Every write goes through here rather than spelling the JSON out, including the two note writes
/// that have no `Chunk` in scope: a hand-written literal would be a bare `note` where the reader
/// expects a quoted `"note"`, which compiles and then fails to parse.
///
/// Infallible in practice: a `Location` is a string or a list of strings, neither of which serde
/// can refuse (no map keys, no non-finite floats).
fn store_location(loc: &Location) -> String {
    serde_json::to_string(loc).expect("a Location is a string or a list of strings")
}

/// The one place stored bytes become a location again. Reading is per-document rather than per-hit
/// because both the search loops and `location_for_ord` already hold the fetched `TantivyDocument`.
///
/// A value that does not parse becomes an EMPTY label, never the raw stored string. Handing back
/// the raw bytes would make an unquoted `note` render as exactly the right-looking `note`, hiding
/// the one mistake this encoding can make; an index written before schema 7 holds joined strings
/// and is meant to be rebuilt by the manifest migration, not silently half-read.
fn stored_location(d: &TantivyDocument, f: Field) -> Location {
    let raw = d.get_first(f).and_then(|v| v.as_str()).unwrap_or("");
    serde_json::from_str(raw).unwrap_or_else(|_| Location::Label(String::new()))
}

fn register_tokenizers(index: &Index) {
    index
        .tokenizers()
        .register("multilang", multilang_analyzer(default_detector()));
    index
        .tokenizers()
        .register("gate_term", crate::gate::token::gate_term_analyzer());
    let trigram =
        TextAnalyzer::builder(NgramTokenizer::new(3, 3, false).expect("trigram tokenizer"))
            .filter(LowerCaser)
            .build();
    index.tokenizers().register("trigram3", trigram);
}

fn index_dir_path(dir: &Path) -> PathBuf {
    dir.join(".glossa").join("index")
}

/// Undo the verbatim prefix Windows' canonicalization adds, so `root.join(rel)` stays a clean path.
///
/// There are TWO forms and they are not interchangeable. A drive path canonicalizes to
/// `\\?\C:\dir`, where dropping the four-character prefix leaves `C:\dir`. A **UNC** path
/// canonicalizes to `\\?\UNC\server\share\dir`, where dropping the same four characters leaves
/// `UNC\server\share\dir` — a RELATIVE path whose first component is a directory literally named
/// "UNC". Every `root.join(rel)` after that points nowhere, which is a corpus on a network share
/// failing to resolve at all. The UNC form must become `\\server\share\dir`.
///
/// A no-op on paths without the prefix, and on every non-Windows platform, where canonicalization
/// produces none.
fn strip_verbatim_prefix(s: &str) -> String {
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    s.strip_prefix(r"\\?\").unwrap_or(s).to_string()
}

/// The absolute corpus root — the single anchor for relative doc keys. Canonicalized so that `.`,
/// `corpus` and `D:\…\corpus` all resolve to the same root, with the verbatim prefix undone by
/// [`strip_verbatim_prefix`] (see there for why a UNC share needs its own case).
pub fn abs_root(dir: &Path) -> PathBuf {
    match std::fs::canonicalize(dir) {
        Ok(p) => PathBuf::from(strip_verbatim_prefix(&p.to_string_lossy())),
        Err(_) => dir.to_path_buf(),
    }
}

/// Like `abs_root`, but for an arbitrary path rather than the corpus root, and `None` (not a
/// same-path fallback) when canonicalization fails — the caller needs to know the path didn't
/// resolve, not receive an un-canonicalized stand-in it could accidentally match against.
fn canonicalize_stripped(path: &Path) -> Option<PathBuf> {
    let p = std::fs::canonicalize(path).ok()?;
    Some(PathBuf::from(strip_verbatim_prefix(&p.to_string_lossy())))
}

/// A document's canonical key: its path RELATIVE to the corpus root. This is the ONE form stored in
/// the index and the graph; `DocIndex::doc_file` turns it back into a real file path. Built once,
/// at the walk boundary, so the stored key never depends on how the corpus was addressed.
pub fn rel_key(root: &Path, abs: &Path) -> String {
    // Canonical key uses forward slashes. `/` is JSON/transport-safe — a lone `\` is an escape
    // character and gets dropped/mangled through tool args and MCP — while Windows accepts `/` in
    // paths natively. This is the ONE place the stored separator is decided, so the index and the
    // graph stay uniform (no mixed `docs/sub\file` keys) and every displayed path round-trips cleanly.
    abs.strip_prefix(root)
        .unwrap_or(abs)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The stored key for a walked file: `<label>/<relpath>`, or bare `<relpath>` when `label` is
/// empty (the back-compat single-root form). `root_abs` is the corpus root `abs` was found under.
pub fn doc_key(label: &str, root_abs: &Path, abs: &Path) -> String {
    let rel = rel_key(root_abs, abs);
    if label.is_empty() {
        rel
    } else {
        format!("{label}/{rel}")
    }
}

/// The inverse of `doc_key`: turn a stored doc key back into a real file path, given the set of
/// configured `roots`. The single place the label->root lookup is implemented — `DocIndex::doc_file`
/// delegates here, and any caller that needs to resolve a key without an open `DocIndex` (staleness
/// re-stat, a single-file reindex) can call it directly.
///
/// Back-compat: exactly one empty-label root ⇒ bare relpath (byte-identical to the old
/// `root.join`). Otherwise the key's `label/` prefix picks the matching root; an unresolvable label
/// (a root removed between runs) falls back to the primary root, never a corpus write path.
pub fn doc_file_in(roots: &[crate::root::Root], key: &str) -> PathBuf {
    if roots.len() == 1 && roots[0].label.is_empty() {
        return roots[0].path.join(key);
    }
    if let Some((label, rel)) = key.split_once('/') {
        if let Some(r) = roots.iter().find(|r| r.label == label) {
            return r.path.join(rel);
        }
    }
    roots
        .first()
        .map(|r| r.path.join(key))
        .unwrap_or_else(|| PathBuf::from(key))
}

impl DocIndex {
    /// Primitive: open the index under `state_base/.glossa/index`, resolving doc keys against
    /// `roots`. `roots` are canonicalized here so every stored/looked-up key is anchored to the
    /// same absolute form regardless of how the caller addressed them.
    pub fn open_or_create_at(
        roots: &[crate::root::Root],
        state_base: &Path,
    ) -> anyhow::Result<DocIndex> {
        let schema = build_schema();
        let idx_path = index_dir_path(state_base);
        std::fs::create_dir_all(&idx_path).with_context(|| format!("create {idx_path:?}"))?;
        let index = match Index::create_in_dir(&idx_path, schema.clone()) {
            Ok(i) => i,
            // Open reads `meta.json` (`atomic_read` + serde parse); on Windows that read can hit a
            // transient lock / partial read while another pass is mid temp+rename. Drive it through
            // the bounded transient-FS retry instead of failing the whole open.
            Err(TantivyError::IndexAlreadyExists) => {
                with_writer_retry(|| Index::open_in_dir(&idx_path))?
            }
            Err(e) => return Err(e.into()),
        };
        register_tokenizers(&index);
        let fields = fields_from_schema(&index.schema())?;
        let reader = index.reader()?;
        // Every reader (search, `location_for_ord`, grep) comes through this one door, so this is
        // the single place a stale schema can be caught without instrumenting five-plus call
        // sites by hand. One manifest read, lost next to the directory create and tantivy open
        // this function already does.
        let manifest = Manifest::load(state_base);
        if index_is_stale(&manifest) {
            tracing::warn!(
                state_base = %state_base.display(),
                recorded_schema = manifest.index_schema_version,
                current_schema = INDEX_SCHEMA_VERSION,
                "index was written at an older schema version; stored chunk locations will not \
                 parse and decode to empty labels — run `kb index` to rebuild"
            );
        }
        let roots = roots
            .iter()
            .map(|r| crate::root::Root {
                label: r.label.clone(),
                path: abs_root(&r.path),
            })
            .collect();
        Ok(DocIndex {
            index,
            fields,
            roots,
            state_base: abs_root(state_base),
            reader,
        })
    }

    /// Is there an index here already? Answers without creating one, which
    /// `open_or_create_at` cannot: that one does `create_dir_all` plus
    /// `Index::create_in_dir`, so asking it "how big is the index" on a corpus
    /// that has none *makes* one. A read-only caller — a metrics scrape, a
    /// status display — asks this first.
    pub fn exists(state_base: &Path) -> bool {
        index_dir_path(state_base).join("meta.json").is_file()
    }

    /// Back-compat wrapper: single empty-label root == state_base == `dir` (co-located, unchanged).
    pub fn open_or_create(dir: &Path) -> anyhow::Result<DocIndex> {
        Self::open_or_create_at(
            &[crate::root::Root {
                label: String::new(),
                path: dir.to_path_buf(),
            }],
            dir,
        )
    }

    /// The current `Searcher` snapshot (cheap: an `Arc` clone over already-open segment readers,
    /// same primitive `match_profile` uses internally). `DfTable::from_searcher` is the one
    /// consumer outside this module — it needs a `Searcher` to answer `doc_freq`, but must not
    /// reach into `self.reader` directly (private field).
    pub fn searcher(&self) -> tantivy::Searcher {
        self.reader.searcher()
    }

    /// Reopen the freshest committed segments and swap them in — the same primitive
    /// `write_chunks`/`delete_path` already call on `self.reader` after a LOCAL write, exposed
    /// here for a caller (`gate::df_cache::cached_df`) holding a long-lived `DocIndex` that needs
    /// to see commits it did NOT make itself (another process, or an earlier call on this one).
    /// tantivy's default `ReloadPolicy::OnCommitWithDelay` would eventually pick those up on its
    /// own via a filesystem watch, but "eventually, with a delay" is not what "live" means here —
    /// call this to force the point rather than hope the watch already fired.
    pub fn reload(&self) -> anyhow::Result<()> {
        self.reader.reload()?;
        Ok(())
    }

    /// Rebuild this handle's reader with no filesystem watcher, so a test can reproduce the
    /// network-share reality deterministically instead of racing tantivy's default
    /// `OnCommitWithDelay`.
    ///
    /// Two tests in this module already do exactly this inline (`ReloadPolicy::Manual` on
    /// `self.reader`, which is private); a third lives in `index::freshen` and cannot reach the
    /// field, and a test that depends on the watcher NOT firing within half a second is a flake
    /// waiting to happen. Test-only on purpose: production must never defeat the watcher, since
    /// where it does work it is free.
    #[cfg(test)]
    pub(crate) fn defeat_watcher_for_test(&mut self) {
        self.reader = self
            .index
            .reader_builder()
            .reload_policy(tantivy::ReloadPolicy::Manual)
            .try_into()
            .expect("a manual reader over an already-open index");
    }

    /// The primary corpus root — the first configured root, or `state_base` if somehow there are
    /// none (defensive; every real `DocIndex` has at least one root). Used by callers that still
    /// walk/anchor a single tree; multi-root-aware iteration is Task 5.
    pub fn primary_root(&self) -> &Path {
        self.roots
            .first()
            .map(|r| r.path.as_path())
            .unwrap_or(&self.state_base)
    }

    /// Turn a stored doc key (`<label>/<relpath>`, or bare `<relpath>` for the back-compat
    /// single empty-label root) back into the real file path. The single place the system maps a
    /// key to a file — no path joining is scattered elsewhere.
    pub fn doc_file(&self, key: &str) -> PathBuf {
        doc_file_in(&self.roots, key)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RankedHit {
    pub path: String,
    pub location: String,
    pub file_type: String,
    pub ord: u64,
    pub snippet: String,
    /// Engine-native score: BM25 from [`DocIndex::search`], the reranker's raw logit after a rerank.
    pub score: f32,
    /// BM25 relevance relative to the list BM25 produced this hit in: `score / max_score_in_list`,
    /// so the best BM25 hit of that list reads 1.0. Always present, in (0, 1]. RELATIVE — it orders
    /// hits within one list and says nothing about absolute relevance or about another query's
    /// list. Filled once by [`DocIndex::search`] and never recomputed: a filtered or trimmed list
    /// keeps the pool's values and may therefore contain no 1.0, which is the point — the value
    /// means "fraction of the best score this query produced", not "rank within what came back".
    pub rel_bm25: f32,
    /// The reranker's relevance as a probability in [0, 1] — `sigmoid(logit)`. Present iff this list
    /// was reranked by a scorer that emits logits (see `retrieve::rerank`). ABSOLUTE: comparable
    /// across queries, and what a threshold is calibrated against.
    pub rel_rerank: Option<f32>,
    /// Other chunks with BYTE-IDENTICAL text that this hit stands in for, as `path#ord` tokens.
    ///
    /// The same document filed in two folders used to occupy two slots of the result window with
    /// the same words. Collapsing them frees the slot, but the dropped copies are still answers to
    /// the query, so they travel HERE rather than only in rendered text: a consumer that reads the
    /// struct — `eval/src/fcr.rs` assembling the path set, anything resolving a citation — must be
    /// able to see them, or collapsing silently costs a reference it was never asked to drop.
    /// Empty for the ordinary hit that collapsed nothing.
    pub same_text: Vec<String>,
}

/// Fill `rel_bm25` over one BM25 list: each score divided by the list's maximum. A list whose
/// maximum is not finite and positive (one hit, all equal at zero, empty) reads 1.0 throughout —
/// there is no information to spread, and 1.0 is the honest "best available" rather than a NaN.
///
/// Non-finite scores are excluded from the maximum and read 1.0 themselves. Tantivy's BM25 cannot
/// produce one, but this is `pub`: the guarantee the doc makes — a finite value in (0, 1] — has to
/// hold for whatever a caller hands in, not only for what the index happens to emit.
pub fn fill_rel_bm25(hits: &mut [RankedHit]) {
    let max = hits
        .iter()
        .map(|h| h.score)
        .filter(|s| s.is_finite())
        .fold(0.0f32, f32::max);
    for h in hits.iter_mut() {
        h.rel_bm25 = if max > 0.0 && h.score.is_finite() {
            h.score / max
        } else {
            1.0
        };
    }
}

impl RankedHit {
    /// One search-result line leading with the canonical copy-ready chunk reference `path#ord`,
    /// followed by the heading label when the chunk has one. `location` is display-only now
    /// (never a page number to parse), so a heading-less chunk (empty location — e.g. a PDF
    /// page with no detected heading) just omits the label segment instead of showing one.
    pub fn display_line(&self) -> String {
        if self.location.is_empty() {
            format!("{}#{} · {}", self.path, self.ord, self.snippet)
        } else {
            format!(
                "{}#{} · {} · {}",
                self.path, self.ord, self.location, self.snippet
            )
        }
    }
}

impl DocIndex {
    pub fn write_chunks(&self, chunks: &[Chunk]) -> anyhow::Result<()> {
        self.write_chunks_and_delete(chunks, &[])
    }

    /// Write `chunks` and drop `also_delete`'s paths in ONE commit.
    ///
    /// A batch that both reindexes and removes needs this: `write_chunks` deletes only the paths its
    /// own chunks name, so calling it and then [`DocIndex::delete_path`] would be two writers and
    /// two commits for one logical unit. Both of those are wrappers over this.
    pub fn write_chunks_and_delete(
        &self,
        chunks: &[Chunk],
        also_delete: &[String],
    ) -> anyhow::Result<()> {
        // Delete existing docs for every distinct path so re-calling is idempotent.
        let mut distinct_paths: Vec<String> = chunks
            .iter()
            .map(|c| c.doc_path.to_string_lossy().to_string())
            .chain(also_delete.iter().cloned())
            .collect();
        distinct_paths.sort();
        distinct_paths.dedup();
        if distinct_paths.is_empty() {
            return Ok(());
        }
        // The whole write (open writer → delete → add → commit) runs under a transient-IO retry:
        // on Windows a just-created index file is briefly locked (Defender scan, lingering reader)
        // and opening the writer can fail with "Access is denied (os error 5)". The transaction is
        // idempotent in DATA (delete-by-path then re-add) — but NOT in the files it writes, which
        // is why every attempt after the first collects garbage before doing anything else.
        //
        // This closure opens a NEW writer on every attempt, so a commit that fails partway and
        // already wrote `<segment>.<opstamp>.del` leaves the next attempt building a fresh writer
        // whose stamper reloads the committed opstamp — the SAME one — and it tries to create that
        // file again and dies on `FileAlreadyExists`, which `is_transient_fs` also reads as
        // transient. (A reused writer does not have this problem: its stamper hands out a new
        // opstamp on every `prepare_commit`, so there is nothing to collide with — see the commit
        // retries in `index_dir_at_locked` and friends, which build the writer once and skip the
        // collect.) Without the collect here, one recoverable blip burns every attempt and reports
        // the collision instead of the original cause. Note that a `FileAlreadyExists` on a `.del`
        // is NOT proof that a retry happened on THIS process — an earlier process killed mid-commit
        // (e.g. a killed indexer) leaves the identical orphan for a first attempt to meet.
        // `garbage_collect_files` deletes whatever the live segment inventory — the committed AND
        // uncommitted `SegmentMeta`s tantivy tracks via `list_all_segment_metas`, not just what
        // `meta.json` on disk says — no longer references, which is exactly that orphan, so the
        // re-commit can land.
        let mut attempt = 0u32;
        with_writer_retry(|| {
            let mut writer = self.index.writer(50_000_000)?;
            attempt += 1;
            if attempt > 1 {
                writer.garbage_collect_files().wait()?;
            }
            for path_str in &distinct_paths {
                writer.delete_term(tantivy::Term::from_field_text(self.fields.path, path_str));
            }
            // ord is the 1-based sequence position of the chunk WITHIN ITS OWN DOCUMENT, not
            // its position in this batch — callers may pass chunks for several documents in
            // one call (see `distinct_paths` above), so the counter is tracked per doc_path.
            let mut seq_by_path: std::collections::HashMap<String, u64> =
                std::collections::HashMap::new();
            for c in chunks.iter() {
                let path_str = c.doc_path.to_string_lossy().to_string();
                let seq = seq_by_path.entry(path_str.clone()).or_insert(0);
                *seq += 1;
                let ord = *seq;
                // The section id is always the ordinal ("<path>#<ord>") regardless of whether
                // the chunk has a heading; the stored `location` is read back for display only
                // and a heading-less chunk simply has none (see RankedHit::display_line).
                writer.add_document(doc!(
                    self.fields.body => c.text.clone(),
                    self.fields.body_trigrams => c.text.clone(),
                    self.fields.path => path_str,
                    self.fields.location => store_location(&c.location),
                    self.fields.file_type => c.file_type.clone(),
                    self.fields.ord => ord,
                    self.fields.gate_terms => c.text.clone(),
                ))?;
            }
            writer.commit()?;
            Ok(())
        })?;
        self.reader.reload()?;
        Ok(())
    }

    /// One whitespace-separated piece of the query text, turned into the query tantivy's parser
    /// `(position, token)` pairs for ONE whitespace-separated piece of the query text. Empty when
    /// the piece is punctuation only.
    ///
    /// The analyzer runs PER PIECE on purpose: `multilang` detects the language from the text it is
    /// handed (see `multilang::script_detector`), so analyzing a whole question at once would stem
    /// an English word inside a Russian sentence with Russian rules.
    fn leaf_tokens(&self, piece: &str) -> anyhow::Result<Vec<(usize, String)>> {
        let mut analyzer = self
            .index
            .tokenizers()
            .get("multilang")
            .context("index is missing the `multilang` tokenizer")?;
        let mut out: Vec<(usize, String)> = Vec::new();
        let mut stream = analyzer.token_stream(piece);
        while stream.advance() {
            let t = stream.token();
            out.push((t.position, t.text.clone()));
        }
        Ok(out)
    }

    /// The pre-2026-09-30 implementation, kept ONLY as a differential oracle for the parity tests:
    /// for a query whose whitespace pieces carry none of ``- ^ ` : { } " ' [ ] ( ) \ + ! *`` and are
    /// not the words AND/OR/NOT/IN, `search` must return exactly what this returns. Freezing those
    /// expectations as literals instead would pin a guess at BM25's output; comparing against the
    /// real old code pins the invariant.
    #[cfg(test)]
    fn search_via_parser(&self, query: &str, limit: usize) -> anyhow::Result<Vec<RankedHit>> {
        let searcher = self.reader.searcher();
        let parser = tantivy::query::QueryParser::for_index(&self.index, vec![self.fields.body]);
        let parsed = parser.parse_query(query)?;
        let top = searcher.search(&parsed, &TopDocs::with_limit(limit).order_by_score())?;
        let snippet_gen = SnippetGenerator::create(&searcher, &*parsed, self.fields.body)?;
        let mut hits = Vec::with_capacity(top.len());
        for (score, addr) in top {
            let d: TantivyDocument = searcher.doc(addr)?;
            let get = |f: tantivy::schema::Field| -> String {
                d.get_first(f)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let snippet = snippet_gen.snippet_from_doc(&d).fragment().to_string();
            let ord = d
                .get_first(self.fields.ord)
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            hits.push(RankedHit {
                path: get(self.fields.path),
                // A hit carries the RENDERED location: the stored field is structured now, and
                // `display()` here is what keeps every display, rerank and eval consumer on the
                // same string they have always been handed.
                location: stored_location(&d, self.fields.location).display(),
                file_type: get(self.fields.file_type),
                ord,
                snippet,
                score,
                rel_bm25: 0.0, // filled below, once the whole list is known
                rel_rerank: None,
                same_text: Vec::new(),
            });
        }
        fill_rel_bm25(&mut hits);
        Ok(hits)
    }

    /// BM25 search over `body` for a KEYWORD query — the caller's own words, not a query DSL.
    ///
    /// The text is split on whitespace and each piece analyzed separately; pieces are OR'd
    /// (`Occur::Should`), identical pieces collapsing into one clause as the parser does. Nothing is
    /// parsed, so `[`, `:`, `-`, `+`, `"`, `*` and the words AND/OR/NOT/IN are ordinary text rather
    /// than syntax. As a query DSL they made a question containing a bracketed placeholder, a URL or
    /// a word followed by a colon fail outright, and quietly re-aimed the ones that did parse (a
    /// leading `-` excluded a term; `-` also ends a word, so `ACL-Manager` meant "ACL and NOT
    /// Manager"). See docs/superpowers/specs/2026-09-30-keyword-search-query-design.md.
    pub fn search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<RankedHit>> {
        use tantivy::query::{BooleanQuery, Occur, Query};
        // `TopDocs::with_limit(0)` panics; a zero-hit request is answered, not crashed.
        if limit == 0 {
            return Ok(Vec::new());
        }
        use tantivy::query::{PhraseQuery, TermQuery};
        let searcher = self.reader.searcher();
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        // Identical leaves collapse into one clause, which is what the parser does: its own
        // `test_deduplication` shows `"be be"` yielding a single term per field. Emitting a clause
        // per occurrence instead double-counts a repeated word — caught by the parity test against
        // the old implementation (score 7.12 vs 4.33 on `alpha bravo alpha`).
        let mut seen: HashSet<Vec<String>> = HashSet::new();
        for piece in query.split_whitespace() {
            let toks = self.leaf_tokens(piece)?;
            if toks.is_empty() {
                continue;
            }
            let key: Vec<String> = toks.iter().map(|(_, t)| t.clone()).collect();
            if !seen.insert(key) {
                continue;
            }
            let term = |t: &str| tantivy::Term::from_field_text(self.fields.body, t);
            // Term vs phrase mirrors `query_parser::generate_literals_for_str`: one token is a
            // `TermQuery`, several are a `PhraseQuery` over the analyzer's `(position, term)` pairs
            // (`body` is indexed `WithFreqsAndPositions`, so a piece like `v3_8_7.pdf` has always
            // been a phrase). The offsets are used rather than a bare `PhraseQuery::new` so the
            // phrase stays correct even if the analyzer ever starts dropping tokens.
            let q: Box<dyn Query> = if toks.len() == 1 {
                Box::new(TermQuery::new(
                    term(&toks[0].1),
                    IndexRecordOption::WithFreqs,
                ))
            } else {
                Box::new(PhraseQuery::new_with_offset(
                    toks.iter().map(|(p, t)| (*p, term(t))).collect(),
                ))
            };
            clauses.push((Occur::Should, q));
        }
        if clauses.is_empty() {
            return Ok(Vec::new());
        }
        let parsed: Box<dyn Query> = Box::new(BooleanQuery::new(clauses));
        let top = searcher.search(&parsed, &TopDocs::with_limit(limit).order_by_score())?;

        let snippet_gen = SnippetGenerator::create(&searcher, &*parsed, self.fields.body)?;

        let mut hits = Vec::with_capacity(top.len());
        for (score, addr) in top {
            let d: TantivyDocument = searcher.doc(addr)?;
            let get = |f: tantivy::schema::Field| -> String {
                d.get_first(f)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let snippet = snippet_gen.snippet_from_doc(&d).fragment().to_string();
            let ord = d
                .get_first(self.fields.ord)
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            hits.push(RankedHit {
                path: get(self.fields.path),
                // A hit carries the RENDERED location: the stored field is structured now, and
                // `display()` here is what keeps every display, rerank and eval consumer on the
                // same string they have always been handed.
                location: stored_location(&d, self.fields.location).display(),
                file_type: get(self.fields.file_type),
                ord,
                snippet,
                score,
                rel_bm25: 0.0, // filled below, once the whole list is known
                rel_rerank: None,
                same_text: Vec::new(),
            });
        }
        fill_rel_bm25(&mut hits);
        Ok(hits)
    }

    /// BM25 search scoped by an optional path glob and/or exact file_type. The filters are applied
    /// AFTER ranking, so a generous candidate pool is fetched when filtering to still fill `limit`.
    /// Reuses `search` (unfiltered) so ranking semantics stay identical.
    ///
    /// `scope` (when `Some`) is a SEPARATE, ANDed filter — the friendly "restrict to one document"
    /// counterpart to `glob` (the raw ripgrep `-g` glob `search` has always taken): a bare document
    /// path compiles to `**/<p>` via [`crate::grep::path_to_glob`] (also stripping a trailing `#n`);
    /// a value already carrying glob metacharacters passes through unchanged. When both `glob` and
    /// `scope` are set, a hit must match BOTH. `None` scope = no extra filtering (identical to
    /// omitting it).
    pub fn search_filtered(
        &self,
        query: &str,
        limit: usize,
        glob: Option<&str>,
        file_type: Option<&str>,
        scope: Option<&str>,
    ) -> anyhow::Result<Vec<RankedHit>> {
        if glob.is_none() && file_type.is_none() && scope.is_none() {
            return self.search(query, limit);
        }
        let glob_m = match glob {
            Some(g) => Some(crate::glob::compile_glob(g)?),
            None => None,
        };
        let scope_m = match scope {
            Some(s) => Some(crate::glob::compile_glob(&crate::grep::path_to_glob(s))?),
            None => None,
        };
        let pool = limit.saturating_mul(20).min(2000).max(limit);
        let hits = self.search(query, pool)?;
        let filtered: Vec<RankedHit> = hits
            .into_iter()
            .filter(|h| file_type.is_none_or(|ft| h.file_type == ft))
            .filter(|h| {
                glob_m
                    .as_ref()
                    .is_none_or(|m| crate::glob::path_matches(m, &h.path))
            })
            .filter(|h| {
                scope_m
                    .as_ref()
                    .is_none_or(|m| crate::glob::path_matches(m, &h.path))
            })
            .take(limit)
            .collect();
        Ok(filtered)
    }

    /// At most this many terms in a [`MatchProfile`] — a long natural-language question must not
    /// turn into a wall of numbers. The cap is on the TOTAL shown, not per line: anything past it
    /// is counted in [`MatchProfile::omitted`] instead of dropped silently.
    const MATCH_PROFILE_MAX: usize = 10;

    /// Per-query corpus-presence signal: for each distinct term the user typed, how many indexed
    /// CHUNKS contain it. This is a property of the QUERY against the corpus, not of any one hit —
    /// callers emit it once per `search` call, never per result.
    ///
    /// The motivating failure: a query naming both a common word and a specific code (e.g. a
    /// standard number) can rank a document highest purely on the common word, while the specific
    /// part appears nowhere in the corpus — and nothing in a plain hit list says so. This reports
    /// which terms exist and how rare each is; it changes no ranking and filters nothing.
    ///
    /// Frequency comes from the live tantivy term dictionary (`searcher.doc_freq`), the same
    /// instrument `graph::node_index::NodeIndex::doc_freq` uses, and for the same reason: the old
    /// `.glossa/df` sidecar (`gate::df::DfTable`, removed — see its module doc) was rebuilt only on
    /// `kb index --force` or a schema migration, and an incremental pass never decremented it, so
    /// on an incrementally-updated corpus it could describe an older corpus — a term added since
    /// the last full pass would read as frequency zero while actually being indexed, AND it
    /// inflated monotonically over uptime with no self-correction short of a full rebuild. A
    /// displayed number must not be able to lie like that, which is why this (and `DfTable` itself)
    /// reads the live index instead. `doc_freq` has a narrower version of the same shape of error
    /// (see the comment at the call site below), but it only ever reads too HIGH, never too low,
    /// which the old sidecar's zero-while-present failure could do.
    ///
    /// Every word in `query` is split the SAME way indexing splits it (mirrored from
    /// `multilang::TermAnalyzer::terms`, pinned equal to the real index tokenizer by
    /// `term_analyzer_matches_index_pipeline`: split on non-alphanumeric, lowercase, stem).
    /// Deliberately NOT built on `leaf_tokens` (the per-piece helper `search` uses) — see below.
    ///
    /// **Both stemmed forms, not one.** `MultiLangTokenizer::token_stream` decides Russian-or-
    /// English ONCE PER CHUNK BODY (`multilang::is_cyrillic` on the whole text handed to it), so
    /// the exact same Latin word is indexed STEMMED in an all-Latin chunk and UNSTEMMED in a chunk
    /// that happens to also contain Cyrillic text elsewhere. Both analyzed forms are therefore
    /// genuinely present in the term dictionary, keyed by which chunk they came from — committing
    /// to one (as `leaf_tokens`'s per-piece script detection does, deliberately, for RANKING) would
    /// silently miss the other. So for every piece this stems it BOTH ways and, when the two forms
    /// differ, looks up each and reports the larger: never the sum (a stemming collision between
    /// the two readings would double-count, and an overcount here is tolerable while an UNDERCOUNT
    /// is not — see the next paragraph), and never a flag saying which form matched (nothing
    /// downstream acts on that, and the two counts are not independent samples to distinguish).
    ///
    /// This makes the DIRECTION of this function's error asymmetric, and that is the point: a ZERO
    /// means absent under EITHER reading, so it stays fully trustworthy. A POSITIVE is an upper
    /// bound on what any SINGLE query path will actually retrieve: `search`'s `leaf_tokens` still
    /// commits to one form per piece (correctly, for ranking — see its own doc comment), so it can
    /// retrieve strictly less than what a non-zero profile count here reports. That gap is not a
    /// bug in this function; it is a real property of the two-forms index design, exposed rather
    /// than papered over — see `match_profile_finds_either_stemmed_form_across_chunk_scripts`
    /// below, which also pins the companion fact that `search` can come back empty for a term this
    /// function reports as present. For digits the two forms always agree (a stemmer is identity
    /// on them), so this risk only ever touches alphabetic words.
    ///
    /// `doc_freq` on the single-term fast path has its own, UNRELATED reason to read high instead
    /// of exact — see the comment at that call site — but it points the same safe direction: this
    /// function can overcount, never undercount, so its zero is the one thing a caller may lean on;
    /// nothing here authorizes treating a zero as a refusal signal, which stays a separate,
    /// deliberately unbuilt decision.
    ///
    /// A raw whitespace piece that splits into several sub-tokens (rare — e.g. a hyphenated code)
    /// counts chunks containing ALL of them (AND) under each stemmed reading, mirroring
    /// `NodeIndex::doc_freq`: an OR would let one common sub-token swamp the count. Two raw pieces
    /// collapse into one entry only when BOTH their analyzed forms match an already-seen piece (the
    /// first one's raw spelling wins), so duplicates never print twice.
    ///
    /// Ordered rarest-first, capped at [`Self::MATCH_PROFILE_MAX`] terms; anything past the cap is
    /// only counted, not shown (see [`MatchProfile::omitted`]).
    pub fn match_profile(&self, query: &str) -> MatchProfile {
        use rust_stemmers::{Algorithm, Stemmer};
        use tantivy::collector::Count;
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let searcher = self.reader.searcher();
        let ru = Stemmer::create(Algorithm::Russian);
        let en = Stemmer::create(Algorithm::English);
        // One term-dictionary lookup for a single-sub-token key, or one AND query across several —
        // shared by both stemmed readings below.
        let freq_for = |key: &[String]| -> usize {
            if key.len() == 1 {
                // `Searcher::doc_freq` sums each segment's term-dictionary count
                // (`InvertedIndexReader::doc_freq` returns `term_info.doc_freq` as written when
                // that segment was built) WITHOUT consulting the segment's delete bitset. What
                // follows from that is narrower than it first looks, and was measured rather than
                // inferred (`gate::df::tests::deleting_a_segments_only_live_chunk_drops_its_terms_to_zero`):
                // a segment that loses its LAST live chunk is pruned on the next ordinary commit
                // (`SegmentManager::committed_segment_metas` calls `remove_empty_segments`, and
                // `SegmentUpdater::save_metas` calls that on every commit), so its terms drop out
                // at once. The stale case is the PARTIAL one — a chunk deleted or re-indexed out of
                // a segment that still holds other live chunks leaves that segment in place, and
                // its dictionary count stands until the segment is merged. Merges come from segment
                // ACCUMULATION (`LogMergePolicy` merges a level at `min_num_segments`); the
                // delete-ratio trigger needs a ratio > 1.0, which is unreachable, so deletions
                // alone never cause one. So this number is an UPPER BOUND, not an exact
                // count, and only ever errs by being too high, never too low — unrelated to, but
                // the same safe direction as, the two-stemmed-forms choice above. The multi-term
                // AND branch below runs an actual query instead of a dictionary lookup, so it does
                // not share this particular error.
                let t = tantivy::Term::from_field_text(self.fields.body, &key[0]);
                searcher.doc_freq(&t).unwrap_or(0) as usize
            } else {
                let clauses: Vec<(Occur, Box<dyn Query>)> = key
                    .iter()
                    .map(|t| {
                        let q: Box<dyn Query> = Box::new(TermQuery::new(
                            tantivy::Term::from_field_text(self.fields.body, t),
                            IndexRecordOption::Basic,
                        ));
                        (Occur::Must, q)
                    })
                    .collect();
                searcher
                    .search(&BooleanQuery::new(clauses), &Count)
                    .unwrap_or(0)
            }
        };
        let mut seen: HashSet<(Vec<String>, Vec<String>)> = HashSet::new();
        let mut terms: Vec<TermMatch> = Vec::new();
        for piece in query.split_whitespace() {
            // Same word-boundary rule as `SimpleTokenizer`/`TermAnalyzer::terms`: split on
            // anything that is not alphanumeric.
            let subtoks: Vec<String> = piece
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .map(str::to_lowercase)
                .collect();
            if subtoks.is_empty() {
                continue;
            }
            let key_ru: Vec<String> = subtoks.iter().map(|t| ru.stem(t).into_owned()).collect();
            let key_en: Vec<String> = subtoks.iter().map(|t| en.stem(t).into_owned()).collect();
            let identity = (key_ru.clone(), key_en.clone());
            if !seen.insert(identity) {
                continue;
            }
            let chunk_freq = if key_ru == key_en {
                freq_for(&key_en)
            } else {
                freq_for(&key_ru).max(freq_for(&key_en))
            };
            terms.push(TermMatch {
                raw: piece.to_string(),
                chunk_freq,
            });
        }
        // Stable sort: rarest (and therefore most interesting — see MatchProfile's doc comment)
        // reads first; terms tied on frequency keep the order they appeared in the query.
        terms.sort_by_key(|t| t.chunk_freq);
        let omitted = terms.len().saturating_sub(Self::MATCH_PROFILE_MAX);
        terms.truncate(Self::MATCH_PROFILE_MAX);
        MatchProfile { terms, omitted }
    }
}

/// One query term as [`DocIndex::match_profile`] reports it: shown exactly as the user typed it
/// (`raw`), with `chunk_freq` looked up on its analyzed form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermMatch {
    pub raw: String,
    /// How many indexed CHUNKS contain this term — chunks, not documents, because a chunk is what
    /// this index actually stores (never call this a document count; see the ~130-line correction
    /// this repo already made for that exact mistake). An upper bound, not an exact count, for TWO
    /// independent reasons documented on `DocIndex::match_profile`: `doc_freq` can read stale-high
    /// across a segment merge, and this function reports the LARGER of two stemmed readings of the
    /// term. Both reasons only ever push the number UP, never down — so a zero here stays fully
    /// trustworthy (absent under every reading this function tries), while a positive is a ceiling
    /// on what any single `search` call will actually retrieve, not a promise that it will.
    pub chunk_freq: usize,
}

/// A query's corpus-presence signal: which terms exist, and how rare each is. See
/// [`DocIndex::match_profile`] for how it is built and what it deliberately does NOT do (it ranks
/// nothing, filters nothing, and refuses nothing — a separate, not-yet-built decision would have to
/// act on a zero, this type only reports one).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MatchProfile {
    /// Rarest-first, capped at [`DocIndex::MATCH_PROFILE_MAX`].
    pub terms: Vec<TermMatch>,
    /// How many additional distinct analyzed terms exist beyond `terms` above the cap. Zero when
    /// nothing was left out.
    pub omitted: usize,
}

impl MatchProfile {
    /// Plain-text rendering shared by every model-facing surface (the MCP/eval `search` tool text;
    /// the CLI's pretty-mode line is built from the same data, see `cli_fmt`). `None` when the
    /// query analyzed to no terms at all (nothing but punctuation/whitespace) — there is nothing to
    /// report. A zero-frequency term is marked `not in corpus` so it cannot be mistaken for a
    /// small-but-present count.
    pub fn render(&self) -> Option<String> {
        if self.terms.is_empty() {
            return None;
        }
        let parts: Vec<String> = self
            .terms
            .iter()
            .map(|t| {
                if t.chunk_freq == 0 {
                    format!("{}=0 (not in corpus)", t.raw)
                } else {
                    format!("{}={}", t.raw, t.chunk_freq)
                }
            })
            .collect();
        let mut s = format!(
            "match profile (chunks containing each term, rarest first): {}",
            parts.join(", ")
        );
        if self.omitted > 0 {
            s.push_str(&format!(" (+{} more term(s) not shown)", self.omitted));
        }
        Some(s)
    }
}

/// A chunk read by its canonical number, with the numbers of its in-document neighbors.
pub struct ChunkRead {
    pub body: String,
    pub prev: Option<u64>,
    pub next: Option<u64>,
}

impl DocIndex {
    /// Fetch a chunk's stored body by exact (path, ord). Reports the nearest preceding and
    /// following ords that exist for the same document, so the caller can offer "next/previous
    /// chunk" navigation. None if no chunk with that (path, ord) is indexed.
    ///
    /// It scans up to 50 steps in each direction, which today can only ever hit the immediate
    /// neighbour: `write_chunks` deletes the whole path and renumbers its chunks `1..n` by
    /// POSITION in the chunk vector (`:491`, `:500-502`), and every delete in this module is by
    /// the `path` term, i.e. whole-document — so the ordinal space of a path has no holes. (A
    /// blank PDF page produces no chunk, and the next chunk simply takes the next ordinal; page
    /// numbers are a separate address space, see the module docs on `location`.) The scan is kept
    /// as a cheap margin against that invariant changing, not because a hole exists: each step is
    /// an `ord_exists` posting-list probe, so the 49 steps that cannot match cost no document
    /// fetch.
    pub fn read_chunk_by_ord(&self, path: &str, n: u64) -> anyhow::Result<Option<ChunkRead>> {
        let body = match self.ord_body(path, n)? {
            Some(b) => b,
            None => return Ok(None),
        };
        // Scan backward up to 50 steps to find the nearest existing predecessor.
        let prev = {
            let mut found = None;
            let lo = n.saturating_sub(50);
            for k in (lo..n).rev() {
                if k == 0 {
                    break;
                }
                if self.ord_exists(path, k)? {
                    found = Some(k);
                    break;
                }
            }
            found
        };
        // Scan forward up to 50 steps to find the nearest existing successor.
        let next = {
            let mut found = None;
            for k in (n + 1)..=(n + 50) {
                if self.ord_exists(path, k)? {
                    found = Some(k);
                    break;
                }
            }
            found
        };
        Ok(Some(ChunkRead { body, prev, next }))
    }

    /// The exact-(path, ord) query both `ord_body` and `ord_exists` run.
    fn ord_query(&self, path: &str, n: u64) -> tantivy::query::BooleanQuery {
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_text(self.fields.path, path),
                    IndexRecordOption::Basic,
                )),
            ),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_u64(self.fields.ord, n),
                    IndexRecordOption::Basic,
                )),
            ),
        ];
        BooleanQuery::new(clauses)
    }

    /// Whether a chunk with this exact (path, ord) is indexed, WITHOUT fetching its document.
    ///
    /// The neighbour scan in `read_chunk_by_ord` asks this question — twice per read in the body
    /// of a document, up to 100 times if a hole ever appeared in the ordinal space — and asking
    /// it through `ord_body` meant a `searcher.doc()` store fetch plus a body `String` allocation
    /// for each, every one of them discarded by an `.is_some()`. The posting list answers
    /// existence on its own.
    fn ord_exists(&self, path: &str, n: u64) -> anyhow::Result<bool> {
        use tantivy::collector::Count;
        let searcher = self.reader.searcher();
        // `Count`, not `TopDocs`: it needs no ordering (a bare `TopDocs::with_limit` is not a
        // `Collector` until one is chosen) and it scores nothing. At most one document carries a
        // given (path, ord), so counting all matches costs no more than stopping at the first.
        Ok(searcher.search(&self.ord_query(path, n), &Count)? > 0)
    }

    fn ord_body(&self, path: &str, n: u64) -> anyhow::Result<Option<String>> {
        let searcher = self.reader.searcher();
        let top = searcher.search(
            &self.ord_query(path, n),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        match top.first() {
            Some((_score, addr)) => {
                let d: TantivyDocument = searcher.doc(*addr)?;
                Ok(Some(
                    d.get_first(self.fields.body)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                ))
            }
            None => Ok(None),
        }
    }

    /// Resolve chunk number `n` to the `file_type` string stored in the index for `path`.
    /// Mirrors `location_for_ord` but returns the file_type field instead of location.
    /// Returns `None` when no chunk with that (path, ord) pair is indexed.
    pub fn file_type_for_ord(&self, path: &str, n: u64) -> anyhow::Result<Option<String>> {
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let searcher = self.reader.searcher();
        let clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_text(self.fields.path, path),
                    IndexRecordOption::Basic,
                )),
            ),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_u64(self.fields.ord, n),
                    IndexRecordOption::Basic,
                )),
            ),
        ];
        let top = searcher.search(
            &BooleanQuery::new(clauses),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        match top.first() {
            Some((_score, addr)) => {
                let d: TantivyDocument = searcher.doc(*addr)?;
                Ok(Some(
                    d.get_first(self.fields.file_type)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                ))
            }
            None => Ok(None),
        }
    }

    /// Resolve chunk number `n` to the RENDERED location for `path` — `Chapter 2 > Limits`, not
    /// the `["Chapter 2","Limits"]` now held in the store. Mirrors `ord_body` but returns the
    /// location field instead of the body. `None` when no chunk with that (path, ord) is indexed.
    ///
    /// Rendering here rather than at the callers is load-bearing: every consumer compares this
    /// string against a location a human or a dataset wrote (`eval::gepa` matches it against a
    /// gold location and records it as a resolved reference), so handing back the stored JSON
    /// would make every nested location stop matching with nothing failing.
    pub fn location_for_ord(&self, path: &str, n: u64) -> anyhow::Result<Option<String>> {
        Ok(self.location_of(path, n)?.map(|l| l.display()))
    }

    /// The structured location for `path`'s chunk `n`, as it was written. The one caller that
    /// wants the structure rather than the rendering is the round-trip test — the reason the
    /// stored form is structured at all is that `display()` cannot be undone.
    fn location_of(&self, path: &str, n: u64) -> anyhow::Result<Option<Location>> {
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let searcher = self.reader.searcher();
        let clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_text(self.fields.path, path),
                    IndexRecordOption::Basic,
                )),
            ),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_u64(self.fields.ord, n),
                    IndexRecordOption::Basic,
                )),
            ),
        ];
        let top = searcher.search(
            &BooleanQuery::new(clauses),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        match top.first() {
            Some((_score, addr)) => {
                let d: TantivyDocument = searcher.doc(*addr)?;
                Ok(Some(stored_location(&d, self.fields.location)))
            }
            None => Ok(None),
        }
    }

    /// Probe whether chunk `n` exists for `path`, without resolving its location label.
    /// Same (path, ord) query as `location_for_ord`, but skips the document fetch entirely
    /// for callers that only ever asked "does this chunk exist?" through that function.
    pub fn chunk_exists(&self, path: &str, n: u64) -> anyhow::Result<bool> {
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let searcher = self.reader.searcher();
        let clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_text(self.fields.path, path),
                    IndexRecordOption::Basic,
                )),
            ),
            (
                Occur::Must,
                Box::new(TermQuery::new(
                    tantivy::Term::from_field_u64(self.fields.ord, n),
                    IndexRecordOption::Basic,
                )),
            ),
        ];
        let top = searcher.search(
            &BooleanQuery::new(clauses),
            &TopDocs::with_limit(1).order_by_score(),
        )?;
        Ok(!top.is_empty())
    }

    /// Return `true` iff the index contains at least one chunk whose `path` field equals `path`.
    /// Used by `graph_upsert` to reject hallucinated `source_path` values.
    pub fn has_document(&self, path: &str) -> anyhow::Result<bool> {
        use tantivy::query::TermQuery;
        let searcher = self.reader.searcher();
        let q = TermQuery::new(
            tantivy::Term::from_field_text(self.fields.path, path),
            IndexRecordOption::Basic,
        );
        let top = searcher.search(&q, &TopDocs::with_limit(1).order_by_score())?;
        Ok(!top.is_empty())
    }

    /// The stored `file_type` of the first chunk indexed under `path`, or `None` if no chunk has
    /// that exact path. Tells a notebook note chunk (`file_type == "note"`) from a corpus document,
    /// and reads the type of a note's owner document. Mirrors `last_chunk_ord`'s single-term lookup.
    pub fn file_type_of(&self, path: &str) -> anyhow::Result<Option<String>> {
        use tantivy::query::TermQuery;
        let searcher = self.reader.searcher();
        let q = TermQuery::new(
            tantivy::Term::from_field_text(self.fields.path, path),
            IndexRecordOption::Basic,
        );
        let top = searcher.search(&q, &TopDocs::with_limit(1).order_by_score())?;
        match top.first() {
            Some((_score, addr)) => {
                let d: TantivyDocument = searcher.doc(*addr)?;
                Ok(d.get_first(self.fields.file_type)
                    .and_then(|v| v.as_str())
                    .map(str::to_string))
            }
            None => Ok(None),
        }
    }

    /// The corpus document a notebook note belongs to: the longest `/`-prefix of `rel` that is
    /// itself an indexed, non-note document (the note's mirror directory). `None` for corpus
    /// paths, paths with no indexed prefix, or paths whose only indexed prefix is another note.
    /// Equivalent to the index-authority rule in `crate::notebook::paths::split_notebook_path`.
    pub fn note_owner(&self, rel: &str) -> anyhow::Result<Option<String>> {
        for (i, _) in rel.match_indices('/').rev() {
            let candidate = &rel[..i];
            if self.has_document(candidate)? && self.file_type_of(candidate)? != Some("note".into())
            {
                return Ok(Some(candidate.to_string()));
            }
        }
        Ok(None)
    }

    /// The largest chunk number (`ord`) indexed for `path`, or `None` if no chunk exists for that
    /// exact path. Lets a failed `read` report the document's valid range instead of a dead end.
    pub fn last_chunk_ord(&self, path: &str) -> anyhow::Result<Option<u64>> {
        use tantivy::collector::DocSetCollector;
        use tantivy::query::TermQuery;
        let searcher = self.reader.searcher();
        let q = TermQuery::new(
            tantivy::Term::from_field_text(self.fields.path, path),
            IndexRecordOption::Basic,
        );
        let mut max: Option<u64> = None;
        for addr in searcher.search(&q, &DocSetCollector)? {
            let d: TantivyDocument = searcher.doc(addr)?;
            if let Some(ord) = d.get_first(self.fields.ord).and_then(|v| v.as_u64()) {
                max = Some(max.map_or(ord, |m| m.max(ord)));
            }
        }
        Ok(max)
    }

    /// Agent-supplied path → canonical index key. Fast exact hit, else [`Self::resolve_path`].
    pub fn canonical_document_path(&self, input: &str) -> Option<String> {
        // Read/section tools print a chunk as `path #ord · label`; when the model
        // reuses that path in graph_upsert it arrives as `path#ord`. Strip the
        // trailing `#<ord>` anchor so a real document still resolves — the exact and
        // tolerant matches below keep the hallucination guard (a stripped path that
        // is not indexed still returns None).
        let input = strip_section_anchor(input);
        let input = input.as_str();
        if self.has_document(input).unwrap_or(false) {
            return Some(input.to_string());
        }
        if let Some(p) = self.resolve_path(input).ok().flatten() {
            return Some(p);
        }
        // `glossary` prints an ungrounded reasoning node's owner document as `@<path>` (the
        // node has no chunk anchor, so the source path is its only pointer). The model copies
        // that sigil verbatim into read/graph_upsert. Retry once with a leading `@` stripped —
        // but only as a fallback, AFTER the exact/tolerant matches above, so a document whose
        // real path genuinely begins with `@` (e.g. `@types/foo.md`) still resolves first.
        if let Some(stripped) = input.strip_prefix('@') {
            if self.has_document(stripped).unwrap_or(false) {
                return Some(stripped.to_string());
            }
            return self.resolve_path(stripped).ok().flatten();
        }
        None
    }

    /// Resolve a possibly-mangled `input` path to the real indexed path by collapsing runs of
    /// whitespace and underscores (the model routinely turns a document's double space into a
    /// single one, or swaps spaces for underscores, when copying a path) and stripping spurious
    /// leading path segments (e.g. a corpus-folder prefix the model prepends even though search
    /// results omit it). Returns the exact path only when exactly one indexed document matches —
    /// never guesses between ambiguous candidates.
    pub fn resolve_path(&self, input: &str) -> anyhow::Result<Option<String>> {
        /// Normalize path separators: collapse runs of `/` or `\` into one,
        /// replace with host OS separator.
        fn normalize_path(s: &str) -> String {
            let mut out = String::with_capacity(s.len());
            let mut chars = s.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '\\' || c == '/' {
                    // Skip any following separators (collapse runs)
                    while chars.peek() == Some(&'\\') || chars.peek() == Some(&'/') {
                        chars.next();
                    }
                    // Emit the host separator
                    #[cfg(windows)]
                    out.push('\\');
                    #[cfg(not(windows))]
                    out.push('/');
                } else {
                    out.push(c);
                }
            }
            out
        }
        fn norm(s: &str) -> String {
            // Normalize separators first, then collapse runs of whitespace AND underscores
            // to a single space. A corpus that mixes spaced and underscored filenames (e.g. a
            // spaced PDF sitting next to underscore-named HTML/PNG siblings) leads the model to
            // "regularize" one style into the other when copying a path, so treat `_` and space
            // as equivalent. Applied to both the input and every stored path, so the fold is
            // symmetric; `match_normalized` still resolves only when exactly one document
            // matches, so this never guesses between two names that differ only by `_` vs space.
            let normalized = normalize_path(s);
            let mut out = String::with_capacity(normalized.len());
            let mut prev_ws = false;
            for c in normalized.chars() {
                if c.is_whitespace() || c == '_' {
                    if !prev_ws && !out.is_empty() {
                        out.push(' ');
                    }
                    prev_ws = true;
                } else {
                    out.push(c);
                    prev_ws = false;
                }
            }
            out.trim().to_string()
        }
        fn match_normalized(
            idx: &DocIndex,
            target: &str,
            norm: &impl Fn(&str) -> String,
        ) -> anyhow::Result<Option<String>> {
            let mut seen = std::collections::HashSet::new();
            let mut matches: Vec<String> = Vec::new();
            idx.iter_chunks(|path, _ord, _ft, _body| {
                if seen.insert(path.to_string()) && norm(path) == target {
                    matches.push(path.to_string());
                }
            })?;
            Ok(if matches.len() == 1 {
                matches.pop()
            } else {
                None
            })
        }
        if let Some(p) = match_normalized(self, &norm(input), &norm)? {
            return Ok(Some(p));
        }
        let segments: Vec<&str> = input.split(['\\', '/']).filter(|s| !s.is_empty()).collect();
        for i in 1..segments.len() {
            let stripped = segments[i..].join("\\");
            if let Some(p) = match_normalized(self, &norm(&stripped), &norm)? {
                return Ok(Some(p));
            }
        }
        Ok(None)
    }
}

/// Strip a trailing section anchor (`#<ord>`, optionally followed by ` · label`) that
/// the read/section tools append when printing a chunk, so `doc.docx#3` collapses to
/// `doc.docx`. Only a `#` immediately followed by a digit counts as an anchor — a `#`
/// that is part of the real filename (e.g. `C#_notes.md`) is left untouched.
pub(crate) fn strip_section_anchor(input: &str) -> String {
    match input.rfind('#') {
        Some(h) if input[h + 1..].starts_with(|c: char| c.is_ascii_digit()) => {
            input[..h].trim_end().to_string()
        }
        _ => input.to_string(),
    }
}

/// The configured roots' IDENTITY, sorted: `(label, absolute path)` pairs. What a manifest records
/// so a later pass can tell the set changed, and what the dirsig carries so the freshness gate
/// cannot be passed by a changed set.
///
/// The path is half of it. A label-only comparison misses a root that keeps its label and changes
/// its path — the set reads as unchanged while the old path's documents sit under the keys the new
/// path now writes. Sorted because the caller's order is not meaningful, and an unsorted comparison
/// would re-walk a corpus over a re-ordering that changed nothing.
/// The key prefix a label contributes to every document key it owns. Empty for the unlabeled root,
/// whose documents are keyed by their bare relative path.
fn label_key_prefix(label: &str) -> String {
    if label.is_empty() {
        String::new()
    } else {
        format!("{label}/")
    }
}

/// The dirsig key prefix a label's corpus directories carry — see `collect_dir_mtimes`, which
/// builds them as `c:<label>:<rel>`, and `c:<rel>` for the unlabeled root.
fn dirsig_corpus_prefix(label: &str) -> String {
    if label.is_empty() {
        "c:".to_string()
    } else {
        format!("c:{label}:")
    }
}

/// `key` with the prefix `from` replaced by `to`, or `None` when it does not carry `from`.
///
/// A literal prefix match, with `from` already carrying its trailing separator. A label is one path
/// segment (`root::label_is_path_safe`), so `split_once('/')` would also work on today's keys — this
/// form is used because it says what it means and stays correct if the key shape ever grows a
/// segment. An empty `from` matches every key, which is why no rename is allowed to have one.
fn repoint_key(key: &str, from: &str, to: &str) -> Option<String> {
    key.strip_prefix(from).map(|rest| format!("{to}{rest}"))
}

/// Move the notes mirror of a renamed label. A note lives at `.glossa/notes/<doc key>/<file>`, so a
/// label owns the subtree named after it and the rename is one directory rename.
///
/// Both labels are non-empty and path-safe by the time this runs — `pending_label_renames` admits
/// neither the unlabeled root nor a label with a component that leaves its own directory, and this
/// is the step that makes the second rule load-bearing: it is a directory rename, so a label that
/// could address the parent would move something that is not ours.
fn rename_notes_mirror(state_base: &Path, old: &str, new: &str) -> anyhow::Result<()> {
    debug_assert!(!old.is_empty() && !new.is_empty());
    debug_assert!(crate::root::label_is_path_safe(old) && crate::root::label_is_path_safe(new));
    let notes = state_base.join(".glossa").join("notes");
    if !notes.is_dir() {
        return Ok(());
    }
    let src = notes.join(old);
    // Already moved by an interrupted earlier attempt, or this label never had notes. Either way
    // there is nothing to do, which is what makes re-running the rename a no-op here.
    if !src.is_dir() {
        return Ok(());
    }
    let dst = notes.join(new);
    anyhow::ensure!(
        !dst.exists(),
        "cannot rename the corpus root to {new}: its notes mirror already exists at {}",
        dst.display()
    );
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).context("create the new label's notes parent")?;
    }
    std::fs::rename(&src, &dst).context("rename the notes mirror")
}

/// Repoint the directory signature for a set of label renames, and re-stamp the identity it records.
///
/// Best-effort on the read: the dirsig is a cache, and a pass that cannot read it re-diffs and
/// settles it. What must NOT happen is leaving it keyed by labels that are gone — a departed `c:`
/// key reads as a removed directory and takes the whole corpus with it.
fn rewrite_dirsig_for_renames(
    state_base: &Path,
    renames: &[(String, String)],
    identity: &[(String, String)],
) {
    let Some(map) = read_dirsig(state_base) else {
        return;
    };
    // Per rename: the corpus prefix, the label's own notes key, and the notes prefix beneath it.
    let rules: Vec<(String, String, String, String, String, String)> = renames
        .iter()
        .map(|(old, new)| {
            (
                dirsig_corpus_prefix(old),
                dirsig_corpus_prefix(new),
                format!("n:{old}"),
                format!("n:{new}"),
                format!("n:{}", label_key_prefix(old)),
                format!("n:{}", label_key_prefix(new)),
            )
        })
        .collect();
    let mut next: BTreeMap<String, DirSig> = BTreeMap::new();
    for (key, sig) in map {
        let mut moved = None;
        for (cfrom, cto, ndir_from, ndir_to, nfrom, nto) in &rules {
            if let Some(k) = repoint_key(&key, cfrom, cto) {
                moved = Some(k);
                break;
            }
            if &key == ndir_from {
                moved = Some(ndir_to.clone());
                break;
            }
            if let Some(k) = repoint_key(&key, nfrom, nto) {
                moved = Some(k);
                break;
            }
        }
        next.insert(moved.unwrap_or(key), sig);
    }
    // The identity entry is a hash, not a key, so no rewrite above reaches it — and leaving the old
    // hash would make the very next pass read the root set as changed and fall back to the full
    // walk, which is the cost this whole operation exists to avoid.
    next.insert("r:".to_string(), root_identity_sig_of(identity));
    write_dirsig(state_base, &next);
}

/// Repoint every manifest key that carries `from` so it carries `to`.
fn repoint_manifest_keys(manifest: &mut Manifest, from: &str, to: &str) {
    let repoint = |k: String| -> String { repoint_key(&k, from, to).unwrap_or(k) };
    manifest.files = std::mem::take(&mut manifest.files)
        .into_iter()
        .map(|(k, v)| (repoint(k), v))
        .collect();
    manifest.notes = std::mem::take(&mut manifest.notes)
        .into_iter()
        .map(|(k, v)| (repoint(k), v))
        .collect();
    // `(src, raw_target)`: the source is a document key and moves; the target is the link text as
    // the document wrote it, which a rename does not change.
    for (src, _) in manifest.unresolved_links.iter_mut() {
        if let Some(next) = repoint_key(src, from, to) {
            *src = next;
        }
    }
}

/// Carry out every label rename the configuration asks for, and return the manifest recording the
/// new identity — SAVED by this function, because the manifest write is the last step.
///
/// Nothing is re-extracted: a label rename moves the label half of every document key and leaves the
/// documents, their text and their meaning untouched. The five stores that embed a key are rewritten
/// in place — tantivy (documents AND notes), `graph.sqlite`, the notes mirror, the dirsig and the
/// manifest.
///
/// **The ordering is the crash-safety argument, and the manifest goes LAST because the manifest is
/// the detector.** While it still records the old label, a re-run finds the same rename pending and
/// redoes it — and every earlier step is a no-op the second time: no key carries the old prefix, no
/// row matches it, the notes directory is already moved. So a crash before the manifest write leaves
/// a state the next pass finishes, and one after it leaves the finished state. No shared transaction
/// is needed, and none exists: an index commit, a sqlite transaction, a directory rename and two
/// JSON files cannot be committed together.
///
/// Callers must hold the index lock. A freshen interleaving here would see the new label on disk
/// against the old one in the manifest and call the whole corpus `added` — the exact failure this
/// replaces.
fn apply_label_renames_locked(
    roots: &[crate::root::Root],
    state_base: &Path,
    mut manifest: Manifest,
    idx: &DocIndex,
    graph: &crate::graph::store::GraphStore,
) -> anyhow::Result<Manifest> {
    let identity = root_identity(roots);
    let renames = manifest.pending_label_renames(&identity);
    if renames.is_empty() {
        return Ok(manifest);
    }
    let shown = |l: &str| {
        if l.is_empty() {
            "<unlabeled>".to_string()
        } else {
            l.to_string()
        }
    };
    for (old, new) in &renames {
        let t0 = std::time::Instant::now();
        let from = label_key_prefix(old);
        let to = label_key_prefix(new);
        let chunks = idx.rename_key_prefix(&from, &to)?;
        let nodes = graph.rename_key_prefix(&from, &to)?;
        rename_notes_mirror(state_base, old, new)?;
        repoint_manifest_keys(&mut manifest, &from, &to);
        tracing::info!(
            old = %shown(old),
            new = %shown(new),
            chunks,
            nodes,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "corpus root renamed in place; nothing was re-extracted"
        );
    }
    manifest.root_identity = identity;
    manifest.save(state_base)?;
    // AFTER the manifest, and this order is load-bearing in the other direction from every step
    // above. The dirsig is not a store the rename has to move, it is the gate both freshness faces
    // consult BEFORE they scan anything: a dirsig already re-stamped with the new identity, over a
    // manifest still recording the old label, reads as "nothing changed" — and then the rename
    // never finishes, because no pass ever looks again. Left stale instead, it costs the next pass
    // one full walk against a manifest that already matches the disk, which settles it.
    rewrite_dirsig_for_renames(state_base, &renames, &manifest.root_identity);
    Ok(manifest)
}

fn root_identity(roots: &[crate::root::Root]) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = roots
        .iter()
        .map(|r| {
            (
                r.label.clone(),
                abs_root(&r.path).to_string_lossy().into_owned(),
            )
        })
        .collect();
    v.sort();
    v
}

/// The identity to record, leaving a frozen label's previous pair in place.
///
/// A label is frozen when this pass did not re-extract from the path now configured for it — held
/// as a possibly-unmounted share, or a re-point suppressed because the new path does not resolve.
/// Advancing it anyway makes the record claim a directory the retained signatures never came from,
/// and the next pass then finds nothing to be suspicious about: a label aimed at an unreachable B
/// is correctly held, the record says B regardless, and when B appears with signatures that happen
/// to match, the old directory's text is served under a label naming the new one.
fn advance_root_identity(
    previous: &[(String, String)],
    roots: &[crate::root::Root],
    frozen: &[String],
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = root_identity(roots)
        .into_iter()
        .map(|(label, path)| {
            if frozen.contains(&label) {
                previous
                    .iter()
                    .find(|(l, _)| l == &label)
                    .cloned()
                    .unwrap_or((label, path))
            } else {
                (label, path)
            }
        })
        .collect();
    out.sort();
    out
}

/// The dirsig entry that carries [`root_identity`], so the "has anything changed" gate covers the
/// ROOT SET as well as the directories.
///
/// Both freshness faces return early when the stored dirsig equals the current map, before any scan
/// — so without this, a root set change had to be noticed by the scan that the gate can skip.
/// Keyed `r:`, which [`diff_corpus_dirs`] filters out (it takes `c:` only), so the entry changes the
/// equality test and nothing else: it never appears as a changed, added or removed directory.
fn root_identity_sig(roots: &[crate::root::Root]) -> DirSig {
    root_identity_sig_of(&root_identity(roots))
}

/// [`root_identity_sig`] over an identity already computed — the form the save path needs, because
/// what it must persist is the identity it RECORDED (frozen labels and all), not the configured one.
fn root_identity_sig_of(identity: &[(String, String)]) -> DirSig {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    identity.hash(&mut h);
    DirSig {
        mtime_nanos: h.finish() as u128,
        files: identity.len() as u64,
    }
}

/// Make sure a type whitelist governs this pass, writing the default one if nothing does yet.
///
/// The walk has always honoured `.ignore`; nothing created it except `kb index`. So a host that
/// embeds the library and never runs the CLI indexed **every file type as text** — an installer, a
/// disk image, a database file, read as a document — with no error and no way to notice but the
/// results. One embedder carried this invariant in two places of their own code, because there was
/// no other home for it; that is the report this fixes, not a convenience they asked for.
///
/// Called from both locked passes rather than from `DocIndex::open_or_create_at`, which would be
/// the single chokepoint but is also what a READER opens: seeding writes a file into the state
/// directory, and a reader process must not write there. Both passes already hold `index.lock`,
/// which is where a write belongs.
///
/// Costs two `exists()` per root, paid only by a pass that is already going to walk and extract —
/// the "nothing changed" path returns before either pass is entered.
fn ensure_type_whitelist(roots: &[crate::root::Root], state_base: &Path) {
    for r in roots {
        if let Some(p) = crate::default_ignore::seed_if_absent(&r.path, state_base) {
            // Said once, at the level a host's log keeps: it changes which files the corpus
            // contains, and an operator who never asked for a whitelist should learn it exists.
            tracing::info!(
                path = %p.display(),
                "wrote the default type whitelist beside the index; edit it to tune what is indexed"
            );
            // `.glossa/` is per state base, so one file governs every root — the first write is
            // the only one, and the rest of the loop would no-op anyway.
            return;
        }
    }
}

/// Why a full rebuild refused to run: these corpus roots could not be read.
///
/// Carried as a typed CAUSE under the same `anyhow::Error` the refusal has always been — not as a
/// field on [`IndexStats`], and not as a new success variant. A refusal is an `Err`, so there are
/// no statistics to hang a field on, and turning it into `Ok(IndexStats { .. })` would tell every
/// caller that does not inspect the field that the pass ran and moved nothing. It did not run. That
/// is the same lie [`crate::index::freshen::Outcome::Contended`] exists to avoid by not being `Ran`
/// with zeroes, and it was an embedder who caught the proposal to make it here.
///
/// A caller that ignores it sees exactly what it saw before — the signature is unchanged and
/// [`std::fmt::Display`] reproduces the message verbatim. A caller that wants the roots does
/// `err.downcast_ref::<RebuildDeclined>()` and gets labels instead of a string to parse. The
/// message's wording is therefore load-bearing twice over, and
/// `the_refusal_message_is_reproduced_verbatim_by_the_typed_cause` pins it: a future edit to one
/// without the other would silently break whichever consumer reads the way the editor did not.
///
/// **Labels only, deliberately.** The paths and the OS error text go to the log, never in here: this
/// error crosses the MCP boundary verbatim, and an absolute root path with an OS reason frequently
/// names an account or a host. `total` is a count, not an address, and is here because the message
/// says "N of M".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildDeclined {
    /// Labels of the roots that could not be read, with an empty label already rendered as
    /// `<unlabeled>` — the same spelling the message has always used.
    pub unreadable: Vec<String>,
    /// How many roots the corpus has in total: the `M` in "N of M".
    pub total: usize,
}

impl std::fmt::Display for RebuildDeclined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "refusing a full rebuild while {} of {} corpus roots cannot be read ({}) — a rebuild starts from an empty manifest, so those roots' documents would be dropped from the index with nothing left to compare against. Restore access, or drop the root from the corpus if it is meant to be gone; the log names each one.",
            self.unreadable.len(),
            self.total,
            self.unreadable.join(", ")
        )
    }
}

impl std::error::Error for RebuildDeclined {}

// `Clone` so an orchestrator can report the same statistics to more than one consumer (a gauge and
// a caller) without moving them; it is a handful of counters, not a resource.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct IndexStats {
    pub added: usize,
    pub removed: usize,
    pub unchanged: usize,
    /// Files that were reached but failed to extract (corrupt/unreadable), as `(path, error)`. The
    /// pass continues past them; the CLI prints this list at the end so they aren't lost in scroll.
    pub errors: Vec<(String, String)>,
    /// Files whose read failed transiently (per `is_transient`) even after `with_read_retry`
    /// exhausted its retries — NOT counted in `errors`/`unchanged`: the manifest sig is reverted
    /// (old file) or dropped (new file) so the file is retried on the next pass, and its dir's
    /// dirsig is held back (see `index_dir_at_locked`'s `unsettled_extra`).
    pub transient_failures: usize,
    /// Files whose read failed permanently (bad CFB/PDF, `InvalidData`, `PermissionDenied`,
    /// `NotFound` mid-read) — the current sig stays in `next.files`, so the file is treated as
    /// unchanged and NOT retried next pass (matches today's bad-.doc skip). A duplicate of the same
    /// path also lands in `errors` (for the CLI's end-of-run error summary).
    pub permanent_skips: usize,
    /// Roots currently held back by the empty-mount guard (Task 8's `delta.empty_mount_roots`),
    /// i.e. a previously-populated root whose walk this pass came back suspiciously empty. A gauge,
    /// not a cumulative count — reflects this pass's snapshot so callers (`GlossaServer::freshen_now`)
    /// can overwrite rather than accumulate.
    pub empty_mount_holds: usize,
    /// Directories this pass held back from the dirsig because a file it indexed moved under it, or
    /// was written seconds ago and may still be mid-copy.
    ///
    /// Its neighbours are already visible — the empty-mount guard has `empty_mount_holds`, the
    /// budget has `deadline_held_dirs` — and this one was not, so a corpus whose directories keep
    /// being held looked identical to one that had settled. A hold is correct behaviour, not a
    /// fault, but a RECURRING hold is why a pass keeps taking the index lock every tick: a held
    /// directory cannot match the stored dirsig, so the next pass cannot take the fast path.
    pub unsettled_holds: usize,
    /// Corpus roots this pass walked with NO type whitelist, because the root carries an ignore
    /// file of its own (`walk::state_ignore` steps aside for those -- see its comment for why).
    ///
    /// A gauge for a fact that is otherwise invisible and easy to read backwards: two folders with
    /// identical content are indexed by different rules depending on whether a dotfile sits in the
    /// root, and nothing said which happened. A project working copy always carries `.gitignore`,
    /// so it gets everything its own file does not exclude -- including types with no extractor,
    /// read as plain text. That is a deliberate decision (your rules win), but an operator seeing
    /// a surprising document count deserves to know which rule was in force.
    pub unfiltered_roots: usize,
    /// Files the type whitelist EXCLUDED this pass.
    ///
    /// The other half of the same invisible fact, and the one a user actually hits: a folder of
    /// `.json` exports or configuration is added, the add succeeds, and the corpus simply contains
    /// nothing from it. `added: 0` alone reads as "indexed, nothing to find" where the truth is
    /// "every file in it was filtered" — the same inverted answer this engine keeps producing, and
    /// the embedding host reported it from a real customer on 2026-12-21.
    ///
    /// Deliberately NOT folded into [`IndexStats::unfiltered_roots`], and the pairing is the point:
    /// zero-filtered-with-a-whitelist and zero-filtered-because-there-was-none are opposite
    /// diagnoses. Reporting them as one number would say "nothing was filtered" in a confident tone
    /// about a corpus where filtering was never attempted — which is how the first version of this
    /// gauge would have been wrong.
    pub filtered_by_type: usize,
    /// True when the pass did not run at all because a peer held `index.lock`.
    ///
    /// Without it, `index_dir_at`'s skip-on-contention returns `IndexStats::default()`, which is a
    /// success indistinguishable from "ran, found nothing" — and the MCP `index` tool renders that
    /// to someone who ASKED for a pass as "indexed: 0 added, 0 removed, 0 unchanged". Every other
    /// field here is a count of work done; this one says whether any was attempted, so a caller can
    /// tell "nothing to do" from "did not look".
    pub contended: bool,
}

pub fn file_sig(path: &Path) -> anyhow::Result<FileSig> {
    #[cfg(test)]
    if let Some(e) = read_fault::take_stat(path) {
        return Err(anyhow::Error::from(e).context("file_sig (injected)"));
    }
    let md = std::fs::metadata(path)?;
    let mtime_secs = md
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok(FileSig {
        mtime_secs,
        size: md.len(),
    })
}

/// Returned when a pass unwound because its caller asked it to stop.
///
/// A distinct type rather than a string so the boundary can tell it from a real failure: an
/// unwinding pass must NOT be reported as "passes are failing", which is a diagnosis an operator
/// acts on and a flag that does not clear itself. Carried through `anyhow` and recognised by
/// `downcast_ref`, so no signature has to change its error type.
///
/// **What "wrote nothing" covers, exactly:** the tantivy index, the manifest and the dirsig are
/// untouched, so the corpus state a later pass diffs against is exactly what it was. The GRAPH is
/// the exception -- auto nodes and edges are written per document under SQLite autocommit before
/// the index commit -- and it self-heals on the next pass. See the cancellation check in the
/// extraction loop for why that is not fixed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the pass was cancelled before it wrote anything")
    }
}

impl std::error::Error for Cancelled {}

/// Did this error come from a cancellation rather than a failure?
pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Cancelled>().is_some()
}

/// A caller's "stop now" signal, checked at the three points a pass can unwind safely.
///
/// A closure rather than an `&AtomicBool` for one reason: a test can hand over one that trips on
/// the Nth call, which makes each of the three check points reachable deterministically. Production
/// passes a closure over an atomic.
pub type CancelCheck<'a> = Option<&'a (dyn Fn() -> bool + Sync)>;

/// True when the caller has asked the pass to stop.
fn cancelled(c: CancelCheck<'_>) -> bool {
    c.is_some_and(|f| f())
}

/// Test-only fault-injection seam for the two read primitives `index_file_into` uses: `file_sig`
/// (stat) and `extract_file`'s body read. Separate STAT/READ maps so arming one does not trip the
/// other within a single `index_file_into` call (which stats then reads). This is the single
/// injection mechanism reused by the network-read-resilience test suite — no other seam is
/// introduced anywhere else.
#[cfg(test)]
pub(crate) mod read_fault {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    #[derive(Clone)]
    struct Armed {
        remaining: u32,
        kind: io::ErrorKind,
        errno: Option<i32>,
    }
    // Process-global, not thread-local: a batch computes signatures and extracts on a pool, so the
    // stat a test arms is taken on a thread the test never touched. Thread-local maps made every
    // injected fault a coin flip on whether the work item happened to stay on the calling thread —
    // which is why the blip tests passed on one CI platform and failed on another.
    //
    // Tests run in parallel against this map, and that is safe only because an armed key is an
    // ABSOLUTE path inside the test's own tempdir: two tests cannot name the same one. `clear()`
    // keeps that property by removing only what the calling thread armed.
    static STAT: Mutex<Option<HashMap<PathBuf, Armed>>> = Mutex::new(None);
    static READ: Mutex<Option<HashMap<PathBuf, Armed>>> = Mutex::new(None);
    thread_local! {
        static MINE: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
    }
    fn with<T>(
        map: &'static Mutex<Option<HashMap<PathBuf, Armed>>>,
        f: impl FnOnce(&mut HashMap<PathBuf, Armed>) -> T,
    ) -> T {
        let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(HashMap::new))
    }
    /// The path shape production will stat: `DocIndex::open_or_create_at` canonicalizes each root
    /// through `abs_root`, so it stats `<canonical root>/<rel>` while a test arms the path it built
    /// from `tempdir()`. On a Windows runner those differ — `TEMP` comes back with an 8.3 short
    /// component (`RUNNER~1`) and canonicalization returns the long one — so an unnormalized key
    /// was never found and the fault never fired. On Linux the two spellings coincide, which is why
    /// only one platform showed it.
    ///
    /// The parent is normalized rather than the file: a fault may be armed for a path that does not
    /// exist (that is the point of the absence tests), and `abs_root` falls back to its input when
    /// canonicalization fails.
    fn key(abs: &Path) -> PathBuf {
        match (abs.parent(), abs.file_name()) {
            (Some(p), Some(n)) => super::abs_root(p).join(n),
            _ => abs.to_path_buf(),
        }
    }
    fn take(map: &'static Mutex<Option<HashMap<PathBuf, Armed>>>, abs: &Path) -> Option<io::Error> {
        with(map, |m| {
            // Nothing armed is the overwhelmingly common case: answer it without the canonicalize
            // syscall `key` would cost on every stat of every test.
            if m.is_empty() {
                return None;
            }
            let a = match m.contains_key(abs) {
                true => m.get_mut(abs)?,
                false => m.get_mut(&key(abs))?,
            };
            if a.remaining == 0 {
                return None;
            }
            a.remaining -= 1;
            Some(match a.errno {
                Some(e) => io::Error::from_raw_os_error(e),
                None => io::Error::from(a.kind),
            })
        })
    }
    fn arm(
        map: &'static Mutex<Option<HashMap<PathBuf, Armed>>>,
        abs: &Path,
        k: u32,
        kind: io::ErrorKind,
        errno: Option<i32>,
    ) {
        let k_path = key(abs);
        with(map, |m| {
            m.insert(
                k_path.clone(),
                Armed {
                    remaining: k,
                    kind,
                    errno,
                },
            );
        });
        MINE.with(|v| v.borrow_mut().push(k_path));
    }
    /// Arm the next `k` STATs of `abs` to fail (consulted in `file_sig`).
    pub fn arm_stat(abs: &Path, k: u32, kind: io::ErrorKind, errno: Option<i32>) {
        arm(&STAT, abs, k, kind, errno);
    }
    /// Arm the next `k` body READs of `abs` to fail (consulted in `extract_file`).
    pub fn arm_read(abs: &Path, k: u32, kind: io::ErrorKind, errno: Option<i32>) {
        arm(&READ, abs, k, kind, errno);
    }
    pub fn take_stat(abs: &Path) -> Option<io::Error> {
        take(&STAT, abs)
    }
    pub fn take_read(abs: &Path) -> Option<io::Error> {
        take(&READ, abs)
    }
    /// Disarm what THIS thread armed (call at end of each test). It cannot wipe the whole map: a
    /// sibling test running in parallel may have a fault armed and not yet consumed.
    pub fn clear() {
        let mine = MINE.with(|v| std::mem::take(&mut *v.borrow_mut()));
        for p in mine {
            with(&STAT, |m| m.remove(&p));
            with(&READ, |m| m.remove(&p));
        }
    }
}

/// Test-only seam for `scan_scoped_delta_at`'s per-dir loop: forces the SAME "stop between dirs"
/// behavior the real `deadline` produces, but keyed off a dir COUNT instead of wall-clock time.
/// A real-Instant deadline can't deterministically land "after dir 1, before dir 2" in a test —
/// both are near-instant operations on a tiny temp dir, so any window tight enough to split them
/// is also tight enough to flake under CI scheduling jitter. This makes a genuine partial
/// truncation (some dirs actually, fully scanned; others held back) reproducible without a race,
/// for exercising per-root logic (e.g. the empty-mount guard) that depends on WHICH dirs were
/// scanned vs held, not on why.
#[cfg(test)]
pub(crate) mod deadline_fault {
    use std::cell::Cell;
    thread_local! {
        static AFTER: Cell<Option<u32>> = const { Cell::new(None) };
    }
    /// Arm: the loop must stop once `n` dirs have already been fully scanned this pass.
    pub fn arm_after(n: u32) {
        AFTER.with(|c| c.set(Some(n)));
    }
    pub fn clear() {
        AFTER.with(|c| c.set(None));
    }
    /// Checked at the same between-iterations point as the real deadline. `scanned_so_far` is the
    /// count of dirs this pass has already fully scanned before the current iteration.
    pub(crate) fn should_break(scanned_so_far: u32) -> bool {
        AFTER.with(|c| matches!(c.get(), Some(n) if scanned_so_far >= n))
    }
}

/// Reindex ONE notebook note (an external in-place content edit picked up on read), assuming the
/// caller holds `index.lock`. A note is a single `"note"` chunk with no graph edges, so this is an
/// idempotent `write_chunks` (delete-by-path → add → commit) plus a `manifest.notes` sig update.
/// `None` if the note file is gone/unreadable — the manifest is left untouched (deletion changes the
/// notes dir mtime and is handled by the freshen notes pass, which drops the chunk).
/// Reindex a SET of notebook notes as one unit, assuming the caller already holds `index.lock`.
///
/// [`index_documents_locked_at`]'s contract against `manifest.notes`: one commit, one manifest save,
/// absent is a DELETE, and a `rel` that escapes `.glossa/notes` or names a corpus DOCUMENT is
/// refused — notes and documents share this index and its `path` field, so neither batch may reach
/// into the other's namespace.
///
/// Removal is new here, and it is the one thing this function does that its single-note sibling does
/// not: [`reindex_note_locked`] returns `Ok(None)` for an absent note and never deletes, so a note
/// deleted from disk stayed searchable until a full pass noticed. A removal here still requires
/// CONFIRMED absence — `NotFound` with `.glossa/notes` itself readable.
pub fn reindex_notes_locked_at(state_base: &Path, rels: &[String]) -> anyhow::Result<BatchOutcome> {
    let mut out = BatchOutcome::default();
    if rels.is_empty() {
        return Ok(out);
    }
    let manifest_files = Manifest::load(state_base).files;
    let notes_dir = state_base.join(".glossa").join("notes");

    let mut chunks: Vec<crate::model::Chunk> = Vec::new();
    let mut sigs: Vec<(String, FileSig)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for rel in rels {
        if !seen.insert(rel.clone()) {
            continue;
        }
        // A note key has no label to split, so the shape check is sufficient here — but the
        // resolved path is checked anyway, for the same reason the document batch does it: the
        // guard should test what is joined, not what was inspected.
        let abs = notes_dir.join(rel);
        if manifest_files.contains_key(rel)
            || !is_corpus_relative_key(rel)
            || !abs.starts_with(&notes_dir)
        {
            out.refused.push(rel.clone());
            continue;
        }
        match (std::fs::read_to_string(&abs), file_sig(&abs)) {
            (Ok(body), Ok(sig)) => {
                chunks.push(crate::model::Chunk::labelled(
                    std::path::PathBuf::from(rel),
                    "note".into(),
                    "note".into(),
                    body,
                ));
                sigs.push((rel.clone(), sig));
                out.indexed.push(rel.clone());
            }
            // Same allowlist as the document batch: a note is removed only when it is CONFIRMED
            // gone. Anything else — a lock, a permission blip, a reader holding it — holds it.
            (read, sig) => {
                let not_found = matches!(&read, Err(e) if e.kind() == std::io::ErrorKind::NotFound)
                    || sig.as_ref().err().is_some_and(|e| {
                        e.chain().any(|c| {
                            matches!(c.downcast_ref::<std::io::Error>(),
                                Some(io) if io.kind() == std::io::ErrorKind::NotFound)
                        })
                    });
                // The same second condition the document batch applies: `.glossa/notes` itself must
                // still be readable. Momentarily unreachable, it answers `NotFound` for every note
                // in the job, and without this one call would remove them all.
                let gone = not_found && std::fs::read_dir(&notes_dir).is_ok();
                if gone {
                    out.removed.push(rel.clone());
                } else {
                    out.held.push(rel.clone());
                }
            }
        }
    }
    if out.indexed.is_empty() && out.removed.is_empty() {
        return Ok(out);
    }

    let idx = DocIndex::open_or_create(state_base)?;
    idx.write_chunks_and_delete(&chunks, &out.removed)?;

    let mut m = Manifest::load(state_base);
    for (rel, sig) in &sigs {
        m.notes.insert(rel.clone(), *sig);
    }
    for rel in &out.removed {
        m.notes.remove(rel);
    }
    m.save(state_base)?;
    #[cfg(test)]
    {
        out.manifest_saves += 1;
    }
    Ok(out)
}

pub fn reindex_note_locked(dir: &Path, rel: &str) -> anyhow::Result<Option<FileSig>> {
    let abs = dir.join(".glossa").join("notes").join(rel);
    let body = match std::fs::read_to_string(&abs) {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let idx = DocIndex::open_or_create(dir)?;
    idx.write_chunks(&[crate::model::Chunk::labelled(
        std::path::PathBuf::from(rel),
        "note".into(),
        "note".into(),
        body,
    )])?;
    let sig = file_sig(&abs)?;
    let mut m = Manifest::load(dir);
    m.notes.insert(rel.to_string(), sig);
    m.save(dir)?;
    Ok(Some(sig))
}

/// The `file_type` a notebook note is stored under — a real chunk in the same index, under a bare,
/// label-less key, whose signature lives in `manifest.notes` rather than `manifest.files`.
pub(crate) const NOTE_FILE_TYPE: &str = "note";

/// One document in the index: its key, how many chunks it has, and whether those chunks are
/// notebook notes. Everything [`DocIndex::doc_chunks`] can answer without reading a stored record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocChunks {
    pub key: String,
    /// Equal to the document's highest ord — see [`DocIndex::doc_chunks`] for why the two agree.
    pub chunks: u64,
    pub is_note: bool,
}

/// Stored-document fetches made by [`DocIndex::iter_chunks`] on THIS thread.
///
/// `searcher.doc(addr)` decompresses and deserialises a chunk's WHOLE stored record, body included,
/// so a caller that ignores the body still pays for every chunk's text. This counter is what lets a
/// test assert that a path-only question asks no such question — the cost is invisible in the
/// answer, which is how `fd` came to spend tens of seconds on a query about names and dates.
///
/// Thread-local, not a process-global atomic, and the distinction is not cosmetic: tests run in
/// parallel, so a global counter reads every sibling test's fetches between a `before` and its
/// assertion. It is sound here because these callers run `iter_chunks` on the calling thread — no
/// pool — unlike `read_fault`, where thread-locality was the defect.
#[cfg(test)]
pub(crate) mod stored_fetch_probe {
    use std::cell::Cell;
    thread_local! { static N: Cell<usize> = const { Cell::new(0) }; }
    pub fn record() {
        N.with(|n| n.set(n.get() + 1));
    }
    pub fn count() -> usize {
        N.with(|n| n.get())
    }
}

impl DocIndex {
    /// Whether the index holds any live document at all. O(1) — `num_docs` is a counter the
    /// searcher already carries, not a scan.
    ///
    /// The exact evidence that separates a FIRST pass from a LOST manifest, which otherwise look
    /// identical: `Manifest::load` answers a deleted or unparsable file with the default, so both
    /// arrive with no files and no recorded identity. The dirsig is a decent proxy and fails when
    /// both JSON sidecars go together; the index itself cannot be wrong about its own documents.
    pub(crate) fn has_documents(&self) -> bool {
        self.reader.searcher().num_docs() > 0
    }

    /// Every live document key that carries `key_prefix`, read from the term dictionary.
    ///
    /// Cheap on purpose: `path` is a `STRING` field, so one key is one term, and this answers from
    /// the dictionary plus a liveness probe of each term's first posting — no stored record is
    /// fetched. An empty prefix returns every key.
    fn keys_with_prefix(&self, key_prefix: &str) -> anyhow::Result<Vec<String>> {
        use tantivy::termdict::TermDictionary;
        use tantivy::DocSet;
        let searcher = self.reader.searcher();
        let mut keys: BTreeMap<String, ()> = BTreeMap::new();
        for seg in searcher.segment_readers() {
            let inv = seg.inverted_index(self.fields.path)?;
            let dict: &TermDictionary = inv.terms();
            let mut stream = dict.stream()?;
            while stream.advance() {
                let Ok(key) = std::str::from_utf8(stream.key()) else {
                    continue;
                };
                if !key.starts_with(key_prefix) {
                    continue;
                }
                let info = stream.value();
                let mut postings = inv
                    .read_postings_from_terminfo(info, IndexRecordOption::Basic)
                    .map_err(|e| anyhow::anyhow!("read postings for {key}: {e}"))?;
                // A key whose every posting is tombstoned is a document this segment no longer
                // holds; moving it would resurrect it.
                let mut live = false;
                loop {
                    let doc = postings.doc();
                    if doc == tantivy::TERMINATED {
                        break;
                    }
                    if !seg.is_deleted(doc) {
                        live = true;
                        break;
                    }
                    postings.advance();
                }
                if live {
                    keys.insert(key.to_string(), ());
                }
            }
        }
        Ok(keys.into_keys().collect())
    }

    /// Move every chunk whose key carries `from` to the same key under `to`, by reading the
    /// documents back out of the index and re-adding them. Returns the number of chunks moved.
    ///
    /// **Nothing is re-extracted.** That is sound, and it rests on one property of the schema: the
    /// two fields it does NOT store, `body_trigrams` and `gate_terms`, are fed the IDENTICAL string
    /// as `body`, which it does store — both write sites hand one `c.text` to all three. Tokenizers
    /// are deterministic, so the postings rebuilt from the read-back body are exactly the ones
    /// indexing produced; `location`, `file_type` and `ord` are stored and re-added verbatim. A
    /// field added to the schema later that is indexed-only and NOT derived from `body` breaks this
    /// and must bump `INDEX_SCHEMA_VERSION` instead.
    ///
    /// Committed in batches bounded by the body bytes they hold, so renaming a large corpus does
    /// not pull its whole text into memory. Interrupting it is safe: a key that has already moved
    /// no longer carries `from`, so a re-run picks up exactly the remainder — which is why `from`
    /// is never the empty prefix (see `Manifest::pending_label_renames`), the one case where a
    /// moved key still matches and a resumed run would move it twice.
    pub(crate) fn rename_key_prefix(&self, from: &str, to: &str) -> anyhow::Result<usize> {
        use tantivy::collector::DocSetCollector;
        use tantivy::query::TermQuery;
        let keys = self.keys_with_prefix(from)?;
        if keys.is_empty() {
            return Ok(0);
        }
        let batch_bytes: usize = 32 * 1024 * 1024;
        let mut writer = with_writer_retry(|| self.index.writer(50_000_000))?;
        let mut moved = 0usize;
        let mut i = 0usize;
        while i < keys.len() {
            // A fresh searcher per batch: earlier batches have already committed, and the segments
            // the previous snapshot read may be gone. Keys not yet moved are still under `from`.
            self.reader.reload()?;
            let searcher = self.reader.searcher();
            let start = i;
            let mut bytes = 0usize;
            // (new key, location, file_type, ord, body) — everything the re-add needs.
            let mut batch: Vec<(String, String, String, u64, String)> = Vec::new();
            while i < keys.len() {
                let key = &keys[i];
                i += 1;
                let Some(next_key) = repoint_key(key, from, to) else {
                    continue;
                };
                let q = TermQuery::new(
                    tantivy::Term::from_field_text(self.fields.path, key),
                    IndexRecordOption::Basic,
                );
                for addr in searcher.search(&q, &DocSetCollector)? {
                    let d: TantivyDocument = searcher.doc(addr)?;
                    let s = |fld| {
                        d.get_first(fld)
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string()
                    };
                    let body = s(self.fields.body);
                    bytes += body.len();
                    batch.push((
                        next_key.clone(),
                        s(self.fields.location),
                        s(self.fields.file_type),
                        d.get_first(self.fields.ord)
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                        body,
                    ));
                }
                if bytes >= batch_bytes {
                    break;
                }
            }
            // Delete before add, in one commit: tantivy applies a delete only to documents whose
            // opstamp precedes it, so the re-added documents survive it. Same order, same reason,
            // as `write_chunks_and_delete`.
            for key in &keys[start..i] {
                writer.delete_term(tantivy::Term::from_field_text(
                    self.fields.path,
                    key.as_str(),
                ));
            }
            for (path, location, file_type, ord, body) in &batch {
                writer.add_document(doc!(
                    self.fields.body => body.clone(),
                    self.fields.body_trigrams => body.clone(),
                    self.fields.path => path.clone(),
                    self.fields.location => location.clone(),
                    self.fields.file_type => file_type.clone(),
                    self.fields.ord => *ord,
                    self.fields.gate_terms => body.clone(),
                ))?;
            }
            moved += batch.len();
            writer.commit()?;
        }
        self.reader.reload()?;
        Ok(moved)
    }

    /// Visit every stored chunk: `f(path, ord, file_type, body)`. Used by grep's full scan.
    ///
    /// Costs a stored-record fetch per chunk. A caller that does not need the BODY wants
    /// [`DocIndex::doc_chunk_counts`] instead, which answers from the term dictionary.
    pub fn iter_chunks(&self, mut f: impl FnMut(&str, u64, &str, &str)) -> anyhow::Result<()> {
        use tantivy::collector::DocSetCollector;
        use tantivy::query::AllQuery;
        let searcher = self.reader.searcher();
        let docs = searcher.search(&AllQuery, &DocSetCollector)?;
        for addr in docs {
            let d: TantivyDocument = searcher.doc(addr)?;
            #[cfg(test)]
            stored_fetch_probe::record();
            let s = |fld| d.get_first(fld).and_then(|v| v.as_str()).unwrap_or("");
            let ord = d
                .get_first(self.fields.ord)
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            f(
                s(self.fields.path),
                ord,
                s(self.fields.file_type),
                s(self.fields.body),
            );
        }
        Ok(())
    }

    /// Every document key in the index, with how many chunks it has, WITHOUT reading a stored
    /// record.
    ///
    /// `path` is a `STRING` field — untokenized — so its term dictionary holds exactly one term per
    /// document key, and the postings for that term are that document's chunks. The alternative,
    /// `iter_chunks`, fetches each chunk's whole stored record (body included) to read two fields
    /// off it: on a corpus whose index is hundreds of megabytes that is every chunk's text
    /// decompressed to answer a question about names and counts. The owner measured `kb fd` at tens
    /// of seconds on `E:/` for exactly that reason.
    ///
    /// The count is of LIVE postings, segment by segment, and NOT `doc_freq`: tantivy's `doc_freq`
    /// includes documents a reindex deleted until the segments merge, so a document indexed twice
    /// would report twice its chunks. `counting_chunks_per_document_reads_no_stored_record` pins
    /// both halves against `iter_chunks`, the answer this replaces.
    ///
    /// Equal to the highest ord, which is what the callers display: a document's chunks are written
    /// as ords `1..=N` in one batch and deleted whole, so the number present and the highest are the
    /// same number.
    pub fn doc_chunks(&self) -> anyhow::Result<Vec<DocChunks>> {
        use tantivy::termdict::TermDictionary;
        use tantivy::DocSet;
        let searcher = self.reader.searcher();
        let mut by_key: BTreeMap<String, (u64, bool)> = BTreeMap::new();
        for seg in searcher.segment_readers() {
            // The note documents of this segment, as a set of local doc ids. `file_type` is a
            // `STRING` field too, so "note" is one term and its postings are exactly those chunks —
            // the same authority the stored `file_type` carried, read without the record.
            let mut notes: std::collections::HashSet<tantivy::DocId> =
                std::collections::HashSet::new();
            {
                let inv = seg.inverted_index(self.fields.file_type)?;
                let term = tantivy::Term::from_field_text(self.fields.file_type, NOTE_FILE_TYPE);
                if let Some(mut postings) = inv
                    .read_postings(&term, IndexRecordOption::Basic)
                    .map_err(|e| anyhow::anyhow!("read note postings: {e}"))?
                {
                    loop {
                        let doc = postings.doc();
                        if doc == tantivy::TERMINATED {
                            break;
                        }
                        notes.insert(doc);
                        postings.advance();
                    }
                }
            }

            let inv = seg.inverted_index(self.fields.path)?;
            let dict: &TermDictionary = inv.terms();
            let mut stream = dict.stream()?;
            while stream.advance() {
                let Ok(key) = std::str::from_utf8(stream.key()) else {
                    continue;
                };
                let info = stream.value();
                let mut postings = inv
                    .read_postings_from_terminfo(info, IndexRecordOption::Basic)
                    .map_err(|e| anyhow::anyhow!("read postings for {key}: {e}"))?;
                let mut live = 0u64;
                let mut is_note = false;
                loop {
                    let doc = postings.doc();
                    if doc == tantivy::TERMINATED {
                        break;
                    }
                    if seg.is_deleted(doc) {
                        postings.advance();
                        continue;
                    }
                    live += 1;
                    is_note |= notes.contains(&doc);
                    postings.advance();
                }
                if live > 0 {
                    let e = by_key.entry(key.to_string()).or_insert((0, false));
                    e.0 += live;
                    e.1 |= is_note;
                }
            }
        }
        Ok(by_key
            .into_iter()
            .map(|(key, (chunks, is_note))| DocChunks {
                key,
                chunks,
                is_note,
            })
            .collect())
    }

    /// Visit chunks whose indexed char-trigrams satisfy an AND of `grams` (grep prefilter).
    pub fn iter_chunks_trigram_candidates(
        &self,
        grams: &[String],
        mut f: impl FnMut(&str, u64, &str, &str),
    ) -> anyhow::Result<()> {
        if grams.is_empty() {
            return self.iter_chunks(f);
        }
        use tantivy::collector::DocSetCollector;
        use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
        let clauses: Vec<(Occur, Box<dyn Query>)> = grams
            .iter()
            .map(|g| {
                (
                    Occur::Must,
                    Box::new(TermQuery::new(
                        tantivy::Term::from_field_text(self.fields.body_trigrams, g),
                        IndexRecordOption::Basic,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        let query = BooleanQuery::new(clauses);
        let searcher = self.reader.searcher();
        let docs = searcher.search(&query, &DocSetCollector)?;
        for addr in docs {
            let d: TantivyDocument = searcher.doc(addr)?;
            #[cfg(test)]
            stored_fetch_probe::record();
            let s = |fld| d.get_first(fld).and_then(|v| v.as_str()).unwrap_or("");
            let ord = d
                .get_first(self.fields.ord)
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            f(
                s(self.fields.path),
                ord,
                s(self.fields.file_type),
                s(self.fields.body),
            );
        }
        Ok(())
    }

    pub fn delete_path(&self, path: &str) -> anyhow::Result<()> {
        self.write_chunks_and_delete(&[], &[path.to_string()])
    }
}

/// Filesystem delta vs a saved `Manifest`, computed with `stat` only (no extraction, no writer
/// lock, no commit). `changed` = new-or-modified files; `removed` = manifest files no longer on
/// disk; `next` = the fresh manifest for the current tree. This is the cheap hot-path gate that
/// lets callers (CLI commands, the MCP server) decide whether any real indexing work is needed.
#[derive(Debug, Default)]
pub struct Delta {
    /// Roots walked with no type whitelist — see `IndexStats::unfiltered_roots`.
    pub unfiltered_roots: usize,
    /// Files the type whitelist EXCLUDED this scan — see `IndexStats::filtered_by_type`. Counted by
    /// both walks that apply the whitelist (`walk_files` for a full scan, `scan_dir_delta_into` for
    /// a scoped one), because counting only one of them under-reports on the freshness path.
    pub filtered_by_type: usize,
    pub changed: Vec<String>,
    pub removed: Vec<String>,
    /// Notebook notes (path relative to `.glossa/notes`) that are new or modified.
    pub notes_changed: Vec<String>,
    /// Notebook notes in the saved manifest that are gone from disk.
    pub notes_removed: Vec<String>,
    pub next: Manifest,
    /// Every corpus doc key the walk REACHED this scan, changed or not.
    ///
    /// A set, not a map to the absolute path it was walked at. It held the full `PathBuf` per file,
    /// which measured as the dominant per-file cost of a pass: 76 MB peak at 2,000 files against
    /// 94 MB at 8,000 — about 3 KB per file, and in a tree of long paths most of that was the path
    /// stored a second time. The path is now rebuilt on demand by `doc_file_in`, which is the
    /// reconstruction EVERY read already goes through, so there is one of them in this crate rather
    /// than two that can disagree.
    ///
    /// "Reached" is not the same as being in `next.files`, and the difference is load-bearing: a
    /// carried-forward entry (an empty-mount hold, a transient stat with a prior signature) is in
    /// the manifest without the walk having seen the file, and the orphan sweep must be able to tell
    /// those apart from documents the walk proved are gone.
    pub walked: std::collections::BTreeSet<String>,
    /// Doc keys whose `file_sig` stat failed TRANSIENTLY this scan (per `is_transient`) — the file
    /// is still present in `next.files` (carried forward from the OLD manifest sig, not dropped as
    /// a delete). Callers (`index_dir_at_locked`/`reindex_dirs_at_locked`) map each key's parent dir
    /// into their unsettled set so a blip doesn't advance that dir's dirsig and get skipped forever.
    pub stat_failed: Vec<String>,
    /// Labels of roots held back this pass because a previously-populated root's walk came back
    /// suspiciously empty (Task 8): the walk succeeded (no io error) but found zero files, despite
    /// the manifest showing prior files under that root. Purely observational — `d.next.files`
    /// already carries the held-back docs forward, so nothing downstream needs to special-case this
    /// field except logging/metrics and the dirsig-advance sites (hold back that root's dirs so the
    /// next freshen re-attempts the walk instead of settling on the empty snapshot).
    pub empty_mount_roots: Vec<String>,
    /// Labels whose recorded `(label, path)` identity must NOT advance to the current path on this
    /// pass, because this pass did not re-extract from that path: either its root was HELD as a
    /// possibly-unmounted share, or a re-point to it was SUPPRESSED because the new path does not
    /// resolve or list.
    ///
    /// Recording the new path anyway closes the hole the last three rounds of fixes opened, in two
    /// passes: a label aimed at an unreachable B is held (old documents retained, correctly), the
    /// pass records `(label, B)` anyway, and when B appears with signatures that happen to match,
    /// the label no longer looks re-pointed — so the retained signatures are trusted and the OLD
    /// directory's text is served under a label naming the new one. Identity must always describe
    /// the directory the retained signatures actually came from.
    pub identity_frozen: Vec<String>,
    /// Changed/added corpus dir keys NOT scanned this pass because a caller-supplied `deadline`
    /// (Task 10, D1) elapsed mid-walk — the scoped rescan stops between dirs, not mid-dir. Every
    /// key here must be excluded from the "scanned" set used to decide what gets carried forward
    /// (its manifest files are untouched, so they carry forward as-is) AND held back from the
    /// dirsig advance, so the NEXT freshen re-diffs and finishes exactly these dirs. Serve-stale:
    /// never partially settles a dir it didn't actually get to.
    pub deadline_held_dirs: Vec<String>,
    /// This delta came from a walk of EVERY root with no discovery deadline, so `next.files` is the
    /// complete corpus rather than a partial view. Only `scan_delta_at` sets it; a scoped rescan
    /// leaves it false, and so does a scoped walk that stopped on a deadline.
    ///
    /// Exists for the one caller that needs to reason about what is ABSENT from `next.files` — the
    /// orphan sweep, which deletes index documents the manifest never knew about. Against a partial
    /// view every untouched document looks absent, so the sweep must be able to tell the difference
    /// and a boolean is the only honest witness: the scoped path reaches `scan_delta_at` by falling
    /// back to it, and nothing downstream can see which road it took.
    pub complete_walk: bool,
}

/// Per-directory mtime map: `c:{rel}` for corpus dirs (gitignore-aware, skips `.glossa`), `n:{rel}`
/// for `.glossa/notes` dirs; values are nanosecond mtimes. Add/remove/rename of a file bumps its
/// parent dir's entry; a new/removed subdir adds/drops an entry. In-place content edits don't change it.
pub fn dir_mtime_map(dir: &Path) -> anyhow::Result<BTreeMap<String, DirSig>> {
    dir_mtime_map_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
    )
}

/// Multi-root primitive: one `collect_dir_mtimes` pass per root, each keyed with a per-root prefix
/// (`c:{label}:` for a labeled root, plain `c:` for the back-compat empty label) so identical
/// relpaths in two different roots never collide in the combined map. Notes live once, under
/// `state_base/.glossa/notes` — they are not per-root.
/// What the directory-mtime map actually costs on a REAL tree — the cheap half of "sublinear
/// freshness", and the thing a report of a slow freshen has to be checked against first.
///
/// Opt-in via `GLOSSA_DIRSIG_ROOT`, because no fixture can stand in for a developer's disk and a
/// test that quietly does nothing is worse than no test. Measured on this machine (2026-12-20)
/// against `C:\dev`, 62 313 directories on disk: the map came back with **5 462 entries in 3.7 s**
/// — `standard_filters` + `.gitignore` prune 91% of the tree before we stat anything, and a bare
/// `find -type d` over the same tree takes 45 s unpruned, 1.9 s pruned. Keep this number: an
/// embedder reported ~69 s per freshen on a tree of similar size, and without a local figure there
/// was no way to tell a slow algorithm from a slow disk.
#[test]
#[ignore = "diagnostic: point GLOSSA_DIRSIG_ROOT at a real tree"]
fn probe_dirsig_cost() {
    let Ok(root) = std::env::var("GLOSSA_DIRSIG_ROOT") else {
        return;
    };
    let state = tempfile::tempdir().unwrap();
    let roots = vec![crate::root::Root {
        label: String::new(),
        path: std::path::PathBuf::from(&root),
    }];
    let t0 = std::time::Instant::now();
    let map = dir_mtime_map_at(&roots, state.path()).unwrap();
    eprintln!(
        "dirsig map: {} entries in {:.1}s ({})",
        map.len(),
        t0.elapsed().as_secs_f64(),
        root
    );
}

/// What ONE `freshen_blocking_at` pass costs on a real tree, split into map and the rest — the
/// number an embedder's "~69 s per pass" report has to be read against.
///
/// Opt-in through `GLOSSA_DIRSIG_ROOT`, same reason as [`probe_dirsig_cost`]. Set
/// `GLOSSA_FRESHEN_DEADLINE_MS` to bound DISCOVERY the way production does — and do not read the
/// pass time as a budget overrun: the budget stops the scan from taking further directories, while
/// the files it already collected are indexed to completion. A pass time therefore measures how
/// much work this pass grabbed, not how slow the engine is.
#[test]
#[ignore = "diagnostic: point GLOSSA_DIRSIG_ROOT at a real tree"]
fn probe_freshen_pass_cost() {
    let Ok(root) = std::env::var("GLOSSA_DIRSIG_ROOT") else {
        return;
    };
    let state = tempfile::tempdir().unwrap();
    let roots = vec![crate::root::Root {
        label: String::new(),
        path: std::path::PathBuf::from(&root),
    }];
    let t0 = std::time::Instant::now();
    let map = dir_mtime_map_at(&roots, state.path()).unwrap();
    let map_s = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let stats = freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3))
        .expect("pass must not fail");
    eprintln!(
        "map {} entries in {:.1}s | whole pass {:.1}s | added={} unchanged={} ({})",
        map.len(),
        map_s,
        t1.elapsed().as_secs_f64(),
        stats.added,
        stats.unchanged,
        root
    );
}

/// What `.glossa/dirsig` stores for one directory: its own mtime, and a fold over its files.
///
/// Two fields rather than a tuple, because the halves mean different things and a tuple invites
/// swapping them. `mtime_nanos` keeps the meaning it always had — the directory's own mtime, read
/// with its own `std::fs::metadata`, and the value `kb fd` shows as a folder date; 0 means the
/// `stat` failed, not a date in 1970. `files` is the fold, and it exists because a directory mtime
/// cannot see an in-place edit: no directory entry moves when a file's content is rewritten, so a
/// pass signing directories by mtime alone answers `Fresh` forever.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct DirSig {
    pub mtime_nanos: u128,
    pub files: u64,
}

pub fn dir_mtime_map_at(
    roots: &[crate::root::Root],
    state_base: &Path,
) -> anyhow::Result<BTreeMap<String, DirSig>> {
    dir_mtime_map_at_cancellable(roots, state_base, None)
}

/// [`dir_mtime_map_at`] that can be asked to stop part-way.
///
/// A separate entry point rather than a parameter on the original, because the original has
/// eighteen call sites and all but one of them can never be cancelled — churning them all to pass
/// `None` would be noise. Returns `Err(Cancelled)`, never a TRUNCATED map: a partial map is not a
/// smaller version of a complete one, it is a map in which every unvisited directory reads as
/// DELETED (`diff_corpus_dirs` puts every key missing from the new map into `removed`), so handing
/// one to a caller would turn a shutdown into a mass deletion.
pub fn dir_mtime_map_at_cancellable(
    roots: &[crate::root::Root],
    state_base: &Path,
    cancel: CancelCheck<'_>,
) -> anyhow::Result<BTreeMap<String, DirSig>> {
    #[cfg(test)]
    pass_order_probe::record("map");
    let mut map: BTreeMap<String, DirSig> = BTreeMap::new();
    // The indexing path had nine `warn!` and no `info!` at all, so a healthy pass wrote nothing and
    // an operator could not tell "running" from "stuck" — reported by an embedded host whose
    // subscriber produced an empty file during a long, correct run. This walk is the long pole
    // (measured: 3.7-8.7 s for 5,462 directories), so it says when it starts and what it found.
    let t0 = std::time::Instant::now();
    tracing::info!(roots = roots.len(), "scanning directories for changes");
    for r in roots {
        let root = abs_root(&r.path);
        let prefix = if r.label.is_empty() {
            "c".to_string()
        } else {
            format!("c:{}", r.label)
        };
        let state = crate::walk::state_ignore(&root, state_base);
        if !collect_dir_mtimes(&root, true, &prefix, state.as_ref(), &mut map, cancel, true) {
            return Err(Cancelled.into());
        }
    }
    let notes_root = state_base.join(".glossa").join("notes");
    if notes_root.is_dir() {
        // Notes are our own tree; the corpus whitelist does not apply to them.
        // Notes are NOT folded: they are written through the agent, so the index is updated as
        // they are written and there is nothing for a signature to catch. Folding them would cost
        // a great deal — a moved `n:` entry drops the pass out of its fast path and re-diffs the
        // CORPUS — for nothing.
        if !collect_dir_mtimes(&notes_root, false, "n", None, &mut map, cancel, false) {
            return Err(Cancelled.into());
        }
    }
    tracing::info!(
        dirs = map.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "directory scan done"
    );
    // The root set itself, as one synthetic entry, so the freshness gate — which compares this
    // whole map against the stored dirsig and returns early when they are equal — covers a
    // changed set of roots and not only changed directories. `diff_corpus_dirs` takes `c:` keys
    // only, so this one never surfaces as a changed, added or removed directory.
    map.insert("r:".to_string(), root_identity_sig(roots));
    Ok(map)
}

/// Stable hash of the whole directory map: every corpus directory's signature (skipping `.glossa`)
/// plus every directory under `.glossa/notes`. Adding/removing/renaming a file bumps its parent
/// dir's mtime (and new/removed dirs change the set); since the corpus half of each value also
/// folds the directory's FILES, an in-place content edit changes the hash too. Nanosecond mtime, so
/// a same-second add is still detected. O(dirs) in the map, O(files) in the walk that built it.
pub fn dir_mtime_signature(dir: &Path) -> anyhow::Result<u64> {
    let map = dir_mtime_map(dir)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (k, v) in &map {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    Ok(h.finish())
}

/// Walk `base` with the same `WalkBuilder` configuration `walk_files` (`src/walk.rs`) uses for
/// indexing — gitignore/hidden-aware when `respect_ignore`, skipping `.glossa`, not following
/// symlinks — so the signature tracks exactly what gets indexed (no `.git` churn, no symlink
/// cycles) and stays consistent between the two callers (corpus pass vs. `.glossa/notes` pass,
/// which mirrors how `scan_notes_delta` walks notes with `respect_ignore=false`). Records each
/// directory entry's path (relative to `base`, prefixed with `key_prefix` to keep corpus and notes
/// trees distinct in the combined map), its mtime in nanoseconds, and — when `fold_files` — a fold
/// over the files directly inside it (see `file_fold_hash`), which is what lets the signature see an
/// in-place edit that moves no directory entry. The notes walk passes `fold_files: false`.
/// Returns `false` when the walk stopped early because `cancel` said so — the caller MUST then
/// discard `map` rather than use it, for the reason in [`dir_mtime_map_at_cancellable`]'s doc.
#[must_use]
fn collect_dir_mtimes(
    base: &Path,
    respect_ignore: bool,
    key_prefix: &str,
    state: Option<&ignore::gitignore::Gitignore>,
    map: &mut BTreeMap<String, DirSig>,
    cancel: CancelCheck<'_>,
    fold_files: bool,
) -> bool {
    let mut wb = WalkBuilder::new(base);
    crate::walk::configure_ignore(&mut wb, respect_ignore);
    // Same matcher as the full walk: a directory this one still descends while the full walk
    // drops its files can settle as unchanged with nothing in it. `is_junk_file` belongs here for
    // the same reason and was missing: `scan_dir_delta_into` rejects exactly these two, and a file
    // in the fold that the delta never inspects moves a signature no pass will ever explain.
    let st = state.cloned();
    let skip_hidden = crate::walk::walks_user_content(base);
    wb.filter_entry(move |e| {
        !crate::walk::skip_entry(e, skip_hidden)
            && !crate::walk::state_ignored(
                st.as_ref(),
                e.path(),
                e.file_type().map(|t| t.is_dir()).unwrap_or(false),
            )
    });
    let dir_key = |p: &Path| -> String {
        let rel = p
            .strip_prefix(base)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        format!("{key_prefix}:{rel}")
    };
    // Accumulated beside `map` and merged after the walk, NOT into `map` directly: a file entry
    // must not be able to create its parent's entry with `mtime_nanos: 0` before the parent's own
    // entry arrives, and "the walk yields a parent before its children" is a guarantee this code
    // should not have to rely on.
    let mut folds: BTreeMap<String, u64> = BTreeMap::new();
    let now = now_secs();
    for result in wb.build() {
        // Checked per ENTRY, which is the only place the ~69 s worst case can be interrupted. The
        // caller discards the half-built map, so stopping here writes nothing anywhere.
        if cancelled(cancel) {
            return false;
        }
        let entry = match result {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            // `is_file`, not "anything that is not a directory": `scan_dir_delta_into` indexes only
            // `is_file` entries, so a symlink folded here would be a signature the delta can never
            // confirm — the directory would re-diff, find nothing, and settle, losing whatever
            // moved it. The fold must cover exactly the files the delta inspects.
            if fold_files && entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                if let (Some(parent), Ok(md)) = (entry.path().parent(), entry.metadata()) {
                    if let Some(h) = file_fold_hash(entry.file_name(), &md, now) {
                        *folds.entry(dir_key(parent)).or_default() ^= h;
                    }
                }
            }
            continue;
        }
        let path = entry.path();
        // MEASURED 2026-12-24, CI, 150 directories x 60 files (9 151 entries), per shape:
        //
        //   |         | `fs::metadata` per dir | `entry.metadata` per dir | `entry.metadata` per FILE |
        //   | linux   | 5.1 ms                 | 3.8 ms                   | 12.0 ms                   |
        //   | windows | 66.7 ms                | 39.4 ms                  | 39.3 ms                   |
        //
        // A SECOND stat beside the one the walk already made, and it has to stay. Measured
        // 2026-12-24 at 150 directories: 66.7 ms against 39.4 ms on Windows and 5.1 against 3.8 on
        // Linux, so dropping it looked like 41 % of the walk. It was tried, and CI rejected it the
        // same hour: on Windows a child directory's metadata comes from the PARENT's enumeration and
        // is therefore a snapshot taken before we got here — measured 1.76 ms stale for a directory
        // written into during the walk, which is exactly the change this map exists to notice.
        // `the_walks_two_metadata_sources_disagree_on_windows` pins the fact. On Linux the two are
        // identical by construction (`walkdir` stats the path there anyway), which is why only the
        // Windows job failed.
        //
        // The distinction that matters for what comes next: a FILE's metadata comes from the
        // enumeration of its OWN directory — the read happening right here — and is current, which a
        // separate probe confirmed on local Windows, SMB and NFS4 including cross-client. A
        // per-file directory signature is therefore sound where this was not.
        let nanos = std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        map.insert(
            dir_key(path),
            DirSig {
                mtime_nanos: nanos,
                files: 0,
            },
        );
    }
    for (key, files) in folds {
        // Only a directory the walk actually reached gets a fold. A key with no entry would be a
        // directory `map` says does not exist, which `diff_corpus_dirs` reads as ADDED.
        if let Some(sig) = map.get_mut(&key) {
            sig.files = files;
        }
    }
    true
}

/// One file's contribution to its directory's fold, or `None` when the file must not contribute.
///
/// Carries exactly the fields `FileSig` carries — the whole second and the size — plus the name, so
/// that "the signature moved" implies "the delta will confirm it". An edit those fields cannot
/// express is an edit this cannot see; `manifest.changed` has the same blind spot, and a fix
/// belongs there rather than here.
///
/// Files younger than `FRESH_WINDOW_SECS` contribute nothing: a file still being copied changes
/// size and mtime on every write, and a fold that counted it would differ on every pass, so the
/// `read_dirsig == cur` fast path would miss for as long as the copy ran. The cost is that the
/// signature moves once more when the file ages in, with no edit behind it — one extra re-diff for
/// a directory that was just written to, which nothing re-extracts.
///
/// The metadata is the walk entry's own, not a fresh `stat`: a FILE's entry metadata comes from the
/// enumeration of its own directory and is current (probed on local Windows, SMB and NFS4). That is
/// the opposite of a child DIRECTORY's, which is the parent's snapshot and is why the second
/// `std::fs::metadata` above has to stay.
fn file_fold_hash(name: &std::ffi::OsStr, md: &std::fs::Metadata, now: u64) -> Option<u64> {
    let mtime_secs = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    if within_fresh_window(now, mtime_secs) {
        return None;
    }
    // `DefaultHasher` is not stable across Rust releases, which looks like a bug and is not one: a
    // reader that computes a different digest finds every directory changed and re-diffs, costing
    // a pass and losing nothing. That is the same ping-pong two binaries sharing one state
    // directory already produce, and it is accepted operationally — do not leave an old server
    // running against an upgraded state directory.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut h);
    mtime_secs.hash(&mut h);
    md.len().hash(&mut h);
    Some(h.finish())
}

/// True iff a `/`-prefix of `rel` is an indexed corpus document in this pass. `files` contains only
/// corpus documents (never notes), so a hit means the note's owner is present.
#[cfg(feature = "notebook")]
fn owner_in(files: &BTreeMap<String, FileSig>, rel: &str) -> bool {
    let mut cut = rel.rfind('/');
    while let Some(i) = cut {
        if files.contains_key(&rel[..i]) {
            return true;
        }
        cut = rel[..i].rfind('/');
    }
    false
}

pub fn scan_delta(dir: &Path, manifest: &Manifest) -> anyhow::Result<Delta> {
    scan_delta_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        manifest,
    )
}

/// Multi-root primitive: walk EVERY root, keying each file with `doc_key(&r.label, root_abs, p)`
/// so identical relpaths across roots never collide, and accumulating into ONE `Delta`. Notes
/// (single tree, not per-root) live under `state_base/.glossa/notes`.
pub fn scan_delta_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    manifest: &Manifest,
) -> anyhow::Result<Delta> {
    #[cfg(test)]
    pass_order_probe::record("delta");
    let mut d = Delta::default();
    let mut stat_failed: Vec<String> = Vec::new();
    // Labels now pointing somewhere other than where this manifest's signatures were taken. Their
    // recorded mtime+size describe another directory, so "unchanged" cannot be believed for them —
    // see `Manifest::repointed_labels` for the copy-of-a-tree case that makes this concrete.
    // Only a POSITIVELY READABLE new path counts as a re-point, and that qualifier is the whole
    // difference between a protective inference and a destructive one.
    //
    // `abs_root` falls back to the path as given when canonicalization fails. So a root reached
    // through a symlink whose target has vanished produces a different string than the canonical one
    // recorded while the target existed — the label then LOOKS re-pointed, the empty-mount hold
    // below is bypassed as "deliberate", the walk finds nothing, and every document under it is
    // deleted. A vanished mount is exactly the case that hold exists for, and bypassing it there
    // turns the guard into the destructive sync it was built to prevent.
    //
    // So a label is re-pointed only when the new path canonicalizes AND lists: a directory we can
    // see is a directory somebody chose, and anything else keeps the hold.
    let repointed: std::collections::HashSet<String> = manifest
        .repointed_labels(&root_identity(roots))
        .into_iter()
        .filter(|label| {
            roots.iter().any(|r| {
                &r.label == label
                    && canonicalize_stripped(&r.path).is_some()
                    && std::fs::read_dir(&r.path).is_ok()
            })
        })
        .collect();
    // A re-point we declined to believe must not be forgotten: its label keeps the recorded path
    // so the next pass, with the new one readable, still sees the change.
    for (label, _) in manifest
        .repointed_labels(&root_identity(roots))
        .iter()
        .map(|l| (l.clone(), ()))
    {
        if !repointed.contains(&label) {
            d.identity_frozen.push(label);
        }
    }
    for r in roots {
        let root_abs = abs_root(&r.path);
        let before = d.next.files.len();
        let had_prior = manifest.files.keys().any(|k| {
            let (label, _) = split_doc_key(k, roots);
            label == r.label
        });
        // The type whitelist that lives beside the index, rooted at THIS root — compiled once per
        // root rather than per entry. All three walks (this one, `collect_dir_mtimes` and
        // `scan_dir_delta_into`) must be given the same matcher or they disagree about which files
        // exist, which is the failure the `configure_ignore` doc comment describes.
        let state = crate::walk::state_ignore(&root_abs, state_base);
        if state.is_none() {
            d.unfiltered_roots += 1;
            tracing::info!(
                root = %r.label,
                "no type whitelist for this root: it carries its own .ignore/.gitignore, so every \
                 type that file does not exclude is indexed -- including ones with no extractor"
            );
        }
        crate::walk::walk_files(&root_abs, None, true, state.as_ref(), &mut |path| {
            let key = doc_key(&r.label, &root_abs, path);
            let sig = match file_sig(path) {
                Ok(s) => s,
                Err(e) => {
                    // A transient stat failure must NOT drop the file (that reads as a delete).
                    // Carry the old manifest sig (and this pass's abs path, so a retry can still
                    // resolve it) forward; flag the labeled key so its dir's dirsig is not advanced
                    // (next freshen re-scans). A permanent stat error (NotFound) falls through to
                    // the removed-loop as today.
                    if is_transient(&e) {
                        if let Some(&old) = manifest.files.get(&key) {
                            d.next.files.insert(key.clone(), old);
                            d.walked.insert(key.clone());
                            // Retaining an OLD signature under a re-pointed label means this pass
                            // did not finish re-reading that directory, so its identity must not
                            // advance — otherwise the retained signature becomes authoritative for
                            // a path it was never taken in, and the next pass has nothing left to
                            // be suspicious about.
                            if repointed.contains(&r.label) {
                                d.identity_frozen.push(r.label.clone());
                            }
                        }
                        stat_failed.push(key);
                    }
                    return Ok(());
                }
            };
            // A re-pointed label's signatures are not evidence of anything about THIS directory,
            // so every file under it is re-extracted. The manifest entries still stand for the
            // removed-loop below: they are how a document of the old path is found and dropped.
            if repointed.contains(&r.label) || manifest.changed(&key, sig) {
                d.changed.push(key.clone());
            }
            d.next.files.insert(key.clone(), sig);
            d.walked.insert(key);
            Ok(())
        })
        .map(|filtered| d.filtered_by_type += filtered)?;
        let found_this_root = d.next.files.len() - before;
        // A RE-POINTED label is not a possibly-unmounted share. The guard below infers "the share
        // went away" from "previously populated, now empty" — true for a root whose path did not
        // move, and false for one a person just aimed at an empty directory on purpose. Holding
        // there would keep serving the old directory's documents under a label that now names
        // another place, with the warning blaming a mount that is fine.
        if had_prior && found_this_root == 0 && !repointed.contains(&r.label) {
            // Suspicious: this root previously had files, the walk succeeded (no io error), but
            // found none. Treat as a possibly-unmounted share, NOT a corpus-side mass delete: carry
            // every previously-known file under this root's label forward into next.files at its
            // old signature (skips the removed-loop entirely for this root) rather than letting the
            // normal `manifest.files - d.next.files` diff below erase them. `kb index --force`
            // resets the manifest before scanning (`had_prior` is then always false), so an operator
            // who has genuinely emptied a root on purpose can still make the empty state stick.
            for (k, sig) in &manifest.files {
                let (label, _) = split_doc_key(k, roots);
                if label == r.label {
                    d.next.files.insert(k.clone(), *sig);
                    // No abs_path available (nothing was walked) — Task 5/6's loops only touch
                    // `delta.changed`, and this root contributed nothing to `changed`, so this is
                    // safe.
                }
            }
            d.empty_mount_roots.push(r.label.clone());
            // Held means its documents were retained from the OLD path, so the recorded
            // identity must keep naming that path — see `Delta::identity_frozen`.
            d.identity_frozen.push(r.label.clone());
            tracing::warn!(root = %r.label, "root walk returned zero files but was previously populated; holding stale index (possible unmounted network share)");
        }
    }
    d.removed = manifest
        .files
        .keys()
        .filter(|k| !d.next.files.contains_key(*k))
        .cloned()
        .collect();
    d.stat_failed = stat_failed;
    // Every root walked, no deadline — see `Delta::complete_walk`. Set HERE rather than at the call
    // sites, so the scoped path's fallback (`return scan_delta_at(..)`) carries it automatically.
    d.complete_walk = true;
    #[cfg(feature = "notebook")]
    scan_notes_delta(state_base, manifest, &mut d)?;
    Ok(d)
}

/// Notes half of `scan_delta`: walk `.glossa/notes` and diff each note's signature against
/// `manifest.notes`. Walking the notes root directly (with `respect_ignore=false`) is safe:
/// the `.glossa` skip in `walk_files` only matches entries *named* `.glossa`, and `false`
/// disables hidden/gitignore filtering that would otherwise hide `.glossa` itself.
#[cfg(feature = "notebook")]
fn scan_notes_delta(dir: &Path, manifest: &Manifest, d: &mut Delta) -> anyhow::Result<()> {
    let notes_root = dir.join(".glossa").join("notes");
    if !notes_root.is_dir() {
        // The whole notes tree is gone → every saved note is removed.
        d.notes_removed = manifest.notes.keys().cloned().collect();
        return Ok(());
    }
    crate::walk::walk_files(&notes_root, None, false, None, &mut |path| {
        let rel = path
            .strip_prefix(&notes_root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        if rel.is_empty() {
            return Ok(());
        }
        if !owner_in(&d.next.files, &rel) {
            return Ok(()); // orphan: not a live note → falls into notes_removed, chunk dropped; file kept
        }
        let sig = match file_sig(path) {
            Ok(s) => s,
            Err(_) => return Ok(()),
        };
        if manifest.notes.get(&rel) != Some(&sig) {
            d.notes_changed.push(rel.clone());
        }
        d.next.notes.insert(rel, sig);
        Ok(())
    })?;
    d.notes_removed = manifest
        .notes
        .keys()
        .filter(|k| !d.next.notes.contains_key(*k))
        .cloned()
        .collect();
    Ok(())
}

/// Notes-root-relative paths of every note file whose owner document is not in the corpus.
#[cfg(feature = "notebook")]
pub fn orphan_notes(dir: &Path) -> anyhow::Result<Vec<String>> {
    orphan_notes_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
    )
}

/// Multi-root primitive behind `orphan_notes`: the owner-document check must see files from EVERY
/// root, not just `state_base` — `scan_delta(state_base, ...)` alone walks `state_base` as if it
/// were the sole corpus root, finds none of the actual corpus files there in separated state-dir
/// mode, and flags EVERY note as orphaned (a non-dry-run `kb prune` would then delete every note
/// file). Same class of bug as `ensure_fresh` vs `ensure_fresh_at`.
#[cfg(feature = "notebook")]
pub fn orphan_notes_at(
    roots: &[crate::root::Root],
    state_base: &Path,
) -> anyhow::Result<Vec<String>> {
    let manifest = Manifest::load(state_base);
    let delta = scan_delta_at(roots, state_base, &manifest)?;
    let files = &delta.next.files;
    let notes_root = state_base.join(".glossa").join("notes");
    let mut orphans = Vec::new();
    if notes_root.is_dir() {
        crate::walk::walk_files(&notes_root, None, false, None, &mut |path| {
            let rel = path
                .strip_prefix(&notes_root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            if !rel.is_empty() && !owner_in(files, &rel) {
                orphans.push(rel);
            }
            Ok(())
        })?;
    }
    Ok(orphans)
}

/// Bring the on-disk index/graph up to date with the filesystem — cheap and concurrency-safe.
/// A lock-free `stat` pre-scan short-circuits the common "nothing changed" case with zero writes.
/// Only when a delta exists does it call `index_dir` (which takes the tantivy writer lock + commits).
/// If another process already holds that lock (it is indexing the same delta), this returns a no-op
/// stat instead of erroring: freshness is COOPERATIVE — coordinated by the writer lock, not owned by
/// any one process — so both the CLI and a long-lived MCP server can keep the index fresh safely.
pub fn ensure_fresh(dir: &Path) -> anyhow::Result<IndexStats> {
    ensure_fresh_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
    )
}

/// Multi-root primitive behind `ensure_fresh`: the pre-scan (`scan_delta_at`) and the eventual
/// reindex (`index_dir_at`) both walk EVERY root, keyed by label — the single-root delegate above
/// must NOT be used once `roots` and `state_base` can diverge (state-dir separation), because a
/// scan rooted at `state_base` alone sees none of the actual corpus files there and misreads every
/// already-indexed doc as deleted, DESTRUCTIVELY dropping it on the next reindex.
pub fn ensure_fresh_at(
    roots: &[crate::root::Root],
    state_base: &Path,
) -> anyhow::Result<IndexStats> {
    let manifest = Manifest::load(state_base);
    let delta = scan_delta_at(roots, state_base, &manifest)?;
    if delta.changed.is_empty()
        && delta.removed.is_empty()
        && delta.notes_changed.is_empty()
        && delta.notes_removed.is_empty()
        && delta.empty_mount_roots.is_empty()
    {
        return Ok(IndexStats {
            added: 0,
            removed: 0,
            unchanged: delta.next.files.len() + delta.next.notes.len(),
            ..Default::default()
        });
    }
    // An empty-mount hold (Task 8) falls through here too, even though this pre-scan's own delta
    // shows nothing `changed`/`removed`: `index_dir_at`'s locked pass is what actually persists the
    // dirsig hold-back (see `hold_back_empty_mount_roots`), and skipping it would leave the stale
    // snapshot to be silently recomputed (and re-logged) on every call without ever sticking.
    // Something changed → take the lock and index. index_dir_at recomputes the delta FRESH inside
    // the lock (this pre-scan is lock-free and only decides whether to bother): reusing this delta
    // across the lock boundary would be unsound — a concurrent indexer could land between, and our
    // stale file set would then delete what it just added.
    //
    // WHY THIS IS STILL A PER-FILE WALK, after an attempt to put it on the server's `Freshener`
    // (see `docs/superpowers/specs/2026-12-23-cli-freshness-design.md` and the commit that reverted
    // it): the server's cheap path is gated on the directory-mtime map, and an in-place EDIT does
    // not move a directory's mtime — the map catches additions, deletions and renames only. The
    // server covers that gap twice over, with `lazy_reindex_if_changed` on `read`/`get_source_file`
    // and a background pass that re-stats on a schedule. `kb search`, `grep`, `fd`, `glob` and the
    // graph commands have neither, so for them the per-file stat IS the detection, and
    // `ensure_fresh_noop_then_picks_up_change` is the test that says so.
    match index_dir_at(roots, state_base, false) {
        Ok(s) => Ok(s),
        Err(e) if is_lock_busy(&e) => Ok(IndexStats::default()),
        Err(e) => Err(e),
    }
}

/// True if `e` is a tantivy writer-lock contention error (another process is indexing right now).
fn is_lock_busy(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<TantivyError>(),
        Some(TantivyError::LockFailure(_, _))
    )
}

/// Retry a tantivy index-write/open past a transient Windows filesystem error. A file that was just
/// created (or is still mmap'd by an open reader) can be briefly held by the OS — Windows Defender
/// scanning it, a lingering handle, an in-progress `meta.json` temp+rename — so opening the index or
/// writer, or committing, occasionally fails with a transient IO/lock error. A short BOUNDED backoff
/// (capped attempts) clears it; on other platforms the first attempt succeeds. `is_transient_fs`
/// decides what counts as transient; a structural error propagates immediately, and even a
/// persistently-transient-looking error propagates once the attempt cap is hit (never an infinite loop).
/// How many times [`with_writer_retry`] re-attempts a transient filesystem failure. Five retries at
/// the exponential backoff below spend about 1.55s in total, chosen because the holder is usually a
/// virus scanner working on a file tantivy just wrote rather than anything this process controls.
/// The backoff's per-attempt cap is 800ms, so raising this constant adds flat 800ms steps rather
/// than continuing to double — a deliberate choice, not an oversight (see the sleep call below).
const RETRY_ATTEMPTS: u32 = 5;

pub(crate) fn with_writer_retry<T>(
    mut op: impl FnMut() -> tantivy::Result<T>,
) -> tantivy::Result<T> {
    let mut attempt = 0u32;
    loop {
        match op() {
            Err(e) if attempt < RETRY_ATTEMPTS && is_transient_fs(&e) => {
                attempt += 1;
                // Exponential, because the thing being waited out is not ours. The old budget was
                // linear 40/80/120/160ms — 400ms in total — and the holder is typically Defender
                // scanning a file tantivy just wrote, which routinely takes longer than that. When
                // the budget runs out the error surfaces as a red CI leg indistinguishable from a
                // real failure, which is how two of the three Windows flakes observed on
                // 2026-11-15 looked. 50/100/200/400/800ms spends 1.55s instead; the only cost is
                // that a transient-LOOKING permanent error now takes that long to be reported,
                // and `is_transient_fs` has already excluded the permanent kinds.
                //
                // The `.min(4)` caps each sleep at 50 << 4 = 800ms: a deliberate ceiling on the
                // per-attempt wait, not an accident of the shift. Raising `RETRY_ATTEMPTS` beyond
                // 5 does not keep doubling past 800ms — it adds more 800ms steps instead.
                std::thread::sleep(std::time::Duration::from_millis(
                    50u64 << (attempt - 1).min(4),
                ));
            }
            other => return other,
        }
    }
}

/// `GLOSSA_READ_RETRIES` (default 3) — max retry attempts for a transient corpus-read failure.
fn read_retries() -> u32 {
    std::env::var("GLOSSA_READ_RETRIES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(3)
}

/// `GLOSSA_READ_RETRY_BACKOFF_MS` (default 200) — base backoff; doubles each attempt.
fn read_retry_backoff_ms() -> u64 {
    std::env::var("GLOSSA_READ_RETRY_BACKOFF_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(200)
}

/// `GLOSSA_FRESHEN_DEADLINE_MS` (default 3000) — wall budget for DISCOVERY, not for the call.
///
/// Read that literally, because it is easy to read as "a pass takes at most 3 s" and an embedder
/// did: the check sits BETWEEN directory keys in `scan_scoped_delta_at`'s loop, so once the budget
/// is spent no further directory is scanned — but every file the scan already collected is then
/// indexed to completion, outside any budget. Measured on a developer tree (2026-12-20): a 3 s
/// budget discovered 3 347 files and the pass ran 123 s at ~27 documents/s, in debug and release
/// alike. A pass always finishes and never hangs; it can honestly take minutes.
///
/// (Task 10, D1). Bounds `reindex_dirs_at_locked`'s scoped per-dir walk on the latency-bounded
/// `freshen_blocking_at` path only; `kb index` (`index_dir_at_locked`) is unbounded (`deadline:
/// None`) and always uses the full `read_retries()` budget, never this one.
pub(crate) fn freshen_deadline_ms() -> u64 {
    std::env::var("GLOSSA_FRESHEN_DEADLINE_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        // Test builds default to an effectively-unbounded wall budget. The freshen unit tests assert
        // that a pass COMPLETES (file indexed, sig recorded) — not that it times out — but under a
        // loaded `-j4` box the real 3s budget can elapse mid-pass from CPU starvation alone, dropping
        // the pass into serve-stale and flaking those completion assertions (~1/12). That is a test
        // harness race, not a behavior under test: the two tests that DO exercise a budget drive it
        // explicitly via the `timeout` (lock spin) / `deadline` (reindex) params and never touch this
        // env default. Production keeps the 3s default unchanged.
        .unwrap_or(if cfg!(test) { 600_000 } else { 3000 })
}

/// `GLOSSA_MIN_RESCAN_MS` (default 2000) — minimum spacing between freshen stat-walks (Task 10,
/// D2). Absorbs SMB/NFS attribute-cache lag and caps per-query walk cost on a hot read path where
/// `freshen_now` is awaited on nearly every tool call. Gated in `GlossaServer::freshen_now`
/// (mcp.rs) via `last_freshen_ms`, not here — this just centralizes the env-or-default read.
pub fn min_rescan_ms() -> u64 {
    std::env::var("GLOSSA_MIN_RESCAN_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(2000)
}

/// `GLOSSA_FRESHEN_DUTY_PCT` (default [`crate::index::freshness::DEFAULT_DUTY_PCT`], 2) — the share
/// of wall time freshness passes may occupy, from which the interval between them is derived.
///
/// The server's loop had this as a constant, so the one deployment that needs it could not change
/// it: a corpus whose roots are ALL network shares, where a filesystem watcher can never help and
/// the scan period is the only lever. Raising it shortens the interval proportionally and costs that
/// share of wall time; see `docs/configuration.md`.
///
/// Not clamped here — [`crate::index::freshness::interval_for`] clamps to 1..50, and clamping in two
/// places means two places to disagree. An unparsable or absent value is the default, as with both
/// siblings above.
pub fn freshen_duty_pct() -> u32 {
    std::env::var("GLOSSA_FRESHEN_DUTY_PCT")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(crate::index::freshness::DEFAULT_DUTY_PCT)
}

/// `GLOSSA_NO_WATCH` (`kb mcp --no-watch`, `[retrieval].watch = false`) — do not register a
/// filesystem watcher even in a build that has one.
///
/// It exists because shipping the `watch` feature in the release artifacts removed the only way to
/// turn the watcher off: a customer running a signed offline binary cannot rebuild. On Windows the
/// watcher costs one handle per root and nothing per second, so this is not a performance knob —
/// it is for the Linux case, where one inotify watch per directory is drawn from a budget shared by
/// the whole user (62 313 directories on the measured corpus here). A root that cannot be
/// registered in full is already dropped with a warning, which protects US; it does not protect the
/// neighbouring process that wanted those watches.
///
/// Accepts the usual spellings so neither `=1` nor `=true` surprises an operator. Anything else,
/// including an unparsable value, leaves the watcher on — the same fail-to-default as every knob
/// above, and the safe direction, since the pass stays correct either way.
pub fn watch_disabled() -> bool {
    std::env::var("GLOSSA_NO_WATCH")
        .ok()
        .map(|s| {
            let v = s.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "yes" || v == "on"
        })
        .unwrap_or(false)
}

/// Retry `op` up to `max_retries` times when it fails with an `is_transient` error, sleeping an
/// exponentially-growing backoff between attempts. A permanent failure returns immediately (0 retries).
/// Runs under `spawn_blocking` (freshen) or the CLI thread, so a blocking sleep is acceptable.
fn with_read_retry<T>(
    max_retries: u32,
    backoff_base_ms: u64,
    cancel: CancelCheck<'_>,
    mut op: impl FnMut() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    /// The backoff is slept in slices this long so a cancellation is noticed inside it. Without
    /// that, a shutdown had to wait out the whole remaining backoff per unreadable file — and when
    /// the retry count rose from one to three, that worst case went from 200 ms to 1.4 s at the
    /// default base. Short enough to be imperceptible, long enough not to busy-wait.
    const SLICE_MS: u64 = 50;
    let mut attempt = 0u32;
    loop {
        match op() {
            Err(e) if attempt < max_retries && is_transient(&e) && !cancelled(cancel) => {
                attempt += 1;
                let mut left = backoff_base_ms.saturating_mul(1u64 << (attempt - 1).min(20));
                while left > 0 {
                    if cancelled(cancel) {
                        // Give the caller the transient error it would have got anyway: the
                        // document is then HELD, its directory stays unsettled, and the next pass
                        // retries it. Nothing is lost by stopping here.
                        return Err(e);
                    }
                    let slice = left.min(SLICE_MS);
                    std::thread::sleep(std::time::Duration::from_millis(slice));
                    left -= slice;
                }
            }
            other => return other,
        }
    }
}

/// True for a transient Windows filesystem error surfaced during an index open/commit — safe to
/// retry a bounded number of times. Windows briefly holds a just-written or mmap'd index file
/// (Defender scan, a lingering reader handle, an in-progress atomic temp+rename of `meta.json`), and
/// that contention surfaces through several tantivy frames, not just `PermissionDenied`:
///   - `IoError` of ANY `io::Error` kind — Windows reports a locked / partially-read file as
///     `PermissionDenied`, `Other`, or a raw OS error, so we retry every kind (not just os error 5).
///   - `OpenDirectoryError` / `OpenReadError` / `OpenWriteError` — the directory abstraction wraps the
///     underlying io error before it reaches `TantivyError::IoError`; `meta.json` is read via
///     `atomic_read`, whose failure comes back as `OpenReadError`.
///   - `LockFailure` — the writer lockfile was momentarily held by a racing pass.
///
/// This widening is the hypothesized fix for the intermittent Windows tantivy `meta.json`/commit
/// flakes (`reindex_dirs_matches_full_across_scenarios`,
/// `freshen_blocking_picks_up_new_file_and_is_noop_when_fresh`); the exact error frame is to be
/// confirmed by a CI stress lane. It stays a BOUNDED retry (see `with_writer_retry`'s attempt cap),
/// so a genuinely permanent failure still propagates after a few wasted attempts and can never loop.
/// A structural error (`FieldNotFound`, `SchemaError`, `DataCorruption`, …) is NOT transient and
/// propagates on the first attempt — retrying can't fix it.
fn is_transient_fs(e: &TantivyError) -> bool {
    matches!(
        e,
        TantivyError::IoError(_)
            | TantivyError::OpenDirectoryError(_)
            | TantivyError::OpenReadError(_)
            | TantivyError::OpenWriteError(_)
            | TantivyError::LockFailure(_, _)
    )
}

/// True iff `err`'s chain carries an `io::Error` with a network-transient signature (safe to retry).
/// Permanent (returns false): NotFound (real delete), PermissionDenied, InvalidData, and any
/// extractor/parse error that carries no io::Error (bad CFB/PDF). Transient errno set is matched via
/// `raw_os_error()` because ESTALE(116)/EIO(5) map to `ErrorKind::Uncategorized` — but ONLY on unix:
/// `raw_os_error()` numbers are platform-specific, and on Windows os-error 5 is `ERROR_ACCESS_DENIED`
/// (a genuinely permanent failure, already caught above via `PermissionDenied`), not POSIX EIO. Gating
/// the errno table to unix keeps that collision from misclassifying a real Windows access-denied as
/// transient; on non-unix, only the cross-platform named `ErrorKind`s above apply.
pub fn is_transient(err: &anyhow::Error) -> bool {
    use std::io::ErrorKind;
    for cause in err.chain() {
        let Some(io) = cause.downcast_ref::<std::io::Error>() else {
            continue;
        };
        match io.kind() {
            ErrorKind::NotFound | ErrorKind::PermissionDenied | ErrorKind::InvalidData => {
                return false;
            }
            ErrorKind::TimedOut
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
            | ErrorKind::WouldBlock
            | ErrorKind::Interrupted => return true,
            _ => {}
        }
        // ESTALE 116, ETIMEDOUT 110, ECONNRESET 104, ECONNABORTED 103, EHOSTUNREACH 113,
        // ENETUNREACH 101, ENETDOWN 100, EIO 5 (EIO mid-read over a flaky mount → transient).
        // unix-only: these are POSIX errno numbers and do not carry the same meaning on Windows.
        #[cfg(unix)]
        if let Some(errno) = io.raw_os_error() {
            if matches!(errno, 116 | 110 | 104 | 103 | 113 | 101 | 100 | 5) {
                return true;
            }
        }
    }
    false
}

/// The persisted per-directory map the index was last built from (`.glossa/dirsig`, JSON), or `None`
/// if absent or unparsable (a legacy u64 file parses as `None` → next pass reindexes and rewrites it).
pub fn read_dirsig(dir: &Path) -> Option<BTreeMap<String, DirSig>> {
    std::fs::read_to_string(dir.join(".glossa").join("dirsig"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

/// Persist the directory map atomically (temp + rename), so a concurrent reader never sees a
/// half-written value. Best-effort: failure to record it just means the next read re-scans.
fn write_dirsig(dir: &Path, map: &BTreeMap<String, DirSig>) {
    let glossa = dir.join(".glossa");
    if std::fs::create_dir_all(&glossa).is_err() {
        return;
    }
    let Ok(s) = serde_json::to_string(map) else {
        return;
    };
    // Atomic + retry (temp + rename past transient Windows Access-denied). Best-effort.
    let _ = crate::index::manifest::atomic_write(&glossa.join("dirsig"), s.as_bytes());
}

/// Test helpers shared by both of this module's test modules (`tests` and `incremental_tests`),
/// which each pull them in through `use super::*`.
#[cfg(test)]
fn dsig(mtime_nanos: u128) -> DirSig {
    DirSig {
        mtime_nanos,
        files: 0,
    }
}

/// Put a file's mtime `secs_ago` in the past, so the fold's `FRESH_WINDOW_SECS` exclusion is
/// settled rather than raced against a `thread::sleep` and a coarse filesystem clock.
#[cfg(test)]
fn age(p: &Path, secs_ago: i64) {
    let t = filetime::FileTime::from_unix_time(now_secs() as i64 - secs_ago, 0);
    filetime::set_file_mtime(p, t).unwrap();
}

/// Say "this state directory has no readable signature, so every directory re-diffs" ONCE, on the
/// first pass that finds it, and never again for that directory.
///
/// An unreadable signature makes every corpus directory read as added, and the discovery deadline
/// then spreads that re-diff over many passes rather than landing it in one. A line per pass would
/// therefore repeat for as long as the spread takes and read like a fault, when it is one expected
/// upgrade converging.
///
/// Keyed by state directory, not a process-global `Once`: a server serving several roots has a
/// signature per root, and each one that needs announcing must still be announced.
///
/// Once per EPISODE, not once per process: [`clear_absent_dirsig_announcement`] forgets the key as
/// soon as a readable signature comes back. A permanently unreadable signature is a real state — the
/// spec accepts two binaries sharing one state directory ping-ponging the format — and an operator
/// diagnosing that perpetual re-diff should not be left with one line from hours ago. It also makes
/// a reused temp path behave.
fn announce_absent_dirsig_once(state_base: &Path) {
    let mut g = announced_dirs().lock().unwrap_or_else(|e| e.into_inner());
    if !g.insert(abs_root(state_base)) {
        return;
    }
    #[cfg(test)]
    announce_probe::record(state_base);
    tracing::info!(
        state_base = %state_base.display(),
        "no readable directory signature: re-diffing every directory once, spread across passes"
    );
}

/// The state directories whose missing signature has already been announced. Keyed by
/// [`abs_root`], so `--state-dir ./s` and its absolute form are one directory and not two.
fn announced_dirs() -> &'static std::sync::Mutex<std::collections::HashSet<PathBuf>> {
    static ANNOUNCED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
        std::sync::OnceLock::new();
    ANNOUNCED.get_or_init(Default::default)
}

/// Re-arm [`announce_absent_dirsig_once`] for this state directory: a readable signature is back,
/// so the next absence is a new episode and says so.
fn clear_absent_dirsig_announcement(state_base: &Path) {
    announced_dirs()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&abs_root(state_base));
}

/// The signature read every pass starts with, with the upgrade announcement attached.
///
/// Both pass entry points — the one-shot [`freshen_blocking_reporting_at`] and the worker's
/// `run_pass`, which bypasses it entirely — go through here, so the line fires once wherever the
/// pass is driven from. Routing only the one-shot path meant an MCP server, which always has a
/// worker when one is configured, announced the upgrade zero times.
pub(crate) fn read_dirsig_announcing(state_base: &Path) -> Option<BTreeMap<String, DirSig>> {
    let stored = read_dirsig(state_base);
    match &stored {
        Some(_) => clear_absent_dirsig_announcement(state_base),
        None => announce_absent_dirsig_once(state_base),
    }
    stored
}

/// Test-only record of the order a pass does its two walks in, as a sequence of `"map"`/`"delta"`.
///
/// One probe rather than two counters, because both things that need pinning are in the sequence:
/// how many times the directory map was walked, and whether that happened before the delta. The
/// answer has to be exactly `["map", "delta"]` for the CLI pass — the dirsig it stores must come
/// from the map it diffed AGAINST, or a file edited between the two gets its new state folded into
/// the signature while the manifest keeps the old one, and the next pass answers `Fresh` to an
/// edit that is then invisible.
#[cfg(test)]
pub(crate) mod pass_order_probe {
    use std::cell::RefCell;
    thread_local! { static SEQ: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) }; }
    pub fn record(what: &'static str) {
        SEQ.with(|s| s.borrow_mut().push(what));
    }
    pub fn take() -> Vec<&'static str> {
        SEQ.with(|s| std::mem::take(&mut *s.borrow_mut()))
    }
}

/// Test-only spy on [`announce_absent_dirsig_once`], counting PER state directory so parallel tests
/// cannot read each other's announcements.
#[cfg(test)]
pub(crate) mod announce_probe {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();
    fn seen() -> &'static Mutex<HashMap<PathBuf, usize>> {
        SEEN.get_or_init(Default::default)
    }
    pub fn record(dir: &Path) {
        *seen()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(dir.to_path_buf())
            .or_default() += 1;
    }
    pub fn count(dir: &Path) -> usize {
        seen()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(dir)
            .copied()
            .unwrap_or(0)
    }
}

/// Index one file into an already-open writer + graph: drops the file's old chunks and
/// auto-graph-by-source, extracts chunks, writes each chunk + builds the structural graph
/// (Document/Section nodes, sequential/hierarchy edges), and appends the file's outgoing links
/// to `links`. Returns the file's `FileSig`, or `None` if the file is unreadable.
///
/// Reference (cross-document) link *resolution* is NOT done here — it stays in the callers,
/// since it needs the full document set.
pub fn index_file_into(
    idx: &DocIndex,
    graph: &crate::graph::store::GraphStore,
    writer: &tantivy::IndexWriter,
    // The PRECOMPUTED, already-labeled stored key (`<label>/<relpath>`, or bare `<relpath>` for the
    // back-compat empty-label root) — resolved ONCE by the caller (the walk) via
    // `doc_key(&r.label, root_abs, abs_path)`. Stored verbatim; never recomputed here. This makes
    // this function the single write-boundary for the key (no downstream re-derivation), which is
    // what keeps multi-root keys collision-free.
    doc_key: &str,
    abs_path: &Path,
    links: &mut Vec<(String, String)>,
) -> anyhow::Result<Option<FileSig>> {
    // A stat error propagates (rather than being swallowed to `Ok(None)`): the caller's
    // `with_read_retry` + `is_transient` classify it (Tasks 5/6), and a genuine delete surfaces as
    // `NotFound` — permanent — for the removed-loop to handle, same as any other stat.
    let sig = file_sig(abs_path)?;

    // 1. Extract into a buffer FIRST — this is where the network read (extract.rs's
    //    `std::fs::read`) can fail. Nothing in the index/graph is mutated until extraction fully
    //    succeeds, so a transient read failure (surfaced here via `?`) leaves the prior doc + auto
    //    edges completely intact for this pass — no delete has happened yet.
    let mut chunks: Vec<Chunk> = Vec::new();
    crate::extract::extract_file(abs_path, &mut |mut c: Chunk| {
        // Canonicalize the chunk to the (already-labeled) doc key here, at the single indexing
        // boundary, so the index, the structural graph and section ids all speak ONE form.
        c.doc_path = PathBuf::from(doc_key);
        chunks.push(c);
    })?;

    // 2. Extraction succeeded — now (and only now) drop the old doc and rebuild it from the
    //    buffered chunks. Everything below is unchanged from the prior per-chunk sink body, just
    //    replayed over `chunks` instead of running inside the extract callback.
    writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, doc_key));
    let mut file_links: Vec<String> = Vec::new();
    // Index/graph write errors are intentionally not propagated here: one bad chunk must not abort
    // the whole run (matches the prior per-file behavior). The file is still recorded in the
    // manifest.
    //
    // That last part used to be followed by "a failed write is corrected on the next `reindex`",
    // which is FALSE for an incremental pass and was the whole comfort of this decision. The file
    // goes into the manifest with its current signature, so the next pass compares signatures,
    // finds it unchanged, and never re-extracts it. Only `--force` or an edit to the file itself
    // corrects it — meaning a dropped write leaves the manifest claiming content the index does not
    // have, exactly the mismatch the forced-rebuild ordering above exists to prevent.
    //
    // It also mis-sizes the failure it tolerates. `add_document` returns `Err` when the writer's
    // thread is GONE, not when one document is unpalatable — so on a full disk this is not "one bad
    // chunk" but every remaining chunk of every remaining file, each extracted over the network
    // first and discarded after, with the error surfacing only at commit. Distinguishing a dead
    // writer from a rejected document, and stopping the pass in the first case without recording
    // those files, is an open decision rather than something to change in passing: it alters what a
    // partially-failed pass records, which is the contract the transient-failure branch below owns.
    for (i, c) in chunks.iter().enumerate() {
        let ord = (i + 1) as u64;
        let _ = writer.add_document(doc!(
            idx.fields.body => c.text.clone(),
            idx.fields.body_trigrams => c.text.clone(),
            idx.fields.path => doc_key.to_string(),
            idx.fields.location => store_location(&c.location),
            idx.fields.file_type => c.file_type.clone(),
            idx.fields.ord => ord,
            idx.fields.gate_terms => c.text.clone(),
        ));
        file_links.extend(crate::extract::links::extract_links(&c.text));
    }

    // The document's graph rows are dropped and rebuilt in ONE transaction. Before this, the delete
    // was three bare autocommit statements and the rebuild followed them unwrapped, so between them
    // the document had NO structural rows — on every routine reindex, nothing cancelled — and a
    // reader on another connection saw `neighbors` answer short for it.
    //
    // The closure writes through the `_c` forms because it holds the transaction's connection:
    // `GraphStore::conn` guards a non-reentrant mutex, so anything taking `&GraphStore` in here
    // would deadlock rather than fail.
    let _ = graph.rebuild_document_in_txn(doc_key, |conn| {
        let mut prev_sec: Option<String> = None;
        let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        if !chunks.is_empty() {
            let _ = crate::graph::build::build_document_c(conn, doc_key, sig);
        }
        for (i, c) in chunks.iter().enumerate() {
            let ord = (i + 1) as u64;
            // Section ids are always the ordinal now (see build_section), so `path#n`
            // from resolve_section_ref/neighbors always matches. A heading-less chunk
            // simply has an empty location — display-only, and RankedHit::display_line
            // omits the label segment when it's empty.
            // The graph's per-file `seen` key is still the RENDERED location: `nearest_ancestor`
            // derives a parent by splitting it on `LOCATION_SEP`, which phase 2 replaces with the
            // segments themselves. The index stores the structure instead; the two are separate
            // now, so `loc` exists only for the graph's two uses below.
            let loc = c.location.display();
            let _ = crate::graph::build::build_section_c(conn, c, ord, sig);
            let cur_id = crate::graph::build::section_id(doc_key, &ord.to_string());
            if let Some(prev) = prev_sec.as_deref() {
                let _ = crate::graph::build::link_sequential_c(conn, prev, &cur_id, sig, doc_key);
            }
            if let Some(parent) = crate::graph::build::nearest_ancestor(&seen, &loc) {
                let _ = crate::graph::build::link_parent_c(conn, &cur_id, &parent, sig, doc_key);
            }
            seen.insert(loc, cur_id.clone());
            prev_sec = Some(cur_id);
        }
        Ok(())
    });

    for t in file_links {
        links.push((doc_key.to_string(), t));
    }
    Ok(Some(sig))
}

/// Back-compat wrapper: single empty-label root == state_base == `dir` (co-located, unchanged).
/// `force = true` ignores the manifest and rebuilds every file.
pub fn index_dir(dir: &Path, force: bool) -> anyhow::Result<IndexStats> {
    index_dir_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        force,
    )
}

/// [`index_dir`] reporting `(done, total, phase)` to `progress` as it runs — the single-root
/// convenience form, for a host that has one corpus and keeps its state beside it.
pub fn index_dir_with_progress(
    dir: &Path,
    force: bool,
    progress: &crate::index::progress::Sink,
) -> anyhow::Result<IndexStats> {
    index_dir_at_with_progress(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        force,
        progress,
    )
}

/// Primitive: walk every root, write index/graph/manifest/dirsig under `state_base/.glossa`.
/// `force = true` ignores the manifest and rebuilds every file.
/// Streams each chunk directly into the tantivy writer + graph (constant memory).
pub fn index_dir_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    force: bool,
) -> anyhow::Result<IndexStats> {
    // Cross-process guard: this clears and rewrites `.glossa/index`, which collides with another
    // process doing the same on Windows ("Access is denied"). Hold `.glossa/index.lock` for the
    // whole rebuild; if another process already holds it, skip with a default (no-op) stat rather
    // than racing it — the index is cooperative, so whoever wins leaves it correct. The guard
    // drops at function exit, releasing the lock (RAII).
    let _lock = match crate::index::lock::try_index_lock(state_base) {
        Some(guard) => guard,
        None => {
            eprintln!("index_dir: another process is indexing, skipping");
            // `contended` is the whole difference between this and an empty success. Without it a
            // caller cannot tell "ran, found nothing" from "never looked", and the MCP `index` tool
            // rendered the latter as "indexed: 0 added, 0 removed, 0 unchanged" to someone who had
            // just ASKED for a pass. The single-file form of the same tool already says "index
            // busy"; this path only lacked the means.
            return Ok(IndexStats {
                contended: true,
                ..Default::default()
            });
        }
    };
    index_dir_at_locked(roots, state_base, force)
}

/// [`index_dir_at`] reporting `(done, total, phase)` to `progress` as it runs.
///
/// Takes `index.lock` the same way and returns the same `contended: true` no-op when a peer process
/// holds it — a contended pass reports NOTHING, deliberately: a host must be able to tell "another
/// process is doing this" from "this is taking a while", and a phase tick for work we are not doing
/// would say the opposite. Check `stats.contended` on the result.
pub fn index_dir_at_with_progress(
    roots: &[crate::root::Root],
    state_base: &Path,
    force: bool,
    progress: &crate::index::progress::Sink,
) -> anyhow::Result<IndexStats> {
    let _lock = match crate::index::lock::try_index_lock(state_base) {
        Some(guard) => guard,
        None => {
            eprintln!("index_dir: another process is indexing, skipping");
            return Ok(IndexStats {
                contended: true,
                ..Default::default()
            });
        }
    };
    index_dir_at_locked_with_progress(roots, state_base, force, Some(progress))
}

/// Split a stored doc key into `(label, relpath)` — the inverse of `doc_key`. Mirrors
/// `DocIndex::doc_file`'s matching rule: a single empty-label root is always bare relpath;
/// otherwise the key's `label/` prefix (matched against a configured root) picks it apart.
/// An unmatched label (a stale key from a since-removed root) falls back to treating the whole
/// key as a bare relpath — the same defensive fallback `doc_file` uses.
pub(crate) fn split_doc_key<'a>(key: &'a str, roots: &[crate::root::Root]) -> (&'a str, &'a str) {
    if roots.len() == 1 && roots[0].label.is_empty() {
        return ("", key);
    }
    if let Some((label, rel)) = key.split_once('/') {
        if roots.iter().any(|r| r.label == label) {
            return (label, rel);
        }
    }
    ("", key)
}

/// Resolve collected cross-document links against the current document set, creating `REFERENCES`
/// edges for those that resolve to a real Document node, and returning the `(src, raw_target)` pairs
/// that still don't resolve (target not an indexed doc). Mirrors the resolution `index_dir_locked`
/// did inline; shared with the scoped pass. Multi-root aware: a relative link target is resolved
/// WITHIN the same root as its source (a relative link never crosses roots) — the source's root is
/// found from its stored key's label prefix (`split_doc_key`), and the resolved target is re-keyed
/// with that SAME label via `doc_key`, so cross-root REFERENCES edges are never fabricated.
fn resolve_reference_links(
    roots: &[crate::root::Root],
    graph: &crate::graph::store::GraphStore,
    files: &std::collections::BTreeMap<String, FileSig>,
    links: &[(String, String)],
) -> Vec<(String, String)> {
    // Nothing to resolve → skip touching the filesystem at all (the common case on a scoped
    // pass over a large corpus, where most dirs carry no cross-doc links).
    if links.is_empty() || roots.is_empty() {
        return links.to_vec();
    }
    // Canonicalize only the LINK TARGETS (O(links)), not every corpus document (O(files)) — a
    // scoped reindex pass over a handful of changed dirs must not pay an all-corpus filesystem
    // stat just because a link happened to be present. `canonicalize_stripped` mirrors `abs_root`'s
    // `\\?\`-stripping exactly (unlike `abs_root` itself, it returns `None` on failure rather than
    // falling back to the un-canonicalized path) so the result is in the SAME form as `root_abs`
    // and `rel_key`'s `strip_prefix` actually matches instead of silently falling through to the
    // absolute path.
    let mut unresolved = Vec::new();
    for (src, raw_target) in links {
        let (label, rel) = split_doc_key(src, roots);
        let r = roots.iter().find(|r| r.label == label).unwrap_or(&roots[0]);
        let root_abs = abs_root(&r.path);
        let src_dir = Path::new(rel).parent().unwrap_or_else(|| Path::new(""));
        let dst = canonicalize_stripped(&r.path.join(src_dir).join(raw_target))
            .map(|canon| doc_key(label, &root_abs, &canon))
            .filter(|d| files.contains_key(d));
        match dst {
            Some(dst) if &dst != src && matches!(graph.get_node(&dst), Ok(Some(_))) => {
                let sig = files.get(src).copied().unwrap_or(FileSig {
                    mtime_secs: 0,
                    size: 0,
                });
                let _ = crate::graph::build::link_reference(graph, src, &dst, sig);
            }
            _ => unresolved.push((src.clone(), raw_target.clone())),
        }
    }
    unresolved
}

/// Back-compat delegate: single empty-label root, `state_base = dir`. Assumes `index.lock` is
/// already held by the caller (see `index_dir_at_locked`).
pub fn index_dir_locked(dir: &Path, force: bool) -> anyhow::Result<IndexStats> {
    index_dir_at_locked(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        force,
    )
}

/// Persist the EMPTIED manifest before `--force` deletes the index directory, so that a forced
/// rebuild which dies partway through is retried instead of settling as a permanently empty corpus.
///
/// `--force` resets the manifest in memory and wipes the index. Nothing recorded that it had begun,
/// so a pass that failed after the wipe left the OLD full manifest on disk beside an empty index:
/// the next pass matched every file's signature against that manifest, found nothing changed, took
/// the fast path and reported `added: 0` — a corpus that answers every search with nothing and
/// calls itself fresh, for ever, with no error anywhere. Content was not deleted from the corpus,
/// but it was unreachable and nothing said so.
///
/// A schema migration never had this hole, which is what made it easy to miss here: it writes
/// `index_schema_version` only into the manifest a SUCCESSFUL pass saves (see the end of the pass),
/// so a failed migration leaves the old version on disk and re-migrates next time. `force` is a
/// flag on one invocation and leaves no such trace — hence this write, which is that trace.
///
/// Order is the whole point: save first, wipe second. If the save fails the index is still intact
/// and the pass errors out having changed nothing; if the wipe fails after it, the manifest is
/// already empty and the next pass re-extracts everything, which is the correct outcome either way.
fn reset_manifest_before_wiping_index(
    state_base: &Path,
    manifest: &mut Manifest,
) -> anyhow::Result<()> {
    manifest.save(state_base).with_context(|| {
        format!(
            "recording the start of a forced rebuild under {} — refusing to wipe the index when              the record of having done so cannot be written",
            state_base.display()
        )
    })
}

/// Body of `index_dir_at` assuming `index.lock` is already held by the caller. Records
/// `.glossa/dirsig` = the current directory signature on every return, so a reader's
/// `freshen_blocking` can tell the index reflects the current tree even when the delta was empty
/// (e.g. a temp file came and went).
pub fn index_dir_at_locked(
    roots: &[crate::root::Root],
    state_base: &Path,
    force: bool,
) -> anyhow::Result<IndexStats> {
    index_dir_at_locked_with_progress(roots, state_base, force, None)
}

/// [`index_dir_at_locked`] reporting `(done, total, phase)` to `progress` as it runs. See
/// [`crate::index::progress`] for the sink contract — it is called on this thread, with the index
/// lock held, so it must not block.
pub fn index_dir_at_locked_with_progress(
    roots: &[crate::root::Root],
    state_base: &Path,
    force: bool,
    progress: Option<&crate::index::progress::Sink>,
) -> anyhow::Result<IndexStats> {
    use crate::index::progress::{report, Phase, Progress};
    // Before anything walks: the walk honours a whitelist it does not create.
    ensure_type_whitelist(roots, state_base);
    // force = true rebuilds the DOCUMENT-DERIVED layer from scratch: clear the tantivy index and
    // the auto-* graph (structural + lexical) so stale entries (deleted files, or docs previously
    // indexed under a different path form) cannot linger. The agent/curated reasoning graph in
    // graph.sqlite is PRESERVED — a reindex must not destroy hand/agent-built knowledge.
    // Both resets below throw away the "previously populated" state the empty-mount guard needs —
    // `force` starts from an empty Manifest, and a schema migration clears `manifest.files` — so a
    // root that cannot be read right now contributes nothing to the rebuild and its documents just
    // cease to exist: no diff, no `removed` count, nothing left to hold. Refuse while any root is
    // unreachable; a rebuild is only correct when the whole corpus can actually be seen. The check
    // lives here rather than in the CLI because `kb index --force` is not the only way in: the MCP
    // `index` tool takes `force=true` straight from a client, and the schema migration fires
    // unattended on the first pass after an upgrade — the two cases nobody is watching.
    // `!files.is_empty()` matters: a first index (and a fresh state dir) has nothing to lose, and
    // its manifest reads as a schema migration because the version starts at 0. Refusing there
    // would block the useful partial first pass — index the roots you can reach, name the ones you
    // cannot — which is exactly what an operator wants while still wiring up a share.
    let stored = Manifest::load(state_base);
    // Prior population, read from the INDEX when the manifest cannot say it.
    //
    // Both guards below exist to stop a rebuild from quietly destroying the documents of a root that
    // is unreachable or empty right now, and both read "was this root populated?" out of
    // `stored.files`. That is empty in exactly one situation other than a first pass: the manifest
    // was LOST — deleted, or unparsable, since `Manifest::load` answers both with the default. And a
    // lost manifest also READS as a schema migration, because the default version is 1 against a
    // current 9. So the single state where a rebuild is least intended and most destructive is the
    // one that reached these guards with both of them switched off, wiped the index directory, and
    // re-extracted whatever happened to be mounted at that moment.
    //
    // The index's own documents are the surviving evidence. A genuine first pass opens an empty index
    // here and answers "nothing", which keeps the useful partial first pass — index the roots you can
    // reach, name the ones you cannot — exactly as before.
    //
    // `None` means the index could not be READ, which is not the same as holding nothing — and the
    // difference decides a deletion, so it fails closed: unknown is treated as "every root was
    // populated", which refuses the rebuild instead of performing it blind. Computed whenever a wipe
    // is in prospect (`force` included), not only when the manifest is empty: a root the index holds
    // and the manifest does not is exactly the state a previous lost-manifest pass can leave behind.
    let wipe_in_prospect = force || stored.index_schema_version < INDEX_SCHEMA_VERSION;
    let indexed_labels: Option<std::collections::HashSet<String>> = if wipe_in_prospect {
        match DocIndex::open_or_create_at(roots, state_base).and_then(|i| i.doc_chunks()) {
            Ok(chunks) => Some(
                chunks
                    .into_iter()
                    .filter(|dc| !dc.is_note)
                    .map(|dc| split_doc_key(&dc.key, roots).0.to_string())
                    .collect(),
            ),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "could not read the index to tell whether this corpus was already populated; \
                     treating every root as populated, which refuses a rebuild rather than risking one"
                );
                None
            }
        }
    } else {
        Some(std::collections::HashSet::new())
    };
    let had_prior_anywhere =
        !stored.files.is_empty() || indexed_labels.as_ref().is_none_or(|l| !l.is_empty());
    if wipe_in_prospect && had_prior_anywhere {
        let unreadable = crate::root::unreadable_roots(roots);
        if !unreadable.is_empty() {
            // Paths and OS error text go to the log, which is the operator's side of the fence;
            // the returned error carries labels only. This error crosses the MCP boundary verbatim
            // (the `index` tool returns it to a client), and a corpus root's absolute path plus the
            // OS's reason for refusing it — often naming an account or a host — is not something a
            // client needs in order to learn that a rebuild was declined. The CLI still shows the
            // full detail: `kb index` prints a per-root note before it gets here.
            for (label, path, err) in &unreadable {
                tracing::warn!(root = %label, path = %path.display(), error = %err, "corpus root unreadable; refusing a full rebuild");
            }
            // The message itself now lives on `RebuildDeclined`'s `Display`, so a host reads the
            // roots by `downcast_ref` instead of parsing text. Same string, same `Err`.
            return Err(anyhow::Error::new(RebuildDeclined {
                unreadable: unreadable
                    .iter()
                    .map(|(label, _, _)| {
                        if label.is_empty() {
                            "<unlabeled>".to_string()
                        } else {
                            label.clone()
                        }
                    })
                    .collect(),
                total: roots.len(),
            }));
        }
        // A root that is mounted but lists NOTHING is the other half of the same failure: readable,
        // so the check above passes, yet it contributes no files and the reset leaves its documents
        // with nothing to compare against. `force` is the documented escape hatch for a genuinely
        // emptied root, so it keeps its meaning — but a SCHEMA MIGRATION never asked to empty
        // anything. It fires by itself on the first pass after a version bump, which is exactly
        // when a share may still be coming up, and there is no operator present to notice.
        if !force {
            let vanished: Vec<String> = roots
                .iter()
                .filter(|r| {
                    stored
                        .files
                        .keys()
                        .any(|k| split_doc_key(k, roots).0 == r.label)
                        || indexed_labels.as_ref().is_none_or(|l| l.contains(&r.label))
                })
                .filter(|r| {
                    std::fs::read_dir(abs_root(&r.path))
                        .map(|mut it| it.next().is_none())
                        .unwrap_or(false)
                })
                .map(|r| {
                    if r.label.is_empty() {
                        "<unlabeled>".to_string()
                    } else {
                        r.label.clone()
                    }
                })
                .collect();
            if !vanished.is_empty() {
                anyhow::bail!(
                    "refusing the index schema migration: {} previously-populated corpus root(s) \
                     now list no entries at all ({}) — a migration rebuilds from an empty manifest, \
                     so their documents would be dropped. Check the mount, then re-run; \
                     `kb index --force` is the way to make a deliberate emptying stick.",
                    vanished.len(),
                    vanished.join(", ")
                );
            }
        }
    }
    let mut manifest = if force { Manifest::default() } else { stored };
    let schema_migrate = manifest.index_schema_version < INDEX_SCHEMA_VERSION;
    if force {
        reset_manifest_before_wiping_index(state_base, &mut manifest)?;
        let _ = std::fs::remove_dir_all(state_base.join(".glossa").join("index"));
    } else if schema_migrate {
        let _ = std::fs::remove_dir_all(state_base.join(".glossa").join("index"));
        manifest.files.clear();
        manifest.notes.clear();
    }
    let idx = DocIndex::open_or_create_at(roots, state_base)?;
    let graph = crate::graph::store::GraphStore::open(state_base)?;
    // Both full-coverage passes drop the auto layer wholesale and let the walk rebuild it. A schema
    // migration needs this as much as `--force` does, and for a reason easy to miss: the branch
    // above clears `manifest.files` BEFORE the delta is computed, so `delta.removed` (manifest files
    // no longer on disk) comes back EMPTY. Without this, every migration strands the auto Sections
    // and edges of files deleted since the last pass — dangling nodes that `graph doctor`/`prune`
    // then act on. Coverage is sound either way: with the manifest cleared, the pass re-extracts and
    // re-builds every document.
    if force || schema_migrate {
        graph.delete_auto()?;
    }
    // A label the configuration RENAMED is not a root that left and another that arrived: the
    // documents are the same documents at the same paths, and only the label half of their keys
    // moved. Rewrite the five stores that embed a key, in place, and the pass below then finds a
    // corpus whose keys already match the configuration and nothing to re-extract.
    //
    // Skipped under `force` and under a schema migration, which have already emptied the manifest
    // and the index: with nothing left to move, every document is re-extracted anyway — and the
    // guards above read `stored.files` through `split_doc_key`, which cannot resolve a label the
    // configuration no longer has.
    if !force && !schema_migrate {
        manifest = apply_label_renames_locked(roots, state_base, manifest, &idx, &graph)?;
    }
    // The delta drives everything below in a single tree walk (over ALL roots): the hot-path gate
    // skips all work when nothing changed, the walk-free indexing loop re-extracts just
    // `delta.changed`, and the notes pass reuses the same `notes_changed`/`notes_removed`. Under
    // `force`/schema-migrate the manifest was reset, so every file/note shows up as changed and is
    // re-added.
    // Walked BEFORE the delta, and the only map this pass takes — both dirsig write sites below
    // settle from this one. Settling from a map walked AFTER the delta loses edits rather than
    // delaying them: a file edited after `scan_delta_at` read its `file_sig`, but before a
    // post-pass walk reached its directory, would have its NEW state folded into the stored
    // signature while the manifest kept the OLD one. The next pass then compares equal, answers
    // `Fresh`, and the edit stays invisible until something else moves in that directory — the
    // exact failure the fold exists to remove, masked by the fold itself.
    // `reindex_dirs_at_locked` takes its caller's pre-pass map for the same reason.
    // The `Result` is carried rather than unwrapped here: a failed map read must leave the dirsig
    // alone at WHICHEVER site runs, and that rule now has to hold in two places instead of one.
    // The walk is what discovers how many files there are, so this phase reports its start and
    // nothing else — a denominator would have to be invented, and an invented one is worse than
    // none for a UI that has to decide between a bar and a spinner.
    report(progress, Progress::starting(Phase::Scanning, None));
    let pre_pass_map = dir_mtime_map_at(roots, state_base);
    let mut delta = scan_delta_at(roots, state_base, &manifest)?;
    if !force
        && delta.changed.is_empty()
        && delta.removed.is_empty()
        && delta.notes_changed.is_empty()
        && delta.notes_removed.is_empty()
        && delta.empty_mount_roots.is_empty()
        && delta.stat_failed.is_empty()
    {
        // A FAILED map read must leave the dirsig alone, not replace it with an empty one. An
        // empty map settles as "no directories exist", so the next pass diffs every directory as
        // `added` and does a full re-walk plus a full re-extraction -- on the measured
        // 62,313-directory tree, the whole corpus, from one transient I/O error. No data is lost;
        // the cost is a complete reindex nobody asked for and nothing reported.
        match &pre_pass_map {
            Ok(cur) => write_dirsig(state_base, cur),
            Err(e) => tracing::warn!(
                error = %e,
                "could not read the directory map; leaving the dirsig as it was (the next pass re-diffs)"
            ),
        }
        return Ok(IndexStats {
            added: 0,
            removed: 0,
            unchanged: delta.next.files.len() + delta.next.notes.len(),
            ..Default::default()
        });
    }
    // Two kinds of hold must NOT take the fast no-op path above, for one reason: that path writes
    // the dirsig straight from the CURRENT dir-mtime map, bypassing `settled_dirsig`, so anything it
    // settles can never re-trigger a rescan. Falling through to the full pass below still finds
    // nothing to (re)extract -- `delta.changed` is empty, so the indexing loop does no work -- but
    // its dirsig-advance step holds the affected dirs back, and the next freshen keeps re-diffing
    // them instead of settling.
    //
    // 1. An empty-mount hold (Task 8), which would otherwise permanently mask the held root once
    //    the share comes back. `hold_back_empty_mount_roots` reverts its dir keys to `stored`.
    // 2. A transient `stat` failure, which `unsettled_extra` holds back in the full pass. This one
    //    was missing and is worse than it looks: a file with no manifest entry yet does not even
    //    reach `next.files` on a transient stat (see `scan_dir_delta_into`'s `is_transient` arm),
    //    so it lands in NONE of the gate's other sets -- while the ADD that created it has already
    //    moved its directory's mtime. The fast path would settle the dir at that new mtime and the
    //    file would stay invisible until something else moved it. Pinned by
    //    `a_transient_stat_does_not_let_the_fast_path_settle_the_dir`.

    let mut writer = with_writer_retry(|| idx.index.writer(50_000_000))?;
    let mut stats = IndexStats::default();
    let mut next = Manifest::default();

    let mut links: Vec<(String, String)> = Vec::new();
    // Files we actually (re)indexed this pass — re-stat'd at the end so a file that changed while
    // we were indexing it holds back its dir's dirsig entry (see `unsettled_dirs_at`).
    let mut indexed: Vec<(String, FileSig)> = Vec::new();
    // Progress printing is OURS only while nobody else is rendering it. A sink means the caller
    // draws its own — `kb index`'s bar, a host's UI — and a line per file underneath a live bar
    // corrupts it (the collision we already hit once with the graph progress bar). Error lines are
    // not progress and are never suppressed.
    let quiet = progress.is_some();
    if !quiet {
        eprintln!("indexing files under {} root(s)...", idx.roots.len());
    }
    // Announced BEFORE the loop, with the real denominator: `delta.changed` is already the exact
    // set to be re-extracted, so unlike the walk this phase knows its total from the first tick.
    report(
        progress,
        Progress::starting(Phase::Indexing, Some(delta.changed.len() as u64)),
    );
    let mut indexed_n: u64 = 0;
    // Drive indexing off the delta we already computed — do NOT walk the tree again just to re-stat
    // every file. `delta.next.files` is the full current file set (with signatures) that
    // `scan_delta_at` produced in a single walk, so it becomes `next.files` directly; `delta.changed`
    // is exactly the subset needing (re)extraction (under `force`/schema-migrate the manifest was
    // reset, so every file is "changed" and re-extracted — same as before). This removes one of the
    // redundant full walks per `kb index`/`ensure_fresh` pass (the "reindex is slower than early
    // versions" report).
    next.files = std::mem::take(&mut delta.next.files);
    // Dirs held back from this pass's dirsig advance for a reason OTHER than "the indexed file's
    // sig moved under us" (that's `unsettled_dirs_at`, computed after the loop from `indexed`):
    // a stat that failed transiently this scan (Task 4), or a read that failed transiently even
    // after retrying (below) — either way the file wasn't settled at a known-good sig this pass,
    // so its dir must be re-diffed next freshen rather than assumed fresh.
    let mut unsettled_extra: std::collections::HashSet<String> = std::collections::HashSet::new();
    for key in &delta.stat_failed {
        unsettled_extra.insert(parent_dir_key_at(key, &idx.roots));
    }
    let retries = read_retries();
    let backoff = read_retry_backoff_ms();
    for doc_key_str in &delta.changed {
        let Some(&sig) = next.files.get(doc_key_str) else {
            continue;
        };
        if !delta.walked.contains(doc_key_str) {
            continue;
        }
        // Rebuilt rather than remembered — `doc_file_in` resolves the key's label against the roots,
        // which is what every `read` does with the same key.
        let abs = &doc_file_in(&idx.roots, doc_key_str);
        if !quiet {
            eprintln!("  + {doc_key_str}");
        }
        indexed_n += 1;
        report(
            progress,
            Progress {
                phase: Phase::Indexing,
                done: indexed_n,
                total: Some(delta.changed.len() as u64),
            },
        );
        // `None`: this is `kb index`'s full pass, which has no cancellation to honour.
        let res = with_read_retry(retries, backoff, None, || {
            index_file_into(&idx, &graph, &writer, doc_key_str, abs, &mut links)
        });
        match res {
            Ok(_) => {
                indexed.push((doc_key_str.clone(), sig));
                stats.added += 1;
            }
            Err(e) if is_transient(&e) || reads_empty_despite_size(abs) => {
                // Transient even after exhausting retries: do NOT persist the new sig. Revert to
                // the OLD sig if the file was in the prior manifest (preserves the prior doc +
                // guarantees a "changed" verdict next pass); if it's brand-new, remove it entirely
                // (stays "new" next pass). Either way the doc is not erased and the file is
                // retried — mirrors `scan_delta_at`'s transient-stat handling above.
                match manifest.files.get(doc_key_str) {
                    Some(&old) => {
                        next.files.insert(doc_key_str.clone(), old);
                    }
                    None => {
                        next.files.remove(doc_key_str);
                    }
                }
                unsettled_extra.insert(parent_dir_key_at(doc_key_str, &idx.roots));
                stats.transient_failures += 1;
                eprintln!("retry exhausted {doc_key_str}: {e}");
                let why = if is_transient(&e) {
                    "transient read failure"
                } else {
                    "read returned no bytes though the file has a size — not a document defect"
                };
                tracing::warn!(path = %doc_key_str, error = %e, "{why}; will retry next pass");
            }
            Err(e) => {
                // Permanent (bad CFB/PDF, InvalidData, PermissionDenied, NotFound): a single
                // unreadable/corrupt file must NOT abort the whole index — log and skip it. The
                // current sig is already in `next.files`, so a later pass treats it as unchanged
                // and does not retry it every time (matches today's bad-.doc skip).
                eprintln!("skip {}: {e}", abs.display());
                stats.permanent_skips += 1;
                stats.errors.push((doc_key_str.clone(), e.to_string()));
                tracing::warn!(path = %doc_key_str, error = %e, "permanent read failure; skipping (not retried)");
            }
        }
    }
    stats.unchanged = next
        .files
        .len()
        .saturating_sub(stats.added + stats.errors.len() + stats.transient_failures);

    for old_path in manifest.files.keys() {
        if !next.files.contains_key(old_path) {
            writer.delete_term(tantivy::Term::from_field_text(
                idx.fields.path,
                old_path.as_str(),
            ));
            graph.delete_auto_by_source(old_path)?;
            // Also drop auto edges OTHER docs authored pointing AT this now-removed doc (e.g. a
            // REFERENCES edge whose source_path is the referencing doc, not this one), so a
            // deleted document doesn't leave a dangling edge behind (mirrors reindex_dirs_locked).
            graph.delete_auto_by_target(old_path)?;
            stats.removed += 1;
        }
    }
    // The loop above diffs the MANIFEST's keys, so it is blind to documents the manifest never knew
    // about — and after a lost manifest (`Manifest::load` answers a deleted or unparsable file with
    // the default) that is every document in the index. They stay searchable, referenced by nothing,
    // for ever; a root dropped in the same window keeps serving its documents with nothing left to
    // notice them. This pass walked every root under no discovery deadline, so `next.files` IS the
    // complete corpus and anything outside it is an orphan.
    //
    // Gated hard, because the remedy is deletion:
    // - only when the manifest arrived empty. A normal pass has keys and the loop above suffices; a
    //   genuine first pass, and `--force`/migration, meet an index dir that was just removed, so the
    //   sweep finds nothing and costs one term-dictionary scan.
    // - never while this pass HELD something back. A held root's documents do reach `next.files`,
    //   but a file whose stat failed transiently does NOT (see `scan_dir_delta_into`), and pruning
    //   that would delete a document sitting right there on disk.
    // - notes are skipped outright. They are the agent's own writes, their manifest half is behind
    //   the `notebook` feature, and a build without it has an empty `next.notes` — so a sweep that
    //   trusted it would delete every note document the moment such a build served the state dir.
    //   `is_note` comes from the index's own `file_type` postings, not from the manifest.
    if delta.complete_walk {
        let (orphans, held) = plan_orphan_sweep(&idx, roots, state_base, &delta, &next.files)?;
        for key in &orphans {
            writer.delete_term(tantivy::Term::from_field_text(
                idx.fields.path,
                key.as_str(),
            ));
            graph.delete_auto_by_source(key)?;
            graph.delete_auto_by_target(key)?;
            stats.removed += 1;
        }
        if !orphans.is_empty() {
            tracing::warn!(
                orphans = orphans.len(),
                "the manifest named no documents while the index held some — it was lost or \
                 unreadable; dropped the documents this walk did not find on disk"
            );
        }
        // Held roots join the empty-mount list, which is what the dirsig hold-back and the
        // `empty_mount_holds` counter already read — same meaning, prior population evidenced by the
        // index instead of the manifest that went missing.
        for label in held {
            if !delta.empty_mount_roots.contains(&label) {
                tracing::warn!(
                    root = %label,
                    "the manifest is lost and this root holds documents but listed nothing; holding it rather than dropping them"
                );
                delta.empty_mount_roots.push(label);
            }
        }
    }
    // Cross-document REFERENCES: resolve collected link targets against indexed documents.
    // Links carried over from the prior manifest (sources this pass left `unchanged`, so they were
    // never reindexed and never re-collected into `links`) are retried too, so a dangling link gets
    // picked up the moment its target appears even if the source itself never changes again. Drop
    // carry-overs whose source no longer exists so a deleted doc can't leave a phantom edge.
    let fresh_srcs: std::collections::HashSet<String> =
        links.iter().map(|(src, _)| src.clone()).collect();
    for (src, target) in &manifest.unresolved_links {
        if next.files.contains_key(src) && !fresh_srcs.contains(src) {
            links.push((src.clone(), target.clone()));
        }
    }
    // Links that still don't resolve (target not an indexed doc yet) ride along in the manifest so
    // a later pass that adds the target can pick the edge back up.
    //
    // Bracketed on stderr like the sidecar below: everything from here to the end of the pass runs
    // after the last per-file progress line, so without these markers a long silent pause at the
    // end of `kb index` is unattributable — to an operator watching it, and to the measurement
    // harness, which could only report the whole tail as one lump.
    if !quiet {
        eprintln!(
            "resolving cross-document references: {} links...",
            links.len()
        );
    }
    // Counted in links rather than files, and reported as one step: `resolve_reference_links` is a
    // single call with no per-link seam to tick from, so a host gets the size of the work and then
    // its completion. Inventing per-link ticks would mean restructuring a function for a progress
    // bar's benefit.
    report(
        progress,
        Progress::starting(Phase::Links, Some(links.len() as u64)),
    );
    next.unresolved_links = resolve_reference_links(&idx.roots, &graph, &next.files, &links);
    if !quiet {
        eprintln!(
            "references resolved ({} still unresolved)",
            next.unresolved_links.len()
        );
    }
    // Notebook notes: index every changed note as a single `"note"` chunk (delete-by-path is
    // idempotent, so a note that was also written through in-process re-adds cleanly), and drop
    // removed notes. Notes never create graph nodes (§6 of the spec) — only search chunks.
    #[cfg(feature = "notebook")]
    {
        let notes_root = state_base.join(".glossa").join("notes");
        // Absent entirely in a build without `notebook`, which is why the phase sequence is
        // documented as "these in this order, some possibly absent", not as five fixed steps.
        report(
            progress,
            Progress::starting(Phase::Notes, Some(delta.notes_changed.len() as u64)),
        );
        let mut notes_n: u64 = 0;
        for rel in &delta.notes_changed {
            let body = match std::fs::read_to_string(notes_root.join(rel)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("index notes: skip {rel}: {e}");
                    delta.next.notes.remove(rel);
                    continue;
                }
            };
            writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
            let _ = writer.add_document(doc!(
                idx.fields.body => body.clone(),
                idx.fields.body_trigrams => body.clone(),
                idx.fields.path => rel.clone(),
                // A note has no `Chunk`, but its location is still a label and still goes
                // through the one serializer: written by hand, `note` would be stored unquoted
                // and read back as an empty label.
                idx.fields.location => store_location(&Location::Label("note".into())),
                idx.fields.file_type => "note",
                idx.fields.ord => 1u64,
                idx.fields.gate_terms => body.clone(),
            ));
            stats.added += 1;
            notes_n += 1;
            report(
                progress,
                Progress {
                    phase: Phase::Notes,
                    done: notes_n,
                    total: Some(delta.notes_changed.len() as u64),
                },
            );
        }
        for rel in &delta.notes_removed {
            writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
            stats.removed += 1;
        }
        next.notes = std::mem::take(&mut delta.next.notes);
    }
    // Commit under the bounded transient-FS retry — the commit writes+renames `meta.json`, the same
    // frame that flakes on Windows (Defender / a racing reader briefly holds it). Idempotent: the
    // writer's pending ops stay staged, so re-committing after a transient failure is safe. No
    // garbage collection here: `writer` is this one writer, built once above, so each retry calls
    // `prepare_commit` on the SAME writer and its stamper hands out a fresh opstamp every time —
    // there is no same-named `.del` for a retry to collide with (contrast `DocIndex::write_chunks`,
    // which reopens the writer per attempt).
    if !quiet {
        eprintln!("committing index...");
    }
    report(progress, Progress::starting(Phase::Committing, None));
    with_writer_retry(|| writer.commit())?;
    if !quiet {
        eprintln!("index committed");
    }
    next.index_schema_version = INDEX_SCHEMA_VERSION;
    next.root_identity =
        advance_root_identity(&manifest.root_identity, roots, &delta.identity_frozen);
    next.save(state_base)?;
    // Advance dirsig, holding back any dir whose file changed mid-pass so a full index can't poison
    // the dir-mtime gate either (mirrors reindex_dirs_locked).
    // Same rule as the fast path above: no map, no dirsig write. The alternative -- an empty map
    // through `unwrap_or_default` -- wipes the stored dirsig and costs a full re-walk of the corpus
    // on the next pass.
    let Ok(cur) = &pre_pass_map else {
        tracing::warn!(
            "could not read the directory map before indexing; leaving the dirsig as it was \
             (the next pass re-diffs)"
        );
        stats.empty_mount_holds = delta.empty_mount_roots.len();
        stats.unfiltered_roots = delta.unfiltered_roots;
        stats.filtered_by_type = delta.filtered_by_type;
        return Ok(stats);
    };
    let stored = read_dirsig(state_base).unwrap_or_default();
    let mut unsettled = unsettled_dirs_at(&idx.roots, &indexed, &delta.walked);
    unsettled.extend(unsettled_extra); // transient read + transient stat dirs hold back their dirsig
    hold_back_empty_mount_roots(
        &idx.roots,
        &delta.empty_mount_roots,
        cur,
        &stored,
        &mut unsettled,
    );
    stats.unsettled_holds = unsettled.len();
    // The `r:` entry must carry the identity we RECORDED, not the one configured: a frozen label
    // keeps its old pair in the manifest, and a dirsig claiming the new one would let the freshness
    // gate match on the next pass and skip the scan that would notice the freeze. Two records of
    // one fact, advanced by two rules, is how the previous round's fix was bypassed — so they
    // advance by one rule now.
    let mut settled = settled_dirsig(cur, &stored, &unsettled);
    settled.insert("r:".to_string(), root_identity_sig_of(&next.root_identity));
    write_dirsig(state_base, &settled);
    stats.empty_mount_holds = delta.empty_mount_roots.len();
    stats.unfiltered_roots = delta.unfiltered_roots;
    stats.filtered_by_type = delta.filtered_by_type;
    // The pass's own result line. Without it a correct run is indistinguishable from a wedged one:
    // the nine `warn!` on this path all describe trouble, and silence meant either "fine" or
    // "stopped", with no way to tell. `held` is the count the deadline left for the next pass.
    tracing::info!(
        added = stats.added,
        removed = stats.removed,
        unchanged = stats.unchanged,
        held = delta.deadline_held_dirs.len(),
        "index pass done"
    );
    Ok(stats)
}

/// Reindex ONE corpus document, assuming the caller already holds `index.lock`. Drops the file's old
/// chunks + auto-graph-by-source and rebuilds them, resolves its outgoing references against the
/// current document set, commits, and records the new signature in the manifest. `None` if the file
/// is gone/unreadable (manifest is left unchanged so a later pass can drop it).
pub fn index_one_file_locked(dir: &Path, rel: &str) -> anyhow::Result<Option<FileSig>> {
    index_one_file_locked_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        rel,
    )
}

/// Multi-root primitive behind `index_one_file_locked`: reindex ONE document, given by its stored
/// doc key `rel` (bare relpath for the back-compat single empty-label root, `<label>/<relpath>`
/// otherwise), resolving it to a real file via `doc_file_in(roots, rel)` — so a key addressing a
/// SECONDARY root reindexes from that root's disk, not `roots[0]`. State (index/graph/manifest)
/// lives under `state_base`, exactly like `index_dir_at`. Used by `kb index --file` and the MCP
/// `read`/`index` tools' lazy single-file reindex.
/// Is a stat/read failure for `abs` CONFIRMED absence — the one case a batch may turn into a delete?
///
/// An allowlist, like `is_corpus_relative_key`, and for the same reason: written the other way round
/// (transient is held, everything else deletes) the SAFE case has to be enumerated, and anything the
/// enumeration misses removes documents from the index. A query now submits `Documents` jobs for
/// whatever looks stale, so an unclassified error there is a query deleting data.
///
/// Two conditions, both required:
/// * the error chain carries `io::ErrorKind::NotFound` — not merely "unreadable";
/// * the document's ROOT is readable and not suspiciously empty. `scan_delta_at` already holds a
///   root back on both of those (an unreadable root, and a previously-populated root whose walk
///   came back empty); without the same check here, an unmounted share answers `NotFound` for every
///   document under it and a single search would delete the whole corpus from the index.
fn absence_is_confirmed(
    roots: &[crate::root::Root],
    key: &str,
    abs: &Path,
    e: &anyhow::Error,
) -> bool {
    let not_found = e
        .chain()
        .any(|c| matches!(c.downcast_ref::<std::io::Error>(), Some(io) if io.kind() == std::io::ErrorKind::NotFound));
    if !not_found {
        return false;
    }
    if !root_for_key(roots, key).is_some_and(root_still_holds_content) {
        return false;
    }
    // The ROOT being healthy is not enough. A junction or a DFS link partway down can point at an
    // unavailable share while the root above it reads fine, and Windows maps `ERROR_BAD_NETPATH` to
    // `NotFound` — so every document beneath it would answer "absent" and one search would delete
    // the whole subtree from the index. The document's own parent has to be readable as well.
    abs.parent().is_some_and(|d| std::fs::read_dir(d).is_ok())
}

/// The root a document key resolves against — the SAME selection [`doc_file_in`] makes, by label.
///
/// Not a path-prefix search: with nested roots (`C:\x` and `C:\x\y`) a prefix match returns
/// whichever comes first, which may be a different root than the one the path was built from, and
/// then a readability check would consult the wrong directory.
fn root_for_key<'a>(roots: &'a [crate::root::Root], key: &str) -> Option<&'a crate::root::Root> {
    if roots.len() == 1 && roots[0].label.is_empty() {
        return roots.first();
    }
    let label = key.split_once('/').map(|(l, _)| l)?;
    // NO fallback to `roots[0]`. `doc_file_in` has one, and its own comment promises that fallback
    // is never a corpus write path — but it IS the path a stat takes, so a key whose label matches
    // no root resolves under the first root, stats `NotFound` there, and would be confirmed absent.
    // A root dropped or relabelled in config would then have its documents deleted by one search.
    // Unresolvable means no opinion, which means no deletion.
    roots.iter().find(|r| r.label == label)
}

/// Does `root` still hold something a corpus walk would see?
///
/// `.glossa` does not count, and that exclusion is the whole point: in the co-located default the
/// state directory lives INSIDE the single root, so "the directory has at least one entry" is true
/// of an emptied corpus too — and the guard it was meant to be would never fire. A share that mounts
/// empty, or a corpus directory whose contents vanished, must hold its documents rather than have a
/// single search delete every one of them.
fn root_still_holds_content(root: &crate::root::Root) -> bool {
    match std::fs::read_dir(&root.path) {
        Ok(entries) => entries
            .flatten()
            .any(|e| e.file_name() != std::ffi::OsStr::new(".glossa")),
        // Unreadable: no opinion, so no deletion.
        Err(_) => false,
    }
}

/// What a batch did to each document it was given.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BatchOutcome {
    /// Reindexed from disk, in the order they were extracted (ascending size).
    pub indexed: Vec<String>,
    /// Absent from disk, so dropped from the index and the manifest.
    pub removed: Vec<String>,
    /// Not this batch's to touch: outside every root, or a notebook note.
    pub refused: Vec<String>,
    /// How many times THIS call saved the manifest. The one-save contract is otherwise
    /// unobservable — a loop over `index_one_file_locked_at` leaves every other assertion green
    /// while paying N saves. It lives here rather than in a process-global counter because tests
    /// run in parallel and a global one reads every sibling test's saves too.
    #[cfg(test)]
    pub manifest_saves: usize,
    /// Present in the manifest but NOT confirmed absent (see [`absence_is_confirmed`]) — carried
    /// forward untouched, neither reindexed nor removed. On a network share a blip is ordinary, and
    /// treating one as a deletion would let a SEARCH remove documents from the index.
    pub held: Vec<String>,
}

/// Is `key` shaped like a document key — a plain relative path that cannot escape a corpus root?
///
/// [`doc_file_in`] resolves a key with `root.join(key)`, and `Path::join` REPLACES the base when the
/// argument is absolute. A key reaching us from a tool argument is attacker-controlled, so without
/// this guard `C:\Windows\win.ini` or `/etc/shadow` would be joined to nothing and statted as-is —
/// an existence oracle for the whole filesystem. On Windows a UNC key (`\\host\share\x`) is worse
/// than an oracle: merely statting it opens an SMB connection to `host`, which hands that host an
/// NTLM handshake.
///
/// Keeping only `Component::Normal` rejects all of it at once — absolute paths (`RootDir`), drive
/// and UNC prefixes (`Prefix`), and `..` (`ParentDir`) — and that is exactly the shape a real doc
/// key has. An empty key has no components at all, so it is rejected explicitly.
pub(crate) fn is_corpus_relative_key(key: &str) -> bool {
    let p = Path::new(key);
    !key.is_empty()
        && !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Resolve `key` to the corpus file it names, or `None` when it names anything outside the corpus.
///
/// The shape check above is necessary but NOT sufficient, because it validates a different string
/// from the one that gets joined. [`doc_file_in`] splits a labelled key at its first `/` and joins
/// only the remainder, so `lab/C:/Windows/win.ini` passes as a whole — a drive letter is a `Prefix`
/// only at the START of a path, and mid-path it is an ordinary component — while its remainder
/// `C:/Windows/win.ini` is drive-absolute and replaces the root. `lab//etc/passwd` is the same
/// trick without a drive: `components()` collapses the doubled separator, so the whole key looks
/// plain, and the remainder `/etc/passwd` is rooted.
///
/// Checking the RESOLVED path against the roots closes that gap, because it tests what was
/// actually consumed rather than what was inspected. `starts_with` is lexical, which is exactly
/// right here: the shape check has already removed `..`, so no surviving key can climb back out,
/// and nothing has to exist on disk for the test to be sound.
pub(crate) fn resolved_corpus_file(idx: &DocIndex, key: &str) -> Option<PathBuf> {
    if !is_corpus_relative_key(key) {
        return None;
    }
    let f = doc_file_in(&idx.roots, key);
    idx.roots
        .iter()
        .any(|r| f.starts_with(&r.path))
        .then_some(f)
}

/// Order `index_documents_locked_at` extracted in, for `a_batch_extracts_in_ascending_file_size`.
/// A test-only sink rather than a parameter: the ordering is an internal decision and no caller
/// should be able to observe or override it.
#[cfg(test)]
pub(crate) static BATCH_ORDER: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Reindex a SET of corpus documents as one unit, assuming the caller already holds `index.lock`.
///
/// One writer, one commit, one manifest save for the whole set — the difference between this and a
/// loop over [`index_one_file_locked_at`], which pays all three per document (roughly 76 MB of work
/// to record one edited file at 100k documents, measured 2026-12-22).
///
/// - **Absent is a DELETE, not an error.** The commonest stale hit is a rename or a deletion, so
///   `stat` fails; such a document is dropped from the index and the manifest, and never fails the
///   batch around it.
/// - **A `rel` outside every root, or naming a notebook note, is REFUSED.** `rel` arrives here from
///   the agent-facing `index` tool and from `lazy_reindex_if_changed`, so this is a trust boundary.
///   Notes share this index and its `path` field, so a note reaching a document batch would be
///   removed by the absent-is-a-DELETE rule — the guard sits here rather than at each of the eight
///   callers.
/// - **Extraction runs smallest-first.** Per-file extraction is linear in size, so with one large
///   document among several an arbitrary order can spend a whole search budget on it and refresh
///   nothing.
pub fn index_documents_locked_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    rels: &[String],
) -> anyhow::Result<BatchOutcome> {
    let mut out = BatchOutcome::default();
    if rels.is_empty() {
        return Ok(out);
    }
    let manifest_notes = Manifest::load(state_base).notes;
    let idx = DocIndex::open_or_create_at(roots, state_base)?;

    // Partition before opening a writer, so a batch of nothing but refusals costs no commit.
    let mut todo: Vec<(String, Option<u64>)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for rel in rels {
        if !seen.insert(rel.clone()) {
            continue;
        }
        // `resolved_corpus_file` validates what is actually JOINED, not just the key's shape: a
        // labelled key's remainder is what reaches `root.join`, and `docs/C:/Windows/system.ini`
        // looks plain as a whole while its remainder replaces the root entirely.
        let Some(abs) =
            resolved_corpus_file(&idx, rel).filter(|_| !manifest_notes.contains_key(rel))
        else {
            out.refused.push(rel.clone());
            continue;
        };
        // Classify at the FIRST stat. A transient failure is held here, so `index_file_into` is
        // never attempted for it — and a document that fails this probe is not stat'd twice.
        match file_sig(&abs) {
            Ok(sig) => todo.push((rel.clone(), Some(sig.size))),
            // `None` marks it for deletion; anything short of CONFIRMED absence is held instead.
            Err(e) if absence_is_confirmed(roots, rel, &abs, &e) => todo.push((rel.clone(), None)),
            Err(_) => out.held.push(rel.clone()),
        }
    }
    if todo.is_empty() {
        return Ok(out);
    }
    // Ascending size; absent files (no signature) last — they are a `delete_term` and cost nothing.
    todo.sort_by_key(|(rel, size)| (size.is_none(), *size, rel.clone()));

    let graph = crate::graph::store::GraphStore::open(state_base)?;
    let mut writer = with_writer_retry(|| idx.index.writer(50_000_000))?;
    let mut links: Vec<(String, String)> = Vec::new();
    let mut sigs: Vec<(String, FileSig)> = Vec::new();
    for (rel, _) in &todo {
        let abs = idx.doc_file(rel);
        #[cfg(test)]
        BATCH_ORDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(rel.clone());
        match index_file_into(&idx, &graph, &writer, rel, &abs, &mut links) {
            Ok(Some(sig)) => {
                sigs.push((rel.clone(), sig));
                out.indexed.push(rel.clone());
            }
            Ok(None) => {
                writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
                out.removed.push(rel.clone());
            }
            // Anything short of CONFIRMED absence is HELD, never deleted. On a network share a
            // blip is ordinary — the measured environment for this product — and since a search now
            // submits `Documents` jobs for whatever looks stale, an unclassified error here would be
            // a QUERY removing documents from the index, the one direction with no recovery.
            // `scan_delta_at` carries such a document forward too; so does this, and the next pass
            // re-stats it.
            Err(e) if absence_is_confirmed(roots, rel, &idx.doc_file(rel), &e) => {
                writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
                out.removed.push(rel.clone());
            }
            Err(_) => out.held.push(rel.clone()),
        }
    }

    // Nothing to record: every document was held. Committing anyway would write an empty tantivy
    // commit AND re-save the manifest, and the manifest's mtime is both the cache gate and the
    // peer-commit signal — so a single unreadable document in a search pool would turn read traffic
    // into write traffic, three times per query, and invalidate the cache each round.
    if sigs.is_empty() && out.removed.is_empty() {
        return Ok(out);
    }
    let mut manifest = Manifest::load(state_base);
    for (rel, sig) in &sigs {
        manifest.files.insert(rel.clone(), *sig);
    }
    for rel in &out.removed {
        manifest.files.remove(rel);
    }
    // `out.held` is deliberately absent from both loops: a transiently unreadable document keeps
    // the signature it had, so the next pass still sees it as needing a look.
    let _ = resolve_reference_links(&idx.roots, &graph, &manifest.files, &links);
    with_writer_retry(|| writer.commit())?;
    manifest.save(state_base)?;
    #[cfg(test)]
    {
        out.manifest_saves += 1;
    }
    Ok(out)
}

pub fn index_one_file_locked_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    rel: &str,
) -> anyhow::Result<Option<FileSig>> {
    let idx = DocIndex::open_or_create_at(roots, state_base)?;
    let graph = crate::graph::store::GraphStore::open(state_base)?;
    let abs = idx.doc_file(rel);
    let mut writer = with_writer_retry(|| idx.index.writer(50_000_000))?;
    let mut links: Vec<(String, String)> = Vec::new();
    let sig = match index_file_into(&idx, &graph, &writer, rel, &abs, &mut links)? {
        Some(s) => s,
        None => return Ok(None),
    };
    // Resolve this file's outgoing references against the current document set, via the shared
    // O(links) helper (mirrors index_dir_locked / reindex_dirs_locked — this used to be its own
    // inline by_canon-over-ALL-manifest.files block, the same O(files) shape Finding 1 fixed
    // elsewhere; a single-file reindex must not pay an all-corpus filesystem stat either).
    // `links` only ever carries entries with src == rel (index_file_into only reindexed that one
    // file), so seed the lookup map with THIS file's freshly-computed post-edit `sig` before
    // resolving — otherwise the helper would read `rel`'s stale pre-edit (or altogether missing)
    // signature out of the manifest as it stood before this call, and stamp the REFERENCES edge's
    // provenance with that instead of the edit that just happened.
    let mut manifest = Manifest::load(state_base);
    manifest.files.insert(rel.to_string(), sig);
    let _ = resolve_reference_links(&idx.roots, &graph, &manifest.files, &links);
    // Bounded transient-FS retry around the `meta.json`-writing commit (see index_dir_locked). No
    // garbage collection here: `writer` is this one writer, built once above, so each retry calls
    // `prepare_commit` on the SAME writer and its stamper hands out a fresh opstamp every time —
    // there is no same-named `.del` for a retry to collide with (contrast `DocIndex::write_chunks`,
    // which reopens the writer per attempt).
    with_writer_retry(|| writer.commit())?;
    // Reuse the manifest loaded above rather than parsing the whole file a SECOND time for the same
    // insert. Nothing in between can have changed it on disk: every production writer holds
    // `index.lock` (`reindex_note_locked`, both pass saves, this function, and `write_note`'s
    // signature sync), and that lock conflicts within one process as well as across processes, so
    // no second writer can interleave. `resolve_reference_links` above takes `&manifest.files`
    // read-only and writes to the GRAPH, not here.
    //
    // Worth more than it looks on a large corpus: the manifest is ~191 bytes per document (measured
    // 2026-12-22), so at 100k documents that second parse was ~19 MB of `serde_json` for nothing,
    // on the path a single edited file takes.
    manifest.save(state_base)?;
    Ok(Some(sig))
}

/// The `c:`-prefixed corpus dir key (as produced by `dir_mtime_map`) containing manifest file key
/// `rel_file`: `"c:"` for a root file, else `"c:{parent}"`. Manifest file keys (`rel_key`) use the
/// OS-native separator (`\` on Windows), but `dir_mtime_map`'s dir keys are always forward-slash
/// (`collect_dir_mtimes` normalizes them) — normalize here first so the two key spaces compare
/// equal on every platform.
fn parent_dir_key(rel_file: &str) -> String {
    let normalized = rel_file.replace('\\', "/");
    match normalized.rfind('/') {
        Some(i) => format!("c:{}", &normalized[..i]),
        None => "c:".to_string(),
    }
}

/// Wall-clock seconds since the epoch, for freshness windows. On a clock error it returns 0, which
/// (via the `now >= mtime` guard at the call site) means "hold nothing" — the safe default.
fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A file (re)indexed within this many seconds of a freshen is treated as possibly still mid-copy,
/// so its directory is held unsettled for one more pass (see the call in `reindex_dirs_locked`). Old
/// corpus files sit far outside the window, so a normal freshen still settles immediately.
///
/// Sized to comfortably exceed two things: the finalize latency of a real copy (a large file over a
/// network share can take several seconds to land its full content after first appearing) AND the
/// wall time of the freshen pass itself. The window is measured from the file's mtime to `now` at
/// the END of the pass, both floored to whole seconds — so if the window is only a hair longer than
/// a slow tantivy commit, a file written just before the pass can already read as "aged out" by the
/// time we check, and the mid-copy hold silently fails to fire. That is exactly what flaked
/// `freshen_gate_misses_content_finalized_after_a_settled_index` on the loaded CI windows runner. A
/// generous window costs only a few extra dir re-stats for files touched in the last few seconds
/// (freshens are throttled), so steady state stays cheap.
const FRESH_WINDOW_SECS: u64 = 10;

/// Is a file with this mtime too recent to be trusted as settled? The one comparison, shared by
/// both places that ask — the fold in `file_fold_hash` and the mid-copy hold in the dirsig advance.
///
/// `saturating_sub`, and that is the whole point of the function existing. Written out as
/// `now >= mtime_secs && now - mtime_secs < FRESH_WINDOW_SECS` — which is what both sites said — a
/// file dated AFTER `now` fails the first half and reads as SETTLED. Those are the files that matter
/// most: `now` is sampled when a walk starts, that walk runs for up to a minute on a large tree, so
/// a file being appended during it is routinely dated later than `now`. Folding such a file gives it
/// a new `(mtime, size)` on every pass, which the delta confirms every time, and the file is
/// re-extracted forever — the exact failure this window exists to prevent. Clock skew on a share
/// produces the same shape from the other direction.
///
/// A file dated far in the future therefore stays out of the fold until the clock reaches it. That
/// is the right trade: its ADDS still move the directory's own mtime, so the pass still sees it
/// arrive, and an unreadable `(mtime, size)` is exactly what "not settled" means.
fn within_fresh_window(now: u64, mtime_secs: u64) -> bool {
    now.saturating_sub(mtime_secs) < FRESH_WINDOW_SECS
}

/// Given files just indexed under `root` with the signature we recorded for each, re-stat every one
/// and return the set of `c:`-prefixed parent DIR KEYS (as produced by `dir_mtime_map`) whose
/// content is NOT settled: the file's current on-disk signature no longer matches what we indexed
/// (it changed while we were indexing it) or it can no longer be stat'd. Such a directory must not
/// have its `.glossa/dirsig` entry advanced, or the change would be lost — a later content write
/// does not re-bump the directory mtime, so the dir-mtime gate would never re-trigger. O(indexed
/// files), one stat each.
//
// Test-only single-root reference implementation: production uses the multi-root
// `unsettled_dirs_at` (see above); the plain single-root form is exercised only by the unit tests
// below, so it is gated to test builds to avoid a dead-code warning in production builds.
#[cfg(test)]
fn unsettled_dirs(root: &Path, indexed: &[(String, FileSig)]) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for (rel, indexed_sig) in indexed {
        match file_sig(&root.join(rel)) {
            Ok(cur) if &cur == indexed_sig => {} // settled: on disk matches what we indexed
            _ => {
                out.insert(parent_dir_key(rel)); // changed under us, or vanished → hold back
            }
        }
    }
    out
}

/// `"c:{label}:{parent}"` for a labeled key, or plain `"c:{parent}"` for the back-compat bare
/// (empty-label) key — matches `dir_mtime_map_at`'s per-root prefix, so a multi-root dirsig diff
/// and this hold-back set speak the same key space.
fn parent_dir_key_at(doc_key_str: &str, roots: &[crate::root::Root]) -> String {
    let (label, rel) = split_doc_key(doc_key_str, roots);
    let base = parent_dir_key(rel); // "c:" or "c:{parent}"
    if label.is_empty() {
        base
    } else {
        format!("c:{label}:{}", &base[2..])
    }
}

/// Inverse of `parent_dir_key_at`: resolve a `c:`-prefixed corpus dir key (as produced by
/// `dir_mtime_map_at`/`diff_corpus_dirs`) back to the directory's absolute path and its root's label.
/// Returns `None` for a key that doesn't parse against `roots` (defensive — the caller falls back to
/// a full walk rather than silently skip a directory it can't resolve).
fn resolve_dir_key(key: &str, roots: &[crate::root::Root]) -> Option<(PathBuf, String)> {
    let rest = key.strip_prefix("c:")?;
    if let Some((label, rel)) = rest.split_once(':') {
        if let Some(r) = roots.iter().find(|r| r.label == label) {
            return Some((abs_root(&r.path).join(rel), label.to_string()));
        }
        return None; // labeled form but no matching root — don't guess
    }
    let r = roots.iter().find(|r| r.label.is_empty())?;
    Some((abs_root(&r.path).join(rest), String::new()))
}

/// Depth-1 scan of the immediate files in one directory (subdirectories are tracked by their OWN
/// `dir_mtime_map_at` entry and, if they changed, appear as their own key in `changed`/`added` — so a
/// depth-1 listing per key is sufficient). Uses `ignore::WalkBuilder` capped at `max_depth(1)` rather
/// than a bare `std::fs::read_dir` — configured through the one shared `walk::configure_ignore`
/// helper that `walk::walk_files` and `collect_dir_mtimes` also use, so a gitignored or
/// OS/editor-junk file in a re-scanned dir is excluded here exactly as it would be by a full walk
/// (a bare `read_dir` would silently index it — a real regression this closed). The settings are
/// NOT restated here: when a copy of them drifted from the full walk's, a file the walk indexed was
/// deleted again by the next freshen of its directory. Applies the
/// SAME per-file classification `scan_delta_at` does (changed vs. unchanged, transient stat →
/// `stat_failed` + carried-forward sig) into the shared `Delta` accumulator. Reuses
/// `file_sig`/`is_transient`/`doc_key` — no new classification logic.
fn scan_dir_delta_into(
    dir_abs: &Path,
    label: &str,
    root_abs: &Path,
    manifest: &Manifest,
    state: Option<&ignore::gitignore::Gitignore>,
    d: &mut Delta,
) -> anyhow::Result<()> {
    #[cfg(test)]
    rescan_probe::record(dir_abs);
    let mut wb = WalkBuilder::new(dir_abs);
    // Same configuration as the full-corpus walk, via the one helper — NOT a second copy. When this
    // scan's ignore rules differ from `walk::walk_files`', the file set differs too, and the
    // carry-forward loop below reads "scanned this dir, did not see it" as REMOVED: a file the full
    // walk indexes is deleted again by the next freshen of its directory.
    crate::walk::configure_ignore(&mut wb, true);
    wb.max_depth(Some(1));
    // Same matcher as the full walk — see this function's doc comment: when this scan's rules
    // differ, "scanned this dir, did not see it" reads as REMOVED and deletes an indexed file.
    let st = state.cloned();
    // The whitelist's exclusions are counted HERE as well as in `walk_files`, because this is the
    // walk the freshness pass drives: counting only the full scan would report "nothing filtered"
    // for every corpus that is kept fresh incrementally. `Arc<AtomicUsize>` because
    // `filter_entry` demands `Send + Sync + 'static` and so cannot borrow `d`.
    let filtered = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let filtered_in = std::sync::Arc::clone(&filtered);
    // The CORPUS root, not `dir_abs`: the question is whose tree this is, and a subdirectory of a
    // corpus is still the corpus. The scoped rescan never runs over the notes tree anyway — notes
    // are diffed whole by `scan_notes_delta` — so this is always `true` today and says why.
    let skip_hidden = crate::walk::walks_user_content(root_abs);
    wb.filter_entry(move |e| {
        if crate::walk::skip_entry(e, skip_hidden) {
            return false;
        }
        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if crate::walk::state_ignored(st.as_ref(), e.path(), is_dir) {
            // Files only — a directory the whitelist excludes is not a document anyone looked for.
            if !is_dir {
                filtered_in.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return false;
        }
        true
    });
    for result in wb.build() {
        let entry = match result {
            Ok(e) => e,
            Err(_) => continue, // vanished/unreadable dir or entry — falls out of next.files naturally
        };
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let path = entry.path();
        let key = doc_key(label, root_abs, path);
        match file_sig(path) {
            Ok(sig) => {
                if manifest.changed(&key, sig) {
                    d.changed.push(key.clone());
                }
                d.next.files.insert(key.clone(), sig);
                d.walked.insert(key);
            }
            Err(e) if is_transient(&e) => {
                if let Some(&old) = manifest.files.get(&key) {
                    d.next.files.insert(key.clone(), old);
                    d.walked.insert(key.clone());
                }
                d.stat_failed.push(key);
            }
            Err(_) => {} // permanent stat error (NotFound) — falls out of next.files, reads as removed
        }
    }
    d.filtered_by_type += filtered.load(std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Test-only spy recording every directory `scan_dir_delta_into` actually walked this pass — the
/// network-scale proof that a scoped rescan touches ONLY the changed/added dirs, not the whole
/// corpus. `take()` drains it so consecutive freshen passes in one test don't accumulate stale entries.
#[cfg(test)]
pub(crate) mod rescan_probe {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    thread_local! { static WALKED: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) }; }
    pub fn record(dir: &Path) {
        WALKED.with(|w| w.borrow_mut().push(dir.to_path_buf()));
    }
    pub fn take() -> Vec<PathBuf> {
        WALKED.with(|w| std::mem::take(&mut *w.borrow_mut()))
    }
}

/// Scoped counterpart to `scan_delta_at`: given the dir-key diff the caller already computed
/// (`changed`/`added`/`removed`, from `diff_corpus_dirs`), re-stat ONLY those corpus dirs — via
/// `resolve_dir_key` + `scan_dir_delta_into` — and carry every other manifest file forward untouched,
/// instead of re-walking every root. Restores the pre-Plan-A scoped best case (see
/// `reindex_dirs_at_locked`'s doc) while keeping multi-root correctness. Falls back to a full
/// `scan_delta_at` walk in two SAFE cases: the diff is itself empty (first run / migration, where
/// `stored` was empty and every corpus dir already shows up in `added` — scoping would just re-walk
/// everything anyway) or a dir key fails to resolve against `roots` (a stale label, a malformed key)
/// — a scoping bug must never silently under-scan.
// Eight parameters, one over clippy's bar: the dir-key diff is four of them and splitting it
// into a struct would be churn for no readability gain (same call as `reindex_dirs_at_locked`,
// which carries this allow for the same reason).
#[allow(clippy::too_many_arguments)]
fn scan_scoped_delta_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    manifest: &Manifest,
    changed: &[String],
    added: &[String],
    removed: &[String],
    deadline: Option<std::time::Instant>,
    cancel: CancelCheck<'_>,
    // Reported per DIRECTORY from the loop below, which is the unit this function actually walks
    // and the one a host asked for: a pass over a network share spends its time here, and a tick
    // per file would be thousands of messages down a request-response pipe for the same picture.
    progress: Option<&crate::index::progress::Sink>,
) -> anyhow::Result<Delta> {
    if changed.is_empty() && added.is_empty() && removed.is_empty() {
        return scan_delta_at(roots, state_base, manifest);
    }
    // A `removed` dir key that does not resolve against the CURRENT roots means a whole root left
    // the set, and the scoped path cannot reconcile that: the carry-forward loop below asks
    // `parent_dir_key_at` for each manifest key, `split_doc_key` finds no root for the departed
    // label and falls back to the bare form, so a document of root `gone` yields `c:gone` while
    // the dirsig's removed key is the labelled `c:gone:sub`. The two never compare equal, every
    // document of the removed root is carried forward, and its text stays searchable for ever.
    //
    // Which is the opposite of what `set_roots`' documentation claimed, and it claimed it because
    // the behaviour was reasoned from `scan_delta_at` — the FULL walk, which reconciles correctly
    // because it needs no label resolution at all: a manifest key the new root set does not
    // produce is simply `removed`. So fall back to exactly that, the same way an unresolvable
    // `changed`/`added` key already does a few lines down, and for the same stated reason — a key
    // this pass cannot resolve is a key it must not reason about.
    //
    // The cost is one full walk on the pass after a root is dropped. Dropping a root is rare, and a
    // full walk is precisely the reconciliation it needs.
    if removed.iter().any(|k| resolve_dir_key(k, roots).is_none()) {
        return scan_delta_at(roots, state_base, manifest);
    }
    // The dirsig diff is not a reliable witness that the root set changed: it can be missing or
    // stale, and then a departed root yields NO `removed` key at all, the guard above never fires,
    // and the carry-forward loop keeps every document of that root — the same incomplete
    // revocation, reached by a different road. So ask the manifest, which records the set it was
    // built from.
    //
    // An EMPTY record means "unknown" — a manifest written before the field existed — and unknown
    // counts as CHANGED. A scoped pass cannot verify a set it never looked at, and recording the
    // current one afterwards would turn "we do not know" into "we checked" without checking, which
    // is how the previous round of this fix failed. The cost is one WALK, not a re-extraction, once
    // per deployment.
    //
    // Unless this is a verified FIRST pass, which is not an unknown set but an empty one: nothing
    // carried forward that a wrong answer here could strand. Excluding it is not a cost saving —
    // the full walk honours no discovery deadline (only the scoped walk stops between directories),
    // so sending a first pass down it hands an added folder an unbounded walk whatever budget the
    // caller set, which is the opposite of what a bounded first pass is for.
    //
    // "Verified" means the DIRSIG is empty too, and that word is load-bearing. An empty manifest
    // beside a populated dirsig is not a first pass, it is a LOST manifest — deleted, or unparsable,
    // since `Manifest::load` answers both with the default — and taking the exemption there would
    // hand the scoped pass a dirsig that diffs clean, so a departed root's documents would stay in
    // the index with nothing left to notice them. The one state that must force the walk is exactly
    // the state that looks most like having nothing to do.
    let first_pass = manifest.root_identity.is_empty()
        && manifest.files.is_empty()
        && manifest.notes.is_empty()
        && read_dirsig(state_base).unwrap_or_default().is_empty();
    if !first_pass && manifest.root_identity != root_identity(roots) {
        return scan_delta_at(roots, state_base, manifest);
    }
    let mut d = Delta::default();
    // Dir keys actually walked this pass (a subset of `changed`+`added` when `deadline` cuts the
    // loop short) — drives both the carry-forward decision below AND `d.deadline_held_dirs`. Task
    // 10 (D1): the check sits BETWEEN iterations (before resolving/scanning the next dir), never
    // mid-dir, so a dir is either fully scanned or not touched at all this pass.
    let mut scanned_keys: std::collections::HashSet<&str> = std::collections::HashSet::new();
    // One compiled whitelist per ROOT, not per changed directory. The file is ~90 globs and this
    // loop runs once per directory a freshen found changed, so compiling it inside was re-parsing
    // the same file dozens of times for nothing. Keyed by label, which is what `resolve_dir_key`
    // hands back.
    let mut state_by_label: std::collections::HashMap<
        String,
        Option<ignore::gitignore::Gitignore>,
    > = std::collections::HashMap::new();
    let dirs_total = (changed.len() + added.len()) as u64;
    crate::index::progress::report(
        progress,
        crate::index::progress::Progress::starting(
            crate::index::progress::Phase::Scanning,
            Some(dirs_total),
        ),
    );
    for key in changed.iter().chain(added.iter()) {
        // Cancellation UNWINDS; the deadline below BREAKS. The difference is not cosmetic: a break
        // leaves the unscanned dirs in `deadline_held_dirs`, which the pass then holds back and
        // settles the rest — correct, and the machinery was built for it. An unwind writes nothing
        // at all, which is what a caller asking us to stop wants and what a half-finished pass
        // cannot otherwise promise.
        if cancelled(cancel) {
            return Err(Cancelled.into());
        }
        if let Some(dl) = deadline {
            if std::time::Instant::now() >= dl {
                break; // wall budget spent — serve-stale: leave the rest for the next freshen
            }
        }
        #[cfg(test)]
        if deadline_fault::should_break(scanned_keys.len() as u32) {
            break; // test seam: deterministic stand-in for a deadline expiring mid-loop
        }
        let Some((dir_abs, label)) = resolve_dir_key(key, roots) else {
            return scan_delta_at(roots, state_base, manifest); // unresolvable key — full walk, for safety
        };
        let root_abs = roots
            .iter()
            .find(|r| r.label == label)
            .map(|r| abs_root(&r.path))
            .unwrap_or_else(|| abs_root(&roots[0].path));
        let state = state_by_label
            .entry(label.clone())
            .or_insert_with(|| crate::walk::state_ignore(&root_abs, state_base));
        scan_dir_delta_into(
            &dir_abs,
            &label,
            &root_abs,
            manifest,
            state.as_ref(),
            &mut d,
        )?;
        scanned_keys.insert(key.as_str());
        // `scanned_keys.len()` IS the count, and deliberately not a counter of its own: the loop
        // `continue`s past keys it cannot resolve and `break`s when the deadline expires, so a
        // counter incremented per iteration would report directories this pass never walked. The
        // deadline check above already treats this length as the measure of progress.
        crate::index::progress::report(
            progress,
            crate::index::progress::Progress {
                phase: crate::index::progress::Phase::Scanning,
                done: scanned_keys.len() as u64,
                total: Some(dirs_total),
            },
        );
    }
    for k in changed.iter().chain(added.iter()) {
        if !scanned_keys.contains(k.as_str()) {
            d.deadline_held_dirs.push(k.clone());
        }
    }
    // Fix round 2: root labels ACTUALLY deadline-held this pass — derived from the genuinely
    // unscanned `changed`/`added` keys above, BEFORE `removed` gets folded into
    // `d.deadline_held_dirs` below. A root whose label is NOT in this set had every one of its
    // own changed/added dirs actually, fully scanned this pass, so a fresh "came back empty"
    // result for THAT root is trustworthy on its own merits — regardless of whether some OTHER
    // root in a multi-root corpus was held back. Round 1 skipped the empty-mount guard for EVERY
    // root whenever ANY root was truncated, which reopened the exact Task 8 hole for a root that
    // this pass fully, successfully scanned and found suspiciously empty (e.g. one root
    // empty-mounts while a different, slower/lock-contended root is what actually burns the
    // deadline): the guard never ran for the first root, so its docs were dropped for real. The
    // guard below is now evaluated per-root using this set instead of a single pass-wide flag.
    let held_labels: std::collections::HashSet<String> = d
        .deadline_held_dirs
        .iter()
        .filter_map(|k| resolve_dir_key(k, roots).map(|(_, label)| label))
        .collect();
    // Data-safety fix: a pass the deadline cut short must never let an UNCONFIRMED dir-vanish
    // inference turn into a doc removal. `removed` was classified by the CALLER from a plain
    // dirsig-vs-mtime diff taken BEFORE this walk ever ran — it names a dir key that disappeared
    // from the mtime map, not one this pass actually listed. Trusting it below is exactly how the
    // empty-mount guard a few lines down gets defeated: a transiently-unmounted root's subdirs
    // land in `removed` while the root's OWN dir key sits unscanned in `deadline_held_dirs` (the
    // very peer-lock contention that burns the freshen deadline can also be why the mtime diff
    // looks like a mass dir-vanish) — the root's directly-owned files then survive untouched
    // (their dir was never scanned, never `removed`), so the guard's `survivors == 0` check never
    // fires, and the `removed`-list drop below would otherwise silently wipe every doc under the
    // vanished subdirectory. Once ANY dir was held back by the deadline this pass, hold `removed`
    // dirs back too (for the NEXT, complete pass to confirm) instead of acting on them now.
    let truncated = !d.deadline_held_dirs.is_empty();
    if truncated {
        d.deadline_held_dirs.extend(removed.iter().cloned());
    }
    // Carry forward every manifest file NOT under a dir this pass actually scanned, untouched — the
    // scoped walk above only re-stats the dirs it got to (all of `changed`/`added`, unless a
    // deadline cut it short), so the rest of the corpus (the vast majority, at scale, or every dir
    // a deadline held back) keeps its previously recorded signature. A file whose parent dir WAS
    // scanned but didn't turn up in `d.next.files` is genuinely gone (the depth-1 walk just proved
    // it), not merely "unknown yet" — it must NOT be carried forward, or a file removed from a
    // still-existing (`changed`, not `removed`) dir would incorrectly survive. A dir in `removed`
    // is a DIFFERENT case (see above): only trust it as a confirmed drop when this pass wasn't
    // itself deadline-truncated.
    let scanned = scanned_keys;
    for (k, sig) in &manifest.files {
        if d.next.files.contains_key(k) {
            continue; // already (re)scanned above
        }
        let pk = parent_dir_key_at(k, roots);
        if scanned.contains(pk.as_str()) {
            continue; // its dir was actually scanned this pass (and came back without it) — drop it
        }
        if !truncated && removed.contains(&pk) {
            continue; // dir confirmed gone (this pass wasn't truncated) — drop it
        }
        d.next.files.insert(k.clone(), *sig);
    }
    // Task 8, fix round 1 / fix round 2: root-level empty-mount guard for the SCOPED path,
    // evaluated PER ROOT. Skipped only for a root whose OWN dirs were deadline-held this pass
    // (`held_labels`): nothing was dropped for THAT root based on an unconfirmed inference, so
    // there is nothing here for its guard to catch, and evaluating it against that root's
    // partial view could itself misfire. Every OTHER root — fully, actually scanned this pass —
    // still gets the guard regardless of whether some unrelated root was held back; skipping it
    // pass-wide (fix round 1's bug) would let a different root's genuine empty-mount slip through
    // whenever ANY root in the same multi-root corpus happened to be deadline-held. A transient
    // mounted-but-empty share does NOT generally show up here as "the diff was empty" (the fallback
    // above only fires then) — a share that goes empty while still mounted bumps the ROOT's OWN
    // `c:`/`c:{label}:` dir key into `changed` (its listing lost entries) while every subdir under it
    // lands in `removed`, so the scoped walk above and the carry-forward loop just ran and correctly
    // (from their narrower, per-dir view) dropped every file under that root. The only signal that
    // catches this at the ROOT level — as opposed to "some dirs churned" — is: did this pass end up
    // removing EVERY manifest doc previously known under a given label? A PARTIAL removal (some of
    // the root's docs still present in `d.next.files`) is a legitimate, ordinary deletion and must
    // drop normally; only a COMPLETE wipe of a previously-populated root is treated as suspicious.
    //
    // Dropping every doc under a root is the one irreversible-looking thing this pass does, so it
    // requires POSITIVE evidence that the files are gone: the root reads back as a present, empty
    // directory. Any other outcome — permission denied, a share that stopped answering, a path that
    // is no longer there — is absence of evidence, and holds. This used to be gated on
    // `abs_root(&r.path).is_dir()`, which reads as "the root is still physically present"; but
    // `is_dir()` answers false for EVERY stat failure, so the guard switched itself off in exactly
    // the situation it exists for (an unreachable network share), and the root's docs were wiped
    // with no log line, no metric and no exit code — observed end-to-end against an SMB corpus whose
    // service account had lost access. The asymmetry decides it: holding a root that was genuinely
    // deleted costs a stale index until `kb index --force` (the documented escape hatch, which
    // resets the manifest so an intentional emptying sticks), while dropping an unreachable one
    // costs the corpus. Prefer the stale index.
    for r in roots {
        if held_labels.contains(&r.label) {
            continue; // this root's own dirs were deadline-held this pass — not evaluated yet
        }
        let had_prior = manifest.files.keys().any(|k| {
            let (label, _) = split_doc_key(k, roots);
            label == r.label
        });
        if !had_prior {
            continue;
        }
        let survivors = manifest
            .files
            .keys()
            .filter(|k| {
                let (label, _) = split_doc_key(k, roots);
                label == r.label
            })
            .filter(|k| d.next.files.contains_key(*k))
            .count();
        if survivors == 0 {
            for (k, sig) in &manifest.files {
                let (label, _) = split_doc_key(k, roots);
                if label == r.label {
                    d.next.files.insert(k.clone(), *sig);
                }
            }
            d.empty_mount_roots.push(r.label.clone());
            // Held means its documents were retained from the OLD path, so the recorded
            // identity must keep naming that path — see `Delta::identity_frozen`.
            d.identity_frozen.push(r.label.clone());
            let reason = match std::fs::metadata(abs_root(&r.path)) {
                Ok(m) if m.is_dir() => "root is readable but came back empty".to_string(),
                Ok(_) => "root path is no longer a directory".to_string(),
                Err(e) => format!("root is not readable: {e}"),
            };
            tracing::warn!(root = %r.label, reason = %reason, "scoped rescan would remove every doc under a previously-populated root; holding stale index (`kb index --force` makes an intentional emptying stick)");
        }
    }
    d.removed = manifest
        .files
        .keys()
        .filter(|k| !d.next.files.contains_key(*k))
        .cloned()
        .collect();
    // Notes aren't keyed into the corpus (`c:`) dir-diff at all (`diff_corpus_dirs` only classifies
    // `c:` keys), so the scoped corpus walk above never touches them — keep the notes half of
    // `scan_delta_at` unconditional here too (cheap: it's a single small `.glossa/notes` walk, not
    // the corpus-scale cost this function exists to avoid), or a note edit would go unindexed.
    #[cfg(feature = "notebook")]
    scan_notes_delta(state_base, manifest, &mut d)?;
    Ok(d)
}

/// Whether `abs` reads as EMPTY while `stat` says it has a size — two observations of one file that
/// contradict each other.
///
/// A contradiction must never be recorded as a fact about the document, and that is exactly what
/// used to happen. Every extractor fails on an empty read, each at its own first structural element:
/// `.doc` reports "not a compound file: 0 bytes", `.docx` "Could not find EOCD" (the end-of-archive
/// record lives at the END, so a short read loses it), `.pdf` "Catalog missing /Pages entry", and a
/// `.docx` that parses to nothing yields "no chunks". None of those errors carries an `io::Error`,
/// so `is_transient` reads them as PERMANENT, the file's current signature is written to the
/// manifest, and every later pass compares signatures, finds it unchanged, and never opens the file
/// again.
///
/// Which is for ever, not until the condition clears. The shapes that produce an empty read —
/// a cloud placeholder not yet hydrated (OneDrive Files On-Demand, DFS, an archive tier), a
/// scanner or DLP filter holding the file open, a share that answered short — do not change mtime
/// or size when they resolve, because the size was reported truthfully all along. Seen in
/// production: four formats failing together across one share, and the documents never appeared.
///
/// Cheap by construction: one `metadata` and one 1-byte read, and only on a file that has ALREADY
/// failed to extract. A genuinely empty file (size 0) is NOT this — it is a real, permanent, empty
/// document, and it stays permanent.
fn reads_empty_despite_size(abs: &Path) -> bool {
    use std::io::Read;
    let Ok(md) = std::fs::metadata(abs) else {
        return false;
    };
    if md.len() == 0 {
        return false;
    }
    let Ok(mut f) = std::fs::File::open(abs) else {
        return false;
    };
    let mut probe = [0u8; 1];
    matches!(f.read(&mut probe), Ok(0))
}

/// Multi-root form of `unsettled_dirs`: each indexed key's path is resolved through `doc_file_in`,
/// which matches the key's LABEL against the roots — a single `root.join(key)` is wrong once >1 root
/// is in play, since the key may carry a different root's label.
///
/// `walked` gates it: a key the walk never reached has no file to re-stat, and treating a missing
/// entry as "vanished" would hold back the dirs of every carried-forward document.
fn unsettled_dirs_at(
    roots: &[crate::root::Root],
    indexed: &[(String, FileSig)],
    walked: &std::collections::BTreeSet<String>,
) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for (key, indexed_sig) in indexed {
        let cur = walked
            .contains(key)
            .then(|| doc_file_in(roots, key))
            .and_then(|p| file_sig(&p).ok());
        match cur {
            Some(c) if &c == indexed_sig => {} // settled: on disk matches what we indexed
            _ => {
                out.insert(parent_dir_key_at(key, roots)); // changed under us, or vanished → hold back
            }
        }
    }
    out
}

/// Build the dir-signature map to persist to `.glossa/dirsig`: start from the freshly observed
/// `cur` map, but for every directory flagged `unsettled` fall back to its previously `stored`
/// value (so the next freshen re-diffs and retries it), or drop the key entirely when it has no
/// prior entry (a newly-added dir → re-classifies as `added` next pass). Keeps the invariant
/// "dirsig[d] == mtime(d) ⟹ every file in d is indexed at its current signature".
fn settled_dirsig(
    cur: &BTreeMap<String, DirSig>,
    stored: &BTreeMap<String, DirSig>,
    unsettled: &std::collections::HashSet<String>,
) -> BTreeMap<String, DirSig> {
    let mut out = cur.clone();
    for d in unsettled {
        match stored.get(d) {
            Some(&old) => {
                out.insert(d.clone(), old); // retry next freshen against the old signature
            }
            None => {
                out.remove(d); // newly-added dir not captured → re-classify as `added`
            }
        }
    }
    out
}

/// Task 8: extend `unsettled` with EVERY corpus dir key belonging to a root flagged in
/// `empty_mount_roots` — the empty-mount guard's walk found nothing under that root this pass, so
/// there are no individual changed/indexed dirs to enumerate (unlike `unsettled_dirs_at`, which
/// hold back dirs it can name). Instead, every `c:`/`c:{label}:`-prefixed key resolving (via
/// `resolve_dir_key`) to a flagged label is held back wholesale, in both `cur` and `stored` (a
/// vanished root may be missing its keys from one map or the other), so the next freshen fully
/// re-attempts the whole root rather than settling on the empty snapshot.
/// Plan the orphan sweep for a COMPLETE walk: which index documents this walk proved are gone, and
/// which roots must be HELD instead of swept. Returns `(keys to drop, labels to hold)`.
///
/// Both faces call this rather than keeping a copy each — two copies of a deletion rule drift, and
/// the first review of the copies found three ways they were wrong in parallel.
///
/// **Why a sweep exists at all.** Removal is normally `manifest.files - next.files`, so a document
/// the manifest does not name can never be removed by it. `Manifest::load` answers a deleted or
/// unparsable `manifest.json` with an empty default, so after a lost manifest that is EVERY document
/// in the index: they stay searchable, referenced by nothing, and a root dropped in the same window
/// keeps serving its documents for ever.
///
/// Every rule is per DOCUMENT. Three rounds of review on the per-pass gates this replaced found that
/// each of them was either dead, wrong, or one-shot — a whole-pass skip forfeits the only pass that
/// could ever sweep, because the next one rebuilds the manifest and the condition never holds again.
///
/// - **Decide against what the WALK saw, not what the pass ends up writing.** `next.files` is
///   mutated after the delta: a read failure during the indexing loop removes the key. Deciding
///   against it deletes a document whose file is sitting on disk and merely failed to be read.
///   `delta.walked` is every key the walk actually reached.
/// - **A transient `stat` is not evidence of absence.** With no manifest entry to fall back on — the
///   lost-manifest case, which is the case this runs in — such a key reaches NEITHER witness above,
///   only `delta.stat_failed`. The file is there and the index has its document.
/// - **A configured root that listed NOTHING is held, and prior population is read off the INDEX.**
///   The empty-mount guard infers "the share went away" from "previously populated, now empty", but
///   it reads prior population from the manifest — the thing that was lost — so `had_prior` is false
///   for every root here and `delta.empty_mount_roots` is always empty. Gating on that list looked
///   careful and protected nothing. The index's own documents are the evidence that survives.
/// - **A label no configured root claims is always dropped.** Nothing about it can be unmounted and
///   nothing will ever refresh it. This is also what eventually cleans up a root held under a lost
///   manifest: a held root contributes nothing to the rebuilt manifest, so removing it from the
///   configuration has to be enough on its own.
/// - **Under a root the walk DID cover, a key the walk did not find is gone.** Manifest or no
///   manifest, a successful walk of that root is the evidence.
/// - **Notes are dropped only when the file is really absent.** `manifest.notes` is filled behind the
///   `notebook` feature, so a build without it has an empty map and no business concluding the
///   agent's notes vanished; and even with the feature, absence from `next.notes` can mean the notes
///   walk did not reach it rather than that it is gone. So the note's own file is stat'd before its
///   document is dropped.
// `state_base` is read only by the notes rule, which compiles only with `notebook`.
#[cfg_attr(not(feature = "notebook"), allow(unused_variables))]
fn plan_orphan_sweep(
    idx: &DocIndex,
    roots: &[crate::root::Root],
    state_base: &Path,
    delta: &Delta,
    walked_files: &BTreeMap<String, FileSig>,
) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    // Labels this walk reached at least one file under. `walked` is populated only by a walk that
    // actually stat'd something, so a label absent here contributed nothing.
    let walked_labels: std::collections::HashSet<String> = delta
        .walked
        .iter()
        .map(|k| split_doc_key(k, roots).0.to_string())
        .collect();
    let configured: std::collections::HashSet<&str> =
        roots.iter().map(|r| r.label.as_str()).collect();
    let blipped: std::collections::HashSet<&str> =
        delta.stat_failed.iter().map(|k| k.as_str()).collect();
    // Documents THIS pass is already removing. The sweep's input is `doc_chunks()`, a snapshot of
    // the index as it stood BEFORE the pass's writer commits, while every other mechanism here works
    // off the delta — so a document the pass is dropping through `delta.removed` still appears in the
    // snapshot and, absent from `next.files`, reads to the sweep as an untracked orphan.
    //
    // That is not a cosmetic overlap. It is what made a deliberately RE-POINTED label look like a
    // share that went away: the empty-mount hold is bypassed for a re-point (by design — the label
    // now names another directory on purpose), so its old documents reach `delta.removed` instead of
    // being carried forward, and the sweep then tried to HOLD the root the pass was correctly
    // emptying. Skipping what the pass already owns is the whole fix.
    let being_removed: std::collections::HashSet<&str> =
        delta.removed.iter().map(|k| k.as_str()).collect();
    // Only the notes rule reads it, and that rule compiles only with the feature.
    #[cfg(feature = "notebook")]
    let notes_root = state_base.join(".glossa").join("notes");
    let mut drop_keys: Vec<String> = Vec::new();
    let mut held: Vec<String> = Vec::new();
    for dc in idx.doc_chunks()? {
        if dc.is_note {
            #[cfg(feature = "notebook")]
            if !delta.next.notes.contains_key(&dc.key)
                && !notes_root.join(&dc.key).exists()
                && !blipped.contains(dc.key.as_str())
                // The pass's own notes block already deletes these. Deleting the term twice is a
                // no-op, but counting it twice makes `stats.removed` lie.
                && !delta.notes_removed.iter().any(|k| k == &dc.key)
            {
                drop_keys.push(dc.key);
            }
            continue;
        }
        if blipped.contains(dc.key.as_str())
            || being_removed.contains(dc.key.as_str())
            || delta.walked.contains(&dc.key)
            || walked_files.contains_key(&dc.key)
        {
            continue;
        }
        let label = split_doc_key(&dc.key, roots).0.to_string();
        if !configured.contains(label.as_str()) {
            drop_keys.push(dc.key);
            continue;
        }
        if !walked_labels.contains(&label) {
            // Configured, holds documents, and this walk found nothing under it: the shape of a
            // share that is mounted-but-empty or has just gone away. Hold the root and sweep nothing
            // of it; `hold_back_empty_mount_roots` keeps its dirs unsettled so the next pass
            // re-attempts the walk instead of settling on the empty snapshot.
            if !held.contains(&label) {
                held.push(label);
            }
            continue;
        }
        drop_keys.push(dc.key);
    }
    Ok((drop_keys, held))
}

fn hold_back_empty_mount_roots(
    roots: &[crate::root::Root],
    empty_mount_roots: &[String],
    cur: &BTreeMap<String, DirSig>,
    stored: &BTreeMap<String, DirSig>,
    unsettled: &mut std::collections::HashSet<String>,
) {
    if empty_mount_roots.is_empty() {
        return;
    }
    for key in cur.keys().chain(stored.keys()) {
        if let Some((_, label)) = resolve_dir_key(key, roots) {
            if empty_mount_roots.contains(&label) {
                unsettled.insert(key.clone());
            }
        }
    }
}

/// Back-compat delegate: single empty-label root, `state_base = dir`.
///
/// `cur_map` IS consulted: `reindex_dirs_at_locked` settles its dirsig from it (see its doc), so
/// pass the map you diffed `changed`/`added`/`removed` against — an empty one would be written as
/// the dirsig and cost a full re-walk next pass. `changed`/`added`/`removed` drive the scoped
/// rescan; `notes_touched` is the one slot still kept only so existing callers keep compiling.
pub fn reindex_dirs_locked(
    dir: &Path,
    cur_map: &BTreeMap<String, DirSig>,
    changed: &[String],
    added: &[String],
    removed: &[String],
    notes_touched: bool,
) -> anyhow::Result<IndexStats> {
    reindex_dirs_at_locked(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        cur_map,
        changed,
        added,
        removed,
        notes_touched,
        None, // kb index-equivalent: unbounded walk
        read_retries(),
        None,
    )
}

/// Multi-root reindex, assuming `index.lock` is already held — the primitive behind the live MCP
/// freshen path. Was previously `idx.primary_root()`-only: files added under a SECONDARY root were
/// never picked up during serving, and dir keys for a secondary root were computed wrong. Fixed by
/// mirroring `index_dir_at_locked`'s shape exactly: one accumulated `Delta` over EVERY root, built by
/// `scan_scoped_delta_at`, `doc_key`-based keys throughout, and the `_at` dirsig helpers
/// (`dir_mtime_map_at`/`parent_dir_key_at`/`unsettled_dirs_at`).
///
/// Restores the pre-Plan-A SCOPED depth-1-per-changed-dir rescan (the point of having a distinct
/// `reindex_dirs_locked` at all): `changed`/`added`/`removed` — the caller's dir-key diff against the
/// persisted dirsig — drive `scan_scoped_delta_at` to re-stat only those dirs instead of every root,
/// falling back to a full walk when the diff is empty (first run/migration) or a key won't resolve
/// (defensive). At 10k-50k files over a network, re-stating every root on every awaited freshen would
/// defeat the point of the dir-mtime gate; the scoped rescan keeps the freshen pass sublinear in the
/// common case (a handful of dirs touched) while still converging to full correctness (see
/// `scan_scoped_delta_at`'s doc for the exact fallback rules).
// Scoped-freshen signature mirrors `reindex_dirs_locked` (incl. the reserved `_notes_touched`
// slot); bundling into a params struct is churn for no readability gain. `cur_map` is NOT reserved
// any more -- it is the map this pass settles its dirsig from, so a caller that passes a map
// unrelated to what it diffed against will persist that map as the dirsig.
#[allow(clippy::too_many_arguments)]
pub fn reindex_dirs_at_locked(
    roots: &[crate::root::Root],
    state_base: &Path,
    cur_map: &BTreeMap<String, DirSig>,
    changed: &[String],
    added: &[String],
    removed: &[String],
    notes_touched: bool,
    deadline: Option<std::time::Instant>,
    max_retries: u32,
    cancel: CancelCheck<'_>,
) -> anyhow::Result<IndexStats> {
    reindex_dirs_at_locked_with_progress(
        roots,
        state_base,
        cur_map,
        changed,
        added,
        removed,
        notes_touched,
        deadline,
        max_retries,
        cancel,
        None,
    )
}

/// [`reindex_dirs_at_locked`] reporting to `progress` as it runs.
///
/// A sibling rather than an eleventh parameter on a function that already has ten, and the one the
/// freshness path takes. The units differ by phase and that is deliberate: [`Phase::Scanning`]
/// counts DIRECTORIES, which is what the scoped walk actually iterates and where a pass over a
/// network share spends its time; [`Phase::Indexing`] counts DOCUMENTS, because that is what the
/// indexing loop iterates and the count is known once the scan has produced the delta. A host that
/// finds the document ticks too frequent — one carrying them over a request-response pipe, say —
/// coalesces them in its own sink, which is a line of arithmetic; reporting less than the pass knows
/// would be the wrong default.
#[allow(clippy::too_many_arguments)]
pub fn reindex_dirs_at_locked_with_progress(
    roots: &[crate::root::Root],
    state_base: &Path,
    cur_map: &BTreeMap<String, DirSig>,
    changed: &[String],
    added: &[String],
    removed: &[String],
    _notes_touched: bool,
    // Task 10 (D1): `None` = kb index-equivalent, unbounded walk (no caller currently passes
    // `None` except the back-compat `reindex_dirs_locked` delegate and direct tests); `Some(_)` =
    // the freshen serve-stale path — the scoped per-dir walk in `scan_scoped_delta_at` stops
    // between dirs once the deadline passes, holding back whatever it didn't get to.
    deadline: Option<std::time::Instant>,
    // `read_retries()` for CLI-equivalent (unbounded) callers, `read_retries().min(1)` for the
    // latency-bounded freshen path — the retry split (D1): full retries would multiply the wall
    // cost a slow network read already threatens the deadline with.
    max_retries: u32,
    cancel: CancelCheck<'_>,
    progress: Option<&crate::index::progress::Sink>,
) -> anyhow::Result<IndexStats> {
    // Same invariant as the full pass: the walk honours a whitelist it does not create, and a
    // host that never runs `kb index` would otherwise have none at all.
    ensure_type_whitelist(roots, state_base);
    let idx = DocIndex::open_or_create_at(roots, state_base)?;
    let graph = crate::graph::store::GraphStore::open(state_base)?;
    // Same first step as the full pass, and needed on this face too: the freshness pass is what a
    // served host actually runs, so a rename noticed only by `kb index` would cost that host the
    // full-walk fallback `scan_scoped_delta_at` takes on a changed root identity.
    //
    // BEFORE this pass's writer, not after: tantivy allows one `IndexWriter` per index at a time,
    // and the rename opens its own to commit in batches. Holding both would deadlock on the
    // writer lock for however long `with_writer_retry` keeps trying, and then fail the pass.
    let manifest =
        apply_label_renames_locked(roots, state_base, Manifest::load(state_base), &idx, &graph)?;
    // Same witness as the full pass keeps, for the same sweep — see the orphan sweep below. A rename
    // moves keys and never empties the manifest, so reading it after one is the same answer.
    let manifest_arrived_empty = manifest.files.is_empty() && manifest.notes.is_empty();
    let mut writer = with_writer_retry(|| idx.index.writer(50_000_000))?;
    let mut stats = IndexStats::default();
    // Files we actually (re)indexed this pass, with the signature we captured — re-stat'd at the
    // end so a file that changed WHILE we were indexing it holds back its dir's dirsig entry.
    // (No DF bookkeeping here, and none owed: the grounding gate's rarity counts come from the
    // index's own term dictionary, so every pass — this one included — leaves them correct. The
    // `.glossa/df` sidecar this used to have to skip is gone; see `gate::df`.)
    let mut indexed: Vec<(String, FileSig)> = Vec::new();
    let mut links: Vec<(String, String)> = Vec::new();

    // Scoped walk over just the changed/added dirs (falls back to a full walk when unsafe to scope —
    // see `scan_scoped_delta_at`); the rest of this function mirrors `index_dir_at_locked`'s indexing
    // loop exactly regardless of which walk produced `delta`.
    // A manifest that arrived with nothing in it while the index holds documents is a LOST manifest,
    // and a scoped walk cannot recover from one: removal is `manifest.files - next.files` and this
    // manifest names no files, so every document in the index stays, tracked by nothing, and a root
    // dropped in the same window keeps serving. Take the full walk instead — it rebuilds the manifest
    // from disk and marks the delta `complete_walk`, which is what lets the orphan sweep below know
    // that absence from `next.files` means absence from the corpus.
    //
    // Asked of the INDEX rather than inferred from the dirsig: a genuine first pass arrives looking
    // exactly the same, and the one difference that cannot be wrong is whether any document exists.
    let lost_manifest = manifest_arrived_empty && idx.has_documents();
    let mut delta = if lost_manifest {
        tracing::warn!(
            "the manifest names no documents while the index holds some; walking every root to \
             rebuild it instead of diffing directories"
        );
        scan_delta_at(roots, state_base, &manifest)?
    } else {
        scan_scoped_delta_at(
            roots, state_base, &manifest, changed, added, removed, deadline, cancel, progress,
        )?
    };
    let mut next = Manifest::default();
    next.files = std::mem::take(&mut delta.next.files);
    // Dirs held back from this pass's dirsig advance for a reason OTHER than "the indexed file's
    // sig moved under us" (that's `unsettled_dirs_at`, computed after the loop from `indexed`): a
    // stat that failed transiently this scan, or a read that failed transiently even after
    // retrying (below) — either way the file wasn't settled at a known-good sig this pass, so its
    // dir must be re-diffed next freshen rather than assumed fresh (mirrors `index_dir_at_locked`).
    let mut unsettled_extra: std::collections::HashSet<String> = std::collections::HashSet::new();
    for key in &delta.stat_failed {
        unsettled_extra.insert(parent_dir_key_at(key, &idx.roots));
    }
    // Task 10 (D1) serve-stale: every dir the deadline kept `scan_scoped_delta_at` from reaching
    // must hold back its dirsig too, exactly like a transient stat failure — so the NEXT freshen
    // re-diffs and finishes it, and this pass never partially settles a dir it didn't scan.
    for key in &delta.deadline_held_dirs {
        unsettled_extra.insert(key.clone());
    }
    let backoff = read_retry_backoff_ms();
    // Documents, not directories: this loop is what iterates them, and the count exists only now,
    // after the scan produced the delta. The scan phase counted DIRECTORIES, the only measure that
    // exists before the walk — a file count would require entering every directory, which is the
    // work the number was meant to describe.
    crate::index::progress::report(
        progress,
        crate::index::progress::Progress::starting(
            crate::index::progress::Phase::Indexing,
            Some(delta.changed.len() as u64),
        ),
    );
    let mut docs_done: u64 = 0;
    for doc_key_str in &delta.changed {
        // Per document, and strictly BEFORE `writer.commit()` below. After the commit the pass has
        // begun its write sequence (commit, manifest, dirsig) and must finish it: abandoning
        // between those steps leaves a document recorded as indexed while its directory settles at
        // a fresh mtime, i.e. invisible until something else moves it.
        //
        // "Free" with ONE exception, named because a review flagged it and because the claim
        // "writes nothing" is otherwise too strong: `index_file_into` deletes and rebuilds a
        // document's auto nodes and edges in SQLite under autocommit, per document, before the
        // tantivy commit. So an unwind here leaves the graph rows of every document processed so
        // far rebuilt, and the in-flight one possibly deleted without its replacement. It
        // SELF-HEALS -- the manifest rolls back with the index, so the next pass re-extracts those
        // documents and rebuilds their rows -- but in the window between a shutdown and the next
        // pass, `related`/`neighbors` can answer with less than the index holds. Making the graph
        // part of the same unwind means holding one SQLite write transaction across the whole
        // extraction, which is a different change with its own cost; it is not smuggled in here.
        if cancelled(cancel) {
            return Err(Cancelled.into());
        }
        let Some(&sig) = next.files.get(doc_key_str) else {
            continue;
        };
        if !delta.walked.contains(doc_key_str) {
            continue;
        }
        // Rebuilt rather than remembered — `doc_file_in` resolves the key's label against the roots,
        // which is what every `read` does with the same key.
        let abs = &doc_file_in(&idx.roots, doc_key_str);
        docs_done += 1;
        crate::index::progress::report(
            progress,
            crate::index::progress::Progress {
                phase: crate::index::progress::Phase::Indexing,
                done: docs_done,
                total: Some(delta.changed.len() as u64),
            },
        );
        // Skip (don't abort the freshen on) a single corrupt/unreadable file — mirrors the
        // resilience of the `kb index` walk.
        let res = with_read_retry(max_retries, backoff, cancel, || {
            index_file_into(&idx, &graph, &writer, doc_key_str, abs, &mut links)
        });
        match res {
            Ok(_) => {
                indexed.push((doc_key_str.clone(), sig));
                stats.added += 1;
            }
            Err(e) if is_transient(&e) || reads_empty_despite_size(abs) => {
                // Same revert rule as index_dir_at_locked (Task 5): next.files was ALREADY
                // prefilled with the new sig by scan_delta_at, so on transient we must revert/
                // remove it or the removed-loop and the next pass's diff both mis-read this file.
                match manifest.files.get(doc_key_str) {
                    Some(&old) => {
                        next.files.insert(doc_key_str.clone(), old);
                    }
                    None => {
                        next.files.remove(doc_key_str);
                    }
                }
                unsettled_extra.insert(parent_dir_key_at(doc_key_str, &idx.roots));
                stats.transient_failures += 1;
                let why = if is_transient(&e) {
                    "transient read failure on freshen"
                } else {
                    "read returned no bytes though the file has a size — not a document defect"
                };
                tracing::warn!(path = %doc_key_str, error = %e, "{why}; will retry");
            }
            Err(e) => {
                // Permanent (bad CFB/PDF, InvalidData, PermissionDenied, NotFound): the current sig
                // is already in `next.files`, so a later pass treats it as unchanged and does not
                // retry it every time (matches today's bad-.doc skip).
                eprintln!("skip {}: {e}", abs.display());
                stats.permanent_skips += 1;
                stats.errors.push((doc_key_str.clone(), e.to_string()));
                tracing::warn!(path = %doc_key_str, error = %e, "permanent read failure on freshen; skipping (not retried)");
            }
        }
    }
    stats.unchanged = next
        .files
        .len()
        .saturating_sub(stats.added + stats.errors.len() + stats.transient_failures);

    // Drop removed files (clean edges BOTH directions): `delta.removed` is already exactly the
    // manifest keys no longer present in the fresh walk — no bespoke rescan/removed-dir-key set
    // needed once the walk is full rather than scoped.
    for k in &delta.removed {
        writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, k.as_str()));
        graph.delete_auto_by_source(k)?;
        graph.delete_auto_by_target(k)?;
        stats.removed += 1;
    }
    // The orphan sweep, the freshness face of it. Identical rules to `index_dir_at_locked`'s — read
    // its comment for why each gate is there — and reachable on this face for the reason the whole
    // thing exists: a lost manifest has no recorded root identity, so `scan_scoped_delta_at` falls
    // back to the full walk, which is what makes `complete_walk` true here. This is the face a
    // SERVED host runs, so a sweep only `kb index` performed would leave a served corpus answering
    // from documents nothing tracks until somebody happened to run the CLI.
    if delta.complete_walk {
        let (orphans, held) = plan_orphan_sweep(&idx, roots, state_base, &delta, &next.files)?;
        for key in &orphans {
            writer.delete_term(tantivy::Term::from_field_text(
                idx.fields.path,
                key.as_str(),
            ));
            graph.delete_auto_by_source(key)?;
            graph.delete_auto_by_target(key)?;
            stats.removed += 1;
        }
        if !orphans.is_empty() {
            tracing::warn!(
                orphans = orphans.len(),
                "the manifest named no documents while the index held some — it was lost or \
                 unreadable; dropped the documents this walk did not find on disk"
            );
        }
        // Held roots join the empty-mount list, which is what the dirsig hold-back and the
        // `empty_mount_holds` counter already read — same meaning, prior population evidenced by the
        // index instead of the manifest that went missing.
        for label in held {
            if !delta.empty_mount_roots.contains(&label) {
                tracing::warn!(
                    root = %label,
                    "the manifest is lost and this root holds documents but listed nothing; holding it rather than dropping them"
                );
                delta.empty_mount_roots.push(label);
            }
        }
    }

    // Notes: `scan_delta_at` already computed `notes_changed`/`notes_removed` unconditionally
    // (like `index_dir_at_locked`'s notes pass), so there is no need for the old `notes_touched`
    // gate — reuse the exact notes-index/drop block `index_dir_at_locked` uses.
    #[cfg(feature = "notebook")]
    {
        let notes_root = state_base.join(".glossa").join("notes");
        for rel in &delta.notes_changed {
            let body = match std::fs::read_to_string(notes_root.join(rel)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("index notes: skip {rel}: {e}");
                    delta.next.notes.remove(rel);
                    continue;
                }
            };
            writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
            let _ = writer.add_document(doc!(
                idx.fields.body => body.clone(),
                idx.fields.body_trigrams => body.clone(),
                idx.fields.path => rel.clone(),
                // A note has no `Chunk`, but its location is still a label and still goes
                // through the one serializer: written by hand, `note` would be stored unquoted
                // and read back as an empty label.
                idx.fields.location => store_location(&Location::Label("note".into())),
                idx.fields.file_type => "note",
                idx.fields.ord => 1u64,
                idx.fields.gate_terms => body.clone(),
            ));
            stats.added += 1;
        }
        for rel in &delta.notes_removed {
            writer.delete_term(tantivy::Term::from_field_text(idx.fields.path, rel));
            stats.removed += 1;
        }
        next.notes = std::mem::take(&mut delta.next.notes);
    }

    // References: resolve freshly-collected links plus carried-over `unresolved_links` (dropping
    // any whose source no longer exists — its edges were already dropped above) against the
    // now-current document set; store what's still unresolved back into the manifest.
    let fresh_srcs: std::collections::HashSet<String> =
        links.iter().map(|(src, _)| src.clone()).collect();
    let mut all = links;
    for (src, target) in &manifest.unresolved_links {
        if next.files.contains_key(src) && !fresh_srcs.contains(src) {
            all.push((src.clone(), target.clone()));
        }
    }
    next.unresolved_links = resolve_reference_links(&idx.roots, &graph, &next.files, &all);

    // Bounded transient-FS retry around the `meta.json`-writing commit (see index_dir_at_locked).
    // Deliberately NOT bracketed with the phase markers the full pass prints: `freshen_blocking_at`
    // routes here, so a running server would log two lines per freshen cycle — for a pass that is
    // scoped and short by construction. The markers exist for the pass that goes quiet for minutes.
    // No garbage collection here: `writer` is this one writer, built once above, so each retry calls
    // `prepare_commit` on the SAME writer and its stamper hands out a fresh opstamp every time —
    // there is no same-named `.del` for a retry to collide with (contrast `DocIndex::write_chunks`,
    // which reopens the writer per attempt).
    with_writer_retry(|| writer.commit())?;
    // Carry the schema version forward as-is: this is not a schema-migrating path (that's
    // `index_dir_at_locked`'s job), so resetting it to `Manifest::default()`'s value would make
    // the NEXT `kb index` think a migration is still pending and force a full rebuild.
    //
    // EXCEPT on a first indexing, where there is nothing to migrate FROM. `Manifest::default()`
    // records version 1, so a corpus whose first pass came through here — which is what a server's
    // startup freshen does for a corpus never touched by `kb index` — was left populated at 1 while
    // `INDEX_SCHEMA_VERSION` is 9, and `index_is_stale` therefore answered true for it forever:
    // every `DocIndex::open_or_create_at` logged "written at an older schema version", and (once
    // the CLI reads staleness too) every command took the migrating path. This pass wrote the index
    // at the CURRENT schema, so on a first indexing that is what it records.
    //
    // "First indexing" needs BOTH tests, and an empty manifest alone is not it: `manifest.json` and
    // `.glossa/dirsig` are separate files, and `Manifest::load` answers `default()` for an
    // unparseable one as readily as for a missing one. An index written at an older schema whose
    // manifest was lost but whose dirsig survived would then have this pass rebuild only the
    // directories that moved and certify the WHOLE index at the current schema — every other
    // document keeps the old schema's bytes, `index_is_stale` answers false forever, and both the
    // warning and its only cure (`kb index`) are suppressed. A genuine first pass has no dirsig
    // either, so that is the second test.
    let dirsig_before = read_dirsig(state_base).unwrap_or_default();
    next.index_schema_version =
        if manifest.files.is_empty() && manifest.notes.is_empty() && dirsig_before.is_empty() {
            INDEX_SCHEMA_VERSION
        } else {
            manifest.index_schema_version
        };
    // Recorded on BOTH passes, or the differential one would keep resetting a field the full one
    // had just set correctly.
    next.root_identity =
        advance_root_identity(&manifest.root_identity, roots, &delta.identity_frozen);
    next.save(state_base)?;
    // Advance dirsig, but hold back any dir whose file changed under us (still being written): the
    // lock is held, so the on-disk dirsig is still the value we diffed against (`stored`).
    let stored = dirsig_before;
    // The map the CALLER diffed against, not a second one read after the writes. Nothing this pass
    // writes can move a key in it (`collect_dir_mtimes` excludes `.glossa`), so a fresh read could
    // differ in exactly one way: a directory changed EXTERNALLY while the pass ran. Settling at
    // that newer value loses the change -- such a directory is not in `indexed`, so neither
    // `unsettled_dirs_at` nor the mid-copy hold below can hold it, and it would settle at its new
    // mtime with the new content unindexed. Using the pre-pass map is strictly conservative: the
    // directory keeps a value that no longer matches the disk, and the next pass re-diffs it.
    // It also removes the `unwrap_or_default()` that used to sit here, where a failed read became
    // an EMPTY map and wiped the dirsig -- a full re-walk of every directory on the next pass.
    let cur = cur_map;
    let mut unsettled = unsettled_dirs_at(&idx.roots, &indexed, &delta.walked);
    unsettled.extend(unsettled_extra); // spec R-B3: reverted-sig / transient-stat dirs must re-scan
                                       // Also hold back a dir whose file we just indexed was written within the last few seconds: it
                                       // may still be mid-copy. A finalize write landing AFTER this pass does NOT re-bump the dir mtime,
                                       // so without this the dir-mtime gate would never re-open and the finalized content would stay
                                       // invisible to search/grep (regression: `freshen_gate_misses_content_finalized_after_a_settled_
                                       // index`). This is the freshen (MCP) path only — the CLI `scan_delta_at` path already re-stats
                                       // every file. The hold self-clears once the file ages past the window, so steady state stays fast.
    let now = now_secs();
    for (key, sig) in &indexed {
        if within_fresh_window(now, sig.mtime_secs) {
            unsettled.insert(parent_dir_key_at(key, &idx.roots));
        }
    }
    hold_back_empty_mount_roots(
        &idx.roots,
        &delta.empty_mount_roots,
        cur,
        &stored,
        &mut unsettled,
    );
    stats.unsettled_holds = unsettled.len();
    // The `r:` entry must carry the identity we RECORDED, not the one configured: a frozen label
    // keeps its old pair in the manifest, and a dirsig claiming the new one would let the freshness
    // gate match on the next pass and skip the scan that would notice the freeze. Two records of
    // one fact, advanced by two rules, is how the previous round's fix was bypassed — so they
    // advance by one rule now.
    let mut settled = settled_dirsig(cur, &stored, &unsettled);
    settled.insert("r:".to_string(), root_identity_sig_of(&next.root_identity));
    write_dirsig(state_base, &settled);
    stats.empty_mount_holds = delta.empty_mount_roots.len();
    stats.unfiltered_roots = delta.unfiltered_roots;
    stats.filtered_by_type = delta.filtered_by_type;
    Ok(stats)
}

/// Classify a dir-map diff into changed/added/removed CORPUS (`c:`) dir keys.
fn diff_corpus_dirs(
    before: &BTreeMap<String, DirSig>,
    after: &BTreeMap<String, DirSig>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let is_c = |k: &String| k.starts_with("c:");
    let changed = after
        .iter()
        .filter(|(k, v)| is_c(k) && before.get(*k).is_some_and(|bv| bv != *v))
        .map(|(k, _)| k.clone())
        .collect();
    let added = after
        .keys()
        .filter(|k| is_c(k) && !before.contains_key(*k))
        .cloned()
        .collect();
    let removed = before
        .keys()
        .filter(|k| is_c(k) && !after.contains_key(*k))
        .cloned()
        .collect();
    (changed, added, removed)
}

/// True iff the `n:`-prefixed (notebook notes) sub-map differs between two dir-mtime maps —
/// the production rule for whether `reindex_dirs_locked`'s notes pass needs to run because a note
/// itself moved (as opposed to Finding 2's owner-removed case, which the caller ORs in separately).
fn notes_submap_changed(
    before: &BTreeMap<String, DirSig>,
    after: &BTreeMap<String, DirSig>,
) -> bool {
    let notes_of = |m: &BTreeMap<String, DirSig>| {
        m.iter()
            .filter(|(k, _)| k.starts_with("n:"))
            .map(|(k, v)| (k.clone(), *v))
            .collect::<BTreeMap<_, _>>()
    };
    notes_of(before) != notes_of(after)
}

/// Back-compat delegate: single empty-label root, `state_base = dir` — byte-identical to the old
/// single-root behavior. See [`freshen_blocking_at`] for the multi-root primitive.
pub fn freshen_blocking(dir: &Path, timeout: std::time::Duration) -> anyhow::Result<IndexStats> {
    freshen_blocking_at(
        &[crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }],
        dir,
        timeout,
    )
}

/// Bring the on-disk index up to date with EVERY root, synchronously, without ever hanging (which
/// is not the same as quickly — the wall budget bounds DISCOVERY, see `freshen_deadline_ms`) — the
/// multi-root primitive behind the live MCP freshen path (`GlossaServer::freshen_now`). Fast path:
/// if `.glossa/dirsig` already equals the current combined dir-map, return immediately. Else take
/// `index.lock` (held under `state_base`) and reindex across all roots via
/// [`reindex_dirs_at_locked`]; if another process holds the lock, poll until either the persisted
/// map reaches what we observed (the peer indexed it) or `timeout` elapses (serve current).
pub fn freshen_blocking_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    timeout: std::time::Duration,
) -> anyhow::Result<IndexStats> {
    freshen_blocking_at_with_budget(roots, state_base, timeout, None)
}

/// What a freshen pass actually did — the distinction `IndexStats` cannot carry, because all three
/// cases below can produce all-zero statistics.
///
/// It exists because the all-zero return was load-bearing in the wrong direction: an embedded host
/// could not tell "the index is up to date" from "a peer held the lock and I did nothing", built a
/// generation ledger outside the library to recover that fact, and twice shipped an endless
/// indexing loop from it. One variant here removes the need for that whole apparatus.
#[derive(Debug, Clone, PartialEq)]
pub enum PassOutcome {
    /// Nothing was owed: the directory signature already matched, or a peer brought the index to
    /// the state this call observed while we waited for its lock. Either way the index is as fresh
    /// as this call could see.
    Fresh,
    /// This process owned `index.lock` and ran a pass to a conclusion. The statistics are the
    /// pass's own, and may still be all-zero (it walked and found nothing).
    Ran(IndexStats),
    /// Another process held `index.lock` for the whole `timeout` and never reached the state this
    /// call observed. This process did nothing, and **the index may still be behind**: a caller
    /// that must converge has to call again.
    Contended,
}

/// [`freshen_blocking_at`] reporting WHICH of the three outcomes happened (see [`PassOutcome`]),
/// rather than flattening all of them to statistics.
///
/// The flattening delegate below is kept for the callers that only ever ask "what moved"; anything
/// that has to decide whether to retry must use this one.
/// The body of a freshness pass, with `index.lock` ALREADY HELD by the caller.
///
/// Split out of [`freshen_blocking_reporting_at`] so `index::Worker` can run a pass under the lock
/// it holds for the whole job. Calling the lock-taking form from in there would ask `fs4` for a lock
/// this process already owns and get `Contended` back from itself.
///
/// `cur` is the directory map the caller observed BEFORE taking the lock — the walk is deliberately
/// outside, so a cancellation there costs only the walk.
/// `discovery_deadline` of `None` is an UNBOUNDED walk, for a one-shot face where an unfinished
/// walk has no background pass to finish it (the CLI). `Some(_)` is the serve-stale path: the
/// scoped per-dir walk stops between dirs once it passes and holds back what it did not reach.
///
/// That choice also sets the retry split, rather than a second parameter a caller must remember to
/// keep consistent with it: an unbounded pass spends the configured `read_retries()`, a bounded one
/// `read_retries().min(1)`, because full retries would multiply the wall cost a slow network read
/// already threatens the deadline with. `reindex_dirs_at_locked`'s own parameter doc states that
/// rule for its two caller kinds; deriving it here keeps one source of truth.
pub(crate) fn freshen_pass_locked_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    cur: &BTreeMap<String, DirSig>,
    discovery_deadline: Option<std::time::Instant>,
    cancel: CancelCheck<'_>,
    // A parameter rather than a sibling: `pub(crate)` with two call sites, so an extra argument is
    // cheaper here than another function to keep in step.
    progress: Option<&crate::index::progress::Sink>,
) -> anyhow::Result<IndexStats> {
    // Compute the dir-map diff against the last-indexed state and reindex only the changed/added/
    // removed corpus dirs (scoped, sublinear pass). On first run / migration `stored` is empty, so
    // every dir is `added` and the scoped pass reindexes everything — equivalent to a full pass,
    // self-healing.
    let stored = read_dirsig(state_base).unwrap_or_default();
    let (changed, added, removed) = diff_corpus_dirs(&stored, cur);
    let notes_touched = notes_submap_changed(&stored, cur);
    reindex_dirs_at_locked_with_progress(
        roots,
        state_base,
        cur,
        &changed,
        &added,
        &removed,
        notes_touched,
        discovery_deadline,
        match discovery_deadline {
            // The retry split, derived from the budget — see this function's doc comment.
            None => read_retries(),
            Some(_) => read_retries().min(1),
        },
        cancel,
        progress,
    )
}

/// How long discovery may keep taking directories before it leaves the rest to the next pass.
///
/// Three states rather than `Option<Duration>`, because the absent case was already taken: `None`
/// meant "read `GLOSSA_FRESHEN_DEADLINE_MS`", leaving no way to say "no budget at all". A sentinel
/// `Duration::MAX` was rejected — it reads as a timeout at every site that compares against it, and
/// a reader cannot tell "effectively never" from "the author meant a deadline here".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryBudget {
    /// `GLOSSA_FRESHEN_DEADLINE_MS` (3 s). Freshness before serving, where somebody waits.
    EnvDefault,
    /// An explicit budget. The first collection of a newly added folder takes a long one: nobody
    /// waits on it, and a short budget turns a large folder into "indexing forever".
    Fixed(std::time::Duration),
    /// No budget: the walk runs to completion. For the job nobody is waiting on — first
    /// collection of a newly added folder, where a short budget turns a large folder into
    /// "indexing forever" — reached through [`crate::index::freshen::Freshener::until_converged`].
    /// It also takes the full `read_retries()`; see `freshen_pass_locked_at` for that rule.
    Unbounded,
}

impl DiscoveryBudget {
    /// This budget resolved against the clock: `None` means an unbounded walk.
    ///
    /// `EnvDefault` is read HERE rather than at construction, which is the whole reason it is a
    /// variant and not a `Fixed` filled in by the builder — a process-wide variable changed after
    /// the service was built still applies.
    pub fn deadline_from(self, now: std::time::Instant) -> Option<std::time::Instant> {
        match self {
            DiscoveryBudget::Unbounded => None,
            DiscoveryBudget::EnvDefault => {
                Some(now + std::time::Duration::from_millis(freshen_deadline_ms()))
            }
            DiscoveryBudget::Fixed(d) => Some(now + d),
        }
    }

    /// The more generous of two budgets, for folding two queued passes into one.
    ///
    /// Same rule as `Rebuild`'s `force: a || b` and for the same reason: a job already asked to do
    /// the larger work must never be downgraded by a later request for the smaller. A pass asked to
    /// run to convergence — the first collection of a newly added folder — that got folded into a
    /// three-second serve-stale pass would hand most of the folder back and look like "indexing
    /// forever", which is the exact failure `Unbounded` exists to prevent.
    pub fn widen(self, other: Self) -> Self {
        match (self, other) {
            (DiscoveryBudget::Unbounded, _) | (_, DiscoveryBudget::Unbounded) => {
                DiscoveryBudget::Unbounded
            }
            (a, b) => {
                // Resolved against one instant so `EnvDefault` and `Fixed` are comparable at all.
                let now = std::time::Instant::now();
                match (a.deadline_from(now), b.deadline_from(now)) {
                    (Some(x), Some(y)) if y > x => b,
                    _ => a,
                }
            }
        }
    }
}

pub fn freshen_blocking_reporting_at(
    roots: &[crate::root::Root],
    state_base: &Path,
    timeout: std::time::Duration,
    budget: DiscoveryBudget,
    cancel: CancelCheck<'_>,
) -> anyhow::Result<PassOutcome> {
    freshen_blocking_reporting_at_with_progress(roots, state_base, timeout, budget, cancel, None)
}

/// [`freshen_blocking_reporting_at`] reporting to `progress` as it runs — the freshness path's
/// entry point for a host that draws its own.
///
/// A sibling because the plain form has a dozen callers, almost all of them tests. Note what is NOT
/// reported: a pass that finds the directory signature unchanged returns `Fresh` before any phase
/// begins, and a pass that loses `index.lock` to a peer returns `Contended` the same way. Neither
/// emits a tick, deliberately — the alternative is a UI that shows work starting every time nothing
/// was owed.
pub fn freshen_blocking_reporting_at_with_progress(
    roots: &[crate::root::Root],
    state_base: &Path,
    timeout: std::time::Duration,
    budget: DiscoveryBudget,
    cancel: CancelCheck<'_>,
    progress: Option<&crate::index::progress::Sink>,
) -> anyhow::Result<PassOutcome> {
    // The FIRST map, and the only one inside a freshen pass. It runs before the lock is taken, so
    // a cancellation here costs nothing but the walk itself.
    let cur = dir_mtime_map_at_cancellable(roots, state_base, cancel)?;
    if read_dirsig_announcing(state_base).as_ref() == Some(&cur) {
        return Ok(PassOutcome::Fresh);
    }
    // Task 10 (D1): the wall budget for DISCOVERY (checked between directory keys inside
    // `scan_scoped_delta_at`'s loop) — separate from `lock_deadline` below, which only bounds how
    // long we spin waiting for a PEER to release `index.lock`.
    // Built HERE, after the map walk and the fast path above, so the walk stays outside the budget
    // exactly as it was before this became an enum.
    let deadline = match budget {
        DiscoveryBudget::Unbounded => None,
        DiscoveryBudget::Fixed(d) => Some(std::time::Instant::now() + d),
        DiscoveryBudget::EnvDefault => Some(
            std::time::Instant::now() + std::time::Duration::from_millis(freshen_deadline_ms()),
        ),
    };
    let lock_deadline = std::time::Instant::now() + timeout;
    loop {
        if let Some(_guard) = crate::index::lock::try_index_lock(state_base) {
            return freshen_pass_locked_at(roots, state_base, &cur, deadline, cancel, progress)
                .map(PassOutcome::Ran);
        }
        // Another process is indexing. If it already reached our observed state, we are fresh.
        if read_dirsig(state_base).as_ref() == Some(&cur) {
            return Ok(PassOutcome::Fresh);
        }
        if std::time::Instant::now() >= lock_deadline {
            return Ok(PassOutcome::Contended);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// [`freshen_blocking_at`] with the DISCOVERY budget supplied by the caller instead of read from
/// `GLOSSA_FRESHEN_DEADLINE_MS`.
///
/// Exists because one index serves two jobs with opposite latency contracts, and a process-wide
/// environment variable cannot express both. Freshness before serving has somebody waiting on the
/// answer, so it takes the short budget and leaves the rest for the next pass. The first collection
/// of a newly added folder has nobody waiting and a progress indicator instead, and there a short
/// budget is actively harmful: each call grabs three seconds of directories, so a large folder
/// appears to index forever (the embedder's user watched exactly that for four days).
///
/// `None` keeps the environment default, so every existing caller is unchanged.
pub fn freshen_blocking_at_with_budget(
    roots: &[crate::root::Root],
    state_base: &Path,
    timeout: std::time::Duration,
    discovery_budget: Option<std::time::Duration>,
) -> anyhow::Result<IndexStats> {
    // `Fresh` and `Contended` both flatten to all-zero statistics here, which is exactly the
    // conflation `freshen_blocking_reporting_at` exists to undo. Callers that must decide whether
    // to retry use that function instead of this one.
    let budget = match discovery_budget {
        None => DiscoveryBudget::EnvDefault,
        Some(d) => DiscoveryBudget::Fixed(d),
    };
    freshen_blocking_reporting_at(roots, state_base, timeout, budget, None).map(|o| match o {
        PassOutcome::Ran(s) => s,
        PassOutcome::Fresh | PassOutcome::Contended => IndexStats::default(),
    })
}

#[cfg(test)]
mod incremental_tests {
    use super::*;
    use std::fs;

    /// Absent or unparsable is the default, as with both siblings. Holds `TEST_ENV_LOCK` because it
    /// sets a process-wide variable other tests read, and restores whatever was there.
    #[test]
    fn the_duty_knob_falls_back_to_the_default_when_unset_or_unparsable() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let restore = std::env::var("GLOSSA_FRESHEN_DUTY_PCT").ok();

        // Read all three, THEN restore, THEN assert. An `assert_eq!` placed before the restore
        // leaves the variable set for the rest of the process when it fires — and the thing it
        // would leak into is a later test that drives the maintenance loop, which would then run at
        // a duty nobody asked for. Collecting first makes the restore unconditional.
        std::env::remove_var("GLOSSA_FRESHEN_DUTY_PCT");
        let unset = freshen_duty_pct();
        std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", "fast");
        let unparsable = freshen_duty_pct();
        std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", "10");
        let numeric = freshen_duty_pct();

        match restore {
            Some(v) => std::env::set_var("GLOSSA_FRESHEN_DUTY_PCT", v),
            None => std::env::remove_var("GLOSSA_FRESHEN_DUTY_PCT"),
        }

        assert_eq!(
            unset,
            crate::index::freshness::DEFAULT_DUTY_PCT,
            "unset reads as the default"
        );
        assert_eq!(
            unparsable,
            crate::index::freshness::DEFAULT_DUTY_PCT,
            "an unparsable value reads as the default rather than failing the process"
        );
        assert_eq!(numeric, 10, "a number is taken as given");
    }

    /// Same env discipline as the duty-knob test above: take `TEST_ENV_LOCK`, read every case
    /// FIRST, restore, and only then assert — an assertion that fires before the restore would
    /// leave `GLOSSA_NO_WATCH` set for the rest of the process, and the thing it would leak into is
    /// a later test that starts a watcher.
    #[test]
    fn the_watch_switch_is_off_unless_asked_and_takes_the_usual_spellings() {
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let restore = std::env::var("GLOSSA_NO_WATCH").ok();

        std::env::remove_var("GLOSSA_NO_WATCH");
        let unset = watch_disabled();
        let mut spellings = Vec::new();
        for v in ["1", "true", "TRUE", " yes ", "on"] {
            std::env::set_var("GLOSSA_NO_WATCH", v);
            spellings.push((v, watch_disabled()));
        }
        std::env::set_var("GLOSSA_NO_WATCH", "0");
        let zero = watch_disabled();
        std::env::set_var("GLOSSA_NO_WATCH", "maybe");
        let unparsable = watch_disabled();

        match restore {
            Some(v) => std::env::set_var("GLOSSA_NO_WATCH", v),
            None => std::env::remove_var("GLOSSA_NO_WATCH"),
        }

        assert!(!unset, "unset leaves the watcher on");
        for (v, got) in spellings {
            assert!(got, "{v:?} should disable the watcher");
        }
        assert!(!zero, "`0` leaves the watcher on");
        assert!(
            !unparsable,
            "an unparsable value leaves the watcher ON — the pass stays correct either way, so \
             that is the safe direction to fail in"
        );
    }

    /// A forced rebuild that dies after the index is wiped must be RETRIED, not settle as an empty
    /// corpus that calls itself fresh. The guard is an ordering — the emptied manifest is persisted
    /// before the wipe — and this pins it directly: after the reset, the manifest ON DISK lists
    /// nothing, so the next pass diffs every file as new.
    ///
    /// Without the ordering the on-disk manifest still listed every file while the index was gone,
    /// the next pass took the "nothing changed" fast path, and search answered nothing for ever.
    #[test]
    fn a_forced_reset_persists_an_empty_manifest_before_the_index_is_wiped() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            "# A

alpha
",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("b.md"),
            "# B

beta
",
        )
        .unwrap();
        index_dir(dir.path(), false).unwrap();

        let before = Manifest::load(dir.path());
        assert_eq!(before.files.len(), 2, "the first pass recorded both files");

        // The reset on its own, without the pass that would normally follow it.
        let mut m = Manifest::default();
        reset_manifest_before_wiping_index(dir.path(), &mut m).unwrap();

        let after = Manifest::load(dir.path());
        assert!(
            after.files.is_empty(),
            "the manifest on disk must be empty once the wipe is authorised, not still list {}              files — a pass that dies next would otherwise leave a corpus that reports itself              fresh and answers nothing",
            after.files.len()
        );
    }

    /// The refusal's message crosses the MCP boundary verbatim and sits in operator logs, so the
    /// typed cause must render it CHARACTER FOR CHARACTER — a host that reads the text and a host
    /// that reads the type must be told the same thing. Pinned here because the two can drift:
    /// editing the wording without editing this test breaks whichever consumer the editor was not
    /// thinking about, silently. (It already drifted once while this type was being written: the
    /// literal lost its line continuations and rendered runs of fourteen spaces.)
    #[test]
    fn the_refusal_message_is_reproduced_verbatim_by_the_typed_cause() {
        let declined = RebuildDeclined {
            unreadable: vec!["far".to_string(), "<unlabeled>".to_string()],
            total: 5,
        };

        assert_eq!(declined.to_string(), "refusing a full rebuild while 2 of 5 corpus roots cannot be read (far, <unlabeled>) — a rebuild starts from an empty manifest, so those roots' documents would be dropped from the index with nothing left to compare against. Restore access, or drop the root from the corpus if it is meant to be gone; the log names each one.");

        // And the whole point of the type: a host gets the roots without parsing that sentence.
        let err = anyhow::Error::new(declined);
        let cause = err
            .downcast_ref::<RebuildDeclined>()
            .expect("the refusal must be recoverable as its typed cause");
        assert_eq!(cause.unreadable, vec!["far", "<unlabeled>"]);
        assert_eq!(cause.total, 5);
        // The text still reads the way it always did for anyone who does not downcast.
        assert!(err
            .to_string()
            .starts_with("refusing a full rebuild while 2 of 5"));
    }

    /// The walk honours a type whitelist it does not create, and until now only `kb index` created
    /// one — so a host embedding the library and never running the CLI indexed every file type as
    /// text. This pins that a LIBRARY pass seeds it, since that host has no other way in.
    #[test]
    fn a_library_pass_seeds_the_type_whitelist_the_walk_depends_on() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            "# A

alpha
",
        )
        .unwrap();
        let whitelist = dir
            .path()
            .join(".glossa")
            .join(crate::walk::STATE_IGNORE_NAME);
        assert!(!whitelist.exists(), "nothing has seeded it yet");

        // `index_dir` is the library entry point; no CLI anywhere in this call.
        index_dir(dir.path(), false).unwrap();

        assert!(
            whitelist.exists(),
            "a pass through the library left the corpus with no whitelist, so every file type              reads as text — the defect an embedder reported after their installer was indexed              as a document"
        );
    }

    /// Two queued passes fold into one, and the fold must WIDEN. A first collection asked to run
    /// to convergence, folded into a three-second serve-stale pass, hands most of a large folder
    /// back and looks like "indexing forever" — the exact failure `Unbounded` exists to prevent.
    /// Same rule as `Rebuild`'s `force: a || b`, and for the same reason.
    #[test]
    fn folding_two_passes_takes_the_more_generous_budget() {
        use DiscoveryBudget::*;
        let long = Fixed(std::time::Duration::from_secs(600));
        let short = Fixed(std::time::Duration::from_millis(10));

        assert_eq!(
            Unbounded.widen(short),
            Unbounded,
            "unbounded is never narrowed"
        );
        assert_eq!(short.widen(Unbounded), Unbounded, "and not in either order");
        assert_eq!(short.widen(long), long, "the longer budget wins");
        assert_eq!(long.widen(short), long, "whichever side it arrives on");
        assert_eq!(
            short.widen(EnvDefault),
            EnvDefault,
            "the env default (3 s) is more generous than 10 ms, and stays the ENV default rather              than being frozen into a Fixed — a variable changed later still applies"
        );
    }

    /// `Unbounded` must resolve to NO deadline. This is the half the worker threw away: it
    /// hard-coded `Some(freshen_deadline_ms())`, so `until_converged()` was honoured only on the
    /// branch without a worker — and the server builds `until_converged().with_worker(..)`.
    #[test]
    fn an_unbounded_budget_resolves_to_no_deadline() {
        let now = std::time::Instant::now();
        assert_eq!(
            DiscoveryBudget::Unbounded.deadline_from(now),
            None,
            "an unbounded walk has no deadline to stop between directories at"
        );
        assert!(
            DiscoveryBudget::Fixed(std::time::Duration::from_secs(5)).deadline_from(now)
                > Some(now),
            "a fixed budget is a deadline in the future"
        );
        assert!(
            DiscoveryBudget::EnvDefault.deadline_from(now).is_some(),
            "the env default is a deadline, whatever the variable says"
        );
    }

    /// The dirsig is not a reliable witness that the root set changed. With it DELETED, a dropped
    /// root produces no `removed` key, so the first guard never fires — and the documents were
    /// carried forward exactly as before. The manifest's recorded label set is what catches it.
    #[test]
    fn dropping_a_root_is_caught_even_with_the_dirsig_gone() {
        use crate::root::Root;
        let keep = tempfile::tempdir().unwrap();
        let drop = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(
            keep.path().join("k.md"),
            "# K

keepterm
",
        )
        .unwrap();
        std::fs::write(
            drop.path().join("d.md"),
            "# D

dropterm
",
        )
        .unwrap();

        let both = vec![
            Root {
                label: "keep".into(),
                path: keep.path().into(),
            },
            Root {
                label: "drop".into(),
                path: drop.path().into(),
            },
        ];
        index_dir_at(&both, state.path(), false).unwrap();
        assert_eq!(
            Manifest::load(state.path())
                .root_identity
                .iter()
                .map(|(l, _)| l.clone())
                .collect::<Vec<_>>(),
            vec!["drop".to_string(), "keep".to_string()],
            "the pass records the set it was built from, sorted — paths included, labels asserted"
        );

        // The witness the first guard relies on, removed.
        std::fs::remove_file(state.path().join(".glossa").join("dirsig")).unwrap();

        let only_keep = vec![both[0].clone()];
        freshen_blocking_reporting_at(
            &only_keep,
            state.path(),
            std::time::Duration::from_secs(10),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();

        let after = DocIndex::open_or_create_at(&only_keep, state.path()).unwrap();
        assert!(
            after.search("dropterm", 10).unwrap().is_empty(),
            "with no dirsig to diff, the manifest's label set must still force the full walk that              drops the departed root"
        );
        assert_eq!(
            Manifest::load(state.path())
                .root_identity
                .iter()
                .map(|(l, _)| l.clone())
                .collect::<Vec<_>>(),
            vec!["keep".to_string()],
            "and the new set is recorded for the next pass"
        );
    }

    /// Where the "unknown forces a walk" rule is NOT reached, and why that is safe.
    ///
    /// The freshness gate compares the whole dirsig against the current map and returns `Fresh`
    /// before any scan — so on an upgrade, where the manifest records no identity but nothing on
    /// disk moved, the guard inside the scoped scan is never consulted. That is not a hole: a
    /// dropped or re-pathed root changes the `r:` entry, so the gate cannot short-circuit over one.
    /// The unknown record survives only in a corpus where nothing changed, which is a corpus where
    /// nothing was dropped either.
    #[test]
    fn the_gate_short_circuits_before_the_unknown_record_is_consulted() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            "# A

alpha
",
        )
        .unwrap();
        index_dir(dir.path(), false).unwrap();

        // Simulate a manifest written before the field existed.
        let mut m = Manifest::load(dir.path());
        assert!(!m.root_identity.is_empty(), "the pass recorded something");
        m.root_identity.clear();
        m.save(dir.path()).unwrap();

        // A pass over the SAME single root must not be turned into a full walk by the empty record.
        let out = freshen_blocking_reporting_at(
            &[crate::root::Root {
                label: String::new(),
                path: dir.path().into(),
            }],
            dir.path(),
            std::time::Duration::from_secs(10),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();
        assert_eq!(
            out,
            PassOutcome::Fresh,
            "nothing on disk moved, so the gate answers before the scan — the unknown record is              not what decides here"
        );
    }

    /// A root whose path no longer resolves must NOT read as re-pointed. `abs_root` hands back the
    /// path as given when canonicalization fails, so an unresolvable root produces a different
    /// identity string than the canonical one recorded earlier — and treating that as "somebody
    /// aimed this elsewhere" bypasses the empty-mount hold and deletes the corpus. A vanished mount
    /// is the case that hold exists for.
    #[test]
    fn an_unresolvable_root_is_held_not_treated_as_repointed() {
        use crate::root::Root;
        let real = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(
            real.path().join("m.md"),
            "# M

mountterm
",
        )
        .unwrap();

        let as_real = vec![Root {
            label: "share".into(),
            path: real.path().into(),
        }];
        index_dir_at(&as_real, state.path(), false).unwrap();
        let idx = DocIndex::open_or_create_at(&as_real, state.path()).unwrap();
        assert!(!idx.search("mountterm", 10).unwrap().is_empty());

        // The same label, now naming a path that does not exist — an unmounted share, not a choice.
        let gone = real.path().join("no-such-mount-point");
        let as_gone = vec![Root {
            label: "share".into(),
            path: gone.clone(),
        }];
        assert!(!gone.exists(), "the test needs this path to be absent");

        let stats = index_dir_at(&as_gone, state.path(), false).unwrap();
        let after = DocIndex::open_or_create_at(&as_gone, state.path()).unwrap();
        assert!(
            !after.search("mountterm", 10).unwrap().is_empty(),
            "an unreachable root must HOLD its documents, not have them deleted — {} holds              reported",
            stats.empty_mount_holds
        );
    }

    /// Two copies of a tree, one file edited, same size and same whole-second mtime. A signature
    /// is mtime plus size, so after re-pointing the label the file reads as UNCHANGED and is never
    /// re-extracted — the index keeps serving the first copy's text under a key that now names the
    /// second. Distrusting a re-pointed label's signatures is what closes it.
    #[test]
    fn a_repointed_label_re_extracts_even_a_byte_identical_signature() {
        use crate::root::Root;
        use std::time::{Duration, SystemTime};
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();

        // Same relative path, same LENGTH, different content.
        std::fs::write(
            first.path().join("d.md"),
            "# D

redterm xx
",
        )
        .unwrap();
        std::fs::write(
            second.path().join("d.md"),
            "# D

blueterm x
",
        )
        .unwrap();
        assert_eq!(
            std::fs::metadata(first.path().join("d.md")).unwrap().len(),
            std::fs::metadata(second.path().join("d.md")).unwrap().len(),
            "the test needs equal sizes or it proves nothing"
        );
        // And the same whole-second mtime, which is the resolution a signature keeps.
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        filetime::set_file_mtime(
            first.path().join("d.md"),
            filetime::FileTime::from_system_time(t),
        )
        .unwrap();
        filetime::set_file_mtime(
            second.path().join("d.md"),
            filetime::FileTime::from_system_time(t),
        )
        .unwrap();

        let as_first = vec![Root {
            label: "docs".into(),
            path: first.path().into(),
        }];
        index_dir_at(&as_first, state.path(), false).unwrap();
        let idx = DocIndex::open_or_create_at(&as_first, state.path()).unwrap();
        assert!(!idx.search("redterm", 10).unwrap().is_empty());

        let as_second = vec![Root {
            label: "docs".into(),
            path: second.path().into(),
        }];
        index_dir_at(&as_second, state.path(), false).unwrap();

        let after = DocIndex::open_or_create_at(&as_second, state.path()).unwrap();
        assert!(
            !after.search("blueterm", 10).unwrap().is_empty(),
            "the re-pointed directory's actual text must be indexed"
        );
        assert!(
            after.search("redterm", 10).unwrap().is_empty(),
            "and the previous directory's text must be gone — a matching mtime and size is not              evidence about a directory the signature was never taken in"
        );
    }

    /// Renaming a label must move the documents, not re-extract them. The proof is the pass's own
    /// counters: a rename that worked reports every document as UNCHANGED, because the delta finds
    /// the manifest already keyed the way the configuration now is.
    #[test]
    fn renaming_a_label_moves_its_documents_without_re_extracting_them() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(corpus.path().join("a.md"), "# A\n\nrenameterm one\n").unwrap();
        fs::write(corpus.path().join("b.md"), "# B\n\nrenameterm two\n").unwrap();

        let before = vec![Root {
            label: "docs".into(),
            path: corpus.path().into(),
        }];
        let first = index_dir_at(&before, state.path(), false).unwrap();
        assert_eq!(first.added, 2, "the first pass indexes both documents");

        let after_roots = vec![Root {
            label: "guides".into(),
            path: corpus.path().into(),
        }];
        let second = index_dir_at(&after_roots, state.path(), false).unwrap();
        assert_eq!(
            (second.added, second.removed),
            (0, 0),
            "a rename re-extracts nothing and deletes nothing"
        );
        assert_eq!(
            second.unchanged, 2,
            "both documents are carried over under the new label"
        );

        let keys: Vec<String> = Manifest::load(state.path()).files.keys().cloned().collect();
        assert_eq!(
            keys,
            vec!["guides/a.md".to_string(), "guides/b.md".to_string()],
            "the manifest keys carry the new label"
        );
        assert_eq!(
            Manifest::load(state.path()).root_identity.len(),
            1,
            "and the identity it records is the new one"
        );

        let idx = DocIndex::open_or_create_at(&after_roots, state.path()).unwrap();
        let hits = idx.search("renameterm", 10).unwrap();
        assert_eq!(hits.len(), 2, "both documents are still retrievable");
        for h in &hits {
            assert!(
                h.path.starts_with("guides/"),
                "a hit still keyed by the old label: {}",
                h.path
            );
        }
    }

    /// The graph is the half a re-extraction would have rebuilt for free, and a rename does not
    /// re-extract — so the rewrite has to reach it. Structural nodes are keyed `<doc key>#<ord>`
    /// and their provenance carries the bare key; both move.
    ///
    /// Gated on `graph`, like every other test that asserts about graph rows. Without the feature
    /// `graph::store` is the dependency-free STUB, whose `all_nodes()` is empty and whose
    /// `rename_key_prefix` answers 0 — so an ungated version of this test does not fail to compile,
    /// it fails at runtime claiming the structural pass produced nothing. A silent empty answer is
    /// the shape to watch for: the compiler cannot catch a missing gate when the twin has the same
    /// surface.
    #[test]
    #[cfg(feature = "graph")]
    fn renaming_a_label_moves_the_graph_rows_with_the_documents() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(
            corpus.path().join("a.md"),
            "# Heading one\n\ngraphterm\n\n## Heading two\n\nmore graphterm\n",
        )
        .unwrap();

        let before = vec![Root {
            label: "docs".into(),
            path: corpus.path().into(),
        }];
        index_dir_at(&before, state.path(), false).unwrap();
        let nodes_before = crate::graph::store::GraphStore::open(state.path())
            .unwrap()
            .all_nodes()
            .unwrap();
        let grounded_before = nodes_before
            .iter()
            .filter(|n| n.prov.source_path.starts_with("docs/"))
            .count();
        assert!(
            grounded_before > 0,
            "the test needs the structural pass to have produced nodes; the graph holds {}: {:?}",
            nodes_before.len(),
            nodes_before
                .iter()
                .map(|n| (n.id.as_str(), n.prov.source_path.as_str()))
                .collect::<Vec<_>>()
        );

        let after_roots = vec![Root {
            label: "guides".into(),
            path: corpus.path().into(),
        }];
        index_dir_at(&after_roots, state.path(), false).unwrap();

        let g = crate::graph::store::GraphStore::open(state.path()).unwrap();
        let nodes = g.all_nodes().unwrap();
        assert!(
            !nodes
                .iter()
                .any(|n| n.id.starts_with("docs/") || n.prov.source_path.starts_with("docs/")),
            "graph rows left behind under the old label"
        );
        assert_eq!(
            nodes
                .iter()
                .filter(|n| n.prov.source_path.starts_with("guides/"))
                .count(),
            grounded_before,
            "every grounded node followed its document"
        );
    }

    /// The hidden rule must not reach glossa's OWN tree. A note's mirror directory is its document's
    /// KEY, so a root labelled `.config` keeps its notes at `.glossa/notes/.config/...` — and a
    /// hidden rule applied to the notes walk makes that mirror invisible. Invisible reads as DELETED,
    /// because `scan_notes_delta` diffs the walk against the manifest, so a rule written about
    /// `AppData` would drop the agent's own notes.
    ///
    /// A dotted label is legal: `label_is_path_safe` rejects separators and `..`, not a leading dot.
    #[test]
    #[cfg(feature = "notebook")]
    fn the_hidden_rule_does_not_reach_the_notes_mirror_of_a_dotted_label() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(corpus.path().join("a.md"), "# A\n\ndottedterm\n").unwrap();
        let roots = [Root {
            label: ".config".into(),
            path: corpus.path().into(),
        }];
        index_dir_at(&roots, state.path(), false).unwrap();

        let mirror = state
            .path()
            .join(".glossa")
            .join("notes")
            .join(".config")
            .join("a.md");
        fs::create_dir_all(&mirror).unwrap();
        fs::write(mirror.join("n.md"), "a note under a dotted label\n").unwrap();
        index_dir_at(&roots, state.path(), false).unwrap();
        assert!(
            Manifest::load(state.path())
                .notes
                .keys()
                .any(|k| k.starts_with(".config/")),
            "the test needs the note recorded first"
        );

        // The pass that would have dropped it: the notes walk runs again and must still SEE it.
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        assert!(
            Manifest::load(state.path())
                .notes
                .keys()
                .any(|k| k.starts_with(".config/")),
            "the notes mirror of a dotted label was read as deleted: {stats:?}"
        );
        assert!(
            mirror.join("n.md").is_file(),
            "and the note file itself must still be there"
        );
    }

    /// A note lives in a mirror directory named after its document, so the whole subtree moves with
    /// the label. Nothing re-reads a note either — the agent wrote it, and a rename is not an edit.
    ///
    /// Gated on `notebook`, because the manifest's note map is: `scan_notes_delta` is the only thing
    /// that fills it and it carries that feature, so without it the test's own precondition — a note
    /// recorded under the old label — cannot be reached. The directory move itself is NOT gated, and
    /// must not be: a state dir written by a notebook build can be served by one without the feature,
    /// and its notes still have to follow their label.
    #[test]
    #[cfg(feature = "notebook")]
    fn renaming_a_label_moves_the_notes_mirror() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(corpus.path().join("a.md"), "# A\n\nnoteterm\n").unwrap();

        let before = vec![Root {
            label: "docs".into(),
            path: corpus.path().into(),
        }];
        index_dir_at(&before, state.path(), false).unwrap();

        let mirror = state
            .path()
            .join(".glossa")
            .join("notes")
            .join("docs")
            .join("a.md");
        fs::create_dir_all(&mirror).unwrap();
        fs::write(mirror.join("n.md"), "a note about noteterm\n").unwrap();
        // Index once more so the note is in the manifest under the OLD label, which is the state a
        // rename has to move.
        index_dir_at(&before, state.path(), false).unwrap();
        assert!(
            Manifest::load(state.path())
                .notes
                .keys()
                .any(|k| k.starts_with("docs/")),
            "the test needs the note recorded under the old label"
        );

        let after_roots = vec![Root {
            label: "guides".into(),
            path: corpus.path().into(),
        }];
        index_dir_at(&after_roots, state.path(), false).unwrap();

        let notes = state.path().join(".glossa").join("notes");
        assert!(
            notes.join("guides").join("a.md").join("n.md").is_file(),
            "the note file moved with its label"
        );
        assert!(
            !notes.join("docs").exists(),
            "and nothing was left under the old label"
        );
        assert!(
            Manifest::load(state.path())
                .notes
                .keys()
                .all(|k| k.starts_with("guides/")),
            "the manifest's note keys moved too"
        );
    }

    /// Re-pointing a label at a DIFFERENT directory is not a rename and must stay the full
    /// reconciliation it was: the path half of the identity differs, so the documents really are
    /// other documents. Pins that the rename detector cannot be reached by a re-point.
    #[test]
    fn repointing_a_label_is_not_treated_as_a_rename() {
        use crate::root::Root;
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(first.path().join("a.md"), "# A\n\noldonly\n").unwrap();
        fs::write(second.path().join("b.md"), "# B\n\nnewonly\n").unwrap();

        let as_first = vec![Root {
            label: "docs".into(),
            path: first.path().into(),
        }];
        index_dir_at(&as_first, state.path(), false).unwrap();

        let as_second = vec![Root {
            label: "docs".into(),
            path: second.path().into(),
        }];
        index_dir_at(&as_second, state.path(), false).unwrap();

        let idx = DocIndex::open_or_create_at(&as_second, state.path()).unwrap();
        assert!(
            idx.search("oldonly", 10).unwrap().is_empty(),
            "the departed directory's text must be gone, not renamed into place"
        );
        assert!(
            !idx.search("newonly", 10).unwrap().is_empty(),
            "and the new directory's text must be indexed"
        );
    }

    /// Re-pointing a populated label at an EMPTY directory must not be read as an unmounted share.
    /// The empty-mount guard infers "the share went away" from "previously populated, now empty";
    /// for a label a person deliberately aimed elsewhere that inference is wrong, and holding would
    /// keep serving the old directory under a label that now names another place.
    #[test]
    fn repointing_a_label_at_an_empty_directory_is_not_an_unmounted_share() {
        use crate::root::Root;
        let full = tempfile::tempdir().unwrap();
        let empty = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(
            full.path().join("f.md"),
            "# F

fullterm
",
        )
        .unwrap();

        let as_full = vec![Root {
            label: "docs".into(),
            path: full.path().into(),
        }];
        index_dir_at(&as_full, state.path(), false).unwrap();

        let as_empty = vec![Root {
            label: "docs".into(),
            path: empty.path().into(),
        }];
        let stats = index_dir_at(&as_empty, state.path(), false).unwrap();
        assert_eq!(
            stats.empty_mount_holds, 0,
            "a re-pointed label must not be held as a possibly-unmounted share"
        );

        let after = DocIndex::open_or_create_at(&as_empty, state.path()).unwrap();
        assert!(
            after.search("fullterm", 10).unwrap().is_empty(),
            "the old directory's text is still served after the label was aimed at an empty one"
        );
    }

    /// A root that keeps its LABEL and changes its PATH. The label set reads as unchanged, so a
    /// label-only comparison saw nothing — while the old path's documents sit under exactly the
    /// keys the new path now writes. The identity records the path too, and the dirsig's `r:` entry
    /// carries it, so the gate cannot short-circuit over it either.
    #[test]
    fn repointing_a_root_at_another_path_is_not_mistaken_for_no_change() {
        use crate::root::Root;
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(
            first.path().join("x.md"),
            "# X

firstterm
",
        )
        .unwrap();
        std::fs::write(
            second.path().join("y.md"),
            "# Y

secondterm
",
        )
        .unwrap();

        let as_first = vec![Root {
            label: "docs".into(),
            path: first.path().into(),
        }];
        index_dir_at(&as_first, state.path(), false).unwrap();

        let as_second = vec![Root {
            label: "docs".into(),
            path: second.path().into(),
        }];
        assert_ne!(
            root_identity(&as_first),
            root_identity(&as_second),
            "the identity must distinguish two paths under one label — this is what a label-only              comparison missed"
        );

        freshen_blocking_reporting_at(
            &as_second,
            state.path(),
            std::time::Duration::from_secs(10),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();

        let after = DocIndex::open_or_create_at(&as_second, state.path()).unwrap();
        assert!(
            after.search("firstterm", 10).unwrap().is_empty(),
            "the old path's document is still served under a label now pointing elsewhere"
        );
        assert!(
            !after.search("secondterm", 10).unwrap().is_empty(),
            "and the new path's document is indexed"
        );
    }

    /// Dropping a root must drop its documents — asserted on what a user sees, a SEARCH, not only
    /// on the manifest.
    ///
    /// It did not. The freshness pass takes the scoped path, whose carry-forward loop compares a
    /// document's parent dir key against the removed list; for a departed label `split_doc_key`
    /// finds no root and falls back to the bare form, so `c:gone` never matched the dirsig's
    /// `c:gone:…` and every document of the removed root survived, searchable, for ever. Three doc
    /// comments and a commit message claimed the opposite, reasoned from the FULL walk.
    #[test]
    fn dropping_a_root_stops_serving_its_documents() {
        use crate::root::Root;
        let keep = tempfile::tempdir().unwrap();
        let drop = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(
            keep.path().join("k.md"),
            "# K

keepterm alpha
",
        )
        .unwrap();
        std::fs::write(
            drop.path().join("d.md"),
            "# D

dropterm beta
",
        )
        .unwrap();

        let both = vec![
            Root {
                label: "keep".into(),
                path: keep.path().into(),
            },
            Root {
                label: "drop".into(),
                path: drop.path().into(),
            },
        ];
        index_dir_at(&both, state.path(), false).unwrap();
        let idx = DocIndex::open_or_create_at(&both, state.path()).unwrap();
        assert!(
            !idx.search("dropterm", 10).unwrap().is_empty(),
            "the second root's document is searchable to begin with"
        );

        // The set now holds only the first root — what `set_roots` does at runtime.
        let only_keep = vec![both[0].clone()];
        freshen_blocking_reporting_at(
            &only_keep,
            state.path(),
            std::time::Duration::from_secs(10),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();

        let after = DocIndex::open_or_create_at(&only_keep, state.path()).unwrap();
        assert!(
            after.search("dropterm", 10).unwrap().is_empty(),
            "a dropped root's text is still being served — its documents were carried forward              because the departed label no longer resolves, which is the defect this pins"
        );
        assert!(
            !after.search("keepterm", 10).unwrap().is_empty(),
            "and the root that stayed must be untouched"
        );
        assert!(
            !Manifest::load(state.path())
                .files
                .keys()
                .any(|k| k.starts_with("drop/")),
            "the manifest must not keep entries for a root nobody configured"
        );
    }

    /// One root over `dir`, the shape `index_one_file_locked` builds inline (`store.rs:3073`).
    /// A corpus whose FIRST indexing came through the freshen path must not be left recorded at a
    /// schema version it was never written at.
    ///
    /// `Manifest::default()` records version 1 and `reindex_dirs_at_locked` carried the loaded
    /// version forward as-is, so such a corpus ended up populated at 1 against an
    /// `INDEX_SCHEMA_VERSION` of 9 — `index_is_stale` answered true for it forever, every
    /// `DocIndex::open_or_create_at` logged "written at an older schema version", and nothing ever
    /// cleared it but an explicit `kb index`. A server's startup freshen is exactly this path.
    #[test]
    fn a_first_indexing_through_freshen_records_the_current_schema_version() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "alpha").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();
        assert!(
            matches!(out, PassOutcome::Ran(ref s) if s.added == 1),
            "precondition: the freshen pass is what indexed this corpus: {out:?}"
        );
        let m = Manifest::load(state.path());
        assert_eq!(
            m.index_schema_version, INDEX_SCHEMA_VERSION,
            "the pass wrote the index at the current schema, so that is what it records"
        );
        assert!(
            !index_is_stale(&m),
            "and the corpus is therefore not flagged stale forever"
        );
    }

    /// A walk entry's metadata for a DIRECTORY is a SNAPSHOT on Windows, and that is why
    /// `collect_dir_mtimes` still pays a second stat.
    ///
    /// Written twice wrongly before this. First as "the two sources always agree", to justify
    /// dropping that stat — CI refused it, measuring a child directory 1.76 ms behind a fresh stat.
    /// Then as "on Windows at least one directory always disagrees", which is not an invariant at
    /// all: whether they differ depends on whether anything touched the directory between the
    /// parent's enumeration and the comparison, so it passed once and failed the next run. Both
    /// times I generalised from a single sample.
    ///
    /// So the situation is CONSTRUCTED rather than sampled: enumerate first, modify afterwards,
    /// compare last. On Windows the entry hands back what the parent's enumeration captured and
    /// therefore cannot see the later write; on Unix `walkdir` stats the path when asked, so it
    /// does. Deterministic on both.
    ///
    /// What this does NOT say: a FILE's metadata comes from the enumeration of its own directory —
    /// the read happening at that moment — and a probe found it current on local Windows, on SMB
    /// and on NFS4 including cross-client. The per-file signature work rests on that distinction.
    #[test]
    fn a_walk_entrys_directory_metadata_is_a_snapshot_on_windows() {
        use ignore::WalkBuilder;
        let c = tempfile::tempdir().unwrap();
        let target = c.path().join("sub");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("before.md"), "x").unwrap();

        // Enumerate to completion FIRST, so every entry's cached metadata predates what follows.
        let entries: Vec<_> = WalkBuilder::new(c.path())
            .build()
            .flatten()
            .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .collect();
        let sub = entries
            .iter()
            .find(|e| e.path() == target)
            .expect("the subdirectory is in the walk");

        // Now move the directory's mtime, provably after the enumeration above.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(target.join("after.md"), "y").unwrap();

        let from_entry = sub.metadata().ok().and_then(|m| m.modified().ok());
        let from_path = std::fs::metadata(&target)
            .ok()
            .and_then(|m| m.modified().ok());
        if cfg!(windows) {
            assert_ne!(
                from_entry, from_path,
                "on Windows the entry carries the parent enumeration's snapshot, so it cannot see a                  write that happened afterwards — which is the stale directory mtime that makes the                  second stat in `collect_dir_mtimes` necessary"
            );
        } else {
            assert_eq!(
                from_entry, from_path,
                "on Unix `walkdir` stats the path when asked, so both see the later write"
            );
        }
    }

    /// A question about document names and chunk COUNTS must not read a single chunk's text.
    ///
    /// `iter_chunks` fetches the whole stored record per chunk — body included — so `fd` and `glob`,
    /// which want only `path` and the highest ord, were decompressing every chunk in the corpus.
    /// Measured by the owner at tens of seconds on `E:/`. `path` is a `STRING` field, so its term
    /// dictionary holds exactly one term per document key and the answer is already there.
    ///
    /// The second assertion is the guard against how this can go wrong: tantivy's `doc_freq` counts
    /// documents a reindex DELETED until the segments merge, so a document indexed twice would
    /// report twice its chunks. The count must come from LIVE postings, not from `doc_freq` — and it
    /// is checked against `iter_chunks`, the expensive answer it replaces, rather than against a
    /// hand-written number that would only pin today's chunking.
    #[test]
    fn counting_chunks_per_document_reads_no_stored_record() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "# One\n\nalpha\n").unwrap();
        fs::write(c.path().join("two.md"), "# Two\n\nbravo\n").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        // Reindex one document, so the index carries deleted postings for it.
        fs::write(c.path().join("one.md"), "# One\n\nalpha rewritten\n").unwrap();
        index_dir_at(&roots, state.path(), false).unwrap();

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        let before = stored_fetch_probe::count();
        let counts = idx.doc_chunks().unwrap();
        assert_eq!(
            stored_fetch_probe::count(),
            before,
            "not one stored record may be fetched to answer this"
        );

        // The expensive answer, as the reference: highest ord per path over the live chunk set.
        let mut expected: std::collections::BTreeMap<String, u64> =
            std::collections::BTreeMap::new();
        idx.iter_chunks(|path, ord, _ft, _body| {
            let e = expected.entry(path.to_string()).or_insert(0);
            *e = (*e).max(ord);
        })
        .unwrap();
        let got: std::collections::BTreeMap<String, u64> =
            counts.into_iter().map(|d| (d.key, d.chunks)).collect();
        assert_eq!(
            got, expected,
            "the cheap count must equal the stored-record one, deleted postings and all"
        );
        assert!(
            expected.contains_key("one.md") && expected.contains_key("two.md"),
            "precondition: both documents are in the index: {expected:?}"
        );
    }

    /// The other side of that fix, and the case review found: an EMPTY MANIFEST is not the same
    /// question as an EMPTY INDEX. `manifest.json` and `.glossa/dirsig` are separate files, and
    /// `Manifest::load` answers `default()` for an unparseable one as readily as for a missing one.
    ///
    /// So: an index written at an older schema, a surviving dirsig, and a manifest deleted or
    /// corrupted. The scoped pass diffs against that dirsig and reindexes only the directories that
    /// moved — and if "first indexing" were keyed on the manifest alone it would then stamp the
    /// CURRENT schema on a manifest holding only those directories. Every other document stays at
    /// the old schema's bytes, `index_is_stale` answers false forever, and both the warning and its
    /// only cure (`kb index`) are suppressed. Before the fix this corpus recorded 1, read as stale,
    /// and migrated.
    #[test]
    fn a_lost_manifest_with_a_surviving_dirsig_is_not_a_first_indexing() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::create_dir_all(c.path().join("a")).unwrap();
        fs::create_dir_all(c.path().join("b")).unwrap();
        fs::write(c.path().join("a").join("one.md"), "alpha").unwrap();
        fs::write(c.path().join("b").join("two.md"), "bravo").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        assert!(
            read_dirsig(state.path()).is_some_and(|d| !d.is_empty()),
            "precondition: a dirsig exists"
        );

        fs::remove_file(state.path().join(".glossa").join("manifest.json")).unwrap();
        fs::write(c.path().join("a").join("late.md"), "late").unwrap();

        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();
        assert!(
            matches!(out, PassOutcome::Ran(_)),
            "precondition: the pass ran: {out:?}"
        );

        let m = Manifest::load(state.path());
        assert!(
            !m.files.is_empty(),
            "precondition: the pass repopulated part of the manifest"
        );
        assert_ne!(
            m.index_schema_version, INDEX_SCHEMA_VERSION,
            "a pass that rebuilt only part of the corpus must not certify the whole index at the \
             current schema"
        );
        assert!(
            index_is_stale(&m),
            "so the corpus still reads as stale and `kb index` is still offered"
        );
    }

    /// The owner's decision: a stale-schema corpus still migrates unattended from any CLI command,
    /// exactly as it did before freshness moved. Ending that is defensible and is not this change.
    #[test]
    fn a_stale_schema_corpus_still_migrates_from_the_cli() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "alpha").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let mut m = Manifest::load(state.path());
        m.index_schema_version = INDEX_SCHEMA_VERSION - 1;
        m.save(state.path()).unwrap();

        fs::write(c.path().join("late.md"), "late").unwrap();
        ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).index_schema_version,
            INDEX_SCHEMA_VERSION,
            "a delta on a stale-schema corpus still rebuilds it at the current schema"
        );
    }

    /// The other half of that decision, and the one a naive wrapper gets wrong: today the migration
    /// is only reached BECAUSE a delta sends the call into `index_dir_at`. A quiescent stale corpus
    /// is left alone, and must stay left alone — otherwise `kb grep` on an untouched corpus starts
    /// wiping and rebuilding the index.
    #[test]
    fn a_stale_schema_corpus_with_no_delta_is_left_alone() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "alpha").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let mut m = Manifest::load(state.path());
        m.index_schema_version = INDEX_SCHEMA_VERSION - 1;
        m.save(state.path()).unwrap();

        ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).index_schema_version,
            INDEX_SCHEMA_VERSION - 1,
            "nothing changed on disk, so nothing is rebuilt"
        );
    }

    /// Two roots, the manifest lost, one root then dropped: the dropped root's documents must leave
    /// the index. Before the orphan sweep they stayed searchable for ever — removal on both scan
    /// paths is `manifest.files - next.files`, and a lost manifest names no files, so the diff that
    /// would have dropped them is empty on every future pass.
    ///
    /// Run twice. With the dirsig still there, the lost manifest is recognisable by it; with the
    /// dirsig gone too, that proxy says "first pass" and only the index's own document count
    /// separates the two. Both must recover, or recovery depends on which sidecar was unlucky.
    #[test]
    fn a_dropped_root_loses_its_documents_even_when_the_manifest_was_lost() {
        use crate::root::Root;
        fn case(also_drop_dirsig: bool) {
            let keep = tempfile::tempdir().unwrap();
            let drop_me = tempfile::tempdir().unwrap();
            let state = tempfile::tempdir().unwrap();
            fs::write(keep.path().join("k.md"), "# K\n\nkeepterm\n").unwrap();
            fs::write(drop_me.path().join("d.md"), "# D\n\ndropterm\n").unwrap();

            let both = vec![
                Root {
                    label: "keep".into(),
                    path: keep.path().into(),
                },
                Root {
                    label: "gone".into(),
                    path: drop_me.path().into(),
                },
            ];
            index_dir_at(&both, state.path(), false).unwrap();
            let idx = DocIndex::open_or_create_at(&both, state.path()).unwrap();
            assert!(
                !idx.search("dropterm", 10).unwrap().is_empty(),
                "the test needs the root it is about to drop to be indexed first"
            );
            drop(idx);

            // The manifest goes the way `Manifest::load` cannot distinguish from a first pass.
            fs::remove_file(state.path().join(".glossa").join("manifest.json")).unwrap();
            if also_drop_dirsig {
                let _ = fs::remove_file(state.path().join(".glossa").join("dirsig"));
            }

            let only_keep = vec![Root {
                label: "keep".into(),
                path: keep.path().into(),
            }];
            let stats = ensure_fresh_at(&only_keep, state.path()).unwrap();

            let after = DocIndex::open_or_create_at(&only_keep, state.path()).unwrap();
            assert!(
                after.search("dropterm", 10).unwrap().is_empty(),
                "a dropped root still serves its documents (dirsig dropped: {also_drop_dirsig}): \
                 {stats:?}"
            );
            assert!(
                !after.search("keepterm", 10).unwrap().is_empty(),
                "and the root that stayed must still be searchable: {stats:?}"
            );
            assert!(
                Manifest::load(state.path())
                    .files
                    .keys()
                    .all(|k| k.starts_with("keep/")),
                "the rebuilt manifest names only the configured root"
            );
        }
        case(false);
        case(true);
    }

    /// A lost manifest beside a root that lists NOTHING must refuse the rebuild, not wipe the index.
    ///
    /// This is the defect the first version of this test found, and it is bigger than the orphan
    /// problem it was written for. A lost manifest reads as a SCHEMA MIGRATION — `Manifest::load`
    /// answers a deleted file with the default, whose version is 1 against a current 9 — and the
    /// migration removes the index directory and re-extracts whatever is mounted. The two guards
    /// that exist to stop exactly that both read "was this root populated?" out of `stored.files`,
    /// which is empty precisely because the manifest was lost. So the one state where a rebuild is
    /// least intended was the one that reached them switched off.
    #[test]
    fn a_lost_manifest_beside_an_empty_root_refuses_instead_of_wiping() {
        use crate::root::Root;
        let live = tempfile::tempdir().unwrap();
        let share = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(live.path().join("l.md"), "# L\n\nliveterm\n").unwrap();
        fs::write(share.path().join("s.md"), "# S\n\nshareterm\n").unwrap();

        let roots = vec![
            Root {
                label: "live".into(),
                path: live.path().into(),
            },
            Root {
                label: "share".into(),
                path: share.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), false).unwrap();

        // The manifest goes, and the share comes back mounted but empty.
        fs::remove_file(state.path().join(".glossa").join("manifest.json")).unwrap();
        fs::remove_file(share.path().join("s.md")).unwrap();

        let err = index_dir_at(&roots, state.path(), false)
            .expect_err("a rebuild that would drop an emptied root's documents must be refused");
        assert!(
            err.to_string().contains("share"),
            "the refusal must name the root it is protecting: {err}"
        );

        let after = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            !after.search("shareterm", 10).unwrap().is_empty(),
            "the refused rebuild must leave the index alone"
        );
        assert!(
            !after.search("liveterm", 10).unwrap().is_empty(),
            "including the root that is perfectly healthy"
        );
    }

    /// The sweep must not fire on a FIRST pass, which arrives looking exactly like a lost manifest —
    /// no files, no identity — and differs only in that the index holds nothing yet. If the two were
    /// confused in this direction the cost would be invisible rather than loud: a first pass would
    /// spend a term-dictionary scan finding nothing to delete.
    #[test]
    fn a_first_pass_is_not_mistaken_for_a_lost_manifest() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        fs::write(corpus.path().join("a.md"), "# A\n\nfirstterm\n").unwrap();
        let roots = [Root {
            label: "docs".into(),
            path: corpus.path().into(),
        }];
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        assert_eq!(stats.added, 1);
        assert_eq!(
            stats.removed, 0,
            "a first pass has nothing to sweep: {stats:?}"
        );
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(!idx.search("firstterm", 10).unwrap().is_empty());
    }

    /// The contradiction is "reads empty WHILE claiming a size", and both halves matter.
    ///
    /// These are the negative cases, and they carry the regression risk: if a genuinely empty
    /// document counted, every empty file in a corpus would be re-read on every pass for ever, and
    /// the permanent-skip rule that exists to stop exactly that would be gone. The positive case —
    /// `stat` reporting a size while a read yields nothing — is a cloud placeholder, a filter
    /// holding the file, or a share answering short, and none of those can be fabricated portably
    /// in a unit test; it is pinned by the doc comment and by the production log that prompted it.
    #[test]
    fn an_empty_read_is_a_contradiction_only_when_the_file_claims_a_size() {
        let d = tempfile::tempdir().unwrap();
        let readable = d.path().join("a.md");
        fs::write(&readable, b"# A\n\nhello\n").unwrap();
        let genuinely_empty = d.path().join("b.md");
        fs::write(&genuinely_empty, b"").unwrap();

        assert!(
            !reads_empty_despite_size(&readable),
            "a file that reads back is not a contradiction"
        );
        assert!(
            !reads_empty_despite_size(&genuinely_empty),
            "a truly empty file is empty, not lying — it must stay a permanent skip"
        );
        assert!(
            !reads_empty_despite_size(&d.path().join("missing.md")),
            "a path that does not exist is NotFound, which `is_transient` already judges"
        );
    }

    /// A LOST manifest beside a live dirsig is not a first pass, and the difference decides whether
    /// the corpus heals. `Manifest::load` answers a deleted or unparsable file with the default, so
    /// such a state has an empty file list and an empty recorded identity — which is exactly what a
    /// genuine first pass looks like. Take the first-pass exemption there and the scoped pass diffs
    /// a dirsig that says every directory is unchanged, indexes nothing, and records the current
    /// root set as verified: the documents stay in the index with nothing tracking them, until some
    /// directory's mtime happens to move. The dirsig is what tells the two apart.
    #[test]
    fn a_lost_manifest_beside_a_live_dirsig_is_rebuilt_not_mistaken_for_a_first_pass() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "alpha").unwrap();
        fs::write(c.path().join("two.md"), "bravo").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: "docs".into(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), false).unwrap();
        assert_eq!(Manifest::load(state.path()).files.len(), 2);
        assert!(
            read_dirsig(state.path()).is_some_and(|m| !m.is_empty()),
            "the test needs a populated dirsig to sit beside the lost manifest"
        );

        fs::remove_file(state.path().join(".glossa").join("manifest.json")).unwrap();
        assert!(Manifest::load(state.path()).files.is_empty());

        let stats = ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            2,
            "the pass must walk and rebuild what the manifest lost: {stats:?}"
        );
    }

    /// An unmounted share answers `NotFound` for every document under it. The guard that turns that
    /// into a HOLD rather than a mass delete lives in the locked pass, so the wrapper must still
    /// reach it — and must not record that it looked, because a hold expects a next pass.
    ///
    /// The share is modelled by emptying the root IN PLACE, which is what an unmount looks like:
    /// the path is the one the manifest recorded and its contents are gone. Aiming the label at a
    /// different empty directory is a RE-POINT, and a re-point is deliberately NOT held — the
    /// signatures taken in the old directory are not evidence about the new one.
    #[test]
    fn an_empty_mount_hold_still_reaches_the_locked_pass() {
        use crate::root::Root;
        let c = tempfile::tempdir().unwrap();
        fs::write(c.path().join("one.md"), "alpha").unwrap();
        fs::write(c.path().join("two.md"), "bravo").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: c.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(Manifest::load(state.path()).files.len(), 2);

        fs::remove_file(c.path().join("one.md")).unwrap();
        fs::remove_file(c.path().join("two.md")).unwrap();
        let stats = ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            2,
            "an unmounted root removes NOTHING: {stats:?}"
        );
        assert!(
            stats.unsettled_holds > 0,
            "the root is HELD, which is what keeps the next pass re-diffing it: {stats:?}"
        );
    }

    fn one_root(dir: &std::path::Path) -> Vec<crate::root::Root> {
        vec![crate::root::Root {
            label: String::new(),
            path: dir.to_path_buf(),
        }]
    }

    /// A corpus of `(name, approximate byte size)` documents, indexed so a batch has prior state to
    /// replace.
    fn batch_corpus(dir: &std::path::Path, docs: &[(&str, usize)]) {
        for (name, size) in docs {
            let body = format!(
                "# {name}\n\n{}\n",
                "alpha beta gamma ".repeat(size / 17 + 1)
            );
            fs::write(dir.join(name), body).unwrap();
        }
        index_dir(dir, true).unwrap();
    }

    fn searchable(dir: &std::path::Path, needle: &str, rel: &str) -> bool {
        let idx = DocIndex::open_or_create(dir).unwrap();
        idx.search(needle, 50)
            .unwrap()
            .iter()
            .any(|h| h.path == rel)
    }

    /// A batch is ONE commit and ONE manifest save. A loop over `index_one_file_locked_at` pays a
    /// writer, a commit and a full manifest rewrite per document; at 100k documents that is roughly
    /// 76 MB of work to record one edited file (measured 2026-12-22), and it leaves every other
    /// assertion about a batch green. The save COUNT is the whole point of this test.
    #[test]
    fn a_document_batch_commits_once_for_the_whole_set() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100), ("b.md", 100), ("c.md", 100)]);
        for n in ["a.md", "b.md", "c.md"] {
            fs::write(dir.path().join(n), format!("# {n}\n\ndelta epsilon\n")).unwrap();
        }
        let rels: Vec<String> = ["a.md", "b.md", "c.md"]
            .iter()
            .map(|s| s.to_string())
            .collect();

        let out = index_documents_locked_at(&one_root(dir.path()), dir.path(), &rels).unwrap();

        let mut indexed = out.indexed.clone();
        indexed.sort();
        assert_eq!(indexed, vec!["a.md", "b.md", "c.md"], "all three indexed");
        assert_eq!(
            out.manifest_saves, 1,
            "one manifest save for the whole batch, not one per document"
        );
        for n in ["a.md", "b.md", "c.md"] {
            assert!(
                searchable(dir.path(), "delta", n),
                "{n} carries its new text"
            );
        }
    }

    #[test]
    fn a_batch_indexes_a_duplicate_rel_once_and_an_empty_batch_touches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100)]);

        let dup = index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &["a.md".to_string(), "a.md".to_string()],
        )
        .unwrap();
        assert_eq!(dup.indexed, vec!["a.md"], "a duplicate rel is indexed once");

        let empty = index_documents_locked_at(&one_root(dir.path()), dir.path(), &[]).unwrap();
        assert_eq!(
            empty.manifest_saves, 0,
            "an empty batch writes no manifest, opens no writer and commits nothing"
        );
        assert!(
            empty.indexed.is_empty() && empty.removed.is_empty() && empty.refused.is_empty(),
            "an empty batch reports nothing: {empty:?}"
        );
    }

    /// The commonest stale hit is a rename or a deletion, so `stat` fails. Absent is a DELETE, and
    /// one absent file never fails the batch around it.
    #[test]
    fn an_absent_file_in_a_batch_is_removed_and_does_not_fail_its_neighbours() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100), ("b.md", 100)]);
        fs::remove_file(dir.path().join("b.md")).unwrap();

        let out = index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &["a.md".to_string(), "b.md".to_string()],
        )
        .unwrap();

        assert_eq!(out.indexed, vec!["a.md"], "the present file is indexed");
        assert_eq!(
            out.removed,
            vec!["b.md"],
            "the absent one is removed, not an error"
        );
        assert!(
            searchable(dir.path(), "alpha", "a.md"),
            "its neighbour survives"
        );
        assert!(
            !searchable(dir.path(), "alpha", "b.md"),
            "the absent one is gone from the index"
        );
        assert!(
            !crate::index::manifest::Manifest::load(dir.path())
                .files
                .contains_key("b.md"),
            "and gone from the manifest"
        );
    }

    /// A TRANSIENT stat failure must not delete. This is the network-share case, which is the
    /// measured target environment: a blip is ordinary there, and since a SEARCH now submits
    /// `Documents` jobs for whatever looks stale, treating a blip as a deletion would let a query
    /// The co-located default is the case the FIRST version of this guard missed: `state_base`
    /// equals the single root, so `.glossa` sits inside the corpus and "the root has at least one
    /// entry" stays true of a corpus whose documents have all gone. The guard has to ignore
    /// `.glossa`, or it never fires in the configuration almost everyone runs.
    #[test]
    fn an_emptied_co_located_corpus_holds_its_documents_instead_of_deleting_them() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100), ("b.md", 100)]);
        // The documents are gone but `.glossa` remains, exactly as an emptied share would look.
        for n in ["a.md", "b.md"] {
            fs::remove_file(dir.path().join(n)).unwrap();
        }
        assert!(
            dir.path().join(".glossa").is_dir(),
            "sanity: the state dir is inside the root, which is what makes this the hard case"
        );

        let out = index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &["a.md".to_string(), "b.md".to_string()],
        )
        .unwrap();

        let mut held = out.held.clone();
        held.sort();
        assert_eq!(held, vec!["a.md", "b.md"], "both held: {out:?}");
        assert!(out.removed.is_empty(), "nothing deleted: {out:?}");
    }

    /// remove documents from the index — the one direction with no recovery. `scan_delta_at`
    /// The case that would have cost a whole corpus: an unmounted share answers `NotFound` for
    /// every document under it, and a single search submits them all as a `Documents` job. Without
    /// the root check, that one query empties the index. `scan_delta_at` holds a root back on
    /// exactly this; so does the batch.
    #[test]
    fn an_unreadable_root_holds_every_document_instead_of_deleting_them() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("corpus");
        std::fs::create_dir_all(&root).unwrap();
        for n in ["a.md", "b.md"] {
            fs::write(
                root.join(n),
                format!(
                    "# {n}

alpha beta
"
                ),
            )
            .unwrap();
        }
        let roots = vec![crate::root::Root {
            label: String::new(),
            path: root.clone(),
        }];
        index_dir_at(&roots, dir.path(), true).unwrap();

        // Stand in for an unmounted share: the root is gone, so every document under it reads as
        // NotFound — and the root itself is unreadable, which is the signal that distinguishes this
        // from two genuine deletions.
        std::fs::remove_dir_all(&root).unwrap();

        let out = index_documents_locked_at(
            &roots,
            dir.path(),
            &["a.md".to_string(), "b.md".to_string()],
        )
        .unwrap();

        let mut held = out.held.clone();
        held.sort();
        assert_eq!(held, vec!["a.md", "b.md"], "both held: {out:?}");
        assert!(
            out.removed.is_empty(),
            "an unavailable root removes NOTHING: {out:?}"
        );
        let m = crate::index::manifest::Manifest::load(dir.path());
        assert!(
            m.files.contains_key("a.md") && m.files.contains_key("b.md"),
            "and both keep their manifest signatures"
        );
    }

    /// already carries such a document forward; so does this.
    #[test]
    fn a_transient_stat_failure_holds_the_document_instead_of_deleting_it() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100), ("b.md", 100)]);
        let abs = dir.path().join("b.md");
        read_fault::arm_stat(&abs, 1, std::io::ErrorKind::TimedOut, None);

        let out = index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &["a.md".to_string(), "b.md".to_string()],
        )
        .unwrap();

        assert_eq!(
            out.held,
            vec!["b.md"],
            "the blip is held, not a delete: {out:?}"
        );
        assert!(out.removed.is_empty(), "nothing was removed: {out:?}");
        assert!(
            searchable(dir.path(), "alpha", "b.md"),
            "it is still in the index"
        );
        assert!(
            crate::index::manifest::Manifest::load(dir.path())
                .files
                .contains_key("b.md"),
            "and still in the manifest, so the next pass re-stats it"
        );
    }

    /// `rel` reaches this function from the agent-facing `index` tool and from
    /// `lazy_reindex_if_changed`, so it is a trust boundary. Notes share this index and its `path`
    /// field, so a note reaching a DOCUMENT batch would be deleted by the absent-is-a-DELETE rule
    /// above — the guard belongs here, at the primitive, not at each of the eight callers.
    #[test]
    fn a_batch_refuses_a_rel_that_escapes_the_corpus_or_names_a_note() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100)]);
        let outside = dir.path().parent().unwrap().join("outside-the-corpus.md");
        fs::write(&outside, "# Outside\n\nalpha\n").unwrap();

        fs::create_dir_all(dir.path().join(".glossa").join("notes")).unwrap();
        fs::write(
            dir.path().join(".glossa").join("notes").join("n1.md"),
            "a note mentioning gamma\n",
        )
        .unwrap();
        reindex_note_locked(dir.path(), "n1.md").unwrap();

        let out = index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &[
                "../outside-the-corpus.md".to_string(),
                "n1.md".to_string(),
                "a.md".to_string(),
            ],
        )
        .unwrap();

        let mut refused = out.refused.clone();
        refused.sort();
        assert_eq!(
            refused,
            vec!["../outside-the-corpus.md", "n1.md"],
            "the escaping path and the note are refused: {out:?}"
        );
        assert_eq!(
            out.indexed,
            vec!["a.md"],
            "the legitimate document still runs"
        );
        assert!(out.removed.is_empty(), "nothing was deleted: {out:?}");
        assert!(
            searchable(dir.path(), "gamma", "n1.md"),
            "the note is still in the index"
        );
        assert!(
            outside.exists(),
            "the file outside the corpus was not touched"
        );
    }

    /// A denylist here is wrong on Windows, which is this project's primary platform. `C:x.md` is
    /// drive-RELATIVE: it carries a `Prefix` but no `RootDir`, so `is_absolute()` is false and it
    /// has no `..` — yet `Path::join` discards the base when the joined path has a prefix, so
    /// `notes_dir.join("C:x.md")` is `C:x.md`. `\x.md` escapes the same way (a `RootDir` with no
    /// prefix is not absolute on Windows either, and joining it yields the base's drive root).
    /// Every legitimate key is a chain of plain components, so the test is an allowlist.
    #[test]
    fn a_document_key_must_be_plain_components_all_the_way_down() {
        for ok in ["a.md", "sub/dir/a.md", "a b/c.md"] {
            assert!(is_corpus_relative_key(ok), "{ok} is a legitimate key");
        }
        let mut bad = vec!["", "../a.md", "sub/../../a.md", "/a.md"];
        // A drive prefix is a `Prefix` component on Windows and an ordinary name on Unix, so these
        // two are only rejectable where they are dangerous.
        if cfg!(windows) {
            bad.extend(["C:x.md", "C:/Windows/system.ini"]);
        }
        for bad in bad {
            assert!(
                !is_corpus_relative_key(bad),
                "{bad} must not be accepted as a key under a root"
            );
        }
    }

    /// The shape check alone validates a DIFFERENT string from the one that gets joined.
    /// `doc_file_in` splits a labelled key at its first `/` and joins only the remainder, so
    /// `docs/C:/Windows/system.ini` passes as a whole — a drive letter is a `Prefix` only at the
    /// start of a path and an ordinary component mid-path — while its remainder replaces the root.
    /// `docs//etc/passwd` is the same trick without a drive, since `components()` collapses the
    /// doubled separator. The batch must therefore validate the RESOLVED path, the way
    /// `tools::resolved_corpus_file` already does.
    #[test]
    fn a_batch_refuses_a_labelled_key_whose_remainder_escapes_its_root() {
        let dir = tempfile::tempdir().unwrap();
        let docs = dir.path().join("docs");
        fs::create_dir_all(&docs).unwrap();
        fs::write(docs.join("a.md"), "# A\n\nalpha beta\n").unwrap();
        let roots = vec![
            crate::root::Root {
                label: "docs".into(),
                path: docs.clone(),
            },
            crate::root::Root {
                label: "other".into(),
                path: dir.path().join("other"),
            },
        ];
        fs::create_dir_all(dir.path().join("other")).unwrap();
        index_dir_at(&roots, dir.path(), true).unwrap();

        let out = index_documents_locked_at(
            &roots,
            dir.path(),
            &[
                "docs//etc/passwd".to_string(),
                "docs/../../escape.md".to_string(),
                "docs/a.md".to_string(),
            ],
        )
        .unwrap();

        let mut refused = out.refused.clone();
        refused.sort();
        assert_eq!(
            refused,
            vec!["docs/../../escape.md", "docs//etc/passwd"],
            "every key whose RESOLVED path leaves its root is refused: {out:?}"
        );
        assert_eq!(
            out.indexed,
            vec!["docs/a.md"],
            "the real labelled document still runs"
        );
        assert!(out.removed.is_empty(), "nothing was deleted: {out:?}");
    }

    /// A document's graph rebuild is now one transaction, and the document's outgoing `REFERENCES`
    /// are deliberately NOT inside it: the pass resolves every document's links at its end, against
    /// the complete post-pass file set (`next.files`), because a link to a document indexed later in
    /// the same pass cannot resolve against a half-built set. This pins the pairing — the
    /// transactional delete drops the old REFERENCES, the end-of-pass resolve writes only the ones
    /// the files still carry — so a link removed from a document does not survive a reindex.
    #[cfg(feature = "graph")]
    #[test]
    fn a_reference_deleted_from_a_document_does_not_survive_a_freshness_pass() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("b.md"), "# B\n\ntarget document\n").unwrap();
        fs::write(dir.path().join("a.md"), "# A\n\nsee [B](b.md) for more\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        let refs_from_a = |label: &str| -> usize {
            let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
            let n = g
                .all_edges()
                .unwrap()
                .into_iter()
                .filter(|e| e.edge_type == "REFERENCES" && e.from == "a.md")
                .count();
            eprintln!("{label}: {n} REFERENCES from a.md");
            n
        };
        assert_eq!(refs_from_a("before"), 1, "sanity: the link was resolved");

        fs::write(dir.path().join("a.md"), "# A\n\nno link any more\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        assert_eq!(
            refs_from_a("after"),
            0,
            "the edge for a deleted link is gone — nothing else removes a REFERENCES edge, so a \
             delete that leaked here would leak permanently"
        );
    }

    /// Write a note under `.glossa/notes` and index it the single-note way.
    fn seed_note(dir: &std::path::Path, rel: &str, body: &str) {
        fs::create_dir_all(dir.join(".glossa").join("notes")).unwrap();
        fs::write(dir.join(".glossa").join("notes").join(rel), body).unwrap();
        reindex_note_locked(dir, rel).unwrap();
    }

    #[test]
    fn a_note_batch_commits_once_and_records_every_signature() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100)]);
        fs::create_dir_all(dir.path().join(".glossa").join("notes")).unwrap();
        for (rel, body) in [
            ("n1.md", "note one about zeta\n"),
            ("n2.md", "note two about zeta\n"),
        ] {
            fs::write(dir.path().join(".glossa").join("notes").join(rel), body).unwrap();
        }

        let out = reindex_notes_locked_at(dir.path(), &["n1.md".to_string(), "n2.md".to_string()])
            .unwrap();
        assert_eq!(out.manifest_saves, 1, "one manifest save for the whole set");

        let mut indexed = out.indexed.clone();
        indexed.sort();
        assert_eq!(indexed, vec!["n1.md", "n2.md"], "both notes indexed");
        let m = crate::index::manifest::Manifest::load(dir.path());
        for rel in ["n1.md", "n2.md"] {
            assert!(m.notes.contains_key(rel), "{rel} has a recorded signature");
            assert!(searchable(dir.path(), "zeta", rel), "{rel} is searchable");
        }
    }

    /// Removal is NEW behaviour: `reindex_note_locked` returns `Ok(None)` for an absent note and
    /// never deletes, so a note deleted from disk stayed in the index until a full pass.
    #[test]
    fn an_absent_note_in_a_batch_is_removed_from_the_index_and_from_manifest_notes() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100)]);
        seed_note(dir.path(), "n1.md", "note one about zeta\n");
        seed_note(dir.path(), "n2.md", "note two about zeta\n");
        fs::remove_file(dir.path().join(".glossa").join("notes").join("n2.md")).unwrap();

        let out = reindex_notes_locked_at(dir.path(), &["n1.md".to_string(), "n2.md".to_string()])
            .unwrap();

        assert_eq!(out.indexed, vec!["n1.md"], "the present note is reindexed");
        assert_eq!(out.removed, vec!["n2.md"], "the absent one is removed");
        assert!(
            searchable(dir.path(), "zeta", "n1.md"),
            "its neighbour survives"
        );
        assert!(
            !searchable(dir.path(), "zeta", "n2.md"),
            "the absent note is gone from the index"
        );
        assert!(
            !crate::index::manifest::Manifest::load(dir.path())
                .notes
                .contains_key("n2.md"),
            "and gone from manifest.notes"
        );
    }

    /// The mirror of the document batch's guard: notes and documents share this index and its
    /// `path` field, so neither batch may reach into the other's namespace.
    #[test]
    fn a_note_batch_refuses_a_rel_that_names_a_corpus_document() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(dir.path(), &[("a.md", 100)]);
        seed_note(dir.path(), "n1.md", "note one about zeta\n");

        let out = reindex_notes_locked_at(
            dir.path(),
            &[
                "a.md".to_string(),
                "../escape.md".to_string(),
                "n1.md".to_string(),
            ],
        )
        .unwrap();

        let mut refused = out.refused.clone();
        refused.sort();
        assert_eq!(
            refused,
            vec!["../escape.md", "a.md"],
            "the corpus document and the escaping path are refused: {out:?}"
        );
        assert_eq!(out.indexed, vec!["n1.md"], "the real note still runs");
        assert!(
            searchable(dir.path(), "alpha", "a.md"),
            "the corpus document is untouched"
        );
    }

    /// Per-file extraction is linear in size (380 ms at 1 MiB, 8.4 s at 16 MiB, measured
    /// 2026-11-10). With one large document among several, an arbitrary order can spend a whole
    /// search budget on it and refresh NOTHING; ascending order refreshes the rest and leaves the
    /// large one to finish just after the deadline. Same work, same commit, a different number of
    /// hits saved.
    #[test]
    fn a_batch_extracts_in_ascending_file_size() {
        let dir = tempfile::tempdir().unwrap();
        batch_corpus(
            dir.path(),
            &[("big.md", 64000), ("small.md", 1000), ("mid.md", 8000)],
        );

        BATCH_ORDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        index_documents_locked_at(
            &one_root(dir.path()),
            dir.path(),
            &[
                "big.md".to_string(),
                "small.md".to_string(),
                "mid.md".to_string(),
            ],
        )
        .unwrap();

        // Filtered to this test's own documents. `BATCH_ORDER` is process-global and tests run in
        // parallel, so a sibling batch's documents land in it between the `clear` above and this
        // read. The property under test is the order of THESE three, not that nothing else ran.
        let mine = ["small.md", "mid.md", "big.md"];
        let seen: Vec<String> = BATCH_ORDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            // `String::as_str` by its full path: `tantivy::schema::Value` is in scope in this file
            // and its own `as_str` (returning `Option<&str>`) wins plain method resolution here.
            .filter(|r| mine.contains(&String::as_str(r)))
            .cloned()
            .collect();
        assert_eq!(
            seen, mine,
            "extraction runs smallest-first regardless of the order asked for"
        );
    }

    #[test]
    fn index_dir_writes_dirsig_matching_current_tree() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("a.md");
        std::fs::write(&doc, b"# A\nhello\n").unwrap();
        // Aged before indexing, not after: both maps compared below exclude files younger than
        // `FRESH_WINDOW_SECS` from the fold, so with a freshly-written file the assertion holds
        // only while BOTH land inside the same ten seconds — which a loaded runner can split.
        // Aging it first puts the file in both folds and makes the comparison deterministic.
        // (Aging it AFTER indexing would move the mtime the manifest recorded and make the file
        // genuinely changed.)
        age(&doc, 3600);
        index_dir(dir.path(), false).unwrap();
        assert_eq!(
            read_dirsig(dir.path()),
            Some(dir_mtime_map(dir.path()).unwrap()),
            "after indexing, the persisted map equals the current directory map"
        );
    }

    #[test]
    fn dirsig_map_roundtrips_and_migrates_from_u64() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nhello\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        // After indexing, dirsig holds the current map.
        assert_eq!(
            read_dirsig(dir.path()),
            Some(dir_mtime_map(dir.path()).unwrap())
        );
        // A legacy u64 dirsig file is treated as "no snapshot" (migration).
        std::fs::write(dir.path().join(".glossa").join("dirsig"), b"12345").unwrap();
        assert_eq!(read_dirsig(dir.path()), None, "legacy u64 dirsig -> None");
        // And the shape written before the VALUE became a struct: a well-formed map of bare
        // numbers. The scalar above fails to parse as a map whatever the value type is, so it
        // cannot stand in for this case.
        std::fs::write(
            dir.path().join(".glossa").join("dirsig"),
            br#"{"c:":1700000000000000000,"c:sub":1700000001000000000}"#,
        )
        .unwrap();
        assert_eq!(
            read_dirsig(dir.path()),
            None,
            "a pre-struct dirsig reads as absent, so the next pass re-diffs rather than \
             misreading a number as a signature"
        );
    }

    /// What an absent dirsig actually BUYS, which nothing pinned before: the upgrade path. An
    /// upgraded binary meets a state directory whose dirsig it cannot parse, so `read_dirsig`
    /// answers `None` and every corpus directory lands in `added`. The pass must RE-DIFF those
    /// directories and re-extract NOTHING — the manifest and the index are intact, only the
    /// signature is unreadable.
    ///
    /// The file is aged BEFORE indexing, not after: aging it afterwards moves the mtime the
    /// manifest recorded, which would make the file genuinely changed and defeat the assertion.
    #[test]
    fn an_absent_dirsig_re_diffs_without_re_extracting() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let doc = a.path().join("seed.md");
        std::fs::write(&doc, "# Seed\nbody\n").unwrap();
        let past = filetime::FileTime::from_unix_time(now_secs() as i64 - 3600, 0);
        filetime::set_file_mtime(&doc, past).unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        let first = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(first.added, 1, "precondition: the seed was indexed");

        // The state an upgraded binary meets: manifest and index intact, signature unreadable.
        std::fs::remove_file(state.path().join(".glossa").join("dirsig")).unwrap();
        let _ = rescan_probe::take();

        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap();
        match out {
            PassOutcome::Ran(s) => {
                assert_eq!(
                    s.added, 0,
                    "an absent signature must not re-extract anything"
                );
                assert_eq!(s.removed, 0, "nothing was deleted from the corpus");
            }
            other => panic!("expected a pass that re-diffs, got {other:?}"),
        }
        assert!(
            !rescan_probe::take().is_empty(),
            "the pass must actually re-diff the corpus directories, not skip them"
        );
        assert!(
            read_dirsig(state.path()).is_some(),
            "the pass must leave a readable signature behind, or every later pass repeats this"
        );
    }

    /// The upgrade's re-diff spreads over many passes, so a line per pass would repeat for as long
    /// as the spread takes and read like a fault. One line per state directory, on the first pass
    /// that finds no readable signature.
    ///
    /// Two state directories, because the gate must be keyed by directory and not by process: a
    /// server serving several roots has a signature per root, and a process-global `Once` would
    /// silence every root after the first.
    #[test]
    fn the_upgrade_announces_itself_once_per_state_dir() {
        use crate::root::Root;
        let pass = |roots: &[Root], state: &Path| {
            freshen_blocking_reporting_at(
                roots,
                state,
                std::time::Duration::from_secs(5),
                DiscoveryBudget::Unbounded,
                None,
            )
            .unwrap()
        };
        let mut states = Vec::new();
        for _ in 0..2 {
            let a = tempfile::tempdir().unwrap();
            std::fs::write(a.path().join("seed.md"), "# Seed\nbody\n").unwrap();
            let state = tempfile::tempdir().unwrap();
            let roots = [Root {
                label: String::new(),
                path: a.path().into(),
            }];
            index_dir_at(&roots, state.path(), true).unwrap();
            std::fs::remove_file(state.path().join(".glossa").join("dirsig")).unwrap();
            states.push((a, state, roots));
        }

        for (_, state, roots) in &states {
            // Two passes, both meeting an absent signature, with nothing reading a readable one in
            // between — so both are the SAME episode and only the first may speak. The first pass
            // writes a signature, so it is removed again to put the second in the same state.
            // (`the_upgrade_announces_again_after_a_readable_signature_came_back` covers the other
            // half: once a readable signature IS observed, the next absence is a new episode.)
            pass(roots, state.path());
            std::fs::remove_file(state.path().join(".glossa").join("dirsig")).unwrap();
            pass(roots, state.path());
            assert_eq!(
                announce_probe::count(state.path()),
                1,
                "the upgrade must announce itself once, not once per pass"
            );
        }
        assert_ne!(
            states[0].1.path(),
            states[1].1.path(),
            "precondition: two distinct state directories, each announced on its own"
        );
    }

    /// Once per EPISODE, not once per process. A permanently unreadable signature is a real state —
    /// two binaries sharing one state directory rewrite each other's format — and an operator
    /// diagnosing the resulting perpetual re-diff must not be left with one line from hours ago.
    #[test]
    fn the_upgrade_announces_again_after_a_readable_signature_came_back() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("seed.md"), "# Seed\nbody\n").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let dirsig = state.path().join(".glossa").join("dirsig");
        let pass = || {
            freshen_blocking_reporting_at(
                &roots,
                state.path(),
                std::time::Duration::from_secs(5),
                DiscoveryBudget::Unbounded,
                None,
            )
            .unwrap()
        };

        std::fs::remove_file(&dirsig).unwrap();
        pass(); // announces, and writes a signature back
        assert!(
            dirsig.is_file(),
            "precondition: the pass restored a signature"
        );
        pass(); // a readable signature: the episode is over
        std::fs::remove_file(&dirsig).unwrap();
        pass(); // a NEW episode, and it must say so

        assert_eq!(
            announce_probe::count(state.path()),
            2,
            "a second episode of absence must announce itself rather than inherit the first one's \
             silence"
        );
    }

    /// The property the whole design exists for: a background pass, on its own, makes an in-place
    /// edit searchable. No `read` of the document, no `--force` — before this change `search` kept
    /// answering with the old text forever, because no directory entry moves when a file's content
    /// is rewritten and the signature was built from directory mtimes alone.
    #[test]
    fn a_freshness_pass_finds_text_edited_in_place() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let doc = a.path().join("alpha.md");
        std::fs::write(&doc, "# Alpha\nalpha original body\n").unwrap();
        age(&doc, 7200);
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        assert_eq!(
            index_dir_at(&roots, state.path(), true).unwrap().added,
            1,
            "precondition: the original text was indexed"
        );
        let dirs_before = dir_mtime_map_at(&roots, state.path()).unwrap();

        std::fs::write(&doc, "# Alpha\nalpha rewritten body, a little longer\n").unwrap();
        age(&doc, 3600);
        assert_eq!(
            dirs_before.get("c:").unwrap().mtime_nanos,
            dir_mtime_map_at(&roots, state.path())
                .unwrap()
                .get("c:")
                .unwrap()
                .mtime_nanos,
            "precondition: the edit moved no directory entry, so the old signature could not see it"
        );

        match freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Unbounded,
            None,
        )
        .unwrap()
        {
            PassOutcome::Ran(_) => {}
            other => panic!("expected the pass to run, got {other:?}"),
        }

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("rewritten", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("alpha.md")),
            "the pass alone must make the new text searchable"
        );
        assert!(
            idx.search("original", 10).unwrap().is_empty(),
            "and must not leave the old text behind"
        );
    }

    /// The CLI pass must settle its signature from the map it diffed AGAINST, which means walking
    /// that map once, before the delta.
    ///
    /// Before this, both of `index_dir_at_locked`'s write sites walked their own map AFTER the
    /// delta. With the fold in place that is a LOSS, not a delay: a file edited after
    /// `scan_delta_at` read its `file_sig` but before the map walk reached its directory has its
    /// new state folded into the STORED signature while the manifest keeps the old one — the next
    /// pass compares equal, answers `Fresh`, and the edit is invisible until something else moves
    /// in that directory. `reindex_dirs_at_locked` already takes its caller's map for this reason.
    #[test]
    fn the_cli_pass_walks_the_directory_map_once_and_before_its_delta() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let doc = a.path().join("seed.md");
        std::fs::write(&doc, "# Seed\nbody\n").unwrap();
        age(&doc, 3600);
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        let _ = pass_order_probe::take();

        let stats = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(stats.added, 1, "precondition: the pass had work to do");
        assert_eq!(
            pass_order_probe::take(),
            vec!["map", "delta"],
            "the directory map is walked exactly once, and before the delta it is settled against"
        );
    }

    /// The case the directory mtime cannot see, and the reason this whole change exists: a file
    /// rewritten in place moves no directory entry, so `mtime_nanos` must stay put while the fold
    /// moves. Asserting that `mtime_nanos` is UNCHANGED is half the test — if it moved, the
    /// fixture is exercising an add or a rename, not an in-place edit.
    #[test]
    fn the_file_fold_moves_for_an_in_place_edit() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("a.md");
        std::fs::write(&doc, "# A\nfirst body\n").unwrap();
        age(&doc, 3600);
        let before = dir_mtime_map(dir.path()).unwrap();

        std::fs::write(&doc, "# A\na considerably longer second body\n").unwrap();
        age(&doc, 1800);
        let after = dir_mtime_map(dir.path()).unwrap();

        let (b, a) = (before.get("c:").unwrap(), after.get("c:").unwrap());
        assert_eq!(
            b.mtime_nanos, a.mtime_nanos,
            "precondition: an in-place rewrite moves no directory entry, so the directory's own \
             mtime must be identical — this is exactly the blindness the fold exists to cover"
        );
        assert_ne!(
            b.files, a.files,
            "the fold over the directory's files must see the edit"
        );
    }

    /// Three properties the fold must hold, each cheap and each a different way for it to be wrong:
    /// junk the delta never inspects must not enter it, an unchanged aged directory must fold to
    /// the same value twice running, and a directory with nothing the fold counts must be stable
    /// rather than arbitrary.
    #[test]
    fn the_file_fold_converges_and_ignores_junk() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("a.md");
        std::fs::write(&doc, "# A\nbody\n").unwrap();
        age(&doc, 3600);
        let base = dir_mtime_map(dir.path()).unwrap();

        // (b) two walks of an unchanged, fully-aged directory agree.
        assert_eq!(
            base.get("c:"),
            dir_mtime_map(dir.path()).unwrap().get("c:"),
            "an unchanged directory must fold to the same value twice running"
        );

        // (a) a file the delta's filter rejects must not reach the fold either, or the signature
        // moves for something no pass will ever report as changed.
        let junk = dir.path().join("Thumbs.db");
        std::fs::write(&junk, "junk").unwrap();
        age(&junk, 3600);
        assert_eq!(
            base.get("c:").unwrap().files,
            dir_mtime_map(dir.path()).unwrap().get("c:").unwrap().files,
            "junk the delta never inspects must not enter the fold"
        );

        // (c) a directory holding nothing the fold counts folds stably.
        let empty = tempfile::tempdir().unwrap();
        let m1 = dir_mtime_map(empty.path()).unwrap();
        let junk_only = tempfile::tempdir().unwrap();
        let j2 = junk_only.path().join("Thumbs.db");
        std::fs::write(&j2, "junk").unwrap();
        age(&j2, 3600);
        let m2 = dir_mtime_map(junk_only.path()).unwrap();
        assert_eq!(
            m1.get("c:").unwrap().files,
            m2.get("c:").unwrap().files,
            "an empty directory and a junk-only directory must fold alike"
        );
    }

    /// A file whose mtime is AHEAD of the walk's clock is the most actively-written file there is,
    /// and must be out of the fold like any other young file.
    ///
    /// `now` is sampled once when the walk starts, and the walk can run for a minute on a large
    /// tree, so a file appended DURING it is routinely dated after `now`. A comparison written as
    /// `now >= mtime && now - mtime < WINDOW` answers false on its first half for exactly those
    /// files and folds them in — their `(mtime, size)` then differs on every pass, the delta
    /// confirms a real change each time, and the file is re-extracted forever. That is verbatim the
    /// failure the exclusion exists to prevent. Clock skew on a share produces the same shape.
    #[test]
    fn a_file_dated_after_the_walks_clock_is_not_folded() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("live.log.md");
        std::fs::write(&doc, "appended while the walk was running\n").unwrap();
        age(&doc, -5); // five seconds into the future, as a file written mid-walk appears

        let empty = tempfile::tempdir().unwrap();
        assert_eq!(
            dir_mtime_map(dir.path()).unwrap().get("c:").unwrap().files,
            dir_mtime_map(empty.path())
                .unwrap()
                .get("c:")
                .unwrap()
                .files,
            "a file dated after the walk's clock must contribute nothing, exactly like one dated \
             just before it"
        );
    }

    /// A symlink is not a file the delta inspects — `scan_dir_delta_into` indexes `is_file` entries
    /// only — so it must not reach the fold either. One that did would move a signature the delta
    /// can never confirm: the directory re-diffs, finds nothing, and settles, losing whatever moved
    /// it. Unix-only because creating a symlink on Windows needs a privilege CI does not have.
    #[test]
    #[cfg(unix)]
    fn a_symlink_is_not_folded_because_the_delta_does_not_inspect_it() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("a.md");
        std::fs::write(&doc, "# A\nbody\n").unwrap();
        age(&doc, 3600);
        let link = dir.path().join("link.md");
        std::os::unix::fs::symlink("a.md", &link).unwrap();
        let before = dir_mtime_map(dir.path()).unwrap();

        // Retarget it: a symlink's own size is its target's length, so folding it would move.
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink("a-considerably-longer-target-name.md", &link).unwrap();
        assert_ne!(
            before.get("c:").unwrap().mtime_nanos,
            dir_mtime_map(dir.path())
                .unwrap()
                .get("c:")
                .unwrap()
                .mtime_nanos,
            "precondition: replacing the link moved the directory entry, so the walk did see it"
        );
        assert_eq!(
            before.get("c:").unwrap().files,
            dir_mtime_map(dir.path()).unwrap().get("c:").unwrap().files,
            "a symlink must contribute nothing to the fold"
        );
    }

    /// The boundary the fold inherits from `FileSig`, recorded rather than left to be discovered:
    /// it carries exactly the fields `FileSig` carries, so an edit that changes neither the size
    /// nor the whole second is an edit no signature built from them can express. `manifest.changed`
    /// has the same blind spot, so the pass is no worse than `kb index` is today — and a future fix
    /// belongs in `FileSig`, not here.
    #[test]
    fn the_file_fold_cannot_see_an_edit_that_preserves_size_and_second() {
        let dir = tempfile::tempdir().unwrap();
        let doc = dir.path().join("a.md");
        std::fs::write(&doc, "# A\nbody one\n").unwrap();
        age(&doc, 3600);
        let before = dir_mtime_map(dir.path()).unwrap();

        std::fs::write(&doc, "# A\nbody two\n").unwrap(); // same byte length
        age(&doc, 3600); // same second
        let after = dir_mtime_map(dir.path()).unwrap();

        assert_eq!(
            before.get("c:"),
            after.get("c:"),
            "same size and same second is undetectable by construction; if this ever fails, the \
             fold has grown a field FileSig does not carry and the manifest can no longer confirm \
             what the signature claims"
        );
    }

    /// Notes are written through the agent, so the index is updated as they are written and there
    /// is nothing for a signature to catch. Folding them would buy nothing and cost a great deal:
    /// a moved `n:` entry makes the pass fall out of its fast path and re-diff the CORPUS.
    #[test]
    fn notes_are_not_folded() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), "# A\nbody\n").unwrap();
        let notes = dir.path().join(".glossa").join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        let note = notes.join("n.md");
        std::fs::write(&note, "first note\n").unwrap();
        age(&note, 3600);
        let before = dir_mtime_map(dir.path()).unwrap();

        std::fs::write(&note, "a considerably longer rewritten note\n").unwrap();
        age(&note, 1800);
        let after = dir_mtime_map(dir.path()).unwrap();

        assert_eq!(
            before.get("n:"),
            after.get("n:"),
            "a note rewritten in place must leave its signature alone"
        );
    }

    /// With `--state-dir`, the signature lives outside every root. The fold must sign the files of
    /// the CORPUS directory it keys, not whatever happens to sit beside the state it is stored in.
    #[test]
    fn the_fold_signs_the_corpus_dir_when_the_state_dir_is_separate() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let doc = a.path().join("a.md");
        std::fs::write(&doc, "# A\nbody\n").unwrap();
        age(&doc, 3600);
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        let before = dir_mtime_map_at(&roots, state.path()).unwrap();

        // Writing into the state directory is not corpus content and must not move anything.
        let side = state.path().join("unrelated.md");
        std::fs::write(&side, "# Side\nnot corpus\n").unwrap();
        age(&side, 3600);
        assert_eq!(
            before,
            dir_mtime_map_at(&roots, state.path()).unwrap(),
            "a file in the state directory is not corpus content"
        );

        std::fs::write(&doc, "# A\na considerably longer rewritten body\n").unwrap();
        age(&doc, 1800);
        assert_ne!(
            before.get("c:").unwrap().files,
            dir_mtime_map_at(&roots, state.path())
                .unwrap()
                .get("c:")
                .unwrap()
                .files,
            "editing the corpus file must move the corpus directory's fold"
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn index_dir_builds_structural_graph() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# Intro\nhello\n## Body\nworld\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        assert!(g.node_count().unwrap() >= 2); // Document + at least one Section
        let intro = g.resolve("Intro").unwrap();
        assert!(!intro.is_empty());
    }

    #[test]
    #[cfg(feature = "graph")]
    fn index_dir_still_builds_chunks_and_graph_after_refactor() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            b"# Intro\nhello alpha\n## Body\nworld beta\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("b.md"), b"# B\nsee [a](a.md)\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("alpha", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("a.md")));
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        assert!(
            g.node_count().unwrap() >= 2,
            "Document + Section nodes built"
        );
        // cross-doc reference b.md -> a.md resolved to a REFERENCES edge (REFERENCES links
        // Document node to Document node, not section to section — see link_reference).
        // Asserts the SPECIFIC target, not just non-emptiness: `neighbors` with
        // `edge_types: None` also picks up the unconditional CONTAINS edge from
        // Document("b.md") to its own Section("b.md#1"), which would make a bare
        // `!is_empty()` pass even if reference resolution were broken.
        assert!(
            crate::graph::traverse::neighbors(&g, "b.md", None, 1)
                .unwrap()
                .contains(&"a.md".to_string()),
            "cross-doc reference b.md -> a.md resolved to a REFERENCES edge (not just the self CONTAINS edge)"
        );
    }

    #[test]
    fn index_dir_skips_malformed_pdf_and_continues() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world\n").unwrap();
        std::fs::write(dir.path().join("bad.pdf"), b"%PDF-1.4\nnot a real pdf").unwrap();
        // Must complete (not panic); the md is indexed.
        let stats = index_dir(dir.path(), false).unwrap();
        assert!(stats.added >= 1);
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let hits = idx.search("hello", 10).unwrap();
        assert!(hits.iter().any(|h| h.path.ends_with("ok.md")));
    }

    #[test]
    fn index_dir_skips_corrupt_office_doc_and_continues() {
        // A .doc whose extractor HARD-errors (bad CFB header) must not abort the whole index — the
        // walk-free loop of Fix C once propagated this with `?`, killing the run with no stats. The
        // good doc must still index and stats must be returned. (Malformed PDFs soft-fail, so only a
        // hard-error extractor like office exercises this path.)
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world\n").unwrap();
        std::fs::write(
            dir.path().join("bad.doc"),
            b"this is not a real CFB .doc file",
        )
        .unwrap();
        let stats = index_dir(dir.path(), false).expect("a corrupt .doc must not abort the index");
        assert!(
            stats.added >= 1,
            "the good doc is indexed despite the corrupt one"
        );
        // The failure is collected (not lost): reported to the CLI as an end-of-run error summary.
        assert_eq!(
            stats.errors.len(),
            1,
            "the corrupt .doc is recorded as an error"
        );
        assert!(
            stats.errors[0].0.contains("bad.doc"),
            "error names the offending file"
        );
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("hello", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("ok.md")));
        // The MCP freshen path must be resilient too: add another corrupt doc, freshen, don't abort.
        std::fs::write(dir.path().join("bad2.doc"), b"garbage two").unwrap();
        std::fs::write(dir.path().join("good2.md"), b"# U\nbravo term\n").unwrap();
        freshen_blocking(dir.path(), std::time::Duration::from_secs(3))
            .expect("a corrupt .doc must not abort freshen");
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("bravo", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("good2.md")));
    }

    #[test]
    #[cfg(feature = "graph")]
    fn index_dir_builds_sequential_and_hierarchy_edges() {
        use crate::graph::build::section_id;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            b"# A\nintro\n## B\nbody b\n## C\nbody c\n",
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let p = "a.md".to_string(); // canonical key: corpus-root-relative
                                    // Section ids are the 1-based ordinal now (heading "A"/"A > B"/"A > C" stays the
                                    // node label; hierarchy is still built from the heading breadcrumb).
        let a = section_id(&p, "1");
        let ab = section_id(&p, "2");
        let ac = section_id(&p, "3");
        // sequential: A -> A>B -> A>C reachable from A's section via outgoing edges
        let na = crate::graph::traverse::neighbors(&g, &a, None, 1).unwrap();
        assert!(
            na.contains(&ab),
            "A neighbors include next/child A>B: {na:?}"
        );
        // hierarchy: A>B's parent A is reachable
        let nab = crate::graph::traverse::neighbors(&g, &ab, None, 1).unwrap();
        assert!(nab.contains(&a), "A>B neighbors include parent A: {nab:?}");
        assert!(
            nab.contains(&ac),
            "A>B neighbors include next sibling A>C: {nab:?}"
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn index_dir_builds_cross_document_references() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            b"# A\nsee [the manual](b.md) and [ext](https://x.com)\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("b.md"), b"# B\ncontent\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let a = "a.md".to_string(); // canonical keys: corpus-root-relative
        let b = "b.md".to_string();
        let na = crate::graph::traverse::neighbors(&g, &a, None, 1).unwrap();
        assert!(na.contains(&b), "a.md REFERENCES b.md: {na:?}");
        assert!(
            !na.iter().any(|n| n.contains("x.com")),
            "external URL is not a REFERENCES edge: {na:?}"
        );
    }

    #[test]
    // Gated with the graph: a graph-less index marks every reference link unresolved (accepted
    // design consequence, not a bug) — see graph-cargo-feature design doc, "Accepted consequences".
    #[cfg(feature = "graph")]
    fn index_dir_persists_and_resolves_unresolved_links() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nsee [b](b.md)\n").unwrap(); // b.md missing
        index_dir(dir.path(), true).unwrap();
        let m = Manifest::load(dir.path());
        assert!(
            m.unresolved_links
                .iter()
                .any(|(s, t)| s == "a.md" && t == "b.md"),
            "dangling link recorded"
        );
        // Add b.md; a full reindex resolves the edge and clears the unresolved entry.
        std::fs::write(dir.path().join("b.md"), b"# B\ncontent\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        assert!(
            crate::graph::traverse::neighbors(&g, "a.md", None, 1)
                .unwrap()
                .contains(&"b.md".to_string()),
            "a->b resolved"
        );
        assert!(
            Manifest::load(dir.path()).unresolved_links.is_empty(),
            "unresolved cleared"
        );
    }

    #[test]
    fn reindex_force_purges_removed_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalphaword\n").unwrap();
        std::fs::write(dir.path().join("b.md"), b"# B\nbravoword\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        // Delete a.md, then force-reindex: the stale doc must be purged (not just left behind).
        std::fs::remove_file(dir.path().join("a.md")).unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("alphaword", 10).unwrap().is_empty(),
            "removed file purged on force reindex"
        );
        assert!(
            !idx.search("bravoword", 10).unwrap().is_empty(),
            "kept file still indexed"
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn reindex_preserves_agent_graph_drops_auto() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalphaword\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        // An agent-built reasoning node (origin = "agent"), as the enricher/specialist would add.
        {
            let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
            g.put_node(&crate::graph::store::Node {
                id: "sym:test".into(),
                node_type: "Symptom".into(),
                label: "test symptom".into(),
                aliases: vec![],
                prov: crate::graph::store::Provenance {
                    source_path: "a.md".into(),
                    range: None,
                    file_sig: None,
                    origin: "agent".into(),
                    confidence: 0.9,
                    created_at: 1,
                },
            })
            .unwrap();
        }

        // Reindex rebuilds the auto-* structure but must PRESERVE the agent node.
        index_dir(dir.path(), true).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        assert!(
            g.get_node("sym:test").unwrap().is_some(),
            "agent node survives reindex"
        );
        let autos = g
            .all_nodes()
            .unwrap()
            .into_iter()
            .filter(|n| n.prov.origin == "auto-structural")
            .count();
        assert!(autos > 0, "structural (auto) layer was rebuilt");
    }

    #[test]
    fn reindex_picks_up_changes_and_skips_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# T\ncontracts delivery\n").unwrap();

        let s1 = index_dir(dir.path(), false).unwrap();
        assert_eq!(s1.added, 1);

        let s2 = index_dir(dir.path(), false).unwrap();
        assert_eq!(s2.unchanged, 1);
        assert_eq!(s2.added, 0);

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let hits = idx.search("contract", 10).unwrap();
        assert!(hits.iter().any(|h| h.path.ends_with("a.md")));
    }

    #[test]
    fn scan_delta_reports_changed_added_removed() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A\nalpha\n").unwrap();
        fs::write(dir.path().join("b.md"), "# B\nbravo\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        let manifest = Manifest::load(dir.path());

        // clean tree → empty delta (the cheap hot-path gate)
        let d0 = scan_delta(dir.path(), &manifest).unwrap();
        assert!(
            d0.changed.is_empty() && d0.removed.is_empty(),
            "clean: {d0:?}"
        );

        // modify a (size differs), add c, remove b
        fs::write(dir.path().join("a.md"), "# A\nalpha changed longer\n").unwrap();
        fs::write(dir.path().join("c.md"), "# C\ncharlie\n").unwrap();
        fs::remove_file(dir.path().join("b.md")).unwrap();
        let d = scan_delta(dir.path(), &manifest).unwrap();
        assert!(
            d.changed.iter().any(|p| p.ends_with("a.md")),
            "a changed: {:?}",
            d.changed
        );
        assert!(
            d.changed.iter().any(|p| p.ends_with("c.md")),
            "c added: {:?}",
            d.changed
        );
        assert!(
            d.removed.iter().any(|p| p.ends_with("b.md")),
            "b removed: {:?}",
            d.removed
        );
    }

    /// Task-4 regression guard: a transient `stat` failure on a file that IS still present must not
    /// be misread by `scan_delta_at` as a delete. Before the fix, `file_sig`'s `Err` branch dropped
    /// the key from `d.next.files` unconditionally, so the removed-loop (keys in the old manifest but
    /// absent from `d.next.files`) picked it up as a genuine removal. `read_fault::arm_stat` injects
    /// a transient error (`is_transient` classifies it true) on the next `file_sig(abs)` call. Uses
    /// the cross-platform `TimedOut` kind (no errno) rather than an ESTALE errno code: `is_transient`'s
    /// errno table is unix-only (see its doc comment), so an errno-keyed fault would silently fail to
    /// classify as transient on Windows, per `index_file_into_preserves_prior_doc_when_read_fails`'s
    /// same choice for the analogous read-fault test.
    /// `index_dir_at`'s no-op fast path used to settle a directory whose file it never read.
    ///
    /// The gate asks whether `changed`/`removed`/`notes_*`/`empty_mount_roots` are empty — and a
    /// transient `stat` failure puts the file in NONE of them: a file with no manifest entry yet
    /// does not even reach `next.files` (see the `is_transient` arm of `scan_dir_delta_into`), so
    /// the pass looks like "nothing to do" and writes `dir_mtime_map_at` RAW, bypassing
    /// `settled_dirsig`. The directory is then recorded at the mtime the ADD already moved, so the
    /// next freshen matches the dirsig, returns `Fresh`, and the file stays invisible forever.
    ///
    /// Asserted through the NEXT pass rather than by reading the dirsig, because the property that
    /// matters is "a later freshen still finds the file", not the shape of the stored map.
    #[test]
    fn a_transient_stat_does_not_let_the_fast_path_settle_the_dir() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("seed.md"), "body").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        // The ADD moves the directory mtime, which is what makes the raw write harmful.
        std::fs::write(a.path().join("late.md"), "late body").unwrap();
        let abs = abs_root(a.path()).join("late.md");
        read_fault::arm_stat(&abs, 1, std::io::ErrorKind::TimedOut, None);
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        read_fault::clear();
        assert_eq!(
            stats.added, 0,
            "precondition: the stat failure means this pass indexed nothing"
        );

        // With the dir held back, the next pass must still see `late.md`.
        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Fixed(std::time::Duration::from_secs(60)),
            None,
        )
        .unwrap();
        match out {
            PassOutcome::Ran(s) => assert_eq!(
                s.added, 1,
                "the file the stat failure skipped must be indexed by the next pass"
            ),
            other => panic!("expected a pass that indexes `late.md`, got {other:?}"),
        }
    }

    /// What the budget choice actually BUYS, and the only difference a tiny corpus can show: the
    /// retry split. `with_read_retry` wraps `index_file_into`, so a bounded pass spends one retry
    /// on a transient read and an unbounded one spends the configured `read_retries()`. Two armed
    /// failures sit between the two answers.
    ///
    /// The fault is armed on a NEW file rather than an in-place edit on purpose: an edit does not
    /// move the directory's mtime, so the dirsig fast path would answer `Fresh` and no pass would
    /// run at all.
    #[test]
    fn an_unbounded_pass_takes_the_full_read_retry_budget() {
        fn pass_with(budget: DiscoveryBudget) -> IndexStats {
            let a = tempfile::tempdir().unwrap();
            std::fs::write(a.path().join("doc.md"), "# D\nfirst body\n").unwrap();
            let state = tempfile::tempdir().unwrap();
            let roots = [crate::root::Root {
                label: String::new(),
                path: a.path().into(),
            }];
            index_dir_at(&roots, state.path(), true).unwrap();

            std::fs::write(a.path().join("late.md"), "late body").unwrap();
            let abs = abs_root(a.path()).join("late.md");
            read_fault::arm_read(&abs, 2, std::io::ErrorKind::TimedOut, None);
            let out = freshen_blocking_reporting_at(
                &roots,
                state.path(),
                std::time::Duration::from_secs(5),
                budget,
                None,
            )
            .unwrap();
            read_fault::clear();
            match out {
                PassOutcome::Ran(s) => s,
                other => panic!("expected a pass that ran, got {other:?}"),
            }
        }

        let bounded = pass_with(DiscoveryBudget::EnvDefault);
        assert_eq!(
            (bounded.added, bounded.transient_failures),
            (0, 1),
            "one retry cannot get past two failures: the document is held, not indexed"
        );

        let unbounded = pass_with(DiscoveryBudget::Unbounded);
        assert_eq!(
            (unbounded.added, unbounded.transient_failures),
            (1, 0),
            "the full retry budget gets past both failures"
        );
    }

    /// The dirsig a pass writes must be derived from the map the CALLER diffed against, not from a
    /// second map read after the writes.
    ///
    /// `reindex_dirs_at_locked` took `_cur_map` and ignored it, re-reading `dir_mtime_map_at` at the
    /// end instead. Nothing the pass itself writes can move a key in that map -- `collect_dir_mtimes`
    /// excludes `.glossa` -- so the second read can differ from the first in exactly one way: a
    /// directory changed EXTERNALLY while the pass was running. Settling at that newer value is a
    /// correctness loss, because such a directory is not in `indexed` and so is never held
    /// (`unsettled_dirs_at` and the mid-copy hold both key off the indexed file's mtime): it settles
    /// at its new mtime with the new content unindexed, and stays invisible until something else
    /// moves it. Using the pre-pass map is strictly conservative -- the directory then keeps a value
    /// that no longer matches the disk, and the next pass re-diffs it.
    ///
    /// Asserted by handing the function a map whose value for a settled dir is deliberately not the
    /// one on disk: with the pre-pass map honoured, that value is what lands in the dirsig.
    #[test]
    fn the_dirsig_comes_from_the_map_the_caller_diffed_against() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("doc.md"), "body").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        // The ADD moves the directory mtime, which is what makes the raw write harmful.
        std::fs::write(a.path().join("late.md"), "late body").unwrap();
        let abs = abs_root(a.path()).join("late.md");
        read_fault::arm_stat(&abs, 1, std::io::ErrorKind::TimedOut, None);
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        read_fault::clear();
        assert_eq!(
            stats.added, 0,
            "precondition: the stat failure means this pass indexed nothing"
        );

        // With the dir held back, the next pass must still see `late.md`.
        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Fixed(std::time::Duration::from_secs(60)),
            None,
        )
        .unwrap();
        match out {
            PassOutcome::Ran(s) => assert_eq!(
                s.added, 1,
                "the file the stat failure skipped must be indexed by the next pass"
            ),
            other => panic!("expected a pass that indexes `late.md`, got {other:?}"),
        }
        // A map that differs from the disk by one sentinel value, standing in for "what the caller
        // diffed against before anything moved".
        let mut caller_map = dir_mtime_map_at(&roots, state.path()).unwrap();
        let root_key = caller_map
            .keys()
            .find(|k| k.starts_with("c:"))
            .expect("a corpus dir key")
            .clone();
        const SENTINEL: DirSig = DirSig {
            mtime_nanos: 424242,
            files: 0,
        };
        caller_map.insert(root_key.clone(), SENTINEL);

        let _lock = crate::index::lock::try_index_lock(state.path()).expect("lock is free");
        reindex_dirs_at_locked(
            &roots,
            state.path(),
            &caller_map,
            &[],
            &[],
            &[],
            false,
            None,
            0,
            None,
        )
        .unwrap();
        drop(_lock);

        let written = read_dirsig(state.path()).expect("a dirsig was written");
        assert_eq!(
            written.get(&root_key),
            Some(&SENTINEL),
            "the dirsig must carry the caller's map, not a map re-read after the writes"
        );
    }

    /// `index_dir_at` answered a held lock with `IndexStats::default()` -- a success
    /// indistinguishable from "ran, found nothing".
    ///
    /// Its single-file sibling already says "index busy" after waiting, so the surface knows how to
    /// report contention; the whole-corpus path just did not. The caller then reports
    /// "indexed: 0 added, 0 removed, 0 unchanged" to someone who ASKED for a pass. Rare while a
    /// per-call pass holds the lock for ~3 s at most; routine the moment anything holds it for
    /// seconds, which is what the background-freshness design introduces -- hence a prerequisite of
    /// that work rather than a follow-up.
    /// A root with its own ignore file is walked with NO type whitelist, and the pass says so.
    ///
    /// The fact is invisible otherwise and reads backwards: two folders with identical content are
    /// indexed by different rules depending on whether a dotfile sits in the root. A project
    /// working copy always carries `.gitignore`, so it gets every type its own file does not
    /// exclude -- including ones with no extractor, read as plain text, which is exactly the cost
    /// the whitelist exists to avoid. The decision is deliberate; the silence was not.
    #[test]
    fn a_root_with_its_own_ignore_file_is_reported_as_unfiltered() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("doc.md"), "body").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];

        // Seeded whitelist, no ignore file of the corpus's own: filtered.
        crate::default_ignore::seed_if_absent(a.path(), state.path());
        let filtered = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(
            filtered.unfiltered_roots, 0,
            "a root governed by the seeded whitelist is not unfiltered"
        );

        // The same corpus, now carrying its own `.gitignore`: `state_ignore` steps aside entirely.
        std::fs::write(
            a.path().join(".gitignore"),
            "ignored.tmp
",
        )
        .unwrap();
        let unfiltered = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(
            unfiltered.unfiltered_roots, 1,
            "a root with its own ignore file is walked with no type whitelist, and must say so"
        );
    }

    /// F8: a folder of unsupported types indexes to zero documents, and `added: 0` alone reads as
    /// "indexed, nothing to find" where the truth is "every file in it was filtered". Reported by
    /// the embedding host from a real customer on 2026-12-21: a folder of `.json` exports is added,
    /// the add succeeds, and the corpus contains nothing from it.
    ///
    /// The two gauges are asserted TOGETHER on purpose. Zero-filtered-with-a-whitelist and
    /// zero-filtered-because-there-was-none are opposite diagnoses, and a single number would
    /// report "nothing was filtered" about a corpus where filtering was never attempted.
    #[test]
    fn a_folder_of_unsupported_types_says_how_many_the_whitelist_excluded() {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        for n in 0..3 {
            std::fs::write(
                corpus.path().join(format!("export-{n}.json")),
                r#"{"k":"v"}"#,
            )
            .unwrap();
        }
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        crate::default_ignore::seed_if_absent(corpus.path(), state.path());

        let stats = index_dir_at(&roots, state.path(), true).unwrap();

        assert_eq!(stats.added, 0, "precondition: .json has no extractor");
        assert_eq!(
            stats.filtered_by_type, 3,
            "all three files were excluded by the whitelist, and the pass must say so rather than \
             reporting an empty corpus"
        );
        assert_eq!(
            stats.unfiltered_roots, 0,
            "the whitelist WAS applied here — the opposite diagnosis must stay distinguishable"
        );
    }

    #[test]
    fn index_dir_at_reports_contention_instead_of_an_empty_success() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("doc.md"), "body").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];

        // A peer owns the lock for the whole call.
        let _peer = crate::index::lock::try_index_lock(state.path()).expect("lock is free");
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        // Ordered so a broken SETUP is distinguishable from a missing flag: if the peer guard did
        // not actually block `index_dir_at`, the pass ran and indexed `doc.md`, and this fires first.
        assert_eq!(
            stats.added, 0,
            "setup: the peer lock must stop the pass from running at all"
        );
        assert!(
            stats.contended,
            "a pass that never ran must say so, not report an empty success"
        );
    }

    /// A stop signal that trips on the `n`-th question. Lets one test reach EVERY check point in a
    /// pass without counting how many there are — which would be a brittle thing to assert and a
    /// brittle thing to maintain.
    fn trip_on(n: u32) -> impl Fn() -> bool + Sync {
        let asked = std::sync::atomic::AtomicU32::new(0);
        move || asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 >= n
    }

    /// Whatever point a pass is stopped at, it must write NOTHING and must be distinguishable from
    /// a failure.
    ///
    /// Asserted as an invariant over every check point rather than at one chosen depth, because the
    /// three points differ in what they would corrupt and the document-level reasoning is only as
    /// good as its weakest one: stopping the map walk would otherwise hand `diff_corpus_dirs` a
    /// truncated map, in which every unvisited directory reads as DELETED; stopping the extraction
    /// loop after the commit would leave a document recorded as indexed while its directory settles
    /// at a fresh mtime. Both are silent, and neither shows up in "did it return an error".
    #[test]
    fn a_cancelled_pass_writes_nothing_wherever_it_is_stopped() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("one.md"), "alpha").unwrap();
        std::fs::create_dir_all(a.path().join("sub")).unwrap();
        std::fs::write(a.path().join("sub").join("two.md"), "beta").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let before = read_dirsig(state.path()).expect("seeded dirsig");
        let seeded_files = Manifest::load(state.path()).files;

        // Something for a pass to actually do, so the extraction loop is reachable.
        std::fs::write(a.path().join("three.md"), "gamma").unwrap();

        let mut reached_a_check = false;
        for n in 1..=12u32 {
            let check = trip_on(n);
            let out = freshen_blocking_reporting_at(
                &roots,
                state.path(),
                std::time::Duration::from_secs(5),
                DiscoveryBudget::Fixed(std::time::Duration::from_secs(60)),
                Some(&check as &(dyn Fn() -> bool + Sync)),
            );
            match out {
                Err(e) => {
                    reached_a_check = true;
                    assert!(
                        is_cancelled(&e),
                        "n={n}: a stop must read as cancellation, not as a failure: {e:#}"
                    );
                    assert_eq!(
                        read_dirsig(state.path()).as_ref(),
                        Some(&before),
                        "n={n}: a cancelled pass must leave the dirsig exactly as it found it"
                    );
                    // The dirsig alone is not the whole claim: the manifest is what a later pass
                    // diffs file signatures against, so a cancelled pass that advanced it would
                    // make the unwritten document look indexed. Flagged on review as the place the
                    // claim needed pinning rather than asserting.
                    assert_eq!(
                        Manifest::load(state.path()).files,
                        seeded_files,
                        "n={n}: a cancelled pass must not advance the manifest either"
                    );
                }
                // Past the last check point the pass simply finishes; nothing more to prove.
                Ok(_) => break,
            }
        }
        assert!(
            reached_a_check,
            "the signal never reached a check point — the plumbing, not the corpus, is wrong"
        );
    }

    /// And a pass with no signal is unaffected: `None` means "cannot be stopped", which is what
    /// every face passes where nobody is waiting to shut down.
    #[test]
    fn a_pass_without_a_cancel_signal_runs_to_completion() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("one.md"), "alpha").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        let out = freshen_blocking_reporting_at(
            &roots,
            state.path(),
            std::time::Duration::from_secs(5),
            DiscoveryBudget::Fixed(std::time::Duration::from_secs(60)),
            None,
        )
        .expect("an uncancellable pass does not unwind");
        assert!(
            matches!(out, PassOutcome::Ran(ref s) if s.added == 1),
            "got {out:?}"
        );
    }

    #[test]
    fn scan_delta_at_transient_stat_preserves_doc_and_marks_stat_failed() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("keep.md"), "body").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest
        let manifest = Manifest::load(state.path());
        let old = *manifest.files.get("keep.md").unwrap();
        let abs = abs_root(a.path()).join("keep.md"); // same abs form the walk yields
        read_fault::arm_stat(&abs, 1, std::io::ErrorKind::TimedOut, None); // transient, cross-platform
        let d = scan_delta_at(&roots, state.path(), &manifest).unwrap();
        read_fault::clear();
        assert!(d.stat_failed.iter().any(|k| k == "keep.md"));
        assert!(
            !d.removed.iter().any(|k| k == "keep.md"),
            "transient stat must not read as delete"
        );
        assert_eq!(
            d.next.files.get("keep.md"),
            Some(&old),
            "old sig carried forward"
        );
    }

    /// Task 8: a root that was previously populated but this pass's walk succeeds (no io error) and
    /// finds ZERO files must be treated as a possibly-unmounted share, not a corpus-side mass delete.
    /// A DIFFERENT, genuinely empty tempdir stands in for "the same root looks empty this pass"
    /// (simulates a transient unmount/empty-remount without needing an OS-level mount operation) —
    /// `scan_delta_at` never looks at the path's identity, only what the walk finds under it.
    #[test]
    fn scan_delta_at_empty_mount_holds_stale_docs() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("one.md"), "alpha").unwrap();
        std::fs::write(a.path().join("two.md"), "bravo").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with 2 entries
        let manifest = Manifest::load(state.path());
        assert_eq!(manifest.files.len(), 2);

        // Emptied IN PLACE — the same path the manifest recorded, now listing nothing, which is what
        // an unmounted share looks like. Pointing the label at a different empty directory would be
        // a re-point, and a re-point is deliberately not held (see
        // `repointing_a_label_at_an_empty_directory_is_not_an_unmounted_share`).
        std::fs::remove_file(a.path().join("one.md")).unwrap();
        std::fs::remove_file(a.path().join("two.md")).unwrap();
        let d = scan_delta_at(&roots, state.path(), &manifest).unwrap();
        assert!(
            d.removed.is_empty(),
            "held back, not mass-removed: {:?}",
            d.removed
        );
        assert_eq!(d.next.files.len(), 2, "both stale sigs carried forward");
        assert_eq!(d.empty_mount_roots, vec![String::new()]);
    }

    /// Task 8: a brand-new (never-populated) manifest against a genuinely empty root is NOT the
    /// empty-mount failure mode — a fresh corpus with nothing indexed yet must not be flagged.
    #[test]
    fn scan_delta_at_first_run_not_flagged_empty_mount() {
        use crate::root::Root;
        let empty = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: empty.path().into(),
        }];
        let manifest = Manifest::default(); // had_prior is false for every root
        let d = scan_delta_at(&roots, state.path(), &manifest).unwrap();
        assert!(
            d.empty_mount_roots.is_empty(),
            "never-populated corpus must not be flagged: {:?}",
            d.empty_mount_roots
        );
    }

    /// Task 8: `--force` is the escape hatch for a genuinely emptied corpus root. After the guard
    /// holds a root's stale docs back (root really did go empty, no `--force`), a forced rebuild
    /// resets the manifest before scanning — `had_prior` is then false, so the empty state is
    /// allowed to stick rather than being held forever.
    #[test]
    fn index_dir_at_force_clears_empty_mount_hold() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("one.md"), "alpha").unwrap();
        std::fs::write(a.path().join("two.md"), "bravo").unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: a.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with 2 entries

        // The root genuinely empties out (share drops its content / goes empty) — a normal
        // (non-forced) pass must hold the stale docs, not remove them.
        std::fs::remove_file(a.path().join("one.md")).unwrap();
        std::fs::remove_file(a.path().join("two.md")).unwrap();
        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        assert_eq!(stats.removed, 0, "held back, not removed: {stats:?}");
        let manifest = Manifest::load(state.path());
        assert_eq!(manifest.files.len(), 2, "stale docs still held");

        // Now force: the operator has genuinely emptied this root on purpose.
        index_dir_at(&roots, state.path(), true).unwrap();
        let manifest = Manifest::load(state.path());
        assert!(
            manifest.files.is_empty(),
            "force makes the genuinely-empty state stick: {:?}",
            manifest.files
        );
    }

    /// Task 5: a transient READ failure that survives `with_read_retry`'s full attempt budget must
    /// not silently drop the file from the manifest — the sig reverts to the OLD (pre-change) value,
    /// not the freshly-observed one, so the doc stays searchable at its prior content and the next
    /// pass still sees it as "changed" and retries it. Arming `read_retries() + 1` consecutive
    /// failures exhausts the retry budget (1 initial attempt + `read_retries()` retries) so the
    /// error reaching the loop is the final, still-transient one.
    #[test]
    fn index_dir_at_locked_transient_reverts_to_old_sig_and_preserves_doc() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term\n").unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let old = *Manifest::load(state.path()).files.get("a.md").unwrap();

        // A different SIZE (not just mtime) guarantees `manifest.changed` sees this as modified
        // regardless of the mtime's whole-second granularity.
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term changed\n").unwrap();
        let abs = abs_root(dir.path()).join("a.md");
        read_fault::arm_read(&abs, read_retries() + 1, std::io::ErrorKind::TimedOut, None);

        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        read_fault::clear();

        assert_eq!(
            stats.transient_failures, 1,
            "the retry-exhausted read counts as a transient failure"
        );
        assert_eq!(stats.removed, 0, "the file is not treated as removed");
        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.get("a.md"),
            Some(&old),
            "reverted to the OLD sig, not the freshly-observed (changed) one"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("alpha", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "the prior doc must still be searchable"
        );
    }

    /// Task 5: a transient READ failure on a BRAND-NEW file (no entry in the prior manifest) must
    /// leave no sig behind at all — the manifest should read as if the file was never observed, so
    /// the next pass classifies it as `added` (not `changed`) once its read succeeds.
    #[test]
    fn index_dir_at_locked_transient_new_file_absent_from_manifest() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term\n").unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed a stable manifest

        std::fs::write(dir.path().join("b.md"), b"# B\nbravo term\n").unwrap();
        let abs = abs_root(dir.path()).join("b.md");
        read_fault::arm_read(&abs, read_retries() + 1, std::io::ErrorKind::TimedOut, None);

        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        read_fault::clear();

        assert_eq!(stats.transient_failures, 1);
        let manifest = Manifest::load(state.path());
        assert!(
            !manifest.files.contains_key("b.md"),
            "a brand-new file that failed transiently must not be recorded in the manifest"
        );
    }

    /// Task 5: a PERMANENT failure (bad CFB header — no `io::Error` anywhere in the chain, so
    /// `is_transient` is false) keeps the CURRENT sig in the manifest — the file is treated as
    /// settled/unchanged and is never re-attempted, matching the existing bad-.doc behavior
    /// (`index_dir_skips_corrupt_office_doc_and_continues`).
    #[test]
    fn index_dir_at_locked_permanent_keeps_current_sig_not_retried() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world\n").unwrap();
        std::fs::write(
            dir.path().join("bad.doc"),
            b"this is not a real CFB .doc file",
        )
        .unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];

        let s1 = index_dir_at(&roots, state.path(), false).unwrap();
        assert_eq!(
            s1.permanent_skips, 1,
            "the corrupt .doc is a permanent skip"
        );
        assert!(
            Manifest::load(state.path()).files.contains_key("bad.doc"),
            "its sig IS recorded, so it's treated as settled"
        );

        // Change an UNRELATED file so this pass actually re-runs the indexing loop (not just the
        // empty-delta hot-path early return) — bad.doc's unchanged sig must keep it out of
        // `delta.changed` entirely, so it's never re-attempted.
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world again\n").unwrap();
        let s2 = index_dir_at(&roots, state.path(), false).unwrap();
        assert_eq!(
            s2.permanent_skips, 0,
            "an unchanged permanently-bad file is not re-attempted next pass"
        );
    }

    /// Task 11 (integration): a transient READ failure that recovers WITHIN `with_read_retry`'s
    /// budget (`K < read_retries()` armed failures, so the call that finally succeeds is still
    /// inside the loop) must be fully absorbed by a single `index_dir_at` pass — the file ends up
    /// indexed with its NEW content, `transient_failures` stays 0, and nothing is lost. Contrasts
    /// with `index_dir_at_locked_transient_reverts_to_old_sig_and_preserves_doc` (Task 5), which
    /// arms `read_retries() + 1` failures to exhaust the budget instead.
    #[test]
    fn transient_k_times_then_indexed() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.md"), b"# X\noriginal term\n").unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest

        std::fs::write(dir.path().join("x.md"), b"# X\nrecovered term here\n").unwrap();
        let abs = abs_root(dir.path()).join("x.md");
        let k = read_retries().saturating_sub(1).max(1); // K < read_retries()
        read_fault::arm_read(&abs, k, std::io::ErrorKind::TimedOut, None);

        let stats = index_dir_at(&roots, state.path(), false).unwrap();
        read_fault::clear();

        assert_eq!(
            stats.transient_failures, 0,
            "retries absorbed it within the pass: {stats:?}"
        );
        assert_eq!(stats.removed, 0);
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("recovered", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("x.md")),
            "the file is indexed with its new content, nothing lost"
        );
    }

    /// Task 11 (integration): regression guard for the bad-`.doc` skip, exercised end-to-end
    /// across two REAL passes (the first a full `index_dir_at`, the second the production
    /// `freshen_blocking_at` path) instead of two `index_dir_at` calls — a genuinely-corrupt file
    /// (no `io::Error` in its chain, so `is_transient` is false) is counted exactly once as a
    /// `permanent_skips`, and a later freshen — even via the scoped path — never re-attempts it.
    #[test]
    fn permanent_corrupt_indexed_once_not_retried() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world\n").unwrap();
        std::fs::write(
            dir.path().join("bad.doc"),
            b"this is not a real CFB .doc file",
        )
        .unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];

        let s1 = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(
            s1.permanent_skips, 1,
            "the corrupt file is exactly one permanent skip: {s1:?}"
        );

        // Touch an unrelated file (and bump the root's own mtime so the SCOPED freshen path
        // actually re-walks this dir instead of short-circuiting on an unchanged dirsig) so the
        // second pass runs the real indexing loop rather than the empty-delta hot path.
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world again\n").unwrap();
        filetime::set_file_mtime(
            dir.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();
        let s2 =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            s2.permanent_skips, 0,
            "the second freshen does not re-attempt the already-settled bad file: {s2:?}"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("again", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("ok.md")),
            "the unrelated file's update is indexed normally"
        );
    }

    /// Task 11 (integration): a transient STAT failure during a freshen must not just preserve the
    /// doc this pass (Task 4) — it must leave the file's DIR unsettled so the change it masked is
    /// picked up on the very next freshen, with no fault armed. Uses the cross-platform `TimedOut`
    /// kind (no errno): `is_transient`'s errno table is unix-only (see its doc comment), so an
    /// errno-keyed fault would silently fail to classify as transient on Windows — the same choice
    /// every other seam call in this file makes.
    #[test]
    fn transient_stat_marks_dir_unsettled_and_rescans() {
        use crate::root::Root;
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.md"), b"# X\noriginal term\n").unwrap();
        let roots = [Root {
            label: String::new(),
            path: dir.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest + dirsig

        std::fs::write(dir.path().join("x.md"), b"# X\nrevised term now\n").unwrap();
        // A content-only edit doesn't bump the parent dir's own mtime (that only tracks
        // add/remove/rename of entries) — force it deterministically so the scoped freshen path
        // actually re-walks this dir instead of hitting the unchanged-dirsig fast path, same
        // technique `reindex_scoped_rescan_skips_unrelated_dir` uses for a coarse-granularity FS
        // clock.
        filetime::set_file_mtime(
            dir.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();
        let abs = abs_root(dir.path()).join("x.md");
        read_fault::arm_stat(&abs, 1, std::io::ErrorKind::TimedOut, None);

        let _s1 =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        read_fault::clear();
        let idx1 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx1.search("revised", 10).unwrap().is_empty(),
            "the transient stat this pass must not surface the new content yet"
        );

        // Next freshen, no fault armed: the dir was left unsettled (dirsig not advanced), so it
        // re-scans and recovers the masked change.
        let _s2 =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        let idx2 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx2.search("revised", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("x.md")),
            "the follow-up freshen recovers the change"
        );
    }

    /// Task 11 (integration): the Task 8 empty-mount hold end-to-end — a root's walk comes back
    /// empty while the root itself stays put, docs stay searchable through the hold (not
    /// mass-removed), and once the root regains its populated form, a follow-up freshen clears the
    /// hold and re-syncs normally (nothing left dangling, nothing genuinely removed).
    #[test]
    fn empty_mount_then_remount_recovers() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let one = b"alpha content one\n";
        let two = b"bravo content two\n";
        std::fs::write(root.path().join("one.md"), one).unwrap();
        std::fs::write(root.path().join("two.md"), two).unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with 2 entries

        // The mount goes empty (share drops out) while the root directory itself stays put — bumps
        // only the root's own dir mtime, same shape `reindex_scoped_rescan_holds_root_on_empty_mount`
        // exercises via the scoped freshen path.
        std::fs::remove_file(root.path().join("one.md")).unwrap();
        std::fs::remove_file(root.path().join("two.md")).unwrap();
        filetime::set_file_mtime(
            root.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();

        let s1 =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert!(s1.empty_mount_holds > 0, "the hold must register: {s1:?}");
        assert_eq!(s1.removed, 0, "held back, not mass-removed: {s1:?}");

        let idx1 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx1.search("alpha", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("one.md")),
            "held doc stays searchable through the hold"
        );
        assert!(
            idx1.search("bravo", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("two.md")),
            "held doc stays searchable through the hold"
        );

        // The mount comes back — the root regains its populated form.
        std::fs::write(root.path().join("one.md"), one).unwrap();
        std::fs::write(root.path().join("two.md"), two).unwrap();
        filetime::set_file_mtime(
            root.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(60),
            ),
        )
        .unwrap();

        let s2 =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            s2.empty_mount_holds, 0,
            "the hold clears once the root is populated again: {s2:?}"
        );
        assert_eq!(s2.removed, 0, "nothing genuinely removed: {s2:?}");

        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.len(),
            2,
            "both docs re-synced normally: {:?}",
            manifest.files
        );
        let idx2 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(idx2
            .search("alpha", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("one.md")));
        assert!(idx2
            .search("bravo", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("two.md")));
    }

    #[test]
    fn ensure_fresh_skips_schema_migration_when_nothing_changed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# Hi\nhello world\n").unwrap();
        let sig = file_sig(dir.path().join("a.md").as_path()).unwrap();
        let mut old = Manifest::default();
        old.files.insert("a.md".into(), sig);
        old.index_schema_version = 1;
        old.save(dir.path()).unwrap();

        let s = ensure_fresh(dir.path()).unwrap();
        assert_eq!(s.added, 0);
        assert_eq!(s.removed, 0);
        assert_eq!(Manifest::load(dir.path()).index_schema_version, 1);
    }

    #[test]
    fn index_is_stale_fires_only_on_a_populated_old_manifest() {
        // Previously-populated manifest at an old schema: this is the degrading-silently case —
        // `open_or_create_at` must warn.
        let mut populated_old = Manifest::default();
        populated_old.files.insert(
            "a.md".into(),
            FileSig {
                mtime_secs: 0,
                size: 1,
            },
        );
        populated_old.index_schema_version = INDEX_SCHEMA_VERSION - 1;
        assert!(
            index_is_stale(&populated_old),
            "a populated manifest recorded at an older schema must be flagged stale"
        );

        // Fresh/never-indexed corpus: `Manifest::default()` also reads as an old schema version
        // (default < INDEX_SCHEMA_VERSION), but there is no index to be stale yet. This is the
        // trap the `!files.is_empty()` guard exists for — drop that guard and this assertion
        // fails because an empty manifest reads as stale too.
        let fresh = Manifest::default();
        assert!(
            !index_is_stale(&fresh),
            "a never-indexed corpus (empty manifest) must never be flagged stale"
        );
    }

    #[test]
    fn ensure_fresh_noop_then_picks_up_change() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# T\ncontracts\n").unwrap();
        let s1 = ensure_fresh(dir.path()).unwrap();
        assert_eq!(s1.added, 1);

        // nothing changed → cheap no-op, no writes
        let s2 = ensure_fresh(dir.path()).unwrap();
        assert_eq!(s2.added, 0);
        assert_eq!(s2.removed, 0);

        // change on disk → picked up automatically, searchable
        fs::write(
            dir.path().join("a.md"),
            "# T\ncontracts delivery regulation\n",
        )
        .unwrap();
        let s3 = ensure_fresh(dir.path()).unwrap();
        assert_eq!(s3.added, 1);
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("regulation", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("a.md")));
    }

    #[test]
    fn index_dir_skips_when_index_lock_held() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha\n").unwrap();

        // Stand in for another process that is already indexing this base.
        let held = crate::index::lock::try_index_lock(dir.path());
        assert!(held.is_some(), "the test itself holds the index lock");

        // Under contention index_dir must SKIP: no work reported, nothing written -- and it must
        // SAY so. The assertion used to be `stats == IndexStats::default()`, which was a proxy for
        // this comment's "no work reported"; it is exactly the wrong proxy now, because telling a
        // contended pass apart from an empty-but-successful one is the point of `contended`.
        let stats = index_dir(dir.path(), false).unwrap();
        assert_eq!(stats.added, 0, "contended index_dir reports no work");
        assert_eq!(stats.removed, 0, "contended index_dir reports no work");
        assert_eq!(stats.unchanged, 0, "contended index_dir reports no work");
        assert!(
            stats.contended,
            "and it says why nothing was done, rather than looking like an empty success"
        );
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("alpha", 10).unwrap().is_empty(),
            "no document indexed while the lock was held"
        );

        // Once the holder releases, the lock is free and indexing proceeds normally.
        drop(held);
        let stats2 = index_dir(dir.path(), false).unwrap();
        assert_eq!(stats2.added, 1, "released: index_dir indexes the file");
        let idx2 = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            !idx2.search("alpha", 10).unwrap().is_empty(),
            "document searchable after the lock is released"
        );
    }

    #[test]
    fn index_dir_indexes_loose_images() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("Diagrams")).unwrap();
        std::fs::write(dir.path().join("Diagrams").join("bus.png"), b"\x89PNG\r\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("bus", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("bus.png")),
            "loose image is searchable by name"
        );
    }

    #[test]
    fn dir_mtime_map_keys_and_changes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join("b.md"), b"# B\ny\n").unwrap();
        // Aged so the fold is settled: a file younger than FRESH_WINDOW_SECS contributes nothing
        // to its directory, so two maps taken either side of that boundary differ with nothing
        // behind it. Aging makes the equality below deterministic rather than timing-dependent.
        age(&dir.path().join("a.md"), 3600);
        age(&dir.path().join("sub").join("b.md"), 3600);
        let m1 = dir_mtime_map(dir.path()).unwrap();
        assert!(m1.contains_key("c:"), "root dir present as c:");
        assert!(m1.contains_key("c:sub"), "subdir present as c:sub");
        // Adding a file bumps its parent dir's mtime entry.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("sub").join("c.md"), b"# C\nz\n").unwrap();
        let m2 = dir_mtime_map(dir.path()).unwrap();
        assert_ne!(m1.get("c:sub"), m2.get("c:sub"), "sub mtime changed");
        assert_eq!(
            m1.get("c:"),
            m2.get("c:"),
            "root unchanged (no direct child added)"
        );
        // The aggregate signature wrapper still works and is stable across calls.
        let s = dir_mtime_signature(dir.path()).unwrap();
        assert_eq!(
            s,
            dir_mtime_signature(dir.path()).unwrap(),
            "aggregate signature stable"
        );
    }

    #[test]
    fn dir_signature_changes_on_file_add_and_ignores_pure_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        // Aged for the reason in `dir_mtime_map_keys_and_changes`: the fold leaves young files out,
        // so an equality across the ten-second boundary would fail with nothing behind it.
        age(&dir.path().join("a.md"), 3600);
        let s1 = dir_mtime_signature(dir.path()).unwrap();
        assert_eq!(
            s1,
            dir_mtime_signature(dir.path()).unwrap(),
            "signature is stable when nothing changes"
        );

        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("b.md"), b"# B\ny\n").unwrap(); // same dir, new file
        let s2 = dir_mtime_signature(dir.path()).unwrap();
        assert_ne!(
            s1, s2,
            "adding a file in an existing dir must change the signature"
        );

        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join("c.md"), b"# C\nz\n").unwrap();
        assert_ne!(
            s2,
            dir_mtime_signature(dir.path()).unwrap(),
            "new subdir + file changes the signature"
        );
    }

    #[test]
    fn dir_signature_ignores_hidden_dir_but_tracks_real_changes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git").join("head"), b"placeholder\n").unwrap();
        // Aged for the reason in `dir_mtime_map_keys_and_changes`.
        age(&dir.path().join("a.md"), 3600);
        let s1 = dir_mtime_signature(dir.path()).unwrap();

        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join(".git").join("index"), b"placeholder\n").unwrap();
        assert_eq!(
            s1,
            dir_mtime_signature(dir.path()).unwrap(),
            "a hidden dir like .git must not perturb the signature"
        );

        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("b.md"), b"# B\ny\n").unwrap();
        assert_ne!(
            s1,
            dir_mtime_signature(dir.path()).unwrap(),
            "a real corpus file add still changes the signature"
        );
    }

    #[test]
    fn index_one_file_updates_only_that_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha original\n").unwrap();
        std::fs::write(dir.path().join("b.md"), b"# B\nbravo stays\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        // Edit a.md in place.
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha rewritten sentinel\n").unwrap();
        let _lock = crate::index::lock::try_index_lock(dir.path()).unwrap();
        index_one_file_locked(dir.path(), "a.md").unwrap();
        drop(_lock);
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "new text indexed"
        );
        assert!(
            idx.search("original", 10).unwrap().is_empty(),
            "old text dropped"
        );
        assert!(
            idx.search("bravo", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("b.md")),
            "other file untouched"
        );
        assert_eq!(
            Manifest::load(dir.path()).files.get("a.md"),
            Some(&file_sig(&dir.path().join("a.md")).unwrap())
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn index_one_file_resolves_reference_with_fresh_provenance_sig() {
        // The by_canon/link_reference block is the risky part of index_one_file_locked: it re-stamps
        // this file's REFERENCES edge(s) with a FileSig for provenance. That signature must be the
        // freshly-computed post-edit one (what index_file_into just returned), not a stale copy read
        // from the manifest loaded before this call updated it — otherwise provenance silently
        // diverges from what a full reindex would record for the same edit.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nsee [b](b.md)\n").unwrap();
        std::fs::write(dir.path().join("b.md"), b"# B\nbravo\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        // Edit a.md, keeping the link to b.md, so index_one_file_locked must re-resolve it. The
        // edited body is a different length than the original, so `size` alone guarantees a
        // different FileSig regardless of mtime_secs resolution.
        std::fs::write(
            dir.path().join("a.md"),
            b"# A\nsentinel edit\nsee [b](b.md)\n",
        )
        .unwrap();
        let _lock = crate::index::lock::try_index_lock(dir.path()).unwrap();
        index_one_file_locked(dir.path(), "a.md").unwrap();
        drop(_lock);

        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        assert!(
            crate::graph::traverse::neighbors(&g, "a.md", None, 1)
                .unwrap()
                .contains(&"b.md".to_string()),
            "REFERENCES edge a.md -> b.md re-resolved after single-file reindex"
        );

        let fresh_sig = file_sig(&dir.path().join("a.md")).unwrap();
        let edge = g
            .all_edges()
            .unwrap()
            .into_iter()
            .find(|e| e.edge_type == "REFERENCES" && e.from == "a.md" && e.to == "b.md")
            .expect("REFERENCES edge a.md -> b.md exists");
        assert_eq!(
            edge.prov.file_sig,
            Some(fresh_sig),
            "REFERENCES edge provenance must carry a.md's post-edit signature, not a stale pre-edit one"
        );
    }

    #[test]
    fn index_one_file_matches_full_reindex_for_that_file() {
        // Golden: after the same edit, index_one_file_locked(X) yields the same searchable state for X
        // as a full index_dir(force). (Chunk-level equivalence via search; graph auto-edges by source;
        // a cross-file link from a.md to b.md exercises the by_canon/link_reference resolution path too.)
        let build = |single: bool| -> (Vec<String>, u64, Vec<(String, String)>) {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("a.md"),
                b"# A\none\nsee [b](b.md)\n## S2\ntwo\n",
            )
            .unwrap();
            std::fs::write(dir.path().join("b.md"), b"# B\nbravo\n").unwrap();
            index_dir(dir.path(), true).unwrap();
            std::fs::write(
                dir.path().join("a.md"),
                b"# A\none edited\nsee [b](b.md)\n## S2\ntwo\n### S3\nthree\n",
            )
            .unwrap();
            if single {
                let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
                index_one_file_locked(dir.path(), "a.md").unwrap();
            } else {
                index_dir(dir.path(), false).unwrap();
            }
            let idx = DocIndex::open_or_create(dir.path()).unwrap();
            let mut hits: Vec<String> = idx
                .search("edited three", 20)
                .unwrap()
                .into_iter()
                .map(|h| h.path)
                .collect();
            hits.sort();
            let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
            let mut refs: Vec<(String, String)> = g
                .all_edges()
                .unwrap()
                .into_iter()
                .filter(|e| e.edge_type == "REFERENCES")
                .map(|e| (e.from, e.to))
                .collect();
            refs.sort();
            (hits, g.node_count().unwrap(), refs)
        };
        assert_eq!(
            build(true),
            build(false),
            "single-file reindex equals full delta reindex for the edited file, including its REFERENCES edges"
        );
    }

    #[test]
    fn reindex_dirs_matches_full_across_scenarios() {
        // Golden: for each mutation, a scoped pass over the affected dirs yields the same searchable
        // state + graph (nodes + auto edges) as a full index_dir(force) on the same final disk state.
        let mutate = |p: &std::path::Path| {
            std::fs::write(p.join("a.md"), b"# A\nalpha [c](sub/c.md)\n").unwrap();
            std::fs::create_dir_all(p.join("sub")).unwrap();
            std::fs::write(p.join("sub").join("c.md"), b"# C\ngamma\n").unwrap();
        };
        let scenario = |apply: &dyn Fn(&std::path::Path),
                        scoped: bool|
         -> (Vec<String>, u64, Vec<(String, String)>) {
            let dir = tempfile::tempdir().unwrap();
            mutate(dir.path());
            index_dir(dir.path(), true).unwrap();
            let before = dir_mtime_map(dir.path()).unwrap();
            apply(dir.path());
            let after = dir_mtime_map(dir.path()).unwrap();
            if scoped {
                // Production classification: the same `diff_corpus_dirs` + `notes_submap_changed`
                // calls `freshen_blocking` makes, so this golden test guards the real
                // scoped-vs-full equivalence, not a local approximation of it.
                let (changed, added, removed) = diff_corpus_dirs(&before, &after);
                let notes = notes_submap_changed(&before, &after);
                let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
                reindex_dirs_locked(dir.path(), &after, &changed, &added, &removed, notes).unwrap();
            } else {
                index_dir(dir.path(), false).unwrap();
            }
            let idx = DocIndex::open_or_create(dir.path()).unwrap();
            let mut hits: Vec<String> = idx
                .search("alpha gamma delta", 50)
                .unwrap()
                .into_iter()
                .map(|h| h.path)
                .collect();
            hits.sort();
            let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
            let mut refs: Vec<(String, String)> = g
                .all_edges()
                .unwrap()
                .into_iter()
                .filter(|e| e.edge_type == "REFERENCES")
                .map(|e| (e.from.clone(), e.to.clone()))
                .collect();
            refs.sort();
            (hits, g.node_count().unwrap(), refs)
        };
        // add a new file in a subdir
        let add = |p: &std::path::Path| {
            std::fs::write(p.join("sub").join("d.md"), b"# D\ndelta\n").unwrap()
        };
        assert_eq!(scenario(&add, true), scenario(&add, false), "add");
        // edit a file
        let edit = |p: &std::path::Path| {
            std::fs::write(p.join("sub").join("c.md"), b"# C\ngamma edited delta\n").unwrap()
        };
        assert_eq!(scenario(&edit, true), scenario(&edit, false), "edit");
        // remove a file
        let rm = |p: &std::path::Path| std::fs::remove_file(p.join("sub").join("c.md")).unwrap();
        assert_eq!(scenario(&rm, true), scenario(&rm, false), "remove-file");
        // remove a dir
        let rmdir = |p: &std::path::Path| std::fs::remove_dir_all(p.join("sub")).unwrap();
        assert_eq!(
            scenario(&rmdir, true),
            scenario(&rmdir, false),
            "remove-dir"
        );
        // delete the referenced doc (sub/c.md) — a.md's edge to it must be gone in BOTH
        // (covered by remove-file above, since a.md -> sub/c.md).
    }

    #[test]
    fn reindex_dirs_respects_gitignore_without_a_git_repo() {
        // Regression: the scoped per-dir walk in `reindex_dirs_locked` must set `require_git(false)`
        // like the reference walkers (`walk::walk_files`, `collect_dir_mtimes`) do — `require_git`
        // defaults to `true` in the `ignore` crate, so `.gitignore` is honored only inside a git
        // repo. No `.git` dir is created here on purpose: the bug only shows on a non-git corpus.
        let build = |scoped: bool| -> (Vec<String>, u64, Vec<(String, String)>) {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join(".gitignore"), b"ignored.md\n").unwrap();
            std::fs::write(dir.path().join("a.md"), b"# A\nkeep\n").unwrap();
            std::fs::write(dir.path().join("ignored.md"), b"# X\nshould not appear\n").unwrap();
            index_dir(dir.path(), true).unwrap();
            let before = dir_mtime_map(dir.path()).unwrap();
            // Touch the root dir (which also contains ignored.md) so the scoped pass rescans it.
            std::fs::write(dir.path().join("b.md"), b"# B\nother\n").unwrap();
            let after = dir_mtime_map(dir.path()).unwrap();
            if scoped {
                let (changed, added, removed) = diff_corpus_dirs(&before, &after);
                let notes = notes_submap_changed(&before, &after);
                let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
                reindex_dirs_locked(dir.path(), &after, &changed, &added, &removed, notes).unwrap();
            } else {
                index_dir(dir.path(), false).unwrap();
            }
            let idx = DocIndex::open_or_create(dir.path()).unwrap();
            assert!(
                idx.search("appear", 10).unwrap().is_empty(),
                "gitignored file must not be indexed even without a .git dir (scoped={scoped})"
            );
            assert!(
                !Manifest::load(dir.path()).files.contains_key("ignored.md"),
                "gitignored file must not be recorded in the manifest (scoped={scoped})"
            );
            let mut hits: Vec<String> = idx
                .search("keep other", 50)
                .unwrap()
                .into_iter()
                .map(|h| h.path)
                .collect();
            hits.sort();
            let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
            let mut refs: Vec<(String, String)> = g
                .all_edges()
                .unwrap()
                .into_iter()
                .filter(|e| e.edge_type == "REFERENCES")
                .map(|e| (e.from.clone(), e.to.clone()))
                .collect();
            refs.sort();
            (hits, g.node_count().unwrap(), refs)
        };
        assert_eq!(
            build(true),
            build(false),
            "scoped matches full: gitignored file excluded from both"
        );
    }

    /// Finding-4 (buffer-then-swap): a transient read failure during `extract_file` must NOT lose
    /// the prior doc. Before the fix, `index_file_into` deleted the old chunks/auto-edges BEFORE
    /// extracting, so a failed read this pass left the doc gone once the caller committed. Arming
    /// the injected read fault (`read_fault::arm_read`) reproduces the failure deterministically —
    /// no real network/flaky-fs needed.
    #[test]
    #[cfg(feature = "graph")]
    fn index_file_into_preserves_prior_doc_when_read_fails() {
        // Two headings so a.md produces at least one auto-structural NODE (Document/Section) AND
        // one auto-structural EDGE (the sequential link between the two sections) — the graph
        // assertion below needs a real edge to discriminate the bug, not just a node.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("a.md"),
            b"# Intro\nhello alpha\n## Body\nworld beta\n",
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("alpha", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "sanity: original doc is indexed before the injected failure"
        );

        let graph = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        // Snapshot the GRAPH state for a.md's auto layer before the injected failure. This is the
        // layer the pre-fix code ACTUALLY loses data on: `graph.delete_auto_by_source` runs a
        // plain autocommit sqlite DELETE (no transaction wrapper), so pre-fix it deletes a.md's
        // auto nodes/edges immediately — permanently, independent of whatever the tantivy
        // `IndexWriter` has staged (tantivy deletes aren't durable without a `commit()`, so a
        // tantivy-only assertion can't tell buggy from fixed).
        let auto_snapshot = |g: &crate::graph::store::GraphStore| -> (usize, usize) {
            let nodes = g
                .all_nodes()
                .unwrap()
                .into_iter()
                .filter(|n| n.prov.source_path == "a.md" && n.prov.origin.starts_with("auto-"))
                .count();
            let edges = g
                .all_edges()
                .unwrap()
                .into_iter()
                .filter(|e| e.prov.source_path == "a.md" && e.prov.origin.starts_with("auto-"))
                .count();
            (nodes, edges)
        };
        let before = auto_snapshot(&graph);
        assert!(before.0 > 0, "sanity: a.md produced auto graph node(s)");
        assert!(
            before.1 > 0,
            "sanity: a.md produced at least one auto graph edge (sequential section link)"
        );

        let mut writer = with_writer_retry(|| idx.index.writer(50_000_000)).unwrap();
        let abs = idx.doc_file("a.md");
        read_fault::arm_read(&abs, 1, std::io::ErrorKind::TimedOut, None);
        let mut links: Vec<(String, String)> = Vec::new();
        let result = index_file_into(&idx, &graph, &writer, "a.md", &abs, &mut links);
        assert!(
            result.is_err(),
            "a read failure must surface as Err, not a silent None"
        );
        read_fault::clear();

        // The graph's auto nodes/edges for a.md must be UNCHANGED: pre-fix, delete_auto_by_source
        // committed (autocommit sqlite) BEFORE the failed read, so this goes RED against pre-fix
        // (before.1 nodes/edges gone, after == (0, 0)) and GREEN with buffer-then-swap.
        let after = auto_snapshot(&graph);
        assert_eq!(
            before, after,
            "a.md's auto graph nodes/edges must survive a read failure this pass"
        );

        // tantivy side too: commit (a no-op here since nothing was ever staged) and confirm via a
        // fresh reader that the prior doc is still searchable.
        with_writer_retry(|| writer.commit()).unwrap();
        drop(writer);
        let idx2 = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx2.search("alpha", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "prior doc must survive a read failure this pass"
        );
    }

    /// Finding-3 regression guard: `index_file_into` stores the labeled `doc_key` it was PASSED,
    /// never a bare relpath re-derived internally. Deviation from the task brief: the brief's
    /// snippet checks ordinal `0`, but `index_file_into`'s per-chunk ordinal starts at `1` (see
    /// `read_chunk_by_ord_returns_body_and_neighbors`) — ordinal `0` never exists for
    /// any key, labeled or bare, so it can't discriminate the bug this test guards against. Using
    /// the real first ordinal (`1`) keeps the same intent while actually being able to fail.
    #[test]
    fn index_file_into_persists_labeled_doc_key() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("x.md"), b"# X\nhello\n").unwrap();
        let roots = vec![
            Root {
                label: "docs".into(),
                path: a.path().into(),
            },
            Root {
                label: "specs".into(),
                path: b.path().into(),
            },
        ];
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        let graph = crate::graph::store::GraphStore::open(state.path()).unwrap();
        let mut writer = with_writer_retry(|| idx.index.writer(50_000_000)).unwrap();
        let mut links: Vec<(String, String)> = Vec::new();
        let abs = idx.doc_file("docs/x.md");
        index_file_into(&idx, &graph, &writer, "docs/x.md", &abs, &mut links).unwrap();
        with_writer_retry(|| writer.commit()).unwrap();

        let idx2 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx2.read_chunk_by_ord("docs/x.md", 1).unwrap().is_some(),
            "the labeled doc_key is persisted verbatim"
        );
        assert!(
            idx2.read_chunk_by_ord("x.md", 1).unwrap().is_none(),
            "no bare relpath was recomputed internally"
        );
    }
}

#[cfg(test)]
mod search_tests {
    use super::*;
    #[cfg(feature = "notebook")]
    use std::fs;
    use std::path::PathBuf;

    fn chunk(path: &str, text: &str) -> Chunk {
        Chunk::nested(
            PathBuf::from(path),
            "md".into(),
            vec!["S".into()],
            text.into(),
        )
    }

    /// The graph-less half of [`shared_reader_is_stale_until_reopen_when_watcher_is_dead`].
    ///
    /// An embedded host at `Tier::Reader` holds a bare `DocIndex` and has nothing to implement
    /// `ReaderSwap` over, so it writes that seam itself and each one diverges.
    /// [`crate::index::freshen::IndexHandle`] is that holder, and this asserts the single thing it
    /// exists for: after a commit made through ANOTHER instance — which is how freshen commits —
    /// the handle serves a REOPENED index, not the dead reader it was holding.
    #[test]
    fn a_bare_index_handle_surfaces_a_commit_made_through_another_instance() {
        use crate::index::freshen::{IndexHandle, ReaderSwap};
        use tantivy::ReloadPolicy;

        let dir = tempfile::tempdir().unwrap();
        let mut bare = DocIndex::open_or_create(dir.path()).unwrap();
        // Defeat the background watcher — the network-share reality this handle is for.
        bare.reader = bare
            .index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .unwrap();
        let handle = IndexHandle::from_index(bare);

        let external = DocIndex::open_or_create(dir.path()).unwrap();
        external
            .write_chunks(&[chunk("a.md", "alpha content")])
            .unwrap();

        assert!(
            handle.index().search("alpha", 10).unwrap().is_empty(),
            "sanity: the held reader cannot see a commit made elsewhere"
        );
        handle.refresh_reader().unwrap();
        assert!(
            !handle.index().search("alpha", 10).unwrap().is_empty(),
            "refresh_reader must REOPEN the index, not merely reload a watcher-less reader"
        );
    }

    #[test]
    fn ranked_search_finds_by_inflected_query() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            chunk("a.md", "Delivery contracts have been signed"),
            chunk("b.md", "unrelated other content"),
        ])
        .unwrap();

        // Query uses a different inflection ("contract") than the doc ("contracts").
        let hits = idx.search("contract", 10).unwrap();
        assert!(!hits.is_empty(), "stemmed query should match inflected doc");
        assert_eq!(hits[0].path, "a.md");
        assert!(hits[0].score > 0.0);
        assert!(!hits[0].snippet.is_empty());
    }

    /// The core of the search-reader staleness bug, made deterministic. A long-lived shared reader
    /// picks up a commit made through a SEPARATE `Index` (as the server's freshen does) only via
    /// tantivy's background filesystem watcher — which is dead on the network folders this daemon
    /// targets. We emulate that here by forcing the shared reader to `ReloadPolicy::Manual` (no
    /// watcher). The reader is then STALE for a new file (the bug), and RE-OPENING the index — what
    /// `GraphHandle::refresh_idx` does on a freshen — is what surfaces it. (A bare `reload()` also
    /// surfaces it, but its error was swallowed and it was skipped when the local delta was 0; the
    /// fix reopens through the transient-FS-retry path and propagates the error.)
    #[test]
    fn shared_reader_is_stale_until_reopen_when_watcher_is_dead() {
        use tantivy::ReloadPolicy;
        let dir = tempfile::tempdir().unwrap();
        let mut shared = DocIndex::open_or_create(dir.path()).unwrap();
        // Defeat the background watcher — the network-share reality.
        shared.reader = shared
            .index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .unwrap();
        shared
            .write_chunks(&[chunk("a.md", "alpha content")])
            .unwrap();
        assert!(
            !shared.search("alpha", 10).unwrap().is_empty(),
            "sanity: the pre-existing file is visible"
        );

        // A NEW file is committed through a SEPARATE index instance (mirrors freshen's own `Index`).
        let external = DocIndex::open_or_create(dir.path()).unwrap();
        external
            .write_chunks(&[
                chunk("a.md", "alpha content"),
                chunk("b.md", "beta latecomer content"),
            ])
            .unwrap();

        // The bug: with no watcher and no explicit refresh, the shared reader misses it.
        assert!(
            shared.search("latecomer", 10).unwrap().is_empty(),
            "regression: a dead-watcher shared reader must be stale before an explicit refresh"
        );

        // The fix: re-opening the index (what GraphHandle::refresh_idx does) surfaces the commit.
        let reopened = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            reopened
                .search("latecomer", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.contains("b.md")),
            "a freshly re-opened index must see the externally committed file"
        );
    }

    #[test]
    fn heading_less_chunk_stores_empty_location_not_ord() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // A chunk with an empty location (what PDFs/heading-less office chunks will emit).
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("d.md"),
            "md".into(),
            String::new(),
            "body".into(),
        )])
        .unwrap();
        // location field for ord 1 must be empty, NOT "1".
        assert_eq!(
            idx.location_for_ord("d.md", 1).unwrap(),
            Some(String::new())
        );
    }

    /// The stored form must go through serde, not be written raw. A label that looks like a JSON
    /// array is the case that tells the two apart: written raw it reads back as a `Path`.
    #[test]
    fn a_label_that_looks_like_an_array_round_trips_as_a_label() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("d.md"),
            "md".into(),
            "[\"a\"]".into(),
            "body".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.location_of("d.md", 1).unwrap(),
            Some(Location::Label("[\"a\"]".into())),
            "a label whose text IS a JSON array must come back a label, not a one-segment path"
        );
        assert_eq!(
            idx.location_for_ord("d.md", 1).unwrap(),
            Some("[\"a\"]".to_string()),
            "and it renders verbatim"
        );
    }

    /// JSON-special characters in a label survive byte-identically — the other half of "not raw".
    #[test]
    fn a_label_with_quotes_and_backslashes_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let label = "say \"hi\" \\ bye";
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("d.md"),
            "md".into(),
            label.into(),
            "body".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.location_of("d.md", 1).unwrap(),
            Some(Location::Label(label.into()))
        );
        assert_eq!(
            idx.location_for_ord("d.md", 1).unwrap(),
            Some(label.to_string()),
            "the quoting is the storage layer's, never the author's text"
        );
    }

    /// The segments come back as they were emitted, separator and all — the case that was
    /// unrepresentable before and is the whole reason the stored form is structured.
    #[test]
    fn segments_containing_the_separator_survive_an_index_pass() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::nested(
            PathBuf::from("d.md"),
            "md".into(),
            vec!["A > B".into(), "C".into()],
            "needle body".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.location_of("d.md", 1).unwrap(),
            Some(Location::Path(vec!["A > B".into(), "C".into()])),
            "two segments, the first of which contains the separator"
        );
        // And every consumer still sees the one rendering it always saw.
        assert_eq!(
            idx.location_for_ord("d.md", 1).unwrap(),
            Some("A > B > C".to_string())
        );
        let hits = idx.search("needle", 10).unwrap();
        assert_eq!(hits[0].location, "A > B > C", "a hit carries the rendering");
    }

    /// The note write path has no `Chunk` in scope and so is the one place a hand-written JSON
    /// literal could have been spelled out: an unquoted `note` compiles and then fails to parse,
    /// and `stored_location` then reads it as an EMPTY label rather than the raw `note` — which is
    /// why the structural assertion, not the rendered one, is what catches it.
    ///
    /// Both note writes are driven, because there are two and a test on one of them is not a test
    /// on the other: `index_dir` reaches `index_dir_at_locked`'s, and the scoped-reindex phase
    /// below reaches the freshen pass's in `reindex_dirs_at_locked`.
    #[cfg(feature = "notebook")]
    #[test]
    fn a_notes_stored_location_round_trips_as_the_label_note() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let note_dir = dir.path().join(".glossa").join("notes").join("doc.md");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(note_dir.join("limits.csp"), b"sentinel note text").unwrap();
        index_dir(dir.path(), false).unwrap();

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert_eq!(
            idx.location_of("doc.md/limits.csp", 1).unwrap(),
            Some(Location::Label("note".into())),
            "the note's location parses back as a label; an unquoted `note` would read empty"
        );
        assert_eq!(
            idx.location_for_ord("doc.md/limits.csp", 1).unwrap(),
            Some("note".to_string())
        );

        // A SECOND note, indexed through the scoped freshen path rather than `index_dir` — the
        // same classification `freshen_blocking` computes, handed to `reindex_dirs_locked`. A new
        // note bumps only an `n:` dir key, so the corpus classification can come back empty and
        // `scan_scoped_delta_at` then falls back to the full scan; either way its notes half
        // (`scan_notes_delta`, unconditional) reports the note and the freshen notes pass writes
        // it. The two writes are textually identical, so this pins the second serializer call
        // rather than trusting that they stay that way.
        let before = dir_mtime_map(dir.path()).unwrap();
        fs::write(note_dir.join("second.csp"), b"second sentinel note").unwrap();
        let after = dir_mtime_map(dir.path()).unwrap();
        let (changed, added, removed) = diff_corpus_dirs(&before, &after);
        let notes_touched = notes_submap_changed(&before, &after);
        {
            let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
            reindex_dirs_locked(
                dir.path(),
                &after,
                &changed,
                &added,
                &removed,
                notes_touched,
            )
            .unwrap();
        }

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert_eq!(
            idx.location_of("doc.md/second.csp", 1).unwrap(),
            Some(Location::Label("note".into())),
            "the freshen pass's note write must serialize the label too"
        );
        assert_eq!(
            idx.location_for_ord("doc.md/second.csp", 1).unwrap(),
            Some("note".to_string())
        );
    }

    /// The store round-trips every location the office fixtures produce: for each chunk the
    /// extractors emit, what comes back out of the index is the same `Location` that went in
    /// (shape included — which the stored rendering could never carry), and it renders to that
    /// chunk's own `display()`.
    ///
    /// That is the half this test can prove on its own. Invariant 7 — "and that rendering is what
    /// the same corpus rendered before this plan" — rests on the OTHER half, which is Task 2's:
    /// the extractors' `display()` output was held byte-identical there, with the one empty-docx-
    /// heading exception pinned beside the code that can reach it (`extract::office_chunk`).
    /// Together they cover the invariant; this test alone pins storage, not history.
    ///
    /// `sample_chart.docx` earns its place: `ooxml_chart` builds its chart chunk with
    /// `Chunk::labelled` because OOXML charts have not been given a parent yet (ODF's have, see
    /// `odf_chart.rs`) — not because a chart can't have one — so the `Chart:`-plus-flat-label
    /// predicate below becomes unsatisfiable the moment that OOXML work lands and it switches to
    /// `Chunk::nested`.
    #[test]
    fn fixture_locations_render_unchanged_and_keep_their_shape() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let mut shapes = (0usize, 0usize); // (paths, labels) seen across the whole set
        for name in [
            "sample.docx",
            "sample_table.docx",
            "sample_chart.docx",
            "sample_chart.xlsx",
            "sample.odt",
            "sample.ods",
            "sample.odp",
            "sample_legacy.doc",
            "sample_legacy.xls",
        ] {
            let file = fixtures.join(name);
            let mut chunks = Vec::new();
            crate::extract::extract_file(&file, &mut |c| chunks.push(c)).unwrap();
            assert!(!chunks.is_empty(), "{name}: nothing extracted");
            idx.write_chunks(&chunks).unwrap();
            let key = file.to_string_lossy().to_string();
            for (i, c) in chunks.iter().enumerate() {
                let ord = (i + 1) as u64;
                assert_eq!(
                    idx.location_of(&key, ord).unwrap().as_ref(),
                    Some(&c.location),
                    "{name}#{ord}: the stored location lost its structure"
                );
                assert_eq!(
                    idx.location_for_ord(&key, ord).unwrap(),
                    Some(c.location.display()),
                    "{name}#{ord}: the rendering changed"
                );
                if c.location.is_nested() {
                    shapes.0 += 1;
                } else {
                    shapes.1 += 1;
                }
            }
            if name == "sample_chart.docx" || name == "sample_chart.xlsx" {
                // A chart is an attachment, not a container the author wrote headings into.
                assert!(
                    chunks
                        .iter()
                        .any(|c| c.text.starts_with("Chart:") && !c.location.is_nested()),
                    "the chart chunk's location must be a flat label"
                );
            }
        }
        // Both arms of the stored encoding — a JSON array and a JSON string — are exercised above
        // rather than only one of them (the office fixtures carry sheet and slide names).
        assert!(shapes.0 > 0, "no Path location in the fixture set");
        assert!(shapes.1 > 0, "no Label location in the fixture set");
    }

    #[test]
    fn search_hit_ord_is_the_write_sequence_for_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // A PDF extractor emits one chunk per page in order, so seq == page; ord is that
        // sequence position directly now, with no p.N parse involved.
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.7".into(),
                "irrelevant first page".into(),
            ),
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.7".into(),
                "hot cpu swap".into(),
            ),
        ])
        .unwrap();
        let hits = idx.search("swap", 10).unwrap();
        assert_eq!(
            hits[0].ord, 2,
            "ord is the 1-based write sequence, not a parsed page"
        );
    }

    #[test]
    fn chunk_exists_answers_the_probe_without_the_label() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[chunk("d.md", "first chunk"), chunk("d.md", "second chunk")])
            .unwrap();

        assert!(idx.chunk_exists("d.md", 1).unwrap());
        assert!(
            !idx.chunk_exists("d.md", 99).unwrap(),
            "no chunk #99 in d.md"
        );
        assert!(!idx.chunk_exists("nope.md", 1).unwrap(), "no such document");
    }

    #[test]
    fn display_line_omits_empty_label_keeps_heading() {
        let pdf = RankedHit {
            path: "d.pdf".into(),
            location: String::new(),
            file_type: "pdf".into(),
            ord: 350,
            snippet: "hot swap".into(),
            score: 17.7,
            rel_bm25: 1.0,
            rel_rerank: None,
            same_text: Vec::new(),
        };
        let line = pdf.display_line();
        assert!(line.starts_with("d.pdf#350"), "copy-ready key: {line}");
        assert!(!line.contains(" ·  · "), "no dangling empty label: {line}");
        assert!(!line.contains("p.350"), "no page string: {line}");

        let md = RankedHit {
            path: "d.md".into(),
            location: "Introduction".into(),
            file_type: "md".into(),
            ord: 2,
            snippet: "text".into(),
            score: 3.0,
            rel_bm25: 1.0,
            rel_rerank: None,
            same_text: Vec::new(),
        };
        assert!(
            md.display_line().contains("Introduction"),
            "heading label kept"
        );
    }

    fn bare_hit(score: f32) -> RankedHit {
        RankedHit {
            path: "d.md".into(),
            location: String::new(),
            file_type: "md".into(),
            ord: 1,
            snippet: String::new(),
            score,
            rel_bm25: 0.0,
            rel_rerank: None,
            same_text: Vec::new(),
        }
    }

    /// `rel_bm25` is the fraction of the best BM25 score in the list: the best hit reads 1.0, the
    /// rest are proportional and never 0 (BM25 is non-negative), so a consumer that multiplies by
    /// relevance can still pick the last hit.
    #[test]
    fn rel_bm25_is_the_fraction_of_the_lists_best_score() {
        let mut hits = vec![bare_hit(8.0), bare_hit(4.0), bare_hit(2.0)];
        fill_rel_bm25(&mut hits);
        assert_eq!(hits[0].rel_bm25, 1.0);
        assert_eq!(hits[1].rel_bm25, 0.5);
        assert_eq!(hits[2].rel_bm25, 0.25);
        assert!(
            hits.iter().all(|h| h.rel_rerank.is_none()),
            "BM25 alone never sets rel_rerank"
        );
    }

    /// One hit, equal hits, or a zero maximum: all 1.0, never NaN.
    #[test]
    fn rel_bm25_degenerate_lists_read_one() {
        let mut one = vec![bare_hit(3.3)];
        fill_rel_bm25(&mut one);
        assert_eq!(one[0].rel_bm25, 1.0);

        let mut equal = vec![bare_hit(2.0), bare_hit(2.0)];
        fill_rel_bm25(&mut equal);
        assert!(equal.iter().all(|h| h.rel_bm25 == 1.0));

        let mut zero = vec![bare_hit(0.0), bare_hit(0.0)];
        fill_rel_bm25(&mut zero);
        assert!(zero.iter().all(|h| h.rel_bm25 == 1.0), "{zero:?}");

        let mut none: Vec<RankedHit> = vec![];
        fill_rel_bm25(&mut none); // must not panic

        // `pub fn`, so the doc's "(0, 1], never a NaN" has to survive a caller's junk: a NaN or an
        // infinity must not poison the maximum, and must not come back out as rel_bm25.
        let mut junk = vec![bare_hit(f32::NAN), bare_hit(4.0), bare_hit(f32::INFINITY)];
        fill_rel_bm25(&mut junk);
        assert!(
            junk.iter()
                .all(|h| h.rel_bm25.is_finite() && h.rel_bm25 > 0.0 && h.rel_bm25 <= 1.0),
            "{junk:?}"
        );
        assert_eq!(
            junk[1].rel_bm25, 1.0,
            "the only finite score is the maximum"
        );
    }

    /// `search` fills the field; `search_filtered` reuses `search`'s pool and only filters, so a
    /// filter that drops the best BM25 hit leaves a list with no 1.0 in it — pool-relative by design.
    #[test]
    fn search_fills_rel_bm25_and_filtering_keeps_the_pool_basis() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let sec = |path: &str, ft: &str, text: &str| {
            Chunk::labelled(PathBuf::from(path), ft.into(), String::new(), text.into())
        };
        // "alpha" appears 3x in the .md doc and once in the .txt doc, so the .md hit is BM25's best.
        idx.write_chunks(&[
            sec("a.md", "md", "alpha alpha alpha"),
            sec("b.txt", "txt", "alpha beta"),
        ])
        .unwrap();

        let all = idx.search("alpha", 10).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].path, "a.md");
        assert_eq!(all[0].rel_bm25, 1.0, "best BM25 hit of the list");
        assert!(
            all[1].rel_bm25 > 0.0 && all[1].rel_bm25 < 1.0,
            "{}",
            all[1].rel_bm25
        );

        let txt_only = idx
            .search_filtered("alpha", 10, None, Some("txt"), None)
            .unwrap();
        assert_eq!(txt_only.len(), 1);
        assert_eq!(txt_only[0].path, "b.txt");
        assert_eq!(
            txt_only[0].rel_bm25, all[1].rel_bm25,
            "filtering keeps the value the pool gave; the list has no 1.0 and that is correct"
        );
    }

    #[test]
    fn read_chunk_by_ord_returns_body_and_neighbors() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let sec = |loc: &str, t: &str| {
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec![loc.into()],
                t.into(),
            )
        };
        idx.write_chunks(&[sec("A", "alpha"), sec("B", "bravo"), sec("C", "charlie")])
            .unwrap();

        let mid = idx.read_chunk_by_ord("d.md", 2).unwrap().unwrap();
        assert_eq!(mid.body, "bravo");
        assert_eq!(mid.prev, Some(1));
        assert_eq!(mid.next, Some(3));

        let first = idx.read_chunk_by_ord("d.md", 1).unwrap().unwrap();
        assert_eq!(first.prev, None);
        assert_eq!(first.next, Some(2));

        assert!(idx.read_chunk_by_ord("d.md", 99).unwrap().is_none());
    }

    #[test]
    fn resolve_path_strips_spurious_leading_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("Archive DB\\doc.pdf"),
            "pdf".into(),
            "p.1".into(),
            "x".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.resolve_path("kb-manual\\Archive DB\\doc.pdf")
                .unwrap()
                .as_deref(),
            Some("Archive DB\\doc.pdf")
        );
    }

    #[test]
    fn canonical_document_path_exact_and_tolerant() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("real.pdf"),
            "pdf".into(),
            "p.1".into(),
            "x".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.canonical_document_path("real.pdf").as_deref(),
            Some("real.pdf")
        );
        assert_eq!(
            idx.canonical_document_path("kb-manual\\real.pdf")
                .as_deref(),
            Some("real.pdf")
        );
        assert!(idx.canonical_document_path("missing.pdf").is_none());
        // Section-anchored paths from read/section tool output (`path #ord · label`)
        // reach graph_upsert as `real.pdf#1`; strip the trailing `#<ord>` anchor so a
        // genuinely indexed document still resolves (the model copies the anchored path
        // exactly as the tool prints it). Hallucination guard is preserved below.
        assert_eq!(
            idx.canonical_document_path("real.pdf#1").as_deref(),
            Some("real.pdf")
        );
        assert_eq!(
            idx.canonical_document_path("real.pdf#12").as_deref(),
            Some("real.pdf")
        );
        assert_eq!(
            idx.canonical_document_path("kb-manual\\real.pdf#3")
                .as_deref(),
            Some("real.pdf")
        );
        assert_eq!(
            idx.canonical_document_path("real.pdf  #3").as_deref(),
            Some("real.pdf")
        );
        // Stripping the anchor does not resolve a document that is not indexed.
        assert!(idx.canonical_document_path("missing.pdf#2").is_none());
    }

    #[test]
    fn canonical_document_path_strips_glossary_owner_sigil() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("dir/manual.pdf"),
                "pdf".into(),
                "p.1".into(),
                "x".into(),
            ),
            // A document whose real path legitimately begins with `@` must still win exactly.
            Chunk::nested(
                PathBuf::from("@types/react.md"),
                "md".into(),
                vec!["S1".into()],
                "y".into(),
            ),
        ])
        .unwrap();
        // glossary prints an ungrounded node's owner as `@<path>`; read must strip the sigil.
        assert_eq!(
            idx.canonical_document_path("@dir/manual.pdf").as_deref(),
            Some("dir/manual.pdf")
        );
        // Combined with a trailing section anchor (`@<path>#<ord>`), both are stripped.
        assert_eq!(
            idx.canonical_document_path("@dir/manual.pdf#350")
                .as_deref(),
            Some("dir/manual.pdf")
        );
        // A real path starting with `@` resolves to itself — the strip is a fallback only.
        assert_eq!(
            idx.canonical_document_path("@types/react.md").as_deref(),
            Some("@types/react.md")
        );
        // Stripping the sigil off a non-indexed path still returns None (hallucination guard).
        assert!(idx.canonical_document_path("@dir/missing.pdf").is_none());
    }

    #[test]
    fn canonical_document_path_folds_underscores_and_spaces() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // Real filename is spaced (a PDF), but the corpus is full of underscore-named siblings,
        // so the model copies the path back with every space turned into an underscore.
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("Setup guide ACME PLC_v_1.pdf"),
            "pdf".into(),
            "p.1".into(),
            "x".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.canonical_document_path("Setup_guide_ACME_PLC_v_1.pdf")
                .as_deref(),
            Some("Setup guide ACME PLC_v_1.pdf")
        );
        // The fold does not turn a genuinely different name into a false match.
        assert!(idx
            .canonical_document_path("Completely_different_document.pdf")
            .is_none());
    }

    #[test]
    fn iter_chunks_visits_every_stored_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::nested(
                PathBuf::from("a.md"),
                "md".into(),
                vec!["S1".into()],
                "alpha".into(),
            ),
            Chunk::nested(
                PathBuf::from("a.md"),
                "md".into(),
                vec!["S2".into()],
                "beta".into(),
            ),
        ])
        .unwrap();
        let mut seen: Vec<(u64, String)> = Vec::new();
        idx.iter_chunks(|_path, ord, _ft, body| seen.push((ord, body.to_string())))
            .unwrap();
        seen.sort();
        assert_eq!(
            seen,
            vec![(1, "alpha".to_string()), (2, "beta".to_string())]
        );
    }

    #[test]
    fn file_type_for_ord_returns_the_stored_file_type() {
        let dir = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(dir.path()).unwrap();
        i.write_chunks(&[crate::model::Chunk::labelled(
            "d.pdf".into(),
            "pdf".into(),
            String::new(),
            "x".into(),
        )])
        .unwrap();
        assert_eq!(
            i.file_type_for_ord("d.pdf", 1).unwrap().as_deref(),
            Some("pdf")
        );
        assert_eq!(i.file_type_for_ord("d.pdf", 99).unwrap(), None);
    }

    /// Fixture for the keyword-query tests: distinct bodies so a hit identifies which chunk matched.
    fn kw_index(dir: &std::path::Path) -> DocIndex {
        let idx = DocIndex::open_or_create(dir).unwrap();
        idx.write_chunks(&[
            Chunk::nested(
                PathBuf::from("a.md"),
                "md".into(),
                vec!["S1".into()],
                "alpha bravo charlie alpha".into(),
            ),
            Chunk::nested(
                PathBuf::from("b.md"),
                "md".into(),
                vec!["S1".into()],
                "bravo delta".into(),
            ),
            Chunk::nested(
                PathBuf::from("c.md"),
                "md".into(),
                vec!["S1".into()],
                "manager only, no acronym here".into(),
            ),
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S1".into()],
                "ACL Manager configuration".into(),
            ),
            Chunk::nested(
                PathBuf::from("e.md"),
                "md".into(),
                vec!["S1".into()],
                "see section 2.2.7.1 of the manual".into(),
            ),
            Chunk::nested(
                PathBuf::from("f.md"),
                "md".into(),
                vec!["S1".into()],
                "the number 7 stands alone".into(),
            ),
            Chunk::nested(
                PathBuf::from("g.md"),
                "md".into(),
                vec!["S1".into()],
                "настройка Modbus на линии".into(),
            ),
            Chunk::nested(
                PathBuf::from("h.md"),
                "md".into(),
                vec!["S1".into()],
                "write to support@example.com or read https://example.com/guide".into(),
            ),
            Chunk::nested(
                PathBuf::from("i.md"),
                "md".into(),
                vec!["S1".into()],
                "стоп и пуск насоса".into(),
            ),
        ])
        .unwrap();
        idx
    }

    fn ids(hits: &[RankedHit]) -> Vec<(String, u64)> {
        hits.iter().map(|h| (h.path.clone(), h.ord)).collect()
    }

    /// PARITY: for input that carries no grammar character and no reserved word, the keyword query
    /// must return exactly what the parser returned — same hits, same order, same scores.
    #[test]
    fn search_matches_the_parser_on_plain_queries() {
        let dir = tempfile::tempdir().unwrap();
        let idx = kw_index(dir.path());
        for q in [
            "alpha",             // single word
            "bravo delta",       // several words
            "alpha bravo alpha", // a repeat collapses into one clause, as the parser does
            "2.2.7.1",           // one piece, several tokens -> PhraseQuery
            "Modbus настройка",  // mixed scripts: per-piece language detection
            "словоКоторогоНетВКорпусе",
        ] {
            let new = idx.search(q, 10).unwrap();
            let old = idx.search_via_parser(q, 10).unwrap();
            assert_eq!(ids(&new), ids(&old), "hit sequence changed for {q:?}");
            for (n, o) in new.iter().zip(old.iter()) {
                assert!(
                    (n.score - o.score).abs() < f32::EPSILON,
                    "score changed for {q:?}: {} vs {}",
                    n.score,
                    o.score
                );
            }
        }
    }

    /// PARITY, spelled out: a dotted token stays a phrase, so it must NOT match the chunk that only
    /// holds one of its tokens.
    #[test]
    fn search_keeps_a_dotted_token_a_phrase() {
        let dir = tempfile::tempdir().unwrap();
        let idx = kw_index(dir.path());
        let hits = ids(&idx.search("2.2.7.1", 10).unwrap());
        assert!(
            hits.iter().any(|(p, _)| p.contains("e.md")),
            "the chunk containing the dotted reference must match: {hits:?}"
        );
        assert!(
            !hits.iter().any(|(p, _)| p.contains("f.md")),
            "a chunk holding only `7` must NOT match a phrase: {hits:?}"
        );
    }

    /// DIVERGENCE: the whole point. Each of these ERRORS today (or means something else); all must
    /// now return the chunk a person asking that question wants.
    #[test]
    fn search_accepts_prose_that_the_parser_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let idx = kw_index(dir.path());
        for q in [
            "напишите на [email] адрес", // `[` opened a range query -> Syntax Error
            "смотрите https://example.com/guide", // `https:` -> Field does not exist
            "уточнить: настройка Modbus", // `уточнить:` -> Field does not exist
        ] {
            assert!(
                idx.search_via_parser(q, 10).is_err(),
                "precondition: the parser must reject {q:?} — if this fails the test is stale"
            );
            assert!(
                !idx.search(q, 10).unwrap().is_empty(),
                "keyword search must answer {q:?}"
            );
        }
    }

    /// DIVERGENCE: the silent half. A leading `-`/`+` and the bare word AND were operators; they are
    /// words now.
    #[test]
    fn search_treats_operators_as_words() {
        let dir = tempfile::tempdir().unwrap();
        let idx = kw_index(dir.path());

        // `-alpha` excluded alpha; it must now FIND it.
        let minus = ids(&idx.search("-alpha", 10).unwrap());
        assert!(
            minus.iter().any(|(p, _)| p.contains("a.md")),
            "leading dash must be a term, not a negation: {minus:?}"
        );

        // `+charlie bravo` REQUIRED charlie; b.md (bravo only) must still come back.
        let plus = ids(&idx.search("+charlie bravo", 10).unwrap());
        assert!(
            plus.iter().any(|(p, _)| p.contains("b.md")),
            "leading plus must not make a clause mandatory: {plus:?}"
        );

        // `ACL-Manager` meant `ACL` AND NOT `Manager`; it must now match the chunk with both.
        let hyphen = ids(&idx.search("ACL-Manager", 10).unwrap());
        assert!(
            hyphen.iter().any(|(p, _)| p.contains("d.md")),
            "a hyphenated pair must match the chunk holding both words: {hyphen:?}"
        );

        // `AND` was a conjunction keyword; as a word it simply adds a term.
        let kw = ids(&idx.search("стоп AND пуск", 10).unwrap());
        assert!(
            kw.iter().any(|(p, _)| p.contains("i.md")),
            "a reserved word must be treated as text: {kw:?}"
        );
    }

    /// GUARDS: nothing to search for is an empty answer, not an error or a panic.
    #[test]
    fn search_handles_empty_and_zero_limit() {
        let dir = tempfile::tempdir().unwrap();
        let idx = kw_index(dir.path());
        assert!(idx.search("...", 10).unwrap().is_empty());
        assert!(idx.search("", 10).unwrap().is_empty());
        assert!(idx.search("alpha", 0).unwrap().is_empty());
    }

    /// The whole point: rarest first, and a term the corpus does not have is unmistakable.
    /// "common" is in both chunks, "rare" in one, "absent" in neither — fed to `match_profile` in
    /// the OPPOSITE order on purpose, so this also pins that the function re-sorts rather than
    /// echoing query order.
    #[test]
    fn match_profile_orders_rarest_first_and_marks_zero() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[chunk("a.md", "common rare"), chunk("b.md", "common only")])
            .unwrap();

        let p = idx.match_profile("common rare absent");
        let freqs: Vec<(String, usize)> = p
            .terms
            .iter()
            .map(|t| (t.raw.clone(), t.chunk_freq))
            .collect();
        assert_eq!(
            freqs,
            vec![
                ("absent".to_string(), 0),
                ("rare".to_string(), 1),
                ("common".to_string(), 2),
            ],
            "rarest (and absent) first: {freqs:?}"
        );
        assert_eq!(p.omitted, 0);

        let rendered = p.render().unwrap();
        assert!(
            rendered.contains("absent=0 (not in corpus)"),
            "a zero term must be unmistakable: {rendered}"
        );
        assert!(rendered
            .starts_with("match profile (chunks containing each term, rarest first): absent=0"));
    }

    /// Bound the TOTAL, not each line: past `DocIndex::MATCH_PROFILE_MAX` (10) terms, the rest are
    /// counted but not printed, so a long natural-language question cannot turn into a wall of
    /// numbers.
    #[test]
    fn match_profile_caps_at_ten_and_reports_the_rest_as_omitted() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[chunk("a.md", "unrelated content")])
            .unwrap();

        let query = (1..=11)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let p = idx.match_profile(&query);
        assert_eq!(p.terms.len(), 10, "{:?}", p.terms);
        assert_eq!(p.omitted, 1);
        assert!(p.render().unwrap().ends_with("(+1 more term(s) not shown)"));
    }

    /// Three case-spellings of the SAME word must not print twice — the first occurrence's raw
    /// spelling wins. (Two spellings that merely share an English stem, e.g. "contract" and
    /// "contracts", are NOT guaranteed to dedup any more: see `match_profile`'s doc comment on
    /// why identity is now the PAIR of both stemmed readings — collapsing them on the English
    /// reading alone would silently drop the Russian-reading lookup for whichever spelling lost
    /// the dedup, which is exactly the kind of lost positive this function exists to avoid.)
    #[test]
    fn match_profile_dedups_raw_terms_that_analyze_identically() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[chunk("a.md", "a signed contract")])
            .unwrap();

        let p = idx.match_profile("Contract contract CONTRACT");
        assert_eq!(
            p.terms.len(),
            1,
            "three case-spellings of one word must collapse to one entry: {:?}",
            p.terms
        );
        assert_eq!(p.terms[0].raw, "Contract", "first raw spelling wins");
    }

    /// The count is of CHUNKS, not documents: two chunks sharing one document path both contain
    /// the term, so the count must be 2 — a document-level count would read 1.
    #[test]
    fn match_profile_counts_chunks_not_documents() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            chunk("same.md", "mentions zorble here"),
            chunk("same.md", "zorble again later"),
        ])
        .unwrap();

        let p = idx.match_profile("zorble");
        assert_eq!(p.terms.len(), 1);
        assert_eq!(
            p.terms[0].chunk_freq, 2,
            "one document, two chunks, both containing the term"
        );
    }

    /// The deeper fact behind the caveat (see `DocIndex::match_profile`'s doc comment): the index
    /// can store the SAME word under two different analyzed forms depending on each CHUNK's own
    /// script, because `MultiLangTokenizer` decides the stemmer once per chunk BODY. This chunk's
    /// text mixes "running" with a synthetic Cyrillic word, so at INDEX time the whole chunk is
    /// stemmed with the Russian stemmer — which has no rule for an all-Latin word, so "running" is
    /// stored UNSTEMMED. A plain-English query ("running" alone, no Cyrillic in the query itself)
    /// still finds it, because `match_profile` tries the Russian-stemmed reading too and takes the
    /// larger count.
    ///
    /// Note the asymmetry this proves, matching the doc comment: `idx.search` finds NOTHING for
    /// this exact query — its `leaf_tokens` path decides script PER PIECE, and "running" alone has
    /// no Cyrillic, so it commits to the English stem "run", which this corpus never stored. A
    /// non-zero `match_profile` count can therefore exceed what any single `search` call actually
    /// retrieves (a real retrieval gap, tracked as its own defect, not something fixed here) — but
    /// a ZERO stays fully trustworthy, since it would mean absent under BOTH readings.
    #[test]
    fn match_profile_finds_either_stemmed_form_across_chunk_scripts() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // "\u{0431}\u{043B}\u{0443}" is an arbitrary synthetic Cyrillic word (escaped, not a
        // literal, so this source file stays out of the repo's Cyrillic leak-scan) — its only job
        // is to make the WHOLE CHUNK trigger Russian stemming at index time.
        idx.write_chunks(&[chunk(
            "mixed.md",
            "the engine keeps running \u{0431}\u{043B}\u{0443}",
        )])
        .unwrap();

        let p = idx.match_profile("running");
        assert_eq!(p.terms.len(), 1);
        assert_eq!(
            p.terms[0].chunk_freq, 1,
            "stored unstemmed because its chunk also contains Cyrillic text; match_profile must \
             find it under either analyzed form"
        );

        // If this assertion starts failing, the two-forms defect it pins has been fixed —
        // update this test to match the new (correct) behaviour, do not weaken it back to green.
        assert!(
            idx.search("running", 10).unwrap().is_empty(),
            "the asymmetry: search commits to one stemmed form per piece and misses it here, \
             while a non-zero match_profile count is only a ceiling on that, not a promise"
        );
    }

    #[test]
    fn search_filtered_scopes_by_glob_and_type() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("a/MODULE.pdf"),
                "pdf".into(),
                "p.1".into(),
                "hot cpu swap".into(),
            ),
            Chunk::labelled(
                PathBuf::from("b/Other.pdf"),
                "pdf".into(),
                "p.1".into(),
                "hot cpu swap".into(),
            ),
            Chunk::nested(
                PathBuf::from("c/Notes.md"),
                "md".into(),
                vec!["S1".into()],
                "hot cpu swap".into(),
            ),
        ])
        .unwrap();

        let all = idx.search_filtered("swap", 10, None, None, None).unwrap();
        assert_eq!(all.len(), 3);
        // glob scopes to the matching path only
        let manual = idx
            .search_filtered("swap", 10, Some("*MODULE*"), None, None)
            .unwrap();
        assert_eq!(manual.len(), 1);
        assert!(manual[0].path.contains("MODULE"));
        // file_type scopes to md only
        let md = idx
            .search_filtered("swap", 10, None, Some("md"), None)
            .unwrap();
        assert_eq!(md.len(), 1);
        assert_eq!(md[0].file_type, "md");
        // recursive glob on nested paths
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from("nested\\inner.pdf"),
            "pdf".into(),
            "p.1".into(),
            "hot cpu swap".into(),
        )])
        .unwrap();
        let rec = idx
            .search_filtered("swap", 10, Some("**/*.pdf"), None, None)
            .unwrap();
        assert!(rec.len() >= 2);
        assert!(rec.iter().any(|h| h.path.contains("inner.pdf")));
    }

    #[test]
    fn search_filtered_scope_ands_with_glob_and_narrows_to_one_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::nested(
                PathBuf::from("docA.md"),
                "md".into(),
                vec!["S1".into()],
                "hot cpu swap".into(),
            ),
            Chunk::nested(
                PathBuf::from("docB.md"),
                "md".into(),
                vec!["S1".into()],
                "hot cpu swap".into(),
            ),
        ])
        .unwrap();

        // No scope: unchanged baseline — both documents hit.
        let all = idx.search_filtered("swap", 10, None, None, None).unwrap();
        assert_eq!(all.len(), 2);

        // scope=docA.md: only that document's hit remains.
        let scoped = idx
            .search_filtered("swap", 10, None, None, Some("docA.md"))
            .unwrap();
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].path, "docA.md");

        // glob AND scope must both match — a glob that excludes docA.md leaves nothing, even
        // though scope alone would have matched it.
        let anded_out = idx
            .search_filtered("swap", 10, Some("**/docB.md"), None, Some("docA.md"))
            .unwrap();
        assert!(
            anded_out.is_empty(),
            "glob and scope must be ANDed: {anded_out:?}"
        );

        // A non-matching scope glob returns nothing.
        let none = idx
            .search_filtered("swap", 10, None, None, Some("nomatch*"))
            .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn write_chunks_is_idempotent_no_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // Write first version of d.md
        idx.write_chunks(&[chunk("d.md", "original content alpha")])
            .unwrap();
        // Overwrite with a different chunk for the same path
        idx.write_chunks(&[chunk("d.md", "updated content beta")])
            .unwrap();
        // Search should find the new content and NOT return duplicates
        let hits = idx.search("content", 10).unwrap();
        let d_hits: Vec<_> = hits.iter().filter(|h| h.path == "d.md").collect();
        assert_eq!(
            d_hits.len(),
            1,
            "expected exactly one hit for d.md, got {}",
            d_hits.len()
        );
        assert!(
            d_hits[0].snippet.contains("beta") || d_hits[0].snippet.contains("updated"),
            "expected updated content, got: {}",
            d_hits[0].snippet
        );
    }

    #[test]
    fn file_type_of_and_note_owner() {
        use crate::model::Chunk;
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        idx.write_chunks(&[
            Chunk::labelled("doc.pdf".into(), "pdf".into(), "p.1".into(), "stub".into()),
            Chunk::labelled(
                "doc.pdf/limits.csp".into(),
                "note".into(),
                "note".into(),
                "D\n50".into(),
            ),
        ])
        .unwrap();
        assert_eq!(idx.file_type_of("doc.pdf").unwrap().as_deref(), Some("pdf"));
        assert_eq!(
            idx.file_type_of("doc.pdf/limits.csp").unwrap().as_deref(),
            Some("note")
        );
        assert_eq!(idx.file_type_of("missing").unwrap(), None);
        assert_eq!(
            idx.note_owner("doc.pdf/limits.csp").unwrap().as_deref(),
            Some("doc.pdf")
        );
        // A corpus path (no `/` to split, or the path itself) has no note owner.
        assert_eq!(idx.note_owner("doc.pdf").unwrap(), None);
        // A nested note file: the longest indexed prefix wins.
        idx.write_chunks(&[Chunk::labelled(
            "doc.pdf/sub/values.csp".into(),
            "note".into(),
            "note".into(),
            "x".into(),
        )])
        .unwrap();
        assert_eq!(
            idx.note_owner("doc.pdf/sub/values.csp").unwrap().as_deref(),
            Some("doc.pdf")
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn scan_delta_picks_up_and_drops_notes() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("doc.md"), b"# Doc\nplaceholder\n").unwrap();

        let manifest = Manifest::default();
        let d = scan_delta(dir.path(), &manifest).unwrap();
        assert!(!d.changed.is_empty(), "corpus changed: {d:?}");
        assert!(d.notes_changed.is_empty(), "no notes yet: {d:?}");

        // A note created outside `note()` (e.g. an external editor) shows up as notes_changed.
        let note_dir = dir.path().join(".glossa/notes/doc.md");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(note_dir.join("limits.csp"), b"D\n50\n63\n").unwrap();
        let d = scan_delta(dir.path(), &manifest).unwrap();
        assert!(
            d.notes_changed.contains(&"doc.md/limits.csp".to_string()),
            "{d:?}"
        );
        assert!(d.next.notes.contains_key("doc.md/limits.csp"), "{d:?}");

        // A saved note that disappears from disk lands in notes_removed.
        let mut m = Manifest::default();
        m.notes.insert(
            "doc.md/limits.csp".into(),
            file_sig(note_dir.join("limits.csp").as_path()).unwrap(),
        );
        fs::remove_file(note_dir.join("limits.csp")).unwrap();
        let d = scan_delta(dir.path(), &m).unwrap();
        assert!(
            d.notes_removed.contains(&"doc.md/limits.csp".to_string()),
            "{d:?}"
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn orphan_notes_lists_only_owner_less_notes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("live.md"), b"# Live\nbody\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let notes = dir.path().join(".glossa").join("notes");
        std::fs::create_dir_all(notes.join("live.md")).unwrap();
        std::fs::write(notes.join("live.md").join("n.csp"), b"kept").unwrap();
        std::fs::create_dir_all(notes.join("gone.md")).unwrap();
        std::fs::write(notes.join("gone.md").join("o.csp"), b"orphan").unwrap();

        let mut got = orphan_notes(dir.path()).unwrap();
        got.sort();
        assert_eq!(got, vec!["gone.md/o.csp".to_string()]);
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn orphan_notes_at_does_not_flag_a_note_owned_by_a_secondary_root_doc() {
        // Regression: `orphan_notes` (single-root) walks `state_base` for corpus files. In
        // separated state-dir mode `state_base` holds none of the real corpus files, so it saw
        // an empty file set and flagged EVERY note as orphaned — a non-dry-run `kb prune` would
        // then delete every note. `orphan_notes_at` must see files from every root.
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("live.md"), b"# Live\nbody\n").unwrap();
        std::fs::write(b.path().join("live.md"), b"# Live B\nbody\n").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap();

        // A note whose owner doc lives under the SECONDARY root ("B/live.md").
        let notes = state.path().join(".glossa").join("notes");
        std::fs::create_dir_all(notes.join("B").join("live.md")).unwrap();
        std::fs::write(notes.join("B").join("live.md").join("n.csp"), b"kept").unwrap();
        // A genuinely orphaned note, for contrast.
        std::fs::create_dir_all(notes.join("B").join("gone.md")).unwrap();
        std::fs::write(notes.join("B").join("gone.md").join("o.csp"), b"orphan").unwrap();

        let mut got = orphan_notes_at(&roots, state.path()).unwrap();
        got.sort();
        assert_eq!(
            got,
            vec!["B/gone.md/o.csp".to_string()],
            "the note owned by B/live.md (a real, live secondary-root doc) must NOT be flagged \
             orphan: {got:?}"
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn note_is_dropped_when_owner_removed_and_restored_when_owner_returns() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        // An unrelated second doc keeps the root from going to ZERO files when `doc.md` is removed
        // below — Task 8's empty-mount guard (`scan_delta_at`) holds a previously-populated root's
        // docs when a pass finds nothing at all under it, which would otherwise mask this test's
        // targeted single-doc removal as a suspicious whole-root wipe.
        fs::write(dir.path().join("keepalive.md"), b"# Keepalive\nstays put\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        // A note mirrored under .glossa/notes/doc.md/limits.csp, created and committed while
        // the owner still exists — so it is a genuinely live, persisted note, not just a
        // one-off delta.
        let notes_dir = dir.path().join(".glossa").join("notes").join("doc.md");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(notes_dir.join("limits.csp"), b"sentinel note text").unwrap();
        index_dir(dir.path(), false).unwrap();

        let m = crate::index::manifest::Manifest::load(dir.path());
        assert!(
            m.notes.contains_key("doc.md/limits.csp"),
            "note committed into the persisted manifest"
        );
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "note is searchable while owner exists"
        );

        // Remove the owner document; the note file stays on disk. Reindexing must drop the
        // now-orphaned chunk from the live (persisted, previously-committed) index.
        fs::remove_file(dir.path().join("doc.md")).unwrap();
        index_dir(dir.path(), false).unwrap();

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            !idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "orphan chunk removed from the index"
        );
        assert!(
            notes_dir.join("limits.csp").is_file(),
            "orphan file stays on disk (reversible)"
        );
        let m2 = crate::index::manifest::Manifest::load(dir.path());
        assert!(
            !m2.notes.contains_key("doc.md/limits.csp"),
            "orphan not tracked as a live note in the persisted manifest"
        );

        // Restore the owner → note is picked up and re-indexed again.
        fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "note re-indexed once owner returns"
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn reindex_dirs_locked_purges_orphaned_note_on_owner_removal() {
        // Regression for Finding 2: deleting an owner document bumps only its `c:` corpus dir —
        // the `.glossa/notes/<doc>` tree is untouched — so `notes_touched` computed from the
        // dir-map diff alone stays false. A SCOPED `reindex_dirs_locked` pass must still purge
        // the now-orphaned note's chunk, matching what a full `index_dir` already does (see
        // `note_is_dropped_when_owner_removed_and_restored_when_owner_returns` above).
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        // An unrelated second doc keeps the root from going to ZERO files when `doc.md` is removed
        // below — Task 8's empty-mount guard (root-level check in `scan_scoped_delta_at`) holds a
        // previously-populated root's docs when a pass would remove EVERY doc under it, which would
        // otherwise mask this test's targeted single-doc removal as a suspicious whole-root wipe.
        fs::write(dir.path().join("keepalive.md"), b"# Keepalive\nstays put\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        let notes_dir = dir.path().join(".glossa").join("notes").join("doc.md");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(notes_dir.join("limits.csp"), b"sentinel note text").unwrap();
        index_dir(dir.path(), false).unwrap();

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "note is searchable while owner exists"
        );

        // Remove the owner document, then run the same scoped-reindex path `freshen_blocking`
        // would run: diff the dir-mtime maps and hand the classification to `reindex_dirs_locked`.
        let before = dir_mtime_map(dir.path()).unwrap();
        fs::remove_file(dir.path().join("doc.md")).unwrap();
        let after = dir_mtime_map(dir.path()).unwrap();
        let (changed, added, removed) = diff_corpus_dirs(&before, &after);
        let notes_touched = notes_submap_changed(&before, &after);
        assert!(
            !notes_touched,
            "removing the owner doc must NOT bump the notes dir (that's the bug this test guards against)"
        );
        {
            let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
            reindex_dirs_locked(
                dir.path(),
                &after,
                &changed,
                &added,
                &removed,
                notes_touched,
            )
            .unwrap();
        }

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            !idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "orphan chunk removed from the index after a SCOPED reindex, matching a full index_dir"
        );
        let m = crate::index::manifest::Manifest::load(dir.path());
        assert!(
            !m.notes.contains_key("doc.md/limits.csp"),
            "orphan not tracked as a live note in the persisted manifest after a scoped reindex"
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn index_dir_indexes_removes_and_reindexes_notes() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("doc.md"), b"# Doc\nplaceholder\n").unwrap();
        index_dir(dir.path(), true).unwrap();

        let note_dir = dir.path().join(".glossa/notes/doc.md");
        fs::create_dir_all(&note_dir).unwrap();
        fs::write(note_dir.join("limits.csp"), b"D\n50\n63\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("63", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "note indexed by delta"
        );

        // Deleting the note file removes its chunk.
        fs::remove_file(note_dir.join("limits.csp")).unwrap();
        index_dir(dir.path(), false).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            !idx.search("63", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "note chunk removed"
        );

        // Force reindex keeps notes present on disk.
        fs::write(note_dir.join("limits.csp"), b"D\n50\n63\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("63", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/limits.csp"),
            "force reindex preserves notes"
        );
    }

    #[test]
    #[cfg(feature = "notebook")]
    fn reindex_note_locked_picks_up_an_edit() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("doc.md"), b"# Doc\nbody\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let notes = dir.path().join(".glossa").join("notes").join("doc.md");
        std::fs::create_dir_all(&notes).unwrap();
        std::fs::write(notes.join("n.csp"), b"oldtoken").unwrap();
        // First index of the note.
        {
            let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
            reindex_note_locked(dir.path(), "doc.md/n.csp").unwrap();
        }
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("oldtoken", 10)
            .unwrap()
            .iter()
            .any(|h| h.path == "doc.md/n.csp"));
        // Edit the note file on disk, reindex → new content searchable, old gone, manifest updated.
        std::fs::write(notes.join("n.csp"), b"newtoken sentinel").unwrap();
        {
            let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
            reindex_note_locked(dir.path(), "doc.md/n.csp").unwrap();
        }
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("sentinel", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "doc.md/n.csp"),
            "new content searchable"
        );
        assert!(
            idx.search("oldtoken", 10).unwrap().is_empty(),
            "old content gone"
        );
        assert_eq!(
            crate::index::manifest::Manifest::load(dir.path())
                .notes
                .get("doc.md/n.csp"),
            Some(&file_sig(&notes.join("n.csp")).unwrap()),
            "manifest.notes sig updated"
        );
        // Gone file → Ok(None), manifest untouched.
        std::fs::remove_file(notes.join("n.csp")).unwrap();
        {
            let _l = crate::index::lock::try_index_lock(dir.path()).unwrap();
            assert!(reindex_note_locked(dir.path(), "doc.md/n.csp")
                .unwrap()
                .is_none());
        }
        assert!(
            crate::index::manifest::Manifest::load(dir.path())
                .notes
                .contains_key("doc.md/n.csp"),
            "manifest.notes untouched on missing file (deletion handled by freshen)"
        );
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use std::cell::Cell;

    fn perm_denied() -> TantivyError {
        // Windows surfaces "Access is denied. (os error 5)" as ErrorKind::PermissionDenied.
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "Access is denied. (os error 5)",
        )
        .into()
    }

    #[test]
    fn with_writer_retry_recovers_from_transient_permission_denied() {
        let calls = Cell::new(0u32);
        let out: tantivy::Result<u32> = with_writer_retry(|| {
            let n = calls.get() + 1;
            calls.set(n);
            if n < 3 {
                Err(perm_denied())
            } else {
                Ok(n)
            }
        });
        assert_eq!(
            out.unwrap(),
            3,
            "succeeds after the transient failures clear"
        );
        assert_eq!(calls.get(), 3, "retried both permission-denied failures");
    }

    #[test]
    fn with_writer_retry_recovers_from_non_permission_transient_io() {
        // Windows surfaces a locked / partially-read `meta.json` through IO kinds other than
        // PermissionDenied (Other, or a raw OS error). The widened predicate retries every IO kind,
        // so such a transient failure must also clear rather than propagate on the first attempt.
        let calls = Cell::new(0u32);
        let out: tantivy::Result<u32> = with_writer_retry(|| {
            let n = calls.get() + 1;
            calls.set(n);
            if n < 3 {
                Err(std::io::Error::other("sharing violation").into())
            } else {
                Ok(n)
            }
        });
        assert_eq!(
            out.unwrap(),
            3,
            "a non-permission transient IO error is retried"
        );
        assert_eq!(calls.get(), 3, "retried both non-permission IO failures");
    }

    #[test]
    fn with_writer_retry_propagates_non_transient_error() {
        // A structural error (not IO/lock/open) can never be fixed by retrying — it must propagate
        // on the FIRST attempt, so the bounded retry can never mask a real permanent failure.
        let calls = Cell::new(0u32);
        let out: tantivy::Result<u32> = with_writer_retry(|| {
            calls.set(calls.get() + 1);
            Err(TantivyError::SchemaError("bad schema".to_string()))
        });
        assert!(
            out.is_err(),
            "a non-transient (structural) error propagates"
        );
        assert_eq!(calls.get(), 1, "a non-transient error is not retried");
    }

    /// The attempt cap is the promise that this is a bounded retry and not an infinite loop, and
    /// until now nothing checked it — the doc comment was the only guarantee. An error that stays
    /// transient forever must propagate after exactly `RETRY_ATTEMPTS` retries. The call-count
    /// assertion alone would still pass if someone just raised `RETRY_ATTEMPTS`, since it reads the
    /// constant rather than pinning it — so this also asserts the constant's current value
    /// directly, which a change to the budget has to touch.
    #[test]
    fn with_writer_retry_gives_up_after_the_attempt_cap() {
        assert_eq!(RETRY_ATTEMPTS, 5, "the retry budget this test documents");
        let calls = Cell::new(0u32);
        let out: tantivy::Result<u32> = with_writer_retry(|| {
            calls.set(calls.get() + 1);
            Err(perm_denied())
        });
        assert!(
            out.is_err(),
            "a permanently transient error still propagates"
        );
        assert_eq!(
            calls.get(),
            RETRY_ATTEMPTS + 1,
            "one first attempt plus RETRY_ATTEMPTS retries, then it gives up"
        );
    }

    fn transient_io_err() -> anyhow::Error {
        anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::TimedOut))
    }

    fn permanent_io_err() -> anyhow::Error {
        anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::InvalidData))
    }

    /// A cancellation must cut the BACKOFF, not be waited out inside it.
    ///
    /// Raised by review on the branch that took the freshen path from one retry to three: the sleep
    /// never consulted the cancel flag, so a shutdown paid the whole remaining backoff per
    /// unreadable file — 200 ms at one retry, 1.4 s at three, with the default base. A cancelled
    /// attempt returns the transient error it would have returned anyway, so the document is held
    /// and the next pass retries it; nothing is lost by stopping.
    #[test]
    fn a_cancelled_retry_does_not_wait_out_its_backoff() {
        let flag = std::sync::atomic::AtomicBool::new(false);
        let check = || flag.load(std::sync::atomic::Ordering::Relaxed);
        let calls = Cell::new(0u32);
        let started = std::time::Instant::now();
        // A backoff base of 5 s: waiting even ONE of these out fails the assertion below, and the
        // cancel is raised by the first attempt itself.
        let out: anyhow::Result<u32> =
            with_read_retry(3, 5_000, Some(&check as &(dyn Fn() -> bool + Sync)), || {
                calls.set(calls.get() + 1);
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Err(transient_io_err())
            });
        assert!(out.is_err(), "the transient error is handed back");
        assert_eq!(calls.get(), 1, "and no further attempt is made");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "the 5 s backoff must not have been waited out: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn with_read_retry_succeeds_after_k_transient() {
        let calls = Cell::new(0u32);
        let k = 2u32; // fails twice, succeeds on the 3rd call
        let out: anyhow::Result<u32> = with_read_retry(3, 0, None, || {
            let n = calls.get() + 1;
            calls.set(n);
            if n <= k {
                Err(transient_io_err())
            } else {
                Ok(n)
            }
        });
        assert_eq!(
            out.unwrap(),
            k + 1,
            "succeeds once the transient failures clear"
        );
        assert_eq!(calls.get(), k + 1, "retried exactly the transient failures");
    }

    #[test]
    fn with_read_retry_does_not_retry_permanent() {
        let calls = Cell::new(0u32);
        let out: anyhow::Result<u32> = with_read_retry(3, 0, None, || {
            calls.set(calls.get() + 1);
            Err(permanent_io_err())
        });
        assert!(out.is_err(), "a permanent error propagates");
        assert_eq!(calls.get(), 1, "a permanent error is not retried");
    }

    #[test]
    fn with_read_retry_exhausts_and_returns_last_transient() {
        let calls = Cell::new(0u32);
        let max_retries = 3u32;
        let out: anyhow::Result<u32> = with_read_retry(max_retries, 0, None, || {
            calls.set(calls.get() + 1);
            Err(transient_io_err())
        });
        assert!(out.is_err(), "exhausted retries still return an error");
        assert!(
            is_transient(&out.unwrap_err()),
            "the final error is still the transient one, not something else"
        );
        assert_eq!(
            calls.get(),
            max_retries + 1,
            "one initial attempt plus max_retries retries"
        );
    }

    #[test]
    fn with_read_retry_zero_retries_calls_once() {
        let calls = Cell::new(0u32);
        let out: anyhow::Result<u32> = with_read_retry(0, 0, None, || {
            calls.set(calls.get() + 1);
            Err(transient_io_err())
        });
        assert!(out.is_err(), "no retries means the first error propagates");
        assert_eq!(calls.get(), 1, "called exactly once when max_retries is 0");
    }
}

#[cfg(test)]
mod classify_tests {
    use super::*;

    #[test]
    fn is_transient_classifies_errno_table() {
        // ErrorKind-level transient signatures.
        assert!(is_transient(&anyhow::Error::from(std::io::Error::from(
            std::io::ErrorKind::TimedOut
        ))));
        // Errno-level transient signatures (ESTALE/EIO map to `Uncategorized` in current Rust, so
        // these are ONLY reachable via `raw_os_error()`, not `kind()`). `raw_os_error()` numbers are
        // platform-specific — the classifier's errno table is unix-only (see `is_transient` doc
        // comment) — so these assertions are unix-only too. Raw code 5 in particular is POSIX EIO on
        // unix but Win32 `ERROR_ACCESS_DENIED` on Windows (the SAME numeric code as a genuine
        // permission failure, which must stay permanent), so its Windows counterpart asserts `false`
        // instead of skipping the case outright.
        #[cfg(unix)]
        assert!(is_transient(&anyhow::Error::from(
            std::io::Error::from_raw_os_error(116) // ESTALE
        )));
        #[cfg(unix)]
        assert!(is_transient(&anyhow::Error::from(
            std::io::Error::from_raw_os_error(5) // EIO
        )));
        #[cfg(unix)]
        assert!(is_transient(&anyhow::Error::from(
            std::io::Error::from_raw_os_error(101) // ENETUNREACH
        )));
        #[cfg(windows)]
        assert!(!is_transient(&anyhow::Error::from(
            std::io::Error::from_raw_os_error(5) // ERROR_ACCESS_DENIED, not EIO, on this platform
        )));
        // Permanent io::Error kinds never retry.
        assert!(!is_transient(&anyhow::Error::from(std::io::Error::from(
            std::io::ErrorKind::NotFound
        ))));
        assert!(!is_transient(&anyhow::Error::from(std::io::Error::from(
            std::io::ErrorKind::PermissionDenied
        ))));
        assert!(!is_transient(&anyhow::Error::from(std::io::Error::from(
            std::io::ErrorKind::InvalidData
        ))));
        // A non-io (parse/extractor) error carries no io::Error anywhere in its chain → permanent.
        assert!(!is_transient(&anyhow::anyhow!("bad CFB header")));
        // Wrapped chain: `.context()` must not hide the io::Error from `.chain()`. Uses a named
        // (cross-platform) `ErrorKind` rather than a raw errno — this case is about chain-walking,
        // not platform-specific errno decoding.
        let wrapped =
            anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
                .context("reading X");
        assert!(is_transient(&wrapped));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile-guard for the failure-counter fields on `IndexStats` (Task 9 observability): the real
    /// behavioral assertions that populate them live in the Task 5/6 transient/permanent tests.
    #[test]
    fn index_stats_has_failure_counters() {
        let stats = IndexStats::default();
        assert_eq!(stats.transient_failures, 0);
        assert_eq!(stats.permanent_skips, 0);
        assert_eq!(stats.empty_mount_holds, 0);
    }

    /// Set `dir`'s mtime to a fixed point in the future so the freshen dir-mtime gate sees a value
    /// STRICTLY AFTER any previously recorded one — deterministic where a `thread::sleep` + wall-clock
    /// bump flakes on a coarse-granularity Windows FS (the new file may not distinctly re-bump the
    /// parent-dir mtime, so `dir_mtime_map == dirsig` still holds and the gate never re-opens). Only
    /// the directory mtime is set; the new file's own mtime — and thus the FRESH_WINDOW mid-copy
    /// guard, which keys on the FILE signature — is left untouched.
    fn bump_dir_mtime_future(dir: &Path) {
        let future = filetime::FileTime::from_system_time(
            std::time::SystemTime::now() + std::time::Duration::from_secs(30),
        );
        filetime::set_file_mtime(dir, future).expect("set dir mtime");
    }

    #[test]
    fn creates_then_reopens_index() {
        let dir = tempfile::tempdir().unwrap();
        let a = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(a.index.schema().get_field("body").is_ok());
        assert!(a.index.schema().get_field("body_trigrams").is_ok());
        drop(a);
        let b = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(b.index.schema().get_field("path").is_ok());
    }

    #[test]
    fn iter_chunks_trigram_candidates_and_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let mk = |p: &str, ord: u64, t: &str| {
            crate::model::Chunk::nested(p.into(), "md".into(), vec![format!("S{ord}")], t.into())
        };
        idx.write_chunks(&[
            mk("a.md", 1, "device registration completed"),
            mk("b.md", 1, "unrelated text"),
        ])
        .unwrap();
        let mut paths = Vec::new();
        idx.iter_chunks_trigram_candidates(&["reg".to_string()], |path, _ord, _ft, _body| {
            paths.push(path.to_string());
        })
        .unwrap();
        assert_eq!(paths, vec!["a.md".to_string()]);
    }

    /// The scoped per-directory rescan behind the MCP freshen path must see exactly what the
    /// full-corpus walk sees. When it did not — `walk_files` matched ignore rules
    /// case-insensitively and this scan still did not — a `REPORT.PDF` indexed by `kb index` came
    /// back as REMOVED on the next freshen of its directory, so the service deleted it again.
    #[test]
    fn scoped_rescan_agrees_with_the_full_walk_on_an_uppercase_extension() {
        let dir = tempfile::tempdir().unwrap();
        // The whitelist where it actually lives now. Written to the corpus root this test passed
        // without touching the new code path at all: the walker reads a corpus-level file itself,
        // so none of the three walks had to agree about OUR matcher — which is the thing whose
        // disagreement deletes indexed files.
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        std::fs::write(
            g.join(crate::walk::STATE_IGNORE_NAME),
            crate::default_ignore::DEFAULT_IGNORE,
        )
        .unwrap();
        std::fs::write(dir.path().join("UPPER.MD"), b"# b\nbeta\n").unwrap();

        // The full walk indexes it.
        index_dir(dir.path(), false).unwrap();
        let manifest = Manifest::load(dir.path());
        assert!(
            manifest.files.contains_key("UPPER.MD"),
            "full walk must index it: {:?}",
            manifest.files.keys().collect::<Vec<_>>()
        );

        // The scoped rescan of its directory must NOT report it as removed.
        let roots = [crate::root::Root {
            label: String::new(),
            path: dir.path().to_path_buf(),
        }];
        // The key for an unlabeled root's own directory is exactly "c:" (`collect_dir_mtimes`
        // prefix "c" + an empty relative path). Anything `resolve_dir_key` cannot parse makes
        // `scan_scoped_delta_at` fall back to a FULL walk, which would exercise the already-fixed
        // path and prove nothing.
        assert!(
            resolve_dir_key("c:", &roots).is_some(),
            "test would silently fall back to a full walk"
        );
        let d = scan_scoped_delta_at(
            &roots,
            dir.path(),
            &manifest,
            &["c:".to_string()],
            &[],
            &[],
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            !d.removed.iter().any(|r| r.ends_with("UPPER.MD")),
            "scoped rescan deleted a file the full walk indexed: removed={:?}",
            d.removed
        );
    }

    #[test]
    fn index_schema_migration_rebuilds() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# Hi\nhello world\n").unwrap();
        let mut old = Manifest::default();
        old.files.insert(
            "a.md".into(),
            FileSig {
                mtime_secs: 1,
                size: 10,
            },
        );
        old.index_schema_version = 1;
        old.save(dir.path()).unwrap();
        index_dir(dir.path(), false).unwrap();
        let loaded = Manifest::load(dir.path());
        assert_eq!(loaded.index_schema_version, INDEX_SCHEMA_VERSION);
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx.index.schema().get_field("body_trigrams").is_ok());
        let hits = idx.search("hello", 5).unwrap();
        assert!(!hits.is_empty());
        // A migration re-extracts every document into the (also-recreated) `gate_terms` field, so
        // the live, index-backed df table must already see the new body's terms — no sidecar
        // rebuild step to get wrong.
        let df = crate::gate::df_cache::cached_df(&dir.path().join(".glossa")).unwrap();
        assert_eq!(
            df.df("hello"),
            1,
            "a schema migration must leave the gate's live df table describing the NEW bodies"
        );
    }

    #[test]
    fn unsettled_dirs_flags_a_file_that_changed_after_indexing() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"one").unwrap();
        let indexed_sig = file_sig(&dir.path().join("a.md")).unwrap();
        // A settled file — current sig equals what we indexed — is NOT flagged.
        assert!(unsettled_dirs(dir.path(), &[("a.md".to_string(), indexed_sig)]).is_empty());
        // The file grows after we recorded `indexed_sig` (mid-write / partial copy). Its dir is
        // now unsettled, so its dirsig entry must be held back.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("a.md"), b"one two three four").unwrap();
        let u = unsettled_dirs(dir.path(), &[("a.md".to_string(), indexed_sig)]);
        assert!(u.contains("c:"), "root dir flagged unsettled: {u:?}");
        // A file in a subdir flags its own dir key, not the root.
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join("b.md"), b"x").unwrap();
        let sub_sig = file_sig(&dir.path().join("sub").join("b.md")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(dir.path().join("sub").join("b.md"), b"xyz longer").unwrap();
        let u2 = unsettled_dirs(
            dir.path(),
            &[(format!("sub{}b.md", std::path::MAIN_SEPARATOR), sub_sig)],
        );
        assert!(
            u2.contains("c:sub") && !u2.contains("c:"),
            "only sub flagged: {u2:?}"
        );
    }

    #[test]
    fn settled_dirsig_holds_back_unsettled_dirs() {
        let mut cur = BTreeMap::new();
        cur.insert("c:".to_string(), dsig(100));
        cur.insert("c:sub".to_string(), dsig(200));
        cur.insert("c:new".to_string(), dsig(300)); // a directory added this pass
        let mut stored = BTreeMap::new();
        stored.insert("c:".to_string(), dsig(50));
        stored.insert("c:sub".to_string(), dsig(150));
        let unsettled: std::collections::HashSet<String> =
            ["c:sub".to_string(), "c:new".to_string()]
                .into_iter()
                .collect();
        let out = settled_dirsig(&cur, &stored, &unsettled);
        assert_eq!(
            out.get("c:"),
            Some(&dsig(100)),
            "settled dir advances to current"
        );
        assert_eq!(
            out.get("c:sub"),
            Some(&dsig(150)),
            "unsettled dir keeps its stored value"
        );
        assert_eq!(
            out.get("c:new"),
            None,
            "unsettled newly-added dir is dropped"
        );
    }

    #[test]
    fn freshen_blocking_picks_up_new_file_and_is_noop_when_fresh() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nhello\n").unwrap();
        // Aged for the reason in `dir_mtime_map_keys_and_changes`: `cur` below is compared against
        // the map a later freshen wrote, and a file crossing the fold's ten-second boundary between
        // the two would make them differ with nothing behind it.
        age(&dir.path().join("a.md"), 3600);
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("hello", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("a.md")));

        // Nothing changed → no work, map already matches.
        let cur = dir_mtime_map(dir.path()).unwrap();
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        assert_eq!(read_dirsig(dir.path()), Some(cur));

        // Add a file → next freshen makes it searchable. Bump the dir mtime deterministically
        // (strictly after the settled state) so the gate reliably re-opens on a coarse-granularity FS.
        std::fs::write(dir.path().join("b.md"), b"# B\nworld\n").unwrap();
        bump_dir_mtime_future(dir.path());
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("world", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("b.md")));
    }

    // Regression: a file copied into the corpus can be seen by a freshen mid-copy — its PARTIAL
    // content indexed and its directory settled. When the copy finishes, the rest lands as an
    // in-place write, which does NOT re-bump the parent dir's mtime, so the `dir_mtime_map == dirsig`
    // gate would stay shut and the finalized content never reindex. Fixed by holding a dir unsettled
    // for one more pass when a file we just indexed is younger than FRESH_WINDOW_SECS (see
    // reindex_dirs_locked), forcing the next freshen to re-stat it. (877a9d6's re-stat only caught a
    // change DURING the pass, not one landing AFTER it.) The CLI `scan_delta` path re-stats every
    // file and never had this gap.
    #[test]
    fn freshen_gate_misses_content_finalized_after_a_settled_index() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nhello\n").unwrap();
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();

        // Mid-copy: a freshen sees b.md with only PARTIAL content, indexes it, and settles the dir.
        std::thread::sleep(Duration::from_millis(150));
        std::fs::write(dir.path().join("b.md"), b"partialonly").unwrap();
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();

        // The copy completes: b.md's real content lands (in-place content write — no dir-mtime bump).
        // Sleep so the finalized write gets a distinctly later mtime than the partial one — the gate's
        // re-stat compares timestamps, and a coarse-resolution FS (the CI windows runner) otherwise
        // can't tell the two writes apart, which flaked this test.
        std::thread::sleep(Duration::from_millis(150));
        std::fs::write(dir.path().join("b.md"), b"# B\nworldfinished\n").unwrap();

        // A freshen must still pick up the finalized content.
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("worldfinished", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("b.md")),
            "content finalized after the dir was settled (mid-copy) must still be indexed — the \
             dir-mtime gate misses it because a content write does not re-bump the dir mtime"
        );
    }

    #[test]
    fn freshen_blocking_scoped_picks_up_a_new_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha\n").unwrap();
        freshen_blocking(dir.path(), std::time::Duration::from_secs(3)).unwrap();
        // Add a file, then freshen — it must become searchable (via the scoped path). Set the dir
        // mtime deterministically past the settled state instead of racing the FS clock with a sleep.
        std::fs::write(dir.path().join("b.md"), b"# B\nbravo\n").unwrap();
        bump_dir_mtime_future(dir.path());
        freshen_blocking(dir.path(), std::time::Duration::from_secs(3)).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(idx
            .search("bravo", 10)
            .unwrap()
            .iter()
            .any(|h| h.path.ends_with("b.md")));
        // b.md was just written, so the pass that indexed it holds its dir unsettled for one more
        // freshen (mid-copy guard). A confirming freshen — which re-stats b.md, finds it stable, and
        // reindexes nothing — settles the dir, and dirsig then matches the current tree.
        freshen_blocking(dir.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            read_dirsig(dir.path()),
            Some(dir_mtime_map(dir.path()).unwrap())
        );
    }

    /// Task 6: the SAME three-outcome handling Task 5 gave `index_dir_at_locked` (CLI path), now on
    /// `reindex_dirs_at_locked` (the PRIMARY prod freshen path, reached via `freshen_blocking`). A
    /// transient READ failure that survives `with_read_retry`'s full budget must revert `next.files`
    /// to the OLD sig (not the freshly-observed one) — the prior doc stays searchable — AND hold the
    /// file's dir back at its STORED (pre-pass) dirsig value rather than the just-observed `cur`, so
    /// `freshen_blocking`'s fast path (`read_dirsig == cur -> return`) sees a mismatch next time and
    /// re-diffs instead of silently treating the dir as settled forever (spec R-B3, the BLOCKER).
    #[test]
    fn reindex_dirs_at_locked_transient_holds_dir_and_preserves_doc() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term\n").unwrap();
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        let old = *Manifest::load(dir.path()).files.get("a.md").unwrap();
        let stored_before = read_dirsig(dir.path()).unwrap();

        // A different SIZE (not just mtime) guarantees the diff sees this as modified regardless of
        // the mtime's whole-second granularity. In-place content edits don't bump the parent dir's
        // real mtime (see `dir_mtime_map`'s doc comment), so bump it ourselves to force
        // `freshen_blocking` off its fast path and into a real `reindex_dirs_at_locked` pass.
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term changed\n").unwrap();
        bump_dir_mtime_future(dir.path());
        let abs = abs_root(dir.path()).join("a.md");
        read_fault::arm_read(&abs, read_retries() + 1, std::io::ErrorKind::TimedOut, None);

        let stats = freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        read_fault::clear();

        assert_eq!(
            stats.transient_failures, 1,
            "the retry-exhausted read counts as a transient failure"
        );
        let manifest = Manifest::load(dir.path());
        assert_eq!(
            manifest.files.get("a.md"),
            Some(&old),
            "reverted to the OLD sig, not the freshly-observed (changed) one"
        );

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("alpha", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "the prior doc must still be searchable"
        );

        let dirsig = read_dirsig(dir.path()).unwrap();
        assert_eq!(
            dirsig.get("c:"),
            stored_before.get("c:"),
            "held at the STORED (old) dirsig value, not the just-observed `cur` — so the next \
             freshen's fast path sees a mismatch and re-diffs"
        );
    }

    /// Task 6 regression proof: once the transient fault clears, the NEXT `freshen_blocking` pass
    /// must actually re-diff the held-back dir (not stay stuck forever) and successfully index the
    /// file this time — proving the revert-then-hold-dirsig loop above is a HOLD, not a permanent
    /// wedge. This is the end-to-end path the review flagged as untested on Task 5's CLI twin.
    #[test]
    fn reindex_dirs_at_locked_transient_then_recovers_on_next_freshen() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term\n").unwrap();
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();

        std::fs::write(dir.path().join("a.md"), b"# A\nalpha term changed\n").unwrap();
        bump_dir_mtime_future(dir.path());
        let abs = abs_root(dir.path()).join("a.md");
        read_fault::arm_read(&abs, read_retries() + 1, std::io::ErrorKind::TimedOut, None);
        let s1 = freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        read_fault::clear();
        assert_eq!(
            s1.transient_failures, 1,
            "sanity: the fault fires on the first pass"
        );

        // Fault cleared. `cur` (the future-bumped dir mtime) still doesn't match the held-back
        // `stored` dirsig, so this pass must re-diff the dir (not short-circuit on the fast path)
        // and pick the file's real (unfaulted) read back up.
        let s2 = freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        assert_eq!(s2.transient_failures, 0, "the fault is cleared this pass");
        assert_eq!(s2.added, 1, "the file is re-indexed once the fault clears");

        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        assert!(
            idx.search("changed", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("a.md")),
            "the updated content is now searchable"
        );

        // A freshly-(re)indexed file holds its dir unsettled for one more pass (the FRESH_WINDOW
        // mid-copy guard, same as `freshen_blocking_scoped_picks_up_a_new_file`) — a confirming
        // freshen settles it, proving the dirsig genuinely advances rather than staying wedged.
        freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        assert_eq!(
            read_dirsig(dir.path()),
            Some(dir_mtime_map(dir.path()).unwrap()),
            "dirsig advances to the current tree now that the dir has settled"
        );
    }

    /// Task 6: a PERMANENT failure (bad CFB header, no `io::Error` in the chain) keeps the CURRENT
    /// sig in `next.files` — the file is treated as settled/unchanged and never retried, matching
    /// `index_dir_at_locked`'s (Task 5) behavior on the same fixture, now on the freshen path.
    #[test]
    fn reindex_dirs_at_locked_permanent_records_sig_and_is_not_retried() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world\n").unwrap();
        std::fs::write(
            dir.path().join("bad.doc"),
            b"this is not a real CFB .doc file",
        )
        .unwrap();

        let s1 = freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        assert_eq!(
            s1.permanent_skips, 1,
            "the corrupt .doc is a permanent skip"
        );
        assert!(
            Manifest::load(dir.path()).files.contains_key("bad.doc"),
            "its sig IS recorded, so it's treated as settled"
        );

        // Change an UNRELATED file so this pass actually re-runs the indexing loop — bad.doc's
        // unchanged sig must keep it out of `delta.changed` entirely, so it's never re-attempted.
        std::fs::write(dir.path().join("ok.md"), b"# T\nhello world again\n").unwrap();
        bump_dir_mtime_future(dir.path());
        let s2 = freshen_blocking(dir.path(), Duration::from_secs(3)).unwrap();
        assert_eq!(
            s2.permanent_skips, 0,
            "an unchanged permanently-bad file is not re-attempted next pass"
        );
    }

    /// Task 10 (D1) — the headline network-scale fix: an already-elapsed `deadline` must stop the
    /// scoped per-dir walk BETWEEN dirs (not mid-dir, not never), serve the current index (0 dirs
    /// indexed this pass), and hold back every dir it didn't reach so the next (unbounded) pass
    /// resumes exactly there instead of losing or half-applying the change.
    #[test]
    fn reindex_deadline_serves_stale_and_holds_remaining_dirs() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("a.md"), "alpha body").unwrap();
        std::fs::write(b.path().join("b.md"), "beta body").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap();
        let stored = read_dirsig(state.path()).unwrap();

        // Change BOTH roots so their dir keys both land in `changed` — a single-dir change would
        // never prove "remaining dirs held back", only "the one dir held back".
        std::fs::write(a.path().join("a.md"), "alpha body changed, now much longer").unwrap();
        std::fs::write(b.path().join("b.md"), "beta body changed, now much longer").unwrap();
        bump_dir_mtime_future(a.path());
        bump_dir_mtime_future(b.path());

        let cur = dir_mtime_map_at(&roots, state.path()).unwrap();
        let (changed, added, removed) = diff_corpus_dirs(&stored, &cur);
        assert_eq!(
            changed.len(),
            2,
            "sanity: both roots' dirs changed: {changed:?}"
        );

        // Already-elapsed deadline: the loop's per-dir check must fire before the FIRST dir is
        // even resolved/scanned.
        let deadline = Some(std::time::Instant::now());
        let stats = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            deadline,
            1,
            None,
        )
        .unwrap();
        assert_eq!(
            stats.added, 0,
            "deadline already elapsed before the walk started — nothing indexed this pass: {stats:?}"
        );

        let dirsig = read_dirsig(state.path()).unwrap();
        assert_eq!(
            dirsig.get("c:A:"),
            stored.get("c:A:"),
            "root A held back at the STORED value, not the just-observed one"
        );
        assert_eq!(
            dirsig.get("c:B:"),
            stored.get("c:B:"),
            "root B held back at the STORED value, not the just-observed one"
        );

        // The manifest content is UNCHANGED (serve-stale: never partially-deletes) — both old
        // bodies are still what's on record and still searchable.
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("alpha body", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("A/a.md")),
            "the OLD content is still searchable — the timed-out pass didn't delete it"
        );

        // A follow-up UNBOUNDED pass (as the maintenance loop's next freshen would run) resumes
        // and finishes both dirs the first pass held back.
        let stats2 = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            None,
            3,
            None,
        )
        .unwrap();
        assert_eq!(
            stats2.added, 2,
            "the follow-up unbounded pass finishes both previously-held-back dirs: {stats2:?}"
        );
        let idx2 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx2.search("changed", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("A/a.md")),
            "root A's change is now indexed"
        );
        assert!(
            idx2.search("changed", 10)
                .unwrap()
                .iter()
                .any(|h| h.path.ends_with("B/b.md")),
            "root B's change is now indexed"
        );
    }

    /// Data-safety regression: an ALREADY-ELAPSED deadline (Task 10) must never let an
    /// UNCONFIRMED dir-vanish inference (the `removed` list, computed from a plain
    /// dirsig-vs-mtime diff BEFORE this pass's walk ever ran) turn into an actual doc/graph
    /// removal. Reproduces the exact interaction `freshen_blocking_at` can hit in production: a
    /// peer holds `index.lock` long enough to burn the whole wall budget, so by the time we
    /// acquire it the deadline is already in the past and the scoped per-dir loop in
    /// `scan_scoped_delta_at` breaks on its FIRST iteration — the root's own dir key (in
    /// `changed`, since a transient unmount empties its listing) goes straight into
    /// `deadline_held_dirs` UNSCANNED. Meanwhile a subdirectory that vanished in the same breath
    /// lands in `removed` (its own dir key disappeared from the mtime map entirely). Because the
    /// root ALSO has a file directly under it, that file survives untouched (its dir was never
    /// scanned, never in `removed`) — so the Task 8 empty-mount guard's `survivors == 0` check
    /// never fires, and without the fix the `removed`-list inference alone would silently drop
    /// every doc under the vanished subdirectory.
    #[test]
    fn deadline_truncated_pass_holds_removed_subdir_docs_instead_of_dropping_them() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("root_file.md"), "root level content\n").unwrap();
        std::fs::create_dir(root.path().join("sub")).unwrap();
        std::fs::write(
            root.path().join("sub").join("sub_file.md"),
            "sub level content\n",
        )
        .unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with both docs
        let stored = read_dirsig(state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            2,
            "sanity: both docs indexed"
        );

        // The subdir transiently vanishes (unmount-style): its own dir key drops out of the
        // mtime map entirely (-> `removed`), while the ROOT's own listing loses an entry (-> its
        // key in `changed`) but the root directory itself stays put.
        std::fs::remove_dir_all(root.path().join("sub")).unwrap();
        bump_dir_mtime_future(root.path());

        let cur = dir_mtime_map_at(&roots, state.path()).unwrap();
        let (changed, added, removed) = diff_corpus_dirs(&stored, &cur);
        assert_eq!(
            changed,
            vec!["c:".to_string()],
            "sanity: only the root's own key changed"
        );
        assert_eq!(
            removed,
            vec!["c:sub".to_string()],
            "sanity: the subdir's key vanished entirely"
        );

        // Already-elapsed deadline: the scoped loop's per-dir check fires before the FIRST (only)
        // changed dir is even resolved — nothing gets scanned this pass.
        let deadline = Some(std::time::Instant::now());
        let stats = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            deadline,
            1,
            None,
        )
        .unwrap();
        assert_eq!(
            stats.removed, 0,
            "a deadline-truncated pass must drop NOTHING, even a subdir the pre-scan diff called \
             `removed`: {stats:?}"
        );

        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.len(),
            2,
            "both docs survive the truncated pass, including the one under the 'removed' \
             subdir: {:?}",
            manifest.files
        );
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("sub level content", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "sub/sub_file.md"),
            "the held-back subdir doc is still searchable after the truncated pass"
        );

        // A follow-up UNBOUNDED (complete) pass, once given the chance to actually scan, performs
        // the real removal via the empty-mount-guarded path (this is a genuine deletion, not an
        // empty mount: the root still has `root_file.md` either way).
        let stats2 = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            None,
            1,
            None,
        )
        .unwrap();
        assert_eq!(
            stats2.removed, 1,
            "the complete follow-up pass performs the real removal: {stats2:?}"
        );
        let manifest2 = Manifest::load(state.path());
        assert_eq!(
            manifest2.files.len(),
            1,
            "only the genuinely-removed subdir doc is gone: {:?}",
            manifest2.files
        );
        assert!(manifest2.files.contains_key("root_file.md"));
    }

    /// Fix round 2 regression: the empty-mount guard must be evaluated PER ROOT, not once for
    /// the whole pass. Round 1 skipped the guard globally whenever ANY dir was deadline-held,
    /// which reintroduced the exact Task 8 loss for a DIFFERENT root that this pass fully,
    /// successfully scanned and found suspiciously empty: multi-share corpus, root A empty-mounts
    /// (scanned to completion this pass), root B is slow/lock-contended and gets deadline-held —
    /// under round 1, A's guard was skipped just because B was held, and A's docs were dropped
    /// for real. Uses the `deadline_fault` test seam (see its doc) instead of a real-time race to
    /// make "A fully scanned, B held" deterministic — a genuine wall-clock deadline can't
    /// reliably land between two near-instant dir scans.
    #[test]
    fn deadline_held_root_does_not_suppress_a_different_roots_empty_mount_guard() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("a1.md"), "alpha one\n").unwrap();
        std::fs::write(a.path().join("a2.md"), "alpha two\n").unwrap();
        std::fs::write(b.path().join("b1.md"), "beta body\n").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with all 3 docs
        let stored = read_dirsig(state.path()).unwrap();
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            3,
            "sanity: all 3 docs indexed"
        );

        // Root A goes empty while still mounted (bumps ONLY its own dir key into `changed`, both
        // files vanish). Root B has an ordinary content change (also bumps its own dir key into
        // `changed`) — unrelated to empty-mount, just here to be the OTHER root that gets held.
        std::fs::remove_file(a.path().join("a1.md")).unwrap();
        std::fs::remove_file(a.path().join("a2.md")).unwrap();
        bump_dir_mtime_future(a.path());
        std::fs::write(
            b.path().join("b1.md"),
            "beta body changed, now much longer\n",
        )
        .unwrap();
        bump_dir_mtime_future(b.path());

        let cur = dir_mtime_map_at(&roots, state.path()).unwrap();
        let (changed, added, removed) = diff_corpus_dirs(&stored, &cur);
        assert_eq!(
            changed,
            vec!["c:A:".to_string(), "c:B:".to_string()],
            "sanity: both roots' dirs changed, A sorts first: {changed:?}"
        );
        assert!(
            removed.is_empty(),
            "sanity: no dir vanished entirely: {removed:?}"
        );

        // Force the per-dir loop to stop after root A's dir is fully scanned but before it
        // reaches root B — deterministic stand-in for "B is slow/lock-held and burns the
        // deadline", without racing a real Instant against two near-instant dir scans.
        deadline_fault::arm_after(1);
        let deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs(3600));
        let stats = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            deadline,
            1,
            None,
        )
        .unwrap();
        deadline_fault::clear();

        assert_eq!(
            stats.removed, 0,
            "root A's docs must be HELD (empty-mount), not dropped, even though root B was \
             separately deadline-held this same pass: {stats:?}"
        );
        assert_eq!(
            stats.empty_mount_holds, 1,
            "root A is flagged as an empty-mount hold: {stats:?}"
        );

        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.len(),
            3,
            "all 3 docs survive: A's 2 held by the empty-mount guard, B's 1 held by the \
             deadline: {:?}",
            manifest.files
        );
        assert!(
            manifest.files.contains_key("A/a1.md") && manifest.files.contains_key("A/a2.md"),
            "root A's docs specifically survive, not just the count: {:?}",
            manifest.files
        );
    }

    #[test]
    fn freshen_blocking_degrades_when_lock_held_until_deadline() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), b"# A\nx\n").unwrap();
        index_dir(dir.path(), false).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        std::fs::write(dir.path().join("b.md"), b"# B\ny\n").unwrap(); // pending delta

        let _held = crate::index::lock::try_index_lock(dir.path()).expect("hold the lock");
        let start = std::time::Instant::now();
        // Lock is held by us on this thread; freshen must not hang — it returns by the deadline.
        freshen_blocking(dir.path(), Duration::from_millis(200)).unwrap();
        assert!(
            start.elapsed() >= Duration::from_millis(200),
            "waited for the deadline"
        );
        assert!(start.elapsed() < Duration::from_secs(2), "did not hang");
    }
}

#[cfg(test)]
mod store_root_tests {
    use super::*;

    #[test]
    fn doc_file_bare_relpath_is_backcompat_for_single_empty_label_root() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), "hi").unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        // bare relpath, byte-identical to today: root.join("a.md")
        let want = std::fs::canonicalize(dir.path().join("a.md")).unwrap();
        assert_eq!(std::fs::canonicalize(idx.doc_file("a.md")).unwrap(), want);
    }

    #[test]
    fn doc_file_resolves_label_to_the_right_root() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("x.md"), "A").unwrap();
        std::fs::write(b.path().join("x.md"), "B").unwrap();
        let roots = vec![
            Root {
                label: "docs".into(),
                path: a.path().into(),
            },
            Root {
                label: "specs".into(),
                path: b.path().into(),
            },
        ];
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert_eq!(
            std::fs::canonicalize(idx.doc_file("docs/x.md")).unwrap(),
            std::fs::canonicalize(a.path().join("x.md")).unwrap()
        );
        assert_eq!(
            std::fs::canonicalize(idx.doc_file("specs/x.md")).unwrap(),
            std::fs::canonicalize(b.path().join("x.md")).unwrap()
        );
    }

    #[test]
    fn doc_key_prefixes_label_unless_empty() {
        let a = tempfile::tempdir().unwrap();
        let root = abs_root(a.path());
        let abs = root.join("sub").join("f.md");
        assert_eq!(doc_key("", &root, &abs), "sub/f.md"); // back-compat bare
        assert_eq!(doc_key("docs", &root, &abs), "docs/sub/f.md"); // labeled
    }

    #[test]
    fn multi_root_indexes_both_and_keys_are_labeled_no_collision() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("dup.md"), "alpha body unique_a").unwrap();
        std::fs::write(b.path().join("dup.md"), "beta body unique_b").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        let stats = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(
            stats.added, 2,
            "identical relpath in both roots → 2 docs, no collision"
        );
        // All artifacts under state, nothing written into the corpus roots.
        assert!(state.path().join(".glossa").join("index").is_dir());
        assert!(!a.path().join(".glossa").exists());
        assert!(!b.path().join(".glossa").exists());
        // Keys are labeled; doc_file round-trips each to its own root.
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(idx.read_chunk_by_ord("A/dup.md", 1).unwrap().is_some());
        assert!(idx.read_chunk_by_ord("B/dup.md", 1).unwrap().is_some());
    }

    #[test]
    fn single_root_index_dir_wrapper_is_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), "hello single root").unwrap();
        let stats = index_dir(dir.path(), true).unwrap();
        assert_eq!(stats.added, 1);
        assert!(dir.path().join(".glossa").join("index").is_dir()); // co-located, as today
    }

    #[test]
    fn ensure_fresh_at_is_multi_root_and_does_not_destructively_wipe_a_separated_state_dir() {
        // Regression: `ensure_fresh` (the CLI search/grep/glob freshness pre-check) used to be a
        // single-root-only primitive. Calling it with `state_base` alone (as if it were the sole
        // corpus root) in SEPARATED state-dir mode makes its scan see NONE of the actual corpus
        // files (they live under the real roots, not state_base) and misreads every already-indexed
        // doc as deleted — the next reindex then DROPS it. `ensure_fresh_at` must walk every root.
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap(); // state_base != any root: true separation
        std::fs::write(a.path().join("a.md"), "alpha content here").unwrap();
        std::fs::write(b.path().join("b.md"), "beta content here").unwrap();
        let roots = vec![
            Root {
                label: "docs".into(),
                path: a.path().into(),
            },
            Root {
                label: "specs".into(),
                path: b.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap();

        // Nothing changed on disk: ensure_fresh_at must be a no-op, NOT drop both docs.
        let s = ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            (s.added, s.removed, s.unchanged),
            (0, 0, 2),
            "unchanged multi-root corpus must not be reported as removed: {s:?}"
        );
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.read_chunk_by_ord("docs/a.md", 1).unwrap().is_some(),
            "docs/a.md must survive an ensure_fresh_at pass"
        );
        assert!(
            idx.read_chunk_by_ord("specs/b.md", 1).unwrap().is_some(),
            "specs/b.md must survive an ensure_fresh_at pass"
        );

        // A new file under the SECONDARY root is picked up.
        std::fs::write(b.path().join("c.md"), "gamma content here").unwrap();
        let s2 = ensure_fresh_at(&roots, state.path()).unwrap();
        assert_eq!(
            s2.added, 1,
            "new file under the secondary root is added: {s2:?}"
        );
        let idx2 = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(idx2.read_chunk_by_ord("specs/c.md", 1).unwrap().is_some());
    }

    #[test]
    fn index_file_into_persists_the_precomputed_labeled_key() {
        use crate::root::Root;
        // Multi-root: the persisted key carries the label the CALLER computed (never re-derived here).
        let labeled = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(labeled.path().join("f.md"), "labeled body zulu").unwrap();
        let roots = vec![Root {
            label: "docs".into(),
            path: labeled.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.read_chunk_by_ord("docs/f.md", 1).unwrap().is_some(),
            "key is <label>/<relpath>"
        );
        assert!(
            idx.read_chunk_by_ord("f.md", 1).unwrap().is_none(),
            "label is not dropped"
        );

        // Single empty-label root: bare relpath, byte-identical to today.
        let bare = tempfile::tempdir().unwrap();
        let state2 = tempfile::tempdir().unwrap();
        std::fs::write(bare.path().join("f.md"), "bare body zulu").unwrap();
        index_dir_at(
            &[Root {
                label: String::new(),
                path: bare.path().into(),
            }],
            state2.path(),
            true,
        )
        .unwrap();
        let idx2 = DocIndex::open_or_create_at(
            &[Root {
                label: String::new(),
                path: bare.path().into(),
            }],
            state2.path(),
        )
        .unwrap();
        assert!(
            idx2.read_chunk_by_ord("f.md", 1).unwrap().is_some(),
            "empty label ⇒ bare relpath key"
        );
    }

    #[test]
    fn multi_root_freshen_picks_up_new_file_under_secondary_root() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(a.path().join("seed.md"), "seed body in A").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        // Initial index: only root A has a file.
        let s0 = index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(s0.added, 1);
        let dirsig0 = read_dirsig(state.path()).unwrap();

        // A NEW file lands under the SECONDARY root B. Before this fix, `reindex_dirs_locked`
        // only ever walked `idx.primary_root()`, so a live MCP server would never pick this up.
        std::fs::write(b.path().join("new.md"), "brand new body in B").unwrap();

        // The freshen gate: `dir_mtime_map_at` over ALL roots must differ from the persisted
        // dirsig (the write above bumped root B's OWN dir mtime, a key `dir_mtime_map` — the
        // single-root form — would never even observe).
        let cur = dir_mtime_map_at(&roots, state.path()).unwrap();
        assert_ne!(
            cur, dirsig0,
            "dirsig gate must detect the change under the secondary root"
        );
        let (changed, added, removed) = diff_corpus_dirs(&dirsig0, &cur);

        let stats = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &changed,
            &added,
            &removed,
            false,
            None,
            read_retries(),
            None,
        )
        .unwrap();
        assert_eq!(
            stats.added, 1,
            "the new file under root B is picked up: {stats:?}"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.read_chunk_by_ord("B/new.md", 1).unwrap().is_some(),
            "new file is indexed under its LABELED key, not dropped or mis-keyed"
        );

        // `new.md` was written moments ago, so it falls inside the FRESH_WINDOW_SECS mid-copy
        // hold: root B's dirsig entry is intentionally NOT advanced to the fresh value yet (it
        // stays at its pre-write value, forcing a re-verify next freshen). That hold only
        // self-heals correctly if `parent_dir_key_at`'s key for root B agrees EXACTLY with
        // `dir_mtime_map_at`'s own key format (`"c:B:"`) — the reviewer's flagged concern. A
        // format mismatch would silently fail to hold it back (the key wouldn't be found in
        // `unsettled`), advancing the dirsig early and masking the re-verify.
        let dirsig1 = read_dirsig(state.path()).unwrap();
        assert_eq!(
            dirsig1.get("c:B:"),
            dirsig0.get("c:B:"),
            "root B's dir stays held back at its pre-write value (mid-copy hold), proving \
             parent_dir_key_at agrees with dir_mtime_map_at's key format: {dirsig1:?}"
        );
        // Root A (untouched by root B's write) settles normally to the current value.
        assert_eq!(dirsig1.get("c:A:"), cur.get("c:A:"));
    }

    #[test]
    fn split_doc_key_unmatched_label_falls_back_to_bare_relpath() {
        use crate::root::Root;
        let roots = vec![
            Root {
                label: "docs".into(),
                path: PathBuf::from("/tmp/docs"),
            },
            Root {
                label: "specs".into(),
                path: PathBuf::from("/tmp/specs"),
            },
        ];
        // A matching label splits normally.
        assert_eq!(split_doc_key("docs/a.md", &roots), ("docs", "a.md"));
        // A label that matches NO configured root (e.g. a since-removed root, or a link src that
        // predates a rename) falls back to treating the WHOLE key as a bare relpath under the
        // first root — the same defensive fallback `DocIndex::doc_file` uses.
        assert_eq!(split_doc_key("gone/old.md", &roots), ("", "gone/old.md"));
    }

    #[test]
    #[cfg(feature = "graph")]
    fn two_root_references_never_cross_roots() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        // A SAME-NAMED target file in BOTH roots — a naive single-root-anchored resolver would
        // ambiguously canonicalize against whichever root it was given, potentially fabricating
        // (or missing) an edge.
        std::fs::write(a.path().join("src.md"), "see [it](target.md)").unwrap();
        std::fs::write(a.path().join("target.md"), "A's target").unwrap();
        std::fs::write(b.path().join("target.md"), "B's target").unwrap();
        let roots = vec![
            Root {
                label: "A".into(),
                path: a.path().into(),
            },
            Root {
                label: "B".into(),
                path: b.path().into(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap();
        let g = crate::graph::store::GraphStore::open(state.path()).unwrap();
        let neighbors = crate::graph::traverse::neighbors(&g, "A/src.md", None, 1).unwrap();
        assert!(
            neighbors.contains(&"A/target.md".to_string()),
            "src.md's relative link resolves to ITS OWN root's target: {neighbors:?}"
        );
        assert!(
            !neighbors.contains(&"B/target.md".to_string()),
            "must NOT fabricate a cross-root edge to the same-named file in root B: {neighbors:?}"
        );
    }

    #[test]
    fn resolve_dir_key_roundtrips_parent_dir_key_at() {
        use crate::root::Root;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(a.path().join("sub")).unwrap();
        let roots = vec![
            Root {
                label: "docs".into(),
                path: a.path().into(),
            },
            Root {
                label: String::new(),
                path: b.path().into(),
            },
        ];

        // Labeled root, nested file.
        let labeled_key = doc_key(
            "docs",
            &abs_root(a.path()),
            // Build the file path from the SAME canonical base passed as root_abs — on Windows the raw
            // tempdir path and its `abs_root` (canonicalized, `\\?\`-stripped) differ, so a raw abs
            // here would fail `rel_key`'s strip_prefix and store the whole path as the key.
            &abs_root(a.path()).join("sub").join("f.md"),
        );
        let dir_key = parent_dir_key_at(&labeled_key, &roots);
        let (dir_abs, label) = resolve_dir_key(&dir_key, &roots).expect("labeled key resolves");
        assert_eq!(label, "docs");
        assert_eq!(dir_abs, abs_root(a.path()).join("sub"));

        // Unlabeled (back-compat) root, root-level file.
        let bare_key = doc_key("", &abs_root(b.path()), &abs_root(b.path()).join("g.md"));
        let dir_key2 = parent_dir_key_at(&bare_key, &roots);
        let (dir_abs2, label2) = resolve_dir_key(&dir_key2, &roots).expect("bare key resolves");
        assert_eq!(label2, "");
        assert_eq!(dir_abs2, abs_root(b.path()));
    }

    /// A corpus on a network share is the deployment this guards. Windows canonicalizes a UNC path
    /// to `\\?\UNC\server\share\dir`, so stripping only the four-character verbatim prefix — which
    /// is what this code did — yields `UNC\server\share\dir`: a RELATIVE path whose first component
    /// is a directory named "UNC". Every `root.join(rel)` built from it points nowhere, and the
    /// corpus silently resolves to nothing. Verified against `GetFinalPathNameByHandleW` on a real
    /// share before fixing; these cases are the string halves of that, so they run everywhere.
    #[test]
    fn strip_verbatim_prefix_handles_unc_and_drive_forms() {
        // The drive form: dropping the prefix leaves an absolute path, as it always did.
        assert_eq!(
            strip_verbatim_prefix(r"\\?\C:\corpus\docs"),
            r"C:\corpus\docs"
        );

        // The UNC form: the prefix must become `\\`, not disappear.
        assert_eq!(
            strip_verbatim_prefix(r"\\?\UNC\fileserver\kb\docs"),
            r"\\fileserver\kb\docs"
        );
        // The share root itself, with nothing below it.
        assert_eq!(
            strip_verbatim_prefix(r"\\?\UNC\fileserver\kb"),
            r"\\fileserver\kb"
        );

        // No prefix: untouched. Covers every non-Windows path, which never carries one.
        assert_eq!(
            strip_verbatim_prefix("/srv/corpus/docs"),
            "/srv/corpus/docs"
        );
        assert_eq!(strip_verbatim_prefix(r"C:\corpus"), r"C:\corpus");
        assert_eq!(
            strip_verbatim_prefix(r"\\fileserver\kb\docs"),
            r"\\fileserver\kb\docs"
        );

        // A directory genuinely called "UNC" is not a prefix and must survive as a component.
        assert_eq!(
            strip_verbatim_prefix(r"\\?\C:\UNC\notes"),
            r"C:\UNC\notes",
            "only the prefix form is special, not the word"
        );
    }

    #[test]
    fn reindex_scoped_rescan_skips_unrelated_dir() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("a")).unwrap();
        std::fs::create_dir_all(root.path().join("b")).unwrap();
        std::fs::write(root.path().join("a").join("f.md"), "alpha one\n").unwrap();
        std::fs::write(root.path().join("b").join("f.md"), "bravo one\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest + dirsig
        rescan_probe::take(); // drop anything the seeding pass recorded

        // Content-only edit to a/f.md — a DIFFERENT length than the original so `FileSig` (size +
        // second-granularity mtime) registers a change even when both writes land in the same wall
        // clock second. This does NOT bump a/'s own directory mtime (a dir's mtime only tracks
        // add/remove/rename of its entries) — force that deterministically, the same technique
        // `freshen_blocking_scoped_picks_up_a_new_file` uses for a coarse-granularity FS clock.
        std::fs::write(root.path().join("a").join("f.md"), "alpha TWO revised\n").unwrap();
        filetime::set_file_mtime(
            root.path().join("a"),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();

        freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();

        let walked = rescan_probe::take();
        let a_abs = abs_root(root.path()).join("a");
        let b_abs = abs_root(root.path()).join("b");
        assert!(
            walked.contains(&a_abs),
            "a's dir must be re-walked (it changed): {walked:?}"
        );
        assert!(
            !walked.contains(&b_abs),
            "b's dir must NOT be re-walked — the scoped best case: {walked:?}"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("TWO", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "a/f.md"),
            "a's updated content is searchable"
        );
        assert!(
            idx.search("bravo", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "b/f.md"),
            "b's untouched content is still searchable"
        );
    }

    #[test]
    fn reindex_scoped_rescan_still_drops_removed_dir_files() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("c")).unwrap();
        std::fs::write(root.path().join("c").join("one.md"), "gamma one\n").unwrap();
        std::fs::write(root.path().join("c").join("two.md"), "gamma two\n").unwrap();
        // Task 8, fix round 1: a residual doc directly under the root keeps this a PARTIAL
        // deletion (some of the root's docs survive) rather than a complete wipe of a
        // previously-populated root. Under the empty-mount safety policy, emptying a root
        // ENTIRELY via the (force-less) freshen path now HOLDS by default — only a partial
        // removal still drops normally without `--force`, which is what this test guards.
        std::fs::write(root.path().join("keepalive.md"), "delta stays\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        std::fs::remove_dir_all(root.path().join("c")).unwrap();
        // Removing c/ bumps the ROOT dir's own mtime (an entry vanished from it) — force it
        // deterministically for a coarse-granularity FS clock, same technique as elsewhere here.
        filetime::set_file_mtime(
            root.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();

        let stats =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            stats.removed, 2,
            "both of c/'s files drop without a full-corpus walk: {stats:?}"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("gamma", 10).unwrap().is_empty(),
            "removed dir's content must no longer be searchable"
        );
        assert!(
            idx.search("delta", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "keepalive.md"),
            "the surviving doc outside the removed dir is untouched"
        );
        let manifest = Manifest::load(state.path());
        assert!(
            manifest.files.contains_key("keepalive.md") && manifest.files.len() == 1,
            "partial deletion: root not flagged as empty-mount (one doc still survives): {:?}",
            manifest.files
        );
    }

    /// Task 8, fix round 1: the empty-mount guard must also protect the SCOPED freshen path
    /// (`reindex_dirs_at_locked` via `scan_scoped_delta_at`), not just the CLI's always-full
    /// `scan_delta_at` walk. A share going empty while still mounted bumps only the ROOT's own
    /// dir key into `changed` (never all-empty), so `scan_scoped_delta_at` takes the SCOPED
    /// branch, not the full-walk fallback — this is exactly the gap a review caught: the
    /// per-dir scoped carry-forward would otherwise drop every doc under the root because BOTH
    /// its files live directly in the root (no surviving doc anywhere under the label).
    #[test]
    fn reindex_scoped_rescan_holds_root_on_empty_mount() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("one.md"), "gamma one\n").unwrap();
        std::fs::write(root.path().join("two.md"), "gamma two\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with 2 entries

        // The share goes empty while still mounted: both files vanish, but the root directory
        // itself stays put — bumps ONLY the root's own dir mtime, the exact shape a transient
        // empty-mount presents as (never lands the root's own key in `removed`).
        std::fs::remove_file(root.path().join("one.md")).unwrap();
        std::fs::remove_file(root.path().join("two.md")).unwrap();
        filetime::set_file_mtime(
            root.path(),
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();

        let stats =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            stats.removed, 0,
            "held back, not mass-removed, via the SCOPED freshen path: {stats:?}"
        );

        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.len(),
            2,
            "both stale docs survive the scoped rescan: {:?}",
            manifest.files
        );
        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(
            idx.search("gamma", 10)
                .unwrap()
                .iter()
                .any(|h| h.path == "one.md"),
            "held doc stays searchable"
        );

        // `--force` is the escape hatch for a genuinely emptied corpus root: it resets the
        // manifest before scanning, so `had_prior` is false and the empty state sticks.
        index_dir_at(&roots, state.path(), true).unwrap();
        let manifest = Manifest::load(state.path());
        assert!(
            manifest.files.is_empty(),
            "force makes the genuinely-empty state stick: {:?}",
            manifest.files
        );
    }

    /// The empty-mount guard used to require `abs_root(&r.path).is_dir()` — "the root is still
    /// physically present". `is_dir()` answers false for EVERY stat failure, so an unreachable
    /// root (share offline, credentials rejected, path renamed) switched the guard off and the
    /// scoped rescan removed every doc under it — silently: no `removed` count the operator sees,
    /// no metric, and `/ready` kept answering ready. Observed end-to-end against an SMB corpus
    /// whose service account could not reach the share. Dropping a whole root now requires the
    /// root to read back as a present, empty directory; anything else holds.
    #[test]
    fn reindex_scoped_rescan_holds_root_when_root_path_is_unreachable() {
        use crate::root::Root;
        let parent = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let root_path = parent.path().join("corpus");
        std::fs::create_dir_all(&root_path).unwrap();
        std::fs::write(root_path.join("one.md"), "delta one\n").unwrap();
        std::fs::write(root_path.join("two.md"), "delta two\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root_path.clone(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap(); // seed manifest with 2 entries

        // The root itself stops resolving — the share's stand-in for "mount went away". The files
        // are NOT deleted from the corpus; they are simply out of reach this pass.
        std::fs::rename(&root_path, parent.path().join("corpus-moved")).unwrap();

        let stats =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            stats.removed, 0,
            "an unreachable root must not read as a mass delete: {stats:?}"
        );
        assert_eq!(
            stats.empty_mount_holds, 1,
            "the hold must be observable, not silent: {stats:?}"
        );
        let manifest = Manifest::load(state.path());
        assert_eq!(
            manifest.files.len(),
            2,
            "both docs survive while the root is unreachable: {:?}",
            manifest.files
        );

        // Back in reach: the hold clears on its own, nothing was lost.
        std::fs::rename(parent.path().join("corpus-moved"), &root_path).unwrap();
        filetime::set_file_mtime(
            &root_path,
            filetime::FileTime::from_system_time(
                std::time::SystemTime::now() + std::time::Duration::from_secs(30),
            ),
        )
        .unwrap();
        let stats =
            freshen_blocking_at(&roots, state.path(), std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            stats.empty_mount_holds, 0,
            "the hold clears once the root answers again: {stats:?}"
        );
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            2,
            "and the docs are still there"
        );
    }

    /// A rebuild starts from an empty manifest, which is exactly what leaves an unreachable root's
    /// documents with nothing to compare against — they just stop existing. The refusal lives in
    /// `index_dir_at_locked` and not in the CLI because the MCP `index` tool passes `force=true`
    /// from a client, and the post-upgrade schema migration runs with nobody watching.
    #[test]
    fn force_rebuild_refuses_while_a_root_is_unreachable() {
        use crate::root::Root;
        let parent = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let near = parent.path().join("near");
        let far = parent.path().join("far");
        std::fs::create_dir_all(&near).unwrap();
        std::fs::create_dir_all(&far).unwrap();
        std::fs::write(near.join("one.md"), "epsilon one\n").unwrap();
        std::fs::write(far.join("two.md"), "epsilon two\n").unwrap();
        let roots = vec![
            Root {
                label: "near".into(),
                path: near.clone(),
            },
            Root {
                label: "far".into(),
                path: far.clone(),
            },
        ];
        index_dir_at(&roots, state.path(), true).unwrap();
        assert_eq!(Manifest::load(state.path()).files.len(), 2);

        std::fs::rename(&far, parent.path().join("far-moved")).unwrap();
        let err = index_dir_at(&roots, state.path(), true)
            .expect_err("a rebuild that cannot see the whole corpus must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("refusing a full rebuild") && msg.contains("far"),
            "the refusal must name the root: {msg}"
        );
        // The message crosses the MCP boundary verbatim, so it names the LABEL and nothing else —
        // no absolute path, no OS error text. Those go to the log instead.
        assert!(
            !msg.contains(&far.display().to_string()),
            "the error must not carry server paths: {msg}"
        );
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            2,
            "and must not have dropped anything on its way out"
        );

        // Nothing to lose, nothing to refuse: a rebuild into a FRESH state dir still indexes the
        // roots it can reach, so wiring up a share incrementally is not blocked.
        let fresh = tempfile::tempdir().unwrap();
        let stats = index_dir_at(&roots, fresh.path(), true).unwrap();
        assert_eq!(
            stats.added, 1,
            "the reachable root still indexes: {stats:?}"
        );
    }

    /// The other half of the same failure: a root that is MOUNTED but lists nothing passes the
    /// readability check, yet a reset still leaves its documents with nothing to compare against.
    /// `--force` keeps its documented meaning (it is how a deliberate emptying sticks), but the
    /// schema migration never asked to empty anything — it fires by itself after a version bump,
    /// which is exactly when a share may still be coming up and nobody is watching.
    #[test]
    fn schema_migration_refuses_while_a_populated_root_lists_nothing() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("one.md"), "zeta one\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        // Pin the manifest to an older schema so the next pass is a migration, and empty the root
        // the way a share that answers but has not mounted its content would.
        let mut old = Manifest::load(state.path());
        old.index_schema_version = 0;
        old.save(state.path()).unwrap();
        std::fs::remove_file(root.path().join("one.md")).unwrap();

        let err = index_dir_at(&roots, state.path(), false)
            .expect_err("an unattended migration must not rebuild over an empty root");
        assert!(
            err.to_string()
                .contains("refusing the index schema migration"),
            "{err}"
        );
        assert_eq!(
            Manifest::load(state.path()).files.len(),
            1,
            "the doc is still on the books"
        );

        // `--force` is the operator saying they meant it, and still goes through.
        index_dir_at(&roots, state.path(), true).unwrap();
        assert!(Manifest::load(state.path()).files.is_empty());
    }

    #[test]
    fn reindex_scoped_rescan_falls_back_to_full_walk_on_unresolvable_key() {
        use crate::root::Root;
        let root = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("a.md"), "alpha content\n").unwrap();
        let roots = vec![Root {
            label: String::new(),
            path: root.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        // A new file that the (bogus) diff below never names — only a full-walk fallback picks it up.
        std::fs::write(root.path().join("b.md"), "bravo content\n").unwrap();
        let cur = dir_mtime_map_at(&roots, state.path()).unwrap();

        // Hand-crafted bogus `changed` key: a labeled form whose label matches no configured root.
        // `resolve_dir_key` must return `None` for it, and the caller must fall back to a full walk
        // rather than silently under-scan (and miss b.md).
        let bogus = vec!["c:no-such-label:sub".to_string()];
        let stats = reindex_dirs_at_locked(
            &roots,
            state.path(),
            &cur,
            &bogus,
            &[],
            &[],
            false,
            None,
            read_retries(),
            None,
        )
        .unwrap();
        assert_eq!(
            stats.added, 1,
            "fallback full walk still finds the new file: {stats:?}"
        );

        let idx = DocIndex::open_or_create_at(&roots, state.path()).unwrap();
        assert!(idx
            .search("bravo", 10)
            .unwrap()
            .iter()
            .any(|h| h.path == "b.md"));
    }

    /// Builds a one-root index over a single PDF and returns its graph edges plus a label lookup.
    ///
    /// The point of the pair: a `PARENT` edge proves only that SOMETHING is the parent. Which
    /// node it is, is the claim worth pinning, and a Section node's label is its heading path
    /// (`crate::graph::build::build_section`), so the labels say whether the hierarchy is the
    /// document's own.
    // Only called from the three graph-hierarchy tests below; gated with them to avoid dead code
    // in a feature-off build.
    #[cfg(feature = "graph")]
    fn index_one_pdf(bytes: &[u8]) -> (Vec<crate::graph::store::Edge>, Vec<(String, String)>) {
        use crate::root::Root;
        let corpus = tempfile::tempdir().unwrap();
        std::fs::write(corpus.path().join("manual.pdf"), bytes).unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = [Root {
            label: String::new(),
            path: corpus.path().into(),
        }];
        index_dir_at(&roots, state.path(), true).unwrap();

        let graph = crate::graph::store::GraphStore::open(state.path()).unwrap();
        let edges = graph.all_edges().unwrap();
        let labels = edges
            .iter()
            .filter(|e| e.edge_type == "PARENT")
            .map(|e| {
                let label = |id: &str| {
                    graph
                        .get_node(id)
                        .unwrap()
                        .map(|n| n.label)
                        .unwrap_or_else(|| format!("<no node {id}>"))
                };
                (label(&e.from), label(&e.to))
            })
            .collect();
        (edges, labels)
    }

    /// The statement of intent for the outline work: before it, `kb index` built nine `PARENT`
    /// edges across a 2349-chunk corpus, because PDFs carried no `location` structure for
    /// `nearest_ancestor` to walk. A document that brought its own bookmark tree now gets one.
    #[test]
    #[cfg(feature = "graph")]
    fn an_outlined_pdf_gets_a_section_hierarchy_in_the_graph() {
        use crate::extract::pdf_outline::fixture::{pdf_with_outline, Mark};
        // "A" on page 1, "A.1" on page 2, so the depth-1 location is itself emitted and can be
        // somebody's parent.
        let bytes = pdf_with_outline(3, &[Mark::at("A", 0).with(vec![Mark::at("A.1", 1)])], &[]);

        let (edges, parents) = index_one_pdf(&bytes);

        assert!(
            edges.iter().any(|e| e.edge_type == "PARENT"),
            "expected a hierarchy: {:?}",
            edges.iter().map(|e| &e.edge_type).collect::<Vec<_>>()
        );
        // Pages 2 and 3 both sit under "A > A.1"; `nearest_ancestor` takes STRICT prefixes only,
        // so both attach to the chapter page rather than to each other.
        assert_eq!(
            parents,
            vec![
                ("A > A.1".to_string(), "A".to_string()),
                ("A > A.1".to_string(), "A".to_string()),
            ],
            "the parent must be the chapter node, not just any node"
        );
    }

    #[test]
    #[cfg(feature = "graph")]
    fn a_pdf_without_an_outline_gets_no_hierarchy() {
        let (edges, parents) = index_one_pdf(&blank_pdf_bytes(3));

        assert!(parents.is_empty(), "no outline, no hierarchy: {parents:?}");
        assert!(
            !edges.is_empty(),
            "the document is still indexed and still has CONTAINS edges"
        );
    }

    /// Spec §4's shallow case, asserted rather than hoped: a chapter whose first subsection starts
    /// on the same page means the depth-1 location is never emitted, so nothing exists for the
    /// deeper pages to attach to and the document gets no hierarchy at all. Shallower than ideal,
    /// never wrong — and the alternative (synthesising a node per prefix) is unavailable, because
    /// Section ids are ordinals.
    #[test]
    #[cfg(feature = "graph")]
    fn a_chapter_sharing_its_page_with_its_first_subsection_attaches_higher() {
        use crate::extract::pdf_outline::fixture::{pdf_with_outline, Mark};
        let bytes = pdf_with_outline(2, &[Mark::at("A", 0).with(vec![Mark::at("A.1", 0)])], &[]);

        let (edges, parents) = index_one_pdf(&bytes);

        assert!(
            parents.is_empty(),
            "the depth-1 location was never emitted, so there is no ancestor: {parents:?}"
        );
        assert!(
            !edges.is_empty(),
            "and the guard against the empty-graph trap: the document IS indexed"
        );
    }

    // Only called from a_pdf_without_an_outline_gets_no_hierarchy; gated with it.
    #[cfg(feature = "graph")]
    fn blank_pdf_bytes(page_count: usize) -> Vec<u8> {
        crate::extract::pdf_outline::fixture::pdf_with_outline(page_count, &[], &[])
    }
}
