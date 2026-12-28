# Embedding glossa in another application

glossa is a binary (`kb`) and a Rust library. This page is about the library: what a host gets when it depends on the crate instead of launching the server, and what it has to do itself.

Everything here is from the crate as it ships. Where a name is given, it is the real one.

## What you depend on

```toml
[dependencies]
glossa = { git = "https://github.com/metalmon/glossa", tag = "v0.5.15", default-features = false }

# NOT OPTIONAL — see below. Copy this verbatim; the rev must match the tag you took above.
[patch.crates-io]
pdf_oxide = { git = "https://github.com/metalmon/pdf_oxide-patched", rev = "83156619902d559dd6fd7e388176ab214ee3322a" }
```

**A git dependency, not a version.** `glossa` is not published to crates.io — the crate holding that name there is somebody else's — so there is no `version = "0.5"` to ask for. Pin something that cannot move: a branch makes `--locked` builds irreproducible, which is the property the offline delivery rests on. A `tag` is fine; `rev = "<the commit the tag names>"` is stricter and is what one host chose, since what the build needs is the commit and a tag is a movable label pointing at it — we have in fact moved one. Note that `git rev-parse v0.5.15` prints the SHA of the annotated tag OBJECT, not of the commit; `git rev-list -1 v0.5.15` prints the commit, and that is the value to put in `rev`.

**`[patch.crates-io]` is the part that bites, and it is the one thing this page cannot do for you.** Cargo applies a `[patch]` section **only from the top-level workspace** that declares it — never from a dependency's manifest. glossa's own manifest carries one, and it does nothing for your build. So without the block above you silently get upstream `pdf_oxide 0.3.78` instead of the patched fork, and lose all three patches. What that costs, each measured on real documents rather than imagined:

- **A `/ToUnicode` `beginbfrange` whose destination array wraps** — which is how any producer writes a long one, 16 values per line — drops every continuation line. The lost codes reach a "Direct Unicode" fallback that emits the raw code AS a character, so the text comes out with the right number of characters and the wrong characters. Two real documents read **0 Cyrillic characters** where a reference extractor reads 24 813 and 15 946.
- **A cyclic `/First` in the outline overflows the stack**, and a stack overflow ABORTS the process rather than unwinding — `catch_unwind` cannot hold it. A crafted or xref-corrupt PDF therefore kills your process, not just the extraction.
- **A document whose every page is a picture of a document returns confidently wrong text.** Such a layer was added over the pictures afterwards by somebody's software; the library's own quality signals pass it (the substituting converter maps every code, just not to the right letter, so nothing reads as garbled). The patch judges that per DOCUMENT, not per page, so a manual that merely draws one page as an image keeps its text.

**One hazard the patch does NOT cover, in either version.** A cyclic NAMED destination — `/Dests << /a << /D (a) >> >>` against an item whose `/Dest` is `(a)` — recurses until the stack dies, because the indirection budget restarts at zero on a name lookup. Same abort, same uncatchable. Upstream 0.3.81 fixes it and the fork has not been re-cut onto 0.3.81 yet. **If you index PDFs you did not author, run extraction in a process you can afford to lose until that lands.**

**`default-features = false` is the point.** The default set is `notebook`, `server`, `graph`, and `server` alone pulls in tokio, axum, tower, rmcp and their trees — a whole async runtime that a host with its own runtime does not want imposed on it. Without `server` there is no `mcp` module and no `kb` binary target; cargo skips the binary rather than failing, which is what makes a library-only build usable.

| feature | what it adds | take it when |
|---|---|---|
| *(none)* | indexing, retrieval, extraction, reading, the freshness service | always |
| `graph` | the reasoning graph's STORE, backed by bundled SQLite | you query the graph; costs a C toolchain at build time |
| `notebook` | `.glossa/notes` annotations | you write notes beside documents |
| `watch` | a filesystem watcher per local root | an edit should reach the index in seconds, not at the interval |
| `server` | the MCP/HTTP server | you want glossa's own server inside your process |

With `graph` off, `graph::store` is replaced by a stub carrying the same types and methods, each answering the emptiest value its return type allows. Nothing stops compiling; queries come back empty.

## The four things a host does

### 1. Index a corpus

```rust
use glossa::index::store;

let stats = store::index_dir(corpus_dir, /* force */ false)?;
println!("{} added, {} unchanged", stats.added, stats.unchanged);
```

State — the tantivy index, the manifest, the directory signature, the lock — goes under `<corpus>/.glossa`. For several roots, or to keep state off the corpus, use `index_dir_at(roots, state_base, force)` with `glossa::root::Root { label, path }`.

**Put `state_base` on local disk.** Its SQLite, its lock file and its mmap'd segments need semantics that SMB and NFS do not give. A network corpus with no explicit state directory puts all of that on the share, silently — pass one.

#### Showing progress

Indexing a large corpus takes minutes, and the plain call returns one `IndexStats` when it is over — so a host could show a spinner and nothing more. The `_with_progress` forms report as they go:

```rust
use glossa::index::progress::{Phase, Progress, Sink};
use std::sync::Arc;

let sink: Sink = Arc::new(|Progress { phase, done, total }| {
    match total {
        Some(n) => ui.set(phase.label(), done, n),   // "indexing", 37, 412
        None    => ui.spin(phase.label()),           // "scanning" — see below
    }
});
let stats = store::index_dir_at_with_progress(roots, state_base, force, &sink)?;
```

`Phase` is `Scanning`, `Indexing`, `Links`, `Notes`, `Committing`, in that order, and `done` restarts at 0 for each. Not every phase occurs in every pass — a pass that finds nothing changed does `Scanning` and stops, and `Notes` exists only with the `notebook` feature — so treat it as "these in this order, some possibly absent", never as five fixed steps. Every phase reports a `done == 0` tick before any work, so a UI can name what is happening before the first unit lands.

**`total` is an `Option`, and `Scanning` is where it is `None`.** The walk is what discovers how many files there are; there is nothing to divide by until it ends. `Committing` has no count either. A `0`-means-unknown sentinel would have been the easier API and the one that silently renders "0/0".

Three things to know before you write the sink:

- **It must not block.** It is called on the thread doing the work, with the index lock held, so a slow sink slows the pass and holds the lock longer. Send to a channel, update an atomic, redraw — do not do I/O of your own, and do not call back into glossa.
- **Attaching a sink silences the pass's own stderr.** Without one, a pass prints a line per file and per phase, which is what `kb index` used to rely on; with one, the library assumes you are rendering and says nothing but errors. That is deliberate — a line per file written underneath a live progress bar corrupts it.
- **A contended pass reports nothing.** If a peer process holds `index.lock`, the call returns `IndexStats { contended: true, .. }` without a single tick, so that "another process is doing this" is distinguishable from "this is taking a while". Check the flag.

`kb index`'s own bar is written against this same sink and has no privileged path into the library, which is the point: if the stream is good enough for the shipped CLI, it is good enough for a host.

### 2. Search

```rust
use glossa::index::{store::DocIndex, worker::{Worker, search_refresh_budget}};
use glossa::retrieve::rerank::{self, Refresher};

let idx = DocIndex::open_or_create(corpus_dir)?;

// A hit whose source changed since it was indexed is refreshed before it is served. The worker is
// what does that; `inline` runs the job on the calling thread and starts no thread of its own,
// which is what a host that does not outlive one query wants. A long-lived host uses
// `Worker::spawn` and keeps it.
let worker = Worker::inline(roots.clone(), state_base.clone());
let refresher = Refresher { worker: &worker, budget: search_refresh_budget() };

let (hits, info) = rerank::retrieve(
    &idx,
    &corpus_dir.join(".glossa"),   // NOT the corpus root — see below
    "query text",
    10,
    None, None, None,              // glob, file type, scope
    &refresher,
)?;
```

`rerank::retrieve` is the entry `kb search`, the MCP `search` tool and the eval harness all share, so all three agree on order. It resolves `[rerank]` from the corpus's config and either reranks the BM25 pool or returns plain BM25, which is the default.

**The second argument is the `.glossa` DIRECTORY, not the corpus root.** The config resolver takes its `.parent()` to find the ontology, so passing the corpus root silently resolves one level too high and you get defaults instead of the corpus's settings, with nothing said about it.

`DocIndex::search(query, limit)` underneath all this is raw BM25: no reranking, no stale-hit refresh. Reach for it only when you want exactly that.

### 3. Read what a hit points at

```rust
use glossa::read;

let text  = read::read_doc_text(&path)?;              // whole document as text
let chunk = read::nth_chunk(&path, ord)?;             // the chunk a hit names
let imgs  = read::extract_images(&path, page, max)?;  // page images, for a PDF
```

### 4. Keep the index current

This is the part most hosts get wrong by writing it themselves, and it is why the service lives in the library rather than on the server.

```rust
use glossa::index::freshness::Freshness;

let svc = Freshness::new(roots.clone(), state_base);
std::thread::spawn(move || svc.run(&stop_flag));
```

**If this process also SERVES reads, hand the service your worker:**

```rust
let worker = Arc::new(Worker::spawn(roots.clone(), state_base.clone()));
let svc = Freshness::new(roots.clone(), state_base).with_worker(worker.clone());
```

Without it the loop takes `index.lock` directly, and a read waiting on a stale document becomes a second contender for that lock in the same process — the loop and the reader fighting each other rather than cooperating. With it, both go through one worker, which holds the lock for both and lets an urgent read cancel a background pass instead of spinning against it. Omit it only where nothing else touches the index.

**The service reports its progress too, and that is where progress actually matters** — the first collection of a newly added folder, where somebody added a network share and is watching a label:

```rust
let svc = Freshness::new(roots.clone(), state_base)
    .with_worker(worker.clone())
    .with_progress(sink.clone());
```

The phases carry different units here, deliberately. `Scanning` counts **directories**: that is what the differential walk iterates, and it is the only denominator that exists before the walk — a file count would require entering every directory, which is the work the number was meant to describe. `Indexing` then counts **documents**, known once the scan has produced the delta. A pass that finds the directory signature unchanged reports no phase at all, and neither does one that loses the index lock to a peer: a UI that showed work starting every time nothing was owed would be worse than one that showed nothing.

One consequence worth planning for: a single directory holding five thousand files is one scan tick, so the scan phase can jump and then sit still. The indexing phase that follows is per document and smooth. If per-document ticks are more than your sink wants, coalesce in the sink — it is a line of arithmetic, and reporting less than the pass knows would be the wrong default here.

`run` is BLOCKING on purpose: the library half has no async runtime, and imposing one on a host would be a worse API than asking for a thread. A host that already owns a loop calls `svc.pass()` instead — one pass, returns its outcome — and interleaves its own work.

**The pass costs a busy core for its duration**, so the service spends a bounded share of wall time: 2 % by default, from which the interval between passes is derived. `with_duty_pct(n)` changes it. An embedder who found our pass intrusive moved it to a low-priority process; the duty share is the knob that exists so that is not necessary.

#### Waking a pass on an edit

Without a watcher, an in-place edit waits for the next scheduled pass — up to an hour on a large corpus, because the interval is derived from what a pass costs. With the `watch` feature:

```rust
let svc = Freshness::new(roots.clone(), state_base);
// Hold the watcher as long as the service runs: dropping it unregisters every watch.
let (_watcher, reports) = glossa::index::watch::start(
    &roots, state_base, svc.event_flag(), &glossa::fs_detect::SysFsDetector,
);
for r in &reports {
    // `watched`, `kind`, and `reason` when it is not watched — log these once at startup.
}
```

An event never runs a pass directly. It pulls the next one earlier, and never earlier than a floor that bounds the duty at 25 % however fast the edits come.

A host decides for itself whether to call `start` at all, so it needs no switch from us — but `kb` ships one (`--no-watch` / `GLOSSA_NO_WATCH` / `[retrieval].watch = false`) because its users cannot rebuild it, and the reason is worth knowing before you register watches in someone else's process: on Linux inotify takes one watch per directory from `fs.inotify.max_user_watches`, a budget shared by the whole user, so a large corpus can starve a neighbour. On Windows it is one handle per root and the question does not arise.

**Local roots only, and the decision is made before `notify` is ever asked.** A network root is never watched at all: notifications are not delivered reliably over SMB or NFS, and partial delivery is worse than none because it looks like it works. `fs_detect` classifies each root first, and only `FsKind::Local` is registered — so there is no half-watched share to reason about, and nothing to measure.

**On Windows that covers both spellings of a share, including the one that does not look like one.** A UNC path (`\server\share\corpus`, verbatim or not) is a share by inspection, no syscall. A drive letter goes to `GetDriveTypeW`: a **mapped network drive** (`Z:` pointing at that same share) answers `DRIVE_REMOTE` and is classified `Network` exactly like the UNC form — which is the case worth knowing, because it is the one a host would otherwise assume is local. `DRIVE_FIXED` and `DRIVE_RAMDISK` are local; removable, CD-ROM and unknown drive types come back `Unknown`, which is also not watched. On Linux the same decision comes from the `statfs` magic. Every root's verdict, and the reason when it is not watched, is in the per-root report `start` returns — log it once at startup rather than deriving it yourself. Those roots keep the scheduled pass, which converges on its own — that is the division the whole design rests on: **correctness is the pass's job; the watcher buys latency.**

### Noticing that the index must be rebuilt

A release that changes EXTRACTION — how a PDF's headings are read, how a docx is walked — bumps
`INDEX_SCHEMA_VERSION`, and the stored text of every already-indexed document is then written by an
older extractor than the one you are running. The migration lives in `index_dir_at*` only. The
freshness pass deliberately refuses to migrate, so a host that keeps a corpus current through
`Freshness` alone upgrades the library and **keeps serving the old bodies, indefinitely, with no
error anywhere**.

Ask before you serve:

```rust
use glossa::index::{manifest::Manifest, store::index_is_stale};

if index_is_stale(&Manifest::load(state_base)) {
    // One full pass, on a thread of your own: this re-extracts the whole corpus.
    store::index_dir_at_with_progress(roots, state_base, /* force */ false, &sink)?;
}
```

**Key it on the manifest, not on your own version string.** `index_is_stale` compares the corpus's
recorded schema against the one this build carries, so it is right whichever way the new library
arrived — your installer, a package manager, somebody replacing a binary by hand. A host doing this
at startup is the "administrator runs `kb index`" step that the server deployment leaves to a person.

`!files.is_empty()` is part of the answer, not an oversight: a corpus nobody has indexed yet reports
a default manifest whose version is below the current one, and without that clause every new corpus
would claim to need a rebuild.

**One failure mode to render rather than log.** The rebuild REFUSES while any corpus root is
unreachable — a rebuild starts from an empty manifest, so a root that cannot be read right now would
have its documents dropped with nothing left to compare against. On a corpus of network shares with
one share down, that means: schema behind, rebuild attempted, rebuild refused, old bodies still
served. The refusal is an `Err` whose message names the roots; `glossa::root::unreadable_roots` is
what it is built from and you can call it yourself to say which folder, to a person, before you
start. Nobody connects "that folder is offline" to "the whole corpus will not be re-extracted" on
their own.

## The corpus set can change under a running host

A root is `glossa::root::Root { label, path }`, and the label is not cosmetic: it is the first
segment of every document key that root owns (`label/relpath`), so it travels into the index, the
graph, the notes mirror and every hit a host renders. Three things follow, and the first is a
BREAKING change in 0.5.15.

**A label must be ONE path segment.** No `/`, no `\`, no `..`, no leading separator — rejected where
a root is parsed (`root::parse_root_arg`) and where one is validated, so a host that was passing
`Root { label: "team/docs".into(), .. }` will now get an `Err` it did not get before. This is not
new strictness for its own sake: `split_doc_key` splits a key at the FIRST separator and compares
that one segment against the configured labels, so a nested label resolved to no root at all. The
empty-mount guard stopped seeing such a root as populated, and the sweep below read its documents as
belonging to a label nobody configured. It was never supported — only unrefused, which is worse.
Check your label strings once; nothing else about them changed.

**Renaming a label costs no reindex.** Change `label` while `path` stays the same, and the next pass
MIGRATES instead of rebuilding: document keys, graph rows, the notes mirror, the directory signature
and the manifest are all rewritten from the old prefix to the new one, and not one file is re-read.
The documents come back out of the index itself, which is sound because the two indexed-only fields
are fed the identical string the stored `body` carries. The pass then reports every document as
`unchanged`, and nothing becomes `ungrounded` — the reasoning layer's grounding moves with its
documents, so `graph doctor --relink` has nothing to do. Interrupting it is safe: a key that has
already moved no longer carries the old prefix, so a re-run finishes exactly the remainder.

What is NOT a rename, and is still reconciled as what it is: pointing an existing label at a
DIFFERENT directory (those documents really are other documents — the new path is indexed and the
old one's documents are dropped); adding a second label to a path that keeps its first; swapping two
labels or splitting one path across two; and the label-free ↔ labeled re-addressing, because a bare
key has no prefix at all and an interrupted migration could not tell a key it had already moved from
one it had not.

**The set itself can be replaced while the service runs.** `Freshness::set_roots(&self, roots)`
swaps the set an embedded host serves without rebuilding the service around it; the next pass
reconciles the change. Removing a root removes its documents on that pass rather than on the call,
and until the pass runs a served reader answers from the set it was opened with. A caller who means
"stop watching but keep the documents" wants something this does not offer.

### Deleting `.glossa/manifest.json` is not a reset

Worth saying plainly, because it looks like one. `Manifest::load` answers a deleted or unparsable
manifest with an empty default, whose schema version is below the current one — so such a pass reads
as a schema migration and used to remove the index directory and re-extract everything that happened
to be mounted. As of 0.5.15 the guards that refuse that no longer ask the lost manifest whether a
root was populated; they ask the index. A pass that meets an empty manifest while the index holds
documents, with a root unreachable or listing nothing, is REFUSED with the root named — the same
`Err` shape as above. With every root healthy it still rebuilds, which is what you asked for.

On the freshness face there is no rebuild (a background pass must not re-extract a corpus
unattended), so a lost manifest there is recovered by walking every root and dropping the documents
the walk did not find. A host that has been treating a manifest delete as "make it reindex" should
use `index_dir*(.., force = true)` instead, which says so.

## What the library does not give you

- **The MCP tool surface.** `search`, `read`, `fd`, `grep`, `glob`, `note` as *tools* — their schemas, dispatch and error contract — live behind `server`. The functions underneath are public; the protocol layer is not yours unless you take `server`.
- **A ready answer.** glossa retrieves and reads. Composing an answer, citing it, and deciding whether it is grounded is the host's job, or `server`'s.
- **Any opinion about your runtime.** No tokio unless you ask for `server`, no threads started behind your back, no global state beyond what the OS gives you.

## Things that will bite

**The index is a directory, not a handle.** Two processes can serve the same corpus; `index.lock` serialises the writers. A reader that opens `DocIndex` once and holds it does not see another process's commit until it reloads — `DocIndex::reload()` does see it, despite two prominent comments in this tree claiming otherwise.

**A pass is not free to interrupt.** It holds the index lock, so a search's urgent refresh cancels it and the walk is re-paid. That is why the event floor leaves room rather than sitting at the edge.

**`GLOSSA_*` environment variables are process-wide.** `GLOSSA_FRESHEN_DUTY_PCT`, `GLOSSA_MIN_RESCAN_MS` and `GLOSSA_FRESHEN_DEADLINE_MS` are read where they are used. A host that prefers explicit configuration calls `with_duty_pct` and friends, which win over the ambient value.

## See also

- [`architecture.md`](architecture.md) — what the pieces are and why
- [`configuration.md`](configuration.md) — every knob, with its config key and environment variable
- [`concepts.md`](concepts.md) — chunks, ords, doc keys, the corpus contract
