# Changelog

All notable changes to glossa are documented here. Release tags ship **`kb`**, **`kbx`**, and — in every artifact that carries a scoring engine, which from 0.5.12 is every row but `none` (cpu, cuda13, rocm, vulkan, DirectML, CoreML) — **`kbi`** (the inference server); `kb-train` and other utilities are built from source.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.5.15] — 2026-12-28

### Added

- **Renaming a corpus root's label no longer costs a reindex.** A label changed in the
  configuration is now recognised as a rename and migrated in place: every document key, every
  graph row, the notes mirror, the directory signature and the manifest are rewritten from the
  old prefix to the new one, and not one file is re-read. The documents come back out of the
  index itself — the two indexed-only fields are fed the identical string the stored `body`
  carries, so the postings rebuilt from it are the ones indexing produced. The pass then reports
  every document as `unchanged`, and nothing becomes `ungrounded`: the reasoning layer's
  grounding moves with its documents, so `kb graph doctor --relink` has nothing to do. The cost
  has NOT been measured end to end: the reasoning is that extraction is the bulk of a reindex
  and a rename skips all of it, which on a 503-document corpus whose reindex takes 41 s should
  leave seconds — an estimate, and the first real rename on a large corpus is what will say.
  Deliberately narrow: pointing an existing label at a DIFFERENT directory is not a rename
  (those documents really are other documents), and neither is the label-free ↔ labeled
  re-addressing between discovery / a positional `PATH` and `--root` — a bare key has no prefix
  at all, so an interrupted migration could not tell a key it had already moved from one it had
  not, while every other rename is restartable exactly because its old prefix stops matching. A
  label must now be a single path segment — no `/`, `\`, `..` or leading separator — rejected
  where labels are born. Two reasons: a label is joined onto real directories, and the rename
  moves the notes mirror named after it; and nothing could ever read a NESTED label back,
  because every consumer splits a key at the first separator and compares one segment against
  the configured labels. Such a label was not supported, only unrefused.

- **The corpus root set can be replaced while the service runs.** `Freshness::set_roots` swaps
  the set an embedded host serves without restarting it; the next pass reconciles the change.
  Removing a root really removes its documents, on that pass rather than on the call.

### Changed

- **Stopping the index worker cancels a running pass.** Batches still finish — a document
  already being written is not abandoned half-indexed.

### Fixed

- **Log timestamps are local time with their offset.** `2026-12-28T16:12:57.672+03:00` rather
  than `2026-12-28T13:12:57.672530Z`. Still RFC 3339, so nothing is lost for whoever correlates
  logs across machines — the offset says exactly which instant it is — but the person reading
  their OWN machine's log no longer subtracts three hours on every line. Milliseconds, because
  nobody read the microseconds. The offset is read ONCE at startup: `time` refuses to determine
  it in a multi-threaded process, so a timer that asked per event would start printing nothing
  the moment the server spawned a worker, and a timestamp that silently disappears is worse than
  one in the wrong zone. If it cannot be read at all the line says `+00:00`, which is visibly
  UTC rather than a local time in the wrong zone.

- **A document whose bytes do not arrive is retried, not written off for ever.** Every extractor
  fails on an empty read, each at its own first structural element — `.doc` reports "not a
  compound file: 0 bytes", `.docx` "Could not find EOCD", `.pdf` "Catalog missing /Pages entry",
  a `.docx` that parses to nothing yields "no chunks" — and none of those errors carries an
  `io::Error`, so they were all classified PERMANENT. The file's current signature was then
  written to the manifest, and every later pass compared signatures, found it unchanged, and
  never opened the file again. For ever, not until the condition cleared: the shapes that
  produce an empty read (a cloud placeholder not yet hydrated, a scanner or DLP filter holding
  the file, a share that answered short) do not change mtime or size when they resolve, because
  the size was reported truthfully all along. Seen in production as four formats failing
  together across one share, with the documents simply absent. A read that yields nothing while
  `stat` reports a size is now treated as a read failure and retried on the next pass — it is a
  contradiction between two observations of one file, and a contradiction must not be recorded
  as a fact about the document. A genuinely empty file is still a permanent skip, and so is a
  real parse failure on a file that does read back, so no corpus pays for this twice.

- **A pass no longer keeps an absolute path per file in memory.** The delta carried a
  `BTreeMap<doc key, PathBuf>` of every file the walk reached; it is a set of keys now, and the
  path is rebuilt where it is needed by `doc_file_in`, which resolves a key's label against the
  roots and is the reconstruction every `read` already goes through — so there is one of them in
  the crate rather than two that can disagree. **It saves no measurable memory at the sizes
  tested**, and the honest record is worth more than the claim it replaces: run back to back
  over the same trees, the two binaries peak at 31 MB against 32 MB on 2,000 files and 46 MB
  against 45 MB on 8,000. The 76/94 MB reading that prompted the change was one sample of each
  taken while the machine was busy, and it did not survive a controlled repeat. The distinction
  the set carries is the part that earns its place: a key the walk REACHED is not a key in the
  manifest, since a carried-forward entry (an empty-mount hold, a transient stat with a prior
  signature) is in the manifest without the walk having seen the file.

- **The walk no longer descends into hidden directories, and no ignore file can make it.** A
  corpus whitelist needs `!*/` so the walk can descend at all, and the `ignore` crate consults
  its own `hidden` option only when no rule matched — so that one line turned every directory
  into a whitelist match and `AppData`, `.cargo` and `.rustup` were walked by a corpus that
  looked like it had opted into nothing of the sort. Indexing a Windows home directory walked
  218,755 directories and spent 153 s on the directory scan alone. The rule now lives in the
  walk itself, shared by all three walks through one predicate so they cannot drift, with the
  ROOT exempt: a root the operator named is consented to even when it is `.config` or a share
  folder an administrator marked hidden, and content that genuinely lives in such a place is
  added as its own root. Measured on one Windows profile over the whitelisted types: 279,675
  files with hidden trees, 22,410 without. The seeded whitelist drops its now-decorative `.git/`
  and `.venv/` lines and gains the share and volume artifacts a Samba or NAS export serves with
  the attribute stripped — including `#recycle`, whose `#` had to be escaped or the line would
  have been a comment.

- **A root label is checked where the LIBRARY accepts roots, not only where the CLI parses
  one.** `parse_root_arg` refused an unusable label and covered the CLI alone, so a host that
  builds `Root { label, path }` as a literal met the new one-path-segment rule not as a refusal
  but as a corpus indexed under keys that resolve to no root — the failure the rule exists to
  prevent. Reported by an embedded host. `set_roots` now refuses the swap and keeps serving the
  previous set, which is the closest thing to "the command does not run" that a function
  returning `()` can do; dropping just the bad root was the alternative and is worse, since the
  next pass would read its documents as a departed label and delete them. Construction only
  logs, loudly: with one root it cannot drop anything without leaving an empty set, and a pass
  over an empty set deletes every document. `glossa::root::unusable_labels` and
  `label_is_path_safe` are public so a host can refuse its own input with its own error.

- **A rebuild queued through the index worker reports its progress.** `Job::Rebuild` called the
  sink-less form, so the longest work the queue carries went dark for a host that had wired its
  progress bar to the queue — reported by one that had. The other two jobs already reported.

- **A lost manifest no longer lets a rebuild destroy an unreachable root's documents.** A
  deleted or unparsable `manifest.json` reads as a SCHEMA MIGRATION — `Manifest::load` answers
  both with a default whose version is 1 against a current 9 — and a migration removes the index
  directory and re-extracts whatever is mounted at that moment. The two guards that exist to
  refuse exactly that, one for a root that cannot be read and one for a root that lists nothing,
  both asked the MANIFEST whether the root used to hold documents. That answer is empty
  precisely because the manifest was lost, so the single state where a rebuild is least intended
  and most destructive was the one that reached both guards switched off. They now read prior
  population from the index itself when the manifest cannot say it, and such a pass is refused
  with the root named. A genuine first pass opens an empty index, answers "nothing", and keeps
  the useful partial first pass it always had.

- **A lost manifest no longer leaves documents in the index with nothing tracking them.**
  `Manifest::load` answers a deleted or unparsable `manifest.json` with an empty default, and
  removal on every scan path is `manifest.files - next.files` — so an empty manifest produced an
  empty removal set, every document already indexed stayed searchable referenced by nothing, and
  a root dropped in the same window kept serving its documents for ever. A pass that meets an
  empty manifest while the index holds documents now walks every root, rebuilds the manifest
  from disk, and drops the documents the walk did not find. Told apart from a genuine first pass
  by the index's own document count, not by the other sidecar: the dirsig is a decent proxy
  until both go together. Deletion is the remedy, so the rules are per-document rather than
  per-pass. A document the walk REACHED but could not read survives, because the decision is
  made against what the walk saw and not against the manifest the pass ends up writing. A root
  that is still configured, still holds documents and listed nothing is HELD, not emptied — the
  shape of a share that went away, and prior population is read off the index because the
  manifest that used to record it is the thing that was lost. Notes are swept only where the
  `notebook` feature fills the note map; a build without it never decides that the agent's notes
  have vanished. And a label no configured root claims is dropped on any complete walk, since
  nothing about it can be unmounted and nothing will ever refresh it.

- **A changed root set is part of the freshness gate.** The manifest now records the identity it
  was built from — `(label, absolute path)` per root — and the directory signature carries a
  hash of it. Before this, the dirsig diff was the only witness that the set had changed, and it
  can be missing or stale: a departed root then produced no removed key at all and its documents
  stayed searchable for ever, while a root that kept its label and changed its path wrote into
  the very keys the old path's documents still occupied.

- **`until_converged()` was discarded whenever a worker was attached.** A freshener built to run
  its walk to completion still submitted the default three-second discovery budget through the
  worker, so the first collection of a large folder stopped short every pass and never finished.

- **`kb index --force` left a corpus permanently empty when a root was unreachable, and the
  index-schema migration did the same unattended.** Both rebuild from an emptied manifest, so a
  root that cannot be read right now contributes nothing and its documents simply cease to exist
  — no diff, no `removed` count. Both now refuse while any root is unreachable, and the
  migration also refuses when a previously-populated root lists no entries at all. The refusal
  crosses the MCP boundary as a typed error carrying the labels, not the paths.

- **A library host got no corpus type whitelist.** The walk honours a whitelist it does not
  create, so a host that never ran `kb index` had none at all. Both locked passes seed it now.
## [0.5.14] — 2026-12-25

### Added

- **The background freshness pass now sees an in-place edit.** A directory's stored signature
  used to be its own mtime, and rewriting a file's contents moves no directory entry — so the
  pass answered "fresh" to such an edit forever, and only reading that document or `kb index
  --force` closed the gap. The signature now also folds the directory's files, carrying exactly
  the fields the delta compares, so a pass alone makes the new text searchable. Measured on a
  Linux tree of 76,743 entries: 215 ms against 70 ms for the directory-only walk, which is the
  cost of the change.

- **A filesystem watcher, behind the new `watch` cargo feature.** An edit under a LOCAL root
  pulls the next freshness pass in instead of waiting out the interval — measured at 1.3 s
  against roughly 50 s on a small corpus. The feature is off by default for a host that builds
  glossa itself, and **on in every Linux and Windows release artifact**; the macOS rows are
  built without it, because the filesystem classifier has no macOS arm and would report a
  plainly local disk as unrecognised. Network roots are never watched: notifications are not
  delivered reliably over SMB or NFS, and partial delivery is worse than none because it looks
  like it works. The startup log names every root, its filesystem kind, and why it is not
  watched when it is not. An event never runs a pass directly; it moves the next one earlier and
  never inside a floor that bounds the duty at 25 % however fast the edits come. Measured: 30
  edits in 61 seconds produced 13 passes, not 30.

- **An indexing pass reports its progress.** `index_dir_with_progress` and
  `index_dir_at_with_progress` take a sink and report `(done, total, phase)` as they run — the
  one thing a host embedding the library asked for that it could not get: the plain calls return
  a single `IndexStats` after the pass is over, so a UI could show a spinner and nothing else.
  Phases are `Scanning`, `Indexing`, `Links`, `Notes`, `Committing`; `total` is `Option` because
  the walk is what discovers how many files there are, and a `0`-means-unknown sentinel renders
  as "0/0". Attaching a sink silences the pass's own per-file stderr, since the caller is now
  drawing. **`kb index` grew a progress bar** as the first consumer of exactly that stream — no
  privileged path into the library.

- **An off switch for the watcher: `kb mcp --no-watch`, `GLOSSA_NO_WATCH`, `[retrieval].watch =
  false`.** Shipping the feature in the release artifacts removed the only way to turn the
  watcher off, and a customer running a signed offline binary cannot rebuild. It is not a
  performance knob — idle, the watcher costs nothing per second, and on Windows it is one handle
  per root at any corpus size. It is for Linux, where inotify takes one watch per directory out
  of a budget the whole user shares. A suppressed watcher says so on startup rather than going
  quiet.

- **`[retrieval].freshen_duty_pct` / `GLOSSA_FRESHEN_DUTY_PCT`** — the share of wall time
  freshness passes may occupy, from which the interval between them is derived. **The default is
  unchanged at 2 %.** The knob exists for the one deployment a watcher can never serve: a corpus
  whose roots are all network shares, where the scan period is the only lever.

- **One indexing worker with two priorities.** A read that needs a document refreshed submits an
  urgent job; the background pass submits a normal one. Both go through the same worker and the
  same index lock.

- **`docs/embedding.md`** — how to depend on the crate instead of launching the server: what a
  host gets, what it must do itself, and the arguments that are easy to pass wrong. `lib.rs`
  gained a crate-level doc, which it had never had.

### Changed

- **An unrecognised filesystem is now `Unknown`, not `Local`.** `kind_from_magic`'s fallthrough
  answered "local disk" for everything absent from its table — 9p, GlusterFS, Lustre, AFS,
  BeeGFS among them. That was harmless for the state-directory warning, which treats both alike,
  and unsafe for the per-root watchability decision built on top of it. Both arms are whitelists
  now; 9p moved to the network side, which also means a state directory on 9p finally draws the
  warning it always should have.

- **The corpus walk states that it does not follow symlinks.** The behaviour is unchanged — it
  was `ignore`'s default — but three things now depend on it, including a watcher that must
  watch exactly what the walk visits, and matching one unwritten default against another is
  matching against nothing.

- **`kbi --cache-dir` no longer defaults into the shared temp directory.** It was
  `<temp>/glossa-inference-cache`, a predictable path under a world-writable directory that any
  other user on the host can pre-create as a symlink or pre-seed — and what lands there is model
  weights, which this process loads and executes. The default is now a per-user location
  (`$XDG_CACHE_HOME/glossa`, `%LOCALAPPDATA%\glossa`, or `$HOME/.cache/glossa`), and when none
  of those can be determined `kbi` refuses to start rather than pick a shared path. Deployments
  that relied on the old default will download once into the new one; pass `--cache-dir` to put
  the models where they belong on that machine. A server pointed at explicit `--nli-model-dir` /
  `--rerank-model-dir` resolves no cache dir at all and is unaffected.

- **The interval between passes is derived in one place.** The server's loop and the library's
  freshness service each carried their own copy of the arithmetic, each with its own duty
  constant and its own tests. The loops stay two by design — the server sequences `generalize`
  after each pass on a faster clock of its own — but two copies of arithmetic that must agree
  will drift, and nothing would notice.

### Fixed

- **A forced rebuild that dies partway through no longer leaves a corpus that reports itself
  fresh and answers nothing.** `--force` emptied the manifest in memory and deleted the index
  directory, recording nothing about having begun — so a pass that failed after the wipe left
  the OLD full manifest beside an empty index, and the next pass matched every signature against
  it, found nothing changed and reported `added: 0`, for ever, with no error anywhere. The
  documents were never deleted; they were unreachable, and nothing said so. The emptied manifest
  is now persisted BEFORE the wipe, so a failure on either side of it ends somewhere correct. A
  schema migration never had this hole, which is what made it easy to miss: it leaves its trace
  in the manifest of a SUCCESSFUL pass and re-migrates after a failure.

- **A log line no longer tears the progress bar.** `tracing` writes to stderr through its own
  writer, so an `info!` fired during a pass landed on top of a live bar. The subscriber's writer
  now routes through the bar's `suspend` when one is published. `kb graph doctor` had the same
  latent defect and is fixed with it.

- **A bare `RUST_LOG` no longer un-quiets the libraries.** The composition that keeps
  `tantivy=warn,pdf_oxide=error` in place was implemented for `[logging].level` and not for the
  environment variable, which went through `try_from_default_env` and replaced the whole
  directive set: `RUST_LOG=info` printed 28 pdf_oxide lines over a single PDF. A value naming
  targets (containing `=`) is still taken verbatim.

- **`fd` and `glob` no longer decompress every chunk's text to answer about names and counts.**
  Both walked the whole index fetching each chunk's complete stored record, body included, for
  two fields. They now answer from the `path` and `file_type` term dictionaries, counting live
  postings per segment rather than `doc_freq`, which still includes what a reindex deleted until
  the segments merge.

- **A peer process's commit now reaches our served reader.** A long-lived reader did not see
  another process's indexing until it reloaded.

- **A corpus first indexed by a freshen pass is no longer recorded at a schema version it was
  never written at**, which left it stale forever.

- **A failed directory-map read no longer wipes the directory signature.** One transient I/O
  error used to settle as "no directories exist", costing a full re-walk and re-extraction of
  the whole corpus on the next pass — on the measured 62,313-directory tree, everything, from
  nothing anyone could see.

- **A transient `stat` failure no longer settles the directory it failed in**, which made the
  file invisible to search until something else in that directory changed.

- **A cancellation cuts the read-retry backoff** instead of being waited out, so shutdown does
  not hold for the retry schedule.

- **The docx content-control warning is retired**, false since rdocx 0.18 and measured before
  and after.

- **An empty vocabulary says so** instead of reporting every term as unknown.

## [0.5.13] — 2026-12-20

Tagged `v0.5.13` with these notes still under *Unreleased*; the heading is restored here.

### Changed

- **`kbi --cache-dir` no longer defaults into the shared temp directory.** It was
  `<temp>/glossa-inference-cache`, a predictable path under a world-writable directory that any
  other user on the host can pre-create as a symlink or pre-seed — and what lands there is model
  weights, which this process loads and executes. The default is now a per-user location
  (`$XDG_CACHE_HOME/glossa`, `%LOCALAPPDATA%\glossa`, or `$HOME/.cache/glossa`), and when none of
  those can be determined `kbi` refuses to start rather than pick a shared path. Deployments that
  relied on the old default will download once into the new one; pass `--cache-dir` to put the
  models where they belong on that machine. A server pointed at explicit `--nli-model-dir` /
  `--rerank-model-dir` resolves no cache dir at all and is unaffected.

### Added

- **`device = "vitisai"` — NLI on the AMD XDNA2 NPU (Ryzen AI), Linux.** Ships in the `rocm`
  archive, which already had the right shape: nothing bundled, `ORT_DYLIB_PATH` pointed at a vendor
  runtime — here AMD's own ONNX Runtime from the Ryzen AI package. One archive, two providers,
  chosen at runtime. New `[verify.nli].vitisai_cache` (env `GLOSSA_VERIFY_NLI_VITISAI_CACHE`) says
  where compiled subgraphs live; `gpu_id` and `gpu_mem_mb` are now **rejected** with this device
  rather than ignored, because it binds the one NPU and exposes no memory cap.
- **The reranker takes `device = "vitisai"` too.** Same provider, same registration path, same cache
  directory (the provider keys its contents by graph signature, so both models coexist there and an
  operator mounts one path): `[rerank] vitisai_cache`, `kbx rerank check --device vitisai`, and the
  `kbi` reranker session. Verified on the NPU through `kbx nli check` first, which is why the
  plumbing is shared rather than copied.
- **`kbx nli check` reports `npu_firmware`** (read from the driver's own sysfs, no vendor tool) and
  prints `ep_active` in the human report, not only in `--json`. For `vitisai`, `ep_active`
  distinguishes "not compiled in" from "failed to register" from "registered" — the generic wording
  rendered the first two as plain CPU, which is indistinguishable from a CPU-only machine. A stale
  NPU firmware is what this buys: on 1.0.0.166 the provider registers, the session builds, the
  command goes to the NPU and never returns, and `dmesg` is silent.


## [0.5.12] — 2026-12-14

Driven by a pilot on Astra Linux SE 1.8.7.65 — an air-gapped machine with an AMD iGPU — where every
assumption about which release row can run, and about what a green check means, was measured on the
target instead of read off a comment.

### Added

- **A `cpu` release row for Linux.** `cuda13` had been doing that job by accident: on a machine with
  no NVIDIA card its provider fails to initialise and ONNX Runtime falls back to the CPU execution
  provider, so it works — but an operator picks an archive named after hardware they do not have, and
  carries 280 MB of CUDA provider to do it. Measured on a GPU-less Astra VM with no CUDA libraries
  installed: deleting the CUDA and TensorRT providers from the unpacked row left `scorer = loaded`,
  `sanity = ran` and `ep_active = cpu` unchanged, and cut it from 470 MB to 190 MB. The new row is
  load-dynamic with no execution provider, keeps the full default feature set (`notebook`, `tls`,
  `http-scorer`, `kbi`), and bundles only `libonnxruntime.so` and its shared-provider stub, taken
  from the same pinned wheel `cuda13` already verifies by digest. Linux had no CPU row before this
  because the self-contained linking strategy cannot be built there at all — ort's bundled archive
  wants glibc 2.38, above the deployment targets.

- **`--json` on `kbx nli check` and `kbx rerank check`.** One object with stable field names
  (`ready`, `verdict`, `engine`, `scorer_loaded`, `model_dir_ok`, `ep_active`, `sanity`,
  `identity_ge_disjoint`; the reranker adds both sanity scores) instead of the human report, because
  an installer on a customer machine has to decide, not read. Note that the exit code is still
  deliberately 0 even for NOT READY — printing the diagnosis IS the result — so read `ready`, never
  `$?`. The human output is untouched.

- **`kbx nli download --burn` / `kbx rerank download --burn`.** The burn engine reads `.safetensors`
  and cannot read ONNX at all, so the ONNX repos were no help to it and the `vulkan` row depended on
  weights nobody could fetch. This fetches `model.safetensors` + tokenizer + config from the `-burn`
  repositories (the upstream weights unchanged). f32 only, so it refuses to combine with the
  `--fp16`/`--int8` precision flags.

- **`extract::sniff(name, bytes)` — one public answer to "what is this file, really".** The rule
  "trust the body over the extension" was settled inside the extractor on a real corpus, where a
  document-management system exported docx files under `.doc` and 114 of 221 were lost until the
  package was read rather than the suffix. That rule had no public door, so an integration was about
  to take `zip` as a dependency and write a second copy of it. It consults the bytes first and the
  name only as a hint, and takes no index, corpus, filesystem or feature flag.

### Changed

- **`kbx nli check` now fails a scorer that loaded and computes the wrong answer.** Its sanity probe
  compares an identical hypothesis against a disjoint one, and that comparison was advisory: a
  `false` printed as a note under a `=> READY` verdict. On an Astra VM whose software Vulkan device
  could not allocate a 350 MB buffer, the wgpu worker thread panicked, the panic never reached the
  main thread, and the report said `scorer = loaded` and `READY` over nonsense numbers. It is a gate
  now — the same rule `kbx rerank check` has always applied to its own inversion guard. A deployment
  that was relying on the old wording sees `not ready: … computing WRONG` where it used to see
  `READY`; that is the point.

- **`ep_active` stops claiming `cpu (no GPU EP configured)` on a burn build.** An execution provider
  is an ONNX Runtime concept; the burn engine has none, and its stub probe was being rendered with
  the ORT wording on a binary whose engine runs on Vulkan. It now says the backend selects its own
  device and points at the `engine` line.

- **The `cuda13` archives no longer carry `libonnxruntime_providers_tensorrt`.** Nothing in glossa
  ever selects the TensorRT execution provider, so the file was weight with no path to being used —
  and on an air-gapped delivery it drags expectations of libnvinfer with it. Both the Linux and the
  Windows row drop it.

- **`kb search` and `kb grep` are clients of their own tools.** Each used to call the retrieval or
  grep internals directly, so the command line silently had none of what the tool adds — notebook
  notes, the pattern pre-check, the line cap, the advisories — and one behaviour change had to be
  written twice. What crosses the seam is now DATA (`SearchAnswer`, `GrepAnswer`), rendered two ways:
  for a terminal, and for a model. The agent-facing wording is reproduced byte-for-byte.

- **`read` streams images out of ZIP containers** instead of buffering the whole archive and
  collecting every media path before extracting one, and **`search` de-duplicates query terms** with
  hash sets rather than repeated scans.

### Fixed

- **`get_source_file` now labels the bytes it delivers, not the extension.** A `.doc` holding an
  OOXML package — the shape that document-management system exports — went out to every client as
  `application/msword`. The mime now comes from `extract::sniff` on the bytes being served.

- **The Windows `cuda13` release row builds again.** It died in the NVIDIA-runtime packaging step
  with `unzip: command not found` (exit 127) after both binaries had already built: the runner image
  no longer carries `unzip`, and nothing pinned it. PowerShell's `Expand-Archive` replaces it, the
  same idiom the ONNX Runtime step above already used.

- **The burn reranker's parity test runs in CI.** It had been gated on an environment variable no
  workflow ever set, so the XLM-R → burn key remap and the published weights were proven by the
  compile and nothing else. The loader does reject a partial weight load, but "loads" and "scores
  correctly" are different claims; CI now stages the weights for both burn models and makes the
  second one.

## [0.5.11] — 2026-12-07

### Fixed

- **`read` with `page_image` now returns the page, not the picture underneath it.** A page whose
  background is one scanned image used to be handed back as that image alone, byte-for-byte, to
  skip a re-encode. On a real scanned order that background was a pale sheet carrying one legible
  line: the stamps, the rules and the page's text layer are all drawn ON TOP of it, and none of
  them were in the picture. An agent asking to look at the page saw a near-blank sheet while a PDF
  viewer showed a complete document. The same shortcut also handed back whatever resolution the
  scan happened to have — 150 DPI on that order, below the 200 DPI the tool documents.

  Every page now goes through the rasterizer, which draws what the page draws, at 200 DPI. A
  single-image scan finer than that is re-encoded rather than passed through, which costs a little
  detail on a 300 DPI scan; nothing measured was passing through at better than 200 DPI, and page
  images still fit inside the MCP frame (JPEG at this DPI is what makes that true — the PNG renders
  that originally motivated the shortcut did not).

- **A binary built without `http-scorer` now says so when a corpus asks for `scorer = "http"`.** It
  used to fall back to AC-only in silence: the feature is off by default, so the HTTP branch
  compiles away, `scorer = "http"` falls through to the `in_process` test, and the gate serves on
  the lexical signal alone while the operator sees a configured remote verifier and a green gate.
  Measured on a deployed binary: twelve probes with the endpoint moved to a dead port returned
  byte-identical scores and decisions, because nothing was ever sent. The line is printed once per
  process, names the endpoint it cannot reach, and says what to rebuild with — matching what the
  neighbouring ONNX-Runtime branch already did and what `docs/configuration.md` promises for the
  reranker's backend key.

### Changed

- **A scanned PDF no longer indexes nonsense as if it were its text.** A document whose every page
  is a picture of a document never had any text in it: whatever text it carries was added over the
  pictures afterwards, by a scanner's own software or a converter. Some of those layers are fine
  and some are unusable, and nothing in a text layer tells you which you have — measured on real
  scanned orders and certificates, pages that render as Cyrillic extracted as fluent Latin, one
  letter substituted for another, with every character wrong and the character count right. Such
  text is indistinguishable from real text to anything downstream: it answers searches with the
  wrong document, and it pollutes the term frequencies, duplicate detection and graph that the
  rest of the corpus depends on.

  glossa now indexes **no text** for those documents, which puts them exactly where they belong —
  in the set of documents that have no text and need recognising. `kb search --empty` lists them.

  **Only whole scans are affected.** A document that merely draws one page as an image — a contents
  page, a signature block, a form — was assembled on a computer, its text was authored, and it is
  untouched. On two real corpora that distinction is the difference between keeping a 185-page
  manual's table of contents and throwing it away.

- **`kb index` no longer drops a file among your documents.** The default type whitelist used to be
  seeded as a `.ignore` at the top of the corpus, which surprised people — reasonably, since
  everything else glossa keeps lives in its own `.glossa` directory. It now goes to
  `<state>/.glossa/ignore`, next to the index, and is still the one editable place that decides
  which file types are read. (With the default co-located state directory that path is inside the
  corpus folder — but inside the `.glossa` directory glossa already owns and already skips, not
  among your files.)

  **Nothing to migrate.** A corpus that already carries its own `.ignore` or `.gitignore` keeps it,
  it still wins where the two disagree, and no second whitelist is written beside the index for it.

  One case gets better rather than merely tidier: a corpus on a read-only share used to fail
  seeding and then be indexed with no whitelist at all, reading every installer and archive in it
  as text. The state directory is writable, so it now gets one.

- **Byte-identical chunks share one slot of the result window.** The same document filed in two
  folders used to answer a query twice with the same words. The better-ranked copy now keeps the
  slot and names the others, and the freed slot goes to the next distinct document — so a window
  of ten shows ten different answers rather than eight. Measured at 22 slots of 277 on a corpus of
  near-identical forms, and 0 of 3949 on a corpus of distinct documents: it does nothing where
  duplicates do not occur.

  Exact identity only, after collapsing whitespace runs: no case folding, no punctuation
  stripping, no similarity. Collapsing near-duplicates was measured and lost badly (FCR 36.0 →
  24.0 at a window of 10) because it threw away adjacent pages and quote-plus-source pairs, which
  are legitimately different places.

  Empty chunks never collapse — a scanned PDF keeps one empty chunk per physical page, and every
  page stays addressable. The dropped paths travel on the hit itself, so anything reading results
  programmatically still sees every place the text lives; `kb search` prints them as a `same text:`
  line, and `--format rg` is unchanged.

### Added

- **A PDF chunk now carries the heading path its own author wrote.** Where a document holds an
  outline — the bookmark tree a producer writes for navigation — each page's chunk gets the
  heading titles above it as its location, the same `Path` structure Markdown and Office chunks
  have always had, instead of the empty label every PDF chunk carried before. On a 33-document
  corpus 11 documents carry an outline and they hold 78% of the pages, so most PDF content gains
  structure while the rest is byte-for-byte unchanged.

  What it buys: the hierarchy reaches the graph. `nearest_ancestor` needs a `location` prefix
  chain to walk, so a PDF-heavy corpus previously built nine `PARENT` edges across 2349 chunks;
  those edges now exist for every covered page. They are `Grounding`, so they carry navigation
  and breadcrumbs without entering the reasoning walk. Scanned pages with no text layer are
  included deliberately — a scanned manual becomes navigable before any OCR exists.

  Nothing is inferred: no font sizes, no numbering rules, no indentation. A document without
  bookmarks stays flat, by decision. Pages before the first bookmark stay pathless rather than
  borrowing the first chapter's title.

  **This reaches an existing index only through `kb index --force`.** There is no schema bump, so
  nothing re-extracts on an ordinary pass; run a forced rebuild per corpus to pick it up.

- **`fd` — find documents and folders by name, type, depth, size or date, in `fd`'s own syntax.**
  A corpus answers "what is in here, and where" with the command a model already knows:
  `kb fd codesys`, `kb fd -e pdf manuals/`, `kb fd -t d -d 1`, `kb fd --changed-within 2weeks`,
  `kb fd -S +10M -l`. The positional is a regex over the NAME with smart case, the second
  positional is a key prefix inside the corpus, and the short format is one doc key per line and
  nothing else, as in `fd` — every column of ours lives under `-l`. (The trailing summary rule
  goes to stdout, as it does for every `kb` verb; notices go to stderr.) Also an MCP tool at
  reader tier, so every profile has it.

  Folders come from `.glossa/dirsig`, the per-directory map the indexer already persists, which is
  why a folder holding no indexed document is still listed — the index's keys cannot see one. A
  file's date and size come from the manifest, a note's from `manifest.notes`, and `-e` reads the
  extension from the NAME rather than the stored type, so RTF saved as `.doc` answers `-e doc`.

  Notebook notes are listed **by default**, marked `(note)` under `-l`, with no flag standing
  between a caller and them. A note is not always an aside about a document: an `ocr.md` note
  carries a scanned document's text layer, and for such a document it is the only readable text
  there is — a corpus view that hid notes would answer "what is in here" while omitting exactly
  the content that matters. To see only the walked files, exclude them by name
  (`-E '*/ocr.md'`).

  What it refuses to do quietly: `-S` says how many folder rows it dropped (no source holds a
  folder's size); a date filter over folders carries the caveat that a folder's date is as of the
  last *settled* index pass; `--max-results` says how many matches it cut; a stale index says so;
  and a pattern, size or date the grammar will not take comes back as a rejected query naming what
  to write instead. Every answer carries an `as-of`, and a relative bound like `1d` is measured
  back from that, not from wall-clock now.

  Deliberately absent, each because the data is not there: no creation-date filter (nothing reads a
  birth time, and a copied corpus would report the copy moment), no `-t l|x|e`, no `--exec`,
  `--exec-batch` or `-0`, no `-a/--absolute-path`, and no `-H/-I/-u` — ignore rules are the
  indexer's, and a file it skipped is not in the corpus.

- `kb index` now records when it wrote the manifest (`written_at`), which is the `as-of` every `fd`
  answer reports. An index written by an older version has none; `fd` then measures dates from now
  and says so.


### Removed

- **The `ls` MCP tool.** It read as a corpus lister and was the notebook's — three different `ls`
  meanings collided in one project (this tool, `kb graph ls`, and the shell's). `fd` now lists
  notes by default, under the same `<document>/<file>` path that `read`, `note` and `del` take, so
  per-document browsing is `fd '' 'doc.pdf/'` and the size and date arrive under `-l`. **Breaking
  for an MCP client that calls `ls` by name**; no prompt or template in this repo did.

  One thing `ls` could do that `fd` cannot: it read the notes DIRECTORY, so it saw a note the
  instant the file existed. `fd` answers from the index and the manifest, so a note written around
  `note()` appears after the next index pass. Notes created through `note()` are indexed on write
  and every MCP call awaits a freshen, so the flow that exists today has no gap — a future writer
  (OCR) must go through `note()` rather than dropping files into `.glossa/notes/`.

### Fixed

- **A note the manifest knew but the index had lost was invisible to `fd`** — a corpus FILE in the
  same state is listed and marked `(not indexed)`, and notes had no such pass. That hid exactly
  the note most likely to fail indexing: a full OCR text layer, which the notebook stores as a
  single chunk. Now listed and marked like any other.
### Changed

- **`reach` no longer walks the heading hierarchy.** `PARENT`/`CHILD` — the structural edges the
  index builder writes from a document's heading path — were treated as *reasoning* relations,
  because `relation_role`'s built-in Grounding list named `CONTAINS`, `MENTIONS`, `CO_OCCURS`,
  `NEXT`, `PREV` and `SIMILAR` but not them. So an undirected `reach` could step up to a parent
  section and back down to every sibling, which is exactly the flooding that role exists to
  prevent. Proven by test: a reach from a section reached its sibling through structure alone,
  with no reasoning edge anywhere.

  Nobody had noticed because a PDF-heavy corpus has **nine** such edges in total — PDFs get no
  heading structure today, so there was nothing to walk. The defect was latent and would have gone
  live the moment PDFs gained a real hierarchy. `SIMILAR` was added to the same treatment after the
  fact for the same reason; the list grows one edge type per discovered flood and is not a
  considered taxonomy.

  A corpus that genuinely reasons over its hierarchy can still declare `[relations.PARENT] role =
  "chaining"` — an explicit declaration beats the built-in list, and that is now covered by a test.

- A `--root` label containing `:` is now rejected when it is parsed. The per-directory map keys a
  labelled root's directories `c:{label}:{rel}`, so a colon in the label made that key ambiguous.

### Added

- **A `server` build feature, so glossa links as a library without the MCP/HTTP half.** Everything
  that exists to run `kb mcp`/`kb serve` — the `mcp` module, `conn_cap`, `http_metrics`,
  `logreload`, `sdnotify`, `service`, `service_cli`, `session_idle`, `tz_export` — now sits behind
  `server`, together with the dependencies only they use (rmcp, tokio, axum, the tower layers, futures). It
  is ON by default, because the default build is `kb`; off, what remains is indexing, retrieval and
  the graph with no async runtime at all. `tls` and `e2e` imply it, and the `kb` binary target
  carries `required-features = ["server"]`, so `--no-default-features` builds the library and Cargo
  skips the binary instead of failing. The ten shared tool argument structs moved from `mcp` to
  `tools::args` to make that split possible — the tool registry derives every non-MCP surface's
  schema from them, so `tools` used to depend on the server it feeds.

- **A `search` that finds nothing now says whether the reasoning graph has a matching node.** Zero
  hits is an answer, but it used to be the end of the road: the agent had searched the text and
  learned nothing about the graph beside it. When a glossary lookup on the same query resolves to
  nodes that share a real word with it, the empty reply names them and the tool to continue with.

### Changed

- **A scanned page with no text layer now serves its document's OCR text instead of only reporting
  the emptiness.** A scan indexes with no text by design, so every page stays addressable, and its
  text lives in the notebook as `<doc>/ocr.md` — which nothing in the read path used to connect to
  the page a reader had landed on. The substitution is labelled and capped rather than silent: the
  reply says the text comes from the note and covers the WHOLE document (an OCR layer is one piece,
  not this page), cuts at 8000 characters, and names the note for the rest. The "no extractable
  text" marker stays in the body, so a `--vision` server still offers the rendered page.

- **`--no-graph` now hides every tool that can only answer from the graph.** `get_ontology`,
  `graph_stats` and — in a `constraint` build — `graph_build` and `constraint_solve` were
  registered with no graph gate, so they survived the flag: the first described the type system of
  a graph the agent could not query, the other three opened the graph store the flag was supposed
  to close. **Breaking for a client that called any of those four under `--no-graph`.** The
  notebook writes (`note`, `del`) still survive it — they are gated separately.

- **A `grep` reply names its chunk once per block instead of prefixing every line.** The old shape
  repeated `path#ord` on every hit and context line; measured on one real reply, 2268 of 3398
  characters — 66.7% — were that repeated prefix. Hits are now grouped under a `path#ord` heading
  with `: ` for a match and `- ` for context, runs of blank context lines collapse to one, and the
  heading is the citation to copy. `-c`/`count` output is unchanged.

### Fixed

- **`reach`'s own documented default call answers again.** Discovery with `relation` omitted — "walk
  every chaining relation" — collected no targets at all, because the collector kept only hops
  whose relation had been named explicitly. So the call the tool description leads with returned
  "no reachable targets" on a graph whose nodes `glossary` was printing and whose edges `neighbors`
  and `sql` both listed.

- **One chat can no longer starve the next over a shared MCP connection.** The anti-loop's memory of
  what the reader had already seen was unbounded and carried no caller identity, and a connection
  is pooled per agent, not per conversation — so a long session could leave a later one refused on
  results it had never seen. The novelty window is now bounded to the last 8 calls, while the
  exhaustion gate keeps its own cumulative footprint, which is what that gate actually measures.

- **Advice now carries the condition under which it holds.** `grep` offered `fixed:true` on any
  zero-hit pattern, including one full of regex syntax, where taking it searches for the
  metacharacters themselves (a 4b did exactly that: `R750|Dell|PowerEdge` with `fixed:true`, a
  pattern that cannot match); such a pattern is now warned off it instead. A zero-hit pattern
  containing `.*` or `.+` is told that `.` stops at the end of a line and to pass `multiline`. And
  the hint to re-read a page as an image is added only by the layer that knows the server was
  started with image delivery and that the caller did not already ask for it.

- **`kb index --force`'s help no longer promises to rebuild a DF sidecar.** There is no
  `.glossa/df` any more — term counts are read live off the index's term dictionary — so the help
  described a file whose absence then read as a defect.

## [0.5.10] — 2026-11-30

### Fixed

- **Over half a corpus could be skipped because its file names lied about the format.** A
  document-management system that exports modern Word files under the old `.doc` extension cost a
  real 221-file corpus **114 documents**: dispatch is by extension, so each went to the legacy
  OLE2/CFB reader, which refused it on the magic signature (`invalid CFB header: bad magic
  signature`) and recorded a permanent skip. Every one of the 114 was in fact a ZIP carrying
  `[Content_Types].xml` and `word/document.xml`; not one was a real `.doc`. For the three legacy
  extensions (`doc`, `xls`, `ppt`) the format now comes from the BYTES, and which OOXML format comes
  from the package's own part names, so a `.doc` holding a workbook reads as a workbook. A legacy
  extension holding a ZIP that is not an OOXML package keeps its own format, so the original error
  still names the real problem; modern extensions are never re-routed; and `file_type` stays the
  extension the file has on disk, so `--type doc` still finds what you see in the folder.
- **Non-Latin text written as HTML numeric character references was indexed as the escapes.** The
  `htm`/`html` extractor decoded six named entities and left everything else verbatim, so
  `&#x041C;` entered the index as those nine ASCII characters and a search for the word it spells
  could not match a document that plainly contains it. One real corpus writes every non-Latin letter
  of some pages this way — **19 195 references across 85 documents**, concentrated in HEADINGS — and
  because the Latin text and digits survived, those documents answered some searches and looked
  healthy. Nothing downstream compensated: `read`'s output carried the escapes too. Both spellings
  (`&#1052;` and `&#x041C;`) now decode; a malformed reference, a surrogate, an out-of-range code
  point or a control character other than tab/newline/CR is still left verbatim, because inventing
  a character the source did not have is the worse failure.
- **A PDF page whose text decoded to glyph numbers is no longer indexed as text.** When a decoder
  cannot resolve a character code and emits the raw value as a code point, the page arrives with the
  right NUMBER of characters and the wrong characters — measured on two real documents at 24 849 and
  15 946 characters, matching a reference extractor exactly, with none of them in the document's own
  script. Such a page is unfindable by its own words and pollutes corpus-wide term counts, so it is
  now indexed empty (keeping its page position) with one warning per file naming how many pages went
  dark. A page is refused only when more than 80% of its LETTERS sit in U+0100–U+02FF and it has at
  least 64 of them: no script writes words there, while real Latin scripts that use those diacritics
  keep most letters in ASCII.
- **`pdf_oxide`'s `/ToUnicode` parser dropped every continuation line of a multi-line `bfrange`
  array**, which is how any producer writes a long one — 16 values per line. The lost codes then
  reached its invented-character fallback. Patched via `[patch.crates-io]` until the fix is released
  upstream (`yfedoseev/pdf_oxide#3345`).
- **`kb index .` warned about a nested corpus that did not exist, with an empty path.**
  `Path::new(".").parent()` is `Some("")`, and `"".join(".glossa")` resolves against the current
  directory — the corpus itself — so the corpus was reported as its own ancestor and the empty path
  printed as nothing. A relative root is now resolved against the working directory with `.`
  components removed, at all three resolution sites; a corpus genuinely inside another corpus still
  warns and now names the real ancestor.
- **The file walk had no defined order.** `WalkBuilder` yields `read_dir` order, which on some
  filesystems depends on the order files were created, so two checkouts of the same tree could
  enumerate a directory differently. The walk now sorts by file name, which also makes a run's
  output comparable between runs. Ordinals are unaffected — they are assigned per document, never
  across the walk.

### Changed

- **The `nli-burn-*` rows no longer compile a PyTorch reader.** `burn-store` was taken with its
  default features, which build a `.pt` (pickle + zip) reader for a format this project never
  opens — the weights load through `SafetensorsStore` only. Not a build-time win (`zip` compiles
  anyway for the DOCX path), but a parser that serves nothing should not be in the binary.

- **A `kb graph doctor --prune-*` that every guard refused exited 0.** `--prune-ungrounded`,
  `--prune-dangling` and `--prune-stale` each have a mass-wipe guard that can refuse the bucket
  (an ontology mismatch, a relinkable set, etc.) by flipping that flag back off and printing a
  stderr note. When that left nothing to prune, the command still exited success — a scheduled
  cleanup could silently stop deleting anything forever, and nothing but a note no cron job,
  systemd timer or CI step reads would say so. `kb graph doctor` now exits non-zero, naming which
  bucket(s) were refused and why, when every bucket the caller requested was refused this way.
  A partial refusal — at least one requested bucket actually pruned — still exits 0, as does
  `--prune-incomplete`, which has no guard. `--force` bypasses the guards entirely and is
  unaffected.

- **`kbx eval` measured a tool the default-launched server does not serve.** `get_source_file` is
  gated off by default in production (`--source-file` must be passed), but eval's nine
  `ToolContext` construction sites hardcoded `no_source_file: false`, so every measured run saw a
  tool a default deployment withholds. Eval now matches the production default
  (`no_source_file: true`) and all nine sites are consolidated behind one shared constructor
  (`reader_tool_context` in `eval/src/backend/openai.rs`) so a future `ToolContext` field can't
  drift across call sites the same way again. **The TensorZero manifest
  (`eval/tensorzero/config/tensorzero.toml`) is a known residual** — its generated
  `answer_hotpot`/`answer_hotpot_noverify` tool lists still include `get_source_file` and need
  `just tools` to regenerate.

- **The graph/ontology and MCP documentation told agents to do impossible things.** Two audits
  checked ~170 assertions in `docs/graph-and-ontology.md`, `docs/ontology-presets.md`,
  `docs/graph-lifecycle.md`, `docs/graph-reasoning-directions.md`, `docs/concepts.md`, `docs/mcp.md`,
  `docs/connect-to-agents.md`, `docs/integrations/zeroclaw.md`,
  `docs/agent-workspace-contract.md` and the commented blocks of all 26 `templates/ontologies/*.toml`
  against the source; 32 were wrong. These documents are read by agents, and the worst class is an
  instruction an agent will follow, fail at, and then report as a defect in the product. Corrected
  by class:

  - **Instructions that could not succeed.** A node id shown as a readable slug when ids are an
    eight-hex-digit hash and cannot be constructed from a label; a `kb graph path` command that does
    not exist (`kb graph reach --from … --to … --no-bridge` replaced it); three entity types and two
    relations in the support example that the ontology rejects (`Parameter`/`Product`/`Module`,
    `Symptom --RESOLVED_BY--> Resolution`, and a `SETS` relation that exists nowhere in the tree); a
    reader-profile walkthrough recommending `related`, which is editor-tier and absent from a
    reader's tool list; `glossary`'s mandatory `query` argument presented as an optional refinement.
  - **Grounding described with the wrong mechanism.** The write-time gate is on a node's
    `source_path`, not on a `MENTIONS` edge — the edge is *derived* from the path — so an agent that
    prepared a `MENTIONS` and omitted the path had its node silently dropped and concluded grounding
    was broken. The call is also per-item, not atomic: a partial batch is the common outcome and
    resending the whole thing duplicates what landed.
  - **A substrate promised richer than the one indexing builds.** Three docs advertised a structural
    layer with terms, `MENTIONS` and `CO_OCCURS`. Indexing writes exactly `Document`/`Section` plus
    `CONTAINS`/`NEXT`/`PREV`/`PARENT`/`CHILD`/`REFERENCES` — the last three undocumented anywhere.
    Each doc now states what is and is not built, and says plainly that a new corpus's graph is all
    file names and headings until a reasoning layer exists, and that `graph dump` (a semantic-layer
    export) is empty until then. That gap was the root of "the graph looks broken".
  - **Flags and surfaces that do not behave as described.** `--no-graph` is not "search + read
    only": nine tools survive it, the notebook *writes* among them, `graph_stats` carries no graph
    gate and still answers, and it silently removes `purge` from `full`. `-N`/`--noimage` is not a
    no-op but a veto over `--vision`, bound to `GLOSSA_NO_IMAGE` and hidden from `--help`. `verify`
    needs *both* threshold buckets. The default profile — `editor`, the write-capable one — was
    stated nowhere. `graph_doctor` has no `relink` argument, so the repair workflow the lifecycle doc
    is built around is terminal-only. The agent's prune set is four buckets, not three.
  - **A result format that never appears.** Three sites told agents to look for `[#n]` in search
    results. The real line is `path#n · heading · snippet`, and that leading token is the citation the
    tool description tells them to copy verbatim.
  - **Stale guidance repeated 26 times.** Every preset's `[retrieval]` block still said `search`
    defaults to 50 for the agent and 100 for `kb search`; the two were unified at 50 in v0.5.3.
    `docs/graph-reasoning-directions.md` was written around the retired `kb-train enrich` binary and
    now names today's `kbx build` + `kbx reason`.
  - **Six shipped presets cannot be reasoned.** `access-governance`, `audit`, `data-privacy`,
    `decision-log`, `okr` and `vendor` ground the subject of their spine, so `kbx reason` and
    `kbx distil` refuse to run on them. The lifecycle walkthrough presented `kbx reason` as
    universal, and nothing told a user following it that the preset, not their command, was the
    cause. Now stated in both docs and in a header comment in each of those six preset files.
  - **Notes in search, stated in full.** `docs/agent-workspace-contract.md` said living under
    `.glossa` means the agent "can never index its own notes as documents". The corpus walker half is
    true, but notes go into the same tantivy index by a separate path as chunks tagged
    `file_type = "note"` and do appear in `search` — measured, above the real document. Both halves
    are now stated, with the `note` label in the result line and `search_filtered`'s `file_type`
    filter for callers who want them out. The behaviour is intended and unchanged.
  - **One paragraph documented to the model a field the code hides from it.** `raw: true` is
    deliberately unadvertised — a reader that could set it would escape the retrieval anti-loop — so
    that paragraph is now addressed to host integrators, and distinguished from `get_source_file`'s
    unrelated, advertised `raw`.

  Also: `kb graph doctor --help` described `--force` as overriding the dangling prune alone; it
  overrides the guards on every `--prune-*` bucket. Documentation and comments only — no behaviour
  changed.

- **Every install script and install doc asked GitHub for an archive that does not exist.** Release
  assets are named `glossa-{version}-{target}-{engine}`, but all three installers
  (`deploy/windows/install-service.ps1`, `deploy/macos/install-service.sh`,
  `deploy/ansible/roles/glossa/tasks/main.yml`) built the name without the `{engine}` part, so every
  documented provisioning path ended in a 404 — nobody could install the product from a release.
  `docs/install.md` and `docs/deploy/service.md` printed the same suffix-less names.

  The engine is **not cosmetic**: it is the execution provider the GPU paths are built against, and
  it decides what has to be installed on the target host already (`cuda13` a CUDA 13 + cuDNN 9
  runtime, `directml` a DX12 GPU stack, `coreml` Apple's, `rocm` AMD's, `vulkan` a Vulkan driver,
  `none` nothing at all). Hard-coding one would have turned a download failure into a *runtime*
  failure that surfaces later and reads like a product bug. So each installer now takes an engine
  parameter — `-Engine` (PowerShell), `--engine` (macOS), `glossa_engine` (Ansible) — defaulting to
  **`none`**, the only value with no external runtime dependency and therefore the only safe default
  for an unattended install. Each documents, where the choice is made, what the engine needs on the
  machine.

  Not every engine exists for every target (`directml` is Windows-only, `coreml` Apple-only, `rocm`
  Linux-only, and `x86_64-apple-darwin` publishes **only** `none`), so the pair is validated
  **before the download**: a wrong combination now fails naming the engines published for that
  target instead of as a bare HTTP 404. `cuda13-nvidia-runtime` is deliberately not selectable — it
  is a companion archive of NVIDIA libraries containing no `kb` binary.

  Also: `deploy/ansible/group_vars/all.yml` still pinned `glossa_version: "0.2.7"`, and
  `docs/install.md` hard-coded `0.5.2` while meaning "the current release".

- **The flagship `kb mcp service install` example in `docs/deploy/service.md` could not be
  copy-pasted.** Two of its lines ended in a `#` comment where a line continuation belonged, so the
  shell ended the command early and then tried to run `--source-file` as a program. The flags are
  now continued properly and the annotations moved below the command.

- **An edge whose node the same `graph_upsert` batch dropped is no longer bound to a neighbour.**
  A batch carrying a node that was dropped (grounding, a bad `source_path`, an unparseable
  validity bound) still wrote that node's edges, and the orphaned endpoint label went through the
  deliberate fuzzy-morphology fallback — which matched an *unrelated* node on one shared token and
  grounded the edge there (measured: `{"from": "Replace the cable", "edge_type": "MENTIONS"}`
  written as `[Cause] "Faulty cable" -MENTIONS-> manual.md#4`). In a graph an agent reads as
  facts, that is a false reasoning step that reads exactly like a true one, and nothing in the
  response said the edge had gone elsewhere. Such an edge is now **refused**, with a reason naming
  the label, the edge's document, and that its node was dropped — losing one edge the author asked
  for is better than writing one they did not.

  **The morphology fallback itself is unchanged** for what it exists for: an endpoint written in a
  different grammatical form than the node carries still resolves to that node.

### Changed

- **The `.glossa/df` sidecar is no longer written; `kb index --force`/a schema migration no
  longer prints its `writing DF sidecar: … tokens over … chunks...` / `DF sidecar written (…
  tokens)` lines.** The answer-grounding gate already reads its rarity counts live off the index
  (the `gate_terms` field, shipped earlier this cycle) rather than that once-built, incrementally-
  stale aggregate; eval's three remaining direct readers (`kbx eval calibrate`, `kbx bench extract`)
  now go through the same live path too, so a calibration and production score the same thing.
  Existing `.glossa/df` files on disk are harmless leftovers and may be deleted — nothing reads
  them anymore.

- **A fuzzy (morphological) endpoint resolution is now reported.** An upsert that could not match
  an endpoint label exactly, and rebound it to the closest morphological neighbour, lists each
  rebinding under `Resolved by MORPHOLOGY, not an exact label — VERIFY each is the node you meant`
  (also `UpsertOutcome.rebound`), naming the endpoint and the node it bound to. Previously a caller
  could not distinguish an exact match from an inferred one — which is why the mis-binding above
  was silent. The list is capped per call (10) with a trailing count, so a large batch cannot turn
  a per-edge inference into an unbounded wall of warnings. `docs/graph-and-ontology.md` said only
  "upsert resolves labels to ids", which reads as exact; it now states that resolution is
  morphological, that it can bind a different label, and that a dropped endpoint refuses.

- **A failed `search`, `grep` or `glob` now reports as a tool error too.** The file-backed half of
  this shipped first (below); the three retrieval tools still flattened their failure into the
  reply body — `search error: …`, `grep error: …`, `glob error: …` came back with
  `isError: false`, which is the same defect: an agent cannot tell a broken index from an answer.
  An index that cannot be opened or searched, and a chunk walk that fails under `grep`/`glob`, now
  set `isError`. **The message text is unchanged.**

  **An empty result is still an answer, not an error** — zero `search` hits, zero `grep` matches,
  no document matching a `glob` mask. An agent that searches for something absent has learned
  something true about the corpus.

  So is a pattern the engines refuse: a `grep` regex that will not compile still answers with
  "set `fixed:true` or simplify to one or two distinctive words", and a malformed `glob` still
  answers with the glob syntax. Both name something the agent can change about its next call, so
  `grep` and `glob` now check the query's own compiles *before* the index walk — previously a bad
  regex and a broken store came back as the same flat error. Erroring on a fixable pattern is what
  makes a small model loop instead of rewriting it.

  One classifier now draws the line for all four text tools (`tools::tool_failure`), and
  `docs/mcp.md`'s "Failures vs non-applicable" enumerates both sides; it had claimed this of
  `search` before the code did.

- **A file-backed tool failure now reports as a tool error, not as content.** `read(page_image:
  true)` and `get_source_file` used to answer an unreachable or unrenderable file with an ordinary
  content string (`page_image: failed to render <path>#<n>`, `source file for <path> is not
  readable on disk …`). An agent cannot tell that apart from an answer, and a weak reader relays
  the note to the user as if it were one. Both now set `isError` on the response. An index read
  that fails (a tantivy search or range lookup returning an error) is classified the same way.

  **The message text is unchanged**, so a client matching on it still matches. What changed is the
  `isError` flag on responses that previously said `false`.

  A `page_image` failure carries the chunk's text alongside the error: the body comes from the
  index, not from the file that would not render, so the agent still gets what it asked to read
  and knows the image did not come. `get_source_file` has no fallback — the file *is* its output —
  so it errors with the note alone.

  What deliberately stays successful content, because each case tells the agent how to ask again
  and succeed: `page_image` on a non-PDF or a graph node (the tool does not apply), an out-of-range
  chunk number (it clamps), a mangled path (did-you-mean hints), a reasoning node passed to
  `get_source_file`, and an over-cap file that wants a specific page. A corpus started without
  `--source-file` continues to signal "not applicable" by withholding the tool entirely.

## [0.5.9] — 2026-11-11

### Added

- **RTF is a supported document type, and a `.doc` that is really RTF is no longer lost.** The
  reported failure: a producer saves RTF under Word's old `.doc` extension, the reader that owns
  `.doc` refuses it on the magic bytes, and the document is recorded as a permanent skip that no
  later incremental pass retries. RTF now has its own reader, and when the extractor that owns an
  extension declines a file whose bytes start with `{\rtf`, the RTF reader is tried instead.
  "Declines" covers both doors: an error, and the worse one — parsed successfully into zero chunks,
  which produces no error at all and enters the manifest as indexed-and-empty.

  RTF is chunked at the same grade as docx and ODF, through the same chunker, so it carries a
  heading path and its tables arrive as tables. Code pages come from the file itself (`\ansicpg`,
  per-font `\fcharset`, `\'hh` byte escapes, `\uN` with its ASCII substitute dropped), so a
  document in a legacy encoding reads correctly instead of as mojibake. Heading level comes from
  the stylesheet's `\outlinelevel`, which is language-independent, with the English style name as a
  fallback; a producer that localises its style names *and* omits the outline level yields
  paragraphs rather than guessed headings, and direct formatting is never promoted on a hunch.
  `\pict`, headers, footers and footnotes are skipped. Table cells carry the same budget as ODF:
  nothing in the format bounds how many a file may emit.

  Verified end to end on a CI-built binary over real producer output, not only fixtures — a Word
  sample, a 754 KB court decision with eight outline levels, and a cp1251 document with 2 649 byte
  escapes all came back as chunks with their text intact and their tables as GFM tables. A file
  named `.rtf` that is not RTF, and an RTF carrying no text, are both refused by name and reason
  rather than indexed empty.

  **Two things to do after upgrading.** `.rtf` joins the seeded whitelist, but an existing
  `.ignore` is never rewritten — add `!*.rtf` to a corpus seeded before this release (a `.doc`
  carrying RTF needs nothing, since `.doc` was always whitelisted). And a file already recorded as
  a permanent skip carries its signature in the manifest, so an incremental pass treats it as
  unchanged: the documents this fixes come back with `kb index --force`.

## [0.5.8] — 2026-11-11

### Fixed

- **A file whose extension is UPPERCASE is indexed.** `.ignore` is a seeded whitelist
  (`*` then `!*.pdf`, `!*.docx`, …) and the walker matched it case-sensitively, so `REPORT.PDF` was
  invisible — not skipped with a reason, simply never seen. Found on a working corpus where four
  certificates had never been in any index. The three walkers (full pass, scoped rescan, delta scan)
  now share one ignore configuration, which is the whole fix: configuring only the full pass makes it
  worse, because the delta scan then reads the newly-indexed file as *removed* and deletes it again
  on the next freshen.
- **A full-coverage pass rebuilds everything it is supposed to.** An index-schema migration rebuilt
  the document bodies but left the DF sidecar and the auto-derived graph edges as they were, so a
  corpus that migrated carried a grounding table and a structural graph built by an older extractor
  — silently, since nothing in the output distinguishes a stale sidecar from a fresh one. Both are
  now rebuilt by the same condition that rebuilds the bodies.
- **`kb search` and the MCP `search` tool rank the same pool.** The CLI reranked a pool derived from
  limit 100 and the MCP tool one derived from 50, so the same query against the same index could put
  different documents on top depending on which door it came through. Both now resolve the depth
  through one function with one default.
- **`kb mcp service install` writes a systemd unit without `--windows-service` in it.** The flag is
  how an SCM-launched process attaches to the Windows service control handler; in a unit it reads as
  nonsense and costs something real, because that code path tells the server not to install signal
  handlers — so an installed unit silently lost SIGHUP (log-level reload, TLS certificate reload,
  forced freshen). The two SCM flags are now added at install time on Windows only. `kbi service
  install` had the same defect.

### Changed

- **`kb index --force` no longer spends its time pairing sections.** Nearly all of a full reindex
  went to the graph generalization pass that `--force` runs after indexing, and inside it to a
  double loop over every pair of nodes that has an edge — one `Section` per chunk on a document
  corpus. Measured on a generated 37 000-chunk corpus: the pass took 289 s to emit 20 SIMILAR edges
  between sections, the same edge type retrieval already de-weights because a SIMILAR flood drowns
  the reasoning edges. Both SIMILAR arms now pair reasoning nodes only (the ontology's `structural`
  types were already excluded from one of them), and candidates come from shared neighbours rather
  than from every pair. That corpus's full reindex went **294 s → 43 s** (126 → 858 chunks/s) and
  the pass itself 289 s → 1.0 s; on a corpus with a real reasoning graph the pass went 12.7 s → 3.1 s
  while emitting the same 9 151 edges and 91 communities. Existing corpora keep the
  section-to-section edges they already derived until the next `kb index --force`, which clears the
  auto-derived layer before rebuilding it.
- **`kb index` says which finalize phase it is in.** A `--force` pass over a large corpus goes quiet
  for minutes after the last file; it now brackets cross-document reference resolution, the tantivy
  commit and the DF sidecar write on stderr, so the pause is attributable. The scoped freshen path
  stays silent — it is short by construction, and a running server would log two lines per cycle.

### Added

- **`kbx bench extract` — indexing and read-path measurement.** One row per corpus per run into
  `docs/benchmarks.md`: wall time, per-file p50/p95, the finalize tail broken into named phases,
  chunk throughput, the index-schema versions the run crossed, read latency, and a load probe that
  says how busy the machine was (a row taken under contention is a different experiment). Generates a
  deterministic corpus with a size ladder and a Zipf vocabulary knob for the cases a real corpus
  cannot cover.

## [0.5.7] — 2026-11-04

### Fixed

- **A corpus root that cannot be read no longer loses its documents from the index.** Found end to
  end against an SMB-hosted corpus: a service whose logon account could not reach the share erased
  every document of that root from the index and the manifest — silently. No metric moved, no exit
  code, nothing an operator sees in the log; `/ready` still answered `ready` and
  `glossa_index_warm` stayed `1`, while search over the network half of the corpus returned
  nothing. The empty-mount guard was gated on "the root directory is still physically present",
  which reads as the right test and is not: it answers *false* for every stat failure, so the guard
  switched itself off in exactly the situation it was written for. Dropping a whole root now
  requires positive evidence that the files are gone — the root reads back as a present, empty
  directory — and anything else holds the index and logs the reason. Holding a genuinely deleted
  root costs a stale index until `kb index --force`; dropping an unreachable one costs the corpus.
- **A full rebuild refuses while any root is unreadable.** `--force` starts from an empty manifest,
  which is what disarms the guard, so it now stops before touching the index and names the roots it
  could not read. The check lives in the indexing path rather than the CLI, because `kb index
  --force` is not the only way in: the MCP `index` tool takes `force=true` from a client, and the
  index-schema migration runs by itself on the first pass after an upgrade. The migration also
  refuses when a previously-populated root comes back empty but readable — `--force` is the operator
  saying they meant it, a migration never asked to empty anything. A manifest with nothing in it is
  exempt, so a first pass still indexes the roots it can reach and names the ones it cannot.
- **Refusals that cross the MCP boundary no longer carry server paths.** The error named absolute
  root paths and the OS's reason for refusing them, which can name an account or a host. It now
  carries labels; the detail goes to the log.
- **`kb mcp service install` accepts a `--config` role file as the whole corpus specification.** It
  demanded `--root` on top, which meant stating the corpus twice in two places that drift — and
  roots that drift re-key every document. The file is now read at install time and must name at
  least one root, rather than leaving the service to fall back on discovery from whatever directory
  the service manager started it in.
- **`kb mcp service start` no longer blames elevation for a start the service manager refused.** It
  answered "run elevated (Administrator)" from an already-elevated console; the real cause was the
  service's logon account having no access to the image. Opening a handle and launching a process
  both fail with `ERROR_ACCESS_DENIED` and mean different things. The message now names the likely
  cause and `sc.exe qc`; `1069` (logon rejected — the password is stored at install time and does
  not follow a password change) and `1053` (started but never signalled) get their own lines.
- **`.ignore` is seeded under every corpus root, not just the primary one.** On a multi-root corpus
  every other root — typically the big shared one — was walking without the default type whitelist.
  A root that cannot be written says so once instead of looking like a root that already had one.
- **`[logging] level = "info"` no longer un-quiets the noisy library targets.** `EnvFilter`
  replaces the whole directive set, so a bare level turned the indexer library's per-segment
  chatter back on and buried `kb index`'s own output under it.

### Added

- **`kb mcp service install` mirrors `kb mcp` one-for-one.** `--source-file`, `--no-graph`,
  `--trace`, `--session-idle-secs` and `--insecure` were missing, and the tool-surface switches have
  no deployment-config form to fall back on — so `get_source_file` could not be enabled for a
  service by any route at all, and the operator just got "unexpected argument". `--transport` is
  accepted too: `stdio` installs a service with no client or stdin under the SCM/systemd, and
  `install` says so before doing it. `--auth-token` is accepted and then **refused** with the reason
  and the route that works: honouring a token value means writing it into a command line every local
  account can read, for the life of the service — `--auth-token-file` bakes only the path.

## [0.5.6] — 2026-10-15

### Added

- **TLS on every released `kb`.** The feature existed but no release ever built it: the shipped
  binaries had no `--tls-cert` at all, so a `kb` serving a corpus straight on a host could only
  speak plaintext and the only https answer was a reverse proxy it does not have. Every row of the
  release matrix now builds `kb` with `tls`; a from-source `cargo build` is unchanged and still
  plaintext by default.
- **`--tls-cert` / `--tls-key` / `--tls-client-ca` on `kb mcp service install`.** `mcp serve` took
  them, `service install` did not, so an installer had to reach into the service's registry
  `Environment` value (or a systemd drop-in) to hand the certificate paths over — the same detour
  the token needed before 0.5.5. Only the paths are baked into the service command line, exactly
  like `--auth-token-file`; the key stays in its file.

## [0.5.5] — 2026-10-07

### Added

- **`--auth-token-file <path>` on `kb mcp` and `kb mcp service install`.** `mcp serve` could take a
  bearer token, `service install` could not, so installing an authenticated service meant wiring the
  token in by hand — and both obvious ways leak it. A command line is public (`ps` shows it to any
  local user, and a systemd unit is world-readable through `systemctl cat`), and the config file is
  closed off on purpose. Now the path is what gets baked into the service and the file carries the
  secret: `kb` refuses a file that is not a regular file, is readable by group or other, or is owned
  by anyone but this user or root, and refuses an empty one rather than silently serving open.
  `--auth-token` and `GLOSSA_MCP_TOKEN` are unchanged; the file wins when both are set.
- **The NVIDIA runtime the `cuda13` build needs, as its own release asset.** The `cuda13` archive
  carries ONNX Runtime but, by licensing, not NVIDIA's libraries — so it only ran where CUDA 13 and
  cuDNN 9 were already installed, which is not something an air-gapped site can arrange. The new
  `glossa-<version>-x86_64-unknown-linux-gnu-cuda13-nvidia-runtime.tar.gz` holds exactly the five
  the provider links against (`libcudart`, `libcublas`, `libcublasLt`, `libcurand`, `libcudnn`),
  fetched from NVIDIA's redistributables with their manifest digests verified. `libcuda.so.1` is
  not among them: it ships with the driver and is tied to it.

### Fixed

- **The published Linux binaries carry a glibc floor of 2.35 again.** 0.5.4 was tagged three hours
  before the runner fix landed, so its Linux assets were built on Ubuntu 24.04 and demand
  `GLIBC_2.39` — which Astra Linux 1.8 and Debian 12 do not have. This release is cut after it.

## [0.5.4] — 2026-10-05

> **Upgrading from 0.5.3: reindex once, and do not compare retrieval numbers across this release.**
> `INDEX_SCHEMA_VERSION` goes 3 → 5 here, so the first `kb index` after the upgrade rebuilds the
> index from the corpus. That is the whole migration — nothing else to run, and the graph is
> untouched. Two separate changes re-baseline retrieval measurements (rank fusion in `kbx eval`, and
> the text the reranker scores), so a before/after comparison across 0.5.3 → 0.5.4 is not
> meaningful. If you use the downloadable reranker models, re-fetch them (see Fixed).

### Added

- **Two normalized readings on every `search` hit.** `rel_bm25` — the hit's BM25 score as a fraction
  of the best in its list (relative, always present) — and `rel_rerank` — `sigmoid(logit)`, the
  reranker's probability, present when a logit-emitting reranker scored the list (in-process, TEI,
  `kbi`, vLLM, llama.cpp; vLLM is now asked for raw logits with `use_activation: false`). `cohere`
  and `jina` keep ordering but carry no `rel_rerank`. The native `score` is unchanged; the fields are
  additive in the search trace and in the `RankedHit` retrieval returns; the agent's reply and the `kb search` output are unchanged. A reranker returning a non-finite score now fails open instead
  of reaching the sort.
- **GPU release artifacts for Linux, and a vendor-independent GPU engine on both Linux and
  Windows.** Release builds went from eight archives to twelve. New: `linux-gnu-cuda13` (the GPU
  libraries bundled and pinned by digest, as the Windows one already was), `linux-gnu-rocm`, and
  `vulkan` on Linux **and** Windows. The Vulkan rows are the pure-Rust burn engine rather than ONNX
  Runtime, so they need only a graphics driver — no CUDA, no cuDNN, no ROCm, nothing bundled — which
  makes them the practical answer on AMD, where Microsoft publishes no ROCm build of ONNX Runtime at
  all. The ROCm archive is consequently the binary alone: the operator supplies a ROCm-enabled ONNX
  Runtime through `ORT_DYLIB_PATH`, and a note inside the archive says so.
- **`[features] nli-burn-vulkan` on the `glossa` crate.** `nli-burn` is engine code without a
  backend, mirroring how the ORT features separate code from linking strategy, so a `kb` built with
  it alone did not compile. This is the feature a `kb` build names to get the Vulkan backend.
- **`kbi` is built for every engine, not only the ONNX Runtime GPU ones.** The inference server now
  ships in eight of the twelve archives — everything except the four `none` rows, which have no
  engine to serve. It used to exist only where one of four execution-provider features was enabled,
  so a Vulkan or CPU build produced a stub that printed "needs an ORT engine feature" and exited.
  Underneath: the server holds `glossa_nli::Nli`/`Reranker`, type aliases that resolve to whichever
  engine the build compiled (the two engines are mutually exclusive, so no dynamic dispatch is
  needed), and the ~20 `cfg` sites that spelled out a four-name feature list now gate on one
  `engine` marker — which is how the burn engine came to be missing from that list in the first
  place. The burn reranker gained `rerank_with_budget`, and both burn handles gained a per-handle
  batch-budget override, so a measured budget reaches the engine instead of being dropped when
  another handle loaded the same model directory first.

### Changed

- **Extractor upgrade: `office_oxide` 0.1.8 → 0.1.11, `pdf_oxide` 0.3.77 → 0.3.78.** This changes
  extracted text, so **`INDEX_SCHEMA_VERSION` 4 → 5: existing indexes rebuild on the next
  `kb index`** — a file's signature is its mtime and size, so an extractor upgrade alone would never
  re-read it, and a stale index would keep serving the old text. The visible gain is on legacy
  Office: a `.doc` now yields tables at all (their structure was silently dropped, while `.docx`
  emitted tables from the same call), document metadata is read instead of coming back empty, and
  embedded pictures in `.doc`/`.xls`/`.ppt` include formats that used to be skipped. On the PDF
  side, rendering gained a 16-megapixel output budget — nothing in a PDF bounds page size times
  scale, so a huge page is now scaled to fit rather than exhausting memory — and five aborts on
  valid files became catchable errors instead of killing the process.
  **`office_oxide` is pinned at `<0.1.12` on purpose:** 0.1.12 added a field to a public IR struct
  that `pdf_oxide` builds with an exhaustive literal, so the two cannot be in one dependency tree
  until `pdf_oxide` default-fills it. That also holds `.xlsb` support, which arrived in 0.1.12.

- **`kbx eval` fuses `ranked_sources` by best rank, not by raw score across queries.** BM25 values
  from different searches are not comparable (and a reranked hit's score is a logit), so a path now
  takes the best position it reached in any single `search`. **Retrieval@k numbers from before this
  change are not comparable with numbers after it.**
- **The reranker now scores a chunk's provenance along with its text.** The cross-encoder used to
  receive the chunk body alone, so a page-per-chunk PDF arrived as bare prose with no hint of which
  document it came from. The passage is now `<folder> / <folder> / <file stem>`, then
  ` > <location>` when the chunker recorded one (a heading breadcrumb for Markdown and Office, a row
  range for CSV, and so on), a blank line, then the body verbatim. Measured over a 175-question set:
  +2.3pp whole-chain coverage and +4.6pp any-of at a window of 10, 5 cases gained against 1 lost,
  with the gain largest on multi-hop questions. **Rerank order changes, so retrieval@k numbers from
  before this change are not comparable with numbers after it.** Nothing is reindexed and no stored
  text changes — `read`, snippets and offsets still resolve to the verbatim body. Requires
  `[rerank].enabled`; deployments with reranking off are unaffected.
- **`kbx rerank check` reads the corpus, like every sibling command already did.** It took
  `--model-dir` and had no way to see a corpus at all, so an operator had to copy the model dir,
  device, GPU id, memory cap, batch budget and thread count out of `ontology.toml` by hand — and a
  forgotten `--batch-tokens` probed a session shape production never builds, which the flag's own
  help text admitted. It now resolves `[rerank]` exactly as `kbx nli check` and `kbx rerank fit`
  do, with every flag as an override, and a corpus configured for a remote scorer is probed
  remotely without `--endpoint`. `--timeout-ms` and `--backend` became real options rather than
  clap defaults, because a hardcoded default is indistinguishable from an explicit value and the
  corpus setting lost either way.
- **`kbx nli check` / `kbx nli fit` take the same deployment overrides the `rerank` pair does.**
  `--model-dir`, `--device`, `--gpu-id`, `--gpu-mem-mb`, `--batch-tokens`, `--intra-threads` on
  `check` (plus `--entail-index` and the remote `--endpoint` / `--timeout-ms` / `--api-key`), and
  `--model-dir` / `--device` / `--gpu-id` / `--gpu-mem-mb` on `fit`. Fixing only the `rerank` side
  would have left the pair mismatched in the other direction: `nli check` still could not probe a
  model directory no corpus points at, which is exactly what you want right after downloading one.
  Overrides fold into the resolved config in one place, so no command can read a flag and forget it.

- **Model downloads show progress.** `kbx nli download` / `kbx rerank download` fetch hundreds of
  megabytes through one `io::copy` and printed nothing until they finished, which on a slow link is
  indistinguishable from a hang. They now drive the toolkit's canonical progress bar, in bytes, with
  a rate; `--no-progress` suppresses it, as on `build`/`train`/`reason`/`distil`, and it is already
  suppressed when stderr is not a terminal. A server's own auto-download is therefore quiet under a
  service manager and visible in the foreground.
- **`kbx nli fit` / `kbx rerank fit` work on the Vulkan engine.** Both refused unless one of four
  ONNX Runtime execution providers was compiled in, so a pure-Rust Vulkan build — a GPU build — got
  the "no GPU execution provider" refusal meant for CPU-only builds. The refusal now keys on GPU
  capability rather than on ORT, and still refuses a CPU fit, which is a known answer and a thermal
  hazard. The burn engine gained `entail_with_budget` and `rerank_with_budget` so the measured path
  is the serving path there too.

- **Release archives name their engine.** Three rows shipped as `…-ort` while being three different
  engines — DirectML on Windows, CoreML on macOS, plain CPU on Linux. They are now `…-directml`,
  `…-coreml` and `…-cpu`. The engine is the one thing an operator has to choose, so the filename
  says it. Scripts that hardcoded `-ort` need updating.

### Fixed

- **The published reranker models were batch-1-only and are republished.** Between 2026-09-28 and
  2026-10-02 all three variants (fp32 / fp16 / int8) on the model hub carried an ONNX export whose
  two shared reshape vectors hard-coded a batch of one, so scoring any pool of two or more passages
  failed with a broadcast error — and because reranking fails open, affected deployments silently
  served plain BM25 while reporting a configured reranker. The exports were rebuilt from clean
  sources with a narrow patch (only the two shared dynamic dimensions replaced with literals) and
  verified at batch 2 on CPU, CUDA and DirectML. **If you downloaded a model in that window, fetch
  it again** (`kbx rerank download`); a `kbx rerank check` that passes at batch 2 is the test. No
  `kb`/`kbx` code was involved, so a rebuild alone does not fix it.

- **Markdown chunks keep their heading line.** `chunk_markdown` moved every heading into `location` and dropped it from the chunk body, so a query naming a section could not match the section and `read` did not show what the file shows; Office chunks had always kept theirs. The heading line now stays in the body of the section it opens. Chunk boundaries are unchanged — a run of headings with nothing between them rides with the body that follows, as the old chunker's `location` already implied — so every `path#N` locator keeps its meaning. `INDEX_SCHEMA_VERSION` 3 → 4: existing indexes rebuild on the next `kb index`.
- **`kbx dataset dedup` and `merge` deleted dataset fields they did not understand.** Both rewrite
  the whole file through one serializer whose case struct models nine fields, so every other key a
  dataset carried was gone after a command asked only to remove duplicates — reported with
  `distilled_query` and a per-case `abstention` flag vanishing from a real dataset. The module even
  promised fidelity, but only for "every field the parser understands", which is a different and
  much smaller set than what a file actually holds. A case now keeps unmodelled keys verbatim and
  writes them back unchanged, and the read path goes straight to that struct instead of through the
  eval pipeline's `Question`, which had already discarded them. The shared parser still runs, so a
  file the pipeline would reject still fails here rather than later.

- **The dataset schema's docs promised a value its validator rejects.** Three field docstrings
  described `hop_type` as `lexical|multihop|mixed`, while `kbx dataset validate` accepts only
  `""`, `lexical` or `multihop` — so a dataset written from the documentation failed validation on
  a value nothing in the code implements (no counter, no bucket, no report slice). The docs now
  state what the validator enforces; `mixed` is not added, because a third class with no consumer
  would pass validation and then vanish into the "(untyped)" bucket. Reported by agents working
  from the docstrings.
- **`needs_graph` was documented as `yes|no|maybe` and never validated.** A typo passed validation
  and then disappeared into the report's `(unset)` bucket, so a by-type slice silently lost the
  case. It is checked now, the same way `hop_type` is, and the validator's doc comment is the
  single authority both the template and the field docs point at.
- **The `dataset.toml` template listed three fields out of nine.** `kbx init` shipped 273 bytes of
  prose mentioning `answer`, `aliases` and `tags`, with no example block — so the load-bearing
  fields (`id`, `question`, `answerable`, `source`, `hop_type`, `needs_graph`) had to be discovered
  by trial. The template now carries one commented-out `[[case]]` with every field the parser
  reads, the exact value sets the validator enforces, and the two distinctions that actually cost
  people time: `source` is an AND of required evidence while `aliases` is the alternatives field,
  and `answerable = false` excludes a case from scoring rather than counting it as a miss.

- **`mode = "nli"` without calibration ran plain AC and reported itself configured.** The gate
  consulted NLI only when BOTH per-bucket thresholds were set, and thresholds come from
  `kbx eval calibrate`, which needs a graded run. So a corpus that had never been calibrated — any
  new deployment — loaded the model, never called it, and gated on lexical grounding alone while
  `[verify] mode` said otherwise. Uncalibrated NLI modes now fall back to conservative default
  thresholds (`P(entailment)` 0.90 single, 0.95 multi) so the configured mode actually engages.
  They are a prior, not a measurement, and they are deliberately strict — our own evaluation on
  real reader answers put a 0.2B encoder at AUC ~0.66, with the zero-wrong-served operating point
  deep in the entailment tail, and multi-hop separation near chance, which is why the multi default
  is the stricter one and why a multi-hop corpus should still calibrate. Nothing is silent about
  it: `kbx nli check` prints the thresholds and labels them `DEFAULT, not calibrated`, the gate
  warns once per process, and an explicitly configured threshold is never overwritten.

- **A corpus on a network share indexed nothing, and said it succeeded.** Two defects, both on the
  path a pilot deployment takes. Windows canonicalizes a UNC root to `\\?\UNC\server\share\dir`,
  and the engine stripped only the four-character `\\?\` prefix — leaving `UNC\server\share\dir`, a
  **relative** path whose first component is a directory named "UNC". Every document path built
  from it pointed nowhere. Reproduced on the shipped 0.5.4 binary against a real share: the walk
  error named `UNC\localhost\…` verbatim, and `kb index` then printed `added: 0` and exited 0, so a
  mis-resolved share was indistinguishable from an empty corpus. The prefix handling now covers
  both forms, and **an unreadable corpus ROOT is an error rather than a skip** — a single
  unreadable file deeper in the tree stays a skip, as before. The error names the share case
  explicitly, including that a service runs as its own account and may not see a mapped drive.
  Covered by unit tests for both path forms and the root-failure path, plus an opt-in end-to-end
  spec (`GLOSSA_TEST_SHARE_ROOT`) that indexes, searches and reads a share-hosted corpus with state
  on local disk and proves the share is never written to.

## [0.5.3] — 2026-10-01

### Added

- **`fit`: measure the batch budget instead of guessing it.** `kbx rerank fit` / `kbx nli fit`, and `kbi fit` / `kbi --fit`, sweep doubling batch sizes on the device that will actually run them and recommend one. The value is not derivable: on one card, one row per batch → eight measured 7.8× on DirectML and 1.22× on CUDA, and both throughput curves are non-monotonic. The sweep settles first (a cold device is ~3× slower than one under sustained load, so an unsettled sweep reports its own ordering as a gradient), and the rule picks the **smallest** size within a tolerance of the best, because an ORT arena never returns a batch's peak — 3% more speed for twice the resident VRAM is a bad trade made silently. The report prints the recommendation **and** the other engine's configured budget, since two engines on one device cost the sum, and says "batching does not pay here" when the gain is small instead of recommending a number anyway. `fit` prints; the new `kbx rerank set --batch-tokens N` / `kbx nli set --batch-tokens N` writes. `kbi --fit` measures at startup, after the socket binds and while `/health` is still 503, and serves at what it found — writing nothing to disk. A fit refuses, naming the reason, on a remote scorer (the batching is that server's) and on a GPU provider that did not really bind (loading is fail-open, so that session is on CPU). `kbx rerank check` / `kbx nli check` now print the current budget and point at `fit`, which is how the option is discoverable without the default taking ~300 MB per engine unasked.
- **`[retrieval].search_limit`** (env `GLOSSA_SEARCH_LIMIT`): how many hits a `search` that names no `limit` returns — the depth the reader sees, previously a hardcoded per-entry-point number with no way to configure it. An explicit `limit` still wins, and a corpus that sets nothing keeps today's numbers (50 for the agent tool, 100 for `kb search`). `kbx eval fcr` measures at the same depth, so the harness and production stay in step without anyone passing a flag.
- **`kb mcp service` config parity.** `kb mcp service install` accepts the same global `--config` / `--root` / `--state-dir` as a direct `kb mcp`, plus `--vision` / `--dedup`, and bakes them into the service command — so a service is configured exactly like a foreground run.
- **Multi-backend remote reranker.** `[rerank] scorer = "http"` now interoperates with any of TEI, vLLM, llama.cpp, or our own `kbi` via a new `backend` key (`"tei" | "vllm" | "llamacpp" | "kbi" | "jina" | "cohere"`, default `"kbi"`). You name the server you run; the client sends the right wire shape (TEI `{texts}`+bare array vs Jina/Cohere `{documents}`+`{results}`) and tolerantly parses either response, so operators don't have to know which server speaks which protocol. A `model` key carries the served-model name for backends that need it (vLLM). An unknown backend name fails open to plain BM25 rather than mis-sending. `kbx rerank check --endpoint` gains `--backend` / `--model`. Env `GLOSSA_RERANK_HTTP_BACKEND` / `_MODEL`. (NLI grounding stays TEI/`kbi`-only.)

### Changed

- **BREAKING — CLI restructure.** The inference-server binary is renamed **`inference-server` → `kbi`**, and it now serves by default (bare `kbi <flags>`; the `serve` subcommand is gone), with `kbi service …` for install/management. The `kb` service command moves **`kb service` → `kb mcp service`** (the service is specifically the MCP service). Migration for an already-installed inference-server service: uninstall it, redeploy `~/bin` (`kbi` replaces `inference-server`), and reinstall via `kbi service install`.
- **`kbx eval fcr --k` defaults to the production retrieval depth** (the agent `search` tool's default limit) instead of a hardcoded 20, and the report names where the depth came from. It also warns when `--k >= [rerank].pool_size`, where reranking can only reorder the returned set and therefore cannot move FCR at all.
- **`GLOSSA_NLI_BATCH_TOKENS` is now read once per session, not per call.** It used to be consulted on every rerank, which looked live but was not: the session underneath had already been built, and the batch budget is part of what defines it. Changing the variable now takes effect on restart. The value an unconfigured deployment gets is unchanged.

### Fixed

- **A reranker that dies at run time no longer reports success.** `rerank_hits` swallowed every scorer error into a silent fall-back to BM25 order while `RerankInfo.reranked` was set unconditionally, so a build whose cross-encoder cannot execute served plain BM25 and told the trace it had reranked. The fall-back stays (serving must not fail on a dead scorer), but it now carries the cause: stderr names it, the `search` trace records `applied: false` plus the reason, and `kbx eval fcr` reports the run as a rerank FAILURE rather than as "no rerank configured" — the two used to be indistinguishable in a measurement.

## [0.5.2] — 2026-09-30

### Added

- **Remote inference server (`inference-server`).** A standalone HTTP server that loads the NLI + reranker cross-encoders once and serves them over the TEI/Jina protocol (`/rerank`, `/predict`, `/health`, `/ready`, `/info`, `/metrics`), so a GPU-less host can offload scoring to one shared VRAM copy. One session per model (request parallelism comes from batching, not N sessions); bearer-auth + a non-loopback interlock; a 429 overload guard; TLS/mTLS with hot-reloading certs (a TLS bind satisfies the interlock); CORS, a request timeout (408), and a `Host` allow-list (403); model auto-download. Default bind `127.0.0.1:8071`. Shipped in the GPU-execution-provider release artifacts (cuda13 / DirectML / CoreML).
- **`scorer = "http"` for `[verify.nli]` and `[rerank]`.** New `endpoint` / `timeout_ms` / `api_key` config keys (and `GLOSSA_*_HTTP_*` env) point the in-process gate/reranker at a remote `inference-server`; `kbx nli check --endpoint` and `kbx rerank check --endpoint` probe it.
- **`kb service` and `inference-server service`.** Cross-platform `install | uninstall | start | stop | status` — Windows via the SCM programmatically, Linux via a generated systemd unit — replacing hand-run `sc.exe` / unit files. `kb service install` is streamable-http by construction (no `--transport` flag); run several corpora from one binary with distinct `--service-name` + `--bind`. Needs elevation (a clear "run elevated" message otherwise).

### Changed

- **BREAKING — device flags/keys renamed, no back-compat.** The ONNX Runtime "execution provider" surface is now plain device terms everywhere: CLI `--ep` (a list) → `--device` (a single value with automatic CPU fallback), `--ep-device` → `--gpu-id`, `--ep-mem-limit-mb` → `--gpu-mem-mb`; ontology keys `execution_providers` → `device`, `ep_device` → `gpu_id`, `ep_mem_limit_mb` → `gpu_mem_mb`; env `GLOSSA_*_EP_DEVICE` / `_EP_MEM_LIMIT_MB` → `_GPU_ID` / `_GPU_MEM_MB` (and the provider list → `_DEVICE`). The old names are no longer accepted — update `ontology.toml` by hand (e.g. `device = "cuda"` in `[verify.nli]` / `[rerank]`).

## [0.5.1] — 2026-09-29

### Added

- **`kbx rerank download` / `set`.** The `kbx rerank` group reaches parity with `kbx nli`: `download` fetches the cross-encoder ONNX + tokenizer into a local dir, and `set` writes `[rerank]` (`model_dir`, `scorer`, optional `pool_size` / `execution_providers` / `ep_device` / `ep_mem_limit_mb`) into the corpus `ontology.toml`, preserving every other table and comment — so the full `download` → `set` → `check` flow needs no hand-edited TOML.
- **Precision-variant model downloads.** Both `kbx nli download` and `kbx rerank download` take `--fp16` / `--int8` (mutually exclusive) and fall back to a baked default repo when `--repo` is omitted; the chosen variant is saved locally as the canonical `model.onnx` (fp32 also brings `model.onnx.data`). `--repo` / `--file` still override for third-party models. The two published model repos now carry three precision variants each (`model.onnx` fp32, `model.fp16.onnx`, `model.int8.onnx`), validated so ordering is preserved on every probe pair and each variant tracks fp32.

### Changed

- **Consistent `download` default.** With neither `--fp16` nor `--int8`, both download commands fetch fp32 (`model.onnx`); the engines' model resolution is unchanged.

## [0.5.0] — 2026-09-24

### Added

- **Model-free answer-grounding gate (`verify`).** A verifier checks whether an answer's claims are actually supported by the cited evidence and can gate a low-support answer into an abstention. Configured per corpus via `[verify]` in `ontology.toml` (`mode = "ac" | "nli" | "combined"`), with the SAME verdict applied at serve time (MCP) and in eval/train — serving/eval parity.
- **NLI support-verifier with GPU engines.** The `nli` verifier runs on an ONNX Runtime backend with selectable GPU execution providers, or on a pure-Rust burn + Vulkan/SPIR-V engine that needs no ONNX Runtime at all. `kbx nli check` validates an exported model directory (accepts an fp16-only `model.fp16.onnx`); `kb --version` reports the active NLI engine.
- **Run-free calibration.** `kbx eval calibrate --from-dataset` derives verifier thresholds from the dataset alone (a bootstrap prior) with AUROC reliability gating and negative denoising — no full eval run required.
- **Coverage abstention / quote-or-decline.** The reader can decline when retrieval does not cover the question instead of guessing, and a served answer is checked by the `verify` grounding gate first. On the training/eval side, a dataset abstention model (answerable vs unanswerable, with reclassification), a `safety_first` abstention policy, and an FP/FN scoring matrix reward a correct decline and penalize a confident wrong answer.
- **GEPA training checkpoint/resume.** `kbx train` writes a crash-resumable checkpoint after pool-init and each accepted iteration; `--resume` / `--force` control it, over a three-phase progress bar (baseline · search · final-val). Adds K-sample rollout averaging (`[tuning] gepa_rollout_samples`), a dialogue-aware judge, intrinsic majority voting over judge verdicts (default 5), a `--lab` override for cross-model runs, and `--vision` so a prompt trains under the same image modality it will be served.
- **`kbx dataset` command group.** `stat` / `merge` / `validate` / `dedup` / `sample`, an answer-reachability metric, and gate-marking (answerable/unanswerable) with legacy-tag reset.
- **Graph doctor `--relink`.** Repoints a reasoning node's dead `MENTIONS` edge onto the live structural node a renamed/relabeled document now lives at (backup + repoint), rather than pruning recoverable nodes; mutually exclusive with `--prune-*`.
- **Retrieval engine knobs.** Deterministic Louvain communities; a dual-seed geomean bridge mode (`[retrieval].bridge` / `GLOSSA_PPR_BRIDGE`, default off); and a spine-weight tier that boosts Chaining-role edges in PPR (`[retrieval].spine_weight`, default no-op). The graph transition store is now an out-of-core memory-mapped CSR with forward-push local PPR, bounding the working set on large graphs.
- **Reasoning-scope controls.** `kbx build` / `distil` `--exclude` / `--only` and a `[tuning] reasoning_only` allowlist keep reference/generic documents out of graph mining; `graph prune --source` (with `--dry-run`) cleans a type grounded in one document.
- **Per-endpoint headers.** `[[<stage>.endpoint]] headers` with `${{session}}` substitution, resolved per call inside the transport.
- **Canonical CLI output.** Every `kb` / `kbx` subcommand ends with a single summary block (via `cli_fmt`); banners, hints, and advisories go to stderr; the shared progress bar shows an ETA; and `kbx --version` reports the engine version (parity with `kb`).

### Changed

- **Chunk identity is an ordinal (`path#ord`).** Chunks are addressed by sequence position, not a page label; `read` / `search` round-trip `path#N` between the CLI and MCP; the deprecated `p.N` page label is gone from all output. Bumps `INDEX_SCHEMA_VERSION` — reindex on upgrade.
- **Unified retrieval dedup.** The MCP server and the eval/train reader share one dedup response with an opt-in raw bypass, gated by `--dedup` (default off, `config::DEDUP`), so eval and train optimize under the same retrieval feedback a default-config server actually serves. `--dedup` is a bare on-switch (present ⇒ on).
- **Vision feeds every image per turn.** The answering and extraction paths feed all images a `read` returns (dropping the earlier 4-image cap); `--vision` maps symmetrically across MCP, eval, and train (`ToolContext.no_image`).
- **Lock-free graph reads in the MCP server.** A shared `ArcSwap<GraphHandle>` serves reads without locking and swaps on freshen so a live daemon serves fresh results, production-hardened for a Linux daemon over a network-folder corpus.

### Fixed

- **Prune and backward-reasoning data-safety guards.** `kb graph doctor` now refuses a whole-layer mass delete on an ontology mismatch across the `ungrounded` / `stale` / `dangling` buckets (not just `dangling`), and refuses any destructive prune when `.glossa/ontology.toml` is present but unparseable (CLI `--force` overrides; the MCP server never mass-prunes). `kbx reason` and `distil --densify` now fail loud — or warn on a partial ontology — when no grounded terminal is a Chaining sink, instead of silently synthesizing nothing.
- **Context-overflow retry converges.** Reactive client-side middle-out truncation (then drop-oldest-round) on a 400 context-length rejection; the eval reader honors `[tuning] max_rounds` (was hardcoded).
- **Honest CLI counts and round-trips.** Summary counts appear once (bottom block only); `search` output keeps the full path prefix so it round-trips to `kb read`; `read(path, n)` is treated as a by-id fetch that bypasses the anti-loop signal tracker; doctor reports a false-all-clear as "check disabled" rather than "0".

## [0.4.5] — 2026-09-02

### Added

- **Terminal-anchored backward gold generation** (ontology-general) for `kbx distil`.
- **K-sample rollout averaging** in `kbx train` (`[tuning] gepa_rollout_samples`).

### Fixed

- Train rollout/judge error notices route through `pb.println`, so they no longer garble the live progress bar.

## [0.4.4] — 2026-09-02

### Fixed

- `kbx train` blocklists endpoint-erroring questions from reflect minibatches, so a flaky endpoint no longer poisons a candidate's reflection.

## [0.4.3] — 2026-09-02

### Added

- **Per-corpus `[retrieval].sim_weight`** — the PPR `SIMILAR`-edge weight is now an ontology knob.

### Changed

- Canonical-GEPA default in `kbx train`; endpoint-errored rollouts are excluded from the apply gate so a transport failure isn't counted as a wrong answer.

## [0.4.2] — 2026-09-02

### Added

- **GEPA canonical termination** — full-set apply-gate + evict-on-reject, a metric-calls budget, and dataset-derived auto-hyperparameters.
- **`glossary` renders the reasoning path** for composed candidates, with multi-grounding read anchors.

### Changed

- PPR default `w_sim` 0.1 → 0.3 (won an internal A/B); the PPR transition cache is keyed on `w_sim` so `GLOSSA_PPR_SIM_WEIGHT` takes effect.

### Fixed

- Elastic `wide_bar` progress template so a terminal resize no longer smears the bar; the mid-copy freshen window widens (2s → 10s) so the hold reliably fires.

## [0.4.1] — 2026-09-01

### Added

- **`kbx distil --aliases-only`** — chain-driven alias enrichment (file-first, single-shot per chain); `graph_update` can add aliases to an existing node; `kb graph doctor --prune-stale`.

### Fixed

- `graph_upsert` resolves edges by a call-scoped handle with partial-apply and actionable feedback; `--aliases-only` uses the `[distil]` endpoint like the other distil modes.

## [0.4.0] — 2026-08-31

### Added

- **Multi-API transport.** Per-endpoint `api = "openai" | "anthropic" | "openai_responses"` (including native Anthropic Messages) routes through one unified `ChatTransport`, so a stage can call whichever provider's native API fits without a shim.
- **Rate-limit resilience + fallback chains.** Opt-in per-endpoint retry/backoff and throttling (`rpm`, `max_inflight`, `retry`, `backoff_ms`), plus an ordered `[[<stage>.fallback]]` chain so a stage degrades to a backup endpoint instead of failing outright.
- **Per-endpoint temperature.** `Option<f64>` per endpoint; omitted falls back to the provider default, and `KB_EVAL_TEMP` overrides it at run time.
- **Parallel kbx pipeline workers.** `[tuning] jobs_build/reason/train/distil/eval` runs cases concurrently across the pipeline, with a race-free per-case trace.
- **`user_sim` dialogue gate.** An opt-in patient simulated-user turn deflects a non-answer back into the reader loop instead of accepting it, for both eval and train.
- **Fine-tuning dataset export.** Collects SFT and DPO pairs (Unsloth-ready) from the reasoning graph; see [docs/finetuning-datasets.md](docs/finetuning-datasets.md).
- **Anti-loop retrieval signals.** Neutral plateau/repeat/streak markers surface per-session in the MCP server and in the eval/train reader, with novelty-gated result trimming to curb context bloat; plateaus are also paired into judge-labeled DPO examples during export.
- **Native TensorZero transport** (`api = "tensorzero"`). A stage's reader calls group into one TensorZero episode via `/inference`, and the graded judge verdict is posted back as `/feedback` on that episode — TensorZero observability and optimization data for the kbx pipeline, without the OpenAI-compatibility shim.
- **MCP-served operating prompts.** The `kb` MCP server advertises the Prompts capability and exposes two prompts a connecting client can pull directly: `reader` (how to answer over the corpus) and `editor` (how to build/maintain the reasoning graph).
- **Richer GEPA reflector feedback.** Each failing case shown to the `kbx train` teacher now carries a retrieval note (whether the gold answer's material was surfaced by the tools at all) and the judge's own reason for the verdict, so the reflector separates prompt-fixable answering errors from unwinnable retrieval/coverage gaps instead of over-optimizing for the latter.
- **Per-chunk build log.** `kbx build` streams a one-line-per-chunk record of what each section contributed (nodes / mention edges), printed above the live progress bar.

### Changed

- **Evidence-grounded judge.** The judge now grades an answer against the retrieved source evidence, not only against the gold string.
- **`kbx train` progress.** A visible iteration-based progress bar and honest metric names replace the earlier opaque counters.
- **`kbx train` optimizes the active metric.** The GEPA reflector is told only the metric the run actually uses (the graded judge, not exact-match), so it stops pushing the reader toward terse "shortest-span" answers the judge then penalizes. A candidate's reflect-minibatch is scored once and cached (parallel to the pool) instead of re-rolled every iteration — roughly halving rollouts and giving a stable acceptance baseline.
- **`constraint` is now an opt-in feature.** The CSP / marking-schema solver (`glossa-constraint`, the `constraint_solve` MCP tool) is no longer in the default build; build with `--features constraint` when you need it. Default `kb`/`kbx` builds ship a leaner tool set.
- **Eval report breaks quality down by question type.** A per-`hop_type` line (lexical vs multihop) sits right under the overall graded score, so the gap is visible at a glance.

### Fixed

- **`kbx build` no longer deletes graph nodes — it only constructs.** The incremental gate now decides only what to (re-)visit; it never drops nodes. Previously a changed-or-gone document's reasoning nodes were dropped up front — before re-extraction and outside any transaction — so an interrupted or mis-triggered build could wipe part of the reasoning layer and write nothing back in its place. Removing stale / dangling nodes is `kb graph doctor` / `prune`'s job alone (explicit, gated, opt-in), and `build`'s idempotent upsert tops up what is missing without duplicating.
- **SQLite-dialect tolerance in the `sql` tool.** PostgreSQL habits no longer fail silently: `ILIKE` is accepted and rewritten to `LIKE`, a trailing `;` is stripped, and `LIKE` is Unicode-case-insensitive (including Cyrillic) via a custom function. On error the tool now surfaces the real SQLite reason (not a generic message) and declares the dialect in its description.

## [0.3.4] — 2026-08-21

### Fixed

- **Silent cross-type node conflation in `graph_upsert`.** A node's identity is now its `(label, type)`, not its label alone. Two nodes that share a label but differ in type (which the ontology already promises are distinct) stayed distinct instead of the second silently collapsing onto the first's id — a general silent-corruption hole in the core graph, and the deterministic cause of the constraint compiler's failures. Edge-endpoint resolution is type-first: when a relation fixes an endpoint's type, the edge lands on the correct-typed node.
- **Ambiguous edge endpoints under a non-strict ontology.** When a relation fixes neither endpoint type and a bare label matches two differently-typed nodes, `graph_upsert` no longer silently picks one. It drops the edge with an actionable message naming the candidate type-qualified ids, and accepts an explicit `Type:label` qualifier (e.g. `Symptom:cache`) — or a node id — to address the endpoint precisely.
- **Recovery for graphs built before this release:** the fix is forward-only — no data is migrated. A graph already conflated under the old behavior self-heals on a corpus **re-index** (`kb index`), which regenerates a clean graph from the source documents.

### Added

- **`--source-file` flag** (env `GLOSSA_SOURCE_FILE`). `get_source_file` — delivery of the original source file behind a citation — is now **off by default** and opt-in, mirroring how image output is opt-in via `--vision`. Many clients can't consume the returned file resource, so the tool is withheld unless a client that uses it opts in.

### Changed

- **`graph_query` renamed to `sql`.** The read-only SQL-over-the-reasoning-graph tool is now `sql` (one short word); behavior is unchanged. Call it with an empty query to get the schema.
- **`sql` is now available to the `reader` profile.** It is read-only and useful for rankings/extremes, so answer agents get it (previously editor/full only).
- **Reader profile decluttered.** `neighbors`, `related`, `resolve`, and `constraint_solve` are withheld from `reader` (editor/full keep them). A weak answer model chooses better from fewer tools, and the value of those low-level navigation tools is already surfaced in `glossary`'s composed section.
- **`glossary`'s composed section now ranks by graph connectivity, not just lexical overlap.** It fuses the lexical alias-join with a Personalized-PageRank walk over the graph (parameter-free reciprocal-rank fusion), so a multi-hop answer that shares no words with the question — which a plain lexical rank can't float — now surfaces. `glossary` gained an optional `query` (the full question) to rank the neighborhood by what the question actually needs.

## [0.3.3] — 2026-08-15

### Added

- **Bearer-token auth for the network endpoint.** `kb mcp --transport streamable-http --auth-token <TOKEN>` (or env `GLOSSA_MCP_TOKEN`) requires `Authorization: Bearer <TOKEN>` on every `/mcp` request — anything else gets `401`. `/health`, `/ready` and `/metrics` stay open for probes. Unset → unauthenticated (the loopback default); ignored for `--transport stdio`. The token compare is constant-time. An interim integration-key guard ahead of full OIDC/IdP.
- **HTTP request metrics.** `/metrics` now also exposes request-rate/latency: `glossa_http_requests_total`, `glossa_http_responses_total{class}`, `glossa_http_requests_in_flight`, a `glossa_http_request_duration_seconds` histogram, and `glossa_mcp_auth_rejected_total`, next to the existing index/graph gauges.
- **JSON logs.** `GLOSSA_LOG_FORMAT=json` emits one JSON object per log line (for a SIEM / log pipeline); default stays human-readable. Both go to stderr.
- **Security audit events.** Dedicated structured events on the `glossa::audit` tracing target (JSON-filterable): auth rejections (`bearer_reject`, with source IP) and every write/admin tool (`graph_upsert`, `graph_delete`, `graph_build`, `note`, `del`). Schema: `category / action / outcome / source / object`.
- **Opt-in idle-session timeout.** `kb mcp … --session-idle-secs <N>` (env `GLOSSA_MCP_SESSION_IDLE_SECS`, default `0` = disabled) refuses a streamable-http session idle longer than `N` seconds with `404` on its next request, so a spec-compliant client re-initializes (a cheap handshake; the KB holds no per-session state).
- **`kb --version`.**
- **Default `.ignore` whitelist.** `kb index` seeds a `.ignore` (gitignore-whitelist idiom) on a corpus that has none, so a first index only reads types glossa can actually extract — installers, archives and temp files are no longer slurped as text. Editable; never clobbers an existing `.ignore`/`.gitignore`.
- **Index error summary.** `kb index` prints `N skipped(errors)` in its stats line and an end-of-run list of files that failed to extract, so corrupt files aren't lost in terminal scroll.
- **Root reporting.** Every command prints the resolved `root:` and warns on the nested-corpus / deleted-`.glossa`-walks-up traps (a deleted corpus `.glossa` otherwise silently reindexes into an ancestor).
- **`docs/security-and-operations.md`** — hardening, observability, and an enterprise-readiness scorecard for the streamable-http server.

### Changed

- **Upgraded the MCP SDK `rmcp` 1.8 → 3.1** (a one-line source change: `Content` → `ContentBlock`). Unblocks the MCP Apps (`ext apps`) direction; all tests and the streamable-http handshake/tool-call path verified.
- **Reindex reads the tree once, not up to three times** (`ensure_fresh` → `index_dir` no longer re-walks) — restores earlier-version speed on large corpora.
- **Images are not read at index time** — they are indexed by filename only, so a large/scanned image is never slurped into memory just to be dropped.
- **Heading-only markdown is indexed by its title** instead of producing no searchable chunk.

### Fixed

- **Nested/deleted `.glossa` root-resolution traps** that let the CLI and MCP server drift onto different indexes (split-brain).
- **A corrupt or unreadable file no longer aborts the whole index** (e.g. a `.doc` with a bad CFB header) — it is logged, skipped, and reported in the error summary.
- **Content finalized after a mid-copy freshen** is now picked up (the dir-mtime gate held a just-written dir for one more pass).

## [0.3.2] — 2026-08-14

### Added

- **OpenDocument extraction (`.odt` / `.ods` / `.odp`).** glossa now reads OpenDocument text, spreadsheets, and presentations directly — a built-in `content.xml` parser builds the same `DocumentIR` the Office path uses, so odt/ods/odp get the same heading-scoped chunking and GFM tables (with merged-cell densify, `number-columns/rows-repeated` expansion and used-range clamping) as docx/xlsx/pptx. Headings are recognized both as structural `<text:h>` and as styled paragraphs (`Heading_20_N`, as LibreOffice/converted docs emit); ODS becomes section-per-sheet, ODP section-per-slide.
- **Chart data extraction (Office + ODF).** Charts are no longer invisible: their underlying data (series, categories, values, title) is extracted into a searchable GFM table — one chunk per chart. OOXML reads the `charts/chartN.xml` cache; ODF reads the chart object's embedded local `<table:table>`, or, when the chart references sheet cells instead, resolves the `cell-range-address` ranges against the document's own sheet (A1 addressing with merged-cell / repeat handling, quoted sheet names, and bounded allocation). Charts are extracted as **data**, not rendered images.
- **Embedded images delivered to vision agents.** With `--vision`, `read(page_image: true)` now returns embedded images from more sources: zip-based Office/ODF media (`word|xl|ppt/media/` and ODF `Pictures/`) and raster pictures embedded in legacy binary `.doc` / `.xls`. Legacy OLE image extraction is wrapped in a panic guard so a malformed file degrades to "no images" instead of aborting the read.

### Notes

- **Out of scope (documented):** charts are data-not-rendered (no bundled renderer; use a PDF source for a rendered visual), legacy binary `.doc/.xls/.ppt` charts are not extracted, and `.ppt` embedded images / vector metafiles (EMF/WMF/PICT) are not delivered. See `docs/architecture.md` → "Known extraction limitations". A design direction for reading engineering drawings / CAD (three layers + native render + MCP Apps) is in `docs/cad-drawing-reading-design.md`.

## [0.3.1] — 2026-08-09

### Added

- **`kb graph import` now MERGES by default** (was: always replace). Import upserts a graph JSON into the existing graph, keeping everything already there — so you can top up a graph or accumulate several files without losing prior content. Node identity is normalized `label` + type, so re-importing the same file is idempotent (the graph does not grow) and imports from different sources converge. The previous behavior is available with `--mode replace` (prune the file's exported types first, then upsert — file = source of truth for those types). One sharp edge, by design: an incoming file that reuses an existing node's id with a different label overwrites that node in place (last-writer-by-id), since the store key is the id.

### Fixed

- **Concurrent agent graph writes are now safe**: `graph_upsert` takes a cross-process lock, so multiple MCP clients / agents writing the same `graph.sqlite` no longer race, corrupt, or drop writes.
- **Index freshness**: the directory signature never advances while a file inside is mid-write, so a racing indexer can't record a half-written file as up-to-date.
- **Path lookups** tolerate mangled/rewritten document paths, so a citation still resolves instead of missing.

### Changed

- Path clamping uses `clamp` instead of a hand-rolled `min`/`max` chain (internal cleanup, no behavior change).

### Tooling (kb-eval / kb-train — built from source, not shipped in the `kb` binary)

- Graph-transfer eval foundations: a MuSiQue loader with alias-aware EM/F1 scoring, and the OpenAI reader backend now exposes the graph tools (`glossary`/`related`/`neighbors`/`path`) for a graph-ON arm alongside a `--no-graph` flat baseline.

## [0.3.0] — 2026-08-06

### Added

- **Baked ontology presets + `kb ontology` CLI**: 26 ready-made task ontologies ship inside the binary — Tier 1 conformance/compliance shapes (`compliance`, `tender`, `contract`, `certification`, `qa-inspection`, `audit`, `reg-change`, `data-privacy`, `access-governance`, `hr-compliance`, `risk-register`, `fmea`, `policy`) and Tier 2 operational shapes (`support`, `sop`, `faq`, `traceability`, `vendor`, `product-catalog`, `customer-journey`, `okr`, `project-schedule`, `decision-log`, `timeline`, `competency`, `org-roles`). Pick one at first index with `kb index --ontology <name>` (materializes `.glossa/ontology.toml`, then indexes) or manage them with `kb ontology list` / `show` / `init` / `suggest` — offline fuzzy + free-text matching, aliases, and typo hints, no model call. Each preset is a thin reasoning skeleton with exactly one grounded terminal (no separate Evidence/citation-proxy node). The on-disk file is always the source of truth; `--force` to overwrite an existing one.
- **Valid-time (temporality Phase 1)**: a reasoning node can carry a validity interval (`valid_from`/`valid_to`, any ISO-8601 granularity, raw expression preserved), stored in an authored `node_validity` side table that survives `generalize`/reindex. A per-entity `requires_validity` flag (mirror of `requires_grounding`) makes `graph_upsert` reject an untimed node of that type. Graph reads take `--as-of <date>` (CLI `glossary`/`ls`/`near`/`node`/`dump`) and `as_of` (MCP `glossary`/`neighbors`/`related`), hiding facts outside their window; `read`/`node` report per-node status (current/future/expired/superseded) and a `SUPERSEDES` relation chains revisions. World time ≠ document time throughout — validity is when a fact holds, provenance is when it was recorded.
- **Graph doctor (`kb graph doctor` + MCP `graph_doctor`)**: one consolidated health report over three doubts — `ungrounded` (a `requires_grounding` node lost its live `MENTIONS`), **`stale`** (the node's source file signature drifted since it was grounded), and `incomplete` (off the reasoning spine). The CLI offers targeted `--prune-ungrounded` / `--prune-incomplete` (destructive); the MCP tool is report-only; stale is never pruned — it is re-grounded. Reader-facing `read`/`glossary`/`neighbors` now show an inline `⚠ stale` marker so an answering agent can de-prioritize a drifted fact and re-read the source.
- **Mandatory grounding for reasoning nodes**: an ontology entity may set `requires_grounding = true` (e.g. `Resolution`). `graph_upsert` then rejects the whole call if such a node has no `MENTIONS` edge to a source section — in the batch or already in the graph — with an actionable message (document-agnostic: the `MENTIONS` may cite any indexed document). `graph generalize` treats a required node that lost a *live* `MENTIONS` (none, or a dangling target after its source was removed) as a **separate `ungrounded` bucket** from off-spine `prune_candidates`: it reports them (in `graph_generalize` output, for re-grounding) and prunes them only under the new CLI flag `--prune-ungrounded` (MCP stays non-destructive). Grounding is transitive — only the spine's grounding node needs a direct `MENTIONS`.
- **`get_ontology` advertises grounding/validity**: the exported ontology now carries per-entity `requires_grounding` / `requires_validity` booleans plus a validity convention note, so an enricher prepares `MENTIONS` and valid-time up front instead of learning by `graph_upsert` rejection.
- **`kb graph dump -f html` — self-contained offline graph explorer**: emits a single HTML file with the graph library (Cytoscape.js) and data embedded, so it pulls nothing at runtime and works fully offline. Search-first UX: a glossary search returns matching nodes; selecting one opens a focused local view (the node centred with its typed relations, similar nodes, and `MENTIONS` sources) that you traverse by clicking. Density is label-aware — nodes pack tightly and spread only where their texts would overlap — and text stays at a readable size (the view never shrinks it). Colours/legend are derived from the data; light/dark theme follows the system with a manual toggle; UI is English, switching to Russian on a `ru` locale; responsive for mobile. Viewer refinements: infinite-scroll glossary search, dark theme, a mini-stat header, and temporal display.

### Changed

- **`generalize` is derived-layer only**: `graph generalize` / `graph_generalize` now recompute just the derived layer (closure, SIMILAR, communities, centrality). All hygiene — ungrounded/incomplete detection and pruning — moved to `graph doctor`; `graph_generalize` no longer reports `ungrounded_candidates` and the `--prune-*` flags moved off `generalize`.

### Removed

- **Dead PDF table-detection fallback**: the structured PDF table path (`extract_tables` → markdown) was gated behind an empty-text branch, so it fired only on text-less pages (where the detector has nothing to work with) and never on real tables. It is removed along with `src/extract/pdf_table.rs`; PDF extraction is flat layout-text as before (no behavior change). Merged-cell densification remains on the Office path; a real PDF-table feature can revive the merge later.

### Fixed

- **Grounding `file_sig` resolved against the corpus root**: the producer (`graph_upsert`) and the consumers now resolve `source_path` against the same base (the corpus root, not the CWD), so staleness detection works under a normal off-CWD MCP deployment.
- **`requires_validity` on dedup-merge**: valid-time is remapped through `apply_upsert`'s merge, so a node deduped onto a canonical id keeps its interval.
- **Traceability preset closure**: the requirement→test shortcut closure and certification wording were corrected.
- **Glob backslash normalization**: `\` is normalized to `/` in glob patterns so slash handling is idempotent across platforms.
- **Stored path keys normalized to forward slash**: the index and graph now key a document by its forward-slash relative path, decided in one place (`rel_key`). A lone backslash is an escape character that gets mangled through MCP tool args, so mixed-separator keys could split the same document across the index and graph; forward slashes are JSON/transport-safe and Windows-native, so every displayed path round-trips. Also drops a redundant `@owner` suffix in glossary output.
- **Node search index rebuilds on content drift, not just document count**: the glossary/resolve BM25 node index was rebuilt only when the document count changed, so same-count edits (alias adds, path migrations) were missed and glossary/resolve went stale. It now rebuilds when the underlying content drifts.

## [0.2.7] - 2026-08-04

### Added

- **`neighbors` MCP tool (structural, typed 1-hop edges)**: lists a node's direct outgoing/incoming edges (`edge_types` filter, `direction: out|in|both`), each rendered with its real direction (`--REL-->` / `<--REL--`) and a `read path #n` anchor. This is the FACTUAL graph-structure tool — for fuzzy "similar cases" use `related`.
- **`path` MCP tool (shortest connection between two nodes)**: undirected BFS between two node refs (or chunk `path`+`n` pairs), rendered as a chain of hops with each edge's real direction and a `read path #n` anchor per hop. `max_depth` defaults to 6, capped at 12.
- **`--vision` flag (image output opt-in)**: image output in the `read` tool — embedded figures and `page_image` — is served only when the server is started with `--vision` (env `GLOSSA_VISION`). When enabled, all images go out as **JPEG**: embedded PNGs are decoded and re-encoded, PDF-embedded/rasterized JPEGs pass through unchanged. JPEG is far smaller on the wire than base64-PNG, so no size cap is needed. Safe on `--transport streamable-http`.

### Changed

- **`neighbors` renamed to `related`**: the old fuzzy "similar/community cases after glossary" tool is now called `related` — its behavior is unchanged, only the name. `neighbors` is now the new structural tool described above. Tool descriptions, the eval harness (routing/caching/CLI dispatch), the generated TensorZero tool config, and the `answer_hotpot` prompt were all updated to match.
- **Image output is now OFF by default**: previously `read` returned embedded images unless `--noimage` was set. A figure-heavy page (e.g. an HTML manual page with many embedded PNGs) base64-encoded every image into a single stdio JSON-RPC frame, which could exceed the transport frame limit and drop the connection. Images are now opt-in via `--vision` (see above). `-N` / `--noimage` is kept as a hidden, deprecated no-op that still forces images off.
- **Public examples and fixtures neutralized**: sample data in prompts, test fixtures, the eval/integration fixtures, and the changelog were switched to English and generic fieldbus examples, so the public surface carries no domain-specific sample content. Internal only — no behavior change.

### Fixed

- **Structural `neighbors` no longer emits a self-loop**: a node that carried a structural edge to itself surfaced as its own neighbour in both directions; the self-loop is now de-duplicated out of the `neighbors` result.

## [0.2.6] — 2026-07-26

### Fixed

- **`note` tool description no longer pushes `.csp` for ordinary notes**: the `note`/`file`/`content` schema descriptions led with the `.csp` limit-table format, biasing agents to reach for it (tab-separated, header-validated) even for free-form notes. They now lead with free-form (any extension, e.g. `.md`) and mark `.csp` as the niche constraint-graph format. Description-only change, no behavior change.
- **Notebook notes for documents in subdirectories**: `note`/`ls`/`read`/`del` now work for any indexed document, not only those at the corpus root. The notebook mirrors the corpus tree under `.glossa/notes/<document path>/<file>`, but two places assumed the mirror was a single path segment: (1) `list_note_paths` built its `ls(doc)` filter from `canonical_document_path`, which returns the host-OS separator (backslash on Windows), and compared it with `starts_with` against listed paths that `walk_notes` had normalized to `/` — so for a document like `work/spec.docx` the filter never matched and `ls(doc)` silently returned nothing; (2) `resolve_note_by_path` split the notebook path at the *first* `/` and required that segment to carry a file extension, so a nested document's mirror (`work/spec.docx`) was truncated to `work` and `read`/`del` failed. Both are fixed: the mirror is normalized to `/` on write and in the list filter, and the document/file boundary is now resolved against the index (the longest `/`-prefix that is an indexed document is the mirror, the remainder is the note file). This also supports nested note filenames. Root-only corpora were unaffected, which is why it went unnoticed.
- **Section node ids unified to the 1-based ordinal**: structural `Section` nodes are now keyed by their ordinal (`<path>#<n>` — the same `#n` that `read`/`grep`/`search` show), not by the chunk's heading text. Previously `build_section` derived the id from `chunk.location`, which is a heading breadcrumb for most chunks but a bare number for others, so section ids were a mix of `foo.docx#18` and `foo.docx#**Contents**`. Meanwhile `resolve_section_ref` and `neighbors` always address a section as `<path>#<ordinal>`; when a chunk's stored id was heading-based, an agent's `graph_upsert` edge anchored to `<path>#n` resolved to a section id that did not exist as a node, its endpoint type came back empty, and ontology validation rejected the edge with a misleading `relation '…' endpoints ->X not allowed`. Now every section is `<path>#<ordinal>`, so `path#n` endpoints resolve whether or not the chunk has a heading (PDF page refs like `spec.pdf#4` included). The heading is preserved as the node **label** and as the hierarchy breadcrumb (`CHILD`/`PARENT` still built from `location`), so `glossary`/`search`/`node_ref` are unaffected. Existing corpora need a `reindex` to migrate their section ids.
- **Document edge endpoints normalize path separators**: an edge endpoint that names a document (e.g. `DEPENDS_ON` doc→doc) now resolves through the same path normalization as section refs (`canonical_document_path`), so an agent's `docs/foo.docx` matches the Document node stored with the host separator (`docs\foo.docx`). Previously `resolve_endpoint_label` did an exact-id `get_node` only; a forward-slash document path missed and fell through to the fuzzy label match, silently grabbing a token-overlapping reasoning node. Labels that legitimately contain a slash (e.g. a reference `ISO/TR 10013`) are unaffected — they resolve to no indexed document and fall through to label matching.

## [0.2.5] — 2026-07-22

### Added

- **`--noimage` / `-N` flag**: disable all image output in MCP tools — `read` strips `page_image` and `include_images` from its schema and disables image content in responses. `get_source_file` is unaffected. Also settable via `GLOSSA_NO_IMAGE=1` env var.
- **HTML image extraction**: `read` now extracts images referenced by `<img>` tags in `.htm`/`.html` files and returns them as `Content::image` — same as PDF embedded images and DOCX media. Relative paths are resolved relative to the HTML file's directory. Remote URLs (`http://`, `https://`, `ftp://`) and inline `data:` URIs are skipped.

### Changed

- **Image extraction limit removed**: `read` now extracts *all* embedded images by default (previously capped at 4). The `max` parameter was hardcoded and not user-facing; the limit is gone.
- **Shared read logic**: `read` handler delegates to `read_common()` — image/no-image is a single flag controlled by schema stripping, not duplicated handlers.
- **`--noimage` enforces override**: `no_image` flag now stored in `GlossaServer` and forces both `page_image` and `include_images` to `false` in the `read` handler (previously only hid the parameters from the tool schema).
- **Path normalization (SRP)**: all path separator normalization (`/` ↔ `\`, collapsing double-escaped backslashes, host-OS conversion) is now a single `normalize_path()` function called from `resolve_path()`. Removed `deserialize_str_loose` serde helpers — normalization happens at resolve time, not deserialization time.

### Removed

- **`constraint_solve` and `graph_build` tools hidden when feature disabled**: these tools are now excluded from the tool list when the binary is built without `--features constraint` (previously they were always visible and returned a runtime error).

### Fixed

- **Cross-process index lock**: `index_dir` now holds an advisory `.glossa/index.lock` for the whole (re)build. When two processes (editor instances, the MCP server, a CLI `reindex`) index the same base at once, one used to clear `.glossa/index` while the other opened it — an "Access is denied" race on Windows. The lock serializes the rebuild: the first holder proceeds, the rest skip with a no-op stat (the index is cooperative, so whoever wins leaves it correct). RAII guard releases on function exit.
- **Transient Windows write retry**: tantivy index writes (`write_chunks`, `delete_path`, `index_dir`) now retry past a transient "Access is denied (os error 5)" — a just-created or mmap'd index file briefly held by Windows Defender or a lingering reader handle. A short bounded backoff clears it; only permission-denied IO errors retry, real failures propagate immediately. Fixes intermittent Windows CI test failures.

## [0.2.2] — 2026-07-19

### Added

- **`kb cat <file>`**: print a document's whole extracted text straight from disk — a `cat` that understands PDF, Word, Excel, and PowerPoint. No index, no `.glossa`; deliberately file-only (unlike `read`, which also resolves result numbers, graph nodes, and notebook notes).
- **CLI-for-agents positioning**: README now leads with the dual **CLI or MCP** story, plus a new [cli-for-agents.md](docs/cli-for-agents.md) guide — shell out to `kb cat` / `kb grep` / `kb read` as the `grep`/`cat` an agent lacks for Office & PDF, or run the MCP server for a persistent graph-backed corpus.

## [0.2.1] — 2026-07-18

### Fixed

- **MCP tool args tolerate string-encoded primitives**: LLM/MCP clients often JSON-encode numbers and booleans as strings (`"n": "8"`, `"page_image": "true"`), which strict deserialization rejected (`invalid type: string "8", expected u32`). Every primitive field across the tool arg structs (`search`, `read`, `get_source_file`, `neighbors`, `grep`, …) now accepts both native and string forms; the advertised schema stays `integer`/`boolean`.

## [0.2.0] — 2026-07-17

### Added

- **PDF stack on `pdf_oxide`**: native text extraction, merged-table-cell densification, embedded images in `read`, and `read(page_image: true)` — rendered page PNG (200 DPI) for vision models.
- **Office IR chunking**: Word/Excel/PowerPoint indexed through `office_oxide` DocumentIR — heading/section-aware chunks, merged-cell densify, captions glued to tables.
- **Constraint tables compiler** (`constraint` cargo feature): notebook `.csp` tables compile into a typed constraint graph via `graph_build`; new `glossa-constraint` CSP solver crate; `constraint_solve` and `get_ontology` MCP tools.
- **`graph_stats` doc-owned inventory**: ontology-free listing of a document's nodes and outgoing edges.
- **Eval harness**: SOP-driven constraint eval (`kb-eval-constraint`), GEPA prompt optimization for the constraint pipeline, `kb-train apply-sop-slices` (anchor-driven GEPA slice splicing), and a corpus-agnostic example SOP pack in `eval/sops/example/`.
- **Streamable-HTTP helpers**: `scripts/start-mcp-http.sh` / `.ps1` launchers.

### Changed

- **English-only public surface**: all comments, prompts, and docs translated; corpus-specific assets are local-only; multilingual (ru+en) search remains a supported engine feature.
- **Docs**: MCP tool table corrected (removed stale `cat`/`sed`, added `get_ontology`/`constraint_solve`/`page_image`); documented `kb graph dump/import/prune/path/node` and `kb mcp dump-tz-tools`.

### Removed

- Python helper scripts: GEPA slice applier ported to Rust; one-off graph-path and DICL experiments dropped.

## [0.1.1] — 2026-07-17

### Fixed

- **MCP profiles**: `#[tool_handler]` now uses the instance router so `reader` / `editor` / `full` actually hide write tools from `tools/list` (bare handler was rebuilding a fresh router every call).

## [1.2.0] — 2026-06-28

### Added

- **Quad GEPA**: optimize prod `answer_hotpot` prompt against search, grep, glob, and read micro-tasks via TensorZero (`functions.search`, `grep`, `glob`, `read`, `gepa_reflect`).
- **export-tz**: emit `grep.jsonl` and `glob.jsonl`; synthetic grep/glob rows when episodes lack those tool calls; improved gold path canonicalization.
- **Pareto GEPA**: `pareto_size`, frequency-weighted parent selection, full-val final candidate pick (canonical acceptance after minibatch improve).
- **justfile**: Windows `.exe` binaries for `kb-eval` / `kb-train`; `gepa-apply` fix; default judge in `just eval`; `gepa-reset` / `eval-reset` recipes.
- TZ micro-task templates: `grep/system.minijinja`, `glob/system.minijinja`.

### Changed

- **Eval harness**: TensorZero backend skips per-question corpus wipe/reindex; glossa-train JSON accepts missing `context` / `supporting_facts`.
- **Prod agent prompt**: glob-first retrieval protocol in `answer_hotpot/system.minijinja`.
- **Docs**: rewritten [eval-and-training.md](docs/eval-and-training.md) for quad GEPA and current just recipes.

### Fixed

- GEPA scoring via TZ gateway (IPv4 localhost, episode id skew, tool-call parsing).
- Stale GNU `kb-eval` / `kb-train` artifacts on Windows bypassing fresh builds.
- `gepa-reset` now clears `grep` and `glob` inference history.

## [1.1.0] — 2025-06-XX

- TensorZero eval integration, kb-train enrich, initial GEPA search/read path, justfile dev pipeline.

## [1.0.0]

- Initial public release: file-first index, graph, MCP server, BM25 search, grep, glob, read.

[Unreleased]: https://github.com/metalmon/glossa/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/metalmon/glossa/compare/v0.2.7...v0.3.0
[0.1.1]: https://github.com/metalmon/glossa/compare/v1.2.0...v0.1.1
[1.2.0]: https://github.com/metalmon/glossa/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/metalmon/glossa/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/metalmon/glossa/releases/tag/v1.0.0
