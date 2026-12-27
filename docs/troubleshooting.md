# Troubleshooting

Practical answers to problems you'll actually hit, each grounded in the behavior that causes it.
For the full flag/env surface referenced below, see [cli-reference.md](cli-reference.md) and
[configuration.md](configuration.md).

## Server refuses to start: "refusing to serve MCP on non-loopback bind..."

This is the **startup safety interlock**: `kb mcp --transport streamable-http` refuses to come up
when *all* of these hold — the bind address is non-loopback, no `--auth-token`/`GLOSSA_MCP_TOKEN`
is set, and no TLS is active. It exists so a forgotten token/proxy fails closed instead of silently
serving the open internet. Fix it one of three ways:

- Set a bearer token: `--auth-token <TOKEN>` or `GLOSSA_MCP_TOKEN=<TOKEN>`.
- Enable TLS (native `--tls-cert`/`--tls-key` in a `--features tls` build, or terminate TLS at a
  reverse proxy in front of a loopback bind).
- Explicitly override with `--insecure=true` (also `GLOSSA_MCP_INSECURE=true`) — logs a loud
  warning and a `glossa::audit` `insecure_serve` event. Note `--insecure` **takes a value**; the
  bare flag with no `=true` is a parse error, not "enabled."

Binding to `127.0.0.1` (the default) never triggers this — the interlock only fires on a
non-loopback bind. Details: [security-and-operations.md § Safety interlock](security-and-operations.md#safety-interlock).

## 401 on `/mcp`

Every `/mcp` request must send `Authorization: Bearer <TOKEN>` once `--auth-token`/
`GLOSSA_MCP_TOKEN` is set; anything else (missing header, wrong token) gets **401**. `/health`,
`/ready`, and `/metrics` are never guarded, so probes and scrapes keep working without the token.
See [security-and-operations.md § Authentication](security-and-operations.md#authentication).

## Results look stale after files changed

The two faces catch up differently, so the answer depends on which one you are querying.

**The CLI** stat-scans before every read (`search`/`read`/`grep`/`glob`) and reindexes what
changed, throttled to at most once per `GLOSSA_MIN_RESCAN_MS` (default `2000` ms) so a hot query
loop doesn't re-walk the filesystem on every call. Edit and query again inside that window and you
may see the old text: wait it out, or lower the knob.

**The MCP server** does not scan per request. A background pass walks the corpus on a bounded share
of wall time — `[retrieval].freshen_duty_pct`, 2 % by default — and the interval between passes is
derived from that share and from what the last pass cost, up to a one-hour ceiling on a large
corpus. So a quiet corpus can be an hour behind by design, and the fix is one of three things:
raise `freshen_duty_pct` (it costs that share of a core), build with the `watch` feature so a local
edit pulls the next pass in within seconds, or run `kb index` yourself. A `read` is never stale
regardless — it serves the file's current bytes off disk, and a `search` hit whose source moved is
refreshed before it is served.

If a manual `kb index --force` is needed for a genuinely stuck state, run it: it is the only
unscoped full walk, and it re-extracts everything rather than consulting a signature.

## Corpus is on a network mount

Keep `--state-dir` (or `GLOSSA_STATE_DIR`) pointed at **local** disk even when one or more corpus
roots are on a network share (SMB/NFS). glossa's index/graph writer relies on file locks and WAL
journaling that are unreliable over network filesystems; `.glossa/` living locally avoids
corruption and lock contention. If multiple MCP instances share one `.glossa/`, they must be on the
**same host** for the same reason. See
[security-and-operations.md](security-and-operations.md) and
[deploy/mcp-server.md § Topology](deploy/mcp-server.md#topology-one-process-per-base--profile).

## "refusing to index the state directory as a corpus"

`kb index`/`kb mcp` refuse rather than run when the corpus root you gave resolves to the same
directory as `--state-dir`/`GLOSSA_STATE_DIR`, and the index already there holds documents that
don't exist under it — the shape you get by dropping `--root` from a split-layout command line
(`--root <share> --state-dir <local>`), since the state dir stays set in the environment while the
corpus root does not. Without the guard, indexing would walk the state dir as the corpus and prune
the real documents out with no warning. Fix: pass `--root <corpus> --state-dir <state>` explicitly;
if the directory really is both the corpus and the state dir, drop the redundant `--state-dir`. See
[deploy/mcp-server.md § Separated corpus / state-dir mode](deploy/mcp-server.md#separated-corpus--state-dir-mode).

## A `.docx`/`.xlsx`/`.pptx` extracts poorly or comes back empty

Known extraction limits, not a bug to work around with a different flag:

- Charts are extracted as **data** (series/categories/values as a text table), never rendered as an
  image — for a faithful visual rendering, use a PDF source instead (PDF pages are rasterized for
  vision).
- Legacy binary `.doc`/`.xls`/`.ppt` charts (OLE/BIFF) are not extracted; OOXML and ODF charts are.
- `.ppt` embedded images are not extracted (`.doc`/`.xls` raster images are); vector metafiles
  (EMF/WMF/PICT) are never rasterized.
- ODF cell-range charts referencing another sheet/document, multi-column category ranges, or a
  merged-cell region inside the referenced range are best-effort and may under-resolve — the chart
  is skipped with a log warning, extraction never crashes.

Full list: [architecture.md § Known extraction limitations](architecture.md#known-extraction-limitations).

## A document is missing from the index and the run reported it as skipped

The error summary names the file and the reason; `kb index` also logs each one as
`permanent read failure; skipping (not retried)`. Three reasons are common, and the first two are
the file telling you what it really is:

- **The extension lies.** A `.doc` that is really RTF (a producer saved RTF under Word's old
  extension) is read as RTF from 0.5.9 on, both when the `.doc` reader errors and when it returns
  nothing at all. Before 0.5.9 the file was skipped permanently.
- **The file is not the format it claims.** A `.rtf` that does not start with `{\rtf` is refused by
  name and reason rather than indexed as empty, which is the failure that hides.
- **The document has no extractable text.** A valid file whose body is empty (or a scan with no text
  layer) yields no chunks and is refused rather than entering the index empty. For scans, the
  filename is still indexed so the document is findable.

**A skipped file is not retried by a later incremental pass.** Its signature is recorded in the
manifest, so the next run treats it as unchanged. After an upgrade that can read something it
previously could not, bring those documents back with `kb index --force` — a freshen will not do it.

And if a whole *type* is missing rather than one file, check the whitelist at
`<state>/.glossa/ignore` (a corpus may also have its own `.ignore`, which wins): it is seeded once
and never rewritten, so a corpus created before a release added a type needs the line by hand
(`!*.rtf`, for instance). A type with no line is dropped by `*` before any extractor is asked, which
produces no error at all.

## Many nodes report `ungrounded` after reindexing or re-addressing a corpus

The documents are still there — what changed is their **key**. A document's key is its path
relative to the corpus root, so moving a file between folders inside the corpus changes it, and the
reasoning layer's `MENTIONS` edges still point at the old key — its terminals now report
`ungrounded` even though the source document didn't go anywhere. Re-pointing a label at a different
directory does the same, for a different reason: the documents under that label really are other
documents.

**Renaming a LABEL is not one of these cases any more.** A label changed in the configuration is
migrated in place by the next pass, graph rows and all, with nothing re-extracted and nothing left
ungrounded. Switching the same corpus between label-free addressing (discovery or a positional
`PATH`) and `--root` is still a re-addressing rather than a rename, and still lands here. See
[configuration.md § Renaming a label](configuration.md#renaming-a-label).

Fix it non-destructively with `kb graph doctor --relink` — it matches each affected node's
document at its current key by filename + section and re-points the grounding, backing up
`graph.sqlite` first. Do **not** reach for `--prune-ungrounded` here: it refuses while relinkable
nodes exist, precisely to stop this from being mistaken for real data loss. Full walkthrough,
collapsed-output example, and the rename limitation:
[graph-lifecycle.md § You relabeled the corpus, or moved a document between
folders](graph-lifecycle.md#you-relabeled-the-corpus-or-moved-a-document-between-folders).

## `kbx reason` (or `kbx distil`) produces 0 nodes / 0 edges

Backward reasoning writes edges *toward* a grounded terminal — `query-side --Chaining--> terminal` —
so a grounded terminal type (one marked `requires_grounding = true`) has to be an eligible **sink**
of some `Chaining`-role relation, i.e. appear on the `to` side of a Chaining relation. If your
grounded type sits only on the `from` side of every relation, edge validation rejects every edge the
pass tries to write and it synthesizes nothing.

Both passes now check this before running instead of silently emitting an empty layer: `kbx reason`
and `kbx distil` **fail loud** when no grounded terminal is a Chaining sink (the error
names the offending types) and **warn** when only some grounded types qualify. Fix the ontology so a
Chaining relation lists a grounded type on its `to` side (a relation with an empty or `*` `to`
accepts any sink). See
[graph-and-ontology.md § Terminal-as-sink](graph-and-ontology.md#terminal-as-sink-a-backward-reasoning-requirement).

## `kb graph doctor --prune-*` refused

A destructive prune is refused when it looks like an **ontology mismatch** rather than genuine
per-node rot, so a misconfigured ontology can't silently wipe your reasoning layer:

- **No live grounded terminal**, or the bucket is **over half the reasoning layer** — that bucket
  (`ungrounded`/`stale`/`dangling`) is skipped and the others proceed. Usually the ontology doesn't
  match the corpus (a missing or wrong `.glossa/ontology.toml`), so the doctor can't tell real
  answers from noise.
- **`.glossa/ontology.toml` present but unparseable** — *all* destructive prune is refused; the
  graph fell back to the default ontology, so every type/grounding classification is untrustworthy.
  Fix the file and re-run.

Re-run with `--force` to override — but only once you've confirmed the deletions are what you want;
the guard exists precisely to catch the case where they aren't. The MCP `graph_doctor` tool never
force-overrides. See
[graph-lifecycle.md § Deep-clean a noisy reasoning layer](graph-lifecycle.md#deep-clean-a-noisy-reasoning-layer-prune--merge).

## `[tls]` section rejected / TLS flags have no effect

The **default build has no TLS crypto surface** (smaller binary, no extra CVE exposure) — it
expects a reverse proxy in front for TLS. A `--config` file with a `[tls]` section (even an empty
one) fails to load on a non-`tls` build, and `--tls-cert`/`--tls-key`/`--tls-client-ca` are only
compiled in behind `cargo build --features tls`. Either rebuild with `--features tls` to terminate
TLS natively, or remove the `[tls]` section and terminate TLS at a reverse proxy instead. See
[deploy/mcp-server.md § Native TLS](deploy/mcp-server.md#native-tls---features-tls-build).

## "No results" from `search`/`grep`/`glossary`

- Confirm the path you're querying is actually an indexed root — a subdirectory works (glossa finds
  the nearest `.glossa/`), but a sibling directory outside any root won't.
- Confirm you've indexed at least once (`kb index <path>`) — a brand-new corpus with no `.glossa/`
  yet has nothing to search until the first index (or the first MCP `ensure_fresh` call).
- For `graph glossary`/`glossary`: an empty result means no reasoning nodes match yet — the
  reasoning layer is agent/`kbx`-authored, not automatic, so a freshly indexed corpus with no
  ontology work done has a structural graph but no reasoning nodes. See
  [graph-lifecycle.md](graph-lifecycle.md).
- `--scope`/`scope` and `--glob`/`-g` are **ANDed** — an overly narrow combination of both silently
  returns nothing rather than erroring.

## `constraint_solve`/`graph_build` tool missing from the MCP tool list

Both are only registered when the binary is built with `cargo build --features constraint`; the
default build omits them (a leaner default tool set). Rebuild with the feature if you need CSP
validation over `.csp` limit tables. See [constraint-tables-compiler.md](constraint-tables-compiler.md).

## See also

- [cli-reference.md](cli-reference.md) — every flag
- [configuration.md](configuration.md) — every environment variable and config-file key
- [security-and-operations.md](security-and-operations.md) — the full hardening/observability picture
- [graph-and-ontology.md § Graph doctor](graph-and-ontology.md#graph-doctor) — diagnosing a graph
  that looks wrong (ungrounded/stale/incomplete/dangling nodes)
