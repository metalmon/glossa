# CLI reference

Complete flag-by-flag reference for the `kb` binary, verified against `src/main.rs`. For a
task-framed introduction to `kb` as an agent-shell tool (5 commands, with usage patterns), see
[cli-for-agents.md](cli-for-agents.md) — this page is the complete, flag-level reference for every
subcommand.

`kbx` (`build`/`reason`/`train`/`distil`/`eval`) is a **separate** developer/benchmark binary. It
ships inside every release archive alongside `kb` (`.github/workflows/release.yml` copies it on
every matrix row, unconditionally), but it is not part of the end-user agent surface and is not
documented here. See [eval-and-training.md](eval-and-training.md).

`kbi` (the remote inference server for NLI + reranker scoring) ships in the GPU-execution-provider
release artifacts and is user-facing; it has its own CLI (`kbi <serve flags>` / `kbi service …`).
See [deploy/service.md](deploy/service.md).

`kb` auto-indexes on demand, so an explicit `kb index` is optional. Every CLI read path (`search`,
`read`, `grep`, `glob`) calls `ensure_fresh` first — a `stat` pre-scan that costs nothing when
nothing changed. The MCP server does it differently: a background pass on a bounded share of wall
time, plus a per-document refresh for a hit whose source moved (see
[configuration.md](configuration.md#freshness-latency-and-the-inotify-watch-limit)). Either way,
running `kb index` once up front is still recommended before heavy agent use, so the first query
isn't the one paying for indexing.

## Global flags

These apply to every subcommand (clap `global = true`):

| Flag | Env | Meaning |
|------|-----|---------|
| `--root [LABEL=]PATH` (repeatable) | `GLOSSA_ROOTS` (newline-separated) | Corpus source folder(s). A bare `--root PATH` auto-labels from the basename (`LABEL=PATH` sets the label explicitly instead). Give neither — either a positional `PATH`, or run from inside the corpus and let `.glossa/` be found by walking up — and keys come out label-free. An explicit `--root` flag list wins outright over `GLOSSA_ROOTS` — never merged. See [configuration.md § Corpus roots and document keys](configuration.md#corpus-roots-and-document-keys) for how this shapes document keys. |
| `--state-dir <PATH>` | `GLOSSA_STATE_DIR` | Local directory holding `.glossa/` state. Defaults to the (sole) corpus root. Point at local disk when the corpus is a network share. |
| `--config <PATH>` | `GLOSSA_CONFIG` | TOML deployment config file — see [configuration.md](configuration.md). Flags and env vars override its settings per-key. |

`kb --version` / `kb <subcommand> --help` are always available (clap-generated).

## `kb search` — BM25-ranked keyword search

```
kb search <pattern> [path] [flags]
```

| Flag | Meaning |
|------|---------|
| `-i, --ignore-case` | Case-insensitive (rg `-i`) |
| `-w, --word-regexp` | Match whole words (rg `-w`) |
| `-F, --fixed-strings` | Treat pattern as a literal string (rg `-F`) |
| `-g, --glob <GLOB>` | Only search paths matching GLOB (rg `-g`) |
| `-t, --type <TYPE>` | Only this file type, e.g. `pdf` |
| `--scope <DOC-OR-GLOB>` | Restrict to one document or path-glob; ANDed with `--glob` |
| `-l, --limit <N>` | Max hits (default `50`) |
| `-s, --scan` | Literal ripgrep-regex scan of raw files instead of the BM25 index (slow, not stemmed) |
| `-u, --no-ignore` | Disable `.gitignore`/`.ignore`/hidden filtering |
| `-f, --format <auto\|rg\|pretty>` | Output style (default `auto`: pretty in a terminal, rg when piped) |

## `kb read` — read a document or a search result

```
kb read <target> [n]
```

`target` resolves exactly as the MCP `read` tool does — the same copy-ready `path#N` token that
`kb search`/`kb grep` print, so a hit round-trips straight back into `read`:

- `path#N` — read the Nth chunk of a document (`N` is a 1-based chunk ordinal; for PDFs it is the
  page number). An out-of-range `N` clamps into range.
- a bare document path — reads chunk `#1`, or pass the chunk number as the optional `[n]` argument
  (a `#N` baked into `target` wins over `n`).
- a graph node id (`res:…`) — reads that node's evidence.
- a bare number — the Nth hit of the last `kb search`.

The older `p.N` page label and free-text heading location have been replaced by the `path#N` chunk
token; address a page or section by its `#N` ordinal instead.

## `kb cat` — print a file's full extracted text

```
kb cat <target>
```

Reads the file directly — no index, no `.glossa`. A `cat` that understands PDF and Office.

## `kb index` — update the index

```
kb index [path] [flags]
```

| Flag | Meaning |
|------|---------|
| `--force` | Full rebuild from scratch (re-extracts and re-indexes every document). Not needed to keep the answer-grounding gate's rarity counts current — those read live off the index on every pass, incremental included. |
| `--file <REL>` | Reindex just that one document (picks up an in-place edit) |
| `--ontology <NAME>` | Materialize a baked ontology preset before indexing (see `kb ontology list`) |

No flags: incremental over the whole corpus.

## `kb prune` — remove orphaned notebook notes

*(requires the `notebook` cargo feature, on by default)*

```
kb prune [path] [--dry-run]
```

Deletes notebook notes whose owner document no longer exists in the corpus. `--dry-run` lists
without touching anything.

## `kb grep` — exact/regex search over extracted text

```
kb grep <pattern> [path] [flags]
```

| Flag | Meaning |
|------|---------|
| `-i, --ignore-case` | Case-insensitive |
| `-F, --fixed` | Literal string, not regex |
| `-w, --word` | Whole-word match |
| `-g, --glob <GLOB>` | Only paths matching GLOB |
| `-t, --type <TYPE>` | Only this file type |
| `--scope <DOC-OR-GLOB>` | Restrict to one document or path-glob; ANDed with `--glob` |
| `-A, --after <N>` | N context lines after each match |
| `-B, --before <N>` | N context lines before each match |
| `-C, --context <N>` | N context lines before AND after each match |
| `-o, --only-matching` | Print only the matched substrings |
| `-n, --line-number` | Prefix each line with its chunk line number |
| `-c, --count` | Print only a match count per chunk |
| `-m, --max-count <N>` | Stop after N matching lines per chunk |
| `-U, --multiline` | Let the pattern span lines |

## `kb glob` — list documents by path pattern

```
kb glob <pattern> [path]
```

Matches document **paths**, not content — e.g. `kb glob '*.pdf'`. For content search use `search`
or `grep`.

## `kb fd` — find documents and folders the way `fd` does

```
kb fd [pattern] [scope] [flags]
```

`fd`'s syntax over the index and the two maps beside it — never the filesystem. `pattern` is a
**regex matched against the name** with smart case (a pattern with no upper-case letter matches
case-insensitively); `scope` is `fd`'s search path, a **key prefix inside the corpus**. The
knowledge base itself comes from `--root` or the nearest indexed root above the current
directory — unlike the other verbs, `kb fd` has no knowledge-base positional, because that slot
is `fd`'s.

```
cd corpus && kb fd                       # everything, one key per line
kb fd codesys                            # name contains "codesys", any case
kb fd -e pdf -e docx manuals/            # two extensions, scoped to a folder
kb fd -t d -d 1                          # the top-level folders
kb fd -t d --exact-depth 2 -l            # one level down, with document counts
kb fd --changed-within 2weeks            # what moved recently
kb fd -S +10M -l                         # the big files, with their sizes
```

| Flag | Meaning |
|------|---------|
| `-g, --glob` | The pattern is a glob over the whole doc key, not a regex over the name |
| `-p, --full-path` | Match the whole doc key, not just the name |
| `-s, --case-sensitive` | Force case-sensitive matching |
| `-i, --ignore-case` | Force case-insensitive matching |
| `-F, --fixed-strings` | The pattern is a literal, so `(` is a filename character |
| `-e, --extension <EXT>` | Keep only this extension, read from the NAME. Repeatable |
| `-t, --type <f\|d>` | `f` files, `d` folders. Repeatable; both is the default |
| `-d, --max-depth <N>` | At most N key segments deep (cumulative, as in `fd`) |
| `--min-depth <N>` | At least N key segments deep |
| `--exact-depth <N>` | Exactly N segments — the one depth bound that is not cumulative |
| `-E, --exclude <GLOB>` | Drop matches of this glob. Repeatable |
| `--changed-within <WHEN>` | Changed since then: `1d`, `36h`, `35min`, `2weeks`, `@1699999999`, `2026-10-27`, `"2026-10-27 10:00:00"`. Aliases `--newer`, `--changed-after`, `--change-newer-than` |
| `--changed-before <WHEN>` | Changed before then, same forms. Aliases `--older`, `--change-older-than` |
| `-S, --size <SPEC>` | Files only: `+10k` at least, `-1M` at most, `512` exactly, `+1ki` binary |
| `--max-results <N>` | Stop after N matches, and say how many were cut |
| `-1` | First match only |
| `-l, --list-details` | Long format: kind, date, size, `chunks=N` or `docs=N`, markers |

The short format is `fd`'s: one doc key per line and nothing else. Every column of ours lives
under `-l`, which means *the detail we have* — not `ls -l`, because no owner or permission bits
exist here.

**What it answers from.** Which documents exist comes from the index; a file's date and size from
`.glossa/manifest.json`; which folders exist from `.glossa/dirsig`, which is why a folder holding
no indexed document is still listed. Dates are each file's last **write**. Every answer carries an
`as-of` — the moment the corpus state was last written — and it says so when that as-of predates
the window a `--changed-within` asked about, because nothing changed inside that window has been
indexed yet. The bound itself is measured from now.

**Notebook notes are listed, with no flag.** A note is not always an aside about a document: an
`ocr.md` note carries a scanned document's text layer, and for such a document it is the only
readable text there is. Hiding notes would make this view answer "what is in here" while leaving
out the content that matters, so they are listed and marked `(note)` under `-l`. Their dates and
sizes come from `manifest.notes`, a different map from `files`, so a note never inherits a corpus
file's metadata by sharing its name. To see only the walked files, exclude them by name
(`-E '*/ocr.md'`). Notebook DIRECTORIES are still not folder rows — `.glossa/dirsig` keys them
separately from the corpus tree.

**Deliberate differences from `fd`**, each because the data is not there to do otherwise:

- `-p` matches the stored doc key; `fd` matches an absolute path, and we have none to offer.
- `-d` counts key segments after the root label, so one tree answers the same mounted bare or as
  `--root L=…`.
- A folder's date is as of the last **settled** index pass, and `--changed-*` over folders says so.
- `-S` applies to files; a folder has no size in any source, and the answer says when it dropped
  folder rows rather than narrowing quietly.
- There is no creation-date filter. Nothing in the tree reads a birth time, `fd` has none either,
  and on Windows a copied corpus reports the copy moment as every file's creation time.
- `-t` has `f` and `d` only. Symlinks, permissions and emptiness are filesystem facts this never
  reads.
- No `-x/--exec`, `-X/--exec-batch` or `-0/--print0` (remote execution and its shell half), no
  `-a/--absolute-path` (a disclosure, and a lie on a multi-root corpus), and no
  `-H/--hidden`/`-I/--no-ignore`/`-u`: ignore rules are the indexer's, and a file it skipped is
  not in the corpus at all.

## `kb graph` — inspect the knowledge graph

```
kb graph <action> ...
```

| Action | Purpose · positional · key flags |
|--------|-----------------------------------|
| `stats` | Node/edge counts. `[path]` |
| `glossary` (aliases `search`, `find`) | Concept → reasoning chain (the `glossary` MCP tool). `<query> [path]`; `--as-of <DATE>`; `--scope <DOC-OR-GLOB>` |
| `query` | Read-only SQL `SELECT` over the graph (the `sql` MCP tool); empty SQL prints the schema. `[sql] [path]` |
| `ls` | Browse nodes: per-type summary, or `--type T` to list that type. `[path]`; `-t/--type <TYPE>`; `-l/--limit <N>` (default `50`); `--as-of <DATE>`; `--now <DATE>` |
| `generalize` | Run the deterministic derived-layer pass (closure, `SIMILAR`, communities, centrality). `[path]`; `-m/--merge` also collapses near-duplicate nodes (destructive) |
| `doctor` | Diagnose graph health: ungrounded/stale/incomplete/dangling. `[path]`; `--prune-incomplete`; `--prune-ungrounded`; `--prune-dangling`; `--prune-stale`; `--force` (override the mass-wipe guard; CLI-only, not exposed over MCP — a destructive prune (`--prune-dangling`/`--prune-ungrounded`/`--prune-stale`) is refused when it would wipe the reasoning layer wholesale: the signature of an ontology mismatch (zero live grounded terminals, e.g. a missing or changed `ontology.toml`), an `ontology.toml` that is present but fails to parse, or a bucket exceeding half the reasoning layer — `--force` prunes anyway); `--relink` (non-destructive: re-points `MENTIONS`+provenance for documents that were relabeled or moved between folders, matched by filename+section; backs up `graph.sqlite` first, along with its `-wal`/`-shm` siblings when present, each run's backup timestamped (`graph.sqlite.pre-relink-<epoch-seconds>`) so repeated `--relink` runs never overwrite an earlier run's backup — see [graph-lifecycle.md](graph-lifecycle.md#you-relabeled-the-corpus-or-moved-a-document-between-folders)). `--prune-ungrounded` refuses while relinkable nodes exist — run `--relink` first, or `--force` to prune anyway |
| `near` (alias `neighbors`) | Nodes reachable from a node id. `<node_id> [path]`; `-d/--depth <N>` (default `1`); `-t/--type <TYPE>` (repeatable); `--as-of <DATE>`; `--now <DATE>`; `--scope <DOC-OR-GLOB>` |
| `node` | Show one node: type, label, provenance, outgoing edges. `<node_id> [path]`; `--as-of <DATE>`; `--now <DATE>` |
| `reach` | Cross-document reasoning bridge (the `reach` MCP tool). `--from <ID>`; `-r/--relation <REL>`; `--to <ID>` (omit for discovery); `[path]`; `--no-bridge`; `-d/--max-depth <N>` (default `6`); `--scope <DOC-OR-GLOB>` |
| `dump` | Dump nodes (optionally filtered) with outgoing edges. `[path]`; `-t/--type <TYPE>`; `-f/--format <text\|json\|dot\|graphml\|html>` (default `text`); `--as-of <DATE>`; `--now <DATE>` |
| `import` | Import a graph JSON file. `<file> <path>`; `-f/--format <FMT>`; `--mode <merge\|replace>` (default `merge`) |
| `prune` | Delete all nodes of a type (and touching edges). `<path>`; `-t/--type <TYPE>` (repeatable, required); `--source <SUBSTRING>` (only nodes grounded in a matching document path); `--dry-run` |
| `build` | *(requires `constraint` feature)* Compile a document's `.csp` limit tables into the constraint graph. `[path]`; `--doc <PATH>` (required); `--tables-dir <DIR>` |

`kb graph reach` replaces the older `path` command; `--to` + `--no-bridge` with no `--relation`
reproduces a plain shortest-path lookup. Full workflow and semantics:
[graph-and-ontology.md](graph-and-ontology.md), [graph-lifecycle.md](graph-lifecycle.md).

## `kb ontology` — browse and apply baked presets

```
kb ontology <action> ...
```

| Action | Purpose |
|--------|---------|
| `list [--family F] [--tier N]` | List the preset catalog (grouped by tier, then family) |
| `show <name>` | Print a preset's TOML (accepts a name or alias) |
| `init [path] -t/--template <NAME> [--force]` | Materialize a preset to `<path>/.glossa/ontology.toml` (no indexing). `--template` is required |
| `suggest <text...>` | Rank presets against a free-text description of your documents (offline, no model call) |

Catalog, aliases, and per-preset details: [ontology-presets.md](ontology-presets.md).

## `kb mcp` — run the MCP server (or a related subcommand)

```
kb mcp [path] [flags]
kb mcp dump-tz-tools [-d/--config-dir <DIR>]
```

| Flag | Env | Meaning |
|------|-----|---------|
| `-p, --profile <NAME>` | | Tool profile: `reader` \| `editor` \| `full`. Default `editor`. |
| `-t, --trace` | | Log every tool call to `<root>/.glossa/traces/*.jsonl` (for the eval harness) |
| `-G, --no-graph` | | Closes the graph gate — still narrower than "read-only": the notebook write tools (`note`/`del`) are gated separately and survive it. Full tool-by-tool breakdown: [mcp.md](mcp.md#profiles). |
| `--vision` | `GLOSSA_VISION` | Enable image output in `read` (embedded figures, `page_image`), served as JPEG. Off by default — a figure-heavy page's base64 payload can overflow the stdio JSON-RPC frame. Safe on `--transport streamable-http`. |
| `--source-file` | `GLOSSA_SOURCE_FILE` | Enable the `get_source_file` tool (delivers the original file behind a citation). Off by default — many clients can't consume the returned resource. |
| `--transport <stdio\|streamable-http>` | `GLOSSA_MCP_TRANSPORT` | Default `stdio`. |
| `--bind <ADDR>` | `GLOSSA_MCP_BIND` | Bind address for `streamable-http`. Default `127.0.0.1:8080`. |
| `--allowed-host <HOST>` (repeatable) | | Extra allowed `Host` header value(s) for `streamable-http` (DNS-rebind guard). Default permits loopback only. |
| `--auth-token <TOKEN>` | `GLOSSA_MCP_TOKEN` | Bearer token guarding `/mcp`. Unset → unauthenticated (loopback-only default). Ignored for `stdio`. |
| `--auth-token-file <PATH>` | `GLOSSA_MCP_TOKEN_FILE` | The same token, read from a file, so a service's command line carries the path and not the secret. Must be a regular file, owned by this user or root, mode 0600. Wins over `--auth-token` when both are set. |
| `--insecure <true\|false>` | `GLOSSA_MCP_INSECURE` | Override the non-loopback+no-auth startup refusal. Takes a value — bare `--insecure` is a parse error. Logs a loud warning + audit event. |
| `--tls-cert <PATH>` *(`tls` feature)* | `GLOSSA_TLS_CERT` | PEM certificate chain for native TLS. |
| `--tls-key <PATH>` *(`tls` feature)* | `GLOSSA_TLS_KEY` | PEM private key matching `--tls-cert`. |
| `--tls-client-ca <PATH>` *(`tls` feature)* | `GLOSSA_TLS_CLIENT_CA` | PEM client-CA enabling mTLS (client certs required and verified). |
| `--session-idle-secs <N>` | `GLOSSA_MCP_SESSION_IDLE_SECS` | Idle-session timeout for `streamable-http`; `0` (default) disables it. |
| `--dedup` | `GLOSSA_MCP_DEDUP` | Enable the retrieval anti-loop dedup (repeat/streak/plateau markers). Bare flag turns it on; off by default. |
| `-N, --noimage` | `GLOSSA_NO_IMAGE` | **Not a no-op** — it is a veto over `--vision`: `--vision --noimage` still leaves images off. Hidden from `kb mcp --help`; listed here because a leftover `GLOSSA_NO_IMAGE` in a service environment silently disables `--vision` with nothing in the startup output to say so. |

`kb mcp dump-tz-tools -d <config_dir>` regenerates TensorZero tool config from the live MCP tool
definitions (default `config_dir`: `eval/tensorzero/config`); equivalent to `just tools`.

`kb mcp service install|uninstall|start|stop|status` installs and manages `kb` as an OS service
(Windows SCM / Linux systemd), streamable-http by default. `install` takes `--service-name`, a corpus
(positional or the global `--root`), `--bind`, `--profile`, repeatable `--allowed-host`, and
`--vision`/`--dedup`/`--source-file`/`--no-graph`/`--trace`/`--session-idle-secs`/`--insecure`, plus
`--auth-token-file` and (in a `tls`-feature build) `--tls-cert`/`--tls-key`/`--tls-client-ca`. The
surface mirrors `kb mcp` one-for-one, so a command line that works interactively converts to a
service unchanged — which matters most for the tool-surface switches, since they have no
config-file form and a service only ever has what `install` carries. Parity is about getting an
answer, not about obeying everything: `--transport stdio` is honoured with a warning (it installs
a service with no client or stdin under the SCM/systemd — it starts and stops), while
`--auth-token` is parsed and then **refused**, because honouring it would write the secret into a
command line every local account can read via `ps` or `systemctl cat`. Pass `--auth-token-file`,
which bakes only the path. The global `--config`/`--state-dir`/`--root` are baked in too.
Full guide:
[deploy/service.md](deploy/service.md#native-install-recommended--kb-mcp-service).

Full tool table, profiles, and transports: [mcp.md](mcp.md). Deployment topology, TLS, systemd,
Windows service: [deploy/mcp-server.md](deploy/mcp-server.md). Every env var and the `--config`
file format: [configuration.md](configuration.md).

## See also

- [concepts.md](concepts.md) — the model behind roots, state-dir, scope, profiles
- [configuration.md](configuration.md) — every environment variable and config-file key
- [troubleshooting.md](troubleshooting.md) — common CLI/MCP problems
