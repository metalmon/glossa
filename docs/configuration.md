# Configuration reference

Every runtime knob glossa reads, in one place: environment variables, the `--config` TOML file,
and how the two combine with CLI flags. For the full CLI flag surface these mirror, see
[cli-reference.md](cli-reference.md).

## Which file does a setting go in

There are **two** TOML files and they are not interchangeable. Read this before reaching for either,
because one of the two ways to get it wrong is silent.

| | Deployment config (`--config`, [glossa.toml](deploy/glossa.toml)) | Corpus config (`<corpus>/.glossa/ontology.toml`) |
|---|---|---|
| **What it describes** | one PROCESS — this server's role | one CORPUS — these documents |
| **Where it lives** | anywhere you put it; named on the command line | inside the corpus's own `.glossa/`, travels with it |
| **Who reads it** | `kb index` (reads `[corpus]`) and `kb mcp` (reads everything) | `kb` *and* the `kbx` toolkit, so eval and serving agree |
| **Sections** | `[corpus]` `[server]` `[tls]` `[limits]` `[retrieval]` `[logging]` | the ontology itself, plus `[retrieval]` `[verify]` `[verify.nli]` `[rerank]` |
| **An unknown key** | **fails the whole file to load**, naming the key | **is silently ignored** |

**`[retrieval]` exists in both files and means different things.** This is the one real trap, so the
keys are listed side by side:

| `[retrieval]` in the deployment config | `[retrieval]` in `ontology.toml` |
|---|---|
| `read_retries`, `read_retry_backoff_ms`, `freshen_deadline_ms`, `min_rescan_ms`, `freshen_duty_pct`, `watch` | `sim_weight`, `spine_weight`, `bridge`, `search_limit` |
| *how hard this server works to stay current* | *how this corpus is retrieved from* |

Put a corpus key in the deployment config and the server refuses to start, pointing at the key —
annoying, but it tells you. Put a server key in `ontology.toml` and **nothing happens at all**: the
corpus file is read key by key, with no unknown-key check, so the setting is simply never seen. If a
knob you set appears to do nothing, suspect this first and check which file it is in.

**The rule of thumb:** would you still want this setting if you copied the corpus to another
machine? Yes ⇒ `ontology.toml`. No, it belongs to this process ⇒ the deployment config. Ports, TLS,
limits, logging, retry and freshness behaviour are the process. Retrieval weights, search depth, the
grounding gate and the reranker are the corpus.

Anything with no file home at all is a CLI flag or an environment variable, and those override both
files per setting — see Precedence below.

## Precedence

**CLI flag > environment variable > config file > built-in default**, resolved independently per
setting (not per section) — e.g. one deployment can set `bind` in the config file while overriding
`GLOSSA_MCP_TOKEN` only via a systemd `EnvironmentFile`. clap's `env = "..."` binding already
collapses "flag or env" into a single value before the config-file layer is consulted, so a flag
and its env-var equivalent are never in conflict — whichever is present wins over the file.

**Secret rule: the bearer token is env/flag only, never the config file.** A `token`/`auth_token`
key under `[server]` makes the whole config file **fail to load** (fail closed, not silently
ignored) — set it via `--auth-token` or `GLOSSA_MCP_TOKEN` instead. See
[security-and-operations.md § Authentication](security-and-operations.md#authentication).

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `GLOSSA_ROOTS` | — | Corpus root(s), newline-separated `[LABEL=]PATH` entries. Ignored if any `--root` flag is given. |
| `GLOSSA_STATE_DIR` | co-located with corpus | Local directory holding `.glossa/` state. |
| `GLOSSA_CONFIG` | — | Path to a TOML deployment config file (`--config`). |
| `GLOSSA_MCP_TRANSPORT` | `stdio` | `stdio` \| `streamable-http` (`kb mcp --transport`). |
| `GLOSSA_MCP_BIND` | `127.0.0.1:8080` | Bind address for `streamable-http`. |
| `GLOSSA_MCP_TOKEN` | unset (unauthenticated) | Bearer token guarding `/mcp`. |
| `GLOSSA_MCP_INSECURE` | `false` | Override the non-loopback+no-auth startup refusal. Takes `true`/`false`. |
| `GLOSSA_MCP_SESSION_IDLE_SECS` | `0` (disabled) | Idle-session timeout for `streamable-http`. |
| `GLOSSA_MCP_REQUEST_TIMEOUT_SECS` | `120` | Request timeout on `/mcp`. |
| `GLOSSA_MCP_MAX_BODY_BYTES` | `4000000` (4 MB) | Body size limit on `/mcp`. |
| `GLOSSA_MCP_MAX_CONCURRENCY` | unset (off) | Opt-in cap on in-flight `/mcp` requests; the `(n+1)`-th is shed with `503`. |
| `GLOSSA_MCP_RATE_LIMIT_PER_SEC` | unset (off) | Opt-in per-IP token-bucket rate limit. |
| `GLOSSA_MCP_MAX_CONNECTIONS` | unset (off) | Opt-in cap on concurrently open connections. |
| `GLOSSA_MCP_MAX_HANDSHAKES` | `256` | *(`tls` feature build)* Pre-auth TLS handshake concurrency bound; always on, not opt-in. |
| `GLOSSA_MCP_TLS_HANDSHAKE_TIMEOUT_SECS` | `10` | *(`tls` feature build)* Per-handshake timeout. |
| `GLOSSA_TLS_CERT` | — | *(`tls` feature build)* PEM certificate chain path. |
| `GLOSSA_TLS_KEY` | — | *(`tls` feature build)* PEM private key path. |
| `GLOSSA_TLS_CLIENT_CA` | — | *(`tls` feature build)* PEM client-CA path (enables mTLS). |
| `GLOSSA_READ_RETRIES` | `3` | Max retry attempts for a transient corpus-read failure. |
| `GLOSSA_READ_RETRY_BACKOFF_MS` | `200` | Base retry backoff (doubles each attempt). |
| `GLOSSA_FRESHEN_DEADLINE_MS` | `3000` | Wall-clock budget for the awaited freshen walk+reindex on the read path. |
| `GLOSSA_MIN_RESCAN_MS` | `2000` | Minimum spacing between freshen stat-walks (absorbs SMB/NFS attribute-cache lag). |
| `GLOSSA_NO_WATCH` | unset (watcher on) | Suppress the filesystem watcher in a build that has one. Also `kb mcp --no-watch`. Accepts `1`/`true`/`yes`/`on`; anything else, including an unparsable value, leaves it on. |
| `GLOSSA_SEARCH_REFRESH_MS` | `3000` | How long `search` waits for a stale hit to be re-indexed before dropping it and answering from the rest. Also bounds how long the indexing worker spins for a peer process's `index.lock`. |
| `GLOSSA_READ_REFRESH_MS` | `60000` | How long `read`, `get_source_file` and the `index` tool wait for the one document they were asked for. Much larger than the search budget: there is nothing else to answer with, so giving up means serving the previously indexed text with a caveat. |
| `RUST_LOG` | `info,tantivy=warn,pdf_oxide=error` | `tracing`-style log-level filter. Reloadable at runtime — see [security-and-operations.md](security-and-operations.md#reliability--lifecycle). |
| `GLOSSA_LOG_FORMAT` | text | `json` emits one JSON object per line (SIEM/log pipeline); anything else is human-readable. |
| `GLOSSA_VISION` | `false` | Env form of `--vision` — enable image output in `read`. |
| `GLOSSA_SOURCE_FILE` | `false` | Env form of `--source-file` — enable the `get_source_file` tool. |

`GLOSSA_NO_IMAGE` also exists as the env form of `-N/--noimage`. It is **not** a no-op: it is a
veto over `--vision`/`GLOSSA_VISION` — `--vision` with `GLOSSA_NO_IMAGE` set still leaves images
off. It is not listed above as a knob to reach for because the flag is hidden and deprecated, but a
leftover `GLOSSA_NO_IMAGE` in a service environment silently disables `--vision` with nothing in
the startup output to say so — check it first if `--vision` appears to do nothing.

Two retrieval-tuning env vars are corpus-level, not server-level: `GLOSSA_PPR_SIM_WEIGHT` and
`GLOSSA_PPR_SPINE_WEIGHT` (plus `GLOSSA_PPR_BRIDGE`). They override the matching `[retrieval]`
keys in the corpus's `ontology.toml` — see [Corpus config (`ontology.toml`)](#corpus-config-ontologytoml)
below and [graph-and-ontology.md § Retrieval tuning](graph-and-ontology.md#retrieval-tuning).

## Corpus roots and document keys

A document's **key** — the identifier the index stores, that search results reference, and that a
graph node's grounding (`source_path`) points at — is its path **relative to the corpus root**,
not its absolute filesystem path. Keys are **bare by default** — no label prefix — and a label
appears only when you opt into one via `--root`:

- **Discovery** — no path given; `kb` walks up from the current directory to find `.glossa/` — keys
  come out **label-free**: `manual.pdf`, `guide/intro.pdf`.
- **A positional path** — `kb index /data/plc` — is exactly the same as discovery rooted at that
  path: keys are still **label-free**: `manual.pdf`, `guide/intro.pdf`.
- **`--root PATH`** — attaches a corpus as a *named* root, auto-labeled from the path's basename —
  keys come out prefixed: `plc/manual.pdf`, `plc/guide/intro.pdf`. `--root LABEL=PATH` sets the
  label explicitly instead of deriving it from the basename. This exists for multi-root setups and
  network/shared corpora where a stable, explicit name matters more than brevity.

### Renaming a label

**Renaming a root's label costs no reindex.** Change `plc` to `controllers` in the configuration
and the next pass *migrates* the corpus instead of rebuilding it: every document key, every graph
row, the notes mirror and the manifest are rewritten from `plc/` to `controllers/`, and not one
file is re-read. The pass then reports every document as `unchanged`. Nothing becomes ungrounded —
the reasoning layer's grounding moves with its documents, so `kb graph doctor --relink` has nothing
to do.

These changes are **not** renames, and each is reconciled as what it is:

- **Switching a corpus between bare addressing (discovery or a positional path) and labeled
  addressing (`--root`)**, in either direction — `manual.pdf` ↔ `plc/manual.pdf`. A bare key has no
  prefix at all, so there is nothing to tell a key that has already been migrated from one that has
  not, and an interrupted migration could not be resumed safely. Every other rename is restartable
  precisely because its old prefix stops matching once a key has moved. This one still costs a full
  reconciliation, so pick bare or labeled addressing for a corpus and stay with it.
- **Pointing an existing label at a different directory** — the label is the same, the documents
  are not. The old directory's documents are removed and the new one's are indexed.
- **Adding a second label to a path that keeps its first** — that is a new root.
- **Swapping two labels, or splitting one path across two labels** — ambiguous by construction, so
  neither is read as a rename.
- **A label that is not a single path segment** (`/`, `\`, `..`, a leading separator) — rejected where
  a label is born, because a label is joined onto real directories.

Only the label moves. **Renaming the DIRECTORY a label points at is a different change** — the
relative paths beneath it are unchanged, so its keys are unchanged, but the identity recorded for
that label is not, and the pass reconciles it as a re-point.

**Multiple roots** each need a distinct label — a key is `label/relpath` — since two roots sharing
a label would collide on the same keys.

## Config-file keys (`--config` TOML)

The `--config <path>` file (also `GLOSSA_CONFIG`) holds the base settings for one deployment
**role** — one file can drive both `kb index` (reads `[corpus]` only) and `kb mcp` (reads every
section). Unknown sections/keys are rejected at load time (a typo fails closed, not silently
ignored). The canonical, fully-annotated example is
[deploy/glossa.toml](deploy/glossa.toml) — this table maps each key to its flag/env equivalent
rather than duplicating the file.

| Section.key | Flag / env equivalent |
|-------------|------------------------|
| `[corpus].roots` | `--root` / `GLOSSA_ROOTS` |
| `[corpus].state_dir` | `--state-dir` / `GLOSSA_STATE_DIR` |
| `[server].transport` | `--transport` / `GLOSSA_MCP_TRANSPORT` |
| `[server].bind` | `--bind` / `GLOSSA_MCP_BIND` |
| `[server].session_idle_secs` | `--session-idle-secs` / `GLOSSA_MCP_SESSION_IDLE_SECS` |
| `[server].allowed_hosts` | `--allowed-host` (repeatable) |
| `[server].insecure` | `--insecure` / `GLOSSA_MCP_INSECURE` |
| `[server].auth_token` / `[server].token` | **Rejected.** The token is env/flag only — see the secret rule above. |
| `[tls].cert` | `--tls-cert` / `GLOSSA_TLS_CERT` *(requires `tls` feature build; an unrecognized `[tls]` section in a non-`tls` build fails to load)* |
| `[tls].key` | `--tls-key` / `GLOSSA_TLS_KEY` |
| `[tls].client_ca` | `--tls-client-ca` / `GLOSSA_TLS_CLIENT_CA` |
| `[limits].request_timeout_secs` | `GLOSSA_MCP_REQUEST_TIMEOUT_SECS` |
| `[limits].max_body_bytes` | `GLOSSA_MCP_MAX_BODY_BYTES` |
| `[limits].max_concurrency` | `GLOSSA_MCP_MAX_CONCURRENCY` |
| `[limits].rate_limit_per_sec` | `GLOSSA_MCP_RATE_LIMIT_PER_SEC` |
| `[limits].connection_cap` | `GLOSSA_MCP_MAX_CONNECTIONS` |
| `[limits].max_handshakes` | `GLOSSA_MCP_MAX_HANDSHAKES` *(`tls` feature build)* |
| `[retrieval].read_retries` | `GLOSSA_READ_RETRIES` |
| `[retrieval].read_retry_backoff_ms` | `GLOSSA_READ_RETRY_BACKOFF_MS` |
| `[retrieval].freshen_deadline_ms` | `GLOSSA_FRESHEN_DEADLINE_MS` |
| `[retrieval].min_rescan_ms` | `GLOSSA_MIN_RESCAN_MS` |
| `[retrieval].freshen_duty_pct` | `GLOSSA_FRESHEN_DUTY_PCT` |
| `[retrieval].watch` | `GLOSSA_NO_WATCH` (polarity flipped: `watch = false` ⇒ `GLOSSA_NO_WATCH=true`) / `kb mcp --no-watch` |
| `[logging].format` | `GLOSSA_LOG_FORMAT` |
| `[logging].level` | `RUST_LOG` (env still overrides the file) |

**No hot reload.** The file is read once at startup (and by each one-shot `kb index` run). A
structural change (roots, `state_dir`, `bind`, `transport`, TLS paths) needs a process restart —
it is not part of the `SIGHUP` reload path (which covers only the log-level file, a forced
freshen, and re-reading TLS cert/key/client-CA bytes in a `--features tls` build).

## Freshness latency, and the inotify watch limit

The index is kept current by a background pass that walks the corpus directories and re-extracts
what moved. Two settings govern how quickly an edit becomes searchable.

**`[retrieval].freshen_duty_pct`** (default 2) is the share of wall time those passes may occupy.
The interval between them is derived from it, so raising it shortens the interval proportionally
and costs that share. The default puts a large corpus on the one-hour ceiling, which matches the
usual practice for a scheduled full scan. Raise it only when every corpus root is a network share:
a filesystem watcher cannot serve one, so the scan period is the only lever there. On a local root
a watcher gives seconds instead, which is the better trade.

**A watcher**, in a build with the `watch` feature, makes an edit under a LOCAL root pull the next
pass in rather than waiting out the interval. It is off by default as a cargo feature, but **every
Linux and Windows release artifact is built with it**; the macOS rows are not, because the
filesystem classifier has no macOS arm and would report a plainly local disk as unrecognised. A
build without the feature says so on startup — "filesystem watching is not compiled into this
build" — rather than staying silent, which would be ambiguous with a build that has it and found
no watchable root. A host embedding the library takes the feature itself (see
[embedding.md](embedding.md)). Network roots are
never watched — notifications are not delivered reliably over SMB or NFS, and partial delivery is
worse than none because it looks like it works. The startup log says which roots are watched and
which are not.

**Turning the watcher off: `kb mcp --no-watch`, `GLOSSA_NO_WATCH=true`, or `[retrieval].watch =
false`** (flag beats env beats file, as everywhere else). This is not a performance knob. When
nothing changes the watcher costs nothing per second — it is a thread asleep on a channel, with no
polling — and on Windows it is one handle per root however large the corpus. The one real cost is
on Linux, where inotify takes **one watch per directory** out of `fs.inotify.max_user_watches`, a
budget the whole *user* shares: the corpus measured here has 62 313 directories, and a root that
cannot be registered in full is dropped with the warning below, which protects glossa and not the
neighbouring process that wanted those watches. So turn it off when the budget is contested, or
when a corpus is published static and you would rather the deployment hold still. The scheduled
pass is untouched either way — correctness is its job, and the watcher only buys latency — and a
build with the watcher suppressed says so on startup rather than going quiet, because "no line
about watching" must never be one of the answers.

### The watch limit is a Linux concern, and only Linux

On Linux a recursive watch registers **one watch per directory**, against
`fs.inotify.max_user_watches`. A root with more directories than that limit allows is reported as
not watched and left to the scheduled pass — index freshness is unaffected, only the delay before
an edit is noticed. The warning names the current limit and how many watches the root needed.

To see the current limit — no tool and no privilege required:

```
cat /proc/sys/fs/inotify/max_user_watches
```

To raise it for the current boot:

```
sudo sysctl -w fs.inotify.max_user_watches=524288
```

To persist it, write the same setting to a `.conf` file your distribution's sysctl reads —
`/etc/sysctl.d/` on systemd distributions, `/etc/sysctl.conf` on older ones. **Follow your
distribution's own convention for the filename**; the mechanisms differ and this document does not
guess. On a systemd distribution:

```
echo 'fs.inotify.max_user_watches = 524288' | sudo tee /etc/sysctl.d/60-glossa-inotify.conf
```

Each watch consumes non-swappable kernel memory — approximately 1 KiB per watch by the commonly
documented figure, so a 60 000-directory root is on the order of 60 MiB. That figure is not one we
have measured; it is here so an operator raising the limit knows they are buying kernel memory.

**On Windows there is nothing to configure.** `ReadDirectoryChangesW` watches a whole subtree
through a single handle, so there is no per-directory count to exhaust. Its failure mode is a
buffer overflow under a high rate of change, which the engine logs and the scheduled pass covers.

## Precedence + secret rule

Per-setting precedence is **flag > env > file > default**, as stated above. The one setting
exempt from "file" as a valid source is the bearer token: it is **env/flag only**, and a config
file that tries to set it fails to load rather than being silently ignored. See
[security-and-operations.md](security-and-operations.md) for the full authentication, TLS, and
hardening picture this configuration surface supports.

## Corpus config (`ontology.toml`)

The deployment `--config` file above is server-role settings. Retrieval and answer-grounding
tuning instead live **per corpus** in that corpus's `ontology.toml` (under its `.glossa/`), read by
both `kb` and the `kbx` toolkit. Every key below is optional; an unset key falls back to the
built-in engine default. The matching env vars (where listed) override the file for one-off sweeps.

### `[retrieval]`

| Key | Values / default | Meaning |
|-----|------------------|---------|
| `sim_weight` | float ≥ 0 · default `0.1` | PPR transition weight of a mechanical `SIMILAR` edge relative to a reasoning edge (`1.0`). Lower = leaner similarity mass (suits a stronger reader); higher = heavier (suits a weaker reader). Env `GLOSSA_PPR_SIM_WEIGHT`. |
| `spine_weight` | float ≥ 0 · default `1.0` | PPR transition weight of a reasoning-spine (`Chaining`-role) edge relative to a plain reasoning edge (`1.0`, a no-op). `> 1.0` boosts the spine so a load-bearing bridge edge isn't diluted by out-degree against grounding/descriptive edges. Env `GLOSSA_PPR_SPINE_WEIGHT`. |
| `bridge` | `"off"` \| `"geomean"` · default `"off"` | Dual-seed combination mode for composed PPR (query-time seeding only). Env `GLOSSA_PPR_BRIDGE`. |
| `search_limit` | integer > 0 · default unset | How many hits a `search` that names no `limit` returns — the depth the **reader** sees. Unset ⇒ 50, for both the agent `search` tool and `kb search` (one shared default — see `DEFAULT_SEARCH_LIMIT`). `[rerank].pool_size` is a different knob: how deep the cross-encoder pools *behind* this, so pooling 200 to hand the reader 20 is a normal configuration. `kbx eval fcr` measures at this depth unless `--k` overrides it. Env `GLOSSA_SEARCH_LIMIT`. |

### `[verify]` — answer-grounding gate

The model-free grounding verifier behind the `verify` MCP tool. It stays withheld until it is both
enabled here and has a calibrated threshold.

| Key | Values / default | Meaning |
|-----|------------------|---------|
| `enabled` | bool · default `false` | Turn the gate on. |
| `mode` | `"ac"` \| `"nli"` \| `"combined"` · default `"ac"` | How the lexical/anomaly ("AC") and NLI verdicts combine. |
| `[verify.threshold]` | `single`, `multi` floats | Calibrated grounding thresholds by hop bucket; an unset table (or field) means uncalibrated — the gate abstains rather than guess. Legacy location, superseded by `[verify.ac.threshold]` when present. |
| `[verify.ac.threshold]` | `single`, `multi` floats | The AC verifier's own threshold table (preferred over `[verify.threshold]`). |
| `[verify.nli.threshold]` | `single`, `multi` floats | The NLI verifier's thresholds by bucket, as `P(entailment)`. Written by `kbx eval calibrate`. **Unset on a corpus whose `mode` asks for NLI falls back to conservative defaults (single 0.90, multi 0.95) rather than leaving the mode inert** — it used to need BOTH values before the gate would consult NLI at all, so an uncalibrated corpus silently ran AC-only. The defaults are a prior, not a measurement: they err toward abstaining, `kbx nli check` labels them `DEFAULT, not calibrated`, and the gate says so once per process. Multi-hop entailment measured near chance in our own evaluation, which is why its default is the stricter of the two and why a multi-hop corpus should calibrate. |

### `[verify.nli]` — NLI support-verifier

| Key | Values / default | Meaning |
|-----|------------------|---------|
| `scorer` | `"in_process"` \| `"http"` | NLI scorer: `in_process` loads the model in this process; `http` offloads scoring to a remote `kbi` inference server (see `endpoint` below). Unset ⇒ no scorer ⇒ AC-only. **`http` needs a binary built with the `http-scorer` feature** — every engine row carries it, the engine-less `none` row deliberately does not, and there the setting does nothing (the binary says so on the first search). |
| `model_dir` | path | Exported NLI model directory (`in_process` scorer only). |
| `entail_index` | integer | Softmax index of the entailment class in the model's output (model-export-specific). |
| `device` | `"cpu"` \| `"cuda"` \| `"directml"` \| `"coreml"` \| `"rocm"` \| `"vitisai"` · default `"cpu"` | Compute device for the `nli-ort` engine (`in_process` only). A single value with automatic CPU fallback (e.g. `"cuda"` runs on GPU, falling back to CPU if it can't initialize). Unknown names fall through to ORT's implicit CPU EP. A GPU device works only in a build that compiled that provider in. `"vitisai"` is the AMD XDNA2 NPU — see the note below it. |
| `gpu_id` | integer · default unset | GPU device id the CUDA/DirectML/ROCm provider binds to; unset ⇒ the provider's default device. Rejected outright with `device = "vitisai"`, which binds the one NPU and has no device selector. |
| `gpu_mem_mb` | integer · default unset | GPU arena memory cap (MB) for the provider, so NLI can share a GPU with an LLM. Effective on CUDA; ROCm honors only arena growth; DirectML/CoreML expose no memory option. Rejected outright with `device = "vitisai"`, which exposes none. |
| `vitisai_cache` | path · default `<corpus>/.glossa/vitisai-cache` | Where the VitisAI provider keeps compiled subgraphs. Compiled once per graph signature at session creation, so a cache that does not survive a restart costs that compile every time. Env `GLOSSA_VERIFY_NLI_VITISAI_CACHE`. |
| `batch_tokens` | integer > 0 · default unset | Per-batch token budget for this engine's session (`in_process` only); see the note under `[rerank]` — it ADDS UP with the reranker's. Validated at load. Env `GLOSSA_VERIFY_NLI_BATCH_TOKENS`. |
| `intra_threads` | integer > 0 · default unset | ONNX Runtime intra-op threads for this engine's session (`in_process` only). Unset ⇒ the engine default of 1. Env `GLOSSA_VERIFY_NLI_INTRA_THREADS`. |
| `endpoint` | URL · default unset | `scorer = "http"` only: base URL of the remote `kbi` server (e.g. `https://gpuhost:8071`). Env `GLOSSA_VERIFY_NLI_HTTP_ENDPOINT`. |
| `timeout_ms` | integer · default `5000` | `http` per-call timeout in milliseconds. Env `GLOSSA_VERIFY_NLI_HTTP_TIMEOUT_MS`. |
| `api_key` | string · default unset | `http` optional Bearer token for the remote server. Env `GLOSSA_VERIFY_NLI_HTTP_API_KEY`. |

> **Migrating from the old keys (≥ 0.5.2):** the pre-0.5.2 keys `execution_providers` (a list),
> `ep_device`, and `ep_mem_limit_mb` were renamed to `device` (a single value), `gpu_id`, and
> `gpu_mem_mb`. There is **no back-compat** — an old key is silently ignored and the engine falls
> back to CPU (`kbx nli check` shows `ep_active = cpu (no GPU EP configured)`). Rename them in each
> corpus's `.glossa/ontology.toml`: `execution_providers = ["cuda", "cpu"]` → `device = "cuda"`
> (the CPU fallback is automatic), `ep_device = N` → `gpu_id = N`, `ep_mem_limit_mb = N` →
> `gpu_mem_mb = N`. The same rename applies to `[rerank]`.

> **`device = "vitisai"` — the AMD XDNA2 NPU (Ryzen AI).** Ships in the `rocm` archive, which
> bundles no runtime: point `ORT_DYLIB_PATH` at AMD's own `libonnxruntime.so` from the Ryzen AI
> package and let `RYZEN_AI_PATH` be set (the package's `/etc/profile.d/ryzen-ai-runtime.sh` does
> it), which is where `vaip_config.json` is found — or name that file directly with
> `GLOSSA_VERIFY_NLI_VITISAI_CONFIG`, which is the way out if a future Ryzen AI release moves the
> `voe-4.0-linux_x86_64` directory the derived path contains. Linux only.
>
> Four things are required and three of them fail quietly:
>
> - **firmware ≥ 1.1.x.** On the 1.0.0.166 that distributions still ship, the provider registers,
>   the session builds, the command goes to the NPU and never comes back — and `dmesg` says nothing
>   at all. `kbx nli check` prints `npu_firmware` for exactly this reason.
> - **`--ulimit memlock=-1:-1`** in a container, or XRT fails to map its 64 MiB with `EAGAIN`.
> - **`XILINX_XRT=/opt/xilinx/xrt`**, or the provider announces "XRT is not installed … generates
>   model binaries only" and silently skips execution. `LD_LIBRARY_PATH` alone does not satisfy it.
> - a `vitisai_cache` that survives restarts, or every start recompiles the graph.
>
> `kbx nli check --device vitisai --json` reports `ep_active` and `npu_firmware`. `ep_active`
> distinguishes "not compiled in", "failed to register" and "registered" — but `registered` is not
> proof that a subgraph landed on the NPU; only ORT's own `Actually running on NPU <n>` INFO line
> knows how many did. Set `GLOSSA_ORT_LOG_INFO=1` to see it (hundreds of lines per session, so it
> is off by default): that number, not the label, is what says the accelerator is doing work.

### `[rerank]` — cross-encoder reranker

Reorders the fetched candidate pool with a cross-encoder; off unless explicitly enabled. Written by
`kbx rerank set`. Mirrors `[verify.nli]`'s device/http knobs.

| Key | Values / default | Meaning |
|-----|------------------|---------|
| `enabled` | bool · default `false` | Turn reranking on. Env `GLOSSA_RERANK_ENABLED`. |
| `scorer` | `"in_process"` \| `"http"` | `in_process` loads the cross-encoder locally; `http` offloads to a remote `kbi` server (`endpoint` below). **`http` needs a binary built with the `http-scorer` feature** — every engine row carries it, the engine-less `none` row deliberately does not, and there the setting does nothing (the binary says so on the first search). |
| `model_dir` | path | Cross-encoder ONNX model dir (`in_process` only). |
| `pool_size` | integer · default `50` | How many fetched candidates to rerank; set larger than the search limit to pool deeper. Env `GLOSSA_RERANK_POOL_SIZE`. |

**What the cross-encoder is given.** Each candidate is scored as its own provenance followed by its
text: `<folder> / <folder> / <file stem>`, then ` > <location>` when the chunker recorded one — a
heading breadcrumb for Markdown, Office and a PDF whose author wrote a bookmark tree, a row range
for CSV, `(image)` for an image indexed by name — then a blank line, then the chunk body **verbatim**. The body is never altered: `read`,
snippets and offsets all resolve to the stored text, and this string exists only to be scored. The
provenance is there because a page-per-chunk PDF otherwise reaches the scorer as bare prose with no
hint of which manual it belongs to; it is measurably worth a few points of retrieval coverage, and
the model reads the prefix's topic rather than its mere presence, which is why it is always the
hit's own path and never a default.

| `device` / `gpu_id` / `gpu_mem_mb` | as in `[verify.nli]` | Compute device + GPU knobs (`in_process`). Same single-value/auto-CPU-fallback semantics + the same migration from the old `execution_providers`/`ep_*` keys. `"vitisai"` works here too, with the same four requirements as the verifier's. |
| `vitisai_cache` | path · default `<corpus>/.glossa/vitisai-cache` | Where the VitisAI provider keeps this model's compiled subgraphs. Shares the verifier's directory on purpose — the provider keys its contents by graph signature, so two models coexist and an operator has one path to mount. Env `GLOSSA_VERIFY_NLI_VITISAI_CACHE` (one variable for both). |
| `batch_tokens` | integer > 0 · default unset | Per-batch token budget (`in_process` only). A batch fills while `rows × longest_row ≤ batch_tokens`, so short passages batch more densely than full-length ones. Unset ⇒ the engine default. A configured budget is validated at load: a size the device cannot take fails there, naming the number, rather than on the first query. Env `GLOSSA_RERANK_BATCH_TOKENS`. |
| `intra_threads` | integer > 0 · default unset | ONNX Runtime intra-op threads for this engine's session (`in_process` only). Unset ⇒ the engine default of 1. Env `GLOSSA_RERANK_INTRA_THREADS`. |
| `endpoint` / `timeout_ms` / `api_key` | as in `[verify.nli]` | `scorer = "http"` remote endpoint, timeout, and optional Bearer key. Env `GLOSSA_RERANK_HTTP_ENDPOINT` / `_TIMEOUT_MS` / `_API_KEY`. |
| `backend` | `"tei"` \| `"vllm"` \| `"llamacpp"` \| `"kbi"` \| `"jina"` \| `"cohere"` · default `"kbi"` | `scorer = "http"` only: which reranker server sits behind `endpoint`. You name the **server you run**; the client picks the wire shape for you — `tei` and our own `kbi` → TEI `{query, texts}` → bare `[{index, score}]`; `vllm` / `llamacpp` / `jina` / `cohere` → Jina/Cohere `{query, documents}` → `{results:[{index, relevance_score}]}`. `jina`/`cohere` are generic aliases for any other Jina-compatible server. A typo is rejected (fail-open to plain BM25), not silently mis-sent. Env `GLOSSA_RERANK_HTTP_BACKEND`. |
| `model` | string · default unset | `scorer = "http"` Jina-family backends only: the served-model name. **vLLM requires it** (set it to the model you served, e.g. `sshalimov04/ru-reranker-edge-150m`); `llamacpp`/`kbi` ignore it and it is omitted from the request when unset. Env `GLOSSA_RERANK_HTTP_MODEL`. |

**`batch_tokens` and `intra_threads` are half of a pair each.** The reranker and the NLI gate take
them independently, and both add up on a shared machine: an ONNX Runtime arena never returns a
batch's peak, so two configured budgets cost their **sum** in resident GPU memory and keep costing
it for the life of the process, and two thread counts oversubscribe the same cores. Setting one is
setting half of something. Both are also `in_process` only — for every `scorer = "http"` backend
the batching and threading belong to that server, and a value set here says so on stderr rather
than being silently ignored. `GLOSSA_NLI_BATCH_TOKENS` remains a blunt override that moves BOTH
engines at once; the per-engine variables above are the sharp ones and win over it.

**Measuring the budget: `kbx rerank fit` / `kbx nli fit`.** The right value is a property of the
card, the driver and the model, not of glossa — on one 8 GB card, going from one row per batch to
eight measured **7.8×** on DirectML and **1.22×** on CUDA, and both curves are non-monotonic (CUDA's
NLI gate reads slower at 16 rows than at 8, and faster again at 32). So instead of a baked constant,
`fit` measures it where it will run: it waits for the device to stop moving (cold it is ~3× slower
than under sustained load, and it recovers after idling, so an unsettled sweep reports its own
ordering as a gradient), sweeps doubling sizes up to `--max-rows`, and recommends **the smallest
size within `--tolerance` of the best** — not the fastest one, because an arena never gives a peak
back, so 3% more speed for twice the resident memory is a bad trade made silently. It prints two
numbers, the recommendation and the other engine's configured budget, since the device pays their
sum; and when the total gain is small it says batching does not pay here rather than recommending a
number. `fit` prints, `set --batch-tokens N` writes. `kbi` has the same sweep as `kbi fit`, plus
`kbi --fit` which measures at startup (after the socket binds, while `/health` is still 503) and
serves at what it found without writing anything.

What a fit **cannot** do, stated so the number is not over-trusted: it cannot measure its own
memory (ORT exposes no capacity query — time is measurable in-process, footprint is not, which is
why `--max-rows` is the operator's cap on what the measurement itself costs); it cannot measure
contention (the neighbour model is resident but idle, which is not the state a busy deployment is
in); and it does not transfer to another card, driver, precision or model — which is the reason it
is a command rather than a default. It refuses rather than guesses in two cases: a remote scorer
(batching is that server's, so tune it there) and a GPU provider that did not actually bind (loading
is fail-open, so that session is on CPU — where the answer is known and a cross-encoder pool is a
thermal hazard).

**Two normalized readings on every search hit.** Beside the engine's native `score`, every hit
carries `rel_bm25` and `rel_rerank` in the `search` **trace** and in the `RankedHit` that retrieval
hands its callers. The agent's own reply is unchanged — one line per hit, as before.

- `rel_bm25` is the hit's BM25 score as a fraction of the best BM25 score in the list that query
  produced, so the best hit reads `1.0` and the rest are proportional. It is **relative**: it orders
  hits within one list and says nothing about absolute relevance or about another query's list. A
  filtered or trimmed list keeps the values the full pool gave it and may therefore hold no `1.0`.
- `rel_rerank` is present only when a reranker scored the list, and only when that reranker's
  numbers are raw logits: it is `sigmoid(logit)`, the model's own probability that the chunk is
  relevant — **absolute**, comparable across queries, and what a threshold would be calibrated
  against. It is computed here, by one function, for every logit source: the in-process engine,
  TEI and `kbi` (we request `raw_scores: true`), vLLM (we request `use_activation: false`) and
  llama.cpp (its server returns the classification head's raw output). `cohere` and `jina` return a
  score they normalized and offer no raw option, so hits from them carry no `rel_rerank` — the
  order is unaffected, and a line on stderr says so once.

Neither field changes the order of hits or the printed `score`. They exist so that MMR, a rerank
threshold and a BM25-plus-rerank blend — none of which this version ships — can be built on one
scale.

**All three are read once, when the session loads.** Changing one afterwards does not affect a
process that is already running — the batch budget is part of the session's identity (it is in the
model cache key) and the session is built around it, so a value re-read per call would have
described something the engine was no longer doing. Restart to change it. This is a deliberate
change from the earlier behaviour, where `GLOSSA_NLI_BATCH_TOKENS` was consulted on every rerank
call and appeared to be live while the session underneath it was not.

The reranker `/rerank` endpoint is interoperable across servers: point `endpoint` at a
[Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) (`backend = "tei"`),
[vLLM](https://docs.vllm.ai) (`backend = "vllm"`, plus `model`),
[llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server --embedding --pooling rank`
(`backend = "llamacpp"`), or our own `kbi` (`backend = "kbi"`, the default). Response order is
remapped back to input order regardless of backend. (NLI grounding — `[verify.nli]` — stays on the
TEI `/predict` or `kbi` protocol; only the reranker is multi-backend.)

#### `device = "directml"` and reshape-heavy exports

DirectML's `Reshape` kernel rejects some target shapes that are computed at run time and still
carry the `-1` placeholder — in particular the attention head-split, where the `-1` sits on an
interior dimension. Cross-encoders exported by recent PyTorch build that reshape exactly that way,
`Concat(Shape(ids, start=0, end=1), Shape(mask, start=1, end=2), [-1], [64])`, so such a model
loads, reports `ep_active = directml (initialized)`, and then fails on the first forward with

```
Non-zero status code returned while running Reshape node ... DmlExecutionProvider ... 80070057
```

No session setting avoids it (every graph-optimization level and either memory-pattern mode fail
identically); the CUDA and CPU providers run the same file without complaint. The fix is in the
model: in the shape `Concat` feeding each attention reshape, substitute the `-1` with the dimension
it stands for — a fixed feature dimension, so the scores do not change — and re-save. Give each
substitution its own initializer: the `[-1]` tensor is shared across the graph and is also used as
a `Slice` bound, which editing in place would corrupt. `kbx rerank check --device directml` is the
one-command test, and it exits non-zero on the failure rather than reporting a ready engine.

Repairing the export makes DirectML *work*; it does not make it fast. On the same card a
cross-encoder pool drives DirectML to roughly a quarter of the device utilization CUDA reaches, so
where a CUDA build is available it stays the reranking path — DirectML is the fallback for hardware
that has no CUDA at all.

## Eval-harness config (`lab.toml`)

The `kbx` eval/train toolkit reads its own `lab.toml`. Two knobs worth calling out here:

- **Per-endpoint `headers`.** Each `[model]` / `[judge]` / `[bridge]` endpoint may carry a
  `headers` table of extra request headers sent with every call to that endpoint. A value may
  contain the `${{session}}` placeholder, which is substituted per call with the active trace/episode
  session id (for gateways that require a prompt-cache / session header, e.g. OpenCode's
  `x-opencode-session`). If no session is available to fill it, that header is dropped rather than
  sent with a literal placeholder; headers without the placeholder pass through unchanged.
- **`[tuning] reasoning_only`.** A reasoning-scope **allowlist** for graph construction: when
  non-empty, `kbx build` mines only documents whose corpus-relative path contains one of these
  substrings (its inverse, `reasoning_exclude`, is a denylist, and exclude wins over only). It
  merges with the `--only` CLI flag. Use it when the support docs are few enough that listing them
  is shorter than excluding every reference doc.

## See also

- [cli-reference.md](cli-reference.md) — every flag these variables mirror
- [deploy/glossa.toml](deploy/glossa.toml) — annotated example config covering every section
- [deploy/mcp-server.md](deploy/mcp-server.md) — deployment topology and the config file in context
- [security-and-operations.md](security-and-operations.md) — auth, TLS, hardening, observability
