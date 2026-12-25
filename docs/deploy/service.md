# Install glossa as a service

Run `kb mcp` in the background so agents connect over HTTP without spawning a new process each session.

**Prerequisite:** install `kb` from a [GitHub Release](../install.md) or use the platform scripts below (they download the release for you).

## What gets installed

| Component | Purpose |
|-----------|---------|
| `kb` binary | `/opt/glossa/bin/kb` (Linux), `Program Files\glossa` (Windows), `/usr/local/glossa/bin/kb` (macOS) |
| Corpus directory | Your documents (you choose the path) |
| `.glossa/` | Index + graph inside the corpus dir (created by initial `kb index`) |
| MCP server | `streamable-http` on loopback by default (`127.0.0.1:8080/mcp`) |

Default profile in the install scripts is **`reader`** (query-only tools). Use **`editor`** if the service should expose graph write tools.

## Native install (recommended) — `kb mcp service`

`kb` installs and manages itself as an OS service, cross-platform, with no external `sc.exe` / unit
files: **Windows** via the Service Control Manager programmatically, **Linux** via a generated
`systemd` unit (`Type=notify`). Run **elevated** (Administrator / `sudo`) — a non-elevated run prints
a clear "run elevated" message.

```bash
# Register (auto-starts on boot); transport is ALWAYS streamable-http (no --transport flag by design).
kb mcp service install --service-name glossa-editor <corpus> \
    --profile editor --bind 127.0.0.1:8081 \
    --allowed-host kb.example.com --allowed-host 127.0.0.1 \
    --vision \
    --source-file
# --vision       enable image output in `read`; add --dedup for the anti-loop guard
# --source-file  expose `get_source_file` (hands back the original file, not extracted text)
# Also available, left off above:
# --no-graph                serve without the graph tools
# --trace                   log every tool call to <root>/.glossa/traces/*.jsonl
# --session-idle-secs 900   drop an idle MCP session; 0 disables
# --insecure true           only to allow a non-loopback bind with no authentication

kb mcp service start   glossa-editor
kb mcp service status  glossa-editor      # → Running
kb mcp service stop    glossa-editor
kb mcp service uninstall glossa-editor
```

- **What lands in the command line:** exactly the serve args you passed, so `systemctl cat
  <unit>`'s `ExecStart` is a command line you could run by hand. The Windows SCM entry additionally
  carries `--windows-service --service-name <name>`, which is how an SCM-launched process knows to
  attach to the service control handler; a systemd unit must not carry it (it would also turn off
  the SIGHUP reload handler), and before 0.5.8 it was baked into the unit by mistake.
- **Multiple corpora from one binary:** repeat `install` with distinct `--service-name` + `--bind`.
- **Config parity with `kb mcp`:** the global `--config <role.toml>`, `--root label=path` (repeatable,
  in place of the positional `<corpus>`), and `--state-dir <dir>` all work here and are baked into the
  service command — a service is configured exactly like a direct `kb mcp` invocation.
- **The surface mirrors `kb mcp`:** every option of the serving command is accepted here, so an
  interactive command line converts to a service unchanged. `--transport` defaults to
  `streamable-http`; naming `stdio` installs a service with no client or stdin under the
  SCM/systemd — it will start and stop — and `install` says so before doing it. `--auth-token` is
  the exception: it is accepted by the parser and then refused, because a service's command line is
  readable by every local account, so installing a token value would disclose it for the life of
  the service. Use `--auth-token-file`, which bakes only the path.

### Inference server (`kbi service`)

The GPU inference server ships as `kbi` (in the GPU-execution-provider release artifacts). It installs
the same way, but as a **top-level** subcommand (kbi is single-purpose), and the serve flags are passed
after `--`:

```bash
kbi service install --service-name glossa-scorer -- \
    --rerank-repo metalmon80/bge-reranker-v2-m3-en-ru-onnx --device cuda --bind 127.0.0.1:8071
kbi service start  glossa-scorer
kbi service status glossa-scorer
```

**Where the weights land.** A `--rerank-repo` / `--nli-repo` download is cached per user — under
`$XDG_CACHE_HOME/glossa`, `%LOCALAPPDATA%\glossa` or `$HOME/.cache/glossa` — and the service account
is a different user from the one that tried it by hand, so it downloads its own copy on first start.
Pass **`--cache-dir`** to put the cache somewhere that account owns and that survives a reinstall;
`kbi` refuses to start rather than fall back to a shared path when it can determine no per-user
location, which is what a service with no profile directory looks like. A server pointed at an
already-exported `--rerank-model-dir` / `--nli-model-dir` downloads nothing and needs no cache.

## Platform scripts (release binary)

All scripts download a pinned version from GitHub Releases — **no `cargo build`**.

Release archives are named `glossa-{version}-{target}-{engine}`, and the engine decides what the
host must already have installed (`cuda13` a CUDA runtime, `directml` a DX12 driver, `coreml`
Apple's stack, `rocm` ROCm, `vulkan` a Vulkan driver, `none` nothing). All three scripts therefore
default to **`none`** and take an engine parameter; see
[Pick your engine](../install.md#pick-your-engine) before changing it. An engine with no archive for
that target is refused before the download, naming the engines that do exist.

Set `{version}` to the release you are installing, without the leading `v`.

### Linux — Ansible

```bash
cd deploy/ansible
ansible-playbook -i inventory playbook.yml \
  -e glossa_version={version} \
  -e glossa_engine=none \
  -e glossa_corpus_path=/srv/glossa/corpus
```

→ [deploy/ansible/README.md](../../deploy/ansible/README.md)

### Windows — PowerShell (elevated)

```powershell
.\deploy\windows\install-service.ps1 `
  -Version {version} `
  -Engine none `
  -CorpusPath "C:\glossa\corpus" `
  -Profile reader `
  -Bind "127.0.0.1:8080"
```

→ [deploy/windows/README.md](../../deploy/windows/README.md)

### macOS — launchd

```bash
./deploy/macos/install-service.sh \
  --version {version} \
  --engine none \
  --corpus "$HOME/Documents/my-kb" \
  --profile reader \
  --bind 127.0.0.1:8080
```

→ [deploy/macos/README.md](../../deploy/macos/README.md)

## Connect agents after install

HTTP endpoint (default): `http://127.0.0.1:8080/mcp`

→ [connect-to-agents.md](../connect-to-agents.md) — Cursor, Claude Desktop (via HTTP-capable client), ZeroClaw

Health checks:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/ready
```

## Permissions

The service account must:

- **Read** all files under the corpus path
- **Read/write** `{corpus}/.glossa/` (index updates, graph)
- For `kbi`: **read/write** the model cache — its own per-user directory, or whatever `--cache-dir` names

On Windows, configure the service log-on user in `services.msc` and grant folder ACLs accordingly.

## Manual service units

For custom topologies (multiple bases, reader pools, gateway routing), see the full reference:

→ [mcp-server.md](mcp-server.md)

## Uninstall

| Platform | Command |
|----------|---------|
| Linux (bash) | `systemctl disable --now glossa-mcp && rm /etc/systemd/system/glossa-mcp.service` |
| Windows (PowerShell) | `Stop-Service glossa-mcp; sc.exe delete glossa-mcp` |
| macOS (bash) | `launchctl unload ~/Library/LaunchAgents/com.glossa.mcp.plist` |

Remove the install directory and corpus `.glossa/` if you want a clean slate. Corpus files are never deleted by uninstall scripts.

## Upgrade and coexistence (local operator)

When you bump `kb` to a release that changes the index schema (`index_schema_version`):

1. Stop MCP (stdio or HTTP service) and any `kbx build` / `kbx reason` job on the same corpus.
2. Run `kb index <corpus> --force` once before restarting MCP.
3. Do not run enrich and an MCP **editor** on the same `<corpus>` while a full rebuild is in progress — they share `.glossa` and contend on the tantivy writer lock.

MCP read tools serve the current on-disk index immediately; background `ensure_fresh` never blocks tool handlers. After `sc stop` / `sc start` on Windows HTTP MCP, reload the MCP client in Cursor (SSE sessions do not survive a service restart).
