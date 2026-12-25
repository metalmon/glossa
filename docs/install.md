# Install glossa

Install the `kb` binary from a [GitHub Release](https://github.com/metalmon/glossa/releases). No Rust toolchain required.

Contributors who hack on the source: see [Build from source](#build-from-source) or [CONTRIBUTING.md](../CONTRIBUTING.md).

## Pick your platform

Every archive is named `glossa-{version}-{target}-{engine}` — the `{engine}` part is not optional,
there is no archive without it:

| Platform | Target | Archive | Binary inside |
|----------|--------|---------|---------------|
| Linux x86_64 | `x86_64-unknown-linux-gnu` | `glossa-{version}-x86_64-unknown-linux-gnu-{engine}.tar.gz` | `kb` |
| Windows x86_64 | `x86_64-pc-windows-msvc` | `glossa-{version}-x86_64-pc-windows-msvc-{engine}.zip` | `kb.exe` |
| macOS Apple Silicon | `aarch64-apple-darwin` | `glossa-{version}-aarch64-apple-darwin-{engine}.tar.gz` | `kb` |
| macOS Intel | `x86_64-apple-darwin` | `glossa-{version}-x86_64-apple-darwin-none.tar.gz` | `kb` |

Replace `{version}` with the tag you download, without the leading `v` (`0.5.9` for release `v0.5.9`).

## Pick your engine

`{engine}` is the execution provider the GPU-accelerated parts (reranking, the NLI grounding gate)
are built against. **It decides what must already be installed on the machine** — the wrong choice
installs fine and then fails at query time.

On Linux, take `cpu` unless the machine has a card you intend to use: it is the row with no runtime
requirement at all AND the full feature set. `none` is leaner still, but it is the only row built
with `--no-default-features`, so it carries no reranker, no NLI gate and no `.glossa/notes` — pick
it when you want BM25 retrieval and nothing else, not as the safe default.

| Engine | Needs on the machine | Published for |
|--------|----------------------|---------------|
| `none` | nothing — CPU only, and **no ML at all**: no reranker, no NLI gate, no `.glossa/notes`. | every target |
| `cpu` | nothing — the ONNX Runtime travels inside the archive. The CPU row with the full feature set. | Linux x86_64 |
| `cuda13` | for the GPU: NVIDIA driver + CUDA 13 and cuDNN 9 on the loader path. **Without a card it still works**, on the CPU execution provider. | Linux x86_64, Windows |
| `directml` | a DirectX 12 GPU with a current vendor driver | Windows only |
| `rocm` | an AMD GPU with the ROCm runtime installed | Linux x86_64 only |
| `vulkan` | a Vulkan 1.2+ driver (any vendor); bundles nothing else | Linux x86_64, Windows |
| `coreml` | nothing extra — Apple's own stack | Apple Silicon only |

macOS Intel (`x86_64-apple-darwin`) has **only** the `none` archive.

The **filesystem watcher** (an edit under a local root pulls the next freshness pass in within
seconds rather than at the interval) is built into every Linux and Windows archive, whatever the
engine, and into no macOS archive — the filesystem classifier it depends on has no macOS arm yet,
so it would watch nothing there. A macOS install keeps the scheduled pass, which is what keeps the
index correct on every platform anyway; see
[configuration.md](configuration.md#freshness-latency-and-the-inotify-watch-limit).

`glossa-{version}-{target}-cuda13-nvidia-runtime` is **not** an install target: it carries NVIDIA's
CUDA 13 / cuDNN 9 libraries and no `kb` at all. Download it next to a `cuda13` install on a host
that lacks those libraries, and unpack it beside `kb`. A host with no NVIDIA card does not need it:
the `cuda13` row's CUDA provider simply fails to initialise and ONNX Runtime falls back to the CPU
execution provider — though on Linux the `cpu` row is the better choice for that machine, since it
is the same engine without the GPU provider's bulk.

### The ONNX Runtime and `ORT_DYLIB_PATH`

The `cpu` and `cuda13` rows reach ONNX Runtime at RUNTIME rather than linking it, and both archives
carry it next to the binaries. Nothing needs to be configured for that: with `ORT_DYLIB_PATH` unset,
empty, or naming a file that no longer exists, `kb` uses the runtime sitting beside its own
executable (and says so in the log for the dangling case). Set it — to an absolute path — only to
point at a runtime somewhere else, which is what the `rocm` row requires, since no ROCm build of
ONNX Runtime is published and the operator has to supply one.

Whatever the row, `kbx nli check <corpus>` and `kbx rerank check --model-dir <dir>` are what prove
the engine actually computes on this machine; `--json` on either gives an installer the same facts
with stable field names. Read the verdict, not the exit code — a NOT READY diagnosis still exits 0.

## Manual install

### Linux / macOS

```bash
VERSION=…                         # the release tag you are installing, without the v
TARGET=x86_64-unknown-linux-gnu   # or aarch64-apple-darwin / x86_64-apple-darwin
ENGINE=none                       # see "Pick your engine" above
STEM="glossa-${VERSION}-${TARGET}-${ENGINE}"

curl -LO "https://github.com/metalmon/glossa/releases/download/v${VERSION}/${STEM}.tar.gz"
tar -xzf "${STEM}.tar.gz"
sudo install -m 755 "${STEM}/kb" /usr/local/bin/kb
kb --version
```

### Windows (PowerShell)

```powershell
$Version = "…"                    # the release tag you are installing, without the v
$Engine  = "none"                 # see "Pick your engine" above
$Stem = "glossa-$Version-x86_64-pc-windows-msvc-$Engine"
$Url = "https://github.com/metalmon/glossa/releases/download/v$Version/$Stem.zip"
Invoke-WebRequest -Uri $Url -OutFile "$Stem.zip"
Expand-Archive -Path "$Stem.zip" -DestinationPath "$env:ProgramFiles\glossa" -Force
# Add to PATH (current user):
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";$env:ProgramFiles\glossa\$Stem", "User")
```

Adjust paths if you install elsewhere.

## Automated install (service + index)

Scripts download the same release artifacts and register a background MCP server:

| Platform | Path | Guide |
|----------|------|-------|
| Linux | [`deploy/ansible/`](../deploy/ansible/README.md) | Ansible playbook + systemd |
| Windows | [`deploy/windows/`](../deploy/windows/README.md) | PowerShell + Windows Service |
| macOS | [`deploy/macos/`](../deploy/macos/README.md) | Shell script + launchd |

Each of them picks the engine for you with the same safe default — `none` — and takes an engine
parameter (`-Engine`, `--engine`, `glossa_engine`) to change it. A combination that has no
published archive is refused before the download, with the engines valid for that target named.

See [deploy/service.md](deploy/service.md) for an overview.

## First index

Point glossa at **any folder** that contains your documents (PDF, Office, Markdown, text, etc.):

```bash
mkdir -p ~/Documents/my-kb
# copy or symlink your files into ~/Documents/my-kb
kb index ~/Documents/my-kb
```

This creates `~/Documents/my-kb/.glossa/` (index + graph). Your files stay the source of truth — deleting `.glossa/` only loses derived state; re-run `kb index` to rebuild.

Quick sanity check:

```bash
cd ~/Documents/my-kb
kb search "connection timeout"
kb grep maxTsdr
```

After the first index, MCP and CLI calls **auto-refresh** when files change — you usually do not need to re-run `kb index` manually.

## Connect to an agent

Once indexed, attach the corpus to Claude, Cursor, ZeroClaw, or any MCP client:

→ [connect-to-agents.md](connect-to-agents.md)

## Build from source

```bash
git clone https://github.com/metalmon/glossa.git
cd glossa
cargo build --release
# binary: target/release/kb  (or target\release\kb.exe on Windows)
```

See [getting-started.md](getting-started.md) for the full developer workflow.

## Next steps

- [connect-to-agents.md](connect-to-agents.md) — Claude Desktop, Cursor, ZeroClaw
- [deploy/service.md](deploy/service.md) — run as a system service
- [mcp.md](mcp.md) — tool reference
- [integrations/zeroclaw.md](integrations/zeroclaw.md) — ZeroClaw MCP config
