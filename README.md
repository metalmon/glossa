<p align="center">
  <img src="docs/assets/logo.svg" alt="glossa" width="320"/>
</p>

<p align="center">
  Offline, file-first document toolkit for LLM agents — a <code>grep</code>/<code>cat</code> that reads PDF &amp; Office, plus a reasoning-graph MCP server.<br/>
  One Rust binary (<code>kb</code>); no external services required for core operation.
</p>

<p align="center">
  <a href="docs/install.md">Install</a> ·
  <a href="docs/connect-to-agents.md">Connect to agents</a> ·
  <a href="docs/cli-for-agents.md">CLI for agents</a> ·
  <a href="docs/mcp.md">MCP tools</a> ·
  <a href="docs/embedding.md">Embedding</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="LICENSE">MIT</a>
</p>

glossa indexes documents on disk, serves ranked search and ripgrep-style tools, and maintains a provenance-stamped knowledge graph that agents can query and extend.

## Why glossa

- **CLI *or* MCP** — shell out to `kb cat` / `kb grep` / `kb read` as a Unix-composable tool that reads Office & PDF (the `grep`/`cat` your agent is missing), or run it as an MCP server for a persistent, graph-backed corpus. Same binary, same extractors.
- **Native corpora** — PDF and Office (Word, Excel, PowerPoint) indexed in place; no markdown conversion step.
- **File-first graph** — files stay authoritative; `.glossa/` is a rebuildable overlay with provenance-stamped reasoning nodes.
- **Agent retrieval loop** — BM25 `search`, exact `grep`, chunk `read`, then `glossary` → `related` over solved-case chains.
- **Production MCP** — one offline binary; stdio for local IDEs, streamable HTTP with health/metrics for deploy.

## Features

| Feature | What it does |
|---------|----------------|
| **Native document ingest** | Drop PDF/Office files into the corpus folder — glossa extracts text and chunks them (one chunk per page for PDF — with the heading path where the document has an outline — sections for Office). Text-only by default; embedded images in `read` for vision-capable agents are opt-in via `--vision` (served as JPEG). No LibreOffice, pandoc, or separate ETL. |
| **Auto-indexing** | New or changed files are indexed without being asked. A CLI read runs a cheap `stat` pre-scan first; the MCP server runs a background pass on a bounded share of wall time and refreshes a stale hit before serving it. Safe across concurrent reader/editor instances. |
| **Auto-generalize** | Editor MCP runs a debounced `graph_generalize` after index changes — SIMILAR links, communities, centrality without agent action. Cross-process lock on `.glossa/generalize.lock`. |
| **Graph without embeddings** | Reasoning types and relations from `ontology.toml`; derived layer (closure, SIMILAR, communities) is deterministic — no vector DB, no model calls. |
| **Gitignore-aware indexing** | Skips paths matched by `.gitignore` / `.ignore` (ripgrep-style). Use `-u` / `--no-ignore` when you need everything. |
| **Profiles, not RBAC** | `reader` / `editor` / `full` hide write tools from the model; every profile still serves fresh data. |
| **Production HTTP MCP** | `--transport streamable-http` at `<bind>/mcp`; `/health`, `/ready`, `/metrics` (Prometheus). Multi-instance reader pools; TLS/auth at the gateway. See [deploy guide](docs/deploy/mcp-server.md). |

Details: [architecture.md](docs/architecture.md), [mcp.md](docs/mcp.md).

## Quickstart

**As your agent's CLI** — no server, no setup; point it at files and read or search them:

```bash
kb cat report.docx              # full text of a Word / Excel / PowerPoint / PDF file
kb grep "revenue" reports/      # ripgrep, but inside every .docx / .xlsx / .pdf
kb search "connection timeout"  # BM25-ranked search over a folder of documents
```

**Operators** — install from [GitHub Releases](https://github.com/metalmon/glossa/releases) (no Rust required):

```bash
# See docs/install.md for your OS — then index any folder of documents:
kb index ~/Documents/my-kb
kb mcp ~/Documents/my-kb --profile reader --transport stdio
```

Connect Claude, Cursor, or [ZeroClaw](docs/integrations/zeroclaw.md): [connect-to-agents.md](docs/connect-to-agents.md).  
Run as a system service: [deploy/service.md](docs/deploy/service.md).

**Developers** — build from source:

```bash
cargo build --release
./target/release/kb index ./my-corpus
cd ./my-corpus
./target/release/kb search "connection timeout"
./target/release/kb mcp --profile reader
```

On Windows, the binary is `target\release\kb.exe`. Optional: install [just](https://github.com/casey/just) and run `just build`.

## Architecture

```mermaid
flowchart LR
  files[Corpus files]
  index[Tantivy BM25 index]
  kg[SQLite reasoning graph]
  mcp[MCP server kb mcp]
  agent[LLM agent]

  files --> index
  files --> kg
  agent --> mcp
  mcp --> index
  mcp --> kg
```

- **Structural layer** (auto during index): Document → Section → CONTAINS, MENTIONS, chunk navigation.
- **Reasoning layer** (agent via `graph_upsert`): Symptom → Cause → Resolution and domain-specific types from `ontology.toml`.
- **Derived layer** (`graph generalize`): transitive closure, SIMILAR links, communities, centrality.

See [docs/architecture.md](docs/architecture.md) for details.

## MCP profiles

| Profile | Purpose | Write tools |
|---------|---------|-------------|
| `reader` | Query-only agents | Hidden: index, graph_upsert, graph_generalize, purge, … |
| `editor` | Index + graph editing | All except `purge` |
| `full` | Admin | All tools including `purge` |

Tool reference: [docs/mcp.md](docs/mcp.md). Service install: [docs/deploy/service.md](docs/deploy/service.md). Advanced HTTP: [docs/deploy/mcp-server.md](docs/deploy/mcp-server.md).

## Documentation

| Doc | Description |
|-----|-------------|
| [docs/install.md](docs/install.md) | Install from release; first index |
| [docs/connect-to-agents.md](docs/connect-to-agents.md) | Claude, Cursor, ZeroClaw |
| [docs/getting-started.md](docs/getting-started.md) | Build from source, CLI |
| [docs/architecture.md](docs/architecture.md) | Index, extraction, graph layers |
| [docs/mcp.md](docs/mcp.md) | MCP tools and IDE setup |
| [docs/deploy/service.md](docs/deploy/service.md) | System service install |
| [docs/graph-and-ontology.md](docs/graph-and-ontology.md) | Ontology, enrich, generalize |
| [docs/eval-and-training.md](docs/eval-and-training.md) | The `kbx` reasoning-layer pipeline (build/reason/train/distil/eval/export) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What is not built yet |
| [docs/benchmarks.md](docs/benchmarks.md) | Eval run history |

Full index: [docs/README.md](docs/README.md).

## Development

```bash
just build
cargo test -p glossa --release
```

CI runs on every push/PR (Linux + Windows tests, `cargo check`). Tagged releases (`v*`) build `kb` binaries for Linux, Windows, and macOS — see [GitHub Releases](https://github.com/metalmon/glossa/releases).

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgments

glossa is built with excellent Rust libraries:

| Project | Role |
|---------|------|
| [Tantivy](https://github.com/quickwit-oss/tantivy) | BM25 full-text index |
| [pdf_oxide](https://github.com/pdf-oxide/pdf-oxide) | PDF text extraction, page render, embeds |
| [office_oxide](https://github.com/anthonyjoeseph/office_oxide) | Word, Excel, PowerPoint extraction |

Also: ripgrep ecosystem (`regex`, `globset`, `ignore`), [rusqlite](https://github.com/rusqlite/rusqlite) (graph storage), [rmcp](https://github.com/modelcontextprotocol/rust-sdk) (MCP server).

## License

MIT — see [LICENSE](LICENSE).
