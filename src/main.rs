use clap::{Parser, Subcommand};
use glossa::query::{compile, QueryOpts};
use glossa::search::search_chunks;
use glossa::walk::collect_chunks;
use std::path::PathBuf;

/// Pure merge of `--root` flags / `GLOSSA_ROOTS` env / `--state-dir` into a `RootInputs`, factored
/// out of `resolve_inputs` so it is unit-testable without clap or real env vars. Precedence: an
/// explicit `--root` flag list wins OUTRIGHT over `GLOSSA_ROOTS` — a single `--root` present
/// suppresses the env entirely (never merged line-by-line). Only when NO `--root` flag is given do
/// we fall back to parsing `GLOSSA_ROOTS` (newline-separated `[LABEL=]PATH`, blank lines skipped).
fn build_root_inputs(
    positional: Option<PathBuf>,
    flags: &[String],
    env_roots: Option<String>,
    state_dir: Option<PathBuf>,
) -> anyhow::Result<glossa::root::RootInputs> {
    let roots = if !flags.is_empty() {
        flags
            .iter()
            .map(|s| glossa::root::parse_root_arg(s))
            .collect::<anyhow::Result<Vec<_>>>()?
    } else if let Some(env) = env_roots {
        env.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(glossa::root::parse_root_arg)
            .collect::<anyhow::Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    Ok(glossa::root::RootInputs {
        positional,
        roots,
        state_dir,
    })
}

/// Scan raw argv for `--config <path>` / `--config=<path>` without invoking clap (clap parsing
/// happens later, in `Cli::parse()`; this only needs to run early enough to gate the logging-init
/// block). Global flags in this CLI can appear before or after the subcommand, so this scans the
/// whole argv, not just a fixed position.
fn peek_config_flag(args: &[String]) -> Option<PathBuf> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if let Some(v) = a.strip_prefix("--config=") {
            return Some(PathBuf::from(v));
        }
        if a == "--config" {
            return it.next().map(PathBuf::from);
        }
    }
    None
}

/// Resolve `roots`/`state_base` for one CLI invocation: build the inputs (flags + `GLOSSA_ROOTS`
/// env), resolve via the shared resolver (real cwd; the explicit-path guard lives there — no
/// silent CWD fallback once state-dir/multi-root is in play), then report the resolved root plus
/// advisories/warnings. `via_tracing` picks the channel: interactive CLI commands print plain
/// lines to stderr; the long-lived server routes them through `tracing` so they match its other
/// logs (and become JSON under `GLOSSA_LOG_FORMAT=json`).
fn resolve_inputs_reported(
    positional: Option<PathBuf>,
    root_flags: &[String],
    state_dir: Option<PathBuf>,
    via_tracing: bool,
) -> anyhow::Result<glossa::root::ResolvedRoot> {
    let env_roots = std::env::var("GLOSSA_ROOTS").ok();
    let inputs = build_root_inputs(positional, root_flags, env_roots, state_dir)?;
    let rr = glossa::root::resolve_roots_verbose(inputs)?;
    // Auto-create + verify `<state_base>/.glossa` is writable BEFORE anything tries to use it — a
    // clear startup error (read-only mount, stale network share, permissions) beats a confusing
    // failure deep inside the index/graph writer.
    glossa::root::ensure_state_writable(&rr.state_base)?;
    let warn = |msg: String| {
        if via_tracing {
            tracing::warn!("{msg}");
        } else {
            eprintln!("warning: {msg}");
        }
    };
    let shown = std::path::absolute(&rr.root).unwrap_or_else(|_| rr.root.clone());
    if via_tracing {
        tracing::info!(root = %shown.display(), "resolved kb root");
    } else {
        // CLI output contract: banners/notes are stderr-only via the shared `cli_fmt::note`.
        glossa::cli_fmt::note(&format!("root: {}", shown.display()));
    }
    for a in rr.advisories() {
        warn(a);
    }
    if let Some(w) = glossa::fs_detect::state_dir_network_warning(
        &glossa::fs_detect::SysFsDetector,
        &rr.state_base,
    ) {
        warn(w);
    }
    // Stale co-located `.glossa`: --state-dir moved state elsewhere, but a root still carries its
    // own populated `.glossa` (graph.sqlite present) — that layer is silently ignored now, which is
    // almost never intended (looks like data loss until you know to check).
    if rr.state_base != rr.root {
        for r in &rr.roots {
            let g = r.path.join(".glossa");
            if g.join("graph.sqlite").exists() {
                warn(format!(
                    "--state-dir set but a populated {} exists — its graph/edges are NOT used; \
                     move it into the state-dir or remove it",
                    g.display()
                ));
            }
        }
    }
    Ok(rr)
}

/// `resolve_inputs` for interactive CLI commands — reports to stderr as plain lines.
fn resolve_inputs(
    positional: Option<PathBuf>,
    root_flags: &[String],
    state_dir: Option<PathBuf>,
) -> anyhow::Result<glossa::root::ResolvedRoot> {
    resolve_inputs_reported(positional, root_flags, state_dir, false)
}

/// `resolve_inputs` for the long-lived MCP server — reports through `tracing`.
fn resolve_inputs_traced(
    positional: Option<PathBuf>,
    root_flags: &[String],
    state_dir: Option<PathBuf>,
) -> anyhow::Result<glossa::root::ResolvedRoot> {
    resolve_inputs_reported(positional, root_flags, state_dir, true)
}

/// Merge `--root`/`GLOSSA_ROOTS`/`--state-dir` with a deployment config's `[corpus]` section: the
/// flag/env pair outranks the file OUTRIGHT — checked here, since `resolve_inputs`'s own flag/env
/// precedence only ever sees whichever roots list it is handed — and the file is consulted only
/// when neither flag nor env supplied any roots. Shared by `Cmd::Mcp` (Task 6) and `Cmd::Index`
/// (Task 7) so this precedence lives in exactly one place.
fn merge_corpus(
    root_flags: &[String],
    state_dir: Option<PathBuf>,
    c: &glossa::config::DeploymentConfig,
) -> (Vec<String>, Option<PathBuf>) {
    let env_roots_present = std::env::var("GLOSSA_ROOTS").is_ok();
    let effective_roots: Vec<String> = if !root_flags.is_empty() || env_roots_present {
        root_flags.to_vec()
    } else {
        c.corpus.roots.clone()
    };
    let effective_state_dir = glossa::config::pick_opt(state_dir, c.corpus.state_dir.clone());
    (effective_roots, effective_state_dir)
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum OutputFormat {
    /// pretty when stdout is a terminal, rg otherwise
    Auto,
    /// ripgrep-compatible: path:location[:line]: snippet
    Rg,
    /// numbered, aligned log-lines for humans
    Pretty,
}

#[derive(Parser)]
#[command(
    name = "kb",
    // Includes the compiled NLI engine (ort / burn-wgpu / none) so `kb --version` self-reports the
    // build — same string kbx uses. See glossa::version().
    version = glossa::version(),
    about = "File-First knowledge-base search (ripgrep syntax)"
)]
struct Cli {
    /// Corpus source folder(s): repeatable `--root [LABEL=]PATH`. A bare `--root PATH` auto-labels
    /// from the basename. Mutually usable with a single positional PATH (empty-label, back-compat).
    #[arg(long = "root", global = true, value_name = "[LABEL=]PATH")]
    root: Vec<String>,
    /// Local directory that holds `.glossa` state (index/graph/locks). Defaults to the (sole) corpus
    /// root — the co-located behavior. Point at LOCAL disk when the corpus is a network share.
    #[arg(long = "state-dir", global = true, env = "GLOSSA_STATE_DIR")]
    state_dir: Option<PathBuf>,
    /// Path to a TOML deployment config file (see docs/deploy/glossa.toml). Also `GLOSSA_CONFIG`.
    /// Settings here are the role's base; CLI flags and env vars override per setting. Consumed via a
    /// pre-parse argv peek (see `peek_config_flag`) so `[logging]` can be folded in before the tracing
    /// subscriber installs; this field exists so clap surfaces it in `--help` and validates its shape.
    #[arg(long, global = true, env = "GLOSSA_CONFIG")]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

// The parsed command line, built once per process and dropped immediately: a wide variant costs
// nothing here, and boxing one would mean hand-writing what `Subcommand` derives. The `tls` build
// pushes `Mcp` over the lint's threshold by three paths.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Cmd {
    /// Search the knowledge base (BM25-ranked keywords over the index).
    Search {
        /// Search keywords (BM25-ranked, stemmed). With `--scan`, a raw ripgrep regex over file text.
        pattern: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Case-insensitive (rg -i).
        #[arg(short = 'i', long = "ignore-case")]
        ignore_case: bool,
        /// Match whole words (rg -w).
        #[arg(short = 'w', long = "word-regexp")]
        word: bool,
        /// Treat pattern as a literal string (rg -F).
        #[arg(short = 'F', long = "fixed-strings")]
        fixed: bool,
        /// Only search paths matching GLOB (rg -g).
        #[arg(short = 'g', long = "glob")]
        glob: Option<String>,
        /// Only this file type, e.g. pdf (-t).
        #[arg(short = 't', long = "type")]
        file_type: Option<String>,
        /// Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`);
        /// ANDed with --glob when both are set.
        #[arg(long)]
        scope: Option<String>,
        /// Max number of hits [default: the corpus's `[retrieval].search_limit`, else 100].
        #[arg(short = 'l', long)]
        limit: Option<usize>,
        /// Raw ripgrep regex over file text instead of the BM25 index (slower, not stemmed). Each
        /// hit still carries a `path#N` chunk ref; `kb read <N>` resolves it by re-extracting the
        /// file, not as an index reference.
        #[arg(short = 's', long)]
        scan: bool,
        /// Disable .gitignore/.ignore/hidden filtering (index everything).
        #[arg(short = 'u', long = "no-ignore")]
        no_ignore: bool,
        /// Output style: auto (pretty in a terminal, rg when piped), rg, or pretty.
        #[arg(short = 'f', long, value_enum, default_value = "auto")]
        format: OutputFormat,
    },
    /// Read an indexed chunk by its copy-ready `path#N` reference — exactly as `kb search`/`kb grep`
    /// print it. Resolves identically to the MCP `read` tool: `path#N` (N = 1-based chunk ordinal,
    /// the page number for PDFs), a bare path (reads chunk #1), an out-of-range N clamps into range,
    /// a graph node id (`res:…`) reads that node. TARGET may also be a bare number = the Nth hit of
    /// the last `kb search`. To dump a raw file off disk, use `kb cat`.
    Read {
        /// `path#N` token (or a document path, with the chunk number N below); a graph node id; or a
        /// bare number = the Nth result of the last `kb search`.
        target: String,
        /// Chunk number, when not baked into TARGET as `#N` (1-based; the page number for PDFs).
        #[arg(default_value_t = 1)]
        n: u64,
    },
    /// Print a file's full extracted text — a `cat` that understands Office and PDF. Reads the file
    /// directly: no index, no `.glossa`. Pipe it to your agent or grep it.
    Cat {
        /// Path to a document file (.pdf, .docx, .xlsx, .pptx, .md, …).
        target: PathBuf,
    },
    /// Update the index. No flags: incremental over the whole corpus. --force: full rebuild.
    /// --file <rel>: reindex just that one document (picks up an in-place edit).
    ///
    /// Which file TYPES get indexed is decided by a whitelist seeded once at
    /// `<state>/.glossa/ignore` — edit that file to add a type (`!*.myext`) or drop one. A corpus
    /// that has its own `.ignore`/`.gitignore` is governed by that instead. Nothing is written
    /// among your documents.
    Index {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Full rebuild from scratch: re-extracts and re-indexes every document. NOT needed to
        /// keep the `verify` gate's rarity counts current — those read live off the index's term
        /// dictionary on every pass, incremental included. The `.glossa/df` sidecar they were
        /// once built into is gone (see `gate::df`); a leftover file from before that switch is
        /// read by nothing and rebuilt by nothing, including this flag.
        #[arg(long)]
        force: bool,
        /// Reindex just this one document (path relative to the corpus root) — picks up an in-place
        /// edit without a full pass.
        #[arg(long)]
        file: Option<String>,
        /// Materialize a baked ontology preset before indexing (see `kb ontology list`).
        #[arg(long)]
        ontology: Option<String>,
    },
    /// Delete notebook notes whose owner document no longer exists in the corpus.
    #[cfg(feature = "notebook")]
    Prune {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// List what would be deleted without touching anything.
        #[arg(long)]
        dry_run: bool,
    },
    /// Inspect the knowledge graph.
    #[cfg(feature = "graph")]
    Graph {
        #[command(subcommand)]
        action: GraphAction,
    },
    /// Browse and apply baked ontology presets.
    #[cfg(feature = "graph")]
    Ontology {
        #[command(subcommand)]
        action: OntologyAction,
    },
    /// Exact/regex (ripgrep-style) search over the extracted text.
    Grep {
        /// regex or literal pattern
        pattern: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        #[arg(short = 'i', long, help = "case-insensitive matching (-i)")]
        ignore_case: bool,
        #[arg(short = 'F', long)]
        fixed: bool,
        #[arg(short = 'w', long)]
        word: bool,
        #[arg(short = 'g', long)]
        glob: Option<String>,
        #[arg(short = 't', long = "type")]
        file_type: Option<String>,
        /// Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`);
        /// ANDed with --glob when both are set.
        #[arg(long)]
        scope: Option<String>,
        /// Search ONE document, or one notebook note addressed `<document>/<file>` (e.g.
        /// `scan.pdf/ocr.md`) — the same argument the `grep` tool takes. A note is where a scanned
        /// document's recognised text lives, so without this the command line could not reach it.
        #[arg(long = "path")]
        doc_path: Option<String>,
        #[arg(short = 'A', long, help = "N context lines after each match (-A)")]
        after: Option<usize>,
        #[arg(short = 'B', long, help = "N context lines before each match (-B)")]
        before: Option<usize>,
        #[arg(
            short = 'C',
            long,
            help = "N context lines before AND after each match (-C)"
        )]
        context: Option<usize>,
        #[arg(
            short = 'o',
            long = "only-matching",
            help = "print only the matched substrings (-o)"
        )]
        only_matching: bool,
        #[arg(
            short = 'n',
            long = "line-number",
            help = "prefix each line with its chunk line number (-n)"
        )]
        line_number: bool,
        #[arg(
            short = 'c',
            long,
            help = "print only a count of matching lines per chunk (-c)"
        )]
        count: bool,
        #[arg(
            short = 'm',
            long = "max-count",
            help = "stop after N matching lines per chunk (-m)"
        )]
        max_count: Option<usize>,
        #[arg(short = 'U', long, help = "let the pattern span lines (-U)")]
        multiline: bool,
    },
    /// Find documents and folders by name, extension, type, depth, size or modification date —
    /// `fd`'s syntax, answered from the index and the maps beside it. Never walks the filesystem.
    ///
    /// The knowledge base is `--root`, or the nearest indexed root above the current directory:
    /// the second positional is `fd`'s search path, a key PREFIX inside the corpus.
    ///
    /// Deliberate divergences from `fd`: `-p` matches the stored doc key, where fd matches an
    /// absolute path (we have none to offer); `-d` counts key segments after the root label is
    /// stripped, so a labelled mount answers like a bare one; dates are a file's last write and
    /// there is deliberately no creation-date filter; `-t` has `f` and `d` only; `-l` means "the
    /// detail we have", not `ls -l`; and `--exec`, `--exec-batch`, `-0`, `-a`, `--owner`, `-H`,
    /// `-I` and `-u` do not exist here.
    Fd {
        /// regex matched against the NAME, smart-case (a pattern with no upper-case letter
        /// matches case-insensitively, as in fd)
        pattern: Option<String>,
        /// fd's search path: scope to this key prefix inside the knowledge base. NOT the
        /// knowledge-base directory — use `--root` for that.
        scope: Option<String>,
        /// the pattern is a glob over the whole doc key instead of a regex over the name
        #[arg(short = 'g', long)]
        glob: bool,
        /// match the whole doc key, not just the name (fd matches an absolute path)
        #[arg(short = 'p', long = "full-path")]
        full_path: bool,
        /// force case-sensitive matching
        #[arg(short = 's', long = "case-sensitive")]
        case_sensitive: bool,
        /// force case-insensitive matching
        #[arg(short = 'i', long = "ignore-case")]
        ignore_case: bool,
        /// the pattern is a literal string, not a regex
        #[arg(short = 'F', long = "fixed-strings")]
        fixed_strings: bool,
        /// filter by the NAME's extension, repeatable (NOT the stored type: RTF saved as `.doc`
        /// answers `-e doc`)
        #[arg(short = 'e', long = "extension", value_name = "EXT")]
        extension: Vec<String>,
        /// f (file) or d (folder), repeatable
        #[arg(short = 't', long = "type", value_name = "f|d")]
        kind: Vec<String>,
        /// at most N key segments deep (cumulative, as in fd)
        #[arg(short = 'd', long = "max-depth", value_name = "N")]
        max_depth: Option<usize>,
        /// at least N key segments deep
        #[arg(long = "min-depth", value_name = "N")]
        min_depth: Option<usize>,
        /// exactly N key segments deep — the one depth flag that is not cumulative
        #[arg(long = "exact-depth", value_name = "N")]
        exact_depth: Option<usize>,
        /// drop matches of this glob, repeatable
        #[arg(short = 'E', long = "exclude", value_name = "GLOB")]
        exclude: Vec<String>,
        /// changed within this duration or since this date: 1d, 36h, 35min, 2weeks, @UNIX_TS,
        /// 2026-10-27, "2026-10-27 10:00:00"
        #[arg(
            long = "changed-within",
            visible_aliases = ["newer", "changed-after", "change-newer-than"],
            value_name = "WHEN"
        )]
        changed_within: Option<String>,
        /// changed before this duration ago or this date (same forms as --changed-within)
        #[arg(
            long = "changed-before",
            visible_aliases = ["older", "change-older-than"],
            value_name = "WHEN"
        )]
        changed_before: Option<String>,
        /// size bound, files only: +10k, -1M, 512, +1ki
        #[arg(short = 'S', long = "size", value_name = "SPEC")]
        size: Option<String>,
        /// stop after N matches, and say how many were cut
        #[arg(long = "max-results", value_name = "N")]
        max_results: Option<usize>,
        /// first match only (same as --max-results 1)
        #[arg(short = '1')]
        first: bool,
        /// long format: the detail we have — kind, date, size, chunk or document count, markers
        #[arg(short = 'l', long = "list-details")]
        details: bool,
    },
    /// List documents whose PATH matches a shell glob (matches file paths, NOT text inside them —
    /// for content use `search` or `grep`).
    Glob {
        /// glob over document PATHS, e.g. *.pdf or *Safety* (not a content search)
        pattern: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
    },
    /// Run the MCP server (stdio for a local subprocess, or streamable-http for the network), or an
    /// MCP-related subcommand.
    Mcp {
        #[command(subcommand)]
        action: Option<McpAction>,
        /// Knowledge-base directory to serve (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Tool profile: reader | editor | full.
        #[arg(short = 'p', long, value_enum, default_value = "editor")]
        profile: ProfileArg,
        /// Log every tool call to <root>/.glossa/traces/*.jsonl (for the eval harness).
        #[arg(short = 't', long)]
        trace: bool,
        /// Hide the graph-authoring/navigation tools and `purge` — eval control arm. NOT a
        /// read-only switch: `graph_stats` has no graph gate and survives it, and notebook writes
        /// (`note`/`del`) are a separate gate and survive it too. For read-only, use
        /// `--profile reader`.
        #[arg(short = 'G', long = "no-graph")]
        no_graph: bool,
        /// DEPRECATED: images are off by default now — use `--vision` to enable them. Kept as an
        /// accepted no-op so existing launch commands don't break; it still forces images off.
        #[arg(short = 'N', long = "noimage", env = "GLOSSA_NO_IMAGE", hide = true)]
        no_image: bool,
        /// Do not register a filesystem watcher, even in a build that has one. The scheduled
        /// freshness pass still keeps the index correct — the watcher only buys latency — so this
        /// costs seconds-to-searchable, nothing else. Reach for it on Linux, where one inotify
        /// watch per directory comes out of a budget the whole user shares; on Windows the watcher
        /// is one handle per root and there is nothing to save. Accepted (and inert) in a build
        /// without the `watch` feature, so one launch command works against both.
        #[arg(long = "no-watch", env = "GLOSSA_NO_WATCH")]
        no_watch: bool,
        /// Enable image output in the `read` tool — embedded figures and `page_image`, served as
        /// JPEG. OFF by default: a figure-heavy page's base64 image payload can overflow the stdio
        /// JSON-RPC frame and drop the connection. Safe to enable on `--transport streamable-http`.
        #[arg(long = "vision", env = "GLOSSA_VISION")]
        vision: bool,
        /// Enable the `get_source_file` tool — delivers the ORIGINAL source file behind a citation
        /// (for attribution/download). OFF by default: many clients can't use the returned file
        /// resource, and it is dead weight where nothing consumes it. Opt in when the client does.
        #[arg(long = "source-file", env = "GLOSSA_SOURCE_FILE")]
        source_file: bool,
        /// Enable the retrieval anti-loop dedup (repeat/streak/plateau markers on the retrieval
        /// tools). OFF by default (`config::defaults::DEDUP`) — it is a guard for a weak reasoning
        /// reader; a general/display client should leave it off, or use a per-call `raw` carve-out.
        /// Env `GLOSSA_MCP_DEDUP` (truthy = on). Bare `--dedup` turns it on; absent = off
        /// (`config::defaults::DEDUP`).
        #[arg(long = "dedup", env = "GLOSSA_MCP_DEDUP", action = clap::ArgAction::SetTrue)]
        dedup: bool,
        /// Transport: stdio (local subprocess) or streamable-http (network endpoint at <bind>/mcp).
        /// `Option` with NO `default_value`: the built-in default now lives in `config::defaults`
        /// (Plan E merges CLI > env > config-file > default), resolved at the wiring layer.
        #[arg(long, value_enum, env = "GLOSSA_MCP_TRANSPORT")]
        transport: Option<McpTransport>,
        /// Bind address for --transport streamable-http. `Option` with NO `default_value` — see
        /// `transport` above; the default lives in `config::defaults::BIND`.
        #[arg(long, env = "GLOSSA_MCP_BIND")]
        bind: Option<String>,
        /// Extra allowed `Host` header value(s) for streamable-http (DNS-rebind guard). Repeatable.
        /// Default permits loopback only — set your gateway/public host(s) for a prod deployment.
        #[arg(long = "allowed-host")]
        allowed_hosts: Vec<String>,
        /// Optional bearer token guarding the streamable-http `/mcp` endpoint. If set (flag or
        /// `GLOSSA_MCP_TOKEN`), every `/mcp` request must send `Authorization: Bearer <token>` or is
        /// rejected with 401; `/health`, `/ready`, `/metrics` stay open for probes. Unset → no auth
        /// (the loopback default). Ignored for `--transport stdio` (a local subprocess).
        #[arg(long = "auth-token", env = "GLOSSA_MCP_TOKEN", hide_env_values = true)]
        auth_token: Option<String>,
        /// Path to a file holding the bearer token, as an alternative to `--auth-token`. For a
        /// service this is the form to use: the path is what lands in the unit's `ExecStart` and
        /// in `ps`, never the secret. The file must not be readable by group or other, and must be
        /// a regular file owned by this user or root. Wins over `--auth-token`/`GLOSSA_MCP_TOKEN`
        /// when both are set. Read and validated even for `--transport stdio`, where the token is
        /// then unused.
        ///
        /// NOT `conflicts_with = "auth_token"` on purpose: clap counts an env-provided value as
        /// explicitly present, so an operator migrating off an exported `GLOSSA_MCP_TOKEN` — the
        /// very path this flag exists for — would hit a hard error for a flag they never passed.
        #[arg(long = "auth-token-file", env = "GLOSSA_MCP_TOKEN_FILE")]
        auth_token_file: Option<PathBuf>,
        /// Override the non-loopback+no-auth startup refusal (§3c). Logs a loud warning + audit event.
        /// `Option<bool>` with NO `default_value`: unset means "defer to config" — the effective default
        /// `false` lives in `config::defaults` (Plan E merges CLI > env > config-file > default). Resolve
        /// to a bool at the wiring layer before passing to the interlock.
        #[arg(long = "insecure", env = "GLOSSA_MCP_INSECURE")]
        insecure: Option<bool>,
        /// PEM certificate chain for native TLS on --transport streamable-http (requires the `tls`
        /// build feature; the default build has no crypto surface). Set with --tls-key to serve
        /// HTTPS directly instead of terminating TLS at a reverse proxy.
        #[cfg(feature = "tls")]
        #[arg(long = "tls-cert", env = "GLOSSA_TLS_CERT")]
        tls_cert: Option<PathBuf>,
        /// PEM private key matching --tls-cert (requires the `tls` build feature).
        #[cfg(feature = "tls")]
        #[arg(long = "tls-key", env = "GLOSSA_TLS_KEY")]
        tls_key: Option<PathBuf>,
        /// PEM client-CA certificate(s) enabling mTLS: client certs are then REQUIRED and verified
        /// against this CA (requires --tls-cert/--tls-key and the `tls` build feature).
        #[cfg(feature = "tls")]
        #[arg(long = "tls-client-ca", env = "GLOSSA_TLS_CLIENT_CA")]
        tls_client_ca: Option<PathBuf>,
        /// Idle-session timeout in seconds for the streamable-http transport: a session that makes no
        /// request for this long is refused with 404 on its next request, so the client
        /// re-initializes (a cheap handshake; the KB holds no per-session state). OPT-IN — `0`
        /// (default) disables it. Set e.g. `900` (15 min) for a corporate policy.
        /// `Option` with NO `default_value_t` — see `transport` above; the default lives in
        /// `config::defaults::SESSION_IDLE_SECS`.
        #[arg(long = "session-idle-secs", env = "GLOSSA_MCP_SESSION_IDLE_SECS")]
        session_idle_secs: Option<u64>,
        /// Run under the Windows Service Control Manager (set by the service binPath; not for manual
        /// use). The SCM Stop/Shutdown control triggers the same graceful shutdown as Ctrl-C/SIGTERM.
        #[arg(long = "windows-service", hide = true)]
        windows_service: bool,
        /// SCM service name (Windows only; set by install scripts). Env: `GLOSSA_SERVICE_NAME`.
        #[arg(long = "service-name", hide = true, env = "GLOSSA_SERVICE_NAME")]
        service_name: Option<String>,
    },
}

/// Tool profile for `kb mcp` (reader | editor | full). A `clap::ValueEnum` so an invalid
/// `--profile` is a clap parse error naming the bad value and the valid ones, instead of
/// `glossa::mcp::Profile::parse`'s old silent fallback to `reader`.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum ProfileArg {
    /// Answer-only: hides index, graph authoring/navigation, admin, and notebook writes.
    Reader,
    /// Index + graph authoring + notebook writes (default).
    Editor,
    /// Admin — every tool, including `purge`.
    Full,
}

impl From<ProfileArg> for glossa::mcp::Profile {
    fn from(p: ProfileArg) -> Self {
        match p {
            ProfileArg::Reader => Self::Reader,
            ProfileArg::Editor => Self::Editor,
            ProfileArg::Full => Self::Full,
        }
    }
}

/// MCP transport for `kb mcp`.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum McpTransport {
    /// Newline-delimited JSON-RPC over stdin/stdout (local subprocess clients).
    Stdio,
    /// MCP Streamable HTTP at `<bind>/mcp` (network clients; put a TLS/auth gateway in front).
    StreamableHttp,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum ImportModeArg {
    /// Upsert into the existing graph, keeping everything already there (default).
    Merge,
    /// Prune the file's exported types first, then upsert (file = source of truth).
    Replace,
}

impl From<ImportModeArg> for glossa::graph::io::ImportMode {
    fn from(m: ImportModeArg) -> Self {
        match m {
            ImportModeArg::Merge => Self::Merge,
            ImportModeArg::Replace => Self::Replace,
        }
    }
}

// Same reasoning as `Cmd`: a one-shot command line, and `Service` carries the whole service
// description.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum McpAction {
    /// Regenerate TensorZero tool config from the live MCP tool definitions (one source of truth).
    DumpTzTools {
        /// Directory containing tensorzero.toml and tools/.
        #[arg(short = 'd', long, default_value = "eval/tensorzero/config")]
        config_dir: PathBuf,
    },
    /// Install/manage this corpus as an OS MCP service (Windows SCM / Linux systemd), always
    /// streamable-http. `service install --service-name <n> [<corpus> | --root …] --bind <addr>
    /// [--profile …] [--allowed-host …]… [--vision] [--dedup] [--config …] [--state-dir …]`;
    /// `service uninstall|start|stop|status <name>`.
    Service {
        #[command(subcommand)]
        action: glossa::service_cli::ServiceAction,
    },
}

#[cfg(feature = "graph")]
#[derive(Subcommand)]
enum GraphAction {
    /// Print node/edge counts.
    Stats {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
    },
    /// Find graph nodes by concept (the `glossary` tool) — prints `id [type] label` + edges.
    #[command(visible_aliases = ["search", "find"])]
    Glossary {
        /// concept in your own words, e.g. "connection loss"
        query: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Show the graph as it was valid on this date (ISO-8601); a matched node outside its
        /// validity interval is hidden. Timeless nodes are always shown.
        #[arg(long = "as-of")]
        as_of: Option<String>,
        /// Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`).
        #[arg(long)]
        scope: Option<String>,
    },
    /// Run a read-only SQL SELECT over the graph (the `sql` tool). Empty SQL prints the schema.
    Query {
        /// a SELECT over nodes/edges/node_validity/edges_labeled; empty = show schema
        #[arg(default_value = "")]
        sql: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
    },
    /// Browse graph nodes: a per-type count, or `--type T` to list that type.
    Ls {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// list nodes of this type, e.g. Symptom (omit for a per-type summary)
        #[arg(short = 't', long = "type")]
        node_type: Option<String>,
        #[arg(short = 'l', long, default_value_t = 50)]
        limit: usize,
        /// Show the graph as it was valid on this date (ISO-8601); nodes outside their
        /// validity interval are hidden. Timeless nodes are always shown.
        #[arg(long = "as-of")]
        as_of: Option<String>,
        /// Reference instant for validity status (defaults to now). Deterministic in tests.
        #[arg(long)]
        now: Option<String>,
    },
    /// Run the deterministic generalization pass: transitive closure, SIMILAR links, communities
    /// and centrality (written as derived `auto-generalized` edges + `node_meta`). With `--merge`,
    /// also COLLAPSE near-duplicate nodes (mutates/deletes agent nodes); without it, report only.
    Generalize {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        #[arg(
            short = 'm',
            long,
            help = "also collapse near-duplicate nodes (destructive)"
        )]
        merge: bool,
    },
    /// Diagnose graph health: ungrounded / stale / incomplete nodes.
    Doctor {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Delete off-spine (incomplete/degenerate) nodes.
        #[arg(long = "prune-incomplete")]
        prune_incomplete: bool,
        /// Delete ungrounded nodes (last resort; prefer re-grounding).
        #[arg(long = "prune-ungrounded")]
        prune_ungrounded: bool,
        /// Delete dangling nodes (last resort; prefer restoring the terminal).
        #[arg(long = "prune-dangling")]
        prune_dangling: bool,
        /// Delete stale nodes (source drifted; last resort — prefer re-syncing / rebuilding).
        #[arg(long = "prune-stale")]
        prune_stale: bool,
        /// Override the guards on any --prune-* bucket: the ontology-mismatch refusal (zero live
        /// terminals), the per-bucket mass-wipe guard (over half the reasoning layer), and the
        /// refusal to prune ungrounded nodes while relinkable ones remain. Human-only: not
        /// exposed over MCP.
        #[arg(long = "force")]
        force: bool,
        /// Apply the non-destructive relink plan: re-point relocated/relabeled docs' groundings
        /// (MENTIONS + provenance) instead of leaving them reported as ungrounded. Backs up
        /// graph.sqlite first. See the `relinkable` group in the report.
        #[arg(long = "relink")]
        relink: bool,
    },
    /// Print nodes reachable from NODE_ID.
    #[command(visible_alias = "neighbors")]
    Near {
        node_id: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        #[arg(short = 'd', long, default_value_t = 1)]
        depth: usize,
        #[arg(short = 't', long = "type")]
        types: Vec<String>,
        /// Show the graph as it was valid on this date (ISO-8601); nodes outside their
        /// validity interval are hidden. Timeless nodes are always shown.
        #[arg(long = "as-of")]
        as_of: Option<String>,
        /// Reference instant for validity status (defaults to now). Deterministic in tests.
        #[arg(long)]
        now: Option<String>,
        /// Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`).
        #[arg(long)]
        scope: Option<String>,
    },
    /// Show a node: type, label, provenance, and its outgoing edges.
    Node {
        node_id: String,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Show the graph as it was valid on this date (ISO-8601); the node is treated as not
        /// found when outside its validity interval. Timeless nodes are always shown.
        #[arg(long = "as-of")]
        as_of: Option<String>,
        /// Reference instant for validity status (defaults to now). Deterministic in tests.
        #[arg(long)]
        now: Option<String>,
    },
    /// Cross-document reasoning bridge (the `reach` tool). Omit `--to` for DISCOVERY: walk
    /// `--relation` forward from `--from`, crossing document boundaries on shared mentions (the
    /// bridge, on by default), and print every node reached. Pass `--to` for VERIFY: does a
    /// grounded path from `--from` to that node exist? Replaces the old `path` command —
    /// `--to` + `--no-bridge` with no `--relation` reproduces a plain shortest-path lookup.
    Reach {
        /// start: node id (e.g. from `glossary`)
        #[arg(long)]
        from: String,
        /// relation to follow, fuzzy-matched to the ontology's real edge types; omit = all
        /// chaining relations (undirected)
        #[arg(short = 'r', long)]
        relation: Option<String>,
        /// end: node id to verify a connection to; omit for discovery
        #[arg(long)]
        to: Option<String>,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Disable the cross-document bridge (graph-only, in-document connectivity only).
        #[arg(long = "no-bridge")]
        no_bridge: bool,
        #[arg(short = 'd', long, default_value_t = 6)]
        max_depth: usize,
        /// Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`).
        #[arg(long)]
        scope: Option<String>,
    },
    /// Dump all nodes (optionally filtered by type) with their outgoing edges.
    Dump {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// only show nodes of this type, e.g. Symptom or Resolution (omit for all)
        #[arg(short = 't', long = "type")]
        node_type: Option<String>,
        /// output format: text (default), json, dot, graphml, html
        /// (html = self-contained offline interactive viewer)
        #[arg(short = 'f', long, default_value = "text")]
        format: String,
        /// Show the graph as it was valid on this date (ISO-8601); nodes outside their
        /// validity interval are hidden. Timeless nodes are always shown.
        #[arg(long = "as-of")]
        as_of: Option<String>,
        /// Reference instant for validity status (defaults to now). Deterministic in tests.
        #[arg(long)]
        now: Option<String>,
    },
    /// Import a graph file (JSON). Default MERGES into the existing graph; `--mode replace` treats
    /// the file as source of truth for its types (prunes them first).
    Import {
        file: PathBuf,
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: PathBuf,
        #[arg(short = 'f', long)]
        format: Option<String>,
        /// merge (default) = upsert into the existing graph; replace = prune the file's types first.
        #[arg(long, value_enum, default_value = "merge")]
        mode: ImportModeArg,
    },
    /// Delete all nodes of the given type (and edges touching them) — clean-slate a semantic layer.
    Prune {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: PathBuf,
        /// node type to delete, e.g. Symptom (repeatable)
        #[arg(short = 't', long = "type", required = true)]
        node_type: Vec<String>,
        /// only delete nodes GROUNDED in a document whose path contains this substring (e.g. a
        /// generic vendor reference like "CODESYS Control V3"). Without it, the whole type is wiped.
        #[arg(long = "source")]
        source: Option<String>,
        /// list what would be deleted without touching the graph
        #[arg(long = "dry-run")]
        dry_run: bool,
    },
    /// Compile a document's `.csp` limit tables (notebook notes) into the constraint graph.
    #[cfg(feature = "constraint")]
    Build {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        /// Owner document (`Field.source_path`), corpus-relative.
        #[arg(long)]
        doc: String,
        /// Directory with `*.csp` (default: the document's notes mirror under `.glossa/notes/`).
        #[arg(long)]
        tables_dir: Option<PathBuf>,
    },
}

#[cfg(feature = "graph")]
#[derive(Subcommand)]
enum OntologyAction {
    /// List the preset catalog (grouped by tier, then family).
    List {
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        tier: Option<u8>,
    },
    /// Print a preset's TOML (accepts a name or alias).
    Show { name: String },
    /// Materialize a preset to <path>/.glossa/ontology.toml (no indexing).
    Init {
        /// Knowledge-base directory (default: nearest indexed root, else the current dir).
        path: Option<PathBuf>,
        #[arg(short = 't', long = "template")]
        template: String,
        #[arg(long)]
        force: bool,
    },
    /// Rank presets against a free-text description of your documents.
    Suggest {
        #[arg(trailing_var_arg = true, required = true)]
        text: Vec<String>,
    },
}

/// Unix seconds (UTC) -> the strict `YYYY-MM-DDThh:mm:ssZ` form `temporal::normalize_point`
/// accepts unchanged. Used as the `graph node` status reference when neither `--as-of` nor
/// `--now` is given (system time). Thin delegate — the actual (hand-rolled, no date crate) logic
/// lives in `graph::temporal` so the lib crate's `read` renderer can share it.
#[cfg(feature = "graph")]
fn epoch_to_rfc3339(secs: i64) -> String {
    glossa::graph::temporal::epoch_to_rfc3339(secs)
}

fn print_read(path: &std::path::Path) -> anyhow::Result<()> {
    let text = glossa::read::read_doc_text(path)?;
    if glossa::cli_fmt::stdout_is_tty() {
        println!(
            "{}",
            glossa::cli_fmt::dim(&format!("── {} ──", path.display()))
        );
    }
    print!("{text}");
    if !text.ends_with('\n') {
        println!();
    }
    Ok(())
}

/// The live `ReloadableTls`, registered by `serve_streamable_http` once it builds one (`tls`
/// feature + cert/key configured), so the SIGHUP handler above -- spawned earlier, before the
/// transport is known -- can trigger a reload without threading it through as a parameter. Set
/// once per process; a Windows-service restart that reuses the process would keep the previous
/// TLS config until that path is revisited (out of scope here, same limitation as other
/// process-lifetime statics in this file).
#[cfg(feature = "tls")]
static TLS_RELOADABLE: std::sync::OnceLock<std::sync::Arc<glossa::tls::ReloadableTls>> =
    std::sync::OnceLock::new();

/// Everything needed to start one MCP serve instance. Built once from the CLI; reused by both the
/// foreground path and the Windows Service path (which stashes it before the SCM dispatcher starts).
#[derive(Clone)]
pub(crate) struct ServeParams {
    pub roots: Vec<glossa::root::Root>,
    pub state_base: PathBuf,
    pub profile: glossa::mcp::Profile,
    pub trace: bool,
    pub no_graph: bool,
    /// `--no-watch` / `GLOSSA_NO_WATCH` / `[retrieval].watch = false` — suppress the filesystem
    /// watcher in a build that has one. Carried here rather than read from the env at the watcher
    /// site so the Windows Service path, which stashes these params before the SCM dispatcher
    /// starts, decides the same way the foreground path does.
    pub no_watch: bool,
    pub no_image: bool,
    pub no_source_file: bool,
    /// Enable the retrieval anti-loop dedup (`--dedup`); default `config::defaults::DEDUP` (off).
    pub dedup: bool,
    pub transport: McpTransport,
    pub bind: String,
    pub allowed_hosts: Vec<String>,
    /// Optional bearer token for the streamable-http `/mcp` endpoint (None → unauthenticated).
    pub auth_token: Option<String>,
    /// Override the non-loopback+no-auth startup refusal (§3c). `None` → resolved default `false`
    /// (Plan E's config-file merge slots in at this same wiring layer).
    pub insecure: Option<bool>,
    /// Idle-session timeout (seconds) for streamable-http; 0 disables (opt-in).
    pub session_idle_secs: u64,
    /// Native TLS cert/key/client-CA (§3b), only present in a `tls`-feature build.
    #[cfg(feature = "tls")]
    pub tls_cert: Option<PathBuf>,
    #[cfg(feature = "tls")]
    pub tls_key: Option<PathBuf>,
    #[cfg(feature = "tls")]
    pub tls_client_ca: Option<PathBuf>,
}

/// Run one MCP serve instance to completion. `cancel` drives graceful shutdown; when `handle_signals`
/// is set we install the OS-signal → cancel bridge (foreground path). The Windows Service path passes
/// `handle_signals = false` and cancels via the SCM control handler instead.
pub(crate) fn run_serve(
    p: ServeParams,
    cancel: tokio_util::sync::CancellationToken,
    handle_signals: bool,
    on_transport_ready: Option<Box<dyn FnOnce() + Send>>,
) -> anyhow::Result<()> {
    // Kept before the move: the filesystem watcher is built AFTER the server, because it needs the
    // server's event flag, but it needs the roots too and `new` consumes them.
    #[cfg(feature = "watch")]
    let watch_roots = (p.roots.clone(), p.state_base.clone());
    // Read alongside the roots and for the same reason. Also read in BOTH builds: a launch command
    // carrying `--no-watch` must mean the same thing against a binary without the feature, and
    // saying so costs one log line instead of a silent difference between two artifacts.
    let no_watch = p.no_watch;
    let server = glossa::mcp::GlossaServer::new(
        p.roots,
        p.state_base,
        p.profile,
        p.trace,
        glossa::mcp::ServerFlags {
            no_graph: p.no_graph,
            no_image: p.no_image,
            no_source_file: p.no_source_file,
            dedup: p.dedup,
        },
    );
    let transport = p.transport;
    let bind = p.bind;
    let allowed_hosts = p.allowed_hosts;
    let auth_token = p.auth_token;
    let insecure = p.insecure;
    let session_idle_secs = p.session_idle_secs;
    #[cfg(feature = "tls")]
    let tls_cert = p.tls_cert;
    #[cfg(feature = "tls")]
    let tls_key = p.tls_key;
    #[cfg(feature = "tls")]
    let tls_client_ca = p.tls_client_ca;
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        if handle_signals {
            let c = cancel.clone();
            tokio::spawn(async move {
                shutdown_signal().await;
                tracing::info!("shutdown signal received — draining");
                glossa::sdnotify::stopping();
                c.cancel();
            });
        }
        // SIGHUP: reload the log level from the control file and force a freshen, without a full
        // restart. Independent of the SIGTERM/Ctrl-C stream above — tokio allows multiple `signal()`
        // registrations for different signal kinds coexisting on the same runtime.
        #[cfg(unix)]
        if handle_signals {
            let hup_srv = server.clone();
            let hup_cancel = cancel.clone();
            let hup_path = server.state_dir().join(".glossa").join("loglevel");
            tokio::spawn(async move {
                let mut hup = match tokio::signal::unix::signal(
                    tokio::signal::unix::SignalKind::hangup(),
                ) {
                    Ok(s) => s,
                    Err(_) => return,
                };
                loop {
                    tokio::select! {
                        _ = hup_cancel.cancelled() => break,
                        got = hup.recv() => {
                            if got.is_none() { break; }
                            glossa::sdnotify::reloading(); // RELOADING=1 (no-op off systemd)
                            if let Some(d) = glossa::logreload::apply_from_file(&hup_path) {
                                tracing::info!("SIGHUP: log level reloaded: {d}");
                            }
                            tracing::warn!("SIGHUP does not reload bind/transport/state-dir/auth-token — restart for those");
                            #[cfg(feature = "tls")]
                            if let Some(r) = TLS_RELOADABLE.get() {
                                match r.reload() {
                                    Ok(()) => tracing::info!("SIGHUP: TLS cert/key reloaded"),
                                    Err(e) => tracing::warn!("SIGHUP: TLS reload failed, keeping the previous cert: {e:#}"),
                                }
                            }
                            tracing::info!("SIGHUP: forcing a freshen");
                            hup_srv.freshen_now().await;
                            glossa::sdnotify::ready(); // back to READY=1 after the reload
                        }
                    }
                }
            });
        }
        // Spawned on EVERY profile now: the loop carries freshness, which a Reader needs as much
        // as an indexer -- it used to get it from the per-call pass this change removes. The split
        // this `if` used to express ("freshness everywhere, the heavy generalize only on an
        // indexer") moved INSIDE the loop, over the half it actually describes.
        // Started BEFORE the loop and held for the life of this function: dropping it unregisters
        // every watch. Its only effect is to raise the server's event flag, which the loop already
        // reads — nothing here decides anything about freshness.
        #[cfg(feature = "watch")]
        let _root_watcher = if no_watch {
            // Asked off. Say so at the same place and in the same shape as the other outcomes:
            // "no line about watching" must never be one of the answers, or an operator cannot
            // tell a suppressed watcher from a build that has none, nor from a root that nothing
            // could register. The pass is untouched — this costs latency, not correctness.
            tracing::info!(
                "filesystem watching is disabled (--no-watch / GLOSSA_NO_WATCH / \
                 [retrieval].watch = false); freshness passes run on their schedule"
            );
            None
        } else {
            let (w, reports) = glossa::index::watch::start(
                &watch_roots.0,
                &watch_roots.1,
                server.event_flag(),
                &glossa::fs_detect::SysFsDetector,
            );
            for r in &reports {
                let label = if r.label.is_empty() {
                    "<unlabeled>"
                } else {
                    &r.label
                };
                // A network or unrecognised root is EXPECTED to be unwatched — that is the design,
                // and info is the right level for it. A root that was supposed to be watched and
                // could not be registered is a different thing: it is the one failure here with a
                // remedy, the spec calls it "the warning", and `docs/configuration.md` promises a
                // warning naming the limit. At info an operator grepping for warnings sees nothing.
                let registration_failed = !r.watched && matches!(r.kind, glossa::fs_detect::FsKind::Local);
                match (&r.watched, &r.reason) {
                    (true, _) => tracing::info!(root = label, kind = ?r.kind, "root is watched: an edit pulls the next freshness pass in"),
                    (false, Some(why)) if registration_failed => tracing::warn!(root = label, kind = ?r.kind, reason = %why, "root is NOT watched; the scheduled pass covers it"),
                    (false, Some(why)) => tracing::info!(root = label, kind = ?r.kind, reason = %why, "root is NOT watched; the scheduled pass covers it"),
                    (false, None) => tracing::info!(root = label, kind = ?r.kind, "root is NOT watched; the scheduled pass covers it"),
                }
            }
            Some(w)
        };
        // Reporting is unconditional in the spec, so a build without the feature says so rather
        // than saying nothing — otherwise "no line about watching" is ambiguous between "not
        // compiled in" and "compiled in and every root was unwatchable".
        #[cfg(not(feature = "watch"))]
        tracing::info!(
            requested_off = no_watch,
            "filesystem watching is not compiled into this build; freshness passes run on their \
             schedule"
        );
        tokio::spawn(server.clone().maintenance_loop(cancel.clone()));
        match transport {
            McpTransport::Stdio => {
                use rmcp::{transport::stdio, ServiceExt};
                let service = server.serve(stdio()).await?;
                if let Some(f) = on_transport_ready {
                    f();
                }
                // The startup pass lived here; the maintenance loop's first tick is now it.
                let _ = service.waiting().await; // client-driven: exit on stdin EOF
                cancel.cancel();
            }
            McpTransport::StreamableHttp => {
                serve_streamable_http(
                    server,
                    &bind,
                    allowed_hosts,
                    auth_token,
                    insecure,
                    session_idle_secs,
                    cancel,
                    on_transport_ready,
                    #[cfg(feature = "tls")]
                    tls_cert,
                    #[cfg(feature = "tls")]
                    tls_key,
                    #[cfg(feature = "tls")]
                    tls_client_ca,
                )
                .await?;
            }
        }
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

/// Wait for an OS shutdown signal: Ctrl-C on every platform, plus SIGTERM on unix (what
/// `systemctl stop` / container runtimes send). Returns when either fires.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

/// Serve the MCP server over Streamable HTTP at `<bind>/mcp` (one shared `GlossaServer` across all
/// sessions). DNS-rebind protection allows loopback by default; pass `--allowed-host` for a gateway/
/// public host. TLS + auth are expected to be terminated by a reverse proxy in front. Ctrl-C
/// triggers a graceful shutdown: active sessions are terminated, the listener drains, and `cancel`
/// (shared with the maintenance loop) fires so the whole server stops together.
#[allow(clippy::too_many_arguments)] // wide runtime-config surface; a params struct would just move these same fields one indirection away for a single call site
async fn serve_streamable_http(
    server: glossa::mcp::GlossaServer,
    bind: &str,
    allowed_hosts: Vec<String>,
    auth_token: Option<String>,
    insecure: Option<bool>,
    session_idle_secs: u64,
    cancel: tokio_util::sync::CancellationToken,
    on_transport_ready: Option<Box<dyn FnOnce() + Send>>,
    #[cfg(feature = "tls")] tls_cert: Option<PathBuf>,
    #[cfg(feature = "tls")] tls_key: Option<PathBuf>,
    #[cfg(feature = "tls")] tls_client_ca: Option<PathBuf>,
) -> anyhow::Result<()> {
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
    };
    // Resolve Option<bool> → bool here; the `false` default is config::defaults' (Plan E), not clap's.
    let insecure = insecure.unwrap_or(false);
    // Real signal in a `tls` build: TLS is only "active" once both cert and key are configured
    // (matching the condition the serve step below uses to actually build the HTTPS listener).
    // Default (non-`tls`) build: always false, so the interlock's non-loopback+no-auth refusal
    // behaves exactly as before this task.
    #[cfg(feature = "tls")]
    let tls_active = tls_cert.is_some() && tls_key.is_some();
    #[cfg(not(feature = "tls"))]
    let tls_active = false;
    if let Some(msg) =
        glossa::serve_guard::interlock_refuses(bind, auth_token.is_some(), tls_active, insecure)
    {
        anyhow::bail!(msg);
    }
    if insecure && !glossa::serve_guard::is_loopback_bind(bind) && auth_token.is_none() {
        if tls_active {
            tracing::warn!(
                "--insecure: serving MCP on a non-loopback bind with no auth token (TLS is \
                 active, but token-less access is still weak unless a client certificate is \
                 required -- verify mTLS is enforced or set a token)"
            );
        } else {
            tracing::warn!("--insecure: serving MCP with NO authentication on a non-loopback bind");
        }
        glossa::audit::security_event("access", "insecure_serve", "override", "-", bind);
    }
    // Shutdown is driven by `cancel` (the caller wires the OS signal or the SCM control handler to it).
    let mut config = StreamableHttpServerConfig::default();
    config.cancellation_token = cancel.clone();
    if !allowed_hosts.is_empty() {
        config = config.with_allowed_hosts(allowed_hosts);
    }
    let ready_srv = server.clone();
    let metrics_srv = server.clone();
    let loglevel_path = server.state_dir().join(".glossa").join("loglevel");
    let http = server.http_metrics();
    let service = StreamableHttpService::new(
        move || {
            // A fresh session must NOT share the anti-loop tracker with any other session — the
            // rest of `server`'s Arc fields (index caches, http metrics, etc.) stay shared by
            // design, only `signals` gets swapped for a brand-new tracker per session.
            let mut s = server.clone();
            s.signals = std::sync::Arc::new(parking_lot::Mutex::new(
                glossa::tools::retrieval_progress::ReaderSignals::new(),
            ));
            Ok(s)
        },
        std::sync::Arc::new(LocalSessionManager::default()),
        config,
    );
    // Guard ONLY the /mcp endpoint; /health, /ready, /metrics stay open so probes/monitoring work
    // without a token. Unset token → no auth (the loopback default).
    let mut mcp = axum::Router::new().nest_service("/mcp", service);
    // Idle-session timeout (opt-in), applied INNER so bearer auth (added after, thus outer) runs
    // first: an unauthenticated request gets 401 before we ever look at its session.
    let idle_ms = session_idle_secs.saturating_mul(1000);
    let activity = std::sync::Arc::new(glossa::session_idle::SessionActivity::new());
    if idle_ms > 0 {
        tracing::info!("MCP idle-session timeout: {session_idle_secs}s on /mcp (expired → 404, client re-inits)");
        mcp = mcp.layer(axum::middleware::from_fn_with_state(
            IdleState {
                activity: activity.clone(),
                idle_ms,
            },
            session_idle_layer,
        ));
    }
    match auth_token {
        Some(token) => {
            tracing::info!("MCP auth: bearer token required on /mcp (health endpoints stay open)");
            mcp = mcp.layer(axum::middleware::from_fn_with_state(
                AuthState {
                    token: std::sync::Arc::new(token),
                    metrics: http.clone(),
                },
                bearer_auth_layer,
            ));
        }
        None => {
            tracing::info!(
                "MCP auth: DISABLED (no --auth-token / GLOSSA_MCP_TOKEN) — serve on loopback or behind a TLS/auth gateway"
            );
        }
    }
    // Global request timeout + body-limit on /mcp only (/health, /ready, /metrics are registered
    // outside `mcp` and stay exempt). `req_timeout` MUST exceed the freshen serve-stale deadline
    // (Spec B D1) and legitimate slow-query time, or normal slow queries get cut mid-flight.
    let req_timeout = std::env::var("GLOSSA_MCP_REQUEST_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120u64);
    let max_body = std::env::var("GLOSSA_MCP_MAX_BODY_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_000_000usize);
    mcp = mcp
        .layer(tower_http::timeout::TimeoutLayer::with_status_code(
            axum::http::StatusCode::REQUEST_TIMEOUT,
            std::time::Duration::from_secs(req_timeout),
        ))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(max_body));
    // Opt-in overload guards (§3c), all OFF unless their env var is set -- proxy deployments
    // (TLS/LB in front) delegate this to the proxy; these exist for native-TLS-without-proxy
    // deployments. The gating + layer construction lives in `apply_overload_guards` (pure,
    // env-free) so tests can exercise the REAL gating instead of a hand-rolled mirror of it.
    let max_concurrency = std::env::var("GLOSSA_MCP_MAX_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let rate_limit_per_sec = std::env::var("GLOSSA_MCP_RATE_LIMIT_PER_SEC")
        .ok()
        .and_then(|v| v.parse::<u32>().ok());
    if rate_limit_per_sec.is_some_and(|n| n > 0)
        && (std::env::var("GLOSSA_MCP_MAX_CONNECTIONS").is_ok() || tls_active)
    {
        tracing::warn!(
            "MCP overload guards: GLOSSA_MCP_RATE_LIMIT_PER_SEC is set together with a serving \
             path that can't supply axum's ConnectInfo -- GLOSSA_MCP_MAX_CONNECTIONS (the \
             connection-cap listener) and/or native TLS (serve_tls serves the plain `app` with \
             no `into_make_service_with_connect_info`) -- so per-IP rate-limiting degrades to a \
             single shared bucket for any /mcp request that doesn't carry a trusted \
             X-Forwarded-For/X-Real-Ip/Forwarded header (see conn_cap.rs and task-7-report.md). \
             Set a trusted proxy header if you need real per-IP limits in this configuration."
        );
    }
    mcp = apply_overload_guards(mcp, max_concurrency, rate_limit_per_sec);
    // Request metrics wrap /health, /ready and /mcp. /metrics is registered AFTER this `.layer`, so
    // scraping it is NOT counted as a served request (axum applies a layer only to routes added
    // before it) — the scrape must not measure itself.
    let observed = axum::Router::new()
        // Liveness: the process is up.
        .route("/health", axum::routing::get(|| async { "ok" }))
        // Readiness: the index + graph are openable (the server can actually serve).
        .route(
            "/ready",
            axum::routing::get(move || {
                let s = ready_srv.clone();
                async move {
                    if s.readiness() {
                        (axum::http::StatusCode::OK, "ready")
                    } else {
                        (axum::http::StatusCode::SERVICE_UNAVAILABLE, "not ready")
                    }
                }
            }),
        )
        .merge(mcp)
        .layer(axum::middleware::from_fn_with_state(
            http.clone(),
            http_metrics_layer,
        ));
    let app = observed
        // Prometheus metrics (index/graph size, derived-layer staleness, HTTP request metrics).
        .route(
            "/metrics",
            axum::routing::get(move || {
                let s = metrics_srv.clone();
                async move { s.metrics_text() }
            }),
        )
        .layer(tower_http::trace::TraceLayer::new_for_http());
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let scheme = if tls_active { "https" } else { "http" };
    tracing::info!(
        "glossa MCP (streamable-http) on {scheme}://{bind}/mcp  (+ /health /ready /metrics)"
    );
    glossa::sdnotify::ready(); // Type=notify: report READY after bind (R-C4), NOT after index warm-up
    if let Some(f) = on_transport_ready {
        f();
    }
    // The startup pass lived here; the maintenance loop's first tick is now it.
    if let Some(usec) = glossa::sdnotify::watchdog_usec() {
        tracing::info!("systemd watchdog armed: pinging every {}us", usec / 2);
        glossa::sdnotify::spawn_watchdog(usec, cancel.clone());
    }
    glossa::logreload::spawn_poll(
        loglevel_path.clone(), // = <state-dir>/.glossa/loglevel, computed from `server` before it moves into the factory
        cancel.clone(),
    );
    if idle_ms > 0 {
        // Housekeeping: periodically drop sessions abandoned past the idle window so the activity
        // map can't grow unbounded. Stops with the server (shares `cancel`).
        let reaper = activity.clone();
        let rcancel = cancel.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = rcancel.cancelled() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(60)) => {
                        reaper.reap(idle_ms, glossa::trace::now_ms());
                    }
                }
            }
        });
    }
    // Listener-level connection cap (§3c, anti-slowloris), opt-in via GLOSSA_MCP_MAX_CONNECTIONS.
    // Parsed once here so both the native-TLS branch below (FU2: this cap now also applies over
    // TLS, nested inside `glossa::tls::serve_tls`) and the plaintext branch further down share the
    // SAME parsed knob.
    let max_connections = std::env::var("GLOSSA_MCP_MAX_CONNECTIONS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    // Native TLS (§3b, `tls` feature only): when cert+key are configured, terminate TLS in-process
    // instead of the plaintext/conn-cap paths below (a reverse-proxy in front stays the default
    // deployment for the plaintext build). Cert/key are re-read on SIGHUP (registered into
    // `TLS_RELOADABLE` for the HUP handler above) and on mtime change (`spawn_reload_poll`),
    // without dropping this listener -- see `glossa::tls` module docs.
    #[cfg(feature = "tls")]
    if tls_active {
        let files = glossa::tls::TlsFiles {
            cert: tls_cert.expect("tls_active implies tls_cert is set"),
            key: tls_key.expect("tls_active implies tls_key is set"),
            client_ca: tls_client_ca,
        };
        let mtls = files.client_ca.is_some();
        let reloadable = std::sync::Arc::new(glossa::tls::ReloadableTls::new(files)?);
        let _ = TLS_RELOADABLE.set(reloadable.clone());
        glossa::tls::spawn_reload_poll(reloadable.clone(), cancel.clone());
        let handshake_timeout = glossa::tls::handshake_timeout_from_env();
        let max_handshakes = glossa::tls::max_handshakes_from_env();
        tracing::info!(
            "MCP TLS: serving HTTPS{mtls_note} (reload on SIGHUP + cert-file mtime change, \
             {handshake_timeout:?} handshake timeout, max {max_handshakes} concurrent \
             handshakes{cap_note})",
            mtls_note = if mtls {
                " with client-certificate (mTLS) required"
            } else {
                ""
            },
            cap_note = match max_connections {
                Some(n) => format!(", max {n} concurrent established connections"),
                None => String::new(),
            }
        );
        glossa::tls::serve_tls(
            listener,
            app,
            reloadable,
            cancel,
            handshake_timeout,
            max_handshakes,
            max_connections,
        )
        .await?;
        tracing::info!("glossa MCP (streamable-http) stopped");
        return Ok(());
    }
    // Plaintext connection cap (§3c, anti-slowloris).
    //
    // Unset (the common case): serve exactly as before this task, PLUS peer-address extraction
    // (`into_make_service_with_connect_info`) so the per-IP rate-limit guard's
    // `SmartIpKeyExtractor` can fall back to the direct socket address when no
    // X-Forwarded-For/X-Real-Ip/Forwarded header is present. Harmless when that guard is also
    // off (GLOSSA_MCP_RATE_LIMIT_PER_SEC unset) -- nothing reads the extension.
    //
    // Set: serve through `CappedListener` instead. FLAGGED DEVIATION (see task-7-report.md and
    // the NOTE in conn_cap.rs): axum 0.8 only ships `Connected<IncomingStream<'_, L>>` for its
    // own listener types, and a bridge impl for a custom `Listener` wrapper isn't expressible
    // from outside axum's crate (orphan rule) -- so this branch does NOT wire connect-info. If
    // the rate-limit guard is ALSO enabled in this combination, its direct-socket fallback can't
    // fire (no ConnectInfo to read); a trusted proxy's forwarded-for/real-ip header still works
    // (`SmartIpKeyExtractor` checks those before ever falling back to the peer address), and
    // requests with neither degrade to `FailOpenIpKeyExtractor`'s global bucket (see its doc
    // comment) rather than being rejected outright -- the guard never fails closed.
    match max_connections {
        Some(max_conn) => {
            tracing::info!(
                "MCP overload guard: max concurrent connections = {max_conn} (excess waits at the listener)"
            );
            axum::serve(
                glossa::conn_cap::CappedListener::new(listener, max_conn),
                app,
            )
            .with_graceful_shutdown(async move { cancel.cancelled().await })
            .await?;
        }
        None => {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .with_graceful_shutdown(async move { cancel.cancelled().await })
            .await?;
        }
    }
    tracing::info!("glossa MCP (streamable-http) stopped");
    Ok(())
}

/// Applies the opt-in overload guards (§3c) to `mcp`, given already-PARSED knob values -- no env
/// reads, no I/O. `serve_streamable_http` is the only real caller (it reads the env vars itself
/// and passes the parsed `Option`s in); tests call this directly with knob values of their
/// choosing, so they exercise the REAL `if let Some(..)` gating rather than a hand-rolled mirror
/// of it. Each guard's own comment (inline below) explains its layer placement/ordering.
fn apply_overload_guards(
    mut mcp: axum::Router,
    max_concurrency: Option<usize>,
    rate_limit_per_sec: Option<u32>,
) -> axum::Router {
    if let Some(n) = max_concurrency {
        tracing::info!("MCP overload guard: max in-flight /mcp = {n} (excess → 503)");
        // Built as ONE `tower::ServiceBuilder` stack and applied as a single `.layer()` call:
        // `Router::layer` type-checks each individual `.layer()` call's resulting error against
        // `Into<Infallible>` immediately, and `tower::load_shed`'s `Error` is a `BoxError` (not
        // `Infallible`) regardless of what it wraps -- so a bare `mcp.layer(LoadShed).layer(..)`
        // chain fails to compile one layer too early. Building the composite via `ServiceBuilder`
        // first, with `HandleErrorLayer` folding that `BoxError` back into a plain 503 response,
        // keeps the WHOLE unit's error type `Infallible` before it ever touches `mcp`.
        // `ServiceBuilder` order = declaration order = the order a request is seen (first added
        // = outermost): `HandleErrorLayer` outermost (catches errors from everything inside it),
        // then `LoadShedLayer` (watches `ConcurrencyLimit`'s readiness and, when at capacity,
        // sheds immediately instead of the caller queuing behind it -- queuing in front of a
        // heavy backend just deepens the latency tail), then `ConcurrencyLimitLayer` innermost.
        mcp = mcp.layer(
            tower::ServiceBuilder::new()
                .layer(axum::error_handling::HandleErrorLayer::new(
                    |_: tower::BoxError| async { axum::http::StatusCode::SERVICE_UNAVAILABLE },
                ))
                .layer(tower::load_shed::LoadShedLayer::new())
                .layer(tower::limit::ConcurrencyLimitLayer::new(n)),
        );
    }
    // Per-IP token-bucket rate-limit (opt-in, tower-governor): keeps one abusive/bursty client
    // from burning the concurrency-limit/load-shed budget that other clients need. Added AFTER
    // (thus outer to) the concurrency/load-shed guard above, so an over-quota IP gets 429 before
    // it ever touches the in-flight counter. `FailOpenIpKeyExtractor` (below) wraps
    // `SmartIpKeyExtractor`'s existing X-Forwarded-For/X-Real-Ip/Forwarded/ConnectInfo fallback
    // chain and only widens to a single global bucket as the very last resort -- see its doc
    // comment for why plain `SmartIpKeyExtractor` is unsafe to use directly here.
    if let Some(per_sec) = rate_limit_per_sec.filter(|n| *n > 0) {
        tracing::info!(
            "MCP overload guard: per-IP rate limit = {per_sec}/s on /mcp (excess → 429)"
        );
        let governor_conf = std::sync::Arc::new(
            tower_governor::governor::GovernorConfigBuilder::default()
                .key_extractor(FailOpenIpKeyExtractor)
                .per_nanosecond(1_000_000_000u64 / u64::from(per_sec))
                .burst_size(per_sec)
                .finish()
                .expect("non-zero per-second/burst-size always produce a GovernorConfig"),
        );
        mcp = mcp.layer(tower_governor::GovernorLayer::new(governor_conf));
    }
    mcp
}

/// Rate-limit bucket key: the caller's IP when derivable, else ONE shared global bucket.
///
/// `tower_governor`'s own extractors (`PeerIpKeyExtractor`, `SmartIpKeyExtractor`) return
/// `Err(GovernorError::UnableToExtractKey)` when nothing works, and `Governor` turns THAT into an
/// immediate rejection response for the request -- i.e. plugging one of them in directly does
/// NOT degrade gracefully when a key can't be derived, it takes `/mcp` down entirely for every
/// request in that state. That state is reachable in production: when the connection-cap guard
/// (`GLOSSA_MCP_MAX_CONNECTIONS`, `src/conn_cap.rs`) is also enabled, `serve_streamable_http`
/// serves through `CappedListener` without `into_make_service_with_connect_info` (axum's
/// `Connected` bridge for a custom `Listener` isn't expressible from outside axum's crate --
/// orphan rule), so `ConnectInfo` is never populated; a request with no trusted
/// X-Forwarded-For/X-Real-Ip/Forwarded header then has NO extractable key at all.
///
/// `FailOpenIpKeyExtractor` never fails closed: it delegates to `SmartIpKeyExtractor`'s full
/// fallback chain first (so the common cases -- a fronting proxy's header, or a direct socket
/// address when `ConnectInfo` IS available -- still get real per-IP limiting), and only widens
/// to `Global` when that returns `Err`. A `Global` bucket still bounds total `/mcp` load (just
/// not per-caller) -- it degrades the guard's precision, it never turns it into an outage.
#[derive(Clone, Hash, Eq, PartialEq, Debug)]
enum RateLimitKey {
    Ip(std::net::IpAddr),
    Global,
}

/// See [`RateLimitKey`] for why this exists instead of using `tower_governor`'s
/// `SmartIpKeyExtractor` directly.
#[derive(Clone, Copy, Debug)]
struct FailOpenIpKeyExtractor;

impl tower_governor::key_extractor::KeyExtractor for FailOpenIpKeyExtractor {
    type Key = RateLimitKey;

    fn extract<T>(
        &self,
        req: &axum::http::Request<T>,
    ) -> Result<Self::Key, tower_governor::errors::GovernorError> {
        // `KeyExtractor` (the trait being implemented here) is already in scope for calling its
        // own methods on other types within this `impl` block -- no extra `use` needed.
        match tower_governor::key_extractor::SmartIpKeyExtractor.extract(req) {
            Ok(ip) => Ok(RateLimitKey::Ip(ip)),
            Err(_) => Ok(RateLimitKey::Global),
        }
    }
}

/// State for the bearer-auth middleware: the expected token plus the metrics handle (so a rejection
/// bumps `glossa_mcp_auth_rejected_total`).
#[derive(Clone)]
struct AuthState {
    token: std::sync::Arc<String>,
    metrics: std::sync::Arc<glossa::http_metrics::HttpMetrics>,
}

/// axum middleware: require `Authorization: Bearer <token>` on the guarded `/mcp` routes. A missing
/// or wrong token is rejected with 401, counted, and logged (a first audit signal for failed access
/// — the IB track wants auth events recorded). The token compare is constant-time (see `mcp_auth`).
async fn bearer_auth_layer(
    axum::extract::State(st): axum::extract::State<AuthState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let ok = {
        let header = req
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        glossa::mcp_auth::bearer_ok(header, &st.token)
    };
    if ok {
        next.run(req).await
    } else {
        st.metrics.inc_auth_rejected();
        let via = req
            .headers()
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("-");
        glossa::audit::security_event("auth", "bearer_reject", "denied", via, "/mcp");
        (axum::http::StatusCode::UNAUTHORIZED, "unauthorized\n").into_response()
    }
}

/// axum middleware: time each served request and record it into the shared HTTP metrics (total,
/// status class, in-flight gauge, latency histogram). Applied to /health, /ready and /mcp — not to
/// /metrics itself.
async fn http_metrics_layer(
    axum::extract::State(m): axum::extract::State<
        std::sync::Arc<glossa::http_metrics::HttpMetrics>,
    >,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    m.inc_in_flight();
    let start = std::time::Instant::now();
    let resp = next.run(req).await;
    m.dec_in_flight();
    m.record(resp.status().as_u16(), start.elapsed().as_secs_f64());
    resp
}

/// State for the idle-session middleware: the shared activity clock and the threshold (ms).
#[derive(Clone)]
struct IdleState {
    activity: std::sync::Arc<glossa::session_idle::SessionActivity>,
    idle_ms: u64,
}

/// axum middleware: enforce the idle-session timeout on `/mcp`. A request carrying an
/// `Mcp-Session-Id` that has been idle past the threshold is refused with 404 (the streamable-http
/// signal for a terminated session → the client re-initializes); the expiry is audited. Requests
/// without a session id (e.g. `initialize`) pass through untouched.
async fn session_idle_layer(
    axum::extract::State(st): axum::extract::State<IdleState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let session_id = req
        .headers()
        .get("Mcp-Session-Id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    if let Some(sid) = session_id {
        if !st
            .activity
            .check_and_touch(&sid, st.idle_ms, glossa::trace::now_ms())
        {
            let source = req
                .headers()
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("-");
            glossa::audit::security_event("session", "idle_expired", "denied", source, &sid);
            return (
                axum::http::StatusCode::NOT_FOUND,
                "session expired — reinitialize\n",
            )
                .into_response();
        }
    }
    next.run(req).await
}

/// env ?? file — the already-set process env (the operator's flag/env layer) wins; else the file value.
fn pick_env_file(env_key: &str, file: Option<String>) -> Option<String> {
    std::env::var(env_key).ok().or(file)
}

/// Export a merged value into the process env, only if something resolved (leaving the opt-in
/// overload knobs — `max_concurrency`/`rate_limit_per_sec`/`connection_cap` — genuinely unset, with
/// no spurious default, when neither env nor file supplies a value).
fn export_if_resolved(key: &str, merged: Option<String>) {
    if let Some(v) = merged {
        std::env::set_var(key, v);
    }
}

/// Fold the file's env-only `[retrieval]`/`[limits]` sections into the process env with correct
/// precedence (flag/env already-set wins; else the file value; else leave unset so each call site's
/// own built-in default applies). `[logging]` is handled separately, above, before the subscriber
/// installs.
fn export_env_overrides(c: &glossa::config::DeploymentConfig) {
    // [retrieval] — Spec B.
    export_if_resolved(
        "GLOSSA_READ_RETRIES",
        pick_env_file(
            "GLOSSA_READ_RETRIES",
            c.retrieval.read_retries.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_READ_RETRY_BACKOFF_MS",
        pick_env_file(
            "GLOSSA_READ_RETRY_BACKOFF_MS",
            c.retrieval.read_retry_backoff_ms.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_FRESHEN_DEADLINE_MS",
        pick_env_file(
            "GLOSSA_FRESHEN_DEADLINE_MS",
            c.retrieval.freshen_deadline_ms.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_MIN_RESCAN_MS",
        pick_env_file(
            "GLOSSA_MIN_RESCAN_MS",
            c.retrieval.min_rescan_ms.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_FRESHEN_DUTY_PCT",
        pick_env_file(
            "GLOSSA_FRESHEN_DUTY_PCT",
            c.retrieval.freshen_duty_pct.map(|n| n.to_string()),
        ),
    );
    // Polarity flips here, and only here: the file says what it wants (`watch = false`) while the
    // env var and the CLI switch are negative, to match `--no-graph`. `watch = true` exports
    // nothing — "on" is already the default, and exporting `GLOSSA_NO_WATCH=false` would make a
    // later reader see the variable as SET, which is a different thing from absent.
    export_if_resolved(
        "GLOSSA_NO_WATCH",
        pick_env_file(
            "GLOSSA_NO_WATCH",
            c.retrieval
                .watch
                .and_then(|on| (!on).then(|| "true".to_string())),
        ),
    );
    // [limits]/overload — Spec C (all env-only serve guards). Each is opt-in (no built-in default
    // here): leaving it unset when neither env nor file supplies a value is the correct behavior.
    export_if_resolved(
        "GLOSSA_MCP_REQUEST_TIMEOUT_SECS",
        pick_env_file(
            "GLOSSA_MCP_REQUEST_TIMEOUT_SECS",
            c.limits.request_timeout_secs.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_MCP_MAX_BODY_BYTES",
        pick_env_file(
            "GLOSSA_MCP_MAX_BODY_BYTES",
            c.limits.max_body_bytes.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_MCP_MAX_CONCURRENCY",
        pick_env_file(
            "GLOSSA_MCP_MAX_CONCURRENCY",
            c.limits.max_concurrency.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_MCP_RATE_LIMIT_PER_SEC",
        pick_env_file(
            "GLOSSA_MCP_RATE_LIMIT_PER_SEC",
            c.limits.rate_limit_per_sec.map(|n| n.to_string()),
        ),
    );
    export_if_resolved(
        "GLOSSA_MCP_MAX_CONNECTIONS",
        pick_env_file(
            "GLOSSA_MCP_MAX_CONNECTIONS",
            c.limits.connection_cap.map(|n| n.to_string()),
        ),
    );
    // `max_handshakes` (round-1 fix C1, `tls` feature only) has a built-in default even when
    // unset everywhere, but it's still merged the same env-or-file way as its siblings above --
    // leaving it unset here simply means `glossa::tls::max_handshakes_from_env()` applies its own
    // default at the call site, same as any other unset env var.
    export_if_resolved(
        "GLOSSA_MCP_MAX_HANDSHAKES",
        pick_env_file(
            "GLOSSA_MCP_MAX_HANDSHAKES",
            c.limits.max_handshakes.map(|n| n.to_string()),
        ),
    );
}

fn main() -> anyhow::Result<()> {
    // A deployment config file (`--config` / `GLOSSA_CONFIG`) must be loaded before the tracing
    // subscriber installs below, because its `[logging]` section can affect that subscriber — but
    // `Cli::parse()` (which would normally give us the `--config` value) runs AFTER the subscriber
    // install (so parse errors are still logged). Resolve the flag by scanning raw argv instead.
    let argv: Vec<String> = std::env::args().collect();
    let deploy_cfg = match glossa::config::config_path(peek_config_flag(&argv)) {
        Some(p) => glossa::config::load(&p)?, // runs validate_static: secret rejection + tls gate
        None => glossa::config::DeploymentConfig::default(),
    };
    // Structured logs go to STDERR — stdout is the stdio JSON-RPC channel and must never carry logs.
    // Level via RUST_LOG (default `info`). `GLOSSA_LOG_FORMAT=json` emits one JSON object per line
    // (for a SIEM / log pipeline); anything else is the human-readable default. Best-effort init (a
    // second init in tests is a no-op). Read from the env directly — logging is set up before Cli
    // parsing so parse errors are still logged. [logging] is the one section that MUST resolve
    // before `Cli::parse()`; env still wins over the file (the same precedence as the rest of Plan
    // E), it's just inlined here because `pick`/`pick_opt` aren't reachable yet at this point.
    // A bare level must not silently re-enable the library targets the built-in default quiets:
    // a directive set REPLACES, it does not merge, so `info` alone turns tantivy's per-segment
    // chatter and pdf_oxide's per-font narration back on and buries `kb index`'s own output under
    // them. Compose instead of replace; a value that already names targets (contains `=`) is the
    // operator being explicit and is taken verbatim.
    //
    // This applies to BOTH sources, and used to apply only to the config file. `RUST_LOG` went
    // through `try_from_default_env`, which takes the variable as the whole directive set — so the
    // reasoning above was implemented for `[logging].level`, which almost nobody sets, and not for
    // the environment variable, which is how a level is actually set. `RUST_LOG=info` printed 28
    // pdf_oxide lines over one PDF; `RUST_LOG=info,pdf_oxide=error` and an unset variable printed
    // none, which is what located it.
    let compose = |v: &str| -> Option<tracing_subscriber::EnvFilter> {
        let spec = if v.contains('=') {
            v.to_string()
        } else {
            format!("{v},tantivy=warn,pdf_oxide=error")
        };
        tracing_subscriber::EnvFilter::try_new(spec).ok()
    };
    let filter = std::env::var("RUST_LOG")
        .ok()
        .as_deref()
        .and_then(&compose)
        .or_else(|| deploy_cfg.logging.level.as_deref().and_then(&compose))
        .unwrap_or_else(|| tracing_subscriber::EnvFilter::new("info,tantivy=warn,pdf_oxide=error"));
    let json_logs = std::env::var("GLOSSA_LOG_FORMAT")
        .ok()
        .or_else(|| deploy_cfg.logging.format.clone())
        .map(|v| v.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    glossa::logreload::install(json_logs, filter);
    let Cli {
        root: root_flags,
        state_dir,
        // Already consumed via peek_config_flag above (for logging) — kept for --help/validation AND
        // baked into a `kb mcp service install` command so a service inherits the same --config.
        config,
        cmd,
    } = Cli::parse();
    // [retrieval]/[limits] have NO parameter path — Spec B/C read them via std::env::var at their
    // call sites, all of which run later than this point, so exporting here (after Cli::parse,
    // unlike [logging]) is sufficient. Full precedence stays flag > env > file > default.
    export_env_overrides(&deploy_cfg);
    // Serving-only sections ([server]/[tls]/[limits]/[logging]) matter only to `kb mcp`. One role
    // config file must work for both provisioning (`kb index` and friends) and serving, so their
    // presence here is inert for every other subcommand — a debug note, never an error.
    if !matches!(cmd, Cmd::Mcp { .. }) && deploy_cfg.serving_sections_present() {
        tracing::debug!(
            "config: serving-only sections ([server]/[tls]/[limits]/[logging]) are ignored by this subcommand"
        );
    }
    match cmd {
        Cmd::Search {
            pattern,
            path,
            ignore_case,
            word,
            fixed,
            glob,
            file_type,
            scope,
            limit,
            scan,
            no_ignore,
            format,
        } => {
            let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
            let glossa_dir = rr.state_base.join(".glossa");
            // `-l` wins; then the corpus's `[retrieval].search_limit`; then the SAME default the
            // agent's `search` tool uses. This used to be a larger number (100) on the grounds that
            // the CLI prints to a human who scrolls — but `retrieve_with` sizes the rerank pool as
            // `pool_size.max(limit)`, so a bigger display limit silently reranked a bigger candidate
            // set and `kb search` returned a different TOP ordering than the MCP tool for the same
            // query and index. The depth is a retrieval property, not a display one; a human who
            // wants more rows passes `-l`, which widens the pool deliberately on both paths.
            let limit = limit
                .unwrap_or_else(|| glossa::retrieve::config::search_limit_or_default(&glossa_dir));
            let pretty = match format {
                OutputFormat::Pretty => true,
                OutputFormat::Rg => false,
                OutputFormat::Auto => glossa::cli_fmt::stdout_is_tty(),
            };
            let mut rg_lines: Vec<String> = Vec::new();
            let mut display: Vec<glossa::cli_fmt::DisplayHit> = Vec::new();
            let mut records: Vec<glossa::cli_fmt::LastHit> = Vec::new();
            // Set only on the indexed path below (`--scan` has no index, hence no corpus-frequency
            // signal to report) and only PRINTED in pretty mode — `--format rg`/piped output stays
            // byte-for-byte grep-compatible, which the summary block already respects the same way.
            let mut match_profile: Option<String> = None;

            if !scan {
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?; // file-first: pick up new/changed docs
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                // Ask the TOOL for the answer, so this arm and the MCP `search` enter retrieval
                // once, through the same door: same pool sizing, same rerank stage, same match
                // profile. Before this the arm called `retrieve::rerank::retrieve` itself and
                // recomputed the profile beside it — two call sites that agreed by hand.
                // The rendering below stays the command line's own: a table for a terminal,
                // grep-compatible lines for a pipe, neither of which a model ever reads.
                // `kb search` gets an INLINE worker: no thread, the job runs on this thread, and
                // a stale hit is refreshed before it is served rather than served stale or refused.
                // This is what `Worker::inline` exists for — the alternative was passing `None` and
                // silently losing stale-hit protection on the CLI.
                let worker =
                    glossa::index::worker::Worker::inline(rr.roots.clone(), rr.state_base.clone());
                let refresher = glossa::retrieve::rerank::Refresher {
                    worker: &worker,
                    budget: glossa::index::worker::search_refresh_budget(),
                };
                let answer = glossa::tools::search::answer(
                    &idx,
                    &glossa_dir,
                    &pattern,
                    limit,
                    glob.as_deref(),
                    file_type.as_deref(),
                    &glossa::trace::TraceLog::disabled(),
                    scope.as_deref(),
                    &refresher,
                );
                if let Some(e) = &answer.failed {
                    anyhow::bail!("{e}");
                }
                match_profile = answer.match_profile.clone();
                for h in answer.hits {
                    // Lead with the copy-ready `path#ord` token (same ref the MCP tools + `kb read`
                    // consume), then the human location label + snippet; an empty label is omitted.
                    let loc = glossa::cli_fmt::display_location(&h.location);
                    rg_lines.push(format!(
                        "{}#{}  {}{}  [{:.3}]",
                        h.path,
                        h.ord,
                        loc.map(|l| format!("{l}: ")).unwrap_or_default(),
                        h.snippet,
                        h.score
                    ));
                    display.push(glossa::cli_fmt::DisplayHit {
                        file: glossa::cli_fmt::rel_file(&rr.root, &h.path),
                        location: loc.unwrap_or("").to_string(),
                        snippet: h.snippet.clone(),
                        score: Some(h.score),
                        ord: Some(h.ord),
                        same_text: h.same_text.clone(),
                    });
                    // Persist the chunk ordinal AND how it was found, so `kb read <#>` resolves it
                    // through the same core as the MCP `read` tool (`path#ord`), never by guessing
                    // from the shape of the ordinal column.
                    records.push(glossa::cli_fmt::LastHit {
                        path: h.path.clone(),
                        ord: h.ord,
                        source: glossa::cli_fmt::HitSource::Index,
                    });
                }
            } else {
                let opts = QueryOpts {
                    ignore_case,
                    smart_case: !ignore_case,
                    word,
                    fixed,
                };
                let re = compile(&pattern, &opts)?;
                // `--no-ignore` must bypass the type whitelist too, or it stops meaning what it
                // says. It used to work by accident: the whitelist lived in the corpus's own
                // `.ignore`, which `standard_filters(false)` skips. Now that we evaluate the file
                // ourselves, the bypass has to be explicit — otherwise `--scan --no-ignore` over
                // `setup.exe` returns nothing, which is the opposite of the flag's documented job.
                let state = (!no_ignore)
                    .then(|| glossa::walk::state_ignore(&rr.root, &rr.state_base))
                    .flatten();
                let chunks = collect_chunks(&rr.root, glob.as_deref(), !no_ignore, state.as_ref())?;
                for h in search_chunks(&chunks, &re, limit) {
                    let p = h.doc_path.display().to_string();
                    // Omit the location when empty; the record below carries the chunk ordinal,
                    // not this label.
                    let shown_loc = glossa::cli_fmt::display_location(&h.location).unwrap_or("");
                    rg_lines.push(format!("{}:{}:{}: {}", p, shown_loc, h.line, h.snippet));
                    // A scan hit now prints a copy-ready `path#ord` token. Pasting that token back
                    // into `kb read path#N` does NOT take this scan path — it takes the
                    // `#`-anchor branch below, which resolves through the index. For an ordinary
                    // single unlabelled root on an indexed corpus that reads the same chunk,
                    // because index and scan ordinals are both 1-based over the same
                    // `extract_file` sequence. It diverges where `--scan` is most useful: on an
                    // unindexed corpus it silently builds the index; under a labelled root the
                    // index keys `doc_key` = `label/relpath` while the scan record carries the raw
                    // walked path, so path repair may land on a different document; and
                    // `--scan -u` can reach a file the index excludes entirely. Deliberate: the
                    // owner has ruled auto-indexing declared behaviour, and the ordinal-locator
                    // contract wants the token printed regardless.
                    display.push(glossa::cli_fmt::DisplayHit {
                        file: glossa::cli_fmt::rel_file(&rr.root, &p),
                        location: shown_loc.to_string(),
                        snippet: h.snippet.clone(),
                        score: None,
                        ord: Some(h.ord),
                        // `--scan` re-extracts from disk and collapses nothing.
                        same_text: Vec::new(),
                    });
                    // A scan hit is read back by re-extracting the file and taking its Nth chunk
                    // (`nth_chunk`), never through the index — see the `kb read <#>` arm below.
                    // The record must stay openable from a different working directory than this
                    // search ran in (`nth_chunk` opens it directly, no index to fall back on), so
                    // a relative walked path is absolutized against the CWD here. Not
                    // `canonicalize`: on Windows that prefixes `\\?\`, which then leaks into error
                    // messages and display.
                    let stored_path = if std::path::Path::new(&p).is_absolute() {
                        p
                    } else {
                        std::env::current_dir()
                            .map(|cwd| cwd.join(&p).display().to_string())
                            .unwrap_or(p)
                    };
                    records.push(glossa::cli_fmt::LastHit {
                        path: stored_path,
                        ord: h.ord,
                        source: glossa::cli_fmt::HitSource::Scan,
                    });
                }
            }

            // Persist for `kb read <#>` (best-effort; ignore IO errors).
            // Don't clobber the previous search when this one returns no hits.
            if !records.is_empty() {
                let _ = glossa::cli_fmt::write_last_search(&rr.state_base, &records);
            }

            if pretty {
                // Index (default) results are ranked → print worst→best so the most relevant sits
                // next to the prompt; the literal `--scan` results are kept in file order.
                print!(
                    "{}",
                    glossa::cli_fmt::render_search_pretty(&display, !scan, &pattern)
                );
                // Which query terms exist in the corpus and how rare each is — see
                // `DocIndex::match_profile`. Pretty-mode only, same reasoning as the summary block
                // below: `--format rg`/piped output must stay byte-for-byte grep-compatible.
                if let Some(p) = &match_profile {
                    println!("{p}");
                }
                // CLI output contract: the summary block is a pretty-mode-only affordance. `--format
                // rg` (or `auto` piped to a non-tty) must stay byte-for-byte grep-compatible, so the
                // summary is gated on the same `pretty` flag that selects the detail rendering above
                // — never printed in rg-style/pipe mode.
                // One honest count only: `limit` is already applied inside search_filtered/
                // search_chunks before this point, so there is no separate pre-truncation total to
                // report — a fake "matches: N  shown: N" pair (always equal) would be dishonest.
                glossa::cli_fmt::summary(&[("results", display.len().to_string())]);
            } else {
                for l in &rg_lines {
                    println!("{l}");
                }
            }
            Ok(())
        }
        Cmd::Cat { target } => {
            // A `cat` for Office/PDF: extract the whole file's text straight from disk (no index).
            if !target.exists() {
                anyhow::bail!("no such file: {}", target.display());
            }
            print_read(&target)
        }
        Cmd::Read { target, n } => {
            let rr = resolve_inputs(None, &root_flags, state_dir.clone())?;

            // A bare number (no `#` anchor, no existing file by that name) is the Nth hit of the last
            // `kb search` — a CLI convenience the MCP tool doesn't need (its results already carry the
            // `path#n` token). Resolve it from the persisted last-search record, which carries HOW
            // the hit was found: an index hit reads through the index core, a `--scan` hit
            // re-extracts the file directly (see the match below) — never a guess from the record's
            // shape.
            let last_search_n = (!target.contains('#') && !std::path::Path::new(&target).exists())
                .then(|| target.parse::<usize>().ok())
                .flatten();

            if let Some(k) = last_search_n {
                let rec = glossa::cli_fmt::read_last_search(&rr.state_base)
                    .and_then(|c| glossa::cli_fmt::nth_record(&c, k));
                match rec {
                    // Recorded by an index search → resolve `path#ord` through the same core as
                    // the MCP `read` tool (identical output, incl. the `── path#ord ──` head).
                    Some(glossa::cli_fmt::LastHit {
                        path,
                        ord,
                        source: glossa::cli_fmt::HitSource::Index,
                    }) => {
                        glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?;
                        let idx = glossa::index::store::DocIndex::open_or_create_at(
                            &rr.roots,
                            &rr.state_base,
                        )?;
                        let graph = glossa::graph::store::GraphStore::open(&rr.state_base).ok();
                        let root = rr
                            .roots
                            .first()
                            .map(|r| r.path.as_path())
                            .unwrap_or(rr.state_base.as_path());
                        let out = glossa::tools::read(
                            root,
                            &idx,
                            graph.as_ref(),
                            &path,
                            ord,
                            false,
                            &glossa::trace::TraceLog::disabled(),
                        );
                        print!("{}", out.text);
                        if !out.text.ends_with('\n') {
                            println!();
                        }
                    }
                    // Recorded by `--scan` → re-extract the file and take its Nth chunk directly.
                    // Never through the index: a scan corpus may have none, and even when one
                    // exists its ordinal space is independent of the raw file on disk right now.
                    Some(glossa::cli_fmt::LastHit {
                        path,
                        ord,
                        source: glossa::cli_fmt::HitSource::Scan,
                    }) => match glossa::read::nth_chunk(std::path::Path::new(&path), ord)? {
                        Some(text) => {
                            if glossa::cli_fmt::stdout_is_tty() {
                                // `path` is the absolute path Finding 3 now stores (so the read
                                // survives a different CWD than the search); render it through the
                                // same `rel_file` the search output already uses so the header
                                // looks like the Index branch's, not a CWD-portability leak.
                                let shown = glossa::cli_fmt::rel_file(&rr.root, &path);
                                println!("{}", glossa::cli_fmt::dim(&format!("── {shown} ──")));
                            }
                            print!("{text}");
                            if !text.ends_with('\n') {
                                println!();
                            }
                        }
                        // The file has fewer chunks than it did at search time — say so rather
                        // than silently read whatever now sits at that ordinal.
                        None => anyhow::bail!(
                            "no chunk #{ord} in {path} — the file changed since the search; run the search again"
                        ),
                    },
                    // No such hit: `k` is past the recorded results, or the record was refused
                    // (a two-column file from an older build). Both are failures to read, so
                    // they exit non-zero and speak on stderr — the sibling arm above already
                    // does. Printing to stdout with status 0 made `kb read 3 | …` feed the
                    // apology into the pipeline as if it were document text, and told a script
                    // the read had succeeded.
                    None => anyhow::bail!("no result #{k} (run a search first)"),
                }
            } else {
                // TARGET is a `path#N` token / document path / graph node id — resolve it EXACTLY
                // like the MCP `read` tool: parse the `#N` anchor (it wins over the `n` arg), clamp
                // an out-of-range N into range, resolve a graph node id to its evidence, and repair a
                // lightly-mangled path. Raw off-disk files are `kb cat`'s job, not `read`'s.
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?;
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let graph = glossa::graph::store::GraphStore::open(&rr.state_base).ok();
                let root = rr
                    .roots
                    .first()
                    .map(|r| r.path.as_path())
                    .unwrap_or(rr.state_base.as_path());
                let out = glossa::tools::read(
                    root,
                    &idx,
                    graph.as_ref(),
                    &target,
                    n,
                    false,
                    &glossa::trace::TraceLog::disabled(),
                );
                print!("{}", out.text);
                if !out.text.ends_with('\n') {
                    println!();
                }
            }
            Ok(())
        }
        Cmd::Index {
            path,
            force,
            file,
            ontology,
        } => {
            // Same 3-way corpus precedence as `Cmd::Mcp` (Task 6): --root/GLOSSA_ROOTS outrank the
            // file outright; the file's [corpus] is consulted only when neither supplied any roots.
            let (effective_roots, effective_state_dir) =
                merge_corpus(&root_flags, state_dir.clone(), &deploy_cfg);
            let rr = resolve_inputs(path, &effective_roots, effective_state_dir.clone())?;

            // This pass walks and prunes, so a state directory handed in as the corpus (split
            // layout, `--root` dropped) would delete the real documents from the index. Refuse
            // before any of that — the guard itself explains why it is wired here and not in the
            // shared resolver.
            glossa::root::ensure_corpus_is_not_the_state_dir(
                &rr.roots,
                effective_state_dir.as_deref(),
            )?;

            // A root we cannot read indexes nothing, and the walker says nothing about it — so
            // without this the pass printed `added: 0` and exited 0, which is how a corpus on an
            // unmounted network share passed for an empty one. Reported per root, so a multi-root
            // index names every failure instead of stopping at the first, and refuses outright
            // only when NO root is readable (there is nothing to index then).
            let unreadable = glossa::root::unreadable_roots(&rr.roots);
            for (label, path, err) in &unreadable {
                let named = if label.is_empty() {
                    path.display().to_string()
                } else {
                    format!("{label}={}", path.display())
                };
                glossa::cli_fmt::note(&format!(
                    "corpus root is not readable: {named} ({err}) — check the path, and for a \
                     network share that it is mounted and reachable by THIS user (a service runs \
                     under its own account and does not see your mapped drives)"
                ));
            }
            if !unreadable.is_empty() && unreadable.len() == rr.roots.len() {
                anyhow::bail!(
                    "no corpus root is readable ({} of {}); nothing to index",
                    unreadable.len(),
                    rr.roots.len()
                );
            }
            // The destructive-rebuild guard is NOT here: `index_dir_at_locked` refuses a force or
            // schema-migration rebuild while any root is unreadable, so the MCP `index` tool and
            // the unattended post-upgrade migration are covered by the same check as this CLI.

            let started = std::time::Instant::now();
            if let Some(rel) = file {
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let Some(rel) = idx.canonical_document_path(&rel) else {
                    anyhow::bail!("not an indexed document: {rel}");
                };
                // Submit to an inline worker instead of failing hard on a held lock. `Urgent`
                // spins for it; the hard error this replaced was the harshest of the six answers
                // the eight lock sites used to give, and the only one that made a CLI user retype
                // the command.
                let worker =
                    glossa::index::worker::Worker::inline(rr.roots.clone(), rr.state_base.clone());
                match worker.submit_and_wait(
                    glossa::index::worker::Job::Documents(vec![rel.clone()]),
                    glossa::index::worker::Priority::Urgent,
                    glossa::index::worker::search_refresh_budget(),
                ) {
                    glossa::index::worker::Done::Ran(_) => {}
                    glossa::index::worker::Done::Contended => {
                        anyhow::bail!("another process is indexing; try again")
                    }
                    other => anyhow::bail!("reindex of {rel} did not complete: {other:?}"),
                }
                glossa::cli_fmt::summary(&[
                    ("reindexed", rel.to_string()),
                    (
                        "elapsed",
                        glossa::cli_fmt::format_elapsed(started.elapsed()),
                    ),
                ]);
                return Ok(());
            }
            if let Some(name) = ontology {
                // The preset always materializes under the STATE base (`<state_base>/.glossa/ontology.toml`),
                // never a corpus root — state-dir separation means these can differ.
                match glossa::ontology_templates::write_template(&rr.state_base, &name, false)? {
                    glossa::ontology_templates::Written::Created => {
                        glossa::cli_fmt::note(&format!(
                            "ontology: wrote '{name}' preset to .glossa/ontology.toml"
                        ));
                    }
                    glossa::ontology_templates::Written::Kept => {
                        eprintln!(
                            "ontology.toml already exists; keeping it, ignoring --ontology {name} \
                             (use `kb ontology init --force` to replace)"
                        );
                    }
                    glossa::ontology_templates::Written::Overwritten => unreachable!("force=false"),
                }
            }
            // Seed a default type whitelist BESIDE THE INDEX (`<state>/.glossa/ignore`) when no
            // ignore file governs the corpus yet, so a first index doesn't slurp
            // installers/archives/temp files as text. Never clobbers an existing ignore setup, and
            // never writes among the documents — that dotfile in the corpus root was the surprise
            // this replaced.
            // Still looped per ROOT, not just the primary one: the whitelist is what keeps the
            // walk off binaries,
            // and a multi-root corpus used to seed only `rr.root`, silently leaving every other root
            // — typically the big shared one — walking everything. A root that cannot be written
            // (a share mounted read-only) says so once: it still indexes, just without the filter.
            for r in &rr.roots {
                let named = if r.label.is_empty() {
                    r.path.display().to_string()
                } else {
                    format!("{}={}", r.label, r.path.display())
                };
                match glossa::default_ignore::seed_if_absent(&r.path, &rr.state_base) {
                    Some(p) => eprintln!(
                        "wrote default {} (whitelist of supported types) — edit it to tune what's \
                         indexed; your documents are not written to",
                        p.display()
                    ),
                    // Nothing to say when a whitelist already governs this root, wherever it
                    // lives: the corpus's own file, or the shared one beside the index that an
                    // earlier root in this same loop just seeded.
                    None if r.path.join(".ignore").exists()
                        || r.path.join(".gitignore").exists()
                        || glossa::walk::state_ignore(&r.path, &rr.state_base).is_some() => {}
                    None => {
                        glossa::cli_fmt::note(&format!(
                            "no type whitelist could be written beside the index for {named} — \
                             that root is indexed WITHOUT it, so every file type is read as text; \
                             check that the state directory is writable"
                        ));
                    }
                }
            }
            // The pass reports `(done, total, phase)` and this bar is its first consumer; a
            // host embedding the library gets the same stream through the same sink. Attaching one
            // also silences the pass's own per-file stderr lines, which is what keeps a live bar
            // from being written through (see `index_dir_at_locked_with_progress`).
            //
            // `len` starts at 0 and every phase re-arms it: the walk cannot know its denominator
            // (so the bar runs as a spinner with no `[pos/len]`), and the phases after it each
            // announce their own. Hidden when stderr is not a terminal, so a redirected `kb index`
            // still prints its summary and nothing else.
            //
            // Attached ONLY on a terminal, and that condition is load-bearing rather than tidy:
            // `progress_bar` hides itself when stderr is not a tty, so attaching it anyway would
            // draw nothing AND silence the pass — a redirected `kb index > log` would lose the
            // per-file lines it has always written. No tty ⇒ no sink ⇒ byte-identical old output.
            let interactive = std::io::IsTerminal::is_terminal(&std::io::stderr());
            let pb = std::sync::Arc::new(glossa::cli_fmt::progress_bar(0, false));
            // Published so a `tracing` line fired during the pass steps AROUND the bar instead
            // of being written through it. The pass's own `eprintln!` progress is silenced by
            // the sink; the log is a different writer and keeps its lines.
            glossa::cli_fmt::set_active_bar(Some((*pb).clone()));
            let bar = pb.clone();
            let sink: glossa::index::progress::Sink = std::sync::Arc::new(move |p| {
                use glossa::index::progress::Progress;
                let Progress { phase, done, total } = p;
                // Every phase opens with a `done == 0` tick, which is the signal to re-aim the bar;
                // `set_phase` also picks the template, dropping `[pos/len]` for a phase with no
                // denominator so the walk does not render as `[0/0]`.
                if done == 0 {
                    glossa::cli_fmt::set_phase(&bar, phase.label(), total);
                } else {
                    bar.set_position(done);
                }
            });
            let stats = if interactive {
                glossa::index::store::index_dir_at_with_progress(
                    &rr.roots,
                    &rr.state_base,
                    force,
                    &sink,
                )?
            } else {
                glossa::index::store::index_dir_at(&rr.roots, &rr.state_base, force)?
            };
            // Cleared BEFORE any other output: the CLI contract is one canonical summary block on
            // stdout, and a live bar on stderr while that prints is the collision this project has
            // already paid for once.
            pb.finish_and_clear();
            glossa::cli_fmt::set_active_bar(None);
            if !stats.errors.is_empty() {
                eprintln!("errors ({}):", stats.errors.len());
                for (p, e) in &stats.errors {
                    eprintln!("  {p}: {e}");
                }
            }
            // CLI output contract: exactly one canonical summary block on stdout, LAST — so the
            // (optional) `--force` generalize pass below must run and fold its counts into the SAME
            // final `pairs` vec rather than printing its own trailing line after the summary.
            // `skipped` is only included when non-zero, so a clean run doesn't carry a stray
            // `skipped: 0` pair.
            let mut pairs = vec![
                ("added", stats.added.to_string()),
                ("removed", stats.removed.to_string()),
                ("unchanged", stats.unchanged.to_string()),
            ];
            if !stats.errors.is_empty() {
                pairs.push(("skipped", stats.errors.len().to_string()));
            }
            // Why a pass can report `added: 0` over a folder that is full of files. Both follow the
            // `skipped` convention — present only when non-zero — and they are two pairs rather
            // than one because they are OPPOSITE diagnoses: `filtered` says the whitelist worked and
            // excluded everything (put supported types in, or widen the list), while
            // `unfiltered_roots` says no whitelist was in force at all, so a surprising number is
            // too MANY and not too few. Collapsing them would report "nothing filtered" about a
            // corpus where filtering was never attempted.
            if stats.filtered_by_type > 0 {
                pairs.push(("filtered", stats.filtered_by_type.to_string()));
            }
            if stats.unfiltered_roots > 0 {
                pairs.push(("unfiltered_roots", stats.unfiltered_roots.to_string()));
            }
            if force {
                // Auto-run the generalization pass over the freshly rebuilt graph so derived edges
                // (closure + SIMILAR), communities and centrality stay in sync. Non-destructive:
                // merges are only reported, never applied here (use `kb graph generalize --merge`).
                // This mirrors what the old `kb reindex` did — --force is its replacement.
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let ont = glossa::graph::ontology::Ontology::load_or_default(&rr.state_base);
                let opts = glossa::graph::generalize::apply::Opts::from_ontology(
                    &ont,
                    glossa::trace::now_ms(),
                );
                let r = glossa::graph::generalize::apply::generalize(&g, &opts)?;
                pairs.push(("inferred_edges", r.inferred_edges.to_string()));
                pairs.push(("similar_edges", r.similar_edges.to_string()));
                pairs.push(("communities", r.communities.to_string()));
                pairs.push(("merge_candidates", r.merge_candidates.to_string()));
            }
            pairs.push((
                "elapsed",
                glossa::cli_fmt::format_elapsed(started.elapsed()),
            ));
            glossa::cli_fmt::summary(&pairs);
            // The readable roots ARE indexed and their counts stand in the summary above — but a
            // partial index must not exit 0, or a deploy script reads "done" while one share is
            // missing. The whole-corpus refusal happened before any work; this is the mixed case.
            if unreadable.is_empty() {
                Ok(())
            } else {
                anyhow::bail!(
                    "{} of {} corpus roots could not be read (named above); the rest were indexed",
                    unreadable.len(),
                    rr.roots.len()
                )
            }
        }
        #[cfg(feature = "notebook")]
        Cmd::Prune { path, dry_run } => {
            let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
            let root = rr.state_base.clone();
            let orphans = glossa::index::store::orphan_notes_at(&rr.roots, &root)?;
            if orphans.is_empty() {
                println!("no orphaned notes");
                return Ok(());
            }
            if dry_run {
                println!("would prune {} orphaned note(s):", orphans.len());
                for o in &orphans {
                    println!("  {o}");
                }
            } else {
                let notes_root = root.join(".glossa").join("notes");
                let mut removed = 0usize;
                for o in &orphans {
                    match std::fs::remove_file(notes_root.join(o)) {
                        Ok(()) => removed += 1,
                        Err(e) => eprintln!("prune: failed to remove {o}: {e}"),
                    }
                }
                // Best-effort: remove now-empty mirror directories left behind by deleted notes,
                // walking up to (but not including) the notes root. `remove_dir` only succeeds on an
                // empty dir, so a still-populated mirror is left intact.
                for o in &orphans {
                    let mut dir = notes_root.join(o);
                    while let Some(parent) = dir.parent() {
                        if parent == notes_root.as_path() || std::fs::remove_dir(parent).is_err() {
                            break;
                        }
                        dir = parent.to_path_buf();
                    }
                }
                glossa::index::store::ensure_fresh_at(&rr.roots, &root)?;
                println!("pruned {removed} orphaned note(s)");
            }
            Ok(())
        }
        Cmd::Grep {
            pattern,
            path,
            ignore_case,
            fixed,
            word,
            glob,
            file_type,
            scope,
            doc_path,
            after,
            before,
            context,
            only_matching,
            line_number,
            count,
            max_count,
            multiline,
        } => {
            let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
            glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?; // file-first: pick up new/changed docs
            let idx = glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
            let opts = glossa::grep::GrepOpts {
                ignore_case,
                fixed,
                word,
                glob,
                file_type,
                // -A/-B override the shared -C on their respective side.
                before: before.or(context).unwrap_or(0),
                after: after.or(context).unwrap_or(0),
                only_matching,
                line_number,
                count,
                max_count,
                multiline,
                line_cap: None,
                path: doc_path,
                scope,
            };
            // This arm is a CLIENT of the grep tool, not a second implementation of it: the tool
            // owns the notebook probe, the pattern pre-check, the line cap and the advisories, and
            // before this it owned them for the MCP server alone — `kb grep` reached past it into
            // the core and silently had none of them.
            //
            // The pretty-vs-pipe gate mirrors `search`'s `OutputFormat::Auto`: a pipe (the common
            // `kb grep ... | ...` case) stays byte-for-byte grep-compatible with no extra lines,
            // while a TTY takes the tool's own shape — the default window and line cap from
            // `with_default_context`, hits grouped under their chunk heading, and the advisory that
            // says why an answer is empty. A person at a terminal wants the same help the model
            // gets; a pipe wants none of it.
            let pretty = glossa::cli_fmt::stdout_is_tty();
            let opts = if pretty {
                opts.with_default_context()
            } else {
                opts
            };
            // An INLINE worker, exactly as `kb search` builds one: a matched document whose text
            // has moved on disk is repaired before the answer goes out, rather than reported with
            // text that no longer exists. No thread — the job runs on this one.
            let worker =
                glossa::index::worker::Worker::inline(rr.roots.clone(), rr.state_base.clone());
            let answer = glossa::tools::grep::answer(
                &rr.state_base,
                &idx,
                &pattern,
                &opts,
                &glossa::trace::TraceLog::disabled(),
                &glossa::retrieve::rerank::Refresher {
                    worker: &worker,
                    budget: glossa::index::worker::search_refresh_budget(),
                },
            );
            // A broken store and a refused pattern are both failures HERE, even though the model
            // reads the refusal as content: a command line reports on stderr and exits non-zero,
            // which is the contract a script relies on. The explanation itself is the tool's.
            if let Some(e) = &answer.failed {
                anyhow::bail!("{e}");
            }
            if let Some(reason) = answer.rejection() {
                anyhow::bail!("{reason}");
            }
            let (match_count, file_count) = answer.match_and_file_count();
            if pretty {
                println!("{}", glossa::tools::grep::render_for_agent(&answer));
                glossa::cli_fmt::summary(&[
                    ("matches", match_count.to_string()),
                    ("files", file_count.to_string()),
                ]);
            } else {
                let body = glossa::tools::grep::render_for_pipe(&answer);
                if !body.is_empty() {
                    println!("{body}");
                }
            }
            Ok(())
        }
        Cmd::Fd {
            pattern,
            scope,
            glob,
            full_path,
            case_sensitive,
            ignore_case,
            fixed_strings,
            extension,
            kind,
            max_depth,
            min_depth,
            exact_depth,
            exclude,
            changed_within,
            changed_before,
            size,
            max_results,
            first,
            details,
        } => {
            // No knowledge-base positional: the second positional is fd's SCOPE. The corpus comes
            // from `--root` or the nearest indexed root above the current directory, which is how
            // the MCP half is addressed too — so one syntax serves both surfaces.
            let rr = resolve_inputs(None, &root_flags, state_dir.clone())?;
            glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?; // file-first
            let idx = glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
            let snap = glossa::fdq::snapshot(&idx, &rr.roots, &rr.state_base)?;
            let (as_of, as_of_unknown) = snap.as_of_or_now();
            let flags = glossa::fdq::Flags {
                pattern,
                scope,
                glob,
                full_path,
                case_sensitive,
                ignore_case,
                fixed_strings,
                extensions: extension,
                kinds: kind,
                max_depth,
                min_depth,
                exact_depth,
                excludes: exclude,
                changed_within,
                changed_before,
                size,
                max_results,
                first,
                details,
            };
            // Relative bounds are measured back from NOW, not from the as-of: a corpus nobody has
            // touched for months carries a months-old as-of, and `--changed-within 1d` still means
            // the last day. The as-of is reported below, and `run` warns when it predates the
            // window asked about.
            let answer = glossa::fdq::run(&flags.to_query(glossa::fdq::now_secs())?, &snap);
            for line in &answer.lines {
                println!("{line}");
            }
            for notice in &answer.notices {
                glossa::cli_fmt::hint(notice);
            }
            if as_of_unknown {
                glossa::cli_fmt::hint(
                    "this index's manifest carries no write time, so the as-of below is the \
                     current moment rather than the age of the corpus state; the next `kb index` \
                     records one",
                );
            }
            if answer.lines.is_empty() {
                glossa::cli_fmt::hint(
                    "(nothing matched — the pattern is a REGEX over the name, smart-case; the \
                     second positional is a key prefix INSIDE the knowledge base, not the \
                     knowledge-base directory, which comes from --root or the nearest indexed \
                     root above the current directory)",
                );
            }
            let mut pairs = vec![
                ("matches", answer.lines.len().to_string()),
                (
                    "as-of",
                    glossa::graph::temporal::epoch_to_rfc3339(as_of as i64),
                ),
            ];
            if let Some(n) = answer.truncated {
                pairs.push(("truncated", n.to_string()));
            }
            glossa::cli_fmt::summary(&pairs);
            Ok(())
        }
        Cmd::Glob { pattern, path } => {
            let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
            glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?; // file-first: pick up new/changed docs
            let idx = glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
            // A glob the matcher refuses is a REJECTED QUERY, and the `grep` arm above now treats
            // one the same way: report it, and say how to write one that works. Before this the
            // bare globset message reached the user with no hint, even though the EMPTY answer
            // below has carried that hint all along.
            let docs = glossa::glob::glob_docs(&idx, &pattern).map_err(|e| {
                anyhow::anyhow!(
                    "{e} — ripgrep -g glob syntax: use * or **/* or *.{{pdf,md}}; matches PATHS                      not content; use `kb grep` or `kb search` for text"
                )
            })?;
            if docs.is_empty() {
                println!("(no documents match — ripgrep -g glob syntax: use * or **/* or *.{{pdf,md}}; matches PATHS not content; use `kb grep` or `kb search` for text)");
            } else {
                let n_docs = docs.len();
                for (p, n) in docs {
                    println!("{p}  ({n} chunks)");
                }
                // `glob` has no rg-style pipe mode (unlike search/grep) — it always ends in a summary.
                glossa::cli_fmt::summary(&[("docs", n_docs.to_string())]);
            }
            Ok(())
        }
        Cmd::Mcp {
            action,
            path,
            profile,
            trace,
            no_graph,
            no_watch,
            no_image,
            vision,
            source_file,
            dedup,
            transport,
            bind,
            allowed_hosts,
            auth_token,
            auth_token_file,
            insecure,
            session_idle_secs,
            #[cfg(feature = "tls")]
            tls_cert,
            #[cfg(feature = "tls")]
            tls_key,
            #[cfg(feature = "tls")]
            tls_client_ca,
            windows_service,
            service_name,
        } => match action {
            Some(McpAction::DumpTzTools { config_dir }) => {
                let n = glossa::tz_export::dump(&config_dir)?;
                println!(
                    "dump-tz-tools: wrote {} tool schemas and updated tensorzero.toml",
                    n
                );
                Ok(())
            }
            Some(McpAction::Service { action }) => glossa::service_cli::run(
                action,
                &root_flags,
                state_dir.as_deref(),
                config.as_deref(),
            ),
            None => {
                let c = &deploy_cfg;
                // Corpus (Spec A): fall through to the file's roots/state_dir ONLY when neither
                // --root nor GLOSSA_ROOTS is present (see `merge_corpus`).
                let (effective_roots, effective_state_dir) =
                    merge_corpus(&root_flags, state_dir.clone(), c);
                let rr =
                    resolve_inputs_traced(path, &effective_roots, effective_state_dir.clone())?;
                // The server's `index` tool (and the post-upgrade migration) prune through exactly
                // these roots, so a server started on its own state directory destroys the index on
                // its first pass. Same refusal as `Cmd::Index`, at startup rather than mid-serve.
                glossa::root::ensure_corpus_is_not_the_state_dir(
                    &rr.roots,
                    effective_state_dir.as_deref(),
                )?;
                // Server (Spec C): each setting is a clap Option<T> that already collapsed flag+env
                // via `env=`, so a plain two-tier pick/merge_list is correct here (no
                // GLOSSA_ROOTS-style 3-way trap).
                let bind = glossa::config::pick(
                    bind,
                    c.server.bind.clone(),
                    glossa::config::defaults::BIND.to_string(),
                );
                let transport = match glossa::config::pick_opt(
                    transport,
                    c.server
                        .transport
                        .as_deref()
                        .map(|s| <McpTransport as clap::ValueEnum>::from_str(s, true))
                        .transpose()
                        .map_err(anyhow::Error::msg)?,
                ) {
                    Some(t) => t,
                    None => McpTransport::Stdio, // = config::defaults::TRANSPORT
                };
                let session_idle_secs = glossa::config::pick(
                    session_idle_secs,
                    c.server.session_idle_secs,
                    glossa::config::defaults::SESSION_IDLE_SECS,
                );
                let allowed_hosts =
                    glossa::config::merge_list(allowed_hosts, c.server.allowed_hosts.clone());
                // stays Option<bool>; .unwrap_or(false) happens at the serve_streamable_http call
                // site (src/main.rs), unchanged.
                let insecure = glossa::config::pick_opt(insecure, c.server.insecure);
                #[cfg(feature = "tls")]
                let tls_cert =
                    glossa::config::pick_opt(tls_cert, c.tls.as_ref().and_then(|t| t.cert.clone()));
                #[cfg(feature = "tls")]
                let tls_key =
                    glossa::config::pick_opt(tls_key, c.tls.as_ref().and_then(|t| t.key.clone()));
                #[cfg(feature = "tls")]
                let tls_client_ca = glossa::config::pick_opt(
                    tls_client_ca,
                    c.tls.as_ref().and_then(|t| t.client_ca.clone()),
                );
                // auth_token is env/flag ONLY (never c.server.*) — validate_static already rejected
                // a token key in the file at load time, so there is nothing to merge here.
                // `--auth-token-file` resolves here, before `ServeParams` — so the startup
                // interlock and the auth middleware both see the token the file carries. The file
                // wins over `--auth-token`/`GLOSSA_MCP_TOKEN`: the explicit path is the newer, more
                // deliberate statement, and silently preferring the env var would make a migration
                // look like it worked while still serving the old secret.
                let auth_token = match auth_token_file {
                    Some(ref p) => {
                        if auth_token.is_some() {
                            ::tracing::warn!(
                                path = %p.display(),
                                "both a token value (--auth-token/GLOSSA_MCP_TOKEN) and \
                                 --auth-token-file are set; using the file"
                            );
                        }
                        Some(glossa::serve_guard::read_token_file(p)?)
                    }
                    None => auth_token,
                };
                // `-N`/`--noimage` (hidden, env `GLOSSA_NO_IMAGE`) is a veto over `--vision`, not a
                // no-op — see ServerFlags::no_image. The veto staying in force is correct; what was
                // missing is any log line, so a leftover GLOSSA_NO_IMAGE in a service environment
                // silently defeated an explicit --vision with nothing in the startup output to say
                // why.
                if no_image && vision {
                    ::tracing::warn!(
                        "--vision requested but images are disabled by -N/--noimage or \
                         GLOSSA_NO_IMAGE; images will stay off"
                    );
                }
                let params = ServeParams {
                    roots: rr.roots,
                    state_base: rr.state_base,
                    profile: glossa::mcp::Profile::from(profile),
                    trace,
                    no_graph,
                    no_watch,
                    // Images are opt-in via --vision; the legacy --noimage still forces them off.
                    no_image: no_image || !vision,
                    // get_source_file is opt-in via --source-file (off by default).
                    no_source_file: !source_file,
                    // Anti-loop dedup is opt-in via a bare --dedup (SetTrue); absent = off, which
                    // equals config::defaults::DEDUP (the same const the eval harness's default
                    // matches, so eval and prod can't diverge).
                    dedup,
                    transport,
                    bind,
                    allowed_hosts,
                    auth_token,
                    insecure,
                    session_idle_secs,
                    #[cfg(feature = "tls")]
                    tls_cert,
                    #[cfg(feature = "tls")]
                    tls_key,
                    #[cfg(feature = "tls")]
                    tls_client_ca,
                };
                if windows_service {
                    // Launched by the SCM (binPath carries --windows-service): hand off to the
                    // shared service dispatcher, which runs run_serve under SCM control
                    // (Stop/Shutdown → cancel) on Windows, or a Ctrl-C bridge off Windows.
                    let name = service_name.unwrap_or_else(|| "glossa".to_string());
                    return glossa::service::run_as_service(
                        name,
                        Box::new(move |cancel, on_ready| {
                            run_serve(params, cancel, false, Some(on_ready))
                        }),
                    );
                }
                // Foreground: OS signals (Ctrl-C / SIGTERM) drive graceful shutdown.
                run_serve(
                    params,
                    tokio_util::sync::CancellationToken::new(),
                    true,
                    None,
                )?;
                Ok(())
            }
        },
        #[cfg(feature = "graph")]
        Cmd::Graph { action } => match action {
            GraphAction::Stats { path } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                println!("{}", glossa::tools::graph_stats(&g));
                Ok(())
            }
            GraphAction::Glossary {
                query,
                path,
                as_of,
                scope,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?; // file-first: pick up new/changed docs
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let trace = glossa::trace::TraceLog::disabled();
                let spec = glossa::tools::ChainSpec::from_ontology(
                    &glossa::graph::ontology::Ontology::load_or_default(&rr.state_base),
                );
                let stale = glossa::tools::StaleChecker::new(rr.roots.clone());
                // `glossary_with_query_counted` returns the rendered body AND the count of entity
                // matches actually shown in it (post `--as-of`/`--scope` filtering) — using that
                // count (rather than a separate unfiltered `resolve()`) means the summary can never
                // overstate what's above it when either flag narrows the result. The rendered body
                // itself is shared verbatim with the MCP `glossary` tool and stays untouched here —
                // it feeds an agent reader directly, so its content/formatting isn't part of the CLI
                // output contract.
                let (body, matches) = glossa::tools::glossary_with_query_counted(
                    &idx,
                    &g,
                    &query,
                    None,
                    &spec,
                    &trace,
                    as_of.as_deref(),
                    Some(&stale),
                    scope.as_deref(),
                );
                println!("{body}");
                glossa::cli_fmt::summary(&[("matches", matches.to_string())]);
                Ok(())
            }
            GraphAction::Query { sql, path } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?;
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let trace = glossa::trace::TraceLog::disabled();
                println!("{}", glossa::tools::sql(&idx, &g, &sql, &trace));
                Ok(())
            }
            GraphAction::Ls {
                path,
                node_type,
                limit,
                as_of,
                now: _now,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let at = as_of
                    .as_deref()
                    .map(glossa::graph::temporal::normalize_point)
                    .transpose()?;
                let nodes = g.all_nodes()?;
                match node_type {
                    None => {
                        // per-type summary — the browse overview
                        let mut counts: std::collections::BTreeMap<String, usize> =
                            std::collections::BTreeMap::new();
                        for n in &nodes {
                            if let Some(a) = &at {
                                if !g.visible_at(&n.id, a)? {
                                    continue;
                                }
                            }
                            *counts.entry(n.node_type.clone()).or_default() += 1;
                        }
                        for (t, c) in &counts {
                            println!("{t}: {c}");
                        }
                        glossa::cli_fmt::hint(
                            "(use --type <T> to list nodes, or `kb graph search <query>`)",
                        );
                        let total: usize = counts.values().sum();
                        glossa::cli_fmt::summary(&[
                            ("types", counts.len().to_string()),
                            ("nodes", total.to_string()),
                        ]);
                    }
                    Some(t) => {
                        let mut matched = Vec::new();
                        for n in nodes.iter().filter(|n| n.node_type == t) {
                            if let Some(a) = &at {
                                if !g.visible_at(&n.id, a)? {
                                    continue;
                                }
                            }
                            matched.push(n);
                        }
                        for n in matched.iter().take(limit) {
                            println!("{}  [{}]  {}", n.id, n.node_type, n.label);
                        }
                        if matched.len() > limit {
                            glossa::cli_fmt::hint(&format!(
                                "… {} more (--limit to show more)",
                                matched.len() - limit
                            ));
                        }
                        glossa::cli_fmt::summary(&[
                            ("matches", matched.len().to_string()),
                            ("shown", matched.len().min(limit).to_string()),
                        ]);
                    }
                }
                Ok(())
            }
            GraphAction::Generalize { path, merge } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let ont = glossa::graph::ontology::Ontology::load_or_default(&rr.state_base);
                let mut opts = glossa::graph::generalize::apply::Opts::from_ontology(
                    &ont,
                    glossa::trace::now_ms(),
                );
                opts.apply_merges = merge;
                let r = glossa::graph::generalize::apply::generalize(&g, &opts)?;
                glossa::cli_fmt::summary(&[
                    ("inferred_edges", r.inferred_edges.to_string()),
                    ("similar_edges", r.similar_edges.to_string()),
                    ("communities", r.communities.to_string()),
                    ("merge_candidates", r.merge_candidates.to_string()),
                    ("merged_nodes", r.merged_nodes.to_string()),
                ]);
                Ok(())
            }
            GraphAction::Doctor {
                path,
                prune_incomplete,
                mut prune_ungrounded,
                mut prune_dangling,
                mut prune_stale,
                force,
                relink,
            } => {
                // Refuse the combo BEFORE any work: resolving roots, opening the store, diagnosing,
                // backing up, relinking, or pruning. A `--relink` + `--prune-*` in one run would
                // prune against the report computed before relink ran, deleting the very nodes
                // relink just re-grounded (see `relink_prune_conflict`'s doc comment).
                if glossa::graph::doctor::relink_prune_conflict(
                    relink,
                    prune_incomplete,
                    prune_ungrounded,
                    prune_dangling,
                    prune_stale,
                ) {
                    anyhow::bail!(
                        "--relink cannot be combined with --prune-* in one run: relink re-grounds \
                         nodes that the prune (computed before relink) would then delete. Run `kb \
                         graph doctor --relink` first, then re-run doctor to prune what truly \
                         remains."
                    );
                }
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let (ont, ont_origin) =
                    glossa::graph::ontology::Ontology::load_or_default_checked(&rr.state_base);
                // `doctor()` loads every node/edge, re-stats each grounded doc for staleness, and
                // classifies relink candidates -- on a large graph that's real wall-clock time with
                // no output until it's done. Shares the same kbx-style spinner as `eval` via
                // `glossa::cli_fmt::progress_bar` (TTY-gated, hidden under CI/redirected output).
                // A coarse two-phase bar: "diagnose" (doctor()) and, when `--relink` will apply,
                // "relink". Cleared BEFORE the report `print!` and before any prune/relink
                // `println!`s below -- no live bar is ever on screen while other output prints.
                let phases: u64 = if relink { 2 } else { 1 };
                let pb = glossa::cli_fmt::progress_bar(phases, false);
                // Same reason as `kb index`: `doctor()` logs, and a log line through a live bar
                // tears it.
                glossa::cli_fmt::set_active_bar(Some(pb.clone()));
                pb.set_prefix("diagnosing");
                let report = glossa::graph::doctor::doctor(&g, &ont, &rr.roots)?;
                pb.inc(1);
                pb.finish_and_clear();
                glossa::cli_fmt::set_active_bar(None);
                print!("{}", glossa::graph::ops::fmt_doctor_report(&report));
                if relink && !report.relink.relinkable.is_empty() {
                    // Non-destructive, but back up the DB first anyway — this rewrites edges/nodes
                    // in place and there's no undo command yet. Shared with the MCP `graph_doctor`
                    // relink so neither entry point can drift into running without a restore point.
                    glossa::graph::doctor::backup_before_relink(&rr.state_base)?;
                    let applied = glossa::graph::doctor::apply_relink(&g, &report.relink)?;
                    // Bar was already `finish_and_clear()`ed before the report print above, so this
                    // inc is bookkeeping only (the "relink" phase completing) -- it draws nothing,
                    // preserving the collision-safe ordering (no live bar during `println!`s).
                    pb.inc(1);
                    // Action confirmation, not part of the diagnostic report — stderr, so the
                    // report's stdout still ends with exactly the one summary block above.
                    glossa::cli_fmt::note(&format!(
                        "relinked: {} edges ({} duplicate edges dropped)",
                        applied.repointed, applied.dropped
                    ));
                }
                // A present-but-broken `.glossa/ontology.toml` silently defaulted the ontology, so
                // every type/grounding/terminal classification the report is built on is garbage —
                // refuse ALL destructive buckets outright (a missing file is fine: that's the legit
                // default-ontology case, guarded per-bucket below by the symptom checks).
                if (prune_incomplete || prune_ungrounded || prune_dangling || prune_stale) && !force
                {
                    if let Some(reason) =
                        glossa::graph::doctor::ontology_defaulted_prune_risk(ont_origin)
                    {
                        anyhow::bail!("{reason}");
                    }
                }
                // Collect (bucket, reason) only when a guard actually refuses a REQUESTED bucket —
                // each push below is gated on `prune_X && !force`, so a non-empty collection can
                // only mean "this bucket was asked for and a guard said no". `prune_incomplete` has
                // no guard, so it never contributes here (see the exit check after `prune()` below).
                let mut refusals: Vec<(&'static str, String)> = Vec::new();
                if prune_ungrounded && !force {
                    if let Some(reason) = glossa::graph::doctor::bucket_prune_risk(
                        report.ungrounded.len(),
                        "ungrounded",
                        &report,
                        &g,
                        &ont,
                    ) {
                        prune_ungrounded = false;
                        glossa::cli_fmt::note(&format!(
                            "ungrounded prune REFUSED: {reason}\nre-run with --force to override."
                        ));
                        refusals.push(("ungrounded", reason));
                    }
                }
                if prune_stale && !force {
                    if let Some(reason) = glossa::graph::doctor::bucket_prune_risk(
                        report.stale.len(),
                        "stale",
                        &report,
                        &g,
                        &ont,
                    ) {
                        prune_stale = false;
                        glossa::cli_fmt::note(&format!(
                            "stale prune REFUSED: {reason}\nre-run with --force to override."
                        ));
                        refusals.push(("stale", reason));
                    }
                }
                if prune_dangling && !force {
                    if let Some(reason) =
                        glossa::graph::doctor::dangling_prune_risk(&report, &g, &ont)
                    {
                        prune_dangling = false;
                        glossa::cli_fmt::note(&format!(
                            "dangling prune REFUSED: {reason}\nre-run with --force to override."
                        ));
                        refusals.push(("dangling", reason));
                    }
                }
                if prune_incomplete || prune_ungrounded || prune_dangling || prune_stale {
                    let (inc, ung, dang, stale) = glossa::graph::doctor::prune(
                        &g,
                        &report,
                        &glossa::graph::doctor::PruneOpts {
                            incomplete: prune_incomplete,
                            ungrounded: prune_ungrounded,
                            dangling: prune_dangling,
                            stale: prune_stale,
                        },
                    )?;
                    // Action confirmation (see note above the `relinked:` line) — stderr, keeping
                    // the diagnostic report's summary block the last thing on stdout.
                    glossa::cli_fmt::note(&format!(
                        "pruned: incomplete={inc} ungrounded={ung} dangling={dang} stale={stale}"
                    ));
                } else if !refusals.is_empty() {
                    // Every bucket that was actually requested got refused by a guard (the only
                    // bucket exempt from this path is `prune_incomplete`, which has no guard and
                    // so would have kept the `if` above true -- it is therefore never requested
                    // here). A fully-refused prune is not a success: nothing the caller asked for
                    // happened, and the only record of why was a stderr note no scheduler reads.
                    let names: Vec<&str> = refusals.iter().map(|(name, _)| *name).collect();
                    let details = refusals
                        .iter()
                        .map(|(name, reason)| format!("  - {name}: {reason}"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    anyhow::bail!(
                        "prune refused for every requested bucket ({}); re-run with --force to \
                         override:\n{details}",
                        names.join(", ")
                    );
                }
                Ok(())
            }
            GraphAction::Near {
                node_id,
                path,
                depth,
                types,
                as_of,
                now: _now,
                scope,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let filter = if types.is_empty() {
                    None
                } else {
                    Some(types.as_slice())
                };
                let at = as_of
                    .as_deref()
                    .map(glossa::graph::temporal::normalize_point)
                    .transpose()?;
                // `Near` is a multi-hop BFS lister (`traverse::neighbors`), a different primitive
                // from the `neighbors` MCP tool (1-hop typed edges, `tools::neighbors`) — it has no
                // shared core fn to thread `scope` through, so filter its output ids directly here
                // with the same doc-attribution rule (`tools::owning_doc`/`in_scope`) the tools use.
                let scope_glob = glossa::tools::compile_scope(scope.as_deref())
                    .map_err(|e| anyhow::anyhow!(e))?;
                for id in glossa::graph::traverse::neighbors(&g, &node_id, filter, depth)? {
                    if let Some(a) = &at {
                        if !g.visible_at(&id, a)? {
                            continue;
                        }
                    }
                    if !glossa::tools::in_scope(
                        scope_glob.as_ref(),
                        glossa::tools::owning_doc(&g, &id).as_deref(),
                    ) {
                        continue;
                    }
                    // Section ids are opaque ordinals (`<path>#<n>`); print the node label
                    // (heading) alongside so the output stays human-readable.
                    match g.get_node(&id)? {
                        Some(n) if !n.label.is_empty() && n.label != id => {
                            println!("{id}  {}", n.label)
                        }
                        _ => println!("{id}"),
                    }
                }
                Ok(())
            }
            GraphAction::Node {
                node_id,
                path,
                as_of,
                now,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let at = as_of
                    .as_deref()
                    .map(glossa::graph::temporal::normalize_point)
                    .transpose()?;
                if let Some(a) = &at {
                    if !g.visible_at(&node_id, a)? {
                        println!("node not found: {node_id}");
                        return Ok(());
                    }
                }
                match g.get_node(&node_id)? {
                    Some(n) => {
                        let mut edges = g.outgoing(&node_id)?;
                        if let Some(a) = &at {
                            let mut kept = Vec::with_capacity(edges.len());
                            for e in edges {
                                if g.visible_at(&e.to, a)? {
                                    kept.push(e);
                                }
                            }
                            edges = kept;
                        }
                        print!("{}", glossa::cli_fmt::render_node(&n, &edges));
                        if let Some(v) = g.validity_for(&node_id)? {
                            let from_disp = v.valid_from_raw.as_deref().unwrap_or("(open)");
                            let to_disp = v.valid_to_raw.as_deref().unwrap_or("(open)");
                            println!("  valid:  {from_disp} .. {to_disp}");
                            // Reference instant: --as-of if given, else --now, else system time.
                            let reference = match (&at, &now) {
                                (Some(a), _) => a.clone(),
                                (None, Some(nw)) => glossa::graph::temporal::normalize_point(nw)?,
                                (None, None) => {
                                    epoch_to_rfc3339((glossa::trace::now_ms() / 1000) as i64)
                                }
                            };
                            let superseded = g
                                .incoming(&node_id)?
                                .iter()
                                .any(|e| e.edge_type == "SUPERSEDES");
                            let status = glossa::graph::temporal::status(
                                v.valid_from.as_deref(),
                                v.valid_to.as_deref(),
                                superseded,
                                &reference,
                            );
                            let status_str = match status {
                                glossa::graph::temporal::Status::Future => "future",
                                glossa::graph::temporal::Status::Current => "current",
                                glossa::graph::temporal::Status::Expired => "expired",
                                glossa::graph::temporal::Status::Superseded => "superseded",
                            };
                            println!("  status: {status_str}");
                        }
                    }
                    None => println!("node not found: {node_id}"),
                }
                Ok(())
            }
            GraphAction::Reach {
                from,
                relation,
                to,
                path,
                no_bridge,
                max_depth,
                scope,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?;
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let ont = glossa::graph::ontology::Ontology::load_or_default(&rr.state_base);
                let trace = glossa::trace::TraceLog::disabled();
                println!(
                    "{}",
                    glossa::tools::reach(
                        &idx,
                        &g,
                        &ont,
                        Some(&from),
                        None,
                        None,
                        relation.as_deref(),
                        to.as_deref(),
                        None,
                        None,
                        max_depth,
                        !no_bridge,
                        &trace,
                        scope.as_deref(),
                    )
                );
                Ok(())
            }
            GraphAction::Dump {
                path,
                node_type,
                format,
                as_of,
                now: _now,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                let path = rr.state_base;
                let g = glossa::graph::store::GraphStore::open(&path)?;
                let at = as_of
                    .as_deref()
                    .map(glossa::graph::temporal::normalize_point)
                    .transpose()?;
                match format.as_str() {
                    "text" => {
                        let mut nodes = g.all_nodes()?;
                        nodes.sort_by(|a, b| a.node_type.cmp(&b.node_type).then(a.id.cmp(&b.id)));
                        for n in &nodes {
                            if node_type.as_deref().is_some_and(|t| t != n.node_type) {
                                continue;
                            }
                            if let Some(a) = &at {
                                if !g.visible_at(&n.id, a)? {
                                    continue;
                                }
                            }
                            let al = if n.aliases.is_empty() {
                                String::new()
                            } else {
                                format!("  ({})", n.aliases.join(", "))
                            };
                            println!("[{}] {}  {}{}", n.node_type, n.id, n.label, al);
                            for e in g.outgoing(&n.id)? {
                                if let Some(a) = &at {
                                    if !g.visible_at(&e.to, a)? {
                                        continue;
                                    }
                                }
                                println!("    -{}-> {}", e.edge_type, e.to);
                            }
                        }
                    }
                    "json" | "dot" | "graphml" | "html" => {
                        use glossa::graph::io::{collect, to_dot, to_graphml, to_html, to_json};
                        let mut export = collect(&g, node_type.as_deref())?;
                        if let Some(a) = &at {
                            let mut visible_ids = std::collections::HashSet::new();
                            for n in &export.nodes {
                                if g.visible_at(&n.id, a)? {
                                    visible_ids.insert(n.id.clone());
                                }
                            }
                            export.nodes.retain(|n| visible_ids.contains(&n.id));
                            let mut kept_edges = Vec::with_capacity(export.edges.len());
                            for e in export.edges {
                                // An endpoint outside the exported node set (e.g. a structural
                                // node) is checked directly — absent-from-export doesn't mean
                                // hidden-by-as-of.
                                let from_ok =
                                    visible_ids.contains(&e.from) || g.visible_at(&e.from, a)?;
                                let to_ok =
                                    visible_ids.contains(&e.to) || g.visible_at(&e.to, a)?;
                                if from_ok && to_ok {
                                    kept_edges.push(e);
                                }
                            }
                            export.edges = kept_edges;
                        }
                        match format.as_str() {
                            "json" => print!("{}", to_json(&export)?),
                            "dot" => print!("{}", to_dot(&export)),
                            "graphml" => print!("{}", to_graphml(&export)),
                            "html" => print!("{}", to_html(&g, &export, &path)),
                            _ => unreachable!(),
                        }
                    }
                    other => anyhow::bail!(
                        "unknown format {:?} — valid formats: text, json, dot, graphml, html",
                        other
                    ),
                }
                Ok(())
            }
            GraphAction::Import {
                file,
                path,
                format,
                mode,
            } => {
                let fmt = format.as_deref().map(|s| s.to_string()).unwrap_or_else(|| {
                    file.extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("json")
                        .to_string()
                });
                if fmt != "json" {
                    anyhow::bail!("import supports json only (graphml/dot are export-only)");
                }
                let contents = std::fs::read_to_string(&file)?;
                let export = glossa::graph::io::from_json(&contents)?;
                let ont = glossa::graph::ontology::Ontology::load_or_default(&path);
                let now = glossa::trace::now_ms();
                let g = glossa::graph::store::GraphStore::open(&path)?;
                // This arm takes its corpus straight from the positional `path` and never resolves
                // multi-root inputs (its siblings call `resolve_inputs`; it does not). One
                // unlabelled root is exactly what `doc_file_in` treats as `root.join(key)`, so this
                // reproduces what the importer did when it took a single `&Path`. Giving `graph
                // import` real root resolution is a separate change, not part of this fix.
                let roots = [glossa::root::Root {
                    label: String::new(),
                    path: path.clone(),
                }];
                let (pruned, n, ed) =
                    glossa::graph::io::import_layer(&g, &ont, export, now, &roots, mode.into())?;
                println!(
                    "graph import ({}): pruned {pruned}, +{n} nodes, +{ed} edges",
                    match mode {
                        ImportModeArg::Merge => "merge",
                        ImportModeArg::Replace => "replace",
                    }
                );
                Ok(())
            }
            GraphAction::Prune {
                path,
                node_type,
                source,
                dry_run,
            } => {
                let g = glossa::graph::store::GraphStore::open(&path)?;
                let mut total = 0;
                let mut would_remove = 0;
                for t in &node_type {
                    match &source {
                        // Source-scoped: delete only the nodes of this type grounded in a matching doc.
                        Some(src) => {
                            let ids = g.ids_of_type_grounded_in(t, src)?;
                            if dry_run {
                                would_remove += ids.len();
                                println!(
                                    "graph prune (dry-run): {} {t} grounded in *{src}* would be removed:",
                                    ids.len()
                                );
                                for id in &ids {
                                    let label =
                                        g.get_node(id)?.map(|n| n.label).unwrap_or_default();
                                    println!("  {id}  {label}");
                                }
                            } else {
                                let n = g.delete_nodes(&ids)?;
                                println!(
                                    "graph prune: removed {n} entries ({} {t} nodes grounded in *{src}*)",
                                    ids.len()
                                );
                                total += n;
                            }
                        }
                        // Whole-type wipe (original behavior).
                        None => {
                            if dry_run {
                                let ids = g.ids_of_type(t)?;
                                would_remove += ids.len();
                                println!(
                                    "graph prune (dry-run): all {} {t} nodes would be removed",
                                    ids.len()
                                );
                            } else {
                                let n = g.delete_by_type(t)?;
                                println!("graph prune: removed {n} entries of type {t}");
                                total += n;
                            }
                        }
                    }
                }
                if dry_run {
                    glossa::cli_fmt::summary(&[("would_remove", would_remove.to_string())]);
                } else {
                    glossa::cli_fmt::summary(&[("removed", total.to_string())]);
                }
                Ok(())
            }
            #[cfg(feature = "constraint")]
            GraphAction::Build {
                path,
                doc,
                tables_dir,
            } => {
                let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                glossa::index::store::ensure_fresh_at(&rr.roots, &rr.state_base)?;
                let tables = tables_dir.unwrap_or_else(|| {
                    glossa::notebook::notes_root(&rr.state_base)
                        .join(glossa::notebook::mirror_dir_for_doc(&doc))
                });
                let idx =
                    glossa::index::store::DocIndex::open_or_create_at(&rr.roots, &rr.state_base)?;
                let g = glossa::graph::store::GraphStore::open(&rr.state_base)?;
                let ont = glossa::graph::ontology::Ontology::load_or_default(&rr.state_base);
                let report = glossa::tables::tables_to_graph(&idx, &g, &ont, &doc, &tables)?;
                for line in &report.lines {
                    println!("{line}");
                }
                Ok(())
            }
        },
        #[cfg(feature = "graph")]
        Cmd::Ontology { action } => {
            use glossa::ontology_templates as ot;
            match action {
                OntologyAction::List { family, tier } => {
                    let mut cat = ot::catalog();
                    cat.sort_by(|a, b| {
                        a.tier
                            .cmp(&b.tier)
                            .then(a.family.cmp(&b.family))
                            .then(a.name.cmp(&b.name))
                    });
                    let mut shown = 0usize;
                    for t in cat {
                        if let Some(f) = &family {
                            if t.family.as_deref() != Some(f.as_str()) {
                                continue;
                            }
                        }
                        if let Some(n) = tier {
                            if t.tier != n {
                                continue;
                            }
                        }
                        let desc = t.description.as_deref().unwrap_or("");
                        let fam = t.family.as_deref().unwrap_or("-");
                        println!("[tier {}] {:<18} {:<12} {}", t.tier, t.name, fam, desc);
                        shown += 1;
                    }
                    glossa::cli_fmt::summary(&[("presets", shown.to_string())]);
                    Ok(())
                }
                OntologyAction::Show { name } => {
                    let canon = ot::resolve(&name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown preset '{name}' — did you mean: {}? (kb ontology list)",
                            ot::nearest(&name, 3).join(", ")
                        )
                    })?;
                    print!("{}", ot::raw(&canon).unwrap());
                    Ok(())
                }
                OntologyAction::Init {
                    path,
                    template,
                    force,
                } => {
                    // The preset always materializes under the STATE base — see the matching note
                    // at `kb index --ontology` above.
                    let rr = resolve_inputs(path, &root_flags, state_dir.clone())?;
                    match ot::write_template(&rr.state_base, &template, force)? {
                        ot::Written::Created => glossa::cli_fmt::note(&format!(
                            "wrote '{template}' to .glossa/ontology.toml"
                        )),
                        ot::Written::Overwritten => glossa::cli_fmt::note(&format!(
                            "overwrote .glossa/ontology.toml with '{template}'"
                        )),
                        ot::Written::Kept => anyhow::bail!(
                            ".glossa/ontology.toml already exists — pass --force to replace it"
                        ),
                    }
                    glossa::cli_fmt::summary(&[("template", template.clone())]);
                    Ok(())
                }
                OntologyAction::Suggest { text } => {
                    let q = text.join(" ");
                    let hits = ot::suggest(&q, 5);
                    if hits.is_empty() {
                        println!("no preset matched — try `kb ontology list`");
                    }
                    let n = hits.len();
                    for (name, score) in hits {
                        println!("{name}\t(score {score})");
                    }
                    glossa::cli_fmt::summary(&[("hits", n.to_string())]);
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod cli_root_wiring_tests {
    use super::*;

    #[test]
    fn kb_mcp_service_parses_and_mcp_corpus_still_serves() {
        // Change 2: `kb mcp service <action>` nests under mcp (via the existing McpAction enum).
        let cli = Cli::try_parse_from(["kb", "mcp", "service", "status", "svc-x"]).unwrap();
        match cli.cmd {
            Cmd::Mcp {
                action: Some(McpAction::Service { action }),
                ..
            } => assert!(matches!(
                action,
                glossa::service_cli::ServiceAction::Status(_)
            )),
            _ => panic!("expected Mcp -> Service(Status)"),
        }
        // Non-breaking: `kb mcp <corpus>` still parses as serve (no subcommand).
        let cli = Cli::try_parse_from(["kb", "mcp", "somecorpus"]).unwrap();
        match cli.cmd {
            Cmd::Mcp {
                action: None, path, ..
            } => assert_eq!(path.as_deref(), Some(std::path::Path::new("somecorpus"))),
            _ => panic!("expected Mcp serve (action=None)"),
        }
    }

    #[test]
    fn mcp_profile_rejects_invalid_value_instead_of_defaulting_to_reader() {
        // A typo used to silently resolve to `Profile::Reader` (glossa::mcp::Profile::parse's old
        // fallback) with no diagnostic. `ProfileArg` is a clap::ValueEnum now, so clap itself
        // refuses the value at parse time and names the valid ones.
        let Err(err) = Cli::try_parse_from(["kb", "mcp", "somecorpus", "--profile", "edtior"])
        else {
            panic!("invalid --profile must be rejected, not silently defaulted");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("edtior")
                && msg.contains("reader")
                && msg.contains("editor")
                && msg.contains("full"),
            "error should name the bad value and the three valid ones, got: {msg}"
        );
    }

    #[test]
    fn mcp_profile_accepts_the_three_valid_values() {
        for (arg, want) in [
            ("reader", ProfileArg::Reader),
            ("editor", ProfileArg::Editor),
            ("full", ProfileArg::Full),
        ] {
            let cli = Cli::try_parse_from(["kb", "mcp", "somecorpus", "--profile", arg]).unwrap();
            match cli.cmd {
                Cmd::Mcp { profile, .. } => assert_eq!(
                    glossa::mcp::Profile::from(profile),
                    glossa::mcp::Profile::from(want)
                ),
                _ => panic!("expected Mcp serve"),
            }
        }
    }

    #[test]
    fn glossa_roots_env_and_flag_merge_flag_wins() {
        // flag > env: a --root flag present suppresses GLOSSA_ROOTS entirely (precedence contract).
        let inputs = build_root_inputs(
            None,
            &["docs=/mnt/a".to_string()],
            Some("specs=/mnt/b".to_string()),
            None,
        )
        .unwrap();
        assert_eq!(inputs.roots.len(), 1);
        assert_eq!(inputs.roots[0].label, "docs");
    }

    #[test]
    fn glossa_roots_env_used_when_no_flag_given() {
        let inputs = build_root_inputs(
            None,
            &[],
            Some("specs=/mnt/b\n\ndocs=/mnt/a".to_string()),
            None,
        )
        .unwrap();
        assert_eq!(inputs.roots.len(), 2, "blank env lines are skipped");
        assert_eq!(inputs.roots[0].label, "specs");
        assert_eq!(inputs.roots[1].label, "docs");
    }

    #[test]
    fn state_dir_without_path_errors_through_resolve_inputs() {
        let state = tempfile::tempdir().unwrap();
        let err = resolve_inputs(None, &[], Some(state.path().to_path_buf())).unwrap_err();
        assert!(err.to_string().contains("corpus path"), "got: {err}");
    }
}

/// Docs-vs-CLI drift guard for the `kb` binary: every `--flag` and depth-0 subcommand a doc
/// claims in a `kb ...` command context must be a real flag/subcommand `Cli` would accept. Two
/// documentation passes this week corrected ~130 wrong claims that CI never caught, because CI
/// lints Rust only — a green run on a docs-only change proves nothing about the docs. This test
/// is the mechanical half of the fix: it does not check prose, defaults, or release-asset names
/// (see `glossa::doc_lint` module docs and the module-level rationale there for what's deliberately
/// out of scope, in particular why subcommands are checked only one level deep).
#[cfg(test)]
mod kb_docs_cli_drift_tests {
    use super::*;
    use clap::CommandFactory;
    use glossa::doc_lint::{extract_claims, find_markdown_files, find_violations};
    use std::collections::HashSet;
    use std::path::Path;

    /// Recursively collect every long-flag name (including hidden ones and aliases — hidden
    /// doesn't mean nonexistent) and every subcommand name (including aliases), at every depth,
    /// from a clap `Command` tree. This is the truth `kb`'s doc claims are checked against.
    ///
    /// `cmd.build()` first: an UNBUILT `Command` (what `Cli::command()` returns) doesn't carry
    /// clap's own auto-generated `--help`/`--version` in `get_arguments()` yet — those are added
    /// during the build step clap normally runs as part of parsing, which a plain `command()` call
    /// skips. `build()` is the public, recursive hook documented for exactly this: "introspecting
    /// on all included Commands" without actually parsing anything.
    fn collect_command_tree(mut cmd: clap::Command) -> (HashSet<String>, HashSet<String>) {
        cmd.build();
        let mut flags = HashSet::new();
        let mut subs = HashSet::new();
        collect_into(&cmd, &mut flags, &mut subs);
        (flags, subs)
    }

    fn collect_into(cmd: &clap::Command, flags: &mut HashSet<String>, subs: &mut HashSet<String>) {
        for arg in cmd.get_arguments() {
            if let Some(long) = arg.get_long() {
                flags.insert(long.to_string());
            }
            for alias in arg.get_all_aliases().into_iter().flatten() {
                flags.insert(alias.to_string());
            }
        }
        for sub in cmd.get_subcommands() {
            subs.insert(sub.get_name().to_string());
            for alias in sub.get_all_aliases() {
                subs.insert(alias.to_string());
            }
            collect_into(sub, flags, subs);
        }
    }

    /// Tokens the context rule (command word is `kb`) cannot tell apart from a real claim.
    /// Exemptions live here, next to the assertion they soften, instead of in a central
    /// allowlist file — so each one stays visible and the list stays honest and small. If this
    /// ever needs more than a handful of entries, the context rule itself is too loose; tighten
    /// that instead of growing this list.
    const EXEMPT_FLAGS: &[&str] = &[];
    const EXEMPT_SUBCOMMANDS: &[&str] = &[];

    /// Regression guard for the `cmd.build()` call in `collect_command_tree`: without it, clap's
    /// own auto-generated `--help`/`--version` silently vanish from the collected set, and every
    /// doc that (correctly) shows `kb --version` or `kb <subcommand> --help` starts failing.
    #[test]
    fn collect_command_tree_includes_clap_auto_generated_help_and_version() {
        let (flags, _subs) = collect_command_tree(Cli::command());
        assert!(
            flags.contains("help"),
            "clap's auto --help must be in the collected set: {flags:?}"
        );
        assert!(
            flags.contains("version"),
            "clap's auto --version must be in the collected set: {flags:?}"
        );
    }

    // The docs describe the DEFAULT build, whose CLI is a strict superset of every other one: with
    // `graph` off, `kb graph …` / `kb ontology …` and their whole subtrees (`prune`, `heal`, `show`,
    // …) are gone from `Cli::command()`, so every CORRECT doc line naming one reads as drift. The
    // guard only means something where the surface is complete, and CI runs it over the same docs
    // in the default and all-features rows — a doc naming a nonexistent NON-graph subcommand is
    // caught there identically.
    #[test]
    #[cfg(feature = "graph")]
    fn docs_do_not_claim_a_kb_flag_or_subcommand_that_does_not_exist() {
        let (flags, subs) = collect_command_tree(Cli::command());
        assert!(
            flags.len() >= 15,
            "suspiciously few flags extracted from Cli::command(): {}",
            flags.len()
        );
        assert!(
            subs.len() >= 10,
            "suspiciously few subcommands extracted from Cli::command(): {}",
            subs.len()
        );

        let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let roots = [
            ws_root.join("docs"),
            ws_root.join("deploy"),
            ws_root.join("README.md"),
        ];
        let root_refs: Vec<&Path> = roots.iter().map(|p| p.as_path()).collect();
        let files = find_markdown_files(&root_refs);
        assert!(
            files.len() >= 25,
            "suspiciously few markdown files scanned ({}) — is the walk even running?",
            files.len()
        );
        assert!(
            !files.iter().any(|f| f
                .to_string_lossy()
                .replace('\\', "/")
                .contains("docs/superpowers/")),
            "docs/superpowers/ (gitignored, untracked audit reports) must stay excluded: {files:?}"
        );

        let mut total_claims = 0usize;
        let mut violations = Vec::new();
        for file in &files {
            let text = std::fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("reading {}: {e}", file.display()));
            let claims = extract_claims(&text, "kb");
            total_claims += claims.len();
            violations.extend(find_violations(
                "kb",
                &file.display().to_string(),
                &claims,
                &flags,
                &subs,
                EXEMPT_FLAGS,
                EXEMPT_SUBCOMMANDS,
            ));
        }
        assert!(
            total_claims >= 20,
            "suspiciously few kb command claims extracted ({total_claims}) — is extract_claims matching anything?"
        );
        assert!(violations.is_empty(), "\n{}", violations.join("\n"));
    }
}

/// Layer-wiring checks for the `/mcp` hardening layers (§3c): a minimal router built with the same
/// `tower_http` layers `serve_streamable_http` applies to its `mcp` sub-router, driven with
/// `tower::ServiceExt::oneshot` (no socket, no full server harness). `/health`/`/ready`/`/metrics`
/// are registered on `observed`/`app` OUTSIDE the layered `mcp` router in `serve_streamable_http`
/// (see the `.merge(mcp)` call), so they structurally never see these layers — that exemption is
/// enforced by router topology, not tested again here.
#[cfg(test)]
mod mcp_serve_layer_tests {
    use super::apply_overload_guards;
    use tower::{Service, ServiceExt};

    #[tokio::test]
    async fn mcp_body_limit_rejects_oversized_payload() {
        // `RequestBodyLimitLayer` rejects eagerly off the `Content-Length` header (see
        // tower_http::limit::request_body::RequestBodyLimit::call); a real HTTP/1 server fills
        // that header in from the wire, so it must be set explicitly when driving the service
        // in-process via `oneshot` (no socket, so nothing parses a wire request for us).
        let app = axum::Router::new()
            .route("/mcp", axum::routing::post(|| async { "ok" }))
            .layer(tower_http::limit::RequestBodyLimitLayer::new(8));
        let req = axum::http::Request::post("/mcp")
            .header(axum::http::header::CONTENT_LENGTH, "64")
            .body(axum::body::Body::from(vec![b'x'; 64]))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn mcp_body_limit_allows_payload_within_limit() {
        let app = axum::Router::new()
            .route("/mcp", axum::routing::post(|| async { "ok" }))
            .layer(tower_http::limit::RequestBodyLimitLayer::new(64));
        let req = axum::http::Request::post("/mcp")
            .body(axum::body::Body::from(vec![b'x'; 8]))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
    }

    #[tokio::test]
    async fn mcp_request_timeout_returns_408_for_slow_handler() {
        let app = axum::Router::new()
            .route(
                "/mcp",
                axum::routing::post(|| async {
                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                    "ok"
                }),
            )
            .layer(tower_http::timeout::TimeoutLayer::with_status_code(
                axum::http::StatusCode::REQUEST_TIMEOUT,
                std::time::Duration::from_millis(20),
            ));
        let req = axum::http::Request::post("/mcp")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::REQUEST_TIMEOUT);
    }

    #[tokio::test]
    async fn mcp_request_timeout_allows_fast_handler() {
        let app = axum::Router::new()
            .route("/mcp", axum::routing::post(|| async { "ok" }))
            .layer(tower_http::timeout::TimeoutLayer::with_status_code(
                axum::http::StatusCode::REQUEST_TIMEOUT,
                std::time::Duration::from_secs(5),
            ));
        let req = axum::http::Request::post("/mcp")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
    }

    #[tokio::test]
    async fn mcp_concurrency_limit_and_load_shed_sheds_excess_request() {
        // Per the brief: an axum-Router `.oneshot()` per call can't reliably reproduce real
        // concurrent contention on shared middleware state (each in-process oneshot drives its
        // own call to completion independently) -- so this drives the SAME
        // `tower::ServiceBuilder` composite `serve_streamable_http` applies when
        // GLOSSA_MCP_MAX_CONCURRENCY is set directly via `tower::Service`, no axum Router/HTTP
        // involved. `ServiceBuilder`'s declaration order = request order (first added =
        // outermost): `LoadShedLayer` outer (watches `ConcurrencyLimitLayer`'s readiness and, at
        // capacity, sheds immediately instead of the caller queuing behind it), then
        // `ConcurrencyLimitLayer(1)` inner. Both layers implement `Clone` by sharing their inner
        // `Arc` state (the semaphore), so `svc.clone()` below is the SAME limiter, not a fresh
        // one -- exactly like two real concurrent requests hitting one running server.
        let slow = tower::service_fn(|_req: ()| async {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            Ok::<(), std::convert::Infallible>(())
        });
        let svc = tower::ServiceBuilder::new()
            .layer(tower::load_shed::LoadShedLayer::new())
            .layer(tower::limit::ConcurrencyLimitLayer::new(1))
            .service(slow);
        let mut svc1 = svc.clone();
        let mut svc2 = svc;
        let call1 = async {
            tower::ServiceExt::<()>::ready(&mut svc1).await.unwrap();
            svc1.call(()).await
        };
        let call2 = async {
            tower::ServiceExt::<()>::ready(&mut svc2).await.unwrap();
            svc2.call(()).await
        };
        let (r1, r2): (Result<(), tower::BoxError>, Result<(), tower::BoxError>) =
            tokio::join!(call1, call2);
        let results = [&r1, &r2];
        assert_eq!(
            results.iter().filter(|r| r.is_ok()).count(),
            1,
            "exactly one of the two concurrent calls should succeed, got {r1:?} / {r2:?}"
        );
        assert_eq!(
            results.iter().filter(|r| r.is_err()).count(),
            1,
            "exactly one of the two concurrent calls should be shed as Overloaded, got {r1:?} / {r2:?}"
        );
    }

    // The four tests below call `apply_overload_guards` directly -- the SAME function
    // `serve_streamable_http` calls with its parsed env values -- so they exercise the real
    // `if let Some(..)` gating for each knob, not a hand-rolled mirror of it (a prior version of
    // this test built an unrelated bare router by hand, which passed even if the gating in
    // `apply_overload_guards` were deleted entirely).
    //
    // These use SINGLE, sequential requests rather than concurrent ones on purpose: an
    // axum-Router `.oneshot()` clone driven concurrently via `tokio::join!` was already shown
    // (in the concurrency-limit test above, and in an earlier draft of these tests) to be an
    // unreliable way to reproduce real contention on shared middleware state through a full
    // Router -- exactly what the brief warns "oneshot is insufficient for concurrency" about.
    // `GLOSSA_MCP_MAX_CONCURRENCY(0)` sheds a SINGLE request deterministically (a limiter with
    // zero capacity is never ready, no contention needed), and the rate-limiter's admit/reject
    // decision is time-based, not concurrency-based, so two sequential calls suffice there too.
    fn mk_app() -> axum::Router {
        axum::Router::new().route("/mcp", axum::routing::post(|| async { "ok" }))
    }

    fn mk_req() -> axum::http::Request<axum::body::Body> {
        axum::http::Request::post("/mcp")
            .body(axum::body::Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn apply_overload_guards_is_a_no_op_when_all_knobs_are_none() {
        let app = apply_overload_guards(mk_app(), None, None);
        let resp = app.oneshot(mk_req()).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
    }

    #[tokio::test]
    async fn apply_overload_guards_adds_a_real_concurrency_shed_when_max_concurrency_is_set() {
        // A limiter built with capacity 0 is NEVER ready, so even a single, non-concurrent
        // request is shed -- this deterministically proves the `if let Some(n) =
        // max_concurrency` branch actually attached the ConcurrencyLimit+LoadShed layer (vs.
        // the `None` case above, which passes the very same request straight through as 200).
        let app = apply_overload_guards(mk_app(), Some(0), None);
        let resp = app.oneshot(mk_req()).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn apply_overload_guards_adds_a_real_rate_limit_when_rate_limit_per_sec_is_set() {
        // burst_size == 1 means the SECOND request within the same ~second is over quota. Both
        // requests carry no forwarded-for header and no ConnectInfo extension (this test drives
        // the router directly with `.oneshot()`, not through a real listener), so both land on
        // `FailOpenIpKeyExtractor`'s `Global` bucket -- proving the `if let Some(per_sec) =
        // rate_limit_per_sec` branch attached a real, enforcing rate-limit layer (not just that
        // it compiles): first request admitted, second rejected, both against the SAME shared
        // limiter state via `app.clone()`.
        let app = apply_overload_guards(mk_app(), None, Some(1));
        let first = app.clone().oneshot(mk_req()).await.unwrap();
        let second = app.oneshot(mk_req()).await.unwrap();
        assert_eq!(first.status(), axum::http::StatusCode::OK);
        assert_eq!(second.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn rate_limit_guard_degrades_to_global_bucket_instead_of_failing_closed() {
        // Reproduces the exact "both knobs on" production scenario for the KEY-EXTRACTION path
        // specifically: `GLOSSA_MCP_MAX_CONNECTIONS` set means `serve_streamable_http` serves
        // WITHOUT `into_make_service_with_connect_info` (see conn_cap.rs's NOTE), so a request
        // with no trusted forwarded-for/real-ip/forwarded header has no `ConnectInfo` to fall
        // back to either -- exactly what this test recreates by never wiring ConnectInfo at all.
        // Before the fix, plugging `SmartIpKeyExtractor` straight into the rate-limit guard made
        // THIS request fail with `GovernorError::UnableToExtractKey` on the very first call --
        // i.e. every /mcp request in this combination, an outage, not a degraded guard.
        // `FailOpenIpKeyExtractor` must never do that: the first (and only) request here has to
        // succeed normally.
        let app = apply_overload_guards(mk_app(), None, Some(5));
        let resp = app.oneshot(mk_req()).await.unwrap();
        assert_eq!(
            resp.status(),
            axum::http::StatusCode::OK,
            "a request with no forwarded header and no ConnectInfo must still be served (global \
             bucket), never rejected merely because a per-IP key couldn't be derived"
        );
    }
}
