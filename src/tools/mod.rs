//! Single source of truth for the agent tools' model-facing output. Both the MCP server
//! (src/mcp.rs) and the kb-eval harness call these so prod and eval render identically.

pub(crate) mod args;
pub mod recovery;
pub mod registry;
pub mod retrieval_progress;

use crate::grep::GrepOpts;
use crate::index::store::{DocIndex, RankedHit};
use crate::trace::TraceLog;
use serde_json::json;

/// Indexed document path suggestions for a failed path lookup. First a literal basename
/// substring glob (`*<base>*`); when that finds nothing — because the model swapped the
/// filename's spaces for underscores, or mangled a word — fall back to ranking every indexed
/// basename by how many word-tokens it shares with the failed basename, so a near-miss still
/// surfaces the real file. Up to 3 suggestions.
pub fn document_path_hints(idx: &DocIndex, path: &str) -> String {
    let base = path.rsplit(['\\', '/']).next().unwrap_or(path);
    if base.len() < 4 {
        return String::new();
    }
    let mut hints: Vec<String> = crate::glob::glob_docs(idx, &format!("*{base}*"))
        .map(|hits| hits.into_iter().take(3).map(|(p, _)| p).collect())
        .unwrap_or_default();
    if hints.is_empty() {
        hints = token_overlap_hints(idx, base);
    }
    crate::cli_fmt::format_did_you_mean(&hints)
}

/// Lowercased alphanumeric word-tokens of a filename, extension and 1-char tokens dropped —
/// the unit of comparison for a mangled-path suggestion, so a space/underscore swap or a
/// single wrong word still shares most tokens with the real name.
fn path_tokens(name: &str) -> std::collections::HashSet<String> {
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    stem.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

/// Rank indexed documents by word-token overlap with a failed basename `base`. Returns up to
/// 3 paths (best-first) whose basename shares the most tokens — at least 2, or all of them
/// when `base` has fewer than 2 tokens; empty when nothing meaningfully overlaps. Only a hint,
/// so a loose match is fine; the exact/tolerant lookup already ran and missed.
fn token_overlap_hints(idx: &DocIndex, base: &str) -> Vec<String> {
    let want = path_tokens(base);
    if want.is_empty() {
        return Vec::new();
    }
    let min_shared = want.len().clamp(1, 2);
    let all = match crate::glob::glob_docs(idx, "*") {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut scored: Vec<(usize, String)> = all
        .into_iter()
        .filter_map(|(p, _)| {
            let cand = p.rsplit(['\\', '/']).next().unwrap_or(&p);
            let shared = path_tokens(cand).intersection(&want).count();
            (shared >= min_shared).then_some((shared, p))
        })
        .collect();
    // Most overlap first; path order as a deterministic tiebreak.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(3).map(|(_, p)| p).collect()
}

/// Is `key` shaped like a document key — a plain relative path that cannot escape a corpus root?
///
/// `doc_file_in` resolves a key with `root.join(key)`, and `Path::join` REPLACES the base when the
/// argument is absolute. A key reaching us from a tool argument is attacker-controlled, so without
/// this guard `C:\Windows\win.ini` or `/etc/shadow` would be joined to nothing and statted as-is —
/// an existence oracle for the whole filesystem. On Windows a UNC key (`\\host\share\x`) is worse
/// than an oracle: merely statting it opens an SMB connection to `host`, which hands that host an
/// NTLM handshake.
///
/// Keeping only `Component::Normal` rejects all of it at once — absolute paths (`RootDir`), drive
/// and UNC prefixes (`Prefix`), and `..` (`ParentDir`) — and that is exactly the shape a real doc
/// key has. Callers that fail this check fall back to the path-agnostic message.
fn is_corpus_relative_key(key: &str) -> bool {
    let p = std::path::Path::new(key);
    !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Resolve `key` to the corpus file it names, or `None` when it names anything outside the corpus.
///
/// The shape check above is necessary but NOT sufficient, because it validates a different string
/// from the one that gets joined. `doc_file_in` splits a labelled key at its first `/` and joins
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
fn resolved_corpus_file(idx: &DocIndex, key: &str) -> Option<std::path::PathBuf> {
    if !is_corpus_relative_key(key) {
        return None;
    }
    let f = crate::index::store::doc_file_in(&idx.roots, key);
    idx.roots
        .iter()
        .any(|r| f.starts_with(&r.path))
        .then_some(f)
}

/// The not-found message for `read`/`get_source_file`.
///
/// Two different situations reach here and they need different advice. When the path is simply
/// wrong, "check the path" plus a did-you-mean list is the help. When the file is actually THERE
/// on disk, that same advice sends the reader hunting a typo that does not exist: the path is
/// right and the document was never indexed — an ignore rule, an extraction that skipped it, or a
/// `--scan -u` hit reaching past the index. `read` deliberately serves indexed documents only
/// (raw off-disk files are `kb cat`'s job), so naming that case is the whole fix; retyping the
/// path never resolves it.
fn path_not_found(idx: &DocIndex, path: &str) -> String {
    if resolved_corpus_file(idx, path).is_some_and(|f| f.is_file()) {
        return format!(
            "{path} exists on disk but is not indexed — `read` serves indexed documents only (check your ignore rules)"
        );
    }
    format!(
        "no document indexed at {path} — check the path from a search/glob result{}",
        document_path_hints(idx, path)
    )
}

/// One `search` hit as the agent and the trace see it. `score` is the engine's native number
/// (BM25, or the reranker's logit); `rel_bm25` and `rel_rerank` are the two normalized readings
/// (`rel_rerank` is `null` when the list was not reranked by a logit source). See
/// [`crate::index::store::RankedHit`].
fn hit_json(h: &RankedHit) -> serde_json::Value {
    json!({
        "path": h.path,
        "location": h.location,
        "score": h.score,
        "rel_bm25": h.rel_bm25,
        "rel_rerank": h.rel_rerank,
        "snippet": h.snippet,
    })
}

/// BM25 search (optionally scoped), routed through the config-gated rerank stage
/// (`retrieve::rerank::retrieve`): with no `[rerank]` config under `glossa_dir` this is plain BM25,
/// byte-identical to before; with it configured, the hits carry the rerank score. Returns (model
/// text + whether the store failed, hits for the caller's scoring). `scope` (when `Some`) is the friendly "restrict to one
/// document" filter (bare path or glob, via `DocIndex::search_filtered`'s `scope` param) — a
/// SEPARATE, ANDed filter alongside the existing raw ripgrep `glob`, not a replacement for it.
#[allow(clippy::too_many_arguments)]
pub fn search(
    idx: &DocIndex,
    glossa_dir: &std::path::Path,
    query: &str,
    limit: usize,
    glob: Option<&str>,
    file_type: Option<&str>,
    trace: &TraceLog,
    scope: Option<&str>,
) -> (ToolOut, Vec<RankedHit>) {
    match crate::retrieve::rerank::retrieve(
        idx,
        glossa_dir,
        query,
        limit.max(1),
        glob,
        file_type,
        scope,
    ) {
        Ok((hits, info)) => {
            let th: Vec<_> = hits.iter().map(hit_json).collect();
            trace.log("search", json!({"query": query}), json!(th));
            if info.reranked {
                trace.log(
                    "rerank",
                    json!({"query": query}),
                    json!({"pool": info.pool, "returned": hits.len(), "applied": true}),
                );
            } else if let Some(reason) = &info.fallback {
                // A configured reranker that died at runtime. Logging nothing here would leave the
                // trace showing plain BM25 with no hint that reranking was supposed to happen.
                trace.log(
                    "rerank",
                    json!({"query": query}),
                    json!({"pool": info.pool, "returned": hits.len(), "applied": false, "fallback": reason}),
                );
            }
            // Zero hits is an ANSWER, not a failure: the agent asked whether the corpus says
            // something and learned that it does not. Only the `Err` arm below is broken.
            let body = if hits.is_empty() {
                "(no results)".to_string()
            } else {
                hits.iter()
                    .map(|h| h.display_line())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            // BEHAVIOUR CHANGE: every caller of this function now gets one extra paragraph after
            // the hit list (or after "(no results)") — the match profile, appended once per
            // query, never per hit (see `DocIndex::match_profile`). That reaches the MCP `search`
            // tool and the eval harness's `run_search` (both forward `body` to the model verbatim).
            // `kb search`'s index-search arm does NOT go through this function — it renders its
            // own text in `main.rs`/`cli_fmt.rs`, which adds the same signal separately there.
            let body = match idx.match_profile(query).render() {
                Some(profile) => format!("{body}\n\n{profile}"),
                None => body,
            };
            (tool_answer(body), hits)
        }
        // The index could not be opened, searched, or the query could not be turned into something
        // runnable. There is no better-phrased call: the store failed, so this reports `isError`
        // rather than handing the agent a note that reads like a result.
        Err(e) => (tool_failure(format!("search error: {e}")), Vec::new()),
    }
}

/// A notebook file's line-filtered grep: iterate `body.lines()`, keeping lines that match
/// `pattern` under the same flag semantics (`fixed`/`ignore_case`/`word`) as the corpus grep —
/// reusing its `prepare`/matcher so a notebook and a corpus grep agree on what counts as a
/// match. Notebook files are short (no chunking), so every hit renders against a fixed `#1`,
/// mirroring the corpus format `path:#ord: line`.
#[cfg(feature = "notebook")]
fn grep_notebook_body(rel: &str, body: &str, pattern: &str, opts: &GrepOpts) -> String {
    if pattern.trim().is_empty() {
        return "(no matches)".to_string();
    }
    let (pattern, opts) = crate::grep::prepare(pattern, opts);
    let matcher = match crate::grep::build_matcher(&pattern, &opts) {
        Ok(m) => m,
        // A pattern the regex engine refuses, same as the corpus grep below: the agent can
        // rewrite it, so this says how instead of erroring.
        Err(e) => return rejected_grep_pattern(&e.to_string()),
    };
    let hits: Vec<String> = body
        .lines()
        .filter(|l| matcher.is_match(l))
        .map(|l| format!("{rel}:#1: {}", l.trim()))
        .collect();
    if hits.is_empty() {
        "(no matches)".to_string()
    } else {
        hits.join("\n")
    }
}

/// What a `glob` reply appends when it has no paths to show — on an empty result and on a pattern
/// the matcher refused alike, since in both cases the next call is the agent's to fix.
const GLOB_SYNTAX_HINT: &str = " — ripgrep -g glob syntax: use * or **/* or *.{pdf,md}; matches PATHS not content; use search or grep for text";

/// A pattern the regex engine would not take. A REJECTED QUERY, not a broken store: it names the
/// two things the agent can change about its next call, so it goes back as plain content —
/// erroring on a fixable pattern is what makes a small model loop instead of rewriting it.
fn rejected_grep_pattern(e: &str) -> String {
    format!(
        "grep error: {e}\nThat pattern failed as a regex. Set fixed:true to match it as a \
         literal string, or simplify it to one or two distinctive words."
    )
}

/// ripgrep-style literal/regex search; model text only. Also serves notebook files
/// (feature-gated): a doc-scoped `opts.path` like `<doc>/<file>` is probed against the agent's
/// on-disk notebook before falling through to the corpus grep below.
#[cfg_attr(not(feature = "notebook"), allow(unused_variables))] // `root` is the notebook probe's
pub fn grep(
    root: &std::path::Path,
    idx: &DocIndex,
    pattern: &str,
    opts: &GrepOpts,
    trace: &TraceLog,
) -> ToolOut {
    #[cfg(feature = "notebook")]
    if let Some(p) = opts.path.as_deref() {
        if looks_like_notebook_path(p) {
            if let Ok((rel, body)) = crate::notebook::read_note(root, idx, p) {
                trace.log(
                    "grep",
                    json!({ "notebook": p, "pattern": pattern }),
                    json!({ "notebook": rel }),
                );
                return tool_answer(grep_notebook_body(&rel, &body, pattern, opts));
            }
        }
    }
    // Probe the query's own compiles first, because `grep` flattens them and the index walk into
    // one `Err`: a pattern (or `glob`/`scope` filter) the engines refuse is a rejected query the
    // agent can rewrite, so it stays content — only what survives this probe is a broken store.
    if let Err(e) = crate::grep::query_compiles(pattern, opts) {
        return tool_answer(rejected_grep_pattern(&e.to_string()));
    }
    match crate::grep::grep(idx, pattern, opts) {
        Ok(hits) => {
            let mut paths: Vec<&str> = Vec::new();
            for h in &hits {
                if !paths.contains(&h.path.as_str()) {
                    paths.push(h.path.as_str());
                }
            }
            trace.log(
                "grep",
                json!({"pattern": pattern}),
                json!({"hits": hits.len(), "paths": paths}),
            );
            // Zero matches is an answer: the string is not in the corpus. Content, with a nudge.
            tool_answer(if hits.is_empty() {
                // Feedback in the glossary/sql spirit: a weak model tends to over-build the
                // pattern (long `.*`/`|` regex) and match nothing. Steer it back to a simple literal
                // instead of leaving it to guess why zero came back.
                //
                // EXCEPT when the pattern spans with `.`+quantifier and `multiline` is off: then the
                // likeliest cause is not over-specificity but that `.` stops at the end of a line
                // (`dot_matches_new_line(opts.multiline)`, see `grep::build_regex`), and a chunk is a
                // whole page or section, so the two halves sit on different lines. Measured on
                // captured runs: 1661 grep calls over two corpora never set `multiline` once, and
                // 52-63% of the `.*` proximity patterns came back empty. Naming the real cause first
                // matters because the generic nudge below tells the model to DROP the `.*` — the one
                // change that cannot fix it.
                // `fixed:true` is only sound advice for a pattern with no regex syntax in it. Told
                // unconditionally, it is a trap, and the trap was observed: a 4b reader that got
                // this nudge for `R750` answered with `R750|Dell|PowerEdge` AND `fixed:true`, which
                // searches for that whole string including the pipes — a pattern that cannot match
                // anything, ever. So the sentence is only offered when the pattern is already
                // literal; when it carries regex syntax, say what dropping it would mean instead.
                let has_regex_syntax = !opts.fixed
                    && pattern.contains(['|', '*', '+', '?', '[', '(', '{', '\\', '^', '$']);
                let literally = if has_regex_syntax {
                    " Do NOT add fixed:true to this pattern — it would search for the regex \
                     characters themselves; drop the alternation and grep ONE term instead."
                } else {
                    " If you meant your text literally, set fixed:true."
                };
                if !opts.multiline && (pattern.contains(".*") || pattern.contains(".+")) {
                    format!(
                        "(no matches) — the pattern matched no line, and it spans with `.`, which \
                         STOPS at the end of a line. A chunk is a whole page or section, so the \
                         parts you are joining are probably on DIFFERENT lines: retry this same \
                         pattern with multiline:true. If that is still empty, the pattern is too \
                         specific — try ONE or two distinctive words.{literally}"
                    )
                } else {
                    format!(
                        "(no matches) — the pattern matched no line. It is likely too specific: try \
                         ONE or two distinctive words, not a long regex with .* or | \
                         alternations.{literally} Fall back to search (morphology-aware BM25) when \
                         you don't know the exact string."
                    )
                }
            } else {
                crate::grep::render_grouped(&hits)
            })
        }
        // The query compiled (probed above), so this is the index walk failing — broken, no
        // rephrasing helps.
        Err(e) => tool_failure(format!("grep error: {e}")),
    }
}

/// What a text-returning tool produced: the model text, plus (for `read`) the file's images for
/// vision models. Shared by `read`, `search`, `grep` and `glob`; `images` is empty for the three
/// that never carry one.
///
/// `error` says the call FAILED rather than returned a value, so the MCP layer can set `isError`.
/// It is reserved for the store failing to do what was asked: a file the index promises and the
/// disk cannot produce (a PDF page that will not render), or a tantivy/index operation that came
/// back `Err`. A failure returned as plain content is indistinguishable from an answer, and a weak
/// reader relays it as one.
///
/// Two neighbouring shapes are NOT errors. A tool that simply does not apply (`page_image` on a
/// non-PDF or on a reasoning node) is answered, just not with an image — and an EMPTY result is an
/// answer too: zero hits, zero matches, no document matching a glob all say something true about
/// the corpus. Nor are the tolerant arms — an out-of-range chunk clamps, a mangled path gets
/// did-you-mean hints, a pattern the regex engine refuses comes back with how to rewrite it — each
/// of which names something the agent can change about its next call; erroring there is what makes
/// a small model loop.
#[derive(Default)]
pub struct ToolOut {
    pub text: String,
    pub images: Vec<crate::read::DocImage>,
    pub error: bool,
}

/// Collect `(attribution, path, ord)` for every section node `nid` MENTIONS, de-duplicated via `seen`.
fn gather_mentions(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    nid: &str,
    attr: &str,
    seen: &mut std::collections::HashSet<(String, u64)>,
    out: &mut Vec<(String, String, u64)>,
) -> anyhow::Result<()> {
    for e in g.outgoing(nid).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Some((p, frag)) = e.to.split_once('#') {
            if let Ok(ord) = frag.parse::<u64>() {
                // A failing probe is NOT "that chunk is absent". `chunk_exists` fails when the
                // index itself cannot be searched, and the same searcher serves every probe in
                // this loop — so one failure means the whole evidence set is unknowable, not that
                // one mention went missing. Swallowing it returned a thin glossary that looks
                // complete, which is the worst of the three outcomes: a loud error is recoverable,
                // a thin-but-honest set would be too, a thin set claiming to be whole is not.
                if idx.chunk_exists(p, ord)? && seen.insert((p.to_string(), ord)) {
                    out.push((attr.to_string(), p.to_string(), ord));
                }
            }
        }
    }
    Ok(())
}

/// Resolve a graph node handle the model appended to a `read` path. Accepts the exact id
/// (`res:4506ffa9`) and, when the `<abbrev>:` prefix was dropped (`4506ffa9`), a unique suffix match
/// against `*:<handle>`. Returns `None` when nothing matches or the bare suffix is ambiguous (two
/// nodes share the hash tail), so a guess never reads the wrong node.
fn resolve_node_handle(
    g: &crate::graph::store::GraphStore,
    handle: &str,
) -> Option<crate::graph::store::Node> {
    let handle = handle.trim();
    if handle.is_empty() {
        return None;
    }
    if let Ok(Some(n)) = g.get_node(handle) {
        return Some(n);
    }
    // Prefix dropped: match an id ending in ":<handle>", but only when the handle carries no ':'
    // of its own and the match is unambiguous.
    if !handle.contains(':') {
        if let Ok(nodes) = g.all_nodes() {
            let needle = format!(":{handle}");
            let mut hits = nodes.into_iter().filter(|n| n.id.ends_with(&needle));
            let first = hits.next();
            if hits.next().is_none() {
                return first;
            }
        }
    }
    None
}

/// Omnivorous read of a graph NODE: the node's own line, plus every chunk it AND its 1-hop reasoning
/// neighbours MENTION — each labelled with where it came from. Reading a Resolution gives its fix
/// chunk; reading a Symptom also pulls the Cause/Resolution evidence one hop along the chain.
/// An index failure while collecting a node's evidence is reported, not absorbed — see the comment
/// in [`gather_mentions`] for why a thin-but-confident evidence set is the worst outcome.
fn evidence_error(e: anyhow::Error) -> ToolOut {
    tool_failure(format!("read error: {e}"))
}

/// A call the STORE could not perform — a tantivy search, an index walk or a range lookup that
/// returned `Err`. The one classifier for all four text tools (`read`, `search`, `grep`, `glob`):
/// the line sits in the same place for each, so it is drawn once here.
///
/// Broken, by the same line `get_source_file` draws: the guidance arms tell the agent how to ask
/// again and succeed (a clamped ordinal, a mangled path with did-you-mean hints, a regex to
/// rewrite), while this one says the store itself failed and no rephrasing helps. Returned as
/// content it reads exactly like an answer — the failure mode [`gather_mentions`] already names,
/// where a thin-but-confident result is the worst of the three outcomes. The text is unchanged;
/// only the flag is new.
fn tool_failure(text: String) -> ToolOut {
    ToolOut {
        text,
        images: Vec::new(),
        error: true,
    }
}

/// Text the tool actually produced — a hit list, an empty-result note, a rewrite hint. Everything
/// that is not [`tool_failure`] goes back through here, so the two are read side by side.
fn tool_answer(text: String) -> ToolOut {
    ToolOut {
        text,
        images: Vec::new(),
        error: false,
    }
}

fn read_node(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: crate::graph::store::Node,
) -> ToolOut {
    let mut seen = std::collections::HashSet::new();
    let mut chunks: Vec<(String, String, u64)> = Vec::new();
    // the node's own evidence
    if let Err(e) = gather_mentions(idx, g, &node.id, "MENTIONS", &mut seen, &mut chunks) {
        return evidence_error(e);
    }
    let label_of = |nid: &str| {
        g.get_node(nid)
            .ok()
            .flatten()
            .map(|n| n.label)
            .unwrap_or_else(|| nid.to_string())
    };
    // 1-hop reasoning neighbours (outgoing →, incoming ←), skipping the MENTIONS-to-section links.
    for e in g.outgoing(&node.id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS && !e.to.contains('#') {
            if let Err(err) = gather_mentions(
                idx,
                g,
                &e.to,
                &format!("via → {} {}", e.edge_type, label_of(&e.to)),
                &mut seen,
                &mut chunks,
            ) {
                return evidence_error(err);
            }
        }
    }
    for e in g.incoming(&node.id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS && !e.from.contains('#') {
            if let Err(err) = gather_mentions(
                idx,
                g,
                &e.from,
                &format!("via ← {} {}", e.edge_type, label_of(&e.from)),
                &mut seen,
                &mut chunks,
            ) {
                return evidence_error(err);
            }
        }
    }
    let mut text = format!("{}  [{}]  {}", node.id, node.node_type, node.label);
    if let Ok(Some(v)) = g.validity_for(&node.id) {
        let from_disp = v.valid_from_raw.as_deref().unwrap_or("(open)");
        let to_disp = v.valid_to_raw.as_deref().unwrap_or("(open)");
        let now = crate::graph::temporal::epoch_to_rfc3339((crate::trace::now_ms() / 1000) as i64);
        let superseded = g
            .incoming(&node.id)
            .unwrap_or_default()
            .iter()
            .any(|e| e.edge_type == "SUPERSEDES");
        let status = crate::graph::temporal::status(
            v.valid_from.as_deref(),
            v.valid_to.as_deref(),
            superseded,
            &now,
        );
        let status_str = match status {
            crate::graph::temporal::Status::Future => "future",
            crate::graph::temporal::Status::Current => "current",
            crate::graph::temporal::Status::Expired => "expired",
            crate::graph::temporal::Status::Superseded => "superseded",
        };
        text.push_str(&format!(
            "\nvalid:  {from_disp} .. {to_disp}\nstatus: {status_str}"
        ));
    }
    if chunks.is_empty() {
        text.push_str("\n(no source chunk linked to this node)");
    }
    let mut images = Vec::new();
    for (attr, p, ord) in &chunks {
        if let Ok(Some(c)) = idx.read_chunk_by_ord(p, *ord) {
            text.push_str(&format!(
                "\n\n── {attr} · {p}#{ord} ──\n{}",
                format_chunk_body(*ord, &c.body)
            ));
        }
        images.extend(
            crate::read::extract_images(&idx.doc_file(p), *ord, usize::MAX).unwrap_or_default(),
        );
    }
    ToolOut {
        text,
        images,
        error: false,
    }
}

/// Split a copy-ready `path#<digits>` chunk reference into its document path and chunk ordinal.
/// `None` when `path` carries no numeric anchor — mirrors `store::strip_section_anchor`'s
/// digit-only rule so a real `#` in a filename (e.g. `C#_notes.md`) is left untouched.
fn parse_path_anchor(path: &str) -> Option<(String, u64)> {
    let pos = path.rfind('#')?;
    if !path[pos + 1..].starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let n: u64 = path[pos + 1..].parse().ok()?;
    Some((crate::index::store::strip_section_anchor(path), n))
}

/// How much of an OCR note a single page's read may carry. The note is the whole document's text
/// layer in one piece, so this is a window onto it, not the thing itself — the reply says so and
/// names the note so the rest is one call away. Sized to be useful on a page-sized scan while
/// staying far below what a long volume would otherwise dump into a reader's context.
#[cfg(feature = "notebook")]
const OCR_SUBSTITUTE_MAX: usize = 8000;

/// The text to serve in place of a page that has no extractable text, when the document's OCR note
/// exists. `None` when there is no note (or no notebook feature), leaving the bare marker.
///
/// Labelled on purpose: the note is notebook content covering the WHOLE document, not this page's
/// extracted text, and a reader that cannot tell the two apart would cite a page for a sentence
/// that may sit twenty pages away.
#[cfg(feature = "notebook")]
fn ocr_substitute(root: &std::path::Path, idx: &DocIndex, doc: &str) -> Option<String> {
    let note = crate::notebook::resolve_note_by_document(root, idx, doc, "ocr.md").ok()?;
    if !note.abs_path.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(&note.abs_path).ok()?;
    let rel = &note.rel_path;
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let shown: String = text.chars().take(OCR_SUBSTITUTE_MAX).collect();
    let tail = if shown.chars().count() < text.chars().count() {
        format!("\n… truncated — read `{rel}` for the whole text layer")
    } else {
        String::new()
    };
    Some(format!(
        "(no extractable text on this page — showing the document's text layer from `{rel}`, \
         which covers the WHOLE document, not this page)\n{shown}{tail}"
    ))
}

/// Without the `notebook` feature there is no note space to read from.
#[cfg(not(feature = "notebook"))]
fn ocr_substitute(_root: &std::path::Path, _idx: &DocIndex, _doc: &str) -> Option<String> {
    None
}

/// The phrase a chunk with no extractable text renders with. Exposed so a caller that knows
/// something this layer cannot — whether image delivery is even available on this server — can
/// recognise that case and add the advice that only makes sense then, without matching on a
/// literal it might drift from.
pub const NO_TEXT_FRAGMENT: &str = "no extractable text";

/// Human-readable body for a chunk whose stored text may be empty (blank PDF page).
pub fn format_chunk_body(ord: u64, body: &str) -> String {
    if body.trim().is_empty() {
        format!("(page #{ord} — {NO_TEXT_FRAGMENT})")
    } else {
        body.to_string()
    }
}

/// A notebook file is addressed doc-scoped as `<doc>/<file>`: it has a path separator and a
/// note-file suffix. Corpus paths (a bare doc, a search result) don't match, so they skip the
/// notebook probe entirely.
#[cfg(feature = "notebook")]
pub fn looks_like_notebook_path(path: &str) -> bool {
    path.contains('/')
        && matches!(
            std::path::Path::new(path)
                .extension()
                .and_then(|e| e.to_str()),
            Some("csp" | "md" | "txt" | "json")
        )
}

/// Read chunk `n` of `path`: full stored body + a unified prev/next footer, plus extracted images
/// (empty if the source file is absent — body still comes from the index). No truncation. Omnivorous:
/// if `path` is a graph NODE id, returns that node + its (1-hop) evidence chunks (see `read_node`).
/// Also serves notebook files (feature-gated): a doc-scoped path like `<doc>/<file>` is probed
/// against the agent's on-disk notebook before falling through to the corpus read below.
pub fn read(
    root: &std::path::Path,
    idx: &DocIndex,
    graph: Option<&crate::graph::store::GraphStore>,
    path: &str,
    n: u64,
    page_image: bool,
    trace: &TraceLog,
) -> ToolOut {
    // The canonical copy-ready chunk reference every search/grep/read result leads with is the
    // single token `path#n`. A model that copies it verbatim passes it here as `path` with no
    // separate `n` — parse the trailing `#<digits>` anchor and prefer its ordinal over the `n`
    // arg (a real second arg is still honored when `path` carries no anchor), then strip the
    // anchor so downstream resolution sees a clean document path.
    let owned_path;
    let (path, n) = match parse_path_anchor(path) {
        Some((stripped, anchored_n)) => {
            owned_path = stripped;
            (owned_path.as_str(), anchored_n)
        }
        None => (path, n),
    };
    #[cfg(feature = "notebook")]
    if looks_like_notebook_path(path) {
        if page_image {
            return ToolOut {
                text: format!("page_image is only supported for PDF (got {path})"),
                ..Default::default()
            };
        }
        if let Ok((rel, body)) = crate::notebook::read_note(root, idx, path) {
            trace.log(
                "read",
                json!({ "notebook": path }),
                json!({ "notebook": rel }),
            );
            return ToolOut {
                text: format!("{rel}\n{body}"),
                ..Default::default()
            };
        }
    }
    // Omnivorous: a REASONING node id off a glossary line reads as the node + its evidence. A
    // structural node id IS a document path (e.g. a Document's id is its path), so it falls through
    // to the normal document read below.
    if let Some(g) = graph {
        if let Ok(Some(node)) = g.get_node(path) {
            if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                if page_image {
                    return ToolOut {
                        text: format!("page_image is only supported for PDF (got {path})"),
                        ..Default::default()
                    };
                }
                trace.log("read", json!({ "node": path }), json!({ "node": path }));
                return read_node(idx, g, node);
            }
        }
        // Tolerant: the model sometimes appends a graph node handle to a document path
        // (`doc.pdf#res:4506ffa9`, or with the `<abbrev>:` prefix dropped as `doc.pdf#4506ffa9`) —
        // a normal chunk read can't find that, so resolve the trailing `#handle` to its node and
        // read that node (its grounded chunk) instead of failing. A numeric `#n` is a real page and
        // is left to the document read below.
        if let Some((_, suffix)) = path.rsplit_once('#') {
            let numeric = !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit());
            if !numeric {
                if let Some(node) = resolve_node_handle(g, suffix) {
                    if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                        // Mirror the raw-node-id path above: a node render has no page image.
                        if page_image {
                            return ToolOut {
                                text: format!("page_image is only supported for PDF (got {path})"),
                                ..Default::default()
                            };
                        }
                        trace.log(
                            "read",
                            json!({ "node_via_hash": path }),
                            json!({ "node": node.id }),
                        );
                        return read_node(idx, g, node);
                    }
                }
            }
        }
    }
    // Try the exact path first. If the document isn't found, the model may have mangled the path
    // (e.g. collapsed a double space when copying it) — resolve it tolerantly and retry once.
    let (path, chunk, resolved_ord): (String, _, u64) = match idx.read_chunk_by_ord(path, n) {
        Ok(Some(c)) => (path.to_string(), c, n),
        Ok(None) => match idx.last_chunk_ord(path) {
            // Document exists; the chunk number is out of range. Rather than return an error a
            // small model loops on (it reuses a chunk number from another doc — a 1-chunk file
            // has no #3), CLAMP to the valid range and read that chunk. Its own header shows the
            // real ordinal, so the model sees what it actually got.
            Ok(Some(max)) => {
                let ord = n.clamp(1, max);
                match idx.read_chunk_by_ord(path, ord) {
                    Ok(Some(c)) => (path.to_string(), c, ord),
                    _ => return ToolOut {
                        text: format!("no chunk #{n} in {path} — this document has {max} chunks (read #1..#{max})"),
                        ..Default::default()
                    },
                }
            }
            // No exact path match — try a tolerant resolve, then retry once.
            Ok(None) => match idx.canonical_document_path(path) {
                Some(real) => match idx.read_chunk_by_ord(&real, n) {
                    Ok(Some(c)) => (real, c, n),
                    _ => {
                        let text = match idx.last_chunk_ord(&real) {
                            Ok(Some(max)) => format!("no chunk #{n} in {real} — this document has {max} chunks (read #1..#{max})"),
                            _ => path_not_found(idx, path),
                        };
                        return ToolOut {
                            text,
                            ..Default::default()
                        };
                    }
                },
                None => {
                    return ToolOut {
                        text: path_not_found(idx, path),
                        ..Default::default()
                    }
                }
            },
            Err(e) => {
                return tool_failure(format!(
                    "no chunk #{n} in {path} (range lookup failed: {e})"
                ))
            }
        },
        Err(e) => return tool_failure(format!("read error: {e}")),
    };
    let path = path.as_str();
    trace.log("read", json!({"path": path, "n": n}), json!({"path": path}));
    let doc_path = idx.doc_file(path);
    if page_image {
        let ext = doc_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext != "pdf" {
            return ToolOut {
                text: format!("page_image is only supported for PDF (got {path})"),
                ..Default::default()
            };
        }
        let images = match crate::read::render_pdf_page(&doc_path, resolved_ord) {
            Ok(Some(img)) => vec![img],
            _ => Vec::new(),
        };
        // The ext check above has already answered "no page image applies here". Reaching this
        // point means the document IS a PDF and its page still would not render — the file moved,
        // was truncated, or the renderer choked. That is a failure, and it goes back as one.
        //
        // For some PDFs this is a STANDING state, not a one-off: `render_pdf_page` folds a
        // `render_page` Err into `Ok(None)`, so a document whose text extracts fine but whose
        // content stream the renderer cannot draw errors on every page, on every call, for as long
        // as it is indexed. That is the honest answer — the image genuinely never comes — and the
        // chunk text below is what keeps such a document readable rather than merely broken.
        //
        // It carries the chunk text anyway: the body comes from the index, not from the missing
        // file, so we HAVE what the agent asked to read and dropping it bought nothing. The agent
        // gets the content it can use plus an unambiguous signal that the image did not come.
        if images.is_empty() {
            return ToolOut {
                text: format!(
                    "page_image: failed to render {path}#{resolved_ord} — returning the chunk text instead\n── {path}#{resolved_ord} ──\n{}",
                    format_chunk_body(resolved_ord, &chunk.body)
                ),
                images,
                error: true,
            };
        }
        return ToolOut {
            text: format!("page_image {path}#{resolved_ord}"),
            images,
            error: false,
        };
    }
    let footer = match (chunk.prev, chunk.next) {
        (Some(p), Some(nx)) => format!("\n\n‹ prev {path}#{p} · next {path}#{nx} ›"),
        (None, Some(nx)) => format!("\n\n‹ start of document · next {path}#{nx} ›"),
        (Some(p), None) => format!("\n\n‹ prev {path}#{p} · end of document ›"),
        (None, None) => String::new(),
    };
    let images =
        crate::read::extract_images(&doc_path, resolved_ord, usize::MAX).unwrap_or_default();
    let body = format_chunk_body(resolved_ord, &chunk.body);
    // A page with no text layer is where a reader gives up, and it is also where the corpus most
    // often DOES hold the answer: a scanned document's text lives in its `ocr.md` note — a separate
    // space that nothing here used to point at, so the only route to it was for the model to think
    // of `fd` on its own. Serve that text here instead of the emptiness (owner's call).
    //
    // Two things make the substitution honest rather than a swap. It is LABELLED, because the note
    // is notebook content, not this document's extracted text, and a node that grounds to this
    // chunk still grounds to a body whose real state is "no extractable text". And it is capped,
    // because the note holds the WHOLE document's text layer as one piece (see the comment in
    // `fdq::sources`), not this page's — so on a long scan an uncapped substitution would answer a
    // one-page read with the entire volume.
    let body = if body.contains(NO_TEXT_FRAGMENT) {
        ocr_substitute(root, idx, path).unwrap_or(body)
    } else {
        body
    };
    // Lead with THIS chunk's own copy-ready `path#n` — the token to reuse as a node's source_path
    // or to `read` again. Without it a reader only sees the prev/next footer and has to infer the
    // current ref (the number between them).
    // Name the substitution when the clamp above actually moved the ordinal. The header alone
    // implies it, but only to a reader who compares it against what they asked for — a caller
    // validating a locator by "did the read succeed?" gets a false confirmation and treats a bogus
    // `path#N` as real. (That is not hypothetical: it nearly wrote unreachable golds into the eval
    // dataset, which would have depressed FCR for a reason unrelated to retrieval.) The clamp
    // itself stays: erroring here is what makes a small model loop.
    let clamp_note = if resolved_ord != n {
        format!("note: #{n} is out of range for this document — showing #{resolved_ord} instead\n")
    } else {
        String::new()
    };
    ToolOut {
        text: format!(
            "{clamp_note}── {path}#{resolved_ord} ──\n{}{}",
            body, footer
        ),
        images,
        error: false,
    }
}

/// The `fd`-shaped corpus view: which folders and files exist, narrowed the way `fd` narrows.
/// Model text only — one key per line, or the detail columns under `list_details`.
///
/// Shared by the CLI verb and the MCP tool through one [`crate::fdq::Flags`], so the two cannot
/// answer differently.
pub fn fd(
    idx: &DocIndex,
    roots: &[crate::root::Root],
    state_base: &std::path::Path,
    flags: &crate::fdq::Flags,
    trace: &TraceLog,
) -> ToolOut {
    let snap = match crate::fdq::snapshot(idx, roots, state_base) {
        Ok(s) => s,
        // A store we cannot read is a failure; a query we will not honour is not (below).
        Err(e) => return tool_failure(format!("fd: cannot read the corpus state: {e}")),
    };
    let (as_of, as_of_unknown) = snap.as_of_or_now();
    // Relative bounds are measured back from NOW, not from the as-of: a corpus nobody has touched
    // for months carries a months-old as-of, and "changed within one day" still means the last day.
    // The as-of is reported beside the answer, and `run` warns when it predates the window.
    let query = match flags.to_query(crate::fdq::now_secs()) {
        Ok(q) => q,
        // A pattern, size or date the grammar refuses is an answer ABOUT THE REQUEST: the message
        // says what to write instead, and an agent can act on it without a retry loop.
        Err(e) => return tool_answer(format!("fd: {e}")),
    };
    let answer = crate::fdq::run(&query, &snap);
    trace.log(
        "fd",
        json!({
            "pattern": flags.pattern,
            "scope": flags.scope,
            "type": flags.kinds,
            "extension": flags.extensions,
            "list_details": flags.details,
        }),
        json!({
            "matches": answer.lines.len(),
            "truncated": answer.truncated,
            "as_of": as_of,
            // `paths` under the same key `grep`/`glob` use, so the eval harness's coverage
            // accounting counts a corpus explored with `fd` as explored.
            "paths": answer.keys,
        }),
    );

    let mut out = answer.lines.join("\n");
    if answer.lines.is_empty() {
        out.push_str(
            "(nothing matched — the pattern is a REGEX over the NAME with smart case, `path` is \
             a key prefix inside this corpus, and `-e`/extension reads the name's extension)",
        );
    }
    out.push_str(&format!(
        "\n\nas-of: {}  matches: {}",
        crate::graph::temporal::epoch_to_rfc3339(as_of as i64),
        answer.lines.len()
    ));
    if let Some(n) = answer.truncated {
        out.push_str(&format!(
            "  truncated: {n} more match(es) not shown (raise max_results)"
        ));
    }
    if as_of_unknown {
        out.push_str(
            "\nnote: this index records no write time, so the as-of above is the current moment \
             rather than the age of the corpus state; the next `index` records one",
        );
    }
    for notice in &answer.notices {
        out.push_str("\nnote: ");
        out.push_str(notice);
    }
    tool_answer(out)
}

/// List documents by path mask; model text only.
pub fn glob(idx: &DocIndex, pattern: &str, trace: &TraceLog) -> ToolOut {
    // Same split as grep: `glob_docs` flattens its own glob compile and the chunk walk into one
    // `Err`, so compile the pattern here first. A glob the matcher refuses is a rejected query —
    // the syntax note tells the agent how to write one — while a failed walk is a broken store.
    // The recompile inside `glob_docs` costs one glob build.
    if let Err(e) = crate::glob::compile_glob(pattern) {
        return tool_answer(format!("glob error: {e}{GLOB_SYNTAX_HINT}"));
    }
    match crate::glob::glob_docs(idx, pattern) {
        Ok(docs) => {
            let paths: Vec<&str> = docs.iter().map(|(p, _)| p.as_str()).collect();
            trace.log(
                "glob",
                json!({"pattern": pattern}),
                json!({"docs": docs.len(), "paths": paths}),
            );
            // No document matching the mask is an answer about the corpus, not a failure.
            tool_answer(if docs.is_empty() {
                format!("(no documents match{GLOB_SYNTAX_HINT})")
            } else {
                docs.iter()
                    .map(|(p, n)| format!("{p}  ({n} chunks)"))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
        }
        // The pattern compiled above, so this is the chunk walk failing — broken.
        Err(e) => tool_failure(format!("glob error: {e}")),
    }
}

/// Notebook: create, replace, or (with `append`) extend a note bound to an indexed document.
#[cfg(feature = "notebook")]
pub fn note(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    doc: &str,
    file: &str,
    content: &str,
    append: bool,
) -> String {
    crate::notebook::note(root, idx, doc, file, content, append)
}
#[cfg(feature = "notebook")]
pub fn del_note(root: &std::path::Path, idx: &crate::index::store::DocIndex, path: &str) -> String {
    crate::notebook::del(root, idx, path)
}

/// Compile agent `.csp` limit tables for `doc` into the constraint graph (`kb graph build`).
#[cfg(feature = "constraint")]
pub fn graph_build(
    root: &std::path::Path,
    idx: &crate::index::store::DocIndex,
    g: &crate::graph::store::GraphStore,
    ont: &crate::graph::ontology::Ontology,
    doc: &str,
    tables_dir: Option<&std::path::Path>,
) -> String {
    use crate::notebook::{mirror_dir_for_doc, notes_root};
    use crate::tables::{count_csp_files, format_graph_build_output, tables_to_graph};

    if count_csp_files(root, doc) == 0 {
        return "graph_build FAILED\n  no .csp files — materialize tables on step 2 first\n  fix: note(doc, file=\"….csp\", content=…) then graph_build again\n".into();
    }
    let tables = tables_dir
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| notes_root(root).join(mirror_dir_for_doc(doc)));
    format_graph_build_output(tables_to_graph(idx, g, ont, doc, &tables))
}

/// Render a graph node as a copy-ready reference string.
/// Section  → `"path#ord · label"` (bare `"path#ord"` when `label` is empty), ord taken from the
/// node id's `#`-suffix (`None` if the id has no parseable `#ord` suffix).
/// Document → `"path  (document)"`.
/// Other    → `None` (caller decides whether to skip or fall back to the raw id).
fn node_ref(node: &crate::graph::store::Node) -> Option<String> {
    let tp = node.prov.source_path.as_str();
    match node.node_type.as_str() {
        "Section" => {
            let ord = node
                .id
                .rsplit_once('#')
                .and_then(|(_, o)| o.parse::<u64>().ok())?;
            if node.label.is_empty() {
                Some(format!("{}#{}", tp, ord))
            } else {
                Some(format!("{}#{} · {}", tp, ord, node.label))
            }
        }
        "Document" => Some(format!("{}  (document)", tp)),
        _ => None,
    }
}

/// Advisory check for a grounded node's source having drifted since grounding: compares the
/// stored `Provenance.file_sig` against a fresh `crate::index::store::file_sig` re-stat of the
/// source file, resolved against `roots` via the same label-aware `doc_file_in` logic `DocIndex`
/// uses (a node grounded in a SECONDARY root's document must re-stat under that root, not the
/// primary one). Re-stat results are cached per `source_path` for the life of the checker (one per
/// tool call — many nodes typically share a doc). Same comparison as
/// `graph::generalize::hygiene::stale_nodes`, single-node form: a `None` stored sig, or a
/// missing/unreadable source, is never stale.
pub struct StaleChecker {
    roots: Vec<crate::root::Root>,
    cache: std::cell::RefCell<
        std::collections::HashMap<String, Option<crate::index::manifest::FileSig>>,
    >,
}

impl StaleChecker {
    pub fn new(roots: Vec<crate::root::Root>) -> Self {
        Self {
            roots,
            cache: Default::default(),
        }
    }

    pub fn is_stale(&self, node: &crate::graph::store::Node) -> bool {
        let Some(stored) = node.prov.file_sig else {
            return false;
        };
        let cur = *self
            .cache
            .borrow_mut()
            .entry(node.prov.source_path.clone())
            .or_insert_with(|| {
                let abs = crate::index::store::doc_file_in(&self.roots, &node.prov.source_path);
                crate::index::store::file_sig(&abs).ok()
            });
        matches!(cur, Some(cur) if cur != stored)
    }
}

/// Compact community/centrality/staleness annotation. The community/centrality part is drawn
/// from `node_meta` (populated by `kb graph generalize` / auto-run at the end of `reindex`) and
/// is "" when no meta exists yet, so output is byte-identical on graphs that haven't been
/// generalized. When `stale` is `Some` and the node's source has drifted (`StaleChecker::is_stale`),
/// `⚠ stale` is appended regardless of `node_meta` state. Format:
/// `"  · comm 3 · pr 0.142 · deg 5 · ⚠ stale"` — only the parts that are present.
fn meta_suffix(
    g: &crate::graph::store::GraphStore,
    id: &str,
    stale: Option<&StaleChecker>,
) -> String {
    // community / pagerank / degree are SIMILAR-derived (generalize) — they belong to the `related`
    // cross-case view, not the reasoning surface. Dropped here so glossary/related edge lines stay
    // a thin grounded chain (they also bloated the reader's context). Staleness stays: it is a
    // grounding-integrity signal, not a similarity metric.
    let mut parts = Vec::new();
    if let Some(sc) = stale {
        if let Ok(Some(node)) = g.get_node(id) {
            if sc.is_stale(&node) {
                parts.push("⚠ stale".to_string());
            }
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("  · {}", parts.join(" · "))
    }
}

/// The ontology-derived knob the reasoning tools need: which relations form the spines, so
/// `glossary` can walk a node's full chain. Built once per call from `Ontology` by each surface
/// (MCP + eval) so both render identically. (The evidence anchor is the fixed `graph::MENTIONS`
/// contract — not configured here.)
pub struct ChainSpec {
    pub spine_rels: Vec<String>,
}

impl ChainSpec {
    pub fn from_ontology(ont: &crate::graph::ontology::Ontology) -> Self {
        ChainSpec {
            spine_rels: ont.spine_relations(),
        }
    }
}

impl Default for ChainSpec {
    /// No spines — `glossary` prints just the node head. Used by callers/tests that don't drive
    /// the reasoning chain.
    fn default() -> Self {
        ChainSpec {
            spine_rels: Vec::new(),
        }
    }
}

/// Render the far node of an edge: its `(path#ord)` anchor for a section/document, else
/// `id  [type]  label`. Used by `related` to show related cases.
fn endpoint_ref(_idx: &DocIndex, g: &crate::graph::store::GraphStore, nid: &str) -> String {
    match g.get_node(nid) {
        Ok(Some(node)) => match node_ref(&node) {
            Some(r) => r,
            None => format!("{}  [{}]  {}", node.id, node.node_type, node.label),
        },
        _ => nid.to_string(),
    }
}

/// The read anchor for a reasoning node: follow its `MENTIONS` edge (the fixed evidence contract)
/// to a Section and render the section's `(path#ord · label)`, so the agent can `read(path, ord)`
/// for the detail behind the node. Empty string when the node mentions no indexed section.
pub(crate) fn read_anchor(
    _idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    id: &str,
) -> String {
    for e in g.outgoing(id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Ok(Some(sec)) = g.get_node(&e.to) {
            if let Some(r) = node_ref(&sec) {
                return format!("   — read {r}");
            }
        }
    }
    String::new()
}

/// The document that "owns" `id`, for `scope` filtering: a Section/Document node's own
/// `prov.source_path`; any other (reasoning) node follows its `MENTIONS` edge to a
/// Section/Document node and uses THAT path. `None` when no owning document resolves — e.g. a
/// purely ungrounded query-side node with no MENTIONS — which [`in_scope`] treats as out of scope.
pub fn owning_doc(g: &crate::graph::store::GraphStore, id: &str) -> Option<String> {
    let node = g.get_node(id).ok().flatten()?;
    if matches!(node.node_type.as_str(), "Section" | "Document") {
        return Some(node.prov.source_path.clone());
    }
    for e in g.outgoing(id).unwrap_or_default() {
        if e.edge_type != crate::graph::MENTIONS {
            continue;
        }
        if let Ok(Some(sec)) = g.get_node(&e.to) {
            if matches!(sec.node_type.as_str(), "Section" | "Document") {
                return Some(sec.prov.source_path);
            }
        }
    }
    None
}

/// True when `doc` (a node's owning-document path, if any — see [`owning_doc`]) matches the
/// compiled `scope` glob. `None` glob = always true (no scope set — unchanged behaviour). `None`
/// doc with a set glob = false: an unattributable node isn't "material belonging to this
/// document", so it is filtered out.
pub fn in_scope(glob: Option<&globset::GlobMatcher>, doc: Option<&str>) -> bool {
    match glob {
        None => true,
        Some(m) => doc.is_some_and(|d| crate::glob::path_matches(m, d)),
    }
}

/// Compile a `scope` MCP/CLI argument (a bare document path or a real glob) once per call,
/// mirroring how `grep`'s `path` is scoped: [`crate::grep::path_to_glob`] turns a plain path into
/// `**/<p>` (and strips a trailing `#n`) while a value already carrying glob metacharacters passes
/// through unchanged; [`crate::glob::compile_glob`] then compiles it. `None`/empty/
/// whitespace-only `scope` compiles to `Ok(None)` — no filtering, identical to omitting it.
pub fn compile_scope(scope: Option<&str>) -> Result<Option<globset::GlobMatcher>, String> {
    match scope.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(s) => crate::glob::compile_glob(&crate::grep::path_to_glob(s))
            .map(Some)
            .map_err(|e| format!("scope error: {e}")),
    }
}

/// Walk a reasoning node's full spine chain (e.g. Symptom → Cause → Resolution, or Task →
/// Resolution) by following outgoing edges whose type is one of `spine_rels`, transitively. Each
/// hop is one indented line `→ REL  [Type] label  — read <anchor>`; deeper hops indent further.
/// `seen` breaks cycles. SIMILAR/structural edges are intentionally skipped — they belong to
/// `related`, not the answer chain.
#[allow(clippy::too_many_arguments)]
fn chain_lines(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    id: &str,
    spec: &ChainSpec,
    depth: usize,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
    at: Option<&str>,
    stale: Option<&StaleChecker>,
) {
    // Bound the walk: without a cap, a densely-connected reasoning graph (many facts sharing
    // entities) lets a single glossary call render its whole connected component — hundreds of KB
    // that overflow the reader's context. A depth cap plus a total-line budget keep the chain
    // useful and small on any graph; sparse graphs (short chains) are unaffected.
    const MAX_CHAIN_DEPTH: usize = 5;
    const MAX_CHAIN_LINES: usize = 12;
    if depth >= MAX_CHAIN_DEPTH || out.len() >= MAX_CHAIN_LINES {
        return;
    }
    for e in g.outgoing(id).unwrap_or_default() {
        if out.len() >= MAX_CHAIN_LINES {
            return;
        }
        if !spec.spine_rels.iter().any(|r| r == &e.edge_type) {
            continue;
        }
        if !seen.insert(e.to.clone()) {
            continue;
        }
        if let Some(a) = at {
            if !g.visible_at(&e.to, a).unwrap_or(true) {
                continue;
            }
        }
        let Ok(Some(node)) = g.get_node(&e.to) else {
            continue;
        };
        let indent = "    ".repeat(depth + 1);
        out.push(format!(
            "{indent}→ {}  [{}]  {}{}{}",
            e.edge_type,
            node.node_type,
            node.label,
            meta_suffix(g, &node.id, stale),
            read_anchor(idx, g, &node.id),
        ));
        chain_lines(idx, g, &node.id, spec, depth + 1, seen, out, at, stale);
    }
}

/// Resolve a name/term to graph nodes and render each with its full reasoning chain.
/// Structural nodes (Section/Document) show their `(path#ord)` anchor. A reasoning node
/// (Symptom/Cause/Task/…) shows its `id [type] label` then, walked from it along the ontology's
/// spine relations, the whole chain to the Resolution — so ONE `glossary` call surfaces the
/// cause and the fix, each with a `read` anchor. SIMILAR/community links live in `related`.
/// Empty → `"(no matches)"`. `as_of` (when `Some`), normalized via `temporal::normalize_point`,
/// hides any resolved node (and any chain hop) outside its authored validity interval
/// (`GraphStore::visible_at`); a timeless node (no validity row) is always shown. `stale` (when
/// `Some`), flags any resolved node (or chain hop) whose source has drifted since grounding with
/// an inline `⚠ stale` marker — advisory only, never hides the node. `scope` (when `Some`), a bare
/// document path or glob, drops any resolved entry (and any composed candidate) whose owning
/// document ([`owning_doc`]) doesn't match; an unattributable entry is dropped too.
#[allow(clippy::too_many_arguments)]
/// Back-compat wrapper: `glossary` without a ranking query. Composed candidates fall back to
/// ranking by the entity name.
pub fn glossary(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    glossary_with_query(idx, g, name, None, spec, trace, as_of, stale, scope)
}

/// Look an entity up. `query` (when the caller has it — e.g. the full question) ranks the composed
/// neighbourhood by the question's own terms, not just the entity name; `None` ranks by the name.
#[allow(clippy::too_many_arguments)]
pub fn glossary_with_query(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    glossary_with_query_counted(idx, g, name, query, spec, trace, as_of, stale, scope).0
}

/// Same as [`glossary_with_query`], but also returns how many entity matches actually survived the
/// `as_of`/`scope` filtering and were rendered (the same `visible` set the body is built from) — the
/// CLI's `graph glossary` summary count needs THIS number, not an independent unfiltered `resolve()`
/// re-query, which would overstate the count whenever `--as-of`/`--scope` narrows what's shown.
#[allow(clippy::too_many_arguments)]
pub fn glossary_with_query_counted(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> (String, usize) {
    // Log the FULL rendered body (what the reader actually sees), not just an id count — otherwise a
    // trace is a black box and a mislabeled/mis-grounded chain terminal is invisible. Bodies are
    // already bounded by the entry/depth caps inside. Wrapper captures every return path of _inner.
    let (body, shown) = glossary_with_query_inner(idx, g, name, query, spec, as_of, stale, scope);
    trace.log(
        "glossary",
        json!({ "name": name, "query": query }),
        json!({ "body": body }),
    );
    (body, shown)
}

/// Returns `(rendered body, count of entity matches actually shown)` — the count is the same
/// `visible` set (post `as_of`/`scope` filtering) the body renders, never a wider or independent
/// query, so a caller's headline count can never drift from what's printed above it.
#[allow(clippy::too_many_arguments)]
fn glossary_with_query_inner(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    name: &str,
    query: Option<&str>,
    spec: &ChainSpec,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> (String, usize) {
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return (format!("as_of error: {e}"), 0),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return (e, 0),
    };
    match g.resolve(name) {
        Ok(ids) => {
            if ids.is_empty() {
                return ("(no matches)".to_string(), 0);
            }
            // A very common entity can be an alias on many facts; rendering each fact's full spine
            // chain floods the reader's context (a hub entity ballooned to hundreds of lines). Cap
            // the number of entry facts we expand — `resolve` returns them best-first, so the head
            // is the most relevant — and note the remainder so the reader knows to narrow the query.
            const GLOSSARY_MAX_ENTRIES: usize = 6;
            let visible: Vec<&String> = ids
                .iter()
                .filter(|id| {
                    at.as_deref()
                        .is_none_or(|a| g.visible_at(id, a).unwrap_or(true))
                        && in_scope(scope_glob.as_ref(), owning_doc(g, id).as_deref())
                })
                .collect();
            let visible_len = visible.len();
            let truncated = visible_len.saturating_sub(GLOSSARY_MAX_ENTRIES);
            let mut lines: Vec<String> = visible
                .into_iter()
                .take(GLOSSARY_MAX_ENTRIES)
                .map(|id| match g.get_node(id) {
                    Ok(Some(node)) => {
                        let base = format!("{}  [{}]  {}", node.id, node.node_type, node.label);
                        match node_ref(&node) {
                            // Structural node (Section/Document): show its anchor. A common entity
                            // whose name exactly matches a section title short-circuits `resolve` to
                            // this stub alone (the exact-label fast path never reaches BM25), so ALSO
                            // surface the reasoning nodes grounded (MENTIONS) to this chunk —
                            // otherwise a lookup of e.g. "Sun" yields a bare pointer and no facts.
                            Some(r) => {
                                let stub =
                                    format!("{base}  —  {r}{}", meta_suffix(g, &node.id, stale));
                                let grounded: Vec<String> = g
                                    .incoming(&node.id)
                                    .unwrap_or_default()
                                    .into_iter()
                                    .filter(|e| e.edge_type == crate::graph::MENTIONS)
                                    .filter_map(|e| g.get_node(&e.from).ok().flatten())
                                    .filter(|n| node_ref(n).is_none()) // reasoning nodes only
                                    .take(8)
                                    .map(|n| {
                                        let line = format!(
                                            "{}  [{}]  {}{}",
                                            n.id,
                                            n.node_type,
                                            n.label,
                                            read_anchor(idx, g, &n.id)
                                        );
                                        // Expand this fact's reasoning chain inline (the same
                                        // rendering a direct node match gets), so the next fact in
                                        // a multi-hop path is visible in this one call — the reader
                                        // never has to pass a node id to neighbors/path.
                                        let mut seen = std::collections::HashSet::new();
                                        seen.insert(node.id.clone());
                                        seen.insert(n.id.clone());
                                        let mut chain = Vec::new();
                                        chain_lines(
                                            idx,
                                            g,
                                            &n.id,
                                            spec,
                                            0,
                                            &mut seen,
                                            &mut chain,
                                            at.as_deref(),
                                            stale,
                                        );
                                        if chain.is_empty() {
                                            line
                                        } else {
                                            format!("{line}\n{}", chain.join("\n"))
                                        }
                                    })
                                    .collect();
                                if grounded.is_empty() {
                                    stub
                                } else {
                                    format!("{stub}\n{}", grounded.join("\n"))
                                }
                            }
                            // reasoning node: append its spine chain (cause → resolution) inline
                            None => {
                                // The `— read` anchor (MENTIONS grounding) is the actionable source
                                // pointer. When it exists, drop the separate `@owner`: showing a
                                // second, possibly different document (the node's nominal owner vs
                                // the grounded doc — e.g. a component doc vs the standard it cites)
                                // made agents read the wrong one. Fall back to `@owner` only for an
                                // ungrounded node, where it is the only pointer to a document.
                                let anchor = read_anchor(idx, g, &node.id);
                                let owner =
                                    if node.prov.source_path.is_empty() || !anchor.is_empty() {
                                        String::new()
                                    } else {
                                        format!("  @{}", node.prov.source_path)
                                    };
                                let head = format!(
                                    "{base}{owner}{}{anchor}",
                                    meta_suffix(g, &node.id, stale)
                                );
                                let mut seen = std::collections::HashSet::new();
                                seen.insert(node.id.clone());
                                let mut chain = Vec::new();
                                chain_lines(
                                    idx,
                                    g,
                                    &node.id,
                                    spec,
                                    0,
                                    &mut seen,
                                    &mut chain,
                                    at.as_deref(),
                                    stale,
                                );
                                if chain.is_empty() {
                                    head
                                } else {
                                    format!("{head}\n{}", chain.join("\n"))
                                }
                            }
                        }
                    }
                    _ => id.clone(),
                })
                .collect();
            if lines.is_empty() {
                ("(no matches)".to_string(), 0)
            } else {
                if truncated > 0 {
                    lines.push(format!(
                        "… {truncated} more fact(s) name this entity — narrow the query or use reach/sql to pick the one you need."
                    ));
                }
                // Composed neighborhood via Personalized PageRank: seed a random walk with restart
                // from the question's lexical hits (resolve over the node index) plus this entity,
                // and surface the top non-structural nodes it reaches by CONNECTIVITY — the multi-hop
                // target the reader would otherwise walk to by hand. Ontology-blind (the walk reads
                // no edge/node types), so a terminal answer that shares no words with the question
                // still floats up, and hubs disperse without a df cap.
                if let Ok(cands) =
                    crate::graph::compose::compose_hybrid(g, name, query.unwrap_or(name), 20)
                {
                    let shown: std::collections::HashSet<&str> =
                        ids.iter().map(|s| s.as_str()).collect();
                    let extra: Vec<String> = cands
                        .iter()
                        .filter(|c| !shown.contains(c.id.as_str()))
                        .filter(|c| in_scope(scope_glob.as_ref(), owning_doc(g, &c.id).as_deref()))
                        .map(|c| {
                            // Show the node's ACTUAL type, whatever the ontology calls it — never a
                            // hardcoded "Fact".
                            let ty = g
                                .get_node(&c.id)
                                .ok()
                                .flatten()
                                .map(|n| n.node_type)
                                .unwrap_or_default();
                            format!(
                                "{}  [{ty}]  {}{}",
                                c.id,
                                c.label,
                                read_anchor(idx, g, &c.id)
                            )
                        })
                        .collect();
                    if !extra.is_empty() {
                        lines.push(
                            "— composed (reachable from here via the reasoning graph) —"
                                .to_string(),
                        );
                        lines.extend(extra);
                    }
                }
                (lines.join("\n"), visible_len)
            }
        }
        Err(e) => (format!("glossary error: {e}"), 0),
    }
}

/// The generalization layer around a node: its SIMILAR cross-links — the shared-evidence
/// "related cases" written by the generalize pass — plus same-community siblings (other reasoning
/// nodes in the same connected component, top by PageRank). The target is either an explicit
/// reasoning-node `id` (copied from a `glossary` line) or a chunk `(path, n)` that resolves to
/// its Section node. Each related node renders with a `read` anchor. No links →
/// `"(no related cases)"`. (Spine chains live in `glossary`; this is the cross-case view.)
/// Top community siblings / stats examples per cluster (PageRank-ranked).
const COMMUNITY_TOP_LIMIT: usize = 8;

/// Resolve a tool's target node from either an explicit `node` id or a `(path, n)` chunk ref —
/// the shared entry-point for `related` / `neighbors` / `path`. `#0` is tolerated as `#1`
/// (models write 0 out of habit). Err holds a ready-to-return user message.
/// Resolve a tool's target node to `(id, note)`. An exact node id is used as-is (`note = None`).
/// Otherwise the string is treated as a name and resolved fuzzily via the same resolver `glossary`
/// uses — small models can't reliably reproduce a hashed id, so they may pass the label/entity
/// instead. Any such substitution returns a `note` so the caller can surface "searched X → used Y"
/// and it is never a silent swap.
///
/// `scope` (when set) narrows a fuzzy NAME resolution to candidates whose owning document matches:
/// the first in-scope hit is preferred over `resolve`'s plain best-first order, falling back to the
/// unrestricted best hit only when NONE of the candidates are in scope (so a scoped `reach` anchor
/// lookup never hard-fails just because its best-ranked namesake lives in another document). An
/// explicit node id or a `(path, n)` chunk ref is used as-is regardless of scope — the caller
/// already pinned it precisely.
fn resolve_node_ref(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    scope: Option<&globset::GlobMatcher>,
) -> Result<(String, Option<String>), String> {
    if let Some(nid) = node.filter(|s| !s.trim().is_empty()) {
        let nid = nid.trim();
        // Exact node id → use it, no note.
        if matches!(g.get_node(nid), Ok(Some(_))) {
            return Ok((nid.to_string(), None));
        }
        // Not an id we hold: treat it as a name and resolve fuzzily. Report the substitution.
        if let Ok(hits) = g.resolve(nid) {
            let chosen = match scope {
                Some(m) => hits
                    .iter()
                    .find(|h| in_scope(Some(m), owning_doc(g, h).as_deref()))
                    .cloned()
                    .or_else(|| hits.first().cloned()),
                None => hits.into_iter().next(),
            };
            if let Some(hit) = chosen {
                let label = g
                    .get_node(&hit)
                    .ok()
                    .flatten()
                    .map(|x| x.label)
                    .unwrap_or_default();
                let note =
                    format!("note: \"{nid}\" is not a node id — resolved it to {hit} ({label})");
                return Ok((hit, Some(note)));
            }
        }
        return Err(format!(
            "no node matches \"{nid}\" as an id or a name — copy an id or entity from a glossary/search line"
        ));
    }
    if let (Some(p), Some(nn)) = (path, n) {
        let nn = if nn == 0 { 1 } else { nn };
        return match idx.chunk_exists(p, nn) {
            Ok(true) => Ok((crate::graph::build::section_id(p, &nn.to_string()), None)),
            Ok(false) => Err(format!(
                "no chunk #{nn} in {p}; chunk numbers start at #1 — take it from a search/grep/read"
            )),
            Err(e) => Err(format!("resolve error: {e}")),
        };
    }
    Err("need a node id (from glossary) or a (path, n) chunk".to_string())
}

/// Prepend a resolution `note` (from [`resolve_node_ref`]) to a tool's body, so a fuzzy id
/// substitution is always visible to the caller.
fn prepend_note(note: Option<String>, body: String) -> String {
    match note {
        Some(n) => format!("{n}\n{body}"),
        None => body,
    }
}

/// `as_of` (when `Some`), normalized via `temporal::normalize_point`, drops any SIMILAR/COMMUNITY
/// endpoint outside its authored validity interval (`GraphStore::visible_at`); a timeless node
/// (no validity row) is always shown. This filters the *surrounding* graph only — the anchor node
/// itself (resolved from `node`/`path`+`n`) is always looked up and its related nodes computed
/// regardless of the anchor's own validity window. `stale` (when `Some`) flags any drifted-source
/// endpoint with an inline `⚠ stale` marker. `scope` (when `Some`), a bare document path or glob,
/// drops any surrounding endpoint whose owning document ([`owning_doc`]) doesn't match — same
/// filtering-the-surrounding-graph-only rule as `as_of`; an unattributable endpoint is dropped too.
#[allow(clippy::too_many_arguments)]
pub fn related(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    let (id, note) = match resolve_node_ref(idx, g, node, path, n, None) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return format!("as_of error: {e}"),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let visible = |nid: &str| {
        at.as_deref()
            .is_none_or(|a| g.visible_at(nid, a).unwrap_or(true))
            && in_scope(scope_glob.as_ref(), owning_doc(g, nid).as_deref())
    };
    let mut seen = std::collections::HashSet::new();
    let mut lines = Vec::new();
    for e in g.outgoing(&id).unwrap_or_default() {
        if e.edge_type == "SIMILAR" && visible(&e.to) && seen.insert(e.to.clone()) {
            lines.push(format!(
                "SIMILAR  {}{}{}",
                endpoint_ref(idx, g, &e.to),
                meta_suffix(g, &e.to, stale),
                read_anchor(idx, g, &e.to)
            ));
        }
    }
    for e in g.incoming(&id).unwrap_or_default() {
        if e.edge_type == "SIMILAR" && visible(&e.from) && seen.insert(e.from.clone()) {
            lines.push(format!(
                "SIMILAR  {}{}{}",
                endpoint_ref(idx, g, &e.from),
                meta_suffix(g, &e.from, stale),
                read_anchor(idx, g, &e.from)
            ));
        }
    }
    if let Ok(Some(meta)) = g.node_meta(&id) {
        if let Some(comm) = meta.community {
            if let Ok(siblings) = g.community_siblings(comm, &id, COMMUNITY_TOP_LIMIT) {
                for (sib_id, _) in siblings {
                    if visible(&sib_id) && seen.insert(sib_id.clone()) {
                        lines.push(format!(
                            "COMMUNITY  {}{}{}",
                            endpoint_ref(idx, g, &sib_id),
                            meta_suffix(g, &sib_id, stale),
                            read_anchor(idx, g, &sib_id),
                        ));
                    }
                }
            }
        }
    }
    let body = if lines.is_empty() {
        "(no related cases)".to_string()
    } else {
        lines.join("\n")
    };
    let out = prepend_note(note, body);
    // Log the rendered body (what the reader sees), not just counts — see glossary wrapper.
    trace.log("related", json!({"id": id}), json!({ "body": out }));
    out
}

/// One structural-neighbor line: `<EDGE_TYPE> <arrow>  <endpoint><meta><read-anchor>`.
/// `forward=true` prints `->` (an outgoing edge), `false` prints `<-` (incoming).
#[allow(clippy::too_many_arguments)]
fn edge_line(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    edge_type: &str,
    forward: bool,
    endpoint_id: &str,
    stale: Option<&StaleChecker>,
) -> String {
    let arrow = if forward { "->" } else { "<-" };
    format!(
        "{:<16}{}  {}{}{}",
        edge_type,
        arrow,
        endpoint_ref(idx, g, endpoint_id),
        meta_suffix(g, endpoint_id, stale),
        read_anchor(idx, g, endpoint_id),
    )
}

/// Structural 1-hop neighbors: the node's actual typed edges (e.g. REFERENCES, CONSTRAINED_BY),
/// each with its real direction. `direction` filters to outgoing (`"out"`), incoming (`"in"`) or
/// both; `edge_types` (when set) keeps only those relation names. `as_of` (when `Some`),
/// normalized via `temporal::normalize_point`, drops any endpoint outside its authored validity
/// interval (`GraphStore::visible_at`); a timeless endpoint (no validity row) is always shown.
/// This filters the *surrounding* graph only — the anchor node itself (resolved from
/// `node`/`path`+`n`) is always looked up and its edges enumerated regardless of the anchor's own
/// validity window. `stale` (when `Some`) flags any drifted-source endpoint with an inline
/// `⚠ stale` marker. `scope` (when `Some`), a bare document path or glob, drops any surrounding
/// endpoint whose owning document ([`owning_doc`]) doesn't match — same filtering-the-surrounding-
/// graph-only rule as `as_of`; an unattributable endpoint is dropped too.
#[allow(clippy::too_many_arguments)]
pub fn neighbors(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    node: Option<&str>,
    path: Option<&str>,
    n: Option<u64>,
    edge_types: Option<&[String]>,
    direction: &str,
    trace: &TraceLog,
    as_of: Option<&str>,
    stale: Option<&StaleChecker>,
    scope: Option<&str>,
) -> String {
    let (id, note) = match resolve_node_ref(idx, g, node, path, n, None) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let at = match as_of
        .map(crate::graph::temporal::normalize_point)
        .transpose()
    {
        Ok(a) => a,
        Err(e) => return format!("as_of error: {e}"),
    };
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let visible = |nid: &str| {
        at.as_deref()
            .is_none_or(|a| g.visible_at(nid, a).unwrap_or(true))
            && in_scope(scope_glob.as_ref(), owning_doc(g, nid).as_deref())
    };
    let want = |et: &str| edge_types.is_none_or(|ts| ts.iter().any(|t| t == et));
    let mut lines = Vec::new();
    if direction != "in" {
        for e in g.outgoing(&id).unwrap_or_default() {
            if want(&e.edge_type) && visible(&e.to) {
                lines.push(edge_line(idx, g, &e.edge_type, true, &e.to, stale));
            }
        }
    }
    if direction != "out" {
        for e in g.incoming(&id).unwrap_or_default() {
            // A self-loop (from == id) is both outgoing and incoming; when the outgoing pass also
            // ran (direction "both") it was already printed, so don't emit it a second time.
            if e.from == id && direction != "in" {
                continue;
            }
            if want(&e.edge_type) && visible(&e.from) {
                lines.push(edge_line(idx, g, &e.edge_type, false, &e.from, stale));
            }
        }
    }
    let body = if lines.is_empty() {
        "(no structural edges)".to_string()
    } else {
        lines.join("\n")
    };
    let out = prepend_note(note, body);
    // Log the rendered body (what the reader sees), not just an edge count — see glossary wrapper.
    trace.log(
        "neighbors",
        json!({"id": id, "direction": direction}),
        json!({ "body": out }),
    );
    out
}

/// Default bridge budget when `bridge=true`: one cross-document hop covers almost all real
/// multi-hops; a bigger budget compounds fuzzy-match error, so it is not exposed as a caller knob
/// here — `bridge_budget >= 2` stays an explicit `traverse::reach` call, not the reader surface
/// (design spec §7.5).
const DEFAULT_REACH_BRIDGE_BUDGET: usize = 1;

/// The cross-document reasoning primitive (design spec §6): one traversal, two directions.
/// `to` omitted (all three `to_*` args empty) is **discovery/answering** — walk `relation` forward
/// from `from`, crossing document boundaries on shared salient mentions, and return every node it
/// reaches as a candidate answer; no answer is supplied by the caller. `to` given is
/// **verification** — does a grounded path from `from` to that specific candidate exist? Same BFS
/// engine (`crate::graph::traverse::reach`) both ways, `to` is simply optional.
///
/// `relation` fuzzy-matches an ontology edge type (`None` ⇒ all `chaining`-role relations,
/// undirected). `bridge` toggles the cross-document bridge: `false` ⇒ bridge_budget 0 (graph-only,
/// role-filtered, forward-first — no silent doc-crossing); `true` ⇒
/// [`DEFAULT_REACH_BRIDGE_BUDGET`]. `max_depth` is clamped to `[1, 12]`.
///
/// Render (spec §6/§7.5 transparency MUST): every discovered/verified path is a hop chain — the
/// `from` node's glossary-style handle, then one indented line per hop. An in-graph edge hop
/// renders with an arrow (`--REL-->` / `<--REL--`, the old `path` tool's convention); a
/// cross-document **bridge hop** renders as `↝ bridged on "<term>" (conf 0.NN)` so the reader
/// always sees WHERE and on what mention the reasoning crossed a document — never a silent jump.
/// Discovery with nothing found, or verify with no grounded path, returns a plain-English message
/// instead of an empty body. `scope` (when `Some`), a bare document path or glob: (1) narrows a
/// fuzzy NAME resolution of `from`/`to` to in-scope candidates ([`resolve_node_ref`]'s `scope`
/// param — an exact id or `path`+`n` ref is unaffected, it's already precise), and (2) drops any
/// discovered/verified hop-chain whose TERMINAL node's owning document ([`owning_doc`]) doesn't
/// match, before rendering — this reproduces `grep`'s doc-scoping for cross-document reasoning
/// without adding a per-hop gate (out of scope for this primitive; see module docs).
#[allow(clippy::too_many_arguments)]
pub fn reach(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    ont: &crate::graph::ontology::Ontology,
    from_node: Option<&str>,
    from_path: Option<&str>,
    from_n: Option<u64>,
    relation: Option<&str>,
    to_node: Option<&str>,
    to_path: Option<&str>,
    to_n: Option<u64>,
    max_depth: usize,
    bridge: bool,
    trace: &TraceLog,
    scope: Option<&str>,
) -> String {
    let scope_glob = match compile_scope(scope) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let (from, note_from) =
        match resolve_node_ref(idx, g, from_node, from_path, from_n, scope_glob.as_ref()) {
            Ok(x) => x,
            Err(m) => return format!("from: {m}"),
        };
    // `to` is optional: this is discovery mode only when the caller supplied no `to_*` ref at all.
    // Only attempt to resolve `to` when one was actually given, so a discovery call never sees a
    // spurious "to: ..." resolution error.
    let to_requested =
        to_node.is_some_and(|s| !s.trim().is_empty()) || (to_path.is_some() && to_n.is_some());
    let (to, note_to) = if to_requested {
        match resolve_node_ref(idx, g, to_node, to_path, to_n, scope_glob.as_ref()) {
            Ok((id, note)) => (Some(id), note),
            Err(m) => return format!("to: {m}"),
        }
    } else {
        (None, None)
    };
    let notes: Vec<String> = [note_from, note_to].into_iter().flatten().collect();
    let note = (!notes.is_empty()).then(|| notes.join("\n"));
    let depth = max_depth.clamp(1, 12);
    let budget = if bridge {
        DEFAULT_REACH_BRIDGE_BUDGET
    } else {
        0
    };

    let body = match crate::graph::traverse::reach(
        g,
        ont,
        &from,
        relation,
        to.as_deref(),
        depth,
        budget,
    ) {
        Ok(mut res) => {
            // Filter rendered terminal/bridge endpoints: drop any hop-chain whose last node isn't
            // in scope. Discovery mode drops out-of-scope targets; verify mode's single path (if
            // its terminal — the requested `to` — falls out of scope) empties `paths`, so
            // `render_reach_result` naturally reports "no grounded path" rather than showing it.
            if let Some(m) = scope_glob.as_ref() {
                res.paths.retain(|hops| {
                    hops.last()
                        .is_some_and(|h| in_scope(Some(m), owning_doc(g, &h.node).as_deref()))
                });
            }
            let rendered = render_reach_result(idx, g, &from, to.as_deref(), relation, depth, &res);
            // Log the rendered body (what the reader sees), not just counts — see glossary wrapper.
            trace.log(
                "reach",
                json!({"from": from, "to": to, "relation": relation, "bridge": bridge}),
                json!({ "body": rendered }),
            );
            rendered
        }
        Err(e) => format!("reach error: {e}"),
    };
    prepend_note(note, body)
}

/// One hop-chain of a [`reach`] result: the anchor node's handle, then one indented line per hop —
/// shared by discovery (one chain per discovered target) and verify (the single found path).
fn render_reach_chain(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    hops: &[crate::graph::traverse::Hop],
) -> String {
    use crate::graph::traverse::HopVia;
    let mut out = Vec::with_capacity(hops.len());
    for (i, h) in hops.iter().enumerate() {
        if i == 0 {
            out.push(format!(
                "{}{}",
                endpoint_ref(idx, g, &h.node),
                read_anchor(idx, g, &h.node)
            ));
            continue;
        }
        let arrow = match h.via.as_ref().expect("non-first reach hop has via") {
            HopVia::Edge {
                edge_type,
                forward: true,
            } => format!("--{edge_type}-->"),
            HopVia::Edge {
                edge_type,
                forward: false,
            } => format!("<--{edge_type}--"),
            HopVia::Bridge { term, confidence } => {
                format!("↝ bridged on \"{term}\" (conf {confidence:.2})")
            }
        };
        out.push(format!(
            "  {}  {}{}",
            arrow,
            endpoint_ref(idx, g, &h.node),
            read_anchor(idx, g, &h.node)
        ));
    }
    out.join("\n")
}

/// Render a [`crate::graph::traverse::ReachResult`]: verify-mode (`to = Some`) shows the single
/// grounding path, or a "no grounded path" message when none closes; discovery mode (`to = None`)
/// shows one hop chain per discovered target (blank-line separated), capped at
/// [`REACH_MAX_CHAINS`], or a "no reachable targets" message when the walk finds nothing.
///
/// Mirrors `glossary`'s `GLOSSARY_MAX_ENTRIES`: the same count, the same "… N more" shape, because
/// it is the same hazard — one graph tool filling a reader's whole context from a dense neighborhood.
const REACH_MAX_CHAINS: usize = 6;

fn render_reach_result(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    from: &str,
    to: Option<&str>,
    relation: Option<&str>,
    depth: usize,
    res: &crate::graph::traverse::ReachResult,
) -> String {
    match to {
        Some(target) => match res.paths.first() {
            Some(hops) => render_reach_chain(idx, g, hops),
            None => format!("no grounded path from {from} to {target} within depth {depth}"),
        },
        None => {
            if res.paths.is_empty() {
                format!(
                    "no reachable targets from {from} along {} within depth {depth}",
                    relation.unwrap_or("any chaining relation")
                )
            } else {
                // Capped like `glossary`'s entry list, and for the same reason: discovery with no
                // `relation` walks every chaining edge, the traversal budget alone is
                // `REACH_MAX_VISITED` (512) nodes, and an uncapped render is how a single graph
                // call once produced a 638 KB reply that overflowed the reader's context. The
                // marker names the overflow and what to do about it instead of hiding it.
                let mut chains: Vec<String> = res
                    .paths
                    .iter()
                    .take(REACH_MAX_CHAINS)
                    .map(|hops| render_reach_chain(idx, g, hops))
                    .collect();
                if let Some(extra) = res.paths.len().checked_sub(REACH_MAX_CHAINS) {
                    if extra > 0 {
                        chains.push(format!(
                            "… {extra} more target(s) — narrow this with `relation` (one ontology \
                             edge type) or a smaller `max_depth`."
                        ));
                    }
                }
                chains.join("\n\n")
            }
        }
    }
}

fn stats_example_line(
    g: &crate::graph::store::GraphStore,
    id: &str,
    meta: &crate::graph::store::NodeMeta,
) -> String {
    match g.get_node(id) {
        Ok(Some(n)) => {
            let pr = meta
                .pagerank
                .map(|p| format!("  · pr {p:.3}"))
                .unwrap_or_default();
            format!("  {}  [{}]  {}{}", n.id, n.node_type, n.label, pr)
        }
        _ => format!("  {id}"),
    }
}

/// Domain-independent breakdown of the graph: how many nodes of each `node_type`
/// and how many edges of each `edge_type` exist. Nothing here is hardcoded to a
/// domain — the type/relation names come from whatever ontology populated the
/// store (e.g. `nodes: Enum 8, Field 10, Section 40 | edges: CONSTRAINED_BY 8,
/// CONTAINS 40, MENTIONS 10`).
pub fn graph_type_counts(g: &crate::graph::store::GraphStore) -> String {
    use std::collections::BTreeMap;
    let mut node_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut edge_types: BTreeMap<String, usize> = BTreeMap::new();
    for n in g.all_nodes().unwrap_or_default() {
        *node_types.entry(n.node_type).or_default() += 1;
    }
    for e in g.all_edges().unwrap_or_default() {
        *edge_types.entry(e.edge_type).or_default() += 1;
    }
    let join = |m: &BTreeMap<String, usize>| {
        if m.is_empty() {
            "(none)".to_string()
        } else {
            m.iter()
                .map(|(k, v)| format!("{k} {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    format!(
        "by type — nodes: {} | edges: {}",
        join(&node_types),
        join(&edge_types)
    )
}

/// Universal "everything about one node" view: identity (`id`, `node_type`,
/// `label`, `aliases`) plus every OUTGOING and INCOMING edge with the other
/// endpoint's label. Fully domain-independent — used by `graph_stats(node=…)`.
pub fn node_inspect(g: &crate::graph::store::GraphStore, id: &str) -> String {
    let node = match g.get_node(id) {
        Ok(Some(n)) => n,
        Ok(None) => return format!("node {id}: not found"),
        Err(e) => return format!("node {id}: error: {e}"),
    };
    let label_of = |other: &str| match g.get_node(other) {
        Ok(Some(n)) => n.label,
        _ => "?".to_string(),
    };
    let aliases = if node.aliases.is_empty() {
        "—".to_string()
    } else {
        node.aliases.join(", ")
    };
    // Node ids are label-only, so always show the owner document — otherwise the
    // same field label across standards is indistinguishable in the head.
    let doc = if node.prov.source_path.is_empty() {
        "—"
    } else {
        node.prov.source_path.as_str()
    };
    let mut out = format!(
        "node {}\ntype: {}\ndoc: {}\nlabel: {}\naliases: {}",
        node.id, node.node_type, doc, node.label, aliases
    );
    let edges = g.all_edges().unwrap_or_default();
    let mut outgoing: Vec<String> = edges
        .iter()
        .filter(|e| e.from == node.id)
        .map(|e| format!("  -{}-> {} ({})", e.edge_type, e.to, label_of(&e.to)))
        .collect();
    let mut incoming: Vec<String> = edges
        .iter()
        .filter(|e| e.to == node.id)
        .map(|e| format!("  {} ({}) -{}->", e.from, label_of(&e.from), e.edge_type))
        .collect();
    outgoing.sort();
    incoming.sort();
    out.push_str(&format!("\noutgoing ({}):", outgoing.len()));
    out.push_str(&if outgoing.is_empty() {
        "\n  —".to_string()
    } else {
        format!("\n{}", outgoing.join("\n"))
    });
    out.push_str(&format!("\nincoming ({}):", incoming.len()));
    out.push_str(&if incoming.is_empty() {
        "\n  —".to_string()
    } else {
        format!("\n{}", incoming.join("\n"))
    });
    out
}

/// Graph node/edge counts and, when `node_meta` exists, a per-community overview with up to
/// [`COMMUNITY_TOP_LIMIT`] example nodes ranked by PageRank. Detail (type breakdown, per-community
/// examples) prints first; a trailing `cli_fmt::summary_string` block carries the headline counts
/// (`nodes`, `edges`, `communities`) last, per the CLI output contract.
pub fn graph_stats(g: &crate::graph::store::GraphStore) -> String {
    let nodes = g.node_count().unwrap_or(0);
    let edges = g.edge_count().unwrap_or(0);
    let mut out = graph_type_counts(g);
    // No top-level "communities: N" / "communities: (none)" headline here — that count lives
    // only in the trailing `cli_fmt::summary_string` block below. When there ARE communities,
    // the per-community breakdown (id, size, top examples) is genuine detail and stays; it just
    // no longer repeats the total that introduces it.
    let communities = if g.node_meta_count().unwrap_or(0) == 0 {
        0
    } else {
        let sizes = g.community_sizes().unwrap_or_default();
        for (comm, size) in &sizes {
            out.push_str(&format!("\n\ncomm {comm}  ({size} nodes)"));
            for (id, meta) in g
                .community_top_nodes(*comm, COMMUNITY_TOP_LIMIT)
                .unwrap_or_default()
            {
                out.push('\n');
                out.push_str(&stats_example_line(g, &id, &meta));
            }
        }
        sizes.len()
    };
    out.push('\n');
    out.push_str(&crate::cli_fmt::summary_string(&[
        ("nodes", nodes.to_string()),
        ("edges", edges.to_string()),
        ("communities", communities.to_string()),
    ]));
    out
}

/// Doc-scoped inventory for `graph_stats(doc=…)`: non-structural nodes owned by
/// `doc` (`source_path`) with all outgoing edges. Ontology-independent.
pub fn checklist_coverage_report(g: &crate::graph::store::GraphStore, doc: &str) -> String {
    match crate::graph::ops::doc_owned_inventory(g, doc) {
        Ok(Some(inv)) => {
            let mut lines = vec![format!("owned({doc}): {} nodes", inv.nodes.len())];
            for n in &inv.nodes {
                lines.push(format!("{}  [{}]  {}", n.id, n.node_type, n.label));
                for e in &n.outgoing {
                    lines.push(format!("  {} → {}", e.edge_type, e.to));
                }
            }
            lines.join("\n")
        }
        Ok(None) => format!("owned({doc}): (none)"),
        Err(e) => format!("owned({doc}): error: {e}"),
    }
}

/// Default per-file delivery cap for `get_source_file`, matching ZeroClaw's ACP `deliver_file`
/// limit (10 MB). Bytes above this degrade to a page slice or a structured error.
pub const DEFAULT_SOURCE_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// The deliverable source artifact: original bytes (or an extracted PDF page) plus a display name.
/// Never carries provenance text — that rides on `SourceFileOut::text`.
pub struct SourceBlob {
    pub filename: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}

/// Result of resolving a citation to its backing file. `text` is the model-facing provenance or
/// error line (never base64); `file` is the deliverable when resolution succeeded within the cap.
///
/// `error` says the call FAILED rather than returned a value, so the MCP layer can set `isError`.
/// Unlike [`ToolOut`] there is nothing to fall back on here — the tool's whole output IS the file —
/// so a disk/render failure returns the note alone, but marked. The guidance arms stay plain
/// content, because each one tells the agent how to ask again and succeed: a wrong path with
/// did-you-mean hints, a reasoning node that backs several files, an over-cap file that wants a
/// specific page. Those are answers; "the index has this file and the disk does not" is not.
pub struct SourceFileOut {
    pub text: String,
    pub file: Option<SourceBlob>,
    pub error: bool,
}

/// Document MIME by extension for source delivery. Unlike `read::mime_for` (image types only),
/// this covers the corpus's document formats; unknown → `application/octet-stream`.
fn source_mime(name: &str) -> &'static str {
    let ext = std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    match ext.as_str() {
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "doc" => "application/msword",
        "xls" => "application/vnd.ms-excel",
        "ppt" => "application/vnd.ms-powerpoint",
        "rtf" => "application/rtf",
        "md" => "text/markdown",
        "txt" => "text/plain",
        "csv" => "text/csv",
        "json" => "application/json",
        "html" | "htm" => "text/html",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "tif" | "tiff" => "image/tiff",
        _ => "application/octet-stream",
    }
}

/// Resolve a citation reference to its backing corpus file, for delivery to the client as a
/// cited source (not for reading its text — that is `read`).
///
/// `path` is a document path (as from search/grep) or a structural node id; a *reasoning* node id
/// is rejected — it backs evidence in possibly several documents, not one file. `n` is the cited
/// page (1-based, PDF), used for provenance and for the over-cap page slice.
///
/// Delivery: the whole file when it is `<= max_bytes`; otherwise, for a page-scoped PDF, the cited
/// page extracted as its own PDF (text preserved, no rasterization); otherwise a structured error
/// asking for a specific PDF page. `text` always states what was delivered so the model cites honestly.
pub fn get_source_file(
    idx: &DocIndex,
    graph: Option<&crate::graph::store::GraphStore>,
    path: &str,
    n: Option<u64>,
    max_bytes: u64,
    raw: bool,
) -> SourceFileOut {
    // Two shapes of no-file. `err` is guidance the agent can act on (see `SourceFileOut`);
    // `unavailable` is a file the index promises and the disk cannot produce, which is a tool
    // failure and must not read as a value.
    let err = |text: String| SourceFileOut {
        text,
        file: None,
        error: false,
    };
    let unavailable = |text: String| SourceFileOut {
        text,
        file: None,
        error: true,
    };

    // A reasoning node backs no single source file — steer to a document path/page instead.
    if let Some(g) = graph {
        if let Ok(Some(node)) = g.get_node(path) {
            if !crate::graph::STRUCTURAL_NODES.contains(&node.node_type.as_str()) {
                return err(format!(
                    "{path} is a reasoning node, not a source file — pass the document path (and page) from its `read` anchor instead"
                ));
            }
        }
    }

    // Resolve to a real indexed document, tolerant of a mangled path (same as `read`).
    let real = match idx.read_chunk_by_ord(path, 1) {
        Ok(Some(_)) => path.to_string(),
        _ => match idx.canonical_document_path(path) {
            Some(r) => r,
            None => return err(path_not_found(idx, path)),
        },
    };

    let doc_path = idx.doc_file(&real);
    let mut bytes = match std::fs::read(&doc_path) {
        Ok(b) => b,
        Err(e) => {
            return unavailable(format!(
                "source file for {real} is not readable on disk ({e}) — the index has it but the file may have moved"
            ))
        }
    };
    let mut name = real.rsplit(['\\', '/']).next().unwrap_or(&real).to_string();
    let ext = std::path::Path::new(&real)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let page_note = n.map(|p| format!(" (cited page {p})")).unwrap_or_default();

    // DOCX is delivered as PDF by default — many clients render .docx inconsistently. `raw`
    // opts out. A conversion error is non-fatal: fall back to the original bytes with a note.
    let mut convert_note: Option<String> = None;
    if ext == "docx" && !raw {
        match crate::convert::docx_pdf::docx_to_pdf(&bytes) {
            Ok(pdf) if (pdf.len() as u64) <= max_bytes => {
                let stem = name.strip_suffix(".docx").unwrap_or(&name).to_string();
                let pages = crate::convert::docx_pdf::pdf_page_count(&pdf)
                    .map(|p| format!("{p} pages"))
                    .unwrap_or_else(|| "the full document".to_string());
                convert_note = Some(format!(
                    "{real} was converted to PDF for delivery (source format renders inconsistently across clients). Returned: {stem}.pdf, {pages}. To get the untouched original file, call again with raw: true."
                ));
                bytes = pdf;
                name = format!("{stem}.pdf");
            }
            Ok(_) => {
                // The converted PDF is over the cap. Don't deliver an over-cap artifact; keep the
                // original .docx so the under-cap whole-file path can still deliver it (the file
                // was deliverable before this feature). raw: true always returns the original.
                convert_note = Some(format!(
                    "{real} converted to a PDF larger than the {max_bytes}-byte cap; delivering the original .docx instead. Pass raw: true to always get the original."
                ));
            }
            Err(e) => {
                convert_note = Some(format!(
                    "PDF conversion of {real} failed; returning the original .docx bytes unchanged. Reason: {e}."
                ));
            }
        }
    }
    let size = bytes.len() as u64;

    // Whole file when it fits. After a successful conversion `name` ends in .pdf, so
    // `source_mime` yields application/pdf; the delivered bytes are the generated PDF.
    if size <= max_bytes {
        return SourceFileOut {
            text: convert_note
                .unwrap_or_else(|| format!("delivered whole file: {real}{page_note}")),
            file: Some(SourceBlob {
                mime: source_mime(&name).to_string(),
                filename: name,
                bytes,
            }),
            error: false,
        };
    }

    // Over cap: a page-scoped PDF degrades to the cited page as its own PDF (text preserved).
    if ext == "pdf" {
        let Some(page) = n else {
            return err(format!(
                "{real} is {size} bytes, over the {max_bytes}-byte cap — pass the cited page `n` to deliver just that page as a PDF"
            ));
        };
        return match slice_pdf_page(&doc_path, page) {
            Ok(sliced) if (sliced.len() as u64) <= max_bytes => {
                let stem = name.strip_suffix(".pdf").unwrap_or(&name);
                SourceFileOut {
                    text: format!(
                        "delivered page {page} of {real} as a PDF (original {size} bytes exceeds the {max_bytes}-byte cap)"
                    ),
                    file: Some(SourceBlob {
                        filename: format!("{stem}-p{page}.pdf"),
                        mime: "application/pdf".to_string(),
                        bytes: sliced,
                    }),
                    error: false,
                }
            }
            Ok(sliced) => err(format!(
                "page {page} of {real} is still {} bytes, over the {max_bytes}-byte cap — cite a lighter page",
                sliced.len()
            )),
            // The file is a PDF the index has, and the page it cites will not come out of it:
            // unrenderable, same family as a missing file.
            Err(e) => unavailable(format!("could not extract page {page} of {real}: {e}")),
        };
    }

    err(format!(
        "{real} is {size} bytes, over the {max_bytes}-byte cap, and is not a PDF — cite a specific PDF page for a lighter extract"
    ))
}

/// Extract 1-based PDF page `page` into its own single-page PDF (bytes). Text and vector content
/// are preserved (no rasterization). Errors if the page is out of range or the PDF can't be edited.
fn slice_pdf_page(doc_path: &std::path::Path, page: u64) -> anyhow::Result<Vec<u8>> {
    let mut ed = pdf_oxide::editor::DocumentEditor::open(doc_path)
        .map_err(|e| anyhow::anyhow!("open PDF: {e}"))?;
    let count = ed.current_page_count();
    let idx0 = page.saturating_sub(1) as usize;
    if idx0 >= count {
        anyhow::bail!("page {page} out of range (document has {count} pages)");
    }
    ed.extract_pages_to_bytes(&[idx0])
        .map_err(|e| anyhow::anyhow!("extract page: {e}"))
}

/// Fuzzy read-only SQL query over the reasoning graph. Traces the call and delegates to
/// `crate::graph::query::run`, which handles empty queries (returns schema), fuzzy literal
/// resolution, and rendering.
pub fn sql(
    idx: &DocIndex,
    g: &crate::graph::store::GraphStore,
    sql: &str,
    trace: &TraceLog,
) -> String {
    let body = crate::graph::query::run(g, idx, sql);
    trace.log("sql", json!({"sql": sql}), json!({"result": body}));
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use crate::trace::TraceLog;
    use std::path::PathBuf;

    fn idx() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("MODULE.pdf"),
            "pdf".into(),
            "p.7".into(),
            "response timeout param equals 3000".into(),
        )])
        .unwrap();
        (d, i)
    }

    fn pdf_corpus() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        (d, i)
    }

    fn docx_corpus() -> (tempfile::TempDir, DocIndex) {
        let d = tempfile::tempdir().unwrap();
        let mut doc = rdocx::Document::new();
        doc.add_paragraph("Integration fixture paragraph one.");
        doc.add_paragraph("Integration fixture paragraph two.");
        let bytes = doc.to_bytes().unwrap();
        std::fs::write(d.path().join("report.docx"), &bytes).unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        (d, i)
    }

    #[test]
    fn get_source_file_converts_docx_to_pdf_by_default() {
        let (_d, i) = docx_corpus();
        let out = get_source_file(
            &i,
            None,
            "report.docx",
            None,
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.mime, "application/pdf");
        assert!(f.filename.ends_with(".pdf"));
        assert!(f.bytes.starts_with(b"%PDF"));
        assert!(out.text.contains("converted"));
        assert!(out.text.contains("raw: true"));
    }

    #[test]
    fn get_source_file_raw_returns_original_docx() {
        let (_d, i) = docx_corpus();
        let out = get_source_file(
            &i,
            None,
            "report.docx",
            None,
            DEFAULT_SOURCE_MAX_BYTES,
            true,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.filename, "report.docx");
        assert_eq!(
            f.mime,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        );
        assert!(out.text.contains("whole file"));
    }

    #[test]
    fn get_source_file_over_cap_conversion_falls_back_to_original_docx() {
        let (d, i) = docx_corpus();
        let docx = std::fs::read(d.path().join("report.docx")).unwrap();
        let pdf = crate::convert::docx_pdf::docx_to_pdf(&docx).unwrap();
        // Only meaningful when the converted PDF is heavier than the source docx.
        if pdf.len() as u64 > docx.len() as u64 {
            let max = docx.len() as u64; // PDF over cap, original docx fits (==)
            let out = get_source_file(&i, None, "report.docx", None, max, false);
            let f = out.file.expect("original docx delivered as fallback");
            assert_eq!(f.filename, "report.docx");
            assert_eq!(
                f.mime,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            );
            assert!(f.bytes.starts_with(b"PK"), "docx is a zip archive");
            assert!(out.text.contains("original .docx"));
        }
    }

    #[test]
    fn get_source_file_delivers_whole_pdf_under_cap() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        let f = out.file.expect("file delivered");
        assert_eq!(f.filename, "sample.pdf");
        assert_eq!(f.mime, "application/pdf");
        assert!(f.bytes.starts_with(b"%PDF"));
        assert!(out.text.contains("whole file"));
    }

    #[test]
    fn slice_pdf_page_yields_a_valid_pdf() {
        let d = tempfile::tempdir().unwrap();
        let pdf = d.path().join("sample.pdf");
        std::fs::write(&pdf, include_bytes!("../../tests/fixtures/sample.pdf")).unwrap();
        // The core runtime check: pdf_oxide extracts page 1 into its own real PDF (text preserved).
        let bytes = slice_pdf_page(&pdf, 1).expect("extract page 1");
        assert!(bytes.starts_with(b"%PDF"));
        assert!(bytes.len() > 100);
        // Out-of-range page is an error, not a panic.
        assert!(slice_pdf_page(&pdf, 9999).is_err());
    }

    #[test]
    fn get_source_file_over_cap_pdf_delivers_page_slice() {
        let (d, i) = pdf_corpus();
        let pdf = d.path().join("sample.pdf");
        let whole = std::fs::read(&pdf).unwrap().len() as u64;
        let slice_len = slice_pdf_page(&pdf, 1).unwrap().len() as u64;
        // Only assert the slice-delivery branch when the fixture allows it (a single page smaller
        // than the whole file); the slicer itself is covered above regardless.
        if slice_len < whole {
            let out = get_source_file(&i, None, "sample.pdf", Some(1), slice_len, false);
            let f = out.file.expect("page slice delivered");
            assert_eq!(f.mime, "application/pdf");
            assert!(f.filename.ends_with("-p1.pdf"));
            assert!(f.bytes.starts_with(b"%PDF"));
            assert!(out.text.contains("page 1"));
        }
    }

    #[test]
    fn get_source_file_cap_below_page_size_errs_not_panics() {
        let (_d, i) = pdf_corpus();
        // A cap smaller than even one extracted page → structured error, no file (never a panic).
        let out = get_source_file(&i, None, "sample.pdf", Some(1), 10, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("cap"));
    }

    #[test]
    fn get_source_file_over_cap_pdf_without_page_asks_for_one() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(&i, None, "sample.pdf", None, 10, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("cited page"));
    }

    #[test]
    fn get_source_file_over_cap_non_pdf_errs() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("notes.md"),
            "# Title\n\nplenty of text here\n",
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let out = get_source_file(&i, None, "notes.md", Some(1), 4, false);
        assert!(out.file.is_none());
        assert!(out.text.contains("not a PDF"));
    }

    #[test]
    fn get_source_file_unknown_path_errs() {
        let (_d, i) = pdf_corpus();
        let out = get_source_file(
            &i,
            None,
            "nope.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(out.file.is_none());
        assert!(out.text.contains("no document indexed"));
    }

    #[test]
    fn read_page_image_returns_pdf_page_jpeg_without_chunk_body() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(out.text, "page_image sample.pdf#1");
        assert!(!out.text.contains("glossa sample"));
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].mime, "image/jpeg");
        assert!(out.images[0].bytes.starts_with(b"\xff\xd8"));
        assert!(!out.error, "a rendered page is not a failure");
    }

    /// A file-backed failure must not come back looking like a value: the agent cannot tell a
    /// failure note from an answer, and a weak reader relays it as one.
    #[test]
    fn read_page_image_render_failure_is_a_tool_error_that_still_carries_the_chunk_text() {
        let (d, i) = pdf_corpus();
        // The index keeps the chunk text; the file the renderer needs is gone.
        std::fs::remove_file(d.path().join("sample.pdf")).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert!(
            out.error,
            "an unrenderable page is a tool error: {}",
            out.text
        );
        assert!(out.images.is_empty());
        assert!(
            out.text
                .starts_with("page_image: failed to render sample.pdf#1"),
            "{}",
            out.text
        );
        // Error WITH text: the body came from the index, not the missing file, so there is no
        // reason to drop what the agent asked to read.
        assert!(out.text.contains("glossa sample"), "{}", out.text);
    }

    /// The ledger's case: the index promises a file the disk cannot produce. That is a failure,
    /// not a one-line value for the reader to cite.
    #[test]
    fn get_source_file_unreachable_target_is_a_tool_error() {
        let (d, i) = pdf_corpus();
        std::fs::remove_file(d.path().join("sample.pdf")).unwrap();

        let out = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );

        assert!(out.file.is_none());
        assert!(out.error, "an unreachable source file is a tool error");
        assert!(out.text.contains("not readable on disk"), "{}", out.text);
    }

    /// An index read that failed is broken, not a value — the same classification the file-backed
    /// failures get. `evidence_error` is the node-evidence site (`gather_mentions` returning Err);
    /// `tool_failure` is the classifier the two in-line index arms of `read` return through (a
    /// range lookup and a chunk read that came back Err), neither of which can be staged portably
    /// without corrupting a live tantivy index.
    #[test]
    fn an_index_read_failure_is_a_tool_error_not_an_answer() {
        let out = evidence_error(anyhow::anyhow!("searcher unavailable"));
        assert!(out.error, "{}", out.text);
        assert_eq!(out.text, "read error: searcher unavailable");
        assert!(out.images.is_empty());

        let out = tool_failure("no chunk #3 in a.pdf (range lookup failed: io)".into());
        assert!(out.error, "{}", out.text);
        assert_eq!(out.text, "no chunk #3 in a.pdf (range lookup failed: io)");
    }

    /// The tolerant arms are NOT failures: an out-of-range ordinal clamps and a mangled path gets
    /// did-you-mean hints, both deliberately recoverable in-band. Erroring there is what makes a
    /// small model loop, so the new flag must not leak onto them.
    #[test]
    fn the_tolerant_read_arms_stay_content_not_errors() {
        let (d, i) = pdf_corpus();
        let t = TraceLog::disabled();

        let clamped = read(d.path(), &i, None, "sample.pdf", 99, false, &t);
        assert!(clamped.text.contains("out of range"), "{}", clamped.text);
        assert!(!clamped.error, "a clamp is a value, not a failure");

        let unknown = read(d.path(), &i, None, "nope.pdf", 1, false, &t);
        assert!(
            unknown.text.contains("no document indexed"),
            "{}",
            unknown.text
        );
        assert!(!unknown.error, "a wrong path is guidance, not a failure");
    }

    /// A store failure in `search`, `grep` or `glob` reports a tool error, not content — the same
    /// classification `read` and `get_source_file` got, drawn by the same `tool_failure`.
    ///
    /// Staging a real tantivy `Err` means corrupting a live index, which is not portable across CI
    /// runners, so the three sites are covered by construction: each `Err` arm is the single
    /// expression `tool_failure(format!("<tool> error: {e}"))`, and this pins what that produces —
    /// the message unchanged, the flag set. `text_result` in `src/mcp.rs` turns that flag into
    /// `isError`, pinned there by `a_failed_text_tool_maps_to_is_error`.
    #[test]
    fn a_failed_search_grep_or_glob_is_a_tool_error_not_an_answer() {
        for text in [
            "search error: index closed",
            "grep error: chunk walk failed",
            "glob error: chunk walk failed",
        ] {
            let out = tool_failure(text.to_string());
            assert!(out.error, "{}", out.text);
            assert_eq!(out.text, text);
            assert!(out.images.is_empty());
        }
    }

    /// Zero results is an ANSWER: the agent asked whether the corpus holds something and learned
    /// that it does not. The regression guard for the line above — the `isError` flag must not
    /// leak from the broken arms onto the empty ones.
    #[test]
    fn an_empty_search_grep_or_glob_result_is_content_not_an_error() {
        let (d, i) = idx();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no [rerank] -> plain BM25

        let (out, hits) = search(&i, gd.path(), "nonexistentzzz", 10, None, None, &t, None);
        assert!(hits.is_empty());
        assert!(!out.error, "zero hits is an answer: {}", out.text);
        // BEHAVIOUR CHANGE: the hit list (or this "(no results)" sentinel) is now followed by the
        // match profile — see `DocIndex::match_profile` — so this is no longer exact-equal text.
        assert!(out.text.starts_with("(no results)"), "{}", out.text);
        assert!(
            out.text.contains("nonexistentzzz=0 (not in corpus)"),
            "zero-frequency term must be unmistakable: {}",
            out.text
        );

        let out = grep(d.path(), &i, "nomatchzzz", &GrepOpts::default(), &t);
        assert!(!out.error, "zero matches is an answer: {}", out.text);
        assert!(out.text.starts_with("(no matches)"), "{}", out.text);

        let out = glob(&i, "*nomatchzzz*", &t);
        assert!(!out.error, "an empty mask is an answer: {}", out.text);
        assert!(out.text.starts_with("(no documents match"), "{}", out.text);
    }

    /// A pattern the engines refuse is a REJECTED QUERY, not a broken store: the reply names what
    /// to change about the next call (`fixed:true`, the glob syntax), so it stays content.
    /// Erroring on a fixable pattern is what makes a small model loop instead of rewriting it.
    ///
    /// Both arms used to be flattened together with the real store failures — `grep` returned one
    /// `Err` for a bad regex and for an index that would not walk, and `glob_docs` likewise — so
    /// this is what the `query_compiles`/`compile_glob` probes buy.
    #[test]
    fn a_rejected_grep_or_glob_pattern_stays_content_not_an_error() {
        let (d, i) = idx();
        let t = TraceLog::disabled();

        // An unbalanced group: no `fixed` flag, so it goes to the regex engine as written.
        let out = grep(d.path(), &i, "(", &GrepOpts::default(), &t);
        assert!(!out.error, "a rewritable pattern is guidance: {}", out.text);
        assert!(out.text.contains("fixed:true"), "{}", out.text);

        // An unclosed character class: globset refuses it.
        let out = glob(&i, "a[", &t);
        assert!(!out.error, "a rewritable glob is guidance: {}", out.text);
        assert!(out.text.contains("glob syntax"), "{}", out.text);
    }

    /// The guidance arms stay successful content: each one tells the agent how to ask again.
    #[test]
    fn get_source_file_guidance_arms_are_content_not_errors() {
        let (_d, i) = pdf_corpus();

        // Wrong path: did-you-mean hints, actionable.
        let unknown = get_source_file(
            &i,
            None,
            "nope.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(!unknown.error, "{}", unknown.text);

        // Over the cap with no page: asks for a page.
        let over = get_source_file(&i, None, "sample.pdf", None, 10, false);
        assert!(!over.error, "{}", over.text);

        // Delivered file: plainly not an error.
        let ok = get_source_file(
            &i,
            None,
            "sample.pdf",
            Some(1),
            DEFAULT_SOURCE_MAX_BYTES,
            false,
        );
        assert!(ok.file.is_some());
        assert!(!ok.error);
    }

    #[test]
    fn grep_trace_logs_distinct_paths() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("doc_a.md"), b"# A\nalpha beta calibration\n").unwrap();
        std::fs::write(d.path().join("doc_b.md"), b"# B\ngamma delta\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let tlog = TraceLog::to_dir(d.path());
        let _ = grep(d.path(), &i, "calibration", &GrepOpts::default(), &tlog);
        let tdir = d.path().join(".glossa").join("traces");
        let file = std::fs::read_dir(&tdir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let body = std::fs::read_to_string(file).unwrap();
        let entry = body
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .find(|v| v["tool"] == "grep")
            .unwrap();
        let paths: Vec<String> = entry["result"]["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_string())
            .collect();
        assert!(paths.contains(&"doc_a.md".to_string()));
        assert!(!paths.contains(&"doc_b.md".to_string()));
    }

    #[test]
    fn grep_no_match_steers_to_a_simpler_pattern() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("doc.md"), b"# Doc\nthe quick brown fox\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        // An over-built regex (the 4b's failure mode) matches nothing — the return must coach it
        // back to a simple literal instead of a bare "(no matches)". The pattern carries no
        // `.`+quantifier on purpose: that is the OTHER branch, pinned by the test below.
        let out = grep(
            d.path(),
            &i,
            "purple|elephant|rhinoceros",
            &GrepOpts::default(),
            &TraceLog::disabled(),
        )
        .text;
        assert!(out.contains("no matches"), "still reports the miss: {out}");
        assert!(
            out.contains("distinctive"),
            "coaches toward fewer words: {out}"
        );
        assert!(
            !out.contains("multiline"),
            "a pattern that does not span lines must not be blamed on multiline: {out}"
        );
        // This pattern HAS regex syntax, so the literal advice must be the warning, not the offer.
        assert!(
            out.contains("Do NOT add fixed:true"),
            "a regex pattern must be warned off fixed:true: {out}"
        );

        // A pattern with no regex syntax is the case where `fixed:true` genuinely helps, so there
        // the advice is offered. Pinned separately because an unconditional offer is a trap: a 4b
        // reader took it for an alternation and produced `R750|Dell|PowerEdge` with fixed:true, a
        // pattern that can never match.
        let literal = grep(
            d.path(),
            &i,
            "rhinoceros",
            &GrepOpts::default(),
            &TraceLog::disabled(),
        )
        .text;
        assert!(
            literal.contains("If you meant your text literally, set fixed:true"),
            "a literal pattern keeps the offer: {literal}"
        );
        assert!(
            !literal.contains("Do NOT add"),
            "and is not warned off it: {literal}"
        );
    }

    /// A page with no text layer serves its document's OCR note instead, when one exists. Without
    /// this the reader sees only "no extractable text" and has to invent the idea of looking for a
    /// note — the text is right there in the notebook, addressed `<doc>/ocr.md`.
    #[cfg(feature = "notebook")]
    #[test]
    fn read_empty_page_serves_the_ocr_text_layer_when_there_is_one() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("scan.pdf"),
            "pdf".into(),
            "p.1".into(),
            String::new(), // a scanned page: addressable, no text layer
        )])
        .unwrap();
        let t = TraceLog::disabled();

        // No note yet: the body says what it is, and promises nothing that does not exist.
        let before = read(d.path(), &i, None, "scan.pdf", 1, false, &t).text;
        assert!(
            before.contains(NO_TEXT_FRAGMENT),
            "empty page still says so: {before}"
        );
        assert!(
            !before.contains("ocr.md"),
            "nothing to point at, so nothing is offered: {before}"
        );

        crate::notebook::note(d.path(), &i, "scan.pdf", "ocr.md", "recognised text", false);
        let after = read(d.path(), &i, None, "scan.pdf", 1, false, &t).text;
        assert!(
            after.contains("recognised text"),
            "serves the text layer instead of the emptiness: {after}"
        );
        assert!(
            after.contains("scan.pdf/ocr.md"),
            "names where it came from: {after}"
        );
        assert!(
            after.contains("WHOLE document"),
            "and says the text is not this page's: {after}"
        );
    }

    /// The substitution is a window, not the note: an OCR layer is the whole document in one piece,
    /// so a one-page read must not answer with an entire volume.
    #[cfg(feature = "notebook")]
    #[test]
    fn read_caps_the_ocr_substitution_and_says_where_the_rest_is() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("big.pdf"),
            "pdf".into(),
            "p.1".into(),
            String::new(),
        )])
        .unwrap();
        // A filler letter that appears nowhere in the substitution's own labels, so counting it
        // measures the cap and nothing else.
        let long = "z".repeat(OCR_SUBSTITUTE_MAX + 500);
        crate::notebook::note(d.path(), &i, "big.pdf", "ocr.md", &long, false);
        let out = read(
            d.path(),
            &i,
            None,
            "big.pdf",
            1,
            false,
            &TraceLog::disabled(),
        )
        .text;
        assert!(out.contains("truncated"), "says it is cut");
        assert!(
            out.matches('z').count() == OCR_SUBSTITUTE_MAX,
            "and cuts at the cap, not before or after"
        );
        assert!(
            out.contains("big.pdf/ocr.md"),
            "pointing at the note for the rest"
        );
    }

    /// A `.`-spanning pattern that misses because `multiline` is off must be told THAT, and the
    /// advice must be true: the same pattern with `multiline:true` has to find the thing. The old
    /// single nudge said "drop the `.*`" — the one change that cannot fix this miss.
    #[test]
    fn grep_no_match_on_a_spanning_pattern_names_multiline_and_the_advice_works() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("doc.md"),
            b"# Doc\nthe quick brown fox\njumps over the elephant\n",
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let miss = grep(
            d.path(),
            &i,
            "quick.*elephant",
            &GrepOpts::default(),
            &TraceLog::disabled(),
        )
        .text;
        assert!(
            miss.contains("no matches"),
            "still reports the miss: {miss}"
        );
        assert!(
            miss.contains("multiline:true"),
            "names the real cause: {miss}"
        );

        let hit = grep(
            d.path(),
            &i,
            "quick.*elephant",
            &GrepOpts {
                multiline: true,
                ..GrepOpts::default()
            },
            &TraceLog::disabled(),
        )
        .text;
        assert!(
            !hit.contains("no matches"),
            "the advice the miss gave must actually work: {hit}"
        );
    }

    #[test]
    fn read_page_image_clamps_out_of_range_ord_to_last_page() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("sample.pdf"),
            include_bytes!("../../tests/fixtures/sample.pdf"),
        )
        .unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.pdf",
            99,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(out.text, "page_image sample.pdf#1");
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].mime, "image/jpeg");
    }

    /// An out-of-range ord is clamped on purpose (erroring makes a small model loop), but the
    /// substitution must be NAMED, not merely implied by the header. A caller validating a
    /// `path#N` locator by "did the read succeed?" otherwise gets a false confirmation and treats
    /// a bogus reference as real.
    #[test]
    fn read_names_the_clamp_when_the_ord_was_out_of_range() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("one.md"), b"# Only\nsingle chunk body\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "one.md",
            99,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            out.text.contains("#99 is out of range"),
            "the clamp must be stated, not inferred: {}",
            out.text
        );
        assert!(
            out.text.contains("showing #1 instead"),
            "and it must say what was served instead: {}",
            out.text
        );
        assert!(out.text.contains("── one.md#1 ──"), "{}", out.text);

        // An in-range read stays byte-identical to before — no note, nothing prepended.
        let ok = read(
            d.path(),
            &i,
            None,
            "one.md",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            ok.text.starts_with("── one.md#1 ──"),
            "a valid read must not gain a note: {}",
            ok.text
        );
    }

    /// A non-PDF chunk has no page image to give: the tool does not apply. That stays plain
    /// content — turning it into a failure would be the same defect wearing the other hat.
    #[test]
    fn read_page_image_on_a_non_pdf_is_not_applicable_not_an_error() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("sample.md"), b"# Sample\nglossa sample\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();

        let out = read(
            d.path(),
            &i,
            None,
            "sample.md",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(
            out.text,
            "page_image is only supported for PDF (got sample.md)"
        );
        assert!(out.images.is_empty());
        assert!(!out.error, "not applicable is not a failure");
    }

    #[test]
    fn read_empty_pdf_page_returns_success_with_label() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.1".into(),
                "alpha".into(),
            ),
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.2".into(),
                String::new(),
            ),
            Chunk::labelled(
                PathBuf::from("d.pdf"),
                "pdf".into(),
                "p.3".into(),
                "charlie".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "d.pdf", 2, false, &t);
        assert!(!out.text.contains("no chunk"), "must succeed: {}", out.text);
        assert!(out.text.contains("(page #2"), "blank label: {}", out.text);
        assert!(
            out.text.contains("prev d.pdf#1") && out.text.contains("next d.pdf#3"),
            "footer: {}",
            out.text
        );
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn read_serves_notebook_file_by_doc_scoped_path() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        // The notebook resolves a note's doc-scoped path against an INDEXED document (same
        // validation `note`/`ls` use), so register the doc before writing a note under it.
        let doc = "some_std.docx";
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from(doc),
            "docx".into(),
            "p.1".into(),
            "placeholder".into(),
        )])
        .unwrap();
        // create a notebook file under the doc's mirror
        crate::notebook::note(dir.path(), &idx, doc, "sizes.csp", "D\n50\n63\n", false);
        let out = read(
            dir.path(),
            &idx,
            None,
            "some_std.docx/sizes.csp",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            out.text.contains("50") && out.text.contains("63"),
            "got: {}",
            out.text
        );
        // a non-notebook, non-corpus path still errors as before
        let miss = read(
            dir.path(),
            &idx,
            None,
            "no/such/thing",
            1,
            false,
            &TraceLog::disabled(),
        );
        assert!(
            miss.text.contains("no document indexed") || miss.text.contains("not found"),
            "got: {}",
            miss.text
        );
    }

    fn prov() -> Provenance {
        Provenance {
            source_path: "d.pdf".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.8,
            created_at: 1,
        }
    }
    fn node(id: &str, ty: &str, label: &str) -> Node {
        Node {
            id: id.into(),
            node_type: ty.into(),
            label: label.into(),
            aliases: Vec::new(),
            prov: prov(),
        }
    }
    fn edge(from: &str, rel: &str, to: &str) -> Edge {
        Edge {
            from: from.into(),
            to: to.into(),
            edge_type: rel.into(),
            prov: prov(),
        }
    }
    /// A graph with one full causal spine (Symptom→Cause→Resolution) plus two SIMILAR tasks
    /// hanging off the Symptom (the generalization layer).
    fn reasoning_graph() -> (tempfile::TempDir, GraphStore) {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        for n in [
            node("sym:loss", "Symptom", "Bus link dropout"),
            node("cau:tsdr", "Cause", "Low respTimeout"),
            node("res:set", "Resolution", "Change respTimeout to 3000"),
            node("tsk:upd", "Task", "Update module firmware"),
            node("tsk:prog", "Task", "Program the controller"),
        ] {
            g.put_node(&n).unwrap();
        }
        for e in [
            edge("sym:loss", "CAUSED_BY", "cau:tsdr"),
            edge("cau:tsdr", "RESOLVED_BY", "res:set"),
            edge("sym:loss", "SIMILAR", "tsk:upd"),
            edge("sym:loss", "SIMILAR", "tsk:prog"),
        ] {
            g.put_edge(&e).unwrap();
        }
        (d, g)
    }
    fn spine_spec() -> ChainSpec {
        ChainSpec {
            spine_rels: vec!["CAUSED_BY".into(), "RESOLVED_BY".into()],
        }
    }

    #[test]
    fn glossary_as_of_omits_node_outside_validity_window() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        // sym:loss is authored as valid only 2020-01-01 .. 2023-12-31.
        g.upsert_validity(
            "sym:loss",
            &crate::graph::store::NodeValidity {
                valid_from: Some(crate::graph::temporal::normalize_from("2020-01-01").unwrap()),
                valid_to: Some(crate::graph::temporal::normalize_to("2023-12-31").unwrap()),
                valid_from_raw: Some("2020-01-01".into()),
                valid_to_raw: Some("2023-12-31".into()),
            },
        )
        .unwrap();
        let t = TraceLog::disabled();
        // No as_of: node is visible as usual.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        assert!(out.contains("[Symptom]"), "{out}");
        // as_of after the validity window: the node is filtered out entirely.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            Some("2024-01-01"),
            None,
            None,
        );
        assert_eq!(out, "(no matches)", "{out}");
        // as_of inside the window: still visible.
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            Some("2022-06-01"),
            None,
            None,
        );
        assert!(out.contains("[Symptom]"), "{out}");
    }

    #[test]
    fn read_of_node_shows_validity_and_status() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        g.upsert_validity(
            "sym:loss",
            &crate::graph::store::NodeValidity {
                valid_from: Some(crate::graph::temporal::normalize_from("2020-01-01").unwrap()),
                valid_to: Some(crate::graph::temporal::normalize_to("2023-12-31").unwrap()),
                valid_from_raw: Some("2020-01-01".into()),
                valid_to_raw: Some("2023-12-31".into()),
            },
        )
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(_d.path(), &i, Some(&g), "sym:loss", 1, false, &t);
        assert!(
            out.text.contains("valid:  2020-01-01 .. 2023-12-31"),
            "{}",
            out.text
        );
        // "now" (real system time) is long past the 2023-12-31 valid_to.
        assert!(out.text.contains("status: expired"), "{}", out.text);
    }

    #[test]
    fn read_of_node_without_validity_row_omits_status() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = read(_d.path(), &i, Some(&g), "sym:loss", 1, false, &t);
        assert!(!out.text.contains("valid:"), "{}", out.text);
        assert!(!out.text.contains("status:"), "{}", out.text);
    }

    #[test]
    fn resolve_node_handle_exact_and_unique_suffix() {
        let (_gd, g) = reasoning_graph();
        // exact id
        let exact = resolve_node_handle(&g, "res:set").expect("exact id resolves");
        assert_eq!(exact.id, "res:set");
        // bare suffix with the "<abbrev>:" prefix dropped, unambiguous
        let by_suffix = resolve_node_handle(&g, "set").expect("unique suffix resolves");
        assert_eq!(by_suffix.id, "res:set");
    }

    #[test]
    fn resolve_node_handle_ambiguous_suffix_is_none() {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&node("res:dup", "Resolution", "A resolution"))
            .unwrap();
        g.put_node(&node("sym:dup", "Symptom", "A symptom"))
            .unwrap();
        assert!(resolve_node_handle(&g, "dup").is_none());
    }

    #[test]
    fn resolve_node_handle_no_match_and_empty_are_none() {
        let (_gd, g) = reasoning_graph();
        assert!(resolve_node_handle(&g, "nope").is_none());
        assert!(resolve_node_handle(&g, "").is_none());
    }

    #[test]
    fn read_resolves_node_handle_appended_to_path() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let direct = read(_d.path(), &i, Some(&g), "res:set", 1, false, &t);
        assert!(direct.text.contains("res:set"), "{}", direct.text);
        let via_handle = read(
            _d.path(),
            &i,
            Some(&g),
            "whatever.pdf#res:set",
            1,
            false,
            &t,
        );
        assert!(
            via_handle.text.contains("res:set") && via_handle.text.contains("Change respTimeout"),
            "{}",
            via_handle.text
        );
        // the #handle route and the direct node id route land on the exact same render
        assert_eq!(direct.text, via_handle.text);
    }

    #[test]
    fn read_leaves_numeric_page_suffix_to_document() {
        let (_d, i) = idx();
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        // A node whose id ends in a digit-only tail: a bare "#3" WOULD suffix-match ":3" if the
        // numeric guard were absent, so this fixture makes the guard load-bearing (the test would
        // fail if the guard were deleted, instead of passing vacuously).
        g.put_node(&node("res:3", "Resolution", "Numeric tail node"))
            .unwrap();
        let t = TraceLog::disabled();
        // whatever.pdf doesn't exist in this corpus — a numeric #3 must be treated as a page
        // anchor on the (missing) document, never hijacked into the res:3 node render.
        let out = read(_d.path(), &i, Some(&g), "whatever.pdf#3", 1, false, &t);
        assert!(
            !out.text.contains("Numeric tail node"),
            "numeric #n must not hijack a node: {}",
            out.text
        );
        // The SAME node is reachable by its non-numeric handle — proving the miss above is the
        // numeric guard, not a resolution failure.
        let via_handle = read(_d.path(), &i, Some(&g), "whatever.pdf#res:3", 1, false, &t);
        assert!(
            via_handle.text.contains("Numeric tail node"),
            "a non-numeric handle to the same node must resolve: {}",
            via_handle.text
        );
    }

    #[test]
    fn read_does_not_hijack_structural_node_suffix() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        g.put_node(&node("term:foo", "Term", "Some term")).unwrap();
        let t = TraceLog::disabled();
        let out = read(
            _d.path(),
            &i,
            Some(&g),
            "whatever.pdf#term:foo",
            1,
            false,
            &t,
        );
        assert!(
            !out.text.contains("Some term"),
            "a structural node (Term) must not be hijacked via #handle: {}",
            out.text
        );
    }

    #[test]
    fn glossary_renders_full_chain_in_one_call() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = glossary(
            &i,
            &g,
            "Bus link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        // entry node + the whole chain to the resolution, surfaced by a SINGLE call
        assert!(
            out.contains("[Symptom]") && out.contains("Bus link dropout"),
            "{out}"
        );
        assert!(
            out.contains("→ CAUSED_BY")
                && out.contains("[Cause]")
                && out.contains("Low respTimeout"),
            "{out}"
        );
        assert!(
            out.contains("→ RESOLVED_BY")
                && out.contains("[Resolution]")
                && out.contains("Change respTimeout"),
            "{out}"
        );
        // SIMILAR is no longer part of glossary — it moved to related
        assert!(
            !out.contains("SIMILAR"),
            "glossary must not show SIMILAR: {out}"
        );
    }

    #[test]
    fn glossary_chain_is_ontology_driven() {
        // No spine relations configured → glossary shows only the node head, no chain.
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let empty = ChainSpec {
            spine_rels: Vec::new(),
        };
        let out = glossary(&i, &g, "Bus link dropout", &empty, &t, None, None, None);
        assert!(out.contains("[Symptom]"), "{out}");
        assert!(
            !out.contains("CAUSED_BY") && !out.contains("RESOLVED_BY"),
            "no spines → no chain: {out}"
        );
    }

    #[test]
    fn glossary_marks_stale_source() {
        // A grounded node whose stored file_sig no longer matches its source file (drifted
        // AFTER grounding) → glossary flags it inline with "⚠ stale". A node grounded against a
        // source that hasn't changed → no marker, even when the same StaleChecker is used.
        let (_d, i) = idx();
        let root = tempfile::tempdir().unwrap();
        let drifted_path = root.path().join("drifted.md");
        let fresh_path = root.path().join("fresh.md");
        std::fs::write(&drifted_path, b"v1").unwrap();
        std::fs::write(&fresh_path, b"unchanged").unwrap();
        let drifted_sig = crate::index::store::file_sig(&drifted_path).unwrap();
        let fresh_sig = crate::index::store::file_sig(&fresh_path).unwrap();

        let g = GraphStore::open(root.path()).unwrap();
        let mk_prov = |source_path: &str, sig| Provenance {
            source_path: source_path.into(),
            range: None,
            file_sig: Some(sig),
            origin: "agent".into(),
            confidence: 0.8,
            created_at: 1,
        };
        g.put_node(&Node {
            id: "sym:drift".into(),
            node_type: "Symptom".into(),
            label: "Drifted symptom".into(),
            aliases: Vec::new(),
            prov: mk_prov("drifted.md", drifted_sig),
        })
        .unwrap();
        g.put_node(&Node {
            id: "sym:fresh".into(),
            node_type: "Symptom".into(),
            label: "Fresh symptom".into(),
            aliases: Vec::new(),
            prov: mk_prov("fresh.md", fresh_sig),
        })
        .unwrap();

        // Drift drifted.md AFTER grounding; fresh.md is left untouched.
        std::fs::write(&drifted_path, b"v2-longer-content").unwrap();

        let t = TraceLog::disabled();
        let stale = StaleChecker::new(vec![crate::root::Root {
            label: String::new(),
            path: root.path().to_path_buf(),
        }]);

        let out = glossary(
            &i,
            &g,
            "Drifted symptom",
            &ChainSpec::default(),
            &t,
            None,
            Some(&stale),
            None,
        );
        assert!(out.contains("⚠ stale"), "expected stale marker: {out}");

        let out = glossary(
            &i,
            &g,
            "Fresh symptom",
            &ChainSpec::default(),
            &t,
            None,
            Some(&stale),
            None,
        );
        assert!(!out.contains("⚠ stale"), "unexpected stale marker: {out}");

        // No checker at all (as production callers that lack a root may pass) → no marker either.
        let out = glossary(
            &i,
            &g,
            "Drifted symptom",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            !out.contains("⚠ stale"),
            "stale check must be opt-in: {out}"
        );
    }

    #[test]
    fn related_shows_similar_generalization_for_a_node_id() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        assert!(
            out.contains("SIMILAR")
                && out.contains("Update module firmware")
                && out.contains("Program the controller"),
            "{out}"
        );
        // it must NOT walk the causal spine — that is glossary's job
        assert!(
            !out.contains("CAUSED_BY") && !out.contains("[Resolution]"),
            "related is generalization only: {out}"
        );
    }

    const REASONING_ONT: &str = r#"
[entities.Symptom]
props = ["name"]
[entities.Cause]
props = ["name"]
[entities.Resolution]
props = ["name"]
[entities.Section]
props = ["name"]
[relations.CAUSED_BY]
from = ["Symptom"]
to = ["Cause"]
[relations.RESOLVED_BY]
from = ["Cause", "Symptom"]
to = ["Resolution"]
[relations.MENTIONS]
from = ["Symptom"]
to = ["Section"]
[validation]
strict = false
[reasoning]
spines = [{ anchor = "Symptom", relations = ["CAUSED_BY", "RESOLVED_BY"] }]
closure = [["CAUSED_BY", "RESOLVED_BY", "RESOLVED_BY"]]
"#;

    fn two_component_reasoning_graph() -> (tempfile::TempDir, GraphStore) {
        let d = tempfile::tempdir().unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        let ont = Ontology::parse(REASONING_ONT).unwrap();
        let nodes = [
            node("sym:a", "Symptom", "Bus link dropout"),
            node("cau:a", "Cause", "Low respTimeout"),
            node("res:a", "Resolution", "Raise respTimeout"),
            node("sym:b", "Symptom", "Modbus poll timeout"),
            node("cau:b", "Cause", "Wrong baud"),
            node("res:b", "Resolution", "Change port speed"),
        ];
        let edges = [
            edge("sym:a", "CAUSED_BY", "cau:a"),
            edge("cau:a", "RESOLVED_BY", "res:a"),
            edge("sym:b", "CAUSED_BY", "cau:b"),
            edge("cau:b", "RESOLVED_BY", "res:b"),
        ];
        g.upsert(&ont, &nodes, &edges).unwrap();
        let opts = crate::graph::generalize::apply::Opts::from_ontology(&ont, 100);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();
        (d, g)
    }

    #[test]
    fn related_shows_community_siblings_after_generalize() {
        let (_d, i) = idx();
        let (_gd, g) = two_component_reasoning_graph();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:a"), None, None, &t, None, None, None);
        assert!(
            out.contains("COMMUNITY"),
            "expected community siblings: {out}"
        );
        assert!(
            out.contains("cau:a") || out.contains("res:a"),
            "same-component siblings: {out}"
        );
        assert!(
            !out.contains("sym:b") && !out.contains("cau:b") && !out.contains("res:b"),
            "other component excluded: {out}"
        );
        assert!(!out.contains("sym:a  [Symptom]"), "self excluded: {out}");
    }

    #[test]
    fn related_dedups_similar_from_community_section() {
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        let ont = Ontology::parse(REASONING_ONT).unwrap();
        let opts = crate::graph::generalize::apply::Opts::from_ontology(&ont, 100);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        assert!(
            out.contains("SIMILAR") && out.contains("Update module firmware"),
            "{out}"
        );
        let community_lines: Vec<_> = out.lines().filter(|l| l.starts_with("COMMUNITY")).collect();
        assert!(
            !community_lines
                .iter()
                .any(|l| l.contains("Update module firmware")
                    || l.contains("Program the controller")),
            "SIMILAR nodes must not repeat in COMMUNITY: {out}",
        );
    }

    #[test]
    fn related_community_sorted_by_pagerank() {
        use crate::graph::store::NodeMeta;
        let (_d, i) = idx();
        let (_gd, g) = reasoning_graph();
        g.replace_node_meta(&[
            (
                "sym:loss".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.9),
                    degree: Some(3),
                },
            ),
            (
                "cau:tsdr".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.2),
                    degree: Some(1),
                },
            ),
            (
                "res:set".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.7),
                    degree: Some(2),
                },
            ),
            (
                "tsk:upd".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.5),
                    degree: Some(1),
                },
            ),
            (
                "tsk:prog".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.1),
                    degree: Some(1),
                },
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = related(&i, &g, Some("sym:loss"), None, None, &t, None, None, None);
        let community_lines: Vec<_> = out.lines().filter(|l| l.starts_with("COMMUNITY")).collect();
        assert_eq!(
            community_lines.len(),
            2,
            "limit excludes SIMILAR dupes, top-2 by pr after SIMILAR taken: {out}"
        );
        assert!(
            community_lines[0].contains("res:set"),
            "highest pr sibling first: {out}"
        );
        assert!(
            community_lines[1].contains("cau:tsdr"),
            "second by pr: {out}"
        );
    }

    #[test]
    fn neighbors_lists_typed_edges_with_direction_and_filter() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        for id in ["a", "b", "c"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        g.put_edge(&edge("a", "REFERENCES", "b")).unwrap();
        g.put_edge(&edge("c", "CONSTRAINED_BY", "a")).unwrap();

        let both = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(both.contains("REFERENCES") && both.contains("->"));
        assert!(both.contains("CONSTRAINED_BY") && both.contains("<-"));

        let out = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "out",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(out.contains("REFERENCES") && !out.contains("CONSTRAINED_BY"));

        let filtered = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            Some(&["CONSTRAINED_BY".to_string()]),
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert!(filtered.contains("CONSTRAINED_BY") && !filtered.contains("REFERENCES"));

        let empty = neighbors(
            &idx,
            &g,
            Some("b"),
            None,
            None,
            Some(&["NOPE".to_string()]),
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(empty, "(no structural edges)");
    }

    #[test]
    fn neighbors_both_dedups_self_loop() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("a", "Entity", "a")).unwrap();
        // A self-loop is both an outgoing and an incoming edge of `a`.
        g.put_edge(&edge("a", "LINKS", "a")).unwrap();

        // `both` must not print the self-loop twice.
        let both = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "both",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(
            both.matches("LINKS").count(),
            1,
            "self-loop rendered twice: {both}"
        );

        // Direction-scoped views still show it once, with the matching arrow.
        let out = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "out",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(out.matches("LINKS").count(), 1);
        assert!(out.contains("->"));
        let inc = neighbors(
            &idx,
            &g,
            Some("a"),
            None,
            None,
            None,
            "in",
            &TraceLog::disabled(),
            None,
            None,
            None,
        );
        assert_eq!(inc.matches("LINKS").count(), 1);
        assert!(inc.contains("<-"));
    }

    /// Discovery with no `relation` now answers, so its render needs the same flood guard
    /// `glossary` has: at most [`REACH_MAX_CHAINS`] chains, then a marker that says how many were
    /// left out and how to narrow it.
    #[test]
    fn reach_tool_discovery_caps_chains_and_says_how_many_more() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let ont = crate::graph::ontology::Ontology::default();
        g.put_node(&node("hub", "Entity", "hub")).unwrap();
        let spokes = REACH_MAX_CHAINS + 3;
        for i in 0..spokes {
            let id = format!("s{i}");
            g.put_node(&node(&id, "Entity", &id)).unwrap();
            g.put_edge(&edge("hub", "LEADS_TO", &id)).unwrap();
        }

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("hub"), // from_node
            None,        // from_path
            None,        // from_n
            None,        // relation — OMITTED, the documented default
            None,        // to_node — omitted, so this is discovery
            None,        // to_path
            None,        // to_n
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            !out.starts_with("no reachable targets"),
            "the default call must answer: {out}"
        );
        assert_eq!(
            out.matches("--LEADS_TO-->").count(),
            REACH_MAX_CHAINS,
            "capped at REACH_MAX_CHAINS chains: {out}"
        );
        assert!(
            out.contains(&format!("… {} more target(s)", spokes - REACH_MAX_CHAINS)),
            "names the overflow: {out}"
        );
    }

    #[test]
    fn reach_tool_renders_chain_with_arrows_and_no_path_message() {
        // `reach(relation=None, bridge=false)` reproduces the old `path` tool's rendering exactly
        // (spec §6: `path` is a strict subset of `reach`).
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let ont = crate::graph::ontology::Ontology::default();
        for id in ["a", "b", "c", "d", "e"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        // "e" is left isolated (no edges) — the "no path" case needs a real but unreachable node.
        g.put_edge(&edge("a", "REFERENCES", "b")).unwrap();
        g.put_edge(&edge("b", "REFERENCES", "c")).unwrap();
        // Edge points d->c; reaching d from c means traversing it against its stored
        // direction, so this hop must render as a reverse arrow (`<--...--`).
        g.put_edge(&edge("d", "CONSTRAINED_BY", "c")).unwrap();

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("c"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(out.contains("--REFERENCES-->"), "got: {out}");
        // first line is the `from` node, no arrow prefix
        assert!(out.lines().next().unwrap().contains("a"), "got: {out}");

        let reverse = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("d"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            reverse.contains("<--CONSTRAINED_BY--"),
            "expected a reverse-direction hop: {reverse}"
        );

        let none = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("e"),
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(none.starts_with("no grounded path"), "got: {none}");

        // max_depth is clamped to [1,12]; 999 must not panic and still finds it.
        let clamped = reach(
            &idx,
            &g,
            &ont,
            Some("a"),
            None,
            None,
            None,
            Some("c"),
            None,
            None,
            999,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(clamped.contains("--REFERENCES-->"));
    }

    /// Add `n` distinct filler nodes so the corpus is large enough that a df=2 mention clears the
    /// `reach` salience/IDF gate (mirrors `traverse::tests::fillers`).
    fn reach_dnode(g: &GraphStore, id: &str, label: &str, doc: &str) {
        g.put_node(&Node {
            id: id.into(),
            node_type: "Entity".into(),
            label: label.into(),
            aliases: vec![],
            prov: Provenance {
                source_path: doc.into(),
                range: None,
                file_sig: None,
                origin: "agent".into(),
                confidence: 1.0,
                created_at: 0,
            },
        })
        .unwrap();
    }
    fn reach_fillers(g: &GraphStore, n: usize) {
        for i in 0..n {
            reach_dnode(
                g,
                &format!("rfiller{i}"),
                &format!("Fillerword{i}"),
                "filler.md",
            );
        }
    }

    #[test]
    fn reach_tool_discovery_bridges_and_renders_target_handle_with_bridge_hop() {
        // docA fact mentions salient term "Xanthium" and dead-ends in-doc (only a grounding edge);
        // docB has a same-mention node with a chaining REL edge to the answer. `bridge=true` must
        // discover it across docs; the render must show the bridge hop with its term + confidence
        // AND the discovered target as a glossary-style handle. `bridge=false` must not cross.
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();
        reach_dnode(&g, "A_fact", "Xanthium", "docA.md");
        reach_dnode(&g, "A_ent", "Local note", "docA.md");
        g.put_edge(&edge("A_fact", "MENTIONS", "A_ent")).unwrap(); // grounding, not a chain hop
        reach_dnode(&g, "B_T", "Xanthium", "docB.md");
        reach_dnode(&g, "Target", "The Answer", "docB.md");
        g.put_edge(&edge("B_T", "REL", "Target")).unwrap();
        reach_fillers(&g, 25);

        let out = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            None,
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            out.contains("Target"),
            "expected the discovered target handle, got: {out}"
        );
        assert!(
            out.contains("[Entity]"),
            "expected a glossary-style handle, got: {out}"
        );
        assert!(
            out.contains("↝ bridged on \"Xanthium\""),
            "expected an explicit bridge hop naming its term, got: {out}"
        );
        assert!(
            out.contains("conf 0."),
            "expected a bridge confidence value, got: {out}"
        );

        let no_bridge = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            None,
            None,
            None,
            6,
            false,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            !no_bridge.contains("Target"),
            "bridge=false must not discover a cross-doc target, got: {no_bridge}"
        );
        assert!(
            no_bridge.starts_with("no reachable targets"),
            "expected a clear no-targets message, got: {no_bridge}"
        );
    }

    #[test]
    fn reach_tool_verify_mode_returns_path_or_no_grounded_path() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();
        reach_dnode(&g, "A_fact", "Xanthium", "docA.md");
        reach_dnode(&g, "B_T", "Xanthium", "docB.md");
        reach_dnode(&g, "Target", "The Answer", "docB.md");
        g.put_edge(&edge("B_T", "REL", "Target")).unwrap();
        // Only co-mentioned via a different, unrelated term — never chaining-connected.
        reach_dnode(&g, "Distractor", "Unrelated", "docC.md");
        reach_fillers(&g, 25);

        // A grounded candidate: reach discovers and returns the bridged path.
        let hit = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            Some("Target"),
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(hit.contains("Target"), "got: {hit}");
        assert!(
            hit.contains("↝ bridged on"),
            "verify path should show the bridge hop, got: {hit}"
        );

        // A candidate with no chaining path to it — no grounded path, not a silent empty body.
        let miss = reach(
            &idx,
            &g,
            &ont,
            Some("A_fact"),
            None,
            None,
            Some("REL"),
            Some("Distractor"),
            None,
            None,
            6,
            true,
            &TraceLog::disabled(),
            None,
        );
        assert!(
            miss.starts_with("no grounded path"),
            "expected a clear no-grounded-path message, got: {miss}"
        );
    }

    #[test]
    fn resolve_node_ref_prefers_explicit_node_id() {
        use crate::index::store::index_dir;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Doc\nSome text.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("fact:x", "Fact", "Some fact")).unwrap();

        // An explicit, existing node id resolves to itself with no note.
        let (id, note) = resolve_node_ref(&idx, &g, Some("fact:x"), None, None, None).unwrap();
        assert_eq!(id, "fact:x");
        assert!(note.is_none());
        // Missing both node and (path, n) is an error.
        assert!(resolve_node_ref(&idx, &g, None, None, None, None).is_err());
    }

    #[test]
    fn resolve_node_ref_fuzzy_resolves_name_and_reports_it() {
        use crate::index::store::index_dir;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Doc\nSome text.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        g.put_node(&node(
            "fact:helio",
            "Fact",
            "Heliocentrism was proposed in the 3rd century BC",
        ))
        .unwrap();

        // A weak model can't reproduce a hashed id, so it passes the name instead. It must resolve
        // to the node AND report the substitution — never a silent swap.
        let (rid, rnote) =
            resolve_node_ref(&idx, &g, Some("Heliocentrism"), None, None, None).unwrap();
        assert_eq!(rid, "fact:helio", "resolved the name to the node");
        let rnote = rnote.expect("a fuzzy substitution must be reported");
        assert!(
            rnote.contains("Heliocentrism") && rnote.contains("fact:helio"),
            "note names both the query and the chosen node: {rnote}"
        );

        // A genuine miss is an error, not a wrong node silently returned.
        assert!(resolve_node_ref(&idx, &g, Some("zzz-nope-xyz"), None, None, None).is_err());
    }

    #[test]
    fn graph_stats_lists_communities_with_top_examples() {
        use crate::graph::store::NodeMeta;
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        for n in [
            node("sym:a", "Symptom", "Fieldbus loss"),
            node("sym:b", "Symptom", "Modbus timeout"),
        ] {
            g.put_node(&n).unwrap();
        }
        g.replace_node_meta(&[
            (
                "sym:a".into(),
                NodeMeta {
                    community: Some(0),
                    pagerank: Some(0.9),
                    degree: Some(2),
                },
            ),
            (
                "sym:b".into(),
                NodeMeta {
                    community: Some(1),
                    pagerank: Some(0.5),
                    degree: Some(1),
                },
            ),
        ])
        .unwrap();
        let out = graph_stats(&g);
        assert!(
            out.contains("nodes: 2") && out.contains("communities: 2"),
            "{out}"
        );
        assert!(
            out.contains("comm 0  (1 nodes)") && out.contains("Fieldbus loss"),
            "{out}"
        );
        assert!(
            out.contains("comm 1  (1 nodes)") && out.contains("Modbus timeout"),
            "{out}"
        );
        // The "communities" headline count appears exactly once — in the trailing summary, not
        // duplicated as a top-of-output header above the per-community breakdown.
        assert_eq!(
            out.matches("communities:").count(),
            1,
            "communities count must appear exactly once (bottom summary only):\n{out}"
        );
    }

    #[test]
    fn graph_stats_without_meta_shows_none() {
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        g.put_node(&node("sym:x", "Symptom", "X")).unwrap();
        let out = graph_stats(&g);
        // No community metadata at all: the body has no communities section, just the trailing
        // summary carrying "communities: 0".
        assert!(
            out.contains("nodes: 1") && out.contains("communities: 0"),
            "{out}"
        );
        assert_eq!(
            out.matches("communities:").count(),
            1,
            "communities count must appear exactly once (bottom summary only):\n{out}"
        );
    }

    #[test]
    fn read_is_omnivorous_over_reasoning_node_ids() {
        let (_d, i) = idx(); // MODULE.pdf's only chunk (ord=1) = "response timeout param equals 3000"
        let gd = tempfile::tempdir().unwrap();
        let g = GraphStore::open(gd.path()).unwrap();
        g.put_node(&node("res:fix", "Resolution", "Change respTimeout to 3000"))
            .unwrap();
        g.put_edge(&edge("res:fix", "MENTIONS", "MODULE.pdf#1"))
            .unwrap();
        let t = TraceLog::disabled();
        // reading the NODE id returns the node line + the evidence chunk it MENTIONS, attributed.
        let out = read(_d.path(), &i, Some(&g), "res:fix", 1, false, &t).text;
        assert!(
            out.contains("[Resolution]") && out.contains("Change respTimeout"),
            "node header: {out}"
        );
        assert!(
            out.contains("── MENTIONS · MODULE.pdf#1 ──"),
            "attributed evidence header: {out}"
        );
        assert!(
            out.contains("response timeout param equals 3000"),
            "evidence body: {out}"
        );
        // a plain doc path still reads the chunk (not treated as a node).
        let doc = read(_d.path(), &i, Some(&g), "MODULE.pdf", 1, false, &t).text;
        assert!(
            doc.contains("response timeout param equals 3000") && !doc.contains("── MENTIONS"),
            "doc read unchanged: {doc}"
        );
    }

    #[test]
    fn search_renders_numbered_or_empty() {
        let (_d, i) = idx();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no [rerank] -> plain BM25
        let (body, hits) = search(&i, gd.path(), "timeout", 10, None, None, &t, None);
        assert_eq!(hits.len(), 1);
        assert!(body.text.starts_with("MODULE.pdf#1") && body.text.contains("timeout"));
        // BEHAVIOUR CHANGE: a match profile paragraph now follows the hit list (or the
        // "(no results)" sentinel below) on every search — see `DocIndex::match_profile`.
        assert!(body.text.contains("match profile"), "{}", body.text);
        let (empty, _) = search(&i, gd.path(), "nonexistentzzz", 10, None, None, &t, None);
        assert!(empty.text.starts_with("(no results)"), "{}", empty.text);
        assert!(
            empty.text.contains("nonexistentzzz=0 (not in corpus)"),
            "{}",
            empty.text
        );
    }

    // T8: a glossa_dir with no [rerank] config keeps search on the BM25 path — hits non-empty and
    // the display_line format is unchanged (`path#ord` lead token, no rerank reordering).
    #[test]
    fn search_without_rerank_config_is_unchanged() {
        let (_d, i) = idx();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no ontology.toml -> [rerank] inactive
        let (body, hits) = search(&i, gd.path(), "timeout", 5, None, None, &t, None);
        assert!(!hits.is_empty());
        assert!(body.text.contains('#')); // display_line format unchanged
        assert!(body.text.starts_with("MODULE.pdf#1"));
    }

    #[test]
    fn search_scope_narrows_to_one_document() {
        let dir = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(dir.path()).unwrap();
        i.write_chunks(&[
            Chunk::nested(
                PathBuf::from("docA.md"),
                "md".into(),
                vec!["S1".into()],
                "response timeout param".into(),
            ),
            Chunk::nested(
                PathBuf::from("docB.md"),
                "md".into(),
                vec!["S1".into()],
                // Deliberately NOT the same text as docA: byte-identical chunks now share one
                // slot of the window and name each other (`retrieve::rerank::collapse_same_text`),
                // which would make the baseline below read 1. This test is about `scope`, so its
                // fixture must not also be a duplicate-collapsing fixture.
                "response timeout parameter default".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no [rerank] -> plain BM25

        // No scope: unchanged baseline — both documents hit.
        let (_all_body, all_hits) = search(&i, gd.path(), "timeout", 10, None, None, &t, None);
        assert_eq!(all_hits.len(), 2);

        // scope=docA.md: only that document's hit remains.
        let (scoped_body, scoped_hits) = search(
            &i,
            gd.path(),
            "timeout",
            10,
            None,
            None,
            &t,
            Some("docA.md"),
        );
        let scoped_body = scoped_body.text;
        assert_eq!(scoped_hits.len(), 1, "{scoped_body}");
        assert!(scoped_body.starts_with("docA.md"), "{scoped_body}");
    }

    /// A file that is on disk but absent from the index must say so. The old message sent the
    /// reader to "check the path from a search/glob result" — advice that cannot work, because the
    /// path is already right. `--scan -u` reaches files the index excludes, so a user can hold a
    /// perfectly valid `path#N` for a document `read` will never serve.
    #[test]
    fn read_says_an_unindexed_file_is_unindexed_not_mistyped() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("indexed.md"),
            "md".into(),
            vec!["S".into()],
            "body".into(),
        )])
        .unwrap();
        std::fs::write(d.path().join("excluded.md"), b"# T\nbody\n").unwrap();

        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "excluded.md", 1, false, &t).text;
        assert!(
            out.contains("exists on disk but is not indexed"),
            "a present-but-unindexed file must be named as such: {out}"
        );
        assert!(
            !out.contains("check the path"),
            "the path is correct, so do not send the reader looking for a typo: {out}"
        );
        // A genuinely wrong path keeps the did-you-mean advice, which is the right help there.
        let missing = read(d.path(), &i, None, "nope.md", 1, false, &t).text;
        assert!(
            missing.contains("no document indexed at nope.md"),
            "absent file keeps the original message: {missing}"
        );
    }

    /// The not-found message must never become a filesystem oracle. `doc_file_in` resolves a key
    /// with `root.join(key)`, and `Path::join` REPLACES the base for an absolute argument — so an
    /// absolute key, a drive/UNC prefix or a `..` escape would be statted outside the corpus and
    /// the reply would report whether it exists. On Windows a UNC key is worse still: the stat
    /// itself opens an SMB connection and hands that host an NTLM handshake. These keys must take
    /// the path-agnostic branch, whatever is or isn't on disk there.
    #[test]
    fn an_escaping_key_is_never_statted_outside_the_corpus() {
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.md"), b"x").unwrap();
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("indexed.md"),
            "md".into(),
            vec!["S".into()],
            "body".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();

        // An absolute path to a file that really does exist, outside every root.
        let abs = outside.path().join("secret.md");
        let out = read(d.path(), &i, None, &abs.display().to_string(), 1, false, &t).text;
        assert!(
            !out.contains("exists on disk"),
            "an absolute key must not reveal whether its target exists: {out}"
        );

        // `..` escapes are refused by shape, not by where they happen to land.
        assert!(!is_corpus_relative_key("../secret.md"));
        assert!(!is_corpus_relative_key("a/../../secret.md"));
        assert!(is_corpus_relative_key("a/b/doc.md"));
        // UNC and drive prefixes exist only on Windows; on unix the same bytes are an ordinary
        // (odd) filename with no network meaning, and `Prefix` never appears.
        #[cfg(windows)]
        {
            assert!(!is_corpus_relative_key(r"\\host\share\x"));
            assert!(!is_corpus_relative_key(r"C:\Windows\win.ini"));
        }
    }

    /// The shape check alone is not enough, and this is the case that proves it. `doc_file_in`
    /// splits a labelled key at its first `/` and joins only the REMAINDER, so the string it
    /// consumes is not the string the shape check inspected: `a/<absolute path>` passes as a whole
    /// — mid-path, a drive letter or a leading separator is an ordinary component, and
    /// `components()` even collapses the doubled separator — while the remainder is absolute and
    /// replaces the root outright. Only testing the RESOLVED path catches it.
    #[test]
    fn a_labelled_key_cannot_smuggle_an_absolute_path_past_the_shape_check() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.md");
        std::fs::write(&secret, b"x").unwrap();

        let root_a = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let roots = vec![crate::root::Root {
            label: "a".into(),
            path: root_a.path().to_path_buf(),
        }];
        let i = DocIndex::open_or_create_at(&roots, state.path()).unwrap();

        let key = format!("a/{}", secret.display());
        assert!(
            is_corpus_relative_key(&key),
            "the shape check passes this key — that is exactly the gap: {key}"
        );
        assert!(
            resolved_corpus_file(&i, &key).is_none(),
            "but it resolves outside every root, so it must not be statted: {key}"
        );
        assert!(
            !read(
                root_a.path(),
                &i,
                None,
                &key,
                1,
                false,
                &TraceLog::disabled()
            )
            .text
            .contains("exists on disk"),
            "and the reply must not reveal that the smuggled target exists"
        );
    }

    #[test]
    fn read_returns_full_body_and_unified_footer() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let big = "X".repeat(5000); // > old 4000-char cap
        i.write_chunks(&[
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S1".into()],
                big.clone(),
            ),
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S2".into()],
                "second".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, None, "d.md", 1, false, &t);
        assert!(out.text.contains(&big), "full body, no cap"); // not truncated
        assert!(out.text.contains("next d.md#2") && !out.text.contains("end of document"));
        assert!(out.text.contains("‹ start of document · next d.md#2 ›")); // unified footer (MCP wording)
                                                                           // Out-of-range read CLAMPS to the valid range and returns that chunk (here the last,
                                                                           // #2 = "second") instead of an error the model loops on.
        let oor = read(d.path(), &i, None, "d.md", 99, false, &t).text;
        assert!(oor.contains("second"), "clamped to last chunk: {oor}");
        // A wrong path reports that the document isn't indexed.
        assert!(read(d.path(), &i, None, "nope.md", 1, false, &t)
            .text
            .contains("no document indexed at nope.md"));
    }

    #[test]
    fn read_accepts_copy_ready_path_hash_n_token() {
        // A model that copies the canonical `path#n` reference from a search/grep/read result
        // straight into `read`'s single `path` arg (no separate `n`) must land on the same
        // chunk as the classic two-arg form.
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S1".into()],
                "first chunk".into(),
            ),
            Chunk::nested(
                PathBuf::from("d.md"),
                "md".into(),
                vec!["S2".into()],
                "second chunk".into(),
            ),
        ])
        .unwrap();
        let t = TraceLog::disabled();
        let via_token = read(d.path(), &i, None, "d.md#2", 0, false, &t);
        let via_split = read(d.path(), &i, None, "d.md", 2, false, &t);
        assert_eq!(
            via_token.text, via_split.text,
            "token form must match split form"
        );
        assert!(
            via_token.text.contains("second chunk"),
            "{}",
            via_token.text
        );
        // the `n` arg is ignored when the anchor is present — the anchor wins.
        let anchor_wins = read(d.path(), &i, None, "d.md#1", 99, false, &t);
        assert!(
            anchor_wins.text.contains("first chunk"),
            "{}",
            anchor_wins.text
        );
    }

    #[test]
    fn read_tolerates_collapsed_whitespace_in_path() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        // Real file name has a double space; the model copies it back with a single space.
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("dir/Safety Manual -  1_0_3.pdf"),
            "pdf".into(),
            "p.1".into(),
            "safety body".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "dir/Safety Manual - 1_0_3.pdf",
            1,
            false,
            &t,
        ); // single space
        assert!(
            out.text.contains("safety body"),
            "resolved despite collapsed double space: {}",
            out.text
        );
        // Doubled / swapped separators (model over-escapes `\\` or uses `\`) also resolve
        // via normalize_path() inside resolve_path.
        let out2 = read(
            d.path(),
            &i,
            None,
            "dir\\\\Safety Manual - 1_0_3.pdf",
            1,
            false,
            &t,
        );
        assert!(
            out2.text.contains("safety body"),
            "resolved despite doubled backslash: {}",
            out2.text
        );
    }

    #[test]
    fn path_hints_recover_underscored_and_mangled_basename() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        // The real (spaced) PDF, plus underscore-named siblings that mislead the model into
        // regularizing the spaced name and — separately — mistyping one word's ending.
        for p in [
            "Updated manuals/Guide for setup and programming ACME PLC_v_1_12.pdf",
            "v_3.0/1_1_overview.htm",
            "v_3.0/2_2_appearance.htm",
        ] {
            i.write_chunks(&[Chunk::labelled(
                PathBuf::from(p),
                "pdf".into(),
                "p.1".into(),
                "x".into(),
            )])
            .unwrap();
        }
        // Model swapped spaces for underscores AND mistyped programming → programing;
        // the literal `*base*` glob finds nothing, so the token-overlap fallback must still name
        // the real file (7 of 8 tokens overlap).
        let hint = document_path_hints(
            &i,
            "Updated manuals/Guide_for_setup_and_programing_ACME_PLC_v_1_12.pdf",
        );
        assert!(
            hint.contains("Guide for setup and programming ACME PLC_v_1_12.pdf"),
            "token-overlap hint should surface the real spaced file: {hint}"
        );
        // A basename that shares no real tokens with any indexed doc yields no suggestion.
        assert_eq!(document_path_hints(&i, "totally_unrelated_xyzzy.txt"), "");
    }

    #[test]
    fn read_tolerates_spurious_leading_prefix() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("Archive DB\\doc.pdf"),
            "pdf".into(),
            "p.1".into(),
            "body text".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "kb-manual\\Archive DB\\doc.pdf",
            1,
            false,
            &t,
        );
        assert!(
            out.text.contains("body text"),
            "strip spurious prefix: {}",
            out.text
        );
    }

    #[test]
    fn read_suggests_path_on_total_miss() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[Chunk::labelled(
            PathBuf::from("Archive DB\\Calibration Guide PLCModule 2025.pdf"),
            "pdf".into(),
            "p.1".into(),
            "x".into(),
        )])
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(
            d.path(),
            &i,
            None,
            "kb-manual\\PLCModule 2025.pdf",
            1,
            false,
            &t,
        )
        .text;
        assert!(out.contains("did you mean"), "hint on miss: {out}");
        assert!(out.contains("Calibration"), "suggest real path: {out}");
    }

    #[test]
    fn read_reasoning_node_id_unchanged() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&Node {
            id: "sym:test".into(),
            node_type: "Symptom".into(),
            label: "Test".into(),
            aliases: vec![],
            prov: prov(),
        })
        .unwrap();
        i.write_chunks(&[Chunk::nested(
            PathBuf::from("evidence.md"),
            "md".into(),
            vec!["S1".into()],
            "evidence body".into(),
        )])
        .unwrap();
        // ord is the chunk's sequence position (1), not its (display-only) location label.
        g.put_edge(&Edge {
            from: "sym:test".into(),
            to: "evidence.md#1".into(),
            edge_type: "MENTIONS".into(),
            prov: prov(),
        })
        .unwrap();
        let t = TraceLog::disabled();
        let out = read(d.path(), &i, Some(&g), "sym:test", 1, false, &t).text;
        assert!(out.contains("evidence body"), "reasoning node read: {out}");
    }

    #[test]
    fn read_page_image_rejects_reasoning_node_id() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let g = GraphStore::open(d.path()).unwrap();
        g.put_node(&node("sym:test", "Symptom", "Test")).unwrap();

        let out = read(
            d.path(),
            &i,
            Some(&g),
            "sym:test",
            1,
            true,
            &TraceLog::disabled(),
        );

        assert_eq!(
            out.text,
            "page_image is only supported for PDF (got sym:test)"
        );
        assert!(out.images.is_empty());
        assert!(
            !out.error,
            "a node has no page image; that is not a failure"
        );
    }

    #[test]
    fn glob_trace_logs_doc_paths() {
        let d = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        i.write_chunks(&[
            Chunk::labelled(
                PathBuf::from("notes/doc_a.md"),
                "md".into(),
                "p.1".into(),
                "alpha".into(),
            ),
            Chunk::labelled(
                PathBuf::from("notes/doc_b.md"),
                "md".into(),
                "p.1".into(),
                "beta".into(),
            ),
        ])
        .unwrap();
        let tlog = TraceLog::to_dir(d.path());
        let _ = glob(&i, "notes/**/*.md", &tlog);
        let tdir = d.path().join(".glossa").join("traces");
        let file = std::fs::read_dir(&tdir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let body = std::fs::read_to_string(file).unwrap();
        let entry = body
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .find(|v| v["tool"] == "glob")
            .unwrap();
        assert_eq!(entry["result"]["paths"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn grep_and_glob_render() {
        let (d, i) = idx();
        let t = TraceLog::disabled();
        // Heading style: the chunk ref is its own line (no trailing separator), the matched line
        // follows under it with the bare `:` body prefix.
        let g = grep(
            d.path(),
            &i,
            "timeout",
            &crate::grep::GrepOpts::default(),
            &t,
        )
        .text;
        assert!(
            g.lines().any(|l| l == "MODULE.pdf#1"),
            "chunk ref is a heading line: {g}"
        );
        assert!(
            g.lines()
                .any(|l| l.starts_with(": ") && l.contains("timeout")),
            "the match sits under the heading: {g}"
        );
        let no = grep(
            d.path(),
            &i,
            "nomatchzzz",
            &crate::grep::GrepOpts::default(),
            &t,
        )
        .text;
        assert!(
            no.starts_with("(no matches)"),
            "still reports the miss: {no}"
        );
        assert!(
            no.contains("fixed:true"),
            "coaches toward a simpler literal: {no}"
        );
        assert!(glob(&i, "*MODULE*", &t)
            .text
            .contains("MODULE.pdf  (1 chunks)"));
        assert!(glob(&i, "*nomatch*", &t)
            .text
            .starts_with("(no documents match"));
    }

    #[cfg(feature = "notebook")]
    #[test]
    fn grep_matches_lines_in_a_notebook_file() {
        let dir = tempfile::tempdir().unwrap();
        let idx = crate::index::store::DocIndex::open_or_create(dir.path()).unwrap();
        // The notebook resolves a note's doc-scoped path against an INDEXED document (same
        // validation `note`/`ls` use), so register the doc before writing a note under it.
        let doc = "some_std.docx";
        idx.write_chunks(&[Chunk::labelled(
            PathBuf::from(doc),
            "docx".into(),
            "p.1".into(),
            "placeholder".into(),
        )])
        .unwrap();
        crate::notebook::note(dir.path(), &idx, doc, "sizes.csp", "D\n50\n63\n80\n", false);
        let opts = crate::grep::GrepOpts {
            path: Some("some_std.docx/sizes.csp".into()),
            ..Default::default()
        };
        let out = grep(dir.path(), &idx, "63", &opts, &TraceLog::disabled()).text;
        assert!(
            out.contains("63"),
            "notebook grep should find the line; got: {out}"
        );
        assert!(
            !out.contains("no document indexed"),
            "must not error on a notebook path"
        );
        // a non-matching pattern still renders "(no matches)", not an index error
        let none = grep(dir.path(), &idx, "nomatchzzz", &opts, &TraceLog::disabled());
        assert_eq!(none.text, "(no matches)");
        assert!(!none.error, "a notebook grep with no match is an answer");
    }

    // ── graph tool tests ────────────────────────────────────────────────────

    use crate::graph::ontology::Ontology;
    use crate::graph::store::{Edge, GraphStore, Node, Provenance};

    const GRAPH_ONT: &str = r#"
[entities.Organization]
props = ["name"]
[entities.Document]
props = []
[relations.PARTY_TO]
from = ["Organization"]
to = ["Document"]
[validation]
strict = true
"#;

    fn graph_prov() -> Provenance {
        Provenance {
            source_path: "contract.docx".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 0.9,
            created_at: 0,
        }
    }

    fn graph_fixture() -> (tempfile::TempDir, GraphStore) {
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::parse(GRAPH_ONT).unwrap();
        let org = Node {
            id: "org:acme".into(),
            node_type: "Organization".into(),
            label: "Acme Corp".into(),
            aliases: vec!["ACME".into()],
            prov: graph_prov(),
        };
        let doc = Node {
            id: "contract.docx".into(),
            node_type: "Document".into(),
            label: "contract.docx".into(),
            aliases: vec![],
            prov: graph_prov(),
        };
        let edge = Edge {
            from: "org:acme".into(),
            to: "contract.docx".into(),
            edge_type: "PARTY_TO".into(),
            prov: graph_prov(),
        };
        g.upsert(&ont, &[org, doc], &[edge]).unwrap();
        (dir, g)
    }

    #[test]
    fn glossary_resolves_alias_and_returns_sentinel_on_miss() {
        let (_dir, g) = graph_fixture();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();
        // "org:acme" is type Organization (unknown to node_ref) → falls back to raw id
        let result = glossary(
            &idx,
            &g,
            "ACME",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            result.contains("org:acme"),
            "expected node id in result, got: {result}"
        );
        assert_eq!(
            glossary(
                &idx,
                &g,
                "nonesuch",
                &ChainSpec::default(),
                &t,
                None,
                None,
                None
            ),
            "(no matches)"
        );
    }

    #[test]
    fn glossary_omits_similar_derived_meta_even_after_generalize() {
        // community/pagerank/degree are SIMILAR-derived — they belong to `related`, not glossary's
        // reasoning surface. glossary must NOT surface them even once node_meta is populated.
        let (_dir, g) = graph_fixture();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();

        let opts = crate::graph::generalize::apply::Opts::defaults(1);
        crate::graph::generalize::apply::generalize(&g, &opts).unwrap();

        let after = glossary(
            &idx,
            &g,
            "ACME",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(
            after.contains("org:acme"),
            "still shows the node id: {after}"
        );
        assert!(
            !after.contains("comm ") && !after.contains(" pr ") && !after.contains(" deg "),
            "glossary must not surface SIMILAR-derived community/pagerank/degree: {after}"
        );
    }

    #[test]
    fn glossary_shows_reasoning_node_edges() {
        use crate::graph::store::{Edge, GraphStore, Node, Provenance};
        let dir = tempfile::tempdir().unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let idir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(idir.path()).unwrap();
        let t = TraceLog::disabled();
        let prov = || Provenance {
            source_path: "c.md".into(),
            range: None,
            file_sig: None,
            origin: "agent".into(),
            confidence: 1.0,
            created_at: 1,
        };
        let node = |id: &str, ty: &str, label: &str| Node {
            id: id.into(),
            node_type: ty.into(),
            label: label.into(),
            aliases: vec![],
            prov: prov(),
        };
        g.put_node(&node("sym:loss", "Symptom", "Link dropout"))
            .unwrap();
        g.put_node(&node("cau:maxtsdr", "Cause", "Low respTimeout"))
            .unwrap();
        g.put_edge(&Edge {
            from: "sym:loss".into(),
            to: "cau:maxtsdr".into(),
            edge_type: "CAUSED_BY".into(),
            prov: prov(),
        })
        .unwrap();

        // glossary on the Symptom walks the spine and surfaces the connected Cause inline,
        // so the agent sees the causal chain without a separate call.
        let out = glossary(
            &idx,
            &g,
            "Link dropout",
            &spine_spec(),
            &t,
            None,
            None,
            None,
        );
        assert!(out.contains("sym:loss"), "shows the matched node id: {out}");
        assert!(
            out.contains("→ CAUSED_BY") && out.contains("[Cause]"),
            "walks the CAUSED_BY hop: {out}"
        );
        assert!(
            out.contains("Low respTimeout"),
            "shows the connected Cause label: {out}"
        );
    }

    // Structural chunk-navigation tests (NEXT/CHILD/PARENT/PREV/REFERENCES, node_meta on a
    // section) were removed when `related` became the generalization view (SIMILAR cross-links);
    // adjacent-chunk navigation now lives in `read`'s prev/next footer. The generalization
    // behavior is covered by `related_shows_similar_generalization_for_a_node_id` and the
    // MCP≡eval parity test in eval/src/backend/glossa_tools.rs.

    #[test]
    fn glossary_renders_section_nodes_as_path_ord() {
        use crate::index::store::index_dir;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("g.md"),
            b"# Intro\nhello\n## Details\nworld\n",
        )
        .unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        // "Intro" is a Section node; glossary should render it as "path#1 · Intro".
        let result = glossary(
            &idx,
            &g,
            "Intro",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(result.contains("#1"), "section rendered with ord: {result}");
        assert!(result.contains("Intro"), "section label present: {result}");

        assert_eq!(
            glossary(
                &idx,
                &g,
                "nonexistentzzz",
                &ChainSpec::default(),
                &t,
                None,
                None,
                None
            ),
            "(no matches)"
        );
    }

    #[test]
    fn glossary_surfaces_facts_grounded_to_a_matched_section() {
        use crate::index::store::index_dir;

        // A common entity ("Sun") whose name exactly matches a section title. `resolve`'s
        // exact-label fast path returns ONLY that Section stub (never reaching BM25), so the
        // reasoning facts grounded to that chunk would be hidden. glossary must surface them.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Sun\nThe Sun is a star.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        // The Section node id "Sun" resolves to (e.g. "g.md#1") — ground a reasoning fact to it.
        let sec_id = g.resolve("Sun").unwrap().into_iter().next().unwrap();
        g.put_node(&node(
            "fact:aristarchus",
            "Fact",
            "Heliocentrism was proposed as early as the 3rd century BC by Aristarchus",
        ))
        .unwrap();
        g.put_edge(&edge("fact:aristarchus", "MENTIONS", &sec_id))
            .unwrap();

        let out = glossary(&idx, &g, "Sun", &ChainSpec::default(), &t, None, None, None);
        assert!(
            out.contains("3rd century BC"),
            "fact grounded to the matched section must surface, not just the stub: {out}"
        );
    }

    #[test]
    fn glossary_expands_leads_to_of_section_grounded_facts() {
        use crate::index::store::index_dir;

        // A multi-hop answer lives one LEADS_TO away from an entity's own fact. When a common
        // entity name ("Sun") matches a Section, glossary surfaces the facts grounded to it — and
        // must ALSO expand their outgoing LEADS_TO one hop, so a weak reader sees the next fact in
        // its FIRST glossary call, without having to feed a node id to neighbors/path (which it
        // hallucinates). Same chain rendering the direct-node match already gets.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("g.md"), b"# Sun\nThe Sun is a star.\n").unwrap();
        index_dir(dir.path(), true).unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();
        let t = TraceLog::disabled();

        let sec_id = g.resolve("Sun").unwrap().into_iter().next().unwrap();
        // A fact grounded to the "Sun" section ...
        g.put_node(&node(
            "fact:sun-center",
            "Fact",
            "The Sun is the star at the center of the Solar System",
        ))
        .unwrap();
        g.put_edge(&edge("fact:sun-center", "MENTIONS", &sec_id))
            .unwrap();
        // ... that LEADS_TO the answer fact (owned by another document).
        g.put_node(&node(
            "fact:origin",
            "Fact",
            "Heliocentrism was proposed as early as the 3rd century BC by Aristarchus",
        ))
        .unwrap();
        g.put_edge(&edge("fact:sun-center", "LEADS_TO", "fact:origin"))
            .unwrap();

        // Real readers drive glossary with the ontology's spine (LEADS_TO here), not the empty
        // default — that is the spec under which the chain must expand.
        let spec = ChainSpec {
            spine_rels: vec!["LEADS_TO".to_string()],
        };
        let out = glossary(&idx, &g, "Sun", &spec, &t, None, None, None);
        assert!(
            out.contains("3rd century BC"),
            "glossary must expand the LEADS_TO neighbour of a section-grounded fact so the next \
             hop is visible in the first call, no node id needed: {out}"
        );
    }

    #[test]
    fn graph_query_wrapper_smoke_test() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = crate::graph::store::GraphStore::open(dir.path()).unwrap();

        // Add a couple of nodes to the graph
        g.put_node(&node("n1", "Entity", "First")).unwrap();
        g.put_node(&node("n2", "Entity", "Second")).unwrap();

        let t = TraceLog::disabled();

        // Empty call should return schema (contains "nodes(")
        let result = sql(&idx, &g, "", &t);
        assert!(
            result.contains("nodes("),
            "empty query should return schema: {result}"
        );

        // Real query should return something
        let query = "SELECT id, label FROM nodes LIMIT 1";
        let result = sql(&idx, &g, query, &t);
        assert!(!result.is_empty(), "query should return results: {result}");
    }

    // ── `scope` doc-filter tests ────────────────────────────────────────────

    /// A structural Section node grounding attribution for `owning_doc`: a reasoning node
    /// MENTIONS-ing this section is attributed to `doc`.
    fn section_node(id: &str, doc: &str, label: &str) -> Node {
        Node {
            id: id.into(),
            node_type: "Section".into(),
            label: label.into(),
            aliases: Vec::new(),
            prov: Provenance {
                source_path: doc.into(),
                range: None,
                file_sig: None,
                origin: "auto-structural".into(),
                confidence: 1.0,
                created_at: 0,
            },
        }
    }

    #[test]
    fn neighbors_scope_narrows_to_owning_document_and_glob_and_unattributable() {
        // Two synthetic documents; a shared "root" entity with a structural edge to one endpoint
        // grounded (via MENTIONS) in each document, plus one endpoint with NO owning document.
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        g.put_node(&node("ent:root", "Entity", "Root")).unwrap();
        g.put_node(&node("ent:in_a", "Entity", "In docA")).unwrap();
        g.put_node(&node("ent:in_b", "Entity", "In docB")).unwrap();
        g.put_node(&node("ent:none", "Entity", "Ungrounded"))
            .unwrap();
        g.put_edge(&edge("ent:in_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("ent:in_b", "MENTIONS", "sec:docB"))
            .unwrap();
        // ent:none has no MENTIONS edge at all — unattributable.
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:in_a"))
            .unwrap();
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:in_b"))
            .unwrap();
        g.put_edge(&edge("ent:root", "REFERENCES", "ent:none"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — every endpoint shows.
        let all = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            None,
        );
        assert!(
            all.contains("ent:in_a") && all.contains("ent:in_b") && all.contains("ent:none"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned endpoint remains.
        let scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("ent:in_a"), "{scoped}");
        assert!(!scoped.contains("ent:in_b"), "{scoped}");
        assert!(
            !scoped.contains("ent:none"),
            "unattributable endpoint must be excluded once scope is set: {scoped}"
        );

        // Glob: "doc*" matches both documents — the unattributable endpoint stays excluded.
        let glob_scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("doc*"),
        );
        assert!(
            glob_scoped.contains("ent:in_a") && glob_scoped.contains("ent:in_b"),
            "{glob_scoped}"
        );
        assert!(!glob_scoped.contains("ent:none"), "{glob_scoped}");

        // Non-matching glob: nothing survives.
        let none_scoped = neighbors(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            None,
            "both",
            &t,
            None,
            None,
            Some("nomatch*"),
        );
        assert_eq!(none_scoped, "(no structural edges)", "{none_scoped}");
    }

    #[test]
    fn related_scope_narrows_to_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        g.put_node(&node("ent:root", "Entity", "Root")).unwrap();
        g.put_node(&node("ent:in_a", "Entity", "In docA")).unwrap();
        g.put_node(&node("ent:in_b", "Entity", "In docB")).unwrap();
        g.put_edge(&edge("ent:in_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("ent:in_b", "MENTIONS", "sec:docB"))
            .unwrap();
        g.put_edge(&edge("ent:root", "SIMILAR", "ent:in_a"))
            .unwrap();
        g.put_edge(&edge("ent:root", "SIMILAR", "ent:in_b"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline.
        let all = related(&idx, &g, Some("ent:root"), None, None, &t, None, None, None);
        assert!(
            all.contains("ent:in_a") && all.contains("ent:in_b"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned SIMILAR case remains.
        let scoped = related(
            &idx,
            &g,
            Some("ent:root"),
            None,
            None,
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("ent:in_a"), "{scoped}");
        assert!(!scoped.contains("ent:in_b"), "{scoped}");
    }

    #[test]
    fn glossary_scope_narrows_grounded_entries_to_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        // Two facts sharing the exact same label — `resolve` returns both (label_norm match).
        g.put_node(&node("fact:a", "Fact", "Shared term")).unwrap();
        g.put_node(&node("fact:b", "Fact", "Shared term")).unwrap();
        g.put_edge(&edge("fact:a", "MENTIONS", "sec:docA")).unwrap();
        g.put_edge(&edge("fact:b", "MENTIONS", "sec:docB")).unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — both facts surface.
        let all = glossary(
            &idx,
            &g,
            "Shared term",
            &ChainSpec::default(),
            &t,
            None,
            None,
            None,
        );
        assert!(all.contains("fact:a") && all.contains("fact:b"), "{all}");

        // scope=docA.md: only the docA-grounded fact surfaces.
        let scoped = glossary(
            &idx,
            &g,
            "Shared term",
            &ChainSpec::default(),
            &t,
            None,
            None,
            Some("docA.md"),
        );
        assert!(scoped.contains("fact:a"), "{scoped}");
        assert!(!scoped.contains("fact:b"), "{scoped}");
    }

    #[test]
    fn reach_scope_filters_discovered_targets_by_owning_document() {
        let dir = tempfile::tempdir().unwrap();
        let idx = DocIndex::open_or_create(dir.path()).unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        let ont = Ontology::default();

        g.put_node(&section_node("sec:docA", "docA.md", "Heading A"))
            .unwrap();
        g.put_node(&section_node("sec:docB", "docB.md", "Heading B"))
            .unwrap();
        for id in ["reach_start", "reach_target_a", "reach_target_b"] {
            g.put_node(&node(id, "Entity", id)).unwrap();
        }
        g.put_edge(&edge("reach_target_a", "MENTIONS", "sec:docA"))
            .unwrap();
        g.put_edge(&edge("reach_target_b", "MENTIONS", "sec:docB"))
            .unwrap();
        g.put_edge(&edge("reach_start", "REFERENCES", "reach_target_a"))
            .unwrap();
        g.put_edge(&edge("reach_start", "REFERENCES", "reach_target_b"))
            .unwrap();

        let t = TraceLog::disabled();

        // No scope: unchanged baseline — discovery finds both targets. Discovery mode only
        // records a target when `relation` is explicit (`traverse::reach`'s undirected
        // `relation=None` connectivity mode records no targets at all), so pass one here.
        let all = reach(
            &idx,
            &g,
            &ont,
            Some("reach_start"),
            None,
            None,
            Some("REFERENCES"),
            None,
            None,
            None,
            6,
            false,
            &t,
            None,
        );
        assert!(
            all.contains("reach_target_a") && all.contains("reach_target_b"),
            "{all}"
        );

        // scope=docA.md: only the docA-owned target chain survives.
        let scoped = reach(
            &idx,
            &g,
            &ont,
            Some("reach_start"),
            None,
            None,
            Some("REFERENCES"),
            None,
            None,
            None,
            6,
            false,
            &t,
            Some("docA.md"),
        );
        assert!(scoped.contains("reach_target_a"), "{scoped}");
        assert!(!scoped.contains("reach_target_b"), "{scoped}");
    }

    // ── node_ref / MENTIONS-expansion (ord-single-key) tests ───────────────

    #[test]
    fn node_ref_section_renders_bare_path_ord_when_label_empty() {
        let n = section_node("d.pdf#5", "d.pdf", "");
        assert_eq!(node_ref(&n).as_deref(), Some("d.pdf#5"));
    }

    #[test]
    fn node_ref_section_renders_path_ord_label_when_label_present() {
        let n = section_node("d.md#2", "d.md", "Introduction");
        assert_eq!(node_ref(&n).as_deref(), Some("d.md#2 · Introduction"));
    }

    #[test]
    fn gather_mentions_surfaces_existing_chunk_and_filters_missing() {
        let dir = tempfile::tempdir().unwrap();
        let i = DocIndex::open_or_create(dir.path()).unwrap();
        i.write_chunks(&[crate::model::Chunk::labelled(
            "d.pdf".into(),
            "pdf".into(),
            String::new(),
            "x".into(),
        )])
        .unwrap();
        let g = GraphStore::open(dir.path()).unwrap();
        g.put_node(&node("fact:x", "Fact", "x")).unwrap();
        g.put_edge(&edge("fact:x", "MENTIONS", "d.pdf#1")).unwrap();
        g.put_edge(&edge("fact:x", "MENTIONS", "d.pdf#99")).unwrap();

        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        gather_mentions(&i, &g, "fact:x", "MENTIONS", &mut seen, &mut out).unwrap();

        assert_eq!(
            out,
            vec![("MENTIONS".to_string(), "d.pdf".to_string(), 1u64)]
        );
    }

    /// The two readings travel with every hit the agent sees, beside the native score; nothing that
    /// existed moves. `rel_rerank` is JSON null when the list was not reranked.
    #[test]
    fn search_hit_json_carries_rel_bm25_and_rel_rerank() {
        let plain = RankedHit {
            path: "d.md".into(),
            location: "A".into(),
            file_type: "md".into(),
            ord: 2,
            snippet: "s".into(),
            score: 6.02,
            rel_bm25: 0.75,
            rel_rerank: None,
            same_text: Vec::new(),
        };
        let j = hit_json(&plain);
        assert_eq!(j["path"], "d.md");
        assert_eq!(j["location"], "A");
        assert_eq!(j["score"], 6.02_f32 as f64);
        assert_eq!(j["rel_bm25"], 0.75_f32 as f64);
        assert!(j["rel_rerank"].is_null(), "plain BM25 list: no probability");
        assert_eq!(j["snippet"], "s");

        let reranked = RankedHit {
            rel_rerank: Some(0.9994),
            same_text: Vec::new(),
            ..plain
        };
        assert_eq!(hit_json(&reranked)["rel_rerank"], 0.9994_f32 as f64);
    }
}
