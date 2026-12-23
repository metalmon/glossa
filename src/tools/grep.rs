//! The `grep` tool: an exact-string search over chunk text and notebook notes.
//!
//! The tool answers with DATA — hits plus named advisories — and two renderers say it two ways:
//! [`render_for_agent`] writes for a model, [`render_for_pipe`] stays byte-compatible with the
//! shell tools a person pipes `kb grep` into. The seam sits here because those two audiences
//! disagree about grouping and about advice, and about nothing else: what was FOUND is one answer.
//!
//! Before this split the command line called the core directly and silently missed everything the
//! tool adds — notebook notes, the pattern pre-check, the line cap, the advisories. One behaviour
//! change to `grep` had to be made twice, and the second one kept being forgotten.

use super::*;
use crate::grep::{GrepHit, HitKind};

/// A named reason an answer is empty or thin. Data, not prose: an advisory is a fact about the
/// answer, and its wording belongs to whoever is reading it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Advisory {
    /// The pattern matched no line and is probably over-built.
    TooSpecific,
    /// The pattern spans with `.`+quantifier while `multiline` is off, so it cannot reach across
    /// lines at all — a different problem from being too specific, and with a different fix.
    DotStopsAtEndOfLine,
    /// The pattern carries no regex syntax, so matching it literally is sound advice.
    OfferFixedTrue,
    /// It does carry regex syntax, so `fixed:true` would search for the metacharacters themselves.
    WarnOffFixedTrue,
    /// The regex engine refused the pattern (or one of its filters). The caller can rewrite it,
    /// which is why this is an advisory and not a failure.
    Rejected(String),
    /// More documents matched than one call may stat for freshness, so the hits beyond the sweep
    /// were served from the index as it stood. Carries how many were checked and how many matched.
    FreshnessNotCheckedBeyond { checked: usize, matched: usize },
}

/// Which space answered: the corpus, or one notebook note addressed `<doc>/<file>`.
pub enum Found {
    Corpus,
    /// A note answered. Which note is in the hits' `path`, so the variant carries nothing.
    Note,
}

/// What a grep call found, before anybody decides how to say it.
pub struct GrepAnswer {
    pub hits: Vec<GrepHit>,
    pub advisory: Vec<Advisory>,
    pub found: Found,
    /// The index walk failed. This is the ONLY error case: the query already compiled, so nothing
    /// the caller rewrites will help. Everything else in here is content.
    pub failed: Option<String>,
}

impl GrepAnswer {
    /// The reason a rejected query was refused, if it was. A caller that reports failures out of
    /// band (the command line, on stderr, with a non-zero exit) needs this separately from the
    /// hits; a caller that answers a model renders it as content.
    pub fn rejection(&self) -> Option<&str> {
        self.advisory.iter().find_map(|a| match a {
            Advisory::Rejected(e) => Some(e.as_str()),
            _ => None,
        })
    }

    /// Matches and the documents they fall in — the two numbers the command line summarises. The
    /// `line_no` field is irrelevant here, and context lines are not matches.
    pub fn match_and_file_count(&self) -> (usize, usize) {
        let mut files: Vec<&str> = Vec::new();
        let mut matches = 0;
        for h in &self.hits {
            if h.kind != HitKind::Context {
                matches += 1;
                if !files.contains(&h.path.as_str()) {
                    files.push(h.path.as_str());
                }
            }
        }
        (matches, files.len())
    }
}

/// A notebook note's line-filtered grep: iterate `body.lines()`, keeping lines that match
/// `pattern` under the same flag semantics (`fixed`/`ignore_case`/`word`) as the corpus grep —
/// reusing its `prepare`/matcher so a note and the corpus agree on what counts as a match. Notes
/// are short (no chunking), so every hit carries a fixed `#1`.
#[cfg(feature = "notebook")]
fn note_answer(rel: String, body: &str, pattern: &str, opts: &GrepOpts) -> GrepAnswer {
    let empty = |advisory| GrepAnswer {
        hits: Vec::new(),
        advisory,
        found: Found::Note,
        failed: None,
    };
    if pattern.trim().is_empty() {
        return empty(Vec::new());
    }
    let (pattern, opts) = crate::grep::prepare(pattern, opts);
    let matcher = match crate::grep::build_matcher(&pattern, &opts) {
        Ok(m) => m,
        // A pattern the regex engine refuses, same as the corpus grep below: the caller can
        // rewrite it, so this is an advisory rather than a failure.
        Err(e) => return empty(vec![Advisory::Rejected(e.to_string())]),
    };
    let hits = body
        .lines()
        .filter(|l| matcher.is_match(l))
        .map(|l| GrepHit {
            path: rel.clone(),
            ord: 1,
            line_no: 0,
            line: l.trim().to_string(),
            kind: HitKind::Match,
        })
        .collect();
    GrepAnswer {
        hits,
        advisory: Vec::new(),
        found: Found::Note,
        failed: None,
    }
}

/// Which advisories an empty corpus answer earns. Separated from the rendering so the REASONS are
/// testable without reading prose, and so both surfaces reason identically about them.
fn advise_on_empty(pattern: &str, opts: &GrepOpts) -> Vec<Advisory> {
    // `fixed:true` is only sound advice for a pattern with no regex syntax in it. Told
    // unconditionally, it is a trap, and the trap was observed: a 4b reader that got this nudge for
    // `R750` answered with `R750|Dell|PowerEdge` AND `fixed:true`, which searches for that whole
    // string including the pipes — a pattern that cannot match anything, ever.
    let has_regex_syntax =
        !opts.fixed && pattern.contains(['|', '*', '+', '?', '[', '(', '{', '\\', '^', '$']);
    let fixed = if has_regex_syntax {
        Advisory::WarnOffFixedTrue
    } else {
        Advisory::OfferFixedTrue
    };
    // A pattern that spans with `.`+quantifier while `multiline` is off is not over-specific: `.`
    // stops at the end of a line (`dot_matches_new_line(opts.multiline)`, see `grep::build_regex`),
    // and a chunk is a whole page or section, so the two halves sit on different lines. Measured on
    // captured runs: 1661 grep calls over two corpora never set `multiline` once, and 52-63% of the
    // `.*` proximity patterns came back empty. Naming the real cause first matters because the
    // generic nudge tells the model to DROP the `.*` — the one change that cannot fix it.
    if !opts.multiline && (pattern.contains(".*") || pattern.contains(".+")) {
        vec![Advisory::DotStopsAtEndOfLine, fixed]
    } else {
        vec![Advisory::TooSpecific, fixed]
    }
}

/// How many matched documents one grep call may `stat` to check freshness.
///
/// `search` needs no such cap: retrieval is ranked and limited, so its pool is bounded by
/// `MAX_SEARCH_LIMIT`. Grep is exhaustive by nature — a broad pattern matches as many documents as
/// the corpus holds — and a stat is 52 ms on the measured share, so an unbounded sweep would spend
/// minutes on a call whose budget is seconds. The same ceiling the search face already lives with.
/// Past it, hits are served as last indexed and the answer says so.
const FRESHNESS_SWEEP_CAP: usize = 200;

/// How much of a match set one call checked against disk, when it could not check all of it.
struct SweepLimit {
    checked: usize,
    matched: usize,
}

/// Grep, then repair the documents it matched whose text has moved on disk, then grep again.
///
/// Returns the hits and, when the match set exceeded [`FRESHNESS_SWEEP_CAP`], `(checked, matched)`
/// for the advisory.
///
/// ONE round, where `search` takes up to three. A search re-sweeps because refreshed text can
/// change the RANKING, so the pool it would serve is not the pool it fetched; grep does not rank,
/// so a second sweep would only find documents a continuous writer touched between the two, and
/// chasing that is what the round cap exists to stop.
///
/// Nothing is DROPPED, which is where this parts company with `search`'s drop rule. A search can
/// discard a hit it could not refresh because it has others; discarding a grep match would say "the
/// string is not in the corpus" about a string that is in the text — a worse answer than serving the
/// text we have and saying when we could not check it.
fn refresh_then_grep(
    idx: &DocIndex,
    pattern: &str,
    opts: &GrepOpts,
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> anyhow::Result<(Vec<crate::grep::GrepHit>, Option<SweepLimit>)> {
    let hits = crate::grep::grep(idx, pattern, opts)?;
    if hits.is_empty() || refresher.budget.is_zero() {
        // A zero budget is the recovery probe's path: it cannot wait, so it must not pay for a
        // measurement it could not act on — the same rule `fresh_pool` states for search.
        return Ok((hits, None));
    }
    let mut docs: Vec<String> = Vec::new();
    for h in &hits {
        if !docs.iter().any(|d| d == &h.path) {
            docs.push(h.path.clone());
        }
    }
    let matched = docs.len();
    let unchecked = (matched > FRESHNESS_SWEEP_CAP).then_some(SweepLimit {
        checked: FRESHNESS_SWEEP_CAP,
        matched,
    });
    docs.truncate(FRESHNESS_SWEEP_CAP);

    let stale = refresher.worker.stale_among(&docs);
    if stale.is_empty() {
        return Ok((hits, unchecked));
    }
    refresher.worker.submit_and_wait(
        crate::index::worker::Job::Documents(stale),
        crate::index::worker::Priority::Urgent,
        refresher.budget,
    );
    // A reload that fails leaves the hits we already have, which is the answer we would have given
    // anyway — the refresh is best-effort, the match is not.
    if idx.reload().is_err() {
        return Ok((hits, unchecked));
    }
    Ok((crate::grep::grep(idx, pattern, opts)?, unchecked))
}

/// Everything a grep call found, as data. Both surfaces call this; neither decides what the other
/// says.
#[cfg_attr(not(feature = "notebook"), allow(unused_variables))] // `root` is the notebook probe's
pub fn answer(
    root: &std::path::Path,
    idx: &DocIndex,
    pattern: &str,
    opts: &GrepOpts,
    trace: &TraceLog,
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> GrepAnswer {
    #[cfg(feature = "notebook")]
    if let Some(p) = opts.path.as_deref() {
        if looks_like_notebook_path(p) {
            if let Ok((rel, body)) = crate::notebook::read_note(root, idx, p) {
                trace.log(
                    "grep",
                    json!({ "notebook": p, "pattern": pattern }),
                    json!({ "notebook": rel }),
                );
                return note_answer(rel, &body, pattern, opts);
            }
        }
    }
    let rejected = |e: String| GrepAnswer {
        hits: Vec::new(),
        advisory: vec![Advisory::Rejected(e)],
        found: Found::Corpus,
        failed: None,
    };
    // Probe whether the query itself compiles first, because the core flattens that and the index
    // walk into one `Err`: a pattern (or `glob`/`scope` filter) the engines refuse is a rejected
    // query the caller can rewrite, so it stays content — only what survives this probe is a
    // broken store.
    if let Err(e) = crate::grep::query_compiles(pattern, opts) {
        return rejected(e.to_string());
    }
    match refresh_then_grep(idx, pattern, opts, refresher) {
        Ok((hits, unchecked)) => {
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
            // Zero matches is an answer: the string is not in the corpus. Content, with advice.
            let advisory = if hits.is_empty() {
                advise_on_empty(pattern, opts)
            } else {
                match unchecked {
                    Some(SweepLimit { checked, matched }) => {
                        vec![Advisory::FreshnessNotCheckedBeyond { checked, matched }]
                    }
                    None => Vec::new(),
                }
            };
            GrepAnswer {
                hits,
                advisory,
                found: Found::Corpus,
                failed: None,
            }
        }
        // The query compiled (probed above), so this is the index walk failing — broken, and no
        // rephrasing helps.
        Err(e) => GrepAnswer {
            hits: Vec::new(),
            advisory: Vec::new(),
            found: Found::Corpus,
            failed: Some(format!("grep error: {e}")),
        },
    }
}

/// The answer as a model reads it: hits grouped under one `path#ord` heading per chunk, and the
/// advisories spelled out.
///
/// These sentences were selected against measured failures (see [`advise_on_empty`]), so they are
/// reproduced here verbatim rather than rephrased — `tests/tool_answer_characterisation.rs` pins
/// them from outside the crate for exactly that reason.
pub fn render_for_agent(a: &GrepAnswer) -> String {
    if let Some(e) = a.rejection() {
        // A REJECTED QUERY, not a broken store: it names the two things the caller can change
        // about its next call. Erroring on a fixable pattern is what makes a small model loop
        // instead of rewriting it.
        return format!(
            "grep error: {e}\nThat pattern failed as a regex. Set fixed:true to match it as a \
             literal string, or simplify it to one or two distinctive words."
        );
    }
    if let Found::Note = a.found {
        // A note's own shape, kept as it was: one line per hit, against a fixed `#1`.
        if a.hits.is_empty() {
            return "(no matches)".to_string();
        }
        return a
            .hits
            .iter()
            .map(|h| format!("{}:#{}: {}", h.path, h.ord, h.line))
            .collect::<Vec<_>>()
            .join("\n");
    }
    if !a.hits.is_empty() {
        let mut out = render_grouped(&a.hits);
        // The only advisory that belongs on a NON-empty answer: every other one explains emptiness.
        // It goes here rather than in `render_for_pipe`, which must stay byte-for-byte
        // grep-compatible for a shell pipeline.
        if let Some((checked, matched)) = a.advisory.iter().find_map(|x| match x {
            Advisory::FreshnessNotCheckedBeyond { checked, matched } => Some((*checked, *matched)),
            _ => None,
        }) {
            out.push_str(&format!(
                "\n\n⚠ {matched} documents matched; the first {checked} by match order were \
                 checked against disk, the rest are served as they were last indexed"
            ));
        }
        return out;
    }
    let literally = if a.advisory.contains(&Advisory::WarnOffFixedTrue) {
        " Do NOT add fixed:true to this pattern — it would search for the regex characters \
         themselves; drop the alternation and grep ONE term instead."
    } else {
        " If you meant your text literally, set fixed:true."
    };
    if a.advisory.contains(&Advisory::DotStopsAtEndOfLine) {
        format!(
            "(no matches) — the pattern matched no line, and it spans with `.`, which STOPS at the \
             end of a line. A chunk is a whole page or section, so the parts you are joining are \
             probably on DIFFERENT lines: retry this same pattern with multiline:true. If that is \
             still empty, the pattern is too specific — try ONE or two distinctive \
             words.{literally}"
        )
    } else {
        format!(
            "(no matches) — the pattern matched no line. It is likely too specific: try ONE or two \
             distinctive words, not a long regex with .* or | alternations.{literally} Fall back \
             to search (morphology-aware BM25) when you don't know the exact string."
        )
    }
}

/// The answer as a shell reads it: one `path#ord: line` per hit and nothing else, because whatever
/// is on the other side of the pipe is parsing it. Advisories and failures are the caller's to
/// report out of band — see [`GrepAnswer::rejection`].
pub fn render_for_pipe(a: &GrepAnswer) -> String {
    a.hits
        .iter()
        .map(|h| h.display_line())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Hits grouped under one `path#ord` heading per chunk: `: ` prefixes a match, `- ` a context
/// line, and a run of blank context lines collapses to one.
///
/// Measured on one real reply before this grouping existed: 2268 of 3398 characters — 66.7% — were
/// the `path#ord` prefix repeated on every line. A `-c`/`count` answer stays flat, because there is
/// one number per chunk and no lines to group.
pub fn render_grouped(hits: &[GrepHit]) -> String {
    crate::grep::render_grouped(hits)
}

/// The tool as the MCP server and the eval harness call it: the agent rendering, with the
/// error flag set only for a broken store.
pub fn grep(
    root: &std::path::Path,
    idx: &DocIndex,
    pattern: &str,
    opts: &GrepOpts,
    trace: &TraceLog,
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> ToolOut {
    let a = answer(root, idx, pattern, opts, trace, refresher);
    match &a.failed {
        Some(e) => tool_failure(e.clone()),
        None => tool_answer(render_for_agent(&a)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::trace::TraceLog;

    use crate::tools::testdata::*;

    /// A refresher that cannot wait, so `refresh_then_grep` returns before any `stat`. These
    /// fixtures index nothing on disk, so there is no staleness to find and nothing to measure.
    fn noref() -> crate::retrieve::rerank::Refresher<'static> {
        static W: std::sync::OnceLock<crate::index::worker::Worker> = std::sync::OnceLock::new();
        let w = W.get_or_init(|| {
            let p = std::path::Path::new(".");
            crate::index::worker::Worker::inline(
                crate::index::worker::single_root(p),
                p.to_path_buf(),
            )
        });
        crate::retrieve::rerank::Refresher {
            worker: w,
            budget: std::time::Duration::ZERO,
        }
    }

    /// A pattern the engines refuse is a REJECTED QUERY, not a broken store: the reply names what
    /// to change about the next call (`fixed:true`, the glob syntax), so it stays content.
    /// Erroring on a fixable pattern is what makes a small model loop instead of rewriting it.
    ///
    /// Both arms used to be flattened together with the real store failures — `grep` returned one
    /// `Err` for a bad regex and for an index that would not walk, and `glob_docs` likewise — so
    /// this is what the `query_compiles`/`compile_glob` probes buy.
    /// What `search` has had since the indexing worker landed and `grep` has not: a hit whose
    /// document changed on disk is served from the CURRENT text, not the indexed one.
    ///
    /// The candidate still comes from the stale index, and that limitation is shared — an edit that
    /// INTRODUCES the pattern is invisible to both tools, because the old text does not match it.
    /// What must not happen is the case this test pins: a document the stale text already matches,
    /// reported with text that no longer exists on disk.
    #[test]
    fn grep_serves_the_current_text_of_a_document_edited_on_disk() {
        let c = tempfile::tempdir().unwrap();
        std::fs::write(c.path().join("a.md"), "# A\n\nalpha beta\n").unwrap();
        let roots = crate::index::worker::single_root(c.path());
        crate::index::store::index_dir_at(&roots, c.path(), true).unwrap();

        // In place: the directory's mtime does not move, so nothing but a per-document check can
        // see this.
        std::fs::write(c.path().join("a.md"), "# A\n\nalpha gamma\n").unwrap();

        let i = DocIndex::open_or_create_at(&roots, c.path()).unwrap();
        // A REAL refresher over this corpus, unlike `noref()`: the budget is what lets the sweep
        // happen at all, and the staleness is on disk here rather than absent as in the fixtures.
        let worker = crate::index::worker::Worker::inline(roots, c.path().to_path_buf());
        let out = grep(
            c.path(),
            &i,
            "alpha",
            &GrepOpts::default(),
            &TraceLog::disabled(),
            &crate::retrieve::rerank::Refresher {
                worker: &worker,
                budget: crate::index::worker::search_refresh_budget(),
            },
        );
        assert!(
            out.text.contains("gamma"),
            "grep must serve the text on disk: {}",
            out.text
        );
        assert!(
            !out.text.contains("beta"),
            "and not the indexed text it replaced: {}",
            out.text
        );
    }

    #[test]
    fn a_rejected_grep_pattern_stays_content_not_an_error() {
        let (d, i) = idx();
        let t = TraceLog::disabled();

        // An unbalanced group: no `fixed` flag, so it goes to the regex engine as written.
        let out = grep(d.path(), &i, "(", &GrepOpts::default(), &t, &noref());
        assert!(!out.error, "a rewritable pattern is guidance: {}", out.text);
        assert!(out.text.contains("fixed:true"), "{}", out.text);
    }
    #[test]
    fn grep_trace_logs_distinct_paths() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("doc_a.md"), b"# A\nalpha beta calibration\n").unwrap();
        std::fs::write(d.path().join("doc_b.md"), b"# B\ngamma delta\n").unwrap();
        crate::index::store::index_dir(d.path(), true).unwrap();
        let i = DocIndex::open_or_create(d.path()).unwrap();
        let tlog = TraceLog::to_dir(d.path());
        let _ = grep(
            d.path(),
            &i,
            "calibration",
            &GrepOpts::default(),
            &tlog,
            &noref(),
        );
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
            &noref(),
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
            &noref(),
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
            &noref(),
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
            &noref(),
        )
        .text;
        assert!(
            !hit.contains("no matches"),
            "the advice the miss gave must actually work: {hit}"
        );
    }
    #[test]
    fn grep_renders_a_heading_per_chunk_and_reports_a_miss() {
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
            &noref(),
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
            &noref(),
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
        assert!(
            !grep(
                d.path(),
                &i,
                "nomatchzzz",
                &crate::grep::GrepOpts::default(),
                &t,
                &noref(),
            )
            .error,
            "zero matches is an answer, not a failure"
        );
    }
    #[cfg(feature = "notebook")]
    #[test]
    fn grep_matches_lines_in_a_notebook_file() {
        // Only this test builds a chunk by hand, and it is notebook-gated — so its imports live
        // here rather than in the preamble, where they would be unused in a build without the
        // feature.
        use crate::model::Chunk;
        use std::path::PathBuf;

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
        let out = grep(
            dir.path(),
            &idx,
            "63",
            &opts,
            &TraceLog::disabled(),
            &noref(),
        )
        .text;
        assert!(
            out.contains("63"),
            "notebook grep should find the line; got: {out}"
        );
        assert!(
            !out.contains("no document indexed"),
            "must not error on a notebook path"
        );
        // a non-matching pattern still renders "(no matches)", not an index error
        let none = grep(
            dir.path(),
            &idx,
            "nomatchzzz",
            &opts,
            &TraceLog::disabled(),
            &noref(),
        );
        assert_eq!(none.text, "(no matches)");
        assert!(!none.error, "a notebook grep with no match is an answer");
    }

    /// The advisories are DATA, so what an empty answer earns can be asserted without reading a
    /// sentence. The wording is pinned separately, from outside the crate, in
    /// `tests/tool_answer_characterisation.rs`.
    #[test]
    fn an_empty_answer_earns_named_advisories_not_prose() {
        let plain = GrepOpts::default();
        assert_eq!(
            advise_on_empty("rhinoceros", &plain),
            vec![Advisory::TooSpecific, Advisory::OfferFixedTrue],
            "a literal pattern is offered the literal flag"
        );
        assert_eq!(
            advise_on_empty("R750|Dell", &plain),
            vec![Advisory::TooSpecific, Advisory::WarnOffFixedTrue],
            "a pattern carrying regex syntax is warned OFF it"
        );
        assert_eq!(
            advise_on_empty("brake.*aluminium", &plain),
            vec![Advisory::DotStopsAtEndOfLine, Advisory::WarnOffFixedTrue],
            "a spanning pattern is told the real cause first"
        );
        let multiline = GrepOpts {
            multiline: true,
            ..GrepOpts::default()
        };
        assert_eq!(
            advise_on_empty("brake.*aluminium", &multiline),
            vec![Advisory::TooSpecific, Advisory::WarnOffFixedTrue],
            "with multiline already on, the line boundary is not the cause"
        );
        let fixed = GrepOpts {
            fixed: true,
            ..GrepOpts::default()
        };
        assert_eq!(
            advise_on_empty("R750|Dell", &fixed),
            vec![Advisory::TooSpecific, Advisory::OfferFixedTrue],
            "already literal, so the metacharacter warning does not apply"
        );
    }

    /// A pipe is parsed by whatever is on the other side of it, so the pipe rendering carries hits
    /// and nothing else — no heading, no advisory, no summary.
    #[test]
    fn the_pipe_rendering_is_hits_and_nothing_else() {
        let (d, i) = idx();
        let t = TraceLog::disabled();
        let a = answer(d.path(), &i, "timeout", &GrepOpts::default(), &t, &noref());
        let body = render_for_pipe(&a);
        assert!(
            body.lines().all(|l| l.starts_with("MODULE.pdf#1")),
            "every line leads with its own chunk ref: {body}"
        );
        assert_eq!(body.lines().count(), a.hits.len());
        assert_eq!(a.match_and_file_count(), (1, 1));

        let empty = answer(
            d.path(),
            &i,
            "nomatchzzz",
            &GrepOpts::default(),
            &t,
            &noref(),
        );
        assert_eq!(
            render_for_pipe(&empty),
            "",
            "an empty answer prints nothing"
        );
        assert!(
            !empty.advisory.is_empty(),
            "while the advisory is still there for whoever wants it"
        );
        assert!(empty.rejection().is_none(), "nothing was refused");

        let refused = answer(d.path(), &i, "(", &GrepOpts::default(), &t, &noref());
        assert!(
            refused.rejection().is_some(),
            "a refused pattern is reportable out of band"
        );
        assert!(refused.failed.is_none(), "and is not a store failure");
    }
}
