//! The `grep` tool: an exact-string search over chunk text and notebook notes.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::trace::TraceLog;

    use crate::tools::testdata::*;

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
}
