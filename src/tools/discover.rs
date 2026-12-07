//! The `glob` and `fd` tools: what documents and folders the corpus holds.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

/// What a `glob` reply appends when it has no paths to show — on an empty result and on a pattern
/// the matcher refused alike, since in both cases the next call is the agent's to fix.
const GLOB_SYNTAX_HINT: &str = " — ripgrep -g glob syntax: use * or **/* or *.{pdf,md}; matches PATHS not content; use search or grep for text";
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use crate::tools::testdata::*;
    use crate::trace::TraceLog;
    use std::path::PathBuf;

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

    /// Both halves of the rule this module owes, each for its own tool: an empty answer and a
    /// rejected input are CONTENT. `glob`'s half moved here from the test that used to assert it
    /// for three tools at once; `fd`'s half never existed — of the five tools that return
    /// `ToolOut`, it was the only one whose empty answer nothing pinned.
    #[test]
    fn an_empty_or_rejected_glob_is_content_not_an_error() {
        let (_d, i) = idx();
        let t = TraceLog::disabled();

        let out = glob(&i, "*nomatchzzz*", &t);
        assert!(!out.error, "an empty mask is an answer: {}", out.text);
        assert!(out.text.starts_with("(no documents match"), "{}", out.text);

        // An unclosed character class: globset refuses it, and the refusal is guidance.
        let out = glob(&i, "a[", &t);
        assert!(!out.error, "a rewritable glob is guidance: {}", out.text);
        assert!(out.text.contains("glob syntax"), "{}", out.text);

        assert!(
            glob(&i, "*MODULE*", &t)
                .text
                .contains("MODULE.pdf  (1 chunks)"),
            "and a hit still renders one document per line"
        );
    }

    #[test]
    fn an_empty_fd_is_content_not_an_error() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("doc.md"),
            b"# Doc

body
",
        )
        .unwrap();
        let roots = vec![crate::root::Root {
            label: String::new(),
            path: d.path().to_path_buf(),
        }];
        crate::index::store::ensure_fresh_at(&roots, d.path()).unwrap();
        let i = DocIndex::open_or_create_at(&roots, d.path()).unwrap();

        let flags = crate::fdq::Flags {
            pattern: Some("nomatchzzz".into()),
            ..Default::default()
        };
        let out = fd(&i, &roots, d.path(), &flags, &TraceLog::disabled());
        assert!(!out.error, "nothing matching is an answer: {}", out.text);
        assert!(out.text.starts_with("(nothing matched"), "{}", out.text);
    }
}
