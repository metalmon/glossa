//! The `search` tool: BM25 retrieval rendered for a caller.
//!
//! Moved out of `mod.rs` unchanged; the shared helpers it uses
//! stay in the parent and arrive through `use super::*`.

use super::*;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::store::DocIndex;
    use crate::model::Chunk;
    use crate::trace::TraceLog;
    use std::path::PathBuf;

    use crate::tools::testdata::*;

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
