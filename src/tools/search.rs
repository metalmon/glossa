//! The `search` tool: BM25 retrieval, answered as data and rendered per audience.
//!
//! Like `grep`, this answers with DATA — hits, the match profile, and what happened to the pool —
//! and [`render_for_agent`] is one way of saying it. The command line renders the same answer its
//! own way (a table in a terminal, grep-compatible lines in a pipe) instead of entering retrieval
//! a second time: before this it called `retrieve::rerank::retrieve` directly and recomputed the
//! match profile itself, which is two call sites agreeing by hand.
//!
//! `kb search --scan` is deliberately NOT here: it walks the filesystem with no index at all, so
//! there is no shared answer to render. Inventing a tool for it would be inventing a seam.

use super::*;
use crate::retrieve::rerank::RerankInfo;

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

/// What a search call found, before anybody decides how to say it.
pub struct SearchAnswer {
    pub hits: Vec<RankedHit>,
    /// Per-query corpus presence for the terms that were typed: a property of the QUERY against
    /// the corpus, not of any hit, which is why it is one paragraph and not a column.
    pub match_profile: Option<String>,
    /// What happened to the candidate pool. `None` when the store failed.
    pub rerank: Option<RerankInfo>,
    /// The store could not be opened, searched, or the query could not be turned into something
    /// runnable. The only error case: zero hits is an answer, not a failure.
    pub failed: Option<String>,
}

/// BM25 search (optionally scoped), routed through the config-gated rerank stage
/// (`retrieve::rerank::retrieve`): with no `[rerank]` config under `glossa_dir` this is plain BM25;
/// with it configured, the hits carry the rerank score. `scope` (when `Some`) is the friendly
/// "restrict to one document" filter (bare path or glob) — a SEPARATE, ANDed filter alongside the
/// raw ripgrep `glob`, not a replacement for it.
#[allow(clippy::too_many_arguments)]
pub fn answer(
    idx: &DocIndex,
    glossa_dir: &std::path::Path,
    query: &str,
    limit: usize,
    glob: Option<&str>,
    file_type: Option<&str>,
    trace: &TraceLog,
    scope: Option<&str>,
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> SearchAnswer {
    match crate::retrieve::rerank::retrieve(
        idx,
        glossa_dir,
        query,
        limit.max(1),
        glob,
        file_type,
        scope,
        refresher,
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
            SearchAnswer {
                match_profile: idx.match_profile(query).render(),
                hits,
                rerank: Some(info),
                failed: None,
            }
        }
        Err(e) => SearchAnswer {
            hits: Vec::new(),
            match_profile: None,
            rerank: None,
            failed: Some(format!("search error: {e}")),
        },
    }
}

/// The answer as a model reads it: one `path#n · label · snippet` per hit, or `(no results)`, then
/// the match profile as its own paragraph.
pub fn render_for_agent(a: &SearchAnswer) -> String {
    // Zero hits is an ANSWER, not a failure: the caller asked whether the corpus says something
    // and learned that it does not.
    let dropped = a.rerank.as_ref().map_or(0, |r| r.dropped_stale);
    let body = if a.hits.is_empty() {
        if dropped > 0 {
            // Emptied by DROPPING, not by finding nothing. The agent must not be told the corpus is
            // silent on its query when matches were found and discarded — that is a different
            // defect from omitting a caveat, and `mcp.rs` reads this case to suppress the
            // graph-recovery pointer.
            format!(
                "(no results that could be served: {dropped} match(es) were found but their                  documents changed on disk and could not be re-indexed in time — try again)"
            )
        } else {
            "(no results)".to_string()
        }
    } else {
        a.hits
            .iter()
            .map(|h| h.display_line())
            .collect::<Vec<_>>()
            .join(
                "
",
            )
    };
    // The match profile follows the hit list (or the `(no results)` sentinel) once per query,
    // never per hit — see `DocIndex::match_profile`.
    match &a.match_profile {
        Some(profile) => format!(
            "{body}

{profile}"
        ),
        None => body,
    }
}

/// The tool as the MCP server and the eval harness call it: the agent rendering plus the hits,
/// with the error flag set only for a broken store.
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
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> (ToolOut, Vec<RankedHit>) {
    let a = answer(
        idx, glossa_dir, query, limit, glob, file_type, trace, scope, refresher,
    );
    match &a.failed {
        Some(e) => (tool_failure(e.clone()), Vec::new()),
        None => {
            let body = render_for_agent(&a);
            (tool_answer(body), a.hits)
        }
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

    /// A real refresher over an inline worker on the fixture's own directory. There is no opt-out
    /// by design, and the fixture indexes nothing on disk, so `stale_among` answers nothing.
    fn test_refresher(dir: &std::path::Path) -> crate::index::worker::Worker {
        crate::index::worker::Worker::inline(
            crate::index::worker::single_root(dir),
            dir.to_path_buf(),
        )
    }

    /// The last row of the drop rule. A result emptied by DROPPING must not render "(no results)":
    /// `mcp.rs` fires the graph-recovery pointer on an empty result, so that text would tell the
    /// agent the corpus holds nothing on a query where matches were found and discarded. Telling an
    /// agent a falsehood is a different defect from omitting a caveat.
    #[test]
    fn a_result_emptied_by_dropping_says_so_instead_of_reporting_no_results() {
        let emptied = SearchAnswer {
            hits: Vec::new(),
            match_profile: None,
            rerank: Some(crate::retrieve::rerank::RerankInfo {
                reranked: false,
                pool: 0,
                fallback: None,
                dropped_stale: 2,
            }),
            failed: None,
        };
        let body = render_for_agent(&emptied);
        assert!(
            body.contains("2 match(es) were found") && body.contains("changed on disk"),
            "it says WHY it is empty: {body}"
        );
        assert!(
            !body.starts_with("(no results)"),
            "and does not claim the corpus is silent: {body}"
        );

        let genuinely_empty = SearchAnswer {
            rerank: Some(crate::retrieve::rerank::RerankInfo {
                reranked: false,
                pool: 0,
                fallback: None,
                dropped_stale: 0,
            }),
            ..emptied
        };
        assert!(
            render_for_agent(&genuinely_empty).starts_with("(no results)"),
            "a genuinely empty result is unchanged"
        );
    }

    /// Zero results is an ANSWER: the agent asked whether the corpus holds something and learned
    /// that it does not. The regression guard for the line above — the `isError` flag must not
    /// leak from the broken arms onto the empty ones.
    #[test]
    fn an_empty_search_is_content_not_an_error() {
        let (_d, i) = idx();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no [rerank] -> plain BM25

        let (out, hits) = search(
            &i,
            gd.path(),
            "nonexistentzzz",
            10,
            None,
            None,
            &t,
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
        );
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
    }
    #[test]
    fn search_renders_numbered_or_empty() {
        let (_d, i) = idx();
        let t = TraceLog::disabled();
        let gd = tempfile::tempdir().unwrap(); // no [rerank] -> plain BM25
        let (body, hits) = search(
            &i,
            gd.path(),
            "timeout",
            10,
            None,
            None,
            &t,
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
        );
        assert_eq!(hits.len(), 1);
        assert!(body.text.starts_with("MODULE.pdf#1") && body.text.contains("timeout"));
        // BEHAVIOUR CHANGE: a match profile paragraph now follows the hit list (or the
        // "(no results)" sentinel below) on every search — see `DocIndex::match_profile`.
        assert!(body.text.contains("match profile"), "{}", body.text);
        let (empty, _) = search(
            &i,
            gd.path(),
            "nonexistentzzz",
            10,
            None,
            None,
            &t,
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
        );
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
        let (body, hits) = search(
            &i,
            gd.path(),
            "timeout",
            5,
            None,
            None,
            &t,
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
        );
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
        let (_all_body, all_hits) = search(
            &i,
            gd.path(),
            "timeout",
            10,
            None,
            None,
            &t,
            None,
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
        );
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
            &crate::retrieve::rerank::Refresher {
                worker: &test_refresher(gd.path()),
                budget: std::time::Duration::from_millis(0),
            },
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
