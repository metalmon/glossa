//! Reader-recovery responses shared by the MCP server (`mcp::apply_signals`) and the eval agent
//! loop, so a GOVERNED reasoning reader sees the SAME feedback on a repeat/streak in both surfaces.
//!
//! Detection (what counts as a repeat/streak/plateau) lives in
//! [`crate::tools::retrieval_progress::ReaderSignals`]; this module is the RESPONSE side:
//!   - **repeat** → [`next_best_action`]: fan the fixated term across the complementary tools and
//!     return their non-empty results — concrete alternatives instead of the same dead body.
//!   - **streak** → [`unproductive_steer`]: a short neutral-ish steer that the last few varied
//!     calls surfaced nothing new.
//!   - (**plateau** stays a neutral observation emitted by `ReaderSignals` itself.)
//!
//! Relocated from `kb-eval`'s `backend::glossa_tools` so both callers share ONE implementation
//! (previously the eval loop owned these and the MCP server only had bare markers — the two
//! surfaces disagreed on what a stuck reader saw). The eval side now delegates here.

use crate::graph::store::GraphStore;
use crate::index::store::DocIndex;
use crate::tools::ChainSpec;
use crate::trace::TraceLog;
use serde_json::Value;

/// Steer fed back when the reader has strung together `STREAK_K` calls that each surfaced nothing
/// NEW — even though the calls themselves varied (different tool/args). This is the over-search
/// spiral an exact-repeat dedup does not catch: many different probes landing on already-seen
/// ground. Fires once per streak (the caller resets its counter after using this).
pub fn unproductive_steer(_name: &str) -> String {
    "(no new information) Your last few calls surfaced nothing new — more searching the same way \
     won't help. Commit your best SPECIFIC answer from what you've already found, or change \
     approach fundamentally (a different entity or relation) — do not just rephrase the same query."
        .to_string()
}

/// Fallback when a repeated call has no clean fan-out term (an id/path/SQL repeat) or nothing
/// complementary comes back.
pub fn repeat_nudge(name: &str) -> String {
    format!(
        "(skipped) You already called `{name}` with these exact arguments — its result is above and \
         rerunning returns the same thing. Try a DIFFERENT tool, or change the arguments/query."
    )
}

/// The free-text intent a repeated call fixated on. Only the two text lookups give a clean term to
/// fan out; ids/paths/SQL give none, so those callers fall back to [`repeat_nudge`]. Parses the raw
/// tool args (the eval loop's `Value` shape); the MCP server passes the typed term directly to
/// [`next_best_action`] instead.
pub fn repeated_term(name: &str, args: &Value) -> Option<String> {
    let key = match name {
        "glossary" => "name",
        "search" => "query",
        _ => return None,
    };
    let t = args.get(key)?.as_str()?.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// A tool body that carries no usable result — a miss. Cheap heuristic (real relevance scoring is a
/// systemic follow-up's job).
fn looks_empty(body: &str) -> bool {
    let b = body.trim().to_lowercase();
    b.len() < 8
        || b.contains("no matches")
        || b.contains("not found")
        || b.contains("no results")
        || b.contains("(none")
        || b.contains("unavailable")
}

/// Shortest token length that counts as a shared word between a query and a graph body.
///
/// Three characters match far too much in Russian (prepositions, endings, fragments of unrelated
/// words), and the whole point of this filter is to separate a real hit from topical drift.
const POINTER_MIN_TOKEN: usize = 4;

/// How many lines of the `glossary` body the pointer carries. Enough to show what was found,
/// short enough that a zero-result reply stays a zero-result reply.
const POINTER_MAX_LINES: usize = 4;

/// A pointer at the reasoning graph for a `search` that found nothing in the TEXT, or `None` when
/// the graph has nothing worth pointing at.
///
/// **Why it is this narrow.** Measured on captured runs over two corpora (kb-notes, kb-abac):
///
/// * Zero results is a `grep` phenomenon (37-57% of calls), not a `search` one (0.5-9%). Fanning
///   out on `grep` would fire constantly, and its patterns are regexes — a flag value with an `=`
///   in it, a date with `.*` between the parts — that mean nothing to a label index, which is also
///   why `repeated_term` already refuses every tool but `search`/`glossary`.
/// * `glossary` comes back non-empty for 88-96% of zero-result queries, which sounds like an
///   oracle and is not: a control of 20 real words certainly absent from each corpus (giraffes,
///   borscht, Swan Lake) ALSO came back non-empty 10-12 times out of 20, every one of them
///   carrying reasoning nodes. Non-emptiness alone is close to worthless.
/// * What separates signal from that drift is a shared word: requiring a reasoning hit to share a
///   token of [`POINTER_MIN_TOKEN`]+ characters with the query scored 40-50% on real zero-result
///   queries against a 10-30% floor on the off-topic control. That filter is the whole mechanism
///   here. A gibberish control (60 random strings per corpus) was already 0/60, so nonsense was
///   never the risk — plausible-but-unrelated vocabulary was.
/// * The `edges_labeled` `LIKE '%…%'` probe that [`next_best_action`] also runs is deliberately NOT
///   used: it rescued 0-3 queries the label index missed and owned the entire latency tail — up to
///   14.9 s on a corpus with ~25k SIMILAR edges, against a 0.09-0.48 s median for this one.
///
/// The wording stays a pointer, never a claim: at these rates the entries may well be unrelated,
/// and the caller is told so rather than being sent off confident.
pub fn graph_pointer_for_empty_search(
    idx: &DocIndex,
    graph: Option<&GraphStore>,
    spec: &ChainSpec,
    query: &str,
    trace: &TraceLog,
) -> Option<String> {
    let g = graph?;
    let body = crate::tools::glossary(idx, g, query, spec, trace, None, None, None);
    if looks_empty(&body) {
        return None;
    }
    if !shares_a_word(query, &body) {
        return None;
    }
    let mut lines: Vec<&str> = body.lines().take(POINTER_MAX_LINES).collect();
    lines.retain(|l| !l.trim().is_empty());
    Some(format!(
        "\n\n[graph] nothing in the text, but the reasoning graph has entries naming this. They may \
         be unrelated — check before relying on them, or call `glossary` for the full chain:\n{}",
        lines.join("\n")
    ))
}

/// Do `query` and `body` share a word of [`POINTER_MIN_TOKEN`]+ characters? Compared lowercased on
/// alphanumeric runs, so punctuation and case never decide it.
fn shares_a_word(query: &str, body: &str) -> bool {
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() >= POINTER_MIN_TOKEN)
            .map(|w| w.to_string())
            .collect()
    };
    let hay = words(body);
    words(query).iter().any(|w| hay.contains(w))
}

/// Next-best-action on a stuck (repeated) call: the model re-issued `name` with the same `term`, so
/// re-running is a dead end. Fan `term` across the COMPLEMENTARY tools (the ones it did NOT just
/// call) and return their non-empty results fused — concrete alternatives instead of the same dead
/// result. Falls back to [`repeat_nudge`] when nothing complementary comes back. Graph-backed
/// candidates (glossary/sql) are skipped when no graph is present.
#[allow(clippy::too_many_arguments)]
pub fn next_best_action(
    name: &str,
    term: &str,
    idx: &DocIndex,
    glossa_dir: &std::path::Path,
    graph: Option<&GraphStore>,
    spec: &ChainSpec,
    trace: &TraceLog,
    refresher: &crate::retrieve::rerank::Refresher<'_>,
) -> String {
    let mut out = format!(
        "(skipped) You already called `{name}` twice with the same arguments — that is a dead end. \
         Here is what the OTHER tools return for \"{term}\"; use one of these or change your query:\n"
    );
    let mut any = false;
    let fold = |tool: &str, body: &str, any: &mut bool, out: &mut String| {
        let body = body.trim();
        if body.is_empty() || looks_empty(body) {
            return;
        }
        *any = true;
        let snip: String = body.chars().take(600).collect();
        out.push_str(&format!("\n[{tool}]\n{snip}\n"));
    };
    if name != "search" {
        let (out_s, _) = crate::tools::search(
            idx, glossa_dir, term, 12, None, None, trace, None, refresher,
        );
        // A search that failed in the store has nothing to recover WITH: folding its error note in
        // would read to the model as a probe that returned text.
        if !out_s.error {
            fold("search", &out_s.text, &mut any, &mut out);
        }
    }
    if let Some(g) = graph {
        if name != "glossary" {
            let body = crate::tools::glossary(idx, g, term, spec, trace, None, None, None);
            fold("glossary", &body, &mut any, &mut out);
        }
        if name != "sql" {
            let t = term.replace('\'', " ");
            let q = format!(
                "SELECT src_label, edge_type, dst_label FROM edges_labeled \
                 WHERE src_label LIKE '%{t}%' OR dst_label LIKE '%{t}%' LIMIT 12"
            );
            let body = crate::tools::sql(idx, g, &q, trace);
            fold("sql", &body, &mut any, &mut out);
        }
    }
    if any {
        out
    } else {
        repeat_nudge(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The shared-word filter IS the mechanism behind the empty-search graph pointer: without it
    /// the pointer fires on plausible-but-unrelated vocabulary roughly half the time (measured
    /// against an off-topic control). Short overlaps must not count — at three characters a
    /// preposition or a word fragment matches almost anything.
    #[test]
    fn shares_a_word_needs_a_real_word_not_a_fragment() {
        assert!(shares_a_word(
            "HART sensor polling",
            "task: Polling sensors over the HART protocol"
        ));
        // Case and punctuation never decide it.
        assert!(shares_a_word("Modbus-RTU!", "modbus rtu gateway setup"));
        // The only overlap is "pro", below POINTER_MIN_TOKEN, so it is not a shared word.
        assert!(!shares_a_word("pro", "protocol exchange"));
        // Plausible but unrelated vocabulary: no shared 4+ token at all.
        assert!(!shares_a_word("giraffes", "Installation of IIoT Libraries"));
    }

    #[test]
    fn repeated_term_extracts_text_intent_only() {
        assert_eq!(
            repeated_term("glossary", &json!({"name":"Acme"})).as_deref(),
            Some("Acme")
        );
        assert_eq!(
            repeated_term("search", &json!({"query":"blue widget"})).as_deref(),
            Some("blue widget")
        );
        // ids/paths/SQL give no clean fan-out term.
        assert_eq!(repeated_term("read", &json!({"path":"a.md#1"})), None);
        assert_eq!(repeated_term("sql", &json!({"sql":"SELECT 1"})), None);
        // empty term is treated as no term.
        assert_eq!(repeated_term("search", &json!({"query":"  "})), None);
    }

    #[test]
    fn steer_and_nudge_mention_the_situation_without_being_a_plateau_directive() {
        assert!(unproductive_steer("search").contains("nothing new"));
        assert!(repeat_nudge("search").contains("already called"));
    }
}
