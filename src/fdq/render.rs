//! Filtering, bounding and the two output formats.
//!
//! The short format is `fd`'s: one key per line and nothing else. Every column of ours lives
//! under `-l`, which here means "the detail we have" — not `ls -l`, since we hold no owner or
//! permission bits and `--exec` does not exist.

use crate::fdq::parse::SizeBound;
use crate::fdq::query::{depth_allows, ext_of, EntryKind, Query, WhenBound};
use crate::fdq::sources::{Entry, Snapshot};
use crate::graph::temporal::epoch_to_rfc3339;
use std::collections::BTreeMap;

/// One answer: the lines to print, how many matches were dropped by `--max-results`, and anything
/// the caller must be told rather than left to infer from a narrowed result.
#[derive(Debug, Default)]
pub struct Answer {
    pub lines: Vec<String>,
    /// The matched doc keys, whichever format `lines` is in — the detail format wraps each key in
    /// columns and markers, and a consumer that wants the keys themselves (the trace's coverage
    /// accounting) must not have to parse them back out.
    pub keys: Vec<String>,
    /// `Some(n)` when `--max-results` cut `n` further matches. Never silent.
    pub truncated: Option<usize>,
    pub notices: Vec<String>,
}

/// Apply a query to a snapshot. Pure: the snapshot already carries every fact, including each
/// entry's label-stripped depth.
pub fn run(q: &Query, s: &Snapshot) -> Answer {
    let counts = folder_doc_counts(&s.entries);
    let mut notices: Vec<String> = Vec::new();
    let mut folders_in_scope = 0usize;
    let mut folders_dropped_by_size = 0usize;
    let mut kept: Vec<&Entry> = Vec::new();

    // `fd` measures depth from the SEARCH PATH, not from the corpus root, so `-d 1` under a scope
    // means "directly inside here". The scope's own depth comes from its folder row when it has
    // one — that row already carries the label-stripped depth, which a string split could not
    // reproduce without the roots. A scope naming nothing that exists answers empty anyway.
    let scope = q
        .path_scope
        .as_deref()
        .map(|sc| sc.trim_end_matches('/'))
        .filter(|sc| !sc.is_empty());
    let scope_depth = scope.map_or(0, |sc| {
        s.entries
            .iter()
            .find(|e| e.key == sc)
            .map_or_else(|| sc.split('/').count(), |e| e.depth)
    });

    for e in &s.entries {
        if let Some(k) = q.kind {
            if e.kind != k {
                continue;
            }
        }
        if let Some(sc) = scope {
            if !in_scope(&e.key, sc) {
                continue;
            }
        }
        // Relative to the search path; 0 IS the search root, which `fd` never prints.
        let depth = e.depth.saturating_sub(scope_depth);
        if depth == 0 || !depth_allows(&q.depth, depth) {
            continue;
        }
        if !q.exts.is_empty()
            && !q
                .exts
                .iter()
                .any(|want| ext_of(&e.key).eq_ignore_ascii_case(want))
        {
            continue;
        }
        if let Some(p) = &q.pattern {
            if !p.matches(&e.key) {
                continue;
            }
        }
        if q.excludes
            .iter()
            .any(|g| crate::glob::path_matches(g, &e.key))
        {
            continue;
        }
        if e.kind == EntryKind::Dir {
            folders_in_scope += 1;
        }
        if let Some(bound) = q.size {
            // A folder has no size in any source. Narrowing to files without saying so is the
            // trap this whole design is written against.
            if e.kind == EntryKind::Dir {
                folders_dropped_by_size += 1;
                continue;
            }
            if !size_allows(bound, e.size) {
                continue;
            }
        }
        if let Some(w) = q.when {
            if !when_allows(w, e.mtime_secs) {
                continue;
            }
        }
        kept.push(e);
    }

    if folders_dropped_by_size > 0 {
        notices.push(format!(
            "-S/--size applies to files: {folders_dropped_by_size} folder row(s) were not \
             considered, because no source holds a folder's size"
        ));
    }
    if q.when.is_some() && folders_in_scope > 0 {
        notices.push(
            "a folder's date is as of the last settled index pass, not now: a directory whose \
             scan did not settle keeps its previous value, and one whose stat failed has none"
                .to_string(),
        );
    }
    // A window that starts after the corpus state was last written cannot be answered from that
    // state: no document changed inside it has been indexed yet, and a thin or empty answer would
    // otherwise read as "nothing changed".
    if let Some(WhenBound::Within(bound)) = q.when {
        if s.as_of_secs != 0 && s.as_of_secs < bound {
            notices.push(format!(
                "the index is older than the window you asked about — its state is as of {}, the \
                 window starts at {}; run `kb index` first, or a document changed inside the \
                 window may not be there yet",
                epoch_to_rfc3339(s.as_of_secs as i64),
                epoch_to_rfc3339(bound as i64)
            ));
        }
    }
    if s.stale {
        notices.push(
            "the index was written by an older schema and has not been migrated: run `kb index`"
                .to_string(),
        );
    }

    let truncated = match q.max_results {
        Some(n) if kept.len() > n => {
            let dropped = kept.len() - n;
            kept.truncate(n);
            Some(dropped)
        }
        _ => None,
    };

    let lines = kept
        .iter()
        .map(|e| {
            if q.details {
                detail_line(e, &counts)
            } else {
                e.key.clone()
            }
        })
        .collect();

    Answer {
        lines,
        keys: kept.iter().map(|e| e.key.clone()).collect(),
        truncated,
        notices,
    }
}

/// `fd`'s second positional: everything at or under a key prefix.
fn in_scope(key: &str, scope: &str) -> bool {
    let scope = scope.trim_end_matches('/');
    scope.is_empty() || key == scope || key.starts_with(&format!("{scope}/"))
}

/// A bound no source can answer rejects the entry — a filter that silently kept unknowns would
/// report files as matching a size they have not got.
fn size_allows(bound: SizeBound, size: Option<u64>) -> bool {
    let Some(n) = size else {
        return false;
    };
    match bound {
        SizeBound::AtLeast(x) => n >= x,
        SizeBound::AtMost(x) => n <= x,
        SizeBound::Exactly(x) => n == x,
    }
}

fn when_allows(w: WhenBound, mtime_secs: Option<u64>) -> bool {
    let Some(t) = mtime_secs else {
        return false;
    };
    match w {
        WhenBound::Within(bound) => t >= bound,
        WhenBound::Before(bound) => t < bound,
    }
}

/// How many documents sit under each folder, at any depth. Nothing in this design returns a total,
/// so without this a caller asking "where is the mass" has to issue one call per folder and count
/// lines. Notes are left out: their keys are the notebook's, not the corpus tree's.
fn folder_doc_counts(entries: &[Entry]) -> BTreeMap<&str, u64> {
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for e in entries
        .iter()
        .filter(|e| e.kind == EntryKind::File && !e.is_note)
    {
        let mut rest = e.key.as_str();
        while let Some(i) = rest.rfind('/') {
            rest = &rest[..i];
            *counts.entry(rest).or_insert(0) += 1;
        }
        *counts.entry("").or_insert(0) += 1;
    }
    counts
}

/// `-l`: the detail we have. Fixed column widths, so two answers taken a moment apart differ only
/// where the corpus did.
fn detail_line(e: &Entry, counts: &BTreeMap<&str, u64>) -> String {
    let kind = if e.kind == EntryKind::Dir { 'd' } else { 'f' };
    let when = e
        .mtime_secs
        .map(|t| epoch_to_rfc3339(t as i64))
        .unwrap_or_else(|| "-".to_string());
    let size = e
        .size
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".to_string());
    let count = match e.kind {
        EntryKind::File => e
            .chunks
            .map(|c| format!("chunks={c}"))
            .unwrap_or_else(|| "-".to_string()),
        EntryKind::Dir => format!("docs={}", counts.get(e.key.as_str()).copied().unwrap_or(0)),
    };
    let mut line = format!("{kind}  {when:<20}  {size:>12}  {count:<12}  {}", e.key);
    if e.is_note {
        line.push_str("  (note)");
    }
    if !e.indexed {
        line.push_str("  (not indexed)");
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fdq::query::{DepthBound, MatchOpts, NameMatcher};

    const T: u64 = 1_700_000_000;

    /// What `snapshot` computes from the roots; the empty key is the corpus root, depth 0.
    fn depth_of(key: &str) -> usize {
        if key.is_empty() {
            0
        } else {
            key.split('/').count()
        }
    }

    fn file(key: &str, mtime: Option<u64>, size: Option<u64>) -> Entry {
        Entry {
            key: key.to_string(),
            kind: EntryKind::File,
            depth: depth_of(key),
            chunks: Some(3),
            mtime_secs: mtime,
            size,
            is_note: false,
            indexed: true,
            mtime_is_settled: true,
        }
    }

    fn dir(key: &str, mtime: Option<u64>) -> Entry {
        Entry {
            key: key.to_string(),
            kind: EntryKind::Dir,
            depth: depth_of(key),
            chunks: None,
            mtime_secs: mtime,
            size: None,
            is_note: false,
            indexed: true,
            mtime_is_settled: mtime.is_some(),
        }
    }

    fn snap(mut entries: Vec<Entry>) -> Snapshot {
        entries.sort_by(|a, b| a.key.cmp(&b.key).then(a.kind.cmp(&b.kind)));
        Snapshot {
            as_of_secs: T,
            stale: false,
            entries,
        }
    }

    #[test]
    fn the_short_format_is_bare_doc_keys_and_nothing_else() {
        // Owner's ruling: byte-identical to fd. No counts, no sizes, no markers.
        let s = snap(vec![
            dir("a", Some(T)),
            file("a/b.md", Some(T), Some(12)),
            file("c.md", Some(T), Some(3)),
        ]);
        let a = run(&Query::default(), &s);
        assert_eq!(a.lines, vec!["a", "a/b.md", "c.md"]);
        assert!(a.truncated.is_none());
        assert!(a.notices.is_empty(), "{:?}", a.notices);
    }

    #[test]
    fn the_corpus_root_itself_is_not_a_row() {
        // `fd` lists what is inside the search root; an empty key would print an empty line.
        let s = snap(vec![dir("", Some(T)), file("a.md", Some(T), Some(1))]);
        let a = run(&Query::default(), &s);
        assert_eq!(a.lines, vec!["a.md"]);
    }

    #[test]
    fn list_details_carries_every_column_of_ours() {
        let mut note = file("doc.md/limits.csp", Some(T), Some(42));
        note.is_note = true;
        let mut walked_only = file("broken.pdf", Some(T), Some(4096));
        walked_only.indexed = false;
        walked_only.chunks = None;
        let s = snap(vec![
            dir("a", Some(T)),
            file("a/b.md", Some(T), Some(12)),
            note,
            walked_only,
        ]);
        let q = Query {
            details: true,
            ..Default::default()
        };
        let a = run(&q, &s);
        let joined = a.lines.join("\n");

        assert!(
            joined.contains("2023-11-14T22:13:20Z"),
            "no rendered date in {joined}"
        );
        assert!(joined.contains("chunks=3"), "no chunk count in {joined}");
        assert!(joined.contains("docs=1"), "no folder doc count in {joined}");
        assert!(joined.contains("4096"), "no size in {joined}");
        assert!(joined.contains("(note)"), "no note marker in {joined}");
        assert!(
            joined.contains("(not indexed)"),
            "no walked-only marker in {joined}"
        );
    }

    #[test]
    fn max_results_truncates_in_key_order_and_says_so() {
        let s = snap(vec![
            file("a.md", Some(T), Some(1)),
            file("b.md", Some(T), Some(1)),
            file("c.md", Some(T), Some(1)),
        ]);
        let q = Query {
            max_results: Some(2),
            ..Default::default()
        };
        let a = run(&q, &s);
        assert_eq!(a.lines, vec!["a.md", "b.md"], "truncated in key order");
        assert_eq!(a.truncated, Some(1));
    }

    #[test]
    fn a_size_query_states_that_folders_were_excluded() {
        let s = snap(vec![
            dir("a", Some(T)),
            file("a/b.md", Some(T), Some(5_000)),
        ]);
        let q = Query {
            size: Some(SizeBound::AtLeast(1_000)),
            ..Default::default()
        };
        let a = run(&q, &s);
        assert_eq!(a.lines, vec!["a/b.md"]);
        assert!(
            a.notices.iter().any(|n| n.contains("--size applies to")),
            "{:?}",
            a.notices
        );
    }

    #[test]
    fn a_size_bound_no_source_can_answer_rejects_rather_than_keeps() {
        let s = snap(vec![file("unknown.md", Some(T), None)]);
        let q = Query {
            size: Some(SizeBound::AtMost(10)),
            ..Default::default()
        };
        assert!(run(&q, &s).lines.is_empty());
    }

    #[test]
    fn an_unsettled_folder_mtime_is_reported_with_its_caveat_not_silently() {
        let s = snap(vec![dir("stale", None), dir("fresh", Some(T))]);
        let q = Query {
            when: Some(WhenBound::Within(T - 10)),
            ..Default::default()
        };
        let a = run(&q, &s);
        assert_eq!(a.lines, vec!["fresh"], "a folder with no date cannot match");
        assert!(
            a.notices.iter().any(|n| n.contains("last settled")),
            "{:?}",
            a.notices
        );
    }

    #[test]
    fn changed_within_and_changed_before_are_the_two_sides_of_one_bound() {
        let s = snap(vec![
            file("old.md", Some(T - 86_400), Some(1)),
            file("new.md", Some(T), Some(1)),
        ]);
        let within = Query {
            when: Some(WhenBound::Within(T - 60)),
            ..Default::default()
        };
        assert_eq!(run(&within, &s).lines, vec!["new.md"]);
        let before = Query {
            when: Some(WhenBound::Before(T - 60)),
            ..Default::default()
        };
        assert_eq!(run(&before, &s).lines, vec!["old.md"]);
    }

    /// A note is CONTENT, not an annotation about content: an `ocr.md` note carries a scanned
    /// document's text layer, so a corpus view that hid notes behind a flag would answer "what is
    /// in here" by leaving out the only readable text some documents have. They are listed by
    /// default and identified by the `(note)` marker, and `-E` drops them by name if a caller
    /// really wants only the walked files.
    #[test]
    fn notes_are_in_the_view_and_need_no_flag() {
        let mut note = file("doc.md/ocr.md", Some(T), Some(4));
        note.is_note = true;
        let s = snap(vec![file("a.md", Some(T), Some(1)), note]);
        assert_eq!(
            run(&Query::default(), &s).lines,
            vec!["a.md", "doc.md/ocr.md"]
        );
        // The escape hatch is the ordinary exclude, not a dedicated switch.
        let q = Query {
            excludes: vec![crate::glob::compile_glob("*/ocr.md").unwrap()],
            ..Default::default()
        };
        assert_eq!(run(&q, &s).lines, vec!["a.md"]);
    }

    #[test]
    fn the_extension_filter_is_repeatable_and_name_driven() {
        // The RTF-saved-as-.doc fixture answers `-e doc` and not `-e rtf`, because the name is
        // what `-e` reads; the extensionless one answers neither.
        let s = snap(vec![
            file("rtf-inside.doc", Some(T), Some(1)),
            file("plain.md", Some(T), Some(1)),
            file("README", Some(T), Some(1)),
        ]);
        let q = Query {
            exts: vec!["doc".to_string(), "md".to_string()],
            ..Default::default()
        };
        assert_eq!(run(&q, &s).lines, vec!["plain.md", "rtf-inside.doc"]);
        let q = Query {
            exts: vec!["rtf".to_string()],
            ..Default::default()
        };
        assert!(run(&q, &s).lines.is_empty());
    }

    #[test]
    fn exclude_drops_matches_and_scope_bounds_them() {
        let s = snap(vec![
            dir("img", Some(T)),
            file("img/a.png", Some(T), Some(1)),
            file("img/b.md", Some(T), Some(1)),
            file("other/c.md", Some(T), Some(1)),
        ]);
        let q = Query {
            path_scope: Some("img/".to_string()),
            excludes: vec![crate::glob::compile_glob("*.png").unwrap()],
            ..Default::default()
        };
        // `img` itself is the search root once it is the scope, and `fd` lists what is inside it.
        assert_eq!(run(&q, &s).lines, vec!["img/b.md"]);
    }

    #[test]
    fn depth_and_kind_narrow_independently() {
        let s = snap(vec![
            dir("a", Some(T)),
            dir("a/deep", Some(T)),
            file("a/b.md", Some(T), Some(1)),
            file("a/deep/c.md", Some(T), Some(1)),
        ]);
        let dirs_only = Query {
            kind: Some(EntryKind::Dir),
            ..Default::default()
        };
        assert_eq!(run(&dirs_only, &s).lines, vec!["a", "a/deep"]);
        let shallow = Query {
            depth: DepthBound {
                max: Some(1),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(run(&shallow, &s).lines, vec!["a"]);
        let exactly_two = Query {
            depth: DepthBound {
                exact: Some(2),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(run(&exactly_two, &s).lines, vec!["a/b.md", "a/deep"]);
    }

    #[test]
    fn the_pattern_narrows_by_basename_as_fd_does() {
        let s = snap(vec![
            dir("manuals", Some(T)),
            file("manuals/safety.pdf", Some(T), Some(1)),
            file("other/manuals.txt", Some(T), Some(1)),
        ]);
        let q = Query {
            pattern: Some(NameMatcher::new("manuals", MatchOpts::default()).unwrap()),
            ..Default::default()
        };
        assert_eq!(run(&q, &s).lines, vec!["manuals", "other/manuals.txt"]);
    }

    #[test]
    fn an_empty_corpus_answers_nothing_without_panicking() {
        let s = snap(vec![]);
        let a = run(&Query::default(), &s);
        assert!(a.lines.is_empty());
        assert!(a.truncated.is_none());
        assert!(a.notices.is_empty());
    }

    #[test]
    fn a_stale_index_says_so_whatever_the_query() {
        let mut s = snap(vec![file("a.md", Some(T), Some(1))]);
        s.stale = true;
        let a = run(&Query::default(), &s);
        assert_eq!(a.lines, vec!["a.md"]);
        assert!(
            a.notices.iter().any(|n| n.contains("older schema")),
            "{:?}",
            a.notices
        );
    }

    #[test]
    fn the_keys_come_back_whichever_format_the_lines_are_in() {
        // The trace's coverage accounting reads `keys`; parsing them back out of `-l` columns
        // would be a second, wrong implementation of the format.
        let s = snap(vec![file("a/b.md", Some(T), Some(12))]);
        let short = run(&Query::default(), &s);
        assert_eq!(short.keys, vec!["a/b.md"]);
        assert_eq!(short.lines, short.keys, "the short format IS the keys");
        let long = run(
            &Query {
                details: true,
                ..Default::default()
            },
            &s,
        );
        assert_eq!(long.keys, vec!["a/b.md"]);
        assert_ne!(long.lines, long.keys, "the detail format is not");
    }

    #[test]
    fn depth_is_relative_to_the_scope_as_in_fd() {
        // `fd . manuals/ -d 1` lists what is directly INSIDE manuals/. Measuring depth from the
        // corpus root instead would answer with the folder itself and nothing under it — and `-d`
        // plus a path is the "one level down inside here" idiom.
        let s = snap(vec![
            dir("manuals", Some(T)),
            dir("manuals/deep", Some(T)),
            file("manuals/a.md", Some(T), Some(1)),
            file("manuals/deep/b.md", Some(T), Some(1)),
            file("other.md", Some(T), Some(1)),
        ]);
        let q = Query {
            path_scope: Some("manuals/".to_string()),
            depth: DepthBound {
                max: Some(1),
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(run(&q, &s).lines, vec!["manuals/a.md", "manuals/deep"]);
    }

    #[test]
    fn the_scope_itself_is_not_a_row_either() {
        // Relative depth 0 is the search root, which `fd` never prints.
        let s = snap(vec![
            dir("manuals", Some(T)),
            file("manuals/a.md", Some(T), Some(1)),
        ]);
        let q = Query {
            path_scope: Some("manuals".to_string()),
            ..Default::default()
        };
        assert_eq!(run(&q, &s).lines, vec!["manuals/a.md"]);
    }

    #[test]
    fn a_window_newer_than_the_index_says_the_index_is_older_than_the_question() {
        // The reported as-of is when the corpus state was last written. If the caller asks about a
        // window that STARTS after that, no document inside it can be in the index yet, and an
        // empty or thin answer must not read as "nothing changed".
        let mut s = snap(vec![file("old.md", Some(T - 90 * 86_400), Some(1))]);
        s.as_of_secs = T - 90 * 86_400;
        let q = Query {
            when: Some(WhenBound::Within(T - 86_400)),
            ..Default::default()
        };
        let a = run(&q, &s);
        assert!(a.lines.is_empty(), "nothing changed in the last day");
        assert!(
            a.notices
                .iter()
                .any(|n| n.contains("older than the window")),
            "{:?}",
            a.notices
        );
    }

    #[test]
    fn a_window_the_index_covers_needs_no_such_notice() {
        let mut s = snap(vec![file("new.md", Some(T), Some(1))]);
        s.as_of_secs = T;
        let q = Query {
            when: Some(WhenBound::Within(T - 86_400)),
            ..Default::default()
        };
        let a = run(&q, &s);
        assert_eq!(a.lines, vec!["new.md"]);
        assert!(
            !a.notices
                .iter()
                .any(|n| n.contains("older than the window")),
            "{:?}",
            a.notices
        );
    }
}
