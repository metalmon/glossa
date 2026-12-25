//! A PDF's authored outline (bookmarks), read as the document's heading hierarchy.
//!
//! A PDF carries no heading markup, so a page's place in the document is not recoverable from its
//! text. A producer that wrote a bookmark tree, however, already told us where its sections begin:
//! that tree is the only heading source in a PDF that is authored rather than inferred. See
//! `docs/superpowers/specs/2026-12-01-pdf-outline-hierarchy-design.md`.

use pdf_oxide::outline::{Destination, OutlineItem};
use pdf_oxide::PdfDocument;
use std::collections::BTreeMap;

/// Deepest outline level walked. Beyond this a path addresses nothing a reader could use, and the
/// tree comes from an untrusted file. The deepest outline measured on a real corpus is 6.
///
/// This bounds OUR recursion over a tree that is already in memory. It does NOT make reading an
/// outline safe, and the remaining hole is narrower than it used to be rather than gone.
///
/// The ITEM tree is now guarded: the patched `pdf_oxide` this crate pins carries a visited set and
/// its own `OUTLINE_MAX_DEPTH`, so a cyclic `/First` no longer overflows the stack. What is still
/// unguarded there is a cyclic NAMED DESTINATION. `normalize_dest_value` returns a `/D` value
/// without requiring it to be an array, and `resolve_named_destination` restarts the indirection
/// budget at 0 while `DEST_MAX_INDIRECTION` is only checked in the `Reference` arm — so
/// `/Dests << /a << /D (a) >> >>` against an item whose `/Dest` is `(a)` recurses until the stack
/// dies, and a stack overflow ABORTS the process, which `catch_unwind` cannot catch. This constant
/// does not help: the overflow happens inside `get_outline`, before we are handed a tree to walk.
///
/// Upstream **0.3.81 closes it** — `resolve_destination_at` checks its budget at the top for every
/// variant and the name arms carry `steps + 1` through `resolve_named_destination_at` — which is
/// one more reason to re-cut the fork on 0.3.81 (see the ledger). Until that lands, a crafted or
/// xref-corrupt outline can still stop an index run.
const MAX_DEPTH: usize = 32;

/// Longest title segment kept, in characters. Same reasoning: a title is file-controlled and
/// unbounded, and each kept segment is cloned once per page it covers. The longest title measured
/// on a real corpus is 118 characters, so this is a safety bound, not an editorial one.
const MAX_TITLE_CHARS: usize = 512;

/// What `pdf_oxide` puts in `OutlineItem::title` when `/Title` is missing or unreadable (fork
/// `src/outline.rs:118-130`). It is the reader's placeholder, not a heading, and passing it
/// through would print `(No Title) > (No Title) > Section 3` in search output and Section labels.
const READER_PLACEHOLDER_TITLE: &str = "(No Title)";

/// An outline entry that resolved to a page, carrying the title path from the root down to it.
///
/// `page` is 1-BASED, like a chunk's ordinal: `pdf_oxide` reports 0-based page indices, and
/// [`flatten_outline`] is the only place an outline's index is converted. The extractor's own loop
/// derives the same ordinal from its page counter (`src/extract/pdf.rs`), which is what the two
/// have to agree on — they are the two ends of one lookup, so neither may drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Bookmark {
    pub page: u32,
    pub titles: Vec<String>,
}

/// Reads the document's bookmark tree as a flat list of entries in tree order — a parent before
/// its children, siblings in document order.
///
/// A document with no outline, or one whose outline cannot be read, yields an empty list: a PDF
/// without bookmarks is the ordinary case, not an error.
///
/// **Exactly one entry per page**, the last in tree order, which is the deepest where a chapter
/// and its own first subsection start together. That is also what bounds memory: a file can write
/// as many bookmarks as it likes, but only a page's own last one is kept, so the result is the
/// size of the document and not of its outline. A budget on the number of ENTRIES would be wrong
/// here — spent in tree order, it would drop the bookmarks of the LAST pages and leave them
/// silently inheriting whichever section it ran out on.
pub(crate) fn flatten_outline(doc: &PdfDocument) -> Vec<Bookmark> {
    flatten_outline_within(doc, u32::MAX)
}

/// [`flatten_outline`], ignoring any entry on a page the document does not have. Split out so the
/// page bound is reachable from a test; `pdf_oxide` resolves a page index only by locating the
/// page itself, so a real document never produces one.
fn flatten_outline_within(doc: &PdfDocument, page_count: u32) -> Vec<Bookmark> {
    let Ok(Some(items)) = doc.get_outline() else {
        return Vec::new();
    };
    let mut by_page = BTreeMap::new();
    walk(&items, &mut Vec::new(), &mut by_page, page_count, 0);
    by_page
        .into_iter()
        .map(|(page, titles)| Bookmark { page, titles })
        .collect()
}

fn walk(
    items: &[OutlineItem],
    path: &mut Vec<String>,
    by_page: &mut BTreeMap<u32, Vec<String>>,
    page_count: u32,
    depth: usize,
) {
    // Counts RECURSION, not titled levels: a chain of untitled items grows no path and would
    // otherwise descend for ever.
    if depth >= MAX_DEPTH {
        return;
    }
    for item in items {
        let title = segment(&item.title);
        // A blank title contributes no segment — neither to this entry nor to its descendants.
        let titled = !title.is_empty();
        if titled {
            path.push(title);
        }
        // `Destination::Named` means the reader already tried the catalog's name tables and
        // failed, so there is no page to attach to; the entry still lends its title to its
        // children. A named destination that DID resolve arrives here as `PageIndex`.
        if let Some(Destination::PageIndex(index)) = &item.dest {
            // A page index that does not fit an ordinal addresses no page of any real document.
            if let (false, Ok(page)) = (path.is_empty(), u32::try_from(*index)) {
                if page < page_count {
                    // Later wins, so a page shared by a chapter and its first subsection keeps
                    // the deeper path — the walk reaches a parent before its children.
                    by_page.insert(page + 1, path.clone());
                }
            }
        }
        walk(&item.children, path, by_page, page_count, depth + 1);
        if titled {
            path.pop();
        }
    }
}

/// One path segment from a bookmark title: trimmed, length-bounded, and with the location
/// separator escaped.
///
/// The separator has to go because `graph::build::nearest_ancestor` finds a chunk's parent by
/// splitting the RENDERED location on it. A top-level bookmark titled `Tools > Options` — an
/// ordinary heading in a software manual — would otherwise render as two segments and make a
/// sibling chapter named `Tools` look like its parent, writing an edge the document never had.
fn segment(title: &str) -> String {
    if title.trim() == READER_PLACEHOLDER_TITLE {
        return String::new();
    }
    title
        .replace(crate::model::LOCATION_SEP, "/")
        .trim()
        .chars()
        .take(MAX_TITLE_CHARS)
        .collect::<String>()
        .trim_end()
        .to_string()
}

/// Assigns each page ordinal the heading path it falls under: the last bookmark at or before it.
///
/// Pages before the first bookmark get no entry at all — front matter belongs to no section, and
/// lending it the first chapter's title would be an invention. Where several bookmarks share a
/// page the last one in `marks` wins, which for a tree walked parent-first is the deepest.
pub(crate) fn paths_by_ord(marks: &[Bookmark], page_count: u32) -> BTreeMap<u32, Vec<String>> {
    let mut sorted: Vec<&Bookmark> = marks.iter().collect();
    // Stable, so a page shared by a chapter and its first subsection keeps the deeper one last.
    sorted.sort_by_key(|mark| mark.page);

    let mut out = BTreeMap::new();
    let mut remaining = sorted.into_iter().peekable();
    let mut current: Option<&Vec<String>> = None;
    for ord in 1..=page_count {
        while remaining.peek().is_some_and(|mark| mark.page <= ord) {
            current = remaining.next().map(|mark| &mark.titles);
        }
        if let Some(titles) = current {
            out.insert(ord, titles.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fixture::{pdf_with_outline, Dest, Mark};

    fn doc(bytes: Vec<u8>) -> PdfDocument {
        PdfDocument::from_bytes(bytes).expect("fixture must parse")
    }

    fn bm(page: u32, titles: &[&str]) -> Bookmark {
        Bookmark {
            page,
            titles: titles.iter().map(|t| t.to_string()).collect(),
        }
    }

    #[test]
    fn flatten_converts_the_zero_based_page_index_exactly_once() {
        // A bookmark on the FIRST page is page 1 here and PageIndex(0) there.
        let d = doc(pdf_with_outline(3, &[Mark::at("Chapter 1", 0)], &[]));
        assert_eq!(flatten_outline(&d), vec![bm(1, &["Chapter 1"])]);
    }

    #[test]
    fn flatten_keeps_the_whole_ancestor_path() {
        let d = doc(pdf_with_outline(
            3,
            &[Mark::at("A", 0).with(vec![Mark::at("A.1", 1)])],
            &[],
        ));
        assert_eq!(
            flatten_outline(&d),
            vec![bm(1, &["A"]), bm(2, &["A", "A.1"])]
        );
    }

    #[test]
    fn a_skipped_ancestor_keeps_its_title_but_loses_its_page() {
        // The parent has no destination at all — the child still carries the parent's title.
        let d = doc(pdf_with_outline(
            3,
            &[Mark::new("A", Dest::None).with(vec![Mark::at("A.1", 1)])],
            &[],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(2, &["A", "A.1"])]);
    }

    #[test]
    fn a_named_destination_resolves_to_the_same_page_as_a_direct_one() {
        // Spec §7.4. A `/Dest (name)` plus a catalog `/Dests` entry must land where the direct
        // form lands; the extra indirection is the whole difference, and the result must not be.
        let d = doc(pdf_with_outline(
            3,
            &[Mark::new("Chapter 1", Dest::Named("c1"))],
            &[("c1", 1)],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(2, &["Chapter 1"])]);
    }

    #[test]
    fn an_unresolvable_named_destination_is_skipped() {
        // Nothing in the catalog answers to this name, so the reader hands back
        // `Destination::Named` and the entry has no page to attach to.
        let d = doc(pdf_with_outline(
            3,
            &[Mark::new("Ghost", Dest::Named("nowhere"))],
            &[],
        ));
        assert!(flatten_outline(&d).is_empty());
    }

    #[test]
    fn a_blank_title_is_dropped_from_the_path() {
        let d = doc(pdf_with_outline(
            2,
            &[Mark::at("   ", 0), Mark::at("Real", 1)],
            &[],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(2, &["Real"])]);
    }

    #[test]
    fn no_outline_is_an_empty_vec_not_an_error() {
        assert!(flatten_outline(&doc(pdf_with_outline(3, &[], &[]))).is_empty());
    }

    #[test]
    fn a_page_inherits_the_last_bookmark_at_or_before_it() {
        let marks = vec![bm(1, &["A"]), bm(3, &["B"])];
        let p = paths_by_ord(&marks, 4);
        assert_eq!(p[&1], vec!["A"]);
        assert_eq!(p[&2], vec!["A"], "inheritance runs forward");
        assert_eq!(p[&3], vec!["B"]);
        assert_eq!(p[&4], vec!["B"]);
    }

    #[test]
    fn pages_before_the_first_bookmark_have_no_path() {
        let p = paths_by_ord(&[bm(3, &["B"])], 4);
        assert!(
            !p.contains_key(&1) && !p.contains_key(&2),
            "front matter is pathless"
        );
        assert_eq!(p[&3], vec!["B"]);
    }

    #[test]
    fn the_deepest_and_last_bookmark_wins_a_shared_page() {
        // A chapter and its first subsection on the same page: the page gets the deeper path.
        let marks = vec![bm(2, &["A"]), bm(2, &["A", "A.1"])];
        assert_eq!(paths_by_ord(&marks, 2)[&2], vec!["A", "A.1"]);
    }

    #[test]
    fn a_single_page_document_with_one_bookmark_gets_it() {
        assert_eq!(paths_by_ord(&[bm(1, &["Only"])], 1)[&1], vec!["Only"]);
    }

    #[test]
    fn an_out_of_order_tree_is_used_as_it_is_never_repaired() {
        // Child before parent by page: ordered by page, nothing inferred, no panic.
        let marks = vec![bm(2, &["A"]), bm(1, &["A", "A.1"])];
        let p = paths_by_ord(&marks, 2);
        assert_eq!(p[&1], vec!["A", "A.1"]);
        assert_eq!(p[&2], vec!["A"]);
    }

    #[test]
    fn a_bookmark_past_the_last_page_is_never_consulted() {
        let p = paths_by_ord(&[bm(1, &["Here"]), bm(9, &["Nowhere"])], 2);
        assert_eq!(p[&1], vec!["Here"]);
        assert_eq!(p[&2], vec!["Here"]);
        assert_eq!(p.len(), 2, "no ord above the page count: {p:?}");
    }

    #[test]
    fn a_title_containing_the_location_separator_stays_one_segment() {
        // `Location::display()` is not reversible, so the separator must never be parsed back out.
        let p = paths_by_ord(&[bm(1, &["A > B"])], 1);
        assert_eq!(p[&1], vec!["A > B"], "one segment, not two");
    }

    #[test]
    fn no_bookmarks_is_an_empty_map() {
        assert!(paths_by_ord(&[], 3).is_empty());
    }

    /// Nests `depth` single-child bookmarks, every one of them pointing at page 1.
    fn nested_chain(depth: usize) -> Mark {
        let mut mark = Mark::at(format!("L{depth}"), 0);
        for level in (1..depth).rev() {
            mark = Mark::at(format!("L{level}"), 0).with(vec![mark]);
        }
        mark
    }

    #[test]
    fn a_front_loaded_outline_does_not_lose_the_pages_after_it() {
        // The defect this pins: a per-document ENTRY budget is spent in tree order, so a manual
        // that bookmarks every figure in its first chapter exhausts it and every later page then
        // inherits whichever section the budget ran out on. Keeping one entry per PAGE bounds
        // memory by the page count instead, and cannot drop a page's own bookmark.
        let mut marks: Vec<Mark> = (0..400)
            .map(|i| Mark::at(format!("Figure {i}"), 0))
            .collect();
        marks.push(Mark::at("Last chapter", 2));

        let paths = paths_by_ord(&flatten_outline(&doc(pdf_with_outline(3, &marks, &[]))), 3);

        assert_eq!(
            paths[&3],
            vec!["Last chapter"],
            "the final chapter's own bookmark must survive a crowded first page"
        );
    }

    #[test]
    fn one_entry_survives_per_page_however_many_bookmarks_share_it() {
        // Memory is bounded by pages, not by what the file chose to write.
        let marks: Vec<Mark> = (0..200).map(|i| Mark::at(format!("B{i}"), 0)).collect();
        let marks = flatten_outline(&doc(pdf_with_outline(2, &marks, &[])));
        assert_eq!(marks.len(), 1, "one page carried bookmarks: {marks:?}");
        assert_eq!(
            marks[0].titles,
            vec!["B199"],
            "the last one on the page wins"
        );
    }

    #[test]
    fn a_bookmark_beyond_the_page_count_is_not_collected() {
        // Keeps the per-page map bounded even if the reader ever reports a page we do not have.
        let d = doc(pdf_with_outline(
            2,
            &[Mark::at("Real", 0), Mark::at("Beyond", 1)],
            &[],
        ));
        assert_eq!(flatten_outline_within(&d, 1), vec![bm(1, &["Real"])]);
    }

    #[test]
    fn an_untitled_bookmark_does_not_become_the_words_no_title() {
        // `pdf_oxide` returns the literal "(No Title)" when `/Title` is missing or unreadable
        // (fork `src/outline.rs:118-130`). Passing that through would put "(No Title) > ..." in
        // search output and in Section labels.
        let d = doc(pdf_with_outline(
            2,
            &[Mark::untitled(0), Mark::at("Real", 1)],
            &[],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(2, &["Real"])]);
    }

    #[test]
    fn a_title_holding_the_separator_cannot_forge_a_prefix() {
        // `nearest_ancestor` splits the RENDERED location on the separator, so a title that
        // contains it would otherwise make a top-level sibling look like a child — "Tools >
        // Options" is an ordinary bookmark in a software manual. The segment is escaped at the
        // one place that builds it.
        let d = doc(pdf_with_outline(1, &[Mark::at("Tools > Options", 0)], &[]));
        let marks = flatten_outline(&d);
        assert_eq!(marks.len(), 1);
        assert!(
            !marks[0].titles[0].contains(crate::model::LOCATION_SEP),
            "no separator inside a segment: {:?}",
            marks[0].titles
        );
    }

    #[test]
    fn a_blank_titled_chain_cannot_recurse_without_bound() {
        // The depth cap must count RECURSION, not how many levels happened to be titled: a chain
        // of untitled items would otherwise descend for ever on a file that nests them.
        let mut mark = Mark::at("Deep", 0);
        for _ in 0..(MAX_DEPTH * 3) {
            mark = Mark::untitled_parent(vec![mark]);
        }
        assert!(
            flatten_outline(&doc(pdf_with_outline(1, &[mark], &[]))).is_empty(),
            "the cap stops the descent before the titled leaf is reached"
        );
    }

    #[test]
    fn an_outline_deeper_than_the_cap_stops_descending() {
        // A finite but absurd tree still reaches us: `pdf_oxide` bounds neither the depth nor the
        // cycles of the outline item tree, so our own walk stops descending on its own, and a
        // path that long addresses nothing a reader could use.
        let d = doc(pdf_with_outline(1, &[nested_chain(MAX_DEPTH + 40)], &[]));
        let marks = flatten_outline(&d);
        assert_eq!(marks.len(), 1, "every level points at page 1: {marks:?}");
        assert_eq!(
            marks[0].titles.len(),
            MAX_DEPTH,
            "cut at the cap, not at 72"
        );
    }

    #[test]
    fn an_overlong_title_is_cut_to_the_cap() {
        let d = doc(pdf_with_outline(1, &[Mark::at("t".repeat(5_000), 0)], &[]));
        let marks = flatten_outline(&d);
        assert_eq!(marks.len(), 1);
        assert_eq!(marks[0].titles[0].chars().count(), MAX_TITLE_CHARS);
    }

    /// A cyclic `/Next` must not hang the reader. These four tests guard a property of the
    /// DEPENDENCY, deliberately kept on our side of the boundary: the outline reader walks
    /// `/First` and `/Next` chains, and before the fork gained a visited set a cyclic chain looped
    /// for ever while a cyclic `/First` overflowed the stack — which ABORTS the process, so
    /// `PdfExtractor`'s `catch_unwind` could not save an index run from one corrupt file. We keep
    /// the tests here because we are the ones who have to survive it, whatever the fork does next.
    #[test]
    fn a_cyclic_next_chain_terminates() {
        let d = doc(fixture::pdf_with_raw_outline(
            "5 0 R",
            &["<< /Title (A) /Dest [3 0 R /Fit] /Next 5 0 R >>"],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(1, &["A"])]);
    }

    #[test]
    fn a_cyclic_first_chain_terminates() {
        let d = doc(fixture::pdf_with_raw_outline(
            "5 0 R",
            &["<< /Title (A) /Dest [3 0 R /Fit] /First 5 0 R >>"],
        ));
        assert_eq!(flatten_outline(&d), vec![bm(1, &["A"])]);
    }

    #[test]
    fn two_items_pointing_first_at_each_other_terminate() {
        // The cycle spans LEVELS, so a per-chain guard would not catch it.
        let d = doc(fixture::pdf_with_raw_outline(
            "5 0 R",
            &[
                "<< /Title (A) /Dest [3 0 R /Fit] /First 6 0 R >>",
                "<< /Title (B) /Dest [3 0 R /Fit] /First 5 0 R >>",
            ],
        ));
        // Both titles resolve to page 1, so one entry survives per page: the deeper one.
        assert_eq!(flatten_outline(&d), vec![bm(1, &["A", "B"])]);
    }

    #[test]
    fn a_self_referential_destination_terminates() {
        let d = doc(fixture::pdf_with_raw_outline(
            "5 0 R",
            &["<< /Title (A) /Dest 6 0 R >>", "6 0 R"],
        ));
        assert!(
            flatten_outline(&d).is_empty(),
            "no page resolved, and no stack died trying"
        );
    }

    /// Measures spec §8's three numbers over a real corpus with OUR reader, which is what gates
    /// the design: §1's 79% was measured with PyMuPDF's `get_toc`, and two parsers need not agree
    /// on the same files. A no-op unless `GLOSSA_OUTLINE_SCAN=<dir>` names a directory to walk.
    #[test]
    fn outline_coverage_scan() {
        let Ok(root) = std::env::var("GLOSSA_OUTLINE_SCAN") else {
            return;
        };

        let mut docs = 0usize;
        let mut with_outline = 0usize;
        let mut pages = 0u32;
        let mut covered = 0usize;
        let mut deepest = 0usize;
        let mut longest_title = 0usize;
        let mut ratios: Vec<(String, f64, usize, u32)> = Vec::new();

        let mut stack = vec![std::path::PathBuf::from(&root)];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    != Some("pdf".to_string())
                {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&path) else {
                    continue;
                };
                let Ok(doc) = PdfDocument::from_bytes(bytes) else {
                    continue;
                };
                let page_count = doc.page_count().unwrap_or(0) as u32;
                if page_count == 0 {
                    continue;
                }
                docs += 1;
                pages += page_count;

                let marks = flatten_outline(&doc);
                if marks.is_empty() {
                    continue;
                }
                with_outline += 1;
                let paths = paths_by_ord(&marks, page_count);
                covered += paths.len();
                deepest = deepest.max(marks.iter().map(|m| m.titles.len()).max().unwrap_or(0));
                longest_title = longest_title.max(
                    marks
                        .iter()
                        .filter_map(|m| m.titles.last().map(|t| t.chars().count()))
                        .max()
                        .unwrap_or(0),
                );
                ratios.push((
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    marks.len() as f64 / f64::from(page_count),
                    marks.len(),
                    page_count,
                ));
            }
        }

        ratios.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("--- outline coverage, read with pdf_oxide ---");
        println!("documents with an outline: {with_outline} of {docs}");
        println!("pages covered by a path:   {covered} of {pages}");
        println!("maximum depth: {deepest}; longest title: {longest_title} chars");
        println!("bookmarks/pages, per document with an outline:");
        for (name, ratio, marks, page_count) in &ratios {
            println!("  {ratio:>6.2}  {marks:>5} marks / {page_count:>4} pages  {name}");
        }
    }
}

/// Minimal PDF fixtures with a bookmark tree.
///
/// Built by hand rather than through `pdf_oxide::writer`: the generator the existing
/// `scan_only_pdf_keeps_one_empty_chunk_per_page` fixture uses is already here, and extending it
/// is shorter than learning a builder. Only the keys [`super::flatten_outline`]'s reader actually
/// consults are emitted — `/Title`, `/Dest`, `/First`, `/Next` — so these files are navigable by
/// our own reader and nothing else; they are not specimens of well-formed PDF.
#[cfg(test)]
pub(crate) mod fixture {
    /// Where a fixture bookmark points.
    pub(crate) enum Dest {
        /// A direct `/Dest [<page> 0 R /Fit]`, by 0-based page index.
        Page(usize),
        /// A `/Dest (name)`, resolved through the catalog's `/Dests` dictionary.
        Named(&'static str),
        /// No destination key at all.
        None,
    }

    /// One bookmark to write into a fixture, with its children. `title: None` writes no `/Title`
    /// key at all, which is how a reader comes to report its placeholder instead of a heading.
    pub(crate) struct Mark {
        title: Option<String>,
        dest: Dest,
        children: Vec<Mark>,
    }

    impl Mark {
        /// A bookmark with NO `/Title` key, pointing at a 0-based page index.
        pub(crate) fn untitled(page: usize) -> Self {
            Self {
                title: None,
                dest: Dest::Page(page),
                children: Vec::new(),
            }
        }

        /// A bookmark with neither a `/Title` nor a destination, carrying children.
        pub(crate) fn untitled_parent(children: Vec<Mark>) -> Self {
            Self {
                title: None,
                dest: Dest::None,
                children,
            }
        }

        pub(crate) fn new(title: impl Into<String>, dest: Dest) -> Self {
            Self {
                title: Some(title.into()),
                dest,
                children: Vec::new(),
            }
        }

        /// A bookmark pointing directly at a 0-based page index.
        pub(crate) fn at(title: impl Into<String>, page: usize) -> Self {
            Self::new(title, Dest::Page(page))
        }

        pub(crate) fn with(mut self, children: Vec<Mark>) -> Self {
            self.children = children;
            self
        }
    }

    /// A one-page PDF whose outline objects are given RAW, so a fixture can express what the
    /// `Mark` tree cannot: a cycle. Object 1 is the catalog, 2 the page tree, 3 the page, 4 the
    /// outline root pointing at `root_first`; `items` start at object 5.
    pub(crate) fn pdf_with_raw_outline(root_first: &str, items: &[&str]) -> Vec<u8> {
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources <<>> >>".to_string(),
            format!("<< /Type /Outlines /First {root_first} >>"),
        ];
        objects.extend(items.iter().map(|s| s.to_string()));
        assemble(&objects)
    }

    /// A `page_count`-page PDF whose catalog carries `marks` as its outline, and `named` as its
    /// `/Dests` dictionary (name → 0-based page index). With no marks there is no `/Outlines` key,
    /// which is the no-outline case and the shape every existing PDF test already uses.
    pub(crate) fn pdf_with_outline(
        page_count: usize,
        marks: &[Mark],
        named: &[(&str, usize)],
    ) -> Vec<u8> {
        // Object numbering: 1 catalog, 2 pages, 3.. one per page, then the outline root, then one
        // per bookmark in depth-first order, then the /Dests dictionary.
        let first_page = 3;
        let outlines = first_page + page_count;
        let first_mark = outlines + 1;

        let mut mark_objects = Vec::new();
        let roots = emit_marks(marks, first_mark, &mut mark_objects);
        let dests = first_mark + mark_objects.len();

        let mut catalog = String::from("<< /Type /Catalog /Pages 2 0 R");
        if !mark_objects.is_empty() {
            catalog.push_str(&format!(" /Outlines {outlines} 0 R"));
        }
        if !named.is_empty() {
            catalog.push_str(&format!(" /Dests {dests} 0 R"));
        }
        catalog.push_str(" >>");

        let mut objects = vec![
            catalog,
            format!(
                "<< /Type /Pages /Kids [{}] /Count {page_count} >>",
                (0..page_count)
                    .map(|i| format!("{} 0 R", first_page + i))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
        ];
        objects.extend((0..page_count).map(|_| {
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources <<>> >>".to_string()
        }));

        // The outline root: `get_outline` reads only its /First and walks /Next from there.
        objects.push(match roots.first() {
            Some(first) => format!("<< /Type /Outlines /First {first} 0 R >>"),
            None => "<< /Type /Outlines >>".to_string(),
        });
        objects.extend(mark_objects);

        if !named.is_empty() {
            let entries = named
                .iter()
                .map(|(name, page)| format!("/{name} [{} 0 R /Fit]", first_page + page))
                .collect::<Vec<_>>()
                .join(" ");
            objects.push(format!("<< {entries} >>"));
        }

        assemble(&objects)
    }

    /// Serialises `marks` and their descendants into `out`, returning the object numbers of the
    /// marks at this level in document order. Numbers are assigned depth-first, so a mark's own
    /// number is known before its children's.
    fn emit_marks(marks: &[Mark], base: usize, out: &mut Vec<String>) -> Vec<usize> {
        let mut numbers = Vec::new();
        for mark in marks {
            let number = base + out.len();
            numbers.push(number);
            // A placeholder keeps the slot while the children claim the numbers after it.
            out.push(String::new());
            let children = emit_marks(&mark.children, base, out);

            let mut dict = match &mark.title {
                Some(title) => format!("<< /Title ({title})"),
                None => "<<".to_string(),
            };
            match &mark.dest {
                Dest::Page(page) => dict.push_str(&format!(" /Dest [{} 0 R /Fit]", 3 + page)),
                Dest::Named(name) => dict.push_str(&format!(" /Dest ({name})")),
                Dest::None => {}
            }
            if let Some(first) = children.first() {
                dict.push_str(&format!(" /First {first} 0 R"));
            }
            dict.push_str(" >>");
            out[number - base] = dict;
        }
        // Chain the siblings at this level.
        for pair in numbers.windows(2) {
            let (current, next) = (pair[0], pair[1]);
            let dict = &mut out[current - base];
            let tail = dict.len() - " >>".len();
            dict.replace_range(tail.., &format!(" /Next {next} 0 R >>"));
        }
        numbers
    }

    /// Wraps numbered objects in a PDF file body with an xref table and a trailer.
    fn assemble(objects: &[String]) -> Vec<u8> {
        let mut bytes = b"%PDF-1.4\n".to_vec();
        let mut offsets = vec![0usize];
        for (i, object) in objects.iter().enumerate() {
            offsets.push(bytes.len());
            bytes.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", i + 1).as_bytes());
        }
        let xref = bytes.len();
        bytes.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        bytes.extend_from_slice(b"0000000000 65535 f \n");
        for offset in offsets.iter().skip(1) {
            bytes.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        bytes.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        bytes
    }
}
