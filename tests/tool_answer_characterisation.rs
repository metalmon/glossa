//! A golden pin on the TEXT the agent tools hand a model today.
//!
//! The tool surface (`src/tools/`) is being reshaped: the command line is becoming a client of it
//! instead of calling the cores directly, which means the model-facing answers of `search`, `grep`,
//! `glob` and `fd` are about to be rebuilt out of data plus a renderer. The whole safety claim of
//! that work is "the model sees exactly what it saw before" — and the tools that are changing are
//! the ones with the fewest tests: three unit tests for `grep`, one for `glob`, none at all for
//! `fd`.
//!
//! So this file pins the current answers byte-for-byte, from OUTSIDE the crate, through the public
//! entry points only. It lives in `tests/` on purpose: the refactor moves these functions between
//! modules and splits their unit tests, and a characterisation test must not move with them — if it
//! needed editing to keep compiling, it would stop being evidence.
//!
//! **A red here is not a regression by default.** It means the words a model reads moved. The right
//! response is to read the diff, decide whether the new wording is what was intended, and then
//! update the expectation. These values record what we emit today, not what we promise to emit —
//! with one exception worth stating: the advisories were worded against a measured failure (a 4b
//! reader took a `fixed:true` offer and produced `R750|Dell|PowerEdge`, a pattern that cannot
//! match), so a change to those strings deserves more suspicion than a change to a heading.
//!
//! Volatile fields are masked, never pinned: `fd` reports each document's modification date, and
//! its answer carries an `as-of` footer, so those are replaced by fixed tokens before comparison
//! (`mask_volatile`). Everything else is compared literally.

use glossa::grep::GrepOpts;
use glossa::index::store::DocIndex;
use glossa::model::Chunk;
use glossa::root::Root;
use glossa::trace::TraceLog;
use std::path::PathBuf;

/// A three-chunk corpus with no clock in it: chunks are written straight into the index, which is
/// how the in-crate tool tests build their fixtures, so BM25 sees a fixed term distribution.
fn corpus() -> (tempfile::TempDir, DocIndex) {
    let d = tempfile::tempdir().expect("tempdir");
    let i = DocIndex::open_or_create(d.path()).expect("index");
    i.write_chunks(&[
        Chunk::labelled(
            PathBuf::from("manual.pdf"),
            "pdf".into(),
            "p.1".into(),
            "The brake assembly uses bolt M6 at torque 25 Nm.\nThe housing is aluminium.\n".into(),
        ),
        Chunk::labelled(
            PathBuf::from("manual.pdf"),
            "pdf".into(),
            "p.2".into(),
            "Replacement interval for the brake pad is 40000 km.\n".into(),
        ),
        Chunk::labelled(
            PathBuf::from("notes/service.md"),
            "md".into(),
            "Service".into(),
            "Torque the M6 bolt to 25 Nm after every inspection.\n".into(),
        ),
    ])
    .expect("write chunks");
    (d, i)
}

/// `fd` answers from the manifest beside the index, not from written chunks, so its pin needs real
/// files and a real index pass.
fn file_corpus() -> (tempfile::TempDir, DocIndex, Vec<Root>) {
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        d.path().join("manual.md"),
        "# Manual\n\nThe brake assembly uses bolt M6 at torque 25 Nm.\n",
    )
    .expect("write manual");
    std::fs::create_dir_all(d.path().join("notes")).expect("mkdir notes");
    std::fs::write(
        d.path().join("notes").join("service.md"),
        "# Service\n\nTorque the M6 bolt after every inspection.\n",
    )
    .expect("write note");
    let roots = vec![Root {
        label: String::new(),
        path: d.path().to_path_buf(),
    }];
    glossa::index::store::ensure_fresh_at(&roots, d.path()).expect("index pass");
    let i = DocIndex::open_or_create_at(&roots, d.path()).expect("index");
    (d, i, roots)
}

/// Replace anything that moves with the clock: an ISO date and the time that may follow it.
fn mask_volatile(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes: Vec<char> = s.chars().collect();
    let mut k = 0;
    while k < bytes.len() {
        // an ISO date: 4 digits, '-', 2, '-', 2
        let is_date = k + 10 <= bytes.len()
            && bytes[k..k + 4].iter().all(|c| c.is_ascii_digit())
            && bytes[k + 4] == '-'
            && bytes[k + 5..k + 7].iter().all(|c| c.is_ascii_digit())
            && bytes[k + 7] == '-'
            && bytes[k + 8..k + 10].iter().all(|c| c.is_ascii_digit());
        if is_date {
            out.push_str("<DATE>");
            k += 10;
            // and the `T16:53:00Z` that follows it in an `as-of` footer
            if k + 10 <= bytes.len()
                && bytes[k] == 'T'
                && bytes[k + 9] == 'Z'
                && bytes[k + 1..k + 9]
                    .iter()
                    .all(|c| c.is_ascii_digit() || *c == ':')
            {
                out.push_str("<TIME>");
                k += 10;
            }
            continue;
        }
        out.push(bytes[k]);
        k += 1;
    }
    out
}

/// A refresher that cannot wait, so grep's freshness sweep returns before any `stat`. This
/// fixture indexes nothing on disk, so there is no staleness to find.
fn noref() -> glossa::retrieve::rerank::Refresher<'static> {
    static W: std::sync::OnceLock<glossa::index::worker::Worker> = std::sync::OnceLock::new();
    let w = W.get_or_init(|| {
        let p = std::path::Path::new(".");
        glossa::index::worker::Worker::inline(
            glossa::index::worker::single_root(p),
            p.to_path_buf(),
        )
    });
    glossa::retrieve::rerank::Refresher {
        worker: w,
        budget: std::time::Duration::ZERO,
    }
}

fn grep_text(root: &std::path::Path, idx: &DocIndex, pattern: &str, opts: GrepOpts) -> String {
    glossa::tools::grep(root, idx, pattern, &opts, &TraceLog::disabled(), &noref()).text
}

/// The ORDER of grep's chunk blocks is deliberately NOT pinned, because it is not stable: two runs
/// of this same fixture against this same code produced `manual.pdf` first and then
/// `notes/service.md` first. So this pins the blocks and the blank line between them, sorted. The
/// instability itself is a finding, not a property to enshrine — one grep call can hand a reader a
/// different first hit than the next.
#[test]
fn grep_hit_answer() {
    let (d, i) = corpus();
    let out = grep_text(d.path(), &i, "M6", GrepOpts::default());
    let mut blocks: Vec<&str> = out.split("\n\n").collect();
    blocks.sort_unstable();
    assert_eq!(
        blocks,
        vec![
            "manual.pdf#1\n: The brake assembly uses bolt M6 at torque 25 Nm.",
            "notes/service.md#1\n: Torque the M6 bolt to 25 Nm after every inspection.",
        ],
        "grep hit rendering moved:\n{out}"
    );
}

#[test]
fn grep_hit_answer_with_context() {
    let (d, i) = corpus();
    let opts = GrepOpts {
        before: 1,
        after: 1,
        ..GrepOpts::default()
    };
    let out = grep_text(d.path(), &i, "aluminium", opts);
    assert_eq!(
        out,
        "manual.pdf#1\n- The brake assembly uses bolt M6 at torque 25 Nm.\n: The housing is aluminium.",
        "grep context rendering moved:\n{out}"
    );
}

#[test]
fn grep_zero_hit_advisory_for_a_plain_pattern() {
    let (d, i) = corpus();
    let out = grep_text(d.path(), &i, "rhinoceros", GrepOpts::default());
    assert_eq!(
        out,
        "(no matches) — the pattern matched no line. It is likely too specific: try ONE or two distinctive words, not a long regex with .* or | alternations. If you meant your text literally, set fixed:true. Fall back to search (morphology-aware BM25) when you don't know the exact string.",
        "the plain-pattern advisory moved:\n{out}"
    );
}

#[test]
fn grep_zero_hit_advisory_warns_a_regex_off_fixed_true() {
    let (d, i) = corpus();
    let out = grep_text(d.path(), &i, "R750|Dell|PowerEdge", GrepOpts::default());
    assert_eq!(
        out,
        "(no matches) — the pattern matched no line. It is likely too specific: try ONE or two distinctive words, not a long regex with .* or | alternations. Do NOT add fixed:true to this pattern — it would search for the regex characters themselves; drop the alternation and grep ONE term instead. Fall back to search (morphology-aware BM25) when you don't know the exact string.",
        "the regex advisory moved:\n{out}"
    );
}

#[test]
fn grep_zero_hit_advisory_names_multiline_for_a_cross_line_pattern() {
    let (d, i) = corpus();
    let out = grep_text(d.path(), &i, "brake.*aluminium", GrepOpts::default());
    assert_eq!(
        out,
        "(no matches) — the pattern matched no line, and it spans with `.`, which STOPS at the end of a line. A chunk is a whole page or section, so the parts you are joining are probably on DIFFERENT lines: retry this same pattern with multiline:true. If that is still empty, the pattern is too specific — try ONE or two distinctive words. Do NOT add fixed:true to this pattern — it would search for the regex characters themselves; drop the alternation and grep ONE term instead.",
        "the multiline advisory moved:\n{out}"
    );
}

#[test]
fn grep_rejected_pattern_is_content_not_an_error() {
    let (d, i) = corpus();
    let out = glossa::tools::grep(
        d.path(),
        &i,
        "(unclosed",
        &GrepOpts::default(),
        &TraceLog::disabled(),
        &noref(),
    );
    assert!(!out.error, "a rejected pattern must stay content");
    assert!(
        out.text.starts_with("grep error: ")
            && out.text.ends_with(
                "That pattern failed as a regex. Set fixed:true to match it as a literal string, \
                 or simplify it to one or two distinctive words."
            ),
        "the rejected-pattern answer moved:\n{}",
        out.text
    );
}

#[test]
fn glob_answer() {
    let (_d, i) = corpus();
    let out = glossa::tools::glob(&i, "**/*", &TraceLog::disabled()).text;
    assert_eq!(
        out, "manual.pdf  (2 chunks)\nnotes/service.md  (1 chunks)",
        "glob rendering moved:\n{out}"
    );
}

#[test]
fn glob_empty_answer() {
    let (_d, i) = corpus();
    let out = glossa::tools::glob(&i, "*.xlsx", &TraceLog::disabled()).text;
    assert_eq!(
        out,
        "(no documents match — ripgrep -g glob syntax: use * or **/* or *.{pdf,md}; matches PATHS not content; use search or grep for text)",
        "the empty-glob answer moved:\n{out}"
    );
}

#[test]
fn glob_rejected_pattern_is_content_not_an_error() {
    let (_d, i) = corpus();
    let out = glossa::tools::glob(&i, "a[", &TraceLog::disabled());
    assert!(!out.error, "a rejected glob must stay content");
    assert!(
        out.text.contains("glob error: "),
        "the rejected-glob answer moved:\n{}",
        out.text
    );
}

#[test]
fn search_answer() {
    let (d, i) = corpus();
    let (out, hits) = glossa::tools::search(
        &i,
        &d.path().join(".glossa"),
        "brake torque",
        10,
        None,
        None,
        &TraceLog::disabled(),
        None,
        &glossa::retrieve::rerank::Refresher {
            worker: &glossa::index::worker::Worker::inline(
                glossa::index::worker::single_root(d.path()),
                d.path().to_path_buf(),
            ),
            budget: std::time::Duration::from_millis(0),
        },
    );
    assert!(!hits.is_empty(), "the fixture must produce hits");
    assert_eq!(
        out.text,
        "manual.pdf#1 · p.1 · The brake assembly uses bolt M6 at torque 25 Nm.\nThe housing is aluminium\nmanual.pdf#2 · p.2 · Replacement interval for the brake pad is 40000 km\nnotes/service.md#1 · Service · Torque the M6 bolt to 25 Nm after every inspection\n\nmatch profile (chunks containing each term, rarest first): brake=2, torque=2",
        "search rendering moved:\n{}",
        out.text
    );
}

#[test]
fn search_empty_answer() {
    let (d, i) = corpus();
    let (out, _) = glossa::tools::search(
        &i,
        &d.path().join(".glossa"),
        "rhinoceros",
        10,
        None,
        None,
        &TraceLog::disabled(),
        None,
        &glossa::retrieve::rerank::Refresher {
            worker: &glossa::index::worker::Worker::inline(
                glossa::index::worker::single_root(d.path()),
                d.path().to_path_buf(),
            ),
            budget: std::time::Duration::from_millis(0),
        },
    );
    assert!(!out.error, "an empty search must stay content");
    assert_eq!(
        out.text,
        "(no results)\n\nmatch profile (chunks containing each term, rarest first): rhinoceros=0 (not in corpus)",
        "the empty-search answer moved:\n{}",
        out.text
    );
}

#[test]
fn fd_listing_answer() {
    let (d, i, roots) = file_corpus();
    let out = glossa::tools::fd(
        &i,
        &roots,
        d.path(),
        &glossa::fdq::Flags::default(),
        &TraceLog::disabled(),
    )
    .text;
    assert_eq!(
        mask_volatile(&out),
        "manual.md\nnotes\nnotes/service.md\n\nas-of: <DATE><TIME>  matches: 3",
        "fd listing moved:\n{out}"
    );
}

#[test]
fn fd_empty_answer() {
    let (d, i, roots) = file_corpus();
    let flags = glossa::fdq::Flags {
        pattern: Some("rhinoceros".into()),
        ..glossa::fdq::Flags::default()
    };
    let out = glossa::tools::fd(&i, &roots, d.path(), &flags, &TraceLog::disabled());
    assert!(!out.error, "an empty fd must stay content");
    assert_eq!(
        mask_volatile(&out.text),
        "(nothing matched — the pattern is a REGEX over the NAME with smart case, `path` is a key prefix inside this corpus, and `-e`/extension reads the name's extension)\n\nas-of: <DATE><TIME>  matches: 0",
        "the empty-fd answer moved:\n{}",
        out.text
    );
}
