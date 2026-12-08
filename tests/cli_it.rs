use assert_cmd::Command;
use predicates::prelude::PredicateBooleanExt;
use predicates::str::contains;
use std::fs;

#[test]
fn kb_search_prints_matching_lines() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Intro\nthe cat sat\n").unwrap();

    let mut cmd = Command::cargo_bin("kb").unwrap();
    cmd.args(["search", "--scan", "cat", dir.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(contains("Intro").and(contains("the cat sat")));
}

#[test]
fn kb_search_word_flag_excludes_substring() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# H\ncategory only\n").unwrap();

    let mut cmd = Command::cargo_bin("kb").unwrap();
    cmd.args([
        "search",
        "--scan",
        "cat",
        "-w",
        dir.path().to_str().unwrap(),
    ])
    .assert()
    .success()
    .stdout(predicates::str::is_empty());
}

#[test]
fn search_then_read_by_number() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("note.md"), b"# Title\nhello world here\n").unwrap();

    // pretty search numbers the hit
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--scan", "hello", "--format", "pretty"])
        .assert()
        .success()
        .stdout(contains("#1").and(contains("note.md")));

    // read by number resolves the recorded hit and prints its text
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["read", "1"])
        .assert()
        .success()
        .stdout(contains("hello world here"));
}

#[test]
fn kb_cat_dumps_full_file_text_without_index() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("doc.md");
    fs::write(&f, b"# Title\nfirst section\n\n# Two\nsecond section\n").unwrap();

    // `cat` prints the whole extracted text (every section), directly from the file.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["cat", f.to_str().unwrap()])
        .assert()
        .success()
        .stdout(contains("first section").and(contains("second section")));
    // ...and it does not build an index (no `.glossa` litter) — a true one-shot read.
    assert!(
        !dir.path().join(".glossa").exists(),
        "cat must not create an index"
    );
}

#[test]
fn kb_cat_missing_file_errors() {
    Command::cargo_bin("kb")
        .unwrap()
        .args(["cat", "does-not-exist.pdf"])
        .assert()
        .failure();
}

#[test]
fn index_file_flag_reindexes_one_document() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Title\noldtok\n").unwrap();

    // Build the initial index.
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["index"])
        .assert()
        .success();

    // Edit the file in place (same length, so size-based change detection alone can't catch it).
    fs::write(dir.path().join("a.md"), b"# Title\nnewtok\n").unwrap();

    // Reindex just that one file.
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["index", "--file", "a.md"])
        .assert()
        .success();

    // The updated content is now searchable.
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "newtok"])
        .assert()
        .success()
        .stdout(contains("a.md"));
}

/// The last non-empty lines of `s`, in original order (helper for summary-block assertions).
fn last_nonempty_lines(s: &str, n: usize) -> Vec<&str> {
    let mut rev: Vec<&str> = s
        .lines()
        .rev()
        .filter(|l| !l.trim().is_empty())
        .take(n)
        .collect();
    rev.reverse();
    rev
}

#[test]
fn search_pretty_ends_with_summary_block() {
    // CLI output contract: `search --format pretty` (the interactive/pretty path) must end its
    // stdout with the shared `cli_fmt::summary` block — a dim `─` rule, then `results: N`.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Intro\nthe cat sat\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--format", "pretty", "cat"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    let tail = last_nonempty_lines(&stdout, 2);
    assert_eq!(
        tail.len(),
        2,
        "expected separator + summary line, got:\n{stdout}"
    );
    assert!(
        tail[0].chars().all(|c| c == '\u{2500}'),
        "line above summary must be the `\u{2500}` rule: {:?}",
        tail[0]
    );
    assert!(
        tail[1].contains("results:"),
        "last stdout line must be the summary: {:?}",
        tail[1]
    );
}

#[test]
fn search_rg_format_has_no_summary_block() {
    // The rg-style output mode is a grep-compatibility contract: piping `kb search --format rg`
    // must never gain a trailing summary line, or downstream `| wc -l` / `| awk` breaks.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Intro\nthe cat sat\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--format", "rg", "cat"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        !stdout.contains("results:"),
        "rg-format stdout must stay grep-compatible (no summary block):\n{stdout}"
    );
}

#[test]
fn search_pretty_shows_the_match_profile_before_the_summary() {
    // Which query terms exist in the corpus, rarest first — a term entirely absent is the point
    // of the feature, so it must be unmistakable.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Intro\nthe cat sat\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--format", "pretty", "cat nonexistentzzz"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        stdout.contains("match profile") && stdout.contains("nonexistentzzz=0 (not in corpus)"),
        "pretty search must report the match profile with an unmistakable zero:\n{stdout}"
    );
    // Still ends with the separator + summary block — the profile line sits BEFORE it, not after.
    let tail = last_nonempty_lines(&stdout, 2);
    assert_eq!(
        tail.len(),
        2,
        "expected separator + summary line, got:\n{stdout}"
    );
    assert!(
        tail[0].chars().all(|c| c == '\u{2500}') && tail[1].contains("results:"),
        "the summary block must stay last: {tail:?}"
    );
}

#[test]
fn search_rg_format_has_no_match_profile() {
    // Same grep-compatibility contract as the summary block: `--format rg` must stay
    // byte-for-byte parseable, so the match profile (a pretty-mode affordance) must not appear.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Intro\nthe cat sat\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--format", "rg", "cat nonexistentzzz"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        !stdout.contains("match profile"),
        "rg-format stdout must stay grep-compatible (no match profile):\n{stdout}"
    );
}

#[test]
fn grep_stdout_stays_pipe_compatible_no_summary() {
    // `grep` has no `--format` flag; its pretty-vs-pipe gate is `stdout_is_tty()`, which is always
    // false under assert_cmd's captured pipe — exactly the case that must stay grep-compatible
    // (no trailing summary line to break `kb grep ... | ...` pipelines).
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# H\nneedle here\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["grep", "needle"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        stdout.contains("needle"),
        "grep must still find the match:\n{stdout}"
    );
    assert!(
        !stdout.contains("matches:") && !stdout.contains("files:"),
        "piped grep stdout must stay rg-compatible (no summary block):\n{stdout}"
    );
}

/// The parity this closes: `kb grep` used to call the core directly, so the notebook — where a
/// scanned document's recognised text lives — was reachable from the MCP tool and from nothing
/// else. The command line now goes through the same tool and takes the same `path` argument.
///
/// Gated: without the `notebook` feature there is no note space to reach, and no `glossa::notebook`
/// to write the fixture with.
#[cfg(feature = "notebook")]
#[test]
fn grep_reaches_a_notebook_note_from_the_command_line() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("scan.md"),
        b"# Scan

no text layer here
",
    )
    .unwrap();

    // Index first, then write the note through the notebook itself rather than guessing its layout.
    glossa::index::store::index_dir(dir.path(), true).unwrap();
    let idx = glossa::index::store::DocIndex::open_or_create(dir.path()).unwrap();
    let reply = glossa::notebook::note(
        dir.path(),
        &idx,
        "scan.md",
        "ocr.md",
        "Recognised: torque 25 Nm on bolt M6.",
        false,
    );
    assert!(
        reply.starts_with("Noted"),
        "fixture note not written: {reply}"
    );

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["grep", "--path", "scan.md/ocr.md", "torque"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        stdout.contains("torque 25 Nm"),
        "the note's line must be found:
{stdout}"
    );
    assert!(
        stdout.contains("scan.md/ocr.md"),
        "and cited by its note address:
{stdout}"
    );
}

#[test]
fn glob_ends_with_summary_block() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# H\nbody one\n").unwrap();
    fs::write(dir.path().join("b.md"), b"# H2\nbody two\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["glob", "*.md"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    let tail = last_nonempty_lines(&stdout, 2);
    assert_eq!(
        tail.len(),
        2,
        "expected separator + summary line, got:\n{stdout}"
    );
    assert!(
        tail[0].chars().all(|c| c == '\u{2500}'),
        "separator: {:?}",
        tail[0]
    );
    assert!(
        tail[1].contains("docs: 2"),
        "last stdout line: {:?}",
        tail[1]
    );
}

#[test]
fn index_ends_with_summary_block() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Title\nbody text\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["index"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    let tail = last_nonempty_lines(&stdout, 2);
    assert_eq!(
        tail.len(),
        2,
        "expected separator + summary line, got:\n{stdout}"
    );
    assert!(
        tail[0].chars().all(|c| c == '\u{2500}'),
        "separator: {:?}",
        tail[0]
    );
    assert!(
        tail[1].contains("added:") && tail[1].contains("elapsed:"),
        "last stdout line: {:?}",
        tail[1]
    );
}

#[test]
fn index_force_folds_generalize_counts_into_the_one_final_summary() {
    // Regression: `--force` used to print its own trailing "generalized: ..." line AFTER the
    // index summary, violating "exactly one summary block, last". Its counts must fold into the
    // SAME final summary instead.
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.md"), b"# Title\nbody text\n").unwrap();

    let assert = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["index", "--force"])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&assert.get_output().stdout).to_string();
    assert!(
        !stdout.contains("generalized:"),
        "the old separate generalize line must be folded into the summary:\n{stdout}"
    );
    // The summary block is the last stdout content — a `─` rule then the counts. It may render on
    // one line or several (a wide summary wraps to one pair per line), so assert the block region
    // carries the headline counts rather than pinning an exact line position.
    assert!(
        stdout.contains('\u{2500}'),
        "summary separator rule present:\n{stdout}"
    );
    let tail = last_nonempty_lines(&stdout, 8).join("\n");
    assert!(
        tail.contains("added:") && tail.contains("elapsed:"),
        "the final summary block must carry the index counts:\n{stdout}"
    );
}

#[test]
fn read_and_cat_emit_raw_content_only_no_summary_block() {
    // Carve-out (CLI output contract): `read`/`cat` are content dumps, not reporting commands —
    // their stdout is the document's extracted text (pipe-safe to an agent/grep), never a trailing
    // `cli_fmt::summary` block. Content is colon-free so a summary-shaped line can't hide in it.
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("doc.md");
    let content = "# Title\nfirst section body\n\nsecond section body\n";
    fs::write(&f, content).unwrap();

    // No trailing `cli_fmt::summary` block: no full-width `─` rule (piped output — the `read`
    // number-shortcut only prints its `── p · loc ──` header on a TTY) and no `label: value` line.
    let assert_content_only = |sub: &str, stdout: &str| {
        assert!(
            !stdout.contains('\u{2500}'),
            "`kb {sub}` stdout must not contain the summary separator rule:\n{stdout}"
        );
        let last_line = stdout
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("");
        assert!(
            !last_line.contains(": "),
            "`kb {sub}` stdout must not end with a `label: value` summary line: {last_line:?}"
        );
    };

    // `cat` dumps the whole raw file text straight from disk.
    let cat = Command::cargo_bin("kb")
        .unwrap()
        .args(["cat", f.to_str().unwrap()])
        .assert()
        .success();
    let cat_out = String::from_utf8_lossy(&cat.get_output().stdout).to_string();
    assert!(
        cat_out.contains("second section body"),
        "`kb cat` body:\n{cat_out}"
    );
    assert_content_only("cat", &cat_out);

    // `read <#>` prints the raw chunk body of the last search's Nth hit (the `read` contract is
    // index-based now — a filesystem path is `cat`'s job; `read path#N` mirrors the MCP tool).
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--scan", "section", "--format", "pretty"])
        .assert()
        .success();
    let read = Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["read", "1"])
        .assert()
        .success();
    let read_out = String::from_utf8_lossy(&read.get_output().stdout).to_string();
    assert!(
        !read_out.trim().is_empty(),
        "`kb read 1` must print the chunk body:\n{read_out}"
    );
    assert_content_only("read", &read_out);
}

#[test]
fn zero_hit_search_preserves_last_search() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("note.md"), b"# Title\nhello world here\n").unwrap();
    // first search records a hit
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--scan", "hello"])
        .assert()
        .success();
    // a search with no matches must NOT clobber the recorded hit
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["search", "--scan", "zzznomatchxyz"])
        .assert()
        .success();
    // read 1 still resolves the earlier hit
    Command::cargo_bin("kb")
        .unwrap()
        .current_dir(dir.path())
        .args(["read", "1"])
        .assert()
        .success()
        .stdout(predicates::str::contains("hello world here"));
}

/// End-to-end on the real binary: the split layout, then the mistake that destroys the index —
/// `kb index <state-dir>` with `--root` dropped, so the state dir becomes the corpus. `.glossa` is
/// skipped by the walk and the zero-files hold covers an empty state dir, but the stray `notes.md`
/// below is enough to make it look populated, and before the guard the share's documents were
/// pruned (`docs: 2` -> `docs: 1`).
///
/// This asserts the refusal through the actual CLI, not the predicate: a unit test of the predicate
/// passes whether or not anything calls it.
#[test]
fn kb_index_refuses_a_state_directory_as_the_corpus() {
    let share = tempfile::tempdir().unwrap();
    let state = tempfile::tempdir().unwrap();
    fs::write(share.path().join("a.md"), b"# A\nthe first real document\n").unwrap();
    fs::write(
        share.path().join("b.md"),
        b"# B\nthe second real document\n",
    )
    .unwrap();

    // The split layout, built the intended way: documents on the share, state kept locally.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index", "--root"])
        .arg(format!("docs={}", share.path().display()))
        .arg("--state-dir")
        .arg(state.path())
        .assert()
        .success();
    let manifest = state.path().join(".glossa").join("manifest.json");
    assert!(
        fs::read_to_string(&manifest).unwrap().contains("docs/a.md"),
        "the split-layout index must list the share's documents to begin with"
    );

    // One indexable file of the state dir's own, which is all it took to defeat the zero-files hold.
    fs::write(state.path().join("notes.md"), b"# N\nstray but indexable\n").unwrap();

    // The mistake: the state dir handed in as the corpus, `--root` forgotten.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index"])
        .arg(state.path())
        .arg("--state-dir")
        .arg(state.path())
        .assert()
        .failure()
        .stderr(
            contains("refusing to index the state directory as a corpus")
                .and(contains("--root <corpus>")),
        );

    // The point of refusing: the real documents are still in the index.
    let after = fs::read_to_string(&manifest).unwrap();
    assert!(
        after.contains("docs/a.md") && after.contains("docs/b.md"),
        "the refusal must leave the indexed documents untouched: {after}"
    );
}

/// The companion to the test above, on the real binary: an ordinary co-located corpus — whose root
/// legitimately grows a `.glossa` of its own — still indexes. The guard must never reach it.
#[test]
fn kb_index_still_indexes_a_default_layout_corpus_whose_root_holds_dot_glossa() {
    let corpus = tempfile::tempdir().unwrap();
    fs::write(corpus.path().join("a.md"), b"# A\nthe only document\n").unwrap();

    // First pass creates `<corpus>/.glossa` — the state base IS the corpus root here.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index"])
        .arg(corpus.path())
        .assert()
        .success();
    assert!(corpus
        .path()
        .join(".glossa")
        .join("manifest.json")
        .is_file());

    // Second pass, with the `.glossa` now present, must still succeed.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index"])
        .arg(corpus.path())
        .assert()
        .success();
    assert!(
        fs::read_to_string(corpus.path().join(".glossa").join("manifest.json"))
            .unwrap()
            .contains("a.md")
    );
}

/// The fixture tree the fd acceptance criteria are written against: nested folders, one EMPTY
/// folder, an RTF saved as `.doc`, and one extensionless file. No corpus values — all synthetic.
fn fd_fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("manuals/deep")).unwrap();
    fs::create_dir_all(dir.path().join("manuals/empty")).unwrap();
    fs::write(
        dir.path().join("manuals/CODESYS Control V3.md"),
        b"# Runtime\ncontrol\n",
    )
    .unwrap();
    fs::write(dir.path().join("manuals/deep/notes.md"), b"# Deep\nnotes\n").unwrap();
    fs::write(
        dir.path().join("rtf-inside.doc"),
        br"{\rtf1\ansi hello rtf}",
    )
    .unwrap();
    fs::write(dir.path().join("README"), b"plain text, no extension\n").unwrap();
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index", dir.path().to_str().unwrap()])
        .assert()
        .success();
    dir
}

fn fd(dir: &std::path::Path, args: &[&str]) -> assert_cmd::assert::Assert {
    let mut cmd = Command::cargo_bin("kb").unwrap();
    cmd.current_dir(dir);
    cmd.arg("fd");
    cmd.args(args);
    cmd.assert().success()
}

#[test]
fn kb_fd_matches_the_basename_with_smart_case() {
    let dir = fd_fixture();
    fd(dir.path(), &["codesys"]).stdout(contains("manuals/CODESYS Control V3.md"));
    // `-s` turns smart case off, so a lower-case pattern misses a mixed-case name.
    fd(dir.path(), &["-s", "codesys"]).stdout(contains("CODESYS").not());
    // `-p` additionally matches a key whose DIRECTORY carries the word.
    fd(dir.path(), &["-p", "manuals"]).stdout(contains("manuals/deep/notes.md"));
    fd(dir.path(), &["manuals"]).stdout(contains("manuals/deep/notes.md").not());
}

#[test]
fn kb_fd_reads_the_extension_from_the_name_not_the_stored_type() {
    let dir = fd_fixture();
    // The file is RTF inside, so the index stores `file_type = "rtf"` — but it is named `.doc`,
    // and `-e` answers from the name.
    fd(dir.path(), &["-e", "doc"]).stdout(contains("rtf-inside.doc"));
    fd(dir.path(), &["-e", "rtf"]).stdout(contains("rtf-inside.doc").not());
    // The extensionless file answers neither.
    fd(dir.path(), &["-e", "md"]).stdout(contains("README").not());
}

#[test]
fn kb_fd_lists_folders_including_an_empty_one() {
    let dir = fd_fixture();
    // This is what `dirsig` buys: a folder holding no indexed document cannot be derived from
    // the index's keys.
    fd(dir.path(), &["-t", "d"]).stdout(contains("manuals/empty"));
    fd(dir.path(), &["-t", "f"]).stdout(contains("manuals/empty").not());
}

#[test]
fn kb_fd_short_format_is_bare_keys_and_max_results_says_it_truncated() {
    let dir = fd_fixture();
    fd(dir.path(), &["-e", "md"])
        .stdout(contains("chunks=").not())
        .stdout(contains("docs=").not());
    fd(dir.path(), &["-l", "-e", "md"]).stdout(contains("chunks="));
    fd(dir.path(), &["--max-results", "1", "-e", "md"])
        .stdout(contains("matches").and(contains("truncated")));
}

#[test]
fn kb_fd_depth_counts_segments_under_the_root() {
    let dir = fd_fixture();
    fd(dir.path(), &["-d", "1"])
        .stdout(contains("manuals").and(contains("manuals/deep/notes.md").not()));
    fd(dir.path(), &["--exact-depth", "3"]).stdout(contains("manuals/deep/notes.md"));
}

#[test]
fn kb_fd_two_identical_date_queries_a_moment_apart_agree() {
    // Spec acceptance 6. The window moves with the wall clock, so two calls resolve slightly
    // different bounds — the SET and the reported as-of must still be identical, or an agent
    // cannot tell a corpus that changed from one that merely got asked twice.
    let dir = fd_fixture();
    let run_once = || {
        let mut cmd = Command::cargo_bin("kb").unwrap();
        cmd.current_dir(dir.path());
        cmd.env("GLOSSA_MIN_RESCAN_MS", "600000");
        cmd.args(["fd", "--changed-within", "1m"]);
        let assert = cmd.assert().success();
        String::from_utf8_lossy(&assert.get_output().stdout).to_string()
    };
    let first = run_once();
    let second = run_once();

    let keys = |s: &str| -> Vec<String> {
        s.lines()
            .take_while(|l| !l.trim().is_empty() && !l.contains('\u{2500}'))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(keys(&first), keys(&second), "{first}\n---\n{second}");
    let as_of = |s: &str| -> String {
        s.lines()
            .find(|l| l.contains("as-of"))
            .unwrap_or_default()
            .to_string()
    };
    assert!(!as_of(&first).is_empty(), "no as-of in:\n{first}");
    assert_eq!(as_of(&first), as_of(&second), "the as-of must not drift");
}

#[test]
fn kb_fd_depth_under_a_scope_counts_from_the_scope() {
    // `fd . manuals/ -d 1` lists what is directly inside manuals/, not the folder itself.
    let dir = fd_fixture();
    fd(dir.path(), &["--max-depth", "1", "", "manuals/"])
        .stdout(contains("manuals/deep").and(contains("manuals/deep/notes.md").not()));
}
