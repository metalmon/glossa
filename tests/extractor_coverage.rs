use assert_cmd::Command;
use predicates::prelude::PredicateBooleanExt;
use predicates::str::contains;
use std::fs;

/// End-to-end: the ripgrep-style scan (which routes through `extract_file`) must surface
/// unique needles from .txt / .csv / .html files; binary .png must be silently skipped, and
/// .json must NOT be surfaced at all — nothing parses it, so it is no longer indexed.
#[test]
fn extractor_coverage_text_formats() {
    let dir = tempfile::tempdir().unwrap();

    // Each fixture contains one needle that does not appear in any other file.
    fs::write(dir.path().join("notes.txt"), b"alpha apricot avocado").unwrap();
    fs::write(dir.path().join("data.json"), br#"{"fruit":"bananaberry"}"#).unwrap();
    fs::write(dir.path().join("table.csv"), b"name,score\ncranberry,9\n").unwrap();
    // damsonfruit is inside a tag — the HTML extractor must strip tags and expose it.
    fs::write(
        dir.path().join("page.html"),
        b"<h1>Heading</h1><p>damsonfruit</p>",
    )
    .unwrap();
    // Binary blob: must be silently skipped — indexing must not crash.
    fs::write(
        dir.path().join("blob.png"),
        [0x89u8, b'P', b'N', b'G', 0x00, 0x01, 0x02],
    )
    .unwrap();

    // `index` is optional for the default scan but exercises the index path end-to-end.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["index", dir.path().to_str().unwrap()])
        .assert()
        .success();

    // Each needle is unique to exactly one file.  The scan output must contain it.
    for needle in ["apricot", "cranberry", "damsonfruit"] {
        Command::cargo_bin("kb")
            .unwrap()
            .args(["search", needle, dir.path().to_str().unwrap()])
            .assert()
            .success()
            .stdout(contains(needle));
    }

    // `.json` is deliberately NOT indexed: nothing parses its structure, so the flat window reader
    // would label every chunk with an empty string and each would become a graph node no lookup can
    // ever match. Measured on a real corpus, `.json` supplied 112,287 such nameless sections.
    // Asserted rather than deleted, so an accidental re-inclusion fails here instead of shipping.
    Command::cargo_bin("kb")
        .unwrap()
        .args(["search", "bananaberry", dir.path().to_str().unwrap()])
        .assert()
        .success()
        .stdout(contains("bananaberry").not());
}
