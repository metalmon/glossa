//! A golden pin on what a served corpus ADVERTISES: every tool's name, description and argument
//! schema, exactly as an MCP client receives them today.
//!
//! The catalog (`src/tools/registry.rs`) is becoming the one declaration of every tool, and the
//! description a client sees will start coming from it instead of from the `#[tool]` attribute
//! literal. That is a change to the words a model reads before it picks a tool, so it needs the
//! same protection as the answers themselves: a pin taken BEFORE the move, from outside the crate,
//! through the live server.
//!
//! The expectation lives in `tests/fixtures/tool_declarations.golden.txt` rather than inline,
//! because 26 tools' descriptions and schemas are tens of kilobytes and a reviewer should read the
//! diff as text, not as a Rust literal. **Regenerate deliberately, never reflexively**: run with
//! `GLOSSA_BLESS_TOOL_DECLARATIONS=1` to rewrite the golden, then read `git diff` on it and decide
//! whether the new wording and shapes are what was intended.
//!
//! **A red here is not a regression by default** — it means the advertised surface moved. What it
//! catches: a description silently drifting from the catalog, a schema losing a field, a tool
//! appearing or disappearing from a profile.
//!
//! Profile `Full` with the graph on is pinned, because that is the widest surface: every other
//! profile is a subset of it, and the runtime gates that narrow it (graph, verify, source files,
//! images) are covered by unit tests in the catalog.
//!
//! **The advertised set is a function of the BUILD FEATURES**, so this golden describes exactly one
//! of them: `server` + `notebook`, without `constraint` — the default release surface. Two features
//! change the catalog (`notebook` adds the note tools, `constraint` adds two more), so a single
//! golden cannot describe more than one combination; this file is gated to that one rather than
//! grown a mask per feature. If a third feature ever gates a tool, gate it here too — do not try to
//! make one golden cover both answers.

#![cfg(all(feature = "server", feature = "notebook", not(feature = "constraint")))]

use glossa::mcp::{GlossaServer, Profile, ServerFlags};
use glossa::root::Root;

const GOLDEN: &str = "tests/fixtures/tool_declarations.golden.txt";
const BLESS: &str = "GLOSSA_BLESS_TOOL_DECLARATIONS";

/// One line per tool, then its schema pretty-printed, so a diff points at the field that moved.
fn render_declarations() -> String {
    let d = tempfile::tempdir().expect("tempdir");
    std::fs::write(d.path().join("doc.md"), "# Doc\n\nbody\n").expect("write doc");
    let roots = vec![Root {
        label: String::new(),
        path: d.path().to_path_buf(),
    }];
    let srv = GlossaServer::new(
        roots,
        d.path().to_path_buf(),
        Profile::Full,
        false,
        ServerFlags::default(),
    );
    let mut specs = srv.tool_specs();
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    let mut out = String::new();
    for t in specs {
        out.push_str(&format!("=== {}\n", t.name));
        out.push_str(t.description.as_deref().unwrap_or("(no description)"));
        out.push('\n');
        let schema = serde_json::to_string_pretty(&*t.input_schema).expect("schema serialises");
        out.push_str(&schema);
        out.push_str("\n\n");
    }
    out
}

#[test]
fn the_advertised_tool_declarations_match_the_golden() {
    let actual = render_declarations();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN);
    if std::env::var_os(BLESS).is_some() {
        std::fs::create_dir_all(path.parent().expect("fixtures dir")).expect("mkdir");
        std::fs::write(&path, &actual).expect("write golden");
        eprintln!("blessed {}", path.display());
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "reading {}: {e}\nrun with {BLESS}=1 to create it",
            path.display()
        )
    });
    // Compared line by line: the first differing line is the useful part of the message, and the
    // whole file is tens of kilobytes.
    let (mut a, mut b) = (actual.lines(), expected.lines());
    let mut n = 0;
    loop {
        n += 1;
        match (a.next(), b.next()) {
            (None, None) => break,
            (x, y) if x == y => continue,
            (x, y) => panic!(
                "advertised declarations moved at line {n} of {GOLDEN}\n  served: {:?}\n  golden: {:?}\nRead the whole diff, then rerun with {BLESS}=1 if the change was intended.",
                x.unwrap_or("<end of served output>"),
                y.unwrap_or("<end of golden>")
            ),
        }
    }
}
