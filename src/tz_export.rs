//! Generate TensorZero tool config from the live MCP tool definitions.
//!
//! `dump(config_dir)` writes `tools/<name>.json` for every tool exposed by
//! `GlossaServer` in Reader profile, then splices the `[tools.*]` blocks and
//! the `tools = [...]` function-level list into the marked regions of
//! `tensorzero.toml`.  The markers must already exist in the toml file; if they
//! are absent the function returns a helpful error.

use anyhow::Context;
use std::path::Path;

// ── helpers ──────────────────────────────────────────────────────────────────

/// TOML-quote a single-line string: escape `\` and `"`, then wrap in `"…"`.
/// Descriptions produced by the `#[schemars(description = "…")]` macro are
/// always single-line, so we never need a TOML multi-line literal.
fn toml_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Replace the content between the first line that *starts with* `start_prefix`
/// and the next line that *starts with* `end_prefix` with `replacement`.
/// Both marker lines are preserved; only the text between them changes.
fn splice(
    content: &str,
    start_prefix: &str,
    end_prefix: &str,
    replacement: &str,
) -> anyhow::Result<String> {
    let nl = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = content.lines().collect();
    let mut start_idx = None;
    let mut end_idx = None;

    for (i, line) in lines.iter().enumerate() {
        // Only treat a line as a marker when it starts with `#` (markers are TOML comments).
        // This prevents content lines like `description = "# >>> GENERATED ..."` from
        // being mis-matched on a second chained splice call.
        if start_idx.is_none()
            && line.trim_start().starts_with('#')
            && line.starts_with(start_prefix)
        {
            start_idx = Some(i);
        } else if start_idx.is_some()
            && end_idx.is_none()
            && line.trim_start().starts_with('#')
            && line.starts_with(end_prefix)
        {
            end_idx = Some(i);
        }
    }

    let start = start_idx.ok_or_else(|| {
        anyhow::anyhow!(
            "Missing marker '{}' in tensorzero.toml — add it once per the task brief.",
            start_prefix
        )
    })?;
    let end = end_idx.ok_or_else(|| {
        anyhow::anyhow!(
            "Missing closing marker '{}' in tensorzero.toml — add it once per the task brief.",
            end_prefix
        )
    })?;

    // Normalise the replacement to use the dominant line ending of the source file.
    let replacement_nl: std::borrow::Cow<str> = if nl == "\r\n" {
        std::borrow::Cow::Owned(replacement.replace("\r\n", "\n").replace('\n', "\r\n"))
    } else {
        std::borrow::Cow::Borrowed(replacement)
    };

    let mut result = String::with_capacity(content.len() + replacement_nl.len());
    // Include the start marker line itself.
    for line in &lines[..=start] {
        result.push_str(line);
        result.push_str(nl);
    }
    // The new content between the markers.
    result.push_str(&replacement_nl);
    // The end marker line and everything after it.
    for line in &lines[end..] {
        result.push_str(line);
        result.push_str(nl);
    }
    Ok(result)
}

/// Fetch the `verify` tool's spec (name/description/input_schema) from an isolated scratch
/// workspace with a hand-written, force-calibrated `.glossa/ontology.toml` — used only when the
/// real dump CWD's own `.glossa` has verify disabled/uncalibrated, so `full_tools` (built from the
/// live CWD) dropped the route entirely (`GlossaServer::new`'s fail-closed `disable_route`,
/// src/mcp.rs). Isolated on purpose: a global env-var override (`GLOSSA_VERIFY_ENABLED`) would work
/// too but is process-global mutable state, unsafe to flip from `dump()` while other tests may be
/// constructing `GlossaServer`s in parallel threads expecting the real default. A throwaway
/// directory has no such side effect. Returns `Ok(None)` only if the registry ever drops `verify`
/// entirely (nothing to backfill — the tools=[...] regions won't reference it either).
fn fetch_verify_tool_spec() -> anyhow::Result<Option<rmcp::model::Tool>> {
    let dir = std::env::temp_dir().join(format!(
        "glossa-tz-export-verify-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ));
    std::fs::create_dir_all(dir.join(".glossa"))
        .with_context(|| format!("create scratch dir {}", dir.display()))?;
    std::fs::write(
        dir.join(".glossa").join("ontology.toml"),
        "[verify]\nenabled = true\n[verify.threshold]\nsingle = 0.5\nmulti = 0.5\n",
    )
    .with_context(|| format!("write scratch ontology under {}", dir.display()))?;
    let forced_srv = crate::mcp::GlossaServer::new(
        vec![crate::root::Root {
            label: String::new(),
            path: dir.clone(),
        }],
        dir.clone(),
        crate::mcp::Profile::Full,
        false,
        crate::mcp::ServerFlags::default(),
    );
    let found = forced_srv
        .tool_specs()
        .into_iter()
        .find(|t| t.name == "verify");
    // Best-effort cleanup; a leaked scratch dir under the OS temp root is harmless.
    let _ = std::fs::remove_dir_all(&dir);
    Ok(found)
}

// ── public API ────────────────────────────────────────────────────────────────

/// Sorted tool names the TZ **Reader**-profile dump would emit — i.e. the same
/// `GlossaServer::tool_specs()` call `dump()` uses for the `answer_hotpot` tool-list region
/// (step 2b above), exposed standalone so a test (here, and the Task 5 cross-surface test) can
/// assert it stays equal to the catalog's Reader-profile resolution
/// (`crate::tools::registry::resolve_tools` with a Reader `ToolContext`). The catalog's
/// schema-bearing Reader tools mirror the Reader MCP surface, so these two lists are expected to be
/// identical, not just overlapping.
pub fn reader_tool_names() -> Vec<String> {
    let reader_srv = crate::mcp::GlossaServer::new(
        vec![crate::root::Root {
            label: String::new(),
            path: std::path::PathBuf::from("."),
        }],
        std::path::PathBuf::from("."),
        crate::mcp::Profile::Reader,
        false,
        crate::mcp::ServerFlags::default(),
    );
    let mut names: Vec<String> = reader_srv
        .tool_specs()
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    names.sort();
    names
}

/// Generate TZ tool config from the live MCP definitions.
///
/// * Writes `<config_dir>/tools/<name>.json` for every Full-profile tool (includes
///   write tools: `graph_upsert`, `graph_delete`, `index`, `reindex`, `resolve`, `purge`).
/// * Splices the `[tools.*]` TOML blocks (Full set) between the `GENERATED TOOLS` markers.
/// * Splices the `tools = [...]` line (Reader set — the answer_hotpot function) between
///   the `GENERATED TOOL LIST` markers.
/// * Splices the `tools = [...]` line (Editor set — the enrich function, a read+edit agent)
///   between the `GENERATED ENRICH TOOL LIST` markers.
/// * Splices the `tools = [...]` line (Reader set minus `verify` — the answer_hotpot_noverify
///   function, selected by the launcher for a workspace that hasn't enabled/calibrated verify)
///   between the `GENERATED NOVERIFY TOOL LIST` markers.
///
/// Returns the number of tool JSON files written.
pub fn dump(config_dir: &Path) -> anyhow::Result<usize> {
    // 1. Ensure the tools/ sub-directory exists.
    let tools_dir = config_dir.join("tools");
    std::fs::create_dir_all(&tools_dir)
        .with_context(|| format!("create dir {}", tools_dir.display()))?;

    // 2a. Full profile — DEF set: json files + [tools.*] blocks for every tool.
    let full_srv = crate::mcp::GlossaServer::new(
        vec![crate::root::Root {
            label: String::new(),
            path: std::path::PathBuf::from("."),
        }],
        std::path::PathBuf::from("."),
        crate::mcp::Profile::Full,
        false,
        crate::mcp::ServerFlags::default(),
    );
    let mut full_tools = full_srv.tool_specs();
    full_tools.sort_by(|a, b| a.name.cmp(&b.name));

    // `verify` is fail-closed for EVERY profile (the catalog's `Verify` gate withholds it in
    // `GlossaServer::new` regardless of `profile` — src/tools/registry.rs) whenever the CWD's
    // `.glossa` isn't `enabled && is_calibrated`. This generator's own working tree is the common uncalibrated
    // case, so `full_tools` legitimately drops `verify` here too — which would silently delete the
    // `[tools.verify]` block (and stop refreshing `tools/verify.json`) this splice writes below,
    // even though the `answer_hotpot` tools-list region (built further down) is about to be made to
    // reference it by name. Both TZ regions must be deterministic (spec §2.3), so backfill the real
    // spec from an isolated, force-calibrated scratch workspace rather than depending on the dump
    // CWD's own gate state.
    if !full_tools.iter().any(|t| t.name == "verify") {
        if let Some(verify_tool) = fetch_verify_tool_spec()? {
            full_tools.push(verify_tool);
            full_tools.sort_by(|a, b| a.name.cmp(&b.name));
        }
    }

    // 2b. Reader profile — LIST set: names for the answer-function tools = [...] line.
    let reader_srv = crate::mcp::GlossaServer::new(
        vec![crate::root::Root {
            label: String::new(),
            path: std::path::PathBuf::from("."),
        }],
        std::path::PathBuf::from("."),
        crate::mcp::Profile::Reader,
        false,
        crate::mcp::ServerFlags::default(),
    );
    let mut reader_tools = reader_srv.tool_specs();
    reader_tools.sort_by(|a, b| a.name.cmp(&b.name));

    // 2c. Editor profile — LIST set for the ENRICH function. The enricher reads AND edits the
    // graph, so its tools are exactly the Editor profile (kept 1:1 with MCP, not hand-maintained).
    let editor_srv = crate::mcp::GlossaServer::new(
        vec![crate::root::Root {
            label: String::new(),
            path: std::path::PathBuf::from("."),
        }],
        std::path::PathBuf::from("."),
        crate::mcp::Profile::Editor,
        false,
        crate::mcp::ServerFlags::default(),
    );
    let mut editor_tools = editor_srv.tool_specs();
    editor_tools.sort_by(|a, b| a.name.cmp(&b.name));

    // 3. Write each tool's JSON schema (from the full set).
    for tool in &full_tools {
        let mut schema: serde_json::Value = serde_json::to_value(&*tool.input_schema)?;
        // No-arg tools (Parameters<Empty>) schema-derive to a bare `{"type":"object"}`. LM Studio's
        // OpenAI-tools validator (zod) REQUIRES `function.parameters.properties` to be present, and
        // rejects the whole request (400) when it is undefined. Ensure every schema carries it.
        if let Some(obj) = schema.as_object_mut() {
            obj.entry("properties")
                .or_insert_with(|| serde_json::json!({}));
        }
        let json = serde_json::to_string_pretty(&schema)?;
        let out = tools_dir.join(format!("{}.json", tool.name));
        std::fs::write(&out, format!("{}\n", json))
            .with_context(|| format!("write {}", out.display()))?;
    }

    // Runtime control tool `done` — NOT an MCP tool: the enrich loop intercepts it to end the
    // episode (explicit completion signal), so it never reaches glossa. Write its schema here so
    // the gateway can advertise it to the model alongside the real tools.
    let done_json = tools_dir.join("done.json");
    std::fs::write(
        &done_json,
        "{\n  \"type\": \"object\",\n  \"properties\": {\n    \"note\": {\n      \"type\": \"string\",\n      \"description\": \"One short line: the chain you wrote, or why the case needed nothing.\"\n    }\n  }\n}\n",
    )
    .with_context(|| format!("write {}", done_json.display()))?;

    // 4. Build the [tools.*] TOML blocks (full set).
    let mut blocks = String::new();
    for (i, tool) in full_tools.iter().enumerate() {
        let desc = tool.description.as_deref().unwrap_or("");
        blocks.push_str(&format!(
            "[tools.{}]\ndescription = {}\nparameters = \"tools/{}.json\"\n",
            tool.name,
            toml_quote(desc),
            tool.name,
        ));
        if i + 1 < full_tools.len() {
            blocks.push('\n');
        }
    }
    // Ensure replacement always ends with exactly one newline so the closing
    // marker starts on a fresh line.
    if !blocks.ends_with('\n') {
        blocks.push('\n');
    }
    // Declare the runtime `done` tool so the gateway advertises it (referenced by the enrich list).
    let done_desc = "Signal that the reasoning graph for this case is complete — the chain is written with a MENTIONS anchor, or `glossary` showed it already exists. Calling `done` ends the episode. Give a one-line `note`.";
    blocks.push_str(&format!(
        "\n[tools.done]\ndescription = {}\nparameters = \"tools/done.json\"\n",
        toml_quote(done_desc),
    ));

    // 5. Build the tool-list line (reader set — the answer_hotpot function).
    //
    // `reader_tools` is the Reader-profile `tool_specs()` (2b above), and `GlossaServer::new`
    // fail-closed disables the `verify` route when the CWD's `.glossa` isn't
    // `enabled && is_calibrated` (src/mcp.rs) — so under a default/uncalibrated workspace (the
    // common case when this generator runs), `reader_tools` legitimately lacks `verify` already
    // (see `reader_profile_tool_names_match_registry` below). The two static TZ regions this
    // function writes must NOT inherit that CWD-dependent state (spec §2.3, load-bearing): they are
    // shared config, generated once, and read by every corpus regardless of that corpus's own gate
    // state. So both regions are built by NAME FILTER off the same base list, not off whatever
    // `reader_tools` happened to contain at dump time:
    //   - `answer_hotpot`          (this region) — the reader set with `verify` GUARANTEED PRESENT
    //     (added back in if `reader_tools` dropped it; `verify` is a real registry tool with an
    //     exec arm, so advertising it here is always valid).
    //   - `answer_hotpot_noverify` (below)       — the same set with `verify` GUARANTEED ABSENT.
    // Per-workspace enforcement of the *real* `verify_available` happens at runtime via the
    // launcher's `--tensorzero-function` choice (§2.3), not by which names land in this file.
    let mut with_verify_names: Vec<String> =
        reader_tools.iter().map(|t| t.name.to_string()).collect();
    if !with_verify_names.iter().any(|n| n == "verify") {
        with_verify_names.push("verify".to_string());
        with_verify_names.sort();
    }
    let names: Vec<String> = with_verify_names
        .iter()
        .map(|n| format!("\"{}\"", n))
        .collect();
    let tool_list = format!("tools = [{}]\n", names.join(", "));

    // The same reader set, minus `verify`, for the answer_hotpot_noverify function (used when the
    // workspace has verify disabled/uncalibrated — the launcher selects it via --tensorzero-function).
    let noverify_names: Vec<String> = with_verify_names
        .iter()
        .filter(|n| n.as_str() != "verify")
        .map(|n| format!("\"{}\"", n))
        .collect();
    let noverify_list = format!("tools = [{}]\n", noverify_names.join(", "));

    // 5b. Build the tool-list line (editor set — the enrich function). Append the runtime `done`
    // tool: enrich-only (the answer/reader list above does NOT get it — its completion is a text
    // answer, while the enricher signals completion explicitly).
    let mut enrich_names: Vec<String> = editor_tools
        .iter()
        .map(|t| format!("\"{}\"", t.name))
        .collect();
    enrich_names.push("\"done\"".to_string());
    let enrich_list = format!("tools = [{}]\n", enrich_names.join(", "));

    // 7. Splice both regions into tensorzero.toml.
    let toml_path = config_dir.join("tensorzero.toml");
    let content = std::fs::read_to_string(&toml_path)
        .with_context(|| format!("read {}", toml_path.display()))?;
    let content = splice(
        &content,
        "# >>> GENERATED TOOLS",
        "# <<< GENERATED TOOLS",
        &blocks,
    )?;
    let content = splice(
        &content,
        "# >>> GENERATED TOOL LIST",
        "# <<< GENERATED TOOL LIST",
        &tool_list,
    )?;
    let content = splice(
        &content,
        "# >>> GENERATED ENRICH TOOL LIST",
        "# <<< GENERATED ENRICH TOOL LIST",
        &enrich_list,
    )?;
    let content = splice(
        &content,
        "# >>> GENERATED NOVERIFY TOOL LIST",
        "# <<< GENERATED NOVERIFY TOOL LIST",
        &noverify_list,
    )?;
    std::fs::write(&toml_path, &content)
        .with_context(|| format!("write {}", toml_path.display()))?;

    Ok(full_tools.len())
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_dump_tz_tools() {
        let tmp = TempDir::new().unwrap();
        let config_dir = tmp.path();

        // Minimal tensorzero.toml with all four markers and surrounding text
        // that must survive unchanged.
        let toml_content = "[functions.x]\ntype = \"chat\"\n\n\
# >>> GENERATED TOOLS (kb dump-tz-tools) \u{2014} do not edit by hand\n\
[tools.old]\n\
description = \"old\"\n\
parameters = \"tools/old.json\"\n\
# <<< GENERATED TOOLS\n\
\n\
[functions.answer_hotpot]\n\
type = \"chat\"\n\
# >>> GENERATED TOOL LIST\n\
tools = [\"old\"]\n\
# <<< GENERATED TOOL LIST\n\
\n\
[functions.answer_hotpot_noverify]\n\
type = \"chat\"\n\
# >>> GENERATED NOVERIFY TOOL LIST\n\
tools = [\"old\"]\n\
# <<< GENERATED NOVERIFY TOOL LIST\n\
\n\
[functions.enrich]\n\
type = \"chat\"\n\
# >>> GENERATED ENRICH TOOL LIST\n\
tools = [\"old\"]\n\
# <<< GENERATED ENRICH TOOL LIST\n\
\n\
[metrics.em]\n\
type = \"boolean\"\n";

        std::fs::write(config_dir.join("tensorzero.toml"), toml_content).unwrap();
        std::fs::create_dir_all(config_dir.join("tools")).unwrap();

        let n = dump(config_dir).unwrap();
        // `n` is the Full-profile tool count (every tool.json written); just check dump ran.
        assert!(n >= 1, "expected at least 1 tool, got {}", n);

        // (a) tools/search.json exists and parses as JSON with a "properties" key
        let search_json_path = config_dir.join("tools").join("search.json");
        assert!(search_json_path.exists(), "tools/search.json not found");
        let search_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&search_json_path).unwrap()).unwrap();
        assert!(
            search_json.get("properties").is_some(),
            "search.json missing 'properties'"
        );

        // (a2) a NO-ARG tool (index → Parameters<Empty>) must also carry `properties` — LM Studio
        // rejects a tool schema without it. Guarded at the source (Empty's schema) AND here.
        // `index` carries `Gate::Graph`, so a graph-less build never dumps it; (a) above already
        // covers the with-args shape in every build.
        #[cfg(feature = "graph")]
        {
            let index_json: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(config_dir.join("tools").join("index.json")).unwrap(),
            )
            .unwrap();
            assert!(
                index_json
                    .get("properties")
                    .map(|p| p.is_object())
                    .unwrap_or(false),
                "index.json (no-arg tool) missing object 'properties'"
            );
        }

        // (b) GENERATED-TOOLS region contains [tools.search] + correct parameters path
        let toml_out = std::fs::read_to_string(config_dir.join("tensorzero.toml")).unwrap();
        assert!(
            toml_out.contains("[tools.search]"),
            "missing [tools.search]"
        );
        assert!(
            toml_out.contains("parameters = \"tools/search.json\""),
            "missing parameters for search"
        );

        // (c) surrounding non-marked text is unchanged
        assert!(
            toml_out.contains("[functions.x]"),
            "surrounding text [functions.x] missing"
        );
        assert!(
            toml_out.contains("[metrics.em]"),
            "surrounding text [metrics.em] missing"
        );

        // (d) tool-list region contains "related" — a `Gate::Graph` tool, so only in a build that
        // has one. (b) above already proves the region is generated at all.
        #[cfg(feature = "graph")]
        assert!(
            toml_out.contains("\"related\""),
            "tool list missing 'related'"
        );

        // (e) all four markers are preserved
        assert!(
            toml_out.contains("# >>> GENERATED TOOLS"),
            "start tools marker missing"
        );
        assert!(
            toml_out.contains("# <<< GENERATED TOOLS"),
            "end tools marker missing"
        );
        assert!(
            toml_out.contains("# >>> GENERATED TOOL LIST"),
            "list start marker missing"
        );
        assert!(
            toml_out.contains("# <<< GENERATED TOOL LIST"),
            "list end marker missing"
        );

        // (f) the enrich list is generated from the Editor profile — it carries an editor-only
        // write tool (graph_upsert, absent from the Reader/answer_hotpot list) and keeps its markers.
        // `graph_upsert` is `Gate::Graph`; the markers below are asserted in every build, and (g)
        // proves the enrich list is a real Editor-profile list via the ungated runtime `done` tool.
        #[cfg(feature = "graph")]
        assert!(
            toml_out.contains("\"graph_upsert\""),
            "enrich list missing editor-only 'graph_upsert'"
        );
        assert!(
            toml_out.contains("# >>> GENERATED ENRICH TOOL LIST")
                && toml_out.contains("# <<< GENERATED ENRICH TOOL LIST"),
            "enrich list markers missing"
        );

        // (g) the runtime `done` tool is declared and is ENRICH-ONLY: present in the enrich list,
        // absent from the answer (reader) list.
        assert!(
            toml_out.contains("[tools.done]"),
            "missing runtime [tools.done] block"
        );
        let enrich_region = toml_out
            .split("# >>> GENERATED ENRICH TOOL LIST")
            .nth(1)
            .unwrap()
            .split("# <<< GENERATED ENRICH TOOL LIST")
            .next()
            .unwrap();
        assert!(
            enrich_region.contains("\"done\""),
            "enrich list missing runtime 'done'"
        );
        let answer_region = toml_out
            .split("# >>> GENERATED TOOL LIST")
            .nth(1)
            .unwrap()
            .split("# <<< GENERATED TOOL LIST")
            .next()
            .unwrap();
        assert!(
            !answer_region.contains("\"done\""),
            "answer list must NOT carry 'done'"
        );

        // (h) determinism (spec §2.3): the answer_hotpot (with-verify) region MUST carry "verify"
        // and the answer_hotpot_noverify region MUST NOT — regardless of the CWD's own verify-gate
        // state (the reader profile used to build `reader_tools` legitimately lacks "verify" under
        // a default/uncalibrated workspace, per `reader_profile_tool_names_match_registry` below;
        // `dump()` must add it back in for this region rather than passing that state through).
        assert!(
            answer_region.contains("\"verify\""),
            "answer_hotpot region must guarantee 'verify' present"
        );
        // the with-verify region (answer_hotpot) contains "verify"; the noverify region does not
        let out = std::fs::read_to_string(config_dir.join("tensorzero.toml")).unwrap();
        let noverify = out
            .split("# >>> GENERATED NOVERIFY TOOL LIST")
            .nth(1)
            .unwrap()
            .split("# <<< GENERATED NOVERIFY TOOL LIST")
            .next()
            .unwrap();
        assert!(
            !noverify.contains("\"verify\""),
            "noverify region must not list verify"
        );
        // the noverify region otherwise carries the same reader set (e.g. "search").
        assert!(
            noverify.contains("\"search\""),
            "noverify region should still carry the rest of the reader set"
        );
    }

    #[test]
    fn reader_profile_tool_names_match_registry() {
        // The catalog's Reader-profile resolution (`resolve_tools` with a Reader `ToolContext`,
        // built below) is the answer-finding/reasoning tools an eval agent actually drives. The
        // Reader MCP profile carries a few MORE tools
        // than that on purpose — non-reasoning surfaces the answer-loop never calls and that have
        // no `glossa_tools::exec` executor:
        //   - get_source_file — delivers the original file as a resource, for citation/download,
        //     not for the model to read content from (that's `read`).
        //   - get_ontology    — schema introspection for graph_upsert authors, not the reader
        //     prompt.
        //   - ls              — lists notebook notes; notebook is an editor/enrich-loop concern.
        // So the relationship is catalog-Reader ⊆ reader-profile dump, not equality: every
        // catalog Reader tool must be exposed by the Reader profile, but the Reader profile may
        // (and does) expose a few more. If this ever fails, either a catalog tool silently dropped
        // out of the Reader profile (real drift — investigate), or the catalog grew a name the MCP
        // surface doesn't have (typo/rename).
        let reg: Vec<String> = {
            use crate::tools::registry::{resolve_tools, FeatureSet, Tier, ToolContext};
            let ctx = ToolContext {
                profile: Tier::Reader,
                graph_on: true,
                verify_available: true,
                no_source_file: false,
                no_image: false,
                features: FeatureSet {
                    // Parity fixture: it must track THIS build, not a hardcoded one — otherwise a
                    // graph-less build compares its (graph-free) TZ dump against a graph-bearing
                    // registry resolution and fails on tools it correctly never had.
                    graph: cfg!(feature = "graph"),
                    ..FeatureSet::default()
                },
            };
            resolve_tools(&ctx)
                .iter()
                .map(|t| t.name.to_string())
                .collect()
        };
        let reader = reader_tool_names();
        for name in &reg {
            // `verify` is fail-closed: it lives in the catalog (advertised in every profile) but is
            // WITHHELD from the live router until the corpus enables+calibrates the gate, so a
            // default-config Reader dump legitimately lacks it. Its description byte-match is enforced
            // (with the gate enabled) by mcp::tests::mcp_advertised_set_matches_catalog_full_profile
            // instead.
            if name == "verify" {
                continue;
            }
            assert!(
                reader.contains(name),
                "registry tool '{name}' is missing from the Reader-profile MCP dump \
                 (reader profile has: {reader:?})"
            );
        }
    }

    #[test]
    fn splice_marker_in_content_does_not_corrupt_second_call() {
        // A replacement block whose text contains the literal marker phrase must not
        // be mis-matched as a marker on a subsequent splice call.
        let content = "\
# >>> GENERATED TOOLS (kb dump-tz-tools) — do not edit by hand\n\
[tools.old]\n\
description = \"old\"\n\
# <<< GENERATED TOOLS\n";
        // First splice: replace content between the markers.
        // The new text intentionally embeds the start-marker phrase inside a description.
        let replacement = "description = \"# >>> GENERATED TOOLS fake\"\n";
        let after_first = splice(
            content,
            "# >>> GENERATED TOOLS",
            "# <<< GENERATED TOOLS",
            replacement,
        )
        .unwrap();
        assert!(after_first.contains("fake"), "replacement not applied");
        // Second splice on the already-spliced result must still find the real markers.
        let replacement2 = "description = \"new\"\n";
        let after_second = splice(
            &after_first,
            "# >>> GENERATED TOOLS",
            "# <<< GENERATED TOOLS",
            replacement2,
        )
        .unwrap();
        assert!(
            after_second.contains("description = \"new\""),
            "second splice lost"
        );
        // The content line with the embedded marker phrase must be gone now.
        assert!(
            !after_second.contains("fake"),
            "embedded marker phrase leaked into output"
        );
    }
}
