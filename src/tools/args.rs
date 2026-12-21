//! JSON argument structs for the agent tools.
//!
//! They live here, not in `src/mcp.rs`, because two surfaces deserialize into them: the MCP server
//! and `tools::registry`, which derives every non-MCP surface's JSON schema from these same structs
//! (`schema_for!`) so the surfaces cannot drift apart. The registry must not depend on the MCP
//! server — a build without the `server` feature has no `mcp` module at all — so the shared shapes
//! sit on the tools side of that line, and `mcp` re-exports them.

// The fields are never read HERE: serde fills them and schemars describes them, and the MCP
// handlers are what read them — so a build without `server` has no reader at all. The shapes are
// still the schema contract every other surface is generated from, which is the point of the
// module.
#![allow(dead_code)]

use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub(crate) struct Empty {}

// No-arg tools take `Parameters<Empty>`. A derived empty-struct schema is a bare
// `{"type":"object"}` (schemars omits an empty `properties`), but LM Studio's OpenAI-tools
// validator REJECTS a tool whose `function.parameters` lacks a `properties` object (400 → the
// gateway 502s the whole inference). Emit an explicit empty `properties` so every consumer of
// the schema — the live MCP `list_tools`, `tool_specs`, and the TZ export — is valid.
impl JsonSchema for Empty {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Empty".into()
    }
    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "object",
            "properties": {}
        })
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct GlobArgs {
    #[schemars(
        description = "ripgrep -g glob over document paths, e.g. * or **/* (all documents), or *<name-fragment>* to find a file by name"
    )]
    pub(crate) pattern: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct GlossaryArgs {
    #[schemars(description = "concept in your own words, e.g. \"connection loss\"")]
    pub(crate) name: String,
    #[schemars(
        description = "the full problem or question you are trying to solve, written out completely as a whole sentence — not a short phrase or the bare concept. It ranks the returned facts by what you actually need, so a complete, specific question ranks the right chain far higher than a terse one."
    )]
    pub(crate) query: String,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "show the graph as it was valid on this date (ISO-8601); a matched node outside its validity interval is hidden. Timeless nodes are always shown."
    )]
    pub(crate) as_of: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    pub(crate) scope: Option<String>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app, not the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct GraphQueryArgs {
    // `sql` is inherently a string — the loose json_util helpers exist to coerce numbers/bools
    // an LLM client sent as strings, which doesn't apply here. `default` so a missing/absent
    // `sql` deserializes to "" (empty → the tool returns the schema).
    #[serde(default)]
    #[schemars(
        description = "read-only SQL SELECT over the reasoning graph; empty (or omitted) returns the schema instead of running a query"
    )]
    pub(crate) sql: String,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app, not the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct GrepArgs {
    #[schemars(
        description = "The text to find. It is a regex by default, so `A|B` matches A or B, `[0-9]+` matches digits, `.` matches any character; plain text also works as-is. For a value list, grep one value or the parameter name with `context` to pull its table window."
    )]
    pub(crate) pattern: String,
    #[schemars(
        description = "Search only this document — the same path `glob`/`read`/`search` show (a trailing `#chunk` is ignored). Omit to search the whole base."
    )]
    #[serde(default)]
    pub(crate) path: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(description = "case-insensitive matching (-i)")]
    pub(crate) ignore_case: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "Match the pattern as literal characters, with no regex meaning (`|`, `.`, `*` match themselves). Usually leave this off — use it only to find text that itself contains regex symbols (-F)."
    )]
    pub(crate) fixed: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(description = "match whole words only (-w)")]
    pub(crate) word: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "only files whose path matches this ripgrep -g glob, e.g. **/* (all) or *<name-fragment>*"
    )]
    pub(crate) glob: Option<String>,
    #[serde(default)]
    #[schemars(description = "restrict to a single file type (-t)")]
    pub(crate) file_type: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. ANDed with `path`/`glob` when set. Omit to search the whole corpus."
    )]
    pub(crate) scope: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(
        description = "Return N lines around each match — this turns a grep into a focused window read. To pull a value's whole table, grep one of its values (or the parameter name) with context ~20-40, instead of reading the whole document. Both sides; -A/-B override a side (-C)."
    )]
    pub(crate) context: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "emit N context lines before each match (-B)")]
    pub(crate) before: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "emit N context lines after each match (-A)")]
    pub(crate) after: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "print only the matched substring(s), one per line, not the whole line (-o)"
    )]
    pub(crate) only_matching: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "Show each match's line number within the chunk — the position of the hit, so you can point at where a value sits or read a window around that line (-n)."
    )]
    pub(crate) line_number: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "output only a count of matching lines per chunk, not the lines (-c)"
    )]
    pub(crate) count: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "stop after N matching lines per chunk (-m)")]
    pub(crate) max_count: Option<usize>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "let the pattern span lines: `.` matches newlines, matched against the whole chunk (-U)"
    )]
    pub(crate) multiline: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct ReachArgs {
    #[serde(default)]
    #[schemars(description = "start: graph node id (or use from_path+from_n)")]
    pub(crate) from: Option<String>,
    #[serde(default)]
    #[schemars(description = "start: document path (use with from_n instead of from)")]
    pub(crate) from_path: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u64_loose"
    )]
    #[schemars(description = "start: chunk number (use with from_path)")]
    pub(crate) from_n: Option<u64>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_string_loose"
    )]
    #[schemars(
        description = "relation to follow, fuzzy-matched to the ontology's real edge types (e.g. \"located\" matches LOCATED_IN); omit for ALL chaining relations (undirected — 'is this connected at all')"
    )]
    pub(crate) relation: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "end: graph node id to VERIFY a connection to (or use to_path+to_n); omit for DISCOVERY — find every node `from` reaches along `relation`"
    )]
    pub(crate) to: Option<String>,
    #[serde(default)]
    #[schemars(description = "end: document path (use with to_n instead of to)")]
    pub(crate) to_path: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u64_loose"
    )]
    #[schemars(description = "end: chunk number (use with to_path)")]
    pub(crate) to_n: Option<u64>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "cross-document bridge: when an in-graph chain dead-ends, resolve its mention to same-named nodes in OTHER documents and continue there (default true). false = graph-only, in-document connectivity — this reproduces the old `path` tool exactly when combined with to+no relation."
    )]
    pub(crate) bridge: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "max edges to search (default 6, capped at 12)")]
    pub(crate) max_depth: Option<usize>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    pub(crate) scope: Option<String>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app, not the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct ReadArgs {
    #[schemars(
        description = "the copy-ready `path#n` token exactly as a search/grep/read result showed it (or just the document path, paired with `n` below)"
    )]
    pub(crate) path: String,
    #[serde(default, deserialize_with = "crate::json_util::deserialize_u32_loose")]
    #[schemars(
        description = "chunk number to read — the n in a `path#n` reference (page number for PDFs). Omit when `path` already carries the `#n` anchor."
    )]
    pub(crate) n: u32,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(description = "include embedded images (default true)")]
    pub(crate) include_images: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "PDF only: return a raster of page `n` as JPEG (200 DPI) instead of text/embeds. Use when tables or layout are hard to read as text. Requires the server to be started with --vision."
    )]
    pub(crate) page_image: Option<bool>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app for display
    // fetches (e.g. the grounding canvas re-reading refs), never by the model.
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct SearchArgs {
    #[schemars(
        description = "natural-language keywords (morphology-aware, BM25-ranked) — NOT a regex"
    )]
    pub(crate) query: String,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_usize_loose"
    )]
    #[schemars(description = "max hits (default 50)")]
    pub(crate) limit: Option<usize>,
    #[serde(default)]
    #[schemars(
        description = "only documents whose path matches this ripgrep -g glob, e.g. **/* (all) or *<name-fragment>*"
    )]
    pub(crate) glob: Option<String>,
    #[serde(default)]
    #[schemars(description = "restrict to a single file type (-t)")]
    pub(crate) file_type: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Restrict results to one document or path-glob (e.g. `manual.pdf` or `guides/**`). A bare path matches that document; glob metacharacters pass through. Omit to search the whole corpus."
    )]
    pub(crate) scope: Option<String>,
    // Display/programmatic carve-out: skip the anti-loop for this call entirely (Full body, no
    // marker, tracker untouched). NOT advertised (schemars skip) — set by the host app for display
    // fetches, never by the model. See docs/superpowers/specs/2026-09-20-dedup-unification-…
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(skip)]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct SourceFileArgs {
    #[schemars(description = "document path, exactly as shown in a search/grep result")]
    pub(crate) path: String,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u32_loose"
    )]
    #[schemars(
        description = "cited page number (PDF) — the n in a `path#n` reference — used for provenance and, if the file exceeds the cap, to deliver just that page"
    )]
    pub(crate) n: Option<u32>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_u64_loose"
    )]
    #[schemars(
        description = "maximum delivered size in bytes (default 10 MB, matching the ACP client cap)"
    )]
    pub(crate) max_bytes: Option<u64>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "convert a DOCX to PDF before delivering it; default false. Off by default because the converter does not render Word content controls (`<w:sdt>`), so a document that uses them loses that text silently — the original always opens correctly"
    )]
    pub(crate) as_pdf: Option<bool>,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_bool_loose"
    )]
    #[schemars(
        description = "accepted and ignored. Was the opt-out from an automatic PDF conversion that no longer happens; the original file is the default now. Kept so existing callers do not error"
    )]
    pub(crate) raw: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct VerifyArgs {
    #[schemars(
        description = "The text to check: with chunk_paths, the final answer to gate (submit exactly what you would send the user); without chunk_paths, a question/claim whose terms are checked against the KB vocabulary."
    )]
    pub text: String,
    #[serde(
        default,
        deserialize_with = "crate::json_util::deserialize_opt_vec_string_loose"
    )]
    #[schemars(
        description = "The chunk paths the answer is grounded in, as `path#loc`. More than one ⇒ multihop. Omit to instead check the text's terms against the KB vocabulary."
    )]
    pub chunk_paths: Option<Vec<String>>,
}
