//! Single source of truth for agent tool DECLARATIONS (name, description, JSON schema,
//! gate metadata). MCP (src/mcp.rs) and the eval OpenAI/Anthropic/Responses/TZ surfaces
//! build their tool listings from `catalog()`/`resolve_tools` instead of hand-duplicating
//! them, so the surfaces cannot drift apart. Descriptions are extracted here verbatim from the
//! current MCP `#[tool(description = …)]` attributes; schemas come from the SAME arg
//! structs the MCP server deserializes into (`tools::args`, `schemars::schema_for!`), normalized
//! to the OpenAI-function core `{ "type": "object", "properties": {…}, "required": […] }`.

use crate::tools::args::{
    Empty, GlobArgs, GlossaryArgs, GraphQueryArgs, GrepArgs, ReachArgs, ReadArgs, SearchArgs,
    SourceFileArgs, VerifyArgs,
};

pub const DESC_SEARCH: &str = "Full-text search over the knowledge base — natural-language keywords (morphology-aware, BM25-ranked), NOT a regex. Returns ranked hits, one per line as `path#n · label · snippet`. Open a hit with `read(path#n)` — copy that leading token exactly as shown; the same token is what a node's `source_path` takes to ground it. Scope with optional glob/file_type filters; for an exact token or code use `grep` instead. Hits are ranked best-first — the top few usually contain the answer, so read those rather than running many searches.";

pub const DESC_READ: &str = "Read material by reference. Usually a document chunk: pass the copy-ready `path#n` token exactly as a search/grep/read result showed it (or `path` plus chunk number `n` separately; for PDFs `n` is the page). It returns the chunk's WHOLE text — for a large chunk that is a lot, and a table in its middle is easy to under-read; when you only need a value or its table, `grep` that value with `context` and read just the window instead. If a PDF table page is hard to read as text, call read again with `page_image: true` to return a 200 DPI JPEG instead (requires the server started with --vision). Returns the full text plus prev/next chunk references, also `path#n`; if `n` is out of range the reply states the valid range. That same `path#n` token is what a node's `source_path` takes to ground it — an ungrounded query-side node should OMIT `source_path` entirely. You may ALSO pass a graph NODE id (e.g. a Resolution id like `res:4506ffa9` from a `glossary` line) as `path` on its own — it returns that node plus every evidence chunk it and its 1-hop chain MENTION, each labelled with where it came from. The `#n` after a document path is a page number (PDF) or a heading from a search/grep result; a node handle goes in `path` by itself rather than appended after a `#`. If you do append a node handle to a document path, read still resolves it to that node's grounded chunk.";

pub const DESC_GLOSSARY: &str = "Resolve a concept (a symptom, error, component or task in a few words) to graph nodes. A reasoning node prints its `id [type] label` followed by its full chain — cause → resolution — each with a `read(path#n)` anchor, so ONE call gives you the likely fix. The line may also show `· comm N · pr …` — the problem cluster id. After a hit, call `related(<that node id>)` to list alternate and related cases before searching again. Structural Section/Document nodes show their `path#n` anchor — that same token grounds a node's `source_path` (omit `source_path` entirely for an ungrounded query-side node). Empty result = nothing matches yet. Morphology-aware over labels/aliases. Also call it before creating a node, to REUSE an existing one.";

pub const DESC_REACH: &str = "Cross-document reasoning bridge — the ONE traversal tool, two directions. Omit `to` for DISCOVERY: walk `relation` forward from `from`, crossing document boundaries on shared mentions (the bridge, on by default), and return every node reached as a candidate answer — use this to resolve a relational multi-hop instead of inferring it from prose. Pass `to` for VERIFY: does a grounded path from `from` to that specific candidate exist (a self-check on an answer you already produced)? `relation` fuzzy-matches an ontology edge type (omit = all chaining relations, undirected). Each hop prints its real edge direction (--REL--> / <--REL--) with a `read(path#n)` anchor, or `↝ bridged on \"<term>\"` where the reasoning crossed a document — never a silent jump; that same `path#n` token grounds a node's `source_path` (omit it for an ungrounded query-side node). Give `from`/`to` as node ids (from `glossary`) or as `from_path`+`from_n` / `to_path`+`to_n` chunk refs. `max_depth` defaults to 6 (max 12); `bridge` defaults to true (false = graph-only, in-document connectivity — this reproduces the old `path` tool). For a node's own direct edges use `neighbors`.";

pub const DESC_GREP: &str = "Find an exact string in the text — a code, identifier, parameter name, or a value (e.g. `maxTsdr`, `M6`, `250`). ripgrep regex supported; smart-case. Use it whenever you know a precise token to locate (beats keyword `search`; for fuzzy/conceptual lookup use `search`). TO READ A TABLE, grep one of its values with `context` set to ~20-40: the reply then carries that many lines around each hit — a focused window onto the table — so you get the whole column in one call without reading the entire chunk. Returns a `path#n` heading per chunk, then that chunk's lines — `: line` for a match, `- line` for a context line; the heading is the citation to copy, and runs of blank context lines collapse to one. Reach for `read(path#n)` only when you actually need a whole chunk, not to locate a value; that same `path#n` token is what a node's `source_path` takes to ground it. `.` STOPS AT THE END OF A LINE, so `A.*B` matches only within one line — a chunk is a whole page or section, so two things you want are usually on different lines: pass `multiline: true` to match across them. Other flags mirror ripgrep: -i/-F/-w, -o only-matching, -n line-number, -c count, -m max-count, -U multiline.";

pub const DESC_GLOB: &str = "List knowledge-base documents whose path matches a ripgrep `-g` glob (e.g. `*` or `**/*` for all documents, or `*<name-fragment>*` to find a file by name). Returns one `path  (N chunks)` per line — use it to discover what documents exist or find a file by name, then `read(path, n)` or scope a `search`/`grep` to it. N is the document's last page/section number; every page 1..N is addressable (blank pages return empty text).";

pub const DESC_FD: &str = "Find documents and FOLDERS in the knowledge base by name, extension, type, depth, size or modification date, using `fd`'s syntax — the fastest way to see what a corpus holds and where. `pattern` is a REGEX matched against the NAME with smart case (no upper-case letter = case-insensitive); `path` scopes to a key prefix INSIDE the corpus. Returns one doc key per line, or detail columns under `list_details` (kind, date, size, chunk count for a file or document count for a folder, and `(note)` / `(not indexed)` markers). Notebook notes are listed too and marked `(note)`: an `ocr.md` note carries a scanned document's text layer, so it is content rather than an aside — exclude them by name (`exclude: '*/ocr.md'`) if you want only the walked files. Deliberate differences from fd: `full_path` matches the stored doc key (fd matches an absolute path — we have none to offer); `max_depth` counts key segments after the root label; dates are a file's last WRITE and there is no creation-date filter (a copied corpus would report the copy time); `type` has only `f` and `d`, because symlinks, permissions and emptiness are filesystem facts this never reads; and there is no exec, no print0, no absolute-path and no hidden/no-ignore switch — what the indexer skipped is not in the corpus. For text inside documents use `search` or `grep`.";

pub const DESC_VERIFY: &str = "Check text against the knowledge base. WITH chunk_paths: gate whether the answer is grounded in those cited chunks (serve/abstain) — pass the final answer and the chunk paths it rests on. WITHOUT chunk_paths: check whether the text's terms exist in the KB vocabulary and get did-you-mean suggestions for unknown/misspelled ones.";

pub const DESC_SQL: &str = "Run a read-only SQL SELECT over the reasoning graph to compute/aggregate/rank/filter/traverse-by-join over facts and edges; an empty query returns the schema. Tables: nodes(id, node_type, label), edges(efrom, edge_type, eto), node_validity(node_id, valid_from, ...), edges_labeled(src_label, edge_type, dst_label, efrom, eto). This is SQLite (read-only SELECT). LIKE is case-insensitive incl. Cyrillic; ILIKE is accepted and treated as LIKE; no trailing ';' needed.";

pub const DESC_GET_SOURCE_FILE: &str = "Deliver the ORIGINAL source file behind a citation to the user for source attribution — NOT for reading its text (use `read` for content). Pass the document `path` from a search/grep result and, for a PDF, the cited page `n`. Returns the file as an embedded resource the client can preview or download, plus a one-line note of what was delivered. A large PDF is delivered as just the cited page (still a real, text-bearing PDF); an oversize non-PDF, or an oversize ref with no page, returns guidance to cite a specific PDF page. Read-only; available in every profile when the server is started with `--source-file`. The file is delivered as its author wrote it. Pass `as_pdf: true` to convert a DOCX to PDF for a client that renders .docx poorly — but note the converter does not render Word content controls (`<w:sdt>`), so a document that uses them loses that text; the original always opens.";

pub const DESC_GET_ONTOLOGY: &str = "Return the knowledge-base ontology as JSON: parameters, constraints, relations, and graph-building patterns. Call first to learn valid node/edge shapes before graph_upsert.";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    Reader,
    Editor,
    Full,
}

impl Tier {
    /// Does a server running `self` profile expose a tool declared at `tool_tier`?
    fn allows(self, tool_tier: Tier) -> bool {
        matches!(
            (self, tool_tier),
            (Tier::Full, _)
                | (Tier::Editor, Tier::Reader | Tier::Editor)
                | (Tier::Reader, Tier::Reader)
        )
    }
}

/// A gate a tool must pass for the active context. Gates AND together.
pub enum Gate {
    Graph,
    Verify,
    SourceFile,
    Feature(&'static str),
}

#[derive(Clone, Copy)]
pub enum ShapeFlag {
    NoImage,
}

/// Flag-driven CORE-schema shaping applied after a tool is available.
pub enum Shape {
    DropProps(&'static [&'static str]),
}

#[derive(Clone, Copy, Default)]
pub struct FeatureSet {
    pub notebook: bool,
    pub constraint: bool,
    pub graph: bool,
}
impl FeatureSet {
    fn has(&self, name: &str) -> bool {
        match name {
            "notebook" => self.notebook,
            "constraint" => self.constraint,
            "graph" => self.graph,
            _ => false,
        }
    }
}

/// The launch/corpus inputs that decide the advertised surface. Built identically
/// by the MCP server and by the eval run that represents a given deployment.
pub struct ToolContext {
    pub profile: Tier,
    pub graph_on: bool,
    pub verify_available: bool,
    pub no_source_file: bool,
    pub no_image: bool,
    pub features: FeatureSet,
}

pub struct ToolMeta {
    pub name: &'static str,
    pub tier: Tier,
    pub gates: &'static [Gate],
    pub shapes: &'static [(ShapeFlag, Shape)],
    /// Some for Reader-tier tools eval renders; None for MCP-only (schema in the macro).
    pub schema: Option<serde_json::Value>,
    pub desc: Option<&'static str>,
}

/// The single catalog of EVERY MCP route with its gate metadata. Replaces the
/// per-site constants in `src/mcp.rs` and the `graph_gated`/`verify_gated` bools here.
pub fn catalog() -> Vec<ToolMeta> {
    // helper to keep entries terse
    fn agent(
        name: &'static str,
        tier: Tier,
        gates: &'static [Gate],
        shapes: &'static [(ShapeFlag, Shape)],
        schema: serde_json::Value,
        desc: &'static str,
    ) -> ToolMeta {
        ToolMeta {
            name,
            tier,
            gates,
            shapes,
            schema: Some(schema),
            desc: Some(desc),
        }
    }
    fn mcp_only(name: &'static str, tier: Tier, gates: &'static [Gate]) -> ToolMeta {
        ToolMeta {
            name,
            tier,
            gates,
            shapes: &[],
            schema: None,
            desc: None,
        }
    }
    const READ_SHAPE: &[(ShapeFlag, Shape)] = &[(
        ShapeFlag::NoImage,
        Shape::DropProps(&["page_image", "include_images"]),
    )];
    vec![
        // Reader-tier, agent-facing (eval renders these)
        agent(
            "search",
            Tier::Reader,
            &[],
            &[],
            schema_of::<SearchArgs>(),
            DESC_SEARCH,
        ),
        agent(
            "read",
            Tier::Reader,
            &[],
            READ_SHAPE,
            schema_of::<ReadArgs>(),
            DESC_READ,
        ),
        agent(
            "grep",
            Tier::Reader,
            &[],
            &[],
            schema_of::<GrepArgs>(),
            DESC_GREP,
        ),
        agent(
            "glob",
            Tier::Reader,
            &[],
            &[],
            schema_of::<GlobArgs>(),
            DESC_GLOB,
        ),
        agent(
            "fd",
            Tier::Reader,
            &[],
            &[],
            schema_of::<crate::fdq::Flags>(),
            DESC_FD,
        ),
        agent(
            "glossary",
            Tier::Reader,
            &[Gate::Graph],
            &[],
            schema_of::<GlossaryArgs>(),
            DESC_GLOSSARY,
        ),
        agent(
            "reach",
            Tier::Reader,
            &[Gate::Graph],
            &[],
            schema_of::<ReachArgs>(),
            DESC_REACH,
        ),
        agent(
            "sql",
            Tier::Reader,
            &[Gate::Graph],
            &[],
            schema_of::<GraphQueryArgs>(),
            DESC_SQL,
        ),
        agent(
            "verify",
            Tier::Reader,
            &[Gate::Verify],
            &[],
            schema_of::<VerifyArgs>(),
            DESC_VERIFY,
        ),
        agent(
            "get_source_file",
            Tier::Reader,
            &[Gate::SourceFile],
            &[],
            schema_of::<SourceFileArgs>(),
            DESC_GET_SOURCE_FILE,
        ),
        agent(
            "get_ontology",
            Tier::Reader,
            &[Gate::Graph],
            &[],
            schema_of::<Empty>(),
            DESC_GET_ONTOLOGY,
        ),
        // MCP-only Editor
        mcp_only("note", Tier::Editor, &[Gate::Feature("notebook")]),
        mcp_only("del", Tier::Editor, &[Gate::Feature("notebook")]),
        // NOT a graph tool. `index_dir_at` needs no graph -- the stub build's own test proves a
        // pass runs without one -- and `run_generalize`, the only graph-touching part, returns
        // early when the store cannot be opened. Gating it on the graph hid the reindex tool from
        // a host that wants indexing and not the graph, which is exactly the shape the cargo
        // feature exists to serve.
        mcp_only("index", Tier::Editor, &[]),
        mcp_only("resolve", Tier::Editor, &[Gate::Graph]),
        mcp_only("neighbors", Tier::Editor, &[Gate::Graph]),
        mcp_only("related", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_upsert", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_delete", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_update", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_generalize", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_doctor", Tier::Editor, &[Gate::Graph]),
        mcp_only("graph_stats", Tier::Editor, &[Gate::Graph]),
        mcp_only(
            "constraint_solve",
            Tier::Editor,
            &[Gate::Feature("constraint"), Gate::Graph],
        ),
        mcp_only(
            "graph_build",
            Tier::Editor,
            &[Gate::Feature("constraint"), Gate::Graph],
        ),
        // MCP-only Full
        mcp_only("purge", Tier::Full, &[Gate::Graph]),
    ]
}

/// A single resolved agent-facing tool: name, description, and its CORE schema after
/// per-context shaping (e.g. image fields dropped when `no_image` is set).
pub struct ResolvedTool {
    pub name: &'static str,
    pub desc: &'static str,
    pub core_schema: serde_json::Value,
}

fn gate_ok(g: &Gate, ctx: &ToolContext) -> bool {
    match g {
        Gate::Graph => ctx.graph_on && ctx.features.has("graph"),
        Gate::Verify => ctx.verify_available,
        Gate::SourceFile => !ctx.no_source_file,
        Gate::Feature(f) => ctx.features.has(f),
    }
}

fn is_available(m: &ToolMeta, ctx: &ToolContext) -> bool {
    ctx.profile.allows(m.tier) && m.gates.iter().all(|g| gate_ok(g, ctx))
}

fn shape_active(flag: ShapeFlag, ctx: &ToolContext) -> bool {
    match flag {
        ShapeFlag::NoImage => ctx.no_image,
    }
}

fn apply_shape(schema: &mut serde_json::Value, shape: &Shape) {
    match shape {
        Shape::DropProps(props) => {
            if let Some(obj) = schema.get_mut("properties").and_then(|p| p.as_object_mut()) {
                for p in *props {
                    obj.remove(*p);
                }
            }
            if let Some(req) = schema.get_mut("required").and_then(|r| r.as_array_mut()) {
                req.retain(|v| v.as_str().map(|s| !props.contains(&s)).unwrap_or(true));
            }
        }
    }
}

/// Available Reader-tier (schema-bearing) tools, with per-context schema shaping applied.
pub fn resolve_tools(ctx: &ToolContext) -> Vec<ResolvedTool> {
    catalog()
        .into_iter()
        .filter(|m| is_available(m, ctx) && m.schema.is_some())
        .map(|m| {
            let mut schema = m.schema.clone().unwrap();
            for (flag, shape) in m.shapes {
                if shape_active(*flag, ctx) {
                    apply_shape(&mut schema, shape);
                }
            }
            ResolvedTool {
                name: m.name,
                desc: m.desc.unwrap(),
                core_schema: schema,
            }
        })
        .collect()
}

/// All available tool NAMES for the context (every tier) — the MCP router's keep-set.
pub fn available_names(ctx: &ToolContext) -> std::collections::HashSet<&'static str> {
    catalog()
        .into_iter()
        .filter(|m| is_available(m, ctx))
        .map(|m| m.name)
        .collect()
}

/// Normalize a `schemars::schema_for!` result to the OpenAI-function core schema:
/// `{ "type": "object", "properties": {…}, "required": […] }` — strips the schemars
/// `$schema`/`title`/`$defs` root-schema wrapper that tool-calling APIs don't expect.
fn normalize_schema(v: serde_json::Value) -> serde_json::Value {
    let properties = v
        .get("properties")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let required = v
        .get("required")
        .cloned()
        .unwrap_or_else(|| serde_json::json!([]));
    serde_json::json!({
        "type": "object",
        "properties": properties,
        "required": required,
    })
}

/// Test-only accessor: normalize a live rmcp route `input_schema` the same way `schema_of`
/// normalizes a `schemars` schema, so the MCP parity test can compare a route's advertised
/// schema against a catalog `core_schema` on equal footing. The caller is in `mcp`, so there is
/// no live route to normalize in a build without the server.
#[cfg(all(test, feature = "server"))]
pub(crate) fn normalize_for_test(v: &serde_json::Value) -> serde_json::Value {
    normalize_schema(v.clone())
}

fn schema_of<T: schemars::JsonSchema>() -> serde_json::Value {
    let schema = schemars::schema_for!(T);
    normalize_schema(serde_json::to_value(schema).expect("schema serializes to JSON"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_all_26_routes_with_expected_tiers() {
        use std::collections::BTreeSet;
        let names: BTreeSet<&str> = catalog().iter().map(|m| m.name).collect();
        let expected: BTreeSet<&str> = [
            "search",
            "read",
            "grep",
            "glob",
            "fd",
            "glossary",
            "reach",
            "sql",
            "verify",
            "get_source_file",
            "get_ontology",
            "note",
            "del",
            "index",
            "resolve",
            "neighbors",
            "related",
            "graph_upsert",
            "graph_delete",
            "graph_update",
            "graph_generalize",
            "graph_doctor",
            "graph_stats",
            "constraint_solve",
            "graph_build",
            "purge",
        ]
        .into_iter()
        .collect();
        assert_eq!(
            names, expected,
            "catalog must list exactly the 26 MCP routes"
        );

        let by = |n: &str| catalog().into_iter().find(|m| m.name == n).unwrap();
        // Reader-tier agent tools carry Some(schema)+Some(desc); MCP-only carry None.
        assert!(by("search").schema.is_some() && by("search").desc.is_some());
        assert!(
            by("get_ontology").schema.is_some(),
            "get_ontology is Reader-tier, eval renders it"
        );
        assert!(by("purge").schema.is_none(), "purge is MCP-only Full-tier");
        assert!(matches!(by("purge").tier, Tier::Full));
        assert!(matches!(by("sql").tier, Tier::Reader));
    }

    fn reader_ctx() -> ToolContext {
        ToolContext {
            profile: Tier::Reader,
            graph_on: true,
            verify_available: true,
            no_source_file: false,
            no_image: false,
            features: FeatureSet {
                graph: true,
                ..FeatureSet::default()
            },
        }
    }

    #[test]
    fn resolve_reader_full_gates_open() {
        use std::collections::BTreeSet;
        let names: BTreeSet<&str> = resolve_tools(&reader_ctx())
            .iter()
            .map(|t| t.name)
            .collect();
        let expected: BTreeSet<&str> = [
            "search",
            "read",
            "grep",
            "glob",
            "fd",
            "glossary",
            "reach",
            "sql",
            "verify",
            "get_source_file",
            "get_ontology",
        ]
        .into_iter()
        .collect();
        assert_eq!(names, expected);
    }

    #[test]
    fn a_build_without_the_graph_advertises_no_graph_tools_even_with_the_flag_on() {
        let mut ctx = reader_ctx(); // graph_on: true already
        ctx.features.graph = false;
        for t in ["sql", "get_ontology"] {
            assert!(
                !available_names(&ctx).contains(t),
                "{t} must be absent when the build has no graph"
            );
        }
        // Review Focus 5: with the feature present the surface is exactly as before.
        ctx.features.graph = true;
        for t in ["sql", "get_ontology"] {
            assert!(
                available_names(&ctx).contains(t),
                "{t} must come back for a graph-capable build"
            );
        }
    }

    #[test]
    fn fd_is_exposed_in_every_profile_and_gated_by_nothing() {
        // One Reader-tier declaration covers Reader, Editor and Full (`Tier::allows`), and `fd`
        // reads the index and the maps beside it — no graph, so no `Gate::Graph`.
        for profile in [Tier::Reader, Tier::Editor, Tier::Full] {
            let ctx = ToolContext {
                profile,
                graph_on: false,
                ..reader_ctx()
            };
            assert!(
                resolve_tools(&ctx).iter().any(|t| t.name == "fd"),
                "fd must be listed for {profile:?} even with the graph off"
            );
        }
    }

    #[test]
    fn index_is_offered_without_a_graph() {
        // `index` carried `Gate::Graph`, so a build or a server with the graph off advertised no
        // way to reindex -- while `index_dir_at` demonstrably needs no graph. A host that wants
        // indexing and not the graph is exactly the shape the cargo feature exists to serve, and it
        // could not ask for a pass over MCP.
        //
        // Asserted at Editor tier because that is the tier the tool is declared at; the point is the
        // GATE, not the tier.
        let ctx = ToolContext {
            profile: Tier::Editor,
            graph_on: false,
            ..reader_ctx()
        };
        // `available_names`, not `resolve_tools`: the latter filters on `m.schema.is_some()` and
        // `mcp_only` declares `schema: None`, so an MCP-only tool can never appear there. My first
        // version of this test asserted through `resolve_tools` and failed for that reason -- the
        // test was wrong, not the gate. (The `fd` test above can use `resolve_tools` because `fd`
        // carries a schema.)
        assert!(
            available_names(&ctx).contains("index"),
            "index must be offered with the graph off"
        );
    }

    #[test]
    fn verify_hidden_when_unavailable() {
        let mut ctx = reader_ctx();
        ctx.verify_available = false;
        assert!(!resolve_tools(&ctx).iter().any(|t| t.name == "verify"));
        assert!(!available_names(&ctx).contains("verify"));
    }

    #[test]
    fn sql_hidden_when_no_graph() {
        let mut ctx = reader_ctx();
        ctx.graph_on = false;
        let names: Vec<&str> = resolve_tools(&ctx).iter().map(|t| t.name).collect();
        assert!(!names.contains(&"sql"), "D1: sql is graph-gated");
        assert!(!names.contains(&"glossary") && !names.contains(&"reach"));
        assert!(names.contains(&"search") && names.contains(&"get_source_file"));
        // Every tool that can only answer FROM the graph goes with it. These two used to survive
        // `--no-graph` ungated, so the advertised set offered an ontology for a graph that cannot
        // be queried and a `graph_stats` reaching the surface the flag was supposed to close.
        // Found by reading this catalog during the Volt integration — no model ever received the
        // leak there (that client builds its own tool set), so there is no measured cost to cite.
        let avail = available_names(&ctx);
        assert!(
            !names.contains(&"get_ontology"),
            "ontology describes the graph"
        );
        assert!(!avail.contains("get_ontology"));
        assert!(
            !avail.contains("graph_stats"),
            "graph_stats answers from the graph"
        );
    }

    #[test]
    fn no_image_strips_read_page_fields() {
        let mut ctx = reader_ctx();
        ctx.no_image = true;
        let read = resolve_tools(&ctx)
            .into_iter()
            .find(|t| t.name == "read")
            .unwrap();
        let props = read
            .core_schema
            .get("properties")
            .unwrap()
            .as_object()
            .unwrap();
        assert!(!props.contains_key("page_image") && !props.contains_key("include_images"));
        // and default (no_image=false) keeps them
        let keep = resolve_tools(&reader_ctx())
            .into_iter()
            .find(|t| t.name == "read")
            .unwrap();
        let kprops = keep
            .core_schema
            .get("properties")
            .unwrap()
            .as_object()
            .unwrap();
        assert!(kprops.contains_key("page_image"));
    }

    #[test]
    fn editor_profile_adds_editor_tools_in_available_names() {
        let mut ctx = reader_ctx();
        ctx.profile = Tier::Editor;
        let a = available_names(&ctx);
        assert!(a.contains("graph_upsert") && a.contains("resolve"));
        assert!(!a.contains("purge"), "purge is Full-tier");
        let r = available_names(&reader_ctx());
        assert!(
            !r.contains("graph_upsert"),
            "Reader profile excludes editor tools"
        );
    }

    #[test]
    fn source_file_gate_and_feature_gate() {
        let mut ctx = reader_ctx();
        ctx.no_source_file = true;
        assert!(!available_names(&ctx).contains("get_source_file"));
        let mut ctx2 = reader_ctx();
        ctx2.profile = Tier::Editor; // notebook off by default
        assert!(!available_names(&ctx2).contains("note"));
        ctx2.features.notebook = true;
        assert!(available_names(&ctx2).contains("note"));
    }

    #[test]
    fn resolve_is_deterministic_across_context_cross_product() {
        use std::collections::BTreeSet;
        for &profile in &[Tier::Reader, Tier::Editor, Tier::Full] {
            for &graph_on in &[true, false] {
                for &verify in &[true, false] {
                    for &nsf in &[true, false] {
                        for &noimg in &[true, false] {
                            let ctx = ToolContext {
                                profile,
                                graph_on,
                                verify_available: verify,
                                no_source_file: nsf,
                                no_image: noimg,
                                features: FeatureSet {
                                    notebook: true,
                                    constraint: true,
                                    graph: true,
                                },
                            };
                            // available_names ⊇ resolve_tools names (resolve = schema-bearing subset)
                            let names: BTreeSet<&str> =
                                resolve_tools(&ctx).iter().map(|t| t.name).collect();
                            let avail = available_names(&ctx);
                            assert!(names.iter().all(|n| avail.contains(n)));
                            // invariants
                            assert_eq!(names.contains("verify"), verify && graph_gate_ok(true));
                            assert_eq!(names.contains("sql"), graph_on); // D1
                            assert_eq!(names.contains("get_ontology"), graph_on);
                            assert_eq!(
                                avail.contains("graph_stats"),
                                graph_on && profile.allows(Tier::Editor)
                            );
                            assert_eq!(names.contains("get_source_file"), !nsf);
                            let read = resolve_tools(&ctx)
                                .into_iter()
                                .find(|t| t.name == "read")
                                .unwrap();
                            let has_page = read.core_schema["properties"]
                                .as_object()
                                .unwrap()
                                .contains_key("page_image");
                            assert_eq!(has_page, !noimg); // no_image shaping
                        }
                    }
                }
            }
        }
    }
    fn graph_gate_ok(_v: bool) -> bool {
        true
    } // verify has no graph gate; helper kept explicit
}
