use crate::gate::config::CombinedStats;
use serde::Deserialize;
use std::collections::BTreeMap;

const CORE_NODES: &[&str] = crate::graph::STRUCTURAL_NODES;
const CORE_EDGES: &[&str] = &["CONTAINS", "MENTIONS", "CO_OCCURS", "NEXT", "PREV"];
/// Derived SOFT edges the `generalize` pass writes (dense/noisy similarity links). Like CORE_EDGES
/// they are never a reasoning hop — forced to `Grounding` so `traverse::reach` skips them (the
/// viewer already excludes them from traversal). Undeclared soft edges must not flood the walk.
const SOFT_EDGES: &[&str] = &["SIMILAR"];
/// The heading hierarchy the index builder writes (`graph::build::link_parent`). Structure, not
/// reasoning — the same category as `CONTAINS`, which is a CORE_EDGE, and written by the same
/// builder from the same `location` data.
///
/// Deliberately a THIRD list rather than an addition to CORE_EDGES: `validate_edge` lets any
/// CORE_EDGE bypass ontology validation entirely, and this change is about the traversal role
/// only. Nothing else about `PARENT`/`CHILD` moves.
///
/// They were missing from the Grounding treatment until 2026-12-01 and nobody noticed, because a
/// PDF-heavy corpus has NINE such edges in total — `nearest_ancestor` reads structure out of
/// `location`, and a PDF page ordinal has none. Too few to flood, so the defect stayed latent.
/// It would have gone live the moment PDFs gained a real hierarchy (~1844 edges on the measured
/// corpus). `SIMILAR` above was added to this same treatment after the fact for the same reason:
/// this list grows reactively, one edge type per discovered flood, and is not a considered
/// taxonomy. An explicit ontology declaration still wins over all three lists.
const STRUCTURAL_EDGES: &[&str] = &["PARENT", "CHILD"];

/// What a relation does for the reasoning traverse, declared as ontology DATA (never hardcoded
/// per edge_type in engine code — see [[graph-cross-doc-bridge]]): `Chaining` relations advance
/// the reasoning chain (the traverse layer walks these); `Grounding` relations tie a reasoning
/// node to its source evidence (e.g. `MENTIONS`) and are NOT walked as chain hops; `Attribute`
/// relations are purely descriptive. Absent/unrecognized role reads as `Chaining` — fail-open,
/// so a legacy ontology without roles still traverses exactly like before this field existed.
#[derive(Debug, Deserialize, Default, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RelationRole {
    #[default]
    Chaining,
    Grounding,
    Attribute,
}

/// Where [`Ontology::load_or_default_checked`] obtained its `Ontology` from. The prune path
/// (`graph::doctor`) uses this as a data-loss guard: under a silently-defaulted ontology, node
/// type / grounding / terminal classifications don't reflect the corpus, so a destructive prune
/// can wipe the reasoning layer wholesale. `Missing` is a legitimate setup (default ontology, no
/// file); `Unparseable` is always an operator error and blocks destructive prune without `--force`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OntologyOrigin {
    /// `.glossa/ontology.toml` was present and parsed cleanly.
    Loaded,
    /// No `.glossa/ontology.toml` at the corpus root — fell back to `Ontology::default()`.
    Missing,
    /// `.glossa/ontology.toml` existed but failed to parse — fell back to `Ontology::default()`.
    Unparseable,
}

#[derive(Debug, Deserialize, Default, Clone)]
pub struct RawRelation {
    #[serde(default)]
    pub from: Vec<String>,
    #[serde(default)]
    pub to: Vec<String>,
    /// Optional human/agent-facing note on what the relation means and how to use
    /// it — surfaced by `get_ontology` so the model builds the right shape.
    #[serde(default)]
    pub description: Option<String>,
    /// See [`RelationRole`]. Absent (legacy ontology, or a relation the author hasn't
    /// annotated yet) deserializes to `Chaining` via `#[derive(Default)]` on the enum.
    #[serde(default)]
    pub role: RelationRole,
}

#[derive(Debug, Deserialize, Default)]
struct RawValidation {
    #[serde(default)]
    strict: bool,
}

/// The `[retrieval]` overlay: per-corpus retrieval-time tuning knobs. Kept in the ontology (the only
/// per-corpus config file) so a deployment can tune retrieval without recompiling or setting env
/// vars. All keys optional; an unset key falls back to the engine default.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawRetrieval {
    /// PPR transition weight of a mechanical `SIMILAR` edge relative to a reasoning edge (1.0). Unset
    /// → engine default (see `graph::ppr::sim_weight`). Lower = leaner similarity mass (suits a
    /// stronger reader); higher = heavier (suits a weaker reader).
    #[serde(default)]
    sim_weight: Option<f32>,
    /// PPR transition weight of a reasoning-SPINE edge (a relation whose [`RelationRole`] is
    /// `Chaining`) relative to a plain reasoning edge (1.0). Unset → engine default `1.0` (a no-op).
    /// `> 1.0` BOOSTS the spine so a node's load-bearing bridge edge isn't diluted by out-degree
    /// against its Grounding/descriptive edges. See `graph::ppr::spine_weight`.
    #[serde(default)]
    spine_weight: Option<f32>,
    /// Dual-seed combination mode for `compose_ppr` from `[retrieval].bridge`: "off" | "geomean".
    /// See `graph::ppr::bridge_mode`.
    #[serde(default)]
    bridge: Option<String>,
    /// How many hits a `search` that names no `limit` returns. Unset → the engine default
    /// (`retrieve::config::DEFAULT_SEARCH_LIMIT`). This is the depth the READER sees; `[rerank]
    /// .pool_size` is how deep the cross-encoder pools behind it, and the two are independent —
    /// pooling 200 to hand the reader 20 is a normal configuration.
    #[serde(default)]
    search_limit: Option<usize>,
}

/// The `[verify]` overlay: per-corpus answer-grounding-gate tuning (see `crate::gate`). All keys
/// optional; an unset key falls back to the engine default. Kept separate from any legacy `[gate]`
/// table — this is the model-free grounding verifier, not a different concern.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawVerify {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    rare_df_frac: Option<f32>,
    #[serde(default)]
    min_answer_tokens: Option<usize>,
    #[serde(default)]
    threshold: Option<RawVerifyThreshold>,
    /// `[verify].mode`: "ac" | "nli" | "combined" — how the AC and NLI verdicts combine.
    /// Unset falls back to the engine default `Ac`. Parsed as a raw string here; the engine
    /// (`gate::config::VerifyMode::parse`) owns the enum mapping.
    #[serde(default)]
    mode: Option<String>,
    /// `[verify.ac]`: the lexical/anomaly ("AC") verifier's own threshold table, preferred over
    /// the legacy `[verify.threshold]` when present.
    #[serde(default)]
    ac: Option<RawVerifyAc>,
    /// `[verify.nli]`: the NLI support-verifier's threshold table.
    #[serde(default)]
    nli: Option<RawVerifyNli>,
    /// `[verify.combined]`: the z-score consensus calibration (Task CZ-2's output) by bucket.
    #[serde(default)]
    combined: Option<RawVerifyCombined>,
}

/// `[verify.ac]` overlay: currently just the alias threshold table (see `RawVerify::ac`).
#[derive(Debug, Deserialize, Default, Clone)]
struct RawVerifyAc {
    #[serde(default)]
    threshold: Option<RawVerifyThreshold>,
}

/// `[verify.nli]` overlay: the NLI support-verifier's calibrated thresholds by bucket, plus
/// runtime scorer selection (`scorer`/`model_dir`/`entail_index` — Plan 2 Task 3).
#[derive(Debug, Deserialize, Default, Clone)]
struct RawVerifyNli {
    #[serde(default)]
    threshold: Option<RawVerifyThreshold>,
    /// Runtime NLI scorer implementation: "in_process" | "http" (http not built yet).
    #[serde(default)]
    scorer: Option<String>,
    /// Filesystem path to the exported NLI model directory (in-process scorer only).
    #[serde(default)]
    model_dir: Option<String>,
    /// Softmax index of the entailment class in the model's output; model-export-specific.
    #[serde(default)]
    entail_index: Option<usize>,
    /// Ordered execution-provider preference list (e.g. `["cuda", "cpu"]`) for a later task's EP
    /// registration; `None`/absent when unset (see [`Ontology::verify_nli_device`]).
    #[serde(default)]
    device: Option<String>,
    /// Which GPU (device id) the CUDA/DirectML/ROCm EP binds to; `None`/absent ⇒ default device
    /// (see [`Ontology::verify_nli_gpu_id`]).
    #[serde(default)]
    gpu_id: Option<i32>,
    /// GPU arena memory cap in megabytes for the NLI EP; `None`/absent ⇒ no memory options
    /// (see [`Ontology::verify_nli_gpu_mem_mb`]).
    #[serde(default)]
    gpu_mem_mb: Option<usize>,
    /// Remote scorer endpoint base URL (`scorer = "http"`); `None`/absent when unset.
    #[serde(default)]
    endpoint: Option<String>,
    /// Remote scorer per-call timeout in ms; `None`/absent ⇒ engine default (5000).
    #[serde(default)]
    timeout_ms: Option<usize>,
    /// Optional Bearer api-key for the remote scorer; `None`/absent when unset.
    #[serde(default)]
    api_key: Option<String>,
    /// Per-batch token budget for this engine's session (`scorer = "in_process"` only). Unset ⇒
    /// the engine default. See `[rerank].batch_tokens`; the two ADD UP on a shared device.
    #[serde(default)]
    batch_tokens: Option<usize>,
    /// ONNX Runtime intra-op threads for this engine's session (`scorer = "in_process"` only).
    /// Unset ⇒ the engine default.
    #[serde(default)]
    intra_threads: Option<usize>,
}

/// `[rerank]` overlay: the retrieve→rerank cross-encoder's runtime selection. Top-level sibling of
/// `[retrieval]` (per the design spec); all keys optional, an unset key falls back to the engine
/// default in `retrieve::config::RerankConfig`.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawRerank {
    #[serde(default)]
    enabled: Option<bool>,
    /// "in_process" (v1) | "http" (later).
    #[serde(default)]
    scorer: Option<String>,
    #[serde(default)]
    model_dir: Option<String>,
    /// Candidates fetched + reranked before trimming to the caller's limit.
    #[serde(default)]
    pool_size: Option<usize>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    gpu_id: Option<i32>,
    #[serde(default)]
    gpu_mem_mb: Option<usize>,
    /// Remote reranker endpoint base URL (`scorer = "http"`); `None`/absent when unset.
    #[serde(default)]
    endpoint: Option<String>,
    /// Remote reranker per-call timeout in ms; `None`/absent ⇒ engine default (5000).
    #[serde(default)]
    timeout_ms: Option<usize>,
    /// Optional Bearer api-key for the remote reranker; `None`/absent when unset.
    #[serde(default)]
    api_key: Option<String>,
    /// Remote reranker backend name (`scorer = "http"`): tei | vllm | llamacpp | kbi | jina |
    /// cohere. `None`/absent ⇒ engine default (kbi).
    #[serde(default)]
    backend: Option<String>,
    /// Served-model name for Jina-family backends (vLLM); `None`/absent when unset.
    #[serde(default)]
    model: Option<String>,
    /// Per-batch token budget for the cross-encoder (`scorer = "in_process"` only). A batch is
    /// filled while `rows × longest_row ≤ batch_tokens`, so this is a TOKEN budget and short
    /// passages batch more densely than full-length ones. Unset ⇒ the engine default.
    #[serde(default)]
    batch_tokens: Option<usize>,
    /// ONNX Runtime intra-op threads for this engine's session (`scorer = "in_process"` only).
    /// Unset ⇒ the engine default.
    #[serde(default)]
    intra_threads: Option<usize>,
}

/// `[verify.combined]` overlay: per-bucket z-score consensus calibration (see
/// `RawVerify::combined` and [`Ontology::verify_combined_single`]).
#[derive(Debug, Deserialize, Default, Clone)]
struct RawVerifyCombined {
    #[serde(default)]
    single: Option<RawCombinedStats>,
    #[serde(default)]
    multi: Option<RawCombinedStats>,
}

/// One bucket's calibrated z-score consensus stats. All five keys are optional at the TOML level
/// (so a partial/in-progress calibration round-trips without a parse error); [`Ontology`] only
/// promotes a bucket to `Some(CombinedStats)` when ALL FIVE are present — see
/// [`Ontology::verify_combined_single`].
#[derive(Debug, Deserialize, Default, Clone)]
struct RawCombinedStats {
    #[serde(default)]
    mean_ac: Option<f32>,
    #[serde(default)]
    std_ac: Option<f32>,
    #[serde(default)]
    mean_nli: Option<f32>,
    #[serde(default)]
    std_nli: Option<f32>,
    #[serde(default)]
    threshold: Option<f32>,
}

/// Calibrated grounding thresholds by [`crate::gate::score::Bucket`]. `None` (either field, or the
/// whole table) means uncalibrated — the gate must abstain rather than guess a threshold.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawVerifyThreshold {
    #[serde(default)]
    single: Option<f32>,
    #[serde(default)]
    multi: Option<f32>,
}

/// One valid reasoning shape: an anchor node type plus the ordered relations leading from it
/// (e.g. anchor `Symptom`, relations `[CAUSED_BY, RESOLVED_BY]`). A node survives hygiene if it
/// lies on a COMPLETE instance of ANY declared spine — so distinct case shapes (causal
/// troubleshooting vs informational how-to) coexist without one pruning the other.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawSpine {
    #[serde(default)]
    anchor: String,
    #[serde(default)]
    relations: Vec<String>,
}

/// Public form of a reasoning spine (see `RawSpine`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spine {
    pub anchor: String,
    pub relations: Vec<String>,
}

/// The `[reasoning]` overlay: domain-specific graph rules, kept OUT of the Rust code so the
/// engine stays domain-agnostic (support is one overlay among many). All keys optional.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawReasoning {
    /// Valid reasoning shapes; a node survives hygiene if on a complete instance of any.
    #[serde(default)]
    spines: Vec<RawSpine>,
    /// Transitive-closure composition rules, each `[a, b, result]`.
    #[serde(default)]
    closure: Vec<Vec<String>>,
    /// Override of the structural (never-reasoning) types. Defaults to the core nodes.
    #[serde(default)]
    structural: Vec<String>,
}

/// A type of constraint that can be applied to fields (e.g. Range, Regex, Enum).
/// Defines which edge types a constraint of this type expects as parameters.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawConstraintType {
    #[serde(default)]
    params: Vec<String>,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Debug, Default)]
pub struct ConstraintType {
    pub params: Vec<String>,
}

/// A documented graph-building pattern. `example` is for humans reading the TOML;
/// agent-facing export omits it (models copy examples when uncertain).
#[derive(Debug, Deserialize, Default, Clone)]
struct RawPattern {
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    example: Option<String>,
}

/// Parsed `[meta]` overlay — domain label and optional prose for operators/agents.
#[derive(Debug, Deserialize, Default, Clone)]
struct RawMeta {
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    tier: Option<u8>,
    #[serde(default)]
    aliases: Vec<String>,
}

#[derive(Debug, Deserialize, Default, Clone)]
struct RawCompileHint {
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    prefer_triggers: Vec<String>,
}

/// `[tables]` overlay — CSV import and constraint-compiler settings (domain-agnostic).
#[derive(Debug, Deserialize, Default, Clone)]
struct RawTables {
    #[serde(default)]
    delimiter: Option<String>,
    #[serde(default)]
    skip_columns: Vec<String>,
    #[serde(default)]
    parameter_columns: Vec<String>,
    #[serde(default)]
    compile_hints: BTreeMap<String, RawCompileHint>,
    #[serde(default)]
    on_unsupported: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct CompileHint {
    pub strategy: Option<String>,
    pub prefer_triggers: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OnUnsupported {
    #[default]
    Error,
    Skip,
    Warn,
}

impl OnUnsupported {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "error" => Some(Self::Error),
            "skip" => Some(Self::Skip),
            "warn" => Some(Self::Warn),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TablesConfig {
    pub delimiter: String,
    pub skip_columns: Vec<String>,
    pub parameter_columns: Vec<String>,
    pub compile_hints: BTreeMap<String, CompileHint>,
    pub on_unsupported: OnUnsupported,
}

impl Default for TablesConfig {
    fn default() -> Self {
        Self {
            delimiter: "|".into(),
            skip_columns: vec![],
            parameter_columns: vec![],
            compile_hints: BTreeMap::new(),
            on_unsupported: OnUnsupported::Error,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pattern {
    pub description: String,
    /// Human-only illustration; not exported via `get_ontology`.
    pub example: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Meta {
    pub domain: Option<String>,
    pub description: Option<String>,
    pub note: Option<String>,
    pub family: Option<String>,
    pub tier: u8,
    pub aliases: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct RawOntology {
    #[serde(default)]
    meta: RawMeta,
    #[serde(default)]
    entities: BTreeMap<String, toml::Value>,
    #[serde(default)]
    relations: BTreeMap<String, RawRelation>,
    #[serde(default)]
    validation: RawValidation,
    #[serde(default)]
    retrieval: RawRetrieval,
    #[serde(default)]
    verify: RawVerify,
    #[serde(default)]
    rerank: RawRerank,
    #[serde(default)]
    reasoning: RawReasoning,
    #[serde(default)]
    constraint_types: BTreeMap<String, RawConstraintType>,
    #[serde(default)]
    patterns: BTreeMap<String, RawPattern>,
    #[serde(default)]
    tables: RawTables,
}

#[derive(Debug, Default)]
pub struct Ontology {
    meta: Meta,
    entity_types: std::collections::BTreeSet<String>,
    /// Optional per-entity id prefix (e.g. Symptom → "sym"). Unset types fall back to lowercase type name.
    id_prefixes: BTreeMap<String, String>,
    relations: BTreeMap<String, RawRelation>,
    strict: bool,
    reasoning: RawReasoning,
    constraint_types: BTreeMap<String, ConstraintType>,
    patterns: BTreeMap<String, Pattern>,
    tables: TablesConfig,
    /// How-to notes keyed by entity / relation / constraint-type name, surfaced by
    /// `get_ontology`. Optional per type; empty when the ontology declares none.
    descriptions: BTreeMap<String, String>,
    /// Entity types whose nodes must carry a `MENTIONS` grounding edge.
    grounding_types: std::collections::BTreeSet<String>,
    /// Entity types whose nodes must carry a valid-time interval.
    validity_types: std::collections::BTreeSet<String>,
    /// Per-corpus PPR `SIMILAR`-edge weight from `[retrieval].sim_weight`, validated finite ≥ 0.
    /// `None` when unset → PPR uses the engine default. See [`Ontology::ppr_sim_weight`].
    ppr_sim_weight: Option<f32>,
    /// Per-corpus PPR spine (Chaining-role) edge weight from `[retrieval].spine_weight`, validated
    /// finite ≥ 0. `None` when unset → PPR uses the engine default (1.0). See
    /// [`Ontology::ppr_spine_weight`].
    ppr_spine_weight: Option<f32>,
    /// Per-corpus dual-seed PPR mode from `[retrieval].bridge`. `None` when unset → engine default
    /// Off. See [`Ontology::ppr_bridge_mode`].
    ppr_bridge: Option<String>,
    /// Per-corpus `[retrieval].search_limit`: default hit count for a `search` that names none.
    /// `None` when unset → the engine default. See [`Ontology::search_limit`].
    search_limit: Option<usize>,
    /// Per-corpus answer-grounding-gate overlay from `[verify]`. `None` per field when unset →
    /// `gate::config::VerifyConfig` applies its engine default. See the `verify_*` getters.
    verify_enabled: Option<bool>,
    verify_rare_df_frac: Option<f32>,
    verify_min_answer_tokens: Option<usize>,
    verify_threshold_single: Option<f32>,
    verify_threshold_multi: Option<f32>,
    /// Per-corpus `[verify].mode` override ("ac" | "nli" | "combined"). `None` when unset →
    /// `gate::config::VerifyConfig` applies its engine default (`Ac`). See [`Ontology::verify_mode`].
    verify_mode: Option<String>,
    /// Per-corpus `[verify.ac.threshold]` override, preferred over the legacy
    /// `[verify.threshold]` fields above. See [`Ontology::verify_ac_threshold_single`].
    verify_ac_threshold_single: Option<f32>,
    verify_ac_threshold_multi: Option<f32>,
    /// Per-corpus `[verify.nli.threshold]` override. See [`Ontology::verify_nli_threshold_single`].
    verify_nli_threshold_single: Option<f32>,
    verify_nli_threshold_multi: Option<f32>,
    /// Per-corpus `[verify.nli]` runtime scorer selection (Plan 2 Task 3). `None` per field when
    /// unset → `gate::config::VerifyConfig` applies its engine default (no scorer ⇒ AC-only). See
    /// [`Ontology::verify_nli_scorer`], [`Ontology::verify_nli_model_dir`],
    /// [`Ontology::verify_nli_entail_index`].
    verify_nli_scorer: Option<String>,
    verify_nli_model_dir: Option<String>,
    verify_nli_entail_index: Option<usize>,
    /// Per-corpus `[verify.nli].execution_providers` ordered EP preference list, empty when unset.
    /// See [`Ontology::verify_nli_device`].
    verify_nli_device: Option<String>,
    /// Per-corpus `[verify.nli].ep_device` GPU device id, or `None` when unset.
    /// See [`Ontology::verify_nli_gpu_id`].
    verify_nli_gpu_id: Option<i32>,
    /// Per-corpus `[verify.nli].ep_mem_limit_mb` GPU memory cap (MB), or `None` when unset.
    /// See [`Ontology::verify_nli_gpu_mem_mb`].
    verify_nli_gpu_mem_mb: Option<usize>,
    /// Per-corpus `[verify.nli]` remote scorer keys (`scorer = "http"`): endpoint / timeout / api-key.
    verify_nli_endpoint: Option<String>,
    verify_nli_timeout_ms: Option<usize>,
    verify_nli_api_key: Option<String>,
    /// Per-corpus `[verify.combined.<bucket>]` z-score consensus calibration (Task CZ-2's output).
    /// `None` when the bucket's table is absent OR only partially populated — see
    /// [`Ontology::verify_combined_single`].
    verify_combined_single: Option<CombinedStats>,
    verify_combined_multi: Option<CombinedStats>,
    /// Per-corpus `[rerank]` overlay for the retrieve→rerank cross-encoder. `None`/empty per field
    /// when unset → `retrieve::config::RerankConfig` applies its engine default. See the
    /// `rerank_*` getters.
    rerank_enabled: Option<bool>,
    rerank_scorer: Option<String>,
    rerank_model_dir: Option<String>,
    rerank_pool_size: Option<usize>,
    rerank_device: Option<String>,
    rerank_gpu_id: Option<i32>,
    rerank_gpu_mem_mb: Option<usize>,
    /// Per-corpus `[rerank]` remote scorer keys (`scorer = "http"`): endpoint / timeout / api-key /
    /// backend / model.
    rerank_endpoint: Option<String>,
    rerank_timeout_ms: Option<usize>,
    rerank_api_key: Option<String>,
    /// Per-corpus `[rerank].batch_tokens` / `.intra_threads`, and the `[verify.nli]` pair. `None`
    /// when unset OR when configured as 0 — a zero means "I did not choose", never "never batch"
    /// or "no threads", neither of which is a state the engine can be in.
    rerank_batch_tokens: Option<usize>,
    rerank_intra_threads: Option<usize>,
    verify_nli_batch_tokens: Option<usize>,
    verify_nli_intra_threads: Option<usize>,
    rerank_backend: Option<String>,
    rerank_model: Option<String>,
}

fn entity_id_prefix(v: &toml::Value) -> Option<String> {
    v.get("id_prefix")
        .and_then(|p| p.as_str())
        .map(str::to_string)
}

/// Promotes a `[verify.combined.<bucket>]` table to `CombinedStats` only when ALL FIVE keys are
/// present — a partial table (calibration mid-run, or a typo) is treated as not-calibrated rather
/// than guessing missing stats as zero. See [`Ontology::verify_combined_single`].
fn combined_stats_from_raw(r: &RawCombinedStats) -> Option<CombinedStats> {
    Some(CombinedStats {
        mean_ac: r.mean_ac?,
        std_ac: r.std_ac?,
        mean_nli: r.mean_nli?,
        std_nli: r.std_nli?,
        threshold: r.threshold?,
    })
}

impl Ontology {
    pub fn parse(toml_str: &str) -> anyhow::Result<Ontology> {
        let raw: RawOntology = toml::from_str(toml_str)?;
        let id_prefixes = raw
            .entities
            .iter()
            .filter_map(|(name, v)| entity_id_prefix(v).map(|p| (name.clone(), p)))
            .collect();
        let grounding_types = raw
            .entities
            .iter()
            .filter_map(|(name, v)| {
                v.get("requires_grounding")
                    .and_then(|b| b.as_bool())
                    .filter(|&b| b)
                    .map(|_| name.clone())
            })
            .collect();
        let validity_types = raw
            .entities
            .iter()
            .filter_map(|(name, v)| {
                v.get("requires_validity")
                    .and_then(|b| b.as_bool())
                    .filter(|&b| b)
                    .map(|_| name.clone())
            })
            .collect();
        // Collect how-to notes from entities, relations, and constraint types into
        // one map keyed by name (they share a type namespace in the graph).
        let mut descriptions: BTreeMap<String, String> = BTreeMap::new();
        for (name, v) in &raw.entities {
            if let Some(d) = v.get("description").and_then(|d| d.as_str()) {
                descriptions.insert(name.clone(), d.to_string());
            }
        }
        for (name, r) in &raw.relations {
            if let Some(d) = &r.description {
                descriptions.insert(name.clone(), d.clone());
            }
        }
        for (name, c) in &raw.constraint_types {
            if let Some(d) = &c.description {
                descriptions.insert(name.clone(), d.clone());
            }
        }
        let patterns = raw
            .patterns
            .into_iter()
            .filter_map(|(name, p)| {
                let description = p.description.filter(|d| !d.is_empty())?;
                Some((
                    name,
                    Pattern {
                        description,
                        example: p.example.filter(|e| !e.is_empty()),
                    },
                ))
            })
            .collect();
        let mut tables = TablesConfig::default();
        if let Some(d) = raw.tables.delimiter.filter(|d| !d.is_empty()) {
            tables.delimiter = d;
        }
        if !raw.tables.skip_columns.is_empty() {
            tables.skip_columns = raw.tables.skip_columns;
        }
        tables.parameter_columns = raw.tables.parameter_columns;
        tables.compile_hints = raw
            .tables
            .compile_hints
            .into_iter()
            .map(|(k, h)| {
                (
                    k,
                    CompileHint {
                        strategy: h.strategy,
                        prefer_triggers: h.prefer_triggers,
                    },
                )
            })
            .collect();
        if let Some(mode) = raw
            .tables
            .on_unsupported
            .as_deref()
            .and_then(OnUnsupported::parse)
        {
            tables.on_unsupported = mode;
        }

        Ok(Ontology {
            meta: Meta {
                domain: raw.meta.domain.filter(|d| !d.is_empty()),
                description: raw.meta.description.filter(|d| !d.is_empty()),
                note: raw.meta.note.filter(|d| !d.is_empty()),
                family: raw.meta.family.filter(|d| !d.is_empty()),
                tier: raw.meta.tier.unwrap_or(2),
                aliases: raw
                    .meta
                    .aliases
                    .into_iter()
                    .map(|a| a.trim().to_string())
                    .filter(|a| !a.is_empty())
                    .collect(),
            },
            entity_types: raw.entities.keys().cloned().collect(),
            id_prefixes,
            relations: raw.relations,
            strict: raw.validation.strict,
            ppr_sim_weight: raw
                .retrieval
                .sim_weight
                .filter(|w| w.is_finite() && *w >= 0.0),
            ppr_spine_weight: raw
                .retrieval
                .spine_weight
                .filter(|w| w.is_finite() && *w >= 0.0),
            ppr_bridge: raw.retrieval.bridge,
            // A limit of 0 would silence search entirely; treat it as unset rather than as a
            // configuration that returns nothing.
            search_limit: raw.retrieval.search_limit.filter(|n| *n > 0),
            verify_enabled: raw.verify.enabled,
            verify_rare_df_frac: raw.verify.rare_df_frac,
            verify_min_answer_tokens: raw.verify.min_answer_tokens,
            verify_threshold_single: raw.verify.threshold.as_ref().and_then(|t| t.single),
            verify_threshold_multi: raw.verify.threshold.as_ref().and_then(|t| t.multi),
            verify_mode: raw.verify.mode.clone(),
            verify_ac_threshold_single: raw
                .verify
                .ac
                .as_ref()
                .and_then(|a| a.threshold.as_ref())
                .and_then(|t| t.single),
            verify_ac_threshold_multi: raw
                .verify
                .ac
                .as_ref()
                .and_then(|a| a.threshold.as_ref())
                .and_then(|t| t.multi),
            verify_nli_threshold_single: raw
                .verify
                .nli
                .as_ref()
                .and_then(|n| n.threshold.as_ref())
                .and_then(|t| t.single),
            verify_nli_threshold_multi: raw
                .verify
                .nli
                .as_ref()
                .and_then(|n| n.threshold.as_ref())
                .and_then(|t| t.multi),
            verify_nli_scorer: raw.verify.nli.as_ref().and_then(|n| n.scorer.clone()),
            verify_nli_model_dir: raw.verify.nli.as_ref().and_then(|n| n.model_dir.clone()),
            verify_nli_entail_index: raw.verify.nli.as_ref().and_then(|n| n.entail_index),
            verify_nli_device: raw.verify.nli.as_ref().and_then(|n| n.device.clone()),
            verify_nli_gpu_id: raw.verify.nli.as_ref().and_then(|n| n.gpu_id),
            verify_nli_gpu_mem_mb: raw.verify.nli.as_ref().and_then(|n| n.gpu_mem_mb),
            verify_nli_endpoint: raw.verify.nli.as_ref().and_then(|n| n.endpoint.clone()),
            verify_nli_timeout_ms: raw.verify.nli.as_ref().and_then(|n| n.timeout_ms),
            verify_nli_api_key: raw.verify.nli.as_ref().and_then(|n| n.api_key.clone()),
            verify_combined_single: raw
                .verify
                .combined
                .as_ref()
                .and_then(|c| c.single.as_ref())
                .and_then(combined_stats_from_raw),
            verify_combined_multi: raw
                .verify
                .combined
                .as_ref()
                .and_then(|c| c.multi.as_ref())
                .and_then(combined_stats_from_raw),
            rerank_enabled: raw.rerank.enabled,
            rerank_scorer: raw.rerank.scorer.clone(),
            rerank_model_dir: raw.rerank.model_dir.clone(),
            rerank_pool_size: raw.rerank.pool_size,
            rerank_device: raw.rerank.device.clone(),
            rerank_gpu_id: raw.rerank.gpu_id,
            rerank_gpu_mem_mb: raw.rerank.gpu_mem_mb,
            rerank_endpoint: raw.rerank.endpoint.clone(),
            rerank_timeout_ms: raw.rerank.timeout_ms,
            rerank_api_key: raw.rerank.api_key.clone(),
            rerank_backend: raw.rerank.backend.clone(),
            rerank_model: raw.rerank.model.clone(),
            // A configured 0 reads as unset, not as "never batch" / "no threads": zero would
            // either silence the engine or hand ORT its own thread heuristic, and neither is what
            // someone typing 0 intends.
            rerank_batch_tokens: raw.rerank.batch_tokens.filter(|n| *n > 0),
            rerank_intra_threads: raw.rerank.intra_threads.filter(|n| *n > 0),
            verify_nli_batch_tokens: raw
                .verify
                .nli
                .as_ref()
                .and_then(|n| n.batch_tokens)
                .filter(|n| *n > 0),
            verify_nli_intra_threads: raw
                .verify
                .nli
                .as_ref()
                .and_then(|n| n.intra_threads)
                .filter(|n| *n > 0),
            reasoning: raw.reasoning,
            constraint_types: raw
                .constraint_types
                .into_iter()
                .map(|(k, v)| (k, ConstraintType { params: v.params }))
                .collect(),
            patterns,
            tables,
            descriptions,
            grounding_types,
            validity_types,
        })
    }

    /// How-to note for an entity / relation / constraint-type name, if the
    /// ontology declares one. Surfaced by `get_ontology`.
    pub fn description(&self, name: &str) -> Option<&str> {
        self.descriptions.get(name).map(|s| s.as_str())
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    pub fn patterns(&self) -> &BTreeMap<String, Pattern> {
        &self.patterns
    }

    pub fn tables(&self) -> &TablesConfig {
        &self.tables
    }

    /// Prefix used when deriving a node id for `node_type` (`id_for` / label sanitize).
    pub fn id_abbrev(&self, node_type: &str) -> String {
        self.id_prefixes
            .get(node_type)
            .cloned()
            .unwrap_or_else(|| node_type.to_lowercase())
    }

    /// Whether nodes of `node_type` must carry a `MENTIONS` grounding edge.
    pub fn requires_grounding(&self, node_type: &str) -> bool {
        self.grounding_types.contains(node_type)
    }

    /// Whether nodes of `node_type` must carry a valid-time interval.
    pub fn requires_validity(&self, node_type: &str) -> bool {
        self.validity_types.contains(node_type)
    }

    /// Grounding-required entity types that are NOT an eligible sink of any Chaining relation —
    /// i.e. no Chaining relation lists them (or a wildcard) on its `to` side. Backward reasoning
    /// (`kbx reason`) and densify write `query-side --Chaining--> terminal` edges, so a grounded
    /// terminal that no Chaining relation can target is never a valid sink: `validate_edge` rejects
    /// every such edge and the pass silently produces nothing. A Chaining relation with an empty or
    /// `*` `to` accepts ANY sink (mirrors `validate_edge`'s wildcard), so it clears every grounded
    /// type. Result is sorted and deduped. See [`Ontology::supports_backward_reasoning`].
    pub fn grounded_types_missing_chaining_sink(&self) -> Vec<String> {
        let mut wildcard_sink = false;
        let mut chaining_sinks: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for rel in self.relations.values() {
            if rel.role != RelationRole::Chaining {
                continue;
            }
            if rel.to.is_empty() || rel.to.iter().any(|t| t == "*") {
                wildcard_sink = true;
            } else {
                chaining_sinks.extend(rel.to.iter().cloned());
            }
        }
        if wildcard_sink {
            return Vec::new();
        }
        let mut out: Vec<String> = self
            .grounding_types
            .iter()
            .filter(|t| !chaining_sinks.contains(*t))
            .cloned()
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Whether this ontology can support backward reasoning / densify: it declares at least one
    /// grounding-required type AND at least one of those types is a Chaining sink (see
    /// [`Ontology::grounded_types_missing_chaining_sink`]). When `false`, `kbx reason` / densify
    /// would silently synthesize nothing — callers surface a guard instead of the silent no-op.
    pub fn supports_backward_reasoning(&self) -> bool {
        !self.grounding_types.is_empty()
            && self.grounded_types_missing_chaining_sink().len() < self.grounding_types.len()
    }

    /// The reasoning spines — the valid shapes a node must lie on a complete instance of to
    /// survive the hygiene prune. Malformed entries (empty anchor or relations) are dropped.
    /// Empty when unset.
    pub fn spines(&self) -> Vec<Spine> {
        self.reasoning
            .spines
            .iter()
            .filter(|s| !s.anchor.is_empty() && !s.relations.is_empty())
            .map(|s| Spine {
                anchor: s.anchor.clone(),
                relations: s.relations.clone(),
            })
            .collect()
    }

    /// Transitive-closure composition rules as `(a, b, result)` triples. Malformed inner vecs
    /// (length != 3) are skipped — that is a config error, not graph data.
    pub fn closure_rules(&self) -> Vec<(String, String, String)> {
        self.reasoning
            .closure
            .iter()
            .filter(|r| r.len() == 3)
            .map(|r| (r[0].clone(), r[1].clone(), r[2].clone()))
            .collect()
    }

    /// The set of declared entity type names.
    pub fn entity_types(&self) -> &std::collections::BTreeSet<String> {
        &self.entity_types
    }

    /// The raw relations map (primarily for JSON export).
    pub fn raw_relations(&self) -> &BTreeMap<String, RawRelation> {
        &self.relations
    }

    /// Whether validation is strict (unknown entity types rejected).
    pub fn strict(&self) -> bool {
        self.strict
    }

    /// Get the map of defined constraint types (e.g. "Range" → {params: ["min", "max"]}).
    pub fn constraint_types(&self) -> &BTreeMap<String, ConstraintType> {
        &self.constraint_types
    }

    /// Check if a constraint type is defined in the ontology.
    pub fn has_constraint_type(&self, name: &str) -> bool {
        self.constraint_types.contains_key(name)
    }

    /// The structural (never-reasoning) types. Declared override, else the core nodes.
    pub fn structural(&self) -> Vec<String> {
        if self.reasoning.structural.is_empty() {
            CORE_NODES.iter().map(|s| s.to_string()).collect()
        } else {
            self.reasoning.structural.clone()
        }
    }

    /// Entity types that are endpoints (`from` or `to`) of any relation named in any spine.
    /// Used by the hygiene pass to tell a "doomed" reasoning node (a spine-type node not on a
    /// complete chain) from an auxiliary one. Empty when there are no spines.
    pub fn spine_types(&self) -> std::collections::HashSet<String> {
        let mut out = std::collections::HashSet::new();
        for sp in &self.reasoning.spines {
            for rel in &sp.relations {
                if let Some(r) = self.relations.get(rel) {
                    out.extend(r.from.iter().cloned());
                    out.extend(r.to.iter().cloned());
                }
            }
        }
        out
    }

    /// The distinct relation types that make up the reasoning spines, in first-seen order
    /// (e.g. `[CAUSED_BY, RESOLVED_BY]`). `glossary` walks these to render a reasoning node's
    /// full chain (Symptom→Cause→Resolution, Task→Resolution) in a single call. Empty when
    /// there are no spines — keeps the chain walk ontology-driven, never hard-coded.
    pub fn spine_relations(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for sp in &self.reasoning.spines {
            if sp.anchor.is_empty() || sp.relations.is_empty() {
                continue;
            }
            for rel in &sp.relations {
                if !out.iter().any(|r| r == rel) {
                    out.push(rel.clone());
                }
            }
        }
        out
    }

    pub fn load_or_default(root: &std::path::Path) -> Ontology {
        Self::load_or_default_checked(root).0
    }

    /// [`Ontology::load_or_default`], shared and parsed at most once per (file, revision).
    ///
    /// `RerankConfig::resolve`, `VerifyConfig::resolve` and `resolve_search_limit` each load the
    /// ontology, so a single MCP `search` parsed the same file twice. Caching the parse outright
    /// would be a behaviour change in the wrong direction: today an edited `ontology.toml` takes
    /// effect on the next query, and a long-lived server is exactly where that matters. So an
    /// entry is reused only while the file's modification time and length are unchanged — a
    /// `stat` per call instead of a parse per call, with the same visible semantics.
    ///
    /// Callers that only READ fields take the `Arc`; `load_or_default` still returns an owned
    /// value for the paths that need one.
    ///
    /// Note there is a SECOND ontology cache, per server instance, in the MCP layer
    /// (`GlossaServer::ontology_cache`) with the same mtime-stamped shape. It sits in front of the
    /// tool handlers, while this one sits behind them, in the config resolvers that `retrieve()`
    /// and the gate reach directly and that have no access to a server object. Both validate, so
    /// the pair is correct but redundant; collapsing them is worth doing and is not this change —
    /// the MCP one carries a race-guard and a test seam that deserve their own pass.
    pub fn load_or_default_shared(root: &std::path::Path) -> std::sync::Arc<Ontology> {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, OnceLock};
        type Stamp = (Option<std::time::SystemTime>, u64);
        #[allow(clippy::type_complexity)]
        static CACHE: OnceLock<Mutex<HashMap<std::path::PathBuf, (Stamp, Arc<Ontology>)>>> =
            OnceLock::new();

        let path = root.join(".glossa").join("ontology.toml");
        let stamp: Stamp = std::fs::metadata(&path)
            .map(|m| (m.modified().ok(), m.len()))
            .unwrap_or((None, 0));

        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        // A poisoned lock must not take the gate or retrieval down: fall back to parsing, which is
        // exactly the behaviour this cache replaces.
        let Ok(mut guard) = cache.lock() else {
            return Arc::new(Self::load_or_default(root));
        };
        if let Some((seen, ont)) = guard.get(&path) {
            if *seen == stamp {
                return Arc::clone(ont);
            }
        }
        let ont = Arc::new(Self::load_or_default(root));
        guard.insert(path, (stamp, Arc::clone(&ont)));
        ont
    }

    /// Like [`Ontology::load_or_default`] but also reports WHERE the ontology came from — loaded
    /// cleanly from `.glossa/ontology.toml`, or silently defaulted because that file is missing or
    /// unparseable. Every existing caller keeps using `load_or_default` (which discards the origin);
    /// the prune path (`graph::doctor`) uses the origin as a data-loss guard: an `Unparseable`
    /// ontology file means every grounded/terminal/type classification is untrustworthy, so a
    /// destructive prune under it is refused. `Missing` is NOT treated as an error — running on the
    /// default ontology (no `.glossa/ontology.toml`) is a legitimate, common setup, and the
    /// symptom-based mass-wipe guards still protect it.
    pub fn load_or_default_checked(root: &std::path::Path) -> (Ontology, OntologyOrigin) {
        let p = root.join(".glossa").join("ontology.toml");
        match std::fs::read_to_string(&p) {
            Ok(s) => match Ontology::parse(&s) {
                Ok(ont) => (ont, OntologyOrigin::Loaded),
                // A present-but-broken ontology.toml is never intentional: fall back to the default
                // (unchanged behavior) but flag it so prune can refuse a wipe against garbage types.
                Err(_) => (Ontology::default(), OntologyOrigin::Unparseable),
            },
            Err(_) => (Ontology::default(), OntologyOrigin::Missing),
        }
    }

    /// Per-corpus PPR `SIMILAR`-edge weight from `[retrieval].sim_weight` (validated finite ≥ 0), or
    /// `None` when the ontology declares none — in which case PPR applies its engine default.
    pub fn ppr_sim_weight(&self) -> Option<f32> {
        self.ppr_sim_weight
    }

    /// Per-corpus PPR spine (Chaining-role) edge weight from `[retrieval].spine_weight` (validated
    /// finite ≥ 0), or `None` when the ontology declares none — in which case PPR applies its engine
    /// default (1.0, a no-op). See [`Ontology::relation_role`] for which edges count as spine.
    pub fn ppr_spine_weight(&self) -> Option<f32> {
        self.ppr_spine_weight
    }

    /// Per-corpus dual-seed PPR mode from `[retrieval].bridge` ("off" | "geomean"), or `None` when
    /// the ontology declares none — in which case PPR applies its engine default (Off).
    pub fn ppr_bridge_mode(&self) -> Option<String> {
        self.ppr_bridge.clone()
    }

    /// Per-corpus `[verify].enabled` override, or `None` when the ontology declares none — in which
    /// case `gate::config::VerifyConfig` applies its engine default (`false`).
    pub fn verify_enabled(&self) -> Option<bool> {
        self.verify_enabled
    }

    /// Per-corpus `[verify].rare_df_frac` override, or `None` when the ontology declares none.
    pub fn verify_rare_df_frac(&self) -> Option<f32> {
        self.verify_rare_df_frac
    }

    /// Per-corpus `[verify].min_answer_tokens` override, or `None` when the ontology declares none.
    pub fn verify_min_answer_tokens(&self) -> Option<usize> {
        self.verify_min_answer_tokens
    }

    /// Per-corpus `[verify].threshold.single` override, or `None` when uncalibrated.
    pub fn verify_threshold_single(&self) -> Option<f32> {
        self.verify_threshold_single
    }

    /// Per-corpus `[verify].threshold.multi` override, or `None` when uncalibrated.
    pub fn verify_threshold_multi(&self) -> Option<f32> {
        self.verify_threshold_multi
    }

    /// Per-corpus `[verify].mode` override ("ac" | "nli" | "combined"), or `None` when the
    /// ontology declares none — in which case `gate::config::VerifyConfig` applies its engine
    /// default (`Ac`).
    pub fn verify_mode(&self) -> Option<String> {
        self.verify_mode.clone()
    }

    /// Per-corpus `[verify.ac.threshold].single` override, or `None` when uncalibrated.
    pub fn verify_ac_threshold_single(&self) -> Option<f32> {
        self.verify_ac_threshold_single
    }

    /// Per-corpus `[verify.ac.threshold].multi` override, or `None` when uncalibrated.
    pub fn verify_ac_threshold_multi(&self) -> Option<f32> {
        self.verify_ac_threshold_multi
    }

    /// Per-corpus `[verify.nli.threshold].single` override, or `None` when uncalibrated.
    pub fn verify_nli_threshold_single(&self) -> Option<f32> {
        self.verify_nli_threshold_single
    }

    /// Per-corpus `[verify.nli.threshold].multi` override, or `None` when uncalibrated.
    pub fn verify_nli_threshold_multi(&self) -> Option<f32> {
        self.verify_nli_threshold_multi
    }

    /// Per-corpus `[verify.nli].scorer` override ("in_process" | "http"), or `None` when the
    /// ontology declares none — in which case `gate::config::VerifyConfig` leaves it unset and
    /// `gate::resolve_scorer` returns `None` (AC-only, fail-open).
    pub fn verify_nli_scorer(&self) -> Option<&str> {
        self.verify_nli_scorer.as_deref()
    }

    /// Per-corpus `[verify.nli].model_dir` override (in-process scorer only), or `None` when unset.
    pub fn verify_nli_model_dir(&self) -> Option<&str> {
        self.verify_nli_model_dir.as_deref()
    }

    /// Per-corpus `[verify.nli].entail_index` override, or `None` when unset — in which case
    /// `gate::config::VerifyConfig` applies its engine default (`0`).
    pub fn verify_nli_entail_index(&self) -> Option<usize> {
        self.verify_nli_entail_index
    }

    /// Per-corpus `[verify.nli].execution_providers` ordered EP preference list (e.g.
    /// `["cuda", "cpu"]`), or an empty slice when the ontology declares none — in which case
    /// `gate::config::VerifyConfig::resolve` applies its engine default (`["cpu"]`).
    pub fn verify_nli_device(&self) -> Option<&str> {
        self.verify_nli_device.as_deref()
    }

    /// Per-corpus `[verify.nli].ep_device` GPU device id (which GPU the CUDA/DirectML/ROCm EP binds
    /// to), or `None` when unset — in which case `gate::config::VerifyConfig` leaves it `None` and
    /// the EP uses its default device (today's behavior).
    pub fn verify_nli_gpu_id(&self) -> Option<i32> {
        self.verify_nli_gpu_id
    }

    /// Per-corpus `[verify.nli].ep_mem_limit_mb` GPU arena memory cap in megabytes, or `None` when
    /// unset — in which case `gate::config::VerifyConfig` leaves it `None` and the EP sets no memory
    /// options (today's behavior).
    pub fn verify_nli_gpu_mem_mb(&self) -> Option<usize> {
        self.verify_nli_gpu_mem_mb
    }

    /// Per-corpus `[verify.nli].endpoint` remote scorer base URL (`scorer="http"`), or `None`.
    pub fn verify_nli_endpoint(&self) -> Option<&str> {
        self.verify_nli_endpoint.as_deref()
    }

    /// Per-corpus `[verify.nli].timeout_ms` remote scorer per-call timeout, or `None` (engine default).
    pub fn verify_nli_timeout_ms(&self) -> Option<usize> {
        self.verify_nli_timeout_ms
    }

    /// Per-corpus `[verify.nli].api_key` Bearer key for the remote scorer, or `None`.
    pub fn verify_nli_api_key(&self) -> Option<&str> {
        self.verify_nli_api_key.as_deref()
    }

    /// Per-corpus `[retrieval].search_limit`: how many hits a `search` with no explicit `limit`
    /// returns. `None` when unset or zero (engine default applies).
    pub fn search_limit(&self) -> Option<usize> {
        self.search_limit
    }

    /// Per-corpus `[rerank].batch_tokens`, or `None` when unset or zero.
    pub fn rerank_batch_tokens(&self) -> Option<usize> {
        self.rerank_batch_tokens
    }

    /// Per-corpus `[rerank].intra_threads`, or `None` when unset or zero.
    pub fn rerank_intra_threads(&self) -> Option<usize> {
        self.rerank_intra_threads
    }

    /// Per-corpus `[verify.nli].batch_tokens`, or `None` when unset or zero.
    pub fn verify_nli_batch_tokens(&self) -> Option<usize> {
        self.verify_nli_batch_tokens
    }

    /// Per-corpus `[verify.nli].intra_threads`, or `None` when unset or zero.
    pub fn verify_nli_intra_threads(&self) -> Option<usize> {
        self.verify_nli_intra_threads
    }

    /// Per-corpus `[rerank].enabled`, or `None` when unset.
    pub fn rerank_enabled(&self) -> Option<bool> {
        self.rerank_enabled
    }

    /// Per-corpus `[rerank].scorer` ("in_process" | "http"), or `None` when unset.
    pub fn rerank_scorer(&self) -> Option<&str> {
        self.rerank_scorer.as_deref()
    }

    /// Per-corpus `[rerank].model_dir` (in-process scorer only), or `None` when unset.
    pub fn rerank_model_dir(&self) -> Option<&str> {
        self.rerank_model_dir.as_deref()
    }

    /// Per-corpus `[rerank].pool_size`, or `None` when unset (engine default applies).
    pub fn rerank_pool_size(&self) -> Option<usize> {
        self.rerank_pool_size
    }

    /// Per-corpus `[rerank].execution_providers`, or an empty slice when unset.
    pub fn rerank_device(&self) -> Option<&str> {
        self.rerank_device.as_deref()
    }

    /// Per-corpus `[rerank].ep_device` GPU device id, or `None` when unset.
    pub fn rerank_gpu_id(&self) -> Option<i32> {
        self.rerank_gpu_id
    }

    /// Per-corpus `[rerank].ep_mem_limit_mb` GPU arena cap (MB), or `None` when unset.
    pub fn rerank_gpu_mem_mb(&self) -> Option<usize> {
        self.rerank_gpu_mem_mb
    }

    /// Per-corpus `[rerank].endpoint` remote reranker base URL (`scorer="http"`), or `None`.
    pub fn rerank_endpoint(&self) -> Option<&str> {
        self.rerank_endpoint.as_deref()
    }

    /// Per-corpus `[rerank].timeout_ms` remote reranker per-call timeout, or `None` (engine default).
    pub fn rerank_timeout_ms(&self) -> Option<usize> {
        self.rerank_timeout_ms
    }

    /// Per-corpus `[rerank].api_key` Bearer key for the remote reranker, or `None`.
    pub fn rerank_api_key(&self) -> Option<&str> {
        self.rerank_api_key.as_deref()
    }

    /// Per-corpus `[rerank].backend` remote reranker backend name (`scorer="http"`), or `None`
    /// (engine default `kbi`).
    pub fn rerank_backend(&self) -> Option<&str> {
        self.rerank_backend.as_deref()
    }

    /// Per-corpus `[rerank].model` served-model name for Jina-family remote backends, or `None`.
    pub fn rerank_model(&self) -> Option<&str> {
        self.rerank_model.as_deref()
    }

    /// Per-corpus `[verify.combined.single]` z-score consensus calibration, or `None` when the
    /// table is absent OR only partially populated (any of `mean_ac, std_ac, mean_nli, std_nli,
    /// threshold` missing) — a partial table is treated as not-calibrated, never as zero-filled.
    pub fn verify_combined_single(&self) -> Option<CombinedStats> {
        self.verify_combined_single
    }

    /// Per-corpus `[verify.combined.multi]` z-score consensus calibration, or `None` when the
    /// table is absent OR only partially populated. See [`Ontology::verify_combined_single`].
    pub fn verify_combined_multi(&self) -> Option<CombinedStats> {
        self.verify_combined_multi
    }

    pub fn validate_node(&self, node_type: &str) -> Result<(), String> {
        // Constraint types (Range, Enum, Formula, …) are node types too: the agent
        // instantiates them and links Field → CONSTRAINED_BY → <constraint node>.
        if CORE_NODES.contains(&node_type)
            || node_type == crate::graph::FACT
            || self.entity_types.contains(node_type)
            || self.constraint_types.contains_key(node_type)
            || !self.strict
        {
            Ok(())
        } else {
            Err(format!("unknown entity type '{node_type}' (strict)"))
        }
    }

    pub fn validate_edge(
        &self,
        edge_type: &str,
        from_type: &str,
        to_type: &str,
    ) -> Result<(), String> {
        if CORE_EDGES.contains(&edge_type) {
            return Ok(());
        }
        if edge_type == crate::graph::LEADS_TO {
            return Ok(());
        }
        match self.relations.get(edge_type) {
            Some(r) => {
                let ok = |allowed: &Vec<String>, t: &str| {
                    allowed.is_empty() || allowed.iter().any(|a| a == "*" || a == t)
                };
                if ok(&r.from, from_type) && ok(&r.to, to_type) {
                    Ok(())
                } else {
                    let hint = edge_validation_hint(edge_type, from_type, to_type);
                    Err(format!(
                        "relation '{edge_type}' endpoints {from_type}->{to_type} not allowed — \
                         check get_ontology → relations.{edge_type} for allowed from/to types{hint}"
                    ))
                }
            }
            None if self.strict => Err(format!("unknown relation '{edge_type}' (strict)")),
            None => Ok(()),
        }
    }

    /// The declared [`RelationRole`] for `edge_type` — exact match first, then a
    /// trimmed/case-insensitive fallback (the small model / a caller may pass a slightly
    /// differently-cased relation name); an unknown relation defaults to `Chaining`
    /// (fail-open: same behavior as if no ontology were loaded at all).
    pub fn relation_role(&self, edge_type: &str) -> RelationRole {
        if let Some(r) = self.relations.get(edge_type) {
            return r.role;
        }
        // Built-in structural edges (MENTIONS, CONTAINS, CO_OCCURS, NEXT, PREV) are never in the
        // declared `relations` map — the 26 presets declare NO grounding relations. Without this
        // they'd fall through to the Chaining default, and the cross-doc bridge in `traverse::reach`
        // would walk `MENTIONS` as a chain hop and flood over grounding edges. Treat any undeclared
        // CORE_EDGE as Grounding so the traverse layer skips it as a reasoning hop. An explicit
        // declaration (checked above) still wins. See [[graph-cross-doc-bridge]].
        if CORE_EDGES.contains(&edge_type)
            || SOFT_EDGES.contains(&edge_type)
            || STRUCTURAL_EDGES.contains(&edge_type)
        {
            return RelationRole::Grounding;
        }
        let norm = edge_type.trim().to_lowercase();
        if let Some(role) = self
            .relations
            .iter()
            .find(|(k, _)| k.trim().to_lowercase() == norm)
            .map(|(_, r)| r.role)
        {
            return role;
        }
        if CORE_EDGES
            .iter()
            .chain(SOFT_EDGES)
            .chain(STRUCTURAL_EDGES)
            .any(|c| c.to_lowercase() == norm)
        {
            return RelationRole::Grounding;
        }
        RelationRole::default()
    }

    /// Allowed (from-types, to-types) for a relation — empty vecs when the relation is
    /// unknown or leaves an end unconstrained. Used to disambiguate an edge endpoint when
    /// a Field and its Enum share a label (CONSTRAINED_BY `from` wants the Field, `to` the
    /// Enum), so the two do not collide onto the same node.
    pub fn endpoint_types(&self, edge_type: &str) -> (Vec<String>, Vec<String>) {
        self.relations
            .get(edge_type)
            .map(|r| (r.from.clone(), r.to.clone()))
            .unwrap_or_default()
    }
}

/// Extra guidance when a common mistake is detected (IF_FIELD/IF_VALUE → Field).
fn edge_validation_hint(edge_type: &str, from_type: &str, to_type: &str) -> &'static str {
    match (edge_type, from_type, to_type) {
        ("IF_FIELD", "Conditional", "Field") => {
            " — IF_FIELD must go to a Literal node (label = trigger field name as text), not a Field"
        }
        ("IF_VALUE", "Conditional", "Field") => {
            " — IF_VALUE must go to a Literal node (label = trigger value as text), not a Field"
        }
        ("HAS_MIN" | "HAS_MAX" | "HAS_PATTERN" | "HAS_EXPRESSION", _, "Field") => {
            " — parameter edges go to Literal nodes, not Field"
        }
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = r#"
[entities.Person]
props = ["full_name"]
[relations.AUTHORED_BY]
from = ["Document"]
to = ["Person"]
[validation]
strict = true
[constraint_types.Range]
params = ["min", "max"]
[constraint_types.Regex]
params = ["pattern"]
"#;

    #[test]
    fn fact_and_leads_to_are_standard_under_strict_typed_ontology() {
        // A strict ontology declaring ONLY a typed layer (no Fact / no LEADS_TO).
        let toml = r#"
[entities.Symptom]
[entities.Cause]
[relations.CAUSED_BY]
from = ["Symptom"]
to = ["Cause"]
[validation]
strict = true
"#;
        let o = Ontology::parse(toml).unwrap();
        // Fact (base reasoning node) is accepted even though undeclared.
        assert!(o.validate_node(crate::graph::FACT).is_ok());
        // LEADS_TO (base chaining relation) is accepted Fact->Fact even though undeclared.
        assert!(o
            .validate_edge(
                crate::graph::LEADS_TO,
                crate::graph::FACT,
                crate::graph::FACT
            )
            .is_ok());
        // ...and it is a reasoning hop, not grounding.
        assert!(matches!(
            o.relation_role(crate::graph::LEADS_TO),
            RelationRole::Chaining
        ));
        // The typed layer still validates normally.
        assert!(o.validate_edge("CAUSED_BY", "Symptom", "Cause").is_ok());
        assert!(o.validate_node("Bogus").is_err()); // unrelated unknown type still rejected
    }

    #[test]
    fn meta_and_patterns_parsed() {
        let toml = r#"
[meta]
domain = "regulatory"
description = "Test."

[patterns.foo]
description = "A pattern."
example = "human only"

[entities.X]
description = "entity"
"#;
        let o = Ontology::parse(toml).unwrap();
        assert_eq!(o.meta().domain.as_deref(), Some("regulatory"));
        let p = o.patterns().get("foo").unwrap();
        assert_eq!(p.description, "A pattern.");
        assert_eq!(p.example.as_deref(), Some("human only"));
    }

    #[test]
    fn meta_catalog_fields_parse_and_default() {
        let toml = r#"
[meta]
description = "X"
family = "compliance"
tier = 1
aliases = ["normocontrol", "conformance"]
[entities.Field]
props = []
"#;
        let o = Ontology::parse(toml).unwrap();
        let m = o.meta();
        assert_eq!(m.family.as_deref(), Some("compliance"));
        assert_eq!(m.tier, 1);
        assert_eq!(
            m.aliases,
            vec!["normocontrol".to_string(), "conformance".to_string()]
        );

        // absent → tier defaults to 2, family None, aliases empty
        let o2 = Ontology::parse("[entities.X]\nprops=[]\n").unwrap();
        assert_eq!(o2.meta().tier, 2);
        assert!(o2.meta().family.is_none());
        assert!(o2.meta().aliases.is_empty());

        // empty family string → None; blank/whitespace aliases are trimmed away
        let o3 = Ontology::parse(
            "[meta]\nfamily = \"\"\naliases = [\"  spaced  \", \"\", \"   \"]\n[entities.X]\nprops=[]\n",
        )
        .unwrap();
        assert!(o3.meta().family.is_none());
        assert_eq!(o3.meta().aliases, vec!["spaced".to_string()]);
    }

    #[test]
    fn core_types_always_allowed() {
        let o = Ontology::parse(TOML).unwrap();
        assert!(o.validate_node("Document").is_ok());
        assert!(o.validate_edge("CONTAINS", "Document", "Section").is_ok());
    }

    #[test]
    fn constraint_types_parsed() {
        let o = Ontology::parse(TOML).unwrap();
        assert!(o.has_constraint_type("Range"));
        assert!(o.has_constraint_type("Regex"));
        assert!(!o.has_constraint_type("Enum"));
        let range = o.constraint_types().get("Range").unwrap();
        assert_eq!(range.params, vec!["min", "max"]);
    }

    #[test]
    fn constraint_types_absent_by_default() {
        let o = Ontology::default();
        assert!(o.constraint_types().is_empty());
    }

    #[test]
    fn constraint_types_are_valid_node_types_under_strict() {
        let o = Ontology::parse(TOML).unwrap();
        assert!(o.validate_node("Range").is_ok());
        assert!(o.validate_node("Regex").is_ok());
        assert!(o.validate_node("Enum").is_err()); // not declared in this ontology
    }

    #[test]
    fn declared_types_pass_undeclared_fail_under_strict() {
        let o = Ontology::parse(TOML).unwrap();
        assert!(o.validate_node("Person").is_ok());
        assert!(o.validate_node("Alien").is_err());
        assert!(o.validate_edge("AUTHORED_BY", "Document", "Person").is_ok());
        assert!(o.validate_edge("AUTHORED_BY", "Document", "Alien").is_err());
        assert!(o.validate_edge("MADE_UP", "Person", "Person").is_err());
    }

    #[test]
    fn non_strict_allows_unknown() {
        let o = Ontology::default(); // strict = false
        assert!(o.validate_node("Anything").is_ok());
        assert!(o.validate_edge("WHATEVER", "A", "B").is_ok());
    }

    const REASONING_TOML: &str = r#"
[reasoning]
spines = [
  { anchor = "Symptom", relations = ["CAUSED_BY", "RESOLVED_BY"] },
  { anchor = "Task", relations = ["RESOLVED_BY"] },
]
mentions = "MENTIONS"
closure = [["CAUSED_BY", "RESOLVED_BY", "RESOLVED_BY"], ["A", "B"]]
structural = ["Document", "Section"]
"#;

    #[test]
    fn reasoning_section_parses() {
        let o = Ontology::parse(REASONING_TOML).unwrap();
        let spines = o.spines();
        assert_eq!(spines.len(), 2);
        assert_eq!(spines[0].anchor, "Symptom");
        assert_eq!(
            spines[0].relations,
            vec!["CAUSED_BY".to_string(), "RESOLVED_BY".to_string()]
        );
        assert_eq!(spines[1].anchor, "Task");
        assert_eq!(spines[1].relations, vec!["RESOLVED_BY".to_string()]);
        assert_eq!(
            o.structural(),
            vec!["Document".to_string(), "Section".to_string()]
        );
    }

    #[test]
    fn closure_rules_skip_malformed() {
        // the `["A","B"]` inner (len 2) must be dropped; the valid triple kept
        let o = Ontology::parse(REASONING_TOML).unwrap();
        assert_eq!(
            o.closure_rules(),
            vec![(
                "CAUSED_BY".into(),
                "RESOLVED_BY".into(),
                "RESOLVED_BY".into()
            )]
        );
    }

    #[test]
    fn spine_types_from_relations() {
        let toml = r#"
[relations.CAUSED_BY]
from = ["Symptom"]
to = ["Cause"]
[relations.RESOLVED_BY]
from = ["Symptom", "Cause"]
to = ["Resolution"]
[reasoning]
spines = [{ anchor = "Symptom", relations = ["CAUSED_BY", "RESOLVED_BY"] }]
"#;
        let o = Ontology::parse(toml).unwrap();
        let types = o.spine_types();
        assert_eq!(
            types,
            ["Symptom", "Cause", "Resolution"]
                .into_iter()
                .map(String::from)
                .collect()
        );
        // no spine → no types
        assert!(Ontology::parse(TOML).unwrap().spine_types().is_empty());
    }

    #[test]
    fn spine_relations_deduped_in_order() {
        // union across both spines, first-seen order, RESOLVED_BY not repeated
        let o = Ontology::parse(REASONING_TOML).unwrap();
        assert_eq!(
            o.spine_relations(),
            vec!["CAUSED_BY".to_string(), "RESOLVED_BY".to_string()]
        );
        // no spine → no relations
        assert!(Ontology::parse(TOML).unwrap().spine_relations().is_empty());
    }

    #[test]
    fn reasoning_absent_yields_defaults() {
        let o = Ontology::parse(TOML).unwrap(); // TOML has no [reasoning]
        assert!(o.spines().is_empty());
        assert!(o.closure_rules().is_empty());
        assert_eq!(
            o.structural(),
            vec!["Document", "Section", "Term", "Topic"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn id_prefix_parsed_and_fallback() {
        let toml = r#"
[entities.Symptom]
id_prefix = "sym"
props = []
[entities.Parameter]
props = []
"#;
        let o = Ontology::parse(toml).unwrap();
        assert_eq!(o.id_abbrev("Symptom"), "sym");
        assert_eq!(o.id_abbrev("Parameter"), "parameter");
        assert_eq!(o.id_abbrev("Unknown"), "unknown");
    }

    #[test]
    fn load_or_default_reads_file_else_default() {
        let dir = tempfile::tempdir().unwrap();
        // missing file → default (permissive)
        let o = Ontology::load_or_default(dir.path());
        assert!(o.validate_node("Anything").is_ok());
        // present file → parsed (strict)
        std::fs::create_dir_all(dir.path().join(".glossa")).unwrap();
        std::fs::write(
            dir.path().join(".glossa/ontology.toml"),
            "[entities.Person]\nprops=[]\n[validation]\nstrict=true\n",
        )
        .unwrap();
        let o2 = Ontology::load_or_default(dir.path());
        assert!(o2.validate_node("Person").is_ok());
        assert!(o2.validate_node("Alien").is_err());
    }

    // Review Focus 4: the TOML half of the ontology subsystem has nothing to do with
    // `GraphStore`/rusqlite, so it must keep working with the graph feature off. NOT gated
    // by `feature = "graph"` — this is the proof.
    #[test]
    fn ontology_toml_loads_and_reads_a_field_back_without_the_graph_feature() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".glossa")).unwrap();
        std::fs::write(
            dir.path().join(".glossa/ontology.toml"),
            "[retrieval]\nsearch_limit = 7\n",
        )
        .unwrap();
        let o = Ontology::load_or_default(dir.path());
        assert_eq!(o.search_limit(), Some(7));
    }

    #[test]
    fn load_or_default_checked_reports_origin() {
        let dir = tempfile::tempdir().unwrap();
        // No file → Missing (a legitimate default-ontology setup, not an error).
        assert_eq!(
            Ontology::load_or_default_checked(dir.path()).1,
            OntologyOrigin::Missing
        );
        // Present but broken → Unparseable (defaults, but flagged so prune can refuse).
        std::fs::create_dir_all(dir.path().join(".glossa")).unwrap();
        std::fs::write(
            dir.path().join(".glossa/ontology.toml"),
            "this is not valid toml = = =\n[unterminated",
        )
        .unwrap();
        assert_eq!(
            Ontology::load_or_default_checked(dir.path()).1,
            OntologyOrigin::Unparseable
        );
        // Present and valid → Loaded.
        std::fs::write(
            dir.path().join(".glossa/ontology.toml"),
            "[entities.Person]\nprops=[]\n",
        )
        .unwrap();
        assert_eq!(
            Ontology::load_or_default_checked(dir.path()).1,
            OntologyOrigin::Loaded
        );
    }

    #[test]
    fn terminal_as_sink_detection() {
        // Terminal-as-SINK: grounded Resolution is the `to` of a Chaining relation -> supported.
        let sink = Ontology::parse(
            "[entities.Symptom]\n[entities.Resolution]\nrequires_grounding = true\n\
             [relations.RESOLVED_BY]\nfrom = [\"Symptom\"]\nto = [\"Resolution\"]\nrole = \"chaining\"\n",
        )
        .unwrap();
        assert!(sink.grounded_types_missing_chaining_sink().is_empty());
        assert!(sink.supports_backward_reasoning());

        // Terminal-as-SOURCE: grounded Grant appears only on the `from` side -> never a sink ->
        // flagged, and the ontology can't back backward reasoning at all.
        let source = Ontology::parse(
            "[entities.Grant]\nrequires_grounding = true\n[entities.Resource]\n\
             [relations.GRANTS]\nfrom = [\"Grant\"]\nto = [\"Resource\"]\nrole = \"chaining\"\n",
        )
        .unwrap();
        assert_eq!(
            source.grounded_types_missing_chaining_sink(),
            vec!["Grant".to_string()]
        );
        assert!(!source.supports_backward_reasoning());

        // A Chaining relation with an empty `to` is a wildcard sink (mirrors `validate_edge`), so
        // every grounded type is reachable as a sink -> supported.
        let wild = Ontology::parse(
            "[entities.Thing]\nrequires_grounding = true\n\
             [relations.REL]\nfrom = [\"Thing\"]\nto = []\nrole = \"chaining\"\n",
        )
        .unwrap();
        assert!(wild.grounded_types_missing_chaining_sink().is_empty());
        assert!(wild.supports_backward_reasoning());

        // A grounding relation targeting the grounded type does NOT make it a chaining sink: only
        // Chaining edges are written query-side->terminal, so a Grounding `to` must not count.
        let grounding_only = Ontology::parse(
            "[entities.Doc]\n[entities.Fact]\nrequires_grounding = true\n\
             [relations.MENTIONS]\nfrom = [\"Fact\"]\nto = [\"Doc\"]\nrole = \"grounding\"\n\
             [relations.SUPPORTS]\nfrom = [\"Fact\"]\nto = [\"Doc\"]\nrole = \"grounding\"\n",
        )
        .unwrap();
        assert_eq!(
            grounding_only.grounded_types_missing_chaining_sink(),
            vec!["Fact".to_string()]
        );
        assert!(!grounding_only.supports_backward_reasoning());
    }

    #[test]
    fn requires_grounding_flag_parses() {
        let ont = Ontology::parse(
            r#"
[entities.Resolution]
requires_grounding = true
[entities.Symptom]
"#,
        )
        .unwrap();
        assert!(ont.requires_grounding("Resolution"));
        assert!(!ont.requires_grounding("Symptom"));
        assert!(!ont.requires_grounding("Cause")); // undeclared → false, no panic
    }

    #[test]
    fn relation_role_parses_and_defaults_to_chaining() {
        let toml = r#"
[entities.A]
[entities.B]
[relations.LEADS_TO]
from = ["A"]
to = ["B"]
role = "chaining"
[relations.MENTIONS]
from = ["A"]
to = ["B"]
"#;
        let o = Ontology::parse(toml).unwrap();
        assert!(matches!(
            o.relation_role("LEADS_TO"),
            RelationRole::Chaining
        ));
        assert!(matches!(
            o.relation_role("MENTIONS"),
            RelationRole::Chaining
        )); // absent -> default
        assert!(matches!(
            o.relation_role("UNKNOWN_REL"),
            RelationRole::Chaining
        )); // unknown -> default
    }

    #[test]
    fn relation_role_grounding_and_attribute_parse() {
        let toml = r#"
[entities.A]
[entities.B]
[relations.MENTIONS]
from = ["A"]
to = ["B"]
role = "grounding"
[relations.HAS_NAME]
from = ["A"]
to = ["B"]
role = "attribute"
"#;
        let o = Ontology::parse(toml).unwrap();
        assert!(matches!(
            o.relation_role("MENTIONS"),
            RelationRole::Grounding
        ));
        assert!(matches!(
            o.relation_role("HAS_NAME"),
            RelationRole::Attribute
        ));
    }

    #[test]
    fn relation_role_normalized_lookup() {
        // exact match works; a case/whitespace variant still resolves to the declared role
        // (fuzzy/normalized lookup, mirroring how edge_type vocab is elsewhere case-exact but
        // here we fall back to a trimmed/case-insensitive match before defaulting).
        let toml = r#"
[entities.A]
[entities.B]
[relations.LEADS_TO]
from = ["A"]
to = ["B"]
role = "chaining"
"#;
        let o = Ontology::parse(toml).unwrap();
        assert!(matches!(
            o.relation_role("leads_to"),
            RelationRole::Chaining
        ));
        assert!(matches!(
            o.relation_role(" LEADS_TO "),
            RelationRole::Chaining
        ));
    }

    #[test]
    fn relation_role_undeclared_core_edges_are_grounding() {
        // The 26 presets declare NO grounding relations; grounding is the built-in CORE_EDGES
        // (MENTIONS, …). An undeclared CORE_EDGE must read as Grounding so `traverse::reach` never
        // walks it as a reasoning chain hop (bridge-flood guard). See [[graph-cross-doc-bridge]].
        let toml = r#"
[entities.A]
[entities.B]
[relations.LEADS_TO]
from = ["A"]
to = ["B"]
role = "chaining"
"#;
        let o = Ontology::parse(toml).unwrap();
        for core in ["MENTIONS", "CONTAINS", "CO_OCCURS", "NEXT", "PREV"] {
            assert!(
                matches!(o.relation_role(core), RelationRole::Grounding),
                "undeclared core edge {core} must be Grounding"
            );
        }
        // Normalized (case/whitespace) variant of a core edge also reads Grounding.
        assert!(matches!(
            o.relation_role(" mentions "),
            RelationRole::Grounding
        ));
        // A real declared chaining relation is unaffected.
        assert!(matches!(
            o.relation_role("LEADS_TO"),
            RelationRole::Chaining
        ));
    }

    #[test]
    fn relation_role_similar_derived_edge_is_grounding() {
        // `generalize` writes soft-similarity SIMILAR edges (dense/noisy, link-prediction). They are
        // not a reasoning relation — `traverse::reach` must NOT walk them as chain hops (else the
        // salience/coherence FP-control is undermined by similarity noise). The viewer already
        // excludes SIMILAR from traversal; the reasoning layer must too. Undeclared → Grounding.
        let o = Ontology::default();
        assert!(matches!(
            o.relation_role("SIMILAR"),
            RelationRole::Grounding
        ));
        assert!(matches!(
            o.relation_role(" similar "),
            RelationRole::Grounding
        ));
    }

    #[test]
    fn relation_role_heading_hierarchy_is_grounding_but_a_declaration_still_wins() {
        // `PARENT`/`CHILD` are the index builder's heading hierarchy: structure, like `CONTAINS`,
        // and never a reasoning hop. Undeclared → Grounding, case/whitespace-insensitively.
        let o = Ontology::default();
        assert!(matches!(o.relation_role("PARENT"), RelationRole::Grounding));
        assert!(matches!(o.relation_role("CHILD"), RelationRole::Grounding));
        assert!(matches!(
            o.relation_role(" child "),
            RelationRole::Grounding
        ));

        // The escape hatch the fallback promises: a corpus that genuinely reasons over its
        // hierarchy can declare it, and the declaration must beat the built-in list.
        let toml = r#"
[relations.PARENT]
role = "chaining"
"#;
        let declared = Ontology::parse(toml).unwrap();
        assert!(matches!(
            declared.relation_role("PARENT"),
            RelationRole::Chaining
        ));
    }

    #[test]
    fn requires_validity_flag_parses() {
        let toml = r#"
[entities.Record]
requires_validity = true
[entities.Note]
props = []
"#;
        let ont = Ontology::parse(toml).unwrap();
        assert!(ont.requires_validity("Record"));
        assert!(!ont.requires_validity("Note"));
        assert!(!ont.requires_validity("Absent")); // undeclared → false, no panic
    }

    #[test]
    fn rerank_config_round_trips_from_ontology() {
        let o = Ontology::parse(
            "[rerank]\nenabled=true\nscorer=\"in_process\"\nmodel_dir=\"/m\"\n\
             pool_size=40\ndevice=\"cuda\"\ngpu_id=1\ngpu_mem_mb=1024\n",
        )
        .unwrap();
        assert_eq!(o.rerank_enabled(), Some(true));
        assert_eq!(o.rerank_scorer(), Some("in_process"));
        assert_eq!(o.rerank_model_dir(), Some("/m"));
        assert_eq!(o.rerank_pool_size(), Some(40));
        assert_eq!(o.rerank_device(), Some("cuda"));
        assert_eq!(o.rerank_gpu_id(), Some(1));
        assert_eq!(o.rerank_gpu_mem_mb(), Some(1024));
    }

    #[test]
    fn rerank_config_absent_is_all_none() {
        let o = Ontology::parse("[meta]\nname=\"x\"\n").unwrap();
        assert_eq!(o.rerank_enabled(), None);
        assert_eq!(o.rerank_scorer(), None);
        assert_eq!(o.rerank_device(), None);
    }

    /// Both engines carry the pair, and a configured 0 reads as unset. Zero is the interesting
    /// case: someone writing it means "none", while the engine would read it as "never batch" or
    /// as ORT's own thread heuristic — neither a state the engine can actually be in.
    #[test]
    fn compute_knobs_round_trip_and_zero_reads_as_unset() {
        let o = Ontology::parse(
            "[rerank]\nbatch_tokens=4096\nintra_threads=4\n\
             [verify.nli]\nbatch_tokens=0\nintra_threads=0\n",
        )
        .unwrap();
        assert_eq!(o.rerank_batch_tokens(), Some(4096));
        assert_eq!(o.rerank_intra_threads(), Some(4));
        assert_eq!(o.verify_nli_batch_tokens(), None, "a configured 0 is unset");
        assert_eq!(o.verify_nli_intra_threads(), None);
    }

    /// The cache must not cost the semantics it replaces: an unchanged file is parsed once, and an
    /// EDITED one still takes effect — a long-lived server is exactly where that matters, and it
    /// is the reason this is stamped rather than simply memoised.
    #[test]
    fn shared_ontology_is_reused_until_the_file_changes() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join(".glossa");
        std::fs::create_dir_all(&g).unwrap();
        let path = g.join("ontology.toml");
        std::fs::write(&path, "[rerank]\npool_size=40\n").unwrap();

        let a = Ontology::load_or_default_shared(dir.path());
        let b = Ontology::load_or_default_shared(dir.path());
        assert!(
            std::sync::Arc::ptr_eq(&a, &b),
            "an unchanged file must be parsed once"
        );
        assert_eq!(a.rerank_pool_size(), Some(40));

        // Rewrite with a different length, so the stamp differs regardless of filesystem
        // timestamp granularity.
        std::fs::write(&path, "[rerank]\npool_size=400\n").unwrap();
        let c = Ontology::load_or_default_shared(dir.path());
        assert!(!std::sync::Arc::ptr_eq(&a, &c), "an edit must be picked up");
        assert_eq!(c.rerank_pool_size(), Some(400));
    }

    /// A corpus with no ontology at all still resolves, and still caches — the missing-file case is
    /// the common one, and re-deriving the default per query was the cost being removed.
    #[test]
    fn shared_ontology_handles_a_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let a = Ontology::load_or_default_shared(dir.path());
        let b = Ontology::load_or_default_shared(dir.path());
        assert!(std::sync::Arc::ptr_eq(&a, &b));
        assert_eq!(a.rerank_pool_size(), None);
    }

    #[test]
    fn compute_knobs_absent_are_none_on_both_engines() {
        let o = Ontology::parse("[meta]\nname=\"x\"\n").unwrap();
        assert_eq!(o.rerank_batch_tokens(), None);
        assert_eq!(o.rerank_intra_threads(), None);
        assert_eq!(o.verify_nli_batch_tokens(), None);
        assert_eq!(o.verify_nli_intra_threads(), None);
    }
}
