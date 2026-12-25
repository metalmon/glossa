# glossa — what is not built yet

This file lists **open direction only**. It used to carry a parallel inventory of what had shipped, which went stale the moment a release landed and was wrong for several versions before anyone noticed. For what ships today, read [CHANGELOG.md](../CHANGELOG.md) (per release), [README.md](../README.md) (the short answer) and [architecture.md](architecture.md) (how the pieces fit). Nothing below is a promise of a date.

For the reasoning graph's inference-method direction (abduction / deduction / induction and beyond), see [graph-reasoning-directions.md](graph-reasoning-directions.md).

---

## Indexing and extraction

| Item | Notes |
|------|-------|
| Parallel indexing | Indexing is sequential, one file at a time. Needs safe multi-threaded extract end to end — PDF/Office temp directories, writer locking. Opportunities beyond threads: fewer syscalls, mmap reads of source files, a persistent file list between runs (see [fff](https://github.com/dmtrKovalenko/fff)). |
| OCR for scanned PDFs | A parseable scan gets one empty stub per physical page; an unparseable one gets the filename fallback. Neither produces text. `read(page_image)` can hand the page to a vision model, but only when an agent asks for it — nothing detects an image-only page and routes it there. |
| PDF table fidelity | Office tables come through as GFM with merged spans densified; PDF tables come through as flattened layout text. The structured detector was removed as unreliable (it mis-classified multi-column prose as tables, and the grids it did find were low quality). |
| Content-based format sniffing | Routing is by suffix, with one exception: a mislabeled `.doc` that is really RTF is sniffed and rerouted. General sniffing is open. |
| Structured JSON / heading-aware HTML / row-level CSV | `.json` is indexed as plain text windows, HTML as a tag strip plus line windows, CSV at 100 rows per chunk. |
| epub, eml/msg | No extractors. |
| Engineering drawings / CAD | Direction: three layers (text metadata / image / structural CAD model), native Rust render (DXF → `tiny-skia`, STEP → `truck`), delivered as an **MCP Apps** interactive artifact behind an opt-in cargo feature, so the render happens client-side and the server stays lean. |
| Indexing UX | `+ path` per file; no bar, counters or ETA. |

## Graph

| Item | Notes |
|------|-------|
| Crash atomicity per file | Chunk graph writes autocommit; there is no one-transaction-per-file. |
| `delete_by_source` | Scans `source_path` in O(n). |
| Glossary `--expand` | The term / co-occurrence layer is not built. `CO_OCCURS` is declared with no lexical indexer behind it. |
| Induction/deduction ontology | Environment/Heuristic/INDICATES/APPLIES_TO; dual build-vs-answer agents. See [graph-reasoning-directions.md](graph-reasoning-directions.md). |
| Node-level ontology error messages | Edge errors are tailored (they point at `get_ontology → relations.X` plus an `edge_validation_hint`); node errors are still generic. |

## Temporality (valid-time → bitemporal)

Give reasoning facts a time dimension so the conformance engine can answer *"was this valid / known on date X"* and trace every verdict to the interval it held in. Phase 1 — the valid-time core, `--as-of`, `requires_validity`, `SUPERSEDES`, per-node status — has shipped; three phases are open.

Core rule throughout: **world time ≠ document time**. `valid_*` is when a fact holds in the world; `provenance` (source document / section, `created_at`) is when it was recorded.

| Phase | Scope |
|-------|-------|
| **2 — Transaction-time / bitemporal (as-at)** | `known_from` (seeded from `created_at`) / `known_to`, logical retraction for agent temporal nodes, `--as-at <T>`, combined bitemporal query |
| **3 — Temporal reasoning and hygiene** | Allen interval relations; `generalize` surfacing expired-but-referenced nodes, coverage gaps and overlaps, supersession-chain consistency; temporal conditions in `constraint_solve` (valid-as-of, one-valid-at-a-time, no-gap coverage) |
| **4 — Uncertainty and edges** | EDTF (`~` / `?` / unspecified) parsed to bounds — the raw expression has been stored since Phase 1 — strict and lenient query modes, edge-level validity |

## Constraint graph (CSP)

The solver and the `constraint_solve` tool ship behind `--features constraint`, in three modes: **validate** (do these values satisfy every constraint?), **infer** (what values are still allowed per field?) and **check** (is the constraint model itself consistent?). An agent models constraints through `graph_upsert` (`Field` → `CONSTRAINED_BY` → Range/Enum/Regex/…) and `constraint_solve` reads only that subgraph — it never extracts tables from the index.

Open: cross-field formulas and conditionals, an operator CLI, a standards mini-corpus eval, solver scaling for large enums, and **structured table tools** (`table_add_row`, `table_get`, …). Agents build `.csp` tables as free-form `note` TSV today, which is error-prone on wide or joint tables; first-class operations — add/edit/delete a row, read a table back structured, pull a table out of a source document — would let a model manipulate them as data rather than hand-formatted text. At minimum, build the tools and add eval coverage that they behave.

## Decision-tree walker (guarded-branch traversal)

Deterministic traversal of a decision tree stored in the graph, for logic where the next step depends on the previous answer: triage and diagnosis, applicability determination, approval and escalation routing. It complements flat `constraint_solve` (single-shot, and it forbids `Conditional` nesting) by moving the multi-hop choice **into code** — a fixed-signature walker `decision_walk(root, facts) → {outcome | need_field | path+citations}` walks the tree and evaluates each fork's guard by reusing the existing per-node evaluator (`build_constraint` plus the solver's `validate`). Lazy and resumable: it stops and names the missing fact instead of guessing. This keeps the thin-skeleton principle — the per-node guard stays flat, and depth comes from edge recursion and deterministic traversal rather than from a complex graph handed to a weak model.

| Item | Notes |
|------|-------|
| `decision-tree` preset | A new Tier-1 preset; bumps the preset count 26 → 27 |
| `decision_walk` MCP tool and walk function | `walk` / `signature` / `check`; reuses the constraint adapter; cycle guard, bounded depth |
| Match policy (`strict` / `ordered`) plus a `check` linter | Exclusive-with-static-check against first-match-plus-default; `check` flags overlap, gaps, unreachable branches, type mismatches |
| Per-hop against terminal-only grounding | Both through the `requires_grounding` flag; the walker surfaces whatever `MENTIONS` sit on the path |
| Authoring the trees | The hardest part — extracting branching from a regulation. An SOP/prompt pattern with `check` as the guardrail |

## Operator and product surface

| Item | Notes |
|------|-------|
| Human-friendly operator UX | Progress bars, shell completion, a browse/maintenance TUI. The CLI is scripting-first by design; none of this is. |
| Package managers | apt, Homebrew, winget. Today: GitHub Releases plus [install.md](install.md) and [deploy/](../deploy/). |
| Layer-2 term glossary | Query expansion from the co-occurrence / Term layer. Same missing lexical indexer as `--expand` above. |

---

## Product tracks

### Track A — public benchmarks

Measure the **engine** on standard QA sets (HotpotQA, 2WikiMultihopQA, MuSiQue): EM/F1, retrieval Recall@k, graph on and off. Hotpot distractor at 50 questions is logged in [benchmarks.md](benchmarks.md) (EM ~0.68–0.80, Qwen against Claude as the reader). Open: a larger N for a stable estimate (200–500), the fullwiki Recall@k run (prep shipped, run not logged), the graph on/off series (`--no-graph` shipped, benchmark not logged), and 2Wiki / MuSiQue.

Caveat worth keeping in view: English Wikipedia does not stress office or PDF extraction, legacy encodings, or offline deployment — which is most of what this engine is for.

### Track B — domain refinement

Curate domain Q/A with gold source spans; retrieval scored by span match; an LLM judge; groundedness checks. The enricher, the support ontology and the dataset export ship. Open: GEPA over `glossary` and `related` (the quad covers flat tools only — graph micro-tasks would teach the optimized prompt when and how to use reasoning chains and COMMUNITY/SIMILAR hops), a fixed domain mini-corpus with regression CI, and domain skills / ontology overlays derived from observed patterns.

### Track C — standards and constraint validation

Normative corpora (ISO, IEC, internal standards, datasheets): retrieval → constraint graph → deterministic validate/infer. The solver, the tool and the `compliance` / `qa-inspection` / `certification` presets ship. Open: the standards mini-corpus eval. This complements Track B's answer quality with **deterministic compliance** — "are these voltage and temperature ratings within the datasheet limits?" is a question with one right answer, and a reader that reasons about it is the wrong instrument.

### Ordering

1. Track B — domain mini-corpus plus regression CI.
2. Track A — fullwiki run and the graph on/off series, with a larger N.
3. Extraction quality — content sniffing, PDF table fidelity.

The eval backlog itself is keyed to the current `kbx` pipeline, documented in [eval-and-training.md](eval-and-training.md); the older table here was keyed to the retired `kb-eval` binary and its TensorZero gateway and has been removed rather than rewritten.

---

## Principles

- Pure Rust, offline, a single binary on shipping targets (`kb` on release tags; eval tooling from source).
- File-first: delete `.glossa/`, re-index — the corpus files are authoritative.
- Domain rules live in `ontology.toml`, not hardcoded in Rust.
- Profiles gate tool visibility, not data access or freshness.

## See also

- [CHANGELOG.md](../CHANGELOG.md) — what shipped, per release
- [architecture.md](architecture.md) — how the pieces fit
- [benchmarks.md](benchmarks.md) — eval numbers
- [eval-and-training.md](eval-and-training.md) — the `kbx` pipeline
