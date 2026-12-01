//! Generic tool-calling agent loop, driven through the neutral `ChatTransport` seam instead of a
//! raw-`Value`-shaped OpenAI closure. This is the SAME dedup/streak/NBA/round-cap substrate that
//! used to live inline in `backend::openai::run_agent_loop` (see that module's history) — moved
//! here VERBATIM (Task 3 of the multi-api-transport plan) so both `OpenAiTransport` and (later)
//! `AnthropicTransport` drive one implementation instead of each growing their own copy.
//!
//! `backend::openai::run_agent_loop` (the pre-existing `Fn(&[Value]) -> Result<Value>` calling
//! convention) is kept as a THIN backward-compatible shim over this function — its three
//! not-yet-migrated callers (`build::extract`, `distil::chain`, `gepa_graph`; migrating them to
//! `ChatTransport` directly is Phase 2 Task 6 of the plan) keep compiling unchanged. The dedup/
//! streak/NBA logic itself lives in exactly ONE place: here.

use crate::backend::resample::{call_with_resample, ResamplePolicy};
use crate::backend::transport::{ChatTransport, TurnReply};
use crate::backend::user_sim::DialogueGate;
use crate::lab::Endpoint;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

/// A recorded reader episode: the complete chat trajectory of one `run_agent_loop` invocation,
/// captured for fine-tuning dataset collection (SFT/DPO). Filled ONLY when a caller threads a
/// `Some(&mut CapturedEpisode)` sink into [`run_agent_loop`]; with `None` (every existing caller)
/// nothing is recorded and the loop is byte-identical to before.
///
/// `messages` is the full conversation the loop drove — the seed system+user, every assistant
/// turn (with its `tool_calls`), every `tool` result, and finally the assistant's answer turn
/// (appended by the recorder, since the loop returns that text rather than pushing it) — so it can
/// be replayed straight through an Unsloth `apply_chat_template`. `system`/`tools` mirror the
/// arguments the loop was called with (the OpenAI backend folds its system prompt into
/// `messages[0]` and passes `system: None`, so read the system role from `messages` there).
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CapturedEpisode {
    /// The `system` argument the loop was driven with, when the transport takes it out-of-band
    /// (`None` for the OpenAI backend, which seeds the system message inside `messages`).
    pub system: Option<String>,
    /// The tools schema advertised to the model this episode (`None` when tools were disabled).
    pub tools: Option<Value>,
    /// The full trajectory, ending in the final `{"role":"assistant","content": <answer>}` turn.
    pub messages: Vec<Value>,
}

/// Record the finished trajectory into `capture` (a no-op when it is `None`). Clones the running
/// `messages`, appends the terminal assistant answer turn (the loop returns its text rather than
/// pushing it), and stamps the `system`/`tools` the loop was driven with. Called at every return
/// path so whichever branch terminates the loop yields a complete episode.
fn record_episode(
    capture: &mut Option<&mut CapturedEpisode>,
    system: Option<&str>,
    tools: Option<&Value>,
    messages: &[Value],
    final_text: &str,
) {
    if let Some(cap) = capture.as_deref_mut() {
        let mut m = messages.to_vec();
        m.push(json!({ "role": "assistant", "content": final_text }));
        cap.system = system.map(str::to_string);
        cap.tools = tools.cloned();
        cap.messages = m;
    }
}

/// One logical model turn = `resample(OUTER)` over `resilient(INNER)` over `transport.call`, via
/// [`call_with_resample`]. The INNER resilience layer handles hard network/rate-limit/fallback
/// failures (per the endpoint's opt-in `rate_limit`/`fallback`); the OUTER resample layer retries a
/// soft-degenerate OUTPUT (length cap, repetition loop, empty no-tool turn) up to
/// [`ResamplePolicy`]'s bounds. For the PRIMARY link the already-built `transport` is reused
/// verbatim (so the injected mock transport in tests, and today's real transport, drive the primary
/// exactly as before); only fallback links build their own transport. With `ep.fallback` empty,
/// `ep.rate_limit` absent, and a non-degenerate first reply this is a single un-throttled
/// `transport.call` returned unchanged.
fn resilient_call(
    transport: &dyn ChatTransport,
    ep: &Endpoint,
    system: Option<&str>,
    messages: &[Value],
    tools: Option<&Value>,
    temperature: Option<f64>,
) -> anyhow::Result<TurnReply> {
    call_with_resample(
        transport,
        ep,
        system,
        messages,
        tools,
        temperature,
        ResamplePolicy::default(),
    )
}

/// Reactive client-side middle-out truncation (for servers with a hard context window and NO
/// server-side middle-out): a normal tool-calling search piles up `role:"tool"` results over rounds
/// until the prompt exceeds the window and the server HARD-rejects the request. We catch THAT specific
/// error, shrink the transcript, and retry — see [`call_with_context_retry`].
///
/// How many of the most-recent tool results are kept full on the first truncation pass; escalation
/// keeps fewer on later passes.
const KEEP_RECENT_TOOL: usize = 4;
/// On escalation, cap an individual (even recent) tool body to this many chars — handles the case
/// where ONE giant tool result (e.g. a glossary flood) is the culprit, not the accumulation.
const GIANT_TOOL_CAP_CHARS: usize = 4000;
/// Max reactive truncation retries before giving up and propagating the error (case `errored`, no
/// worse than today).
const MAX_CONTEXT_RETRIES: usize = 3;
/// Marker prefix for an elided tool body, so re-truncation skips already-stubbed messages.
const ELIDED_PREFIX: &str = "[older tool output elided";

/// True when `err` is a context-window rejection (input too large) — the ONLY error that truncation
/// can fix. Matches the phrasings real providers emit (case-insensitive). Deliberately narrow: a
/// rate-limit / network / other 5xx must NOT match (truncating wouldn't help; it should propagate).
/// Whether a request failed because it did not fit the model's context — the one failure that
/// trimming and retrying can fix.
///
/// The markers are endpoint wordings, not a search for the word "context": a chatty 500 that
/// happens to mention one would otherwise burn the trim rounds before the real error propagates.
/// The first five are the OpenAI-style phrasings; the last two are the endpoints we actually run,
/// and until they were added trim-and-retry never fired on either of them — every overflow became
/// a dropped case instead (39 in one 4B run, 9 in the 35B baseline).
///
/// Both markers for the local reader are needed because it rejects an overflow in TWO places, with
/// different wording: `predict stream returned an error … Context size has been exceeded` when
/// generation runs out of room, and `predict request returned 400 … exceeds the available context
/// size` when the prompt is already too big on arrival. Only the second carries an error code.
///
/// Where a code exists it is the marker, not the prose beside it — the prose is the endpoint's to
/// reword and we would not notice. `exceed_context_size` is matched bare rather than as
/// `"type":"exceed_context_size"` so a change in JSON spacing cannot slip past it; a snake_case
/// error code cannot occur in a sentence by accident.
fn is_context_overflow(err: &anyhow::Error) -> bool {
    let s = format!("{err:#}").to_lowercase();
    [
        "maximum context length",
        "context_length_exceeded",
        "reduce the length",
        "prompt is too long",
        "too many tokens",
        "context size has been exceeded",
        "exceed_context_size",
        r#""code":"context_limit""#,
    ]
    .iter()
    .any(|m| s.contains(m))
}

/// Middle-out shrink pass number `round` (0-based, escalating). Preserves message COUNT and the
/// assistant-tool_call ↔ tool-result pairing (only `content` is rewritten), so the request stays
/// valid for providers that require every `tool_call_id` to have a response. Head (system is a
/// separate arg; the first user question) is never touched. Returns `true` if it shrank anything this
/// pass — `false` means nothing left to prune, so the caller should give up.
/// - round 0: stub the OLDEST tool bodies, keep the last `KEEP_RECENT_TOOL` full.
/// - round 1: keep only the last 2 full, AND cap any oversized recent body (the one-giant case).
/// - round ≥2: stub every tool body.
fn middle_out_truncate(messages: &mut [Value], round: usize) -> bool {
    let tool_idx: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("role").and_then(Value::as_str) == Some("tool"))
        .map(|(i, _)| i)
        .collect();
    if tool_idx.is_empty() {
        return false;
    }
    let keep = match round {
        0 => KEEP_RECENT_TOOL,
        1 => 2,
        _ => 0,
    };
    let cap_recent = round >= 1;
    let n = tool_idx.len();
    let mut changed = false;
    for (rank, &i) in tool_idx.iter().enumerate() {
        let content = messages[i]
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if content.starts_with(ELIDED_PREFIX) {
            continue; // already stubbed on an earlier pass
        }
        let is_recent = rank >= n.saturating_sub(keep);
        if !is_recent {
            if content.len() > 80 {
                messages[i]["content"] =
                    json!(format!("{ELIDED_PREFIX}: {} chars]", content.len()));
                changed = true;
            }
        } else if cap_recent && content.chars().count() > GIANT_TOOL_CAP_CHARS {
            let head: String = content.chars().take(GIANT_TOOL_CAP_CHARS).collect();
            messages[i]["content"] = json!(format!(
                "{head}\n[truncated: {} chars total]",
                content.len()
            ));
            changed = true;
        }
    }
    changed
}

/// [`resilient_call`] wrapped in reactive middle-out truncation. On a context-overflow error it
/// shrinks `messages` in place (escalating) and retries, up to [`MAX_CONTEXT_RETRIES`]; any other
/// error, or an exhausted/unprunable transcript, propagates unchanged (case `errored`, as before).
fn call_with_context_retry(
    transport: &dyn ChatTransport,
    ep: &Endpoint,
    system: Option<&str>,
    messages: &mut Vec<Value>,
    tools: Option<&Value>,
    temperature: Option<f64>,
) -> anyhow::Result<TurnReply> {
    let mut round = 0;
    loop {
        match resilient_call(transport, ep, system, messages, tools, temperature) {
            Ok(reply) => return Ok(reply),
            Err(e) => {
                if is_context_overflow(&e) {
                    if std::env::var("KB_EVAL_DEBUG_TRUNC").is_ok() {
                        let chars: usize = messages
                            .iter()
                            .map(|m| {
                                m.get("content")
                                    .and_then(Value::as_str)
                                    .map(str::len)
                                    .unwrap_or(0)
                                    + m.get("reasoning_content")
                                        .and_then(Value::as_str)
                                        .map(str::len)
                                        .unwrap_or(0)
                            })
                            .sum();
                        let tools = messages
                            .iter()
                            .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                            .count();
                        eprintln!(
                            "[TRUNC] round={round} msgs={} tool_msgs={tools} content_chars={chars} (~tok {})",
                            messages.len(),
                            chars / 3
                        );
                    }
                    // 1) Escalating middle-out: stub old/oversized tool bodies in place.
                    if round < MAX_CONTEXT_RETRIES && middle_out_truncate(messages, round) {
                        round += 1;
                        continue;
                    }
                    // 2) Convergence fallback: drop the OLDEST complete round entirely. Repeats on
                    //    continued overflow until only the leading question + most-recent round
                    //    remain, so a transcript that stubbing alone can't shrink (many rounds of
                    //    assistant narration + tool calls) still converges instead of erroring.
                    if drop_oldest_round(messages) {
                        continue;
                    }
                }
                return Err(e);
            }
        }
    }
}

/// Convergence fallback for context overflow that stubbing tool bodies (see [`middle_out_truncate`])
/// cannot fix: remove the OLDEST complete round — the earliest assistant turn that made tool calls,
/// through to just before the next such turn (i.e. that turn plus the tool results answering it) —
/// while preserving the leading user question and the MOST RECENT round, and keeping the
/// assistant↔tool_call pairing valid. Returns `false` when fewer than two tool-calling rounds remain
/// (nothing safe left to drop), so the caller then propagates the error.
fn drop_oldest_round(messages: &mut Vec<Value>) -> bool {
    let is_asst_call = |m: &Value| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && m.get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| !a.is_empty())
                .unwrap_or(false)
    };
    let calls: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| is_asst_call(m))
        .map(|(i, _)| i)
        .collect();
    if calls.len() < 2 {
        return false; // keep the most-recent round intact
    }
    messages.drain(calls[0]..calls[1]); // oldest assistant-call turn + its tool results
    true
}

/// Unproductive-streak threshold: this many consecutive REAL (non-deduped) tool calls in a row
/// that each surface zero new identifiers trips the steer. Aliases the single source of truth in
/// core (`ReaderSignals::STREAK_K`) so the eval loop and the MCP server can never drift on the
/// number. `pub(crate)` so callers outside this module (e.g. `build::extract`'s regression test and
/// `openai.rs`'s re-export) can size their fixtures off the real threshold.
pub(crate) const UNPRODUCTIVE_STREAK_K: usize =
    glossa::tools::retrieval_progress::ReaderSignals::STREAK_K;

/// Drive a tool-calling chat to a final textual answer, generic over any `ChatTransport`.
///
/// `transport.call(ep, system, &messages, tools, temperature)` returns the normalized
/// `TurnReply`. When it carries `tool_calls`, each is dispatched through `exec(name, args)` and
/// the result fed back via `transport.push_tool_results`, then the model is queried again — up to
/// `max_rounds`. The first reply with no tool calls yields `reply.text` — UNLESS `user_sim` is
/// `Some`, in which case that text-only turn is first shown to a patient simulated-user gate (see
/// [`crate::backend::user_sim`]): a mere restated-question / thinking-out-loud turn is deflected
/// back into the loop as a `role:"user"` message and the loop continues, while a substantive answer
/// (or a gate error — fail-open) is returned. `None` reproduces the pre-gate behavior exactly.
///
/// Two independent stuck detectors sit on top of `exec` (ported verbatim from the old inline
/// loop, now operating on the neutral `ToolCall` shape instead of raw `Value` pointers):
/// - **Identical-repeat dedup**: the previous (tool, args) actually executed. When the model
///   re-issues the SAME call, it isn't re-run (identical result) — `on_repeat` (the next-best-action)
///   fires instead. This takes priority and doesn't touch the streak below (a dedup hit didn't
///   execute, so it can't be "unproductive").
/// - **Unproductive streak**: the model issues many DIFFERENT calls (varied tool/args — so they all
///   really execute) that each surface no NEW identifier — a search-flood that never progresses.
///   `exec` returns `(body, ids)`; `ids` are what a session-aware MCP server would track per call
///   (search hit locations, a read's path, …). Any id not already in `seen` resets the streak;
///   otherwise it grows. At `UNPRODUCTIVE_STREAK_K` the fed-back tool content becomes the steer
///   (`glossa_tools::unproductive_steer`) instead of the (already-seen) body, and the counter resets
///   so it fires once per streak, not on every call past the threshold.
///
/// Temperature: resolved ONCE at the top of the loop via [`Endpoint::resolve_temperature`]
/// (`KB_EVAL_TEMP` env override > `ep.temperature` > `None`) and passed to every `transport.call`.
/// `None` means the request OMITS `temperature` so the provider/model uses its own default — there
/// is no hardcoded fallback. `KB_EVAL_TEMP` is preserved as the override, so build/distil (which
/// set it before the worker pool starts) keep steering the reader's sampling exactly as before.
/// The `ChatTransport::call` signature takes `temperature` as an explicit argument rather than
/// reading the env itself, so the resolution happens at the call site — here, not in a transport.
#[allow(clippy::too_many_arguments)]
pub fn run_agent_loop(
    transport: &dyn ChatTransport,
    ep: &Endpoint,
    system: Option<&str>,
    messages: Vec<Value>,
    tools: Option<&Value>,
    exec: impl FnMut(&str, &Value) -> (String, Vec<String>),
    on_repeat: impl Fn(&str, &Value) -> String,
    max_rounds: usize,
    user_sim: Option<&dyn DialogueGate>,
    require_retrieval: bool,
) -> anyhow::Result<String> {
    // Back-compat: every existing caller drives the loop with NO capture sink, which is
    // byte-identical to the pre-capture loop. Only the eval `--capture` path calls
    // `run_agent_loop_capturing` directly with a `Some` sink.
    run_agent_loop_capturing(
        transport,
        ep,
        system,
        messages,
        tools,
        exec,
        on_repeat,
        max_rounds,
        user_sim,
        require_retrieval,
        None,
    )
}

/// Capture-aware variant of [`run_agent_loop`]: identical behavior, plus it records the finished
/// trajectory into `capture` when that sink is `Some`. See [`CapturedEpisode`]. With `capture:
/// None` this is exactly [`run_agent_loop`] (which is the thin `None` wrapper over it).
#[allow(clippy::too_many_arguments)]
pub fn run_agent_loop_capturing(
    transport: &dyn ChatTransport,
    ep: &Endpoint,
    system: Option<&str>,
    mut messages: Vec<Value>,
    tools: Option<&Value>,
    mut exec: impl FnMut(&str, &Value) -> (String, Vec<String>),
    on_repeat: impl Fn(&str, &Value) -> String,
    max_rounds: usize,
    user_sim: Option<&dyn DialogueGate>,
    require_retrieval: bool,
    mut capture: Option<&mut CapturedEpisode>,
) -> anyhow::Result<String> {
    // This call is the start of a fresh CONVERSATION (one reason seed / one build doc / one eval
    // case / …), possibly on a dedicated worker thread under `kbx --jobs N`: reset THIS thread's
    // conversation-prefix tracker so the self-computed cache estimate (see
    // `backend::openai::usage_split_with_prefix`/`PREV_PROMPT_TOKENS`) never carries the PREVIOUS
    // conversation's tail `prompt_tokens` into this one's first request. Both entry points funnel
    // here (`OpenAiBackend::answer` drives this loop directly; the closure-based
    // `openai::run_agent_loop` shim delegates to it), so this one reset covers every caller.
    crate::backend::accounting::reset_conversation_prefix();

    let temperature: Option<f64> = ep.resolve_temperature();

    // The original question, for the optional simulated-user gate (see the `user_sim` handling
    // below). Captured ONCE from the first `role:"user"` message in the seed transcript — both
    // entry points seed `[system, user]`, so this is the reader's question. Empty when there is no
    // user message (e.g. the shim's own unit tests, which never configure a gate anyway).
    let question: String = messages
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|m| m.get("content").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();

    // Stuck-detection substrate: the previous (tool, args) actually executed. When the model
    // re-issues the SAME call, we don't re-run it (identical result) — we hand off to `on_repeat`,
    // the next-best-action. Default callers pass `repeat_nudge`; the reader path passes a fan-out.
    let mut last_key: Option<String> = None;
    // Novelty tracking for the unproductive-streak detector (see the doc comment above).
    let mut seen: HashSet<String> = HashSet::new();
    let mut unproductive: usize = 0;
    // Bounded retries for an empty no-tool turn (see the empty-answer guard in the loop): a stalled
    // endpoint/model that keeps returning blank text must not spin the whole `max_rounds` budget.
    const MAX_EMPTY_RETRIES: usize = 2;
    let mut empty_retries = 0usize;
    // Whether the `user_sim` gate has deflected at least once this conversation. Only THEN is there a
    // real assistant↔user_sim dialogue worth handing the judge (a gate that accepts the first text
    // turn just yields the final answer, which the judge already sees). See the `user_sim` arms below.
    let mut sim_deflected = false;
    // user_sim degenerate-loop guard: when the reader emits the SAME text-only answer on
    // consecutive deflected turns, the dialogue is making no progress (e.g. the reader repeats
    // a "no information found" reply while the sim keeps re-asking). Stop deflecting after MAX_SIM_REPEAT
    // identical repeats instead of grinding out the whole `max_rounds` budget. `sim_last_answer`
    // holds the whitespace/case-normalized previous text-only answer; `sim_repeat` counts how many
    // times in a row it has recurred. eval-only (there is no user_sim gate in prod).
    const MAX_SIM_REPEAT: usize = 2;
    let mut sim_last_answer: Option<String> = None;
    let mut sim_repeat: usize = 0;
    // No-tool answer guard (eval reader only, gated by `require_retrieval`): the reader sometimes
    // answers straight from memory with no tool call — ungrounded, bypassing retrieval and verify.
    // Blind-resample such a first answer (a bare `continue` re-issues the SAME messages; with no
    // `seed` sent the server draws a fresh sample at temp>0, a chance to retrieve this time), up to
    // a budget, then accept. Armed only until the first tool call and bounded by the counter, so a
    // multi-turn user_sim dialogue cannot re-spend the budget. Budget default 2, env-overridable.
    // Cap the resample budget at `max_rounds - 1` so at least one round remains for the
    // fall-through accept path: otherwise resamples consume every round and the answer takes the
    // trailing "give up" nudge instead of a clean accept.
    let max_notool: usize = std::env::var("KB_EVAL_MAX_NOTOOL_RESAMPLE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(max_rounds.saturating_sub(1));
    let mut tools_called_ever = false;
    let mut no_tool_gate_fired = false;
    let mut no_tool_resamples = 0usize;

    for _ in 0..max_rounds {
        let reply: TurnReply =
            call_with_context_retry(transport, ep, system, &mut messages, tools, temperature)?;
        if reply.tool_calls.is_empty() {
            let text = reply.text.clone().unwrap_or_default();
            // An empty no-tool turn is never a valid final answer: resample already tried to
            // regenerate it, and accepting it silently ships a blank answer (the mute-reader
            // failure). Nudge for a real answer and continue, bounded by MAX_EMPTY_RETRIES so a
            // stalled endpoint/model can't burn the whole round budget. Applies with or without a
            // user_sim gate; once the budget is spent, fall through and accept the turn as before.
            if text.trim().is_empty() && empty_retries < MAX_EMPTY_RETRIES {
                empty_retries += 1;
                transport.push_assistant_turn(&mut messages, &reply);
                messages.push(json!({
                    "role": "user",
                    "content": "Your reply was empty. Give your final answer now as plain text, or call a tool if you still need to look something up."
                }));
                continue;
            }
            // From-memory guard: a substantive answer with no tool call anywhere in the
            // conversation is ungrounded. Mark it (observability, even at budget 0), then
            // blind-resample up to the budget — a bare `continue` re-issues the SAME messages, so
            // the server draws a fresh sample at temp>0, a chance to retrieve this time. Once the
            // budget is spent, fall through and accept the answer exactly as before.
            if require_retrieval && !tools_called_ever && !text.trim().is_empty() {
                if !no_tool_gate_fired {
                    no_tool_gate_fired = true;
                    crate::backend::dialogue::mark_no_tool_gate_fired();
                }
                if no_tool_resamples < max_notool {
                    no_tool_resamples += 1;
                    continue;
                }
                // budget spent -> fall through to the acceptance logic below.
            }
            match user_sim {
                // No gate configured -> today's behavior EXACTLY: the first text-only turn is the
                // final answer.
                None => {
                    record_episode(&mut capture, system, tools, &messages, &text);
                    return Ok(text);
                }
                Some(gate) => match gate.judge(&question, &messages, &text) {
                    // Substantive answer (or the gate failed open) -> accept and return it. If a
                    // dialogue actually happened (>=1 deflection), record this final assistant turn so
                    // the judge can see the answer the reader gave BEFORE any closing pleasantry.
                    Ok(None) => {
                        if sim_deflected {
                            crate::backend::dialogue::push_reader_dialogue_turn("assistant", &text);
                        }
                        record_episode(&mut capture, system, tools, &messages, &text);
                        return Ok(text);
                    }
                    // The assistant only kept asking: echo its turn, append the in-character user
                    // deflection as a `role:"user"` message, and continue. Each deflection consumes
                    // a round, so this is naturally capped by `max_rounds`. Record BOTH text turns
                    // (assistant + user_sim) into the dialogue the judge will later see.
                    Ok(Some(deflection)) => {
                        // No-progress guard: normalize this text-only answer and compare to the
                        // previous one. Repeating the same answer while the sim keeps deflecting is a
                        // stuck dialogue — after MAX_SIM_REPEAT identical repeats, accept the answer
                        // and stop instead of grinding out the whole `max_rounds` budget.
                        let norm: String = text
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ")
                            .to_lowercase();
                        if sim_last_answer.as_deref() == Some(norm.as_str()) {
                            sim_repeat += 1;
                        } else {
                            sim_repeat = 0;
                            sim_last_answer = Some(norm);
                        }
                        if sim_repeat >= MAX_SIM_REPEAT {
                            if sim_deflected {
                                crate::backend::dialogue::push_reader_dialogue_turn(
                                    "assistant",
                                    &text,
                                );
                            }
                            record_episode(&mut capture, system, tools, &messages, &text);
                            return Ok(text);
                        }
                        crate::backend::dialogue::push_reader_dialogue_turn("assistant", &text);
                        crate::backend::dialogue::push_reader_dialogue_turn("user", &deflection);
                        sim_deflected = true;
                        transport.push_assistant_turn(&mut messages, &reply);
                        messages.push(json!({ "role": "user", "content": deflection }));
                        continue;
                    }
                    // Fail-open on a gate error: return the text rather than hang the run.
                    Err(_) => {
                        if sim_deflected {
                            crate::backend::dialogue::push_reader_dialogue_turn("assistant", &text);
                        }
                        record_episode(&mut capture, system, tools, &messages, &text);
                        return Ok(text);
                    }
                },
            }
        }
        // A tool call arrived. If the no-tool guard had fired before any retrieval, this resample
        // rescued the case from a from-memory answer. Either way, disarm the guard for the rest of
        // the conversation.
        if no_tool_gate_fired && !tools_called_ever {
            crate::backend::dialogue::mark_no_tool_rescued();
            // Attribute to the resample only when one actually ran; a tool call reached after a
            // `user_sim` deflection (no resample) grounds the case but is not a resample rescue.
            if no_tool_resamples > 0 {
                crate::backend::dialogue::mark_no_tool_resample_rescued();
            }
        }
        tools_called_ever = true;

        // Echo the assistant turn that requested the tools (mirrors the old `messages.push(msg.clone())`).
        transport.push_assistant_turn(&mut messages, &reply);

        let mut results: Vec<(String, String)> = Vec::with_capacity(reply.tool_calls.len());
        for call in &reply.tool_calls {
            if call.args_malformed {
                // Dispatch is deliberately unchanged — refusing the call is a behaviour change with
                // its own effect on eval numbers. But it must not stay invisible: `{}` args from a
                // truncated payload read exactly like a model that chose to call with no arguments,
                // and a repeat of one is then hidden by the (name, args) dedup below.
                eprintln!(
                    "[agent] tool `{}` was called with UNUSABLE arguments (unparseable or truncated; \
                     finish_reason={:?}) — dispatching with empty args; this is NOT a model that \
                     chose to call with no arguments",
                    call.name, reply.finish_reason
                );
            }
            let key = format!(
                "{}\u{1}{}",
                call.name,
                serde_json::to_string(&call.args).unwrap_or_default()
            );
            let result = if last_key.as_deref() == Some(key.as_str()) {
                on_repeat(&call.name, &call.args)
            } else {
                let (body, ids) = exec(&call.name, &call.args);
                last_key = Some(key);
                // Insert EVERY id (not `any`, which would short-circuit and leave later ids
                // unseen, corrupting novelty detection on subsequent calls).
                let mut has_new = false;
                for i in ids {
                    if seen.insert(i) {
                        has_new = true;
                    }
                }
                if has_new {
                    unproductive = 0;
                    body
                } else {
                    unproductive += 1;
                    if unproductive >= UNPRODUCTIVE_STREAK_K {
                        unproductive = 0;
                        crate::backend::glossa_tools::unproductive_steer(&call.name)
                    } else {
                        body
                    }
                }
            };
            results.push((call.id.clone(), result));
        }
        transport.push_tool_results(&mut messages, &results);
    }
    // Out of rounds: nudge for a final answer (the model often keeps requesting tools otherwise)
    // and take whatever text it gives.
    //
    // The nudge does NOT restate the output contract. It used to demand "a single line beginning
    // with `ANSWER:`", which contradicted both prompts it is shared by: a workspace prompt that
    // asks for the answer and nothing else (no marker at all), and the built-in hotpot prompt that
    // asks for a shortest exact span. Re-specifying the form here meant the out-of-rounds path
    // answered in a shape neither prompt asked for. Pointing back at the instructions keeps one
    // contract per arm, and `parse_answer` accepts the marker as a convention either way.
    messages.push(json!({
        "role": "user",
        "content": "Stop searching. Reply with your final answer only — no step labels, no commentary — in the form your instructions asked for."
    }));
    let reply = call_with_context_retry(transport, ep, system, &mut messages, tools, temperature)?;
    let text = reply.text.unwrap_or_default();
    if sim_deflected {
        crate::backend::dialogue::push_reader_dialogue_turn("assistant", &text);
    }
    record_episode(&mut capture, system, tools, &messages, &text);
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::accounting::reset_conversation_prefix;
    use crate::backend::dialogue::{take_no_tool_stats, NoToolStats};
    use crate::backend::transport::ToolCall;

    /// Serializes the no-tool-guard tests that read or mutate the process-global
    /// `KB_EVAL_MAX_NOTOOL_RESAMPLE`, so a setter's set→remove window can't race a reader that
    /// depends on the default. Held for the whole test body.
    static NOTOOL_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use std::cell::RefCell;
    use std::collections::VecDeque;

    /// Default `on_repeat` for tests that don't exercise NBA: a static nudge.
    fn nudge(name: &str, _args: &Value) -> String {
        format!("(dup {name}) you already called this — try a different tool or change the query")
    }

    fn test_endpoint() -> Endpoint {
        Endpoint {
            endpoint: String::new(),
            model: String::new(),
            api_key: String::new(),
            api_key_env: String::new(),
            timeout_secs: 30,
            api: crate::lab::ApiKind::default(),
            temperature: None,
            rate_limit: None,
            fallback: Vec::new(),
            function_name: None,
            feedback_score_metric: None,
            feedback_bool_metric: None,
            headers: std::collections::BTreeMap::new(),
        }
    }

    /// A scripted `ChatTransport`: replies are consumed in order, one per `call`. Records the
    /// transcript `call` saw at each round (a snapshot of `messages`) so tests can assert on fed-
    /// back tool content exactly like the old closure-based tests inspected `msgs` directly.
    /// `push_assistant_turn`/`push_tool_results` mirror `OpenAiTransport`'s shapes (the loop's
    /// dedup/streak logic is transport-agnostic, but the message shapes asserted on below are the
    /// OpenAI ones the old tests checked).
    struct MockTransport {
        replies: RefCell<VecDeque<TurnReply>>,
        calls: RefCell<Vec<Vec<Value>>>,
    }

    impl MockTransport {
        fn new(replies: Vec<TurnReply>) -> Self {
            Self {
                replies: RefCell::new(replies.into_iter().collect()),
                calls: RefCell::new(Vec::new()),
            }
        }
    }

    impl ChatTransport for MockTransport {
        fn tools_schema(&self, _ctx: &glossa::tools::registry::ToolContext) -> Value {
            json!([])
        }

        fn call(
            &self,
            _ep: &Endpoint,
            _system: Option<&str>,
            messages: &[Value],
            _tools: Option<&Value>,
            _temperature: Option<f64>,
        ) -> anyhow::Result<TurnReply> {
            self.calls.borrow_mut().push(messages.to_vec());
            self.replies
                .borrow_mut()
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("MockTransport: scripted replies exhausted"))
        }

        fn push_assistant_turn(&self, messages: &mut Vec<Value>, reply: &TurnReply) {
            messages.push(reply.raw.clone());
        }

        fn push_tool_results(&self, messages: &mut Vec<Value>, results: &[(String, String)]) {
            for (id, body) in results {
                messages.push(json!({ "role": "tool", "tool_call_id": id, "content": body }));
            }
        }
    }

    fn reply_text(s: &str) -> TurnReply {
        TurnReply {
            text: Some(s.to_string()),
            tool_calls: vec![],
            finish_reason: Some("stop".to_string()),
            raw: json!({ "role": "assistant", "content": s }),
        }
    }

    fn reply_tool_call(id: &str, name: &str, args: Value) -> TurnReply {
        TurnReply {
            text: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                args,
                args_malformed: false,
            }],
            finish_reason: Some("tool_calls".to_string()),
            raw: json!({ "role": "assistant", "content": null }),
        }
    }

    /// Like `reply_tool_call`, but also carries `text` — mirrors the old mocked `chat` closures
    /// that returned a message with BOTH a `content` string AND `tool_calls` on every turn (some
    /// real models do this too); the loop must still dispatch the tool_calls and only surface
    /// `text` on the round where it terminates (an empty-tool_calls reply, or the trailing
    /// max-rounds "give up" call, which reads `reply.text` unconditionally).
    fn reply_tool_call_with_text(id: &str, name: &str, args: Value, text: &str) -> TurnReply {
        TurnReply {
            text: Some(text.to_string()),
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                args,
                args_malformed: false,
            }],
            finish_reason: Some("tool_calls".to_string()),
            raw: json!({ "role": "assistant", "content": text }),
        }
    }

    #[test]
    fn loop_returns_direct_answer_when_no_tool_calls() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![reply_text("ANSWER: Bob")]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            4,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: Bob");
    }

    /// An empty no-tool turn must not be accepted as the final answer: it is nudged and the loop
    /// continues, but only up to MAX_EMPTY_RETRIES so a stalled model can't spin forever.
    ///
    /// Call-count note: an empty/no-tool reply is ALSO degenerate to `resample.rs`'s own
    /// `call_with_resample` (see `is_degenerate`), which already retries it internally — up to
    /// `GEN_LOOP_RETRIES` (2) extra attempts — BEFORE `call_with_context_retry` ever returns to
    /// this loop's empty-guard. So one OUTER round that stays empty end-to-end costs 3 raw
    /// `transport.call` invocations (1 initial + 2 inner resamples), not 1. The first scenario
    /// below relies on exactly that: its 2 blank replies are absorbed by the INNER resample within
    /// round 1, so "REAL ANSWER" (the 3rd reply) is what round 1 returns — the outer nudge/continue
    /// path is never even exercised there. The second scenario exercises the outer nudge path
    /// itself, so it needs enough replies to fill 3 full inner-resample rounds.
    #[test]
    fn empty_no_tool_turn_is_nudged_not_accepted_until_budget() {
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // Two empty turns are absorbed by resample.rs's own inner degenerate-resample within a
        // SINGLE outer round (see the call-count note above), so the outer empty-guard never fires
        // here — round 1 already returns "REAL ANSWER" once the inner resample budget lands on it.
        let transport = MockTransport::new(vec![
            reply_text(""),
            reply_text("  "),
            reply_text("REAL ANSWER"),
        ]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            exec,
            nudge,
            6,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "REAL ANSWER");
        assert_eq!(
            transport.calls.borrow().len(),
            3,
            "both blanks absorbed by the inner resample within round 1; 3rd reply accepted"
        );

        // A persistently-empty reader is bounded: after MAX_EMPTY_RETRIES the blank is accepted
        // rather than spinning the whole round budget. With MAX_EMPTY_RETRIES=2, that's 2 OUTER
        // rounds nudged + 1 OUTER round accepted = 3 outer rounds; each outer round that stays
        // empty throughout costs 3 raw transport calls (see the call-count note above), so a
        // persistently-empty transport needs 3*3=9 scripted replies to reach the accept path
        // without exhausting its script.
        let transport2 = MockTransport::new(vec![reply_text(""); 9]);
        let out2 = run_agent_loop(
            &transport2,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            |_: &str, _: &Value| (String::new(), Vec::new()),
            nudge,
            10,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out2, "");
        assert_eq!(
            transport2.calls.borrow().len(),
            9,
            "3 outer rounds (2 nudged + 1 accepted) x 3 inner transport calls/round = 9 calls"
        );
    }

    #[test]
    fn loop_dispatches_tool_then_answers() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![
            reply_tool_call("call_1", "search", json!({"query": "corliss"})),
            reply_text("ANSWER: Chief of Protocol"),
        ]);
        let seen = RefCell::new(Vec::<(String, String)>::new());
        let exec = |name: &str, args: &Value| {
            seen.borrow_mut().push((
                name.to_string(),
                args["query"].as_str().unwrap_or("").to_string(),
            ));
            (
                "Meet_Corliss_Archer.md:p.1: ...  [9.0]".to_string(),
                vec!["Meet_Corliss_Archer.md:p.1".to_string()],
            )
        };
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            exec,
            nudge,
            4,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: Chief of Protocol");
        assert_eq!(
            seen.borrow().as_slice(),
            &[("search".to_string(), "corliss".to_string())]
        );
        // By the second call, the tool result from round 1 must be in the transcript.
        let second_call_msgs = &transport.calls.borrow()[1];
        let has_tool = second_call_msgs
            .iter()
            .any(|m| m["role"] == "tool" && m["tool_call_id"] == "call_1");
        assert!(has_tool, "tool result not fed back: {second_call_msgs:?}");
    }

    #[test]
    fn loop_dedupes_consecutive_identical_tool_calls() {
        // The model thrashes: same tool, same args, every round. The loop must execute it once,
        // then feed back a nudge (not another live result) so the model is pushed to switch.
        let ep = test_endpoint();
        // 5 rounds inside the loop (max_rounds=5) + 1 trailing "give up" call = 6 scripted replies.
        // Every reply carries BOTH `content:"looping"` and a tool_call (mirrors the old mocked
        // `chat` closure, which always returned both), so the loop dispatches tool_calls on every
        // round and the trailing "give up" call's `text` ("looping") is what's finally returned.
        let replies: Vec<TurnReply> = (0..6)
            .map(|_| reply_tool_call_with_text("c", "glossary", json!({"name": "X"}), "looping"))
            .collect();
        let transport = MockTransport::new(replies);
        let execs = RefCell::new(0usize);
        let exec = |_: &str, _: &Value| {
            *execs.borrow_mut() += 1;
            ("hit".to_string(), vec!["hit-id".to_string()])
        };
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            5,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "looping");
        assert_eq!(
            *execs.borrow(),
            1,
            "identical consecutive calls must execute only once"
        );
        // From the 3rd call onward, the most recent tool result in the transcript must be a dedup
        // nudge (round 1 executes live; round 2's identical call is deduped and its nudge lands in
        // the transcript for round 3's call onward).
        for (i, msgs) in transport.calls.borrow().iter().enumerate() {
            if i < 2 {
                continue;
            }
            let last_tool = msgs.iter().rev().find(|m| m["role"] == "tool");
            let c = last_tool.and_then(|m| m["content"].as_str()).unwrap_or("");
            let lc = c.to_lowercase();
            assert!(
                lc.contains("different tool") || lc.contains("already"),
                "call {i} expected a dedup nudge, got: {c:?}"
            );
        }
    }

    #[test]
    fn loop_reexecutes_when_args_differ() {
        // A different tool OR different args is NOT a dedup — it must run.
        let ep = test_endpoint();
        // 4 rounds (max_rounds=4) + 1 trailing "give up" call = 5 scripted replies, alternating
        // tool name so no two consecutive calls share a dedup key.
        let replies: Vec<TurnReply> = (0..5)
            .map(|i| {
                let name = if i % 2 == 0 { "A" } else { "B" };
                reply_tool_call("c", name, json!({"name": "X"}))
            })
            .collect();
        let transport = MockTransport::new(replies);
        let execs = RefCell::new(0usize);
        // Novelty tracking isn't under test here; empty ids keep it a no-op for the streak detector.
        let exec = |_: &str, _: &Value| {
            *execs.borrow_mut() += 1;
            ("hit".to_string(), Vec::new())
        };
        let _ = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            4,
            None,
            false,
        )
        .unwrap();
        assert_eq!(*execs.borrow(), 4, "alternating tools must each execute");
    }

    #[test]
    fn loop_stops_at_max_rounds() {
        // chat always asks for a tool; loop must terminate (max_rounds + 1 final call) not hang.
        let ep = test_endpoint();
        // 3 rounds (max_rounds=3) + 1 trailing "give up" call = 4 scripted replies, each carrying
        // BOTH `content:"giving up"` and a tool_call (mirrors the old mocked `chat` closure).
        let replies: Vec<TurnReply> = (0..4)
            .map(|_| reply_tool_call_with_text("c", "search", json!({"query": "x"}), "giving up"))
            .collect();
        let transport = MockTransport::new(replies);
        let exec = |_: &str, _: &Value| ("hit".to_string(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            3,
            None,
            false,
        )
        .unwrap();
        // The trailing "give up" call's reply.text is what's returned regardless of it also
        // carrying tool_calls (the loop reads `text` unconditionally on the final call).
        assert_eq!(out, "giving up");
        assert_eq!(transport.calls.borrow().len(), 4); // 3 rounds + 1 final
    }

    #[test]
    fn loop_unproductive_streak_feeds_steer_after_k_plus_one_calls() {
        // K+1 tool calls with VARIED args (so none of them dedup — each really executes), but exec
        // keeps surfacing the SAME already-seen id: an over-search spiral (many different probes,
        // nothing new). By the (K+1)th call, the fed-back tool content must be the steer.
        let ep = test_endpoint();
        let mut replies: Vec<TurnReply> = (0..UNPRODUCTIVE_STREAK_K + 1)
            .map(|i| {
                reply_tool_call(
                    &format!("c{i}"),
                    "search",
                    json!({"query": format!("query-{i}")}),
                )
            })
            .collect();
        replies.push(reply_text("ANSWER: done"));
        let transport = MockTransport::new(replies);
        let execs = RefCell::new(0usize);
        let exec = |_: &str, _: &Value| {
            *execs.borrow_mut() += 1;
            // Always the same id, regardless of the (varied) query -> never novel after the first.
            (
                "same old snippet".to_string(),
                vec!["doc.md:p.1".to_string()],
            )
        };
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            UNPRODUCTIVE_STREAK_K + 3,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: done");
        assert_eq!(
            *execs.borrow(),
            UNPRODUCTIVE_STREAK_K + 1,
            "each varied call must actually execute (not deduped)"
        );
        // The last call (the K+2th) must have seen the steer as the most recent tool result.
        let last_call_msgs = transport.calls.borrow().last().unwrap().clone();
        let last_tool = last_call_msgs.iter().rev().find(|m| m["role"] == "tool");
        let c = last_tool.and_then(|m| m["content"].as_str()).unwrap_or("");
        let lc = c.to_lowercase();
        assert!(
            lc.contains("no new information") && lc.contains("change approach"),
            "expected the unproductive-streak steer, got: {c:?}"
        );
    }

    // --- trajectory capture (fine-tuning dataset collection) ------------------------------------

    /// With a `Some(&mut CapturedEpisode)` sink, the loop records the COMPLETE trajectory: the seed
    /// user turn, the assistant tool-request turn, the tool result, and the final assistant answer
    /// turn (appended by the recorder), plus the advertised tools schema.
    #[test]
    fn capture_records_full_trajectory() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![
            reply_tool_call("call_1", "search", json!({"query": "n"})),
            reply_text("ANSWER: 4"),
        ]);
        let exec = |_: &str, _: &Value| ("body".to_string(), vec!["id-1".to_string()]);
        let tools = json!([{"type": "function", "function": {"name": "search"}}]);
        let mut episode = CapturedEpisode::default();
        let out = run_agent_loop_capturing(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"What is 2+2?"})],
            Some(&tools),
            exec,
            nudge,
            4,
            None,
            false,
            Some(&mut episode),
        )
        .unwrap();
        assert_eq!(out, "ANSWER: 4");
        assert_eq!(episode.tools, Some(tools));
        let roles: Vec<&str> = episode
            .messages
            .iter()
            .map(|m| m["role"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(roles, vec!["user", "assistant", "tool", "assistant"]);
        assert_eq!(episode.messages.last().unwrap()["content"], "ANSWER: 4");
    }

    /// `run_agent_loop` (the `None`-sink wrapper) still returns the answer and records nothing —
    /// the non-capturing path every existing caller uses.
    #[test]
    fn none_capture_wrapper_returns_answer() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![reply_text("ANSWER: 4")]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            exec,
            nudge,
            4,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: 4");
    }

    // --- simulated-user gate wiring -------------------------------------------------------------

    /// A deterministic `DialogueGate` (no network, no rand): each `judge` call pops the next
    /// scripted verdict, so a test can drive the loop's deflect/accept/error paths exactly. `Ok(Some
    /// (..))` = deflect (feed back a user reply), `Ok(None)` = accept, `Err(..)` = gate error.
    struct MockGate {
        verdicts: RefCell<VecDeque<anyhow::Result<Option<String>>>>,
        calls: RefCell<usize>,
    }

    impl MockGate {
        fn new(verdicts: Vec<anyhow::Result<Option<String>>>) -> Self {
            Self {
                verdicts: RefCell::new(verdicts.into_iter().collect()),
                calls: RefCell::new(0),
            }
        }
    }

    impl DialogueGate for MockGate {
        fn judge(
            &self,
            _question: &str,
            _messages: &[Value],
            _proposed: &str,
        ) -> anyhow::Result<Option<String>> {
            *self.calls.borrow_mut() += 1;
            self.verdicts.borrow_mut().pop_front().unwrap_or(Ok(None)) // exhausted -> accept, so a test can't hang the loop
        }
    }

    /// A non-answer text-only turn: the gate deflects once, the loop appends a `role:"user"` message
    /// and CONTINUES (a second `transport.call`), then the next turn is accepted.
    #[test]
    fn user_sim_deflects_non_answer_then_continues() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![
            reply_text("QUESTION: who is Bob?"), // restated question -> deflected
            reply_text("ANSWER: Bob Page"),      // real answer -> accepted
        ]);
        let gate = MockGate::new(vec![
            Ok(Some(
                "I don't know, that's what I was hoping you'd tell me.".to_string(),
            )),
            Ok(None),
        ]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"who is Bob?"})],
            None,
            exec,
            nudge,
            4,
            Some(&gate),
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: Bob Page");
        // The loop must have made a SECOND call (didn't return the first text-only turn early)...
        assert_eq!(
            transport.calls.borrow().len(),
            2,
            "gate deflection must re-enter the loop"
        );
        // ...and the deflection must be the last message the 2nd call saw, as a `role:"user"` turn.
        let second = &transport.calls.borrow()[1];
        let last_user = second.iter().rev().find(|m| m["role"] == "user");
        assert_eq!(
            last_user.and_then(|m| m["content"].as_str()),
            Some("I don't know, that's what I was hoping you'd tell me.")
        );
        assert_eq!(*gate.calls.borrow(), 2);
    }

    /// Degenerate dialogue: the reader repeats the SAME text-only answer while the gate keeps
    /// deflecting (the "no information found" <-> "how do I reach them?" loop that ran to max_rounds).
    /// The loop must detect the no-progress repetition and stop after MAX_SIM_REPEAT identical
    /// answers rather than grinding out the whole `max_rounds` budget.
    #[test]
    fn user_sim_stops_on_repeated_identical_answer() {
        let ep = test_endpoint();
        // 10 identical stuck answers available; the guard should consume only the first few.
        let transport =
            MockTransport::new(vec![
                reply_text("No information found in the knowledge base");
                10
            ]);
        // Gate always deflects (it never gets a substantive answer to accept).
        let gate = MockGate::new(
            std::iter::repeat_with(|| Ok(Some("how do I reach them, then?".to_string())))
                .take(10)
                .collect(),
        );
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"give me a solution"})],
            None,
            exec,
            nudge,
            8, // max_rounds high enough that only the repeat-guard can stop the loop early
            Some(&gate),
            false,
        )
        .unwrap();
        assert_eq!(out, "No information found in the knowledge base");
        assert_eq!(
            transport.calls.borrow().len(),
            3,
            "must stop after MAX_SIM_REPEAT identical answers, not grind to max_rounds"
        );
    }

    /// The gate signals DONE (`Ok(None)`) on the first text-only turn -> the loop returns that text,
    /// no extra round.
    #[test]
    fn user_sim_accepts_substantive_answer_immediately() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![reply_text("ANSWER: Chief of Protocol")]);
        let gate = MockGate::new(vec![Ok(None)]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            exec,
            nudge,
            4,
            Some(&gate),
            false,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: Chief of Protocol");
        assert_eq!(
            transport.calls.borrow().len(),
            1,
            "a DONE verdict must not re-enter the loop"
        );
        assert_eq!(*gate.calls.borrow(), 1);
    }

    /// `user_sim = None` -> non-regression: the first text-only turn is returned verbatim and the
    /// gate is never consulted (there is none).
    #[test]
    fn no_user_sim_returns_first_text_turn_unchanged() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![reply_text("QUESTION: who is Bob?")]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"who is Bob?"})],
            None,
            exec,
            nudge,
            4,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "QUESTION: who is Bob?");
        assert_eq!(transport.calls.borrow().len(), 1);
    }

    /// A gate error fails OPEN: the loop returns the assistant's text rather than hanging or erroring.
    #[test]
    fn user_sim_fails_open_on_gate_error() {
        let ep = test_endpoint();
        let transport = MockTransport::new(vec![reply_text("QUESTION: still thinking")]);
        let gate = MockGate::new(vec![Err(anyhow::anyhow!("sim endpoint down"))]);
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"q"})],
            None,
            exec,
            nudge,
            4,
            Some(&gate),
            false,
        )
        .unwrap();
        assert_eq!(out, "QUESTION: still thinking");
        assert_eq!(
            transport.calls.borrow().len(),
            1,
            "fail-open must not re-enter the loop"
        );
        assert_eq!(*gate.calls.borrow(), 1);
    }

    // ---- reactive middle-out truncation ----

    fn tool_msg(id: &str, body: &str) -> Value {
        json!({ "role": "tool", "tool_call_id": id, "content": body })
    }

    fn asst_call(id: &str) -> Value {
        json!({ "role": "assistant", "tool_calls": [{ "id": id, "type": "function" }] })
    }

    #[test]
    fn drop_oldest_round_removes_first_round_preserves_question_and_pairing() {
        let mut msgs = vec![
            json!({ "role": "user", "content": "the question" }),
            asst_call("a"),
            tool_msg("a", "result A"),
            asst_call("b"),
            tool_msg("b", "result B"),
            asst_call("c"),
            tool_msg("c", "result C"),
        ];
        // Drops the oldest round (assistant "a" + tool "a"); question + rounds b,c remain.
        assert!(drop_oldest_round(&mut msgs));
        assert_eq!(msgs.len(), 5);
        assert_eq!(
            msgs[0]["content"], "the question",
            "leading question preserved"
        );
        assert!(
            !msgs
                .iter()
                .any(|m| m.get("tool_call_id").and_then(Value::as_str) == Some("a")),
            "oldest round's tool result dropped with its assistant turn (pairing kept)"
        );
        // Repeats: drops round b.
        assert!(drop_oldest_round(&mut msgs));
        assert_eq!(msgs.len(), 3);
        // Only one tool-calling round (c) left → nothing safe to drop.
        assert!(!drop_oldest_round(&mut msgs));
        assert_eq!(msgs.len(), 3);
    }

    #[test]
    fn is_context_overflow_matches_real_rejections_only() {
        assert!(is_context_overflow(&anyhow::anyhow!(
            "chat endpoint returned 500: This model's maximum context length is 65536 tokens. \
             However, you requested 16384 output tokens and your prompt contains 49153 input tokens"
        )));
        assert!(is_context_overflow(&anyhow::anyhow!(
            "Error: context_length_exceeded"
        )));
        assert!(is_context_overflow(&anyhow::anyhow!(
            "prompt is too long: 200000 tokens"
        )));
        // Unrelated failures must NOT trigger truncation (it wouldn't help — they must propagate).
        assert!(!is_context_overflow(&anyhow::anyhow!(
            "429 Too Many Requests"
        )));
        assert!(!is_context_overflow(&anyhow::anyhow!(
            "connection reset by peer"
        )));
    }

    /// The five OpenAI-style phrasings above are the ones we never meet. These two strings are
    /// copied verbatim from `cases/*.json` of real runs, one per endpoint we actually serve — the
    /// matcher missed BOTH, so trim-and-retry never fired and every overflow became a dropped
    /// case: 39 of them in one 4B run, 9 still outstanding in the 35B baseline.
    #[test]
    fn is_context_overflow_matches_the_endpoints_we_actually_run() {
        // The local reader. Its wording is nested inside an engine error inside a 400 body.
        assert!(is_context_overflow(&anyhow::Error::msg(
            r#"chat endpoint returned 400 Bad Request: {"error":"Engine protocol predict stream returned an error: {\"code\":500,\"message\":\"Context size has been exceeded.\",\"type\":\"server_error\"}"}"#
        )));
        // The local reader again, rejecting on ARRIVAL rather than mid-generation — a different
        // error with different wording, which the first marker does not cover.
        assert!(is_context_overflow(&anyhow::Error::msg(
            r#"{"error":"Engine protocol predict request returned 400: {\"error\":{\"code\":400,\"message\":\"request (115516 tokens) exceeds the available context size (98304 tokens), try increasing it\",\"type\":\"exceed_context_size\"}"}"#
        )));
        // Our own server. Matched on the machine-readable code, never the prose beside it: the
        // message is theirs to reword and we would not notice.
        assert!(is_context_overflow(&anyhow::Error::msg(
            r#"chat endpoint returned 400 Bad Request: {"success":false,"data":null,"error":{"code":"context_limit","message":"The full request and output reserve exceed the configured model context","repairable":true,"retryable":false,"details":{"prompt_tokens":57547,"output_tokens":12288,"context_limit":65536,"prompt_budget":53248,"allowed_max_output":7989,"exact":true}}}"#
        )));
    }

    /// A chatty failure that merely says "context" must not enter the trim loop: trimming cannot
    /// fix it, and the loop would burn rounds before letting the real error propagate.
    #[test]
    fn the_word_context_alone_is_not_an_overflow() {
        assert!(!is_context_overflow(&anyhow::Error::msg(
            r#"chat endpoint returned 500: {"error":{"code":"internal","message":"failed to build request context for model"}}"#
        )));
        assert!(!is_context_overflow(&anyhow::anyhow!(
            "context deadline exceeded"
        )));
    }

    #[test]
    fn middle_out_stubs_oldest_keeps_recent_preserves_count() {
        let big = "Z".repeat(500);
        let mut msgs = vec![json!({ "role": "user", "content": "the question" })];
        for i in 0..8 {
            msgs.push(json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": format!("c{i}") }] }));
            msgs.push(tool_msg(&format!("c{i}"), &big));
        }
        let before = msgs.len();
        assert!(
            middle_out_truncate(&mut msgs, 0),
            "round 0 shrinks something"
        );
        assert_eq!(
            msgs.len(),
            before,
            "message count preserved (pairing intact)"
        );
        assert_eq!(
            msgs[0]["content"], "the question",
            "head/question untouched"
        );
        let stubbed = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter(|m| m["content"].as_str().unwrap().starts_with(ELIDED_PREFIX))
            .count();
        assert_eq!(
            stubbed,
            8 - KEEP_RECENT_TOOL,
            "oldest stubbed, last K kept full"
        );
        // Escalate to round 2 -> all stubbed; then nothing left -> false.
        middle_out_truncate(&mut msgs, 2);
        assert!(msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .all(|m| m["content"].as_str().unwrap().starts_with(ELIDED_PREFIX)));
        assert!(
            !middle_out_truncate(&mut msgs, 2),
            "nothing left to prune -> false"
        );
    }

    #[test]
    fn middle_out_caps_a_giant_recent_result_on_escalation() {
        let giant = "Q".repeat(GIANT_TOOL_CAP_CHARS * 3);
        let mut msgs = vec![json!({ "role": "user", "content": "q" })];
        msgs.push(json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c0" }] }));
        msgs.push(tool_msg("c0", "small"));
        msgs.push(json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c1" }] }));
        msgs.push(tool_msg("c1", &giant));
        // Both tool results are "recent" (only 2, keep>=2) -> round 0 changes nothing.
        assert!(!middle_out_truncate(&mut msgs, 0));
        // Round 1 caps the giant recent body.
        assert!(middle_out_truncate(&mut msgs, 1));
        let max = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap().chars().count())
            .max()
            .unwrap();
        assert!(
            max <= GIANT_TOOL_CAP_CHARS + 40,
            "giant capped near the cap, got {max}"
        );
    }

    /// A transport that 400s with a context-overflow message while the transcript exceeds `limit`,
    /// then succeeds once it has been shrunk under it — so the wrapper's truncate-and-retry is what
    /// gets it to `Ok`.
    struct OverflowMock {
        limit: usize,
        calls: RefCell<usize>,
    }
    impl ChatTransport for OverflowMock {
        fn tools_schema(&self, _ctx: &glossa::tools::registry::ToolContext) -> Value {
            json!([])
        }
        fn call(
            &self,
            _ep: &Endpoint,
            _s: Option<&str>,
            messages: &[Value],
            _t: Option<&Value>,
            _temp: Option<f64>,
        ) -> anyhow::Result<TurnReply> {
            *self.calls.borrow_mut() += 1;
            let size: usize = messages
                .iter()
                .filter_map(|m| m.get("content").and_then(Value::as_str))
                .map(str::len)
                .sum();
            if size > self.limit {
                anyhow::bail!(
                    "chat endpoint returned 400: This model's maximum context length is 65536 \
                     tokens; reduce the length of the input prompt"
                );
            }
            Ok(reply_text("done"))
        }
        fn push_assistant_turn(&self, m: &mut Vec<Value>, r: &TurnReply) {
            m.push(r.raw.clone());
        }
        fn push_tool_results(&self, m: &mut Vec<Value>, res: &[(String, String)]) {
            for (id, body) in res {
                m.push(json!({ "role": "tool", "tool_call_id": id, "content": body }));
            }
        }
    }

    #[test]
    fn context_retry_truncates_then_succeeds() {
        let big = "Z".repeat(500);
        let mut msgs = vec![json!({ "role": "user", "content": "q" })];
        for i in 0..8 {
            msgs.push(json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": format!("c{i}") }] }));
            msgs.push(tool_msg(&format!("c{i}"), &big));
        }
        // Full transcript (~4000 chars) overflows; a stubbed one fits under 1500.
        let transport = OverflowMock {
            limit: 1500,
            calls: RefCell::new(0),
        };
        let ep = test_endpoint();
        let out = call_with_context_retry(&transport, &ep, None, &mut msgs, None, None);
        assert!(out.is_ok(), "should recover via truncation");
        assert_eq!(out.unwrap().text.as_deref(), Some("done"));
        assert!(
            *transport.calls.borrow() >= 2,
            "at least one overflow + one success"
        );
    }

    #[test]
    fn context_retry_propagates_non_overflow_error() {
        struct AlwaysRateLimited;
        impl ChatTransport for AlwaysRateLimited {
            fn tools_schema(&self, _ctx: &glossa::tools::registry::ToolContext) -> Value {
                json!([])
            }
            fn call(
                &self,
                _ep: &Endpoint,
                _s: Option<&str>,
                _m: &[Value],
                _t: Option<&Value>,
                _temp: Option<f64>,
            ) -> anyhow::Result<TurnReply> {
                anyhow::bail!("429 Too Many Requests: rate limited")
            }
            fn push_assistant_turn(&self, _m: &mut Vec<Value>, _r: &TurnReply) {}
            fn push_tool_results(&self, _m: &mut Vec<Value>, _r: &[(String, String)]) {}
        }
        let mut msgs = vec![json!({ "role": "user", "content": "q" })];
        let ep = test_endpoint();
        let out = call_with_context_retry(&AlwaysRateLimited, &ep, None, &mut msgs, None, None);
        assert!(out.is_err(), "non-overflow error must propagate");
    }

    // ---- no-tool answer guard (require_retrieval) ----

    #[test]
    fn no_tool_answer_is_resampled_then_rescued_by_tool_call() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // turn 0: from-memory answer (no tool); resample -> a tool call; then a final answer.
        let transport = MockTransport::new(vec![
            reply_text("42 is the answer"),
            reply_tool_call("c1", "search", json!({ "q": "x" })),
            reply_text("grounded answer"),
        ]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            true,
        )
        .unwrap();
        assert_eq!(out, "grounded answer");
        let s = take_no_tool_stats();
        assert!(s.fired && s.rescued);
    }

    #[test]
    fn no_tool_answer_gives_up_after_budget_and_is_recorded() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        std::env::set_var("KB_EVAL_MAX_NOTOOL_RESAMPLE", "2");
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // A substantive no-tool reply is NOT degenerate to resample.rs, so each outer round is one
        // raw `transport.call`: 1 initial + 2 resamples, then accept.
        let transport = MockTransport::new(vec![reply_text("from memory"); 5]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            true,
        )
        .unwrap();
        assert_eq!(out, "from memory");
        assert_eq!(transport.calls.borrow().len(), 3);
        let s = take_no_tool_stats();
        assert!(s.fired && !s.rescued);
        std::env::remove_var("KB_EVAL_MAX_NOTOOL_RESAMPLE");
    }

    #[test]
    fn guard_disabled_when_require_retrieval_false() {
        reset_conversation_prefix();
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let transport = MockTransport::new(vec![reply_text("from memory")]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            false,
        )
        .unwrap();
        assert_eq!(out, "from memory");
        assert_eq!(transport.calls.borrow().len(), 1); // no resample
        assert_eq!(take_no_tool_stats(), NoToolStats::default());
    }

    #[test]
    fn guard_not_triggered_when_a_tool_was_called_first() {
        reset_conversation_prefix();
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // A tool call on turn 0 disarms the guard; the later no-tool answer is accepted, not resampled.
        let transport = MockTransport::new(vec![
            reply_tool_call("c1", "search", json!({ "q": "x" })),
            reply_text("grounded answer"),
        ]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            true,
        )
        .unwrap();
        assert_eq!(out, "grounded answer");
        assert_eq!(transport.calls.borrow().len(), 2); // no extra resample
        assert_eq!(take_no_tool_stats(), NoToolStats::default());
    }

    #[test]
    fn guard_records_from_memory_answer_even_after_empty_first_turn_at_budget_zero() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        std::env::set_var("KB_EVAL_MAX_NOTOOL_RESAMPLE", "0"); // record only, no resample
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // An empty preamble turn (absorbed by resample.rs's inner resample or the outer empty-guard)
        // must not stop the guard firing on the subsequent substantive no-tool answer — the guard
        // keys on the `tools_called_ever` flag, never a round index.
        let transport = MockTransport::new(vec![reply_text(""), reply_text("from memory")]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            true,
        )
        .unwrap();
        assert_eq!(out, "from memory");
        let s = take_no_tool_stats();
        assert!(s.fired && !s.rescued); // recorded even though budget 0 resampled nothing
        std::env::remove_var("KB_EVAL_MAX_NOTOOL_RESAMPLE");
    }

    #[test]
    fn budget_env_parse_failure_falls_back_to_default() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        std::env::set_var("KB_EVAL_MAX_NOTOOL_RESAMPLE", "abc");
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let transport = MockTransport::new(vec![reply_text("from memory"); 5]);
        let _ = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            10,
            None,
            true,
        )
        .unwrap();
        assert_eq!(transport.calls.borrow().len(), 3); // default budget 2 => initial + 2 resamples
        std::env::remove_var("KB_EVAL_MAX_NOTOOL_RESAMPLE");
    }

    #[test]
    fn resample_rescued_excludes_user_sim_driven_retrieval() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        std::env::set_var("KB_EVAL_MAX_NOTOOL_RESAMPLE", "0"); // no blind resample
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        // A from-memory non-answer fires the guard (budget 0 -> no resample); user_sim deflects it;
        // the reader THEN calls a tool. That retrieval is user_sim-driven, not resample-driven, so
        // `rescued` (grounded-after-fire, used for the N metric) is true but `resample_rescued`
        // (the M metric) must be false.
        let transport = MockTransport::new(vec![
            reply_text("QUESTION: who is Bob?"),
            reply_tool_call("c1", "search", json!({ "q": "bob" })),
            reply_text("ANSWER: Bob"),
        ]);
        let gate = MockGate::new(vec![Ok(Some("please just answer".to_string())), Ok(None)]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![json!({"role":"user","content":"who is Bob?"})],
            None,
            exec,
            nudge,
            10,
            Some(&gate),
            true,
        )
        .unwrap();
        assert_eq!(out, "ANSWER: Bob");
        let s = take_no_tool_stats();
        assert!(s.fired, "guard fired on the from-memory non-answer");
        assert!(s.rescued, "it did eventually retrieve (grounded)");
        assert!(
            !s.resample_rescued,
            "retrieval was user_sim-driven, not a resample"
        );
        std::env::remove_var("KB_EVAL_MAX_NOTOOL_RESAMPLE");
    }

    #[test]
    fn resample_budget_is_capped_below_max_rounds() {
        let _env = NOTOOL_ENV_LOCK.lock().unwrap();
        reset_conversation_prefix();
        std::env::set_var("KB_EVAL_MAX_NOTOOL_RESAMPLE", "10"); // larger than max_rounds
        let ep = test_endpoint();
        let exec = |_: &str, _: &Value| (String::new(), Vec::new());
        let transport = MockTransport::new(vec![reply_text("from memory"); 8]);
        let out = run_agent_loop(
            &transport,
            &ep,
            None,
            vec![],
            None,
            exec,
            nudge,
            3,
            None,
            true,
        )
        .unwrap();
        // Budget capped to max_rounds-1 = 2, so initial + 2 resamples = 3 calls, then the clean
        // accept path (NOT the trailing give-up nudge, which would be a 4th call). Returns the
        // from-memory answer verbatim.
        assert_eq!(out, "from memory");
        assert_eq!(transport.calls.borrow().len(), 3);
        std::env::remove_var("KB_EVAL_MAX_NOTOOL_RESAMPLE");
    }
}
