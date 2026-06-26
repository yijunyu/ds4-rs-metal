//! OpenAI Responses API `/v1/responses` (for Codex). Functional core: parse the
//! request into a [`GenReq`], stream `response.created` →
//! `response.output_text.delta` → `response.completed` (event names from
//! ds4_server.c ~5996/6139/6154), and a non-streaming `response` object.

use serde_json::{json, Value};
use std::io::Result as IoResult;
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::backend::sampling::SampleParams;
use ds4_engine::tokenizer::ThinkMode;

use crate::gen::{clamp_max_tokens, GenEvent, GenReq};
use crate::http;
use crate::tools_dsml::ToolCall;

pub fn gen_id() -> String {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("resp_{n:x}")
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Extract text from a Responses `input` (string, or array of items with
/// `content` arrays of `{type, text}` parts).
fn item_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(|it| {
                if let Some(t) = it.get("text").and_then(|t| t.as_str()) {
                    t.to_string()
                } else if let Some(c) = it.get("content") {
                    item_text(c)
                } else {
                    String::new()
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn think_mode(req: &Value) -> ThinkMode {
    match req
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(|s| s.as_str())
    {
        Some("none") | Some("minimal") => ThinkMode::None,
        Some("high") => ThinkMode::Max,
        _ => ThinkMode::High,
    }
}

/// Parse a Responses request into a [`GenReq`] + `stream?`.
pub fn parse_responses_request(req: &Value, ctx: u32) -> Result<(GenReq, bool), String> {
    let mut messages: Vec<(String, String)> = Vec::new();
    if let Some(instr) = req.get("instructions").and_then(|i| i.as_str()) {
        if !instr.is_empty() {
            messages.push(("system".to_string(), instr.to_string()));
        }
    }
    match req.get("input") {
        Some(Value::String(s)) => messages.push(("user".to_string(), s.clone())),
        Some(arr @ Value::Array(_)) => {
            // Items may carry roles; fall back to a single user turn.
            if let Value::Array(items) = arr {
                let mut any_role = false;
                for it in items {
                    if let Some(role) = it.get("role").and_then(|r| r.as_str()) {
                        any_role = true;
                        messages
                            .push((role.to_string(), item_text(it.get("content").unwrap_or(it))));
                    }
                }
                if !any_role {
                    messages.push(("user".to_string(), item_text(arr)));
                }
            }
        }
        _ => return Err("missing `input`".into()),
    }
    if messages.is_empty() {
        return Err("empty `input`".into());
    }

    let stream = req.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let think = think_mode(req);
    let params = if think.enabled() {
        SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: crate::default_min_p(),
        }
    } else {
        SampleParams {
            temperature: req
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            top_k: 0,
            top_p: req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            // No client field for this in the Anthropic/Responses schemas, so the
            // server default is the only way min-p ever applies to Claude Code or Codex.
            min_p: crate::default_min_p(),
        }
    };
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let max_tokens = clamp_max_tokens(
        req.get("max_output_tokens").and_then(|v| v.as_u64()),
        4096,
        ctx,
    );
    let tools = req
        .get("tools")
        .and_then(|t| t.as_array())
        .filter(|a| !a.is_empty())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    // ONE JSON OBJECT PER LINE, parameters included. This used to
                    // be "### name\ndescription" — a markdown heading with the
                    // SCHEMA DROPPED ENTIRELY, so the model was told a tool existed
                    // but never what to pass it. Qwen's template expects JSON
                    // signatures inside <tools>, and that is what it was tuned on.
                    let f = t.get("function").unwrap_or(t);
                    let name = f.get("name").or_else(|| t.get("name"))?.as_str()?;
                    let desc = f
                        .get("description")
                        .or_else(|| t.get("description"))
                        .and_then(|d| d.as_str())
                        .unwrap_or("");
                    let params = f
                        .get("parameters")
                        .or_else(|| t.get("parameters"))
                        .or_else(|| t.get("input_schema"))
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    Some(
                        json!({"type": "function",
                            "function": {"name": name, "description": desc, "parameters": params}})
                        .to_string(),
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        });

    Ok((
        GenReq {
            messages,
            params,
            seed,
            max_tokens,
            think,
            stop: Vec::new(),
            tools,
        },
        stream,
    ))
}

/// Streaming state for the Responses API.
pub struct RespSink {
    id: String,
    model: String,
    created: u64,
    started: bool,
    text_started: bool,
    /// Accumulated text, so the closing events can carry the full message.
    text: String,
    /// Next free `output_index`. The message item takes 0 when text starts;
    /// each function call takes the next one. Codex tracks items by index, so
    /// reusing 0 for a call would overwrite the message it belongs to.
    next_index: u32,
}

impl RespSink {
    pub fn new(model: &str) -> Self {
        Self {
            id: gen_id(),
            model: model.to_string(),
            created: now_secs(),
            started: false,
            text_started: false,
            text: String::new(),
            next_index: 0,
        }
    }

    fn ensure_created(&mut self, s: &mut TcpStream) -> IoResult<()> {
        if self.started {
            return Ok(());
        }
        self.started = true;
        let data = json!({
            "type": "response.created",
            "response": {"id": self.id, "object": "response", "created_at": self.created,
                         "model": self.model, "status": "in_progress", "output": []}
        });
        http::write_sse_event(s, "response.created", &data.to_string())
    }

    pub fn on(&mut self, s: &mut TcpStream, ev: GenEvent) -> IoResult<()> {
        self.ensure_created(s)?;
        match ev {
            // No early-usage concept in the Responses stream; ignore.
            GenEvent::Prefilled { .. } => Ok(()),
            // Reasoning is surfaced as reasoning-summary text deltas.
            GenEvent::Reasoning(t) => http::write_sse_event(
                s,
                "response.reasoning_summary_text.delta",
                &json!({"type": "response.reasoning_summary_text.delta", "delta": t}).to_string(),
            ),
            GenEvent::Content(t) => {
                // A delta is only meaningful INSIDE an item. Codex (>=0.144) rejects a bare
                // `response.output_text.delta` with "OutputTextDelta without active item" and
                // renders nothing -- the request otherwise succeeds and bills tokens, so the
                // failure looks like an empty reply rather than a protocol error. Announce the
                // message item and its content part once, before the first delta.
                if !self.text_started {
                    self.text_started = true;
                    self.next_index = self.next_index.max(1);
                    let item_id = format!("msg_{}", self.id);
                    http::write_sse_event(
                        s,
                        "response.output_item.added",
                        &json!({"type": "response.output_item.added",
                                "output_index": 0,
                                "item": {"id": item_id, "type": "message", "role": "assistant",
                                         "status": "in_progress", "content": []}})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.content_part.added",
                        &json!({"type": "response.content_part.added",
                                "item_id": item_id, "output_index": 0, "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []}})
                        .to_string(),
                    )?;
                }
                self.text.push_str(&t);
                http::write_sse_event(
                    s,
                    "response.output_text.delta",
                    &json!({"type": "response.output_text.delta",
                            "item_id": format!("msg_{}", self.id),
                            "output_index": 0, "content_index": 0,
                            "delta": t})
                    .to_string(),
                )
            }
            GenEvent::ToolCalls(calls) => {
                // A function call is a FOUR-EVENT SEQUENCE, not one event.
                //
                // We used to emit a bare `output_item.added` carrying the whole
                // call: no item `id`, no `function_call_arguments` events, no
                // `output_item.done`. Codex ignored it — measured against
                // Qwen3.6, the model produced a correct call
                // ({"command":"echo \"hello\" > hi.txt"}), the server sent it,
                // and the agent did nothing at all, which looks exactly like a
                // model that failed to call anything.
                //
                // The arguments are also sent as a delta and then closed, which
                // is how the API streams them; a client accumulating deltas sees
                // nothing if they only ever arrive inside `added`.
                for c in &calls {
                    let idx = self.next_index;
                    self.next_index += 1;
                    let item_id = format!("fc_{}", c.id);
                    http::write_sse_event(
                        s,
                        "response.output_item.added",
                        &json!({"type": "response.output_item.added",
                                "output_index": idx,
                                "item": {"id": item_id, "type": "function_call",
                                         "call_id": c.id, "name": c.name,
                                         "arguments": "", "status": "in_progress"}})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.function_call_arguments.delta",
                        &json!({"type": "response.function_call_arguments.delta",
                                "item_id": item_id, "output_index": idx,
                                "delta": c.arguments})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.function_call_arguments.done",
                        &json!({"type": "response.function_call_arguments.done",
                                "item_id": item_id, "output_index": idx,
                                "arguments": c.arguments})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.output_item.done",
                        &json!({"type": "response.output_item.done",
                                "output_index": idx,
                                "item": {"id": item_id, "type": "function_call",
                                         "call_id": c.id, "name": c.name,
                                         "arguments": c.arguments, "status": "completed"}})
                        .to_string(),
                    )?;
                }
                Ok(())
            }
            GenEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            } => {
                if self.text_started {
                    // Close what was opened, in reverse order: text -> part -> item. A client
                    // that tracks item state leaks an unfinished item without these.
                    let item_id = format!("msg_{}", self.id);
                    http::write_sse_event(
                        s,
                        "response.output_text.done",
                        &json!({"type": "response.output_text.done",
                                "item_id": item_id, "output_index": 0, "content_index": 0,
                                "text": self.text})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.content_part.done",
                        &json!({"type": "response.content_part.done",
                                "item_id": item_id, "output_index": 0, "content_index": 0,
                                "part": {"type": "output_text", "text": self.text, "annotations": []}})
                        .to_string(),
                    )?;
                    http::write_sse_event(
                        s,
                        "response.output_item.done",
                        &json!({"type": "response.output_item.done",
                                "output_index": 0,
                                "item": {"id": item_id, "type": "message", "role": "assistant",
                                         "status": "completed",
                                         "content": [{"type": "output_text", "text": self.text,
                                                      "annotations": []}]}})
                        .to_string(),
                    )?;
                }
                let data = json!({
                    "type": "response.completed",
                    "response": {"id": self.id, "object": "response", "created_at": self.created,
                                 "model": self.model, "status": "completed",
                                 "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens,
                                           "total_tokens": prompt_tokens + completion_tokens},
                                 "_finish": finish_reason}
                });
                http::write_sse_event(s, "response.completed", &data.to_string())
            }
            // An `error` event alone is NOT a terminal event in this protocol.
            // Codex waits for `response.completed`, and when the connection then
            // closes it reports "stream disconnected before completion: stream
            // closed before response.completed" — the actual message we sent is
            // never shown, so a plain configuration mistake reads as a transport
            // fault. `response.failed` is the protocol's terminal event for this
            // case; sending it means the client ends the turn AND renders why.
            GenEvent::Error(e) => {
                http::write_sse_event(
                    s,
                    "error",
                    &json!({"type": "error", "message": e}).to_string(),
                )?;
                let data = json!({
                    "type": "response.failed",
                    "response": {"id": self.id, "object": "response", "created_at": self.created,
                                 "model": self.model, "status": "failed",
                                 "error": {"code": "server_error", "message": e},
                                 "output": []}
                });
                http::write_sse_event(s, "response.failed", &data.to_string())
            }
        }
    }
}

/// Non-streaming Responses `response` object.
#[allow(clippy::too_many_arguments)]
pub fn final_response_json(
    id: &str,
    model: &str,
    content: &str,
    reasoning: &str,
    tool_calls: &[ToolCall],
    input_tokens: usize,
    output_tokens: usize,
) -> String {
    let mut output: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        output.push(
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning}]}),
        );
    }
    if !content.is_empty() {
        output.push(json!({"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": content}]}));
    }
    for c in tool_calls {
        output.push(json!({"type": "function_call", "call_id": c.id, "name": c.name, "arguments": c.arguments}));
    }
    json!({
        "id": id, "object": "response", "created_at": now_secs(), "model": model, "status": "completed",
        "output": output,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens}
    })
    .to_string()
}

#[cfg(test)]
mod item_lifecycle_tests {
    /// The ORDER of Responses-API events is the contract, and it is not self-evident from the
    /// event names: a `response.output_text.delta` is only meaningful inside an item that was
    /// announced first. Codex >= 0.144 enforces this and logs "OutputTextDelta without active
    /// item", renders NOTHING, and still bills the tokens -- so the failure looks like an
    /// empty reply, not a protocol error. Verified live against codex-cli 0.144.6: before the
    /// fix the reply was blank, after it the model's answer renders.
    ///
    /// This test pins the sequence textually, since the sink writes to a TcpStream and cannot
    /// be exercised without one.
    #[test]
    fn documented_event_order_is_item_then_part_then_delta() {
        let required_open = ["response.output_item.added", "response.content_part.added"];
        let src = include_str!("responses.rs");
        // The emission site must announce BOTH before the first delta.
        let delta_at = src
            .find("\"response.output_text.delta\"")
            .expect("delta event");
        for ev in required_open {
            let at = src
                .find(&format!("\"{ev}\""))
                .unwrap_or_else(|| panic!("{ev} not emitted"));
            assert!(
                at < delta_at,
                "{ev} must be emitted BEFORE the first output_text.delta"
            );
        }
        // ...and close in reverse order.
        for ev in ["response.content_part.done", "response.output_item.done"] {
            assert!(
                src.contains(&format!("\"{ev}\"")),
                "{ev} not emitted — item leaks unfinished"
            );
        }
    }
}
