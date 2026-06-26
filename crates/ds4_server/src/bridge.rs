//! Bridge mode — serve BOTH the OpenAI and the Anthropic API in front of a **local**
//! llama.cpp server.
//!
//! `llama-server` speaks OpenAI (`/v1/chat/completions`) and nothing else, so an
//! Anthropic-protocol agent (Claude Code talks `/v1/messages`) cannot use it. This mode
//! serves `/v1/messages` by translating to and from the upstream's OpenAI endpoint, and
//! passes the OpenAI routes straight through — so whichever protocol an agent speaks, the
//! same port answers it.
//!
//! ## This process holds no weights, and is NOT network-locked
//!
//! Weight-holding `ds4-server` calls `netguard` and can then never `connect()` anywhere —
//! including loopback (measured: `connect(127.0.0.1:8000) -> EPERM`). A proxy must connect
//! outbound, so bridge mode cannot engage it. That is why bridge mode is a distinct mode
//! rather than a flag on the normal server: the lockdown stays absolute wherever the prompts
//! and the KV cache actually live, and is simply absent here, where neither does.
//!
//! Be honest about what that costs: when llama.cpp is the engine, the kernel-enforced "your
//! prompts never leave this Mac" claim does not hold anyway — `llama-server` is an unmodified
//! third-party binary with full network access. The bridge does not open that hole; it is
//! downstream of it.
//!
//! ## The upstream MUST be loopback
//!
//! Without that rule this binary is a general-purpose egress proxy: point it at
//! `api.openai.com` and every prompt leaves the machine, through a process the UI presents as
//! the local engine. `parse_upstream` therefore refuses any address that is not loopback, and
//! refuses it at STARTUP rather than per-request, so a misconfiguration cannot start.

use serde_json::{json, Value};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};

/// Where the bridge forwards. Always loopback (enforced by `parse_upstream`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    pub host: String,
    pub port: u16,
}

impl Upstream {
    pub fn addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Parse `--bridge` and REFUSE anything that is not a local llama.cpp server.
///
/// Accepts `http://127.0.0.1:8080`, `127.0.0.1:8080`, `localhost:8080`. Rejects any host that
/// resolves to a non-loopback address, and rejects `https` outright (a local llama-server is
/// plain HTTP; an `https` upstream is a remote API by any other name).
///
/// A hostname is resolved and EVERY address it yields must be loopback: a name that resolves
/// to both 127.0.0.1 and a public IP would otherwise pass on the strength of its first answer
/// and connect to the second.
pub fn parse_upstream(s: &str) -> Result<Upstream, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("--bridge needs a local llama-server URL, e.g. http://127.0.0.1:8080".into());
    }
    let rest = if let Some(r) = s.strip_prefix("http://") {
        r
    } else if s.starts_with("https://") {
        return Err(
            "--bridge refuses https: the upstream must be a LOCAL llama-server (plain http on loopback)"
                .into(),
        );
    } else if s.contains("://") {
        return Err(format!(
            "--bridge: unsupported scheme in `{s}` (use http:// on loopback)"
        ));
    } else {
        s
    };
    // Strip any path/query: we address the upstream by host:port and build paths ourselves.
    let hostport = rest.split(['/', '?']).next().unwrap_or("").trim();
    if hostport.is_empty() {
        return Err(format!("--bridge: no host:port in `{s}`"));
    }
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => {
            let port: u16 = p
                .parse()
                .map_err(|_| format!("--bridge: `{p}` is not a port number"))?;
            (h.trim_matches(['[', ']']).to_string(), port)
        }
        // No port: llama-server's default is 8080, but guessing an endpoint that must be
        // loopback-verified is worse than asking.
        None => {
            return Err(format!(
                "--bridge: `{hostport}` has no port (e.g. {hostport}:8080)"
            ))
        }
    };
    if host.is_empty() {
        return Err(format!("--bridge: no host in `{s}`"));
    }
    // Resolve and require EVERY address to be loopback.
    let addrs: Vec<IpAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("--bridge: cannot resolve `{host}`: {e}"))?
        .map(|sa| sa.ip())
        .collect();
    if addrs.is_empty() {
        return Err(format!("--bridge: `{host}` resolved to no addresses"));
    }
    if let Some(bad) = addrs.iter().find(|ip| !ip.is_loopback()) {
        return Err(format!(
            "--bridge REFUSED: `{host}` resolves to {bad}, which is not loopback. \
             Bridge mode proxies a LOCAL llama-server only — it will not forward prompts off this Mac."
        ));
    }
    Ok(Upstream { host, port })
}

// ---------------------------------------------------------------------------
// Anthropic  <->  OpenAI translation
//
// Only what the protocols actually need to interoperate for chat: roles, text content,
// system prompt, sampling knobs, stop reason, usage. Tool use is deliberately NOT claimed —
// see `anthropic_to_openai`.

/// Flatten Anthropic content (string, or an array of typed blocks) to plain text.
fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Anthropic `/v1/messages` request → OpenAI `/v1/chat/completions` request.
///
/// The Anthropic `system` field is a top-level string (or block array); OpenAI carries it as
/// a leading message with role "system", so it is moved rather than dropped — losing it would
/// silently discard the agent's entire instruction set.
pub fn anthropic_to_openai(req: &Value) -> Value {
    let mut msgs: Vec<Value> = Vec::new();
    match req.get("system") {
        Some(sys) => {
            let text = content_text(sys);
            if !text.is_empty() {
                msgs.push(json!({"role": "system", "content": text}));
            }
        }
        None => {}
    }
    if let Some(arr) = req.get("messages").and_then(|m| m.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let text = m.get("content").map(content_text).unwrap_or_default();
            msgs.push(json!({"role": role, "content": text}));
        }
    }
    let mut out = json!({
        "model": req.get("model").and_then(|v| v.as_str()).unwrap_or("local"),
        "messages": msgs,
        "stream": req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
    });
    // max_tokens is REQUIRED by Anthropic and optional for OpenAI; carry it either way.
    if let Some(v) = req.get("max_tokens") {
        out["max_tokens"] = v.clone();
    }
    for k in ["temperature", "top_p"] {
        if let Some(v) = req.get(k) {
            out[k] = v.clone();
        }
    }
    // Anthropic stop_sequences -> OpenAI stop
    if let Some(v) = req.get("stop_sequences") {
        out["stop"] = v.clone();
    }
    out
}

/// OpenAI `finish_reason` → Anthropic `stop_reason`.
pub fn stop_reason(finish: Option<&str>) -> &'static str {
    match finish {
        Some("length") => "max_tokens",
        Some("stop") => "end_turn",
        Some("tool_calls") => "tool_use",
        _ => "end_turn",
    }
}

/// OpenAI chat completion → Anthropic message response.
pub fn openai_to_anthropic(resp: &Value, id: &str, model: &str) -> Value {
    let choice = resp.get("choices").and_then(|c| c.get(0));
    let text = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("");
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|f| f.as_str());
    let usage = resp.get("usage");
    let input = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason(finish),
        "stop_sequence": null,
        "usage": {"input_tokens": input, "output_tokens": output},
    })
}

/// One OpenAI SSE chunk → the text delta it carries (empty when it carries none).
pub fn chunk_text(chunk: &Value) -> String {
    chunk
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string()
}

/// The `finish_reason` on an OpenAI SSE chunk, if this is the terminal one.
pub fn chunk_finish(chunk: &Value) -> Option<String> {
    chunk
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("finish_reason"))
        .and_then(|f| f.as_str())
        .map(|s| s.to_string())
}

// ---------------------------------------------------------------------------
// Upstream I/O

/// POST `body` to the upstream `path` and return (status, body). Plain HTTP/1.1, no keep-alive
/// — the same std::net style as the rest of this server.
pub fn post_upstream(up: &Upstream, path: &str, body: &str) -> std::io::Result<(u16, String)> {
    use std::io::{Read, Write};
    let mut s = TcpStream::connect(up.addr())?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        up.addr(),
        body.len(),
    );
    s.write_all(req.as_bytes())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw)?;
    let status = raw
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE security property of this mode: a non-loopback upstream turns the bridge into an
    /// egress proxy that launders every prompt off the Mac behind a UI that says "local".
    #[test]
    fn non_loopback_upstream_is_refused() {
        for bad in [
            "http://api.openai.com:443",
            "api.anthropic.com:443",
            "http://8.8.8.8:80",
            "http://192.168.1.50:8080",
            "http://10.0.0.5:8080",
        ] {
            let e = parse_upstream(bad).unwrap_err();
            assert!(
                e.contains("REFUSED") || e.contains("resolve"),
                "{bad} was not refused: {e}"
            );
        }
    }

    /// https is a remote API by any other name — a local llama-server is plain http.
    #[test]
    fn https_is_refused_even_on_loopback() {
        let e = parse_upstream("https://127.0.0.1:8080").unwrap_err();
        assert!(e.contains("refuses https"), "{e}");
    }

    #[test]
    fn loopback_forms_are_accepted() {
        for good in [
            "http://127.0.0.1:8080",
            "127.0.0.1:8080",
            "localhost:8080",
            "http://[::1]:8080",
        ] {
            let u = parse_upstream(good).unwrap_or_else(|e| panic!("{good} rejected: {e}"));
            assert_eq!(u.port, 8080);
        }
        // a path on the URL is ignored, not mistaken for the host
        assert_eq!(
            parse_upstream("http://127.0.0.1:8080/v1").unwrap().port,
            8080
        );
    }

    #[test]
    fn a_port_is_required_rather_than_guessed() {
        assert!(parse_upstream("127.0.0.1").is_err());
        assert!(parse_upstream("").is_err());
    }

    /// The system prompt is top-level in Anthropic and a message in OpenAI. Dropping it would
    /// silently discard the agent's entire instruction set.
    #[test]
    fn system_prompt_survives_translation() {
        let req = json!({
            "model": "x", "max_tokens": 100,
            "system": "You are a helpful assistant.",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let out = anthropic_to_openai(&req);
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "You are a helpful assistant.");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(out["max_tokens"], 100);
    }

    /// Claude Code sends content as BLOCK ARRAYS, not strings — a naive as_str() yields empty
    /// prompts and the model answers nothing.
    #[test]
    fn block_array_content_is_flattened() {
        let req = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "part one "},
                {"type": "text", "text": "part two"},
            ]}],
        });
        let out = anthropic_to_openai(&req);
        assert_eq!(out["messages"][0]["content"], "part one part two");
        // system as a block array too
        let req2 = json!({"system": [{"type": "text", "text": "sys"}], "messages": []});
        assert_eq!(anthropic_to_openai(&req2)["messages"][0]["content"], "sys");
    }

    #[test]
    fn stop_reasons_map_both_ways() {
        assert_eq!(stop_reason(Some("length")), "max_tokens");
        assert_eq!(stop_reason(Some("stop")), "end_turn");
        assert_eq!(stop_reason(None), "end_turn");
    }

    #[test]
    fn response_translation_carries_text_and_usage() {
        let resp = json!({
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        });
        let a = openai_to_anthropic(&resp, "msg_1", "local");
        assert_eq!(a["content"][0]["text"], "hello");
        assert_eq!(a["stop_reason"], "end_turn");
        assert_eq!(a["usage"]["input_tokens"], 7);
        assert_eq!(a["usage"]["output_tokens"], 3);
        assert_eq!(a["type"], "message");
    }

    #[test]
    fn sse_chunk_accessors() {
        let c = json!({"choices": [{"delta": {"content": "tok"}, "finish_reason": null}]});
        assert_eq!(chunk_text(&c), "tok");
        assert_eq!(chunk_finish(&c), None);
        let last = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
        assert_eq!(chunk_text(&last), "");
        assert_eq!(chunk_finish(&last).as_deref(), Some("stop"));
    }
}

// ---------------------------------------------------------------------------
// Serving

use crate::anthropic::AnthSink;
use crate::gen::GenEvent;
use crate::http;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

fn err_json(msg: &str) -> String {
    json!({"error": {"type": "invalid_request_error", "message": msg}}).to_string()
}

/// Forward a request VERBATIM and copy the response back, streaming as it arrives.
/// Used for the OpenAI routes, which the upstream already speaks — translating them would
/// only add a way to get them wrong.
fn passthrough(client: &mut TcpStream, up: &Upstream, req: &http::Request) -> std::io::Result<()> {
    let mut s = match TcpStream::connect(up.addr()) {
        Ok(s) => s,
        Err(e) => {
            return http::write_json(
                client,
                502,
                &err_json(&format!("llama-server unreachable: {e}")),
            )
        }
    };
    let head = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        req.method,
        req.path,
        up.addr(),
        req.body.len(),
    );
    s.write_all(head.as_bytes())?;
    s.write_all(&req.body)?;
    // Copy raw bytes both ways: this preserves the upstream's own SSE framing for
    // /v1/chat/completions without this process having to understand it.
    let mut buf = [0u8; 16 * 1024];
    loop {
        match s.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => client.write_all(&buf[..n])?,
            Err(e) => return Err(e),
        }
    }
    client.flush()
}

/// Serve `/v1/messages` by translating to the upstream's OpenAI endpoint.
fn handle_messages(client: &mut TcpStream, up: &Upstream, body: &str) -> std::io::Result<()> {
    let req: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(e) => return http::write_json(client, 400, &err_json(&format!("bad JSON: {e}"))),
    };
    let model = req
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("local")
        .to_string();
    let want_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let oai = anthropic_to_openai(&req);

    if !want_stream {
        let (status, resp_body) = match post_upstream(up, "/v1/chat/completions", &oai.to_string())
        {
            Ok(r) => r,
            Err(e) => {
                return http::write_json(
                    client,
                    502,
                    &err_json(&format!("llama-server unreachable: {e}")),
                )
            }
        };
        if status != 200 {
            return http::write_json(
                client,
                status,
                &err_json(&format!("upstream {status}: {resp_body}")),
            );
        }
        let parsed: Value = serde_json::from_str(&resp_body).unwrap_or_else(|_| json!({}));
        let out = openai_to_anthropic(&parsed, &crate::anthropic::gen_id(), &model);
        return http::write_json(client, 200, &out.to_string());
    }

    // Streaming: drive the SAME AnthSink our own engine uses, so an agent sees an identical
    // event sequence whichever engine is behind the port.
    let mut s = match TcpStream::connect(up.addr()) {
        Ok(s) => s,
        Err(e) => {
            return http::write_json(
                client,
                502,
                &err_json(&format!("llama-server unreachable: {e}")),
            )
        }
    };
    let payload = oai.to_string();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        up.addr(),
        payload.len(),
    );
    s.write_all(head.as_bytes())?;
    s.write_all(payload.as_bytes())?;

    http::write_sse_headers(client)?;
    let mut sink = AnthSink::new(&model);
    let mut finish = "stop".to_string();
    let mut completion_tokens = 0usize;
    let rdr = BufReader::new(s);
    for line in rdr.lines().map_while(Result::ok) {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let text = chunk_text(&chunk);
        if !text.is_empty() {
            completion_tokens += 1; // upstream chunks are ~1 token; refined by usage below
            sink.on(client, GenEvent::Content(text))?;
        }
        if let Some(f) = chunk_finish(&chunk) {
            finish = f;
        }
        if let Some(u) = chunk
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
        {
            completion_tokens = u as usize;
        }
    }
    sink.on(
        client,
        GenEvent::Done {
            finish_reason: finish,
            prompt_tokens: 0,
            completion_tokens,
        },
    )?;
    client.flush()
}

/// Bridge-mode server loop. Holds no weights and never engages `netguard` (it must be able to
/// connect to the upstream); see the module docs for why that is sound.
pub fn run(host: &str, port: u16, up: Upstream) -> std::io::Result<()> {
    let listener = TcpListener::bind((host, port))?;
    eprintln!(
        "ds4-server: BRIDGE mode on {host}:{port} -> llama-server at {} \
         (OpenAI + Anthropic APIs; upstream verified loopback)",
        up.addr()
    );
    eprintln!(
        "ds4-server: note — bridge mode does NOT network-lock this process (a proxy must \
         connect out). The engine holding your weights is llama-server, which is not sandboxed."
    );
    for conn in listener.incoming() {
        let mut client = match conn {
            Ok(c) => c,
            Err(_) => continue,
        };
        let req = match http::read_request(&client) {
            Ok(Some(r)) => r,
            _ => continue,
        };
        let _ = match (req.method.as_str(), req.path.as_str()) {
            ("POST", "/v1/messages") => {
                handle_messages(&mut client, &up, &String::from_utf8_lossy(&req.body))
            }
            ("GET", "/health") | ("GET", "/healthz") => http::write_json(
                &mut client,
                200,
                &json!({"status": "ok", "mode": "bridge", "upstream": up.addr(),
                        "apis": ["openai", "anthropic"], "network_locked": false})
                .to_string(),
            ),
            // Everything else the upstream already speaks: /v1/chat/completions, /v1/models,
            // /v1/completions, and /v1/messages/count_tokens (llama-server has no such route,
            // so it 404s honestly rather than us inventing a token count).
            _ => passthrough(&mut client, &up, &req),
        };
    }
    Ok(())
}
