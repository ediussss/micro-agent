//! Zero-dependency `llama-server` / OpenAI-compatible HTTP server for MicroAgent `.magent` models.
//!
//! Endpoints:
//!   GET  /health               -> status & model metadata
//!   GET  /v1/models            -> OpenAI-compatible models list
//!   POST /v1/chat/completions  -> OpenAI chat completions (JSON or SSE `stream: true`) + agentic tools
//!   POST /completion           -> llama.cpp-style completion endpoint
//!   OPTIONS *                  -> CORS preflight

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::model::MicroAgentModel;
use crate::runtime::AgentRuntime;
use crate::tools::ToolSuite;

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser / serializer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(entries) = self {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s.as_str()) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Json::Num(n) = self { Some(*n) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        if let Json::Arr(a) = self { Some(a.as_slice()) } else { None }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn parse_val(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(Json::Str(self.parse_str()?)),
            Some(b't') => { self.expect_bytes(b"true")?; Ok(Json::Bool(true)) }
            Some(b'f') => { self.expect_bytes(b"false")?; Ok(Json::Bool(false)) }
            Some(b'n') => { self.expect_bytes(b"null")?; Ok(Json::Null) }
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(format!("Unexpected byte '{}' at {}", c as char, self.i)),
            None => Err("Unexpected EOF".into()),
        }
    }
    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b.len() >= self.i + lit.len() && &self.b[self.i..self.i + lit.len()] == lit {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("Expected {:?} at {}", String::from_utf8_lossy(lit), self.i))
        }
    }
    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() { return Err("Short \\u escape".into()); }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "Bad \\u")?;
        let v = u16::from_str_radix(s, 16).map_err(|_| "Bad hex \\u")?;
        self.i += 4;
        Ok(v)
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') { return Err("Expected '\"'".into()); }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return Ok(out); }
            if c == b'\\' {
                if self.i >= self.b.len() { return Err("Dangling escape".into()); }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) && self.i + 6 <= self.b.len() && &self.b[self.i..self.i + 2] == b"\\u" {
                            self.i += 2;
                            let low = self.parse_hex4()?;
                            let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    _ => { out.push('\\'); out.push(e as char); }
                }
            } else {
                // Decode multi-byte UTF-8 safely
                self.i -= 1;
                let rest = std::str::from_utf8(&self.b[self.i..]).map_err(|_| "Invalid UTF-8")?;
                let ch = rest.chars().next().ok_or("EOF in str")?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("Unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "Bad num")?;
        let v: f64 = s.parse().map_err(|_| format!("Invalid number '{}'", s))?;
        Ok(Json::Num(v))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') { self.i += 1; return Ok(Json::Arr(out)); }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => { self.i += 1; return Ok(Json::Arr(out)); }
                _ => return Err("Expected ',' or ']'".into()),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1; // '{'
        let mut out = Vec::new();
        if self.peek() == Some(b'}') { self.i += 1; return Ok(Json::Obj(out)); }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') { return Err("Expected ':'".into()); }
            self.i += 1;
            let v = self.parse_val()?;
            out.push((k, v));
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => { self.i += 1; return Ok(Json::Obj(out)); }
                _ => return Err("Expected ',' or '}'".into()),
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<Json, String> {
    let mut p = JsonParser { b: s.as_bytes(), i: 0 };
    p.parse_val()
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn get_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn write_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let mut parts = req_line.trim_end().split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.split('?').next().unwrap_or("/").to_string();

    let mut content_len: usize = 0;
    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h).ok()?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_len = vl.parse().unwrap_or(0).min(4 * 1024 * 1024);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).ok()? == 0 { break; }
            let sz = usize::from_str_radix(sz_line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if sz == 0 { break; }
            let mut chunk = vec![0u8; sz];
            reader.read_exact(&mut chunk).ok()?;
            body.extend_from_slice(&chunk);
            let mut crlf = String::new();
            let _ = reader.read_line(&mut crlf);
            if body.len() > 4 * 1024 * 1024 { break; }
        }
    } else if content_len > 0 {
        body.resize(content_len, 0u8);
        reader.read_exact(&mut body).ok()?;
    }

    let body_str = String::from_utf8_lossy(&body).to_string();
    Some((method, path, body_str))
}

fn extract_prompt_and_history(req: &Json) -> (Vec<String>, String) {
    let mut user_msgs: Vec<String> = Vec::new();
    if let Some(arr) = req.get("messages").and_then(|m| m.as_arr()) {
        for msg in arr {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let content = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
            if role == "user" && !content.trim().is_empty() {
                user_msgs.push(content.trim().to_string());
            }
        }
    }
    if user_msgs.is_empty() {
        if let Some(p) = req.get("prompt").and_then(|p| p.as_str()) {
            return (Vec::new(), p.trim().to_string());
        }
        return (Vec::new(), String::new());
    }
    let last = user_msgs.pop().unwrap_or_default();
    (user_msgs, last)
}

pub fn cmd_serve(args: &[String]) {
    let t_boot = Instant::now();
    let model_path = get_arg(args, "--model", "checkpoints/v7_agent/micro_agent_v7_agent_50m_i8.magent");
    let workspace = get_arg(args, "--workspace", "workspace_sample");
    let host = get_arg(args, "--host", "127.0.0.1");
    let port = get_arg(args, "--port", "8080");
    let unconstrained = has_flag(args, "--unconstrained");
    let default_verify = has_flag(args, "--verify");

    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let quant_str = if model.cfg.quant_mode == 1 { "INT8" } else { "INT4-Q4_0" };
    let max_ctx = model.cfg.max_seq_len;
    let d_model = model.cfg.d_model;
    let n_eff = model.cfg.n_effective_layers();
    let model_id = Path::new(&model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("microagent")
        .to_string();
    let size_mb = fs::metadata(&model_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);

    let mut rt = AgentRuntime::new(model, tok, 4, !unconstrained);
    let mut tools = ToolSuite::new(&workspace, BTreeMap::new());
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).expect("Failed to bind HTTP server address");
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[microagent serve] OpenAI/llama-server compatible API listening on http://{} | model={} ({}, {:.2} MB, d={} {}L, ctx={}) | boot {:.1} ms",
        addr, model_id, quant_str, size_mb, d_model, n_eff, max_ctx, boot_ms
    );
    println!("[microagent serve] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /completion");

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

        let (method, path, body) = match read_http_request(&mut stream) {
            Some(r) => r,
            None => continue,
        };

        if method == "OPTIONS" {
            write_http(&mut stream, "200 OK", "text/plain", b"");
            continue;
        }

        if method == "GET" && (path == "/health" || path == "/") {
            let resp = format!(
                "{{\"status\":\"ok\",\"model\":{},\"quant\":{},\"d_model\":{},\"eff_layers\":{},\"max_ctx\":{},\"tools\":[\"calc\",\"python\",\"files\",\"memory\"]}}",
                json_escape(&model_id), json_escape(quant_str), d_model, n_eff, max_ctx
            );
            write_http(&mut stream, "200 OK", "application/json", resp.as_bytes());
            continue;
        }

        if method == "GET" && path == "/v1/models" {
            let resp = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"microagent\"}}]}}",
                json_escape(&model_id), now_unix()
            );
            write_http(&mut stream, "200 OK", "application/json", resp.as_bytes());
            continue;
        }

        if method == "POST" && (path == "/v1/chat/completions" || path == "/completion") {
            let req = match parse_json(&body) {
                Ok(j) => j,
                Err(e) => {
                    let err = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    write_http(&mut stream, "400 Bad Request", "application/json", err.as_bytes());
                    continue;
                }
            };
            let (prior_users, prompt) = extract_prompt_and_history(&req);
            if prompt.is_empty() {
                write_http(&mut stream, "400 Bad Request", "application/json", b"{\"error\":{\"message\":\"Empty prompt or messages\"}}");
                continue;
            }
            let temp = req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let top_k = req.get("top_k").and_then(|v| v.as_f64()).unwrap_or(if temp > 1e-6 { 24.0 } else { 0.0 }) as usize;
            let min_p = req.get("min_p").and_then(|v| v.as_f64()).unwrap_or(if temp > 1e-6 { 0.08 } else { 0.0 }) as f32;
            let rep_pen = req.get("repetition_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let seed = req.get("seed").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
            let stream_sse = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let use_verify = req.get("verify").and_then(|v| v.as_bool()).unwrap_or(default_verify);

            // Stateless multi-turn fidelity: replay prior user messages (capped to last 4) cleanly
            rt.reset_session();
            tools.reset_env(&workspace, BTreeMap::new());
            let start_idx = prior_users.len().saturating_sub(4);
            for prev_u in &prior_users[start_idx..] {
                let _ = rt.run_sampled_prefix(prev_u, &mut tools, 0.0, 0, 0.0, 1.0, 0, true, "", None::<fn(&str, &str)>);
            }
            let keep_hist = !prior_users.is_empty();

            let (res, verify_status) = if use_verify && temp <= 1e-6 {
                let (r, st) = rt.run_verified(&prompt, &mut tools, keep_hist);
                (r, Some(st))
            } else {
                let r = rt.run_sampled_prefix(&prompt, &mut tools, temp, top_k, min_p, rep_pen, seed, keep_hist, "", None::<fn(&str, &str)>);
                (r, None)
            };

            let called: Vec<String> = res.steps.iter().filter_map(|s| s.tool_name.clone()).collect();
            let ts = now_unix();
            let cid = format!("chatcmpl-{}", ts);
            let timings = format!(
                "{{\"predicted_n\":{},\"predicted_ms\":{:.3},\"predicted_per_second\":{:.2},\"total_ms\":{:.3},\"tools_called\":{},\"verify\":{}}}",
                res.tokens_generated,
                res.model_ms,
                res.decode_tok_per_sec,
                res.total_ms,
                json_escape(&called.join(",")),
                verify_status.as_deref().map(json_escape).unwrap_or_else(|| "null".to_string())
            );

            if path == "/completion" {
                let resp = format!(
                    "{{\"content\":{},\"stop\":true,\"tokens_predicted\":{},\"timings\":{}}}",
                    json_escape(&res.answer), res.tokens_generated, timings
                );
                write_http(&mut stream, "200 OK", "application/json", resp.as_bytes());
            } else if stream_sse {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
                let chunk = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&cid), ts, json_escape(&model_id), json_escape(&res.answer)
                );
                let done = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"timings\":{}}}\n\ndata: [DONE]\n\n",
                    json_escape(&cid), ts, json_escape(&model_id), timings
                );
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.write_all(done.as_bytes());
                let _ = stream.flush();
            } else {
                let resp = format!(
                    "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{}}}",
                    json_escape(&cid),
                    ts,
                    json_escape(&model_id),
                    json_escape(&res.answer),
                    rt.context_used().saturating_sub(res.tokens_generated),
                    res.tokens_generated,
                    rt.context_used(),
                    timings
                );
                write_http(&mut stream, "200 OK", "application/json", resp.as_bytes());
            }
            continue;
        }

        write_http(&mut stream, "404 Not Found", "application/json", b"{\"error\":{\"message\":\"Not found\"}}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_parse_chat_request() {
        let raw = r#"{"model":"v7","temperature":0.2,"stream":true,"messages":[{"role":"user","content":"hi \"bro\"\nrust?"}]}"#;
        let j = parse_json(raw).unwrap();
        assert_eq!(j.get("temperature").unwrap().as_f64().unwrap(), 0.2);
        assert_eq!(j.get("stream").unwrap().as_bool().unwrap(), true);
        let (prior, last) = extract_prompt_and_history(&j);
        assert!(prior.is_empty());
        assert_eq!(last, "hi \"bro\"\nrust?");
    }

    #[test]
    fn test_json_escape_roundtrip() {
        let s = "def f():\n\treturn \"ok\\n\"";
        let esc = json_escape(s);
        let parsed = parse_json(&esc).unwrap();
        assert_eq!(parsed.as_str().unwrap(), s);
    }
}
