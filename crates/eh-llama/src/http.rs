//! Lightweight pure-std loopback/LAN HTTP/1.1 + streaming SSE client with `< 50 ms` cancellation.
//!
//! Works with ANY OpenAI-compatible local inference server:
//! - PrismML & upstream `llama-server`
//! - SGLang (`serve-nanbeige`, `python -m sglang.launch_server`)
//! - vLLM (`vllm serve`)
//! - Ollama (`http://127.0.0.1:11434/v1`) & LM Studio
//!
//! Dropping the `TcpStream` on cancellation aborts in-flight generation immediately when
//! `intent_epoch` increments (Flow 2 steering) or double-`Esc` fires.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::{CancelHandle, LlmError};

#[derive(Debug, Clone)]
pub struct ParsedEndpoint {
    pub host: String,
    pub port: u16,
    /// Path prefix WITHOUT trailing `/v1` or `/` (e.g. `""` for `http://127.0.0.1:8000/v1`).
    pub base_path: String,
}

impl ParsedEndpoint {
    pub fn parse(url: &str) -> Result<Self, LlmError> {
        let stripped = url
            .trim()
            .strip_prefix("http://")
            .ok_or_else(|| {
                LlmError::Config(format!(
                    "only http:// endpoints supported in eh-llama (use [tier3] for https://), got '{url}'"
                ))
            })?;
        let (host_port, rest_raw) = match stripped.find('/') {
            Some(i) => (&stripped[..i], stripped[i..].trim_end_matches('/')),
            None => (stripped, ""),
        };
        // Normalize away a trailing `/v1` so `/v1/chat/completions` and `/v1/models` never double `/v1/v1/...`!
        let rest = rest_raw
            .strip_suffix("/v1")
            .unwrap_or(rest_raw)
            .trim_end_matches('/')
            .to_string();

        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (
                h.to_string(),
                p.parse::<u16>()
                    .map_err(|e| LlmError::Config(format!("invalid port in '{url}': {e}")))?,
            ),
            None => (host_port.to_string(), 80),
        };
        Ok(Self {
            host,
            port,
            base_path: rest,
        })
    }

    pub fn addr_str(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub fn url(&self) -> String {
        format!("http://{}:{}{}", self.host, self.port, self.base_path)
    }

    fn resolve_socket_addr(&self) -> Result<SocketAddr, LlmError> {
        if let Ok(a) = self.addr_str().parse::<SocketAddr>() {
            return Ok(a);
        }
        self.addr_str()
            .to_socket_addrs()
            .map_err(|e| LlmError::Http(format!("resolve {}: {e}", self.addr_str())))?
            .next()
            .ok_or_else(|| LlmError::Http(format!("no address resolved for {}", self.addr_str())))
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatStreamResult {
    pub content: String,
    pub reasoning_content: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub elapsed_ms: f64,
}

/// Fast health probe (`GET /health`). Returns `Ok(true)` on HTTP 200, `Ok(false)` on 503/loading.
pub fn get_health(ep: &ParsedEndpoint, timeout_ms: u64) -> Result<bool, LlmError> {
    let (status, _) = get_simple(ep, "/health", None, timeout_ms)?;
    if status == 200 {
        Ok(true)
    } else if status == 503 {
        Ok(false)
    } else {
        Err(LlmError::Http(format!("unexpected /health status HTTP {status}")))
    }
}

/// Query `GET /v1/models` to verify OpenAI-compatible server readiness and discover the active model ID.
pub fn get_first_model_id(
    ep: &ParsedEndpoint,
    api_key: Option<&str>,
    timeout_ms: u64,
) -> Result<Option<String>, LlmError> {
    let (status, body) = get_simple(ep, "/v1/models", api_key, timeout_ms)?;
    if status < 200 || status >= 300 {
        return Err(LlmError::Http(format!("GET /v1/models returned HTTP {status}")));
    }
    let v: Value = serde_json::from_str(&body)
        .map_err(|e| LlmError::InvalidOutput(format!("invalid /v1/models JSON: {e}")))?;
    let id = v
        .pointer("/data/0/id")
        .or_else(|| v.pointer("/models/0/name"))
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    Ok(id)
}

/// Unified health probe supporting llama-server, SGLang, vLLM, Ollama, and LM Studio.
/// Checks `/health` first, falling back to `/v1/models` if `/health` isn't implemented (404).
pub fn probe_server_ready(
    ep: &ParsedEndpoint,
    api_key: Option<&str>,
    timeout_ms: u64,
) -> bool {
    match get_health(ep, timeout_ms) {
        Ok(true) => true,
        Ok(false) => false,
        Err(_) => get_first_model_id(ep, api_key, timeout_ms).is_ok(),
    }
}

fn get_simple(
    ep: &ParsedEndpoint,
    rel_path: &str,
    api_key: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, String), LlmError> {
    let addr = ep.resolve_socket_addr()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms))
        .map_err(|e| LlmError::Http(format!("connect {}: {e}", ep.addr_str())))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(timeout_ms)));

    let auth_hdr = api_key
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "GET {}{rel_path} HTTP/1.1\r\nHost: {}:{}\r\n{auth_hdr}Connection: close\r\n\r\n",
        ep.base_path, ep.host, ep.port
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| LlmError::Http(format!("GET {rel_path} write failed: {e}")))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| LlmError::Http(format!("GET {rel_path} read failed: {e}")))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let tr = line.trim();
        if tr.is_empty() {
            break;
        }
        let lc = tr.to_ascii_lowercase();
        if lc.starts_with("transfer-encoding:") && lc.contains("chunked") {
            is_chunked = true;
        }
    }

    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(200));
    let cancel = CancelHandle::never();
    let body = read_body_text(&mut reader, is_chunked, &cancel, deadline).unwrap_or_default();
    Ok((status, body))
}

/// Send `POST /v1/chat/completions` with `"stream": true` and poll cancellation every 50 ms.
/// Dropping the TCP connection on cancellation aborts generation cleanly on local servers.
pub fn post_chat_completions_stream(
    ep: &ParsedEndpoint,
    body_json: &str,
    cancel: &CancelHandle,
    timeout: Duration,
) -> Result<ChatStreamResult, LlmError> {
    post_chat_completions_stream_auth(ep, body_json, None, cancel, timeout)
}

pub fn post_chat_completions_stream_auth(
    ep: &ParsedEndpoint,
    body_json: &str,
    api_key: Option<&str>,
    cancel: &CancelHandle,
    timeout: Duration,
) -> Result<ChatStreamResult, LlmError> {
    if cancel.is_cancelled() {
        return Err(LlmError::Cancelled);
    }

    let t0 = Instant::now();
    let deadline = t0 + timeout;
    let addr = ep.resolve_socket_addr()?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(2500))
        .map_err(|e| LlmError::Http(format!("connect {}: {e}", ep.addr_str())))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));

    let path = format!("{}/v1/chat/completions", ep.base_path);
    let auth_hdr = api_key
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let header = format!(
        "POST {path} HTTP/1.1\r\nHost: {}:{}\r\n{auth_hdr}Content-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        ep.host,
        ep.port,
        body_json.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(body_json.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| LlmError::Http(format!("HTTP request write failed: {e}")))?;

    let mut reader = BufReader::with_capacity(16 * 1024, stream);

    // 1. Read HTTP status line + headers (checking cancel every 50 ms while prefill runs!)
    let status_line = read_line_cancellable(&mut reader, cancel, deadline)?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut is_chunked = false;
    let mut is_sse = false;
    loop {
        let line = read_line_cancellable(&mut reader, cancel, deadline)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            is_chunked = true;
        } else if lower.starts_with("content-type:") && lower.contains("text/event-stream") {
            is_sse = true;
        }
    }

    if status_code < 200 || status_code >= 300 {
        let err_body = read_body_text(&mut reader, is_chunked, cancel, deadline).unwrap_or_default();
        return Err(LlmError::Http(format!(
            "HTTP {status_code} from {}: {}",
            ep.url(),
            err_body.chars().take(600).collect::<String>()
        )));
    }

    let mut res = ChatStreamResult::default();

    if !is_sse {
        let body = read_body_text(&mut reader, is_chunked, cancel, deadline)?;
        let v: Value = serde_json::from_str(&body)
            .map_err(|e| LlmError::InvalidOutput(format!("non-SSE JSON parse error: {e}")))?;
        if let Some(msg) = v.pointer("/choices/0/message") {
            if let Some(c) = msg.get("content").and_then(|x| x.as_str()) {
                res.content.push_str(c);
            }
            if let Some(r) = msg.get("reasoning_content").and_then(|x| x.as_str()) {
                res.reasoning_content.push_str(r);
            }
        }
        extract_timings_and_usage(&v, &mut res);
        res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if res.decode_tok_s.is_none() {
            if let Some(ct) = res.completion_tokens {
                if ct > 0 && res.elapsed_ms > 1.0 {
                    res.decode_tok_s = Some(ct as f64 / (res.elapsed_ms / 1000.0));
                }
            }
        }
        return Ok(res);
    }

    // 2. Stream SSE events (either chunked transfer encoding or plain connection-close stream)
    let mut sse_buf = String::new();
    let mut done = false;
    let mut first_token_at: Option<Instant> = None;

    while !done {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(LlmError::Timeout(timeout.as_millis() as u64));
        }

        let chunk_str = if is_chunked {
            match read_http_chunk(&mut reader, cancel, deadline)? {
                Some(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                None => break,
            }
        } else {
            let line = read_line_cancellable(&mut reader, cancel, deadline)?;
            if line.is_empty() {
                break;
            }
            line
        };

        sse_buf.push_str(&chunk_str);
        while let Some(pos) = sse_buf.find('\n') {
            let line = sse_buf[..pos].trim_end_matches('\r').to_string();
            sse_buf.drain(..=pos);
            if let Some(payload) = line.strip_prefix("data:") {
                let data = payload.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    done = true;
                    break;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(delta) = v.pointer("/choices/0/delta") {
                        if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                            if !c.is_empty() && first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            res.content.push_str(c);
                        }
                        if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                            if !r.is_empty() && first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            res.reasoning_content.push_str(r);
                        }
                    }
                    extract_timings_and_usage(&v, &mut res);
                }
            }
        }
    }

    res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Synthesize decode tok/s for OpenAI-compatible servers (SGLang/vLLM) that report `usage` without llama.cpp `timings`
    if res.decode_tok_s.is_none() {
        if let Some(ct) = res.completion_tokens {
            if ct > 0 {
                let gen_s = first_token_at
                    .map(|ft| ft.elapsed().as_secs_f64())
                    .unwrap_or_else(|| res.elapsed_ms / 1000.0)
                    .max(0.005);
                res.decode_tok_s = Some(ct as f64 / gen_s);
            }
        }
    }
    Ok(res)
}

fn extract_timings_and_usage(v: &Value, res: &mut ChatStreamResult) {
    if let Some(t) = v.get("timings") {
        if let Some(pps) = t.get("prompt_per_second").and_then(|x| x.as_f64()) {
            res.prefill_tok_s = Some(pps);
        }
        if let Some(dps) = t.get("predicted_per_second").and_then(|x| x.as_f64()) {
            res.decode_tok_s = Some(dps);
        }
        if let Some(pn) = t.get("prompt_n").and_then(|x| x.as_u64()) {
            res.prompt_tokens = Some(pn as u32);
        }
        if let Some(cn) = t.get("predicted_n").and_then(|x| x.as_u64()) {
            res.completion_tokens = Some(cn as u32);
        }
    }
    if let Some(u) = v.get("usage") {
        if res.prompt_tokens.is_none() {
            res.prompt_tokens = u
                .get("prompt_tokens")
                .and_then(|x| x.as_u64())
                .map(|n| n as u32);
        }
        if res.completion_tokens.is_none() {
            res.completion_tokens = u
                .get("completion_tokens")
                .and_then(|x| x.as_u64())
                .map(|n| n as u32);
        }
    }
}

fn read_line_cancellable<R: BufRead>(
    reader: &mut R,
    cancel: &CancelHandle,
    deadline: Instant,
) -> Result<String, LlmError> {
    let mut line = String::new();
    loop {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(LlmError::Timeout(0));
        }
        match reader.read_line(&mut line) {
            Ok(0) => return Ok(line),
            Ok(_) => {
                if line.ends_with('\n') {
                    return Ok(line);
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(LlmError::Http(format!("socket read error: {e}"))),
        }
    }
}

fn read_exact_cancellable<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    cancel: &CancelHandle,
    deadline: Instant,
) -> Result<(), LlmError> {
    let mut read_so_far = 0;
    while read_so_far < buf.len() {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(LlmError::Timeout(0));
        }
        match reader.read(&mut buf[read_so_far..]) {
            Ok(0) => {
                return Err(LlmError::Http("unexpected EOF while reading HTTP chunk".into()));
            }
            Ok(n) => read_so_far += n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(LlmError::Http(format!("socket read error: {e}"))),
        }
    }
    Ok(())
}

fn read_http_chunk<R: BufRead>(
    reader: &mut R,
    cancel: &CancelHandle,
    deadline: Instant,
) -> Result<Option<Vec<u8>>, LlmError> {
    let size_line = read_line_cancellable(reader, cancel, deadline)?;
    let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
    if size_hex.is_empty() {
        return Ok(None);
    }
    let size = usize::from_str_radix(size_hex, 16)
        .map_err(|e| LlmError::Http(format!("invalid chunk size '{size_hex}': {e}")))?;
    if size == 0 {
        let _ = read_line_cancellable(reader, cancel, deadline);
        return Ok(None);
    }
    let mut data = vec![0u8; size];
    read_exact_cancellable(reader, &mut data, cancel, deadline)?;
    let mut crlf = [0u8; 2];
    read_exact_cancellable(reader, &mut crlf, cancel, deadline)?;
    Ok(Some(data))
}

fn read_body_text<R: BufRead>(
    reader: &mut R,
    is_chunked: bool,
    cancel: &CancelHandle,
    deadline: Instant,
) -> Result<String, LlmError> {
    if is_chunked {
        let mut out = Vec::new();
        while let Some(chunk) = read_http_chunk(reader, cancel, deadline)? {
            out.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    } else {
        let mut out = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            if cancel.is_cancelled() {
                return Err(LlmError::Cancelled);
            }
            if Instant::now() >= deadline {
                return Err(LlmError::Timeout(0));
            }
            match reader.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&tmp[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) => return Err(LlmError::Http(format!("body read failed: {e}"))),
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsed_endpoint_strips_trailing_v1_cleanly() {
        let ep = ParsedEndpoint::parse("http://127.0.0.1:8000/v1").unwrap();
        assert_eq!(ep.host, "127.0.0.1");
        assert_eq!(ep.port, 8000);
        assert_eq!(ep.base_path, "");
        assert_eq!(ep.url(), "http://127.0.0.1:8000");

        let ep2 = ParsedEndpoint::parse("http://localhost:11434/v1/").unwrap();
        assert_eq!(ep2.base_path, "");
        assert_eq!(ep2.port, 11434);
    }
}
