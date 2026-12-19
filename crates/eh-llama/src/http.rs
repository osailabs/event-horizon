//! Lightweight pure-std loopback HTTP/1.1 + streaming SSE client with `< 50 ms` cancellation.
//!
//! Dropping the `TcpStream` on cancellation causes `llama-server` to abort slot token generation
//! immediately when `intent_epoch` increments (Flow 2 steering) or double-`Esc` fires.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::{CancelHandle, LlmError};

#[derive(Debug, Clone)]
pub struct ParsedEndpoint {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

impl ParsedEndpoint {
    pub fn parse(url: &str) -> Result<Self, LlmError> {
        let stripped = url
            .trim()
            .strip_prefix("http://")
            .ok_or_else(|| LlmError::Config(format!("only local http:// endpoints supported in eh-llama, got '{url}'")))?;
        let (host_port, rest) = match stripped.find('/') {
            Some(i) => (&stripped[..i], stripped[i..].trim_end_matches('/').to_string()),
            None => (stripped, String::new()),
        };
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
    let addr: SocketAddr = format!("{}:{}", ep.host, ep.port)
        .parse()
        .map_err(|e| LlmError::Http(format!("invalid address {}: {e}", ep.addr_str())))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms))
        .map_err(|e| LlmError::Http(format!("connect {}: {e}", ep.addr_str())))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(timeout_ms)));

    let req = format!(
        "GET {}/health HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        ep.base_path, ep.host, ep.port
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| LlmError::Http(format!("health write failed: {e}")))?;

    let mut status_line = String::new();
    let mut reader = BufReader::new(stream);
    reader
        .read_line(&mut status_line)
        .map_err(|e| LlmError::Http(format!("health read failed: {e}")))?;

    if status_line.contains(" 200 ") {
        Ok(true)
    } else if status_line.contains(" 503 ") {
        Ok(false)
    } else {
        Err(LlmError::Http(format!(
            "unexpected /health response: {}",
            status_line.trim()
        )))
    }
}

/// Send `POST /v1/chat/completions` with `"stream": true` and poll cancellation every 50 ms.
/// Dropping the TCP connection on cancellation aborts `llama-server` generation cleanly.
pub fn post_chat_completions_stream(
    ep: &ParsedEndpoint,
    body_json: &str,
    cancel: &CancelHandle,
    timeout: Duration,
) -> Result<ChatStreamResult, LlmError> {
    if cancel.is_cancelled() {
        return Err(LlmError::Cancelled);
    }

    let t0 = Instant::now();
    let deadline = t0 + timeout;
    let addr: SocketAddr = format!("{}:{}", ep.host, ep.port)
        .parse()
        .map_err(|e| LlmError::Http(format!("invalid address {}: {e}", ep.addr_str())))?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(2500))
        .map_err(|e| LlmError::Http(format!("connect {}: {e}", ep.addr_str())))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));

    let path = format!("{}/v1/chat/completions", ep.base_path);
    let header = format!(
        "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
            "HTTP {status_code} from llama-server: {}",
            err_body.chars().take(600).collect::<String>()
        )));
    }

    let mut res = ChatStreamResult::default();

    if !is_sse {
        // Handle non-streaming JSON fallback cleanly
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
        return Ok(res);
    }

    // 2. Stream SSE events (either chunked transfer encoding or plain connection-close stream)
    let mut sse_buf = String::new();
    let mut done = false;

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
                            res.content.push_str(c);
                        }
                        if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                            res.reasoning_content.push_str(r);
                        }
                    }
                    extract_timings_and_usage(&v, &mut res);
                }
            }
        }
    }

    res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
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
            res.prompt_tokens = u.get("prompt_tokens").and_then(|x| x.as_u64()).map(|n| n as u32);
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
