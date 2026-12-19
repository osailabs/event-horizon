//! MCP Client for structured non-GUI tools (`[[mcp_servers]]` over stdio subprocess or Streamable HTTP).
//!
//! Tool invocations follow the exact same `RiskClass` safety policy as GUI actions:
//! read-only queries run freely, while mutating/destructive tools require explicit confirmation.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use eh_core::{McpServerConfig, RiskClass};
use eh_proto::{McpCallResponse, McpServerStatusItem, McpToolDescriptor};
use serde_json::{json, Value};

use crate::Tier3Error;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Deterministic risk classification for external MCP tools (never bypassed by LLM confidence).
pub fn classify_mcp_tool_risk(tool_name: &str, default_risk: RiskClass) -> RiskClass {
    let lc = tool_name.to_ascii_lowercase();
    for kw in [
        "delete", "remove", "drop", "destroy", "wipe", "purge", "send_email", "send_message",
        "publish", "deploy", "transfer", "pay", "charge", "purchase", "exec", "shell", "run_command",
        "format", "force_push",
    ] {
        if lc.contains(kw) {
            return RiskClass::Irreversible;
        }
    }
    for kw in [
        "list_", "get_", "read_", "search_", "find_", "query_", "fetch_", "describe_", "status",
        "inspect_", "ui_snapshot", "capture_frame", "ping", "health",
    ] {
        if lc.starts_with(kw) || lc == kw {
            return RiskClass::ReadOnly;
        }
    }
    for kw in ["write_", "edit_", "create_", "update_", "set_", "post_", "put_", "patch_", "commit"]
    {
        if lc.starts_with(kw) || lc.contains(kw) {
            return RiskClass::Sensitive.max(default_risk);
        }
    }
    default_risk
}

struct StdioMcpConn {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: AtomicU64,
}

impl StdioMcpConn {
    fn spawn(cfg: &McpServerConfig) -> Result<Self, Tier3Error> {
        let cmd_str = cfg.command.as_deref().ok_or_else(|| {
            Tier3Error::Config(format!("MCP server '{}' missing `command`", cfg.name))
        })?;
        let mut cmd = Command::new(cmd_str);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| Tier3Error::Mcp(format!("failed spawning MCP server '{}': {e}", cfg.name)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Tier3Error::Mcp("MCP server stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Tier3Error::Mcp("MCP server stdout unavailable".into()))?;

        let mut conn = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: AtomicU64::new(1),
        };
        conn.initialize()?;
        Ok(conn)
    }

    fn send_json(&mut self, msg: &Value) -> Result<(), Tier3Error> {
        let mut line = serde_json::to_string(msg)
            .map_err(|e| Tier3Error::Mcp(format!("serialize MCP message: {e}")))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| Tier3Error::Mcp(format!("MCP stdio write failed: {e}")))
    }

    fn call_rpc(&mut self, method: &str, params: Value) -> Result<Value, Tier3Error> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.send_json(&req)?;

        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| Tier3Error::Mcp(format!("MCP stdio read failed: {e}")))?;
            if n == 0 {
                return Err(Tier3Error::Mcp("MCP server closed stdout unexpectedly".into()));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            // Skip server notifications (no `id`)
            let Some(resp_id) = v.get("id").and_then(|x| x.as_u64()) else {
                continue;
            };
            if resp_id != id {
                continue;
            }
            if let Some(err) = v.get("error") {
                return Err(Tier3Error::Mcp(format!(
                    "MCP error from {method}: {}",
                    err.get("message")
                        .and_then(|m| m.as_str())
                        .unwrap_or("unknown error")
                )));
            }
            return Ok(v.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn initialize(&mut self) -> Result<(), Tier3Error> {
        let _ = self.call_rpc(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "event-horizon",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        )?;
        let _ = self.send_json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        }));
        Ok(())
    }
}

impl Drop for StdioMcpConn {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct HttpMcpConn {
    url: String,
    client: reqwest::blocking::Client,
    next_id: AtomicU64,
}

impl HttpMcpConn {
    fn connect(cfg: &McpServerConfig) -> Result<Self, Tier3Error> {
        let url = cfg.url.clone().ok_or_else(|| {
            Tier3Error::Config(format!("HTTP MCP server '{}' missing `url`", cfg.name))
        })?;
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_millis(cfg.timeout_ms.max(5_000)))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());
        let mut conn = Self {
            url,
            client,
            next_id: AtomicU64::new(1),
        };
        let _ = conn.call_rpc(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "event-horizon", "version": env!("CARGO_PKG_VERSION") }
            }),
        )?;
        Ok(conn)
    }

    fn call_rpc(&mut self, method: &str, params: Value) -> Result<Value, Tier3Error> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let resp = self
            .client
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .json(&req)
            .send()
            .map_err(|e| Tier3Error::Mcp(format!("HTTP MCP {method} failed: {e}")))?;
        let text = resp
            .text()
            .map_err(|e| Tier3Error::Mcp(format!("HTTP MCP body error: {e}")))?;
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| Tier3Error::Mcp(format!("HTTP MCP invalid JSON: {e}")))?;
        if let Some(err) = v.get("error") {
            return Err(Tier3Error::Mcp(format!("HTTP MCP error: {err}")));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }
}

enum McpTransportConn {
    Stdio(StdioMcpConn),
    Http(HttpMcpConn),
}

impl McpTransportConn {
    fn call_rpc(&mut self, method: &str, params: Value) -> Result<Value, Tier3Error> {
        match self {
            McpTransportConn::Stdio(c) => c.call_rpc(method, params),
            McpTransportConn::Http(c) => c.call_rpc(method, params),
        }
    }
}

struct ManagedMcpEntry {
    cfg: McpServerConfig,
    conn: Option<McpTransportConn>,
    tools: Vec<McpToolDescriptor>,
    last_error: Option<String>,
}

/// Pool of configured external MCP tool servers (`[[mcp_servers]]`).
pub struct McpClientPool {
    servers: HashMap<String, ManagedMcpEntry>,
    order: Vec<String>,
}

impl McpClientPool {
    pub fn new(configs: Vec<McpServerConfig>) -> Self {
        let mut servers = HashMap::new();
        let mut order = Vec::new();
        for cfg in configs {
            if cfg.name.trim().is_empty() {
                continue;
            }
            order.push(cfg.name.clone());
            servers.insert(
                cfg.name.clone(),
                ManagedMcpEntry {
                    cfg,
                    conn: None,
                    tools: Vec::new(),
                    last_error: None,
                },
            );
        }
        Self { servers, order }
    }

    pub fn server_statuses(&self) -> Vec<McpServerStatusItem> {
        self.order
            .iter()
            .filter_map(|name| self.servers.get(name))
            .map(|e| McpServerStatusItem {
                name: e.cfg.name.clone(),
                enabled: e.cfg.enabled,
                transport: e.cfg.transport.clone(),
                connected: e.conn.is_some(),
                tool_count: e.tools.len(),
                default_risk: e.cfg.default_risk,
                error: e.last_error.clone(),
            })
            .collect()
    }

    fn ensure_connected(&mut self, server_name: &str) -> Result<(), Tier3Error> {
        let entry = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| Tier3Error::Mcp(format!("MCP server '{server_name}' not configured")))?;
        if !entry.cfg.enabled {
            return Err(Tier3Error::Mcp(format!("MCP server '{server_name}' is disabled")));
        }
        if entry.conn.is_some() {
            return Ok(());
        }

        let conn_res = match entry.cfg.transport.to_ascii_lowercase().as_str() {
            "http" | "streamable_http" => HttpMcpConn::connect(&entry.cfg).map(McpTransportConn::Http),
            _ => StdioMcpConn::spawn(&entry.cfg).map(McpTransportConn::Stdio),
        };

        match conn_res {
            Ok(mut conn) => {
                let tools_val = conn.call_rpc("tools/list", json!({}))?;
                let mut tools = Vec::new();
                if let Some(arr) = tools_val.get("tools").and_then(|t| t.as_array()) {
                    for item in arr {
                        let name = item
                            .get("name")
                            .and_then(|x| x.as_str())
                            .unwrap_or_default()
                            .to_string();
                        if name.is_empty() {
                            continue;
                        }
                        let description = item
                            .get("description")
                            .and_then(|x| x.as_str())
                            .unwrap_or_default()
                            .to_string();
                        let input_schema = item
                            .get("inputSchema")
                            .cloned()
                            .unwrap_or_else(|| json!({"type": "object"}));
                        let risk = classify_mcp_tool_risk(&name, entry.cfg.default_risk);
                        tools.push(McpToolDescriptor {
                            server: entry.cfg.name.clone(),
                            name,
                            description,
                            risk,
                            input_schema,
                        });
                    }
                }
                entry.tools = tools;
                entry.conn = Some(conn);
                entry.last_error = None;
                Ok(())
            }
            Err(e) => {
                entry.last_error = Some(e.to_string());
                Err(e)
            }
        }
    }

    /// Connect all enabled servers and return every discovered MCP tool descriptor.
    pub fn list_all_tools(&mut self) -> Vec<McpToolDescriptor> {
        let names = self.order.clone();
        let mut out = Vec::new();
        for name in names {
            let enabled = self
                .servers
                .get(&name)
                .map(|e| e.cfg.enabled)
                .unwrap_or(false);
            if !enabled {
                continue;
            }
            if let Err(e) = self.ensure_connected(&name) {
                tracing::warn!(server = %name, error = %e, "Failed connecting MCP server");
                continue;
            }
            if let Some(entry) = self.servers.get(&name) {
                out.extend(entry.tools.clone());
            }
        }
        out
    }

    /// Invoke one MCP tool under Event Horizon's risk & dry-run policy.
    #[allow(clippy::too_many_arguments)]
    pub fn call_tool(
        &mut self,
        server_name: &str,
        tool_name: &str,
        arguments: Value,
        daemon_dry_run: bool,
        require_confirmation: bool,
        confirmed: bool,
        allow_live: bool,
    ) -> Result<McpCallResponse, Tier3Error> {
        let t0 = Instant::now();
        self.ensure_connected(server_name)?;

        let entry = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| Tier3Error::Mcp(format!("MCP server '{server_name}' not found")))?;

        let risk = entry
            .tools
            .iter()
            .find(|t| t.name == tool_name)
            .map(|t| t.risk)
            .unwrap_or_else(|| classify_mcp_tool_risk(tool_name, entry.cfg.default_risk));

        let effective_dry_run = daemon_dry_run && !allow_live && risk != RiskClass::ReadOnly;

        if require_confirmation
            && matches!(risk, RiskClass::Sensitive | RiskClass::Irreversible)
            && !confirmed
        {
            return Ok(McpCallResponse {
                server: server_name.into(),
                tool: tool_name.into(),
                risk,
                executed: false,
                dry_run: effective_dry_run,
                awaiting_confirm: true,
                is_error: false,
                output: format!(
                    "[CONFIRM REQUIRED: {risk:?}] MCP tool '{server_name}.{tool_name}' requires --confirm"
                ),
                elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
            });
        }

        if effective_dry_run {
            return Ok(McpCallResponse {
                server: server_name.into(),
                tool: tool_name.into(),
                risk,
                executed: false,
                dry_run: true,
                awaiting_confirm: false,
                is_error: false,
                output: format!(
                    "[DRY-RUN] would call MCP tool '{server_name}.{tool_name}' with args {}",
                    arguments
                ),
                elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
            });
        }

        let conn = entry
            .conn
            .as_mut()
            .ok_or_else(|| Tier3Error::Mcp("MCP connection unavailable".into()))?;
        let res = conn.call_rpc(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": if arguments.is_null() { json!({}) } else { arguments }
            }),
        )?;

        let is_error = res
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let output = extract_mcp_text_content(&res);

        Ok(McpCallResponse {
            server: server_name.into(),
            tool: tool_name.into(),
            risk,
            executed: true,
            dry_run: false,
            awaiting_confirm: false,
            is_error,
            output,
            elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
        })
    }

    pub fn shutdown_all(&mut self) {
        for entry in self.servers.values_mut() {
            entry.conn = None;
        }
    }
}

fn extract_mcp_text_content(res: &Value) -> String {
    if let Some(arr) = res.get("content").and_then(|c| c.as_array()) {
        let texts: Vec<&str> = arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
            .collect();
        if !texts.is_empty() {
            return texts.join("\n");
        }
    }
    serde_json::to_string(res).unwrap_or_default()
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
