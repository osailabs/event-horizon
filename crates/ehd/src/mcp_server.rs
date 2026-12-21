//! Event Horizon MCP Server (`ehd --mcp-stdio`) speaking JSON-RPC 2.0 over stdin/stdout.
//!
//! Exposes `ui_snapshot`, `capture_frame` (with optional redacted PNG image output for multimodal
//! frontier models like Gemini Helium over AGY ACP!), `execute_action`, `launch_app`,
//! `window_control`, `steer_session`, `get_status`, `list_windows`, and `abort_session`—every
//! single call gated by `eh-safety`, live accessibility staleness checks, dry-run mode, and the
//! global double-`Esc` kill switch.

use std::io::{BufRead, BufReader, Write};
#[cfg(windows)]
use std::time::Duration;

use eh_control::Controller;
use eh_core::{Action, EventHorizonConfig, MouseButton, ScrollUnit, WindowOp};
use eh_os::OsBackend;
use eh_proto::{
    methods, CaptureFrameParams, DomSnapshotParams, ExecuteActionParams, RpcRequest, RpcResponse,
    SessionSteerParams,
};
use serde_json::{json, Value};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

enum McpBackend {
    Embedded(Box<Controller>),
    PipeBridge(String),
}

impl McpBackend {
    fn invoke_eh_rpc(&mut self, method: &str, params: Value) -> Result<Value, String> {
        match self {
            McpBackend::Embedded(ctrl) => dispatch_embedded(ctrl, method, params),
            McpBackend::PipeBridge(pipe) => call_pipe_sync(pipe, method, params),
        }
    }
}

fn dispatch_embedded(ctrl: &mut Controller, method: &str, params: Value) -> Result<Value, String> {
    match method {
        methods::DOM_SNAPSHOT => {
            let p: DomSnapshotParams = if params.is_null() {
                DomSnapshotParams {
                    max_elements: None,
                    timeout_ms: None,
                }
            } else {
                serde_json::from_value(params).map_err(|e| format!("invalid params: {e}"))?
            };
            let snap = ctrl
                .snapshot_dom(p.max_elements, p.timeout_ms)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(snap).map_err(|e| e.to_string())
        }
        methods::LIST_WINDOWS => {
            let wins = ctrl.list_windows();
            serde_json::to_value(wins).map_err(|e| e.to_string())
        }
        methods::CAPTURE_FRAME => {
            let p: CaptureFrameParams = if params.is_null() {
                CaptureFrameParams::default()
            } else {
                serde_json::from_value(params).map_err(|e| format!("invalid params: {e}"))?
            };
            let res = ctrl.capture_frame(p).map_err(|e| e.to_string())?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        methods::ACTION_EXECUTE => {
            let p: ExecuteActionParams =
                serde_json::from_value(params).map_err(|e| format!("invalid action params: {e}"))?;
            let res = ctrl.execute_action(p).map_err(|e| e.to_string())?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        methods::SESSION_STEER => {
            let p: SessionSteerParams =
                serde_json::from_value(params).map_err(|e| format!("invalid steer params: {e}"))?;
            let (resp, _) = ctrl.steer_session(p);
            serde_json::to_value(resp).map_err(|e| e.to_string())
        }
        methods::STATUS => {
            let st = ctrl.status();
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        methods::STATS => {
            let st = ctrl.stats();
            serde_json::to_value(st).map_err(|e| e.to_string())
        }
        methods::SESSION_ABORT => {
            let reason = params
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("mcp abort_session");
            let ep = ctrl.abort_now(reason);
            Ok(json!({ "abortEpoch": ep }))
        }
        other => Err(format!("unsupported embedded method: {other}")),
    }
}

fn call_pipe_sync(pipe_name: &str, method: &str, params: Value) -> Result<Value, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime error: {e}"))?;
    rt.block_on(async {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};

        #[cfg(windows)]
        let stream = {
            use tokio::net::windows::named_pipe::ClientOptions;
            let mut client = None;
            let mut last_err = String::new();
            for _ in 0..10 {
                match ClientOptions::new().open(pipe_name) {
                    Ok(c) => {
                        client = Some(c);
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        if e.raw_os_error() == Some(231) {
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        } else {
                            break;
                        }
                    }
                }
            }
            client.ok_or_else(|| {
                format!("failed connecting to ehd at {pipe_name}: {last_err} (start `ehd` or pass `--standalone`)")
            })?
        };

        #[cfg(not(windows))]
        let stream = tokio::net::UnixStream::connect(pipe_name)
            .await
            .map_err(|e| format!("failed connecting to ehd at {pipe_name}: {e}"))?;

        let req = RpcRequest::new(1, method, params);
        let mut payload = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        payload.push('\n');

        let (reader, mut writer) = tokio::io::split(stream);
        writer
            .write_all(payload.as_bytes())
            .await
            .map_err(|e| format!("IPC write failed: {e}"))?;
        writer.flush().await.map_err(|e| format!("IPC flush failed: {e}"))?;

        let mut line = String::new();
        let mut br = TokioBufReader::new(reader);
        br.read_line(&mut line)
            .await
            .map_err(|e| format!("IPC read failed: {e}"))?;

        let resp: RpcResponse = serde_json::from_str(line.trim())
            .map_err(|e| format!("invalid daemon response: {e}"))?;
        if let Some(err) = resp.error {
            return Err(format!("RPC error {}: {}", err.code, err.message));
        }
        Ok(resp.result.unwrap_or(Value::Null))
    })
}

fn mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "ui_snapshot",
                "description": "Capture the active foreground window's compact #1..#N accessibility DOM snapshot (redacts sensitive password fields and blocks excluded apps).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "maxElements": { "type": "integer", "minimum": 1, "maximum": 300 },
                        "timeoutMs": { "type": "integer", "minimum": 20, "maximum": 5000 }
                    }
                }
            },
            {
                "name": "capture_frame",
                "description": "Capture the active window or primary monitor. Set includeImage=true to receive a privacy-redacted PNG screenshot image block directly (great for visual grounding).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "activeWindowOnly": { "type": "boolean", "default": false },
                        "sinceHash": { "type": "integer" },
                        "includeImage": { "type": "boolean", "default": true },
                        "maxDim": { "type": "integer", "minimum": 384, "maximum": 1920 }
                    }
                }
            },
            {
                "name": "click",
                "description": "Click the desktop at exact screen pixel coordinates (x, y) matching capture_frame width x height.",
                "inputSchema": {
                    "type": "object",
                    "required": ["x", "y"],
                    "properties": {
                        "x": { "type": "integer" },
                        "y": { "type": "integer" },
                        "button": { "type": "string", "enum": ["left", "right", "middle"], "default": "left" },
                        "count": { "type": "integer", "minimum": 1, "maximum": 3, "default": 1 }
                    }
                }
            },
            {
                "name": "type_text",
                "description": "Type Unicode text into the currently focused control; optionally press Enter when submit=true.",
                "inputSchema": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": { "type": "string" },
                        "submit": { "type": "boolean", "default": false }
                    }
                }
            },
            {
                "name": "press_keys",
                "description": "Send a keyboard shortcut or key press (e.g. [\"ctrl\", \"l\"], [\"enter\"], [\"alt\", \"tab\"]).",
                "inputSchema": {
                    "type": "object",
                    "required": ["keys"],
                    "properties": {
                        "keys": { "type": "array", "items": { "type": "string" } }
                    }
                }
            },
            {
                "name": "scroll",
                "description": "Scroll vertically (positive dy = down, negative dy = up) and/or horizontally, optionally moving to (x, y) first.",
                "inputSchema": {
                    "type": "object",
                    "required": ["dy"],
                    "properties": {
                        "dy": { "type": "integer" },
                        "dx": { "type": "integer", "default": 0 },
                        "x": { "type": "integer" },
                        "y": { "type": "integer" }
                    }
                }
            },
            {
                "name": "execute_action",
                "description": "Execute one canonical Event Horizon GUI action tagged with `kind` (e.g. {\"kind\":\"pointer_click\",\"x\":100,\"y\":200,\"button\":\"left\"}, {\"kind\":\"press\",\"snapshotId\":1,\"elementId\":4}, {\"kind\":\"key_chord\",\"keys\":[\"ctrl\",\"t\"]}, {\"kind\":\"type_text\",\"text\":\"hello\"}).",
                "inputSchema": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": { "type": "object" },
                        "tier": { "type": "integer", "default": 3 },
                        "confidence": { "type": "number", "default": 0.9 },
                        "confirmed": { "type": "boolean", "default": false },
                        "allowLive": { "type": "boolean", "default": true }
                    }
                }
            },
            {
                "name": "launch_app",
                "description": "Launch an installed desktop application natively by name (e.g. 'Settings', 'Firefox', 'Files', 'Calculator', 'VS Code', 'Terminal') without typing into a menu.",
                "inputSchema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string" },
                        "allowLive": { "type": "boolean", "default": true }
                    }
                }
            },
            {
                "name": "window_control",
                "description": "Focus, minimize, maximize, restore, or close the active window or a matching open desktop window by app/title.",
                "inputSchema": {
                    "type": "object",
                    "required": ["op"],
                    "properties": {
                        "op": { "type": "string", "enum": ["focus", "minimize", "maximize", "restore", "close"] },
                        "target": { "type": "string" },
                        "allowLive": { "type": "boolean", "default": true }
                    }
                }
            },
            {
                "name": "steer_session",
                "description": "Inject a live steering nudge into an active Event Horizon guided/autonomous session, bumping intent_epoch to cancel stale decodes.",
                "inputSchema": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": { "type": "string" },
                        "allowLive": { "type": "boolean", "default": false }
                    }
                }
            },
            {
                "name": "get_status",
                "description": "Return Event Horizon daemon status (phase, dryRun, abortEpoch, intentEpoch, activeWindow, actionsRecorded) and latency stats.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "list_windows",
                "description": "Return all visible open top-level desktop windows (app, title, pid, bounds) plus the active foreground window.",
                "inputSchema": { "type": "object", "properties": {} }
            },
            {
                "name": "abort_session",
                "description": "Immediately trigger Event Horizon's global kill switch, release all held inputs, and abort active sessions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "reason": { "type": "string" }
                    }
                }
            }
        ]
    })
}

fn handle_tool_call(backend: &mut McpBackend, params: &Value) -> Value {
    let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    if tool_name == "capture_frame" {
        let mut p = args;
        if let Some(obj) = p.as_object_mut() {
            obj.entry("includeImage").or_insert_with(|| json!(true));
            obj.entry("maxDim").or_insert_with(|| json!(1920));
        }
        return match backend.invoke_eh_rpc(methods::CAPTURE_FRAME, p) {
            Ok(mut val) => {
                let img_b64 = val
                    .as_object_mut()
                    .and_then(|o| o.remove("imagePngBase64"))
                    .and_then(|v| v.as_str().map(|s| s.to_string()));
                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
                })];
                if let Some(b64) = img_b64 {
                    content.push(json!({
                        "type": "image",
                        "data": b64,
                        "mimeType": "image/png"
                    }));
                }
                json!({
                    "content": content,
                    "isError": false
                })
            }
            Err(msg) => json!({
                "content": [{ "type": "text", "text": msg }],
                "isError": true
            }),
        };
    }

    let res: Result<Value, String> = match tool_name {
        "ui_snapshot" => backend.invoke_eh_rpc(methods::DOM_SNAPSHOT, args),
        "click" => {
            let x = args.get("x").and_then(|v| v.as_i64()).map(|n| n as i32);
            let y = args.get("y").and_then(|v| v.as_i64()).map(|n| n as i32);
            match (x, y) {
                (Some(x), Some(y)) => {
                    let button = match args
                        .get("button")
                        .and_then(|v| v.as_str())
                        .unwrap_or("left")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "right" => MouseButton::Right,
                        "middle" => MouseButton::Middle,
                        _ => MouseButton::Left,
                    };
                    let count = args
                        .get("count")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1)
                        .clamp(1, 3) as u8;
                    let p = serde_json::to_value(ExecuteActionParams {
                        action: Action::PointerClick {
                            x,
                            y,
                            button,
                            count,
                        },
                        tier: 3,
                        confidence: 0.95,
                        confirmed: false,
                        allow_live: true,
                        from_agent: true,
                    })
                    .unwrap();
                    backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
                }
                _ => Err("click requires integer 'x' and 'y'".into()),
            }
        }
        "type_text" => {
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let submit = args
                .get("submit")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let p = serde_json::to_value(ExecuteActionParams {
                action: Action::TypeText { text },
                tier: 3,
                confidence: 0.95,
                confirmed: false,
                allow_live: true,
                from_agent: true,
            })
            .unwrap();
            let out = backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p);
            if out.is_ok() && submit {
                let enter_p = serde_json::to_value(ExecuteActionParams {
                    action: Action::KeyChord {
                        keys: vec!["enter".into()],
                    },
                    tier: 3,
                    confidence: 0.95,
                    confirmed: false,
                    allow_live: true,
                    from_agent: true,
                })
                .unwrap();
                let _ = backend.invoke_eh_rpc(methods::ACTION_EXECUTE, enter_p);
            }
            out
        }
        "press_keys" => {
            let keys: Vec<String> = args
                .get("keys")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if keys.is_empty() {
                Err("press_keys requires non-empty 'keys' array".into())
            } else {
                let p = serde_json::to_value(ExecuteActionParams {
                    action: Action::KeyChord { keys },
                    tier: 3,
                    confidence: 0.95,
                    confirmed: false,
                    allow_live: true,
                    from_agent: true,
                })
                .unwrap();
                backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
            }
        }
        "scroll" => {
            let dy = args.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let dx = args.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let at = match (
                args.get("x").and_then(|v| v.as_i64()),
                args.get("y").and_then(|v| v.as_i64()),
            ) {
                (Some(x), Some(y)) => Some((x as i32, y as i32)),
                _ => None,
            };
            let p = serde_json::to_value(ExecuteActionParams {
                action: Action::Scroll {
                    dx,
                    dy,
                    unit: ScrollUnit::Line,
                    at,
                    modifiers: vec![],
                },
                tier: 3,
                confidence: 0.95,
                confirmed: false,
                allow_live: true,
                from_agent: true,
            })
            .unwrap();
            backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
        }
        "execute_action" => {
            let mut p = args;
            if let Some(obj) = p.as_object_mut() {
                obj.entry("tier").or_insert_with(|| json!(3));
                obj.entry("confidence").or_insert_with(|| json!(0.9));
                obj.entry("allowLive").or_insert_with(|| json!(true));
                obj.entry("fromAgent").or_insert_with(|| json!(true));
            }
            backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
        }
        "launch_app" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let allow_live = args
                .get("allowLive")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if query.is_empty() {
                Err("launch_app requires non-empty 'query'".into())
            } else {
                let p = serde_json::to_value(ExecuteActionParams {
                    action: Action::LaunchApp { query },
                    tier: 3,
                    confidence: 0.95,
                    confirmed: false,
                    allow_live,
                    from_agent: true,
                })
                .unwrap();
                backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
            }
        }
        "window_control" => {
            let op_str = args
                .get("op")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let op = match op_str.as_str() {
                "focus" => Ok(WindowOp::Focus),
                "minimize" => Ok(WindowOp::Minimize),
                "maximize" => Ok(WindowOp::Maximize),
                "restore" => Ok(WindowOp::Restore),
                "close" => Ok(WindowOp::Close),
                other => Err(format!("invalid window_control op: '{other}'")),
            };
            match op {
                Ok(op) => {
                    let target = args
                        .get("target")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .filter(|s| !s.is_empty());
                    let allow_live = args
                        .get("allowLive")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let p = serde_json::to_value(ExecuteActionParams {
                        action: Action::WindowControl { op, target },
                        tier: 3,
                        confidence: 0.95,
                        confirmed: false,
                        allow_live,
                        from_agent: true,
                    })
                    .unwrap();
                    backend.invoke_eh_rpc(methods::ACTION_EXECUTE, p)
                }
                Err(e) => Err(e),
            }
        }
        "steer_session" => backend.invoke_eh_rpc(methods::SESSION_STEER, args),
        "get_status" => {
            let st = backend.invoke_eh_rpc(methods::STATUS, json!({}));
            let stats = backend.invoke_eh_rpc(methods::STATS, json!({})).ok();
            st.map(|s| json!({ "status": s, "stats": stats }))
        }
        "list_windows" => {
            let wins = backend.invoke_eh_rpc(methods::LIST_WINDOWS, json!({}));
            let active = backend
                .invoke_eh_rpc(methods::STATUS, json!({}))
                .ok()
                .and_then(|s| s.get("activeWindow").cloned())
                .unwrap_or(Value::Null);
            match wins {
                Ok(list) => Ok(json!({ "activeWindow": active, "windows": list })),
                Err(_) => Ok(json!({
                    "activeWindow": active,
                    "windows": if active.is_null() { vec![] } else { vec![active] }
                })),
            }
        }
        "abort_session" => backend.invoke_eh_rpc(methods::SESSION_ABORT, args),
        other => Err(format!("unknown Event Horizon MCP tool: '{other}'")),
    };

    match res {
        Ok(val) => json!({
            "content": [{
                "type": "text",
                "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
            }],
            "isError": false
        }),
        Err(msg) => json!({
            "content": [{
                "type": "text",
                "text": msg
            }],
            "isError": true
        }),
    }
}

/// Entry point for `ehd --mcp-stdio [--standalone] [--mock] [--pipe ...]`.
pub fn run_mcp_stdio_server(
    cfg: EventHorizonConfig,
    pipe_name: String,
    use_mock: bool,
    standalone: bool,
    no_overlay: bool,
) -> Result<(), String> {
    let _kill_switch = if (standalone || use_mock) && !use_mock {
        eh_safety::spawn_kill_switch_watchdog(cfg.safety.kill_switch_window_ms).ok()
    } else {
        None
    };

    let mut backend = if standalone || use_mock {
        let os: Box<dyn OsBackend> = if use_mock {
            Box::new(eh_os::mock::MockOsBackend::new())
        } else {
            eh_os::create_default_backend().map_err(|e| e.to_string())?
        };
        let mut cfg = cfg;
        if no_overlay {
            cfg.overlay.enabled = false;
        }
        let overlay = eh_overlay::create_default_overlay(cfg.overlay.clone(), use_mock || no_overlay);
        McpBackend::Embedded(Box::new(Controller::with_overlay(os, overlay, cfg)))
    } else {
        McpBackend::PipeBridge(pipe_name)
    };

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("MCP stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = writeln!(writer, "{err}");
                let _ = writer.flush();
                continue;
            }
        };

        let Some(id) = msg.get("id").cloned() else {
            continue;
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "event-horizon",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": mcp_tools_list()
            }),
            "tools/call" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": handle_tool_call(&mut backend, &params)
            }),
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("MCP method not found: {other}") }
            }),
        };

        let out = serde_json::to_string(&response).map_err(|e| e.to_string())?;
        writeln!(writer, "{out}").map_err(|e| format!("MCP stdout write error: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("MCP stdout flush error: {e}"))?;
    }

    Ok(())
}
