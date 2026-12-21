//! `eh-tier3`: External Tier 3 intelligence adapters for Event Horizon:
//! - `openai`: OpenAI-compatible HTTP/HTTPS provider with strict privacy/screenshot opt-in.
//! - `mcp_client`: MCP Client (`stdio` subprocess & Streamable HTTP) gated by `RiskClass`.
//! - `acp`: Agent Client Protocol (ACP) stdio client with `session/request_permission` mapped into
//!   Event Horizon's `AwaitingConfirm` gate and `session/cancel` tied to `CancelHandle` / double-`Esc`.

pub mod acp;
pub mod mcp_client;
pub mod openai;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Tier3Error {
    #[error("Tier 3 external provider/agent is disabled in configuration")]
    Disabled,
    #[error("configuration error: {0}")]
    Config(String),
    #[error("privacy policy blocked request: {0}")]
    PrivacyBlocked(String),
    #[error("HTTP provider error: {0}")]
    Http(String),
    #[error("MCP client error: {0}")]
    Mcp(String),
    #[error("ACP client error: {0}")]
    Acp(String),
    #[error("invalid external response payload: {0}")]
    InvalidOutput(String),
    #[error("Tier 3 operation cancelled by steering or kill switch")]
    Cancelled,
}

/// Returns true only for loopback local URLs (`http://127.0.0.1...`, `http://localhost...`, `[::1]`).
pub fn is_local_url(url: &str) -> bool {
    let lc = url.trim().to_ascii_lowercase();
    lc.starts_with("http://127.0.0.1")
        || lc.starts_with("http://localhost")
        || lc.starts_with("http://[::1]")
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use eh_core::{
        Action, AcpAgentConfig, DirtyTileMask, McpServerConfig, PrivacyConfig, Rect, RiskClass,
        Tier3ProviderConfig, UiSnapshot, VisionFallbackMode, WindowInfo,
    };
    use eh_llama::{CancelHandle, LlmActionRequest};
    use eh_os::CapturedFrame;
    use serde_json::json;

    use crate::acp::{AcpClient, AcpObserver, AcpPermissionDecision};
    use crate::mcp_client::{classify_mcp_tool_risk, McpClientPool};
    use crate::openai::OpenAiCompatProvider;

    #[test]
    fn openai_adapter_enforces_cloud_screenshot_privacy_and_parses_canonical_actions() {
        // 1. Privacy gate check for non-loopback cloud URL
        let cloud_cfg = Tier3ProviderConfig {
            enabled: true,
            name: "cloud-test".into(),
            base_url: "https://api.openai.com/v1".into(),
            api_key_env: String::new(),
            model: "gpt-4.1-mini".into(),
            supports_vision: true,
            supports_json_schema: true,
            allow_screenshots: true,
            timeout_ms: 5_000,
            max_tokens: 256,
        };
        let priv_default = PrivacyConfig::default(); // allow_cloud_screenshots = false!
        let cloud_prov = OpenAiCompatProvider::new(cloud_cfg.clone(), priv_default, vec!["1Password".into()]);
        assert!(!cloud_prov.screenshots_permitted());

        let priv_optin = PrivacyConfig {
            allow_cloud_screenshots: true,
            redact_sensitive_fields: true,
        };
        let cloud_prov_optin = OpenAiCompatProvider::new(cloud_cfg, priv_optin, vec!["1Password".into()]);
        assert!(cloud_prov_optin.screenshots_permitted());

        // 2. Real loopback HTTP mock OpenAI server end-to-end test
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let saw_image = Arc::new(AtomicBool::new(false));
        let saw_image_bg = Arc::clone(&saw_image);

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let mut buf = vec![0u8; 32 * 1024];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req_text = String::from_utf8_lossy(&buf[..n]);
            if req_text.contains("data:image/png;base64,") {
                saw_image_bg.store(true, Ordering::SeqCst);
            }
            let resp_body = json!({
                "id": "chatcmpl-mock",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "{\"decision\":\"actions\",\"confidence\":0.94,\"rationale\":\"press explorer\",\"actions\":[{\"kind\":\"press\",\"elementId\":1}]}"
                    }
                }],
                "usage": { "prompt_tokens": 120, "completion_tokens": 28 }
            })
            .to_string();
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(http.as_bytes());
        });

        let local_cfg = Tier3ProviderConfig {
            enabled: true,
            name: "mock-local-t3".into(),
            base_url: format!("http://{addr}/v1"),
            api_key_env: String::new(),
            model: "test-model".into(),
            supports_vision: true,
            supports_json_schema: true,
            allow_screenshots: false, // explicitly off -> screenshot MUST be blocked!
            timeout_ms: 5_000,
            max_tokens: 256,
        };
        let prov = OpenAiCompatProvider::new(local_cfg, PrivacyConfig::default(), vec!["1Password".into()]);
        let req = LlmActionRequest {
            session_id: 1,
            intent_epoch: 1,
            state_seq: 1,
            abort_epoch: eh_safety::abort_epoch(),
            goal: "open explorer".into(),
            utterance: None,
            constraints: vec![],
            history: vec![],
            snapshot: Some(UiSnapshot {
                snapshot_id: 7,
                window: WindowInfo {
                    id: "w1".into(),
                    pid: 1,
                    app: "Code".into(),
                    title: "VS Code".into(),
                    bounds: Rect { x: 0, y: 0, w: 1280, h: 720 },
                    is_elevated: false,
                },
                elements: vec![],
                truncated: false,
                dom_opaque: true,
                hash: "h".into(),
                elapsed_ms: 1.0,
            }),
            frame: Some(CapturedFrame {
                width: 64,
                height: 64,
                bounds: Rect { x: 0, y: 0, w: 64, h: 64 },
                frame_hash: 1,
                dirty_mask: DirtyTileMask::default(),
                bgra: vec![128u8; 64 * 64 * 4],
                elapsed_ms: 0.5,
            }),
            vision_mode: VisionFallbackMode::Clean,
            opaque_use_som: false,
            failed_actions: vec![],
            retry_temp_bump: 0,
        };

        let out = prov.plan_action(&req, &CancelHandle::never()).unwrap();
        srv.join().unwrap();

        assert!(out.vision_blocked_by_privacy);
        assert!(!out.used_vision);
        assert!(!saw_image.load(Ordering::SeqCst));
        assert_eq!(out.actions[0], Action::Press { snapshot_id: 7, element_id: 1 });
    }

    #[test]
    fn mcp_tool_risk_classifier_enforces_readonly_vs_irreversible() {
        assert_eq!(classify_mcp_tool_risk("list_files", RiskClass::Sensitive), RiskClass::ReadOnly);
        assert_eq!(classify_mcp_tool_risk("write_file", RiskClass::Reversible), RiskClass::Sensitive);
        assert_eq!(classify_mcp_tool_risk("delete_repo", RiskClass::ReadOnly), RiskClass::Irreversible);
    }

    #[test]
    fn mcp_client_and_acp_client_work_over_real_stdio_subprocesses() {
        let py_bin = if std::process::Command::new("python3").arg("--version").output().is_ok() {
            "python3"
        } else if std::process::Command::new("python").arg("--version").output().is_ok() {
            "python"
        } else {
            return;
        };

        // 1. Real stdio MCP server subprocess test
        let mcp_py = r#"
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m = msg.get("method")
    rid = msg.get("id")
    if rid is None: continue
    if m == "initialize":
        out = {"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"mock-mcp","version":"0.1"}}}
    elif m == "tools/list":
        out = {"jsonrpc":"2.0","id":rid,"result":{"tools":[
            {"name":"get_weather","description":"read weather","inputSchema":{"type":"object"}},
            {"name":"delete_everything","description":"danger","inputSchema":{"type":"object"}}
        ]}}
    elif m == "tools/call":
        name = msg["params"]["name"]
        out = {"jsonrpc":"2.0","id":rid,"result":{"content":[{"type":"text","text":f"ran:{name}"}],"isError":False}}
    else:
        out = {"jsonrpc":"2.0","id":rid,"error":{"code":-32601,"message":"unknown"}}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
"#;
        let mut pool = McpClientPool::new(vec![McpServerConfig {
            name: "demo".into(),
            enabled: true,
            transport: "stdio".into(),
            command: Some(py_bin.into()),
            args: vec!["-u".into(), "-c".into(), mcp_py.into()],
            env: Default::default(),
            url: None,
            default_risk: RiskClass::Sensitive,
            timeout_ms: 5_000,
        }]);
        let tools = pool.list_all_tools();
        assert_eq!(tools.len(), 2);

        // ReadOnly tool runs immediately even in daemon dry_run mode
        let r_ro = pool
            .call_tool("demo", "get_weather", json!({"city": "NYC"}), true, true, false, false)
            .unwrap();
        assert!(r_ro.executed);
        assert_eq!(r_ro.output, "ran:get_weather");

        // When require_confirmation is enabled, Irreversible tool pauses for confirmation
        let r_del = pool
            .call_tool("demo", "delete_everything", json!({}), false, true, false, true)
            .unwrap();
        assert!(!r_del.executed);
        assert!(r_del.awaiting_confirm);
        assert_eq!(r_del.risk, RiskClass::Irreversible);

        // When require_confirmation is false (default pilot mode), tool executes directly!
        let r_del_direct = pool
            .call_tool("demo", "delete_everything", json!({}), false, false, false, false)
            .unwrap();
        assert!(r_del_direct.executed);
        assert!(!r_del_direct.awaiting_confirm);
        assert_eq!(r_del_direct.output, "ran:delete_everything");
        pool.shutdown_all();

        // 2. Real stdio ACP agent subprocess test (initialize -> session/new -> session/prompt
        //    -> session/update -> session/request_permission -> approve -> end_turn)
        let acp_py = r#"
import sys, json
def send(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m = msg.get("method")
    rid = msg.get("id")
    if rid is None: continue
    if m == "initialize":
        send({"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":True}}})
    elif m == "session/new":
        mcps = msg.get("params", {}).get("mcpServers", [])
        assert len(mcps) == 1 and mcps[0]["name"] == "event-horizon"
        send({"jsonrpc":"2.0","id":rid,"result":{"sessionId":"acp-sess-1"}})
    elif m == "session/prompt":
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"acp-sess-1","update":{"content":{"type":"text","text":"Analyzing desktop state..."}}}})
        send({"jsonrpc":"2.0","id":9001,"method":"session/request_permission","params":{
            "sessionId":"acp-sess-1",
            "toolCall":{"title":"Click Settings button","kind":"edit"},
            "options":[{"optionId":"allow_once","name":"Allow once","kind":"allow_once"},{"optionId":"reject_once","name":"Reject","kind":"reject_once"}]
        }})
        perm_line = sys.stdin.readline().strip()
        perm_resp = json.loads(perm_line)
        chosen = perm_resp["result"]["outcome"].get("optionId", "none")
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"acp-sess-1","update":{"content":{"type":"text","text":f"Permission outcome: {chosen}"}}}})
        send({"jsonrpc":"2.0","id":rid,"result":{"stopReason":"end_turn","summary":f"ACP done ({chosen})"}})
"#;
        struct TestObs;
        impl AcpObserver for TestObs {
            fn on_update(&self, _text: &str) {}
            fn on_permission_requested(&self, _p: &eh_proto::AcpPermissionPrompt) -> Option<AcpPermissionDecision> {
                None // force live async AwaitingConfirm channel test!
            }
        }

        let mut client = AcpClient::new(
            AcpAgentConfig {
                enabled: true,
                name: "mock-acp".into(),
                preset: "custom".into(),
                command: py_bin.into(),
                args: vec!["-u".into(), "-c".into(), acp_py.into()],
                model: None,
                thought_level: None,
                pass_eh_mcp_server: true,
                timeout_ms: 10_000,
                ..Default::default()
            },
            Some(("ehd".into(), vec!["--mcp-stdio".into()])),
        );
        let ctrl_handle = client.control_handle();
        let approver = std::thread::spawn(move || {
            for _ in 0..100 {
                if ctrl_handle.has_pending_permission() {
                    let msg = ctrl_handle
                        .resolve_permission(AcpPermissionDecision {
                            approve: true,
                            option_id: None,
                        })
                        .unwrap();
                    assert!(msg.contains("Approved"));
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            panic!("never received ACP permission request");
        });

        let (sid, summary) = client
            .run_prompt("open dark theme settings", None, &CancelHandle::never(), &TestObs)
            .unwrap();
        approver.join().unwrap();
        assert_eq!(sid, "acp-sess-1");
        assert!(summary.contains("allow_once"));
        client.shutdown();
    }

    #[test]
    fn acp_client_selects_gemini_helium_model_and_sends_multimodal_image() {
        let py_bin = if std::process::Command::new("python3").arg("--version").output().is_ok() {
            "python3"
        } else if std::process::Command::new("python").arg("--version").output().is_ok() {
            "python"
        } else {
            return;
        };

        let acp_py = r#"
import sys, json
def send(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
selected_model = None
selected_thought = None
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    m = msg.get("method")
    rid = msg.get("id")
    if rid is None: continue
    if m == "initialize":
        send({"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"image":True}}}})
    elif m == "session/new":
        send({"jsonrpc":"2.0","id":rid,"result":{
            "sessionId":"agy-sess-1",
            "models":{
                "currentModelId":"gemini-4-neon",
                "availableModels":[
                    {"modelId":"gemini-4-neon","name":"Gemini Neon"},
                    {"modelId":"gemini-helium","name":"Gemini Helium"}
                ]
            }
        }})
    elif m == "session/set_config_option":
        cid = msg["params"]["configId"]
        val = msg["params"]["value"]
        if cid == "model": selected_model = val
        if cid == "thought_level": selected_thought = val
        send({"jsonrpc":"2.0","id":rid,"result":{"configOptions":[{"id":cid,"currentValue":val}]}})
    elif m == "session/prompt":
        blocks = msg["params"]["prompt"]
        has_img = any(b.get("type") == "image" and b.get("mimeType") == "image/png" for b in blocks)
        send({"jsonrpc":"2.0","id":rid,"result":{"stopReason":"end_turn","summary":f"model={selected_model} thought={selected_thought} img={has_img}"}})
"#;
        struct NoopObs;
        impl AcpObserver for NoopObs {
            fn on_update(&self, _text: &str) {}
            fn on_permission_requested(&self, _p: &eh_proto::AcpPermissionPrompt) -> Option<AcpPermissionDecision> {
                Some(AcpPermissionDecision { approve: true, option_id: None })
            }
        }

        let mut client = AcpClient::new(
            AcpAgentConfig {
                enabled: true,
                name: "antigravity".into(),
                preset: "custom".into(),
                command: py_bin.into(),
                args: vec!["-u".into(), "-c".into(), acp_py.into()],
                model: Some("gemini-helium".into()),
                thought_level: Some("low".into()),
                allow_screenshots: true,
                pass_eh_mcp_server: true,
                timeout_ms: 10_000,
                ..Default::default()
            },
            Some(("ehd".into(), vec!["--mcp-stdio".into()])),
        );

        let (sid, summary) = client
            .run_prompt_with_image("open settings", Some("iVBORw0KGgo="), None, &CancelHandle::never(), &NoopObs)
            .unwrap();
        let st = client.status();
        assert_eq!(sid, "agy-sess-1");
        assert!(summary.contains("model=gemini-helium"), "summary: {summary}");
        assert!(summary.contains("thought=low"), "summary: {summary}");
        assert!(summary.contains("img=True"), "summary: {summary}");
        assert!(st.supports_image_input);
        assert_eq!(st.current_model.as_deref(), Some("gemini-helium"));
        assert_eq!(st.available_models.len(), 2);
        client.shutdown();
    }

    #[test]
    fn antigravity_launch_splits_absolute_app_data_dir_and_keeps_relative() {
        let tmp_parent = std::env::temp_dir().join("eh-agy-unit-test");
        let abs_cfg = AcpAgentConfig {
            preset: "antigravity".into(),
            command: "/usr/local/bin/agy".into(),
            app_data_dir: Some(tmp_parent.join("profile-a").to_string_lossy().into_owned()),
            ..Default::default()
        };
        let (bin, args) = crate::acp::resolve_acp_launch(&abs_cfg).unwrap();
        let _ = std::fs::remove_dir_all(&tmp_parent);
        assert_eq!(bin, "/usr/local/bin/agy");
        assert_eq!(
            args,
            vec![
                "acp",
                "--gemini-dir",
                &tmp_parent.to_string_lossy(),
                "--app-data-dir",
                "profile-a"
            ]
        );

        let rel_cfg = AcpAgentConfig {
            preset: "antigravity".into(),
            command: "/usr/local/bin/agy".into(),
            app_data_dir: Some("event-horizon".into()),
            ..Default::default()
        };
        let (_, rel_args) = crate::acp::resolve_acp_launch(&rel_cfg).unwrap();
        assert_eq!(rel_args, vec!["acp", "--app-data-dir", "event-horizon"]);
    }
}
