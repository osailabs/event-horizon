# 05 — Protocols, IPC & Action Grammar

Event Horizon uses one canonical typed action schema across **Tier 0**, **Tier 1 (Needle)**, **Tier 2 (Bonsai)**, **local IPC**, **MCP**, and **ACP**.

## Canonical Action Grammar

All model outputs and client commands parse into a strict, discriminated Rust enum (`eh-core::Action`). Unrecognized fields or malformed payloads are rejected before reaching `eh-safety`.

```json
// Target an accessibility element (#N from snapshotId)
{ "kind": "press", "snapshotId": 42, "elementId": 7 }
{ "kind": "set_value", "snapshotId": 42, "elementId": 2, "text": "hello", "submit": false }

// Direct / deictic input primitives (Tier 0 nudges & opaque-UI fallback)
{ "kind": "pointer_click", "x": 640, "y": 420, "button": "left", "count": 1 }
{ "kind": "pointer_move_rel", "dx": -120, "dy": 0 }
{ "kind": "scroll", "dx": 0, "dy": -3, "unit": "line", "at": null }
{ "kind": "key_chord", "keys": ["ctrl", "k"] }
{ "kind": "type_text", "text": "git status\n" }
{ "kind": "focus_window", "windowId": "win:0x104a2" }
{ "kind": "wait", "ms": 250 }

// Meta / control flow actions (never hit OsBackend)
{ "kind": "escalate", "targetTier": 2, "reason": "ambiguous_target", "candidates": [4, 9] }
{ "kind": "ask_user", "question": "Send the draft to finance@acme.com now?", "options": ["Send", "Edit", "Cancel"] }
{ "kind": "complete", "summary": "Opened Settings and switched to Dark theme." }
```

### Design Rules
- **Prefer semantic element actions (`press`, `set_value`) over raw `(x, y)`** whenever `dom_opaque == false`.
- **Single-action fast path** for Tier 0/1; Tier 2/3 may emit a bounded micro-plan (array of up to `MAX_BATCH = 5` steps), each individually checked by `eh-safety` and re-verified right before execution.
- **No shell-execution action inside the GUI action enum.** If a user wants terminal/file/API actions, route them explicitly through **MCP tools** with distinct risk gating.
- **Structured confidence:** Every model-originated decision wraps the action as `{ "action": ..., "confidence": 0.0..1.0, "tier": 0|1|2|3, "intentEpoch": 17, "stateSeq": 88, "rationale": "short optional string" }`.

## Local Daemon IPC (`ehd` ↔ Clients)

- **Transports:**
  - Windows: Named Pipe (`\\.\pipe\event-horizon-<uid>`) — default for local CLI/overlay.
  - Linux / macOS: Unix Domain Socket (`$XDG_RUNTIME_DIR/event-horizon.sock`, mode `0600`).
  - Optional local WebSocket (`127.0.0.1:<port>`, bearer token generated at startup) for UI dev tools or Freefall-style external clients.
- **Framing:** UTF-8 JSON-RPC 2.0 (line-delimited over pipe/UDS, text frames over WS). `protocolVersion` negotiated during `eh/hello`.
- **Core Methods:**
  - `eh/hello` — version, `OsCapabilities`, active models/tiers, dry-run state.
  - `eh/status` — current state machine phase, active window, VRAM/RAM usage, latency summary.
  - `eh/dom.snapshot` — returns compact `#1..#N` snapshot (debug/overlay/CLI inspection).
  - `eh/session.start` — `{ mode: "autonomous" | "guided" | "voice", prompt?, dryRun? }`.
  - `eh/session.steer` — injects vocal/text nudge, bumps `intentEpoch`.
  - `eh/session.answer` — answers `PreflightQA` or `AwaitingConfirm` prompt.
  - `eh/session.pause` / `eh/session.resume` / `eh/session.abort`.
  - `eh/config.reload` — hot-reloads feel tuning knobs.
  - `eh/mode.set_dry_run` — toggles dry-run mode (requires explicit flag to disable).
- **Server Notifications:**
  - `eh/state_changed`, `eh/transcript_partial`, `eh/transcript_final`, `eh/action_planned`, `eh/action_executed`, `eh/confirm_required`, `eh/error`, `eh/telemetry_sample`.

## MCP Integration (Both Directions)

### 1. Event Horizon as an MCP Server (`ehd --mcp-stdio` or IPC bridge)
Allows external agents (Claude/Codex/T3 Code/etc.) to control the PC through the exact same safety gate, kill switch, and `#N` UI DOM:
- Tools exposed: `ui_snapshot`, `capture_frame`, `execute_action`, `steer_session`, `get_status`, `list_windows`.
- Every MCP call still passes through `eh-safety` (risk classification, dry-run respect, double-`Esc` abort).

### 2. Event Horizon as an MCP Client (Tier 3 Tool Access)
Lets Tier 2/3 tasks invoke structured APIs (filesystem, git, calendar, email, browser dev tools) directly instead of clicking pixels when a faster, deterministic tool exists.
- Configured in `event-horizon.toml` under `[[mcp_servers]]` (stdio subprocess or Streamable HTTP).
- Tool permissions follow the same `RiskClass` model as GUI actions.

## ACP Integration (Agent Client Protocol)

ACP is JSON-RPC 2.0 (UTF-8 line-delimited over `stdio` for local agents, or HTTP/WS for remote agents), using `camelCase` keys, `snake_case` discriminators, non-null string/integer IDs, and no request batching.

### Role in Event Horizon
Event Horizon acts as an **ACP Client** to delegate heavy planning, coding, or long-horizon sub-tasks to any ACP-compliant agent (and can pass configured MCP servers—including Event Horizon's own MCP server—into the session so the external agent can cooperatively drive UI steps under Event Horizon's safety layer!).

### Lifecycle Mapping
1. `initialize` → negotiate capabilities and auth with the configured ACP agent.
2. `session/new` (or `session/resume`) → attach task context + user-approved MCP server descriptors.
3. `session/prompt` → hand off the hard sub-goal (or run `PreflightQA` synthesis).
4. `session/update` → stream progress into `ehd`'s overlay/CLI and telemetry log.
5. `session/request_permission` → bridge **directly into Event Horizon's `AwaitingConfirm` gate** (approvable by voice or keyboard, or auto-checked against the locked `TaskSpec` for Flow 1).
6. Cancellation / double-`Esc` → propagate session cancel immediately and release local inputs.

## OpenAI-Compatible API Provider (Tier 3)

For simple cloud or remote-server escalation without full ACP:
- Single configurable adapter (`base_url`, `api_key_env`, `model`, `supports_vision`, `supports_json_schema`, `timeout_ms`).
- Covers OpenAI, OpenRouter, vLLM, Ollama, Anthropic-compatible gateways, and self-hosted GPU boxes cleanly.
- Never sends raw `sensitive: true` field values or excluded-app screenshots; respects `privacy.allow_cloud_screenshots` (default: `false` until user opts in per provider or session).
