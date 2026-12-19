# 07 — Phased Roadmap & Open Questions

Build order prioritizes **getting a real, fast, tactile loop under your fingers as early as possible** so every subsequent decision is driven by actual feel and latency numbers rather than guesswork.

## Phase 0 — Windows-First Native Vertical Slice & Feel Harness

*Goal:* Sub-25 ms execution, rock-solid safety, and live `#N` inspection on Windows (matching the current dev environment) before loading any ML model.

- [x] Initialize Rust Cargo workspace (`eh-core`, `eh-proto`, `eh-safety`, `eh-control`, `eh-os` Windows backend, `eh-telemetry`, `ehd`, `eh-cli`, minimal `eh-overlay`).
- [x] `UIAutomationCore` COM DOM walker with caching, `max_elements`, timeout guard, `sensitive: true` detection, and `dom_opaque` heuristic.
- [x] WGC (DXGI/BitBlt fallback) capture + tiled frame-delta hashing (`16x9` SIAN-aligned).
- [x] `SendInput` + semantic UIA invoke + pre-execution staleness check (`verify_element`).
- [x] Dedicated OS thread `WH_KEYBOARD_LL` double-`Esc` kill switch + `release_all_inputs()`.
- [x] Dry-run default + `eh-cli inspect-dom`, `eh-cli action ...`, `eh-cli stats`, and lightweight `#N` capture-excluded HUD overlay (`WDA_EXCLUDEFROMCAPTURE`).
- **Exit gate:** Click/focus/type/scroll by `#N` from CLI reliably across Explorer, browser, terminal, and VS Code; double-`Esc` kills stuck input in `< 15 ms` p95; idle CPU `< 1%`, RAM `< 60 MB`.

## Phase 1 — Tier 0 & Tier 1 Voice-to-Intent (Whistle + Needle)

*Goal:* Feel real local CPU-only voice driving before ever spinning up a GPU model.

- [x] Verify upstream `cactus-compute/cactus` C ABI (`libcactus.dll` 4.2.2) and implement dynamic `eh-cactus` FFI bindings.
- [x] `eh-audio` 16 kHz capture + lock-free SPSC ring buffer + adaptive VAD with pre-roll and barge-in.
- [x] Whistle streaming transcription + **dynamic keyword biasing** from active `#N` UI labels.
- [x] Whistle 80 ms speech-embedding matcher (`ReflexLibrary`, banded cosine DTW) for Tier 0 reflex commands ("back", "down", "enter", "stop", "click").
- [x] Needle 3 / SAN router mapping `(utterance, compact DOM)` → canonical `Action` or clean `escalate`.
- [ ] Live tuning pass on `vad_endpoint_ms`, `t0_embed_threshold`, `t1_confidence_threshold`, earcon/HUD feedback.
- **Exit gate:** Full voice drive works offline on CPU at `< 250 ms` p50 Tier 1 end-to-end (`< 150 ms` Tier 0 embedding nudges), total RAM `< 250 MB`, 0 MB VRAM.

## Phase 2 — Tier 2 Local Intelligence (Ternary Bonsai 2.5 27B)

*Goal:* Close gaps and handle opaque apps / multi-step actions locally on 8–12 GB VRAM.

- [x] `eh-llama` (`LocalLlmBackend` trait + managed `llama-server` sidecar + external HTTP attach + `MockLlmBackend`), with grammar-constrained JSON output (`response_format: json_schema`).
- [x] Provision & benchmark `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` + `mmproj-Q8_0.gguf` with MTP speculative decoding on PrismML `llama.cpp` CUDA 13.3 (`prism-b12368-cefef7c`).
- [x] Measure real VRAM footprint (`+8,537 MB` on RTX 5070 12 GB at 16k ctx + GPU mmproj; `100%` reclaimed on `unload()`) and wire 8 GB vs 12 GB auto-budgeting (`vram.rs`).
- [x] Wire `dom_opaque` → privacy-redacted screenshot capture + vision fallback and A/B benchmark Clean (`0..1000` normalized, `1.0 px` error) vs `#N` Set-of-Mark (`5.0 px` error).
- [x] Implement **Flow 2 (`Prompt + Live Guide`)** with async `eh-tier2-worker`, `intent_epoch` `< 60 ms` preemption, non-blocking voice/keyboard steering, and zero silent double-execution.
- **Exit gate:** Ambiguous commands escalate cleanly without double-execution; opaque canvas apps work via vision fallback; steering nudges cancel stale Bonsai decodes immediately.

## Phase 3 — External Tier 3 (API, MCP, ACP) & Flow 1 (`Autonomous E2E`)

*Goal:* Plug in frontier intelligence cleanly and run pre-flight Q&A → uninterrupted autonomous execution.

- [x] OpenAI-compatible HTTP/HTTPS provider adapter (`eh-tier3::openai`, native OS TLS, strict `privacy.allow_cloud_screenshots` + `excluded_apps` + sensitive-field redaction).
- [x] MCP server (`ehd --mcp-stdio`, daemon-bridge & `--standalone` modes) exposing `ui_snapshot`, `capture_frame`, `execute_action`, `steer_session`, `get_status`, `list_windows`, and `abort_session`, all gated by `eh-safety`.
- [x] MCP client (`eh-tier3::mcp_client`, stdio & Streamable HTTP `[[mcp_servers]]`) with deterministic `RiskClass` safety gating.
- [x] ACP client (`eh-tier3::acp`: `initialize` → `session/new`/`resume` passing `ehd --mcp-stdio` → `session/prompt` / `session/update` / `session/request_permission` bridged into `AwaitingConfirm` + voice confirm + `session/cancel` on abort).
- [x] Flow 1 `PreflightQA` rounds (hard-capped at 3 concise rounds) → locked `TaskSpec` (`allowed_apps`, `preapproved_risk`, `escalation_policy`) → uninterrupted execution with Tier 2→Tier 3 recovery, risk gates, and loop detection.
- **Exit gate:** An external ACP agent or API provider can plan/recover a task end-to-end under Event Horizon's safety & kill switch guarantees.

## Phase 4 — Cross-OS Backends (Linux & macOS)

*Goal:* Full OS parity behind `OsBackend`.

- [ ] **Linux:** AT-SPI2 D-Bus DOM + X11 (MIT-SHM / XTest) + Wayland (`xdg-desktop-portal` ScreenCast + PipeWire + `libei` / `ydotool` fallback) + global kill switch notes/permissions helper.
- [ ] **macOS:** `AXUIElement` DOM + `ScreenCaptureKit` + `CGEventPost` + `CGEventTap` + TCC onboarding checks; optional MLX sidecar for Bonsai on Apple Silicon.
- [ ] Cross-OS integration suite covering DPI scaling, multi-monitor, sensitive-field redaction, and kill-switch release.

## Phase 5 — EH-JEPA Screen Model, Fine-Tuning & Eval Suite (Offline Python)

*Goal:* Beat existing screen parsers/VLMs on latency and improve real-world hit rates using consented traces from `eh-telemetry` and synthetic desktop transitions.

- [ ] Build repeatable benchmark suite on held-out unseen apps/themes: command WER, Tier 0/1 exact-action accuracy, escalation precision/recall, end-to-end task completion, p50/p95 latency, plus head-to-head comparison against **OmniParser v2**, **ShowUI-2B**, and **UI-TARS** (see [08-screen-jepa.md](08-screen-jepa.md)).
- [x] Develop **SIAN / EH-JEPA** v0.1 in standalone repo [osailabs/SIAN](https://github.com/osailabs/SIAN.git) (A0–A3 ablation ladder, LeJEPA + SIGReg, Matryoshka `4L`/`8L`/`12L`, `H1`/`P_dyn`+`H2`/`H3`/`H4` heads) and wire into Event Horizon as git submodule (`external/SIAN`) + `eh-jepa` crate (`sian-rt` INT8 CPU runtime, 1:1 `16x9` `DirtyTileMask` cache, live safety-blocker watchdog, `eh-cli jepa` commands).
- [ ] Scale SIAN pretraining onto real multi-app Playwright/OSWorld desktop trajectories (`(frame_t, action_a, frame_{t+1})`) to boost real-world desktop `H1`/`H2`/`H3` accuracy beyond synthetic unseen-theme v0.1.
- [ ] Fine-tune **Whistle** LoRA + custom `--tokens` on computer-use phrasing, shortcuts, and dev jargon.
- [ ] Fine-tune **Needle / SAN** LoRA on `#N` + `EH-JEPA` state-tag routing and explicit `escalate` calibration (highest ROI alongside `EH-JEPA`).
- [ ] Evaluate zero-shot **Ternary Bonsai 2.5 27B** failure modes; only then run PrismML-compatible QAT/STE adapter training if the gain justifies complexity.

## Open Questions to Settle by Feel (Phase 0–2)

1. **Open-mic VAD vs push-to-talk vs hybrid toggle** in Full Voice Drive—which feels fastest without accidental triggers?
2. **80 ms embedding reflex commands**—do they feel crisp and predictable, or too twitchy compared to full Whistle streaming + Needle?
3. **In-process `eh-llama` vs managed sidecar**—does VRAM unloading / crash isolation outweigh the tiny loopback hop in practice?
4. **Set-of-Mark (`#N` badges drawn on screenshots)** vs clean screenshots for Ternary Bonsai 2.5 vision grounding.
5. **Overlay style:** Always-visible subtle HUD vs appear-on-voice/hotkey `#N` badges vs pure audio earcons.
6. **Cactus C++ SDK build details:** Exact upstream C/C++ public API surface, thread safety, Windows MSVC build compatibility, and model license terms before packaging.
7. **Target Windows apps for Phase 0 feel test:** Browser (Chromium), Electron (VS Code), Win32/Explorer, terminal, and one opaque/canvas app (e.g., Figma/game/RDP).
