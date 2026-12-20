# Event Horizon

**Event Horizon** is osailabs' take on controlling your PC at the speed of thought—a local-first, cross-platform computer-use runtime built in **Rust, C, and C++** for low latency and minimal resource overhead.

Drive your machine directly with voice or keyboard nudges, let a tiny local router execute UI actions in tens of milliseconds, escalate to a local ternary 27B model when intent is ambiguous or vision is needed, and optionally plug in frontier providers over **API**, **MCP**, or **ACP** for heavy reasoning tasks.

> **Status:** Phases 0–3 + Tier 1.5 SIAN screen perception implemented and verified on Windows (15-crate Rust workspace including `external/SIAN` submodule, `28/28` unit & subprocess integration tests passing). Includes native Win32 UIA `#1..#N` DOM + capture-excluded HUD overlay + double-`Esc` kill switch, offline CPU voice-to-intent (`Whistle` + `Needle 3`), Tier 1.5 CPU-only screen perception (`osailabs/SIAN` `sian-rt` + `H1` safety-blocker watchdog + `P_dyn`/`H2` verifier + `H3` scorer + `H4` `[VIS ...]` tags, 0 MB VRAM), local GPU Tier 2 (`Ternary Bonsai 2.5 27B` + MTP + vision fallback), Flow 2 live steering preemption, Flow 1 `PreflightQA` → `TaskSpec` autonomous E2E, OpenAI-compatible Tier 3 API, bidirectional MCP server/client (`ehd --mcp-stdio`), and ACP client.

## Quickstart (Windows)

### Easy Desktop App (Recommended — No Terminal Workflow Needed)

Run `.\setup.ps1` once (or launch `event-horizon.exe` directly after building) to get the **Skydive-style floating command pill**, **live streaming speech transcript & audio waveform**, **1-click model installer**, **system tray**, and global hotkeys:

```powershell
# Builds release binaries, creates Desktop & Start Menu shortcuts, and launches Event Horizon
.\setup.ps1
```

- **`Ctrl + Shift + Space`** — Focus / show the Floating Command Bar to type or steer live
- **`Alt + Shift + Space`** — Toggle Microphone Listening on/off from any app
- **`Esc × 2`** — Instant Emergency Stop (halts AI and releases all held keys/buttons)
- Click **`⚙`** on the pill (or right-click the **System Tray** icon) to install Voice / SIAN / Ternary Bonsai 2.5 27B models in 1 click, test your mic, or configure an optional Cloud API fallback.

### Developer CLI & MCP Mode

```powershell
# Build full workspace (`event-horizon.exe`, `ehd.exe`, `eh-cli.exe`)
cargo build --release

# Terminal 1 — start local daemon (live control by default; double-Esc aborts anytime, pass --dry-run to simulate)
.\target\release\ehd.exe

# Terminal 2 — pilot your PC directly by voice, text prompt, or autonomous run
.\target\release\eh-cli.exe voice start
.\target\release\eh-cli.exe auto run "open settings and switch to dark theme" --delay-ms 2000

# Expose Event Horizon as a safety-gated MCP server for Claude / Codex / T3 Code
.\target\release\ehd.exe --mcp-stdio
```

Copy [event-horizon.example.toml](event-horizon.example.toml) to `event-horizon.toml` to configure local weights (`models/cactus`, `models/sian`, `models/bonsai`), feel knobs, `[jepa]`, `[tier3]`, `[[mcp_servers]]`, and `[acp]`.

## Core Design Principles

1. **Speed before smarts on the hot path.** Common navigation and command actions should never wait on a multi-second VLM round-trip. Keep capture, diffing, ASR, and routing on CPU in a single native process.
2. **UI DOM first, pixels second.** Prefer native accessibility trees (Windows UIA, Linux AT-SPI2, macOS AXUIElement) with `#N` element handles and pre-execution staleness checks. Fall back to vision only when the tree is opaque or insufficient.
3. **Tiered control, one state machine.** Every action—whether from a hotkey, voice command, steering nudge, or autonomous planner—flows through the same action executor, safety gate, and kill switch.
4. **Local-first, pluggable intelligence.** Core loop runs entirely offline (Whistle + Needle/SAN + optional Ternary Bonsai 2.5 27B). External models are opt-in extensions via OpenAI-compatible API, MCP, or ACP.
5. **Reversible and interruptible by default.** Dry-run mode, confirmation gates for irreversible actions, automatic release of held keys/buttons, and a global double-`Esc` kill switch.

## Hardware Targets

| Profile | Compute | Active Tiers | Expected Feel |
| :--- | :--- | :--- | :--- |
| **Minimal / CPU-only** | 4+ CPU cores, ~2 GB free RAM | Tier 0 + Tier 1 (+ optional Tier 3 cloud) | Sub-250 ms reflex & voice-to-intent routing; no local 27B |
| **Recommended Local** | 8–12 GB VRAM GPU (or unified Apple Silicon) | Tier 0 + Tier 1 (CPU) + Tier 2 (Ternary Bonsai 2.5 27B) | Fast local drive with offline gap-filling and vision fallback |
| **Hybrid / Heavy** | Any above + API / MCP / ACP provider | Tiers 0–3 | Local speed plus frontier planning and long-horizon recovery |

## Specification Map

| Document | Scope |
| :--- | :--- |
| [01-architecture.md](docs/01-architecture.md) | System topology, Rust/C/C++ crate layout, threading model, latency & memory budgets |
| [02-tiered-control.md](docs/02-tiered-control.md) | Tiers 0–3, state machine, the 3 control flows, live steering, "feel" tuning knobs |
| [03-os-layer.md](docs/03-os-layer.md) | Cross-OS `OsBackend` contract, UI DOM `#N` indexing, staleness checks, capture & input shims, Freefall learnings |
| [04-models-and-training.md](docs/04-models-and-training.md) | Whistle, SAN/Needle, Ternary Bonsai 2.5 27B, C/C++ FFI boundaries, fine-tuning strategy & caveats |
| [05-protocols-and-ipc.md](docs/05-protocols-and-ipc.md) | Local daemon IPC, canonical action grammar, MCP server/client, ACP lifecycle, OpenAI-compatible API |
| [06-safety-and-feel.md](docs/06-safety-and-feel.md) | Dry-run, risk gates, double-`Esc` kill switch, privacy rules, feel-calibration telemetry |
| [07-roadmap.md](docs/07-roadmap.md) | Phased build plan (Windows-first vertical slice through multi-OS & fine-tuning), acceptance criteria, open questions |
| [08-screen-jepa.md](docs/08-screen-jepa.md) | **SIAN** (Simple Image Attention Network) + `EH-JEPA` — FFN-free screen encoder, state/blocker classifier, action verifier & decoder-free candidate scorer |

## Influences & Key References

- Voice ASR: [Whistle (Cactus Compute)](https://cactuscompute.com/blog/whistle) — 16.9 MB Apache 2.0 `.cact` CPU speech model
- Fast routing: [Simple Attention Networks / Needle (Cactus Compute)](https://cactuscompute.com/blog/simple-attention-networks) — FFN-free attention architecture for retrieval/tool-calling
- Fast screen perception & dynamics: **[SIAN](https://github.com/osailabs/SIAN.git)** (standalone osailabs repo; FFN-free vision attention trained with **LeJEPA + SIGReg**, plus **UI-JEPA** and **GUI-JEPA** decoder-free latent action scoring, pulled as a submodule when needed)
- Control-loop & accessibility inspiration: [Freefall](https://github.com/walidboulanouar/freefall/tree/main) — MIT-licensed voice + screen agent (split daemon/brain, `#N` element grounding, staleness checks, dry-run, double-`Esc`)
- Local heavy model target: PrismML **Ternary Bonsai 2.5 27B** (`Q2_0` / `PTQ1_0` / `PQ2_0`, MTP speculative decoding)

## License

Event Horizon is licensed under the [Apache License, Version 2.0](LICENSE). Copyright © 2026 osailabs.
