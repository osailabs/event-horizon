# 01 — Architecture

Event Horizon is structured as a **single native daemon** (`ehd`) written in **Rust** with thin **C/C++ FFI crates** for local inference engines and native OS APIs. Python is strictly offline-only (dataset generation, fine-tuning, and eval scripts); it is never part of the runtime hot path.

## System Topology

```mermaid
flowchart TB
    subgraph Inputs["User & External Inputs"]
        Mic["Microphone (16 kHz mono)"]
        Keys["Global Hotkeys / Text Prompt"]
        ExtClient["External Client (CLI / Overlay / ACP / MCP)"]
    end

    subgraph Daemon["ehd (Rust Native Daemon)"]
        Safety["Safety Gate & Kill Switch (Dedicated OS Thread)"]
        Audio["Audio Capture + VAD + Ring Buffer"]
        OS["OS Backend (Capture, Frame Diff, UI DOM, Input)"]
        State["Session State Machine & Context Builder"]
        Router["Tiered Control Router"]
        Exec["Action Executor (Bounds Re-check + Risk Policy)"]
        IPC["Local IPC Server (WS / Named Pipe / UDS) + MCP Server"]
    end

    subgraph Engines["Local inference engines"]
        Speech["Telegram TinyASR + Silero VAD"]
        Cactus["Cactus (Whistle embeddings + Needle 3 routing)"]
        Jepa["SIAN / EH-JEPA Runtime (FFN-Free Dirty-Tile Encoder + Probes)"]
        Llama["llama.cpp / PrismML Backend (Ternary Bonsai 2.5 27B)"]
    end

    subgraph External["Optional Tier 3 Providers"]
        API["OpenAI-Compatible HTTP API"]
        ACP["ACP Subprocess / Remote Agent"]
        MCP["External MCP Tool Servers"]
    end

    Mic --> Audio --> Speech --> Router
    Audio --> Cactus
    Keys --> Safety
    Keys --> State
    ExtClient <--> IPC <--> State
    OS --> State
    OS -. "Global thumb + dirty tiles / ROI" .-> Jepa
    Jepa --> Router
    Jepa --> Safety
    Cactus --> Router
    State --> Router
    Router --> Llama
    Router --> API
    Router --> ACP
    Router --> MCP
    Router --> Exec
    Safety -. "Preempt / Release All" .-> Exec
    Exec --> OS
```

### Design Rule: Separate Process Option for Tier 2

The daemon runs TinyASR in Rust for streaming and final transcripts. It uses Cactus for Whistle embeddings and Needle 3 routing. **Tier 2 (`llama.cpp` / Ternary Bonsai 2.5 27B)** runs behind the `LocalLlmBackend` trait and supports **two hosting modes**:

1. **In-process FFI** (default for lowest latency and single-binary deployment once GPU memory handling is stable).
2. **Managed sidecar process** (localhost socket / pipe) — isolates GPU driver faults, lets `ehd` restart or unload the 27B model cleanly to reclaim VRAM, and lets users point at an existing PrismML `llama-server` or MLX server.

## Proposed Workspace Layout

```text
event-horizon/
├── Cargo.toml                  # Workspace root
├── docs/                       # Specifications (this suite)
├── crates/
│   ├── eh-core/                # Pure types: Action, Intent, UiSnapshot, Config, Event, RiskClass
│   ├── eh-proto/               # Wire schemas: IPC JSON-RPC, action grammar, MCP/ACP adapters
│   ├── eh-safety/              # Kill switch thread, risk classifier, confirmation policy, key release
│   ├── eh-control/             # State machine, 3 control flows, confidence gating, nudge queue
│   ├── eh-os/                  # OsBackend trait + frame diffing + element numbering (#1..#N)
│   │   ├── windows/            # UIAutomationCore COM, WGC/DXGI capture, SendInput, WH_KEYBOARD_LL
│   │   ├── linux/              # AT-SPI2 (D-Bus), X11 / Wayland portal + libei capture/input
│   │   └── macos/              # AXUIElement, ScreenCaptureKit, CGEvent, global event tap
│   ├── eh-audio/               # Low-latency 16 kHz capture (cpal/native), ring buffer, VAD
│   ├── eh-cactus-sys/          # Raw C ABI bindgen wrapper over Cactus C++ engine (build.rs / CMake)
│   ├── eh-cactus/              # Whistle embeddings and Needle 3 routing
│   ├── eh-router/              # TinyASR, bias phrases and command routing
│   ├── eh-jepa/                # Thin Event Horizon adapter over osailabs/SIAN (submodule/crate) for state/blocker probes & verifier
│   ├── eh-llama/               # LocalLlmBackend trait (in-process llama.cpp FFI + sidecar HTTP/WS)
│   ├── eh-providers/           # Tier 3: OpenAI-compatible HTTP, MCP client/server, ACP client
│   ├── eh-telemetry/           # Local ring-buffer flight recorder (opt-in persistence), latency histograms
│   ├── ehd/                    # Main daemon binary
│   ├── eh-cli/                 # Thin CLI client (status, prompt, dry-run, replay, inspect-dom)
│   └── eh-overlay/             # Optional minimal native HUD (#N tags, active tier, mute, kill state)
├── native/
│   └── cactus-shim/            # Thin stable C ABI shim if upstream Cactus headers expose C++ only
└── training/                   # Offline Python only: TinyASR/Needle, evals, Bonsai QAT experiments
```

## Threading & Runtime Model

Never block the kill switch, audio capture, or UI event loop on inference.

| Thread / Pool | Runtime | Priority | Responsibility |
| :--- | :--- | :--- | :--- |
| **Kill Switch Watchdog** | Dedicated OS thread (`std::thread`) | High / real-time-friendly | Watches low-level hook / raw input for double-`Esc`, flips atomic `ABORT_EPOCH`, immediately fires OS release-all-inputs without awaiting Tokio |
| **Audio Callback** | OS audio thread | Real-time | Copies 16 kHz PCM into lock-free SPSC ring buffer; zero allocations, zero mutexes |
| **Voice inference** | Daemon OS worker and model CPU threads | Normal | Runs TinyASR, Whistle shortcut matching and Needle 3 routing outside the async executor |
| **OS Capture & DOM Worker** | Dedicated OS thread (COM STA on Windows) | Normal | UIA/AT-SPI2/AX queries require thread-affinity guarantees; owns platform handles cleanly |
| **Control & IPC Orchestrator** | `tokio` multi-thread (small, e.g. 2–4 threads) | Normal | State machine, IPC sockets, Tier 2/3 async I/O, timers, confirmation prompts |
| **Overlay Renderer** | Dedicated UI thread (optional) | Normal | Lightweight GPU/2D HUD rendering `#N` labels and live transcript/tier state |

> **Windows note:** `UIAutomationCore` COM calls work best on a dedicated MTA worker thread (or explicit STA where required by specific shell providers), isolated from `tokio` worker pools so slow target apps never starve async orchestration.

## Latency Budgets (End-to-End Target)

These are **starting targets** to validate and retune during Phase 0–2 feel testing.

| Path | Breakdown | Target p50 | Target p95 |
| :--- | :--- | :--- | :--- |
| **Kill switch (`Esc` `Esc`)** | Hook → atomic abort → release held inputs | `< 5 ms` | `< 15 ms` |
| **Tier 0 hotkey / direct nudge** | Input event → `OsBackend::inject` | `< 10 ms` | `< 25 ms` |
| **Tier 0 speech-embedding nudge** | End of short utterance → Whistle encoder (80 ms frames) → cosine match → inject | `< 120 ms` | `< 200 ms` |
| **UI DOM snapshot (focused window)** | Cache hit / incremental event update / cold walk | `2 / 15 / 60 ms` | `5 / 40 / 150 ms` |
| **EH-JEPA screen encode + verify** | Dirty-tile incremental / cold frame (CPU INT8) | `8 / 30 ms` | `15 / 50 ms` |
| **Tier 1 voice-to-intent (TinyASR + Needle)** | Speech endpoint → transcript + Needle tool call + bounds re-check → inject | `< 180 ms` | `< 350 ms` |
| **Tier 2 local gap-fill (Bonsai 2.5 27B + MTP, text/DOM)** | Prompt prefill + short JSON action decode | `< 900 ms` | `< 2.5 s` |
| **Tier 2 vision fallback (Bonsai 2.5 + vision tower)** | Screenshot resize + encode + action decode | `< 1.8 s` | `< 4.5 s` |
| **Tier 3 external escalation** | Network RTT + frontier model TTFT + action | `1.5–5 s` | Variable |

## Memory & VRAM Budgets

| Component | Location | Target Footprint |
| :--- | :--- | :--- |
| `ehd` + OS shims + frame-delta buffers | System RAM | `30–80 MB` |
| TinyASR + Silero VAD | CPU / System RAM | ~35 MB English download, expanded at load time |
| Whistle (`whistle.cact`) | CPU / System RAM | `~17 MB` weights + `< 40 MB` scratch/KV |
| Needle / SAN (`needle*.cact`) | CPU / System RAM | `~15–30 MB` weights + `< 50 MB` scratch |
| **SIAN / EH-JEPA (`H1`/`H2`/`H3`)** | CPU RAM (or optional `< 128 MB` VRAM) | `2.4–7 MB` INT8 + `< 32 MB` tile cache & scratch |
| Audio + DOM caches + telemetry ring buffer | System RAM | `< 64 MB` |
| **Total always-on baseline (Tiers 0–1.5)** | **System RAM (0 MB VRAM)** | **`< 350 MB`** |
| Ternary Bonsai 2.5 27B (`Q2_0` / `PTQ1_0` / `PQ2_0`) | GPU VRAM | `~5.9–7.2 GB` weights |
| Bonsai KV cache (capped context on 8 GB vs 12 GB) | GPU VRAM | `0.4–0.9 GB` (8 GB) / `1.0–2.5 GB` (12 GB) |
| Bonsai vision tower (on-demand or resident on 12 GB+) | GPU VRAM or CPU RAM | `~0.4–0.9 GB` (verify exact release size) |

> **8 GB VRAM rule:** Never leave the OS desktop compositor starving. On 8 GB cards, keep TinyASR, Whistle & Needle 100% on CPU, cap Bonsai context length aggressively, keep vision tower offloaded/lazy-loaded if needed, and expose a single `vram_budget_mb` config knob.

## Cross-Cutting Failure Modes

- **Hung target application:** Accessibility tree walks carry strict per-call timeouts (`<= 150 ms` budget). On timeout, degrade gracefully to cached tree or Tier 2 vision capture without freezing the daemon.
- **Stale element click:** UI shifted between observation and injection. Caught by mandatory pre-execution bounds/role/title re-verification in `eh-os` (see [03-os-layer.md](03-os-layer.md)).
- **Model hallucinated action:** Strictly rejected by typed schema validation in `eh-proto` and risk checks in `eh-safety` before any OS call runs.
- **Runaway loop / stuck modifier key:** Bounded step budget, duplicate-state loop detector, and global `ABORT_EPOCH` + release-all-inputs guarantee (see [06-safety-and-feel.md](06-safety-and-feel.md)).
