# Event Horizon

**Event Horizon** is osailabs' take on controlling your PC at the speed of thought—a local-first, cross-platform computer-use runtime built in **Rust, C, and C++** for low latency and minimal resource overhead.

Drive your machine directly with voice or keyboard nudges, let a tiny local router execute UI actions in tens of milliseconds, escalate to any local GPU model (**Ternary Bonsai 2.5 27B**, **Nanbeige4.3-3B-FP8**, or any GGUF / SGLang / vLLM / Ollama / LM Studio server) when intent is ambiguous or vision is needed, and optionally plug in frontier models over **ACP** (including **Antigravity `agy acp` with Gemini Helium**, Claude Code, and Codex), **MCP**, or **OpenAI-compatible APIs**.

> **Status:** Cross-platform **Linux** & **Windows** 16-crate Rust workspace (including `external/SIAN` submodule).
> - **Native OS backends:** Windows UIA + Win32 & Linux AT-SPI2 `#1..#N` DOM, Wayland `xdg-desktop-portal` (`RemoteDesktop` + silent PipeWire `ScreenCast` with persistent `restore_token`), `grim`, X11 (`XTest` + `XGetImage` + EWMH), and XDG `.desktop` / Win32 native app launching.
> - **Desktop UI & Safety:** Floating Skydive-style Command Pill (`event-horizon`), Setup & Settings Hub with 1-click model downloads, native GTK3/Cairo & Win32 click-through Agent Cursor overlay, and global double-`Esc` kill switch.
> - **Tiered Intelligence:** Offline CPU voice-to-intent (`TinyASR` + `Needle 3` via Cactus 4 + dual-threshold hysteresis VAD), Tier 1.5 CPU-only screen perception (`osailabs/SIAN`), multi-model Tier 2 local LLM backend, Flow 2 live steering preemption, Flow 1 `PreflightQA` → `TaskSpec` autonomous runs, bidirectional MCP (`ehd --mcp-stdio`), and frontier ACP (`agy acp` / Gemini Helium, Claude Code, Codex).

---

## Quickstart (Linux)

### 1. System Dependencies

Ubuntu / Debian:
```bash
sudo apt install build-essential pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev \
  libayatana-appindicator3-dev libasound2-dev libdbus-1-dev libssl-dev \
  libx11-dev libxtst-dev libxrandr-dev gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-pipewire
```

### 2. Build, Install Shortcut & Launch

```bash
# Builds release binaries, installs ~/.local/share/applications/event-horizon.desktop, and launches Event Horizon
./setup.sh

# Subsequent launches (instant, no rebuild) or open "Event Horizon" from your app launcher:
./setup.sh --skip-build
```

- **`Ctrl + Shift + Space`** — Focus / show the Floating Command Bar to type or steer live
- **`Alt + Shift + Space`** — Toggle Microphone Listening on/off from any app
- **`Esc × 2`** — Instant Emergency Stop (halts AI and releases all held keys/buttons)

> **Linux Wayland Notes:**
> - **Rich `#1..#N` DOM trees (GNOME):** Enable toolkit accessibility once:
>   `gsettings set org.gnome.desktop.interface toolkit-accessibility true`
> - **Silent screen capture (no white flash / shutter noise):** On GNOME/KDE Wayland, Event Horizon captures silently via PipeWire `ScreenCast` + `RemoteDesktop` (`restore_token` saved to `~/.config/event-horizon/portal-restore-token` after one-time approval) and `grim` on wlroots compositors. The flashing `org.freedesktop.portal.Screenshot` fallback is disabled by default (opt in only via `EH_LINUX_ALLOW_PORTAL_SCREENSHOT=1`).
> - **Global double-`Esc` under pure Wayland:** Uses `/dev/input` evdev if your user is in the `input` group, with automatic X11/XWayland keymap fallback.

---

## Quickstart (Windows)

Run `.\setup.ps1` once (or launch `event-horizon.exe` directly after building) to get the floating Command Pill, live streaming speech transcript & waveform, 1-click model installer, system tray, and global hotkeys:

```powershell
# Builds release binaries, creates Desktop & Start Menu shortcuts, and launches Event Horizon
.\setup.ps1
```

Open the gear on the command bar or **Control Center** in the tray. **Overview** manages installed models, **Voice & safety** controls the microphone and preview mode, and **Models** selects your provider.

### Offline voice recognition

Select **Overview → Voice control → Install** to download [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and Silero VAD. Upgrading an existing voice pack downloads about 35 MB for English and reuses Needle 3 and Whistle. Recognition runs locally on the CPU.

The installer selects one pack based on `[voice].language` in `event-horizon.toml`. The default is English (`"en"`). To switch languages, set the code, restart Event Horizon and install the matching pack in Overview. This changes transcription only. The built-in command grammar is still English.

Run `eh-cli voice status` to check that TinyASR loaded. Needle 3 routes commands and Whistle supplies embeddings for enrolled voice shortcuts.

### Agent cursor

In **Agent cursor**, click the preview or select **Replay** to try the pointer without sending input to your desktop. Adjust its size, glide speed, trail, click ripples and visibility between tasks. **Reduce motion** places the pointer directly on targets. **Apply changes** saves these preferences under `[overlay.cursor]` and updates the running overlay. Glide speed changes only the animation.

Use **Ctrl+Shift+Space** to type, **Alt+Shift+Space** to toggle the microphone, or press **Esc** twice to stop a task.

---

## Multi-Model Local Tier 2 (GGUF, SGLang / Nanbeige, vLLM, Ollama)

Copy [event-horizon.example.toml](event-horizon.example.toml) to `event-horizon.toml` or pick a preset in **Models → Local model**.

Event Horizon is **not** locked to a single local model—`[tier2]` supports:
- **`engine = "llama_server"`** — Managed `llama-server` for **Ternary Bonsai 2.5 27B** or any GGUF model (+ optional `mmproj*.gguf` vision).
- **`engine = "openai_compat"`** — Connect to any running local/LAN OpenAI-compatible server (**SGLang**, **vLLM**, **Ollama**, **LM Studio**, remote `llama-server`), with automatic `/v1/models` discovery.
- **`engine = "managed_command"`** — Spawn and tear down a custom local launch script (e.g. `serve-nanbeige`, `vllm serve`, `sglang serve`) on demand and reclaim full GPU VRAM on `tier2 unload`.

Example (`Nanbeige4.3-3B-FP8` via a managed SGLang launcher):
```toml
primary_brain = "local"

[tier2]
enabled = true
engine = "managed_command"
preset = "nanbeige"
server_bin = "/home/you/.local/bin/serve-nanbeige"
external_base_url = "http://127.0.0.1:8000/v1"
model = "Nanbeige4.3-3B-FP8"
supports_vision = false
reasoning_budget = 0
lazy_start = true
```

---

## Frontier Models via ACP (Antigravity + Gemini Helium, Claude, Codex) & MCP

Event Horizon speaks the **Agent Client Protocol (ACP)** over stdio and automatically mounts its own safety-gated desktop control MCP server (`ehd --mcp-stdio`, exposing `launch_app`, `window_control`, `list_windows`, `ui_snapshot`, `capture_frame` with redacted multimodal PNG images, and `execute_action`).

### Antigravity (`agy acp`) + Gemini Helium (Fast & Smart PC Control)

```bash
# 1. Authenticate Event Horizon's isolated Antigravity profile once (mirrors T3 Code isolation):
./target/release/eh-cli acp login

# 2. Check status, switch models live, or prompt directly:
./target/release/eh-cli acp status
./target/release/eh-cli acp set-model gemini-helium --thought-level low
./target/release/eh-cli acp prompt "open settings and check display scaling" --wait
```

```toml
# event-horizon.toml
primary_brain = "acp"

[acp]
enabled = true
preset = "antigravity"          # also supports "claude", "codex", or "custom"
model = "gemini-helium"         # fast & smart PC control; also gemini-4-neon, claude-sonnet-5-5, etc.
thought_level = "low"           # low | medium | high | xhigh
allow_screenshots = true
```

*(If you already signed into `agy` globally via `agy login`, you can set `app_data_dir = "antigravity-cli"` under `[acp]` instead of running a separate login.)*

---

## Developer CLI & MCP Server

```bash
# Build full workspace (`event-horizon`, `ehd`, `eh-cli`)
cargo build --release

# Start local daemon (live control by default; Esc x 2 aborts anytime; pass --dry-run to simulate)
./target/release/ehd

# Inspect capabilities, open windows, live DOM, and capture
./target/release/eh-cli hello
./target/release/eh-cli windows
./target/release/eh-cli inspect-dom
./target/release/eh-cli capture

# Voice, Tier 2 planning, and autonomous runs
./target/release/eh-cli voice start
./target/release/eh-cli tier2 start
./target/release/eh-cli tier2 plan "click the Settings button"
./target/release/eh-cli tier2 unload
./target/release/eh-cli auto run "open settings and switch to dark theme" --delay-ms 2000

# Expose Event Horizon as a safety-gated MCP server for Claude / Codex / T3 Code / AGY
./target/release/ehd --mcp-stdio
```

---

## Core Design Principles

1. **Speed before smarts on the hot path.** Common navigation and command actions never wait on a multi-second VLM round-trip. Capture, diffing, ASR, and routing run on CPU in a single native process.
2. **UI DOM first, pixels second.** Prefer native accessibility trees (Windows UIA, Linux AT-SPI2) with `#N` element handles and pre-execution staleness checks. Fall back to vision only when the tree is opaque or insufficient.
3. **Tiered control, one state machine.** Every action—whether from a hotkey, voice command, steering nudge, local model, or ACP/MCP planner—flows through the same action executor, safety gate, and kill switch.
4. **Local-first, pluggable intelligence.** Core loop runs completely offline (`TinyASR` + `Needle 3` + `SIAN` + any local Tier 2 model). Cloud APIs, MCP servers, and ACP agents are first-class opt-in extensions.
5. **Reversible and interruptible by default.** Opt-in dry-run mode, confirmation gates for irreversible actions, automatic release of held keys/buttons, and a global double-`Esc` kill switch.

## Hardware Targets

| Profile | Compute | Active Tiers | Expected Feel |
| :--- | :--- | :--- | :--- |
| **Minimal / CPU-only** | 4+ CPU cores, ~2 GB free RAM | Tier 0 + Tier 1 (+ optional ACP / Tier 3 cloud) | Sub-250 ms reflex & voice-to-intent routing; frontier ACP for complex goals |
| **Compact Local GPU** | 6–8 GB VRAM GPU | Tier 0 + Tier 1 + Tier 1.5 SIAN + small Tier 2 (e.g. `Nanbeige4.3-3B-FP8` via SGLang / Ollama) | Fast fully offline desktop control (~40+ tok/s local planning) |
| **Recommended Local** | 8–12+ GB VRAM GPU (or unified Apple Silicon) | Tier 0 + Tier 1 + Tier 1.5 SIAN + Tier 2 (`Ternary Bonsai 2.5 27B` GGUF) | Rich local reasoning with offline vision fallback |
| **Hybrid / Frontier** | Any above + ACP / API / MCP | Tiers 0–3 (`agy acp` + **Gemini Helium**, Claude, Codex) | Local reflex speed plus frontier multimodal planning & recovery |

## Specification Map

| Document | Scope |
| :--- | :--- |
| [01-architecture.md](docs/01-architecture.md) | System topology, Rust/C/C++ crate layout, threading model, latency & memory budgets |
| [02-tiered-control.md](docs/02-tiered-control.md) | Tiers 0–3, state machine, the 3 control flows, live steering, "feel" tuning knobs |
| [03-os-layer.md](docs/03-os-layer.md) | Cross-OS `OsBackend` contract, UI DOM `#N` indexing, staleness checks, capture & input shims |
| [04-models-and-training.md](docs/04-models-and-training.md) | TinyASR, SAN/Needle, Tier 2 local models, C/C++ FFI boundaries, fine-tuning strategy |
| [05-protocols-and-ipc.md](docs/05-protocols-and-ipc.md) | Local daemon IPC, canonical action grammar, MCP server/client, ACP lifecycle, OpenAI-compatible API |
| [06-safety-and-feel.md](docs/06-safety-and-feel.md) | Dry-run, risk gates, double-`Esc` kill switch, privacy rules, feel-calibration telemetry |
| [07-roadmap.md](docs/07-roadmap.md) | Phased build plan, acceptance criteria, open questions |
| [08-screen-jepa.md](docs/08-screen-jepa.md) | **SIAN** (Simple Image Attention Network) + `EH-JEPA` — FFN-free screen encoder, state/blocker classifier, action verifier & decoder-free candidate scorer |

## Influences & Key References

- [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and its [Rust runtime](https://github.com/dkaraush/tinyasr) provide live captions and final transcripts.
- [Whistle (Cactus Compute)](https://cactuscompute.com/blog/whistle) provides 80 ms speech embeddings for enrolled shortcuts.
- Fast routing: [Simple Attention Networks / Needle (Cactus Compute)](https://cactuscompute.com/blog/simple-attention-networks) — FFN-free attention architecture for retrieval/tool-calling
- Fast screen perception & dynamics: **[SIAN](https://github.com/osailabs/SIAN.git)** (standalone osailabs repo; FFN-free vision attention trained with **LeJEPA + SIGReg**, plus **UI-JEPA** and **GUI-JEPA** decoder-free latent action scoring)
- Control-loop & accessibility inspiration: [Freefall](https://github.com/walidboulanouar/freefall/tree/main) — MIT-licensed voice + screen agent (split daemon/brain, `#N` element grounding, staleness checks, dry-run, double-`Esc`)
- Local Tier 2 targets: PrismML **Ternary Bonsai 2.5 27B** (`Q2_0` / `PTQ1_0` / `PQ2_0`, MTP speculative decoding) and OpenAI-compatible local engines (**Nanbeige4.3-3B-FP8** / SGLang / vLLM / Ollama / LM Studio)

## License

Event Horizon is licensed under the [Apache License, Version 2.0](LICENSE). Copyright © 2026 osailabs.
