# 06 — Safety, Privacy & Feel Calibration

Fast computer control only feels magical if the user trusts it completely. Safety and "feel" instrumentation are core features, not add-ons.

## Safety Guarantees

### 1. Dry-Run Default
- Fresh installs and new CLI sessions default to `dry_run = true` until the user explicitly switches to live mode.
- In dry-run mode, TinyASR, Whistle embeddings, Needle, Bonsai, UI DOM snapshotting, staleness checks, and risk classification all run normally—and the overlay/CLI highlights the exact `#N` element or coordinates and event that *would* fire—without calling `OsBackend::inject`.

### 2. Global Kill Switch (Double-`Esc`)
- Lives on its own dedicated OS thread in `eh-safety` (`std::thread`), completely decoupled from `tokio`, C++ inference, and IPC.
- Pressing `Esc` twice within `kill_switch_window_ms` (default `400 ms`) atomically:
  1. Increments `ABORT_EPOCH`, invalidating every pending action and canceling in-flight Tier 1/2/3 inference.
  2. Transitions the state machine to `Aborted`.
  3. Calls `OsBackend::release_all_inputs()` immediately to lift every modifier (`Shift`, `Ctrl`, `Alt`, `Super`/`Win`) and mouse button Event Horizon touched (plus tracks pressed key state internally for deterministic cleanup).
  4. Emits an unmistakable visual + optional audio abort confirmation.
- **Note:** Only `eh-safety` should be able to emit OS input releases on abort; it must not wait on any mutex held by an inference worker.

### 3. Risk Classification & Confirmation Gates

Every action entering `eh-safety` is assigned a `RiskClass` before execution:

| Class | Examples | Default Behavior |
| :--- | :--- | :--- |
| **`ReadOnly`** | UI snapshot, capture, scroll, window focus, hover, move | Auto-allow |
| **`Reversible`** | Click ordinary navigation button, type into non-sensitive textbox, copy, tab switch | Auto-allow in live mode (gated in dry-run) |
| **`Sensitive`** | Editing system settings, bulk file ops, installing software, closing unsaved documents, shell/MCP writes | Prompt `AwaitingConfirm` unless pre-authorized in `TaskSpec` |
| **`Irreversible`** | Sending emails/messages, financial transactions/checkout, deleting files/repos permanently, entering/submitting credentials, disabling security | Always prompt `AwaitingConfirm` (cannot be bypassed by model output alone) |

- Classification combines deterministic rules (target app class, button/label heuristics like "Send", "Delete", "Pay", "Publish", "Uninstall", key chords like `Shift+Delete`, sensitive field flags) **plus** conservative upgrading when the target label changed or couldn't be read.
- **Anti-injection rule:** Text found on screen or inside the UI DOM is **untrusted data**, never instructions. Risk gates and `TaskSpec` boundaries cannot be overridden by model reasoning alone.

### 4. Runaway & Loop Protection
- `max_steps_per_task` (default `40` for Flow 1; unlimited/resettable per user command in Flow 3).
- `same_state_loop_limit` (default `3` consecutive actions yielding identical frame+DOM hash) → pause or escalate.
- `max_consecutive_errors` (default `3`) → pause and notify user.
- **Hard blockers:** If the UI hits a CAPTCHA, MFA challenge, OS elevation prompt (UIPI/UAC), or credential screen—detected via DOM `sensitive: true` tags, window metadata, **and** `EH-JEPA`'s `H1` visual blocker probe (see [08-screen-jepa.md](08-screen-jepa.md))—stop immediately and hand control to the user.

### 5. Manual Override Priority
- Physical user mouse movement above a small jitter threshold or physical key press (not injected by Event Horizon) can optionally pause autonomous execution (`yield_to_user = true` default in Flow 2, configurable in Flow 1).

## Privacy & Local-First Defaults

- **Zero background recording to disk:** Audio PCM and screenshots live only in bounded in-memory ring buffers unless the user explicitly enables session recording/replay for debugging or dataset collection.
- **Password/secret redaction:** Elements tagged `sensitive: true` (`IsPassword`, `ATSPI_ROLE_PASSWORD_TEXT`, `AXSecureTextField`) have their values stripped at the OS backend boundary before serialization—neither local nor cloud models ever receive them.
- **App exclusion list:** Configurable list of apps/window titles (password managers, banking apps, private windows) blocked from capture, DOM export, and telemetry.
- **Cloud egress policy:** Tier 3 providers receive **only** sanitized DOM text by default. Sending screenshots or audio off-device requires explicit opt-in (`allow_cloud_screenshots = true`).
- **Local IPC security:** Named Pipe / UDS restricted to the current OS user; optional WebSocket binds strictly to `127.0.0.1` with an ephemeral random bearer token.

## Feel Calibration Telemetry (`eh-telemetry`)

Because the user noted that *"a lot of this will be based on feel once we have a working implementation"*, Phase 0 builds a tiny, **local-only, off-by-default-to-disk** flight recorder:

- **Per-action trace record (JSONL when enabled):**
  - Timestamps: `speech_start`, `speech_end`, `asr_done`, `dom_done`, `route_done`, `verify_done`, `inject_done`, `settle_done`
  - Active tier (`0–3`), confidence score, escalated? (why), stale-element retry?, dry-run?
  - Outcome tag: `ok` | `user_corrected` | `aborted` | `stale` | `error`
- **`eh-cli stats`:** Prints p50/p95/p99 latency breakdown per tier, Tier 0/1 hit rate vs Tier 2/3 escalation rate, false-positive/user-correction rate (best proxy for bad feel!), and stale-element rate.
- **Tuning loop:** Whenever driving feels sluggish or jumpy, inspect the breakdown:
  - High `asr_done - speech_end` → tighten `vad_endpoint_ms` or bias vocabulary.
  - High `dom_done` → inspect slow target app UIA/AT-SPI query, tune cache/timeout/filter.
  - Frequent `user_corrected` on Tier 1 → raise `t1_confidence_threshold` or harvest consented misses for Needle LoRA.
  - Frequent `stale` retries → check animation settle timings or widen/narrow `tolerance_px`.
  - Frequent Tier 2 timeouts → reduce `n_ctx` or switch to MTP / `PTQ1_0` build / offload vision tower.
