# 02 — Tiered Control & Control Flows

The goal is **"speed of thought"**: the human provides directional intent quickly by voice or keyboard, fast local layers handle 80–90% of mechanical execution in milliseconds, and heavier intelligence only wakes up to fill gaps, resolve ambiguity, or plan multi-step sequences.

## The Four Execution Tiers

| Tier | Name | Engine | Input | Output | Escalates When |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | Reflex | Native Rust rules, hotkeys, Whistle 80 ms speech embeddings, frame diff | Raw key/hotkey, audio frame, cached UI tree | Direct primitive (`click`, `scroll`, `nudge`, `focus`, `press_hotkey`, `cancel`, `confirm`) | Utterance doesn't match high-confidence command template or target isn't unique |
| **Tier 1** | Voice-to-Intent Router | Whistle streaming transcript + Needle / SAN (`.cact`, CPU) + `EH-JEPA` tags | Utterance + compact UI DOM (`#1..#N`) + `EH-JEPA` state tags + recent 3 actions | Typed single action (or short 2–3 step macro) + confidence score | Confidence `< T1_THRESHOLD`, target missing from DOM (opaque canvas), multi-step goal, or repeated failure |
| **Tier 1.5** | Latent Action Scorer | `EH-JEPA` (`H3`, GUI-JEPA style, decoder-free) | Screen latent `z_t` + candidate `(action, ROI)` set + instruction embedding | Single batched `argmax` candidate action + calibrated score (0 tokens decoded) | Ambiguous top-2 margin, opaque multi-step task, or free-form text generation needed |
| **Tier 2** | Local Gap-Filler | Ternary Bonsai 2.5 27B (GPU, optional vision tower) | User goal + utterance/history + DOM (or screenshot crop if opaque) | Next action / short plan / clarifying question / escalation request | Confidence `< T2_THRESHOLD`, `N` consecutive failed steps, or task exceeds local horizon |
| **Tier 3** | External Intelligence | OpenAI-compatible API, MCP tool server, or ACP agent | Full task brief + sanitized state / screenshot / sub-goal | Structured plan, clarifying Q&A, complex tool execution, or direct action batch | Returns control to Tiers 0–2 as soon as the sub-plan is concrete |

### Gap-Filling Principle ("Nudge + Fill")

When driving live, users naturally omit details ("open that PR and jump to the failing test", "nudge left, no, the other tab"). Event Horizon models every input as a **partial intent** attached to the live cursor, active window, and recent trajectory:

- Tier 0/1 handles unambiguous nudges immediately without resetting context.
- If a command references something ambiguous ("the other one", "that error"), Tier 1 declines cleanly instead of guessing and hands **only the gap**—along with the last action and candidate elements—to Tier 2 (or Tier 3), keeping the user in flow.
- **No silent double-execution:** Each observation carries a monotonic `state_seq`. An escalated decision is only executed if the UI state still matches (or passes staleness re-check); otherwise it is re-evaluated or dropped.

## Unified Runtime State Machine

All three control flows share one state machine in `eh-control`:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> PreflightQA: Autonomous E2E task submitted
    Idle --> Planning: Direct prompt / voice drive
    PreflightQA --> PreflightQA: Missing critical parameter
    PreflightQA --> Executing: Spec locked + user approves
    Planning --> Executing: Action / plan ready
    Executing --> Verifying: Action injected
    Verifying --> Executing: Step OK, more steps
    Verifying --> Escalating: Ambiguous / stale / failed / opaque UI
    Escalating --> Executing: Tier 2/3 resolves next step
    Executing --> AwaitingConfirm: Risk gate triggered
    AwaitingConfirm --> Executing: User approves (voice/key)
    AwaitingConfirm --> Paused: User declines / timeout
    Executing --> Steering: Live voice/key nudge arrives
    Steering --> Executing: Nudge merged into active plan
    Executing --> Paused: User pauses / max steps hit
    Paused --> Executing: Resume / refined instruction
    Executing --> Idle: Goal complete
    PreflightQA --> Aborted: Double-Esc kill switch
    Executing --> Aborted: Double-Esc kill switch
    Verifying --> Aborted: Double-Esc kill switch
    Escalating --> Aborted: Double-Esc kill switch
    AwaitingConfirm --> Aborted: Double-Esc kill switch
    Steering --> Aborted: Double-Esc kill switch
    Paused --> Aborted: Double-Esc kill switch
    Aborted --> Idle: Held inputs released + state reset
```

> **Note:** `Steering` is a non-destructive preemption: it increments `intent_epoch`, cancels any stale *pending* inference result from the old epoch, merges the user's nudge into the active task context, and continues execution without throwing away overall task state. In `Verifying`, **`EH-JEPA`'s `H2` transition predictor** compares predicted `ẑ_{t+1} = P(z_t, a)` against observed `z_{t+1}` in `< 5 ms` before falling back to Tier 2 vision verification (see [08-screen-jepa.md](08-screen-jepa.md)).

## The Three Control Flows

### Flow 1 — Autonomous End-to-End (Pre-Flight Interview → Uninterrupted Run)

**Use case:** Hand off a whole task ("file my expense report from these PDFs and email finance") and walk away once started.

1. **Task Intake:** User submits prompt via text or voice.
2. **Pre-Flight Questioning (`PreflightQA`):**
   - Tier 2 or Tier 3 inspects the prompt against current context (open apps, files, available MCP tools) and generates **targeted clarifying questions** to eliminate ambiguity *before* clicking anything.
   - Examples: target account/app, exact parameters, which files, what constitutes "done", and which actions are pre-authorized vs require confirmation.
   - Hard cap on round count (default: up to 3 concise rounds, multi-choice where possible) so the interview feels brisk, not bureaucratic.
3. **Locked Task Contract (`TaskSpec`):**
   - Goal statement, success criteria, allowed apps/domains, pre-approved risk classes, step/time budget, and escalation policy (local-only vs allowed Tier 3).
4. **Execution:** Runs straight through Tiers 0–3 without stopping *except* for:
   - Unapproved irreversible/high-risk actions (if not pre-authorized in `TaskSpec`),
   - Hard blockers requiring credentials, CAPTCHAs, or human-only MFA,
   - Kill switch or step/loop budget exhaustion.

### Flow 2 — Prompt + Live Guide (Co-Pilot Steering)

**Use case:** Kick off a task with a prompt, watch it run, and drop vocal or keyboard comments mid-flight ("skip the first two", "scroll slower", "use dark theme", "stop, click `#14` instead").

1. **Non-blocking steering channel:** Voice (push-to-talk or open-mic VAD) and quick keyboard bar remain live during `Executing` and `Verifying`.
2. **Nudge classification:** Incoming steering input is routed with highest priority:
   - **Hard override** ("stop", "wait", "back", "undo"): immediately interrupts next queued action.
   - **Direct correction** ("click Save", "scroll down more", "`#14`"): runs on Tier 0/1 immediately, pushes a correction note into task history so Tier 2/3 doesn't fight the user.
   - **Constraint update** ("ignore archived items from now on"): appended to live task constraints for all subsequent steps.
3. **No restart penalty:** Tier 2/3 in-flight requests from the old `intent_epoch` are discarded if superseded by a steering command.

### Flow 3 — Full Voice Drive

**Use case:** Hands-free rapid PC driving directly from voice (optionally paired with mouse hover/eye-position/cursor anchor or keyboard modifiers).

1. **Continuous or Push-to-Talk listening** via Whistle (streaming chunks + keyword biasing populated dynamically from the focused app's visible UI element labels!).
2. **Cursor & focus awareness:** Deictic phrases ("click this", "scroll here", "delete that word", "tab right") resolve against current cursor coordinates, focused element, and recent selection.
3. **Two-speed dispatch:**
   - Short directional commands ("left", "down three", "next tab", "enter", "escape", "undo") match Tier 0 speech embeddings or hot-word grammar immediately (`< 120 ms`).
   - Element-targeted commands ("open settings", "reply to Alex", "toggle mute") run through Tier 1 Needle against the live `#N` UI DOM (`< 250 ms`).
   - Gaps ("summarize this page and draft a reply saying I'll be there") transparently call Tier 2/3 while keeping voice responsive for cancellation or course correction.
4. **Adaptive feedback:** Optional subtle audio earcon or tiny HUD pulse for *heard*, *acted*, *escalating*, *blocked*—so the user never wonders whether the machine heard them.

## Dynamic Keyword Biasing Loop

A signature speed/accuracy multiplier for Whistle:
- Every time the focused window or top-level `#N` UI DOM changes significantly, `eh-control` extracts a small deduplicated vocabulary (app name, tab titles, button labels, menu items, user-defined aliases; capped e.g. 64–128 terms) and pushes it to Whistle's keyword-biasing list.
- This sharply cuts ASR errors on jargon, repo names, contacts, and toolbar labels without waiting for fine-tuning.

## "Feel" Tuning Knobs (To Calibrate Live)

All exposed in config (`event-horizon.toml`) and hot-reloadable without restart:

- `vad_endpoint_ms`: silence duration to finalize an utterance (fast driving wants shorter, e.g. `180–280 ms`; dictation wants longer, e.g. `500–800 ms`).
- `barge_in_enabled`: whether user voice interrupts an active action queue.
- `t0_embed_threshold`: minimum cosine similarity for direct Whistle embedding command execution.
- `t1_confidence_threshold`: minimum Needle routing confidence before escalating to Tier 2.
- `t2_confidence_threshold`: minimum Bonsai confidence before escalating to Tier 3.
- `nudge_step_px` / `scroll_step_lines` / `repeat_rate_ms`: physical feel of directional nudges.
- `post_action_settle_ms`: wait time before verifying UI state after an injection (app-overridable).
- `same_state_loop_limit`: consecutive identical frame+DOM hashes before halting/escalating.
- `dynamic_bias_max_terms`: max UI labels fed into Whistle keyword biasing.
- `feedback_mode`: `none` | `hud_minimal` | `earcon` | `both`.
