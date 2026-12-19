# 03 — OS Layer & Accessibility Abstraction

The OS layer (`eh-os`) isolates every platform difference behind a clean, synchronous-friendly Rust trait executed on dedicated platform worker threads.

## What We Borrow (and Adapt) from Freefall

Freefall (`walidboulanouar/freefall`) proved several patterns worth adopting directly:
- **Split native OS layer from brain/orchestrator** (we go one step further and put both inside a Rust/C/C++ daemon for lower latency and memory).
- **Numbered accessibility elements (`#1`, `#2`, ...)** so fast models emit compact tokens like `press #7` instead of brittle pixel coordinates.
- **Pre-execution staleness re-check** right before clicking/typing: verify the referenced element still exists, matches role/label, and hasn't drifted outside tolerance.
- **Changed-frame-only capture** so idle screens cost almost zero CPU/bandwidth.
- **Dry-run default, confirmation gates, double-`Esc` emergency stop** with key/button release.
- **MCP exposure** so external agents can drive the same OS layer cleanly.

What we change:
- **No Python runtime on the hot path.**
- **Tiered fast routing** (Whistle embeddings + Needle/SAN) instead of sending every utterance straight to a general LLM.
- **First-class Windows & Linux backends** alongside macOS from day one of the trait design.

## Core `OsBackend` Contract

```rust
pub trait OsBackend: Send {
    /// Identify platform capabilities (e.g., wayland_portal, global_hook, uia_events).
    fn capabilities(&self) -> OsCapabilities;

    /// Metadata for the currently focused window (app id, pid, title, bounds, is_elevated).
    fn active_window(&self) -> Result<WindowInfo, OsError>;

    /// Snapshot visible, interactive UI elements in the target scope (active window by default).
    /// Must respect `opts.timeout` and `opts.max_elements`.
    fn snapshot_ui(&mut self, scope: UiScope, opts: SnapshotOpts) -> Result<UiSnapshot, OsError>;

    /// Capture a frame (full screen, active window, or region) if changed since `since_hash`.
    fn capture_frame(
        &mut self,
        target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError>;

    /// Re-verify an element handle right before injection (existence, bounds drift, role/label).
    fn verify_element(&self, handle: &ElementRef, tolerance_px: i32) -> Result<VerifyResult, OsError>;

    /// Execute a validated low-level OS event (mouse, keyboard, scroll, focus, semantic invoke).
    fn inject(&mut self, event: LowLevelEvent) -> Result<(), OsError>;

    /// Immediately release all keys/buttons held by Event Horizon (used by kill switch & errors).
    fn release_all_inputs(&mut self) -> Result<(), OsError>;
}
```

## Canonical UI DOM Snapshot (`#1..#N`)

The snapshot is intentionally **compact and token-frugal** so Needle/SAN and Bonsai can scan it fast:

```json
{
  "snapshotId": 42,
  "window": {
    "id": "win:0x104a2",
    "app": "Code",
    "title": "event-horizon — Visual Studio Code",
    "bounds": [0, 0, 1920, 1080]
  },
  "elements": [
    { "id": 1, "role": "button", "name": "Explorer", "bounds": [0, 48, 48, 48], "actions": ["press"], "focused": false, "sensitive": false },
    { "id": 2, "role": "textbox", "name": "Search", "bounds": [56, 80, 220, 26], "actions": ["focus", "set_value"], "focused": true, "sensitive": false },
    { "id": 3, "role": "textbox", "name": "Password", "bounds": [56, 120, 220, 26], "actions": ["focus"], "focused": false, "sensitive": true }
  ],
  "truncated": false,
  "hash": "a91f02..."
}
```

### Numbering & Compaction Rules
1. **Filter noise early:** Drop invisible, zero-size, off-screen, disabled non-informative containers, and purely decorative wrappers.
2. **Preserve semantic actions:** Prefer invoking native accessibility actions (`InvokePattern::Invoke`, `Toggle`, `Select`, `SetValue`, AT-SPI `DoAction`, AX `AXPress`) when safe and reliable; fall back to synthetic pointer/keyboard events targeting the verified element center when apps don't implement semantic invoke properly.
3. **Stable short-window IDs:** Keep `#N` stable across incremental updates when an element's runtime ID hasn't changed, minimizing flicker in the optional HUD overlay and avoiding mid-utterance renumbering races.
4. **Budget cap:** Default `max_elements = 200` for Tier 1 (ranked by visibility, focus proximity, cursor proximity, and interactive role), with optional scope narrowing (`dialog`, `menu`, `toolbar`, `near_cursor`).
5. **Sensitive-field tagging:** Automatically set `sensitive: true` for password/secret inputs (`IsPassword` on UIA, `ATSPI_ROLE_PASSWORD_TEXT` on Linux, `AXSecureTextField` on macOS). Never send their current value to any model or log (see [06-safety-and-feel.md](06-safety-and-feel.md)).
6. **Opaque-UI detection:** If a focused window yields very few elements (`< 3` interactive nodes) despite large pixel area or rapid visual change (e.g., games, canvas editors, remote desktop, VMs), mark `dom_opaque: true` so the router immediately enables Tier 2 vision fallback instead of wasting Tier 1 retries.

## Pre-Execution Staleness Check

Before any element-referenced action executes:
1. Resolve `ElementRef` `(snapshot_id, element_id, runtime_id, expected_role, expected_name, expected_bounds)`.
2. Re-query that node (fast single-node lookup, never a full tree walk).
3. Abort with `OsError::StaleElement` if:
   - The node no longer exists or is hidden/disabled,
   - The owning window lost focus unexpectedly (unless action explicitly targets a background window via semantic invoke),
   - `role` or `name` changed (e.g. "Save" swapped to "Delete"),
   - Bounds center shifted by more than `tolerance_px` (default `8 px`, configurable).
4. On `StaleElement`, trigger a fresh snapshot and retry *at most once* on Tier 1 only if a unique match still exists; otherwise escalate.

## Screen Capture & Frame-Delta Hashing

1. **Zero-copy / minimal-copy path:** Keep capture in native pixel buffers; downscale only for hashing or vision encoding.
2. **Changed-frame detection:** Compute a fast tiled perceptual hash (e.g., 16×9 or 32×18 luma grid) over the downscaled frame:
   - No changed tiles → return `CaptureResult::Unchanged` (no copy, no vision call).
   - Return **dirty tile bitmask + dirty bounding box** alongside the frame buffer so `EH-JEPA` (see [08-screen-jepa.md](08-screen-jepa.md)) can re-encode only changed tiles, and Tier 2 can optionally inspect only changed regions.
3. **Capture privacy:** Support app/window exclusion lists so selected windows (e.g. password managers) are never captured or hashed into telemetry.
4. **Vision frame prep:** When Tier 2 vision is triggered, resize preserving aspect ratio to the vision tower's native budget and optionally draw lightweight `#N` callout badges only if DOM + pixels are fused (Set-of-Mark mode — benchmark against clean image once Bonsai vision is live).

## Platform Backends

| Capability | Windows (`eh-os/windows`) | Linux (`eh-os/linux`) | macOS (`eh-os/macos`) |
| :--- | :--- | :--- | :--- |
| **Accessibility DOM** | `UIAutomationCore` COM (via Rust `windows` crate), cached `IUIAutomationCacheRequest` to cut cross-proc IPC | **AT-SPI2** over D-Bus (`org.a11y.atspi`), plus event listeners for focus/tree changes | `AXUIElement` Accessibility API |
| **Screen Capture** | Windows Graphics Capture (WGC) primary; DXGI Desktop Duplication fallback | **X11**: MIT-SHM / XComposite; **Wayland**: `xdg-desktop-portal` ScreenCast + PipeWire | `ScreenCaptureKit` |
| **Input Injection** | `SendInput` (Unicode text + virtual keys + hardware scan codes for games/apps) | **X11**: XTest / `uinput`; **Wayland**: `libei` via portal / compositor-specific / `ydotool` (`uinput`) fallback | `CGEventPost` |
| **Global Kill Switch Hook** | Dedicated thread `WH_KEYBOARD_LL` (Raw Input fallback for fullscreen) | `evdev` / XInput2 / Wayland global shortcut portal (document permission needs!) | `CGEventTap` (listen-only or intercept) |
| **DPI & Multi-Monitor** | Per-Monitor DPI v2 (`PMv2`) normalized to virtual desktop physical px | Logical + scale factor per output (`xrandr` / Wayland output scale) | Backing scale factor (Retina logical ↔ px) |
| **Key Platform Gotchas** | UIPI blocks injecting into elevated/admin windows from unelevated `ehd`; surface clear capability warning | Wayland fragments global hooks, capture & injection; Chromium/Electron apps may need `--force-renderer-accessibility` or `ACCESSIBILITY_ENABLED=1` | Requires explicit TCC grants for Accessibility, Screen Recording, and Input Monitoring |

### Coordinate Normalization Contract

All internal bounds and pointer coordinates use **signed physical desktop pixels `(x, y, w, h)`** paired with a `monitor_id` and `dpi_scale` field. Each OS backend translates once at the boundary—`eh-core`, `eh-control`, and models never do ad-hoc DPI math.
