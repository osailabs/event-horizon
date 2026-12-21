//! Native Windows `OsBackend` combining UIA COM, BitBlt tiled capture, and `SendInput`.

pub mod apps;
pub mod capture;
pub mod input;
pub mod uia;

use eh_core::{ElementRef, OsCapabilities, UiSnapshot, WindowInfo};

use crate::{
    CaptureResult, CaptureTarget, LowLevelEvent, OsBackend, OsError, SnapshotOpts, UiScope,
    VerifyResult,
};

pub struct WindowsBackend {
    uia: uia::UiaState,
    capture: capture::CaptureState,
    apps: apps::AppLauncher,
}

// SAFETY: `WindowsBackend` initializes COM in MTA (`COINIT_MULTITHREADED`) and is owned
// exclusively by the dedicated OS worker thread in `ehd`.
unsafe impl Send for WindowsBackend {}

impl WindowsBackend {
    pub fn new() -> Result<Self, OsError> {
        Ok(Self {
            uia: uia::UiaState::new()?,
            capture: capture::CaptureState::new(),
            apps: apps::AppLauncher::new(),
        })
    }
}

impl OsBackend for WindowsBackend {
    fn capabilities(&self) -> OsCapabilities {
        OsCapabilities {
            platform: "windows".into(),
            uia_dom: true,
            screen_capture: true,
            input_injection: true,
            global_kill_switch: true,
            per_monitor_dpi: true,
            elevated_process: false,
            notes: vec![
                "UIAutomationCore COM (MTA) + cached properties".into(),
                "BitBlt top-down DIB capture + 16x9 tiled dirty-mask hashing".into(),
                "SendInput + WH_KEYBOARD_LL double-Esc watchdog".into(),
            ],
        }
    }

    fn active_window(&self) -> Result<WindowInfo, OsError> {
        self.uia.active_window_hwnd().map(|(_, info)| info)
    }

    fn snapshot_ui(&mut self, _scope: UiScope, opts: &SnapshotOpts) -> Result<UiSnapshot, OsError> {
        self.uia.snapshot_active_window(opts)
    }

    fn lookup_element_ref(
        &self,
        snapshot_id: u64,
        element_id: u32,
    ) -> Result<ElementRef, OsError> {
        self.uia.lookup_element_ref(snapshot_id, element_id)
    }

    fn capture_frame(
        &mut self,
        target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError> {
        self.capture.capture(target, since_hash)
    }

    fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError> {
        self.uia.verify_element(handle, tolerance_px)
    }

    fn inject(&mut self, event: LowLevelEvent) -> Result<(), OsError> {
        match event {
            LowLevelEvent::SemanticPress {
                snapshot_id,
                element_id,
                fallback_center,
            } => self.uia.semantic_press(snapshot_id, element_id, fallback_center),
            LowLevelEvent::SemanticSetValue {
                snapshot_id,
                element_id,
                fallback_center,
                text,
                submit,
            } => self
                .uia
                .semantic_set_value(snapshot_id, element_id, fallback_center, &text, submit),
            LowLevelEvent::PointerClick {
                x,
                y,
                button,
                count,
            } => input::pointer_click(x, y, button, count),
            LowLevelEvent::PointerMove { x, y } => input::pointer_move_abs(x, y),
            LowLevelEvent::PointerMoveRel { dx, dy } => input::pointer_move_rel(dx, dy),
            LowLevelEvent::PointerDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                duration_ms,
            } => input::pointer_drag(from_x, from_y, to_x, to_y, button, duration_ms),
            LowLevelEvent::Scroll {
                dx,
                dy,
                unit,
                at,
                modifiers,
            } => {
                self.uia.ensure_target_focused();
                // If no explicit scroll point was supplied and the physical cursor is outside the
                // active window (e.g. parked on taskbar or another monitor), scroll at window center!
                let effective_at = at.or_else(|| {
                    let (_, win) = self.uia.active_window_hwnd().ok()?;
                    if !win.bounds.is_valid() {
                        return None;
                    }
                    let cur = input::cursor_position();
                    let inside = cur
                        .map(|(cx, cy)| {
                            cx >= win.bounds.x
                                && cx <= win.bounds.x + win.bounds.w
                                && cy >= win.bounds.y
                                && cy <= win.bounds.y + win.bounds.h
                        })
                        .unwrap_or(false);
                    if inside {
                        None
                    } else {
                        Some(win.bounds.center())
                    }
                });
                input::scroll(dx, dy, unit, effective_at, &modifiers)
            }
            LowLevelEvent::KeyChord { keys } => {
                self.uia.ensure_target_focused();
                input::key_chord(&keys)
            }
            LowLevelEvent::KeyHold { keys, hold_ms } => {
                self.uia.ensure_target_focused();
                input::key_hold(&keys, hold_ms)
            }
            LowLevelEvent::TypeText { text } => {
                self.uia.ensure_target_focused();
                input::type_text(&text)
            }
            LowLevelEvent::FocusWindow { window_id } => self.uia.focus_window(&window_id),
            LowLevelEvent::WindowControl { op, target } => {
                self.uia.window_control(op, target.as_deref())
            }
            LowLevelEvent::LaunchApp { query } => {
                let _ = self.apps.launch(&query)?;
                Ok(())
            }
        }
    }

    fn release_all_inputs(&mut self) -> Result<(), OsError> {
        input::release_all_inputs_raw();
        Ok(())
    }

    fn cursor_position(&self) -> Option<(i32, i32)> {
        input::cursor_position()
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        self.uia.list_windows()
    }
}
