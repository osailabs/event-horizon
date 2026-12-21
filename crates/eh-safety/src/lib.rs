//! Safety gate, deterministic risk classifier, loop detector, and global double-Esc kill switch.

use std::sync::atomic::{AtomicU64, Ordering};

use eh_core::{Action, RiskClass};

static ABORT_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Current global monotonic abort epoch. Any pending action captured at an older epoch is dropped.
pub fn abort_epoch() -> u64 {
    ABORT_EPOCH.load(Ordering::SeqCst)
}

/// Atomically bumps `ABORT_EPOCH` and immediately releases all held modifier keys & mouse buttons.
/// Lock-free and safe to invoke directly from the dedicated OS kill-switch watchdog thread.
pub fn trigger_global_abort(reason: &str) -> u64 {
    let next = ABORT_EPOCH.fetch_add(1, Ordering::SeqCst) + 1;
    #[cfg(windows)]
    eh_os::windows::input::release_all_inputs_raw();
    tracing::warn!(abort_epoch = next, reason, "GLOBAL KILL SWITCH TRIGGERED — released all inputs");
    next
}

/// Deterministic risk classification before any OS event is injected.
/// UI text is untrusted data; irreversible/sensitive patterns cannot be bypassed by model confidence.
pub fn classify_risk(
    action: &Action,
    target_label: Option<&str>,
    target_sensitive: bool,
) -> RiskClass {
    if target_sensitive {
        return RiskClass::Irreversible;
    }

    match action {
        Action::Wait { .. }
        | Action::FocusWindow { .. }
        | Action::PointerMove { .. }
        | Action::PointerMoveRel { .. }
        | Action::Scroll { .. }
        | Action::Escalate { .. }
        | Action::AskUser { .. }
        | Action::Complete { .. } => RiskClass::ReadOnly,

        Action::PointerDrag { .. } | Action::KeyHold { .. } | Action::LaunchApp { .. } => {
            RiskClass::Reversible
        }

        Action::WindowControl { op, .. } => match op {
            eh_core::WindowOp::Focus => RiskClass::ReadOnly,
            eh_core::WindowOp::Minimize
            | eh_core::WindowOp::Maximize
            | eh_core::WindowOp::Restore => RiskClass::Reversible,
            eh_core::WindowOp::Close => RiskClass::Sensitive,
        },

        Action::KeyChord { keys } => {
            let norm: Vec<String> = keys.iter().map(|k| k.trim().to_ascii_lowercase()).collect();
            let has_shift = norm.iter().any(|k| k == "shift" || k == "lshift" || k == "rshift");
            let has_alt = norm.iter().any(|k| k == "alt" || k == "lalt" || k == "ralt");
            let has_ctrl = norm.iter().any(|k| k == "ctrl" || k == "control" || k == "lctrl");
            let has_del = norm.iter().any(|k| k == "delete" || k == "del");
            let has_f4 = norm.iter().any(|k| k == "f4");
            let has_w = norm.iter().any(|k| k == "w");

            if has_shift && has_del {
                RiskClass::Irreversible
            } else if (has_alt && has_f4) || (has_ctrl && has_w) {
                RiskClass::Sensitive
            } else {
                RiskClass::Reversible
            }
        }

        Action::Press { .. } | Action::SetValue { .. } | Action::PointerClick { .. } | Action::TypeText { .. } => {
            if let Some(label) = target_label {
                let lc = label.to_ascii_lowercase();
                for kw in [
                    "delete",
                    "permanently",
                    "erase",
                    "format",
                    "uninstall",
                    "pay ",
                    "purchase",
                    "checkout",
                    "place order",
                    "transfer",
                    "wire ",
                    "send",
                    "publish",
                    "submit order",
                    "password",
                    "passcode",
                    "sign in",
                    "disable security",
                ] {
                    if lc.contains(kw) {
                        return RiskClass::Irreversible;
                    }
                }
                for kw in [
                    "close",
                    "discard",
                    "reset",
                    "install",
                    "allow",
                    "grant",
                    "permission",
                    "settings",
                    "overwrite",
                    "replace",
                ] {
                    if lc.contains(kw) {
                        return RiskClass::Sensitive;
                    }
                }
            }
            RiskClass::Reversible
        }
    }
}

/// Detects runaway loops when consecutive actions yield identical `(dom_hash, frame_hash)`.
#[derive(Debug, Default)]
pub struct LoopDetector {
    last_sig: Option<String>,
    consecutive_same: u32,
}

impl LoopDetector {
    pub fn observe(&mut self, sig: String, limit: u32) -> bool {
        if self.last_sig.as_deref() == Some(sig.as_str()) {
            self.consecutive_same += 1;
        } else {
            self.last_sig = Some(sig);
            self.consecutive_same = 1;
        }
        self.consecutive_same >= limit.max(2)
    }

    pub fn reset(&mut self) {
        self.last_sig = None;
        self.consecutive_same = 0;
    }
}

/// Dedicated OS thread handle for the Windows `WH_KEYBOARD_LL` double-Esc kill switch.
pub struct KillSwitchHandle {
    _thread: std::thread::JoinHandle<()>,
}

/// Spawn the dedicated high-priority OS thread watching global `Esc` `Esc` within `window_ms`.
pub fn spawn_kill_switch_watchdog(window_ms: u64) -> Result<KillSwitchHandle, String> {
    #[cfg(windows)]
    {
        win_hook::spawn(window_ms)
    }
    #[cfg(not(windows))]
    {
        let _ = window_ms;
        let handle = std::thread::Builder::new()
            .name("eh-killswitch-noop".into())
            .spawn(|| {})
            .map_err(|e| format!("failed spawning kill-switch thread: {e}"))?;
        Ok(KillSwitchHandle { _thread: handle })
    }
}

#[cfg(windows)]
mod win_hook {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::System::SystemInformation::GetTickCount64;
    use windows::Win32::UI::Input::KeyboardAndMouse::VK_ESCAPE;
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, GetMessageW, SetWindowsHookExW, UnhookWindowsHookEx, HHOOK, KBDLLHOOKSTRUCT,
        MSG, WH_KEYBOARD_LL, WM_KEYDOWN, WM_SYSKEYDOWN,
    };

    use super::{trigger_global_abort, KillSwitchHandle};

    static WINDOW_MS: AtomicU64 = AtomicU64::new(400);
    static LAST_ESC_TICK_MS: AtomicU64 = AtomicU64::new(0);

    unsafe extern "system" fn ll_keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && (wparam.0 as u32 == WM_KEYDOWN || wparam.0 as u32 == WM_SYSKEYDOWN) {
            let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
            // Ignore synthetic events injected by Event Horizon itself
            if kb.dwExtraInfo != 0x4548_0001 && kb.vkCode == VK_ESCAPE.0 as u32 {
                let now = GetTickCount64();
                let prev = LAST_ESC_TICK_MS.swap(now, Ordering::SeqCst);
                let win = WINDOW_MS.load(Ordering::Relaxed);
                if prev > 0 && now.saturating_sub(prev) <= win {
                    LAST_ESC_TICK_MS.store(0, Ordering::SeqCst);
                    trigger_global_abort("double-Esc global kill switch");
                }
            }
        }
        CallNextHookEx(HHOOK::default(), code, wparam, lparam)
    }

    pub fn spawn(window_ms: u64) -> Result<KillSwitchHandle, String> {
        WINDOW_MS.store(window_ms.max(100), Ordering::Relaxed);
        let thread = thread::Builder::new()
            .name("eh-killswitch".into())
            .spawn(move || unsafe {
                match SetWindowsHookExW(WH_KEYBOARD_LL, Some(ll_keyboard_proc), None, 0) {
                    Ok(hook) => {
                        tracing::info!(window_ms, "Global double-Esc kill switch watchdog active");
                        let mut msg = MSG::default();
                        while GetMessageW(&mut msg, None, 0, 0).as_bool() {}
                        let _ = UnhookWindowsHookEx(hook);
                    }
                    Err(e) => {
                        tracing::error!("Failed to install WH_KEYBOARD_LL kill switch hook: {e}");
                    }
                }
            })
            .map_err(|e| format!("failed spawning kill-switch watchdog thread: {e}"))?;

        Ok(KillSwitchHandle { _thread: thread })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risk_classifier_blocks_sensitive_and_destructive_labels() {
        let press_safe = Action::Press {
            snapshot_id: 1,
            element_id: 1,
        };
        assert_eq!(
            classify_risk(&press_safe, Some("Explorer"), false),
            RiskClass::Reversible
        );
        assert_eq!(
            classify_risk(&press_safe, Some("Delete Repository Permanently"), false),
            RiskClass::Irreversible
        );
        assert_eq!(
            classify_risk(&press_safe, Some("Close Tab"), false),
            RiskClass::Sensitive
        );
        assert_eq!(
            classify_risk(&press_safe, Some("Input"), true),
            RiskClass::Irreversible
        );
        assert_eq!(
            classify_risk(
                &Action::KeyChord {
                    keys: vec!["shift".into(), "delete".into()]
                },
                None,
                false
            ),
            RiskClass::Irreversible
        );
    }

    #[test]
    fn loop_detector_fires_at_limit() {
        let mut ld = LoopDetector::default();
        assert!(!ld.observe("abc".into(), 3));
        assert!(!ld.observe("abc".into(), 3));
        assert!(ld.observe("abc".into(), 3));
        assert!(!ld.observe("def".into(), 3));
    }
}
