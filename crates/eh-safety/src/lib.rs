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
    #[cfg(target_os = "linux")]
    eh_os::linux::release_all_inputs_raw();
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
                    "删除", "刪除", "清空", "擦除", "抹掉", "格式化", "卸载", "解除安裝", "移除",
                    "支付", "付款", "购买", "購買", "结账", "結帳", "结算", "結算", "下单", "下單",
                    "转账", "转帐", "轉帳", "轉賬", "汇款", "匯款", "发送", "發送", "傳送", "发布", "發佈", "發布",
                    "提交订单", "提交訂單", "密码", "密碼", "登录", "登入", "禁用安全",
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
                    "关闭", "關閉", "丢弃", "捨棄", "重置", "重設", "安装", "安裝",
                    "允许", "允許", "授权", "授權", "权限", "權限", "设置", "設置", "設定",
                    "覆盖", "覆蓋", "替换", "取代",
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
    #[cfg(target_os = "linux")]
    {
        linux_hook::spawn(window_ms)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = window_ms;
        let handle = std::thread::Builder::new()
            .name("eh-killswitch-noop".into())
            .spawn(|| {})
            .map_err(|e| format!("failed spawning kill-switch thread: {e}"))?;
        Ok(KillSwitchHandle { _thread: handle })
    }
}

#[cfg(target_os = "linux")]
mod linux_hook {
    use std::fs::File;
    use std::io::Read;
    use std::os::fd::AsRawFd;
    use std::thread;
    use std::time::{Duration, Instant};

    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::ConnectionExt;
    use x11rb::rust_connection::RustConnection;

    use super::{trigger_global_abort, KillSwitchHandle};

    // Linux `struct input_event` layout on 64-bit / 32-bit architectures
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RawInputEvent {
        tv_sec: libc::time_t,
        tv_usec: libc::suseconds_t,
        type_: u16,
        code: u16,
        value: i32,
    }

    const EV_KEY: u16 = 1;
    const KEY_ESC: u16 = 1;
    const KEYSYM_ESCAPE: u32 = 0xff1b;

    pub fn spawn(window_ms: u64) -> Result<KillSwitchHandle, String> {
        let win = Duration::from_millis(window_ms.max(100));
        let thread = thread::Builder::new()
            .name("eh-killswitch-linux".into())
            .spawn(move || {
                // Primary: read `/dev/input/event*` directly if user belongs to `input` group (works globally on Wayland & X11!)
                let evdev_files = open_readable_evdev_devices();
                if !evdev_files.is_empty() {
                    tracing::info!(
                        devices = evdev_files.len(),
                        window_ms,
                        "Linux global double-Esc kill switch active via /dev/input evdev"
                    );
                    run_evdev_loop(evdev_files, win);
                    return;
                }

                // Fallback: X11 QueryKeymap Escape transition watcher (works with zero extra permissions on X11 & XWayland)
                if let Ok((conn, _)) = RustConnection::connect(None) {
                    if let Some(esc_kc) = find_escape_keycode(&conn) {
                        tracing::info!(
                            keycode = esc_kc,
                            window_ms,
                            "Linux double-Esc kill switch active via X11 QueryKeymap"
                        );
                        run_x11_loop(conn, esc_kc, win);
                        return;
                    }
                }

                tracing::warn!(
                    "Linux global double-Esc kill switch inactive (add user to `input` group for Wayland evdev, or ensure X11 DISPLAY is active)"
                );
            })
            .map_err(|e| format!("failed spawning Linux kill-switch thread: {e}"))?;

        Ok(KillSwitchHandle { _thread: thread })
    }

    fn open_readable_evdev_devices() -> Vec<File> {
        let mut files = Vec::new();
        let Ok(rd) = std::fs::read_dir("/dev/input") else {
            return files;
        };
        for ent in rd.flatten() {
            let name = ent.file_name();
            if !name.to_string_lossy().starts_with("event") {
                continue;
            }
            if let Ok(f) = std::fs::OpenOptions::new().read(true).open(ent.path()) {
                unsafe {
                    let fd = f.as_raw_fd();
                    let flags = libc::fcntl(fd, libc::F_GETFL);
                    if flags >= 0 {
                        libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                    }
                }
                files.push(f);
            }
        }
        files
    }

    fn run_evdev_loop(mut files: Vec<File>, win: Duration) {
        let mut pollfds: Vec<libc::pollfd> = files
            .iter()
            .map(|f| libc::pollfd {
                fd: f.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let mut last_esc: Option<Instant> = None;
        let ev_size = std::mem::size_of::<RawInputEvent>();
        let mut buf = vec![0u8; ev_size];

        loop {
            let rc = unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, 250) };
            if rc <= 0 {
                continue;
            }
            for (i, pfd) in pollfds.iter_mut().enumerate() {
                if (pfd.revents & libc::POLLIN) == 0 {
                    continue;
                }
                pfd.revents = 0;
                while files[i].read_exact(&mut buf).is_ok() {
                    let ev: RawInputEvent =
                        unsafe { std::ptr::read_unaligned(buf.as_ptr() as *const RawInputEvent) };
                    if ev.type_ == EV_KEY && ev.code == KEY_ESC && ev.value == 1 {
                        let now = Instant::now();
                        if let Some(prev) = last_esc {
                            if now.duration_since(prev) <= win {
                                last_esc = None;
                                trigger_global_abort("double-Esc global kill switch (evdev)");
                                continue;
                            }
                        }
                        last_esc = Some(now);
                    }
                }
            }
        }
    }

    fn find_escape_keycode(conn: &RustConnection) -> Option<u8> {
        let setup = conn.setup();
        let min_kc = setup.min_keycode;
        let count = setup.max_keycode.saturating_sub(min_kc).saturating_add(1);
        let rep = conn.get_keyboard_mapping(min_kc, count).ok()?.reply().ok()?;
        let per = rep.keysyms_per_keycode as usize;
        if per == 0 {
            return None;
        }
        for (i, chunk) in rep.keysyms.chunks(per).enumerate() {
            if chunk.first().copied() == Some(KEYSYM_ESCAPE) {
                return Some(min_kc.wrapping_add(i as u8));
            }
        }
        None
    }

    fn run_x11_loop(conn: RustConnection, esc_kc: u8, win: Duration) {
        let byte_idx = (esc_kc / 8) as usize;
        let bit_mask = 1u8 << (esc_kc % 8);
        let mut was_down = false;
        let mut last_esc: Option<Instant> = None;

        loop {
            match conn.query_keymap().ok().and_then(|c| c.reply().ok()) {
                Some(rep) => {
                    let is_down = (rep.keys[byte_idx] & bit_mask) != 0;
                    if is_down && !was_down {
                        let now = Instant::now();
                        if let Some(prev) = last_esc {
                            if now.duration_since(prev) <= win {
                                last_esc = None;
                                trigger_global_abort("double-Esc global kill switch (x11)");
                            } else {
                                last_esc = Some(now);
                            }
                        } else {
                            last_esc = Some(now);
                        }
                    }
                    was_down = is_down;
                }
                None => break,
            }
            thread::sleep(Duration::from_millis(16));
        }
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
    fn chinese_labels_follow_the_same_risk_tiers_as_english() {
        let press = Action::Press {
            snapshot_id: 1,
            element_id: 1,
        };
        for label in ["永久删除", "刪除檔案", "确认转账", "支付订单", "发送", "格式化"] {
            assert_eq!(
                classify_risk(&press, Some(label), false),
                RiskClass::Irreversible,
                "{label}"
            );
        }
        assert_eq!(classify_risk(&press, Some("设置"), false), RiskClass::Sensitive);
        assert_eq!(classify_risk(&press, Some("搜索"), false), RiskClass::Reversible);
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
