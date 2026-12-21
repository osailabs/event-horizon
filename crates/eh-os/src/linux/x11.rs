//! Native X11 backend (`x11rb` + EWMH + `XTest` + `XGetImage`).
//!
//! Serves as:
//! - Primary window manager, capture, and input backend on X11 sessions.
//! - Companion fallback on Wayland + XWayland for cursor position (`QueryPointer`),
//!   XWayland window enumeration/control, and screen geometry probing.

use std::thread;
use std::time::Duration;

use eh_core::{MouseButton, Rect, ScrollUnit, WindowInfo, WindowOp};
use x11rb::connection::Connection;
use x11rb::protocol::xproto::{
    Atom, AtomEnum, ClientMessageData, ClientMessageEvent, ConnectionExt, EventMask, ImageFormat,
    Window, CLIENT_MESSAGE_EVENT,
};
use x11rb::protocol::xtest::ConnectionExt as XTestExt;
use x11rb::rust_connection::RustConnection;

use crate::linux::keys::{char_to_keysym, parse_linux_key, ALL_MODIFIER_KEYSYMS};
use crate::OsError;

const XTEST_KEY_PRESS: u8 = 2;
const XTEST_KEY_RELEASE: u8 = 3;
const XTEST_BUTTON_PRESS: u8 = 4;
const XTEST_BUTTON_RELEASE: u8 = 5;
const XTEST_MOTION_NOTIFY: u8 = 6;

pub struct X11State {
    conn: RustConnection,
    root: Window,
    screen_w: u16,
    screen_h: u16,
    min_keycode: u8,
    max_keycode: u8,
    atom_net_active_window: Atom,
    atom_net_client_list: Atom,
    atom_net_wm_name: Atom,
    atom_net_wm_pid: Atom,
    atom_net_wm_state: Atom,
    atom_net_wm_state_max_horz: Atom,
    atom_net_wm_state_max_vert: Atom,
    atom_net_wm_state_hidden: Atom,
    atom_net_close_window: Atom,
    atom_utf8_string: Atom,
    atom_wm_change_state: Atom,
    has_xtest: bool,
}

impl X11State {
    pub fn connect() -> Result<Self, OsError> {
        let (conn, screen_num) = RustConnection::connect(None)
            .map_err(|e| OsError::Platform(format!("X11 connect failed: {e}")))?;
        let setup = conn.setup();
        let screen = &setup.roots[screen_num];
        let root = screen.root;
        let screen_w = screen.width_in_pixels;
        let screen_h = screen.height_in_pixels;
        let min_keycode = setup.min_keycode;
        let max_keycode = setup.max_keycode;

        let intern = |name: &[u8]| -> Atom {
            conn.intern_atom(false, name)
                .ok()
                .and_then(|c| c.reply().ok())
                .map(|r| r.atom)
                .unwrap_or(0)
        };

        let has_xtest = conn
            .xtest_get_version(2, 2)
            .ok()
            .and_then(|c| c.reply().ok())
            .is_some();

        Ok(Self {
            atom_net_active_window: intern(b"_NET_ACTIVE_WINDOW"),
            atom_net_client_list: intern(b"_NET_CLIENT_LIST"),
            atom_net_wm_name: intern(b"_NET_WM_NAME"),
            atom_net_wm_pid: intern(b"_NET_WM_PID"),
            atom_net_wm_state: intern(b"_NET_WM_STATE"),
            atom_net_wm_state_max_horz: intern(b"_NET_WM_STATE_MAXIMIZED_HORZ"),
            atom_net_wm_state_max_vert: intern(b"_NET_WM_STATE_MAXIMIZED_VERT"),
            atom_net_wm_state_hidden: intern(b"_NET_WM_STATE_HIDDEN"),
            atom_net_close_window: intern(b"_NET_CLOSE_WINDOW"),
            atom_utf8_string: intern(b"UTF8_STRING"),
            atom_wm_change_state: intern(b"WM_CHANGE_STATE"),
            conn,
            root,
            screen_w,
            screen_h,
            min_keycode,
            max_keycode,
            has_xtest,
        })
    }

    pub fn screen_bounds(&self) -> Rect {
        Rect {
            x: 0,
            y: 0,
            w: self.screen_w as i32,
            h: self.screen_h as i32,
        }
    }

    pub fn has_xtest(&self) -> bool {
        self.has_xtest
    }

    pub fn cursor_position(&self) -> Option<(i32, i32)> {
        let rep = self.conn.query_pointer(self.root).ok()?.reply().ok()?;
        Some((rep.root_x as i32, rep.root_y as i32))
    }

    pub fn active_window(&self) -> Result<WindowInfo, OsError> {
        let win = self
            .get_u32_prop(self.root, self.atom_net_active_window)
            .filter(|&w| w != 0)
            .ok_or(OsError::NoActiveWindow)?;
        let info = self.window_info(win)?;
        // Reject Event Horizon's own UI AND XWayland's 1x1 (-100,-100) hidden focus proxy window
        if is_self_window(&info)
            || (info.pid == 0 && info.title.is_empty())
            || info.bounds.w <= 16
            || info.bounds.h <= 16
        {
            return Err(OsError::NoActiveWindow);
        }
        Ok(info)
    }

    pub fn list_windows(&self) -> Vec<WindowInfo> {
        let Ok(cookie) = self.conn.get_property(
            false,
            self.root,
            self.atom_net_client_list,
            AtomEnum::WINDOW,
            0,
            256,
        ) else {
            return Vec::new();
        };
        let Ok(reply) = cookie.reply() else {
            return Vec::new();
        };
        let Some(wins) = reply.value32() else {
            return Vec::new();
        };
        wins.filter_map(|w| self.window_info(w).ok())
            .filter(|info| !is_self_window(info) && (!info.title.is_empty() || !info.app.is_empty()))
            .collect()
    }

    fn window_info(&self, win: Window) -> Result<WindowInfo, OsError> {
        let title = self
            .get_string_prop(win, self.atom_net_wm_name)
            .or_else(|| self.get_string_prop(win, Atom::from(AtomEnum::WM_NAME)))
            .unwrap_or_default();
        let pid = self.get_u32_prop(win, self.atom_net_wm_pid).unwrap_or(0);
        let app = self
            .get_wm_class_app(win)
            .or_else(|| read_proc_comm(pid))
            .unwrap_or_else(|| "x11".into());
        let bounds = self.window_bounds(win).unwrap_or_default();
        Ok(WindowInfo {
            id: format!("x11:0x{win:x}"),
            pid,
            app,
            title,
            bounds,
            is_elevated: false,
        })
    }

    fn window_bounds(&self, win: Window) -> Option<Rect> {
        let geom = self.conn.get_geometry(win).ok()?.reply().ok()?;
        let tr = self
            .conn
            .translate_coordinates(win, self.root, 0, 0)
            .ok()?
            .reply()
            .ok()?;
        Some(Rect {
            x: tr.dst_x as i32,
            y: tr.dst_y as i32,
            w: geom.width as i32,
            h: geom.height as i32,
        })
    }

    fn get_u32_prop(&self, win: Window, atom: Atom) -> Option<u32> {
        if atom == 0 {
            return None;
        }
        let rep = self
            .conn
            .get_property(false, win, atom, AtomEnum::ANY, 0, 1)
            .ok()?
            .reply()
            .ok()?;
        let val = rep.value32()?.next();
        val
    }

    fn get_string_prop(&self, win: Window, atom: Atom) -> Option<String> {
        if atom == 0 {
            return None;
        }
        let rep = self
            .conn
            .get_property(false, win, atom, AtomEnum::ANY, 0, 1024)
            .ok()?
            .reply()
            .ok()?;
        if rep.value.is_empty() {
            return None;
        }
        let s = String::from_utf8_lossy(&rep.value)
            .trim_end_matches('\0')
            .to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    fn get_wm_class_app(&self, win: Window) -> Option<String> {
        let rep = self
            .conn
            .get_property(false, win, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 256)
            .ok()?
            .reply()
            .ok()?;
        if rep.value.is_empty() {
            return None;
        }
        let parts: Vec<&str> = rep
            .value
            .split(|&b| b == 0)
            .filter_map(|s| std::str::from_utf8(s).ok())
            .filter(|s| !s.is_empty())
            .collect();
        parts.last().or(parts.first()).map(|s| (*s).to_string())
    }

    pub fn focus_window_id(&self, window_id: &str) -> Result<(), OsError> {
        let hex = window_id
            .strip_prefix("x11:0x")
            .ok_or_else(|| OsError::Platform(format!("not an X11 window id: {window_id}")))?;
        let win = u32::from_str_radix(hex, 16)
            .map_err(|e| OsError::Platform(format!("invalid X11 window id '{window_id}': {e}")))?;
        self.activate_window(win)
    }

    pub fn window_control(&self, op: WindowOp, target: Option<&str>) -> Result<(), OsError> {
        let win = if let Some(q) = target {
            let ql = q.trim().to_ascii_lowercase();
            let matched = self.list_windows().into_iter().find(|w| {
                w.app.to_ascii_lowercase().contains(&ql)
                    || w.title.to_ascii_lowercase().contains(&ql)
            });
            let Some(info) = matched else {
                return Err(OsError::Platform(format!("no X11 window matching '{q}'")));
            };
            let hex = info.id.strip_prefix("x11:0x").unwrap_or("0");
            u32::from_str_radix(hex, 16).unwrap_or(0)
        } else {
            self.get_u32_prop(self.root, self.atom_net_active_window)
                .filter(|&w| w != 0)
                .ok_or(OsError::NoActiveWindow)?
        };

        if win == 0 {
            return Err(OsError::NoActiveWindow);
        }

        match op {
            WindowOp::Focus => self.activate_window(win),
            WindowOp::Minimize => self.send_root_client_message(
                win,
                self.atom_wm_change_state,
                [3, 0, 0, 0, 0], // IconicState = 3
            ),
            WindowOp::Maximize => {
                self.activate_window(win)?;
                self.send_root_client_message(
                    win,
                    self.atom_net_wm_state,
                    [1, self.atom_net_wm_state_max_horz, self.atom_net_wm_state_max_vert, 1, 0],
                )
            }
            WindowOp::Restore => {
                self.send_root_client_message(
                    win,
                    self.atom_net_wm_state,
                    [0, self.atom_net_wm_state_hidden, 0, 1, 0],
                )?;
                self.send_root_client_message(
                    win,
                    self.atom_net_wm_state,
                    [0, self.atom_net_wm_state_max_horz, self.atom_net_wm_state_max_vert, 1, 0],
                )?;
                self.activate_window(win)
            }
            WindowOp::Close => self.send_root_client_message(
                win,
                self.atom_net_close_window,
                [0, 1, 0, 0, 0],
            ),
        }
    }

    fn activate_window(&self, win: Window) -> Result<(), OsError> {
        let _ = self.atom_utf8_string;
        self.send_root_client_message(win, self.atom_net_active_window, [2, 0, 0, 0, 0])
    }

    fn send_root_client_message(
        &self,
        target_win: Window,
        msg_type: Atom,
        data: [u32; 5],
    ) -> Result<(), OsError> {
        let ev = ClientMessageEvent {
            response_type: CLIENT_MESSAGE_EVENT,
            format: 32,
            sequence: 0,
            window: target_win,
            type_: msg_type,
            data: ClientMessageData::from(data),
        };
        self.conn
            .send_event(
                false,
                self.root,
                EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
                ev,
            )
            .map_err(|e| OsError::Platform(format!("X11 send_event failed: {e}")))?;
        let _ = self.conn.flush();
        Ok(())
    }

    /// Capture raw BGRA8 pixels directly from the X11 root window via `XGetImage`.
    pub fn capture_rect_bgra(&self, req_bounds: Rect) -> Result<(Rect, Vec<u8>), OsError> {
        let x = req_bounds.x.clamp(0, (self.screen_w as i32 - 1).max(0));
        let y = req_bounds.y.clamp(0, (self.screen_h as i32 - 1).max(0));
        let max_w = (self.screen_w as i32 - x).max(1);
        let max_h = (self.screen_h as i32 - y).max(1);
        let w = req_bounds.w.clamp(1, max_w) as u16;
        let h = req_bounds.h.clamp(1, max_h) as u16;

        let reply = self
            .conn
            .get_image(ImageFormat::Z_PIXMAP, self.root, x as i16, y as i16, w, h, u32::MAX)
            .map_err(|e| OsError::Platform(format!("XGetImage request failed: {e}")))?
            .reply()
            .map_err(|e| OsError::Platform(format!("XGetImage reply failed: {e}")))?;

        let expected = (w as usize) * (h as usize) * 4;
        if reply.data.len() < expected {
            return Err(OsError::Platform(format!(
                "XGetImage returned unexpected pixel buffer ({} < {expected})",
                reply.data.len()
            )));
        }

        // X11 24/32-bit ZPixmap on little-endian x86_64/arm64 is already B,G,R,X -> force alpha=255.
        let mut bgra = reply.data[..expected].to_vec();
        for px in bgra.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Ok((
            Rect {
                x,
                y,
                w: w as i32,
                h: h as i32,
            },
            bgra,
        ))
    }

    // ---- XTest Input Injection ----

    fn ensure_xtest(&self) -> Result<(), OsError> {
        if !self.has_xtest {
            return Err(OsError::Platform("X11 XTest extension not available".into()));
        }
        Ok(())
    }

    pub fn pointer_move_abs(&self, x: i32, y: i32) -> Result<(), OsError> {
        self.ensure_xtest()?;
        self.conn
            .xtest_fake_input(XTEST_MOTION_NOTIFY, 0, 0, self.root, x as i16, y as i16, 0)
            .map_err(|e| OsError::Platform(format!("XTest move failed: {e}")))?;
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn pointer_move_rel(&self, dx: i32, dy: i32) -> Result<(), OsError> {
        self.ensure_xtest()?;
        self.conn
            .xtest_fake_input(XTEST_MOTION_NOTIFY, 1, 0, 0, dx as i16, dy as i16, 0)
            .map_err(|e| OsError::Platform(format!("XTest move_rel failed: {e}")))?;
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn pointer_click(
        &self,
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    ) -> Result<(), OsError> {
        self.ensure_xtest()?;
        let btn = match button {
            MouseButton::Left => 1u8,
            MouseButton::Middle => 2u8,
            MouseButton::Right => 3u8,
        };
        self.pointer_move_abs(x, y)?;
        thread::sleep(Duration::from_millis(10));
        for i in 0..count.max(1) {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_BUTTON_PRESS, btn, 0, self.root, 0, 0, 0);
            let _ = self.conn.flush();
            thread::sleep(Duration::from_millis(14));
            let _ = self
                .conn
                .xtest_fake_input(XTEST_BUTTON_RELEASE, btn, 0, self.root, 0, 0, 0);
            let _ = self.conn.flush();
            if i + 1 < count {
                thread::sleep(Duration::from_millis(28));
            }
        }
        Ok(())
    }

    pub fn pointer_drag(
        &self,
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        button: MouseButton,
        duration_ms: u32,
    ) -> Result<(), OsError> {
        self.ensure_xtest()?;
        let btn = match button {
            MouseButton::Left => 1u8,
            MouseButton::Middle => 2u8,
            MouseButton::Right => 3u8,
        };
        self.pointer_move_abs(from_x, from_y)?;
        thread::sleep(Duration::from_millis(12));
        let _ = self
            .conn
            .xtest_fake_input(XTEST_BUTTON_PRESS, btn, 0, self.root, 0, 0, 0);
        let _ = self.conn.flush();
        thread::sleep(Duration::from_millis(14));

        let steps = (duration_ms / 12).clamp(6, 48);
        let step_delay = Duration::from_millis((duration_ms / steps).max(4) as u64);
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let e = t * t * (3.0 - 2.0 * t);
            let cx = (from_x as f32 + (to_x - from_x) as f32 * e).round() as i32;
            let cy = (from_y as f32 + (to_y - from_y) as f32 * e).round() as i32;
            let _ = self.pointer_move_abs(cx, cy);
            thread::sleep(step_delay);
        }

        let _ = self
            .conn
            .xtest_fake_input(XTEST_BUTTON_RELEASE, btn, 0, self.root, 0, 0, 0);
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn scroll(
        &self,
        dx: i32,
        dy: i32,
        unit: ScrollUnit,
        at: Option<(i32, i32)>,
        modifiers: &[String],
    ) -> Result<(), OsError> {
        self.ensure_xtest()?;
        if let Some((x, y)) = at {
            self.pointer_move_abs(x, y)?;
            thread::sleep(Duration::from_millis(8));
        }

        let mut mod_codes = Vec::new();
        for m in modifiers {
            let k = parse_linux_key(m)?;
            if let Some((kc, _)) = self.keysym_to_keycode(k.keysym) {
                mod_codes.push(kc);
            }
        }
        for &kc in &mod_codes {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_PRESS, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();

        let v_steps = match unit {
            ScrollUnit::Line => dy,
            ScrollUnit::Pixel => (dy / 40).clamp(-30, 30),
        };
        let h_steps = match unit {
            ScrollUnit::Line => dx,
            ScrollUnit::Pixel => (dx / 40).clamp(-30, 30),
        };

        // X11 wheel buttons: 4=up, 5=down, 6=left, 7=right. Positive dy = scroll down.
        if v_steps != 0 {
            let btn = if v_steps > 0 { 5u8 } else { 4u8 };
            for _ in 0..v_steps.unsigned_abs().min(30) {
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_BUTTON_PRESS, btn, 0, self.root, 0, 0, 0);
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_BUTTON_RELEASE, btn, 0, self.root, 0, 0, 0);
            }
        }
        if h_steps != 0 {
            let btn = if h_steps > 0 { 7u8 } else { 6u8 };
            for _ in 0..h_steps.unsigned_abs().min(30) {
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_BUTTON_PRESS, btn, 0, self.root, 0, 0, 0);
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_BUTTON_RELEASE, btn, 0, self.root, 0, 0, 0);
            }
        }
        let _ = self.conn.flush();

        for &kc in mod_codes.iter().rev() {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_RELEASE, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn key_chord(&self, keys: &[String]) -> Result<(), OsError> {
        self.ensure_xtest()?;
        let mut codes = Vec::with_capacity(keys.len());
        for k in keys {
            let lk = parse_linux_key(k)?;
            let (kc, _) = self.keysym_to_keycode(lk.keysym).ok_or_else(|| {
                OsError::Platform(format!("X11 keycode lookup failed for '{k}'"))
            })?;
            codes.push(kc);
        }
        for &kc in &codes {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_PRESS, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
        thread::sleep(Duration::from_millis(12));
        for &kc in codes.iter().rev() {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_RELEASE, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn key_hold(&self, keys: &[String], hold_ms: u32) -> Result<(), OsError> {
        self.ensure_xtest()?;
        let mut codes = Vec::with_capacity(keys.len());
        for k in keys {
            let lk = parse_linux_key(k)?;
            let (kc, _) = self.keysym_to_keycode(lk.keysym).ok_or_else(|| {
                OsError::Platform(format!("X11 keycode lookup failed for '{k}'"))
            })?;
            codes.push(kc);
        }
        for &kc in &codes {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_PRESS, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
        thread::sleep(Duration::from_millis(hold_ms.clamp(20, 10_000) as u64));
        for &kc in codes.iter().rev() {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_KEY_RELEASE, kc, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn type_text(&self, text: &str) -> Result<(), OsError> {
        self.ensure_xtest()?;
        let shift_kc = self.keysym_to_keycode(0xffe1).map(|(kc, _)| kc);
        for ch in text.chars() {
            let sym = char_to_keysym(ch);
            if let Some((kc, need_shift)) = self.keysym_to_keycode(sym) {
                if need_shift {
                    if let Some(sk) = shift_kc {
                        let _ = self
                            .conn
                            .xtest_fake_input(XTEST_KEY_PRESS, sk, 0, self.root, 0, 0, 0);
                    }
                }
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_KEY_PRESS, kc, 0, self.root, 0, 0, 0);
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_KEY_RELEASE, kc, 0, self.root, 0, 0, 0);
                if need_shift {
                    if let Some(sk) = shift_kc {
                        let _ = self
                            .conn
                            .xtest_fake_input(XTEST_KEY_RELEASE, sk, 0, self.root, 0, 0, 0);
                    }
                }
            }
        }
        let _ = self.conn.flush();
        Ok(())
    }

    pub fn release_all_inputs(&self) {
        if !self.has_xtest {
            return;
        }
        for &sym in ALL_MODIFIER_KEYSYMS {
            if let Some((kc, _)) = self.keysym_to_keycode(sym) {
                let _ = self
                    .conn
                    .xtest_fake_input(XTEST_KEY_RELEASE, kc, 0, self.root, 0, 0, 0);
            }
        }
        for btn in [1u8, 2, 3] {
            let _ = self
                .conn
                .xtest_fake_input(XTEST_BUTTON_RELEASE, btn, 0, self.root, 0, 0, 0);
        }
        let _ = self.conn.flush();
    }

    fn keysym_to_keycode(&self, target: u32) -> Option<(u8, bool)> {
        let count = self.max_keycode.saturating_sub(self.min_keycode).saturating_add(1);
        let rep = self
            .conn
            .get_keyboard_mapping(self.min_keycode, count)
            .ok()?
            .reply()
            .ok()?;
        let per = rep.keysyms_per_keycode as usize;
        if per == 0 {
            return None;
        }
        for (i, chunk) in rep.keysyms.chunks(per).enumerate() {
            let kc = self.min_keycode.wrapping_add(i as u8);
            if chunk.first().copied() == Some(target) {
                return Some((kc, false));
            }
            if chunk.get(1).copied() == Some(target) {
                return Some((kc, true));
            }
        }
        None
    }
}

pub fn read_proc_comm(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn is_self_window(info: &WindowInfo) -> bool {
    let title_lc = info.title.to_ascii_lowercase();
    let app_lc = info.app.to_ascii_lowercase();
    title_lc.contains("event horizon command bar")
        || title_lc.contains("event horizon cursor")
        || app_lc == "event-horizon"
        || app_lc == "ehd"
}
