//! Win32 `SendInput` pointer/keyboard injection and lock-free `release_all_inputs_raw()`.

use std::mem::size_of;
use std::thread;
use std::time::Duration;

use eh_core::{MouseButton, ScrollUnit};
use windows::Win32::Foundation::POINT;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC,
    MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT, VIRTUAL_KEY,
    VK_BACK, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_F1, VK_F10, VK_F11, VK_F12, VK_F2, VK_F3,
    VK_F4, VK_F5, VK_F6, VK_F7, VK_F8, VK_F9, VK_HOME, VK_INSERT, VK_LCONTROL, VK_LEFT, VK_LMENU,
    VK_LSHIFT, VK_LWIN, VK_MEDIA_NEXT_TRACK, VK_MEDIA_PLAY_PAUSE, VK_MEDIA_PREV_TRACK, VK_NEXT,
    VK_OEM_1, VK_OEM_2, VK_OEM_3, VK_OEM_4, VK_OEM_5, VK_OEM_6, VK_OEM_7, VK_OEM_COMMA,
    VK_OEM_MINUS, VK_OEM_PERIOD, VK_OEM_PLUS, VK_PRIOR, VK_RCONTROL, VK_RETURN, VK_RIGHT, VK_RMENU,
    VK_RSHIFT, VK_RWIN, VK_SNAPSHOT, VK_SPACE, VK_TAB, VK_UP, VK_VOLUME_DOWN, VK_VOLUME_MUTE,
    VK_VOLUME_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
};

use crate::OsError;

fn send_inputs(inputs: &[INPUT]) -> Result<(), OsError> {
    if inputs.is_empty() {
        return Ok(());
    }
    let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        return Err(OsError::Platform(format!(
            "SendInput injected {sent}/{} events (target window may be elevated / blocked by UIPI)",
            inputs.len()
        )));
    }
    Ok(())
}

fn abs_coords(x: i32, y: i32) -> (i32, i32) {
    unsafe {
        let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
        let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
        let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1);
        let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1);
        let nx = (((x - vx) as i64 * 65535) / (vw as i64 - 1).max(1)).clamp(0, 65535) as i32;
        let ny = (((y - vy) as i64 * 65535) / (vh as i64 - 1).max(1)).clamp(0, 65535) as i32;
        (nx, ny)
    }
}

fn mouse_input(dx: i32, dy: i32, mouse_data: u32, flags: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: mouse_data,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0x4548_0001, // "EH" marker tag for self-injected events
            },
        },
    }
}

fn is_extended_vk(vk: VIRTUAL_KEY) -> bool {
    matches!(
        vk,
        VK_UP
            | VK_DOWN
            | VK_LEFT
            | VK_RIGHT
            | VK_HOME
            | VK_END
            | VK_PRIOR
            | VK_NEXT
            | VK_INSERT
            | VK_DELETE
            | VK_RCONTROL
            | VK_RMENU
            | VK_LWIN
            | VK_RWIN
    )
}

fn key_vk_input(vk: VIRTUAL_KEY, key_up: bool) -> INPUT {
    let scan = unsafe { MapVirtualKeyW(vk.0 as u32, MAPVK_VK_TO_VSC) as u16 };
    let mut flags = windows::Win32::UI::Input::KeyboardAndMouse::KEYBD_EVENT_FLAGS(0);
    if is_extended_vk(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    if key_up {
        flags |= KEYEVENTF_KEYUP;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0x4548_0001,
            },
        },
    }
}

fn key_unicode_input(code_unit: u16, key_up: bool) -> INPUT {
    let mut flags = KEYEVENTF_UNICODE;
    if key_up {
        flags |= KEYEVENTF_KEYUP;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(0),
                wScan: code_unit,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0x4548_0001,
            },
        },
    }
}

pub fn cursor_position() -> Option<(i32, i32)> {
    let mut pt = POINT::default();
    unsafe { GetCursorPos(&mut pt).ok()? };
    Some((pt.x, pt.y))
}

pub fn pointer_click(x: i32, y: i32, button: MouseButton, count: u8) -> Result<(), OsError> {
    let (nx, ny) = abs_coords(x, y);
    let (down, up) = match button {
        MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    };

    // Move first and pause briefly so Chromium/Electron/WPF/DirectX hit-testing updates before click!
    send_inputs(&[mouse_input(
        nx,
        ny,
        0,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )])?;
    thread::sleep(Duration::from_millis(10));

    for i in 0..count.max(1) {
        send_inputs(&[mouse_input(
            nx,
            ny,
            0,
            down | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])?;
        thread::sleep(Duration::from_millis(14));
        send_inputs(&[mouse_input(
            nx,
            ny,
            0,
            up | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])?;
        if i + 1 < count {
            thread::sleep(Duration::from_millis(28));
        }
    }
    Ok(())
}

pub fn pointer_move_abs(x: i32, y: i32) -> Result<(), OsError> {
    let (nx, ny) = abs_coords(x, y);
    send_inputs(&[mouse_input(
        nx,
        ny,
        0,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )])
}

pub fn pointer_move_rel(dx: i32, dy: i32) -> Result<(), OsError> {
    send_inputs(&[mouse_input(dx, dy, 0, MOUSEEVENTF_MOVE)])
}

/// Smooth interpolated mouse drag (`from -> to`) for Microsoft Paint strokes, Premiere Pro /
/// DaVinci Resolve timeline scrubbing & clip dragging, sliders, and game box-selection.
pub fn pointer_drag(
    from_x: i32,
    from_y: i32,
    to_x: i32,
    to_y: i32,
    button: MouseButton,
    duration_ms: u32,
) -> Result<(), OsError> {
    let (down, up) = match button {
        MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    };
    let (sx, sy) = abs_coords(from_x, from_y);
    send_inputs(&[mouse_input(
        sx,
        sy,
        0,
        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )])?;
    thread::sleep(Duration::from_millis(12));
    send_inputs(&[mouse_input(
        sx,
        sy,
        0,
        down | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )])?;
    thread::sleep(Duration::from_millis(14));

    let steps = (duration_ms / 12).clamp(6, 48);
    let step_delay = Duration::from_millis(((duration_ms / steps).max(4)) as u64);
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        // Ease-in-out for natural continuous tool strokes & timeline drags
        let e = t * t * (3.0 - 2.0 * t);
        let cx = (from_x as f32 + (to_x - from_x) as f32 * e).round() as i32;
        let cy = (from_y as f32 + (to_y - from_y) as f32 * e).round() as i32;
        let (nx, ny) = abs_coords(cx, cy);
        send_inputs(&[mouse_input(
            nx,
            ny,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])?;
        thread::sleep(step_delay);
    }

    let (ex, ey) = abs_coords(to_x, to_y);
    send_inputs(&[mouse_input(
        ex,
        ey,
        0,
        up | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
    )])
}

pub fn scroll(
    dx: i32,
    dy: i32,
    unit: ScrollUnit,
    at: Option<(i32, i32)>,
    modifiers: &[String],
) -> Result<(), OsError> {
    let mut mod_vks = Vec::with_capacity(modifiers.len());
    for m in modifiers {
        mod_vks.push(parse_vk(m)?);
    }

    if let Some((x, y)) = at {
        let (nx, ny) = abs_coords(x, y);
        send_inputs(&[mouse_input(
            nx,
            ny,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])?;
        thread::sleep(Duration::from_millis(8));
    }

    if !mod_vks.is_empty() {
        let downs: Vec<INPUT> = mod_vks.iter().map(|&vk| key_vk_input(vk, false)).collect();
        send_inputs(&downs)?;
        thread::sleep(Duration::from_millis(10));
    }

    let mut wheel_events = Vec::new();
    let scale = match unit {
        ScrollUnit::Line => 120,
        ScrollUnit::Pixel => 1,
    };
    if dy != 0 {
        // Canonical schema: positive dy = scroll down, negative dy = scroll up.
        // Win32 MOUSEEVENTF_WHEEL uses positive WHEEL_DELTA for scrolling UP, so negate dy.
        let delta = (dy.saturating_neg().saturating_mul(scale)) as u32;
        wheel_events.push(mouse_input(0, 0, delta, MOUSEEVENTF_WHEEL));
    }
    if dx != 0 {
        let delta = (dx.saturating_mul(scale)) as u32;
        wheel_events.push(mouse_input(0, 0, delta, MOUSEEVENTF_HWHEEL));
    }
    let res = send_inputs(&wheel_events);

    if !mod_vks.is_empty() {
        thread::sleep(Duration::from_millis(10));
        let ups: Vec<INPUT> = mod_vks
            .iter()
            .rev()
            .map(|&vk| key_vk_input(vk, true))
            .collect();
        let _ = send_inputs(&ups);
    }
    res
}

pub fn type_text(text: &str) -> Result<(), OsError> {
    let mut events = Vec::with_capacity(text.len() * 2);
    for ch in text.chars() {
        if ch == '\n' {
            events.push(key_vk_input(VK_RETURN, false));
            events.push(key_vk_input(VK_RETURN, true));
        } else if ch == '\t' {
            events.push(key_vk_input(VK_TAB, false));
            events.push(key_vk_input(VK_TAB, true));
        } else {
            let mut buf = [0u16; 2];
            for &unit in ch.encode_utf16(&mut buf).iter() {
                events.push(key_unicode_input(unit, false));
                events.push(key_unicode_input(unit, true));
            }
        }
    }
    send_inputs(&events)
}

pub fn parse_vk(key: &str) -> Result<VIRTUAL_KEY, OsError> {
    let k = key.trim().to_ascii_lowercase();
    let vk = match k.as_str() {
        "ctrl" | "control" | "lctrl" => VK_LCONTROL,
        "rctrl" => VK_RCONTROL,
        "shift" | "lshift" => VK_LSHIFT,
        "rshift" => VK_RSHIFT,
        "alt" | "lalt" => VK_LMENU,
        "ralt" => VK_RMENU,
        "win" | "super" | "meta" | "cmd" => VK_LWIN,
        "enter" | "return" => VK_RETURN,
        "esc" | "escape" => VK_ESCAPE,
        "tab" => VK_TAB,
        "space" | "spacebar" | " " => VK_SPACE,
        "backspace" | "bs" | "back" => VK_BACK,
        "delete" | "del" => VK_DELETE,
        "insert" | "ins" => VK_INSERT,
        "home" => VK_HOME,
        "end" => VK_END,
        "pageup" | "page_up" | "pgup" => VK_PRIOR,
        "pagedown" | "page_down" | "pgdn" => VK_NEXT,
        "up" | "arrowup" | "arrow_up" | "up_arrow" => VK_UP,
        "down" | "arrowdown" | "arrow_down" | "down_arrow" => VK_DOWN,
        "left" | "arrowleft" | "arrow_left" | "left_arrow" => VK_LEFT,
        "right" | "arrowright" | "arrow_right" | "right_arrow" => VK_RIGHT,
        "f1" => VK_F1,
        "f2" => VK_F2,
        "f3" => VK_F3,
        "f4" => VK_F4,
        "f5" => VK_F5,
        "f6" => VK_F6,
        "f7" => VK_F7,
        "f8" => VK_F8,
        "f9" => VK_F9,
        "f10" => VK_F10,
        "f11" => VK_F11,
        "f12" => VK_F12,
        "+" | "=" | "plus" | "equal" | "equals" => VK_OEM_PLUS,
        "-" | "_" | "minus" | "dash" => VK_OEM_MINUS,
        "," | "comma" => VK_OEM_COMMA,
        "." | "period" | "dot" => VK_OEM_PERIOD,
        "/" | "slash" => VK_OEM_2,
        ";" | "semicolon" => VK_OEM_1,
        "[" | "lbracket" => VK_OEM_4,
        "]" | "rbracket" => VK_OEM_6,
        "\\" | "backslash" => VK_OEM_5,
        "`" | "grave" | "backtick" => VK_OEM_3,
        "'" | "quote" => VK_OEM_7,
        "volume_up" | "volumeup" => VK_VOLUME_UP,
        "volume_down" | "volumedown" => VK_VOLUME_DOWN,
        "volume_mute" | "volumemute" | "mute" => VK_VOLUME_MUTE,
        "media_play_pause" | "play_pause" => VK_MEDIA_PLAY_PAUSE,
        "media_next" | "next_track" => VK_MEDIA_NEXT_TRACK,
        "media_prev" | "prev_track" => VK_MEDIA_PREV_TRACK,
        "printscreen" | "prtsc" | "snapshot" => VK_SNAPSHOT,
        s if s.len() == 1 => {
            let b = s.as_bytes()[0];
            if b.is_ascii_lowercase() {
                VIRTUAL_KEY((b - b'a' + b'A') as u16)
            } else if b.is_ascii_digit() {
                VIRTUAL_KEY(b as u16)
            } else {
                return Err(OsError::Platform(format!("unsupported key name: '{key}'")));
            }
        }
        _ => return Err(OsError::Platform(format!("unsupported key name: '{key}'"))),
    };
    Ok(vk)
}

pub fn key_chord(keys: &[String]) -> Result<(), OsError> {
    let mut vks = Vec::with_capacity(keys.len());
    for k in keys {
        vks.push(parse_vk(k)?);
    }
    let mut events = Vec::with_capacity(vks.len() * 2);
    for &vk in &vks {
        events.push(key_vk_input(vk, false));
    }
    for &vk in vks.iter().rev() {
        events.push(key_vk_input(vk, true));
    }
    send_inputs(&events)
}

/// Hold one or more keys down for `hold_ms` (e.g. game movement, camera lock, scoreboard, tool holds)
/// and release cleanly in reverse order.
pub fn key_hold(keys: &[String], hold_ms: u32) -> Result<(), OsError> {
    let mut vks = Vec::with_capacity(keys.len());
    for k in keys {
        vks.push(parse_vk(k)?);
    }
    let downs: Vec<INPUT> = vks.iter().map(|&vk| key_vk_input(vk, false)).collect();
    send_inputs(&downs)?;
    thread::sleep(Duration::from_millis(hold_ms.clamp(20, 10_000) as u64));
    let ups: Vec<INPUT> = vks.iter().rev().map(|&vk| key_vk_input(vk, true)).collect();
    send_inputs(&ups)
}

/// Immediately lifts all modifier keys and mouse buttons without acquiring any mutex.
/// Safe to invoke directly from the dedicated double-Esc kill switch watchdog thread.
pub fn release_all_inputs_raw() {
    let release_events = [
        key_vk_input(VK_LCONTROL, true),
        key_vk_input(VK_RCONTROL, true),
        key_vk_input(VK_LSHIFT, true),
        key_vk_input(VK_RSHIFT, true),
        key_vk_input(VK_LMENU, true),
        key_vk_input(VK_RMENU, true),
        key_vk_input(VK_LWIN, true),
        key_vk_input(VK_RWIN, true),
        mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP),
        mouse_input(0, 0, 0, MOUSEEVENTF_RIGHTUP),
        mouse_input(0, 0, 0, MOUSEEVENTF_MIDDLEUP),
    ];
    let _ = unsafe { SendInput(&release_events, size_of::<INPUT>() as i32) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_arrow_aliases_and_marks_extended_keys() {
        assert_eq!(parse_vk("left").unwrap(), VK_LEFT);
        assert_eq!(parse_vk("ArrowLeft").unwrap(), VK_LEFT);
        assert_eq!(parse_vk("left_arrow").unwrap(), VK_LEFT);
        assert_eq!(parse_vk("ArrowRight").unwrap(), VK_RIGHT);
        assert_eq!(parse_vk("arrow_up").unwrap(), VK_UP);
        assert_eq!(parse_vk("down_arrow").unwrap(), VK_DOWN);
        assert_eq!(parse_vk("spacebar").unwrap(), VK_SPACE);
        assert!(is_extended_vk(VK_LEFT));
        assert!(is_extended_vk(VK_RIGHT));
        assert!(is_extended_vk(VK_UP));
        assert!(is_extended_vk(VK_DOWN));
        assert!(!is_extended_vk(VK_RETURN));
    }
}
