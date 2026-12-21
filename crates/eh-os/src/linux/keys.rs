//! Canonical Event Horizon key names -> X11 KeySym and Linux evdev keycode mapping.
//!
//! Shared across Wayland `org.freedesktop.portal.RemoteDesktop` (`NotifyKeyboardKeysym` /
//! `NotifyKeyboardKeycode`) and X11 `XTest` backends so key chords, holds, and media keys match
//! the Windows backend 1:1.

use crate::OsError;

/// Both X11 KeySym and Linux evdev keycode (from `<linux/input-event-codes.h>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinuxKey {
    pub keysym: u32,
    pub evdev: i32,
}

// Linux mouse button codes (from `<linux/input-event-codes.h>`) used by RemoteDesktop portal.
pub const BTN_LEFT: i32 = 0x110; // 272
pub const BTN_RIGHT: i32 = 0x111; // 273
pub const BTN_MIDDLE: i32 = 0x112; // 274

// Modifier keysyms released unconditionally on global kill-switch abort.
pub const ALL_MODIFIER_KEYSYMS: &[u32] = &[
    0xffe3, // Control_L
    0xffe4, // Control_R
    0xffe1, // Shift_L
    0xffe2, // Shift_R
    0xffe9, // Alt_L
    0xffea, // Alt_R
    0xffeb, // Super_L
    0xffec, // Super_R
];

pub const ALL_MODIFIER_EVDEV: &[i32] = &[
    29,  // KEY_LEFTCTRL
    97,  // KEY_RIGHTCTRL
    42,  // KEY_LEFTSHIFT
    54,  // KEY_RIGHTSHIFT
    56,  // KEY_LEFTALT
    100, // KEY_RIGHTALT
    125, // KEY_LEFTMETA
    126, // KEY_RIGHTMETA
];

/// Map a canonical Event Horizon key name (matching `windows/input.rs::parse_vk`) to X11 KeySym + evdev code.
pub fn parse_linux_key(key: &str) -> Result<LinuxKey, OsError> {
    let k = key.trim().to_ascii_lowercase();
    let res = match k.as_str() {
        "ctrl" | "control" | "lctrl" => LinuxKey { keysym: 0xffe3, evdev: 29 },
        "rctrl" => LinuxKey { keysym: 0xffe4, evdev: 97 },
        "shift" | "lshift" => LinuxKey { keysym: 0xffe1, evdev: 42 },
        "rshift" => LinuxKey { keysym: 0xffe2, evdev: 54 },
        "alt" | "lalt" => LinuxKey { keysym: 0xffe9, evdev: 56 },
        "ralt" => LinuxKey { keysym: 0xffea, evdev: 100 },
        "win" | "super" | "meta" | "cmd" => LinuxKey { keysym: 0xffeb, evdev: 125 },
        "enter" | "return" => LinuxKey { keysym: 0xff0d, evdev: 28 },
        "esc" | "escape" => LinuxKey { keysym: 0xff1b, evdev: 1 },
        "tab" => LinuxKey { keysym: 0xff09, evdev: 15 },
        "space" | "spacebar" | " " => LinuxKey { keysym: 0x0020, evdev: 57 },
        "backspace" | "bs" | "back" => LinuxKey { keysym: 0xff08, evdev: 14 },
        "delete" | "del" => LinuxKey { keysym: 0xffff, evdev: 111 },
        "insert" | "ins" => LinuxKey { keysym: 0xff63, evdev: 110 },
        "home" => LinuxKey { keysym: 0xff50, evdev: 102 },
        "end" => LinuxKey { keysym: 0xff57, evdev: 107 },
        "pageup" | "page_up" | "pgup" => LinuxKey { keysym: 0xff55, evdev: 104 },
        "pagedown" | "page_down" | "pgdn" => LinuxKey { keysym: 0xff56, evdev: 109 },
        "up" | "arrowup" | "arrow_up" | "up_arrow" => LinuxKey { keysym: 0xff52, evdev: 103 },
        "down" | "arrowdown" | "arrow_down" | "down_arrow" => LinuxKey { keysym: 0xff54, evdev: 108 },
        "left" | "arrowleft" | "arrow_left" | "left_arrow" => LinuxKey { keysym: 0xff51, evdev: 105 },
        "right" | "arrowright" | "arrow_right" | "right_arrow" => LinuxKey { keysym: 0xff53, evdev: 106 },
        "f1" => LinuxKey { keysym: 0xffbe, evdev: 59 },
        "f2" => LinuxKey { keysym: 0xffbf, evdev: 60 },
        "f3" => LinuxKey { keysym: 0xffc0, evdev: 61 },
        "f4" => LinuxKey { keysym: 0xffc1, evdev: 62 },
        "f5" => LinuxKey { keysym: 0xffc2, evdev: 63 },
        "f6" => LinuxKey { keysym: 0xffc3, evdev: 64 },
        "f7" => LinuxKey { keysym: 0xffc4, evdev: 65 },
        "f8" => LinuxKey { keysym: 0xffc5, evdev: 66 },
        "f9" => LinuxKey { keysym: 0xffc6, evdev: 67 },
        "f10" => LinuxKey { keysym: 0xffc7, evdev: 68 },
        "f11" => LinuxKey { keysym: 0xffc8, evdev: 87 },
        "f12" => LinuxKey { keysym: 0xffc9, evdev: 88 },
        "+" | "plus" => LinuxKey { keysym: 0x002b, evdev: 13 },
        "=" | "equal" | "equals" => LinuxKey { keysym: 0x003d, evdev: 13 },
        "-" | "_" | "minus" | "dash" => LinuxKey { keysym: 0x002d, evdev: 12 },
        "," | "comma" => LinuxKey { keysym: 0x002c, evdev: 51 },
        "." | "period" | "dot" => LinuxKey { keysym: 0x002e, evdev: 52 },
        "/" | "slash" => LinuxKey { keysym: 0x002f, evdev: 53 },
        ";" | "semicolon" => LinuxKey { keysym: 0x003b, evdev: 39 },
        "[" | "lbracket" => LinuxKey { keysym: 0x005b, evdev: 26 },
        "]" | "rbracket" => LinuxKey { keysym: 0x005d, evdev: 27 },
        "\\" | "backslash" => LinuxKey { keysym: 0x005c, evdev: 43 },
        "`" | "grave" | "backtick" => LinuxKey { keysym: 0x0060, evdev: 41 },
        "'" | "quote" => LinuxKey { keysym: 0x0027, evdev: 40 },
        "volume_up" | "volumeup" => LinuxKey { keysym: 0x1008ff13, evdev: 115 },
        "volume_down" | "volumedown" => LinuxKey { keysym: 0x1008ff11, evdev: 114 },
        "volume_mute" | "volumemute" | "mute" => LinuxKey { keysym: 0x1008ff12, evdev: 113 },
        "media_play_pause" | "play_pause" => LinuxKey { keysym: 0x1008ff14, evdev: 164 },
        "media_next" | "next_track" => LinuxKey { keysym: 0x1008ff17, evdev: 163 },
        "media_prev" | "prev_track" => LinuxKey { keysym: 0x1008ff16, evdev: 165 },
        "printscreen" | "prtsc" | "snapshot" => LinuxKey { keysym: 0xff61, evdev: 99 },
        s if s.chars().count() == 1 => {
            let ch = s.chars().next().unwrap();
            let evdev = ascii_to_evdev(ch);
            if let Some(code) = evdev {
                LinuxKey {
                    keysym: char_to_keysym(ch),
                    evdev: code,
                }
            } else {
                return Err(OsError::Platform(format!("unsupported key name: '{key}'")));
            }
        }
        _ => return Err(OsError::Platform(format!("unsupported key name: '{key}'"))),
    };
    Ok(res)
}

/// Convert any Unicode character into an X11 KeySym (works with RemoteDesktop `NotifyKeyboardKeysym`).
pub fn char_to_keysym(ch: char) -> u32 {
    match ch {
        '\n' | '\r' => 0xff0d, // Return
        '\t' => 0xff09,        // Tab
        c if (0x20..=0x7e).contains(&(c as u32)) => c as u32,
        c if (0xa0..=0xff).contains(&(c as u32)) => c as u32,
        c => 0x0100_0000 | (c as u32), // X11 direct Unicode keysym encoding
    }
}

fn ascii_to_evdev(ch: char) -> Option<i32> {
    let code = match ch.to_ascii_lowercase() {
        '1' => 2,
        '2' => 3,
        '3' => 4,
        '4' => 5,
        '5' => 6,
        '6' => 7,
        '7' => 8,
        '8' => 9,
        '9' => 10,
        '0' => 11,
        'q' => 16,
        'w' => 17,
        'e' => 18,
        'r' => 19,
        't' => 20,
        'y' => 21,
        'u' => 22,
        'i' => 23,
        'o' => 24,
        'p' => 25,
        'a' => 30,
        's' => 31,
        'd' => 32,
        'f' => 33,
        'g' => 34,
        'h' => 35,
        'j' => 36,
        'k' => 37,
        'l' => 38,
        'z' => 44,
        'x' => 45,
        'c' => 46,
        'v' => 47,
        'b' => 48,
        'n' => 49,
        'm' => 50,
        _ => return None,
    };
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_keys_consistently_with_windows() {
        assert_eq!(parse_linux_key("ArrowLeft").unwrap().keysym, 0xff51);
        assert_eq!(parse_linux_key("left_arrow").unwrap().evdev, 105);
        assert_eq!(parse_linux_key("ctrl").unwrap().evdev, 29);
        assert_eq!(parse_linux_key("escape").unwrap().evdev, 1);
        assert_eq!(parse_linux_key("a").unwrap().keysym, b'a' as u32);
        assert_eq!(char_to_keysym('€'), 0x0100_20ac);
    }
}
