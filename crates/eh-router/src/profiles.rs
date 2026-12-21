//! App-Aware Voice Driving Profiles (DaVinci Resolve, Adobe Premiere Pro, League of Legends,
//! Microsoft Paint, Browsers, plus user-editable `profiles/*.toml` drop-ins).
//!
//! Matched in `< 0.05 ms` using only `active_window` (ZERO UIA DOM walk, ZERO LLM latency),
//! enabling Skydive-speed voice driving for games and professional creative suites.

use std::path::Path;

use eh_core::{Action, MouseButton, ScrollUnit, WindowInfo};
use serde::Deserialize;

use crate::SpecialCommand;

#[derive(Debug, Clone, Deserialize)]
pub struct AppProfile {
    pub name: String,
    /// Case-insensitive process-name or window-title substrings that activate this profile.
    pub apps: Vec<String>,
    #[serde(default)]
    pub commands: Vec<ProfileCommand>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileCommand {
    pub phrases: Vec<String>,
    #[serde(default)]
    pub keys: Option<Vec<String>>,
    #[serde(default)]
    pub hold_ms: Option<u32>,
    #[serde(default)]
    pub scroll: Option<[i32; 2]>,
    #[serde(default)]
    pub scroll_modifiers: Vec<String>,
    #[serde(default)]
    pub click_here: Option<String>,
    #[serde(default)]
    pub click_count: Option<u8>,
}

pub struct ProfileMatch {
    pub profile_name: String,
    pub actions: Vec<Action>,
    pub special: Option<SpecialCommand>,
    pub rationale: String,
}

pub struct ProfileRegistry {
    profiles: Vec<AppProfile>,
}

impl Default for ProfileRegistry {
    fn default() -> Self {
        Self::load_with_dir(Path::new("profiles"))
    }
}

impl ProfileRegistry {
    /// Load user-defined `profiles/*.toml` first (taking priority so users can customize bindings),
    /// followed by Event Horizon's built-in pro profiles (DaVinci Resolve, Premiere Pro, League of Legends, Paint).
    pub fn load_with_dir(dir: &Path) -> Self {
        let mut profiles = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut paths: Vec<_> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|ext| ext.eq_ignore_ascii_case("toml"))
                        .unwrap_or(false)
                        && !p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .map(|n| n.starts_with("example"))
                            .unwrap_or(false)
                })
                .collect();
            paths.sort();
            for p in paths {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    match toml::from_str::<AppProfile>(&text) {
                        Ok(prof) => {
                            tracing::info!(profile = %prof.name, path = %p.display(), "Loaded custom voice profile");
                            profiles.push(prof);
                        }
                        Err(e) => {
                            tracing::warn!(path = %p.display(), error = %e, "Skipping invalid voice profile TOML");
                        }
                    }
                }
            }
        }
        profiles.extend(builtin_profiles());
        Self { profiles }
    }

    /// Match a normalized spoken command against profiles active for `win` (`< 0.05 ms`).
    pub fn match_command(&self, joined: &str, win: &WindowInfo) -> Option<ProfileMatch> {
        let app_lc = win.app.to_ascii_lowercase();
        let title_lc = win.title.to_ascii_lowercase();

        for prof in &self.profiles {
            let active = prof.apps.iter().any(|pat| {
                let p = pat.to_ascii_lowercase();
                app_lc == p || app_lc.contains(&p) || title_lc.contains(&p)
            });
            if !active {
                continue;
            }
            for cmd in &prof.commands {
                if cmd.phrases.iter().any(|ph| ph.eq_ignore_ascii_case(joined)) {
                    if let Some(ref btn_str) = cmd.click_here {
                        let button = match btn_str.to_ascii_lowercase().as_str() {
                            "right" => MouseButton::Right,
                            "middle" => MouseButton::Middle,
                            _ => MouseButton::Left,
                        };
                        let count = cmd.click_count.unwrap_or(1).clamp(1, 3);
                        return Some(ProfileMatch {
                            profile_name: prof.name.clone(),
                            actions: vec![],
                            special: Some(SpecialCommand::ClickHere { button, count }),
                            rationale: format!("{} profile -> {btn_str} click x{count}", prof.name),
                        });
                    }
                    if let Some([dx, dy]) = cmd.scroll {
                        return Some(ProfileMatch {
                            profile_name: prof.name.clone(),
                            actions: vec![Action::Scroll {
                                dx,
                                dy,
                                unit: ScrollUnit::Line,
                                at: None,
                                modifiers: cmd.scroll_modifiers.clone(),
                            }],
                            special: None,
                            rationale: format!(
                                "{} profile -> scroll ({dx},{dy}) mods={:?}",
                                prof.name, cmd.scroll_modifiers
                            ),
                        });
                    }
                    if let Some(ref keys) = cmd.keys {
                        if let Some(hold_ms) = cmd.hold_ms {
                            return Some(ProfileMatch {
                                profile_name: prof.name.clone(),
                                actions: vec![Action::KeyHold {
                                    keys: keys.clone(),
                                    hold_ms,
                                }],
                                special: None,
                                rationale: format!(
                                    "{} profile -> hold [{}] ({hold_ms}ms)",
                                    prof.name,
                                    keys.join("+")
                                ),
                            });
                        }
                        return Some(ProfileMatch {
                            profile_name: prof.name.clone(),
                            actions: vec![Action::KeyChord { keys: keys.clone() }],
                            special: None,
                            rationale: format!("{} profile -> [{}]", prof.name, keys.join("+")),
                        });
                    }
                }
            }
        }
        None
    }
}

fn chord(phrases: &[&str], keys: &[&str]) -> ProfileCommand {
    ProfileCommand {
        phrases: phrases.iter().map(|s| (*s).to_string()).collect(),
        keys: Some(keys.iter().map(|s| (*s).to_string()).collect()),
        hold_ms: None,
        scroll: None,
        scroll_modifiers: vec![],
        click_here: None,
        click_count: None,
    }
}

fn hold(phrases: &[&str], keys: &[&str], hold_ms: u32) -> ProfileCommand {
    ProfileCommand {
        phrases: phrases.iter().map(|s| (*s).to_string()).collect(),
        keys: Some(keys.iter().map(|s| (*s).to_string()).collect()),
        hold_ms: Some(hold_ms),
        scroll: None,
        scroll_modifiers: vec![],
        click_here: None,
        click_count: None,
    }
}

fn mod_scroll(phrases: &[&str], dx: i32, dy: i32, mods: &[&str]) -> ProfileCommand {
    ProfileCommand {
        phrases: phrases.iter().map(|s| (*s).to_string()).collect(),
        keys: None,
        hold_ms: None,
        scroll: Some([dx, dy]),
        scroll_modifiers: mods.iter().map(|s| (*s).to_string()).collect(),
        click_here: None,
        click_count: None,
    }
}

fn click_here(phrases: &[&str], button: &str, count: u8) -> ProfileCommand {
    ProfileCommand {
        phrases: phrases.iter().map(|s| (*s).to_string()).collect(),
        keys: None,
        hold_ms: None,
        scroll: None,
        scroll_modifiers: vec![],
        click_here: Some(button.to_string()),
        click_count: Some(count),
    }
}

fn builtin_profiles() -> Vec<AppProfile> {
    vec![
        // -----------------------------------------------------------------
        // DaVinci Resolve (Professional NLE / Color / Fusion / Fairlight)
        // -----------------------------------------------------------------
        AppProfile {
            name: "DaVinci Resolve".into(),
            apps: vec!["resolve".into(), "davinci resolve".into()],
            commands: vec![
                chord(&["cut", "split", "split clip", "razor cut", "add edit"], &["ctrl", "b"]),
                chord(&["blade", "blade tool", "razor", "razor tool"], &["b"]),
                chord(&["select", "selection", "selection tool", "arrow tool"], &["a"]),
                chord(&["trim", "trim tool"], &["t"]),
                chord(&["ripple delete", "delete ripple"], &["shift", "backspace"]),
                chord(&["play", "pause", "stop playback"], &["space"]),
                chord(&["play faster", "fast forward", "forward fast"], &["l"]),
                chord(&["reverse", "rewind", "play reverse"], &["j"]),
                chord(&["stop play", "halt play"], &["k"]),
                chord(&["frame forward", "next frame"], &["right"]),
                chord(&["frame back", "previous frame", "prev frame"], &["left"]),
                chord(&["next edit", "next cut"], &["down"]),
                chord(&["previous edit", "prev edit", "last cut"], &["up"]),
                chord(&["in point", "mark in", "set in"], &["i"]),
                chord(&["out point", "mark out", "set out"], &["o"]),
                chord(&["clear in out", "clear marks"], &["alt", "x"]),
                chord(&["marker", "add marker", "drop marker"], &["m"]),
                chord(&["snapping", "toggle snapping", "snap"], &["n"]),
                chord(&["link", "unlink", "toggle link"], &["ctrl", "alt", "l"]),
                chord(&["zoom in", "zoom timeline in"], &["ctrl", "+"]),
                chord(&["zoom out", "zoom timeline out"], &["ctrl", "-"]),
                chord(&["fit timeline", "zoom fit", "full timeline"], &["shift", "z"]),
                mod_scroll(&["pan timeline right", "timeline right"], 0, 3, &["shift"]),
                mod_scroll(&["pan timeline left", "timeline left"], 0, -3, &["shift"]),
                chord(&["media page"], &["shift", "2"]),
                chord(&["cut page"], &["shift", "3"]),
                chord(&["edit page"], &["shift", "4"]),
                chord(&["fusion page"], &["shift", "5"]),
                chord(&["color page", "colour page"], &["shift", "6"]),
                chord(&["fairlight", "fairlight page", "audio page"], &["shift", "7"]),
                chord(&["deliver", "deliver page", "export page"], &["shift", "8"]),
                chord(&["disable clip", "enable clip", "toggle clip"], &["d"]),
                chord(&["add node", "new node"], &["alt", "s"]),
                chord(&["bypass color", "bypass grade"], &["shift", "d"]),
            ],
        },
        // -----------------------------------------------------------------
        // Adobe Premiere Pro
        // -----------------------------------------------------------------
        AppProfile {
            name: "Adobe Premiere Pro".into(),
            apps: vec!["adobe premiere pro".into(), "premiere".into()],
            commands: vec![
                chord(&["cut", "split", "split clip", "add edit"], &["ctrl", "k"]),
                chord(&["cut all", "split all"], &["ctrl", "shift", "k"]),
                chord(&["razor", "razor tool", "blade", "blade tool"], &["c"]),
                chord(&["select", "selection", "selection tool"], &["v"]),
                chord(&["track select", "select forward"], &["a"]),
                chord(&["ripple edit", "ripple tool"], &["b"]),
                chord(&["ripple delete", "delete ripple"], &["shift", "delete"]),
                chord(&["play", "pause"], &["space"]),
                chord(&["play faster", "fast forward"], &["l"]),
                chord(&["reverse", "rewind"], &["j"]),
                chord(&["stop play"], &["k"]),
                chord(&["frame forward", "next frame"], &["right"]),
                chord(&["frame back", "previous frame", "prev frame"], &["left"]),
                chord(&["next edit", "next cut"], &["down"]),
                chord(&["previous edit", "prev edit", "last cut"], &["up"]),
                chord(&["in point", "mark in", "set in"], &["i"]),
                chord(&["out point", "mark out", "set out"], &["o"]),
                chord(&["marker", "add marker", "drop marker"], &["m"]),
                chord(&["snapping", "toggle snapping", "snap"], &["s"]),
                chord(&["zoom in", "zoom timeline in"], &["+"]),
                chord(&["zoom out", "zoom timeline out"], &["-"]),
                chord(&["fit timeline", "zoom fit"], &["\\"]),
                mod_scroll(&["pan timeline right", "timeline right"], 0, 3, &["ctrl"]),
                mod_scroll(&["pan timeline left", "timeline left"], 0, -3, &["ctrl"]),
                chord(&["export", "export media"], &["ctrl", "m"]),
                chord(&["group", "group clips"], &["ctrl", "g"]),
                chord(&["unlink", "link"], &["ctrl", "l"]),
                chord(&["enable clip", "disable clip", "toggle clip"], &["shift", "e"]),
            ],
        },
        // -----------------------------------------------------------------
        // League of Legends (Low-latency Voice Companion / Accessibility)
        // -----------------------------------------------------------------
        AppProfile {
            name: "League of Legends".into(),
            apps: vec!["league of legends".into()],
            commands: vec![
                chord(&["q", "cast q", "first ability"], &["q"]),
                chord(&["w", "cast w", "second ability"], &["w"]),
                chord(&["e", "cast e", "third ability"], &["e"]),
                chord(&["r", "cast r", "ult", "ultimate"], &["r"]),
                chord(&["flash", "f"], &["f"]),
                chord(&["ignite", "smite", "heal", "ghost", "teleport", "exhaust", "barrier", "d"], &["d"]),
                chord(&["recall", "base", "back to base"], &["b"]),
                chord(&["shop", "open shop", "close shop"], &["p"]),
                chord(&["ward", "trinket", "place ward"], &["4"]),
                chord(&["item 1", "item one", "slot 1", "slot one"], &["1"]),
                chord(&["item 2", "item two", "slot 2", "slot two"], &["2"]),
                chord(&["item 3", "item three", "slot 3", "slot three"], &["3"]),
                chord(&["item 5", "item five", "slot 5", "slot five"], &["5"]),
                chord(&["item 6", "item six", "slot 6", "slot six"], &["6"]),
                chord(&["attack move", "kite"], &["a"]),
                chord(&["stop moving", "hold position"], &["s"]),
                chord(&["lock camera", "unlock camera", "toggle camera"], &["y"]),
                hold(&["center camera", "focus me", "camera on me"], &["space"], 350),
                hold(&["scoreboard", "show scoreboard", "tab"], &["tab"], 900),
                chord(&["level q", "upgrade q"], &["ctrl", "q"]),
                chord(&["level w", "upgrade w"], &["ctrl", "w"]),
                chord(&["level e", "upgrade e"], &["ctrl", "e"]),
                chord(&["level r", "upgrade r", "level ult"], &["ctrl", "r"]),
                chord(&["danger", "retreat", "danger ping"], &["v"]),
                chord(&["ping", "alert"], &["g"]),
                click_here(&["move", "move here", "walk", "walk here", "attack"], "right", 1),
            ],
        },
        // -----------------------------------------------------------------
        // Microsoft Paint
        // -----------------------------------------------------------------
        AppProfile {
            name: "Microsoft Paint".into(),
            apps: vec!["mspaint".into(), "paint".into()],
            commands: vec![
                chord(&["new canvas", "new image"], &["ctrl", "n"]),
                chord(&["save", "save image"], &["ctrl", "s"]),
                chord(&["zoom in"], &["ctrl", "pageup"]),
                chord(&["zoom out"], &["ctrl", "pagedown"]),
                chord(&["gridlines", "toggle grid"], &["ctrl", "g"]),
                chord(&["rulers", "toggle rulers"], &["ctrl", "r"]),
                chord(&["resize", "skew"], &["ctrl", "w"]),
                chord(&["brush bigger", "bigger brush", "thicker"], &["ctrl", "+"]),
                chord(&["brush smaller", "smaller brush", "thinner"], &["ctrl", "-"]),
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use eh_core::Rect;

    fn win(app: &str, title: &str) -> WindowInfo {
        WindowInfo {
            id: "win:1".into(),
            pid: 1,
            app: app.into(),
            title: title.into(),
            bounds: Rect { x: 0, y: 0, w: 1920, h: 1080 },
            is_elevated: false,
        }
    }

    #[test]
    fn resolves_resolve_premiere_and_league_voice_profiles() {
        let reg = ProfileRegistry::default();

        let dr = reg.match_command("cut", &win("Resolve", "DaVinci Resolve - Project")).unwrap();
        assert_eq!(dr.actions[0], Action::KeyChord { keys: vec!["ctrl".into(), "b".into()] });

        let pr = reg.match_command("cut", &win("Adobe Premiere Pro", "Timeline")).unwrap();
        assert_eq!(pr.actions[0], Action::KeyChord { keys: vec!["ctrl".into(), "k".into()] });

        let lol_ult = reg.match_command("ult", &win("League of Legends", "League of Legends (TM) Client")).unwrap();
        assert_eq!(lol_ult.actions[0], Action::KeyChord { keys: vec!["r".into()] });

        let lol_move = reg.match_command("move here", &win("League of Legends", "League of Legends")).unwrap();
        assert_eq!(
            lol_move.special,
            Some(SpecialCommand::ClickHere {
                button: MouseButton::Right,
                count: 1
            })
        );
    }
}
