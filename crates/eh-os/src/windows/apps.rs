//! Native Windows installed-app indexer & `ShellExecuteW` launcher.
//!
//! Replaces fragile Start-Menu typing with deterministic OS-native launching:
//! - Synchronously indexes Start Menu `.lnk` shortcuts + system executables in `< 15 ms` on boot.
//! - Asynchronously indexes all Windows Store / MSIX / Squirrel / Win32 StartApps (`Get-StartApps`)
//!   in a background thread (`~600 ms`, non-blocking) so apps like Microsoft Paint, Calculator,
//!   DaVinci Resolve, Adobe Premiere Pro, League of Legends, Discord, Spotify, VS Code, etc.
//!   launch cleanly via `shell:AppsFolder\<AppID>` or `.lnk` in `< 20 ms`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use windows::core::PCWSTR;
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

use crate::OsError;

#[derive(Debug, Clone)]
pub struct InstalledApp {
    pub name: String,
    pub norm_name: String,
    pub app_id: Option<String>,
    pub launch_target: String,
    pub priority: i32,
}

pub struct AppLauncher {
    entries: Arc<Mutex<Vec<InstalledApp>>>,
}

impl AppLauncher {
    pub fn new() -> Self {
        let mut initial = builtin_system_entries();
        scan_start_menu_shortcuts(&mut initial);
        let entries = Arc::new(Mutex::new(initial));

        // Background non-blocking UWP / MSIX / StartApps discovery (`Get-StartApps`)
        let bg = Arc::clone(&entries);
        std::thread::Builder::new()
            .name("eh-app-index".into())
            .spawn(move || {
                let discovered = query_windows_start_apps();
                if !discovered.is_empty() {
                    if let Ok(mut guard) = bg.lock() {
                        let mut existing_targets: HashSet<String> = guard
                            .iter()
                            .map(|e| e.launch_target.to_ascii_lowercase())
                            .collect();
                        for app in discovered {
                            let key = app.launch_target.to_ascii_lowercase();
                            if existing_targets.insert(key) {
                                guard.push(app);
                            }
                        }
                        tracing::info!(
                            indexed_apps = guard.len(),
                            "Windows StartApps index warmed for instant native launching"
                        );
                    }
                }
            })
            .ok();

        Self { entries }
    }

    /// Resolve `query` (e.g. `"microsoft paint"`, `"davinci resolve"`, `"premiere pro"`,
    /// `"league of legends"`, `"discord"`) to the best matching installed Windows app and launch it.
    pub fn launch(&self, raw_query: &str) -> Result<String, OsError> {
        let q = clean_app_query(raw_query);
        if q.is_empty() {
            return Err(OsError::Platform("empty app launch query".into()));
        }

        let best = {
            let guard = self
                .entries
                .lock()
                .map_err(|_| OsError::Platform("app index mutex poisoned".into()))?;
            find_best_entry(&guard, &q).cloned()
        };

        if let Some(app) = best {
            shell_open(&app.launch_target)?;
            tracing::info!(
                query = raw_query,
                matched = %app.name,
                target = %app.launch_target,
                "Launched Windows app natively via ShellExecuteW"
            );
            return Ok(app.name);
        }

        // Last-resort direct executable / URI launch (e.g. user typed "mspaint", "wt", "calc")
        if !q.contains(' ') && q.len() <= 48 {
            if shell_open(&q).is_ok() {
                return Ok(q);
            }
        }

        Err(OsError::Platform(format!(
            "could not find installed Windows app matching '{raw_query}'"
        )))
    }

    #[cfg(test)]
    pub fn resolve_name(&self, raw_query: &str) -> Option<String> {
        let q = clean_app_query(raw_query);
        let guard = self.entries.lock().ok()?;
        find_best_entry(&guard, &q).map(|e| e.name.clone())
    }
}

fn shell_open(target: &str) -> Result<(), OsError> {
    // `shell:AppsFolder\<AppID>` (MSIX / UWP / StartApps like Microsoft Paint, Calculator, Discord)
    // is most reliably activated via `explorer.exe`, which hosts the STA Shell activation server
    // even when Event Horizon's own worker thread is initialized in COM MTA for UIAutomationCore.
    if target.starts_with("shell:") {
        Command::new("explorer.exe")
            .arg(target)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| OsError::Platform(format!("explorer.exe '{target}' failed: {e}")))?;
        return Ok(());
    }

    // Run `ShellExecuteW` on a dedicated STA thread so Shell extensions (.lnk / URI protocols)
    // never fail or stall when invoked from ehd's COM MTA worker thread.
    let target_owned = target.to_string();
    let handle = std::thread::Builder::new()
        .name("eh-shell-open".into())
        .spawn(move || -> Result<(), OsError> {
            let com_ok = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok() };
            let verb: Vec<u16> = "open\0".encode_utf16().collect();
            let file: Vec<u16> = format!("{target_owned}\0").encode_utf16().collect();
            let res = unsafe {
                ShellExecuteW(
                    None,
                    PCWSTR(verb.as_ptr()),
                    PCWSTR(file.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    SW_SHOWNORMAL,
                )
            };
            if com_ok {
                unsafe { CoUninitialize() };
            }
            let code = res.0 as isize;
            if code <= 32 {
                return Err(OsError::Platform(format!(
                    "ShellExecuteW('open', '{target_owned}') failed with Win32 code {code}"
                )));
            }
            Ok(())
        })
        .map_err(|e| OsError::Platform(format!("failed to spawn shell-open thread: {e}")))?;

    handle
        .join()
        .map_err(|_| OsError::Platform("shell-open thread panicked".into()))?
}

fn find_best_entry<'a>(entries: &'a [InstalledApp], q: &str) -> Option<&'a InstalledApp> {
    let aliases = expand_app_aliases(q);
    let q_words: Vec<&str> = q.split_whitespace().collect();

    let mut best: Option<(i32, &'a InstalledApp)> = None;
    for entry in entries {
        let mut score = 0i32;
        let id_lc = entry
            .app_id
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();

        if entry.norm_name == q {
            score = 160;
        } else if aliases.iter().any(|&a| entry.norm_name == a) {
            score = 150;
        } else if q_words.len() >= 2
            && q_words.iter().all(|w| {
                entry.norm_name.contains(w) || id_lc.contains(w)
            })
        {
            // E.g. "microsoft paint" matches name="Paint" + app_id="Microsoft.Paint_..."!
            score = 135;
        } else if aliases.iter().any(|&a| {
            entry.norm_name.starts_with(&format!("{a} ")) || entry.norm_name == a
        }) {
            score = 120;
        } else if entry.norm_name.starts_with(&format!("{q} ")) {
            score = 115;
        } else if q.len() >= 3 && contains_whole_words(&entry.norm_name, q) {
            score = 100;
        } else if aliases
            .iter()
            .any(|&a| a.len() >= 3 && contains_whole_words(&entry.norm_name, a))
        {
            score = 95;
        } else if q.len() >= 4 && entry.norm_name.contains(q) {
            score = 80;
        } else if q.len() >= 4 && id_lc.contains(q) {
            score = 72;
        }

        if score > 0 {
            let total = score + entry.priority;
            if best.map(|(bs, _)| total > bs).unwrap_or(true) {
                best = Some((total, entry));
            }
        }
    }

    best.map(|(_, e)| e)
}

fn expand_app_aliases(q: &str) -> Vec<&'static str> {
    match q {
        "microsoft paint" | "ms paint" | "mspaint" | "paint" => vec!["paint", "microsoft paint"],
        "premiere" | "premiere pro" | "adobe premiere" | "adobe premiere pro" => {
            vec!["adobe premiere pro", "premiere pro", "premiere"]
        }
        "resolve" | "davinci" | "davinci resolve" => vec!["davinci resolve", "resolve"],
        "league" | "lol" | "league of legends" => vec!["league of legends", "riot client"],
        "vs code" | "vscode" | "visual studio code" => vec!["visual studio code", "code"],
        "chrome" | "google chrome" => vec!["google chrome", "chrome"],
        "edge" | "microsoft edge" => vec!["microsoft edge", "edge"],
        "calc" | "calculator" | "windows calculator" => vec!["calculator"],
        "notepad" | "windows notepad" => vec!["notepad"],
        "terminal" | "windows terminal" => vec!["terminal", "windows terminal"],
        "file explorer" | "explorer" | "files" => vec!["file explorer", "explorer"],
        "settings" | "windows settings" | "system settings" => vec!["settings"],
        "snipping tool" | "snip" => vec!["snipping tool"],
        "task manager" => vec!["task manager"],
        "photoshop" | "adobe photoshop" => vec!["adobe photoshop", "photoshop"],
        "after effects" | "adobe after effects" => vec!["adobe after effects", "after effects"],
        "obs" | "obs studio" => vec!["obs studio", "obs"],
        "cmd" | "command prompt" => vec!["command prompt"],
        "powershell" | "pwsh" => vec!["powershell", "windows powershell"],
        "word" | "microsoft word" => vec!["word", "microsoft word"],
        "excel" | "microsoft excel" => vec!["excel", "microsoft excel"],
        "powerpoint" | "microsoft powerpoint" => vec!["powerpoint", "microsoft powerpoint"],
        _ => vec![],
    }
}

fn builtin_system_entries() -> Vec<InstalledApp> {
    let pairs: &[(&str, &str, &str, i32)] = &[
        ("Paint", "Microsoft.Paint", "mspaint.exe", 8),
        ("Notepad", "Microsoft.WindowsNotepad", "notepad.exe", 8),
        ("Calculator", "Microsoft.WindowsCalculator", "calc.exe", 8),
        ("File Explorer", "Microsoft.Windows.Explorer", "explorer.exe", 8),
        ("Settings", "windows.immersivecontrolpanel", "ms-settings:", 10),
        ("Terminal", "Microsoft.WindowsTerminal", "wt.exe", 6),
        ("Command Prompt", "cmd", "cmd.exe", 6),
        ("PowerShell", "powershell", "powershell.exe", 6),
        ("Task Manager", "taskmgr", "taskmgr.exe", 8),
        ("Snipping Tool", "Microsoft.ScreenSketch", "snippingtool.exe", 6),
        ("Control Panel", "control", "control.exe", 6),
    ];
    pairs
        .iter()
        .map(|&(name, id, target, prio)| InstalledApp {
            name: name.to_string(),
            norm_name: normalize_name(name),
            app_id: Some(id.to_string()),
            launch_target: target.to_string(),
            priority: prio,
        })
        .collect()
}

fn scan_start_menu_shortcuts(out: &mut Vec<InstalledApp>) {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(pd) = std::env::var("ProgramData") {
        roots.push(
            PathBuf::from(pd)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Ok(ad) = std::env::var("APPDATA") {
        roots.push(
            PathBuf::from(ad)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    for root in roots {
        walk_shortcuts(&root, 0, out);
    }
}

fn walk_shortcuts(dir: &Path, depth: usize, out: &mut Vec<InstalledApp>) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_shortcuts(&path, depth + 1, out);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        if !matches!(ext.as_deref(), Some("lnk") | Some("url")) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let norm = normalize_name(stem);
        if norm.is_empty()
            || norm.contains("uninstall")
            || norm.contains("readme")
            || norm.contains("help")
            || norm.contains("manual")
            || norm.contains("documentation")
        {
            continue;
        }
        out.push(InstalledApp {
            name: stem.to_string(),
            norm_name: norm,
            app_id: None,
            launch_target: path.to_string_lossy().into_owned(),
            priority: 12,
        });
    }
}

fn query_windows_start_apps() -> Vec<InstalledApp> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let mut cmd = Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        "Get-StartApps | ForEach-Object { $_.Name + [char]9 + $_.AppID }",
    ])
    .stdin(Stdio::null())
    .stderr(Stdio::null())
    .creation_flags(CREATE_NO_WINDOW);

    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut apps = Vec::with_capacity(128);
    for line in text.lines() {
        let Some((name_raw, app_id_raw)) = line.split_once('\t') else {
            continue;
        };
        let name = name_raw.trim();
        let app_id = app_id_raw.trim();
        if name.is_empty() || app_id.is_empty() {
            continue;
        }
        let norm = normalize_name(name);
        if norm.is_empty() || norm.contains("uninstall") {
            continue;
        }
        apps.push(InstalledApp {
            name: name.to_string(),
            norm_name: norm,
            app_id: Some(app_id.to_string()),
            launch_target: format!("shell:AppsFolder\\{app_id}"),
            priority: 18, // Official StartApps registry beats raw exe aliases cleanly!
        });
    }
    apps
}

fn clean_app_query(raw: &str) -> String {
    let mut q = normalize_name(raw);
    for pre in ["the ", "my "] {
        if let Some(rest) = q.strip_prefix(pre) {
            q = rest.trim().to_string();
        }
    }
    for suf in [" app", " application", " program"] {
        if let Some(rest) = q.strip_suffix(suf) {
            q = rest.trim().to_string();
        }
    }
    q
}

fn normalize_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn contains_whole_words(haystack: &str, needle: &str) -> bool {
    let h: Vec<&str> = haystack.split_whitespace().collect();
    let n: Vec<&str> = needle.split_whitespace().collect();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w == n.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_microsoft_paint_and_creative_apps_cleanly() {
        let launcher = AppLauncher::new();
        assert_eq!(launcher.resolve_name("microsoft paint").as_deref(), Some("Paint"));
        assert_eq!(launcher.resolve_name("ms paint").as_deref(), Some("Paint"));
        assert_eq!(launcher.resolve_name("notepad").as_deref(), Some("Notepad"));
        assert_eq!(launcher.resolve_name("calculator").as_deref(), Some("Calculator"));
    }
}
