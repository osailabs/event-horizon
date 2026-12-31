//! Tier 0 Reflex & Tier 1 Voice-to-Intent Router (`TinyASR` + `Needle 3` + dynamic `#N` biasing).
//!
//! Routing cascade (fastest-first):
//! 1. **Tier 0A (Speech Embeddings):** For short spoken utterances (`<= 1.4 s`), compare Whistle's
//!    `80 ms` frame embeddings against enrolled reflexes without decoding text (`< 100 ms`).
//! 2. **Tier 0B (Deterministic Reflex Parser):** Sub-millisecond matching on `#N` clicks, spoken
//!    numbers, universal abort/confirm, directional scrolls/nudges, common chords, `"type ..."`,
//!    and unique visible `#N` control names.
//! 3. **Tier 1 (`Needle 3` SAN):** Grammar-constrained local CPU tool calling over live `#N` labels
//!    (with cached schema hash so `cactus_init` only runs when the DOM changes).
//! 4. **Clean Escalation:** Declines ambiguous/multi-step intents with `Action::Escalate { target_tier: 2 }`.

pub mod profiles;
mod speech;

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use eh_cactus::{CactusEngine, CactusError};
use eh_core::{Action, FeelConfig, MouseButton, ScrollUnit, UiSnapshot, VoiceConfig, WindowInfo, WindowOp};
use profiles::ProfileRegistry;

#[derive(Debug, Clone, PartialEq)]
pub enum SpecialCommand {
    Abort,
    ConfirmPending,
    CancelPending,
    /// Click at the current OS mouse cursor coordinates ("click", "double click", "right click").
    ClickHere { button: MouseButton, count: u8 },
    /// Drag smoothly starting from the current OS mouse cursor coordinates by `(dx, dy)` pixels.
    DragRel { dx: i32, dy: i32, button: MouseButton, duration_ms: u32 },
}

#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub transcript: String,
    pub tier: u8,
    pub engine: String,
    pub confidence: f32,
    pub route_ms: f64,
    pub actions: Vec<Action>,
    pub special: Option<SpecialCommand>,
    pub escalated: bool,
    pub rationale: String,
}

/// Built-in high-value proper nouns, popular apps, web domains, and AI names so TinyASR
/// reliably recognizes terms like "Firefox", "GitHub", "VS Code", "Spotify", and "Gemini Helium"
/// even when those apps aren't currently focused.
const CORE_PROPER_NOUNS: &[&str] = &[
    "Firefox",
    "Chrome",
    "Google Chrome",
    "Chromium",
    "Brave",
    "Edge",
    "Safari",
    "VS Code",
    "Visual Studio Code",
    "Sublime Text",
    "Sublime",
    "Cursor",
    "T3 Code",
    "Discord",
    "Signal",
    "Slack",
    "Spotify",
    "Steam",
    "Obsidian",
    "Notion",
    "Figma",
    "Blender",
    "GIMP",
    "Photoshop",
    "OBS",
    "DaVinci Resolve",
    "YouTube",
    "GitHub",
    "Reddit",
    "Gmail",
    "ChatGPT",
    "Claude",
    "Gemini",
    "Gemini Helium",
    "Antigravity",
    "Nanbeige",
    "Bonsai",
    "Event Horizon",
    "Terminal",
    "Settings",
    "Files",
    "Calculator",
    "Bluetooth",
    "Wi-Fi",
    "Dark Mode",
];

/// Extract a deduplicated dynamic keyword-biasing vocabulary combining:
/// 1. User-configured custom vocabulary (highest priority)
/// 2. Core proper nouns & popular apps (`Firefox`, `GitHub`, `VS Code`, `Spotify`, ...)
/// 3. Installed desktop app names on this machine (Linux `.desktop` / Windows apps)
/// 4. Live active window app + `#1..#N` non-sensitive UI element labels
/// 5. Core computer-use driving verbs
pub fn extract_bias_keywords(snap: Option<&UiSnapshot>, max_terms: usize) -> Vec<String> {
    extract_bias_keywords_with_extras(snap, &[], &[], max_terms)
}

pub fn extract_bias_keywords_with_extras(
    snap: Option<&UiSnapshot>,
    custom_vocab: &[String],
    installed_apps: &[String],
    max_terms: usize,
) -> Vec<String> {
    let cap = max_terms.max(48);
    let mut out = Vec::with_capacity(cap);
    let mut seen = HashSet::new();

    fn push_term(
        out: &mut Vec<String>,
        seen: &mut HashSet<String>,
        raw: &str,
        limit: usize,
    ) {
        if out.len() >= limit {
            return;
        }
        let clean = raw.trim();
        if clean.len() < 2 || clean.len() > 42 {
            return;
        }
        if seen.insert(clean.to_ascii_lowercase()) {
            out.push(clean.to_string());
        }
    }

    // 1. User-defined custom proper nouns / acronyms (always guaranteed!)
    for term in custom_vocab {
        push_term(&mut out, &mut seen, term, cap);
    }

    // 2. Live active window app name + capped visible #1..#N DOM element labels (reserve room for apps!)
    let dom_budget = (out.len() + (cap / 2).max(40)).min(cap.saturating_sub(48).max(out.len()));
    if let Some(s) = snap {
        push_term(&mut out, &mut seen, &s.window.app, cap);
        for el in &s.elements {
            if out.len() >= dom_budget {
                break;
            }
            if el.sensitive {
                continue;
            }
            push_term(&mut out, &mut seen, &el.name, dom_budget);
        }
    }

    // 3. Core proper nouns (`Firefox`, `YouTube`, `GitHub`, `VS Code`, `Event Horizon`, ...)
    for &proper in CORE_PROPER_NOUNS {
        push_term(&mut out, &mut seen, proper, cap);
    }

    // 4. Installed desktop app names discovered on this machine
    for app in installed_apps {
        push_term(&mut out, &mut seen, app, cap);
    }

    // 5. Fill any remaining slots with core driving verbs/commands
    for core in [
        "click", "press", "open", "launch", "close", "scroll", "nudge", "confirm", "cancel",
        "abort", "undo", "redo", "escape", "enter", "tab", "new tab", "close tab", "next tab",
        "previous tab", "search", "minimize", "maximize", "explorer",
    ] {
        push_term(&mut out, &mut seen, core, cap);
    }

    out
}

/// Normalize frequent tiny-ASR proper-noun splits & phonetic confusions on word boundaries
/// (e.g., "open fire fox" / "open firebox" -> "open Firefox", "git hub" -> "GitHub").
pub fn normalize_asr_proper_nouns(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return s;
    }

    // Ordered longest-first so multi-word forms match cleanly before shorter substrings
    const REPLACEMENTS: &[(&str, &str)] = &[
        ("visual studio code", "VS Code"),
        ("event horizon", "Event Horizon"),
        ("gemini helium", "Gemini Helium"),
        ("anti gravity", "Antigravity"),
        ("google chrome", "Google Chrome"),
        ("sublime text", "Sublime Text"),
        ("fire folks", "Firefox"),
        ("fire forks", "Firefox"),
        ("fire facts", "Firefox"),
        ("fire focks", "Firefox"),
        ("fire box", "Firefox"),
        ("fire fox", "Firefox"),
        ("firebox", "Firefox"),
        ("firefox", "Firefox"),
        ("you tube", "YouTube"),
        ("youtube", "YouTube"),
        ("git hub", "GitHub"),
        ("get hub", "GitHub"),
        ("github", "GitHub"),
        ("v s code", "VS Code"),
        ("vs code", "VS Code"),
        ("vscode", "VS Code"),
        ("t three code", "T3 Code"),
        ("t 3 code", "T3 Code"),
        ("t3 code", "T3 Code"),
        ("chat g p t", "ChatGPT"),
        ("chat gpt", "ChatGPT"),
        ("chat gbt", "ChatGPT"),
        ("chatgpt", "ChatGPT"),
        ("spot if i", "Spotify"),
        ("spot a fy", "Spotify"),
        ("spottify", "Spotify"),
        ("spotify", "Spotify"),
        ("sub lime", "Sublime"),
        ("dis cord", "Discord"),
        ("discord", "Discord"),
        ("red dit", "Reddit"),
        ("g mail", "Gmail"),
        ("gee mail", "Gmail"),
        ("wi fi", "Wi-Fi"),
        ("blue tooth", "Bluetooth"),
        ("g imp", "GIMP"),
        ("o b s", "OBS"),
    ];

    for &(needle, replacement) in REPLACEMENTS {
        s = replace_phrase_ci_word_boundary(&s, needle, replacement);
    }
    s
}

fn replace_phrase_ci_word_boundary(text: &str, needle_lc: &str, replacement: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if !lower.contains(needle_lc) {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let lb = lower.as_bytes();
    let nlen = needle_lc.len();
    let mut out = String::with_capacity(text.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if i + nlen <= lb.len() && &lb[i..i + nlen] == needle_lc.as_bytes() {
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let right_ok =
                i + nlen == bytes.len() || !bytes[i + nlen].is_ascii_alphanumeric();
            if left_ok && right_ok {
                out.push_str(replacement);
                i += nlen;
                continue;
            }
        }
        // Advance one UTF-8 character safely
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Parse an utterance through Tier 0 deterministic reflex rules (`< 0.1 ms`).
pub fn parse_tier0_command(
    raw_text: &str,
    snap: Option<&UiSnapshot>,
    feel: &FeelConfig,
) -> Option<RouteDecision> {
    parse_tier0_with_context(raw_text, snap, snap.map(|s| &s.window), None, feel)
}

/// Ultra-fast Tier 0 check requiring ONLY `active_window` (`< 0.05 ms`, ZERO UIA tree walk!).
/// Checks active app-specific voice driving profiles (DaVinci Resolve, Premiere Pro, League of Legends,
/// Microsoft Paint, custom `profiles/*.toml`) plus universal controls & native app launching.
pub fn parse_tier0_with_context(
    raw_text: &str,
    snap: Option<&UiSnapshot>,
    active_window: Option<&WindowInfo>,
    profiles: Option<&ProfileRegistry>,
    feel: &FeelConfig,
) -> Option<RouteDecision> {
    let t0 = Instant::now();
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Normalize punctuation for command matching while preserving original for `type ...`
    let norm: String = trimmed
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '#' || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let raw_words: Vec<&str> = norm.split_whitespace().collect();
    if raw_words.is_empty() {
        return None;
    }
    let words = strip_polite_wrappers(&raw_words);
    if words.is_empty() {
        return None;
    }
    let joined = words.join(" ");

    let finish = |actions: Vec<Action>, special: Option<SpecialCommand>, rationale: &str| {
        Some(RouteDecision {
            transcript: trimmed.to_string(),
            tier: 0,
            engine: "tier0_reflex".into(),
            confidence: 0.99,
            route_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
            actions,
            special,
            escalated: false,
            rationale: rationale.to_string(),
        })
    };

    let clarify = |question: &str| {
        finish(
            vec![Action::AskUser {
                question: question.into(),
                options: vec![],
            }],
            None,
            question,
        )
    };

    // 1. Universal instant safety/confirm reflexes
    if matches!(
        joined.as_str(),
        "stop" | "abort" | "halt" | "emergency stop" | "kill switch" | "stop everything"
    ) {
        return finish(vec![], Some(SpecialCommand::Abort), "universal abort reflex");
    }
    if matches!(
        joined.as_str(),
        "confirm" | "approve" | "yes confirm" | "confirm action" | "proceed"
    ) {
        return finish(
            vec![],
            Some(SpecialCommand::ConfirmPending),
            "confirm pending action reflex",
        );
    }
    if matches!(joined.as_str(), "cancel" | "never mind" | "nevermind" | "deny") {
        return finish(
            vec![],
            Some(SpecialCommand::CancelPending),
            "cancel pending action reflex",
        );
    }

    // 1a. Active App Voice Driving Profile (DaVinci Resolve, Premiere Pro, League of Legends, Paint, custom TOML!)
    if let (Some(reg), Some(win)) = (profiles, active_window) {
        if let Some(pm) = reg.match_command(&joined, win) {
            return Some(RouteDecision {
                transcript: trimmed.to_string(),
                tier: 0,
                engine: format!("profile_t0:{}", pm.profile_name),
                confidence: 0.99,
                route_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                actions: pm.actions,
                special: pm.special,
                escalated: false,
                rationale: pm.rationale,
            });
        }
    }

    // 1b. Direct click & relative drag at current cursor ("click", "double click", "right click", "drag right 200")
    if let Some((button, count, label)) = parse_click_here_reflex(&joined) {
        return finish(
            vec![],
            Some(SpecialCommand::ClickHere { button, count }),
            label,
        );
    }
    if let Some((dx, dy, button, dur_ms)) = parse_drag_rel_reflex(words) {
        return finish(
            vec![],
            Some(SpecialCommand::DragRel {
                dx,
                dy,
                button,
                duration_ms: dur_ms,
            }),
            &format!("relative cursor drag reflex ({dx}, {dy})"),
        );
    }

    // 1c. Explicit key holds ("hold space", "hold tab", "hold w")
    if let Some((keys, hold_ms)) = parse_key_hold_reflex(words) {
        return finish(
            vec![Action::KeyHold {
                keys: keys.clone(),
                hold_ms,
            }],
            None,
            &format!("key hold reflex -> [{}] ({hold_ms}ms)", keys.join("+")),
        );
    }

    // 2. Direct `#N` element invocation ("click 14", "press #3", "number 7", "open #2")
    if let Some(id) = parse_direct_element_number(words) {
        let snap_id = snap.map(|s| s.snapshot_id).unwrap_or(0);
        return finish(
            vec![Action::Press {
                snapshot_id: snap_id,
                element_id: id,
            }],
            None,
            &format!("direct #N reflex -> #{id}"),
        );
    }

    // 3. Direct literal typing ("type hello world [and enter]") or targeted field entry
    //    ("type hello world into search [and submit]")
    if let Some(first) = raw_words.first() {
        if (*first == "type" || *first == "enter" || *first == "dictate") && raw_words.len() >= 2 {
            if let Some(rest) = strip_leading_word(trimmed) {
                if let Some((text_part, target_part, submit)) = split_type_into(&rest) {
                    if let Some(s) = snap {
                        let field = match find_unique_element_match(s, &target_part, true) {
                            LabelMatch::Unique(field) => field,
                            LabelMatch::Ambiguous => {
                                return clarify("Multiple fields match. Which field should I use?");
                            }
                            LabelMatch::Missing => {
                                return clarify("No matching editable field. Where should I type?");
                            }
                        };
                        return finish(
                            vec![Action::SetValue {
                                snapshot_id: s.snapshot_id,
                                element_id: field.id,
                                text: text_part,
                                submit,
                            }],
                            None,
                            &format!(
                                "direct set_value reflex -> #{} ('{}', submit={submit})",
                                field.id, field.name
                            ),
                        );
                    }
                } else if *first != "enter" && !rest.is_empty() {
                    let rest_lc = rest.to_ascii_lowercase();
                    // Don't hijack natural multi-step sentences like "type in the search bar and press enter"
                    let looks_like_instruction = rest_lc.starts_with("in the ")
                        || rest_lc.starts_with("into the ")
                        || rest_lc.starts_with("of ")
                        || rest_lc.contains(" and then ");
                    if !looks_like_instruction {
                        let (clean_text, submit) = strip_trailing_submit(&rest);
                        if !clean_text.is_empty() {
                            let mut acts = vec![Action::TypeText { text: clean_text }];
                            if submit {
                                acts.push(Action::Wait { ms: 20 });
                                acts.push(Action::KeyChord {
                                    keys: vec!["enter".into()],
                                });
                            }
                            return finish(
                                acts,
                                None,
                                if submit {
                                    "direct type_text + enter reflex"
                                } else {
                                    "direct type_text reflex"
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    // 4. Directional scrolls ("scroll down", "scroll up 5", "scroll down a lot", "page down", "page up")
    if joined == "page down" {
        return finish(
            vec![Action::KeyChord {
                keys: vec!["pagedown".into()],
            }],
            None,
            "page_down reflex",
        );
    }
    if joined == "page up" {
        return finish(
            vec![Action::KeyChord {
                keys: vec!["pageup".into()],
            }],
            None,
            "page_up reflex",
        );
    }
    if let Some((dx, dy)) = parse_scroll_reflex(words, feel.scroll_step_lines.max(1)) {
        return finish(
            vec![Action::Scroll {
                dx,
                dy,
                unit: ScrollUnit::Line,
                at: None,
                modifiers: vec![],
            }],
            None,
            "directional scroll reflex",
        );
    }

    // 5. Directional pointer nudges ("nudge left", "move right 3", "left", "right")
    if let Some((dx, dy)) = parse_nudge_reflex(words, feel.nudge_step_px.max(8)) {
        return finish(
            vec![Action::PointerMoveRel { dx, dy }],
            None,
            "pointer nudge reflex",
        );
    }

    // 5b. Native OS window management ("minimize explorer", "minimize", "maximize chrome",
    //     "restore explorer", "close window", "close notepad")
    if let Some((op, target)) = parse_window_control_reflex(&joined) {
        let rationale = match &target {
            Some(t) => format!("native window control reflex -> {op:?} '{t}'"),
            None => format!("native window control reflex -> {op:?} active window"),
        };
        return finish(
            vec![Action::WindowControl { op, target }],
            None,
            &rationale,
        );
    }

    // 5c. Explorer folder navigation & app-scoped commands ("in explorer, go to desktop",
    //     "go to downloads in explorer", "go to desktop" while Explorer is active,
    //     "in chrome, new tab", "in vs code, save")
    if let Some((acts, rationale)) =
        parse_scoped_or_explorer_nav_reflex(&joined, active_window, feel)
    {
        return finish(acts, None, &rationale);
    }

    // 6. Common keyboard chord / media / window reflexes
    if let Some(keys) = parse_chord_reflex(&joined) {
        return finish(vec![Action::KeyChord { keys }], None, "keyboard shortcut reflex");
    }

    // 7. Visible `#N` UI element name match (exact -> prefix -> unique whole-word containment)
    //    Handles phrasing like "click on the settings button", "press search", "open explorer".
    if let Some(s) = snap {
        let query = joined
            .strip_prefix("click ")
            .or_else(|| joined.strip_prefix("press "))
            .or_else(|| joined.strip_prefix("tap "))
            .or_else(|| joined.strip_prefix("hit "))
            .or_else(|| joined.strip_prefix("open "))
            .or_else(|| joined.strip_prefix("select "))
            .or_else(|| joined.strip_prefix("toggle "))
            .or_else(|| joined.strip_prefix("focus "))
            .or_else(|| joined.strip_prefix("switch to "))
            .or_else(|| joined.strip_prefix("go to "))
            .unwrap_or(&joined)
            .trim();

        match find_unique_element_match(s, query, false) {
            LabelMatch::Unique(el) => {
                return finish(
                    vec![Action::Press {
                        snapshot_id: s.snapshot_id,
                        element_id: el.id,
                    }],
                    None,
                    &format!("UI label reflex -> #{} ('{}')", el.id, el.name),
                );
            }
            LabelMatch::Ambiguous => {
                return clarify("Multiple controls match. Which numbered control should I use?");
            }
            LabelMatch::Missing => {}
        }
    }

    // 7b. Focus/switch to an already-open desktop window by app/title ("switch to chrome", "focus explorer", "bring up discord")
    if let Some(target) = parse_window_focus_reflex(&joined) {
        return finish(
            vec![Action::WindowControl {
                op: WindowOp::Focus,
                target: Some(target.clone()),
            }],
            None,
            &format!("native window focus reflex -> '{target}'"),
        );
    }

    // 8. Native OS installed-app launcher ("open microsoft paint", "open davinci resolve",
    //    "open premiere pro", "open league of legends", "launch notepad", "open chrome")
    //    Runs AFTER DOM lookup so "open settings" inside an app still clicks its own Settings button first.
    if let Some(app_query) = parse_app_launch_reflex(&joined) {
        return finish(
            vec![Action::LaunchApp {
                query: app_query.clone(),
            }],
            None,
            &format!("native OS app launch reflex -> '{app_query}'"),
        );
    }

    None
}

/// Local voice router. TinyASR transcription and Cactus routing load independently.
pub struct VoiceRouter {
    cactus: Option<CactusEngine>,
    profiles: ProfileRegistry,
    speech: Result<speech::Recognizer, String>,
    cactus_error: Option<String>,
    custom_vocabulary: Vec<String>,
    installed_apps: Vec<String>,
    last_bias_terms: Vec<String>,
    pub last_transcript: Option<String>,
    pub last_tier: Option<u8>,
    pub last_route_ms: Option<f64>,
}

impl VoiceRouter {
    /// Lightweight Tier-0-only router (no Cactus DLL/weights loaded; instant startup for unit tests).
    pub fn new_tier0_only() -> Self {
        Self {
            cactus: None,
            profiles: ProfileRegistry::default(),
            speech: Err("tier0-only mode".into()),
            cactus_error: None,
            custom_vocabulary: Vec::new(),
            installed_apps: Vec::new(),
            last_bias_terms: extract_bias_keywords(None, 160),
            last_transcript: None,
            last_tier: None,
            last_route_ms: None,
        }
    }

    pub fn new(cfg: &VoiceConfig) -> Self {
        let mut router = Self::new_tier0_only();
        router.load_speech(cfg);
        match CactusEngine::load_from_dir(Path::new(&cfg.cactus_dir), cfg.threads) {
            Ok(engine) => router.cactus = Some(engine),
            Err(e) => {
                tracing::warn!(error = %e, "Cactus routing and voice embeddings unavailable");
                router.cactus_error = Some(e.to_string());
            }
        }
        router.set_vocabulary_context(
            cfg.custom_vocabulary.clone(),
            Vec::new(),
            cfg.dynamic_bias_max_terms,
        );
        router
    }

    pub fn load_speech(&mut self, cfg: &VoiceConfig) {
        self.speech = speech::Recognizer::load(cfg)
            .map_err(|e| format!("TinyASR unavailable ({e}). Install Voice control in the setup hub."));
        if let Err(err) = &self.speech {
            tracing::warn!(error = %err, "Speech recognition unavailable");
        }
    }

    /// Update installed desktop app names and the user's TinyASR vocabulary.
    pub fn set_vocabulary_context(
        &mut self,
        custom_vocab: Vec<String>,
        installed_apps: Vec<String>,
        max_terms: usize,
    ) {
        self.custom_vocabulary = custom_vocab;
        self.installed_apps = installed_apps;
        self.last_bias_terms = extract_bias_keywords_with_extras(
            None,
            &self.custom_vocabulary,
            &self.installed_apps,
            max_terms,
        );
    }

    /// Ultra-fast Tier 0 + App Profile check using ONLY `active_window` (ZERO UIA tree walk!).
    pub fn try_fast_no_dom(
        &mut self,
        text: &str,
        active_window: Option<&WindowInfo>,
        feel: &FeelConfig,
    ) -> Option<RouteDecision> {
        let dec = parse_tier0_with_context(text, None, active_window, Some(&self.profiles), feel)?;
        // Never bypass DOM refresh for element-ID actions (`click number 1`) or ambiguous UI words
        // like bare "open settings" / "open explorer" that might match a visible button inside the app.
        if matches!(
            dec.actions.first(),
            Some(Action::Press { .. } | Action::SetValue { .. })
        ) {
            return None;
        }
        if let Some(Action::LaunchApp { query }) = dec.actions.first() {
            if query.eq_ignore_ascii_case("settings")
                || (query.eq_ignore_ascii_case("file explorer")
                    && text.trim().eq_ignore_ascii_case("open explorer"))
            {
                return None;
            }
        }
        self.record_last(&dec);
        Some(dec)
    }

    pub fn profiles(&self) -> &ProfileRegistry {
        &self.profiles
    }

    /// Fast audio transcription + Tier 0A speech-embedding check (used by Controller's lazy-DOM voice path).
    pub fn match_speech_embedding(
        &mut self,
        pcm_16k: &[f32],
        active_window: Option<&WindowInfo>,
        feel: &FeelConfig,
    ) -> Option<RouteDecision> {
        if pcm_16k.len() > 16_000 * 16 / 10 {
            return None;
        }
        let t0 = Instant::now();
        let m = self
            .cactus
            .as_ref()?
            .match_speech_reflex(pcm_16k, feel.t0_embed_threshold)
            .ok()??;
        let mut dec = parse_tier0_with_context(
            &m.command,
            None,
            active_window,
            Some(&self.profiles),
            feel,
        )?;
        dec.engine = "whistle_embed_t0".into();
        dec.confidence = m.similarity;
        dec.route_ms = round2(t0.elapsed().as_secs_f64() * 1000.0);
        dec.rationale = format!(
            "Whistle 80ms speech-embedding reflex '{}' (cos={:.3})",
            m.command, m.similarity
        );
        self.record_last(&dec);
        Some(dec)
    }

    pub fn cactus_available(&self) -> bool {
        self.cactus.is_some()
    }

    pub fn tinyasr_loaded(&self) -> bool {
        self.speech.is_ok()
    }

    pub fn whistle_loaded(&self) -> bool {
        self.cactus.as_ref().map(|c| c.whistle_loaded()).unwrap_or(false)
    }

    pub fn needle_loaded(&self) -> bool {
        self.cactus.as_ref().map(|c| c.needle_loaded()).unwrap_or(false)
    }

    pub fn init_error(&self) -> Option<String> {
        self.speech.as_ref().err().cloned().or_else(|| self.cactus_error.clone())
    }

    pub fn enrolled_reflexes(&self) -> Vec<String> {
        self.cactus
            .as_ref()
            .map(|c| c.reflexes.enrolled_commands())
            .unwrap_or_default()
    }

    pub fn bias_term_count(&self) -> usize {
        self.last_bias_terms.len()
    }

    /// Update TinyASR context for the next utterance.
    pub fn observe_snapshot(&mut self, snap: &UiSnapshot, max_terms: usize) {
        self.last_bias_terms = extract_bias_keywords_with_extras(
            Some(snap),
            &self.custom_vocabulary,
            &self.installed_apps,
            max_terms,
        );
    }

    /// Enroll one spoken reflex utterance into Whistle's `80 ms` speech-embedding `ReflexLibrary`.
    pub fn enroll_speech_reflex(
        &mut self,
        command: String,
        pcm_16k: &[f32],
    ) -> Result<(usize, usize), CactusError> {
        let engine = self
            .cactus
            .as_mut()
            .ok_or(CactusError::NotLoaded("libcactus"))?;
        engine.enroll_speech_reflex(command, pcm_16k)
    }

    /// Transcribe 16 kHz mono audio with dynamic `#1..#N` + installed-app keyword biasing.
    pub fn transcribe_audio(
        &mut self,
        pcm_16k: &[f32],
        snap: Option<&UiSnapshot>,
        max_bias_terms: usize,
    ) -> Result<String, String> {
        if let Some(s) = snap {
            self.observe_snapshot(s, max_bias_terms);
        }
        self.speech
            .as_ref()
            .map_err(Clone::clone)?
            .transcribe(pcm_16k, &self.last_bias_terms)
    }

    /// Feed live audio for the floating command bar and barge-in detection.
    pub fn stream_transcribe_chunk(&mut self, pcm_16k: &[f32]) -> Option<(String, String)> {
        let speech = self.speech.as_mut().ok()?;
        match speech.push(pcm_16k, &self.last_bias_terms) {
            Ok(update) => update,
            Err(e) => {
                tracing::warn!(error = %e, "TinyASR stream failed");
                speech.reset();
                None
            }
        }
    }

    pub fn stream_transcribe_reset(&mut self) {
        if let Ok(speech) = self.speech.as_mut() {
            speech.reset();
        }
    }

    /// Route a raw 16 kHz mono float32 spoken utterance through:
    /// Tier 0A (Whistle 80 ms speech embeddings) -> TinyASR (with `#N` + proper-noun keyword biasing)
    /// -> Tier 0B (deterministic reflexes) -> Tier 1 (Needle 3 SAN).
    pub fn route_audio(
        &mut self,
        pcm_16k: &[f32],
        snap: Option<&UiSnapshot>,
        feel: &FeelConfig,
        max_bias_terms: usize,
    ) -> Result<RouteDecision, String> {
        let t_total = Instant::now();
        // 1. Tier 0A: Direct 80 ms speech-embedding reflex matcher for short utterances (<= 1.6 s)
        if pcm_16k.len() <= 16_000 * 16 / 10 {
            if let Some(ref engine) = self.cactus {
                if let Ok(Some(m)) = engine.match_speech_reflex(pcm_16k, feel.t0_embed_threshold) {
                    if let Some(mut dec) = parse_tier0_with_context(
                        &m.command,
                        snap,
                        snap.map(|s| &s.window),
                        Some(&self.profiles),
                        feel,
                    ) {
                        dec.engine = "whistle_embed_t0".into();
                        dec.confidence = m.similarity;
                        dec.route_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
                        dec.rationale = format!(
                            "Whistle 80ms speech-embedding reflex '{}' (cos={:.3})",
                            m.command, m.similarity
                        );
                        self.record_last(&dec);
                        return Ok(dec);
                    }
                }
            }
        }

        let text = self.transcribe_audio(pcm_16k, snap, max_bias_terms)?;
        if text.is_empty() {
            let dec = RouteDecision {
                transcript: String::new(),
                tier: 0,
                engine: "tinyasr_empty".into(),
                confidence: 0.0,
                route_ms: round2(t_total.elapsed().as_secs_f64() * 1000.0),
                actions: vec![],
                special: None,
                escalated: false,
                rationale: "TinyASR decoded empty/silence".into(),
            };
            self.record_last(&dec);
            return Ok(dec);
        }

        let mut dec = self.route_text(&text, snap, feel);
        dec.route_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
        self.record_last(&dec);
        Ok(dec)
    }

    /// Route a text utterance through Tier 0 reflexes + active-app profiles first, falling back to Tier 1 Needle 3.
    pub fn route_text(
        &mut self,
        text: &str,
        snap: Option<&UiSnapshot>,
        feel: &FeelConfig,
    ) -> RouteDecision {
        // 1. Sub-millisecond Tier 0 deterministic reflexes + active-app voice profiles
        if let Some(dec) = parse_tier0_with_context(
            text,
            snap,
            snap.map(|s| &s.window),
            Some(&self.profiles),
            feel,
        ) {
            self.record_last(&dec);
            return dec;
        }

        // Fast-path straight to the smart AI Brain (Gemini Helium / Local Tier 2), skipping tiny
        // Needle 3 whenever the user speaks a natural conversational request, question, search,
        // compound multi-step goal, or opaque canvas/game window — prevents wrong local guesses!
        let lc_trimmed = text.trim().to_ascii_lowercase();
        let word_count = lc_trimmed.split_whitespace().count();
        let is_compound_goal = word_count >= 5
            && (lc_trimmed.contains(" and ")
                || lc_trimmed.contains(" then ")
                || lc_trimmed.contains(" until "));
        let is_conversational_intent = word_count >= 5
            || lc_trimmed.starts_with("find ")
            || lc_trimmed.starts_with("search ")
            || lc_trimmed.starts_with("look ")
            || lc_trimmed.starts_with("check ")
            || lc_trimmed.starts_with("show me ")
            || lc_trimmed.starts_with("write ")
            || lc_trimmed.starts_with("reply ")
            || lc_trimmed.starts_with("send ")
            || lc_trimmed.starts_with("summarize ")
            || lc_trimmed.starts_with("what ")
            || lc_trimmed.starts_with("where ")
            || lc_trimmed.starts_with("how ")
            || lc_trimmed.starts_with("why ")
            || lc_trimmed.starts_with("help ");
        let is_opaque = snap.map(|s| s.dom_opaque).unwrap_or(false);
        if is_compound_goal || is_conversational_intent || is_opaque {
            let reason = if is_compound_goal {
                "multi-step voice goal routed directly to AI Brain"
            } else if is_conversational_intent {
                "natural-language request routed directly to AI Brain"
            } else {
                "opaque viewport routed directly to AI vision"
            };
            let dec = RouteDecision {
                transcript: text.trim().to_string(),
                tier: 2,
                engine: "fast_escalate_t2".into(),
                confidence: 0.90,
                route_ms: 0.05,
                actions: vec![Action::Escalate {
                    target_tier: 2,
                    reason: reason.into(),
                    candidates: vec![],
                }],
                special: None,
                escalated: true,
                rationale: reason.into(),
            };
            self.record_last(&dec);
            return dec;
        }

        // 2. Tier 1 Needle 3 grammar-constrained CPU router
        if let Some(ref mut engine) = self.cactus {
            if engine.needle_loaded() {
                match engine.route_with_needle(text, snap, feel) {
                    Ok(nr) => {
                        let dec = RouteDecision {
                            transcript: text.trim().to_string(),
                            tier: if nr.escalated { 2 } else { 1 },
                            engine: "needle3_t1".into(),
                            confidence: nr.confidence,
                            route_ms: nr.route_ms,
                            actions: nr.actions,
                            special: None,
                            escalated: nr.escalated,
                            rationale: nr.rationale,
                        };
                        self.record_last(&dec);
                        return dec;
                    }
                    Err(e) => {
                        let dec = RouteDecision {
                            transcript: text.trim().to_string(),
                            tier: 2,
                            engine: "needle3_err".into(),
                            confidence: 0.0,
                            route_ms: 0.0,
                            actions: vec![Action::Escalate {
                                target_tier: 2,
                                reason: format!("Needle 3 error: {e}"),
                                candidates: vec![],
                            }],
                            special: None,
                            escalated: true,
                            rationale: format!("Needle 3 failed: {e}"),
                        };
                        self.record_last(&dec);
                        return dec;
                    }
                }
            }
        }

        // 3. Fallback clean escalation when Needle isn't loaded
        let dec = RouteDecision {
            transcript: text.trim().to_string(),
            tier: 2,
            engine: "escalate_no_t1".into(),
            confidence: 0.0,
            route_ms: 0.0,
            actions: vec![Action::Escalate {
                target_tier: 2,
                reason: "No Tier 0 reflex match and Needle 3 not loaded".into(),
                candidates: vec![],
            }],
            special: None,
            escalated: true,
            rationale: "Escalated to Tier 2 (Needle 3 unavailable)".into(),
        };
        self.record_last(&dec);
        dec
    }

    fn record_last(&mut self, dec: &RouteDecision) {
        if !dec.transcript.is_empty() {
            self.last_transcript = Some(dec.transcript.clone());
        }
        self.last_tier = Some(dec.tier);
        self.last_route_ms = Some(dec.route_ms);
    }
}

fn parse_small_number(token: &str) -> Option<u32> {
    let clean = token.trim_start_matches('#');
    if let Ok(n) = clean.parse::<u32>() {
        return Some(n);
    }
    match clean {
        "one" => Some(1),
        "two" | "to" => Some(2),
        "three" => Some(3),
        "four" | "for" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        _ => None,
    }
}

fn parse_direct_element_number(words: &[&str]) -> Option<u32> {
    match words {
        [w] if w.starts_with('#') => parse_small_number(w).filter(|&n| n > 0),
        [verb, num] if matches!(*verb, "click" | "press" | "open" | "select" | "number" | "hashtag") => {
            parse_small_number(num).filter(|&n| n > 0)
        }
        [verb, prep, num]
            if matches!(*verb, "click" | "press" | "open" | "select")
                && matches!(*prep, "number" | "hashtag" | "element" | "item") =>
        {
            parse_small_number(num).filter(|&n| n > 0)
        }
        _ => None,
    }
}

fn strip_polite_wrappers<'a>(mut words: &'a [&'a str]) -> &'a [&'a str] {
    loop {
        let before = words.len();
        words = match words {
            ["hey", "event", "horizon", rest @ ..] => rest,
            ["event", "horizon", rest @ ..] => rest,
            ["go", "ahead", "and", rest @ ..] => rest,
            ["can", "you", rest @ ..] => rest,
            ["could", "you", rest @ ..] => rest,
            ["would", "you", rest @ ..] => rest,
            ["hey", rest @ ..]
            | ["please", rest @ ..]
            | ["okay", rest @ ..]
            | ["ok", rest @ ..]
            | ["just", rest @ ..]
            | ["now", rest @ ..] => rest,
            _ => words,
        };
        if words.len() == before {
            break;
        }
    }
    while let Some(&"please") = words.last() {
        words = &words[..words.len() - 1];
    }
    words
}

fn parse_click_here_reflex(joined: &str) -> Option<(MouseButton, u8, &'static str)> {
    match joined {
        "click" | "left click" | "click here" | "click there" | "tap" => {
            Some((MouseButton::Left, 1, "left click at cursor reflex"))
        }
        "double click" | "double click here" | "doubleclick" => {
            Some((MouseButton::Left, 2, "double click at cursor reflex"))
        }
        "right click" | "right click here" | "rightclick" | "context menu" => {
            Some((MouseButton::Right, 1, "right click at cursor reflex"))
        }
        "middle click" | "middle click here" => {
            Some((MouseButton::Middle, 1, "middle click at cursor reflex"))
        }
        _ => None,
    }
}

fn parse_drag_rel_reflex(words: &[&str]) -> Option<(i32, i32, MouseButton, u32)> {
    let (button, dir, tail) = match words {
        ["right", "drag", d, rest @ ..] => (MouseButton::Right, *d, rest),
        ["middle", "drag", d, rest @ ..] => (MouseButton::Middle, *d, rest),
        ["drag", d, rest @ ..] => (MouseButton::Left, *d, rest),
        _ => return None,
    };

    let dist: i32 = match tail {
        [] => 180,
        ["a", "little"] | ["a", "bit"] | ["slightly"] | ["short"] => 80,
        ["a", "lot"] | ["far"] | ["long"] | ["wide"] => 360,
        [n] | [n, "px"] | [n, "pixels"] | [n, "pixel"] => {
            let v = parse_small_number(n)? as i32;
            if v >= 15 {
                v.clamp(15, 1600)
            } else {
                (v * 120).clamp(60, 1600)
            }
        }
        _ => return None,
    };

    let dur_ms = ((dist.unsigned_abs() * 7) / 10).clamp(160, 480);
    match dir {
        "left" => Some((-dist, 0, button, dur_ms)),
        "right" => Some((dist, 0, button, dur_ms)),
        "up" => Some((0, -dist, button, dur_ms)),
        "down" => Some((0, dist, button, dur_ms)),
        _ => None,
    }
}

fn parse_key_hold_reflex(words: &[&str]) -> Option<(Vec<String>, u32)> {
    let (raw_key, tail) = match words {
        ["hold", "on", ..] => return None,
        ["hold", "down", k, rest @ ..] => (*k, rest),
        ["hold", k, rest @ ..] => (*k, rest),
        _ => return None,
    };

    let norm_key = match raw_key {
        "space" | "spacebar" => "space",
        "tab" => "tab",
        "shift" => "shift",
        "ctrl" | "control" => "ctrl",
        "alt" => "alt",
        "enter" | "return" => "enter",
        "escape" | "esc" => "escape",
        "left" => "left",
        "right" => "right",
        "up" => "up",
        "down" => "down",
        k if k.len() == 1 && k.bytes().all(|b| b.is_ascii_alphanumeric()) => k,
        k if matches!(
            k,
            "f1" | "f2"
                | "f3"
                | "f4"
                | "f5"
                | "f6"
                | "f7"
                | "f8"
                | "f9"
                | "f10"
                | "f11"
                | "f12"
        ) =>
        {
            k
        }
        _ => return None,
    };

    let hold_ms: u32 = match tail {
        [] => 700,
        ["briefly"] | ["short"] => 350,
        ["long"] => 1500,
        ["for", n, "seconds"] | ["for", n, "second"] | [n, "seconds"] | [n, "second"] => {
            (parse_small_number(n)? * 1000).clamp(150, 5000)
        }
        ["for", n, "ms"] | [n, "ms"] | ["for", n, "milliseconds"] => {
            parse_small_number(n)?.clamp(80, 5000)
        }
        _ => return None,
    };

    Some((vec![norm_key.to_string()], hold_ms))
}

fn parse_scroll_reflex(words: &[&str], default_lines: i32) -> Option<(i32, i32)> {
    let (dir, rest) = match words {
        ["scroll", "way", d, tail @ ..] => {
            let count = (default_lines * 3).clamp(3, 30);
            let _ = tail;
            return match *d {
                "down" => Some((0, count)),
                "up" => Some((0, -count)),
                "right" => Some((count, 0)),
                "left" => Some((-count, 0)),
                _ => None,
            };
        }
        ["scroll", d, tail @ ..] => (*d, tail),
        ["down"] => ("down", &[][..]),
        ["up"] => ("up", &[][..]),
        ["down", n] if parse_small_number(n).is_some() => ("down", &words[1..]),
        ["up", n] if parse_small_number(n).is_some() => ("up", &words[1..]),
        _ => return None,
    };

    let count = match rest {
        ["a", "lot"] | ["more"] | ["fast"] | ["hard"] | ["far"] => (default_lines * 3).clamp(3, 30),
        ["a", "little"] | ["a", "bit"] | ["slightly"] => (default_lines / 2).max(1),
        [n, ..] if parse_small_number(n).is_some() => {
            (parse_small_number(n).unwrap() as i32).clamp(1, 30)
        }
        [] => default_lines.clamp(1, 30),
        ["lines"] | ["line"] | ["notches"] | ["steps"] => default_lines.clamp(1, 30),
        _ => return None,
    };

    match dir {
        "down" => Some((0, count)),
        "up" => Some((0, -count)),
        "right" => Some((count, 0)),
        "left" => Some((-count, 0)),
        _ => None,
    }
}

fn parse_nudge_reflex(words: &[&str], step_px: i32) -> Option<(i32, i32)> {
    let (dir, rest) = match words {
        ["move", "cursor", d, tail @ ..] | ["move", "mouse", d, tail @ ..] => (*d, tail),
        ["nudge", d, tail @ ..] | ["move", d, tail @ ..] => (*d, tail),
        ["left"] => ("left", &[][..]),
        ["right"] => ("right", &[][..]),
        _ => return None,
    };
    let mult = rest
        .first()
        .and_then(|t| parse_small_number(t))
        .map(|n| n as i32)
        .unwrap_or(1)
        .clamp(1, 15);
    let px = step_px * mult;
    match dir {
        "left" => Some((-px, 0)),
        "right" => Some((px, 0)),
        "up" => Some((0, -px)),
        "down" => Some((0, px)),
        _ => None,
    }
}

fn parse_chord_reflex(joined: &str) -> Option<Vec<String>> {
    let keys: &[&str] = match joined {
        "enter" | "return" | "submit" | "press enter" | "hit enter" | "press return" => &["enter"],
        "escape" | "esc" | "press escape" | "hit escape" => &["escape"],
        "tab" | "press tab" | "next field" => &["tab"],
        "shift tab" | "previous field" | "prev field" => &["shift", "tab"],
        "space" | "spacebar" | "press space" | "hit space" => &["space"],
        "backspace" | "press backspace" => &["backspace"],
        "delete" | "delete that" | "press delete" => &["delete"],
        "home" => &["home"],
        "end" => &["end"],
        "scroll to top" | "scroll top" | "go to top" | "top of page" => &["ctrl", "home"],
        "scroll to bottom" | "scroll bottom" | "go to bottom" | "bottom of page" => &["ctrl", "end"],
        "undo" | "undo that" => &["ctrl", "z"],
        "redo" | "redo that" => &["ctrl", "y"],
        "copy" | "copy that" => &["ctrl", "c"],
        "paste" | "paste that" => &["ctrl", "v"],
        "cut" | "cut that" => &["ctrl", "x"],
        "select all" => &["ctrl", "a"],
        "save" | "save file" => &["ctrl", "s"],
        "find" | "search page" | "find on page" => &["ctrl", "f"],
        "next tab" | "tab right" | "switch tab" => &["ctrl", "tab"],
        "previous tab" | "prev tab" | "tab left" | "last tab" => &["ctrl", "shift", "tab"],
        "new tab" | "open new tab" => &["ctrl", "t"],
        "close tab" | "close this tab" => &["ctrl", "w"],
        "new window" | "open new window" => &["ctrl", "n"],
        "show desktop" | "minimize all" => &["win", "d"],
        "snap left" | "window left" => &["win", "left"],
        "snap right" | "window right" => &["win", "right"],
        "start menu" | "open start" | "windows key" => &["win"],
        "task view" | "show all windows" => &["win", "tab"],
        "screenshot" | "take screenshot" | "snip" => &["win", "shift", "s"],
        "task manager" | "open task manager" => &["ctrl", "shift", "esc"],
        "back" | "go back" => &["alt", "left"],
        "forward" | "go forward" => &["alt", "right"],
        "refresh" | "reload" | "refresh page" | "reload page" => &["ctrl", "r"],
        "switch window" | "alt tab" => &["alt", "tab"],
        "reopen tab" | "undo close tab" => &["ctrl", "shift", "t"],
        "address bar" | "url bar" | "focus address bar" => &["ctrl", "l"],
        "fullscreen" | "full screen" => &["f11"],
        "zoom in" => &["ctrl", "+"],
        "zoom out" => &["ctrl", "-"],
        "reset zoom" | "normal zoom" => &["ctrl", "0"],
        "volume up" | "turn volume up" | "louder" => &["volume_up"],
        "volume down" | "turn volume down" | "quieter" => &["volume_down"],
        "mute" | "unmute" | "mute audio" | "toggle mute" => &["volume_mute"],
        "play pause" | "pause music" | "play music" | "pause media" | "resume media" => {
            &["media_play_pause"]
        }
        "next track" | "next song" | "skip song" => &["media_next"],
        "previous track" | "prev track" | "previous song" => &["media_prev"],
        "arrow left" | "press left" | "hit left" => &["left"],
        "arrow right" | "press right" | "hit right" => &["right"],
        "arrow up" | "press up" | "hit up" => &["up"],
        "arrow down" | "press down" | "hit down" => &["down"],
        _ => return None,
    };
    Some(keys.iter().map(|s| (*s).to_string()).collect())
}

fn strip_trailing_submit(rest: &str) -> (String, bool) {
    let lower = rest.to_ascii_lowercase();
    for suffix in [" and submit", " and enter", " then submit", " then enter"] {
        if lower.ends_with(suffix) {
            let cut = rest.len() - suffix.len();
            return (rest[..cut].trim().to_string(), true);
        }
    }
    (rest.trim().to_string(), false)
}

// Allow single non-ASCII labels (e.g. 是), but only as exact matches.
fn valid_label_query(q: &str) -> bool {
    !q.is_ascii() || q.chars().count() >= 2
}

fn clean_ui_query(raw: &str) -> String {
    let mut q = normalize_label(raw);
    for pre in ["on the ", "to the ", "at the ", "the ", "on ", "to ", "at "] {
        if let Some(stripped) = q.strip_prefix(pre) {
            if valid_label_query(stripped) {
                q = stripped.to_string();
                break;
            }
        }
    }
    for suf in [
        " button", " tab", " link", " icon", " box", " bar", " field", " input", " menu", " item",
    ] {
        if let Some(stripped) = q.strip_suffix(suf) {
            if valid_label_query(stripped) {
                q = stripped.to_string();
                break;
            }
        }
    }
    q
}

fn contains_whole_words(haystack: &str, needle: &str) -> bool {
    if haystack == needle {
        return true;
    }
    let h_words: Vec<&str> = haystack.split_whitespace().collect();
    let n_words: Vec<&str> = needle.split_whitespace().collect();
    if n_words.is_empty() || n_words.len() > h_words.len() {
        return false;
    }
    h_words.windows(n_words.len()).any(|w| w == n_words.as_slice())
}

enum LabelMatch<'a> {
    Missing,
    Unique(&'a eh_core::UiElement),
    Ambiguous,
}

fn find_unique_element_match<'a>(
    snap: &'a UiSnapshot,
    raw_query: &str,
    inputs_only: bool,
) -> LabelMatch<'a> {
    let q = clean_ui_query(raw_query);
    if !valid_label_query(&q) {
        return LabelMatch::Missing;
    }
    let chars = q.chars().count();

    let candidates: Vec<_> = snap
        .elements
        .iter()
        .filter(|e| {
            !inputs_only
                || (e.enabled
                    && (e.role == "textbox" || e.actions.iter().any(|a| a == "set_value")))
        })
        .map(|e| (e, normalize_label(&e.name)))
        .collect();

    // Stop at the first matching tier, even if it needs clarification.
    let lookup = |matches: &dyn Fn(&str) -> bool| {
        let mut hits = candidates.iter().filter(|(_, name)| matches(name));
        match (hits.next(), hits.next()) {
            (None, _) => LabelMatch::Missing,
            (Some((el, _)), None) => LabelMatch::Unique(el),
            _ => LabelMatch::Ambiguous,
        }
    };

    let exact = lookup(&|name| name == q);
    if chars < 2 || !matches!(exact, LabelMatch::Missing) {
        return exact;
    }

    let prefix = format!("{q} ");
    let prefixed = lookup(&|name| name.starts_with(&prefix));
    if chars < 3 || !matches!(prefixed, LabelMatch::Missing) {
        return prefixed;
    }
    lookup(&|name| contains_whole_words(name, &q))
}

fn clean_window_target(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    for pre in ["on ", "to ", "the ", "my "] {
        if let Some(rest) = s.strip_prefix(pre) {
            s = rest.trim();
        }
    }
    for suf in [" window", " app", " application"] {
        if let Some(rest) = s.strip_suffix(suf) {
            s = rest.trim();
        }
    }
    if s.is_empty()
        || matches!(s, "this" | "current" | "active" | "it" | "window" | "app")
    {
        None
    } else {
        Some(s.to_string())
    }
}

fn parse_window_control_reflex(joined: &str) -> Option<(WindowOp, Option<String>)> {
    if matches!(
        joined,
        "minimize" | "minimize window" | "minimize this" | "minimize this window" | "minimize it"
    ) {
        return Some((WindowOp::Minimize, None));
    }
    if let Some(rest) = joined.strip_prefix("minimize ") {
        if rest != "all" && rest != "everything" {
            return Some((WindowOp::Minimize, clean_window_target(rest)));
        }
    }

    if matches!(
        joined,
        "maximize" | "maximize window" | "maximize this" | "maximize this window" | "maximize it"
    ) {
        return Some((WindowOp::Maximize, None));
    }
    if let Some(rest) = joined.strip_prefix("maximize ") {
        return Some((WindowOp::Maximize, clean_window_target(rest)));
    }

    if matches!(
        joined,
        "restore"
            | "unmaximize"
            | "unminimize"
            | "restore window"
            | "restore this window"
            | "unmaximize window"
    ) {
        return Some((WindowOp::Restore, None));
    }
    if let Some(rest) = joined
        .strip_prefix("restore ")
        .or_else(|| joined.strip_prefix("unminimize "))
        .or_else(|| joined.strip_prefix("unmaximize "))
    {
        return Some((WindowOp::Restore, clean_window_target(rest)));
    }

    if matches!(
        joined,
        "close window" | "close this window" | "quit app" | "exit app" | "close app"
    ) {
        return Some((WindowOp::Close, None));
    }
    if let Some(rest) = joined
        .strip_prefix("close ")
        .or_else(|| joined.strip_prefix("quit "))
        .or_else(|| joined.strip_prefix("exit "))
    {
        // Keep browser tab chords ("close tab", "close this tab") untouched
        if rest == "tab" || rest == "this tab" {
            return None;
        }
        let is_explicit_window = rest.ends_with(" window") || rest.ends_with(" app");
        let cleaned = clean_window_target(rest)?;
        let is_known = canonical_app_name(&cleaned).is_some()
            || matches!(cleaned.as_str(), "explorer" | "browser" | "code");
        if is_explicit_window || is_known || joined.starts_with("quit ") || joined.starts_with("exit ") {
            return Some((WindowOp::Close, Some(cleaned)));
        }
    }

    None
}

fn parse_window_focus_reflex(joined: &str) -> Option<String> {
    // Let compound goals ("focus firefox and open youtube") pass intact to the AI Brain!
    if joined.contains(" and ") || joined.contains(" then ") {
        return None;
    }
    let rest = joined
        .strip_prefix("switch over to ")
        .or_else(|| joined.strip_prefix("switch to "))
        .or_else(|| joined.strip_prefix("go back to "))
        .or_else(|| joined.strip_prefix("focus on "))
        .or_else(|| joined.strip_prefix("focus "))
        .or_else(|| joined.strip_prefix("bring up "))
        .or_else(|| joined.strip_prefix("pull up "))
        .or_else(|| joined.strip_prefix("jump to "))
        .or_else(|| joined.strip_prefix("show window "))?;
    let cleaned = clean_window_target(rest)?;
    let wc = cleaned.split_whitespace().count();
    if wc <= 3 {
        Some(cleaned)
    } else {
        None
    }
}

fn parse_scoped_or_explorer_nav_reflex(
    joined: &str,
    active_window: Option<&WindowInfo>,
    feel: &FeelConfig,
) -> Option<(Vec<Action>, String)> {
    // Pattern A: "go to <folder> in explorer" / "open <folder> in file explorer"
    for suffix in [" in explorer", " in file explorer", " on explorer"] {
        if let Some(prefix) = joined.strip_suffix(suffix) {
            if let Some((shell_path, nice)) = parse_explorer_folder_target(prefix.trim()) {
                return Some((
                    build_explorer_nav_actions(true, shell_path),
                    format!("explorer folder nav reflex -> focus explorer + '{nice}'"),
                ));
            }
        }
    }

    // Pattern B: "in <app> <sub_cmd>" / "on <app> <sub_cmd>"
    if let Some(rest) = joined
        .strip_prefix("in ")
        .or_else(|| joined.strip_prefix("on "))
    {
        let rest_clean = rest.strip_prefix("the ").unwrap_or(rest);
        if let Some((app_key, sub_cmd)) = split_leading_known_app(rest_clean) {
            let sub = sub_cmd.trim();
            if !sub.is_empty() {
                // Explorer folder navigation ("in explorer, go to desktop")
                if matches!(app_key, "explorer" | "file explorer" | "files") {
                    if let Some((shell_path, nice)) = parse_explorer_folder_target(sub) {
                        return Some((
                            build_explorer_nav_actions(true, shell_path),
                            format!("explorer folder nav reflex -> focus explorer + '{nice}'"),
                        ));
                    }
                }
                // General app-scoped Tier 0 reflex ("in chrome, new tab", "in edge, refresh", "in vs code, save")
                if let Some(sub_dec) = parse_tier0_command(sub, None, feel) {
                    if sub_dec.special.is_none() && !sub_dec.actions.is_empty() {
                        let mut acts = Vec::with_capacity(sub_dec.actions.len() + 2);
                        acts.push(Action::WindowControl {
                            op: WindowOp::Focus,
                            target: Some(app_key.to_string()),
                        });
                        acts.push(Action::Wait { ms: 120 });
                        acts.extend(sub_dec.actions);
                        return Some((
                            acts,
                            format!("scoped reflex -> focus '{app_key}' + {}", sub_dec.rationale),
                        ));
                    }
                }
            }
        }
    }

    // Pattern C: Explorer is ALREADY the active foreground window ("go to desktop", "open downloads")
    if let Some(win) = active_window {
        if win.app.eq_ignore_ascii_case("explorer") {
            if let Some((shell_path, nice)) = parse_explorer_folder_target(joined) {
                return Some((
                    build_explorer_nav_actions(false, shell_path),
                    format!("active explorer folder nav reflex -> '{nice}'"),
                ));
            }
        }
    }

    None
}

fn build_explorer_nav_actions(focus_explorer: bool, shell_path: &str) -> Vec<Action> {
    let mut acts = Vec::with_capacity(7);
    if focus_explorer {
        acts.push(Action::WindowControl {
            op: WindowOp::Focus,
            target: Some("explorer".into()),
        });
        acts.push(Action::Wait { ms: 120 });
    }
    acts.push(Action::KeyChord {
        keys: vec!["alt".into(), "d".into()],
    });
    acts.push(Action::Wait { ms: 70 });
    acts.push(Action::TypeText {
        text: shell_path.to_string(),
    });
    acts.push(Action::Wait { ms: 40 });
    acts.push(Action::KeyChord {
        keys: vec!["enter".into()],
    });
    acts
}

fn parse_explorer_folder_target(cmd: &str) -> Option<(&'static str, &'static str)> {
    let raw = cmd
        .strip_prefix("go to ")
        .or_else(|| cmd.strip_prefix("navigate to "))
        .or_else(|| cmd.strip_prefix("open "))
        .or_else(|| cmd.strip_prefix("show "))
        .or_else(|| cmd.strip_prefix("switch to "))?
        .trim();
    let clean = raw
        .strip_prefix("the ")
        .or_else(|| raw.strip_prefix("my "))
        .unwrap_or(raw)
        .trim_end_matches(" folder")
        .trim();
    match clean {
        "desktop" => Some(("shell:Desktop", "Desktop")),
        "downloads" | "download" => Some(("shell:Downloads", "Downloads")),
        "documents" | "document" | "docs" => Some(("shell:Personal", "Documents")),
        "pictures" | "photos" | "images" => Some(("shell:My Pictures", "Pictures")),
        "videos" | "video" => Some(("shell:My Video", "Videos")),
        "music" => Some(("shell:My Music", "Music")),
        "home" | "quick access" => Some(("shell:Home", "Home")),
        "this pc" | "my computer" | "computer" | "drives" => {
            Some(("shell:MyComputerFolder", "This PC"))
        }
        "recycle bin" | "trash" => Some(("shell:RecycleBinFolder", "Recycle Bin")),
        "appdata" | "app data" => Some(("%APPDATA%", "AppData")),
        _ => None,
    }
}

fn split_leading_known_app(s: &str) -> Option<(&'static str, &str)> {
    // Check longest multi-word app names first
    const KNOWN: &[&str] = &[
        "adobe premiere pro",
        "visual studio code",
        "league of legends",
        "windows terminal",
        "davinci resolve",
        "microsoft paint",
        "microsoft edge",
        "command prompt",
        "file explorer",
        "google chrome",
        "premiere pro",
        "vs code",
        "photoshop",
        "premiere",
        "explorer",
        "terminal",
        "powershell",
        "resolve",
        "blender",
        "notepad",
        "browser",
        "chrome",
        "firefox",
        "discord",
        "spotify",
        "vscode",
        "paint",
        "edge",
        "code",
        "slack",
        "steam",
        "cmd",
    ];
    for &app in KNOWN {
        if let Some(rest) = s.strip_prefix(app) {
            if let Some(tail) = rest.strip_prefix(' ') {
                return Some((app, tail));
            }
        }
    }
    None
}

fn parse_app_launch_reflex(joined: &str) -> Option<String> {
    // Never truncate multi-step goals ("open firefox and go to github") into a bare launch!
    if joined.contains(" and ") || joined.contains(" then ") {
        return None;
    }
    if let Some(rest) = joined
        .strip_prefix("launch ")
        .or_else(|| joined.strip_prefix("start app "))
        .or_else(|| joined.strip_prefix("open app "))
    {
        let app = rest
            .trim()
            .strip_prefix("the ")
            .unwrap_or(rest.trim())
            .trim_end_matches(" application")
            .trim_end_matches(" app")
            .trim();
        let wc = app.split_whitespace().count();
        if !app.is_empty() && wc <= 4 {
            return Some(canonical_app_name(app).unwrap_or(app).to_string());
        }
    }
    if let Some(rest) = joined
        .strip_prefix("open ")
        .or_else(|| joined.strip_prefix("start "))
    {
        let trimmed = rest.trim().strip_prefix("the ").unwrap_or(rest.trim());
        let explicit_app_suffix =
            trimmed.ends_with(" app") || trimmed.ends_with(" application");
        let app = trimmed
            .trim_end_matches(" application")
            .trim_end_matches(" app")
            .trim();
        if let Some(canon) = canonical_app_name(app) {
            return Some(canon.to_string());
        }
        if explicit_app_suffix {
            let wc = app.split_whitespace().count();
            if !app.is_empty() && wc <= 4 {
                return Some(app.to_string());
            }
        }
    }
    None
}

fn canonical_app_name(name: &str) -> Option<&'static str> {
    match name {
        "chrome" | "google chrome" => Some("Google Chrome"),
        "edge" | "microsoft edge" => Some("Microsoft Edge"),
        "firefox" => Some("Firefox"),
        "notepad" => Some("Notepad"),
        "calculator" | "calc" => Some("Calculator"),
        "terminal" | "windows terminal" => Some("Terminal"),
        "powershell" => Some("PowerShell"),
        "cmd" | "command prompt" => Some("Command Prompt"),
        "explorer" | "file explorer" | "files" => Some("File Explorer"),
        "vs code" | "vscode" | "visual studio code" => Some("Visual Studio Code"),
        "t3 code" | "t3" => Some("T3 Code"),
        "spotify" => Some("Spotify"),
        "discord" => Some("Discord"),
        "slack" => Some("Slack"),
        "steam" => Some("Steam"),
        "paint" | "ms paint" | "mspaint" | "microsoft paint" => Some("Paint"),
        "snipping tool" => Some("Snipping Tool"),
        "windows settings" | "system settings" | "settings" => Some("Settings"),
        "word" | "microsoft word" => Some("Word"),
        "excel" | "microsoft excel" => Some("Excel"),
        "powerpoint" | "microsoft powerpoint" => Some("PowerPoint"),
        "outlook" | "microsoft outlook" => Some("Outlook"),
        "obs" | "obs studio" => Some("OBS Studio"),
        "davinci" | "resolve" | "davinci resolve" => Some("DaVinci Resolve"),
        "premiere" | "premiere pro" | "adobe premiere" | "adobe premiere pro" => {
            Some("Adobe Premiere Pro")
        }
        "after effects" | "adobe after effects" => Some("Adobe After Effects"),
        "photoshop" | "adobe photoshop" => Some("Adobe Photoshop"),
        "illustrator" | "adobe illustrator" => Some("Adobe Illustrator"),
        "lightroom" | "adobe lightroom" => Some("Adobe Lightroom"),
        "audition" | "adobe audition" => Some("Adobe Audition"),
        "league" | "league of legends" | "lol" => Some("League of Legends"),
        "valorant" => Some("VALORANT"),
        "minecraft" => Some("Minecraft"),
        "blender" => Some("Blender"),
        "figma" => Some("Figma"),
        "gimp" => Some("GIMP"),
        "krita" => Some("Krita"),
        "audacity" => Some("Audacity"),
        "fl studio" => Some("FL Studio"),
        "ableton" | "ableton live" => Some("Ableton Live"),
        "kicad" => Some("KiCad"),
        "libreoffice" => Some("LibreOffice"),
        "notion" => Some("Notion"),
        "obsidian" => Some("Obsidian"),
        "zoom" => Some("Zoom"),
        "teams" | "microsoft teams" => Some("Microsoft Teams"),
        "vlc" => Some("VLC"),
        _ => None,
    }
}

fn strip_leading_word(s: &str) -> Option<String> {
    let trimmed = s.trim();
    let idx = trimmed.find(char::is_whitespace)?;
    Some(trimmed[idx..].trim().to_string())
}

fn split_type_into(rest: &str) -> Option<(String, String, bool)> {
    let lower = rest.to_ascii_lowercase();
    let pos = lower.rfind(" into ")?;
    let text_part = rest[..pos].trim().to_string();
    let mut target_part = rest[pos + 6..].trim().to_string();
    if text_part.is_empty() || target_part.is_empty() {
        return None;
    }
    let mut submit = false;
    for suffix in [" and submit", " and enter", " then submit", " then enter"] {
        if target_part.to_ascii_lowercase().ends_with(suffix) {
            let new_len = target_part.len() - suffix.len();
            target_part.truncate(new_len);
            target_part = target_part.trim().to_string();
            submit = true;
            break;
        }
    }
    if target_part.is_empty() {
        return None;
    }
    Some((text_part, target_part, submit))
}

fn normalize_label(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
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

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use eh_core::{Rect, UiElement, WindowInfo};

    fn sample_snap() -> UiSnapshot {
        UiSnapshot {
            snapshot_id: 5,
            window: WindowInfo {
                id: "win:1".into(),
                pid: 1,
                app: "Code".into(),
                title: "event-horizon".into(),
                bounds: Rect { x: 0, y: 0, w: 1920, h: 1080 },
                is_elevated: false,
            },
            elements: vec![
                UiElement {
                    id: 1,
                    role: "button".into(),
                    name: "Explorer".into(),
                    bounds: Rect { x: 0, y: 48, w: 48, h: 48 },
                    actions: vec!["press".into()],
                    focused: false,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 2,
                    role: "textbox".into(),
                    name: "Password".into(),
                    bounds: Rect { x: 60, y: 80, w: 220, h: 28 },
                    actions: vec![],
                    focused: false,
                    enabled: true,
                    sensitive: true,
                },
            ],
            truncated: false,
            dom_opaque: false,
            hash: "h".into(),
            elapsed_ms: 1.0,
        }
    }

    #[test]
    fn tier0_matches_chinese_labels_without_losing_the_click_target() {
        let feel = FeelConfig::default();
        let mut snap = sample_snap();
        snap.elements[0].name = "设置".into();

        // A missing snapshot or label must not turn a targeted click into ClickHere.
        assert!(parse_tier0_command("click 设置", None, &feel).is_none());
        assert!(parse_tier0_command("click 退出", Some(&snap), &feel).is_none());

        for command in ["click 设置", "设置", "Click「设置」", "click #1"] {
            let decision = parse_tier0_command(command, Some(&snap), &feel).unwrap();
            assert_eq!(
                decision.actions,
                vec![Action::Press {
                    snapshot_id: snap.snapshot_id,
                    element_id: 1,
                }],
                "{command}"
            );
        }
    }

    #[test]
    fn tier0_asks_before_acting_on_ambiguous_labels() {
        let feel = FeelConfig::default();
        let mut router = VoiceRouter::new_tier0_only();
        for (label, command) in [("设置", "click 设置"), ("Settings", "open settings")] {
            let mut snap = sample_snap();
            snap.elements[0].name = label.into();
            let mut other = snap.elements[0].clone();
            other.id = 3;
            snap.elements.push(other.clone());

            for with_prefix in [false, true] {
                if with_prefix {
                    other.id = 4;
                    other.name = format!("{label} Sync");
                    snap.elements.push(other.clone());
                }
                let parsed = parse_tier0_command(command, Some(&snap), &feel).unwrap();
                assert!(matches!(parsed.actions.as_slice(), [Action::AskUser { .. }]));
                let routed = router.route_text(command, Some(&snap), &feel);
                assert_eq!(routed.actions, parsed.actions);
                assert!(!routed.escalated);
            }
        }
    }

    #[test]
    fn ambiguous_open_does_not_launch_an_app() {
        let feel = FeelConfig::default();
        let mut router = VoiceRouter::new_tier0_only();
        let mut snap = sample_snap();
        let command = "open settings";
        assert!(router
            .try_fast_no_dom(command, Some(&snap.window), &feel)
            .is_none());
        let missing = router.route_text(command, Some(&snap), &feel);
        assert!(matches!(missing.actions.as_slice(), [Action::LaunchApp { .. }]));

        for (first, second) in [
            ("Settings Sync", "Settings Menu"),
            ("App Settings", "User Settings"),
        ] {
            snap.elements[0].name = first.into();
            snap.elements[1].name = second.into();
            let routed = router.route_text(command, Some(&snap), &feel);
            assert!(matches!(routed.actions.as_slice(), [Action::AskUser { .. }]));
        }
    }

    #[test]
    fn targeted_typing_only_uses_editable_matches() {
        let feel = FeelConfig::default();
        let mut snap = sample_snap();
        let mut field = snap.elements.pop().unwrap();
        snap.elements[0].name = "搜索".into();
        let command = "type 你好 into 搜索";
        let no_field = parse_tier0_command(command, Some(&snap), &feel).unwrap();
        assert!(matches!(no_field.actions.as_slice(), [Action::AskUser { .. }]));

        snap.elements[0].role = "combobox".into();
        let read_only = parse_tier0_command(command, Some(&snap), &feel).unwrap();
        assert!(matches!(read_only.actions.as_slice(), [Action::AskUser { .. }]));
        snap.elements[0].actions = vec!["set_value".into()];
        let editable = parse_tier0_command(command, Some(&snap), &feel).unwrap();
        assert!(matches!(
            editable.actions.as_slice(),
            [Action::SetValue { element_id: 1, .. }]
        ));
        snap.elements[0].role = "button".into();
        snap.elements[0].actions = vec!["press".into()];

        field.name = "搜索".into();
        field.sensitive = false;
        snap.elements.push(field.clone());
        let unique = parse_tier0_command(command, Some(&snap), &feel).unwrap();
        assert!(matches!(
            unique.actions.as_slice(),
            [Action::SetValue { element_id: 2, text, .. }] if text == "你好"
        ));

        field.id = 3;
        snap.elements.push(field);
        let duplicate = parse_tier0_command(command, Some(&snap), &feel).unwrap();
        assert!(matches!(duplicate.actions.as_slice(), [Action::AskUser { .. }]));
    }

    #[test]
    fn fuzzy_thresholds_count_characters_and_keep_single_han_exact_matches() {
        let feel = FeelConfig::default();
        let mut snap = sample_snap();
        for (command, name) in [
            ("click 是", "答案 是"),
            ("click 是", "是 默认"),
            ("click 设置", "打开 设置"),
        ] {
            snap.elements[0].name = name.into();
            assert!(parse_tier0_command(command, Some(&snap), &feel).is_none());
        }
        snap.elements[0].name = "是".into();
        let exact = parse_tier0_command("click 是", Some(&snap), &feel).unwrap();
        assert!(matches!(
            exact.actions.as_slice(),
            [Action::Press { element_id: 1, .. }]
        ));
    }

    #[test]
    fn tier0_preserves_chinese_text_and_mixed_language_field_names() {
        let feel = FeelConfig::default();
        let mut snap = sample_snap();
        snap.elements[1].name = "搜索 AI".into();
        snap.elements[1].sensitive = false;
        let mut other = snap.elements[1].clone();
        other.id = 3;
        other.name = "询问 AI".into();
        snap.elements.push(other);

        let decision =
            parse_tier0_command("type 你好，世界 into 搜索 ai", Some(&snap), &feel).unwrap();
        assert_eq!(
            decision.actions,
            vec![Action::SetValue {
                snapshot_id: snap.snapshot_id,
                element_id: 2,
                text: "你好，世界".into(),
                submit: false,
            }]
        );
    }

    #[test]
    fn tier0_parses_numbers_labels_scrolls_and_abort() {
        let snap = sample_snap();
        let feel = FeelConfig::default();

        let d1 = parse_tier0_command("click number 14", Some(&snap), &feel).unwrap();
        assert_eq!(d1.actions[0], Action::Press { snapshot_id: 5, element_id: 14 });

        let d2 = parse_tier0_command("click explorer", Some(&snap), &feel).unwrap();
        assert_eq!(d2.actions[0], Action::Press { snapshot_id: 5, element_id: 1 });

        let d3 = parse_tier0_command("scroll down five", Some(&snap), &feel).unwrap();
        assert_eq!(
            d3.actions[0],
            Action::Scroll {
                dx: 0,
                dy: 5,
                unit: ScrollUnit::Line,
                at: None,
                modifiers: vec![],
            }
        );

        let d4 = parse_tier0_command("stop", Some(&snap), &feel).unwrap();
        assert_eq!(d4.special, Some(SpecialCommand::Abort));

        // Dynamic biasing includes Explorer & Code, NEVER sensitive Password fields
        let kw = extract_bias_keywords(Some(&snap), 64);
        assert!(kw.iter().any(|k| k == "Explorer"));
        assert!(!kw.iter().any(|k| k == "Password"));
    }

    #[test]
    fn tier0_handles_polite_wrappers_click_here_fuzzy_labels_and_app_launch() {
        let mut snap = sample_snap();
        snap.elements.push(UiElement {
            id: 3,
            role: "button".into(),
            name: "Settings and more".into(),
            bounds: Rect { x: 1850, y: 12, w: 36, h: 32 },
            actions: vec!["press".into()],
            focused: false,
            enabled: true,
            sensitive: false,
        });
        snap.elements.push(UiElement {
            id: 4,
            role: "textbox".into(),
            name: "Address and search bar".into(),
            bounds: Rect { x: 240, y: 12, w: 600, h: 32 },
            actions: vec!["set_value".into()],
            focused: false,
            enabled: true,
            sensitive: false,
        });
        let feel = FeelConfig::default();

        // Polite wrappers stripped cleanly
        let s1 = parse_tier0_command("hey could you scroll down 4 please", Some(&snap), &feel).unwrap();
        assert_eq!(
            s1.actions[0],
            Action::Scroll {
                dx: 0,
                dy: 4,
                unit: ScrollUnit::Line,
                at: None,
                modifiers: vec![],
            }
        );

        // Direct cursor clicks
        let c1 = parse_tier0_command("click", Some(&snap), &feel).unwrap();
        assert_eq!(
            c1.special,
            Some(SpecialCommand::ClickHere {
                button: MouseButton::Left,
                count: 1
            })
        );
        let c2 = parse_tier0_command("double click", Some(&snap), &feel).unwrap();
        assert_eq!(
            c2.special,
            Some(SpecialCommand::ClickHere {
                button: MouseButton::Left,
                count: 2
            })
        );
        let c3 = parse_tier0_command("right click here", Some(&snap), &feel).unwrap();
        assert_eq!(
            c3.special,
            Some(SpecialCommand::ClickHere {
                button: MouseButton::Right,
                count: 1
            })
        );

        // Fuzzy word-boundary UI matching with conversational wrappers ("click on the settings button")
        let f1 = parse_tier0_command("please click on the settings button", Some(&snap), &feel).unwrap();
        assert_eq!(f1.actions[0], Action::Press { snapshot_id: 5, element_id: 3 });

        // Targeted typing into fuzzy-matched input ("type rust into search and submit")
        let t1 = parse_tier0_command("type rust into search and submit", Some(&snap), &feel).unwrap();
        assert_eq!(
            t1.actions[0],
            Action::SetValue {
                snapshot_id: 5,
                element_id: 4,
                text: "rust".into(),
                submit: true
            }
        );

        // Direct typing + submit ("type hello world and enter")
        let t2 = parse_tier0_command("type hello world and enter", Some(&snap), &feel).unwrap();
        assert_eq!(t2.actions.len(), 3);
        assert_eq!(t2.actions[0], Action::TypeText { text: "hello world".into() });
        assert_eq!(t2.actions[2], Action::KeyChord { keys: vec!["enter".into()] });

        // Native OS app launch fallback when target is not in current DOM
        let app = parse_tier0_command("open notepad", Some(&snap), &feel).unwrap();
        assert_eq!(app.actions[0], Action::LaunchApp { query: "Notepad".into() });

        let paint = parse_tier0_command("open microsoft paint", Some(&snap), &feel).unwrap();
        assert_eq!(paint.actions[0], Action::LaunchApp { query: "Paint".into() });

        let resolve = parse_tier0_command("open davinci resolve", Some(&snap), &feel).unwrap();
        assert_eq!(resolve.actions[0], Action::LaunchApp { query: "DaVinci Resolve".into() });

        let prem = parse_tier0_command("open premiere pro", Some(&snap), &feel).unwrap();
        assert_eq!(prem.actions[0], Action::LaunchApp { query: "Adobe Premiere Pro".into() });

        let lol = parse_tier0_command("open league of legends", Some(&snap), &feel).unwrap();
        assert_eq!(lol.actions[0], Action::LaunchApp { query: "League of Legends".into() });

        // Relative drag & key hold motor primitives
        let drag = parse_tier0_command("drag right 200", Some(&snap), &feel).unwrap();
        assert!(matches!(
            drag.special,
            Some(SpecialCommand::DragRel {
                dx: 200,
                dy: 0,
                button: MouseButton::Left,
                ..
            })
        ));
        let hold = parse_tier0_command("hold space for 2 seconds", Some(&snap), &feel).unwrap();
        assert_eq!(
            hold.actions[0],
            Action::KeyHold {
                keys: vec!["space".into()],
                hold_ms: 2000
            }
        );

        // Basic media & zoom controls
        let z = parse_tier0_command("zoom in", Some(&snap), &feel).unwrap();
        assert_eq!(z.actions[0], Action::KeyChord { keys: vec!["ctrl".into(), "+".into()] });
        let vol = parse_tier0_command("mute", Some(&snap), &feel).unwrap();
        assert_eq!(vol.actions[0], Action::KeyChord { keys: vec!["volume_mute".into()] });

        // Native OS window management ("minimize explorer", "maximize", "restore chrome", "close notepad", "switch to discord")
        let w1 = parse_tier0_command("minimize explorer", Some(&snap), &feel).unwrap();
        assert_eq!(
            w1.actions[0],
            Action::WindowControl {
                op: WindowOp::Minimize,
                target: Some("explorer".into()),
            }
        );
        let w2 = parse_tier0_command("minimize", Some(&snap), &feel).unwrap();
        assert_eq!(
            w2.actions[0],
            Action::WindowControl {
                op: WindowOp::Minimize,
                target: None,
            }
        );
        let w3 = parse_tier0_command("maximize chrome", Some(&snap), &feel).unwrap();
        assert_eq!(
            w3.actions[0],
            Action::WindowControl {
                op: WindowOp::Maximize,
                target: Some("chrome".into()),
            }
        );
        let w4 = parse_tier0_command("close notepad", Some(&snap), &feel).unwrap();
        assert_eq!(
            w4.actions[0],
            Action::WindowControl {
                op: WindowOp::Close,
                target: Some("notepad".into()),
            }
        );
        let w5 = parse_tier0_command("switch to discord", Some(&snap), &feel).unwrap();
        assert_eq!(
            w5.actions[0],
            Action::WindowControl {
                op: WindowOp::Focus,
                target: Some("discord".into()),
            }
        );
        // "close tab" must still route to Ctrl+W, NOT WindowControl::Close
        let tab = parse_tier0_command("close tab", Some(&snap), &feel).unwrap();
        assert_eq!(tab.actions[0], Action::KeyChord { keys: vec!["ctrl".into(), "w".into()] });

        // Explorer folder navigation & app-scoped commands ("in explorer, go to desktop", "in chrome, new tab")
        let exp = parse_tier0_command("in explorer, go to desktop", Some(&snap), &feel).unwrap();
        assert_eq!(
            exp.actions[0],
            Action::WindowControl {
                op: WindowOp::Focus,
                target: Some("explorer".into())
            }
        );
        assert_eq!(exp.actions[2], Action::KeyChord { keys: vec!["alt".into(), "d".into()] });
        assert_eq!(exp.actions[4], Action::TypeText { text: "shell:Desktop".into() });
        assert_eq!(exp.actions[6], Action::KeyChord { keys: vec!["enter".into()] });

        let exp2 = parse_tier0_command("go to downloads in explorer", Some(&snap), &feel).unwrap();
        assert_eq!(exp2.actions[4], Action::TypeText { text: "shell:Downloads".into() });

        let scoped = parse_tier0_command("in chrome, new tab", Some(&snap), &feel).unwrap();
        assert_eq!(
            scoped.actions[0],
            Action::WindowControl {
                op: WindowOp::Focus,
                target: Some("chrome".into())
            }
        );
        assert_eq!(scoped.actions[2], Action::KeyChord { keys: vec!["ctrl".into(), "t".into()] });
    }

    #[test]
    fn proper_noun_asr_normalization_and_bias_budget_preserve_firefox() {
        assert_eq!(normalize_asr_proper_nouns("open fire fox"), "open Firefox");
        assert_eq!(normalize_asr_proper_nouns("launch firebox please"), "launch Firefox please");
        assert_eq!(normalize_asr_proper_nouns("go to git hub"), "go to GitHub");
        assert_eq!(normalize_asr_proper_nouns("open v s code"), "open VS Code");
        assert_eq!(normalize_asr_proper_nouns("ask gemini helium"), "ask Gemini Helium");

        // Even with 120 noisy DOM elements, Firefox + custom vocab + installed apps MUST remain in bias list!
        let mut snap = UiSnapshot {
            snapshot_id: 1,
            window: WindowInfo {
                id: "w1".into(),
                pid: 1,
                app: "t3code".into(),
                title: "T3 Code".into(),
                bounds: Rect { x: 0, y: 0, w: 1200, h: 800 },
                is_elevated: false,
            },
            elements: Vec::new(),
            truncated: false,
            dom_opaque: false,
            hash: "h".into(),
            elapsed_ms: 1.0,
        };
        for i in 1..=120 {
            snap.elements.push(UiElement {
                id: i,
                role: "button".into(),
                name: format!("Item Button {i}"),
                bounds: Rect { x: 0, y: 0, w: 40, h: 20 },
                actions: vec!["press".into()],
                focused: false,
                enabled: true,
                sensitive: false,
            });
        }
        let terms = extract_bias_keywords_with_extras(
            Some(&snap),
            &["MyCustomApp".into()],
            &["Ptyxis".into(), "Signal".into()],
            140,
        );
        assert!(terms.iter().any(|t| t == "MyCustomApp"));
        assert!(terms.iter().any(|t| t == "Firefox"));
        assert!(terms.iter().any(|t| t == "Ptyxis"));
        assert!(terms.iter().any(|t| t == "Signal"));

        // "Focus on firefox" (and phonetic split "focus on fire fox") must route at Tier 0 -> WindowControl Focus 'firefox'
        let feel = FeelConfig::default();
        let mut router = VoiceRouter::new_tier0_only();
        let dec = router.route_text(&normalize_asr_proper_nouns("Focus on fire fox"), None, &feel);
        assert_eq!(dec.tier, 0);
        assert_eq!(
            dec.actions,
            vec![Action::WindowControl {
                op: WindowOp::Focus,
                target: Some("firefox".into()),
            }]
        );

        // Compound & conversational goals must NOT be hijacked/truncated by Tier 0 — escalate cleanly!
        let compound = router.route_text("open firefox and search for rust", None, &feel);
        assert!(compound.escalated, "compound goal must escalate to AI Brain");
        let conv = router.route_text("check my messages on signal", None, &feel);
        assert!(conv.escalated, "conversational request must escalate to AI Brain");
    }
}
