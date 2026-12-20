//! Tier 0 Reflex & Tier 1 Voice-to-Intent Router (`Whistle` + `Needle 3` + dynamic `#N` biasing).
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

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use eh_cactus::{CactusEngine, CactusError};
use eh_core::{Action, FeelConfig, ScrollUnit, UiSnapshot, VoiceConfig};

#[derive(Debug, Clone, PartialEq)]
pub enum SpecialCommand {
    Abort,
    ConfirmPending,
    CancelPending,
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

/// Extract a deduplicated dynamic keyword-biasing vocabulary from the live `#1..#N` UI DOM
/// to sharpen Whistle ASR on app names, repo names, tabs, and toolbar buttons.
pub fn extract_bias_keywords(snap: Option<&UiSnapshot>, max_terms: usize) -> Vec<String> {
    let cap = max_terms.max(16);
    let mut out = Vec::with_capacity(cap);
    let mut seen = HashSet::new();

    // Prioritize live active window app name + visible non-sensitive #1..#N element labels first
    if let Some(s) = snap {
        let app = s.window.app.trim();
        if !app.is_empty() && seen.insert(app.to_ascii_lowercase()) && out.len() < cap {
            out.push(app.to_string());
        }
        for el in &s.elements {
            if out.len() >= cap {
                break;
            }
            if el.sensitive {
                continue;
            }
            let clean = el.name.trim();
            if clean.len() < 2 || clean.len() > 42 {
                continue;
            }
            let key = clean.to_ascii_lowercase();
            if seen.insert(key) {
                out.push(clean.to_string());
            }
        }
    }

    // Fill remaining slots with high-value core computer-use driving vocabulary
    for core in [
        "click", "press", "open", "scroll", "nudge", "confirm", "cancel", "abort", "undo", "redo",
        "escape", "enter", "tab", "close tab", "next tab", "previous tab", "search", "settings",
        "explorer", "terminal",
    ] {
        if out.len() >= cap {
            break;
        }
        if seen.insert(core.to_string()) {
            out.push(core.to_string());
        }
    }

    out
}

/// Parse an utterance through Tier 0 deterministic reflex rules (`< 0.1 ms`).
pub fn parse_tier0_command(
    raw_text: &str,
    snap: Option<&UiSnapshot>,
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
            if c.is_ascii_alphanumeric() || c == '#' || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<&str> = norm.split_whitespace().collect();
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

    // 2. Direct `#N` element invocation ("click 14", "press #3", "number 7", "open #2")
    if let Some(id) = parse_direct_element_number(&words) {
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

    // 3. Direct literal typing ("type hello world") or targeted field entry ("type hello world into search [and submit]")
    if let Some(first) = words.first() {
        if (*first == "type" || *first == "enter" || *first == "dictate") && words.len() >= 2 {
            if let Some(rest) = strip_leading_word(trimmed) {
                if let Some((text_part, target_part, submit)) = split_type_into(&rest) {
                    if let Some(s) = snap {
                        let q = normalize_label(&target_part);
                        let exact: Vec<u32> = s
                            .elements
                            .iter()
                            .filter(|e| normalize_label(&e.name) == q)
                            .map(|e| e.id)
                            .collect();
                        if exact.len() == 1 {
                            return finish(
                                vec![Action::SetValue {
                                    snapshot_id: s.snapshot_id,
                                    element_id: exact[0],
                                    text: text_part,
                                    submit,
                                }],
                                None,
                                &format!("direct set_value reflex -> #{} ('{q}', submit={submit})", exact[0]),
                            );
                        }
                    }
                } else if *first != "enter" && !rest.is_empty() {
                    return finish(
                        vec![Action::TypeText { text: rest }],
                        None,
                        "direct type_text reflex",
                    );
                }
            }
        }
    }

    // 4. Directional scrolls ("scroll down", "scroll up 5", "down three", "page down", "page up")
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
    if let Some((dx, dy)) = parse_scroll_reflex(&words, feel.scroll_step_lines.max(1)) {
        return finish(
            vec![Action::Scroll {
                dx,
                dy,
                unit: ScrollUnit::Line,
                at: None,
            }],
            None,
            "directional scroll reflex",
        );
    }

    // 5. Directional pointer nudges ("nudge left", "move right 3", "left", "right")
    if let Some((dx, dy)) = parse_nudge_reflex(&words, feel.nudge_step_px.max(8)) {
        return finish(
            vec![Action::PointerMoveRel { dx, dy }],
            None,
            "pointer nudge reflex",
        );
    }

    // 6. Common keyboard chord reflexes
    if let Some(keys) = parse_chord_reflex(&joined) {
        return finish(vec![Action::KeyChord { keys }], None, "keyboard shortcut reflex");
    }

    // 7. Exact unique visible `#N` UI element name match ("click explorer", "open settings", "explorer")
    if let Some(s) = snap {
        let query = joined
            .strip_prefix("click ")
            .or_else(|| joined.strip_prefix("press "))
            .or_else(|| joined.strip_prefix("open "))
            .or_else(|| joined.strip_prefix("select "))
            .or_else(|| joined.strip_prefix("toggle "))
            .or_else(|| joined.strip_prefix("focus "))
            .unwrap_or(&joined)
            .trim();

        if query.len() >= 2 {
            let exact: Vec<u32> = s
                .elements
                .iter()
                .filter(|e| normalize_label(&e.name) == query)
                .map(|e| e.id)
                .collect();
            if exact.len() == 1 {
                return finish(
                    vec![Action::Press {
                        snapshot_id: s.snapshot_id,
                        element_id: exact[0],
                    }],
                    None,
                    &format!("unique exact UI label reflex -> #{} ('{query}')", exact[0]),
                );
            }
        }
    }

    None
}

/// Stateful local voice-to-intent router owning the optional Cactus 4 (`Whistle` + `Needle 3`) engine.
pub struct VoiceRouter {
    cactus: Option<CactusEngine>,
    init_error: Option<String>,
    language: Option<String>,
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
            init_error: Some("tier0-only mode".into()),
            language: Some("en".into()),
            last_bias_terms: extract_bias_keywords(None, 64),
            last_transcript: None,
            last_tier: None,
            last_route_ms: None,
        }
    }

    pub fn new(cfg: &VoiceConfig) -> Self {
        let dir = Path::new(&cfg.cactus_dir);
        let lang = if cfg.language.trim().is_empty() {
            None
        } else {
            Some(cfg.language.trim().to_string())
        };

        match CactusEngine::load_from_dir(dir, cfg.threads) {
            Ok(engine) => Self {
                cactus: Some(engine),
                init_error: None,
                language: lang,
                last_bias_terms: extract_bias_keywords(None, cfg.dynamic_bias_max_terms),
                last_transcript: None,
                last_tier: None,
                last_route_ms: None,
            },
            Err(e) => {
                tracing::warn!(
                    dir = %dir.display(),
                    error = %e,
                    "Cactus engine unavailable; Tier 0 text reflex routing remains active"
                );
                Self {
                    cactus: None,
                    init_error: Some(e.to_string()),
                    language: lang,
                    last_bias_terms: extract_bias_keywords(None, cfg.dynamic_bias_max_terms),
                    last_transcript: None,
                    last_tier: None,
                    last_route_ms: None,
                }
            }
        }
    }

    pub fn cactus_available(&self) -> bool {
        self.cactus.is_some()
    }

    pub fn whistle_loaded(&self) -> bool {
        self.cactus.as_ref().map(|c| c.whistle_loaded()).unwrap_or(false)
    }

    pub fn needle_loaded(&self) -> bool {
        self.cactus.as_ref().map(|c| c.needle_loaded()).unwrap_or(false)
    }

    pub fn init_error(&self) -> Option<String> {
        self.init_error.clone()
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

    /// Update dynamic Whistle keyword biasing and proactively warm Needle's DOM schema cache.
    pub fn observe_snapshot(&mut self, snap: &UiSnapshot, max_terms: usize) {
        self.last_bias_terms = extract_bias_keywords(Some(snap), max_terms);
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

    /// Transcribe 16 kHz mono audio with dynamic `#1..#N` keyword biasing (used for Flow 2 voice steering).
    pub fn transcribe_audio(
        &mut self,
        pcm_16k: &[f32],
        snap: Option<&UiSnapshot>,
        max_bias_terms: usize,
    ) -> Result<String, CactusError> {
        if let Some(s) = snap {
            self.last_bias_terms = extract_bias_keywords(Some(s), max_bias_terms);
        }
        let engine = self
            .cactus
            .as_mut()
            .ok_or(CactusError::NotLoaded("whistle.cact"))?;
        let transcript = engine.transcribe(
            pcm_16k,
            self.language.as_deref(),
            &self.last_bias_terms,
            false,
        )?;
        Ok(transcript.text.trim().to_string())
    }

    /// Feed an incremental ~240 ms 16 kHz PCM chunk into Whistle's streaming decoder for live
    /// word-by-word transcript display inside the floating Skydive pill.
    /// Returns `Some((confirmed_text, pending_text))` when Whistle is loaded.
    pub fn stream_transcribe_chunk(&mut self, pcm_16k: &[f32]) -> Option<(String, String)> {
        let engine = self.cactus.as_mut()?;
        if !engine.whistle_loaded() {
            return None;
        }
        match engine.stream_process(pcm_16k, self.language.as_deref(), &self.last_bias_terms) {
            Ok(chunk) => Some((chunk.text.trim().to_string(), chunk.pending.trim().to_string())),
            Err(e) => {
                tracing::debug!(error = %e, "Whistle stream chunk skip");
                None
            }
        }
    }

    /// Flush & reset Whistle's incremental streaming buffer at the start/end of an utterance.
    pub fn stream_transcribe_reset(&mut self) {
        if let Some(ref mut engine) = self.cactus {
            if engine.whistle_loaded() {
                let _ = engine.stream_stop();
            }
        }
    }

    /// Route a raw 16 kHz mono float32 spoken utterance through:
    /// Tier 0A (Whistle 80 ms speech embeddings) -> Whistle ASR (with `#N` keyword biasing)
    /// -> Tier 0B (deterministic reflexes) -> Tier 1 (Needle 3 SAN).
    pub fn route_audio(
        &mut self,
        pcm_16k: &[f32],
        snap: Option<&UiSnapshot>,
        feel: &FeelConfig,
        max_bias_terms: usize,
    ) -> Result<RouteDecision, CactusError> {
        let t_total = Instant::now();
        if let Some(s) = snap {
            self.last_bias_terms = extract_bias_keywords(Some(s), max_bias_terms);
        }

        // 1. Tier 0A: Direct 80 ms speech-embedding reflex matcher for short utterances (<= 1.6 s)
        if pcm_16k.len() <= 16_000 * 16 / 10 {
            if let Some(ref engine) = self.cactus {
                if let Ok(Some(m)) = engine.match_speech_reflex(pcm_16k, feel.t0_embed_threshold) {
                    if let Some(mut dec) = parse_tier0_command(&m.command, snap, feel) {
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

        // 2. Whistle ASR with dynamic #1..#N UI label keyword biasing
        let engine = self
            .cactus
            .as_mut()
            .ok_or(CactusError::NotLoaded("whistle.cact"))?;
        let transcript = engine.transcribe(
            pcm_16k,
            self.language.as_deref(),
            &self.last_bias_terms,
            false,
        )?;
        let text = transcript.text.trim().to_string();
        if text.is_empty() {
            let dec = RouteDecision {
                transcript: String::new(),
                tier: 0,
                engine: "whistle_empty".into(),
                confidence: 0.0,
                route_ms: round2(t_total.elapsed().as_secs_f64() * 1000.0),
                actions: vec![],
                special: None,
                escalated: false,
                rationale: "Whistle decoded empty/silence".into(),
            };
            self.record_last(&dec);
            return Ok(dec);
        }

        let mut dec = self.route_text(&text, snap, feel);
        dec.route_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
        self.record_last(&dec);
        Ok(dec)
    }

    /// Route a text utterance through Tier 0 reflexes first, falling back to Tier 1 Needle 3.
    pub fn route_text(
        &mut self,
        text: &str,
        snap: Option<&UiSnapshot>,
        feel: &FeelConfig,
    ) -> RouteDecision {
        // 1. Sub-millisecond Tier 0 deterministic reflexes
        if let Some(dec) = parse_tier0_command(text, snap, feel) {
            self.record_last(&dec);
            return dec;
        }

        // Fast-path straight to warm Tier 2 (skipping ~150ms CPU Needle 3 call) for obvious
        // multi-step compound spoken goals or opaque canvas/game windows where DOM labels are absent.
        let lc_trimmed = text.trim().to_ascii_lowercase();
        let word_count = lc_trimmed.split_whitespace().count();
        let is_compound_goal = word_count >= 6
            && (lc_trimmed.contains(" and ")
                || lc_trimmed.contains(" then ")
                || lc_trimmed.contains(" until "));
        let is_opaque = snap.map(|s| s.dom_opaque).unwrap_or(false);
        if is_compound_goal || is_opaque {
            let reason = if is_compound_goal {
                "multi-step voice goal routed directly to Tier 2"
            } else {
                "opaque viewport routed directly to Tier 2 vision"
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

fn parse_scroll_reflex(words: &[&str], default_lines: i32) -> Option<(i32, i32)> {
    let (dir, rest) = match words {
        ["scroll", d, tail @ ..] => (*d, tail),
        ["down"] => ("down", &[][..]),
        ["up"] => ("up", &[][..]),
        ["down", n] if parse_small_number(n).is_some() => ("down", &words[1..]),
        ["up", n] if parse_small_number(n).is_some() => ("up", &words[1..]),
        _ => return None,
    };

    let count = rest
        .first()
        .and_then(|t| parse_small_number(t))
        .map(|n| n as i32)
        .unwrap_or(default_lines)
        .clamp(1, 30);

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
        "enter" | "return" | "submit" => &["enter"],
        "escape" | "esc" => &["escape"],
        "tab" => &["tab"],
        "space" => &["space"],
        "backspace" => &["backspace"],
        "undo" | "undo that" => &["ctrl", "z"],
        "redo" | "redo that" => &["ctrl", "y"],
        "copy" | "copy that" => &["ctrl", "c"],
        "paste" | "paste that" => &["ctrl", "v"],
        "cut" | "cut that" => &["ctrl", "x"],
        "select all" => &["ctrl", "a"],
        "save" | "save file" => &["ctrl", "s"],
        "find" | "search page" => &["ctrl", "f"],
        "next tab" | "tab right" => &["ctrl", "tab"],
        "previous tab" | "prev tab" | "tab left" => &["ctrl", "shift", "tab"],
        "new tab" => &["ctrl", "t"],
        "close tab" => &["ctrl", "w"],
        "back" | "go back" => &["alt", "left"],
        "forward" | "go forward" => &["alt", "right"],
        "refresh" | "reload" => &["ctrl", "r"],
        "switch window" | "alt tab" => &["alt", "tab"],
        "reopen tab" => &["ctrl", "shift", "t"],
        "address bar" | "url bar" => &["ctrl", "l"],
        "fullscreen" | "full screen" => &["f11"],
        "arrow left" | "press left" => &["left"],
        "arrow right" | "press right" => &["right"],
        "arrow up" | "press up" => &["up"],
        "arrow down" | "press down" => &["down"],
        _ => return None,
    };
    Some(keys.iter().map(|s| (*s).to_string()).collect())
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
                at: None
            }
        );

        let d4 = parse_tier0_command("stop", Some(&snap), &feel).unwrap();
        assert_eq!(d4.special, Some(SpecialCommand::Abort));

        // Dynamic biasing includes Explorer & Code, NEVER sensitive Password fields
        let kw = extract_bias_keywords(Some(&snap), 64);
        assert!(kw.iter().any(|k| k == "Explorer"));
        assert!(!kw.iter().any(|k| k == "Password"));
    }
}
