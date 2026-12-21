//! Safe high-level Cactus 4.2+ engine wrapper for Whistle (ASR + 80 ms speech embeddings)
//! and Needle 3 (grammar-constrained CPU voice-to-intent routing).

pub mod ffi;
pub mod reflex;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use eh_core::{Action, FeelConfig, ScrollUnit, UiSnapshot};
use serde::Deserialize;
use serde_json::json;
use thiserror::Error;

use crate::ffi::{CactusFfiError, CactusLib, CACTUS_SPEECH, CACTUS_TEXT};
use crate::reflex::{ReflexLibrary, ReflexMatch};

#[derive(Debug, Error)]
pub enum CactusError {
    #[error("cactus FFI error: {0}")]
    Ffi(#[from] CactusFfiError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("model not loaded: {0}")]
    NotLoaded(&'static str),
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhistleTranscript {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub ttft_ms: f64,
    #[serde(default)]
    pub decode_tps: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhistleStreamChunk {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub pending: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub pass_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct NeedleCall {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
struct NeedleRawResponse {
    #[serde(default)]
    function_calls: Vec<NeedleCall>,
    #[serde(default)]
    confidence: Option<f32>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    prefill_tps: Option<f64>,
    #[serde(default)]
    decode_tps: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct NeedleRouteResult {
    pub actions: Vec<Action>,
    pub confidence: f32,
    pub escalated: bool,
    pub rationale: String,
    pub route_ms: f64,
    pub init_ms: f64,
}

/// Owns the loaded `libcactus` dynamic library, loaded models (`whistle.cact`, `needle3.cact`),
/// cached Needle tool-schema state, and Tier 0 speech-embedding `ReflexLibrary`.
pub struct CactusEngine {
    lib: CactusLib,
    whistle_loaded: bool,
    needle_loaded: bool,
    out_buf: Vec<u8>,
    last_schema_hash: Option<u64>,
    last_label_map: HashMap<String, u32>,
    last_snapshot_id: u64,
    reflex_path: PathBuf,
    pub reflexes: ReflexLibrary,
}

impl CactusEngine {
    /// Discover and load `libcactus.dll` (or platform equivalent), `needle3.cact`, and `whistle.cact`.
    pub fn load_from_dir(dir: &Path, threads: i32) -> Result<Self, CactusError> {
        let lib_path = resolve_library_path(dir);
        let lib = CactusLib::open(&lib_path)?;
        lib.set_threads(threads);

        let mut needle_loaded = false;
        let mut whistle_loaded = false;

        let needle_path = dir.join("needle3.cact");
        if needle_path.is_file() {
            let bytes = std::fs::read(&needle_path)?;
            lib.load_cact(&bytes)?;
            needle_loaded = (lib.models_mask() & CACTUS_TEXT) != 0;
        }

        let whistle_path = dir.join("whistle.cact");
        if whistle_path.is_file() {
            let bytes = std::fs::read(&whistle_path)?;
            lib.load_cact(&bytes)?;
            whistle_loaded = (lib.models_mask() & CACTUS_SPEECH) != 0;
        }

        let reflex_path = dir.join("reflexes.json");
        let reflexes = ReflexLibrary::load(&reflex_path);

        tracing::info!(
            dir = %dir.display(),
            threads,
            needle_loaded,
            whistle_loaded,
            enrolled_reflexes = reflexes.templates.len(),
            "Cactus 4 CPU inference engine initialized"
        );

        Ok(Self {
            lib,
            whistle_loaded,
            needle_loaded,
            out_buf: vec![0u8; 1 << 17], // 128 KB reusable output buffer
            last_schema_hash: None,
            last_label_map: HashMap::new(),
            last_snapshot_id: 0,
            reflex_path,
            reflexes,
        })
    }

    pub fn whistle_loaded(&self) -> bool {
        self.whistle_loaded
    }

    pub fn needle_loaded(&self) -> bool {
        self.needle_loaded
    }

    /// Transcribe 16 kHz mono float32 PCM using Whistle with optional dynamic `#N` UI keyword biasing.
    pub fn transcribe(
        &mut self,
        pcm_16k: &[f32],
        language: Option<&str>,
        keywords: &[String],
        word_timestamps: bool,
    ) -> Result<WhistleTranscript, CactusError> {
        if !self.whistle_loaded {
            return Err(CactusError::NotLoaded("whistle.cact"));
        }
        let kw_joined = if keywords.is_empty() {
            None
        } else {
            Some(keywords.join("\n"))
        };
        let raw = self.lib.transcribe(
            pcm_16k,
            language,
            kw_joined.as_deref(),
            word_timestamps,
            &mut self.out_buf,
        )?;
        let parsed: WhistleTranscript = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    /// Process one streaming chunk via Whistle.
    pub fn stream_process(
        &mut self,
        pcm_16k: &[f32],
        language: Option<&str>,
        keywords: &[String],
    ) -> Result<WhistleStreamChunk, CactusError> {
        if !self.whistle_loaded {
            return Err(CactusError::NotLoaded("whistle.cact"));
        }
        let kw_joined = if keywords.is_empty() {
            None
        } else {
            Some(keywords.join("\n"))
        };
        let raw = self.lib.stream_transcribe_process(
            pcm_16k,
            language,
            kw_joined.as_deref(),
            &mut self.out_buf,
        )?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn stream_stop(&mut self) -> Result<WhistleStreamChunk, CactusError> {
        if !self.whistle_loaded {
            return Err(CactusError::NotLoaded("whistle.cact"));
        }
        let raw = self.lib.stream_transcribe_stop(&mut self.out_buf)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Match a short 16 kHz utterance against enrolled `80 ms` Whistle speech embeddings (Tier 0).
    pub fn match_speech_reflex(
        &self,
        pcm_16k: &[f32],
        threshold: f32,
    ) -> Result<Option<ReflexMatch>, CactusError> {
        if !self.whistle_loaded || self.reflexes.templates.is_empty() {
            return Ok(None);
        }
        let flat = self.lib.embed_audio(pcm_16k)?;
        Ok(self.reflexes.match_utterance(&flat, threshold))
    }

    /// Enroll one spoken reflex utterance directly into `ReflexLibrary` and persist to disk.
    pub fn enroll_speech_reflex(
        &mut self,
        command: String,
        pcm_16k: &[f32],
    ) -> Result<(usize, usize), CactusError> {
        if !self.whistle_loaded {
            return Err(CactusError::NotLoaded("whistle.cact"));
        }
        let flat = self.lib.embed_audio(pcm_16k)?;
        let frames = self.reflexes.enroll(command, &flat);
        self.reflexes.save(&self.reflex_path)?;
        Ok((frames, self.reflexes.templates.len()))
    }

    /// Pre-warm or update Needle 3's compiled byte-level tool grammar for the active `UiSnapshot`.
    /// Cached by schema hash so unchanged windows incur 0 ms re-init overhead.
    pub fn prepare_dom_schema(&mut self, snap: Option<&UiSnapshot>) -> Result<f64, CactusError> {
        if !self.needle_loaded {
            return Err(CactusError::NotLoaded("needle3.cact"));
        }

        let (sys_prompt, tools_json, label_map, schema_hash, snap_id) = build_needle_schema(snap);
        self.last_snapshot_id = snap_id;

        if self.last_schema_hash == Some(schema_hash) {
            self.last_label_map = label_map;
            return Ok(0.0);
        }

        let t0 = Instant::now();
        self.lib.init(&sys_prompt, &tools_json, None)?;
        let init_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        self.last_schema_hash = Some(schema_hash);
        self.last_label_map = label_map;
        Ok(init_ms)
    }

    /// Route an utterance through Needle 3 (Tier 1) into canonical Event Horizon `Action`s.
    pub fn route_with_needle(
        &mut self,
        utterance: &str,
        snap: Option<&UiSnapshot>,
        feel: &FeelConfig,
    ) -> Result<NeedleRouteResult, CactusError> {
        let init_ms = self.prepare_dom_schema(snap)?;
        let t0 = Instant::now();

        self.lib.reset();
        let raw = self.lib.complete_text(utterance, 128, &mut self.out_buf)?;
        let route_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        let parsed: NeedleRawResponse = serde_json::from_str(&raw)?;
        let confidence = parsed.confidence.unwrap_or(0.0);
        let mut actions = Vec::new();

        for call in &parsed.function_calls {
            if let Some(act) = map_needle_call(
                call,
                self.last_snapshot_id,
                &self.last_label_map,
                feel,
            ) {
                actions.push(act);
            }
        }

        let explicitly_escalated = actions
            .iter()
            .any(|a| matches!(a, Action::Escalate { .. }));
        let low_confidence = confidence > 0.0 && confidence < feel.t1_confidence_threshold;

        // Guard against Needle guessing an unrelated UI label when the true target is off-DOM/visual:
        // if Needle chose `press_element`/`set_value` with moderate confidence (< 0.74) AND zero lexical
        // overlap between utterance words and the target label, escalate to Tier 2 vision instead of misclicking!
        let ungrounded_guess = if confidence > 0.0 && confidence < 0.74 {
            parsed.function_calls.iter().any(|call| {
                if matches!(call.name.as_str(), "press_element" | "set_value") {
                    call.arguments
                        .get("target")
                        .and_then(|v| v.as_str())
                        .map(|lbl| !has_lexical_overlap(utterance, lbl))
                        .unwrap_or(false)
                } else {
                    false
                }
            })
        } else {
            false
        };

        let escalated =
            actions.is_empty() || explicitly_escalated || low_confidence || ungrounded_guess;

        if escalated {
            let reason = if let Some(Action::Escalate { reason, .. }) = actions
                .iter()
                .find(|a| matches!(a, Action::Escalate { .. }))
            {
                reason.clone()
            } else if ungrounded_guess {
                format!(
                    "Needle target ungrounded at conf={confidence:.2}; escalating to Tier 2 vision"
                )
            } else if low_confidence {
                format!(
                    "Needle low confidence ({confidence:.2} < {:.2}); escalating to Tier 2",
                    feel.t1_confidence_threshold
                )
            } else {
                parsed
                    .reasoning
                    .unwrap_or_else(|| "Needle declined to act (ambiguous or multi-step)".into())
            };
            let esc_actions = vec![Action::Escalate {
                target_tier: 2,
                reason: reason.clone(),
                candidates: vec![],
            }];
            return Ok(NeedleRouteResult {
                actions: esc_actions,
                confidence,
                escalated: true,
                rationale: reason,
                route_ms,
                init_ms,
            });
        }

        let rationale = format!(
            "needle3 ({:.0} prefill / {:.0} decode tok/s, init {:.1}ms)",
            parsed.prefill_tps.unwrap_or(0.0),
            parsed.decode_tps.unwrap_or(0.0),
            init_ms
        );

        Ok(NeedleRouteResult {
            actions,
            confidence,
            escalated: false,
            rationale,
            route_ms,
            init_ms,
        })
    }
}

fn resolve_library_path(dir: &Path) -> PathBuf {
    if let Ok(env_path) = std::env::var("CACTUS_LIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return p;
        }
    }
    #[cfg(windows)]
    let fname = "libcactus.dll";
    #[cfg(target_os = "macos")]
    let fname = "libcactus.dylib";
    #[cfg(all(unix, not(target_os = "macos")))]
    let fname = "libcactus.so";

    dir.join(fname)
}

fn build_needle_schema(
    snap: Option<&UiSnapshot>,
) -> (String, String, HashMap<String, u32>, u64, u64) {
    let mut press_labels: Vec<String> = Vec::new();
    let mut input_labels: Vec<String> = Vec::new();
    let mut label_map: HashMap<String, u32> = HashMap::new();
    let mut seen_counts: HashMap<String, usize> = HashMap::new();

    let (app_desc, snap_id) = if let Some(s) = snap {
        for el in s.elements.iter().filter(|e| !e.name.trim().is_empty()).take(64) {
            let base = el.name.trim();
            let count = seen_counts.entry(base.to_string()).or_insert(0);
            *count += 1;
            let unique = if *count == 1 {
                base.to_string()
            } else {
                format!("{base} (#{})", el.id)
            };
            label_map.insert(unique.clone(), el.id);

            let is_input = el.role == "textbox" || el.actions.iter().any(|a| a == "set_value");
            if is_input {
                input_labels.push(unique.clone());
            }
            press_labels.push(unique);
        }
        (
            format!("Desktop voice-to-action router for {} ({}).", s.window.app, s.window.title),
            s.snapshot_id,
        )
    } else {
        ("Desktop voice-to-action router.".to_string(), 0)
    };

    let mut tools = Vec::new();

    if !press_labels.is_empty() {
        tools.push(json!({
            "name": "press_element",
            "description": "Click, press, toggle, or open a visible UI button, tab, link, or menu item by its label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": press_labels,
                        "description": "Exact visible UI control label."
                    }
                },
                "required": ["target"]
            }
        }));
    }

    if !input_labels.is_empty() {
        tools.push(json!({
            "name": "set_value",
            "description": "Type or enter text into a visible text input or search field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": input_labels,
                        "description": "Exact visible text box label."
                    },
                    "text": {
                        "type": "string",
                        "description": "Text to enter into the input box."
                    },
                    "submit": {
                        "type": "boolean",
                        "description": "Whether to press Enter after typing."
                    }
                },
                "required": ["target", "text"]
            }
        }));
    }

    tools.push(json!({
        "name": "scroll",
        "description": "Scroll the current view up, down, left, or right.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right"]
                },
                "lines": {
                    "type": "integer",
                    "description": "Number of scroll steps (optional)."
                }
            },
            "required": ["direction"]
        }
    }));

    tools.push(json!({
        "name": "nudge_pointer",
        "description": "Nudge the mouse cursor slightly left, right, up, or down.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right"]
                },
                "steps": {
                    "type": "integer",
                    "description": "Number of nudge steps (default 1)."
                }
            },
            "required": ["direction"]
        }
    }));

    tools.push(json!({
        "name": "key_chord",
        "description": "Press a common keyboard shortcut (enter, escape, tab, backspace, delete, copy, paste, select_all, undo, redo, save, find, next_tab, prev_tab, close_tab, new_tab, back, forward, refresh).",
        "parameters": {
            "type": "object",
            "properties": {
                "shortcut": {
                    "type": "string",
                    "enum": [
                        "enter", "escape", "tab", "backspace", "delete",
                        "copy", "paste", "select_all", "undo", "redo", "save", "find",
                        "next_tab", "prev_tab", "close_tab", "new_tab", "back", "forward", "refresh"
                    ]
                }
            },
            "required": ["shortcut"]
        }
    }));

    tools.push(json!({
        "name": "type_text",
        "description": "Type literal text into the currently focused element.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": { "type": "string" }
            },
            "required": ["text"]
        }
    }));

    let tools_json = serde_json::to_string(&tools).unwrap_or_else(|_| "[]".into());
    let mut h: u64 = 0xcbf29ce484222325;
    for b in app_desc.as_bytes().iter().chain(tools_json.as_bytes()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }

    (app_desc, tools_json, label_map, h, snap_id)
}

fn map_needle_call(
    call: &NeedleCall,
    snapshot_id: u64,
    label_map: &HashMap<String, u32>,
    feel: &FeelConfig,
) -> Option<Action> {
    let args = &call.arguments;
    match call.name.as_str() {
        "press_element" => {
            let target = args.get("target")?.as_str()?;
            let element_id = *label_map.get(target)?;
            Some(Action::Press {
                snapshot_id,
                element_id,
            })
        }
        "set_value" => {
            let target = args.get("target")?.as_str()?;
            let text = args.get("text")?.as_str()?.to_string();
            let submit = args.get("submit").and_then(|v| v.as_bool()).unwrap_or(false);
            let element_id = *label_map.get(target)?;
            Some(Action::SetValue {
                snapshot_id,
                element_id,
                text,
                submit,
            })
        }
        "scroll" => {
            let dir = args.get("direction")?.as_str()?;
            let n = args
                .get("lines")
                .and_then(|v| v.as_i64())
                .unwrap_or(feel.scroll_step_lines as i64)
                .clamp(1, 30) as i32;
            let (dx, dy) = match dir {
                "down" => (0, n),
                "up" => (0, -n),
                "right" => (n, 0),
                "left" => (-n, 0),
                _ => return None,
            };
            Some(Action::Scroll {
                dx,
                dy,
                unit: ScrollUnit::Line,
                at: None,
                modifiers: vec![],
            })
        }
        "nudge_pointer" => {
            let dir = args.get("direction")?.as_str()?;
            let steps = args
                .get("steps")
                .and_then(|v| v.as_i64())
                .unwrap_or(1)
                .clamp(1, 20) as i32;
            let px = feel.nudge_step_px.max(8) * steps;
            let (dx, dy) = match dir {
                "left" => (-px, 0),
                "right" => (px, 0),
                "up" => (0, -px),
                "down" => (0, px),
                _ => return None,
            };
            Some(Action::PointerMoveRel { dx, dy })
        }
        "key_chord" => {
            let sc = args.get("shortcut")?.as_str()?;
            let keys: Vec<String> = match sc {
                "enter" => vec!["enter".into()],
                "escape" => vec!["escape".into()],
                "tab" => vec!["tab".into()],
                "space" => vec!["space".into()],
                "backspace" => vec!["backspace".into()],
                "delete" => vec!["delete".into()],
                "copy" => vec!["ctrl".into(), "c".into()],
                "paste" => vec!["ctrl".into(), "v".into()],
                "cut" => vec!["ctrl".into(), "x".into()],
                "select_all" => vec!["ctrl".into(), "a".into()],
                "undo" => vec!["ctrl".into(), "z".into()],
                "redo" => vec!["ctrl".into(), "y".into()],
                "save" => vec!["ctrl".into(), "s".into()],
                "find" => vec!["ctrl".into(), "f".into()],
                "next_tab" => vec!["ctrl".into(), "tab".into()],
                "prev_tab" => vec!["ctrl".into(), "shift".into(), "tab".into()],
                "close_tab" => vec!["ctrl".into(), "w".into()],
                "new_tab" => vec!["ctrl".into(), "t".into()],
                "back" => vec!["alt".into(), "left".into()],
                "forward" => vec!["alt".into(), "right".into()],
                "refresh" => vec!["ctrl".into(), "r".into()],
                "address_bar" => vec!["ctrl".into(), "l".into()],
                "page_up" => vec!["pageup".into()],
                "page_down" => vec!["pagedown".into()],
                "close_window" => vec!["alt".into(), "f4".into()],
                "minimize" => vec!["win".into(), "down".into()],
                "maximize" => vec!["win".into(), "up".into()],
                _ => return None,
            };
            Some(Action::KeyChord { keys })
        }
        "type_text" => {
            let text = args.get("text")?.as_str()?.to_string();
            if text.is_empty() {
                return None;
            }
            Some(Action::TypeText { text })
        }
        "escalate_complex" => {
            let reason = args
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("Needle requested visual/multi-step Tier 2 escalation")
                .to_string();
            Some(Action::Escalate {
                target_tier: 2,
                reason,
                candidates: vec![],
            })
        }
        _ => None,
    }
}

fn has_lexical_overlap(utterance: &str, label: &str) -> bool {
    let tokenize = |s: &str| -> Vec<String> {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    ' '
                }
            })
            .collect::<String>()
            .split_whitespace()
            .filter(|w| w.len() >= 3)
            .map(|w| w.to_string())
            .collect()
    };
    let u_words = tokenize(utterance);
    let l_words = tokenize(label);
    u_words.iter().any(|u| {
        l_words.iter().any(|l| {
            u == l || (u.len() >= 4 && l.starts_with(u.as_str())) || (l.len() >= 4 && u.starts_with(l.as_str()))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eh_core::{Rect, UiElement, WindowInfo};

    #[test]
    fn real_cactus_engine_routes_and_escalates_if_weights_present() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("models")
            .join("cactus");
        if !dir.join("libcactus.dll").is_file() || !dir.join("needle3.cact").is_file() {
            return;
        }
        let mut engine = CactusEngine::load_from_dir(&dir, 4).expect("load cactus");
        assert!(engine.needle_loaded());
        assert!(engine.whistle_loaded());

        let snap = UiSnapshot {
            snapshot_id: 7,
            window: WindowInfo {
                id: "win:1".into(),
                pid: 1,
                app: "Code".into(),
                title: "VS Code".into(),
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
                    name: "Search".into(),
                    bounds: Rect { x: 60, y: 80, w: 220, h: 28 },
                    actions: vec!["set_value".into()],
                    focused: true,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 3,
                    role: "button".into(),
                    name: "Settings".into(),
                    bounds: Rect { x: 0, y: 980, w: 48, h: 48 },
                    actions: vec!["press".into()],
                    focused: false,
                    enabled: true,
                    sensitive: false,
                },
            ],
            truncated: false,
            dom_opaque: false,
            hash: "test".into(),
            elapsed_ms: 1.0,
        };

        let feel = FeelConfig::default();
        let res = engine
            .route_with_needle("open settings", Some(&snap), &feel)
            .expect("route");
        assert!(
            !res.escalated,
            "expected direct press_element, got conf={} rationale='{}' actions={:?}",
            res.confidence, res.rationale, res.actions
        );
        assert_eq!(
            res.actions[0],
            Action::Press {
                snapshot_id: 7,
                element_id: 3
            }
        );

        let esc = engine
            .route_with_needle("summarize this entire repo and email my boss", Some(&snap), &feel)
            .expect("escalate");
        assert!(esc.escalated);

        // Verify incremental Whistle streaming transcription + stop/reset don't fail
        if engine.whistle_loaded() {
            let silence = vec![0.0f32; 3840];
            let chunk = engine
                .stream_process(&silence, Some("en"), &[])
                .expect("stream_process");
            let _ = chunk.text;
            let _ = engine.stream_stop().expect("stream_stop");
        }
    }
}
