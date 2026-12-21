//! Grammar-constrained JSON schema, prompt builder, and strict canonical `Action` parser
//! for Tier 2 local intelligence (Ternary Bonsai 2.5 27B).

use eh_core::{Action, MouseButton, ScrollUnit, UiSnapshot, WindowOp};
use eh_proto::validate_action;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::som::PreparedVisionImage;
use crate::{LlmActionRequest, LlmError};

/// Maximum micro-plan steps accepted from a single Tier 2 inference pass (matches spec `MAX_BATCH = 5`).
pub const MAX_BATCH: usize = 5;

/// Strict OpenAI/llama.cpp `json_schema` response format for deterministic action decoding.
/// Kept flat (enum discriminator + optional typed fields) so llama.cpp GBNF compilation is < 1 ms
/// and stays maximally compatible with MTP speculative decoding.
pub fn tier2_response_format() -> Value {
    let action_props = json!({
        "kind": {
            "type": "string",
            "enum": [
                "press",
                "set_value",
                "pointer_click",
                "pointer_move",
                "pointer_move_rel",
                "pointer_drag",
                "scroll",
                "key_chord",
                "key_hold",
                "type_text",
                "window_control",
                "launch_app",
                "wait"
            ]
        },
        "elementId": { "type": "integer", "minimum": 1 },
        "text": { "type": "string" },
        "submit": { "type": "boolean" },
        "op": { "type": "string", "enum": ["focus", "minimize", "maximize", "restore", "close"] },
        "target": { "type": "string" },
        "query": { "type": "string" },
        "fromX": { "type": "integer" },
        "fromY": { "type": "integer" },
        "toX": { "type": "integer" },
        "toY": { "type": "integer" },
        "durationMs": { "type": "integer", "minimum": 30, "maximum": 10000 },
        "holdMs": { "type": "integer", "minimum": 20, "maximum": 10000 },
        "modifiers": {
            "type": "array",
            "items": { "type": "string" },
            "maxItems": 4
        },
        "x": { "type": "integer" },
        "y": { "type": "integer" },
        "button": { "type": "string", "enum": ["left", "right", "middle"] },
        "count": { "type": "integer", "minimum": 1, "maximum": 3 },
        "dx": { "type": "integer" },
        "dy": { "type": "integer" },
        "keys": {
            "type": "array",
            "items": { "type": "string" },
            "minItems": 1,
            "maxItems": 6
        },
        "ms": { "type": "integer", "minimum": 10, "maximum": 10000 }
    });

    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "eh_tier2_plan",
            "strict": true,
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["decision", "confidence", "rationale", "actions"],
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["actions", "ask_user", "complete", "escalate"]
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0
                    },
                    "rationale": {
                        "type": "string"
                    },
                    "actions": {
                        "type": "array",
                        "maxItems": 5,
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["kind"],
                            "properties": action_props
                        }
                    },
                    "question": { "type": "string" },
                    "options": {
                        "type": "array",
                        "items": { "type": "string" },
                        "maxItems": 5
                    },
                    "summary": { "type": "string" },
                    "escalateReason": { "type": "string" }
                }
            }
        }
    })
}

/// Static Tier 2 system prompt kept bit-identical between startup KV warmup and live turns
/// so `llama-server` (`cache_prompt: true`, `id_slot: 0`) always hits 100% GPU KV prefix cache.
pub const TIER2_SYSTEM_PROMPT: &str = concat!(
    "You are Event Horizon Tier 2 desktop controller. Reply with ONE minified single-line JSON object ONLY (no newlines, markdown, or unused keys; rationale <=3 words).\n",
    "Example: {\"decision\":\"actions\",\"confidence\":0.95,\"rationale\":\"slide left\",\"actions\":[{\"kind\":\"key_chord\",\"keys\":[\"left\"]}]}\n",
    "Decisions: \"actions\"|\"need_vision\"|\"complete\"|\"ask_user\"|\"escalate\".\n",
    "Action kinds: press(elementId) | set_value(elementId,text,submit) | pointer_click(x,y,button,count) | pointer_move(x,y) | pointer_drag(fromX,fromY,toX,toY,button,durationMs) | scroll(dx,dy,modifiers?) | key_chord(keys) | key_hold(keys,holdMs) | type_text(text) | window_control(op,target?) | launch_app(query) | wait(ms).\n",
    "Rules:\n",
    "1. To open/start ANY app not in OPEN WINDOWS, call launch_app(query=\"Paint\"/app) — NEVER type into Start Menu! If the goal targets an app in OPEN WINDOWS that is NOT active WINDOW, call window_control(op=\"focus\",target=app) ONCE. Prefer press/set_value with #N when listed; never invent IDs.\n",
    "2. If NO screenshot is attached and you must see visuals (game board like 2048, canvas, image, video, missing target), return {\"decision\":\"need_vision\",\"confidence\":1.0,\"rationale\":\"need screenshot\",\"actions\":[]}.\n",
    "3. With a screenshot, use pointer_click (0..1000 norm coords in clean mode) or key_chord (e.g. [\"left\"],[\"down\"],[\"right\"],[\"up\"]).\n",
    "4. Emit 1-3 steps (1 smart move/turn for turn-based games like 2048). NEVER repeat any action listed under BLOCKED.\n",
    "5. Obey CONSTRAINTS and never undo RECENT USER STEERING. Use decision=\"complete\" ONLY when the goal is ALREADY done (or game over)."
);

/// Engine-specific serialization options for `/v1/chat/completions` so `eh-llama` works seamlessly
/// across `llama-server`, SGLang (e.g. `Nanbeige4.3-3B-FP8`), vLLM, Ollama, and LM Studio.
#[derive(Debug, Clone)]
pub struct ChatPayloadOptions<'a> {
    pub model: Option<&'a str>,
    pub is_llama_cpp: bool,
    pub use_json_mode: bool,
    pub reasoning_budget: i32,
    pub max_tokens: u32,
}

/// Tiny 1-token warmup request sent right after a local server boots to pre-fill the static
/// `TIER2_SYSTEM_PROMPT` into KV cache and warm CUDA graphs before TTFA.
pub fn build_warmup_request_body(reasoning_budget: i32) -> Value {
    build_warmup_request_body_with_opts(None, true, reasoning_budget)
}

pub fn build_warmup_request_body_with_opts(
    model: Option<&str>,
    is_llama_cpp: bool,
    reasoning_budget: i32,
) -> Value {
    let enable_thinking = reasoning_budget != 0;
    let mut obj = serde_json::Map::new();
    if let Some(m) = model {
        if !m.trim().is_empty() {
            obj.insert("model".into(), json!(m));
        }
    }
    obj.insert(
        "messages".into(),
        json!([
            { "role": "system", "content": TIER2_SYSTEM_PROMPT },
            { "role": "user", "content": "GOAL: warmup\nJSON:" }
        ]),
    );
    obj.insert("stream".into(), json!(true));
    obj.insert("temperature".into(), json!(0.0));
    obj.insert("max_tokens".into(), json!(1));
    obj.insert(
        "chat_template_kwargs".into(),
        json!({ "enable_thinking": enable_thinking }),
    );
    if is_llama_cpp {
        obj.insert("cache_prompt".into(), json!(true));
        obj.insert("id_slot".into(), json!(0));
        obj.insert("response_format".into(), json!({ "type": "json_object" }));
    }
    Value::Object(obj)
}

/// Build the OpenAI-compatible `/v1/chat/completions` JSON request body (llama-server defaults).
pub fn build_chat_request_body(
    req: &LlmActionRequest,
    vision: Option<&PreparedVisionImage>,
    reasoning_budget: i32,
    max_tokens: u32,
) -> Value {
    build_chat_request_body_with_opts(
        req,
        vision,
        &ChatPayloadOptions {
            model: None,
            is_llama_cpp: true,
            use_json_mode: true,
            reasoning_budget,
            max_tokens,
        },
    )
}

/// Build a portable `/v1/chat/completions` request body tailored to either `llama-server`
/// or standard OpenAI-compatible servers (SGLang / vLLM / Ollama / LM Studio).
pub fn build_chat_request_body_with_opts(
    req: &LlmActionRequest,
    vision: Option<&PreparedVisionImage>,
    opts: &ChatPayloadOptions<'_>,
) -> Value {
    let (static_prefix, dynamic_tail) = format_user_context_parts(req, vision);

    // Put static GOAL/WINDOW/UI prefix BEFORE the image so the dynamic per-step tail
    // stays tiny after the image and repeated-screen retries skip ViT re-encoding!
    let user_content = if let Some(img) = vision {
        json!([
            {
                "type": "text",
                "text": static_prefix
            },
            {
                "type": "image_url",
                "image_url": { "url": img.data_uri }
            },
            {
                "type": "text",
                "text": dynamic_tail
            }
        ])
    } else {
        json!(format!("{static_prefix}{dynamic_tail}"))
    };

    let enable_thinking = opts.reasoning_budget != 0;
    let (temp, top_p, presence_penalty) = if enable_thinking {
        (0.7, 0.95, 0.0)
    } else if req.retry_temp_bump >= 2 {
        (0.75, 0.92, 0.0)
    } else if !req.failed_actions.is_empty() || req.retry_temp_bump == 1 {
        (0.55, 0.90, 0.0)
    } else {
        (0.2, 0.80, 0.0)
    };

    let mut obj = serde_json::Map::new();
    if let Some(m) = opts.model {
        if !m.trim().is_empty() {
            obj.insert("model".into(), json!(m));
        }
    }
    obj.insert(
        "messages".into(),
        json!([
            { "role": "system", "content": TIER2_SYSTEM_PROMPT },
            { "role": "user", "content": user_content }
        ]),
    );
    obj.insert("stream".into(), json!(true));
    obj.insert("stream_options".into(), json!({ "include_usage": true }));
    obj.insert("temperature".into(), json!(temp));
    obj.insert("top_p".into(), json!(top_p));
    obj.insert("presence_penalty".into(), json!(presence_penalty));
    obj.insert("max_tokens".into(), json!(opts.max_tokens.max(128)));
    obj.insert(
        "chat_template_kwargs".into(),
        json!({ "enable_thinking": enable_thinking }),
    );
    if opts.is_llama_cpp {
        obj.insert("cache_prompt".into(), json!(true));
        obj.insert("id_slot".into(), json!(0));
        obj.insert("top_k".into(), json!(20));
        obj.insert("min_p".into(), json!(0.0));
    }
    if opts.use_json_mode {
        obj.insert("response_format".into(), json!({ "type": "json_object" }));
    }
    Value::Object(obj)
}

fn format_user_context_parts(
    req: &LlmActionRequest,
    vision: Option<&PreparedVisionImage>,
) -> (String, String) {
    let mut prefix = String::with_capacity(1024);

    // 1. Static / goal prefix FIRST
    prefix.push_str("GOAL: ");
    prefix.push_str(req.goal.trim());
    prefix.push('\n');

    // Separate static user constraints (kept in KV-cached prefix) from dynamic per-turn hints
    // like `OPEN WINDOWS:` / `[VIS ...]` (placed in tail so KV prefix cache hits ~90% every turn!).
    let mut static_constraints = Vec::new();
    let mut dynamic_hints = Vec::new();
    for c in &req.constraints {
        if c.starts_with("OPEN WINDOWS:") || c.starts_with("[VIS ") {
            dynamic_hints.push(c.as_str());
        } else {
            static_constraints.push(c.as_str());
        }
    }

    if !static_constraints.is_empty() {
        prefix.push_str("CONSTRAINTS:\n");
        for c in static_constraints {
            prefix.push_str("- ");
            prefix.push_str(c);
            prefix.push('\n');
        }
    }

    // 2. Compact active window + goal-prioritized UI elements (only include pixel bounds in SetOfMark mode;
    // cap noisy browser chrome to 20 nodes on opaque Clean-vision windows to keep prefill fast!)
    let is_clean_vision = matches!(
        vision.map(|v| v.style),
        Some(crate::som::VisionImageStyle::Clean)
    );
    let include_bounds = matches!(
        vision.map(|v| v.style),
        Some(crate::som::VisionImageStyle::SetOfMark)
    );
    if let Some(snap) = &req.snapshot {
        prefix.push_str(&format!(
            "WINDOW: app='{}' title='{}' opaque={}\n",
            snap.window.app,
            snap.window.title.chars().take(60).collect::<String>(),
            snap.dom_opaque
        ));
        if snap.elements.is_empty() {
            prefix.push_str("UI: (none)\n");
        } else {
            let max_ui = if is_clean_vision && snap.dom_opaque {
                20
            } else {
                80
            };
            let selected = select_priority_elements(snap, &req.goal, req.utterance.as_deref(), max_ui);
            prefix.push_str("UI:\n");
            for el in selected {
                let mut flags = Vec::new();
                if el.focused {
                    flags.push("focused");
                }
                if !el.enabled {
                    flags.push("disabled");
                }
                if el.sensitive {
                    flags.push("SENSITIVE");
                }
                let flag_str = if flags.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", flags.join(","))
                };
                let label: String = if el.sensitive {
                    "<SENSITIVE>".to_string()
                } else {
                    el.name.chars().take(44).collect()
                };
                if include_bounds {
                    prefix.push_str(&format!(
                        "#{} {} '{}' ({},{} {}x{}){}\n",
                        el.id, el.role, label, el.bounds.x, el.bounds.y, el.bounds.w, el.bounds.h, flag_str
                    ));
                } else {
                    prefix.push_str(&format!("#{} {} '{}'{}", el.id, el.role, label, flag_str));
                    prefix.push('\n');
                }
            }
        }
    } else {
        prefix.push_str("WINDOW: (no DOM)\n");
    }

    // 3. Tiny dynamic tail AFTER the image (keeps SYSTEM + GOAL + WINDOW + UI + IMAGE KV-cached!)
    let mut tail = String::with_capacity(512);
    for hint in dynamic_hints {
        tail.push_str(hint);
        tail.push('\n');
    }
    if let Some(img) = vision {
        if img.style == crate::som::VisionImageStyle::SetOfMark {
            tail.push_str(&format!(
                "VISION: som {}x{}px. pointer_click uses 0..{} by 0..{}.\n",
                img.encoded_w, img.encoded_h, img.encoded_w, img.encoded_h
            ));
        } else {
            tail.push_str("VISION: clean (pointer_click uses 0..1000 norm coords).\n");
        }
    }

    if !req.history.is_empty() {
        let hist_limit = if vision.is_some() { 4 } else { 6 };
        tail.push_str("RECENT:\n");
        for h in req.history.iter().rev().take(hist_limit).rev() {
            tail.push_str("- ");
            tail.push_str(&h.chars().take(120).collect::<String>());
            tail.push('\n');
        }
    }

    if !req.failed_actions.is_empty() {
        tail.push_str("BLOCKED ON THIS UNCHANGED SCREEN (0% change — FORBIDDEN TO REPEAT):\n");
        for f in &req.failed_actions {
            tail.push_str("- ");
            tail.push_str(f);
            tail.push('\n');
        }
        if req.failed_actions.len() >= 4 {
            tail.push_str("4+ actions had zero effect here: click inside the viewport/board to ensure focus, try another control, or return decision=complete if finished/game over.\n");
        } else {
            tail.push_str("You MUST pick a DIFFERENT action not listed in BLOCKED.\n");
        }
    }

    if let Some(utt) = &req.utterance {
        if !utt.trim().is_empty() && utt.trim() != req.goal.trim() {
            tail.push_str("STEER: ");
            tail.push_str(utt.trim());
            tail.push('\n');
        }
    }

    tail.push_str("JSON:");
    (prefix, tail)
}

/// Select up to `max_ui` elements while guaranteeing that any element whose name matches keywords
/// from `goal`/`utterance` (e.g. File Explorer's `Desktop` treeitem at #87!) is ALWAYS included.
fn select_priority_elements<'a>(
    snap: &'a UiSnapshot,
    goal: &str,
    utterance: Option<&str>,
    max_ui: usize,
) -> Vec<&'a eh_core::UiElement> {
    if snap.elements.len() <= max_ui {
        return snap.elements.iter().collect();
    }
    let mut keywords: Vec<String> = Vec::new();
    for src in [Some(goal), utterance].into_iter().flatten() {
        for raw in src.split(|c: char| !c.is_ascii_alphanumeric()) {
            let w = raw.to_ascii_lowercase();
            if w.len() >= 3
                && !matches!(
                    w.as_str(),
                    "the" | "and" | "for" | "with" | "from" | "into" | "onto" | "click" | "open"
                        | "press" | "please" | "button" | "window"
                )
                && !keywords.contains(&w)
            {
                keywords.push(w);
            }
        }
    }

    let mut chosen: Vec<&eh_core::UiElement> = Vec::with_capacity(max_ui);
    let mut picked_ids: Vec<u32> = Vec::with_capacity(max_ui);

    // 1. Goal-keyword matches first (across ALL 200 DOM nodes!)
    if !keywords.is_empty() {
        for el in &snap.elements {
            if chosen.len() >= max_ui {
                break;
            }
            if el.sensitive {
                continue;
            }
            let lc = el.name.to_ascii_lowercase();
            if !lc.is_empty() && keywords.iter().any(|kw| lc.contains(kw.as_str())) {
                chosen.push(el);
                picked_ids.push(el.id);
            }
        }
    }

    // 2. Focused element(s) next
    for el in &snap.elements {
        if chosen.len() >= max_ui {
            break;
        }
        if el.focused && !picked_ids.contains(&el.id) {
            chosen.push(el);
            picked_ids.push(el.id);
        }
    }

    // 3. Fill remaining budget in natural DOM order (prioritizing named controls)
    for el in &snap.elements {
        if chosen.len() >= max_ui {
            break;
        }
        if !el.name.trim().is_empty() && !picked_ids.contains(&el.id) {
            chosen.push(el);
            picked_ids.push(el.id);
        }
    }
    for el in &snap.elements {
        if chosen.len() >= max_ui {
            break;
        }
        if !picked_ids.contains(&el.id) {
            chosen.push(el);
            picked_ids.push(el.id);
        }
    }

    // Sort by original `#id` so DOM numbering stays stable across turns for GPU KV cache reuse!
    chosen.sort_by_key(|e| e.id);
    chosen
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTier2Output {
    decision: String,
    #[serde(default = "default_conf")]
    confidence: f32,
    #[serde(default)]
    rationale: String,
    #[serde(default)]
    actions: Vec<RawTier2Action>,
    #[serde(default)]
    question: Option<String>,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    escalate_reason: Option<String>,
}

fn default_conf() -> f32 {
    0.75
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTier2Action {
    kind: String,
    #[serde(default, deserialize_with = "de_opt_u32")]
    element_id: Option<u32>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    submit: Option<bool>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    x: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    y: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    from_x: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    from_y: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    to_x: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    to_y: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_u32")]
    duration_ms: Option<u32>,
    #[serde(default, deserialize_with = "de_opt_u32")]
    hold_ms: Option<u32>,
    #[serde(default)]
    modifiers: Option<Vec<String>>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default, deserialize_with = "de_opt_button")]
    button: Option<String>,
    #[serde(default, deserialize_with = "de_opt_u8")]
    count: Option<u8>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    dx: Option<i32>,
    #[serde(default, deserialize_with = "de_opt_i32")]
    dy: Option<i32>,
    #[serde(default)]
    keys: Option<Vec<String>>,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default, deserialize_with = "de_opt_u32")]
    ms: Option<u32>,
}

fn de_opt_button<'de, D>(de: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<Value>::deserialize(de)?;
    let Some(val) = opt else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s)),
        Value::Number(n) => match n.as_u64() {
            Some(0) => Ok(Some("left".into())),
            Some(1) => Ok(Some("middle".into())),
            Some(2) => Ok(Some("right".into())),
            other => Err(serde::de::Error::custom(format!(
                "invalid mouse button code {other:?}; expected left/right/middle or 0/1/2"
            ))),
        },
        other => Err(serde::de::Error::custom(format!(
            "expected button string or 0/1/2, got {other}"
        ))),
    }
}

fn de_opt_u32<'de, D>(de: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<Value>::deserialize(de)?;
    let Some(val) = opt else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok(Some(u as u32))
            } else if let Some(f) = n.as_f64() {
                Ok(Some(f.round().max(0.0) as u32))
            } else {
                Err(serde::de::Error::custom("expected integer"))
            }
        }
        Value::String(s) => {
            let clean = s.trim().trim_start_matches('#');
            clean
                .parse::<u32>()
                .map(Some)
                .map_err(|_| serde::de::Error::custom(format!("expected u32 or '#N', got '{s}'")))
        }
        other => Err(serde::de::Error::custom(format!("expected u32, got {other}"))),
    }
}

fn de_opt_i32<'de, D>(de: D) -> Result<Option<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<Value>::deserialize(de)?;
    let Some(val) = opt else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(Some(i as i32))
            } else if let Some(f) = n.as_f64() {
                Ok(Some(f.round() as i32))
            } else {
                Err(serde::de::Error::custom("expected integer"))
            }
        }
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map(|f| Some(f.round() as i32))
            .map_err(|_| serde::de::Error::custom(format!("expected i32, got '{s}'"))),
        other => Err(serde::de::Error::custom(format!("expected i32, got {other}"))),
    }
}

fn de_opt_u8<'de, D>(de: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(de_opt_u32(de)?.map(|v| v.min(255) as u8))
}

#[derive(Debug, Clone)]
pub struct ParsedTier2Plan {
    pub decision: String,
    pub confidence: f32,
    pub rationale: String,
    pub actions: Vec<Action>,
}

/// Parse & strictly validate raw model JSON into canonical `eh_core::Action` steps.
pub fn parse_tier2_output(
    raw_content: &str,
    snap: Option<&UiSnapshot>,
    vision: Option<&PreparedVisionImage>,
) -> Result<ParsedTier2Plan, LlmError> {
    let cleaned = extract_json_object(raw_content)
        .ok_or_else(|| LlmError::InvalidOutput(format!("no JSON object found in output: {raw_content:?}")))?;

    let parsed: RawTier2Output = serde_json::from_str(cleaned)
        .map_err(|e| LlmError::InvalidOutput(format!("JSON schema parse failed: {e}; raw={cleaned}")))?;

    let snap_id = snap.map(|s| s.snapshot_id).unwrap_or(0);
    let confidence = parsed.confidence.clamp(0.0, 1.0);
    let mut actions = Vec::new();
    let mut effective_decision = parsed.decision.clone();

    // Guardrail: if the model emitted concrete actions AND marked decision="complete"
    // ("this action completes the goal"), execute those actions instead of silently dropping them!
    if effective_decision == "complete" && !parsed.actions.is_empty() {
        effective_decision = "actions".into();
    }

    match effective_decision.as_str() {
        "need_vision" => {
            // Controller will immediately upgrade the session to VisionFallbackMode::Clean and re-plan!
        }
        "complete" => {
            let summary = parsed
                .summary
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    if parsed.rationale.is_empty() {
                        "Task complete.".into()
                    } else {
                        parsed.rationale.clone()
                    }
                });
            actions.push(Action::Complete { summary });
        }
        "ask_user" => {
            let question = parsed
                .question
                .filter(|q| !q.trim().is_empty())
                .unwrap_or_else(|| "Please clarify how you would like me to proceed.".into());
            actions.push(Action::AskUser {
                question,
                options: parsed.options,
            });
        }
        "escalate" => {
            let reason = parsed
                .escalate_reason
                .filter(|r| !r.trim().is_empty())
                .unwrap_or_else(|| parsed.rationale.clone());
            actions.push(Action::Escalate {
                target_tier: 3,
                reason,
                candidates: vec![],
            });
        }
        _ => {
            for raw_act in parsed.actions.into_iter().take(MAX_BATCH) {
                let act = convert_action(raw_act, snap_id, vision)?;
                validate_action(&act)
                    .map_err(|e| LlmError::InvalidOutput(format!("invalid canonical action: {e}")))?;
                actions.push(act);
            }
            if actions.is_empty() {
                actions.push(Action::Escalate {
                    target_tier: 3,
                    reason: "Tier 2 returned empty action batch".into(),
                    candidates: vec![],
                });
            }
        }
    }

    Ok(ParsedTier2Plan {
        decision: effective_decision,
        confidence,
        rationale: parsed.rationale,
        actions,
    })
}

fn convert_action(
    raw: RawTier2Action,
    snapshot_id: u64,
    vision: Option<&PreparedVisionImage>,
) -> Result<Action, LlmError> {
    match raw.kind.as_str() {
        "press" => {
            let element_id = raw
                .element_id
                .ok_or_else(|| LlmError::InvalidOutput("press missing elementId".into()))?;
            Ok(Action::Press {
                snapshot_id,
                element_id,
            })
        }
        "set_value" => {
            let element_id = raw
                .element_id
                .ok_or_else(|| LlmError::InvalidOutput("set_value missing elementId".into()))?;
            let text = raw.text.unwrap_or_default();
            Ok(Action::SetValue {
                snapshot_id,
                element_id,
                text,
                submit: raw.submit.unwrap_or(false),
            })
        }
        "pointer_click" => {
            let rx = raw
                .x
                .ok_or_else(|| LlmError::InvalidOutput("pointer_click missing x".into()))?;
            let ry = raw
                .y
                .ok_or_else(|| LlmError::InvalidOutput("pointer_click missing y".into()))?;
            let (x, y) = if let Some(img) = vision {
                if img.style == crate::som::VisionImageStyle::Clean {
                    img.map_normalized_1000_to_desktop(rx, ry)
                } else {
                    img.map_image_point_to_desktop(rx, ry)
                }
            } else {
                (rx, ry)
            };
            let button = match raw.button.as_deref().unwrap_or("left") {
                "right" => MouseButton::Right,
                "middle" => MouseButton::Middle,
                _ => MouseButton::Left,
            };
            let count = raw.count.unwrap_or(1).clamp(1, 3);
            Ok(Action::PointerClick {
                x,
                y,
                button,
                count,
            })
        }
        "pointer_move" | "hover" => {
            let rx = raw
                .x
                .ok_or_else(|| LlmError::InvalidOutput("pointer_move missing x".into()))?;
            let ry = raw
                .y
                .ok_or_else(|| LlmError::InvalidOutput("pointer_move missing y".into()))?;
            let (x, y) = map_vision_pt(rx, ry, vision);
            Ok(Action::PointerMove { x, y })
        }
        "pointer_move_rel" => Ok(Action::PointerMoveRel {
            dx: raw.dx.unwrap_or(0),
            dy: raw.dy.unwrap_or(0),
        }),
        "pointer_drag" | "drag" => {
            let fx = raw
                .from_x
                .ok_or_else(|| LlmError::InvalidOutput("pointer_drag missing fromX".into()))?;
            let fy = raw
                .from_y
                .ok_or_else(|| LlmError::InvalidOutput("pointer_drag missing fromY".into()))?;
            let tx = raw
                .to_x
                .ok_or_else(|| LlmError::InvalidOutput("pointer_drag missing toX".into()))?;
            let ty = raw
                .to_y
                .ok_or_else(|| LlmError::InvalidOutput("pointer_drag missing toY".into()))?;
            let (from_x, from_y) = map_vision_pt(fx, fy, vision);
            let (to_x, to_y) = map_vision_pt(tx, ty, vision);
            let button = match raw.button.as_deref().unwrap_or("left") {
                "right" => MouseButton::Right,
                "middle" => MouseButton::Middle,
                _ => MouseButton::Left,
            };
            let duration_ms = raw.duration_ms.unwrap_or(240).clamp(30, 10_000);
            Ok(Action::PointerDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                duration_ms,
            })
        }
        "scroll" => Ok(Action::Scroll {
            dx: raw.dx.unwrap_or(0),
            dy: raw.dy.unwrap_or(3),
            unit: ScrollUnit::Line,
            at: None,
            modifiers: raw.modifiers.unwrap_or_default(),
        }),
        "key_hold" => {
            let raw_keys = raw
                .keys
                .filter(|k| !k.is_empty())
                .or_else(|| raw.key.filter(|k| !k.trim().is_empty()).map(|k| vec![k]))
                .ok_or_else(|| LlmError::InvalidOutput("key_hold missing keys".into()))?;
            let keys = split_chord_keys(raw_keys)?;
            let hold_ms = raw.hold_ms.unwrap_or(350).clamp(20, 10_000);
            Ok(Action::KeyHold { keys, hold_ms })
        }
        "launch_app" | "open_app" => {
            let query = raw
                .query
                .or(raw.target)
                .or(raw.text)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| LlmError::InvalidOutput("launch_app missing query".into()))?;
            Ok(Action::LaunchApp { query })
        }
        "key_chord" | "key_press" | "press_key" | "key" => {
            let raw_keys = raw
                .keys
                .filter(|k| !k.is_empty())
                .or_else(|| raw.key.filter(|k| !k.trim().is_empty()).map(|k| vec![k]))
                .ok_or_else(|| LlmError::InvalidOutput("key_chord missing keys".into()))?;
            let keys = split_chord_keys(raw_keys)?;
            Ok(Action::KeyChord { keys })
        }
        "window_control" | "window" => {
            let op_str = raw
                .op
                .as_deref()
                .ok_or_else(|| LlmError::InvalidOutput("window_control missing op".into()))?
                .trim()
                .to_ascii_lowercase();
            let op = match op_str.as_str() {
                "focus" | "activate" | "switch" => WindowOp::Focus,
                "minimize" | "min" => WindowOp::Minimize,
                "maximize" | "max" => WindowOp::Maximize,
                "restore" | "unmaximize" | "unminimize" => WindowOp::Restore,
                "close" | "quit" => WindowOp::Close,
                other => {
                    return Err(LlmError::InvalidOutput(format!(
                        "unsupported window_control op '{other}'"
                    )))
                }
            };
            let target = raw
                .target
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            Ok(Action::WindowControl { op, target })
        }
        "type_text" => Ok(Action::TypeText {
            text: raw.text.unwrap_or_default(),
        }),
        "wait" => Ok(Action::Wait {
            ms: raw.ms.unwrap_or(250).clamp(10, 10_000),
        }),
        other => Err(LlmError::InvalidOutput(format!(
            "unsupported Tier 2 action kind '{other}'"
        ))),
    }
}

/// Strip optional `<think>...</think>` blocks or markdown code fences to isolate the JSON object.
fn map_vision_pt(rx: i32, ry: i32, vision: Option<&PreparedVisionImage>) -> (i32, i32) {
    if let Some(img) = vision {
        if img.style == crate::som::VisionImageStyle::Clean {
            img.map_normalized_1000_to_desktop(rx, ry)
        } else {
            img.map_image_point_to_desktop(rx, ry)
        }
    } else {
        (rx, ry)
    }
}

fn split_chord_keys(raw_keys: Vec<String>) -> Result<Vec<String>, LlmError> {
    let mut keys = Vec::with_capacity(raw_keys.len());
    for item in raw_keys {
        let t = item.trim();
        if t == "+" {
            keys.push("+".into());
        } else if t.contains('+') {
            for part in t.split('+') {
                let p = part.trim();
                if !p.is_empty() {
                    keys.push(p.to_string());
                }
            }
        } else if !t.is_empty() {
            keys.push(t.to_string());
        }
    }
    if keys.is_empty() {
        return Err(LlmError::InvalidOutput("key_chord resolved to empty keys".into()));
    }
    Ok(keys)
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let mut s = raw.trim();
    for tag in ["</think>", "</thought>"] {
        if let Some(end_think) = s.rfind(tag) {
            s = s[end_think + tag.len()..].trim();
        }
    }
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end >= start {
        Some(&s[start..=end])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::som::VisionImageStyle;
    use eh_core::Rect;

    #[test]
    fn parses_actions_and_maps_vision_coordinates() {
        let img_som = PreparedVisionImage {
            style: VisionImageStyle::SetOfMark,
            data_uri: "data:image/png;base64,AA==".into(),
            png_bytes: 2,
            orig_bounds: Rect { x: 0, y: 0, w: 1920, h: 1080 },
            orig_w: 1920,
            orig_h: 1080,
            encoded_w: 960,
            encoded_h: 540,
            redacted_regions: 0,
            som_badges_drawn: 0,
        };
        let raw = r#"{"decision":"actions","confidence":0.91,"rationale":"click canvas play button","actions":[{"kind":"pointer_click","x":480,"y":270,"button":"left","count":1}]}"#;
        let plan = parse_tier2_output(raw, None, Some(&img_som)).unwrap();
        assert_eq!(plan.decision, "actions");
        assert_eq!(
            plan.actions[0],
            Action::PointerClick {
                x: 960,
                y: 540,
                button: MouseButton::Left,
                count: 1
            }
        );

        let img_clean = PreparedVisionImage {
            style: VisionImageStyle::Clean,
            ..img_som
        };
        let raw_norm = r#"{"decision":"actions","confidence":0.90,"rationale":"click center","actions":[{"kind":"pointer_click","x":500,"y":500}]}"#;
        let plan_c = parse_tier2_output(raw_norm, None, Some(&img_clean)).unwrap();
        assert_eq!(
            plan_c.actions[0],
            Action::PointerClick {
                x: 960,
                y: 540,
                button: MouseButton::Left,
                count: 1
            }
        );
    }

    #[test]
    fn enforces_max_batch_and_extracts_after_think_tag() {
        let raw = "<think>planning...</think>\n```json\n{\"decision\":\"actions\",\"confidence\":0.8,\"rationale\":\"batch\",\"actions\":[{\"kind\":\"wait\",\"ms\":50},{\"kind\":\"wait\",\"ms\":50},{\"kind\":\"wait\",\"ms\":50},{\"kind\":\"wait\",\"ms\":50},{\"kind\":\"wait\",\"ms\":50},{\"kind\":\"wait\",\"ms\":50}]}\n```";
        let plan = parse_tier2_output(raw, None, None).unwrap();
        assert_eq!(plan.actions.len(), MAX_BATCH);
    }

    #[test]
    fn parses_need_vision_and_single_key_press_alias() {
        let raw_nv = r#"{"decision":"need_vision","confidence":1.0,"rationale":"need 2048 board screenshot","actions":[]}"#;
        let plan_nv = parse_tier2_output(raw_nv, None, None).unwrap();
        assert_eq!(plan_nv.decision, "need_vision");
        assert!(plan_nv.actions.is_empty());

        let raw_key = r#"{"decision":"actions","confidence":0.94,"rationale":"slide tiles left","actions":[{"kind":"key_press","key":"ArrowLeft"}]}"#;
        let plan_key = parse_tier2_output(raw_key, None, None).unwrap();
        assert_eq!(
            plan_key.actions,
            vec![Action::KeyChord {
                keys: vec!["ArrowLeft".into()]
            }]
        );

        // Combined chord strings like "Win+Down" auto-split cleanly, and window_control parses natively
        let raw_combo = r#"{"decision":"actions","confidence":0.92,"rationale":"minimize explorer","actions":[{"kind":"window_control","op":"minimize","target":"explorer"},{"kind":"key_chord","keys":["Ctrl+Shift+T"]}]}"#;
        let plan_combo = parse_tier2_output(raw_combo, None, None).unwrap();
        assert_eq!(
            plan_combo.actions[0],
            Action::WindowControl {
                op: WindowOp::Minimize,
                target: Some("explorer".into())
            }
        );
        assert_eq!(
            plan_combo.actions[1],
            Action::KeyChord {
                keys: vec!["Ctrl".into(), "Shift".into(), "T".into()]
            }
        );
    }

    #[test]
    fn parses_numeric_mouse_buttons_from_small_models() {
        let raw = r#"{"decision":"actions","confidence":0.95,"rationale":"click Settings button","actions":[{"kind":"pointer_click","x":500,"y":500,"button":0},{"kind":"pointer_click","x":120,"y":240,"button":2}]}"#;
        let plan = parse_tier2_output(raw, None, None).unwrap();
        assert_eq!(
            plan.actions[0],
            Action::PointerClick {
                x: 500,
                y: 500,
                button: MouseButton::Left,
                count: 1,
            }
        );
        assert_eq!(
            plan.actions[1],
            Action::PointerClick {
                x: 120,
                y: 240,
                button: MouseButton::Right,
                count: 1,
            }
        );
    }
}
