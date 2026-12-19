//! Grammar-constrained JSON schema, prompt builder, and strict canonical `Action` parser
//! for Tier 2 local intelligence (Ternary Bonsai 2.5 27B).

use eh_core::{Action, MouseButton, ScrollUnit, UiSnapshot};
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
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "press",
                                        "set_value",
                                        "pointer_click",
                                        "pointer_move_rel",
                                        "scroll",
                                        "key_chord",
                                        "type_text",
                                        "wait"
                                    ]
                                },
                                "elementId": { "type": "integer", "minimum": 1 },
                                "text": { "type": "string" },
                                "submit": { "type": "boolean" },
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
                            }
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

/// Build the OpenAI-compatible `/v1/chat/completions` JSON request body for `llama-server`.
pub fn build_chat_request_body(
    req: &LlmActionRequest,
    vision: Option<&PreparedVisionImage>,
    reasoning_budget: i32,
    max_tokens: u32,
) -> Value {
    let system_prompt = concat!(
        "You are Event Horizon Tier 2, a fast, exact local desktop control planner.\n",
        "Return ONLY valid JSON matching the schema. Keep rationale under 15 words.\n",
        "Rules:\n",
        "1. Prefer semantic `press` ({kind:'press',elementId}) or `set_value` ({kind:'set_value',elementId,text,submit:true/false}) using `#N` (`elementId`) from the live UI DOM whenever the target exists in the DOM.\n",
        "2. Use `pointer_click` ONLY when `dom_opaque` is true or the target is visible in the screenshot but absent from the DOM.\n",
        "3. Emit 1 to 3 concrete next steps (max 5). Never invent elementIds that are not listed.\n",
        "4. Respect all user LIVE CONSTRAINTS and RECENT STEERING CORRECTIONS strictly—never undo a user correction.\n",
        "5. CRITICAL: Return decision=\"actions\" whenever ANY action still needs to be executed right now! Return decision=\"complete\" ONLY if the goal was ALREADY completed in RECENT STEPS & STEERING and zero further actions are needed (actions=[]).\n",
        "6. If critical user input is missing, return decision=\"ask_user\" with a concise question (actions=[]).\n",
        "7. If the task requires external APIs, sending email, or multi-file coding beyond local GUI actions, return decision=\"escalate\" with escalateReason (actions=[]).\n",
        "8. Never guess passwords or interact with redacted [SENSITIVE] regions without asking."
    );

    let user_text = format_user_context(req, vision);

    let user_content = if let Some(img) = vision {
        json!([
            {
                "type": "image_url",
                "image_url": { "url": img.data_uri }
            },
            {
                "type": "text",
                "text": user_text
            }
        ])
    } else {
        json!(user_text)
    };

    let enable_thinking = reasoning_budget != 0;
    let (temp, top_p, presence_penalty) = if enable_thinking {
        (1.0, 0.95, 0.0)
    } else {
        (0.2, 0.80, 0.0)
    };

    json!({
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_content }
        ],
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": temp,
        "top_p": top_p,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": presence_penalty,
        "max_tokens": max_tokens.max(128),
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking
        },
        "response_format": tier2_response_format()
    })
}

fn format_user_context(req: &LlmActionRequest, vision: Option<&PreparedVisionImage>) -> String {
    let mut s = String::with_capacity(2048);
    s.push_str("GOAL: ");
    s.push_str(req.goal.trim());
    s.push('\n');

    if let Some(utt) = &req.utterance {
        if !utt.trim().is_empty() && utt.trim() != req.goal.trim() {
            s.push_str("LATEST USER UTTERANCE: ");
            s.push_str(utt.trim());
            s.push('\n');
        }
    }

    if !req.constraints.is_empty() {
        s.push_str("LIVE CONSTRAINTS (MUST OBEY):\n");
        for c in &req.constraints {
            s.push_str("- ");
            s.push_str(c);
            s.push('\n');
        }
    }

    if !req.history.is_empty() {
        s.push_str("RECENT STEPS & STEERING:\n");
        for h in req.history.iter().rev().take(8).rev() {
            s.push_str("- ");
            s.push_str(h);
            s.push('\n');
        }
    }

    if let Some(snap) = &req.snapshot {
        s.push_str(&format!(
            "ACTIVE WINDOW: app='{}' title='{}' bounds=({},{},{}x{}) snapshotId={} dom_opaque={}\n",
            snap.window.app,
            snap.window.title,
            snap.window.bounds.x,
            snap.window.bounds.y,
            snap.window.bounds.w,
            snap.window.bounds.h,
            snap.snapshot_id,
            snap.dom_opaque
        ));
        if snap.elements.is_empty() {
            s.push_str("UI ELEMENTS: (none exposed by accessibility tree)\n");
        } else {
            s.push_str("UI ELEMENTS (#id role 'name' [flags]):\n");
            for el in snap.elements.iter().take(80) {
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
                let label = if el.sensitive {
                    "<SENSITIVE_FIELD>".to_string()
                } else {
                    el.name.chars().take(60).collect()
                };
                s.push_str(&format!(
                    "  #{} {} '{}' ({},{} {}x{}){}\n",
                    el.id, el.role, label, el.bounds.x, el.bounds.y, el.bounds.w, el.bounds.h, flag_str
                ));
            }
        }
    } else {
        s.push_str("ACTIVE WINDOW: (no DOM snapshot available)\n");
    }

    if let Some(img) = vision {
        s.push_str(&format!(
            "VISION SCREENSHOT ATTACHED: style={} size={}x{}px (redacted_sensitive={}). ",
            img.style.as_str(),
            img.encoded_w,
            img.encoded_h,
            img.redacted_regions
        ));
        if img.style == crate::som::VisionImageStyle::SetOfMark {
            s.push_str(&format!(
                "Set-of-Mark #N tags and/or yellow X/Y pixel reference lines are drawn on the image. For `pointer_click`, return (x, y) in screenshot pixel coordinates 0..{} by 0..{}.\n",
                img.encoded_w, img.encoded_h
            ));
        } else {
            s.push_str("For `pointer_click`, return normalized coordinates (x, y) in 0..1000 by 0..1000 (top-left=0,0; center=500,500; bottom-right=1000,1000).\n");
        }
    }

    s.push_str("Output the JSON decision now.");
    s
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
    #[serde(default)]
    element_id: Option<u32>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    submit: Option<bool>,
    #[serde(default)]
    x: Option<i32>,
    #[serde(default)]
    y: Option<i32>,
    #[serde(default)]
    button: Option<String>,
    #[serde(default)]
    count: Option<u8>,
    #[serde(default)]
    dx: Option<i32>,
    #[serde(default)]
    dy: Option<i32>,
    #[serde(default)]
    keys: Option<Vec<String>>,
    #[serde(default)]
    ms: Option<u32>,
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
        "pointer_move_rel" => Ok(Action::PointerMoveRel {
            dx: raw.dx.unwrap_or(0),
            dy: raw.dy.unwrap_or(0),
        }),
        "scroll" => Ok(Action::Scroll {
            dx: raw.dx.unwrap_or(0),
            dy: raw.dy.unwrap_or(3),
            unit: ScrollUnit::Line,
            at: None,
        }),
        "key_chord" => {
            let keys = raw
                .keys
                .filter(|k| !k.is_empty())
                .ok_or_else(|| LlmError::InvalidOutput("key_chord missing keys".into()))?;
            Ok(Action::KeyChord { keys })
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
fn extract_json_object(raw: &str) -> Option<&str> {
    let mut s = raw.trim();
    if let Some(end_think) = s.rfind("</think>") {
        s = s[end_think + "</think>".len()..].trim();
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
}
