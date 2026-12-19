//! OpenAI-compatible HTTP/HTTPS Tier 3 provider adapter with strict privacy & screenshot opt-in.
//!
//! Covers OpenAI, OpenRouter, vLLM, Ollama, Anthropic-compatible gateways, and self-hosted GPU boxes.
//! Privacy invariants enforced in code:
//! - Never sends `sensitive: true` field values (always redacted to `<SENSITIVE_FIELD>`).
//! - Never sends screenshots or DOM snapshots of `excluded_apps`.
//! - Non-loopback endpoints NEVER receive screenshots unless BOTH `privacy.allow_cloud_screenshots`
//!   AND `provider.allow_screenshots` are explicitly `true`.

use std::time::{Duration, Instant};

use eh_core::{
    Action, PreflightQuestion, PreflightRound, PrivacyConfig, Tier3ProviderConfig, UiSnapshot,
    VisionFallbackMode,
};
use eh_llama::schema::{parse_tier2_output, tier2_response_format};
use eh_llama::som::{prepare_vision_image, PreparedVisionImage, VisionImageStyle};
use eh_llama::{CancelHandle, LlmActionRequest};
use eh_proto::Tier3StatusResponse;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{is_local_url, Tier3Error};

#[derive(Debug, Clone)]
pub struct Tier3ActionResult {
    pub provider: String,
    pub model: String,
    pub decision: String,
    pub confidence: f32,
    pub rationale: String,
    pub actions: Vec<Action>,
    pub used_vision: bool,
    pub vision_blocked_by_privacy: bool,
    pub elapsed_ms: f64,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct PreflightSynthesis {
    pub needs_clarification: bool,
    pub questions: Vec<PreflightQuestion>,
    pub success_criteria: Vec<String>,
    pub suggested_allowed_apps: Vec<String>,
}

pub struct OpenAiCompatProvider {
    cfg: Tier3ProviderConfig,
    privacy: PrivacyConfig,
    excluded_apps: Vec<String>,
    client: reqwest::blocking::Client,
}

impl OpenAiCompatProvider {
    pub fn new(
        cfg: Tier3ProviderConfig,
        privacy: PrivacyConfig,
        excluded_apps: Vec<String>,
    ) -> Self {
        let timeout = Duration::from_millis(cfg.timeout_ms.max(5_000));
        let client = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());
        Self {
            cfg,
            privacy,
            excluded_apps,
            client,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled && !self.cfg.base_url.trim().is_empty() && !self.cfg.model.trim().is_empty()
    }

    pub fn screenshots_permitted(&self) -> bool {
        if !self.cfg.supports_vision || !self.cfg.allow_screenshots {
            return false;
        }
        if is_local_url(&self.cfg.base_url) {
            true
        } else {
            self.privacy.allow_cloud_screenshots
        }
    }

    pub fn status(&self) -> Tier3StatusResponse {
        let is_local = is_local_url(&self.cfg.base_url);
        let api_key_present = !self.cfg.api_key_env.trim().is_empty()
            && std::env::var(self.cfg.api_key_env.trim())
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false);

        Tier3StatusResponse {
            enabled: self.cfg.enabled,
            name: self.cfg.name.clone(),
            base_url: self.cfg.base_url.clone(),
            model: self.cfg.model.clone(),
            is_local_endpoint: is_local,
            api_key_env: self.cfg.api_key_env.clone(),
            api_key_present,
            supports_vision: self.cfg.supports_vision,
            supports_json_schema: self.cfg.supports_json_schema,
            screenshots_permitted: self.screenshots_permitted(),
            allow_cloud_screenshots: self.privacy.allow_cloud_screenshots,
            provider_allow_screenshots: self.cfg.allow_screenshots,
        }
    }

    fn resolve_api_key(&self) -> Result<Option<String>, Tier3Error> {
        let env_name = self.cfg.api_key_env.trim();
        if env_name.is_empty() {
            return Ok(None);
        }
        match std::env::var(env_name) {
            Ok(val) if !val.trim().is_empty() => Ok(Some(val.trim().to_string())),
            _ => {
                if is_local_url(&self.cfg.base_url) {
                    Ok(None)
                } else {
                    Err(Tier3Error::Config(format!(
                        "missing Tier 3 API key in environment variable '{env_name}'"
                    )))
                }
            }
        }
    }

    fn check_excluded_app(&self, snap: Option<&UiSnapshot>) -> Result<(), Tier3Error> {
        if let Some(s) = snap {
            for ex in &self.excluded_apps {
                if s.window.app.eq_ignore_ascii_case(ex)
                    || s.window.title.to_ascii_lowercase().contains(&ex.to_ascii_lowercase())
                {
                    return Err(Tier3Error::PrivacyBlocked(format!(
                        "active window '{}' matches excluded privacy app '{ex}'",
                        s.window.app
                    )));
                }
            }
        }
        Ok(())
    }

    /// Plan the next bounded canonical action micro-plan (`1..=5` steps) via the Tier 3 API.
    pub fn plan_action(
        &self,
        req: &LlmActionRequest,
        cancel: &CancelHandle,
    ) -> Result<Tier3ActionResult, Tier3Error> {
        if !self.is_enabled() {
            return Err(Tier3Error::Disabled);
        }
        if cancel.is_cancelled() {
            return Err(Tier3Error::Cancelled);
        }
        self.check_excluded_app(req.snapshot.as_ref())?;
        let api_key = self.resolve_api_key()?;

        let t0 = Instant::now();
        let wants_vision = match req.vision_mode {
            VisionFallbackMode::Off => false,
            VisionFallbackMode::Clean | VisionFallbackMode::Som => req.frame.is_some(),
            VisionFallbackMode::Auto => {
                req.frame.is_some()
                    && req.snapshot.as_ref().map(|s| s.dom_opaque).unwrap_or(true)
            }
        };

        let mut vision_blocked_by_privacy = false;
        let prepared_vision: Option<PreparedVisionImage> = if wants_vision {
            if !self.screenshots_permitted() {
                vision_blocked_by_privacy = true;
                tracing::info!(
                    provider = %self.cfg.name,
                    "Blocked Tier 3 screenshot attachment by privacy policy (allow_cloud_screenshots / allow_screenshots = false)"
                );
                None
            } else if let Some(ref frame) = req.frame {
                let style = match req.vision_mode {
                    VisionFallbackMode::Som => VisionImageStyle::SetOfMark,
                    VisionFallbackMode::Clean => VisionImageStyle::Clean,
                    _ => {
                        if req.opaque_use_som {
                            VisionImageStyle::SetOfMark
                        } else {
                            VisionImageStyle::Clean
                        }
                    }
                };
                match prepare_vision_image(frame, req.snapshot.as_ref(), style, 1280) {
                    Ok(img) => Some(img),
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed preparing Tier 3 vision image");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let body = build_tier3_action_body(
            &self.cfg,
            req,
            prepared_vision.as_ref(),
            self.privacy.redact_sensitive_fields,
        );

        let raw_resp = self.post_chat_completions(&body, api_key.as_deref(), cancel)?;
        let content = raw_resp
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Tier3Error::InvalidOutput("missing choices[0].message.content".into()))?;

        let parsed = parse_tier2_output(content, req.snapshot.as_ref(), prepared_vision.as_ref())
            .map_err(|e| Tier3Error::InvalidOutput(e.to_string()))?;

        let prompt_tokens = raw_resp
            .pointer("/usage/prompt_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);
        let completion_tokens = raw_resp
            .pointer("/usage/completion_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);

        Ok(Tier3ActionResult {
            provider: self.cfg.name.clone(),
            model: self.cfg.model.clone(),
            decision: parsed.decision,
            confidence: parsed.confidence,
            rationale: parsed.rationale,
            actions: parsed.actions,
            used_vision: prepared_vision.is_some(),
            vision_blocked_by_privacy,
            elapsed_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
            prompt_tokens,
            completion_tokens,
        })
    }

    /// Synthesize a concise Flow 1 `PreflightQA` round (max 3 questions) using Tier 3.
    pub fn synthesize_preflight_qa(
        &self,
        goal: &str,
        snap: Option<&UiSnapshot>,
        prior_rounds: &[PreflightRound],
        available_mcp_tools: &[String],
        cancel: &CancelHandle,
    ) -> Result<PreflightSynthesis, Tier3Error> {
        if !self.is_enabled() {
            return Err(Tier3Error::Disabled);
        }
        self.check_excluded_app(snap)?;
        let api_key = self.resolve_api_key()?;

        let schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "eh_preflight_qa",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["needsClarification", "questions", "successCriteria", "suggestedAllowedApps"],
                    "properties": {
                        "needsClarification": { "type": "boolean" },
                        "questions": {
                            "type": "array",
                            "maxItems": 3,
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["id", "question", "options", "required"],
                                "properties": {
                                    "id": { "type": "string" },
                                    "question": { "type": "string" },
                                    "options": { "type": "array", "items": { "type": "string" }, "maxItems": 4 },
                                    "required": { "type": "boolean" }
                                }
                            }
                        },
                        "successCriteria": { "type": "array", "items": { "type": "string" }, "maxItems": 4 },
                        "suggestedAllowedApps": { "type": "array", "items": { "type": "string" }, "maxItems": 6 }
                    }
                }
            }
        });

        let mut ctx = format!("USER GOAL: {}\n", goal.trim());
        if let Some(s) = snap {
            ctx.push_str(&format!(
                "ACTIVE WINDOW: app='{}' title='{}'\n",
                s.window.app, s.window.title
            ));
        }
        if !available_mcp_tools.is_empty() {
            ctx.push_str(&format!("AVAILABLE MCP TOOLS: {}\n", available_mcp_tools.join(", ")));
        }
        if !prior_rounds.is_empty() {
            ctx.push_str("PRIOR Q&A ROUNDS:\n");
            for r in prior_rounds {
                for (k, v) in &r.answers {
                    ctx.push_str(&format!("  [R{}] {}: {}\n", r.round, k, v));
                }
            }
        }
        ctx.push_str("Decide whether critical parameters remain ambiguous before autonomous execution. Return at most 3 brisk multi-choice questions, or set needsClarification=false with concrete successCriteria.");

        let mut body = json!({
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are Event Horizon Flow 1 Pre-Flight Analyst. Eliminate ambiguity before clicking anything so execution runs uninterrupted. Be brisk (<=3 questions, multi-choice where possible). Return ONLY valid JSON."
                },
                { "role": "user", "content": ctx }
            ],
            "temperature": 0.2,
            "max_tokens": 512
        });
        if self.cfg.supports_json_schema {
            body["response_format"] = schema;
        }

        let raw_resp = self.post_chat_completions(&body, api_key.as_deref(), cancel)?;
        let content = raw_resp
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Tier3Error::InvalidOutput("missing preflight content".into()))?;

        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct RawQa {
            needs_clarification: bool,
            #[serde(default)]
            questions: Vec<PreflightQuestion>,
            #[serde(default)]
            success_criteria: Vec<String>,
            #[serde(default)]
            suggested_allowed_apps: Vec<String>,
        }

        let slice = extract_json(content).unwrap_or(content);
        let parsed: RawQa = serde_json::from_str(slice)
            .map_err(|e| Tier3Error::InvalidOutput(format!("preflight JSON error: {e}")))?;

        Ok(PreflightSynthesis {
            needs_clarification: parsed.needs_clarification && !parsed.questions.is_empty(),
            questions: parsed.questions.into_iter().take(3).collect(),
            success_criteria: parsed.success_criteria,
            suggested_allowed_apps: parsed.suggested_allowed_apps,
        })
    }

    fn post_chat_completions(
        &self,
        body: &Value,
        api_key: Option<&str>,
        cancel: &CancelHandle,
    ) -> Result<Value, Tier3Error> {
        if cancel.is_cancelled() {
            return Err(Tier3Error::Cancelled);
        }
        let base = self.cfg.base_url.trim_end_matches('/');
        let url = if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        };

        let mut req = self.client.post(&url).json(body);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }
        let resp = req
            .send()
            .map_err(|e| Tier3Error::Http(format!("POST {url} failed: {e}")))?;

        if cancel.is_cancelled() {
            return Err(Tier3Error::Cancelled);
        }

        let status = resp.status();
        let text = resp
            .text()
            .map_err(|e| Tier3Error::Http(format!("reading response body failed: {e}")))?;

        if !status.is_success() {
            return Err(Tier3Error::Http(format!(
                "HTTP {} from {}: {}",
                status.as_u16(),
                url,
                text.chars().take(500).collect::<String>()
            )));
        }

        serde_json::from_str::<Value>(&text)
            .map_err(|e| Tier3Error::InvalidOutput(format!("invalid JSON from {url}: {e}")))
    }
}

fn build_tier3_action_body(
    cfg: &Tier3ProviderConfig,
    req: &LlmActionRequest,
    vision: Option<&PreparedVisionImage>,
    redact_sensitive: bool,
) -> Value {
    let system_prompt = concat!(
        "You are Event Horizon Tier 3 external intelligence planner.\n",
        "Return ONLY valid JSON matching the canonical action schema.\n",
        "Rules:\n",
        "1. Prefer semantic `press` ({kind:'press',elementId}) or `set_value` ({kind:'set_value',elementId,text,submit}) using `#N` from the live UI DOM.\n",
        "2. Use `pointer_click` only when `dom_opaque` is true or the target is visible in the screenshot but absent from the DOM.\n",
        "3. Return decision='actions' whenever any step still needs execution (1..5 steps max). Return decision='complete' ONLY when already done.\n",
        "4. Return decision='ask_user' for credentials, MFA, CAPTCHA, or irreversible ambiguities.\n",
        "5. Never guess or request secrets from [SENSITIVE] fields."
    );

    let mut ctx = format!("GOAL: {}\n", req.goal.trim());
    if let Some(utt) = &req.utterance {
        if !utt.trim().is_empty() && utt.trim() != req.goal.trim() {
            ctx.push_str(&format!("UTTERANCE: {}\n", utt.trim()));
        }
    }
    if !req.constraints.is_empty() {
        ctx.push_str("CONSTRAINTS / PREFLIGHT SPEC:\n");
        for c in &req.constraints {
            ctx.push_str(&format!("- {c}\n"));
        }
    }
    if !req.history.is_empty() {
        ctx.push_str("RECENT HISTORY:\n");
        for h in req.history.iter().rev().take(10).rev() {
            ctx.push_str(&format!("- {h}\n"));
        }
    }
    if let Some(snap) = &req.snapshot {
        ctx.push_str(&format!(
            "ACTIVE WINDOW: app='{}' title='{}' snapshotId={} dom_opaque={}\n",
            snap.window.app, snap.window.title, snap.snapshot_id, snap.dom_opaque
        ));
        for el in snap.elements.iter().take(100) {
            let label = if el.sensitive && redact_sensitive {
                "<SENSITIVE_FIELD>".to_string()
            } else {
                el.name.chars().take(60).collect()
            };
            ctx.push_str(&format!(
                "  #{} {} '{}' ({},{} {}x{}){}\n",
                el.id,
                el.role,
                label,
                el.bounds.x,
                el.bounds.y,
                el.bounds.w,
                el.bounds.h,
                if el.sensitive { " [SENSITIVE]" } else { "" }
            ));
        }
    }
    if let Some(img) = vision {
        if img.style == VisionImageStyle::SetOfMark {
            ctx.push_str(&format!(
                "VISION SCREENSHOT ({}x{}, SoM): return pointer_click (x,y) in 0..{} by 0..{}.\n",
                img.encoded_w, img.encoded_h, img.encoded_w, img.encoded_h
            ));
        } else {
            ctx.push_str("VISION SCREENSHOT (clean): return pointer_click (x,y) in normalized 0..1000 by 0..1000.\n");
        }
    }

    let user_content = if let Some(img) = vision {
        json!([
            { "type": "image_url", "image_url": { "url": img.data_uri } },
            { "type": "text", "text": ctx }
        ])
    } else {
        json!(ctx)
    };

    let mut body = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_content }
        ],
        "temperature": 0.2,
        "max_tokens": cfg.max_tokens.max(256)
    });

    if cfg.supports_json_schema {
        body["response_format"] = tier2_response_format();
    }
    body
}

fn extract_json(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end >= start {
        Some(&raw[start..=end])
    } else {
        None
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
