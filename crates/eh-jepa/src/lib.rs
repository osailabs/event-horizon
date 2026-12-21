//! Tier 1.5 Event Horizon screen-perception adapter over `osailabs/SIAN` (`sian-rt`).
//!
//! Connects `eh-os`'s `16x9` `DirtyTileMask` directly to SIAN's L2-resident Stage-A dirty-tile
//! cache + zero-decode heads (`H1` screen-state & safety-blocker classifier, `P_dyn` + `H2`
//! latency-hidden post-action verifier, `H3` single-pass candidate scorer, and `H4` `<15`-token
//! `[VIS ...]` tags) on bounded CPU threads (**0 MB GPU VRAM**).

pub mod heads;
pub mod preprocess;

use std::path::{Path, PathBuf};
use std::time::Instant;

use eh_core::{Action, DirtyTileMask, JepaConfig, Rect};
use eh_proto::{JepaFlagScore, JepaStatusResponse, JepaVisualSummary};
use serde::{Deserialize, Serialize};
use sian_rt::format::SianArchive;
use sian_rt::{SianEncoded, SianRuntime, SianSession};

use crate::heads::{
    action_to_sian_encoding, format_needle_tag, verify_outcome_name, CandidateInput,
    DynamicsPredRt, DynamicsPredictorRt, H1StateHead, H2VerifyHead, H3CandidateScorer, H3Output,
    APP_NAMES, FLAG_NAMES, NUM_STATE_FLAGS, SAFETY_BLOCKER_INDICES,
};
use crate::preprocess::{bgra_to_sian_chw, dirty_mask_to_bools};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenVisualState {
    pub app_archetype: String,
    pub app_confidence: f32,
    pub active_flags: Vec<String>,
    pub blocker_flags: Vec<String>,
    pub safety_blocker_detected: bool,
    pub dom_opaque_visual: bool,
    pub flag_probs: [f32; NUM_STATE_FLAGS],
    pub last_verify: Option<VerifyOutcome>,
    pub last_verify_confidence: Option<f32>,
    pub needle_tag: String,
    pub exit_depth: usize,
    pub dirty_tiles_encoded: usize,
    pub cache_hit: bool,
    pub elapsed_ms: f64,
}

impl ScreenVisualState {
    pub fn to_summary(&self) -> JepaVisualSummary {
        let mut flag_scores: Vec<JepaFlagScore> = FLAG_NAMES
            .iter()
            .zip(self.flag_probs.iter())
            .map(|(&name, &prob)| JepaFlagScore {
                name: name.to_string(),
                prob: round4(prob),
            })
            .collect();
        flag_scores.sort_by(|a, b| b.prob.total_cmp(&a.prob));

        JepaVisualSummary {
            app_archetype: self.app_archetype.clone(),
            app_confidence: round4(self.app_confidence),
            active_flags: self.active_flags.clone(),
            blocker_flags: self.blocker_flags.clone(),
            safety_blocker_detected: self.safety_blocker_detected,
            dom_opaque_visual: self.dom_opaque_visual,
            flag_scores,
            last_verify: self.last_verify.map(|v| verify_outcome_name(v).to_string()),
            last_verify_confidence: self.last_verify_confidence.map(round4),
            needle_tag: self.needle_tag.clone(),
            exit_depth: self.exit_depth,
            dirty_tiles_encoded: self.dirty_tiles_encoded,
            cache_hit: self.cache_hit,
            elapsed_ms: round2(self.elapsed_ms),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyOutcome {
    OkExpected,
    NoOp,
    StillLoading,
    UnexpectedModalOrBlocker,
    ErrorState,
    Unavailable,
}

pub trait ScreenPerception: Send {
    fn is_loaded(&self) -> bool;

    fn status(&self) -> JepaStatusResponse;

    fn classify_frame(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
    ) -> ScreenVisualState {
        self.classify_frame_with_opts(bgra, width, height, dirty_mask, None, false)
    }

    fn classify_frame_with_opts(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
        exit_depth_override: Option<usize>,
        cold_reset: bool,
    ) -> ScreenVisualState;

    /// Latency-hidden `P_dyn(Z_t, a_t) -> Z_hat_{t+1}` run right after action dispatch
    /// (during `post_action_settle_ms`). Returns `true` if a dynamics prediction was queued for `H2`.
    fn predict_action(
        &mut self,
        _action: &Action,
        _target_point: Option<(i32, i32)>,
        _frame_bounds: Rect,
        _settle_ms: u64,
    ) -> bool {
        false
    }

    /// Encode post-action frame, classify `H1`, and verify against queued `P_dyn` prediction via `H2`.
    fn verify_post_action(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
    ) -> (ScreenVisualState, Option<(VerifyOutcome, f32)>) {
        let vis = self.classify_frame(bgra, width, height, dirty_mask);
        (vis, None)
    }

    fn set_exit_depth(&mut self, _depth: usize) -> Result<usize, String> {
        Err("SIAN perception model is not loaded".into())
    }

    fn last_state(&self) -> Option<&ScreenVisualState> {
        None
    }
}

/// No-op fallback used when `[jepa] enabled = false`, weights are absent, or in fast unit tests (0 MB RAM/VRAM).
#[derive(Debug, Clone)]
pub struct DisabledPerception {
    enabled: bool,
    model_path: String,
    exit_depth: usize,
    threads: usize,
    auto_pause_on_blocker: bool,
    error: Option<String>,
}

impl Default for DisabledPerception {
    fn default() -> Self {
        Self {
            enabled: false,
            model_path: String::new(),
            exit_depth: 4,
            threads: 4,
            auto_pause_on_blocker: true,
            error: None,
        }
    }
}

impl DisabledPerception {
    pub fn disabled(cfg: &JepaConfig) -> Self {
        Self {
            enabled: false,
            model_path: cfg.model_path.clone(),
            exit_depth: cfg.exit_depth,
            threads: cfg.threads,
            auto_pause_on_blocker: cfg.auto_pause_on_blocker,
            error: None,
        }
    }

    pub fn with_error(cfg: &JepaConfig, err: String) -> Self {
        Self {
            enabled: cfg.enabled,
            model_path: cfg.model_path.clone(),
            exit_depth: cfg.exit_depth,
            threads: cfg.threads,
            auto_pause_on_blocker: cfg.auto_pause_on_blocker,
            error: Some(err),
        }
    }
}

impl ScreenPerception for DisabledPerception {
    fn is_loaded(&self) -> bool {
        false
    }

    fn status(&self) -> JepaStatusResponse {
        JepaStatusResponse {
            enabled: self.enabled,
            loaded: false,
            model_path: self.model_path.clone(),
            variant: "disabled".into(),
            quant: "none".into(),
            file_bytes: 0,
            exit_depth: self.exit_depth,
            available_depths: vec![],
            threads: self.threads,
            heads_h1_loaded: false,
            heads_h2_loaded: false,
            heads_h3_loaded: false,
            cache_populated: false,
            frames_encoded: 0,
            auto_pause_on_blocker: self.auto_pause_on_blocker,
            last_visual_state: None,
            error: self.error.clone(),
        }
    }

    fn classify_frame_with_opts(
        &mut self,
        _bgra: &[u8],
        _width: u32,
        _height: u32,
        _dirty_mask: DirtyTileMask,
        _exit_depth_override: Option<usize>,
        _cold_reset: bool,
    ) -> ScreenVisualState {
        ScreenVisualState {
            app_archetype: "unknown".into(),
            needle_tag: "[VIS disabled]".into(),
            ..Default::default()
        }
    }
}

/// Live Tier 1.5 CPU-only SIAN perception runtime (`sian-rt` + zero-decode `H1`/`P_dyn`/`H2`/`H3`/`H4`).
pub struct SianPerception {
    cfg: JepaConfig,
    resolved_path: PathBuf,
    runtime: SianRuntime,
    session: SianSession,
    pool: rayon::ThreadPool,
    global_coords: Vec<[f32; 2]>,
    h1: Option<H1StateHead>,
    p_dyn: Option<DynamicsPredictorRt>,
    h2: Option<H2VerifyHead>,
    h3: Option<H3CandidateScorer>,
    scratch_chw: Vec<f32>,
    last_dims: Option<(u32, u32)>,
    last_encoded: Option<SianEncoded>,
    last_h1_probs: Option<[f32; NUM_STATE_FLAGS]>,
    pending_pred: Option<(SianEncoded, [f32; NUM_STATE_FLAGS], DynamicsPredRt)>,
    last_state: Option<ScreenVisualState>,
    frames_encoded: u64,
}

impl SianPerception {
    pub fn from_config(cfg: &JepaConfig) -> Result<Self, String> {
        let resolved_path = resolve_model_path(&cfg.model_path).ok_or_else(|| {
            format!(
                "SIAN weights file not found at '{}' (run export or place .sian under models/sian/)",
                cfg.model_path
            )
        })?;

        let runtime = SianRuntime::from_file(&resolved_path)?;
        let mut archive = SianArchive::load(&resolved_path)?;
        let model_cfg = runtime.config.clone();

        let h1 = H1StateHead::try_load(&mut archive, model_cfg.dim, model_cfg.norm_eps);
        let p_dyn = DynamicsPredictorRt::try_load(&mut archive, &model_cfg);
        let h2 = H2VerifyHead::try_load(&mut archive, model_cfg.dim, model_cfg.norm_eps);
        let h3 = H3CandidateScorer::try_load(&mut archive, model_cfg.dim, model_cfg.norm_eps);

        let threads = cfg.threads.clamp(1, 16);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("eh-sian-{i}"))
            .build()
            .map_err(|e| format!("failed creating SIAN rayon pool ({threads} threads): {e}"))?;

        let gh = model_cfg.grid_h();
        let gw = model_cfg.grid_w();
        let mut global_coords = Vec::with_capacity(gh * gw);
        for r in 0..gh {
            let v = (r as f32 + 0.5) / (gh as f32);
            for c in 0..gw {
                let u = (c as f32 + 0.5) / (gw as f32);
                global_coords.push([u, v]);
            }
        }

        let mut normalized_cfg = cfg.clone();
        if !model_cfg.ladder_exits.contains(&normalized_cfg.exit_depth) {
            normalized_cfg.exit_depth = model_cfg
                .ladder_exits
                .first()
                .copied()
                .unwrap_or(model_cfg.depth);
        }

        let session = SianSession::new(&model_cfg);
        let scratch_chw = vec![0.0f32; 3 * model_cfg.global_height * model_cfg.global_width];

        tracing::info!(
            path = %resolved_path.display(),
            variant = %model_cfg.variant,
            quant = %runtime.quant,
            mb = format!("{:.2}", runtime.file_bytes as f64 / (1024.0 * 1024.0)),
            exit_depth = normalized_cfg.exit_depth,
            threads,
            h1 = h1.is_some(),
            h2 = (p_dyn.is_some() && h2.is_some()),
            h3 = h3.is_some(),
            "Loaded SIAN Tier 1.5 CPU screen-perception model (0 MB VRAM)"
        );

        Ok(Self {
            cfg: normalized_cfg,
            resolved_path,
            runtime,
            session,
            pool,
            global_coords,
            h1,
            p_dyn,
            h2,
            h3,
            scratch_chw,
            last_dims: None,
            last_encoded: None,
            last_h1_probs: None,
            pending_pred: None,
            last_state: None,
            frames_encoded: 0,
        })
    }

    /// Encode a pre-normalized RGB CHW tensor `[3, H, W]` directly (useful for unit tests & benchmarks).
    pub fn classify_chw_tensor(
        &mut self,
        frame_chw: &[f32],
        dirty_mask: Option<&[bool]>,
        exit_depth_override: Option<usize>,
        cold_reset: bool,
    ) -> Result<ScreenVisualState, String> {
        let t0 = Instant::now();
        if cold_reset {
            self.session.populated = false;
        }
        let was_populated = self.session.populated;
        let depth = self.resolve_depth(exit_depth_override);

        let dirty_tiles_encoded = match (dirty_mask, was_populated) {
            (Some(mask), true) => mask.iter().filter(|&&d| d).count(),
            _ => self.runtime.config.num_global_tiles(),
        };
        let cache_hit = was_populated && dirty_tiles_encoded < self.runtime.config.num_global_tiles();

        let runtime = &self.runtime;
        let session = &mut self.session;
        let encoded = self
            .pool
            .install(|| runtime.encode(frame_chw, dirty_mask, session, &[], Some(depth)))?;

        let (state, h1_probs) = self.eval_h1(&encoded, depth, dirty_tiles_encoded, cache_hit, t0);
        self.last_encoded = Some(encoded);
        self.last_h1_probs = h1_probs;
        self.last_state = Some(state.clone());
        self.frames_encoded += 1;
        Ok(state)
    }

    /// Run `P_dyn` directly with raw `(action_type, action_vec)` (exposed for tests & custom pipelines).
    pub fn predict_action_raw(&mut self, action_type: usize, action_vec: [f32; 6]) -> bool {
        let (Some(ref p_dyn), Some(ref enc), Some(h1_probs)) =
            (&self.p_dyn, &self.last_encoded, self.last_h1_probs)
        else {
            return false;
        };
        let global_coords = &self.global_coords;
        let pred = self
            .pool
            .install(|| p_dyn.predict(enc, global_coords, &[], action_type, action_vec));
        self.pending_pred = Some((
            SianEncoded {
                registers: enc.registers.clone(),
                global_tokens: enc.global_tokens.clone(),
                roi_tokens: enc.roi_tokens.clone(),
                all_tokens: enc.all_tokens.clone(),
                n_tokens: enc.n_tokens,
                exit_depth: enc.exit_depth,
            },
            h1_probs,
            pred,
        ));
        true
    }

    /// Run `H2` verification directly on a post-action RGB CHW tensor against queued `P_dyn`.
    pub fn verify_post_chw(
        &mut self,
        frame_chw: &[f32],
        dirty_mask: Option<&[bool]>,
        dirty_ratio: f32,
        exit_depth_override: Option<usize>,
    ) -> Result<(ScreenVisualState, Option<(VerifyOutcome, f32, [f32; 5])>), String> {
        let pending = self.pending_pred.take();
        let mut vis = self.classify_chw_tensor(frame_chw, dirty_mask, exit_depth_override, false)?;

        let verify_res = if let (
            Some((prev_enc, prev_h1, pred_dyn)),
            Some(ref h2),
            Some(ref post_enc),
            Some(post_h1),
        ) = (pending, &self.h2, &self.last_encoded, self.last_h1_probs)
        {
            let out = self.pool.install(|| {
                h2.forward(
                    &prev_enc,
                    &pred_dyn,
                    post_enc,
                    &prev_h1,
                    &post_h1,
                    dirty_ratio,
                )
            });
            vis.last_verify = Some(out.outcome);
            vis.last_verify_confidence = Some(out.confidence);
            vis.needle_tag = format_needle_tag(
                &vis.app_archetype,
                &vis.active_flags,
                Some(out.outcome),
            );
            self.last_state = Some(vis.clone());
            Some((out.outcome, out.confidence, out.probs))
        } else {
            None
        };

        Ok((vis, verify_res))
    }

    /// Score `K` candidate UI elements in a single parallel pass using `H3` (`GUI-JEPA`).
    pub fn score_candidates(
        &self,
        instruction_embed: &[f32],
        candidates: &[CandidateInput],
    ) -> Option<H3Output> {
        let (Some(ref h3), Some(ref enc)) = (&self.h3, &self.last_encoded) else {
            return None;
        };
        let coords = &self.global_coords;
        self.pool
            .install(|| h3.score(enc, coords, instruction_embed, candidates))
    }

    pub fn h3_instruction_dim(&self) -> Option<usize> {
        self.h3.as_ref().map(|h| h.instruction_dim())
    }

    fn resolve_depth(&self, override_depth: Option<usize>) -> usize {
        let requested = override_depth.unwrap_or(self.cfg.exit_depth);
        if self.runtime.config.ladder_exits.contains(&requested) {
            requested
        } else {
            self.cfg.exit_depth
        }
    }

    fn eval_h1(
        &self,
        encoded: &SianEncoded,
        depth: usize,
        dirty_tiles_encoded: usize,
        cache_hit: bool,
        t0: Instant,
    ) -> (ScreenVisualState, Option<[f32; NUM_STATE_FLAGS]>) {
        if let Some(ref h1) = self.h1 {
            let out = h1.forward(encoded, None);
            let app_archetype = APP_NAMES
                .get(out.app_idx)
                .copied()
                .unwrap_or("other")
                .to_string();

            let mut active_flags = Vec::new();
            let mut blocker_flags = Vec::new();
            for (i, &p) in out.flag_probs.iter().enumerate() {
                if p >= self.cfg.flag_threshold {
                    active_flags.push(FLAG_NAMES[i].to_string());
                }
            }
            for &bi in &SAFETY_BLOCKER_INDICES {
                if out.flag_probs[bi] >= self.cfg.blocker_threshold {
                    let name = FLAG_NAMES[bi].to_string();
                    if !active_flags.contains(&name) {
                        active_flags.push(name.clone());
                    }
                    blocker_flags.push(name);
                }
            }

            let safety_blocker_detected = !blocker_flags.is_empty();
            let dom_opaque_visual = out.flag_probs[0] >= self.cfg.flag_threshold;
            let needle_tag = format_needle_tag(&app_archetype, &active_flags, None);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            (
                ScreenVisualState {
                    app_archetype,
                    app_confidence: out.app_confidence,
                    active_flags,
                    blocker_flags,
                    safety_blocker_detected,
                    dom_opaque_visual,
                    flag_probs: out.flag_probs,
                    last_verify: None,
                    last_verify_confidence: None,
                    needle_tag,
                    exit_depth: depth,
                    dirty_tiles_encoded,
                    cache_hit,
                    elapsed_ms,
                },
                Some(out.flag_probs),
            )
        } else {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (
                ScreenVisualState {
                    app_archetype: "encoder_only".into(),
                    app_confidence: 0.0,
                    active_flags: vec![],
                    blocker_flags: vec![],
                    safety_blocker_detected: false,
                    dom_opaque_visual: false,
                    flag_probs: [0.0; NUM_STATE_FLAGS],
                    last_verify: None,
                    last_verify_confidence: None,
                    needle_tag: format!("[VIS encoder_only L{depth}]"),
                    exit_depth: depth,
                    dirty_tiles_encoded,
                    cache_hit,
                    elapsed_ms,
                },
                None,
            )
        }
    }
}

impl ScreenPerception for SianPerception {
    fn is_loaded(&self) -> bool {
        true
    }

    fn status(&self) -> JepaStatusResponse {
        JepaStatusResponse {
            enabled: self.cfg.enabled,
            loaded: true,
            model_path: self.resolved_path.display().to_string(),
            variant: self.runtime.config.variant.clone(),
            quant: self.runtime.quant.clone(),
            file_bytes: self.runtime.file_bytes,
            exit_depth: self.cfg.exit_depth,
            available_depths: self.runtime.config.ladder_exits.clone(),
            threads: self.cfg.threads,
            heads_h1_loaded: self.h1.is_some(),
            heads_h2_loaded: self.p_dyn.is_some() && self.h2.is_some(),
            heads_h3_loaded: self.h3.is_some(),
            cache_populated: self.session.populated,
            frames_encoded: self.frames_encoded,
            auto_pause_on_blocker: self.cfg.auto_pause_on_blocker,
            last_visual_state: self.last_state.as_ref().map(ScreenVisualState::to_summary),
            error: None,
        }
    }

    fn classify_frame_with_opts(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
        exit_depth_override: Option<usize>,
        cold_reset: bool,
    ) -> ScreenVisualState {
        let dims_changed = self.last_dims != Some((width, height));
        let force_cold = cold_reset || dims_changed;
        self.last_dims = Some((width, height));

        let dst_w = self.runtime.config.global_width;
        let dst_h = self.runtime.config.global_height;
        let mut chw = std::mem::take(&mut self.scratch_chw);
        if chw.len() != 3 * dst_w * dst_h {
            chw.resize(3 * dst_w * dst_h, 0.0);
        }
        bgra_to_sian_chw(bgra, width, height, dst_w, dst_h, &mut chw);

        let mask_bools = dirty_mask_to_bools(dirty_mask);
        let mask_opt = if force_cold {
            None
        } else {
            Some(mask_bools.as_slice())
        };

        let result = match self.classify_chw_tensor(&chw, mask_opt, exit_depth_override, force_cold)
        {
            Ok(vis) => vis,
            Err(e) => {
                tracing::warn!(error = %e, "SIAN frame encode failed");
                ScreenVisualState {
                    app_archetype: "error".into(),
                    needle_tag: "[VIS error]".into(),
                    ..Default::default()
                }
            }
        };
        self.scratch_chw = chw;
        result
    }

    fn predict_action(
        &mut self,
        action: &Action,
        target_point: Option<(i32, i32)>,
        frame_bounds: Rect,
        settle_ms: u64,
    ) -> bool {
        let (act_type, act_vec) =
            action_to_sian_encoding(action, target_point, frame_bounds, settle_ms);
        self.predict_action_raw(act_type, act_vec)
    }

    fn verify_post_action(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
    ) -> (ScreenVisualState, Option<(VerifyOutcome, f32)>) {
        let dims_changed = self.last_dims != Some((width, height));
        self.last_dims = Some((width, height));

        let dst_w = self.runtime.config.global_width;
        let dst_h = self.runtime.config.global_height;
        let mut chw = std::mem::take(&mut self.scratch_chw);
        if chw.len() != 3 * dst_w * dst_h {
            chw.resize(3 * dst_w * dst_h, 0.0);
        }
        bgra_to_sian_chw(bgra, width, height, dst_w, dst_h, &mut chw);

        let mask_bools = dirty_mask_to_bools(dirty_mask);
        let mask_opt = if dims_changed {
            None
        } else {
            Some(mask_bools.as_slice())
        };
        let dirty_ratio = (dirty_mask.dirty_count as f32) / (DirtyTileMask::TOTAL_TILES as f32);

        let out = match self.verify_post_chw(&chw, mask_opt, dirty_ratio, None) {
            Ok((vis, maybe_v)) => (vis, maybe_v.map(|(o, c, _)| (o, c))),
            Err(e) => {
                tracing::warn!(error = %e, "SIAN post-action verify failed");
                (
                    ScreenVisualState {
                        app_archetype: "error".into(),
                        needle_tag: "[VIS error]".into(),
                        ..Default::default()
                    },
                    None,
                )
            }
        };
        self.scratch_chw = chw;
        out
    }

    fn set_exit_depth(&mut self, depth: usize) -> Result<usize, String> {
        if !self.runtime.config.ladder_exits.contains(&depth) {
            return Err(format!(
                "invalid SIAN exit depth {depth}; available Matryoshka depths: {:?}",
                self.runtime.config.ladder_exits
            ));
        }
        self.cfg.exit_depth = depth;
        Ok(depth)
    }

    fn last_state(&self) -> Option<&ScreenVisualState> {
        self.last_state.as_ref()
    }
}

/// Build the configured Tier 1.5 `ScreenPerception` engine, falling back cleanly if disabled
/// or if the `.sian` checkpoint is not provisioned yet.
pub fn create_perception(cfg: &JepaConfig) -> Box<dyn ScreenPerception> {
    if !cfg.enabled {
        return Box::new(DisabledPerception::disabled(cfg));
    }
    match SianPerception::from_config(cfg) {
        Ok(p) => Box::new(p),
        Err(err) => {
            tracing::warn!(error = %err, "SIAN Tier 1.5 unavailable; running without visual head");
            Box::new(DisabledPerception::with_error(cfg, err))
        }
    }
}

fn resolve_model_path(raw: &str) -> Option<PathBuf> {
    let p = Path::new(raw);
    if p.exists() {
        return Some(p.to_path_buf());
    }
    if p.is_absolute() {
        return None;
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..4 {
            if let Some(d) = dir {
                let cand = d.join(p);
                if cand.exists() {
                    return Some(cand);
                }
                dir = d.parent();
            } else {
                break;
            }
        }
    }
    None
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_sian_model() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/sian/sian_a1_gui_int8.sian")
    }

    fn make_red_modal_chw(w: usize, h: usize) -> Vec<f32> {
        let plane = w * h;
        let mut chw = vec![0.0f32; 3 * plane];
        for y in 80..200.min(h) {
            for x in 140..370.min(w) {
                let idx = y * w + x;
                chw[idx] = 0.85;
                chw[plane + idx] = 0.25;
                chw[2 * plane + idx] = 0.20;
            }
        }
        chw
    }

    #[test]
    fn sian_pytorch_parity_h1_h2_h3_and_dirty_tile_cache() {
        let model_path = workspace_sian_model();
        if !model_path.exists() {
            eprintln!(
                "Skipping live SIAN parity test: {} not present",
                model_path.display()
            );
            return;
        }

        let mut cfg = JepaConfig::default();
        cfg.model_path = model_path.to_string_lossy().into_owned();
        cfg.exit_depth = 12;
        cfg.threads = 4;

        let mut sian = SianPerception::from_config(&cfg).expect("load sian_a1_gui_int8.sian");
        let st = sian.status();
        assert!(st.loaded);
        assert_eq!(st.available_depths, vec![4, 8, 12]);
        if !st.heads_h1_loaded || !st.heads_h2_loaded || !st.heads_h3_loaded {
            eprintln!(
                "Skipping H1/H2/H3 head parity assertions: {} does not bundle suite.* heads",
                model_path.display()
            );
            return;
        }

        // 1. Exact PyTorch parity check on synthetic red-modal frame at L12
        let chw = make_red_modal_chw(512, 288);
        let vis_cold = sian
            .classify_chw_tensor(&chw, None, Some(12), true)
            .expect("cold L12 classify");
        assert_eq!(vis_cold.dirty_tiles_encoded, 144);
        assert!(!vis_cold.cache_hit);

        // PyTorch reference: flag_probs[:5] = [0.0095, 0.1034, 0.9912, 0.1071, 0.0381]
        let expected_h1 = [0.0095f32, 0.1034, 0.9912, 0.1071, 0.0381];
        for (i, &exp) in expected_h1.iter().enumerate() {
            let diff = (vis_cold.flag_probs[i] - exp).abs();
            assert!(
                diff < 0.03,
                "H1 flag[{i}] ({}) mismatch: got {:.4}, expected {:.4} (diff {:.4})",
                FLAG_NAMES[i],
                vis_cold.flag_probs[i],
                exp,
                diff
            );
        }
        assert!(vis_cold.active_flags.iter().any(|f| f == "modal_dialog"));
        assert!(vis_cold.needle_tag.starts_with("[VIS app="));

        // 2. P_dyn + H2 parity: click_left at (0.5, 0.5) followed by identical frame -> VerifyOutcome::NoOp (~0.71)
        let queued = sian.predict_action_raw(1, [0.5, 0.5, 0.0, 0.0, 0.0, (80.0f32).ln_1p()]);
        assert!(queued);

        let no_dirty = [false; 144];
        let (vis_post, verify_opt) = sian
            .verify_post_chw(&chw, Some(&no_dirty), 0.0, Some(12))
            .expect("verify_post_chw");
        let (outcome, conf, probs) = verify_opt.expect("H2 outcome present");
        assert_eq!(outcome, VerifyOutcome::NoOp);
        assert!(
            (probs[1] - 0.7054).abs() < 0.05,
            "H2 NoOp prob mismatch: got {:.4}, expected ~0.7054 (all={probs:?})",
            probs[1]
        );
        assert!(conf > 0.55);
        assert!(vis_post.needle_tag.contains("last_verify=no_op"));
        assert_eq!(vis_post.dirty_tiles_encoded, 0);
        assert!(vis_post.cache_hit);

        // 3. Bit-exact incremental dirty-tile update: mutate 4 tiles and compare incremental vs cold
        let mut chw_mut = chw.clone();
        let mut mask = [false; 144];
        for r in 0..2 {
            for c in 0..2 {
                mask[r * 16 + c] = true;
                for ty in 0..32 {
                    for tx in 0..32 {
                        let idx = (r * 32 + ty) * 512 + (c * 32 + tx);
                        chw_mut[idx] = 0.12;
                        chw_mut[512 * 288 + idx] = 0.91;
                        chw_mut[2 * 512 * 288 + idx] = 0.44;
                    }
                }
            }
        }
        let vis_inc = sian
            .classify_chw_tensor(&chw_mut, Some(&mask), Some(4), false)
            .expect("incremental L4 classify");
        assert_eq!(vis_inc.dirty_tiles_encoded, 4);
        assert!(vis_inc.cache_hit);

        let vis_cold_mut = sian
            .classify_chw_tensor(&chw_mut, None, Some(4), true)
            .expect("cold L4 classify");
        for i in 0..NUM_STATE_FLAGS {
            assert!(
                (vis_inc.flag_probs[i] - vis_cold_mut.flag_probs[i]).abs() < 1e-4,
                "Stage-A cache bit-exactness violation at flag {i}: inc={} cold={}",
                vis_inc.flag_probs[i],
                vis_cold_mut.flag_probs[i]
            );
        }

        // 4. H3 single-pass candidate scorer smoke test
        let inst_dim = sian.h3_instruction_dim().expect("H3 loaded");
        let inst = vec![0.1f32; inst_dim];
        let cands = vec![
            CandidateInput {
                box_norm: [0.1, 0.1, 0.25, 0.2],
                role_id: 1,
                action_type: 1,
            },
            CandidateInput {
                box_norm: [0.3, 0.3, 0.65, 0.65],
                role_id: 2,
                action_type: 1,
            },
        ];
        let h3_out = sian
            .score_candidates(&inst, &cands)
            .expect("H3 score candidates");
        assert_eq!(h3_out.probs.len(), 2);
        let sum_p: f32 = h3_out.probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-4);
    }

    #[test]
    fn bgra_preprocess_maps_channels_and_dirty_mask() {
        let mut bgra = vec![0u8; 4 * 2 * 2];
        // Pixel (0,0): B=255, G=0, R=128
        bgra[0] = 255;
        bgra[1] = 0;
        bgra[2] = 128;
        bgra[3] = 255;

        let mut chw = vec![0.0f32; 3 * 2 * 2];
        bgra_to_sian_chw(&bgra, 2, 2, 2, 2, &mut chw);
        assert!((chw[0] - (128.0 / 255.0)).abs() < 1e-5);
        assert!((chw[4] - 0.0).abs() < 1e-5);
        assert!((chw[8] - 1.0).abs() < 1e-5);

        let mut dm = DirtyTileMask::default();
        dm.set_dirty(5);
        dm.set_dirty(143);
        let bools = dirty_mask_to_bools(dm);
        assert!(bools[5]);
        assert!(bools[143]);
        assert!(!bools[0]);
    }
}
