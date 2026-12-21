//! Native Rust CPU inference for SIAN zero-decode GUI heads (`H1`, `P_dyn` + `H2`, `H3`, `H4`).
//!
//! Loads optional `suite.*` tensors directly from standard `SIANBIN1` `.sian` archives without
//! requiring any fork of `external/SIAN/runtime/sian-rt`.

use eh_core::{Action, MouseButton, Rect};
use sian_rt::format::{SianArchive, SianModelConfig};
use sian_rt::ops::{
    compute_rope_2d, gqa_attention, linear_sgemm, monarch_linear, qk_norm_and_rope_inplace,
    sigmoid, silu, zero_centered_rmsnorm,
};
use sian_rt::SianEncoded;

use crate::VerifyOutcome;

pub const NUM_STATE_FLAGS: usize = 10;
pub const NUM_APP_ARCHETYPES: usize = 10;
pub const NUM_VERIFY_CLASSES: usize = 5;

pub const FLAG_NAMES: [&str; NUM_STATE_FLAGS] = [
    "dom_opaque",
    "loading_spinner",
    "modal_dialog",
    "dropdown_menu",
    "login_or_credential",
    "captcha_or_mfa",
    "uac_elevation",
    "error_toast",
    "video_or_game",
    "text_input_focused",
];

/// Indices inside `FLAG_NAMES` that trigger mandatory safety-blocker gating.
pub const SAFETY_BLOCKER_INDICES: [usize; 3] = [4, 5, 6];

pub const APP_NAMES: [&str; NUM_APP_ARCHETYPES] = [
    "browser",
    "code_editor",
    "terminal",
    "file_manager",
    "doc_sheet",
    "chat_mail",
    "creative_canvas",
    "media_game",
    "os_settings",
    "other",
];

pub const VERIFY_NAMES: [&str; NUM_VERIFY_CLASSES] = [
    "ok_expected",
    "no_op",
    "still_loading",
    "unexpected_modal_or_blocker",
    "error_state",
];

fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s += x * x;
    }
    s.sqrt()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt().max(1e-8) * nb.sqrt().max(1e-8))
}

// =============================================================================
// H1: Calibrated Multi-Label Screen-State, Safety-Blocker & App-Archetype Head
// =============================================================================

#[derive(Debug, Clone)]
pub struct H1Output {
    pub flag_probs: [f32; NUM_STATE_FLAGS],
    pub app_probs: [f32; NUM_APP_ARCHETYPES],
    pub app_idx: usize,
    pub app_confidence: f32,
}

pub struct H1StateHead {
    dim: usize,
    norm_eps: f32,
    dom_meta_dim: usize,
    dom_proj_dim: usize,
    hidden_dim: usize,
    dom_proj_w: Vec<f32>,
    dom_proj_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    norm_w: Vec<f32>,
    flag_head_w: Vec<f32>,
    flag_head_b: Vec<f32>,
    app_head_w: Vec<f32>,
    app_head_b: Vec<f32>,
    flag_temp: [f32; NUM_STATE_FLAGS],
    app_temp: f32,
}

impl H1StateHead {
    pub fn try_load(ar: &mut SianArchive, dim: usize, norm_eps: f32) -> Option<Self> {
        if !ar.tensors.contains_key("suite.h1.fc1.weight") {
            return None;
        }
        let dom_proj = ar.take("suite.h1.dom_proj.weight").ok()?;
        let dom_proj_b = ar.take("suite.h1.dom_proj.bias").ok()?.data;
        let fc1 = ar.take("suite.h1.fc1.weight").ok()?;
        let fc1_b = ar.take("suite.h1.fc1.bias").ok()?.data;
        let norm_w = ar.take("suite.h1.norm.weight").ok()?.data;
        let flag_head_w = ar.take("suite.h1.flag_head.weight").ok()?.data;
        let flag_head_b = ar.take("suite.h1.flag_head.bias").ok()?.data;
        let app_head_w = ar.take("suite.h1.app_head.weight").ok()?.data;
        let app_head_b = ar.take("suite.h1.app_head.bias").ok()?.data;
        let flag_log_temp = ar.take("suite.h1.flag_log_temp").ok()?.data;
        let app_log_temp = ar.take("suite.h1.app_log_temp").ok()?.data;

        if dom_proj.shape.len() != 2 || fc1.shape.len() != 2 {
            return None;
        }
        let dom_proj_dim = dom_proj.shape[0];
        let dom_meta_dim = dom_proj.shape[1];
        let hidden_dim = fc1.shape[0];

        let mut flag_temp = [1.0f32; NUM_STATE_FLAGS];
        for i in 0..NUM_STATE_FLAGS.min(flag_log_temp.len()) {
            flag_temp[i] = flag_log_temp[i].exp().clamp(0.1, 10.0);
        }
        let app_temp = app_log_temp
            .first()
            .copied()
            .unwrap_or(0.0)
            .exp()
            .clamp(0.1, 10.0);

        Some(Self {
            dim,
            norm_eps,
            dom_meta_dim,
            dom_proj_dim,
            hidden_dim,
            dom_proj_w: dom_proj.data,
            dom_proj_b,
            fc1_w: fc1.data,
            fc1_b,
            norm_w,
            flag_head_w,
            flag_head_b,
            app_head_w,
            app_head_b,
            flag_temp,
            app_temp,
        })
    }

    pub fn forward(&self, enc: &SianEncoded, dom_meta: Option<&[f32]>) -> H1Output {
        let d = self.dim;
        let n_reg = enc.registers.len() / d;
        let n_tiles = enc.global_tokens.len() / d;

        let reg_state = &enc.registers[0..d];
        let reg_layout_idx = if n_reg > 2 { 2 } else { n_reg.saturating_sub(1) };
        let reg_layout = &enc.registers[reg_layout_idx * d..(reg_layout_idx + 1) * d];

        let mut glob_mean = vec![0.0f32; d];
        let mut glob_max = vec![f32::NEG_INFINITY; d];
        if n_tiles > 0 {
            let inv_t = 1.0 / (n_tiles as f32);
            for tile in enc.global_tokens.chunks_exact(d) {
                for j in 0..d {
                    let v = tile[j];
                    glob_mean[j] += v;
                    if v > glob_max[j] {
                        glob_max[j] = v;
                    }
                }
            }
            for v in glob_mean.iter_mut() {
                *v *= inv_t;
            }
        } else {
            glob_max.fill(0.0);
        }

        let mut dom_in = vec![0.0f32; self.dom_meta_dim];
        if let Some(meta) = dom_meta {
            let n = meta.len().min(self.dom_meta_dim);
            dom_in[..n].copy_from_slice(&meta[..n]);
        }
        let mut dom_feat = vec![0.0f32; self.dom_proj_dim];
        linear_sgemm(
            &dom_in,
            &self.dom_proj_w,
            Some(&self.dom_proj_b),
            1,
            self.dom_meta_dim,
            self.dom_proj_dim,
            &mut dom_feat,
        );
        for v in dom_feat.iter_mut() {
            *v = silu(*v);
        }

        let in_dim = 4 * d + self.dom_proj_dim;
        let mut feat = Vec::with_capacity(in_dim);
        feat.extend_from_slice(reg_state);
        feat.extend_from_slice(reg_layout);
        feat.extend_from_slice(&glob_mean);
        feat.extend_from_slice(&glob_max);
        feat.extend_from_slice(&dom_feat);

        let mut fc1_out = vec![0.0f32; self.hidden_dim];
        linear_sgemm(
            &feat,
            &self.fc1_w,
            Some(&self.fc1_b),
            1,
            in_dim,
            self.hidden_dim,
            &mut fc1_out,
        );
        let mut h = vec![0.0f32; self.hidden_dim];
        zero_centered_rmsnorm(&fc1_out, &self.norm_w, self.norm_eps, &mut h);
        for v in h.iter_mut() {
            *v = silu(*v);
        }

        let mut flag_logits = [0.0f32; NUM_STATE_FLAGS];
        linear_sgemm(
            &h,
            &self.flag_head_w,
            Some(&self.flag_head_b),
            1,
            self.hidden_dim,
            NUM_STATE_FLAGS,
            &mut flag_logits,
        );
        let mut flag_probs = [0.0f32; NUM_STATE_FLAGS];
        for i in 0..NUM_STATE_FLAGS {
            flag_probs[i] = sigmoid(flag_logits[i] / self.flag_temp[i]);
        }

        let mut app_logits = [0.0f32; NUM_APP_ARCHETYPES];
        linear_sgemm(
            &h,
            &self.app_head_w,
            Some(&self.app_head_b),
            1,
            self.hidden_dim,
            NUM_APP_ARCHETYPES,
            &mut app_logits,
        );
        for v in app_logits.iter_mut() {
            *v /= self.app_temp;
        }
        softmax_inplace(&mut app_logits);

        let mut app_idx = 0usize;
        let mut app_conf = -1.0f32;
        for (i, &p) in app_logits.iter().enumerate() {
            if p > app_conf {
                app_conf = p;
                app_idx = i;
            }
        }

        H1Output {
            flag_probs,
            app_probs: app_logits,
            app_idx,
            app_confidence: app_conf.max(0.0),
        }
    }
}

// =============================================================================
// P_dyn: 2-Layer SAN Residual Action-Dynamics Predictor
// =============================================================================

struct DynBlockMonarch {
    norm2: Vec<f32>,
    down_r: Vec<f32>,
    down_l: Vec<f32>,
    up_r: Vec<f32>,
    up_l: Vec<f32>,
    res_gate_mlp: Vec<f32>,
    b1: usize,
    b2: usize,
}

struct DynBlockWeights {
    norm1: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w_g: Option<Vec<f32>>,
    res_gate_attn: Option<Vec<f32>>,
    monarch: Option<DynBlockMonarch>,
}

#[derive(Debug, Clone)]
pub struct DynamicsPredRt {
    pub pred_registers: Vec<f32>,
    pub pred_global: Vec<f32>,
}

pub struct DynamicsPredictorRt {
    dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    rope_coord_scale: f32,
    norm_eps: f32,
    action_type_vocab: usize,
    action_type_embed: Vec<f32>, // [vocab, dim]
    action_cont_w: Vec<f32>,     // [dim, 6]
    action_cont_b: Vec<f32>,     // [dim]
    action_norm_w: Vec<f32>,     // [dim]
    blocks: Vec<DynBlockWeights>,
    out_norm_w: Vec<f32>,
    delta_proj_w: Vec<f32>,
}

impl DynamicsPredictorRt {
    pub fn try_load(ar: &mut SianArchive, cfg: &SianModelConfig) -> Option<Self> {
        if !ar
            .tensors
            .contains_key("suite.dynamics_predictor.delta_proj.weight")
        {
            return None;
        }
        let act_emb = ar
            .take("suite.dynamics_predictor.action_type_embed.weight")
            .ok()?;
        if act_emb.shape.len() != 2 {
            return None;
        }
        let action_type_vocab = act_emb.shape[0];
        let action_cont_w = ar
            .take("suite.dynamics_predictor.action_cont_proj.weight")
            .ok()?
            .data;
        let action_cont_b = ar
            .take("suite.dynamics_predictor.action_cont_proj.bias")
            .ok()?
            .data;
        let action_norm_w = ar
            .take("suite.dynamics_predictor.action_norm.weight")
            .ok()?
            .data;
        let out_norm_w = ar
            .take("suite.dynamics_predictor.out_norm.weight")
            .ok()?
            .data;
        let delta_proj_w = ar
            .take("suite.dynamics_predictor.delta_proj.weight")
            .ok()?
            .data;

        let mut blocks = Vec::new();
        let mut idx = 0usize;
        while ar
            .tensors
            .contains_key(&format!("suite.dynamics_predictor.blocks.{idx}.norm1.weight"))
        {
            let p = format!("suite.dynamics_predictor.blocks.{idx}");
            let norm1 = ar.take(&format!("{p}.norm1.weight")).ok()?.data;
            let w_q = ar.take(&format!("{p}.attn.w_q.weight")).ok()?.data;
            let w_k = ar.take(&format!("{p}.attn.w_k.weight")).ok()?.data;
            let w_v = ar.take(&format!("{p}.attn.w_v.weight")).ok()?.data;
            let w_o = ar.take(&format!("{p}.attn.w_o.weight")).ok()?.data;
            let q_norm = ar.take(&format!("{p}.attn.q_norm.weight")).ok()?.data;
            let k_norm = ar.take(&format!("{p}.attn.k_norm.weight")).ok()?.data;
            let w_g = ar.take(&format!("{p}.attn.w_g.weight")).ok().map(|t| t.data);
            let res_gate_attn = ar
                .take(&format!("{p}.res_gate_attn"))
                .ok()
                .map(|t| t.data);

            let monarch = if ar.tensors.contains_key(&format!("{p}.mlp.down.blk_r")) {
                Some(DynBlockMonarch {
                    norm2: ar.take(&format!("{p}.norm2.weight")).ok()?.data,
                    down_r: ar.take(&format!("{p}.mlp.down.blk_r")).ok()?.data,
                    down_l: ar.take(&format!("{p}.mlp.down.blk_l")).ok()?.data,
                    up_r: ar.take(&format!("{p}.mlp.up.blk_r")).ok()?.data,
                    up_l: ar.take(&format!("{p}.mlp.up.blk_l")).ok()?.data,
                    res_gate_mlp: ar.take(&format!("{p}.res_gate_mlp")).ok()?.data,
                    b1: cfg.monarch_block_size,
                    b2: cfg.dim / cfg.monarch_block_size.max(1),
                })
            } else {
                None
            };

            blocks.push(DynBlockWeights {
                norm1,
                w_q,
                w_k,
                w_v,
                w_o,
                q_norm,
                k_norm,
                w_g,
                res_gate_attn,
                monarch,
            });
            idx += 1;
        }

        if blocks.is_empty() {
            return None;
        }

        Some(Self {
            dim: cfg.dim,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads.min(cfg.num_heads),
            head_dim: cfg.head_dim(),
            rope_theta: cfg.rope_theta,
            rope_coord_scale: cfg.rope_coord_scale,
            norm_eps: cfg.norm_eps,
            action_type_vocab,
            action_type_embed: act_emb.data,
            action_cont_w,
            action_cont_b,
            action_norm_w,
            blocks,
            out_norm_w,
            delta_proj_w,
        })
    }

    pub fn predict(
        &self,
        enc: &SianEncoded,
        global_coords: &[[f32; 2]],
        roi_coords: &[[f32; 2]],
        action_type: usize,
        action_vec: [f32; 6],
    ) -> DynamicsPredRt {
        let d = self.dim;
        let n_reg = enc.registers.len() / d;
        let n_global = enc.global_tokens.len() / d;
        let n_all = enc.n_tokens;
        let n_seq = n_all + 1;

        // Encode action conditioning token e(a_t)
        let at_idx = action_type.min(self.action_type_vocab.saturating_sub(1));
        let emb_row = &self.action_type_embed[at_idx * d..(at_idx + 1) * d];
        let mut act_raw = vec![0.0f32; d];
        linear_sgemm(
            &action_vec,
            &self.action_cont_w,
            Some(&self.action_cont_b),
            1,
            6,
            d,
            &mut act_raw,
        );
        for j in 0..d {
            act_raw[j] += emb_row[j];
        }
        let mut act_tok = vec![0.0f32; d];
        zero_centered_rmsnorm(&act_raw, &self.action_norm_w, self.norm_eps, &mut act_tok);
        let act_coord = [action_vec[0].clamp(0.0, 1.0), action_vec[1].clamp(0.0, 1.0)];

        let mut x = Vec::with_capacity(n_seq * d);
        x.extend_from_slice(&enc.all_tokens);
        x.extend_from_slice(&act_tok);

        let mut coords = Vec::with_capacity(n_seq);
        let mut is_spatial = Vec::with_capacity(n_seq);
        for _ in 0..n_reg {
            coords.push([0.0f32, 0.0f32]);
            is_spatial.push(false);
        }
        coords.extend_from_slice(&global_coords[..n_global.min(global_coords.len())]);
        is_spatial.extend(std::iter::repeat(true).take(n_global));
        coords.extend_from_slice(roi_coords);
        is_spatial.extend(std::iter::repeat(true).take(roi_coords.len()));
        coords.push(act_coord);
        is_spatial.push(true);

        let (cos, sin) = compute_rope_2d(
            &coords,
            &is_spatial,
            self.head_dim,
            self.rope_theta,
            self.rope_coord_scale,
        );

        let kv_dim = self.num_kv_heads * self.head_dim;
        let mut x_norm = vec![0.0f32; n_seq * d];
        let mut q = vec![0.0f32; n_seq * d];
        let mut k = vec![0.0f32; n_seq * kv_dim];
        let mut v = vec![0.0f32; n_seq * kv_dim];
        let mut proj_o = vec![0.0f32; n_seq * d];
        let mut gate_buf = vec![0.0f32; n_seq * d];

        for blk in &self.blocks {
            zero_centered_rmsnorm(&x, &blk.norm1, self.norm_eps, &mut x_norm);
            linear_sgemm(&x_norm, &blk.w_q, None, n_seq, d, d, &mut q);
            linear_sgemm(&x_norm, &blk.w_k, None, n_seq, d, kv_dim, &mut k);
            linear_sgemm(&x_norm, &blk.w_v, None, n_seq, d, kv_dim, &mut v);

            qk_norm_and_rope_inplace(
                &mut q,
                &blk.q_norm,
                &cos,
                &sin,
                n_seq,
                self.num_heads,
                self.head_dim,
                self.norm_eps,
            );
            qk_norm_and_rope_inplace(
                &mut k,
                &blk.k_norm,
                &cos,
                &sin,
                n_seq,
                self.num_kv_heads,
                self.head_dim,
                self.norm_eps,
            );

            let mut attn = gqa_attention(
                &q,
                &k,
                &v,
                n_seq,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            );

            if let Some(ref w_g) = blk.w_g {
                linear_sgemm(&x_norm, w_g, None, n_seq, d, d, &mut gate_buf);
                for i in 0..attn.len() {
                    attn[i] *= silu(gate_buf[i]);
                }
            }

            linear_sgemm(&attn, &blk.w_o, None, n_seq, d, d, &mut proj_o);

            if let Some(ref rg) = blk.res_gate_attn {
                for t in 0..n_seq {
                    let row = &mut x[t * d..(t + 1) * d];
                    let delta = &proj_o[t * d..(t + 1) * d];
                    for j in 0..d {
                        row[j] += sigmoid(rg[j]) * delta[j];
                    }
                }
            } else {
                for i in 0..x.len() {
                    x[i] += proj_o[i];
                }
            }

            if let Some(ref m) = blk.monarch {
                zero_centered_rmsnorm(&x, &m.norm2, self.norm_eps, &mut x_norm);
                monarch_linear(&x_norm, &m.down_r, &m.down_l, n_seq, m.b1, m.b2, &mut gate_buf);
                for val in gate_buf.iter_mut() {
                    *val = silu(*val);
                }
                monarch_linear(&gate_buf, &m.up_r, &m.up_l, n_seq, m.b1, m.b2, &mut proj_o);
                for t in 0..n_seq {
                    let row = &mut x[t * d..(t + 1) * d];
                    let delta = &proj_o[t * d..(t + 1) * d];
                    for j in 0..d {
                        row[j] += sigmoid(m.res_gate_mlp[j]) * delta[j];
                    }
                }
            }
        }

        // Strip trailing action token & apply residual delta
        let stripped = &x[..n_all * d];
        let mut normed = vec![0.0f32; n_all * d];
        zero_centered_rmsnorm(stripped, &self.out_norm_w, self.norm_eps, &mut normed);
        let mut delta = vec![0.0f32; n_all * d];
        linear_sgemm(&normed, &self.delta_proj_w, None, n_all, d, d, &mut delta);

        let mut pred = vec![0.0f32; n_all * d];
        for i in 0..pred.len() {
            pred[i] = enc.all_tokens[i] + delta[i];
        }

        let reg_end = n_reg * d;
        let glob_end = (n_reg + n_global) * d;
        DynamicsPredRt {
            pred_registers: pred[..reg_end].to_vec(),
            pred_global: pred[reg_end..glob_end].to_vec(),
        }
    }
}

// =============================================================================
// H2: Latency-Hidden Post-Action Transition Verifier
// =============================================================================

#[derive(Debug, Clone)]
pub struct H2Output {
    pub outcome: VerifyOutcome,
    pub confidence: f32,
    pub pred_cos_sim: f32,
    pub probs: [f32; NUM_VERIFY_CLASSES],
}

pub struct H2VerifyHead {
    dim: usize,
    norm_eps: f32,
    in_dim: usize,
    hidden_dim: usize,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    norm_w: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

impl H2VerifyHead {
    pub fn try_load(ar: &mut SianArchive, dim: usize, norm_eps: f32) -> Option<Self> {
        if !ar.tensors.contains_key("suite.h2.fc1.weight") {
            return None;
        }
        let fc1 = ar.take("suite.h2.fc1.weight").ok()?;
        if fc1.shape.len() != 2 {
            return None;
        }
        let hidden_dim = fc1.shape[0];
        let in_dim = fc1.shape[1];
        let fc1_b = ar.take("suite.h2.fc1.bias").ok()?.data;
        let norm_w = ar.take("suite.h2.norm.weight").ok()?.data;
        let out_w = ar.take("suite.h2.out.weight").ok()?.data;
        let out_b = ar.take("suite.h2.out.bias").ok()?.data;

        Some(Self {
            dim,
            norm_eps,
            in_dim,
            hidden_dim,
            fc1_w: fc1.data,
            fc1_b,
            norm_w,
            out_w,
            out_b,
        })
    }

    pub fn forward(
        &self,
        prev: &SianEncoded,
        pred: &DynamicsPredRt,
        post: &SianEncoded,
        prev_h1_probs: &[f32; NUM_STATE_FLAGS],
        post_h1_probs: &[f32; NUM_STATE_FLAGS],
        dirty_ratio: f32,
    ) -> H2Output {
        let d = self.dim;
        let n_reg = prev.registers.len() / d;
        let reg_idx = if n_reg > 1 { 1 } else { 0 };
        let z_prev = &prev.registers[reg_idx * d..(reg_idx + 1) * d];
        let z_hat = &pred.pred_registers[reg_idx * d..(reg_idx + 1) * d];
        let z_obs = &post.registers[reg_idx * d..(reg_idx + 1) * d];

        let n_tiles = prev.global_tokens.len() / d;
        let mut mean_tile_delta = vec![0.0f32; d];
        let mut max_tile_delta = vec![0.0f32; d];
        let mut l2_pred_obs_sum = 0.0f32;
        let mut l2_obs_prev_sum = 0.0f32;

        for t in 0..n_tiles {
            let off = t * d;
            let p_prev = &prev.global_tokens[off..off + d];
            let p_pred = &pred.pred_global[off..off + d];
            let p_post = &post.global_tokens[off..off + d];

            let mut sq_po = 0.0f32;
            let mut sq_op = 0.0f32;
            for j in 0..d {
                let d_po = p_pred[j] - p_post[j];
                let d_op = p_post[j] - p_prev[j];
                sq_po += d_po * d_po;
                sq_op += d_op * d_op;
                mean_tile_delta[j] += d_op;
                let a = d_op.abs();
                if a > max_tile_delta[j] {
                    max_tile_delta[j] = a;
                }
            }
            l2_pred_obs_sum += sq_po.sqrt();
            l2_obs_prev_sum += sq_op.sqrt();
        }
        let inv_t = if n_tiles > 0 { 1.0 / (n_tiles as f32) } else { 0.0 };
        for v in mean_tile_delta.iter_mut() {
            *v *= inv_t;
        }
        let l2_pred_obs = l2_pred_obs_sum * inv_t;
        let l2_obs_prev = l2_obs_prev_sum * inv_t;
        let cos_pred_obs = cosine_sim(z_hat, z_obs);

        let mut feat = Vec::with_capacity(self.in_dim);
        feat.extend_from_slice(&[cos_pred_obs, l2_pred_obs, l2_obs_prev, dirty_ratio]);
        for j in 0..d {
            feat.push(z_hat[j] - z_obs[j]);
        }
        for j in 0..d {
            feat.push(z_obs[j] - z_prev[j]);
        }
        feat.extend_from_slice(&mean_tile_delta);
        feat.extend_from_slice(&max_tile_delta);
        for i in 0..NUM_STATE_FLAGS {
            feat.push(post_h1_probs[i] - prev_h1_probs[i]);
        }

        let mut fc1_out = vec![0.0f32; self.hidden_dim];
        linear_sgemm(
            &feat,
            &self.fc1_w,
            Some(&self.fc1_b),
            1,
            self.in_dim,
            self.hidden_dim,
            &mut fc1_out,
        );
        let mut h = vec![0.0f32; self.hidden_dim];
        zero_centered_rmsnorm(&fc1_out, &self.norm_w, self.norm_eps, &mut h);
        for v in h.iter_mut() {
            *v = silu(*v);
        }

        let mut probs = [0.0f32; NUM_VERIFY_CLASSES];
        linear_sgemm(
            &h,
            &self.out_w,
            Some(&self.out_b),
            1,
            self.hidden_dim,
            NUM_VERIFY_CLASSES,
            &mut probs,
        );
        softmax_inplace(&mut probs);

        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
        }

        H2Output {
            outcome: verify_idx_to_outcome(best_idx),
            confidence: best_p.max(0.0),
            pred_cos_sim: cos_pred_obs,
            probs,
        }
    }
}

pub fn verify_idx_to_outcome(idx: usize) -> VerifyOutcome {
    match idx {
        0 => VerifyOutcome::OkExpected,
        1 => VerifyOutcome::NoOp,
        2 => VerifyOutcome::StillLoading,
        3 => VerifyOutcome::UnexpectedModalOrBlocker,
        4 => VerifyOutcome::ErrorState,
        _ => VerifyOutcome::Unavailable,
    }
}

pub fn verify_outcome_name(outcome: VerifyOutcome) -> &'static str {
    match outcome {
        VerifyOutcome::OkExpected => "ok_expected",
        VerifyOutcome::NoOp => "no_op",
        VerifyOutcome::StillLoading => "still_loading",
        VerifyOutcome::UnexpectedModalOrBlocker => "unexpected_modal_or_blocker",
        VerifyOutcome::ErrorState => "error_state",
        VerifyOutcome::Unavailable => "unavailable",
    }
}

// =============================================================================
// H3: Single-Pass Batched Candidate Action Scorer (GUI-JEPA)
// =============================================================================

#[derive(Debug, Clone)]
pub struct CandidateInput {
    pub box_norm: [f32; 4], // [x0, y0, x1, y1] in [0, 1]
    pub role_id: usize,
    pub action_type: usize,
}

#[derive(Debug, Clone)]
pub struct H3Output {
    pub probs: Vec<f32>,
    pub best_idx: usize,
    pub top1_prob: f32,
    pub margin: f32,
    pub should_escalate: bool,
}

pub struct H3CandidateScorer {
    dim: usize,
    norm_eps: f32,
    role_vocab: usize,
    action_vocab: usize,
    inst_dim: usize,
    temp: f32,
    box_proj_w: Vec<f32>,
    box_proj_b: Vec<f32>,
    role_embed: Vec<f32>,
    action_embed: Vec<f32>,
    q_proj_w: Vec<f32>,
    k_proj_w: Vec<f32>,
    v_proj_w: Vec<f32>,
    spatial_coord_proj_w: Vec<f32>,
    norm_cand_w: Vec<f32>,
    fuse_fc1_w: Vec<f32>,
    fuse_fc1_b: Vec<f32>,
    fuse_gate_w: Vec<f32>,
    fuse_gate_b: Vec<f32>,
    fuse_norm_w: Vec<f32>,
    fuse_out_w: Vec<f32>,
    inst_proj_w: Vec<f32>,
}

impl H3CandidateScorer {
    pub fn try_load(ar: &mut SianArchive, dim: usize, norm_eps: f32) -> Option<Self> {
        if !ar.tensors.contains_key("suite.h3.box_proj.weight") {
            return None;
        }
        let box_proj_w = ar.take("suite.h3.box_proj.weight").ok()?.data;
        let box_proj_b = ar.take("suite.h3.box_proj.bias").ok()?.data;
        let role_t = ar.take("suite.h3.role_embed.weight").ok()?;
        let act_t = ar.take("suite.h3.action_embed.weight").ok()?;
        let inst_t = ar.take("suite.h3.inst_proj.weight").ok()?;
        if role_t.shape.len() != 2 || act_t.shape.len() != 2 || inst_t.shape.len() != 2 {
            return None;
        }
        let q_proj_w = ar.take("suite.h3.q_proj.weight").ok()?.data;
        let k_proj_w = ar.take("suite.h3.k_proj.weight").ok()?.data;
        let v_proj_w = ar.take("suite.h3.v_proj.weight").ok()?.data;
        let spatial_coord_proj_w = ar.take("suite.h3.spatial_coord_proj.weight").ok()?.data;
        let norm_cand_w = ar.take("suite.h3.norm_cand.weight").ok()?.data;
        let fuse_fc1_w = ar.take("suite.h3.fuse_fc1.weight").ok()?.data;
        let fuse_fc1_b = ar.take("suite.h3.fuse_fc1.bias").ok()?.data;
        let fuse_gate_w = ar.take("suite.h3.fuse_gate.weight").ok()?.data;
        let fuse_gate_b = ar.take("suite.h3.fuse_gate.bias").ok()?.data;
        let fuse_norm_w = ar.take("suite.h3.fuse_norm.weight").ok()?.data;
        let fuse_out_w = ar.take("suite.h3.fuse_out.weight").ok()?.data;
        let log_temp = ar.take("suite.h3.log_temp").ok()?.data;
        let temp = log_temp
            .first()
            .copied()
            .unwrap_or(0.07f32.ln())
            .exp()
            .clamp(0.01, 2.0);

        Some(Self {
            dim,
            norm_eps,
            role_vocab: role_t.shape[0],
            action_vocab: act_t.shape[0],
            inst_dim: inst_t.shape[1],
            temp,
            box_proj_w,
            box_proj_b,
            role_embed: role_t.data,
            action_embed: act_t.data,
            q_proj_w,
            k_proj_w,
            v_proj_w,
            spatial_coord_proj_w,
            norm_cand_w,
            fuse_fc1_w,
            fuse_fc1_b,
            fuse_gate_w,
            fuse_gate_b,
            fuse_norm_w,
            fuse_out_w,
            inst_proj_w: inst_t.data,
        })
    }

    pub fn instruction_dim(&self) -> usize {
        self.inst_dim
    }

    pub fn score(
        &self,
        enc: &SianEncoded,
        global_coords: &[[f32; 2]],
        instruction_embed: &[f32],
        candidates: &[CandidateInput],
    ) -> Option<H3Output> {
        let k_cnt = candidates.len();
        if k_cnt == 0 || instruction_embed.len() != self.inst_dim {
            return None;
        }
        let d = self.dim;
        let n_reg = enc.registers.len() / d;
        let n_vis = enc.global_tokens.len() / d;
        if n_vis == 0 || global_coords.len() < n_vis {
            return None;
        }

        let mut geom = Vec::with_capacity(k_cnt * 4);
        let mut centers = Vec::with_capacity(k_cnt);
        for c in candidates {
            let [x0, y0, x1, y1] = c.box_norm;
            let cx = 0.5 * (x0 + x1);
            let cy = 0.5 * (y0 + y1);
            let lw = (x1 - x0).max(1e-4).ln();
            let lh = (y1 - y0).max(1e-4).ln();
            geom.extend_from_slice(&[cx, cy, lw, lh]);
            centers.push([cx, cy]);
        }

        let mut cand_q_base = vec![0.0f32; k_cnt * d];
        linear_sgemm(
            &geom,
            &self.box_proj_w,
            Some(&self.box_proj_b),
            k_cnt,
            4,
            d,
            &mut cand_q_base,
        );
        for (i, c) in candidates.iter().enumerate() {
            let rid = c.role_id.min(self.role_vocab.saturating_sub(1));
            let aid = c.action_type.min(self.action_vocab.saturating_sub(1));
            let r_row = &self.role_embed[rid * d..(rid + 1) * d];
            let a_row = &self.action_embed[aid * d..(aid + 1) * d];
            let dst = &mut cand_q_base[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] += r_row[j] + a_row[j];
            }
        }

        let mut vis_crd_flat = Vec::with_capacity(n_vis * 2);
        for crd in &global_coords[..n_vis] {
            vis_crd_flat.push(crd[0]);
            vis_crd_flat.push(crd[1]);
        }
        let mut coord_proj = vec![0.0f32; n_vis * d];
        linear_sgemm(
            &vis_crd_flat,
            &self.spatial_coord_proj_w,
            None,
            n_vis,
            2,
            d,
            &mut coord_proj,
        );
        let mut vis_key_in = vec![0.0f32; n_vis * d];
        for i in 0..vis_key_in.len() {
            vis_key_in[i] = enc.global_tokens[i] + coord_proj[i];
        }

        let mut cand_normed = vec![0.0f32; k_cnt * d];
        zero_centered_rmsnorm(&cand_q_base, &self.norm_cand_w, self.norm_eps, &mut cand_normed);
        let mut q = vec![0.0f32; k_cnt * d];
        let mut k = vec![0.0f32; n_vis * d];
        let mut val = vec![0.0f32; n_vis * d];
        linear_sgemm(&cand_normed, &self.q_proj_w, None, k_cnt, d, d, &mut q);
        linear_sgemm(&vis_key_in, &self.k_proj_w, None, n_vis, d, d, &mut k);
        linear_sgemm(&enc.global_tokens, &self.v_proj_w, None, n_vis, d, d, &mut val);

        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let mut r_k = vec![0.0f32; k_cnt * d];
        let mut logits_row = vec![0.0f32; n_vis];
        for i in 0..k_cnt {
            let qi = &q[i * d..(i + 1) * d];
            let [cx, cy] = centers[i];
            for t in 0..n_vis {
                let kt = &k[t * d..(t + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += qi[j] * kt[j];
                }
                let du = cx - global_coords[t][0];
                let dv = cy - global_coords[t][1];
                logits_row[t] = dot * inv_sqrt_d - 6.0 * (du * du + dv * dv);
            }
            softmax_inplace(&mut logits_row);
            let out_row = &mut r_k[i * d..(i + 1) * d];
            for t in 0..n_vis {
                let w = logits_row[t];
                let vt = &val[t * d..(t + 1) * d];
                for j in 0..d {
                    out_row[j] += w * vt[j];
                }
            }
        }

        let layout_idx = if n_reg > 2 { 2 } else { 0 };
        let z_layout = &enc.registers[layout_idx * d..(layout_idx + 1) * d];

        let mut fused_in = Vec::with_capacity(k_cnt * 3 * d);
        for i in 0..k_cnt {
            fused_in.extend_from_slice(&r_k[i * d..(i + 1) * d]);
            fused_in.extend_from_slice(z_layout);
            fused_in.extend_from_slice(&cand_q_base[i * d..(i + 1) * d]);
        }

        let mut f_fc1 = vec![0.0f32; k_cnt * d];
        let mut f_gate = vec![0.0f32; k_cnt * d];
        linear_sgemm(
            &fused_in,
            &self.fuse_fc1_w,
            Some(&self.fuse_fc1_b),
            k_cnt,
            3 * d,
            d,
            &mut f_fc1,
        );
        linear_sgemm(
            &fused_in,
            &self.fuse_gate_w,
            Some(&self.fuse_gate_b),
            k_cnt,
            3 * d,
            d,
            &mut f_gate,
        );
        for i in 0..f_fc1.len() {
            f_fc1[i] *= silu(f_gate[i]);
        }
        let mut f_norm = vec![0.0f32; k_cnt * d];
        zero_centered_rmsnorm(&f_fc1, &self.fuse_norm_w, self.norm_eps, &mut f_norm);
        let mut c_k = vec![0.0f32; k_cnt * d];
        linear_sgemm(&f_norm, &self.fuse_out_w, None, k_cnt, d, d, &mut c_k);

        let mut q_inst = vec![0.0f32; d];
        linear_sgemm(
            instruction_embed,
            &self.inst_proj_w,
            None,
            1,
            self.inst_dim,
            d,
            &mut q_inst,
        );
        let qn = l2_norm(&q_inst).max(1e-8);
        for v in q_inst.iter_mut() {
            *v /= qn;
        }

        let mut probs = vec![0.0f32; k_cnt];
        for i in 0..k_cnt {
            let ci = &c_k[i * d..(i + 1) * d];
            let cn = l2_norm(ci).max(1e-8);
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += (ci[j] / cn) * q_inst[j];
            }
            probs[i] = dot / self.temp;
        }
        softmax_inplace(&mut probs);

        let mut best_idx = 0usize;
        let mut top1 = -1.0f32;
        let mut top2 = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > top1 {
                top2 = top1.max(0.0);
                top1 = p;
                best_idx = i;
            } else if p > top2 {
                top2 = p;
            }
        }
        let margin = (top1 - top2).max(0.0);
        let should_escalate = top1 < 0.72 || margin < 0.25;

        Some(H3Output {
            probs,
            best_idx,
            top1_prob: top1.max(0.0),
            margin,
            should_escalate,
        })
    }
}

// =============================================================================
// H4 Visual Tag Formatter & Action Encoding Helper
// =============================================================================

/// H4: Format H1 + optional H2 outcome into `< 15` compact text tokens for Needle / Bonsai / Tier 3.
pub fn format_needle_tag(
    app_archetype: &str,
    active_flags: &[String],
    last_verify: Option<VerifyOutcome>,
) -> String {
    let flags_str = if active_flags.is_empty() {
        "none".to_string()
    } else {
        active_flags.join(",")
    };
    match last_verify {
        Some(v) if v != VerifyOutcome::Unavailable => {
            format!(
                "[VIS app={} flags={} last_verify={}]",
                app_archetype,
                flags_str,
                verify_outcome_name(v)
            )
        }
        _ => format!("[VIS app={} flags={}]", app_archetype, flags_str),
    }
}

/// Convert a canonical Event Horizon `Action` + resolved point into SIAN's `(action_type_idx, action_vec[6])`.
///
/// `action_type_idx`: 0=noop, 1=click_left, 2=click_right, 3=double_click, 4=scroll_down,
/// 5=scroll_up, 6=type_text, 7=key_chord, 8=press_enter, 9=press_esc, 10=focus_window, 11=drag.
/// `action_vec`: `[u_a, v_a, dx, dy, has_text, log1p_dt_ms]`.
pub fn action_to_sian_encoding(
    action: &Action,
    target_point: Option<(i32, i32)>,
    frame_bounds: Rect,
    settle_ms: u64,
) -> (usize, [f32; 6]) {
    let fw = frame_bounds.w.max(1) as f32;
    let fh = frame_bounds.h.max(1) as f32;
    let norm_pt = |pt: (i32, i32)| -> (f32, f32) {
        let u = ((pt.0 - frame_bounds.x) as f32 / fw).clamp(0.0, 1.0);
        let v = ((pt.1 - frame_bounds.y) as f32 / fh).clamp(0.0, 1.0);
        (u, v)
    };
    let (u, v) = target_point.map(norm_pt).unwrap_or((0.5, 0.5));
    let log_dt = (settle_ms as f32).ln_1p();

    match action {
        Action::Press { .. } => (1, [u, v, 0.0, 0.0, 0.0, log_dt]),
        Action::SetValue { text, .. } => (
            6,
            [u, v, 0.0, 0.0, if text.is_empty() { 0.0 } else { 1.0 }, log_dt],
        ),
        Action::PointerClick {
            x,
            y,
            button,
            count,
        } => {
            let (cu, cv) = norm_pt((*x, *y));
            let at = match (button, *count) {
                (MouseButton::Right, _) => 2,
                (_, c) if c >= 2 => 3,
                _ => 1,
            };
            (at, [cu, cv, 0.0, 0.0, 0.0, log_dt])
        }
        Action::PointerMove { x, y } => {
            let (cu, cv) = norm_pt((*x, *y));
            (11, [cu, cv, 0.0, 0.0, 0.0, log_dt])
        }
        Action::PointerMoveRel { dx, dy } => {
            let ndx = (*dx as f32 / fw).clamp(-1.0, 1.0);
            let ndy = (*dy as f32 / fh).clamp(-1.0, 1.0);
            (11, [u, v, ndx, ndy, 0.0, log_dt])
        }
        Action::PointerDrag {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } => {
            let (cu, cv) = norm_pt((*from_x, *from_y));
            let ndx = ((*to_x - *from_x) as f32 / fw).clamp(-1.0, 1.0);
            let ndy = ((*to_y - *from_y) as f32 / fh).clamp(-1.0, 1.0);
            (11, [cu, cv, ndx, ndy, 0.0, log_dt])
        }
        Action::Scroll { dx, dy, at, .. } => {
            let (su, sv) = at.map(norm_pt).unwrap_or((u, v));
            let at_idx = if *dy >= 0 { 4 } else { 5 };
            (
                at_idx,
                [
                    su,
                    sv,
                    (*dx as f32 * 0.1).clamp(-1.0, 1.0),
                    (*dy as f32 * 0.1).clamp(-1.0, 1.0),
                    0.0,
                    log_dt,
                ],
            )
        }
        Action::TypeText { text } => (
            6,
            [u, v, 0.0, 0.0, if text.is_empty() { 0.0 } else { 1.0 }, log_dt],
        ),
        Action::KeyChord { keys } => {
            let at_idx = if keys.len() == 1 {
                match keys[0].to_ascii_lowercase().as_str() {
                    "enter" | "return" => 8,
                    "esc" | "escape" => 9,
                    _ => 7,
                }
            } else {
                7
            };
            (at_idx, [u, v, 0.0, 0.0, 0.0, log_dt])
        }
        Action::KeyHold { .. } => (7, [u, v, 0.0, 0.0, 0.0, log_dt]),
        Action::FocusWindow { .. }
        | Action::WindowControl { .. }
        | Action::LaunchApp { .. } => (10, [0.5, 0.5, 0.0, 0.0, 0.0, log_dt]),
        Action::Wait { .. }
        | Action::Escalate { .. }
        | Action::AskUser { .. }
        | Action::Complete { .. } => (0, [0.5, 0.5, 0.0, 0.0, 0.0, log_dt]),
    }
}
