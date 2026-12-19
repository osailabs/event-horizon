# 08 — SIAN / EH-JEPA: Simple Image Attention Network Design Spec

> **Status:** Architectural & mathematical design spec.
> **Upstream Repository:** Developed standalone at [`https://github.com/osailabs/SIAN.git`](https://github.com/osailabs/SIAN.git) and pulled into Event Horizon as a git submodule (wrapped by `crates/eh-jepa/`) when needed.

Existing GUI vision pipelines are far too slow and heavy for "speed of thought" local control:
- **Modular parsers (e.g., OmniParser v2):** YOLO detection + Florence-2/BLIP-2 captioning costs **`~600–800 ms/frame`** on high-end GPUs *before* the decision model even runs.
- **Autoregressive VLMs (e.g., UI-TARS, ShowUI):** Decode text/JSON action tokens sequentially per step, spending hundreds of milliseconds to seconds per action.

**`SIAN` (Simple Image Attention Network)** trained under **`EH-JEPA` (Event Horizon Joint-Embedding Predictive Architecture)** solves desktop screen perception by fusing four research foundations into one `< 5 MB` INT8 CPU-native architecture:

1. **Simple Attention Networks (Cactus Compute, 2026):** Strip dense $4\times$ feed-forward layers (which consume ~2/3 of ViT parameters and memory bandwidth), stabilize deep attention stacks with **QK-Norm** + **zero-centered RMSNorm** + **residual write gates**, and test lightweight channel-mixing alternatives (elementwise output gating & Needle-3-style **Monarch/Hadamard micro-MLPs**) plus **Matryoshka layer laddering**.
2. **LeJEPA + SIGReg (Balestriero & LeCun, Nov 2025):** Self-supervised latent prediction regularized toward an isotropic Gaussian $\mathcal{N}(0, I_d)$ via the linear-time **Sketched Epps–Pulley test**—completely eliminating brittle EMA momentum teachers and stop-gradient collapse heuristics, while remaining provably compatible with compact Conv-hybrid backbones.
3. **UI-JEPA & GUI-JEPA (Apple 2024; GUI-JEPA 2026):** Action- and region-conditioned latent prediction + single-pass batched candidate action scoring with **zero autoregressive token decoding**.
4. **Desktop-Native Dual-Scale Exact Tile Caching:** Align a $16\times 9$ macro-tile grid **1-to-1** with `eh-os`'s perceptual-hash dirty-tile bitmask (`[u64; 3]`), combined with native-resolution **foveated ROI crops** in a single continuous 2D normalized RoPE coordinate frame.

---

## 1. End-to-End Architecture

```mermaid
flowchart TB
    subgraph OS["eh-os Zero-Copy Frame Ring"]
        Global["Global Frame (512x288, 16x9 = 144 macro-tiles of 32x32)"]
        Dirty["Dirty-Tile Bitmask ([u64; 3], 144 bits)"]
        ROI["Foveated Native ROI Crop(s) (128x128 around cursor / focus / dirty bbox)"]
    end

    subgraph StageA["Stage A — Exact-Cacheable Local Visual Front-End (~0.35M params)"]
        Stem["Shared Tiny Conv Stem (~92K params, stride 16, nonlinear edges/glyphs/icons)"]
        TileProj["Quadrant-Preserving Tile Merge (2x2x192 -> d=256)"]
        Cache[("L2-Resident Clean Tile Cache\n[144 x 256] = 147 KB")]
        RoiProj["ROI Patch Projector (192 -> d=256, 8x8 = 64 tokens)"]
    end

    subgraph StageB["Stage B — Global SIAN Stack (12L, d=256, GQA 8:2, 2D Axial RoPE)"]
        Regs["4 Global Register Tokens\n[STATE, DYN, LAYOUT, SCRATCH]"]
        L4["Layers 1..4 (Fast Exit: < 3 ms CPU)"]
        L8["Layers 5..8 (Verify Exit: < 5 ms CPU)"]
        L12["Layers 9..12 (Full Exit: < 10 ms CPU)"]
        Regs --> L4 --> L8 --> L12
    end

    subgraph Heads["Zero-Decode Heads (Single Forward Pass)"]
        H1["H1: State & Blocker Classifier\n(modal, captcha, login, uac, opaque, loading)"]
        H2["H2: Action Verifier via P_dyn(z_t, a_t)\n(ok, no_op, loading, unexpected_modal, error)"]
        H3["H3: GUI-JEPA Candidate Scorer\n(batched argmax over <= 64 #N/ROI candidates)"]
        H4["H4: Compact Visual Tags -> Needle / SAN\n(< 15 text tokens)"]
    end

    Global --> Stem
    Dirty -. "Encode ONLY dirty tiles" .-> Stem
    Stem --> TileProj --> Cache --> L4
    ROI --> Stem --> RoiProj --> L4
    L4 -. "Watchdog exit" .-> H1
    L8 -. "Fast verify exit" .-> H2
    L12 --> H1
    L12 --> H2
    L12 --> H3
    H1 --> H4
    H2 --> H4
```

### Key Design Solve: Exact Dirty-Tile Caching Without Stale-KV Drift

A naive multi-layer bidirectional transformer **cannot** cache layerwise `K/V` tensors for unchanged tiles cleanly past layer 1: because clean tiles attend to dirty tiles in layer 1, their layer-2 representations change, making cached `K/V` in layers `2..L` stale.

`SIAN` resolves this cleanly with a **Two-Stage Split**:
1. **Stage A (Tile-Local Conv Stem + Quadrant Merge):** Runs strictly inside each $32\times 32$ macro-tile (zero cross-tile bleed). Therefore, clean tiles are **100% bit-for-bit identical** across frames and are read straight from a **147 KB L2-resident cache** (`[144, 256]`). Only dirty tiles execute the conv stem (~10% of tiles on typical desktop interactions $\rightarrow$ **10× Stage-A speedup**).
   - *Optional ablation (`Stem-Halo`):* If ablations show tile-edge seam sensitivity on small elements straddling a $32\times 32$ boundary, run continuous convolutions with a **1-tile halo dilation** of the `16×9` dirty bitmask—still 100% mathematically exact!
2. **Stage B (Global SIAN Stack on Compact Sequence):** Operates on only **`N = 144 (global) + 64 (ROI) + 4 (registers) = 212 tokens`** (vs 576+ flat patches $\rightarrow$ **~7.4× less quadratic attention FLOPs**). Running Stage B fresh over all 212 tokens takes **`~1.0–1.5 GFLOPs` (~3–6 ms on CPU)** with **zero stale-KV approximation error**, so every global tile immediately reflects localized UI changes.

---

## 2. Exact Tensor Shapes & Component Specifications

### 2.1 Dual-Scale Tokenization & Continuous 2D Coordinate Frame

| Stream | Input Resolution | Patch Stride | Output Tokens | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Global (`G`)** | $512 \times 288$ (aspect-preserving, mult. of 32) | $32 \times 32$ macro-tile ($2\times 2$ sub-patches of $16\times 16$) | **$144$** ($16 \times 9$) | Whole-screen layout, modals, sidebars, toasts, app archetype, dirty-mask 1-to-1 match |
| **Foveated ROI (`R`)** | $128 \times 128$ native px (0, 1, or 2 crops: cursor, focused element, dirty centroid) | $16 \times 16$ native patch (conv RF $\approx 28\times 28$ px) | **$64$** per ROI ($8 \times 8$) | Crisp 12–16 px toolbar icons, tiny checkboxes, small text, exact click targets |
| **Registers (`REG`)** | Learned parameters | — | **$4$** | `[REG_STATE]`, `[REG_DYN]`, `[REG_LAYOUT]`, `[REG_SCRATCH]` (prevents attention-sink corruption in FFN-free stacks) |

**Continuous 2D Axial RoPE + Scale Conditioning:**
- Every visual token $i$ carries its exact **normalized window/screen center** $(u_i, v_i) \in [0, 1]^2$ and **log spatial scale** $s_i = (\log w_i, \log h_i)$ (where $w_i, h_i$ are normalized box width/height on the full frame).
- Inside each attention head ($d_h = 32$), split channels in half:
  - Dims `[0..16)`: 1D rotary embedding driven by continuous horizontal position $u_i \cdot \theta_k$.
  - Dims `[16..32)`: 1D rotary embedding driven by continuous vertical position $v_i \cdot \theta_k$.
  - Register tokens receive **identity rotation** (position-agnostic global hubs).
- Add a lightweight **Scale + Stream Embedding** before Stage B:
  $$x_i^{(0)} = \text{Proj}(f_{\text{stem}}(\text{patch}_i)) + W_s [\log w_i, \log h_i]^\top + e_{\text{stream}}(i)$$
- **Why this matters:** A native-resolution ROI patch hovering over global tile $(r, c)$ lands at the **exact same continuous $(u, v)$ coordinates** in RoPE space, giving natural cross-scale alignment across arbitrary aspect ratios (16:9, 16:10, ultrawide, portrait, resized windows) without aspect distortion.

### 2.2 Stage A — Shared Tiny Conv Stem (~92K params)

Why a conv stem before FFN-free attention? Raw RGB patches require local nonlinear feature extraction (edges, borders, font strokes, icon corners) that pure linear patch projection + convex-hull attention cannot fabricate cleanly.

| Layer | Spec | Out Shape (32×32 Global Tile) | Out Shape (128×128 ROI) | Params |
| :--- | :--- | :--- | :--- | :--- |
| Stem-1 | `Conv2d(3 -> 48, k=3, s=2, p=1)` + `RMSNorm2d` + `SiLU` | `[48, 16, 16]` | `[48, 64, 64]` | `1,344` |
| Stem-2 | `DWConv(48, k=3, s=2)` + `PW(48 -> 96)` + Res `DW-PW(96 -> 96)` + `SiLU` | `[96, 8, 8]` | `[96, 32, 32]` | `15,312` |
| Stem-3 | `DWConv(96, k=3, s=2)` + `PW(96 -> 160)` + Res `DW-PW(160 -> 160)` + `SiLU` | `[160, 4, 4]` | `[160, 16, 16]` | `43,584` |
| Stem-4 | `DWConv(160, k=3, s=2)` + `PW(160 -> 192)` + `RMSNorm2d` + `SiLU` | `[192, 2, 2]` | `[192, 8, 8]` | `32,352` |
| **Global Merge** | Flatten $2\times 2$ quadrants (`768 -> d=256`) + `RMSNorm` | `[1, 256]` (×144 tiles) | — | `196,864` |
| **ROI Proj** | `Linear(192 -> d=256)` + `RMSNorm` | — | `[64, 256]` | `49,408` |

> **Quadrant preservation:** Flattening the $2\times 2$ grid (`4 × 192 = 768 -> 256`) instead of average-pooling preserves which sub-quadrant inside each $32\times 32$ tile contains a UI edge, button, or text line.

### 2.3 Stage B — The SIAN Block & A0–A3 Ablation Ladder

Let $X^{(l)} \in \mathbb{R}^{N \times d}$ with default **SIAN-Small** dimensions: $d = 256$, $L = 12$ layers, $H_q = 8$ query heads, $H_{kv} = 2$ KV heads (4:1 GQA), $d_h = 32$. (**SIAN-Base** scales cleanly to $d = 384$, $H_q = 12$, $H_{kv} = 3$, $d_h = 32$.)

Every block begins with **Zero-Centered Pre-RMSNorm** (Cactus Needle 3 / Gemma) and **QK-Normalized 2D-RoPE GQA** (required per Cactus's SAN study to stabilize deep FFN-free training):

$$\tilde{X} = \frac{X^{(l)}}{\sqrt{\frac{1}{d}\|X^{(l)}\|_2^2 + \epsilon}} \odot (1 + \gamma^{(l)}), \qquad \gamma^{(l)}_{\text{init}} = 0$$

$$Q = \text{RoPE}_{2\text{D}}\!\left(\text{RMSNorm}_Q(\tilde{X} W_q),\, u, v\right), \quad K = \text{RoPE}_{2\text{D}}\!\left(\text{RMSNorm}_K(\tilde{X} W_k),\, u, v\right), \quad V = \tilde{X} W_v$$

$$A = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}}\right) V$$

Because pure attention outputs lie inside the convex hull of value vectors, we test **four exact block variants** in a controlled ablation ladder (identical stem, tokenization, registers, and LeJEPA+SIGReg objective):

| Variant | Block Update Equation | Rationale |
| :--- | :--- | :--- |
| **A0 — Pure `SIAN`** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot (A W_o)$ | Exact Cactus SAN principle: zero FFN, per-head scalar residual write gate ($\sigma(g_{\text{init}}) \approx 0.15$). Also benchmark **A0-Deep (`24L`)** to test Cactus's depth-reallocation theorem on vision. |
| **A1 — Gated `SIAN`** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot \left((A \odot \text{SiLU}(\tilde{X} W_g)) W_o\right)$ | Zero FFN, but multiplicative elementwise gating breaks the convex-hull limitation inside every layer at only $+d^2$ params/layer (also test low-rank $r=64$ gate). |
| **A2 — Monarch `SIAN`** | $X_{\text{mid}} = X^{(l)} + \sigma(g_1^{(l)}) \odot (A W_o)$<br>$X^{(l+1)} = X_{\text{mid}} + \sigma(g_2^{(l)}) \odot M_{\text{up}}\!\left(\text{SiLU}(M_{\text{down}}\,\text{RMSNorm}_0(X_{\text{mid}}))\right)$ | Directly inspired by **Needle 3's Hadamard/Monarch MLP**: Kronecker block factors ($b = \sqrt{d} = 16$, $16\times 16$ blocks) cost only **`16.4K` params/layer** (**32× smaller** than a $4\times$ SwiGLU FFN) while restoring nonlinear channel mixing. |
| **A3 — Control `ViT-Tiny`** | Standard Attention + $4\times$ SwiGLU FFN ($d_{\text{ff}} = 688$) | Controlled baseline at both **matched params (`5L`)** and **matched depth (`12L`)** to verify whether A0/A1/A2 actually dominate the latency–accuracy Pareto frontier. |

**Selection Rule:** Ship the **fastest variant on the Pareto frontier** that stays within `<= 1.0%` macro-F1 / Top-1 of A3 on unseen-app icon, blocker, and candidate-grounding probes. Never drop FFNs on faith if A1 or A2 decisively beats A0 on subtle `16×16` icon discrimination.

### 2.4 Exact Parameter, Memory & FLOP Budgets (`d = 256`, `N = 212` tokens)

| Model Variant | Backbone Params | INT8 Weight Size | Cold Frame FLOPs (Global+ROI) | Incremental FLOPs (10% dirty tiles) | Est. CPU Latency (INT8, 4–8 cores) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A0 — Pure `SIAN` (12L)** | `2.33M` | `~2.4 MB` | `2.13 GFLOPs` | `1.53 GFLOPs` (`0.60` @ 4L exit) | `~10 ms` cold / `~3–6 ms` incr |
| **A0-Deep — Pure `SIAN` (24L)** | `4.31M` | `~4.4 MB` | `3.51 GFLOPs` | `2.91 GFLOPs` | `~16 ms` cold / `~11 ms` incr |
| **A1 — Gated `SIAN` (12L)** | `3.11M` | `~3.2 MB` | `2.46 GFLOPs` | `1.86 GFLOPs` (`0.71` @ 4L exit) | `~11 ms` cold / `~4–7 ms` incr |
| **A2 — Monarch `SIAN` (12L)** | `2.53M` | `~2.6 MB` | `2.21 GFLOPs` | `1.61 GFLOPs` (`0.63` @ 4L exit) | `~10 ms` cold / `~3–6 ms` incr |
| **A3 — Control `ViT-Tiny` (5L, param-matched)** | `4.30M` | `~4.4 MB` | `2.65 GFLOPs` | `2.05 GFLOPs` | `~12 ms` cold / `~8 ms` incr |
| **A3 — Control `ViT-Tiny` (12L, depth-matched)** | `9.83M` | `~10.0 MB` | `5.31 GFLOPs` | `4.71 GFLOPs` | `~25 ms` cold / `~21 ms` incr |
| *SIAN-Base (`d=384`, 12L A1/A2, optional GPU/12GB)* | `~5.1–6.8M` | `~5.2–7.0 MB` | `~4.4–5.1 GFLOPs` | `~3.4–4.0 GFLOPs` | `~2–4 ms` iGPU/dGPU |

> **Matryoshka Layer Laddering (borrowed from Needle 3):** During training, supervise auxiliary exit heads at **layers `L = 4`, `L = 8`, and `L = 12`** (`0.15 / 0.25 / 0.60` loss weighting). One single deployed `.ehjepa` binary dynamically slices depth at runtime: **4L** (`< 3 ms`) for always-on safety/blocker watching, **8L** (`< 5 ms`) for live action verification, and **12L** (`< 10 ms`) for ambiguous candidate scoring.

---

## 3. Self-Supervised Training Objective (`EH-JEPA` with LeJEPA + SIGReg)

`EH-JEPA` trains a **single shared encoder $f_\theta$** with **no EMA momentum teacher** and **no stop-gradient heuristics**, combining three loss terms:

$$\mathcal{L}_{\text{pretrain}} = (1 - \lambda)\left(\mathcal{L}_{\text{spatial}} + \beta\,\mathcal{L}_{\text{dyn}}\right) + \lambda\,\mathcal{L}_{\text{SIGReg}}$$

with default starting weights $\lambda \in [0.02, 0.05]$ and $\beta = 1.0$ (swept cleanly in Stage 1).

### 3.1 Axis 1 — UI-Aware Masked Spatial Prediction ($\mathcal{L}_{\text{spatial}}$)
- Given frame $I_t$, generate **UI-biased rectangular block masks** covering `40–60%` of the $16\times 9$ global tiles (sampling mask centers proportionally to Sobel/edge energy so the model predicts actual buttons/text/dialogs rather than flat desktop wallpaper).
- Encode visible context tiles with $f_\theta$ $\rightarrow Z_{\text{ctx}}$, and full unmasked view (plus paired multi-crop / ROI view) with the same $f_\theta$ $\rightarrow Z_{\text{tgt}}$.
- A **training-only 4-layer SAN Spatial Predictor** $g_\phi$ (`~0.66M` params, discarded at inference) takes $Z_{\text{ctx}}$ concatenated with learnable `[MASK]` query tokens stamped with the masked tiles' 2D RoPE coordinates $(u_m, v_m)$ and predicts target latents $\hat{Z}_m$:
  $$\mathcal{L}_{\text{spatial}} = \frac{1}{|M|} \sum_{m \in M} \text{SmoothL1}\!\left(\hat{z}_m,\, z_m\right)$$

### 3.2 Axis 2 — Dirty-Weighted Action Dynamics Prediction ($\mathcal{L}_{\text{dyn}}$)
Desktop screens are 85–95% static after a single action—a naive uniform MSE dynamics loss lets the predictor cheat by predicting identity ($\hat{Z}_{t+1} \approx Z_t$). `EH-JEPA` fixes this with **residual prediction + dirty-tile upweighting**:
- Given a transition triple $(I_t, a_t, I_{t+1})$:
  - Encode action $a_t = (\text{type}, u_a, v_a, \Delta x, \Delta y, \text{has\_text}, \log(1 + \Delta t_{\text{ms}}))$ into a single **action token** $e(a_t) \in \mathbb{R}^d$ stamped with **2D RoPE at the action's exact screen coordinate $(u_a, v_a)$**.
  - A **2-layer SAN Dynamics Predictor** $P_\psi$ (`~0.35M` params, **kept at inference for `H2`**) predicts the **latent delta**:
    $$\hat{Z}_{t+1} = Z_t + \Delta_\psi(Z_t, e(a_t))$$
  - Loss weights dirty tiles $4\times$ higher than clean tiles, plus global `[REG_DYN]` alignment:
    $$\mathcal{L}_{\text{dyn}} = \left\|\hat{z}_{t+1}^{\text{dyn}} - z_{t+1}^{\text{dyn}}\right\|_2^2 + \frac{1}{\sum_i w_i} \sum_{i=1}^{N} w_i \left\|\hat{z}_{t+1, i} - z_{t+1, i}\right\|_2^2, \qquad w_i = \begin{cases} 4.0 & i \in \text{dirty}(I_t, I_{t+1}) \\ 1.0 & \text{otherwise} \end{cases}$$

### 3.3 Axis 3 — SIGReg (Sketched Isotropic Gaussian Regularization)
Per Balestriero & LeCun (LeJEPA, Nov 2025), force encoder embeddings $Z \in \mathbb{R}^{B \times d}$ toward $\mathcal{N}(0, I_d)$ via the 1D Epps–Pulley characteristic-function test across $M$ random unit projections $u_1, \dots, u_M \sim \text{Unif}(\mathcal{S}^{d-1})$:

$$\mathcal{L}_{\text{SIGReg}}(Z) = \frac{1}{M} \sum_{m=1}^{M} \sum_{k=1}^{K} \omega_k \left[\left(\frac{1}{B}\sum_{n=1}^{B}\cos(t_k s_{m,n}) - e^{-t_k^2 / 2}\right)^2 + \left(\frac{1}{B}\sum_{n=1}^{B}\sin(t_k s_{m,n})\right)^2\right], \qquad s_{m,n} = \langle z_n, u_m \rangle$$

**Exact Implementation Rules (Avoid Silent Training Bugs):**
- **Global batch gather:** Always `all_gather` embeddings across GPUs (or keep effective batch $B \ge 256$) *before* computing empirical characteristic functions so Epps–Pulley variance is low.
- **Apply at both scales:** Compute $\mathcal{L}_{\text{SIGReg}}$ on global register embeddings (`[B, d]`) **and** randomly subsampled spatial tile tokens (`[B * 16, d]`) so neither global nor spatial representations undergo dimensional collapse.
- **Quadrature constants:** $K = 17$ uniform knots $t_k \in [0, 3.0]$ with trapezoidal weights scaled by Gaussian frequency window $w(t) = e^{-t^2/2}$, $M = 512$–$1024$ slices resampled every step.

```python
# Reference PyTorch SIGReg (Epps-Pulley over M random unit projections)
def sigreg_loss(z: torch.Tensor, num_slices: int = 512, num_knots: int = 17, t_max: float = 3.0) -> torch.Tensor:
    # z: [B, D] (gathered across distributed ranks if DDP)
    B, D = z.shape
    dirs = torch.randn(D, num_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    s = z @ dirs                                                   # [B, M]

    t = torch.linspace(0.0, t_max, num_knots, device=z.device, dtype=z.dtype)
    dt = t_max / (num_knots - 1)
    weights = torch.full_like(t, dt)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    phi_gauss = torch.exp(-0.5 * t * t)                            # [K]
    w_kernel = phi_gauss * weights                                 # Gaussian weight * trapz

    # Characteristic function evaluated on [B, M, K] -> mean over B
    angles = s.unsqueeze(-1) * t                                   # [B, M, K]
    ecf_real = angles.cos().mean(dim=0)                            # [M, K]
    ecf_imag = angles.sin().mean(dim=0)                            # [M, K]

    diff_sq = (ecf_real - phi_gauss).square() + ecf_imag.square()  # [M, K]
    # Factor of 2 for symmetric negative half-line (-t_max, 0)
    return (2.0 * (diff_sq * w_kernel).sum(dim=-1)).mean() * B
```

---

## 4. Downstream Zero-Decode Heads (`H1`–`H4`)

All four heads run in a **single forward pass** with zero autoregressive token decoding:

### 4.1 `H1` — Screen-State & Safety Blocker Classifier (`< 0.2 ms`)
- **Input:** `[REG_STATE; REG_LAYOUT]` ($2d = 512$) + optional 8 cheap OS metadata scalars (`log1p(dom_count)`, `has_password_node`, `dirty_tile_ratio`, `is_fullscreen`, `dpi_scale`, etc., projected to 32 dims).
- **Architecture:** `Linear(544 -> 128) + SiLU + Linear(128 -> C_flags + C_app)`.
- **Outputs (temperature-calibrated):**
  - **10 multi-label flags (sigmoid):** `dom_opaque`, `loading_spinner`, `modal_dialog`, `dropdown_menu`, `login_or_credential`, `captcha_or_mfa`, `uac_elevation`, `error_toast`, `video_or_game`, `text_input_focused`.
  - **10 app archetypes (softmax):** `browser`, `code_editor`, `terminal`, `file_manager`, `doc_sheet`, `chat_mail`, `creative_canvas`, `media_game`, `os_settings`, `other`.
- **Safety calibration:** Loss uses class-balanced focal loss; `captcha_or_mfa`, `login_or_credential`, and `uac_elevation` thresholds are calibrated for **`< 1%` false-negative rate** on held-out unseen apps, wiring straight into `eh-safety` hard blockers.

### 4.2 `H2` — Latency-Hidden Action-Outcome Verifier (`< 1 ms` head, ~3–5 ms incremental encode)
- **Latency-hiding execution schedule:**
  1. Immediately after `OsBackend::inject(a_t)` fires—*while* waiting through `post_action_settle_ms` (`50–120 ms`)—run $P_\psi(Z_t, e(a_t)) \rightarrow \hat{Z}_{t+1}$. Its latency is **completely hidden** inside the OS UI settle window!
  2. Once `frame_{t+1}` arrives, incrementally encode only dirty tiles ($\sim 3\text{–}5\text{ ms}$) to obtain $Z_{t+1}$.
  3. Feed compact verification features into a 2-layer MLP (`< 0.2 ms`):
     $$v_{\text{ver}} = \left[\cos(\hat{z}_{t+1}^{\text{dyn}}, z_{t+1}^{\text{dyn}}),\; \|\hat{z}_{t+1}^{\text{roi}} - z_{t+1}^{\text{roi}}\|_2,\; \|z_{t+1}^{\text{roi}} - z_t^{\text{roi}}\|_2,\; \text{dirty\_ratio},\; (\hat{z}_{t+1}^{\text{dyn}} - z_{t+1}^{\text{dyn}}),\; (\text{H1}_{t+1} - \text{H1}_t)\right]$$
- **Output (5-way calibrated softmax):** `ok_expected` | `no_op` | `still_loading` | `unexpected_modal_or_blocker` | `error_state`.

### 4.3 `H3` — GUI-JEPA Candidate Action Scorer (Tier 1.5, `< 1 ms` for 64 candidates)
- **Candidate generation:**
  - When UI DOM is available: `#1..#K` visible interactive elements (`K <= 64`) with normalized boxes $(u_k, v_k, w_k, h_k)$ + role IDs.
  - When `dom_opaque == true`: fast CPU edge/connected-component region proposals or cursor-neighborhood grid anchors (no YOLO required).
- **Single-pass batched scoring:**
  1. Extract per-candidate visual feature $r_k \in \mathbb{R}^d$ via single-head coordinate cross-attention from box query `Linear([u_k, v_k, log w_k, log h_k, role_id])` into `Z_t` (reuses `Z_t` K/V once across all $K$ candidates).
  2. Transform `[r_k, z_t^{\text{layout}}, e(\text{action\_type}_k, u_k, v_k)]` through a 2-layer gated scorer $Q_\omega$ (`~0.25M` params) in one parallel `[K, d]` batch $\rightarrow C \in \mathbb{R}^{K \times d}$.
  3. Embed user instruction $q_{\text{inst}} \in \mathbb{R}^d$ using **Whistle's encoder embedding or Needle's pooled prompt representation** (zero extra text-encoder weights!).
  4. Score all $K$ candidates simultaneously:
     $$s_k = \frac{\langle \text{norm}(c_k),\, \text{norm}(W_{\text{inst}} q_{\text{inst}})\rangle}{\tau}$$
  5. **Abstain/escalate gate:** Execute $\arg\max_k s_k$ **only if** calibrated $p_{\max} \ge \tau_{\text{prob}}$ **and** top-1/top-2 margin $s_{(1)} - s_{(2)} \ge \tau_{\text{margin}}$; otherwise escalate cleanly to Tier 2 (Ternary Bonsai 2.5 27B) with the top-5 candidate IDs attached.

### 4.4 `H4` — Compact Visual Tag Bridge to Needle / SAN
Serializes `H1` + `H2` into `< 15` text tokens prepended to Needle's `#N` DOM context:
```text
[VIS app=browser flags=modal_dialog,loading_spinner last_verify=ok_expected]
```
Needle stays a pure-text, ultra-fast FFN-free tool router while gaining real-time pixel awareness.

---

## 5. Data Flywheel & Training Recipe (`osailabs/SIAN`)

### 5.1 Three-Tier Data Strategy (Strict Unseen-App Splits!)
All train/val/test splits are partitioned **strictly by application family & website domain**—never randomly by frame index—to eliminate layout leakage.

1. **Tier A — Deterministic Synthetic Desktop Transition Engine (Zero-Cost Ground Truth):**
   - Headless Playwright (Chromium) + Electron + native Win32/GTK UI test harnesses interacting with diverse local/web apps across Light/Dark themes and 100%/150%/200% DPI.
   - Records exact `(frame_t, dirty_mask, action_a, frame_{t+1}, ui_dom_t, ui_dom_{t+1})` triples.
   - **Auto-labels `H1`, `H2`, and `H3` for free:** ARIA/UIA roles (`dialog`, `progressbar`, `password`, `menu`), DOM mutation diffs (`no_op` vs `ok_expected` vs `unexpected_modal`), and clicked element bounding boxes + labels.
2. **Tier B — Permissively Licensed Public Desktop/GUI Corpora:**
   - Filtered public GUI trajectories & grounding benchmarks (verifying license terms before inclusion; deduplicated by app family so ScreenSpot / OSWorld-style eval apps remain strictly held out).
3. **Tier C — Opt-in Consented Local `eh-telemetry` Traces:**
   - Real desktop sessions from Phase 0–2 (excluded apps & `sensitive: true` regions stripped at the `eh-os` boundary) for hard-negative mining from Tier 2/3 escalations.

### 5.2 Staged Training Schedule
- **Stage 1 — Self-Supervised Pretraining (LeJEPA + SIGReg):**
  - Optimizer: AdamW (`lr = 1e-3`, cosine decay, 5% warmup, weight decay `0.05`, grad clip `1.0`), `bf16` mixed precision, effective batch size $B \ge 256$ (for low-variance SIGReg).
  - Augmentations (desktop-safe!): **NO random horizontal flips or heavy rotations** (left/right sidebars, back/forward arrows, and close buttons carry directional semantics!). Use slight brightness/contrast/gamma jitter, theme/color-temperature shifts, resolution/DPI resampling, synthetic cursor overlays, and animated distractor patches (simulating blinking cursors, ticking clocks, or playing video boxes) so JEPA learns genuine distractor invariance.
  - Train **A0, A0-Deep, A1, A2, A3-5L, A3-12L** identically on the same compute budget and freeze checkpoints.
- **Stage 2 — Multi-Head Fine-Tuning (`H1`, `H2`, `H3`):**
  - First run **linear/MLP probes on frozen SIAN backbones** to score the A0–A3 ablation ladder cleanly.
  - Unfreeze top 4 SIAN layers + `P_dyn` with lower LR (`1e-4`) and train `H1` (focal loss), `H2` (cross-entropy), and `H3` (InfoNCE over positive clicked `#N`/ROI vs visible sibling hard negatives), keeping a small SIGReg anchor (`0.01`) to preserve latent geometry.
  - Run post-hoc **temperature scaling** on held-out calibration split (validate ECE `< 0.03`).
- **Stage 3 — Quantization & Export:**
  - Static INT8 calibration (or short QAT pass) across Light/Dark themes and HiDPI scales; gate export on `< 0.5%` F1/Top-1 regression and ECE preservation.

---

## 6. Native Runtime & Systems Integration (`crates/eh-jepa/`)

### 6.1 Persistent Session State & C++/Rust API
```rust
pub struct EhJepaConfig {
    pub model_path: PathBuf,
    pub exit_depth: LadderDepth,       // Fast4 | Verify8 | Full12
    pub num_threads: usize,            // Pin to Cactus/JEPA worker threads
    pub use_gpu_if_available: bool,    // Default false on 8 GB VRAM cards
}

pub struct EhJepaSession {
    // Persistent L2-resident Stage-A cache: [144 tiles x 256 dims] = 147 KB!
    cached_tile_tokens: Box<[[f32; 256]; 144]>,
    prev_latent: Option<ScreenLatent>,
    pending_predicted_latent: Option<ScreenLatent>, // Computed during post_action_settle_ms
}

pub trait ScreenJepaBackend: Send {
    /// Incremental encode: runs Stage A ONLY on dirty_mask bits, full Stage B on 212 tokens.
    fn encode_frame(
        &mut self,
        frame: &FrameView<'_>,          // Zero-copy BGRA/RGBA view from eh-os
        dirty_mask: [u64; 3],           // 144-bit 16x9 mask
        rois: &[RoiRect],               // 0..2 native-res 128x128 crops
        depth: LadderDepth,
    ) -> Result<ScreenEncoding, JepaError>;

    /// Fast H1 classification (also returned directly by encode_frame).
    fn classify_state(&self, enc: &ScreenEncoding, dom_meta: &DomMeta) -> ScreenState;

    /// Latency-hidden call invoked right after OsBackend::inject while UI settles.
    fn predict_after_action(&mut self, prev: &ScreenEncoding, action: &ActionToken) -> Result<(), JepaError>;

    /// Fast H2 verification once post-action frame arrives.
    fn verify_transition(&self, post: &ScreenEncoding) -> VerifyOutcome;

    /// Single-pass batched H3 GUI-JEPA candidate scoring (zero token decode).
    fn score_candidates(
        &self,
        enc: &ScreenEncoding,
        instruction_embed: &[f32],
        candidates: &[CandidateBox],
    ) -> Result<CandidateScores, JepaError>;
}
```

### 6.2 Kernel & Binary Strategy (`.ehjepa`)
- **Day-1 bring-up:** Export ONNX/FP16 & INT8 from PyTorch to validate numeric parity (`max_abs_err < 1e-3`) inside `crates/eh-jepa/` using ONNX Runtime C API or `ggml`.
- **Production native path:** Because `SIAN` drops dense FFNs (and Monarch `A2` is just $16\times 16$ block GEMMs), Stage B shares the **exact same SIMD kernels** (`RMSNorm`, `Q/K/V/O`, `RoPE`, `GQA`, gated residual) as **Cactus Needle/SAN**. Shipping a compact mmap-loaded `.ehjepa` flat binary + ~600 LOC AVX2/NEON C++/Rust kernel eliminates heavy runtime dependencies and keeps baseline RAM under `< 64 MB` (`0 MB` VRAM).

---

## 7. Evaluation Protocol ("Prove We Beat What Exists")

Always evaluate on **held-out unseen applications, websites, and OS themes**, running all baselines on the **exact same hardware** and reporting wall-clock p50/p95 latency + RAM/VRAM:

| Benchmark Suite | Primary Metrics | Baselines |
| :--- | :--- | :--- |
| **A0–A3 Architecture Ablation** | Macro-F1 (`H1`), Acc/F1 (`H2`), Top-1 (`H3`), CPU p50/p95 ms, MB RAM | `A0` (12L/24L) vs `A1` (Gated) vs `A2` (Monarch) vs `A3` (`ViT-Tiny` 5L/12L) |
| **Blocker & State Safety (`H1`)** | Macro-F1, AUROC, FNR on `captcha/login/uac` (`< 1%` target), ECE | Heuristic DOM-only, OmniParser v2 + rules, small zero-shot VLM |
| **Action Verification (`H2`)** | 5-class F1 (`ok` / `no_op` / `loading` / `unexpected_modal` / `error`), ms | Frame-diff heuristic, Ternary Bonsai 2.5 vision check |
| **Candidate Grounding (`H3`)** | ScreenSpot-class & desktop unseen-app Top-1 / Top-5, step ms | OmniParser v2, ShowUI-2B, UI-TARS, Ternary Bonsai 2.5 |
| **Exactness & Noise Invariance** | Tile-isolated vs Halo-dilated stem delta; Light/Dark swap; 100–200% DPI; blinking cursor & video distractor invariance | Pixel-diff baseline & full uncached recompute |
| **End-to-End Feel Impact** | Tier 2/3 escalation rate drop, p50/p95 step latency, `user_corrected` rate | Tiers 0–1 (DOM + Needle only) vs Tiers 0–1.5 (+ `SIAN / EH-JEPA`) |

---

## 8. Prototype Build Sequence (`osailabs/SIAN`)

1. **`model/` (`sian.py`, `stem.py`, `rope2d.py`, `blocks.py`, `heads.py`):** Implement shared Conv Stem, continuous 2D Axial RoPE, exact `A0`/`A1`/`A2`/`A3` blocks, Matryoshka ladder exits, and `P_spatial` / `P_dyn` / `H1`–`H3`. Verify exact bit-for-bit incremental tile-cache equivalence in unit tests!
2. **`losses/lejepa.py`:** Implement `sigreg_loss`, UI-edge-biased spatial block masking, and dirty-weighted residual dynamics loss; run a 10-minute synthetic sanity test verifying zero collapse and smooth loss descent.
3. **`data/synth_desktop.py`:** Build a Playwright/headless synthetic UI transition generator producing `(frame_t, dirty_mask, action_a, frame_{t+1}, auto_labels)` across diverse UI layouts, modals, spinners, login forms, and light/dark themes.
4. **`bench/ablate.py`:** Run the controlled `A0` vs `A0-Deep` vs `A1` vs `A2` vs `A3` ablation + CPU INT8 ONNX latency benchmark to pick the winning SIAN block before scaling up pretraining data.
