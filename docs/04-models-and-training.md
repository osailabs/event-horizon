# 04 — Models, C/C++ FFI & Training Strategy

All local models sit behind clean Rust traits so weights, quant formats, and runtimes can be swapped without touching control logic.

## Model Lineup & Roles

| Model | Role | Footprint | Device | Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **Whistle** (`whistle.cact`) | Streaming ASR, word timestamps, keyword biasing, **80 ms speech embeddings** | ~16.9 MB | CPU | Cactus C++ engine (`eh-cactus`) |
| **Needle / SAN** (`needle*.cact`) | Fast structured voice-to-intent & `#N` UI-DOM tool-call router | ~9–29 MB (model-dependent) | CPU | Cactus C++ engine (`eh-cactus`, shared runtime) |
| **SIAN / EH-JEPA** ([osailabs/SIAN](https://github.com/osailabs/SIAN.git), [08-screen-jepa.md](08-screen-jepa.md)) | FFN-free Simple Image Attention Network (standalone repo / optional submodule): dirty-tile screen encoder, state/blocker classifier, action verifier & decoder-free candidate scorer | ~2.4–7 MB INT8 (CPU) / ~5–14 MB FP16 | CPU (or optional `< 128 MB` VRAM) | `sian-rt` SIMD kernels / `ggml` / ORT (`eh-jepa`) |
| **Ternary Bonsai 2.5 27B** | Local gap-filling, multi-step planning, ambiguity resolution, vision fallback | ~5.9–7.2 GB (`~1.76 bpw`) | GPU (8–12 GB VRAM) or Apple Silicon | `llama.cpp` / PrismML backend (`eh-llama`) |
| **Optional Tiny Vision / OCR** | *Future fallback* only if Phase 2 feel testing shows Bonsai vision is too slow/heavy on 8 GB GPUs | TBD (`< 300 MB`) | CPU / small GPU slice | Plugs into `VisionClassifier` trait |

> **Critical architectural clarity on SANs (Simple Attention Networks):**
> Because SANs drop feed-forward (MLP) sublayers, they excel at **retrieval-and-assembly over structured inputs**—turning `(utterance + compact #1..#N UI tree + action schema)` into a typed tool call at thousands of tokens/sec on CPU. They are **not** designed to store world knowledge or act as raw pixel screen classifiers. Always feed them compact structured DOM/text state; route raw pixel frames through frame-delta hashing first and a vision-capable model (Bonsai vision tower or a dedicated small vision encoder) only when needed.

## 1. Whistle (Voice Input)

- **Specs:** 16.9 MB Apache 2.0 `.cact`, 16 kHz mono PCM, 7 languages (EN, DE, FR, ES, IT, NL, PL) with auto-detection, up to 30 s single pass (windowed beyond), word timestamps/probabilities, streaming chunks, keyword biasing, and direct encoder **speech embeddings** (one row per 80 ms frame).
- **Dual fast-path usage:**
  1. **Embedding Matcher (Tier 0):** Compare incoming 80 ms frame embeddings against a small local library of enrolled command phrases ("click", "back", "scroll down", "stop", "confirm", "next tab") via cosine similarity/DTW—fires *without* running the text decoder.
  2. **Keyword-Biased Streaming ASR (Tier 1/2/3):** Feeds the active window's `#N` labels and user vocabulary into Whistle's keyword biasing list for crisp recognition of jargon, repo names, contacts, and app controls.
- **Fine-tuning plan (Phase 5):**
  - Target failures surfaced by opt-in feel/miss logs (short clipped commands, overlapping noise, computer-use idioms like "alt tab", "ctrl k", "hashtag fourteen", app/developer jargon).
  - Use Cactus's workflow (`needle whistle finetune` with JSONL `{wav, transcript, lang}`, optional `--tokens tokens.txt` for missing symbols/terms, and `needle whistle build --lora ... --out eh-whistle.cact`).
  - Keep base `whistle.cact` fallback and benchmark WER **plus** command-exact-match latency/accuracy against a clean eval set.

## 2. Needle / Simple Attention Networks (Tier 1 Router)

- **Role:** Maps `(utterance, active_window_meta, compact #1..#N DOM, last_3_actions, action_grammar)` → **one typed action** (or `escalate { reason, candidates }`).
- **Why calibrate an `escalate` output explicitly:** A small FFN-free model is far more valuable if trained to *know when to hand off* than if it confidently guesses on ambiguous requests.
- **Fine-tuning plan (Phase 5):**
  - Build a synthetic + human-corrected computer-use routing dataset covering:
    - Single-shot `#N` clicks, toggles, focus, typing, scrolls, window switching,
    - Deictic nudges ("down a bit", "the other one", "cancel that"),
    - Explicit `escalate` examples (opaque canvas, multi-step goal, ambiguous pronoun, missing target).
  - Train LoRA adapters locally on attention projections (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `out_proj`) via the Cactus fine-tuning tooling and export merged `.cact`.
  - **Highest ROI training target:** Start customizing **Needle + Whistle** *before* investing compute into Ternary Bonsai QAT—improving Tier 1 hit rate gives immediate perceived speed gains across every hardware profile, including CPU-only machines.

## 3. Ternary Bonsai 2.5 27B (Tier 2 Local Intelligence)

- **Specs:** PrismML ternary weights (`{-1, 0, +1}`, ~1.76 bpw), shrinking a ~54 GB FP16 27B backbone down to ~5.9–7.2 GB. Built-in **Multi-Token Prediction (MTP)** draft head in MTP GGUF variants enables speculative decoding (~1.5–1.8× faster decode on supported NVIDIA GPUs). Compact vision-language lineage (e.g. 4-bit vision tower).
- **Format & runtime matrix:**
  - **`Q2_0` GGUF:** Works in upstream `llama.cpp` (build `b11556`+) — easiest baseline to validate first.
  - **`PTQ1_0` / `PQ2_0` GGUF:** Denser ternary packing with custom activation scaling and **Hadamard-rotated basis** — requires PrismML's `llama.cpp` fork/custom kernels (or MLX fork on Apple Silicon).
  - `eh-llama` detects which backend build is linked/configured and exposes capability flags (`supports_ptq1`, `supports_mtp`, `supports_vision`).
- **8–12 GB VRAM budget policy:**
  - **12 GB VRAM:** Comfortable for weights (~6–7.2 GB) + generous KV cache + resident vision tower + desktop compositor headroom.
  - **8 GB VRAM:** Tight. Enforce strict context caps (e.g., 4k–8k tokens for DOM-driven tasks, trim history aggressively), keep Whistle/Needle strictly on CPU/RAM, lazy-load or CPU-offload the vision tower if compositor contention occurs, and disable concurrent heavy GPU apps warning in `eh-cli status`.
  - **Auto-detect at startup:** Query free VRAM, choose safe defaults for `n_ctx` and `vision_residency`, and let users override via `event-horizon.toml`.
- **Adapter / fine-tuning caveat (critical!):**
  - Ternary Bonsai weights live in discrete `{-1, 0, +1}` levels **in a Hadamard-rotated basis**. Dropping a standard FP16 LoRA onto the post-quantized model without accounting for the rotation/ternary constraints can degrade accuracy or break quantized kernels.
  - **Pragmatic sequence:**
    1. First benchmark Ternary Bonsai 2.5 27B **zero-shot** using our compact `#N` grammar, grammar-constrained JSON decoding (GBNF/schema in `llama.cpp`), and targeted few-shot prompts.
    2. Only if zero-shot error analysis shows systematic computer-use gaps (e.g. poor grounding, bad escalation calibration, flaky multi-step planning), train a **QAT/STE adapter via PrismML's upstream pipeline** (or train on the unquantized parent checkpoint and re-apply ternary quantization/export if supported and licensed).
    3. Verify licensing/redistribution terms of base weights, vision tower, and PrismML artifacts before shipping any Event Horizon adapter weights.

## C/C++ FFI Boundaries

### `eh-cactus-sys` + `eh-cactus` (Single Shared Engine)
Verify upstream `cactus-compute/cactus` public C headers at Phase 1 kickoff. If the runtime exposes C++ classes only, add a tiny `native/cactus-shim/` exporting a **flat `extern "C"` ABI**:

```c
// Conceptual minimal C ABI (exact signatures verified against upstream Cactus SDK in Phase 1)
typedef struct eh_cactus_ctx eh_cactus_ctx;

eh_cactus_ctx* eh_cactus_create(const char* whistle_path, const char* needle_path, int n_threads);
void eh_cactus_destroy(eh_cactus_ctx* ctx);

int eh_whistle_set_bias(eh_cactus_ctx* ctx, const char* const* terms, size_t count);
int eh_whistle_push_pcm(eh_cactus_ctx* ctx, const float* pcm_16k, size_t n_samples, char* out_json, size_t out_cap);
int eh_whistle_embed(eh_cactus_ctx* ctx, const float* pcm_16k, size_t n_samples, float* out_vec, size_t out_dim);

int eh_needle_route(eh_cactus_ctx* ctx, const char* prompt_json, char* out_json, size_t out_cap);
```

Rules for the shim:
- No C++ exceptions escape `extern "C"` (return integer error codes + `eh_cactus_last_error`).
- Caller allocates output buffers (or explicit `eh_cactus_free_str`), zero silent leaks.
- Pin model contexts to dedicated worker threads; document thread-safety (`!Sync` by default in Rust unless guaranteed upstream).
- Build reproducibly via `build.rs` + `cmake` with platform SIMD detection (AVX2/AVX-512 on x86_64, NEON on arm64).

### `eh-llama` (In-Process FFI + Sidecar Mode)
```rust
#[async_trait]
pub trait LocalLlmBackend: Send + Sync {
    fn info(&self) -> BackendInfo; // format, mtp_enabled, vision_enabled, free_vram_mb
    async fn generate_action(
        &self,
        req: LlmActionRequest,
        cancel: CancellationToken,
    ) -> Result<LlmActionResponse, LlmError>;
    async fn unload(&self) -> Result<(), LlmError>;
}
```
- **In-process mode:** Links `llama.cpp` (or PrismML fork behind a Cargo feature flag `bonsai-prismml`) using grammar-constrained decoding so output *always* conforms to our action JSON schema.
- **Sidecar mode:** Connects to `llama-server` / MLX HTTP or WS endpoint on loopback, managed as a child process with health checks, graceful unload, and restart on GPU hang.
- **Cancellation:** Every `generate_action` call watches `CancellationToken` (tied to `intent_epoch` and `ABORT_EPOCH`) so steering nudges or double-`Esc` immediately abort token generation.
