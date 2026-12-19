//! GPU VRAM probing & 8 GB / 12 GB auto-budget policy for Ternary Bonsai 2.5 27B.

use std::process::Command;

use eh_core::Tier2Config;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuVramInfo {
    pub gpu_name: String,
    pub total_mb: u64,
    pub free_mb: u64,
}

/// Resolved launch budget derived from `Tier2Config` + live VRAM measurements.
#[derive(Debug, Clone)]
pub struct VramPlan {
    pub n_gpu_layers: u32,
    pub n_ctx: u32,
    pub mmproj_cpu_offload: bool,
    pub kv_q4: bool,
    pub mtp_enabled: bool,
    pub warnings: Vec<String>,
}

/// Query primary NVIDIA GPU VRAM via `nvidia-smi` (non-fatal if absent or CPU-only).
pub fn probe_nvidia_vram() -> Option<GpuVramInfo> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let total_mb = parts[1].parse::<u64>().ok()?;
    let free_mb = parts[2].parse::<u64>().ok()?;
    Some(GpuVramInfo {
        gpu_name: parts[0].to_string(),
        total_mb,
        free_mb,
    })
}

/// Detect quantization packing from GGUF filename (`PTQ1_0`, `PQ2_0`, `Q2_0`, etc.).
pub fn detect_quant_format(filename: &str) -> String {
    let up = filename.to_ascii_uppercase();
    if up.contains("PTQ1_0") {
        "PTQ1_0".into()
    } else if up.contains("PQ2_0") {
        "PQ2_0".into()
    } else if up.contains("Q2_0") {
        "Q2_0".into()
    } else if up.contains("Q4_") {
        "Q4".into()
    } else if up.contains("Q8_") {
        "Q8".into()
    } else {
        "GGUF".into()
    }
}

/// Compute safe VRAM-aware `llama-server` parameters for 12 GB+, 8–10 GB, or low-VRAM setups.
///
/// Ternary Bonsai 2.5 27B footprint reference (`-np 1 -fa on`):
/// - `PTQ1_0-mtp`: ~6.23 GB weights + ~0.63 GB `mmproj-Q8_0` + KV cache + desktop compositor.
/// - **12 GB+ GPU** (e.g. RTX 5070 12 GB): full GPU offload, 16k ctx, GPU-resident vision tower, FP16 KV, MTP on.
/// - **8–10 GB GPU**: full GPU offload, 8k ctx, CPU-offloaded `mmproj` (`--no-mmproj-offload`) to protect ~0.6-0.9 GB,
///   and automatic Q4_0 KV cache if total VRAM < 9.5 GB or free VRAM < 8.2 GB.
pub fn plan_vram_budget(
    cfg: &Tier2Config,
    gpu: Option<&GpuVramInfo>,
    has_mtp_weights: bool,
    has_mmproj: bool,
) -> VramPlan {
    let mut warnings = Vec::new();

    match gpu {
        Some(g) if g.total_mb >= 11_000 => {
            let n_ctx = if cfg.n_ctx > 0 { cfg.n_ctx } else { 16_384 };
            let mmproj_cpu_offload = cfg.mmproj_cpu_offload.unwrap_or(g.free_mb < 8_200);
            let kv_q4 = cfg.kv_q4.unwrap_or(false);
            if g.free_mb < 8_000 {
                warnings.push(format!(
                    "Only {} MB free VRAM on {} ({} MB total); close heavy GPU apps if OOM occurs",
                    g.free_mb, g.gpu_name, g.total_mb
                ));
            }
            VramPlan {
                n_gpu_layers: 99,
                n_ctx,
                mmproj_cpu_offload: has_mmproj && mmproj_cpu_offload,
                kv_q4,
                mtp_enabled: cfg.mtp_enabled && has_mtp_weights,
                warnings,
            }
        }
        Some(g) if g.total_mb >= 7_500 => {
            let n_ctx = if cfg.n_ctx > 0 { cfg.n_ctx } else { 8_192 };
            let mmproj_cpu_offload = cfg.mmproj_cpu_offload.unwrap_or(true);
            let kv_q4 = cfg.kv_q4.unwrap_or(g.total_mb < 9_500 || g.free_mb < 7_800);
            if has_mmproj && mmproj_cpu_offload {
                warnings.push(format!(
                    "8-10 GB VRAM profile ({}): keeping mmproj vision tower in system RAM (--no-mmproj-offload) to preserve GPU headroom",
                    g.gpu_name
                ));
            }
            if g.free_mb < 7_000 {
                warnings.push(format!(
                    "Tight free VRAM ({} MB free / {} MB total); desktop apps are consuming GPU memory",
                    g.free_mb, g.total_mb
                ));
            }
            VramPlan {
                n_gpu_layers: 99,
                n_ctx,
                mmproj_cpu_offload: has_mmproj && mmproj_cpu_offload,
                kv_q4,
                mtp_enabled: cfg.mtp_enabled && has_mtp_weights,
                warnings,
            }
        }
        Some(g) => {
            let n_ctx = if cfg.n_ctx > 0 { cfg.n_ctx } else { 4_096 };
            warnings.push(format!(
                "Low GPU VRAM ({} MB total on {}); partial/CPU fallback recommended for 27B weights",
                g.total_mb, g.gpu_name
            ));
            VramPlan {
                n_gpu_layers: 0,
                n_ctx,
                mmproj_cpu_offload: has_mmproj,
                kv_q4: cfg.kv_q4.unwrap_or(true),
                mtp_enabled: false,
                warnings,
            }
        }
        None => {
            let n_ctx = if cfg.n_ctx > 0 { cfg.n_ctx } else { 4_096 };
            warnings.push("No NVIDIA GPU detected via nvidia-smi; running Tier 2 on CPU".into());
            VramPlan {
                n_gpu_layers: 0,
                n_ctx,
                mmproj_cpu_offload: has_mmproj,
                kv_q4: cfg.kv_q4.unwrap_or(false),
                mtp_enabled: false,
                warnings,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_distinguishes_12gb_vs_8gb_profiles() {
        let cfg = Tier2Config::default();

        let rtx5070 = GpuVramInfo {
            gpu_name: "RTX 5070".into(),
            total_mb: 12_227,
            free_mb: 11_100,
        };
        let p12 = plan_vram_budget(&cfg, Some(&rtx5070), true, true);
        assert_eq!(p12.n_gpu_layers, 99);
        assert_eq!(p12.n_ctx, 16_384);
        assert!(!p12.mmproj_cpu_offload);
        assert!(!p12.kv_q4);
        assert!(p12.mtp_enabled);

        let rtx4060 = GpuVramInfo {
            gpu_name: "RTX 4060 8GB".into(),
            total_mb: 8_188,
            free_mb: 7_400,
        };
        let p8 = plan_vram_budget(&cfg, Some(&rtx4060), true, true);
        assert_eq!(p8.n_gpu_layers, 99);
        assert_eq!(p8.n_ctx, 8_192);
        assert!(p8.mmproj_cpu_offload);
        assert!(p8.kv_q4);
        assert!(p8.mtp_enabled);
        assert!(!p8.warnings.is_empty());
    }
}
