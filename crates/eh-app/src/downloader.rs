//! Pure-Rust cross-platform 1-click model pack installer with streaming progress & archive extraction.
//!
//! Supports Windows (`x86_64`) and Linux (`x86_64` / `aarch64`):
//! - **Voice Pack (CPU):** Telegram TinyASR + Silero VAD, Needle 3 and Whistle reflex embeddings.
//! - **SIAN Watchdog (~3.2 MB, CPU):** `OSAILABS/SIAN` INT8 screen-state & blocker sensor
//! - **Local Brain (~7.5 GB, GPU):** PrismML `llama-server` + `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp` + `mmproj-Q8_0`
//! - Plus automatic detection of local models/servers (`Nanbeige4.3-3B-FP8`, `serve-nanbeige`, SGLang/vLLM/Ollama)
//!   and installed ACP frontier agents (`agy` Antigravity, `claude-agent-acp`, `codex-acp`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eh_core::{tinyasr, EventHorizonConfig, VoiceConfig};
use eh_tier3::acp::{find_agent_binary, find_antigravity_binary};
use reqwest::blocking::Client;
use serde::Serialize;

const CACTUS_WHEEL_WIN64: &str = "https://huggingface.co/Cactus-Compute/cactus/resolve/main/releases/4.2.2/python/cactus_runtime-4.2.2-py3-none-win_amd64.whl";
const CACTUS_WHEEL_LINUX_X64: &str = "https://huggingface.co/Cactus-Compute/cactus/resolve/main/releases/4.2.2/python/cactus_runtime-4.2.2-py3-none-manylinux2014_x86_64.whl";
const CACTUS_WHEEL_LINUX_ARM64: &str = "https://huggingface.co/Cactus-Compute/cactus/resolve/main/releases/4.2.2/python/cactus_runtime-4.2.2-py3-none-manylinux2014_aarch64.whl";
const WHISTLE_URL: &str = "https://huggingface.co/Cactus-Compute/whistle/resolve/main/whistle.cact";
const NEEDLE3_URL: &str = "https://huggingface.co/Cactus-Compute/needle3/resolve/main/needle3.cact";
const SIAN_URL: &str = "https://huggingface.co/OSAILABS/SIAN/resolve/main/weights/a1_gated_int8.sian";
const BONSAI_MODEL_URL: &str = "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
const BONSAI_MMPROJ_URL: &str = "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf";
const PRISMML_RELEASE_API: &str = "https://api.github.com/repos/PrismML-Eng/llama.cpp/releases/latest";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackStatus {
    pub id: String,
    pub name: String,
    pub installed: bool,
    pub size_label: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectedRuntime {
    pub id: String,
    pub label: String,
    pub available: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInventory {
    pub voice_ready: bool,
    pub sian_ready: bool,
    pub bonsai_ready: bool,
    pub packs: Vec<PackStatus>,
    pub detected_runtimes: Vec<DetectedRuntime>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub active: bool,
    pub pack_id: String,
    pub stage: String,
    pub percent: f32,
    pub downloaded_mb: f64,
    pub total_mb: f64,
    pub speed_mb_s: f64,
    pub done: bool,
    pub error: Option<String>,
}

impl Default for DownloadProgress {
    fn default() -> Self {
        Self {
            active: false,
            pack_id: String::new(),
            stage: String::new(),
            percent: 0.0,
            downloaded_mb: 0.0,
            total_mb: 0.0,
            speed_mb_s: 0.0,
            done: false,
            error: None,
        }
    }
}

fn cactus_lib_filename() -> &'static str {
    if cfg!(windows) {
        "libcactus.dll"
    } else if cfg!(target_os = "macos") {
        "libcactus.dylib"
    } else {
        "libcactus.so"
    }
}

fn llama_server_filename() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

fn voice_config(work_dir: &Path) -> VoiceConfig {
    fs::read_to_string(work_dir.join("event-horizon.toml"))
        .ok()
        .and_then(|text| toml::from_str::<EventHorizonConfig>(&text).ok())
        .unwrap_or_default()
        .voice
}

fn voice_ready(work_dir: &Path, cfg: &VoiceConfig) -> bool {
    let Ok((pack, _)) = tinyasr::resolve(&cfg.language) else {
        return false;
    };
    let cactus = work_dir.join(&cfg.cactus_dir);
    let speech = work_dir.join(&cfg.tinyasr_dir);
    cactus.join(cactus_lib_filename()).is_file()
        && cactus.join("whistle.cact").is_file()
        && cactus.join("needle3.cact").is_file()
        && [pack, tinyasr::VAD]
            .iter()
            .all(|asset| asset.read_verified(&speech.join(asset.name)).is_ok())
}

pub fn inspect_inventory(work_dir: &Path) -> ModelInventory {
    let cfg = voice_config(work_dir);
    let voice_ready = voice_ready(work_dir, &cfg);

    let sian_path = work_dir
        .join("models")
        .join("sian")
        .join("sian_a1_gui_int8.sian");
    let sian_ready = sian_path.is_file();

    let bonsai_dir = work_dir.join("models").join("bonsai");
    let has_server = bonsai_dir
        .join("bin")
        .join(llama_server_filename())
        .is_file()
        || find_on_path(llama_server_filename()).is_some();
    let has_gguf = fs::read_dir(&bonsai_dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n.ends_with(".gguf") && !n.contains("mmproj")
            })
        })
        .unwrap_or(false);
    let has_mmproj = fs::read_dir(&bonsai_dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n.ends_with(".gguf") && n.contains("mmproj")
            })
        })
        .unwrap_or(false);
    let bonsai_ready = has_server && has_gguf && has_mmproj;

    let packs = vec![
        PackStatus {
            id: "voice".into(),
            name: "Core Voice Pack (TinyASR + Needle 3)".into(),
            installed: voice_ready,
            size_label: tinyasr::resolve(&cfg.language)
                .map(|(pack, _)| format!("~{} MB (CPU)", 54 + (pack.size + tinyasr::VAD.size) / 1_000_000))
                .unwrap_or_default(),
            detail: match tinyasr::resolve(&cfg.language) {
                Ok((_, language)) => format!("Telegram TinyASR ({language}) for speech and Needle 3 for commands"),
                Err(err) => err,
            },
        },
        PackStatus {
            id: "sian".into(),
            name: "SIAN Screen Watchdog".into(),
            installed: sian_ready,
            size_label: "~3.2 MB (CPU)".into(),
            detail: if sian_ready {
                "Installed — 6 ms CPU screen-state & blocker watchdog active.".into()
            } else {
                "Optional ultra-lightweight CPU screen sensor (0 GB GPU VRAM).".into()
            },
        },
        PackStatus {
            id: "bonsai".into(),
            name: "Local AI Brain (Ternary Bonsai 2.5 27B + Vision)".into(),
            installed: bonsai_ready,
            size_label: "~7.5 GB (8–12 GB+ GPU)".into(),
            detail: if bonsai_ready {
                "Installed — full offline multi-step agent & universal visual control ready.".into()
            } else {
                "Optional local 27B GGUF brain (or use Nanbeige / SGLang / vLLM / Ollama / AGY ACP in Settings).".into()
            },
        },
    ];

    let detected_runtimes = detect_local_runtimes();

    ModelInventory {
        voice_ready,
        sian_ready,
        bonsai_ready,
        packs,
        detected_runtimes,
    }
}

fn detect_local_runtimes() -> Vec<DetectedRuntime> {
    let mut out = Vec::new();
    let home = std::env::var("HOME").ok().map(PathBuf::from);

    let nanbeige_weights = home
        .as_ref()
        .map(|h| h.join("Documents/models/Nanbeige4.3-3B-FP8"))
        .filter(|p| p.is_dir());
    let serve_nanbeige = find_on_path("serve-nanbeige").or_else(|| {
        home.as_ref()
            .map(|h| h.join(".local/bin/serve-nanbeige"))
            .filter(|p| p.is_file())
    });
    out.push(DetectedRuntime {
        id: "nanbeige".into(),
        label: "Nanbeige4.3-3B-FP8 (SGLang)".into(),
        available: nanbeige_weights.is_some() || serve_nanbeige.is_some(),
        detail: match (&nanbeige_weights, &serve_nanbeige) {
            (Some(w), Some(s)) => format!("Ready: {} via {}", w.display(), s.display()),
            (Some(w), None) => format!("Weights found at {}", w.display()),
            (None, Some(s)) => format!("Launcher found at {}", s.display()),
            (None, None) => "Not detected (point Tier 2 to any SGLang/vLLM/Ollama endpoint)".into(),
        },
    });

    let agy_bin = find_antigravity_binary();
    out.push(DetectedRuntime {
        id: "antigravity".into(),
        label: "Antigravity ACP (`agy acp` — Gemini Helium / Neon / Carbon)".into(),
        available: agy_bin.is_some(),
        detail: agy_bin
            .as_ref()
            .map(|p| format!("Found at {}", p.display()))
            .unwrap_or_else(|| "Install `agy` CLI to use Gemini Helium over ACP".into()),
    });

    let claude_acp = find_agent_binary("claude-agent-acp");
    out.push(DetectedRuntime {
        id: "claude".into(),
        label: "Claude Code ACP (`claude-agent-acp`)".into(),
        available: claude_acp.is_some(),
        detail: claude_acp
            .as_ref()
            .map(|p| format!("Found at {}", p.display()))
            .unwrap_or_else(|| "Not installed".into()),
    });

    let codex_acp = find_agent_binary("codex-acp");
    out.push(DetectedRuntime {
        id: "codex".into(),
        label: "Codex ACP (`codex-acp`)".into(),
        available: codex_acp.is_some(),
        detail: codex_acp
            .as_ref()
            .map(|p| format!("Found at {}", p.display()))
            .unwrap_or_else(|| "Not installed".into()),
    });

    out
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let p = dir.join(bin);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn install_pack(
    work_dir: &Path,
    pack_id: &str,
    has_nvidia_gpu: bool,
    progress: Arc<Mutex<DownloadProgress>>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    {
        let mut p = progress.lock().unwrap();
        *p = DownloadProgress {
            active: true,
            pack_id: pack_id.into(),
            stage: "Preparing download...".into(),
            percent: 0.0,
            downloaded_mb: 0.0,
            total_mb: 0.0,
            speed_mb_s: 0.0,
            done: false,
            error: None,
        };
    }

    let client = Client::builder()
        .user_agent("EventHorizon/0.1 (https://github.com/osailabs/event-horizon)")
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let result = match pack_id {
        "voice" => install_voice_pack(&client, work_dir, &progress, &cancel),
        "sian" => install_sian_pack(&client, work_dir, &progress, &cancel),
        "bonsai" => install_bonsai_pack(&client, work_dir, has_nvidia_gpu, &progress, &cancel),
        other => Err(format!("Unknown model pack: {other}")),
    };

    let mut p = progress.lock().unwrap();
    p.active = false;
    match &result {
        Ok(()) => {
            p.percent = 100.0;
            p.stage = "Installed and ready!".into();
            p.done = true;
            p.error = None;
        }
        Err(e) => {
            p.done = false;
            p.error = Some(e.clone());
        }
    }
    result
}

fn install_voice_pack(
    client: &Client,
    work_dir: &Path,
    progress: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let cfg = voice_config(work_dir);
    let (pack, _) = tinyasr::resolve(&cfg.language)?;
    let speech = work_dir.join(&cfg.tinyasr_dir);
    fs::create_dir_all(&speech).map_err(|e| format!("Cannot create {}: {e}", speech.display()))?;
    for (asset, stage) in [
        (pack, "1/5 Downloading Telegram TinyASR..."),
        (tinyasr::VAD, "2/5 Downloading Silero voice activity detector..."),
    ] {
        let dest = speech.join(asset.name);
        if asset.read_verified(&dest).is_ok() {
            continue;
        }
        let temp = speech.join(format!("{}.download", asset.name));
        let url = format!("{}/{}", tinyasr::MODEL_URL, asset.name);
        download_file(client, &url, &temp, stage, progress, cancel)?;
        if let Err(err) = asset.read_verified(&temp) {
            let _ = fs::remove_file(&temp);
            return Err(err);
        }
        fs::rename(&temp, &dest).map_err(|e| format!("Failed installing {}: {e}", asset.name))?;
    }

    let dir = work_dir.join(&cfg.cactus_dir);
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;

    // Download Cactus 4.2.2 platform wheel & extract libcactus.{dll,so}
    let lib_name = cactus_lib_filename();
    let lib_dest = dir.join(lib_name);
    if !lib_dest.is_file() {
        let wheel_url = if cfg!(windows) {
            CACTUS_WHEEL_WIN64
        } else if cfg!(target_arch = "aarch64") {
            CACTUS_WHEEL_LINUX_ARM64
        } else {
            CACTUS_WHEEL_LINUX_X64
        };
        let tmp_whl = dir.join("cactus_runtime.whl.part");
        download_file(
            client,
            wheel_url,
            &tmp_whl,
            "3/5 Downloading Cactus 4.2.2 CPU runtime...",
            progress,
            cancel,
        )?;
        extract_single_file_from_zip(&tmp_whl, lib_name, &lib_dest)?;
        let _ = fs::remove_file(&tmp_whl);
    }

    // Whistle supplies frame embeddings for enrolled shortcuts only.
    let whistle_dest = dir.join("whistle.cact");
    if !whistle_dest.is_file() {
        download_file(
            client,
            WHISTLE_URL,
            &whistle_dest,
            "4/5 Downloading Whistle shortcut embeddings (16.9 MB)...",
            progress,
            cancel,
        )?;
    }

    // Download Needle 3 fast command router (35.3 MB)
    let needle_dest = dir.join("needle3.cact");
    if !needle_dest.is_file() {
        download_file(
            client,
            NEEDLE3_URL,
            &needle_dest,
            "5/5 Downloading Needle 3 voice router (35.3 MB)...",
            progress,
            cancel,
        )?;
    }

    Ok(())
}

fn install_sian_pack(
    client: &Client,
    work_dir: &Path,
    progress: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let dir = work_dir.join("models").join("sian");
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let dest = dir.join("sian_a1_gui_int8.sian");
    download_file(
        client,
        SIAN_URL,
        &dest,
        "Downloading SIAN INT8 screen watchdog (3.2 MB)...",
        progress,
        cancel,
    )
}

fn install_bonsai_pack(
    client: &Client,
    work_dir: &Path,
    has_nvidia_gpu: bool,
    progress: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let dir = work_dir.join("models").join("bonsai");
    let bin_dir = dir.join("bin");
    fs::create_dir_all(&bin_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    let srv_bin = llama_server_filename();
    if !bin_dir.join(srv_bin).is_file() {
        set_stage(progress, "1/4 Querying latest PrismML llama-server release...");
        let rel: serde_json::Value = client
            .get(PRISMML_RELEASE_API)
            .send()
            .map_err(|e| format!("GitHub API request failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("GitHub API error: {e}"))?
            .json()
            .map_err(|e| format!("Invalid GitHub JSON: {e}"))?;

        let assets = rel["assets"]
            .as_array()
            .ok_or_else(|| "No release assets found in PrismML-Eng/llama.cpp".to_string())?;

        #[cfg(windows)]
        {
            let find_zip = |needle: &str| -> Option<String> {
                assets.iter().find_map(|a| {
                    let name = a["name"].as_str()?;
                    let url = a["browser_download_url"].as_str()?;
                    if name.to_ascii_lowercase().contains(needle) && name.ends_with(".zip") {
                        Some(url.to_string())
                    } else {
                        None
                    }
                })
            };

            let server_zip_url = if has_nvidia_gpu {
                find_zip("win-cuda-12.4-x64")
                    .or_else(|| find_zip("win-cuda-13"))
                    .or_else(|| find_zip("win-vulkan-x64"))
                    .or_else(|| find_zip("win-cpu-x64"))
            } else {
                find_zip("win-vulkan-x64").or_else(|| find_zip("win-cpu-x64"))
            }
            .ok_or_else(|| "Could not find Windows llama-server zip in PrismML release".to_string())?;

            let tmp_srv = dir.join("llama_server.zip.part");
            download_file(
                client,
                &server_zip_url,
                &tmp_srv,
                "1/4 Downloading PrismML llama-server runtime...",
                progress,
                cancel,
            )?;
            set_stage(progress, "1/4 Extracting llama-server binaries...");
            extract_flat_binaries_zip(&tmp_srv, &bin_dir)?;
            let _ = fs::remove_file(&tmp_srv);

            if has_nvidia_gpu {
                let cudart_needle = if server_zip_url.contains("cuda-13") {
                    "cudart-llama-bin-win-cuda-13"
                } else {
                    "cudart-llama-bin-win-cuda-12.4"
                };
                if let Some(cudart_url) = find_zip(cudart_needle) {
                    let tmp_cu = dir.join("cudart.zip.part");
                    download_file(
                        client,
                        &cudart_url,
                        &tmp_cu,
                        "2/4 Downloading CUDA runtime DLLs...",
                        progress,
                        cancel,
                    )?;
                    set_stage(progress, "2/4 Extracting CUDA DLLs...");
                    extract_flat_binaries_zip(&tmp_cu, &bin_dir)?;
                    let _ = fs::remove_file(&tmp_cu);
                }
            }
        }

        #[cfg(unix)]
        {
            let find_tgz = |needle: &str| -> Option<String> {
                assets.iter().find_map(|a| {
                    let name = a["name"].as_str()?;
                    let url = a["browser_download_url"].as_str()?;
                    if name.to_ascii_lowercase().contains(needle) && name.ends_with(".tar.gz") {
                        Some(url.to_string())
                    } else {
                        None
                    }
                })
            };

            let server_tgz_url = if cfg!(target_arch = "aarch64") {
                find_tgz("ubuntu-vulkan-arm64").or_else(|| find_tgz("ubuntu-arm64"))
            } else if has_nvidia_gpu {
                find_tgz("linux-cuda-12.8-x64")
                    .or_else(|| find_tgz("linux-cuda-12.4-x64"))
                    .or_else(|| find_tgz("linux-cuda-13"))
                    .or_else(|| find_tgz("ubuntu-vulkan-x64"))
                    .or_else(|| find_tgz("ubuntu-x64"))
            } else {
                find_tgz("ubuntu-vulkan-x64").or_else(|| find_tgz("ubuntu-x64"))
            }
            .ok_or_else(|| "Could not find Linux llama-server tar.gz in PrismML release".to_string())?;

            let tmp_srv = dir.join("llama_server.tar.gz.part");
            download_file(
                client,
                &server_tgz_url,
                &tmp_srv,
                "1/4 Downloading PrismML Linux llama-server runtime...",
                progress,
                cancel,
            )?;
            set_stage(progress, "1/4 Extracting Linux llama-server binaries...");
            extract_flat_binaries_targz(&tmp_srv, &bin_dir)?;
            let _ = fs::remove_file(&tmp_srv);
        }
    }

    // 3. Download Vision projector mmproj-Q8_0 (629 MB)
    let mmproj_dest = dir.join("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
    if !mmproj_dest.is_file() {
        download_file(
            client,
            BONSAI_MMPROJ_URL,
            &mmproj_dest,
            "3/4 Downloading Bonsai vision projector (629 MB)...",
            progress,
            cancel,
        )?;
    }

    // 4. Download Ternary Bonsai 2.5 27B PTQ1_0-mtp (6.23 GB)
    let model_dest = dir.join("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf");
    if !model_dest.is_file() {
        download_file(
            client,
            BONSAI_MODEL_URL,
            &model_dest,
            "4/4 Downloading Ternary Bonsai 2.5 27B (6.23 GB)...",
            progress,
            cancel,
        )?;
    }

    Ok(())
}

fn set_stage(progress: &Arc<Mutex<DownloadProgress>>, stage: &str) {
    if let Ok(mut p) = progress.lock() {
        p.stage = stage.to_string();
    }
}

fn download_file(
    client: &Client,
    url: &str,
    dest: &Path,
    stage: &str,
    progress: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Download cancelled".into());
    }
    set_stage(progress, stage);

    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Download request failed: {e}"))?
        .error_for_status()
        .map_err(|e| format!("Server returned error: {e}"))?;

    let total_bytes = resp.content_length().unwrap_or(0);
    let part_path = PathBuf::from(format!("{}.part", dest.display()));
    let mut out = File::create(&part_path)
        .map_err(|e| format!("Failed creating {}: {e}", part_path.display()))?;

    let mut buf = vec![0u8; 128 * 1024];
    let mut downloaded: u64 = 0;
    let started = Instant::now();
    let mut last_update = Instant::now();

    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(out);
            let _ = fs::remove_file(&part_path);
            return Err("Download cancelled".into());
        }
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Network read error: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("Disk write error: {e}"))?;
        downloaded += n as u64;

        if last_update.elapsed().as_millis() >= 120 {
            let elapsed_s = started.elapsed().as_secs_f64().max(0.05);
            let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
            let tot_mb = total_bytes as f64 / (1024.0 * 1024.0);
            let pct = if total_bytes > 0 {
                ((downloaded as f64 / total_bytes as f64) * 100.0).min(99.5) as f32
            } else {
                0.0
            };
            if let Ok(mut p) = progress.lock() {
                p.downloaded_mb = (dl_mb * 10.0).round() / 10.0;
                p.total_mb = (tot_mb * 10.0).round() / 10.0;
                p.percent = pct;
                p.speed_mb_s = ((dl_mb / elapsed_s) * 10.0).round() / 10.0;
            }
            last_update = Instant::now();
        }
    }

    out.flush().map_err(|e| format!("Disk flush error: {e}"))?;
    drop(out);

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&part_path, dest)
        .map_err(|e| format!("Failed finalizing {}: {e}", dest.display()))?;
    Ok(())
}

fn extract_single_file_from_zip(
    zip_path: &Path,
    target_filename: &str,
    dest: &Path,
) -> Result<(), String> {
    let f = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(f).map_err(|e| format!("Invalid zip archive: {e}"))?;
    let target_lc = target_filename.to_ascii_lowercase();

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry error: {e}"))?;
        let name = entry.name().replace('\\', "/");
        if name.to_ascii_lowercase().ends_with(&format!("/{target_lc}"))
            || name.to_ascii_lowercase() == target_lc
        {
            let mut out = File::create(dest)
                .map_err(|e| format!("Failed creating {}: {e}", dest.display()))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed extracting {target_filename}: {e}"))?;
            return Ok(());
        }
    }
    Err(format!(
        "'{target_filename}' not found inside downloaded archive"
    ))
}

#[cfg(windows)]
fn extract_flat_binaries_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let f = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(f).map_err(|e| format!("Invalid zip archive: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry.name().replace('\\', "/");
        let Some(file_name) = raw_name.rsplit('/').next() else {
            continue;
        };
        let lc = file_name.to_ascii_lowercase();
        if !lc.ends_with(".exe") && !lc.ends_with(".dll") {
            continue;
        }
        let out_path = dest_dir.join(file_name);
        let mut out = File::create(&out_path)
            .map_err(|e| format!("Failed creating {}: {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| format!("Failed extracting {file_name}: {e}"))?;
    }
    Ok(())
}

#[cfg(unix)]
fn extract_flat_binaries_targz(tgz_path: &Path, dest_dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;

    let f = File::open(tgz_path).map_err(|e| format!("Open tar.gz failed: {e}"))?;
    let gz = flate2::read::GzDecoder::new(f);
    let mut archive = tar::Archive::new(gz);

    for item in archive
        .entries()
        .map_err(|e| format!("Invalid tar.gz entries: {e}"))?
    {
        let mut entry = item.map_err(|e| format!("Tar entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let file_name = {
            let path = entry
                .path()
                .map_err(|e| format!("Tar path error: {e}"))?;
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            name.to_string()
        };
        let is_lib = file_name.contains(".so");
        let is_bin = file_name == "llama-server" || file_name == "llama-cli";
        if !is_lib && !is_bin {
            continue;
        }
        let out_path = dest_dir.join(&file_name);
        let mut out = File::create(&out_path)
            .map_err(|e| format!("Failed creating {}: {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| format!("Failed extracting {file_name}: {e}"))?;
        if is_bin {
            let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(0o755));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_voice_pack_needs_tinyasr() {
        let root = std::env::temp_dir().join(format!("eh-legacy-voice-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let cfg = VoiceConfig::default();
        let dir = root.join(&cfg.cactus_dir);
        fs::create_dir_all(&dir).unwrap();
        for name in [cactus_lib_filename(), "whistle.cact", "needle3.cact"] {
            fs::write(dir.join(name), []).unwrap();
        }
        assert!(!voice_ready(&root, &cfg));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "downloads voice models into the workspace"]
    fn install_and_verify_voice_pack() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        install_pack(
            &root,
            "voice",
            false,
            Arc::new(Mutex::new(DownloadProgress::default())),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert!(inspect_inventory(&root).voice_ready);
    }

    #[test]
    fn inventory_reports_all_three_packs_and_local_runtimes() {
        let inv = inspect_inventory(Path::new("."));
        assert_eq!(inv.packs.len(), 3);
        assert_eq!(inv.packs[0].id, "voice");
        assert_eq!(inv.packs[1].id, "sian");
        assert_eq!(inv.packs[2].id, "bonsai");
        assert!(!inv.detected_runtimes.is_empty());
    }
}
