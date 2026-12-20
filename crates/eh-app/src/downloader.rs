//! Pure-Rust 1-click model pack installer with streaming progress & zip extraction.
//!
//! Eliminates all developer CLI steps for non-technical users:
//! - **Voice Pack (~55 MB, CPU):** Cactus 4.2.2 `libcactus.dll` + `whistle.cact` + `needle3.cact`
//! - **SIAN Watchdog (~3.2 MB, CPU):** `OSAILABS/SIAN` INT8 screen-state & blocker sensor
//! - **Local Brain (~7.5 GB, GPU):** PrismML `llama-server` CUDA + `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp` + `mmproj-Q8_0`

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use reqwest::blocking::Client;
use serde::Serialize;

const CACTUS_WHEEL_WIN64: &str = "https://huggingface.co/Cactus-Compute/cactus/resolve/main/releases/4.2.2/python/cactus_runtime-4.2.2-py3-none-win_amd64.whl";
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
pub struct ModelInventory {
    pub voice_ready: bool,
    pub sian_ready: bool,
    pub bonsai_ready: bool,
    pub packs: Vec<PackStatus>,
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

pub fn inspect_inventory(work_dir: &Path) -> ModelInventory {
    let cactus = work_dir.join("models").join("cactus");
    let voice_ready = cactus.join("libcactus.dll").is_file()
        && cactus.join("whistle.cact").is_file()
        && cactus.join("needle3.cact").is_file();

    let sian_path = work_dir.join("models").join("sian").join("sian_a1_gui_int8.sian");
    let sian_ready = sian_path.is_file();

    let bonsai_dir = work_dir.join("models").join("bonsai");
    let has_server = bonsai_dir.join("bin").join("llama-server.exe").is_file();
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
            name: "Core Voice Pack (Whistle + Needle 3)".into(),
            installed: voice_ready,
            size_label: "~55 MB (CPU)".into(),
            detail: if voice_ready {
                "Installed — offline streaming speech & instant <150 ms command routing ready.".into()
            } else {
                "Required for voice control. Runs 100% on CPU (0 GB GPU VRAM).".into()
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
                "Recommended for 8–12 GB+ NVIDIA GPUs. Includes PrismML llama-server + vision projector.".into()
            },
        },
    ];

    ModelInventory {
        voice_ready,
        sian_ready,
        bonsai_ready,
        packs,
    }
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
    let dir = work_dir.join("models").join("cactus");
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;

    // 1. Download Cactus 4.2.2 Windows wheel & extract libcactus.dll
    let dll_dest = dir.join("libcactus.dll");
    if !dll_dest.is_file() {
        let tmp_whl = dir.join("cactus_runtime.whl.part");
        download_file(
            client,
            CACTUS_WHEEL_WIN64,
            &tmp_whl,
            "1/3 Downloading Cactus 4.2.2 runtime...",
            progress,
            cancel,
        )?;
        extract_single_file_from_zip(&tmp_whl, "libcactus.dll", &dll_dest)?;
        let _ = fs::remove_file(&tmp_whl);
    }

    // 2. Download Whistle ASR model (16.9 MB)
    let whistle_dest = dir.join("whistle.cact");
    if !whistle_dest.is_file() {
        download_file(
            client,
            WHISTLE_URL,
            &whistle_dest,
            "2/3 Downloading Whistle speech model (16.9 MB)...",
            progress,
            cancel,
        )?;
    }

    // 3. Download Needle 3 fast command router (35.3 MB)
    let needle_dest = dir.join("needle3.cact");
    if !needle_dest.is_file() {
        download_file(
            client,
            NEEDLE3_URL,
            &needle_dest,
            "3/3 Downloading Needle 3 voice router (35.3 MB)...",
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

    // 1. Download PrismML llama-server Windows binaries (CUDA if NVIDIA GPU, else Vulkan/CPU)
    if !bin_dir.join("llama-server.exe").is_file() {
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

        let find_asset = |needle: &str| -> Option<String> {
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
            find_asset("win-cuda-12.4-x64")
                .or_else(|| find_asset("win-cuda-13"))
                .or_else(|| find_asset("win-vulkan-x64"))
                .or_else(|| find_asset("win-cpu-x64"))
        } else {
            find_asset("win-vulkan-x64").or_else(|| find_asset("win-cpu-x64"))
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
        extract_flat_binaries(&tmp_srv, &bin_dir)?;
        let _ = fs::remove_file(&tmp_srv);

        if has_nvidia_gpu {
            let cudart_needle = if server_zip_url.contains("cuda-13") {
                "cudart-llama-bin-win-cuda-13"
            } else {
                "cudart-llama-bin-win-cuda-12.4"
            };
            if let Some(cudart_url) = find_asset(cudart_needle) {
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
                extract_flat_binaries(&tmp_cu, &bin_dir)?;
                let _ = fs::remove_file(&tmp_cu);
            }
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

fn extract_single_file_from_zip(zip_path: &Path, target_filename: &str, dest: &Path) -> Result<(), String> {
    let f = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(f).map_err(|e| format!("Invalid zip archive: {e}"))?;
    let target_lc = target_filename.to_ascii_lowercase();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("Zip entry error: {e}"))?;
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
    Err(format!("'{target_filename}' not found inside downloaded archive"))
}

fn extract_flat_binaries(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let f = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = zip::ZipArchive::new(f).map_err(|e| format!("Invalid zip archive: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("Zip entry error: {e}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_reports_all_three_packs() {
        let inv = inspect_inventory(Path::new("."));
        assert_eq!(inv.packs.len(), 3);
        assert_eq!(inv.packs[0].id, "voice");
        assert_eq!(inv.packs[1].id, "sian");
        assert_eq!(inv.packs[2].id, "bonsai");
    }
}
