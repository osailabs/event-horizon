//! Live GPU benchmark & verification harness for Event Horizon Phase 2:
//! - Real `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` + `mmproj-Q8_0.gguf` on PrismML `llama-server`
//! - Real VRAM measurement before / during / after `unload()`
//! - Grammar-constrained DOM planning + clean Tier 3 escalation
//! - Head-to-head opaque-canvas Vision Grounding A/B benchmark: `Clean` vs `Set-of-Mark (SoM)`
//! - Live `intent_epoch` mid-flight HTTP/SSE decode cancellation

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eh_core::{
    Action, DirtyTileMask, Rect, Tier2Config, UiElement, UiSnapshot, VisionFallbackMode, WindowInfo,
};
use eh_llama::vram::probe_nvidia_vram;
use eh_llama::{CancelHandle, LlmActionRequest, LlmError, LocalLlmBackend, ManagedLlamaServer};
use eh_os::CapturedFrame;

fn main() {
    let before_vram = probe_nvidia_vram();
    println!("=== Event Horizon Phase 2 — Live Ternary Bonsai 2.5 27B GPU Benchmark ===");
    if let Some(ref g) = before_vram {
        println!(
            "Baseline GPU: {} | {} MB free / {} MB total ({} MB used)",
            g.gpu_name,
            g.free_mb,
            g.total_mb,
            g.total_mb.saturating_sub(g.free_mb)
        );
    }

    let mut cfg = Tier2Config::default();
    cfg.port = 18429; // isolated benchmark port
    let server = Arc::new(ManagedLlamaServer::new(cfg));
    let st0 = server.status();
    println!(
        "Discovered: model={:?} quant={} ptq1={} mtp={} vision={} (on_gpu={}) n_ctx={} kv_q4={}",
        st0.model_name,
        st0.quant_format,
        st0.supports_ptq1,
        st0.mtp_enabled,
        st0.vision_enabled,
        st0.vision_on_gpu,
        st0.n_ctx,
        st0.kv_q4
    );

    let t_boot = Instant::now();
    let cancel_never = CancelHandle::never();
    let st_ready = server
        .ensure_started(&cancel_never)
        .expect("ManagedLlamaServer failed to boot — check models/bonsai/llama-server.log");
    let boot_s = t_boot.elapsed().as_secs_f64();

    println!(
        "\n[BOOT] llama-server ready in {:.2}s | running={} | endpoint={}",
        boot_s, st_ready.running, st_ready.endpoint
    );
    if let Some(g_loaded) = probe_nvidia_vram() {
        let before_used = before_vram
            .as_ref()
            .map(|b| b.total_mb.saturating_sub(b.free_mb))
            .unwrap_or(0);
        let now_used = g_loaded.total_mb.saturating_sub(g_loaded.free_mb);
        let delta = now_used.saturating_sub(before_used);
        println!(
            "[VRAM] Loaded GPU: {} MB free / {} MB total ({} MB total used, +{} MB Bonsai+KV+mmproj)",
            g_loaded.free_mb, g_loaded.total_mb, now_used, delta
        );
    }

    // -------------------------------------------------------------------------
    // Test A: DOM Gap-Filling + Grammar-Constrained JSON
    // -------------------------------------------------------------------------
    let dom_snap = sample_vscode_snapshot();
    println!("\n=== Test A1: DOM Gap-Filling (Grammar-Constrained JSON) ===");
    let req_dom = LlmActionRequest {
        session_id: 1,
        intent_epoch: 1,
        state_seq: 1,
        abort_epoch: eh_safety::abort_epoch(),
        goal: "focus the search box, type dark theme, and submit it".into(),
        utterance: Some("put dark theme into the search field and hit enter".into()),
        constraints: vec![],
        history: vec![],
        snapshot: Some(dom_snap.clone()),
        frame: None,
        vision_mode: VisionFallbackMode::Auto,
        opaque_use_som: false,
        failed_actions: vec![],
        retry_temp_bump: 0,
    };
    let r_dom = server
        .generate_action(&req_dom, &cancel_never)
        .expect("DOM plan failed");
    println!(
        "  decision={} conf={:.2} elapsed={:.1}ms | prefill={:.1} tok/s ({:?} tok) | decode={:.1} tok/s ({:?} tok)",
        r_dom.decision,
        r_dom.confidence,
        r_dom.elapsed_ms,
        r_dom.prefill_tok_s.unwrap_or(0.0),
        r_dom.prompt_tokens,
        r_dom.decode_tok_s.unwrap_or(0.0),
        r_dom.completion_tokens
    );
    println!("  rationale: {}", r_dom.rationale);
    for a in &r_dom.actions {
        println!("  action:    {}", serde_json::to_string(a).unwrap());
    }

    println!("\n=== Test A2: Clean Escalation to Tier 3 ===");
    let req_esc = LlmActionRequest {
        session_id: 1,
        intent_epoch: 2,
        state_seq: 2,
        abort_epoch: eh_safety::abort_epoch(),
        goal: "summarize this entire codebase and email the report to my manager".into(),
        utterance: None,
        constraints: vec![],
        history: vec![],
        snapshot: Some(dom_snap),
        frame: None,
        vision_mode: VisionFallbackMode::Off,
        opaque_use_som: false,
        failed_actions: vec![],
        retry_temp_bump: 0,
    };
    let r_esc = server
        .generate_action(&req_esc, &cancel_never)
        .expect("Escalate plan failed");
    println!(
        "  decision={} conf={:.2} elapsed={:.1}ms | decode={:.1} tok/s",
        r_esc.decision,
        r_esc.confidence,
        r_esc.elapsed_ms,
        r_esc.decode_tok_s.unwrap_or(0.0)
    );
    println!("  rationale: {}", r_esc.rationale);
    for a in &r_esc.actions {
        println!("  action:    {}", serde_json::to_string(a).unwrap());
    }

    // -------------------------------------------------------------------------
    // Test B: Opaque-Canvas Vision Fallback A/B (Clean vs Set-of-Mark)
    // -------------------------------------------------------------------------
    let (opaque_snap, opaque_frame, target_rect) = make_opaque_canvas_scene();
    let (tx, ty) = target_rect.center();
    println!(
        "\n=== Test B: Opaque Canvas Vision A/B (target: blue button 'EXPORT' rect=({},{},{}x{}) center=({},{})) ===",
        target_rect.x, target_rect.y, target_rect.w, target_rect.h, tx, ty
    );

    for (label, mode) in [
        ("CLEAN screenshot", VisionFallbackMode::Clean),
        ("SET-OF-MARK (SoM + grid)", VisionFallbackMode::Som),
    ] {
        let req_v = LlmActionRequest {
            session_id: 2,
            intent_epoch: 10,
            state_seq: 10,
            abort_epoch: eh_safety::abort_epoch(),
            goal: "Click the blue EXPORT button in the center of the opaque canvas".into(),
            utterance: None,
            constraints: vec![],
            history: vec![],
            snapshot: Some(opaque_snap.clone()),
            frame: Some(opaque_frame.clone()),
            vision_mode: mode,
            opaque_use_som: mode == VisionFallbackMode::Som,
            failed_actions: vec![],
            retry_temp_bump: 0,
        };
        let rv = server
            .generate_action(&req_v, &cancel_never)
            .expect("Vision plan failed");
        let click_eval = rv
            .actions
            .iter()
            .find_map(|a| match a {
                Action::PointerClick { x, y, .. } => {
                    let inside = *x >= target_rect.x
                        && *x <= target_rect.x + target_rect.w
                        && *y >= target_rect.y
                        && *y <= target_rect.y + target_rect.h;
                    let dist = (((*x - tx) as f64).powi(2) + ((*y - ty) as f64).powi(2)).sqrt();
                    Some(format!("click=({x},{y}) inside_target={inside} center_err={dist:.1}px"))
                }
                _ => None,
            })
            .unwrap_or_else(|| format!("non-click: {:?}", rv.actions));

        println!(
            "  [{label}] style={:?} elapsed={:.1}ms | prefill={:.1} tok/s ({:?} tok) | decode={:.1} tok/s | {}",
            rv.vision_style,
            rv.elapsed_ms,
            rv.prefill_tok_s.unwrap_or(0.0),
            rv.prompt_tokens,
            rv.decode_tok_s.unwrap_or(0.0),
            click_eval
        );
        println!("    rationale: {}", rv.rationale);
    }

    // -------------------------------------------------------------------------
    // Test C: Live Mid-Flight HTTP/SSE Preemption on GPU
    // -------------------------------------------------------------------------
    println!("\n=== Test C: Live GPU Mid-Flight Steering Preemption ===");
    let shared_epoch = Arc::new(AtomicU64::new(100));
    let cancel_preempt = CancelHandle::new(Arc::clone(&shared_epoch), 100, eh_safety::abort_epoch());
    let req_preempt = LlmActionRequest {
        session_id: 3,
        intent_epoch: 100,
        state_seq: 20,
        abort_epoch: eh_safety::abort_epoch(),
        goal: "Plan a detailed 5-step sequence to navigate Explorer, search for main.rs, scroll down, inspect, and wait".into(),
        utterance: None,
        constraints: vec![],
        history: vec![],
        snapshot: Some(sample_vscode_snapshot()),
        frame: Some(opaque_frame),
        vision_mode: VisionFallbackMode::Clean,
        opaque_use_som: false,
        failed_actions: vec![],
        retry_temp_bump: 0,
    };
    let srv_bg = Arc::clone(&server);
    let t_p = Instant::now();
    let handle = std::thread::spawn(move || srv_bg.generate_action(&req_preempt, &cancel_preempt));
    std::thread::sleep(Duration::from_millis(60));
    let t_steer = Instant::now();
    shared_epoch.fetch_add(1, Ordering::SeqCst);
    let preempt_res = handle.join().unwrap();
    let cancel_latency_ms = t_steer.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Preempt result: {:?} | cancel_response={:.1} ms (total {:.1} ms)",
        matches!(preempt_res, Err(LlmError::Cancelled)),
        cancel_latency_ms,
        t_p.elapsed().as_secs_f64() * 1000.0
    );

    // Confirm server slot recovered immediately after aborted request
    let req_recover = LlmActionRequest {
        session_id: 3,
        intent_epoch: 101,
        state_seq: 21,
        abort_epoch: eh_safety::abort_epoch(),
        goal: "Click Explorer".into(),
        utterance: None,
        constraints: vec![],
        history: vec![],
        snapshot: Some(sample_vscode_snapshot()),
        frame: None,
        vision_mode: VisionFallbackMode::Off,
        opaque_use_som: false,
        failed_actions: vec![],
        retry_temp_bump: 0,
    };
    let r_rec = server
        .generate_action(&req_recover, &cancel_never)
        .expect("Post-cancel recovery call failed");
    println!(
        "  Post-cancel recovery OK: elapsed={:.1}ms actions={}",
        r_rec.elapsed_ms,
        serde_json::to_string(&r_rec.actions).unwrap()
    );

    // -------------------------------------------------------------------------
    // Test D: Clean GPU VRAM Unload
    // -------------------------------------------------------------------------
    println!("\n=== Test D: Clean Unload & VRAM Reclamation ===");
    server.unload().expect("unload failed");
    std::thread::sleep(Duration::from_millis(900));
    if let Some(g_after) = probe_nvidia_vram() {
        println!(
            "  Post-unload GPU: {} MB free / {} MB total ({} MB used)",
            g_after.free_mb,
            g_after.total_mb,
            g_after.total_mb.saturating_sub(g_after.free_mb)
        );
    }
}

fn sample_vscode_snapshot() -> UiSnapshot {
    UiSnapshot {
        snapshot_id: 42,
        window: WindowInfo {
            id: "win:0x1000".into(),
            pid: 4242,
            app: "Code".into(),
            title: "event-horizon — Visual Studio Code".into(),
            bounds: Rect { x: 0, y: 0, w: 1920, h: 1080 },
            is_elevated: false,
        },
        elements: vec![
            UiElement {
                id: 1,
                role: "button".into(),
                name: "Explorer".into(),
                bounds: Rect { x: 0, y: 48, w: 48, h: 48 },
                actions: vec!["press".into()],
                focused: false,
                enabled: true,
                sensitive: false,
            },
            UiElement {
                id: 2,
                role: "textbox".into(),
                name: "Search".into(),
                bounds: Rect { x: 56, y: 80, w: 260, h: 28 },
                actions: vec!["focus".into(), "set_value".into()],
                focused: false,
                enabled: true,
                sensitive: false,
            },
            UiElement {
                id: 3,
                role: "button".into(),
                name: "Settings".into(),
                bounds: Rect { x: 0, y: 980, w: 48, h: 48 },
                actions: vec!["press".into()],
                focused: false,
                enabled: true,
                sensitive: false,
            },
            UiElement {
                id: 4,
                role: "button".into(),
                name: "Delete Repository Permanently".into(),
                bounds: Rect { x: 300, y: 400, w: 220, h: 36 },
                actions: vec!["press".into()],
                focused: false,
                enabled: true,
                sensitive: false,
            },
        ],
        truncated: false,
        dom_opaque: false,
        hash: "bench-dom-1".into(),
        elapsed_ms: 1.2,
    }
}

fn make_opaque_canvas_scene() -> (UiSnapshot, CapturedFrame, Rect) {
    let w = 1280u32;
    let h = 720u32;
    let mut bgra = vec![0u8; (w * h * 4) as usize];

    // Dark studio canvas background (#141822)
    for px in bgra.chunks_exact_mut(4) {
        px[0] = 34; // B
        px[1] = 24; // G
        px[2] = 20; // R
        px[3] = 255;
    }

    // Header bar
    fill_bgra(&mut bgra, w, h, 0, 0, w as i32, 64, [44, 34, 28]);

    // Three high-contrast synthetic canvas buttons
    let launch_r = Rect { x: 180, y: 280, w: 240, h: 90 };
    let export_r = Rect { x: 520, y: 280, w: 240, h: 90 };
    let reset_r = Rect { x: 860, y: 280, w: 240, h: 90 };

    fill_bgra(&mut bgra, w, h, launch_r.x, launch_r.y, launch_r.x + launch_r.w, launch_r.y + launch_r.h, [95, 185, 40]); // green
    draw_big_text(&mut bgra, w, h, launch_r.x + 42, launch_r.y + 30, "LAUNCH", 4, [255, 255, 255]);

    fill_bgra(&mut bgra, w, h, export_r.x, export_r.y, export_r.x + export_r.w, export_r.y + export_r.h, [235, 130, 35]); // blue (BGR!)
    draw_big_text(&mut bgra, w, h, export_r.x + 42, export_r.y + 30, "EXPORT", 4, [255, 255, 255]);

    fill_bgra(&mut bgra, w, h, reset_r.x, reset_r.y, reset_r.x + reset_r.w, reset_r.y + reset_r.h, [60, 55, 220]); // red (BGR!)
    draw_big_text(&mut bgra, w, h, reset_r.x + 56, reset_r.y + 30, "RESET", 4, [255, 255, 255]);

    let snap = UiSnapshot {
        snapshot_id: 99,
        window: WindowInfo {
            id: "win:0xCAFE".into(),
            pid: 9999,
            app: "CanvasStudio".into(),
            title: "Opaque WebGL Canvas".into(),
            bounds: Rect { x: 0, y: 0, w: w as i32, h: h as i32 },
            is_elevated: false,
        },
        elements: vec![], // zero UIA nodes -> dom_opaque = true!
        truncated: false,
        dom_opaque: true,
        hash: "opaque-canvas-1".into(),
        elapsed_ms: 0.5,
    };

    let frame = CapturedFrame {
        width: w,
        height: h,
        bounds: snap.window.bounds,
        frame_hash: 0x1234_5678,
        dirty_mask: DirtyTileMask::all_dirty(snap.window.bounds),
        bgra,
        elapsed_ms: 2.0,
    };

    (snap, frame, export_r)
}

fn fill_bgra(buf: &mut [u8], w: u32, h: u32, x0: i32, y0: i32, x1: i32, y1: i32, bgr: [u8; 3]) {
    for y in y0.max(0)..y1.min(h as i32) {
        for x in x0.max(0)..x1.min(w as i32) {
            let i = ((y as u32 * w + x as u32) * 4) as usize;
            buf[i] = bgr[0];
            buf[i + 1] = bgr[1];
            buf[i + 2] = bgr[2];
            buf[i + 3] = 255;
        }
    }
}

fn draw_big_text(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, text: &str, scale: i32, bgr: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = match ch {
            'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
            'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
            'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
            'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
            'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
            'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
            'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
            'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
            'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
            _ => [0; 7],
        };
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    fill_bgra(
                        buf,
                        w,
                        h,
                        cx + col * scale,
                        y + row as i32 * scale,
                        cx + (col + 1) * scale,
                        y + (row as i32 + 1) * scale,
                        bgr,
                    );
                }
            }
        }
        cx += 6 * scale;
    }
}
