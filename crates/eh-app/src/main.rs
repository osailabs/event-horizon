#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Event Horizon Desktop App (`event-horizon.exe`):
//! - Floating Skydive-style Command Pill (bottom-center, frosted glass, live 7-bar audio waveform,
//!   word-by-word streaming TinyASR speech transcript, inline text input & live steering,
//!   capture-excluded via `WDA_EXCLUDEFROMCAPTURE` so vision never sees its own bar).
//! - First-Run 1-Click Setup Wizard & Settings Hub (GPU/mic auto-detect, 1-click streaming model
//!   downloads for Voice Pack / SIAN / Ternary Bonsai 2.5 27B, live mic tester, cloud API fallback).
//! - Silent background `ehd.exe` lifecycle manager, System Tray menu, and global hotkeys
//!   (`Ctrl+Shift+Space` focus command bar, `Alt+Shift+Space` toggle mic, `Esc x2` emergency stop).

mod cursor_preview;
mod daemon;
mod downloader;

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eh_proto::methods;
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use serde_json::{json, Value};
use tao::dpi::{LogicalSize, PhysicalPosition};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::window::{WindowBuilder, WindowId};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use wry::WebViewBuilder;

use crate::daemon::{resolve_work_dir, DaemonClient};
use crate::downloader::{inspect_inventory, install_pack, DownloadProgress};

const PILL_HTML: &str = include_str!("ui_pill.html");
const HUB_HTML: &str = include_str!("ui_hub.html");

const PILL_W: f64 = 496.0;
const PILL_H: f64 = 56.0;

#[derive(Debug)]
enum UserEvent {
    PillIpc(String),
    HubIpc(String),
    UiState(String),
    DownloadProgress(String),
    InventoryUpdated(String),
    ConfigLoaded(String),
    Toast(String, bool),
    PillError(String),
    TrayToggleBar,
    TrayToggleMic,
    TrayOpenHub(&'static str),
    TrayAbort,
    TrayQuit,
    HotkeyFocusBar,
    HotkeyToggleMic,
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let work_dir = resolve_work_dir();
    let _single_instance = match acquire_single_instance_lock() {
        Some(guard) => guard,
        None => {
            tracing::info!("Event Horizon desktop app is already running; exiting duplicate launch");
            return;
        }
    };
    let initial_inv = inspect_inventory(&work_dir);
    let first_run_needs_setup = !initial_inv.voice_ready;
    let gpu_info = eh_llama::vram::probe_nvidia_vram();
    let has_nvidia_gpu = gpu_info.is_some();

    // On Linux Wayland sessions with XWayland (`DISPLAY` set), prefer X11 for GTK so the floating
    // Command Pill gets true bottom-center positioning, always-on-top, skip-taskbar, and global
    // hotkeys (`Ctrl+Shift+Space` / `Alt+Shift+Space`). Also disable WebKitGTK's DMA-BUF renderer
    // on NVIDIA GPUs to prevent blank/black transparent WebViews.
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("GDK_BACKEND").is_none() && std::env::var_os("DISPLAY").is_some() {
            std::env::set_var("GDK_BACKEND", "x11");
        }
        if has_nvidia_gpu && std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }

    let daemon = Arc::new(DaemonClient::new(work_dir.clone()));

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // -------------------------------------------------------------------------
    // Window 1: Floating Skydive Command Pill (frameless, exact pill region, topmost)
    // -------------------------------------------------------------------------
    let pill_builder = WindowBuilder::new()
        .with_title("Event Horizon Command Bar")
        .with_inner_size(LogicalSize::new(PILL_W, PILL_H))
        .with_min_inner_size(LogicalSize::new(PILL_W, PILL_H))
        .with_max_inner_size(LogicalSize::new(PILL_W, PILL_H))
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top(true)
        .with_resizable(false)
        .with_visible(false);

    #[cfg(windows)]
    let pill_builder = {
        use tao::platform::windows::WindowBuilderExtWindows;
        pill_builder
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false)
    };

    #[cfg(target_os = "linux")]
    let pill_builder = {
        use tao::platform::unix::WindowBuilderExtUnix;
        pill_builder.with_skip_taskbar(true)
    };

    let pill_window = pill_builder
        .build(&event_loop)
        .expect("failed creating floating command pill window");

    position_pill_bottom_center(&pill_window);

    let pill_hwnd = window_hwnd(&pill_window);
    apply_capture_exclusion(pill_hwnd);
    let init_sz = pill_window.inner_size();
    apply_pill_window_region(pill_hwnd, init_sz.width as i32, init_sz.height as i32);

    #[cfg(target_os = "linux")]
    {
        use gtk::prelude::GtkWindowExt;
        use tao::platform::unix::WindowExtUnix;
        let gtk_win = pill_window.gtk_window();
        gtk_win.set_skip_taskbar_hint(true);
        gtk_win.set_skip_pager_hint(true);
        gtk_win.set_keep_above(true);
        gtk_win.stick();
    }

    let proxy_pill = proxy.clone();
    let pill_wv_builder = WebViewBuilder::new()
        .with_transparent(true)
        .with_background_color((0, 0, 0, 0))
        .with_incognito(true)
        .with_html(PILL_HTML)
        .with_ipc_handler(move |req| {
            let _ = proxy_pill.send_event(UserEvent::PillIpc(req.body().to_string()));
        });
    #[cfg(target_os = "linux")]
    let pill_webview = {
        use gtk::prelude::{ContainerExt, GtkWindowExt, WidgetExt};
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = pill_window
            .default_vbox()
            .expect("GTK floating pill window missing default_vbox");
        // WebKitGTK defaults to a 200px tall natural size request; wrap in a GtkFixed or
        // constrain the GTK window and child directly to keep the bar at its requested size.
        let wv = pill_wv_builder
            .build_gtk(vbox)
            .expect("failed creating floating pill WebView");
        vbox.set_size_request(PILL_W as i32, PILL_H as i32);
        for child in vbox.children() {
            child.set_size_request(PILL_W as i32, PILL_H as i32);
        }
        let gtk_win = pill_window.gtk_window();
        let geom = gtk::gdk::Geometry::new(
            PILL_W as i32,
            PILL_H as i32,
            PILL_W as i32,
            PILL_H as i32,
            PILL_W as i32,
            PILL_H as i32,
            0,
            0,
            0.0,
            0.0,
            gtk::gdk::Gravity::Center,
        );
        gtk_win.set_geometry_hints(
            None::<&gtk::Widget>,
            Some(&geom),
            gtk::gdk::WindowHints::MIN_SIZE | gtk::gdk::WindowHints::MAX_SIZE,
        );
        gtk_win.set_default_size(PILL_W as i32, PILL_H as i32);
        gtk_win.resize(PILL_W as i32, PILL_H as i32);
        wv
    };
    #[cfg(not(target_os = "linux"))]
    let pill_webview = pill_wv_builder
        .build(&pill_window)
        .expect("failed creating floating pill WebView2");

    pill_window.set_visible(true);
    pill_window.set_inner_size(LogicalSize::new(PILL_W, PILL_H));
    position_pill_bottom_center(&pill_window);

    // -------------------------------------------------------------------------
    // Window 2: First-Run Setup Wizard & Settings Hub
    // -------------------------------------------------------------------------
    let hub_window = WindowBuilder::new()
        .with_title("Event Horizon — Control Center")
        .with_inner_size(LogicalSize::new(920.0, 680.0))
        .with_min_inner_size(LogicalSize::new(760.0, 540.0))
        .with_visible(first_run_needs_setup)
        .build(&event_loop)
        .expect("failed creating setup/settings hub window");

    let hub_hwnd = window_hwnd(&hub_window);
    let hub_window_id: WindowId = hub_window.id();
    let pill_window_id: WindowId = pill_window.id();

    let proxy_hub = proxy.clone();
    let hub_wv_builder = WebViewBuilder::new()
        .with_html(HUB_HTML)
        .with_ipc_handler(move |req| {
            let _ = proxy_hub.send_event(UserEvent::HubIpc(req.body().to_string()));
        });
    #[cfg(target_os = "linux")]
    let hub_webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = hub_window
            .default_vbox()
            .expect("GTK hub window missing default_vbox");
        hub_wv_builder.build_gtk(vbox)
    }
    .expect("failed creating setup/settings WebView");
    #[cfg(not(target_os = "linux"))]
    let hub_webview = hub_wv_builder
        .build(&hub_window)
        .expect("failed creating setup/settings WebView2");

    // -------------------------------------------------------------------------
    // System Tray Icon & Context Menu
    // -------------------------------------------------------------------------
    let menu = Menu::new();
    let item_bar = MenuItem::new("Show / Focus Command Bar (Ctrl+Shift+Space)", true, None);
    let item_mic = MenuItem::new("Toggle Microphone (Alt+Shift+Space)", true, None);
    let item_setup = MenuItem::new("Control Center...", true, None);
    let item_brain = MenuItem::new("Models...", true, None);
    let item_settings = MenuItem::new("Voice & Safety...", true, None);
    let item_abort = MenuItem::new("Emergency Stop (Esc x2)", true, None);
    let item_quit = MenuItem::new("Quit Event Horizon", true, None);
    let _ = menu.append(&item_bar);
    let _ = menu.append(&item_mic);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&item_setup);
    let _ = menu.append(&item_brain);
    let _ = menu.append(&item_settings);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&item_abort);
    let _ = menu.append(&item_quit);

    let id_bar = item_bar.id().clone();
    let id_mic = item_mic.id().clone();
    let id_setup = item_setup.id().clone();
    let id_brain = item_brain.id().clone();
    let id_settings = item_settings.id().clone();
    let id_abort = item_abort.id().clone();
    let id_quit = item_quit.id().clone();

    let _tray_icon = make_tray_icon().and_then(|icon| {
        TrayIconBuilder::new()
            .with_tooltip("Event Horizon — Voice & Autonomous Desktop Control")
            .with_menu(Box::new(menu))
            .with_icon(icon)
            .build()
            .ok()
    });

    // Forward tray menu & tray click events into tao event loop
    {
        let proxy_menu = proxy.clone();
        std::thread::Builder::new()
            .name("eh-app-tray-bridge".into())
            .spawn(move || loop {
                if let Ok(ev) = MenuEvent::receiver().try_recv() {
                    if ev.id == id_bar {
                        let _ = proxy_menu.send_event(UserEvent::TrayToggleBar);
                    } else if ev.id == id_mic {
                        let _ = proxy_menu.send_event(UserEvent::TrayToggleMic);
                    } else if ev.id == id_setup {
                        let _ = proxy_menu.send_event(UserEvent::TrayOpenHub("overview"));
                    } else if ev.id == id_brain {
                        let _ = proxy_menu.send_event(UserEvent::TrayOpenHub("brain"));
                    } else if ev.id == id_settings {
                        let _ = proxy_menu.send_event(UserEvent::TrayOpenHub("voice"));
                    } else if ev.id == id_abort {
                        let _ = proxy_menu.send_event(UserEvent::TrayAbort);
                    } else if ev.id == id_quit {
                        let _ = proxy_menu.send_event(UserEvent::TrayQuit);
                    }
                }
                if let Ok(ev) = TrayIconEvent::receiver().try_recv() {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = ev
                    {
                        let _ = proxy_menu.send_event(UserEvent::TrayToggleBar);
                    }
                }
                std::thread::sleep(Duration::from_millis(25));
            })
            .ok();
    }

    // -------------------------------------------------------------------------
    // Global Hotkeys (`Ctrl+Shift+Space` focus bar, `Alt+Shift+Space` toggle mic)
    // -------------------------------------------------------------------------
    let hk_manager = GlobalHotKeyManager::new().ok();
    let hk_focus_bar = HotKey::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::Space);
    let hk_toggle_mic = HotKey::new(Some(Modifiers::ALT | Modifiers::SHIFT), Code::Space);
    let hk_focus_id = hk_focus_bar.id();
    let hk_mic_id = hk_toggle_mic.id();
    if let Some(ref mgr) = hk_manager {
        if let Err(e) = mgr.register(hk_focus_bar) {
            tracing::warn!(error = %e, "Could not register Ctrl+Shift+Space hotkey");
        }
        if let Err(e) = mgr.register(hk_toggle_mic) {
            tracing::warn!(error = %e, "Could not register Alt+Shift+Space hotkey");
        }
        let proxy_hk = proxy.clone();
        std::thread::Builder::new()
            .name("eh-app-hotkey-bridge".into())
            .spawn(move || loop {
                if let Ok(ev) = GlobalHotKeyEvent::receiver().recv() {
                    if ev.state == HotKeyState::Pressed {
                        if ev.id == hk_focus_id {
                            let _ = proxy_hk.send_event(UserEvent::HotkeyFocusBar);
                        } else if ev.id == hk_mic_id {
                            let _ = proxy_hk.send_event(UserEvent::HotkeyToggleMic);
                        }
                    }
                }
            })
            .ok();
    }

    // -------------------------------------------------------------------------
    // Track Previous User Foreground Window (so Enter/Esc restores target app!)
    // -------------------------------------------------------------------------
    let prev_fg_hwnd = Arc::new(AtomicIsize::new(0));
    let app_shutting_down = Arc::new(AtomicBool::new(false));
    let last_listening = Arc::new(AtomicBool::new(false));

    // Shared download progress & cancel state
    let dl_progress = Arc::new(Mutex::new(DownloadProgress::default()));
    let dl_cancel = Arc::new(AtomicBool::new(false));

    // -------------------------------------------------------------------------
    // Background Daemon Bootstrap + 16 Hz Live UI State Poller
    // -------------------------------------------------------------------------
    {
        let daemon_bg = Arc::clone(&daemon);
        let proxy_bg = proxy.clone();
        let stop_bg = Arc::clone(&app_shutting_down);
        let fg_bg = Arc::clone(&prev_fg_hwnd);
        let listening_bg = Arc::clone(&last_listening);
        let auto_listen_on_boot = initial_inv.voice_ready;

        std::thread::Builder::new()
            .name("eh-app-poller".into())
            .spawn(move || {
                // Start background `ehd.exe` silently if not already running
                if let Err(e) = daemon_bg.ensure_started() {
                    tracing::warn!(error = %e, "Initial background ehd start failed");
                } else if auto_listen_on_boot {
                    // Ready out of the box: start listening automatically just like Skydive!
                    let _ = daemon_bg.call(methods::VOICE_START, json!({ "allowLive": true }));
                }

                while !stop_bg.load(Ordering::Relaxed) {
                    // Always track the user's real active window whenever focus isn't on our pill or hub
                    if let Some(fg) = current_external_foreground(pill_hwnd, hub_hwnd) {
                        fg_bg.store(fg, Ordering::Relaxed);
                    }

                    let payload = match daemon_bg.call(methods::UI_STATE, json!({})) {
                        Ok(mut val) => {
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert("daemonOnline".into(), Value::Bool(true));
                                let is_l = obj
                                    .get("listening")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                listening_bg.store(is_l, Ordering::Relaxed);
                            }
                            val
                        }
                        Err(_) => json!({
                            "daemonOnline": false,
                            "uiMood": "idle",
                            "listening": false,
                            "speaking": false,
                            "audioLevel": 0.0
                        }),
                    };

                    if let Ok(s) = serde_json::to_string(&payload) {
                        let _ = proxy_bg.send_event(UserEvent::UiState(s));
                    }

                    let active_fast = listening_bg.load(Ordering::Relaxed)
                        || payload
                            .get("sessionActive")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                    std::thread::sleep(Duration::from_millis(if active_fast { 60 } else { 220 }));
                }
            })
            .ok();
    }

    // -------------------------------------------------------------------------
    // Main UI Event Loop
    // -------------------------------------------------------------------------
    let mut hub_visible = first_run_needs_setup;
    let mut pill_visible = true;
    let mut preview = cursor_preview::CursorPreview::default();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        let _keep_hk = &hk_manager;

        match event {
            Event::WindowEvent {
                window_id,
                event: WindowEvent::Resized(new_size),
                ..
            } if window_id == pill_window_id => {
                apply_pill_window_region(
                    pill_hwnd,
                    new_size.width as i32,
                    new_size.height as i32,
                );
            }

            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if window_id == hub_window_id {
                    // Closing Setup/Settings window hides it cleanly; Floating Pill & Tray stay alive
                    hub_window.set_visible(false);
                    hub_visible = false;
                } else if window_id == pill_window_id {
                    pill_window.set_visible(false);
                    pill_visible = false;
                }
            }

            Event::UserEvent(ue) => match ue {
                UserEvent::UiState(json_str) => {
                    let script = format!("window.__ehUpdate && window.__ehUpdate({json_str});");
                    if pill_visible {
                        let _ = pill_webview.evaluate_script(&script);
                    }
                    if hub_visible {
                        let _ = hub_webview.evaluate_script(&script);
                    }
                }

                UserEvent::DownloadProgress(json_str) => {
                    let script = format!(
                        "window.__ehDownloadProgress && window.__ehDownloadProgress({json_str});"
                    );
                    let _ = hub_webview.evaluate_script(&script);
                }

                UserEvent::InventoryUpdated(json_str) => {
                    let script =
                        format!("window.__ehInventory && window.__ehInventory({json_str});");
                    let _ = hub_webview.evaluate_script(&script);
                }

                UserEvent::ConfigLoaded(json_str) => {
                    let script =
                        format!("window.__ehConfigLoaded && window.__ehConfigLoaded({json_str});");
                    let _ = hub_webview.evaluate_script(&script);
                }

                UserEvent::PillError(msg) => {
                    let script = format!("window.__ehToast?.({});", json!(msg));
                    let _ = pill_webview.evaluate_script(&script);
                }

                UserEvent::Toast(msg, is_err) => {
                    if let Ok(m) = serde_json::to_string(&msg) {
                        let script =
                            format!("window.__ehToast && window.__ehToast({m}, {is_err});");
                        let _ = hub_webview.evaluate_script(&script);
                    }
                }

                UserEvent::HotkeyFocusBar | UserEvent::TrayToggleBar => {
                    if let Some(fg) = current_external_foreground(pill_hwnd, hub_hwnd) {
                        prev_fg_hwnd.store(fg, Ordering::Relaxed);
                    }
                    pill_window.set_visible(true);
                    pill_visible = true;
                    pill_window.set_focus();
                    let _ = pill_webview.evaluate_script(
                        "window.__ehFocusInput && window.__ehFocusInput();",
                    );
                }

                UserEvent::HotkeyToggleMic | UserEvent::TrayToggleMic => {
                    let d = Arc::clone(&daemon);
                    let currently_listening = last_listening.load(Ordering::Relaxed);
                    std::thread::spawn(move || {
                        if currently_listening {
                            let _ = d.call(methods::VOICE_STOP, json!({}));
                        } else {
                            let _ = d.call(methods::VOICE_START, json!({ "allowLive": true }));
                        }
                    });
                }

                UserEvent::TrayOpenHub(tab) => {
                    hub_window.set_visible(true);
                    hub_visible = true;
                    hub_window.set_focus();
                    bootstrap_hub_async(
                        Arc::clone(&daemon),
                        work_dir.clone(),
                        gpu_info.clone(),
                        proxy.clone(),
                        &hub_webview,
                    );
                    let _ = hub_webview.evaluate_script(&format!(
                        "window.__ehSwitchTab && window.__ehSwitchTab('{tab}');"
                    ));
                }

                UserEvent::TrayAbort => {
                    let d = Arc::clone(&daemon);
                    std::thread::spawn(move || {
                        let _ = d.call(
                            methods::SESSION_ABORT,
                            json!({ "reason": "desktop UI emergency stop" }),
                        );
                    });
                }

                UserEvent::TrayQuit => {
                    app_shutting_down.store(true, Ordering::SeqCst);
                    dl_cancel.store(true, Ordering::SeqCst);
                    daemon.stop_managed();
                    *control_flow = ControlFlow::Exit;
                }

                UserEvent::PillIpc(raw) => {
                    let Ok(msg) = serde_json::from_str::<Value>(&raw) else {
                        return;
                    };
                    match msg["cmd"].as_str().unwrap_or("") {
                        "drag_pill" => {
                            let _ = pill_window.drag_window();
                            restore_foreground(prev_fg_hwnd.load(Ordering::Relaxed));
                        }
                        "hide_pill" => {
                            pill_window.set_visible(false);
                            pill_visible = false;
                            restore_foreground(prev_fg_hwnd.load(Ordering::Relaxed));
                        }
                        "dismiss_focus" => {
                            restore_foreground(prev_fg_hwnd.load(Ordering::Relaxed));
                        }
                        "open_hub" => {
                            let tab = msg["tab"].as_str().unwrap_or("setup").to_string();
                            hub_window.set_visible(true);
                            hub_visible = true;
                            hub_window.set_focus();
                            bootstrap_hub_async(
                                Arc::clone(&daemon),
                                work_dir.clone(),
                                gpu_info.clone(),
                                proxy.clone(),
                                &hub_webview,
                            );
                            let _ = hub_webview.evaluate_script(&format!(
                                "window.__ehSwitchTab && window.__ehSwitchTab('{tab}');"
                            ));
                        }
                        "toggle_mic" => {
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            let currently_listening = last_listening.load(Ordering::Relaxed);
                            restore_foreground(prev_fg_hwnd.load(Ordering::Relaxed));
                            std::thread::spawn(move || {
                                let result = if currently_listening {
                                    d.call(methods::VOICE_STOP, json!({}))
                                } else {
                                    d.call(methods::VOICE_START, json!({ "allowLive": true }))
                                };
                                if let Err(e) = result {
                                    let _ = px.send_event(UserEvent::PillError(e));
                                }
                            });
                        }
                        "abort" => {
                            let d = Arc::clone(&daemon);
                            std::thread::spawn(move || {
                                let _ = d.call(
                                    methods::SESSION_ABORT,
                                    json!({ "reason": "command bar stop button" }),
                                );
                            });
                        }
                        "submit" => {
                            let text = msg["text"].as_str().unwrap_or("").trim().to_string();
                            if !text.is_empty() {
                                let fg = prev_fg_hwnd.load(Ordering::Relaxed);
                                restore_foreground(fg);
                                let d = Arc::clone(&daemon);
                                let px = proxy.clone();
                                std::thread::spawn(move || {
                                    // Brief yield so Windows finishes restoring target app focus
                                    std::thread::sleep(Duration::from_millis(100));
                                    if let Err(e) = d.call(
                                        methods::UI_SUBMIT,
                                        json!({ "text": text, "allowLive": true }),
                                    ) {
                                        let _ = px.send_event(UserEvent::PillError(e));
                                    }
                                });
                            }
                        }
                        _ => {}
                    }
                }

                UserEvent::HubIpc(raw) => {
                    let Ok(msg) = serde_json::from_str::<Value>(&raw) else {
                        return;
                    };
                    match msg["cmd"].as_str().unwrap_or("") {
                        "bootstrap_hub" => {
                            bootstrap_hub_async(
                                Arc::clone(&daemon),
                                work_dir.clone(),
                                gpu_info.clone(),
                                proxy.clone(),
                                &hub_webview,
                            );
                        }
                        "load_config" => {
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            std::thread::spawn(move || {
                                if let Ok(val) = d.call(methods::CONFIG_GET, json!({})) {
                                    if let Ok(s) = serde_json::to_string(&val) {
                                        let _ = px.send_event(UserEvent::ConfigLoaded(s));
                                    }
                                }
                            });
                        }
                        "save_config" => {
                            let cfg_val = msg["config"].clone();
                            let want_restart = msg["restart"].as_bool().unwrap_or(false);
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            std::thread::spawn(move || {
                                match d.call(
                                    methods::CONFIG_SAVE,
                                    json!({ "config": cfg_val, "persist": true }),
                                ) {
                                    Ok(saved) => {
                                        if let Ok(s) = serde_json::to_string(&saved) {
                                            let _ = px.send_event(UserEvent::ConfigLoaded(s));
                                        }
                                        let result = if want_restart {
                                            d.restart().map(|_| "Settings saved. Service restarted.")
                                        } else {
                                            Ok("Settings applied.")
                                        };
                                        let _ = px.send_event(match result {
                                            Ok(msg) => UserEvent::Toast(msg.into(), false),
                                            Err(e) => UserEvent::Toast(
                                                format!("Saved, but the service could not restart. {e}"),
                                                true,
                                            ),
                                        });
                                    }
                                    Err(e) => {
                                        let _ = px.send_event(UserEvent::Toast(
                                            format!("Could not save settings: {e}"),
                                            true,
                                        ));
                                    }
                                }
                            });
                        }
                        "start_mic" => {
                            let dev = msg["device"].as_str().map(|s| s.to_string());
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            std::thread::spawn(move || {
                                if let Err(e) = d.call(
                                    methods::VOICE_START,
                                    json!({ "device": dev, "allowLive": true }),
                                ) {
                                    let _ = px.send_event(UserEvent::Toast(
                                        format!("Mic error: {e}"),
                                        true,
                                    ));
                                }
                            });
                        }
                        "stop_mic" => {
                            let d = Arc::clone(&daemon);
                            std::thread::spawn(move || {
                                let _ = d.call(methods::VOICE_STOP, json!({}));
                            });
                        }
                        "open_bar" => {
                            hub_window.set_visible(false);
                            hub_visible = false;
                            let _ = proxy.send_event(UserEvent::HotkeyFocusBar);
                        }
                        "cursor_frame" => {
                            if let Ok(req) = serde_json::from_value(msg) {
                                let _ = hub_webview.evaluate_script(&preview.render(req));
                            }
                        }
                        "install_pack" => {
                            let pack_id = msg["packId"].as_str().unwrap_or("").to_string();
                            if dl_progress.lock().unwrap().active || pack_id.is_empty() {
                                return;
                            }
                            dl_cancel.store(false, Ordering::SeqCst);
                            let prog = Arc::clone(&dl_progress);
                            let cancel = Arc::clone(&dl_cancel);
                            let wd = work_dir.clone();
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();

                            // Progress reporter thread while download runs
                            let prog_watch = Arc::clone(&dl_progress);
                            let px_watch = proxy.clone();
                            let done_flag = Arc::new(AtomicBool::new(false));
                            let done_watch = Arc::clone(&done_flag);
                            std::thread::spawn(move || {
                                while !done_watch.load(Ordering::Relaxed) {
                                    if let Ok(p) = prog_watch.lock() {
                                        if let Ok(s) = serde_json::to_string(&*p) {
                                            let _ =
                                                px_watch.send_event(UserEvent::DownloadProgress(s));
                                        }
                                    }
                                    std::thread::sleep(Duration::from_millis(160));
                                }
                                if let Ok(p) = prog_watch.lock() {
                                    if let Ok(s) = serde_json::to_string(&*p) {
                                        let _ = px_watch.send_event(UserEvent::DownloadProgress(s));
                                    }
                                }
                            });

                            std::thread::spawn(move || {
                                let res = install_pack(&wd, &pack_id, has_nvidia_gpu, prog, cancel);
                                done_flag.store(true, Ordering::SeqCst);
                                let inv = inspect_inventory(&wd);
                                if let Ok(s) = serde_json::to_string(&inv) {
                                    let _ = px.send_event(UserEvent::InventoryUpdated(s));
                                }
                                if res.is_ok() {
                                    // Restart managed daemon so newly installed TinyASR / Needle / SIAN / Bonsai load immediately!
                                    let _ = d.restart();
                                }
                            });
                        }
                        "cancel_download" => {
                            dl_cancel.store(true, Ordering::SeqCst);
                        }
                        "restart_daemon" => {
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            std::thread::spawn(move || match d.restart() {
                                Ok(()) => {
                                    let _ = px.send_event(UserEvent::Toast(
                                        "Event Horizon runtime restarted cleanly.".into(),
                                        false,
                                    ));
                                }
                                Err(e) => {
                                    let _ = px.send_event(UserEvent::Toast(
                                        format!("Restart failed: {e}"),
                                        true,
                                    ));
                                }
                            });
                        }
                        "demo_cursor" => {
                            let d = Arc::clone(&daemon);
                            let px = proxy.clone();
                            std::thread::spawn(move || {
                                if let Err(e) = d.call(methods::OVERLAY_DEMO, json!({})) {
                                    let _ = px.send_event(UserEvent::Toast(
                                        format!("Cursor preview failed: {e}"),
                                        true,
                                    ));
                                } else {
                                    let _ = px.send_event(UserEvent::Toast(
                                        "Playing Event Horizon floating cursor preview…".into(),
                                        false,
                                    ));
                                }
                            });
                        }
                        "acp_login" => {
                            let wd = work_dir.clone();
                            let px = proxy.clone();
                            std::thread::spawn(move || match launch_acp_login_terminal(&wd) {
                                Ok(msg) => {
                                    let _ = px.send_event(UserEvent::Toast(msg, false));
                                }
                                Err(e) => {
                                    let _ = px.send_event(UserEvent::Toast(e, true));
                                }
                            });
                        }
                        "abort" => {
                            let d = Arc::clone(&daemon);
                            std::thread::spawn(move || {
                                let _ = d.call(
                                    methods::SESSION_ABORT,
                                    json!({ "reason": "hub emergency stop" }),
                                );
                            });
                        }
                        _ => {}
                    }
                }
            },
            _ => {}
        }
    });
}

fn bootstrap_hub_async(
    daemon: Arc<DaemonClient>,
    work_dir: std::path::PathBuf,
    gpu_info: Option<eh_llama::vram::GpuVramInfo>,
    proxy: EventLoopProxy<UserEvent>,
    hub_webview: &wry::WebView,
) {
    let devices = eh_audio::list_input_devices();
    let inv = inspect_inventory(&work_dir);
    let boot = json!({
        "micDevices": devices,
        "gpuName": gpu_info.as_ref().map(|g| g.gpu_name.clone()),
        "vramTotalMb": gpu_info.as_ref().map(|g| g.total_mb).unwrap_or(0),
        "inventory": inv
    });
    if let Ok(s) = serde_json::to_string(&boot) {
        let _ = hub_webview
            .evaluate_script(&format!("window.__ehBootstrap && window.__ehBootstrap({s});"));
    }

    std::thread::spawn(move || {
        if let Ok(val) = daemon.call(methods::CONFIG_GET, json!({})) {
            if let Ok(s) = serde_json::to_string(&val) {
                let _ = proxy.send_event(UserEvent::ConfigLoaded(s));
            }
        }
    });
}

/// Position the floating command pill bottom-center in exact physical pixels.
fn position_pill_bottom_center(pill_window: &tao::window::Window) {
    if let Some(mon) = pill_window
        .primary_monitor()
        .or_else(|| pill_window.current_monitor())
    {
        let scale = mon.scale_factor();
        let mon_pos = mon.position();
        let mon_sz = mon.size();
        let raw_win = pill_window.outer_size();
        let win_w = if raw_win.width >= 100 {
            raw_win.width as i32
        } else {
            (PILL_W * scale).round() as i32
        };
        let win_h = if raw_win.height >= 24 {
            raw_win.height as i32
        } else {
            (PILL_H * scale).round() as i32
        };
        let margin_bottom = (64.0 * scale).round() as i32;
        let px = mon_pos.x + ((mon_sz.width as i32 - win_w) / 2).max(16);
        let py = mon_pos.y + (mon_sz.height as i32 - win_h - margin_bottom).max(24);
        pill_window.set_outer_position(PhysicalPosition::new(px, py));
    }
}

/// Generate a crisp 32x32 procedural Event Horizon black-hole singularity & photon-ring tray icon.
fn make_tray_icon() -> Option<Icon> {
    let size = 32u32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let c = (size as f32) * 0.5 - 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - c;
            let dy = y as f32 - c;
            let d = (dx * dx + dy * dy).sqrt();
            // Subtle tilted accretion-disk plane highlight (ellipse across horizontal axis)
            let disk_d = ((dx * 0.88).powi(2) + (dy * 2.65).powi(2)).sqrt();
            let idx = ((y * size + x) * 4) as usize;
            if d <= 15.0 {
                let outer_a = ((15.0 - d) * 1.4).clamp(0.0, 1.0);
                // Pitch-black singularity void in the center (r < 6.2), blazing photon ring at r ~ 8.4
                let photon_ring = (1.0 - ((d - 8.4).abs() / 2.2)).clamp(0.0, 1.0).powf(1.4);
                let disk_glow = if d > 6.5 {
                    (1.0 - ((disk_d - 11.2).abs() / 3.4)).clamp(0.0, 1.0) * 0.65
                } else {
                    0.0
                };
                let corona = (1.0 - ((d - 8.8).max(0.0) / 6.2)).clamp(0.0, 1.0).powi(2) * 0.45;
                let void_mask = ((d - 5.8) / 1.4).clamp(0.0, 1.0);

                let hot = (photon_ring + disk_glow * 0.65).clamp(0.0, 1.0);
                let r = (4.0 + (hot * 251.0 + corona * 234.0) * void_mask).clamp(0.0, 255.0) as u8;
                let g = (5.0 + (hot * 195.0 + corona * 115.0 + photon_ring * 45.0) * void_mask)
                    .clamp(0.0, 255.0) as u8;
                let b = (9.0 + (photon_ring * 145.0 + corona * 24.0) * void_mask)
                    .clamp(0.0, 255.0) as u8;
                let alpha = if d <= 8.8 {
                    1.0
                } else {
                    (outer_a * (0.28 + hot * 0.72 + corona * 0.55)).clamp(0.0, 1.0)
                };
                rgba[idx] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = (alpha * 255.0) as u8;
            }
        }
    }
    Icon::from_rgba(rgba, size, size).ok()
}

fn launch_acp_login_terminal(work_dir: &std::path::Path) -> Result<String, String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let cli_name = if cfg!(windows) { "eh-cli.exe" } else { "eh-cli" };
    let cli_bin = exe_dir
        .as_ref()
        .map(|d| d.join(cli_name))
        .filter(|p| p.is_file())
        .or_else(|| {
            let rel = work_dir.join("target/release").join(cli_name);
            rel.is_file().then_some(rel)
        })
        .or_else(|| {
            let dbg = work_dir.join("target/debug").join(cli_name);
            dbg.is_file().then_some(dbg)
        })
        .unwrap_or_else(|| std::path::PathBuf::from(cli_name));

    #[cfg(target_os = "linux")]
    {
        let cli_str = cli_bin.to_string_lossy().into_owned();
        let shell_cmd = format!(
            "cd {:?} && {:?} acp login; echo ''; read -p 'Press Enter to close...' _",
            work_dir.to_string_lossy(),
            cli_str
        );
        for (term, args) in [
            ("ptyxis", vec!["--", "bash", "-lc", shell_cmd.as_str()]),
            ("gnome-terminal", vec!["--", "bash", "-lc", shell_cmd.as_str()]),
            ("x-terminal-emulator", vec!["-e", "bash", "-lc", shell_cmd.as_str()]),
            ("konsole", vec!["-e", "bash", "-lc", shell_cmd.as_str()]),
            ("kitty", vec!["bash", "-lc", shell_cmd.as_str()]),
            ("alacritty", vec!["-e", "bash", "-lc", shell_cmd.as_str()]),
            ("xterm", vec!["-e", "bash", "-lc", shell_cmd.as_str()]),
        ] {
            if std::process::Command::new(term).args(&args).spawn().is_ok() {
                return Ok("Opened Antigravity sign-in terminal (`eh-cli acp login`).".into());
            }
        }
        return Err(format!("Run `{cli_str} acp login` in your terminal to sign in."));
    }

    #[cfg(windows)]
    {
        let cli_str = cli_bin.to_string_lossy().into_owned();
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "cmd", "/K", &cli_str, "acp", "login"])
            .current_dir(work_dir)
            .spawn()
            .map_err(|e| format!("Failed launching login terminal: {e}"))?;
        Ok("Opened Antigravity sign-in terminal (`eh-cli acp login`).".into())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Err(format!(
            "Run `{} acp login` in your terminal to sign in.",
            cli_bin.display()
        ))
    }
}

#[cfg(windows)]
fn window_hwnd(win: &tao::window::Window) -> isize {
    use tao::platform::windows::WindowExtWindows;
    win.hwnd()
}

#[cfg(not(windows))]
fn window_hwnd(_win: &tao::window::Window) -> isize {
    0
}

#[cfg(windows)]
fn apply_capture_exclusion(hwnd_raw: isize) {
    use std::ffi::c_void;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
    };
    if hwnd_raw != 0 {
        let hwnd = HWND(hwnd_raw as *mut c_void);
        let _ = unsafe { SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) };
    }
}

#[cfg(not(windows))]
fn apply_capture_exclusion(_hwnd_raw: isize) {}

/// Clip the Win32 floating pill HWND to an exact stadium/pill shape (`CreateRoundRectRgn`)
/// so Windows 11 DWM & WebView2 NEVER render a faint translucent rectangle around the pill!
#[cfg(windows)]
fn apply_pill_window_region(hwnd_raw: isize, width: i32, height: i32) {
    use std::ffi::c_void;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{CreateRoundRectRgn, DeleteObject, SetWindowRgn};

    if hwnd_raw == 0 || width <= 0 || height <= 0 {
        return;
    }
    unsafe {
        let rgn = CreateRoundRectRgn(0, 0, width + 1, height + 1, height, height);
        if !rgn.is_invalid() {
            let hwnd = HWND(hwnd_raw as *mut c_void);
            if SetWindowRgn(hwnd, rgn, true) == 0 {
                let _ = DeleteObject(rgn);
            }
        }
    }
}

#[cfg(not(windows))]
fn apply_pill_window_region(_hwnd_raw: isize, _width: i32, _height: i32) {}

#[cfg(windows)]
fn current_external_foreground(pill_hwnd: isize, hub_hwnd: isize) -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    let fg = unsafe { GetForegroundWindow() }.0 as isize;
    if fg != 0 && fg != pill_hwnd && fg != hub_hwnd {
        Some(fg)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn current_external_foreground(_pill_hwnd: isize, _hub_hwnd: isize) -> Option<isize> {
    None
}

#[cfg(windows)]
fn restore_foreground(hwnd_raw: isize) {
    use std::ffi::c_void;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::SetForegroundWindow;
    if hwnd_raw != 0 {
        let _ = unsafe { SetForegroundWindow(HWND(hwnd_raw as *mut c_void)) };
    }
}

#[cfg(not(windows))]
fn restore_foreground(_hwnd_raw: isize) {}

#[cfg(windows)]
struct SingleInstanceGuard(windows::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

#[cfg(windows)]
fn acquire_single_instance_lock() -> Option<SingleInstanceGuard> {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
    use windows::Win32::System::Threading::CreateMutexW;

    let name: Vec<u16> = "Local\\EventHorizonDesktopAppSingleton\0"
        .encode_utf16()
        .collect();
    unsafe {
        let handle = CreateMutexW(None, false, PCWSTR(name.as_ptr())).ok()?;
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let _ = windows::Win32::Foundation::CloseHandle(handle);
            return None;
        }
        Some(SingleInstanceGuard(handle))
    }
}

#[cfg(unix)]
struct SingleInstanceGuard(#[allow(dead_code)] std::fs::File);

#[cfg(unix)]
fn acquire_single_instance_lock() -> Option<SingleInstanceGuard> {
    use std::os::fd::AsRawFd;
    let dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    let path = std::path::PathBuf::from(dir).join("event-horizon-app.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(path)
        .ok()?;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        return None;
    }
    Some(SingleInstanceGuard(file))
}

#[cfg(not(any(windows, unix)))]
struct SingleInstanceGuard;

#[cfg(not(any(windows, unix)))]
fn acquire_single_instance_lock() -> Option<SingleInstanceGuard> {
    Some(SingleInstanceGuard)
}
