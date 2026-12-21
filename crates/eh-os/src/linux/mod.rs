//! Native Linux `OsBackend` combining AT-SPI2 DOM, Wayland `xdg-desktop-portal`
//! (`RemoteDesktop` + `ScreenCast` + `Screenshot`), X11 (`x11rb` EWMH + `XTest` + `XGetImage`),
//! and XDG `.desktop` native app launching.

pub mod apps;
pub mod atspi;
pub mod keys;
pub mod portal;
pub mod x11;

use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use eh_core::{ElementRef, MouseButton, OsCapabilities, Rect, UiSnapshot, WindowInfo, WindowOp};

use crate::frame_diff::TiledFrameSignature;
use crate::{
    CaptureResult, CaptureTarget, CapturedFrame, LowLevelEvent, OsBackend, OsError, SnapshotOpts,
    UiScope, VerifyResult,
};

/// Global lock-free / best-effort input release hook invoked directly by `eh_safety::trigger_global_abort`.
pub fn release_all_inputs_raw() {
    if let Ok(x11) = x11::X11State::connect() {
        x11.release_all_inputs();
    }
}

pub struct LinuxBackend {
    is_wayland: bool,
    atspi: Option<atspi::AtspiState>,
    x11: Option<x11::X11State>,
    portal: Option<portal::PortalState>,
    apps: apps::AppLauncher,
    last_sig: Option<TiledFrameSignature>,
    fallback_snap_counter: u64,
}

// SAFETY: `LinuxBackend` lives exclusively on `ehd`'s dedicated `eh-os-worker` thread.
unsafe impl Send for LinuxBackend {}

impl LinuxBackend {
    pub fn new() -> Result<Self, OsError> {
        let is_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var("XDG_SESSION_TYPE")
                .map(|v| v.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false);

        let atspi = match atspi::AtspiState::connect() {
            Ok(a) => Some(a),
            Err(e) => {
                tracing::warn!(error = %e, "AT-SPI2 accessibility bus unavailable; DOM snapshots will fall back to vision");
                None
            }
        };

        let x11 = match x11::X11State::connect() {
            Ok(x) => Some(x),
            Err(e) => {
                tracing::debug!(error = %e, "X11 connection unavailable (pure Wayland or headless)");
                None
            }
        };

        let portal = match portal::PortalState::connect() {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::debug!(error = %e, "xdg-desktop-portal unavailable");
                None
            }
        };

        let apps = apps::AppLauncher::new();

        Ok(Self {
            is_wayland,
            atspi,
            x11,
            portal,
            apps,
            last_sig: None,
            fallback_snap_counter: 100_000,
        })
    }

    fn capture_raw_screen(&mut self) -> Result<(u32, u32, Vec<u8>), OsError> {
        // 1. On X11 (non-Wayland), XGetImage is instant (~5-15 ms), silent, and needs no portal prompts
        if !self.is_wayland {
            if let Some(ref x11) = self.x11 {
                let bounds = x11.screen_bounds();
                if let Ok((_, bgra)) = x11.capture_rect_bgra(bounds) {
                    return Ok((bounds.w as u32, bounds.h as u32, bgra));
                }
            }
        }

        // 2. wlroots silent CLI capture (`grim` on Sway / Hyprland — zero flash or shutter noise)
        if self.is_wayland && has_binary("grim") {
            if let Ok(frame) = capture_via_grim() {
                return Ok(frame);
            }
        }

        // 3. Wayland (GNOME / KDE): silent PipeWire ScreenCast via combined RemoteDesktop + ScreenCast
        //    portal session (one-time consent persisted via `restore_token`, < 5 ms cached frames,
        //    ZERO screen flash and ZERO camera shutter sound!).
        if let Some(ref mut p) = self.portal {
            if p.has_remote_desktop() && p.has_screencast() {
                if !p.is_session_active() {
                    if let Err(e) = p.ensure_remote_session() {
                        tracing::debug!(
                            error = %e,
                            "Wayland PipeWire ScreenCast session not active; skipping flashing Screenshot portal"
                        );
                    }
                }
                if p.is_session_active() {
                    if let Some(frame) = p.capture_pipewire_frame() {
                        return Ok(frame);
                    }
                }
            }
        }

        // 4. Optional opt-in fallback to `org.freedesktop.portal.Screenshot`.
        //    Disabled by default because GNOME Shell plays a bright white screen flash and camera
        //    shutter sound on every Screenshot portal call. Set `EH_LINUX_ALLOW_PORTAL_SCREENSHOT=1`
        //    only if you explicitly want Screenshot-portal fallback without PipeWire ScreenCast.
        let allow_flashing_screenshot = std::env::var("EH_LINUX_ALLOW_PORTAL_SCREENSHOT")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        if allow_flashing_screenshot {
            if let Some(ref p) = self.portal {
                if p.has_screenshot() {
                    if let Ok(frame) = p.capture_portal_screenshot() {
                        return Ok(frame);
                    }
                }
            }
        }

        // 5. Fallback to X11 XGetImage on non-Wayland sessions if available
        if !self.is_wayland {
            if let Some(ref x11) = self.x11 {
                let bounds = x11.screen_bounds();
                let (_, bgra) = x11.capture_rect_bgra(bounds)?;
                return Ok((bounds.w as u32, bounds.h as u32, bgra));
            }
        }

        Err(OsError::Platform(
            "silent Linux screen capture unavailable (approve the one-time PipeWire ScreenCast/RemoteDesktop portal session, or install `gst-launch-1.0` + `pipewiresrc` / `grim`; `org.freedesktop.portal.Screenshot` is disabled by default to avoid GNOME flash/shutter sound)".into(),
        ))
    }

    fn effective_input_route_wayland(&self) -> bool {
        self.is_wayland
            && self
                .portal
                .as_ref()
                .map(|p| p.has_remote_desktop())
                .unwrap_or(false)
    }

    fn inject_pointer_click(
        &mut self,
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    ) -> Result<(), OsError> {
        if self.effective_input_route_wayland() {
            if let Some(ref mut p) = self.portal {
                if p.pointer_click(x, y, button, count).is_ok() {
                    return Ok(());
                }
            }
        }
        if let Some(ref x11) = self.x11 {
            if x11.has_xtest() {
                return x11.pointer_click(x, y, button, count);
            }
        }
        Err(OsError::Platform(
            "no Linux pointer click backend succeeded (Wayland RemoteDesktop portal & XTest unavailable)".into(),
        ))
    }

    fn inject_key_chord(&mut self, keys: &[String]) -> Result<(), OsError> {
        if self.effective_input_route_wayland() {
            if let Some(ref mut p) = self.portal {
                if p.key_chord(keys).is_ok() {
                    return Ok(());
                }
            }
        }
        if let Some(ref x11) = self.x11 {
            if x11.has_xtest() {
                return x11.key_chord(keys);
            }
        }
        Err(OsError::Platform(
            "no Linux keyboard injection backend succeeded".into(),
        ))
    }

    fn inject_type_text(&mut self, text: &str) -> Result<(), OsError> {
        if self.effective_input_route_wayland() {
            if let Some(ref mut p) = self.portal {
                if p.type_text(text).is_ok() {
                    return Ok(());
                }
            }
        }
        if let Some(ref x11) = self.x11 {
            if x11.has_xtest() {
                return x11.type_text(text);
            }
        }
        if self.is_wayland && has_binary("wtype") {
            let status = Command::new("wtype")
                .arg("--")
                .arg(text)
                .status()
                .map_err(|e| OsError::Platform(format!("wtype failed: {e}")))?;
            if status.success() {
                return Ok(());
            }
        }
        Err(OsError::Platform(
            "no Linux text typing backend succeeded".into(),
        ))
    }
}

impl OsBackend for LinuxBackend {
    fn capabilities(&self) -> OsCapabilities {
        let mut notes = Vec::new();
        let session = if self.is_wayland { "wayland" } else { "x11" };
        notes.push(format!("Linux session: {session}"));

        if self.atspi.is_some() {
            notes.push("AT-SPI2 D-Bus accessibility active".into());
            if !is_gnome_a11y_enabled() {
                notes.push(
                    "Tip: run `gsettings set org.gnome.desktop.interface toolkit-accessibility true` for rich GTK/Electron #1..#N DOM trees".into(),
                );
            }
        } else {
            notes.push("AT-SPI2 unavailable (vision fallback active)".into());
        }

        if let Some(ref p) = self.portal {
            if p.has_remote_desktop() {
                notes.push("xdg-desktop-portal RemoteDesktop + ScreenCast available (persistent restore_token)".into());
            } else if p.has_screenshot() {
                notes.push("xdg-desktop-portal Screenshot available".into());
            }
        }
        if let Some(ref x) = self.x11 {
            notes.push(format!(
                "X11 connected ({}x{}, XTest={})",
                x.screen_bounds().w,
                x.screen_bounds().h,
                x.has_xtest()
            ));
        }

        let has_evdev = has_readable_evdev_keyboard();
        if has_evdev {
            notes.push("Global double-Esc kill switch via /dev/input evdev active".into());
        } else if self.x11.is_some() {
            notes.push("Double-Esc kill switch via X11 keymap active (add user to `input` group for global Wayland evdev)".into());
        }

        let has_capture = self
            .portal
            .as_ref()
            .map(|p| p.has_screenshot() || p.has_remote_desktop())
            .unwrap_or(false)
            || self.x11.is_some()
            || has_binary("grim");

        let has_inject = self
            .portal
            .as_ref()
            .map(|p| p.has_remote_desktop())
            .unwrap_or(false)
            || self.x11.as_ref().map(|x| x.has_xtest()).unwrap_or(false);

        OsCapabilities {
            platform: format!("linux-{session}"),
            uia_dom: self.atspi.is_some(),
            screen_capture: has_capture,
            input_injection: has_inject,
            global_kill_switch: has_evdev || self.x11.is_some(),
            per_monitor_dpi: true,
            elevated_process: unsafe { libc::geteuid() == 0 },
            notes,
        }
    }

    fn active_window(&self) -> Result<WindowInfo, OsError> {
        if let Some(ref atspi) = self.atspi {
            if let Ok(w) = atspi.active_window() {
                return Ok(w.info);
            }
        }
        if let Some(ref x11) = self.x11 {
            if let Ok(w) = x11.active_window() {
                return Ok(w);
            }
        }
        // Wayland fallback when toolkit-accessibility is off and no XWayland window is focused:
        // expose the active desktop surface so vision/keyboard control still functions seamlessly!
        if self.is_wayland || self.portal.is_some() {
            let bounds = self
                .portal
                .as_ref()
                .and_then(|p| p.stream_bounds())
                .or_else(|| self.x11.as_ref().map(|x| x.screen_bounds()))
                .unwrap_or(Rect {
                    x: 0,
                    y: 0,
                    w: 1920,
                    h: 1080,
                });
            return Ok(WindowInfo {
                id: "wayland:desktop".into(),
                pid: 0,
                app: "desktop".into(),
                title: "Wayland Desktop".into(),
                bounds,
                is_elevated: false,
            });
        }
        Err(OsError::NoActiveWindow)
    }

    fn snapshot_ui(&mut self, _scope: UiScope, opts: &SnapshotOpts) -> Result<UiSnapshot, OsError> {
        let t0 = Instant::now();
        if let Some(ref mut atspi) = self.atspi {
            if let Ok(active_ref) = atspi.active_window() {
                return atspi.snapshot_active_window(active_ref, opts);
            }
        }

        // Window has no AT-SPI2 tree (e.g. game, Electron without a11y flag, or pure Wayland):
        // return an opaque snapshot so Tier 2/3 vision automatically engages!
        let window = self.active_window()?;
        for ex in &opts.excluded_apps {
            let ex_lc = ex.to_ascii_lowercase();
            if window.app.to_ascii_lowercase().contains(&ex_lc)
                || window.title.to_ascii_lowercase().contains(&ex_lc)
            {
                return Err(OsError::ExcludedApp(window.app));
            }
        }
        self.fallback_snap_counter += 1;
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok(UiSnapshot {
            snapshot_id: self.fallback_snap_counter,
            window,
            elements: Vec::new(),
            truncated: false,
            dom_opaque: true,
            hash: format!("{:016x}", self.fallback_snap_counter),
            elapsed_ms,
        })
    }

    fn lookup_element_ref(
        &self,
        snapshot_id: u64,
        element_id: u32,
    ) -> Result<ElementRef, OsError> {
        if let Some(ref atspi) = self.atspi {
            return atspi.lookup_element_ref(snapshot_id, element_id);
        }
        Err(OsError::ElementNotFound(element_id))
    }

    fn capture_frame(
        &mut self,
        target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError> {
        let t0 = Instant::now();
        let (full_w, full_h, full_bgra) = self.capture_raw_screen()?;

        let (bounds, width, height, bgra) = match target {
            CaptureTarget::PrimaryScreen => (
                Rect {
                    x: 0,
                    y: 0,
                    w: full_w as i32,
                    h: full_h as i32,
                },
                full_w,
                full_h,
                full_bgra,
            ),
            CaptureTarget::ActiveWindow => {
                let win_bounds = self
                    .active_window()
                    .ok()
                    .map(|w| w.bounds)
                    .filter(|b| b.is_valid() && b.w <= full_w as i32 && b.h <= full_h as i32);
                if let Some(wb) = win_bounds {
                    if let Some((cb, cw, ch, cropped)) = crop_bgra(&full_bgra, full_w, full_h, wb) {
                        (cb, cw, ch, cropped)
                    } else {
                        (
                            Rect {
                                x: 0,
                                y: 0,
                                w: full_w as i32,
                                h: full_h as i32,
                            },
                            full_w,
                            full_h,
                            full_bgra,
                        )
                    }
                } else {
                    (
                        Rect {
                            x: 0,
                            y: 0,
                            w: full_w as i32,
                            h: full_h as i32,
                        },
                        full_w,
                        full_h,
                        full_bgra,
                    )
                }
            }
        };

        let sig = TiledFrameSignature::from_bgra(&bgra, width, height);
        let dirty_mask = sig.diff(self.last_sig.as_ref(), bounds);
        let frame_hash = sig.frame_hash;
        self.last_sig = Some(sig);

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        if since_hash == Some(frame_hash) && dirty_mask.dirty_count == 0 {
            return Ok(CaptureResult::Unchanged {
                width,
                height,
                frame_hash,
                elapsed_ms,
            });
        }

        Ok(CaptureResult::Changed(CapturedFrame {
            width,
            height,
            bounds,
            frame_hash,
            dirty_mask,
            bgra,
            elapsed_ms,
        }))
    }

    fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError> {
        if let Some(ref atspi) = self.atspi {
            return atspi.verify_element(handle, tolerance_px);
        }
        Err(OsError::ElementNotFound(handle.element_id))
    }

    fn inject(&mut self, event: LowLevelEvent) -> Result<(), OsError> {
        match event {
            LowLevelEvent::SemanticPress {
                snapshot_id,
                element_id,
                fallback_center,
            } => {
                if let Some(ref atspi) = self.atspi {
                    if atspi.try_semantic_press(snapshot_id, element_id).unwrap_or(false) {
                        return Ok(());
                    }
                }
                self.inject_pointer_click(
                    fallback_center.0,
                    fallback_center.1,
                    MouseButton::Left,
                    1,
                )
            }
            LowLevelEvent::SemanticSetValue {
                snapshot_id,
                element_id,
                fallback_center,
                text,
                submit,
            } => {
                let semantic_ok = self
                    .atspi
                    .as_ref()
                    .and_then(|a| a.try_semantic_set_value(snapshot_id, element_id, &text).ok())
                    .unwrap_or(false);
                if !semantic_ok {
                    self.inject_pointer_click(
                        fallback_center.0,
                        fallback_center.1,
                        MouseButton::Left,
                        1,
                    )?;
                    thread::sleep(Duration::from_millis(35));
                    let _ = self.inject_key_chord(&["ctrl".into(), "a".into()]);
                    thread::sleep(Duration::from_millis(20));
                    self.inject_type_text(&text)?;
                }
                if submit {
                    thread::sleep(Duration::from_millis(25));
                    self.inject_key_chord(&["enter".into()])?;
                }
                Ok(())
            }
            LowLevelEvent::PointerClick {
                x,
                y,
                button,
                count,
            } => self.inject_pointer_click(x, y, button, count),
            LowLevelEvent::PointerMove { x, y } => {
                if self.effective_input_route_wayland() {
                    if let Some(ref mut p) = self.portal {
                        if p.pointer_move_abs(x, y).is_ok() {
                            return Ok(());
                        }
                    }
                }
                if let Some(ref x11) = self.x11 {
                    return x11.pointer_move_abs(x, y);
                }
                Err(OsError::Platform("no Linux pointer move backend available".into()))
            }
            LowLevelEvent::PointerMoveRel { dx, dy } => {
                if self.effective_input_route_wayland() {
                    if let Some(ref mut p) = self.portal {
                        if p.pointer_move_rel(dx, dy).is_ok() {
                            return Ok(());
                        }
                    }
                }
                if let Some(ref x11) = self.x11 {
                    return x11.pointer_move_rel(dx, dy);
                }
                Err(OsError::Platform("no Linux relative pointer backend available".into()))
            }
            LowLevelEvent::PointerDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                duration_ms,
            } => {
                if self.effective_input_route_wayland() {
                    if let Some(ref mut p) = self.portal {
                        if p.pointer_drag(from_x, from_y, to_x, to_y, button, duration_ms)
                            .is_ok()
                        {
                            return Ok(());
                        }
                    }
                }
                if let Some(ref x11) = self.x11 {
                    return x11.pointer_drag(from_x, from_y, to_x, to_y, button, duration_ms);
                }
                Err(OsError::Platform("no Linux pointer drag backend available".into()))
            }
            LowLevelEvent::Scroll {
                dx,
                dy,
                unit,
                at,
                modifiers,
            } => {
                if self.effective_input_route_wayland() {
                    if let Some(ref mut p) = self.portal {
                        if p.scroll(dx, dy, unit, at, &modifiers).is_ok() {
                            return Ok(());
                        }
                    }
                }
                if let Some(ref x11) = self.x11 {
                    return x11.scroll(dx, dy, unit, at, &modifiers);
                }
                Err(OsError::Platform("no Linux scroll backend available".into()))
            }
            LowLevelEvent::KeyChord { keys } => self.inject_key_chord(&keys),
            LowLevelEvent::KeyHold { keys, hold_ms } => {
                if self.effective_input_route_wayland() {
                    if let Some(ref mut p) = self.portal {
                        if p.key_hold(&keys, hold_ms).is_ok() {
                            return Ok(());
                        }
                    }
                }
                if let Some(ref x11) = self.x11 {
                    return x11.key_hold(&keys, hold_ms);
                }
                Err(OsError::Platform("no Linux key hold backend available".into()))
            }
            LowLevelEvent::TypeText { text } => self.inject_type_text(&text),
            LowLevelEvent::FocusWindow { window_id } => {
                if window_id.starts_with("atspi:") {
                    if let Some(ref atspi) = self.atspi {
                        return atspi.focus_window_by_id(&window_id);
                    }
                }
                if window_id.starts_with("x11:") {
                    if let Some(ref x11) = self.x11 {
                        return x11.focus_window_id(&window_id);
                    }
                }
                Err(OsError::Platform(format!(
                    "cannot focus window id '{window_id}'"
                )))
            }
            LowLevelEvent::WindowControl { op, target } => {
                if op == WindowOp::Focus {
                    if let Some(ref t) = target {
                        // 1. On GNOME Wayland, clicking the app's live Dock button raises/focuses
                        //    native Wayland & Snap windows (like Firefox) reliably without
                        //    hitting compositor focus-stealing prevention!
                        if let Some(pt) = self
                            .atspi
                            .as_ref()
                            .and_then(|a| a.find_shell_dock_button(t))
                        {
                            tracing::info!(
                                target = %t,
                                x = pt.0,
                                y = pt.1,
                                "Focusing Linux window via GNOME Shell dock button"
                            );
                            return self.inject_pointer_click(pt.0, pt.1, MouseButton::Left, 1);
                        }
                        // 2. Try X11 _NET_ACTIVE_WINDOW for X11/XWayland apps
                        if let Some(ref x11) = self.x11 {
                            if x11.window_control(op, Some(t.as_str())).is_ok() {
                                return Ok(());
                            }
                        }
                        // 3. Try AT-SPI2 GrabFocus
                        if let Some(ref atspi) = self.atspi {
                            if atspi.focus_window_matching(t).is_ok() {
                                return Ok(());
                            }
                        }
                        // 4. Last resort: activate/launch via XDG desktop entry (single-instance
                        //    apps raise their existing window)
                        if self.apps.launch(t).is_ok() {
                            return Ok(());
                        }
                        return Err(OsError::Platform(format!(
                            "could not find or focus window matching '{t}'"
                        )));
                    }
                    return Ok(());
                }

                if let Some(ref x11) = self.x11 {
                    if x11.window_control(op, target.as_deref()).is_ok() {
                        return Ok(());
                    }
                }
                // Wayland desktop shortcut fallback for active window operations
                match op {
                    WindowOp::Close => self.inject_key_chord(&["alt".into(), "f4".into()]),
                    WindowOp::Minimize => self.inject_key_chord(&["super".into(), "h".into()]),
                    WindowOp::Maximize => self.inject_key_chord(&["super".into(), "up".into()]),
                    WindowOp::Restore => self.inject_key_chord(&["super".into(), "down".into()]),
                    WindowOp::Focus => Ok(()),
                }
            }
            LowLevelEvent::LaunchApp { query } => {
                let _ = self.apps.launch(&query)?;
                Ok(())
            }
        }
    }

    fn release_all_inputs(&mut self) -> Result<(), OsError> {
        if let Some(ref p) = self.portal {
            p.release_all_inputs();
        }
        if let Some(ref x11) = self.x11 {
            x11.release_all_inputs();
        }
        Ok(())
    }

    fn cursor_position(&self) -> Option<(i32, i32)> {
        self.x11.as_ref()?.cursor_position()
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        let mut out = Vec::new();
        if let Some(ref atspi) = self.atspi {
            out.extend(atspi.list_windows());
        }
        if let Some(ref x11) = self.x11 {
            for w in x11.list_windows() {
                let dup = out.iter().any(|e| {
                    (e.pid > 0 && e.pid == w.pid && e.title == w.title)
                        || (e.app.eq_ignore_ascii_case(&w.app) && e.title == w.title)
                });
                if !dup {
                    out.push(w);
                }
            }
        }
        out
    }

    fn installed_app_names(&self) -> Vec<String> {
        self.apps.installed_names()
    }

    fn resolve_focus_target(&self, query: &str) -> Option<(i32, i32)> {
        self.atspi
            .as_ref()
            .and_then(|a| a.find_shell_dock_button(query))
            .or_else(|| {
                let ql = query.trim().to_ascii_lowercase();
                self.list_windows()
                    .into_iter()
                    .find(|w| {
                        w.bounds.is_valid()
                            && (w.app.to_ascii_lowercase().contains(&ql)
                                || w.title.to_ascii_lowercase().contains(&ql))
                    })
                    .map(|w| w.bounds.center())
            })
    }
}

fn crop_bgra(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    req: Rect,
) -> Option<(Rect, u32, u32, Vec<u8>)> {
    let x0 = req.x.clamp(0, (src_w as i32 - 1).max(0)) as usize;
    let y0 = req.y.clamp(0, (src_h as i32 - 1).max(0)) as usize;
    let x1 = (req.x + req.w).clamp(x0 as i32 + 1, src_w as i32) as usize;
    let y1 = (req.y + req.h).clamp(y0 as i32 + 1, src_h as i32) as usize;
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw == 0 || ch == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(cw * ch * 4);
    let stride = src_w as usize * 4;
    for y in y0..y1 {
        let row = y * stride + x0 * 4;
        out.extend_from_slice(&src[row..row + cw * 4]);
    }
    Some((
        Rect {
            x: x0 as i32,
            y: y0 as i32,
            w: cw as i32,
            h: ch as i32,
        },
        cw as u32,
        ch as u32,
        out,
    ))
}

fn has_binary(name: &str) -> bool {
    static PATH_CACHE: OnceLock<Vec<std::path::PathBuf>> = OnceLock::new();
    let dirs = PATH_CACHE.get_or_init(|| {
        std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default()
    });
    dirs.iter().any(|d| d.join(name).is_file())
}

fn capture_via_grim() -> Result<(u32, u32, Vec<u8>), OsError> {
    let tmp = std::env::temp_dir().join(format!("eh-grim-{}.png", std::process::id()));
    let status = Command::new("grim")
        .arg(&tmp)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| OsError::Platform(format!("grim failed: {e}")))?;
    if !status.success() {
        return Err(OsError::Platform("grim exited with error".into()));
    }
    let res = portal::decode_png_to_bgra(&tmp);
    let _ = std::fs::remove_file(&tmp);
    res
}

fn is_gnome_a11y_enabled() -> bool {
    Command::new("gsettings")
        .args(["get", "org.gnome.desktop.interface", "toolkit-accessibility"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "true")
        .unwrap_or(false)
}

fn has_readable_evdev_keyboard() -> bool {
    let Ok(rd) = std::fs::read_dir("/dev/input") else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        if name.to_string_lossy().starts_with("event") {
            if std::fs::File::open(ent.path()).is_ok() {
                return true;
            }
        }
    }
    false
}
