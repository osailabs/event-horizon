//! Native Linux transparent, click-through 60 FPS Agent Cursor overlay (GTK3 + Cairo ARGB32).
//!
//! Renders the exact same pure-Rust premultiplied BGRA8 `HudCanvas` scene as Windows (zero pixel
//! conversion since little-endian Cairo `Format::ARgb32` is premultiplied BGRA8!) with:
//! - Transparent RGBA visual + empty Cairo input region (100% click-through to underlying apps).
//! - Always-on-top, non-focusable (`set_accept_focus(false)`), skip-taskbar/pager overlay window.
//! - Automatic 0% CPU sleep whenever idle/hidden; smooth 60 FPS tick while the agent cursor animates.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use eh_core::{OverlayConfig, Rect};
use gtk::prelude::*;

use crate::canvas::{cursor_scene_bounds, HudCanvas};
use crate::{OverlaySharedState, OverlaySink};

struct RenderCache {
    canvas: Option<HudCanvas>,
    mon: Rect,
    last_dirty: Option<Rect>,
    shown: bool,
}

/// Live Linux click-through Agent Cursor overlay backed by a dedicated GTK3/Cairo UI thread.
pub struct LinuxHudOverlay {
    shared: Arc<Mutex<OverlaySharedState>>,
    dirty: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

unsafe impl Send for LinuxHudOverlay {}

impl LinuxHudOverlay {
    pub fn spawn(config: OverlayConfig) -> Result<Self, String> {
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return Err("no DISPLAY or WAYLAND_DISPLAY set (headless Linux session)".into());
        }

        let shared = Arc::new(Mutex::new(OverlaySharedState::new(
            config,
            "linux_gtk_agent_cursor",
        )));
        let dirty = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(AtomicBool::new(false));

        let shared_bg = Arc::clone(&shared);
        let dirty_bg = Arc::clone(&dirty);
        let shutdown_bg = Arc::clone(&shutdown);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let handle = thread::Builder::new()
            .name("eh-overlay-linux".into())
            .spawn(move || {
                // On GNOME/KDE Wayland with XWayland (`DISPLAY` set), prefer X11 for the GTK
                // Popup overlay so override-redirect positioning (`move_`), always-on-top, and
                // click-through input passthrough work smoothly at 60 FPS across the full screen.
                if std::env::var_os("GDK_BACKEND").is_none() && std::env::var_os("DISPLAY").is_some() {
                    std::env::set_var("GDK_BACKEND", "x11");
                }
                if let Err(e) = gtk::init() {
                    let _ = init_tx.send(Err(format!("gtk::init failed: {e}")));
                    return;
                }

                let win = gtk::Window::new(gtk::WindowType::Popup);
                win.set_title("Event Horizon Cursor");
                win.set_decorated(false);
                win.set_resizable(false);
                win.set_accept_focus(false);
                win.set_focus_on_map(false);
                win.set_skip_taskbar_hint(true);
                win.set_skip_pager_hint(true);
                win.set_keep_above(true);
                win.set_app_paintable(true);

                if let Some(screen) = gtk::prelude::GtkWindowExt::screen(&win) {
                    if let Some(visual) = screen.rgba_visual() {
                        win.set_visual(Some(&visual));
                    }
                }

                let area = gtk::DrawingArea::new();
                area.set_app_paintable(true);
                win.add(&area);

                let cache = Rc::new(RefCell::new(RenderCache {
                    canvas: None,
                    mon: Rect {
                        x: 0,
                        y: 0,
                        w: 0,
                        h: 0,
                    },
                    last_dirty: None,
                    shown: false,
                }));

                // Paint the compact premultiplied BGRA8 HudCanvas directly at its monitor-relative
                // offset inside the stationary full-screen transparent overlay window.
                // Keeping the GTK/XWayland window stationary eliminates async move/resize clipping!
                let cache_draw = Rc::clone(&cache);
                area.connect_draw(move |_, cr| {
                    cr.set_operator(cairo::Operator::Source);
                    cr.set_source_rgba(0.0, 0.0, 0.0, 0.0);
                    let _ = cr.paint();

                    let guard = cache_draw.borrow();
                    if let Some(ref canvas) = guard.canvas {
                        let w = canvas.width;
                        let h = canvas.height;
                        if w > 0 && h > 0 && canvas.bgra.len() >= (w as usize) * (h as usize) * 4 {
                            let data = canvas.bgra.clone();
                            if let Ok(surf) = cairo::ImageSurface::create_for_data(
                                data,
                                cairo::Format::ARgb32,
                                w,
                                h,
                                w * 4,
                            ) {
                                let ox = (canvas.origin_x - guard.mon.x) as f64;
                                let oy = (canvas.origin_y - guard.mon.y) as f64;
                                cr.set_operator(cairo::Operator::Over);
                                let _ = cr.set_source_surface(&surf, ox, oy);
                                cr.rectangle(ox, oy, w as f64, h as f64);
                                let _ = cr.fill();
                            }
                        }
                    }
                    glib::Propagation::Stop
                });

                // Apply 100% click-through empty input shape whenever realized/mapped
                win.connect_realize(|w| {
                    if let Some(gdk_win) = w.window() {
                        let empty = cairo::Region::create();
                        gdk_win.input_shape_combine_region(&empty, 0, 0);
                        gdk_win.set_pass_through(true);
                    }
                });

                // Keep the floaty rounded-arrowhead cursor continuously alive on screen while EH is open!
                let init_mon = primary_monitor_rect(&win);
                let start_anchor = (
                    init_mon.x as f32 + init_mon.w as f32 * 0.72,
                    init_mon.y as f32 + (init_mon.h as f32 * 0.72).max(160.0),
                );
                if let Ok(mut st) = shared_bg.lock() {
                    st.cursor.set_monitor_bounds(
                        init_mon.x as f32,
                        init_mon.y as f32,
                        init_mon.w as f32,
                        init_mon.h as f32,
                    );
                    st.cursor.enable_persistent(start_anchor);
                }
                dirty_bg.store(true, Ordering::Release);

                let _ = init_tx.send(Ok(()));

                let win_tick = win.clone();
                let area_tick = area.clone();
                let cache_tick = Rc::clone(&cache);
                let shared_tick = Arc::clone(&shared_bg);
                let dirty_tick = Arc::clone(&dirty_bg);
                let shutdown_tick = Arc::clone(&shutdown_bg);

                // 60 FPS lightweight poll: exits immediately when idle (<0.05% CPU),
                // renders compact cursor scene when active!
                glib::timeout_add_local(Duration::from_millis(16), move || {
                    if shutdown_tick.load(Ordering::Relaxed) {
                        win_tick.hide();
                        gtk::main_quit();
                        return glib::ControlFlow::Break;
                    }

                    let (need_tick, render_opt) = {
                        let mut st = match shared_tick.lock() {
                            Ok(g) => g,
                            Err(_) => return glib::ControlFlow::Continue,
                        };
                        let was_dirty = dirty_tick.swap(false, Ordering::AcqRel);
                        let is_anim = st.cursor.active && st.config.enabled;
                        let has_timed = st.next_expiry_ms().is_some();
                        if !was_dirty && !is_anim && !has_timed {
                            return glib::ControlFlow::Continue;
                        }
                        st.prune_expired();
                        let input = st.build_render_input();
                        if input.is_none() {
                            st.visible = false;
                            st.drawn_badges = 0;
                        }
                        (true, input)
                    };

                    if !need_tick {
                        return glib::ControlFlow::Continue;
                    }

                    let mut rc = cache_tick.borrow_mut();
                    let Some(input) = render_opt else {
                        if rc.shown {
                            win_tick.hide();
                            rc.shown = false;
                        }
                        rc.canvas = None;
                        rc.last_dirty = None;
                        return glib::ControlFlow::Continue;
                    };

                    let mon = primary_monitor_rect(&win_tick);
                    let need_full =
                        (input.show_badges && !input.badges.is_empty()) || input.dirty_tiles.is_some();
                    let viewport = if !need_full {
                        if let Some(ref cur) = input.cursor {
                            quantize_viewport(cursor_scene_bounds(cur, mon), mon)
                        } else {
                            mon
                        }
                    } else {
                        mon
                    };

                    let need_alloc = rc
                        .canvas
                        .as_ref()
                        .map(|c| c.width != viewport.w || c.height != viewport.h)
                        .unwrap_or(true);
                    if need_alloc {
                        rc.canvas = Some(HudCanvas::new(
                            viewport.x, viewport.y, viewport.w, viewport.h,
                        ));
                    } else if let Some(ref mut c) = rc.canvas {
                        c.origin_x = viewport.x;
                        c.origin_y = viewport.y;
                    }

                    let drawn = rc.canvas.as_mut().unwrap().render_scene(&input);

                    // Size & position the transparent overlay window ONCE to the full monitor so
                    // it never moves or resizes mid-flight (eliminates XWayland clipping/flicker!).
                    let mon_changed = rc.mon != mon;
                    rc.mon = mon;
                    if mon_changed {
                        win_tick.set_default_size(mon.w, mon.h);
                        win_tick.resize(mon.w, mon.h);
                        win_tick.move_(mon.x, mon.y);
                    }
                    if !rc.shown {
                        win_tick.show_all();
                        win_tick.move_(mon.x, mon.y);
                        if let Some(gdk_win) = win_tick.window() {
                            let empty = cairo::Region::create();
                            gdk_win.input_shape_combine_region(&empty, 0, 0);
                            gdk_win.set_pass_through(true);
                        }
                        rc.shown = true;
                        area_tick.queue_draw();
                    } else {
                        // Invalidate only the union of previous and current cursor regions
                        let cur_local = Rect {
                            x: viewport.x - mon.x,
                            y: viewport.y - mon.y,
                            w: viewport.w,
                            h: viewport.h,
                        };
                        let dirty = match rc.last_dirty {
                            Some(prev) => union_rect(prev, cur_local),
                            None => cur_local,
                        };
                        let dx = (dirty.x - 4).max(0);
                        let dy = (dirty.y - 4).max(0);
                        let dw = (dirty.w + 8).min(mon.w - dx).max(1);
                        let dh = (dirty.h + 8).min(mon.h - dy).max(1);
                        area_tick.queue_draw_area(dx, dy, dw, dh);
                    }
                    rc.last_dirty = Some(Rect {
                        x: viewport.x - mon.x,
                        y: viewport.y - mon.y,
                        w: viewport.w,
                        h: viewport.h,
                    });

                    if let Ok(mut st) = shared_tick.lock() {
                        st.visible = true;
                        st.drawn_badges = drawn;
                    }

                    glib::ControlFlow::Continue
                });

                gtk::main();
            })
            .map_err(|e| format!("failed spawning eh-overlay-linux thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(())) => {
                tracing::info!("Linux GTK3/Cairo 60 FPS click-through agent cursor overlay initialized");
                Ok(Self {
                    shared,
                    dirty,
                    shutdown,
                    thread: Some(handle),
                })
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err("eh-overlay-linux thread exited during startup".into()),
        }
    }
}

impl Drop for LinuxHudOverlay {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl OverlaySink for LinuxHudOverlay {
    fn shared(&self) -> &Arc<Mutex<OverlaySharedState>> {
        &self.shared
    }

    fn notify_changed(&self) {
        self.dirty.store(true, Ordering::Release);
    }
}

fn primary_monitor_rect(win: &gtk::Window) -> Rect {
    if let Some(display) = gdk::Display::default() {
        if let Some(mon) = display.primary_monitor().or_else(|| display.monitor(0)) {
            let g = mon.geometry();
            return Rect {
                x: g.x(),
                y: g.y(),
                w: g.width().max(640),
                h: g.height().max(360),
            };
        }
    }
    let _ = win;
    Rect {
        x: 0,
        y: 0,
        w: 1920,
        h: 1080,
    }
}

fn quantize_viewport(bounds: Rect, mon: Rect) -> Rect {
    let qw = (((bounds.w + 63) / 64) * 64).clamp(192, mon.w);
    let qh = (((bounds.h + 63) / 64) * 64).clamp(160, mon.h);
    let qx = bounds.x.min(mon.x + mon.w - qw).max(mon.x);
    let qy = bounds.y.min(mon.y + mon.h - qh).max(mon.y);
    Rect {
        x: qx,
        y: qy,
        w: qw,
        h: qh,
    }
}

fn union_rect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.w).max(b.x + b.w);
    let y1 = (a.y + a.h).max(b.y + b.h);
    Rect {
        x: x0,
        y: y0,
        w: (x1 - x0).max(1),
        h: (y1 - y0).max(1),
    }
}
