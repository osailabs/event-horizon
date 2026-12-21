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
    viewport: Rect,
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
                    viewport: Rect {
                        x: 0,
                        y: 0,
                        w: 1,
                        h: 1,
                    },
                    shown: false,
                }));

                // Paint premultiplied BGRA8 HudCanvas directly into Cairo surface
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
                                cr.set_operator(cairo::Operator::Over);
                                let _ = cr.set_source_surface(&surf, 0.0, 0.0);
                                let _ = cr.paint();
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
                    let moved_or_resized = rc.viewport != viewport;
                    rc.viewport = viewport;

                    if moved_or_resized {
                        win_tick.resize(viewport.w, viewport.h);
                        win_tick.move_(viewport.x, viewport.y);
                    }
                    if !rc.shown {
                        win_tick.show_all();
                        if let Some(gdk_win) = win_tick.window() {
                            let empty = cairo::Region::create();
                            gdk_win.input_shape_combine_region(&empty, 0, 0);
                            gdk_win.set_pass_through(true);
                        }
                        rc.shown = true;
                    }
                    area_tick.queue_draw();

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
