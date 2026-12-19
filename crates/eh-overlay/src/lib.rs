//! Native click-through, capture-excluded `#N` HUD overlay for Event Horizon.
//!
//! - Renders crisp `#1..#N` semantic element pills, focused/sensitive accents, dry-run/live/confirm
//!   action highlights, optional `16x9` SIAN dirty-tile outlines, and a minimal top-right status pill.
//! - Uses `WDA_EXCLUDEFROMCAPTURE` on Windows so screen capture & SIAN never see the HUD itself.
//! - Runs completely off the critical action path (non-blocking `PostMessageW` to a dedicated UI thread).

pub mod canvas;
pub mod font;
#[cfg(windows)]
pub mod win32;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eh_core::{DirtyTileMask, OverlayConfig, Rect, UiSnapshot};
use eh_proto::{OverlayConfigParams, OverlayStatusResponse};

#[derive(Debug, Clone)]
pub struct BadgeItem {
    pub id: u32,
    pub bounds: Rect,
    pub focused: bool,
    pub sensitive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighlightKind {
    DryRun,
    Live,
    AwaitingConfirm,
    Abort,
}

#[derive(Debug, Clone)]
pub struct TargetHighlight {
    pub kind: HighlightKind,
    pub bounds: Option<Rect>,
    pub point: Option<(i32, i32)>,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct DirtyTileOverlay {
    pub bounds: Rect,
    pub mask: DirtyTileMask,
}

#[derive(Debug, Clone)]
pub struct OverlayRenderInput {
    pub dry_run: bool,
    pub show_badges: bool,
    pub max_badges: usize,
    pub badge_scale: u8,
    pub window_bounds: Option<Rect>,
    pub window_label: Option<String>,
    pub badges: Vec<BadgeItem>,
    pub highlight: Option<TargetHighlight>,
    pub dirty_tiles: Option<DirtyTileOverlay>,
    pub abort_banner: Option<String>,
    pub voice_banner: Option<String>,
}

/// Shared state synchronized between `Controller` and the dedicated HUD UI thread.
pub struct OverlaySharedState {
    pub config: OverlayConfig,
    pub backend_name: String,
    pub excluded_from_capture: bool,
    pub dry_run: bool,
    pub visible: bool,
    pub drawn_badges: usize,
    pub window_bounds: Option<Rect>,
    pub window_label: Option<String>,
    pub badges: Vec<BadgeItem>,
    pub highlight: Option<(TargetHighlight, Option<Instant>)>,
    pub dirty_tiles: Option<(DirtyTileOverlay, Instant)>,
    pub abort_banner: Option<(String, Instant)>,
    pub voice_banner: Option<(String, Option<Instant>)>,
}

impl OverlaySharedState {
    pub fn new(config: OverlayConfig, backend_name: impl Into<String>) -> Self {
        Self {
            config,
            backend_name: backend_name.into(),
            excluded_from_capture: false,
            dry_run: true,
            visible: false,
            drawn_badges: 0,
            window_bounds: None,
            window_label: None,
            badges: Vec::new(),
            highlight: None,
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
        }
    }

    pub fn prune_expired(&mut self) {
        let now = Instant::now();
        if let Some((_, Some(exp))) = &self.highlight {
            if now >= *exp {
                self.highlight = None;
            }
        }
        if let Some((_, exp)) = &self.dirty_tiles {
            if now >= *exp {
                self.dirty_tiles = None;
            }
        }
        if let Some((_, exp)) = &self.abort_banner {
            if now >= *exp {
                self.abort_banner = None;
            }
        }
        if let Some((_, Some(exp))) = &self.voice_banner {
            if now >= *exp {
                self.voice_banner = None;
            }
        }
    }

    pub fn next_expiry_ms(&self) -> Option<u64> {
        let now = Instant::now();
        let mut soonest: Option<Duration> = None;
        let candidates = [
            self.highlight.as_ref().and_then(|(_, exp)| *exp),
            self.dirty_tiles.as_ref().map(|(_, exp)| *exp),
            self.abort_banner.as_ref().map(|(_, exp)| *exp),
            self.voice_banner.as_ref().and_then(|(_, exp)| *exp),
        ];
        for exp in candidates.into_iter().flatten() {
            let rem = exp.saturating_duration_since(now);
            soonest = Some(match soonest {
                Some(prev) => prev.min(rem),
                None => rem,
            });
        }
        soonest.map(|d| d.as_millis() as u64)
    }

    pub fn build_render_input(&self) -> Option<OverlayRenderInput> {
        if !self.config.enabled {
            return None;
        }
        let has_badges = self.config.show_badges && !self.badges.is_empty();
        let has_hl = self.highlight.is_some();
        let has_tiles = self.config.show_dirty_tiles && self.dirty_tiles.is_some();
        let has_abort = self.abort_banner.is_some();
        let has_voice = self.voice_banner.is_some();

        if !has_badges && !has_hl && !has_tiles && !has_abort && !has_voice {
            return None;
        }

        Some(OverlayRenderInput {
            dry_run: self.dry_run,
            show_badges: self.config.show_badges,
            max_badges: self.config.max_badges,
            badge_scale: self.config.badge_scale,
            window_bounds: self.window_bounds,
            window_label: self.window_label.clone(),
            badges: self.badges.clone(),
            highlight: self.highlight.as_ref().map(|(h, _)| h.clone()),
            dirty_tiles: if self.config.show_dirty_tiles {
                self.dirty_tiles.as_ref().map(|(d, _)| d.clone())
            } else {
                None
            },
            abort_banner: self.abort_banner.as_ref().map(|(b, _)| b.clone()),
            voice_banner: self.voice_banner.as_ref().map(|(v, _)| v.clone()),
        })
    }

    pub fn status(&mut self) -> OverlayStatusResponse {
        self.prune_expired();
        OverlayStatusResponse {
            enabled: self.config.enabled,
            visible: self.visible,
            show_badges: self.config.show_badges,
            show_dirty_tiles: self.config.show_dirty_tiles,
            badge_count: self.badges.len(),
            has_highlight: self.highlight.is_some(),
            has_dirty_tiles: self.dirty_tiles.is_some(),
            backend: self.backend_name.clone(),
            excluded_from_capture: self.excluded_from_capture,
        }
    }
}

/// Non-blocking HUD overlay sink consumed by `eh-control::Controller`.
pub trait OverlaySink: Send {
    fn shared(&self) -> &Arc<Mutex<OverlaySharedState>>;
    fn notify_changed(&self);

    fn set_dry_run(&self, dry_run: bool) {
        if let Ok(mut st) = self.shared().lock() {
            st.dry_run = dry_run;
        }
        self.notify_changed();
    }

    fn update_snapshot(&self, snap: &UiSnapshot) {
        if let Ok(mut st) = self.shared().lock() {
            st.window_bounds = if snap.window.bounds.is_valid() {
                Some(snap.window.bounds)
            } else {
                None
            };
            st.window_label = Some(format!("[{}] {}", snap.window.app, snap.window.title));
            st.badges = snap
                .elements
                .iter()
                .map(|e| BadgeItem {
                    id: e.id,
                    bounds: e.bounds,
                    focused: e.focused,
                    sensitive: e.sensitive,
                })
                .collect();
        }
        self.notify_changed();
    }

    fn show_highlight(&self, highlight: TargetHighlight, sticky: bool) {
        if let Ok(mut st) = self.shared().lock() {
            let ttl = st.config.highlight_ttl_ms.max(400);
            let exp = if sticky {
                None
            } else {
                Some(Instant::now() + Duration::from_millis(ttl))
            };
            st.highlight = Some((highlight, exp));
        }
        self.notify_changed();
    }

    fn show_dirty_tiles(&self, bounds: Rect, mask: DirtyTileMask) {
        if let Ok(mut st) = self.shared().lock() {
            if !st.config.show_dirty_tiles {
                return;
            }
            let ttl = st.config.highlight_ttl_ms.max(800);
            st.dirty_tiles = Some((
                DirtyTileOverlay { bounds, mask },
                Instant::now() + Duration::from_millis(ttl),
            ));
        }
        self.notify_changed();
    }

    fn flash_abort(&self, reason: &str) {
        if let Ok(mut st) = self.shared().lock() {
            st.highlight = None;
            st.abort_banner = Some((
                format!("INPUTS RELEASED ({reason})"),
                Instant::now() + Duration::from_millis(2400),
            ));
        }
        self.notify_changed();
    }

    fn set_voice_banner(&self, label: Option<String>, ttl_ms: Option<u64>) {
        if let Ok(mut st) = self.shared().lock() {
            st.voice_banner = label.map(|txt| {
                let exp = ttl_ms.map(|ms| Instant::now() + Duration::from_millis(ms.max(300)));
                (txt, exp)
            });
        }
        self.notify_changed();
    }

    fn show_demo(&self) {
        if let Ok(mut st) = self.shared().lock() {
            st.config.enabled = true;
            st.window_bounds = Some(Rect {
                x: 120,
                y: 90,
                w: 840,
                h: 460,
            });
            st.window_label = Some("Event Horizon HUD Demo".into());
            st.badges = vec![
                BadgeItem {
                    id: 1,
                    bounds: Rect { x: 150, y: 140, w: 140, h: 40 },
                    focused: false,
                    sensitive: false,
                },
                BadgeItem {
                    id: 2,
                    bounds: Rect { x: 310, y: 140, w: 240, h: 40 },
                    focused: true,
                    sensitive: false,
                },
                BadgeItem {
                    id: 3,
                    bounds: Rect { x: 150, y: 230, w: 220, h: 44 },
                    focused: false,
                    sensitive: false,
                },
                BadgeItem {
                    id: 4,
                    bounds: Rect { x: 150, y: 310, w: 260, h: 40 },
                    focused: false,
                    sensitive: true,
                },
            ];
            let ttl = st.config.highlight_ttl_ms.max(2500);
            st.highlight = Some((
                TargetHighlight {
                    kind: HighlightKind::DryRun,
                    bounds: Some(Rect { x: 150, y: 140, w: 140, h: 40 }),
                    point: Some((220, 160)),
                    label: "press #1 'Explorer' (click-through + capture-excluded)".into(),
                },
                Some(Instant::now() + Duration::from_millis(ttl)),
            ));
        }
        self.notify_changed();
    }

    fn apply_config(&self, patch: OverlayConfigParams) -> OverlayStatusResponse {
        let resp = {
            let mut st = self.shared().lock().unwrap();
            if let Some(v) = patch.enabled {
                st.config.enabled = v;
            }
            if let Some(v) = patch.show_badges {
                st.config.show_badges = v;
            }
            if let Some(v) = patch.show_dirty_tiles {
                st.config.show_dirty_tiles = v;
                if !v {
                    st.dirty_tiles = None;
                }
            }
            if let Some(v) = patch.highlight_ttl_ms {
                st.config.highlight_ttl_ms = v.clamp(200, 30_000);
            }
            if let Some(v) = patch.max_badges {
                st.config.max_badges = v.clamp(1, 300);
            }
            if let Some(v) = patch.badge_scale {
                st.config.badge_scale = v.clamp(1, 3);
            }
            st.status()
        };
        self.notify_changed();
        resp
    }

    fn clear(&self) -> OverlayStatusResponse {
        let resp = {
            let mut st = self.shared().lock().unwrap();
            st.window_bounds = None;
            st.window_label = None;
            st.badges.clear();
            st.highlight = None;
            st.dirty_tiles = None;
            st.abort_banner = None;
            st.voice_banner = None;
            st.visible = false;
            st.drawn_badges = 0;
            st.status()
        };
        self.notify_changed();
        resp
    }

    fn status(&self) -> OverlayStatusResponse {
        self.shared().lock().unwrap().status()
    }
}

/// Headless / mock overlay tracking full HUD state without creating an OS window.
pub struct NoopOverlay {
    shared: Arc<Mutex<OverlaySharedState>>,
}

impl NoopOverlay {
    pub fn new(config: OverlayConfig) -> Self {
        Self {
            shared: Arc::new(Mutex::new(OverlaySharedState::new(config, "noop"))),
        }
    }
}

impl OverlaySink for NoopOverlay {
    fn shared(&self) -> &Arc<Mutex<OverlaySharedState>> {
        &self.shared
    }

    fn notify_changed(&self) {
        if let Ok(mut st) = self.shared.lock() {
            st.prune_expired();
            let input = st.build_render_input();
            st.visible = input.is_some();
            st.drawn_badges = input.map(|i| i.badges.len().min(i.max_badges)).unwrap_or(0);
        }
    }
}

/// Create the default platform HUD overlay (`Win32HudOverlay` on Windows, `NoopOverlay` elsewhere).
pub fn create_default_overlay(config: OverlayConfig, headless: bool) -> Box<dyn OverlaySink> {
    if headless {
        return Box::new(NoopOverlay::new(config));
    }
    #[cfg(windows)]
    {
        match win32::Win32HudOverlay::spawn(config.clone()) {
            Ok(hud) => Box::new(hud),
            Err(e) => {
                tracing::warn!(error = %e, "Falling back to NoopOverlay");
                Box::new(NoopOverlay::new(config))
            }
        }
    }
    #[cfg(not(windows))]
    {
        Box::new(NoopOverlay::new(config))
    }
}
