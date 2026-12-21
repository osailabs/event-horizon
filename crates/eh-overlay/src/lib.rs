//! Native click-through, capture-excluded Skydive/Freefall floating Agent Cursor overlay.
//!
//! - Default mode renders a smooth 60 FPS floating vector agent cursor that gently hovers while
//!   thinking/listening, swoops along curved Bezier arcs with a glowing trail to action targets,
//!   and emits crisp sonar click ripples on arrival — with ZERO desktop box clutter.
//! - Uses `WDA_EXCLUDEFROMCAPTURE` on Windows so screen capture, SIAN, and Bonsai vision never
//!   see the agent cursor itself.
//! - Releases its DIB and stops its animation timer (`0% CPU`, `0 MB`) automatically when idle.

pub mod canvas;
pub mod cursor;
pub mod font;
#[cfg(windows)]
pub mod win32;
#[cfg(target_os = "linux")]
pub mod linux;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eh_core::{DirtyTileMask, OverlayConfig, Rect, UiSnapshot};
use eh_proto::{OverlayConfigParams, OverlayStatusResponse};

pub use cursor::{AgentCursorMood, AgentCursorState, CursorRenderFrame};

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
    pub cursor: Option<CursorRenderFrame>,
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
    pub cursor: AgentCursorState,
}

impl OverlaySharedState {
    pub fn new(config: OverlayConfig, backend_name: impl Into<String>) -> Self {
        Self {
            config,
            backend_name: backend_name.into(),
            excluded_from_capture: false,
            dry_run: false,
            visible: false,
            drawn_badges: 0,
            window_bounds: None,
            window_label: None,
            badges: Vec::new(),
            highlight: None,
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
            cursor: AgentCursorState::default(),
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

    pub fn build_render_input(&mut self) -> Option<OverlayRenderInput> {
        if !self.config.enabled {
            return None;
        }
        let cursor_frame = self.cursor.tick(Instant::now());
        let has_badges = self.config.show_badges && !self.badges.is_empty();
        let has_tiles = self.config.show_dirty_tiles && self.dirty_tiles.is_some();
        let has_cursor = cursor_frame.is_some();

        if !has_badges && !has_tiles && !has_cursor {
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
            cursor: cursor_frame,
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
            has_highlight: self.highlight.is_some() || self.cursor.active,
            has_dirty_tiles: self.dirty_tiles.is_some(),
            backend: self.backend_name.clone(),
            excluded_from_capture: self.excluded_from_capture,
        }
    }
}

/// Non-blocking HUD & Agent Cursor sink consumed by `eh-control::Controller`.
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
        let should_notify = {
            if let Ok(mut st) = self.shared().lock() {
                st.window_bounds = if snap.window.bounds.is_valid() {
                    st.cursor.set_work_region(Some((
                        snap.window.bounds.x as f32,
                        snap.window.bounds.y as f32,
                        snap.window.bounds.w as f32,
                        snap.window.bounds.h as f32,
                    )));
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
                st.config.show_badges
            } else {
                false
            }
        };
        if should_notify {
            self.notify_changed();
        }
    }

    /// Float the Skydive/Freefall agent cursor gently near `anchor` with a mood & optional tag.
    fn cursor_hover(
        &self,
        anchor: Option<(i32, i32)>,
        mood: AgentCursorMood,
        label: Option<String>,
        keep_alive: bool,
        ttl_ms: Option<u64>,
    ) {
        if let Ok(mut st) = self.shared().lock() {
            let effective_anchor = anchor.or_else(|| {
                if st.cursor.active {
                    None
                } else {
                    st.window_bounds.map(|b| (b.x + b.w / 2, b.y + b.h / 2))
                }
            });
            st.cursor
                .set_hover(effective_anchor, mood, label, keep_alive, ttl_ms);
        }
        self.notify_changed();
    }

    /// Swoop the rotating navigation arrowhead cursor along a curved Bezier arc to `target`.
    fn cursor_fly_to(
        &self,
        target: (i32, i32),
        mood: AgentCursorMood,
        label: Option<String>,
        click_ripple: bool,
        keep_alive: bool,
    ) {
        if let Ok(mut st) = self.shared().lock() {
            let hold_ms = st.config.highlight_ttl_ms.clamp(220, 1200);
            st.cursor
                .fly_to(target, mood, label, click_ripple, keep_alive, hold_ms);
        }
        self.notify_changed();
    }

    /// Hide the agent cursor (or relax gracefully to calm hover when persistent mode is active).
    fn cursor_hide(&self) {
        if let Ok(mut st) = self.shared().lock() {
            st.cursor.relax_or_hide();
        }
        self.notify_changed();
    }

    /// Wake the floating Black-Hole cursor attentively when the user starts speaking.
    fn cursor_wake_speaking(&self) {
        if let Ok(mut st) = self.shared().lock() {
            st.cursor.wake_speaking();
        }
        self.notify_changed();
    }

    /// Launch Doppler-violet exploratory scanning swoops across the workspace while AI is thinking.
    fn cursor_start_thinking(&self, label: Option<String>) {
        if let Ok(mut st) = self.shared().lock() {
            st.cursor.start_thinking_scan(label);
        }
        self.notify_changed();
    }

    /// Animate a crisp directional flick swoop when scrolling the desktop.
    fn cursor_scroll_flick(&self, dx: i32, dy: i32, at: Option<(i32, i32)>) {
        if let Ok(mut st) = self.shared().lock() {
            let hold_ms = st.config.highlight_ttl_ms.clamp(240, 900);
            st.cursor.flick_scroll(dx, dy, at, hold_ms);
        }
        self.notify_changed();
    }

    fn show_highlight(&self, highlight: TargetHighlight, sticky: bool) {
        if let Ok(mut st) = self.shared().lock() {
            let ttl = st.config.highlight_ttl_ms.clamp(220, 3000);
            let exp = if sticky {
                None
            } else {
                Some(Instant::now() + Duration::from_millis(ttl))
            };
            let target_pt = highlight
                .point
                .or_else(|| highlight.bounds.map(|b| b.center()));
            let short_tag = clean_cursor_action_tag(&highlight.label);
            let mood = match highlight.kind {
                HighlightKind::Abort | HighlightKind::AwaitingConfirm => AgentCursorMood::Abort,
                HighlightKind::Live | HighlightKind::DryRun => AgentCursorMood::Acting,
            };
            if let Some(pt) = target_pt {
                st.cursor
                    .fly_to(pt, mood, Some(short_tag), true, sticky, ttl);
            } else if !short_tag.is_empty() {
                let anchor = if st.cursor.active {
                    None
                } else {
                    st.window_bounds.map(|b| (b.x + b.w / 2, b.y + b.h / 2))
                };
                st.cursor
                    .set_hover(anchor, mood, Some(short_tag), sticky, Some(ttl));
            }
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
                Instant::now() + Duration::from_millis(1200),
            ));
            st.cursor.trigger_abort(Some("Stopped".into()));
        }
        self.notify_changed();
    }

    fn set_voice_banner(&self, label: Option<String>, ttl_ms: Option<u64>) {
        if let Ok(mut st) = self.shared().lock() {
            st.voice_banner = label.clone().map(|txt| {
                let exp = ttl_ms.map(|ms| Instant::now() + Duration::from_millis(ms.max(300)));
                (txt, exp)
            });

            match label {
                None => {
                    if !st.cursor.keep_alive || st.cursor.mood == AgentCursorMood::Listening {
                        st.cursor.relax_or_hide();
                    }
                }
                Some(txt) => {
                    let upper = txt.to_ascii_uppercase();
                    if upper.starts_with("MIC: SPEAKING") {
                        st.cursor.wake_speaking();
                        return;
                    }
                    if upper.starts_with("MIC:") {
                        if !st.cursor.keep_alive {
                            st.cursor.relax_or_hide();
                        }
                        return;
                    }
                    let (mood, clean_tag, keep_alive) = if upper.contains("DONE")
                        || upper.contains("COMPLETE")
                    {
                        (AgentCursorMood::Done, "Done".into(), false)
                    } else if upper.contains("THINKING")
                        || upper.contains("PLANNING")
                        || upper.contains("GUIDED [")
                        || upper.contains("AUTO E2E")
                        || upper.contains("RECOVERING")
                        || upper.starts_with("ACP:")
                    {
                        st.cursor.start_thinking_scan(Some("Thinking...".into()));
                        return;
                    } else if upper.contains("ERR") || upper.contains("BLOCKER") {
                        (
                            AgentCursorMood::Abort,
                            clean_cursor_action_tag(&txt),
                            false,
                        )
                    } else {
                        (
                            AgentCursorMood::Acting,
                            clean_cursor_action_tag(&txt),
                            false,
                        )
                    };

                    let effective_ttl = if keep_alive {
                        None
                    } else {
                        Some(ttl_ms.unwrap_or(st.config.highlight_ttl_ms).clamp(220, 1200))
                    };
                    let anchor = if st.cursor.active {
                        None
                    } else {
                        st.window_bounds.map(|b| (b.x + b.w / 2, b.y + b.h / 2))
                    };
                    st.cursor
                        .set_hover(anchor, mood, Some(clean_tag), keep_alive, effective_ttl);
                }
            }
        }
        self.notify_changed();
    }

    fn show_demo(&self) {
        if let Ok(mut st) = self.shared().lock() {
            st.config.enabled = true;
            let (ox, oy) = st
                .window_bounds
                .map(|b| (b.x, b.y))
                .unwrap_or((0, 0));
            st.cursor.start_demo(ox, oy);
        }
        self.notify_changed();
    }

    fn apply_config(&self, patch: OverlayConfigParams) -> OverlayStatusResponse {
        let resp = {
            let mut st = self.shared().lock().unwrap();
            if let Some(v) = patch.enabled {
                st.config.enabled = v;
                if !v {
                    st.cursor.hide();
                }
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
            st.cursor.hide();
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

/// Extract a crisp, human-friendly tag (e.g., `"Settings"`, `"Search"`, `"Scroll"`) from verbose action summaries.
fn clean_cursor_action_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    let lc = trimmed.to_ascii_lowercase();
    if lc.starts_with("minimize ")
        || lc.starts_with("maximize ")
        || lc.starts_with("restore ")
        || lc.starts_with("focus ")
        || lc.starts_with("close ")
    {
        return trimmed.replace('\'', "").chars().take(22).collect();
    }
    if lc.starts_with("launch_app") {
        if let Some(start) = trimmed.find('\'') {
            if let Some(end_rel) = trimmed[start + 1..].find('\'') {
                let inner = trimmed[start + 1..start + 1 + end_rel].trim();
                if !inner.is_empty() {
                    return format!("Open {inner}").chars().take(22).collect();
                }
            }
        }
        return "Launch".into();
    }
    if lc.starts_with("pointer_drag") {
        return "Drag".into();
    }
    if lc.starts_with("key_hold") {
        if let Some(s) = trimmed.find('[') {
            if let Some(e) = trimmed[s + 1..].find(']') {
                return format!("Hold {}", &trimmed[s + 1..s + 1 + e])
                    .chars()
                    .take(20)
                    .collect();
            }
        }
        return "Hold".into();
    }
    // If summary has single-quoted element name like `press #17 (button 'Settings') at ...`, pull `'Settings'`!
    if let Some(start) = trimmed.find('\'') {
        if let Some(end_rel) = trimmed[start + 1..].find('\'') {
            let inner = trimmed[start + 1..start + 1 + end_rel].trim();
            if !inner.is_empty() && inner != "<REDACTED>" {
                return inner.chars().take(22).collect();
            }
        }
    }
    if lc.starts_with("scroll") {
        return "Scroll".into();
    }
    if lc.starts_with("type_text") {
        return "Typing...".into();
    }
    if lc.starts_with("key_chord") {
        if let Some(s) = trimmed.find('[') {
            if let Some(e) = trimmed[s + 1..].find(']') {
                return trimmed[s + 1..s + 1 + e].chars().take(20).collect();
            }
        }
        return "Shortcut".into();
    }
    if lc.starts_with("pointer_click") {
        return "Click".into();
    }
    if lc.starts_with("pointer_move") {
        return "Move".into();
    }
    trimmed.chars().take(22).collect()
}

/// Headless / mock overlay tracking full HUD & cursor state without creating an OS window.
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
            st.drawn_badges = input
                .filter(|i| i.show_badges)
                .map(|i| i.badges.len().min(i.max_badges))
                .unwrap_or(0);
        }
    }
}

/// Create the default platform overlay (`Win32HudOverlay` on Windows, `LinuxHudOverlay` on Linux, `NoopOverlay` elsewhere).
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
    #[cfg(target_os = "linux")]
    {
        match linux::LinuxHudOverlay::spawn(config.clone()) {
            Ok(hud) => Box::new(hud),
            Err(e) => {
                tracing::warn!(error = %e, "Falling back to NoopOverlay");
                Box::new(NoopOverlay::new(config))
            }
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Box::new(NoopOverlay::new(config))
    }
}
