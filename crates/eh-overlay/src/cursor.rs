//! Animated 60 FPS Skydive / Claude Computer Use style floaty rounded-arrowhead cursor physics.
//!
//! Pure CPU kinematics with zero external deps:
//! - Velocity-continuous 2D spring-damper tracking a curved Bezier guide path for fast,
//!   expressive swoops that chain seamlessly across targets without stop-start jerks
//! - Speed-coupled aerodynamic banking, elevation lift, and tactile click-squish on impact
//! - High-density 360 ms silky comet ribbon trail emanating cleanly from the rounded tail arch
//! - Weightless organic Lissajous hover float while thinking or listening
//! - Automatic smooth opacity fadeout -> 0% CPU / 0 MB surface when idle

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentCursorMood {
    Hidden,
    Thinking,
    Acting,
    Listening,
    Done,
    Abort,
}

#[derive(Debug, Clone)]
pub struct ClickRipple {
    pub x: f32,
    pub y: f32,
    pub started_at: Instant,
    pub duration_ms: f32,
    pub mood: AgentCursorMood,
}

#[derive(Debug, Clone)]
pub struct TrailSample {
    pub x: f32,
    pub y: f32,
    pub age_frac: f32, // 0.0 = newest, 1.0 = oldest
    pub speed_norm: f32, // 0.0..=1.0 instantaneous motion intensity
}

#[derive(Debug, Clone)]
pub struct RippleSnapshot {
    pub x: f32,
    pub y: f32,
    pub progress: f32, // 0.0..=1.0
    pub mood: AgentCursorMood,
}

/// Neutral resting heading (radians) pointing cleanly upper-left (~10:40 o'clock).
pub const REST_ANGLE_RAD: f32 = -2.22;

/// Immutable per-frame snapshot handed to `HudCanvas` for anti-aliased SDF rasterization.
#[derive(Debug, Clone)]
pub struct CursorRenderFrame {
    pub x: f32,
    pub y: f32,
    /// Instantaneous nose heading in radians (`0` = +X right, `+PI/2` = +Y down).
    pub angle_rad: f32,
    /// Dynamic scale multiplier (`~0.85` brief press squish on click, `1.0` resting).
    pub scale: f32,
    /// Aerodynamic flight lift (`0.0` resting on glass .. `1.0` fast glide across screen).
    pub lift: f32,
    pub mood: AgentCursorMood,
    pub opacity: f32,     // 0.0..=1.0
    pub pulse_phase: f32, // radians for ambient glow breathing
    pub label: Option<String>,
    pub trail: Vec<TrailSample>,
    pub ripples: Vec<RippleSnapshot>,
}

#[derive(Debug, Clone)]
struct FlightArc {
    start: (f32, f32),
    ctrl1: (f32, f32),
    ctrl2: (f32, f32),
    end: (f32, f32),
    started_at: Instant,
    duration: Duration,
    ripple_on_arrive: bool,
}

#[derive(Debug, Clone)]
struct DemoStop {
    target: (f32, f32),
    label: String,
    fire_at: Instant,
}

pub struct AgentCursorState {
    pub active: bool,
    /// When true, the floaty cursor stays continuously present on screen while Event Horizon is open,
    /// relaxing gracefully into calm ambient hover after flights instead of fading away.
    pub persistent: bool,
    pub mood: AgentCursorMood,
    pub anchor: (f32, f32),
    pub pos: (f32, f32),
    vel: (f32, f32),
    pub heading_rad: f32,
    lift: f32,
    squish_started_at: Option<Instant>,
    pub label: Option<String>,
    pub keep_alive: bool,
    monitor_bounds: Option<(f32, f32, f32, f32)>,
    work_region: Option<(f32, f32, f32, f32)>,
    next_patrol_at: Option<Instant>,
    patrol_step: u32,
    speaking_until: Option<Instant>,
    born_at: Instant,
    last_tick: Instant,
    arrived_at: Option<Instant>,
    fade_start_at: Option<Instant>,
    flight: Option<FlightArc>,
    flight_count: u32,
    after_flight: Option<(AgentCursorMood, Option<String>)>,
    trail: Vec<(f32, f32, Instant, f32)>,
    ripples: Vec<ClickRipple>,
    demo_queue: Vec<DemoStop>,
}

impl Default for AgentCursorState {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            active: false,
            persistent: false,
            mood: AgentCursorMood::Hidden,
            anchor: (640.0, 360.0),
            pos: (640.0, 360.0),
            vel: (0.0, 0.0),
            heading_rad: REST_ANGLE_RAD,
            lift: 0.0,
            squish_started_at: None,
            label: None,
            keep_alive: false,
            monitor_bounds: None,
            work_region: None,
            next_patrol_at: None,
            patrol_step: 0,
            speaking_until: None,
            born_at: now,
            last_tick: now,
            arrived_at: None,
            fade_start_at: None,
            flight: None,
            flight_count: 0,
            after_flight: None,
            trail: Vec::with_capacity(64),
            ripples: Vec::with_capacity(6),
            demo_queue: Vec::new(),
        }
    }
}

impl AgentCursorState {
    /// Keep the rounded-arrowhead cursor continuously floating on screen while Event Horizon is open.
    pub fn enable_persistent(&mut self, start_anchor: (f32, f32)) {
        let now = Instant::now();
        self.persistent = true;
        if !self.active || self.mood == AgentCursorMood::Hidden {
            self.active = true;
            self.mood = AgentCursorMood::Listening;
            self.anchor = start_anchor;
            self.pos = start_anchor;
            self.vel = (0.0, 0.0);
            self.heading_rad = REST_ANGLE_RAD;
            self.fade_start_at = None;
            self.next_patrol_at = Some(now + Duration::from_millis(2400));
            self.last_tick = now;
        }
    }

    pub fn set_monitor_bounds(&mut self, x: f32, y: f32, w: f32, h: f32) {
        if w >= 320.0 && h >= 240.0 {
            self.monitor_bounds = Some((x, y, w, h));
        }
    }

    pub fn set_work_region(&mut self, region: Option<(f32, f32, f32, f32)>) {
        self.work_region = region.filter(|(_, _, w, h)| *w >= 120.0 && *h >= 90.0);
    }

    /// Instant kinetic wake reaction when the user begins speaking — brightens and glides
    /// attentively toward the active workspace focal region so the cursor feels immediately alive!
    pub fn wake_speaking(&mut self) {
        let now = Instant::now();
        self.speaking_until = Some(now + Duration::from_millis(2800));
        self.fade_start_at = None;
        self.active = true;
        if self.mood == AgentCursorMood::Hidden {
            self.mood = AgentCursorMood::Listening;
        }
        // Only launch an attentive lean-in glide if we're currently relaxed/idle (don't interrupt Acting)
        if self.mood == AgentCursorMood::Listening && self.flight.is_none() {
            let target = self.pick_attentive_point();
            let dist = hypot(target.0 - self.pos.0, target.1 - self.pos.1);
            if dist > 42.0 {
                self.launch_flight_paced(target, false, now, false, 1.35);
            }
            self.next_patrol_at = Some(now + Duration::from_millis(2200));
        }
        self.last_tick = now;
    }

    /// Enter active Skydive/Freefall Doppler-violet scanning mode while the AI Brain plans!
    /// Sweeps gracefully across the active workspace in curved exploratory glides with a luminous trail.
    pub fn start_thinking_scan(&mut self, label: Option<String>) {
        let now = Instant::now();
        self.demo_queue.clear();
        self.active = true;
        self.keep_alive = true;
        self.fade_start_at = None;
        self.label = label;
        if self.flight.is_some() && self.mood == AgentCursorMood::Acting {
            self.after_flight = Some((AgentCursorMood::Thinking, self.label.clone()));
            self.next_patrol_at = Some(now + Duration::from_millis(520));
            self.last_tick = now;
            return;
        }
        self.mood = AgentCursorMood::Thinking;
        let target = self.pick_scan_waypoint();
        self.launch_flight_paced(target, false, now, false, 1.55);
        self.next_patrol_at = Some(now + Duration::from_millis(920));
        self.last_tick = now;
    }

    /// Perform a snappy directional flick glide with comet wake on scroll commands.
    pub fn flick_scroll(&mut self, dx: i32, dy: i32, at: Option<(i32, i32)>, hold_ms: u64) {
        let now = Instant::now();
        self.demo_queue.clear();
        self.active = true;
        self.mood = AgentCursorMood::Acting;
        self.keep_alive = false;
        self.after_flight = None;
        let base = at
            .map(|(x, y)| (x as f32, y as f32))
            .unwrap_or_else(|| {
                if self.pos.0 > 10.0 && self.pos.1 > 10.0 {
                    self.pos
                } else {
                    self.pick_attentive_point()
                }
            });
        let step_y = if dy > 0 {
            115.0
        } else if dy < 0 {
            -115.0
        } else {
            0.0
        };
        let step_x = if dx > 0 {
            115.0
        } else if dx < 0 {
            -115.0
        } else {
            0.0
        };
        let (tx, ty) = self.clamp_to_monitor(base.0 + step_x, base.1 + step_y);
        self.launch_flight_paced((tx, ty), false, now, false, 0.85);
        self.fade_start_at = Some(now + Duration::from_millis(hold_ms.max(320)));
        self.next_patrol_at = Some(now + Duration::from_millis(2600));
        self.last_tick = now;
    }

    /// Relax back to calm ambient hover when persistent, or hide completely when non-persistent.
    pub fn relax_or_hide(&mut self) {
        if self.persistent {
            let now = Instant::now();
            self.flight = None;
            self.after_flight = None;
            self.demo_queue.clear();
            self.label = None;
            self.keep_alive = false;
            self.fade_start_at = None;
            self.active = true;
            self.mood = AgentCursorMood::Listening;
            self.anchor = self.pos;
            self.next_patrol_at = Some(now + Duration::from_millis(2600));
        } else {
            self.hide();
        }
    }

    fn clamp_to_monitor(&self, x: f32, y: f32) -> (f32, f32) {
        if let Some((mx, my, mw, mh)) = self.monitor_bounds {
            let pad_x = (mw * 0.08).clamp(48.0, 120.0);
            let pad_y = (mh * 0.10).clamp(48.0, 130.0);
            (
                x.clamp(mx + pad_x, mx + mw - pad_x),
                y.clamp(my + pad_y, my + mh - pad_y),
            )
        } else {
            (x.clamp(80.0, 1840.0), y.clamp(80.0, 1080.0))
        }
    }

    fn active_box(&self) -> (f32, f32, f32, f32) {
        if let Some((wx, wy, ww, wh)) = self.work_region {
            if ww >= 260.0 && wh >= 180.0 {
                return (wx, wy, ww, wh);
            }
        }
        self.monitor_bounds.unwrap_or((0.0, 0.0, 1920.0, 1080.0))
    }

    fn pick_attentive_point(&mut self) -> (f32, f32) {
        let (bx, by, bw, bh) = self.active_box();
        let step = self.patrol_step;
        self.patrol_step = self.patrol_step.wrapping_add(1);
        let (fx, fy) = match step % 4 {
            0 => (0.64, 0.42),
            1 => (0.38, 0.46),
            2 => (0.58, 0.62),
            _ => (0.44, 0.34),
        };
        self.clamp_to_monitor(bx + bw * fx, by + bh * fy)
    }

    fn pick_scan_waypoint(&mut self) -> (f32, f32) {
        let (bx, by, bw, bh) = self.active_box();
        // Sweeping organic exploratory waypoints across the active window while AI is thinking
        const SCAN_PTS: &[(f32, f32)] = &[
            (0.28, 0.28),
            (0.70, 0.34),
            (0.56, 0.66),
            (0.26, 0.58),
            (0.68, 0.54),
            (0.45, 0.26),
        ];
        let mut chosen = SCAN_PTS[(self.patrol_step as usize) % SCAN_PTS.len()];
        self.patrol_step = self.patrol_step.wrapping_add(1);
        let mut cand = self.clamp_to_monitor(bx + bw * chosen.0, by + bh * chosen.1);
        if hypot(cand.0 - self.pos.0, cand.1 - self.pos.1) < 140.0 {
            chosen = SCAN_PTS[(self.patrol_step as usize) % SCAN_PTS.len()];
            self.patrol_step = self.patrol_step.wrapping_add(1);
            cand = self.clamp_to_monitor(bx + bw * chosen.0, by + bh * chosen.1);
        }
        cand
    }

    fn pick_idle_perch(&mut self) -> (f32, f32) {
        let (mx, my, mw, mh) = self.monitor_bounds.unwrap_or((0.0, 0.0, 1920.0, 1080.0));
        // Calm, non-obstructive living companion perches around the lower/side workspace margins
        const PERCHES: &[(f32, f32)] = &[
            (0.76, 0.72),
            (0.84, 0.44),
            (0.68, 0.78),
            (0.24, 0.74),
            (0.80, 0.28),
            (0.32, 0.78),
        ];
        let idx = (self.patrol_step as usize) % PERCHES.len();
        self.patrol_step = self.patrol_step.wrapping_add(1);
        let (fx, fy) = PERCHES[idx];
        self.clamp_to_monitor(mx + mw * fx, my + mh * fy)
    }

    /// Start floating gently around `anchor` (e.g., while AI is thinking or listening).
    pub fn set_hover(
        &mut self,
        anchor: Option<(i32, i32)>,
        mood: AgentCursorMood,
        label: Option<String>,
        keep_alive: bool,
        ttl_ms: Option<u64>,
    ) {
        let now = Instant::now();
        self.demo_queue.clear();
        if let Some((ax, ay)) = anchor {
            let target = (ax as f32, ay as f32);
            if !self.active {
                self.pos = target;
                self.anchor = target;
                self.vel = (0.0, 0.0);
                self.heading_rad = REST_ANGLE_RAD;
                self.flight = None;
                self.trail.clear();
            } else {
                let dist = hypot(target.0 - self.pos.0, target.1 - self.pos.1);
                if dist > 48.0 {
                    self.launch_flight(target, false, now, false);
                } else {
                    self.anchor = target;
                }
            }
        }
        // Let an active target swoop finish its arrival ripple before morphing seamlessly into hover
        if self.flight.is_some() && anchor.is_none() && mood == AgentCursorMood::Thinking {
            self.keep_alive = keep_alive;
            self.fade_start_at = if keep_alive {
                None
            } else {
                Some(now + Duration::from_millis(ttl_ms.unwrap_or(520).max(200)))
            };
            self.after_flight = Some((mood, label));
            self.last_tick = now;
            return;
        }

        self.after_flight = None;
        self.active = mood != AgentCursorMood::Hidden;
        self.mood = mood;
        self.label = label;
        self.keep_alive = keep_alive;
        self.fade_start_at = if keep_alive {
            None
        } else {
            let hold = ttl_ms.unwrap_or(520).max(200);
            Some(now + Duration::from_millis(hold))
        };
        self.last_tick = now;
    }

    /// Swoop the floaty rounded arrowhead along a curved spring-guided arc to `target`.
    pub fn fly_to(
        &mut self,
        target: (i32, i32),
        mood: AgentCursorMood,
        label: Option<String>,
        click_ripple: bool,
        keep_alive: bool,
        hold_ms: u64,
    ) {
        let now = Instant::now();
        self.demo_queue.clear();
        let end = (target.0 as f32, target.1 as f32);
        let fresh_spawn = !self.active;
        if fresh_spawn {
            // Spawn softly offset so even the very first action glides smoothly in with a trail
            self.pos = ((end.0 - 150.0).max(32.0), (end.1 - 92.0).max(32.0));
            self.anchor = self.pos;
            self.vel = (0.0, 0.0);
            self.trail.clear();
        }
        self.after_flight = None;
        self.arrived_at = None;
        self.active = true;
        self.mood = mood;
        self.label = label;
        self.keep_alive = keep_alive;
        self.launch_flight(end, click_ripple, now, fresh_spawn);
        self.fade_start_at = if keep_alive {
            None
        } else {
            let flight_ms = self
                .flight
                .as_ref()
                .map(|f| f.duration.as_millis() as u64)
                .unwrap_or(0);
            Some(now + Duration::from_millis(flight_ms + hold_ms.max(260)))
        };
        self.last_tick = now;
    }

    /// Flash a crimson abort pulse at the cursor's current location and fade out quickly.
    pub fn trigger_abort(&mut self, label: Option<String>) {
        let now = Instant::now();
        self.demo_queue.clear();
        self.flight = None;
        self.vel = (0.0, 0.0);
        self.active = true;
        self.mood = AgentCursorMood::Abort;
        self.label = label.or_else(|| Some("Stopped".into()));
        self.keep_alive = false;
        self.squish_started_at = Some(now);
        self.ripples.push(ClickRipple {
            x: self.pos.0,
            y: self.pos.1,
            started_at: now,
            duration_ms: 420.0,
            mood: AgentCursorMood::Abort,
        });
        self.fade_start_at = Some(now + Duration::from_millis(440));
        self.last_tick = now;
    }

    /// Queue a multi-directional curved flight demo showcasing the floaty rounded arrowhead & silky trail.
    pub fn start_demo(&mut self, origin_x: i32, origin_y: i32) {
        let now = Instant::now();
        self.active = true;
        self.mood = AgentCursorMood::Acting;
        self.keep_alive = false;
        self.vel = (0.0, 0.0);
        self.trail.clear();
        self.ripples.clear();
        self.arrived_at = None;
        self.squish_started_at = None;

        let p0 = ((origin_x + 240) as f32, (origin_y + 260) as f32);
        let p1 = ((origin_x + 920) as f32, (origin_y + 220) as f32);
        let p2 = ((origin_x + 480) as f32, (origin_y + 620) as f32);
        let p3 = ((origin_x + 1140) as f32, (origin_y + 470) as f32);
        let p4 = ((origin_x + 680) as f32, (origin_y + 300) as f32);

        self.pos = p0;
        self.anchor = p0;
        self.label = Some("Settings".into());
        self.launch_flight(p1, true, now, true);

        self.demo_queue = vec![
            DemoStop {
                target: p2,
                label: "Search".into(),
                fire_at: now + Duration::from_millis(540),
            },
            DemoStop {
                target: p3,
                label: "Dark theme".into(),
                fire_at: now + Duration::from_millis(1120),
            },
            DemoStop {
                target: p4,
                label: "Done".into(),
                fire_at: now + Duration::from_millis(1740),
            },
        ];
        self.fade_start_at = Some(now + Duration::from_millis(2450));
        self.last_tick = now;
    }

    /// Immediately hide & reset the cursor (`0% CPU`).
    pub fn hide(&mut self) {
        self.active = false;
        self.mood = AgentCursorMood::Hidden;
        self.keep_alive = false;
        self.label = None;
        self.flight = None;
        self.after_flight = None;
        self.arrived_at = None;
        self.squish_started_at = None;
        self.vel = (0.0, 0.0);
        self.lift = 0.0;
        self.heading_rad = REST_ANGLE_RAD;
        self.trail.clear();
        self.ripples.clear();
        self.demo_queue.clear();
        self.fade_start_at = None;
    }

    fn launch_flight(
        &mut self,
        end: (f32, f32),
        ripple_on_arrive: bool,
        now: Instant,
        align_immediately: bool,
    ) {
        self.launch_flight_paced(end, ripple_on_arrive, now, align_immediately, 1.0);
    }

    fn launch_flight_paced(
        &mut self,
        end: (f32, f32),
        ripple_on_arrive: bool,
        now: Instant,
        align_immediately: bool,
        pace_scale: f32,
    ) {
        let start = self.pos;
        let dx = end.0 - start.0;
        let dy = end.1 - start.1;
        let dist = hypot(dx, dy);

        if dist < 4.0 {
            self.pos = end;
            self.anchor = end;
            self.flight = None;
            self.arrived_at = Some(now);
            if ripple_on_arrive {
                self.squish_started_at = Some(now);
                self.ripples.push(ClickRipple {
                    x: end.0,
                    y: end.1,
                    started_at: now,
                    duration_ms: 420.0,
                    mood: self.mood,
                });
            }
            return;
        }

        // Fast, floaty cubic Bezier arc with gentle alternating lateral bow & velocity-continuous takeoff
        let sign = if self.flight_count % 2 == 0 { 1.0 } else { -1.0 };
        self.flight_count = self.flight_count.wrapping_add(1);
        let bow = (dist * 0.22).clamp(24.0, 128.0) * sign;
        let nx = -dy / dist;
        let ny = dx / dist;

        // Blend current velocity into first control point so chained hops flow in seamless S-curves!
        let v_carry = 0.085f32;
        let vx_lim = self.vel.0.clamp(-1400.0, 1400.0) * v_carry;
        let vy_lim = self.vel.1.clamp(-1400.0, 1400.0) * v_carry;

        let ctrl1 = (
            start.0 + dx * 0.30 + nx * bow * 0.85 + vx_lim,
            start.1 + dy * 0.30 + ny * bow * 0.85 + vy_lim,
        );
        let ctrl2 = (
            start.0 + dx * 0.74 + nx * bow * 0.55,
            start.1 + dy * 0.74 + ny * bow * 0.55,
        );

        if align_immediately {
            self.heading_rad = (ctrl1.1 - start.1).atan2(ctrl1.0 - start.0);
        }

        let base_dur_ms = (125.0 + dist * 0.145).clamp(145.0, 290.0);
        let dur_ms = (base_dur_ms * pace_scale.clamp(0.7, 3.2)).clamp(120.0, 920.0) as u64;
        self.anchor = end;
        self.flight = Some(FlightArc {
            start,
            ctrl1,
            ctrl2,
            end,
            started_at: now,
            duration: Duration::from_millis(dur_ms),
            ripple_on_arrive,
        });
    }

    /// Advance animation physics to `now` and return the current frame snapshot (or `None` if hidden).
    pub fn tick(&mut self, now: Instant) -> Option<CursorRenderFrame> {
        if !self.active || self.mood == AgentCursorMood::Hidden {
            return None;
        }

        // Fire queued demo waypoints if due
        if let Some(first) = self.demo_queue.first() {
            if now >= first.fire_at {
                let stop = self.demo_queue.remove(0);
                self.mood = if stop.label == "Done" {
                    AgentCursorMood::Done
                } else {
                    AgentCursorMood::Acting
                };
                self.label = Some(stop.label);
                self.launch_flight(stop.target, true, now, false);
            }
        }

        // Autonomous Skydive/Freefall kinetic patrol:
        // - While `Thinking`: smooth exploratory curved swoops across the active workspace every ~850 ms
        // - While `Listening` (persistent): gentle unhurried companion drifts every ~4.2 s so it feels alive
        if self.flight.is_none() && self.demo_queue.is_empty() {
            match self.mood {
                AgentCursorMood::Thinking => {
                    let due = self.next_patrol_at.map(|t| now >= t).unwrap_or(true);
                    if due {
                        let next_pt = self.pick_scan_waypoint();
                        self.launch_flight_paced(next_pt, false, now, false, 1.65);
                        self.next_patrol_at = Some(now + Duration::from_millis(980));
                    }
                }
                AgentCursorMood::Listening if self.persistent => {
                    let due = self.next_patrol_at.map(|t| now >= t).unwrap_or(false);
                    if due {
                        let next_pt = self.pick_idle_perch();
                        self.launch_flight_paced(next_pt, false, now, false, 2.55);
                        self.next_patrol_at = Some(now + Duration::from_millis(4400));
                    }
                }
                _ => {}
            }
        }

        // Smooth ease-out opacity fade when cooldown elapses (or relax to calm hover when persistent)
        let opacity = if let Some(fade_start) = self.fade_start_at {
            if now >= fade_start {
                if self.persistent {
                    // Stay continuously on screen: relax seamlessly into calm ambient drift!
                    self.fade_start_at = None;
                    self.label = None;
                    self.mood = AgentCursorMood::Listening;
                    self.anchor = self.pos;
                    self.next_patrol_at = Some(now + Duration::from_millis(3200));
                    0.94
                } else {
                    let fade_ms = now.duration_since(fade_start).as_secs_f32() * 1000.0;
                    const FADE_DUR_MS: f32 = 240.0;
                    if fade_ms >= FADE_DUR_MS {
                        self.hide();
                        return None;
                    }
                    let lin = (1.0 - fade_ms / FADE_DUR_MS).clamp(0.0, 1.0);
                    lin * lin
                }
            } else {
                1.0
            }
        } else if self.persistent && self.mood == AgentCursorMood::Listening && self.flight.is_none() {
            0.92
        } else {
            1.0
        };

        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        self.last_tick = now;
        let t_total = now.duration_since(self.born_at).as_secs_f32();
        let prev_pos = self.pos;

        let mut arrived_ripple: Option<(f32, f32)> = None;
        let mut flight_done = false;
        let mut in_flight = false;

        if let Some(ref fl) = self.flight {
            in_flight = true;
            let elapsed = now.duration_since(fl.started_at).as_secs_f32();
            let dur = fl.duration.as_secs_f32().max(0.01);
            let u = (elapsed / dur).clamp(0.0, 1.0);

            // Fast energetic takeoff, airy floaty deceleration into the target (ease-out quartic)
            let e = 1.0 - (1.0 - u).powi(4);
            let (gx, gy) = cubic_bezier(fl.start, fl.ctrl1, fl.ctrl2, fl.end, e);

            // Lightly underdamped 2D spring chases the curved guide for organic floatiness!
            let omega = 34.0f32;
            let zeta = 0.80f32;
            let ax = omega * omega * (gx - self.pos.0) - 2.0 * zeta * omega * self.vel.0;
            let ay = omega * omega * (gy - self.pos.1) - 2.0 * zeta * omega * self.vel.1;
            self.vel.0 += ax * dt;
            self.vel.1 += ay * dt;
            self.pos.0 += self.vel.0 * dt;
            self.pos.1 += self.vel.1 * dt;

            // Snap cleanly onto exact landing point once guide completes and cursor is within ~2px
            let rem_dist = hypot(fl.end.0 - self.pos.0, fl.end.1 - self.pos.1);
            if u >= 1.0 && (rem_dist < 4.0 || elapsed > dur + 0.08) {
                self.pos = fl.end;
                self.vel = (self.vel.0 * 0.25, self.vel.1 * 0.25);
                flight_done = true;
                if fl.ripple_on_arrive {
                    arrived_ripple = Some(fl.end);
                }
            }

            // Smooth aerodynamic nose banking into actual velocity (falling back to guide tangent)
            let spd = hypot(self.vel.0, self.vel.1);
            let (dir_x, dir_y) = if spd > 35.0 {
                (self.vel.0, self.vel.1)
            } else {
                cubic_bezier_tangent(fl.start, fl.ctrl1, fl.ctrl2, fl.end, e)
            };
            if hypot(dir_x, dir_y) > 0.5 {
                let target_angle = dir_y.atan2(dir_x);
                let rot_alpha = 1.0 - (-dt * 26.0).exp();
                self.heading_rad = lerp_angle(self.heading_rad, target_angle, rot_alpha);
            }
        } else {
            // Weightless organic Lissajous hover float around anchor (wider & livelier when speaking/thinking)
            let is_speaking_awake = self
                .speaking_until
                .map(|t| now < t)
                .unwrap_or(false);
            let (dx, dy) = match self.mood {
                AgentCursorMood::Thinking => (
                    32.0 * (t_total * 1.9).sin() + 11.0 * (t_total * 3.1 + 0.8).cos(),
                    22.0 * (t_total * 1.45 + 0.3).cos() + 8.0 * (t_total * 2.5).sin(),
                ),
                AgentCursorMood::Listening if is_speaking_awake => (
                    26.0 * (t_total * 2.2).sin(),
                    18.0 * (t_total * 1.7 + 0.5).cos(),
                ),
                AgentCursorMood::Listening => (
                    22.0 * (t_total * 1.15).sin() + 7.0 * (t_total * 0.65).cos(),
                    15.0 * (t_total * 0.88 + 0.5).cos() + 5.0 * (t_total * 1.4).sin(),
                ),
                AgentCursorMood::Acting | AgentCursorMood::Done => (
                    4.5 * (t_total * 1.8).sin(),
                    3.5 * (t_total * 1.4).cos(),
                ),
                AgentCursorMood::Abort | AgentCursorMood::Hidden => (0.0, 0.0),
            };
            let target_x = self.anchor.0 + dx;
            let target_y = self.anchor.1 + dy;

            // Gentle floaty spring settles smoothly from post-flight momentum into calm drift
            let omega = 13.0f32;
            let zeta = 0.88f32;
            let ax = omega * omega * (target_x - self.pos.0) - 2.0 * zeta * omega * self.vel.0;
            let ay = omega * omega * (target_y - self.pos.1) - 2.0 * zeta * omega * self.vel.1;
            self.vel.0 += ax * dt;
            self.vel.1 += ay * dt;
            self.pos.0 += self.vel.0 * dt;
            self.pos.1 += self.vel.1 * dt;

            match self.mood {
                AgentCursorMood::Thinking | AgentCursorMood::Listening => {
                    let sway =
                        (t_total * 1.45).sin() * 0.18 + (self.vel.0 * 0.005).clamp(-0.24, 0.24);
                    let target_angle = REST_ANGLE_RAD + sway;
                    let rot_alpha = 1.0 - (-dt * 7.5).exp();
                    self.heading_rad = lerp_angle(self.heading_rad, target_angle, rot_alpha);
                }
                AgentCursorMood::Acting | AgentCursorMood::Done => {
                    let held_enough = self
                        .arrived_at
                        .map(|t| now.duration_since(t) >= Duration::from_millis(140))
                        .unwrap_or(true);
                    if held_enough {
                        let sway = (t_total * 1.35).sin() * 0.05;
                        let rot_alpha = 1.0 - (-dt * 5.8).exp();
                        self.heading_rad =
                            lerp_angle(self.heading_rad, REST_ANGLE_RAD + sway, rot_alpha);
                    }
                }
                AgentCursorMood::Abort | AgentCursorMood::Hidden => {}
            }
        }

        // Speed-coupled aerodynamic lift (shadow deepens & separates slightly during swoops)
        let inst_speed = hypot(self.pos.0 - prev_pos.0, self.pos.1 - prev_pos.1) / dt;
        let speed_norm = (inst_speed / 1600.0).clamp(0.0, 1.0);
        let target_lift = if in_flight {
            (0.28 + speed_norm * 0.72).clamp(0.0, 1.0)
        } else {
            (speed_norm * 0.45).clamp(0.0, 0.45)
        };
        let lift_alpha = 1.0 - (-dt * 12.0).exp();
        self.lift += (target_lift - self.lift) * lift_alpha;

        // Stream high-density silky comet wake straight out of the rounded tail arch (-18.5 px)
        let tail_x = self.pos.0 - self.heading_rad.cos() * 18.5;
        let tail_y = self.pos.1 - self.heading_rad.sin() * 18.5;
        let trail_min_step = if in_flight { 2.0 } else { 3.5 };
        if let Some(&(lx, ly, _, _)) = self.trail.last() {
            let step_d = hypot(tail_x - lx, tail_y - ly);
            if step_d >= trail_min_step {
                // Subdivide large high-speed hops so the ribbon stays silky smooth on wide swoops
                let subdivs = ((step_d / 14.0).ceil() as usize).clamp(1, 6);
                for s in 1..=subdivs {
                    let frac = s as f32 / subdivs as f32;
                    let sx = lx + (tail_x - lx) * frac;
                    let sy = ly + (tail_y - ly) * frac;
                    self.trail.push((sx, sy, now, speed_norm.max(0.22)));
                }
                if self.trail.len() > 72 {
                    let excess = self.trail.len() - 72;
                    self.trail.drain(..excess);
                }
            }
        } else if in_flight || speed_norm > 0.05 {
            self.trail.push((tail_x, tail_y, now, speed_norm.max(0.25)));
        }

        if flight_done {
            self.flight = None;
            self.arrived_at = Some(now);
            if let Some((rx, ry)) = arrived_ripple {
                self.squish_started_at = Some(now);
                self.ripples.push(ClickRipple {
                    x: rx,
                    y: ry,
                    started_at: now,
                    duration_ms: 420.0,
                    mood: self.mood,
                });
            }
            if let Some((next_mood, next_label)) = self.after_flight.take() {
                self.mood = next_mood;
                self.label = next_label;
            }
        }

        // Tactile micro press-down squish (`1.0 -> 0.85 -> 1.04 -> 1.0` over 210 ms) on click impact
        let scale = if let Some(sq_t0) = self.squish_started_at {
            let sq_ms = now.duration_since(sq_t0).as_secs_f32() * 1000.0;
            if sq_ms >= 210.0 {
                self.squish_started_at = None;
                1.0
            } else {
                let p = sq_ms / 210.0;
                // Damped sine pulse: dips to 0.85 at p~0.25, rebounds softly to 1.03 at p~0.68
                1.0 - 0.20 * (p * std::f32::consts::PI * 1.5).sin() * (-p * 3.0).exp()
            }
        } else {
            1.0
        };

        // Prune aged trail samples (340 ms silky ribbon decay)
        const TRAIL_LIFE_MS: f32 = 340.0;
        self.trail.retain(|&(_, _, ts, _)| {
            now.duration_since(ts).as_secs_f32() * 1000.0 < TRAIL_LIFE_MS
        });
        let mut trail_out: Vec<TrailSample> = self
            .trail
            .iter()
            .map(|&(tx, ty, ts, sn)| {
                let age = (now.duration_since(ts).as_secs_f32() * 1000.0 / TRAIL_LIFE_MS)
                    .clamp(0.0, 1.0);
                TrailSample {
                    x: tx,
                    y: ty,
                    age_frac: age,
                    speed_norm: sn,
                }
            })
            .collect();
        // Keep the newest trail sample pinned cleanly to the live tail notch so there's zero gap
        if !trail_out.is_empty() {
            trail_out.push(TrailSample {
                x: tail_x,
                y: tail_y,
                age_frac: 0.0,
                speed_norm: speed_norm.max(0.25),
            });
        }

        // Prune completed ripples
        self.ripples.retain(|r| {
            now.duration_since(r.started_at).as_secs_f32() * 1000.0 < r.duration_ms
        });
        let ripples_out: Vec<RippleSnapshot> = self
            .ripples
            .iter()
            .map(|r| RippleSnapshot {
                x: r.x,
                y: r.y,
                progress: (now.duration_since(r.started_at).as_secs_f32() * 1000.0 / r.duration_ms)
                    .clamp(0.0, 1.0),
                mood: r.mood,
            })
            .collect();

        Some(CursorRenderFrame {
            x: self.pos.0,
            y: self.pos.1,
            angle_rad: self.heading_rad,
            scale,
            lift: self.lift,
            mood: self.mood,
            opacity,
            pulse_phase: t_total * 3.0,
            label: self.label.clone(),
            trail: trail_out,
            ripples: ripples_out,
        })
    }
}

#[inline]
fn cubic_bezier(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let u = 1.0 - t;
    let uu = u * u;
    let tt = t * t;
    let uuu = uu * u;
    let ttt = tt * t;
    let x = uuu * p0.0 + 3.0 * uu * t * p1.0 + 3.0 * u * tt * p2.0 + ttt * p3.0;
    let y = uuu * p0.1 + 3.0 * uu * t * p1.1 + 3.0 * u * tt * p2.1 + ttt * p3.1;
    (x, y)
}

#[inline]
fn cubic_bezier_tangent(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let u = 1.0 - t;
    let x = 3.0 * u * u * (p1.0 - p0.0)
        + 6.0 * u * t * (p2.0 - p1.0)
        + 3.0 * t * t * (p3.0 - p2.0);
    let y = 3.0 * u * u * (p1.1 - p0.1)
        + 6.0 * u * t * (p2.1 - p1.1)
        + 3.0 * t * t * (p3.1 - p2.1);
    (x, y)
}

#[inline]
fn hypot(dx: f32, dy: f32) -> f32 {
    (dx * dx + dy * dy).sqrt()
}

/// Shortest-path angular interpolation in radians (handles `-PI/+PI` wraparound seamlessly).
#[inline]
fn lerp_angle(cur: f32, target: f32, alpha: f32) -> f32 {
    let mut delta = (target - cur) % std::f32::consts::TAU;
    if delta > std::f32::consts::PI {
        delta -= std::f32::consts::TAU;
    } else if delta < -std::f32::consts::PI {
        delta += std::f32::consts::TAU;
    }
    cur + delta * alpha.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrowhead_rotates_along_flight_direction_and_fades_out_promptly() {
        let mut st = AgentCursorState::default();
        st.active = true;
        st.pos = (200.0, 300.0);
        st.anchor = (200.0, 300.0);
        st.fly_to((700, 300), AgentCursorMood::Acting, Some("Play".into()), true, false, 260);

        // Simulate 60 FPS ticks so spring + trail accumulate smoothly
        let base = Instant::now();
        let mut f_mid = None;
        for step in 1..=6 {
            f_mid = st.tick(base + Duration::from_millis(step * 16));
        }
        let f_mid = f_mid.expect("cursor visible mid-flight");
        assert!(
            f_mid.angle_rad.abs() < 0.85,
            "expected rightward heading near 0 rad, got {}",
            f_mid.angle_rad
        );
        assert!(f_mid.trail.len() >= 3, "expected silky comet trail samples");
        assert!(f_mid.opacity > 0.99);

        // Well after flight (~200ms) + hold (260ms) + fade (240ms) = ~700ms, cursor must be hidden!
        let done = base + Duration::from_millis(1000);
        assert!(
            st.tick(done).is_none(),
            "cursor should have faded out cleanly within <= 1s"
        );
        assert!(!st.active);
    }

    #[test]
    fn persistent_cursor_stays_visible_and_relaxes_to_hover_after_flight() {
        let mut st = AgentCursorState::default();
        st.enable_persistent((500.0, 500.0));
        st.fly_to((820, 340), AgentCursorMood::Acting, Some("Click".into()), true, false, 260);

        let base = Instant::now();
        let after = base + Duration::from_millis(1200);
        let frame = st
            .tick(after)
            .expect("persistent cursor must remain continuously visible on screen");
        assert!(st.active);
        assert_eq!(frame.mood, AgentCursorMood::Listening);
        assert!(frame.opacity > 0.85);
    }

    #[test]
    fn thinking_scan_and_scroll_flick_keep_cursor_kinetically_alive() {
        let mut st = AgentCursorState::default();
        st.set_monitor_bounds(0.0, 0.0, 1920.0, 1200.0);
        st.set_work_region(Some((100.0, 80.0, 1400.0, 900.0)));
        st.enable_persistent((900.0, 600.0));

        // Thinking mode should launch exploratory scanning swoops with comet wake
        st.start_thinking_scan(Some("Asking Gemini Helium...".into()));
        let base = Instant::now();
        let f1 = st.tick(base + Duration::from_millis(80)).expect("scanning frame");
        assert_eq!(f1.mood, AgentCursorMood::Thinking);
        assert!(hypot(f1.x - 900.0, f1.y - 600.0) > 4.0, "thinking scan should glide away from rest");

        // Scroll flick should move visibly along the scroll direction
        let before_y = st.pos.1;
        st.flick_scroll(0, 5, Some((600, 500)), 320);
        let f2 = st.tick(base + Duration::from_millis(260)).expect("scroll flick frame");
        assert!(f2.y > before_y - 200.0);
    }
}
