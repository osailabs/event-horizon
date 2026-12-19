//! Animated 60 FPS Skydive/Freefall-style floating agent cursor physics & kinematics.
//!
//! Pure CPU state machine with zero external deps:
//! - Smooth organic ambient float while thinking or listening
//! - Curved quadratic-Bezier swoop flight to action targets with comet motion trail
//! - Expanding sonar click ripples on target arrival
//! - Automatic opacity fadeout -> 0% CPU / 0 MB DIB when idle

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
}

#[derive(Debug, Clone)]
pub struct RippleSnapshot {
    pub x: f32,
    pub y: f32,
    pub progress: f32, // 0.0..=1.0
    pub mood: AgentCursorMood,
}

/// Immutable per-frame snapshot handed to `HudCanvas` for anti-aliased SDF rasterization.
#[derive(Debug, Clone)]
pub struct CursorRenderFrame {
    pub x: f32,
    pub y: f32,
    pub mood: AgentCursorMood,
    pub opacity: f32,    // 0.0..=1.0
    pub pulse_phase: f32, // radians for ambient glow breathing
    pub label: Option<String>,
    pub trail: Vec<TrailSample>,
    pub ripples: Vec<RippleSnapshot>,
}

#[derive(Debug, Clone)]
struct FlightArc {
    start: (f32, f32),
    ctrl: (f32, f32),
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
    pub mood: AgentCursorMood,
    pub anchor: (f32, f32),
    pub pos: (f32, f32),
    pub label: Option<String>,
    pub keep_alive: bool,
    born_at: Instant,
    last_tick: Instant,
    fade_start_at: Option<Instant>,
    flight: Option<FlightArc>,
    flight_count: u32,
    after_flight: Option<(AgentCursorMood, Option<String>)>,
    trail: Vec<(f32, f32, Instant)>,
    ripples: Vec<ClickRipple>,
    demo_queue: Vec<DemoStop>,
}

impl Default for AgentCursorState {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            active: false,
            mood: AgentCursorMood::Hidden,
            anchor: (640.0, 360.0),
            pos: (640.0, 360.0),
            label: None,
            keep_alive: false,
            born_at: now,
            last_tick: now,
            fade_start_at: None,
            flight: None,
            flight_count: 0,
            after_flight: None,
            trail: Vec::with_capacity(24),
            ripples: Vec::with_capacity(4),
            demo_queue: Vec::new(),
        }
    }
}

impl AgentCursorState {
    /// Start floating gently around `anchor` (e.g., while Tier 2 is thinking or mic is listening).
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
                self.flight = None;
                self.trail.clear();
            } else {
                // Gently glide to new hover anchor if far away
                let dist = hypot(target.0 - self.pos.0, target.1 - self.pos.1);
                if dist > 60.0 {
                    self.launch_flight(target, false, now);
                } else {
                    self.anchor = target;
                }
            }
        }
        // If we are mid-swoop toward a clicked target and asked to hover-think right after,
        // let the swoop finish displaying its action tag & click ripple, then morph seamlessly into hover!
        if self.flight.is_some() && anchor.is_none() && mood == AgentCursorMood::Thinking {
            self.keep_alive = keep_alive;
            self.fade_start_at = if keep_alive {
                None
            } else {
                Some(now + Duration::from_millis(ttl_ms.unwrap_or(1400).max(300)))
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
            let hold = ttl_ms.unwrap_or(1400).max(300);
            Some(now + Duration::from_millis(hold))
        };
        self.last_tick = now;
    }

    /// Swoop the agent cursor along a smooth curved Bezier arc to `target` and optionally emit a click ripple.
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
        if !self.active {
            // Spawn smoothly slightly offset from target so even the first click glides in nicely!
            self.pos = ((end.0 - 110.0).max(24.0), (end.1 - 75.0).max(24.0));
            self.anchor = self.pos;
            self.trail.clear();
        }
        self.after_flight = None;
        self.active = true;
        self.mood = mood;
        self.label = label;
        self.keep_alive = keep_alive;
        self.launch_flight(end, click_ripple, now);
        self.fade_start_at = if keep_alive {
            None
        } else {
            let flight_ms = self
                .flight
                .as_ref()
                .map(|f| f.duration.as_millis() as u64)
                .unwrap_or(0);
            Some(now + Duration::from_millis(flight_ms + hold_ms.max(700)))
        };
        self.last_tick = now;
    }

    /// Flash a crimson abort pulse at the cursor's current location and fade out cleanly.
    pub fn trigger_abort(&mut self, label: Option<String>) {
        let now = Instant::now();
        self.demo_queue.clear();
        self.flight = None;
        self.active = true;
        self.mood = AgentCursorMood::Abort;
        self.label = label.or_else(|| Some("Stopped".into()));
        self.keep_alive = false;
        self.ripples.push(ClickRipple {
            x: self.pos.0,
            y: self.pos.1,
            started_at: now,
            duration_ms: 550.0,
            mood: AgentCursorMood::Abort,
        });
        self.fade_start_at = Some(now + Duration::from_millis(750));
        self.last_tick = now;
    }

    /// Queue a playful multi-waypoint swoop demo so `eh-cli overlay demo` showcases the live cursor.
    pub fn start_demo(&mut self, origin_x: i32, origin_y: i32) {
        let now = Instant::now();
        self.active = true;
        self.mood = AgentCursorMood::Thinking;
        self.keep_alive = false;
        self.trail.clear();
        self.ripples.clear();

        let p0 = ((origin_x + 260) as f32, (origin_y + 220) as f32);
        let p1 = ((origin_x + 760) as f32, (origin_y + 260) as f32);
        let p2 = ((origin_x + 540) as f32, (origin_y + 520) as f32);
        let p3 = ((origin_x + 980) as f32, (origin_y + 420) as f32);

        self.pos = p0;
        self.anchor = p0;
        self.label = Some("Thinking...".into());
        self.launch_flight(p1, true, now);
        self.mood = AgentCursorMood::Acting;
        self.label = Some("Settings".into());

        self.demo_queue = vec![
            DemoStop {
                target: p2,
                label: "Search".into(),
                fire_at: now + Duration::from_millis(850),
            },
            DemoStop {
                target: p3,
                label: "Dark theme".into(),
                fire_at: now + Duration::from_millis(1650),
            },
        ];
        self.fade_start_at = Some(now + Duration::from_millis(2900));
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
        self.trail.clear();
        self.ripples.clear();
        self.demo_queue.clear();
        self.fade_start_at = None;
    }

    fn launch_flight(&mut self, end: (f32, f32), ripple_on_arrive: bool, now: Instant) {
        let start = self.pos;
        let dx = end.0 - start.0;
        let dy = end.1 - start.1;
        let dist = hypot(dx, dy);

        if dist < 4.0 {
            self.pos = end;
            self.anchor = end;
            self.flight = None;
            if ripple_on_arrive {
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

        // Perpendicular Bezier arc bow alternating left/right for natural swooping flight
        let sign = if self.flight_count % 2 == 0 { 1.0 } else { -1.0 };
        self.flight_count = self.flight_count.wrapping_add(1);
        let bow = (dist * 0.16).clamp(14.0, 92.0) * sign;
        let nx = -dy / dist;
        let ny = dx / dist;
        let mx = (start.0 + end.0) * 0.5 + nx * bow;
        let my = (start.1 + end.1) * 0.5 + ny * bow;

        let dur_ms = (135.0 + dist * 0.17).clamp(150.0, 330.0) as u64;
        self.anchor = end;
        self.flight = Some(FlightArc {
            start,
            ctrl: (mx, my),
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
                self.mood = AgentCursorMood::Acting;
                self.label = Some(stop.label);
                self.launch_flight(stop.target, true, now);
            }
        }

        // Compute opacity fadeout if not pinned
        let opacity = if let Some(fade_start) = self.fade_start_at {
            if now >= fade_start {
                let fade_ms = now.duration_since(fade_start).as_secs_f32() * 1000.0;
                const FADE_DUR_MS: f32 = 360.0;
                if fade_ms >= FADE_DUR_MS {
                    self.hide();
                    return None;
                }
                (1.0 - fade_ms / FADE_DUR_MS).clamp(0.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.1);
        self.last_tick = now;
        let t_total = now.duration_since(self.born_at).as_secs_f32();

        // Update position: curved flight OR organic ambient float
        let mut arrived_ripple: Option<(f32, f32)> = None;
        let mut flight_done = false;
        if let Some(ref fl) = self.flight {
            let elapsed = now.duration_since(fl.started_at).as_secs_f32();
            let dur = fl.duration.as_secs_f32().max(0.01);
            let u = (elapsed / dur).clamp(0.0, 1.0);
            // Smooth ease-out-cubic: energetic takeoff, velvety landing
            let e = 1.0 - (1.0 - u).powi(3);
            let inv = 1.0 - e;
            let px = inv * inv * fl.start.0 + 2.0 * inv * e * fl.ctrl.0 + e * e * fl.end.0;
            let py = inv * inv * fl.start.1 + 2.0 * inv * e * fl.ctrl.1 + e * e * fl.end.1;
            self.pos = (px, py);

            let push_trail = self
                .trail
                .last()
                .map(|&(lx, ly, _)| hypot(px - lx, py - ly) >= 5.0)
                .unwrap_or(true);
            if push_trail {
                self.trail.push((px, py, now));
                if self.trail.len() > 20 {
                    self.trail.remove(0);
                }
            }

            if u >= 1.0 {
                flight_done = true;
                if fl.ripple_on_arrive {
                    arrived_ripple = Some(fl.end);
                }
            }
        } else {
            // Smooth organic hover float around anchor
            let (dx, dy) = match self.mood {
                AgentCursorMood::Thinking => (
                    17.0 * (t_total * 1.75).sin() + 6.5 * (t_total * 2.9 + 0.8).cos(),
                    11.5 * (t_total * 1.3 + 0.3).cos() + 4.5 * (t_total * 2.4).sin(),
                ),
                AgentCursorMood::Listening => (
                    8.5 * (t_total * 1.15).sin(),
                    6.0 * (t_total * 0.9 + 0.5).cos(),
                ),
                AgentCursorMood::Acting | AgentCursorMood::Done => (
                    3.2 * (t_total * 1.8).sin(),
                    2.6 * (t_total * 1.4).cos(),
                ),
                AgentCursorMood::Abort | AgentCursorMood::Hidden => (0.0, 0.0),
            };
            let target_x = self.anchor.0 + dx;
            let target_y = self.anchor.1 + dy;
            let alpha = 1.0 - (-dt * 9.0).exp();
            self.pos.0 += (target_x - self.pos.0) * alpha;
            self.pos.1 += (target_y - self.pos.1) * alpha;
        }

        if flight_done {
            self.flight = None;
            if let Some((rx, ry)) = arrived_ripple {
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

        // Prune aged trail samples (240 ms comet wake)
        const TRAIL_LIFE_MS: f32 = 240.0;
        self.trail.retain(|&(_, _, ts)| {
            now.duration_since(ts).as_secs_f32() * 1000.0 < TRAIL_LIFE_MS
        });
        let trail_out: Vec<TrailSample> = self
            .trail
            .iter()
            .map(|&(tx, ty, ts)| {
                let age = (now.duration_since(ts).as_secs_f32() * 1000.0 / TRAIL_LIFE_MS)
                    .clamp(0.0, 1.0);
                TrailSample {
                    x: tx,
                    y: ty,
                    age_frac: age,
                }
            })
            .collect();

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
            mood: self.mood,
            opacity,
            pulse_phase: t_total * 3.2,
            label: self.label.clone(),
            trail: trail_out,
            ripples: ripples_out,
        })
    }
}

#[inline]
fn hypot(dx: f32, dy: f32) -> f32 {
    (dx * dx + dy * dy).sqrt()
}
