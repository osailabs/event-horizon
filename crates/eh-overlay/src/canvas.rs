//! Pure-Rust premultiplied-BGRA8 2D HUD & anti-aliased Skydive/Freefall Agent Cursor rasterizer.
//!
//! Default mode renders ONLY a sleek, 60 FPS floating vector agent cursor with soft aura,
//! curved comet flight trail, sonar click ripples, and a minimal attached floating tag pill.
//! Optional debug overlays (`#1..#N` badges and `16x9` SIAN dirty tiles) remain available via opt-in.

use eh_core::{DirtyTileMask, Rect};

use crate::cursor::{AgentCursorMood, CursorRenderFrame};
use crate::font::{glyph_5x7, measure_text, GLYPH_ADVANCE, GLYPH_W};
use crate::{BadgeItem, DirtyTileOverlay, HighlightKind, OverlayRenderInput};

/// Straight (non-premultiplied) RGBA color.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub fn with_alpha(self, alpha_scale: f32) -> Self {
        Self {
            r: self.r,
            g: self.g,
            b: self.b,
            a: ((self.a as f32) * alpha_scale.clamp(0.0, 1.0)).round() as u8,
        }
    }

    #[inline]
    fn premultiply(self) -> [u8; 4] {
        let a = self.a as u16;
        let b = ((self.b as u16 * a + 127) / 255) as u8;
        let g = ((self.g as u16 * a + 127) / 255) as u8;
        let r = ((self.r as u16 * a + 127) / 255) as u8;
        [b, g, r, self.a]
    }
}

// High-contrast obsidian + neon HUD palette
const BG_PILL: Rgba = Rgba::new(11, 16, 28, 224);
const BG_PILL_SENSITIVE: Rgba = Rgba::new(42, 14, 18, 240);
const BG_STATUS_NORMAL: Rgba = Rgba::new(10, 15, 26, 228);
const BG_STATUS_ABORT: Rgba = Rgba::new(153, 27, 27, 242);

const CYAN_BORDER: Rgba = Rgba::new(56, 189, 248, 248);
const CYAN_OUTLINE: Rgba = Rgba::new(56, 189, 248, 120);
const INDIGO_ACCENT: Rgba = Rgba::new(129, 140, 248, 250);
const EMERALD_BORDER: Rgba = Rgba::new(52, 211, 153, 250);
const EMERALD_FILL: Rgba = Rgba::new(16, 185, 129, 44);
const AMBER_BORDER: Rgba = Rgba::new(251, 191, 36, 252);
const AMBER_FILL: Rgba = Rgba::new(251, 191, 36, 46);
const CRIMSON_BORDER: Rgba = Rgba::new(248, 113, 113, 255);
const CRIMSON_FILL: Rgba = Rgba::new(239, 68, 68, 62);
const TILE_BORDER: Rgba = Rgba::new(192, 132, 252, 165);
const TILE_FILL: Rgba = Rgba::new(168, 85, 247, 28);
const WINDOW_FRAME: Rgba = Rgba::new(56, 189, 248, 95);
const TEXT_WHITE: Rgba = Rgba::new(248, 250, 252, 255);
const TEXT_MUTED: Rgba = Rgba::new(148, 163, 184, 245);

fn mood_palette(mood: AgentCursorMood) -> (Rgba, Rgba) {
    // Returns (core_fill, glow_accent)
    match mood {
        AgentCursorMood::Thinking => (Rgba::new(79, 70, 229, 248), INDIGO_ACCENT),
        AgentCursorMood::Acting => (Rgba::new(14, 165, 233, 252), CYAN_BORDER),
        AgentCursorMood::Listening => (Rgba::new(16, 185, 129, 248), EMERALD_BORDER),
        AgentCursorMood::Done => (Rgba::new(16, 185, 129, 245), EMERALD_BORDER),
        AgentCursorMood::Abort => (Rgba::new(220, 38, 38, 252), CRIMSON_BORDER),
        AgentCursorMood::Hidden => (Rgba::new(0, 0, 0, 0), Rgba::new(0, 0, 0, 0)),
    }
}

/// Compute a tight, padded desktop-coordinate bounding box covering the cursor, trail, ripples,
/// and attached floating tag pill so Win32 `UpdateLayeredWindow` stays ultra-fast at 60 FPS!
pub fn cursor_scene_bounds(frame: &CursorRenderFrame, monitor: Rect) -> Rect {
    let mut min_x = frame.x - 56.0;
    let mut min_y = frame.y - 56.0;
    let mut max_x = frame.x + 260.0; // generous right room for attached tag pill
    let mut max_y = frame.y + 84.0;

    if let Some(ref lbl) = frame.label {
        let short = truncate_ascii(lbl, 28);
        let (tw, _) = measure_text(&short, 2);
        let pill_w = (tw + 38) as f32;
        max_x = max_x.max(frame.x + pill_w + 40.0);
        // Also reserve left room in case the cursor is near the right monitor edge and flips left
        min_x = min_x.min(frame.x - pill_w - 40.0);
    }

    for tp in &frame.trail {
        min_x = min_x.min(tp.x - 24.0);
        min_y = min_y.min(tp.y - 24.0);
        max_x = max_x.max(tp.x + 24.0);
        max_y = max_y.max(tp.y + 24.0);
    }

    for rip in &frame.ripples {
        let r = 46.0;
        min_x = min_x.min(rip.x - r);
        min_y = min_y.min(rip.y - r);
        max_x = max_x.max(rip.x + r);
        max_y = max_y.max(rip.y + r);
    }

    let x0 = (min_x.floor() as i32).max(monitor.x);
    let y0 = (min_y.floor() as i32).max(monitor.y);
    let x1 = (max_x.ceil() as i32).min(monitor.x + monitor.w);
    let y1 = (max_y.ceil() as i32).min(monitor.y + monitor.h);

    let w = (x1 - x0).max(128).min(monitor.w);
    let h = (y1 - y0).max(128).min(monitor.h);
    let clamped_x = x0.min(monitor.x + monitor.w - w).max(monitor.x);
    let clamped_y = y0.min(monitor.y + monitor.h - h).max(monitor.y);

    Rect {
        x: clamped_x,
        y: clamped_y,
        w,
        h,
    }
}

/// Premultiplied BGRA8 software canvas anchored at physical desktop `(origin_x, origin_y)`.
pub struct HudCanvas {
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: i32,
    pub height: i32,
    pub bgra: Vec<u8>,
}

impl HudCanvas {
    pub fn new(origin_x: i32, origin_y: i32, width: i32, height: i32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let len = (w as usize) * (h as usize) * 4;
        Self {
            origin_x,
            origin_y,
            width: w,
            height: h,
            bgra: vec![0u8; len],
        }
    }

    pub fn clear(&mut self) {
        self.bgra.fill(0);
    }

    #[inline]
    fn to_local(&self, x: i32, y: i32) -> (i32, i32) {
        (x - self.origin_x, y - self.origin_y)
    }

    /// Premultiplied Porter-Duff source-over pixel blend. Preserves `b, g, r <= a`.
    #[inline]
    pub fn blend_pixel_local(&mut self, lx: i32, ly: i32, src: [u8; 4]) {
        if lx < 0 || ly < 0 || lx >= self.width || ly >= self.height || src[3] == 0 {
            return;
        }
        let idx = ((ly as usize) * (self.width as usize) + (lx as usize)) * 4;
        if src[3] == 255 {
            self.bgra[idx..idx + 4].copy_from_slice(&src);
            return;
        }
        let inv_a = (255 - src[3]) as u16;
        let dst = &mut self.bgra[idx..idx + 4];
        dst[0] = (src[0] as u16 + (dst[0] as u16 * inv_a + 127) / 255).min(255) as u8;
        dst[1] = (src[1] as u16 + (dst[1] as u16 * inv_a + 127) / 255).min(255) as u8;
        dst[2] = (src[2] as u16 + (dst[2] as u16 * inv_a + 127) / 255).min(255) as u8;
        dst[3] = (src[3] as u16 + (dst[3] as u16 * inv_a + 127) / 255).min(255) as u8;
    }

    pub fn fill_rect_local(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgba) {
        if w <= 0 || h <= 0 || color.a == 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width);
        let y1 = (y + h).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let src = color.premultiply();
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_pixel_local(px, py, src);
            }
        }
    }

    /// Filled rectangle with 1px chamfered corners for debug pills.
    pub fn fill_pill_local(&mut self, x: i32, y: i32, w: i32, h: i32, fill: Rgba, border: Rgba) {
        if w < 4 || h < 4 {
            self.fill_rect_local(x, y, w, h, fill);
            return;
        }
        self.fill_rect_local(x + 1, y + 1, w - 2, h - 2, fill);

        let bsrc = border.premultiply();
        for px in (x + 1)..(x + w - 1) {
            self.blend_pixel_local(px, y, bsrc);
            self.blend_pixel_local(px, y + h - 1, bsrc);
        }
        for py in (y + 1)..(y + h - 1) {
            self.blend_pixel_local(x, py, bsrc);
            self.blend_pixel_local(x + w - 1, py, bsrc);
        }
    }

    /// Anti-aliased SDF rounded pill with crisp 1.25px border and soft shadow.
    pub fn draw_rounded_pill_local(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        fill: Rgba,
        border: Rgba,
    ) {
        let r = radius.min(w * 0.5).min(h * 0.5).max(1.0);
        let hw = w * 0.5 - r;
        let hh = h * 0.5 - r;
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;

        let x0 = ((x - 4.0).floor() as i32).max(0);
        let y0 = ((y - 4.0).floor() as i32).max(0);
        let x1 = ((x + w + 5.0).ceil() as i32).min(self.width);
        let y1 = ((y + h + 6.0).ceil() as i32).min(self.height);

        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let qx = (fx - cx).abs() - hw;
                let qy = (fy - cy).abs() - hh;
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                let inside = qx.max(qy).min(0.0);
                let sdf = outside + inside - r;

                if sdf > 4.0 {
                    continue;
                }
                if sdf > 0.5 {
                    // Subtle soft drop shadow
                    let t = (1.0 - (sdf - 0.5) / 3.5).clamp(0.0, 1.0);
                    let sh = Rgba::new(2, 6, 16, ((t * t) * 78.0) as u8).with_alpha(fill.a as f32 / 255.0);
                    self.blend_pixel_local(px, py, sh.premultiply());
                } else {
                    let cov = (0.5 - sdf).clamp(0.0, 1.0);
                    let col = if sdf > -1.4 {
                        // Crisp glowing edge
                        border.with_alpha(cov)
                    } else {
                        fill.with_alpha(cov)
                    };
                    self.blend_pixel_local(px, py, col.premultiply());
                }
            }
        }
    }

    /// Anti-aliased soft radial glow / disc.
    pub fn draw_soft_disc_local(&mut self, cx: f32, cy: f32, radius: f32, color: Rgba, softness: f32) {
        if radius <= 0.2 || color.a == 0 {
            return;
        }
        let x0 = ((cx - radius - 1.0).floor() as i32).max(0);
        let y0 = ((cy - radius - 1.0).floor() as i32).max(0);
        let x1 = ((cx + radius + 1.0).ceil() as i32).min(self.width);
        let y1 = ((cy + radius + 1.0).ceil() as i32).min(self.height);
        let inner = (radius - softness).max(0.0);
        let span = (radius - inner).max(0.5);

        for py in y0..y1 {
            let dy = (py as f32 + 0.5) - cy;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist >= radius {
                    continue;
                }
                let t = if dist <= inner {
                    1.0
                } else {
                    let u = 1.0 - (dist - inner) / span;
                    u * u * (3.0 - 2.0 * u) // smoothstep falloff
                };
                self.blend_pixel_local(px, py, color.with_alpha(t).premultiply());
            }
        }
    }

    /// Anti-aliased expanding sonar click ring.
    pub fn draw_ring_local(&mut self, cx: f32, cy: f32, radius: f32, half_width: f32, color: Rgba) {
        if radius <= 0.5 || color.a == 0 {
            return;
        }
        let outer = radius + half_width + 1.5;
        let x0 = ((cx - outer).floor() as i32).max(0);
        let y0 = ((cy - outer).floor() as i32).max(0);
        let x1 = ((cx + outer).ceil() as i32).min(self.width);
        let y1 = ((cy + outer).ceil() as i32).min(self.height);

        for py in y0..y1 {
            let dy = (py as f32 + 0.5) - cy;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let band = (dist - radius).abs();
                if band < half_width + 1.2 {
                    let cov = ((half_width + 1.2 - band) / 1.4).clamp(0.0, 1.0);
                    self.blend_pixel_local(px, py, color.with_alpha(cov).premultiply());
                }
            }
        }
    }

    /// Anti-aliased glowing line segment for curved comet flight wake.
    pub fn draw_capsule_local(
        &mut self,
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        radius: f32,
        color: Rgba,
    ) {
        if color.a == 0 || radius <= 0.2 {
            return;
        }
        let pad = radius + 2.0;
        let x0 = (ax.min(bx) - pad).floor().max(0.0) as i32;
        let y0 = (ay.min(by) - pad).floor().max(0.0) as i32;
        let x1 = ((ax.max(bx) + pad).ceil() as i32).min(self.width);
        let y1 = ((ay.max(by) + pad).ceil() as i32).min(self.height);
        let abx = bx - ax;
        let aby = by - ay;
        let ab_len_sq = (abx * abx + aby * aby).max(1e-4);

        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let t = (((fx - ax) * abx + (fy - ay) * aby) / ab_len_sq).clamp(0.0, 1.0);
                let dx = fx - (ax + abx * t);
                let dy = fy - (ay + aby * t);
                let d = (dx * dx + dy * dy).sqrt();
                if d < radius + 1.2 {
                    let cov = ((radius + 1.2 - d) / (radius + 1.2)).clamp(0.0, 1.0);
                    self.blend_pixel_local(px, py, color.with_alpha(cov * cov).premultiply());
                }
            }
        }
    }

    pub fn stroke_rect_local(&mut self, x: i32, y: i32, w: i32, h: i32, thickness: i32, color: Rgba) {
        let t = thickness.max(1);
        if w <= 0 || h <= 0 || color.a == 0 {
            return;
        }
        self.fill_rect_local(x, y, w, t, color);
        self.fill_rect_local(x, y + h - t, w, t, color);
        self.fill_rect_local(x, y + t, t, (h - 2 * t).max(0), color);
        self.fill_rect_local(x + w - t, y + t, t, (h - 2 * t).max(0), color);
    }

    pub fn draw_text_local(&mut self, x: i32, y: i32, text: &str, scale: i32, color: Rgba) {
        let s = scale.max(1);
        let src = color.premultiply();
        let mut cursor_x = x;
        for ch in text.chars() {
            let rows = glyph_5x7(ch);
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..GLYPH_W {
                    if (bits & (1 << (4 - rx))) != 0 {
                        let bx = cursor_x + rx * s;
                        let by = y + (ry as i32) * s;
                        for sy in 0..s {
                            for sx in 0..s {
                                self.blend_pixel_local(bx + sx, by + sy, src);
                            }
                        }
                    }
                }
            }
            cursor_x += GLYPH_ADVANCE * s;
        }
    }

    /// Render the sleek Skydive/Freefall floating vector agent cursor, comet wake, click ripples, and pill.
    pub fn render_agent_cursor(&mut self, frame: &CursorRenderFrame) {
        if frame.opacity <= 0.01 || frame.mood == AgentCursorMood::Hidden {
            return;
        }
        let op = frame.opacity;
        let (core_fill, accent) = mood_palette(frame.mood);
        let cx = frame.x - self.origin_x as f32;
        let cy = frame.y - self.origin_y as f32;

        // 1. Curved comet flight wake behind the swooping pointer
        if frame.trail.len() >= 2 {
            for win in frame.trail.windows(2) {
                let a = &win[0];
                let b = &win[1];
                let life = (1.0 - b.age_frac).clamp(0.0, 1.0);
                let col = accent.with_alpha(life * life * 0.42 * op);
                let r = 1.5 + life * 4.2;
                self.draw_capsule_local(
                    a.x - self.origin_x as f32,
                    a.y - self.origin_y as f32,
                    b.x - self.origin_x as f32,
                    b.y - self.origin_y as f32,
                    r,
                    col,
                );
            }
        }

        // 2. Expanding sonar click ripples at target impact point
        for rip in &frame.ripples {
            let p = rip.progress;
            let ease = 1.0 - (1.0 - p).powi(2);
            let (_, r_accent) = mood_palette(rip.mood);
            let rx = rip.x - self.origin_x as f32;
            let ry = rip.y - self.origin_y as f32;
            let outer_r = 5.0 + ease * 32.0;
            let fade = (1.0 - p).powf(1.4) * op;
            self.draw_ring_local(rx, ry, outer_r, 1.6, r_accent.with_alpha(fade * 0.92));
            if p < 0.45 {
                let flash = (1.0 - p / 0.45) * op;
                self.draw_soft_disc_local(rx, ry, 10.0 * (1.0 + p), r_accent.with_alpha(flash * 0.35), 9.0);
            }
        }

        // 3. Soft breathing ambient aura centered under the arrowhead body
        let ca = frame.angle_rad.cos();
        let sa = frame.angle_rad.sin();
        let breathe = 0.5 + 0.5 * frame.pulse_phase.sin();
        let aura_r = 17.0 + breathe * 5.5;
        self.draw_soft_disc_local(
            cx - ca * 13.0,
            cy - sa * 13.0,
            aura_r,
            accent.with_alpha((0.20 + 0.11 * breathe) * op),
            aura_r,
        );

        // 4. Iconic directional Navigation Arrowhead / Dart cursor (exact tip at (cx, cy), rotated by angle_rad)
        // Local coordinates where +X is the forward nose direction and +Y is the right wing:
        const DART_LOCAL: [(f32, f32); 4] = [
            (0.0, 0.0),      // Sharp leading tip (exact click coordinate!)
            (-25.0, -11.5),  // Swept left wing
            (-17.2, 0.0),    // Crisp concave stealth tail notch
            (-25.0, 11.5),   // Swept right wing
        ];
        let x0 = ((cx - 35.0).floor() as i32).max(0);
        let y0 = ((cy - 35.0).floor() as i32).max(0);
        let x1 = ((cx + 35.0).ceil() as i32).min(self.width);
        let y1 = ((cy + 35.0).ceil() as i32).min(self.height);

        for py in y0..y1 {
            let dy = (py as f32 + 0.5) - cy;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - cx;

                // Soft floating elevation drop shadow (offset 2.6px downward in screen space)
                let sdy = dy - 2.6;
                let srx = dx * ca + sdy * sa;
                let sry = -dx * sa + sdy * ca;
                let shadow_sdf = polygon_sdf_4(srx, sry, &DART_LOCAL);
                if shadow_sdf < 4.5 {
                    let st = (1.0 - (shadow_sdf + 0.8).max(0.0) / 5.3).clamp(0.0, 1.0);
                    let sh_col = Rgba::new(2, 6, 16, 128).with_alpha(st * st * 0.48 * op);
                    self.blend_pixel_local(px, py, sh_col.premultiply());
                }

                // Inverse-rotate screen delta into dart's local frame (+X = nose, +Y = right wing)
                let rx = dx * ca + dy * sa;
                let ry = -dx * sa + dy * ca;
                let sdf = polygon_sdf_4(rx, ry, &DART_LOCAL);
                if sdf > 6.0 {
                    continue;
                }
                if sdf > 0.7 {
                    // Subtle luminous halo hugging the silhouette
                    let t = (1.0 - (sdf - 0.7) / 5.3).clamp(0.0, 1.0);
                    let glow = accent.with_alpha(t * t * 0.36 * op);
                    self.blend_pixel_local(px, py, glow.premultiply());
                } else {
                    let cov = (0.7 - sdf).clamp(0.0, 1.0) * op;
                    let col = if sdf > -1.65 {
                        // Razor-crisp white outer rim so arrowhead pops cleanly on both light & dark apps
                        Rgba::new(255, 255, 255, 254).with_alpha(cov)
                    } else {
                        // Sleek 3D faceted stealth-dart shading: brighter left facet, deeper right facet,
                        // glowing gradient from nose to notch, and subtle luminous center spine ridge!
                        let nose_t = ((-rx) / 24.0).clamp(0.0, 1.0);
                        let spine = (1.0 - ry.abs() / 1.8).clamp(0.0, 1.0) * 0.24;
                        let facet = if ry < 0.0 { 1.12 } else { 0.88 };
                        let r = (((accent.r as f32 * (1.0 - nose_t) + core_fill.r as f32 * nose_t)
                            * facet
                            + 255.0 * spine)
                            .clamp(0.0, 255.0)) as u8;
                        let g = (((accent.g as f32 * (1.0 - nose_t) + core_fill.g as f32 * nose_t)
                            * facet
                            + 255.0 * spine)
                            .clamp(0.0, 255.0)) as u8;
                        let b = (((accent.b as f32 * (1.0 - nose_t) + core_fill.b as f32 * nose_t)
                            * facet
                            + 255.0 * spine)
                            .clamp(0.0, 255.0)) as u8;
                        Rgba::new(r, g, b, 252).with_alpha(cov)
                    };
                    self.blend_pixel_local(px, py, col.premultiply());
                }
            }
        }

        // 5. Minimal floating status tag trailing cleanly below-right of the arrowhead
        if let Some(ref raw_label) = frame.label {
            if !raw_label.is_empty() {
                let text = truncate_ascii(raw_label, 24);
                let scale = 2;
                let (tw, th) = measure_text(&text, scale);
                let pw = tw + 26;
                let ph = th + 12;

                // Place neatly clear of the arrowhead body and flip if near monitor edges
                let mut px = (cx + 22.0).round() as i32;
                let mut py = (cy + 20.0).round() as i32;
                if px + pw + 8 > self.width {
                    px = (cx as i32 - pw - 14).max(6);
                }
                if py + ph + 8 > self.height {
                    py = (cy as i32 - ph - 14).max(6);
                }

                let bg = if frame.mood == AgentCursorMood::Abort {
                    BG_STATUS_ABORT
                } else {
                    BG_PILL
                };
                self.draw_rounded_pill_local(
                    px as f32,
                    py as f32,
                    pw as f32,
                    ph as f32,
                    8.0,
                    bg.with_alpha(op),
                    accent.with_alpha(0.85 * op),
                );
                // Live glowing status dot inside pill
                self.draw_soft_disc_local(
                    px as f32 + 10.5,
                    py as f32 + ph as f32 * 0.5,
                    3.8,
                    accent.with_alpha((0.8 + 0.2 * breathe) * op),
                    1.2,
                );
                self.draw_text_local(px + 18, py + 6, &text, scale, TEXT_WHITE.with_alpha(op));
            }
        }
    }

    /// Render the complete HUD scene into this canvas (returns count of drawn debug `#N` badges).
    pub fn render_scene(&mut self, input: &OverlayRenderInput) -> usize {
        self.clear();

        // 1. Optional debug 16x9 SIAN dirty-tile overlay (opt-in only)
        if let Some(ref dirty) = input.dirty_tiles {
            self.render_dirty_tiles(dirty);
        }

        // 2. Optional debug #1..#N element boxes (opt-in only — OFF by default!)
        let mut drawn_badges = 0usize;
        if input.show_badges && !input.badges.is_empty() {
            if let Some(wb) = input.window_bounds {
                let (lx, ly) = self.to_local(wb.x, wb.y);
                self.stroke_rect_local(lx, ly, wb.w, wb.h, 1, WINDOW_FRAME);
            }

            let scale = (input.badge_scale as i32).clamp(1, 3);
            let placements = layout_badge_pills(
                &input.badges,
                self.origin_x,
                self.origin_y,
                self.width,
                self.height,
                scale,
                input.max_badges,
            );

            for (badge, _) in &placements {
                let (lx, ly) = self.to_local(badge.bounds.x, badge.bounds.y);
                let outline = if badge.sensitive {
                    Rgba::new(248, 113, 113, 170)
                } else if badge.focused {
                    Rgba::new(52, 211, 153, 185)
                } else {
                    CYAN_OUTLINE
                };
                self.stroke_rect_local(lx, ly, badge.bounds.w, badge.bounds.h, 1, outline);
            }

            let pad_x = 4 * scale;
            let pad_y = 2 * scale;
            for (badge, pill_rect) in &placements {
                let label = if badge.sensitive {
                    format!("#{}!", badge.id)
                } else {
                    format!("#{}", badge.id)
                };
                let (fill, border) = if badge.sensitive {
                    (BG_PILL_SENSITIVE, CRIMSON_BORDER)
                } else if badge.focused {
                    (BG_PILL, EMERALD_BORDER)
                } else {
                    (BG_PILL, CYAN_BORDER)
                };
                self.fill_pill_local(pill_rect.x, pill_rect.y, pill_rect.w, pill_rect.h, fill, border);
                self.draw_text_local(
                    pill_rect.x + pad_x,
                    pill_rect.y + pad_y,
                    &label,
                    scale,
                    TEXT_WHITE,
                );
                drawn_badges += 1;
            }

            // Debug target outline when badges are explicitly turned on
            if let Some(ref hl) = input.highlight {
                let (border, fill) = match hl.kind {
                    HighlightKind::DryRun => (AMBER_BORDER, AMBER_FILL),
                    HighlightKind::Live => (EMERALD_BORDER, EMERALD_FILL),
                    HighlightKind::AwaitingConfirm | HighlightKind::Abort => {
                        (CRIMSON_BORDER, CRIMSON_FILL)
                    }
                };
                if let Some(rect) = hl.bounds {
                    let (lx, ly) = self.to_local(rect.x, rect.y);
                    self.fill_rect_local(lx, ly, rect.w, rect.h, fill);
                    self.stroke_rect_local(lx - 1, ly - 1, rect.w + 2, rect.h + 2, 2, border);
                }
            }

            self.render_debug_status_pill(input, drawn_badges);
        } else if input.dirty_tiles.is_some() {
            self.render_debug_status_pill(input, 0);
        }

        // 3. Primary Skydive/Freefall floating Agent Cursor (always drawn crisp on top!)
        if let Some(ref cur) = input.cursor {
            self.render_agent_cursor(cur);
        }

        drawn_badges
    }

    fn render_dirty_tiles(&mut self, dirty: &DirtyTileOverlay) {
        let b = dirty.bounds;
        if !b.is_valid() {
            return;
        }
        let tile_w = b.w as f64 / DirtyTileMask::GRID_W as f64;
        let tile_h = b.h as f64 / DirtyTileMask::GRID_H as f64;

        for row in 0..DirtyTileMask::GRID_H {
            for col in 0..DirtyTileMask::GRID_W {
                let idx = row * DirtyTileMask::GRID_W + col;
                if !dirty.mask.is_dirty(idx) {
                    continue;
                }
                let tx = b.x + (col as f64 * tile_w).round() as i32;
                let ty = b.y + (row as f64 * tile_h).round() as i32;
                let tw = (((col + 1) as f64 * tile_w).round() as i32 - (col as f64 * tile_w).round() as i32).max(2);
                let th = (((row + 1) as f64 * tile_h).round() as i32 - (row as f64 * tile_h).round() as i32).max(2);
                let (lx, ly) = self.to_local(tx, ty);
                self.fill_rect_local(lx, ly, tw, th, TILE_FILL);
                self.stroke_rect_local(lx, ly, tw, th, 1, TILE_BORDER);
            }
        }
    }

    fn render_debug_status_pill(&mut self, input: &OverlayRenderInput, drawn_badges: usize) {
        let scale = 2;
        let (bg, border, text) = if let Some(ref banner) = input.abort_banner {
            (
                BG_STATUS_ABORT,
                CRIMSON_BORDER,
                truncate_ascii(&format!("ABORT | {banner}"), 44),
            )
        } else {
            let mode = if input.dry_run { "DRY-RUN" } else { "LIVE" };
            let accent = if input.dry_run { AMBER_BORDER } else { EMERALD_BORDER };
            let mut parts = vec![format!("EH | {mode}")];
            if drawn_badges > 0 {
                parts.push(format!("{drawn_badges} NODES"));
            }
            if let Some(ref dirty) = input.dirty_tiles {
                parts.push(format!("TILES {}/144", dirty.mask.dirty_count));
            }
            parts.push("ESCX2 STOP".to_string());
            (BG_STATUS_NORMAL, accent, parts.join(" | "))
        };

        let (tw, th) = measure_text(&text, scale);
        let pw = tw + 24;
        let ph = th + 14;
        let x = (self.width - pw - 18).max(12);
        let y = 14;

        self.fill_pill_local(x, y, pw, ph, bg, border);
        self.fill_rect_local(x + 7, y + ph / 2 - 3, 6, 6, border);
        self.draw_text_local(x + 17, y + 7, &text, scale, TEXT_WHITE);

        if let Some(ref title) = input.window_label {
            if !title.is_empty() && input.abort_banner.is_none() {
                let cap = truncate_ascii(title, 36);
                let (cw, ch) = measure_text(&cap, 1);
                let cpw = cw + 12;
                let cph = ch + 6;
                let cx = (self.width - cpw - 18).max(12);
                self.fill_pill_local(cx, y + ph + 4, cpw, cph, BG_STATUS_NORMAL, WINDOW_FRAME);
                self.draw_text_local(cx + 6, y + ph + 7, &cap, 1, TEXT_MUTED);
            }
        }
    }
}

/// Exact signed distance from `(px, py)` to a 4-vertex closed polygon (negative inside, positive outside).
#[inline]
fn polygon_sdf_4(px: f32, py: f32, v: &[(f32, f32); 4]) -> f32 {
    let mut d_sq = f32::MAX;
    let mut inside = false;
    let mut j = 3;
    for i in 0..4 {
        let (xi, yi) = v[i];
        let (xj, yj) = v[j];
        let ex = xj - xi;
        let ey = yj - yi;
        let wx = px - xi;
        let wy = py - yi;
        let denom = (ex * ex + ey * ey).max(1e-6);
        let h = ((wx * ex + wy * ey) / denom).clamp(0.0, 1.0);
        let bx = wx - ex * h;
        let by = wy - ey * h;
        let cur = bx * bx + by * by;
        if cur < d_sq {
            d_sq = cur;
        }
        let cond = ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if cond {
            inside = !inside;
        }
        j = i;
    }
    let dist = d_sq.sqrt();
    if inside { -dist } else { dist }
}

/// Greedily place `#N` badge pills in local canvas coordinates while avoiding overlap (debug mode).
pub fn layout_badge_pills<'a>(
    badges: &'a [BadgeItem],
    origin_x: i32,
    origin_y: i32,
    canvas_w: i32,
    canvas_h: i32,
    scale: i32,
    max_badges: usize,
) -> Vec<(&'a BadgeItem, Rect)> {
    let pad_x = 4 * scale;
    let pad_y = 2 * scale;
    let mut placed: Vec<(&'a BadgeItem, Rect)> = Vec::with_capacity(badges.len().min(max_badges));

    for badge in badges.iter().take(max_badges) {
        if !badge.bounds.is_valid() {
            continue;
        }
        let label = if badge.sensitive {
            format!("#{}!", badge.id)
        } else {
            format!("#{}", badge.id)
        };
        let (tw, th) = measure_text(&label, scale);
        let pw = tw + pad_x * 2;
        let ph = th + pad_y * 2;

        let lx = badge.bounds.x - origin_x;
        let ly = badge.bounds.y - origin_y;

        if lx + badge.bounds.w < 0 || ly + badge.bounds.h < 0 || lx >= canvas_w || ly >= canvas_h {
            continue;
        }

        let candidates = [
            (lx, ly),
            (lx + badge.bounds.w - pw, ly),
            (lx, ly + badge.bounds.h - ph),
            (lx, ly - ph - 2),
            (lx + pw + 2, ly),
            (lx, ly + ph + 2),
        ];

        let mut chosen = Rect {
            x: lx.clamp(2, (canvas_w - pw - 2).max(2)),
            y: ly.clamp(2, (canvas_h - ph - 2).max(2)),
            w: pw,
            h: ph,
        };

        for (cx, cy) in candidates {
            let cand = Rect {
                x: cx.clamp(2, (canvas_w - pw - 2).max(2)),
                y: cy.clamp(2, (canvas_h - ph - 2).max(2)),
                w: pw,
                h: ph,
            };
            if !placed.iter().any(|(_, r)| rects_overlap(*r, cand)) {
                chosen = cand;
                break;
            }
        }

        placed.push((badge, chosen));
    }

    placed
}

fn rects_overlap(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
}

fn truncate_ascii(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        if ch.is_ascii() && !ch.is_control() {
            out.push(ch);
        } else if ch == '—' || ch == '–' {
            out.push('-');
        } else {
            out.push(' ');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor::{RippleSnapshot, TrailSample};
    use crate::TargetHighlight;

    #[test]
    fn premultiplied_bgra_invariant_holds_and_badges_deoverlap() {
        let badges = vec![
            BadgeItem {
                id: 1,
                bounds: Rect { x: 100, y: 100, w: 60, h: 30 },
                focused: false,
                sensitive: false,
            },
            BadgeItem {
                id: 2,
                bounds: Rect { x: 102, y: 100, w: 60, h: 30 },
                focused: true,
                sensitive: false,
            },
            BadgeItem {
                id: 3,
                bounds: Rect { x: 200, y: 160, w: 120, h: 32 },
                focused: false,
                sensitive: true,
            },
        ];

        let placements = layout_badge_pills(&badges, 0, 0, 640, 360, 2, 80);
        assert_eq!(placements.len(), 3);
        assert!(!rects_overlap(placements[0].1, placements[1].1));

        let mut canvas = HudCanvas::new(0, 0, 640, 360);
        let input = OverlayRenderInput {
            dry_run: false,
            show_badges: true,
            max_badges: 80,
            badge_scale: 2,
            window_bounds: Some(Rect { x: 50, y: 50, w: 500, h: 280 }),
            window_label: Some("VS Code — event-horizon".into()),
            badges,
            highlight: Some(TargetHighlight {
                kind: HighlightKind::Live,
                bounds: Some(Rect { x: 100, y: 100, w: 60, h: 30 }),
                point: Some((130, 115)),
                label: "Settings".into(),
            }),
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
            cursor: Some(CursorRenderFrame {
                x: 240.0,
                y: 180.0,
                angle_rad: 0.35,
                mood: AgentCursorMood::Acting,
                opacity: 1.0,
                pulse_phase: 1.2,
                label: Some("Settings".into()),
                trail: vec![
                    TrailSample { x: 160.0, y: 150.0, age_frac: 0.7 },
                    TrailSample { x: 200.0, y: 165.0, age_frac: 0.35 },
                    TrailSample { x: 240.0, y: 180.0, age_frac: 0.0 },
                ],
                ripples: vec![RippleSnapshot {
                    x: 240.0,
                    y: 180.0,
                    progress: 0.35,
                    mood: AgentCursorMood::Acting,
                }],
            }),
        };

        let drawn = canvas.render_scene(&input);
        assert_eq!(drawn, 3);

        // Verify premultiplied alpha invariant (b, g, r <= a) across every single pixel
        let mut nonzero = 0usize;
        for px in canvas.bgra.chunks_exact(4) {
            assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]);
            if px[3] > 0 {
                nonzero += 1;
            }
        }
        assert!(nonzero > 500, "expected rendered pixels, got {nonzero}");
    }

    #[test]
    fn clean_agent_cursor_renders_without_boxes_and_computes_tight_bounds() {
        let frame = CursorRenderFrame {
            x: 620.0,
            y: 410.0,
            angle_rad: crate::cursor::REST_ANGLE_RAD,
            mood: AgentCursorMood::Thinking,
            opacity: 1.0,
            pulse_phase: 0.8,
            label: Some("Thinking...".into()),
            trail: vec![],
            ripples: vec![],
        };
        let mon = Rect { x: 0, y: 0, w: 2560, h: 1440 };
        let bounds = cursor_scene_bounds(&frame, mon);
        assert!(bounds.w < 700 && bounds.h < 300, "expected compact cursor rect, got {bounds:?}");

        let mut canvas = HudCanvas::new(bounds.x, bounds.y, bounds.w, bounds.h);
        let input = OverlayRenderInput {
            dry_run: false,
            show_badges: false,
            max_badges: 80,
            badge_scale: 2,
            window_bounds: Some(Rect { x: 0, y: 0, w: 1920, h: 1080 }),
            window_label: Some("Edge".into()),
            badges: vec![],
            highlight: None,
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
            cursor: Some(frame),
        };
        assert_eq!(canvas.render_scene(&input), 0);
        // Verify rotated arrowhead interior ~10px behind tip along -REST_ANGLE_RAD is solid
        let body_x = (620.0 - crate::cursor::REST_ANGLE_RAD.cos() * 10.0).round() as i32;
        let body_y = (410.0 - crate::cursor::REST_ANGLE_RAD.sin() * 10.0).round() as i32;
        let lx = body_x - bounds.x;
        let ly = body_y - bounds.y;
        let idx = ((ly as usize) * (bounds.w as usize) + (lx as usize)) * 4;
        assert!(canvas.bgra[idx + 3] > 200, "expected solid agent cursor body pixel");
        for px in canvas.bgra.chunks_exact(4) {
            assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]);
        }
    }

    #[test]
    fn negative_multimonitor_origin_renders_safely() {
        let mut canvas = HudCanvas::new(-1920, 0, 1920, 1080);
        let input = OverlayRenderInput {
            dry_run: false,
            show_badges: true,
            max_badges: 40,
            badge_scale: 2,
            window_bounds: Some(Rect { x: -1800, y: 80, w: 800, h: 600 }),
            window_label: Some("Left Monitor".into()),
            badges: vec![BadgeItem {
                id: 7,
                bounds: Rect { x: -1750, y: 120, w: 100, h: 32 },
                focused: true,
                sensitive: false,
            }],
            highlight: None,
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
            cursor: None,
        };
        assert_eq!(canvas.render_scene(&input), 1);
    }

    #[test]
    fn dirty_tile_overlay_highlights_only_marked_macro_tile() {
        let mut mask = DirtyTileMask {
            bits: [0; 3],
            dirty_count: 0,
            total_tiles: DirtyTileMask::TOTAL_TILES as u32,
            dirty_bounds: None,
        };
        mask.set_dirty(4 * DirtyTileMask::GRID_W + 8);
        let mut canvas = HudCanvas::new(0, 0, 320, 180);
        let input = OverlayRenderInput {
            dry_run: false,
            show_badges: false,
            max_badges: 80,
            badge_scale: 1,
            window_bounds: None,
            window_label: None,
            badges: vec![],
            highlight: None,
            dirty_tiles: Some(DirtyTileOverlay {
                bounds: Rect { x: 0, y: 0, w: 320, h: 180 },
                mask,
            }),
            abort_banner: None,
            voice_banner: None,
            cursor: None,
        };
        canvas.render_scene(&input);

        let inside_idx = (90 * 320 + 170) * 4;
        assert!(canvas.bgra[inside_idx + 3] > 0);
        let clean_idx = (150 * 320 + 10) * 4;
        assert_eq!(canvas.bgra[clean_idx + 3], 0);
    }
}
