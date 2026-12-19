//! Pure-Rust premultiplied-BGRA8 2D HUD rasterizer for Event Horizon.
//!
//! Renders `#1..#N` element badges, smart collision-avoided pills, dry-run/live/confirm
//! action highlights, 16x9 SIAN dirty-tile overlays, and the minimal status pill directly
//! into a 32-bit premultiplied BGRA buffer suitable for Win32 `UpdateLayeredWindow`.

use eh_core::{DirtyTileMask, Rect};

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
    fn premultiply(self) -> [u8; 4] {
        let a = self.a as u16;
        let b = ((self.b as u16 * a + 127) / 255) as u8;
        let g = ((self.g as u16 * a + 127) / 255) as u8;
        let r = ((self.r as u16 * a + 127) / 255) as u8;
        [b, g, r, self.a]
    }
}

// High-contrast obsidian + neon HUD palette
const BG_PILL: Rgba = Rgba::new(12, 18, 30, 232);
const BG_PILL_SENSITIVE: Rgba = Rgba::new(42, 14, 18, 240);
const BG_STATUS_NORMAL: Rgba = Rgba::new(10, 15, 26, 230);
const BG_STATUS_ABORT: Rgba = Rgba::new(153, 27, 27, 242);

const CYAN_BORDER: Rgba = Rgba::new(56, 189, 248, 245);
const CYAN_OUTLINE: Rgba = Rgba::new(56, 189, 248, 120);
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

    /// Filled rectangle with 1px chamfered corners for crisp modern pill styling.
    pub fn fill_pill_local(&mut self, x: i32, y: i32, w: i32, h: i32, fill: Rgba, border: Rgba) {
        if w < 4 || h < 4 {
            self.fill_rect_local(x, y, w, h, fill);
            return;
        }
        // Interior fill excluding 4 corner pixels
        self.fill_rect_local(x + 1, y + 1, w - 2, h - 2, fill);

        let bsrc = border.premultiply();
        // Top & bottom border (chamfered 1px at corners)
        for px in (x + 1)..(x + w - 1) {
            self.blend_pixel_local(px, y, bsrc);
            self.blend_pixel_local(px, y + h - 1, bsrc);
        }
        // Left & right border
        for py in (y + 1)..(y + h - 1) {
            self.blend_pixel_local(x, py, bsrc);
            self.blend_pixel_local(x + w - 1, py, bsrc);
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

    pub fn draw_crosshair_local(&mut self, cx: i32, cy: i32, radius: i32, color: Rgba) {
        let r = radius.max(6);
        self.fill_rect_local(cx - r, cy - 1, r * 2 + 1, 3, color);
        self.fill_rect_local(cx - 1, cy - r, 3, r * 2 + 1, color);
        self.stroke_rect_local(cx - r / 2, cy - r / 2, r + 1, r + 1, 2, color);
    }

    /// Render the complete HUD scene into this canvas (returns count of drawn `#N` badges).
    pub fn render_scene(&mut self, input: &OverlayRenderInput) -> usize {
        self.clear();

        // 1. Optional 16x9 SIAN dirty-tile overlay
        if let Some(ref dirty) = input.dirty_tiles {
            self.render_dirty_tiles(dirty);
        }

        // 2. Subtle hairline around the active inspected window
        if let Some(wb) = input.window_bounds {
            let (lx, ly) = self.to_local(wb.x, wb.y);
            self.stroke_rect_local(lx, ly, wb.w, wb.h, 1, WINDOW_FRAME);
        }

        // 3. #1..#N element outlines + collision-avoided badge pills
        let mut drawn_badges = 0usize;
        if input.show_badges && !input.badges.is_empty() {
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

            // First pass: subtle element bounding boxes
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

            // Second pass: crisp #N pills on top so text is never obscured by outlines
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
        }

        // 4. Active target highlight (Dry-Run amber, Live emerald, Confirm crimson)
        if let Some(ref hl) = input.highlight {
            let (border, fill, tag) = match hl.kind {
                HighlightKind::DryRun => (AMBER_BORDER, AMBER_FILL, "DRY-RUN"),
                HighlightKind::Live => (EMERALD_BORDER, EMERALD_FILL, "LIVE"),
                HighlightKind::AwaitingConfirm => (CRIMSON_BORDER, CRIMSON_FILL, "CONFIRM"),
                HighlightKind::Abort => (CRIMSON_BORDER, CRIMSON_FILL, "ABORT"),
            };

            if let Some(rect) = hl.bounds {
                let (lx, ly) = self.to_local(rect.x, rect.y);
                self.fill_rect_local(lx, ly, rect.w, rect.h, fill);
                self.stroke_rect_local(lx - 2, ly - 2, rect.w + 4, rect.h + 4, 3, border);
            }
            if let Some((px, py)) = hl.point {
                let (lx, ly) = self.to_local(px, py);
                self.draw_crosshair_local(lx, ly, 12, border);
            }

            // Floating callout pill anchored above target rect (or top-center fallback)
            let callout_text = truncate_ascii(&format!("{tag}: {}", hl.label), 54);
            let scale = 2;
            let (tw, th) = measure_text(&callout_text, scale);
            let pw = tw + 20;
            let ph = th + 12;
            let (cx, cy) = if let Some(rect) = hl.bounds {
                let (lx, ly) = self.to_local(rect.x, rect.y);
                let px = lx.clamp(12, (self.width - pw - 12).max(12));
                let py = if ly >= ph + 14 {
                    ly - ph - 8
                } else {
                    (ly + rect.h + 8).min(self.height - ph - 12)
                };
                (px, py.max(12))
            } else if let Some((px_abs, py_abs)) = hl.point {
                let (lx, ly) = self.to_local(px_abs, py_abs);
                (
                    (lx - pw / 2).clamp(12, (self.width - pw - 12).max(12)),
                    (ly - ph - 18).clamp(12, (self.height - ph - 12).max(12)),
                )
            } else {
                ((self.width - pw) / 2, 56)
            };
            self.fill_pill_local(cx, cy, pw, ph, BG_PILL, border);
            self.draw_text_local(cx + 10, cy + 6, &callout_text, scale, TEXT_WHITE);
        }

        // 5. Minimal top-right HUD status pill (always crisp & unobtrusive)
        self.render_status_pill(input, drawn_badges);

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

    fn render_status_pill(&mut self, input: &OverlayRenderInput, drawn_badges: usize) {
        let scale = 2;
        let (bg, border, text) = if let Some(ref banner) = input.abort_banner {
            (
                BG_STATUS_ABORT,
                CRIMSON_BORDER,
                truncate_ascii(&format!("ABORT | {banner}"), 48),
            )
        } else {
            let mode = if input.dry_run { "DRY-RUN" } else { "LIVE" };
            let accent = if input.dry_run {
                AMBER_BORDER
            } else {
                EMERALD_BORDER
            };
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
        // Mode indicator dot on the left side of the status pill
        self.fill_rect_local(x + 7, y + ph / 2 - 3, 6, 6, border);
        let text_color = if input.abort_banner.is_some() {
            TEXT_WHITE
        } else {
            TEXT_WHITE
        };
        self.draw_text_local(x + 17, y + 7, &text, scale, text_color);

        let mut next_y = y + ph + 4;

        // Optional live Voice / Whistle transcript pill right under the main status pill
        if let Some(ref voice) = input.voice_banner {
            if !voice.is_empty() && input.abort_banner.is_none() {
                let vtxt = truncate_ascii(voice, 46);
                let (vw, vh) = measure_text(&vtxt, 2);
                let vpw = vw + 22;
                let vph = vh + 10;
                let vx = (self.width - vpw - 18).max(12);
                let vborder = if vtxt.starts_with("MIC: SPEAKING") {
                    EMERALD_BORDER
                } else {
                    CYAN_BORDER
                };
                self.fill_pill_local(vx, next_y, vpw, vph, BG_STATUS_NORMAL, vborder);
                self.fill_rect_local(vx + 7, next_y + vph / 2 - 3, 6, 6, vborder);
                self.draw_text_local(vx + 17, next_y + 5, &vtxt, 2, TEXT_WHITE);
                next_y += vph + 4;
            }
        }

        // Optional subtle app title caption right below the pills when badges are visible
        if let Some(ref title) = input.window_label {
            if !title.is_empty() && input.abort_banner.is_none() {
                let cap = truncate_ascii(title, 36);
                let (cw, ch) = measure_text(&cap, 1);
                let cpw = cw + 12;
                let cph = ch + 6;
                let cx = (self.width - cpw - 18).max(12);
                self.fill_pill_local(cx, next_y, cpw, cph, BG_STATUS_NORMAL, WINDOW_FRAME);
                self.draw_text_local(cx + 6, next_y + 3, &cap, 1, TEXT_MUTED);
            }
        }
    }
}

/// Greedily place `#N` badge pills in local canvas coordinates while avoiding overlap on dense toolbars.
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

        // Skip badges completely off this monitor
        if lx + badge.bounds.w < 0 || ly + badge.bounds.h < 0 || lx >= canvas_w || ly >= canvas_h {
            continue;
        }

        // Try top-left, then top-right, then bottom-left, then small horizontal/vertical nudges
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
        assert!(
            !rects_overlap(placements[0].1, placements[1].1),
            "adjacent badges should de-overlap: {:?} vs {:?}",
            placements[0].1,
            placements[1].1
        );

        let mut canvas = HudCanvas::new(0, 0, 640, 360);
        let input = OverlayRenderInput {
            dry_run: true,
            show_badges: true,
            max_badges: 80,
            badge_scale: 2,
            window_bounds: Some(Rect { x: 50, y: 50, w: 500, h: 280 }),
            window_label: Some("VS Code — event-horizon".into()),
            badges,
            highlight: Some(TargetHighlight {
                kind: HighlightKind::DryRun,
                bounds: Some(Rect { x: 100, y: 100, w: 60, h: 30 }),
                point: Some((130, 115)),
                label: "press #1 'Explorer'".into(),
            }),
            dirty_tiles: None,
            abort_banner: None,
            voice_banner: None,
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
        assert!(nonzero > 500, "expected rendered HUD pixels, got {nonzero}");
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
        // Mark tile (row=4, col=8) in a 320x180 canvas (each tile is 20x20)
        mask.set_dirty(4 * DirtyTileMask::GRID_W + 8);
        let mut canvas = HudCanvas::new(0, 0, 320, 180);
        let input = OverlayRenderInput {
            dry_run: true,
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
        };
        canvas.render_scene(&input);

        // Inside marked tile (x=170, y=90) -> non-zero alpha
        let inside_idx = (90 * 320 + 170) * 4;
        assert!(canvas.bgra[inside_idx + 3] > 0);
        // Far away clean tile (x=10, y=150) -> transparent alpha == 0
        let clean_idx = (150 * 320 + 10) * 4;
        assert_eq!(canvas.bgra[clean_idx + 3], 0);
    }
}
