//! Vision fallback image preparation: privacy redaction, downscaling, Clean vs `#N` Set-of-Mark
//! overlay rendering, PNG encoding, and image->desktop coordinate mapping.

use base64::Engine as _;
use eh_core::{Rect, UiSnapshot};
use eh_os::CapturedFrame;

/// Controls whether screenshots sent to Ternary Bonsai 2.5 27B vision are clean or `#N`-annotated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionImageStyle {
    Clean,
    SetOfMark,
}

impl VisionImageStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            VisionImageStyle::Clean => "clean",
            VisionImageStyle::SetOfMark => "som",
        }
    }
}

/// Downscaled, privacy-redacted PNG image ready for OpenAI-compatible `image_url` payloads.
#[derive(Debug, Clone)]
pub struct PreparedVisionImage {
    pub style: VisionImageStyle,
    pub data_uri: String,
    pub png_bytes: usize,
    pub orig_bounds: Rect,
    pub orig_w: u32,
    pub orig_h: u32,
    pub encoded_w: u32,
    pub encoded_h: u32,
    pub redacted_regions: usize,
    pub som_badges_drawn: usize,
}

impl PreparedVisionImage {
    /// Map an `(ix, iy)` coordinate predicted in the encoded screenshot pixel space back to
    /// signed physical desktop coordinates `(desktop_x, desktop_y)`.
    pub fn map_image_point_to_desktop(&self, ix: i32, iy: i32) -> (i32, i32) {
        let ew = self.encoded_w.max(1) as f64;
        let eh = self.encoded_h.max(1) as f64;
        let clamped_x = (ix as f64).clamp(0.0, ew);
        let clamped_y = (iy as f64).clamp(0.0, eh);

        let bw = if self.orig_bounds.w > 0 {
            self.orig_bounds.w as f64
        } else {
            self.orig_w.max(1) as f64
        };
        let bh = if self.orig_bounds.h > 0 {
            self.orig_bounds.h as f64
        } else {
            self.orig_h.max(1) as f64
        };

        let dx = self.orig_bounds.x as f64 + (clamped_x / ew) * bw;
        let dy = self.orig_bounds.y as f64 + (clamped_y / eh) * bh;
        (dx.round() as i32, dy.round() as i32)
    }

    /// Map a Qwen/Bonsai native normalized `0..1000` coordinate `(nx, ny)` back to signed
    /// physical desktop coordinates `(desktop_x, desktop_y)`.
    pub fn map_normalized_1000_to_desktop(&self, nx: i32, ny: i32) -> (i32, i32) {
        let clamped_x = (nx as f64).clamp(0.0, 1000.0);
        let clamped_y = (ny as f64).clamp(0.0, 1000.0);
        let bw = if self.orig_bounds.w > 0 {
            self.orig_bounds.w as f64
        } else {
            self.orig_w.max(1) as f64
        };
        let bh = if self.orig_bounds.h > 0 {
            self.orig_bounds.h as f64
        } else {
            self.orig_h.max(1) as f64
        };
        let dx = self.orig_bounds.x as f64 + (clamped_x / 1000.0) * bw;
        let dy = self.orig_bounds.y as f64 + (clamped_y / 1000.0) * bh;
        (dx.round() as i32, dy.round() as i32)
    }
}

/// Prepare a captured BGRA8 desktop/window frame for Tier 2 vision inference:
/// 1. Aspect-preserving downscale to `max_dim` (default 1280px -> <= 1024 vision tokens at 32x32 patches).
/// 2. Always redact every `sensitive: true` element region with opaque charcoal before encoding.
/// 3. In `SetOfMark` mode, render `#1..#N` pills (or a subtle coordinate grid if DOM is empty/opaque).
/// 4. Compress to standard RGB8 PNG and Base64 encode as `data:image/png;base64,...`.
pub fn prepare_vision_image(
    frame: &CapturedFrame,
    snap: Option<&UiSnapshot>,
    style: VisionImageStyle,
    max_dim: u32,
) -> Result<PreparedVisionImage, String> {
    if frame.width == 0 || frame.height == 0 {
        return Err("empty captured frame dimensions".into());
    }
    let expected_len = (frame.width as usize)
        .saturating_mul(frame.height as usize)
        .saturating_mul(4);
    if frame.bgra.len() < expected_len {
        return Err(format!(
            "captured frame buffer truncated: {} < {}",
            frame.bgra.len(),
            expected_len
        ));
    }

    let max_d = max_dim.max(256);
    let (dst_w, dst_h) = if frame.width > max_d || frame.height > max_d {
        let scale = (max_d as f64 / frame.width as f64).min(max_d as f64 / frame.height as f64);
        (
            ((frame.width as f64 * scale).round() as u32).max(1),
            ((frame.height as f64 * scale).round() as u32).max(1),
        )
    } else {
        (frame.width, frame.height)
    };

    let mut rgb = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;

    // Fast box/area downscale from BGRA8 -> RGB8 (keeps small game tiles & UI text crisp at 896px)
    if src_w > dst_w as usize || src_h > dst_h as usize {
        for y in 0..dst_h as usize {
            let sy0 = (y * src_h) / dst_h as usize;
            let sy1 = (((y + 1) * src_h) / dst_h as usize).max(sy0 + 1).min(src_h);
            let sy_mid = (sy0 + sy1 - 1) / 2;
            let row0 = sy0 * src_w * 4;
            let row1 = sy_mid * src_w * 4;
            for x in 0..dst_w as usize {
                let sx0 = (x * src_w) / dst_w as usize;
                let sx1 = (((x + 1) * src_w) / dst_w as usize).max(sx0 + 1).min(src_w);
                let sx_mid = (sx0 + sx1 - 1) / 2;
                let i00 = row0 + sx0 * 4;
                let i01 = row0 + sx_mid * 4;
                let i10 = row1 + sx0 * 4;
                let i11 = row1 + sx_mid * 4;
                let di = (y * dst_w as usize + x) * 3;
                rgb[di] = ((frame.bgra[i00 + 2] as u16
                    + frame.bgra[i01 + 2] as u16
                    + frame.bgra[i10 + 2] as u16
                    + frame.bgra[i11 + 2] as u16
                    + 2)
                    >> 2) as u8;
                rgb[di + 1] = ((frame.bgra[i00 + 1] as u16
                    + frame.bgra[i01 + 1] as u16
                    + frame.bgra[i10 + 1] as u16
                    + frame.bgra[i11 + 1] as u16
                    + 2)
                    >> 2) as u8;
                rgb[di + 2] = ((frame.bgra[i00] as u16
                    + frame.bgra[i01] as u16
                    + frame.bgra[i10] as u16
                    + frame.bgra[i11] as u16
                    + 2)
                    >> 2) as u8;
            }
        }
    } else {
        for y in 0..dst_h as usize {
            let row = y * src_w * 4;
            for x in 0..dst_w as usize {
                let si = row + x * 4;
                let di = (y * dst_w as usize + x) * 3;
                rgb[di] = frame.bgra[si + 2]; // R
                rgb[di + 1] = frame.bgra[si + 1]; // G
                rgb[di + 2] = frame.bgra[si]; // B
            }
        }
    }

    let bounds = if frame.bounds.is_valid() {
        frame.bounds
    } else {
        Rect {
            x: 0,
            y: 0,
            w: frame.width as i32,
            h: frame.height as i32,
        }
    };

    let map_rect = |r: Rect| -> Option<(i32, i32, i32, i32)> {
        if !r.is_valid() || bounds.w <= 0 || bounds.h <= 0 {
            return None;
        }
        let sx = dst_w as f64 / bounds.w as f64;
        let sy = dst_h as f64 / bounds.h as f64;
        let x0 = ((r.x - bounds.x) as f64 * sx).floor() as i32;
        let y0 = ((r.y - bounds.y) as f64 * sy).floor() as i32;
        let x1 = ((r.x + r.w - bounds.x) as f64 * sx).ceil() as i32;
        let y1 = ((r.y + r.h - bounds.y) as f64 * sy).ceil() as i32;
        if x1 <= 0 || y1 <= 0 || x0 >= dst_w as i32 || y0 >= dst_h as i32 {
            return None;
        }
        Some((
            x0.clamp(0, dst_w as i32 - 1),
            y0.clamp(0, dst_h as i32 - 1),
            x1.clamp(1, dst_w as i32),
            y1.clamp(1, dst_h as i32),
        ))
    };

    // 1. Always redact `sensitive: true` fields before encoding or drawing anything else
    let mut redacted_regions = 0usize;
    if let Some(s) = snap {
        for el in &s.elements {
            if el.sensitive {
                if let Some((x0, y0, x1, y1)) = map_rect(el.bounds) {
                    fill_rect(&mut rgb, dst_w, dst_h, x0, y0, x1, y1, [10, 10, 14]);
                    stroke_rect(&mut rgb, dst_w, dst_h, x0, y0, x1, y1, [200, 48, 70]);
                    redacted_regions += 1;
                }
            }
        }
    }

    // 2. Optional Set-of-Mark (`#N` badges + opaque-UI coordinate crosshair grid)
    let mut som_badges_drawn = 0usize;
    if style == VisionImageStyle::SetOfMark {
        if let Some(s) = snap {
            for el in s.elements.iter().filter(|e| !e.sensitive).take(60) {
                if let Some((x0, y0, x1, y1)) = map_rect(el.bounds) {
                    let accent = if el.focused {
                        [34, 211, 153]
                    } else {
                        [34, 211, 238]
                    };
                    stroke_rect(&mut rgb, dst_w, dst_h, x0, y0, x1, y1, accent);
                    let tag = format!("#{}", el.id);
                    let pill_w = (tag.len() as i32) * 6 + 6;
                    let pill_h = 11;
                    let px = x0.min(dst_w as i32 - pill_w - 1).max(0);
                    let py = y0.min(dst_h as i32 - pill_h - 1).max(0);
                    fill_rect(&mut rgb, dst_w, dst_h, px, py, px + pill_w, py + pill_h, [12, 18, 28]);
                    stroke_rect(&mut rgb, dst_w, dst_h, px, py, px + pill_w, py + pill_h, accent);
                    draw_text_5x7(&mut rgb, dst_w, dst_h, px + 3, py + 2, &tag, [245, 250, 255]);
                    som_badges_drawn += 1;
                }
            }
        }

        // If DOM is empty/opaque (few/no badges), draw a subtle 4x3 coordinate reference grid
        if som_badges_drawn < 3 {
            let cols = 4;
            let rows = 3;
            for c in 1..cols {
                let gx = (dst_w as i32 * c) / cols;
                draw_dashed_v(&mut rgb, dst_w, dst_h, gx, [250, 190, 50]);
                let lbl = format!("X{gx}");
                fill_rect(&mut rgb, dst_w, dst_h, gx + 2, 2, gx + 34, 13, [15, 18, 24]);
                draw_text_5x7(&mut rgb, dst_w, dst_h, gx + 4, 4, &lbl, [250, 210, 80]);
            }
            for r in 1..rows {
                let gy = (dst_h as i32 * r) / rows;
                draw_dashed_h(&mut rgb, dst_w, dst_h, gy, [250, 190, 50]);
                let lbl = format!("Y{gy}");
                fill_rect(&mut rgb, dst_w, dst_h, 2, gy + 2, 34, gy + 13, [15, 18, 24]);
                draw_text_5x7(&mut rgb, dst_w, dst_h, 4, gy + 4, &lbl, [250, 210, 80]);
            }
        }
    }

    // 3. Encode RGB8 -> PNG
    let mut png_buf = Vec::with_capacity(64 * 1024);
    {
        let mut enc = png::Encoder::new(&mut png_buf, dst_w, dst_h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc
            .write_header()
            .map_err(|e| format!("png header error: {e}"))?;
        writer
            .write_image_data(&rgb)
            .map_err(|e| format!("png write error: {e}"))?;
    }

    let png_bytes = png_buf.len();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_buf);
    let data_uri = format!("data:image/png;base64,{b64}");

    Ok(PreparedVisionImage {
        style,
        data_uri,
        png_bytes,
        orig_bounds: bounds,
        orig_w: frame.width,
        orig_h: frame.height,
        encoded_w: dst_w,
        encoded_h: dst_h,
        redacted_regions,
        som_badges_drawn,
    })
}

#[inline]
fn set_px(rgb: &mut [u8], w: u32, h: u32, x: i32, y: i32, color: [u8; 3]) {
    if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
        let i = (y as usize * w as usize + x as usize) * 3;
        rgb[i] = color[0];
        rgb[i + 1] = color[1];
        rgb[i + 2] = color[2];
    }
}

fn fill_rect(rgb: &mut [u8], w: u32, h: u32, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    let xa = x0.max(0).min(w as i32);
    let xb = x1.max(0).min(w as i32);
    let ya = y0.max(0).min(h as i32);
    let yb = y1.max(0).min(h as i32);
    for y in ya..yb {
        for x in xa..xb {
            let i = (y as usize * w as usize + x as usize) * 3;
            rgb[i] = color[0];
            rgb[i + 1] = color[1];
            rgb[i + 2] = color[2];
        }
    }
}

fn stroke_rect(rgb: &mut [u8], w: u32, h: u32, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    for x in x0..x1 {
        set_px(rgb, w, h, x, y0, color);
        set_px(rgb, w, h, x, y1 - 1, color);
    }
    for y in y0..y1 {
        set_px(rgb, w, h, x0, y, color);
        set_px(rgb, w, h, x1 - 1, y, color);
    }
}

fn draw_dashed_v(rgb: &mut [u8], w: u32, h: u32, x: i32, color: [u8; 3]) {
    for y in 0..h as i32 {
        if (y / 4) % 2 == 0 {
            set_px(rgb, w, h, x, y, color);
        }
    }
}

fn draw_dashed_h(rgb: &mut [u8], w: u32, h: u32, y: i32, color: [u8; 3]) {
    for x in 0..w as i32 {
        if (x / 4) % 2 == 0 {
            set_px(rgb, w, h, x, y, color);
        }
    }
}

fn draw_text_5x7(rgb: &mut [u8], w: u32, h: u32, x: i32, y: i32, text: &str, color: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    set_px(rgb, w, h, cx + col, y + row as i32, color);
                }
            }
        }
        cx += 6;
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eh_core::{DirtyTileMask, UiElement, WindowInfo};

    #[test]
    fn vision_image_redacts_sensitive_fields_and_maps_coords() {
        let frame = CapturedFrame {
            width: 1920,
            height: 1080,
            bounds: Rect { x: 100, y: 50, w: 1920, h: 1080 },
            frame_hash: 1,
            dirty_mask: DirtyTileMask::default(),
            bgra: vec![220u8; 1920 * 1080 * 4],
            elapsed_ms: 1.0,
        };
        let snap = UiSnapshot {
            snapshot_id: 1,
            window: WindowInfo::default(),
            elements: vec![
                UiElement {
                    id: 1,
                    role: "button".into(),
                    name: "Save".into(),
                    bounds: Rect { x: 200, y: 150, w: 120, h: 40 },
                    actions: vec!["press".into()],
                    focused: false,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 2,
                    role: "textbox".into(),
                    name: "Password".into(),
                    bounds: Rect { x: 200, y: 250, w: 240, h: 40 },
                    actions: vec![],
                    focused: false,
                    enabled: true,
                    sensitive: true,
                },
            ],
            truncated: false,
            dom_opaque: false,
            hash: "h".into(),
            elapsed_ms: 1.0,
        };

        let som = prepare_vision_image(&frame, Some(&snap), VisionImageStyle::SetOfMark, 1280).unwrap();
        assert_eq!(som.encoded_w, 1280);
        assert_eq!(som.encoded_h, 720);
        assert_eq!(som.redacted_regions, 1);
        assert_eq!(som.som_badges_drawn, 1);
        assert!(som.data_uri.starts_with("data:image/png;base64,"));

        // Center of encoded image (640, 360) -> center of desktop window (100 + 960, 50 + 540)
        assert_eq!(som.map_image_point_to_desktop(640, 360), (1060, 590));
    }
}
