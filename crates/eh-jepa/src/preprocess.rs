//! Fast BGRA8 -> SIAN CHW RGB preprocessing and 16x9 DirtyTileMask conversion.

use eh_core::{DirtyTileMask, Rect};

/// Convert a top-down BGRA8 desktop/window framebuffer into normalized `[0.0, 1.0]` RGB CHW
/// tensor `[3, dst_h, dst_w]` for SIAN (`512x288` by default).
///
/// Uses precomputed x-axis mapping with zero per-pixel integer division (~0.3 ms on CPU).
pub fn bgra_to_sian_chw(
    bgra: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: usize,
    dst_h: usize,
    out_chw: &mut [f32],
) {
    let plane = dst_w * dst_h;
    debug_assert_eq!(out_chw.len(), 3 * plane);

    let sw = src_w as usize;
    let sh = src_h as usize;
    if sw == 0 || sh == 0 || bgra.len() < sw * sh * 4 {
        out_chw.fill(0.0);
        return;
    }

    const INV_255: f32 = 1.0 / 255.0;

    // Fast path when capture already matches target dimensions
    if sw == dst_w && sh == dst_h {
        let (r_plane, rest) = out_chw.split_at_mut(plane);
        let (g_plane, b_plane) = rest.split_at_mut(plane);
        for (i, px) in bgra[..plane * 4].chunks_exact(4).enumerate() {
            b_plane[i] = px[0] as f32 * INV_255;
            g_plane[i] = px[1] as f32 * INV_255;
            r_plane[i] = px[2] as f32 * INV_255;
        }
        return;
    }

    // Center-aligned nearest sampling preserves crisp 1px UI borders & text glyphs without blur
    let mut x_byte_off = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx = (((dx as u64 * sw as u64) + (sw as u64 / 2)) / dst_w as u64)
            .min((sw - 1) as u64) as usize;
        x_byte_off.push(sx * 4);
    }

    let (r_plane, rest) = out_chw.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for dy in 0..dst_h {
        let sy = (((dy as u64 * sh as u64) + (sh as u64 / 2)) / dst_h as u64)
            .min((sh - 1) as u64) as usize;
        let src_row = &bgra[sy * sw * 4..(sy + 1) * sw * 4];
        let dst_off = dy * dst_w;
        for dx in 0..dst_w {
            let off = x_byte_off[dx];
            b_plane[dst_off + dx] = src_row[off] as f32 * INV_255;
            g_plane[dst_off + dx] = src_row[off + 1] as f32 * INV_255;
            r_plane[dst_off + dx] = src_row[off + 2] as f32 * INV_255;
        }
    }
}

/// Convert `eh-os` 16x9 perceptual `DirtyTileMask` (`[u64; 3]`) directly into SIAN's
/// 144-element Stage-A boolean mask (1:1 aligned).
pub fn dirty_mask_to_bools(mask: DirtyTileMask) -> [bool; DirtyTileMask::TOTAL_TILES] {
    let mut out = [false; DirtyTileMask::TOTAL_TILES];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = mask.is_dirty(i);
    }
    out
}

/// Extract a native-resolution foveated ROI crop (`[3, roi_size, roi_size]`) around `focus_rect`
/// inside `frame_bounds`, returning `(pixels_chw, [x0, y0, x1, y1])` in normalized `[0, 1]` coords.
pub fn extract_roi_chw(
    bgra: &[u8],
    src_w: u32,
    src_h: u32,
    frame_bounds: Rect,
    focus_rect: Rect,
    roi_size: usize,
) -> Option<(Vec<f32>, [f32; 4])> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    if sw == 0 || sh == 0 || roi_size == 0 || bgra.len() < sw * sh * 4 {
        return None;
    }

    let cx = focus_rect.x + focus_rect.w / 2 - frame_bounds.x;
    let cy = focus_rect.y + focus_rect.h / 2 - frame_bounds.y;
    let half = (roi_size as i32 / 2).max(focus_rect.w.max(focus_rect.h) / 2);

    let x0 = (cx - half).clamp(0, sw as i32 - 1) as usize;
    let y0 = (cy - half).clamp(0, sh as i32 - 1) as usize;
    let x1 = (cx + half).clamp((x0 + 1) as i32, sw as i32) as usize;
    let y1 = (cy + half).clamp((y0 + 1) as i32, sh as i32) as usize;
    let crop_w = x1.saturating_sub(x0);
    let crop_h = y1.saturating_sub(y0);
    if crop_w == 0 || crop_h == 0 {
        return None;
    }

    const INV_255: f32 = 1.0 / 255.0;
    let plane = roi_size * roi_size;
    let mut out = vec![0.0f32; 3 * plane];
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for dy in 0..roi_size {
        let sy = y0 + ((dy * crop_h) / roi_size).min(crop_h - 1);
        let row_off = sy * sw * 4;
        let dst_off = dy * roi_size;
        for dx in 0..roi_size {
            let sx = x0 + ((dx * crop_w) / roi_size).min(crop_w - 1);
            let off = row_off + sx * 4;
            b_plane[dst_off + dx] = bgra[off] as f32 * INV_255;
            g_plane[dst_off + dx] = bgra[off + 1] as f32 * INV_255;
            r_plane[dst_off + dx] = bgra[off + 2] as f32 * INV_255;
        }
    }

    let box_norm = [
        x0 as f32 / sw as f32,
        y0 as f32 / sh as f32,
        x1 as f32 / sw as f32,
        y1 as f32 / sh as f32,
    ];
    Some((out, box_norm))
}
