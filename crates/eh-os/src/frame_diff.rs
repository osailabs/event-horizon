//! Fast 16x9 tiled perceptual frame-delta hashing (`[u64; 3]` dirty bitmask, matching SIAN 1:1).

use eh_core::{DirtyTileMask, Rect};

/// Per-tile 16x9 luma signature (mean luma + horizontal/vertical gradient signature per tile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledFrameSignature {
    pub width: u32,
    pub height: u32,
    /// Compact 64-bit hash per tile across the 16x9 grid (144 entries).
    pub tile_hashes: [u64; DirtyTileMask::TOTAL_TILES],
    /// Mean luma [0..255] per tile for noise-tolerant threshold diffing.
    pub tile_luma: [u8; DirtyTileMask::TOTAL_TILES],
    /// Whole-frame 64-bit FNV-1a summary hash.
    pub frame_hash: u64,
}

impl TiledFrameSignature {
    /// Compute a 16x9 tiled signature directly over raw BGRA8 pixels without copying or encoding.
    pub fn from_bgra(bgra: &[u8], width: u32, height: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        let mut tile_hashes = [0u64; DirtyTileMask::TOTAL_TILES];
        let mut tile_luma = [0u8; DirtyTileMask::TOTAL_TILES];

        if w == 0 || h == 0 || bgra.len() < w * h * 4 {
            return Self {
                width,
                height,
                tile_hashes,
                tile_luma,
                frame_hash: 0,
            };
        }

        let gw = DirtyTileMask::GRID_W;
        let gh = DirtyTileMask::GRID_H;
        // Stride-sample inside each tile (up to 8x8 samples/tile -> 9,216 pixels total => <0.2 ms!)
        for tr in 0..gh {
            let y0 = (tr * h) / gh;
            let y1 = (((tr + 1) * h) / gh).max(y0 + 1).min(h);
            let sy = ((y1 - y0) / 8).max(1);

            for tc in 0..gw {
                let x0 = (tc * w) / gw;
                let x1 = (((tc + 1) * w) / gw).max(x0 + 1).min(w);
                let sx = ((x1 - x0) / 8).max(1);

                let mut hash: u64 = 0xcbf29ce484222325;
                let mut sum_luma: u64 = 0;
                let mut count: u64 = 0;

                let mut y = y0;
                while y < y1 {
                    let row_off = y * w * 4;
                    let mut x = x0;
                    while x < x1 {
                        let p = row_off + x * 4;
                        let b = bgra[p] as u64;
                        let g = bgra[p + 1] as u64;
                        let r = bgra[p + 2] as u64;
                        // Fast integer Rec.601 luma
                        let luma = (77 * r + 150 * g + 29 * b) >> 8;
                        // Quantize slightly (>> 2) to ignore 1-2 LSB subpixel / compositor dither
                        let q = luma >> 2;
                        hash ^= q;
                        hash = hash.wrapping_mul(0x100000001b3);
                        sum_luma += luma;
                        count += 1;
                        x += sx;
                    }
                    y += sy;
                }

                let idx = tr * gw + tc;
                tile_hashes[idx] = hash;
                tile_luma[idx] = if count > 0 {
                    (sum_luma / count).min(255) as u8
                } else {
                    0
                };
            }
        }

        let mut frame_hash: u64 = 0xcbf29ce484222325;
        for &th in &tile_hashes {
            frame_hash ^= th;
            frame_hash = frame_hash.wrapping_mul(0x100000001b3);
        }

        Self {
            width,
            height,
            tile_hashes,
            tile_luma,
            frame_hash,
        }
    }

    /// Compute exact `[u64; 3]` 144-bit dirty-tile bitmask and dirty bounding box vs `prev`.
    pub fn diff(&self, prev: Option<&Self>, frame_bounds: Rect) -> DirtyTileMask {
        let Some(prev) = prev else {
            return DirtyTileMask::all_dirty(frame_bounds);
        };
        if prev.width != self.width || prev.height != self.height {
            return DirtyTileMask::all_dirty(frame_bounds);
        }

        let gw = DirtyTileMask::GRID_W;
        let gh = DirtyTileMask::GRID_H;
        let mut mask = DirtyTileMask {
            bits: [0; 3],
            dirty_count: 0,
            total_tiles: DirtyTileMask::TOTAL_TILES as u32,
            dirty_bounds: None,
        };

        let mut min_c = gw;
        let mut max_c = 0usize;
        let mut min_r = gh;
        let mut max_r = 0usize;

        for idx in 0..DirtyTileMask::TOTAL_TILES {
            let luma_delta = (self.tile_luma[idx] as i32 - prev.tile_luma[idx] as i32).abs();
            if self.tile_hashes[idx] != prev.tile_hashes[idx] || luma_delta >= 3 {
                mask.set_dirty(idx);
                let r = idx / gw;
                let c = idx % gw;
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
            }
        }

        if mask.dirty_count > 0 && frame_bounds.is_valid() {
            let x0 = frame_bounds.x + (min_c as i32 * frame_bounds.w) / (gw as i32);
            let y0 = frame_bounds.y + (min_r as i32 * frame_bounds.h) / (gh as i32);
            let x1 = frame_bounds.x + ((max_c as i32 + 1) * frame_bounds.w) / (gw as i32);
            let y1 = frame_bounds.y + ((max_r as i32 + 1) * frame_bounds.h) / (gh as i32);
            mask.dirty_bounds = Some(Rect {
                x: x0,
                y: y0,
                w: (x1 - x0).max(1),
                h: (y1 - y0).max(1),
            });
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_mask_detects_single_localized_tile_change() {
        let w = 512u32;
        let h = 288u32;
        let frame_a = vec![40u8; (w * h * 4) as usize];
        let mut frame_b = frame_a.clone();

        // Mutate strictly inside macro-tile (row=2, col=5) -> pixels x=[160..192), y=[64..96)
        for y in 64..96usize {
            for x in 160..192usize {
                let p = (y * w as usize + x) * 4;
                frame_b[p] = 220;
                frame_b[p + 1] = 220;
                frame_b[p + 2] = 220;
            }
        }

        let bounds = Rect {
            x: 0,
            y: 0,
            w: w as i32,
            h: h as i32,
        };
        let sig_a = TiledFrameSignature::from_bgra(&frame_a, w, h);
        let sig_b = TiledFrameSignature::from_bgra(&frame_b, w, h);

        let same = sig_a.diff(Some(&sig_a), bounds);
        assert_eq!(same.dirty_count, 0);

        let diff = sig_b.diff(Some(&sig_a), bounds);
        assert_eq!(diff.dirty_count, 1);
        assert!(diff.is_dirty(2 * 16 + 5));
        assert!(!diff.is_dirty(0));
        assert_eq!(
            diff.dirty_bounds,
            Some(Rect {
                x: 160,
                y: 64,
                w: 32,
                h: 32
            })
        );
    }
}
