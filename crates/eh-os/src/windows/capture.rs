//! Fast Windows screen/window capture with direct 16x9 tiled perceptual frame-delta hashing.

use std::ffi::c_void;
use std::mem::size_of;
use std::time::Instant;

use eh_core::Rect;
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
    SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CAPTUREBLT, DIB_RGB_COLORS, ROP_CODE,
    SRCCOPY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetSystemMetrics, GetWindowRect, SM_CXSCREEN, SM_CYSCREEN,
};

use crate::frame_diff::TiledFrameSignature;
use crate::{CaptureResult, CaptureTarget, CapturedFrame, OsError};

pub struct CaptureState {
    last_sig: Option<TiledFrameSignature>,
}

impl CaptureState {
    pub fn new() -> Self {
        Self { last_sig: None }
    }

    pub fn capture(
        &mut self,
        target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError> {
        let t0 = Instant::now();
        let bounds = match target {
            CaptureTarget::PrimaryScreen => unsafe {
                Rect {
                    x: 0,
                    y: 0,
                    w: GetSystemMetrics(SM_CXSCREEN).max(1),
                    h: GetSystemMetrics(SM_CYSCREEN).max(1),
                }
            },
            CaptureTarget::ActiveWindow => unsafe {
                let hwnd = GetForegroundWindow();
                if hwnd.0.is_null() {
                    return Err(OsError::NoActiveWindow);
                }
                let mut r = RECT::default();
                GetWindowRect(hwnd, &mut r)
                    .map_err(|e| OsError::Platform(format!("GetWindowRect failed: {e}")))?;
                Rect {
                    x: r.left,
                    y: r.top,
                    w: (r.right - r.left).max(1),
                    h: (r.bottom - r.top).max(1),
                }
            },
        };

        let width = bounds.w as u32;
        let height = bounds.h as u32;
        let bgra = capture_rect_bgra(bounds)?;

        let sig = TiledFrameSignature::from_bgra(&bgra, width, height);
        let dirty_mask = sig.diff(self.last_sig.as_ref(), bounds);
        let frame_hash = sig.frame_hash;
        self.last_sig = Some(sig);

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        if since_hash == Some(frame_hash) && dirty_mask.dirty_count == 0 {
            return Ok(CaptureResult::Unchanged {
                width,
                height,
                frame_hash,
                elapsed_ms,
            });
        }

        Ok(CaptureResult::Changed(CapturedFrame {
            width,
            height,
            bounds,
            frame_hash,
            dirty_mask,
            bgra,
            elapsed_ms,
        }))
    }
}

fn capture_rect_bgra(bounds: Rect) -> Result<Vec<u8>, OsError> {
    let w = bounds.w;
    let h = bounds.h;
    if w <= 0 || h <= 0 {
        return Err(OsError::Platform("invalid capture dimensions".into()));
    }

    unsafe {
        let screen_dc = GetDC(HWND(std::ptr::null_mut()));
        if screen_dc.is_invalid() {
            return Err(OsError::Platform("GetDC(desktop) failed".into()));
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_invalid() {
            ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);
            return Err(OsError::Platform("CreateCompatibleDC failed".into()));
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_ptr: *mut c_void = std::ptr::null_mut();
        let hbitmap = CreateDIBSection(screen_dc, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
            .map_err(|e| {
                let _ = DeleteDC(mem_dc);
                ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);
                OsError::Platform(format!("CreateDIBSection failed: {e}"))
            })?;

        let old_obj = SelectObject(mem_dc, hbitmap);
        let blt_res = BitBlt(
            mem_dc,
            0,
            0,
            w,
            h,
            screen_dc,
            bounds.x,
            bounds.y,
            ROP_CODE(SRCCOPY.0 | CAPTUREBLT.0),
        );

        let byte_len = (w as usize) * (h as usize) * 4;
        let out = match blt_res {
            Ok(()) if !bits_ptr.is_null() => {
                let slice = std::slice::from_raw_parts(bits_ptr as *const u8, byte_len);
                Ok(slice.to_vec())
            }
            Ok(()) => Err(OsError::Platform("CreateDIBSection returned null pixel buffer".into())),
            Err(e) => Err(OsError::Platform(format!(
                "BitBlt capture failed (desktop may be locked or non-interactive): {e}"
            ))),
        };

        SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(hbitmap);
        let _ = DeleteDC(mem_dc);
        ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);

        out
    }
}
