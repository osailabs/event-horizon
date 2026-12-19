//! Native Win32 transparent, click-through, capture-excluded HUD layered window.
//!
//! Runs on a dedicated `eh-overlay-ui` OS thread with its own message pump so HUD repaints
//! never block Tokio IPC or the COM/UIA worker thread.

use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use eh_core::Rect;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, GetMonitorInfoW,
    MonitorFromRect, ReleaseDC, SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO,
    BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITORINFO,
    MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW,
    GetSystemMetrics, KillTimer, PostMessageW, PostQuitMessage, RegisterClassExW, SetTimer,
    SetWindowDisplayAffinity, SetWindowPos, ShowWindow, TranslateMessage, UpdateLayeredWindow,
    HTTRANSPARENT, HWND_TOPMOST, MSG, SM_CXSCREEN, SM_CYSCREEN, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE,
    WM_APP, WM_DESTROY, WM_NCHITTEST, WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::canvas::HudCanvas;
use crate::{OverlaySharedState, OverlaySink};

const WM_APP_REFRESH: u32 = WM_APP + 1;
const WM_APP_SHUTDOWN: u32 = WM_APP + 2;
const TIMER_EXPIRE_ID: usize = 1;

struct CachedDib {
    width: i32,
    height: i32,
    mem_dc: HDC,
    hbitmap: HBITMAP,
    old_obj: HGDIOBJ,
    bits_ptr: *mut u8,
}

impl CachedDib {
    unsafe fn create(width: i32, height: i32) -> Result<Self, String> {
        let screen_dc = GetDC(HWND(std::ptr::null_mut()));
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_invalid() {
            if !screen_dc.is_invalid() {
                ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);
            }
            return Err("CreateCompatibleDC failed".into());
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down DIB matching HudCanvas row order
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_raw: *mut c_void = std::ptr::null_mut();
        let hbitmap = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits_raw, None, 0)
            .map_err(|e| {
                let _ = DeleteDC(mem_dc);
                if !screen_dc.is_invalid() {
                    ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);
                }
                format!("CreateDIBSection failed: {e}")
            })?;

        if !screen_dc.is_invalid() {
            ReleaseDC(HWND(std::ptr::null_mut()), screen_dc);
        }

        if bits_raw.is_null() {
            let _ = DeleteObject(hbitmap);
            let _ = DeleteDC(mem_dc);
            return Err("CreateDIBSection returned null bits".into());
        }

        let old_obj = SelectObject(mem_dc, hbitmap);
        Ok(Self {
            width,
            height,
            mem_dc,
            hbitmap,
            old_obj,
            bits_ptr: bits_raw as *mut u8,
        })
    }
}

impl Drop for CachedDib {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.mem_dc, self.old_obj);
            let _ = DeleteObject(self.hbitmap);
            let _ = DeleteDC(self.mem_dc);
        }
    }
}

struct ThreadRenderer {
    shared: Arc<Mutex<OverlaySharedState>>,
    canvas: Option<HudCanvas>,
    dib: Option<CachedDib>,
}

thread_local! {
    static RENDERER: RefCell<Option<ThreadRenderer>> = const { RefCell::new(None) };
}

fn target_monitor_rect(anchor: Option<Rect>) -> Rect {
    unsafe {
        if let Some(a) = anchor {
            let wr = RECT {
                left: a.x,
                top: a.y,
                right: a.x + a.w.max(1),
                bottom: a.y + a.h.max(1),
            };
            let hmon = MonitorFromRect(&wr, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if GetMonitorInfoW(hmon, &mut mi).as_bool() {
                let r = mi.rcMonitor;
                let w = (r.right - r.left).max(1);
                let h = (r.bottom - r.top).max(1);
                return Rect {
                    x: r.left,
                    y: r.top,
                    w,
                    h,
                };
            }
        }
        Rect {
            x: 0,
            y: 0,
            w: GetSystemMetrics(SM_CXSCREEN).max(640),
            h: GetSystemMetrics(SM_CYSCREEN).max(360),
        }
    }
}

unsafe fn repaint_overlay(hwnd: HWND) {
    RENDERER.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(renderer) = guard.as_mut() else {
            return;
        };

        let (render_opt, next_expiry_ms) = {
            let mut st = match renderer.shared.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            st.prune_expired();
            let expiry = st.next_expiry_ms();
            let input = st.build_render_input();
            if input.is_none() {
                st.visible = false;
                st.drawn_badges = 0;
            }
            (input, expiry)
        };

        // Schedule or cancel auto-expire timer for transient highlights / abort flashes
        let _ = KillTimer(hwnd, TIMER_EXPIRE_ID);
        if let Some(ms) = next_expiry_ms {
            let _ = SetTimer(hwnd, TIMER_EXPIRE_ID, ms.clamp(40, 60_000) as u32, None);
        }

        let Some(input) = render_opt else {
            let _ = ShowWindow(hwnd, SW_HIDE);
            // Release backing DIB when hidden so idle memory usage is 0 MB
            renderer.dib = None;
            renderer.canvas = None;
            return;
        };

        // Pick monitor containing active highlight, window, or first badge
        let anchor = input
            .highlight
            .as_ref()
            .and_then(|h| h.bounds)
            .or(input.window_bounds)
            .or_else(|| input.badges.first().map(|b| b.bounds));
        let mon = target_monitor_rect(anchor);

        // Reuse or allocate canvas & DIB matching this monitor's physical dimensions
        let need_alloc = renderer
            .canvas
            .as_ref()
            .map(|c| c.width != mon.w || c.height != mon.h || c.origin_x != mon.x || c.origin_y != mon.y)
            .unwrap_or(true);

        if need_alloc {
            renderer.canvas = Some(HudCanvas::new(mon.x, mon.y, mon.w, mon.h));
        }

        let need_dib = renderer
            .dib
            .as_ref()
            .map(|d| d.width != mon.w || d.height != mon.h)
            .unwrap_or(true);

        if need_dib {
            match CachedDib::create(mon.w, mon.h) {
                Ok(d) => renderer.dib = Some(d),
                Err(e) => {
                    tracing::warn!(error = %e, "HUD overlay DIB allocation failed");
                    return;
                }
            }
        }

        let canvas = renderer.canvas.as_mut().unwrap();
        let drawn = canvas.render_scene(&input);

        let dib = renderer.dib.as_ref().unwrap();
        let byte_len = (mon.w as usize) * (mon.h as usize) * 4;
        std::ptr::copy_nonoverlapping(canvas.bgra.as_ptr(), dib.bits_ptr, byte_len);

        let pt_dst = POINT { x: mon.x, y: mon.y };
        let size = SIZE {
            cx: mon.w,
            cy: mon.h,
        };
        let pt_src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };

        let res = UpdateLayeredWindow(
            hwnd,
            None,
            Some(&pt_dst),
            Some(&size),
            dib.mem_dc,
            Some(&pt_src),
            COLORREF(0),
            Some(&blend),
            ULW_ALPHA,
        );

        if res.is_ok() {
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
            );
            if let Ok(mut st) = renderer.shared.lock() {
                st.visible = true;
                st.drawn_badges = drawn;
            }
        } else {
            tracing::debug!("UpdateLayeredWindow skipped (desktop may be locked or non-interactive)");
        }
    });
}

unsafe extern "system" fn overlay_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_APP_REFRESH | WM_TIMER => {
            repaint_overlay(hwnd);
            LRESULT(0)
        }
        WM_APP_SHUTDOWN => {
            let _ = KillTimer(hwnd, TIMER_EXPIRE_ID);
            let _ = DestroyWindow(hwnd);
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

/// Live Windows click-through HUD overlay handle backed by a dedicated OS UI thread.
pub struct Win32HudOverlay {
    hwnd_raw: usize,
    shared: Arc<Mutex<OverlaySharedState>>,
    thread: Option<thread::JoinHandle<()>>,
}

// `HWND` is only ever messaged thread-safely via `PostMessageW`.
unsafe impl Send for Win32HudOverlay {}

impl Win32HudOverlay {
    pub fn spawn(config: eh_core::OverlayConfig) -> Result<Self, String> {
        let shared = Arc::new(Mutex::new(OverlaySharedState::new(config, "win32_layered")));
        let shared_for_thread = Arc::clone(&shared);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(usize, bool), String>>(1);

        let handle = thread::Builder::new()
            .name("eh-overlay-ui".into())
            .spawn(move || unsafe {
                let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

                let hinstance: HINSTANCE = GetModuleHandleW(None)
                    .map(|m| m.into())
                    .unwrap_or_default();

                let class_name: Vec<u16> = "EventHorizonHudOverlay\0".encode_utf16().collect();
                let wc = WNDCLASSEXW {
                    cbSize: size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(overlay_wndproc),
                    hInstance: hinstance,
                    lpszClassName: PCWSTR(class_name.as_ptr()),
                    ..Default::default()
                };
                // RegisterClassExW returns 0 if already registered in this process, which is fine
                let _ = RegisterClassExW(&wc);

                let ex_style = WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE;

                let title: Vec<u16> = "Event Horizon HUD\0".encode_utf16().collect();
                let hwnd = match CreateWindowExW(
                    ex_style,
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(title.as_ptr()),
                    WS_POPUP,
                    0,
                    0,
                    1,
                    1,
                    None,
                    None,
                    hinstance,
                    None,
                ) {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = init_tx.send(Err(format!("CreateWindowExW failed: {e}")));
                        return;
                    }
                };

                // Exclude HUD from BitBlt / DXGI capture so Event Horizon & SIAN never see their own overlay!
                let excluded = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE).is_ok();
                if let Ok(mut st) = shared_for_thread.lock() {
                    st.excluded_from_capture = excluded;
                }

                RENDERER.with(|cell| {
                    *cell.borrow_mut() = Some(ThreadRenderer {
                        shared: Arc::clone(&shared_for_thread),
                        canvas: None,
                        dib: None,
                    });
                });

                let _ = init_tx.send(Ok((hwnd.0 as usize, excluded)));

                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                RENDERER.with(|cell| {
                    *cell.borrow_mut() = None;
                });
            })
            .map_err(|e| format!("failed spawning eh-overlay-ui thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok((hwnd_raw, excluded))) => {
                tracing::info!(
                    excluded_from_capture = excluded,
                    "Win32 click-through HUD overlay initialized on dedicated UI thread"
                );
                Ok(Self {
                    hwnd_raw,
                    shared,
                    thread: Some(handle),
                })
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err("eh-overlay-ui thread exited before window creation".into()),
        }
    }

    fn post_refresh(&self) {
        unsafe {
            let hwnd = HWND(self.hwnd_raw as *mut c_void);
            let _ = PostMessageW(hwnd, WM_APP_REFRESH, WPARAM(0), LPARAM(0));
        }
    }
}

impl Drop for Win32HudOverlay {
    fn drop(&mut self) {
        unsafe {
            let hwnd = HWND(self.hwnd_raw as *mut c_void);
            let _ = PostMessageW(hwnd, WM_APP_SHUTDOWN, WPARAM(0), LPARAM(0));
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl OverlaySink for Win32HudOverlay {
    fn shared(&self) -> &Arc<Mutex<OverlaySharedState>> {
        &self.shared
    }

    fn notify_changed(&self) {
        self.post_refresh();
    }
}
