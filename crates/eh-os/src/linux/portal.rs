//! Native Wayland `xdg-desktop-portal` RemoteDesktop + ScreenCast + Screenshot client.
//!
//! Uses pure-Rust `zbus::blocking` on the desktop session D-Bus:
//! - Combines `org.freedesktop.portal.RemoteDesktop` + `org.freedesktop.portal.ScreenCast` in a
//!   single session with a persisted `restore_token` (`~/.config/event-horizon/portal-restore-token`)
//!   so users only approve GNOME/KDE desktop control once!
//! - Injects Wayland pointer, click, drag, scroll, keyboard keysym/keycode, and text natively over
//!   D-Bus (`NotifyPointerMotionAbsolute`, `NotifyPointerButton`, `NotifyKeyboardKeysym`, etc.)
//!   without needing root or `/dev/uinput` permissions!
//! - Streams live BGRA8 frames from the ScreenCast PipeWire node via `gst-launch-1.0 pipewiresrc`
//!   (if installed), with an automatic non-interactive `org.freedesktop.portal.Screenshot` fallback!

use std::collections::HashMap;
use std::io::Read;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eh_core::{MouseButton, Rect, ScrollUnit};
use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::{OwnedObjectPath, OwnedValue, Value};

use crate::linux::keys::{
    char_to_keysym, parse_linux_key, ALL_MODIFIER_EVDEV, ALL_MODIFIER_KEYSYMS, BTN_LEFT,
    BTN_MIDDLE, BTN_RIGHT,
};
use crate::OsError;

const PORTAL_BUS: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

struct LatestFrame {
    width: u32,
    height: u32,
    bgra: Vec<u8>,
}

struct PipeWireGrabber {
    latest: Arc<Mutex<Option<LatestFrame>>>,
    stop: Arc<AtomicBool>,
    child: Option<Child>,
    _thread: Option<thread::JoinHandle<()>>,
}

impl PipeWireGrabber {
    fn spawn(pw_fd: OwnedFd, node_id: u32, width: u32, height: u32) -> Option<Self> {
        let raw_fd = pw_fd.as_raw_fd();
        let caps = format!("video/x-raw,format=BGRA,width={width},height={height}");
        let mut cmd = Command::new("gst-launch-1.0");
        cmd.args([
            "-q",
            "pipewiresrc",
            "fd=3",
            &format!("path={node_id}"),
            "do-timestamp=true",
            "!",
            "videoconvert",
            "!",
            "videoscale",
            "!",
            &caps,
            "!",
            "fdsink",
            "fd=1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        // Duplicate PipeWire FD onto child fd 3 and clear CLOEXEC before exec
        unsafe {
            cmd.pre_exec(move || {
                if raw_fd != 3 {
                    if libc::dup2(raw_fd, 3) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                let flags = libc::fcntl(3, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn().ok()?;
        drop(pw_fd); // child holds its dup'd fd 3
        let mut stdout = child.stdout.take()?;

        let latest: Arc<Mutex<Option<LatestFrame>>> = Arc::new(Mutex::new(None));
        let latest_bg = Arc::clone(&latest);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let frame_bytes = (width as usize) * (height as usize) * 4;
        let handle = thread::Builder::new()
            .name("eh-pw-grabber".into())
            .spawn(move || {
                let mut buf = vec![0u8; frame_bytes];
                while !stop_bg.load(Ordering::Relaxed) {
                    if stdout.read_exact(&mut buf).is_err() {
                        break;
                    }
                    if let Ok(mut guard) = latest_bg.lock() {
                        *guard = Some(LatestFrame {
                            width,
                            height,
                            bgra: buf.clone(),
                        });
                    }
                }
            })
            .ok();

        Some(Self {
            latest,
            stop,
            child: Some(child),
            _thread: handle,
        })
    }

    fn snapshot(&self) -> Option<(u32, u32, Vec<u8>)> {
        let g = self.latest.lock().ok()?;
        let f = g.as_ref()?;
        Some((f.width, f.height, f.bgra.clone()))
    }
}

impl Drop for PipeWireGrabber {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

struct ActiveRemoteSession {
    session_handle: OwnedObjectPath,
    stream_node_id: Option<u32>,
    stream_w: u32,
    stream_h: u32,
    grabber: Option<PipeWireGrabber>,
}

pub struct PortalState {
    conn: Connection,
    session: Option<ActiveRemoteSession>,
    available_remote_desktop: bool,
    available_screencast: bool,
    available_screenshot: bool,
    failed_init_at: Option<(Instant, String)>,
}

impl PortalState {
    pub fn connect() -> Result<Self, OsError> {
        let conn = Connection::session()
            .map_err(|e| OsError::Platform(format!("D-Bus session connect failed: {e}")))?;

        let rd_ok = Proxy::new(
            &conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.RemoteDesktop",
        )
        .ok()
        .and_then(|p| p.get_property::<u32>("AvailableDeviceTypes").ok())
        .map(|bits| bits != 0)
        .unwrap_or(false);

        let sc_ok = Proxy::new(
            &conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.ScreenCast",
        )
        .ok()
        .and_then(|p| p.get_property::<u32>("version").ok())
        .is_some();

        let ss_ok = Proxy::new(
            &conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.Screenshot",
        )
        .ok()
        .and_then(|p| p.get_property::<u32>("version").ok())
        .is_some();

        Ok(Self {
            conn,
            session: None,
            available_remote_desktop: rd_ok,
            available_screencast: sc_ok,
            available_screenshot: ss_ok,
            failed_init_at: None,
        })
    }

    pub fn has_remote_desktop(&self) -> bool {
        self.available_remote_desktop
    }

    pub fn has_screencast(&self) -> bool {
        self.available_screencast
    }

    pub fn has_screenshot(&self) -> bool {
        self.available_screenshot
    }

    pub fn is_session_active(&self) -> bool {
        self.session.is_some()
    }

    /// Lazily establish a combined RemoteDesktop + ScreenCast portal session (persisting `restore_token`).
    pub fn ensure_remote_session(&mut self) -> Result<(), OsError> {
        if self.session.is_some() {
            return Ok(());
        }
        if !self.available_remote_desktop {
            return Err(OsError::Platform(
                "org.freedesktop.portal.RemoteDesktop is unavailable in this session".into(),
            ));
        }
        if let Some((when, ref prev_err)) = self.failed_init_at {
            if when.elapsed() < Duration::from_secs(30) {
                return Err(OsError::Platform(prev_err.clone()));
            }
        }

        match self.start_combined_session() {
            Ok(sess) => {
                tracing::info!(
                    node_id = ?sess.stream_node_id,
                    width = sess.stream_w,
                    height = sess.stream_h,
                    pipewire_grabber = sess.grabber.is_some(),
                    "Wayland xdg-desktop-portal RemoteDesktop + ScreenCast session active (silent PipeWire capture)"
                );
                self.failed_init_at = None;
                self.session = Some(sess);
                Ok(())
            }
            Err(e) => {
                self.failed_init_at = Some((Instant::now(), e.to_string()));
                Err(e)
            }
        }
    }

    fn start_combined_session(&self) -> Result<ActiveRemoteSession, OsError> {
        let rd = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.RemoteDesktop",
        )
        .map_err(|e| OsError::Platform(format!("RemoteDesktop proxy error: {e}")))?;

        let sc = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.ScreenCast",
        )
        .map_err(|e| OsError::Platform(format!("ScreenCast proxy error: {e}")))?;

        // 1. CreateSession
        let sess_token = next_token("eh_sess");
        let create_res = self.call_portal_request(&rd, "CreateSession", |tok| {
            let mut m: HashMap<String, OwnedValue> = HashMap::new();
            m.insert("handle_token".into(), Value::from(tok).try_to_owned().unwrap());
            m.insert(
                "session_handle_token".into(),
                Value::from(sess_token.as_str()).try_to_owned().unwrap(),
            );
            m
        })?;
        let session_handle_str: String = create_res
            .get("session_handle")
            .and_then(|v| v.downcast_ref::<String>().ok())
            .ok_or_else(|| OsError::Platform("RemoteDesktop.CreateSession missing session_handle".into()))?;
        let session_handle = OwnedObjectPath::try_from(session_handle_str)
            .map_err(|e| OsError::Platform(format!("invalid session_handle path: {e}")))?;

        let restore_token = load_restore_token();

        // 2. SelectDevices (keyboard=1 | pointer=2 -> 3, persist_mode=2 explicit revoke)
        self.call_portal_request_with_session(&rd, "SelectDevices", &session_handle, |tok| {
            let mut m: HashMap<String, OwnedValue> = HashMap::new();
            m.insert("handle_token".into(), Value::from(tok).try_to_owned().unwrap());
            m.insert("types".into(), OwnedValue::from(3u32));
            m.insert("persist_mode".into(), OwnedValue::from(2u32));
            if let Some(ref rt) = restore_token {
                m.insert(
                    "restore_token".into(),
                    Value::from(rt.as_str()).try_to_owned().unwrap(),
                );
            }
            m
        })?;

        // 3. ScreenCast.SelectSources (monitor=1, hidden cursor=1 so vision never sees system pointer).
        // Per xdg-desktop-portal spec, `persist_mode` and `restore_token` are owned by
        // `RemoteDesktop.SelectDevices` in a combined session and MUST NOT be passed here.
        if self.available_screencast {
            if let Err(e) = self.call_portal_request_with_session(
                &sc,
                "SelectSources",
                &session_handle,
                |tok| {
                    let mut m: HashMap<String, OwnedValue> = HashMap::new();
                    m.insert("handle_token".into(), Value::from(tok).try_to_owned().unwrap());
                    m.insert("types".into(), OwnedValue::from(1u32));
                    m.insert("multiple".into(), OwnedValue::from(false));
                    m.insert("cursor_mode".into(), OwnedValue::from(1u32));
                    m
                },
            ) {
                tracing::warn!(error = %e, "ScreenCast.SelectSources on combined RemoteDesktop session failed");
            }
        }

        // 4. RemoteDesktop.Start
        let start_res = self.call_portal_start(&rd, &session_handle)?;
        if let Some(new_token) = start_res
            .get("restore_token")
            .and_then(|v| v.downcast_ref::<String>().ok())
        {
            if !new_token.is_empty() {
                save_restore_token(&new_token);
            }
        }

        // Extract first PipeWire stream `(node_id, { size: (w, h), ... })`
        let (stream_node_id, stream_w, stream_h) = parse_screencast_stream(&start_res);

        // 5. Open PipeWire remote FD & launch GStreamer BGRA grabber if available
        let grabber = if let Some(node_id) = stream_node_id {
            let empty_opts: HashMap<&str, Value<'_>> = HashMap::new();
            match sc.call::<_, _, zbus::zvariant::OwnedFd>(
                "OpenPipeWireRemote",
                &(&session_handle, empty_opts),
            ) {
                Ok(zfd) => {
                    let owned: OwnedFd = zfd.into();
                    PipeWireGrabber::spawn(owned, node_id, stream_w, stream_h)
                }
                Err(e) => {
                    tracing::debug!(error = %e, "OpenPipeWireRemote unavailable; will use Screenshot fallback");
                    None
                }
            }
        } else {
            None
        };

        Ok(ActiveRemoteSession {
            session_handle,
            stream_node_id,
            stream_w,
            stream_h,
            grabber,
        })
    }

    pub fn capture_pipewire_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        let sess = self.session.as_ref()?;
        let grabber = sess.grabber.as_ref()?;
        // Wait up to 1500 ms for the very first frame after GStreamer pipeline startup;
        // subsequent calls return the cached frame immediately (< 1 ms, zero flash/sound).
        for _ in 0..150 {
            if let Some(frame) = grabber.snapshot() {
                return Some(frame);
            }
            thread::sleep(Duration::from_millis(10));
        }
        None
    }

    /// Capture a full-screen BGRA8 image using `org.freedesktop.portal.Screenshot` (non-interactive).
    pub fn capture_portal_screenshot(&self) -> Result<(u32, u32, Vec<u8>), OsError> {
        if !self.available_screenshot {
            return Err(OsError::Platform("portal Screenshot interface unavailable".into()));
        }
        let ss = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.Screenshot",
        )
        .map_err(|e| OsError::Platform(format!("Screenshot proxy error: {e}")))?;

        let tok = next_token("eh_shot");
        let req_path = self.expected_request_path(&tok)?;
        let req_proxy = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            req_path.as_str(),
            "org.freedesktop.portal.Request",
        )
        .map_err(|e| OsError::Platform(format!("Request proxy error: {e}")))?;
        let mut signals = req_proxy
            .receive_signal("Response")
            .map_err(|e| OsError::Platform(format!("Response signal subscribe failed: {e}")))?;

        let mut opts: HashMap<&str, Value<'_>> = HashMap::new();
        opts.insert("handle_token", Value::from(tok.as_str()));
        opts.insert("interactive", Value::from(false));
        opts.insert("modal", Value::from(false));

        let _handle: OwnedObjectPath = ss
            .call("Screenshot", &("", opts))
            .map_err(|e| OsError::Platform(format!("portal Screenshot call failed: {e}")))?;

        let results = wait_portal_response(&mut signals, Duration::from_secs(6))?;
        let uri = results
            .get("uri")
            .and_then(|v| v.downcast_ref::<String>().ok())
            .ok_or_else(|| OsError::Platform("portal Screenshot response missing uri".into()))?;

        let path_str = uri.strip_prefix("file://").unwrap_or(&uri);
        let decoded_path = percent_decode(path_str);
        let res = decode_png_to_bgra(std::path::Path::new(&decoded_path));
        // Clean up temporary screenshot generated by portal
        let _ = std::fs::remove_file(&decoded_path);
        res
    }

    // ---- Wayland RemoteDesktop D-Bus Input Injection ----

    fn rd_proxy(&self) -> Result<Proxy<'_>, OsError> {
        Proxy::new(
            &self.conn,
            PORTAL_BUS,
            PORTAL_PATH,
            "org.freedesktop.portal.RemoteDesktop",
        )
        .map_err(|e| OsError::Platform(format!("RemoteDesktop proxy error: {e}")))
    }

    pub fn pointer_move_abs(&mut self, x: i32, y: i32) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let sess = self.session.as_ref().unwrap();
        let stream_id = sess.stream_node_id.ok_or_else(|| {
            OsError::Platform("RemoteDesktop session has no ScreenCast stream for absolute motion".into())
        })?;
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        rd.call::<_, _, ()>(
            "NotifyPointerMotionAbsolute",
            &(&sess.session_handle, opts, stream_id, x as f64, y as f64),
        )
        .map_err(|e| OsError::Platform(format!("NotifyPointerMotionAbsolute failed: {e}")))
    }

    pub fn pointer_move_rel(&mut self, dx: i32, dy: i32) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        rd.call::<_, _, ()>(
            "NotifyPointerMotion",
            &(&sess.session_handle, opts, dx as f64, dy as f64),
        )
        .map_err(|e| OsError::Platform(format!("NotifyPointerMotion failed: {e}")))
    }

    pub fn pointer_click(
        &mut self,
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    ) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        self.pointer_move_abs(x, y)?;
        thread::sleep(Duration::from_millis(12));
        let btn = match button {
            MouseButton::Left => BTN_LEFT,
            MouseButton::Right => BTN_RIGHT,
            MouseButton::Middle => BTN_MIDDLE,
        };
        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        for i in 0..count.max(1) {
            rd.call::<_, _, ()>(
                "NotifyPointerButton",
                &(&sess.session_handle, opts.clone(), btn, 1u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyPointerButton down failed: {e}")))?;
            thread::sleep(Duration::from_millis(14));
            rd.call::<_, _, ()>(
                "NotifyPointerButton",
                &(&sess.session_handle, opts.clone(), btn, 0u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyPointerButton up failed: {e}")))?;
            if i + 1 < count {
                thread::sleep(Duration::from_millis(28));
            }
        }
        Ok(())
    }

    pub fn pointer_drag(
        &mut self,
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        button: MouseButton,
        duration_ms: u32,
    ) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let btn = match button {
            MouseButton::Left => BTN_LEFT,
            MouseButton::Right => BTN_RIGHT,
            MouseButton::Middle => BTN_MIDDLE,
        };
        self.pointer_move_abs(from_x, from_y)?;
        thread::sleep(Duration::from_millis(12));
        {
            let sess = self.session.as_ref().unwrap();
            let rd = self.rd_proxy()?;
            let opts: HashMap<&str, Value<'_>> = HashMap::new();
            rd.call::<_, _, ()>(
                "NotifyPointerButton",
                &(&sess.session_handle, opts, btn, 1u32),
            )
            .map_err(|e| OsError::Platform(format!("drag button down failed: {e}")))?;
        }
        thread::sleep(Duration::from_millis(14));

        let steps = (duration_ms / 12).clamp(6, 48);
        let step_delay = Duration::from_millis((duration_ms / steps).max(4) as u64);
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let e = t * t * (3.0 - 2.0 * t);
            let cx = (from_x as f32 + (to_x - from_x) as f32 * e).round() as i32;
            let cy = (from_y as f32 + (to_y - from_y) as f32 * e).round() as i32;
            let _ = self.pointer_move_abs(cx, cy);
            thread::sleep(step_delay);
        }

        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        rd.call::<_, _, ()>(
            "NotifyPointerButton",
            &(&sess.session_handle, opts, btn, 0u32),
        )
        .map_err(|e| OsError::Platform(format!("drag button up failed: {e}")))
    }

    pub fn scroll(
        &mut self,
        dx: i32,
        dy: i32,
        unit: ScrollUnit,
        at: Option<(i32, i32)>,
        modifiers: &[String],
    ) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        if let Some((x, y)) = at {
            let _ = self.pointer_move_abs(x, y);
            thread::sleep(Duration::from_millis(8));
        }

        let mut mod_keys = Vec::new();
        for m in modifiers {
            mod_keys.push(parse_linux_key(m)?);
        }

        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();

        for k in &mod_keys {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 1u32),
            );
        }

        let v_steps = match unit {
            ScrollUnit::Line => dy,
            ScrollUnit::Pixel => (dy / 40).clamp(-30, 30),
        };
        let h_steps = match unit {
            ScrollUnit::Line => dx,
            ScrollUnit::Pixel => (dx / 40).clamp(-30, 30),
        };

        if v_steps != 0 {
            rd.call::<_, _, ()>(
                "NotifyPointerAxisDiscrete",
                &(&sess.session_handle, opts.clone(), 0u32, v_steps),
            )
            .map_err(|e| OsError::Platform(format!("NotifyPointerAxisDiscrete(v) failed: {e}")))?;
        }
        if h_steps != 0 {
            rd.call::<_, _, ()>(
                "NotifyPointerAxisDiscrete",
                &(&sess.session_handle, opts.clone(), 1u32, h_steps),
            )
            .map_err(|e| OsError::Platform(format!("NotifyPointerAxisDiscrete(h) failed: {e}")))?;
        }

        for k in mod_keys.iter().rev() {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 0u32),
            );
        }
        Ok(())
    }

    pub fn key_chord(&mut self, keys: &[String]) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let mut parsed = Vec::with_capacity(keys.len());
        for k in keys {
            parsed.push(parse_linux_key(k)?);
        }
        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        for k in &parsed {
            rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 1u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyKeyboardKeycode down failed: {e}")))?;
        }
        thread::sleep(Duration::from_millis(12));
        for k in parsed.iter().rev() {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 0u32),
            );
        }
        Ok(())
    }

    pub fn key_hold(&mut self, keys: &[String], hold_ms: u32) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let mut parsed = Vec::with_capacity(keys.len());
        for k in keys {
            parsed.push(parse_linux_key(k)?);
        }
        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        for k in &parsed {
            rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 1u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyKeyboardKeycode hold down failed: {e}")))?;
        }
        thread::sleep(Duration::from_millis(hold_ms.clamp(20, 10_000) as u64));
        for k in parsed.iter().rev() {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), k.evdev, 0u32),
            );
        }
        Ok(())
    }

    pub fn type_text(&mut self, text: &str) -> Result<(), OsError> {
        self.ensure_remote_session()?;
        let sess = self.session.as_ref().unwrap();
        let rd = self.rd_proxy()?;
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        for ch in text.chars() {
            let sym = char_to_keysym(ch) as i32;
            rd.call::<_, _, ()>(
                "NotifyKeyboardKeysym",
                &(&sess.session_handle, opts.clone(), sym, 1u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyKeyboardKeysym down failed: {e}")))?;
            rd.call::<_, _, ()>(
                "NotifyKeyboardKeysym",
                &(&sess.session_handle, opts.clone(), sym, 0u32),
            )
            .map_err(|e| OsError::Platform(format!("NotifyKeyboardKeysym up failed: {e}")))?;
        }
        Ok(())
    }

    pub fn release_all_inputs(&self) {
        let Some(ref sess) = self.session else {
            return;
        };
        let Ok(rd) = self.rd_proxy() else {
            return;
        };
        let opts: HashMap<&str, Value<'_>> = HashMap::new();
        for &code in ALL_MODIFIER_EVDEV {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeycode",
                &(&sess.session_handle, opts.clone(), code, 0u32),
            );
        }
        for &sym in ALL_MODIFIER_KEYSYMS {
            let _ = rd.call::<_, _, ()>(
                "NotifyKeyboardKeysym",
                &(&sess.session_handle, opts.clone(), sym as i32, 0u32),
            );
        }
        for btn in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE] {
            let _ = rd.call::<_, _, ()>(
                "NotifyPointerButton",
                &(&sess.session_handle, opts.clone(), btn, 0u32),
            );
        }
    }

    pub fn stream_bounds(&self) -> Option<Rect> {
        let s = self.session.as_ref()?;
        if s.stream_w > 0 && s.stream_h > 0 {
            Some(Rect {
                x: 0,
                y: 0,
                w: s.stream_w as i32,
                h: s.stream_h as i32,
            })
        } else {
            None
        }
    }

    // ---- Portal Request/Response helpers ----

    fn expected_request_path(&self, token: &str) -> Result<String, OsError> {
        let unique = self
            .conn
            .unique_name()
            .ok_or_else(|| OsError::Platform("D-Bus connection missing unique name".into()))?;
        let sender = unique.as_str().trim_start_matches(':').replace('.', "_");
        Ok(format!(
            "/org/freedesktop/portal/desktop/request/{sender}/{token}"
        ))
    }

    fn call_portal_request<F>(
        &self,
        proxy: &Proxy<'_>,
        method: &str,
        build_opts: F,
    ) -> Result<HashMap<String, OwnedValue>, OsError>
    where
        F: FnOnce(&str) -> HashMap<String, OwnedValue>,
    {
        let tok = next_token("eh_req");
        let req_path = self.expected_request_path(&tok)?;
        let req_proxy = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            req_path.as_str(),
            "org.freedesktop.portal.Request",
        )
        .map_err(|e| OsError::Platform(e.to_string()))?;
        let mut signals = req_proxy
            .receive_signal("Response")
            .map_err(|e| OsError::Platform(e.to_string()))?;

        let opts = build_opts(&tok);
        let _handle: OwnedObjectPath = proxy
            .call(method, &(opts))
            .map_err(|e| OsError::Platform(format!("portal {method} failed: {e}")))?;

        wait_portal_response(&mut signals, Duration::from_secs(30))
    }

    fn call_portal_request_with_session<F>(
        &self,
        proxy: &Proxy<'_>,
        method: &str,
        session: &OwnedObjectPath,
        build_opts: F,
    ) -> Result<HashMap<String, OwnedValue>, OsError>
    where
        F: FnOnce(&str) -> HashMap<String, OwnedValue>,
    {
        let tok = next_token("eh_req");
        let req_path = self.expected_request_path(&tok)?;
        let req_proxy = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            req_path.as_str(),
            "org.freedesktop.portal.Request",
        )
        .map_err(|e| OsError::Platform(e.to_string()))?;
        let mut signals = req_proxy
            .receive_signal("Response")
            .map_err(|e| OsError::Platform(e.to_string()))?;

        let opts = build_opts(&tok);
        let _handle: OwnedObjectPath = proxy
            .call(method, &(session, opts))
            .map_err(|e| OsError::Platform(format!("portal {method} failed: {e}")))?;

        wait_portal_response(&mut signals, Duration::from_secs(30))
    }

    fn call_portal_start(
        &self,
        proxy: &Proxy<'_>,
        session: &OwnedObjectPath,
    ) -> Result<HashMap<String, OwnedValue>, OsError> {
        let tok = next_token("eh_start");
        let req_path = self.expected_request_path(&tok)?;
        let req_proxy = Proxy::new(
            &self.conn,
            PORTAL_BUS,
            req_path.as_str(),
            "org.freedesktop.portal.Request",
        )
        .map_err(|e| OsError::Platform(e.to_string()))?;
        let mut signals = req_proxy
            .receive_signal("Response")
            .map_err(|e| OsError::Platform(e.to_string()))?;

        let mut opts: HashMap<&str, Value<'_>> = HashMap::new();
        opts.insert("handle_token", Value::from(tok.as_str()));

        let _handle: OwnedObjectPath = proxy
            .call("Start", &(session, "", opts))
            .map_err(|e| OsError::Platform(format!("portal RemoteDesktop.Start failed: {e}")))?;

        // Give the user up to 60s on first run to approve the GNOME/KDE RemoteDesktop consent dialog
        wait_portal_response(&mut signals, Duration::from_secs(60))
    }
}

fn next_token(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{}_{n}", std::process::id())
}

fn wait_portal_response(
    signals: &mut zbus::blocking::proxy::SignalIterator<'_>,
    timeout: Duration,
) -> Result<HashMap<String, OwnedValue>, OsError> {
    let start = Instant::now();
    for sig in signals.by_ref() {
        let (code, map): (u32, HashMap<String, OwnedValue>) = sig
            .body()
            .deserialize()
            .map_err(|e| OsError::Platform(format!("portal Response decode failed: {e}")))?;
        return match code {
            0 => Ok(map),
            1 => Err(OsError::Platform("user cancelled xdg-desktop-portal prompt".into())),
            other => Err(OsError::Platform(format!("portal request failed with code {other}"))),
        };
    }
    if start.elapsed() >= timeout {
        Err(OsError::Platform("timed out waiting for xdg-desktop-portal response".into()))
    } else {
        Err(OsError::Platform("xdg-desktop-portal signal stream closed".into()))
    }
}

fn parse_screencast_stream(map: &HashMap<String, OwnedValue>) -> (Option<u32>, u32, u32) {
    let Some(streams_val) = map.get("streams") else {
        return (None, 1920, 1080);
    };
    if let Ok(streams) = Vec::<(u32, HashMap<String, OwnedValue>)>::try_from(streams_val.clone()) {
        if let Some((node_id, props)) = streams.into_iter().next() {
            let (w, h) = extract_stream_size(&props);
            return (Some(node_id), w, h);
        }
    }
    // Fallback manual Value traversal in case zvariant wraps Structure fields dynamically
    if let Value::Array(arr) = &**streams_val {
        for item in arr.iter() {
            if let Value::Structure(st) = item {
                let fields = st.fields();
                if let Some(Value::U32(node_id)) = fields.first() {
                    let mut w = 1920u32;
                    let mut h = 1080u32;
                    if let Some(Value::Dict(dict)) = fields.get(1) {
                        for (k, v) in dict.iter() {
                            if let Value::Str(ks) = k {
                                if ks.as_str() == "size" {
                                    if let Some((sw, sh)) = extract_pair_wh(v) {
                                        w = sw;
                                        h = sh;
                                    }
                                }
                            }
                        }
                    }
                    return (Some(*node_id), w, h);
                }
            }
        }
    }
    (None, 1920, 1080)
}

fn extract_stream_size(props: &HashMap<String, OwnedValue>) -> (u32, u32) {
    props
        .get("size")
        .and_then(|v| extract_pair_wh(v))
        .unwrap_or((1920, 1080))
}

fn extract_pair_wh(v: &Value<'_>) -> Option<(u32, u32)> {
    if let Ok((w, h)) = <(i32, i32)>::try_from(v.try_clone().ok()?) {
        return Some((w.max(1) as u32, h.max(1) as u32));
    }
    if let Ok((w, h)) = <(u32, u32)>::try_from(v.try_clone().ok()?) {
        return Some((w.max(1), h.max(1)));
    }
    if let Value::Structure(st) = v {
        let f = st.fields();
        let w = match f.first() {
            Some(Value::I32(n)) => (*n).max(1) as u32,
            Some(Value::U32(n)) => (*n).max(1),
            _ => return None,
        };
        let h = match f.get(1) {
            Some(Value::I32(n)) => (*n).max(1) as u32,
            Some(Value::U32(n)) => (*n).max(1),
            _ => return None,
        };
        return Some((w, h));
    }
    None
}

fn restore_token_path() -> Option<PathBuf> {
    let base = std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".config"))
        })?;
    Some(base.join("event-horizon").join("portal-restore-token"))
}

fn load_restore_token() -> Option<String> {
    let p = restore_token_path()?;
    let s = std::fs::read_to_string(p).ok()?;
    let t = s.trim().to_string();
    if t.is_empty() { None } else { Some(t) }
}

fn save_restore_token(token: &str) {
    if let Some(p) = restore_token_path() {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(p, token);
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Ok(hex_str),) = (std::str::from_utf8(&bytes[i + 1..i + 3]),) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn decode_png_to_bgra(path: &std::path::Path) -> Result<(u32, u32, Vec<u8>), OsError> {
    let file = std::fs::File::open(path)
        .map_err(|e| OsError::Platform(format!("open screenshot '{}' failed: {e}", path.display())))?;
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| OsError::Platform(format!("PNG header error: {e}")))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| OsError::Platform(format!("PNG decode error: {e}")))?;
    let raw = &buf[..info.buffer_size()];
    let w = info.width;
    let h = info.height;
    let mut bgra = Vec::with_capacity((w as usize) * (h as usize) * 4);

    match info.color_type {
        png::ColorType::Rgba => {
            for px in raw.chunks_exact(4) {
                bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        }
        png::ColorType::Rgb => {
            for px in raw.chunks_exact(3) {
                bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in raw.chunks_exact(2) {
                bgra.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in raw {
                bgra.extend_from_slice(&[g, g, g, 255]);
            }
        }
        other => {
            return Err(OsError::Platform(format!("unsupported PNG color type: {other:?}")));
        }
    }
    Ok((w, h, bgra))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gnome_screencast_streams_dbus_payload() {
        let mut props: HashMap<String, OwnedValue> = HashMap::new();
        props.insert("size".into(), Value::from((2560i32, 1600i32)).try_to_owned().unwrap());
        let streams: Vec<(u32, HashMap<String, OwnedValue>)> = vec![(87u32, props)];
        let mut res: HashMap<String, OwnedValue> = HashMap::new();
        res.insert("streams".into(), Value::from(streams).try_to_owned().unwrap());

        let (node_id, w, h) = parse_screencast_stream(&res);
        assert_eq!(node_id, Some(87));
        assert_eq!((w, h), (2560, 1600));
    }
}
