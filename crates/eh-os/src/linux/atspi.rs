//! Native Linux AT-SPI2 D-Bus accessibility walker, `#1..#N` indexer, staleness verifier,
//! and semantic action invoker (`org.a11y.atspi.*` over `org.a11y.Bus`).

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use eh_core::{ElementRef, Rect, UiElement, UiSnapshot, WindowInfo};
use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::OwnedObjectPath;

use crate::linux::x11::is_self_window;
use crate::{OsError, SnapshotOpts, VerifyResult};

// Exact `AtspiStateType` bit indices from `/usr/include/at-spi-2.0/atspi/atspi-constants.h`
const STATE_ACTIVE: u32 = 1;
const STATE_DEFUNCT: u32 = 6;
const STATE_EDITABLE: u32 = 7;
const STATE_ENABLED: u32 = 8;
const STATE_FOCUSED: u32 = 12;
const STATE_ICONIFIED: u32 = 15;
const STATE_SENSITIVE: u32 = 24;
const STATE_SHOWING: u32 = 25;
const STATE_VISIBLE: u32 = 30;

const ATSPI_COORD_TYPE_SCREEN: u32 = 0;

#[inline]
fn has_state(mask: &[u32], bit: u32) -> bool {
    let word = (bit / 32) as usize;
    let shift = bit % 32;
    mask.get(word)
        .map(|w| (w & (1u32 << shift)) != 0)
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
struct CachedNode {
    bus_name: String,
    object_path: String,
    eref: ElementRef,
    sensitive: bool,
}

#[derive(Debug, Clone)]
pub struct AtspiWindowRef {
    pub bus_name: String,
    pub object_path: String,
    pub info: WindowInfo,
}

pub struct AtspiState {
    conn: Connection,
    snapshot_counter: u64,
    last_nodes: HashMap<u32, CachedNode>,
}

impl AtspiState {
    pub fn connect() -> Result<Self, OsError> {
        let session = Connection::session()
            .map_err(|e| OsError::Platform(format!("D-Bus session bus connect failed: {e}")))?;

        let bus_proxy = Proxy::new(
            &session,
            "org.a11y.Bus",
            "/org/a11y/bus",
            "org.a11y.Bus",
        )
        .map_err(|e| OsError::Platform(format!("org.a11y.Bus proxy failed: {e}")))?;

        // Ensure AT-SPI2 IsEnabled is set where permitted (best-effort)
        let addr: String = bus_proxy
            .call("GetAddress", &())
            .map_err(|e| OsError::Platform(format!("org.a11y.Bus.GetAddress failed: {e}")))?;

        if addr.trim().is_empty() {
            return Err(OsError::Platform("AT-SPI2 accessibility bus address is empty".into()));
        }

        let conn = zbus::blocking::connection::Builder::address(addr.as_str())
            .map_err(|e| OsError::Platform(format!("invalid AT-SPI2 bus address '{addr}': {e}")))?
            .build()
            .map_err(|e| OsError::Platform(format!("AT-SPI2 bus connect failed: {e}")))?;

        Ok(Self {
            conn,
            snapshot_counter: 0,
            last_nodes: HashMap::new(),
        })
    }

    pub fn active_window(&self) -> Result<AtspiWindowRef, OsError> {
        let windows = self.enumerate_windows();
        let is_usable = |w: &AtspiWindowRef| -> bool {
            !is_self_window(&w.info) && !is_desktop_shell_backdrop(&w.info)
        };
        // 1. Prefer top-level frame/dialog/window explicitly marked ATSPI_STATE_ACTIVE + SHOWING
        for (w, is_active, is_showing, _) in &windows {
            if *is_active && *is_showing && is_usable(w) {
                return Ok(w.clone());
            }
        }
        // 2. Any active usable window
        for (w, is_active, _, _) in &windows {
            if *is_active && is_usable(w) {
                return Ok(w.clone());
            }
        }
        // 3. Any focused usable window
        for (w, _, _, is_focused) in &windows {
            if *is_focused && is_usable(w) {
                return Ok(w.clone());
            }
        }
        // 4. Wayland fallback when apps omit ATSPI_STATE_ACTIVE: most recently registered showing app window
        for (w, _, is_showing, _) in windows.iter().rev() {
            if *is_showing && is_usable(w) && w.info.bounds.is_valid() {
                return Ok(w.clone());
            }
        }
        Err(OsError::NoActiveWindow)
    }

    pub fn list_windows(&self) -> Vec<WindowInfo> {
        self.enumerate_windows()
            .into_iter()
            .map(|(w, _, _, _)| w.info)
            .filter(|info| {
                !is_self_window(info)
                    && !is_desktop_shell_backdrop(info)
                    && (!info.title.is_empty() || !info.app.is_empty())
            })
            .collect()
    }

    pub fn focus_window_by_id(&self, window_id: &str) -> Result<(), OsError> {
        let rest = window_id
            .strip_prefix("atspi:")
            .ok_or_else(|| OsError::Platform(format!("not an AT-SPI2 window id: {window_id}")))?;
        let Some((bus, path)) = rest.split_once('|') else {
            return Err(OsError::Platform(format!("malformed AT-SPI2 window id: {window_id}")));
        };
        self.grab_focus(bus, path)
    }

    pub fn focus_window_matching(&self, query: &str) -> Result<WindowInfo, OsError> {
        let ql = query.trim().to_ascii_lowercase();
        let windows = self.enumerate_windows();
        let found = windows.into_iter().map(|(w, _, _, _)| w).find(|w| {
            !is_self_window(&w.info)
                && !is_desktop_shell_backdrop(&w.info)
                && (w.info.app.to_ascii_lowercase().contains(&ql)
                    || w.info.title.to_ascii_lowercase().contains(&ql))
        });
        let Some(win) = found else {
            return Err(OsError::Platform(format!(
                "no AT-SPI2 window matching '{query}'"
            )));
        };
        self.grab_focus(&win.bus_name, &win.object_path)?;
        Ok(win.info)
    }

    fn grab_focus(&self, bus: &str, path: &str) -> Result<(), OsError> {
        let comp = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Component")
            .map_err(|e| OsError::Platform(format!("AT-SPI2 Component proxy error: {e}")))?;
        let ok: bool = comp
            .call("GrabFocus", &())
            .map_err(|e| OsError::Platform(format!("AT-SPI2 GrabFocus failed: {e}")))?;
        if !ok {
            return Err(OsError::Platform(
                "AT-SPI2 GrabFocus rejected by compositor".into(),
            ));
        }
        Ok(())
    }

    /// Find an Ubuntu/GNOME Shell Dock button matching `query` (e.g. `"firefox"`, `"terminal"`,
    /// `"signal"`, `"t3 code"`) and return its logical screen center `(x, y)` so Wayland focus
    /// switching can reliably click the dock icon even when a Snap/Wayland app omits AT-SPI2 windows.
    pub fn find_shell_dock_button(&self, query: &str) -> Option<(i32, i32)> {
        let ql = query.trim().to_ascii_lowercase();
        if ql.is_empty() {
            return None;
        }
        let root_children = self
            .get_children(
                "org.a11y.atspi.Registry",
                "/org/a11y/atspi/accessible/root",
            )
            .ok()?;

        let shell_root = root_children.into_iter().find(|(bus, path)| {
            self.get_name(bus, path)
                .map(|n| n.eq_ignore_ascii_case("gnome-shell"))
                .unwrap_or(false)
        })?;

        let deadline = Instant::now() + std::time::Duration::from_millis(160);
        let mut queue: VecDeque<(String, String, u8)> = VecDeque::new();
        queue.push_back((shell_root.0, shell_root.1, 0));

        let mut visited = 0usize;
        let mut best: Option<(u8, (i32, i32))> = None;

        while let Some((bus, path, depth)) = queue.pop_front() {
            if Instant::now() >= deadline || visited >= 700 {
                break;
            }
            visited += 1;

            let name = self.get_name(&bus, &path).unwrap_or_default();
            if depth > 0
                && matches!(
                    name.as_str(),
                    "Window group" | "Top window group" | "Overview" | "Feedback group"
                )
            {
                continue;
            }

            if depth >= 3 && !name.is_empty() {
                let role = self.get_role_name(&bus, &path).unwrap_or_default();
                if role == "button" || role == "push button" || role == "toggle button" {
                    let nl = name.trim().to_ascii_lowercase();
                    let score = if nl == ql {
                        Some(3u8)
                    } else if nl.starts_with(&ql) || ql.starts_with(&nl) {
                        Some(2u8)
                    } else if nl.contains(&ql)
                        || (ql == "files" && nl.contains("nautilus"))
                        || (ql == "chrome" && nl.contains("google chrome"))
                        || (ql == "code" && nl.contains("visual studio code"))
                    {
                        Some(1u8)
                    } else {
                        None
                    };
                    if let Some(sc) = score {
                        if let Some(bounds) = self.get_extents(&bus, &path) {
                            if bounds.is_valid()
                                && bounds.x >= 0
                                && bounds.y >= 0
                                && bounds.w >= 24
                                && bounds.h >= 24
                            {
                                let center = bounds.center();
                                if best.map(|(b, _)| sc > b).unwrap_or(true) {
                                    best = Some((sc, center));
                                    if sc == 3 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if depth < 14 {
                if let Ok(children) = self.get_children(&bus, &path) {
                    for (cbus, cpath) in children.into_iter().take(64) {
                        queue.push_back((cbus, cpath, depth + 1));
                    }
                }
            }
        }

        best.map(|(_, pt)| pt)
    }

    fn enumerate_windows(&self) -> Vec<(AtspiWindowRef, bool, bool, bool)> {
        let mut out = Vec::new();
        let Ok(root_children) = self.get_children(
            "org.a11y.atspi.Registry",
            "/org/a11y/atspi/accessible/root",
        ) else {
            return out;
        };

        for (app_bus, app_path) in root_children {
            let app_name = self
                .get_name(&app_bus, &app_path)
                .unwrap_or_else(|| "app".into());
            // Skip gnome-shell chrome panels unless they have active dialogs
            let is_shell = app_name.eq_ignore_ascii_case("gnome-shell");
            let pid = self.bus_pid(&app_bus).unwrap_or(0);

            let Ok(app_children) = self.get_children(&app_bus, &app_path) else {
                continue;
            };
            for (win_bus, win_path) in app_children {
                let states = self.get_state(&win_bus, &win_path).unwrap_or_default();
                if has_state(&states, STATE_DEFUNCT) || has_state(&states, STATE_ICONIFIED) {
                    continue;
                }
                let role = self.get_role_name(&win_bus, &win_path).unwrap_or_default();
                if is_shell && role != "dialog" && role != "alert" {
                    continue;
                }
                let title = self.get_name(&win_bus, &win_path).unwrap_or_default();
                let bounds = self.get_extents(&win_bus, &win_path).unwrap_or_default();
                let is_active = has_state(&states, STATE_ACTIVE);
                let is_showing =
                    has_state(&states, STATE_SHOWING) || has_state(&states, STATE_VISIBLE);
                let is_focused = has_state(&states, STATE_FOCUSED);

                if !is_active
                    && (!bounds.is_valid()
                        || (title.is_empty() && role != "frame" && role != "dialog"))
                {
                    continue;
                }

                let info = WindowInfo {
                    id: format!("atspi:{win_bus}|{win_path}"),
                    pid,
                    app: app_name.clone(),
                    title,
                    bounds,
                    is_elevated: false,
                };
                out.push((
                    AtspiWindowRef {
                        bus_name: win_bus,
                        object_path: win_path,
                        info,
                    },
                    is_active,
                    is_showing,
                    is_focused,
                ));
            }
        }
        out
    }

    pub fn snapshot_active_window(
        &mut self,
        active: AtspiWindowRef,
        opts: &SnapshotOpts,
    ) -> Result<UiSnapshot, OsError> {
        let t0 = Instant::now();
        let deadline = t0 + opts.timeout;
        let window = active.info.clone();

        for ex in &opts.excluded_apps {
            let ex_lc = ex.to_ascii_lowercase();
            if window.app.to_ascii_lowercase().contains(&ex_lc)
                || window.title.to_ascii_lowercase().contains(&ex_lc)
            {
                return Err(OsError::ExcludedApp(window.app));
            }
        }

        self.snapshot_counter += 1;
        let snap_id = self.snapshot_counter;
        self.last_nodes.clear();

        let mut elements: Vec<UiElement> = Vec::with_capacity(opts.max_elements.min(256));
        let mut queue: VecDeque<(String, String, u8)> = VecDeque::new();
        queue.push_back((active.bus_name, active.object_path, 0));

        let mut truncated = false;
        let mut visited: usize = 0;
        let max_visited: usize = 2500;
        let mut hash: u64 = 0xcbf29ce484222325;

        while let Some((bus, path, depth)) = queue.pop_front() {
            if Instant::now() >= deadline {
                truncated = true;
                break;
            }
            if elements.len() >= opts.max_elements || visited >= max_visited {
                truncated = true;
                break;
            }
            visited += 1;

            if depth > 0 {
                if let Some((ui_el, rt_id)) =
                    self.extract_interactive_node(&bus, &path, elements.len() as u32 + 1)
                {
                    for b in ui_el.role.as_bytes() {
                        hash ^= *b as u64;
                        hash = hash.wrapping_mul(0x100000001b3);
                    }
                    for b in ui_el.name.as_bytes() {
                        hash ^= *b as u64;
                        hash = hash.wrapping_mul(0x100000001b3);
                    }
                    hash ^= ((ui_el.bounds.x / 4) as u64) ^ (((ui_el.bounds.y / 4) as u64) << 16);
                    hash = hash.wrapping_mul(0x100000001b3);

                    let eref = ElementRef {
                        snapshot_id: snap_id,
                        element_id: ui_el.id,
                        runtime_id: rt_id,
                        expected_role: ui_el.role.clone(),
                        expected_name: ui_el.name.clone(),
                        expected_bounds: ui_el.bounds,
                    };
                    let sensitive = ui_el.sensitive;
                    self.last_nodes.insert(
                        ui_el.id,
                        CachedNode {
                            bus_name: bus.clone(),
                            object_path: path.clone(),
                            eref,
                            sensitive,
                        },
                    );
                    elements.push(ui_el);
                }
            }

            if depth < 20 {
                if let Ok(children) = self.get_children(&bus, &path) {
                    for (cbus, cpath) in children.into_iter().take(120) {
                        if Instant::now() >= deadline {
                            truncated = true;
                            break;
                        }
                        queue.push_back((cbus, cpath, depth + 1));
                    }
                }
            }
        }

        // Same hybrid chrome+canvas opacity heuristic as Windows UIA (`windows/uia.rs`)
        let wb = window.bounds;
        let inner_x0 = wb.x + (wb.w as f64 * 0.10) as i32;
        let inner_x1 = wb.x + (wb.w as f64 * 0.90) as i32;
        let inner_y0 = wb.y + (wb.h as f64 * 0.22) as i32;
        let inner_y1 = wb.y + (wb.h as f64 * 0.92) as i32;
        let interior_nodes = elements
            .iter()
            .filter(|e| {
                let (cx, cy) = e.bounds.center();
                cx >= inner_x0 && cx <= inner_x1 && cy >= inner_y0 && cy <= inner_y1
            })
            .count();
        let dom_opaque = wb.area() > 200_000 && (elements.len() < 3 || interior_nodes <= 3);
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        Ok(UiSnapshot {
            snapshot_id: snap_id,
            window,
            elements,
            truncated,
            dom_opaque,
            hash: format!("{hash:016x}"),
            elapsed_ms,
        })
    }

    pub fn lookup_element_ref(&self, snapshot_id: u64, element_id: u32) -> Result<ElementRef, OsError> {
        if snapshot_id != self.snapshot_counter {
            return Err(OsError::StaleElement {
                element_id,
                reason: format!(
                    "snapshot {} superseded by latest snapshot {}",
                    snapshot_id, self.snapshot_counter
                ),
            });
        }
        self.last_nodes
            .get(&element_id)
            .map(|n| n.eref.clone())
            .ok_or(OsError::ElementNotFound(element_id))
    }

    pub fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError> {
        let node = self
            .last_nodes
            .get(&handle.element_id)
            .ok_or(OsError::ElementNotFound(handle.element_id))?;

        let states = self
            .get_state(&node.bus_name, &node.object_path)
            .map_err(|_| OsError::StaleElement {
                element_id: handle.element_id,
                reason: "AT-SPI2 element no longer reachable".into(),
            })?;
        if has_state(&states, STATE_DEFUNCT) || !has_state(&states, STATE_SHOWING) {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: "element is no longer showing or defunct".into(),
            });
        }

        let raw_role = self
            .get_role_name(&node.bus_name, &node.object_path)
            .unwrap_or_default();
        let (live_role, is_pw) = map_atspi_role(&raw_role);
        let live_role = live_role.unwrap_or("control").to_string();
        let live_name = if is_pw || node.sensitive {
            "<REDACTED>".to_string()
        } else {
            self.get_name(&node.bus_name, &node.object_path)
                .unwrap_or_default()
        };
        let live_bounds = self
            .get_extents(&node.bus_name, &node.object_path)
            .unwrap_or(handle.expected_bounds);

        if live_role != handle.expected_role {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: format!(
                    "role changed from '{}' to '{}'",
                    handle.expected_role, live_role
                ),
            });
        }
        if live_name != handle.expected_name {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: format!(
                    "name changed from '{}' to '{}'",
                    handle.expected_name, live_name
                ),
            });
        }

        let drift_px = if handle.expected_bounds.is_valid() && live_bounds.is_valid() {
            handle.expected_bounds.center_drift_px(live_bounds)
        } else {
            0
        };
        if drift_px > tolerance_px.max(0) {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: format!("element center drifted by {drift_px}px (> {tolerance_px}px)"),
            });
        }

        Ok(VerifyResult {
            live_bounds,
            live_name,
            live_role,
            drift_px,
            sensitive: is_pw || node.sensitive,
        })
    }

    pub fn try_semantic_press(&self, snapshot_id: u64, element_id: u32) -> Result<bool, OsError> {
        if snapshot_id != self.snapshot_counter {
            return Ok(false);
        }
        let Some(node) = self.last_nodes.get(&element_id) else {
            return Ok(false);
        };
        let Ok(action) = Proxy::new(
            &self.conn,
            node.bus_name.as_str(),
            node.object_path.as_str(),
            "org.a11y.atspi.Action",
        ) else {
            return Ok(false);
        };
        let n_actions: i32 = action.get_property("NActions").unwrap_or(0);
        if n_actions <= 0 {
            return Ok(false);
        }
        let ok: bool = action.call("DoAction", &(0i32)).unwrap_or(false);
        Ok(ok)
    }

    pub fn try_semantic_set_value(
        &self,
        snapshot_id: u64,
        element_id: u32,
        text: &str,
    ) -> Result<bool, OsError> {
        if snapshot_id != self.snapshot_counter {
            return Ok(false);
        }
        let Some(node) = self.last_nodes.get(&element_id) else {
            return Ok(false);
        };
        let _ = self.grab_focus(&node.bus_name, &node.object_path);
        let Ok(editable) = Proxy::new(
            &self.conn,
            node.bus_name.as_str(),
            node.object_path.as_str(),
            "org.a11y.atspi.EditableText",
        ) else {
            return Ok(false);
        };
        let ok: bool = editable.call("SetTextContents", &(text)).unwrap_or(false);
        Ok(ok)
    }

    fn extract_interactive_node(
        &self,
        bus: &str,
        path: &str,
        id: u32,
    ) -> Option<(UiElement, String)> {
        let raw_role = self.get_role_name(bus, path)?;
        let (canonical_role, is_password) = map_atspi_role(&raw_role);
        let role = canonical_role?;

        let states = self.get_state(bus, path).unwrap_or_default();
        if has_state(&states, STATE_DEFUNCT) || !has_state(&states, STATE_SHOWING) {
            return None;
        }
        let enabled = has_state(&states, STATE_ENABLED) || has_state(&states, STATE_SENSITIVE);
        let focused = has_state(&states, STATE_FOCUSED);
        let editable = has_state(&states, STATE_EDITABLE);

        let bounds = self.get_extents(bus, path).unwrap_or_default();
        if !bounds.is_valid() {
            return None;
        }

        let raw_name = self.get_name(bus, path).unwrap_or_default();
        let clean_name = raw_name.trim().to_string();
        if clean_name.is_empty() && role != "textbox" && role != "slider" {
            return None;
        }

        let sensitive = is_password
            || (role == "textbox" && clean_name.to_ascii_lowercase().contains("password"));
        let safe_name = if sensitive {
            "<REDACTED>".to_string()
        } else {
            clean_name
        };

        let mut actions = Vec::new();
        if role == "textbox" || editable {
            actions.push("focus".into());
            actions.push("set_value".into());
        } else {
            actions.push("press".into());
        }

        let ui_el = UiElement {
            id,
            role: role.to_string(),
            name: safe_name,
            bounds,
            actions,
            focused,
            enabled,
            sensitive,
        };
        let rt_id = format!("atspi:{bus}|{path}");
        Some((ui_el, rt_id))
    }

    fn get_children(&self, bus: &str, path: &str) -> Result<Vec<(String, String)>, OsError> {
        let proxy = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Accessible")
            .map_err(|e| OsError::Platform(e.to_string()))?;
        let raw: Vec<(String, OwnedObjectPath)> = proxy
            .call("GetChildren", &())
            .map_err(|e| OsError::Platform(e.to_string()))?;
        Ok(raw
            .into_iter()
            .map(|(b, p)| (b, p.as_str().to_string()))
            .collect())
    }

    fn get_name(&self, bus: &str, path: &str) -> Option<String> {
        let proxy = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Accessible").ok()?;
        proxy.get_property::<String>("Name").ok()
    }

    fn get_role_name(&self, bus: &str, path: &str) -> Option<String> {
        let proxy = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Accessible").ok()?;
        proxy.call::<_, _, String>("GetRoleName", &()).ok()
    }

    fn get_state(&self, bus: &str, path: &str) -> Result<Vec<u32>, OsError> {
        let proxy = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Accessible")
            .map_err(|e| OsError::Platform(e.to_string()))?;
        proxy
            .call::<_, _, Vec<u32>>("GetState", &())
            .map_err(|e| OsError::Platform(e.to_string()))
    }

    fn get_extents(&self, bus: &str, path: &str) -> Option<Rect> {
        let proxy = Proxy::new(&self.conn, bus, path, "org.a11y.atspi.Component").ok()?;
        let (x, y, w, h): (i32, i32, i32, i32) = proxy
            .call("GetExtents", &(ATSPI_COORD_TYPE_SCREEN))
            .ok()?;
        Some(Rect { x, y, w, h })
    }

    fn bus_pid(&self, bus: &str) -> Option<u32> {
        let dbus = Proxy::new(
            &self.conn,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .ok()?;
        dbus.call::<_, _, u32>("GetConnectionUnixProcessID", &(bus)).ok()
    }
}

fn is_desktop_shell_backdrop(info: &WindowInfo) -> bool {
    let app_lc = info.app.to_ascii_lowercase();
    let title_lc = info.title.to_ascii_lowercase();
    (app_lc == "gjs" && title_lc.starts_with("desktop icons"))
        || title_lc == "main stage"
        || app_lc == "gnome-shell"
}

fn map_atspi_role(raw: &str) -> (Option<&'static str>, bool) {
    match raw.trim().to_ascii_lowercase().as_str() {
        "push button" | "toggle button" | "split button" | "button" => (Some("button"), false),
        "check box" | "check menu item" | "switch" => (Some("checkbox"), false),
        "radio button" | "radio menu item" => (Some("radio"), false),
        "password text" => (Some("textbox"), true),
        "text" | "entry" | "document web" | "spin button" | "search box" => (Some("textbox"), false),
        "combo box" => (Some("combobox"), false),
        "menu item" | "menu" => (Some("menuitem"), false),
        "page tab" => (Some("tab"), false),
        "link" => (Some("link"), false),
        "list item" | "table cell" => (Some("listitem"), false),
        "tree item" => (Some("treeitem"), false),
        "slider" | "scroll bar" => (Some("slider"), false),
        _ => (None, false),
    }
}
