//! Windows `UIAutomationCore` COM accessibility walker, `#N` indexer, staleness verifier, and semantic invoker.

use std::collections::{HashMap, VecDeque};
use std::thread;
use std::time::{Duration, Instant};

use eh_core::{ElementRef, Rect, UiElement, UiSnapshot, WindowInfo, WindowOp};
use windows::core::BSTR;
use windows::Win32::Foundation::{BOOL, CloseHandle, HWND, LPARAM, RECT, WPARAM};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    GetCurrentThreadId, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationElement,
    IUIAutomationInvokePattern, IUIAutomationTogglePattern, IUIAutomationValuePattern,
    TreeScope_Element, UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId,
    UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
    UIA_ControlTypePropertyId, UIA_CONTROLTYPE_ID, UIA_DataItemControlTypeId,
    UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_HasKeyboardFocusPropertyId,
    UIA_HyperlinkControlTypeId, UIA_InvokePatternId, UIA_IsEnabledPropertyId,
    UIA_IsInvokePatternAvailablePropertyId, UIA_IsOffscreenPropertyId, UIA_IsPasswordPropertyId,
    UIA_IsTogglePatternAvailablePropertyId, UIA_IsValuePatternAvailablePropertyId,
    UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId, UIA_NamePropertyId,
    UIA_RadioButtonControlTypeId, UIA_ScrollBarControlTypeId, UIA_SliderControlTypeId,
    UIA_SplitButtonControlTypeId, UIA_TabItemControlTypeId, UIA_TogglePatternId,
    UIA_TreeItemControlTypeId, UIA_ValuePatternId,
};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, EnumWindows, GetClassNameW, GetForegroundWindow, GetWindow, GetWindowLongW,
    GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
    IsWindowVisible, PostMessageW, SetForegroundWindow, SetWindowPos, ShowWindow, ShowWindowAsync,
    GWL_EXSTYLE, GW_HWNDNEXT, HWND_NOTOPMOST, HWND_TOPMOST, SWP_NOMOVE, SWP_NOSIZE,
    SWP_SHOWWINDOW, SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, WM_CLOSE, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
};
use windows::Win32::System::Threading::AttachThreadInput;

use crate::windows::input;
use crate::{OsError, SnapshotOpts, VerifyResult};

struct CachedNode {
    element: IUIAutomationElement,
    eref: ElementRef,
    sensitive: bool,
}

pub struct UiaState {
    uia: IUIAutomation,
    cache_req: IUIAutomationCacheRequest,
    snapshot_counter: u64,
    last_nodes: HashMap<u32, CachedNode>,
}

impl UiaState {
    pub fn new() -> Result<Self, OsError> {
        unsafe {
            // Enable Per-Monitor DPI v2 once so all bounds/coordinates are physical pixels
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

            // Initialize COM MTA on the dedicated OS worker thread
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            if hr.is_err() && hr.0 != 0x8001_0106u32 as i32 {
                // Ignore RPC_E_CHANGED_MODE if thread already initialized COM
                return Err(OsError::Platform(format!("CoInitializeEx failed: {hr:?}")));
            }

            let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| OsError::Platform(format!("CoCreateInstance(CUIAutomation) failed: {e}")))?;

            let cache_req = uia
                .CreateCacheRequest()
                .map_err(|e| OsError::Platform(format!("CreateCacheRequest failed: {e}")))?;
            cache_req.SetTreeScope(TreeScope_Element).ok();
            for prop in [
                UIA_NamePropertyId,
                UIA_AutomationIdPropertyId,
                UIA_ControlTypePropertyId,
                UIA_BoundingRectanglePropertyId,
                UIA_IsEnabledPropertyId,
                UIA_IsOffscreenPropertyId,
                UIA_IsPasswordPropertyId,
                UIA_HasKeyboardFocusPropertyId,
                UIA_IsInvokePatternAvailablePropertyId,
                UIA_IsValuePatternAvailablePropertyId,
                UIA_IsTogglePatternAvailablePropertyId,
            ] {
                let _ = cache_req.AddProperty(prop);
            }

            Ok(Self {
                uia,
                cache_req,
                snapshot_counter: 0,
                last_nodes: HashMap::new(),
            })
        }
    }

    pub fn active_window_hwnd(&self) -> Result<(HWND, WindowInfo), OsError> {
        unsafe {
            let hwnd = find_target_foreground_hwnd().ok_or(OsError::NoActiveWindow)?;
            let title = read_window_title(hwnd);
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let (app, is_elevated_blocked) = query_process_name(pid);

            let mut rect = RECT::default();
            let _ = GetWindowRect(hwnd, &mut rect);
            let bounds = Rect {
                x: rect.left,
                y: rect.top,
                w: (rect.right - rect.left).max(0),
                h: (rect.bottom - rect.top).max(0),
            };

            let info = WindowInfo {
                id: format!("win:0x{:x}", hwnd.0 as usize),
                pid,
                app,
                title,
                bounds,
                is_elevated: is_elevated_blocked,
            };
            Ok((hwnd, info))
        }
    }

    /// If Windows focus is currently stuck on Event Horizon's own Command Pill or HUD overlay,
    /// immediately bring the real user target window underneath back to the foreground before input!
    pub fn ensure_target_focused(&self) {
        unsafe {
            let fg = GetForegroundWindow();
            if fg.0.is_null() || is_self_or_overlay_hwnd(fg) {
                if let Some(target) = find_target_foreground_hwnd() {
                    if target != fg {
                        let _ = SetForegroundWindow(target);
                        thread::sleep(Duration::from_millis(25));
                    }
                }
            }
        }
    }

    pub fn snapshot_active_window(&mut self, opts: &SnapshotOpts) -> Result<UiSnapshot, OsError> {
        let t0 = Instant::now();
        let deadline = t0 + opts.timeout;
        let (hwnd, window) = self.active_window_hwnd()?;

        // Privacy exclusion check at OS boundary
        for ex in &opts.excluded_apps {
            let ex_lc = ex.to_ascii_lowercase();
            if window.app.to_ascii_lowercase().contains(&ex_lc)
                || window.title.to_ascii_lowercase().contains(&ex_lc)
            {
                return Err(OsError::ExcludedApp(window.app));
            }
        }

        let root = unsafe {
            self.uia
                .ElementFromHandleBuildCache(hwnd, &self.cache_req)
                .map_err(|e| OsError::Platform(format!("ElementFromHandleBuildCache failed: {e}")))?
        };
        let walker = unsafe {
            self.uia
                .ControlViewWalker()
                .map_err(|e| OsError::Platform(format!("ControlViewWalker failed: {e}")))?
        };

        self.snapshot_counter += 1;
        let snap_id = self.snapshot_counter;
        self.last_nodes.clear();

        let mut elements: Vec<UiElement> = Vec::with_capacity(opts.max_elements.min(256));
        let mut queue: VecDeque<(IUIAutomationElement, u8)> = VecDeque::new();
        queue.push_back((root, 0));

        let mut truncated = false;
        let mut visited: usize = 0;
        let max_visited: usize = 4500;
        let mut hash: u64 = 0xcbf29ce484222325;

        while let Some((el, depth)) = queue.pop_front() {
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
                if let Some((ui_el, rt_id)) = extract_interactive_element(&el, elements.len() as u32 + 1) {
                    // Hash role + name + quantized bounds for loop detection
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
                            element: el.clone(),
                            eref,
                            sensitive,
                        },
                    );
                    elements.push(ui_el);
                }
            }

            if depth < 28 {
                unsafe {
                    if let Ok(mut child) = walker.GetFirstChildElementBuildCache(&el, &self.cache_req) {
                        let mut siblings = 0usize;
                        loop {
                            queue.push_back((child.clone(), depth + 1));
                            siblings += 1;
                            if siblings >= 160 || Instant::now() >= deadline {
                                break;
                            }
                            match walker.GetNextSiblingElementBuildCache(&child, &self.cache_req) {
                                Ok(next) => child = next,
                                Err(_) => break,
                            }
                        }
                    }
                }
            }
        }

        // Detect BOTH pure non-DOM windows (games/VMs/RDP) AND hybrid chrome+canvas windows
        // (e.g. 2048/Figma/Photoshop/video players inside a browser where outer toolbars have UIA
        // nodes, while the central viewport interior has <= 3 interactive nodes!).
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

    /// Fast single-node pre-execution staleness check (< 2 ms, zero tree walk).
    pub fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError> {
        if handle.snapshot_id != self.snapshot_counter {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: "snapshot superseded".into(),
            });
        }
        let node = self
            .last_nodes
            .get(&handle.element_id)
            .ok_or(OsError::ElementNotFound(handle.element_id))?;

        unsafe {
            let enabled = node
                .element
                .CurrentIsEnabled()
                .map(|b| b.as_bool())
                .unwrap_or(false);
            if !enabled {
                return Err(OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: "element is now disabled or gone".into(),
                });
            }
            let rect = node
                .element
                .CurrentBoundingRectangle()
                .map_err(|_| OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: "element no longer has valid bounds".into(),
                })?;
            let live_bounds = Rect {
                x: rect.left,
                y: rect.top,
                w: (rect.right - rect.left).max(0),
                h: (rect.bottom - rect.top).max(0),
            };
            if !live_bounds.is_valid() {
                return Err(OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: "element collapsed to zero size".into(),
                });
            }

            // Chromium/Electron/WPF controls occasionally flip `CurrentIsOffscreen()` to true
            // even while having completely valid onscreen bounds; only reject if bounds are tiny/invalid.
            let offscreen = node
                .element
                .CurrentIsOffscreen()
                .map(|b| b.as_bool())
                .unwrap_or(false);
            if offscreen && (live_bounds.w < 4 || live_bounds.h < 4) {
                return Err(OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: "element moved offscreen".into(),
                });
            }

            let live_name = node
                .element
                .CurrentName()
                .map(|b| compact_name(&b.to_string()))
                .unwrap_or_default();
            let live_ct = node
                .element
                .CurrentControlType()
                .unwrap_or(UIA_CONTROLTYPE_ID(0));
            let live_role = resolve_live_role(&node.element, live_ct).to_string();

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
                        "label changed from '{}' to '{}'",
                        handle.expected_name, live_name
                    ),
                });
            }

            let drift = handle.expected_bounds.center_drift_px(live_bounds);
            if drift > tolerance_px {
                return Err(OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: format!("bounds center drifted {drift}px > {tolerance_px}px tolerance"),
                });
            }

            let live_sensitive = node
                .element
                .CurrentIsPassword()
                .map(|b| b.as_bool())
                .unwrap_or(node.sensitive);

            Ok(VerifyResult {
                live_bounds,
                live_name,
                live_role,
                drift_px: drift,
                sensitive: live_sensitive,
            })
        }
    }

    pub fn semantic_press(
        &self,
        snapshot_id: u64,
        element_id: u32,
        fallback_center: (i32, i32),
    ) -> Result<(), OsError> {
        self.ensure_target_focused();
        // Prefer a real physical pointer click whenever verified onscreen coordinates exist:
        // Chromium, Edge, Electron, React, and WinUI 3 controls frequently return S_OK from
        // `IUIAutomationInvokePattern::Invoke()` without focusing the window or triggering click handlers.
        if fallback_center.0 != 0 || fallback_center.1 != 0 {
            return input::pointer_click(
                fallback_center.0,
                fallback_center.1,
                eh_core::MouseButton::Left,
                1,
            );
        }
        if snapshot_id == self.snapshot_counter {
            if let Some(node) = self.last_nodes.get(&element_id) {
                unsafe {
                    if let Ok(inv) = node
                        .element
                        .GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                    {
                        if inv.Invoke().is_ok() {
                            return Ok(());
                        }
                    }
                    if let Ok(tog) = node
                        .element
                        .GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                    {
                        if tog.Toggle().is_ok() {
                            return Ok(());
                        }
                    }
                }
            }
        }
        input::pointer_click(fallback_center.0, fallback_center.1, eh_core::MouseButton::Left, 1)
    }

    pub fn semantic_set_value(
        &self,
        snapshot_id: u64,
        element_id: u32,
        fallback_center: (i32, i32),
        text: &str,
        submit: bool,
    ) -> Result<(), OsError> {
        self.ensure_target_focused();
        // Physical click + select-all + Unicode typing fires native AND React/Vue/Chromium
        // `onInput`/`onChange` handlers reliably, unlike UIA `ValuePattern::SetValue`.
        if fallback_center.0 != 0 || fallback_center.1 != 0 {
            input::pointer_click(
                fallback_center.0,
                fallback_center.1,
                eh_core::MouseButton::Left,
                1,
            )?;
            thread::sleep(Duration::from_millis(35));
            let _ = input::key_chord(&["ctrl".to_string(), "a".to_string()]);
            thread::sleep(Duration::from_millis(15));
            input::type_text(text)?;
            if submit {
                thread::sleep(Duration::from_millis(20));
                input::key_chord(&["enter".to_string()])?;
            }
            return Ok(());
        }

        let mut set_ok = false;
        if snapshot_id == self.snapshot_counter {
            if let Some(node) = self.last_nodes.get(&element_id) {
                unsafe {
                    let _ = node.element.SetFocus();
                    if let Ok(val) = node
                        .element
                        .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    {
                        if val.SetValue(&BSTR::from(text)).is_ok() {
                            set_ok = true;
                        }
                    }
                }
            }
        }
        if !set_ok {
            input::type_text(text)?;
        }
        if submit {
            thread::sleep(Duration::from_millis(20));
            input::key_chord(&["enter".to_string()])?;
        }
        Ok(())
    }

    pub fn focus_window(&self, window_id: &str) -> Result<(), OsError> {
        let hex = window_id
            .strip_prefix("win:0x")
            .ok_or_else(|| OsError::Platform(format!("invalid window id '{window_id}'")))?;
        let raw = usize::from_str_radix(hex, 16)
            .map_err(|_| OsError::Platform(format!("invalid window hwnd '{window_id}'")))?;
        let hwnd = HWND(raw as *mut _);
        unsafe {
            bring_hwnd_to_front(hwnd);
        }
        Ok(())
    }

    /// Enumerate all visible open top-level user desktop windows across monitors (excluding
    /// Event Horizon's own UI and Windows desktop/taskbar shell chrome).
    pub fn list_windows(&self) -> Vec<WindowInfo> {
        unsafe {
            enumerate_user_windows()
                .into_iter()
                .map(|w| w.info)
                .collect()
        }
    }

    /// Native Win32 window control (`Minimize`, `Maximize`, `Restore`, `Focus`, `Close`) targeting
    /// either the active user window (`target == None`) or the best matching open desktop window
    /// by process name / alias / window title (`target == Some("explorer")`).
    pub fn window_control(&self, op: WindowOp, target: Option<&str>) -> Result<(), OsError> {
        unsafe {
            let hwnd = if let Some(raw_q) = target.map(str::trim).filter(|s| !s.is_empty()) {
                find_matching_window(raw_q, op).ok_or_else(|| {
                    OsError::Platform(format!("no open window matching '{raw_q}'"))
                })?
            } else {
                find_target_foreground_hwnd().ok_or(OsError::NoActiveWindow)?
            };

            match op {
                WindowOp::Minimize => {
                    let _ = ShowWindowAsync(hwnd, SW_MINIMIZE);
                }
                WindowOp::Maximize => {
                    let _ = ShowWindowAsync(hwnd, SW_MAXIMIZE);
                    bring_hwnd_to_front(hwnd);
                }
                WindowOp::Restore => {
                    let _ = ShowWindowAsync(hwnd, SW_RESTORE);
                    bring_hwnd_to_front(hwnd);
                }
                WindowOp::Focus => {
                    if IsIconic(hwnd).as_bool() {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                        thread::sleep(Duration::from_millis(35));
                    }
                    if !bring_hwnd_to_front(hwnd) {
                        return Err(OsError::Platform(
                            "Windows blocked foreground focus transfer (target may be elevated)"
                                .into(),
                        ));
                    }
                }
                WindowOp::Close => {
                    let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
                }
            }
            Ok(())
        }
    }
}

#[allow(non_upper_case_globals)]
fn map_control_type(ct: UIA_CONTROLTYPE_ID) -> Option<&'static str> {
    match ct {
        UIA_ButtonControlTypeId | UIA_SplitButtonControlTypeId => Some("button"),
        UIA_EditControlTypeId => Some("textbox"),
        UIA_DocumentControlTypeId => Some("document"),
        UIA_TabItemControlTypeId => Some("tab"),
        UIA_MenuItemControlTypeId => Some("menuitem"),
        UIA_CheckBoxControlTypeId => Some("checkbox"),
        UIA_RadioButtonControlTypeId => Some("radio"),
        UIA_ComboBoxControlTypeId => Some("combobox"),
        UIA_HyperlinkControlTypeId => Some("link"),
        UIA_ListItemControlTypeId | UIA_DataItemControlTypeId => Some("listitem"),
        UIA_TreeItemControlTypeId => Some("treeitem"),
        UIA_SliderControlTypeId => Some("slider"),
        UIA_ScrollBarControlTypeId => Some("scrollbar"),
        _ => None,
    }
}

unsafe fn resolve_live_role(el: &IUIAutomationElement, ct: UIA_CONTROLTYPE_ID) -> &'static str {
    if let Some(r) = map_control_type(ct) {
        return r;
    }
    let can_toggle = el
        .GetCurrentPropertyValue(UIA_IsTogglePatternAvailablePropertyId)
        .ok()
        .and_then(|v| bool::try_from(&v).ok())
        .unwrap_or(false);
    if can_toggle {
        return "checkbox";
    }
    let can_value = el
        .GetCurrentPropertyValue(UIA_IsValuePatternAvailablePropertyId)
        .ok()
        .and_then(|v| bool::try_from(&v).ok())
        .unwrap_or(false);
    if can_value {
        return "textbox";
    }
    let can_invoke = el
        .GetCurrentPropertyValue(UIA_IsInvokePatternAvailablePropertyId)
        .ok()
        .and_then(|v| bool::try_from(&v).ok())
        .unwrap_or(false);
    if can_invoke {
        return "button";
    }
    "element"
}

fn extract_interactive_element(el: &IUIAutomationElement, id: u32) -> Option<(UiElement, String)> {
    unsafe {
        let ct = el.CachedControlType().ok()?;
        let mapped_role = map_control_type(ct);

        let can_invoke = el
            .GetCachedPropertyValue(UIA_IsInvokePatternAvailablePropertyId)
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false);
        let can_toggle = el
            .GetCachedPropertyValue(UIA_IsTogglePatternAvailablePropertyId)
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false);
        let can_value = el
            .GetCachedPropertyValue(UIA_IsValuePatternAvailablePropertyId)
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false);

        let role = match mapped_role {
            Some(r) => r,
            None => {
                // Capture custom React/WinUI3/Electron interactive controls that expose patterns
                if can_toggle {
                    "checkbox"
                } else if can_value {
                    "textbox"
                } else if can_invoke {
                    "button"
                } else {
                    return None;
                }
            }
        };

        let offscreen = el.CachedIsOffscreen().map(|b| b.as_bool()).unwrap_or(true);
        if offscreen {
            return None;
        }
        let enabled = el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(false);
        if !enabled {
            return None;
        }
        let rect = el.CachedBoundingRectangle().ok()?;
        let bounds = Rect {
            x: rect.left,
            y: rect.top,
            w: (rect.right - rect.left).max(0),
            h: (rect.bottom - rect.top).max(0),
        };
        if !bounds.is_valid() || bounds.w < 4 || bounds.h < 4 {
            return None;
        }

        let sensitive = el.CachedIsPassword().map(|b| b.as_bool()).unwrap_or(false);
        let focused = el
            .CachedHasKeyboardFocus()
            .map(|b| b.as_bool())
            .unwrap_or(false);

        let name = el
            .CachedName()
            .map(|b| compact_name(&b.to_string()))
            .unwrap_or_default();
        let auto_id = el
            .CachedAutomationId()
            .map(|b| b.to_string())
            .unwrap_or_default();

        // Skip unlabeled generic documents/scrollbars or giant custom container wrappers
        if name.is_empty()
            && (mapped_role.is_none() || matches!(role, "document" | "scrollbar" | "listitem"))
        {
            return None;
        }
        if mapped_role.is_none() && bounds.w > 900 && bounds.h > 400 {
            return None;
        }

        let mut actions = Vec::new();

        if can_invoke || matches!(role, "button" | "link" | "menuitem" | "tab") {
            actions.push("press".into());
        }
        if can_toggle || matches!(role, "checkbox" | "radio") {
            actions.push("toggle".into());
        }
        if (can_value || role == "textbox") && !sensitive {
            actions.push("set_value".into());
        }
        if actions.is_empty() {
            actions.push("focus".into());
        }

        let rt_id = format!("{}:{}:{}", ct.0, auto_id, id);
        Some((
            UiElement {
                id,
                role: role.to_string(),
                name,
                bounds,
                actions,
                focused,
                enabled,
                sensitive,
            },
            rt_id,
        ))
    }
}

fn compact_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let prefix: String = chars.by_ref().take(77).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

/// Return the foreground real user window, transparently skipping Event Horizon's own
/// Command Bar pill or HUD overlay if Windows focus briefly rests on them.
pub(crate) unsafe fn find_target_foreground_hwnd() -> Option<HWND> {
    let fg = GetForegroundWindow();
    if fg.0.is_null() {
        return None;
    }
    if !is_self_or_overlay_hwnd(fg) {
        return Some(fg);
    }

    // Walk Z-order downward from Event Horizon's pill to find the user's real active window underneath
    let mut cur = fg;
    for _ in 0..96 {
        let Ok(next) = GetWindow(cur, GW_HWNDNEXT) else {
            break;
        };
        if next.0.is_null() {
            break;
        }
        cur = next;
        if !IsWindowVisible(cur).as_bool() || IsIconic(cur).as_bool() {
            continue;
        }
        if is_self_or_overlay_hwnd(cur) {
            continue;
        }
        let ex_style = GetWindowLongW(cur, GWL_EXSTYLE) as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 || (ex_style & WS_EX_NOACTIVATE.0) != 0 {
            continue;
        }
        let mut rect = RECT::default();
        if GetWindowRect(cur, &mut rect).is_err() {
            continue;
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w < 100 || h < 80 {
            continue;
        }
        let title = read_window_title(cur);
        if title.is_empty() {
            continue;
        }
        return Some(cur);
    }

    Some(fg)
}

unsafe fn is_self_or_overlay_hwnd(hwnd: HWND) -> bool {
    let title = read_window_title(hwnd);
    if title == "Event Horizon Command Bar" || title == "Event Horizon HUD Overlay" {
        return true;
    }
    let mut pid: u32 = 0;
    GetWindowThreadProcessId(hwnd, Some(&mut pid));
    let (app, _) = query_process_name(pid);
    app.eq_ignore_ascii_case("event-horizon") || app.eq_ignore_ascii_case("ehd")
}

struct EnumeratedWindow {
    hwnd: HWND,
    class_name: String,
    minimized: bool,
    info: WindowInfo,
}

unsafe fn enumerate_user_windows() -> Vec<EnumeratedWindow> {
    let mut out: Vec<EnumeratedWindow> = Vec::with_capacity(24);
    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        if !IsWindowVisible(hwnd).as_bool() {
            return BOOL(1);
        }
        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 || (ex_style & WS_EX_NOACTIVATE.0) != 0 {
            return BOOL(1);
        }
        if is_self_or_overlay_hwnd(hwnd) {
            return BOOL(1);
        }
        let class_name = read_window_class(hwnd);
        if is_desktop_shell_class(&class_name) {
            return BOOL(1);
        }
        let title = read_window_title(hwnd);
        if title.trim().is_empty() {
            return BOOL(1);
        }
        let minimized = IsIconic(hwnd).as_bool();
        let mut rect = RECT::default();
        let _ = GetWindowRect(hwnd, &mut rect);
        let bounds = Rect {
            x: rect.left,
            y: rect.top,
            w: (rect.right - rect.left).max(0),
            h: (rect.bottom - rect.top).max(0),
        };
        if !minimized && (bounds.w < 80 || bounds.h < 60) {
            return BOOL(1);
        }
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let (app, is_elevated) = query_process_name(pid);

        // Never treat Program Manager / Desktop shell owned by explorer.exe as a File Explorer window
        if app.eq_ignore_ascii_case("explorer") && title.eq_ignore_ascii_case("Program Manager") {
            return BOOL(1);
        }

        let list = &mut *(lparam.0 as *mut Vec<EnumeratedWindow>);
        list.push(EnumeratedWindow {
            hwnd,
            class_name,
            minimized,
            info: WindowInfo {
                id: format!("win:0x{:x}", hwnd.0 as usize),
                pid,
                app,
                title,
                bounds,
                is_elevated,
            },
        });
        BOOL(1)
    }

    let _ = EnumWindows(Some(enum_cb), LPARAM((&mut out as *mut Vec<EnumeratedWindow>) as isize));
    out
}

unsafe fn find_matching_window(raw_query: &str, op: WindowOp) -> Option<HWND> {
    let q = raw_query
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("the ")
        .trim_end_matches(" window")
        .trim_end_matches(" app")
        .trim()
        .to_string();
    if q.is_empty() {
        return None;
    }

    // Known app-name -> process-stem / title hints
    let proc_aliases: &[&str] = match q.as_str() {
        "explorer" | "file explorer" | "files" => &["explorer"],
        "chrome" | "google chrome" | "browser" => &["chrome", "msedge", "firefox", "brave"],
        "edge" | "microsoft edge" => &["msedge"],
        "firefox" => &["firefox"],
        "brave" => &["brave"],
        "vs code" | "vscode" | "visual studio code" | "code" => &["code"],
        "terminal" | "windows terminal" | "console" => &["windowsterminal", "powershell", "pwsh", "cmd"],
        "powershell" => &["powershell", "pwsh", "windowsterminal"],
        "cmd" | "command prompt" => &["cmd", "windowsterminal"],
        "notepad" => &["notepad"],
        "calculator" | "calc" => &["calculatorapp", "calculator", "applicationframehost"],
        "settings" | "windows settings" => &["systemsettings", "applicationframehost"],
        "discord" => &["discord"],
        "spotify" => &["spotify"],
        "slack" => &["slack"],
        "steam" => &["steam", "steamwebhelper"],
        "paint" => &["mspaint"],
        "word" => &["winword"],
        "excel" => &["excel"],
        "powerpoint" => &["powerpnt"],
        "outlook" => &["olk", "outlook"],
        "obs" | "obs studio" => &["obs64", "obs"],
        "vlc" => &["vlc"],
        _ => &[],
    };

    let windows = enumerate_user_windows();
    let mut best: Option<(i32, HWND)> = None;

    for w in &windows {
        let app_lc = w.info.app.to_ascii_lowercase();
        let title_lc = w.info.title.to_ascii_lowercase();
        let mut score: i32 = 0;

        // Special high-precision match for File Explorer (`CabinetWClass`) so we never touch other shells
        if matches!(q.as_str(), "explorer" | "file explorer" | "files")
            && (w.class_name == "CabinetWClass" || w.class_name == "ExploreWClass")
        {
            score = 120;
        } else if app_lc == q {
            score = 100;
        } else if !proc_aliases.is_empty() && proc_aliases.iter().any(|&a| app_lc == a) {
            // For ApplicationFrameHost UWP apps (Calculator / Settings), verify title matches too!
            if app_lc == "applicationframehost" {
                if title_lc.contains(&q)
                    || (q == "calc" && title_lc.contains("calculator"))
                    || (q == "windows settings" && title_lc.contains("settings"))
                {
                    score = 105;
                }
            } else {
                score = 95;
            }
        } else if app_lc.contains(&q) && q.len() >= 3 {
            score = 80;
        } else if title_lc == q {
            score = 90;
        } else if title_lc.contains(&q) && q.len() >= 2 {
            score = 70;
        }

        if score == 0 {
            continue;
        }

        // Tie-break by window state relevant to the operation:
        // - Minimizing prefers a currently visible (non-minimized) window!
        // - Restoring prefers a currently minimized window!
        match op {
            WindowOp::Minimize if !w.minimized => score += 20,
            WindowOp::Restore if w.minimized => score += 20,
            _ => {}
        }

        if best.map(|(bs, _)| score > bs).unwrap_or(true) {
            best = Some((score, w.hwnd));
        }
    }

    best.map(|(_, hwnd)| hwnd)
}

/// Reliably transfer Windows 11 foreground focus from a background daemon (`ehd.exe`) to `hwnd`,
/// bypassing Windows' foreground-lock timeout via thread-input attach + `VK_MENU` unlock + topmost pulse.
unsafe fn bring_hwnd_to_front(hwnd: HWND) -> bool {
    if IsIconic(hwnd).as_bool() {
        let _ = ShowWindow(hwnd, SW_RESTORE);
        thread::sleep(Duration::from_millis(30));
    }
    let fg = GetForegroundWindow();
    if fg == hwnd {
        return true;
    }

    let cur_tid = GetCurrentThreadId();
    let fg_tid = if !fg.0.is_null() {
        GetWindowThreadProcessId(fg, None)
    } else {
        0
    };
    let target_tid = GetWindowThreadProcessId(hwnd, None);

    let att_fg =
        fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, true).as_bool();
    let att_tgt = target_tid != 0
        && target_tid != cur_tid
        && target_tid != fg_tid
        && AttachThreadInput(cur_tid, target_tid, true).as_bool();

    let _ = BringWindowToTop(hwnd);
    let _ = SetForegroundWindow(hwnd);

    if GetForegroundWindow() != hwnd {
        // Punch through Windows 11 foreground lock using a harmless Alt tap + momentary TOPMOST pulse
        let _ = input::key_chord(&["alt".to_string()]);
        let _ = SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = SetWindowPos(
            hwnd,
            HWND_NOTOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
    }

    if att_tgt {
        let _ = AttachThreadInput(cur_tid, target_tid, false);
    }
    if att_fg {
        let _ = AttachThreadInput(cur_tid, fg_tid, false);
    }

    thread::sleep(Duration::from_millis(25));
    GetForegroundWindow() == hwnd
}

fn is_desktop_shell_class(cls: &str) -> bool {
    matches!(
        cls,
        "Progman"
            | "WorkerW"
            | "Shell_TrayWnd"
            | "Shell_SecondaryTrayWnd"
            | "ForegroundStaging"
            | "ApplicationManager_DesktopShellWindow"
            | "Windows.UI.Core.CoreWindow"
            | "EdgeUiInputTopWndClass"
            | "MultitaskingViewFrame"
    )
}

unsafe fn read_window_class(hwnd: HWND) -> String {
    let mut buf = [0u16; 128];
    let n = GetClassNameW(hwnd, &mut buf);
    if n <= 0 {
        String::new()
    } else {
        String::from_utf16_lossy(&buf[..n as usize])
    }
}

unsafe fn read_window_title(hwnd: HWND) -> String {
    let len = GetWindowTextLengthW(hwnd);
    if len <= 0 {
        return String::new();
    }
    let mut buf = vec![0u16; (len + 1) as usize];
    let n = GetWindowTextW(hwnd, &mut buf);
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}

unsafe fn query_process_name(pid: u32) -> (String, bool) {
    if pid == 0 {
        return ("unknown".into(), false);
    }
    match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
        Ok(handle) => {
            let mut buf = vec![0u16; 260];
            let mut size = buf.len() as u32;
            let name = if QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                windows::core::PWSTR(buf.as_mut_ptr()),
                &mut size,
            )
            .is_ok()
            {
                let full = String::from_utf16_lossy(&buf[..size as usize]);
                std::path::Path::new(&full)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            } else {
                format!("pid:{pid}")
            };
            let _ = CloseHandle(handle);
            (name, false)
        }
        Err(_) => (format!("pid:{pid}"), true), // Access denied typically indicates elevated target
    }
}
