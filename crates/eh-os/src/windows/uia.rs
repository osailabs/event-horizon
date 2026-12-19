//! Windows `UIAutomationCore` COM accessibility walker, `#N` indexer, staleness verifier, and semantic invoker.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use eh_core::{ElementRef, Rect, UiElement, UiSnapshot, WindowInfo};
use windows::core::BSTR;
use windows::Win32::Foundation::{CloseHandle, HWND, RECT};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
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
    GetForegroundWindow, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
    GetWindowThreadProcessId, SetForegroundWindow,
};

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
            let hwnd = GetForegroundWindow();
            if hwnd.0.is_null() {
                return Err(OsError::NoActiveWindow);
            }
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
        let max_visited: usize = 2000;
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

            if depth < 16 {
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
            let offscreen = node
                .element
                .CurrentIsOffscreen()
                .map(|b| b.as_bool())
                .unwrap_or(true);
            if offscreen {
                return Err(OsError::StaleElement {
                    element_id: handle.element_id,
                    reason: "element moved offscreen".into(),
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

            let live_name = node
                .element
                .CurrentName()
                .map(|b| compact_name(&b.to_string()))
                .unwrap_or_default();
            let live_ct = node
                .element
                .CurrentControlType()
                .unwrap_or(UIA_CONTROLTYPE_ID(0));
            let live_role = map_control_type(live_ct).unwrap_or("element").to_string();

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
            input::pointer_click(fallback_center.0, fallback_center.1, eh_core::MouseButton::Left, 1)?;
            input::type_text(text)?;
        }
        if submit {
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
            let _ = SetForegroundWindow(hwnd);
        }
        Ok(())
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

fn extract_interactive_element(el: &IUIAutomationElement, id: u32) -> Option<(UiElement, String)> {
    unsafe {
        let ct = el.CachedControlType().ok()?;
        let role = map_control_type(ct)?;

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

        // Skip unlabeled generic documents/scrollbars with no name
        if name.is_empty() && matches!(role, "document" | "scrollbar" | "listitem") {
            return None;
        }

        let mut actions = Vec::new();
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
