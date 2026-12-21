//! Deterministic mock `OsBackend` for unit and state-machine testing without OS side effects.

use eh_core::{
    ElementRef, OsCapabilities, Rect, UiElement, UiSnapshot, WindowInfo,
};

use crate::frame_diff::TiledFrameSignature;
use crate::{
    CaptureResult, CaptureTarget, CapturedFrame, LowLevelEvent, OsBackend, OsError, SnapshotOpts,
    UiScope, VerifyResult,
};

pub struct MockOsBackend {
    pub window: WindowInfo,
    pub elements: Vec<UiElement>,
    pub snapshot_counter: u64,
    pub injected: Vec<LowLevelEvent>,
    pub release_count: u32,
    pub simulate_drift_px: i32,
    pub simulate_renamed_to: Option<String>,
    last_frame_sig: Option<TiledFrameSignature>,
}

impl Default for MockOsBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockOsBackend {
    pub fn new() -> Self {
        Self {
            window: WindowInfo {
                id: "mock:0x1000".into(),
                pid: 1234,
                app: "Code".into(),
                title: "event-horizon — Visual Studio Code".into(),
                bounds: Rect {
                    x: 0,
                    y: 0,
                    w: 1920,
                    h: 1080,
                },
                is_elevated: false,
            },
            elements: vec![
                UiElement {
                    id: 1,
                    role: "button".into(),
                    name: "Explorer".into(),
                    bounds: Rect {
                        x: 0,
                        y: 48,
                        w: 48,
                        h: 48,
                    },
                    actions: vec!["press".into()],
                    focused: false,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 2,
                    role: "textbox".into(),
                    name: "Search".into(),
                    bounds: Rect {
                        x: 56,
                        y: 80,
                        w: 220,
                        h: 26,
                    },
                    actions: vec!["focus".into(), "set_value".into()],
                    focused: true,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 3,
                    role: "button".into(),
                    name: "Delete Repository Permanently".into(),
                    bounds: Rect {
                        x: 300,
                        y: 400,
                        w: 180,
                        h: 34,
                    },
                    actions: vec!["press".into()],
                    focused: false,
                    enabled: true,
                    sensitive: false,
                },
                UiElement {
                    id: 4,
                    role: "textbox".into(),
                    name: "Password".into(),
                    bounds: Rect {
                        x: 56,
                        y: 120,
                        w: 220,
                        h: 26,
                    },
                    actions: vec!["focus".into()],
                    focused: false,
                    enabled: true,
                    sensitive: true,
                },
            ],
            snapshot_counter: 0,
            injected: Vec::new(),
            release_count: 0,
            simulate_drift_px: 0,
            simulate_renamed_to: None,
            last_frame_sig: None,
        }
    }
}

impl OsBackend for MockOsBackend {
    fn capabilities(&self) -> OsCapabilities {
        OsCapabilities {
            platform: "mock".into(),
            uia_dom: true,
            screen_capture: true,
            input_injection: true,
            global_kill_switch: true,
            per_monitor_dpi: true,
            elevated_process: false,
            notes: vec!["Deterministic test mock backend".into()],
        }
    }

    fn active_window(&self) -> Result<WindowInfo, OsError> {
        Ok(self.window.clone())
    }

    fn snapshot_ui(&mut self, _scope: UiScope, opts: &SnapshotOpts) -> Result<UiSnapshot, OsError> {
        for ex in &opts.excluded_apps {
            if self.window.app.eq_ignore_ascii_case(ex) {
                return Err(OsError::ExcludedApp(self.window.app.clone()));
            }
        }
        self.snapshot_counter += 1;
        let els: Vec<UiElement> = self
            .elements
            .iter()
            .take(opts.max_elements)
            .cloned()
            .collect();
        let dom_opaque = els.len() < 3 && self.window.bounds.area() > 200_000;
        Ok(UiSnapshot {
            snapshot_id: self.snapshot_counter,
            window: self.window.clone(),
            elements: els,
            truncated: self.elements.len() > opts.max_elements,
            dom_opaque,
            hash: format!("mock-hash-{}", self.snapshot_counter),
            elapsed_ms: 0.2,
        })
    }

    fn lookup_element_ref(
        &self,
        snapshot_id: u64,
        element_id: u32,
    ) -> Result<ElementRef, OsError> {
        if snapshot_id != self.snapshot_counter {
            return Err(OsError::StaleElement {
                element_id,
                reason: format!(
                    "snapshot {} superseded by {}",
                    snapshot_id, self.snapshot_counter
                ),
            });
        }
        let el = self
            .elements
            .iter()
            .find(|e| e.id == element_id)
            .ok_or(OsError::ElementNotFound(element_id))?;
        Ok(ElementRef {
            snapshot_id,
            element_id,
            runtime_id: format!("mock-rt-{element_id}"),
            expected_role: el.role.clone(),
            expected_name: el.name.clone(),
            expected_bounds: el.bounds,
        })
    }

    fn capture_frame(
        &mut self,
        _target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError> {
        let bgra = vec![0u8; 512 * 288 * 4];
        let sig = TiledFrameSignature::from_bgra(&bgra, 512, 288);
        let dirty_mask = sig.diff(self.last_frame_sig.as_ref(), self.window.bounds);
        let hash = sig.frame_hash;
        self.last_frame_sig = Some(sig);

        if since_hash == Some(hash) && dirty_mask.dirty_count == 0 {
            return Ok(CaptureResult::Unchanged {
                width: 512,
                height: 288,
                frame_hash: hash,
                elapsed_ms: 0.1,
            });
        }
        Ok(CaptureResult::Changed(CapturedFrame {
            width: 512,
            height: 288,
            bounds: self.window.bounds,
            frame_hash: hash,
            dirty_mask,
            bgra,
            elapsed_ms: 0.4,
        }))
    }

    fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError> {
        let el = self
            .elements
            .iter()
            .find(|e| e.id == handle.element_id)
            .ok_or(OsError::ElementNotFound(handle.element_id))?;

        let live_name = self
            .simulate_renamed_to
            .clone()
            .unwrap_or_else(|| el.name.clone());
        if live_name != handle.expected_name {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: format!(
                    "label changed from '{}' to '{}'",
                    handle.expected_name, live_name
                ),
            });
        }
        let live_bounds = Rect {
            x: el.bounds.x + self.simulate_drift_px,
            y: el.bounds.y,
            w: el.bounds.w,
            h: el.bounds.h,
        };
        let drift = handle.expected_bounds.center_drift_px(live_bounds);
        if drift > tolerance_px {
            return Err(OsError::StaleElement {
                element_id: handle.element_id,
                reason: format!("bounds drifted {drift}px (max {tolerance_px}px)"),
            });
        }

        Ok(VerifyResult {
            live_bounds,
            live_name,
            live_role: el.role.clone(),
            drift_px: drift,
            sensitive: el.sensitive,
        })
    }

    fn inject(&mut self, event: LowLevelEvent) -> Result<(), OsError> {
        self.injected.push(event);
        Ok(())
    }

    fn release_all_inputs(&mut self) -> Result<(), OsError> {
        self.release_count += 1;
        Ok(())
    }

    fn cursor_position(&self) -> Option<(i32, i32)> {
        Some((640, 360))
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        vec![self.window.clone()]
    }
}
