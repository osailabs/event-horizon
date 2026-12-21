//! Cross-OS `OsBackend` contract, 16x9 tiled perceptual frame-delta hashing, and OS shims.

pub mod frame_diff;
pub mod mock;
#[cfg(windows)]
pub mod windows;
#[cfg(target_os = "linux")]
pub mod linux;

use std::time::Duration;

use eh_core::{
    DirtyTileMask, ElementRef, MouseButton, OsCapabilities, Rect, ScrollUnit, UiSnapshot,
    WindowInfo, WindowOp,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OsError {
    #[error("no active foreground window found (desktop may be locked or headless session)")]
    NoActiveWindow,
    #[error("accessibility snapshot timed out after {0} ms")]
    Timeout(u64),
    #[error("stale element #{element_id}: {reason}")]
    StaleElement { element_id: u32, reason: String },
    #[error("element #{0} not found in cached snapshot")]
    ElementNotFound(u32),
    #[error("excluded app '{0}' blocked by privacy policy")]
    ExcludedApp(String),
    #[error("elevated target window blocked by UIPI (run ehd elevated or switch windows)")]
    ElevatedTargetBlocked,
    #[error("platform error: {0}")]
    Platform(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiScope {
    ActiveWindow,
}

#[derive(Debug, Clone)]
pub struct SnapshotOpts {
    pub max_elements: usize,
    pub timeout: Duration,
    pub excluded_apps: Vec<String>,
}

impl Default for SnapshotOpts {
    fn default() -> Self {
        Self {
            max_elements: 200,
            timeout: Duration::from_millis(150),
            excluded_apps: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureTarget {
    ActiveWindow,
    PrimaryScreen,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub bounds: Rect,
    pub frame_hash: u64,
    pub dirty_mask: DirtyTileMask,
    /// BGRA8 raw pixel buffer (empty when `CaptureResult::Unchanged`).
    pub bgra: Vec<u8>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub enum CaptureResult {
    Unchanged {
        width: u32,
        height: u32,
        frame_hash: u64,
        elapsed_ms: f64,
    },
    Changed(CapturedFrame),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyResult {
    pub live_bounds: Rect,
    pub live_name: String,
    pub live_role: String,
    pub drift_px: i32,
    pub sensitive: bool,
}

#[derive(Debug, Clone)]
pub enum LowLevelEvent {
    SemanticPress {
        snapshot_id: u64,
        element_id: u32,
        fallback_center: (i32, i32),
    },
    SemanticSetValue {
        snapshot_id: u64,
        element_id: u32,
        fallback_center: (i32, i32),
        text: String,
        submit: bool,
    },
    PointerClick {
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    },
    PointerMove {
        x: i32,
        y: i32,
    },
    PointerMoveRel {
        dx: i32,
        dy: i32,
    },
    PointerDrag {
        from_x: i32,
        from_y: i32,
        to_x: i32,
        to_y: i32,
        button: MouseButton,
        duration_ms: u32,
    },
    Scroll {
        dx: i32,
        dy: i32,
        unit: ScrollUnit,
        at: Option<(i32, i32)>,
        modifiers: Vec<String>,
    },
    KeyChord {
        keys: Vec<String>,
    },
    KeyHold {
        keys: Vec<String>,
        hold_ms: u32,
    },
    TypeText {
        text: String,
    },
    FocusWindow {
        window_id: String,
    },
    WindowControl {
        op: WindowOp,
        target: Option<String>,
    },
    LaunchApp {
        query: String,
    },
}

/// Core synchronous-friendly cross-OS trait executed on a dedicated OS worker thread.
pub trait OsBackend: Send {
    fn capabilities(&self) -> OsCapabilities;

    fn active_window(&self) -> Result<WindowInfo, OsError>;

    fn snapshot_ui(&mut self, scope: UiScope, opts: &SnapshotOpts) -> Result<UiSnapshot, OsError>;

    fn lookup_element_ref(
        &self,
        snapshot_id: u64,
        element_id: u32,
    ) -> Result<ElementRef, OsError>;

    fn capture_frame(
        &mut self,
        target: CaptureTarget,
        since_hash: Option<u64>,
    ) -> Result<CaptureResult, OsError>;

    fn verify_element(
        &self,
        handle: &ElementRef,
        tolerance_px: i32,
    ) -> Result<VerifyResult, OsError>;

    fn inject(&mut self, event: LowLevelEvent) -> Result<(), OsError>;

    fn release_all_inputs(&mut self) -> Result<(), OsError>;

    /// Return the current physical desktop mouse cursor coordinates, if supported by the OS backend.
    fn cursor_position(&self) -> Option<(i32, i32)> {
        None
    }

    /// Enumerate visible open top-level desktop windows (excluding Event Horizon's own UI).
    fn list_windows(&self) -> Vec<WindowInfo> {
        Vec::new()
    }

    /// Return human-readable installed desktop app names for Whistle ASR vocabulary biasing.
    fn installed_app_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Resolve a visible screen point (e.g. GNOME Shell dock button or window center) for
    /// focusing a window by query so the agent cursor can swoop visually to it as it focuses.
    fn resolve_focus_target(&self, _query: &str) -> Option<(i32, i32)> {
        None
    }
}

/// Create the default native `OsBackend` for the current platform.
pub fn create_default_backend() -> Result<Box<dyn OsBackend>, OsError> {
    #[cfg(windows)]
    {
        Ok(Box::new(windows::WindowsBackend::new()?))
    }
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux::LinuxBackend::new()?))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(Box::new(mock::MockOsBackend::new()))
    }
}
