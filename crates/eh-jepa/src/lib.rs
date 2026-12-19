//! Thin Event Horizon screen-perception adapter over `osailabs/SIAN` (`sian-rt`).
//!
//! When `osailabs/SIAN` is pulled in as a submodule and a `.sian` checkpoint is configured,
//! `SianBackend` plugs into `ScreenPerception` to supply fast CPU state/blocker flags (`H1`),
//! latency-hidden post-action verification (`H2`), and `<15`-token Needle visual tags (`H4`).

use eh_core::DirtyTileMask;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenVisualState {
    pub app_archetype: String,
    pub active_flags: Vec<String>,
    pub safety_blocker_detected: bool,
    pub dom_opaque_visual: bool,
    pub needle_tag: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyOutcome {
    OkExpected,
    NoOp,
    StillLoading,
    UnexpectedModalOrBlocker,
    ErrorState,
    Unavailable,
}

pub trait ScreenPerception: Send {
    fn is_loaded(&self) -> bool;

    fn classify_frame(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        dirty_mask: DirtyTileMask,
    ) -> ScreenVisualState;
}

/// Phase 0 no-op stub used when no `.sian` weights are loaded yet (0 MB RAM/VRAM).
#[derive(Default)]
pub struct DisabledPerception;

impl ScreenPerception for DisabledPerception {
    fn is_loaded(&self) -> bool {
        false
    }

    fn classify_frame(
        &mut self,
        _bgra: &[u8],
        _width: u32,
        _height: u32,
        _dirty_mask: DirtyTileMask,
    ) -> ScreenVisualState {
        ScreenVisualState {
            app_archetype: "unknown".into(),
            active_flags: Vec::new(),
            safety_blocker_detected: false,
            dom_opaque_visual: false,
            needle_tag: "[VIS disabled]".into(),
            elapsed_ms: 0.0,
        }
    }
}
