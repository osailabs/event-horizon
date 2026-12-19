//! Local ring-buffer flight recorder for "feel" calibration telemetry.
//!
//! Off-by-default to disk for privacy; computes live p50/p95/p99 latency histograms,
//! tier hit rates, stale-element rates, and outcome counts for `eh-cli stats`.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use eh_core::RiskClass;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceOutcome {
    Ok,
    DryRun,
    AwaitingConfirm,
    UserCorrected,
    Aborted,
    Stale,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionTrace {
    pub ts_unix_ms: u64,
    pub action_kind: String,
    pub tier: u8,
    pub confidence: f32,
    pub risk: RiskClass,
    pub dry_run: bool,
    pub stale_retried: bool,
    pub outcome: TraceOutcome,
    pub dom_ms: f64,
    pub verify_ms: f64,
    pub inject_ms: f64,
    pub total_ms: f64,
}

impl ActionTrace {
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LatencySummary {
    pub count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryStats {
    pub total_actions: usize,
    pub ok_count: usize,
    pub dry_run_count: usize,
    pub awaiting_confirm_count: usize,
    pub stale_retry_count: usize,
    pub aborted_count: usize,
    pub error_count: usize,
    pub total_latency: LatencySummary,
    pub verify_latency: LatencySummary,
    pub inject_latency: LatencySummary,
}

pub struct FlightRecorder {
    capacity: usize,
    ring: VecDeque<ActionTrace>,
    jsonl_path: Option<PathBuf>,
}

impl FlightRecorder {
    pub fn new(capacity: usize, jsonl_path: Option<PathBuf>) -> Self {
        let cap = capacity.max(16);
        Self {
            capacity: cap,
            ring: VecDeque::with_capacity(cap),
            jsonl_path,
        }
    }

    pub fn record(&mut self, trace: ActionTrace) {
        if let Some(ref path) = self.jsonl_path {
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
                if let Ok(line) = serde_json::to_string(&trace) {
                    let _ = writeln!(file, "{line}");
                }
            }
        }
        if self.ring.len() == self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(trace);
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    pub fn stats(&self) -> TelemetryStats {
        let mut s = TelemetryStats {
            total_actions: self.ring.len(),
            ..Default::default()
        };
        let mut total_ms = Vec::with_capacity(self.ring.len());
        let mut verify_ms = Vec::with_capacity(self.ring.len());
        let mut inject_ms = Vec::with_capacity(self.ring.len());

        for t in &self.ring {
            match t.outcome {
                TraceOutcome::Ok => s.ok_count += 1,
                TraceOutcome::DryRun => s.dry_run_count += 1,
                TraceOutcome::AwaitingConfirm => s.awaiting_confirm_count += 1,
                TraceOutcome::Aborted => s.aborted_count += 1,
                TraceOutcome::Error | TraceOutcome::Stale => s.error_count += 1,
                TraceOutcome::UserCorrected => {}
            }
            if t.stale_retried {
                s.stale_retry_count += 1;
            }
            total_ms.push(t.total_ms);
            if t.verify_ms > 0.0 {
                verify_ms.push(t.verify_ms);
            }
            if t.inject_ms > 0.0 {
                inject_ms.push(t.inject_ms);
            }
        }

        s.total_latency = summarize(&mut total_ms);
        s.verify_latency = summarize(&mut verify_ms);
        s.inject_latency = summarize(&mut inject_ms);
        s
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize(vals: &mut [f64]) -> LatencySummary {
    if vals.is_empty() {
        return LatencySummary::default();
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    LatencySummary {
        count: vals.len(),
        p50_ms: (percentile(vals, 0.50) * 100.0).round() / 100.0,
        p95_ms: (percentile(vals, 0.95) * 100.0).round() / 100.0,
        p99_ms: (percentile(vals, 0.99) * 100.0).round() / 100.0,
        max_ms: (*vals.last().unwrap_or(&0.0) * 100.0).round() / 100.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_caps_and_computes_percentiles() {
        let mut rec = FlightRecorder::new(16, None);
        for i in 1..=20 {
            rec.record(ActionTrace {
                ts_unix_ms: i,
                action_kind: "press".into(),
                tier: 0,
                confidence: 1.0,
                risk: RiskClass::Reversible,
                dry_run: false,
                stale_retried: i % 5 == 0,
                outcome: TraceOutcome::Ok,
                dom_ms: 5.0,
                verify_ms: 1.5,
                inject_ms: i as f64,
                total_ms: i as f64 + 2.0,
            });
        }
        assert_eq!(rec.len(), 16);
        let st = rec.stats();
        assert_eq!(st.total_actions, 16);
        assert_eq!(st.ok_count, 16);
        assert!(st.total_latency.p50_ms >= 14.0);
        assert!(st.total_latency.p95_ms >= 20.0);
    }
}
