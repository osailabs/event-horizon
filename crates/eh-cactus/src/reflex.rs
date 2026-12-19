//! Tier 0 `80 ms` Whistle speech-embedding reflex matcher (Sakoe-Chiba banded cosine DTW).
//!
//! Matches short spoken reflex commands ("stop", "down", "up", "back", "click", "enter", "undo")
//! directly against enrolled `T x 512` Whistle encoder frame embeddings without running a text
//! decoder or LLM.

use std::path::Path;

use serde::{Deserialize, Serialize};

pub const WHISTLE_EMBED_DIM: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrolledReflex {
    pub command: String,
    /// Sequence of L2-normalized 512-dim Whistle 80 ms frame embeddings.
    pub frames: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct ReflexMatch {
    pub command: String,
    pub similarity: f32,
}

/// Convert a flat `T * 512` Whistle embedding buffer into L2-normalized `80 ms` frame vectors.
pub fn split_and_normalize_frames(flat: &[f32]) -> Vec<Vec<f32>> {
    flat.chunks_exact(WHISTLE_EMBED_DIM)
        .map(|chunk| {
            let norm = chunk.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > 1e-8 {
                chunk.iter().map(|&v| v / norm).collect()
            } else {
                vec![0.0; WHISTLE_EMBED_DIM]
            }
        })
        .collect()
}

/// Fast Sakoe-Chiba banded cosine DTW similarity in `[0.0, 1.0]` between two normalized frame sequences.
pub fn dtw_cosine_similarity(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return 0.0;
    }
    // Reject wildly mismatched utterance lengths (> 2.2x duration difference)
    let ratio = (n.max(m) as f32) / (n.min(m) as f32);
    if ratio > 2.2 {
        return 0.0;
    }

    let band = ((n as isize - m as isize).abs() + 4).max(3) as usize;
    let inf = f32::INFINITY;
    let mut prev = vec![inf; m + 1];
    let mut curr = vec![inf; m + 1];
    prev[0] = 0.0;

    for i in 1..=n {
        curr.fill(inf);
        let j_start = i.saturating_sub(band).max(1);
        let j_end = (i + band).min(m);
        let fa = &a[i - 1];
        for j in j_start..=j_end {
            let fb = &b[j - 1];
            let dot: f32 = fa.iter().zip(fb.iter()).map(|(&x, &y)| x * y).sum();
            let cost = (1.0 - dot.clamp(-1.0, 1.0)).max(0.0);
            let best_prev = prev[j].min(curr[j - 1]).min(prev[j - 1]);
            curr[j] = cost + best_prev;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let total_cost = prev[m];
    if !total_cost.is_finite() {
        return 0.0;
    }
    let avg_cost = total_cost / (n.max(m) as f32);
    (1.0 - avg_cost).clamp(0.0, 1.0)
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ReflexLibrary {
    pub templates: Vec<EnrolledReflex>,
}

impl ReflexLibrary {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    pub fn enroll(&mut self, command: String, flat_embeddings: &[f32]) -> usize {
        let frames = split_and_normalize_frames(flat_embeddings);
        let count = frames.len();
        if count == 0 {
            return 0;
        }
        // Keep up to 3 samples per command for speaker robustness
        let same = self
            .templates
            .iter()
            .filter(|t| t.command.eq_ignore_ascii_case(&command))
            .count();
        if same >= 3 {
            if let Some(pos) = self
                .templates
                .iter()
                .position(|t| t.command.eq_ignore_ascii_case(&command))
            {
                self.templates.remove(pos);
            }
        }
        self.templates.push(EnrolledReflex { command, frames });
        count
    }

    pub fn enrolled_commands(&self) -> Vec<String> {
        let mut out: Vec<String> = self.templates.iter().map(|t| t.command.clone()).collect();
        out.sort();
        out.dedup();
        out
    }

    pub fn match_utterance(&self, flat_embeddings: &[f32], threshold: f32) -> Option<ReflexMatch> {
        if self.templates.is_empty() || flat_embeddings.len() < WHISTLE_EMBED_DIM {
            return None;
        }
        let query = split_and_normalize_frames(flat_embeddings);
        let mut best: Option<ReflexMatch> = None;

        for tmpl in &self.templates {
            let sim = dtw_cosine_similarity(&query, &tmpl.frames);
            if sim >= threshold {
                if best.as_ref().map(|b| sim > b.similarity).unwrap_or(true) {
                    best = Some(ReflexMatch {
                        command: tmpl.command.clone(),
                        similarity: sim,
                    });
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_seq(seed: u64, frames: usize) -> Vec<f32> {
        let mut flat = Vec::with_capacity(frames * WHISTLE_EMBED_DIM);
        for t in 0..frames {
            for d in 0..WHISTLE_EMBED_DIM {
                let mut x = seed
                    .wrapping_mul(0x9e3779b97f4a7c15)
                    .wrapping_add((t as u64).wrapping_mul(0xbf58476d1ce4e5b9))
                    .wrapping_add((d as u64).wrapping_mul(0x94d049bb133111eb));
                x ^= x >> 30;
                x = x.wrapping_mul(0xbf58476d1ce4e5b9);
                x ^= x >> 27;
                let v = ((x & 0xffff) as f32 / 32768.0) - 1.0;
                flat.push(v);
            }
        }
        flat
    }

    #[test]
    fn dtw_reflex_matches_time_warped_enrollment_and_rejects_unrelated() {
        let mut lib = ReflexLibrary::default();
        let stop_6 = synthetic_seq(1, 6);
        let down_6 = synthetic_seq(2, 6);
        lib.enroll("stop".into(), &stop_6);
        lib.enroll("scroll down".into(), &down_6);

        // Exact match scores ~1.0
        let m1 = lib.match_utterance(&stop_6, 0.84).unwrap();
        assert_eq!(m1.command, "stop");
        assert!(m1.similarity > 0.99);

        // Time-warped slower utterance (frame 2 & frame 4 stretched -> 8 frames) still matches cleanly
        let mut warped = Vec::with_capacity(8 * WHISTLE_EMBED_DIM);
        for idx in [0, 1, 2, 2, 3, 4, 4, 5] {
            warped.extend_from_slice(&stop_6[idx * WHISTLE_EMBED_DIM..(idx + 1) * WHISTLE_EMBED_DIM]);
        }
        let m2 = lib.match_utterance(&warped, 0.84).unwrap();
        assert_eq!(m2.command, "stop");
        assert!(m2.similarity > 0.95);

        // Unrelated seed does not falsely trigger
        let unrelated = synthetic_seq(999, 6);
        assert!(lib.match_utterance(&unrelated, 0.84).is_none());
    }
}
