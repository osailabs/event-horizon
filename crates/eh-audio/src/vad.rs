//! Adaptive RMS Voice Activity Detector (VAD) with pre-speech lookback ring, dual-threshold
//! hysteresis, & barge-in onset.
//!
//! Designed for natural computer-use voice driving:
//! - Emits `VadEvent::SpeechStart` on onset so active action queues can immediately barge-in.
//! - Prepends `160 ms` of pre-roll audio so initial consonants ("click", "tab", "stop") never clip.
//! - Uses a lower continuation threshold while speaking so soft syllables/consonants don't cut off.
//! - Finalizes an utterance after `endpoint_ms` (`750 ms` default) of trailing silence.

use std::collections::VecDeque;

pub const SAMPLE_RATE: usize = 16_000;
const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz
const PREROLL_FRAMES: usize = 12; // 240 ms lookback so soft initial consonants ("f", "s", "th") never clip
const KEEP_TRAILING_SILENCE_FRAMES: usize = 10; // Keep ~200 ms trailing padding for ASR
const STREAM_CHUNK_SAMPLES: usize = 3_840; // 240 ms incremental streaming chunk for live Whistle transcript
const MAX_UTTERANCE_SAMPLES: usize = SAMPLE_RATE * 30; // 30 s hard cap

#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Trailing silence duration (ms) before emitting `UtteranceComplete`.
    pub endpoint_ms: u64,
    /// Minimum RMS speech floor (`0.005..0.05` typical depending on mic gain).
    pub min_rms: f32,
    /// Minimum voiced duration (ms) to filter transient clicks/keyboard taps.
    pub min_speech_ms: u64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            endpoint_ms: 750,
            min_rms: 0.012,
            min_speech_ms: 140,
        }
    }
}

#[derive(Debug, Clone)]
pub enum VadEvent {
    /// Voice onset detected — trigger barge-in / listening HUD indicator immediately.
    SpeechStart,
    /// Incremental 16 kHz audio chunk (~240 ms) emitted while speaking for real-time streaming ASR display.
    SpeechChunk(Vec<f32>),
    /// Speech onset turned out to be a short transient noise/click (below `min_speech_ms`).
    SpeechCancelled,
    /// Completed speech utterance (16 kHz mono float32 in `[-1.0, 1.0]`).
    UtteranceComplete(Vec<f32>),
}

pub struct VoiceActivityDetector {
    cfg: VadConfig,
    pending: Vec<f32>,
    preroll: VecDeque<Vec<f32>>,
    in_speech: bool,
    voiced_frames: usize,
    silent_frames: usize,
    noise_floor_rms: f32,
    smoothed_level: f32,
    stream_cursor: usize,
    utterance: Vec<f32>,
}

impl VoiceActivityDetector {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            noise_floor_rms: (cfg.min_rms * 0.5).max(0.002),
            smoothed_level: 0.0,
            stream_cursor: 0,
            cfg,
            pending: Vec::with_capacity(FRAME_SAMPLES * 2),
            preroll: VecDeque::with_capacity(PREROLL_FRAMES + 1),
            in_speech: false,
            voiced_frames: 0,
            silent_frames: 0,
            utterance: Vec::with_capacity(SAMPLE_RATE * 2),
        }
    }

    pub fn update_config(&mut self, cfg: VadConfig) {
        self.cfg = cfg;
    }

    pub fn is_speaking(&self) -> bool {
        self.in_speech
    }

    /// Smoothed normalized microphone level in `0.0..=1.0` for live Skydive audio waveform bars.
    pub fn smoothed_level(&self) -> f32 {
        self.smoothed_level
    }

    /// Push arbitrary chunks of 16 kHz mono `f32` PCM and collect any VAD state transitions.
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        let mut events = Vec::new();
        self.pending.extend_from_slice(samples);

        while self.pending.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending.drain(..FRAME_SAMPLES).collect();
            self.process_frame(frame, &mut events);
        }
        events
    }

    /// Force-flush any in-progress utterance (e.g. push-to-talk key release or stop).
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.in_speech {
            return None;
        }
        let min_frames = (self.cfg.min_speech_ms / 20).max(2) as usize;
        let valid = self.voiced_frames >= min_frames;
        let pcm = std::mem::take(&mut self.utterance);
        self.in_speech = false;
        self.voiced_frames = 0;
        self.silent_frames = 0;
        self.stream_cursor = 0;
        if valid && !pcm.is_empty() {
            Some(pcm)
        } else {
            None
        }
    }

    fn process_frame(&mut self, frame: Vec<f32>, events: &mut Vec<VadEvent>) {
        let rms = frame_rms(&frame);
        let onset_threshold = self.cfg.min_rms.max(self.noise_floor_rms * 2.6);
        // Dual-threshold hysteresis: once speech has started, keep holding on softer
        // syllables, consonants, and trailing words instead of counting them as silence.
        let continue_threshold = (self.cfg.min_rms * 0.55)
            .max(self.noise_floor_rms * 1.55)
            .min(onset_threshold);
        let active_threshold = if self.in_speech {
            continue_threshold
        } else {
            onset_threshold
        };
        let is_voiced = rms >= active_threshold;

        // Perceptually scaled mic level (0..1) with fast attack and smooth release
        let target_lvl = ((rms / (onset_threshold * 4.0).max(0.04)).sqrt()).clamp(0.0, 1.0);
        if target_lvl > self.smoothed_level {
            self.smoothed_level = self.smoothed_level * 0.35 + target_lvl * 0.65;
        } else {
            self.smoothed_level = self.smoothed_level * 0.80 + target_lvl * 0.20;
        }

        if !self.in_speech {
            if is_voiced {
                self.in_speech = true;
                self.voiced_frames = 1;
                self.silent_frames = 0;
                self.stream_cursor = 0;
                self.utterance.clear();
                for pre in self.preroll.drain(..) {
                    self.utterance.extend_from_slice(&pre);
                }
                self.utterance.extend_from_slice(&frame);
                events.push(VadEvent::SpeechStart);
            } else {
                // Smoothly track ambient room noise floor during silence
                self.noise_floor_rms = (self.noise_floor_rms * 0.96 + rms * 0.04).clamp(0.001, 0.04);
                if self.preroll.len() >= PREROLL_FRAMES {
                    self.preroll.pop_front();
                }
                self.preroll.push_back(frame);
            }
            return;
        }

        // Currently inside speech
        self.utterance.extend_from_slice(&frame);
        if is_voiced {
            self.voiced_frames += 1;
            self.silent_frames = 0;
        } else {
            self.silent_frames += 1;
        }

        let endpoint_frames = (self.cfg.endpoint_ms / 20).max(4) as usize;
        let min_frames = (self.cfg.min_speech_ms / 20).max(2) as usize;

        if self.silent_frames >= endpoint_frames || self.utterance.len() >= MAX_UTTERANCE_SAMPLES {
            let valid = self.voiced_frames >= min_frames;
            let trailing_silent = self.silent_frames;
            let mut pcm = std::mem::take(&mut self.utterance);
            self.in_speech = false;
            self.voiced_frames = 0;
            self.silent_frames = 0;
            self.stream_cursor = 0;
            if valid {
                // Trim excess dead air beyond ~200 ms so longer pause tolerances keep ASR snappy.
                if trailing_silent > KEEP_TRAILING_SILENCE_FRAMES {
                    let trim_samples =
                        (trailing_silent - KEEP_TRAILING_SILENCE_FRAMES) * FRAME_SAMPLES;
                    if pcm.len() > trim_samples + FRAME_SAMPLES * min_frames {
                        let new_len = pcm.len() - trim_samples;
                        pcm.truncate(new_len);
                    }
                }
                normalize_speech_gain(&mut pcm);
                events.push(VadEvent::UtteranceComplete(pcm));
            } else {
                events.push(VadEvent::SpeechCancelled);
            }
            return;
        }

        // Emit incremental chunk every ~240 ms while actively speaking for live streaming ASR preview
        if self.voiced_frames >= 3 && self.utterance.len().saturating_sub(self.stream_cursor) >= STREAM_CHUNK_SAMPLES {
            let chunk = self.utterance[self.stream_cursor..].to_vec();
            self.stream_cursor = self.utterance.len();
            events.push(VadEvent::SpeechChunk(chunk));
        }
    }
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
    (sum_sq / frame.len() as f32).sqrt()
}

/// Remove DC offset and gently normalize low-gain microphone speech up toward a clean `-4 dBFS`
/// target peak (capped at `8x` gain) so Whistle ASR receives consistent SNR without amplifying silence.
fn normalize_speech_gain(pcm: &mut [f32]) {
    if pcm.is_empty() {
        return;
    }
    let mean: f32 = pcm.iter().copied().sum::<f32>() / pcm.len() as f32;
    let mut peak = 0.0f32;
    for s in pcm.iter_mut() {
        *s -= mean;
        peak = peak.max(s.abs());
    }
    if peak < 0.008 || peak >= 0.65 {
        return;
    }
    let gain = (0.65 / peak).min(8.0);
    for s in pcm.iter_mut() {
        *s = (*s * gain).clamp(-0.98, 0.98);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_segments_speech_with_preroll_and_ignores_transient_clicks() {
        let mut vad = VoiceActivityDetector::new(VadConfig {
            endpoint_ms: 200,
            min_rms: 0.02,
            min_speech_ms: 120,
        });

        // 200 ms of quiet ambient noise
        let quiet = vec![0.002f32; 3200];
        assert!(vad.push_samples(&quiet).is_empty());

        // Single 20 ms keyboard click spike -> starts speech, then fails min_speech_ms when silence returns
        let click = vec![0.15f32; 320];
        let ev_click = vad.push_samples(&click);
        assert!(matches!(ev_click.as_slice(), [VadEvent::SpeechStart]));
        let ev_after_click = vad.push_samples(&vec![0.001f32; 4000]);
        assert!(
            !ev_after_click
                .iter()
                .any(|e| matches!(e, VadEvent::UtteranceComplete(_))),
            "short 20ms click should not emit an utterance"
        );

        // Real 400 ms spoken command followed by 240 ms silence -> emits SpeechStart + UtteranceComplete
        let speech: Vec<f32> = (0..6400)
            .map(|i| (i as f32 * 0.12).sin() * 0.18)
            .collect();
        let ev1 = vad.push_samples(&speech);
        assert!(ev1.iter().any(|e| matches!(e, VadEvent::SpeechStart)));

        let tail_silence = vec![0.001f32; 4000];
        let ev2 = vad.push_samples(&tail_silence);
        let utt = ev2.into_iter().find_map(|e| match e {
            VadEvent::UtteranceComplete(pcm) => Some(pcm),
            _ => None,
        });
        let pcm = utt.expect("expected finalized utterance");
        // Must include preroll + speech + endpoint tail (> 6400 samples)
        assert!(pcm.len() > 6400);
    }

    #[test]
    fn hysteresis_and_longer_endpoint_survive_mid_sentence_pauses() {
        let mut vad = VoiceActivityDetector::new(VadConfig {
            endpoint_ms: 750,
            min_rms: 0.015,
            min_speech_ms: 120,
        });

        // Quiet ambient floor
        assert!(vad.push_samples(&vec![0.002f32; 3200]).is_empty());

        // First clause: 300 ms clear speech
        let speech1: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 0.14).sin() * 0.12)
            .collect();
        let ev1 = vad.push_samples(&speech1);
        assert!(ev1.iter().any(|e| matches!(e, VadEvent::SpeechStart)));
        assert!(!ev1.iter().any(|e| matches!(e, VadEvent::UtteranceComplete(_))));

        // Soft trailing syllable (RMS ~0.010, below 0.015 onset but above 0.00825 continuation!)
        let soft: Vec<f32> = (0..3200)
            .map(|i| (i as f32 * 0.11).sin() * 0.014)
            .collect();
        let ev_soft = vad.push_samples(&soft);
        assert!(!ev_soft.iter().any(|e| matches!(e, VadEvent::UtteranceComplete(_))));
        assert!(vad.is_speaking());

        // Natural 400 ms pause mid-sentence — must NOT cut the user off!
        let mid_pause = vec![0.001f32; 6400];
        let ev_pause = vad.push_samples(&mid_pause);
        assert!(!ev_pause.iter().any(|e| matches!(e, VadEvent::UtteranceComplete(_))));
        assert!(vad.is_speaking());

        // Second clause: 300 ms speech followed by 800 ms final silence -> completes cleanly
        let speech2: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 0.16).sin() * 0.14)
            .collect();
        let ev2 = vad.push_samples(&speech2);
        assert!(!ev2.iter().any(|e| matches!(e, VadEvent::UtteranceComplete(_))));

        let final_silence = vec![0.001f32; 12800]; // 800 ms
        let ev_end = vad.push_samples(&final_silence);
        let utt = ev_end.into_iter().find_map(|e| match e {
            VadEvent::UtteranceComplete(pcm) => Some(pcm),
            _ => None,
        });
        assert!(utt.is_some(), "expected utterance to finalize after 800ms trailing silence");
    }
}
