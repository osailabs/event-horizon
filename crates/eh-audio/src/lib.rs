//! Native 16 kHz mono microphone capture over `cpal` (WASAPI / CoreAudio / ALSA)
//! with a lock-free SPSC ring buffer and adaptive Voice Activity Detector (VAD).

pub mod vad;

use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, Sample, SampleFormat, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use thiserror::Error;

pub use crate::vad::{VadConfig, VadEvent, VoiceActivityDetector, SAMPLE_RATE};

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("no audio input microphone found")]
    NoInputDevice,
    #[error("audio device '{0}' not found")]
    DeviceNotFound(String),
    #[error("audio backend error: {0}")]
    Backend(String),
}

/// List available OS microphone input device names.
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    devices
        .filter_map(|d| d.name().ok())
        .collect()
}

fn select_input_device(name_hint: Option<&str>) -> Result<(Device, String), AudioError> {
    let host = cpal::default_host();
    if let Some(hint) = name_hint {
        let hint_lc = hint.trim().to_ascii_lowercase();
        if !hint_lc.is_empty() {
            let devices = host
                .input_devices()
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            for dev in devices {
                if let Ok(name) = dev.name() {
                    if name.to_ascii_lowercase().contains(&hint_lc) {
                        return Ok((dev, name));
                    }
                }
            }
            return Err(AudioError::DeviceNotFound(hint.to_string()));
        }
    }
    let dev = host.default_input_device().ok_or(AudioError::NoInputDevice)?;
    let name = dev.name().unwrap_or_else(|_| "Default Microphone".into());
    Ok((dev, name))
}

/// Zero-allocation streaming downsampler from native device `(src_rate, channels)` to `16 kHz` mono.
pub struct MonoResampler16k {
    ratio: f64,
    phase: f64,
    prev_sample: f32,
    channels: usize,
}

impl MonoResampler16k {
    pub fn new(src_rate: u32, channels: u16) -> Self {
        Self {
            ratio: (src_rate.max(1) as f64) / (SAMPLE_RATE as f64),
            phase: 0.0,
            prev_sample: 0.0,
            channels: (channels.max(1)) as usize,
        }
    }

    /// Mix down interleaved frames to mono and linearly resample into `prod` without allocating.
    pub fn push_interleaved(&mut self, interleaved: &[f32], prod: &mut HeapProd<f32>) {
        let ch = self.channels;
        let inv_ch = 1.0f32 / (ch as f32);
        for frame in interleaved.chunks_exact(ch) {
            let mono = if ch == 1 {
                frame[0]
            } else {
                frame.iter().copied().sum::<f32>() * inv_ch
            };
            while self.phase < 1.0 {
                let t = self.phase as f32;
                let y = self.prev_sample + (mono - self.prev_sample) * t;
                let _ = prod.try_push(y.clamp(-1.0, 1.0));
                self.phase += self.ratio;
            }
            self.phase -= 1.0;
            self.prev_sample = mono;
        }
    }
}

/// Live OS microphone stream writing 16 kHz mono `f32` PCM into a lock-free SPSC ring buffer.
pub struct AudioCapture {
    _stream: Stream,
    pub device_name: String,
    pub native_sample_rate: u32,
    pub native_channels: u16,
    consumer: HeapCons<f32>,
}

impl AudioCapture {
    pub fn start(device_hint: Option<&str>) -> Result<Self, AudioError> {
        let (device, device_name) = select_input_device(device_hint)?;
        let supported = device
            .default_input_config()
            .map_err(|e| AudioError::Backend(format!("default_input_config failed: {e}")))?;

        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let native_sample_rate = config.sample_rate.0;
        let native_channels = config.channels;

        // 4 seconds of lock-free 16 kHz float32 ring capacity
        let rb = HeapRb::<f32>::new(SAMPLE_RATE * 4);
        let (mut prod, cons) = rb.split();
        let mut resampler = MonoResampler16k::new(native_sample_rate, native_channels);
        let err_fn = |err| tracing::warn!(error = %err, "Audio input stream callback error");

        let stream = match sample_format {
            SampleFormat::F32 => device
                .build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        resampler.push_interleaved(data, &mut prod);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| AudioError::Backend(e.to_string()))?,
            SampleFormat::I16 => {
                let mut scratch = Vec::with_capacity(4096);
                device
                    .build_input_stream(
                        &config,
                        move |data: &[i16], _| {
                            scratch.clear();
                            scratch.extend(data.iter().map(|&s| s.to_sample::<f32>()));
                            resampler.push_interleaved(&scratch, &mut prod);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(e.to_string()))?
            }
            SampleFormat::U16 => {
                let mut scratch = Vec::with_capacity(4096);
                device
                    .build_input_stream(
                        &config,
                        move |data: &[u16], _| {
                            scratch.clear();
                            scratch.extend(data.iter().map(|&s| s.to_sample::<f32>()));
                            resampler.push_interleaved(&scratch, &mut prod);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(e.to_string()))?
            }
            other => {
                return Err(AudioError::Backend(format!(
                    "unsupported input sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| AudioError::Backend(format!("stream.play failed: {e}")))?;

        tracing::info!(
            device = %device_name,
            native_sample_rate,
            native_channels,
            "16 kHz mono microphone capture started"
        );

        Ok(Self {
            _stream: stream,
            device_name,
            native_sample_rate,
            native_channels,
            consumer: cons,
        })
    }

    /// Drain all currently buffered 16 kHz mono samples into `out`.
    pub fn drain_into(&mut self, out: &mut Vec<f32>) -> usize {
        let mut n = 0;
        while let Some(s) = self.consumer.try_pop() {
            out.push(s);
            n += 1;
        }
        n
    }
}

/// Record a fixed duration (ms) of 16 kHz mono PCM from the microphone (for Tier 0 reflex enrollment).
pub fn record_fixed_pcm(duration_ms: u64, device_hint: Option<&str>) -> Result<Vec<f32>, AudioError> {
    let dur_ms = duration_ms.clamp(300, 5000);
    let mut cap = AudioCapture::start(device_hint)?;
    let target = (SAMPLE_RATE as u64 * dur_ms / 1000) as usize;
    let mut pcm = Vec::with_capacity(target + 1024);
    let deadline = Instant::now() + Duration::from_millis(dur_ms + 300);

    while pcm.len() < target && Instant::now() < deadline {
        cap.drain_into(&mut pcm);
        std::thread::sleep(Duration::from_millis(10));
    }
    pcm.truncate(target);
    Ok(pcm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_48k_stereo_to_16k_mono_preserves_sample_count_and_level() {
        let rb = HeapRb::<f32>::new(4096);
        let (mut prod, mut cons) = rb.split();
        let mut rs = MonoResampler16k::new(48_000, 2);

        // 480 stereo frames (10 ms at 48 kHz) with constant value 0.5 -> ~160 samples at 16 kHz
        let input = vec![0.5f32; 480 * 2];
        rs.push_interleaved(&input, &mut prod);

        let mut out = Vec::new();
        while let Some(s) = cons.try_pop() {
            out.push(s);
        }
        assert!((out.len() as isize - 160).abs() <= 2, "got {} samples", out.len());
        assert!((out[80] - 0.5).abs() < 1e-4);
    }
}
