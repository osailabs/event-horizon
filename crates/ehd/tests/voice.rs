//! Offline end-to-end ASR check using the installed model and a mock desktop.
//! Set EH_VOICE_SAMPLES to a directory containing mono signed 16-bit little-endian
//! 16 kHz clips named after the expected transcript (e.g. "scroll-down.pcm").

use std::path::Path;
use std::time::Instant;

use eh_audio::{VadEvent, VoiceActivityDetector, SAMPLE_RATE};
use eh_control::Controller;
use eh_core::{Action, ControlMode, EventHorizonConfig, VisionFallbackMode};
use eh_os::mock::MockOsBackend;
use eh_overlay::NoopOverlay;
use eh_proto::SessionStartParams;

#[test]
#[ignore = "requires installed English voice models and EH_VOICE_SAMPLES"]
fn transcribes_spoken_commands() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut cfg = EventHorizonConfig::default();
    cfg.voice.tinyasr_dir = root.join("models/tinyasr").display().to_string();
    cfg.voice.cactus_dir = root.join("models/cactus").display().to_string();
    cfg.safety.dry_run = true;
    let mut ctrl = Controller::with_overlay(
        Box::new(MockOsBackend::new()),
        Box::new(NoopOverlay::new(cfg.overlay.clone())),
        cfg,
    );
    let status = ctrl.voice_status(false, None);
    assert!(status.tinyasr_loaded, "{:?}", status.error);
    assert!(ctrl
        .transcribe_voice_audio(&vec![0.0; SAMPLE_RATE])
        .unwrap()
        .is_empty());

    let samples = std::env::var_os("EH_VOICE_SAMPLES").expect("set EH_VOICE_SAMPLES");
    let mut checked = 0;
    let mut failures = Vec::new();
    for entry in std::fs::read_dir(samples).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("pcm") {
            continue;
        }
        let expected = path
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .replace('-', " ");
        if expected == "stop" {
            let (session, _) = ctrl.start_guided_session(SessionStartParams {
                mode: ControlMode::Guided,
                prompt: "Open settings".into(),
                max_steps: Some(2),
                vision_mode: Some(VisionFallbackMode::Off),
                allow_live: false,
            });
            assert!(session.active);
        }
        let bytes = std::fs::read(&path).unwrap();
        let mut pcm = vec![0.0; SAMPLE_RATE / 4];
        pcm.extend(
            bytes
                .chunks_exact(2)
                .map(|v| i16::from_le_bytes([v[0], v[1]]) as f32 / 32768.0),
        );
        pcm.resize(pcm.len() + SAMPLE_RATE, 0.0);
        let mut vad = VoiceActivityDetector::new(Default::default());
        let mut partials = Vec::new();
        let mut result = String::new();
        for event in vad.push_samples(&pcm) {
            match event {
                VadEvent::SpeechStart => ctrl.barge_in(),
                VadEvent::SpeechChunk(chunk) => {
                    ctrl.handle_voice_stream_chunk(&chunk);
                    let ui = ctrl.build_ui_state(true, true, 0.5, None, &Default::default());
                    let text = format!("{} {}", ui.live_transcript, ui.live_pending);
                    if !text.trim().is_empty() {
                        partials.push(text.trim().to_owned());
                    }
                }
                VadEvent::SpeechCancelled => ctrl.reset_voice_stream(),
                VadEvent::UtteranceComplete(audio) => {
                    if expected == "stop" {
                        assert!(
                            !ctrl.has_active_guided_session(),
                            "live stop must interrupt before final decoding"
                        );
                    }
                    ctrl.reset_voice_stream();
                    let started = Instant::now();
                    result = if expected == "click number 3" {
                        let route = ctrl.process_voice_audio(&audio, false, false).unwrap();
                        assert!(matches!(
                            route.actions.as_slice(),
                            [Action::Press { element_id: 3, .. }]
                        ));
                        route.transcript
                    } else {
                        ctrl.transcribe_voice_audio(&audio).unwrap()
                    };
                    eprintln!(
                        "{expected} -> {result:?} in {:?}, live {partials:?}",
                        started.elapsed()
                    );
                }
            }
        }
        if partials.is_empty() || !result.eq_ignore_ascii_case(&expected) {
            failures.push(expected);
        }
        checked += 1;
    }
    assert!(checked > 0, "no PCM clips found");
    assert!(failures.is_empty(), "failed samples {failures:?}");
}
