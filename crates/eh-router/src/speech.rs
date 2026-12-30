//! Telegram TinyASR. The live session is for display and barge-in only.
//! The VAD delivers a separate, gain-normalized utterance for the final command.

use std::io::Read;
use std::path::Path;

use eh_core::{tinyasr as catalog, VoiceConfig};
use flate2::read::GzDecoder;
use tinyasr::{
    Event, Files, Models, Session, Transcription, Word, DEFAULT_BEAM, DEFAULT_CONTEXT_SCORE,
};

use super::normalize_asr_proper_nouns;

// Give the encoder left context for abrupt one-word commands ("stop").
// Feed silence immediately, without waiting for additional mic samples.
const LEAD_IN: &[f32] = &[0.0; tinyasr::SAMPLE_RATE as usize / 5];

type Live<'m> = Option<Session<'m>>;

// A session borrows the weights across microphone callbacks. Keep both on the
// daemon worker and drop the session before releasing or replacing the weights.
self_cell::self_cell! {
    struct Decoder {
        owner: Models,
        #[not_covariant]
        dependent: Live,
    }
}

pub struct Recognizer {
    decoder: Decoder,
    language: String,
    committed: String,
}

fn unpack(dir: &Path, asset: catalog::Asset) -> Result<Vec<u8>, String> {
    let bytes = asset.read_verified(&dir.join(asset.name))?;
    let mut data = Vec::new();
    GzDecoder::new(&bytes[..])
        .read_to_end(&mut data)
        .map_err(|e| format!("Cannot decompress {}: {e}", asset.name))?;
    Ok(data)
}

impl Recognizer {
    pub fn load(cfg: &VoiceConfig) -> Result<Self, String> {
        let dir = Path::new(&cfg.tinyasr_dir);
        let (pack, language) = catalog::resolve(&cfg.language)?;
        let mut models = Models::load(Files {
            asr: &unpack(dir, pack)?,
            vad: &unpack(dir, catalog::VAD)?,
        })?;
        models.set_threads(cfg.threads.clamp(1, 32) as usize);
        Transcription::new(&models, language, DEFAULT_BEAM)?;
        tracing::info!(language, pack = pack.name, "TinyASR loaded");
        Ok(Self {
            decoder: Decoder::new(models, |_| None),
            language: language.to_owned(),
            committed: String::new(),
        })
    }

    pub fn transcribe(&self, pcm: &[f32], terms: &[String]) -> Result<String, String> {
        let mut pass =
            Transcription::new(self.decoder.borrow_owner(), &self.language, DEFAULT_BEAM)?;
        pass.set_context_phrases(&phrases(terms), DEFAULT_CONTEXT_SCORE);
        pass.push(LEAD_IN);
        pass.push(pcm);
        pass.finish();
        let mut text = String::new();
        append(&mut text, pass.flatten());
        // TinyASR closes sentences automatically. Exact commands such as
        // "confirm" and application names must not acquire a trailing period.
        Ok(normalize_asr_proper_nouns(
            text.trim_end_matches(['.', '?', '!']),
        ))
    }

    pub fn push(
        &mut self,
        pcm: &[f32],
        terms: &[String],
    ) -> Result<Option<(String, String)>, String> {
        let events = self.decoder.with_dependent_mut(|models, live| {
            if live.is_none() {
                let mut session = Session::new(models, &self.language, Default::default())?;
                session.set_context_phrases(&phrases(terms), DEFAULT_CONTEXT_SCORE);
                session.push(LEAD_IN);
                *live = Some(session);
            }
            Ok::<_, String>(live.as_mut().unwrap().push(pcm))
        })?;
        Ok(update_partial(&mut self.committed, events))
    }

    pub fn reset(&mut self) {
        // A cancelled stream must never commit text. Completed utterances use
        // the full-context pass above, including the last short audio chunk.
        self.decoder.with_dependent_mut(|_, live| *live = None);
        self.committed.clear();
    }
}

fn phrases(terms: &[String]) -> Vec<&str> {
    terms.iter().map(String::as_str).collect()
}

fn append(text: &mut String, words: impl IntoIterator<Item = Word>) {
    for word in words {
        if !word.join && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
}

fn update_partial(committed: &mut String, events: Vec<Event>) -> Option<(String, String)> {
    let mut changed = false;
    let mut partial = None;
    for event in events {
        match event {
            Event::Commit(words) => append(committed, words),
            Event::Replace(words) => {
                committed.clear();
                append(committed, words);
            }
            Event::Partial { open, tail } => {
                partial = Some((open, tail));
                continue;
            }
            Event::Eou { .. } => continue,
        }
        changed = true;
        partial = None;
    }
    if !changed && partial.is_none() {
        return None;
    }
    let mut shown = committed.clone();
    let mut pending = String::new();
    if let Some((open, tail)) = partial {
        append(&mut shown, open);
        append(&mut pending, tail);
    }
    Some((
        normalize_asr_proper_nouns(&shown),
        normalize_asr_proper_nouns(&pending),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> Word {
        Word {
            text: text.into(),
            join,
            start: 0.0,
            end: 0.1,
        }
    }

    #[test]
    fn revisions_replace_open_words_and_keep_commits() {
        let mut committed = String::new();
        let partial = |tail| Event::Partial {
            open: vec![word("Open", false)],
            tail: vec![word(tail, false)],
        };
        let events = vec![
            Event::Commit(vec![word("Go", false), word(".", true)]),
            partial("file"),
        ];
        assert_eq!(
            update_partial(&mut committed, events),
            Some(("Go. Open".into(), "file".into()))
        );
        assert_eq!(
            update_partial(&mut committed, vec![partial("firefox")]),
            Some(("Go. Open".into(), "Firefox".into()))
        );
        assert_eq!(update_partial(&mut committed, vec![]), None);
        let events = vec![Event::Replace(vec![word("Done", false)])];
        assert_eq!(
            update_partial(&mut committed, events),
            Some(("Done".into(), String::new()))
        );
    }
}
