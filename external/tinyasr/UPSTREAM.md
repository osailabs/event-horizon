# TinyASR runtime

This directory contains the unmodified Rust sources, Cargo manifest, README and Apache 2.0 license from [dkaraush/tinyasr at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84). This revision includes contextual phrase biasing and the single-language API. Vendoring just the Rust crate avoids fetching the upstream model repository during a build.

To update, copy `src/`, `Cargo.toml`, `LICENSE` and `README.md` from a reviewed revision and update this reference. Check the separate [Hugging Face asset catalog](../../crates/eh-core/src/tinyasr.rs) for model format compatibility.

The desktop installer downloads the selected weights separately. [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) provides the language packs and [Silero VAD](https://github.com/snakers4/silero-vad/blob/master/LICENSE) provides the speech detector.
