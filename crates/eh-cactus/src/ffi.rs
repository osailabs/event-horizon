//! Dynamic C-ABI bindings for Cactus 4.2+ (`libcactus.dll` / `libcactus.so` / `libcactus.dylib`).
//!
//! Matches upstream `cactus.h` verbatim so we can load the prebuilt native CPU runtime
//! with zero C++ toolchain coupling and cleanly degrade if the binary is absent.

use std::ffi::{c_char, c_float, c_int, c_uchar, c_ulonglong, CStr, CString};
use std::path::Path;

use libloading::Library;
use thiserror::Error;

pub const CACTUS_TEXT: i32 = 1;
pub const CACTUS_SPEECH: i32 = 2;
pub const CACTUS_VISION: i32 = 4;

#[derive(Debug, Error)]
pub enum CactusFfiError {
    #[error("failed loading cactus library at '{path}': {source}")]
    LoadLibrary {
        path: String,
        source: libloading::Error,
    },
    #[error("missing symbol '{symbol}' in cactus library: {source}")]
    MissingSymbol {
        symbol: &'static str,
        source: libloading::Error,
    },
    #[error("cactus C API error ({code}): {message}")]
    ApiError { code: i32, message: String },
    #[error("invalid UTF-8/NUL string argument")]
    InvalidString,
}

type FnLoad = unsafe extern "C" fn(*const c_uchar, c_ulonglong) -> c_int;
type FnModels = unsafe extern "C" fn() -> c_int;
type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnInit = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> c_int;
type FnComplete =
    unsafe extern "C" fn(*const c_char, *const c_float, c_int, c_int, *mut c_char, c_int) -> c_int;
type FnSetAudio = unsafe extern "C" fn(*const c_char, *const c_char, c_int);
type FnSetThreads = unsafe extern "C" fn(c_int);
type FnReset = unsafe extern "C" fn();
type FnTranscribe = unsafe extern "C" fn(
    *const c_float,
    c_int,
    *const c_char,
    *const c_char,
    c_int,
    *mut c_char,
    c_int,
) -> c_int;
type FnStreamProcess = unsafe extern "C" fn(
    *const c_float,
    c_int,
    *const c_char,
    *const c_char,
    *mut c_char,
    c_int,
) -> c_int;
type FnStreamStop = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
type FnEmbed =
    unsafe extern "C" fn(*const c_char, *const c_float, c_int, *mut c_float, c_int) -> c_int;

/// Dynamically loaded Cactus C-ABI function table.
///
/// The upstream Cactus C runtime holds process-global model state, so all calls MUST be
/// serialized by the owning `Mutex` in `CactusEngine`.
pub struct CactusLib {
    _lib: Library,
    load: FnLoad,
    models: FnModels,
    last_error: FnLastError,
    init: FnInit,
    complete: FnComplete,
    set_audio: FnSetAudio,
    set_threads: FnSetThreads,
    reset: FnReset,
    transcribe: FnTranscribe,
    stream_process: FnStreamProcess,
    stream_stop: FnStreamStop,
    embed: FnEmbed,
}

unsafe impl Send for CactusLib {}

impl CactusLib {
    pub fn open(path: &Path) -> Result<Self, CactusFfiError> {
        unsafe {
            let lib = Library::new(path).map_err(|source| CactusFfiError::LoadLibrary {
                path: path.display().to_string(),
                source,
            })?;

            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let s: libloading::Symbol<'_, $ty> =
                        lib.get($name).map_err(|source| CactusFfiError::MissingSymbol {
                            symbol: std::str::from_utf8($name).unwrap_or("?"),
                            source,
                        })?;
                    *s
                }};
            }

            let load = sym!(b"cactus_load\0", FnLoad);
            let models = sym!(b"cactus_models\0", FnModels);
            let last_error = sym!(b"cactus_last_error\0", FnLastError);
            let init = sym!(b"cactus_init\0", FnInit);
            let complete = sym!(b"cactus_complete\0", FnComplete);
            let set_audio = sym!(b"cactus_set_audio\0", FnSetAudio);
            let set_threads = sym!(b"cactus_set_threads\0", FnSetThreads);
            let reset = sym!(b"cactus_reset\0", FnReset);
            let transcribe = sym!(b"cactus_transcribe\0", FnTranscribe);
            let stream_process = sym!(b"cactus_stream_transcribe_process\0", FnStreamProcess);
            let stream_stop = sym!(b"cactus_stream_transcribe_stop\0", FnStreamStop);
            let embed = sym!(b"cactus_embed\0", FnEmbed);

            Ok(Self {
                _lib: lib,
                load,
                models,
                last_error,
                init,
                complete,
                set_audio,
                set_threads,
                reset,
                transcribe,
                stream_process,
                stream_stop,
                embed,
            })
        }
    }

    pub fn last_error_str(&self) -> String {
        unsafe {
            let ptr = (self.last_error)();
            if ptr.is_null() {
                return String::new();
            }
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    pub fn set_threads(&self, threads: i32) {
        unsafe { (self.set_threads)(threads.max(1)) };
    }

    pub fn models_mask(&self) -> i32 {
        unsafe { (self.models)() }
    }

    pub fn load_cact(&self, bytes: &[u8]) -> Result<(), CactusFfiError> {
        let rc = unsafe { (self.load)(bytes.as_ptr(), bytes.len() as c_ulonglong) };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(())
    }

    pub fn init(
        &self,
        system_prompt: &str,
        tools_json: &str,
        tool_index_path: Option<&str>,
    ) -> Result<i32, CactusFfiError> {
        let c_sys = CString::new(system_prompt).map_err(|_| CactusFfiError::InvalidString)?;
        let c_tools = CString::new(tools_json).map_err(|_| CactusFfiError::InvalidString)?;
        let c_idx = match tool_index_path {
            Some(p) => Some(CString::new(p).map_err(|_| CactusFfiError::InvalidString)?),
            None => None,
        };
        let rc = unsafe {
            (self.init)(
                c_sys.as_ptr(),
                c_tools.as_ptr(),
                c_idx.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
            )
        };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(rc)
    }

    pub fn reset(&self) {
        unsafe { (self.reset)() };
    }

    pub fn set_audio(&self, language: Option<&str>, keywords: Option<&str>, word_timestamps: bool) {
        let c_lang = language.and_then(|s| CString::new(s).ok());
        let c_kw = keywords.and_then(|s| CString::new(s).ok());
        unsafe {
            (self.set_audio)(
                c_lang.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                c_kw.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                if word_timestamps { 1 } else { 0 },
            );
        }
    }

    pub fn complete_text(
        &self,
        input: &str,
        max_new_tokens: i32,
        out_buf: &mut [u8],
    ) -> Result<String, CactusFfiError> {
        let c_in = CString::new(input).map_err(|_| CactusFfiError::InvalidString)?;
        let rc = unsafe {
            (self.complete)(
                c_in.as_ptr(),
                std::ptr::null(),
                0,
                max_new_tokens,
                out_buf.as_mut_ptr() as *mut c_char,
                out_buf.len() as c_int,
            )
        };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(c_buf_to_string(out_buf))
    }

    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        keywords: Option<&str>,
        word_timestamps: bool,
        out_buf: &mut [u8],
    ) -> Result<String, CactusFfiError> {
        if pcm_16k.is_empty() {
            return Ok(r#"{"text":"","language":"","ttft_ms":0.0,"decode_tps":0.0}"#.into());
        }
        let c_lang = language.and_then(|s| if s.is_empty() { None } else { CString::new(s).ok() });
        let c_kw = keywords.and_then(|s| if s.is_empty() { None } else { CString::new(s).ok() });
        let rc = unsafe {
            (self.transcribe)(
                pcm_16k.as_ptr(),
                pcm_16k.len() as c_int,
                c_lang.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                c_kw.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                if word_timestamps { 1 } else { 0 },
                out_buf.as_mut_ptr() as *mut c_char,
                out_buf.len() as c_int,
            )
        };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(c_buf_to_string(out_buf))
    }

    pub fn stream_transcribe_process(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
        keywords: Option<&str>,
        out_buf: &mut [u8],
    ) -> Result<String, CactusFfiError> {
        if pcm_16k.is_empty() {
            return Ok(r#"{"text":"","pending":""}"#.into());
        }
        let c_lang = language.and_then(|s| if s.is_empty() { None } else { CString::new(s).ok() });
        let c_kw = keywords.and_then(|s| if s.is_empty() { None } else { CString::new(s).ok() });
        let rc = unsafe {
            (self.stream_process)(
                pcm_16k.as_ptr(),
                pcm_16k.len() as c_int,
                c_lang.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                c_kw.as_ref().map(|s| s.as_ptr()).unwrap_or(std::ptr::null()),
                out_buf.as_mut_ptr() as *mut c_char,
                out_buf.len() as c_int,
            )
        };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(c_buf_to_string(out_buf))
    }

    pub fn stream_transcribe_stop(&self, out_buf: &mut [u8]) -> Result<String, CactusFfiError> {
        let rc = unsafe {
            (self.stream_stop)(
                out_buf.as_mut_ptr() as *mut c_char,
                out_buf.len() as c_int,
            )
        };
        if rc < 0 {
            return Err(CactusFfiError::ApiError {
                code: rc,
                message: self.last_error_str(),
            });
        }
        Ok(c_buf_to_string(out_buf))
    }

    /// Compute flat Whistle 80 ms speech embeddings (`T * 512` floats).
    pub fn embed_audio(&self, pcm_16k: &[f32]) -> Result<Vec<f32>, CactusFfiError> {
        if pcm_16k.is_empty() {
            return Ok(Vec::new());
        }
        let dim = unsafe {
            (self.embed)(
                std::ptr::null(),
                pcm_16k.as_ptr(),
                pcm_16k.len() as c_int,
                std::ptr::null_mut(),
                0,
            )
        };
        if dim <= 0 {
            return Err(CactusFfiError::ApiError {
                code: dim,
                message: self.last_error_str(),
            });
        }
        let mut out = vec![0.0f32; dim as usize];
        let written = unsafe {
            (self.embed)(
                std::ptr::null(),
                pcm_16k.as_ptr(),
                pcm_16k.len() as c_int,
                out.as_mut_ptr(),
                dim,
            )
        };
        if written < 0 {
            return Err(CactusFfiError::ApiError {
                code: written,
                message: self.last_error_str(),
            });
        }
        out.truncate(written as usize);
        Ok(out)
    }
}

fn c_buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}
