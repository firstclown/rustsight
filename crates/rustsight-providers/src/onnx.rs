//! Local ONNX cross-encoder reranker (RS-4).
//!
//! Implements [`RerankProvider`] with a bge-reranker-v2-m3 cross-encoder
//! exported to ONNX, running in-process through the `ort` crate. Only
//! compiled with the `onnx-rerank` cargo feature — the ONNX runtime adds
//! ~50-100 MB of binaries, so it is opt-in (see the README for build and
//! configuration instructions). The same feature gates the local embedding
//! model ([`super::onnx_embed`]), which reuses this module's runtime
//! environment, model cache/downloader, tokenizer loading, and device
//! handling.
//!
//! Model acquisition:
//! - by default the model and tokenizer are downloaded from HuggingFace on
//!   first use into the models cache (`~/.rustsight/models/` unless
//!   `RUSTSIGHT_MODELS_DIR` is set). A cache directory is only used after a
//!   `.complete` marker (written once every file has landed) confirms the
//!   download finished, so a cached model starts with zero network round
//!   trips — offline hosts work. `RUSTSIGHT_RERANK_MODEL_SHA256` optionally
//!   pins the model file's hash; a mismatching download is refused;
//! - `RUSTSIGHT_RERANK_MODEL_PATH` points at a pre-placed `.onnx` file (or a
//!   directory containing `model.onnx` + `tokenizer.json`) for offline hosts;
//!   no download is attempted then.
//!
//! Scoring: query/doc pairs are tokenized as
//! `<s> query </s></s> doc </s>` (special tokens applied by the tokenizer),
//! padded per batch, and scored by the cross-encoder in batches of
//! `batch_size` (default 16; 16-64 is the sweet spot — naive per-doc session
//! runs are 10-50x slower). The sigmoid of the output logit is reported as
//! the relevance score, so scores are comparable across calls.

use crate::env::{RerankDevice, DEFAULT_RERANK_REPO_CUDA, DEFAULT_RERANK_REPO_FILE_CUDA};
use async_trait::async_trait;
use rustsight_core::traits::RerankProvider;
use rustsight_core::{Error, Result};
use sha2::{Digest, Sha256};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

/// How to locate the ONNX model + tokenizer for [`OrtRerank`].
#[derive(Debug, Clone)]
pub struct OrtRerankSpec {
    /// Pre-placed model file, or a directory holding `model.onnx` and
    /// `tokenizer.json`. When set, no download is attempted.
    pub local_path: Option<PathBuf>,
    /// HuggingFace repo id used for first-run download.
    pub repo: String,
    /// Model file within `repo`.
    pub repo_file: String,
    /// Optional sha256 pin (hex) for the downloaded model file, from
    /// `RUSTSIGHT_RERANK_MODEL_SHA256`. When set, the download is hashed
    /// while streaming and refused on mismatch.
    pub model_sha256: Option<String>,
    /// Download cache root; defaults to `~/.rustsight/models`.
    pub cache_dir: Option<PathBuf>,
    /// Query/doc pairs scored per ONNX session run (16-64 recommended).
    pub batch_size: usize,
    /// Maximum token length per query/doc pair; longer docs are truncated
    /// (longest-first), matching upstream reranker behavior.
    pub max_len: usize,
    /// Which execution provider to run the cross-encoder on.
    pub device: RerankDevice,
}

impl OrtRerankSpec {
    /// Builds a spec from the rerank-related `RUSTSIGHT_*` variables in
    /// [`crate::env::ProviderEnv`]; the single source of truth shared by
    /// `build_providers` and tooling.
    pub fn from_provider_env(env: &crate::env::ProviderEnv) -> Self {
        Self {
            local_path: env.rerank_model_path.clone().map(PathBuf::from),
            repo: env.rerank_model_repo.clone(),
            repo_file: env.rerank_model_file.clone(),
            model_sha256: env.rerank_model_sha256.clone(),
            cache_dir: env.rerank_models_dir.clone().map(PathBuf::from),
            batch_size: env.rerank_batch_size,
            max_len: env.rerank_max_len,
            device: crate::env::RerankDevice::parse(&env.rerank_device).unwrap_or_default(),
        }
    }
}

impl Default for OrtRerankSpec {
    fn default() -> Self {
        Self {
            local_path: None,
            repo: crate::env::DEFAULT_RERANK_REPO.to_string(),
            repo_file: crate::env::DEFAULT_RERANK_REPO_FILE.to_string(),
            model_sha256: None,
            cache_dir: None,
            batch_size: 16,
            max_len: 512,
            device: RerankDevice::Auto,
        }
    }
}

/// The ONNX runtime allows one environment per process and `ort` errors on a
/// second `init().build()`, so every [`OrtRerank`] in the process shares this
/// one. Sessions keep the environment alive themselves; the static exists to
/// survive repeated loads (tests, re-configuration).
static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

pub(crate) fn ort_env() -> std::result::Result<&'static ort::environment::Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| format!("failed to initialize ONNX runtime: {e}"))?;
    let _ = ORT_ENV.set(env);
    ORT_ENV
        .get()
        .ok_or_else(|| "failed to initialize ONNX runtime".to_string())
}

pub struct OrtRerank {
    core: Arc<OrtCore>,
}

/// Session + tokenizer state shared between the async [`RerankProvider`]
/// entry point and the blocking inference task it spawns. Fields are
/// intentionally grouped here so an `Arc<OrtCore>` can move into the
/// `spawn_blocking` closure.
struct OrtCore {
    session: Mutex<ort::session::Session>,
    tokenizer: Mutex<Tokenizer>,
    input_ids_name: String,
    attention_name: String,
    token_type_name: Option<String>,
    pad_id: u32,
    batch_size: usize,
}

impl OrtRerank {
    /// Resolve (downloading if necessary) and load the cross-encoder. Does
    /// blocking file IO and may download hundreds of MB on first run; call
    /// once at startup, not on a hot path.
    ///
    /// Device policy: CPU runs use the int8-quantized default model (its
    /// `MatMulInteger` ops have no CUDA kernels, so registering the CUDA EP
    /// for it only adds device-copy ping-pong — measured slower than pure
    /// CPU); CUDA runs use the fp16 default. An explicit
    /// `RUSTSIGHT_RERANK_MODEL_FILE` or a pre-placed local model is always
    /// respected as-is. `auto` picks CUDA when this binary was built with
    /// `onnx-rerank-cuda`, the CUDA runtime stack resolves, and ONNX
    /// Runtime can load its CUDA provider libraries from the start path's
    /// directory (see [`resolve_device`]; without the last check a CUDA
    /// build whose libraries went missing quietly runs on CPU), otherwise
    /// CPU.
    pub async fn load(spec: OrtRerankSpec) -> std::result::Result<Self, String> {
        let env = ort_env()?;
        let mut spec = spec;

        let want_cuda = resolve_device(env, spec.device, "RUSTSIGHT_RERANK_DEVICE", "reranker")?;

        let target_file = cuda_paired_repo_file(&spec.repo_file);
        let target_repo = cuda_paired_repo(&spec.repo);
        let upgraded_file = want_cuda
            && spec.local_path.is_none()
            && (target_file != spec.repo_file || target_repo != spec.repo);
        if upgraded_file {
            spec.repo_file = target_file.to_string();
            spec.repo = target_repo.to_string();
        }

        let (model_path, tokenizer_path) = resolve_model_files(&spec).await?;
        let tokenizer = load_tokenizer(&tokenizer_path, spec.max_len)?;

        if !want_cuda {
            let session = session_on(env, &model_path, EpPreference::Cpu, "reranker")?;
            return Ok(Self::from_parts(session, tokenizer, spec.batch_size));
        }
        match session_on(env, &model_path, EpPreference::CudaRequired, "reranker") {
            Ok(session) => Ok(Self::from_parts(session, tokenizer, spec.batch_size)),
            Err(err) if spec.device == RerankDevice::Auto => {
                // Probe passed but the session refused (broken driver etc.).
                // Retry on CPU; if we swapped the default file to fp16, put
                // the CPU-appropriate int8 default back first.
                eprintln!("rustsight: CUDA reranker unavailable ({err}); falling back to CPU");
                if upgraded_file {
                    spec.repo_file = crate::env::DEFAULT_RERANK_REPO_FILE.to_string();
                    spec.repo = crate::env::DEFAULT_RERANK_REPO.to_string();
                    let (model_path, tokenizer_path) = resolve_model_files(&spec).await?;
                    let tokenizer = load_tokenizer(&tokenizer_path, spec.max_len)?;
                    let session = session_on(env, &model_path, EpPreference::Cpu, "reranker")?;
                    return Ok(Self::from_parts(session, tokenizer, spec.batch_size));
                }
                let session = session_on(env, &model_path, EpPreference::Cpu, "reranker")?;
                Ok(Self::from_parts(session, tokenizer, spec.batch_size))
            }
            Err(err) => Err(err),
        }
    }

    fn from_parts(session: ort::session::Session, tokenizer: Tokenizer, batch_size: usize) -> Self {
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let by_name = |n: &str| input_names.iter().position(|x| x == n);
        let input_ids_name = by_name("input_ids")
            .map(|i| input_names[i].clone())
            .or_else(|| input_names.first().cloned())
            .unwrap_or_default();
        let attention_name = by_name("attention_mask")
            .map(|i| input_names[i].clone())
            .or_else(|| input_names.get(1).cloned())
            .unwrap_or_else(|| input_ids_name.clone());
        let token_type_name = by_name("token_type_ids").map(|i| input_names[i].clone());
        let pad_id = tokenizer
            .get_padding()
            .map(|p| p.pad_id)
            .or_else(|| tokenizer.token_to_id("<pad>"))
            .unwrap_or(1);
        Self {
            core: Arc::new(OrtCore {
                session: Mutex::new(session),
                tokenizer: Mutex::new(tokenizer),
                input_ids_name,
                attention_name,
                token_type_name,
                pad_id,
                batch_size: batch_size.max(1),
            }),
        }
    }
}

impl OrtCore {
    fn tokenize_and_score(&self, query: &str, docs: &[String]) -> Result<Vec<f32>> {
        if docs.is_empty() {
            return Ok(vec![]);
        }
        let mut scores = Vec::with_capacity(docs.len());
        for chunk in docs.chunks(self.batch_size) {
            let pairs: Vec<(String, String)> = chunk
                .iter()
                .map(|d| (query.to_string(), d.clone()))
                .collect();
            // Encode under the tokenizer lock, then drop the guard before
            // inference: the lock is never held across `session.run`, so
            // tokenization of the next batch can overlap with scoring.
            let encodings: Vec<Vec<u32>> = {
                let tokenizer = self
                    .tokenizer
                    .lock()
                    .map_err(|_| Error::Rerank("tokenizer lock poisoned".to_string()))?;
                tokenizer
                    .encode_batch(pairs, true)
                    .map_err(|e| Error::Rerank(format!("tokenization failed: {e}")))?
                    .into_iter()
                    .map(|e| e.get_ids().to_vec())
                    .collect()
            };
            let rows: Vec<&[u32]> = encodings.iter().map(|e| e.as_slice()).collect();
            scores.extend(self.score_rows(&rows).map_err(Error::Rerank)?);
        }
        Ok(scores)
    }

    fn score_rows(&self, rows: &[&[u32]]) -> std::result::Result<Vec<f32>, String> {
        let n = rows.len();
        if n == 0 {
            return Ok(vec![]);
        }
        let len = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
        let (ids, mask) = padded_batch(rows, len, self.pad_id);
        let shape = vec![n as i64, len as i64];

        let mut session = self
            .session
            .lock()
            .map_err(|_| "rerank session lock poisoned".to_string())?;
        let outputs = if let Some(tt_name) = &self.token_type_name {
            let tt = vec![0i64; n * len];
            session
                .run(ort::inputs![
                    self.input_ids_name.as_str() => tensor(&shape, ids)?,
                    self.attention_name.as_str() => tensor(&shape, mask)?,
                    tt_name.as_str() => tensor(&shape, tt)?,
                ])
                .map_err(|e| format!("reranker inference failed: {e}"))?
        } else {
            session
                .run(ort::inputs![
                    self.input_ids_name.as_str() => tensor(&shape, ids)?,
                    self.attention_name.as_str() => tensor(&shape, mask)?,
                ])
                .map_err(|e| format!("reranker inference failed: {e}"))?
        };
        let (_shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to read reranker output: {e}"))?;
        Ok(logits.iter().map(|&l| sigmoid(l)).collect())
    }
}

pub(crate) fn tensor(
    shape: &[i64],
    data: Vec<i64>,
) -> std::result::Result<ort::value::Tensor<i64>, String> {
    ort::value::Tensor::from_array((shape.to_vec(), data))
        .map_err(|e| format!("tensor build failed: {e}"))
}

/// The model file actually used when the reranker runs on CUDA: the int8
/// default is swapped for the fp16 export (its `MatMulInteger` ops have no
/// CUDA kernels); any explicit file choice passes through untouched.
pub(crate) fn cuda_paired_repo_file(repo_file: &str) -> &str {
    if repo_file == crate::env::DEFAULT_RERANK_REPO_FILE {
        DEFAULT_RERANK_REPO_FILE_CUDA
    } else {
        repo_file
    }
}

/// The repo actually used when the reranker runs on CUDA: the CPU default
/// repo has no fp16 export, so CUDA runs point at the onnx-community repo
/// that does; any explicit repo choice passes through untouched.
pub(crate) fn cuda_paired_repo(repo: &str) -> &str {
    if repo == crate::env::DEFAULT_RERANK_REPO {
        DEFAULT_RERANK_REPO_CUDA
    } else {
        repo
    }
}

/// Startup error for `var=cuda` on a host without the CUDA runtime stack
/// (`var` is the device setting's name, e.g. `RUSTSIGHT_RERANK_DEVICE`).
pub(crate) fn cuda_missing_msg(var: &str) -> String {
    format!(
        "{var}=cuda but no usable CUDA stack was found: need the NVIDIA driver plus \
         CUDA 13 runtime libraries (libcudart.so.13, libcublas.so.13, libcublasLt.so.13, \
         libcurand.so.10 — system install, CUDA toolkit, or LD_LIBRARY_PATH); see the \
         reranking section of the README"
    )
}

/// The feature gate for `var=cuda`: a CPU-only build refuses CUDA loudly
/// instead of quietly running on CPU.
pub(crate) fn ensure_cuda_feature_for(var: &str) -> std::result::Result<(), String> {
    #[cfg(feature = "onnx-rerank-cuda")]
    {
        let _ = var;
        Ok(())
    }
    #[cfg(not(feature = "onnx-rerank-cuda"))]
    {
        Err(format!(
            "{var}=cuda but this binary was built without the `onnx-rerank-cuda` feature; \
             rebuild with `--features onnx-rerank-cuda` or use device=auto/cpu"
        ))
    }
}

/// Whether the CUDA runtime stack required by the ONNX Runtime CUDA provider
/// resolves in this process. Probed by dlopen because ONNX Runtime itself
/// silently falls back to CPU when provider libraries are missing — without
/// this check, `device=auto` would quietly claim CUDA while running on CPU.
#[cfg(feature = "onnx-rerank-cuda")]
pub(crate) fn cuda_stack_available() -> bool {
    let libs: &[&str] = if cfg!(target_os = "windows") {
        &[
            "nvcuda.dll",
            "cudart64_13.dll",
            "cublas64_13.dll",
            "cublasLt64_13.dll",
            "curand64_10.dll",
        ]
    } else {
        &[
            "libcuda.so.1",
            "libcudart.so.13",
            "libcublas.so.13",
            "libcublasLt.so.13",
            "libcurand.so.10",
        ]
    };
    libs.iter()
        .all(|name| unsafe { libloading::Library::new(name) }.is_ok())
}

#[cfg(not(feature = "onnx-rerank-cuda"))]
pub(crate) fn cuda_stack_available() -> bool {
    false
}

/// The two shared libraries ONNX Runtime loads for a CUDA session, in the
/// order it loads them: the shared provider bridge first, then the CUDA
/// provider itself. (The TensorRT providers are not needed.) They are looked
/// up in the directory of the path used to start the program — never on
/// `LD_LIBRARY_PATH`; see [`cuda_provider_loads`] for what that means for
/// symlinks and `PATH` — and `cargo` leaves them in `target/release/` as
/// symlinks into `~/.cache/ort.pyke.io/`, which is why `scripts/release`
/// copies them dereferenced into the tarball. They are only named here, for
/// messages: loading them is ONNX Runtime's job.
#[cfg(any(feature = "onnx-rerank-cuda", test))]
const EP_SHARED_LIB: &str = if cfg!(windows) {
    "onnxruntime_providers_shared.dll"
} else {
    "libonnxruntime_providers_shared.so"
};
#[cfg(any(feature = "onnx-rerank-cuda", test))]
const EP_CUDA_LIB: &str = if cfg!(windows) {
    "onnxruntime_providers_cuda.dll"
} else {
    "libonnxruntime_providers_cuda.so"
};

/// Has ONNX Runtime load its CUDA execution provider the way a CUDA session
/// does: by registering the EP on a throwaway session builder with
/// `error_on_failure`, the only form in which the runtime reports a provider
/// library it could not load (`ort` otherwise turns that failure into a
/// tracing event and the session silently runs on CPU). ONNX Runtime
/// initializes the provider host and runs the libraries' constructors
/// itself, and keeps them mapped once loaded, so the real session's
/// registration only bumps a refcount. This cannot be imitated with a bare
/// `dlopen` of `EP_CUDA_LIB`: its static initializers call into the host
/// through `Provider_GetHost`, which is undefined outside that sequence —
/// the process aborts.
///
/// Where it looks: in the directory of the *path used to start the program*
/// (`dladdr` on its own code), not next to the real file — `./rustsight`
/// and `/opt/rustsight/rustsight` find libraries in their own directory, a
/// start through `~/.local/bin/rustsight` (a symlink) looks in
/// `~/.local/bin`, and a bare `rustsight` from `PATH` looks in the current
/// working directory. The pinned runtime offers no override, so the error
/// explains the mismatch when the libraries sit beside the real binary
/// ([`misplaced_ep_libs`]).
#[cfg(feature = "onnx-rerank-cuda")]
fn cuda_provider_loads(env: &ort::environment::Environment) -> std::result::Result<(), String> {
    let misplaced = ep_libs_beside_real_binary();
    ort::session::Session::builder(env)
        .map_err(|e| format!("session builder failed: {e}"))?
        .with_execution_providers([ort::ep::cuda::CUDA::default().build().error_on_failure()])
        .map(|_| ())
        .map_err(|e| {
            misplaced_ep_libs(
                &describe_ep_load_failure(&e.to_string()),
                misplaced.as_deref(),
            )
        })
}

/// The directory of the real executable (via `/proc/self/exe`) when both
/// provider libraries sit in it.
#[cfg(feature = "onnx-rerank-cuda")]
fn ep_libs_beside_real_binary() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    [EP_SHARED_LIB, EP_CUDA_LIB]
        .iter()
        .all(|lib| dir.join(lib).is_file())
        .then_some(dir)
}

/// ONNX Runtime did not find a provider library, yet both sit in `real_dir`
/// beside the real binary: the program was started through another path
/// (a symlink, a bare `PATH` lookup), and ONNX Runtime looked next to *that*.
/// Says so, and names the start path that works.
#[cfg(any(feature = "onnx-rerank-cuda", test))]
fn misplaced_ep_libs(why: &str, real_dir: Option<&Path>) -> String {
    match real_dir {
        Some(dir) if why.starts_with("CUDA execution provider library not found") => format!(
            "{why}; they are beside the real binary in {}, but ONNX Runtime looks for them next \
             to the path used to start the program — not where a symlink points, and a bare \
             PATH lookup only reaches the current directory — so start it as {}/rustsight, or \
             through a wrapper script that does",
            dir.display(),
            dir.display()
        ),
        _ => why.to_string(),
    }
}

/// Turns ONNX Runtime's provider-library error — "Failed to load library
/// `<path>` with error: `<reason>`" — into a line naming the file. A missing
/// library is reported as such; when the loader's complaint is about
/// something else (a dependency, a broken file), the reason is kept verbatim
/// so the culprit is not mistaken for the provider library itself.
#[cfg(any(feature = "onnx-rerank-cuda", test))]
fn describe_ep_load_failure(err: &str) -> String {
    const HEAD: &str = "Failed to load library ";
    const MID: &str = " with error: ";
    let Some(start) = err.find(HEAD) else {
        return format!("ONNX Runtime could not register its CUDA execution provider: {err}");
    };
    let rest = &err[start + HEAD.len()..];
    let (path, reason) = match rest.find(MID) {
        Some(i) => (&rest[..i], rest[i + MID.len()..].trim()),
        None => (rest, ""),
    };
    // ONNX Runtime spells the path `<exe dir>/./<library>`; show it without the `.`.
    let clean: PathBuf = Path::new(path).components().collect();
    let not_found = reason.contains("No such file or directory") || reason.contains("not be found");
    if not_found && reason.starts_with(path) {
        format!(
            "CUDA execution provider library not found next to the executable (expected {})",
            clean.display()
        )
    } else {
        format!(
            "CUDA execution provider library {} is present but failed to load ({reason})",
            clean.display()
        )
    }
}

/// Resolves a device setting into "run on CUDA?", probing everything a CUDA
/// session needs in this process: the build feature, the CUDA runtime stack,
/// and ONNX Runtime's provider libraries in the start path's directory. `cuda`
/// fails with an error naming what is missing; `auto` falls back to CPU —
/// quietly for a missing NVIDIA stack, and with a line on stderr (`label`
/// names the model) when the provider libraries are the reason, since that
/// is a CUDA build that merely lost (or cannot find) its libraries.
pub(crate) fn resolve_device(
    env: &ort::environment::Environment,
    device: RerankDevice,
    var: &str,
    label: &str,
) -> std::result::Result<bool, String> {
    Ok(match device {
        RerankDevice::Cpu => false,
        RerankDevice::Cuda => {
            ensure_cuda_feature_for(var)?;
            if !cuda_stack_available() {
                return Err(cuda_missing_msg(var));
            }
            #[cfg(feature = "onnx-rerank-cuda")]
            cuda_provider_loads(env).map_err(|why| cuda_ep_missing_msg(var, &why))?;
            true
        }
        RerankDevice::Auto => cuda_for_auto(env, label),
    })
}

#[cfg(feature = "onnx-rerank-cuda")]
fn cuda_for_auto(env: &ort::environment::Environment, label: &str) -> bool {
    if !cuda_stack_available() {
        return false;
    }
    match cuda_provider_loads(env) {
        Ok(()) => true,
        Err(why) => {
            eprintln!("rustsight: {why} — {label} running on CPU");
            false
        }
    }
}

#[cfg(not(feature = "onnx-rerank-cuda"))]
fn cuda_for_auto(_env: &ort::environment::Environment, _label: &str) -> bool {
    false
}

/// Startup error for `var=cuda` when ONNX Runtime could not load its CUDA
/// provider libraries; `why` comes from `describe_ep_load_failure` and names
/// the file it looked for.
#[cfg(any(feature = "onnx-rerank-cuda", test))]
pub(crate) fn cuda_ep_missing_msg(var: &str, why: &str) -> String {
    format!(
        "{var}=cuda but {why}; the CUDA build ships {EP_SHARED_LIB} and {EP_CUDA_LIB} beside \
         the binary and ONNX Runtime looks for them in the directory of the path used to start \
         it — extract the whole tarball, keep the three files together and start the binary by \
         a path in that directory (./rustsight or a wrapper script, not a bare PATH lookup); \
         see \"GPU (CUDA) acceleration\" in docs/reference.md"
    )
}

/// Truncation at `max_len` tokens, special tokens included — matching
/// sentence-transformers' `max_seq_length`.
pub(crate) fn truncation_params(max_len: usize) -> TruncationParams {
    TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }
}

/// Loads a `tokenizer.json` with truncation at `max_len` tokens (special
/// tokens included), matching sentence-transformers' `max_seq_length`.
/// Padding is left to the caller so each batch pads to its longest member.
pub(crate) fn load_tokenizer(
    path: &Path,
    max_len: usize,
) -> std::result::Result<Tokenizer, String> {
    let mut tokenizer = Tokenizer::from_file(path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", path.display()))?;
    tokenizer
        .with_truncation(Some(truncation_params(max_len)))
        .map_err(|e| format!("failed to configure truncation: {e}"))?;
    Ok(tokenizer)
}

/// Which execution providers a session should be created with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EpPreference {
    /// CPU only, never register an accelerator EP.
    Cpu,
    /// Register CUDA (the model file must be CUDA-compatible — see
    /// [`cuda_paired_repo_file`]).
    CudaRequired,
}

/// Opens `model_path` as a session on `pref`; `label` names the model in
/// errors and the startup line ("rustsight: reranker running on CPU").
/// A CUDA session is only announced once ONNX Runtime accepted the
/// provider: `ort` swallows a failed registration into a tracing event by
/// default, which is the other half of "running on CUDA" over a CPU session.
pub(crate) fn session_on(
    env: &ort::environment::Environment,
    model_path: &Path,
    pref: EpPreference,
    label: &str,
) -> std::result::Result<ort::session::Session, String> {
    let build =
        || ort::session::Session::builder(env).map_err(|e| format!("session builder failed: {e}"));
    #[cfg(feature = "onnx-rerank-cuda")]
    {
        if pref == EpPreference::CudaRequired {
            let session = build()?
                .with_execution_providers([ort::ep::cuda::CUDA::default()
                    .build()
                    .error_on_failure()])
                .map_err(|e| format!("CUDA execution provider registration failed: {e}"))?
                .commit_from_file(model_path)
                .map_err(|e| {
                    format!(
                        "failed to load {label} model {} on CUDA: {e}",
                        model_path.display()
                    )
                })?;
            eprintln!("rustsight: {label} running on CUDA");
            return Ok(session);
        }
    }
    #[cfg(not(feature = "onnx-rerank-cuda"))]
    {
        if pref == EpPreference::CudaRequired {
            ensure_cuda_feature_for("RUSTSIGHT_RERANK_DEVICE")?;
        }
    }
    let session = build()?
        .commit_from_file(model_path)
        .map_err(|e| format!("failed to load {label} model {}: {e}", model_path.display()))?;
    eprintln!("rustsight: {label} running on CPU");
    Ok(session)
}

#[async_trait]
impl RerankProvider for OrtRerank {
    async fn rerank(
        &self,
        query: &str,
        docs: &[String],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        // Tokenization + CPU inference take hundreds of ms for a 50-doc ×
        // 512-token batch; running them inline would stall every task on the
        // async runtime thread, so the whole body moves to the blocking pool.
        let core = Arc::clone(&self.core);
        let query = query.to_string();
        let docs = docs.to_vec();
        let scores = tokio::task::spawn_blocking(move || core.tokenize_and_score(&query, &docs))
            .await
            .map_err(|e| Error::Rerank(format!("rerank task failed: {e}")))??;
        Ok(select_top_k(scores, top_k))
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Sort scores descending (ties broken by lower index) and keep `top_k`.
pub(crate) fn select_top_k(scores: Vec<f32>, top_k: usize) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(top_k);
    ranked
}

/// Right-pad a batch of token-id rows to `len`, producing flattened input
/// ids and an attention mask (1 for real tokens, 0 for padding).
pub(crate) fn padded_batch(rows: &[&[u32]], len: usize, pad_id: u32) -> (Vec<i64>, Vec<i64>) {
    let mut ids = Vec::with_capacity(rows.len() * len);
    let mut mask = Vec::with_capacity(rows.len() * len);
    for row in rows {
        let l = row.len();
        ids.extend(row.iter().map(|&v| v as i64));
        mask.extend(std::iter::repeat_n(1i64, l));
        ids.extend(std::iter::repeat_n(pad_id as i64, len - l));
        mask.extend(std::iter::repeat_n(0i64, len - l));
    }
    (ids, mask)
}

/// Marker file stamped into a model cache dir after every file of the model
/// has landed. Its content records whether the external-data blob was part
/// of the download ([`MARKER_DATA`]) or the model is self-contained
/// ([`MARKER_OK`]).
const CACHE_MARKER: &str = ".complete";
const MARKER_OK: &str = "ok";
const MARKER_DATA: &str = "ok-data";

fn marker_content(external_data: bool) -> &'static str {
    if external_data {
        MARKER_DATA
    } else {
        MARKER_OK
    }
}

/// Whether the marker says the cached model needs its `model.onnx_data`
/// sibling. An absent or unreadable marker makes no claim.
fn marker_requires_data(marker: &Path) -> bool {
    std::fs::read_to_string(marker)
        .map(|c| c.trim() == MARKER_DATA)
        .unwrap_or(false)
}

/// Whether the download cache in `dir` is complete and usable without any
/// network access: a marker stamped by a finished download plus the files
/// that download wrote — including the external-data blob when the marker
/// says the model needs one (catches, say, a user deleting the large
/// sibling to reclaim space).
fn cache_complete(dir: &Path, needs_data: bool) -> bool {
    dir.join(CACHE_MARKER).is_file()
        && dir.join("model.onnx").is_file()
        && dir.join("tokenizer.json").is_file()
        && (!needs_data || dir.join("model.onnx_data").is_file())
}

/// Where a downloaded model comes from — the fields every local ONNX
/// model (reranker, embedder) shares. The tokenizer is always the repo's
/// root `tokenizer.json`.
pub(crate) struct ModelSource<'a> {
    /// HuggingFace repo id used for first-run download.
    pub repo: &'a str,
    /// Model file within `repo`.
    pub repo_file: &'a str,
    /// Optional hex sha256 pin for the downloaded model file; a mismatching
    /// download is refused.
    pub model_sha256: Option<&'a str>,
    /// Download cache root; defaults to `~/.rustsight/models`.
    pub cache_dir: Option<&'a Path>,
}

impl OrtRerankSpec {
    fn source(&self) -> ModelSource<'_> {
        ModelSource {
            repo: &self.repo,
            repo_file: &self.repo_file,
            model_sha256: self.model_sha256.as_deref(),
            cache_dir: self.cache_dir.as_deref(),
        }
    }
}

async fn resolve_model_files(
    spec: &OrtRerankSpec,
) -> std::result::Result<(PathBuf, PathBuf), String> {
    if let Some(local) = &spec.local_path {
        let (m, t) = if local.is_file() {
            (
                local.clone(),
                local
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("tokenizer.json"),
            )
        } else if local.is_dir() {
            (local.join("model.onnx"), local.join("tokenizer.json"))
        } else {
            return Err(format!(
                "RUSTSIGHT_RERANK_MODEL_PATH does not exist: {}",
                local.display()
            ));
        };
        if !m.is_file() {
            return Err(format!(
                "reranker model file not found at {} (point RUSTSIGHT_RERANK_MODEL_PATH at a model.onnx file or its directory)",
                m.display()
            ));
        }
        if !t.is_file() {
            return Err(format!(
                "tokenizer file not found next to the model at {} (expected tokenizer.json)",
                t.display()
            ));
        }
        return Ok((m, t));
    }
    resolve_cached_model(&spec.source()).await
}

/// Locate `src`'s model + tokenizer in the download cache, downloading
/// from HuggingFace on first use. The cache directory is
/// `<cache_root>/<owner>--<repo>/`, holding `model.onnx`, `tokenizer.json`,
/// an optional `model.onnx_data` sibling, and the `.complete` marker.
pub(crate) async fn resolve_cached_model(
    src: &ModelSource<'_>,
) -> std::result::Result<(PathBuf, PathBuf), String> {
    let cache_root = match src.cache_dir {
        Some(d) => d.to_path_buf(),
        None => default_models_dir()?,
    };
    let dir = cache_root.join(src.repo.replace('/', "--"));
    let model = dir.join("model.onnx");
    let tokenizer = dir.join("tokenizer.json");
    let data = dir.join("model.onnx_data");
    let marker = dir.join(CACHE_MARKER);
    // fp32 exports keep their weights in a sibling `<repo_file>_data` blob
    // referenced by the bare name `model.onnx_data`; quantized exports are
    // self-contained. Probe for the sibling so both work.
    let data_repo_file = format!("{}_data", src.repo_file);

    // Cache check first, before any network: the `.complete` marker is
    // stamped only after every file of a model landed, so a marked cache is
    // usable as-is — a cached model must start on an offline host.
    if cache_complete(&dir, marker_requires_data(&marker)) {
        return Ok((model, tokenizer));
    }

    let token = hf_token();
    let external_data = match hf_file_exists(src.repo, &data_repo_file, token.as_deref()).await {
        Ok(exists) => exists,
        Err(err) => {
            // Unmarked-but-full cache (written by an older rustsight) on an
            // unreachable host: use it rather than failing startup. If the
            // model does reference a data blob that is missing, session
            // creation surfaces that error instead of a network one.
            if model.is_file() && tokenizer.is_file() {
                eprintln!(
                    "rustsight: cannot reach HuggingFace to verify the model cache ({err}); \
                     using the unmarked cache at {}",
                    dir.display()
                );
                return Ok((model, tokenizer));
            }
            return Err(err);
        }
    };
    if model.is_file() && tokenizer.is_file() && (!external_data || data.is_file()) {
        // Complete cache from before markers existed: stamp it so the next
        // boot skips the probe. Best-effort — an unwritable marker only
        // costs one HEAD request next time.
        let _ = std::fs::write(&marker, marker_content(external_data));
        return Ok((model, tokenizer));
    }
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create models cache {}: {e}", dir.display()))?;
    download_hf_file(
        src.repo,
        "tokenizer.json",
        &tokenizer,
        token.as_deref(),
        None,
    )
    .await?;
    download_hf_file(
        src.repo,
        src.repo_file,
        &model,
        token.as_deref(),
        src.model_sha256,
    )
    .await?;
    if external_data {
        download_hf_file(src.repo, &data_repo_file, &data, token.as_deref(), None).await?;
    }
    // Stamp the marker last: a download that crashed or failed midway
    // leaves no marker, so the next boot treats the cache as a miss and
    // retries (the individual files are skipped if they did land).
    std::fs::write(&marker, marker_content(external_data))
        .map_err(|e| format!("cannot write {}: {e}", marker.display()))?;
    Ok((model, tokenizer))
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

/// HuggingFace HTTP client with a bounded connect timeout and a per-read
/// `read_timeout` (each byte gap, not the transfer total) so stalled
/// requests fail instead of hanging provider setup or the download loop.
fn hf_client(read_timeout: Duration) -> std::result::Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(read_timeout)
        .build()
        .map_err(|e| format!("http client: {e}"))
}

async fn hf_file_exists(
    repo: &str,
    file: &str,
    token: Option<&str>,
) -> std::result::Result<bool, String> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    // Bounded so an unreachable HuggingFace can't wedge provider setup.
    let client = hf_client(Duration::from_secs(30))?;
    let mut req = client.head(&url);
    if let Some(token) = token {
        req = req.bearer_auth(token);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("HEAD {url} failed: {e}"))?;
    Ok(resp.status().is_success())
}

fn default_models_dir() -> std::result::Result<PathBuf, String> {
    let home = std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| {
            "HOME is not set; set RUSTSIGHT_MODELS_DIR to a writable directory".to_string()
        })?;
    Ok(PathBuf::from(home).join(".rustsight").join("models"))
}

/// Sequence counter making `.part` temp names unique within a process;
/// combined with the pid, paths are unique across concurrent rustsight
/// processes sharing a cache dir.
static PART_SEQ: AtomicU64 = AtomicU64::new(0);

/// Unique temp path for one download attempt (`model.onnx` →
/// `model.<pid>.<seq>.part`). Concurrent downloads must never share a temp
/// path: one process could otherwise rename the other's half-written file
/// into the cache as if it were complete.
fn part_path(dest: &Path) -> PathBuf {
    let seq = PART_SEQ.fetch_add(1, Ordering::Relaxed);
    dest.with_extension(format!("{}.{}.part", std::process::id(), seq))
}

/// After streaming, check the byte count against `Content-Length` when the
/// server advertised one (`total == 0` means it did not). A short read means
/// the transfer died without `chunk()` surfacing an error; catching it here
/// keeps a truncated file from being renamed into the cache as complete.
fn verify_sizes(done: u64, total: u64) -> std::result::Result<(), String> {
    if total > 0 && done != total {
        Err(format!(
            "truncated download: received {done} of {total} advertised bytes"
        ))
    } else {
        Ok(())
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Stream `file` from HuggingFace `repo` into `dest` via a unique `.part`
/// temp file, renamed into place only after the full body passed size and
/// (optionally) sha256 verification, so a partial or corrupted download
/// never shadows a good model. `expected_sha256` is the optional hex pin
/// for the model file (`RUSTSIGHT_RERANK_MODEL_SHA256` /
/// `RUSTSIGHT_EMBED_MODEL_SHA256`).
async fn download_hf_file(
    repo: &str,
    file: &str,
    dest: &Path,
    hf_token: Option<&str>,
    expected_sha256: Option<&str>,
) -> std::result::Result<(), String> {
    if dest.is_file() {
        return Ok(());
    }
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    eprintln!("rustsight: downloading {url} -> {}", dest.display());
    // No total timeout (multi-GB models on slow links are legitimate), but a
    // bounded connect + per-read timeout so a stalled transfer fails instead
    // of hanging forever.
    let client = hf_client(Duration::from_secs(120))?;
    let mut req = client.get(&url);
    if let Some(token) = hf_token {
        req = req.bearer_auth(token);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("download failed for {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed for {url}: HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let tmp = part_path(dest);
    if let Err(err) = stream_to_file(&mut resp, &url, &tmp, total, expected_sha256).await {
        // Never leave a partial `.part` behind; a retry starts a fresh temp
        // path anyway.
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {} failed: {e}", tmp.display(), dest.display())
    })
}

/// Stream `resp` into `tmp`, verifying the advertised byte count and the
/// optional sha256 pin before the caller renames the file into place. The
/// hash is computed incrementally while streaming so a pinned file is never
/// re-read from disk.
async fn stream_to_file(
    resp: &mut reqwest::Response,
    url: &str,
    tmp: &Path,
    total: u64,
    expected_sha256: Option<&str>,
) -> std::result::Result<(), String> {
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(tmp).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?,
    );
    let mut hasher = expected_sha256.map(|_| Sha256::new());
    let mut done: u64 = 0;
    let mut next_progress: u64 = 64 * 1024 * 1024;
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("download failed for {url}: {e}"))?
    {
        out.write_all(&chunk)
            .map_err(|e| format!("write to {} failed: {e}", tmp.display()))?;
        if let Some(h) = hasher.as_mut() {
            h.update(&chunk);
        }
        done += chunk.len() as u64;
        if done >= next_progress {
            let progress = if total > 0 {
                format!("{}/{} MB", done / 1048576, total / 1048576)
            } else {
                format!("{} MB", done / 1048576)
            };
            eprintln!("rustsight:   {progress}");
            next_progress += 64 * 1024 * 1024;
        }
    }
    out.flush()
        .map_err(|e| format!("write to {} failed: {e}", tmp.display()))?;
    drop(out);
    verify_sizes(done, total).map_err(|e| format!("download failed for {url}: {e}"))?;
    if let (Some(h), Some(expected)) = (hasher, expected_sha256) {
        let got = hex_lower(&h.finalize());
        if !got.eq_ignore_ascii_case(expected) {
            return Err(format!(
                "sha256 mismatch for {url}: expected {expected}, got {got}; if the upstream \
                 file changed legitimately, update its pin (RUSTSIGHT_RERANK_MODEL_SHA256 / \
                 RUSTSIGHT_EMBED_MODEL_SHA256)"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fresh scratch dir under the system temp dir, unique per test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rustsight-onnx-tests-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cache_complete_requires_marker_and_all_files() {
        let dir = scratch("cache_complete");
        // nothing cached
        assert!(!cache_complete(&dir, false));
        // marker but no files
        std::fs::write(dir.join(CACHE_MARKER), MARKER_OK).unwrap();
        assert!(!cache_complete(&dir, false));
        // model but no tokenizer
        std::fs::write(dir.join("model.onnx"), b"m").unwrap();
        assert!(!cache_complete(&dir, false));
        // complete self-contained cache
        std::fs::write(dir.join("tokenizer.json"), b"t").unwrap();
        assert!(cache_complete(&dir, false));
        // a cache whose model needs the data blob requires the sibling file
        assert!(!cache_complete(&dir, true));
        std::fs::write(dir.join("model.onnx_data"), b"d").unwrap();
        assert!(cache_complete(&dir, true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn marker_requires_data_only_for_data_markers() {
        let dir = scratch("marker_requires_data");
        let marker = dir.join(CACHE_MARKER);
        assert!(!marker_requires_data(&marker)); // absent marker makes no claim
        std::fs::write(&marker, MARKER_OK).unwrap();
        assert!(!marker_requires_data(&marker));
        std::fs::write(&marker, MARKER_DATA).unwrap();
        assert!(marker_requires_data(&marker));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_sizes_rejects_mismatch_only_when_advertised() {
        assert!(verify_sizes(100, 100).is_ok());
        // total == 0: no Content-Length advertised, nothing to check
        assert!(verify_sizes(100, 0).is_ok());
        assert!(verify_sizes(99, 100).is_err());
        assert!(verify_sizes(101, 100).is_err());
    }

    #[test]
    fn part_paths_are_unique_per_call() {
        let a = part_path(Path::new("/cache/models/repo/model.onnx"));
        let b = part_path(Path::new("/cache/models/repo/model.onnx"));
        assert_ne!(a, b);
        let pid = std::process::id().to_string();
        for p in [&a, &b] {
            let name = p.file_name().unwrap().to_str().unwrap();
            assert!(name.starts_with("model."), "{p:?}");
            assert!(name.ends_with(".part"), "{p:?}");
            assert!(name.contains(&pid), "{p:?}");
        }
        // each dest keeps its own stem
        let t = part_path(Path::new("/cache/models/repo/tokenizer.json"));
        assert!(t
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("tokenizer."));
    }

    #[test]
    fn hex_lower_formats_sha256_digests() {
        // sha256 of the empty string — well-known vector
        assert_eq!(
            hex_lower(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sigmoid_maps_logits_to_scores() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(8.0) > 0.999);
        assert!(sigmoid(-8.0) < 0.001);
        assert!(sigmoid(2.0) > sigmoid(1.0));
    }

    #[test]
    fn select_top_k_orders_and_truncates() {
        let scores = vec![0.1, 0.9, 0.5, 0.9];
        let top = select_top_k(scores, 2);
        assert_eq!(top.len(), 2);
        // ties broken by lower index
        assert_eq!(top[0], (1, 0.9));
        assert_eq!(top[1], (3, 0.9));
        assert!(select_top_k(vec![], 5).is_empty());
        // top_k larger than input returns everything
        assert_eq!(select_top_k(vec![0.3, 0.7], 10).len(), 2);
    }

    #[test]
    fn padded_batch_pads_right_with_mask() {
        let rows: Vec<&[u32]> = vec![&[1, 2, 3], &[4, 5]];
        let (ids, mask) = padded_batch(&rows, 3, 9);
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 9]);
        assert_eq!(mask, vec![1, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn cuda_pairing_swaps_only_the_cpu_defaults() {
        assert_eq!(
            cuda_paired_repo_file(crate::env::DEFAULT_RERANK_REPO_FILE),
            DEFAULT_RERANK_REPO_FILE_CUDA
        );
        assert_eq!(
            cuda_paired_repo(crate::env::DEFAULT_RERANK_REPO),
            DEFAULT_RERANK_REPO_CUDA
        );
        // explicit user choices pass through untouched
        assert_eq!(
            cuda_paired_repo_file("onnx/model_fp16.onnx"),
            "onnx/model_fp16.onnx"
        );
        assert_eq!(cuda_paired_repo_file("onnx/model.onnx"), "onnx/model.onnx");
        assert_eq!(
            cuda_paired_repo_file("weird/export.onnx"),
            "weird/export.onnx"
        );
        assert_eq!(
            cuda_paired_repo("onnx-community/bge-reranker-v2-m3-ONNX"),
            "onnx-community/bge-reranker-v2-m3-ONNX"
        );
    }

    /// ONNX Runtime 1.31's error, verbatim bar the directory, when nothing
    /// named `libonnxruntime_providers_shared.so` sits beside the executable
    /// (recorded from a registration with `error_on_failure`).
    const ORT_MISSING_SHARED: &str = "/home/runner/work/ort-artifacts/ort-artifacts/onnxruntime/onnxruntime/core/session/provider_bridge_ort.cc:2043 Provider &onnxruntime::ProviderLibrary::Get() [ONNXRuntimeError] : 1 : FAIL : Failed to load library /opt/rustsight/./libonnxruntime_providers_shared.so with error: /opt/rustsight/./libonnxruntime_providers_shared.so: cannot open shared object file: No such file or directory";
    const ORT_MISSING_CULPRIT_IS_A_DEPENDENCY: &str = "FAIL : Failed to load library /opt/rustsight/./libonnxruntime_providers_cuda.so with error: libcudart.so.13: cannot open shared object file: No such file or directory";
    const ORT_BROKEN_FILE: &str = "FAIL : Failed to load library /opt/rustsight/./libonnxruntime_providers_cuda.so with error: /opt/rustsight/./libonnxruntime_providers_cuda.so: file too short";

    #[test]
    fn ep_load_failure_names_the_missing_library() {
        // the `/./` ONNX Runtime spells the path with is not echoed
        assert_eq!(
            describe_ep_load_failure(ORT_MISSING_SHARED),
            "CUDA execution provider library not found next to the executable (expected \
             /opt/rustsight/libonnxruntime_providers_shared.so)"
        );
        // the CPU setting never gets that far
        assert_eq!(
            resolve_device(ort_env().unwrap(), RerankDevice::Cpu, "X", "reranker"),
            Ok(false)
        );
    }

    #[test]
    fn ep_load_failure_keeps_a_reason_that_is_not_about_the_library_itself() {
        // present, but one of its CUDA dependencies is not: say which
        assert_eq!(
            describe_ep_load_failure(ORT_MISSING_CULPRIT_IS_A_DEPENDENCY),
            "CUDA execution provider library /opt/rustsight/libonnxruntime_providers_cuda.so is \
             present but failed to load (libcudart.so.13: cannot open shared object file: No \
             such file or directory)"
        );
        assert_eq!(
            describe_ep_load_failure(ORT_BROKEN_FILE),
            "CUDA execution provider library /opt/rustsight/libonnxruntime_providers_cuda.so is \
             present but failed to load (/opt/rustsight/./libonnxruntime_providers_cuda.so: file \
             too short)"
        );
        // not a provider-library error at all: keep ONNX Runtime's words
        assert_eq!(
            describe_ep_load_failure("some other failure"),
            "ONNX Runtime could not register its CUDA execution provider: some other failure"
        );
    }

    #[test]
    fn misplaced_libraries_are_explained_only_when_they_are_the_problem() {
        let not_found =
            "CUDA execution provider library not found next to the executable (expected \
             /libonnxruntime_providers_shared.so)";
        // started via PATH/symlink while the libraries sit beside the real binary
        let why = misplaced_ep_libs(not_found, Some(Path::new("/opt/rustsight")));
        assert!(why.starts_with(not_found), "{why}");
        assert!(
            why.contains(
                "they are beside the real binary in /opt/rustsight, but ONNX Runtime \
                          looks for them next to the path used to start the program"
            ),
            "{why}"
        );
        assert!(
            why.contains("start it as /opt/rustsight/rustsight"),
            "{why}"
        );
        assert!(why.contains("wrapper script"), "{why}");
        // nothing beside the real binary either: ORT's finding stands alone
        assert_eq!(misplaced_ep_libs(not_found, None), not_found);
        // a different failure is not blamed on the start path
        let broken = "CUDA execution provider library /opt/rustsight/./x.so is present but failed to load (file too short)";
        assert_eq!(
            misplaced_ep_libs(broken, Some(Path::new("/opt/rustsight"))),
            broken
        );
    }

    #[test]
    fn cuda_ep_missing_message_names_the_setting_and_the_files() {
        let msg = cuda_ep_missing_msg(
            "RUSTSIGHT_EMBED_DEVICE",
            "CUDA execution provider library not found next to the executable (expected \
             /opt/rustsight/libonnxruntime_providers_cuda.so)",
        );
        assert!(msg.starts_with(
            "RUSTSIGHT_EMBED_DEVICE=cuda but CUDA execution provider library not found"
        ));
        for needle in [
            "/opt/rustsight/libonnxruntime_providers_cuda.so",
            "libonnxruntime_providers_shared.so",
            "docs/reference.md",
        ] {
            assert!(msg.contains(needle), "{msg} lacks {needle}");
        }
    }

    #[test]
    #[cfg(not(feature = "onnx-rerank-cuda"))]
    fn cuda_setting_is_refused_before_any_probe_without_the_cuda_build() {
        let env = ort_env().unwrap();
        let err = resolve_device(
            env,
            RerankDevice::Cuda,
            "RUSTSIGHT_RERANK_DEVICE",
            "reranker",
        )
        .unwrap_err();
        assert!(
            err.contains("built without the `onnx-rerank-cuda` feature"),
            "{err}"
        );
        assert_eq!(
            resolve_device(env, RerankDevice::Auto, "X", "reranker"),
            Ok(false)
        );
    }

    /// The probe through ONNX Runtime itself. cargo's `copy-dylibs` puts the
    /// CUDA provider libraries beside every test binary of an
    /// `onnx-rerank-cuda` build, so there the registration must succeed on a
    /// host with the CUDA stack; where they are absent it must name the one
    /// ONNX Runtime looked for.
    #[test]
    #[cfg(feature = "onnx-rerank-cuda")]
    fn cuda_provider_registration_follows_the_libraries_beside_the_binary() {
        if !cuda_stack_available() {
            eprintln!("no CUDA runtime stack on this host; skipping");
            return;
        }
        let env = ort_env().unwrap();
        let beside = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let has_libs = [EP_SHARED_LIB, EP_CUDA_LIB]
            .iter()
            .all(|lib| beside.join(lib).is_file());
        match cuda_provider_loads(env) {
            Ok(()) => assert!(
                has_libs,
                "registration succeeded without the libraries in {}",
                beside.display()
            ),
            Err(why) => {
                assert!(
                    !has_libs,
                    "registration failed although the libraries are in {}: {why}",
                    beside.display()
                );
                assert!(
                    why.starts_with(
                        "CUDA execution provider library not found next to the executable"
                    ),
                    "{why}"
                );
            }
        }
    }

    /// End-to-end check with the real model. Downloads ~544 MB (int8) on a
    /// CPU-only host or ~1.1 GB (fp16) where CUDA resolves, on first run
    /// (cached under ~/.rustsight/models afterwards), so it is skipped in
    /// normal offline runs:
    /// `cargo test -p rustsight-providers --features onnx-rerank -- --ignored`
    #[tokio::test]
    #[ignore = "downloads the reranker model on first run; run explicitly with --ignored"]
    async fn real_model_scores_relevant_docs_higher() {
        let rerank = OrtRerank::load(OrtRerankSpec::default()).await.unwrap();
        let docs: Vec<String> = vec![
            "The capital of France is Paris.".into(),
            "Quarterly revenue increased by 12 percent year over year.".into(),
            "Alice loves hiking in the mountains on weekends.".into(),
            "The printer in the office is out of toner again.".into(),
            "Rust compiles to native machine code.".into(),
        ];
        let out = rerank
            .rerank(
                "What is Alice's favorite outdoor activity?",
                &docs,
                docs.len(),
            )
            .await
            .unwrap();
        assert_eq!(out.len(), docs.len());
        assert_eq!(out[0].0, 2, "hiking doc should rank first: {out:?}");
        for (i, s) in out.iter().skip(1) {
            assert!(out[0].1 > *s + 0.05, "scores: {out:?} (doc {i} too close)");
        }
    }
}
