//! Local ONNX sentence embeddings (RS-9 follow-up #2).
//!
//! Implements [`EmbedProvider`] with a BERT-style sentence embedding model
//! exported to ONNX and running in-process through the `ort` crate —
//! Hindsight's `local` embeddings provider (default `BAAI/bge-small-en-v1.5`,
//! 384-d), so a deployment that swaps Hindsight for rustsight keeps local
//! embeddings. Compiled only with the `onnx-rerank` feature, which gates
//! the ONNX runtime.
//!
//! Model acquisition is the reranker's: downloaded from HuggingFace on
//! first use into `~/.rustsight/models/<owner>--<repo>/`
//! (`RUSTSIGHT_MODELS_DIR` overrides), usable offline once its `.complete`
//! marker landed, optionally pinned by `RUSTSIGHT_EMBED_MODEL_SHA256`.
//!
//! Embedding: texts are tokenized per batch (truncated at `max_len`,
//! special tokens included, padded to the batch's longest member behind an
//! attention mask), encoded, pooled at the CLS position and L2-normalized
//! — bge-*-v1.5's `pooling_mode_cls_token: true`, and exactly what
//! sentence-transformers produced for the vectors Hindsight stored. No
//! instruction prefix.

use crate::env::{RerankDevice, DEFAULT_EMBED_REPO, DEFAULT_EMBED_REPO_FILE};
use crate::onnx::{
    cuda_missing_msg, cuda_stack_available, ensure_cuda_feature_for, load_tokenizer, ort_env,
    padded_batch, resolve_cached_model, session_on, tensor, truncation_params, EpPreference,
    ModelSource,
};
use crate::pooling::{embed_in_batches, pool_batch, Pooling};
use async_trait::async_trait;
use rustsight_core::traits::EmbedProvider;
use rustsight_core::{Error, Result};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

/// The device setting's name, for error messages.
const EMBED_DEVICE_VAR: &str = "RUSTSIGHT_EMBED_DEVICE";
/// Names the model in startup lines and load errors.
const MODEL_LABEL: &str = "embedding model";
/// Vector widths the load-time probe accepts; anything else means the
/// wrong file or a misread output.
const MIN_DIM: usize = 32;
const MAX_DIM: usize = 8192;

/// How to locate and run the ONNX embedding model for [`OrtEmbed`].
#[derive(Debug, Clone)]
pub struct OrtEmbedSpec {
    /// HuggingFace repo id used for first-run download.
    pub repo: String,
    /// Model file within `repo`.
    pub repo_file: String,
    /// Optional sha256 pin (hex) for the downloaded model file, from
    /// `RUSTSIGHT_EMBED_MODEL_SHA256`.
    pub model_sha256: Option<String>,
    /// Download cache root; defaults to `~/.rustsight/models`.
    pub cache_dir: Option<PathBuf>,
    /// Texts embedded per ONNX session run.
    pub batch_size: usize,
    /// Truncation length for the tokenizer, special tokens included.
    pub max_len: usize,
    /// Which execution provider to run on.
    pub device: RerankDevice,
    /// Token → vector reduction. Production is [`Pooling::ClsNorm`]; the
    /// other variants exist so the parity example can diagnose a mismatch.
    pub pooling: Pooling,
}

impl Default for OrtEmbedSpec {
    fn default() -> Self {
        Self {
            repo: DEFAULT_EMBED_REPO.to_string(),
            repo_file: DEFAULT_EMBED_REPO_FILE.to_string(),
            model_sha256: None,
            cache_dir: None,
            batch_size: 32,
            max_len: 512,
            device: RerankDevice::Cpu,
            pooling: Pooling::ClsNorm,
        }
    }
}

impl OrtEmbedSpec {
    /// Builds a spec from the `RUSTSIGHT_EMBED*` settings in
    /// [`crate::env::ProviderEnv`]; the single source of truth shared by
    /// `build_providers` and tooling.
    pub fn from_provider_env(env: &crate::env::ProviderEnv) -> Self {
        Self {
            repo: env.embed.model_repo.clone(),
            repo_file: env.embed.model_file.clone(),
            model_sha256: env.embed.model_sha256.clone(),
            // `RUSTSIGHT_MODELS_DIR` is one cache for every local model.
            cache_dir: env.rerank_models_dir.clone().map(PathBuf::from),
            batch_size: env.embed.batch,
            max_len: env.embed.max_len,
            device: RerankDevice::parse_var(EMBED_DEVICE_VAR, &env.embed.device)
                .unwrap_or_default(),
            pooling: Pooling::ClsNorm,
        }
    }
}

/// In-process ONNX sentence embedder; see the module docs.
pub struct OrtEmbed {
    core: Arc<EmbedCore>,
}

/// Session + tokenizer state shared between the async [`EmbedProvider`]
/// entry point and the blocking inference task it spawns (the reranker's
/// `OrtCore` shape).
struct EmbedCore {
    session: Mutex<ort::session::Session>,
    tokenizer: Mutex<Tokenizer>,
    /// The model's `input_ids` input (by name, else its first input).
    input_ids_name: String,
    /// The model's `attention_mask` input, when it declares one.
    attention_name: Option<String>,
    /// The model's `token_type_ids` input, when it declares one.
    token_type_name: Option<String>,
    /// Index of the output read as token states: `last_hidden_state` when
    /// present, else the first output (whose rank is checked on the probe).
    output_index: usize,
    pad_id: u32,
    batch_size: usize,
    max_len: usize,
    pooling: Pooling,
    /// Vector width, derived from the probe run at load.
    dim: usize,
}

impl OrtEmbed {
    /// Resolve (downloading if necessary) and load the model, then run one
    /// tiny input to derive the vector width — which also proves the model
    /// actually runs. May download on first run; the blocking loading and
    /// inference happen on the blocking pool. Call once at startup.
    ///
    /// Device policy mirrors the reranker except that CPU is the default:
    /// the model is tiny, and the GPU belongs to the reranker. `auto` picks
    /// CUDA only when this binary was built with `onnx-rerank-cuda` and the
    /// CUDA runtime stack resolves; `cuda` fails loudly instead of
    /// falling back.
    pub async fn load(spec: OrtEmbedSpec) -> std::result::Result<Self, String> {
        let env = ort_env()?;
        let want_cuda = match spec.device {
            RerankDevice::Cpu => false,
            RerankDevice::Cuda => {
                ensure_cuda_feature_for(EMBED_DEVICE_VAR)?;
                if !cuda_stack_available() {
                    return Err(cuda_missing_msg(EMBED_DEVICE_VAR));
                }
                true
            }
            RerankDevice::Auto => cuda_stack_available(),
        };
        let (model_path, tokenizer_path) = resolve_cached_model(&ModelSource {
            repo: &spec.repo,
            repo_file: &spec.repo_file,
            model_sha256: spec.model_sha256.as_deref(),
            cache_dir: spec.cache_dir.as_deref(),
        })
        .await?;
        let core = tokio::task::spawn_blocking(move || {
            EmbedCore::open(env, &model_path, &tokenizer_path, &spec, want_cuda)
        })
        .await
        .map_err(|e| format!("embedding model load task failed: {e}"))??;
        Ok(Self {
            core: Arc::new(core),
        })
    }

    /// Token count of `text` before truncation (diagnostics only).
    pub fn token_count(&self, text: &str) -> usize {
        self.core.token_count(text)
    }

    /// The tokenizer's truncation length (diagnostics only).
    pub fn max_len(&self) -> usize {
        self.core.max_len
    }

    /// Whether `text` exceeds the truncation length (diagnostics only).
    pub fn truncates(&self, text: &str) -> bool {
        self.token_count(text) > self.core.max_len
    }
}

/// The model's declared inputs, matched by their conventional names.
fn input_names(session: &ort::session::Session) -> (String, Option<String>, Option<String>) {
    let names: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let find = |n: &str| names.iter().find(|x| x.as_str() == n).cloned();
    let input_ids = find("input_ids")
        .or_else(|| names.first().cloned())
        .unwrap_or_default();
    // attention_mask by name, else the second input when there is one.
    let attention = find("attention_mask").or_else(|| names.get(1).cloned());
    (input_ids, attention, find("token_type_ids"))
}

/// Index of the token-level output to pool: `last_hidden_state` when the
/// model names it, else the first output.
fn output_index(session: &ort::session::Session) -> usize {
    session
        .outputs()
        .iter()
        .position(|o| o.name() == "last_hidden_state")
        .unwrap_or(0)
}

const PAD_TOKENS: [&str; 3] = ["[PAD]", "<pad>", "<pad0>"];

/// The tokenizer's pad id: its configured padding, else a conventional pad
/// token, else 0. Padding only fills masked positions, so the exact id
/// matters little — but it must be a real token id.
fn pad_id_of(tokenizer: &Tokenizer) -> u32 {
    tokenizer
        .get_padding()
        .map(|p| p.pad_id)
        .or_else(|| PAD_TOKENS.iter().find_map(|t| tokenizer.token_to_id(t)))
        .unwrap_or(0)
}

impl EmbedCore {
    /// Loads the tokenizer and opens the session, then probes the model
    /// for its vector width. Blocking; runs on the blocking pool.
    fn open(
        env: &ort::environment::Environment,
        model_path: &Path,
        tokenizer_path: &Path,
        spec: &OrtEmbedSpec,
        want_cuda: bool,
    ) -> std::result::Result<Self, String> {
        let mut tokenizer = load_tokenizer(tokenizer_path, spec.max_len)?;
        let pad_id = pad_id_of(&tokenizer);
        // Padding is applied per batch (to the longest member), so a fixed
        // padding baked into tokenizer.json is turned off.
        tokenizer.with_padding(None);
        let pref = if want_cuda {
            EpPreference::CudaRequired
        } else {
            EpPreference::Cpu
        };
        let session = match session_on(env, model_path, pref, MODEL_LABEL) {
            Ok(session) => session,
            // Probe passed but the session refused (broken driver etc.):
            // `auto` degrades to CPU quietly, `cuda` already failed above.
            Err(err) if spec.device == RerankDevice::Auto => {
                eprintln!("rustsight: CUDA embeddings unavailable ({err}); falling back to CPU");
                session_on(env, model_path, EpPreference::Cpu, MODEL_LABEL)?
            }
            Err(err) => return Err(err),
        };
        let (input_ids_name, attention_name, token_type_name) = input_names(&session);
        let output_index = output_index(&session);
        let mut core = Self {
            session: Mutex::new(session),
            tokenizer: Mutex::new(tokenizer),
            input_ids_name,
            attention_name,
            token_type_name,
            output_index,
            pad_id,
            batch_size: spec.batch_size.max(1),
            max_len: spec.max_len,
            pooling: spec.pooling,
            dim: 0,
        };
        let dim = core.probe_dim()?;
        if !(MIN_DIM..=MAX_DIM).contains(&dim) {
            return Err(format!(
                "{} {} reported a vector width of {dim}; expected {MIN_DIM}..={MAX_DIM} — \
                 is {}/{} an embedding model?",
                MODEL_LABEL,
                model_path.display(),
                spec.repo,
                spec.repo_file
            ));
        }
        core.dim = dim;
        eprintln!(
            "rustsight: local embeddings: {}/{} (dim {dim}, batch {}, max_len {})",
            spec.repo, spec.repo_file, core.batch_size, core.max_len
        );
        Ok(core)
    }

    /// Token count of `text` *before* truncation (diagnostics only). The
    /// tokenizer truncates while encoding, so truncation is lifted for the
    /// count and restored before the lock is released.
    fn token_count(&self, text: &str) -> usize {
        let Ok(mut tokenizer) = self.tokenizer.lock() else {
            return 0;
        };
        if tokenizer.with_truncation(None).is_err() {
            return 0;
        }
        let count = tokenizer
            .encode(text, true)
            .map(|e| e.get_ids().len())
            .unwrap_or(0);
        let _ = tokenizer.with_truncation(Some(truncation_params(self.max_len)));
        count
    }

    /// One tiny forward pass: proves the model runs and yields its width.
    fn probe_dim(&self) -> std::result::Result<usize, String> {
        let text = ["probe".to_string()];
        let (_, _, _, width) = self.run(&text).map_err(|e| e.to_string())?;
        Ok(width)
    }

    fn embed_all(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        embed_in_batches(texts, self.batch_size, |chunk| self.embed_chunk(chunk))
    }

    /// Tokenizes and embeds one batch — the blocking body of `embed`.
    fn embed_chunk(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (hidden, mask, seq, width) = self.run(texts)?;
        if width != self.dim {
            return Err(Error::Embed(format!(
                "embedding model returned width {width}, expected {}",
                self.dim
            )));
        }
        pool_batch(&hidden, &mask, seq, self.dim, self.pooling).map_err(Error::Embed)
    }

    /// Tokenizes `texts`, runs the encoder, and returns its flat
    /// `[batch, seq, width]` token states plus the flat `[batch, seq]`
    /// attention mask. The tokenizer and session locks never overlap.
    fn run(&self, texts: &[String]) -> Result<(Vec<f32>, Vec<i64>, usize, usize)> {
        let encodings: Vec<Vec<u32>> = {
            let tokenizer = self
                .tokenizer
                .lock()
                .map_err(|_| Error::Embed("tokenizer lock poisoned".to_string()))?;
            let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
            tokenizer
                .encode_batch(inputs, true)
                .map_err(|e| Error::Embed(format!("tokenization failed: {e}")))?
                .into_iter()
                .map(|e| e.get_ids().to_vec())
                .collect()
        };
        let rows: Vec<&[u32]> = encodings.iter().map(|e| e.as_slice()).collect();
        let n = rows.len();
        let seq = rows.iter().map(|r| r.len()).max().unwrap_or(1).max(1);
        let (ids, mask) = padded_batch(&rows, seq, self.pad_id);
        let shape = [n as i64, seq as i64];
        let hidden = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| Error::Embed("embedding session lock poisoned".to_string()))?;
            let mut inputs = ort::inputs![self.input_ids_name.as_str() => tensor(&shape, ids).map_err(Error::Embed)?];
            // Feed only what the model declares.
            if let Some(attention) = &self.attention_name {
                let mask = tensor(&shape, mask.clone()).map_err(Error::Embed)?;
                inputs.push((attention.as_str().into(), mask.into()));
            }
            if let Some(token_type) = &self.token_type_name {
                let zeros = tensor(&shape, vec![0i64; n * seq]).map_err(Error::Embed)?;
                inputs.push((token_type.as_str().into(), zeros.into()));
            }
            let outputs = session
                .run(inputs)
                .map_err(|e| Error::Embed(format!("embedding inference failed: {e}")))?;
            let (out_shape, data) = outputs[self.output_index]
                .try_extract_tensor::<f32>()
                .map_err(|e| Error::Embed(format!("failed to read embedding output: {e}")))?;
            let dims: &[i64] = out_shape;
            if dims.len() != 3 || dims[0] != n as i64 || dims[1] != seq as i64 {
                return Err(Error::Embed(format!(
                    "embedding output has shape {dims:?}, expected [{n}, {seq}, width] — \
                     not a token-level encoder output"
                )));
            }
            data.to_vec()
        };
        let width = hidden.len() / (n * seq);
        Ok((hidden, mask, seq, width))
    }
}

#[async_trait]
impl EmbedProvider for OrtEmbed {
    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        // Tokenization plus CPU inference for a 32 x 512-token batch take
        // tens to hundreds of ms; the whole body moves to the blocking
        // pool so it never stalls the async runtime.
        let core = Arc::clone(&self.core);
        tokio::task::spawn_blocking(move || core.embed_all(&texts))
            .await
            .map_err(|e| Error::Embed(format!("embedding task failed: {e}")))?
    }

    fn dim(&self) -> usize {
        self.core.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_spec_is_hindsight_s_local_model_on_cpu() {
        let spec = OrtEmbedSpec::default();
        assert_eq!(spec.repo, "BAAI/bge-small-en-v1.5");
        assert_eq!(spec.repo_file, "onnx/model.onnx");
        assert_eq!(spec.device, RerankDevice::Cpu);
        assert_eq!(spec.batch_size, 32);
        assert_eq!(spec.max_len, 512);
        assert_eq!(spec.pooling, Pooling::ClsNorm);
    }

    #[test]
    fn spec_follows_the_embed_env_settings() {
        let mut env = crate::env::test_env();
        env.embed.model_repo = "other/model".into();
        env.embed.device = " CUDA ".into();
        env.embed.batch = 8;
        env.embed.max_len = 256;
        env.embed.model_sha256 = Some("ab".repeat(32));
        env.rerank_models_dir = Some("/tmp/models".into());
        let spec = OrtEmbedSpec::from_provider_env(&env);
        assert_eq!(spec.repo, "other/model");
        assert_eq!(spec.device, RerankDevice::Cuda);
        assert_eq!(spec.batch_size, 8);
        assert_eq!(spec.max_len, 256);
        assert_eq!(spec.model_sha256.as_deref(), Some("ab".repeat(32).as_str()));
        assert_eq!(spec.cache_dir, Some(PathBuf::from("/tmp/models")));
        // the production pooling is pinned, whatever the settings say
        assert_eq!(spec.pooling, Pooling::ClsNorm);
    }

    /// End-to-end check with the real model. Downloads ~130 MB on first
    /// run (cached under ~/.rustsight/models afterwards), so it is skipped
    /// in normal runs: `cargo test -p rustsight-providers --features
    /// onnx-rerank -- --ignored`. The sentence-transformers parity suite
    /// lives in `tests/embed_parity.rs`.
    #[tokio::test]
    #[ignore = "downloads the embedding model on first run; run explicitly with --ignored"]
    async fn real_model_embeds_in_order_at_unit_norm() {
        let embed = OrtEmbed::load(OrtEmbedSpec::default()).await.unwrap();
        assert_eq!(embed.dim(), 384);
        let texts: Vec<String> = vec![
            "Paris is the capital of France.".into(),
            String::new(),
            "x".repeat(10_000),
        ];
        let out = embed.embed(texts.clone()).await.unwrap();
        assert_eq!(out.len(), 3);
        for v in &out {
            assert_eq!(v.len(), 384);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "{norm}");
        }
        // deterministic and order-preserving
        let again = embed.embed(texts).await.unwrap();
        assert_eq!(out[0], again[0]);
        assert_eq!(out[2], again[2]);
        // the empty string still yields a (CLS/SEP-only) vector
        assert!(out[1].iter().any(|x| *x != 0.0));
        assert!(embed.truncates(&"word ".repeat(2_000)));
        assert!(!embed.truncates("short"));
        assert!(embed.embed(vec![]).await.unwrap().is_empty());
    }
}
