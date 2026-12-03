use crate::mock::{MockEmbed, MockLlm, MockRerank};
use crate::openai::{ApiRerank, NoopRerank, OpenAiCompat, OpenAiEmbed};
use rustsight_core::traits::{EmbedProvider, LlmProvider, RerankProvider};
use std::sync::Arc;
use std::time::Duration;

/// Shared HTTP client for all provider calls. Bounded connect + total
/// timeouts so a stalled provider connection can never hang retain/recall
/// — or hold the single-flight consolidation lock — forever. One client
/// across LLM/embed/rerank also gives a shared connection pool.
///
/// The total timeout covers connect through the last body byte: a slow
/// provider that streams a long completion past the wall dies as a
/// transient transport error (retried by the engine). Defaults to 300s
/// because large extraction calls on cheap providers routinely exceed two
/// minutes end-to-end; override with `RUSTSIGHT_HTTP_TIMEOUT_SECS`
/// (clamped to 5–3600, invalid values fall back with a warning).
pub fn http_client() -> Result<reqwest::Client, String> {
    let timeout_secs = var_num("RUSTSIGHT_HTTP_TIMEOUT_SECS", 300, 5, 3600);
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(timeout_secs as u64))
        .build()
        .map_err(|e| format!("http client: {e}"))
}

/// Default HuggingFace repo for CPU runs of the local reranker: an int8
/// dynamic-quant export of bge-reranker-v2-m3 in a single ~544 MB
/// self-contained file. Measured fastest of the available int8 exports on
/// CPU (roughly 3x faster than the onnx-community int8 export on a 16-core
/// x86-64). Override with `RUSTSIGHT_RERANK_MODEL_REPO`.
pub const DEFAULT_RERANK_REPO: &str = "rafa754/bge-reranker-v2-m3";
/// Model file inside [`DEFAULT_RERANK_REPO`] for CPU runs. Its
/// `MatMulInteger` ops are CPU-only, so it is never paired with the CUDA
/// execution provider.
pub const DEFAULT_RERANK_REPO_FILE: &str = "onnx/model_quantized.onnx";
/// Default repo for CUDA runs: the canonical transformers.js/onnx-community
/// export, the only one shipping an fp16 variant, which hits GPU tensor
/// cores (~6x the CPU int8 throughput on a laptop RTX 3050 Ti).
pub const DEFAULT_RERANK_REPO_CUDA: &str = "onnx-community/bge-reranker-v2-m3-ONNX";
/// Model file inside [`DEFAULT_RERANK_REPO_CUDA`] for CUDA runs: ~1.1 GB
/// fp16. Selected automatically whenever the reranker runs on CUDA and
/// neither `RUSTSIGHT_RERANK_MODEL_REPO` nor `RUSTSIGHT_RERANK_MODEL_FILE`
/// was set explicitly.
pub const DEFAULT_RERANK_REPO_FILE_CUDA: &str = "onnx/model_fp16.onnx";

/// Compute device for the reranker cross-encoder, parsed from
/// `RUSTSIGHT_RERANK_DEVICE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RerankDevice {
    /// Use CUDA when the binary was built with `onnx-rerank-cuda` and the
    /// runtime (driver + CUDA libs) is available; otherwise CPU.
    #[default]
    Auto,
    /// Force the CPU execution provider.
    Cpu,
    /// Force CUDA; fails loudly when unavailable instead of falling back.
    Cuda,
}

impl RerankDevice {
    /// Parses `RUSTSIGHT_RERANK_DEVICE`; unknown values are rejected so a
    /// typo can't silently pin the reranker to the wrong device.
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        Self::parse_var("RUSTSIGHT_RERANK_DEVICE", value)
    }

    /// Parses an `auto` / `cpu` / `cuda` device setting, naming `var` in
    /// the error (the reranker and the local embedder each have one).
    pub fn parse_var(var: &str, value: &str) -> std::result::Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(RerankDevice::Auto),
            "cpu" => Ok(RerankDevice::Cpu),
            "cuda" | "gpu" => Ok(RerankDevice::Cuda),
            other => Err(format!(
                "invalid {var} value {other:?}: expected auto, cpu, or cuda"
            )),
        }
    }
}

/// How embeddings are provided, parsed from `RUSTSIGHT_EMBED` (alias
/// `HINDSIGHT_API_EMBEDDINGS_PROVIDER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbedMode {
    /// OpenAI-compatible `/embeddings` endpoint (`RUSTSIGHT_EMBED_BASE_URL`
    /// etc.).
    #[default]
    Api,
    /// In-process ONNX sentence embeddings ([`crate::onnx_embed::OrtEmbed`],
    /// requires the `onnx-rerank` build feature) — Hindsight's `local`
    /// provider.
    Local,
}

impl EmbedMode {
    fn parse(value: &str, var: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "api" | "openai" | "remote" => Ok(EmbedMode::Api),
            "local" | "onnx" => Ok(EmbedMode::Local),
            other => Err(format!(
                "invalid {var} value {other:?}: rustsight supports local (in-process ONNX) \
                 or api/openai (an OpenAI-compatible endpoint)"
            )),
        }
    }
}

/// Default model for local embeddings: the model Hindsight's local provider
/// runs (384-d, CPU-sized). Override with `RUSTSIGHT_EMBED_MODEL_REPO`.
pub const DEFAULT_EMBED_REPO: &str = "BAAI/bge-small-en-v1.5";
/// Model file inside [`DEFAULT_EMBED_REPO`]: the official fp32 ONNX export.
pub const DEFAULT_EMBED_REPO_FILE: &str = "onnx/model.onnx";

/// The `RUSTSIGHT_EMBED*` settings: which provider to use, plus the
/// local-model settings that apply when it is `local`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedSettings {
    pub mode: EmbedMode,
    /// `RUSTSIGHT_EMBED_MODEL_REPO` (alias
    /// `HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL`): HuggingFace repo id.
    pub model_repo: String,
    /// `RUSTSIGHT_EMBED_MODEL_FILE`: model file inside the repo.
    pub model_file: String,
    /// `RUSTSIGHT_EMBED_MODEL_SHA256`: optional hex pin for the downloaded
    /// model file.
    pub model_sha256: Option<String>,
    /// `RUSTSIGHT_EMBED_DEVICE`: `cpu` (default), `cuda`, or `auto`.
    pub device: String,
    /// `RUSTSIGHT_EMBED_BATCH`: texts per ONNX run (default 32).
    pub batch: usize,
    /// `RUSTSIGHT_EMBED_MAX_LEN`: tokenizer truncation length (default 512).
    pub max_len: usize,
}

impl EmbedSettings {
    /// Reads the settings over `lookup` (tests pass a map instead of
    /// mutating the process environment). `RUSTSIGHT_*` names win over
    /// their `HINDSIGHT_API_*` aliases; malformed values are rejected.
    fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self, String> {
        let first = |names: &[&str]| {
            names
                .iter()
                .find_map(|n| lookup(n))
                .filter(|v| !v.is_empty())
        };
        let mode = match first(&["RUSTSIGHT_EMBED"]) {
            Some(v) => EmbedMode::parse(&v, "RUSTSIGHT_EMBED")?,
            None => match first(&["HINDSIGHT_API_EMBEDDINGS_PROVIDER"]) {
                Some(v) => EmbedMode::parse(&v, "HINDSIGHT_API_EMBEDDINGS_PROVIDER")?,
                None => EmbedMode::Api,
            },
        };
        let model_repo = first(&[
            "RUSTSIGHT_EMBED_MODEL_REPO",
            "HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL",
        ])
        .unwrap_or_else(|| DEFAULT_EMBED_REPO.to_string());
        let model_file = first(&["RUSTSIGHT_EMBED_MODEL_FILE"])
            .unwrap_or_else(|| DEFAULT_EMBED_REPO_FILE.to_string());
        let model_sha256 = parse_sha256(
            first(&["RUSTSIGHT_EMBED_MODEL_SHA256"]).as_deref(),
            "RUSTSIGHT_EMBED_MODEL_SHA256",
        )?;
        let device = first(&["RUSTSIGHT_EMBED_DEVICE"]).unwrap_or_else(|| "cpu".to_string());
        RerankDevice::parse_var("RUSTSIGHT_EMBED_DEVICE", &device)?;
        Ok(Self {
            mode,
            model_repo,
            model_file,
            model_sha256,
            device,
            batch: parse_num(
                "RUSTSIGHT_EMBED_BATCH",
                lookup("RUSTSIGHT_EMBED_BATCH").as_deref(),
                32,
                1,
                256,
            ),
            max_len: parse_num(
                "RUSTSIGHT_EMBED_MAX_LEN",
                lookup("RUSTSIGHT_EMBED_MAX_LEN").as_deref(),
                512,
                16,
                8192,
            ),
        })
    }
}

/// How recall reranking is provided, parsed from `RUSTSIGHT_RERANK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RerankMode {
    /// Unset: URL wins, then a local model path, else `NoopRerank` with a
    /// loud accuracy warning.
    #[default]
    Auto,
    /// Local ONNX cross-encoder (`OrtRerank`, requires the `onnx-rerank`
    /// build feature).
    Local,
    /// Remote `/rerank` endpoint (requires `RUSTSIGHT_RERANK_URL`).
    Api,
    /// Explicit opt-out: `NoopRerank`, no warning.
    Off,
}

impl RerankMode {
    /// Parses `RUSTSIGHT_RERANK`; unknown values are rejected (a typo that
    /// silently degraded reranking would be worse than failing to start).
    fn parse(value: Option<String>) -> Result<Self, String> {
        let normalized = value
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_ascii_lowercase);
        match normalized.as_deref() {
            None | Some("auto") => Ok(RerankMode::Auto),
            Some("local") | Some("onnx") => Ok(RerankMode::Local),
            Some("api") | Some("remote") => Ok(RerankMode::Api),
            Some("off") | Some("none") | Some("noop") => Ok(RerankMode::Off),
            Some(other) => Err(format!(
                "invalid RUSTSIGHT_RERANK value {other:?}: expected local, api, off, or auto"
            )),
        }
    }
}

/// One OpenAI-compatible chat endpoint + model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmTarget {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct ProviderEnv {
    pub llm_base_url: String,
    pub llm_api_key: String,
    pub llm_model: String,
    /// Per-operation LLM overrides (`RUSTSIGHT_RETAIN_LLM_*`,
    /// `RUSTSIGHT_REFLECT_LLM_*`, `RUSTSIGHT_CONSOLIDATION_LLM_*`, each
    /// with `_BASE_URL` / `_API_KEY` / `_MODEL`; unset parts inherit the
    /// main LLM's). `None` = the operation uses the main LLM.
    pub retain_llm: Option<LlmTarget>,
    pub reflect_llm: Option<LlmTarget>,
    pub consolidate_llm: Option<LlmTarget>,
    pub embed_base_url: String,
    pub embed_api_key: String,
    pub embed_model: String,
    /// `RUSTSIGHT_EMBED` (api | local) and the local-ONNX model settings;
    /// the three fields above apply to `api` only.
    pub embed: EmbedSettings,
    pub rerank_mode: RerankMode,
    pub rerank_url: Option<String>,
    pub rerank_api_key: String,
    pub rerank_model: String,
    /// `RUSTSIGHT_RERANK_MODEL_PATH`: pre-placed `.onnx` file (or directory
    /// with `model.onnx` + `tokenizer.json`); skips the first-run download.
    pub rerank_model_path: Option<String>,
    /// `RUSTSIGHT_RERANK_MODEL_REPO`: HuggingFace repo for first-run model
    /// download.
    pub rerank_model_repo: String,
    /// `RUSTSIGHT_RERANK_MODEL_FILE`: model file within that repo.
    pub rerank_model_file: String,
    /// `RUSTSIGHT_RERANK_MODEL_SHA256`: optional hex sha256 pin for the
    /// downloaded model file; a mismatching download is refused.
    pub rerank_model_sha256: Option<String>,
    /// `RUSTSIGHT_MODELS_DIR`: download cache root (default
    /// `~/.rustsight/models`).
    pub rerank_models_dir: Option<String>,
    /// `RUSTSIGHT_RERANK_BATCH`: pairs scored per ONNX run (default 16).
    pub rerank_batch_size: usize,
    /// `RUSTSIGHT_RERANK_MAX_LEN`: max tokens per query/doc pair (default
    /// 512).
    pub rerank_max_len: usize,
    /// `RUSTSIGHT_RERANK_DEVICE`: `auto`, `cpu`, or `cuda` (default auto —
    /// CUDA when built with `onnx-rerank-cuda` and available, else CPU).
    pub rerank_device: String,
}

fn var(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

/// First non-empty value among `names`. Every LLM setting also answers to
/// its `HINDSIGHT_API_*` name, so a supervisor that launches `hindsight-api`
/// with that environment can launch rustsight unchanged; the `RUSTSIGHT_*`
/// name wins when both are set.
fn var_any(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| var_opt(n))
}

/// An operation's LLM override: present when any of its three settings is
/// set, with the unset ones inherited from the main LLM.
fn llm_override(op: &str, main: &LlmTarget) -> Option<LlmTarget> {
    llm_override_from(op, main, &var_opt)
}

/// [`llm_override`] over an injectable variable lookup (tests pass a map
/// instead of mutating the process environment).
fn llm_override_from(
    op: &str,
    main: &LlmTarget,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<LlmTarget> {
    let get = |field: &str| {
        lookup(&format!("RUSTSIGHT_{op}_LLM_{field}"))
            .or_else(|| lookup(&format!("HINDSIGHT_API_{op}_LLM_{field}")))
    };
    let (base_url, api_key, model) = (get("BASE_URL"), get("API_KEY"), get("MODEL"));
    if base_url.is_none() && api_key.is_none() && model.is_none() {
        return None;
    }
    let target = LlmTarget {
        base_url: base_url.unwrap_or_else(|| main.base_url.clone()),
        api_key: api_key.unwrap_or_else(|| main.api_key.clone()),
        model: model.unwrap_or_else(|| main.model.clone()),
    };
    (&target != main).then_some(target)
}

fn var_opt(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn var_num(name: &str, default: usize, min: usize, max: usize) -> usize {
    parse_num(name, var_opt(name).as_deref(), default, min, max)
}

/// A numeric setting over an injectable lookup: absent or empty means
/// `default`, out-of-range values clamp to `min..=max`, and an unparsable
/// value warns and falls back to `default`.
fn parse_num(name: &str, value: Option<&str>, default: usize, min: usize, max: usize) -> usize {
    match value {
        Some(v) if !v.is_empty() => v
            .trim()
            .parse::<usize>()
            .map(|n| n.clamp(min, max))
            .unwrap_or_else(|_| {
                eprintln!("rustsight: invalid {name}={v:?}, using default {default}");
                default
            }),
        _ => default,
    }
}

/// Upstream's `DEFAULT_RETAIN_MAX_COMPLETION_TOKENS`.
pub const DEFAULT_RETAIN_MAX_COMPLETION_TOKENS: u64 = 64_000;

/// Output cap for fact extraction, from
/// `RUSTSIGHT_RETAIN_MAX_COMPLETION_TOKENS` or its `HINDSIGHT_API_*` spelling.
pub fn retain_max_completion_tokens() -> u64 {
    retain_max_completion_tokens_from(&var_opt)
}

fn retain_max_completion_tokens_from(lookup: &dyn Fn(&str) -> Option<String>) -> u64 {
    let found = [
        "RUSTSIGHT_RETAIN_MAX_COMPLETION_TOKENS",
        "HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS",
    ]
    .into_iter()
    .find_map(|name| lookup(name).map(|value| (name, value)));
    let Some((name, value)) = found else {
        return DEFAULT_RETAIN_MAX_COMPLETION_TOKENS;
    };
    match value.trim().parse::<u64>() {
        Ok(n) if n > 0 => n,
        _ => {
            eprintln!(
                "rustsight: invalid {name}={value:?}, using default \
                 {DEFAULT_RETAIN_MAX_COMPLETION_TOKENS}"
            );
            DEFAULT_RETAIN_MAX_COMPLETION_TOKENS
        }
    }
}

/// Reads an optional sha256 pin env var, rejecting malformed values at
/// startup — a typo would otherwise only surface as a mismatch after the
/// multi-hundred-MB download finished.
fn validated_sha256(name: &str) -> Result<Option<String>, String> {
    parse_sha256(var_opt(name).as_deref(), name)
}

fn parse_sha256(value: Option<&str>, name: &str) -> Result<Option<String>, String> {
    // Mirror `var_opt`: an empty value means "unset", same as absent.
    let Some(raw) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let hex = raw.trim();
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(Some(hex.to_ascii_lowercase()))
    } else {
        Err(format!(
            "invalid {name}={raw:?}: expected 64 hex characters (sha256)"
        ))
    }
}

impl ProviderEnv {
    pub fn from_env() -> Result<Self, String> {
        let llm_base_url = var_any(&["RUSTSIGHT_LLM_BASE_URL", "HINDSIGHT_API_LLM_BASE_URL"])
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let llm_api_key =
            var_any(&["RUSTSIGHT_LLM_API_KEY", "HINDSIGHT_API_LLM_API_KEY"]).unwrap_or_default();
        let llm_model = var_any(&["RUSTSIGHT_LLM_MODEL", "HINDSIGHT_API_LLM_MODEL"])
            .unwrap_or_else(|| "gpt-4o-mini".to_string());
        let main = LlmTarget {
            base_url: llm_base_url.clone(),
            api_key: llm_api_key.clone(),
            model: llm_model.clone(),
        };
        let retain_llm = llm_override("RETAIN", &main);
        let reflect_llm = llm_override("REFLECT", &main);
        let consolidate_llm = llm_override("CONSOLIDATION", &main);
        let embed_base_url = var("RUSTSIGHT_EMBED_BASE_URL", &llm_base_url);
        let embed_api_key = var("RUSTSIGHT_EMBED_API_KEY", &llm_api_key);
        let embed_model = var("RUSTSIGHT_EMBED_MODEL", "text-embedding-3-small");
        let embed = EmbedSettings::from_lookup(&var_opt)?;
        let rerank_mode = RerankMode::parse(var_opt("RUSTSIGHT_RERANK"))?;
        let rerank_url = var_opt("RUSTSIGHT_RERANK_URL");
        let rerank_api_key = var("RUSTSIGHT_RERANK_API_KEY", &llm_api_key);
        let rerank_model = var("RUSTSIGHT_RERANK_MODEL", "BAAI/bge-reranker-v2-m3");
        let rerank_model_path = var_opt("RUSTSIGHT_RERANK_MODEL_PATH");
        let rerank_model_repo = var("RUSTSIGHT_RERANK_MODEL_REPO", DEFAULT_RERANK_REPO);
        let rerank_model_file = var("RUSTSIGHT_RERANK_MODEL_FILE", DEFAULT_RERANK_REPO_FILE);
        let rerank_model_sha256 = validated_sha256("RUSTSIGHT_RERANK_MODEL_SHA256")?;
        let rerank_models_dir = var_opt("RUSTSIGHT_MODELS_DIR");
        let rerank_batch_size = var_num("RUSTSIGHT_RERANK_BATCH", 16, 1, 128);
        let rerank_max_len = var_num("RUSTSIGHT_RERANK_MAX_LEN", 512, 32, 8192);
        let rerank_device = var("RUSTSIGHT_RERANK_DEVICE", "auto");
        RerankDevice::parse(&rerank_device)?;
        Ok(Self {
            llm_base_url,
            llm_api_key,
            llm_model,
            retain_llm,
            reflect_llm,
            consolidate_llm,
            embed_base_url,
            embed_api_key,
            embed_model,
            embed,
            rerank_mode,
            rerank_url,
            rerank_api_key,
            rerank_model,
            rerank_model_path,
            rerank_model_repo,
            rerank_model_file,
            rerank_model_sha256,
            rerank_models_dir,
            rerank_batch_size,
            rerank_max_len,
            rerank_device,
        })
    }
}

/// Per-operation LLM providers built from the env overrides; `None` means
/// the operation shares the main LLM.
pub struct OperationLlms {
    pub retain: Option<Arc<dyn LlmProvider>>,
    pub reflect: Option<Arc<dyn LlmProvider>>,
    pub consolidate: Option<Arc<dyn LlmProvider>>,
}

pub fn build_operation_llms(env: &ProviderEnv) -> Result<OperationLlms, String> {
    let client = http_client()?;
    let build = |target: &Option<LlmTarget>| -> Option<Arc<dyn LlmProvider>> {
        target.as_ref().map(|t| {
            Arc::new(OpenAiCompat {
                client: client.clone(),
                base_url: t.base_url.clone(),
                api_key: t.api_key.clone(),
                model: t.model.clone(),
            }) as Arc<dyn LlmProvider>
        })
    };
    Ok(OperationLlms {
        retain: build(&env.retain_llm),
        reflect: build(&env.reflect_llm),
        consolidate: build(&env.consolidate_llm),
    })
}

pub type Providers = (
    Arc<dyn LlmProvider>,
    Arc<dyn EmbedProvider>,
    Arc<dyn RerankProvider>,
);

/// Builds the production provider stack. Falls back to `NoopRerank` (raw RRF
/// recall order) only when no reranker is configured, and warns loudly then:
/// the paper attributes a significant share of its benchmark lead to
/// cross-encoder reranking (RS-4). A local embedding model (or reranker)
/// is downloaded and loaded here, so a broken local config fails startup
/// rather than the first retain.
pub async fn build_providers(env: &ProviderEnv) -> Result<Providers, String> {
    let client = http_client()?;
    let llm = Arc::new(OpenAiCompat {
        client: client.clone(),
        base_url: env.llm_base_url.clone(),
        api_key: env.llm_api_key.clone(),
        model: env.llm_model.clone(),
    });
    let embed: Arc<dyn EmbedProvider> = match env.embed.mode {
        EmbedMode::Api => Arc::new(OpenAiEmbed {
            client: client.clone(),
            base_url: env.embed_base_url.clone(),
            api_key: env.embed_api_key.clone(),
            model: env.embed_model.clone(),
            dim_cache: std::sync::Mutex::new(1536),
        }),
        EmbedMode::Local => local_embed(env).await?,
    };
    let rerank: Arc<dyn RerankProvider> = match env.rerank_mode {
        RerankMode::Off => Arc::new(NoopRerank),
        RerankMode::Api => api_rerank(env, &client)?,
        RerankMode::Local => local_rerank(env).await?,
        RerankMode::Auto => match (&env.rerank_url, &env.rerank_model_path) {
            (Some(_), _) => api_rerank(env, &client)?,
            (None, Some(_)) => local_rerank(env).await?,
            (None, None) => {
                warn_no_reranker();
                Arc::new(NoopRerank)
            }
        },
    };
    Ok((llm, embed, rerank))
}

fn api_rerank(
    env: &ProviderEnv,
    client: &reqwest::Client,
) -> Result<Arc<dyn RerankProvider>, String> {
    let url = env.rerank_url.clone().ok_or(
        "RUSTSIGHT_RERANK=api but RUSTSIGHT_RERANK_URL is not set (an HTTP /rerank \
         endpoint, Jina/Cohere-shaped)",
    )?;
    Ok(Arc::new(ApiRerank {
        client: client.clone(),
        url,
        api_key: env.rerank_api_key.clone(),
        model: env.rerank_model.clone(),
    }))
}

#[cfg(feature = "onnx-rerank")]
async fn local_rerank(env: &ProviderEnv) -> Result<Arc<dyn RerankProvider>, String> {
    use crate::onnx::{OrtRerank, OrtRerankSpec};
    let rerank = OrtRerank::load(OrtRerankSpec::from_provider_env(env)).await?;
    Ok(Arc::new(rerank))
}

#[cfg(not(feature = "onnx-rerank"))]
async fn local_rerank(_env: &ProviderEnv) -> Result<Arc<dyn RerankProvider>, String> {
    Err(
        "a local ONNX reranker was requested (RUSTSIGHT_RERANK=local or \
         RUSTSIGHT_RERANK_MODEL_PATH) but this binary was built without the \
         `onnx-rerank` feature; rebuild with `--features onnx-rerank`, or use \
         RUSTSIGHT_RERANK_URL instead"
            .to_string(),
    )
}

#[cfg(feature = "onnx-rerank")]
async fn local_embed(env: &ProviderEnv) -> Result<Arc<dyn EmbedProvider>, String> {
    use crate::onnx_embed::{OrtEmbed, OrtEmbedSpec};
    let embed = OrtEmbed::load(OrtEmbedSpec::from_provider_env(env)).await?;
    Ok(Arc::new(embed))
}

#[cfg(not(feature = "onnx-rerank"))]
async fn local_embed(_env: &ProviderEnv) -> Result<Arc<dyn EmbedProvider>, String> {
    Err(
        "local ONNX embeddings were requested (RUSTSIGHT_EMBED=local or \
         HINDSIGHT_API_EMBEDDINGS_PROVIDER=local) but this binary was built \
         without the `onnx-rerank` feature; rebuild with `--features \
         onnx-rerank`, or use RUSTSIGHT_EMBED=api"
            .to_string(),
    )
}

fn warn_no_reranker() {
    eprintln!(
        "rustsight: WARNING — no reranker configured; recall order falls back to raw \
         reciprocal-rank fusion.\n  The Hindsight paper attributes a significant share of \
         its benchmark lead to cross-encoder reranking, so\n  answer quality will suffer on \
         large memory banks. Fix one of these ways:\n    - run a build with the \
         `onnx-rerank` feature and set RUSTSIGHT_RERANK=local (bge-reranker-v2-m3, in-process, no API cost)\n    - set RUSTSIGHT_RERANK_URL to a /rerank endpoint (Jina/Cohere style)\n    - set RUSTSIGHT_RERANK=off to accept raw RRF ordering and silence this warning"
    );
}

pub fn build_mock_providers() -> Providers {
    (
        Arc::new(MockLlm::demo()),
        Arc::new(MockEmbed::default()),
        Arc::new(MockRerank),
    )
}

/// A `ProviderEnv` with every default, independent of the process
/// environment (tests override individual fields on it).
#[cfg(test)]
pub(crate) fn test_env() -> ProviderEnv {
    let embed = EmbedSettings::from_lookup(&|_| None).expect("defaults are valid");
    ProviderEnv {
        llm_base_url: "https://api.openai.com/v1".into(),
        llm_api_key: String::new(),
        llm_model: "gpt-4o-mini".into(),
        retain_llm: None,
        reflect_llm: None,
        consolidate_llm: None,
        embed_base_url: "https://api.openai.com/v1".into(),
        embed_api_key: String::new(),
        embed_model: "text-embedding-3-small".into(),
        embed,
        rerank_mode: RerankMode::Off,
        rerank_url: None,
        rerank_api_key: String::new(),
        rerank_model: String::new(),
        rerank_model_path: None,
        rerank_model_repo: DEFAULT_RERANK_REPO.into(),
        rerank_model_file: DEFAULT_RERANK_REPO_FILE.into(),
        rerank_model_sha256: None,
        rerank_models_dir: None,
        rerank_batch_size: 16,
        rerank_max_len: 512,
        rerank_device: "auto".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retain_output_cap_prefers_rustsight_name_and_rejects_bad_values() {
        let read = |pairs: &[(&str, &str)]| {
            let map: std::collections::HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            retain_max_completion_tokens_from(&|name| map.get(name).cloned())
        };
        assert_eq!(read(&[]), DEFAULT_RETAIN_MAX_COMPLETION_TOKENS);
        assert_eq!(
            read(&[("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "9000")]),
            9000
        );
        assert_eq!(
            read(&[
                ("HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS", "9000"),
                ("RUSTSIGHT_RETAIN_MAX_COMPLETION_TOKENS", "8000"),
            ]),
            8000
        );
        assert_eq!(
            read(&[("RUSTSIGHT_RETAIN_MAX_COMPLETION_TOKENS", "0")]),
            DEFAULT_RETAIN_MAX_COMPLETION_TOKENS
        );
    }

    #[test]
    fn operation_llm_overrides_inherit_unset_parts() {
        let main = LlmTarget {
            base_url: "https://main/v1".into(),
            api_key: "main-key".into(),
            model: "small".into(),
        };
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            }
        };
        // Nothing set: the operation shares the main LLM.
        assert_eq!(llm_override_from("REFLECT", &main, &env(&[])), None);
        // Only the model set: endpoint and key are inherited.
        assert_eq!(
            llm_override_from(
                "REFLECT",
                &main,
                &env(&[("RUSTSIGHT_REFLECT_LLM_MODEL", "large")])
            ),
            Some(LlmTarget {
                model: "large".into(),
                ..main.clone()
            })
        );
        // The Hindsight spelling works; the rustsight one wins when both exist.
        assert_eq!(
            llm_override_from(
                "RETAIN",
                &main,
                &env(&[
                    ("HINDSIGHT_API_RETAIN_LLM_MODEL", "h-model"),
                    ("HINDSIGHT_API_RETAIN_LLM_BASE_URL", "https://other/v1"),
                    ("RUSTSIGHT_RETAIN_LLM_MODEL", "r-model"),
                ])
            ),
            Some(LlmTarget {
                base_url: "https://other/v1".into(),
                api_key: "main-key".into(),
                model: "r-model".into(),
            })
        );
        // An override identical to the main LLM is no override.
        assert_eq!(
            llm_override_from(
                "CONSOLIDATION",
                &main,
                &env(&[("HINDSIGHT_API_CONSOLIDATION_LLM_MODEL", "small")])
            ),
            None
        );
    }

    #[test]
    fn rerank_mode_parses_known_values() {
        assert_eq!(RerankMode::parse(None), Ok(RerankMode::Auto));
        assert_eq!(RerankMode::parse(Some(String::new())), Ok(RerankMode::Auto));
        assert_eq!(RerankMode::parse(Some("auto".into())), Ok(RerankMode::Auto));
        assert_eq!(
            RerankMode::parse(Some("local".into())),
            Ok(RerankMode::Local)
        );
        assert_eq!(
            RerankMode::parse(Some(" LOCAL ".into())),
            Ok(RerankMode::Local)
        );
        assert_eq!(RerankMode::parse(Some("api".into())), Ok(RerankMode::Api));
        assert_eq!(RerankMode::parse(Some("off".into())), Ok(RerankMode::Off));
        assert_eq!(RerankMode::parse(Some("none".into())), Ok(RerankMode::Off));
        assert!(RerankMode::parse(Some("locall".into())).is_err());
    }

    #[test]
    fn rerank_device_parses_known_values() {
        assert_eq!(RerankDevice::parse(""), Ok(RerankDevice::Auto));
        assert_eq!(RerankDevice::parse("auto"), Ok(RerankDevice::Auto));
        assert_eq!(RerankDevice::parse(" CPU "), Ok(RerankDevice::Cpu));
        assert_eq!(RerankDevice::parse("cuda"), Ok(RerankDevice::Cuda));
        assert_eq!(RerankDevice::parse("gpu"), Ok(RerankDevice::Cuda));
        assert!(RerankDevice::parse("cudaa").is_err());
        assert!(RerankDevice::parse("metal").is_err());
        // the shared parser names the variable it was given
        assert_eq!(
            RerankDevice::parse_var("RUSTSIGHT_EMBED_DEVICE", "gpu"),
            Ok(RerankDevice::Cuda)
        );
        assert_eq!(
            RerankDevice::parse_var("X", "metal"),
            Err("invalid X value \"metal\": expected auto, cpu, or cuda".to_string())
        );
    }

    #[test]
    fn sha256_pin_is_validated_and_normalized() {
        assert_eq!(parse_sha256(None, "X").unwrap(), None);
        assert_eq!(parse_sha256(Some(""), "X").unwrap(), None);
        let pin = format!(" {} ", "aB".repeat(32));
        assert_eq!(
            parse_sha256(Some(&pin), "X").unwrap(),
            Some("ab".repeat(32))
        );
        // wrong length, non-hex characters, and empty-after-trim all fail
        assert!(parse_sha256(Some("a".repeat(63)).as_deref(), "X").is_err());
        assert!(parse_sha256(Some("z".repeat(64)).as_deref(), "X").is_err());
        assert!(parse_sha256(Some("nothex"), "X").is_err());
    }

    fn embed_settings(pairs: &[(&str, &str)]) -> Result<EmbedSettings, String> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        EmbedSettings::from_lookup(&|name| map.get(name).cloned())
    }

    #[test]
    fn embed_settings_default_to_the_api_endpoint() {
        let s = embed_settings(&[]).unwrap();
        assert_eq!(s.mode, EmbedMode::Api);
        assert_eq!(s.model_repo, DEFAULT_EMBED_REPO);
        assert_eq!(s.model_file, DEFAULT_EMBED_REPO_FILE);
        assert_eq!(s.model_sha256, None);
        assert_eq!(s.device, "cpu");
        assert_eq!(s.batch, 32);
        assert_eq!(s.max_len, 512);
        // an empty value counts as unset
        assert_eq!(
            embed_settings(&[("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "")])
                .unwrap()
                .mode,
            EmbedMode::Api
        );
    }

    #[test]
    fn embed_mode_honors_hindsight_aliases_and_rustsight_precedence() {
        // the Hindsight spelling selects local embeddings ...
        assert_eq!(
            embed_settings(&[("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "local")])
                .unwrap()
                .mode,
            EmbedMode::Local
        );
        // ... and its openai spelling is the endpoint
        assert_eq!(
            embed_settings(&[("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "openai")])
                .unwrap()
                .mode,
            EmbedMode::Api
        );
        // the rustsight name wins when both are set, either way round
        assert_eq!(
            embed_settings(&[
                ("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "local"),
                ("RUSTSIGHT_EMBED", "api"),
            ])
            .unwrap()
            .mode,
            EmbedMode::Api
        );
        assert_eq!(
            embed_settings(&[
                ("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "openai"),
                ("RUSTSIGHT_EMBED", " LOCAL "),
            ])
            .unwrap()
            .mode,
            EmbedMode::Local
        );
        // model repo: alias, then rustsight precedence
        let s = embed_settings(&[(
            "HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL",
            "BAAI/bge-base-en-v1.5",
        )])
        .unwrap();
        assert_eq!(s.model_repo, "BAAI/bge-base-en-v1.5");
        let s = embed_settings(&[
            ("HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL", "a/b"),
            ("RUSTSIGHT_EMBED_MODEL_REPO", "c/d"),
        ])
        .unwrap();
        assert_eq!(s.model_repo, "c/d");
        // an unknown provider is refused rather than silently falling back
        let err = embed_settings(&[("HINDSIGHT_API_EMBEDDINGS_PROVIDER", "litellm")]).unwrap_err();
        assert!(
            err.contains("litellm") && err.contains("HINDSIGHT_API_EMBEDDINGS_PROVIDER"),
            "{err}"
        );
        let err = embed_settings(&[("RUSTSIGHT_EMBED", "locall")]).unwrap_err();
        assert!(
            err.contains("RUSTSIGHT_EMBED") && err.contains("locall"),
            "{err}"
        );
    }

    #[test]
    fn embed_model_settings_validate_and_clamp() {
        let pin = "ab".repeat(32);
        let s = embed_settings(&[
            ("RUSTSIGHT_EMBED_MODEL_FILE", "onnx/model_fp16.onnx"),
            ("RUSTSIGHT_EMBED_MODEL_SHA256", &pin),
            ("RUSTSIGHT_EMBED_DEVICE", " CUDA "),
            ("RUSTSIGHT_EMBED_BATCH", "9999"),
            ("RUSTSIGHT_EMBED_MAX_LEN", "8"),
        ])
        .unwrap();
        assert_eq!(s.model_file, "onnx/model_fp16.onnx");
        assert_eq!(s.model_sha256.as_deref(), Some(pin.as_str()));
        // kept verbatim (valid); the embedder normalizes it
        assert_eq!(s.device, " CUDA ");
        assert_eq!(s.batch, 256);
        assert_eq!(s.max_len, 16);
        // malformed pin and device fail closed
        assert!(embed_settings(&[("RUSTSIGHT_EMBED_MODEL_SHA256", "nothex")]).is_err());
        assert!(embed_settings(&[("RUSTSIGHT_EMBED_DEVICE", "metal")]).is_err());
    }

    /// Without the `onnx-rerank` feature, asking for local embeddings is a
    /// startup error that names the fix — not a failure on the first retain.
    #[cfg(not(feature = "onnx-rerank"))]
    #[tokio::test]
    async fn local_embeddings_on_a_featureless_build_fail_at_startup() {
        let mut env = test_env();
        env.embed.mode = EmbedMode::Local;
        let err = match build_providers(&env).await {
            Err(msg) => msg,
            Ok(_) => panic!("expected a startup error"),
        };
        assert!(
            err.contains("onnx-rerank") && err.contains("RUSTSIGHT_EMBED=local"),
            "{err}"
        );
    }

    /// With the feature, `build_providers` wires `RUSTSIGHT_EMBED=local` to
    /// the in-process model and nothing else changes about the stack.
    #[cfg(feature = "onnx-rerank")]
    #[tokio::test]
    #[ignore = "downloads the embedding model on first run; run explicitly with --ignored"]
    async fn local_embeddings_build_the_onnx_embedder() {
        let mut env = test_env();
        env.embed.mode = EmbedMode::Local;
        let (_, embed, _) = build_providers(&env).await.unwrap();
        assert_eq!(embed.dim(), 384);
        let out = embed
            .embed(vec!["Paris is the capital of France.".into()])
            .await
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 384);
    }
}
