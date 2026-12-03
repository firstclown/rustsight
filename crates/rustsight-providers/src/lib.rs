#[cfg(feature = "onnx-rerank")]
pub mod onnx;
#[cfg(feature = "onnx-rerank")]
pub mod onnx_embed;

pub mod env;
pub mod mock;
pub mod openai;
// The pooling math only has a production caller behind `onnx-rerank`
// (`onnx_embed`); its tests run in every build.
#[cfg_attr(not(feature = "onnx-rerank"), allow(dead_code))]
pub mod pooling;

/// Whether this build includes the in-process ONNX embedding provider
/// (`RUSTSIGHT_EMBED=local`): true when compiled with the `onnx-rerank`
/// feature. Reported by `GET /version` as `features.local_embeddings`, so a
/// deployer can tell a release binary from a plain `cargo build`.
pub const LOCAL_EMBEDDINGS: bool = cfg!(feature = "onnx-rerank");

pub use env::{
    build_mock_providers, build_operation_llms, build_providers, http_client,
    retain_max_completion_tokens, EmbedMode, EmbedSettings, LlmTarget, OperationLlms, ProviderEnv,
    RerankDevice, RerankMode, DEFAULT_EMBED_REPO, DEFAULT_EMBED_REPO_FILE,
};
pub use mock::{FlakyEmbed, FlakyLlm, MockEmbed, MockLlm, MockRerank, SimpleTokenEstimator};
#[cfg(feature = "onnx-rerank")]
pub use onnx::{OrtRerank, OrtRerankSpec};
#[cfg(feature = "onnx-rerank")]
pub use onnx_embed::{OrtEmbed, OrtEmbedSpec};
pub use openai::{ApiRerank, NoopRerank, OpenAiCompat, OpenAiEmbed};
pub use pooling::Pooling;
