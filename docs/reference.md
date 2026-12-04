# Rustsight reference

The full reference: architecture details, every configuration knob, the
Hindsight-compatible API surface, reranking, and prompt parity.
Start with the [README](../README.md) for an overview.

A Hindsight-style agent memory engine written in Rust, designed as an embeddable
component for desktop applications. Implements the architecture of "Hindsight is
20/20: Building Agent Memory that Retains, Recalls, and Reflects"
(arXiv:2512.12818) with prompts informed by the upstream MIT-licensed
vectorize-io/hindsight implementation.

## Architecture
Four memory networks, three operations:

- retain: LLM narrative fact extraction (temporal ranges, typed entities,
  causal links) -> entity resolution (upstream v1.1.0's exact fuzzy model:
  pg_trgm trigram floor + word-by-word gate, 0.5·name + 0.3·co-occurrence +
  0.2·7-day-recency vs 0.6, plus in-batch clustering of new names) ->
  typed graph edges (entity / temporal / semantic / causal) -> dirty-entity
  queue
- recall: four parallel retrieval arms (vector cosine, FTS5 BM25, 2-hop graph
  traversal, parsed temporal window) -> reciprocal rank fusion -> cross-encoder
  rerank with combined scoring (recency + proof-count boosts) -> greedy
  token-budget cut; reflect's pool width is budget-driven (fixed MID = 300
  per arm, upstream defaults)
- reflect: agentic tool loop (search_observations / recall / read_observation /
  finish) shaped by the bank's mission, directives, and disposition traits
  (skepticism, literalism, empathy, bias strength). The loop's `recall` returns
  raw world/experience facts only; observations are searched separately
  (upstream's kind-separated ladder), with query-decomposition guidance, the
  #4567 sufficiency gate on premature "nothing known" finishes, and upstream
  tool budget defaults. Upstream's answer precedence: when the loop stops, a
  closing ask (`_ask_for_done`) forces the `finish` over the full tool
  conversation and that answer wins; the loop's volunteered finish is the
  fallback, and a separate final-synthesis call (map-to-claims/reduce for
  oversized histories) is the last resort. Answers are stripped of inline
  memory ids (harvested into citations); harness-noise content never becomes
  an answer. Opinion formation runs in the background; citations are
  validated against retrieved ids

Background consolidation turns facts into evidence-backed observations;
mental models are standing answers refreshed from the bank.

Storage: a single SQLite file (WAL, FTS5 for BM25, BLOB embeddings mirrored
into a sqlite-vec KNN index - see "Vector index and scale" below). Swap-in
points for other vector backends and Postgres exist via the `MemoryStore`
trait (`search_semantic`).

## Crates
- rustsight-core      types, provider traits, prompts, pipelines
- rustsight-storage   SQLite implementation of `MemoryStore`
- rustsight-providers OpenAI-compatible LLM/embeddings/rerank over HTTP, mocks
- rustsight-server    axum HTTP API + stdio MCP server
- rustsight-cli       CLI binary (`rustsight`)

## Build
    cargo build                 # debug (workspace)
    scripts/build-release       # release binary with the local ONNX models
                                  # (CUDA; --cpu for CPU-only) — required for
                                  # RUSTSIGHT_RERANK=local and
                                  # RUSTSIGHT_EMBED=local. A plain
                                  # `cargo build --release` omits both;
                                  # `GET /version` reports what a binary has
                                  # (`features.local_embeddings`). The CUDA
                                  # build also leaves ONNX Runtime's CUDA
                                  # provider libraries beside the binary in
                                  # target/release/ — they must travel with
                                  # it (see "GPU (CUDA) acceleration")
    scripts/release vX.Y.Z      # release tarball (CUDA build by default,
                                  # --cpu for CPU-only); ships the binary with
                                  # the provider libraries beside it
    cargo test

## Configuration (non-mock mode)
    RUSTSIGHT_LLM_BASE_URL    default https://api.openai.com/v1
    RUSTSIGHT_LLM_API_KEY     required unless --mock
    RUSTSIGHT_LLM_MODEL       default gpt-4o-mini
    RUSTSIGHT_RETAIN_LLM_*    optional per-operation model: _BASE_URL / _API_KEY /
    RUSTSIGHT_REFLECT_LLM_*   _MODEL for retain (extraction), reflect, and
    RUSTSIGHT_CONSOLIDATION_LLM_*  consolidation. Unset parts inherit the main
                              LLM's — e.g. extract with a small model and
                              answer with a large one
    RUSTSIGHT_EMBED_BASE_URL  defaults to RUSTSIGHT_LLM_BASE_URL
    RUSTSIGHT_EMBED_MODEL     default text-embedding-3-small
    RUSTSIGHT_EMBED           api (default) | local. `local` embeds in-process
                               with bge-small-en-v1.5 (384-d) through ONNX —
                               Hindsight's local provider — and ignores the
                               two settings above. Alias (see below):
                               HINDSIGHT_API_EMBEDDINGS_PROVIDER=local
    RUSTSIGHT_EMBED_MODEL_REPO  default BAAI/bge-small-en-v1.5 (alias
                               HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL); downloaded
                               on first use into ~/.rustsight/models/
    RUSTSIGHT_EMBED_MODEL_FILE  default onnx/model.onnx; file inside the repo
    RUSTSIGHT_EMBED_MODEL_SHA256  optional; hex sha256 pin — a downloaded model
                               file whose hash differs is refused
    RUSTSIGHT_EMBED_DEVICE    cpu (default) | cuda | auto. CPU on purpose: tiny
                               model, and the GPU belongs to the reranker
    RUSTSIGHT_EMBED_BATCH     texts per ONNX run (default 32, range 1-256)
    RUSTSIGHT_EMBED_MAX_LEN   truncation length in tokens (default 512, range
                               16-8192); longer texts are cut, as in Hindsight
    RUSTSIGHT_HTTP_TIMEOUT_SECS  total wall for one provider HTTP round trip,
                              connect through last body byte (default 300,
                              clamped 5-3600). Transport-level failures
                              (dropped connection, timeout) are retried like
                              429/5xx
    RUSTSIGHT_RETAIN_MAX_COMPLETION_TOKENS  output cap per fact-extraction
                              call (default 64000, as in Hindsight; lowered
                              automatically for gpt-4o and gpt-4.1). Lower it
                              if your model rejects the default
    RUSTSIGHT_RERANK          local | api | off | auto (default auto; see below)
    RUSTSIGHT_RERANK_URL      optional; any /rerank endpoint (Jina/Cohere style)
    RUSTSIGHT_RERANK_MODEL_PATH  pre-placed ONNX model (file or dir); skips download
    RUSTSIGHT_RERANK_MODEL_SHA256  optional; hex sha256 pin — a downloaded model
                              file whose hash differs is refused
    RUSTSIGHT_RERANK_DEVICE   auto | cpu | cuda (default auto)
    RUSTSIGHT_DB              default ~/.rustsight/rustsight.db
    RUSTSIGHT_VECTOR_INDEX    on | off (default on); off keeps semantic search
                              on the brute-force scan (see "Vector index")
    RUSTSIGHT_ASYNC_RETAIN_CONCURRENCY  async retains run at once through the
                              Hindsight API (default 2, range 1-64)
    RUSTSIGHT_API_TOKEN       optional; bearer token required by every HTTP
                              endpoint except /healthz (see below)
    RUSTSIGHT_API_TOKEN_FILE  optional; read the token from a file instead
    RUSTSIGHT_LLM_OUTPUT_LANGUAGE  write facts, observations and reflect answers
                              in this language (e.g. English); unset keeps
                              each source's own language (see "Multilingual")
    RUSTSIGHT_DEFAULT_TENANT  tenant config layer for banks without their own
                              `tenant` setting (see "Layered configuration")
    RUSTSIGHT_DEFAULT_BANK_TEMPLATE  a bank template (inline JSON, or a path to a
                              JSON file) applied to every new bank; an invalid
                              one stops startup (see "Bank templates")
    RUSTSIGHT_ENABLE_FILE_UPLOAD_API  true | false (default true); the
                              files/retain endpoint (see "File ingest")
    RUSTSIGHT_FILE_PARSER     default parser chain for uploads (default text,html)
    RUSTSIGHT_FILE_CONVERSION_MAX_BATCH_SIZE  files per upload (default 10)
    RUSTSIGHT_FILE_CONVERSION_MAX_BATCH_SIZE_MB  total upload size (default 100)
    RUSTSIGHT_WEBHOOK_URL     optional global webhook for every bank (see
                              "Webhooks"); _SECRET signs it, _EVENT_TYPES is a
                              comma list (default consolidation.completed)
    RUSTSIGHT_WEBHOOK_ALLOWED_HOSTS  hostnames / IPs / CIDRs webhooks may reach
                              despite being private or loopback
    RUSTSIGHT_WEBHOOK_EXPOSE_RESPONSE_BODY  true returns receivers' response
                              bodies from the deliveries API (default false)

Every LLM setting above also answers to its `HINDSIGHT_API_*` name
(`HINDSIGHT_API_LLM_BASE_URL` / `_API_KEY` / `_MODEL`, and the
`HINDSIGHT_API_RETAIN_LLM_*`, `_REFLECT_LLM_*`, `_CONSOLIDATION_LLM_*`
families), so a supervisor that launches `hindsight-api` with that
environment can launch rustsight unchanged; the `RUSTSIGHT_*` name wins
when both are set. Local embeddings have aliases too
(`HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`, `HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL`,
see "Local embeddings" below); the endpoint settings and reranking are
*not* aliased — see the compatibility notes below.

## Hindsight-compatible API (drop-in for Hindsight clients)
`rustsight serve` also speaks the upstream `hindsight-api` wire protocol, so
the official clients (`@vectorize-io/hindsight-client`,
`hindsight-client` for Python) work against it unchanged — point their
`baseUrl` at the rustsight server. Shapes follow hindsight-api 1.2.x; errors
use FastAPI's `{"detail": "..."}` body. The native API (`/banks/...`) is
untouched and served side by side.

    GET    /health, /version                               (public)
    GET    /openapi.json                                   (public; see below)
    GET    /v1/default/banks
    PUT    /v1/default/banks/{bank_id}                     create/update (PATCH too)
    DELETE /v1/default/banks/{bank_id}                     delete bank and contents
    GET    /v1/default/banks/{bank_id}/profile
    GET    /v1/default/banks/{bank_id}/config              (PATCH, DELETE too)
    POST   /v1/default/banks/{bank_id}/memories            retain (sync or async)
    POST   /v1/default/banks/{bank_id}/memories/recall
    POST   /v1/default/banks/{bank_id}/reflect
    GET    /v1/default/banks/{bank_id}/memories/list        browse facts (?state=invalidated)
    GET    /v1/default/banks/{bank_id}/memories/{id}        one memory (PATCH: curate)
    GET    /v1/default/banks/{bank_id}/documents
    GET    /v1/default/banks/{bank_id}/documents/{id}      (DELETE too)
    GET    /v1/default/banks/{bank_id}/operations          list, newest first
    GET    /v1/default/banks/{bank_id}/operations/{id}     async retain status
    POST   /v1/default/banks/{bank_id}/operations/{id}/retry
    POST   /v1/default/banks/{bank_id}/import              bank template (?dry_run=true)
    GET    /v1/default/banks/{bank_id}/export              bank template
    GET    /v1/bank-template-schema                        manifest JSON Schema
    POST   /v1/default/banks/{bank_id}/files/retain        multipart upload, async
    GET    /v1/default/banks/{bank_id}/attachments/{id}    a file's original bytes
    POST   /v1/default/banks/{bank_id}/webhooks            register (GET lists)
    PATCH  /v1/default/banks/{bank_id}/webhooks/{id}       (DELETE too)
    GET    /v1/default/banks/{bank_id}/webhooks/{id}/deliveries

`rustsight serve --host 127.0.0.1 --port 8888 --log-level warning` accepts
the `hindsight-api` command line, and the server drains on SIGTERM as well
as ctrl-c.

What works the Hindsight way:

- **Retain**: `items[]` with `content`, ISO `timestamp` (or `"unset"`),
  `context`, `metadata`, `tags`, `entities`, `document_id`, `update_mode`
  (`replace` deletes the old version's memories and re-extracts; `append`
  extends the stored body and extracts only the new tail). Re-retaining a
  document byte-for-byte is a no-op. `async: true` returns an
  `operation_id` immediately; queued work survives a restart, and
  `RUSTSIGHT_ASYNC_RETAIN_CONCURRENCY` sets how many run at once.
- **Recall**: `types`, `budget` (low/mid/high → 100/300/1000 per arm),
  `max_tokens` (default 4096), `tags` + `tags_match`
  (any / all / any_strict / all_strict / exact), `tag_groups`
  (and / or / not, with `resolve: "fuzzy"` leaves), `query_timestamp`,
  `prefer_observations`, `min_scores.final`, `include.entities`,
  `include.source_facts`, `include.chunks`, `trace`. Results carry `id`,
  `text`, `type`, `entities`, `context`, `metadata`, `tags`, `document_id`,
  `chunk_id`, ISO `occurred_*` / `mentioned_at`, `scores.final`.
- **Reflect**: `budget` (low/mid/high → 5/10/20 loop rounds; default low),
  `max_tokens`, `context`, `tags` / `tags_match` / `tag_groups`,
  `fact_types`, `response_schema` → `structured_output`,
  `include.facts` → `based_on.memories`.
- **Banks**: `name`, `reflect_mission` (aliases `mission`, `background`),
  `disposition`, `retain_mission`, `observations_mission`,
  `enable_observations`, `entity_labels`, `entities_allow_free_form`,
  `memory_defense` (see [Memory Defense](#memory-defense)). A bank
  configured through this API keeps its mission for reflect only, as
  Hindsight does. `PATCH .../config` takes those settings under `updates`
  (plain or `HINDSIGHT_API_*` names) and refuses any other key. Deleting a
  bank cancels its in-flight retains and consolidation.
- **Operations**: list by `status` / `type`, retry failed retains. While
  consolidation has queued work, it appears as one pending `consolidation`
  operation, so waiting for zero open operations includes observations.
- **Documents**: fetch (`original_text`, `memory_unit_count`, tags,
  metadata), list, delete (cascades to the document's memories).
- **Memory curation** (see [Memory curation](#memory-curation)): `PATCH
  /memories/{id}` edits, invalidates or restores one fact with the 1.2.1
  `UpdateMemoryRequest` body; `GET /memories/{id}` adds `state`,
  `invalidation_reason`, `invalidated_at`, `edited_at`; `GET
  /memories/list` takes `state`, `type`, `q`, `document_id`, `entity_id`,
  `tags` / `tags_match`, `limit` / `offset`.

Accepted but not acted on (the request succeeds, the option is ignored):
`observation_scopes`, `strategy`, retain's `resolve_entities`, `min_scores.semantic` /
`keyword` / `reranker`, `rerank.prune` / `dedup`, `temporal_window`,
`exclude_mental_models*`, `apply_all_directives`, `include.tool_calls`
(`trace` is null), the retain-tuning and retrieval-toggle fields of bank
create; on `GET /memories/list`, `consolidation_state`, `time_field` /
`start_date` / `end_date`. `usage` is always null; `consolidated_at` /
`consolidation_failed_at` on memories are always null. Rejected with a 400:
image/file content blocks.

Behavioral differences to know before swapping:

- **Observation scoping is derived, not partitioned.** An observation's tags
  are the union of its evidence facts' tags and tag filters apply to that
  union; consolidation itself still runs per entity across tags
  (`observation_scopes` is ignored). Within one bank, an observation can
  therefore draw on facts from several tag scopes. Use one bank per
  tenant — as Hindsight's own guidance suggests — if tags separate users.
- **Local embeddings need the `onnx-rerank` build.**
  `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local` (or `RUSTSIGHT_EMBED=local`)
  runs bge-small-en-v1.5 in-process and honors
  `HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL`; the vectors are bit-identical to
  sentence-transformers' for the same input (see "Local embeddings" below —
  including why Hindsight's stored *fact* vectors are not reusable). On a
  binary without the feature it is a startup error, not a silent fallback
  to the LLM endpoint.
  Other Hindsight providers (`openai`, `tei`, `litellm`, ...) have no
  equivalent: `openai` maps to the `RUSTSIGHT_EMBED_*` endpoint settings,
  anything else stops startup instead of quietly embedding with the wrong
  model.
- **Reranker** is configured with `RUSTSIGHT_RERANK*` (see below), not
  `HINDSIGHT_API_RERANKER_*`.
- **Storage is one SQLite file** (`RUSTSIGHT_DB`), not Postgres; existing
  Hindsight data is not migrated — re-retain it.
- **Chunks differ in two ways.** Retain splits at 3000 tokens where
  Hindsight splits at 3000 characters, so each chunk holds more text. And
  `include.chunks` draws on the results that survived `max_tokens`, where
  Hindsight uses the ranked results from before that cut.
- **Webhook event types are validated.** Registering an event type other
  than the three below is a 422; Hindsight accepts it and never fires it.
- **File parsers are `text` and `html`.** Hindsight's `markitdown` / `iris`
  are not built in; naming them is the same 400 Hindsight gives for a
  parser the server does not enable. PDF and Office files fail their
  operation until a parser for them is registered.
- **Curation edges are rebuilt inline.** Upstream leaves an edited or
  restored fact's temporal/semantic links to a background graph sweep;
  rustsight rebuilds that fact's entity, temporal and semantic edges in the
  same request. Invalidating also trims the fact from opinion evidence
  (opinions are rustsight-only). Clearing `mentioned_at` resets it to the
  fact's ingest time (it is never null here), and an edit re-embeds the
  fact text alone, as retain does (upstream folds dates and entity names
  into the embedded text).
- Not implemented: mental-model / page / directive
  endpoints, cancelling or deleting operations, the HTTP MCP endpoint, opinions
  via this API (a rustsight-native kind, never returned here).

## OpenAPI description
`GET /openapi.json` (public, no token) returns one OpenAPI 3.1 document for
both surfaces:

- **Native API** (`/healthz`, `/banks/...`): fully described — request
  bodies (`Native*Request` schemas), response shapes, error codes, and the
  bearer-token security scheme. The source is the hand-written
  `crates/rustsight-server/openapi.json`; tests in `http.rs` fail if it
  drifts from the router (paths and methods), from the request-body
  structs (field names and which are required), or from the core types'
  serialized fields and enum values.
- **Hindsight-compatible API** (`/v1/default/...`): paths only, plus the
  `RecallRequest` field list. A recall field is listed only when rustsight
  acts on it, so clients that probe the document for a feature get an
  honest answer. `info.version` stays the Hindsight API version (`1.1.0`).

Native request bodies refuse fields they do not know with a 422 (for
example ``unknown field `kinds` ``) instead of ignoring them, so the schemas
list every field the server acts on and nothing else. Adding a native route
or body field means adding it to `openapi.json` too; the tests point at
whatever is missing.

## HTTP API authentication
Set `RUSTSIGHT_API_TOKEN` (or point `RUSTSIGHT_API_TOKEN_FILE` at a file
containing it) and every HTTP request must carry
`Authorization: Bearer <token>`; `/healthz` stays public for liveness
probes. Without a token the server only serves loopback addresses:
binding a non-loopback `--addr` without auth is refused unless you pass
`--allow-unauth` deliberately. The MCP stdio server needs no token — the
parent process controls the pipe, so it is not exposed.

## Reranking (accuracy-critical)
Recall fuses four retrieval arms with RRF and then reranks with a
cross-encoder — the paper attributes a significant share of its benchmark
lead to that reranking step. Rerank scores are normalized (calibrated [0,1]
scores pass through; logits go through a sigmoid) and modulated by
multiplicative recency and proof-count boosts (upstream's combined
scoring). With no reranker configured, real (non-mock) runs print a loud
warning and fall back to a passthrough reranker — RRF rank order seeded as
the relevance base, still modulated by the boosts (upstream's slim
deployment behavior); set `RUSTSIGHT_RERANK=off` to silence the warning
and accept the accuracy hit.

Three reranker backends:

- `local` (default choice when nothing else is set): an in-process
  bge-reranker-v2-m3 cross-encoder via the `ort` ONNX runtime. Requires a
  binary built with the opt-in feature (it adds ~50-100 MB of runtime):

      cargo build --release -p rustsight-cli --features onnx-rerank          # CPU
      cargo build --release -p rustsight-cli --features onnx-rerank-cuda    # + NVIDIA GPU

   The CUDA build also needs ONNX Runtime's CUDA provider libraries beside
   the binary at run time, found from the path used to start it (see "GPU
   (CUDA) acceleration").

   The model is downloaded from HuggingFace on first use into
  `~/.rustsight/models/` and cached; the cache is marked complete only after
  every file landed, so later starts use it with no network access (offline
  hosts work), and `RUSTSIGHT_RERANK_MODEL_SHA256` can pin the downloaded
  model's hash. `RUSTSIGHT_RERANK_MODEL_PATH` points at
  a pre-placed model for offline hosts. Query/doc pairs are scored in
  batches (`RUSTSIGHT_RERANK_BATCH`, default 16; 16-64 is the sweet spot),
  truncated at `RUSTSIGHT_RERANK_MAX_LEN` tokens (default 512). Rerank
  scores the whole fused pool (uncapped by default, matching upstream).
- `api`: `RUSTSIGHT_RERANK_URL` (+ optional `RUSTSIGHT_RERANK_API_KEY`,
  `RUSTSIGHT_RERANK_MODEL`) pointing at a Jina/Cohere-style `/rerank`
  endpoint.
- mock mode keeps `MockRerank` (identity) — fully offline, unchanged.

### GPU (CUDA) acceleration

`RUSTSIGHT_RERANK_DEVICE=cuda` (or `auto`, the default, when the CUDA stack
is present) runs the reranker on the GPU. Three things to know:

- int8-quantized models have no CUDA kernels for their `MatMulInteger` ops,
  so the CUDA path automatically uses the fp16 export instead (tensor
  cores); CPU runs use the int8 export, which is ~3x faster than fp16 on
  CPU. The device and the default model file are paired automatically;
  explicit `RUSTSIGHT_RERANK_MODEL_REPO`/`_FILE` settings always win.
- ONNX Runtime silently falls back to CPU when CUDA libraries are missing,
  so rustsight probes the stack itself (driver + CUDA 13 runtime libs:
  `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`,
  `libcurand.so.10`) before promising CUDA. `auto` degrades to CPU
  quietly; `cuda` fails with an error naming what is missing.

  The CUDA 13 runtime libs can come from a system CUDA toolkit install or
  from NVIDIA's redistributable archives on `LD_LIBRARY_PATH`; the NVIDIA
  driver must already be installed. Roughly 1.5 GB of extra VRAM is used.
- The CUDA build also needs ONNX Runtime's CUDA execution provider itself:
  two shared libraries that ship beside the binary,
  `libonnxruntime_providers_cuda.so` (~116 MB) and
  `libonnxruntime_providers_shared.so`. ONNX Runtime looks for them in **the
  directory of the path used to start the program**: `./rustsight` and
  `/opt/rustsight/rustsight` look in their own directory, a start through a
  symlink such as `~/.local/bin/rustsight` looks in `~/.local/bin`, and a
  bare `rustsight` found on `PATH` looks in the current working directory —
  never on `LD_LIBRARY_PATH` or the system library path. When either is missing it
  runs the model on CPU with no error and no log line. So before creating a
  CUDA session rustsight has ONNX Runtime load the provider exactly the way
  the session would, and refuses CUDA unless that succeeds — which makes the
  startup line true either way:

  - `cuda` fails naming the file ONNX Runtime looked for. If the libraries
    sit beside the real binary but the process was started through a symlink
    or found on `PATH`, the error says so and names the start path that
    works.
  - `auto` prints `CUDA execution provider library not found next to the
    executable (expected <path>) — reranker running on CPU` and continues
    on CPU.

  The release tarball carries both files: extract the whole archive, keep
  the three files together, and start the binary by a path in that
  directory. To put it on `PATH`, use a wrapper script
  (`exec /opt/rustsight/rustsight "$@"`) rather than a symlink.
  `scripts/build-release` leaves them next to the binary in
  `target/release/` as symlinks into `~/.cache/ort.pyke.io/`, so copying
  the binary alone out of a build tree reproduces the same trap. Release
  assets are named for their flavor:
  `…-unknown-linux-gnu-cuda.tar.gz` ships the libraries, and
  `…-cpu.tar.gz` is the CPU-only binary with no CUDA code at all
  (`device=cuda` is refused there). v0.1.1 and earlier shipped the CUDA
  binary without the libraries.

### Latency added to recall

Measured with `cargo run -p rustsight-providers --features onnx-rerank
--example rerank_latency` (bge-reranker-v2-m3, batch 16, ~60-token docs, 20
rounds; desktop with 16-core laptop CPU and RTX 3050 Ti 4 GB — expect
faster numbers on real desktop GPUs):

    config            50 docs (recall cap)      100 docs
    CPU int8          p50 1.78s   p95 2.33s     p50 3.41s   p95 3.92s
    CUDA fp16         p50 0.29s   p95 0.30s     p50 0.59s   p95 0.59s

Reranking is the dominant cost in recall at full candidate sets; the
pipeline itself (four retrieval arms + fusion) stays in the milliseconds.
Note the int8-on-CUDA trap: registering CUDA for the int8 model runs its
quantized ops on CPU with device copies in between — measured *slower* than
pure CPU, which is why device and model file are paired.

### Local embeddings

`RUSTSIGHT_EMBED=local` (alias `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`)
replaces the OpenAI-compatible `/embeddings` endpoint with an in-process
sentence embedder: `BAAI/bge-small-en-v1.5` (`onnx/model.onnx`, ~130 MB,
384-d), the model Hindsight's `local` provider runs, so a swap keeps the
same embedding space. It rides on the same `onnx-rerank` build feature and
model cache as the reranker: downloaded from HuggingFace on first start
into `~/.rustsight/models/BAAI--bge-small-en-v1.5/`, offline afterwards,
`RUSTSIGHT_EMBED_MODEL_SHA256` pins the download. The vector width is
derived from the model at startup (so a wrong file fails the start, not
the first retain) and must be 32..=8192.

How it embeds, matching sentence-transformers byte for byte in intent:
texts are tokenized per batch (`RUSTSIGHT_EMBED_BATCH`, default 32),
truncated at `RUSTSIGHT_EMBED_MAX_LEN` tokens including the special
tokens (default 512), padded to the batch's longest member behind an
attention mask, encoded, pooled at the CLS position and L2-normalized.
No instruction prefix. The gated suite `cargo test -p
rustsight-providers --features onnx-rerank --test embed_parity -- --ignored`
holds the embedder to cosine ≥ 0.999 against sentence-transformers
references (measured 1.000000 on every row, including a 512-token
truncation case, on both CPU and CUDA), and `examples/embed_parity.rs`
checks any JSONL of `{text, embedding}` rows the same way (numbers only
in its output; see its header).

A Hindsight export needs one caveat: Hindsight embeds each *fact* as
`{fact} (happened in <date>) [{entities}]` (upstream
`augment_texts_with_dates`) while storing the plain fact text, so vectors
Hindsight stored for world/experience facts were computed over text an
export does not carry. Against such an export the plain fact matches its
stored vector only at cosine ~0.93–0.99, while observations (embedded
from their text alone) match at 1.000000. That is a property of the
export, not the model — the same model, pooling and tokenizer produce
bit-identical vectors whenever the input string is the same — and it is
why rustsight embeds the fact text alone and existing Hindsight data has
to be re-retained rather than copied.

`RUSTSIGHT_EMBED_DEVICE` defaults to `cpu` — deliberately unlike the
reranker's `auto`: the model is small enough that the GPU is better spent
on reranking, and a Hindsight deployment's CPU numbers transfer. `cuda`
needs the `onnx-rerank-cuda` build and the same CUDA stack and provider
libraries as the reranker; `auto` picks CUDA when both resolve (and says
so on stderr when the provider libraries are what is missing). Every
setting is read at startup; a bad value is a startup error.

One thing a Hindsight deployer should know: switching a bank between
`local` and an API model changes the embedding space, so memories retained
with one are not semantically retrievable with the other. Pick one per
database (or re-retain).

## Background consolidation
`rustsight serve` and `rustsight mcp` spawn a worker that consolidates dirty
entities automatically: it wakes on a timer (default 5s, set
RUSTSIGHT_CONSOLIDATE_INTERVAL_MS) or immediately when a retain lands
(debounced so bursts coalesce into one pass), then runs consolidation for
every bank with pending work. Retain/recall responses never wait on it, and a
crash mid-pass is safe - dirty rows persist and are re-discovered on the next
tick. Library embedders get the same behavior via
`Engine::spawn_worker(interval, max_entities)` (returns a tokio JoinHandle;
abort it to stop).

## Vector index and scale
The semantic recall arm, and retain's semantic-edge neighbour search, go
through `MemoryStore::search_semantic`. `SqliteStore` answers it from a
[sqlite-vec](https://github.com/asg017/sqlite-vec) `vec0` index (0.1.9,
compiled into the binary, no loadable extension to install; storage cargo
feature `sqlite-vec`, on by default):

- one `vec_f32_<dim>` virtual table per embedding width, partitioned by
  bank, memory kind as a filter column. Memories, observations, and
  opinions are mirrored write-through, in the same transaction as the row.
- tag scopes still filter before the top-k cut: the KNN fetch widens (x4,
  up to vec0's k limit of 4096) until enough admitted rows come back, then
  falls back to the scan.
- a bank uses the index only when it is marked indexed: banks created by an
  index-maintaining store are marked from the start. Banks in a database
  written before RS-7, or written by a build or run without the index
  (`RUSTSIGHT_VECTOR_INDEX=off`, `--no-default-features`, extension failed
  to load), stay on the scan (a one-time stderr note says so) until you run

      rustsight reindex --bank <id>     # or omit --bank for every bank

  `reindex` needs no API key. It rebuilds that bank's index from the stored
  embeddings in one transaction.
- if the extension cannot initialize, the store logs it and runs every
  semantic query as a brute-force scan; nothing else changes.
- vectors wider than 8192 dimensions cannot go in vec0; a bank holding one
  stays on the scan.

sqlite-vec 0.1.x is an **exact** KNN (a flat scan in C), not an approximate
one: results match the scan (recall@10 = 1.000 in the bench), only faster
and without loading every embedding into memory per query. Measured with
`cargo bench -p rustsight-storage --bench semantic` (16-core laptop CPU,
in-memory DB, k = 300, world + experience kinds):

                              brute force    sqlite-vec
    10k vectors  x 384-d      15.9 ms        8.2 ms
    100k vectors x 384-d      131.9 ms       75.7 ms
    10k vectors  x 1536-d     47.9 ms        23.6 ms
    50k vectors  x 1536-d     247.3 ms       115.6 ms
    retain batch, 20 queries,
    50k x 1536-d              1.85 s         2.03 s

Single queries (the recall arm) are about 2x faster. A retain batch is about
break-even: the scan decodes the bank once and reuses it for every new
fact, while the index runs one KNN per fact but never holds the bank's
embeddings in memory (~300 MB at 50k x 1536-d). Rough guidance: up to
~50k memories per bank, either path is fine; at 100k+ x 1536-d, expect
~0.2 s per semantic arm with the index. Going well past that needs a true
ANN index (HNSW, or a newer sqlite-vec with ANN support) behind the same
`search_semantic` seam. Only same-width vectors are compared under the
index; the scan's cosine truncates mismatched widths, so a bank that mixes
embedding models should be re-embedded either way.

## Chunking, retries, and limits
Retain splits long content into token-sized chunks (default ~3000 tokens with a
200-token overlap, measured with the configured token estimator; tunable via
`EngineConfig.chunk_size_tokens` / `chunk_overlap_tokens`, or per tenant or
bank — see "Layered configuration") and extracts each
chunk separately. Chunk-local causal fact indexes are remapped to a global
index before edges are built, and facts re-extracted from the overlap region
(normalized similarity >= 0.9) are stored once. Every provider call (LLM,
embeddings, rerank) in every pipeline — retain, recall, reflect,
consolidation, mental model — retries transient failures
(HTTP 429 / 5xx, surfaced as typed statuses) with exponential
backoff — 3 attempts, 400ms base, both configurable via `retry_max_attempts`
and `retry_base_delay_ms`; other errors (auth, bad requests) fail fast. If a
chunk's extraction output fails to parse (e.g. JSON truncated by an output
token limit), the chunk is re-asked once at half size before the error
surfaces.

## Layered configuration
Settings resolve per request in three layers: **global** (the server's own
configuration — env vars and `EngineConfig`), then a **tenant**, then the
**bank**. The most specific value wins. A tenant is just a named set of
overrides; a bank joins one through its `tenant` setting, or falls back to
`RUSTSIGHT_DEFAULT_TENANT`. Tenants share configuration only — they are not
an isolation or auth boundary (the API token still covers everything).

Layered keys (type-checked on write at either layer; unknown keys are
refused, `null` clears an override):

| Key | Type | Global value |
|---|---|---|
| `chunk_size_tokens` / `chunk_overlap_tokens` | integer | 3000 / 200 |
| `reflect_max_rounds` | integer 1–100 | 8 (native reflect; requests naming a budget keep their own) |
| `reflect_answer_max_tokens` | integer | unset |
| `recall_budget_low` / `_mid` / `_high` | integer (results per arm) | 100 / 300 / 1000 |
| `reranker_max_candidates` | integer (0 = all) | 0 |
| `consolidate_max_facts_per_entity` | integer | 200 |
| `consolidate_dupe_cosine` | number 0–1 | 0.9 |
| `output_language` | string | `RUSTSIGHT_LLM_OUTPUT_LANGUAGE` |
| `retain_mission`, `observations_mission` | string | none |
| `enable_observations`, `entities_allow_free_form` | boolean | true |
| `entity_labels`, `memory_defense` | as in bank config | none |

A bank sets its own overrides (and `tenant`) through the same
`PATCH /v1/default/banks/{id}/config` it already uses; the bank-row settings
(`reflect_mission`, dispositions) are bank-only.

    curl -X PATCH localhost:8888/tenants/acme/config -H 'content-type: application/json' \
        -d '{"updates": {"chunk_size_tokens": 1500, "output_language": "English"}}'
    curl localhost:8888/tenants/acme/config      # the tenant's overrides
    curl localhost:8888/tenants                  # tenant ids
    curl localhost:8888/banks/demo/config        # resolved values + source layer

`GET /banks/{id}/config` reports every key as
`{"value": ..., "source": "default" | "global" | "tenant" | "bank"}`.
CLI: `rustsight tenant list | get T | set T key=value... | join --bank B
--tenant T | resolve --bank B` (values parse as JSON, else as text).

## Multilingual
Content is remembered in the language it was written in. With
`RUSTSIGHT_LLM_OUTPUT_LANGUAGE` unset, extraction, consolidation and
reflect each keep Hindsight's preserve-the-source-language rule: facts are
not translated, entity names stay in their native script, and reflect
answers in the language of the question. Setting it (e.g. `English`)
drops those rules and forces every generated fact, observation and answer
into that language; the setting also answers to
`HINDSIGHT_API_LLM_OUTPUT_LANGUAGE`.

- **Keyword search in CJK.** Chinese, Japanese and Korean are written
  without spaces, so the keyword arm indexes and queries their text as
  overlapping two-character pieces next to ordinary words. A Chinese
  query such as `谷歌工程师` finds facts containing `谷歌` or `工程师`.
  Databases from before this change are re-indexed once, automatically,
  when first opened (only rows containing CJK text are rewritten).
- **Chinese dates in questions.** Queries with Chinese characters also
  understand common relative periods for the temporal arm: 今天, 昨天,
  前天, 上周 / 本周 / 下周 (Monday-start weeks), 上个月 / 本月,
  去年 / 今年 / 前年, 最近三天 / 过去两周 / 近几个月, 十天前,
  `2024年3月5日`, `2024年3月`, `6月1日`. Rarer forms (weekdays, quarters,
  fuzzy ranges) are not recognized yet.

## Bank templates
A template is Hindsight's manifest of a bank's setup:
`{"version": "1", "bank": {...}, "mental_models": [...], "directives": [...]}`.
`GET /v1/default/banks/{id}/export` produces one and
`POST /v1/default/banks/{id}/import` applies one (creating the bank if
needed; `?dry_run=true` validates and changes nothing). `rustsight template
export --bank B` and `rustsight template import --bank B --file t.json
[--dry-run]` do the same locally.

- `bank` takes the settings `PATCH /config` takes (missions, observation
  toggle, entity labels, dispositions, Memory Defense). Any other Hindsight
  setting with a non-null value is refused by name with a 400, rather than
  accepted and ignored. Export lists only the settings explicitly set.
- `mental_models` match by `id`, `directives` by `name`: new ones are
  created, changed ones updated, unchanged ones left alone (empty `tags`
  keep the stored tags). An imported mental model starts empty and fills
  on its next refresh; no refresh operation is queued, so
  `operation_ids` is always empty.
- Directives are named hard rules for reflect (`content`, `priority`,
  `is_active`, `tags`). Active ones go into the reflect prompts, highest
  priority first. Untagged directives always apply; tagged ones only to
  reflects whose tag filter matches them, as in Hindsight. The free-text
  `directives` of the native bank API still works and is placed first.
- `RUSTSIGHT_DEFAULT_BANK_TEMPLATE` is applied once, when a bank is created
  by any path (retain, config, webhooks, import). Later changes to the bank
  are never overwritten by it.
- Validation follows Hindsight's two 400 messages: `Template schema
  validation failed: ...` (types, versions above 1, duplicate ids or
  names, mental model ids with `/`) and `Template validation failed: ...`
  (empty names, queries or contents).

## File ingest
`POST /v1/default/banks/{id}/files/retain` takes Hindsight's multipart
upload: one or more `files` parts plus a `request` JSON part with an
optional `parser` (a name or an ordered fallback list) and
`files_metadata` (one entry per file: `document_id`, `context`, `tags`,
`metadata`, `timestamp`, `parser`). It is always asynchronous and answers
`{"operation_ids": [...]}`, one `file_convert_retain` operation per file.

Each file's bytes are stored with its document (generated as
`file_<uuid>` when not given) before the response returns, so a restart
resumes the work. The operation converts the bytes with the parser chain
and retains the text like a JSON retain item — Memory Defense, tags and
timestamps apply — and every resulting fact carries `attachment_id` and
`filename` in its metadata. `GET /v1/default/banks/{id}/attachments/{attachment_id}`
serves the original bytes with the uploaded Content-Type.

- Parsers: `text` (UTF-8 text, markdown, CSV, JSON, YAML, XML, source code;
  declines HTML and binaries) and `html` (visible text: scripts, styles and
  comments dropped, entities decoded). A chain tries each in order until
  one succeeds; the default chain is `RUSTSIGHT_FILE_PARSER` (`text,html`).
  Embedders add converters with `Engine::with_parsers` and a
  `rustsight_core::files::FileParser`.
- Limits: `RUSTSIGHT_FILE_CONVERSION_MAX_BATCH_SIZE` files (10) and
  `_MB` total megabytes (100) per request; more is a 400, as are an
  unavailable parser, a `files_metadata` count that does not match the files,
  and per-file fields placed at the top level of `request`.
- Attachment ids are the first 12 hex characters of the file's sha256.
  Re-uploading into a document replaces its attachment once the new retain
  succeeds; deleting the document or the bank deletes its attachments.
- Hindsight converts in one operation and retains in a second; here one
  operation does both, so waiting on the returned id covers the retain.
- Locally: `rustsight retain --bank B --file notes.md [--parser text]
  [--document-id D]` runs the same conversion in-process.

## Webhooks
Rustsight reports three lifecycle events, with Hindsight's names, statuses
and payloads:

| Event | Fires | `status` | `data` |
|---|---|---|---|
| `retain.completed` | once per document, after its memories are stored | `completed` | `document_id`, `tags`, `memory_unit_count` (0 = extraction found nothing) |
| `consolidation.completed` | after each consolidation pass that had queued work | `completed` / `failed` | `observations_created` / `_updated` / `_deleted`, or `error_message` |
| `memory_defense.triggered` | when [Memory Defense](#memory-defense) redacts or blocks an item | `redact` / `block` | `action`, `detector`, `document_id`, `matched_types`, `message`, `hits` (fingerprints only) |

The body is `{"event_id", "event", "bank_id", "operation_id", "status",
"timestamp", "data"}`; `event_id` is shared by every delivery of one event
and stable across retries, so receivers dedupe on it. All items of one
retain request share an `operation_id`.

Register webhooks per bank through the Hindsight API
(`POST /v1/default/banks/{id}/webhooks` with `url`, `secret`, `event_types`,
`enabled`, `http_config: {method, timeout_seconds, headers, params}`), or
set one global webhook with `RUSTSIGHT_WEBHOOK_URL`. Secrets are never
returned. Delivery follows Hindsight:

- Headers `X-Hindsight-Event`, `X-Hindsight-Event-Id`,
  `X-Hindsight-Delivery-Id`; with a secret, `X-Hindsight-Signature` and
  `X-Hub-Signature-256` (`sha256=<HMAC-SHA256 of the body>`) plus
  `X-Hindsight-Signature-V2` (`t=<unix secs>,v1=<HMAC of "<t>.<body>">`,
  for replay windows). Custom headers cannot override the Hindsight ones.
- A non-2xx answer or a transport failure retries after 5s, 5m, 30m, 2h and
  5h (six attempts in all), then the delivery is `failed`. Deliveries are
  stored when the event fires, so a restart resumes them. They are not
  operations: waiting for zero pending operations never waits on a webhook.
- **SSRF guard.** Loopback, private, link-local (incl. the cloud metadata
  address), CGNAT, reserved and multicast destinations are refused unless
  `RUSTSIGHT_WEBHOOK_ALLOWED_HOSTS` lists the host or a covering IP/CIDR —
  IP literals at registration, every resolved address at delivery (the
  connection is pinned to the checked addresses; redirects are not
  followed). For a receiver on the same machine, set
  `RUSTSIGHT_WEBHOOK_ALLOWED_HOSTS=127.0.0.1`.
- `GET .../webhooks/{id}/deliveries` lists attempts, status codes and
  errors, newest first (`limit`, `cursor`).

Embedders get the same events without HTTP: `Engine::with_event_sink`
(or `set_event_sink` on a shared engine) takes any
`rustsight_core::events::EventSink`.

## Memory Defense
Opt-in, per-bank screening of everything retained for secrets and PII — a
port of upstream hindsight-api 1.2.1's regex Memory Defense. The catalog is
upstream's 46 patterns verbatim: LLM-provider keys (Anthropic, OpenAI,
Google, xAI, Groq, Hugging Face, …), cloud and CI credentials (AWS, GitHub,
GitLab, npm, PyPI, DigitalOcean), payment and chat tokens (Stripe, Square,
Slack, Twilio, SendGrid, Discord, Telegram, …), database URLs with embedded
passwords, PEM private-key headers, JWTs, Luhn-checked card numbers and US
SSNs. Token boundaries are ASCII-only, so a key embedded in Chinese or
Japanese prose still matches. `tests/memory_defense_parity.rs` holds the
Rust port to upstream's own output (`scripts/defense-goldens` regenerates the
fixture from the vendored source).

Configure it with the bank setting `memory_defense`:

```json
{"enabled": true, "rules": [{"on": "sensitive_data", "action": "redact"}]}
```

- `redact` replaces each match with `[REDACTED:<label>]` (e.g.
  `[REDACTED:github_token]`) **before** chunking and extraction, so the
  document body, chunks, facts and embeddings never see the secret. The
  retain response's `defense` field lists the matched labels with
  fingerprinted previews (`ghp_...AAAA`), never the raw value.
- `block` refuses the item: native retain answers 422; a Hindsight-API batch
  drops blocked items and retains the rest, or answers 422 with
  `{"detail": {"violations": [{"index", "detector", "message"}]}}` when every
  item is blocked.
- `allow`, `enabled: false`, or no setting: no screening. Rules naming
  another detector are accepted and ignored. A malformed policy is refused
  when written, and a retain under one fails rather than skipping screening.

Set it with `PATCH /v1/default/banks/{id}/config`
(`{"updates": {"memory_defense": {...}}}`) or
`rustsight bank-set --bank b --memory-defense '<json>'` (`off` removes it).
The patterns target high-confidence prefixes; context-dependent secrets
(a bare 40-character string next to the word "cohere") are out of scope, as
upstream.

## Memory curation
Fix or retire a single extracted fact without touching its document (RS-22,
upstream's "Curate memory unit"). Only world/experience facts can be
curated; observations are derived and regenerate from their sources.

- **Edit** — any of `text`, `context`, `occurred_start`, `occurred_end`,
  `mentioned_at` (ISO 8601; `""` clears, omitted leaves unchanged, an
  explicit `null` on a date clears it), `fact_type` (`world` /
  `experience`), `entities` (replaces the set; `[]` detaches all). The fact
  is re-embedded and re-indexed, stamped `edited_at`, every observation
  citing it is deleted, its entity/temporal/semantic edges are rebuilt, and
  its entities (old and new) are queued for consolidation. **Causal edges
  survive edits.** `resolve_entities: true` (default) resolves names like
  retain does (fuzzy matching may land a near-miss on an existing entity);
  `false` reuses an entity only on a case-insensitive name match, which is
  what hand corrections want.
- **Invalidate** (`state: "invalidated"`, optional `reason`) — moves the fact
  into an archive table, so recall (all four arms), reflect, consolidation
  and the graph never see it. Its FTS row, vector, entity links and edges go;
  its entity links and causal edges are snapshotted; observations citing it
  are deleted and their entities re-queued. Invalidating an archived fact
  with a `reason` only updates the reason.
- **Restore** (`state: "valid"`) — moves it back: re-embeds, re-links the
  entities that still exist, restores causal edges whose other end is live,
  rebuilds its other edges and re-queues consolidation.
- An edit plus `state: "invalidated"` in one request edits, then archives.
  Editing an archived fact is a 400 (restore it first); an empty request is
  a 422, a non-UUID id or an observation a 400, an unknown id a 404.
- There is no permanent single-fact delete (as upstream). Archived facts are
  purged with their document (delete, or `update_mode: replace`) and with
  their bank.

Surfaces: the compat API above; native `GET|PATCH
/banks/{bank_id}/memories/{memory_id}` (same body, native `MemoryUnit`
response with ms timestamps); MCP tools `get_memory`, `list_memories`,
`update_memory` and `invalidate_memory` (`restore: true` brings a fact back;
annotated destructive); and the CLI:

    rustsight memory list --bank demo [--state invalidated] [--type world] [--q text]
    rustsight memory get --bank demo <id>
    rustsight memory edit --bank demo <id> --text "..." [--entity Name ...] [--clear-entities] [--fuzzy-entities]
    rustsight memory invalidate --bank demo <id> [--reason "..."]
    rustsight memory restore --bank demo <id>

The CLI takes `--entity` names literally unless `--fuzzy-entities` is given.

## Offline demo (no API key)
    rustsight --mock --db /tmp/demo.db retain --bank demo \
        --content "Last week Alice joined Google. Alice works on search infrastructure."
    rustsight --mock --db /tmp/demo.db consolidate --bank demo
    rustsight --mock --db /tmp/demo.db recall --bank demo --query "Where does Alice work?"
    rustsight --mock --db /tmp/demo.db reflect --bank demo --query "What should I know about Alice?"

## Upstream prompts, sync, and parity tests
The retain extraction prompts rustsight sends are the upstream Hindsight
production prompts, vendored at a pinned release (`v1.1.0`, commit
`a5a619b5`) under `crates/rustsight-core/prompts/upstream/<tag>/` and ported
byte-for-byte into `crates/rustsight-core/src/prompts/upstream/`
(`crates/rustsight-core/prompts/upstream/PROMPTS_VERSION` records the pin).

Two scripts manage them:

    scripts/prompt-sync      # re-vendor the pinned upstream files and diff
                             # against the previous vendor to surface changes
    scripts/prompt-goldens   # regenerate texts.rs + golden fixtures by
                             # running the vendored upstream builders
                             # (needs python3 + pydantic; no network)

The parity suite (`cargo test -p rustsight-core --test
upstream_prompt_parity`) asserts the Rust builders produce output
byte-identical to fixtures generated from the upstream Python itself — 35
cases covering extraction (default/verbose/custom/labels/language modes and
the chunk user message), consolidation (system/mission/input), and reflect
(the full tools-prompt branch matrix plus final system/user prompts).
Divergences — where the engine intentionally differs (JSON-mode output
envelope, lenient parsing, per-entity consolidation passes, the reflect tool
loop's own tool set) — are recorded in
`crates/rustsight-core/prompts/upstream/DIVERGENCES.md`.

## Serve
    rustsight serve --addr 127.0.0.1:8888
    curl -X POST localhost:8888/banks/demo/retain -H 'content-type: application/json' \
        -d '{"content": "Alice joined Google."}'
    curl -X POST localhost:8888/banks/demo/recall -H 'content-type: application/json' \
        -d '{"query": "Where does Alice work?"}'

## MCP (stdio)
    rustsight mcp --bank demo
    tools: retain(bank_id?, content), recall(bank_id?, query), reflect(bank_id?, query),
           get_memory(memory_id), list_memories(type?, q?, state?, limit?, offset?, tags?),
           update_memory(memory_id, text?, context?, occurred_*?, mentioned_at?,
                         fact_type?, entities?, resolve_entities?),
           invalidate_memory(memory_id, reason?, restore?)
    JSON-RPC over newline-delimited stdin; malformed lines get a -32700
    parse error, lines over 10 MiB a -32600 and are discarded

## Roadmap
- true ANN (HNSW) vector backend beyond ~100k memories per bank
- knowledge-page fs mount
- full TEMR recall parity (per-fact_type arms; see RS-15 in NEXT_STEPS.md)
- golden-pin the hand-ported final-synthesis builders via scripts/prompt-goldens
