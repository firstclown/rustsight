//! Parity spike: in-process ONNX bge-small-en-v1.5 embeddings (the
//! `RUSTSIGHT_EMBED=local` provider) against vectors produced by
//! sentence-transformers — the code Hindsight's local embedding provider
//! used (RS-9 follow-up #2).
//!
//! Build & run (builds only this example; the CLI binary is untouched):
//! ```text
//! cargo build --release -p rustsight-providers --features onnx-rerank --example embed_parity
//! target/release/examples/embed_parity crates/rustsight-providers/tests/fixtures/embed_bge_small_v1.5.jsonl
//! target/release/examples/embed_parity private.jsonl --batch 32 --device cuda
//! target/release/examples/embed_parity --synthetic 1000          # throughput only
//! ```
//! Downloads the model on first run (cached under ~/.rustsight/models).
//!
//! Input lines are `{"text": "...", "embedding": [...]}` where the
//! embedding is either a JSON array of numbers or a JSON string of a
//! bracketed, comma-separated list (pgvector `::text` — the Hindsight
//! export format). An optional `long` flag on a row is echoed. Output
//! never includes the text: per row only the index, dim, norm, cosine and
//! the `long` flag, then a summary with per-batch latency percentiles.
//! Exit 1 if any dim differs from 384, any norm is off by more than 1e-4,
//! or the minimum cosine is below 0.999; exit 2 on a usage or IO error.
//! `--pooling` exists only to diagnose a failure — `cls_norm` is the
//! production path.
#![cfg(feature = "onnx-rerank")]

use rustsight_core::traits::EmbedProvider;
use rustsight_providers::env::{ProviderEnv, RerankDevice};
use rustsight_providers::{OrtEmbed, OrtEmbedSpec, Pooling};
use serde_json::Value;
use std::time::Instant;

const EXPECTED_DIM: usize = 384;
const MIN_COSINE: f64 = 0.999;
const NORM_TOLERANCE: f64 = 1e-4;
/// Import volume to extrapolate to in `--synthetic` mode.
const IMPORT_TEXTS: f64 = 30_000.0;

#[derive(Default)]
struct Args {
    file: Option<String>,
    batch: Option<usize>,
    device: Option<String>,
    pooling: Option<String>,
    synthetic: Option<usize>,
}

const USAGE: &str = "usage: embed_parity <file.jsonl> [--batch N] [--device cpu|cuda|auto] \
                     [--pooling cls|cls_norm|mean|mean_norm]\n       embed_parity --synthetic N \
                     [--batch N] [--device cpu|cuda|auto]";

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |flag: &str| -> Result<String, String> {
            it.next()
                .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
        };
        match arg.as_str() {
            "--batch" => {
                let v = value("--batch")?;
                args.batch = Some(
                    v.parse()
                        .map_err(|_| format!("--batch {v:?}: expected a number"))?,
                );
            }
            "--device" => args.device = Some(value("--device")?),
            "--pooling" => args.pooling = Some(value("--pooling")?),
            "--synthetic" => {
                let v = value("--synthetic")?;
                args.synthetic = Some(
                    v.parse()
                        .map_err(|_| format!("--synthetic {v:?}: expected a number"))?,
                );
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown flag {other}\n{USAGE}"));
            }
            other => {
                if args.file.replace(other.to_string()).is_some() {
                    return Err(format!("one input file at a time\n{USAGE}"));
                }
            }
        }
    }
    match (&args.file, args.synthetic) {
        (Some(_), Some(_)) => Err(format!("give a file or --synthetic, not both\n{USAGE}")),
        (None, None) => Err(format!("give a file or --synthetic\n{USAGE}")),
        _ => Ok(args),
    }
}

struct Row {
    text: String,
    reference: Vec<f32>,
    long: bool,
}

/// The embedding field as numbers, from a JSON array or from a bracketed
/// comma-separated string (pgvector `::text`).
fn parse_embedding(v: &Value) -> Result<Vec<f32>, String> {
    match v {
        Value::Array(items) => items
            .iter()
            .map(|x| {
                x.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| "non-numeric embedding element".to_string())
            })
            .collect(),
        Value::String(s) => {
            let inner = s
                .trim()
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or("embedding string is not a [..] list")?;
            if inner.trim().is_empty() {
                return Ok(vec![]);
            }
            inner
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f32>()
                        .map_err(|e| format!("bad element: {e}"))
                })
                .collect()
        }
        _ => Err("embedding must be an array or a bracketed string".into()),
    }
}

fn read_rows(path: &str) -> Result<Vec<Row>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut rows = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{path}:{}: bad json: {e}", n + 1))?;
        let text = v["text"]
            .as_str()
            .ok_or_else(|| format!("{path}:{}: missing text", n + 1))?
            .to_string();
        let reference =
            parse_embedding(&v["embedding"]).map_err(|e| format!("{path}:{}: {e}", n + 1))?;
        rows.push(Row {
            text,
            reference,
            long: v["long"].as_bool().unwrap_or(false),
        });
    }
    if rows.is_empty() {
        return Err(format!("{path}: no rows"));
    }
    Ok(rows)
}

/// Cosine of two equal-length vectors (f64 accumulation); `None` when the
/// lengths differ.
fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    Some(dot / (na.sqrt() * nb.sqrt()))
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt()
}

/// `min`, `mean`, and `p50` of the finite samples.
fn stats(samples: &[f64]) -> (f64, f64, f64) {
    let mut sorted: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    (sorted[0], mean, percentile(&sorted, 50.0))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn spec_for(args: &Args) -> Result<OrtEmbedSpec, String> {
    let env = ProviderEnv::from_env()?;
    let mut spec = OrtEmbedSpec::from_provider_env(&env);
    if let Some(batch) = args.batch {
        spec.batch_size = batch.clamp(1, 256);
    }
    if let Some(device) = &args.device {
        spec.device = RerankDevice::parse_var("--device", device)?;
    }
    if let Some(pooling) = &args.pooling {
        spec.pooling = Pooling::parse(pooling)?;
    }
    Ok(spec)
}

/// One batch's shape and wall time.
struct BatchTime {
    rows: usize,
    max_tokens: usize,
    ms: f64,
}

/// One vector per text, timing each `embed` call (one batch of `batch`
/// texts at a time) with the batch's shape.
async fn embed_timed(
    embed: &OrtEmbed,
    texts: &[String],
    batch: usize,
) -> Result<(Vec<Vec<f32>>, Vec<BatchTime>), String> {
    let mut out = Vec::with_capacity(texts.len());
    let mut times = Vec::new();
    for chunk in texts.chunks(batch.max(1)) {
        let max_tokens = chunk
            .iter()
            .map(|t| embed.token_count(t))
            .max()
            .unwrap_or(0)
            .min(embed.max_len());
        let start = Instant::now();
        let vectors = embed
            .embed(chunk.to_vec())
            .await
            .map_err(|e| format!("embedding failed: {e}"))?;
        times.push(BatchTime {
            rows: chunk.len(),
            max_tokens,
            ms: start.elapsed().as_secs_f64() * 1000.0,
        });
        if vectors.len() != chunk.len() {
            return Err(format!(
                "got {} vectors for {} texts",
                vectors.len(),
                chunk.len()
            ));
        }
        out.extend(vectors);
    }
    Ok((out, times))
}

async fn parity_file(path: &str, embed: &OrtEmbed, batch: usize) -> Result<bool, String> {
    let rows = read_rows(path)?;
    let texts: Vec<String> = rows.iter().map(|r| r.text.clone()).collect();
    // Two passes: the first batch after load pays a one-time ONNX Runtime
    // warm-up, so steady-state latency is read off the second pass.
    let (out, cold) = embed_timed(embed, &texts, batch).await?;
    let (_, warm) = embed_timed(embed, &texts, batch).await?;
    let mut cosines = Vec::with_capacity(rows.len());
    let mut norms = Vec::with_capacity(rows.len());
    let mut failures = 0usize;
    for (i, (ours, row)) in out.iter().zip(&rows).enumerate() {
        let cos = cosine(ours, &row.reference);
        let n = norm(ours);
        let long = row.long || embed.truncates(&row.text);
        let bad_dim = ours.len() != EXPECTED_DIM;
        let bad_norm = (n - 1.0).abs() > NORM_TOLERANCE;
        let bad_cos = !cos.is_some_and(|c| c >= MIN_COSINE);
        if bad_dim || bad_norm || bad_cos {
            failures += 1;
        }
        println!(
            "row {:>4}  dim {:>4}  norm {n:.6}  cos {}{}",
            i,
            ours.len(),
            cos.map(|c| format!("{c:.6}"))
                .unwrap_or_else(|| "n/a".into()),
            if long { "  long" } else { "" },
        );
        cosines.push(cos.unwrap_or(f64::NAN));
        norms.push(n);
    }
    let (min, mean, p50) = stats(&cosines);
    let lo = norms.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = norms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let batches = warm.len();
    println!(
        "summary: rows {}  cosine min {min:.6}  mean {mean:.6}  p50 {p50:.6}  \
         norm [{lo:.6}, {hi:.6}]  failures {failures}  batches {batches} (avg {:.1} rows)",
        rows.len(),
        rows.len() as f64 / batches as f64,
    );
    print_latency("first pass after load", &cold);
    print_latency("steady state", &warm);
    Ok(failures == 0)
}

/// `p50` / `p95` / max milliseconds per batch over one pass, then each
/// batch's shape (rows, padded token length) when there are few enough.
fn print_latency(label: &str, times: &[BatchTime]) {
    let mut ms: Vec<f64> = times.iter().map(|t| t.ms).collect();
    ms.sort_by(f64::total_cmp);
    println!(
        "latency ({label}): p50 {:.1} ms  p95 {:.1} ms  max {:.1} ms per batch",
        percentile(&ms, 50.0),
        percentile(&ms, 95.0),
        percentile(&ms, 100.0),
    );
    if times.len() <= 32 {
        let per_batch: Vec<String> = times
            .iter()
            .map(|t| format!("{}x{}={:.0}ms", t.rows, t.max_tokens, t.ms))
            .collect();
        println!(
            "  per batch (rows x padded tokens = ms): {}",
            per_batch.join(" ")
        );
    }
}

async fn synthetic(n: usize, embed: &OrtEmbed, batch: usize) -> Result<(), String> {
    let texts: Vec<String> = (0..n)
        .map(|i| {
            format!(
                "Synthetic memory fact {i}: the agent noted that task {i} finished with status \
                 ok and was archived under project {}.",
                i % 17
            )
        })
        .collect();
    let batch = batch.max(1);
    // one warmup batch so the first timed batch is not paying for lazy init
    let _ = embed.embed(texts[..batch.min(n)].to_vec()).await;
    let start = Instant::now();
    let (out, times) = embed_timed(embed, &texts, batch).await?;
    let elapsed = start.elapsed().as_secs_f64();
    let off_norm = out
        .iter()
        .filter(|v| (norm(v) - 1.0).abs() > NORM_TOLERANCE)
        .count();
    let wrong_dim = out.iter().filter(|v| v.len() != EXPECTED_DIM).count();
    let mut ms: Vec<f64> = times.iter().map(|t| t.ms).collect();
    ms.sort_by(f64::total_cmp);
    println!(
        "synthetic: {n} texts  dim {}  batches {}  batch size {batch}  total {elapsed:.2} s  \
         {:.0} texts/s  p50 {:.1} ms  p95 {:.1} ms per batch  off-norm {off_norm}  \
         wrong-dim {wrong_dim}",
        out.first().map(Vec::len).unwrap_or(0),
        times.len(),
        n as f64 / elapsed,
        percentile(&ms, 50.0),
        percentile(&ms, 95.0),
    );
    println!(
        "extrapolated: {IMPORT_TEXTS:.0} texts at this rate = {:.1} minutes",
        IMPORT_TEXTS / (n as f64 / elapsed) / 60.0
    );
    Ok(())
}

async fn run(args: Args) -> Result<bool, String> {
    let spec = spec_for(&args)?;
    eprintln!(
        "embed_parity: loading {}/{} (batch {}, max_len {}, device {:?}, pooling {:?})",
        spec.repo, spec.repo_file, spec.batch_size, spec.max_len, spec.device, spec.pooling
    );
    let batch = spec.batch_size;
    let embed = OrtEmbed::load(spec).await?;
    if let Some(n) = args.synthetic {
        synthetic(n, &embed, batch).await?;
        return Ok(true);
    }
    let path = args
        .file
        .expect("parse_args requires a file or --synthetic");
    parity_file(&path, &embed, batch).await
}

#[tokio::main]
async fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("embed_parity: {msg}");
            std::process::exit(2);
        }
    };
    match run(args).await {
        Ok(true) => {}
        Ok(false) => {
            eprintln!(
                "embed_parity: FAILED (a dim != {EXPECTED_DIM}, a norm off by > {NORM_TOLERANCE}, \
                 or a cosine < {MIN_COSINE})"
            );
            std::process::exit(1);
        }
        Err(msg) => {
            eprintln!("embed_parity: {msg}");
            std::process::exit(2);
        }
    }
}
