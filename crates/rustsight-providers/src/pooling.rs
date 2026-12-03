//! Pure pooling and normalization math for the local ONNX embedding
//! provider ([`crate::onnx_embed`]). The token-level encoder output becomes
//! one vector per text here, with no runtime or model involved, so the
//! tests run in every build (`onnx_embed` itself needs the `onnx-rerank`
//! feature).
//!
//! bge-*-v1.5 sentence embeddings pool the **CLS token** (position 0 of
//! `last_hidden_state`) and **L2-normalize** the result: the model repo's
//! `1_Pooling/config.json` sets `pooling_mode_cls_token: true`, and the
//! vectors sentence-transformers produced for Hindsight are unit-norm. The
//! other variants exist only so the parity example can diagnose a mismatch.

use rustsight_core::{Error, Result};

/// How a `[batch, seq, hidden]` token tensor becomes one vector per text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pooling {
    /// CLS position, not normalized.
    Cls,
    /// CLS position, L2-normalized — the production path for bge-*-v1.5.
    #[default]
    ClsNorm,
    /// Mean over the real tokens (attention mask), not normalized.
    Mean,
    /// Mean over the real tokens, L2-normalized.
    MeanNorm,
}

impl Pooling {
    /// Parses the parity example's `--pooling` values.
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cls" => Ok(Pooling::Cls),
            "cls_norm" => Ok(Pooling::ClsNorm),
            "mean" => Ok(Pooling::Mean),
            "mean_norm" => Ok(Pooling::MeanNorm),
            other => Err(format!(
                "invalid pooling {other:?}: expected cls, cls_norm, mean, or mean_norm"
            )),
        }
    }

    fn normalized(self) -> bool {
        matches!(self, Pooling::ClsNorm | Pooling::MeanNorm)
    }
}

/// L2-normalizes `v` in place. A zero vector is left as is, so a degenerate
/// row surfaces as a bad norm rather than as NaNs.
pub(crate) fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Mean over the real tokens of one row: `hidden` is the row's flat
/// `[seq, width]` states and `mask` its `[seq]` attention slice. Padded
/// positions are excluded, as sentence-transformers does.
fn mean_pool(hidden: &[f32], mask: &[i64], width: usize) -> Vec<f32> {
    let mut sum = vec![0f32; width];
    let mut count = 0usize;
    for (states, &real) in hidden.chunks_exact(width).zip(mask) {
        if real == 0 {
            continue;
        }
        count += 1;
        for (s, h) in sum.iter_mut().zip(states) {
            *s += h;
        }
    }
    if count > 0 {
        for s in &mut sum {
            *s /= count as f32;
        }
    }
    sum
}

/// Turns the flat `[batch, seq, hidden]` encoder output into one vector
/// per text, in input order. Row `i` is pooled over its own tokens (`mask`
/// is the flat `[batch, seq]` attention mask) according to `pooling`.
pub(crate) fn pool_batch(
    hidden: &[f32],
    mask: &[i64],
    seq: usize,
    width: usize,
    pooling: Pooling,
) -> std::result::Result<Vec<Vec<f32>>, String> {
    if seq == 0 || width == 0 || !mask.len().is_multiple_of(seq) {
        return Err(format!(
            "malformed encoder output: seq={seq} width={width} mask_len={}",
            mask.len()
        ));
    }
    let batch = mask.len() / seq;
    if hidden.len() != batch * seq * width {
        return Err(format!(
            "encoder output has {} elements, expected {batch}x{seq}x{width}",
            hidden.len()
        ));
    }
    (0..batch)
        .map(|i| {
            let row = &hidden[i * seq * width..(i + 1) * seq * width];
            let row_mask = &mask[i * seq..(i + 1) * seq];
            let mut v = match pooling {
                Pooling::Cls | Pooling::ClsNorm => row[..width].to_vec(),
                Pooling::Mean | Pooling::MeanNorm => mean_pool(row, row_mask, width),
            };
            if pooling.normalized() {
                l2_normalize(&mut v);
            }
            Ok(v)
        })
        .collect()
}

/// Embeds `texts` in chunks of `batch_size`, concatenating each chunk's
/// vectors in input order; a trailing partial chunk goes to `run` as is.
/// `run` must return exactly one vector per text it was given.
pub(crate) fn embed_in_batches(
    texts: &[String],
    batch_size: usize,
    mut run: impl FnMut(&[String]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(vec![]);
    }
    let mut out = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(batch_size.max(1)) {
        let vectors = run(chunk)?;
        if vectors.len() != chunk.len() {
            return Err(Error::Embed(format!(
                "embedding model returned {} vectors for {} texts",
                vectors.len(),
                chunk.len()
            )));
        }
        out.extend(vectors);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn cls_pooling_takes_position_zero_of_each_row() {
        // batch 2 x seq 3 x width 2; row 1 is padded (its positions 1-2 are junk)
        let hidden = [
            1.0, 2.0, 9.0, 9.0, 9.0, 9.0, //
            3.0, 4.0, 7.0, 7.0, 7.0, 7.0,
        ];
        let mask = [1, 1, 0, 1, 0, 0];
        let out = pool_batch(&hidden, &mask, 3, 2, Pooling::Cls).unwrap();
        assert_eq!(out, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    }

    #[test]
    fn cls_norm_is_unit_length_and_direction_preserved() {
        let hidden = [3.0f32, 4.0, 9.0, 9.0];
        let out = pool_batch(&hidden, &[1, 0], 2, 2, Pooling::ClsNorm).unwrap();
        assert_eq!(out, vec![vec![0.6, 0.8]]);
        let norm = out[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(near(norm, 1.0));
    }

    #[test]
    fn mean_pooling_averages_only_real_tokens() {
        // row: [1,1] [3,3] [100,100]; the last position is padding
        let hidden = [1.0f32, 1.0, 3.0, 3.0, 100.0, 100.0];
        let out = pool_batch(&hidden, &[1, 1, 0], 3, 2, Pooling::Mean).unwrap();
        assert_eq!(out, vec![vec![2.0, 2.0]]);
        // with the padding counted, the mean would differ
        let out = pool_batch(&hidden, &[1, 1, 1], 3, 2, Pooling::Mean).unwrap();
        assert!(near(out[0][0], 104.0 / 3.0));
        // normalized mean: same direction, unit length
        let out = pool_batch(&hidden, &[1, 1, 0], 3, 2, Pooling::MeanNorm).unwrap();
        assert!(near(out[0][0], 1.0 / 2f32.sqrt()) && near(out[0][1], out[0][0]));
    }

    #[test]
    fn l2_normalize_handles_zero_and_scales() {
        let mut v = vec![0.0f32, 0.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.0, 0.0]);
        let mut v = vec![2.0f32, 0.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![1.0, 0.0]);
        // f32 accumulation: a 384-wide vector lands within 1e-5 of unit norm
        // (measured ~1e-6; the parity bar is 1e-4)
        let mut v: Vec<f32> = (0..384).map(|i| (i % 7) as f32 + 0.25).collect();
        l2_normalize(&mut v);
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "{norm}");
    }

    #[test]
    fn pool_batch_rejects_mismatched_shapes() {
        // mask not a whole number of rows
        assert!(pool_batch(&[0.0; 4], &[1, 1, 1], 2, 2, Pooling::Cls).is_err());
        // element count does not match batch x seq x width
        assert!(pool_batch(&[0.0; 5], &[1, 1], 2, 2, Pooling::Cls).is_err());
        assert!(pool_batch(&[0.0; 4], &[1, 1], 2, 0, Pooling::Cls).is_err());
        // an empty batch is fine and yields nothing
        assert_eq!(
            pool_batch(&[], &[], 2, 2, Pooling::ClsNorm).unwrap(),
            Vec::<Vec<f32>>::new()
        );
    }

    #[test]
    fn embed_in_batches_preserves_order_and_partial_tail() {
        // each text maps to a one-element vector holding its index
        let run = |chunk: &[String]| {
            Ok(chunk
                .iter()
                .map(|t| vec![t.parse::<f32>().unwrap()])
                .collect())
        };
        let texts: Vec<String> = (0..7).map(|i| i.to_string()).collect();
        // 7 texts, batch 3: chunks of 3, 3, 1 — the trailing partial batch
        let out = embed_in_batches(&texts, 3, run).unwrap();
        assert_eq!(out, (0..7).map(|i| vec![i as f32]).collect::<Vec<_>>());
        // batch larger than the input: a single chunk
        let out = embed_in_batches(&texts, 100, run).unwrap();
        assert_eq!(out.len(), 7);
        // batch 0 is treated as 1 rather than looping forever
        let out = embed_in_batches(&texts, 0, run).unwrap();
        assert_eq!(out.len(), 7);
        // empty input never calls run
        assert_eq!(
            embed_in_batches(&[], 4, |_| panic!("ran")).unwrap(),
            Vec::<Vec<f32>>::new()
        );
        // a wrong vector count fails the whole call
        let err = embed_in_batches(&texts, 7, |_| Ok(vec![vec![0.0]])).unwrap_err();
        assert!(matches!(err, Error::Embed(_)), "{err}");
    }

    #[test]
    fn pooling_parses_known_variants() {
        assert_eq!(Pooling::parse("cls").unwrap(), Pooling::Cls);
        assert_eq!(Pooling::parse(" CLS_NORM ").unwrap(), Pooling::ClsNorm);
        assert_eq!(Pooling::parse("mean").unwrap(), Pooling::Mean);
        assert_eq!(Pooling::parse("mean_norm").unwrap(), Pooling::MeanNorm);
        assert!(Pooling::parse("max").is_err());
        assert_eq!(Pooling::default(), Pooling::ClsNorm);
    }
}
