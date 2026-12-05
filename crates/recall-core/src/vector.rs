use std::collections::HashMap;

/// L2-normalizes a float vector in place and returns it.
pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq <= f32::EPSILON {
        return vec.to_vec();
    }
    let inv = norm_sq.sqrt().recip();
    vec.iter().map(|v| v * inv).collect()
}

/// L2-normalizes an embedding vector and encodes it as compact little-endian `f32` bytes
/// for storage in SQLite's `captures.embedding BLOB` column.
pub fn encode_embedding_f32(vec: &[f32]) -> Vec<u8> {
    let normed = l2_normalize(vec);
    let mut bytes = Vec::with_capacity(normed.len() * 4);
    for v in normed {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Decodes little-endian `f32` bytes back into a vector.
pub fn decode_embedding_f32(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Computes cosine similarity between an already L2-normalized query vector and a stored
/// normalized `f32` BLOB with zero heap allocation.
#[inline]
pub fn cosine_similarity_bytes(query_norm: &[f32], blob: &[u8]) -> f32 {
    if query_norm.is_empty() || blob.len() != query_norm.len() * 4 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (q, chunk) in query_norm.iter().zip(blob.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        dot += q * v;
    }
    dot
}

/// Reciprocal Rank Fusion (RRF) combining lexical FTS5 results and semantic vector results.
/// Returns `(id, rrf_score)` sorted descending by fused score.
pub fn rrf_fuse(
    fts_ids: &[i64],
    vec_ids: &[i64],
    k: f64,
    limit: usize,
) -> Vec<(i64, f64)> {
    let mut scores: HashMap<i64, f64> = HashMap::new();

    for (rank, &id) in fts_ids.iter().enumerate() {
        *scores.entry(id).or_insert(0.0) += 1.0 / (k + (rank as f64) + 1.0);
    }
    // Slight boost (1.15x) to semantic vector rank so cross-lingual matches surface strongly
    for (rank, &id) in vec_ids.iter().enumerate() {
        *scores.entry(id).or_insert(0.0) += 1.15 / (k + (rank as f64) + 1.0);
    }

    let mut ranked: Vec<(i64, f64)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(limit);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_normalizes_and_scores_cosine_similarity() {
        let a = encode_embedding_f32(&[3.0, 4.0, 0.0]);
        let b = encode_embedding_f32(&[6.0, 8.0, 0.0]);
        let c = encode_embedding_f32(&[0.0, 0.0, 5.0]);

        let qa = l2_normalize(&[3.0, 4.0, 0.0]);
        assert!((cosine_similarity_bytes(&qa, &a) - 1.0).abs() < 1e-5);
        assert!((cosine_similarity_bytes(&qa, &b) - 1.0).abs() < 1e-5);
        assert!(cosine_similarity_bytes(&qa, &c).abs() < 1e-5);
    }

    #[test]
    fn rrf_promotes_overlap_and_preserves_semantic_hits() {
        let fts = vec![10, 20, 30];
        let vec_hits = vec![20, 40, 10];
        let fused = rrf_fuse(&fts, &vec_hits, 60.0, 4);
        // 20 is rank 1 in vec and rank 2 in fts -> top fused score
        assert_eq!(fused[0].0, 20);
        assert_eq!(fused[1].0, 10);
        assert_eq!(fused.len(), 4);
    }
}
