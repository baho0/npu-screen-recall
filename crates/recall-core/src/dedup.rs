use std::collections::HashSet;

use image::{DynamicImage, RgbImage, RgbaImage};

/// Computes a 64-bit difference hash (dHash) over a 9x8 grayscale grid.
///
/// Adjacent horizontal pixels are compared (`left > right`) across 8 rows of 8 pairs,
/// yielding a compact perceptual fingerprint resilient to minor compression/brightness noise.
pub fn compute_dhash_image(img: &DynamicImage) -> u64 {
    let small = img.resize_exact(9, 8, image::imageops::FilterType::Triangle);
    let gray = small.to_luma8();
    dhash_from_luma_9x8(gray.as_raw())
}

pub fn compute_dhash_rgb(img: &RgbImage) -> u64 {
    compute_dhash_image(&DynamicImage::ImageRgb8(img.clone()))
}

pub fn compute_dhash_rgba(img: &RgbaImage) -> u64 {
    compute_dhash_image(&DynamicImage::ImageRgba8(img.clone()))
}

fn dhash_from_luma_9x8(luma: &[u8]) -> u64 {
    debug_assert_eq!(luma.len(), 72);
    let mut hash: u64 = 0;
    let mut bit = 0u32;
    for y in 0..8 {
        let row = y * 9;
        for x in 0..8 {
            if luma[row + x] > luma[row + x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

#[inline]
pub fn is_visually_similar(prev_hash: u64, curr_hash: u64, threshold: u32) -> bool {
    hamming_distance(prev_hash, curr_hash) <= threshold
}

/// Computes a 64-bit SimHash over normalized tokens (word unigrams + bigrams)
/// so that scrolled or slightly mutated screen text maps to nearby hashes.
pub fn compute_simhash(text: &str) -> u64 {
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.chars().count() >= 2)
        .map(|s| s.to_lowercase())
        .collect();

    if tokens.is_empty() {
        return 0;
    }

    let mut acc = [0i64; 64];

    // Word unigrams (weight 2)
    for tok in &tokens {
        let h = fnv1a_64(tok.as_bytes());
        accumulate_bits(&mut acc, h, 2);
    }

    // Word bigrams (weight 1) for positional sensitivity
    for win in tokens.windows(2) {
        let mut combined = String::with_capacity(win[0].len() + win[1].len() + 1);
        combined.push_str(&win[0]);
        combined.push(' ');
        combined.push_str(&win[1]);
        let h = fnv1a_64(combined.as_bytes());
        accumulate_bits(&mut acc, h, 1);
    }

    let mut out = 0u64;
    for (i, &score) in acc.iter().enumerate() {
        if score > 0 {
            out |= 1u64 << i;
        }
    }
    out
}

#[inline]
fn accumulate_bits(acc: &mut [i64; 64], hash: u64, weight: i64) {
    for (i, slot) in acc.iter_mut().enumerate() {
        if (hash >> i) & 1 == 1 {
            *slot += weight;
        } else {
            *slot -= weight;
        }
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x00000100000001b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[inline]
pub fn is_text_duplicate(prev_simhash: u64, curr_simhash: u64, threshold: u32) -> bool {
    if prev_simhash == 0 || curr_simhash == 0 {
        return false;
    }
    hamming_distance(prev_simhash, curr_simhash) <= threshold
}

/// Extracts only newly appeared lines relative to `previous_text`, reducing duplication
/// when a user scrolls down an article, chat, or document.
pub fn extract_new_lines(previous_text: &str, current_text: &str) -> String {
    let prev_norm: HashSet<String> = previous_text
        .lines()
        .map(normalize_line)
        .filter(|l| !l.is_empty())
        .collect();

    if prev_norm.is_empty() {
        return current_text.trim().to_string();
    }

    let mut kept = Vec::new();
    for line in current_text.lines() {
        let norm = normalize_line(line);
        if !norm.is_empty() && !prev_norm.contains(&norm) {
            kept.push(line.trim());
        }
    }
    kept.join("\n")
}

fn normalize_line(line: &str) -> String {
    line.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn dhash_distinguishes_gradients() {
        let mut left_bright = RgbImage::new(64, 64);
        let mut right_bright = RgbImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = (x * 4) as u8;
                left_bright.put_pixel(x, y, Rgb([255 - v, 255 - v, 255 - v]));
                right_bright.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let h1 = compute_dhash_rgb(&left_bright);
        let h2 = compute_dhash_rgb(&right_bright);
        assert_eq!(hamming_distance(h1, h1), 0);
        assert!(hamming_distance(h1, h2) >= 56);
    }

    #[test]
    fn simhash_detects_near_duplicate_turkish_text() {
        let a = "AMD Ryzen AI XDNA 2 NPU üzerinde çalışan hafif ekran hatırlama servisi pil ömrünü korur";
        let b = "AMD Ryzen AI XDNA 2 NPU üzerinde çalışan hafif ekran hatırlama servisi pil ömrünü korur.";
        let c = "Tamamen farklı bir alışveriş sepeti faturası ve kargo takip numarası bildirimi";

        let ha = compute_simhash(a);
        let hb = compute_simhash(b);
        let hc = compute_simhash(c);

        assert_eq!(hamming_distance(ha, hb), 0);
        assert!(hamming_distance(ha, hc) > 10);
    }

    #[test]
    fn extract_new_lines_removes_scrolled_overlap() {
        let prev = "Satır 1: Giriş\nSatır 2: Mimari\nSatır 3: Detaylar";
        let curr = "Satır 2: Mimari\nSatır 3: Detaylar\nSatır 4: Yeni İçerik\nSatır 5: Sonuç";
        let diff = extract_new_lines(prev, curr);
        assert_eq!(diff, "Satır 4: Yeni İçerik\nSatır 5: Sonuç");
    }
}
