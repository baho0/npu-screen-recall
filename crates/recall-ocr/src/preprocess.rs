use std::collections::VecDeque;

use anyhow::{Context, Result};
use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{RgbImage, imageops};
use ndarray::Array4;
use serde::{Deserialize, Serialize};

/// Scale metadata returned by `preprocess_det` to project detected boxes back
/// into the original ROI image coordinate space.
#[derive(Debug, Clone, Copy)]
pub struct DetScaleMeta {
    pub orig_width: u32,
    pub orig_height: u32,
    pub resized_width: u32,
    pub resized_height: u32,
    pub target_width: u32,
    pub target_height: u32,
}

/// Axis-aligned text bounding box in original image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TextBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub score: f32,
}

/// Resizes an RGB image using SIMD (`fast_image_resize`) with aspect-ratio-preserving
/// letterboxing into a static `[1, 3, target_h, target_w]` NCHW `f32` tensor for PP-OCRv4 DBNet.
pub fn preprocess_det(
    img: &RgbImage,
    target_w: u32,
    target_h: u32,
) -> Result<(Array4<f32>, DetScaleMeta)> {
    let orig_w = img.width().max(1);
    let orig_h = img.height().max(1);

    let scale = (target_w as f32 / orig_w as f32).min(target_h as f32 / orig_h as f32);
    let resized_w = ((orig_w as f32 * scale).round() as u32).clamp(1, target_w);
    let resized_h = ((orig_h as f32 * scale).round() as u32).clamp(1, target_h);

    let resized_rgb = simd_resize_rgb(img, resized_w, resized_h)?;

    // ImageNet normalization used by PP-OCRv4 detection model
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let mut tensor = Array4::<f32>::zeros((1, 3, target_h as usize, target_w as usize));
    let raw = resized_rgb.as_raw();
    let rw = resized_w as usize;
    let rh = resized_h as usize;

    for y in 0..rh {
        let row_offset = y * rw * 3;
        for x in 0..rw {
            let idx = row_offset + x * 3;
            let r = raw[idx] as f32 / 255.0;
            let g = raw[idx + 1] as f32 / 255.0;
            let b = raw[idx + 2] as f32 / 255.0;
            tensor[[0, 0, y, x]] = (r - MEAN[0]) / STD[0];
            tensor[[0, 1, y, x]] = (g - MEAN[1]) / STD[1];
            tensor[[0, 2, y, x]] = (b - MEAN[2]) / STD[2];
        }
    }

    Ok((
        tensor,
        DetScaleMeta {
            orig_width: orig_w,
            orig_height: orig_h,
            resized_width: resized_w,
            resized_height: resized_h,
            target_width: target_w,
            target_height: target_h,
        },
    ))
}

/// Resizes a cropped text line into a static `[1, 3, target_h, target_w]` NCHW `f32` tensor
/// normalized to `[-1.0, 1.0]` for PP-OCRv4 recognition (`latin`).
pub fn preprocess_rec(crop: &RgbImage, target_w: u32, target_h: u32) -> Result<Array4<f32>> {
    let orig_w = crop.width().max(1);
    let orig_h = crop.height().max(1);

    let aspect = orig_w as f32 / orig_h as f32;
    let resized_w = ((target_h as f32 * aspect).ceil() as u32).clamp(1, target_w);
    let resized_rgb = simd_resize_rgb(crop, resized_w, target_h)?;

    let mut tensor = Array4::<f32>::zeros((1, 3, target_h as usize, target_w as usize));
    let raw = resized_rgb.as_raw();
    let rw = resized_w as usize;
    let rh = target_h as usize;

    for y in 0..rh {
        let row_offset = y * rw * 3;
        for x in 0..rw {
            let idx = row_offset + x * 3;
            // PP-OCRv4 recognition uses (px / 255 - 0.5) / 0.5
            tensor[[0, 0, y, x]] = (raw[idx] as f32 / 255.0 - 0.5) * 2.0;
            tensor[[0, 1, y, x]] = (raw[idx + 1] as f32 / 255.0 - 0.5) * 2.0;
            tensor[[0, 2, y, x]] = (raw[idx + 2] as f32 / 255.0 - 0.5) * 2.0;
        }
    }

    Ok(tensor)
}

fn simd_resize_rgb(img: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage> {
    if img.width() == dst_w && img.height() == dst_h {
        return Ok(img.clone());
    }

    let src_image = FirImage::from_vec_u8(
        img.width(),
        img.height(),
        img.as_raw().clone(),
        PixelType::U8x3,
    )
    .context("Failed to wrap source RGB buffer for fast_image_resize")?;

    let mut dst_image = FirImage::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .context("SIMD resize failed")?;

    RgbImage::from_raw(dst_w, dst_h, dst_image.into_vec())
        .context("Failed to rebuild RgbImage after SIMD resize")
}

/// Extracts reading-order sorted text bounding boxes from a DBNet probability map
/// (`[map_h * map_w]` values in `[0.0, 1.0]`) without requiring OpenCV.
pub fn extract_text_boxes(
    prob_map: &[f32],
    map_w: usize,
    map_h: usize,
    meta: &DetScaleMeta,
    pixel_thresh: f32,
    box_thresh: f32,
) -> Vec<TextBox> {
    if map_w == 0 || map_h == 0 || prob_map.len() < map_w * map_h {
        return Vec::new();
    }

    let active_w = ((meta.resized_width as f32 / meta.target_width as f32) * map_w as f32)
        .ceil()
        .clamp(1.0, map_w as f32) as usize;
    let active_h = ((meta.resized_height as f32 / meta.target_height as f32) * map_h as f32)
        .ceil()
        .clamp(1.0, map_h as f32) as usize;

    let mut visited = vec![false; map_w * map_h];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();

    let scale_x = meta.orig_width as f32 / active_w as f32;
    let scale_y = meta.orig_height as f32 / active_h as f32;

    for y in 0..active_h {
        for x in 0..active_w {
            let start_idx = y * map_w + x;
            if visited[start_idx] || prob_map[start_idx] < pixel_thresh {
                continue;
            }

            visited[start_idx] = true;
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut score_sum = 0.0f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let cidx = cy * map_w + cx;
                score_sum += prob_map[cidx];
                count += 1;
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < active_w && ny < active_h {
                        let nidx = ny * map_w + nx;
                        if !visited[nidx] && prob_map[nidx] >= pixel_thresh {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            if count < 4 {
                continue;
            }

            let mean_score = score_sum / count as f32;
            if mean_score < box_thresh {
                continue;
            }

            // Standard PaddleOCR DBNet unclip approximation (unclip_ratio = 1.5):
            // distance = (area * 1.5) / perimeter = (bw * bh * 1.5) / (2 * (bw + bh))
            let bw = (max_x - min_x + 1) as f32 * scale_x;
            let bh = (max_y - min_y + 1) as f32 * scale_y;
            let unclip_dist = (bw * bh * 1.5) / (2.0 * (bw + bh)).max(1.0);
            let pad_y = unclip_dist.max(4.0);
            let pad_x = (unclip_dist * 1.25).max(6.0);

            let ox = ((min_x as f32 * scale_x) - pad_x).max(0.0).floor() as u32;
            let oy = ((min_y as f32 * scale_y) - pad_y).max(0.0).floor() as u32;
            let ox2 = (((max_x + 1) as f32 * scale_x) + pad_x)
                .min(meta.orig_width as f32)
                .ceil() as u32;
            let oy2 = (((max_y + 1) as f32 * scale_y) + pad_y)
                .min(meta.orig_height as f32)
                .ceil() as u32;

            let width = ox2.saturating_sub(ox);
            let height = oy2.saturating_sub(oy);
            if width >= 4 && height >= 4 {
                boxes.push(TextBox {
                    x: ox,
                    y: oy,
                    width,
                    height,
                    score: mean_score,
                });
            }
        }
    }

    // Sort in reading order using strictly transitive total-order sorts:
    // 1) Sort all boxes strictly by (y, x)
    // 2) Cluster consecutive boxes into horizontal lines
    // 3) Sort each line strictly by (x, y)
    boxes.sort_by_key(|b| (b.y, b.x));

    let mut ordered = Vec::with_capacity(boxes.len());
    let mut line: Vec<TextBox> = Vec::new();
    let mut line_anchor_y: u32 = 0;
    let mut line_anchor_h: u32 = 0;

    for b in boxes {
        if line.is_empty() {
            line_anchor_y = b.y;
            line_anchor_h = b.height;
            line.push(b);
            continue;
        }
        let tol = (line_anchor_h.min(b.height) / 2).max(6);
        if b.y.saturating_sub(line_anchor_y) <= tol {
            line.push(b);
        } else {
            line.sort_by_key(|item| (item.x, item.y));
            ordered.append(&mut line);
            line_anchor_y = b.y;
            line_anchor_h = b.height;
            line.push(b);
        }
    }
    if !line.is_empty() {
        line.sort_by_key(|item| (item.x, item.y));
        ordered.append(&mut line);
    }

    ordered
}

/// Crops a `TextBox` safely from an `RgbImage`.
pub fn crop_text_box(img: &RgbImage, b: &TextBox) -> RgbImage {
    let x = b.x.min(img.width().saturating_sub(1));
    let y = b.y.min(img.height().saturating_sub(1));
    let w = b.width.min(img.width().saturating_sub(x)).max(1);
    let h = b.height.min(img.height().saturating_sub(y)).max(1);
    imageops::crop_imm(img, x, y, w, h).to_image()
}

/// Greedy CTC decoder for PP-OCRv4 recognition outputs (`[seq_len, num_classes]`).
/// Index `0` is treated as the CTC blank token; `charset[idx - 1]` maps class indices to characters.
pub fn decode_ctc(
    probs: &[f32],
    seq_len: usize,
    num_classes: usize,
    charset: &[String],
) -> (String, f32) {
    if seq_len == 0 || num_classes == 0 || probs.len() < seq_len * num_classes {
        return (String::new(), 0.0);
    }

    let mut text = String::new();
    let mut conf_sum = 0.0f32;
    let mut conf_count = 0usize;
    let mut prev_idx = 0usize;

    for t in 0..seq_len {
        let row = &probs[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }

        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = charset.get(best_idx - 1) {
                text.push_str(ch);
                conf_sum += best_val.clamp(0.0, 1.0);
                conf_count += 1;
            }
        }
        prev_idx = best_idx;
    }

    let avg_conf = if conf_count > 0 {
        conf_sum / conf_count as f32
    } else {
        0.0
    };
    (text, avg_conf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn det_and_rec_tensors_have_static_shapes() {
        let mut img = RgbImage::new(1920, 1080);
        for p in img.pixels_mut() {
            *p = Rgb([128, 64, 200]);
        }

        let (det, meta) = preprocess_det(&img, 960, 640).expect("det preprocess");
        assert_eq!(det.shape(), &[1, 3, 640, 960]);
        assert_eq!(meta.resized_width, 960);
        assert_eq!(meta.resized_height, 540);

        let rec = preprocess_rec(&img, 320, 48).expect("rec preprocess");
        assert_eq!(rec.shape(), &[1, 3, 48, 320]);
    }

    #[test]
    fn extracts_boxes_and_decodes_turkish_ctc() {
        let meta = DetScaleMeta {
            orig_width: 200,
            orig_height: 100,
            resized_width: 200,
            resized_height: 100,
            target_width: 200,
            target_height: 100,
        };
        let mut prob_map = vec![0.0f32; 200 * 100];
        for y in 20..30 {
            for x in 10..60 {
                prob_map[y * 200 + x] = 0.9;
            }
        }
        let boxes = extract_text_boxes(&prob_map, 200, 100, &meta, 0.3, 0.5);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].score > 0.85);

        let charset: Vec<String> = vec!["ş", "i", "f", "r", "e"]
            .into_iter()
            .map(String::from)
            .collect();
        let num_classes = charset.len() + 1; // +1 for blank at index 0
        // Sequence: [1, 1, 0, 2, 3, 4, 0, 5] -> "şifre"
        let seq = [1usize, 1, 0, 2, 3, 4, 0, 5];
        let mut probs = vec![0.01f32; seq.len() * num_classes];
        for (t, &cls) in seq.iter().enumerate() {
            probs[t * num_classes + cls] = 0.95;
        }
        let (decoded, conf) = decode_ctc(&probs, seq.len(), num_classes, &charset);
        assert_eq!(decoded, "şifre");
        assert!(conf > 0.9);
    }

    #[test]
    fn reading_order_sort_handles_dense_staggered_boxes_without_panic() {
        let meta = DetScaleMeta {
            orig_width: 400,
            orig_height: 200,
            resized_width: 400,
            resized_height: 200,
            target_width: 400,
            target_height: 200,
        };
        let mut prob_map = vec![0.0f32; 400 * 200];
        // Place 24 staggered small blobs that previously violated transitivity in sort_by
        for i in 0..24 {
            let x0 = (i % 6) * 60 + 5;
            let y0 = (i / 6) * 35 + (i % 5) * 3;
            for y in y0..(y0 + 8) {
                for x in x0..(x0 + 20) {
                    prob_map[y * 400 + x] = 0.9;
                }
            }
        }
        let boxes = extract_text_boxes(&prob_map, 400, 200, &meta, 0.3, 0.5);
        assert_eq!(boxes.len(), 24);
    }
}
