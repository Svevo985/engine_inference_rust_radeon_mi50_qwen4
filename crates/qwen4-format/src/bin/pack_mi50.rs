use half::f16;
use qwen4_format::gguf::GgufModel;
use qwen4_format::pack::{quantize_block_q4_mi50, quantize_block_q5_mi50, quantize_block_q8_mi50};
use qwen4_format::quants::{dequantize_row, ggml_type_block_size};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// Formato v2 SoA:
//   dtype 0 = F32
//   dtype 1 = F16
//   dtype 4 = Q4_MI50_SOA: prima tutto qs[R * K_b * 16B], poi tutto dm[R * K_b * 4B]
//   dtype 5 = Q5_MI50_SOA: prima tutto qs[R * K_b * 16B], poi tutto qh[R * K_b * 4B], poi tutto dm[R * K_b * 4B]
//   dtype 8 = Q8_MI50_SOA: prima tutto qs[R * K_b * 32B], poi tutto d[R * K_b * 2B]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mi50Dtype {
    F32 = 0,
    F16 = 1,
    Q4SoA = 4,
    Q5SoA = 5,
    Q8SoA = 8,
}

struct LoraEntry {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a_f32: Vec<f32>, // [rank, in_dim]
    b_f32: Vec<f32>, // [out_dim, rank]
}

fn load_lora(path: &Path) -> Result<HashMap<String, LoraEntry>, Box<dyn std::error::Error>> {
    let lora = GgufModel::open(path)?;
    let alpha = lora.kv.get("adapter.lora.alpha").and_then(|v| v.as_f32()).unwrap_or(1.0);
    let mut pairs: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    for name in lora.tensors.keys() {
        if let Some(base) = name.strip_suffix(".lora_a") {
            pairs.entry(base.to_string()).or_default().0 = Some(name.clone());
        } else if let Some(base) = name.strip_suffix(".lora_b") {
            pairs.entry(base.to_string()).or_default().1 = Some(name.clone());
        }
    }
    let mut out = HashMap::new();
    for (base, (oa, ob)) in pairs {
        let (Some(na), Some(nb)) = (oa, ob) else { continue; };
        let ia = &lora.tensors[&na];
        let ib = &lora.tensors[&nb];
        let in_dim = ia.dims[0] as usize;
        let rank = ia.dims[1] as usize;
        let rank_b = ib.dims[0] as usize;
        let out_dim = ib.dims[1] as usize;
        assert_eq!(rank, rank_b, "LoRA rank mismatch for {}", base);
        let (eb_a, bb_a) = ggml_type_block_size(ia.ggml_type);
        let rb_a = (in_dim / eb_a) * bb_a;
        let src_a = lora.tensor_bytes(ia);
        let mut a_f32 = vec![0.0f32; rank * in_dim];
        for r in 0..rank {
            dequantize_row(&src_a[r * rb_a..(r + 1) * rb_a], ia.ggml_type, &mut a_f32[r * in_dim..(r + 1) * in_dim]);
        }
        let (eb_b, bb_b) = ggml_type_block_size(ib.ggml_type);
        let rb_b = (rank / eb_b) * bb_b;
        let src_b = lora.tensor_bytes(ib);
        let mut b_f32 = vec![0.0f32; out_dim * rank];
        for r in 0..out_dim {
            dequantize_row(&src_b[r * rb_b..(r + 1) * rb_b], ib.ggml_type, &mut b_f32[r * rank..(r + 1) * rank]);
        }
        let scale = alpha / (rank as f32);
        println!("  [LoRA] {} : [{} x {}] rank={}, alpha={}, scale={:.4}", base, out_dim, in_dim, rank, alpha, scale);
        out.insert(base, LoraEntry { rank, in_dim, out_dim, scale, a_f32, b_f32 });
    }
    Ok(out)
}

#[inline]
fn apply_lora_row(lora: Option<&LoraEntry>, row: usize, dst: &mut [f32]) {
    let Some(l) = lora else { return; };
    assert!(row < l.out_dim && dst.len() == l.in_dim);
    let b_row = &l.b_f32[row * l.rank..(row + 1) * l.rank];
    let scale = l.scale;
    for k in 0..l.rank {
        let w = b_row[k] * scale;
        if w == 0.0 { continue; }
        let a_row = &l.a_f32[k * l.in_dim..(k + 1) * l.in_dim];
        for j in 0..l.in_dim {
            dst[j] += w * a_row[j];
        }
    }
}

fn classify_dtype(name: &str, ggml_type: u32, is_v4: bool, is_q5: bool) -> Mi50Dtype {
    let main_quant = if is_q5 { Mi50Dtype::Q5SoA } else { Mi50Dtype::Q4SoA };
    if name.contains("ffn_gate_exps")
        || name.contains("ffn_up_exps")
        || name.contains("ffn_down_exps")
        || name.contains("attn_qkv_gate")
        || name.contains("ssm_out")
        || name.contains("attn_q.")
        || name.contains("attn_k.")
        || name.contains("attn_v.")
        || name.contains("attn_qkv.")
        || name.contains("attn_output.")
        || name == "output.weight"
    {
        return main_quant;
    }
    if is_v4
        && (name.contains("ffn_gate_shexp")
            || name.contains("ffn_up_shexp")
            || name.contains("ffn_down_shexp"))
    {
        return main_quant;
    }
    if is_v4 && (name.contains("ffn_gate_inp")) {
        return Mi50Dtype::F16;
    }
    if name.contains("hc_") && (name.contains("_down") || name.contains("_up")) {
        return if is_v4 { main_quant } else { Mi50Dtype::Q8SoA };
    }
    match ggml_type {
        0 => Mi50Dtype::F32,
        1 | 30 => Mi50Dtype::F16,
        _ => Mi50Dtype::Q8SoA,
    }
}

fn pack_q4_rows(
    src: &[u8],
    ggml_type: u32,
    ne0: usize,
    src_row_bytes: usize,
    n_rows: usize,
    is_hc_up: bool,
    lora: Option<&LoraEntry>,
    plane_qs: &mut Vec<u8>,
    plane_scales: &mut Vec<u8>,
) {
    let kb = ne0 / 32;
    let n_threads = if n_rows >= 4096 { 8 } else { 1 };
    if n_threads == 1 {
        let mut row_f32 = vec![0.0f32; ne0];
        for r_idx in 0..n_rows {
            let r = if is_hc_up { (r_idx % 4) * 2048 + (r_idx / 4) } else { r_idx };
            dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], ggml_type, &mut row_f32);
            apply_lora_row(lora, r, &mut row_f32);
            for b in 0..kb {
                let mut qs = [0u8; 16];
                let mut dm = [f16::ZERO; 2];
                quantize_block_q4_mi50(&row_f32[b * 32..(b + 1) * 32], &mut qs, &mut dm);
                plane_qs.extend_from_slice(&qs);
                plane_scales.extend_from_slice(&dm[0].to_le_bytes());
                plane_scales.extend_from_slice(&dm[1].to_le_bytes());
            }
        }
        return;
    }
    let chunk = (n_rows + n_threads - 1) / n_threads;
    let results: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk;
            let end = (start + chunk).min(n_rows);
            handles.push(s.spawn(move || {
                let cnt = end.saturating_sub(start);
                let mut l_qs = Vec::with_capacity(cnt * kb * 16);
                let mut l_sc = Vec::with_capacity(cnt * kb * 4);
                let mut row_f32 = vec![0.0f32; ne0];
                for r_idx in start..end {
                    let r = if is_hc_up { (r_idx % 4) * 2048 + (r_idx / 4) } else { r_idx };
                    dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], ggml_type, &mut row_f32);
                    apply_lora_row(lora, r, &mut row_f32);
                    for b in 0..kb {
                        let mut qs = [0u8; 16];
                        let mut dm = [f16::ZERO; 2];
                        quantize_block_q4_mi50(&row_f32[b * 32..(b + 1) * 32], &mut qs, &mut dm);
                        l_qs.extend_from_slice(&qs);
                        l_sc.extend_from_slice(&dm[0].to_le_bytes());
                        l_sc.extend_from_slice(&dm[1].to_le_bytes());
                    }
                }
                (l_qs, l_sc)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (lq, ls) in results {
        plane_qs.extend_from_slice(&lq);
        plane_scales.extend_from_slice(&ls);
    }
}

fn pack_q5_rows(
    src: &[u8],
    ggml_type: u32,
    ne0: usize,
    src_row_bytes: usize,
    n_rows: usize,
    is_hc_up: bool,
    lora: Option<&LoraEntry>,
    plane_qs: &mut Vec<u8>,
    plane_qh: &mut Vec<u8>,
    plane_scales: &mut Vec<u8>,
) {
    let kb = ne0 / 32;
    let n_threads = if n_rows >= 4096 { 8 } else { 1 };
    if n_threads == 1 {
        let mut row_f32 = vec![0.0f32; ne0];
        for r_idx in 0..n_rows {
            let r = if is_hc_up { (r_idx % 4) * 2048 + (r_idx / 4) } else { r_idx };
            dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], ggml_type, &mut row_f32);
            apply_lora_row(lora, r, &mut row_f32);
            for b in 0..kb {
                let mut qs = [0u8; 16];
                let mut qh = 0u32;
                let mut dm = [f16::ZERO; 2];
                quantize_block_q5_mi50(&row_f32[b * 32..(b + 1) * 32], &mut qs, &mut qh, &mut dm);
                plane_qs.extend_from_slice(&qs);
                plane_qh.extend_from_slice(&qh.to_le_bytes());
                plane_scales.extend_from_slice(&dm[0].to_le_bytes());
                plane_scales.extend_from_slice(&dm[1].to_le_bytes());
            }
        }
        return;
    }
    let chunk = (n_rows + n_threads - 1) / n_threads;
    let results: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk;
            let end = (start + chunk).min(n_rows);
            handles.push(s.spawn(move || {
                let cnt = end.saturating_sub(start);
                let mut l_qs = Vec::with_capacity(cnt * kb * 16);
                let mut l_qh = Vec::with_capacity(cnt * kb * 4);
                let mut l_sc = Vec::with_capacity(cnt * kb * 4);
                let mut row_f32 = vec![0.0f32; ne0];
                for r_idx in start..end {
                    let r = if is_hc_up { (r_idx % 4) * 2048 + (r_idx / 4) } else { r_idx };
                    dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], ggml_type, &mut row_f32);
                    apply_lora_row(lora, r, &mut row_f32);
                    for b in 0..kb {
                        let mut qs = [0u8; 16];
                        let mut qh = 0u32;
                        let mut dm = [f16::ZERO; 2];
                        quantize_block_q5_mi50(&row_f32[b * 32..(b + 1) * 32], &mut qs, &mut qh, &mut dm);
                        l_qs.extend_from_slice(&qs);
                        l_qh.extend_from_slice(&qh.to_le_bytes());
                        l_sc.extend_from_slice(&dm[0].to_le_bytes());
                        l_sc.extend_from_slice(&dm[1].to_le_bytes());
                    }
                }
                (l_qs, l_qh, l_sc)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (lq, lh, ls) in results {
        plane_qs.extend_from_slice(&lq);
        plane_qh.extend_from_slice(&lh);
        plane_scales.extend_from_slice(&ls);
    }
}

fn arg_after(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let is_mtp = args.iter().any(|a| a == "--mtp");
    let is_mtp_v4 = args.iter().any(|a| a == "--mtp-v4");
    let any_mtp = is_mtp || is_mtp_v4;
    let is_v4 = (!is_mtp && !args.iter().any(|a| a == "--v3")) || is_mtp_v4;
    let is_q5 = args.iter().any(|a| a == "--q5" || a == "--v5");

    let main_path = if let Some(p) = arg_after(&args, "--gguf") {
        PathBuf::from(p)
    } else if any_mtp {
        PathBuf::from("/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M/mtp-Qwen4-35B-A3B-Q4_0.gguf")
    } else {
        PathBuf::from("/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf")
    };
    let out_path = if let Some(p) = arg_after(&args, "--out") {
        PathBuf::from(p)
    } else if is_mtp_v4 {
        PathBuf::from("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-mtp-v4.mi50q")
    } else if is_mtp {
        PathBuf::from("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-mtp-v3.mi50q")
    } else if is_q5 {
        PathBuf::from("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-embedl-q5.mi50q")
    } else if is_v4 {
        PathBuf::from("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-obliterated-v4.mi50q")
    } else {
        PathBuf::from("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-obliterated-v3.mi50q")
    };

    let loras = if let Some(lp) = arg_after(&args, "--lora") {
        println!("[PACK] Caricamento LoRA: {}", lp);
        load_lora(Path::new(&lp))?
    } else {
        HashMap::new()
    };

    let t0 = Instant::now();
    let model = GgufModel::open(&main_path)?;

    let mut names: Vec<String> = model.tensors.keys()
        .filter(|n| !n.starts_with("per_layer_token_embd"))
        .filter(|n| any_mtp || !n.starts_with("blk.40."))
        .filter(|n| !(is_v4 && *n == "token_embd.weight"))
        .filter(|n| !(is_mtp_v4 && *n == "output.weight"))
        .filter(|n| !(is_v4 && (n.ends_with(".attn_k.weight") || n.ends_with(".attn_v.weight"))))
        .cloned()
        .collect();
    names.sort();

    let file = File::create(&out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(b"MI50")?;
    w.write_all(&2u32.to_le_bytes())?; // v2 SoA container
    w.write_all(&(names.len() as u32).to_le_bytes())?;

    let mut total_bytes = 12usize;
    let mut row_f32 = Vec::<f32>::new();
    let mut plane_qs = Vec::<u8>::new();
    let mut plane_qh = Vec::<u8>::new();
    let mut plane_scales = Vec::<u8>::new();

    for (idx, raw_name) in names.iter().enumerate() {
        let is_fused_qkv = is_v4 && raw_name.ends_with(".attn_q.weight");
        let out_name = if is_fused_qkv {
            raw_name.replace(".attn_q.weight", ".attn_qkv.weight")
        } else {
            raw_name.clone()
        };

        if is_fused_qkv {
            let prefix = raw_name.trim_end_matches(".attn_q.weight");
            let info_q = &model.tensors[&format!("{prefix}.attn_q.weight")];
            let info_k = &model.tensors[&format!("{prefix}.attn_k.weight")];
            let info_v = &model.tensors[&format!("{prefix}.attn_v.weight")];
            let ne0 = info_q.dims[0] as usize;
            let rq = info_q.dims[1] as usize;
            let rk = info_k.dims[1] as usize;
            let rv = info_v.dims[1] as usize;
            let n_rows = rq + rk + rv;
            let kb = ne0 / 32;
            let dims = [ne0 as u64, n_rows as u64];
            let dtype = if is_q5 { Mi50Dtype::Q5SoA } else { Mi50Dtype::Q4SoA };
            let bpb = if is_q5 { 24 } else { 20 };
            let tensor_bytes = (n_rows * kb * bpb) as u64;

            let nb = out_name.as_bytes();
            w.write_all(&(nb.len() as u16).to_le_bytes())?;
            w.write_all(nb)?;
            w.write_all(&(dtype as u32).to_le_bytes())?;
            w.write_all(&(dims.len() as u32).to_le_bytes())?;
            for &d in &dims { w.write_all(&d.to_le_bytes())?; }
            w.write_all(&tensor_bytes.to_le_bytes())?;
            total_bytes += 2 + nb.len() + 4 + 4 + dims.len() * 8 + 8 + tensor_bytes as usize;

            plane_qs.clear();
            plane_qh.clear();
            plane_scales.clear();
            plane_qs.reserve(n_rows * kb * 16);
            if is_q5 { plane_qh.reserve(n_rows * kb * 4); }
            plane_scales.reserve(n_rows * kb * 4);
            for (info, rows_sub, lkey) in [
                (info_q, rq, format!("{prefix}.attn_q.weight")),
                (info_k, rk, format!("{prefix}.attn_k.weight")),
                (info_v, rv, format!("{prefix}.attn_v.weight")),
            ] {
                let (eb, bb) = ggml_type_block_size(info.ggml_type);
                let src_row_bytes = (ne0 / eb) * bb;
                let src = model.tensor_bytes(info);
                let lora_e = loras.get(&lkey);
                if is_q5 {
                    pack_q5_rows(src, info.ggml_type, ne0, src_row_bytes, rows_sub, false, lora_e, &mut plane_qs, &mut plane_qh, &mut plane_scales);
                } else {
                    pack_q4_rows(src, info.ggml_type, ne0, src_row_bytes, rows_sub, false, lora_e, &mut plane_qs, &mut plane_scales);
                }
            }
            w.write_all(&plane_qs)?;
            if is_q5 { w.write_all(&plane_qh)?; }
            w.write_all(&plane_scales)?;

            if (idx + 1) % 100 == 0 || idx + 1 == names.len() {
                println!("  Packed {}/{} tensori ({:.2} GiB)...", idx + 1, names.len(), total_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            }
            continue;
        }

        let info = &model.tensors[raw_name];
        let dtype = classify_dtype(&out_name, info.ggml_type, is_v4, is_q5);
        let ne0 = info.dims[0] as usize;
        let n_rows: usize = info.dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
        let (eb, bb) = ggml_type_block_size(info.ggml_type);
        let src_row_bytes = (ne0 / eb) * bb;
        let src = model.tensor_bytes(info);
        let lora_e = loras.get(raw_name);

        let nb = out_name.as_bytes();
        w.write_all(&(nb.len() as u16).to_le_bytes())?;
        w.write_all(nb)?;
        w.write_all(&(dtype as u32).to_le_bytes())?;
        w.write_all(&(info.dims.len() as u32).to_le_bytes())?;
        for &d in &info.dims {
            w.write_all(&d.to_le_bytes())?;
        }

        let kb = ne0 / 32;
        let tensor_bytes = match dtype {
            Mi50Dtype::F32 => n_rows * ne0 * 4,
            Mi50Dtype::F16 => n_rows * ne0 * 2,
            Mi50Dtype::Q4SoA => n_rows * kb * 20, // qs[16] + dm[4]
            Mi50Dtype::Q5SoA => n_rows * kb * 24, // qs[16] + qh[4] + dm[4]
            Mi50Dtype::Q8SoA => n_rows * kb * 34, // qs[32] + d[2]
        } as u64;
        w.write_all(&tensor_bytes.to_le_bytes())?;
        total_bytes += 2 + nb.len() + 4 + 4 + info.dims.len() * 8 + 8 + tensor_bytes as usize;

        row_f32.resize(ne0, 0.0);
        match dtype {
            Mi50Dtype::F32 => {
                for r in 0..n_rows {
                    dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], info.ggml_type, &mut row_f32);
                    apply_lora_row(lora_e, r, &mut row_f32);
                    for &v in &row_f32 { w.write_all(&v.to_le_bytes())?; }
                }
            }
            Mi50Dtype::F16 => {
                for r in 0..n_rows {
                    dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], info.ggml_type, &mut row_f32);
                    apply_lora_row(lora_e, r, &mut row_f32);
                    for &v in &row_f32 { w.write_all(&f16::from_f32(v).to_le_bytes())?; }
                }
            }
            Mi50Dtype::Q4SoA => {
                plane_qs.clear();
                plane_scales.clear();
                plane_qs.reserve(n_rows * kb * 16);
                plane_scales.reserve(n_rows * kb * 4);
                let is_hc_up = out_name.contains("hc_") && out_name.ends_with("_up.weight") && n_rows == 8192;
                pack_q4_rows(src, info.ggml_type, ne0, src_row_bytes, n_rows, is_hc_up, lora_e, &mut plane_qs, &mut plane_scales);
                w.write_all(&plane_qs)?;
                w.write_all(&plane_scales)?;
            }
            Mi50Dtype::Q5SoA => {
                plane_qs.clear();
                plane_qh.clear();
                plane_scales.clear();
                plane_qs.reserve(n_rows * kb * 16);
                plane_qh.reserve(n_rows * kb * 4);
                plane_scales.reserve(n_rows * kb * 4);
                let is_hc_up = out_name.contains("hc_") && out_name.ends_with("_up.weight") && n_rows == 8192;
                pack_q5_rows(src, info.ggml_type, ne0, src_row_bytes, n_rows, is_hc_up, lora_e, &mut plane_qs, &mut plane_qh, &mut plane_scales);
                w.write_all(&plane_qs)?;
                w.write_all(&plane_qh)?;
                w.write_all(&plane_scales)?;
            }
            Mi50Dtype::Q8SoA => {
                plane_qs.clear();
                plane_scales.clear();
                plane_qs.reserve(n_rows * kb * 32);
                plane_scales.reserve(n_rows * kb * 2);
                let is_hc_up = out_name.contains("hc_") && out_name.ends_with("_up.weight") && n_rows == 8192;
                for r_idx in 0..n_rows {
                    let r = if is_hc_up { (r_idx % 4) * 2048 + (r_idx / 4) } else { r_idx };
                    dequantize_row(&src[r * src_row_bytes..(r + 1) * src_row_bytes], info.ggml_type, &mut row_f32);
                    apply_lora_row(lora_e, r, &mut row_f32);
                    for b in 0..kb {
                        let mut qs = [0i8; 32];
                        let mut d = f16::ZERO;
                        quantize_block_q8_mi50(&row_f32[b * 32..(b + 1) * 32], &mut qs, &mut d);
                        let qs_u8: &[u8; 32] = unsafe { std::mem::transmute(&qs) };
                        plane_qs.extend_from_slice(qs_u8);
                        plane_scales.extend_from_slice(&d.to_le_bytes());
                    }
                }
                w.write_all(&plane_qs)?;
                w.write_all(&plane_scales)?;
            }
        }

        if (idx + 1) % 100 == 0 || idx + 1 == names.len() {
            println!("  Packed {}/{} tensori ({:.2} GiB)...", idx + 1, names.len(), total_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
        }
    }
    w.flush()?;
    println!("[PACK {}] Completato in {:.1} s | {} ({:.2} GiB)",
             if is_q5 { "q5" } else if is_v4 { "v4" } else { "v2" },
             t0.elapsed().as_secs_f64(), out_path.display(), total_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    Ok(())
}
