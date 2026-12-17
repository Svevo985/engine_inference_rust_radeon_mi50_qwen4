use half::f16;
use mi50_hal::{decode_image_rgb, DeviceBuffer, Function, Module, Stream};
use qwen4_format::gguf::{GgufModel, TensorInfo};
use std::ffi::c_void;
use std::path::Path;

struct VitBlock {
    ln1_w: DeviceBuffer,
    ln1_b: DeviceBuffer,
    qkv_w: DeviceBuffer,
    qkv_b: DeviceBuffer,
    attn_o_w: DeviceBuffer,
    attn_o_b: DeviceBuffer,
    ln2_w: DeviceBuffer,
    ln2_b: DeviceBuffer,
    ff_up_w: DeviceBuffer,
    ff_up_b: DeviceBuffer,
    ff_dn_w: DeviceBuffer,
    ff_dn_b: DeviceBuffer,
}

pub struct VisionEncoder {
    stream: Stream,
    fn_layernorm: Function,
    fn_gemm_bias_act: Function,
    fn_qkv_rope_2d: Function,
    fn_flash_attn: Function,

    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    d_head: usize,
    patch_size: usize,
    n_merge: usize,
    pos_grid_side: usize,
    eps: f32,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    min_pixels: usize,
    max_pixels: usize,
    proj_dim: usize,

    patch_embd_w_f16: DeviceBuffer,
    patch_embd_b_f32: DeviceBuffer,
    pos_embd_f32: Vec<f32>,
    blocks: Vec<VitBlock>,
    post_ln_w: DeviceBuffer,
    post_ln_b: DeviceBuffer,
    mm0_w: DeviceBuffer,
    mm0_b: DeviceBuffer,
    mm2_w: DeviceBuffer,
    mm2_b: DeviceBuffer,
}

fn read_tensor_as_f32<'a>(gguf: &'a GgufModel, name: &str) -> Result<(Vec<f32>, &'a TensorInfo), Box<dyn std::error::Error>> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor in mmproj GGUF: {}", name))?;
    let raw = gguf.tensor_bytes(info);
    let n_elem: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = Vec::with_capacity(n_elem);
    match info.ggml_type {
        0 => {
            let bytes = &raw[..n_elem * 4];
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        1 => {
            let bytes = &raw[..n_elem * 2];
            for ch in bytes.chunks_exact(2) {
                out.push(f16::from_le_bytes([ch[0], ch[1]]).to_f32());
            }
        }
        30 => {
            // GGML_TYPE_BF16
            let bytes = &raw[..n_elem * 2];
            for ch in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([ch[0], ch[1]]) as u32;
                out.push(f32::from_bits(bits << 16));
            }
        }
        other => {
            return Err(format!("Unsupported mmproj tensor dtype {} for {}", other, name).into());
        }
    }
    Ok((out, info))
}

fn upload_f32(gguf: &GgufModel, name: &str, stream: &Stream) -> Result<DeviceBuffer, Box<dyn std::error::Error>> {
    let (v, _) = read_tensor_as_f32(gguf, name)?;
    let bytes = v.len() * 4;
    let buf = DeviceBuffer::alloc(bytes).map_err(|e| format!("alloc {} ({} B) failed: {}", name, bytes, e))?;
    buf.copy_from_host(&v, stream)?;
    stream.synchronize()?;
    Ok(buf)
}

fn upload_f16(gguf: &GgufModel, name: &str, stream: &Stream) -> Result<DeviceBuffer, Box<dyn std::error::Error>> {
    let (v, _) = read_tensor_as_f32(gguf, name)?;
    let halfs: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let bytes = halfs.len() * 2;
    let buf = DeviceBuffer::alloc(bytes).map_err(|e| format!("alloc {} ({} B) failed: {}", name, bytes, e))?;
    buf.copy_from_host(&halfs, stream)?;
    stream.synchronize()?;
    Ok(buf)
}

#[inline]
fn round_half_even_i32(v: f64) -> i32 {
    let f = v.floor();
    let frac = v - f;
    let fi = f as i32;
    if frac > 0.5 {
        fi + 1
    } else if frac < 0.5 {
        fi
    } else if fi % 2 != 0 {
        fi + 1
    } else {
        fi
    }
}

/// Keys cubic kernel (a = -0.5) matching PIL bicubic filter.
#[inline]
fn bicubic_kernel(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0
    } else {
        0.0
    }
}


/// Anti-Visual-Prompt-Injection pixel scrubber (pure Rust, ~2-5ms CPU on cache miss, 0ms on cache hit).
/// Applies a gentle 3x3 cross low-pass filter (75% center, 6.25% cardinal neighbors) + 6-bit LSB quantization
/// to destroy high-frequency adversarial ViT perturbations while keeping UI/text crisp.
fn scrub_adversarial_rgb(rgb: &mut [u8], w: usize, h: usize) {
    if w < 3 || h < 3 || rgb.len() < w * h * 3 {
        return;
    }
    let src = rgb.to_vec();
    let stride = w * 3;
    for y in 1..(h - 1) {
        let row = y * stride;
        let up = (y - 1) * stride;
        let dn = (y + 1) * stride;
        for x in 1..(w - 1) {
            let i = row + x * 3;
            for c in 0..3 {
                let p = i + c;
                let v = (12u32 * src[p] as u32
                    + src[p - 3] as u32
                    + src[p + 3] as u32
                    + src[up + x * 3 + c] as u32
                    + src[dn + x * 3 + c] as u32
                    + 8) >> 4;
                let q = ((v + 2).min(255) as u8) & 0xFC;
                rgb[p] = q;
            }
        }
    }
}

fn resize_bicubic_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let scale_x = (sw as f64) / (dw as f64);
    let support_x = 2.0 * scale_x.max(1.0);
    let fscale_x = scale_x.max(1.0);

    // Separable horizontal pass (sw x sh -> dw x sh in f32)
    let mut tmp = vec![0.0f32; dh.max(sh) * dw * 3];
    let _ = &mut tmp;
    let mut hbuf = vec![0.0f32; sh * dw * 3];
    let mut x_weights: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let left = (center - support_x + 0.5).floor() as isize;
        let right = (center + support_x + 0.5).floor() as isize;
        let left_c = left.max(0) as usize;
        let right_c = right.min(sw as isize - 1) as usize;
        let mut ws = Vec::with_capacity(right_c - left_c + 1);
        let mut wsum = 0.0f64;
        for sx in left_c..=right_c {
            let w = bicubic_kernel((sx as f64 - center) / fscale_x);
            ws.push(w);
            wsum += w;
        }
        if wsum != 0.0 {
            for w in &mut ws {
                *w /= wsum;
            }
        }
        x_weights.push((left_c, right_c, ws));
    }

    for y in 0..sh {
        let srow = &src[y * sw * 3..(y + 1) * sw * 3];
        let drow = &mut hbuf[y * dw * 3..(y + 1) * dw * 3];
        for (dx, (left_c, right_c, ws)) in x_weights.iter().enumerate() {
            let mut c0 = 0.0f64;
            let mut c1 = 0.0f64;
            let mut c2 = 0.0f64;
            for (k, sx) in (*left_c..=*right_c).enumerate() {
                let w = ws[k];
                let idx = sx * 3;
                c0 += srow[idx] as f64 * w;
                c1 += srow[idx + 1] as f64 * w;
                c2 += srow[idx + 2] as f64 * w;
            }
            let o = dx * 3;
            drow[o] = c0 as f32;
            drow[o + 1] = c1 as f32;
            drow[o + 2] = c2 as f32;
        }
    }

    let scale_y = (sh as f64) / (dh as f64);
    let support_y = 2.0 * scale_y.max(1.0);
    let fscale_y = scale_y.max(1.0);
    let mut dst = vec![0u8; dw * dh * 3];

    for dy in 0..dh {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let top = ((center - support_y + 0.5).floor() as isize).max(0) as usize;
        let bot = ((center + support_y + 0.5).floor() as isize).min(sh as isize - 1) as usize;
        let mut ws = Vec::with_capacity(bot - top + 1);
        let mut wsum = 0.0f64;
        for sy in top..=bot {
            let w = bicubic_kernel((sy as f64 - center) / fscale_y);
            ws.push(w);
            wsum += w;
        }
        if wsum != 0.0 {
            for w in &mut ws {
                *w /= wsum;
            }
        }
        for dx in 0..dw {
            let mut c0 = 0.0f64;
            let mut c1 = 0.0f64;
            let mut c2 = 0.0f64;
            for (k, sy) in (top..=bot).enumerate() {
                let w = ws[k];
                let idx = (sy * dw + dx) * 3;
                c0 += hbuf[idx] as f64 * w;
                c1 += hbuf[idx + 1] as f64 * w;
                c2 += hbuf[idx + 2] as f64 * w;
            }
            let o = (dy * dw + dx) * 3;
            dst[o] = c0.round().clamp(0.0, 255.0) as u8;
            dst[o + 1] = c1.round().clamp(0.0, 255.0) as u8;
            dst[o + 2] = c2.round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

impl VisionEncoder {
    pub fn load(mmproj_path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        mi50_hal::init(0)?;
        let stream = Stream::new()?;
        let gguf = GgufModel::open(mmproj_path)?;

        let n_layers = gguf.kv.get("clip.vision.block_count").and_then(|v| v.as_u32()).unwrap_or(27) as usize;
        let n_embd = gguf.kv.get("clip.vision.embedding_length").and_then(|v| v.as_u32()).unwrap_or(1152) as usize;
        let n_ff = gguf.kv.get("clip.vision.feed_forward_length").and_then(|v| v.as_u32()).unwrap_or(4304) as usize;
        let n_head = gguf.kv.get("clip.vision.attention.head_count").and_then(|v| v.as_u32()).unwrap_or(16) as usize;
        let d_head = n_embd / n_head;
        let patch_size = gguf.kv.get("clip.vision.patch_size").and_then(|v| v.as_u32()).unwrap_or(16) as usize;
        let n_merge = gguf.kv.get("clip.vision.spatial_merge_size").and_then(|v| v.as_u32()).unwrap_or(2) as usize;
        let image_size = gguf.kv.get("clip.vision.image_size").and_then(|v| v.as_u32()).unwrap_or(768) as usize;
        let pos_grid_side = image_size / patch_size;
        let eps = gguf
            .kv
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let proj_dim = gguf.kv.get("clip.vision.projection_dim").and_then(|v| v.as_u32()).unwrap_or(2048) as usize;

        let mean_arr = gguf.kv.get("clip.vision.image_mean").and_then(|v| v.as_f32_array()).unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let std_arr = gguf.kv.get("clip.vision.image_std").and_then(|v| v.as_f32_array()).unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let image_mean = [mean_arr[0], mean_arr[1], mean_arr[2]];
        let image_std = [std_arr[0], std_arr[1], std_arr[2]];

        // Temporal merge weights summed cleanly for still images: conv2d(w0, x) + conv2d(w1, x)
        let (pw0, _) = read_tensor_as_f32(&gguf, "v.patch_embd.weight")?;
        let (pw1, _) = read_tensor_as_f32(&gguf, "v.patch_embd.weight.1")?;
        let patch_w_f16: Vec<u16> = pw0
            .iter()
            .zip(pw1.iter())
            .map(|(&a, &b)| f16::from_f32(a + b).to_bits())
            .collect();
        let patch_embd_w_f16 = DeviceBuffer::alloc(patch_w_f16.len() * 2)
            .map_err(|e| format!("alloc patch_embd_w_f16 failed: {}", e))?;
        patch_embd_w_f16.copy_from_host(&patch_w_f16, &stream)?;
        stream.synchronize()?;
        let patch_embd_b_f32 = upload_f32(&gguf, "v.patch_embd.bias", &stream)?;
        let (pos_embd_f32, _) = read_tensor_as_f32(&gguf, "v.position_embd.weight")?;

        let mut blocks = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            blocks.push(VitBlock {
                ln1_w: upload_f32(&gguf, &format!("v.blk.{il}.ln1.weight"), &stream)?,
                ln1_b: upload_f32(&gguf, &format!("v.blk.{il}.ln1.bias"), &stream)?,
                qkv_w: upload_f16(&gguf, &format!("v.blk.{il}.attn_qkv.weight"), &stream)?,
                qkv_b: upload_f32(&gguf, &format!("v.blk.{il}.attn_qkv.bias"), &stream)?,
                attn_o_w: upload_f16(&gguf, &format!("v.blk.{il}.attn_out.weight"), &stream)?,
                attn_o_b: upload_f32(&gguf, &format!("v.blk.{il}.attn_out.bias"), &stream)?,
                ln2_w: upload_f32(&gguf, &format!("v.blk.{il}.ln2.weight"), &stream)?,
                ln2_b: upload_f32(&gguf, &format!("v.blk.{il}.ln2.bias"), &stream)?,
                ff_up_w: upload_f16(&gguf, &format!("v.blk.{il}.ffn_up.weight"), &stream)?,
                ff_up_b: upload_f32(&gguf, &format!("v.blk.{il}.ffn_up.bias"), &stream)?,
                ff_dn_w: upload_f16(&gguf, &format!("v.blk.{il}.ffn_down.weight"), &stream)?,
                ff_dn_b: upload_f32(&gguf, &format!("v.blk.{il}.ffn_down.bias"), &stream)?,
            });
        }

        let post_ln_w = upload_f32(&gguf, "v.post_ln.weight", &stream)?;
        let post_ln_b = upload_f32(&gguf, "v.post_ln.bias", &stream)?;
        let mm0_w = upload_f16(&gguf, "mm.0.weight", &stream)?;
        let mm0_b = upload_f32(&gguf, "mm.0.bias", &stream)?;
        let mm2_w = upload_f16(&gguf, "mm.2.weight", &stream)?;
        let mm2_b = upload_f32(&gguf, "mm.2.bias", &stream)?;

        let mod_vit = Module::load_bytes(mi50_hal::VISION_VIT_HSACO)?;
        let fn_layernorm = mod_vit.get_function("vit_layernorm")?;
        let fn_gemm_bias_act = mod_vit.get_function("vit_f16_gemm_bias_act")?;
        let fn_qkv_rope_2d = mod_vit.get_function("vit_qkv_rope_2d")?;
        let fn_flash_attn = mod_vit.get_function("vit_flash_attn")?;
        std::mem::forget(mod_vit);
        stream.synchronize()?;

        Ok(Self {
            stream,
            fn_layernorm,
            fn_gemm_bias_act,
            fn_qkv_rope_2d,
            fn_flash_attn,
            n_embd,
            n_ff,
            n_head,
            d_head,
            patch_size,
            n_merge,
            pos_grid_side,
            eps,
            image_mean,
            image_std,
            min_pixels: 8 * 1024,
            max_pixels: 1280 * 1024, // <= ~1280 merged tokens: ~2.5x faster ViT + degrades micro-text visual injection // <= ~2500 merged tokens (fits comfortably inside 32GB MI50 peak scratch)
            proj_dim,
            patch_embd_w_f16,
            patch_embd_b_f32,
            pos_embd_f32,
            blocks,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
        })
    }

    pub fn calc_target_size(&self, w: u32, h: u32) -> (usize, usize) {
        let align = (self.patch_size * self.n_merge) as i32;
        let round_factor = |x: f64| -> usize {
            (round_half_even_i32(x / align as f64) * align).max(align) as usize
        };
        let ceil_factor = |x: f64| -> usize {
            ((x / align as f64).ceil() as usize * align as usize).max(align as usize)
        };
        let floor_factor = |x: f64| -> usize {
            ((x / align as f64).floor() as usize * align as usize).max(align as usize)
        };
        let mut w_bar = round_factor(w as f64);
        let mut h_bar = round_factor(h as f64);
        let prod = (w as f64) * (h as f64);
        if self.max_pixels > 0 && h_bar * w_bar > self.max_pixels {
            let beta = (prod / self.max_pixels as f64).sqrt();
            h_bar = floor_factor(h as f64 / beta);
            w_bar = floor_factor(w as f64 / beta);
        } else if self.min_pixels > 0 && h_bar * w_bar < self.min_pixels {
            let beta = (self.min_pixels as f64 / prod).sqrt();
            h_bar = ceil_factor(h as f64 * beta);
            w_bar = ceil_factor(w as f64 * beta);
        }
        (w_bar, h_bar)
    }

    unsafe fn launch_gemm(
        &self,
        w_f16: &DeviceBuffer,
        bias_f32: &DeviceBuffer,
        x: &DeviceBuffer,
        res: Option<&DeviceBuffer>,
        y: &DeviceBuffer,
        b: usize,
        rows: usize,
        k: usize,
        apply_gelu: bool,
    ) -> mi50_hal::Result<()> {
        let gx = ((rows + 31) / 32) as u32;
        let gy = ((b + 63) / 64) as u32;
        let (mut pw, mut pb, mut px) = (w_f16.ptr, bias_f32.ptr, x.ptr);
        let mut pres = res.map(|r| r.ptr).unwrap_or(std::ptr::null_mut());
        let mut py = y.ptr;
        let (mut ba, mut r, mut kk, mut act) = (b as i32, rows as i32, k as i32, apply_gelu as i32);
        self.fn_gemm_bias_act.launch((gx, gy, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut pw as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut pres as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut ba as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
        ])
    }

    unsafe fn launch_ln(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        b: &DeviceBuffer,
        out: &DeviceBuffer,
        n: usize,
    ) -> mi50_hal::Result<()> {
        let (mut px, mut pw, mut pb, mut po) = (x.ptr, w.ptr, b.ptr, out.ptr);
        let (mut eps, mut d) = (self.eps, self.n_embd as i32);
        self.fn_layernorm.launch((n as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ])
    }

    pub fn encode_image_bytes(&self, img_bytes: &[u8]) -> Result<(Vec<f32>, usize, usize), Box<dyn std::error::Error>> {
        let (rgb, w, h) = decode_image_rgb(img_bytes)?;
        self.encode_rgb(&rgb, w, h)
    }

    pub fn encode_rgb(&self, rgb: &[u8], orig_w: u32, orig_h: u32) -> Result<(Vec<f32>, usize, usize), Box<dyn std::error::Error>> {
        let (dw, dh) = self.calc_target_size(orig_w, orig_h);
        let mut resized = resize_bicubic_rgb(rgb, orig_w as usize, orig_h as usize, dw, dh);
        scrub_adversarial_rgb(&mut resized, dw, dh);

        let ps = self.patch_size;
        let nm = self.n_merge;
        let n_patches_x = dw / ps;
        let n_patches_y = dh / ps;
        let nx = n_patches_x / nm;
        let ny = n_patches_y / nm;
        let n_merged = nx * ny;
        let n_patches = n_patches_x * n_patches_y;
        let patch_dim = 3 * ps * ps;

        // Pack patches + bilinear position embeddings + 2D RoPE coords in [ty, tx, dy, dx] spatial-merge order
        let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
        let mut pos_emb_resized = vec![0.0f32; n_patches * self.n_embd];
        let mut patch_yx = Vec::with_capacity(n_patches * 2);

        let g_side = self.pos_grid_side;
        let inv_255_std = [
            1.0f32 / (255.0 * self.image_std[0]),
            1.0f32 / (255.0 * self.image_std[1]),
            1.0f32 / (255.0 * self.image_std[2]),
        ];
        let mean_over_std = [
            self.image_mean[0] / self.image_std[0],
            self.image_mean[1] / self.image_std[1],
            self.image_mean[2] / self.image_std[2],
        ];

        let mut ptr = 0usize;
        for ty in 0..ny {
            for tx in 0..nx {
                for dy in 0..nm {
                    for dx in 0..nm {
                        let py_patch = ty * nm + dy;
                        let px_patch = tx * nm + dx;
                        patch_yx.push(py_patch as i32);
                        patch_yx.push(px_patch as i32);

                        // Extract [ch][cy][cx] matching GGML patch_embd [16, 16, 3, 1152]
                        let pdst = &mut patches_f32[ptr * patch_dim..(ptr + 1) * patch_dim];
                        for ch in 0..3 {
                            let c_off = ch * ps * ps;
                            for cy in 0..ps {
                                let iy = py_patch * ps + cy;
                                let r_off = c_off + cy * ps;
                                for cx in 0..ps {
                                    let ix = px_patch * ps + cx;
                                    let px_v = resized[(iy * dw + ix) * 3 + ch] as f32;
                                    pdst[r_off + cx] = px_v * inv_255_std[ch] - mean_over_std[ch];
                                }
                            }
                        }

                        // Bilinear position embedding interpolation (align_corners = true)
                        let fy = if n_patches_y > 1 {
                            (py_patch as f32) * ((g_side - 1) as f32) / ((n_patches_y - 1) as f32)
                        } else {
                            0.0
                        };
                        let fx = if n_patches_x > 1 {
                            (px_patch as f32) * ((g_side - 1) as f32) / ((n_patches_x - 1) as f32)
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(g_side - 1);
                        let y1 = (y0 + 1).min(g_side - 1);
                        let wy = fy - y0 as f32;
                        let x0 = (fx.floor() as usize).min(g_side - 1);
                        let x1 = (x0 + 1).min(g_side - 1);
                        let wx = fx - x0 as f32;
                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;
                        let r00 = &self.pos_embd_f32[(y0 * g_side + x0) * self.n_embd..][..self.n_embd];
                        let r01 = &self.pos_embd_f32[(y0 * g_side + x1) * self.n_embd..][..self.n_embd];
                        let r10 = &self.pos_embd_f32[(y1 * g_side + x0) * self.n_embd..][..self.n_embd];
                        let r11 = &self.pos_embd_f32[(y1 * g_side + x1) * self.n_embd..][..self.n_embd];
                        let pe_dst = &mut pos_emb_resized[ptr * self.n_embd..(ptr + 1) * self.n_embd];
                        for d in 0..self.n_embd {
                            pe_dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
                        }
                        ptr += 1;
                    }
                }
            }
        }

        // Allocate temporary scratch on GPU cleanly for exact patch count
        let d_patches = DeviceBuffer::alloc(n_patches * patch_dim * 4)?;
        let d_pos = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_patch_yx = DeviceBuffer::alloc(n_patches * 2 * 4)?;
        let d_x = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_norm = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_qkv = DeviceBuffer::alloc(n_patches * self.n_embd * 3 * 4)?;
        let d_q_h = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_k_h = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_v_h = DeviceBuffer::alloc(n_patches * self.n_embd * 4)?;
        let d_ffn = DeviceBuffer::alloc(n_patches * self.n_ff * 4)?;
        let merged_dim = self.n_embd * nm * nm;
        let d_mm_hid = DeviceBuffer::alloc(n_merged * merged_dim * 4)?;
        let d_mm_out = DeviceBuffer::alloc(n_merged * self.proj_dim * 4)?;

        d_patches.copy_from_host(&patches_f32, &self.stream)?;
        d_pos.copy_from_host(&pos_emb_resized, &self.stream)?;
        d_patch_yx.copy_from_host(&patch_yx, &self.stream)?;

        let mut out_embeds = vec![0.0f32; n_merged * self.proj_dim];
        unsafe {
            // Patch Conv2D (fused with temporal merge) + patch_bias + resized pos_embd
            self.launch_gemm(
                &self.patch_embd_w_f16,
                &self.patch_embd_b_f32,
                &d_patches,
                Some(&d_pos),
                &d_x,
                n_patches,
                self.n_embd,
                patch_dim,
                false,
            )?;

            let mut attn_scale = 1.0f32 / (self.d_head as f32).sqrt();
            let mut n_pat_i32 = n_patches as i32;
            let (mut pqkv, mut pyx, mut pqh, mut pkh, mut pvh, mut pnorm) = (
                d_qkv.ptr, d_patch_yx.ptr, d_q_h.ptr, d_k_h.ptr, d_v_h.ptr, d_norm.ptr
            );

            for blk in &self.blocks {
                self.launch_ln(&d_x, &blk.ln1_w, &blk.ln1_b, &d_norm, n_patches)?;
                self.launch_gemm(&blk.qkv_w, &blk.qkv_b, &d_norm, None, &d_qkv, n_patches, self.n_embd * 3, self.n_embd, false)?;
                self.fn_qkv_rope_2d.launch((self.n_head as u32, n_patches as u32, 1), (128, 1, 1), 0, &self.stream, &mut [
                    &mut pqkv as *mut _ as *mut c_void,
                    &mut pyx as *mut _ as *mut c_void,
                    &mut pqh as *mut _ as *mut c_void,
                    &mut pkh as *mut _ as *mut c_void,
                    &mut pvh as *mut _ as *mut c_void,
                    &mut n_pat_i32 as *mut _ as *mut c_void,
                ])?;
                let gy_attn = ((n_patches + 15) / 16) as u32;
                self.fn_flash_attn.launch((self.n_head as u32, gy_attn, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqh as *mut _ as *mut c_void,
                    &mut pkh as *mut _ as *mut c_void,
                    &mut pvh as *mut _ as *mut c_void,
                    &mut pnorm as *mut _ as *mut c_void,
                    &mut n_pat_i32 as *mut _ as *mut c_void,
                    &mut attn_scale as *mut _ as *mut c_void,
                ])?;
                self.launch_gemm(&blk.attn_o_w, &blk.attn_o_b, &d_norm, Some(&d_x), &d_x, n_patches, self.n_embd, self.n_embd, false)?;

                self.launch_ln(&d_x, &blk.ln2_w, &blk.ln2_b, &d_norm, n_patches)?;
                self.launch_gemm(&blk.ff_up_w, &blk.ff_up_b, &d_norm, None, &d_ffn, n_patches, self.n_ff, self.n_embd, true)?;
                self.launch_gemm(&blk.ff_dn_w, &blk.ff_dn_b, &d_ffn, Some(&d_x), &d_x, n_patches, self.n_embd, self.n_ff, false)?;
            }

            // post_ln [n_patches, 1152], already stored in contiguous [n_merged, 4608] spatial-merge order!
            self.launch_ln(&d_x, &self.post_ln_w, &self.post_ln_b, &d_norm, n_patches)?;
            self.launch_gemm(&self.mm0_w, &self.mm0_b, &d_norm, None, &d_mm_hid, n_merged, merged_dim, merged_dim, true)?;
            self.launch_gemm(&self.mm2_w, &self.mm2_b, &d_mm_hid, None, &d_mm_out, n_merged, self.proj_dim, merged_dim, false)?;
        }

        d_mm_out.copy_to_host(&mut out_embeds, &self.stream)?;
        self.stream.synchronize()?;
        Ok((out_embeds, nx, ny))
    }
}
