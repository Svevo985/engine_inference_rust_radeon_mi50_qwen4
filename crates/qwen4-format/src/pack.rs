use half::f16;

/// Quantizza un blocco di 32 float in Q4_MI50:
/// - `qs_out`: 16 byte (4 x u32), nibble lo = [0..15], nibble hi = [16..31]
/// - `dm_out`: [d: f16, m: f16] (4 byte) dove w_i ≈ d * q_i + m
#[inline]
pub fn quantize_block_q4_mi50(src: &[f32], qs_out: &mut [u8; 16], dm_out: &mut [f16; 2]) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in src {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
    }
    let d = (max_v - min_v) / 15.0f32;
    let id = if d > 1e-12 { 1.0f32 / d } else { 0.0f32 };
    dm_out[0] = f16::from_f32(d);
    dm_out[1] = f16::from_f32(min_v);

    for j in 0..16 {
        let q_lo = ((src[j] - min_v) * id).round().clamp(0.0, 15.0) as u8;
        let q_hi = ((src[j + 16] - min_v) * id).round().clamp(0.0, 15.0) as u8;
        qs_out[j] = q_lo | (q_hi << 4);
    }
}

pub fn dequantize_block_q4_mi50(qs: &[u8; 16], dm: &[f16; 2], dst: &mut [f32; 32]) {
    let d = dm[0].to_f32();
    let m = dm[1].to_f32();
    for j in 0..16 {
        let b = qs[j];
        dst[j] = d * ((b & 0xF) as f32) + m;
        dst[j + 16] = d * ((b >> 4) as f32) + m;
    }
}

/// Quantizza un blocco di 32 float in Q5_MI50:
/// - `qs_out`: 16 byte (4 x u32), nibble lo = [0..15] low 4 bits, nibble hi = [16..31] low 4 bits
/// - `qh_out`: 4 byte (u32), bit j = 5th bit dell'elemento j (0..31)
/// - `dm_out`: [d: f16, m: f16] (4 byte) dove w_i ≈ d * q_i + m (q_i in 0..31)
#[inline]
pub fn quantize_block_q5_mi50(src: &[f32], qs_out: &mut [u8; 16], qh_out: &mut u32, dm_out: &mut [f16; 2]) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in src {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
    }
    let d = (max_v - min_v) / 31.0f32;
    let id = if d > 1e-12 { 1.0f32 / d } else { 0.0f32 };
    dm_out[0] = f16::from_f32(d);
    dm_out[1] = f16::from_f32(min_v);

    let mut qh = 0u32;
    for j in 0..16 {
        let q_lo = ((src[j] - min_v) * id).round().clamp(0.0, 31.0) as u8;
        let q_hi = ((src[j + 16] - min_v) * id).round().clamp(0.0, 31.0) as u8;
        qs_out[j] = (q_lo & 0xF) | ((q_hi & 0xF) << 4);
        qh |= ((q_lo as u32 >> 4) & 1) << j;
        qh |= ((q_hi as u32 >> 4) & 1) << (j + 16);
    }
    *qh_out = qh;
}

pub fn dequantize_block_q5_mi50(qs: &[u8; 16], qh: u32, dm: &[f16; 2], dst: &mut [f32; 32]) {
    let d = dm[0].to_f32();
    let m = dm[1].to_f32();
    for j in 0..16 {
        let b = qs[j];
        let q_lo = ((b & 0xF) as u32) | (((qh >> j) & 1) << 4);
        let q_hi = ((b >> 4) as u32) | (((qh >> (j + 16)) & 1) << 4);
        dst[j] = d * (q_lo as f32) + m;
        dst[j + 16] = d * (q_hi as f32) + m;
    }
}

/// Quantizza un blocco di 32 float in Q8_MI50 (32 i8 + d: f16)
#[inline]
pub fn quantize_block_q8_mi50(src: &[f32], qs_out: &mut [i8; 32], d_out: &mut f16) {
    let mut amax = 0.0f32;
    for &v in src {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0f32;
    let id = if d > 1e-12 { 1.0f32 / d } else { 0.0f32 };
    *d_out = f16::from_f32(d);
    for i in 0..32 {
        qs_out[i] = (src[i] * id).round().clamp(-127.0, 127.0) as i8;
    }
}
