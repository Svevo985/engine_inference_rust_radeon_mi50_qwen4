use half::{bf16, f16};

pub fn ggml_type_block_size(t: u32) -> (usize, usize) {
    // Returns (elements_per_block, bytes_per_block)
    match t {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        6 => (32, 22),    // Q5_0
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        20 => (32, 18),   // IQ4_NL
        30 => (1, 2),     // BF16
        _ => panic!("Unsupported ggml_type {}", t),
    }
}

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row(src: &[u8], ggml_type: u32, dst: &mut [f32]) {
    let n = dst.len();
    match ggml_type {
        0 => {
            for i in 0..n {
                dst[i] = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        1 => {
            for i in 0..n {
                dst[i] = f16::from_le_bytes([src[i * 2], src[i * 2 + 1]]).to_f32();
            }
        }
        30 => {
            for i in 0..n {
                dst[i] = bf16::from_le_bytes([src[i * 2], src[i * 2 + 1]]).to_f32();
            }
        }
        2 => {
            // Q4_0: d(2B) + qs(16B)
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 18..b * 18 + 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..16 {
                    let v = blk[2 + j];
                    dst[b * 32 + j] = ((v & 0xF) as i32 - 8) as f32 * d;
                    dst[b * 32 + j + 16] = ((v >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        6 => {
            // Q5_0: d(2B) + qh(4B) + qs(16B) = 22B
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 22..b * 22 + 22];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = ((qs[j] as u32 & 0x0F) | xh0) as i32 - 16;
                    let x1 = ((qs[j] as u32 >> 4) | xh1) as i32 - 16;
                    dst[b * 32 + j] = x0 as f32 * d;
                    dst[b * 32 + j + 16] = x1 as f32 * d;
                }
            }
        }
        8 => {
            // Q8_0: d(2B) + qs(32B)
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 34..b * 34 + 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..32 {
                    dst[b * 32 + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        20 => {
            // IQ4_NL: d(2B) + qs(16B)
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 18..b * 18 + 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..16 {
                    let v = blk[2 + j];
                    dst[b * 32 + j] = KVALUES_IQ4NL[(v & 0xF) as usize] as f32 * d;
                    dst[b * 32 + j + 16] = KVALUES_IQ4NL[(v >> 4) as usize] as f32 * d;
                }
            }
        }
        12 => {
            // Q4_K: d(2B) + dmin(2B) + scales(12B) + qs(128B) = 144B
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 144..b * 144 + 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                let mut out_idx = b * 256;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j / 2..j / 2 + 32];
                    for l in 0..32 {
                        dst[out_idx + l] = d1 * (q[l] & 0xF) as f32 - min1;
                        dst[out_idx + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                    out_idx += 64;
                    is += 2;
                }
            }
        }
        13 => {
            // Q5_K: d(2B) + dmin(2B) + scales(12B) + qh(32B) + qs(128B) = 176B
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 176..b * 176 + 176];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                let mut out_idx = b * 256;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let ql = &qs[j / 2..j / 2 + 32];
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[out_idx + l] = d1 * ((ql[l] & 0xF) + h1) as f32 - min1;
                        dst[out_idx + 32 + l] = d2 * ((ql[l] >> 4) + h2) as f32 - min2;
                    }
                    out_idx += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        14 => {
            // Q6_K: ql(128B) + qh(64B) + scales(16B) + d(2B) = 210B
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 210..b * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                for n128 in 0..2 {
                    let ql_p = &ql[n128 * 64..];
                    let qh_p = &qh[n128 * 32..];
                    let sc_p = &sc[n128 * 8..];
                    let out = &mut dst[b * 256 + n128 * 128..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_p[l] & 0xF) | (((qh_p[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_p[l + 32] & 0xF) | (((qh_p[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[l] = d * (sc_p[is] as i8 as f32) * q1 as f32;
                        out[l + 32] = d * (sc_p[is + 2] as i8 as f32) * q2 as f32;
                        out[l + 64] = d * (sc_p[is + 4] as i8 as f32) * q3 as f32;
                        out[l + 96] = d * (sc_p[is + 6] as i8 as f32) * q4 as f32;
                    }
                }
            }
        }
        _ => panic!("Unsupported ggml_type {}", ggml_type),
    }
}
