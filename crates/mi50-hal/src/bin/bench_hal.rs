use half::f16;
use mi50_hal::{DeviceBuffer, Event, Module, Stream};
use std::ffi::c_void;

static HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bench_gemv.hsaco"));

fn quantize_x_q8_1(x: &[f32]) -> (Vec<i32>, Vec<[f16; 2]>) {
    assert_eq!(x.len() % 32, 0);
    let n_blocks = x.len() / 32;
    let mut qs = vec![0i32; n_blocks * 8];
    let mut ds = vec![[f16::ZERO; 2]; n_blocks];

    for b in 0..n_blocks {
        let blk = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut sum_x = 0.0f32;
        let mut q = [0i8; 32];
        for i in 0..32 {
            let v = (blk[i] * id).round().clamp(-127.0, 127.0) as i8;
            q[i] = v;
            sum_x += (v as f32) * d;
        }
        ds[b] = [f16::from_f32(d), f16::from_f32(sum_x)];
        // Pack matching kernel order:
        // x0..x3 = q[0..16] (lo nibbles), x4..x7 = q[16..32] (hi nibbles)
        for j in 0..4 {
            let base = j * 4;
            qs[b * 8 + j] = i32::from_le_bytes([
                q[base] as u8, q[base + 1] as u8, q[base + 2] as u8, q[base + 3] as u8
            ]);
            let base_hi = 16 + j * 4;
            qs[b * 8 + 4 + j] = i32::from_le_bytes([
                q[base_hi] as u8, q[base_hi + 1] as u8, q[base_hi + 2] as u8, q[base_hi + 3] as u8
            ]);
        }
    }
    (qs, ds)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    mi50_hal::init(0)?;
    let stream = Stream::new()?;
    let module = Module::load_bytes(HSACO)?;

    // --- PROVA 0.2a: wave64_sum_dpp ---
    let fn_dpp = module.get_function("test_dpp_sum")?;
    let d_ones = DeviceBuffer::alloc(64 * 4)?;
    let d_iota = DeviceBuffer::alloc(64 * 4)?;
    let mut p_ones = d_ones.ptr;
    let mut p_iota = d_iota.ptr;
    let mut params_dpp = [
        &mut p_ones as *mut _ as *mut c_void,
        &mut p_iota as *mut _ as *mut c_void,
    ];
    unsafe { fn_dpp.launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut params_dpp)?; }
    let mut h_ones = vec![0.0f32; 64];
    let mut h_iota = vec![0.0f32; 64];
    d_ones.copy_to_host(&mut h_ones, &stream)?;
    d_iota.copy_to_host(&mut h_iota, &stream)?;
    stream.synchronize()?;

    let ones_ok = h_ones.iter().all(|&v| (v - 64.0).abs() < 1e-6);
    let iota_ok = h_iota.iter().all(|&v| (v - 2016.0).abs() < 1e-6);
    println!("[PROVA 0.2a] wave64_sum_dpp: ones_ok={} (lane0={}), iota_ok={} (lane0={})",
             ones_ok, h_ones[0], iota_ok, h_iota[0]);
    assert!(ones_ok && iota_ok, "DPP reduction failed!");

    // --- PROVA 0.2b: Correttezza numerica GEMV [2048, 4096] ---
    let rows = 2048usize;
    let k = 4096usize;
    let k_blocks = k / 32;
    let total_blocks = rows * k_blocks;

    let mut w_qs = vec![[0u32; 4]; total_blocks];
    let mut w_dm = vec![[f16::ZERO; 2]; total_blocks];
    let mut w_f64 = vec![0.0f64; rows * k];

    // Deterministic pseudo-random weights
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for r in 0..rows {
        for b in 0..k_blocks {
            let idx = r * k_blocks + b;
            let d = f16::from_f32(0.02 + ((next_u64() % 100) as f32) * 0.001);
            let m = f16::ZERO;
            w_dm[idx] = [d, m];
            let d64 = d.to_f32() as f64;
            let m64 = m.to_f32() as f64;
            for j in 0..4 {
                let mut packed = 0u32;
                for byte_i in 0..4 {
                    let lo = (next_u64() & 0xF) as u32;
                    let hi = (next_u64() & 0xF) as u32;
                    packed |= (lo | (hi << 4)) << (byte_i * 8);
                    let col_lo = b * 32 + j * 4 + byte_i;
                    let col_hi = b * 32 + 16 + j * 4 + byte_i;
                    w_f64[r * k + col_lo] = d64 * (lo as f64) + m64;
                    w_f64[r * k + col_hi] = d64 * (hi as f64) + m64;
                }
                w_qs[idx][j] = packed;
            }
        }
    }

    let mut x_f32 = vec![0.0f32; k];
    for i in 0..k {
        x_f32[i] = ((next_u64() % 2000) as f32 - 1000.0) * 0.002;
    }
    let (x_qs, x_ds) = quantize_x_q8_1(&x_f32);

    // CPU f64 reference
    let mut y_ref = vec![0.0f64; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        for c in 0..k {
            let b = c / 32; let sub = c % 32; let d_x = x_ds[b][0].to_f32() as f64; let word = if sub < 16 { x_qs[b*8 + sub/4] } else { x_qs[b*8 + 4 + (sub-16)/4] }; let qv = ((word >> ((sub % 4)*8)) & 0xFF) as i8 as f64; s += w_f64[r * k + c] * (qv * d_x);
        }
        y_ref[r] = s;
    }

    let d_w_qs = DeviceBuffer::alloc(total_blocks * 16)?;
    let d_w_dm = DeviceBuffer::alloc(total_blocks * 4)?;
    let d_x_qs = DeviceBuffer::alloc(k_blocks * 32)?;
    let d_x_ds = DeviceBuffer::alloc(k_blocks * 4)?;
    let d_y = DeviceBuffer::alloc(rows * 4)?;

    d_w_qs.copy_from_host(&w_qs, &stream)?;
    d_w_dm.copy_from_host(&w_dm, &stream)?;
    d_x_qs.copy_from_host(&x_qs, &stream)?;
    d_x_ds.copy_from_host(&x_ds, &stream)?;
    stream.synchronize()?;

    let fn_gemv = module.get_function("q4_mi50_gemv")?;
    let mut p_wqs = d_w_qs.ptr;
    let mut p_wdm = d_w_dm.ptr;
    let mut p_xqs = d_x_qs.ptr;
    let mut p_xds = d_x_ds.ptr;
    let mut p_y = d_y.ptr;
    let mut rows_i = rows as i32;
    let mut kb_i = k_blocks as i32;
    let mut params = [
        &mut p_wqs as *mut _ as *mut c_void,
        &mut p_wdm as *mut _ as *mut c_void,
        &mut p_xqs as *mut _ as *mut c_void,
        &mut p_xds as *mut _ as *mut c_void,
        &mut p_y as *mut _ as *mut c_void,
        &mut rows_i as *mut _ as *mut c_void,
        &mut kb_i as *mut _ as *mut c_void,
    ];
    unsafe {
        fn_gemv.launch(((rows as u32 + 3) / 4, 1, 1), (256, 1, 1), 0, &stream, &mut params)?;
    }
    let mut y_gpu = vec![0.0f32; rows];
    d_y.copy_to_host(&mut y_gpu, &stream)?;
    stream.synchronize()?;

    let (mut dot, mut n_g, mut n_r, mut max_rel) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for r in 0..rows {
        let g = y_gpu[r] as f64;
        let rf = y_ref[r];
        dot += g * rf;
        n_g += g * g;
        n_r += rf * rf;
        let rel = (g - rf).abs() / rf.abs().max(1e-3);
        if rel > max_rel { max_rel = rel; }
    }
    let cosine = dot / (n_g.sqrt() * n_r.sqrt());
    println!("[PROVA 0.2b] GEMV [2048x4096]: cosine={:.7}, max_rel_err={:.6}", cosine, max_rel);
    for r in 0..5 { println!("  r={}: gpu={:.6}, ref={:.6}", r, y_gpu[r], y_ref[r]); }

    // --- PROVA 0.3: Bandwidth HBM2 su 2.0 GiB (o argomento CLI in GiB) ---
    let gib: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let b_rows = ((gib * 1024.0 * 1024.0 * 1024.0) / ((k_blocks * 20) as f64)) as usize;
    let b_rows = (b_rows / 4) * 4;
    let b_blocks = b_rows * k_blocks;
    let bytes_read = (b_blocks * 20 + k_blocks * 36 + b_rows * 4) as f64;

    println!("[PROVA 0.3] Allocazione {:.2} GiB ({} rows x {} K)...", bytes_read / 1e9, b_rows, k);
    let db_wqs = DeviceBuffer::alloc(b_blocks * 16)?;
    let db_wdm = DeviceBuffer::alloc(b_blocks * 4)?;
    let db_y = DeviceBuffer::alloc(b_rows * 4)?;

    let mut p_bwqs = db_wqs.ptr;
    let mut p_bwdm = db_wdm.ptr;
    let mut p_by = db_y.ptr;
    let mut b_rows_i = b_rows as i32;
    let mut b_params = [
        &mut p_bwqs as *mut _ as *mut c_void,
        &mut p_bwdm as *mut _ as *mut c_void,
        &mut p_xqs as *mut _ as *mut c_void,
        &mut p_xds as *mut _ as *mut c_void,
        &mut p_by as *mut _ as *mut c_void,
        &mut b_rows_i as *mut _ as *mut c_void,
        &mut kb_i as *mut _ as *mut c_void,
    ];

    // Warmup
    for _ in 0..5 {
        unsafe { fn_gemv.launch(((b_rows as u32) / 4, 1, 1), (256, 1, 1), 0, &stream, &mut b_params)?; }
    }
    stream.synchronize()?;

    let ev_start = Event::new()?;
    let ev_stop = Event::new()?;
    let iters = 30;
    ev_start.record(&stream)?;
    for _ in 0..iters {
        unsafe { fn_gemv.launch(((b_rows as u32) / 4, 1, 1), (256, 1, 1), 0, &stream, &mut b_params)?; }
    }
    ev_stop.record(&stream)?;
    ev_stop.synchronize()?;
    let ms = Event::elapsed_ms(&ev_start, &ev_stop)? as f64;
    let avg_s = (ms / 1000.0) / (iters as f64);
    let gb_s = (bytes_read / 1e9) / avg_s;
    println!("[PROVA 0.3] Tempo medio: {:.3} ms | Banda HBM2 effettiva: {:.2} GB/s", avg_s * 1000.0, gb_s);

    Ok(())
}
