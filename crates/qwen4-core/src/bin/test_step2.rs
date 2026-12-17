use half::f16;
use mi50_hal::{DeviceBuffer, Event, Module, Stream};
use qwen4_core::mi50q::Mi50File;
use qwen4_format::pack::dequantize_block_q4_mi50;
use std::ffi::c_void;
use std::path::Path;



#[inline]
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
#[inline]
fn silu(x: f32) -> f32 { x * sigmoid(x) }

fn dequant_q8_mi50_matvec(w: &[u8], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let kb = k / 32;
    let rbytes = kb * 34;
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let rp = &w[r * rbytes..(r + 1) * rbytes];
        let mut acc = 0.0f32;
        for b in 0..kb {
            let blk = &rp[b * 34..(b + 1) * 34];
            let d = f16::from_le_bytes([blk[32], blk[33]]).to_f32();
            let mut s = 0.0f32;
            for i in 0..32 {
                s += (blk[i] as i8 as f32) * x[b * 32 + i];
            }
            acc += s * d;
        }
        out[r] = acc;
    }
    out
}

fn dequant_q4_mi50_matvec(w: &[u8], eid: usize, rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let kb = k / 32;
    let rbytes = kb * 20;
    let ebytes = rows * rbytes;
    let ew = &w[eid * ebytes..(eid + 1) * ebytes];
    let mut out = vec![0.0f32; rows];
    let mut tmp = [0.0f32; 32];
    for r in 0..rows {
        let rp = &ew[r * rbytes..(r + 1) * rbytes];
        let mut acc = 0.0f32;
        for b in 0..kb {
            let blk = &rp[b * 20..(b + 1) * 20];
            let qs: &[u8; 16] = blk[0..16].try_into().unwrap();
            let dm = [
                f16::from_le_bytes([blk[16], blk[17]]),
                f16::from_le_bytes([blk[18], blk[19]]),
            ];
            dequantize_block_q4_mi50(qs, &dm, &mut tmp);
            for i in 0..32 {
                acc += tmp[i] * x[b * 32 + i];
            }
        }
        out[r] = acc;
    }
    out
}

fn cpu_ref_blk0(mi50: &Mi50File, res_hc_in: &[f32]) -> (Vec<f32>, Vec<usize>) {
    // 1. HC mix
    let w_norm_b = mi50.tensor_slice("blk.0.hc_ffn_norm.weight");
    let w_norm: Vec<f32> = w_norm_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut xn = vec![0.0f32; 8192];
    for c in 0..4 {
        let xc = &res_hc_in[c * 2048..(c + 1) * 2048];
        let ss: f32 = xc.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / 2048.0 + 1e-6).sqrt();
        for i in 0..2048 {
            xn[c * 2048 + i] = xc[i] * inv * w_norm[c * 2048 + i];
        }
    }
    let raw = dequant_q8_mi50_matvec(mi50.tensor_slice("blk.0.hc_ffn_down_inject.weight"), 260, 8192, &xn);
    let lo: Vec<f32> = raw[0..256].iter().map(|&v| silu(0.25 * v)).collect();
    let inject: Vec<f32> = raw[256..260].iter().map(|&v| 0.25 * v).collect();
    let gate = dequant_q8_mi50_matvec(mi50.tensor_slice("blk.0.hc_ffn_up.weight"), 8192, 256, &lo);
    let mut mixed = vec![0.0f32; 2048];
    for i in 0..2048 {
        let mut m = 0.0f32;
        for c in 0..4 {
            m += xn[c * 2048 + i] * sigmoid(gate[c * 2048 + i]);
        }
        mixed[i] = 0.25 * m;
    }

    // 2. Router
    let w_gi: Vec<f32> = mi50.tensor_slice("blk.0.ffn_gate_inp.weight")
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let w_gish: Vec<f32> = mi50.tensor_slice("blk.0.ffn_gate_inp_shexp.weight")
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut logits = vec![0.0f32; 256];
    for e in 0..256 {
        let mut s = 0.0f32;
        for i in 0..2048 { s += w_gi[e * 2048 + i] * mixed[i]; }
        logits[e] = s;
    }
    let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_p: f32 = probs.iter().sum();
    for p in &mut probs { *p /= sum_p; }

    let mut idx_p: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    idx_p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    idx_p.truncate(8);
    let top_sum: f32 = idx_p.iter().map(|x| x.1).sum();
    let top_ids: Vec<usize> = idx_p.iter().map(|x| x.0).collect();

    // 3. MoE
    let mut ffn_out = vec![0.0f32; 2048];
    let wg = mi50.tensor_slice("blk.0.ffn_gate_exps.weight");
    let wu = mi50.tensor_slice("blk.0.ffn_up_exps.weight");
    let wd = mi50.tensor_slice("blk.0.ffn_down_exps.weight");
    for &(eid, p) in &idx_p {
        let w = p / top_sum;
        let g = dequant_q4_mi50_matvec(wg, eid, 512, 2048, &mixed);
        let u = dequant_q4_mi50_matvec(wu, eid, 512, 2048, &mixed);
        let mid: Vec<f32> = (0..512).map(|i| silu(g[i]) * u[i]).collect();
        let d = dequant_q4_mi50_matvec(wd, eid, 2048, 512, &mid);
        for i in 0..2048 { ffn_out[i] += d[i] * w; }
    }
    // Shared expert
    let sh_dot: f32 = (0..2048).map(|i| w_gish[i] * mixed[i]).sum();
    let g_sh = sigmoid(sh_dot);
    let gs = dequant_q8_mi50_matvec(mi50.tensor_slice("blk.0.ffn_gate_shexp.weight"), 512, 2048, &mixed);
    let us = dequant_q8_mi50_matvec(mi50.tensor_slice("blk.0.ffn_up_shexp.weight"), 512, 2048, &mixed);
    let mids: Vec<f32> = (0..512).map(|i| silu(gs[i]) * us[i]).collect();
    let ds = dequant_q8_mi50_matvec(mi50.tensor_slice("blk.0.ffn_down_shexp.weight"), 2048, 512, &mids);
    for i in 0..2048 { ffn_out[i] += ds[i] * g_sh; }

    // 4. HC combine
    let mut res_out = res_hc_in.to_vec();
    for c in 0..4 {
        let w = 2.0 * sigmoid(inject[c]);
        for i in 0..2048 {
            res_out[c * 2048 + i] += ffn_out[i] * w;
        }
    }
    (res_out, top_ids)
}

fn upload(mi50: &Mi50File, name: &str, stream: &Stream) -> mi50_hal::Result<DeviceBuffer> {
    let s = mi50.tensor_slice(name);
    let buf = DeviceBuffer::alloc(s.len())?;
    buf.copy_from_host(s, stream)?;
    Ok(buf)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    mi50_hal::init(0)?;
    let stream = Stream::new()?;
    let mi50_path_env = std::env::var("QWEN4_MI50Q").unwrap_or_else(|_| "qwen4.mi50q".to_string());
    let mi50 = Mi50File::open(Path::new(&mi50_path_env))?;

    let module = Module::load_bytes(mi50_hal::MOE_HC_HSACO)?;
    let fn_hc_mix = module.get_function("hc_mix_quant_q8")?;
    let fn_router = module.get_function("moe_router_top8")?;
    let fn_moe    = module.get_function("fused_moe_ffn")?;
    let fn_hc_cmb = module.get_function("hc_combine")?;

    let d_w_norm = upload(&mi50, "blk.0.hc_ffn_norm.weight", &stream)?;
    let d_w_di   = upload(&mi50, "blk.0.hc_ffn_down_inject.weight", &stream)?;
    let d_w_up   = upload(&mi50, "blk.0.hc_ffn_up.weight", &stream)?;
    let d_w_gi   = upload(&mi50, "blk.0.ffn_gate_inp.weight", &stream)?;
    let d_w_gish = upload(&mi50, "blk.0.ffn_gate_inp_shexp.weight", &stream)?;
    let d_wg     = upload(&mi50, "blk.0.ffn_gate_exps.weight", &stream)?;
    let d_wu     = upload(&mi50, "blk.0.ffn_up_exps.weight", &stream)?;
    let d_wd     = upload(&mi50, "blk.0.ffn_down_exps.weight", &stream)?;
    let d_wg_sh  = upload(&mi50, "blk.0.ffn_gate_shexp.weight", &stream)?;
    let d_wu_sh  = upload(&mi50, "blk.0.ffn_up_shexp.weight", &stream)?;
    let d_wd_sh  = upload(&mi50, "blk.0.ffn_down_shexp.weight", &stream)?;

    let mut h_res_hc = vec![0.0f32; 8192];
    for i in 0..8192 { h_res_hc[i] = ((i % 97) as f32 - 48.0) * 0.02; }

    let d_res_hc = DeviceBuffer::alloc(8192 * 4)?;
    let d_cur_f32 = DeviceBuffer::alloc(2048 * 4)?;
    let d_q8_qs = DeviceBuffer::alloc(64 * 32)?;
    let d_q8_ds = DeviceBuffer::alloc(64 * 4)?;
    let d_inject = DeviceBuffer::alloc(4 * 4)?;
    let d_exp_ids = DeviceBuffer::alloc(8 * 4)?;
    let d_exp_w = DeviceBuffer::alloc(9 * 4)?;
    let d_ffn_out = DeviceBuffer::alloc(2048 * 4)?;

    d_res_hc.copy_from_host(&h_res_hc, &stream)?;
    stream.synchronize()?;

    let (mut p_res, mut p_wn, mut p_wdi, mut p_wup) = (d_res_hc.ptr, d_w_norm.ptr, d_w_di.ptr, d_w_up.ptr);
    let (mut p_cur, mut p_qs, mut p_ds, mut p_inj) = (d_cur_f32.ptr, d_q8_qs.ptr, d_q8_ds.ptr, d_inject.ptr);
    let mut args_mix = [
        &mut p_res as *mut _ as *mut c_void, &mut p_wn as *mut _ as *mut c_void,
        &mut p_wdi as *mut _ as *mut c_void, &mut p_wup as *mut _ as *mut c_void,
        &mut p_cur as *mut _ as *mut c_void, &mut p_qs as *mut _ as *mut c_void,
        &mut p_ds as *mut _ as *mut c_void, &mut p_inj as *mut _ as *mut c_void,
    ];

    let (mut p_gi, mut p_gish, mut p_eids, mut p_ew, mut p_ffn) = (d_w_gi.ptr, d_w_gish.ptr, d_exp_ids.ptr, d_exp_w.ptr, d_ffn_out.ptr);
    let mut args_rtr = [
        &mut p_gi as *mut _ as *mut c_void, &mut p_gish as *mut _ as *mut c_void,
        &mut p_cur as *mut _ as *mut c_void, &mut p_eids as *mut _ as *mut c_void,
        &mut p_ew as *mut _ as *mut c_void, &mut p_ffn as *mut _ as *mut c_void,
    ];

    let (mut p_wg, mut p_wu, mut p_wd) = (d_wg.ptr, d_wu.ptr, d_wd.ptr);
    let (mut p_wgsh, mut p_wush, mut p_wdsh) = (d_wg_sh.ptr, d_wu_sh.ptr, d_wd_sh.ptr);
    let mut args_moe = [
        &mut p_wg as *mut _ as *mut c_void, &mut p_wu as *mut _ as *mut c_void, &mut p_wd as *mut _ as *mut c_void,
        &mut p_wgsh as *mut _ as *mut c_void, &mut p_wush as *mut _ as *mut c_void, &mut p_wdsh as *mut _ as *mut c_void,
        &mut p_qs as *mut _ as *mut c_void, &mut p_ds as *mut _ as *mut c_void, &mut p_cur as *mut _ as *mut c_void,
        &mut p_eids as *mut _ as *mut c_void, &mut p_ew as *mut _ as *mut c_void, &mut p_ffn as *mut _ as *mut c_void,
    ];

    let mut args_cmb = [
        &mut p_res as *mut _ as *mut c_void, &mut p_ffn as *mut _ as *mut c_void, &mut p_inj as *mut _ as *mut c_void,
    ];

    unsafe {
        fn_hc_mix.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_mix)?;
        fn_router.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_rtr)?;
        fn_moe.launch((8, 9, 1), (256, 1, 1), 0, &stream, &mut args_moe)?;
        fn_hc_cmb.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_cmb)?;
    }

    let mut gpu_out = vec![0.0f32; 8192];
    let mut gpu_eids = vec![0i32; 8];
    d_res_hc.copy_to_host(&mut gpu_out, &stream)?;
    d_exp_ids.copy_to_host(&mut gpu_eids, &stream)?;
    stream.synchronize()?;

    let (cpu_out, cpu_eids) = cpu_ref_blk0(&mi50, &h_res_hc);
    let (mut dot, mut ng, mut nc) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..8192 {
        dot += (gpu_out[i] as f64) * (cpu_out[i] as f64);
        ng += (gpu_out[i] as f64).powi(2);
        nc += (cpu_out[i] as f64).powi(2);
    }
    let cosine = dot / (ng.sqrt() * nc.sqrt());
    let matches = gpu_eids.iter().filter(|&&id| cpu_eids.contains(&(id as usize))).count();
    println!("[PROVA 2.1] Blocco blk.0 HC+MoE: cosine_sim = {:.6}, Top-8 match = {}/8", cosine, matches);
    println!("  GPU eids: {:?} | CPU eids: {:?}", gpu_eids, cpu_eids);

    // --- PROVA 2.2: Timing 40 layer ---
    for _ in 0..10 {
        unsafe {
            fn_hc_mix.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_mix)?;
            fn_router.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_rtr)?;
            fn_moe.launch((8, 9, 1), (256, 1, 1), 0, &stream, &mut args_moe)?;
            fn_hc_cmb.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_cmb)?;
        }
    }
    stream.synchronize()?;
    let ev0 = Event::new()?;
    let ev1 = Event::new()?;
    ev0.record(&stream)?;
    for _ in 0..40 {
        unsafe {
            fn_hc_mix.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_mix)?;
            fn_router.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_rtr)?;
            fn_moe.launch((8, 9, 1), (256, 1, 1), 0, &stream, &mut args_moe)?;
            fn_hc_cmb.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut args_cmb)?;
        }
    }
    ev1.record(&stream)?;
    ev1.synchronize()?;
    let ms40 = Event::elapsed_ms(&ev0, &ev1)?;
    println!("[PROVA 2.2] Timing 40x (HC+Router+FusedMoE+HC): {:.3} ms ({:.1} us/layer)", ms40, (ms40 * 1000.0) / 40.0);
    Ok(())
}
