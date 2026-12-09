use half::f16;
use mi50_hal::{DeviceBuffer, Event, Module, Stream};
use std::ffi::c_void;

#[inline]
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    mi50_hal::init(0)?;
    let stream = Stream::new()?;
    let module = Module::load_bytes(mi50_hal::SEQ_HYBRID_HSACO)?;
    let fn_gdn = module.get_function("gdn_state_step")?;
    let fn_qsa = module.get_function("qsa_flash_decode")?;

    // --- PROVA 3.1: Gated DeltaNet 64 step ---
    let d_q = DeviceBuffer::alloc(16 * 128 * 4)?;
    let d_k = DeviceBuffer::alloc(16 * 128 * 4)?;
    let d_v = DeviceBuffer::alloc(32 * 128 * 4)?;
    let d_z = DeviceBuffer::alloc(32 * 128 * 4)?;
    let d_beta = DeviceBuffer::alloc(32 * 4)?;
    let d_gate = DeviceBuffer::alloc(32 * 4)?;
    let d_norm = DeviceBuffer::alloc(128 * 4)?;
    let d_state = DeviceBuffer::alloc(32 * 128 * 128 * 4)?;
    let d_out = DeviceBuffer::alloc(32 * 128 * 4)?;

    let h_norm = vec![1.0f32; 128];
    let h_zero_state = vec![0.0f32; 32 * 128 * 128];
    d_norm.copy_from_host(&h_norm, &stream)?;
    d_state.copy_from_host(&h_zero_state, &stream)?;

    let mut cpu_state = vec![0.0f32; 32 * 128 * 128];
    let mut cpu_out = vec![0.0f32; 32 * 128];

    let (mut pq, mut pk, mut pv, mut pz) = (d_q.ptr, d_k.ptr, d_v.ptr, d_z.ptr);
    let (mut pb, mut pg, mut pn, mut ps, mut po) = (d_beta.ptr, d_gate.ptr, d_norm.ptr, d_state.ptr, d_out.ptr);
    let mut args_gdn = [
        &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
        &mut pv as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void,
        &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
        &mut pn as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
    ];

    for step in 0..64 {
        let mut hq = vec![0.0f32; 16 * 128];
        let mut hk = vec![0.0f32; 16 * 128];
        for h in 0..16 {
            let mut nq = 0.0f32;
            let mut nk = 0.0f32;
            for i in 0..128 {
                let qv = (((step * 17 + h * 7 + i) % 29) as f32 - 14.0) * 0.05;
                let kv = (((step * 13 + h * 11 + i) % 31) as f32 - 15.0) * 0.05;
                hq[h * 128 + i] = qv;
                hk[h * 128 + i] = kv;
                nq += qv * qv;
                nk += kv * kv;
            }
            let rq = 1.0 / (nq + 1e-6).sqrt();
            let rk = 1.0 / (nk + 1e-6).sqrt();
            for i in 0..128 {
                hq[h * 128 + i] *= rq;
                hk[h * 128 + i] *= rk;
            }
        }
        let hv: Vec<f32> = (0..32 * 128).map(|i| (((step + i) % 23) as f32 - 11.0) * 0.03).collect();
        let hz: Vec<f32> = (0..32 * 128).map(|i| (((step * 3 + i) % 19) as f32 - 9.0) * 0.1).collect();
        let hbeta = vec![0.35f32; 32];
        let hgate = vec![-0.05f32; 32];

        d_q.copy_from_host(&hq, &stream)?;
        d_k.copy_from_host(&hk, &stream)?;
        d_v.copy_from_host(&hv, &stream)?;
        d_z.copy_from_host(&hz, &stream)?;
        d_beta.copy_from_host(&hbeta, &stream)?;
        d_gate.copy_from_host(&hgate, &stream)?;
        unsafe { fn_gdn.launch((32, 1, 1), (128, 1, 1), 0, &stream, &mut args_gdn)?; }

        // CPU reference step
        for h in 0..32 {
            let kh = h % 16;
            let decay = hgate[h].exp();
            let beta = hbeta[h];
            let mut out_h = [0.0f32; 128];
            let mut ss = 0.0f32;
            for j in 0..128 {
                let row = &mut cpu_state[(h * 128 + j) * 128..(h * 128 + j + 1) * 128];
                let mut mk = 0.0f32;
                for i in 0..128 {
                    row[i] *= decay;
                    mk += row[i] * hk[kh * 128 + i];
                }
                let delta = (hv[h * 128 + j] - mk) * beta;
                let mut mq = 0.0f32;
                for i in 0..128 {
                    row[i] += delta * hk[kh * 128 + i];
                    mq += row[i] * hq[kh * 128 + i];
                }
                out_h[j] = mq / 128.0f32.sqrt();
                ss += out_h[j] * out_h[j];
            }
            let rms = 1.0 / (ss / 128.0 + 1e-6).sqrt();
            for j in 0..128 {
                cpu_out[h * 128 + j] = out_h[j] * rms * h_norm[j] * sigmoid(hz[h * 128 + j]);
            }
        }
    }

    let mut gpu_out = vec![0.0f32; 32 * 128];
    d_out.copy_to_host(&mut gpu_out, &stream)?;
    stream.synchronize()?;

    let (mut dot, mut ng, mut nc, mut max_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for i in 0..32 * 128 {
        dot += (gpu_out[i] as f64) * (cpu_out[i] as f64);
        ng += (gpu_out[i] as f64).powi(2);
        nc += (cpu_out[i] as f64).powi(2);
        max_err = max_err.max((gpu_out[i] - cpu_out[i]).abs());
    }
    let cos_gdn = dot / (ng.sqrt() * nc.sqrt());
    println!("[PROVA 3.1] Gated DeltaNet 64-step: cosine={:.7}, max_abs_err={:.6}", cos_gdn, max_err);
    assert!(cos_gdn >= 0.9995 && max_err < 5e-3);

    // --- PROVA 3.2: QSA FlashDecode n_sel=2048 & Timing 30x GDN + 10x QSA ---
    let n_sel = 2048usize;
    let d_qq = DeviceBuffer::alloc(16 * 256 * 4)?;
    let d_qg = DeviceBuffer::alloc(16 * 256 * 4)?;
    let d_kc = DeviceBuffer::alloc(n_sel * 2 * 256 * 2)?;
    let d_vc = DeviceBuffer::alloc(n_sel * 2 * 256 * 2)?;
    let d_sel = DeviceBuffer::alloc(n_sel * 4)?;
    let d_qo = DeviceBuffer::alloc(16 * 256 * 4)?;

    let h_sel: Vec<i32> = (0..n_sel as i32).collect();
    let h_qq = vec![0.1f32; 16 * 256];
    let h_qg = vec![0.2f32; 16 * 256];
    let h_kc = vec![f16::from_f32(0.05); n_sel * 2 * 256];
    let h_vc = vec![f16::from_f32(0.03); n_sel * 2 * 256];
    d_sel.copy_from_host(&h_sel, &stream)?;
    d_qq.copy_from_host(&h_qq, &stream)?;
    d_qg.copy_from_host(&h_qg, &stream)?;
    d_kc.copy_from_host(&h_kc, &stream)?;
    d_vc.copy_from_host(&h_vc, &stream)?;
    stream.synchronize()?;

    let (mut pqq, mut pqg, mut pkc, mut pvc, mut psel, mut pqo) = (d_qq.ptr, d_qg.ptr, d_kc.ptr, d_vc.ptr, d_sel.ptr, d_qo.ptr);
    let mut n_sel_i = n_sel as i32;
    let mut args_qsa = [
        &mut pqq as *mut _ as *mut c_void, &mut pqg as *mut _ as *mut c_void,
        &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
        &mut psel as *mut _ as *mut c_void, &mut n_sel_i as *mut _ as *mut c_void,
        &mut pqo as *mut _ as *mut c_void,
    ];

    for _ in 0..5 {
        unsafe {
            fn_gdn.launch((32, 1, 1), (128, 1, 1), 0, &stream, &mut args_gdn)?;
            fn_qsa.launch((16, 1, 1), (256, 1, 1), 0, &stream, &mut args_qsa)?;
        }
    }
    stream.synchronize()?;

    let ev0 = Event::new()?;
    let ev1 = Event::new()?;
    ev0.record(&stream)?;
    for _ in 0..30 {
        unsafe { fn_gdn.launch((32, 1, 1), (128, 1, 1), 0, &stream, &mut args_gdn)?; }
    }
    for _ in 0..10 {
        unsafe { fn_qsa.launch((16, 1, 1), (256, 1, 1), 0, &stream, &mut args_qsa)?; }
    }
    ev1.record(&stream)?;
    ev1.synchronize()?;
    let ms_seq = Event::elapsed_ms(&ev0, &ev1)?;
    println!("[PROVA 3.2] Timing 30x GDN + 10x QSA (n_sel=2048): {:.3} ms", ms_seq);
    Ok(())
}
