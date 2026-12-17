use qwen4_format::gguf::GgufModel;
use qwen4_format::ple::PleEngine;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let main_path_env = std::env::var("QWEN4_GGUF").unwrap_or_else(|_| "models/qwen4.gguf".to_string());
    let main_path = Path::new(&main_path_env);
    let mtp_path_env = std::env::var("QWEN4_MTP_GGUF").unwrap_or_else(|_| "models/mtp-Qwen4-35B-A3B-Q4_0.gguf".to_string());
    let mtp_path = Path::new(&mtp_path_env);

    let t0 = Instant::now();
    let model = GgufModel::open(main_path)?;
    let mtp = GgufModel::open(mtp_path)?;
    println!("[PROVA 1.1] Main tensors: {} (in {:.1} ms) | MTP tensors: {}",
             model.tensors.len(), t0.elapsed().as_secs_f64() * 1000.0, mtp.tensors.len());

    let ple = PleEngine::new(&model);
    let mut buf = vec![0.0f32; 2048];
    // Warmup
    for i in 0..100 {
        ple.lookup_f32(1000 + i, Some(999 + i), Some(998 + i), &mut buf);
    }
    let t1 = Instant::now();
    for i in 0..1000 {
        ple.lookup_f32(2000 + (i % 50), Some(1999), Some(1998), &mut buf);
    }
    let us_per_lookup = t1.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!("[PROVA 1.2] PLE lookup_f32 avg (warm): {:.2} us | buf[0..4]={:?}", us_per_lookup, &buf[0..4]);

    let status = std::fs::read_to_string("/proc/self/status")?;
    for line in status.lines() {
        if line.starts_with("VmRSS:") || line.starts_with("VmSwap:") {
            println!("  {}", line);
        }
    }
    Ok(())
}
