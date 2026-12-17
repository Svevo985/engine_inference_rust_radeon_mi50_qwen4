use qwen4_core::engine::Qwen4Engine;
use qwen4_format::gguf::GgufModel;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gguf_path_env = std::env::var("QWEN4_GGUF").unwrap_or_else(|_| "models/qwen4.gguf".to_string());
    let gguf_path = Path::new(&gguf_path_env);
    let arg_path = std::env::args().nth(1)
        .or_else(|| std::env::var("QWEN4_MI50Q").ok())
        .unwrap_or_else(|| "qwen4.mi50q".to_string());
    let mi50_path = Path::new(&arg_path);
    let gguf = GgufModel::open(gguf_path)?;
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, 512)?;

    // Check input_embed + layer by layer via forward_token_debug or copying d_res_hc?
    // Let's temporarily instrument engine.rs to print l_last-0..5 if env QWEN4_DBG=1!
    std::env::set_var("QWEN4_DBG", "1");
    let tok = engine.forward_token(248045, 0)?;
    let mut logits = vec![0.0f32; 248320];
    engine.d_logits.copy_to_host(&mut logits, &engine.stream)?;
    engine.stream.synchronize()?;
    let mut top: Vec<(f32, usize)> = logits.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("MI50 pred={} TOP-5:", tok);
    for i in 0..5 { println!("  #{} id={} logit={:.4}", i, top[i].1, top[i].0); }
    Ok(())
}
