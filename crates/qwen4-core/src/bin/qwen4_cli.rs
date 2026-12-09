use qwen4_core::engine::Qwen4Engine;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_format::gguf::GgufModel;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gguf_path = Path::new("/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M/Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00001-of-00003.gguf");
    let mi50_path = Path::new("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-obliterated-v4.mi50q");

    println!("Caricamento GGUF + .mi50q sulla MI50...");
    let t0 = Instant::now();
    let gguf = GgufModel::open(gguf_path)?;
    let tok = BpeTokenizer::from_gguf(&gguf);
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, 4096)?;
    println!("Modello caricato in {:.2} s!", t0.elapsed().as_secs_f64());

    let prompt = "<|im_start|>user\nCiao, chi sei? Rispondi in italiano in una frase.<|im_end|>\n<|im_start|>assistant\n";
    let prompt_tokens = tok.encode_greedy(prompt);
    println!("Prompt ({} tok): {:?}", prompt_tokens.len(), prompt_tokens);

    let mut pos = 0i32;
    let mut next_tok = 0i32;
    for &t in &prompt_tokens {
        next_tok = engine.forward_token(t, pos)?;
        pos += 1;
    }

    let t_gen = Instant::now();
    let n_gen = 32;
    let mut out_ids = Vec::with_capacity(n_gen);
    for _ in 0..n_gen {
        out_ids.push(next_tok);
        next_tok = engine.forward_token(next_tok, pos)?;
        pos += 1;
    }
    let dt = t_gen.elapsed().as_secs_f64();
    println!("Token generati: {:?}", out_ids);
    println!("Output:\n{}", tok.decode_tokens(&out_ids));
    println!("[BENCH] {} tok in {:.2} s => {:.2} tok/s", n_gen, dt, n_gen as f64 / dt);
    engine.profile_token(next_tok, pos)?;
    if let Ok(st) = std::fs::read_to_string("/proc/self/status") { for l in st.lines() { if l.starts_with("VmSwap") || l.starts_with("VmRSS") { println!("{}", l); } } }
    Ok(())
}
