use qwen4_core::engine::Qwen4Engine;
use qwen4_core::mtp::MtpHead;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_format::gguf::GgufModel;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gguf_path_env = std::env::var("QWEN4_GGUF").unwrap_or_else(|_| "models/qwen4.gguf".to_string());
    let gguf_path = Path::new(&gguf_path_env);
    let mi50_path_env = std::env::var("QWEN4_MI50Q").unwrap_or_else(|_| "qwen4.mi50q".to_string());
    let mi50_path = Path::new(&mi50_path_env);
    let mtp_path_env = std::env::var("QWEN4_MTP").unwrap_or_else(|_| "qwen4-mtp.mi50q".to_string());
    let mtp_path = Path::new(&mtp_path_env);

    let gguf = GgufModel::open(gguf_path)?;
    let tok = BpeTokenizer::from_gguf(&gguf);
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, 4096)?;
    let mut mtp = MtpHead::load(mtp_path, 4096, &engine.stream)?;
    engine.stream.synchronize()?;

    // Warmup GraphExec di engine & mtp fuori cronometro, poi reset
    let _ = engine.forward_token(1, 0)?;
    let _ = mtp.draft_step(&mut engine, 2, 0)?;
    mtp.advance_kv(&mut engine, 3, 1)?;
    engine.reset_state()?;
    mtp.reset_state(&engine.stream)?;

    let prompt = "<|im_start|>user\nCiao, chi sei? Rispondi in italiano in una frase.<|im_end|>\n<|im_start|>assistant\n";
    let prompt_tokens = tok.encode_greedy(prompt);
    let mut pos = 0i32;
    let mut next_tok = 0i32;
    for (i, &t) in prompt_tokens.iter().enumerate() {
        next_tok = engine.forward_token(t, pos)?;
        if i + 1 < prompt_tokens.len() {
            mtp.advance_kv(&mut engine, prompt_tokens[i + 1], pos)?;
        }
        pos += 1;
    }

    let mut accepted = 0usize;
    let n_steps = 128usize;
    let mut draft_ms = 0.0f64;
    let mut out_ids = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        out_ids.push(next_tok);
        let t0 = Instant::now();
        let draft1 = mtp.draft_step(&mut engine, next_tok, pos - 1)?;
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let real_next = engine.forward_token(next_tok, pos)?;
        if draft1 == real_next { accepted += 1; }
        next_tok = real_next;
        pos += 1;
    }
    println!("Output:\n{}", tok.decode_tokens(&out_ids));
    println!("[MTP TEST v4] Acceptance@1 = {}/{} ({:.1}%) | Avg draft_step = {:.3} ms",
        accepted, n_steps, 100.0 * accepted as f64 / n_steps as f64, draft_ms / n_steps as f64);
    Ok(())
}
