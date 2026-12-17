use qwen4_core::engine::Qwen4Engine;
use qwen4_core::mtp::MtpHead;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_core::verify_m3::VerifyM3;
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
    let prompt_path_env = std::env::var("QWEN4_PROMPT").unwrap_or_else(|_| "bench/prompt_coding.txt".to_string());
    let prompt_path = Path::new(&prompt_path_env);

    let t0 = Instant::now();
    let gguf = GgufModel::open(gguf_path)?;
    let tok = BpeTokenizer::from_gguf(&gguf);
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, 4096)?;
    let mut mtp = MtpHead::load(mtp_path, 4096, &engine.stream)?;
    let mut v3 = VerifyM3::new(&engine)?;
    engine.stream.synchronize()?;
    println!("[MTP-M3] Modello + MTP + VerifyM3 caricati in {:.2} s", t0.elapsed().as_secs_f64());

    let prompt = std::fs::read_to_string(prompt_path)?;
    let prompt_tokens = tok.encode_greedy(&prompt);
    println!("[MTP-M3] Prompt: {} token", prompt_tokens.len());

    // Prefill del prompt: per i < prompt_len-1 aggiorniamo la KV cache MTP col token reale prompt_tokens[i+1].
    // Sull'ultimo token lasciamo engine.d_res_hc = h_trunk(prompt_len-1) intatto per il primo draft MTP!
    let mut pos = 0i32;
    let mut next_tok = 0i32;
    let plen = prompt_tokens.len();
    for (i, &t) in prompt_tokens.iter().enumerate() {
        next_tok = engine.forward_token(t, pos)?;
        if i + 1 < plen {
            let _ = mtp.draft_step(&mut engine, prompt_tokens[i + 1], pos)?;
        }
        pos += 1;
    }

    // Warmup GraphExec M=3 prima del cronometro (preserva stato con snapshot+rollback)
    v3.snapshot_states(&engine)?;
    let _ = v3.verify_step_m3(&mut engine, [next_tok, next_tok, next_tok], pos)?;
    // Ripristina stato pre-warmup usando ssm_m_backups
    for (src, dst) in v3.ssm_m_backups.iter().zip(engine.ssm_m_states.iter()) {
        dst.copy_from_device_async(src, src.size, &engine.stream)?;
    }
    for (src, dst) in v3.ssm_conv_backups.iter().zip(engine.ssm_conv_states.iter()) {
        dst.copy_from_device_async(src, src.size, &engine.stream)?;
    }
    engine.ple_conv_hist.copy_from_device_async(&v3.ple_hist_backup, engine.ple_conv_hist.size, &engine.stream)?;
    engine.stream.synchronize()?;

    let target_tokens = 256usize;
    let mut out_ids = Vec::with_capacity(target_tokens + 4);
    let mut cycles = 0usize;
    let mut acc_d1 = 0usize;
    let mut acc_d2 = 0usize;
    let mut t_draft_tot = 0.0f64;
    let mut t_ver_tot = 0.0f64;

    let t_gen = Instant::now();
    while out_ids.len() < target_tokens {
        cycles += 1;
        let td = Instant::now();
        // Genera 2 draft consecutivi con MTP (blk.40): d1 a pos-1 (da h_trunk(pos-1), next_tok), d2 a pos
        let d1 = mtp.draft_step(&mut engine, next_tok, pos - 1)?;
        let d2 = mtp.draft_step(&mut engine, d1, pos)?;
        t_draft_tot += td.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        let preds = v3.verify_step_m3(&mut engine, [next_tok, d1, d2], pos)?;
        t_ver_tot += tv.elapsed().as_secs_f64() * 1000.0;

        let copy_h_trunk = |eng: &mut Qwen4Engine, v3_ref: &VerifyM3, m_idx: usize| -> mi50_hal::Result<()> {
            unsafe {
                let src_h = mi50_hal::DeviceBuffer { ptr: v3_ref.d_res_hc_3.ptr.add(m_idx * 8192 * 4), size: 8192 * 4 };
                eng.d_res_hc.copy_from_device_async(&src_h, 8192 * 4, &eng.stream)?;
                std::mem::forget(src_h);
            }
            Ok(())
        };

        if preds[0] == d1 && preds[1] == d2 {
            // 3 token emessi: ZERO rollback e ZERO replay!
            out_ids.push(next_tok);
            out_ids.push(d1);
            out_ids.push(d2);
            engine.prev2 = Some(d1);
            engine.prev1 = Some(d2);
            // Aggiorna KV cache MTP a pos+1 (con h_trunk(pos+1) e d2) cosÃ¬ non ci sono buchi nella KV cache MTP
            copy_h_trunk(&mut engine, &v3, 1)?;
            let _ = mtp.draft_step(&mut engine, d2, pos + 1)?;
            copy_h_trunk(&mut engine, &v3, 2)?;
            next_tok = preds[2];
            pos += 3;
            acc_d1 += 1;
            acc_d2 += 1;
        } else if preds[0] == d1 {
            // 2 token emessi: rollback DtoD istantaneo (~0.15 ms) a snap1, ZERO replay!
            out_ids.push(next_tok);
            out_ids.push(d1);
            v3.restore_after_token(&engine, 1)?;
            engine.prev2 = Some(next_tok);
            engine.prev1 = Some(d1);
            copy_h_trunk(&mut engine, &v3, 1)?;
            next_tok = preds[1];
            pos += 2;
            acc_d1 += 1;
        } else {
            // 1 token emesso: rollback DtoD istantaneo (~0.15 ms) a snap0, ZERO replay!
            out_ids.push(next_tok);
            v3.restore_after_token(&engine, 0)?;
            engine.prev2 = engine.prev1;
            engine.prev1 = Some(next_tok);
            copy_h_trunk(&mut engine, &v3, 0)?;
            next_tok = preds[0];
            pos += 1;
        }
    }
    let dt = t_gen.elapsed().as_secs_f64();
    let n_gen = out_ids.len();
    println!("=== [MTP-M3 BENCHMARK (ZERO-REPLAY)] ===");
    println!("  Token generati : {} in {:.3} s => {:.2} tok/s!!", n_gen, dt, n_gen as f64 / dt);
    println!("  Cicli M=3      : {} ({:.2} tok/ciclo | Acc@1 = {:.1}% | Acc@2 = {:.1}%)",
        cycles, n_gen as f64 / cycles as f64,
        100.0 * acc_d1 as f64 / cycles as f64,
        100.0 * acc_d2 as f64 / cycles as f64);
    println!("  Avg draft (2x) : {:.3} ms | Avg verify M=3 : {:.3} ms",
        t_draft_tot / cycles as f64, t_ver_tot / cycles as f64);
    println!("=== OUTPUT PREVIEW (primi 400 char) ===");
    let txt = tok.decode_tokens(&out_ids);
    println!("{}", &txt[..txt.len().min(400)]);
    Ok(())
}

