use qwen4_core::engine::Qwen4Engine;
use qwen4_core::mtp::MtpHead;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_core::verify_m2::VerifyM2;
use qwen4_format::gguf::GgufModel;
use std::path::Path;
use std::time::Instant;

fn read_vmswap_kb() -> Option<String> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if line.starts_with("VmSwap:") {
            return Some(line.trim().to_string());
        }
    }
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let max_ctx: usize = args
        .iter()
        .position(|a| a == "--ctx")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let n_gen_target: usize = args
        .iter()
        .position(|a| a == "--tokens")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);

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
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, max_ctx)?;
    let mut mtp = MtpHead::load(mtp_path, max_ctx, &engine.stream)?;
    let mut v2 = VerifyM2::new(&engine)?;
    engine.stream.synchronize()?;
    println!("[MTP-M2] Modello v4 + MTP v4 + VerifyM2 (max_ctx={}) caricati in {:.2} s", max_ctx, t0.elapsed().as_secs_f64());

    // Warmup tutti i GraphExec prima del cronometro
    let _ = engine.forward_token(1, 0)?;
    let _ = mtp.draft_step(&mut engine, 2, 0)?;
    mtp.advance_kv(&mut engine, 3, 1)?;
    v2.snapshot_states(&engine)?;
    let _ = v2.verify_step_m2(&mut engine, [4, 5], 2)?;
    v2.restore_after_token_0(&engine)?;
    engine.reset_state()?;
    mtp.reset_state(&engine.stream)?;
    v2.reset_state(&engine)?;

    let prompt = std::fs::read_to_string(prompt_path)?;
    let prompt_tokens = tok.encode_greedy(&prompt);
    println!("[MTP-M2] Prompt: {} token | Target gen: {} token", prompt_tokens.len(), n_gen_target);

    // 1. Baseline MTP OFF (greedy ground truth)
    let mut pos_base = 0i32;
    let mut next_base = 0i32;
    for &t in &prompt_tokens {
        next_base = engine.forward_token(t, pos_base)?;
        pos_base += 1;
    }
    let mut base_ids = Vec::with_capacity(n_gen_target);
    let t_base = Instant::now();
    for _ in 0..n_gen_target {
        base_ids.push(next_base);
        next_base = engine.forward_token(next_base, pos_base)?;
        pos_base += 1;
    }
    let dt_base = t_base.elapsed().as_secs_f64();
    println!(
        "[BASELINE MTP OFF] {} tok in {:.3} s => {:.2} tok/s ({:.3} ms/tok)",
        base_ids.len(),
        dt_base,
        base_ids.len() as f64 / dt_base,
        dt_base * 1000.0 / base_ids.len() as f64
    );

    // Reset completo per run MTP ON
    engine.reset_state()?;
    mtp.reset_state(&engine.stream)?;
    v2.reset_state(&engine)?;

    // 2. MTP ON (K=1, M=2)
    let mut pos = 0i32;
    let mut next_tok = 0i32;
    let plen = prompt_tokens.len();
    for (i, &t) in prompt_tokens.iter().enumerate() {
        next_tok = engine.forward_token(t, pos)?;
        if i + 1 < plen {
            mtp.advance_kv(&mut engine, prompt_tokens[i + 1], pos)?;
        }
        pos += 1;
    }

    let mut out_ids = Vec::with_capacity(n_gen_target + 2);
    let mut cycles = 0usize;
    let mut acc_d1 = 0usize;
    let mut t_draft_tot = 0.0f64;
    let mut t_ver_tot = 0.0f64;
    let mut t_post_tot = 0.0f64;

    let copy_h_trunk = |eng: &mut Qwen4Engine, v2_ref: &VerifyM2, m_idx: usize| -> mi50_hal::Result<()> {
        unsafe {
            let src_h = mi50_hal::DeviceBuffer {
                ptr: v2_ref.d_res_hc_2.ptr.add(m_idx * 8192 * 4),
                size: 8192 * 4,
            };
            eng.d_res_hc.copy_from_device_async(&src_h, 8192 * 4, &eng.stream)?;
            std::mem::forget(src_h);
        }
        Ok(())
    };

    let t_gen = Instant::now();
    while out_ids.len() < n_gen_target {
        cycles += 1;
        let td = Instant::now();
        let d1 = mtp.draft_step(&mut engine, next_tok, pos - 1)?;
        t_draft_tot += td.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        let preds = v2.verify_step_m2(&mut engine, [next_tok, d1], pos)?;
        t_ver_tot += tv.elapsed().as_secs_f64() * 1000.0;

        let tp = Instant::now();
        if preds[0] == d1 {
            // Accepted! 2 tokens emitted, ZERO rollback!
            out_ids.push(next_tok);
            out_ids.push(d1);
            // Aggiorna KV cache blk.40 all'indice pos con (h_trunk(pos), d1)
            copy_h_trunk(&mut engine, &v2, 0)?;
            mtp.advance_kv(&mut engine, d1, pos)?;
            copy_h_trunk(&mut engine, &v2, 1)?;
            engine.prev2 = Some(next_tok);
            engine.prev1 = Some(d1);
            next_tok = preds[1];
            pos += 2;
            acc_d1 += 1;
        } else {
            // Rejected: 1 token emitted, O(1) rollback GraphExec a snap0 (ZERO replay!)
            out_ids.push(next_tok);
            v2.restore_after_token_0(&engine)?;
            copy_h_trunk(&mut engine, &v2, 0)?;
            engine.prev2 = engine.prev1;
            engine.prev1 = Some(next_tok);
            next_tok = preds[0];
            pos += 1;
        }
        t_post_tot += tp.elapsed().as_secs_f64() * 1000.0;
    }
    engine.stream.synchronize()?;
    let dt = t_gen.elapsed().as_secs_f64();
    let n_gen = out_ids.len();

    // Verifica 100% greedy invariance (MTP ON == MTP OFF)
    let cmp_len = base_ids.len().min(out_ids.len());
    let mut first_mismatch: Option<(usize, i32, i32)> = None;
    let mut matches = 0usize;
    for i in 0..cmp_len {
        if out_ids[i] == base_ids[i] {
            matches += 1;
        } else if first_mismatch.is_none() {
            first_mismatch = Some((i, base_ids[i], out_ids[i]));
        }
    }

    println!("=== [MTP-M2 BENCHMARK (ZERO-REPLAY v4)] ===");
    println!(
        "  MTP ON speed   : {} tok in {:.3} s => {:.2} tok/s (speedup {:.2}x vs {:.2} tok/s baseline)",
        n_gen,
        dt,
        n_gen as f64 / dt,
        (n_gen as f64 / dt) / (base_ids.len() as f64 / dt_base),
        base_ids.len() as f64 / dt_base
    );
    println!(
        "  Cicli M=2      : {} ({:.2} tok/ciclo | Acc@1 = {:.1}%)",
        cycles,
        n_gen as f64 / cycles as f64,
        100.0 * acc_d1 as f64 / cycles as f64
    );
    println!(
        "  Avg draft      : {:.3} ms | Avg verify M=2 : {:.3} ms | Avg post : {:.3} ms",
        t_draft_tot / cycles as f64,
        t_ver_tot / cycles as f64,
        t_post_tot / cycles as f64
    );
    println!(
        "  Greedy match   : {}/{} ({:.2}%) | first_mismatch = {:?}",
        matches,
        cmp_len,
        100.0 * matches as f64 / cmp_len as f64,
        first_mismatch
    );
    if let Some(swap) = read_vmswap_kb() {
        println!("  {}", swap);
    }
    if matches != cmp_len {
        let btxt = tok.decode_tokens(&base_ids[..cmp_len.min(120)]);
        let mtxt = tok.decode_tokens(&out_ids[..cmp_len.min(120)]);
        println!("--- BASE ---\n{}", btxt);
        println!("--- MTP  ---\n{}", mtxt);
        return Err("GREEDY INVARIANCE MISMATCH!".into());
    }
    Ok(())
}
