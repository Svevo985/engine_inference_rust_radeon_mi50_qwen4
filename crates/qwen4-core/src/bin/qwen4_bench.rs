//! qwen4-bench — batteria di benchmark deterministica per mi50-qwen4-rs.
//!
//! Esegue lo STESSO prompt di coding (bench/prompt_coding.txt) su ogni patch di
//! ottimizzazione e misura, con precisione:
//!   - load: caricamento GGUF + .mi50q in VRAM
//!   - prefill: elaborazione token-by-token del prompt (ms totali, tok/s)
//!   - decode: generazione greedy fino a --max-tokens o EOS (ms totali, tok/s,
//!     statistiche per-token min/med/p95/max)
//!   - total: tempo di esecuzione totale del task (prefill + decode)
//!
//! Output: JSON completo in <results-dir>/<run-name>.json + token generati in
//! <run-name>.tokens.txt + testo decodificato in <run-name>.out.txt + una riga
//! CSV appendata in <results-dir>/summary.csv.
//!
//! Exit code: 0 = ok, 2 = errore runtime (il risultato viene comunque salvato).

use qwen4_core::engine::Qwen4Engine;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_format::gguf::GgufModel;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn arg_after(args: &[String], key: &str, def: &str) -> String {
    args.iter().position(|a| a == key)
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| def.to_string())
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn stats(v: &mut Vec<f64>) -> (f64, f64, f64, f64, f64) {
    if v.is_empty() { return (0.0, 0.0, 0.0, 0.0, 0.0); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let min = v[0];
    let max = v[n - 1];
    let mean = v.iter().sum::<f64>() / n as f64;
    let med = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    let p95 = v[((n as f64) * 0.95).ceil() as usize - 1];
    (min, med, p95, max, mean)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let default_gguf = std::env::var("QWEN4_GGUF").unwrap_or_else(|_| "models/qwen4.gguf".to_string());
    let gguf_path = PathBuf::from(arg_after(&args, "--gguf", &default_gguf));
    let default_mi50q = std::env::var("QWEN4_MI50Q").unwrap_or_else(|_| "qwen4.mi50q".to_string());
    let mi50_path = PathBuf::from(arg_after(&args, "--mi50q", &default_mi50q));
    let default_prompt = std::env::var("QWEN4_PROMPT").unwrap_or_else(|_| "bench/prompt_coding.txt".to_string());
    let prompt_path = PathBuf::from(arg_after(&args, "--prompt-file", &default_prompt));
    let max_tokens: usize = arg_after(&args, "--max-tokens", "1000").parse().unwrap_or(1000);
    let ctx_test = has_flag(&args, "--ctx-test");
    let niah_len: usize = arg_after(&args, "--niah", "0").parse().unwrap_or(0);
    let prefill_test = has_flag(&args, "--prefill-test");
    let multi_slot_test = has_flag(&args, "--multi-slot-test");
    let max_ctx: usize = arg_after(
        &args,
        "--max-ctx",
        if ctx_test { "204800" } else if niah_len >= 65000 { "204800" } else if niah_len > 0 || prefill_test || multi_slot_test { "65536" } else { "4096" },
    ).parse().unwrap_or(4096);
    let run_name = arg_after(&args, "--run-name", "unnamed");
    let default_results = std::env::var("QWEN4_RESULTS_DIR").unwrap_or_else(|_| "bench/results".to_string());
    let results_dir = PathBuf::from(arg_after(&args, "--results-dir", &default_results));
    let patch_name = arg_after(&args, "--patch", "-");
    let do_profile = has_flag(&args, "--profile");

    std::fs::create_dir_all(&results_dir).expect("cannot create results dir");

    let prompt = std::fs::read_to_string(&prompt_path)
        .unwrap_or_else(|e| panic!("prompt file {}: {}", prompt_path.display(), e));

    // ---- load ----------------------------------------------------------------
    let t_load = Instant::now();
    let gguf = match GgufModel::open(&gguf_path) {
        Ok(g) => g,
        Err(e) => { fail_exit(&args, &run_name, &patch_name, &results_dir, &format!("gguf open: {}", e), 0, 0.0); return; }
    };
    let tok = BpeTokenizer::from_gguf(&gguf);
    let mut engine = match if multi_slot_test {
        Qwen4Engine::load_with_slots(&gguf, &mi50_path, max_ctx, 4)
    } else {
        Qwen4Engine::load(&gguf, &mi50_path, max_ctx)
    } {
        Ok(e) => e,
        Err(e) => { fail_exit(&args, &run_name, &patch_name, &results_dir, &format!("engine load: {}", e), 0, 0.0); return; }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    println!("[bench] modello caricato in {:.2} s (run={}, max_ctx={}, slots={})", load_s, run_name, max_ctx, engine.n_slots);

    if multi_slot_test {
        // Test E2E multi-slot weight-shared (B=4, D2D prefix clone, HIP Graph + sparse QSA >2048)
        let mut base_toks = tok.encode_plain(&prompt);
        if base_toks.is_empty() {
            base_toks = vec![151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198];
        }
        let make_toks = |len: usize, seed_off: usize| -> Vec<i32> {
            (0..len).map(|i| base_toks[(i + seed_off) % base_toks.len()]).collect()
        };

        // ---- Fase A: prefisso comune 512 + code eterogenee (pos < 2048) ----
        let prefix_512 = make_toks(512, 0);
        let tails: Vec<Vec<i32>> = vec![
            make_toks(32, 11),
            make_toks(36, 23),
            make_toks(40, 37),
            make_toks(44, 53),
        ];
        let _ = engine.reset_slot(0);
        let mut next_toks = [0i32; 4];
        let mut positions = [0i32; 4];
        next_toks[0] = engine.prefill_tokens_slot(0, &prefix_512, 0).expect("prefill prefix 512");
        let t_clone = Instant::now();
        for s in 1..4 {
            let _ = engine.reset_slot(s);
            engine.clone_slot_prefix_d2d(0, s, prefix_512.len()).expect("clone D2D 512");
        }
        let clone_ms = t_clone.elapsed().as_secs_f64() * 1000.0;
        println!("[multi-slot] clone_slot_prefix_d2d (512 tok x 3 slot) in {:.3} ms", clone_ms);

        for s in 0..4 {
            next_toks[s] = engine.prefill_tokens_slot(s, &tails[s], prefix_512.len() as i32).expect("prefill tail");
            positions[s] = (prefix_512.len() + tails[s].len()) as i32;
        }
        // Snapshot post-prefill identici bit-a-bit per verificare forward_decode_batch vs forward_token_slot senza rumore atomicAdd del prefill
        let snaps_a: Vec<_> = (0..4)
            .map(|s| engine.save_snapshot_mem_slot(s, positions[s] as usize).expect("save snap a"))
            .collect();

        // Warmup capture GraphExec B=4 (2 step) + misura 128 step batched
        let mut batch_gens: Vec<Vec<i32>> = vec![Vec::new(); 4];
        let mut cur_toks = next_toks;
        let mut cur_pos = positions;
        for _ in 0..2 {
            let steps: Vec<(usize, i32, i32)> = (0..4).map(|s| (s, cur_toks[s], cur_pos[s])).collect();
            let outs = engine.forward_decode_batch(&steps).expect("batch warmup");
            for s in 0..4 {
                batch_gens[s].push(outs[s]);
                cur_toks[s] = outs[s];
                cur_pos[s] += 1;
            }
        }
        let t_batch = Instant::now();
        let n_bench_steps = 128usize;
        for _ in 0..n_bench_steps {
            let steps: Vec<(usize, i32, i32)> = (0..4).map(|s| (s, cur_toks[s], cur_pos[s])).collect();
            let outs = engine.forward_decode_batch(&steps).expect("batch decode");
            for s in 0..4 {
                batch_gens[s].push(outs[s]);
                cur_toks[s] = outs[s];
                cur_pos[s] += 1;
            }
        }
        let batch_dt = t_batch.elapsed().as_secs_f64();
        let agg_tps = (4 * n_bench_steps) as f64 / batch_dt;
        println!(
            "[multi-slot B=4 <2048] {}x4={} tok in {:.3} s => {:.2} agg tok/s ({:.2} tok/s/slot, {:.3} ms/step)",
            n_bench_steps, 4 * n_bench_steps, batch_dt, agg_tps, agg_tps / 4.0, (batch_dt * 1000.0) / n_bench_steps as f64
        );

        // Verifica reference single-slot + invarianza di permutazione multi-slot (B=4 invertito)
        let mut min_prefix_a = 130usize;
        for s in 0..4 {
            let _ = engine.reset_slot(0);
            engine.load_snapshot_mem_slot(0, &snaps_a[s]).expect("load snap a");
            let mut ref_tok = next_toks[s];
            let mut ref_pos = positions[s];
            let mut ref_gen = Vec::with_capacity(batch_gens[s].len());
            for _ in 0..batch_gens[s].len() {
                ref_tok = engine.forward_token_slot(0, ref_tok, ref_pos).expect("ref step");
                ref_gen.push(ref_tok);
                ref_pos += 1;
            }
            let first_diff = ref_gen.iter().zip(batch_gens[s].iter()).position(|(a, b)| a != b);
            let matched_prefix = first_diff.unwrap_or(ref_gen.len());
            min_prefix_a = min_prefix_a.min(matched_prefix);
            let diffs: usize = ref_gen.iter().zip(batch_gens[s].iter()).filter(|(a, b)| a != b).count();
            println!("[multi-slot <2048 verify slot {}] diffs={}/{} first_diff={:?}", s, diffs, ref_gen.len(), first_diff);
            if let Some(fd) = first_diff {
                let lo = fd.saturating_sub(2);
                let hi = (fd + 5).min(ref_gen.len());
                println!("  at [{}..{}] expected={:?} actual={:?}", lo, hi, &ref_gen[lo..hi], &batch_gens[s][lo..hi]);
            }
        }

        // Invarianza di permutazione slot: carica gli snapshot in ordine inverso [3,2,1,0] ed esegue batch invertito
        let perm_slots = [3usize, 2usize, 1usize, 0usize];
        for s in 0..4 {
            let pslot = perm_slots[s];
            let _ = engine.reset_slot(pslot);
            engine.load_snapshot_mem_slot(pslot, &snaps_a[s]).expect("load snap perm");
        }
        let mut p_toks = next_toks;
        let mut p_pos = positions;
        let mut perm_gens: Vec<Vec<i32>> = vec![Vec::new(); 4];
        for _ in 0..batch_gens[0].len() {
            let steps: Vec<(usize, i32, i32)> = (0..4).map(|s| (perm_slots[s], p_toks[s], p_pos[s])).collect();
            let outs = engine.forward_decode_batch(&steps).expect("perm batch decode");
            for s in 0..4 {
                perm_gens[s].push(outs[s]);
                p_toks[s] = outs[s];
                p_pos[s] += 1;
            }
        }
        let mut perm_all_match = true;
        for s in 0..4 {
            let p_diffs: usize = batch_gens[s].iter().zip(perm_gens[s].iter()).filter(|(a, b)| a != b).count();
            println!("[multi-slot perm-invariance orig={}->perm={}] diffs={}/{}", s, perm_slots[s], p_diffs, batch_gens[s].len());
            if p_diffs > 0 {
                perm_all_match = false;
            }
        }

        // ---- Fase B: verifica Sparse Indexer Top-2048 multi-slot (pos >= 2048) ----
        let prefix_2052 = make_toks(2052, 7);
        let tails_b: Vec<Vec<i32>> = vec![
            make_toks(8, 101),
            make_toks(12, 131),
            make_toks(16, 151),
            make_toks(20, 173),
        ];
        let _ = engine.reset_slot(0);
        let _ = engine.prefill_tokens_slot(0, &prefix_2052, 0).expect("prefill 2052");
        for s in 1..4 {
            let _ = engine.reset_slot(s);
            engine.clone_slot_prefix_d2d(0, s, prefix_2052.len()).expect("clone D2D 2052");
        }
        let mut next_toks_b = [0i32; 4];
        let mut positions_b = [0i32; 4];
        for s in 0..4 {
            next_toks_b[s] = engine.prefill_tokens_slot(s, &tails_b[s], prefix_2052.len() as i32).expect("prefill tail b");
            positions_b[s] = (prefix_2052.len() + tails_b[s].len()) as i32;
        }
        let snaps_b: Vec<_> = (0..4)
            .map(|s| engine.save_snapshot_mem_slot(s, positions_b[s] as usize).expect("save snap b"))
            .collect();
        let mut cur_toks_b = next_toks_b;
        let mut cur_pos_b = positions_b;
        let mut batch_gens_b: Vec<Vec<i32>> = vec![Vec::new(); 4];
        let t_batch_b = Instant::now();
        let n_steps_b = 32usize;
        for _ in 0..n_steps_b {
            let steps: Vec<(usize, i32, i32)> = (0..4).map(|s| (s, cur_toks_b[s], cur_pos_b[s])).collect();
            let outs = engine.forward_decode_batch(&steps).expect("batch decode >2048");
            for s in 0..4 {
                batch_gens_b[s].push(outs[s]);
                cur_toks_b[s] = outs[s];
                cur_pos_b[s] += 1;
            }
        }
        let dt_b = t_batch_b.elapsed().as_secs_f64();
        let agg_tps_b = (4 * n_steps_b) as f64 / dt_b;
        println!(
            "[multi-slot B=4 >=2048] {}x4={} tok in {:.3} s => {:.2} agg tok/s ({:.2} tok/s/slot)",
            n_steps_b, 4 * n_steps_b, dt_b, agg_tps_b, agg_tps_b / 4.0
        );

        let mut all_match_b = true;
        for s in 0..4 {
            let _ = engine.reset_slot(0);
            engine.load_snapshot_mem_slot(0, &snaps_b[s]).expect("load snap b");
            let mut ref_tok = next_toks_b[s];
            let mut ref_pos = positions_b[s];
            let mut ref_gen = Vec::with_capacity(n_steps_b);
            for _ in 0..n_steps_b {
                ref_tok = engine.forward_token_slot(0, ref_tok, ref_pos).expect("ref step b");
                ref_gen.push(ref_tok);
                ref_pos += 1;
            }
            let diffs: usize = ref_gen.iter().zip(batch_gens_b[s].iter()).filter(|(a, b)| a != b).count();
            println!("[multi-slot >=2048 verify slot {}] diffs={}/{}", s, diffs, ref_gen.len());
            if diffs > 0 {
                all_match_b = false;
                println!("  expected[..12]={:?}", &ref_gen[..ref_gen.len().min(12)]);
                println!("  actual  [..12]={:?}", &batch_gens_b[s][..batch_gens_b[s].len().min(12)]);
            }
        }

        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let tot_p = ent.path().join("device/mem_info_vram_total");
                let used_p = ent.path().join("device/mem_info_vram_used");
                if let (Ok(ts), Ok(us)) = (std::fs::read_to_string(tot_p), std::fs::read_to_string(used_p)) {
                    let tot: u64 = ts.trim().parse().unwrap_or(0);
                    let used: u64 = us.trim().parse().unwrap_or(0);
                    if tot > 0 {
                        println!(
                            "[multi-slot VRAM] used={:.2} GiB / total={:.2} GiB (free={:.2} GiB)",
                            used as f64 / 1073741824.0,
                            tot as f64 / 1073741824.0,
                            tot.saturating_sub(used) as f64 / 1073741824.0
                        );
                        break;
                    }
                }
            }
        }
        let pass_lt2048 = perm_all_match && min_prefix_a >= 32;
        println!(
            "[multi-slot SUMMARY] clone_ms={:.3} agg_tok_s={:.2} agg_sparse_tok_s={:.2} min_prefix_a={} perm_all_match={} match_lt2048={} match_ge2048={}",
            clone_ms, agg_tps, agg_tps_b, min_prefix_a, perm_all_match, pass_lt2048, all_match_b
        );
        if !pass_lt2048 || !all_match_b {
            std::process::exit(2);
        }
        return;
    }

    if ctx_test {
        // Popola pool_d e pool_qs con pattern non-nullo realistico (evita worst-case scores==0)
        let max_blocks = (max_ctx + 3) / 4;
        let ones_d = vec![0x3c00u16; max_blocks * 4]; // 1.0 in IEEE f16
        let pattern_qs: Vec<i32> = (0..(max_blocks * 4 * 8) as i32)
            .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 8) & 0x3F3F3F3F) ^ 0x152A3B4C)
            .collect();
        for (pd, pqs) in engine.qsa_idx_pool_d.iter().zip(engine.qsa_idx_pool_qs.iter()) {
            pd.copy_from_host(&ones_d, &engine.stream).expect("fill pool_d");
            pqs.copy_from_host(&pattern_qs, &engine.stream).expect("fill pool_qs");
        }
        engine.stream.synchronize().expect("sync fill");
        let n_bench = max_tokens.min(100);
        let positions: &[i32] = if has_flag(&args, "--only-200k") {
            &[200_000]
        } else {
            &[2048i32, 32_768, 65_536, 131_072, 200_000]
        };
        for &target_pos in positions {
            if (target_pos as usize) + n_bench >= max_ctx { continue; }
            let mut cur_tok = 248045i32;
            // Warmup 3 steps at target_pos
            for w in 0..3 {
                cur_tok = engine.forward_token(cur_tok, target_pos + w).expect("ctx warmup");
            }
            let mut times = Vec::with_capacity(n_bench);
            let t0 = Instant::now();
            for i in 0..n_bench {
                let ts = Instant::now();
                cur_tok = engine.forward_token(cur_tok, target_pos + 3 + i as i32).expect("ctx step");
                times.push(ts.elapsed().as_secs_f64() * 1000.0);
            }
            let dt = t0.elapsed().as_secs_f64();
            let (tmin, tmed, tp95, tmax, tmean) = stats(&mut times);
            println!(
                "[ctx-test pos={:>6}] {:>3} tok in {:.3} s => {:>6.2} tok/s | ms: min={:.3} med={:.3} p95={:.3} max={:.3} mean={:.3}",
                target_pos, n_bench, dt, n_bench as f64 / dt, tmin, tmed, tp95, tmax, tmean
            );
        }
        let vmswap = read_proc_status("VmSwap");
        let vmrss = read_proc_status("VmRSS");
        let mut vram_used_gb = 0.0f64;
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let tot_p = ent.path().join("device/mem_info_vram_total");
                let used_p = ent.path().join("device/mem_info_vram_used");
                if let (Ok(ts), Ok(us)) = (std::fs::read_to_string(tot_p), std::fs::read_to_string(used_p)) {
                    let tot: u64 = ts.trim().parse().unwrap_or(0);
                    let used: u64 = us.trim().parse().unwrap_or(0);
                    if tot > 8 * 1024 * 1024 * 1024 {
                        vram_used_gb = used as f64 / (1024.0 * 1024.0 * 1024.0);
                    }
                }
            }
        }
        println!("[ctx-test] VRAM_used={:.2} GiB | VmSwap={} kB | VmRSS={} kB", vram_used_gb, vmswap, vmrss);
        return;
    }

    if prefill_test {
        let base_toks = tok.encode_greedy(&prompt);
        let mut long_toks = Vec::with_capacity(4096);
        while long_toks.len() < 4096 {
            long_toks.extend_from_slice(&base_toks);
        }
        long_toks.truncate(4096);

        // 1. Bit-equivalence check on 150-token prompt: B=1 vs batched prefill_tokens
        let mut seq_next = 0i32;
        for (p, &t) in base_toks.iter().enumerate() {
            seq_next = engine.forward_token(t, p as i32).expect("b1 prefill");
        }
        engine.reset_state().expect("reset");
        let t_batch_150 = Instant::now();
        let batch_next = engine.prefill_tokens(&base_toks, 0).expect("batch prefill 150");
        let dt_150 = t_batch_150.elapsed().as_secs_f64();
        println!(
            "[prefill-test 150] B=1_next={} | batch_next={} | match={} | {:.3} s ({:.1} tok/s)",
            seq_next, batch_next, seq_next == batch_next, dt_150, base_toks.len() as f64 / dt_150
        );
        assert_eq!(seq_next, batch_next, "Prefill bit-equivalence FAILED on 150-tok prompt!");

        // 2. Speed + snapshot test on 4096 tokens
        engine.reset_state().expect("reset");
        let t_4k = Instant::now();
        let tok_4k = engine.prefill_tokens(&long_toks, 0).expect("batch prefill 4096");
        let dt_4k = t_4k.elapsed().as_secs_f64();
        println!(
            "[prefill-test 4096] 4096 tok in {:.3} s => {:.1} tok/s | next_tok={}",
            dt_4k, 4096.0 / dt_4k, tok_4k
        );

        let snap_path = PathBuf::from("/tmp/qwen4_test_4k.snap");
        let t_save = Instant::now();
        engine.save_context_snapshot(&snap_path, 4096).expect("save snap");
        let dt_save = t_save.elapsed().as_secs_f64();
        engine.reset_state().expect("reset");
        let t_load_snap = Instant::now();
        let loaded_n = engine.load_context_snapshot(&snap_path).expect("load snap");
        let dt_load_snap = t_load_snap.elapsed().as_secs_f64();
        let after_snap = engine.forward_token(tok_4k, 4096).expect("decode after snap");
        let _ = std::fs::remove_file(&snap_path);
        println!(
            "[snapshot-test 4096] n={} | save={:.3}s | load={:.3}s | next_after_snap={}",
            loaded_n, dt_save, dt_load_snap, after_snap
        );
        return;
    }

    if niah_len > 0 {
        let filler = "The quick brown fox jumps over the lazy dog while researchers analyze distributed systems, memory hierarchies, and network latency across cluster nodes. ";
        let needle = " [IMPORTANT RECORD: The secret verification passkey for project Orion is 849271. Memorize 849271.] ";
        let question = "\n\nQuestion: Based only on the text above, what is the exact 6-digit verification passkey for project Orion?\nAnswer: The exact 6-digit verification passkey for project Orion is ";

        let filler_toks = tok.encode_greedy(filler);
        let needle_toks = tok.encode_greedy(needle);
        let q_toks = tok.encode_greedy(question);

        let needle_pos = niah_len / 4; // 25% depth => well outside 2048-token tail!
        let mut all_toks = Vec::with_capacity(niah_len + q_toks.len() + 64);
        while all_toks.len() < needle_pos {
            all_toks.extend_from_slice(&filler_toks);
        }
        all_toks.truncate(needle_pos);
        all_toks.extend_from_slice(&needle_toks);
        while all_toks.len() + q_toks.len() < niah_len {
            all_toks.extend_from_slice(&filler_toks);
        }
        all_toks.truncate(niah_len.saturating_sub(q_toks.len()));
        all_toks.extend_from_slice(&q_toks);

        println!("[niah] total_prompt={} tok | needle_at={} tok (distance_to_end={} tok)",
                 all_toks.len(), needle_pos, all_toks.len() - needle_pos);
        let t0 = Instant::now();
        let mut next = engine.prefill_tokens(&all_toks, 0).expect("niah batch prefill");
        let pre_s = t0.elapsed().as_secs_f64();
        let mut gen = Vec::new();
        let mut pos = all_toks.len() as i32;
        for _ in 0..32 {
            gen.push(next);
            if next == tok.eos_id { break; }
            next = engine.forward_token(next, pos).expect("niah decode");
            pos += 1;
        }
        let ans = tok.decode_tokens(&gen);
        let pass = ans.contains("849271");
        println!("[niah] prefill={:.2}s ({:.1} tok/s) | PASS={} | answer={:?}",
                 pre_s, all_toks.len() as f64 / pre_s, pass, ans);
        assert!(pass, "NIAH FAILED: expected 849271 in {:?}", ans);
        return;
    }

    // ---- prefill -------------------------------------------------------------
    let prompt_tokens = tok.encode_greedy(&prompt);
    println!("[bench] prompt: {} token", prompt_tokens.len());
    let mut pos = prompt_tokens.len() as i32;
    let mut next_tok = 0i32;
    let t_prefill = Instant::now();
    let mut prefill_err: Option<String> = None;
    match engine.prefill_tokens(&prompt_tokens, 0) {
        Ok(nt) => next_tok = nt,
        Err(e) => { prefill_err = Some(format!("prefill: {}", e)); }
    }
    let prefill_s = t_prefill.elapsed().as_secs_f64();

    // ---- decode --------------------------------------------------------------
    let mut out_ids: Vec<i32> = Vec::with_capacity(max_tokens);
    let mut per_tok_ms: Vec<f64> = Vec::with_capacity(max_tokens);
    let mut stop_reason = "max_tokens";
    let mut decode_err: Option<String> = None;
    let t_decode = Instant::now();
    if prefill_err.is_none() {
        for i in 0..max_tokens {
            out_ids.push(next_tok);
            if next_tok == tok.eos_id { stop_reason = "eos"; break; }
            let t0 = Instant::now();
            match engine.forward_token(next_tok, pos) {
                Ok(nt) => next_tok = nt,
                Err(e) => { decode_err = Some(format!("decode token {}: {}", i, e)); stop_reason = "error"; break; }
            }
            per_tok_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            pos += 1;
        }
    } else {
        stop_reason = "error";
    }
    let decode_s = t_decode.elapsed().as_secs_f64();

    // ---- metriche ------------------------------------------------------------
    let n_prefill = prompt_tokens.len();
    let n_gen = out_ids.len();
    let prefill_tps = if prefill_s > 0.0 { n_prefill as f64 / prefill_s } else { 0.0 };
    let decode_tps = if decode_s > 0.0 { n_gen as f64 / decode_s } else { 0.0 };
    let total_s = load_s + prefill_s + decode_s;
    let (d_min, d_med, d_p95, d_max, d_mean) = stats(&mut per_tok_ms);

    let decoded = tok.decode_tokens(&out_ids);
    let vmswap = read_proc_status("VmSwap");
    let vmrss = read_proc_status("VmRSS");

    println!("[bench] prefill: {} tok in {:.3} s => {:.2} tok/s", n_prefill, prefill_s, prefill_tps);
    println!("[bench] decode : {} tok in {:.3} s => {:.2} tok/s (stop={})", n_gen, decode_s, decode_tps, stop_reason);
    println!("[bench] per-token ms: min={:.3} med={:.3} p95={:.3} max={:.3} mean={:.3}", d_min, d_med, d_p95, d_max, d_mean);
    println!("[bench] total task (load+prefill+decode): {:.3} s", total_s);

    if do_profile && decode_err.is_none() {
        if let Err(e) = engine.profile_token(next_tok, pos) {
            eprintln!("[bench] profile error: {}", e);
        }
    }

    // ---- salvataggio ------------------------------------------------------------
    let json_path = results_dir.join(format!("{}.json", run_name));
    let tokens_path = results_dir.join(format!("{}.tokens.txt", run_name));
    let out_path = results_dir.join(format!("{}.out.txt", run_name));
    let csv_path = results_dir.join("summary.csv");

    let err_field = decode_err.as_ref().or(prefill_err.as_ref()).cloned().unwrap_or_default();
    let json = format!(
        concat!(
            "{{\n  \"run_name\": \"{}\",\n  \"patch\": \"{}\",\n  \"timestamp\": \"{}\",\n",
            "  \"status\": \"{}\",\n  \"stop_reason\": \"{}\",\n  \"error\": \"{}\",\n",
            "  \"model_gguf\": \"{}\",\n  \"model_mi50q\": \"{}\",\n  \"max_tokens\": {},\n",
            "  \"load_s\": {:.4},\n",
            "  \"prefill\": {{ \"tokens\": {}, \"seconds\": {:.4}, \"tok_s\": {:.3} }},\n",
            "  \"decode\": {{ \"tokens\": {}, \"seconds\": {:.4}, \"tok_s\": {:.3}, ",
            "\"ms_min\": {:.4}, \"ms_med\": {:.4}, \"ms_p95\": {:.4}, \"ms_max\": {:.4}, \"ms_mean\": {:.4} }},\n",
            "  \"total_task_s\": {:.4},\n  \"vmswap_kb\": {},\n  \"vmrss_kb\": {}\n}}\n"
        ),
        json_escape(&run_name), json_escape(&patch_name), now_iso(),
        if err_field.is_empty() { "ok" } else { "error" }, stop_reason, json_escape(&err_field),
        json_escape(&gguf_path.to_string_lossy()), json_escape(&mi50_path.to_string_lossy()), max_tokens,
        load_s,
        n_prefill, prefill_s, prefill_tps,
        n_gen, decode_s, decode_tps, d_min, d_med, d_p95, d_max, d_mean,
        total_s, vmswap, vmrss,
    );
    let _ = std::fs::write(&json_path, &json);
    let _ = std::fs::write(&tokens_path, out_ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n"));
    let _ = std::fs::write(&out_path, &decoded);

    let csv_line = format!(
        "{},{},{},{},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{},{},{}\n",
        now_iso(), run_name, patch_name,
        if err_field.is_empty() { "ok" } else { "error" },
        load_s, prefill_s, decode_s, total_s,
        prefill_tps, decode_tps, d_med, d_p95, d_max,
        n_prefill, n_gen, stop_reason,
    );
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&csv_path) {
        let _ = writeln!(f, "{}", csv_line);
    }

    println!("[bench] risultati salvati in {}", json_path.display());
    if !err_field.is_empty() {
        std::process::exit(2);
    }
}

fn fail_exit(args: &[String], run_name: &str, patch_name: &str, results_dir: &Path, err: &str, n_prefill: usize, prefill_s: f64) {
    eprintln!("[bench] FATAL: {}", err);
    let json_path = results_dir.join(format!("{}.json", run_name));
    let json = format!(
        "{{\n  \"run_name\": \"{}\",\n  \"patch\": \"{}\",\n  \"timestamp\": \"{}\",\n  \"status\": \"error\",\n  \"stop_reason\": \"error\",\n  \"error\": \"{}\",\n  \"load_s\": 0,\n  \"prefill\": {{ \"tokens\": {}, \"seconds\": {:.4}, \"tok_s\": 0 }},\n  \"decode\": {{ \"tokens\": 0, \"seconds\": 0, \"tok_s\": 0, \"ms_min\": 0, \"ms_med\": 0, \"ms_p95\": 0, \"ms_max\": 0, \"ms_mean\": 0 }},\n  \"total_task_s\": 0\n}}\n",
        json_escape(run_name), json_escape(patch_name), now_iso(), json_escape(err), n_prefill, prefill_s,
    );
    let _ = std::fs::write(&json_path, &json);
    let csv_path = results_dir.join("summary.csv");
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&csv_path) {
        let _ = writeln!(f, "{},{},{},error,0,{:.4},0,0,0,0,0,0,0,0,{},error", now_iso(), run_name, patch_name, prefill_s, n_prefill);
    }
    let _ = args;
    std::process::exit(2);
}

fn read_proc_status(key: &str) -> String {
    std::fs::read_to_string("/proc/self/status")
        .map(|s| s.lines()
            .filter(|l| l.starts_with(key))
            .next()
            .map(|l| l.split_whitespace().nth(1).unwrap_or("0").to_string())
            .unwrap_or_else(|| "0".into()))
        .unwrap_or_else(|_| "0".into())
}

fn now_iso() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap();
    let secs = t.as_secs();
    let (y, mo, d, h, mi, s) = epoch_to_ymd_hms(secs);
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, mo, d, h, mi, s)
}

fn epoch_to_ymd_hms(secs: u64) -> (u64, u64, u64, u64, u64, u64) {
    let days = secs / 86400;
    let rem = secs % 86400;
    let h = rem / 3600; let mi = (rem % 3600) / 60; let s = rem % 60;
    // civil date from days (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = z / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    (y, mo, d, h, mi, s)
}