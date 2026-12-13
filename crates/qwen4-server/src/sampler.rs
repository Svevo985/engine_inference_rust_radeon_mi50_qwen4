use qwen4_core::engine::{GpuSampleStatus, Qwen4Engine};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const THINK_CLOSE_ID: i32 = 248_069;

pub struct Rng(pub u64);

impl Rng {
    pub fn new() -> Self {
        let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
        Self(ns ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn from_seed(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[derive(Clone, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub thinking_budget: Option<usize>,
    pub inside_thinking: bool,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.02,
            repeat_penalty: 1.05,
            repeat_last_n: 128,
            presence_penalty: 0.4,
            frequency_penalty: 0.0,
            thinking_budget: None,
            inside_thinking: false,
        }
    }
}

#[derive(Default)]
pub struct LoopGuard {
    pub recovery_attempts: usize,
    pub consecutive_loop_steps: usize,
    banned: Vec<(i32, usize)>,
}

impl LoopGuard {
    pub fn tick_ttl(&mut self) {
        self.banned.retain_mut(|(_, ttl)| {
            *ttl = ttl.saturating_sub(1);
            *ttl > 0
        });
    }

    pub fn add_ban(&mut self, tok: i32, ttl: usize) {
        if let Some((_, cur)) = self.banned.iter_mut().find(|(t, _)| *t == tok) {
            *cur = (*cur).max(ttl);
        } else {
            self.banned.push((tok, ttl));
        }
    }
}

/// Detects trailing periodic token repetition `(period, predicted_cycle_tok)`.
pub fn detect_periodic_loop(history: &[i32]) -> Option<(usize, i32)> {
    let n = history.len();
    if n < 16 {
        return None;
    }
    let last = history[n - 1];

    // Check period 1 (>= 16 identical tokens)
    let mut same1 = 1usize;
    while same1 < n && history[n - 1 - same1] == last {
        same1 += 1;
    }
    if same1 >= 16 {
        return Some((1, last));
    }

    // Check short periods 2..=12 (require >= 36 repeating tail tokens and >= 4 repetitions)
    let max_p = (n / 3).min(192);
    for p in 2..=max_p {
        if history[n - 1 - p] != last {
            continue;
        }
        let mut matched = 1usize;
        while matched + p < n && history[n - 1 - matched] == history[n - 1 - p - matched] {
            matched += 1;
        }
        let tail_len = matched + p;
        let req_tokens = if p <= 12 { (p * 4).max(36) } else { (p * 3).max(60) };
        if tail_len >= req_tokens {
            return Some((p, history[n - p]));
        }
    }
    None
}

pub struct SampleOutcome {
    pub token: i32,
    pub aborted_loop: Option<(usize, usize)>,
    pub escaped_loop: Option<usize>,
}

struct PreparedSampling {
    temp: f32,
    rep_pen: f32,
    pres_pen: f32,
    think_bias: f32,
    escaped_loop: Option<usize>,
    need_logits: bool,
}

/// Rileva loop periodici, calcola bias di chiusura thinking e stabilisce se servono i logits.
fn prepare_sampling_step(
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
) -> Result<PreparedSampling, SampleOutcome> {
    let mut escaped_loop = None;
    let mut temp = cfg.temperature;
    let mut rep_pen = cfg.repeat_penalty;
    let mut pres_pen = cfg.presence_penalty;

    if let Some((period, cycle_tok)) = detect_periodic_loop(history) {
        guard.consecutive_loop_steps += 1;
        guard.recovery_attempts += 1;
        if guard.consecutive_loop_steps >= 20 || guard.recovery_attempts >= 6 {
            return Err(SampleOutcome {
                token: greedy_tok,
                aborted_loop: Some((period, history.len())),
                escaped_loop: None,
            });
        }
        guard.add_ban(cycle_tok, 16);
        temp = temp.max(0.95);
        rep_pen = rep_pen.max(1.25);
        pres_pen = pres_pen.max(1.2);
        escaped_loop = Some(period);
    } else {
        guard.consecutive_loop_steps = 0;
    }

    // Bias progressivo verso </think> oltre il thinking budget per evitare troncamenti senza risposta
    let mut think_bias = 0.0f32;
    if cfg.inside_thinking {
        if let Some(budget) = cfg.thinking_budget {
            if think_steps >= budget {
                let over = (think_steps - budget) as f32;
                think_bias = (4.0 + over * 0.35).min(18.0);
            }
        }
        if escaped_loop.is_some() && think_steps >= 128 {
            think_bias = think_bias.max(10.0);
        }
    }

    let need_logits = temp > 0.0
        || rep_pen > 1.0
        || pres_pen > 0.0
        || cfg.frequency_penalty > 0.0
        || think_bias > 0.0
        || !guard.banned.is_empty();

    Ok(PreparedSampling {
        temp,
        rep_pen,
        pres_pen,
        think_bias,
        escaped_loop,
        need_logits,
    })
}

/// Raccoglie le triple `[tok, count, in_repeat_window]` sui soli token recenti della storia.
fn collect_penalty_triples(cfg: &SamplingConfig, history: &[i32]) -> Vec<[i32; 3]> {
    if history.is_empty() {
        return Vec::new();
    }
    let win_start = history.len().saturating_sub(cfg.repeat_last_n.max(256));
    let rep_start = history.len().saturating_sub(cfg.repeat_last_n);
    let mut counts: HashMap<i32, (u32, bool)> = HashMap::with_capacity(256);
    for (idx, &t) in history[win_start..].iter().enumerate() {
        let in_rep = win_start + idx >= rep_start;
        let e = counts.entry(t).or_insert((0, false));
        e.0 += 1;
        e.1 |= in_rep;
    }
    counts
        .into_iter()
        .map(|(tok, (cnt, in_rep))| [tok, cnt as i32, if in_rep { 1 } else { 0 }])
        .collect()
}

/// Completa top_k, softmax, min_p, top_p e sampling probabilistico sul set ristretto di candidati (già scalati 1/T).
fn select_token_from_candidates(cands: &mut Vec<(i32, f32)>, cfg: &SamplingConfig, rng: &mut Rng) -> i32 {
    let k = if cfg.top_k > 0 && cfg.top_k < cands.len() {
        cfg.top_k
    } else {
        64.min(cands.len())
    };
    if k < cands.len() {
        cands.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = cands[0].1;
    let mut probs: Vec<f32> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f32;
    for &(_, v) in cands.iter() {
        let p = (v - max_l).exp();
        probs.push(p);
        sum += p;
    }
    let inv_s = 1.0f32 / sum.max(1e-12);
    for p in &mut probs {
        *p *= inv_s;
    }

    // Filtro min_p (mantiene sempre almeno il candidato 0)
    let mut cut = probs.len();
    if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        let thresh = probs[0] * cfg.min_p;
        for i in 1..cut {
            if probs[i] < thresh {
                cut = i;
                break;
            }
        }
    }

    // Filtro top_p nucleus
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let sub_sum: f32 = probs[..cut].iter().sum();
        let target = cfg.top_p * sub_sum;
        let mut cum = 0.0f32;
        for (i, &p) in probs[..cut].iter().enumerate() {
            cum += p;
            if cum >= target {
                cut = i + 1;
                break;
            }
        }
    }

    let sub_sum: f32 = probs[..cut].iter().sum();
    let r = rng.next_f32() * sub_sum;
    let mut acc = 0.0f32;
    let mut chosen = cands[0].0;
    for i in 0..cut {
        acc += probs[i];
        if acc >= r {
            chosen = cands[i].0;
            break;
        }
    }
    chosen
}

pub fn sample_from_logits(
    logits: &mut [f32],
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
    rng: &mut Rng,
) -> SampleOutcome {
    let prep = match prepare_sampling_step(greedy_tok, cfg, history, think_steps, guard) {
        Ok(p) => p,
        Err(abort) => return abort,
    };

    if !prep.need_logits {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop: prep.escaped_loop };
    }

    if prep.rep_pen > 1.0 || prep.pres_pen > 0.0 || cfg.frequency_penalty > 0.0 {
        for [tok, cnt, in_rep] in collect_penalty_triples(cfg, history) {
            if let Some(v) = logits.get_mut(tok as usize) {
                if in_rep != 0 && prep.rep_pen > 1.0 {
                    if *v > 0.0 {
                        *v /= prep.rep_pen;
                    } else {
                        *v *= prep.rep_pen;
                    }
                }
                *v -= prep.pres_pen + (cnt as f32) * cfg.frequency_penalty;
            }
        }
    }

    for &(btok, _) in &guard.banned {
        if let Some(v) = logits.get_mut(btok as usize) {
            *v = f32::NEG_INFINITY;
        }
    }
    if prep.think_bias > 0.0 {
        if let Some(v) = logits.get_mut(THINK_CLOSE_ID as usize) {
            *v += prep.think_bias;
        }
    }

    if prep.temp <= 0.0 {
        let mut best_i = greedy_tok.max(0) as usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return SampleOutcome { token: best_i as i32, aborted_loop: None, escaped_loop: prep.escaped_loop };
    }

    let mut max_raw = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_raw {
            max_raw = v;
        }
    }
    if !max_raw.is_finite() {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop: prep.escaped_loop };
    }

    let inv_t = 1.0f32 / prep.temp.max(1e-5);
    let raw_cut = max_raw - 14.0 * prep.temp.max(1e-5);
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
    for (i, &v) in logits.iter().enumerate() {
        if v >= raw_cut {
            cands.push((i as i32, v * inv_t));
        }
    }
    if cands.is_empty() {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop: prep.escaped_loop };
    }

    SampleOutcome {
        token: select_token_from_candidates(&mut cands, cfg, rng),
        aborted_loop: None,
        escaped_loop: prep.escaped_loop,
    }
}

/// T03/T06: Sampling accelerato su GPU (applica penalità/ban in VRAM e trasferisce solo i pochi candidati sopra soglia).
/// Con `batch_idx == Some(bi)` legge i logits dello slot batched `bi` in `engine.mb_logits` invece di `d_logits`.
pub fn sample_engine_token(
    engine: &mut Qwen4Engine,
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
    rng: &mut Rng,
    logits_buf: &mut [f32],
) -> Result<SampleOutcome, Box<dyn std::error::Error>> {
    sample_engine_token_at(engine, None, greedy_tok, cfg, history, think_steps, guard, rng, logits_buf)
}

#[allow(clippy::too_many_arguments)]
pub fn sample_engine_token_at(
    engine: &mut Qwen4Engine,
    batch_idx: Option<usize>,
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
    rng: &mut Rng,
    logits_buf: &mut [f32],
) -> Result<SampleOutcome, Box<dyn std::error::Error>> {
    let prep = match prepare_sampling_step(greedy_tok, cfg, history, think_steps, guard) {
        Ok(p) => p,
        Err(abort) => return Ok(abort),
    };

    if !prep.need_logits {
        return Ok(SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop: prep.escaped_loop });
    }

    let pen_triples = if prep.rep_pen > 1.0 || prep.pres_pen > 0.0 || cfg.frequency_penalty > 0.0 {
        collect_penalty_triples(cfg, history)
    } else {
        Vec::new()
    };
    let ban_ids: Vec<i32> = guard.banned.iter().map(|&(btok, _)| btok).collect();
    let mut cands = Vec::with_capacity(64);

    match engine.sample_candidates_gpu_at(
        batch_idx,
        &pen_triples,
        &ban_ids,
        prep.rep_pen,
        prep.pres_pen,
        cfg.frequency_penalty,
        THINK_CLOSE_ID,
        prep.think_bias,
        prep.temp,
        &mut cands,
    )? {
        GpuSampleStatus::Greedy(tok) => Ok(SampleOutcome {
            token: tok,
            aborted_loop: None,
            escaped_loop: prep.escaped_loop,
        }),
        GpuSampleStatus::NonFinite => Ok(SampleOutcome {
            token: greedy_tok,
            aborted_loop: None,
            escaped_loop: prep.escaped_loop,
        }),
        GpuSampleStatus::Candidates(n) => {
            if n == 0 {
                Ok(SampleOutcome {
                    token: greedy_tok,
                    aborted_loop: None,
                    escaped_loop: prep.escaped_loop,
                })
            } else {
                Ok(SampleOutcome {
                    token: select_token_from_candidates(&mut cands, cfg, rng),
                    aborted_loop: None,
                    escaped_loop: prep.escaped_loop,
                })
            }
        }
        GpuSampleStatus::Overflow => {
            match batch_idx {
                None => engine.d_logits.copy_to_host(logits_buf, &engine.stream)?,
                Some(bi) => {
                    // Copia solo i 248320 float dello slot `bi` evitando l'intero buffer batch in fallback host
                    let byte_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            logits_buf.as_mut_ptr() as *mut u8,
                            std::mem::size_of_val(logits_buf),
                        )
                    };
                    engine.mb_logits.copy_to_host_at(byte_slice, bi * 248320 * 4, &engine.stream)?;
                }
            }
            engine.stream.synchronize()?;
            if pen_triples.len() <= 1024 && ban_ids.len() <= 256 {
                // Penalità e ban già applicati in d_logits su GPU: seleziona candidati senza riapplicarli
                let mut neutral = cfg.clone();
                neutral.temperature = prep.temp;
                neutral.repeat_penalty = 1.0;
                neutral.presence_penalty = 0.0;
                neutral.frequency_penalty = 0.0;
                neutral.thinking_budget = None;
                let mut empty_guard = LoopGuard::default();
                let mut out = sample_from_logits(logits_buf, greedy_tok, &neutral, &[], 0, &mut empty_guard, rng);
                out.escaped_loop = prep.escaped_loop;
                Ok(out)
            } else {
                Ok(sample_from_logits(logits_buf, greedy_tok, cfg, history, think_steps, guard, rng))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loop_detection_single_and_multi() {
        let single = vec![42i32; 16];
        assert_eq!(detect_periodic_loop(&single), Some((1, 42)));

        let mut period5 = Vec::new();
        for _ in 0..8 {
            period5.extend_from_slice(&[10, 20, 30, 40, 50]);
        }
        assert_eq!(detect_periodic_loop(&period5), Some((5, 10)));

        let normal: Vec<i32> = (0..100).collect();
        assert_eq!(detect_periodic_loop(&normal), None);
    }

    #[test]
    fn test_loop_recovery_bans_cycle_token() {
        let mut history = Vec::new();
        for _ in 0..8 {
            history.extend_from_slice(&[10, 20, 30, 40, 50]);
        }
        let mut logits = vec![-5.0f32; 100];
        logits[10] = 20.0; // would continue cycle
        logits[99] = 15.0; // escape route
        let mut guard = LoopGuard::default();
        let mut rng = Rng::from_seed(123);
        let cfg = SamplingConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            ..Default::default()
        };
        let out = sample_from_logits(&mut logits, 10, &cfg, &history, 0, &mut guard, &mut rng);
        assert!(out.aborted_loop.is_none());
        assert_eq!(out.escaped_loop, Some(5));
        assert_ne!(out.token, 10);
    }
}
