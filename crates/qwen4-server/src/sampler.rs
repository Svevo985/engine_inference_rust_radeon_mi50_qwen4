use qwen4_core::engine::Qwen4Engine;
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

pub fn sample_from_logits(
    logits: &mut [f32],
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
    rng: &mut Rng,
) -> SampleOutcome {
    guard.tick_ttl();

    let mut escaped_loop = None;
    let mut temp = cfg.temperature;
    let mut rep_pen = cfg.repeat_penalty;
    let mut pres_pen = cfg.presence_penalty;

    if let Some((period, cycle_tok)) = detect_periodic_loop(history) {
        guard.consecutive_loop_steps += 1;
        guard.recovery_attempts += 1;
        if guard.consecutive_loop_steps >= 20 || guard.recovery_attempts >= 6 {
            return SampleOutcome {
                token: greedy_tok,
                aborted_loop: Some((period, history.len())),
                escaped_loop: None,
            };
        }
        guard.add_ban(cycle_tok, 16);
        temp = temp.max(0.95);
        rep_pen = rep_pen.max(1.25);
        pres_pen = pres_pen.max(1.2);
        escaped_loop = Some(period);
    } else {
        guard.consecutive_loop_steps = 0;
    }

    // Apply soft thinking budget bias so very long thoughts close cleanly before burning max_tokens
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

    let need_host_logits = temp > 0.0
        || rep_pen > 1.0
        || pres_pen > 0.0
        || cfg.frequency_penalty > 0.0
        || think_bias > 0.0
        || !guard.banned.is_empty();

    if !need_host_logits {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop };
    }

    // Penalize only recent unique tokens (O(repeat_last_n) rather than full vocab scan!)
    if rep_pen > 1.0 || pres_pen > 0.0 || cfg.frequency_penalty > 0.0 {
        let win_start = history.len().saturating_sub(cfg.repeat_last_n.max(256));
        let rep_start = history.len().saturating_sub(cfg.repeat_last_n);
        let mut counts: HashMap<i32, (u32, bool)> = HashMap::with_capacity(256);
        for (idx, &t) in history[win_start..].iter().enumerate() {
            let in_rep = win_start + idx >= rep_start;
            let e = counts.entry(t).or_insert((0, false));
            e.0 += 1;
            e.1 |= in_rep;
        }
        for (tok, (cnt, in_rep)) in counts {
            if let Some(v) = logits.get_mut(tok as usize) {
                if in_rep && rep_pen > 1.0 {
                    if *v > 0.0 {
                        *v /= rep_pen;
                    } else {
                        *v *= rep_pen;
                    }
                }
                *v -= pres_pen + (cnt as f32) * cfg.frequency_penalty;
            }
        }
    }

    for &(btok, _) in &guard.banned {
        if let Some(v) = logits.get_mut(btok as usize) {
            *v = f32::NEG_INFINITY;
        }
    }
    if think_bias > 0.0 {
        if let Some(v) = logits.get_mut(THINK_CLOSE_ID as usize) {
            *v += think_bias;
        }
    }

    if temp <= 0.0 {
        let mut best_i = greedy_tok.max(0) as usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return SampleOutcome { token: best_i as i32, aborted_loop: None, escaped_loop };
    }

    let mut max_raw = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_raw {
            max_raw = v;
        }
    }
    if !max_raw.is_finite() {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop };
    }

    let inv_t = 1.0f32 / temp.max(1e-5);
    // exp(-14) < 1e-6, strictly below top_k / min_p / top_p probability cutoff -> avoids scanning/allocating 248K pairs
    let raw_cut = max_raw - 14.0 * temp.max(1e-5);
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
    for (i, &v) in logits.iter().enumerate() {
        if v >= raw_cut {
            cands.push((i as i32, v * inv_t));
        }
    }
    if cands.is_empty() {
        return SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop };
    }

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
    for &(_, v) in &cands {
        let p = (v - max_l).exp();
        probs.push(p);
        sum += p;
    }
    let inv_s = 1.0f32 / sum.max(1e-12);
    for p in &mut probs {
        *p *= inv_s;
    }

    // Apply min_p filter (always retain at least candidate 0)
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

    // Apply top_p nucleus cut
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
    SampleOutcome { token: chosen, aborted_loop: None, escaped_loop }
}

pub fn sample_engine_token(
    engine: &Qwen4Engine,
    greedy_tok: i32,
    cfg: &SamplingConfig,
    history: &[i32],
    think_steps: usize,
    guard: &mut LoopGuard,
    rng: &mut Rng,
    logits_buf: &mut [f32],
) -> Result<SampleOutcome, Box<dyn std::error::Error>> {
    // Even if greedy was requested, periodic loop or penalty/budget triggers host logits
    let need_host = cfg.temperature > 0.0
        || cfg.repeat_penalty > 1.0
        || cfg.presence_penalty > 0.0
        || cfg.frequency_penalty > 0.0
        || cfg.thinking_budget.is_some()
        || !guard.banned.is_empty()
        || detect_periodic_loop(history).is_some();

    if !need_host {
        return Ok(SampleOutcome { token: greedy_tok, aborted_loop: None, escaped_loop: None });
    }
    engine.d_logits.copy_to_host(logits_buf, &engine.stream)?;
    engine.stream.synchronize()?;
    Ok(sample_from_logits(logits_buf, greedy_tok, cfg, history, think_steps, guard, rng))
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
