use qwen4_core::engine::Qwen4Engine;
use qwen4_core::prefill::ContextSnapshotMem;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HitKind {
    LiveVramExact,
    LiveVramPrefix,
    RamSlotExact,
    RamSlotPrefix,
    Miss,
}

impl HitKind {
    #[allow(dead_code)]
    pub fn is_hit(self) -> bool {
        !matches!(self, HitKind::Miss)
    }
}

struct RamSlot {
    id: u64,
    tokens: Vec<i32>,
    next_tok: Option<i32>,
    snap: ContextSnapshotMem,
    is_pinned: bool,
    bytes: usize,
    last_used: u64,
}

pub struct PrefixCacheManager {
    pub live_tokens: Vec<i32>,
    pub live_next_tok: Option<i32>,
    pub live_text_only: bool,
    slots: VecDeque<RamSlot>,
    max_ram_bytes: usize,
    max_slots: usize,
    use_counter: u64,
    next_slot_id: u64,
}

impl PrefixCacheManager {
    pub fn new(max_ram_bytes: usize, max_slots: usize) -> Self {
        Self {
            live_tokens: Vec::new(),
            live_next_tok: None,
            live_text_only: false,
            slots: VecDeque::new(),
            max_ram_bytes,
            max_slots,
            use_counter: 0,
            next_slot_id: 1,
        }
    }

    pub fn invalidate_live(&mut self) {
        self.live_tokens.clear();
        self.live_next_tok = None;
        self.live_text_only = false;
    }

    pub fn set_live(&mut self, tokens: Vec<i32>, next_tok: Option<i32>, text_only: bool) {
        self.live_tokens = tokens;
        self.live_next_tok = next_tok;
        self.live_text_only = text_only;
    }

    fn total_ram_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.bytes).sum()
    }

    pub fn ram_usage_mb(&self) -> f64 {
        self.total_ram_bytes() as f64 / (1024.0 * 1024.0)
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn best_matching_slot(&self, target_toks: &[i32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let slen = slot.tokens.len();
            if !slot.tokens.is_empty()
                && target_toks.len() > slen
                && &target_toks[..slen] == slot.tokens.as_slice()
                && best.map(|(_, bl)| slen > bl).unwrap_or(true)
            {
                best = Some((i, slen));
            }
        }
        best
    }

    fn find_slot_by_id(&self, id: u64) -> Option<usize> {
        self.slots.iter().position(|s| s.id == id)
    }

    fn insert_ram_slot(
        &mut self,
        tokens: Vec<i32>,
        next_tok: Option<i32>,
        snap: ContextSnapshotMem,
        is_pinned: bool,
        protected_id: Option<u64>,
    ) {
        if tokens.len() < 128 || self.max_slots == 0 {
            return;
        }
        let bytes = snap.byte_size();
        if bytes > self.max_ram_bytes {
            return;
        }
        // Replace existing slot if exact token length/prefix duplicate
        if let Some(pos) = self.slots.iter().position(|s| s.tokens == tokens) {
            self.slots.remove(pos);
        }

        // Evict non-pinned (and non-protected) oldest/shortest slots while over budget.
        while self.slots.len() >= self.max_slots || self.total_ram_bytes() + bytes > self.max_ram_bytes {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_pinned && Some(s.id) != protected_id)
                .min_by_key(|(_, s)| (s.tokens.len(), s.last_used))
                .map(|(i, _)| i)
                .or_else(|| {
                    self.slots
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| Some(s.id) != protected_id)
                        .min_by_key(|(_, s)| (s.is_pinned, s.last_used))
                        .map(|(i, _)| i)
                })
                .or_else(|| {
                    self.slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.last_used)
                        .map(|(i, _)| i)
                });
            match victim {
                Some(idx) => {
                    self.slots.remove(idx);
                }
                None => break,
            }
        }

        if self.slots.len() < self.max_slots && self.total_ram_bytes() + bytes <= self.max_ram_bytes {
            self.use_counter += 1;
            let id = self.next_slot_id;
            self.next_slot_id += 1;
            self.slots.push_back(RamSlot {
                id,
                tokens,
                next_tok,
                snap,
                is_pinned,
                bytes,
                last_used: self.use_counter,
            });
        }
    }

    pub fn save_current_vram_checkpoint(
        &mut self,
        engine: &Qwen4Engine,
        tokens: &[i32],
        next_tok: Option<i32>,
        is_pinned: bool,
    ) {
        self.save_current_vram_checkpoint_protected(engine, tokens, next_tok, is_pinned, None);
    }

    fn save_current_vram_checkpoint_protected(
        &mut self,
        engine: &Qwen4Engine,
        tokens: &[i32],
        next_tok: Option<i32>,
        is_pinned: bool,
        protected_id: Option<u64>,
    ) {
        if tokens.len() < 256
            || tokens.len() > engine.max_ctx
            || tokens.len() > engine.pos_tyx_history.len()
            || engine.rope_pos as usize != tokens.len()
        {
            return;
        }
        if self.slots.iter().any(|s| s.tokens == tokens) {
            return;
        }
        if let Ok(snap) = engine.save_snapshot_mem(tokens.len()) {
            self.insert_ram_slot(tokens.to_vec(), next_tok, snap, is_pinned, protected_id);
        }
    }

    /// Finds best exact or prefix match in live VRAM or RAM slots and prepares GPU state at `matched_len`.
    /// Returns `(matched_len, cached_next_tok_if_exact, hit_kind)`.
    pub fn prepare_prefix(
        &mut self,
        engine: &mut Qwen4Engine,
        target_toks: &[i32],
        is_text_only: bool,
    ) -> Result<(usize, Option<i32>, HitKind), Box<dyn std::error::Error>> {
        if !is_text_only || target_toks.is_empty() {
            // Preserve valuable live VRAM state (>= 1024 tok) before resetting
            if self.live_text_only && self.live_tokens.len() >= 1024 {
                let live_clone = self.live_tokens.clone();
                let next = self.live_next_tok;
                self.save_current_vram_checkpoint(engine, &live_clone, next, false);
            }
            engine.reset_state()?;
            self.invalidate_live();
            return Ok((0, None, HitKind::Miss));
        }

        // Strictly `< target_toks.len()` guarantees at least 1 token runs on GPU so `d_logits` is always fresh!
        let live_match = if self.live_text_only
            && !self.live_tokens.is_empty()
            && target_toks.len() > self.live_tokens.len()
            && &target_toks[..self.live_tokens.len()] == self.live_tokens.as_slice()
            && engine.rope_pos as usize == self.live_tokens.len()
        {
            self.live_tokens.len()
        } else {
            0
        };

        let best_ram = self.best_matching_slot(target_toks);
        let best_ram_len = best_ram.map(|(_, len)| len).unwrap_or(0);

        // Fast path: current VRAM already matches at least as much as best RAM slot
        if live_match > 0 && live_match >= best_ram_len {
            let kind = if live_match == target_toks.len() {
                HitKind::LiveVramExact
            } else {
                HitKind::LiveVramPrefix
            };
            let next_tok = if live_match == target_toks.len() {
                self.live_next_tok
            } else {
                None
            };
            return Ok((live_match, next_tok, kind));
        }

        // Protect selected RAM slot across checkpoint insertion/eviction by immutable slot ID.
        let best_ram_id = best_ram.map(|(idx, _)| {
            self.use_counter += 1;
            let uc = self.use_counter;
            let slot = &mut self.slots[idx];
            slot.last_used = uc;
            slot.id
        });

        // Before overwriting live VRAM with an older RAM slot or reset, protect current session in RAM
        let is_short_utility = target_toks.len() < 1024;
        if self.live_text_only && self.live_tokens.len() >= 1024 {
            let live_clone = self.live_tokens.clone();
            let next = self.live_next_tok;
            self.save_current_vram_checkpoint_protected(engine, &live_clone, next, false, best_ram_id);
        }

        // Re-resolve post-eviction slot index by immutable ID (or fallback scan if evicted under tight budget).
        let resolved_idx = best_ram_id
            .and_then(|id| self.find_slot_by_id(id))
            .or_else(|| self.best_matching_slot(target_toks).map(|(i, _)| i));

        if let Some(idx) = resolved_idx {
            self.use_counter += 1;
            let uc = self.use_counter;
            let (loaded, next_tok, toks_cloned) = {
                let slot = &mut self.slots[idx];
                slot.last_used = uc;
                let loaded = engine.load_snapshot_mem(&slot.snap)?;
                let nt = if loaded == target_toks.len() { slot.next_tok } else { None };
                (loaded, nt, slot.tokens.clone())
            };
            let kind = if loaded == target_toks.len() {
                HitKind::RamSlotExact
            } else {
                HitKind::RamSlotPrefix
            };
            self.set_live(toks_cloned, next_tok, true);
            return Ok((loaded, next_tok, kind));
        }

        let _ = is_short_utility;
        engine.reset_state()?;
        self.invalidate_live();
        Ok((0, None, HitKind::Miss))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(n_tokens: usize, payload_bytes: usize) -> ContextSnapshotMem {
        ContextSnapshotMem {
            n_tokens,
            rope_pos: n_tokens as i32,
            prev1: None,
            prev2: None,
            pos_tyx_prefix: Vec::new(),
            ple_conv_hist: vec![0u8; payload_bytes],
            ssm_conv_states: Vec::new(),
            ssm_m_states: Vec::new(),
            qsa_k_caches: Vec::new(),
            qsa_v_caches: Vec::new(),
            qsa_idx_k_rings: Vec::new(),
            qsa_idx_pool_qs: Vec::new(),
            qsa_idx_pool_d: Vec::new(),
        }
    }

    #[test]
    fn test_protected_slot_survives_multi_eviction_and_resolves_by_id() {
        let mut mgr = PrefixCacheManager::new(1000, 4);
        mgr.insert_ram_slot((0..200).collect(), None, dummy_snap(200, 200), false, None);
        mgr.insert_ram_slot((0..300).collect(), None, dummy_snap(300, 300), false, None);
        mgr.insert_ram_slot((0..400).collect(), None, dummy_snap(400, 200), false, None);
        mgr.insert_ram_slot((0..500).collect(), None, dummy_snap(500, 250), false, None);
        assert_eq!(mgr.slot_count(), 4);

        // Target shares prefix with slot index 1 (len 300).
        let target: Vec<i32> = (0..350).collect();
        let (idx, matched_len) = mgr.best_matching_slot(&target).unwrap();
        assert_eq!((idx, matched_len), (1, 300));
        let chosen_id = mgr.slots[idx].id;

        // Inserting a 600-byte checkpoint must evict other slots without dropping chosen_id,
        // and chosen_id must still resolve cleanly even though its deque index shifted from 1 -> 0.
        let new_toks: Vec<i32> = (1000..1600).collect();
        mgr.insert_ram_slot(new_toks, None, dummy_snap(600, 600), false, Some(chosen_id));

        let new_idx = mgr.find_slot_by_id(chosen_id).expect("protected slot should remain");
        assert_eq!(mgr.slots[new_idx].tokens.len(), 300);
        assert!(mgr.ram_usage_mb() * 1024.0 * 1024.0 <= 1000.5);
    }

    #[test]
    fn test_eviction_fallback_when_protected_cannot_fit_with_new_slot() {
        let mut mgr = PrefixCacheManager::new(1000, 4);
        mgr.insert_ram_slot((0..300).collect(), None, dummy_snap(300, 500), false, None);
        let chosen_id = mgr.slots[0].id;

        // A 700-byte slot cannot coexist with the 500-byte protected slot under 1000-byte cap.
        let new_toks: Vec<i32> = (1000..1700).collect();
        mgr.insert_ram_slot(new_toks, None, dummy_snap(700, 700), false, Some(chosen_id));

        assert!(mgr.find_slot_by_id(chosen_id).is_none());
        assert_eq!(mgr.slot_count(), 1);
        assert_eq!(mgr.slots[0].tokens.len(), 700);
    }
}
