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
    is_live_tail: bool,
    bytes: usize,
    last_used: u64,
}

pub struct PrefixCacheManager {
    pub live_tokens: Vec<i32>,
    pub live_rope_pos: i32,
    pub live_next_tok: Option<i32>,
    pub live_valid: bool,
    // Stato multi-slot per partizionamento continuo e D2D prefix cloning
    pub n_slots: usize,
    pub live_slots: Vec<Vec<i32>>,
    pub live_slot_rope_pos: Vec<i32>,
    pub live_slot_valid: Vec<bool>,
    pub slot_busy: Vec<bool>,
    slot_clock: Vec<u64>,
    slots: VecDeque<RamSlot>,
    max_ram_bytes: usize,
    max_slots: usize,
    use_counter: u64,
    next_slot_id: u64,
}

impl PrefixCacheManager {
    pub fn new(max_ram_bytes: usize, max_slots: usize) -> Self {
        Self::with_slots(max_ram_bytes, max_slots, 1)
    }

    /// Inizializza il cache manager dimensionato per `n_slots` slot GPU concorrenti.
    pub fn with_slots(max_ram_bytes: usize, max_slots: usize, n_slots: usize) -> Self {
        let n_slots = n_slots.max(1);
        Self {
            live_tokens: Vec::new(),
            live_rope_pos: 0,
            live_next_tok: None,
            live_valid: false,
            n_slots,
            live_slots: vec![Vec::new(); n_slots],
            live_slot_rope_pos: vec![0; n_slots],
            live_slot_valid: vec![false; n_slots],
            slot_busy: vec![false; n_slots],
            slot_clock: vec![0; n_slots],
            slots: VecDeque::new(),
            max_ram_bytes,
            max_slots,
            use_counter: 0,
            next_slot_id: 1,
        }
    }

    pub fn slot_rope_len_valid(&self, slot_id: usize) -> bool {
        slot_id < self.n_slots && self.live_slot_valid[slot_id]
    }

    /// Seleziona il miglior slot non impegnato: priorità al prefisso live più lungo compatibile, poi slot vuoto, poi LRU.
    pub fn alloc_free_slot(&mut self, target_toks: &[i32]) -> Option<usize> {
        let mut best_match: Option<(usize, usize)> = None;
        let mut empty_slot: Option<usize> = None;
        let mut lru_slot: Option<(usize, u64)> = None;

        for s in 0..self.n_slots {
            if self.slot_busy[s] {
                continue;
            }
            if self.live_slot_valid[s]
                && !self.live_slots[s].is_empty()
                && target_toks.len() > self.live_slots[s].len()
                && target_toks.starts_with(&self.live_slots[s])
            {
                let mlen = self.live_slots[s].len();
                if best_match.map(|(_, bl)| mlen > bl).unwrap_or(true) {
                    best_match = Some((s, mlen));
                }
            }
            if !self.live_slot_valid[s] && empty_slot.is_none() {
                empty_slot = Some(s);
            }
            let clk = self.slot_clock[s];
            if lru_slot.map(|(_, min_c)| clk < min_c).unwrap_or(true) {
                lru_slot = Some((s, clk));
            }
        }

        let chosen = best_match
            .map(|(s, _)| s)
            .or(empty_slot)
            .or_else(|| lru_slot.map(|(s, _)| s));

        if let Some(s) = chosen {
            self.slot_busy[s] = true;
            self.use_counter += 1;
            self.slot_clock[s] = self.use_counter;
        }
        chosen
    }

    /// Rilascia uno slot al termine del job aggiornando lo stato live dello slot per futuri hit o D2D clone.
    pub fn release_slot(&mut self, slot_id: usize, tokens_opt: Option<Vec<i32>>, rope_pos: i32) {
        if slot_id >= self.n_slots {
            return;
        }
        self.slot_busy[slot_id] = false;
        self.use_counter += 1;
        self.slot_clock[slot_id] = self.use_counter;
        if let Some(toks) = tokens_opt {
            if rope_pos > 0 && toks.len() == rope_pos as usize {
                self.live_slots[slot_id] = toks;
                self.live_slot_rope_pos[slot_id] = rope_pos;
                self.live_slot_valid[slot_id] = true;
                if slot_id == 0 {
                    self.live_tokens = self.live_slots[0].clone();
                    self.live_rope_pos = rope_pos;
                    self.live_next_tok = None;
                    self.live_valid = true;
                }
                return;
            }
        }
        self.live_slots[slot_id].clear();
        self.live_slot_rope_pos[slot_id] = 0;
        self.live_slot_valid[slot_id] = false;
        if slot_id == 0 {
            self.invalidate_live();
        }
    }

    /// Registra esplicitamente uno stato prefisso intermedio in VRAM sullo slot (es. prefisso comune appena prefillato
    /// prima di clonarlo sugli altri slot del batch concorrente).
    pub fn set_slot_live(&mut self, slot_id: usize, tokens: Vec<i32>, rope_pos: i32) {
        if slot_id >= self.n_slots {
            return;
        }
        self.live_slots[slot_id] = tokens;
        self.live_slot_rope_pos[slot_id] = rope_pos;
        self.live_slot_valid[slot_id] = true;
        if slot_id == 0 {
            self.live_tokens = self.live_slots[0].clone();
            self.live_rope_pos = rope_pos;
            self.live_next_tok = None;
            self.live_valid = true;
        }
    }

    pub fn invalidate_slot(&mut self, slot_id: usize) {
        if slot_id >= self.n_slots {
            return;
        }
        self.live_slots[slot_id].clear();
        self.live_slot_rope_pos[slot_id] = 0;
        self.live_slot_valid[slot_id] = false;
        if slot_id == 0 {
            self.invalidate_live();
        }
    }

    /// Libera pagine KV da slot VRAM idle (LRU) finché `engine.free_pages_count() >= needed_pages`.
    pub fn ensure_free_pages(
        &mut self,
        engine: &mut Qwen4Engine,
        needed_pages: usize,
        keep_slot: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        while engine.free_pages_count() < needed_pages {
            let mut victim: Option<(usize, u64)> = None;
            for s in 0..self.n_slots {
                if self.slot_busy[s] || keep_slot == Some(s) || engine.slot_used_pages(s) == 0 {
                    continue;
                }
                let clk = self.slot_clock[s];
                if victim.map(|(_, vc)| clk < vc).unwrap_or(true) {
                    victim = Some((s, clk));
                }
            }
            let Some((vic, _)) = victim else {
                break;
            };
            if self.live_slot_valid[vic]
                && self.live_slots[vic].len() >= 1024
                && engine.slot_rope_pos(vic) == self.live_slot_rope_pos[vic]
            {
                let live_clone = self.live_slots[vic].clone();
                self.save_slot_checkpoint(engine, vic, &live_clone, false, true);
            }
            engine.reset_slot(vic)?;
            self.invalidate_slot(vic);
        }
        Ok(())
    }

    pub fn invalidate_live(&mut self) {
        self.live_tokens.clear();
        self.live_rope_pos = 0;
        self.live_next_tok = None;
        self.live_valid = false;
    }

    pub fn set_live(&mut self, tokens: Vec<i32>, rope_pos: i32, next_tok: Option<i32>) {
        self.live_tokens = tokens;
        self.live_rope_pos = rope_pos;
        self.live_next_tok = next_tok;
        self.live_valid = true;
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
        is_live_tail: bool,
        protected_id: Option<u64>,
    ) {
        if tokens.len() < 128 || self.max_slots == 0 {
            return;
        }
        let bytes = snap.byte_size();
        if bytes > self.max_ram_bytes {
            return;
        }
        // Replace exact duplicate
        if let Some(pos) = self.slots.iter().position(|s| s.tokens == tokens) {
            self.slots.remove(pos);
        }

        // Supersede older checkpoints of the same conversation so a single growing agent
        // doesn't accumulate multiple multi-GB snapshots in RAM.
        if !is_pinned {
            self.slots.retain(|s| {
                if s.is_pinned || Some(s.id) == protected_id {
                    return true;
                }
                let is_strict_prefix = s.tokens.len() < tokens.len()
                    && &tokens[..s.tokens.len()] == s.tokens.as_slice();
                if !is_strict_prefix {
                    return true;
                }
                if is_live_tail {
                    // Live tails only supersede older live tails (preserve clean pre_gen fallback)
                    !s.is_live_tail
                } else {
                    // Clean prompt checkpoint supersedes older non-pinned prefix slots
                    false
                }
            });
        }

        // True LRU eviction among non-pinned, non-protected slots
        while self.slots.len() >= self.max_slots || self.total_ram_bytes() + bytes > self.max_ram_bytes {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_pinned && Some(s.id) != protected_id)
                .min_by_key(|(_, s)| s.last_used)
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
                is_live_tail,
                bytes,
                last_used: self.use_counter,
            });
        }
    }

    pub fn save_slot_checkpoint(
        &mut self,
        engine: &Qwen4Engine,
        slot_id: usize,
        tokens: &[i32],
        is_pinned: bool,
        is_live_tail: bool,
    ) {
        self.save_slot_checkpoint_protected(engine, slot_id, tokens, None, is_pinned, is_live_tail, None);
    }

    fn save_slot_checkpoint_protected(
        &mut self,
        engine: &Qwen4Engine,
        slot_id: usize,
        tokens: &[i32],
        next_tok: Option<i32>,
        is_pinned: bool,
        is_live_tail: bool,
        protected_id: Option<u64>,
    ) {
        if slot_id >= engine.n_slots
            || tokens.len() < 256
            || tokens.len() > engine.slot_max_ctx
            || engine.slot_rope_pos(slot_id) <= 0
        {
            return;
        }
        if self.slots.iter().any(|s| s.tokens == tokens) {
            return;
        }
        if let Ok(snap) = engine.save_snapshot_mem_slot(slot_id, tokens.len()) {
            self.insert_ram_slot(
                tokens.to_vec(),
                next_tok,
                snap,
                is_pinned,
                is_live_tail,
                protected_id,
            );
        }
    }

    /// Verifica se la RAM cache possiede già un prefisso di lunghezza >= `min_len`.
    pub fn best_ram_match_len(&self, target_toks: &[i32]) -> usize {
        self.best_matching_slot(target_toks).map(|(_, len)| len).unwrap_or(0)
    }

    /// Prepara uno slot GPU specifico per `target_toks` scegliendo tra:
    /// 1) Live VRAM sullo stesso slot; 2) Clone D2D da altro slot idle che termina esattamente sul prefisso;
    /// 3) Load da RAM slot; 4) Reset pulito.
    pub fn prepare_slot_prefix(
        &mut self,
        engine: &mut Qwen4Engine,
        slot_id: usize,
        target_toks: &[i32],
    ) -> Result<(usize, HitKind), Box<dyn std::error::Error>> {
        assert!(slot_id < self.n_slots && slot_id < engine.n_slots);
        self.slot_busy[slot_id] = true;
        self.use_counter += 1;
        self.slot_clock[slot_id] = self.use_counter;

        if target_toks.is_empty() {
            if self.live_slot_valid[slot_id]
                && self.live_slots[slot_id].len() >= 1024
                && engine.slot_rope_pos(slot_id) == self.live_slot_rope_pos[slot_id]
            {
                let live_clone = self.live_slots[slot_id].clone();
                self.save_slot_checkpoint(engine, slot_id, &live_clone, false, true);
            }
            engine.reset_slot(slot_id)?;
            self.invalidate_slot(slot_id);
            return Ok((0, HitKind::Miss));
        }

        // 1) Stesso slot in VRAM: valido solo se target è estensione stretta (> live_slots[slot_id].len())
        let same_live = if self.live_slot_valid[slot_id]
            && !self.live_slots[slot_id].is_empty()
            && target_toks.len() > self.live_slots[slot_id].len()
            && target_toks.starts_with(&self.live_slots[slot_id])
            && engine.slot_rope_pos(slot_id) == self.live_slot_rope_pos[slot_id]
        {
            self.live_slots[slot_id].len()
        } else {
            0
        };

        // 2) Altro slot idle in VRAM (D2D clone valido solo se live_slots[src].len() == rope_pos[src] e target estende src)
        let mut other_live: Option<(usize, usize)> = None;
        for s in 0..self.n_slots {
            if s == slot_id || self.slot_busy[s] {
                continue;
            }
            if self.live_slot_valid[s]
                && !self.live_slots[s].is_empty()
                && target_toks.len() > self.live_slots[s].len()
                && target_toks.starts_with(&self.live_slots[s])
                && engine.slot_rope_pos(s) == self.live_slot_rope_pos[s]
            {
                let len = self.live_slots[s].len();
                if other_live.map(|(_, bl)| len > bl).unwrap_or(true) {
                    other_live = Some((s, len));
                }
            }
        }
        let other_live_len = other_live.map(|(_, l)| l).unwrap_or(0);

        // 3) RAM slot match
        let best_ram = self.best_matching_slot(target_toks);
        let best_ram_len = best_ram.map(|(_, l)| l).unwrap_or(0);

        let target_pages = (target_toks.len() + 255) / 256;

        if same_live > 0 && same_live >= other_live_len && same_live >= best_ram_len {
            let extra = target_pages.saturating_sub(engine.slot_used_pages(slot_id));
            self.ensure_free_pages(engine, extra, Some(slot_id))?;
            return Ok((same_live, HitKind::LiveVramPrefix));
        }

        let (best_ram_id, skip_live_save) = match best_ram {
            Some((idx, blen)) => {
                self.use_counter += 1;
                let uc = self.use_counter;
                let slot = &mut self.slots[idx];
                slot.last_used = uc;
                let same_conv_diverged = !slot.is_pinned
                    && self.live_slot_valid[slot_id]
                    && self.live_slots[slot_id].len() > blen
                    && &self.live_slots[slot_id][..blen] == slot.tokens.as_slice();
                (Some(slot.id), same_conv_diverged)
            }
            None => (None, false),
        };

        if !skip_live_save
            && self.live_slot_valid[slot_id]
            && self.live_slots[slot_id].len() >= 1024
            && engine.slot_rope_pos(slot_id) == self.live_slot_rope_pos[slot_id]
        {
            let live_clone = self.live_slots[slot_id].clone();
            self.save_slot_checkpoint_protected(
                engine,
                slot_id,
                &live_clone,
                None,
                false,
                true,
                best_ram_id,
            );
        }

        if let Some((src_s, len)) = other_live {
            if len >= best_ram_len && len > 0 {
                engine.reset_slot(slot_id)?;
                self.invalidate_slot(slot_id);
                let suffix_extra = target_pages.saturating_sub(len / 256) + 1;
                self.ensure_free_pages(engine, suffix_extra, Some(src_s))?;
                engine.clone_slot_prefix_d2d(src_s, slot_id, len)?;
                let toks = self.live_slots[src_s].clone();
                let rp = engine.slot_rope_pos(slot_id);
                self.set_slot_live(slot_id, toks, rp);
                return Ok((len, HitKind::LiveVramPrefix));
            }
        }

        let resolved_idx = best_ram_id
            .and_then(|id| self.find_slot_by_id(id))
            .or_else(|| self.best_matching_slot(target_toks).map(|(i, _)| i));

        engine.reset_slot(slot_id)?;
        self.invalidate_slot(slot_id);
        self.ensure_free_pages(engine, target_pages, Some(slot_id))?;

        if let Some(idx) = resolved_idx {
            self.use_counter += 1;
            let uc = self.use_counter;
            let (loaded, toks_cloned) = {
                let slot = &mut self.slots[idx];
                slot.last_used = uc;
                let loaded = engine.load_snapshot_mem_slot(slot_id, &slot.snap)?;
                (loaded, slot.tokens.clone())
            };
            let rp = engine.slot_rope_pos(slot_id);
            self.set_slot_live(slot_id, toks_cloned, rp);
            return Ok((loaded, HitKind::RamSlotPrefix));
        }

        Ok((0, HitKind::Miss))
    }

    pub fn save_current_vram_checkpoint(
        &mut self,
        engine: &Qwen4Engine,
        tokens: &[i32],
        next_tok: Option<i32>,
        is_pinned: bool,
        is_live_tail: bool,
    ) {
        self.save_current_vram_checkpoint_protected(
            engine,
            tokens,
            next_tok,
            is_pinned,
            is_live_tail,
            None,
        );
    }

    fn save_current_vram_checkpoint_protected(
        &mut self,
        engine: &Qwen4Engine,
        tokens: &[i32],
        next_tok: Option<i32>,
        is_pinned: bool,
        is_live_tail: bool,
        protected_id: Option<u64>,
    ) {
        if tokens.len() < 256
            || tokens.len() > engine.max_ctx
            || tokens.len() > engine.pos_tyx_history.len()
            || engine.rope_pos <= 0
        {
            return;
        }
        if self.slots.iter().any(|s| s.tokens == tokens) {
            return;
        }
        if let Ok(snap) = engine.save_snapshot_mem(tokens.len()) {
            self.insert_ram_slot(
                tokens.to_vec(),
                next_tok,
                snap,
                is_pinned,
                is_live_tail,
                protected_id,
            );
        }
    }

    /// Finds best prefix match in live VRAM or RAM slots (supports both text and multimodal keys)
    /// and prepares GPU state at `matched_len`.
    pub fn prepare_prefix(
        &mut self,
        engine: &mut Qwen4Engine,
        target_toks: &[i32],
    ) -> Result<(usize, Option<i32>, HitKind), Box<dyn std::error::Error>> {
        if target_toks.is_empty() {
            if self.live_valid
                && self.live_tokens.len() >= 1024
                && engine.rope_pos == self.live_rope_pos
            {
                let live_clone = self.live_tokens.clone();
                let next = self.live_next_tok;
                self.save_current_vram_checkpoint(engine, &live_clone, next, false, true);
            }
            engine.reset_state()?;
            self.invalidate_live();
            return Ok((0, None, HitKind::Miss));
        }

        // Strictly `< target_toks.len()` guarantees at least 1 token runs on GPU so `d_logits` is always fresh.
        let live_match = if self.live_valid
            && !self.live_tokens.is_empty()
            && target_toks.len() > self.live_tokens.len()
            && &target_toks[..self.live_tokens.len()] == self.live_tokens.as_slice()
            && engine.rope_pos == self.live_rope_pos
        {
            self.live_tokens.len()
        } else {
            0
        };

        let best_ram = self.best_matching_slot(target_toks);
        let best_ram_len = best_ram.map(|(_, len)| len).unwrap_or(0);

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
        // Also skip saving live VRAM if the incoming request is the same conversation diverging
        // right after `best_ram` (e.g. client stripped <think> from the previous turn).
        let (best_ram_id, skip_live_save) = match best_ram {
            Some((idx, blen)) => {
                self.use_counter += 1;
                let uc = self.use_counter;
                let slot = &mut self.slots[idx];
                slot.last_used = uc;
                let same_conv_diverged = !slot.is_pinned
                    && self.live_valid
                    && self.live_tokens.len() > blen
                    && &self.live_tokens[..blen] == slot.tokens.as_slice();
                (Some(slot.id), same_conv_diverged)
            }
            None => (None, false),
        };

        if !skip_live_save
            && self.live_valid
            && self.live_tokens.len() >= 1024
            && engine.rope_pos == self.live_rope_pos
        {
            let live_clone = self.live_tokens.clone();
            let next = self.live_next_tok;
            self.save_current_vram_checkpoint_protected(
                engine,
                &live_clone,
                next,
                false,
                true,
                best_ram_id,
            );
        }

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
                let nt = if loaded == target_toks.len() {
                    slot.next_tok
                } else {
                    None
                };
                (loaded, nt, slot.tokens.clone())
            };
            let kind = if loaded == target_toks.len() {
                HitKind::RamSlotExact
            } else {
                HitKind::RamSlotPrefix
            };
            self.set_live(toks_cloned, engine.rope_pos, next_tok);
            return Ok((loaded, next_tok, kind));
        }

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
        mgr.insert_ram_slot((0..200).collect(), None, dummy_snap(200, 200), false, false, None);
        mgr.insert_ram_slot((1000..1300).collect(), None, dummy_snap(300, 300), false, false, None);
        mgr.insert_ram_slot((2000..2400).collect(), None, dummy_snap(400, 200), false, false, None);
        mgr.insert_ram_slot((3000..3500).collect(), None, dummy_snap(500, 250), false, false, None);
        assert_eq!(mgr.slot_count(), 4);

        let target: Vec<i32> = (1000..1350).collect();
        let (idx, matched_len) = mgr.best_matching_slot(&target).unwrap();
        assert_eq!((idx, matched_len), (1, 300));
        let chosen_id = mgr.slots[idx].id;

        let new_toks: Vec<i32> = (5000..5600).collect();
        mgr.insert_ram_slot(new_toks, None, dummy_snap(600, 600), false, false, Some(chosen_id));

        let new_idx = mgr.find_slot_by_id(chosen_id).expect("protected slot should remain");
        assert_eq!(mgr.slots[new_idx].tokens.len(), 300);
        assert!(mgr.ram_usage_mb() * 1024.0 * 1024.0 <= 1000.5);
    }

    #[test]
    fn test_superseding_same_conversation_checkpoint_replaces_older_prefix() {
        let mut mgr = PrefixCacheManager::new(10_000, 8);
        mgr.insert_ram_slot((0..200).collect(), None, dummy_snap(200, 200), true, false, None);
        mgr.insert_ram_slot((0..400).collect(), None, dummy_snap(400, 400), false, false, None);
        mgr.insert_ram_slot((0..800).collect(), None, dummy_snap(800, 800), false, false, None);
        // Pinned 200 survives, 400 is superseded by 800
        assert_eq!(mgr.slot_count(), 2);
        assert_eq!(mgr.slots[0].tokens.len(), 200);
        assert_eq!(mgr.slots[1].tokens.len(), 800);
    }

    #[test]
    fn test_eviction_fallback_when_protected_cannot_fit_with_new_slot() {
        let mut mgr = PrefixCacheManager::new(1000, 4);
        mgr.insert_ram_slot((0..300).collect(), None, dummy_snap(300, 500), false, false, None);
        let chosen_id = mgr.slots[0].id;

        let new_toks: Vec<i32> = (1000..1700).collect();
        mgr.insert_ram_slot(new_toks, None, dummy_snap(700, 700), false, false, Some(chosen_id));

        assert!(mgr.find_slot_by_id(chosen_id).is_none());
        assert_eq!(mgr.slot_count(), 1);
        assert_eq!(mgr.slots[0].tokens.len(), 700);
    }
}
