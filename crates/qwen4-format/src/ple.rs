use crate::gguf::GgufModel;
use crate::quants::{dequantize_row, ggml_type_block_size};
use std::sync::Mutex;

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
}

const HOT_CACHE_SLOTS: usize = 512; // 512 * 2048 * 4B = 4 MiB L3-resident N-gram cache (pre-faulted)

struct PleHotCache {
    keys: Vec<u64>,
    vals: Vec<f32>,
    stride: usize,
}

impl PleHotCache {
    fn new(stride: usize) -> Self {
        let mut vals = vec![0.0f32; HOT_CACHE_SLOTS * stride];
        for i in (0..vals.len()).step_by(1024) {
            vals[i] = 0.0;
        }
        Self {
            keys: vec![u64::MAX; HOT_CACHE_SLOTS],
            vals,
            stride,
        }
    }

    #[inline]
    fn hash_key(t0: i32, p1: i32, p2: i32) -> (u64, usize) {
        let mut h = (t0 as u32 as u64).wrapping_mul(0x9E3779B97F4A7C15);
        h ^= (p1 as u32 as u64).wrapping_mul(0xBF58476D1CE4E5B9);
        h ^= (p2 as u32 as u64).wrapping_mul(0x94D049BB133111EB);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58476D1CE4E5B9);
        h ^= h >> 27;
        let idx = (h as usize) & (HOT_CACHE_SLOTS - 1);
        // Reserve u64::MAX as empty sentinel
        let tag = if h == u64::MAX { u64::MAX - 1 } else { h };
        (tag, idx)
    }
}

pub struct PleEngine<'a> {
    table_bytes: &'a [u8],
    row_bytes: usize,
    ggml_type: u32,
    head_dim: usize,
    n_heads: usize,
    eos_token_id: i32,
    pub image_token_id: i32,
    multipliers: [u64; 3],
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    hot_cache: Mutex<PleHotCache>,
}

impl<'a> PleEngine<'a> {
    pub fn new(model: &'a GgufModel) -> Self {
        let info = model.tensors.get("per_layer_token_embd.weight")
            .expect("Missing per_layer_token_embd.weight");
        let head_dim = info.dims[0] as usize;
        let (eb, bb) = ggml_type_block_size(info.ggml_type);
        let row_bytes = (head_dim / eb) * bb;
        let table_bytes = model.tensor_bytes(info);

        let eos_token_id = model.kv.get("qwen4exp.ple.eos_token_id")
            .and_then(|v| v.as_u32()).unwrap_or(248044) as i32;
        let image_token_id = model.kv.get("qwen4exp.ple.image_token_id")
            .and_then(|v| v.as_u32()).unwrap_or(248056) as i32;
        let mults = model.kv.get("qwen4exp.ple.layer_multipliers")
            .and_then(|v| v.as_u64_array())
            .expect("Missing ple.layer_multipliers");
        let head_offsets = model.kv.get("qwen4exp.ple.head_offsets")
            .and_then(|v| v.as_u64_array())
            .expect("Missing ple.head_offsets");
        let head_vocab_sizes = model.kv.get("qwen4exp.ple.head_vocab_sizes")
            .and_then(|v| v.as_u64_array())
            .expect("Missing ple.head_vocab_sizes");

        let n_heads = head_offsets.len();

        Self {
            table_bytes,
            row_bytes,
            ggml_type: info.ggml_type,
            head_dim,
            n_heads,
            eos_token_id,
            image_token_id,
            multipliers: [mults[0], mults[1], mults[2]],
            head_offsets,
            head_vocab_sizes,
            hot_cache: Mutex::new(PleHotCache::new(n_heads * head_dim)),
        }
    }

    /// Calcola gli indici di riga PLE direttamente in un buffer fornito dal chiamante (zero allocazioni heap).
    pub fn compute_row_indices_into(&self, t0: i32, prev1: Option<i32>, prev2: Option<i32>, out: &mut [u32]) {
        assert!(out.len() >= self.n_heads);
        let mut ctx = [t0 as i64, self.eos_token_id as i64, self.eos_token_id as i64];
        let mut cut = false;
        for (s, prev) in [(1, prev1), (2, prev2)] {
            let t = match prev {
                Some(v) if !cut && v >= 0 && v != self.eos_token_id => v,
                _ => {
                    cut = true;
                    self.eos_token_id
                }
            };
            ctx[s] = t as i64;
        }

        let per_gram = self.n_heads / 2;
        let m = self.multipliers;
        let mixed2 = (ctx[0] as u64).wrapping_mul(m[0]) ^ (ctx[1] as u64).wrapping_mul(m[1]);
        let mixed3 = mixed2 ^ (ctx[2] as u64).wrapping_mul(m[2]);

        for g in 0..per_gram {
            let r = (mixed2 % self.head_vocab_sizes[g]) + self.head_offsets[g];
            out[g] = r as u32;
        }
        for g in 0..per_gram {
            let h = per_gram + g;
            let r = (mixed3 % self.head_vocab_sizes[h]) + self.head_offsets[h];
            out[h] = r as u32;
        }
    }

    pub fn compute_row_indices(&self, t0: i32, prev1: Option<i32>, prev2: Option<i32>) -> Vec<u32> {
        let mut out = vec![0u32; self.n_heads];
        self.compute_row_indices_into(t0, prev1, prev2, &mut out);
        out
    }

    #[inline]
    fn canonical_ngram(&self, t0: i32, prev1: Option<i32>, prev2: Option<i32>) -> (i32, i32, i32) {
        let mut cut = false;
        let p1 = match prev1 {
            Some(v) if !cut && v >= 0 && v != self.eos_token_id => v,
            _ => {
                cut = true;
                self.eos_token_id
            }
        };
        let p2 = match prev2 {
            Some(v) if !cut && v >= 0 && v != self.eos_token_id => v,
            _ => self.eos_token_id,
        };
        (t0, p1, p2)
    }

    /// T03 + T12.2: lookup PLE a zero allocazioni heap su stack [u32; 64] con hot-set RAM cache 128 MiB.
    pub fn lookup_f32(&self, t0: i32, prev1: Option<i32>, prev2: Option<i32>, out: &mut [f32]) {
        assert_eq!(out.len(), self.n_heads * self.head_dim);
        assert!(self.n_heads <= 64, "n_heads {} supera stack buffer 64", self.n_heads);
        let (c0, c1, c2) = self.canonical_ngram(t0, prev1, prev2);
        let (tag, slot) = PleHotCache::hash_key(c0, c1, c2);
        {
            let hc = self.hot_cache.lock().unwrap();
            if hc.keys[slot] == tag {
                let off = slot * hc.stride;
                out.copy_from_slice(&hc.vals[off..off + hc.stride]);
                return;
            }
        }
        let mut idxs = [0u32; 64];
        let slice = &mut idxs[..self.n_heads];
        self.compute_row_indices_into(t0, prev1, prev2, slice);
        #[cfg(target_os = "linux")]
        {
            const MADV_WILLNEED: i32 = 3;
            let base = self.table_bytes.as_ptr() as usize;
            for &row_idx in slice.iter() {
                let off = (row_idx as usize) * self.row_bytes;
                let ptr = base + off;
                let page_start = ptr & !4095usize;
                let page_end = (ptr + self.row_bytes + 4095) & !4095usize;
                unsafe {
                    madvise(page_start as *mut core::ffi::c_void, page_end - page_start, MADV_WILLNEED);
                }
            }
        }
        for h in 0..self.n_heads {
            let row_idx = idxs[h];
            let off = (row_idx as usize) * self.row_bytes;
            let src = &self.table_bytes[off..off + self.row_bytes];
            dequantize_row(src, self.ggml_type, &mut out[h * self.head_dim..(h + 1) * self.head_dim]);
        }
        if let Ok(mut hc) = self.hot_cache.try_lock() {
            hc.keys[slot] = tag;
            let stride = hc.stride;
            let off = slot * stride;
            hc.vals[off..off + stride].copy_from_slice(out);
        }
    }

    /// PATCH P6.1: Batch PLE lookup per B slot: emette tutti i B*n_heads madvise(MADV_WILLNEED)
    /// prima della lettura per sovrapporre i page fault NVMe mmap tra gli slot concorrenti.
    pub fn lookup_batch_f32(&self, queries: &[(i32, Option<i32>, Option<i32>)], out: &mut [f32]) {
        let per_slot = self.n_heads * self.head_dim;
        assert_eq!(out.len(), queries.len() * per_slot);
        assert!(self.n_heads <= 64);
        assert!(queries.len() <= 8);

        let mut all_idxs = [[0u32; 64]; 8];
        for (bi, &(t0, p1, p2)) in queries.iter().enumerate() {
            self.compute_row_indices_into(t0, p1, p2, &mut all_idxs[bi][..self.n_heads]);
        }

        #[cfg(target_os = "linux")]
        {
            const MADV_WILLNEED: i32 = 3;
            let base = self.table_bytes.as_ptr() as usize;
            for bi in 0..queries.len() {
                for h in 0..self.n_heads {
                    let row_idx = all_idxs[bi][h];
                    let off = (row_idx as usize) * self.row_bytes;
                    let ptr = base + off;
                    let page_start = ptr & !4095usize;
                    let page_end = (ptr + self.row_bytes + 4095) & !4095usize;
                    unsafe {
                        madvise(page_start as *mut core::ffi::c_void, page_end - page_start, MADV_WILLNEED);
                    }
                }
            }
        }

        for bi in 0..queries.len() {
            let slot_out = &mut out[bi * per_slot..(bi + 1) * per_slot];
            for h in 0..self.n_heads {
                let row_idx = all_idxs[bi][h];
                let off = (row_idx as usize) * self.row_bytes;
                let src = &self.table_bytes[off..off + self.row_bytes];
                dequantize_row(src, self.ggml_type, &mut slot_out[h * self.head_dim..(h + 1) * self.head_dim]);
            }
        }
    }
}

