use qwen4_format::gguf::{GgufModel, GgufValue};
use std::collections::HashMap;

fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let bu = b as u8;
        if !bs.contains(&bu) {
            bs.push(bu);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::new();
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub merges: HashMap<(String, String), usize>,
    pub eos_id: i32,
    byte_dec: HashMap<char, u8>,
    byte_enc: HashMap<u8, char>,
}

impl BpeTokenizer {
    pub fn from_gguf(model: &GgufModel) -> Self {
        let mut vocab = Vec::new();
        let mut token_to_id = HashMap::new();
        if let Some(GgufValue::Array(arr)) = model.kv.get("tokenizer.ggml.tokens") {
            vocab.reserve(arr.len());
            for (i, v) in arr.iter().enumerate() {
                if let GgufValue::Str(s) = v {
                    token_to_id.insert(s.clone(), i as i32);
                    vocab.push(s.clone());
                } else {
                    vocab.push(String::new());
                }
            }
        }
        let mut merges = HashMap::new();
        if let Some(GgufValue::Array(arr)) = model.kv.get("tokenizer.ggml.merges") {
            merges.reserve(arr.len());
            for (rank, v) in arr.iter().enumerate() {
                if let GgufValue::Str(s) = v {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let eos_id = model.kv.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32()).unwrap_or(248044) as i32;
        let byte_dec = gpt2_unicode_to_byte();
        let byte_enc: HashMap<u8, char> = byte_dec.iter().map(|(&c, &b)| (b, c)).collect();
        Self { vocab, token_to_id, merges, eos_id, byte_dec, byte_enc }
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        if chunk.is_empty() { return; }
        let mut word: Vec<String> = chunk.as_bytes().iter()
            .map(|b| self.byte_enc[b].to_string())
            .collect();

        loop {
            if word.len() < 2 { break; }
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }

        for tok in word {
            if let Some(&id) = self.token_to_id.get(&tok) {
                out.push(id);
            }
        }
    }

    pub fn encode_greedy(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if rest.starts_with("<|") {
                if let Some(end) = rest.find("|>") {
                    let sp = &rest[..end + 2];
                    if let Some(&id) = self.token_to_id.get(sp) {
                        out.push(id);
                        rest = &rest[end + 2..];
                        continue;
                    }
                }
            }
            let next_sp = rest.find("<|").unwrap_or(rest.len());
            let chunk = &rest[..next_sp];
            // Split roughly on whitespace boundaries keeping leading space attached (GPT-2 style)
            let mut start = 0;
            let bytes = chunk.as_bytes();
            for i in 1..bytes.len() {
                if bytes[i] == b' ' || bytes[i] == b'\n' {
                    self.bpe_encode_chunk(&chunk[start..i], &mut out);
                    start = i;
                }
            }
            self.bpe_encode_chunk(&chunk[start..], &mut out);
            rest = &rest[next_sp..];
        }
        out
    }

    pub fn decode_tokens(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id >= 0 && (id as usize) < self.vocab.len() {
                let s = &self.vocab[id as usize];
                if s.starts_with("<|") && s.ends_with("|>") {
                    bytes.extend_from_slice(s.as_bytes());
                } else {
                    for ch in s.chars() {
                        if let Some(&b) = self.byte_dec.get(&ch) {
                            bytes.push(b);
                        } else {
                            let mut tmp = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
