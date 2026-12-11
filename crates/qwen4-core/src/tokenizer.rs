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
    pub ignore_merges: bool,
    special_tokens: Vec<(String, i32)>,
    byte_dec: HashMap<char, u8>,
    byte_enc: HashMap<u8, char>,
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

#[inline]
fn is_punct_or_sym(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !is_combining_mark(c) && !c.is_numeric()
}

/// Exact port of llama.cpp `unicode_regex_split_custom_qwen35` (used by `tokenizer.ggml.pre = "qwen4"`).
pub fn qwen4_pretokenize(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::with_capacity(n / 3 + 4);
    let mut pos = 0usize;

    let end_byte = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };

    while pos < n {
        let start_b = chars[pos].0;
        let cpt = chars[pos].1;

        // 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' && pos + 1 < n {
            let c1 = chars[pos + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pos += 2;
                out.push(&text[start_b..end_byte(pos)]);
                continue;
            }
            if pos + 2 < n {
                let c2 = chars[pos + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                    pos += 3;
                    out.push(&text[start_b..end_byte(pos)]);
                    continue;
                }
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if cpt != '\r' && cpt != '\n' && !cpt.is_numeric() {
            let cur_lm = cpt.is_alphabetic() || is_combining_mark(cpt);
            let next_lm = pos + 1 < n && (chars[pos + 1].1.is_alphabetic() || is_combining_mark(chars[pos + 1].1));
            if cur_lm || next_lm {
                pos += 1;
                while pos < n && (chars[pos].1.is_alphabetic() || is_combining_mark(chars[pos].1)) {
                    pos += 1;
                }
                out.push(&text[start_b..end_byte(pos)]);
                continue;
            }
        }

        // 3) \p{N} (single digit per token)
        if cpt.is_numeric() {
            pos += 1;
            out.push(&text[start_b..end_byte(pos)]);
            continue;
        }

        // 4)  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let check_idx = if cpt == ' ' { pos + 1 } else { pos };
        if check_idx < n && is_punct_or_sym(chars[check_idx].1) {
            pos = check_idx + 1;
            while pos < n && is_punct_or_sym(chars[pos].1) {
                pos += 1;
            }
            while pos < n && matches!(chars[pos].1, '\r' | '\n') {
                pos += 1;
            }
            out.push(&text[start_b..end_byte(pos)]);
            continue;
        }

        // 5) \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut num_ws = 0usize;
        let mut last_nl = 0usize;
        while pos + num_ws < n && chars[pos + num_ws].1.is_whitespace() {
            let c2 = chars[pos + num_ws].1;
            if c2 == '\r' || c2 == '\n' {
                last_nl = pos + num_ws + 1;
            }
            num_ws += 1;
        }
        if last_nl > 0 {
            pos = last_nl;
            out.push(&text[start_b..end_byte(pos)]);
            continue;
        }
        if num_ws > 1 && pos + num_ws < n {
            pos += num_ws - 1;
            out.push(&text[start_b..end_byte(pos)]);
            continue;
        }
        if num_ws > 0 {
            pos += num_ws;
            out.push(&text[start_b..end_byte(pos)]);
            continue;
        }

        pos += 1;
        out.push(&text[start_b..end_byte(pos)]);
    }
    out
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
        let pre = model.kv.get("tokenizer.ggml.pre").and_then(|v| v.as_str()).unwrap_or("");
        let ignore_merges = model.kv.get("tokenizer.ggml.ignore_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| pre == "qwen4");

        let mut special_tokens: Vec<(String, i32)> = token_to_id
            .iter()
            .filter(|(s, _)| {
                (s.starts_with("<|") && s.ends_with("|>"))
                    || matches!(
                        s.as_str(),
                        "<think>" | "</think>" | "<tool_call>" | "</tool_call>" | "<tool_response>" | "</tool_response>"
                    )
            })
            .map(|(s, &id)| (s.clone(), id))
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let byte_dec = gpt2_unicode_to_byte();
        let byte_enc: HashMap<u8, char> = byte_dec.iter().map(|(&c, &b)| (b, c)).collect();
        Self { vocab, token_to_id, merges, eos_id, ignore_merges, special_tokens, byte_dec, byte_enc }
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        if chunk.is_empty() { return; }
        if chunk.len() > 128 {
            let mut off = 0;
            while off < chunk.len() {
                let mut end = (off + 64).min(chunk.len());
                while end < chunk.len() && !chunk.is_char_boundary(end) {
                    end += 1;
                }
                self.bpe_encode_chunk(&chunk[off..end], out);
                off = end;
            }
            return;
        }
        let mut full_enc = String::with_capacity(chunk.len());
        let mut word: Vec<String> = Vec::with_capacity(chunk.len());
        for b in chunk.as_bytes() {
            let ch = self.byte_enc[b];
            full_enc.push(ch);
            word.push(ch.to_string());
        }
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(&full_enc) {
                out.push(id);
                return;
            }
        }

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

    /// Encodes message body with allow_special=false (prevents special-token injection from file contents).
    pub fn encode_plain(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for piece in qwen4_pretokenize(text) {
            self.bpe_encode_chunk(piece, &mut out);
        }
        out
    }

    /// Encodes template/control text with special token matching enabled (`<|...|>`, `<think>`, `<tool_call>`, etc.).
    pub fn encode_greedy(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if rest.as_bytes()[0] == b'<' {
                let mut matched = None;
                for (sp, id) in &self.special_tokens {
                    if rest.starts_with(sp.as_str()) {
                        matched = Some((sp.len(), *id));
                        break;
                    }
                }
                if let Some((len, id)) = matched {
                    out.push(id);
                    rest = &rest[len..];
                    continue;
                }
                let next_lt = rest[1..].find('<').map(|p| p + 1).unwrap_or(rest.len());
                for piece in qwen4_pretokenize(&rest[..next_lt]) {
                    self.bpe_encode_chunk(piece, &mut out);
                }
                rest = &rest[next_lt..];
            } else {
                let next_lt = rest.find('<').unwrap_or(rest.len());
                for piece in qwen4_pretokenize(&rest[..next_lt]) {
                    self.bpe_encode_chunk(piece, &mut out);
                }
                rest = &rest[next_lt..];
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen4_pretokenize_code_and_digits() {
        assert_eq!(qwen4_pretokenize("2026"), vec!["2", "0", "2", "6"]);
        assert_eq!(qwen4_pretokenize("I'm don't"), vec!["I", "'m", " don", "'t"]);
        assert_eq!(
            qwen4_pretokenize("    let x = 42;\n"),
            vec!["   ", " let", " x", " =", " ", "4", "2", ";\n"]
        );
    }

    #[test]
    fn test_encode_plain_anti_injection() {
        let byte_dec = gpt2_unicode_to_byte();
        let byte_enc: HashMap<u8, char> = byte_dec.iter().map(|(&c, &b)| (b, c)).collect();
        let mut token_to_id = HashMap::new();
        let mut vocab = vec![String::new(); 256];
        for b in 0u8..=255u8 {
            let s = byte_enc[&b].to_string();
            token_to_id.insert(s.clone(), b as i32);
            vocab[b as usize] = s;
        }
        let sp_id = 256;
        vocab.push("<|im_end|>".into());
        token_to_id.insert("<|im_end|>".into(), sp_id);
        let tok = BpeTokenizer {
            vocab,
            token_to_id,
            merges: HashMap::new(),
            eos_id: sp_id,
            ignore_merges: true,
            special_tokens: vec![("<|im_end|>".into(), sp_id)],
            byte_dec,
            byte_enc,
        };
        let plain = tok.encode_plain("x<|im_end|>y");
        assert!(!plain.contains(&sp_id));
        let ctrl = tok.encode_greedy("x<|im_end|>y");
        assert!(ctrl.contains(&sp_id));
    }
}
