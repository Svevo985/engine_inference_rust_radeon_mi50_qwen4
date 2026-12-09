use qwen4_core::engine::Qwen4Engine;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_format::gguf::GgufModel;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_http_request(conn: &mut TcpStream) -> Option<String> {
    let mut raw = Vec::with_capacity(65536);
    let mut tmp = [0u8; 8192];
    let mut header_end = None;
    let mut content_len = 0usize;

    loop {
        let n = conn.read(&mut tmp).ok()?;
        if n == 0 { break; }
        raw.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = String::from_utf8_lossy(&raw[..pos + 4]);
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if raw.len() >= he + content_len {
                break;
            }
        }
    }
    if raw.is_empty() { return None; }
    Some(String::from_utf8_lossy(&raw).into_owned())
}

fn extract_json_usize(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let idx = body.find(&pat)?;
    let rest = &body[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() { None } else { digits.parse().ok() }
}

fn unescape_json_str_at(s: &str) -> Option<(String, usize)> {
    let after = s.trim_start();
    let trim_off = s.len() - after.len();
    if !after.starts_with('"') { return None; }
    let mut out = String::new();
    let mut esc = false;
    let mut consumed = 1usize;
    for ch in after[1..].chars() {
        consumed += ch.len_utf8();
        if esc {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                _ => out.push(ch),
            }
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some((out, trim_off + consumed));
        } else {
            out.push(ch);
        }
    }
    None
}

fn build_chat_prompt(body: &str) -> String {
    let mut prompt = String::new();
    let mut off = 0usize;
    let mut cur_role = String::from("user");
    let mut saw_msg = false;

    while off < body.len() {
        let next_role = body[off..].find("\"role\"");
        let next_content = body[off..].find("\"content\"");
        match (next_role, next_content) {
            (Some(rr), Some(cc)) if rr < cc => {
                let idx = off + rr + 6;
                if let Some(colon) = body[idx..].find(':') {
                    if let Some((r, cons)) = unescape_json_str_at(&body[idx + colon + 1..]) {
                        cur_role = r;
                        off = idx + colon + 1 + cons;
                        continue;
                    }
                }
                off = idx;
            }
            (_, Some(cc)) => {
                let idx = off + cc + 9;
                if let Some(colon) = body[idx..].find(':') {
                    if let Some((content, cons)) = unescape_json_str_at(&body[idx + colon + 1..]) {
                        prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", cur_role, content));
                        saw_msg = true;
                        off = idx + colon + 1 + cons;
                        continue;
                    }
                }
                off = idx;
            }
            _ => break,
        }
    }

    if !saw_msg {
        let user_msg = extract_json_str(body, "prompt").unwrap_or_else(|| "Ciao".to_string());
        prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", user_msg));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn extract_json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let idx = body.find(&pat)?;
    let rest = &body[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') { return None; }
    let mut out = String::new();
    let mut esc = false;
    for ch in after[1..].chars() {
        if esc {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                _ => out.push(ch),
            }
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let max_ctx: usize = args.iter().position(|a| a == "--max-ctx")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(204_800);

    let gguf_path = Path::new("/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M/Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00001-of-00003.gguf");
    let mi50_path = Path::new("/home/vik985/Documenti/mi50-qwen4-rs/qwen4-obliterated-v4.mi50q");

    println!("[qwen4-server] Caricamento GGUF + .mi50q v4 (max_ctx={}) sulla MI50...", max_ctx);
    let t0 = Instant::now();
    let gguf = GgufModel::open(gguf_path)?;
    let tok = BpeTokenizer::from_gguf(&gguf);
    let mut engine = Qwen4Engine::load(&gguf, mi50_path, max_ctx)?;
    println!("[qwen4-server] Modello pronto in {:.2} s!", t0.elapsed().as_secs_f64());

    let snap_path = PathBuf::from("/tmp/qwen4_server_prefix.snap");
    let mut cached_tokens: Vec<i32> = Vec::new();
    let mut cached_next_tok: i32 = 0;

    let listener = TcpListener::bind("0.0.0.0:8085")?;
    println!("[qwen4-server] In ascolto su http://0.0.0.0:8085");

    for stream in listener.incoming() {
        let mut conn = match stream {
            Ok(c) => c,
            Err(_) => continue,
        };
        let req = match read_http_request(&mut conn) {
            Some(r) => r,
            None => continue,
        };
        let first_line = req.lines().next().unwrap_or("");

        if first_line.starts_with("GET /health") {
            let body = r#"{"status":"ok","engine":"mi50-qwen4-rs"}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
            let _ = conn.write_all(resp.as_bytes());
        } else if first_line.starts_with("GET /v1/models") {
            let body = r#"{"object":"list","data":[{"id":"qwen4-35b-a3b-mi50","object":"model"}]}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
            let _ = conn.write_all(resp.as_bytes());
        } else if first_line.starts_with("POST /v1/chat/completions") {
            let body_start = req.find("\r\n\r\n").map(|i| i + 4).unwrap_or(req.len());
            let body = &req[body_start..];
            let user_msg_unused = (); let _ = user_msg_unused;
            let is_stream = body.contains("\"stream\":true") || body.contains("\"stream\": true");
            let max_tokens = extract_json_usize(body, "max_tokens").unwrap_or(1024).min(max_ctx / 2);

            let prompt = build_chat_prompt(body);
            let prompt_tokens = tok.encode_greedy(&prompt);
            let prompt_len = prompt_tokens.len().min(max_ctx.saturating_sub(max_tokens + 1));
            let prompt_slice = &prompt_tokens[..prompt_len];

            let t_pre = Instant::now();
            let prefix_hit = !cached_tokens.is_empty()
                && prompt_slice.len() >= cached_tokens.len()
                && &prompt_slice[..cached_tokens.len()] == cached_tokens.as_slice()
                && snap_path.exists();

            let mut next_tok = if prefix_hit {
                let loaded = engine.load_context_snapshot(&snap_path)?;
                if loaded == prompt_slice.len() {
                    cached_next_tok
                } else {
                    engine.prefill_tokens(&prompt_slice[loaded..], loaded as i32)?
                }
            } else {
                engine.reset_state()?;
                engine.prefill_tokens(prompt_slice, 0)?
            };
            let pre_s = t_pre.elapsed().as_secs_f64();
            let mut pos = prompt_slice.len() as i32;

            if !prefix_hit && prompt_slice.len() >= 256 {
                if engine.save_context_snapshot(&snap_path, prompt_slice.len()).is_ok() {
                    cached_tokens = prompt_slice.to_vec();
                    cached_next_tok = next_tok;
                }
            }
            println!(
                "[qwen4-server] prefill {} tok in {:.3} s ({:.1} tok/s, prefix_hit={})",
                prompt_slice.len(), pre_s, prompt_slice.len() as f64 / pre_s.max(1e-6), prefix_hit
            );

            if is_stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                let _ = conn.write_all(hdr.as_bytes());
                for _ in 0..max_tokens {
                    if next_tok == 248046 || next_tok == 248044 { break; }
                    let piece = tok.decode_tokens(&[next_tok]);
                    let chunk = format!("data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n", json_escape(&piece));
                    if conn.write_all(chunk.as_bytes()).is_err() { break; }
                    next_tok = engine.forward_token(next_tok, pos)?;
                    pos += 1;
                }
                let _ = conn.write_all(b"data: [DONE]\n\n");
            } else {
                let mut out_ids = Vec::new();
                for _ in 0..max_tokens {
                    if next_tok == 248046 || next_tok == 248044 { break; }
                    out_ids.push(next_tok);
                    next_tok = engine.forward_token(next_tok, pos)?;
                    pos += 1;
                }
                let text = tok.decode_tokens(&out_ids);
                let resp_body = format!("{{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}]}}", json_escape(&text));
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", resp_body.len(), resp_body);
                let _ = conn.write_all(resp.as_bytes());
            }
        } else {
            let _ = conn.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
        }
    }
    Ok(())
}
