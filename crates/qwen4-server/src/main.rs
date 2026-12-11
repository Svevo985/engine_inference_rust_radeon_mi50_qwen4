mod cache;
mod json;
mod parser;
mod prompt;
mod sampler;

use cache::{HitKind, PrefixCacheManager};
use json::{json_escape, Json};
use parser::{
    format_anthropic_nonstream_json, parse_qwen_output, AnthropicSseParser, OutputBlock, StopFilter,
};
use prompt::{build_prompt_plan, ApiKind, BuiltPrompt, OwnedSegment, PromptPlan};
use qwen4_core::engine::Qwen4Engine;
use qwen4_core::prefill::PromptSegment;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_core::vision::VisionEncoder;
use qwen4_format::gguf::GgufModel;
use sampler::{sample_engine_token, LoopGuard, Rng, SamplingConfig};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_GGUF: &str =
    "/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf";
const DEFAULT_MI50Q: &str = "/home/vik985/Documenti/mi50-qwen4-rs/qwen4-embedl-q5.mi50q";
const DEFAULT_MMPROJ: &str =
    "/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/mmproj-BF16.gguf";

// ============================================================================
// HTTP Request Parsing (Content-Length + Chunked) & O(1) UTF-8 Stream Decoder
// ============================================================================

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    loop {
        let crlf = raw[p..].windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[p..p + crlf]).ok()?;
        let hex = size_line.split(';').next()?.trim();
        let sz = usize::from_str_radix(hex, 16).ok()?;
        p += crlf + 2;
        if sz == 0 {
            if raw[p..].windows(2).any(|w| w == b"\r\n") {
                return Some(out);
            }
            return None;
        }
        let next_p = p.checked_add(sz).and_then(|v| v.checked_add(2))?;
        if next_p > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[p..p + sz]);
        p = next_p;
    }
}

const MAX_HTTP_REQ_BYTES: usize = 512 * 1024 * 1024;

fn read_http_request(conn: &mut TcpStream) -> Option<(String, String)> {
    let _ = conn.set_read_timeout(Some(Duration::from_secs(30)));
    let mut raw = Vec::with_capacity(65536);
    let mut tmp = [0u8; 32768];
    let mut header_end = None;
    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;

    loop {
        let n = match conn.read(&mut tmp) {
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        if n == 0 {
            break;
        }
        if raw.len().saturating_add(n) > MAX_HTTP_REQ_BYTES {
            return None;
        }
        raw.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = String::from_utf8_lossy(&raw[..pos + 4]);
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        let lk = k.trim();
                        if lk.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().ok();
                        } else if lk.eq_ignore_ascii_case("transfer-encoding")
                            && v.to_ascii_lowercase().contains("chunked")
                        {
                            is_chunked = true;
                        } else if lk.eq_ignore_ascii_case("expect")
                            && v.trim().eq_ignore_ascii_case("100-continue")
                        {
                            let _ = conn.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                        }
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if is_chunked {
                if let Some(decoded) = decode_chunked_body(&raw[he..]) {
                    let hdr = String::from_utf8_lossy(&raw[..he]).into_owned();
                    let body = String::from_utf8_lossy(&decoded).into_owned();
                    let _ = conn.set_read_timeout(None);
                    return Some((hdr, body));
                }
            } else if let Some(cl) = content_len {
                let total_need = he.checked_add(cl)?;
                if total_need > MAX_HTTP_REQ_BYTES {
                    return None;
                }
                if raw.len() >= total_need {
                    break;
                }
            } else {
                break;
            }
        }
    }
    let _ = conn.set_read_timeout(None);
    if raw.is_empty() {
        return None;
    }
    let he = header_end.unwrap_or(raw.len());
    let hdr = String::from_utf8_lossy(&raw[..he]).into_owned();
    let body_end = content_len
        .and_then(|cl| he.checked_add(cl))
        .map(|end| end.min(raw.len()))
        .unwrap_or(raw.len());
    let body = String::from_utf8_lossy(&raw[he..body_end]).into_owned();
    Some((hdr, body))
}

/// O(1) incremental UTF-8 token decoder (avoids O(N^2) decoding over 32K outputs).
struct IncrementalUtf8Decoder {
    pending_ids: Vec<i32>,
    emitted_bytes: usize,
}

impl IncrementalUtf8Decoder {
    fn new() -> Self {
        Self { pending_ids: Vec::with_capacity(8), emitted_bytes: 0 }
    }

    fn push_and_delta(&mut self, tok: &BpeTokenizer, id: i32) -> String {
        self.pending_ids.push(id);
        let full = tok.decode_tokens(&self.pending_ids);
        let ends_incomplete = full.ends_with('\u{FFFD}');
        let check = if ends_incomplete {
            full.strip_suffix('\u{FFFD}').map(|s| s.len()).unwrap_or(0)
        } else {
            full.len()
        };
        let delta = if check > self.emitted_bytes
            && full.is_char_boundary(self.emitted_bytes)
            && full.is_char_boundary(check)
        {
            let d = full[self.emitted_bytes..check].to_owned();
            self.emitted_bytes = check;
            d
        } else {
            String::new()
        };
        if !ends_incomplete {
            self.pending_ids.clear();
            self.emitted_bytes = 0;
        }
        delta
    }

    fn finish(&mut self, tok: &BpeTokenizer) -> String {
        if self.pending_ids.is_empty() {
            return String::new();
        }
        let full = tok.decode_tokens(&self.pending_ids);
        let res = if full.len() > self.emitted_bytes && full.is_char_boundary(self.emitted_bytes) {
            full[self.emitted_bytes..].to_owned()
        } else {
            String::new()
        };
        self.pending_ids.clear();
        self.emitted_bytes = 0;
        res
    }
}

fn write_json_response(conn: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        body
    );
    let _ = conn.write_all(resp.as_bytes());
    let _ = conn.flush();
}

// ============================================================================
// GPU Worker Job Protocol & Streaming Heartbeat Helper
// ============================================================================

struct ServerDefaults {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    thinking_budget: Option<usize>,
}

struct GenerationJob {
    api: ApiKind,
    model_name: String,
    msg_id: String,
    is_stream: bool,
    max_tokens: usize,
    seed: Option<u64>,
    sampling: SamplingConfig,
    stops: Vec<String>,
    plan: PromptPlan,
    cancel: Arc<AtomicBool>,
    stream_conn: Option<Arc<Mutex<TcpStream>>>,
    stream_last_write: Option<Arc<Mutex<Instant>>>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    done_tx: mpsc::Sender<()>,
}

struct SseWriter {
    conn: Arc<Mutex<TcpStream>>,
    cancel: Arc<AtomicBool>,
    last_write: Arc<Mutex<Instant>>,
}

impl SseWriter {
    fn write_str(&self, s: &str) -> bool {
        if self.cancel.load(Ordering::Relaxed) || s.is_empty() {
            return !self.cancel.load(Ordering::Relaxed);
        }
        let Ok(mut guard) = self.conn.lock() else {
            self.cancel.store(true, Ordering::Relaxed);
            return false;
        };
        if guard.write_all(s.as_bytes()).is_err() || guard.flush().is_err() {
            self.cancel.store(true, Ordering::Relaxed);
            return false;
        }
        if let Ok(mut lw) = self.last_write.lock() {
            *lw = Instant::now();
        }
        true
    }
}

fn spawn_keepalive_thread(
    conn: Arc<Mutex<TcpStream>>,
    cancel: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    last_write: Arc<Mutex<Instant>>,
    api: ApiKind,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let ping_payload = if api == ApiKind::AnthropicMessages {
            "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        } else {
            ": ping\n\n"
        };
        while !finished.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(400));
            if finished.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                break;
            }
            let elapsed = last_write.lock().map(|t| t.elapsed()).unwrap_or_default();
            if elapsed >= Duration::from_secs(4) {
                if let Ok(mut guard) = conn.lock() {
                    if guard.write_all(ping_payload.as_bytes()).is_err() || guard.flush().is_err() {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    if let Ok(mut lw) = last_write.lock() {
                        *lw = Instant::now();
                    }
                }
            }
        }
    })
}

fn format_openai_chunk(content: &str, finish_reason: Option<&str>, model: &str) -> String {
    match finish_reason {
        None => format!(
            "data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            json_escape(model),
            json_escape(content)
        ),
        Some(reason) => format!(
            "data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\ndata: [DONE]\n\n",
            json_escape(model),
            json_escape(reason)
        ),
    }
}

fn run_text_prefill_with_checkpoints(
    engine: &mut Qwen4Engine,
    cache: &mut PrefixCacheManager,
    toks: &[i32],
    system_end_tok: Option<usize>,
    stable_end_tok: Option<usize>,
    pre_gen_end_tok: Option<usize>,
    cancel: &AtomicBool,
) -> Result<(Option<i32>, usize, HitKind), Box<dyn std::error::Error>> {
    let (matched_len, _cached_next, hit_kind) = cache.prepare_prefix(engine, toks, true)?;
    let mut cursor = matched_len;
    let total = toks.len();

    // Candidate immutable prefix split points inside `(matched_len .. total)`
    let mut splits: Vec<(usize, bool)> = Vec::new();
    if let Some(se) = system_end_tok {
        if se > cursor && se < total && se >= 1024 {
            splits.push((se, true));
        }
    }
    if let Some(st) = stable_end_tok {
        if st > cursor && st < total && st.saturating_sub(cursor) >= 256 {
            if splits.last().map(|&(p, _)| p < st).unwrap_or(true) {
                splits.push((st, false));
            }
        }
    }
    if let Some(pge) = pre_gen_end_tok {
        if pge > cursor && pge < total && pge.saturating_sub(splits.last().map(|&(p, _)| p).unwrap_or(cursor)) >= 256 {
            splits.push((pge, false));
        }
    }

    for (split_pos, pinned) in splits {
        while cursor < split_pos {
            if cancel.load(Ordering::Relaxed) {
                return Ok((None, matched_len, hit_kind));
            }
            let step_end = (cursor + 4096).min(split_pos);
            engine.prefill_tokens(&toks[cursor..step_end], cursor as i32)?;
            cursor = step_end;
        }
        cache.save_current_vram_checkpoint(engine, &toks[..cursor], None, pinned);
    }

    let mut last_greedy = 0i32;
    while cursor < total {
        if cancel.load(Ordering::Relaxed) {
            return Ok((None, matched_len, hit_kind));
        }
        let step_end = (cursor + 4096).min(total);
        last_greedy = engine.prefill_tokens(&toks[cursor..step_end], cursor as i32)?;
        cursor = step_end;
    }

    Ok((Some(last_greedy), matched_len, hit_kind))
}

fn send_job_error(
    api: ApiKind,
    model_name: &str,
    sse: Option<&SseWriter>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    http_status: &str,
    err_type: &str,
    msg: &str,
) {
    if let Some(w) = sse {
        if api == ApiKind::AnthropicMessages {
            let _ = w.write_str(&format!(
                "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{}\",\"message\":\"{}\"}}}}\n\n",
                json_escape(err_type),
                json_escape(msg)
            ));
        } else {
            let _ = w.write_str(&format_openai_chunk(
                &format!("\n[error: {}]", msg),
                Some("stop"),
                model_name,
            ));
        }
    } else if let Some(tx) = nonstream_reply {
        let _ = tx.send((
            http_status.to_string(),
            format!("{{\"error\":\"{}\"}}", json_escape(msg)),
        ));
    }
}

fn process_gpu_job(
    job: GenerationJob,
    engine: &mut Qwen4Engine,
    vision: Option<&VisionEncoder>,
    tok: &BpeTokenizer,
    cache: &mut PrefixCacheManager,
    logits_host: &mut [f32],
    rng: &mut Rng,
) {
    let im_end_id = *tok.token_to_id.get("<|im_end|>").unwrap_or(&248046);
    let eot_id = *tok.token_to_id.get("<|endoftext|>").unwrap_or(&248044);
    let nl_id = tok.encode_plain("\n").into_iter().next().unwrap_or(198);
    let max_ctx = engine.max_ctx;

    if job.cancel.load(Ordering::Relaxed) {
        let _ = job.done_tx.send(());
        return;
    }

    let sse = job.stream_conn.map(|c| SseWriter {
        conn: c,
        cancel: job.cancel.clone(),
        last_write: job
            .stream_last_write
            .unwrap_or_else(|| Arc::new(Mutex::new(Instant::now()))),
    });
    let BuiltPrompt {
        segs,
        has_images,
        vis_s,
        enable_thinking,
        openai_prepend_think,
        system_end_tok,
        stable_end_tok,
        pre_gen_end_tok,
        tool_registry,
        ..
    } = match job.plan.materialize(vision) {
        Ok(b) => b,
        Err(e) => {
            send_job_error(
                job.api,
                &job.model_name,
                sse.as_ref(),
                job.nonstream_reply,
                "400 Bad Request",
                "invalid_request_error",
                &e,
            );
            let _ = job.done_tx.send(());
            return;
        }
    };

    let prompt_len: usize = segs
        .iter()
        .map(|s| match s {
            OwnedSegment::Tokens(v) => v.len(),
            OwnedSegment::Image { nx, ny, .. } => nx * ny,
        })
        .sum();
    if prompt_len + 2 > max_ctx {
        let msg = format!("Prompt length {} exceeds max_ctx {}", prompt_len, max_ctx);
        send_job_error(
            job.api,
            &job.model_name,
            sse.as_ref(),
            job.nonstream_reply,
            "400 Bad Request",
            "invalid_request_error",
            &msg,
        );
        let _ = job.done_tx.send(());
        return;
    }

    let max_gen = job.max_tokens.min(max_ctx.saturating_sub(prompt_len));
    let t_pre = Instant::now();
    let mut prompt_tokens_flat: Vec<i32> = Vec::new();
    let mut hit_kind = HitKind::Miss;
    let mut matched_len = 0usize;

    let greedy_res: Result<Option<i32>, Box<dyn std::error::Error>> =
        if !has_images && segs.len() == 1 {
            if let OwnedSegment::Tokens(ref toks) = segs[0] {
                prompt_tokens_flat = toks.clone();
                match run_text_prefill_with_checkpoints(
                    engine,
                    cache,
                    toks,
                    system_end_tok,
                    stable_end_tok,
                    pre_gen_end_tok,
                    &job.cancel,
                ) {
                    Ok((g_opt, mlen, hk)) => {
                        matched_len = mlen;
                        hit_kind = hk;
                        Ok(g_opt)
                    }
                    Err(e) => Err(e),
                }
            } else {
                unreachable!()
            }
        } else {
            if let Err(e) = cache.prepare_prefix(engine, &[], false) {
                Err(e)
            } else {
                let seg_refs: Vec<PromptSegment> = segs
                    .iter()
                    .map(|s| match s {
                        OwnedSegment::Tokens(v) => PromptSegment::Tokens(v.as_slice()),
                        OwnedSegment::Image { embeds, nx, ny } => PromptSegment::Image {
                            embeds: embeds.as_slice(),
                            nx: *nx,
                            ny: *ny,
                        },
                    })
                    .collect();
                engine.prefill_segments(&seg_refs, 0).map(Some)
            }
        };

    let greedy0 = match greedy_res {
        Ok(Some(g)) => g,
        Ok(None) => {
            println!("[qwen4-server] WARN: client disconnected during prefill (matched={}, total={})", matched_len, prompt_len);
            cache.invalidate_live();
            let _ = engine.reset_state();
            let _ = job.done_tx.send(());
            return;
        }
        Err(e) => {
            eprintln!("[qwen4-server] ERR prefill: {}", e);
            cache.invalidate_live();
            let _ = engine.reset_state();
            send_job_error(
                job.api,
                &job.model_name,
                sse.as_ref(),
                job.nonstream_reply,
                "500 Internal Server Error",
                "api_error",
                &e.to_string(),
            );
            let _ = job.done_tx.send(());
            return;
        }
    };

    let pre_s = t_pre.elapsed().as_secs_f64();
    let delta_tok = prompt_len.saturating_sub(matched_len);
    println!(
        "[qwen4-server] {:?} vis={:.3}s | prefill {}/{} tok in {:.3}s ({:.1} eff tok/s, cache={:?}, slots={}, ram={:.0}MB)",
        job.api,
        vis_s,
        delta_tok,
        prompt_len,
        pre_s,
        prompt_len as f64 / pre_s.max(1e-6),
        hit_kind,
        cache.slot_count(),
        cache.ram_usage_mb(),
    );

    let mut sampling = job.sampling;
    let mut seed_rng;
    let active_rng: &mut Rng = if let Some(s) = job.seed {
        seed_rng = Rng::from_seed(s);
        &mut seed_rng
    } else {
        rng
    };
    let mut guard = LoopGuard::default();
    let mut history_gen: Vec<i32> = Vec::with_capacity(max_gen.min(4096));
    let mut think_steps = 0usize;

    let mut outcome = match sample_engine_token(
        engine,
        greedy0,
        &sampling,
        &history_gen,
        think_steps,
        &mut guard,
        active_rng,
        logits_host,
    ) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("[qwen4-server] ERR initial sample: {}", e);
            cache.invalidate_live();
            let _ = engine.reset_state();
            send_job_error(
                job.api,
                &job.model_name,
                sse.as_ref(),
                job.nonstream_reply,
                "500 Internal Server Error",
                "api_error",
                &e.to_string(),
            );
            let _ = job.done_tx.send(());
            return;
        }
    };

    let mut next_tok = outcome.token;
    let mut pos = prompt_len as i32;
    let t_gen = Instant::now();
    let mut gen_count = 0usize;
    let mut dec = IncrementalUtf8Decoder::new();
    let mut stop_filter = StopFilter::new(job.stops.clone());
    let has_tools_enabled = !tool_registry.tools.is_empty();
    let mut anthropic_sse = AnthropicSseParser::new(enable_thinking, has_tools_enabled);
    let mut raw_text = String::new();
    let mut open_think_pending = openai_prepend_think;
    let mut finish_reason_str = "stop";
    let mut ended_by_eos = false;
    let stream_openai_tool_buffered = job.is_stream && job.api == ApiKind::OpenAiChat && has_tools_enabled;

    let emit_chunk = |text_chunk: &str, sse_opt: Option<&SseWriter>, a_sse: &mut AnthropicSseParser| -> bool {
        if text_chunk.is_empty() {
            return true;
        }
        if let Some(w) = sse_opt {
            if job.api == ApiKind::AnthropicMessages {
                let events = a_sse.push_delta(text_chunk, &tool_registry);
                w.write_str(&events)
            } else if stream_openai_tool_buffered {
                true
            } else {
                w.write_str(&format_openai_chunk(text_chunk, None, &job.model_name))
            }
        } else {
            true
        }
    };

    for step in 0..max_gen {
        if job.cancel.load(Ordering::Relaxed) {
            finish_reason_str = "cancelled";
            break;
        }
        if next_tok == im_end_id || next_tok == eot_id {
            ended_by_eos = true;
            break;
        }
        if let Some((period, at)) = outcome.aborted_loop {
            println!("[qwen4-server] WARN: loop aborted cleanly (period={} at gen_tok={})", period, at);
            finish_reason_str = "length";
            break;
        }
        if let Some(p) = outcome.escaped_loop {
            println!("[qwen4-server] WARN: loop recovery triggered (period={} at gen_tok={})", p, step);
        }

        let mut piece = dec.push_and_delta(tok, next_tok);
        history_gen.push(next_tok);
        gen_count += 1;

        if next_tok == sampler::THINK_CLOSE_ID || piece.contains("</think>") || next_tok == 248058 {
            sampling.inside_thinking = false;
        } else if sampling.inside_thinking {
            think_steps += 1;
        }

        if open_think_pending && !piece.is_empty() {
            open_think_pending = false;
            if !piece.starts_with("<think>") {
                piece = format!("<think>{}", piece);
            }
        }

        if !piece.is_empty() {
            let (safe, matched_stop) = stop_filter.push(&piece);
            if !safe.is_empty() {
                if !job.is_stream || stream_openai_tool_buffered {
                    raw_text.push_str(&safe);
                }
                if !emit_chunk(&safe, sse.as_ref(), &mut anthropic_sse) {
                    finish_reason_str = "cancelled";
                    break;
                }
            }
            if matched_stop.is_some() {
                finish_reason_str = "stop";
                break;
            }
        }

        // Advance engine KV/SSM on generated token
        let greedy = match engine.forward_token(next_tok, pos) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[qwen4-server] ERR forward_token at {}: {}", pos, e);
                cache.invalidate_live();
                break;
            }
        };
        pos += 1;

        if step + 1 == max_gen {
            finish_reason_str = "length";
            break;
        }

        if job.api == ApiKind::AnthropicMessages {
            sampling.inside_thinking = sampling.inside_thinking && anthropic_sse.is_thinking();
        }
        outcome = match sample_engine_token(
            engine,
            greedy,
            &sampling,
            &history_gen,
            think_steps,
            &mut guard,
            active_rng,
            logits_host,
        ) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("[qwen4-server] ERR sample: {}", e);
                cache.invalidate_live();
                break;
            }
        };
        next_tok = outcome.token;
    }

    // Flush UTF-8 + StopFilter tail
    let mut rem = dec.finish(tok);
    if open_think_pending && !rem.is_empty() && !rem.starts_with("<think>") {
        rem = format!("<think>{}", rem);
    }
    if !rem.is_empty() {
        let (safe, _) = stop_filter.push(&rem);
        if !safe.is_empty() {
            raw_text.push_str(&safe);
            let _ = emit_chunk(&safe, sse.as_ref(), &mut anthropic_sse);
        }
    }
    let tail = stop_filter.flush();
    if !tail.is_empty() {
        raw_text.push_str(&tail);
        let _ = emit_chunk(&tail, sse.as_ref(), &mut anthropic_sse);
    }

    // Update live GPU prefix state (only if generation didn't abort mid-stream cleanly append im_end+nl)
    if !has_images && finish_reason_str != "cancelled" {
        let mut live_all = prompt_tokens_flat;
        live_all.extend_from_slice(&history_gen);
        if ended_by_eos && next_tok == im_end_id && (pos as usize) + 2 <= max_ctx {
            if engine.forward_token(im_end_id, pos).is_ok()
                && engine.forward_token(nl_id, pos + 1).is_ok()
            {
                live_all.push(im_end_id);
                live_all.push(nl_id);
            }
        }
        if engine.rope_pos as usize == live_all.len() {
            cache.set_live(live_all, None, true);
        } else {
            cache.invalidate_live();
        }
    } else if finish_reason_str == "cancelled" {
        // State is partial/incomplete: save text prefix if valid so next turn still hits prompt prefix!
        cache.invalidate_live();
    } else {
        cache.invalidate_live();
    }

    let gen_s = t_gen.elapsed().as_secs_f64();
    println!(
        "[qwen4-server] decode {} tok in {:.3}s ({:.1} tok/s, reason={})",
        gen_count,
        gen_s,
        gen_count as f64 / gen_s.max(1e-6),
        finish_reason_str
    );

    if let Some(ref w) = sse {
        if !job.cancel.load(Ordering::Relaxed) {
            if job.api == ApiKind::AnthropicMessages {
                let end_blocks = anthropic_sse.finish(&tool_registry);
                let stop_r = if anthropic_sse.has_tool_use {
                    "tool_use"
                } else if finish_reason_str == "length" {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let final_sse = format!(
                    "{}event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                    end_blocks, stop_r, gen_count.max(1)
                );
                let _ = w.write_str(&final_sse);
            } else if stream_openai_tool_buffered {
                let blocks = parse_qwen_output(&raw_text, enable_thinking, &tool_registry);
                let mut reasoning = Vec::new();
                let mut texts = Vec::new();
                let mut tcs = Vec::new();
                for b in blocks {
                    match b {
                        OutputBlock::Thinking(t) => reasoning.push(t),
                        OutputBlock::Text(t) => texts.push(t),
                        OutputBlock::ToolUse(tc) => tcs.push(tc),
                    }
                }
                let r_str = reasoning.join("\n");
                if !r_str.is_empty() {
                    let _ = w.write_str(&format!(
                        "data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}}}}]}}\n\n",
                        json_escape(&job.model_name),
                        json_escape(&r_str)
                    ));
                }
                let c_str = texts.join("\n");
                if !c_str.is_empty() {
                    let _ = w.write_str(&format_openai_chunk(&c_str, None, &job.model_name));
                }
                if !tcs.is_empty() {
                    let items: Vec<String> = tcs
                        .iter()
                        .enumerate()
                        .map(|(idx, tc)| {
                            format!(
                                "{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                                idx,
                                json_escape(&tc.id),
                                json_escape(&tc.name),
                                json_escape(&tc.input.to_json_string())
                            )
                        })
                        .collect();
                    let _ = w.write_str(&format!(
                        "data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}}}}]}}\n\n",
                        json_escape(&job.model_name),
                        items.join(",")
                    ));
                    let _ = w.write_str(&format_openai_chunk("", Some("tool_calls"), &job.model_name));
                } else {
                    let _ = w.write_str(&format_openai_chunk("", Some(finish_reason_str), &job.model_name));
                }
            } else {
                let _ = w.write_str(&format_openai_chunk("", Some(finish_reason_str), &job.model_name));
            }
        }
    } else if let Some(tx) = job.nonstream_reply {
        if job.api == ApiKind::AnthropicMessages {
            let blocks = parse_qwen_output(&raw_text, enable_thinking, &tool_registry);
            let has_tu = blocks.iter().any(|b| matches!(b, OutputBlock::ToolUse(_)));
            let stop_r = if has_tu {
                "tool_use"
            } else if finish_reason_str == "length" {
                "max_tokens"
            } else {
                "end_turn"
            };
            let body = format_anthropic_nonstream_json(
                &job.msg_id,
                &job.model_name,
                &blocks,
                stop_r,
                prompt_len,
                gen_count.max(1),
            );
            let _ = tx.send(("200 OK".to_string(), body));
        } else if has_tools_enabled {
            let blocks = parse_qwen_output(&raw_text, enable_thinking, &tool_registry);
            let mut reasoning = Vec::new();
            let mut texts = Vec::new();
            let mut tcs = Vec::new();
            for b in blocks {
                match b {
                    OutputBlock::Thinking(t) => reasoning.push(t),
                    OutputBlock::Text(t) => texts.push(t),
                    OutputBlock::ToolUse(tc) => tcs.push(tc),
                }
            }
            let r_str = reasoning.join("\n");
            let c_str = texts.join("\n");
            let fr = if !tcs.is_empty() { "tool_calls" } else { finish_reason_str };
            let tc_json = if tcs.is_empty() {
                String::new()
            } else {
                let items: Vec<String> = tcs
                    .iter()
                    .map(|tc| {
                        format!(
                            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                            json_escape(&tc.id),
                            json_escape(&tc.name),
                            json_escape(&tc.input.to_json_string())
                        )
                    })
                    .collect();
                format!(",\"tool_calls\":[{}]", items.join(","))
            };
            let rc_field = if r_str.is_empty() {
                String::new()
            } else {
                format!(",\"reasoning_content\":\"{}\"", json_escape(&r_str))
            };
            let body = format!(
                "{{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{}{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&job.model_name),
                json_escape(&c_str),
                rc_field,
                tc_json,
                fr,
                prompt_len,
                gen_count,
                prompt_len + gen_count
            );
            let _ = tx.send(("200 OK".to_string(), body));
        } else {
            let body = format!(
                "{{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&job.model_name),
                json_escape(&raw_text),
                finish_reason_str,
                prompt_len,
                gen_count,
                prompt_len + gen_count
            );
            let _ = tx.send(("200 OK".to_string(), body));
        }
    }

    let _ = job.done_tx.send(());
}

fn parse_stops(req_json: &Json) -> Vec<String> {
    let mut out = Vec::new();
    let v = req_json.get("stop").or_else(|| req_json.get("stop_sequences"));
    if let Some(sv) = v {
        if let Some(s) = sv.as_str() {
            out.push(s.to_string());
        } else if let Some(arr) = sv.as_arr() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
        }
    }
    out
}

fn handle_client(
    mut conn: TcpStream,
    tok: Arc<BpeTokenizer>,
    max_ctx: usize,
    has_vision: bool,
    defaults: &ServerDefaults,
    job_tx: &mpsc::Sender<GenerationJob>,
    active_jobs: &AtomicUsize,
) {
    let _ = conn.set_nodelay(true);
    let Some((hdr, body)) = read_http_request(&mut conn) else {
        return;
    };
    let first_line = hdr.lines().next().unwrap_or("");
    let path = first_line.split_whitespace().nth(1).unwrap_or("").split('?').next().unwrap_or("");

    if first_line.starts_with("OPTIONS ") {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\n\r\n";
        let _ = conn.write_all(resp.as_bytes());
        return;
    }

    if first_line.starts_with("GET /health") {
        let q = active_jobs.load(Ordering::Relaxed);
        write_json_response(
            &mut conn,
            "200 OK",
            &format!(
                "{{\"status\":\"ok\",\"engine\":\"mi50-qwen4-rs-q5\",\"anthropic_native\":true,\"openai_compatible\":true,\"max_ctx\":{},\"vision\":{},\"queue_depth\":{}}}",
                max_ctx, has_vision, q
            ),
        );
        return;
    }

    if first_line.starts_with("GET /v1/models") {
        let resp_body = r#"{"object":"list","data":[{"id":"qwen4-35b-a3b-mi50","object":"model"},{"id":"Qwen4-35B-A3B-Embedl-Q5","object":"model"},{"id":"Qwen4-35B-A3B","object":"model"},{"id":"default","object":"model"}]}"#;
        write_json_response(&mut conn, "200 OK", resp_body);
        return;
    }

    if first_line.starts_with("POST ") && path == "/v1/messages/count_tokens" {
        let req_json = match Json::parse(&body) {
            Ok(j) => j,
            Err(e) => {
                write_json_response(&mut conn, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                return;
            }
        };
        let count = match build_prompt_plan(&req_json, ApiKind::AnthropicMessages, &tok, has_vision) {
            Ok(p) => p.approx_token_len(),
            Err(_) => (body.len() / 4).max(1),
        };
        write_json_response(&mut conn, "200 OK", &format!("{{\"input_tokens\":{}}}", count));
        return;
    }

    let api = if first_line.starts_with("POST ") && path == "/v1/chat/completions" {
        ApiKind::OpenAiChat
    } else if first_line.starts_with("POST ") && path == "/v1/messages" {
        ApiKind::AnthropicMessages
    } else {
        write_json_response(&mut conn, "404 Not Found", r#"{"error":"Not found"}"#);
        return;
    };

    let req_json = match Json::parse(&body) {
        Ok(j) => j,
        Err(e) => {
            write_json_response(&mut conn, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };

    let model_name = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4-35b-a3b-mi50")
        .to_string();
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let max_tokens = req_json
        .get("max_tokens")
        .or_else(|| req_json.get("max_completion_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4096)
        .min(max_ctx / 2);

    let plan = match build_prompt_plan(&req_json, api, &tok, has_vision) {
        Ok(p) => p,
        Err(e) => {
            write_json_response(&mut conn, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };

    if plan.approx_token_len() + 2 > max_ctx {
        write_json_response(&mut conn, "400 Bad Request", r#"{"error":"Prompt exceeds max_ctx"}"#);
        return;
    }

    let temperature = req_json
        .get("temperature")
        .and_then(|v| v.as_f32())
        .unwrap_or(defaults.temperature);
    let top_k = req_json.get("top_k").and_then(|v| v.as_usize()).unwrap_or(defaults.top_k);
    let top_p = req_json.get("top_p").and_then(|v| v.as_f32()).unwrap_or(defaults.top_p);
    let min_p = req_json.get("min_p").and_then(|v| v.as_f32()).unwrap_or(defaults.min_p);
    let repeat_penalty = req_json
        .get("repeat_penalty")
        .or_else(|| req_json.get("repetition_penalty"))
        .and_then(|v| v.as_f32())
        .unwrap_or(defaults.repeat_penalty);
    let presence_penalty = req_json
        .get("presence_penalty")
        .and_then(|v| v.as_f32())
        .unwrap_or(defaults.presence_penalty);
    let frequency_penalty = req_json
        .get("frequency_penalty")
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);
    let explicit_think_budget = req_json
        .get("thinking")
        .and_then(|t| t.get("budget_tokens"))
        .and_then(|v| v.as_usize())
        .or(defaults.thinking_budget);
    let thinking_budget = if plan.enable_thinking {
        explicit_think_budget.map(|b| b.min((max_tokens * 3 / 4).max(1024)))
    } else {
        None
    };

    let sampling = SamplingConfig {
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        repeat_last_n: 128,
        presence_penalty,
        frequency_penalty,
        thinking_budget,
        inside_thinking: plan.enable_thinking,
    };

    let stops = parse_stops(&req_json);
    let seed = req_json.get("seed").and_then(|v| v.as_usize()).map(|v| v as u64);
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
    let msg_id = format!("msg_{:x}", ms);
    let cancel = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel();
    active_jobs.fetch_add(1, Ordering::Relaxed);

    if is_stream {
        let mut hdr_out = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        );
        if api == ApiKind::AnthropicMessages {
            let input_est = plan.approx_token_len();
            hdr_out.push_str(&format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{}\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":0}}}}}}\n\n",
                json_escape(&msg_id),
                json_escape(&model_name),
                input_est
            ));
        }
        if conn.write_all(hdr_out.as_bytes()).is_err() || conn.flush().is_err() {
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            return;
        }

        let conn_arc = Arc::new(Mutex::new(conn));
        let finished = Arc::new(AtomicBool::new(false));
        let last_write = Arc::new(Mutex::new(Instant::now()));
        let ping_handle = spawn_keepalive_thread(
            conn_arc.clone(),
            cancel.clone(),
            finished.clone(),
            last_write.clone(),
            api,
        );

        let job = GenerationJob {
            api,
            model_name,
            msg_id,
            is_stream: true,
            max_tokens,
            seed,
            sampling,
            stops,
            plan,
            cancel: cancel.clone(),
            stream_conn: Some(conn_arc),
            stream_last_write: Some(last_write),
            nonstream_reply: None,
            done_tx,
        };
        if job_tx.send(job).is_err() {
            finished.store(true, Ordering::Relaxed);
            let _ = ping_handle.join();
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            return;
        }

        let _ = done_rx.recv();
        finished.store(true, Ordering::Relaxed);
        let _ = ping_handle.join();
    } else {
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = GenerationJob {
            api,
            model_name,
            msg_id,
            is_stream: false,
            max_tokens,
            seed,
            sampling,
            stops,
            plan,
            cancel,
            stream_conn: None,
            stream_last_write: None,
            nonstream_reply: Some(reply_tx),
            done_tx,
        };
        if job_tx.send(job).is_err() {
            write_json_response(&mut conn, "500 Internal Server Error", r#"{"error":"Worker stopped"}"#);
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        if let Ok((status, resp_body)) = reply_rx.recv() {
            write_json_response(&mut conn, &status, &resp_body);
        } else {
            write_json_response(&mut conn, "500 Internal Server Error", r#"{"error":"Generation failed"}"#);
        }
        let _ = done_rx.recv();
    }

    active_jobs.fetch_sub(1, Ordering::Relaxed);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };

    let max_ctx: usize = get_arg("--max-ctx").and_then(|s| s.parse().ok()).unwrap_or(262_144);
    let port: u16 = get_arg("--port").and_then(|s| s.parse().ok()).unwrap_or(8085);
    let host = get_arg("--host").unwrap_or_else(|| "0.0.0.0".to_string());
    let gguf_path = PathBuf::from(get_arg("--gguf").unwrap_or_else(|| DEFAULT_GGUF.to_string()));
    let mi50_path = PathBuf::from(get_arg("--mi50q").unwrap_or_else(|| DEFAULT_MI50Q.to_string()));
    let ram_cache_mb: usize = get_arg("--ram-cache-mb").and_then(|s| s.parse().ok()).unwrap_or(6144);
    let defaults = Arc::new(ServerDefaults {
        temperature: get_arg("--default-temp").and_then(|s| s.parse().ok()).unwrap_or(0.6),
        top_k: get_arg("--default-top-k").and_then(|s| s.parse().ok()).unwrap_or(20),
        top_p: get_arg("--default-top-p").and_then(|s| s.parse().ok()).unwrap_or(0.95),
        min_p: get_arg("--default-min-p").and_then(|s| s.parse().ok()).unwrap_or(0.02),
        repeat_penalty: get_arg("--default-rep-pen").and_then(|s| s.parse().ok()).unwrap_or(1.05),
        presence_penalty: get_arg("--default-pres-pen").and_then(|s| s.parse().ok()).unwrap_or(0.4),
        thinking_budget: Some(get_arg("--thinking-budget").and_then(|s| s.parse().ok()).unwrap_or(12288)),
    });

    let no_vision = args.iter().any(|a| a == "--no-vision");
    let mmproj_path = if no_vision {
        None
    } else if let Some(p) = get_arg("--mmproj") {
        Some(PathBuf::from(p))
    } else {
        let p = PathBuf::from(DEFAULT_MMPROJ);
        if p.exists() { Some(p) } else { None }
    };

    println!(
        "[qwen4-server] Loading GGUF={} | MI50Q={} | Vision={} | max_ctx={} | ram_cache={}MB (MTP=OFF)...",
        gguf_path.display(),
        mi50_path.display(),
        mmproj_path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "OFF".into()),
        max_ctx,
        ram_cache_mb
    );

    let t0 = Instant::now();
    let gguf = Box::leak(Box::new(GgufModel::open(&gguf_path)?));
    let tok = Arc::new(BpeTokenizer::from_gguf(gguf));
    let mut engine = Qwen4Engine::load(gguf, &mi50_path, max_ctx)?;
    if let Ok((free_b, total_b)) = mi50_hal::mem_info() {
        println!(
            "[qwen4-server] VRAM after LLM: used={:.2} GiB / {:.2} GiB (free={:.2} GiB)",
            (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0 * 1024.0),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
    let vision = match mmproj_path {
        Some(ref p) => {
            println!("[qwen4-server] Loading Vision ViT projector {}...", p.display());
            Some(VisionEncoder::load(p)?)
        }
        None => None,
    };
    let has_vision = vision.is_some();
    if let Ok((free_b, total_b)) = mi50_hal::mem_info() {
        println!(
            "[qwen4-server] VRAM after Vision: used={:.2} GiB / {:.2} GiB (free={:.2} GiB)",
            (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0 * 1024.0),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
    println!("[qwen4-server] Modello pronto in {:.2} s!", t0.elapsed().as_secs_f64());

    let (job_tx, job_rx) = mpsc::channel::<GenerationJob>();
    let active_jobs = Arc::new(AtomicUsize::new(0));
    let bind_addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&bind_addr)?;
    println!("[qwen4-server] In ascolto su http://{} (OpenAI + Anthropic native + 4s ping)", bind_addr);

    let tok_http = tok.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(conn) = stream else {
                continue;
            };
            let tok_c = tok_http.clone();
            let def_c = defaults.clone();
            let tx_c = job_tx.clone();
            let act_c = active_jobs.clone();
            thread::spawn(move || {
                handle_client(conn, tok_c, max_ctx, has_vision, &def_c, &tx_c, &act_c);
            });
        }
    });

    // Run GPU execution loop exclusively on the main thread (keeps `!Send` HIP handles pinned safely)
    let mut cache = PrefixCacheManager::new(ram_cache_mb * 1024 * 1024, 16);
    let mut logits_host = vec![0.0f32; 248_320];
    let mut rng = Rng::new();
    while let Ok(job) = job_rx.recv() {
        process_gpu_job(
            job,
            &mut engine,
            vision.as_ref(),
            &tok,
            &mut cache,
            &mut logits_host,
            &mut rng,
        );
    }
    Ok(())
}
