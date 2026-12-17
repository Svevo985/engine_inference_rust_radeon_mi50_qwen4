mod cache;
mod json;
mod parser;
mod prompt;
mod security;
mod sampler;

use cache::{HitKind, PrefixCacheManager};
use json::{json_escape, Json};
use parser::{
    format_anthropic_nonstream_json, parse_qwen_output, AnthropicSseParser, OutputBlock, StopFilter,
};
use prompt::{build_prompt_plan, ApiKind, BuiltPrompt, OwnedSegment, PromptPlan, ToolRegistry, VisionEmbedCache};
use qwen4_core::engine::Qwen4Engine;
use qwen4_core::prefill::PromptSegment;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_core::vision::VisionEncoder;
use qwen4_format::gguf::GgufModel;
use sampler::{sample_engine_token_at, LoopGuard, Rng, SampleOutcome, SamplingConfig};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_GGUF: &str = "models/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf";
const DEFAULT_MI50Q: &str = "qwen4-embedl-q5.mi50q";
const DEFAULT_MMPROJ: &str = "models/mmproj-BF16.gguf";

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
    sec_profile: security::SecurityProfile,
    sec_tainted: bool,
    msg_id: String,
    is_stream: bool,
    max_tokens: usize,
    seed: Option<u64>,
    sampling: SamplingConfig,
    stops: Vec<String>,
    plan: PromptPlan,
    cancel: Arc<AtomicBool>,
    // Canale asincrono verso il thread HTTP dedicato al socket SSE (evita syscall di rete nel loop GPU)
    stream_tx: Option<mpsc::Sender<String>>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    done_tx: mpsc::Sender<()>,
}

struct SseHandle {
    tx: mpsc::Sender<String>,
    cancel: Arc<AtomicBool>,
}

impl SseHandle {
    fn write_str(&self, s: &str) -> bool {
        if self.cancel.load(Ordering::Relaxed) || s.is_empty() {
            return !self.cancel.load(Ordering::Relaxed);
        }
        if self.tx.send(s.to_string()).is_err() {
            self.cancel.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }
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

fn format_openai_done_with_usage(
    reason: &str,
    model: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let total = prompt_tokens + completion_tokens;
    format!(
        "data: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\ndata: {{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
        json_escape(model),
        json_escape(reason),
        json_escape(model),
        prompt_tokens,
        completion_tokens,
        total
    )
}

fn snap_end_out_of_image(segs: &[OwnedSegment], pos: usize) -> usize {
    let mut off = 0usize;
    for s in segs {
        let len = match s {
            OwnedSegment::Tokens(v) => v.len(),
            OwnedSegment::Image { nx, ny, .. } => nx * ny,
        };
        if pos > off && pos < off + len {
            if matches!(s, OwnedSegment::Image { .. }) {
                return off + len;
            }
            return pos;
        }
        off += len;
    }
    pos
}

fn slice_segments<'a>(
    segs: &'a [OwnedSegment],
    lo: usize,
    hi: usize,
) -> Result<Vec<PromptSegment<'a>>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    for s in segs {
        let len = match s {
            OwnedSegment::Tokens(v) => v.len(),
            OwnedSegment::Image { nx, ny, .. } => nx * ny,
        };
        let seg_end = off + len;
        if seg_end > lo && off < hi {
            match s {
                OwnedSegment::Tokens(v) => {
                    let s_lo = lo.saturating_sub(off);
                    let s_hi = hi.min(seg_end) - off;
                    if s_hi > s_lo {
                        out.push(PromptSegment::Tokens(&v[s_lo..s_hi]));
                    }
                }
                OwnedSegment::Image { embeds, nx, ny } => {
                    if lo > off || hi < seg_end {
                        return Err(format!(
                            "Internal error: cannot slice inside image segment [{}..{}) with [{}..{})",
                            off, seg_end, lo, hi
                        )
                        .into());
                    }
                    out.push(PromptSegment::Image {
                        embeds: embeds.as_slice(),
                        nx: *nx,
                        ny: *ny,
                    });
                }
            }
        }
        off = seg_end;
        if off >= hi {
            break;
        }
    }
    Ok(out)
}

fn run_prefill_range_slot(
    engine: &mut Qwen4Engine,
    slot_id: usize,
    segs: &[OwnedSegment],
    mut cursor: usize,
    target_end: usize,
    cancel: &AtomicBool,
) -> Result<(Option<i32>, usize), Box<dyn std::error::Error>> {
    let mut last_greedy = 0i32;
    while cursor < target_end {
        if cancel.load(Ordering::Relaxed) {
            return Ok((None, cursor));
        }
        let step_end = snap_end_out_of_image(segs, (cursor + 4096).min(target_end)).min(target_end);
        let sub_segs = slice_segments(segs, cursor, step_end)?;
        last_greedy = engine.prefill_segments_slot(slot_id, &sub_segs, cursor as i32)?;
        cursor = step_end;
    }
    Ok((Some(last_greedy), cursor))
}

fn compute_checkpoint_splits(
    cursor: usize,
    total: usize,
    system_end_tok: Option<usize>,
    stable_end_tok: Option<usize>,
    pre_gen_end_tok: Option<usize>,
) -> Vec<(usize, bool)> {
    let mut splits: Vec<(usize, bool)> = Vec::new();
    if let Some(se) = system_end_tok {
        if se > cursor && se < total && se >= 1024 {
            splits.push((se, true));
        }
    }
    let save_stable = match (stable_end_tok, pre_gen_end_tok) {
        (Some(st), Some(pge)) => pge.saturating_sub(st) >= 8192,
        (Some(_), None) => true,
        _ => false,
    };
    if save_stable {
        if let Some(st) = stable_end_tok {
            if st > cursor && st < total && st.saturating_sub(cursor) >= 256 {
                if splits.last().map(|&(p, _)| p < st).unwrap_or(true) {
                    splits.push((st, false));
                }
            }
        }
    }
    if let Some(pge) = pre_gen_end_tok {
        if pge > cursor
            && pge < total
            && pge.saturating_sub(splits.last().map(|&(p, _)| p).unwrap_or(cursor)) >= 256
        {
            splits.push((pge, false));
        }
    }
    splits
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_suffix_with_checkpoints_slot(
    engine: &mut Qwen4Engine,
    cache: &mut PrefixCacheManager,
    slot_id: usize,
    segs: &[OwnedSegment],
    cache_keys: &[i32],
    mut cursor: usize,
    matched_len: usize,
    hit_kind: HitKind,
    system_end_tok: Option<usize>,
    stable_end_tok: Option<usize>,
    pre_gen_end_tok: Option<usize>,
    cancel: &AtomicBool,
) -> Result<(Option<i32>, usize, HitKind), Box<dyn std::error::Error>> {
    let total = cache_keys.len();
    let splits = compute_checkpoint_splits(cursor, total, system_end_tok, stable_end_tok, pre_gen_end_tok);

    for (split_pos, pinned) in splits {
        let (g_opt, new_cur) = run_prefill_range_slot(engine, slot_id, segs, cursor, split_pos, cancel)?;
        cursor = new_cur;
        if g_opt.is_none() {
            return Ok((None, matched_len, hit_kind));
        }
        cache.save_slot_checkpoint(engine, slot_id, &cache_keys[..cursor], pinned, false);
    }

    let (last_opt, _) = run_prefill_range_slot(engine, slot_id, segs, cursor, total, cancel)?;
    Ok((last_opt, matched_len, hit_kind))
}

struct PrefillingSlot {
    ready: ReadyJob,
    slot_id: usize,
    cursor: usize,
    total: usize,
    matched_len: usize,
    hit_kind: HitKind,
    t_pre: Instant,
    splits: Vec<(usize, bool)>,
    split_idx: usize,
    last_greedy: i32,
}

fn step_prefilling_slot(
    p: &mut PrefillingSlot,
    engine: &mut Qwen4Engine,
    cache: &mut PrefixCacheManager,
    max_chunk: usize,
) -> Result<Option<bool>, Box<dyn std::error::Error>> {
    if p.cursor >= p.total {
        return Ok(Some(true));
    }
    let mut target = (p.cursor + max_chunk).min(p.total);
    if p.split_idx < p.splits.len() && p.splits[p.split_idx].0 <= target {
        target = p.splits[p.split_idx].0;
    } else if target < p.total {
        let snapped = snap_end_out_of_image(&p.ready.segs, target).min(p.total);
        if snapped > p.cursor {
            target = snapped;
        }
    }
    let (g_opt, new_cur) = run_prefill_range_slot(
        engine,
        p.slot_id,
        &p.ready.segs,
        p.cursor,
        target,
        &p.ready.cancel,
    )?;
    p.cursor = new_cur;
    let Some(g) = g_opt else {
        return Ok(None);
    };
    p.last_greedy = g;
    if p.split_idx < p.splits.len() && p.cursor >= p.splits[p.split_idx].0 {
        let pinned = p.splits[p.split_idx].1;
        cache.save_slot_checkpoint(engine, p.slot_id, &p.ready.cache_keys[..p.cursor], pinned, false);
        p.split_idx += 1;
    }
    Ok(Some(p.cursor >= p.total))
}

fn send_job_error(
    api: ApiKind,
    model_name: &str,
    sse: Option<&SseHandle>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    http_status: &str,
    err_type: &str,
    msg: &str,
) {
    eprintln!(
        "[qwen4-server] ERR send_job_error ({}, {}): {}",
        http_status, err_type, msg
    );
    if let Some(w) = sse {
        if api == ApiKind::AnthropicMessages {
            let _ = w.write_str(&format!(
                "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{}\",\"message\":\"{}\"}}}}\n\n",
                json_escape(err_type),
                json_escape(msg)
            ));
        } else {
            let _ = model_name;
            let _ = w.write_str(&format!(
                "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                json_escape(msg),
                json_escape(err_type),
                json_escape(err_type)
            ));
        }
    } else if let Some(tx) = nonstream_reply {
        let _ = tx.send((
            http_status.to_string(),
            format!("{{\"error\":\"{}\"}}", json_escape(msg)),
        ));
    }
}

struct ReadyJob {
    api: ApiKind,
    model_name: String,
    sec_profile: security::SecurityProfile,
    sec_tainted: bool,
    msg_id: String,
    is_stream: bool,
    max_gen: usize,
    seed: Option<u64>,
    sampling: SamplingConfig,
    stops: Vec<String>,
    cancel: Arc<AtomicBool>,
    sse: Option<SseHandle>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    done_tx: mpsc::Sender<()>,
    segs: Vec<OwnedSegment>,
    cache_keys: Vec<i32>,
    prompt_len: usize,
    has_images: bool,
    vis_s: f64,
    vis_hits: usize,
    vis_misses: usize,
    enable_thinking: bool,
    openai_prepend_think: bool,
    system_end_tok: Option<usize>,
    stable_end_tok: Option<usize>,
    pre_gen_end_tok: Option<usize>,
    tool_registry: ToolRegistry,
}

struct ActiveSlot {
    slot_id: usize,
    api: ApiKind,
    model_name: String,
    msg_id: String,
    is_stream: bool,
    max_gen: usize,
    sampling: SamplingConfig,
    rng: Rng,
    guard: LoopGuard,
    history_gen: Vec<i32>,
    fed_gen: Vec<i32>,
    cache_keys: Vec<i32>,
    prompt_len: usize,
    think_steps: usize,
    outcome: SampleOutcome,
    next_tok: i32,
    pos: i32,
    step: usize,
    t_gen: Instant,
    gen_count: usize,
    dec: IncrementalUtf8Decoder,
    stop_filter: StopFilter,
    anthropic_sse: AnthropicSseParser,
    tool_registry: ToolRegistry,
    has_tools_enabled: bool,
    enable_thinking: bool,
    raw_text: String,
    open_think_pending: bool,
    stream_openai_tool_buffered: bool,
    sec_profile: security::SecurityProfile,
    sec_tainted: bool,
    finish_reason_str: &'static str,
    ended_by_eos: bool,
    decode_err: bool,
    cancel: Arc<AtomicBool>,
    sse: Option<SseHandle>,
    nonstream_reply: Option<mpsc::Sender<(String, String)>>,
    done_tx: mpsc::Sender<()>,
}

fn materialize_waiting_job(
    job: GenerationJob,
    vision: Option<&VisionEncoder>,
    vis_cache: &mut VisionEmbedCache,
    slot_max_ctx: usize,
) -> Option<ReadyJob> {
    if job.cancel.load(Ordering::Relaxed) {
        eprintln!(
            "[qwen4-server] WARN materialize_waiting_job cancelled before GPU (prompt_est={})",
            job.plan.approx_token_len()
        );
        let _ = job.done_tx.send(());
        return None;
    }
    let sse = job.stream_tx.map(|tx| SseHandle {
        tx,
        cancel: job.cancel.clone(),
    });
    let BuiltPrompt {
        segs,
        cache_keys,
        has_images,
        vis_s,
        vis_hits,
        vis_misses,
        enable_thinking,
        openai_prepend_think,
        system_end_tok,
        stable_end_tok,
        pre_gen_end_tok,
        tool_registry,
    } = match job.plan.materialize(vision, vis_cache) {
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
            return None;
        }
    };

    let prompt_len: usize = segs
        .iter()
        .map(|s| match s {
            OwnedSegment::Tokens(v) => v.len(),
            OwnedSegment::Image { nx, ny, .. } => nx * ny,
        })
        .sum();
    if prompt_len + 2 > slot_max_ctx {
        let msg = format!("Prompt length {} exceeds slot_max_ctx {}", prompt_len, slot_max_ctx);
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
        return None;
    }

    let max_gen = job.max_tokens.min(slot_max_ctx.saturating_sub(prompt_len));
    Some(ReadyJob {
        api: job.api,
        model_name: job.model_name,
        sec_profile: job.sec_profile,
        sec_tainted: job.sec_tainted || has_images,
        msg_id: job.msg_id,
        is_stream: job.is_stream,
        max_gen,
        seed: job.seed,
        sampling: job.sampling,
        stops: job.stops,
        cancel: job.cancel,
        sse,
        nonstream_reply: job.nonstream_reply,
        done_tx: job.done_tx,
        segs,
        cache_keys,
        prompt_len,
        has_images,
        vis_s,
        vis_hits,
        vis_misses,
        enable_thinking,
        openai_prepend_think,
        system_end_tok,
        stable_end_tok,
        pre_gen_end_tok,
        tool_registry,
    })
}

fn emit_chunk_slot(
    api: ApiKind,
    model_name: &str,
    stream_openai_tool_buffered: bool,
    text_chunk: &str,
    sse_opt: Option<&SseHandle>,
    a_sse: &mut AnthropicSseParser,
    tool_registry: &ToolRegistry,
) -> bool {
    if text_chunk.is_empty() {
        return true;
    }
    if let Some(w) = sse_opt {
        if api == ApiKind::AnthropicMessages {
            let events = a_sse.push_delta(text_chunk, tool_registry);
            w.write_str(&events)
        } else if stream_openai_tool_buffered {
            true
        } else {
            w.write_str(&format_openai_chunk(text_chunk, None, model_name))
        }
    } else {
        true
    }
}

/// Emette il token corrente `next_tok` dello slot attivo e verifica le condizioni di stop/EOS/max_gen.
/// Ritorna `true` se lo slot deve continuare con un altro passo su GPU.
fn emit_active_step(s: &mut ActiveSlot, tok: &BpeTokenizer, im_end_id: i32, eot_id: i32) -> bool {
    if s.step >= s.max_gen {
        s.finish_reason_str = "length";
        return false;
    }
    if s.cancel.load(Ordering::Relaxed) {
        s.finish_reason_str = "cancelled";
        return false;
    }
    if s.next_tok == im_end_id || s.next_tok == eot_id {
        s.ended_by_eos = true;
        return false;
    }
    if let Some((period, at)) = s.outcome.aborted_loop {
        println!("[qwen4-server] WARN: slot {} loop aborted (period={} at gen_tok={})", s.slot_id, period, at);
        s.finish_reason_str = "length";
        return false;
    }
    if let Some(p) = s.outcome.escaped_loop {
        println!("[qwen4-server] WARN: slot {} loop recovery (period={} at gen_tok={})", s.slot_id, p, s.step);
    }

    let mut piece = s.dec.push_and_delta(tok, s.next_tok);
    s.history_gen.push(s.next_tok);
    s.gen_count += 1;

    if s.next_tok == sampler::THINK_CLOSE_ID || piece.contains("</think>") || s.next_tok == 248058 {
        s.sampling.inside_thinking = false;
    } else if s.sampling.inside_thinking {
        s.think_steps += 1;
    }

    if s.open_think_pending && !piece.is_empty() {
        s.open_think_pending = false;
        if !piece.starts_with("<think>") {
            piece = format!("<think>{}", piece);
        }
    }

    if !piece.is_empty() {
        let (safe, matched_stop) = s.stop_filter.push(&piece);
        if !safe.is_empty() {
            if !s.is_stream || s.stream_openai_tool_buffered {
                s.raw_text.push_str(&safe);
            }
            if !emit_chunk_slot(
                s.api,
                &s.model_name,
                s.stream_openai_tool_buffered,
                &safe,
                s.sse.as_ref(),
                &mut s.anthropic_sse,
                &s.tool_registry,
            ) {
                s.finish_reason_str = "cancelled";
                return false;
            }
        }
        if matched_stop.is_some() {
            s.finish_reason_str = "stop";
            return false;
        }
    }

    if s.step + 1 >= s.max_gen {
        s.finish_reason_str = "length";
        return false;
    }
    true
}

fn finalize_active_slot(
    mut s: ActiveSlot,
    engine: &mut Qwen4Engine,
    cache: &mut PrefixCacheManager,
    tok: &BpeTokenizer,
    im_end_id: i32,
    nl_id: i32,
) {
    let mut rem = s.dec.finish(tok);
    if s.open_think_pending && !rem.is_empty() && !rem.starts_with("<think>") {
        rem = format!("<think>{}", rem);
    }
    if !rem.is_empty() {
        let (safe, _) = s.stop_filter.push(&rem);
        if !safe.is_empty() {
            s.raw_text.push_str(&safe);
            let _ = emit_chunk_slot(
                s.api,
                &s.model_name,
                s.stream_openai_tool_buffered,
                &safe,
                s.sse.as_ref(),
                &mut s.anthropic_sse,
                &s.tool_registry,
            );
        }
    }
    let tail = s.stop_filter.flush();
    if !tail.is_empty() {
        s.raw_text.push_str(&tail);
        let _ = emit_chunk_slot(
            s.api,
            &s.model_name,
            s.stream_openai_tool_buffered,
            &tail,
            s.sse.as_ref(),
            &mut s.anthropic_sse,
            &s.tool_registry,
        );
    }

    if !s.decode_err && s.finish_reason_str != "cancelled" {
        let mut live_all = s.cache_keys;
        live_all.extend_from_slice(&s.fed_gen);
        if s.ended_by_eos && s.next_tok == im_end_id && (s.pos as usize) + 2 <= engine.slot_max_ctx {
            if engine.forward_token_slot(s.slot_id, im_end_id, s.pos).is_ok() {
                live_all.push(im_end_id);
                s.pos += 1;
                if engine.forward_token_slot(s.slot_id, nl_id, s.pos).is_ok() {
                    live_all.push(nl_id);
                    s.pos += 1;
                }
            }
        }
        let rp = engine.slot_rope_pos(s.slot_id);
        if s.pos as usize == live_all.len() && rp > 0 {
            cache.release_slot(s.slot_id, Some(live_all), rp);
        } else {
            cache.release_slot(s.slot_id, None, 0);
        }
    } else {
        cache.release_slot(s.slot_id, None, 0);
    }

    let gen_s = s.t_gen.elapsed().as_secs_f64();
    println!(
        "[qwen4-server] slot={} decode {} tok in {:.3}s ({:.1} tok/s, reason={})",
        s.slot_id,
        s.gen_count,
        gen_s,
        s.gen_count as f64 / gen_s.max(1e-6),
        s.finish_reason_str
    );

    if let Some(ref w) = s.sse {
        if !s.cancel.load(Ordering::Relaxed) {
            if s.api == ApiKind::AnthropicMessages {
                let end_blocks = s.anthropic_sse.finish(&s.tool_registry);
                let stop_r = if s.anthropic_sse.has_tool_use {
                    "tool_use"
                } else if s.finish_reason_str == "length" {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let final_sse = format!(
                    "{}event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                    end_blocks, stop_r, s.gen_count.max(1)
                );
                let _ = w.write_str(&final_sse);
            } else if s.stream_openai_tool_buffered {
                let blocks = parse_qwen_output(&s.raw_text, s.enable_thinking, &s.tool_registry);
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
                        json_escape(&s.model_name),
                        json_escape(&r_str)
                    ));
                }
                let mut allowed_tcs = Vec::with_capacity(tcs.len());
                for tc in tcs {
                    let args_s = tc.input.to_json_string();
                    match security::check_tool_call(s.sec_profile, &tc.name, &args_s, s.sec_tainted) {
                        Ok(()) => allowed_tcs.push(tc),
                        Err(reason) => {
                            eprintln!(
                                "[qwen4-server] [SEC-BLOCK] profile={:?} tainted={} tool={} reason={}",
                                s.sec_profile, s.sec_tainted, tc.name, reason
                            );
                            texts.push(format!(
                                "[SECURITY GUARDRAIL BLOCKED TOOL '{}': {}. Operazione bloccata dal firewall locale; richiedere conferma esplicita all'utente.]",
                                tc.name, reason
                            ));
                        }
                    }
                }
                let tcs = allowed_tcs;
                let joined_text = texts.join("\n");
                let c_raw = if joined_text.trim().is_empty() && tcs.is_empty() && !r_str.is_empty() {
                    r_str.clone()
                } else {
                    joined_text
                };
                let c_str = security::defang_markdown_images(&c_raw).into_owned();
                if !c_str.is_empty() {
                    let _ = w.write_str(&format_openai_chunk(&c_str, None, &s.model_name));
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
                        json_escape(&s.model_name),
                        items.join(",")
                    ));
                    let _ = w.write_str(&format_openai_done_with_usage("tool_calls", &s.model_name, s.prompt_len, s.gen_count));
                } else {
                    let _ = w.write_str(&format_openai_done_with_usage(s.finish_reason_str, &s.model_name, s.prompt_len, s.gen_count));
                }
            } else {
                let _ = w.write_str(&format_openai_done_with_usage(s.finish_reason_str, &s.model_name, s.prompt_len, s.gen_count));
            }
        }
    } else if let Some(tx) = s.nonstream_reply {
        if s.api == ApiKind::AnthropicMessages {
            let blocks = parse_qwen_output(&s.raw_text, s.enable_thinking, &s.tool_registry);
            let has_tu = blocks.iter().any(|b| matches!(b, OutputBlock::ToolUse(_)));
            let stop_r = if has_tu {
                "tool_use"
            } else if s.finish_reason_str == "length" {
                "max_tokens"
            } else {
                "end_turn"
            };
            let body = format_anthropic_nonstream_json(
                &s.msg_id,
                &s.model_name,
                &blocks,
                stop_r,
                s.prompt_len,
                s.gen_count.max(1),
            );
            let _ = tx.send(("200 OK".to_string(), body));
        } else if s.has_tools_enabled {
            let blocks = parse_qwen_output(&s.raw_text, s.enable_thinking, &s.tool_registry);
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
            let mut allowed_tcs = Vec::with_capacity(tcs.len());
            for tc in tcs {
                let args_s = tc.input.to_json_string();
                match security::check_tool_call(s.sec_profile, &tc.name, &args_s, s.sec_tainted) {
                    Ok(()) => allowed_tcs.push(tc),
                    Err(reason) => {
                        eprintln!(
                            "[qwen4-server] [SEC-BLOCK] profile={:?} tainted={} tool={} reason={}",
                            s.sec_profile, s.sec_tainted, tc.name, reason
                        );
                        texts.push(format!(
                            "[SECURITY GUARDRAIL BLOCKED TOOL '{}': {}. Operazione bloccata dal firewall locale; richiedere conferma esplicita all'utente.]",
                            tc.name, reason
                        ));
                    }
                }
            }
            let tcs = allowed_tcs;
            let r_str = reasoning.join("\n");
            let c_str = security::defang_markdown_images(&texts.join("\n")).into_owned();
            let fr = if !tcs.is_empty() { "tool_calls" } else { s.finish_reason_str };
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
                json_escape(&s.model_name),
                json_escape(&c_str),
                rc_field,
                tc_json,
                fr,
                s.prompt_len,
                s.gen_count,
                s.prompt_len + s.gen_count
            );
            let _ = tx.send(("200 OK".to_string(), body));
        } else {
            let body = format!(
                "{{\"id\":\"chatcmpl-mi50\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&s.model_name),
                json_escape(&s.raw_text),
                s.finish_reason_str,
                s.prompt_len,
                s.gen_count,
                s.prompt_len + s.gen_count
            );
            let _ = tx.send(("200 OK".to_string(), body));
        }
    }

    drop(s.sse);
    let _ = s.done_tx.send(());
}

fn longest_common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[allow(clippy::too_many_arguments)]
fn finish_prefill_to_active(
    r: ReadyJob,
    slot_id: usize,
    greedy0: i32,
    matched_len: usize,
    hit_kind: HitKind,
    t_pre: Instant,
    active: &mut Vec<ActiveSlot>,
    engine: &mut Qwen4Engine,
    cache: &mut PrefixCacheManager,
    tok: &BpeTokenizer,
    logits_host: &mut [f32],
    rng: &mut Rng,
    im_end_id: i32,
    eot_id: i32,
    nl_id: i32,
) {
    let pre_s = t_pre.elapsed().as_secs_f64();
    let delta_tok = r.prompt_len.saturating_sub(matched_len);
    let img_tag = if r.has_images {
        format!(" [img hit={} miss={}]", r.vis_hits, r.vis_misses)
    } else {
        String::new()
    };
    println!(
        "[qwen4-server] slot={} {:?} vis={:.3}s | prefill {}/{} tok in {:.3}s ({:.1} eff tok/s, cache={:?}, slots={}, ram={:.0}MB){}",
        slot_id,
        r.api,
        r.vis_s,
        delta_tok,
        r.prompt_len,
        pre_s,
        r.prompt_len as f64 / pre_s.max(1e-6),
        hit_kind,
        cache.slot_count(),
        cache.ram_usage_mb(),
        img_tag,
    );

    let mut slot_rng = if let Some(sd) = r.seed {
        Rng::from_seed(sd)
    } else {
        let next_sd = ((rng.next_f32() * 1e9) as u64).wrapping_add((slot_id as u64) * 7919 + 1);
        Rng::from_seed(next_sd)
    };
    let mut guard = LoopGuard::default();
    let history_gen = Vec::with_capacity(r.max_gen.min(4096));
    let fed_gen = Vec::with_capacity(r.max_gen.min(4096));

    let outcome = match sample_engine_token_at(
        engine,
        None,
        greedy0,
        &r.sampling,
        &history_gen,
        0,
        &mut guard,
        &mut slot_rng,
        logits_host,
    ) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("[qwen4-server] ERR initial sample slot={}: {}", slot_id, e);
            cache.release_slot(slot_id, None, 0);
            let _ = engine.reset_slot(slot_id);
            send_job_error(
                r.api,
                &r.model_name,
                r.sse.as_ref(),
                r.nonstream_reply,
                "500 Internal Server Error",
                "api_error",
                &e.to_string(),
            );
            let _ = r.done_tx.send(());
            return;
        }
    };

    let next_tok = outcome.token;
    let has_tools_enabled = !r.tool_registry.tools.is_empty();
    let stream_openai_tool_buffered = r.is_stream && r.api == ApiKind::OpenAiChat && (has_tools_enabled || r.enable_thinking);
    let mut slot_obj = ActiveSlot {
        slot_id,
        api: r.api,
        model_name: r.model_name,
        msg_id: r.msg_id,
        is_stream: r.is_stream,
        max_gen: r.max_gen,
        sampling: r.sampling,
        rng: slot_rng,
        guard,
        history_gen,
        fed_gen,
        cache_keys: r.cache_keys,
        prompt_len: r.prompt_len,
        think_steps: 0,
        outcome,
        next_tok,
        pos: r.prompt_len as i32,
        step: 0,
        t_gen: Instant::now(),
        gen_count: 0,
        dec: IncrementalUtf8Decoder::new(),
        stop_filter: StopFilter::new(r.stops),
        anthropic_sse: AnthropicSseParser::new(r.enable_thinking, has_tools_enabled),
        tool_registry: r.tool_registry,
        has_tools_enabled,
        enable_thinking: r.enable_thinking,
        raw_text: String::new(),
        open_think_pending: r.openai_prepend_think,
        stream_openai_tool_buffered,
        sec_profile: r.sec_profile,
        sec_tainted: r.sec_tainted,
        finish_reason_str: "stop",
        ended_by_eos: false,
        decode_err: false,
        cancel: r.cancel,
        sse: r.sse,
        nonstream_reply: r.nonstream_reply,
        done_tx: r.done_tx,
    };

    // Emette immediatamente il primo token (TTFT minimo per streaming/burst)
    if !emit_active_step(&mut slot_obj, tok, im_end_id, eot_id) {
        finalize_active_slot(slot_obj, engine, cache, tok, im_end_id, nl_id);
    } else {
        active.push(slot_obj);
    }
}

/// Ammette fino a `cap` job in attesa su slot GPU liberi, coalescendo eventuali prefissi comuni condivisi
/// del burst (1 prefill su `s0` + `clone_slot_prefix_d2d` su `s1..sK`) per abbattere il TTFT multi-agente.
#[allow(clippy::too_many_arguments)]
fn admit_ready_jobs(
    waiting: &mut VecDeque<GenerationJob>,
    active: &mut Vec<ActiveSlot>,
    prefilling: &mut Vec<PrefillingSlot>,
    parallel: usize,
    engine: &mut Qwen4Engine,
    vision: Option<&VisionEncoder>,
    vis_cache: &mut VisionEmbedCache,
    tok: &BpeTokenizer,
    cache: &mut PrefixCacheManager,
    logits_host: &mut [f32],
    rng: &mut Rng,
    im_end_id: i32,
    eot_id: i32,
    nl_id: i32,
) {
    const PREFILL_SLICE: usize = 256;
    let cap = parallel.saturating_sub(active.len() + prefilling.len());
    if cap == 0 || waiting.is_empty() {
        return;
    }

    let mut ready = Vec::with_capacity(cap);
    while ready.len() < cap {
        let Some(job) = waiting.pop_front() else {
            break;
        };
        if let Some(r) = materialize_waiting_job(job, vision, vis_cache, engine.slot_max_ctx) {
            ready.push(r);
        }
    }
    if ready.is_empty() {
        return;
    }

    // Se ci sono >= 2 job nel burst con prefisso comune >= 128 token, prepariamo prima tale prefisso su `s0`
    // e lo cloniamo D2D (<2ms) sugli altri job del gruppo prima di eseguire i suffissi individuali.
    let mut clone_base: Option<(usize, Vec<i32>)> = None;
    let mut prefilled_cursors = vec![(0usize, HitKind::Miss); ready.len()];
    let mut assigned_slots = vec![None::<usize>; ready.len()];

    if ready.len() >= 2 {
        let mut group_indices = vec![0usize];
        let mut min_lcp = ready[0].cache_keys.len().saturating_sub(1);
        for idx in 1..ready.len() {
            let lcp = longest_common_prefix_len(&ready[0].cache_keys, &ready[idx].cache_keys)
                .min(ready[idx].cache_keys.len().saturating_sub(1));
            if lcp >= 128 {
                min_lcp = min_lcp.min(lcp);
                group_indices.push(idx);
            }
        }
        // Evita tagli dentro segmenti immagine
        if group_indices.len() >= 2 && min_lcp >= 128 {
            let mut safe_lcp = min_lcp;
            while safe_lcp >= 128 && slice_segments(&ready[0].segs, 0, safe_lcp).is_err() {
                safe_lcp = snap_end_out_of_image(&ready[0].segs, safe_lcp.saturating_sub(1));
                if safe_lcp >= min_lcp {
                    safe_lcp = 0;
                    break;
                }
            }
            if safe_lcp >= 128 {
                if let Some(s0) = cache.alloc_free_slot(&ready[0].cache_keys) {
                    assigned_slots[0] = Some(s0);
                    let mut prep_len = safe_lcp;
                    let prep_res = cache.prepare_slot_prefix(engine, s0, &ready[0].cache_keys[..=safe_lcp]);
                    if let Ok((mlen, hk)) = prep_res {
                        let mut cur = mlen.min(safe_lcp);
                        if cur < safe_lcp {
                            if let Ok((Some(_), new_c)) = run_prefill_range_slot(
                                engine,
                                s0,
                                &ready[0].segs,
                                cur,
                                safe_lcp,
                                &ready[0].cancel,
                            ) {
                                cur = new_c;
                            }
                        }
                        if cur == safe_lcp {
                            let rp = engine.slot_rope_pos(s0);
                            let common_vec = ready[0].cache_keys[..safe_lcp].to_vec();
                            let pinned = ready[0].system_end_tok == Some(safe_lcp);
                            cache.save_slot_checkpoint(engine, s0, &common_vec, pinned, false);
                            cache.set_slot_live(s0, common_vec.clone(), rp);
                            prefilled_cursors[0] = (safe_lcp, hk);
                            clone_base = Some((s0, common_vec));
                            for &gi in &group_indices[1..] {
                                if let Some(sj) = cache.alloc_free_slot(&ready[gi].cache_keys) {
                                    if engine.clone_slot_prefix_d2d(s0, sj, prep_len).is_ok() {
                                        let rp_j = engine.slot_rope_pos(sj);
                                        cache.set_slot_live(sj, ready[0].cache_keys[..safe_lcp].to_vec(), rp_j);
                                        assigned_slots[gi] = Some(sj);
                                        prefilled_cursors[gi] = (safe_lcp, HitKind::LiveVramPrefix);
                                    } else {
                                        cache.release_slot(sj, None, 0);
                                    }
                                }
                            }
                        }
                        let _ = &mut prep_len;
                    }
                }
            }
        }
    }
    let _ = clone_base;

    for (idx, r) in ready.into_iter().enumerate() {
        let t_pre = Instant::now();
        let slot_id = match assigned_slots[idx] {
            Some(s) => s,
            None => match cache.alloc_free_slot(&r.cache_keys) {
                Some(s) => s,
                None => {
                    let _ = r.done_tx.send(());
                    continue;
                }
            },
        };

        let (start_cur, matched_len, hit_kind) = if assigned_slots[idx].is_some() && prefilled_cursors[idx].0 > 0 {
            let (cur, hk) = prefilled_cursors[idx];
            (cur, cur, hk)
        } else {
            match cache.prepare_slot_prefix(engine, slot_id, &r.cache_keys) {
                Ok((mlen, hk)) => (mlen, mlen, hk),
                Err(e) => {
                    eprintln!("[qwen4-server] ERR prepare_slot_prefix slot={}: {}", slot_id, e);
                    cache.release_slot(slot_id, None, 0);
                    let _ = engine.reset_slot(slot_id);
                    send_job_error(
                        r.api,
                        &r.model_name,
                        r.sse.as_ref(),
                        r.nonstream_reply,
                        "500 Internal Server Error",
                        "api_error",
                        &e.to_string(),
                    );
                    let _ = r.done_tx.send(());
                    continue;
                }
            }
        };

        let suffix_pages = ((r.prompt_len.saturating_sub(start_cur) + 255) / 256).max(1);
        let _ = cache.ensure_free_pages(engine, suffix_pages, Some(slot_id));

        if !active.is_empty() && r.prompt_len.saturating_sub(start_cur) > PREFILL_SLICE {
            let splits = compute_checkpoint_splits(
                start_cur,
                r.cache_keys.len(),
                r.system_end_tok,
                r.stable_end_tok,
                r.pre_gen_end_tok,
            );
            let total = r.cache_keys.len();
            let mut ps = PrefillingSlot {
                ready: r,
                slot_id,
                cursor: start_cur,
                total,
                matched_len,
                hit_kind,
                t_pre,
                splits,
                split_idx: 0,
                last_greedy: 0,
            };
            match step_prefilling_slot(&mut ps, engine, cache, PREFILL_SLICE) {
                Ok(Some(true)) => {
                    finish_prefill_to_active(
                        ps.ready,
                        ps.slot_id,
                        ps.last_greedy,
                        ps.matched_len,
                        ps.hit_kind,
                        ps.t_pre,
                        active,
                        engine,
                        cache,
                        tok,
                        logits_host,
                        rng,
                        im_end_id,
                        eot_id,
                        nl_id,
                    );
                }
                Ok(Some(false)) => {
                    prefilling.push(ps);
                }
                Ok(None) => {
                    println!(
                        "[qwen4-server] WARN: slot={} client disconnected during chunked prefill (matched={}, total={})",
                        ps.slot_id, ps.matched_len, ps.ready.prompt_len
                    );
                    cache.release_slot(ps.slot_id, None, 0);
                    let _ = engine.reset_slot(ps.slot_id);
                    let _ = ps.ready.done_tx.send(());
                }
                Err(e) => {
                    eprintln!("[qwen4-server] ERR chunked prefill slot={}: {}", ps.slot_id, e);
                    cache.release_slot(ps.slot_id, None, 0);
                    let _ = engine.reset_slot(ps.slot_id);
                    send_job_error(
                        ps.ready.api,
                        &ps.ready.model_name,
                        ps.ready.sse.as_ref(),
                        ps.ready.nonstream_reply,
                        "500 Internal Server Error",
                        "api_error",
                        &e.to_string(),
                    );
                    let _ = ps.ready.done_tx.send(());
                }
            }
            continue;
        }

        let greedy_res = run_prefill_suffix_with_checkpoints_slot(
            engine,
            cache,
            slot_id,
            &r.segs,
            &r.cache_keys,
            start_cur,
            matched_len,
            hit_kind,
            r.system_end_tok,
            r.stable_end_tok,
            r.pre_gen_end_tok,
            &r.cancel,
        );

        let greedy0 = match greedy_res {
            Ok((Some(g), _, _)) => g,
            Ok((None, mlen, _)) => {
                println!(
                    "[qwen4-server] WARN: slot={} client disconnected during prefill (matched={}, total={})",
                    slot_id, mlen, r.prompt_len
                );
                cache.release_slot(slot_id, None, 0);
                let _ = engine.reset_slot(slot_id);
                let _ = r.done_tx.send(());
                continue;
            }
            Err(e) => {
                eprintln!("[qwen4-server] ERR prefill slot={}: {}", slot_id, e);
                cache.release_slot(slot_id, None, 0);
                let _ = engine.reset_slot(slot_id);
                send_job_error(
                    r.api,
                    &r.model_name,
                    r.sse.as_ref(),
                    r.nonstream_reply,
                    "500 Internal Server Error",
                    "api_error",
                    &e.to_string(),
                );
                let _ = r.done_tx.send(());
                continue;
            }
        };

        finish_prefill_to_active(
            r,
            slot_id,
            greedy0,
            matched_len,
            hit_kind,
            t_pre,
            active,
            engine,
            cache,
            tok,
            logits_host,
            rng,
            im_end_id,
            eot_id,
            nl_id,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_scheduler(
    job_rx: mpsc::Receiver<GenerationJob>,
    engine: &mut Qwen4Engine,
    vision: Option<&VisionEncoder>,
    vis_cache: &mut VisionEmbedCache,
    tok: &BpeTokenizer,
    cache: &mut PrefixCacheManager,
    logits_host: &mut [f32],
    rng: &mut Rng,
    parallel: usize,
) {
    let im_end_id = *tok.token_to_id.get("<|im_end|>").unwrap_or(&248046);
    let eot_id = *tok.token_to_id.get("<|endoftext|>").unwrap_or(&248044);
    let nl_id = tok.encode_plain("\n").into_iter().next().unwrap_or(198);

    let mut waiting: VecDeque<GenerationJob> = VecDeque::new();
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(parallel);
    let mut prefilling: Vec<PrefillingSlot> = Vec::with_capacity(parallel);
    let mut decode_steps_since_prefill: usize = 0;

    loop {
        if active.is_empty() && prefilling.is_empty() && waiting.is_empty() {
            match job_rx.recv() {
                Ok(first) => {
                    waiting.push_back(first);
                    // Micro-coalescing (max 2ms) per raggruppare burst multi-agente concorrenti prima del prefill
                    if parallel > 1 {
                        let deadline = Instant::now() + Duration::from_millis(2);
                        while waiting.len() < parallel {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            match job_rx.recv_timeout(rem) {
                                Ok(more) => waiting.push_back(more),
                                Err(_) => break,
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        } else {
            while let Ok(more) = job_rx.try_recv() {
                waiting.push_back(more);
            }
        }

        if !waiting.is_empty() && active.len() + prefilling.len() < parallel {
            admit_ready_jobs(
                &mut waiting,
                &mut active,
                &mut prefilling,
                parallel,
                engine,
                vision,
                vis_cache,
                tok,
                cache,
                logits_host,
                rng,
                im_end_id,
                eot_id,
                nl_id,
            );
        }

        // T09.3: Chunked Prefill Interleaving (1 slice da 256 tok ogni 3 step decode attivi)
        if !prefilling.is_empty() && (active.is_empty() || decode_steps_since_prefill >= 3) {
            let done_opt = step_prefilling_slot(&mut prefilling[0], engine, cache, 256);
            decode_steps_since_prefill = 0;
            match done_opt {
                Ok(Some(true)) => {
                    let ps = prefilling.remove(0);
                    finish_prefill_to_active(
                        ps.ready,
                        ps.slot_id,
                        ps.last_greedy,
                        ps.matched_len,
                        ps.hit_kind,
                        ps.t_pre,
                        &mut active,
                        engine,
                        cache,
                        tok,
                        logits_host,
                        rng,
                        im_end_id,
                        eot_id,
                        nl_id,
                    );
                }
                Ok(Some(false)) => {}
                Ok(None) => {
                    let ps = prefilling.remove(0);
                    println!(
                        "[qwen4-server] WARN: slot={} client disconnected during chunked prefill (matched={}, total={})",
                        ps.slot_id, ps.matched_len, ps.ready.prompt_len
                    );
                    cache.release_slot(ps.slot_id, None, 0);
                    let _ = engine.reset_slot(ps.slot_id);
                    let _ = ps.ready.done_tx.send(());
                }
                Err(e) => {
                    let ps = prefilling.remove(0);
                    eprintln!("[qwen4-server] ERR chunked prefill slot={}: {}", ps.slot_id, e);
                    cache.release_slot(ps.slot_id, None, 0);
                    let _ = engine.reset_slot(ps.slot_id);
                    send_job_error(
                        ps.ready.api,
                        &ps.ready.model_name,
                        ps.ready.sse.as_ref(),
                        ps.ready.nonstream_reply,
                        "500 Internal Server Error",
                        "api_error",
                        &e.to_string(),
                    );
                    let _ = ps.ready.done_tx.send(());
                }
            }
        }

        if active.is_empty() {
            continue;
        }
        if engine.free_pages_count() < active.len() {
            let _ = cache.ensure_free_pages(engine, active.len(), None);
        }
        decode_steps_since_prefill += 1;

        // Passo di decode sincrono su tutti gli slot attivi (M=1 single-slot HIP Graph / PLD K=3 o M>=2 batched HIP Graph)
        if active.len() == 1 {
            let s = &mut active[0];
            let mut keep = true;
            let can_pld = ((s.pos + 3) < 2048 || s.pos >= 2048)
                && ((s.pos as usize) + 4) < engine.slot_max_ctx
                && s.step + 4 < s.max_gen;
            let pld_draft = if can_pld {
                find_pld_draft3(&s.cache_keys, &s.fed_gen, s.next_tok)
            } else {
                None
            };

            if let Some([d1, d2, d3]) = pld_draft {
                let pre_pos = s.pos;
                let tokens = [s.next_tok, d1, d2, d3];
                match engine.forward_verify_pld4_slot(s.slot_id, tokens, pre_pos) {
                    Ok((greedies, pre_p1, pre_p2, pre_rp)) => {
                        let mut accepted = 0usize;
                        for bi in 0..4 {
                            s.fed_gen.push(tokens[bi]);
                            s.pos += 1;
                            s.step += 1;
                            accepted += 1;
                            if s.api == ApiKind::AnthropicMessages {
                                s.sampling.inside_thinking = s.sampling.inside_thinking && s.anthropic_sse.is_thinking();
                            }
                            match sample_engine_token_at(
                                engine,
                                Some(bi),
                                greedies[bi],
                                &s.sampling,
                                &s.history_gen,
                                s.think_steps,
                                &mut s.guard,
                                &mut s.rng,
                                logits_host,
                            ) {
                                Ok(o) => {
                                    s.outcome = o;
                                    s.next_tok = s.outcome.token;
                                    keep = emit_active_step(s, tok, im_end_id, eot_id);
                                    if !keep || bi == 3 || s.next_tok != tokens[bi + 1] {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    eprintln!("[qwen4-server] ERR pld sample slot={}: {}", s.slot_id, e);
                                    s.decode_err = true;
                                    keep = false;
                                    break;
                                }
                            }
                        }
                        if let Err(e) = engine.rollback_pld4_slot(
                            s.slot_id, accepted, tokens, pre_pos, pre_p1, pre_p2, pre_rp
                        ) {
                            eprintln!("[qwen4-server] ERR pld rollback slot={}: {}", s.slot_id, e);
                            s.decode_err = true;
                            keep = false;
                        }
                        if keep && (s.pos as usize) >= 512 && (pre_pos as usize) / 512 != (s.pos as usize) / 512 {
                            let mut ckpt_keys = Vec::with_capacity(s.cache_keys.len() + s.fed_gen.len());
                            ckpt_keys.extend_from_slice(&s.cache_keys);
                            ckpt_keys.extend_from_slice(&s.fed_gen);
                            if ckpt_keys.len() == s.pos as usize {
                                cache.save_slot_checkpoint(engine, s.slot_id, &ckpt_keys, false, false);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[qwen4-server] ERR forward_verify_pld4 slot={} at {}: {}", s.slot_id, s.pos, e);
                        s.decode_err = true;
                        keep = false;
                    }
                }
            } else {
                match engine.forward_token_slot(s.slot_id, s.next_tok, s.pos) {
                    Ok(greedy) => {
                        s.fed_gen.push(s.next_tok);
                        s.pos += 1;
                        s.step += 1;
                        if s.api == ApiKind::AnthropicMessages {
                            s.sampling.inside_thinking = s.sampling.inside_thinking && s.anthropic_sse.is_thinking();
                        }
                        match sample_engine_token_at(
                            engine,
                            None,
                            greedy,
                            &s.sampling,
                            &s.history_gen,
                            s.think_steps,
                            &mut s.guard,
                            &mut s.rng,
                            logits_host,
                        ) {
                            Ok(o) => {
                                s.outcome = o;
                                s.next_tok = s.outcome.token;
                                keep = emit_active_step(s, tok, im_end_id, eot_id);
                                if keep && (s.pos as usize) >= 512 && (s.pos as usize) % 512 == 0 {
                                    let mut ckpt_keys = Vec::with_capacity(s.cache_keys.len() + s.fed_gen.len());
                                    ckpt_keys.extend_from_slice(&s.cache_keys);
                                    ckpt_keys.extend_from_slice(&s.fed_gen);
                                    if ckpt_keys.len() == s.pos as usize {
                                        cache.save_slot_checkpoint(engine, s.slot_id, &ckpt_keys, false, false);
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[qwen4-server] ERR sample slot={}: {}", s.slot_id, e);
                                s.decode_err = true;
                                keep = false;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[qwen4-server] ERR forward_token slot={} at {}: {}", s.slot_id, s.pos, e);
                        s.decode_err = true;
                        keep = false;
                    }
                }
            }
            if !keep {
                let s = active.remove(0);
                finalize_active_slot(s, engine, cache, tok, im_end_id, nl_id);
            }
        } else {
            let steps: Vec<(usize, i32, i32)> = active.iter().map(|s| (s.slot_id, s.next_tok, s.pos)).collect();
            match engine.forward_decode_batch(&steps) {
                Ok(greedies) => {
                    let mut finished_rev = Vec::new();
                    for (bi, s) in active.iter_mut().enumerate() {
                        s.fed_gen.push(s.next_tok);
                        s.pos += 1;
                        s.step += 1;
                        if s.api == ApiKind::AnthropicMessages {
                            s.sampling.inside_thinking = s.sampling.inside_thinking && s.anthropic_sse.is_thinking();
                        }
                        match sample_engine_token_at(
                            engine,
                            Some(bi),
                            greedies[bi],
                            &s.sampling,
                            &s.history_gen,
                            s.think_steps,
                            &mut s.guard,
                            &mut s.rng,
                            logits_host,
                        ) {
                            Ok(o) => {
                                s.outcome = o;
                                s.next_tok = s.outcome.token;
                                if !emit_active_step(s, tok, im_end_id, eot_id) {
                                    finished_rev.push(bi);
                                } else if (s.pos as usize) >= 512 && (s.pos as usize) % 512 == 0 {
                                    let mut ckpt_keys = Vec::with_capacity(s.cache_keys.len() + s.fed_gen.len());
                                    ckpt_keys.extend_from_slice(&s.cache_keys);
                                    ckpt_keys.extend_from_slice(&s.fed_gen);
                                    if ckpt_keys.len() == s.pos as usize {
                                        cache.save_slot_checkpoint(engine, s.slot_id, &ckpt_keys, false, false);
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[qwen4-server] ERR batch sample slot={}: {}", s.slot_id, e);
                                s.decode_err = true;
                                finished_rev.push(bi);
                            }
                        }
                    }
                    for bi in finished_rev.into_iter().rev() {
                        let s = active.remove(bi);
                        finalize_active_slot(s, engine, cache, tok, im_end_id, nl_id);
                    }
                }
                Err(e) => {
                    eprintln!("[qwen4-server] ERR forward_decode_batch: {}", e);
                    let draining: Vec<ActiveSlot> = active.drain(..).collect();
                    for mut s in draining {
                        s.decode_err = true;
                        finalize_active_slot(s, engine, cache, tok, im_end_id, nl_id);
                    }
                }
            }
        }
    }
}

/// T12.3: Cerca l'ultimo 4-gram `[a, b, c, next_tok]` negli ultimi 4096 token del contesto per proporre K=3 draft lossless.
fn find_pld_draft3(cache_keys: &[i32], fed_gen: &[i32], next_tok: i32) -> Option<[i32; 3]> {
    let total_prev = cache_keys.len() + fed_gen.len();
    if total_prev < 3 {
        return None;
    }
    let get_prev = |offset_from_end: usize| -> i32 {
        if offset_from_end < fed_gen.len() {
            fed_gen[fed_gen.len() - 1 - offset_from_end]
        } else {
            let rem = offset_from_end - fed_gen.len();
            cache_keys[cache_keys.len() - 1 - rem]
        }
    };
    let a = get_prev(2);
    let b = get_prev(1);
    let c = get_prev(0);

    // Prima cerca in fed_gen (risposta corrente), poi negli ultimi 4096 token di cache_keys
    if fed_gen.len() >= 7 {
        let mut i = fed_gen.len() - 7;
        loop {
            if fed_gen[i] == a && fed_gen[i + 1] == b && fed_gen[i + 2] == c && fed_gen[i + 3] == next_tok {
                return Some([fed_gen[i + 4], fed_gen[i + 5], fed_gen[i + 6]]);
            }
            if i == 0 { break; }
            i -= 1;
        }
    }
    if cache_keys.len() >= 7 {
        let start = cache_keys.len().saturating_sub(4096);
        let mut i = cache_keys.len() - 7;
        while i >= start {
            if cache_keys[i] == a && cache_keys[i + 1] == b && cache_keys[i + 2] == c && cache_keys[i + 3] == next_tok {
                return Some([cache_keys[i + 4], cache_keys[i + 5], cache_keys[i + 6]]);
            }
            if i == 0 { break; }
            i -= 1;
        }
    }
    None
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
    slot_max_ctx: usize,
    parallel: usize,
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
                "{{\"status\":\"ok\",\"engine\":\"mi50-qwen4-rs-q5\",\"anthropic_native\":true,\"openai_compatible\":true,\"max_ctx\":{},\"slot_max_ctx\":{},\"parallel\":{},\"vision\":{},\"queue_depth\":{}}}",
                max_ctx, slot_max_ctx, parallel, has_vision, q
            ),
        );
        return;
    }

    if first_line.starts_with("GET /v1/models") {
        let resp_body = r#"{"object":"list","data":[{"id":"qwen4-35b-a3b-mi50","object":"model"},{"id":"Qwen4-35B-A3B-Embedl-Q5","object":"model"},{"id":"Qwen4-35B-A3B","object":"model"},{"id":"qwen4-35b-a3b-recruiter","object":"model"},{"id":"default","object":"model"}]}"#;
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
    let req_effort = req_json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| {
            req_json
                .get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str())
        });
    let explicit_think_budget = req_json
        .get("thinking")
        .and_then(|t| t.get("budget_tokens"))
        .and_then(|v| v.as_usize())
        .or_else(|| {
            req_effort.and_then(|eff| match eff {
                "low" => Some(1000),
                "medium" => Some(3000),
                "high" | "xhigh" => None,
                _ => None,
            })
        })
        .or(defaults.thinking_budget);
    let is_high_effort = matches!(req_effort, Some("high") | Some("xhigh"));
    let thinking_budget = if !plan.enable_thinking || is_high_effort {
        None
    } else {
        explicit_think_budget.map(|b| b.min((max_tokens * 3 / 4).max(1024)))
    };
    let sec_profile = security::detect_profile(&model_name, &req_json);
    let sec_tainted = security::detect_untrusted_context(&req_json);
    let req_tools_n = req_json.get("tools").and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
    println!(
        "[qwen4-server] REQ api={:?} stream={} tools={} max_tok={} prompt_est={} enable_think={} req_effort={:?} has_reasoning={} has_thinking={} sec={:?}/taint={} -> thinking_budget={:?}",
        api,
        is_stream,
        req_tools_n,
        max_tokens,
        plan.approx_token_len(),
        plan.enable_thinking,
        req_effort,
        req_json.get("reasoning").is_some(),
        req_json.get("thinking").is_some(),
        sec_profile,
        sec_tainted,
        thinking_budget
    );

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

        let (sse_tx, sse_rx) = mpsc::channel::<String>();
        let cancel_w = cancel.clone();
        let sse_writer_handle = thread::spawn(move || {
            let ping_payload = if api == ApiKind::AnthropicMessages {
                "event: ping\ndata: {\"type\":\"ping\"}\n\n"
            } else {
                ": ping\n\n"
            };
            let mut last_write = Instant::now();
            let mut conn = conn;
            loop {
                if cancel_w.load(Ordering::Relaxed) {
                    break;
                }
                match sse_rx.recv_timeout(Duration::from_millis(400)) {
                    Ok(msg) => {
                        if conn.write_all(msg.as_bytes()).is_err() || conn.flush().is_err() {
                            cancel_w.store(true, Ordering::Relaxed);
                            break;
                        }
                        last_write = Instant::now();
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if last_write.elapsed() >= Duration::from_secs(4) {
                            if conn.write_all(ping_payload.as_bytes()).is_err() || conn.flush().is_err() {
                                eprintln!("[qwen4-server] WARN SSE client disconnected during ping");
                                cancel_w.store(true, Ordering::Relaxed);
                                break;
                            }
                            last_write = Instant::now();
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });

        let job = GenerationJob {
            api,
            model_name,
            sec_profile,
            sec_tainted,
            msg_id,
            is_stream: true,
            max_tokens,
            seed,
            sampling,
            stops,
            plan,
            cancel: cancel.clone(),
            stream_tx: Some(sse_tx),
            nonstream_reply: None,
            done_tx,
        };
        if job_tx.send(job).is_err() {
            cancel.store(true, Ordering::Relaxed);
            let _ = sse_writer_handle.join();
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            return;
        }

        let _ = done_rx.recv();
        let _ = sse_writer_handle.join();
    } else {
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = GenerationJob {
            api,
            model_name,
            sec_profile,
            sec_tainted,
            msg_id,
            is_stream: false,
            max_tokens,
            seed,
            sampling,
            stops,
            plan,
            cancel,
            stream_tx: None,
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
    let parallel: usize = get_arg("--parallel")
        .or_else(|| get_arg("-np"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .clamp(1, 8);
    let port: u16 = get_arg("--port").and_then(|s| s.parse().ok()).unwrap_or(8085);
    let host = get_arg("--host").unwrap_or_else(|| "0.0.0.0".to_string());
    let gguf_path = PathBuf::from(get_arg("--gguf").or_else(|| std::env::var("QWEN4_GGUF").ok()).unwrap_or_else(|| DEFAULT_GGUF.to_string()));
    let mi50_path = PathBuf::from(get_arg("--mi50q").or_else(|| std::env::var("QWEN4_MI50Q").ok()).unwrap_or_else(|| DEFAULT_MI50Q.to_string()));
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
        let p = std::env::var("QWEN4_MMPROJ").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(DEFAULT_MMPROJ));
        if p.exists() { Some(p) } else { None }
    };

    println!(
        "[qwen4-server] Loading GGUF={} | MI50Q={} | Vision={} | max_ctx={} | parallel={} | ram_cache={}MB...",
        gguf_path.display(),
        mi50_path.display(),
        mmproj_path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "OFF".into()),
        max_ctx,
        parallel,
        ram_cache_mb
    );

    let t0 = Instant::now();
    let gguf = Box::leak(Box::new(GgufModel::open(&gguf_path)?));
    let tok = Arc::new(BpeTokenizer::from_gguf(gguf));
    let mut engine = Qwen4Engine::load_with_slots(gguf, &mi50_path, max_ctx, parallel)?;
    let slot_max_ctx = engine.slot_max_ctx;
    if let Ok((free_b, total_b)) = mi50_hal::mem_info() {
        println!(
            "[qwen4-server] VRAM after LLM (parallel={}, slot_max_ctx={}): used={:.2} GiB / {:.2} GiB (free={:.2} GiB)",
            parallel,
            slot_max_ctx,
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
    println!(
        "[qwen4-server] In ascolto su http://{} (parallel={}, slot_max_ctx={}, OpenAI + Anthropic + 4s ping)",
        bind_addr, parallel, slot_max_ctx
    );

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
                handle_client(conn, tok_c, max_ctx, slot_max_ctx, parallel, has_vision, &def_c, &tx_c, &act_c);
            });
        }
    });

    let mut cache = PrefixCacheManager::with_slots(ram_cache_mb * 1024 * 1024, 24, parallel);
    let mut vis_cache = VisionEmbedCache::new(24);
    let mut logits_host = vec![0.0f32; 248_320];
    let mut rng = Rng::new();
    run_gpu_scheduler(
        job_rx,
        &mut engine,
        vision.as_ref(),
        &mut vis_cache,
        &tok,
        &mut cache,
        &mut logits_host,
        &mut rng,
        parallel,
    );
    Ok(())
}
