use crate::json::Json;
use qwen4_core::tokenizer::BpeTokenizer;
use qwen4_core::vision::VisionEncoder;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ApiKind {
    OpenAiChat,
    AnthropicMessages,
}

#[derive(Clone, Debug)]
pub enum ParamType {
    String,
    Integer,
    Number,
    Boolean,
    Array,
    Object,
    Any,
}

#[derive(Clone, Debug, Default)]
pub struct ToolSchema {
    pub name: String,
    pub params: HashMap<String, ParamType>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolRegistry {
    pub tools: Vec<ToolSchema>,
}

impl ToolRegistry {
    pub fn find(&self, name: &str) -> Option<&ToolSchema> {
        self.tools.iter().find(|t| t.name == name)
    }

    pub fn coerce_param(&self, tool_name: &str, param_name: &str, raw_val: &str) -> Json {
        let ptype = self
            .find(tool_name)
            .and_then(|t| t.params.get(param_name))
            .cloned()
            .unwrap_or(ParamType::Any);
        match ptype {
            ParamType::String => Json::Str(raw_val.to_string()),
            ParamType::Integer | ParamType::Number => {
                let trimmed = raw_val.trim();
                if let Ok(Json::Num(n)) = Json::parse(trimmed) {
                    Json::Num(n)
                } else {
                    Json::Str(raw_val.to_string())
                }
            }
            ParamType::Boolean => match raw_val.trim() {
                "true" => Json::Bool(true),
                "false" => Json::Bool(false),
                _ => Json::Str(raw_val.to_string()),
            },
            ParamType::Array | ParamType::Object => {
                let trimmed = raw_val.trim();
                if let Ok(v) = Json::parse(trimmed) {
                    v
                } else {
                    Json::Str(raw_val.to_string())
                }
            }
            ParamType::Any => {
                let trimmed = raw_val.trim();
                if matches!(trimmed, "true" | "false" | "null")
                    || (trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                {
                    if let Ok(v) = Json::parse(trimmed) {
                        return v;
                    }
                }
                Json::Str(raw_val.to_string())
            }
        }
    }
}

pub enum SegmentPlan {
    Tokens(Vec<i32>),
    ImageBytes(Vec<u8>),
}

pub enum OwnedSegment {
    Tokens(Vec<i32>),
    Image { embeds: Arc<Vec<f32>>, nx: usize, ny: usize },
}

struct CachedImageEntry {
    h1: u64,
    h2: u64,
    byte_len: usize,
    embeds: Arc<Vec<f32>>,
    nx: usize,
    ny: usize,
}

pub struct VisionEmbedCache {
    entries: VecDeque<CachedImageEntry>,
    max_entries: usize,
}

impl VisionEmbedCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
        }
    }

    pub fn get(&mut self, h1: u64, h2: u64, byte_len: usize) -> Option<(Arc<Vec<f32>>, usize, usize)> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.h1 == h1 && e.h2 == h2 && e.byte_len == byte_len)?;
        let entry = self.entries.remove(pos)?;
        let res = (entry.embeds.clone(), entry.nx, entry.ny);
        self.entries.push_back(entry);
        Some(res)
    }

    pub fn insert(&mut self, h1: u64, h2: u64, byte_len: usize, embeds: Arc<Vec<f32>>, nx: usize, ny: usize) {
        if self.max_entries == 0 {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.h1 == h1 && e.h2 == h2 && e.byte_len == byte_len)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(CachedImageEntry {
            h1,
            h2,
            byte_len,
            embeds,
            nx,
            ny,
        });
    }
}

fn hash_image_bytes(data: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for (i, &b) in data.iter().enumerate() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add((b as u64) ^ ((i as u64) << 8));
    }
    (h1, h2)
}

fn push_image_cache_keys(h1: u64, h2: u64, n: usize, out: &mut Vec<i32>) {
    out.reserve(n);
    for k in 0..n {
        let mixed = h1.wrapping_add((k as u64).wrapping_mul(0x9e3779b97f4a7c15))
            ^ h2.rotate_left((k & 63) as u32);
        // Strictly negative sentinel in [-1_073_741_824 .. -1], never collides with BPE tokens (>= 0)
        let sentinel = -1 - (((mixed ^ (mixed >> 32)) & 0x3FFF_FFFF) as i32);
        out.push(sentinel);
    }
}

pub struct PromptPlan {
    pub segs: Vec<SegmentPlan>,
    pub has_images: bool,
    pub enable_thinking: bool,
    pub openai_prepend_think: bool,
    pub system_end_mark: Option<(usize, usize)>,
    pub stable_end_mark: Option<(usize, usize)>,
    pub pre_gen_end_mark: Option<(usize, usize)>,
    pub tool_registry: ToolRegistry,
}

impl PromptPlan {
    pub fn approx_token_len(&self) -> usize {
        self.segs
            .iter()
            .map(|s| match s {
                SegmentPlan::Tokens(v) => v.len(),
                SegmentPlan::ImageBytes(_) => 256,
            })
            .sum()
    }

    pub fn materialize(
        self,
        vision: Option<&VisionEncoder>,
        vis_cache: &mut VisionEmbedCache,
    ) -> Result<BuiltPrompt, String> {
        let mut out_segs = Vec::with_capacity(self.segs.len());
        let mut cache_keys = Vec::with_capacity(self.approx_token_len());
        let mut seg_kv_starts = Vec::with_capacity(self.segs.len() + 1);
        let mut kv_total = 0usize;
        let mut vis_s = 0.0f64;
        let mut vis_hits = 0usize;
        let mut vis_misses = 0usize;

        for s in self.segs {
            seg_kv_starts.push(kv_total);
            match s {
                SegmentPlan::Tokens(v) => {
                    kv_total += v.len();
                    cache_keys.extend_from_slice(&v);
                    out_segs.push(OwnedSegment::Tokens(v));
                }
                SegmentPlan::ImageBytes(raw) => {
                    let (h1, h2) = hash_image_bytes(&raw);
                    let len = raw.len();
                    let (embeds, nx, ny) = if let Some(hit) = vis_cache.get(h1, h2, len) {
                        vis_hits += 1;
                        hit
                    } else {
                        let enc = vision.ok_or("Vision encoder not loaded (pass --mmproj)")?;
                        let t0 = Instant::now();
                        let (emb_vec, nx, ny) = enc
                            .encode_image_bytes(&raw)
                            .map_err(|e| format!("Vision encode error: {}", e))?;
                        vis_s += t0.elapsed().as_secs_f64();
                        vis_misses += 1;
                        let emb_arc = Arc::new(emb_vec);
                        vis_cache.insert(h1, h2, len, emb_arc.clone(), nx, ny);
                        (emb_arc, nx, ny)
                    };
                    let n = nx * ny;
                    kv_total += n;
                    push_image_cache_keys(h1, h2, n, &mut cache_keys);
                    out_segs.push(OwnedSegment::Image { embeds, nx, ny });
                }
            }
        }
        seg_kv_starts.push(kv_total);

        let resolve_mark = |m: Option<(usize, usize)>| -> Option<usize> {
            m.and_then(|(si, off)| seg_kv_starts.get(si).map(|&base| (base + off).min(kv_total)))
        };

        Ok(BuiltPrompt {
            segs: out_segs,
            cache_keys,
            has_images: self.has_images,
            vis_s,
            vis_hits,
            vis_misses,
            enable_thinking: self.enable_thinking,
            openai_prepend_think: self.openai_prepend_think,
            system_end_tok: resolve_mark(self.system_end_mark),
            stable_end_tok: resolve_mark(self.stable_end_mark),
            pre_gen_end_tok: resolve_mark(self.pre_gen_end_mark),
            tool_registry: self.tool_registry,
        })
    }
}

pub struct BuiltPrompt {
    pub segs: Vec<OwnedSegment>,
    pub cache_keys: Vec<i32>,
    pub has_images: bool,
    pub vis_s: f64,
    pub vis_hits: usize,
    pub vis_misses: usize,
    pub enable_thinking: bool,
    pub openai_prepend_think: bool,
    pub system_end_tok: Option<usize>,
    pub stable_end_tok: Option<usize>,
    pub pre_gen_end_tok: Option<usize>,
    pub tool_registry: ToolRegistry,
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return Err(format!("Invalid base64 byte: 0x{:02x}", b)),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn load_image_from_url(url: &str) -> Result<Vec<u8>, String> {
    if url.starts_with("data:") {
        let (_, rest) = url.split_once(',').ok_or("Invalid data URI")?;
        return decode_base64(rest);
    }
    if let Some(path) = url.strip_prefix("file://") {
        return std::fs::read(path).map_err(|e| format!("Failed reading {}: {}", path, e));
    }
    if url.starts_with('/') || PathBuf::from(url).exists() {
        return std::fs::read(url).map_err(|e| format!("Failed reading {}: {}", url, e));
    }
    let preview: String = url.chars().take(64).collect();
    Err(format!("Unsupported image URL scheme: {}", preview))
}

fn push_encoded_image(
    raw_bytes: Vec<u8>,
    has_vision_loaded: bool,
    vis_start: i32,
    vis_end: i32,
    segs: &mut Vec<SegmentPlan>,
    cur_toks: &mut Vec<i32>,
    has_images: &mut bool,
) -> Result<(), String> {
    if !has_vision_loaded {
        return Err("Vision encoder not loaded (pass --mmproj)".into());
    }
    *has_images = true;
    cur_toks.push(vis_start);
    if !cur_toks.is_empty() {
        segs.push(SegmentPlan::Tokens(std::mem::take(cur_toks)));
    }
    segs.push(SegmentPlan::ImageBytes(raw_bytes));
    cur_toks.push(vis_end);
    Ok(())
}

fn parse_param_type(schema: &Json) -> ParamType {
    if let Some(t) = schema.get("type").and_then(|v| v.as_str()) {
        return match t {
            "string" => ParamType::String,
            "integer" => ParamType::Integer,
            "number" => ParamType::Number,
            "boolean" => ParamType::Boolean,
            "array" => ParamType::Array,
            "object" => ParamType::Object,
            _ => ParamType::Any,
        };
    }
    if let Some(arr) = schema.get("anyOf").and_then(|v| v.as_arr()) {
        let non_null: Vec<ParamType> = arr
            .iter()
            .filter(|x| x.get("type").and_then(|v| v.as_str()) != Some("null"))
            .map(parse_param_type)
            .collect();
        if non_null.len() == 1 {
            return non_null.into_iter().next().unwrap();
        }
    }
    ParamType::Any
}

fn build_tool_registry_and_prompt(body_json: &Json, api: ApiKind) -> (ToolRegistry, String) {
    let mut reg = ToolRegistry::default();
    let Some(tools) = body_json.get("tools").and_then(|v| v.as_arr()) else {
        return (reg, String::new());
    };
    if tools.is_empty() {
        return (reg, String::new());
    }

    // Check tool_choice != "none"
    let tc = body_json.get("tool_choice");
    if tc.and_then(|v| v.as_str()) == Some("none")
        || tc.and_then(|v| v.get("type")).and_then(|v| v.as_str()) == Some("none")
    {
        return (reg, String::new());
    }

    let mut tool_lines = Vec::with_capacity(tools.len());
    for tool in tools {
        let (fn_obj, name, desc, params_schema) = if api == ApiKind::AnthropicMessages {
            let name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = tool.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let params = tool
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| Json::Obj(vec![("type".into(), Json::Str("object".into()))]));
            let wrapped = Json::Obj(vec![
                ("type".into(), Json::Str("function".into())),
                (
                    "function".into(),
                    Json::Obj(vec![
                        ("name".into(), Json::Str(name.to_string())),
                        ("description".into(), Json::Str(desc.to_string())),
                        ("parameters".into(), params.clone()),
                    ]),
                ),
            ]);
            (wrapped, name.to_string(), desc.to_string(), params)
        } else {
            let func = tool.get("function").unwrap_or(tool);
            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let params = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| Json::Obj(vec![("type".into(), Json::Str("object".into()))]));
            let wrapped = if tool.get("type").and_then(|v| v.as_str()) == Some("function")
                && tool.get("function").is_some()
            {
                tool.clone()
            } else {
                Json::Obj(vec![
                    ("type".into(), Json::Str("function".into())),
                    ("function".into(), func.clone()),
                ])
            };
            (wrapped, name, desc, params)
        };
        let _ = desc;
        if name.is_empty() {
            continue;
        }
        let mut param_map = HashMap::new();
        if let Some(props) = params_schema.get("properties").and_then(|v| v.as_obj()) {
            for (pname, pschema) in props {
                param_map.insert(pname.clone(), parse_param_type(pschema));
            }
        }
        reg.tools.push(ToolSchema { name, params: param_map });
        tool_lines.push(fn_obj.to_json_string());
    }

    if tool_lines.is_empty() {
        return (reg, String::new());
    }

    let mut text = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    text.push_str(&tool_lines.join("\n"));
    text.push_str(
        "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );

    if let Some(tc_val) = tc {
        if let Some(specific) = tc_val
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| tc_val.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
        {
            text.push_str(&format!("\n\nYou must call the `{}` function.", specific));
        } else if tc_val.as_str() == Some("required")
            || tc_val.get("type").and_then(|v| v.as_str()) == Some("any")
        {
            text.push_str("\n\nYou must call at least one tool.");
        }
    }

    (reg, text)
}

fn append_qwen4_tool_call_tokens(
    name: &str,
    args_val: &Json,
    tool_call_open: i32,
    tool_call_close: i32,
    tok: &BpeTokenizer,
    out: &mut Vec<i32>,
) {
    out.push(tool_call_open);
    out.extend_from_slice(&tok.encode_plain(&format!("\n<function={}>\n", name)));
    if let Some(pairs) = args_val.as_obj() {
        for (k, v) in pairs {
            out.extend_from_slice(&tok.encode_plain(&format!("<parameter={}>\n", k)));
            let val_str = match v {
                Json::Str(s) => s.clone(),
                other => other.to_json_string(),
            };
            out.extend_from_slice(&tok.encode_plain(&val_str));
            out.extend_from_slice(&tok.encode_plain("\n</parameter>\n"));
        }
    }
    out.extend_from_slice(&tok.encode_plain("</function>\n"));
    out.push(tool_call_close);
}

fn append_assistant_text_with_known_tags(text: &str, tok: &BpeTokenizer, out: &mut Vec<i32>) {
    let tags = [
        ("<think>", *tok.token_to_id.get("<think>").unwrap_or(&248068)),
        ("</think>", *tok.token_to_id.get("</think>").unwrap_or(&248069)),
        ("<tool_call>", *tok.token_to_id.get("<tool_call>").unwrap_or(&248058)),
        ("</tool_call>", *tok.token_to_id.get("</tool_call>").unwrap_or(&248059)),
    ];
    let mut rest = text;
    while !rest.is_empty() {
        let mut best: Option<(usize, usize, i32)> = None;
        for (tag, id) in &tags {
            if let Some(pos) = rest.find(tag) {
                if best.map(|(bp, _, _)| pos < bp).unwrap_or(true) {
                    best = Some((pos, tag.len(), *id));
                }
            }
        }
        if let Some((pos, len, id)) = best {
            if pos > 0 {
                out.extend_from_slice(&tok.encode_plain(&rest[..pos]));
            }
            out.push(id);
            rest = &rest[pos + len..];
        } else {
            out.extend_from_slice(&tok.encode_plain(rest));
            break;
        }
    }
}

fn extract_plain_text(val: &Json) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_arr() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                parts.push(s.to_string());
            } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                parts.push(t.to_string());
            } else if let Some(c) = item.get("content") {
                let inner = extract_plain_text(c);
                if !inner.is_empty() {
                    parts.push(inner);
                }
            }
        }
        return parts.join("\n");
    }
    String::new()
}

pub fn build_prompt_plan(
    body_json: &Json,
    api: ApiKind,
    tok: &BpeTokenizer,
    has_vision_loaded: bool,
) -> Result<PromptPlan, String> {
    let im_start = *tok.token_to_id.get("<|im_start|>").unwrap_or(&248045);
    let im_end = *tok.token_to_id.get("<|im_end|>").unwrap_or(&248046);
    let vis_start = *tok.token_to_id.get("<|vision_start|>").unwrap_or(&248053);
    let vis_end = *tok.token_to_id.get("<|vision_end|>").unwrap_or(&248054);
    let think_open = *tok.token_to_id.get("<think>").unwrap_or(&248068);
    let think_close = *tok.token_to_id.get("</think>").unwrap_or(&248069);
    let tool_call_open = *tok.token_to_id.get("<tool_call>").unwrap_or(&248058);
    let tool_call_close = *tok.token_to_id.get("</tool_call>").unwrap_or(&248059);

    let enable_thinking = if api == ApiKind::AnthropicMessages {
        if let Some(th) = body_json.get("thinking") {
            match th.get("type").and_then(|v| v.as_str()) {
                Some("disabled") => false,
                Some("enabled") | Some("adaptive") => true,
                _ => true,
            }
        } else {
            body_json
                .get("enable_thinking")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
        }
    } else {
        body_json
            .get("chat_template_kwargs")
            .and_then(|k| k.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .or_else(|| body_json.get("enable_thinking").and_then(|v| v.as_bool()))
            .unwrap_or_else(|| {
                let eff = body_json
                    .get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .unwrap_or("high");
                !matches!(eff, "off" | "none")
            })
    };

    let (tool_registry, tools_prompt) = build_tool_registry_and_prompt(body_json, api);

    let mut segs: Vec<SegmentPlan> = Vec::new();
    let mut cur_toks: Vec<i32> = Vec::new();
    let mut has_images = false;
    let mut system_end_mark: Option<(usize, usize)> = None;
    let mut stable_end_mark: Option<(usize, usize)> = None;

    let mut emit_system_block = |text: &str| {
        if text.trim().is_empty() {
            return;
        }
        cur_toks.push(im_start);
        cur_toks.extend_from_slice(&tok.encode_plain("system\n"));
        cur_toks.extend_from_slice(&tok.encode_plain(text.trim()));
        cur_toks.push(im_end);
        cur_toks.extend_from_slice(&tok.encode_plain("\n"));
    };

    if api == ApiKind::AnthropicMessages {
        // Build unified system prompt (matching Qwen4 effort + Anthropic system + native tools)
        let mut sys_parts = Vec::new();
        sys_parts.push(if enable_thinking {
            "Reasoning effort is set to high.".to_string()
        } else {
            "Reasoning effort is set to off.".to_string()
        });
        if let Some(sys_val) = body_json.get("system") {
            let st = extract_plain_text(sys_val);
            if !st.trim().is_empty() {
                sys_parts.push(st.trim().to_string());
            }
        }
        if !tools_prompt.is_empty() {
            sys_parts.push(tools_prompt.clone());
        }
        emit_system_block(&sys_parts.join("\n\n"));
        if !cur_toks.is_empty() {
            system_end_mark = Some((segs.len(), cur_toks.len()));
        }

        if let Some(messages) = body_json.get("messages").and_then(|v| v.as_arr()) {
            let n_msgs = messages.len();
            for (idx, msg) in messages.iter().enumerate() {
                if idx + 1 == n_msgs && (!segs.is_empty() || !cur_toks.is_empty()) {
                    stable_end_mark = Some((segs.len(), cur_toks.len()));
                }
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                if role == "assistant" {
                    cur_toks.push(im_start);
                    cur_toks.extend_from_slice(&tok.encode_plain("assistant\n"));
                    cur_toks.push(think_open);

                    let mut think_texts = Vec::new();
                    let mut body_texts = Vec::new();
                    let mut tool_uses: Vec<(&str, &Json)> = Vec::new();

                    if let Some(content) = msg.get("content") {
                        if let Some(s) = content.as_str() {
                            if !s.trim().is_empty() {
                                body_texts.push(s.trim().to_string());
                            }
                        } else if let Some(blocks) = content.as_arr() {
                            for blk in blocks {
                                let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                                match btype {
                                    "thinking" => {
                                        if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                            if !t.trim().is_empty() {
                                                think_texts.push(t.trim().to_string());
                                            }
                                        }
                                    }
                                    "text" => {
                                        if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                            if !t.trim().is_empty() {
                                                body_texts.push(t.trim().to_string());
                                            }
                                        }
                                    }
                                    "tool_use" => {
                                        let name = blk.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                        if let Some(inp) = blk.get("input") {
                                            tool_uses.push((name, inp));
                                        } else {
                                            static EMPTY_OBJ: Json = Json::Obj(Vec::new());
                                            tool_uses.push((name, &EMPTY_OBJ));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }

                    if !think_texts.is_empty() {
                        cur_toks.extend_from_slice(&tok.encode_plain(&think_texts.join("\n")));
                    }
                    cur_toks.push(think_close);
                    if !body_texts.is_empty() {
                        cur_toks.extend_from_slice(&tok.encode_plain(&body_texts.join("\n")));
                    }
                    for (tname, tinput) in tool_uses {
                        append_qwen4_tool_call_tokens(
                            tname,
                            tinput,
                            tool_call_open,
                            tool_call_close,
                            tok,
                            &mut cur_toks,
                        );
                    }
                    cur_toks.push(im_end);
                    cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                } else {
                    // User turn in Anthropic API may carry tool_result blocks + text/image blocks
                    if let Some(content) = msg.get("content") {
                        if let Some(s) = content.as_str() {
                            cur_toks.push(im_start);
                            cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
                            cur_toks.extend_from_slice(&tok.encode_plain(s));
                            cur_toks.push(im_end);
                            cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                        } else if let Some(blocks) = content.as_arr() {
                            let mut user_open = false;
                            let close_user = |cur_toks: &mut Vec<i32>, open: &mut bool| {
                                if *open {
                                    cur_toks.push(im_end);
                                    cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                                    *open = false;
                                }
                            };

                            for blk in blocks {
                                if let Some(s) = blk.as_str() {
                                    if !user_open {
                                        cur_toks.push(im_start);
                                        cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
                                        user_open = true;
                                    }
                                    cur_toks.extend_from_slice(&tok.encode_plain(s));
                                    continue;
                                }
                                let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                                match btype {
                                    "tool_result" => {
                                        close_user(&mut cur_toks, &mut user_open);
                                        cur_toks.push(im_start);
                                        cur_toks.extend_from_slice(&tok.encode_plain("tool\n"));
                                        if blk.get("is_error").and_then(|v| v.as_bool()) == Some(true) {
                                            cur_toks.extend_from_slice(&tok.encode_plain("[TOOL ERROR]\n"));
                                        }
                                        if let Some(c) = blk.get("content") {
                                            if let Some(s) = c.as_str() {
                                                let (clean, stats) = crate::security::sanitize_untrusted_text(s);
                                                if stats.stripped_invisible > 0 || stats.neutralized_tags > 0 {
                                                    eprintln!("[qwen4-server] [SEC-WARN] sanitized Anthropic tool_result (invis={}, tags={})", stats.stripped_invisible, stats.neutralized_tags);
                                                }
                                                cur_toks.extend_from_slice(&tok.encode_plain(&clean));
                                            } else if let Some(sub_arr) = c.as_arr() {
                                                for (si, sub) in sub_arr.iter().enumerate() {
                                                    if si > 0 {
                                                        cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                                                    }
                                                    let stype = sub.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                                                    if stype == "image" {
                                                        if let Some(src) = sub.get("source") {
                                                            if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                                                                let raw = decode_base64(data)?;
                                                                push_encoded_image(
                                                                    raw, has_vision_loaded, vis_start, vis_end,
                                                                    &mut segs, &mut cur_toks, &mut has_images,
                                                                )?;
                                                            }
                                                        }
                                                    } else {
                                                        let st = extract_plain_text(sub);
                                                        let (clean, stats) = crate::security::sanitize_untrusted_text(&st);
                                                        if stats.stripped_invisible > 0 || stats.neutralized_tags > 0 {
                                                            eprintln!("[qwen4-server] [SEC-WARN] sanitized Anthropic tool_result part (invis={}, tags={})", stats.stripped_invisible, stats.neutralized_tags);
                                                        }
                                                        cur_toks.extend_from_slice(&tok.encode_plain(&clean));
                                                    }
                                                }
                                            }
                                        }
                                        cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                                        cur_toks.push(im_end);
                                        cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                                    }
                                    "tool_reference" => {
                                        if !user_open {
                                            cur_toks.push(im_start);
                                            cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
                                            user_open = true;
                                        }
                                        let tname = blk
                                            .get("tool_name")
                                            .or_else(|| blk.get("name"))
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("tool");
                                        cur_toks.extend_from_slice(&tok.encode_plain(&format!("[Tool loaded: {}]\n", tname)));
                                    }
                                    "image" | "image_url" => {
                                        if !user_open {
                                            cur_toks.push(im_start);
                                            cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
                                            user_open = true;
                                        }
                                        let raw_bytes = if let Some(src) = blk.get("source") {
                                            if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                                                decode_base64(data)?
                                            } else if let Some(url) = src.get("url").and_then(|v| v.as_str()) {
                                                load_image_from_url(url)?
                                            } else {
                                                return Err("Unsupported Anthropic image source".into());
                                            }
                                        } else if let Some(url) = blk
                                            .get("image_url")
                                            .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()))
                                            .or_else(|| blk.get("image").and_then(|u| u.as_str()))
                                        {
                                            load_image_from_url(url)?
                                        } else {
                                            return Err("Missing image data".into());
                                        };
                                        push_encoded_image(
                                            raw_bytes, has_vision_loaded, vis_start, vis_end,
                                            &mut segs, &mut cur_toks, &mut has_images,
                                        )?;
                                    }
                                    _ => {
                                        if !user_open {
                                            cur_toks.push(im_start);
                                            cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
                                            user_open = true;
                                        }
                                        let t = blk
                                            .get("text")
                                            .and_then(|v| v.as_str())
                                            .map(|s| s.to_string())
                                            .unwrap_or_else(|| extract_plain_text(blk));
                                        cur_toks.extend_from_slice(&tok.encode_plain(&t));
                                    }
                                }
                            }
                            close_user(&mut cur_toks, &mut user_open);
                        }
                    }
                }
            }
        }
    } else {
        // OpenAI /v1/chat/completions
        if let Some(messages) = body_json.get("messages").and_then(|v| v.as_arr()) {
            let mut injected_tools = false;
            let n_msgs = messages.len();
            for (idx, msg) in messages.iter().enumerate() {
                if idx + 1 == n_msgs && (!segs.is_empty() || !cur_toks.is_empty()) {
                    stable_end_mark = Some((segs.len(), cur_toks.len()));
                }
                let role_raw = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let role = if role_raw == "developer" { "system" } else { role_raw };

                cur_toks.push(im_start);
                cur_toks.extend_from_slice(&tok.encode_plain(&format!("{}\n", role)));

                if role == "assistant" {
                    let rc_str = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default();
                    let text_body = msg.get("content").map(extract_plain_text).unwrap_or_default();

                    if !rc_str.is_empty() || msg.get("tool_calls").is_some() {
                        cur_toks.push(think_open);
                        if !rc_str.is_empty() {
                            cur_toks.extend_from_slice(&tok.encode_plain(&rc_str));
                        }
                        cur_toks.push(think_close);
                        if !text_body.trim().is_empty() {
                            append_assistant_text_with_known_tags(text_body.trim(), tok, &mut cur_toks);
                        }
                        if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_arr()) {
                            for tc in tcs {
                                let func = tc.get("function").unwrap_or(tc);
                                let tname = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                let args_json = match func.get("arguments") {
                                    Some(Json::Str(s)) => Json::parse(s.trim()).unwrap_or(Json::Obj(Vec::new())),
                                    Some(other) => other.clone(),
                                    None => Json::Obj(Vec::new()),
                                };
                                append_qwen4_tool_call_tokens(
                                    tname,
                                    &args_json,
                                    tool_call_open,
                                    tool_call_close,
                                    tok,
                                    &mut cur_toks,
                                );
                            }
                        }
                    } else if !text_body.is_empty() {
                        // Legacy OpenAI text / bridge.mjs: map <think>/<tool_call> tags cleanly while plain-encoding payload
                        if text_body.contains("<think>") {
                            append_assistant_text_with_known_tags(&text_body, tok, &mut cur_toks);
                        } else {
                            cur_toks.push(think_open);
                            cur_toks.push(think_close);
                            append_assistant_text_with_known_tags(&text_body, tok, &mut cur_toks);
                        }
                    }
                } else {
                    if let Some(content) = msg.get("content") {
                        if let Some(s) = content.as_str() {
                            if role == "tool" {
                                let (clean, stats) = crate::security::sanitize_untrusted_text(s);
                                if idx + 3 >= n_msgs && (stats.stripped_invisible > 0 || stats.neutralized_tags > 0) {
                                    eprintln!("[qwen4-server] [SEC-WARN] sanitized OpenAI tool output (invis={}, tags={})", stats.stripped_invisible, stats.neutralized_tags);
                                }
                                if idx + 3 >= n_msgs {
                                    if let Some(pat) = crate::security::scan_injection_heuristics(&clean) {
                                        eprintln!("[qwen4-server] [SEC-WARN] prompt injection pattern in OpenAI tool output: {:?}", pat);
                                    }
                                }
                                cur_toks.extend_from_slice(&tok.encode_plain(&clean));
                            } else {
                                cur_toks.extend_from_slice(&tok.encode_plain(s));
                            }
                        } else if let Some(parts) = content.as_arr() {
                            for part in parts {
                                if let Some(s) = part.as_str() {
                                    if role == "tool" {
                                        let (clean, _) = crate::security::sanitize_untrusted_text(s);
                                        cur_toks.extend_from_slice(&tok.encode_plain(&clean));
                                    } else {
                                        cur_toks.extend_from_slice(&tok.encode_plain(s));
                                    }
                                    continue;
                                }
                                let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                                match ptype {
                                    "text" => {
                                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                            if role == "tool" {
                                                let (clean, stats) = crate::security::sanitize_untrusted_text(t);
                                                if idx + 3 >= n_msgs && (stats.stripped_invisible > 0 || stats.neutralized_tags > 0) {
                                                    eprintln!("[qwen4-server] [SEC-WARN] sanitized OpenAI tool part (invis={}, tags={})", stats.stripped_invisible, stats.neutralized_tags);
                                                }
                                                if idx + 3 >= n_msgs {
                                                    if let Some(pat) = crate::security::scan_injection_heuristics(&clean) {
                                                        eprintln!("[qwen4-server] [SEC-WARN] prompt injection pattern in OpenAI tool part: {:?}", pat);
                                                    }
                                                }
                                                cur_toks.extend_from_slice(&tok.encode_plain(&clean));
                                            } else {
                                                cur_toks.extend_from_slice(&tok.encode_plain(t));
                                            }
                                        }
                                    }
                                    "image_url" | "image" => {
                                        let url = part
                                            .get("image_url")
                                            .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()))
                                            .or_else(|| part.get("image").and_then(|u| u.as_str()))
                                            .ok_or("Missing image_url.url in image content part")?;
                                        let raw_bytes = load_image_from_url(url)?;
                                        push_encoded_image(
                                            raw_bytes, has_vision_loaded, vis_start, vis_end,
                                            &mut segs, &mut cur_toks, &mut has_images,
                                        )?;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    if role == "system" && !tools_prompt.is_empty() && !injected_tools {
                        cur_toks.extend_from_slice(&tok.encode_plain("\n\n"));
                        cur_toks.extend_from_slice(&tok.encode_plain(&tools_prompt));
                        injected_tools = true;
                    }
                    if role == "tool" {
                        cur_toks.extend_from_slice(&tok.encode_plain("\n"));
                    }
                }

                cur_toks.push(im_end);
                cur_toks.extend_from_slice(&tok.encode_plain("\n"));

                if role == "system" && system_end_mark.is_none() {
                    system_end_mark = Some((segs.len(), cur_toks.len()));
                }
            }

            // If OpenAI tools were provided but there was no system message, prepend system block cleanly?
            // Note: keeping it appended before final user turn or handle only if no system msg:
            if !tools_prompt.is_empty() && !injected_tools {
                let mut sys_hdr = Vec::new();
                sys_hdr.push(im_start);
                sys_hdr.extend_from_slice(&tok.encode_plain("system\n"));
                sys_hdr.extend_from_slice(&tok.encode_plain(&tools_prompt));
                sys_hdr.push(im_end);
                sys_hdr.extend_from_slice(&tok.encode_plain("\n"));
                let add_len = sys_hdr.len();
                if let Some(first) = segs.first_mut() {
                    if let SegmentPlan::Tokens(ref mut v) = first {
                        sys_hdr.extend_from_slice(v);
                        *v = sys_hdr;
                    }
                } else {
                    sys_hdr.extend_from_slice(&cur_toks);
                    cur_toks = sys_hdr;
                }
                system_end_mark = Some((0, add_len));
                if let Some((0, off)) = stable_end_mark {
                    stable_end_mark = Some((0, off + add_len));
                }
            }
        } else if let Some(p) = body_json.get("prompt").and_then(|v| v.as_str()) {
            cur_toks.push(im_start);
            cur_toks.extend_from_slice(&tok.encode_plain("user\n"));
            cur_toks.extend_from_slice(&tok.encode_plain(p));
            cur_toks.push(im_end);
            cur_toks.extend_from_slice(&tok.encode_plain("\n"));
        }
    }

    // Record pre_gen_end_mark right BEFORE `<|im_start|>assistant\n<think>` (works for text AND multimodal)
    let pre_gen_end_mark = if !segs.is_empty() || cur_toks.len() > 8 {
        let m = (segs.len(), cur_toks.len());
        if stable_end_mark.is_none() {
            stable_end_mark = Some(m);
        }
        Some(m)
    } else {
        None
    };

    // Standard Qwen4 generation prompt: `<|im_start|>assistant\n<think>` (or `<think></think>` when off)
    cur_toks.push(im_start);
    cur_toks.extend_from_slice(&tok.encode_plain("assistant\n"));
    cur_toks.push(think_open);
    if !enable_thinking {
        cur_toks.push(think_close);
    }

    if !cur_toks.is_empty() {
        segs.push(SegmentPlan::Tokens(cur_toks));
    }

    let openai_prepend_think = api == ApiKind::OpenAiChat && enable_thinking;

    Ok(PromptPlan {
        segs,
        has_images,
        enable_thinking,
        openai_prepend_think,
        system_end_mark,
        stable_end_mark,
        pre_gen_end_mark,
        tool_registry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_image_from_url_utf8_safe_error() {
        let mut s = "http://example.com/".to_string();
        while s.len() < 63 {
            s.push('a');
        }
        s.push('€'); // 3-byte UTF-8 crossing byte index 64
        let err = load_image_from_url(&s).unwrap_err();
        assert!(err.starts_with("Unsupported image URL scheme: "));
    }
}
