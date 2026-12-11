use crate::json::{json_escape, Json};
use crate::prompt::ToolRegistry;

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub input: Json,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OutputBlock {
    Thinking(String),
    Text(String),
    ToolUse(ParsedToolCall),
}

fn next_tool_id(seq: usize) -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("toolu_{:x}_{}", ms, seq)
}

fn strip_single_edge_newline(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

/// Parses either Qwen4 native XML (`<function=NAME><parameter=K>V</parameter></function>`)
/// or JSON (`{"name": ..., "arguments": ...}`), preserving exact internal whitespace on strings.
pub fn parse_tool_call_inner(
    inner: &str,
    registry: &ToolRegistry,
    id_seq: usize,
) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let name_end = after_eq.find('>')?;
        let fn_name = after_eq[..name_end].trim();
        if fn_name.is_empty() {
            return None;
        }
        let mut body = &after_eq[name_end + 1..];
        if let Some(fn_close) = body.rfind("</function>") {
            body = &body[..fn_close];
        }

        let mut pairs: Vec<(String, Json)> = Vec::new();
        let mut rest = body;
        while let Some(p_start) = rest.find("<parameter=") {
            let after_p = &rest[p_start + "<parameter=".len()..];
            let Some(k_end) = after_p.find('>') else {
                break;
            };
            let param_name = after_p[..k_end].trim();
            let val_start = &after_p[k_end + 1..];
            let Some(p_close) = val_start.find("</parameter>") else {
                break;
            };
            let raw_val = strip_single_edge_newline(&val_start[..p_close]);
            let coerced = registry.coerce_param(fn_name, param_name, raw_val);
            pairs.push((param_name.to_string(), coerced));
            rest = &val_start[p_close + "</parameter>".len()..];
        }

        return Some(ParsedToolCall {
            id: next_tool_id(id_seq),
            name: fn_name.to_string(),
            input: Json::Obj(pairs),
        });
    }

    if trimmed.starts_with('{') {
        if let Ok(obj) = Json::parse(trimmed) {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    obj.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                })?
                .trim()
                .to_string();
            if name.is_empty() {
                return None;
            }
            let args_raw = obj
                .get("arguments")
                .or_else(|| obj.get("input"))
                .or_else(|| obj.get("function").and_then(|f| f.get("arguments")));
            let input = match args_raw {
                Some(Json::Str(s)) => Json::parse(s.trim()).unwrap_or(Json::Obj(Vec::new())),
                Some(Json::Obj(pairs)) => Json::Obj(pairs.clone()),
                _ => Json::Obj(Vec::new()),
            };
            return Some(ParsedToolCall {
                id: next_tool_id(id_seq),
                name,
                input,
            });
        }
    }

    None
}

pub fn parse_qwen_output(
    raw: &str,
    prefilled_think: bool,
    registry: &ToolRegistry,
) -> Vec<OutputBlock> {
    let mut blocks = Vec::new();
    let mut seq = 0usize;

    let mut rest = raw;
    if prefilled_think {
        let s = rest.strip_prefix("<think>").unwrap_or(rest);
        if let Some(close_pos) = s.find("</think>") {
            let t = s[..close_pos].trim();
            if !t.is_empty() {
                blocks.push(OutputBlock::Thinking(t.to_string()));
            }
            rest = &s[close_pos + "</think>".len()..];
        } else if let Some(tc_pos) = s.find("<tool_call>") {
            let t = s[..tc_pos].trim();
            if !t.is_empty() {
                blocks.push(OutputBlock::Thinking(t.to_string()));
            }
            rest = &s[tc_pos..];
        } else {
            let t = s.trim();
            if !t.is_empty() {
                blocks.push(OutputBlock::Thinking(t.to_string()));
            }
            return blocks;
        }
    }

    while !rest.is_empty() {
        let next_tc = rest.find("<tool_call>");
        let next_fn = rest.find("<function=");
        let next_think = rest.find("<think>");

        let earliest = [
            next_think.map(|p| (p, 0usize)),
            next_tc.map(|p| (p, 1usize)),
            next_fn.map(|p| (p, 2usize)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|(p, _)| *p);

        let Some((pos, kind)) = earliest else {
            let t = rest.trim();
            if !t.is_empty() {
                blocks.push(OutputBlock::Text(t.to_string()));
            }
            break;
        };

        if pos > 0 {
            let pre = rest[..pos].trim();
            if !pre.is_empty() {
                blocks.push(OutputBlock::Text(pre.to_string()));
            }
        }

        if kind == 0 {
            let after = &rest[pos + "<think>".len()..];
            if let Some(end) = after.find("</think>") {
                let t = after[..end].trim();
                if !t.is_empty() {
                    blocks.push(OutputBlock::Thinking(t.to_string()));
                }
                rest = &after[end + "</think>".len()..];
            } else {
                let t = after.trim();
                if !t.is_empty() {
                    blocks.push(OutputBlock::Thinking(t.to_string()));
                }
                break;
            }
        } else if kind == 1 {
            let after = &rest[pos + "<tool_call>".len()..];
            if let Some(end) = after.find("</tool_call>") {
                let inner = &after[..end];
                if let Some(tc) = parse_tool_call_inner(inner, registry, seq) {
                    seq += 1;
                    blocks.push(OutputBlock::ToolUse(tc));
                } else if !inner.trim().is_empty() {
                    blocks.push(OutputBlock::Text(rest[pos..pos + "<tool_call>".len() + end + "</tool_call>".len()].to_string()));
                }
                rest = &after[end + "</tool_call>".len()..];
            } else {
                if let Some(tc) = parse_tool_call_inner(after, registry, seq) {
                    blocks.push(OutputBlock::ToolUse(tc));
                } else if !after.trim().is_empty() {
                    blocks.push(OutputBlock::Text(rest[pos..].trim().to_string()));
                }
                break;
            }
        } else {
            let after = &rest[pos..];
            if let Some(end) = after.find("</function>") {
                let block_len = end + "</function>".len();
                let inner = &after[..block_len];
                if let Some(tc) = parse_tool_call_inner(inner, registry, seq) {
                    seq += 1;
                    blocks.push(OutputBlock::ToolUse(tc));
                } else {
                    blocks.push(OutputBlock::Text(inner.to_string()));
                }
                rest = &after[block_len..];
            } else {
                blocks.push(OutputBlock::Text(after.trim().to_string()));
                break;
            }
        }
    }

    blocks
}

fn sse_event(event: &str, data: &str) -> String {
    format!("event: {}\ndata: {}\n\n", event, data)
}

pub fn format_anthropic_nonstream_json(
    msg_id: &str,
    model: &str,
    blocks: &[OutputBlock],
    stop_reason: &str,
    input_tokens: usize,
    output_tokens: usize,
) -> String {
    let mut parts = Vec::with_capacity(blocks.len());
    for b in blocks {
        match b {
            OutputBlock::Thinking(t) => {
                parts.push(format!(
                    "{{\"type\":\"thinking\",\"thinking\":\"{}\",\"signature\":\"local-qwen4\"}}",
                    json_escape(t)
                ));
            }
            OutputBlock::Text(t) => {
                parts.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(t)));
            }
            OutputBlock::ToolUse(tc) => {
                parts.push(format!(
                    "{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    tc.input.to_json_string()
                ));
            }
        }
    }
    if parts.is_empty() {
        parts.push(r#"{"type":"text","text":""}"#.to_string());
    }
    format!(
        "{{\"id\":\"{}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{}\",\"content\":[{}],\"stop_reason\":\"{}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
        json_escape(msg_id),
        json_escape(model),
        parts.join(","),
        json_escape(stop_reason),
        input_tokens,
        output_tokens
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Thinking,
    Text,
    ToolCallXml,
    ToolCallBareFn,
}

/// Incremental streaming parser translating raw Qwen4 deltas into Anthropic SSE events.
pub struct AnthropicSseParser {
    mode: ParseMode,
    buf: String,
    block_index: usize,
    active_block: Option<ActiveBlock>,
    tool_seq: usize,
    pub has_tool_use: bool,
    has_tools_enabled: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    Thinking,
    Text,
}

fn partial_tag_holdback(s: &str, tags: &[&str]) -> usize {
    let mut earliest = s.len();
    for (idx, _) in s.match_indices('<') {
        let tail = &s[idx..];
        if tags.iter().any(|t| t.starts_with(tail)) {
            earliest = earliest.min(idx);
        }
    }
    earliest
}

impl AnthropicSseParser {
    pub fn new(enable_thinking: bool, has_tools_enabled: bool) -> Self {
        Self {
            mode: if enable_thinking { ParseMode::Thinking } else { ParseMode::Text },
            buf: String::new(),
            block_index: 0,
            active_block: None,
            tool_seq: 0,
            has_tool_use: false,
            has_tools_enabled,
        }
    }

    pub fn is_thinking(&self) -> bool {
        self.mode == ParseMode::Thinking
    }

    fn close_active_block(&mut self, out: &mut String) {
        if let Some(ab) = self.active_block.take() {
            if ab == ActiveBlock::Thinking {
                out.push_str(&sse_event(
                    "content_block_delta",
                    &format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"local-qwen4\"}}}}",
                        self.block_index
                    ),
                ));
            }
            out.push_str(&sse_event(
                "content_block_stop",
                &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", self.block_index),
            ));
            self.block_index += 1;
        }
    }

    fn emit_thinking_delta(&mut self, delta: &str, out: &mut String) {
        if delta.is_empty() {
            return;
        }
        if self.active_block.is_none() {
            out.push_str(&sse_event(
                "content_block_start",
                &format!(
                    "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}",
                    self.block_index
                ),
            ));
            self.active_block = Some(ActiveBlock::Thinking);
        }
        out.push_str(&sse_event(
            "content_block_delta",
            &format!(
                "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                self.block_index,
                json_escape(delta)
            ),
        ));
    }

    fn emit_text_delta(&mut self, delta: &str, out: &mut String) {
        if delta.is_empty() {
            return;
        }
        if self.active_block.is_none() {
            // Avoid emitting pure leading newlines right after </think> before <tool_call>
            if delta.trim().is_empty() {
                return;
            }
            out.push_str(&sse_event(
                "content_block_start",
                &format!(
                    "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}",
                    self.block_index
                ),
            ));
            self.active_block = Some(ActiveBlock::Text);
        }
        out.push_str(&sse_event(
            "content_block_delta",
            &format!(
                "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}",
                self.block_index,
                json_escape(delta)
            ),
        ));
    }

    fn emit_tool_use(&mut self, tc: ParsedToolCall, out: &mut String) {
        self.close_active_block(out);
        let idx = self.block_index;
        self.block_index += 1;
        self.has_tool_use = true;
        out.push_str(&sse_event(
            "content_block_start",
            &format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{{}}}}}}",
                idx,
                json_escape(&tc.id),
                json_escape(&tc.name)
            ),
        ));
        out.push_str(&sse_event(
            "content_block_delta",
            &format!(
                "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}",
                idx,
                json_escape(&tc.input.to_json_string())
            ),
        ));
        out.push_str(&sse_event(
            "content_block_stop",
            &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", idx),
        ));
    }

    pub fn push_delta(&mut self, piece: &str, registry: &ToolRegistry) -> String {
        self.buf.push_str(piece);
        let mut sse = String::new();

        loop {
            match self.mode {
                ParseMode::Thinking => {
                    if self.buf.starts_with("<think>") && self.active_block.is_none() {
                        self.buf.drain(..7);
                    }
                    let c_end = self.buf.find("</think>");
                    let tc_start = if self.has_tools_enabled { self.buf.find("<tool_call>") } else { None };
                    let next = [c_end.map(|p| (p, 0usize)), tc_start.map(|p| (p, 1usize))]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(p, _)| *p);
                    if let Some((pos, kind)) = next {
                        let before = self.buf[..pos].to_string();
                        self.emit_thinking_delta(&before, &mut sse);
                        self.close_active_block(&mut sse);
                        if kind == 0 {
                            self.buf.drain(..pos + "</think>".len());
                            self.mode = ParseMode::Text;
                        } else {
                            self.buf.drain(..pos + "<tool_call>".len());
                            self.mode = ParseMode::ToolCallXml;
                        }
                        continue;
                    }
                    let tags: &[&str] = if self.has_tools_enabled {
                        &["<think>", "</think>", "<tool_call>"]
                    } else {
                        &["</think>", "<think>"]
                    };
                    let safe = partial_tag_holdback(&self.buf, tags);
                    if safe > 0 {
                        let emit: String = self.buf.drain(..safe).collect();
                        self.emit_thinking_delta(&emit, &mut sse);
                    }
                    break;
                }
                ParseMode::Text => {
                    let tc_pos = if self.has_tools_enabled { self.buf.find("<tool_call>") } else { None };
                    let fn_pos = if self.has_tools_enabled { self.buf.find("<function=") } else { None };
                    let next = [tc_pos.map(|p| (p, 0usize)), fn_pos.map(|p| (p, 1usize))]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(p, _)| *p);
                    if let Some((pos, kind)) = next {
                        let before = self.buf[..pos].to_string();
                        self.emit_text_delta(&before, &mut sse);
                        self.close_active_block(&mut sse);
                        if kind == 0 {
                            self.buf.drain(..pos + "<tool_call>".len());
                            self.mode = ParseMode::ToolCallXml;
                        } else {
                            self.buf.drain(..pos);
                            self.mode = ParseMode::ToolCallBareFn;
                        }
                        continue;
                    }
                    if self.has_tools_enabled {
                        let safe = partial_tag_holdback(&self.buf, &["<tool_call>", "<function="]);
                        if safe > 0 {
                            let emit: String = self.buf.drain(..safe).collect();
                            self.emit_text_delta(&emit, &mut sse);
                        }
                    } else if !self.buf.is_empty() {
                        let emit = std::mem::take(&mut self.buf);
                        self.emit_text_delta(&emit, &mut sse);
                    }
                    break;
                }
                ParseMode::ToolCallXml => {
                    if let Some(end) = self.buf.find("</tool_call>") {
                        let inner: String = self.buf.drain(..end).collect();
                        self.buf.drain(.."</tool_call>".len());
                        self.tool_seq += 1;
                        if let Some(tc) = parse_tool_call_inner(&inner, registry, self.tool_seq) {
                            self.emit_tool_use(tc, &mut sse);
                        } else if !inner.trim().is_empty() {
                            self.emit_text_delta(&format!("<tool_call>{}</tool_call>", inner), &mut sse);
                        }
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    break;
                }
                ParseMode::ToolCallBareFn => {
                    if let Some(end) = self.buf.find("</function>") {
                        let end_total = end + "</function>".len();
                        let inner: String = self.buf.drain(..end_total).collect();
                        self.tool_seq += 1;
                        if let Some(tc) = parse_tool_call_inner(&inner, registry, self.tool_seq) {
                            self.emit_tool_use(tc, &mut sse);
                        } else {
                            self.emit_text_delta(&inner, &mut sse);
                        }
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    break;
                }
            }
        }
        sse
    }

    pub fn finish(&mut self, registry: &ToolRegistry) -> String {
        let mut sse = String::new();
        let rem = std::mem::take(&mut self.buf);
        match self.mode {
            ParseMode::Thinking => {
                if !rem.is_empty() {
                    self.emit_thinking_delta(&rem, &mut sse);
                }
                self.close_active_block(&mut sse);
            }
            ParseMode::Text => {
                if !rem.is_empty() {
                    self.emit_text_delta(&rem, &mut sse);
                }
                self.close_active_block(&mut sse);
            }
            ParseMode::ToolCallXml | ParseMode::ToolCallBareFn => {
                self.tool_seq += 1;
                if let Some(tc) = parse_tool_call_inner(&rem, registry, self.tool_seq) {
                    self.emit_tool_use(tc, &mut sse);
                } else if !rem.trim().is_empty() {
                    self.emit_text_delta(&rem, &mut sse);
                    self.close_active_block(&mut sse);
                }
            }
        }
        if self.block_index == 0 {
            sse.push_str(&sse_event(
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            ));
            sse.push_str(&sse_event(
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ));
        }
        sse
    }
}

/// Incremental stop-sequence filter preventing partial stop strings from leaking during SSE.
pub struct StopFilter {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self { stops, max_len, buf: String::new() }
    }

    /// Returns `(safe_chunk_to_emit, matched_stop_sequence)`.
    pub fn push(&mut self, piece: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (piece.to_string(), None);
        }
        self.buf.push_str(piece);

        let mut earliest: Option<(usize, String)> = None;
        for st in &self.stops {
            if let Some(pos) = self.buf.find(st.as_str()) {
                if earliest.as_ref().map(|(ep, _)| pos < *ep).unwrap_or(true) {
                    earliest = Some((pos, st.clone()));
                }
            }
        }
        if let Some((pos, st)) = earliest {
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            return (emit, Some(st));
        }

        let keep = self.max_len.saturating_sub(1);
        if self.buf.len() > keep {
            let mut cut = self.buf.len() - keep;
            while cut > 0 && !self.buf.is_char_boundary(cut) {
                cut -= 1;
            }
            let emit: String = self.buf.drain(..cut).collect();
            (emit, None)
        } else {
            (String::new(), None)
        }
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::{ParamType, ToolSchema};
    use std::collections::HashMap;

    #[test]
    fn test_xml_tool_call_coercion_and_whitespace() {
        let mut params = HashMap::new();
        params.insert("limit".into(), ParamType::Integer);
        params.insert("old_string".into(), ParamType::String);
        let reg = ToolRegistry {
            tools: vec![ToolSchema { name: "Edit".into(), params }],
        };
        let raw = "\n<function=Edit>\n<parameter=limit>\n50\n</parameter>\n<parameter=old_string>\n    fn foo() {\n        1\n    }\n</parameter>\n</function>\n";
        let tc = parse_tool_call_inner(raw, &reg, 1).unwrap();
        assert_eq!(tc.name, "Edit");
        assert_eq!(tc.input.get("limit"), Some(&Json::Num(50.0)));
        assert_eq!(
            tc.input.get("old_string"),
            Some(&Json::Str("    fn foo() {\n        1\n    }".into()))
        );
    }

    #[test]
    fn test_anthropic_stream_split_tags() {
        let reg = ToolRegistry::default();
        let mut p = AnthropicSseParser::new(true, true);
        let s1 = p.push_delta("Let's check</th", &reg);
        assert!(s1.contains("Let's check"));
        assert!(!s1.contains("</th"));
        let s2 = p.push_delta("ink>\n<tool_ca", &reg);
        assert!(s2.contains("signature_delta"));
        let s3 = p.push_delta("ll>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", &reg);
        assert!(s3.contains("\"type\":\"tool_use\""));
        assert!(s3.contains("\"name\":\"Bash\""));
        assert!(p.has_tool_use);
    }

    #[test]
    fn test_stop_filter_split() {
        let mut sf = StopFilter::new(vec!["STOP_HERE".into()]);
        let (e1, m1) = sf.push("hello STOP_");
        assert!(m1.is_none());
        let (e2, m2) = sf.push("HERE trailing");
        assert_eq!(format!("{}{}", e1, e2), "hello ");
        assert_eq!(m2, Some("STOP_HERE".into()));
    }
}
