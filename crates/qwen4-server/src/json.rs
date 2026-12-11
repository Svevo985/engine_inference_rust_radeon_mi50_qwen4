#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(input: &str) -> Result<Self, String> {
        let b = input.as_bytes();
        let mut p = 0usize;
        let v = Self::parse_val(b, &mut p)?;
        Self::skip_ws(b, &mut p);
        if p < b.len() {
            return Err(format!("Unexpected trailing JSON data at byte {}", p));
        }
        Ok(v)
    }

    fn skip_ws(b: &[u8], p: &mut usize) {
        while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
            *p += 1;
        }
    }

    fn parse_val(b: &[u8], p: &mut usize) -> Result<Self, String> {
        Self::skip_ws(b, p);
        if *p >= b.len() {
            return Err("Unexpected end of JSON".into());
        }
        match b[*p] {
            b'{' => Self::parse_obj(b, p),
            b'[' => Self::parse_arr(b, p),
            b'"' => Self::parse_str(b, p).map(Json::Str),
            b't' => {
                if b[*p..].starts_with(b"true") {
                    *p += 4;
                    Ok(Json::Bool(true))
                } else {
                    Err("Invalid literal".into())
                }
            }
            b'f' => {
                if b[*p..].starts_with(b"false") {
                    *p += 5;
                    Ok(Json::Bool(false))
                } else {
                    Err("Invalid literal".into())
                }
            }
            b'n' => {
                if b[*p..].starts_with(b"null") {
                    *p += 4;
                    Ok(Json::Null)
                } else {
                    Err("Invalid literal".into())
                }
            }
            b'-' | b'0'..=b'9' => Self::parse_num(b, p).map(Json::Num),
            c => Err(format!("Unexpected JSON byte 0x{:02x} at {}", c, *p)),
        }
    }

    fn parse_obj(b: &[u8], p: &mut usize) -> Result<Self, String> {
        *p += 1;
        Self::skip_ws(b, p);
        let mut map = Vec::new();
        if *p < b.len() && b[*p] == b'}' {
            *p += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            Self::skip_ws(b, p);
            let k = Self::parse_str(b, p)?;
            Self::skip_ws(b, p);
            if *p >= b.len() || b[*p] != b':' {
                return Err("Expected ':'".into());
            }
            *p += 1;
            let v = Self::parse_val(b, p)?;
            map.push((k, v));
            Self::skip_ws(b, p);
            if *p >= b.len() {
                return Err("Unterminated object".into());
            }
            if b[*p] == b',' {
                *p += 1;
            } else if b[*p] == b'}' {
                *p += 1;
                break;
            } else {
                return Err("Expected ',' or '}'".into());
            }
        }
        Ok(Json::Obj(map))
    }

    fn parse_arr(b: &[u8], p: &mut usize) -> Result<Self, String> {
        *p += 1;
        Self::skip_ws(b, p);
        let mut arr = Vec::new();
        if *p < b.len() && b[*p] == b']' {
            *p += 1;
            return Ok(Json::Arr(arr));
        }
        loop {
            let v = Self::parse_val(b, p)?;
            arr.push(v);
            Self::skip_ws(b, p);
            if *p >= b.len() {
                return Err("Unterminated array".into());
            }
            if b[*p] == b',' {
                *p += 1;
            } else if b[*p] == b']' {
                *p += 1;
                break;
            } else {
                return Err("Expected ',' or ']'".into());
            }
        }
        Ok(Json::Arr(arr))
    }

    fn parse_hex4(b: &[u8], p: &mut usize) -> Result<u16, String> {
        if *p + 4 > b.len() {
            return Err("Truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&b[*p..*p + 4]).map_err(|_| "Bad UTF-8 in \\u")?;
        let val = u16::from_str_radix(s, 16).map_err(|_| "Invalid hex in \\u")?;
        *p += 4;
        Ok(val)
    }

    fn parse_str(b: &[u8], p: &mut usize) -> Result<String, String> {
        if *p >= b.len() || b[*p] != b'"' {
            return Err("Expected '\"'".into());
        }
        *p += 1;
        let mut raw = Vec::new();
        while *p < b.len() {
            let c = b[*p];
            if c == b'"' {
                *p += 1;
                return Ok(String::from_utf8_lossy(&raw).into_owned());
            }
            if c == b'\\' {
                *p += 1;
                if *p >= b.len() {
                    return Err("Unterminated escape".into());
                }
                let e = b[*p];
                *p += 1;
                match e {
                    b'"' => raw.push(b'"'),
                    b'\\' => raw.push(b'\\'),
                    b'/' => raw.push(b'/'),
                    b'b' => raw.push(0x08),
                    b'f' => raw.push(0x0c),
                    b'n' => raw.push(b'\n'),
                    b'r' => raw.push(b'\r'),
                    b't' => raw.push(b'\t'),
                    b'u' => {
                        let u1 = Self::parse_hex4(b, p)?;
                        let ch = if (0xD800..=0xDBFF).contains(&u1)
                            && *p + 2 <= b.len()
                            && b[*p] == b'\\'
                            && b[*p + 1] == b'u'
                        {
                            *p += 2;
                            let u2 = Self::parse_hex4(b, p)?;
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            char::from_u32(cp).unwrap_or('\u{FFFD}')
                        } else {
                            char::from_u32(u1 as u32).unwrap_or('\u{FFFD}')
                        };
                        let mut tmp = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    other => raw.push(other),
                }
            } else {
                raw.push(c);
                *p += 1;
            }
        }
        Err("Unterminated string".into())
    }

    fn parse_num(b: &[u8], p: &mut usize) -> Result<f64, String> {
        let start = *p;
        while *p < b.len()
            && matches!(b[*p], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        {
            *p += 1;
        }
        let s = std::str::from_utf8(&b[start..*p]).map_err(|_| "Invalid number UTF-8")?;
        s.parse::<f64>().map_err(|_| format!("Invalid JSON number: {}", s))
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Json::Num(n) => Some(*n as f32),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Num(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(p) => Some(p.as_slice()),
            _ => None,
        }
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{}", n));
                }
            }
            Json::Str(s) => {
                out.push('"');
                out.push_str(&json_escape(s));
                out.push('"');
            }
            Json::Arr(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_to(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&json_escape(k));
                    out.push_str("\":");
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip() {
        let src = r#"{"name":"Read","args":{"limit":50,"flag":true,"arr":[1,"a\nb"]}}"#;
        let parsed = Json::parse(src).unwrap();
        assert_eq!(parsed.to_json_string(), src);
    }
}
