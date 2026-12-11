use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum GgufError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid GGUF magic")]
    BadMagic,
    #[error("Unsupported GGUF version: {0}")]
    BadVersion(u32),
    #[error("Unexpected EOF")]
    Eof,
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U32(v) => Some(*v),
            GgufValue::I32(v) => Some(*v as u32),
            GgufValue::U64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::I32(v) => Some(*v as f32),
            GgufValue::U32(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            GgufValue::Array(arr) => arr.iter().map(|x| x.as_f32()).collect(),
            _ => None,
        }
    }
    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        match self {
            GgufValue::Array(arr) => arr.iter().map(|x| match x {
                GgufValue::U64(v) => Some(*v),
                GgufValue::I64(v) => Some(*v as u64),
                GgufValue::U32(v) => Some(*v as u64),
                GgufValue::I32(v) => Some(*v as u64),
                _ => None,
            }).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub shard_idx: usize,
    pub data_offset: usize,
}

pub struct GgufModel {
    pub shards: Vec<Mmap>,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.pos + n > self.data.len() {
            return Err(GgufError::Eof);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, GgufError> { Ok(self.read_bytes(1)?[0]) }
    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, GgufError> {
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn read_val(&mut self, t: u32) -> Result<GgufValue, GgufError> {
        Ok(match t {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_u8()? as i8),
            2 => GgufValue::U16(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())),
            3 => GgufValue::I16(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_i32()?),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::Str(self.read_str()?),
            9 => {
                let at = self.read_u32()?;
                let an = self.read_u64()? as usize;
                let mut v = Vec::with_capacity(an.min(1024));
                for _ in 0..an {
                    v.push(self.read_val(at)?);
                }
                GgufValue::Array(v)
            }
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_i64()?),
            12 => GgufValue::F64(self.read_f64()?),
            _ => return Err(GgufError::BadVersion(t)),
        })
    }
}

pub fn discover_shards(first_path: &Path) -> Vec<PathBuf> {
    let s = first_path.to_string_lossy();
    if let Some(idx) = s.find("-00001-of-") {
        let prefix = &s[..idx];
        let suffix = &s[idx + 10..]; // e.g. "00003.gguf"
        if let Some(dot) = suffix.find('.') {
            if let Ok(count) = suffix[..dot].parse::<usize>() {
                let ext = &suffix[dot..];
                let mut paths = Vec::with_capacity(count);
                for i in 1..=count {
                    paths.push(PathBuf::from(format!("{}-{:05}-of-{:05}{}", prefix, i, count, ext)));
                }
                return paths;
            }
        }
    }
    vec![first_path.to_path_buf()]
}

impl GgufModel {
    pub fn open(first_path: &Path) -> Result<Self, GgufError> {
        let paths = discover_shards(first_path);
        let mut shards = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_idx, p) in paths.iter().enumerate() {
            let file = File::open(p)?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            let _ = mmap.advise(memmap2::Advice::Random);
            let mut cur = Cursor { data: &mmap, pos: 0 };

            let magic = cur.read_bytes(4)?;
            if magic != b"GGUF" {
                return Err(GgufError::BadMagic);
            }
            let ver = cur.read_u32()?;
            if ver < 2 || ver > 3 {
                return Err(GgufError::BadVersion(ver));
            }
            let n_tensors = cur.read_u64()? as usize;
            let n_kv = cur.read_u64()? as usize;

            for _ in 0..n_kv {
                let k = cur.read_str()?;
                let t = cur.read_u32()?;
                let v = cur.read_val(t)?;
                if shard_idx == 0 {
                    kv.insert(k, v);
                }
            }

            let alignment = kv.get("general.alignment")
                .and_then(|v| v.as_u32())
                .unwrap_or(32) as usize;

            let mut raw_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.read_str()?;
                let nd = cur.read_u32()? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(cur.read_u64()?);
                }
                let ggml_type = cur.read_u32()?;
                let rel_offset = cur.read_u64()? as usize;
                raw_tensors.push((name, dims, ggml_type, rel_offset));
            }

            let data_start = (cur.pos + alignment - 1) & !(alignment - 1);
            for (name, dims, ggml_type, rel_offset) in raw_tensors {
                tensors.insert(name.clone(), TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    shard_idx,
                    data_offset: data_start + rel_offset,
                });
            }

            shards.push(mmap);
        }

        Ok(Self { shards, kv, tensors })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.shards[info.shard_idx][info.data_offset..]
    }
}
