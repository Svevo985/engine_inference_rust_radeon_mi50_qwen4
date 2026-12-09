use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Mi50TensorMeta {
    pub dtype: u32,
    pub dims: Vec<u64>,
    pub offset: usize,
    pub bytes: usize,
}

pub struct Mi50File {
    pub mmap: Mmap,
    pub tensors: HashMap<String, Mi50TensorMeta>,
}

impl Mi50File {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let data = &mmap[..];
        assert_eq!(&data[0..4], b"MI50");
        let _ver = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;

        let mut pos = 12usize;
        let mut tensors = HashMap::with_capacity(count);
        for _ in 0..count {
            let nlen = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            let name = String::from_utf8_lossy(&data[pos..pos + nlen]).into_owned();
            pos += nlen;
            let dtype = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let ndims = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            let bytes = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            tensors.insert(name, Mi50TensorMeta { dtype, dims, offset: pos, bytes });
            pos += bytes;
        }
        Ok(Self { mmap, tensors })
    }

    pub fn tensor_slice(&self, name: &str) -> &[u8] {
        let m = &self.tensors[name];
        &self.mmap[m.offset..m.offset + m.bytes]
    }
}
