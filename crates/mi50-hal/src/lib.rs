use std::ffi::{c_char, c_void, CString};
use std::ptr;
use thiserror::Error;

pub type HipDeviceptr = *mut c_void;
pub type HipStream = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;

#[derive(Error, Debug)]
pub enum HipError {
    #[error("HIP error code {0}")]
    Code(i32),
    #[error("Nul byte in string")]
    Nul(#[from] std::ffi::NulError),
}

pub type Result<T> = std::result::Result<T, HipError>;

#[inline]
fn check(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(HipError::Code(code))
    }
}

extern "C" {
    fn hipInit(flags: u32) -> i32;
    fn hipSetDevice(device_id: i32) -> i32;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn hipMalloc(ptr: *mut HipDeviceptr, size: usize) -> i32;
    fn hipFree(ptr: HipDeviceptr) -> i32;
    fn hipMemsetAsync(dst: HipDeviceptr, value: i32, size_bytes: usize, stream: HipStream) -> i32;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn hipHostFree(ptr: *mut c_void) -> i32;
    fn hipMemcpyHtoDAsync(dst: HipDeviceptr, src: *const c_void, size: usize, stream: HipStream) -> i32;
    fn hipMemcpyDtoHAsync(dst: *mut c_void, src: HipDeviceptr, size: usize, stream: HipStream) -> i32;
    fn hipStreamCreate(stream: *mut HipStream) -> i32;
    fn hipStreamDestroy(stream: HipStream) -> i32;
    fn hipMemcpyAsync(dst: *mut c_void, src: *const c_void, sizeBytes: usize, kind: i32, stream: HipStream) -> i32;
    fn hipStreamSynchronize(stream: HipStream) -> i32;
    fn hipStreamBeginCapture(stream: HipStream, mode: i32) -> i32;
    fn hipStreamEndCapture(stream: HipStream, pGraph: *mut HipGraph) -> i32;
    fn hipGraphInstantiate(pGraphExec: *mut HipGraphExec, graph: HipGraph, pErrorNode: *mut c_void, pLogBuffer: *mut c_void, bufferSize: usize) -> i32;
    fn hipGraphLaunch(graphExec: HipGraphExec, stream: HipStream) -> i32;
    fn hipGraphDestroy(graph: HipGraph) -> i32;
    fn hipGraphExecDestroy(graphExec: HipGraphExec) -> i32;
    fn hipModuleLoadData(module: *mut HipModule, image: *const c_void) -> i32;
    fn hipModuleUnload(module: HipModule) -> i32;
    fn hipModuleGetFunction(func: *mut HipFunction, module: HipModule, kname: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        f: HipFunction,
        grid_x: u32, grid_y: u32, grid_z: u32,
        block_x: u32, block_y: u32, block_z: u32,
        shared_mem_bytes: u32,
        stream: HipStream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    fn hipEventCreate(event: *mut HipEvent) -> i32;
    fn hipEventDestroy(event: HipEvent) -> i32;
    fn hipEventRecord(event: HipEvent, stream: HipStream) -> i32;
    fn hipEventSynchronize(event: HipEvent) -> i32;
    fn hipEventElapsedTime(ms: *mut f32, start: HipEvent, stop: HipEvent) -> i32;
}

pub fn init(device_id: i32) -> Result<()> {
    unsafe {
        check(hipInit(0))?;
        check(hipSetDevice(device_id))?;
    }
    Ok(())
}

pub fn mem_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    unsafe { check(hipMemGetInfo(&mut free, &mut total))?; }
    Ok((free, total))
}

pub struct DeviceBuffer {
    pub ptr: HipDeviceptr,
    pub size: usize,
}

impl DeviceBuffer {
    pub fn zero(&self, stream: &Stream) -> Result<()> {
        unsafe { check(hipMemsetAsync(self.ptr, 0, self.size, stream.raw)) }
    }
    pub fn alloc(size: usize) -> Result<Self> {
        let mut ptr: HipDeviceptr = ptr::null_mut();
        unsafe { check(hipMalloc(&mut ptr, size))?; }
        Ok(Self { ptr, size })
    }

    pub fn copy_from_device_async(&self, src: &DeviceBuffer, bytes: usize, stream: &Stream) -> Result<()> {
        assert!(bytes <= self.size && bytes <= src.size);
        unsafe { check(hipMemcpyAsync(self.ptr, src.ptr, bytes, 3, stream.raw)) } // 3 = hipMemcpyDeviceToDevice
    }

    /// Copia asincrona D2D (VRAM -> VRAM) con offset espliciti su sorgente e destinazione.
    pub fn copy_dev_offset_d2d_async(
        &self,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        bytes: usize,
        stream: &Stream,
    ) -> Result<()> {
        assert!(dst_offset + bytes <= self.size && src_offset + bytes <= src.size);
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check(hipMemcpyAsync(
                self.ptr.add(dst_offset),
                src.ptr.add(src_offset),
                bytes,
                3, // hipMemcpyDeviceToDevice
                stream.raw,
            ))
        }
    }

    /// # Safety
    /// Caller must ensure `src_ptr` is a valid device pointer with at least `bytes` readable bytes.
    pub unsafe fn copy_from_device_ptr_async(&self, src_ptr: *const c_void, bytes: usize, stream: &Stream) -> Result<()> {
        assert!(bytes <= self.size);
        check(hipMemcpyAsync(self.ptr, src_ptr, bytes, 3, stream.raw))
    }

    pub fn copy_from_host<T>(&self, data: &[T], stream: &Stream) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        assert!(bytes <= self.size);
        unsafe {
            check(hipMemcpyHtoDAsync(self.ptr, data.as_ptr() as *const c_void, bytes, stream.raw))
        }
    }

    pub fn copy_from_host_at(&self, data: &[u8], dst_offset: usize, stream: &Stream) -> Result<()> {
        assert!(dst_offset + data.len() <= self.size);
        unsafe {
            check(hipMemcpyHtoDAsync(
                self.ptr.add(dst_offset),
                data.as_ptr() as *const c_void,
                data.len(),
                stream.raw,
            ))
        }
    }

    pub fn copy_to_host<T>(&self, data: &mut [T], stream: &Stream) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        assert!(bytes <= self.size);
        unsafe {
            check(hipMemcpyDtoHAsync(data.as_mut_ptr() as *mut c_void, self.ptr, bytes, stream.raw))
        }
    }

    /// Copia asincrona GPU -> Host a partire da uno specifico offset in byte (usata per snapshot multi-slot).
    pub fn copy_to_host_at(&self, data: &mut [u8], src_offset: usize, stream: &Stream) -> Result<()> {
        assert!(src_offset + data.len() <= self.size);
        unsafe {
            check(hipMemcpyDtoHAsync(
                data.as_mut_ptr() as *mut c_void,
                self.ptr.add(src_offset),
                data.len(),
                stream.raw,
            ))
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = hipFree(self.ptr); }
        }
    }
}

pub struct PinnedBuffer {
    pub ptr: *mut c_void,
    pub size: usize,
}

impl PinnedBuffer {
    pub fn alloc(size: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe { check(hipHostMalloc(&mut ptr, size, 0))?; }
        Ok(Self { ptr, size })
    }

    pub fn as_slice_mut<T>(&mut self, len: usize) -> &mut [T] {
        assert!(len * std::mem::size_of::<T>() <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = hipHostFree(self.ptr); }
        }
    }
}

pub struct Stream {
    pub raw: HipStream,
}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut raw: HipStream = ptr::null_mut();
        unsafe { check(hipStreamCreate(&mut raw))?; }
        Ok(Self { raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe { check(hipStreamSynchronize(self.raw)) }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { let _ = hipStreamDestroy(self.raw); }
        }
    }
}

pub struct Event {
    pub raw: HipEvent,
}

impl Event {
    pub fn new() -> Result<Self> {
        let mut raw: HipEvent = ptr::null_mut();
        unsafe { check(hipEventCreate(&mut raw))?; }
        Ok(Self { raw })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        unsafe { check(hipEventRecord(self.raw, stream.raw)) }
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe { check(hipEventSynchronize(self.raw)) }
    }

    pub fn elapsed_ms(start: &Event, stop: &Event) -> Result<f32> {
        let mut ms = 0.0f32;
        unsafe { check(hipEventElapsedTime(&mut ms, start.raw, stop.raw))?; }
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { let _ = hipEventDestroy(self.raw); }
        }
    }
}

pub struct Module {
    pub raw: HipModule,
}

impl Module {
    pub fn load_bytes(hsaco: &[u8]) -> Result<Self> {
        let mut raw: HipModule = ptr::null_mut();
        unsafe { check(hipModuleLoadData(&mut raw, hsaco.as_ptr() as *const c_void))?; }
        Ok(Self { raw })
    }

    pub fn get_function(&self, name: &str) -> Result<Function> {
        let cname = CString::new(name)?;
        let mut raw: HipFunction = ptr::null_mut();
        unsafe { check(hipModuleGetFunction(&mut raw, self.raw, cname.as_ptr()))?; }
        Ok(Function { raw })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { let _ = hipModuleUnload(self.raw); }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Function {
    pub raw: HipFunction,
}

impl Function {
    /// # Safety
    /// Caller must ensure `params` pointers match kernel signature and remain valid until launch returns.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &Stream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        check(hipModuleLaunchKernel(
            self.raw,
            grid.0, grid.1, grid.2,
            block.0, block.1, block.2,
            shared_mem_bytes,
            stream.raw,
            params.as_mut_ptr(),
            ptr::null_mut(),
        ))
    }
}

pub static MOE_HC_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_hc.hsaco"));

pub static SEQ_HYBRID_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/seq_hybrid.hsaco"));

pub struct GraphExec {
    pub raw: HipGraphExec,
}

impl GraphExec {
    pub fn capture<F: FnOnce() -> Result<()>>(stream: &Stream, f: F) -> Result<Self> {
        unsafe { check(hipStreamBeginCapture(stream.raw, 0))?; }
        let res = f();
        let mut graph: HipGraph = ptr::null_mut();
        unsafe { check(hipStreamEndCapture(stream.raw, &mut graph))?; }
        if let Err(e) = res {
            unsafe { if !graph.is_null() { let _ = hipGraphDestroy(graph); } }
            return Err(e);
        }
        let mut exec: HipGraphExec = ptr::null_mut();
        let rc = unsafe { hipGraphInstantiate(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) };
        unsafe { if !graph.is_null() { let _ = hipGraphDestroy(graph); } }
        check(rc)?;
        Ok(Self { raw: exec })
    }

    pub fn launch(&self, stream: &Stream) -> Result<()> {
        unsafe { check(hipGraphLaunch(self.raw, stream.raw)) }
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { let _ = hipGraphExecDestroy(self.raw); }
        }
    }
}

pub const VERIFY_M3_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/verify_m3.hsaco"));

pub const VERIFY_M2_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/verify_m2.hsaco"));

pub const PREFILL_TILED_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_tiled.hsaco"));

pub const VISION_VIT_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision_vit.hsaco"));

pub const MULTI_DECODE_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/multi_decode.hsaco"));

extern "C" {
    fn mi50_stbi_load_from_memory(buf: *const u8, len: i32, x: *mut i32, y: *mut i32) -> *mut u8;
    fn mi50_stbi_image_free(ptr: *mut u8);
}

/// Decodifica PNG/JPEG/BMP/TGA/GIF da memoria in RGB8 interleavato (`H * W * 3` byte).
pub fn decode_image_rgb(bytes: &[u8]) -> std::result::Result<(Vec<u8>, u32, u32), String> {
    if bytes.is_empty() || bytes.len() > i32::MAX as usize {
        return Err("Empty or oversized image buffer".into());
    }
    let mut w: i32 = 0;
    let mut h: i32 = 0;
    let ptr = unsafe { mi50_stbi_load_from_memory(bytes.as_ptr(), bytes.len() as i32, &mut w, &mut h) };
    if ptr.is_null() || w <= 0 || h <= 0 {
        if !ptr.is_null() {
            unsafe { mi50_stbi_image_free(ptr); }
        }
        return Err("stb_image decode failed (unsupported or corrupt image)".into());
    }
    let len = (w as usize) * (h as usize) * 3;
    let out = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    unsafe { mi50_stbi_image_free(ptr); }
    Ok((out, w as u32, h as u32))
}
