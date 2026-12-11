use mi50_hal::{DeviceBuffer, Event, Function, GraphExec, Module, PinnedBuffer, Stream};
use qwen4_format::gguf::GgufModel;
use qwen4_format::ple::PleEngine;
use qwen4_format::quants::{dequantize_row, ggml_type_block_size};
use std::ffi::c_void;
use std::path::Path;

use crate::mi50q::Mi50File;

pub struct TensorBuf {
    pub buf: DeviceBuffer,
    pub dtype: u32,
    pub qs_ptr: *mut c_void,
    pub qh_ptr: *mut c_void,
    pub scale_ptr: *mut c_void,
}
impl TensorBuf { pub fn ptr(&self) -> *mut c_void { self.buf.ptr } }

fn copy_staged(dst: &DeviceBuffer, bytes: &[u8], stage: &mut PinnedBuffer, stream: &Stream) -> mi50_hal::Result<()> {
    let chunk = stage.size;
    let mut off = 0usize;
    while off < bytes.len() {
        let len = (bytes.len() - off).min(chunk);
        stage.as_slice_mut::<u8>(len).copy_from_slice(&bytes[off..off + len]);
        dst.copy_from_host_at(&stage.as_slice_mut::<u8>(len), off, stream)?;
        stream.synchronize()?;
        off += len;
    }
    Ok(())
}

fn upload_tb(mi50: &Mi50File, name: &str, stage: &mut PinnedBuffer, stream: &Stream) -> mi50_hal::Result<TensorBuf> {
    let meta = &mi50.tensors[name];
    let s = mi50.tensor_slice(name);
    let buf = DeviceBuffer::alloc(s.len())?;
    copy_staged(&buf, s, stage, stream)?;
    // Calcolo puntatori piani separati nel layout SoA (qs contigui, opzionale qh, poi scale/min)
    let qs_ptr = buf.ptr;
    let (qh_ptr, scale_ptr) = unsafe {
        match meta.dtype {
            4 => (std::ptr::null_mut(), buf.ptr.add((s.len() / 20) * 16)), // Q4SoA: 16B qs + 4B half2 dm
            5 => (
                buf.ptr.add((s.len() / 24) * 16),                           // Q5SoA: 16B qs + 4B qh + 4B dm
                buf.ptr.add((s.len() / 24) * 20),
            ),
            8 => (std::ptr::null_mut(), buf.ptr.add((s.len() / 34) * 32)), // Q8SoA: 32B qs + 2B half d
            _ => (std::ptr::null_mut(), std::ptr::null_mut()),
        }
    };
    Ok(TensorBuf { buf, dtype: meta.dtype, qs_ptr, qh_ptr, scale_ptr })
}

fn upload_tensor(mi50: &Mi50File, name: &str, stage: &mut PinnedBuffer, stream: &Stream) -> mi50_hal::Result<DeviceBuffer> {
    let s = mi50.tensor_slice(name);
    let buf = DeviceBuffer::alloc(s.len())?;
    copy_staged(&buf, s, stage, stream)?;
    Ok(buf)
}

pub struct HcWeights { pub norm: DeviceBuffer, pub down_inject: TensorBuf, pub up: TensorBuf }
pub struct PleWeights {
    pub key: TensorBuf, pub value: TensorBuf,
    pub norm_key: DeviceBuffer, pub norm_query: DeviceBuffer,
    pub norm_conv: DeviceBuffer, pub conv1d: DeviceBuffer,
}
pub struct SsmWeights {
    pub qkv_gate: TensorBuf, pub beta_alpha: TensorBuf,
    pub conv1d: DeviceBuffer, pub dt_bias: DeviceBuffer, pub ssm_a: DeviceBuffer,
    pub ssm_norm: DeviceBuffer, pub ssm_out: TensorBuf,
}
pub struct QsaWeights {
    pub qkv_proj: Option<TensorBuf>,
    pub q_proj: Option<TensorBuf>, pub k_proj: Option<TensorBuf>, pub v_proj: Option<TensorBuf>,
    pub q_norm: DeviceBuffer, pub k_norm: DeviceBuffer, pub out_proj: TensorBuf,
    pub idx_q_proj: TensorBuf, pub idx_k_proj: TensorBuf,
    pub idx_q_norm: DeviceBuffer, pub idx_k_norm: DeviceBuffer,
}
pub enum AttnBlock { Ssm(SsmWeights), Qsa(QsaWeights) }
pub struct LayerWeights {
    pub hc_attn: HcWeights, pub attn: AttnBlock, pub hc_ffn: HcWeights,
    pub ffn_gate_inp: DeviceBuffer, pub ffn_gate_inp_dtype: u32,
    pub ffn_gate_exps: TensorBuf,
    pub ffn_up_exps: TensorBuf, pub ffn_down_exps: TensorBuf,
    pub ffn_gate_inp_shexp: DeviceBuffer, pub ffn_gate_shexp: TensorBuf,
    pub ffn_up_shexp: TensorBuf, pub ffn_down_shexp: TensorBuf,
}

pub struct Qwen4Engine<'a> {
    pub stream: Stream, pub ple: PleEngine<'a>, pub ple_w: PleWeights,
    pub tok_embd_bytes: &'a [u8], pub tok_embd_type: u32, pub tok_embd_row_bytes: usize,
    pub layers: Vec<LayerWeights>,
    pub out_hc_norm: DeviceBuffer, pub out_hc_down: TensorBuf, pub out_hc_up: TensorBuf, pub out_weight: TensorBuf,
    pub ple_conv_hist: DeviceBuffer,
    pub ssm_conv_states: Vec<DeviceBuffer>, pub ssm_m_states: Vec<DeviceBuffer>,
    pub max_ctx: usize,
    pub qsa_k_caches: Vec<DeviceBuffer>, pub qsa_v_caches: Vec<DeviceBuffer>,
    pub qsa_idx_k_rings: Vec<DeviceBuffer>,
    pub qsa_idx_pool_qs: Vec<DeviceBuffer>, pub qsa_idx_pool_d: Vec<DeviceBuffer>,
    pub prev1: Option<i32>, pub prev2: Option<i32>,
    pub d_emb_2048: DeviceBuffer, pub d_ple_emb_2048: DeviceBuffer, pub d_ple_key_8192: DeviceBuffer, pub d_ple_val_2048: DeviceBuffer,
    pub d_res_hc: DeviceBuffer, pub d_xn_8192: DeviceBuffer, pub d_xn_qs: DeviceBuffer, pub d_xn_ds: DeviceBuffer,
    pub d_raw_260: DeviceBuffer, pub d_gate_8192: DeviceBuffer, pub d_cur_f32: DeviceBuffer,
    pub d_q8_qs: DeviceBuffer, pub d_q8_ds: DeviceBuffer, pub d_inject: DeviceBuffer,
    pub d_qkv_12288: DeviceBuffer, pub d_ba_64: DeviceBuffer,
    pub d_q_ssm: DeviceBuffer, pub d_k_ssm: DeviceBuffer, pub d_v_ssm: DeviceBuffer, pub d_beta_32: DeviceBuffer, pub d_gate_32: DeviceBuffer,
    pub d_ssm_out_4096: DeviceBuffer, pub d_ssm_qs: DeviceBuffer, pub d_ssm_ds: DeviceBuffer, pub d_block_out_2048: DeviceBuffer,
    pub d_q_full_8192: DeviceBuffer, pub d_k_raw_512: DeviceBuffer, pub d_v_raw_512: DeviceBuffer,
    pub d_qkv_qsa_9216: DeviceBuffer,
    pub d_idx_q_512: DeviceBuffer, pub d_idx_k_128: DeviceBuffer,
    pub d_idx_q_qs: DeviceBuffer, pub d_idx_q_ds: DeviceBuffer, pub d_idx_scores: DeviceBuffer,
    pub d_idx_hist256: DeviceBuffer, pub d_idx_cand_u: DeviceBuffer, pub d_idx_cand_b: DeviceBuffer,
    pub d_idx_cand_cnt: DeviceBuffer, pub d_idx_t_low: DeviceBuffer,
    pub d_q_qsa: DeviceBuffer, pub d_gate_qsa: DeviceBuffer, pub d_qsa_out_4096: DeviceBuffer,
    pub d_sel_idxs: DeviceBuffer, pub d_n_sel: DeviceBuffer,
    pub d_part_m: DeviceBuffer, pub d_part_l: DeviceBuffer, pub d_part_acc: DeviceBuffer,
    pub d_exp_ids: DeviceBuffer, pub d_exp_w: DeviceBuffer,
    pub d_moe_mid_f32: DeviceBuffer, pub d_moe_mid_qs: DeviceBuffer, pub d_moe_mid_ds: DeviceBuffer,
    pub d_logits: DeviceBuffer, pub d_sample_out: PinnedBuffer,
    pub fn_embed_init: Function, pub fn_f16_gemv: Function, pub fn_ple_inject: Function, pub fn_ple_inject_g: Function,
    pub fn_hc_norm: Function, pub fn_hc_silu260: Function, pub fn_hc_gate_mix: Function, pub fn_hc_combine: Function,
    pub fn_hc_fused_prep: Function, pub fn_hc_fused_up_mix: Function,
    pub fn_quant_lin: Function, pub fn_q4_soa: Function, pub fn_q4_soa_hc: Function, pub fn_q8_soa: Function, pub fn_q8_multirow: Function,
    pub fn_router: Function, pub fn_moe_gu: Function, pub fn_moe_down_hc: Function,
    pub fn_gpu_argmax: Function,
    pub fn_gdn_conv: Function, pub fn_gdn_step: Function, pub fn_qsa_rope: Function, pub fn_qsa_idx: Function,
    pub fn_qsa_attn_split: Function, pub fn_qsa_attn_reduce: Function,
    pub fn_gdn_conv_g: Function, pub fn_qsa_rope_g: Function, pub fn_qsa_idx_g: Function,
    pub fn_qsa_attn_split_g: Function, pub fn_qsa_attn_reduce_g: Function,
    pub fn_qsa_idx_prep_g: Function, pub fn_qsa_idx_score_g: Function,
    pub fn_qsa_idx_filter_g: Function, pub fn_qsa_idx_top_g: Function,
    pub d_step_state: DeviceBuffer, pub graph_exec: Option<GraphExec>,
    pub d_router_logits: DeviceBuffer, pub d_argmax_val: DeviceBuffer, pub d_argmax_idx: DeviceBuffer,
    pub fn_router_gemv: Function, pub fn_router_sel: Function, pub fn_q4_soa_hc_lds: Function,
    pub fn_argmax_s1: Function, pub fn_argmax_s2: Function,
    pub fn_q8_5row: Function, pub fn_hc_silu_up_mix: Function, pub fn_moe_gu_q8: Function, pub fn_mtp_eh: Function,
    pub fn_q4_k64_lds: Function, pub fn_gdn_step_q8: Function, pub fn_qsa_attn_reduce_q8_g: Function,
    pub fn_router_gemv_f16: Function, pub fn_router_sel_w64: Function,
    pub fn_q4_5row: Function, pub fn_hc_silu_up_mix_q4: Function,
    pub fn_moe_gu_q4_all: Function, pub fn_moe_down_hc_q4: Function,
    pub fn_q5_soa: Function, pub fn_q5_soa_hc_lds: Function, pub fn_q5_5row: Function,
    pub fn_hc_silu_up_mix_q5: Function, pub fn_moe_gu_q5_all: Function, pub fn_moe_down_hc_q5: Function,
    pub h_emb_pinned: PinnedBuffer, pub h_ple_pinned: PinnedBuffer, pub h_state_pinned: PinnedBuffer,
    pub rope_pos: i32,
    pub pos_tyx_history: Vec<[i32; 3]>,
    pub prefill_ctx: Option<crate::prefill::PrefillContext>,
}

impl<'a> Qwen4Engine<'a> {
    pub fn load(gguf: &'a GgufModel, mi50_path: &Path, max_ctx: usize) -> Result<Self, Box<dyn std::error::Error>> {
        mi50_hal::init(0)?;
        let stream = Stream::new()?;
        let mi50 = Mi50File::open(mi50_path)?;
        let ple = PleEngine::new(gguf);

        let tok_info = gguf.tensors.get("token_embd.weight").expect("missing token_embd.weight");
        let (eb, bb) = ggml_type_block_size(tok_info.ggml_type);
        let tok_embd_row_bytes = (2048 / eb) * bb;
        let tok_embd_bytes = gguf.tensor_bytes(tok_info);

        let mod_moe = Module::load_bytes(mi50_hal::MOE_HC_HSACO)?;
        let mod_seq = Module::load_bytes(mi50_hal::SEQ_HYBRID_HSACO)?;

        let fn_hc_norm = mod_moe.get_function("hc_rms_norm_q8")?;
        let fn_q4_soa = mod_moe.get_function("q4_soa_gemv_sdot4")?;
        let fn_q4_soa_hc = mod_moe.get_function("q4_soa_gemv_sdot4_hc")?;
        let fn_q8_soa = mod_moe.get_function("q8_soa_gemv_sdot4")?;
        let fn_q8_multirow = mod_moe.get_function("q8_soa_gemv_multirow")?;
        let fn_quant_lin = mod_moe.get_function("quantize_f32_to_q8_lin")?;
        let fn_hc_silu260 = mod_moe.get_function("hc_scale_silu_260")?;
        let fn_hc_gate_mix = mod_moe.get_function("hc_gate_mix_quant")?;
        let fn_router = mod_moe.get_function("moe_router_top8")?;
        let fn_moe_gu = mod_moe.get_function("moe_gate_up_swiglu")?;
        let fn_moe_down_hc = mod_moe.get_function("moe_down_sdot4_hc")?;
        let fn_hc_combine = mod_moe.get_function("hc_combine")?;
        let fn_hc_fused_prep = mod_moe.get_function("hc_scale_silu_quant256")?;
        let fn_hc_fused_up_mix = mod_moe.get_function("hc_fused_up_mix_q8")?;
        let fn_gpu_argmax = mod_moe.get_function("gpu_argmax_logits")?;
        let fn_router_gemv = mod_moe.get_function("moe_router_gemv")?;
        let fn_router_sel = mod_moe.get_function("moe_router_top8_select")?;
        let fn_q4_soa_hc_lds = mod_moe.get_function("q4_soa_gemv_sdot4_hc_lds")?;
        let fn_argmax_s1 = mod_moe.get_function("gpu_argmax_stage1")?;
        let fn_argmax_s2 = mod_moe.get_function("gpu_argmax_stage2")?;
        let fn_q8_5row = mod_moe.get_function("q8_soa_gemv_5row")?;
        let fn_hc_silu_up_mix = mod_moe.get_function("hc_fused_silu_up_mix_q8")?;
        let fn_moe_gu_q8 = mod_moe.get_function("moe_gate_up_swiglu_q8")?;
        let fn_mtp_eh = mod_moe.get_function("mtp_enorm_hnorm_q8")?;
        let fn_q4_k64_lds = mod_moe.get_function("q4_soa_gemv_sdot4_k64_lds")?;
        let fn_router_gemv_f16 = mod_moe.get_function("moe_router_gemv_f16")?;
        let fn_router_sel_w64 = mod_moe.get_function("moe_router_top8_select_w64")?;
        let fn_q4_5row = mod_moe.get_function("q4_soa_gemv_5row")?;
        let fn_hc_silu_up_mix_q4 = mod_moe.get_function("hc_fused_silu_up_mix_q4")?;
        let fn_moe_gu_q4_all = mod_moe.get_function("moe_gate_up_swiglu_q4_all")?;
        let fn_moe_down_hc_q4 = mod_moe.get_function("moe_down_sdot4_hc_q4")?;
        let fn_q5_soa = mod_moe.get_function("q5_soa_gemv_sdot4")?;
        let fn_q5_soa_hc_lds = mod_moe.get_function("q5_soa_gemv_sdot4_hc_lds")?;
        let fn_q5_5row = mod_moe.get_function("q5_soa_gemv_5row")?;
        let fn_hc_silu_up_mix_q5 = mod_moe.get_function("hc_fused_silu_up_mix_q5")?;
        let fn_moe_gu_q5_all = mod_moe.get_function("moe_gate_up_swiglu_q5_all")?;
        let fn_moe_down_hc_q5 = mod_moe.get_function("moe_down_sdot4_hc_q5")?;
        std::mem::forget(mod_moe);

        let fn_embed_init = mod_seq.get_function("embed_init_hc")?;
        let fn_f16_gemv = mod_seq.get_function("f16_gemv")?;
        let fn_ple_inject = mod_seq.get_function("ple_inject_layer1")?;
        let fn_ple_inject_g = mod_seq.get_function("ple_inject_layer1_g")?;
        let fn_gdn_conv = mod_seq.get_function("gdn_conv_l2_norm")?;
        let fn_gdn_step = mod_seq.get_function("gdn_state_step")?;
        let fn_qsa_rope = mod_seq.get_function("qsa_qkv_rope_store")?;
        let fn_qsa_idx = mod_seq.get_function("qsa_indexer_select")?;
        let fn_qsa_attn_split = mod_seq.get_function("qsa_flash_decode_split")?;
        let fn_qsa_attn_reduce = mod_seq.get_function("qsa_flash_decode_reduce")?;
        let fn_gdn_conv_g = mod_seq.get_function("gdn_conv_l2_norm_g")?;
        let fn_qsa_rope_g = mod_seq.get_function("qsa_qkv_rope_store_g")?;
        let fn_qsa_idx_g = mod_seq.get_function("qsa_indexer_select_g")?;
        let fn_qsa_attn_split_g = mod_seq.get_function("qsa_flash_decode_split_g")?;
        let fn_qsa_attn_reduce_g = mod_seq.get_function("qsa_flash_decode_reduce_g")?;
        let fn_gdn_step_q8 = mod_seq.get_function("gdn_state_step_q8")?;
        let fn_qsa_attn_reduce_q8_g = mod_seq.get_function("qsa_flash_decode_reduce_q8_g")?;
        let fn_qsa_idx_prep_g = mod_seq.get_function("qsa_indexer_prep_g")?;
        let fn_qsa_idx_score_g = mod_seq.get_function("qsa_indexer_score_blocks_g")?;
        let fn_qsa_idx_filter_g = mod_seq.get_function("qsa_indexer_cand_filter_g")?;
        let fn_qsa_idx_top_g = mod_seq.get_function("qsa_indexer_select_top2048_g")?;
        std::mem::forget(mod_seq);

        let mut stage = PinnedBuffer::alloc(16 * 1024 * 1024)?;

        let ple_w = PleWeights {
            key: upload_tb(&mi50, "blk.1.ple_key.weight", &mut stage, &stream)?,
            value: upload_tb(&mi50, "blk.1.ple_value.weight", &mut stage, &stream)?,
            norm_key: upload_tensor(&mi50, "blk.1.ple_norm_key.weight", &mut stage, &stream)?,
            norm_query: upload_tensor(&mi50, "blk.1.ple_norm_query.weight", &mut stage, &stream)?,
            norm_conv: upload_tensor(&mi50, "blk.1.ple_norm_conv.weight", &mut stage, &stream)?,
            conv1d: upload_tensor(&mi50, "blk.1.ple_conv1d.weight", &mut stage, &stream)?,
        };
        let ple_conv_hist = DeviceBuffer::alloc(9 * 8192 * 4)?;
        ple_conv_hist.zero(&stream)?;

        let mut layers = Vec::with_capacity(40);
        let mut ssm_conv_states = Vec::new();
        let mut ssm_m_states = Vec::new();
        let max_blocks = (max_ctx + 3) / 4;
        let mut qsa_k_caches = Vec::new();
        let mut qsa_v_caches = Vec::new();
        let mut qsa_idx_k_rings = Vec::new();
        let mut qsa_idx_pool_qs = Vec::new();
        let mut qsa_idx_pool_d = Vec::new();

        for i in 0..40 {
            let hc_attn = HcWeights {
                norm: upload_tensor(&mi50, &format!("blk.{i}.hc_attn_norm.weight"), &mut stage, &stream)?,
                down_inject: upload_tb(&mi50, &format!("blk.{i}.hc_attn_down_inject.weight"), &mut stage, &stream)?,
                up: upload_tb(&mi50, &format!("blk.{i}.hc_attn_up.weight"), &mut stage, &stream)?,
            };
            let is_ssm = (i + 1) % 4 != 0;
            let attn = if is_ssm {
                let cs = DeviceBuffer::alloc(3 * 8192 * 4)?;
                let ms = DeviceBuffer::alloc(32 * 128 * 128 * 2)?;
                cs.zero(&stream)?; ms.zero(&stream)?;
                ssm_conv_states.push(cs); ssm_m_states.push(ms);
                AttnBlock::Ssm(SsmWeights {
                    qkv_gate: upload_tb(&mi50, &format!("blk.{i}.attn_qkv_gate.weight"), &mut stage, &stream)?,
                    beta_alpha: upload_tb(&mi50, &format!("blk.{i}.ssm_beta_alpha.weight"), &mut stage, &stream)?,
                    conv1d: upload_tensor(&mi50, &format!("blk.{i}.ssm_conv1d.weight"), &mut stage, &stream)?,
                    dt_bias: upload_tensor(&mi50, &format!("blk.{i}.ssm_dt.bias"), &mut stage, &stream)?,
                    ssm_a: upload_tensor(&mi50, &format!("blk.{i}.ssm_a"), &mut stage, &stream)?,
                    ssm_norm: upload_tensor(&mi50, &format!("blk.{i}.ssm_norm.weight"), &mut stage, &stream)?,
                    ssm_out: upload_tb(&mi50, &format!("blk.{i}.ssm_out.weight"), &mut stage, &stream)?,
                })
            } else {
                let kc = DeviceBuffer::alloc(max_ctx * 2 * 256 * 2)?;
                let vc = DeviceBuffer::alloc(max_ctx * 2 * 256 * 2)?;
                let kr = DeviceBuffer::alloc(4 * 128 * 4)?;
                let pqs = DeviceBuffer::alloc(max_blocks * 4 * 8 * 4)?;
                let pd = DeviceBuffer::alloc(max_blocks * 4 * 2)?;
                kc.zero(&stream)?; vc.zero(&stream)?;
                kr.zero(&stream)?; pqs.zero(&stream)?; pd.zero(&stream)?;
                qsa_k_caches.push(kc); qsa_v_caches.push(vc);
                qsa_idx_k_rings.push(kr); qsa_idx_pool_qs.push(pqs); qsa_idx_pool_d.push(pd);
                let qkv_name = format!("blk.{i}.attn_qkv.weight");
                let (qkv_proj, q_proj, k_proj, v_proj) = if mi50.tensors.contains_key(&qkv_name) {
                    (Some(upload_tb(&mi50, &qkv_name, &mut stage, &stream)?), None, None, None)
                } else {
                    (
                        None,
                        Some(upload_tb(&mi50, &format!("blk.{i}.attn_q.weight"), &mut stage, &stream)?),
                        Some(upload_tb(&mi50, &format!("blk.{i}.attn_k.weight"), &mut stage, &stream)?),
                        Some(upload_tb(&mi50, &format!("blk.{i}.attn_v.weight"), &mut stage, &stream)?),
                    )
                };
                AttnBlock::Qsa(QsaWeights {
                    qkv_proj, q_proj, k_proj, v_proj,
                    q_norm: upload_tensor(&mi50, &format!("blk.{i}.attn_q_norm.weight"), &mut stage, &stream)?,
                    k_norm: upload_tensor(&mi50, &format!("blk.{i}.attn_k_norm.weight"), &mut stage, &stream)?,
                    out_proj: upload_tb(&mi50, &format!("blk.{i}.attn_output.weight"), &mut stage, &stream)?,
                    idx_q_proj: upload_tb(&mi50, &format!("blk.{i}.indexer.q_proj.weight"), &mut stage, &stream)?,
                    idx_k_proj: upload_tb(&mi50, &format!("blk.{i}.indexer.k_proj.weight"), &mut stage, &stream)?,
                    idx_q_norm: upload_tensor(&mi50, &format!("blk.{i}.indexer.q_norm.weight"), &mut stage, &stream)?,
                    idx_k_norm: upload_tensor(&mi50, &format!("blk.{i}.indexer.k_norm.weight"), &mut stage, &stream)?,
                })
            };
            let hc_ffn = HcWeights {
                norm: upload_tensor(&mi50, &format!("blk.{i}.hc_ffn_norm.weight"), &mut stage, &stream)?,
                down_inject: upload_tb(&mi50, &format!("blk.{i}.hc_ffn_down_inject.weight"), &mut stage, &stream)?,
                up: upload_tb(&mi50, &format!("blk.{i}.hc_ffn_up.weight"), &mut stage, &stream)?,
            };
            let gi_name = format!("blk.{i}.ffn_gate_inp.weight");
            let ffn_gate_inp_dtype = mi50.tensors[&gi_name].dtype;
            layers.push(LayerWeights {
                hc_attn, attn, hc_ffn,
                ffn_gate_inp: upload_tensor(&mi50, &gi_name, &mut stage, &stream)?,
                ffn_gate_inp_dtype,
                ffn_gate_exps: upload_tb(&mi50, &format!("blk.{i}.ffn_gate_exps.weight"), &mut stage, &stream)?,
                ffn_up_exps: upload_tb(&mi50, &format!("blk.{i}.ffn_up_exps.weight"), &mut stage, &stream)?,
                ffn_down_exps: upload_tb(&mi50, &format!("blk.{i}.ffn_down_exps.weight"), &mut stage, &stream)?,
                ffn_gate_inp_shexp: upload_tensor(&mi50, &format!("blk.{i}.ffn_gate_inp_shexp.weight"), &mut stage, &stream)?,
                ffn_gate_shexp: upload_tb(&mi50, &format!("blk.{i}.ffn_gate_shexp.weight"), &mut stage, &stream)?,
                ffn_up_shexp: upload_tb(&mi50, &format!("blk.{i}.ffn_up_shexp.weight"), &mut stage, &stream)?,
                ffn_down_shexp: upload_tb(&mi50, &format!("blk.{i}.ffn_down_shexp.weight"), &mut stage, &stream)?,
            });
            if (i + 1) % 10 == 0 {
                println!("  [load] Layer {}/40 loaded to VRAM...", i + 1);
            }
        }

        let out_hc_norm = upload_tensor(&mi50, "output_hc_norm.weight", &mut stage, &stream)?;
        let out_hc_down = upload_tb(&mi50, "output_hc_down.weight", &mut stage, &stream)?;
        let out_hc_up = upload_tb(&mi50, "output_hc_up.weight", &mut stage, &stream)?;
        let out_weight = upload_tb(&mi50, "output.weight", &mut stage, &stream)?;
        drop(stage);
        drop(mi50);
        let d_idx_hist256 = DeviceBuffer::alloc(1024 * 4)?;
        let d_idx_cand_cnt = DeviceBuffer::alloc(4)?;
        d_idx_hist256.zero(&stream)?;
        d_idx_cand_cnt.zero(&stream)?;
        stream.synchronize()?;

        Ok(Self {
            stream, ple, ple_w, tok_embd_bytes, tok_embd_type: tok_info.ggml_type, tok_embd_row_bytes,
            layers, out_hc_norm, out_hc_down, out_hc_up, out_weight,
            ple_conv_hist, ssm_conv_states, ssm_m_states, max_ctx, qsa_k_caches, qsa_v_caches,
            qsa_idx_k_rings, qsa_idx_pool_qs, qsa_idx_pool_d,
            prev1: None, prev2: None,
            d_emb_2048: DeviceBuffer::alloc(2048 * 4)?,
            d_ple_emb_2048: DeviceBuffer::alloc(2048 * 4)?,
            d_ple_key_8192: DeviceBuffer::alloc(8192 * 4)?,
            d_ple_val_2048: DeviceBuffer::alloc(2048 * 4)?,
            d_res_hc: DeviceBuffer::alloc(8192 * 4)?,
            d_xn_8192: DeviceBuffer::alloc(8192 * 4)?,
            d_xn_qs: DeviceBuffer::alloc(256 * 32)?,
            d_xn_ds: DeviceBuffer::alloc(256 * 4)?,
            d_raw_260: DeviceBuffer::alloc(260 * 4)?,
            d_gate_8192: DeviceBuffer::alloc(8192 * 4)?,
            d_cur_f32: DeviceBuffer::alloc(2048 * 4)?,
            d_q8_qs: DeviceBuffer::alloc(64 * 32)?,
            d_q8_ds: DeviceBuffer::alloc(64 * 4)?,
            d_inject: DeviceBuffer::alloc(4 * 4)?,
            d_qkv_12288: DeviceBuffer::alloc(12288 * 4)?,
            d_ba_64: DeviceBuffer::alloc(64 * 4)?,
            d_q_ssm: DeviceBuffer::alloc(16 * 128 * 4)?,
            d_k_ssm: DeviceBuffer::alloc(16 * 128 * 4)?,
            d_v_ssm: DeviceBuffer::alloc(32 * 128 * 4)?,
            d_beta_32: DeviceBuffer::alloc(32 * 4)?,
            d_gate_32: DeviceBuffer::alloc(32 * 4)?,
            d_ssm_out_4096: DeviceBuffer::alloc(4096 * 4)?,
            d_ssm_qs: DeviceBuffer::alloc(128 * 32)?,
            d_ssm_ds: DeviceBuffer::alloc(128 * 4)?,
            d_block_out_2048: DeviceBuffer::alloc(2048 * 4)?,
            d_q_full_8192: DeviceBuffer::alloc(8192 * 4)?,
            d_k_raw_512: DeviceBuffer::alloc(512 * 4)?,
            d_v_raw_512: DeviceBuffer::alloc(512 * 4)?,
            d_qkv_qsa_9216: DeviceBuffer::alloc(9216 * 4)?,
            d_idx_q_512: DeviceBuffer::alloc(512 * 4)?,
            d_idx_k_128: DeviceBuffer::alloc(128 * 4)?,
            d_idx_q_qs: DeviceBuffer::alloc(16 * 32)?,
            d_idx_q_ds: DeviceBuffer::alloc(16 * 4)?,
            d_idx_scores: DeviceBuffer::alloc(max_blocks * 4)?,
            d_idx_hist256,
            d_idx_cand_u: DeviceBuffer::alloc(16384 * 4)?,
            d_idx_cand_b: DeviceBuffer::alloc(16384 * 4)?,
            d_idx_cand_cnt,
            d_idx_t_low: DeviceBuffer::alloc(4)?,
            d_q_qsa: DeviceBuffer::alloc(16 * 256 * 4)?,
            d_gate_qsa: DeviceBuffer::alloc(16 * 256 * 4)?,
            d_qsa_out_4096: DeviceBuffer::alloc(4096 * 4)?,
            d_sel_idxs: DeviceBuffer::alloc(2048 * 4)?,
            d_n_sel: DeviceBuffer::alloc(4)?,
            d_part_m: DeviceBuffer::alloc(16 * 32 * 4)?,
            d_part_l: DeviceBuffer::alloc(16 * 32 * 4)?,
            d_part_acc: DeviceBuffer::alloc(16 * 32 * 256 * 4)?,
            d_exp_ids: DeviceBuffer::alloc(8 * 4)?,
            d_exp_w: DeviceBuffer::alloc(9 * 4)?,
            d_moe_mid_f32: DeviceBuffer::alloc(9 * 512 * 4)?,
            d_moe_mid_qs: DeviceBuffer::alloc(288 * 32)?,
            d_moe_mid_ds: DeviceBuffer::alloc(288 * 4)?,
            d_logits: DeviceBuffer::alloc(248320 * 4)?,
            d_sample_out: PinnedBuffer::alloc(4)?,
            fn_embed_init, fn_f16_gemv, fn_ple_inject, fn_ple_inject_g, fn_hc_norm, fn_hc_silu260,
            fn_hc_gate_mix, fn_hc_combine, fn_hc_fused_prep, fn_hc_fused_up_mix, fn_quant_lin, fn_q4_soa, fn_q4_soa_hc, fn_q8_soa, fn_q8_multirow,
            fn_router, fn_moe_gu, fn_moe_down_hc, fn_gpu_argmax,
            fn_gdn_conv, fn_gdn_step, fn_qsa_rope, fn_qsa_idx, fn_qsa_attn_split, fn_qsa_attn_reduce,
            fn_gdn_conv_g, fn_qsa_rope_g, fn_qsa_idx_g, fn_qsa_attn_split_g, fn_qsa_attn_reduce_g,
            fn_qsa_idx_prep_g, fn_qsa_idx_score_g, fn_qsa_idx_filter_g, fn_qsa_idx_top_g,
            d_step_state: DeviceBuffer::alloc(9 * 4)?, graph_exec: None,
            d_router_logits: DeviceBuffer::alloc(257 * 4)?,
            d_argmax_val: DeviceBuffer::alloc(60 * 4)?,
            d_argmax_idx: DeviceBuffer::alloc(60 * 4)?,
            fn_router_gemv, fn_router_sel, fn_q4_soa_hc_lds, fn_argmax_s1, fn_argmax_s2,
            fn_q8_5row, fn_hc_silu_up_mix, fn_moe_gu_q8, fn_mtp_eh,
            fn_q4_k64_lds, fn_gdn_step_q8, fn_qsa_attn_reduce_q8_g,
            fn_router_gemv_f16, fn_router_sel_w64, fn_q4_5row, fn_hc_silu_up_mix_q4,
            fn_moe_gu_q4_all, fn_moe_down_hc_q4,
            fn_q5_soa, fn_q5_soa_hc_lds, fn_q5_5row, fn_hc_silu_up_mix_q5, fn_moe_gu_q5_all, fn_moe_down_hc_q5,
            h_emb_pinned: PinnedBuffer::alloc(2048 * 4)?,
            h_ple_pinned: PinnedBuffer::alloc(2048 * 4)?,
            h_state_pinned: PinnedBuffer::alloc(9 * 4)?,
            rope_pos: 0,
            pos_tyx_history: vec![[0; 3]; max_ctx],
            prefill_ctx: None,
        })
    }

    pub unsafe fn gemv_tb(&self, w: &TensorBuf, x_f32: *mut c_void, x_qs: *mut c_void, x_ds: *mut c_void, y: *mut c_void, rows: i32, k: i32) -> mi50_hal::Result<()> {
        let mut py = y;
        let mut r = rows;
        let gx = (rows as u32 + 3) / 4;
        if w.dtype == 1 {
            let mut pw = w.buf.ptr;
            let mut px = x_f32;
            let mut kk = k;
            self.fn_f16_gemv.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pw as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void, &mut kk as *mut _ as *mut c_void,
            ])
        } else if w.dtype == 4 {
            let (mut pqs_w, mut pdm_w, mut pqs, mut pds, mut kb) = (w.qs_ptr, w.scale_ptr, x_qs, x_ds, k / 32);
            self.fn_q4_soa.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pqs_w as *mut _ as *mut c_void, &mut pdm_w as *mut _ as *mut c_void,
                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
            ])
        } else if w.dtype == 5 {
            let (mut pqs_w, mut pqh_w, mut pdm_w, mut pqs, mut pds, mut kb) =
                (w.qs_ptr, w.qh_ptr, w.scale_ptr, x_qs, x_ds, k / 32);
            self.fn_q5_soa.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
                &mut pdm_w as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                &mut pds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
            ])
        } else {
            // Dispatch Q8SoA: piani separati qs[int] e d[half] coalesced.
            // P06: con k_blocks < 64 (es. up HC K=256 -> 8 blocchi) la 1 wave/riga
            // lascerebbe 56 lane su 64 idle -> multirow: 8 righe per Wave64.
            let (mut pqs_w, mut pd_w, mut pqs, mut pds, mut kb) = (w.qs_ptr, w.scale_ptr, x_qs, x_ds, k / 32);
            if kb < 64 {
                let gx32 = (rows as u32 + 31) / 32;
                self.fn_q8_multirow.launch((gx32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void, &mut pd_w as *mut _ as *mut c_void,
                    &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
                ])
            } else {
                self.fn_q8_soa.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void, &mut pd_w as *mut _ as *mut c_void,
                    &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
                ])
            }
        }
    }

    pub unsafe fn run_hc_mix(&self, wn_ptr: *mut c_void, wdi: &TensorBuf, wup: &TensorBuf, has_inject: bool) -> mi50_hal::Result<()> {
        // Fase U2-fix: tutte le proiezioni HC su 60 CU (grid 4 -> grid 65 -> grid 1 -> grid 64)
        let (mut pr, mut wn, mut pxn, mut pxqs, mut pxds) = (self.d_res_hc.ptr, wn_ptr, self.d_xn_8192.ptr, self.d_xn_qs.ptr, self.d_xn_ds.ptr);
        self.fn_hc_norm.launch((4, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
        ])?;

        let mut rows_di: i32 = if has_inject { 260 } else { 256 };
        let (mut wdi_qs, mut wdi_qh, mut wdi_d, mut praw, mut kb256) = (wdi.qs_ptr, wdi.qh_ptr, wdi.scale_ptr, self.d_raw_260.ptr, 256i32);
        if wdi.dtype == 5 {
            self.fn_q5_5row.launch((52, 1, 1), (320, 1, 1), 0, &self.stream, &mut [
                &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_qh as *mut _ as *mut c_void,
                &mut wdi_d as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void,
                &mut pxds as *mut _ as *mut c_void, &mut praw as *mut _ as *mut c_void,
                &mut rows_di as *mut _ as *mut c_void, &mut kb256 as *mut _ as *mut c_void,
            ])?;
        } else if wdi.dtype == 4 {
            self.fn_q4_5row.launch((52, 1, 1), (320, 1, 1), 0, &self.stream, &mut [
                &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_d as *mut _ as *mut c_void,
                &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
                &mut praw as *mut _ as *mut c_void, &mut rows_di as *mut _ as *mut c_void,
                &mut kb256 as *mut _ as *mut c_void,
            ])?;
        } else {
            self.fn_q8_5row.launch((52, 1, 1), (320, 1, 1), 0, &self.stream, &mut [
                &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_d as *mut _ as *mut c_void,
                &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
                &mut praw as *mut _ as *mut c_void, &mut rows_di as *mut _ as *mut c_void,
                &mut kb256 as *mut _ as *mut c_void,
            ])?;
        }

        let mut pinj = if has_inject { self.d_inject.ptr } else { std::ptr::null_mut() };
        let (mut wup_qs, mut wup_qh, mut wup_d) = (wup.qs_ptr, wup.qh_ptr, wup.scale_ptr);
        let (mut pc, mut pqs, mut pds) = (self.d_cur_f32.ptr, self.d_q8_qs.ptr, self.d_q8_ds.ptr);
        if wup.dtype == 5 {
            self.fn_hc_silu_up_mix_q5.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                &mut wup_qs as *mut _ as *mut c_void, &mut wup_qh as *mut _ as *mut c_void,
                &mut wup_d as *mut _ as *mut c_void, &mut praw as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void, &mut pxn as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                &mut pds as *mut _ as *mut c_void,
            ])?;
        } else {
            let fn_up = if wup.dtype == 4 { &self.fn_hc_silu_up_mix_q4 } else { &self.fn_hc_silu_up_mix };
            fn_up.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                &mut wup_qs as *mut _ as *mut c_void, &mut wup_d as *mut _ as *mut c_void,
                &mut praw as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
            ])?;
        }
        Ok(())
    }


    pub fn profile_token(&mut self, token: i32, pos: i32) -> Result<(), Box<dyn std::error::Error>> {
        let mut t_hc = 0.0f64;
        let mut t_ssm_qkv = 0.0f64;
        let mut t_gdn_conv = 0.0f64;
        let mut t_gdn_step = 0.0f64;
        let mut t_ssm_out = 0.0f64;
        let mut t_qsa_qkv = 0.0f64;
        let mut t_qsa_attn = 0.0f64;
        let mut t_qsa_out = 0.0f64;
        let mut t_router = 0.0f64;
        let mut t_moe_gu = 0.0f64;
        let mut t_moe_down = 0.0f64;

        let e0 = Event::new()?;
        let e1 = Event::new()?;
        let ev_step = |acc: &mut f64, f: &mut dyn FnMut() -> mi50_hal::Result<()>| -> mi50_hal::Result<()> {
            e0.record(&self.stream)?;
            f()?;
            e1.record(&self.stream)?;
            e1.synchronize()?;
            *acc += Event::elapsed_ms(&e0, &e1)? as f64;
            Ok(())
        };

        let mut emb = vec![0.0f32; 2048];
        let off = (token as usize) * self.tok_embd_row_bytes;
        dequantize_row(&self.tok_embd_bytes[off..off + self.tok_embd_row_bytes], self.tok_embd_type, &mut emb);
        self.d_emb_2048.copy_from_host(&emb, &self.stream)?;
        let (mut pe, mut pr) = (self.d_emb_2048.ptr, self.d_res_hc.ptr);
        unsafe {
            self.fn_embed_init.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pe as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
            ])?;
        }
        let mut ssm_idx = 0usize;
        let mut qsa_idx = 0usize;
        let hist_pos = pos % 3;

        for (il, layer) in self.layers.iter().enumerate() {
            let _ = il;
            ev_step(&mut t_hc, &mut || unsafe {
                self.run_hc_mix(layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true)
            })?;
            let (mut pqs, mut pds, mut pc) = (self.d_q8_qs.ptr, self.d_q8_ds.ptr, self.d_cur_f32.ptr);
            match &layer.attn {
                AttnBlock::Ssm(ssm) => {
                    let mut pqkv = self.d_qkv_12288.ptr;
                    let mut pba = self.d_ba_64.ptr;
                    ev_step(&mut t_ssm_qkv, &mut || unsafe {
                        self.gemv_tb(&ssm.qkv_gate, pc, pqs, pds, pqkv, 12288, 2048)?;
                        self.gemv_tb(&ssm.beta_alpha, pc, pqs, pds, pba, 64, 2048)
                    })?;
                    let (mut cw, mut dt, mut sa, mut ch, mut hp) = (ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, self.ssm_conv_states[ssm_idx].ptr, hist_pos);
                    let (mut pq, mut pk, mut pv, mut pb, mut pg) = (self.d_q_ssm.ptr, self.d_k_ssm.ptr, self.d_v_ssm.ptr, self.d_beta_32.ptr, self.d_gate_32.ptr);
                    ev_step(&mut t_gdn_conv, &mut || unsafe {
                        self.fn_gdn_conv.launch((64, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                            &mut hp as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                        ])
                    })?;
                    let (mut sn, mut sm, mut pso) = (ssm.ssm_norm.ptr, self.ssm_m_states[ssm_idx].ptr, self.d_ssm_out_4096.ptr);
                    let mut pz = unsafe { pqkv.add(8192 * 4) };
                    ev_step(&mut t_gdn_step, &mut || unsafe {
                        self.fn_gdn_step.launch((32, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                            &mut sn as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                            &mut pso as *mut _ as *mut c_void,
                        ])
                    })?;
                    let (mut psqs, mut psds, mut nb128) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr, 128i32);
                    let pbo = self.d_block_out_2048.ptr;
                    ev_step(&mut t_ssm_out, &mut || unsafe {
                        self.fn_quant_lin.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pso as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut nb128 as *mut _ as *mut c_void,
                        ])?;
                        self.gemv_tb(&ssm.ssm_out, pso, psqs, psds, pbo, 2048, 4096)
                    })?;
                    ssm_idx += 1;
                }
                AttnBlock::Qsa(qsa) => {
                    let (pqf, pkr, pvr) = (self.d_q_full_8192.ptr, self.d_k_raw_512.ptr, self.d_v_raw_512.ptr);
                    ev_step(&mut t_qsa_qkv, &mut || unsafe {
                        if let Some(qkv) = &qsa.qkv_proj {
                            self.gemv_tb(qkv, pc, pqs, pds, self.d_qkv_qsa_9216.ptr, 9216, 2048)
                        } else {
                            self.gemv_tb(qsa.q_proj.as_ref().unwrap(), pc, pqs, pds, pqf, 8192, 2048)?;
                            self.gemv_tb(qsa.k_proj.as_ref().unwrap(), pc, pqs, pds, pkr, 512, 2048)?;
                            self.gemv_tb(qsa.v_proj.as_ref().unwrap(), pc, pqs, pds, pvr, 512, 2048)
                        }
                    })?;
                    let (mut qnw, mut knw, mut p_pos) = (qsa.q_norm.ptr, qsa.k_norm.ptr, pos);
                    let (mut pqf2, mut pkr2, mut pvr2) = if qsa.qkv_proj.is_some() {
                        unsafe { (self.d_qkv_qsa_9216.ptr, self.d_qkv_qsa_9216.ptr.add(8192 * 4), self.d_qkv_qsa_9216.ptr.add(8704 * 4)) }
                    } else {
                        (pqf, pkr, pvr)
                    };
                    let (mut pqo, mut pgo, mut pkc, mut pvc) = (self.d_q_qsa.ptr, self.d_gate_qsa.ptr, self.qsa_k_caches[qsa_idx].ptr, self.qsa_v_caches[qsa_idx].ptr);
                    let (mut psel, mut pnsel) = (self.d_sel_idxs.ptr, self.d_n_sel.ptr);
                    let mut n_sel_host = (pos + 1).min(2048);
                    let mut n_split = ((n_sel_host + 127) / 128).max(1).min(32);
                    let (mut ppm, mut ppl, mut ppacc) = (self.d_part_m.ptr, self.d_part_l.ptr, self.d_part_acc.ptr);
                    let mut pqao = self.d_qsa_out_4096.ptr;
                    ev_step(&mut t_qsa_attn, &mut || unsafe {
                        self.fn_qsa_rope.launch((18, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pqf2 as *mut _ as *mut c_void, &mut pkr2 as *mut _ as *mut c_void, &mut pvr2 as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut p_pos as *mut _ as *mut c_void,
                            &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                            &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                        ])?;
                        self.fn_qsa_idx.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut p_pos as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void, &mut pnsel as *mut _ as *mut c_void,
                        ])?;
                        self.fn_qsa_attn_split.launch((16, n_split as u32, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut pqo as *mut _ as *mut c_void,
                            &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                            &mut psel as *mut _ as *mut c_void, &mut n_sel_host as *mut _ as *mut c_void,
                            &mut n_split as *mut _ as *mut c_void,
                            &mut ppm as *mut _ as *mut c_void, &mut ppl as *mut _ as *mut c_void,
                            &mut ppacc as *mut _ as *mut c_void,
                        ])?;
                        self.fn_qsa_attn_reduce.launch((16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut ppm as *mut _ as *mut c_void, &mut ppl as *mut _ as *mut c_void,
                            &mut ppacc as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                            &mut n_split as *mut _ as *mut c_void, &mut pqao as *mut _ as *mut c_void,
                        ])
                    })?;
                    let (mut psqs, mut psds, mut nb128) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr, 128i32);
                    let pbo = self.d_block_out_2048.ptr;
                    ev_step(&mut t_qsa_out, &mut || unsafe {
                        self.fn_quant_lin.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pqao as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut nb128 as *mut _ as *mut c_void,
                        ])?;
                        self.gemv_tb(&qsa.out_proj, pqao, psqs, psds, pbo, 2048, 4096)
                    })?;
                    qsa_idx += 1;
                }
            }
            let (mut pbo, mut pinj) = (self.d_block_out_2048.ptr, self.d_inject.ptr);
            ev_step(&mut t_hc, &mut || unsafe {
                self.fn_hc_combine.launch((8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pr as *mut _ as *mut c_void, &mut pbo as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                ])?;
                self.run_hc_mix(layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true)
            })?;
            let (mut wgi, mut wgish, mut peids, mut pew) = (layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr, self.d_exp_ids.ptr, self.d_exp_w.ptr);
            ev_step(&mut t_router, &mut || unsafe {
                self.fn_router.launch((1, 1, 1), (1024, 1, 1), 0, &self.stream, &mut [
                    &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                    &mut pew as *mut _ as *mut c_void,
                ])
            })?;
            let (mut pmid_f32, mut pmid_qs, mut pmid_ds, mut nb288) = (
                self.d_moe_mid_f32.ptr, self.d_moe_mid_qs.ptr, self.d_moe_mid_ds.ptr, 288i32
            );
            let (mut wg_qs, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.scale_ptr);
            let (mut wu_qs, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.scale_ptr);
            let (mut wd_qs, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.scale_ptr);
            let (mut wgsh_qs, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.scale_ptr);
            let (mut wush_qs, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.scale_ptr);
            let (mut wdsh_qs, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.scale_ptr);
            ev_step(&mut t_moe_gu, &mut || unsafe {
                self.fn_moe_gu.launch((128, 9, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wg_qs as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                    &mut wu_qs as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                    &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                    &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                    &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pmid_f32 as *mut _ as *mut c_void,
                ])?;
                self.fn_quant_lin.launch((2, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pmid_f32 as *mut _ as *mut c_void, &mut pmid_qs as *mut _ as *mut c_void,
                    &mut pmid_ds as *mut _ as *mut c_void, &mut nb288 as *mut _ as *mut c_void,
                ])
            })?;
            ev_step(&mut t_moe_down, &mut || unsafe {
                self.fn_moe_down_hc.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                    &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                    &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                    &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                ])
            })?;
        }
        let mut t_head = 0.0f64;
        ev_step(&mut t_head, &mut || unsafe {
            self.run_hc_mix(self.out_hc_norm.ptr, &self.out_hc_down, &self.out_hc_up, false)?;
            let (pc, pqs, pds, plog) = (self.d_cur_f32.ptr, self.d_q8_qs.ptr, self.d_q8_ds.ptr, self.d_logits.ptr);
            self.gemv_tb(&self.out_weight, pc, pqs, pds, plog, 248320, 2048)
        })?;
        let t_pcie = std::time::Instant::now();
        let mut logits = vec![0.0f32; 248320];
        self.d_logits.copy_to_host(&mut logits, &self.stream)?;
        self.stream.synchronize()?;
        let pcie_ms = t_pcie.elapsed().as_secs_f64() * 1000.0;
        let gpu_sum = t_hc + t_ssm_qkv + t_gdn_conv + t_gdn_step + t_ssm_out + t_qsa_qkv + t_qsa_attn + t_qsa_out + t_router + t_moe_gu + t_moe_down + t_head;
        println!("=== PROFILE 1 TOKEN GPU KERNEL TIMES (ms) ===");
        println!("  hc_mix+comb : {:.3} ms", t_hc);
        println!("  ssm_qkv (30): {:.3} ms", t_ssm_qkv);
        println!("  gdn_conv(30): {:.3} ms", t_gdn_conv);
        println!("  gdn_step(30): {:.3} ms", t_gdn_step);
        println!("  ssm_out (30): {:.3} ms", t_ssm_out);
        println!("  qsa_qkv (10): {:.3} ms", t_qsa_qkv);
        println!("  qsa_attn(10): {:.3} ms", t_qsa_attn);
        println!("  qsa_out (10): {:.3} ms", t_qsa_out);
        println!("  router  (40): {:.3} ms", t_router);
        println!("  moe_gu+q(40): {:.3} ms", t_moe_gu);
        println!("  moe_down(40): {:.3} ms", t_moe_down);
        println!("  lm_head     : {:.3} ms", t_head);
        println!("  GPU SUM     : {:.3} ms | PCIe D2H+sync: {:.3} ms | TOTAL: {:.3} ms", gpu_sum, pcie_ms, gpu_sum + pcie_ms);
        Ok(())
    }

    unsafe fn encode_forward_graph(&self) -> mi50_hal::Result<()> {
        let (mut pe, mut pr) = (self.d_emb_2048.ptr, self.d_res_hc.ptr);
        self.fn_embed_init.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut pe as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
        ])?;
        let mut ssm_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut pstate = self.d_step_state.ptr;

        for (il, layer) in self.layers.iter().enumerate() {
            // Step X1: ripristino PLE Layer 1 nel grafo HIP (20.5B parametri N-gram)
            if il == 1 {
                let (mut pple, pk8, pv2) = (self.d_ple_emb_2048.ptr, self.d_ple_key_8192.ptr, self.d_ple_val_2048.ptr);
                let (mut pqs, mut pds, mut nb64) = (self.d_q8_qs.ptr, self.d_q8_ds.ptr, 64i32);
                self.fn_quant_lin.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pple as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                    &mut pds as *mut _ as *mut c_void, &mut nb64 as *mut _ as *mut c_void,
                ])?;
                self.gemv_tb(&self.ple_w.key, pple, pqs, pds, pk8, 8192, 2048)?;
                self.gemv_tb(&self.ple_w.value, pple, pqs, pds, pv2, 2048, 2048)?;
                let (mut pk8m, mut pv2m) = (pk8, pv2);
                let (mut nk, mut nq, mut nc, mut cw, mut ch) = (
                    self.ple_w.norm_key.ptr, self.ple_w.norm_query.ptr, self.ple_w.norm_conv.ptr,
                    self.ple_w.conv1d.ptr, self.ple_conv_hist.ptr
                );
                self.fn_ple_inject_g.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pk8m as *mut _ as *mut c_void, &mut pv2m as *mut _ as *mut c_void,
                    &mut nk as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                    &mut ch as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void,
                ])?;
            }
            self.run_hc_mix(layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true)?;
            let (mut pqs, mut pds, mut pc) = (self.d_q8_qs.ptr, self.d_q8_ds.ptr, self.d_cur_f32.ptr);
            match &layer.attn {
                AttnBlock::Ssm(ssm) => {
                    let mut pqkv = self.d_qkv_12288.ptr;
                    let mut pba = self.d_ba_64.ptr;
                    self.gemv_tb(&ssm.qkv_gate, pc, pqs, pds, pqkv, 12288, 2048)?;
                    self.gemv_tb(&ssm.beta_alpha, pc, pqs, pds, pba, 64, 2048)?;
                    let (mut cw, mut dt, mut sa, mut ch) = (ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, self.ssm_conv_states[ssm_idx].ptr);
                    let (mut pq, mut pk, mut pv, mut pb, mut pg) = (self.d_q_ssm.ptr, self.d_k_ssm.ptr, self.d_v_ssm.ptr, self.d_beta_32.ptr, self.d_gate_32.ptr);
                    self.fn_gdn_conv_g.launch((64, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                        &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                    ])?;
                    let (mut sn, mut sm) = (ssm.ssm_norm.ptr, self.ssm_m_states[ssm_idx].ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    let mut pz = pqkv.add(8192 * 4);
                    // Fase A2.2: gdn_state_step_q8 produce direttamente Q8 senza passare per d_ssm_out_4096 nÃƒÂ© quantize_lin!
                    self.fn_gdn_step_q8.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                        &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void, &mut pz as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                        &mut sn as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                    ])?;
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        ssm.ssm_out.qs_ptr, ssm.ssm_out.qh_ptr, ssm.ssm_out.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    if ssm.ssm_out.dtype == 5 {
                        self.fn_q5_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                            &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                            &mut kb128 as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        self.fn_q4_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                            &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                        ])?;
                    }
                    ssm_idx += 1;
                }
                AttnBlock::Qsa(qsa) => {
                    let (mut pqf, mut pkr, mut pvr) = if let Some(qkv) = &qsa.qkv_proj {
                        self.gemv_tb(qkv, pc, pqs, pds, self.d_qkv_qsa_9216.ptr, 9216, 2048)?;
                        (self.d_qkv_qsa_9216.ptr, self.d_qkv_qsa_9216.ptr.add(8192 * 4), self.d_qkv_qsa_9216.ptr.add(8704 * 4))
                    } else {
                        let (pqf, pkr, pvr) = (self.d_q_full_8192.ptr, self.d_k_raw_512.ptr, self.d_v_raw_512.ptr);
                        self.gemv_tb(qsa.q_proj.as_ref().unwrap(), pc, pqs, pds, pqf, 8192, 2048)?;
                        self.gemv_tb(qsa.k_proj.as_ref().unwrap(), pc, pqs, pds, pkr, 512, 2048)?;
                        self.gemv_tb(qsa.v_proj.as_ref().unwrap(), pc, pqs, pds, pvr, 512, 2048)?;
                        (pqf, pkr, pvr)
                    };
                    let (mut qnw, mut knw) = (qsa.q_norm.ptr, qsa.k_norm.ptr);
                    let (mut pqo, mut pgo, mut pkc, mut pvc) = (self.d_q_qsa.ptr, self.d_gate_qsa.ptr, self.qsa_k_caches[qsa_idx].ptr, self.qsa_v_caches[qsa_idx].ptr);
                    self.fn_qsa_rope_g.launch((18, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pqf as *mut _ as *mut c_void, &mut pkr as *mut _ as *mut c_void, &mut pvr as *mut _ as *mut c_void,
                        &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                        &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                    ])?;
                    // Fase B3: Sparse Indexer Top-2048 (per contesto reale fino a 200K+)
                    let (mut pidx_q, mut pidx_k) = (self.d_idx_q_512.ptr, self.d_idx_k_128.ptr);
                    self.gemv_tb(&qsa.idx_q_proj, pc, pqs, pds, pidx_q, 512, 2048)?;
                    self.gemv_tb(&qsa.idx_k_proj, pc, pqs, pds, pidx_k, 128, 2048)?;
                    let (mut iqnw, mut iknw) = (qsa.idx_q_norm.ptr, qsa.idx_k_norm.ptr);
                    let (mut pkring, mut piqqs, mut piqds) = (
                        self.qsa_idx_k_rings[qsa_idx].ptr, self.d_idx_q_qs.ptr, self.d_idx_q_ds.ptr
                    );
                    let (mut ppool_qs, mut ppool_d, mut pscores) = (
                        self.qsa_idx_pool_qs[qsa_idx].ptr, self.qsa_idx_pool_d[qsa_idx].ptr, self.d_idx_scores.ptr
                    );
                    let (mut phist, mut pcandu, mut pcandb, mut pcandcnt, mut ptlow) = (
                        self.d_idx_hist256.ptr, self.d_idx_cand_u.ptr, self.d_idx_cand_b.ptr,
                        self.d_idx_cand_cnt.ptr, self.d_idx_t_low.ptr
                    );
                    self.fn_qsa_idx_prep_g.launch((5, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut pidx_q as *mut _ as *mut c_void, &mut pidx_k as *mut _ as *mut c_void,
                        &mut iqnw as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pkring as *mut _ as *mut c_void,
                        &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                        &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_idx_score_g.launch((120, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                        &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                        &mut phist as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_idx_filter_g.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pscores as *mut _ as *mut c_void, &mut phist as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                        &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                        &mut ptlow as *mut _ as *mut c_void,
                    ])?;
                    let mut psel = self.d_sel_idxs.ptr;
                    self.fn_qsa_idx_top_g.launch((1, 1, 1), (1024, 1, 1), 0, &self.stream, &mut [
                        &mut pscores as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                        &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                        &mut phist as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut psel as *mut _ as *mut c_void,
                    ])?;
                    let (mut p_m, mut p_l, mut p_acc) = (self.d_part_m.ptr, self.d_part_l.ptr, self.d_part_acc.ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    self.fn_qsa_attn_split_g.launch((16, 32, 1), (64, 1, 1), 0, &self.stream, &mut [
                        &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                        &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void,
                        &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                    ])?;
                    // Fase A2.2: reduce_q8_g produce direttamente Q8 (elimina altre 10 chiamate/token a quantize_lin!)
                    self.fn_qsa_attn_reduce_q8_g.launch((16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                        &mut pgo as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                    ])?;
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        qsa.out_proj.qs_ptr, qsa.out_proj.qh_ptr, qsa.out_proj.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    if qsa.out_proj.dtype == 5 {
                        self.fn_q5_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                            &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                            &mut kb128 as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        self.fn_q4_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                            &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                        ])?;
                    }
                    qsa_idx += 1;
                }
            }
            let mut pinj = self.d_inject.ptr;
            self.run_hc_mix(layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true)?;
            let (mut wgi, mut wgish, mut peids, mut pew) = (layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr, self.d_exp_ids.ptr, self.d_exp_w.ptr);
            let mut prlog = self.d_router_logits.ptr;
            let fn_rgemv = if layer.ffn_gate_inp_dtype == 1 { &self.fn_router_gemv_f16 } else { &self.fn_router_gemv };
            fn_rgemv.launch((32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
            ])?;
            self.fn_router_sel_w64.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                &mut pew as *mut _ as *mut c_void,
            ])?;
            let (mut pmid_f32, mut pmid_qs, mut pmid_ds, mut nb288) = (
                self.d_moe_mid_f32.ptr, self.d_moe_mid_qs.ptr, self.d_moe_mid_ds.ptr, 288i32
            );
            let (mut wg_qs, mut wg_qh, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.qh_ptr, layer.ffn_gate_exps.scale_ptr);
            let (mut wu_qs, mut wu_qh, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.qh_ptr, layer.ffn_up_exps.scale_ptr);
            let (mut wd_qs, mut wd_qh, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.qh_ptr, layer.ffn_down_exps.scale_ptr);
            let (mut wgsh_qs, mut wgsh_qh, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.qh_ptr, layer.ffn_gate_shexp.scale_ptr);
            let (mut wush_qs, mut wush_qh, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.qh_ptr, layer.ffn_up_shexp.scale_ptr);
            let (mut wdsh_qs, mut wdsh_qh, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.qh_ptr, layer.ffn_down_shexp.scale_ptr);
            let _ = (&mut pmid_f32, &mut nb288);
            if layer.ffn_gate_shexp.dtype == 5 {
                self.fn_moe_gu_q5_all.launch((16, 9, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wg_qs as *mut _ as *mut c_void, &mut wg_qh as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                    &mut wu_qs as *mut _ as *mut c_void, &mut wu_qh as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                    &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                    &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                    &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pmid_qs as *mut _ as *mut c_void,
                    &mut pmid_ds as *mut _ as *mut c_void,
                ])?;
            } else {
                let fn_gu = if layer.ffn_gate_shexp.dtype == 4 { &self.fn_moe_gu_q4_all } else { &self.fn_moe_gu_q8 };
                fn_gu.launch((16, 9, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wg_qs as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                    &mut wu_qs as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                    &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                    &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                    &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pmid_qs as *mut _ as *mut c_void,
                    &mut pmid_ds as *mut _ as *mut c_void,
                ])?;
            }
            if layer.ffn_down_shexp.dtype == 5 {
                self.fn_moe_down_hc_q5.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                    &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                    &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                    &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                ])?;
            } else {
                let fn_dn = if layer.ffn_down_shexp.dtype == 4 { &self.fn_moe_down_hc_q4 } else { &self.fn_moe_down_hc };
                fn_dn.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                    &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                    &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                    &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                ])?;
            }
        }

        self.run_hc_mix(self.out_hc_norm.ptr, &self.out_hc_down, &self.out_hc_up, false)?;
        let (pc, pqs, pds, plog) = (self.d_cur_f32.ptr, self.d_q8_qs.ptr, self.d_q8_ds.ptr, self.d_logits.ptr);
        self.gemv_tb(&self.out_weight, pc, pqs, pds, plog, 248320, 2048)?;
        let (mut plog2, mut pout_id, mut pav, mut pai) = (
            self.d_logits.ptr, self.d_sample_out.ptr, self.d_argmax_val.ptr, self.d_argmax_idx.ptr
        );
        self.fn_argmax_s1.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut plog2 as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
        ])?;
        self.fn_argmax_s2.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
            &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pout_id as *mut _ as *mut c_void,
        ])?;
        Ok(())
    }


    pub fn reset_state(&mut self) -> mi50_hal::Result<()> {
        self.ple_conv_hist.zero(&self.stream)?;
        for s in &self.ssm_conv_states { s.zero(&self.stream)?; }
        for m in &self.ssm_m_states { m.zero(&self.stream)?; }
        for k in &self.qsa_k_caches { k.zero(&self.stream)?; }
        for v in &self.qsa_v_caches { v.zero(&self.stream)?; }
        for r in &self.qsa_idx_k_rings { r.zero(&self.stream)?; }
        for qs in &self.qsa_idx_pool_qs { qs.zero(&self.stream)?; }
        for d in &self.qsa_idx_pool_d { d.zero(&self.stream)?; }
        self.d_idx_hist256.zero(&self.stream)?;
        self.d_idx_cand_cnt.zero(&self.stream)?;
        self.prev1 = None;
        self.prev2 = None;
        self.rope_pos = 0;
        self.pos_tyx_history.fill([0; 3]);
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn forward_token(&mut self, token: i32, pos: i32) -> Result<i32, Box<dyn std::error::Error>> {
        assert!(pos >= 0 && (pos as usize) < self.max_ctx, "pos {} out of bounds for max_ctx {}", pos, self.max_ctx);
        if pos == 0 {
            self.rope_pos = 0;
        }
        // Fase A1.2: scrittura diretta su PinnedBuffer host per vero DMA asincrono senza staging sincrono ROCm!
        {
            let emb_slice = self.h_emb_pinned.as_slice_mut::<f32>(2048);
            let off = (token as usize) * self.tok_embd_row_bytes;
            dequantize_row(&self.tok_embd_bytes[off..off + self.tok_embd_row_bytes], self.tok_embd_type, emb_slice);
            self.d_emb_2048.copy_from_host(emb_slice, &self.stream)?;
        }

        // Step X1 + A1.1: lookup PLE N-gram su CPU mmap con MADV_WILLNEED parallelo + DMA pinned
        {
            let ple_slice = self.h_ple_pinned.as_slice_mut::<f32>(2048);
            self.ple.lookup_f32(token, self.prev1, self.prev2, ple_slice);
            self.d_ple_emb_2048.copy_from_host(ple_slice, &self.stream)?;
        }
        self.prev2 = self.prev1;
        self.prev1 = Some(token);

        {
            let n_sel = if pos < 2048 {
                pos + 1
            } else if ((pos + 1) & 3) == 0 {
                2048
            } else {
                2044 + ((pos + 1) & 3)
            };
            let n_split = ((n_sel + 31) / 32).clamp(1, 32);
            let rp = self.rope_pos;
            self.pos_tyx_history[pos as usize] = [rp, rp, rp];
            let blk0_tyx = self.pos_tyx_history[(pos & !3) as usize];
            let st_slice = self.h_state_pinned.as_slice_mut::<i32>(9);
            st_slice.copy_from_slice(&[pos, pos % 3, pos % 9, n_sel, n_split, rp, blk0_tyx[0], blk0_tyx[1], blk0_tyx[2]]);
            self.d_step_state.copy_from_host(st_slice, &self.stream)?;
        }

        if self.graph_exec.is_none() {
            self.stream.synchronize()?;
            let exec = GraphExec::capture(&self.stream, || unsafe { self.encode_forward_graph() })?;
            self.graph_exec = Some(exec);
        }
        self.graph_exec.as_ref().unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;
        self.rope_pos += 1;
        Ok(self.d_sample_out.as_slice_mut::<i32>(1)[0])
    }

    pub fn prefill_tokens(&mut self, tokens: &[i32], start_pos: i32) -> Result<i32, Box<dyn std::error::Error>> {
        crate::prefill::prefill_tokens_impl(self, tokens, start_pos)
    }

    pub fn prefill_segments(
        &mut self,
        segments: &[crate::prefill::PromptSegment],
        start_pos: i32,
    ) -> Result<i32, Box<dyn std::error::Error>> {
        crate::prefill::prefill_segments_impl(self, segments, start_pos)
    }

    pub fn save_context_snapshot(&self, path: &Path, n_tokens: usize) -> Result<(), Box<dyn std::error::Error>> {
        crate::prefill::save_context_snapshot_impl(self, path, n_tokens)
    }

    pub fn load_context_snapshot(&mut self, path: &Path) -> Result<usize, Box<dyn std::error::Error>> {
        crate::prefill::load_context_snapshot_impl(self, path)
    }

    pub fn save_snapshot_mem(&self, n_tokens: usize) -> Result<crate::prefill::ContextSnapshotMem, Box<dyn std::error::Error>> {
        crate::prefill::save_snapshot_mem_impl(self, n_tokens)
    }

    pub fn load_snapshot_mem(&mut self, snap: &crate::prefill::ContextSnapshotMem) -> Result<usize, Box<dyn std::error::Error>> {
        crate::prefill::load_snapshot_mem_impl(self, snap)
    }
}

