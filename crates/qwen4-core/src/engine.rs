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

/// Stato isolato per singolo agente/slot concorrente (-np N).
/// Slot 0 risiede direttamente nei campi legacy di `Qwen4Engine` per retrocompatibilità
/// totale con `verify_m2`/`verify_m3`/`mtp`, mentre gli slot 1..N usano `extra_slots`.
pub struct SlotState {
    pub ple_conv_hist: DeviceBuffer,
    pub ssm_conv_states: Vec<DeviceBuffer>,
    pub ssm_m_states: Vec<DeviceBuffer>,
    pub qsa_idx_k_rings: Vec<DeviceBuffer>,
    pub prev1: Option<i32>,
    pub prev2: Option<i32>,
    pub rope_pos: i32,
    pub pos_tyx_history: Vec<[i32; 3]>,
    pub kv_base: usize,
    pub pool_base: usize,
    pub graph_layer0: Option<GraphExec>,
    pub graph_exec: Option<GraphExec>,
    pub graph_exec_dense: Option<GraphExec>,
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
    pub fn_embed_init: Function, pub fn_embed_init_sq: Function, pub fn_f16_gemv: Function, pub fn_ple_inject: Function, pub fn_ple_inject_g: Function, pub fn_ple_inject_g_sq: Function,
    pub fn_hc_norm: Function, pub fn_hc_norm_s1: Function, pub fn_hc_norm_s2: Function, pub fn_hc_apply_norm_64: Function, pub d_hc_part: DeviceBuffer, pub d_hc_sumsq: DeviceBuffer,
    pub fn_hc_silu260: Function, pub fn_hc_gate_mix: Function, pub fn_hc_combine: Function,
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
    pub fn_qsa_idx_k_pool_only_g: Function, pub fn_qsa_attn_dense_split_g: Function, pub fn_qsa_attn_dense_1step_g: Function,
    pub d_step_state: DeviceBuffer, pub graph_layer0: Option<GraphExec>, pub graph_exec: Option<GraphExec>, pub graph_exec_dense: Option<GraphExec>,
    pub d_router_logits: DeviceBuffer, pub d_router_wg_cnt: DeviceBuffer, pub d_argmax_val: DeviceBuffer, pub d_argmax_idx: DeviceBuffer,
    pub fn_router_gemv: Function, pub fn_router_sel: Function, pub fn_q4_soa_hc_lds: Function,
    pub fn_argmax_s1: Function, pub fn_argmax_s2: Function,
    pub fn_q8_5row: Function, pub fn_hc_silu_up_mix: Function, pub fn_moe_gu_q8: Function, pub fn_mtp_eh: Function,
    pub fn_q4_k64_lds: Function, pub fn_gdn_step_q8: Function, pub fn_gdn_step_q8_64: Function, pub d_gdn_oval: DeviceBuffer, pub d_gdn_sq: DeviceBuffer, pub d_gdn_flag: DeviceBuffer, pub fn_qsa_attn_reduce_q8_g: Function,
    pub fn_router_gemv_f16: Function, pub fn_router_sel_w64: Function, pub fn_router_fused_f16: Function,
    pub fn_q4_5row: Function, pub fn_hc_silu_up_mix_q4: Function,
    pub fn_moe_gu_q4_all: Function, pub fn_moe_down_hc_q4: Function,
    pub fn_q5_soa: Function, pub fn_q5_soa_hc_lds: Function, pub fn_q5_5row: Function,
    pub fn_hc_silu_up_mix_q5: Function, pub fn_moe_gu_q5_all: Function, pub fn_moe_down_hc_q5: Function,
    pub fn_q5_k64_mr2: Function, pub fn_q5_k64_mr4: Function, pub fn_q5_k256_swz: Function, pub fn_q5_k256_5row: Function, pub fn_q5_k256_lds_mr2: Function, pub fn_hc_silu_up_mix_q5_64: Function, pub fn_hc_silu_up_mix_q5_32: Function, pub fn_q5_soa_hc_lds_v2: Function, pub fn_q5_soa_hc_lds_v2_sq: Function, pub fn_moe_down_hc_q5_64_sq: Function,
    pub fn_moe_gu_q5_all_v2: Function, pub fn_moe_down_hc_q5_v2: Function, pub fn_gdn_update_s4: Function, pub fn_gdn_norm_q8_s4: Function,
    pub h_emb_pinned: PinnedBuffer, pub h_ple_pinned: PinnedBuffer, pub h_state_pinned: PinnedBuffer,
    pub fn_apply_penalties: Function, pub fn_filter_cands: Function, pub fn_pack_cands: Function,
    pub d_pen_triples: DeviceBuffer, pub d_ban_ids: DeviceBuffer,
    pub d_cand_ids: DeviceBuffer, pub d_cand_vals: DeviceBuffer, pub d_cand_cnt: DeviceBuffer,
    pub h_pen_pinned: PinnedBuffer, pub h_ban_pinned: PinnedBuffer, pub h_cand_pinned: PinnedBuffer,
    pub rope_pos: i32,
    pub pos_tyx_history: Vec<[i32; 3]>,
    pub prefill_ctx: Option<crate::prefill::PrefillContext>,
    pub n_slots: usize,
    pub slot_max_ctx: usize,
    pub extra_slots: Vec<SlotState>,
    // Kernel & buffer weight-shared multi-slot (T06)
    pub fn_mb_embed_init: Function,
    pub fn_mb_ple_inject: Function,
    pub fn_mb_hc_norm: Function,
    pub fn_mb_hc_norm_s1: Function,
    pub fn_mb_hc_norm_s2: Function,
    pub mb_hc_part: DeviceBuffer,
    pub fn_mb_q5_gemv: Function,
    pub fn_mb_q8_gemv: Function,
    pub fn_mb_f16_gemv: Function,
    pub fn_mb_hc_silu_up_mix_q5: Function,
    pub fn_mb_gdn_conv: Function,
    pub fn_mb_gdn_step_q8: Function,
    pub fn_mb_q5_hc_out: Function,
    pub fn_mb_router_f16: Function,
    pub fn_mb_router_sel: Function,
    pub fn_mb_moe_unique: Function,
    pub fn_mb_router_sel_unique: Function,
    pub fn_mb_moe_gu_q5: Function,
    pub fn_mb_moe_down_hc_q5: Function,
    pub fn_mb_q5_k64_mr4: Function,
    pub fn_mb_qsa_rope: Function,
    pub fn_mb_qsa_idx_prep: Function,
    pub fn_mb_qsa_idx_score: Function,
    pub fn_mb_qsa_idx_filter: Function,
    pub fn_mb_qsa_idx_top: Function,
    pub fn_mb_qsa_attn_split: Function,
    pub fn_mb_qsa_attn_dense_split: Function,
    pub fn_mb_qsa_idx_k_pool_only: Function,
    pub fn_mb_qsa_attn_reduce_q8: Function,
    pub fn_mb_qsa_attn_dense_1step: Function,
    // T12.3: PLD K=3 (B=4 sequential on 1 slot)
    pub fn_pld_ple_inject: Function,
    pub fn_pld_gdn_step_q8: Function,
    pub fn_pld_qsa_idx_k_pool_only: Function,
    pub fn_pld_qsa_idx_prep: Function,
    // T08.1: token_embd Q8_0 residente in VRAM (515 MiB) + ID token su GPU
    pub d_tok_embd_q8: DeviceBuffer,
    pub d_tok_id: DeviceBuffer,
    pub d_mb_tok_ids: DeviceBuffer,
    pub h_mb_tok_ids_pinned: PinnedBuffer,
    pub fn_embed_init_tok_q8_p256: Function,
    // T11: Paged KV Cache & Copy-on-Write (256 token/pagina)
    pub max_pages: usize,
    pub total_pages: usize,
    pub slot_pages: Vec<Vec<i32>>,
    pub page_refs: Vec<i32>,
    pub page_table_dirty: bool,
    pub d_page_table: DeviceBuffer,
    pub h_page_table_pinned: PinnedBuffer,
    pub d_ple_hist_ptrs: DeviceBuffer,
    pub d_ssm_conv_ptrs: DeviceBuffer,
    pub d_ssm_m_ptrs: DeviceBuffer,
    pub d_qsa_kring_ptrs: DeviceBuffer,
    pub mb_emb_2048: DeviceBuffer,
    pub mb_ple_emb_2048: DeviceBuffer,
    pub mb_ple_key_8192: DeviceBuffer,
    pub mb_ple_val_2048: DeviceBuffer,
    pub mb_res_hc: DeviceBuffer,
    pub mb_xn_8192: DeviceBuffer,
    pub mb_xn_qs: DeviceBuffer,
    pub mb_xn_ds: DeviceBuffer,
    pub mb_raw_260: DeviceBuffer,
    pub mb_cur_f32: DeviceBuffer,
    pub mb_q8_qs: DeviceBuffer,
    pub mb_q8_ds: DeviceBuffer,
    pub mb_inject: DeviceBuffer,
    pub mb_qkv_12288: DeviceBuffer,
    pub mb_ba_64: DeviceBuffer,
    pub mb_q_ssm: DeviceBuffer,
    pub mb_k_ssm: DeviceBuffer,
    pub mb_v_ssm: DeviceBuffer,
    pub mb_beta_32: DeviceBuffer,
    pub mb_gate_32: DeviceBuffer,
    pub mb_ssm_qs: DeviceBuffer,
    pub mb_ssm_ds: DeviceBuffer,
    pub mb_qkv_qsa_9216: DeviceBuffer,
    pub mb_q_full_8192: DeviceBuffer,
    pub mb_k_raw_512: DeviceBuffer,
    pub mb_v_raw_512: DeviceBuffer,
    pub mb_idx_q_512: DeviceBuffer,
    pub mb_idx_k_128: DeviceBuffer,
    pub mb_router_logits: DeviceBuffer,
    pub mb_exp_ids: DeviceBuffer,
    pub mb_exp_w: DeviceBuffer,
    pub mb_moe_mid_qs: DeviceBuffer,
    pub mb_moe_mid_ds: DeviceBuffer,
    pub mb_logits: DeviceBuffer,
    pub mb_slot_ids: DeviceBuffer,
    pub mb_step_states: DeviceBuffer,
    pub mb_q_qsa: DeviceBuffer,
    pub mb_gate_qsa: DeviceBuffer,
    pub mb_idx_q_qs: DeviceBuffer,
    pub mb_idx_q_ds: DeviceBuffer,
    pub mb_idx_scores: DeviceBuffer,
    pub mb_idx_hist256: DeviceBuffer,
    pub mb_idx_cand_u: DeviceBuffer,
    pub mb_idx_cand_b: DeviceBuffer,
    pub mb_idx_cand_cnt: DeviceBuffer,
    pub mb_sel_idxs: DeviceBuffer,
    pub mb_part_m: DeviceBuffer,
    pub mb_part_l: DeviceBuffer,
    pub mb_part_acc: DeviceBuffer,
    pub d_uniq_eids: DeviceBuffer,
    pub d_uniq_cnts: DeviceBuffer,
    pub d_uniq_items: DeviceBuffer,
    pub d_uniq_num: DeviceBuffer,
    pub h_mb_emb_pinned: PinnedBuffer,
    pub h_mb_ple_pinned: PinnedBuffer,
    pub h_mb_slot_ids_pinned: PinnedBuffer,
    pub h_mb_states_pinned: PinnedBuffer,
    pub h_mb_sample_out_pinned: PinnedBuffer,
    pub mb_graphs: Vec<Option<GraphExec>>,
    pub mb_graphs_dense: Vec<Option<GraphExec>>,
    pub pld_graph: Option<GraphExec>,
    pub pld_graph_dense: Option<GraphExec>,
    pub pld_ple_hist_snaps: Option<DeviceBuffer>,
    pub pld_ssm_m_snaps: Vec<DeviceBuffer>,
    pub pld_ssm_conv_snaps: Vec<DeviceBuffer>,
    pub pld_k_ring_backups: Vec<DeviceBuffer>,
}

impl<'a> Qwen4Engine<'a> {
    pub fn load(gguf: &'a GgufModel, mi50_path: &Path, max_ctx: usize) -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_slots(gguf, mi50_path, max_ctx, 1)
    }

    pub fn load_with_slots(gguf: &'a GgufModel, mi50_path: &Path, max_ctx: usize, n_slots: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let n_slots = n_slots.clamp(1, 8);
        // T11 Paged KV: pool condiviso da total_pages pagine da 256 token (max_pages per slot)
        let max_pages = ((max_ctx + 255) / 256).max(1);
        let total_pages = max_pages;
        let slot_max_ctx = total_pages * 256;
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
        let mod_mb = Module::load_bytes(mi50_hal::MULTI_DECODE_HSACO)?;

        let fn_hc_norm = mod_moe.get_function("hc_rms_norm_q8")?;
        let fn_hc_norm_s1 = mod_moe.get_function("hc_rms_norm_q8_s1")?;
        let fn_hc_norm_s2 = mod_moe.get_function("hc_rms_norm_q8_s2")?;
        let d_hc_part = DeviceBuffer::alloc(4 * 16 * 4)?;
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
        let fn_router_fused_f16 = mod_moe.get_function("moe_router_gemv_top8_fused_f16_g64")?;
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
        let fn_q5_k64_mr2 = mod_moe.get_function("q5_soa_gemv_k64_mr2")?;
        // FASE 3: 4 righe/wave (16 righe/WG) per proiezioni Q5 large-rows (es. LM head 248320, QKV 9216)
        let fn_q5_k64_mr4 = mod_moe.get_function("q5_soa_gemv_k64_mr4")?;
        let fn_q5_k256_swz = mod_moe.get_function("q5_soa_gemv_k256_swz")?;
        let fn_q5_k256_5row = mod_moe.get_function("q5_soa_gemv_k256_5row")?;
        let fn_hc_apply_norm_64 = mod_moe.get_function("hc_apply_norm_q8_64_p256")?;
        let fn_q5_k256_lds_mr2 = mod_moe.get_function("q5_soa_gemv_k256_swz")?;
        let fn_hc_silu_up_mix_q5_64 = mod_moe.get_function("hc_fused_silu_up_mix_q5_64")?;
        let fn_hc_silu_up_mix_q5_32 = mod_moe.get_function("hc_fused_silu_up_mix_q5_32")?;
        let fn_q5_soa_hc_lds_v2 = mod_moe.get_function("q5_soa_gemv_sdot4_hc_lds_v2")?;
        let fn_q5_soa_hc_lds_v2_sq = mod_moe.get_function("q5_soa_gemv_sdot4_hc_lds_v2_p256")?;
        let fn_moe_down_hc_q5_64_sq = mod_moe.get_function("moe_down_sdot4_hc_q5_p256")?;
        let fn_moe_gu_q5_all_v2 = mod_moe.get_function("moe_gate_up_swiglu_q5_all_v2")?;
        let fn_moe_down_hc_q5_v2 = mod_moe.get_function("moe_down_sdot4_hc_q5_v2")?;
        let fn_apply_penalties = mod_moe.get_function("apply_logits_penalties")?;
        let fn_filter_cands = mod_moe.get_function("gpu_filter_candidates")?;
        let fn_pack_cands = mod_moe.get_function("gpu_pack_candidates")?;
        let fn_embed_init_tok_q8_p256 = mod_moe.get_function("embed_init_from_tok_q8_p256")?;
        std::mem::forget(mod_moe);

        let fn_embed_init = mod_seq.get_function("embed_init_hc")?;
        let fn_embed_init_sq = mod_seq.get_function("embed_init_hc_p256")?;
        let fn_f16_gemv = mod_seq.get_function("f16_gemv")?;
        let fn_ple_inject = mod_seq.get_function("ple_inject_layer1")?;
        let fn_ple_inject_g = mod_seq.get_function("ple_inject_layer1_g")?;
        let fn_ple_inject_g_sq = mod_seq.get_function("ple_inject_layer1_g_p256")?;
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
        let fn_gdn_step_q8_64 = mod_seq.get_function("gdn_conv_and_state_step_q8_g_v2")?;
        let fn_gdn_update_s4 = mod_seq.get_function("gdn_state_update_s4")?;
        let fn_gdn_norm_q8_s4 = mod_seq.get_function("gdn_out_norm_q8_s4")?;
        let fn_qsa_attn_reduce_q8_g = mod_seq.get_function("qsa_flash_decode_reduce_q8_g")?;
        let fn_qsa_idx_prep_g = mod_seq.get_function("qsa_indexer_prep_g")?;
        let fn_qsa_idx_score_g = mod_seq.get_function("qsa_indexer_score_blocks_g")?;
        let fn_qsa_idx_filter_g = mod_seq.get_function("qsa_indexer_cand_filter_g")?;
        let fn_qsa_idx_top_g = mod_seq.get_function("qsa_indexer_select_top2048_g")?;
        let fn_qsa_idx_k_pool_only_g = mod_seq.get_function("qsa_idx_k_pool_only_g")?;
        let fn_qsa_attn_dense_split_g = mod_seq.get_function("qsa_flash_decode_dense_split_g")?;
        let fn_qsa_attn_dense_1step_g = mod_seq.get_function("qsa_flash_decode_dense_1step_g_512")?;
        std::mem::forget(mod_seq);

        let fn_mb_embed_init = mod_mb.get_function("embed_init_from_tok_q8_mb_p256")?;
        let fn_mb_ple_inject = mod_mb.get_function("ple_inject_layer1_mb_p256")?;
        let fn_mb_hc_norm = mod_mb.get_function("hc_apply_norm_q8_64_mb_p256")?;
        let fn_mb_hc_norm_s1 = mod_mb.get_function("hc_rms_norm_q8_mb_s1")?;
        let fn_mb_hc_norm_s2 = mod_mb.get_function("hc_rms_norm_q8_mb_s2")?;
        let fn_mb_q5_gemv = mod_mb.get_function("q5_soa_gemv_smallb")?;
        let fn_mb_q8_gemv = mod_mb.get_function("q8_soa_gemv_smallb")?;
        let fn_mb_f16_gemv = mod_mb.get_function("f16_gemv_smallb")?;
        let fn_mb_hc_silu_up_mix_q5 = mod_mb.get_function("hc_fused_silu_up_mix_q5_smallb")?;
        let fn_mb_gdn_conv = mod_mb.get_function("gdn_conv_l2_norm_mb")?;
        let fn_mb_gdn_step_q8 = mod_mb.get_function("gdn_conv_and_state_step_q8_mb_v2")?;
        let fn_mb_q5_hc_out = mod_mb.get_function("q5_soa_gemv_sdot4_hc_smallb_p256")?;
        let fn_mb_router_f16 = mod_mb.get_function("moe_router_gemv_f16_smallb")?;
        let fn_mb_router_sel = mod_mb.get_function("moe_router_top8_select_w64_mb")?;
        let fn_mb_moe_unique = mod_mb.get_function("moe_build_unique_smallb")?;
        let fn_mb_router_sel_unique = mod_mb.get_function("moe_router_top8_and_unique_mb")?;
        let fn_mb_moe_gu_q5 = mod_mb.get_function("moe_gate_up_swiglu_q5_smallb")?;
        let fn_mb_moe_down_hc_q5 = mod_mb.get_function("moe_down_sdot4_hc_q5_smallb_p256")?;
        let fn_mb_q5_k64_mr4 = mod_mb.get_function("q5_soa_gemv_k64_mr4_smallb")?;
        let fn_mb_qsa_rope = mod_mb.get_function("qsa_qkv_rope_store_mrope_mb")?;
        let fn_mb_qsa_idx_prep = mod_mb.get_function("qsa_indexer_prep_mrope_mb")?;
        let fn_mb_qsa_idx_score = mod_mb.get_function("qsa_indexer_score_blocks_mb")?;
        let fn_mb_qsa_idx_filter = mod_mb.get_function("qsa_indexer_cand_filter_mb")?;
        let fn_mb_qsa_idx_top = mod_mb.get_function("qsa_indexer_select_top2048_mb")?;
        let fn_mb_qsa_attn_split = mod_mb.get_function("qsa_flash_decode_split_mb")?;
        let fn_mb_qsa_attn_dense_split = mod_mb.get_function("qsa_flash_decode_dense_split_mb")?;
        let fn_mb_qsa_idx_k_pool_only = mod_mb.get_function("qsa_idx_k_pool_only_mb")?;
        let fn_mb_qsa_attn_reduce_q8 = mod_mb.get_function("qsa_flash_decode_reduce_q8_mb")?;
        let fn_mb_qsa_attn_dense_1step = mod_mb.get_function("qsa_flash_decode_dense_1step_mb")?;
        let fn_pld_ple_inject = mod_mb.get_function("ple_inject_layer1_seq4")?;
        let fn_pld_gdn_step_q8 = mod_mb.get_function("gdn_conv_and_state_step_q8_seq4_v2")?;
        let fn_pld_qsa_idx_k_pool_only = mod_mb.get_function("qsa_idx_k_pool_only_seq4")?;
        let fn_pld_qsa_idx_prep = mod_mb.get_function("qsa_indexer_prep_mrope_seq4")?;
        std::mem::forget(mod_mb);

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
        let max_blocks = total_pages * 64;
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
                let kc = DeviceBuffer::alloc(slot_max_ctx * 2 * 256 * 2)?;
                let vc = DeviceBuffer::alloc(slot_max_ctx * 2 * 256 * 2)?;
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
        let d_cand_cnt = DeviceBuffer::alloc(4)?;
        d_cand_cnt.zero(&stream)?;
        let d_router_wg_cnt = DeviceBuffer::alloc(4)?;
        d_router_wg_cnt.zero(&stream)?;

        let n_ssm = ssm_conv_states.len();
        let n_qsa = qsa_idx_k_rings.len();
        let mut extra_slots = Vec::with_capacity(n_slots.saturating_sub(1));
        for s_id in 1..n_slots {
            let sp = DeviceBuffer::alloc(9 * 8192 * 4)?;
            sp.zero(&stream)?;
            let mut sc = Vec::with_capacity(n_ssm);
            let mut sm = Vec::with_capacity(n_ssm);
            for _ in 0..n_ssm {
                let c = DeviceBuffer::alloc(3 * 8192 * 4)?;
                let m = DeviceBuffer::alloc(32 * 128 * 128 * 2)?;
                c.zero(&stream)?;
                m.zero(&stream)?;
                sc.push(c);
                sm.push(m);
            }
            let mut kr = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                let r = DeviceBuffer::alloc(4 * 128 * 4)?;
                r.zero(&stream)?;
                kr.push(r);
            }
            let kv_base = s_id * slot_max_ctx;
            extra_slots.push(SlotState {
                ple_conv_hist: sp,
                ssm_conv_states: sc,
                ssm_m_states: sm,
                qsa_idx_k_rings: kr,
                prev1: None,
                prev2: None,
                rope_pos: 0,
                pos_tyx_history: vec![[0; 3]; slot_max_ctx],
                kv_base,
                pool_base: kv_base >> 2,
                graph_layer0: None,
                graph_exec: None,
                graph_exec_dense: None,
            });
        }

        // Tabelle puntatori device statiche per i kernel batched multi-slot
        let mut h_ple_ptrs = Vec::with_capacity(n_slots);
        h_ple_ptrs.push(ple_conv_hist.ptr as usize);
        for es in &extra_slots { h_ple_ptrs.push(es.ple_conv_hist.ptr as usize); }
        let d_ple_hist_ptrs = DeviceBuffer::alloc(n_slots * std::mem::size_of::<usize>())?;
        d_ple_hist_ptrs.copy_from_host(&h_ple_ptrs, &stream)?;

        let mut h_conv_ptrs = Vec::with_capacity(n_ssm * n_slots);
        let mut h_m_ptrs = Vec::with_capacity(n_ssm * n_slots);
        for l_idx in 0..n_ssm {
            h_conv_ptrs.push(ssm_conv_states[l_idx].ptr as usize);
            h_m_ptrs.push(ssm_m_states[l_idx].ptr as usize);
            for es in &extra_slots {
                h_conv_ptrs.push(es.ssm_conv_states[l_idx].ptr as usize);
                h_m_ptrs.push(es.ssm_m_states[l_idx].ptr as usize);
            }
        }
        let d_ssm_conv_ptrs = DeviceBuffer::alloc(h_conv_ptrs.len() * std::mem::size_of::<usize>())?;
        d_ssm_conv_ptrs.copy_from_host(&h_conv_ptrs, &stream)?;
        let d_ssm_m_ptrs = DeviceBuffer::alloc(h_m_ptrs.len() * std::mem::size_of::<usize>())?;
        d_ssm_m_ptrs.copy_from_host(&h_m_ptrs, &stream)?;

        let mut h_kring_ptrs = Vec::with_capacity(n_qsa * n_slots);
        for q_idx in 0..n_qsa {
            h_kring_ptrs.push(qsa_idx_k_rings[q_idx].ptr as usize);
            for es in &extra_slots {
                h_kring_ptrs.push(es.qsa_idx_k_rings[q_idx].ptr as usize);
            }
        }
        let d_qsa_kring_ptrs = DeviceBuffer::alloc(h_kring_ptrs.len() * std::mem::size_of::<usize>())?;
        d_qsa_kring_ptrs.copy_from_host(&h_kring_ptrs, &stream)?;

        // Buffer batch multi-slot allocati in dimensione piena solo se n_slots > 1 (zero VRAM extra per bench single-slot!)
        let b_cap = if n_slots > 1 { n_slots } else { 0 };
        let slot_max_blocks = (slot_max_ctx / 4).max(1);
        let mb_alloc = |elems_per_slot: usize| -> mi50_hal::Result<DeviceBuffer> {
            DeviceBuffer::alloc((b_cap * elems_per_slot).max(4))
        };
        let mb_emb_2048 = mb_alloc(2048 * 4)?;
        let mb_ple_emb_2048 = mb_alloc(2048 * 4)?;
        let mb_ple_key_8192 = mb_alloc(8192 * 4)?;
        let mb_ple_val_2048 = mb_alloc(2048 * 4)?;
        let mb_res_hc = mb_alloc(8192 * 4)?;
        let mb_xn_8192 = mb_alloc(8192 * 4)?;
        let mb_xn_qs = mb_alloc(256 * 32)?;
        let mb_xn_ds = mb_alloc(256 * 4)?;
        let mb_raw_260 = mb_alloc(260 * 4)?;
        let mb_cur_f32 = mb_alloc(2048 * 4)?;
        let mb_q8_qs = mb_alloc(64 * 32)?;
        let mb_q8_ds = mb_alloc(64 * 4)?;
        let mb_inject = mb_alloc(4 * 4)?;
        let mb_qkv_12288 = mb_alloc(12288 * 4)?;
        let mb_ba_64 = mb_alloc(64 * 4)?;
        let mb_q_ssm = mb_alloc(16 * 128 * 4)?;
        let mb_k_ssm = mb_alloc(16 * 128 * 4)?;
        let mb_v_ssm = mb_alloc(32 * 128 * 4)?;
        let mb_beta_32 = mb_alloc(32 * 4)?;
        let mb_gate_32 = mb_alloc(32 * 4)?;
        let mb_ssm_qs = mb_alloc(128 * 32)?;
        let mb_ssm_ds = mb_alloc(128 * 4)?;
        let mb_qkv_qsa_9216 = mb_alloc(9216 * 4)?;
        let mb_q_full_8192 = mb_alloc(8192 * 4)?;
        let mb_k_raw_512 = mb_alloc(512 * 4)?;
        let mb_v_raw_512 = mb_alloc(512 * 4)?;
        let mb_idx_q_512 = mb_alloc(512 * 4)?;
        let mb_idx_k_128 = mb_alloc(128 * 4)?;
        let mb_router_logits = mb_alloc(257 * 4)?;
        let mb_exp_ids = mb_alloc(8 * 4)?;
        let mb_exp_w = mb_alloc(9 * 4)?;
        let mb_moe_mid_qs = mb_alloc(9 * 16 * 32)?;
        let mb_moe_mid_ds = mb_alloc(9 * 16 * 4)?;
        let mb_logits = mb_alloc(248320 * 4)?;
        let mb_slot_ids = DeviceBuffer::alloc(8 * 4)?;
        let mb_step_states = DeviceBuffer::alloc(8 * 9 * 4)?;
        let mb_q_qsa = mb_alloc(16 * 256 * 4)?;
        let mb_gate_qsa = mb_alloc(16 * 256 * 4)?;
        let mb_idx_q_qs = mb_alloc(16 * 32)?;
        let mb_idx_q_ds = mb_alloc(16 * 4)?;
        let mb_idx_scores = mb_alloc(slot_max_blocks * 4)?;
        let mb_idx_hist256 = mb_alloc(1024 * 4)?;
        mb_idx_hist256.zero(&stream)?;
        let mb_idx_cand_u = mb_alloc(16384 * 4)?;
        let mb_idx_cand_b = mb_alloc(16384 * 4)?;
        let mb_idx_cand_cnt = DeviceBuffer::alloc(8 * 4)?;
        mb_idx_cand_cnt.zero(&stream)?;
        let mb_sel_idxs = mb_alloc(2048 * 4)?;
        let mb_part_m = mb_alloc(16 * 32 * 4)?;
        let mb_part_l = mb_alloc(16 * 32 * 4)?;
        let mb_part_acc = mb_alloc(16 * 32 * 256 * 4)?;
        let mb_graphs = (0..=n_slots).map(|_| None).collect();
        let mb_graphs_dense = (0..=n_slots).map(|_| None).collect();
        let mb_hc_part = DeviceBuffer::alloc((b_cap * 4 * 256 * 4).max(4))?;
        // T08.1: quantizzazione Q8_0 (64 blocchi x 34B = 2176 B/token) di token_embd in VRAM (515 MiB)
        let n_vocab = 248320usize;
        let q8_row_bytes = 2176usize;
        let d_tok_embd_q8 = DeviceBuffer::alloc(n_vocab * q8_row_bytes)?;
        {
            #[inline]
            fn f32_to_f16_bits(x: f32) -> u16 {
                let b = x.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let exp = ((b >> 23) & 0xff) as i32;
                let mant = b & 0x7f_ffff;
                if exp == 255 {
                    return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
                }
                let new_exp = exp - 127 + 15;
                if new_exp >= 31 {
                    return sign | 0x7c00;
                }
                if new_exp <= 0 {
                    if new_exp < -10 { return sign; }
                    let m = (mant | 0x80_0000) >> (1 - new_exp + 13);
                    return sign | (m as u16);
                }
                sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
            }
            let chunk_rows = 4096usize;
            let mut f32_row = [0.0f32; 2048];
            let mut q8_chunk = vec![0u8; chunk_rows * q8_row_bytes];
            for base in (0..n_vocab).step_by(chunk_rows) {
                let cnt = (n_vocab - base).min(chunk_rows);
                for r in 0..cnt {
                    let eoff = (base + r) * tok_embd_row_bytes;
                    dequantize_row(&tok_embd_bytes[eoff..eoff + tok_embd_row_bytes], tok_info.ggml_type, &mut f32_row);
                    let dst = &mut q8_chunk[r * q8_row_bytes..(r + 1) * q8_row_bytes];
                    for blk in 0..64 {
                        let slice = &f32_row[blk * 32..(blk + 1) * 32];
                        let mut amax = 0.0f32;
                        for &v in slice {
                            let av = v.abs();
                            if av > amax { amax = av; }
                        }
                        let scale = amax / 127.0f32;
                        let inv = if scale > 0.0f32 { 1.0f32 / scale } else { 0.0f32 };
                        let bp = &mut dst[blk * 34..(blk + 1) * 34];
                        let sb = f32_to_f16_bits(scale).to_le_bytes();
                        bp[0] = sb[0];
                        bp[1] = sb[1];
                        for i in 0..32 {
                            let q = (slice[i] * inv).round().clamp(-127.0, 127.0) as i8;
                            bp[2 + i] = q as u8;
                        }
                    }
                }
                d_tok_embd_q8.copy_from_host_at(&q8_chunk[..cnt * q8_row_bytes], base * q8_row_bytes, &stream)?;
            }
        }
        let d_tok_id = DeviceBuffer::alloc(4)?;
        let d_mb_tok_ids = DeviceBuffer::alloc(8 * 4)?;
        let h_mb_tok_ids_pinned = PinnedBuffer::alloc(8 * 4)?;
        // T11: Page table Paged KV [n_slots, max_pages] inizializzata a -1
        let slot_pages = vec![vec![-1i32; max_pages]; n_slots];
        let page_refs = vec![0i32; total_pages];
        let d_page_table = DeviceBuffer::alloc(n_slots * max_pages * 4)?;
        let mut h_page_table_pinned = PinnedBuffer::alloc(n_slots * max_pages * 4)?;
        h_page_table_pinned.as_slice_mut::<i32>(n_slots * max_pages).fill(-1);
        d_page_table.copy_from_host(h_page_table_pinned.as_slice_mut::<i32>(n_slots * max_pages), &stream)?;
        let d_uniq_eids = DeviceBuffer::alloc(64 * 4)?;
        let d_uniq_cnts = DeviceBuffer::alloc(64 * 4)?;
        let d_uniq_items = DeviceBuffer::alloc(64 * 8 * 4)?;
        let d_uniq_num = DeviceBuffer::alloc(4)?;
        let p_cap = (n_slots.max(1)).max(4);
        let h_mb_emb_pinned = PinnedBuffer::alloc(p_cap * 2048 * 4)?;
        let h_mb_ple_pinned = PinnedBuffer::alloc(p_cap * 2048 * 4)?;
        let h_mb_slot_ids_pinned = PinnedBuffer::alloc(8 * 4)?;
        let h_mb_states_pinned = PinnedBuffer::alloc(8 * 9 * 4)?;
        let h_mb_sample_out_pinned = PinnedBuffer::alloc(8 * 4)?;
        // Buffer compatto Zero-Atomic [4][256] (4 KB) per HC 64-WG (T08.2)
        let d_hc_sumsq = DeviceBuffer::alloc(4 * 256 * 4)?;
        d_hc_sumsq.zero(&stream)?;
        let d_gdn_oval = DeviceBuffer::alloc(32 * 128 * 4)?;
        let d_gdn_sq = DeviceBuffer::alloc(32 * 2 * 4)?;
        let d_gdn_flag = DeviceBuffer::alloc(32 * 4)?;
        d_gdn_flag.zero(&stream)?;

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
            fn_embed_init, fn_embed_init_sq, fn_f16_gemv, fn_ple_inject, fn_ple_inject_g, fn_ple_inject_g_sq,
            fn_hc_norm, fn_hc_norm_s1, fn_hc_norm_s2, fn_hc_apply_norm_64, d_hc_part, d_hc_sumsq, fn_hc_silu260,
            fn_hc_gate_mix, fn_hc_combine, fn_hc_fused_prep, fn_hc_fused_up_mix, fn_quant_lin, fn_q4_soa, fn_q4_soa_hc, fn_q8_soa, fn_q8_multirow,
            fn_router, fn_moe_gu, fn_moe_down_hc, fn_gpu_argmax,
            fn_gdn_conv, fn_gdn_step, fn_qsa_rope, fn_qsa_idx, fn_qsa_attn_split, fn_qsa_attn_reduce,
            fn_gdn_conv_g, fn_qsa_rope_g, fn_qsa_idx_g, fn_qsa_attn_split_g, fn_qsa_attn_reduce_g,
            fn_qsa_idx_prep_g, fn_qsa_idx_score_g, fn_qsa_idx_filter_g, fn_qsa_idx_top_g,
            fn_qsa_idx_k_pool_only_g, fn_qsa_attn_dense_split_g, fn_qsa_attn_dense_1step_g,
            d_step_state: DeviceBuffer::alloc(9 * 4)?, graph_layer0: None, graph_exec: None, graph_exec_dense: None,
            d_router_logits: DeviceBuffer::alloc(257 * 4)?,
            d_router_wg_cnt,
            d_argmax_val: DeviceBuffer::alloc(60 * 4)?,
            d_argmax_idx: DeviceBuffer::alloc(60 * 4)?,
            fn_router_gemv, fn_router_sel, fn_q4_soa_hc_lds, fn_argmax_s1, fn_argmax_s2,
            fn_q8_5row, fn_hc_silu_up_mix, fn_moe_gu_q8, fn_mtp_eh,
            fn_q4_k64_lds, fn_gdn_step_q8, fn_gdn_step_q8_64, d_gdn_oval, d_gdn_sq, d_gdn_flag, fn_qsa_attn_reduce_q8_g,
            fn_router_gemv_f16, fn_router_sel_w64, fn_router_fused_f16, fn_q4_5row, fn_hc_silu_up_mix_q4,
            fn_moe_gu_q4_all, fn_moe_down_hc_q4,
            fn_q5_soa, fn_q5_soa_hc_lds, fn_q5_5row, fn_hc_silu_up_mix_q5, fn_moe_gu_q5_all, fn_moe_down_hc_q5,
            fn_q5_k64_mr2, fn_q5_k64_mr4, fn_q5_k256_swz, fn_q5_k256_5row, fn_q5_k256_lds_mr2, fn_hc_silu_up_mix_q5_64, fn_hc_silu_up_mix_q5_32, fn_q5_soa_hc_lds_v2, fn_q5_soa_hc_lds_v2_sq, fn_moe_down_hc_q5_64_sq,
            fn_moe_gu_q5_all_v2, fn_moe_down_hc_q5_v2, fn_gdn_update_s4, fn_gdn_norm_q8_s4,
            h_emb_pinned: PinnedBuffer::alloc(2048 * 4)?,
            h_ple_pinned: PinnedBuffer::alloc(2048 * 4)?,
            h_state_pinned: PinnedBuffer::alloc(9 * 4)?,
            fn_apply_penalties, fn_filter_cands, fn_pack_cands,
            d_pen_triples: DeviceBuffer::alloc(1024 * 3 * 4)?,
            d_ban_ids: DeviceBuffer::alloc(256 * 4)?,
            d_cand_ids: DeviceBuffer::alloc(4096 * 4)?,
            d_cand_vals: DeviceBuffer::alloc(4096 * 4)?,
            d_cand_cnt,
            h_pen_pinned: PinnedBuffer::alloc(1024 * 3 * 4)?,
            h_ban_pinned: PinnedBuffer::alloc(256 * 4)?,
            h_cand_pinned: PinnedBuffer::alloc((2 + 1024 * 2) * 4)?,
            rope_pos: 0,
            pos_tyx_history: vec![[0; 3]; slot_max_ctx],
            prefill_ctx: None,
            n_slots,
            slot_max_ctx,
            extra_slots,
            fn_mb_embed_init, fn_mb_ple_inject, fn_mb_hc_norm, fn_mb_hc_norm_s1, fn_mb_hc_norm_s2, mb_hc_part,
            fn_mb_q5_gemv, fn_mb_q8_gemv, fn_mb_f16_gemv, fn_mb_hc_silu_up_mix_q5,
            fn_mb_gdn_conv, fn_mb_gdn_step_q8, fn_mb_q5_hc_out,
            fn_mb_router_f16, fn_mb_router_sel, fn_mb_moe_unique, fn_mb_router_sel_unique, fn_mb_moe_gu_q5, fn_mb_moe_down_hc_q5,
            fn_mb_q5_k64_mr4, fn_mb_qsa_rope, fn_mb_qsa_idx_prep, fn_mb_qsa_idx_score,
            fn_mb_qsa_idx_filter, fn_mb_qsa_idx_top, fn_mb_qsa_attn_split, fn_mb_qsa_attn_dense_split, fn_mb_qsa_idx_k_pool_only, fn_mb_qsa_attn_reduce_q8,
            fn_mb_qsa_attn_dense_1step,
            fn_pld_ple_inject, fn_pld_gdn_step_q8, fn_pld_qsa_idx_k_pool_only, fn_pld_qsa_idx_prep,
            d_tok_embd_q8, d_tok_id, d_mb_tok_ids, h_mb_tok_ids_pinned, fn_embed_init_tok_q8_p256,
            max_pages, total_pages, slot_pages, page_refs, page_table_dirty: false, d_page_table, h_page_table_pinned,
            d_ple_hist_ptrs, d_ssm_conv_ptrs, d_ssm_m_ptrs, d_qsa_kring_ptrs,
            mb_emb_2048, mb_ple_emb_2048, mb_ple_key_8192, mb_ple_val_2048,
            mb_res_hc, mb_xn_8192, mb_xn_qs, mb_xn_ds, mb_raw_260,
            mb_cur_f32, mb_q8_qs, mb_q8_ds, mb_inject,
            mb_qkv_12288, mb_ba_64, mb_q_ssm, mb_k_ssm, mb_v_ssm, mb_beta_32, mb_gate_32,
            mb_ssm_qs, mb_ssm_ds, mb_qkv_qsa_9216, mb_q_full_8192, mb_k_raw_512, mb_v_raw_512,
            mb_idx_q_512, mb_idx_k_128,
            mb_router_logits, mb_exp_ids, mb_exp_w, mb_moe_mid_qs, mb_moe_mid_ds,
            mb_logits, mb_slot_ids, mb_step_states,
            mb_q_qsa, mb_gate_qsa, mb_idx_q_qs, mb_idx_q_ds, mb_idx_scores, mb_idx_hist256,
            mb_idx_cand_u, mb_idx_cand_b, mb_idx_cand_cnt, mb_sel_idxs,
            mb_part_m, mb_part_l, mb_part_acc,
            d_uniq_eids, d_uniq_cnts, d_uniq_items, d_uniq_num,
            h_mb_emb_pinned, h_mb_ple_pinned, h_mb_slot_ids_pinned, h_mb_states_pinned, h_mb_sample_out_pinned,
            mb_graphs, mb_graphs_dense,
            pld_graph: None,
            pld_graph_dense: None,
            pld_ple_hist_snaps: None,
            pld_ssm_m_snaps: Vec::new(),
            pld_ssm_conv_snaps: Vec::new(),
            pld_k_ring_backups: Vec::new(),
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
            if k == 2048 {
                // Ripristinato mr2 (1.06ms più veloce di mr4 su B=1 per maggior parallelismo wave su 60 CU)
                let gx8 = (rows as u32 + 7) / 8;
                self.fn_q5_k64_mr2.launch((gx8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
                    &mut pdm_w as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                    &mut pds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                ])
            } else {
                self.fn_q5_soa.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
                    &mut pdm_w as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                    &mut pds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
                ])
            }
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
        // Ripristinato 1-kernel hc_rms_norm_q8: lo split a 2 kernel s1/s2 aggiungeva 81 barriere extra
        let (mut pr, mut wn, mut pxn, mut pxqs, mut pxds) = (self.d_res_hc.ptr, wn_ptr, self.d_xn_8192.ptr, self.d_xn_qs.ptr, self.d_xn_ds.ptr);
        self.fn_hc_norm.launch((4, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
        ])?;

        let mut rows_di: i32 = if has_inject { 260 } else { 256 };
        let (mut wdi_qs, mut wdi_qh, mut wdi_d, mut praw, mut kb256) = (wdi.qs_ptr, wdi.qh_ptr, wdi.scale_ptr, self.d_raw_260.ptr, 256i32);
        if wdi.dtype == 5 {
            // Ripristino k256_swz (grid 65x256): ha 0 spill e risulta 0.34 ms più veloce/tok di 5row (2.34 vs 2.68 ms in T06C vs T06D)
            let _ = kb256;
            let gx_hc = (rows_di as u32 + 3) / 4;
            self.fn_q5_k256_swz.launch((gx_hc, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_qh as *mut _ as *mut c_void,
                &mut wdi_d as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void,
                &mut pxds as *mut _ as *mut c_void, &mut praw as *mut _ as *mut c_void,
                &mut rows_di as *mut _ as *mut c_void,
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
            // Ripristino grid 64x256 (T06C): zero spill e nessun doppio passaggio su LDS s_terms
            self.fn_hc_silu_up_mix_q5_64.launch((64, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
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

    // PATCH T07A (Vera P2): HyperConnections su 64 WG (60 CU) leggendo d_hc_sumsq[4] pre-accumulato + k256 LDS 9KB mr2.
    // Fallback automatico a run_hc_mix su pesi Q4/Q8.
    pub unsafe fn run_hc_mix_sq(&self, wn_ptr: *mut c_void, wdi: &TensorBuf, wup: &TensorBuf, has_inject: bool) -> mi50_hal::Result<()> {
        if wdi.dtype != 5 || wup.dtype != 5 {
            return self.run_hc_mix(wn_ptr, wdi, wup, has_inject);
        }
        let (mut pr, mut wn, mut psq, mut pxn, mut pxqs, mut pxds) = (
            self.d_res_hc.ptr, wn_ptr, self.d_hc_sumsq.ptr, self.d_xn_8192.ptr, self.d_xn_qs.ptr, self.d_xn_ds.ptr
        );
        self.fn_hc_apply_norm_64.launch((64, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
            &mut psq as *mut _ as *mut c_void, &mut pxn as *mut _ as *mut c_void,
            &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
        ])?;

        let mut rows_di: i32 = if has_inject { 260 } else { 256 };
        let (mut wdi_qs, mut wdi_qh, mut wdi_d, mut praw) = (wdi.qs_ptr, wdi.qh_ptr, wdi.scale_ptr, self.d_raw_260.ptr);
        let gx_hc = (rows_di as u32 + 3) / 4;
        // T08.2: usiamo direttamente k256_swz (zero atomic, zero clear necessario!)
        self.fn_q5_k256_swz.launch((gx_hc, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_qh as *mut _ as *mut c_void,
            &mut wdi_d as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void,
            &mut pxds as *mut _ as *mut c_void, &mut praw as *mut _ as *mut c_void,
            &mut rows_di as *mut _ as *mut c_void,
        ])?;

        let mut pinj = if has_inject { self.d_inject.ptr } else { std::ptr::null_mut() };
        let (mut wup_qs, mut wup_qh, mut wup_d) = (wup.qs_ptr, wup.qh_ptr, wup.scale_ptr);
        let (mut pc, mut pqs, mut pds) = (self.d_cur_f32.ptr, self.d_q8_qs.ptr, self.d_q8_ds.ptr);
        self.fn_hc_silu_up_mix_q5_64.launch((64, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut wup_qs as *mut _ as *mut c_void, &mut wup_qh as *mut _ as *mut c_void,
            &mut wup_d as *mut _ as *mut c_void, &mut praw as *mut _ as *mut c_void,
            &mut pinj as *mut _ as *mut c_void, &mut pxn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
            &mut pds as *mut _ as *mut c_void,
        ])?;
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

        self.ensure_slot_pages_for_write(0, pos as usize, 1)?;
        self.sync_page_table()?;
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

        self.d_tok_id.copy_from_host(&[token], &self.stream)?;
        let (mut p_tokq8, mut p_tokid, mut pr, mut psq) = (
            self.d_tok_embd_q8.ptr, self.d_tok_id.ptr, self.d_res_hc.ptr, self.d_hc_sumsq.ptr
        );
        unsafe {
            self.fn_embed_init_tok_q8_p256.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut p_tokq8 as *mut _ as *mut c_void, &mut p_tokid as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
            ])?;
        }
        let is_dense = pos < 2048;
        {
            let n_sel = if is_dense { pos + 1 } else if ((pos + 1) & 3) == 0 { 2048 } else { 2044 + ((pos + 1) & 3) };
            let n_split = if is_dense { ((n_sel + 63) / 64).clamp(1, 16) } else { ((n_sel + 63) / 64).clamp(1, 32) };
            let blk0_tyx = self.pos_tyx_history[(pos & !3) as usize];
            let st_slice = self.h_state_pinned.as_slice_mut::<i32>(9);
            st_slice.copy_from_slice(&[pos, pos % 3, pos % 9, n_sel, n_split, pos, blk0_tyx[0], blk0_tyx[1], blk0_tyx[2]]);
            self.d_step_state.copy_from_host(st_slice, &self.stream)?;
        }
        let mut pstate = self.d_step_state.ptr;
        let mut ssm_idx = 0usize;
        let mut qsa_idx = 0usize;

        for (il, layer) in self.layers.iter().enumerate() {
            let _ = il;
            ev_step(&mut t_hc, &mut || unsafe {
                self.run_hc_mix_sq(layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true)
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
                    let (mut cw, mut dt, mut sa, mut ch) = (ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, self.ssm_conv_states[ssm_idx].ptr);
                    let (mut sn, mut sm) = (ssm.ssm_norm.ptr, self.ssm_m_states[ssm_idx].ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    let _ = &mut t_gdn_conv;
                    ev_step(&mut t_gdn_step, &mut || unsafe {
                        self.fn_gdn_step_q8_64.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                            &mut pstate as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
                            &mut sm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void,
                        ])
                    })?;
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        ssm.ssm_out.qs_ptr, ssm.ssm_out.qh_ptr, ssm.ssm_out.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    ev_step(&mut t_ssm_out, &mut || unsafe {
                        if ssm.ssm_out.dtype == 5 {
                            self.fn_q5_soa_hc_lds_v2_sq.launch((2048 / 8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                                &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                                &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                                &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                                &mut kb128 as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
                            ])
                        } else {
                            self.fn_q4_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                                &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                                &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                            ])
                        }
                    })?;
                    ssm_idx += 1;
                }
                AttnBlock::Qsa(qsa) => {
                    let (pqf, pkr, pvr) = (self.d_q_full_8192.ptr, self.d_k_raw_512.ptr, self.d_v_raw_512.ptr);
                    let has_qkv = qsa.qkv_proj.is_some();
                    ev_step(&mut t_qsa_qkv, &mut || unsafe {
                        if let Some(qkv) = &qsa.qkv_proj {
                            self.gemv_tb(qkv, pc, pqs, pds, self.d_qkv_qsa_9216.ptr, 9216, 2048)
                        } else {
                            self.gemv_tb(qsa.q_proj.as_ref().unwrap(), pc, pqs, pds, pqf, 8192, 2048)?;
                            self.gemv_tb(qsa.k_proj.as_ref().unwrap(), pc, pqs, pds, pkr, 512, 2048)?;
                            self.gemv_tb(qsa.v_proj.as_ref().unwrap(), pc, pqs, pds, pvr, 512, 2048)
                        }
                    })?;
                    let (mut qnw, mut knw) = (qsa.q_norm.ptr, qsa.k_norm.ptr);
                    let (mut pqf2, mut pkr2, mut pvr2) = if has_qkv {
                        unsafe { (self.d_qkv_qsa_9216.ptr, self.d_qkv_qsa_9216.ptr.add(8192 * 4), self.d_qkv_qsa_9216.ptr.add(8704 * 4)) }
                    } else {
                        (pqf, pkr, pvr)
                    };
                    let (slot_kc, slot_vc, slot_kr, slot_pqs, slot_pd) = unsafe { self.slot_qsa_ptrs(0, qsa_idx) };
                    let (mut pqo, mut pgo, mut pkc, mut pvc) = (self.d_q_qsa.ptr, self.d_gate_qsa.ptr, slot_kc, slot_vc);
                    let mut ppt = unsafe { self.slot_page_table_ptr(0) };
                    let (mut pidx_k, mut iknw) = (self.d_idx_k_128.ptr, qsa.idx_k_norm.ptr);
                    let (mut pkring, mut ppool_qs, mut ppool_d) = (slot_kr, slot_pqs, slot_pd);
                    let (mut p_m, mut p_l, mut p_acc) = (self.d_part_m.ptr, self.d_part_l.ptr, self.d_part_acc.ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    ev_step(&mut t_qsa_attn, &mut || unsafe {
                        self.fn_qsa_rope_g.launch((18, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pqf2 as *mut _ as *mut c_void, &mut pkr2 as *mut _ as *mut c_void, &mut pvr2 as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                            &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                            &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void,
                        ])?;
                        self.gemv_tb(&qsa.idx_k_proj, pc, pqs, pds, pidx_k, 128, 2048)?;
                        if is_dense {
                            self.fn_qsa_idx_k_pool_only_g.launch((1, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                                &mut pidx_k as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut pstate as *mut _ as *mut c_void, &mut pkring as *mut _ as *mut c_void,
                                &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                            ])?;
                            self.fn_qsa_attn_dense_1step_g.launch((16, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                                &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                                &mut pvc as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                                &mut pstate as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                            ])
                        } else {
                            let mut pidx_q = self.d_idx_q_512.ptr;
                            self.gemv_tb(&qsa.idx_q_proj, pc, pqs, pds, pidx_q, 512, 2048)?;
                            let (mut iqnw, mut piqqs, mut piqds) = (qsa.idx_q_norm.ptr, self.d_idx_q_qs.ptr, self.d_idx_q_ds.ptr);
                            let mut pscores = self.d_idx_scores.ptr;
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
                                &mut ppt as *mut _ as *mut c_void,
                            ])?;
                            self.fn_qsa_idx_score_g.launch((120, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                                &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                                &mut pstate as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                                &mut phist as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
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
                            self.fn_qsa_attn_split_g.launch((16, 32, 1), (64, 1, 1), 0, &self.stream, &mut [
                                &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                                &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                                &mut pstate as *mut _ as *mut c_void,
                                &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                            ])?;
                            self.fn_qsa_attn_reduce_q8_g.launch((16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                                &mut pgo as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            ])
                        }
                    })?;
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        qsa.out_proj.qs_ptr, qsa.out_proj.qh_ptr, qsa.out_proj.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    ev_step(&mut t_qsa_out, &mut || unsafe {
                        if qsa.out_proj.dtype == 5 {
                            self.fn_q5_soa_hc_lds_v2_sq.launch((2048 / 8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                                &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                                &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                                &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                                &mut kb128 as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
                            ])
                        } else {
                            self.fn_q4_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                                &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                                &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                            ])
                        }
                    })?;
                    qsa_idx += 1;
                }
            }
            let mut pinj = self.d_inject.ptr;
            ev_step(&mut t_hc, &mut || unsafe {
                self.run_hc_mix_sq(layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true)
            })?;
            let (mut wgi, mut wgish, mut peids, mut pew) = (layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr, self.d_exp_ids.ptr, self.d_exp_w.ptr);
            let (mut prlog, mut pwgcnt) = (self.d_router_logits.ptr, self.d_router_wg_cnt.ptr);
            ev_step(&mut t_router, &mut || unsafe {
                if layer.ffn_gate_inp_dtype == 1 {
                    self.fn_router_fused_f16.launch((64, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
                        &mut pwgcnt as *mut _ as *mut c_void,
                        &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                    ])
                } else {
                    self.fn_router_gemv.launch((32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
                    ])?;
                    self.fn_router_sel_w64.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                        &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                    ])
                }
            })?;
            let (mut pmid_qs, mut pmid_ds) = (self.d_moe_mid_qs.ptr, self.d_moe_mid_ds.ptr);
            let (mut wg_qs, mut wg_qh, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.qh_ptr, layer.ffn_gate_exps.scale_ptr);
            let (mut wu_qs, mut wu_qh, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.qh_ptr, layer.ffn_up_exps.scale_ptr);
            let (mut wd_qs, mut wd_qh, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.qh_ptr, layer.ffn_down_exps.scale_ptr);
            let (mut wgsh_qs, mut wgsh_qh, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.qh_ptr, layer.ffn_gate_shexp.scale_ptr);
            let (mut wush_qs, mut wush_qh, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.qh_ptr, layer.ffn_up_shexp.scale_ptr);
            let (mut wdsh_qs, mut wdsh_qh, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.qh_ptr, layer.ffn_down_shexp.scale_ptr);
            ev_step(&mut t_moe_gu, &mut || unsafe {
                if layer.ffn_gate_shexp.dtype == 5 {
                    self.fn_moe_gu_q5_all.launch((16, 9, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wg_qs as *mut _ as *mut c_void, &mut wg_qh as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                        &mut wu_qs as *mut _ as *mut c_void, &mut wu_qh as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                        &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                        &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                        &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                        &mut peids as *mut _ as *mut c_void, &mut pmid_qs as *mut _ as *mut c_void,
                        &mut pmid_ds as *mut _ as *mut c_void,
                    ])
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
                    ])
                }
            })?;
            ev_step(&mut t_moe_down, &mut || unsafe {
                if layer.ffn_down_shexp.dtype == 5 {
                    self.fn_moe_down_hc_q5_64_sq.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                        &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                        &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                        &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                        &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        &mut psq as *mut _ as *mut c_void,
                    ])
                } else {
                    let fn_dn = if layer.ffn_down_shexp.dtype == 4 { &self.fn_moe_down_hc_q4 } else { &self.fn_moe_down_hc };
                    fn_dn.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                        &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                        &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                        &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                        &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                    ])
                }
            })?;
        }
        let mut t_head = 0.0f64;
        ev_step(&mut t_head, &mut || unsafe {
            self.run_hc_mix_sq(self.out_hc_norm.ptr, &self.out_hc_down, &self.out_hc_up, false)?;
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

    #[allow(dead_code)]
    unsafe fn encode_forward_graph(&self) -> mi50_hal::Result<()> {
        self.encode_forward_graph_slot(0, false)
    }

    pub fn slot_kv_base(&self, slot_id: usize) -> usize {
        if slot_id == 0 { 0 } else { self.extra_slots[slot_id - 1].kv_base }
    }

    pub fn slot_pool_base(&self, slot_id: usize) -> usize {
        if slot_id == 0 { 0 } else { self.extra_slots[slot_id - 1].pool_base }
    }

    pub fn slot_rope_pos(&self, slot_id: usize) -> i32 {
        if slot_id == 0 { self.rope_pos } else { self.extra_slots[slot_id - 1].rope_pos }
    }

    pub fn slot_pos_tyx_len(&self, slot_id: usize) -> usize {
        if slot_id == 0 { self.pos_tyx_history.len() } else { self.extra_slots[slot_id - 1].pos_tyx_history.len() }
    }

    /// Restituisce puntatori QSA (base pool fisico Paged KV) e k_ring per-slot.
    pub unsafe fn slot_qsa_ptrs(&self, slot_id: usize, qsa_idx: usize) -> (*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void) {
        let k_ptr = self.qsa_k_caches[qsa_idx].ptr;
        let v_ptr = self.qsa_v_caches[qsa_idx].ptr;
        let kr_ptr = if slot_id == 0 {
            self.qsa_idx_k_rings[qsa_idx].ptr
        } else {
            self.extra_slots[slot_id - 1].qsa_idx_k_rings[qsa_idx].ptr
        };
        let pqs_ptr = self.qsa_idx_pool_qs[qsa_idx].ptr;
        let pd_ptr = self.qsa_idx_pool_d[qsa_idx].ptr;
        (k_ptr, v_ptr, kr_ptr, pqs_ptr, pd_ptr)
    }

    /// T11: Puntatore device alla page table dello slot (`&d_page_table[slot_id * max_pages]`).
    pub unsafe fn slot_page_table_ptr(&self, slot_id: usize) -> *mut c_void {
        self.d_page_table.ptr.add(slot_id * self.max_pages * 4)
    }

    /// T11: Numero di pagine fisiche attualmente libere (`page_refs == 0`).
    pub fn free_pages_count(&self) -> usize {
        self.page_refs.iter().filter(|&&r| r == 0).count()
    }

    /// T11: Numero di pagine logiche attualmente assegnate allo slot `slot_id`.
    pub fn slot_used_pages(&self, slot_id: usize) -> usize {
        if slot_id >= self.slot_pages.len() {
            return 0;
        }
        self.slot_pages[slot_id].iter().filter(|&&p| p >= 0).count()
    }

    /// T11: Rilascia tutte le pagine assegnate allo slot `slot_id` decrementando `page_refs`.
    pub fn free_slot_pages(&mut self, slot_id: usize) {
        if slot_id >= self.slot_pages.len() {
            return;
        }
        for p in &mut self.slot_pages[slot_id] {
            if *p >= 0 {
                let idx = *p as usize;
                if self.page_refs[idx] > 0 {
                    self.page_refs[idx] -= 1;
                }
                *p = -1;
                self.page_table_dirty = true;
            }
        }
    }

    /// T11: Garantisce pagine fisiche dedicate in scrittura per `[start_pos, start_pos + n_new)`.
    /// Se una pagina è condivisa (`page_refs > 1`, CoW), esegue il detach con copia D2D se `start_pos % 256 != 0`.
    pub fn ensure_slot_pages_for_write(&mut self, slot_id: usize, start_pos: usize, n_new: usize) -> mi50_hal::Result<()> {
        if n_new == 0 {
            return Ok(());
        }
        let first_lp = start_pos / 256;
        let last_lp = (start_pos + n_new - 1) / 256;
        assert!(last_lp < self.max_pages, "Paged KV overflow: lp {} >= max_pages {}", last_lp, self.max_pages);
        for lp in first_lp..=last_lp {
            let cur_p = self.slot_pages[slot_id][lp];
            if cur_p < 0 {
                let free_p = self.page_refs.iter().position(|&r| r == 0)
                    .ok_or(mi50_hal::HipError::Code(2))?;
                self.page_refs[free_p] = 1;
                self.slot_pages[slot_id][lp] = free_p as i32;
                self.page_table_dirty = true;
            } else if self.page_refs[cur_p as usize] > 1 {
                let new_p = self.page_refs.iter().position(|&r| r == 0)
                    .ok_or(mi50_hal::HipError::Code(2))?;
                // Copia D2D necessaria quando si scrive a metà pagina condivisa (CoW)
                if lp == first_lp && (start_pos & 255) != 0 {
                    let kv_page_bytes = 256 * 2 * 256 * 2;
                    let pqs_page_bytes = 64 * 4 * 8 * 4;
                    let pd_page_bytes = 64 * 4 * 2;
                    let src_kv = (cur_p as usize) * kv_page_bytes;
                    let dst_kv = new_p * kv_page_bytes;
                    let src_qs = (cur_p as usize) * pqs_page_bytes;
                    let dst_qs = new_p * pqs_page_bytes;
                    let src_pd = (cur_p as usize) * pd_page_bytes;
                    let dst_pd = new_p * pd_page_bytes;
                    for q in 0..self.qsa_k_caches.len() {
                        self.qsa_k_caches[q].copy_dev_offset_d2d_async(dst_kv, &self.qsa_k_caches[q], src_kv, kv_page_bytes, &self.stream)?;
                        self.qsa_v_caches[q].copy_dev_offset_d2d_async(dst_kv, &self.qsa_v_caches[q], src_kv, kv_page_bytes, &self.stream)?;
                        self.qsa_idx_pool_qs[q].copy_dev_offset_d2d_async(dst_qs, &self.qsa_idx_pool_qs[q], src_qs, pqs_page_bytes, &self.stream)?;
                        self.qsa_idx_pool_d[q].copy_dev_offset_d2d_async(dst_pd, &self.qsa_idx_pool_d[q], src_pd, pd_page_bytes, &self.stream)?;
                    }
                }
                self.page_refs[cur_p as usize] -= 1;
                self.page_refs[new_p] = 1;
                self.slot_pages[slot_id][lp] = new_p as i32;
                self.page_table_dirty = true;
            }
        }
        Ok(())
    }

    /// T11: Sincronizza `d_page_table` su GPU se modificata.
    pub fn sync_page_table(&mut self) -> mi50_hal::Result<()> {
        if !self.page_table_dirty {
            return Ok(());
        }
        let total = self.n_slots * self.max_pages;
        let dst = self.h_page_table_pinned.as_slice_mut::<i32>(total);
        for s in 0..self.n_slots {
            let off = s * self.max_pages;
            dst[off..off + self.max_pages].copy_from_slice(&self.slot_pages[s]);
        }
        self.d_page_table.copy_from_host(dst, &self.stream)?;
        self.page_table_dirty = false;
        Ok(())
    }

    /// Codifica il grafo HIP per il singolo slot `slot_id` (modalità `dense` < 2048 o `sparse` >= 2048).
    pub unsafe fn encode_forward_graph_slot(&self, slot_id: usize, dense: bool) -> mi50_hal::Result<()> {
        self.encode_forward_graph_slot_range(slot_id, dense, 0, self.layers.len())
    }

    /// T08.1 (parte 2): Codifica un intervallo di layer `[start_layer, end_layer)` per consentire
    /// l'overlap CPU PLE lookup + H2D durante l'esecuzione asincrona di `Layer 0` su GPU.
    pub unsafe fn encode_forward_graph_slot_range(
        &self,
        slot_id: usize,
        dense: bool,
        start_layer: usize,
        end_layer: usize,
    ) -> mi50_hal::Result<()> {
        assert!(slot_id < self.n_slots, "slot_id {} >= n_slots {}", slot_id, self.n_slots);
        let (ple_hist_ptr, ssm_convs, ssm_ms) = if slot_id == 0 {
            (self.ple_conv_hist.ptr, &self.ssm_conv_states, &self.ssm_m_states)
        } else {
            let es = &self.extra_slots[slot_id - 1];
            (es.ple_conv_hist.ptr, &es.ssm_conv_states, &es.ssm_m_states)
        };
        let (mut p_tokq8, mut p_tokid, mut pr, mut psq) = (
            self.d_tok_embd_q8.ptr, self.d_tok_id.ptr, self.d_res_hc.ptr, self.d_hc_sumsq.ptr
        );
        if start_layer == 0 {
            // PATCH T08.1 + T08.2: embed_init_from_tok_q8_p256 legge token_embd Q8_0 in VRAM e scrive d_hc_part256[4][256]
            self.fn_embed_init_tok_q8_p256.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut p_tokq8 as *mut _ as *mut c_void, &mut p_tokid as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
            ])?;
        }
        let mut ssm_idx = (0..start_layer).filter(|&i| (i + 1) % 4 != 0).count();
        let mut qsa_idx = start_layer - ssm_idx;
        let mut pstate = self.d_step_state.ptr;

        for il in start_layer..end_layer {
            let layer = &self.layers[il];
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
                    self.ple_w.conv1d.ptr, ple_hist_ptr
                );
                self.fn_ple_inject_g_sq.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pk8m as *mut _ as *mut c_void, &mut pv2m as *mut _ as *mut c_void,
                    &mut nk as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                    &mut ch as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
                ])?;
            }
            self.run_hc_mix_sq(layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true)?;
            let (mut pqs, mut pds, mut pc) = (self.d_q8_qs.ptr, self.d_q8_ds.ptr, self.d_cur_f32.ptr);
            match &layer.attn {
                AttnBlock::Ssm(ssm) => {
                    let mut pqkv = self.d_qkv_12288.ptr;
                    let mut pba = self.d_ba_64.ptr;
                    self.gemv_tb(&ssm.qkv_gate, pc, pqs, pds, pqkv, 12288, 2048)?;
                    self.gemv_tb(&ssm.beta_alpha, pc, pqs, pds, pba, 64, 2048)?;
                    let (mut cw, mut dt, mut sa, mut ch) = (ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, ssm_convs[ssm_idx].ptr);
                    let (mut sn, mut sm) = (ssm.ssm_norm.ptr, ssm_ms[ssm_idx].ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    // PATCH T08.3: gdn_conv_and_state_step_q8_g fonde conv1d + L2 + GDN state step + norm Q8 (-30 kernel/tok)
                    self.fn_gdn_step_q8_64.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                        &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                        &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
                        &mut sm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                        &mut psds as *mut _ as *mut c_void,
                    ])?;
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        ssm.ssm_out.qs_ptr, ssm.ssm_out.qh_ptr, ssm.ssm_out.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    if ssm.ssm_out.dtype == 5 {
                        self.fn_q5_soa_hc_lds_v2_sq.launch((2048 / 8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                            &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                            &mut kb128 as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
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
                    let (slot_kc, slot_vc, slot_kr, slot_pqs, slot_pd) = self.slot_qsa_ptrs(slot_id, qsa_idx);
                    let (mut pqo, mut pgo, mut pkc, mut pvc) = (self.d_q_qsa.ptr, self.d_gate_qsa.ptr, slot_kc, slot_vc);
                    let mut ppt = self.slot_page_table_ptr(slot_id);
                    self.fn_qsa_rope_g.launch((18, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pqf as *mut _ as *mut c_void, &mut pkr as *mut _ as *mut c_void, &mut pvr as *mut _ as *mut c_void,
                        &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                        &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                        &mut ppt as *mut _ as *mut c_void,
                    ])?;
                    // PATCH P3 Dual-Graph QSA: per pos < 2048 popola k_ring/pool senza scoring Sparse Indexer e usa Paged KV
                    let (mut p_m, mut p_l, mut p_acc) = (self.d_part_m.ptr, self.d_part_l.ptr, self.d_part_acc.ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs.ptr, self.d_ssm_ds.ptr);
                    let (mut pidx_k, mut iknw) = (self.d_idx_k_128.ptr, qsa.idx_k_norm.ptr);
                    let (mut pkring, mut ppool_qs, mut ppool_d) = (slot_kr, slot_pqs, slot_pd);
                    self.gemv_tb(&qsa.idx_k_proj, pc, pqs, pds, pidx_k, 128, 2048)?;
                    if dense {
                        self.fn_qsa_idx_k_pool_only_g.launch((1, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut pidx_k as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                            &mut pstate as *mut _ as *mut c_void, &mut pkring as *mut _ as *mut c_void,
                            &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void,
                        ])?;
                        // PATCH T07A: 1 solo kernel dense_1step_g (split-4 in LDS + gate + Q8) elimina reduce_q8_g (-10 kernel/tok)
                        self.fn_qsa_attn_dense_1step_g.launch((16, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                            &mut pvc as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                            &mut pstate as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        let mut pidx_q = self.d_idx_q_512.ptr;
                        self.gemv_tb(&qsa.idx_q_proj, pc, pqs, pds, pidx_q, 512, 2048)?;
                        let (mut iqnw, mut piqqs, mut piqds) = (
                            qsa.idx_q_norm.ptr, self.d_idx_q_qs.ptr, self.d_idx_q_ds.ptr
                        );
                        let mut pscores = self.d_idx_scores.ptr;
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
                            &mut ppt as *mut _ as *mut c_void,
                        ])?;
                        self.fn_qsa_idx_score_g.launch((120, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                            &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                            &mut pstate as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                            &mut phist as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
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
                        self.fn_qsa_attn_split_g.launch((16, 32, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                            &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                            &mut pstate as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void,
                        ])?;
                    }
                    if !dense {
                        // Sparse >= 2048 usa split_g + reduce_q8_g; dense < 2048 ha già prodotto Q8 in 1step_g
                        self.fn_qsa_attn_reduce_q8_g.launch((16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
                            &mut pgo as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                        ])?;
                    }
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128) = (
                        qsa.out_proj.qs_ptr, qsa.out_proj.qh_ptr, qsa.out_proj.scale_ptr, self.d_inject.ptr, 2048i32, 128i32
                    );
                    if qsa.out_proj.dtype == 5 {
                        self.fn_q5_soa_hc_lds_v2_sq.launch((2048 / 8, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                            &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                            &mut kb128 as *mut _ as *mut c_void, &mut psq as *mut _ as *mut c_void,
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
            self.run_hc_mix_sq(layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true)?;
            let (mut wgi, mut wgish, mut peids, mut pew) = (layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr, self.d_exp_ids.ptr, self.d_exp_w.ptr);
            let (mut prlog, mut pwgcnt) = (self.d_router_logits.ptr, self.d_router_wg_cnt.ptr);
            if layer.ffn_gate_inp_dtype == 1 {
                // PATCH P4: Fused Router FP16 GEMV + Top-8 Softmax (-40 lanci kernel/tok)
                self.fn_router_fused_f16.launch((64, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
                    &mut pwgcnt as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                ])?;
            } else {
                self.fn_router_gemv.launch((32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
                ])?;
                self.fn_router_sel_w64.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                    &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                    &mut pew as *mut _ as *mut c_void,
                ])?;
            }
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
                // Manteniamo _v1 su MoE Q5 perché _v2 perde 5-6 tok/s in T02B/T02C per mancata coalescenza qh/dm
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
                // PATCH T08.2: moe_down_sdot4_hc_q5_p256 (128 WG) scrive d_hc_part256 senza atomicAdd
                self.fn_moe_down_hc_q5_64_sq.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                    &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                    &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                    &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                    &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                    &mut psq as *mut _ as *mut c_void,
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

        if end_layer == self.layers.len() {
            self.run_hc_mix_sq(self.out_hc_norm.ptr, &self.out_hc_down, &self.out_hc_up, false)?;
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
        }
        Ok(())
    }


    /// Azzera lo stato isolato di un singolo slot senza alterare le altre partizioni attive.
    pub fn reset_slot(&mut self, slot_id: usize) -> mi50_hal::Result<()> {
        assert!(slot_id < self.n_slots, "slot_id {} >= n_slots {}", slot_id, self.n_slots);
        if slot_id == 0 {
            self.ple_conv_hist.zero(&self.stream)?;
            for s in &self.ssm_conv_states { s.zero(&self.stream)?; }
            for m in &self.ssm_m_states { m.zero(&self.stream)?; }
            for r in &self.qsa_idx_k_rings { r.zero(&self.stream)?; }
            self.prev1 = None;
            self.prev2 = None;
            self.rope_pos = 0;
            self.pos_tyx_history.fill([0; 3]);
        } else {
            let es = &mut self.extra_slots[slot_id - 1];
            es.ple_conv_hist.zero(&self.stream)?;
            for s in &es.ssm_conv_states { s.zero(&self.stream)?; }
            for m in &es.ssm_m_states { m.zero(&self.stream)?; }
            for r in &es.qsa_idx_k_rings { r.zero(&self.stream)?; }
            es.prev1 = None;
            es.prev2 = None;
            es.rope_pos = 0;
            es.pos_tyx_history.fill([0; 3]);
        }
        self.free_slot_pages(slot_id);
        self.sync_page_table()?;
        self.d_idx_hist256.zero(&self.stream)?;
        self.d_idx_cand_cnt.zero(&self.stream)?;
        self.d_cand_cnt.zero(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn reset_state(&mut self) -> mi50_hal::Result<()> {
        for s in 0..self.n_slots {
            self.reset_slot(s)?;
        }
        if self.n_slots == 1 {
            for k in &self.qsa_k_caches { k.zero(&self.stream)?; }
            for v in &self.qsa_v_caches { v.zero(&self.stream)?; }
            for p in &self.qsa_idx_pool_qs { p.zero(&self.stream)?; }
            for d in &self.qsa_idx_pool_d { d.zero(&self.stream)?; }
            self.stream.synchronize()?;
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token: i32, pos: i32) -> Result<i32, Box<dyn std::error::Error>> {
        self.forward_token_slot(0, token, pos)
    }

    /// Esegue uno step di decode singolo sullo slot specificato usando il grafo HIP dedicato.
    pub fn forward_token_slot(&mut self, slot_id: usize, token: i32, pos: i32) -> Result<i32, Box<dyn std::error::Error>> {
        assert!(slot_id < self.n_slots, "slot_id {} >= n_slots {}", slot_id, self.n_slots);
        assert!(pos >= 0 && (pos as usize) < self.slot_max_ctx, "pos {} out of bounds for slot_max_ctx {}", pos, self.slot_max_ctx);
        if pos == 0 {
            if slot_id == 0 { self.rope_pos = 0; } else { self.extra_slots[slot_id - 1].rope_pos = 0; }
        }
        // T11: assicura pagina fisica dedicata per scrivere il token alla posizione `pos`
        self.ensure_slot_pages_for_write(slot_id, pos as usize, 1)?;
        self.sync_page_table()?;
        // T08.1: copia soli 4 byte del token ID su GPU (zero dequantize CPU e zero H2D 8 KB)
        self.d_tok_id.copy_from_host(&[token], &self.stream)?;

        let (prev1, prev2, rp) = if slot_id == 0 {
            (self.prev1, self.prev2, self.rope_pos)
        } else {
            let es = &self.extra_slots[slot_id - 1];
            (es.prev1, es.prev2, es.rope_pos)
        };

        let blk0_tyx = if slot_id == 0 {
            self.prev2 = self.prev1;
            self.prev1 = Some(token);
            self.pos_tyx_history[pos as usize] = [rp, rp, rp];
            self.pos_tyx_history[(pos & !3) as usize]
        } else {
            let es = &mut self.extra_slots[slot_id - 1];
            es.prev2 = es.prev1;
            es.prev1 = Some(token);
            es.pos_tyx_history[pos as usize] = [rp, rp, rp];
            es.pos_tyx_history[(pos & !3) as usize]
        };

        let is_dense = pos < 2048;
        {
            let n_sel = if is_dense {
                pos + 1
            } else if ((pos + 1) & 3) == 0 {
                2048
            } else {
                2044 + ((pos + 1) & 3)
            };
            let n_split = if is_dense {
                ((n_sel + 63) / 64).clamp(1, 16)
            } else {
                ((n_sel + 63) / 64).clamp(1, 32)
            };
            let st_slice = self.h_state_pinned.as_slice_mut::<i32>(9);
            st_slice.copy_from_slice(&[pos, pos % 3, pos % 9, n_sel, n_split, rp, blk0_tyx[0], blk0_tyx[1], blk0_tyx[2]]);
            self.d_step_state.copy_from_host(st_slice, &self.stream)?;
        }

        // T13 (T08.1 overlap): lancia Layer 0 su GPU asincronamente mentre CPU esegue PLE lookup + H2D!
        if slot_id == 0 {
            if self.graph_layer0.is_none() {
                self.stream.synchronize()?;
                let exec0 = GraphExec::capture(&self.stream, || unsafe { self.encode_forward_graph_slot_range(0, is_dense, 0, 1) })?;
                self.graph_layer0 = Some(exec0);
            }
            self.graph_layer0.as_ref().unwrap().launch(&self.stream)?;
        } else {
            if self.extra_slots[slot_id - 1].graph_layer0.is_none() {
                self.stream.synchronize()?;
                let exec0 = GraphExec::capture(&self.stream, || unsafe { self.encode_forward_graph_slot_range(slot_id, is_dense, 0, 1) })?;
                self.extra_slots[slot_id - 1].graph_layer0 = Some(exec0);
            }
            self.extra_slots[slot_id - 1].graph_layer0.as_ref().unwrap().launch(&self.stream)?;
        }

        {
            let ple_slice = self.h_ple_pinned.as_slice_mut::<f32>(2048);
            self.ple.lookup_f32(token, prev1, prev2, ple_slice);
            self.d_ple_emb_2048.copy_from_host(ple_slice, &self.stream)?;
        }

        if slot_id == 0 {
            let need_cap = if is_dense { self.graph_exec_dense.is_none() } else { self.graph_exec.is_none() };
            if need_cap {
                self.stream.synchronize()?;
                let exec = GraphExec::capture(&self.stream, || unsafe { self.encode_forward_graph_slot_range(0, is_dense, 1, self.layers.len()) })?;
                if is_dense { self.graph_exec_dense = Some(exec); } else { self.graph_exec = Some(exec); }
            }
            let g = if is_dense { self.graph_exec_dense.as_ref() } else { self.graph_exec.as_ref() };
            g.unwrap().launch(&self.stream)?;
        } else {
            let need_cap = if is_dense {
                self.extra_slots[slot_id - 1].graph_exec_dense.is_none()
            } else {
                self.extra_slots[slot_id - 1].graph_exec.is_none()
            };
            if need_cap {
                self.stream.synchronize()?;
                let exec = GraphExec::capture(&self.stream, || unsafe { self.encode_forward_graph_slot_range(slot_id, is_dense, 1, self.layers.len()) })?;
                if is_dense {
                    self.extra_slots[slot_id - 1].graph_exec_dense = Some(exec);
                } else {
                    self.extra_slots[slot_id - 1].graph_exec = Some(exec);
                }
            }
            let g = if is_dense {
                self.extra_slots[slot_id - 1].graph_exec_dense.as_ref()
            } else {
                self.extra_slots[slot_id - 1].graph_exec.as_ref()
            };
            g.unwrap().launch(&self.stream)?;
        }
        self.stream.synchronize()?;
        if slot_id == 0 { self.rope_pos += 1; } else { self.extra_slots[slot_id - 1].rope_pos += 1; }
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
        crate::prefill::prefill_segments_slot_impl(self, 0, segments, start_pos)
    }

    pub fn prefill_segments_slot(
        &mut self,
        slot_id: usize,
        segments: &[crate::prefill::PromptSegment],
        start_pos: i32,
    ) -> Result<i32, Box<dyn std::error::Error>> {
        crate::prefill::prefill_segments_slot_impl(self, slot_id, segments, start_pos)
    }

    pub fn save_context_snapshot(&self, path: &Path, n_tokens: usize) -> Result<(), Box<dyn std::error::Error>> {
        crate::prefill::save_context_snapshot_impl(self, path, n_tokens)
    }

    pub fn load_context_snapshot(&mut self, path: &Path) -> Result<usize, Box<dyn std::error::Error>> {
        crate::prefill::load_context_snapshot_impl(self, path)
    }

    pub fn save_snapshot_mem(&self, n_tokens: usize) -> Result<crate::prefill::ContextSnapshotMem, Box<dyn std::error::Error>> {
        crate::prefill::save_snapshot_mem_slot_impl(self, 0, n_tokens)
    }

    pub fn save_snapshot_mem_slot(&self, slot_id: usize, n_tokens: usize) -> Result<crate::prefill::ContextSnapshotMem, Box<dyn std::error::Error>> {
        crate::prefill::save_snapshot_mem_slot_impl(self, slot_id, n_tokens)
    }

    pub fn load_snapshot_mem(&mut self, snap: &crate::prefill::ContextSnapshotMem) -> Result<usize, Box<dyn std::error::Error>> {
        crate::prefill::load_snapshot_mem_slot_impl(self, 0, snap)
    }

    pub fn load_snapshot_mem_slot(&mut self, slot_id: usize, snap: &crate::prefill::ContextSnapshotMem) -> Result<usize, Box<dyn std::error::Error>> {
        crate::prefill::load_snapshot_mem_slot_impl(self, slot_id, snap)
    }

    pub fn prefill_tokens_slot(&mut self, slot_id: usize, tokens: &[i32], start_pos: i32) -> Result<i32, Box<dyn std::error::Error>> {
        let segs = [crate::prefill::PromptSegment::Tokens(tokens)];
        crate::prefill::prefill_segments_slot_impl(self, slot_id, &segs, start_pos)
    }

    /// Clona un prefisso già elaborato su GPU da `src_slot` a `dst_slot` via D2D async.
    pub fn clone_slot_prefix_d2d(&mut self, src_slot: usize, dst_slot: usize, n_tokens: usize) -> Result<(), Box<dyn std::error::Error>> {
        crate::prefill::clone_slot_prefix_d2d_impl(self, src_slot, dst_slot, n_tokens)
    }
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSampleStatus {
    Greedy(i32),
    Candidates(usize),
    NonFinite,
    Overflow,
}

impl<'a> Qwen4Engine<'a> {
    /// T03: Applica penalità/ban su GPU ed estrae i soli candidati sopra soglia in pinned host RAM
    /// per evitare il copy_to_host sincrono di 993 KB per token su qwen4-server.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemv_tb_mb(
        &self,
        w: &TensorBuf,
        x_f32: *mut c_void,
        x_qs: *mut c_void,
        x_ds: *mut c_void,
        y: *mut c_void,
        rows: i32,
        k: i32,
        batch_size: i32,
    ) -> mi50_hal::Result<()> {
        let mut r = rows;
        let mut k_arg = k;
        let mut kb = k / 32;
        let mut b_arg = batch_size;
        let mut px_f32 = x_f32;
        let mut px_qs = x_qs;
        let mut px_ds = x_ds;
        let mut py = y;
        if w.dtype == 1 {
            let mut pw = w.buf.ptr;
            let gx = ((rows + 3) / 4) as u32;
            self.fn_mb_f16_gemv.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pw as *mut _ as *mut c_void,
                &mut px_f32 as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut k_arg as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
            ])
        } else if w.dtype == 5 {
            let (mut pqs_w, mut pqh_w, mut pdm_w) = (w.qs_ptr, w.qh_ptr, w.scale_ptr);
            // Fast path K=2048 con 4 righe/wave (16 righe/WG) solo per matrici grandi (rows >= 2048);
            // per proiezioni piccole (64/128/512) lasciamo 4 righe/WG per saturare le 60 CU.
            if kb == 64 && rows >= 2048 {
                let gx16 = ((rows + 15) / 16) as u32;
                self.fn_mb_q5_k64_mr4.launch((gx16, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void,
                    &mut pqh_w as *mut _ as *mut c_void,
                    &mut pdm_w as *mut _ as *mut c_void,
                    &mut px_qs as *mut _ as *mut c_void,
                    &mut px_ds as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut b_arg as *mut _ as *mut c_void,
                ])
            } else {
                let gx = ((rows + 3) / 4) as u32;
                self.fn_mb_q5_gemv.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pqs_w as *mut _ as *mut c_void,
                    &mut pqh_w as *mut _ as *mut c_void,
                    &mut pdm_w as *mut _ as *mut c_void,
                    &mut px_qs as *mut _ as *mut c_void,
                    &mut px_ds as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut kb as *mut _ as *mut c_void,
                    &mut b_arg as *mut _ as *mut c_void,
                ])
            }
        } else if w.dtype == 8 {
            let (mut pqs_w, mut pd_w) = (w.qs_ptr, w.scale_ptr);
            let gx = ((rows + 31) / 32) as u32;
            self.fn_mb_q8_gemv.launch((gx, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pqs_w as *mut _ as *mut c_void,
                &mut pd_w as *mut _ as *mut c_void,
                &mut px_qs as *mut _ as *mut c_void,
                &mut px_ds as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut kb as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
            ])
        } else {
            let kb_us = kb as usize;
            let k_us = k as usize;
            let r_us = rows as usize;
            for bi in 0..(batch_size as usize) {
                self.gemv_tb(
                    w,
                    px_f32.add(bi * k_us * 4),
                    px_qs.add(bi * kb_us * 32),
                    px_ds.add(bi * kb_us * 4),
                    py.add(bi * r_us * 4),
                    rows,
                    k,
                )?;
            }
            Ok(())
        }
    }

    unsafe fn run_hc_mix_mb(
        &self,
        wn_ptr: *mut c_void,
        wdi: &TensorBuf,
        wup: &TensorBuf,
        has_inject: bool,
        batch_size: i32,
    ) -> mi50_hal::Result<()> {
        let b_u32 = batch_size as u32;
        let (mut pr, mut wn, mut phc, mut pxn, mut pxqs, mut pxds) = (
            self.mb_res_hc.ptr, wn_ptr, self.mb_hc_part.ptr, self.mb_xn_8192.ptr, self.mb_xn_qs.ptr, self.mb_xn_ds.ptr
        );
        self.fn_mb_hc_norm.launch((64, b_u32, 1), (128, 1, 1), 0, &self.stream, &mut [
            &mut pr as *mut _ as *mut c_void,
            &mut wn as *mut _ as *mut c_void,
            &mut phc as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void,
            &mut pxqs as *mut _ as *mut c_void,
            &mut pxds as *mut _ as *mut c_void,
        ])?;

        let rows_di: i32 = if has_inject { 260 } else { 256 };
        let praw = self.mb_raw_260.ptr;
        self.gemv_tb_mb(wdi, pxn, pxqs, pxds, praw, rows_di, 8192, batch_size)?;

        let mut pinj: *mut c_void = if has_inject { self.mb_inject.ptr } else { std::ptr::null_mut() };
        let (mut wup_qs, mut wup_qh, mut wup_d) = (wup.qs_ptr, wup.qh_ptr, wup.scale_ptr);
        let (mut praw_arg, mut pc, mut pqs, mut pds) = (praw, self.mb_cur_f32.ptr, self.mb_q8_qs.ptr, self.mb_q8_ds.ptr);
        let mut stride_arg = rows_di;
        let mut b_arg = batch_size;
        if wup.dtype == 5 {
            self.fn_mb_hc_silu_up_mix_q5.launch((64, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wup_qs as *mut _ as *mut c_void,
                &mut wup_qh as *mut _ as *mut c_void,
                &mut wup_d as *mut _ as *mut c_void,
                &mut praw_arg as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pqs as *mut _ as *mut c_void,
                &mut pds as *mut _ as *mut c_void,
                &mut stride_arg as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
            ])?;
        } else {
            for bi in 0..(batch_size as usize) {
                let mut r_bi = praw.add(bi * (rows_di as usize) * 4);
                let mut inj_bi: *mut c_void = if has_inject { self.mb_inject.ptr.add(bi * 16) } else { std::ptr::null_mut() };
                let mut xn_bi = pxn.add(bi * 8192 * 4);
                let mut c_bi = pc.add(bi * 2048 * 4);
                let mut qs_bi = pqs.add(bi * 64 * 32);
                let mut ds_bi = pds.add(bi * 64 * 4);
                self.fn_hc_silu_up_mix.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                    &mut wup_qs as *mut _ as *mut c_void, &mut wup_d as *mut _ as *mut c_void,
                    &mut r_bi as *mut _ as *mut c_void, &mut inj_bi as *mut _ as *mut c_void,
                    &mut xn_bi as *mut _ as *mut c_void, &mut c_bi as *mut _ as *mut c_void,
                    &mut qs_bi as *mut _ as *mut c_void, &mut ds_bi as *mut _ as *mut c_void,
                ])?;
            }
        }
        Ok(())
    }

    /// T06: Esegue uno step di decode weight-shared su B slot concorrenti (`steps = [(slot_id, token, pos)]`).
    /// Se `steps.len() == 1` usa il fast-path HIP Graph single-slot (`forward_token_slot`).
    pub fn forward_decode_batch(&mut self, steps: &[(usize, i32, i32)]) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        if steps.is_empty() {
            return Ok(Vec::new());
        }
        if steps.len() == 1 {
            let (s, tok, pos) = steps[0];
            return Ok(vec![self.forward_token_slot(s, tok, pos)?]);
        }
        let b_len = steps.len();
        assert!(b_len <= self.n_slots && b_len <= 8, "batch {} > n_slots {}", b_len, self.n_slots);

        let all_dense = steps.iter().all(|&(_, _, pos)| pos < 2048);
        for &(slot_id, _, pos) in steps {
            assert!(slot_id < self.n_slots && pos >= 0 && (pos as usize) < self.slot_max_ctx);
            self.ensure_slot_pages_for_write(slot_id, pos as usize, 1)?;
        }
        self.sync_page_table()?;
        {
            let tok_ids_all = self.h_mb_tok_ids_pinned.as_slice_mut::<i32>(b_len);
            let ple_all = self.h_mb_ple_pinned.as_slice_mut::<f32>(b_len * 2048);
            let sids_all = self.h_mb_slot_ids_pinned.as_slice_mut::<i32>(b_len);
            let st_all = self.h_mb_states_pinned.as_slice_mut::<i32>(b_len * 9);

            let ple_queries: Vec<(i32, Option<i32>, Option<i32>)> = steps.iter().enumerate().map(|(bi, &(slot_id, token, pos))| {
                if pos == 0 {
                    if slot_id == 0 { self.rope_pos = 0; } else { self.extra_slots[slot_id - 1].rope_pos = 0; }
                }
                tok_ids_all[bi] = token;
                let (p1, p2, rp) = if slot_id == 0 {
                    (self.prev1, self.prev2, self.rope_pos)
                } else {
                    let es = &self.extra_slots[slot_id - 1];
                    (es.prev1, es.prev2, es.rope_pos)
                };
                let blk0 = if slot_id == 0 {
                    self.prev2 = self.prev1;
                    self.prev1 = Some(token);
                    self.pos_tyx_history[pos as usize] = [rp, rp, rp];
                    self.pos_tyx_history[(pos & !3) as usize]
                } else {
                    let es = &mut self.extra_slots[slot_id - 1];
                    es.prev2 = es.prev1;
                    es.prev1 = Some(token);
                    es.pos_tyx_history[pos as usize] = [rp, rp, rp];
                    es.pos_tyx_history[(pos & !3) as usize]
                };
                let n_sel = if pos < 2048 {
                    pos + 1
                } else if ((pos + 1) & 3) == 0 {
                    2048
                } else {
                    2044 + ((pos + 1) & 3)
                };
                let n_split = if all_dense {
                    ((n_sel + 63) / 64).clamp(1, 16)
                } else {
                    ((n_sel + 63) / 64).clamp(1, 32)
                };
                sids_all[bi] = slot_id as i32;
                st_all[bi * 9..(bi + 1) * 9].copy_from_slice(&[
                    pos, pos % 3, pos % 9, n_sel, n_split, rp, blk0[0], blk0[1], blk0[2],
                ]);
                (token, p1, p2)
            }).collect();
            self.ple.lookup_batch_f32(&ple_queries, &mut ple_all[..b_len * 2048]);
            self.d_mb_tok_ids.copy_from_host(tok_ids_all, &self.stream)?;
            self.mb_ple_emb_2048.copy_from_host(ple_all, &self.stream)?;
            self.mb_slot_ids.copy_from_host(sids_all, &self.stream)?;
            self.mb_step_states.copy_from_host(st_all, &self.stream)?;
        }

        let need_cap = if all_dense {
            self.mb_graphs_dense[b_len].is_none()
        } else {
            self.mb_graphs[b_len].is_none()
        };
        if need_cap {
            self.stream.synchronize()?;
            let exec = GraphExec::capture(&self.stream, || unsafe { self.encode_decode_batch_graph(b_len, all_dense) })?;
            if all_dense {
                self.mb_graphs_dense[b_len] = Some(exec);
            } else {
                self.mb_graphs[b_len] = Some(exec);
            }
        }
        let g = if all_dense {
            self.mb_graphs_dense[b_len].as_ref()
        } else {
            self.mb_graphs[b_len].as_ref()
        };
        g.unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;
        for &(slot_id, _, _) in steps {
            if slot_id == 0 { self.rope_pos += 1; } else { self.extra_slots[slot_id - 1].rope_pos += 1; }
        }
        let out_slice = self.h_mb_sample_out_pinned.as_slice_mut::<i32>(b_len);
        Ok(out_slice.to_vec())
    }

    pub fn ensure_pld_buffers(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.pld_ple_hist_snaps.is_some() {
            return Ok(());
        }
        self.pld_ple_hist_snaps = Some(DeviceBuffer::alloc(3 * 9 * 8192 * 4)?);
        let n_ssm = self.ssm_m_states.len();
        self.pld_ssm_m_snaps.reserve(n_ssm);
        self.pld_ssm_conv_snaps.reserve(n_ssm);
        for _ in 0..n_ssm {
            self.pld_ssm_m_snaps.push(DeviceBuffer::alloc(3 * 32 * 128 * 128 * 2)?);
            self.pld_ssm_conv_snaps.push(DeviceBuffer::alloc(3 * 3 * 8192 * 4)?);
        }
        let n_qsa = self.qsa_idx_k_rings.len();
        self.pld_k_ring_backups.reserve(n_qsa);
        for _ in 0..n_qsa {
            self.pld_k_ring_backups.push(DeviceBuffer::alloc(4 * 128 * 4)?);
        }
        Ok(())
    }

    /// T12.3: Verifica speculativa causale lossless B=4 (`tokens[0]` + 3 draft) su un singolo slot.
    pub fn forward_verify_pld4_slot(
        &mut self,
        slot_id: usize,
        tokens: [i32; 4],
        pos: i32,
    ) -> Result<([i32; 4], Option<i32>, Option<i32>, i32), Box<dyn std::error::Error>> {
        assert!(slot_id < self.n_slots && pos >= 0 && ((pos + 3) as usize) < self.slot_max_ctx);
        let dense = (pos + 3) < 2048;
        assert!(dense || pos >= 2048, "PLD cannot straddle 2048 dense/sparse boundary");

        self.ensure_pld_buffers()?;
        self.ensure_slot_pages_for_write(slot_id, pos as usize, 4)?;
        self.sync_page_table()?;

        let (pre_p1, pre_p2, pre_rp) = if slot_id == 0 {
            (self.prev1, self.prev2, self.rope_pos)
        } else {
            let es = &self.extra_slots[slot_id - 1];
            (es.prev1, es.prev2, es.rope_pos)
        };

        if (pos & 3) != 0 {
            let n_qsa = self.qsa_idx_k_rings.len();
            for q in 0..n_qsa {
                let src = if slot_id == 0 {
                    &self.qsa_idx_k_rings[q]
                } else {
                    &self.extra_slots[slot_id - 1].qsa_idx_k_rings[q]
                };
                self.pld_k_ring_backups[q].copy_from_device_async(src, src.size, &self.stream)?;
            }
        }

        {
            let tok_ids_all = self.h_mb_tok_ids_pinned.as_slice_mut::<i32>(4);
            let ple_all = self.h_mb_ple_pinned.as_slice_mut::<f32>(4 * 2048);
            let sids_all = self.h_mb_slot_ids_pinned.as_slice_mut::<i32>(4);
            let st_all = self.h_mb_states_pinned.as_slice_mut::<i32>(4 * 9);

            let ple_queries: Vec<(i32, Option<i32>, Option<i32>)> = (0..4).map(|bi| {
                let p = pos + bi as i32;
                let rp = pre_rp + bi as i32;
                let tok = tokens[bi];
                tok_ids_all[bi] = tok;
                let (p1, p2) = match bi {
                    0 => (pre_p1, pre_p2),
                    1 => (Some(tokens[0]), pre_p1),
                    2 => (Some(tokens[1]), Some(tokens[0])),
                    _ => (Some(tokens[2]), Some(tokens[1])),
                };
                let blk0 = if slot_id == 0 {
                    self.pos_tyx_history[p as usize] = [rp, rp, rp];
                    self.pos_tyx_history[(p & !3) as usize]
                } else {
                    let es = &mut self.extra_slots[slot_id - 1];
                    es.pos_tyx_history[p as usize] = [rp, rp, rp];
                    es.pos_tyx_history[(p & !3) as usize]
                };
                let n_sel = if p < 2048 {
                    p + 1
                } else if ((p + 1) & 3) == 0 {
                    2048
                } else {
                    2044 + ((p + 1) & 3)
                };
                let n_split = if dense {
                    ((n_sel + 63) / 64).clamp(1, 16)
                } else {
                    ((n_sel + 63) / 64).clamp(1, 32)
                };
                sids_all[bi] = slot_id as i32;
                st_all[bi * 9..(bi + 1) * 9].copy_from_slice(&[
                    p, p % 3, p % 9, n_sel, n_split, rp, blk0[0], blk0[1], blk0[2],
                ]);
                (tok, p1, p2)
            }).collect();

            self.ple.lookup_batch_f32(&ple_queries, &mut ple_all[..4 * 2048]);
            self.d_mb_tok_ids.copy_from_host(tok_ids_all, &self.stream)?;
            self.mb_ple_emb_2048.copy_from_host(ple_all, &self.stream)?;
            self.mb_slot_ids.copy_from_host(sids_all, &self.stream)?;
            self.mb_step_states.copy_from_host(st_all, &self.stream)?;
        }

        let need_cap = if dense {
            self.pld_graph_dense.is_none()
        } else {
            self.pld_graph.is_none()
        };
        if need_cap {
            self.stream.synchronize()?;
            let exec = GraphExec::capture(&self.stream, || unsafe { self.encode_decode_batch_graph_ex(4, dense, true) })?;
            if dense {
                self.pld_graph_dense = Some(exec);
            } else {
                self.pld_graph = Some(exec);
            }
        }
        let g = if dense {
            self.pld_graph_dense.as_ref()
        } else {
            self.pld_graph.as_ref()
        };
        g.unwrap().launch(&self.stream)?;
        self.stream.synchronize()?;

        if slot_id == 0 {
            self.rope_pos = pre_rp + 4;
            self.prev1 = Some(tokens[3]);
            self.prev2 = Some(tokens[2]);
        } else {
            let es = &mut self.extra_slots[slot_id - 1];
            es.rope_pos = pre_rp + 4;
            es.prev1 = Some(tokens[3]);
            es.prev2 = Some(tokens[2]);
        }

        let out_slice = self.h_mb_sample_out_pinned.as_slice_mut::<i32>(4);
        Ok(([out_slice[0], out_slice[1], out_slice[2], out_slice[3]], pre_p1, pre_p2, pre_rp))
    }

    /// T12.3: Ripristina lo stato GPU allo step `accepted` (1..=4) dopo verifica PLD.
    pub fn rollback_pld4_slot(
        &mut self,
        slot_id: usize,
        accepted: usize,
        tokens: [i32; 4],
        pre_pos: i32,
        pre_p1: Option<i32>,
        pre_p2: Option<i32>,
        pre_rp: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert!((1..=4).contains(&accepted));
        let (new_p1, new_p2) = match accepted {
            1 => (Some(tokens[0]), pre_p1),
            2 => (Some(tokens[1]), Some(tokens[0])),
            3 => (Some(tokens[2]), Some(tokens[1])),
            _ => (Some(tokens[3]), Some(tokens[2])),
        };
        if slot_id == 0 {
            self.rope_pos = pre_rp + accepted as i32;
            self.prev1 = new_p1;
            self.prev2 = new_p2;
        } else {
            let es = &mut self.extra_slots[slot_id - 1];
            es.rope_pos = pre_rp + accepted as i32;
            es.prev1 = new_p1;
            es.prev2 = new_p2;
        }
        if accepted == 4 {
            return Ok(());
        }

        let snap_idx = accepted - 1;
        unsafe {
            let ple_snaps = self.pld_ple_hist_snaps.as_ref().unwrap();
            let ple_bytes = 9 * 8192 * 4;
            let src_ple = DeviceBuffer { ptr: ple_snaps.ptr.add(snap_idx * ple_bytes), size: ple_bytes };
            let dst_ple = if slot_id == 0 { &self.ple_conv_hist } else { &self.extra_slots[slot_id - 1].ple_conv_hist };
            dst_ple.copy_from_device_async(&src_ple, ple_bytes, &self.stream)?;
            std::mem::forget(src_ple);

            let m_bytes = 32 * 128 * 128 * 2;
            let c_bytes = 3 * 8192 * 4;
            for i in 0..self.ssm_m_states.len() {
                let src_m = DeviceBuffer { ptr: self.pld_ssm_m_snaps[i].ptr.add(snap_idx * m_bytes), size: m_bytes };
                let dst_m = if slot_id == 0 { &self.ssm_m_states[i] } else { &self.extra_slots[slot_id - 1].ssm_m_states[i] };
                dst_m.copy_from_device_async(&src_m, m_bytes, &self.stream)?;
                std::mem::forget(src_m);

                let src_c = DeviceBuffer { ptr: self.pld_ssm_conv_snaps[i].ptr.add(snap_idx * c_bytes), size: c_bytes };
                let dst_c = if slot_id == 0 { &self.ssm_conv_states[i] } else { &self.extra_slots[slot_id - 1].ssm_conv_states[i] };
                dst_c.copy_from_device_async(&src_c, c_bytes, &self.stream)?;
                std::mem::forget(src_c);
            }
        }

        let rem = (pre_pos & 3) as usize;
        if rem != 0 {
            let bytes = rem * 128 * 4;
            for q in 0..self.qsa_idx_k_rings.len() {
                let dst = if slot_id == 0 {
                    &self.qsa_idx_k_rings[q]
                } else {
                    &self.extra_slots[slot_id - 1].qsa_idx_k_rings[q]
                };
                dst.copy_from_device_async(&self.pld_k_ring_backups[q], bytes, &self.stream)?;
            }
        }
        Ok(())
    }

    /// Codifica il grafo HIP completo per il decode weight-shared batched di `b_len` slot concorrenti.
    /// Se `seq_mode == true` (`b_len == 4`), esegue 4 token causali sequenziali sullo stesso `slot_id` (T12.3 PLD).
    unsafe fn encode_decode_batch_graph(&self, b_len: usize, dense: bool) -> mi50_hal::Result<()> {
        self.encode_decode_batch_graph_ex(b_len, dense, false)
    }

    unsafe fn encode_decode_batch_graph_ex(&self, b_len: usize, dense: bool, seq_mode: bool) -> mi50_hal::Result<()> {
        let b_i32 = b_len as i32;
        let b_u32 = b_len as u32;
        let mut slot_max_blocks_i32 = (self.max_pages * 64).max(1) as i32;
        let mut ppt = self.d_page_table.ptr;
        let mut max_pages_i32 = self.max_pages as i32;
        let mut phc_part = self.mb_hc_part.ptr;

        let (mut p_tokq8, mut p_tokids, mut pr) = (self.d_tok_embd_q8.ptr, self.d_mb_tok_ids.ptr, self.mb_res_hc.ptr);
        self.fn_mb_embed_init.launch((1, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
            &mut p_tokq8 as *mut _ as *mut c_void,
            &mut p_tokids as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void,
            &mut phc_part as *mut _ as *mut c_void,
        ])?;
        let (mut p_hptrs, mut p_sids, mut p_sts) = (
            self.d_ple_hist_ptrs.ptr, self.mb_slot_ids.ptr, self.mb_step_states.ptr
        );

        let mut ssm_idx = 0usize;
        let mut qsa_idx = 0usize;
        for (il, layer) in self.layers.iter().enumerate() {
            if il == 1 {
                // Quantizziamo `mb_ple_emb_2048` in `mb_q8_qs/ds` prima delle GEMV Q5/Q8 di PLE Layer 1 (fix puntatori NULL)
                let (mut pple, mut pk, mut pv) = (self.mb_ple_emb_2048.ptr, self.mb_ple_key_8192.ptr, self.mb_ple_val_2048.ptr);
                let (mut pqs_ple, mut pds_ple, mut nb_ple) = (self.mb_q8_qs.ptr, self.mb_q8_ds.ptr, b_i32 * 64);
                self.fn_quant_lin.launch((b_u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut pple as *mut _ as *mut c_void, &mut pqs_ple as *mut _ as *mut c_void,
                    &mut pds_ple as *mut _ as *mut c_void, &mut nb_ple as *mut _ as *mut c_void,
                ])?;
                self.gemv_tb_mb(&self.ple_w.key, pple, pqs_ple, pds_ple, pk, 8192, 2048, b_i32)?;
                self.gemv_tb_mb(&self.ple_w.value, pple, pqs_ple, pds_ple, pv, 2048, 2048, b_i32)?;
                let (mut nkw, mut nqw, mut ncw, mut c1w) = (
                    self.ple_w.norm_key.ptr, self.ple_w.norm_query.ptr, self.ple_w.norm_conv.ptr, self.ple_w.conv1d.ptr
                );
                if seq_mode {
                    let mut p_pld_ple_snaps = self.pld_ple_hist_snaps.as_ref().unwrap().ptr;
                    self.fn_pld_ple_inject.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                        &mut nkw as *mut _ as *mut c_void, &mut nqw as *mut _ as *mut c_void,
                        &mut ncw as *mut _ as *mut c_void, &mut c1w as *mut _ as *mut c_void,
                        &mut p_hptrs as *mut _ as *mut c_void, &mut p_sids as *mut _ as *mut c_void,
                        &mut p_sts as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        &mut phc_part as *mut _ as *mut c_void, &mut p_pld_ple_snaps as *mut _ as *mut c_void,
                    ])?;
                } else {
                    self.fn_mb_ple_inject.launch((1, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                        &mut nkw as *mut _ as *mut c_void, &mut nqw as *mut _ as *mut c_void,
                        &mut ncw as *mut _ as *mut c_void, &mut c1w as *mut _ as *mut c_void,
                        &mut p_hptrs as *mut _ as *mut c_void, &mut p_sids as *mut _ as *mut c_void,
                        &mut p_sts as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        &mut phc_part as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.run_hc_mix_mb(layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true, b_i32)?;
            let (pc, pqs, pds) = (self.mb_cur_f32.ptr, self.mb_q8_qs.ptr, self.mb_q8_ds.ptr);

            match &layer.attn {
                AttnBlock::Ssm(ssm) => {
                    let (mut pqkv, mut pba) = (self.mb_qkv_12288.ptr, self.mb_ba_64.ptr);
                    self.gemv_tb_mb(&ssm.qkv_gate, pc, pqs, pds, pqkv, 12288, 2048, b_i32)?;
                    self.gemv_tb_mb(&ssm.beta_alpha, pc, pqs, pds, pba, 64, 2048, b_i32)?;
                    let (mut cw, mut dt, mut sa) = (ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr);
                    let mut ch_ptrs = self.d_ssm_conv_ptrs.ptr.add(ssm_idx * self.n_slots * std::mem::size_of::<usize>());
                    let mut sn = ssm.ssm_norm.ptr;
                    let mut m_ptrs = self.d_ssm_m_ptrs.ptr.add(ssm_idx * self.n_slots * std::mem::size_of::<usize>());
                    let (mut psqs, mut psds) = (self.mb_ssm_qs.ptr, self.mb_ssm_ds.ptr);
                    if seq_mode {
                        let mut p_sn_m = self.pld_ssm_m_snaps[ssm_idx].ptr;
                        let mut p_sn_c = self.pld_ssm_conv_snaps[ssm_idx].ptr;
                        self.fn_pld_gdn_step_q8.launch((32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut sa as *mut _ as *mut c_void, &mut ch_ptrs as *mut _ as *mut c_void,
                            &mut sn as *mut _ as *mut c_void, &mut m_ptrs as *mut _ as *mut c_void,
                            &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            &mut p_sn_m as *mut _ as *mut c_void, &mut p_sn_c as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        // T09: kernel fuso gdn_conv_and_state_step_q8_mb (-30 kernel/step)
                        self.fn_mb_gdn_step_q8.launch((32, b_u32, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut sa as *mut _ as *mut c_void, &mut ch_ptrs as *mut _ as *mut c_void,
                            &mut sn as *mut _ as *mut c_void, &mut m_ptrs as *mut _ as *mut c_void,
                            &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                        ])?;
                    }
                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128, mut ba) = (
                        ssm.ssm_out.qs_ptr, ssm.ssm_out.qh_ptr, ssm.ssm_out.scale_ptr, self.mb_inject.ptr, 2048i32, 128i32, b_i32
                    );
                    self.fn_mb_q5_hc_out.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                        &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                        &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                        &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                        &mut kb128 as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                        &mut phc_part as *mut _ as *mut c_void,
                    ])?;
                    ssm_idx += 1;
                }
                AttnBlock::Qsa(qsa) => {
                    let has_fused_qkv = qsa.qkv_proj.is_some();
                    if let Some(qkv) = &qsa.qkv_proj {
                        self.gemv_tb_mb(qkv, pc, pqs, pds, self.mb_qkv_qsa_9216.ptr, 9216, 2048, b_i32)?;
                    } else {
                        self.gemv_tb_mb(qsa.q_proj.as_ref().unwrap(), pc, pqs, pds, self.mb_q_full_8192.ptr, 8192, 2048, b_i32)?;
                        self.gemv_tb_mb(qsa.k_proj.as_ref().unwrap(), pc, pqs, pds, self.mb_k_raw_512.ptr, 512, 2048, b_i32)?;
                        self.gemv_tb_mb(qsa.v_proj.as_ref().unwrap(), pc, pqs, pds, self.mb_v_raw_512.ptr, 512, 2048, b_i32)?;
                    }
                    self.gemv_tb_mb(&qsa.idx_k_proj, pc, pqs, pds, self.mb_idx_k_128.ptr, 128, 2048, b_i32)?;
                    if !dense {
                        self.gemv_tb_mb(&qsa.idx_q_proj, pc, pqs, pds, self.mb_idx_q_512.ptr, 512, 2048, b_i32)?;
                    }

                    // 100% GPU-batched QSA senza loop su host: M-RoPE + Dual-Graph Dense(<2048) o Sparse Top-2048
                    let mut use_fused_i32 = if has_fused_qkv { 1i32 } else { 0i32 };
                    let mut pq_or_qkv = if has_fused_qkv { self.mb_qkv_qsa_9216.ptr } else { self.mb_q_full_8192.ptr };
                    let (mut pkr_b, mut pvr_b) = (self.mb_k_raw_512.ptr, self.mb_v_raw_512.ptr);
                    let (mut qnw, mut knw, mut iqnw, mut iknw) = (
                        qsa.q_norm.ptr, qsa.k_norm.ptr, qsa.idx_q_norm.ptr, qsa.idx_k_norm.ptr
                    );
                    let (mut pq_qsa, mut pg_qsa) = (self.mb_q_qsa.ptr, self.mb_gate_qsa.ptr);
                    let (mut pkc, mut pvc) = (self.qsa_k_caches[qsa_idx].ptr, self.qsa_v_caches[qsa_idx].ptr);
                    self.fn_mb_qsa_rope.launch((18, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut pq_or_qkv as *mut _ as *mut c_void, &mut pkr_b as *mut _ as *mut c_void,
                        &mut pvr_b as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                        &mut knw as *mut _ as *mut c_void, &mut p_sids as *mut _ as *mut c_void,
                        &mut p_sts as *mut _ as *mut c_void, &mut pq_qsa as *mut _ as *mut c_void,
                        &mut pg_qsa as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                        &mut pvc as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                        &mut max_pages_i32 as *mut _ as *mut c_void, &mut use_fused_i32 as *mut _ as *mut c_void,
                    ])?;

                    let mut pidx_k = self.mb_idx_k_128.ptr;
                    let mut pkring_ptrs = self.d_qsa_kring_ptrs.ptr.add(qsa_idx * self.n_slots * std::mem::size_of::<usize>());
                    let (mut ppool_qs, mut ppool_d) = (self.qsa_idx_pool_qs[qsa_idx].ptr, self.qsa_idx_pool_d[qsa_idx].ptr);
                    let (mut p_m, mut p_l, mut p_acc) = (self.mb_part_m.ptr, self.mb_part_l.ptr, self.mb_part_acc.ptr);
                    let (mut psqs, mut psds) = (self.mb_ssm_qs.ptr, self.mb_ssm_ds.ptr);

                    if dense {
                        if seq_mode {
                            self.fn_pld_qsa_idx_k_pool_only.launch((1, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                                &mut pidx_k as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                                &mut pkring_ptrs as *mut _ as *mut c_void, &mut ppool_qs as *mut _ as *mut c_void,
                                &mut ppool_d as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                                &mut max_pages_i32 as *mut _ as *mut c_void,
                            ])?;
                        } else {
                            self.fn_mb_qsa_idx_k_pool_only.launch((1, b_u32, 1), (128, 1, 1), 0, &self.stream, &mut [
                                &mut pidx_k as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                                &mut pkring_ptrs as *mut _ as *mut c_void, &mut ppool_qs as *mut _ as *mut c_void,
                                &mut ppool_d as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                                &mut max_pages_i32 as *mut _ as *mut c_void,
                            ])?;
                        }
                        self.fn_mb_qsa_attn_dense_1step.launch((16, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pq_qsa as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                            &mut pvc as *mut _ as *mut c_void, &mut pg_qsa as *mut _ as *mut c_void,
                            &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void, &mut max_pages_i32 as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        let (mut pidx_q, mut piqqs, mut piqds) = (self.mb_idx_q_512.ptr, self.mb_idx_q_qs.ptr, self.mb_idx_q_ds.ptr);
                        if seq_mode {
                            self.fn_pld_qsa_idx_prep.launch((5, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                                &mut pidx_q as *mut _ as *mut c_void, &mut pidx_k as *mut _ as *mut c_void,
                                &mut iqnw as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                                &mut pkring_ptrs as *mut _ as *mut c_void, &mut piqqs as *mut _ as *mut c_void,
                                &mut piqds as *mut _ as *mut c_void, &mut ppool_qs as *mut _ as *mut c_void,
                                &mut ppool_d as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                                &mut max_pages_i32 as *mut _ as *mut c_void,
                            ])?;
                        } else {
                            self.fn_mb_qsa_idx_prep.launch((5, b_u32, 1), (128, 1, 1), 0, &self.stream, &mut [
                                &mut pidx_q as *mut _ as *mut c_void, &mut pidx_k as *mut _ as *mut c_void,
                                &mut iqnw as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                                &mut pkring_ptrs as *mut _ as *mut c_void, &mut piqqs as *mut _ as *mut c_void,
                                &mut piqds as *mut _ as *mut c_void, &mut ppool_qs as *mut _ as *mut c_void,
                                &mut ppool_d as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                                &mut max_pages_i32 as *mut _ as *mut c_void,
                            ])?;
                        }

                        let (mut pscores, mut phist) = (self.mb_idx_scores.ptr, self.mb_idx_hist256.ptr);
                        let (mut pcandu, mut pcandb, mut pcandcnt, mut psel) = (
                            self.mb_idx_cand_u.ptr, self.mb_idx_cand_b.ptr, self.mb_idx_cand_cnt.ptr, self.mb_sel_idxs.ptr
                        );
                        self.fn_mb_qsa_idx_score.launch((120, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                            &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                            &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut pscores as *mut _ as *mut c_void, &mut phist as *mut _ as *mut c_void,
                            &mut slot_max_blocks_i32 as *mut _ as *mut c_void,
                            &mut ppt as *mut _ as *mut c_void, &mut max_pages_i32 as *mut _ as *mut c_void,
                        ])?;
                        self.fn_mb_qsa_idx_filter.launch((60, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut pscores as *mut _ as *mut c_void, &mut phist as *mut _ as *mut c_void,
                            &mut p_sts as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                            &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                            &mut slot_max_blocks_i32 as *mut _ as *mut c_void,
                        ])?;
                        self.fn_mb_qsa_idx_top.launch((1, b_u32, 1), (1024, 1, 1), 0, &self.stream, &mut [
                            &mut pscores as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                            &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                            &mut phist as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut psel as *mut _ as *mut c_void, &mut slot_max_blocks_i32 as *mut _ as *mut c_void,
                        ])?;

                        self.fn_mb_qsa_attn_split.launch((16, 32, b_u32), (64, 1, 1), 0, &self.stream, &mut [
                            &mut pq_qsa as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                            &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                            &mut p_sids as *mut _ as *mut c_void, &mut p_sts as *mut _ as *mut c_void,
                            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void,
                            &mut p_acc as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                            &mut max_pages_i32 as *mut _ as *mut c_void,
                        ])?;
                        self.fn_mb_qsa_attn_reduce_q8.launch((16, b_u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void,
                            &mut p_acc as *mut _ as *mut c_void, &mut pg_qsa as *mut _ as *mut c_void,
                            &mut p_sts as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                            &mut psds as *mut _ as *mut c_void,
                        ])?;
                    }

                    let (mut wqs, mut wqh, mut wdm, mut pinj, mut r2048, mut kb128, mut ba) = (
                        qsa.out_proj.qs_ptr, qsa.out_proj.qh_ptr, qsa.out_proj.scale_ptr,
                        self.mb_inject.ptr, 2048i32, 128i32, b_i32
                    );
                    self.fn_mb_q5_hc_out.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                        &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                        &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                        &mut pr as *mut _ as *mut c_void, &mut r2048 as *mut _ as *mut c_void,
                        &mut kb128 as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                        &mut phc_part as *mut _ as *mut c_void,
                    ])?;
                    qsa_idx += 1;
                }
            }

            self.run_hc_mix_mb(layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true, b_i32)?;
            let (mut wgi, mut wgish, mut pc_f, mut prlog) = (
                layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr, self.mb_cur_f32.ptr, self.mb_router_logits.ptr
            );
            let mut ba = b_i32;
            self.fn_mb_router_f16.launch((32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                &mut pc_f as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
                &mut ba as *mut _ as *mut c_void,
            ])?;
            let (mut peids, mut pew) = (self.mb_exp_ids.ptr, self.mb_exp_w.ptr);
            let (mut pueids, mut pucnts, mut puitems, mut punum) = (
                self.d_uniq_eids.ptr, self.d_uniq_cnts.ptr, self.d_uniq_items.ptr, self.d_uniq_num.ptr
            );
            // PATCH P4 Multi-Slot: Top-8 Softmax + Deduplicazione in 1 singolo lancio (-40 lanci/step)
            self.fn_mb_router_sel_unique.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut prlog as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                &mut pueids as *mut _ as *mut c_void, &mut pucnts as *mut _ as *mut c_void,
                &mut puitems as *mut _ as *mut c_void, &mut punum as *mut _ as *mut c_void,
            ])?;

            let (mut pqs_m, mut pds_m) = (self.mb_q8_qs.ptr, self.mb_q8_ds.ptr);
            let (mut pmid_qs, mut pmid_ds) = (self.mb_moe_mid_qs.ptr, self.mb_moe_mid_ds.ptr);
            let (mut wg_qs, mut wg_qh, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.qh_ptr, layer.ffn_gate_exps.scale_ptr);
            let (mut wu_qs, mut wu_qh, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.qh_ptr, layer.ffn_up_exps.scale_ptr);
            let (mut wd_qs, mut wd_qh, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.qh_ptr, layer.ffn_down_exps.scale_ptr);
            let (mut wgsh_qs, mut wgsh_qh, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.qh_ptr, layer.ffn_gate_shexp.scale_ptr);
            let (mut wush_qs, mut wush_qh, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.qh_ptr, layer.ffn_up_shexp.scale_ptr);
            let (mut wdsh_qs, mut wdsh_qh, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.qh_ptr, layer.ffn_down_shexp.scale_ptr);

            // grid.y = B*8 + 1: slot 0 = shared expert, slot 1..=B*8 = max esperti routati unici possibili
            self.fn_mb_moe_gu_q5.launch((16, b_u32 * 8 + 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wg_qs as *mut _ as *mut c_void, &mut wg_qh as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                &mut wu_qs as *mut _ as *mut c_void, &mut wu_qh as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                &mut pqs_m as *mut _ as *mut c_void, &mut pds_m as *mut _ as *mut c_void,
                &mut pueids as *mut _ as *mut c_void, &mut pucnts as *mut _ as *mut c_void,
                &mut puitems as *mut _ as *mut c_void, &mut punum as *mut _ as *mut c_void,
                &mut ba as *mut _ as *mut c_void,
                &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
            ])?;
            let mut pinj = self.mb_inject.ptr;
            self.fn_mb_moe_down_hc_q5.launch((128, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                &mut pew as *mut _ as *mut c_void,
                &mut pueids as *mut _ as *mut c_void, &mut pucnts as *mut _ as *mut c_void,
                &mut puitems as *mut _ as *mut c_void, &mut punum as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                &mut ba as *mut _ as *mut c_void, &mut phc_part as *mut _ as *mut c_void,
            ])?;
        }

        self.run_hc_mix_mb(self.out_hc_norm.ptr, &self.out_hc_down, &self.out_hc_up, false, b_i32)?;
        self.gemv_tb_mb(&self.out_weight, self.mb_cur_f32.ptr, self.mb_q8_qs.ptr, self.mb_q8_ds.ptr, self.mb_logits.ptr, 248320, 2048, b_i32)?;

        for bi in 0..b_len {
            let mut plog_bi = self.mb_logits.ptr.add(bi * 248320 * 4);
            let mut pav = self.d_argmax_val.ptr;
            let mut pai = self.d_argmax_idx.ptr;
            let mut pout_bi = self.h_mb_sample_out_pinned.ptr.add(bi * 4);
            self.fn_argmax_s1.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut plog_bi as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
            ])?;
            self.fn_argmax_s2.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pout_bi as *mut _ as *mut c_void,
            ])?;
        }
        Ok(())
    }

    pub fn sample_candidates_gpu(
        &mut self,
        pen_triples: &[[i32; 3]],
        ban_ids: &[i32],
        rep_pen: f32,
        pres_pen: f32,
        freq_pen: f32,
        think_close_id: i32,
        think_bias: f32,
        temp: f32,
        out_cands: &mut Vec<(i32, f32)>,
    ) -> mi50_hal::Result<GpuSampleStatus> {
        self.sample_candidates_gpu_at(None, pen_triples, ban_ids, rep_pen, pres_pen, freq_pen, think_close_id, think_bias, temp, out_cands)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_candidates_gpu_at(
        &mut self,
        batch_idx: Option<usize>,
        pen_triples: &[[i32; 3]],
        ban_ids: &[i32],
        rep_pen: f32,
        pres_pen: f32,
        freq_pen: f32,
        think_close_id: i32,
        think_bias: f32,
        temp: f32,
        out_cands: &mut Vec<(i32, f32)>,
    ) -> mi50_hal::Result<GpuSampleStatus> {
        if pen_triples.len() > 1024 || ban_ids.len() > 256 {
            return Ok(GpuSampleStatus::Overflow);
        }
        let n_pen = pen_triples.len() as i32;
        let n_ban = ban_ids.len() as i32;
        let need_penalties = n_pen > 0 || n_ban > 0 || think_bias > 0.0;

        if need_penalties {
            if n_pen > 0 {
                let dst = self.h_pen_pinned.as_slice_mut::<i32>(pen_triples.len() * 3);
                for (i, &[tok, cnt, in_rep]) in pen_triples.iter().enumerate() {
                    dst[i * 3] = tok;
                    dst[i * 3 + 1] = cnt;
                    dst[i * 3 + 2] = in_rep;
                }
                self.d_pen_triples.copy_from_host(dst, &self.stream)?;
            }
            if n_ban > 0 {
                let dst = self.h_ban_pinned.as_slice_mut::<i32>(ban_ids.len());
                dst.copy_from_slice(ban_ids);
                self.d_ban_ids.copy_from_host(dst, &self.stream)?;
            }
            let logits_ptr = match batch_idx {
                None => self.d_logits.ptr,
                Some(bi) => unsafe { self.mb_logits.ptr.add(bi * 248320 * 4) },
            };
            let (mut plog, mut ppen, mut pban) = (
                logits_ptr, self.d_pen_triples.ptr, self.d_ban_ids.ptr
            );
            let (mut np, mut nb, mut rp, mut pp, mut fp, mut tcid, mut tb) = (
                n_pen, n_ban, rep_pen, pres_pen, freq_pen, think_close_id, think_bias
            );
            unsafe {
                self.fn_apply_penalties.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut plog as *mut _ as *mut c_void,
                    &mut ppen as *mut _ as *mut c_void,
                    &mut np as *mut _ as *mut c_void,
                    &mut pban as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut fp as *mut _ as *mut c_void,
                    &mut tcid as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                ])?;
            }
        }

        let logits_ptr = match batch_idx {
            None => self.d_logits.ptr,
            Some(bi) => unsafe { self.mb_logits.ptr.add(bi * 248320 * 4) },
        };
        if temp <= 0.0 {
            if need_penalties {
                let (mut plog, mut pav, mut pai, mut pout) = (
                    logits_ptr, self.d_argmax_val.ptr, self.d_argmax_idx.ptr, self.d_sample_out.ptr
                );
                unsafe {
                    self.fn_argmax_s1.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut plog as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
                    ])?;
                    self.fn_argmax_s2.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                        &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
                    ])?;
                }
                self.stream.synchronize()?;
                return Ok(GpuSampleStatus::Greedy(self.d_sample_out.as_slice_mut::<i32>(1)[0]));
            }
            let tok = match batch_idx {
                None => self.d_sample_out.as_slice_mut::<i32>(1)[0],
                Some(bi) => self.h_mb_sample_out_pinned.as_slice_mut::<i32>(self.n_slots.max(bi + 1))[bi],
            };
            return Ok(GpuSampleStatus::Greedy(tok));
        }

        if need_penalties || batch_idx.is_some() {
            let (mut plog, mut pav, mut pai) = (
                logits_ptr, self.d_argmax_val.ptr, self.d_argmax_idx.ptr
            );
            unsafe {
                self.fn_argmax_s1.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                    &mut plog as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
                ])?;
            }
        }

        let (mut plog, mut pav, mut pcids, mut pcvals, mut pccnt, mut ppinned) = (
            logits_ptr, self.d_argmax_val.ptr,
            self.d_cand_ids.ptr, self.d_cand_vals.ptr, self.d_cand_cnt.ptr,
            self.h_cand_pinned.ptr
        );
        let mut t = temp;
        let mut max_cands = 4096i32;
        let mut max_inline = 1024i32;
        unsafe {
            self.fn_filter_cands.launch((60, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut plog as *mut _ as *mut c_void,
                &mut pav as *mut _ as *mut c_void,
                &mut t as *mut _ as *mut c_void,
                &mut pcids as *mut _ as *mut c_void,
                &mut pcvals as *mut _ as *mut c_void,
                &mut pccnt as *mut _ as *mut c_void,
                &mut max_cands as *mut _ as *mut c_void,
            ])?;
            self.fn_pack_cands.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                &mut pcids as *mut _ as *mut c_void,
                &mut pcvals as *mut _ as *mut c_void,
                &mut pccnt as *mut _ as *mut c_void,
                &mut ppinned as *mut _ as *mut c_void,
                &mut max_inline as *mut _ as *mut c_void,
            ])?;
        }
        self.stream.synchronize()?;

        let pinned = self.h_cand_pinned.as_slice_mut::<i32>(2 + 1024 * 2);
        let cnt = pinned[0];
        if cnt < 0 {
            return Ok(GpuSampleStatus::NonFinite);
        }
        if cnt > 1024 {
            return Ok(GpuSampleStatus::Overflow);
        }
        let n = cnt as usize;
        out_cands.clear();
        let inv_t = 1.0f32 / temp.max(1e-5);
        for i in 0..n {
            let id = pinned[2 + i * 2];
            let v = f32::from_bits(pinned[2 + i * 2 + 1] as u32);
            out_cands.push((id, v * inv_t));
        }
        Ok(GpuSampleStatus::Candidates(n))
    }
}
