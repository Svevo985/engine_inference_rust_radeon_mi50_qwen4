use mi50_hal::{DeviceBuffer, Function, Module, PinnedBuffer};
use qwen4_format::quants::dequantize_row;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::engine::{AttnBlock, Qwen4Engine, TensorBuf};

pub const PREFILL_MAX_CHUNK: usize = 1024;

pub enum PromptSegment<'a> {
    Tokens(&'a [i32]),
    /// Flattened visual tokens `[ny * nx * 2048]` paired with 2D grid dimensions `(nx, ny)`.
    Image { embeds: &'a [f32], nx: usize, ny: usize },
}

pub struct PrefillContext {
    pub fn_embed_init_batch: Function,
    pub fn_quant_batch: Function,
    pub fn_hc_norm_batch: Function,
    pub fn_hc_silu_up_mix_q4_batch: Function,
    pub fn_hc_prep_silu_q8_batch: Function,
    pub fn_hc_up_mix_q4_tiled64: Function,
    pub fn_hc_up_mix_q5_tiled64: Function,
    pub fn_hc_combine_batch: Function,
    pub fn_q4_gemm_tiled: Function,
    pub fn_q4_gemm_tiled64: Function,
    pub fn_q4_gemm_tiled_hc: Function,
    pub fn_q4_gemm_tiled64_hc: Function,
    pub fn_q5_gemm_tiled64: Function,
    pub fn_q5_gemm_tiled64x64: Function,
    pub fn_q5_gemm_tiled64_hc: Function,
    pub fn_q5_gemm_tiled64x64_hc: Function,
    pub fn_q8_gemm_tiled: Function,
    pub fn_f16_gemm_tiled: Function,
    pub fn_f16_gemm_tiled64_splitk: Function,
    pub fn_ple_inject_batch: Function,
    pub fn_gdn_conv_batch: Function,
    pub fn_gdn_conv_v2_batch: Function,
    pub fn_gdn_conv_hist_bg_batch: Function,
    pub fn_gdn_step_q8_batch: Function,
    pub fn_gdn_state_update_batch: Function,
    pub fn_gdn_state_update_v2_batch: Function,
    pub fn_gdn_out_norm_q8_batch: Function,
    pub fn_qsa_rope_batch: Function,
    pub fn_qsa_idx_q_batch: Function,
    pub fn_qsa_idx_k_pool_batch: Function,
    pub fn_qsa_rope_mrope_batch: Function,
    pub fn_qsa_idx_q_mrope_batch: Function,
    pub fn_qsa_idx_k_pool_mrope_batch: Function,
    pub fn_qsa_k_pool_complete_mrope_batch: Function,
    pub fn_qsa_k_ring_update_tail: Function,
    pub fn_qsa_idx_score_batch: Function,
    pub fn_qsa_idx_select_batch: Function,
    pub fn_qsa_idx_select_mask_batch: Function,
    pub fn_qsa_attn_split_batch: Function,
    pub fn_qsa_attn_gqa8_tile_batch: Function,
    pub fn_qsa_attn_gqa8_tile4_batch: Function,
    pub fn_qsa_attn_gqa8_1pass_batch: Function,
    pub fn_qsa_attn_gqa8_4tok_sparse_batch: Function,
    pub fn_qsa_attn_dense_2tok_batch: Function,
    pub fn_qsa_attn_dense_4tok_batch: Function,
    pub fn_qsa_attn_reduce_batch: Function,
    pub fn_qsa_attn_reduce4_batch: Function,
    pub fn_router_top8_batch: Function,
    pub fn_moe_groups: Function,
    pub fn_moe_gu_q4_batch: Function,
    pub fn_moe_down_q4_batch: Function,
    pub fn_shexp_gu_q4_batch: Function,
    pub fn_shexp_down_q4_batch: Function,
    pub fn_moe_down_accum_q4_batch: Function,
    pub fn_moe_gu_q5_batch: Function,
    pub fn_moe_gu_q5_batch_v2: Function,
    pub fn_moe_gu_q5_batch_v3: Function,
    pub fn_moe_gu_q5_tail8_batch: Function,
    pub fn_shexp_gu_q5_batch: Function,
    pub fn_shexp_down_q5_batch: Function,
    pub fn_moe_down_accum_q5_batch: Function,
    pub fn_moe_down_q5_zero_atomic_batch: Function,
    pub fn_hc_accum_to_res_batch: Function,
    pub fn_hc_accum_to_res_v2_batch: Function,

    pub h_emb_batch: PinnedBuffer,
    pub h_ple_batch: PinnedBuffer,
    pub h_pos_tyx: PinnedBuffer,
    pub h_pos_blk0_tyx: PinnedBuffer,
    pub b_pos_tyx: DeviceBuffer,
    pub b_pos_blk0_tyx: DeviceBuffer,
    pub b_emb: DeviceBuffer,
    pub b_ple_emb: DeviceBuffer,
    pub b_ple_key: DeviceBuffer,
    pub b_ple_val: DeviceBuffer,
    pub b_res_hc: DeviceBuffer,
    pub b_xn: DeviceBuffer,
    pub b_xn_qs: DeviceBuffer,
    pub b_xn_ds: DeviceBuffer,
    pub b_raw_260: DeviceBuffer,
    pub b_inject: DeviceBuffer,
    pub b_cur_f32: DeviceBuffer,
    pub b_q8_qs: DeviceBuffer,
    pub b_q8_ds: DeviceBuffer,
    pub b_qkv_12288: DeviceBuffer,
    pub b_ba_64: DeviceBuffer,
    pub b_q_ssm: DeviceBuffer,
    pub b_k_ssm: DeviceBuffer,
    pub b_v_ssm: DeviceBuffer,
    pub b_beta: DeviceBuffer,
    pub b_gate: DeviceBuffer,
    pub b_ssm_qs: DeviceBuffer,
    pub b_ssm_ds: DeviceBuffer,
    pub b_qkv_qsa: DeviceBuffer,
    pub b_q_qsa: DeviceBuffer,
    pub b_gate_qsa: DeviceBuffer,
    pub b_idx_q_512: DeviceBuffer,
    pub b_idx_k_128: DeviceBuffer,
    pub b_idx_q_qs: DeviceBuffer,
    pub b_idx_q_ds: DeviceBuffer,
    pub b_idx_scores: DeviceBuffer,
    pub b_sel_idxs: DeviceBuffer,
    pub b_sel_mask: DeviceBuffer,
    pub b_part_m: DeviceBuffer,
    pub b_part_l: DeviceBuffer,
    pub b_part_acc: DeviceBuffer,
    pub b_router_logits: DeviceBuffer,
    pub b_exp_ids: DeviceBuffer,
    pub b_exp_weights: DeviceBuffer,
    pub b_exp_counts: DeviceBuffer,
    pub b_exp_offsets: DeviceBuffer,
    pub b_pair_tok: DeviceBuffer,
    pub b_pair_k: DeviceBuffer,
    pub b_pair_wt: DeviceBuffer,
    pub b_moe_mid_qs: DeviceBuffer,
    pub b_moe_mid_ds: DeviceBuffer,
    pub b_moe_sh_mid_qs: DeviceBuffer,
    pub b_moe_sh_mid_ds: DeviceBuffer,
    pub b_moe_accum: DeviceBuffer,
    pub b_moe_accum_8: DeviceBuffer,
    pub max_blocks: usize,
}

impl PrefillContext {
    pub fn new(max_ctx: usize) -> mi50_hal::Result<Self> {
        let mod_pt = Module::load_bytes(mi50_hal::PREFILL_TILED_HSACO)?;
        let fn_embed_init_batch = mod_pt.get_function("embed_init_hc_batch")?;
        let fn_quant_batch = mod_pt.get_function("quantize_f32_to_q8_batch")?;
        let fn_hc_norm_batch = mod_pt.get_function("hc_rms_norm_q8_batch")?;
        let fn_hc_silu_up_mix_q4_batch = mod_pt.get_function("hc_fused_silu_up_mix_q4_batch")?;
        let fn_hc_prep_silu_q8_batch = mod_pt.get_function("hc_prep_silu_q8_batch")?;
        let fn_hc_up_mix_q4_tiled64 = mod_pt.get_function("hc_up_mix_q4_tiled64")?;
        let fn_hc_up_mix_q5_tiled64 = mod_pt.get_function("hc_up_mix_q5_tiled64")?;
        let fn_hc_combine_batch = mod_pt.get_function("hc_combine_batch")?;
        let fn_q4_gemm_tiled = mod_pt.get_function("q4_soa_gemm_tiled_sdot4")?;
        let fn_q4_gemm_tiled64 = mod_pt.get_function("q4_soa_gemm_tiled64_sdot4")?;
        let fn_q4_gemm_tiled_hc = mod_pt.get_function("q4_soa_gemm_tiled_sdot4_hc")?;
        let fn_q4_gemm_tiled64_hc = mod_pt.get_function("q4_soa_gemm_tiled64_sdot4_hc")?;
        let fn_q5_gemm_tiled64 = mod_pt.get_function("q5_soa_gemm_tiled64_sdot4")?;
        let fn_q5_gemm_tiled64x64 = mod_pt.get_function("q5_soa_gemm_tiled64x64_sdot4")?;
        let fn_q5_gemm_tiled64_hc = mod_pt.get_function("q5_soa_gemm_tiled64_sdot4_hc")?;
        let fn_q5_gemm_tiled64x64_hc = mod_pt.get_function("q5_soa_gemm_tiled64x64_sdot4_hc")?;
        let fn_q8_gemm_tiled = mod_pt.get_function("q8_soa_gemm_tiled_sdot4")?;
        let fn_f16_gemm_tiled = mod_pt.get_function("f16_gemm_tiled")?;
        let fn_f16_gemm_tiled64_splitk = mod_pt.get_function("f16_gemm_tiled64_splitk")?;
        let fn_ple_inject_batch = mod_pt.get_function("ple_inject_layer1_batch")?;
        let fn_gdn_conv_batch = mod_pt.get_function("gdn_conv_l2_norm_batch")?;
        let fn_gdn_conv_v2_batch = mod_pt.get_function("gdn_conv_l2_norm_batch_v2")?;
        let fn_gdn_conv_hist_bg_batch = mod_pt.get_function("gdn_conv_hist_beta_gate_batch")?;
        let fn_gdn_step_q8_batch = mod_pt.get_function("gdn_state_step_q8_batch")?;
        let fn_gdn_state_update_batch = mod_pt.get_function("gdn_state_update_batch")?;
        let fn_gdn_state_update_v2_batch = mod_pt.get_function("gdn_state_update_batch_v3")?;
        let fn_gdn_out_norm_q8_batch = mod_pt.get_function("gdn_out_norm_q8_batch")?;
        let fn_qsa_rope_batch = mod_pt.get_function("qsa_qkv_rope_store_batch")?;
        let fn_qsa_idx_q_batch = mod_pt.get_function("qsa_indexer_q_prep_batch")?;
        let fn_qsa_idx_k_pool_batch = mod_pt.get_function("qsa_indexer_k_pool_batch")?;
        let fn_qsa_rope_mrope_batch = mod_pt.get_function("qsa_qkv_rope_store_mrope_batch")?;
        let fn_qsa_idx_q_mrope_batch = mod_pt.get_function("qsa_indexer_q_prep_mrope_batch")?;
        let fn_qsa_idx_k_pool_mrope_batch = mod_pt.get_function("qsa_indexer_k_pool_mrope_batch")?;
        let fn_qsa_k_pool_complete_mrope_batch = mod_pt.get_function("qsa_k_pool_complete_mrope_batch")?;
        let fn_qsa_k_ring_update_tail = mod_pt.get_function("qsa_k_ring_update_tail")?;
        let fn_qsa_idx_score_batch = mod_pt.get_function("qsa_indexer_score_blocks_batch")?;
        let fn_qsa_idx_select_batch = mod_pt.get_function("qsa_indexer_select_top2048_batch")?;
        let fn_qsa_idx_select_mask_batch = mod_pt.get_function("qsa_indexer_select_top2048_mask_batch")?;
        let fn_qsa_attn_split_batch = mod_pt.get_function("qsa_flash_prefill_split_batch")?;
        let fn_qsa_attn_gqa8_tile_batch = mod_pt.get_function("qsa_flash_prefill_gqa8_tile_batch")?;
        let fn_qsa_attn_gqa8_tile4_batch = mod_pt.get_function("qsa_flash_prefill_gqa8_tile8_batch")?;
        let fn_qsa_attn_gqa8_1pass_batch = mod_pt.get_function("qsa_flash_prefill_gqa8_1pass_batch")?;
        let fn_qsa_attn_gqa8_4tok_sparse_batch = mod_pt.get_function("qsa_flash_prefill_gqa8_4tok_sparse_batch")?;
        let fn_qsa_attn_dense_2tok_batch = mod_pt.get_function("qsa_flash_prefill_dense_4tok_paged_batch")?;
        let fn_qsa_attn_dense_4tok_batch = mod_pt.get_function("qsa_flash_prefill_dense_4tok_batch")?;
        let fn_qsa_attn_reduce_batch = mod_pt.get_function("qsa_flash_prefill_reduce_q8_batch")?;
        let fn_qsa_attn_reduce4_batch = mod_pt.get_function("qsa_flash_prefill_reduce4_q8_batch")?;
        let fn_router_top8_batch = mod_pt.get_function("moe_router_top8_batch")?;
        let fn_moe_groups = mod_pt.get_function("moe_build_expert_groups")?;
        let fn_moe_gu_q4_batch = mod_pt.get_function("moe_gate_up_swiglu_q4_batch")?;
        let fn_moe_down_q4_batch = mod_pt.get_function("moe_down_hc_q4_batch")?;
        let fn_shexp_gu_q4_batch = mod_pt.get_function("shexp_gate_up_swiglu_q4_batch")?;
        let fn_shexp_down_q4_batch = mod_pt.get_function("shexp_down_q4_batch")?;
        let fn_moe_down_accum_q4_batch = mod_pt.get_function("moe_down_accum_q4_batch")?;
        let fn_moe_gu_q5_batch = mod_pt.get_function("moe_gate_up_swiglu_q5_batch")?;
        let fn_moe_gu_q5_batch_v2 = mod_pt.get_function("moe_gate_up_swiglu_q5_batch_v2")?;
        let fn_moe_gu_q5_batch_v3 = mod_pt.get_function("moe_gate_up_swiglu_q5_batch_v3")?;
        let fn_moe_gu_q5_tail8_batch = mod_pt.get_function("moe_gate_up_swiglu_q5_tail8_batch")?;
        let fn_shexp_gu_q5_batch = mod_pt.get_function("shexp_gate_up_swiglu_q5_batch")?;
        let fn_shexp_down_q5_batch = mod_pt.get_function("shexp_down_q5_batch")?;
        let fn_moe_down_accum_q5_batch = mod_pt.get_function("moe_down_accum_q5_batch")?;
        let fn_moe_down_q5_zero_atomic_batch = mod_pt.get_function("moe_down_q5_zero_atomic_batch")?;
        let fn_hc_accum_to_res_batch = mod_pt.get_function("hc_accum_to_res_batch")?;
        let fn_hc_accum_to_res_v2_batch = mod_pt.get_function("hc_accum_to_res_batch_v2")?;
        std::mem::forget(mod_pt);

        let b = PREFILL_MAX_CHUNK;
        let max_blocks = (max_ctx + 3) / 4;

        Ok(Self {
            fn_embed_init_batch, fn_quant_batch, fn_hc_norm_batch, fn_hc_silu_up_mix_q4_batch,
            fn_hc_prep_silu_q8_batch, fn_hc_up_mix_q4_tiled64, fn_hc_up_mix_q5_tiled64,
            fn_hc_combine_batch, fn_q4_gemm_tiled, fn_q4_gemm_tiled64, fn_q4_gemm_tiled_hc,
            fn_q4_gemm_tiled64_hc, fn_q5_gemm_tiled64, fn_q5_gemm_tiled64x64, fn_q5_gemm_tiled64_hc, fn_q5_gemm_tiled64x64_hc,
            fn_q8_gemm_tiled, fn_f16_gemm_tiled, fn_f16_gemm_tiled64_splitk,
            fn_ple_inject_batch, fn_gdn_conv_batch, fn_gdn_conv_v2_batch, fn_gdn_conv_hist_bg_batch, fn_gdn_step_q8_batch,
            fn_gdn_state_update_batch, fn_gdn_state_update_v2_batch, fn_gdn_out_norm_q8_batch,
            fn_qsa_rope_batch, fn_qsa_idx_q_batch, fn_qsa_idx_k_pool_batch,
            fn_qsa_rope_mrope_batch, fn_qsa_idx_q_mrope_batch, fn_qsa_idx_k_pool_mrope_batch, fn_qsa_k_pool_complete_mrope_batch, fn_qsa_k_ring_update_tail,
            fn_qsa_idx_score_batch, fn_qsa_idx_select_batch, fn_qsa_idx_select_mask_batch, fn_qsa_attn_split_batch, fn_qsa_attn_gqa8_tile_batch, fn_qsa_attn_gqa8_tile4_batch, fn_qsa_attn_gqa8_1pass_batch, fn_qsa_attn_gqa8_4tok_sparse_batch, fn_qsa_attn_dense_2tok_batch, fn_qsa_attn_dense_4tok_batch,
            fn_qsa_attn_reduce_batch, fn_qsa_attn_reduce4_batch, fn_router_top8_batch, fn_moe_groups,
            fn_moe_gu_q4_batch, fn_moe_down_q4_batch,
            fn_shexp_gu_q4_batch, fn_shexp_down_q4_batch,
            fn_moe_down_accum_q4_batch, fn_moe_gu_q5_batch, fn_moe_gu_q5_batch_v2, fn_moe_gu_q5_batch_v3, fn_moe_gu_q5_tail8_batch,
            fn_shexp_gu_q5_batch, fn_shexp_down_q5_batch, fn_moe_down_accum_q5_batch, fn_moe_down_q5_zero_atomic_batch,
            fn_hc_accum_to_res_batch, fn_hc_accum_to_res_v2_batch,

            h_emb_batch: PinnedBuffer::alloc(b * 2048 * 4)?,
            h_ple_batch: PinnedBuffer::alloc(b * 2048 * 4)?,
            h_pos_tyx: PinnedBuffer::alloc(b * 3 * 4)?,
            h_pos_blk0_tyx: PinnedBuffer::alloc(b * 3 * 4)?,
            b_pos_tyx: DeviceBuffer::alloc(b * 3 * 4)?,
            b_pos_blk0_tyx: DeviceBuffer::alloc(b * 3 * 4)?,
            b_emb: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_ple_emb: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_ple_key: DeviceBuffer::alloc(b * 8192 * 4)?,
            b_ple_val: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_res_hc: DeviceBuffer::alloc(b * 8192 * 4)?,
            b_xn: DeviceBuffer::alloc(b * 8192 * 4)?,
            b_xn_qs: DeviceBuffer::alloc(b * 256 * 32)?,
            b_xn_ds: DeviceBuffer::alloc(b * 256 * 4)?,
            b_raw_260: DeviceBuffer::alloc(b * 260 * 4)?,
            b_inject: DeviceBuffer::alloc(b * 4 * 4)?,
            b_cur_f32: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_q8_qs: DeviceBuffer::alloc(b * 64 * 32)?,
            b_q8_ds: DeviceBuffer::alloc(b * 64 * 4)?,
            b_qkv_12288: DeviceBuffer::alloc(b * 12288 * 4)?,
            b_ba_64: DeviceBuffer::alloc(b * 64 * 4)?,
            b_q_ssm: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_k_ssm: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_v_ssm: DeviceBuffer::alloc(b * 4096 * 4)?,
            b_beta: DeviceBuffer::alloc(b * 32 * 4)?,
            b_gate: DeviceBuffer::alloc(b * 32 * 4)?,
            b_ssm_qs: DeviceBuffer::alloc(b * 128 * 32)?,
            b_ssm_ds: DeviceBuffer::alloc(b * 128 * 4)?,
            b_qkv_qsa: DeviceBuffer::alloc(b * 9216 * 4)?,
            b_q_qsa: DeviceBuffer::alloc(b * 4096 * 4)?,
            b_gate_qsa: DeviceBuffer::alloc(b * 4096 * 4)?,
            b_idx_q_512: DeviceBuffer::alloc(b * 512 * 4)?,
            b_idx_k_128: DeviceBuffer::alloc(b * 128 * 4)?,
            b_idx_q_qs: DeviceBuffer::alloc(b * 16 * 32)?,
            b_idx_q_ds: DeviceBuffer::alloc(b * 16 * 4)?,
            b_idx_scores: DeviceBuffer::alloc(b.min(256) * max_blocks * 4)?,
            b_sel_idxs: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_sel_mask: DeviceBuffer::alloc(((b + 31) / 32) * 8192 * 4)?,
            b_part_m: DeviceBuffer::alloc(b * 16 * 8 * 4)?,
            b_part_l: DeviceBuffer::alloc(b * 16 * 8 * 4)?,
            b_part_acc: DeviceBuffer::alloc(b * 16 * 8 * 256 * 4)?,
            b_router_logits: DeviceBuffer::alloc(b * 257 * 4)?,
            b_exp_ids: DeviceBuffer::alloc(b * 8 * 4)?,
            b_exp_weights: DeviceBuffer::alloc(b * 9 * 4)?,
            b_exp_counts: DeviceBuffer::alloc(256 * 4)?,
            b_exp_offsets: DeviceBuffer::alloc(256 * 4)?,
            b_pair_tok: DeviceBuffer::alloc(b * 8 * 4)?,
            b_pair_k: DeviceBuffer::alloc(b * 8 * 4)?,
            b_pair_wt: DeviceBuffer::alloc(b * 8 * 4)?,
            b_moe_mid_qs: DeviceBuffer::alloc(b * 8 * 16 * 32)?,
            b_moe_mid_ds: DeviceBuffer::alloc(b * 8 * 16 * 4)?,
            b_moe_sh_mid_qs: DeviceBuffer::alloc(b * 16 * 32)?,
            b_moe_sh_mid_ds: DeviceBuffer::alloc(b * 16 * 4)?,
            b_moe_accum: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_moe_accum_8: DeviceBuffer::alloc(b * 8 * 2048 * 4)?,
            max_blocks,
        })
    }
}

unsafe fn launch_gemm_tiled(
    pt: &PrefillContext,
    engine: &Qwen4Engine,
    w: &TensorBuf,
    x_f32: *mut c_void,
    x_qs: *mut c_void,
    x_ds: *mut c_void,
    y: *mut c_void,
    b: i32,
    rows: i32,
    k: i32,
    split_k: i32,
) -> mi50_hal::Result<()> {
    if w.dtype == 1 {
        let f16_sk = if rows < 64 && k >= 2048 { 8 } else if b < 256 && rows <= 512 && k >= 2048 { 8 } else { split_k };
        return launch_f16_splitk(pt, engine, w.buf.ptr, x_f32, y, b, rows, k, rows, 0, f16_sk);
    }
    let gx = ((rows + 31) / 32) as u32;
    let mut b_arg = b;
    let mut r_arg = rows;
    let mut kb_arg = k / 32;
    let mut pqs_w = w.qs_ptr;
    let mut pqh_w = w.qh_ptr;
    let mut pd_w = w.scale_ptr;
    let mut px_qs = x_qs;
    let mut px_ds = x_ds;
    let mut py = y;
    if w.dtype == 5 {
        let gy = ((b + 63) / 64) as u32;
        let mut sk = split_k;
        if rows >= 2048 && b >= 64 {
            let gx64 = ((rows + 63) / 64) as u32;
            pt.fn_q5_gemm_tiled64x64.launch((gx64, gy, split_k as u32), (256, 1, 1), 0, &engine.stream, &mut [
                &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
                &mut pd_w as *mut _ as *mut c_void, &mut px_qs as *mut _ as *mut c_void,
                &mut px_ds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void, &mut r_arg as *mut _ as *mut c_void,
                &mut kb_arg as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
            ])
        } else {
            pt.fn_q5_gemm_tiled64.launch((gx, gy, split_k as u32), (256, 1, 1), 0, &engine.stream, &mut [
                &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
                &mut pd_w as *mut _ as *mut c_void, &mut px_qs as *mut _ as *mut c_void,
                &mut px_ds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void, &mut r_arg as *mut _ as *mut c_void,
                &mut kb_arg as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
            ])
        }
    } else if w.dtype == 4 {
        let gy = ((b + 63) / 64) as u32;
        let mut sk = split_k;
        pt.fn_q4_gemm_tiled64.launch((gx, gy, split_k as u32), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pqs_w as *mut _ as *mut c_void, &mut pd_w as *mut _ as *mut c_void,
            &mut px_qs as *mut _ as *mut c_void, &mut px_ds as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void, &mut r_arg as *mut _ as *mut c_void,
            &mut kb_arg as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
        ])
    } else {
        let gy = ((b + 31) / 32) as u32;
        pt.fn_q8_gemm_tiled.launch((gx, gy, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pqs_w as *mut _ as *mut c_void, &mut pd_w as *mut _ as *mut c_void,
            &mut px_qs as *mut _ as *mut c_void, &mut px_ds as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void, &mut r_arg as *mut _ as *mut c_void,
            &mut kb_arg as *mut _ as *mut c_void,
        ])
    }
}

unsafe fn launch_hc_up_mix_batch(
    pt: &PrefillContext,
    engine: &Qwen4Engine,
    wup: &TensorBuf,
    mut praw: *mut c_void,
    mut pxn: *mut c_void,
    mut pc: *mut c_void,
    mut pqs: *mut c_void,
    mut pds: *mut c_void,
    chunk_len: usize,
) -> mi50_hal::Result<()> {
    let mut b_i32 = chunk_len as i32;
    let (mut wup_qs, mut wup_qh, mut wup_dm) = (wup.qs_ptr, wup.qh_ptr, wup.scale_ptr);
    let (mut pinj, mut psil_qs, mut psil_ds, mut nb64) = (
        pt.b_inject.ptr, pt.b_ssm_qs.ptr, pt.b_ssm_ds.ptr, 64i32
    );
    pt.fn_hc_prep_silu_q8_batch.launch((1, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
        &mut praw as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
        &mut psil_qs as *mut _ as *mut c_void, &mut psil_ds as *mut _ as *mut c_void,
    ])?;
    let gy_64 = ((b_i32 + 63) / 64) as u32;
    if wup.dtype == 5 {
        pt.fn_hc_up_mix_q5_tiled64.launch((256, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wup_qs as *mut _ as *mut c_void, &mut wup_qh as *mut _ as *mut c_void,
            &mut wup_dm as *mut _ as *mut c_void, &mut psil_qs as *mut _ as *mut c_void,
            &mut psil_ds as *mut _ as *mut c_void, &mut pxn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut b_i32 as *mut _ as *mut c_void,
        ])?;
    } else {
        pt.fn_hc_up_mix_q4_tiled64.launch((256, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wup_qs as *mut _ as *mut c_void, &mut wup_dm as *mut _ as *mut c_void,
            &mut psil_qs as *mut _ as *mut c_void, &mut psil_ds as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
            &mut b_i32 as *mut _ as *mut c_void,
        ])?;
    }
    pt.fn_quant_batch.launch((chunk_len as u32, 64 / 8, 1), (256, 1, 1), 0, &engine.stream, &mut [
        &mut pc as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
        &mut pds as *mut _ as *mut c_void, &mut nb64 as *mut _ as *mut c_void,
    ])
}

unsafe fn launch_gemm_tiled64_hc_out(
    pt: &PrefillContext,
    engine: &Qwen4Engine,
    w: &TensorBuf,
    mut psqs: *mut c_void,
    mut psds: *mut c_void,
    mut pr: *mut c_void,
    mut ba: i32,
) -> mi50_hal::Result<()> {
    let gy_64 = ((ba + 63) / 64) as u32;
    let (mut wqs, mut wqh, mut wdm, mut pinj, mut rw, mut kb) = (
        w.qs_ptr, w.qh_ptr, w.scale_ptr, pt.b_inject.ptr, 2048i32, 128i32
    );
    if w.dtype == 5 {
        if ba >= 64 {
            pt.fn_q5_gemm_tiled64x64_hc.launch((2048 / 64, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
                &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                &mut rw as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
            ])
        } else {
            pt.fn_q5_gemm_tiled64_hc.launch((2048 / 32, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
                &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
                &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
                &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                &mut rw as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
            ])
        }
    } else {
        pt.fn_q4_gemm_tiled64_hc.launch((2048 / 32, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
            &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
            &mut ba as *mut _ as *mut c_void, &mut rw as *mut _ as *mut c_void,
            &mut kb as *mut _ as *mut c_void,
        ])
    }
}

unsafe fn launch_f16_splitk(
    pt: &PrefillContext,
    engine: &Qwen4Engine,
    w_ptr: *mut c_void,
    x_ptr: *mut c_void,
    y_ptr: *mut c_void,
    b: i32,
    rows: i32,
    k: i32,
    y_stride: i32,
    y_col_offset: i32,
    split_k: i32,
) -> mi50_hal::Result<()> {
    let gx = ((rows + 31) / 32) as u32;
    let gy = ((b + 63) / 64) as u32;
    let (mut pw, mut px, mut py) = (w_ptr, x_ptr, y_ptr);
    let (mut ba, mut rw, mut kk, mut ys, mut yo, mut sk) = (
        b, rows, k, y_stride, y_col_offset, split_k
    );
    pt.fn_f16_gemm_tiled64_splitk.launch((gx, gy, split_k as u32), (256, 1, 1), 0, &engine.stream, &mut [
        &mut pw as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
        &mut py as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
        &mut rw as *mut _ as *mut c_void, &mut kk as *mut _ as *mut c_void,
        &mut ys as *mut _ as *mut c_void, &mut yo as *mut _ as *mut c_void,
        &mut sk as *mut _ as *mut c_void,
    ])
}

pub fn prefill_tokens_impl(
    engine: &mut Qwen4Engine,
    tokens: &[i32],
    start_pos: i32,
) -> Result<i32, Box<dyn std::error::Error>> {
    if tokens.is_empty() {
        return Err("prefill_tokens called with empty token slice".into());
    }
    prefill_segments_impl(engine, &[PromptSegment::Tokens(tokens)], start_pos)
}

pub fn prefill_segments_impl(
    engine: &mut Qwen4Engine,
    segments: &[PromptSegment],
    start_pos: i32,
) -> Result<i32, Box<dyn std::error::Error>> {
    prefill_segments_slot_impl(engine, 0, segments, start_pos)
}

pub fn prefill_segments_slot_impl(
    engine: &mut Qwen4Engine,
    slot_id: usize,
    segments: &[PromptSegment],
    start_pos: i32,
) -> Result<i32, Box<dyn std::error::Error>> {
    assert!(slot_id < engine.n_slots, "slot_id {} >= n_slots {}", slot_id, engine.n_slots);
    enum FlatItem<'a> {
        Token(i32),
        Image(&'a [f32]),
    }

    let mut rope_pos = if start_pos == 0 {
        if slot_id == 0 { engine.rope_pos = 0; } else { engine.extra_slots[slot_id - 1].rope_pos = 0; }
        0
    } else {
        engine.slot_rope_pos(slot_id)
    };

    let mut flat: Vec<FlatItem> = Vec::new();
    let mut tyx_all: Vec<[i32; 3]> = Vec::new();
    for seg in segments {
        match seg {
            PromptSegment::Tokens(toks) => {
                for &t in *toks {
                    flat.push(FlatItem::Token(t));
                    tyx_all.push([rope_pos, rope_pos, rope_pos]);
                    rope_pos += 1;
                }
            }
            PromptSegment::Image { embeds, nx, ny } => {
                let n = nx * ny;
                assert_eq!(embeds.len(), n * 2048, "Image embed len mismatch");
                for row in 0..*ny {
                    for col in 0..*nx {
                        let i = row * nx + col;
                        flat.push(FlatItem::Image(&embeds[i * 2048..(i + 1) * 2048]));
                        tyx_all.push([rope_pos, rope_pos + row as i32, rope_pos + col as i32]);
                    }
                }
                rope_pos += (*nx).max(*ny) as i32;
            }
        }
    }

    if flat.is_empty() {
        return Err("prefill_segments called with empty input".into());
    }
    if flat.len() == 1 {
        if let FlatItem::Token(t) = flat[0] {
            return engine.forward_token_slot(slot_id, t, start_pos);
        }
    }
    assert!(
        start_pos >= 0 && (start_pos as usize) + flat.len() <= engine.slot_max_ctx,
        "prefill range [{}..{}) out of bounds for slot_max_ctx {}",
        start_pos,
        start_pos as usize + flat.len(),
        engine.slot_max_ctx
    );

    if engine.prefill_ctx.is_none() {
        engine.prefill_ctx = Some(PrefillContext::new(engine.slot_max_ctx)?);
    }
    engine.ensure_slot_pages_for_write(slot_id, start_pos as usize, flat.len())?;
    engine.sync_page_table()?;

    if slot_id == 0 {
        for (idx, &tyx) in tyx_all.iter().enumerate() {
            engine.pos_tyx_history[start_pos as usize + idx] = tyx;
        }
    } else {
        let es = &mut engine.extra_slots[slot_id - 1];
        for (idx, &tyx) in tyx_all.iter().enumerate() {
            es.pos_tyx_history[start_pos as usize + idx] = tyx;
        }
    }

    let img_tok_id = engine.ple.image_token_id;
    let prof_on = std::env::var("QWEN4_PREFILL_PROFILE").as_deref() == Ok("1");
    let mut t_prof = [0.0f64; 10]; // [ple, hc_attn, gdn_proj, gdn_state, qsa_proj, qsa_attn, hc_ffn, router, moe_gu, moe_down]
    let mut qsa_sub = [0.0f64; 5]; // [rope, idx_qk, idx_sc, idx_sel, flash+red]
    let mut off = 0usize;
    let total = flat.len();

    while off < total {
        let chunk_len = (total - off).min(PREFILL_MAX_CHUNK);
        let cur_pos = start_pos + off as i32;
        let is_last_chunk = off + chunk_len == total;

        let mut pt = engine.prefill_ctx.take().unwrap();
        let res = (|| -> Result<Option<i32>, Box<dyn std::error::Error>> {
            let b_i32 = chunk_len as i32;
            if off > 0 {
                engine.stream.synchronize()?;
            }
            {
                let emb_slice = pt.h_emb_batch.as_slice_mut::<f32>(chunk_len * 2048);
                let ple_slice = pt.h_ple_batch.as_slice_mut::<f32>(chunk_len * 2048);
                let tyx_slice = pt.h_pos_tyx.as_slice_mut::<i32>(chunk_len * 3);
                let blk0_slice = pt.h_pos_blk0_tyx.as_slice_mut::<i32>(chunk_len * 3);
                for ti in 0..chunk_len {
                    let ple_tok = match flat[off + ti] {
                        FlatItem::Token(tok) => {
                            let eoff = (tok as usize) * engine.tok_embd_row_bytes;
                            dequantize_row(
                                &engine.tok_embd_bytes[eoff..eoff + engine.tok_embd_row_bytes],
                                engine.tok_embd_type,
                                &mut emb_slice[ti * 2048..(ti + 1) * 2048],
                            );
                            tok
                        }
                        FlatItem::Image(vec) => {
                            emb_slice[ti * 2048..(ti + 1) * 2048].copy_from_slice(vec);
                            img_tok_id
                        }
                    };
                    let kvp = cur_pos + ti as i32;
                    let (p1, p2, tyx, b0) = if slot_id == 0 {
                        let out = (engine.prev1, engine.prev2, engine.pos_tyx_history[kvp as usize], engine.pos_tyx_history[(kvp & !3) as usize]);
                        engine.prev2 = engine.prev1;
                        engine.prev1 = Some(ple_tok);
                        out
                    } else {
                        let es = &mut engine.extra_slots[slot_id - 1];
                        let out = (es.prev1, es.prev2, es.pos_tyx_history[kvp as usize], es.pos_tyx_history[(kvp & !3) as usize]);
                        es.prev2 = es.prev1;
                        es.prev1 = Some(ple_tok);
                        out
                    };
                    engine.ple.lookup_f32(ple_tok, p1, p2, &mut ple_slice[ti * 2048..(ti + 1) * 2048]);
                    tyx_slice[ti * 3..ti * 3 + 3].copy_from_slice(&tyx);
                    blk0_slice[ti * 3..ti * 3 + 3].copy_from_slice(&b0);
                }
                pt.b_emb.copy_from_host(&emb_slice[..chunk_len * 2048], &engine.stream)?;
                pt.b_ple_emb.copy_from_host(&ple_slice[..chunk_len * 2048], &engine.stream)?;
                pt.b_pos_tyx.copy_from_host(&tyx_slice[..chunk_len * 3], &engine.stream)?;
                pt.b_pos_blk0_tyx.copy_from_host(&blk0_slice[..chunk_len * 3], &engine.stream)?;
            }

            unsafe {
                let (mut pe, mut pr) = (pt.b_emb.ptr, pt.b_res_hc.ptr);
                pt.fn_embed_init_batch.launch((chunk_len as u32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                    &mut pe as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                ])?;

                let mut ssm_idx = 0usize;
                let mut qsa_idx = 0usize;
                let prof_mark = || -> Option<std::time::Instant> {
                    if prof_on {
                        let _ = engine.stream.synchronize();
                        Some(std::time::Instant::now())
                    } else {
                        None
                    }
                };

                for (il, layer) in engine.layers.iter().enumerate() {
                    let t0 = prof_mark();
                    if il == 1 {
                        let (mut pple, mut pqs, mut pds, mut nb64) = (
                            pt.b_ple_emb.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr, 64i32
                        );
                        pt.fn_quant_batch.launch((chunk_len as u32, 64 / 8, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut pple as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                            &mut pds as *mut _ as *mut c_void, &mut nb64 as *mut _ as *mut c_void,
                        ])?;
                        // T04: b_ple_key e b_ple_val sono sovrascritti per intero con split_k=1 (zero .zero() ridondante).
                        launch_gemm_tiled(&pt, engine, &engine.ple_w.key, pple, pqs, pds, pt.b_ple_key.ptr, b_i32, 8192, 2048, 1)?;
                        launch_gemm_tiled(&pt, engine, &engine.ple_w.value, pple, pqs, pds, pt.b_ple_val.ptr, b_i32, 2048, 2048, 1)?;
                        let (mut pk, mut pv) = (pt.b_ple_key.ptr, pt.b_ple_val.ptr);
                        let ch_ple_ptr = if slot_id == 0 { engine.ple_conv_hist.ptr } else { engine.extra_slots[slot_id - 1].ple_conv_hist.ptr };
                        let (mut nk, mut nq, mut nc, mut cw, mut ch) = (
                            engine.ple_w.norm_key.ptr, engine.ple_w.norm_query.ptr,
                            engine.ple_w.norm_conv.ptr, engine.ple_w.conv1d.ptr, ch_ple_ptr,
                        );
                        let (mut sp, mut ba) = (cur_pos, b_i32);
                        pt.fn_ple_inject_batch.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                            &mut nk as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void,
                            &mut nc as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        ])?;
                    }

                    if let Some(ts) = t0 { let _ = engine.stream.synchronize(); t_prof[0] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let t1 = prof_mark();
                    // HC Attn Mix
                    {
                        let (mut wn, mut pxn, mut pxqs, mut pxds) = (
                            layer.hc_attn.norm.ptr, pt.b_xn.ptr, pt.b_xn_qs.ptr, pt.b_xn_ds.ptr
                        );
                        pt.fn_hc_norm_batch.launch((4, chunk_len as u32, 1), (512, 1, 1), 0, &engine.stream, &mut [
                            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
                            &mut pxn as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void,
                            &mut pxds as *mut _ as *mut c_void,
                        ])?;
                        let praw = pt.b_raw_260.ptr;
                        pt.b_raw_260.zero(&engine.stream)?;
                        launch_gemm_tiled(&pt, engine, &layer.hc_attn.down_inject, pxn, pxqs, pxds, praw, b_i32, 260, 8192, 4)?;
                        launch_hc_up_mix_batch(
                            &pt, engine, &layer.hc_attn.up, praw, pxn,
                            pt.b_cur_f32.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr, chunk_len,
                        )?;
                    }

                    if let Some(ts) = t1 { let _ = engine.stream.synchronize(); t_prof[1] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let t2 = prof_mark();
                    let gy_64 = ((b_i32 + 63) / 64) as u32;
                    let (pc, pqs, pds) = (pt.b_cur_f32.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr);
                    match &layer.attn {
                        AttnBlock::Ssm(ssm) => {
                            launch_gemm_tiled(&pt, engine, &ssm.qkv_gate, pc, pqs, pds, pt.b_qkv_12288.ptr, b_i32, 12288, 2048, 1)?;
                            pt.b_ba_64.zero(&engine.stream)?;
                            launch_gemm_tiled(&pt, engine, &ssm.beta_alpha, pc, pqs, pds, pt.b_ba_64.ptr, b_i32, 64, 2048, 1)?;
                            let (mut pqkv, mut pba) = (pt.b_qkv_12288.ptr, pt.b_ba_64.ptr);
                            let (mut cw, mut dt, mut sa, mut ch) = (
                                ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, (if slot_id == 0 { engine.ssm_conv_states[ssm_idx].ptr } else { engine.extra_slots[slot_id - 1].ssm_conv_states[ssm_idx].ptr })
                            );
                            let (mut pq, mut pk, mut pv, mut pb, mut pg) = (
                                pt.b_q_ssm.ptr, pt.b_k_ssm.ptr, pt.b_v_ssm.ptr, pt.b_beta.ptr, pt.b_gate.ptr
                            );
                            let (mut sp, mut ba) = (cur_pos, b_i32);
                            if let Some(ts) = t2 { let _ = engine.stream.synchronize(); t_prof[2] += ts.elapsed().as_secs_f64() * 1000.0; }
                            let t3 = prof_mark();
                            pt.fn_gdn_conv_v2_batch.launch((64, chunk_len as u32, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                                &mut pv as *mut _ as *mut c_void,
                            ])?;
                            let gx_hist_bg = 64u32 + ((chunk_len + 3) / 4) as u32;
                            pt.fn_gdn_conv_hist_bg_batch.launch((gx_hist_bg, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                                &mut dt as *mut _ as *mut c_void, &mut sa as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                            ])?;
                            let (mut sn, mut sm, mut psqs, mut psds) = (
                                ssm.ssm_norm.ptr, (if slot_id == 0 { engine.ssm_m_states[ssm_idx].ptr } else { engine.extra_slots[slot_id - 1].ssm_m_states[ssm_idx].ptr }), pt.b_ssm_qs.ptr, pt.b_ssm_ds.ptr
                            );
                            pt.fn_gdn_state_update_v2_batch.launch((32, 8, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                                &mut pv as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                                &mut ba as *mut _ as *mut c_void, &mut pqkv as *mut _ as *mut c_void,
                            ])?;
                            pt.fn_gdn_out_norm_q8_batch.launch((32, chunk_len as u32, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            ])?;
                            if let Some(ts) = t3 { let _ = engine.stream.synchronize(); t_prof[3] += ts.elapsed().as_secs_f64() * 1000.0; }
                            let t3b = prof_mark();
                            launch_gemm_tiled64_hc_out(&pt, engine, &ssm.ssm_out, psqs, psds, pr, b_i32)?;
                            if let Some(ts) = t3b { let _ = engine.stream.synchronize(); t_prof[2] += ts.elapsed().as_secs_f64() * 1000.0; }
                            ssm_idx += 1;
                        }
                        AttnBlock::Qsa(qsa) => {
                            let qkv_proj = qsa.qkv_proj.as_ref().expect("prefill requires fused attn_qkv.weight (Pack v4)");
                            launch_gemm_tiled(&pt, engine, qkv_proj, pc, pqs, pds, pt.b_qkv_qsa.ptr, b_i32, 9216, 2048, 1)?;
                            let (mut pqkv, mut qnw, mut knw, mut sp, mut ptyx) = (
                                pt.b_qkv_qsa.ptr, qsa.q_norm.ptr, qsa.k_norm.ptr, cur_pos, pt.b_pos_tyx.ptr
                            );
                            let (slot_kc, slot_vc, slot_kr, slot_pqs, slot_pd) = engine.slot_qsa_ptrs(slot_id, qsa_idx);
                            let mut ppt = engine.slot_page_table_ptr(slot_id);
                            let (mut pq, mut pg, mut pkc, mut pvc) = (
                                pt.b_q_qsa.ptr, pt.b_gate_qsa.ptr,
                                slot_kc, slot_vc
                            );
                            if let Some(ts) = t2 { let _ = engine.stream.synchronize(); t_prof[4] += ts.elapsed().as_secs_f64() * 1000.0; }
                            let t4 = prof_mark();
                            pt.fn_qsa_rope_mrope_batch.launch((18, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                                &mut knw as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
                                &mut ptyx as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                                &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                            ])?;
                            if let Some(ts) = t4 { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[0] += d; }
                            let t4_qk = prof_mark();

                            // Indexer projections (T05: salta idx_q_proj e q_prep se tutto il chunk è < 2048, mantenendo idx_k e k_pool)
                            let need_idx_q = cur_pos + b_i32 - 1 >= 2048;
                            if need_idx_q {
                                if b_i32 < 256 { pt.b_idx_q_512.zero(&engine.stream)?; }
                                launch_gemm_tiled(&pt, engine, &qsa.idx_q_proj, pc, pqs, pds, pt.b_idx_q_512.ptr, b_i32, 512, 2048, 1)?;
                            }
                            if b_i32 < 256 { pt.b_idx_k_128.zero(&engine.stream)?; }
                            launch_gemm_tiled(&pt, engine, &qsa.idx_k_proj, pc, pqs, pds, pt.b_idx_k_128.ptr, b_i32, 128, 2048, 1)?;
                            let (mut piq, mut pik, mut iqnw, mut iknw) = (
                                pt.b_idx_q_512.ptr, pt.b_idx_k_128.ptr, qsa.idx_q_norm.ptr, qsa.idx_k_norm.ptr
                            );
                            let (mut piqqs, mut piqds) = (pt.b_idx_q_qs.ptr, pt.b_idx_q_ds.ptr);
                            if need_idx_q {
                                pt.fn_qsa_idx_q_mrope_batch.launch((4, chunk_len as u32, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                    &mut piq as *mut _ as *mut c_void, &mut iqnw as *mut _ as *mut c_void,
                                    &mut ptyx as *mut _ as *mut c_void,
                                    &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                                ])?;
                            }
                            let (mut ba, mut pkring, mut ppqs, mut ppd, mut pblk0_tyx) = (
                                b_i32, slot_kr, slot_pqs, slot_pd, pt.b_pos_blk0_tyx.ptr
                            );
                            let n_complete = ((cur_pos + b_i32) >> 2) - (cur_pos >> 2);
                            if n_complete > 0 {
                                pt.fn_qsa_k_pool_complete_mrope_batch.launch((n_complete as u32, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                    &mut pik as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                    &mut sp as *mut _ as *mut c_void, &mut pblk0_tyx as *mut _ as *mut c_void,
                                    &mut pkring as *mut _ as *mut c_void, &mut ppqs as *mut _ as *mut c_void,
                                    &mut ppd as *mut _ as *mut c_void,
                                    &mut ppt as *mut _ as *mut c_void,
                                ])?;
                            }
                            pt.fn_qsa_k_ring_update_tail.launch((1, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pik as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void,
                                &mut ba as *mut _ as *mut c_void,
                                &mut pkring as *mut _ as *mut c_void,
                            ])?;
                            if let Some(ts) = t4_qk { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[1] += d; }

                            let mut sc_stride = pt.max_blocks as i32;
                            let mut pscores = pt.b_idx_scores.ptr;
                            let (mut pm, mut pl, mut pacc) = (pt.b_part_m.ptr, pt.b_part_l.ptr, pt.b_part_acc.ptr);
                            let mut psel = pt.b_sel_idxs.ptr;
                            let (mut psqs, mut psds) = (pt.b_ssm_qs.ptr, pt.b_ssm_ds.ptr);
                            if cur_pos + b_i32 - 1 < 2048 {
                                let t4_fl = prof_mark();
                                let gz_2 = ((chunk_len + 3) / 4) as u32;
                                pt.fn_qsa_attn_dense_2tok_batch.launch((2, 8, gz_2), (512, 1, 1), 0, &engine.stream, &mut [
                                    &mut pq as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                                    &mut pvc as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
                                    &mut ba as *mut _ as *mut c_void,
                                    &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                    &mut pacc as *mut _ as *mut c_void,
                                    &mut ppt as *mut _ as *mut c_void,
                                ])?;
                                pt.fn_qsa_attn_reduce_batch.launch((16, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                    &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                    &mut pacc as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                                    &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                                ])?;
                                if let Some(ts) = t4_fl { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[4] += d; }
                            } else {
                                for sub_off in (0..chunk_len).step_by(256) {
                                    let sub_len = (chunk_len - sub_off).min(256);
                                    let mut sub_sp = cur_pos + sub_off as i32;
                                    let mut sub_ba = sub_len as i32;
                                    let mut sub_piqqs = piqqs.add(sub_off * 16 * 8 * 4);
                                    let mut sub_piqds = piqds.add(sub_off * 16 * 4);
                                    let mut sub_psel = psel.add(sub_off * 2048 * 4);
                                    let t4_sc = prof_mark();
                                    let gy_sc = ((sub_len + 15) / 16) as u32;
                                    pt.fn_qsa_idx_score_batch.launch((120, gy_sc, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                        &mut sub_piqqs as *mut _ as *mut c_void, &mut sub_piqds as *mut _ as *mut c_void,
                                        &mut ppqs as *mut _ as *mut c_void, &mut ppd as *mut _ as *mut c_void,
                                        &mut sub_sp as *mut _ as *mut c_void, &mut sub_ba as *mut _ as *mut c_void,
                                        &mut sc_stride as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                                        &mut ppt as *mut _ as *mut c_void,
                                    ])?;
                                    if let Some(ts) = t4_sc { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[2] += d; }
                                    let t4_sel = prof_mark();
                                    pt.fn_qsa_idx_select_batch.launch((sub_len as u32, 1, 1), (1024, 1, 1), 0, &engine.stream, &mut [
                                        &mut pscores as *mut _ as *mut c_void, &mut sub_sp as *mut _ as *mut c_void,
                                        &mut sc_stride as *mut _ as *mut c_void, &mut sub_psel as *mut _ as *mut c_void,
                                    ])?;
                                    if let Some(ts) = t4_sel { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[3] += d; }
                                }
                                let t4_fl = prof_mark();
                                pt.fn_qsa_attn_gqa8_tile4_batch.launch((2, 8, chunk_len as u32), (512, 1, 1), 0, &engine.stream, &mut [
                                    &mut pq as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                                    &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                                    &mut sp as *mut _ as *mut c_void,
                                    &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                    &mut pacc as *mut _ as *mut c_void,
                                    &mut ppt as *mut _ as *mut c_void,
                                ])?;
                                pt.fn_qsa_attn_reduce_batch.launch((16, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                    &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                    &mut pacc as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                                    &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                                ])?;
                                if let Some(ts) = t4_fl { let _ = engine.stream.synchronize(); let d = ts.elapsed().as_secs_f64() * 1000.0; t_prof[5] += d; qsa_sub[4] += d; }
                            }
                            let t4b = prof_mark();
                            launch_gemm_tiled64_hc_out(&pt, engine, &qsa.out_proj, psqs, psds, pr, b_i32)?;
                            if let Some(ts) = t4b { let _ = engine.stream.synchronize(); t_prof[4] += ts.elapsed().as_secs_f64() * 1000.0; }
                            qsa_idx += 1;
                        }
                    }

                    let t5 = prof_mark();
                    // HC FFN Mix
                    {
                        let (mut wn, mut pxn, mut pxqs, mut pxds) = (
                            layer.hc_ffn.norm.ptr, pt.b_xn.ptr, pt.b_xn_qs.ptr, pt.b_xn_ds.ptr
                        );
                        pt.fn_hc_norm_batch.launch((4, chunk_len as u32, 1), (512, 1, 1), 0, &engine.stream, &mut [
                            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
                            &mut pxn as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void,
                            &mut pxds as *mut _ as *mut c_void,
                        ])?;
                        let praw = pt.b_raw_260.ptr;
                        pt.b_raw_260.zero(&engine.stream)?;
                        launch_gemm_tiled(&pt, engine, &layer.hc_ffn.down_inject, pxn, pxqs, pxds, praw, b_i32, 260, 8192, 4)?;
                        launch_hc_up_mix_batch(
                            &pt, engine, &layer.hc_ffn.up, praw, pxn,
                            pt.b_cur_f32.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr, chunk_len,
                        )?;
                    }

                    if let Some(ts) = t5 { let _ = engine.stream.synchronize(); t_prof[6] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let t6 = prof_mark();
                    // Router + MoE Batch
                    let gy_32 = ((b_i32 + 31) / 32) as u32;
                    let (mut prlog, mut peids, mut pew) = (pt.b_router_logits.ptr, pt.b_exp_ids.ptr, pt.b_exp_weights.ptr);
                    pt.b_router_logits.zero(&engine.stream)?;
                    let router_sk = if b_i32 >= 256 { 1 } else { 4 };
                    launch_f16_splitk(&pt, engine, layer.ffn_gate_inp.ptr, pt.b_cur_f32.ptr, prlog, b_i32, 256, 2048, 257, 0, router_sk)?;
                    launch_f16_splitk(&pt, engine, layer.ffn_gate_inp_shexp.ptr, pt.b_cur_f32.ptr, prlog, b_i32, 1, 2048, 257, 256, 16)?;
                    pt.fn_router_top8_batch.launch((chunk_len as u32, 1, 1), (64, 1, 1), 0, &engine.stream, &mut [
                        &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                    ])?;
                    let (mut pecnt, mut peoff, mut pptok, mut ppk, mut ppwt, mut ba) = (
                        pt.b_exp_counts.ptr, pt.b_exp_offsets.ptr, pt.b_pair_tok.ptr, pt.b_pair_k.ptr, pt.b_pair_wt.ptr, b_i32
                    );
                    pt.fn_moe_groups.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                        &mut ba as *mut _ as *mut c_void,
                        &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                        &mut pptok as *mut _ as *mut c_void, &mut ppk as *mut _ as *mut c_void,
                        &mut ppwt as *mut _ as *mut c_void,
                    ])?;

                    let (mut wg_qs, mut wg_qh, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.qh_ptr, layer.ffn_gate_exps.scale_ptr);
                    let (mut wu_qs, mut wu_qh, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.qh_ptr, layer.ffn_up_exps.scale_ptr);
                    let (mut wd_qs, mut wd_qh, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.qh_ptr, layer.ffn_down_exps.scale_ptr);
                    let (mut wgsh_qs, mut wgsh_qh, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.qh_ptr, layer.ffn_gate_shexp.scale_ptr);
                    let (mut wush_qs, mut wush_qh, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.qh_ptr, layer.ffn_up_shexp.scale_ptr);
                    let (mut wdsh_qs, mut wdsh_qh, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.qh_ptr, layer.ffn_down_shexp.scale_ptr);
                    let (mut pqs2, mut pds2) = (pt.b_q8_qs.ptr, pt.b_q8_ds.ptr);
                    let (mut pmqs, mut pmds, mut pshqs, mut pshds) = (
                        pt.b_moe_mid_qs.ptr, pt.b_moe_mid_ds.ptr, pt.b_moe_sh_mid_qs.ptr, pt.b_moe_sh_mid_ds.ptr
                    );
                    let mut paccum = pt.b_moe_accum.ptr;
                    if let Some(ts) = t6 { let _ = engine.stream.synchronize(); t_prof[7] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let t7 = prof_mark();
                    if layer.ffn_gate_shexp.dtype == 5 {
                        pt.fn_shexp_gu_q5_batch.launch((16, gy_32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                            &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                            &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                        ])?;
                        if chunk_len >= 256 {
                            pt.fn_moe_gu_q5_batch_v3.launch((16, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wg_qs as *mut _ as *mut c_void, &mut wg_qh as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                                &mut wu_qs as *mut _ as *mut c_void, &mut wu_qh as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                                &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                                &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                                &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                                &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                                &mut pptok as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                                &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                            ])?;
                        } else {
                            let mut k_st = 0i32;
                            pt.fn_moe_gu_q5_tail8_batch.launch((16, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wg_qs as *mut _ as *mut c_void, &mut wg_qh as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                                &mut wu_qs as *mut _ as *mut c_void, &mut wu_qh as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                                &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                                &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                                &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                                &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                                &mut pptok as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                                &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                                &mut k_st as *mut _ as *mut c_void,
                            ])?;
                        }
                    } else {
                        pt.fn_shexp_gu_q4_batch.launch((16, gy_32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                            &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                            &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                        ])?;
                        pt.fn_moe_gu_q4_batch.launch((16, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wg_qs as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                            &mut wu_qs as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                            &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                            &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                            &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                            &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                            &mut pptok as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                            &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                        ])?;
                    }
                    if let Some(ts) = t7 { let _ = engine.stream.synchronize(); t_prof[8] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let mut paccum8 = pt.b_moe_accum_8.ptr;
                    let t8 = prof_mark();
                    if layer.ffn_down_shexp.dtype == 5 {
                        pt.fn_shexp_down_q5_batch.launch((64, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                            &mut pew as *mut _ as *mut c_void, &mut paccum as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                        ])?;
                        pt.fn_moe_down_q5_zero_atomic_batch.launch((64, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                            &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                            &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                            &mut pptok as *mut _ as *mut c_void, &mut ppk as *mut _ as *mut c_void,
                            &mut ppwt as *mut _ as *mut c_void,
                            &mut paccum8 as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        pt.fn_shexp_down_q4_batch.launch((64, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                            &mut pew as *mut _ as *mut c_void, &mut paccum as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                        ])?;
                        pt.fn_moe_down_accum_q4_batch.launch((64, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                            &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                            &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                            &mut pptok as *mut _ as *mut c_void, &mut ppwt as *mut _ as *mut c_void,
                            &mut paccum as *mut _ as *mut c_void,
                        ])?;
                    }
                    if let Some(ts) = t8 { let _ = engine.stream.synchronize(); t_prof[9] += ts.elapsed().as_secs_f64() * 1000.0; }
                    let mut pinj = pt.b_inject.ptr;
                    if layer.ffn_down_shexp.dtype == 5 {
                        pt.fn_hc_accum_to_res_v2_batch.launch((8, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut paccum as *mut _ as *mut c_void, &mut paccum8 as *mut _ as *mut c_void,
                            &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void,
                        ])?;
                    } else {
                        pt.fn_hc_accum_to_res_batch.launch((8, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut paccum as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                            &mut pr as *mut _ as *mut c_void,
                        ])?;
                    }
                }

                if is_last_chunk {
                    let src_last = pt.b_res_hc.ptr.add((chunk_len - 1) * 8192 * 4);
                    engine.d_res_hc.copy_from_device_ptr_async(src_last, 8192 * 4, &engine.stream)?;
                    engine.run_hc_mix(engine.out_hc_norm.ptr, &engine.out_hc_down, &engine.out_hc_up, false)?;
                    let (pc, pqs, pds, plog) = (
                        engine.d_cur_f32.ptr, engine.d_q8_qs.ptr, engine.d_q8_ds.ptr, engine.d_logits.ptr
                    );
                    engine.gemv_tb(&engine.out_weight, pc, pqs, pds, plog, 248320, 2048)?;
                    let (mut plog2, mut pout_id, mut pav, mut pai) = (
                        engine.d_logits.ptr, engine.d_sample_out.ptr, engine.d_argmax_val.ptr, engine.d_argmax_idx.ptr
                    );
                    engine.fn_argmax_s1.launch((60, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut plog2 as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
                    ])?;
                    engine.fn_argmax_s2.launch((1, 1, 1), (64, 1, 1), 0, &engine.stream, &mut [
                        &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pout_id as *mut _ as *mut c_void,
                    ])?;
                    engine.stream.synchronize()?;
                    if prof_on {
                        let sum_ms: f64 = t_prof.iter().sum();
                        println!(
                            "[prefill-profile {} tok] total_sec={:.1}ms | ple={:.1} hc_attn={:.1} gdn_proj={:.1} gdn_state={:.1} qsa_proj={:.1} qsa_attn={:.1} hc_ffn={:.1} router={:.1} moe_gu={:.1} moe_down={:.1}",
                            total, sum_ms, t_prof[0], t_prof[1], t_prof[2], t_prof[3], t_prof[4], t_prof[5], t_prof[6], t_prof[7], t_prof[8], t_prof[9]
                        );
                        println!(
                            "[qsa-sub {} tok] rope={:.1} idx_qk={:.1} idx_sc={:.1} idx_sel={:.1} flash+red={:.1}",
                            total, qsa_sub[0], qsa_sub[1], qsa_sub[2], qsa_sub[3], qsa_sub[4]
                        );
                    }
                    return Ok(Some(engine.d_sample_out.as_slice_mut::<i32>(1)[0]));
                }
            }
            Ok(None)
        })();
        engine.prefill_ctx = Some(pt);
        if let Some(tok) = res? {
            if slot_id == 0 { engine.rope_pos = rope_pos; } else { engine.extra_slots[slot_id - 1].rope_pos = rope_pos; }
            return Ok(tok);
        }
        off += chunk_len;
    }
    unreachable!()
}

fn write_buf_slice<W: Write>(
    w: &mut W,
    buf: &DeviceBuffer,
    bytes: usize,
    host: &mut Vec<u8>,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    host.resize(bytes, 0);
    buf.copy_to_host(&mut host[..bytes], stream)?;
    stream.synchronize()?;
    w.write_all(&host[..bytes])?;
    Ok(())
}

fn read_buf_slice<R: Read>(
    r: &mut R,
    buf: &DeviceBuffer,
    bytes: usize,
    host: &mut Vec<u8>,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    host.resize(bytes, 0);
    r.read_exact(&mut host[..bytes])?;
    buf.copy_from_host(&host[..bytes], stream)?;
    stream.synchronize()?;
    Ok(())
}

fn write_paged_buf_slice<W: Write>(
    w: &mut W,
    buf: &DeviceBuffer,
    slot_pages: &[i32],
    total_elems: usize,
    elem_per_page: usize,
    bytes_per_elem: usize,
    host: &mut Vec<u8>,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut rem = total_elems;
    for &p in slot_pages {
        if rem == 0 { break; }
        assert!(p >= 0, "write_paged_buf_slice: unallocated page");
        let take = rem.min(elem_per_page);
        let bytes = take * bytes_per_elem;
        let off = (p as usize) * elem_per_page * bytes_per_elem;
        host.resize(bytes, 0);
        buf.copy_to_host_at(&mut host[..bytes], off, stream)?;
        stream.synchronize()?;
        w.write_all(&host[..bytes])?;
        rem -= take;
    }
    Ok(())
}

fn read_paged_buf_slice<R: Read>(
    r: &mut R,
    buf: &DeviceBuffer,
    slot_pages: &[i32],
    total_elems: usize,
    elem_per_page: usize,
    bytes_per_elem: usize,
    host: &mut Vec<u8>,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut rem = total_elems;
    for &p in slot_pages {
        if rem == 0 { break; }
        assert!(p >= 0, "read_paged_buf_slice: unallocated page");
        let take = rem.min(elem_per_page);
        let bytes = take * bytes_per_elem;
        let off = (p as usize) * elem_per_page * bytes_per_elem;
        host.resize(bytes, 0);
        r.read_exact(&mut host[..bytes])?;
        buf.copy_from_host_at(&host[..bytes], off, stream)?;
        stream.synchronize()?;
        rem -= take;
    }
    Ok(())
}

pub fn save_context_snapshot_impl(
    engine: &Qwen4Engine,
    path: &Path,
    n_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    assert!(n_tokens <= engine.slot_max_ctx);
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, File::create(path)?);
    w.write_all(b"Q4SNAP01")?;
    w.write_all(&(n_tokens as u64).to_le_bytes())?;
    w.write_all(&engine.prev1.unwrap_or(-1).to_le_bytes())?;
    w.write_all(&engine.prev2.unwrap_or(-1).to_le_bytes())?;

    let mut host = Vec::<u8>::new();
    write_buf_slice(&mut w, &engine.ple_conv_hist, engine.ple_conv_hist.size, &mut host, &engine.stream)?;
    for s in &engine.ssm_conv_states {
        write_buf_slice(&mut w, s, s.size, &mut host, &engine.stream)?;
    }
    for m in &engine.ssm_m_states {
        write_buf_slice(&mut w, m, m.size, &mut host, &engine.stream)?;
    }
    let pages = &engine.slot_pages[0];
    for k in &engine.qsa_k_caches {
        write_paged_buf_slice(&mut w, k, pages, n_tokens, 256, 2 * 256 * 2, &mut host, &engine.stream)?;
    }
    for v in &engine.qsa_v_caches {
        write_paged_buf_slice(&mut w, v, pages, n_tokens, 256, 2 * 256 * 2, &mut host, &engine.stream)?;
    }
    for r in &engine.qsa_idx_k_rings {
        write_buf_slice(&mut w, r, r.size, &mut host, &engine.stream)?;
    }
    let n_pool = n_tokens / 4;
    for qs in &engine.qsa_idx_pool_qs {
        write_paged_buf_slice(&mut w, qs, pages, n_pool, 64, 4 * 8 * 4, &mut host, &engine.stream)?;
    }
    for d in &engine.qsa_idx_pool_d {
        write_paged_buf_slice(&mut w, d, pages, n_pool, 64, 4 * 2, &mut host, &engine.stream)?;
    }
    w.flush()?;
    Ok(())
}

pub fn load_context_snapshot_impl(
    engine: &mut Qwen4Engine,
    path: &Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut r = BufReader::with_capacity(8 * 1024 * 1024, File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != b"Q4SNAP01" {
        return Err("Invalid Q4 snapshot magic".into());
    }
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b8)?;
    let n_tokens = u64::from_le_bytes(b8) as usize;
    if n_tokens > engine.slot_max_ctx {
        return Err(format!("Snapshot n_tokens {} > max_ctx {}", n_tokens, engine.slot_max_ctx).into());
    }
    r.read_exact(&mut b4)?;
    let p1 = i32::from_le_bytes(b4);
    r.read_exact(&mut b4)?;
    let p2 = i32::from_le_bytes(b4);
    engine.free_slot_pages(0);
    engine.ensure_slot_pages_for_write(0, 0, n_tokens)?;
    engine.sync_page_table()?;
    engine.prev1 = if p1 >= 0 { Some(p1) } else { None };
    engine.prev2 = if p2 >= 0 { Some(p2) } else { None };

    let mut host = Vec::<u8>::new();
    read_buf_slice(&mut r, &engine.ple_conv_hist, engine.ple_conv_hist.size, &mut host, &engine.stream)?;
    for s in &engine.ssm_conv_states {
        read_buf_slice(&mut r, s, s.size, &mut host, &engine.stream)?;
    }
    for m in &engine.ssm_m_states {
        read_buf_slice(&mut r, m, m.size, &mut host, &engine.stream)?;
    }
    let pages = &engine.slot_pages[0];
    for k in &engine.qsa_k_caches {
        read_paged_buf_slice(&mut r, k, pages, n_tokens, 256, 2 * 256 * 2, &mut host, &engine.stream)?;
    }
    for v in &engine.qsa_v_caches {
        read_paged_buf_slice(&mut r, v, pages, n_tokens, 256, 2 * 256 * 2, &mut host, &engine.stream)?;
    }
    for kr in &engine.qsa_idx_k_rings {
        read_buf_slice(&mut r, kr, kr.size, &mut host, &engine.stream)?;
    }
    let n_pool = n_tokens / 4;
    for qs in &engine.qsa_idx_pool_qs {
        read_paged_buf_slice(&mut r, qs, pages, n_pool, 64, 4 * 8 * 4, &mut host, &engine.stream)?;
    }
    for d in &engine.qsa_idx_pool_d {
        read_paged_buf_slice(&mut r, d, pages, n_pool, 64, 4 * 2, &mut host, &engine.stream)?;
    }
    Ok(n_tokens)
}

#[derive(Clone)]
pub struct ContextSnapshotMem {
    pub n_tokens: usize,
    pub rope_pos: i32,
    pub prev1: Option<i32>,
    pub prev2: Option<i32>,
    pub pos_tyx_prefix: Vec<[i32; 3]>,
    pub ple_conv_hist: Vec<u8>,
    pub ssm_conv_states: Vec<Vec<u8>>,
    pub ssm_m_states: Vec<Vec<u8>>,
    pub qsa_k_caches: Vec<Vec<u8>>,
    pub qsa_v_caches: Vec<Vec<u8>>,
    pub qsa_idx_k_rings: Vec<Vec<u8>>,
    pub qsa_idx_pool_qs: Vec<Vec<u8>>,
    pub qsa_idx_pool_d: Vec<Vec<u8>>,
}

impl ContextSnapshotMem {
    pub fn byte_size(&self) -> usize {
        let sum_vecs = |vs: &[Vec<u8>]| vs.iter().map(|v| v.len()).sum::<usize>();
        self.pos_tyx_prefix.len() * std::mem::size_of::<[i32; 3]>()
            + self.ple_conv_hist.len()
            + sum_vecs(&self.ssm_conv_states)
            + sum_vecs(&self.ssm_m_states)
            + sum_vecs(&self.qsa_k_caches)
            + sum_vecs(&self.qsa_v_caches)
            + sum_vecs(&self.qsa_idx_k_rings)
            + sum_vecs(&self.qsa_idx_pool_qs)
            + sum_vecs(&self.qsa_idx_pool_d)
    }
}

fn copy_dev_offset_to_vec(
    buf: &DeviceBuffer,
    offset_bytes: usize,
    bytes: usize,
    stream: &mi50_hal::Stream,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut out = vec![0u8; bytes];
    if bytes > 0 {
        buf.copy_to_host_at(&mut out, offset_bytes, stream)?;
    }
    Ok(out)
}

fn copy_vec_to_dev_offset(
    src: &[u8],
    dst: &DeviceBuffer,
    offset_bytes: usize,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    if !src.is_empty() {
        dst.copy_from_host_at(src, offset_bytes, stream)?;
    }
    Ok(())
}

fn copy_dev_to_vec(
    buf: &DeviceBuffer,
    bytes: usize,
    stream: &mi50_hal::Stream,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut out = vec![0u8; bytes];
    if bytes > 0 {
        buf.copy_to_host(&mut out, stream)?;
    }
    Ok(out)
}

fn copy_vec_to_dev(
    src: &[u8],
    buf: &DeviceBuffer,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    if !src.is_empty() {
        buf.copy_from_host(src, stream)?;
    }
    Ok(())
}

fn copy_paged_dev_to_vec(
    buf: &DeviceBuffer,
    slot_pages: &[i32],
    total_elems: usize,
    elem_per_page: usize,
    bytes_per_elem: usize,
    stream: &mi50_hal::Stream,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut out = vec![0u8; total_elems * bytes_per_elem];
    let mut rem = total_elems;
    let mut dst_off = 0usize;
    for &p in slot_pages {
        if rem == 0 { break; }
        assert!(p >= 0, "copy_paged_dev_to_vec: unallocated page");
        let take = rem.min(elem_per_page);
        let bytes = take * bytes_per_elem;
        let src_off = (p as usize) * elem_per_page * bytes_per_elem;
        buf.copy_to_host_at(&mut out[dst_off..dst_off + bytes], src_off, stream)?;
        dst_off += bytes;
        rem -= take;
    }
    Ok(out)
}

fn copy_vec_to_paged_dev(
    src: &[u8],
    dst: &DeviceBuffer,
    slot_pages: &[i32],
    elem_per_page: usize,
    bytes_per_elem: usize,
    stream: &mi50_hal::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    let total_bytes = src.len();
    let page_bytes = elem_per_page * bytes_per_elem;
    let mut off = 0usize;
    for &p in slot_pages {
        if off >= total_bytes { break; }
        assert!(p >= 0, "copy_vec_to_paged_dev: unallocated page");
        let bytes = (total_bytes - off).min(page_bytes);
        let dst_off = (p as usize) * page_bytes;
        dst.copy_from_host_at(&src[off..off + bytes], dst_off, stream)?;
        off += bytes;
    }
    Ok(())
}

pub fn save_snapshot_mem_impl(
    engine: &Qwen4Engine,
    n_tokens: usize,
) -> Result<ContextSnapshotMem, Box<dyn std::error::Error>> {
    save_snapshot_mem_slot_impl(engine, 0, n_tokens)
}

pub fn save_snapshot_mem_slot_impl(
    engine: &Qwen4Engine,
    slot_id: usize,
    n_tokens: usize,
) -> Result<ContextSnapshotMem, Box<dyn std::error::Error>> {
    assert!(slot_id < engine.n_slots && n_tokens <= engine.slot_max_ctx);
    let stream = &engine.stream;
    let pages = &engine.slot_pages[slot_id];
    let (ple_ref, conv_refs, m_refs, kr_refs, rp, p1, p2, tyx_hist) = if slot_id == 0 {
        (
            &engine.ple_conv_hist, &engine.ssm_conv_states, &engine.ssm_m_states, &engine.qsa_idx_k_rings,
            engine.rope_pos, engine.prev1, engine.prev2, &engine.pos_tyx_history,
        )
    } else {
        let es = &engine.extra_slots[slot_id - 1];
        (
            &es.ple_conv_hist, &es.ssm_conv_states, &es.ssm_m_states, &es.qsa_idx_k_rings,
            es.rope_pos, es.prev1, es.prev2, &es.pos_tyx_history,
        )
    };
    let ple_conv_hist = copy_dev_to_vec(ple_ref, ple_ref.size, stream)?;
    let mut ssm_conv_states = Vec::with_capacity(conv_refs.len());
    for s in conv_refs {
        ssm_conv_states.push(copy_dev_to_vec(s, s.size, stream)?);
    }
    let mut ssm_m_states = Vec::with_capacity(m_refs.len());
    for m in m_refs {
        ssm_m_states.push(copy_dev_to_vec(m, m.size, stream)?);
    }
    let mut qsa_k_caches = Vec::with_capacity(engine.qsa_k_caches.len());
    for k in &engine.qsa_k_caches {
        qsa_k_caches.push(copy_paged_dev_to_vec(k, pages, n_tokens, 256, 2 * 256 * 2, stream)?);
    }
    let mut qsa_v_caches = Vec::with_capacity(engine.qsa_v_caches.len());
    for v in &engine.qsa_v_caches {
        qsa_v_caches.push(copy_paged_dev_to_vec(v, pages, n_tokens, 256, 2 * 256 * 2, stream)?);
    }
    let mut qsa_idx_k_rings = Vec::with_capacity(kr_refs.len());
    for kr in kr_refs {
        qsa_idx_k_rings.push(copy_dev_to_vec(kr, kr.size, stream)?);
    }
    let n_pool = n_tokens / 4;
    let mut qsa_idx_pool_qs = Vec::with_capacity(engine.qsa_idx_pool_qs.len());
    for qs in &engine.qsa_idx_pool_qs {
        qsa_idx_pool_qs.push(copy_paged_dev_to_vec(qs, pages, n_pool, 64, 4 * 8 * 4, stream)?);
    }
    let mut qsa_idx_pool_d = Vec::with_capacity(engine.qsa_idx_pool_d.len());
    for d in &engine.qsa_idx_pool_d {
        qsa_idx_pool_d.push(copy_paged_dev_to_vec(d, pages, n_pool, 64, 4 * 2, stream)?);
    }
    stream.synchronize()?;
    Ok(ContextSnapshotMem {
        n_tokens,
        rope_pos: rp,
        prev1: p1,
        prev2: p2,
        pos_tyx_prefix: tyx_hist[..n_tokens].to_vec(),
        ple_conv_hist,
        ssm_conv_states,
        ssm_m_states,
        qsa_k_caches,
        qsa_v_caches,
        qsa_idx_k_rings,
        qsa_idx_pool_qs,
        qsa_idx_pool_d,
    })
}

pub fn load_snapshot_mem_impl(
    engine: &mut Qwen4Engine,
    snap: &ContextSnapshotMem,
) -> Result<usize, Box<dyn std::error::Error>> {
    load_snapshot_mem_slot_impl(engine, 0, snap)
}

pub fn load_snapshot_mem_slot_impl(
    engine: &mut Qwen4Engine,
    slot_id: usize,
    snap: &ContextSnapshotMem,
) -> Result<usize, Box<dyn std::error::Error>> {
    assert!(slot_id < engine.n_slots);
    if snap.n_tokens > engine.slot_max_ctx {
        return Err(format!("Snapshot n_tokens {} > slot_max_ctx {}", snap.n_tokens, engine.slot_max_ctx).into());
    }
    engine.free_slot_pages(slot_id);
    engine.ensure_slot_pages_for_write(slot_id, 0, snap.n_tokens)?;
    engine.sync_page_table()?;
    let stream = &engine.stream;
    let pages = &engine.slot_pages[slot_id];

    if slot_id == 0 {
        engine.prev1 = snap.prev1;
        engine.prev2 = snap.prev2;
        engine.rope_pos = snap.rope_pos;
        engine.pos_tyx_history[..snap.n_tokens].copy_from_slice(&snap.pos_tyx_prefix);
        copy_vec_to_dev(&snap.ple_conv_hist, &engine.ple_conv_hist, stream)?;
        for (src, dst) in snap.ssm_conv_states.iter().zip(engine.ssm_conv_states.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
        for (src, dst) in snap.ssm_m_states.iter().zip(engine.ssm_m_states.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
        for (src, dst) in snap.qsa_idx_k_rings.iter().zip(engine.qsa_idx_k_rings.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
    } else {
        let es = &mut engine.extra_slots[slot_id - 1];
        es.prev1 = snap.prev1;
        es.prev2 = snap.prev2;
        es.rope_pos = snap.rope_pos;
        es.pos_tyx_history[..snap.n_tokens].copy_from_slice(&snap.pos_tyx_prefix);
        copy_vec_to_dev(&snap.ple_conv_hist, &es.ple_conv_hist, stream)?;
        for (src, dst) in snap.ssm_conv_states.iter().zip(es.ssm_conv_states.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
        for (src, dst) in snap.ssm_m_states.iter().zip(es.ssm_m_states.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
        for (src, dst) in snap.qsa_idx_k_rings.iter().zip(es.qsa_idx_k_rings.iter()) {
            copy_vec_to_dev(src, dst, stream)?;
        }
    }
    for (src, dst) in snap.qsa_k_caches.iter().zip(engine.qsa_k_caches.iter()) {
        copy_vec_to_paged_dev(src, dst, pages, 256, 2 * 256 * 2, stream)?;
    }
    for (src, dst) in snap.qsa_v_caches.iter().zip(engine.qsa_v_caches.iter()) {
        copy_vec_to_paged_dev(src, dst, pages, 256, 2 * 256 * 2, stream)?;
    }
    for (src, dst) in snap.qsa_idx_pool_qs.iter().zip(engine.qsa_idx_pool_qs.iter()) {
        copy_vec_to_paged_dev(src, dst, pages, 64, 4 * 8 * 4, stream)?;
    }
    for (src, dst) in snap.qsa_idx_pool_d.iter().zip(engine.qsa_idx_pool_d.iter()) {
        copy_vec_to_paged_dev(src, dst, pages, 64, 4 * 2, stream)?;
    }
    stream.synchronize()?;
    Ok(snap.n_tokens)
}

/// Clona lo stato completo di un prefisso da `src_slot` a `dst_slot` interamente Device-to-Device (VRAM -> VRAM),
/// evitando roundtrip su RAM host quando più agenti/richieste condividono il medesimo system prompt già caldo in GPU.
pub fn clone_slot_prefix_d2d_impl(
    engine: &mut Qwen4Engine,
    src_slot: usize,
    dst_slot: usize,
    n_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if src_slot == dst_slot {
        return Ok(());
    }
    assert!(
        src_slot < engine.n_slots && dst_slot < engine.n_slots,
        "Slot non validi per clone_slot_prefix_d2d: {} -> {} (n_slots={})",
        src_slot,
        dst_slot,
        engine.n_slots
    );
    if n_tokens > engine.slot_max_ctx {
        return Err(format!(
            "clone_slot_prefix_d2d: n_tokens {} > slot_max_ctx {}",
            n_tokens, engine.slot_max_ctx
        )
        .into());
    }

    let (src_rp, src_p1, src_p2, src_tyx) = {
        let stream = &engine.stream;
        let (src_ple, src_conv, src_m, src_kr, src_rp, src_p1, src_p2, src_tyx) = if src_slot == 0 {
            (
                &engine.ple_conv_hist,
                &engine.ssm_conv_states,
                &engine.ssm_m_states,
                &engine.qsa_idx_k_rings,
                engine.rope_pos,
                engine.prev1,
                engine.prev2,
                engine.pos_tyx_history[..n_tokens].to_vec(),
            )
        } else {
            let es = &engine.extra_slots[src_slot - 1];
            (
                &es.ple_conv_hist,
                &es.ssm_conv_states,
                &es.ssm_m_states,
                &es.qsa_idx_k_rings,
                es.rope_pos,
                es.prev1,
                es.prev2,
                es.pos_tyx_history[..n_tokens].to_vec(),
            )
        };

        let (dst_ple, dst_conv, dst_m, dst_kr) = if dst_slot == 0 {
            (
                &engine.ple_conv_hist,
                &engine.ssm_conv_states,
                &engine.ssm_m_states,
                &engine.qsa_idx_k_rings,
            )
        } else {
            let es = &engine.extra_slots[dst_slot - 1];
            (
                &es.ple_conv_hist,
                &es.ssm_conv_states,
                &es.ssm_m_states,
                &es.qsa_idx_k_rings,
            )
        };

        dst_ple.copy_from_device_async(src_ple, src_ple.size, stream)?;
        for (s, d) in src_conv.iter().zip(dst_conv.iter()) {
            d.copy_from_device_async(s, s.size, stream)?;
        }
        for (s, d) in src_m.iter().zip(dst_m.iter()) {
            d.copy_from_device_async(s, s.size, stream)?;
        }
        for (s, d) in src_kr.iter().zip(dst_kr.iter()) {
            d.copy_from_device_async(s, s.size, stream)?;
        }
        (src_rp, src_p1, src_p2, src_tyx)
    };

    // T11: Copy-on-Write (CoW) su page pool condiviso — ZERO copia D2D di KV cache o Pool Indexer!
    engine.free_slot_pages(dst_slot);
    let n_pages = (n_tokens + 255) / 256;
    for lp in 0..n_pages {
        let phys_p = engine.slot_pages[src_slot][lp];
        assert!(
            phys_p >= 0,
            "clone_slot_prefix_d2d: src_slot {} pagina {} non allocata per n_tokens {}",
            src_slot, lp, n_tokens
        );
        engine.slot_pages[dst_slot][lp] = phys_p;
        engine.page_refs[phys_p as usize] += 1;
        engine.page_table_dirty = true;
    }
    engine.sync_page_table()?;

    // Aggiornamento dei metadati posizionali CPU sullo slot destinazione
    if dst_slot == 0 {
        engine.rope_pos = src_rp;
        engine.prev1 = src_p1;
        engine.prev2 = src_p2;
        engine.pos_tyx_history[..n_tokens].copy_from_slice(&src_tyx);
    } else {
        let es = &mut engine.extra_slots[dst_slot - 1];
        es.rope_pos = src_rp;
        es.prev1 = src_p1;
        es.prev2 = src_p2;
        es.pos_tyx_history[..n_tokens].copy_from_slice(&src_tyx);
    }

    engine.stream.synchronize()?;
    Ok(())
}
