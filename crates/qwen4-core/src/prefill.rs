use mi50_hal::{DeviceBuffer, Function, Module, PinnedBuffer};
use qwen4_format::quants::dequantize_row;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::engine::{AttnBlock, Qwen4Engine, TensorBuf};

pub const PREFILL_MAX_CHUNK: usize = 512;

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
    pub fn_q5_gemm_tiled64_hc: Function,
    pub fn_q8_gemm_tiled: Function,
    pub fn_f16_gemm_tiled: Function,
    pub fn_f16_gemm_tiled64_splitk: Function,
    pub fn_ple_inject_batch: Function,
    pub fn_gdn_conv_batch: Function,
    pub fn_gdn_step_q8_batch: Function,
    pub fn_gdn_state_update_batch: Function,
    pub fn_gdn_out_norm_q8_batch: Function,
    pub fn_qsa_rope_batch: Function,
    pub fn_qsa_idx_q_batch: Function,
    pub fn_qsa_idx_k_pool_batch: Function,
    pub fn_qsa_rope_mrope_batch: Function,
    pub fn_qsa_idx_q_mrope_batch: Function,
    pub fn_qsa_idx_k_pool_mrope_batch: Function,
    pub fn_qsa_idx_score_batch: Function,
    pub fn_qsa_idx_select_batch: Function,
    pub fn_qsa_attn_split_batch: Function,
    pub fn_qsa_attn_reduce_batch: Function,
    pub fn_router_top8_batch: Function,
    pub fn_moe_groups: Function,
    pub fn_moe_gu_q4_batch: Function,
    pub fn_moe_down_q4_batch: Function,
    pub fn_shexp_gu_q4_batch: Function,
    pub fn_shexp_down_q4_batch: Function,
    pub fn_moe_down_accum_q4_batch: Function,
    pub fn_moe_gu_q5_batch: Function,
    pub fn_shexp_gu_q5_batch: Function,
    pub fn_shexp_down_q5_batch: Function,
    pub fn_moe_down_accum_q5_batch: Function,
    pub fn_hc_accum_to_res_batch: Function,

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
    pub b_part_m: DeviceBuffer,
    pub b_part_l: DeviceBuffer,
    pub b_part_acc: DeviceBuffer,
    pub b_router_logits: DeviceBuffer,
    pub b_exp_ids: DeviceBuffer,
    pub b_exp_weights: DeviceBuffer,
    pub b_exp_counts: DeviceBuffer,
    pub b_exp_offsets: DeviceBuffer,
    pub b_pair_tok: DeviceBuffer,
    pub b_pair_wt: DeviceBuffer,
    pub b_moe_mid_qs: DeviceBuffer,
    pub b_moe_mid_ds: DeviceBuffer,
    pub b_moe_sh_mid_qs: DeviceBuffer,
    pub b_moe_sh_mid_ds: DeviceBuffer,
    pub b_moe_accum: DeviceBuffer,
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
        let fn_q5_gemm_tiled64_hc = mod_pt.get_function("q5_soa_gemm_tiled64_sdot4_hc")?;
        let fn_q8_gemm_tiled = mod_pt.get_function("q8_soa_gemm_tiled_sdot4")?;
        let fn_f16_gemm_tiled = mod_pt.get_function("f16_gemm_tiled")?;
        let fn_f16_gemm_tiled64_splitk = mod_pt.get_function("f16_gemm_tiled64_splitk")?;
        let fn_ple_inject_batch = mod_pt.get_function("ple_inject_layer1_batch")?;
        let fn_gdn_conv_batch = mod_pt.get_function("gdn_conv_l2_norm_batch")?;
        let fn_gdn_step_q8_batch = mod_pt.get_function("gdn_state_step_q8_batch")?;
        let fn_gdn_state_update_batch = mod_pt.get_function("gdn_state_update_batch")?;
        let fn_gdn_out_norm_q8_batch = mod_pt.get_function("gdn_out_norm_q8_batch")?;
        let fn_qsa_rope_batch = mod_pt.get_function("qsa_qkv_rope_store_batch")?;
        let fn_qsa_idx_q_batch = mod_pt.get_function("qsa_indexer_q_prep_batch")?;
        let fn_qsa_idx_k_pool_batch = mod_pt.get_function("qsa_indexer_k_pool_batch")?;
        let fn_qsa_rope_mrope_batch = mod_pt.get_function("qsa_qkv_rope_store_mrope_batch")?;
        let fn_qsa_idx_q_mrope_batch = mod_pt.get_function("qsa_indexer_q_prep_mrope_batch")?;
        let fn_qsa_idx_k_pool_mrope_batch = mod_pt.get_function("qsa_indexer_k_pool_mrope_batch")?;
        let fn_qsa_idx_score_batch = mod_pt.get_function("qsa_indexer_score_blocks_batch")?;
        let fn_qsa_idx_select_batch = mod_pt.get_function("qsa_indexer_select_top2048_batch")?;
        let fn_qsa_attn_split_batch = mod_pt.get_function("qsa_flash_prefill_split_batch")?;
        let fn_qsa_attn_reduce_batch = mod_pt.get_function("qsa_flash_prefill_reduce_q8_batch")?;
        let fn_router_top8_batch = mod_pt.get_function("moe_router_top8_batch")?;
        let fn_moe_groups = mod_pt.get_function("moe_build_expert_groups")?;
        let fn_moe_gu_q4_batch = mod_pt.get_function("moe_gate_up_swiglu_q4_batch")?;
        let fn_moe_down_q4_batch = mod_pt.get_function("moe_down_hc_q4_batch")?;
        let fn_shexp_gu_q4_batch = mod_pt.get_function("shexp_gate_up_swiglu_q4_batch")?;
        let fn_shexp_down_q4_batch = mod_pt.get_function("shexp_down_q4_batch")?;
        let fn_moe_down_accum_q4_batch = mod_pt.get_function("moe_down_accum_q4_batch")?;
        let fn_moe_gu_q5_batch = mod_pt.get_function("moe_gate_up_swiglu_q5_batch")?;
        let fn_shexp_gu_q5_batch = mod_pt.get_function("shexp_gate_up_swiglu_q5_batch")?;
        let fn_shexp_down_q5_batch = mod_pt.get_function("shexp_down_q5_batch")?;
        let fn_moe_down_accum_q5_batch = mod_pt.get_function("moe_down_accum_q5_batch")?;
        let fn_hc_accum_to_res_batch = mod_pt.get_function("hc_accum_to_res_batch")?;
        std::mem::forget(mod_pt);

        let b = PREFILL_MAX_CHUNK;
        let max_blocks = (max_ctx + 3) / 4;

        Ok(Self {
            fn_embed_init_batch, fn_quant_batch, fn_hc_norm_batch, fn_hc_silu_up_mix_q4_batch,
            fn_hc_prep_silu_q8_batch, fn_hc_up_mix_q4_tiled64, fn_hc_up_mix_q5_tiled64,
            fn_hc_combine_batch, fn_q4_gemm_tiled, fn_q4_gemm_tiled64, fn_q4_gemm_tiled_hc,
            fn_q4_gemm_tiled64_hc, fn_q5_gemm_tiled64, fn_q5_gemm_tiled64_hc,
            fn_q8_gemm_tiled, fn_f16_gemm_tiled, fn_f16_gemm_tiled64_splitk,
            fn_ple_inject_batch, fn_gdn_conv_batch, fn_gdn_step_q8_batch,
            fn_gdn_state_update_batch, fn_gdn_out_norm_q8_batch,
            fn_qsa_rope_batch, fn_qsa_idx_q_batch, fn_qsa_idx_k_pool_batch,
            fn_qsa_rope_mrope_batch, fn_qsa_idx_q_mrope_batch, fn_qsa_idx_k_pool_mrope_batch,
            fn_qsa_idx_score_batch, fn_qsa_idx_select_batch, fn_qsa_attn_split_batch,
            fn_qsa_attn_reduce_batch, fn_router_top8_batch, fn_moe_groups,
            fn_moe_gu_q4_batch, fn_moe_down_q4_batch,
            fn_shexp_gu_q4_batch, fn_shexp_down_q4_batch,
            fn_moe_down_accum_q4_batch, fn_moe_gu_q5_batch,
            fn_shexp_gu_q5_batch, fn_shexp_down_q5_batch, fn_moe_down_accum_q5_batch,
            fn_hc_accum_to_res_batch,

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
            b_idx_scores: DeviceBuffer::alloc(b * max_blocks * 4)?,
            b_sel_idxs: DeviceBuffer::alloc(b * 2048 * 4)?,
            b_part_m: DeviceBuffer::alloc(b * 16 * 8 * 4)?,
            b_part_l: DeviceBuffer::alloc(b * 16 * 8 * 4)?,
            b_part_acc: DeviceBuffer::alloc(b * 16 * 8 * 256 * 4)?,
            b_router_logits: DeviceBuffer::alloc(b * 257 * 4)?,
            b_exp_ids: DeviceBuffer::alloc(b * 8 * 4)?,
            b_exp_weights: DeviceBuffer::alloc(b * 9 * 4)?,
            b_exp_counts: DeviceBuffer::alloc(256 * 4)?,
            b_exp_offsets: DeviceBuffer::alloc(256 * 4)?,
            b_pair_tok: DeviceBuffer::alloc(b * 8 * 4)?,
            b_pair_wt: DeviceBuffer::alloc(b * 8 * 4)?,
            b_moe_mid_qs: DeviceBuffer::alloc(b * 8 * 16 * 32)?,
            b_moe_mid_ds: DeviceBuffer::alloc(b * 8 * 16 * 4)?,
            b_moe_sh_mid_qs: DeviceBuffer::alloc(b * 16 * 32)?,
            b_moe_sh_mid_ds: DeviceBuffer::alloc(b * 16 * 4)?,
            b_moe_accum: DeviceBuffer::alloc(b * 2048 * 4)?,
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
        let f16_sk = if rows <= 512 && k >= 2048 { 8 } else { split_k };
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
        pt.fn_q5_gemm_tiled64.launch((gx, gy, split_k as u32), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pqs_w as *mut _ as *mut c_void, &mut pqh_w as *mut _ as *mut c_void,
            &mut pd_w as *mut _ as *mut c_void, &mut px_qs as *mut _ as *mut c_void,
            &mut px_ds as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void, &mut r_arg as *mut _ as *mut c_void,
            &mut kb_arg as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
        ])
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
        pt.fn_q5_gemm_tiled64_hc.launch((2048 / 32, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wqs as *mut _ as *mut c_void, &mut wqh as *mut _ as *mut c_void,
            &mut wdm as *mut _ as *mut c_void, &mut psqs as *mut _ as *mut c_void,
            &mut psds as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void, &mut kb as *mut _ as *mut c_void,
        ])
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
    enum FlatItem<'a> {
        Token(i32),
        Image(&'a [f32]),
    }

    let mut rope_pos = if start_pos == 0 {
        engine.rope_pos = 0;
        0
    } else {
        engine.rope_pos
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
            return engine.forward_token(t, start_pos);
        }
    }
    assert!(
        start_pos >= 0 && (start_pos as usize) + flat.len() <= engine.max_ctx,
        "prefill range [{}..{}) out of bounds for max_ctx {}",
        start_pos,
        start_pos as usize + flat.len(),
        engine.max_ctx
    );

    if engine.prefill_ctx.is_none() {
        engine.prefill_ctx = Some(PrefillContext::new(engine.max_ctx)?);
    }

    for (idx, &tyx) in tyx_all.iter().enumerate() {
        engine.pos_tyx_history[start_pos as usize + idx] = tyx;
    }

    let img_tok_id = engine.ple.image_token_id;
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
                    engine.ple.lookup_f32(ple_tok, engine.prev1, engine.prev2, &mut ple_slice[ti * 2048..(ti + 1) * 2048]);
                    engine.prev2 = engine.prev1;
                    engine.prev1 = Some(ple_tok);

                    let kvp = cur_pos + ti as i32;
                    let tyx = engine.pos_tyx_history[kvp as usize];
                    let b0 = engine.pos_tyx_history[(kvp & !3) as usize];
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

                for (il, layer) in engine.layers.iter().enumerate() {
                    if il == 1 {
                        let (mut pple, mut pqs, mut pds, mut nb64) = (
                            pt.b_ple_emb.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr, 64i32
                        );
                        pt.fn_quant_batch.launch((chunk_len as u32, 64 / 8, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut pple as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void,
                            &mut pds as *mut _ as *mut c_void, &mut nb64 as *mut _ as *mut c_void,
                        ])?;
                        pt.b_ple_key.zero(&engine.stream)?;
                        pt.b_ple_val.zero(&engine.stream)?;
                        launch_gemm_tiled(&pt, engine, &engine.ple_w.key, pple, pqs, pds, pt.b_ple_key.ptr, b_i32, 8192, 2048, 1)?;
                        launch_gemm_tiled(&pt, engine, &engine.ple_w.value, pple, pqs, pds, pt.b_ple_val.ptr, b_i32, 2048, 2048, 1)?;
                        let (mut pk, mut pv) = (pt.b_ple_key.ptr, pt.b_ple_val.ptr);
                        let (mut nk, mut nq, mut nc, mut cw, mut ch) = (
                            engine.ple_w.norm_key.ptr, engine.ple_w.norm_query.ptr,
                            engine.ple_w.norm_conv.ptr, engine.ple_w.conv1d.ptr, engine.ple_conv_hist.ptr,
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

                    let gy_64 = ((b_i32 + 63) / 64) as u32;
                    let (pc, pqs, pds) = (pt.b_cur_f32.ptr, pt.b_q8_qs.ptr, pt.b_q8_ds.ptr);
                    match &layer.attn {
                        AttnBlock::Ssm(ssm) => {
                            launch_gemm_tiled(&pt, engine, &ssm.qkv_gate, pc, pqs, pds, pt.b_qkv_12288.ptr, b_i32, 12288, 2048, 1)?;
                            pt.b_ba_64.zero(&engine.stream)?;
                            launch_gemm_tiled(&pt, engine, &ssm.beta_alpha, pc, pqs, pds, pt.b_ba_64.ptr, b_i32, 64, 2048, 1)?;
                            let (mut pqkv, mut pba) = (pt.b_qkv_12288.ptr, pt.b_ba_64.ptr);
                            let (mut cw, mut dt, mut sa, mut ch) = (
                                ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr, engine.ssm_conv_states[ssm_idx].ptr
                            );
                            let (mut pq, mut pk, mut pv, mut pb, mut pg) = (
                                pt.b_q_ssm.ptr, pt.b_k_ssm.ptr, pt.b_v_ssm.ptr, pt.b_beta.ptr, pt.b_gate.ptr
                            );
                            let (mut sp, mut ba) = (cur_pos, b_i32);
                            pt.fn_gdn_conv_batch.launch((64, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                                &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                                &mut pv as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void,
                            ])?;
                            let (mut sn, mut sm, mut psqs, mut psds) = (
                                ssm.ssm_norm.ptr, engine.ssm_m_states[ssm_idx].ptr, pt.b_ssm_qs.ptr, pt.b_ssm_ds.ptr
                            );
                            pt.fn_gdn_state_update_batch.launch((32, 4, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                                &mut pv as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                                &mut ba as *mut _ as *mut c_void, &mut pqkv as *mut _ as *mut c_void,
                            ])?;
                            pt.fn_gdn_out_norm_q8_batch.launch((32, chunk_len as u32, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            ])?;
                            launch_gemm_tiled64_hc_out(&pt, engine, &ssm.ssm_out, psqs, psds, pr, b_i32)?;
                            ssm_idx += 1;
                        }
                        AttnBlock::Qsa(qsa) => {
                            let qkv_proj = qsa.qkv_proj.as_ref().expect("prefill requires fused attn_qkv.weight (Pack v4)");
                            launch_gemm_tiled(&pt, engine, qkv_proj, pc, pqs, pds, pt.b_qkv_qsa.ptr, b_i32, 9216, 2048, 1)?;
                            let (mut pqkv, mut qnw, mut knw, mut sp, mut ptyx) = (
                                pt.b_qkv_qsa.ptr, qsa.q_norm.ptr, qsa.k_norm.ptr, cur_pos, pt.b_pos_tyx.ptr
                            );
                            let (mut pq, mut pg, mut pkc, mut pvc) = (
                                pt.b_q_qsa.ptr, pt.b_gate_qsa.ptr,
                                engine.qsa_k_caches[qsa_idx].ptr, engine.qsa_v_caches[qsa_idx].ptr
                            );
                            pt.fn_qsa_rope_mrope_batch.launch((18, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut pqkv as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                                &mut knw as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
                                &mut ptyx as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                                &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                            ])?;

                            // Indexer projections (F16 tiled64 + split-K or Q5/Q8 fallback)
                            pt.b_idx_q_512.zero(&engine.stream)?;
                            pt.b_idx_k_128.zero(&engine.stream)?;
                            launch_gemm_tiled(&pt, engine, &qsa.idx_q_proj, pc, pqs, pds, pt.b_idx_q_512.ptr, b_i32, 512, 2048, 1)?;
                            launch_gemm_tiled(&pt, engine, &qsa.idx_k_proj, pc, pqs, pds, pt.b_idx_k_128.ptr, b_i32, 128, 2048, 1)?;
                            let (mut piq, mut pik, mut iqnw, mut iknw) = (
                                pt.b_idx_q_512.ptr, pt.b_idx_k_128.ptr, qsa.idx_q_norm.ptr, qsa.idx_k_norm.ptr
                            );
                            let (mut piqqs, mut piqds) = (pt.b_idx_q_qs.ptr, pt.b_idx_q_ds.ptr);
                            pt.fn_qsa_idx_q_mrope_batch.launch((4, chunk_len as u32, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut piq as *mut _ as *mut c_void, &mut iqnw as *mut _ as *mut c_void,
                                &mut ptyx as *mut _ as *mut c_void,
                                &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                            ])?;
                            let (mut ba, mut pkring, mut ppqs, mut ppd, mut pblk0_tyx) = (
                                b_i32, engine.qsa_idx_k_rings[qsa_idx].ptr,
                                engine.qsa_idx_pool_qs[qsa_idx].ptr, engine.qsa_idx_pool_d[qsa_idx].ptr,
                                pt.b_pos_blk0_tyx.ptr
                            );
                            pt.fn_qsa_idx_k_pool_mrope_batch.launch((1, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                                &mut pik as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut pblk0_tyx as *mut _ as *mut c_void,
                                &mut ba as *mut _ as *mut c_void,
                                &mut pkring as *mut _ as *mut c_void, &mut ppqs as *mut _ as *mut c_void,
                                &mut ppd as *mut _ as *mut c_void,
                            ])?;

                            let mut sc_stride = pt.max_blocks as i32;
                            let mut pscores = pt.b_idx_scores.ptr;
                            if cur_pos + b_i32 - 1 >= 2048 {
                                let gy_sc = ((chunk_len + 15) / 16) as u32;
                                pt.fn_qsa_idx_score_batch.launch((120, gy_sc, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                    &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                                    &mut ppqs as *mut _ as *mut c_void, &mut ppd as *mut _ as *mut c_void,
                                    &mut sp as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
                                    &mut sc_stride as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                                ])?;
                            }
                            let mut psel = pt.b_sel_idxs.ptr;
                            pt.fn_qsa_idx_select_batch.launch((chunk_len as u32, 1, 1), (1024, 1, 1), 0, &engine.stream, &mut [
                                &mut pscores as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
                                &mut sc_stride as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                            ])?;

                            let (mut pm, mut pl, mut pacc) = (pt.b_part_m.ptr, pt.b_part_l.ptr, pt.b_part_acc.ptr);
                            pt.fn_qsa_attn_split_batch.launch((2, 8, chunk_len as u32), (512, 1, 1), 0, &engine.stream, &mut [
                                &mut pq as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                                &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                &mut pacc as *mut _ as *mut c_void,
                            ])?;
                            let (mut psqs, mut psds) = (pt.b_ssm_qs.ptr, pt.b_ssm_ds.ptr);
                            pt.fn_qsa_attn_reduce_batch.launch((16, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                &mut pacc as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                                &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                            ])?;
                            launch_gemm_tiled64_hc_out(&pt, engine, &qsa.out_proj, psqs, psds, pr, b_i32)?;
                            qsa_idx += 1;
                        }
                    }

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

                    // Router + MoE Batch
                    let gy_32 = ((b_i32 + 31) / 32) as u32;
                    let (mut prlog, mut peids, mut pew) = (pt.b_router_logits.ptr, pt.b_exp_ids.ptr, pt.b_exp_weights.ptr);
                    pt.b_router_logits.zero(&engine.stream)?;
                    launch_f16_splitk(&pt, engine, layer.ffn_gate_inp.ptr, pt.b_cur_f32.ptr, prlog, b_i32, 256, 2048, 257, 0, 4)?;
                    launch_f16_splitk(&pt, engine, layer.ffn_gate_inp_shexp.ptr, pt.b_cur_f32.ptr, prlog, b_i32, 1, 2048, 257, 256, 16)?;
                    pt.fn_router_top8_batch.launch((chunk_len as u32, 1, 1), (64, 1, 1), 0, &engine.stream, &mut [
                        &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                    ])?;
                    let (mut pecnt, mut peoff, mut pptok, mut ppwt, mut ba) = (
                        pt.b_exp_counts.ptr, pt.b_exp_offsets.ptr, pt.b_pair_tok.ptr, pt.b_pair_wt.ptr, b_i32
                    );
                    pt.fn_moe_groups.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                        &mut ba as *mut _ as *mut c_void,
                        &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                        &mut pptok as *mut _ as *mut c_void, &mut ppwt as *mut _ as *mut c_void,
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
                    if layer.ffn_gate_shexp.dtype == 5 {
                        pt.fn_shexp_gu_q5_batch.launch((16, gy_32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_qh as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                            &mut wush_qs as *mut _ as *mut c_void, &mut wush_qh as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                            &mut pqs2 as *mut _ as *mut c_void, &mut pds2 as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                        ])?;
                        pt.fn_moe_gu_q5_batch.launch((16, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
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
                    if layer.ffn_down_shexp.dtype == 5 {
                        pt.fn_shexp_down_q5_batch.launch((64, gy_64, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_qh as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                            &mut pshqs as *mut _ as *mut c_void, &mut pshds as *mut _ as *mut c_void,
                            &mut pew as *mut _ as *mut c_void, &mut paccum as *mut _ as *mut c_void,
                            &mut ba as *mut _ as *mut c_void,
                        ])?;
                        pt.fn_moe_down_accum_q5_batch.launch((64, 256, 1), (256, 1, 1), 0, &engine.stream, &mut [
                            &mut wd_qs as *mut _ as *mut c_void, &mut wd_qh as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                            &mut pmqs as *mut _ as *mut c_void, &mut pmds as *mut _ as *mut c_void,
                            &mut pecnt as *mut _ as *mut c_void, &mut peoff as *mut _ as *mut c_void,
                            &mut pptok as *mut _ as *mut c_void, &mut ppwt as *mut _ as *mut c_void,
                            &mut paccum as *mut _ as *mut c_void,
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
                    let mut pinj = pt.b_inject.ptr;
                    pt.fn_hc_accum_to_res_batch.launch((8, chunk_len as u32, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut paccum as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
                        &mut pr as *mut _ as *mut c_void,
                    ])?;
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
                    return Ok(Some(engine.d_sample_out.as_slice_mut::<i32>(1)[0]));
                }
            }
            Ok(None)
        })();
        engine.prefill_ctx = Some(pt);
        if let Some(tok) = res? {
            engine.rope_pos = rope_pos;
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

pub fn save_context_snapshot_impl(
    engine: &Qwen4Engine,
    path: &Path,
    n_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    assert!(n_tokens <= engine.max_ctx);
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
    let kv_bytes = n_tokens * 2 * 256 * 2;
    for k in &engine.qsa_k_caches {
        write_buf_slice(&mut w, k, kv_bytes, &mut host, &engine.stream)?;
    }
    for v in &engine.qsa_v_caches {
        write_buf_slice(&mut w, v, kv_bytes, &mut host, &engine.stream)?;
    }
    for r in &engine.qsa_idx_k_rings {
        write_buf_slice(&mut w, r, r.size, &mut host, &engine.stream)?;
    }
    let n_pool = n_tokens / 4;
    let pool_qs_bytes = n_pool * 4 * 8 * 4;
    let pool_d_bytes = n_pool * 4 * 2;
    for qs in &engine.qsa_idx_pool_qs {
        write_buf_slice(&mut w, qs, pool_qs_bytes, &mut host, &engine.stream)?;
    }
    for d in &engine.qsa_idx_pool_d {
        write_buf_slice(&mut w, d, pool_d_bytes, &mut host, &engine.stream)?;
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
    if n_tokens > engine.max_ctx {
        return Err(format!("Snapshot n_tokens {} > max_ctx {}", n_tokens, engine.max_ctx).into());
    }
    r.read_exact(&mut b4)?;
    let p1 = i32::from_le_bytes(b4);
    r.read_exact(&mut b4)?;
    let p2 = i32::from_le_bytes(b4);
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
    let kv_bytes = n_tokens * 2 * 256 * 2;
    for k in &engine.qsa_k_caches {
        read_buf_slice(&mut r, k, kv_bytes, &mut host, &engine.stream)?;
    }
    for v in &engine.qsa_v_caches {
        read_buf_slice(&mut r, v, kv_bytes, &mut host, &engine.stream)?;
    }
    for kr in &engine.qsa_idx_k_rings {
        read_buf_slice(&mut r, kr, kr.size, &mut host, &engine.stream)?;
    }
    let n_pool = n_tokens / 4;
    let pool_qs_bytes = n_pool * 4 * 8 * 4;
    let pool_d_bytes = n_pool * 4 * 2;
    for qs in &engine.qsa_idx_pool_qs {
        read_buf_slice(&mut r, qs, pool_qs_bytes, &mut host, &engine.stream)?;
    }
    for d in &engine.qsa_idx_pool_d {
        read_buf_slice(&mut r, d, pool_d_bytes, &mut host, &engine.stream)?;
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

pub fn save_snapshot_mem_impl(
    engine: &Qwen4Engine,
    n_tokens: usize,
) -> Result<ContextSnapshotMem, Box<dyn std::error::Error>> {
    assert!(n_tokens <= engine.max_ctx);
    let stream = &engine.stream;
    let ple_conv_hist = copy_dev_to_vec(&engine.ple_conv_hist, engine.ple_conv_hist.size, stream)?;
    let mut ssm_conv_states = Vec::with_capacity(engine.ssm_conv_states.len());
    for s in &engine.ssm_conv_states {
        ssm_conv_states.push(copy_dev_to_vec(s, s.size, stream)?);
    }
    let mut ssm_m_states = Vec::with_capacity(engine.ssm_m_states.len());
    for m in &engine.ssm_m_states {
        ssm_m_states.push(copy_dev_to_vec(m, m.size, stream)?);
    }
    let kv_bytes = n_tokens * 2 * 256 * 2;
    let mut qsa_k_caches = Vec::with_capacity(engine.qsa_k_caches.len());
    for k in &engine.qsa_k_caches {
        qsa_k_caches.push(copy_dev_to_vec(k, kv_bytes, stream)?);
    }
    let mut qsa_v_caches = Vec::with_capacity(engine.qsa_v_caches.len());
    for v in &engine.qsa_v_caches {
        qsa_v_caches.push(copy_dev_to_vec(v, kv_bytes, stream)?);
    }
    let mut qsa_idx_k_rings = Vec::with_capacity(engine.qsa_idx_k_rings.len());
    for r in &engine.qsa_idx_k_rings {
        qsa_idx_k_rings.push(copy_dev_to_vec(r, r.size, stream)?);
    }
    let n_pool = n_tokens / 4;
    let pool_qs_bytes = n_pool * 4 * 8 * 4;
    let pool_d_bytes = n_pool * 4 * 2;
    let mut qsa_idx_pool_qs = Vec::with_capacity(engine.qsa_idx_pool_qs.len());
    for qs in &engine.qsa_idx_pool_qs {
        qsa_idx_pool_qs.push(copy_dev_to_vec(qs, pool_qs_bytes, stream)?);
    }
    let mut qsa_idx_pool_d = Vec::with_capacity(engine.qsa_idx_pool_d.len());
    for d in &engine.qsa_idx_pool_d {
        qsa_idx_pool_d.push(copy_dev_to_vec(d, pool_d_bytes, stream)?);
    }
    stream.synchronize()?;
    Ok(ContextSnapshotMem {
        n_tokens,
        rope_pos: engine.rope_pos,
        prev1: engine.prev1,
        prev2: engine.prev2,
        pos_tyx_prefix: engine.pos_tyx_history[..n_tokens].to_vec(),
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
    if snap.n_tokens > engine.max_ctx {
        return Err(format!("Snapshot n_tokens {} > max_ctx {}", snap.n_tokens, engine.max_ctx).into());
    }
    let stream = &engine.stream;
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
    for (src, dst) in snap.qsa_k_caches.iter().zip(engine.qsa_k_caches.iter()) {
        copy_vec_to_dev(src, dst, stream)?;
    }
    for (src, dst) in snap.qsa_v_caches.iter().zip(engine.qsa_v_caches.iter()) {
        copy_vec_to_dev(src, dst, stream)?;
    }
    for (src, dst) in snap.qsa_idx_k_rings.iter().zip(engine.qsa_idx_k_rings.iter()) {
        copy_vec_to_dev(src, dst, stream)?;
    }
    for (src, dst) in snap.qsa_idx_pool_qs.iter().zip(engine.qsa_idx_pool_qs.iter()) {
        copy_vec_to_dev(src, dst, stream)?;
    }
    for (src, dst) in snap.qsa_idx_pool_d.iter().zip(engine.qsa_idx_pool_d.iter()) {
        copy_vec_to_dev(src, dst, stream)?;
    }
    stream.synchronize()?;
    Ok(snap.n_tokens)
}
