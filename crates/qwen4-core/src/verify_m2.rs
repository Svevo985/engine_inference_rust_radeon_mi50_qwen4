use mi50_hal::{DeviceBuffer, Function, GraphExec, Module, PinnedBuffer};
use qwen4_format::quants::dequantize_row;
use std::ffi::c_void;

use crate::engine::{AttnBlock, Qwen4Engine, TensorBuf};

/// Workspace e GraphExec per la verifica batched M = 2 (Speculative Decoding K = 1) su v4 + 200K.
pub struct VerifyM2 {
    pub d_emb_2: DeviceBuffer,
    pub d_ple_2: DeviceBuffer,
    pub d_res_hc_2: DeviceBuffer,
    pub d_xn_2: DeviceBuffer,
    pub d_xn_qs_2: DeviceBuffer,
    pub d_xn_ds_2: DeviceBuffer,
    pub d_raw_260_2: DeviceBuffer,
    pub d_cur_2: DeviceBuffer,
    pub d_q8_qs_2: DeviceBuffer,
    pub d_q8_ds_2: DeviceBuffer,
    pub d_inject_2: DeviceBuffer,
    pub d_qkv_2: DeviceBuffer,
    pub d_ba_2: DeviceBuffer,
    pub d_q_ssm_2: DeviceBuffer,
    pub d_k_ssm_2: DeviceBuffer,
    pub d_v_ssm_2: DeviceBuffer,
    pub d_beta_2: DeviceBuffer,
    pub d_gate_2: DeviceBuffer,
    pub d_ssm_qs_2: DeviceBuffer,
    pub d_ssm_ds_2: DeviceBuffer,
    pub d_qkv_qsa_2: DeviceBuffer,
    pub d_k_raw_2: DeviceBuffer,
    pub d_v_raw_2: DeviceBuffer,
    pub d_idx_q_512_2: DeviceBuffer,
    pub d_idx_k_128_2: DeviceBuffer,
    pub d_idx_q_qs_2: DeviceBuffer,
    pub d_idx_q_ds_2: DeviceBuffer,
    pub d_idx_scores_2: DeviceBuffer,
    pub d_idx_hist_2: DeviceBuffer,
    pub d_idx_cand_u_2: DeviceBuffer,
    pub d_idx_cand_b_2: DeviceBuffer,
    pub d_idx_cand_cnt_2: DeviceBuffer,
    pub d_sel_idxs_2: DeviceBuffer,
    pub d_q_qsa_2: DeviceBuffer,
    pub d_gate_qsa_2: DeviceBuffer,
    pub d_part_m_2: DeviceBuffer,
    pub d_part_l_2: DeviceBuffer,
    pub d_part_acc_2: DeviceBuffer,
    pub d_router_logits_2: DeviceBuffer,
    pub d_exp_ids_2: DeviceBuffer,
    pub d_exp_w_2: DeviceBuffer,
    pub d_u_eids: DeviceBuffer,
    pub d_u_slot0: DeviceBuffer,
    pub d_u_slot1: DeviceBuffer,
    pub d_u_w0: DeviceBuffer,
    pub d_u_w1: DeviceBuffer,
    pub d_moe_mid_qs_2: DeviceBuffer,
    pub d_moe_mid_ds_2: DeviceBuffer,
    pub d_logits_2: DeviceBuffer,
    pub d_argmax_val_2: DeviceBuffer,
    pub d_argmax_idx_2: DeviceBuffer,
    pub d_state_m2: DeviceBuffer,
    pub d_out_ids_2: PinnedBuffer,
    h_emb_2: PinnedBuffer,
    h_ple_2: PinnedBuffer,
    h_state_m2: PinnedBuffer,
    max_blocks: usize,

    // Backup per warmup pre-timing
    pub ssm_m_backups: Vec<DeviceBuffer>,
    pub ssm_conv_backups: Vec<DeviceBuffer>,
    pub ple_hist_backup: DeviceBuffer,
    pub idx_kring_backups: Vec<DeviceBuffer>,

    // Snapshot post m=0 per rollback DtoD O(1) (zero replay su reject)
    pub ssm_m_snap0: Vec<DeviceBuffer>,
    pub ssm_conv_snap0: Vec<DeviceBuffer>,
    pub ple_hist_snap0: DeviceBuffer,
    pub idx_kring_snap0: Vec<DeviceBuffer>,

    fn_embed_m2: Function,
    fn_hc_norm_m2: Function,
    fn_q4_5row_m2: Function,
    fn_q4_5row_k64_m2: Function,
    fn_hc_up_mix_m2: Function,
    fn_q4_hc_lds_m2: Function,
    fn_f16_m2: Function,
    fn_gdn_conv_m2: Function,
    fn_gdn_step_q8_m2: Function,
    fn_qsa_rope_m2: Function,
    fn_qsa_idx_prep_m2: Function,
    fn_qsa_idx_score_m2: Function,
    fn_qsa_idx_filter_m2: Function,
    fn_qsa_idx_top_m2: Function,
    fn_qsa_split_m2: Function,
    fn_qsa_reduce_q8_m2: Function,
    fn_router_gemv_m2: Function,
    fn_router_union_m2: Function,
    fn_moe_gu_m2: Function,
    fn_moe_down_m2: Function,
    fn_argmax_s1_m2: Function,
    fn_argmax_s2_m2: Function,
    graph_m2: Option<GraphExec>,
    rollback_graph: Option<GraphExec>,
}

impl VerifyM2 {
    pub fn new(engine: &Qwen4Engine) -> mi50_hal::Result<Self> {
        let mod_m2 = Module::load_bytes(mi50_hal::VERIFY_M2_HSACO)?;
        let fn_embed_m2 = mod_m2.get_function("embed_init_hc_m2")?;
        let fn_hc_norm_m2 = mod_m2.get_function("hc_rms_norm_q8_m2")?;
        let fn_q4_5row_m2 = mod_m2.get_function("q4_soa_gemv_5row_m2")?;
        let fn_q4_5row_k64_m2 = mod_m2.get_function("q4_soa_gemv_5row_k64_m2")?;
        let fn_hc_up_mix_m2 = mod_m2.get_function("hc_fused_silu_up_mix_q4_m2")?;
        let fn_q4_hc_lds_m2 = mod_m2.get_function("q4_soa_gemv_sdot4_hc_lds_m2")?;
        let fn_f16_m2 = mod_m2.get_function("f16_gemv_m2")?;
        let fn_gdn_conv_m2 = mod_m2.get_function("gdn_conv_l2_norm_m2")?;
        let fn_gdn_step_q8_m2 = mod_m2.get_function("gdn_state_step_q8_m2")?;
        let fn_qsa_rope_m2 = mod_m2.get_function("qsa_qkv_rope_store_m2")?;
        let fn_qsa_idx_prep_m2 = mod_m2.get_function("qsa_indexer_prep_m2")?;
        let fn_qsa_idx_score_m2 = mod_m2.get_function("qsa_indexer_score_blocks_m2")?;
        let fn_qsa_idx_filter_m2 = mod_m2.get_function("qsa_indexer_cand_filter_m2")?;
        let fn_qsa_idx_top_m2 = mod_m2.get_function("qsa_indexer_select_top2048_m2")?;
        let fn_qsa_split_m2 = mod_m2.get_function("qsa_flash_decode_split_m2")?;
        let fn_qsa_reduce_q8_m2 = mod_m2.get_function("qsa_flash_decode_reduce_q8_m2")?;
        let fn_router_gemv_m2 = mod_m2.get_function("moe_router_gemv_f16_m2")?;
        let fn_router_union_m2 = mod_m2.get_function("moe_router_top8_union_m2")?;
        let fn_moe_gu_m2 = mod_m2.get_function("moe_gate_up_swiglu_q4_m2")?;
        let fn_moe_down_m2 = mod_m2.get_function("moe_down_sdot4_hc_q4_m2")?;
        let fn_argmax_s1_m2 = mod_m2.get_function("gpu_argmax_stage1_m2")?;
        let fn_argmax_s2_m2 = mod_m2.get_function("gpu_argmax_stage2_m2")?;
        std::mem::forget(mod_m2);

        let max_blocks = (engine.max_ctx + 3) / 4;
        let d_idx_hist_2 = DeviceBuffer::alloc(2 * 1024 * 4)?;
        let d_idx_cand_cnt_2 = DeviceBuffer::alloc(2 * 4)?;
        d_idx_hist_2.zero(&engine.stream)?;
        d_idx_cand_cnt_2.zero(&engine.stream)?;

        let mut ssm_m_backups = Vec::with_capacity(engine.ssm_m_states.len());
        let mut ssm_m_snap0 = Vec::with_capacity(engine.ssm_m_states.len());
        for m in &engine.ssm_m_states {
            ssm_m_backups.push(DeviceBuffer::alloc(m.size)?);
            ssm_m_snap0.push(DeviceBuffer::alloc(m.size)?);
        }
        let mut ssm_conv_backups = Vec::with_capacity(engine.ssm_conv_states.len());
        let mut ssm_conv_snap0 = Vec::with_capacity(engine.ssm_conv_states.len());
        for c in &engine.ssm_conv_states {
            ssm_conv_backups.push(DeviceBuffer::alloc(c.size)?);
            ssm_conv_snap0.push(DeviceBuffer::alloc(c.size)?);
        }
        let mut idx_kring_backups = Vec::with_capacity(engine.qsa_idx_k_rings.len());
        let mut idx_kring_snap0 = Vec::with_capacity(engine.qsa_idx_k_rings.len());
        for kr in &engine.qsa_idx_k_rings {
            idx_kring_backups.push(DeviceBuffer::alloc(kr.size)?);
            idx_kring_snap0.push(DeviceBuffer::alloc(kr.size)?);
        }

        Ok(Self {
            d_emb_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_ple_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_res_hc_2: DeviceBuffer::alloc(2 * 8192 * 4)?,
            d_xn_2: DeviceBuffer::alloc(2 * 8192 * 4)?,
            d_xn_qs_2: DeviceBuffer::alloc(2 * 256 * 32)?,
            d_xn_ds_2: DeviceBuffer::alloc(2 * 256 * 4)?,
            d_raw_260_2: DeviceBuffer::alloc(2 * 260 * 4)?,
            d_cur_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_q8_qs_2: DeviceBuffer::alloc(2 * 64 * 32)?,
            d_q8_ds_2: DeviceBuffer::alloc(2 * 64 * 4)?,
            d_inject_2: DeviceBuffer::alloc(2 * 4 * 4)?,
            d_qkv_2: DeviceBuffer::alloc(2 * 12288 * 4)?,
            d_ba_2: DeviceBuffer::alloc(2 * 64 * 4)?,
            d_q_ssm_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_k_ssm_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_v_ssm_2: DeviceBuffer::alloc(2 * 4096 * 4)?,
            d_beta_2: DeviceBuffer::alloc(2 * 32 * 4)?,
            d_gate_2: DeviceBuffer::alloc(2 * 32 * 4)?,
            d_ssm_qs_2: DeviceBuffer::alloc(2 * 128 * 32)?,
            d_ssm_ds_2: DeviceBuffer::alloc(2 * 128 * 4)?,
            d_qkv_qsa_2: DeviceBuffer::alloc(2 * 9216 * 4)?,
            d_k_raw_2: DeviceBuffer::alloc(2 * 512 * 4)?,
            d_v_raw_2: DeviceBuffer::alloc(2 * 512 * 4)?,
            d_idx_q_512_2: DeviceBuffer::alloc(2 * 512 * 4)?,
            d_idx_k_128_2: DeviceBuffer::alloc(2 * 128 * 4)?,
            d_idx_q_qs_2: DeviceBuffer::alloc(2 * 16 * 32)?,
            d_idx_q_ds_2: DeviceBuffer::alloc(2 * 16 * 4)?,
            d_idx_scores_2: DeviceBuffer::alloc(2 * max_blocks * 4)?,
            d_idx_hist_2,
            d_idx_cand_u_2: DeviceBuffer::alloc(2 * 16384 * 4)?,
            d_idx_cand_b_2: DeviceBuffer::alloc(2 * 16384 * 4)?,
            d_idx_cand_cnt_2,
            d_sel_idxs_2: DeviceBuffer::alloc(2 * 2048 * 4)?,
            d_q_qsa_2: DeviceBuffer::alloc(2 * 4096 * 4)?,
            d_gate_qsa_2: DeviceBuffer::alloc(2 * 4096 * 4)?,
            d_part_m_2: DeviceBuffer::alloc(2 * 16 * 32 * 4)?,
            d_part_l_2: DeviceBuffer::alloc(2 * 16 * 32 * 4)?,
            d_part_acc_2: DeviceBuffer::alloc(2 * 16 * 32 * 256 * 4)?,
            d_router_logits_2: DeviceBuffer::alloc(2 * 257 * 4)?,
            d_exp_ids_2: DeviceBuffer::alloc(2 * 8 * 4)?,
            d_exp_w_2: DeviceBuffer::alloc(2 * 9 * 4)?,
            d_u_eids: DeviceBuffer::alloc(16 * 4)?,
            d_u_slot0: DeviceBuffer::alloc(16 * 4)?,
            d_u_slot1: DeviceBuffer::alloc(16 * 4)?,
            d_u_w0: DeviceBuffer::alloc(16 * 4)?,
            d_u_w1: DeviceBuffer::alloc(16 * 4)?,
            d_moe_mid_qs_2: DeviceBuffer::alloc(2 * 144 * 32)?,
            d_moe_mid_ds_2: DeviceBuffer::alloc(2 * 144 * 4)?,
            d_logits_2: DeviceBuffer::alloc(2 * 248320 * 4)?,
            d_argmax_val_2: DeviceBuffer::alloc(2 * 60 * 4)?,
            d_argmax_idx_2: DeviceBuffer::alloc(2 * 60 * 4)?,
            d_state_m2: DeviceBuffer::alloc(5 * 4)?,
            d_out_ids_2: PinnedBuffer::alloc(2 * 4)?,
            h_emb_2: PinnedBuffer::alloc(2 * 2048 * 4)?,
            h_ple_2: PinnedBuffer::alloc(2 * 2048 * 4)?,
            h_state_m2: PinnedBuffer::alloc(5 * 4)?,
            max_blocks,
            ssm_m_backups,
            ssm_conv_backups,
            ple_hist_backup: DeviceBuffer::alloc(engine.ple_conv_hist.size)?,
            idx_kring_backups,
            ssm_m_snap0,
            ssm_conv_snap0,
            ple_hist_snap0: DeviceBuffer::alloc(engine.ple_conv_hist.size)?,
            idx_kring_snap0,
            fn_embed_m2, fn_hc_norm_m2, fn_q4_5row_m2, fn_q4_5row_k64_m2, fn_hc_up_mix_m2,
            fn_q4_hc_lds_m2, fn_f16_m2, fn_gdn_conv_m2, fn_gdn_step_q8_m2,
            fn_qsa_rope_m2, fn_qsa_idx_prep_m2, fn_qsa_idx_score_m2, fn_qsa_idx_filter_m2, fn_qsa_idx_top_m2,
            fn_qsa_split_m2, fn_qsa_reduce_q8_m2, fn_router_gemv_m2, fn_router_union_m2,
            fn_moe_gu_m2, fn_moe_down_m2, fn_argmax_s1_m2, fn_argmax_s2_m2,
            graph_m2: None,
            rollback_graph: None,
        })
    }

    pub fn reset_state(&self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        self.d_idx_hist_2.zero(&engine.stream)?;
        self.d_idx_cand_cnt_2.zero(&engine.stream)?;
        engine.stream.synchronize()?;
        Ok(())
    }

    pub fn snapshot_states(&self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        for (dst, src) in self.ssm_m_backups.iter().zip(engine.ssm_m_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (dst, src) in self.ssm_conv_backups.iter().zip(engine.ssm_conv_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (dst, src) in self.idx_kring_backups.iter().zip(engine.qsa_idx_k_rings.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        self.ple_hist_backup.copy_from_device_async(&engine.ple_conv_hist, engine.ple_conv_hist.size, &engine.stream)?;
        Ok(())
    }

    pub fn restore_backup(&self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        for (src, dst) in self.ssm_m_backups.iter().zip(engine.ssm_m_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (src, dst) in self.ssm_conv_backups.iter().zip(engine.ssm_conv_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (src, dst) in self.idx_kring_backups.iter().zip(engine.qsa_idx_k_rings.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        engine.ple_conv_hist.copy_from_device_async(&self.ple_hist_backup, engine.ple_conv_hist.size, &engine.stream)?;
        engine.stream.synchronize()?;
        Ok(())
    }

    fn encode_rollback_snap0(&self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        for (src, dst) in self.ssm_m_snap0.iter().zip(engine.ssm_m_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (src, dst) in self.ssm_conv_snap0.iter().zip(engine.ssm_conv_states.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        for (src, dst) in self.idx_kring_snap0.iter().zip(engine.qsa_idx_k_rings.iter()) {
            dst.copy_from_device_async(src, src.size, &engine.stream)?;
        }
        engine.ple_conv_hist.copy_from_device_async(&self.ple_hist_snap0, engine.ple_conv_hist.size, &engine.stream)?;
        Ok(())
    }

    pub fn restore_after_token_0(&mut self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        if self.rollback_graph.is_none() {
            engine.stream.synchronize()?;
            let exec = GraphExec::capture(&engine.stream, || self.encode_rollback_snap0(engine))?;
            self.rollback_graph = Some(exec);
        }
        self.rollback_graph.as_ref().unwrap().launch(&engine.stream)
    }

    unsafe fn run_hc_mix_m2(&self, engine: &Qwen4Engine, wn_ptr: *mut c_void, wdi: &TensorBuf, wup: &TensorBuf, has_inject: bool) -> mi50_hal::Result<()> {
        debug_assert_eq!(wdi.dtype, 4, "VerifyM2 requires Q4SoA v4 weights for hc_down");
        debug_assert_eq!(wup.dtype, 4, "VerifyM2 requires Q4SoA v4 weights for hc_up");

        let (mut pr, mut wn, mut pxn, mut pxqs, mut pxds) = (
            self.d_res_hc_2.ptr, wn_ptr, self.d_xn_2.ptr, self.d_xn_qs_2.ptr, self.d_xn_ds_2.ptr
        );
        self.fn_hc_norm_m2.launch((4, 2, 1), (512, 1, 1), 0, &engine.stream, &mut [
            &mut pr as *mut _ as *mut c_void, &mut wn as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void, &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
        ])?;

        let mut rows_di: i32 = if has_inject { 260 } else { 256 };
        let (mut wdi_qs, mut wdi_dm, mut praw, mut kb256) = (wdi.qs_ptr, wdi.scale_ptr, self.d_raw_260_2.ptr, 256i32);
        let gx_di = ((rows_di as u32) + 4) / 5;
        self.fn_q4_5row_m2.launch((gx_di, 1, 1), (320, 1, 1), 0, &engine.stream, &mut [
            &mut wdi_qs as *mut _ as *mut c_void, &mut wdi_dm as *mut _ as *mut c_void,
            &mut pxqs as *mut _ as *mut c_void, &mut pxds as *mut _ as *mut c_void,
            &mut praw as *mut _ as *mut c_void, &mut rows_di as *mut _ as *mut c_void, &mut kb256 as *mut _ as *mut c_void,
        ])?;

        let mut pinj = if has_inject { self.d_inject_2.ptr } else { std::ptr::null_mut() };
        let (mut wup_qs, mut wup_dm, mut pc, mut pqs, mut pds) = (
            wup.qs_ptr, wup.scale_ptr, self.d_cur_2.ptr, self.d_q8_qs_2.ptr, self.d_q8_ds_2.ptr
        );
        self.fn_hc_up_mix_m2.launch((32, 1, 1), (512, 1, 1), 0, &engine.stream, &mut [
            &mut wup_qs as *mut _ as *mut c_void, &mut wup_dm as *mut _ as *mut c_void,
            &mut praw as *mut _ as *mut c_void, &mut pinj as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
            &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
            &mut rows_di as *mut _ as *mut c_void,
        ])?;
        Ok(())
    }

    unsafe fn encode_graph_m2(&self, engine: &Qwen4Engine) -> mi50_hal::Result<()> {
        self.encode_graph_m2_until(engine, usize::MAX, true)
    }

    pub unsafe fn debug_m2_until_layer(&self, engine: &Qwen4Engine, max_il: usize) -> mi50_hal::Result<()> {
        self.encode_graph_m2_until(engine, max_il, false)?;
        engine.stream.synchronize()
    }

    unsafe fn encode_graph_m2_until(&self, engine: &Qwen4Engine, max_il: usize, with_head: bool) -> mi50_hal::Result<()> {
        let (mut pe, mut pr, mut pstate) = (self.d_emb_2.ptr, self.d_res_hc_2.ptr, self.d_state_m2.ptr);
        self.fn_embed_m2.launch((2, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pe as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
        ])?;

        let mut ssm_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut max_b_i32 = self.max_blocks as i32;

        for (il, layer) in engine.layers.iter().enumerate() {
            if il == 1 {
                for m in 0..2usize {
                    let mut pple = self.d_ple_2.ptr.add(m * 2048 * 4);
                    let (mut pqs_tmp, mut pds_tmp, mut nb64) = (engine.d_q8_qs.ptr, engine.d_q8_ds.ptr, 64i32);
                    let (pk8, pv2) = (engine.d_ple_key_8192.ptr, engine.d_ple_val_2048.ptr);
                    engine.fn_quant_lin.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut pple as *mut _ as *mut c_void, &mut pqs_tmp as *mut _ as *mut c_void,
                        &mut pds_tmp as *mut _ as *mut c_void, &mut nb64 as *mut _ as *mut c_void,
                    ])?;
                    engine.gemv_tb(&engine.ple_w.key, pple, pqs_tmp, pds_tmp, pk8, 8192, 2048)?;
                    engine.gemv_tb(&engine.ple_w.value, pple, pqs_tmp, pds_tmp, pv2, 2048, 2048)?;
                    let (mut pk8m, mut pv2m) = (pk8, pv2);
                    let (mut nk, mut nq, mut nc, mut cw, mut ch) = (
                        engine.ple_w.norm_key.ptr, engine.ple_w.norm_query.ptr, engine.ple_w.norm_conv.ptr,
                        engine.ple_w.conv1d.ptr, engine.ple_conv_hist.ptr
                    );
                    let mut pstate_m = self.d_state_m2.ptr.add(m * 4);
                    let mut pr_m = self.d_res_hc_2.ptr.add(m * 8192 * 4);
                    engine.fn_ple_inject_g.launch((1, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut pk8m as *mut _ as *mut c_void, &mut pv2m as *mut _ as *mut c_void,
                        &mut nk as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void,
                        &mut nc as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                        &mut ch as *mut _ as *mut c_void, &mut pstate_m as *mut _ as *mut c_void,
                        &mut pr_m as *mut _ as *mut c_void,
                    ])?;
                    if m == 0 {
                        self.ple_hist_snap0.copy_from_device_async(&engine.ple_conv_hist, engine.ple_conv_hist.size, &engine.stream)?;
                    }
                }
            }

            self.run_hc_mix_m2(engine, layer.hc_attn.norm.ptr, &layer.hc_attn.down_inject, &layer.hc_attn.up, true)?;
            let (mut pqs, mut pds, mut pc) = (self.d_q8_qs_2.ptr, self.d_q8_ds_2.ptr, self.d_cur_2.ptr);

            match &layer.attn {
                AttnBlock::Ssm(ssm) => {
                    let (mut wqs, mut wdm, mut pqkv, mut r12288) = (
                        ssm.qkv_gate.qs_ptr, ssm.qkv_gate.scale_ptr, self.d_qkv_2.ptr, 12288i32
                    );
                    // Kernel k64 M=2 16-row/WG con x_qs_2 cached in VGPR: grid(rows/16), block(256)
                    self.fn_q4_5row_k64_m2.launch((12288 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
                        &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                        &mut pqkv as *mut _ as *mut c_void, &mut r12288 as *mut _ as *mut c_void,
                    ])?;
                    let (mut wba, mut pba, mut r64, mut k2048) = (ssm.beta_alpha.ptr(), self.d_ba_2.ptr, 64i32, 2048i32);
                    self.fn_f16_m2.launch((64 / 4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut wba as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
                        &mut pba as *mut _ as *mut c_void, &mut r64 as *mut _ as *mut c_void, &mut k2048 as *mut _ as *mut c_void,
                    ])?;
                    let (mut cw, mut dt, mut sa, mut ch, mut cs0) = (
                        ssm.conv1d.ptr, ssm.dt_bias.ptr, ssm.ssm_a.ptr,
                        engine.ssm_conv_states[ssm_idx].ptr, self.ssm_conv_snap0[ssm_idx].ptr
                    );
                    let (mut pq, mut pk, mut pv, mut pb, mut pg) = (
                        self.d_q_ssm_2.ptr, self.d_k_ssm_2.ptr, self.d_v_ssm_2.ptr, self.d_beta_2.ptr, self.d_gate_2.ptr
                    );
                    self.fn_gdn_conv_m2.launch((64, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                        &mut pqkv as *mut _ as *mut c_void, &mut pba as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                        &mut sa as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                        &mut cs0 as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                        &mut pg as *mut _ as *mut c_void,
                    ])?;
                    let (mut sn, mut sm, mut sms0) = (
                        ssm.ssm_norm.ptr, engine.ssm_m_states[ssm_idx].ptr, self.ssm_m_snap0[ssm_idx].ptr
                    );
                    let (mut psqs, mut psds) = (self.d_ssm_qs_2.ptr, self.d_ssm_ds_2.ptr);
                    self.fn_gdn_step_q8_m2.launch((32, 1, 1), (512, 1, 1), 0, &engine.stream, &mut [
                        &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void, &mut pqkv as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                        &mut sn as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                        &mut sms0 as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                    ])?;
                    let (mut oqs, mut odm, mut pinj, mut r2048, mut kb128) = (
                        ssm.ssm_out.qs_ptr, ssm.ssm_out.scale_ptr, self.d_inject_2.ptr, 2048i32, 128i32
                    );
                    self.fn_q4_hc_lds_m2.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut oqs as *mut _ as *mut c_void, &mut odm as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                        &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                    ])?;
                    ssm_idx += 1;
                }
                AttnBlock::Qsa(qsa) => {
                    let (mut pqkv, mut pkr, mut pvr, mut use_fused): (*mut c_void, *mut c_void, *mut c_void, i32) =
                        if let Some(qkv) = &qsa.qkv_proj {
                            let (mut wqkv_q, mut wqkv_d, mut r9216) = (qkv.qs_ptr, qkv.scale_ptr, 9216i32);
                            let mut pqkv_out = self.d_qkv_qsa_2.ptr;
                            self.fn_q4_5row_k64_m2.launch((9216 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wqkv_q as *mut _ as *mut c_void, &mut wqkv_d as *mut _ as *mut c_void,
                                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                                &mut pqkv_out as *mut _ as *mut c_void, &mut r9216 as *mut _ as *mut c_void,
                            ])?;
                            (pqkv_out, std::ptr::null_mut(), std::ptr::null_mut(), 1i32)
                        } else {
                            let (mut wq_q, mut wq_d, mut r8192) = (qsa.q_proj.as_ref().unwrap().qs_ptr, qsa.q_proj.as_ref().unwrap().scale_ptr, 8192i32);
                            let (mut wk_q, mut wk_d, mut r512) = (qsa.k_proj.as_ref().unwrap().qs_ptr, qsa.k_proj.as_ref().unwrap().scale_ptr, 512i32);
                            let (mut wv_q, mut wv_d) = (qsa.v_proj.as_ref().unwrap().qs_ptr, qsa.v_proj.as_ref().unwrap().scale_ptr);
                            let (mut pqf, mut pkr0, mut pvr0) = (self.d_qkv_qsa_2.ptr, self.d_k_raw_2.ptr, self.d_v_raw_2.ptr);
                            self.fn_q4_5row_k64_m2.launch((8192 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wq_q as *mut _ as *mut c_void, &mut wq_d as *mut _ as *mut c_void,
                                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                                &mut pqf as *mut _ as *mut c_void, &mut r8192 as *mut _ as *mut c_void,
                            ])?;
                            self.fn_q4_5row_k64_m2.launch((512 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wk_q as *mut _ as *mut c_void, &mut wk_d as *mut _ as *mut c_void,
                                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                                &mut pkr0 as *mut _ as *mut c_void, &mut r512 as *mut _ as *mut c_void,
                            ])?;
                            self.fn_q4_5row_k64_m2.launch((512 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                                &mut wv_q as *mut _ as *mut c_void, &mut wv_d as *mut _ as *mut c_void,
                                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                                &mut pvr0 as *mut _ as *mut c_void, &mut r512 as *mut _ as *mut c_void,
                            ])?;
                            (pqf, pkr0, pvr0, 0i32)
                        };

                    let (mut qnw, mut knw) = (qsa.q_norm.ptr, qsa.k_norm.ptr);
                    let (mut pqo, mut pgo, mut pkc, mut pvc) = (
                        self.d_q_qsa_2.ptr, self.d_gate_qsa_2.ptr,
                        engine.qsa_k_caches[qsa_idx].ptr, engine.qsa_v_caches[qsa_idx].ptr
                    );
                    self.fn_qsa_rope_m2.launch((18, 2, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut pqkv as *mut _ as *mut c_void, &mut pkr as *mut _ as *mut c_void, &mut pvr as *mut _ as *mut c_void,
                        &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
                        &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
                        &mut use_fused as *mut _ as *mut c_void,
                    ])?;

                    // Indexer Q & K M=2 (F16)
                    let (mut wiq, mut wik, mut pidxq, mut pidxk, mut r512, mut r128, mut k2048) = (
                        qsa.idx_q_proj.buf.ptr, qsa.idx_k_proj.buf.ptr,
                        self.d_idx_q_512_2.ptr, self.d_idx_k_128_2.ptr, 512i32, 128i32, 2048i32
                    );
                    self.fn_f16_m2.launch((512 / 4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut wiq as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
                        &mut pidxq as *mut _ as *mut c_void, &mut r512 as *mut _ as *mut c_void, &mut k2048 as *mut _ as *mut c_void,
                    ])?;
                    self.fn_f16_m2.launch((128 / 4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut wik as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
                        &mut pidxk as *mut _ as *mut c_void, &mut r128 as *mut _ as *mut c_void, &mut k2048 as *mut _ as *mut c_void,
                    ])?;

                    let (mut iqnw, mut iknw) = (qsa.idx_q_norm.ptr, qsa.idx_k_norm.ptr);
                    let (mut pkring, mut pkr_s0, mut piqqs, mut piqds) = (
                        engine.qsa_idx_k_rings[qsa_idx].ptr, self.idx_kring_snap0[qsa_idx].ptr,
                        self.d_idx_q_qs_2.ptr, self.d_idx_q_ds_2.ptr
                    );
                    let (mut ppool_qs, mut ppool_d, mut pscores) = (
                        engine.qsa_idx_pool_qs[qsa_idx].ptr, engine.qsa_idx_pool_d[qsa_idx].ptr, self.d_idx_scores_2.ptr
                    );
                    let (mut phist, mut pcandu, mut pcandb, mut pcandcnt, mut psel) = (
                        self.d_idx_hist_2.ptr, self.d_idx_cand_u_2.ptr, self.d_idx_cand_b_2.ptr,
                        self.d_idx_cand_cnt_2.ptr, self.d_sel_idxs_2.ptr
                    );
                    self.fn_qsa_idx_prep_m2.launch((9, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                        &mut pidxq as *mut _ as *mut c_void, &mut pidxk as *mut _ as *mut c_void,
                        &mut iqnw as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pkring as *mut _ as *mut c_void,
                        &mut pkr_s0 as *mut _ as *mut c_void, &mut piqqs as *mut _ as *mut c_void,
                        &mut piqds as *mut _ as *mut c_void, &mut ppool_qs as *mut _ as *mut c_void,
                        &mut ppool_d as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_idx_score_m2.launch((120, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
                        &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
                        &mut phist as *mut _ as *mut c_void, &mut max_b_i32 as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_idx_filter_m2.launch((60, 2, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut pscores as *mut _ as *mut c_void, &mut phist as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                        &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                        &mut max_b_i32 as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_idx_top_m2.launch((1, 2, 1), (1024, 1, 1), 0, &engine.stream, &mut [
                        &mut pscores as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
                        &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
                        &mut phist as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut psel as *mut _ as *mut c_void, &mut max_b_i32 as *mut _ as *mut c_void,
                    ])?;

                    let (mut pm, mut pl, mut pacc) = (self.d_part_m_2.ptr, self.d_part_l_2.ptr, self.d_part_acc_2.ptr);
                    let (mut psqs, mut psds) = (self.d_ssm_qs_2.ptr, self.d_ssm_ds_2.ptr);
                    self.fn_qsa_split_m2.launch((16, 32, 2), (64, 1, 1), 0, &engine.stream, &mut [
                        &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
                        &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
                        &mut pstate as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut pacc as *mut _ as *mut c_void,
                    ])?;
                    self.fn_qsa_reduce_q8_m2.launch((16, 2, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut pacc as *mut _ as *mut c_void,
                        &mut pgo as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                    ])?;
                    let (mut oqs, mut odm, mut pinj, mut r2048, mut kb128) = (
                        qsa.out_proj.qs_ptr, qsa.out_proj.scale_ptr, self.d_inject_2.ptr, 2048i32, 128i32
                    );
                    self.fn_q4_hc_lds_m2.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                        &mut oqs as *mut _ as *mut c_void, &mut odm as *mut _ as *mut c_void,
                        &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
                        &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
                        &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
                    ])?;
                    qsa_idx += 1;
                }
            }

            // MoE M=2 (Union deduplicated experts)
            self.run_hc_mix_m2(engine, layer.hc_ffn.norm.ptr, &layer.hc_ffn.down_inject, &layer.hc_ffn.up, true)?;
            debug_assert_eq!(layer.ffn_gate_inp_dtype, 1, "VerifyM2 requires F16 v4 router");
            debug_assert_eq!(layer.ffn_gate_shexp.dtype, 4, "VerifyM2 requires Q4SoA v4 shared expert");

            let (mut wgi, mut wgish, mut prlog, mut peids, mut pew) = (
                layer.ffn_gate_inp.ptr, layer.ffn_gate_inp_shexp.ptr,
                self.d_router_logits_2.ptr, self.d_exp_ids_2.ptr, self.d_exp_w_2.ptr
            );
            self.fn_router_gemv_m2.launch((32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
            ])?;
            let (mut pueids, mut pus0, mut pus1, mut puw0, mut puw1) = (
                self.d_u_eids.ptr, self.d_u_slot0.ptr, self.d_u_slot1.ptr, self.d_u_w0.ptr, self.d_u_w1.ptr
            );
            self.fn_router_union_m2.launch((1, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
                &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
                &mut pew as *mut _ as *mut c_void, &mut pueids as *mut _ as *mut c_void,
                &mut pus0 as *mut _ as *mut c_void, &mut pus1 as *mut _ as *mut c_void,
                &mut puw0 as *mut _ as *mut c_void, &mut puw1 as *mut _ as *mut c_void,
            ])?;

            let (mut pmid_qs, mut pmid_ds, mut pinj) = (self.d_moe_mid_qs_2.ptr, self.d_moe_mid_ds_2.ptr, self.d_inject_2.ptr);
            let (mut wg_qs, mut wg_dm) = (layer.ffn_gate_exps.qs_ptr, layer.ffn_gate_exps.scale_ptr);
            let (mut wu_qs, mut wu_dm) = (layer.ffn_up_exps.qs_ptr, layer.ffn_up_exps.scale_ptr);
            let (mut wd_qs, mut wd_dm) = (layer.ffn_down_exps.qs_ptr, layer.ffn_down_exps.scale_ptr);
            let (mut wgsh_qs, mut wgsh_d) = (layer.ffn_gate_shexp.qs_ptr, layer.ffn_gate_shexp.scale_ptr);
            let (mut wush_qs, mut wush_d) = (layer.ffn_up_shexp.qs_ptr, layer.ffn_up_shexp.scale_ptr);
            let (mut wdsh_qs, mut wdsh_d) = (layer.ffn_down_shexp.qs_ptr, layer.ffn_down_shexp.scale_ptr);

            self.fn_moe_gu_m2.launch((16, 17, 1), (256, 1, 1), 0, &engine.stream, &mut [
                &mut wg_qs as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
                &mut wu_qs as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
                &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
                &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
                &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
                &mut pueids as *mut _ as *mut c_void, &mut pus0 as *mut _ as *mut c_void,
                &mut pus1 as *mut _ as *mut c_void,
                &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
            ])?;
            self.fn_moe_down_m2.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
                &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
                &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
                &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
                &mut pueids as *mut _ as *mut c_void, &mut pus0 as *mut _ as *mut c_void,
                &mut pus1 as *mut _ as *mut c_void, &mut puw0 as *mut _ as *mut c_void,
                &mut puw1 as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
            ])?;
            if il >= max_il { break; }
        }

        if !with_head { return Ok(()); }

        // Output Head M=2 + Argmax M=2
        self.run_hc_mix_m2(engine, engine.out_hc_norm.ptr, &engine.out_hc_down, &engine.out_hc_up, false)?;
        let (mut wout_qs, mut wout_dm, mut pqs, mut pds, mut plog, mut r248320) = (
            engine.out_weight.qs_ptr, engine.out_weight.scale_ptr, self.d_q8_qs_2.ptr, self.d_q8_ds_2.ptr,
            self.d_logits_2.ptr, 248320i32
        );
        self.fn_q4_5row_k64_m2.launch((248320 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wout_qs as *mut _ as *mut c_void, &mut wout_dm as *mut _ as *mut c_void,
            &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
            &mut plog as *mut _ as *mut c_void, &mut r248320 as *mut _ as *mut c_void,
        ])?;
        let (mut pav, mut pai, mut pout) = (self.d_argmax_val_2.ptr, self.d_argmax_idx_2.ptr, self.d_out_ids_2.ptr);
        self.fn_argmax_s1_m2.launch((60, 2, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut plog as *mut _ as *mut c_void, &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void,
        ])?;
        self.fn_argmax_s2_m2.launch((1, 2, 1), (64, 1, 1), 0, &engine.stream, &mut [
            &mut pav as *mut _ as *mut c_void, &mut pai as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
        ])?;
        Ok(())
    }

    /// Verifica 2 token consecutivi [t0, t1] a partire da pos0 in 1 GraphExec M=2.
    /// Restituisce [pred_after_t0, pred_after_t1] e lascia d_res_hc_2 popolato per m=0 e m=1.
    pub fn verify_step_m2(&mut self, engine: &mut Qwen4Engine, tokens: [i32; 2], pos0: i32) -> mi50_hal::Result<[i32; 2]> {
        let mut p1 = engine.prev1;
        let mut p2 = engine.prev2;
        {
            let emb_slice = self.h_emb_2.as_slice_mut::<f32>(2 * 2048);
            let ple_slice = self.h_ple_2.as_slice_mut::<f32>(2 * 2048);
            for m in 0..2usize {
                let t = tokens[m];
                let off = (t as usize) * engine.tok_embd_row_bytes;
                dequantize_row(
                    &engine.tok_embd_bytes[off..off + engine.tok_embd_row_bytes],
                    engine.tok_embd_type,
                    &mut emb_slice[m * 2048..(m + 1) * 2048],
                );
                engine.ple.lookup_f32(t, p1, p2, &mut ple_slice[m * 2048..(m + 1) * 2048]);
                p2 = p1;
                p1 = Some(t);
            }
            self.d_emb_2.copy_from_host(emb_slice, &engine.stream)?;
            self.d_ple_2.copy_from_host(ple_slice, &engine.stream)?;
        }

        let st = self.h_state_m2.as_slice_mut::<i32>(5);
        st[0] = pos0;
        st[1] = pos0 % 3;
        st[2] = pos0 % 9;
        st[3] = (pos0 + 1) % 9;
        st[4] = 0;
        self.d_state_m2.copy_from_host(st, &engine.stream)?;

        if self.graph_m2.is_none() {
            engine.stream.synchronize()?;
            let exec = GraphExec::capture(&engine.stream, || unsafe { self.encode_graph_m2(engine) })?;
            self.graph_m2 = Some(exec);
        }
        self.graph_m2.as_ref().unwrap().launch(&engine.stream)?;
        engine.stream.synchronize()?;
        let s = self.d_out_ids_2.as_slice_mut::<i32>(2);
        Ok([s[0], s[1]])
    }
}
