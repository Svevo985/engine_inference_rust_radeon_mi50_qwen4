use mi50_hal::{DeviceBuffer, GraphExec, PinnedBuffer, Stream};
use qwen4_format::quants::dequantize_row;
use std::ffi::c_void;
use std::path::Path;

use crate::engine::{HcWeights, QsaWeights, Qwen4Engine, TensorBuf};
use crate::mi50q::Mi50File;

fn upload_tb(mi50: &Mi50File, name: &str, stream: &Stream) -> mi50_hal::Result<TensorBuf> {
    let meta = &mi50.tensors[name];
    let s = mi50.tensor_slice(name);
    let buf = DeviceBuffer::alloc(s.len())?;
    buf.copy_from_host(s, stream)?;
    let (qs_ptr, qh_ptr, scale_ptr) = unsafe {
        match meta.dtype {
            4 => (buf.ptr, std::ptr::null_mut(), buf.ptr.add((s.len() / 20) * 16)),
            8 => (buf.ptr, std::ptr::null_mut(), buf.ptr.add((s.len() / 34) * 32)),
            _ => (buf.ptr, std::ptr::null_mut(), std::ptr::null_mut()),
        }
    };
    Ok(TensorBuf { buf, dtype: meta.dtype, qs_ptr, qh_ptr, scale_ptr })
}

fn upload_tensor(mi50: &Mi50File, name: &str, stream: &Stream) -> mi50_hal::Result<DeviceBuffer> {
    let s = mi50.tensor_slice(name);
    let buf = DeviceBuffer::alloc(s.len())?;
    buf.copy_from_host(s, stream)?;
    Ok(buf)
}

pub struct MtpHead {
    pub enorm: DeviceBuffer,
    pub hnorm: DeviceBuffer,
    pub eh_proj: TensorBuf,
    pub hc_attn: HcWeights,
    pub qsa: QsaWeights,
    pub hc_ffn: HcWeights,
    pub ffn_gate_inp: DeviceBuffer,
    pub ffn_gate_inp_dtype: u32,
    pub ffn_gate_exps: TensorBuf,
    pub ffn_up_exps: TensorBuf,
    pub ffn_down_exps: TensorBuf,
    pub ffn_gate_inp_shexp: DeviceBuffer,
    pub ffn_gate_shexp: TensorBuf,
    pub ffn_up_shexp: TensorBuf,
    pub ffn_down_shexp: TensorBuf,
    pub hc_head_norm: DeviceBuffer,
    pub hc_head_down: TensorBuf,
    pub hc_head_up: TensorBuf,
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub idx_k_ring: DeviceBuffer,
    pub idx_pool_qs: DeviceBuffer,
    pub idx_pool_d: DeviceBuffer,
    pub d_h_trunk: DeviceBuffer,
    pub d_eh_qs: DeviceBuffer,
    pub d_eh_ds: DeviceBuffer,
    h_emb_pinned: PinnedBuffer,
    h_state_pinned: PinnedBuffer,
    draft_graph: Option<GraphExec>,
    kv_graph: Option<GraphExec>,
}

impl MtpHead {
    pub fn load(mtp_path: &Path, max_ctx: usize, stream: &Stream) -> Result<Self, Box<dyn std::error::Error>> {
        let mi50 = Mi50File::open(mtp_path)?;
        let max_blocks = (max_ctx + 3) / 4;
        let k_cache = DeviceBuffer::alloc(max_ctx * 2 * 256 * 2)?;
        let v_cache = DeviceBuffer::alloc(max_ctx * 2 * 256 * 2)?;
        let idx_k_ring = DeviceBuffer::alloc(4 * 128 * 4)?;
        let idx_pool_qs = DeviceBuffer::alloc(max_blocks * 4 * 8 * 4)?;
        let idx_pool_d = DeviceBuffer::alloc(max_blocks * 4 * 2)?;
        k_cache.zero(stream)?;
        v_cache.zero(stream)?;
        idx_k_ring.zero(stream)?;
        idx_pool_qs.zero(stream)?;
        idx_pool_d.zero(stream)?;

        let qkv_name = "blk.40.attn_qkv.weight";
        let (qkv_proj, q_proj, k_proj, v_proj) = if mi50.tensors.contains_key(qkv_name) {
            (Some(upload_tb(&mi50, qkv_name, stream)?), None, None, None)
        } else {
            (
                None,
                Some(upload_tb(&mi50, "blk.40.attn_q.weight", stream)?),
                Some(upload_tb(&mi50, "blk.40.attn_k.weight", stream)?),
                Some(upload_tb(&mi50, "blk.40.attn_v.weight", stream)?),
            )
        };
        let ffn_gate_inp_dtype = mi50.tensors["blk.40.ffn_gate_inp.weight"].dtype;

        Ok(Self {
            enorm: upload_tensor(&mi50, "blk.40.nextn.enorm.weight", stream)?,
            hnorm: upload_tensor(&mi50, "blk.40.nextn.hnorm.weight", stream)?,
            eh_proj: upload_tb(&mi50, "blk.40.nextn.eh_proj.weight", stream)?,
            hc_attn: HcWeights {
                norm: upload_tensor(&mi50, "blk.40.hc_attn_norm.weight", stream)?,
                down_inject: upload_tb(&mi50, "blk.40.hc_attn_down_inject.weight", stream)?,
                up: upload_tb(&mi50, "blk.40.hc_attn_up.weight", stream)?,
            },
            qsa: QsaWeights {
                qkv_proj,
                q_proj,
                k_proj,
                v_proj,
                q_norm: upload_tensor(&mi50, "blk.40.attn_q_norm.weight", stream)?,
                k_norm: upload_tensor(&mi50, "blk.40.attn_k_norm.weight", stream)?,
                out_proj: upload_tb(&mi50, "blk.40.attn_output.weight", stream)?,
                idx_q_proj: upload_tb(&mi50, "blk.40.indexer.q_proj.weight", stream)?,
                idx_k_proj: upload_tb(&mi50, "blk.40.indexer.k_proj.weight", stream)?,
                idx_q_norm: upload_tensor(&mi50, "blk.40.indexer.q_norm.weight", stream)?,
                idx_k_norm: upload_tensor(&mi50, "blk.40.indexer.k_norm.weight", stream)?,
            },
            hc_ffn: HcWeights {
                norm: upload_tensor(&mi50, "blk.40.hc_ffn_norm.weight", stream)?,
                down_inject: upload_tb(&mi50, "blk.40.hc_ffn_down_inject.weight", stream)?,
                up: upload_tb(&mi50, "blk.40.hc_ffn_up.weight", stream)?,
            },
            ffn_gate_inp: upload_tensor(&mi50, "blk.40.ffn_gate_inp.weight", stream)?,
            ffn_gate_inp_dtype,
            ffn_gate_exps: upload_tb(&mi50, "blk.40.ffn_gate_exps.weight", stream)?,
            ffn_up_exps: upload_tb(&mi50, "blk.40.ffn_up_exps.weight", stream)?,
            ffn_down_exps: upload_tb(&mi50, "blk.40.ffn_down_exps.weight", stream)?,
            ffn_gate_inp_shexp: upload_tensor(&mi50, "blk.40.ffn_gate_inp_shexp.weight", stream)?,
            ffn_gate_shexp: upload_tb(&mi50, "blk.40.ffn_gate_shexp.weight", stream)?,
            ffn_up_shexp: upload_tb(&mi50, "blk.40.ffn_up_shexp.weight", stream)?,
            ffn_down_shexp: upload_tb(&mi50, "blk.40.ffn_down_shexp.weight", stream)?,
            hc_head_norm: upload_tensor(&mi50, "blk.40.nextn.hc_head_norm.weight", stream)?,
            hc_head_down: upload_tb(&mi50, "blk.40.nextn.hc_head_down.weight", stream)?,
            hc_head_up: upload_tb(&mi50, "blk.40.nextn.hc_head_up.weight", stream)?,
            k_cache,
            v_cache,
            idx_k_ring,
            idx_pool_qs,
            idx_pool_d,
            d_h_trunk: DeviceBuffer::alloc(8192 * 4)?,
            d_eh_qs: DeviceBuffer::alloc(4 * 128 * 32)?,
            d_eh_ds: DeviceBuffer::alloc(4 * 128 * 4)?,
            h_emb_pinned: PinnedBuffer::alloc(2048 * 4)?,
            h_state_pinned: PinnedBuffer::alloc(9 * 4)?,
            draft_graph: None,
            kv_graph: None,
        })
    }

    pub fn reset_state(&self, stream: &Stream) -> mi50_hal::Result<()> {
        self.k_cache.zero(stream)?;
        self.v_cache.zero(stream)?;
        self.idx_k_ring.zero(stream)?;
        self.idx_pool_qs.zero(stream)?;
        self.idx_pool_d.zero(stream)?;
        stream.synchronize()?;
        Ok(())
    }

    unsafe fn encode_blk40_graph(&self, engine: &Qwen4Engine, with_head: bool) -> mi50_hal::Result<()> {
        self.d_h_trunk.copy_from_device_async(&engine.d_res_hc, 8192 * 4, &engine.stream)?;

        let (mut pe, mut ph, mut pen, mut phn, mut peh_qs, mut peh_ds) = (
            engine.d_emb_2048.ptr, self.d_h_trunk.ptr, self.enorm.ptr, self.hnorm.ptr,
            self.d_eh_qs.ptr, self.d_eh_ds.ptr
        );
        engine.fn_mtp_eh.launch((4, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pe as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void,
            &mut pen as *mut _ as *mut c_void, &mut phn as *mut _ as *mut c_void,
            &mut peh_qs as *mut _ as *mut c_void, &mut peh_ds as *mut _ as *mut c_void,
        ])?;

        for c in 0..4usize {
            let qs_c = self.d_eh_qs.ptr.add(c * 128 * 32);
            let ds_c = self.d_eh_ds.ptr.add(c * 128 * 4);
            let out_c = engine.d_res_hc.ptr.add(c * 2048 * 4);
            engine.gemv_tb(&self.eh_proj, std::ptr::null_mut(), qs_c, ds_c, out_c, 2048, 4096)?;
        }

        let mut pr = engine.d_res_hc.ptr;
        let mut pstate = engine.d_step_state.ptr;
        engine.run_hc_mix(self.hc_attn.norm.ptr, &self.hc_attn.down_inject, &self.hc_attn.up, true)?;
        let (mut pqs, mut pds, mut pc) = (engine.d_q8_qs.ptr, engine.d_q8_ds.ptr, engine.d_cur_f32.ptr);

        let (mut pqf, mut pkr, mut pvr) = if let Some(qkv) = &self.qsa.qkv_proj {
            engine.gemv_tb(qkv, pc, pqs, pds, engine.d_qkv_qsa_9216.ptr, 9216, 2048)?;
            (
                engine.d_qkv_qsa_9216.ptr,
                engine.d_qkv_qsa_9216.ptr.add(8192 * 4),
                engine.d_qkv_qsa_9216.ptr.add(8704 * 4),
            )
        } else {
            let (pqf, pkr, pvr) = (engine.d_q_full_8192.ptr, engine.d_k_raw_512.ptr, engine.d_v_raw_512.ptr);
            engine.gemv_tb(self.qsa.q_proj.as_ref().unwrap(), pc, pqs, pds, pqf, 8192, 2048)?;
            engine.gemv_tb(self.qsa.k_proj.as_ref().unwrap(), pc, pqs, pds, pkr, 512, 2048)?;
            engine.gemv_tb(self.qsa.v_proj.as_ref().unwrap(), pc, pqs, pds, pvr, 512, 2048)?;
            (pqf, pkr, pvr)
        };

        let (mut qnw, mut knw) = (self.qsa.q_norm.ptr, self.qsa.k_norm.ptr);
        let (mut pqo, mut pgo, mut pkc, mut pvc) = (engine.d_q_qsa.ptr, engine.d_gate_qsa.ptr, self.k_cache.ptr, self.v_cache.ptr);
        engine.fn_qsa_rope_g.launch((18, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pqf as *mut _ as *mut c_void, &mut pkr as *mut _ as *mut c_void, &mut pvr as *mut _ as *mut c_void,
            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
            &mut pqo as *mut _ as *mut c_void, &mut pgo as *mut _ as *mut c_void,
            &mut pkc as *mut _ as *mut c_void, &mut pvc as *mut _ as *mut c_void,
        ])?;

        // Sparse Indexer Top-2048 (supporta fino a 200K+ contesto)
        let (mut pidx_q, mut pidx_k) = (engine.d_idx_q_512.ptr, engine.d_idx_k_128.ptr);
        engine.gemv_tb(&self.qsa.idx_q_proj, pc, pqs, pds, pidx_q, 512, 2048)?;
        engine.gemv_tb(&self.qsa.idx_k_proj, pc, pqs, pds, pidx_k, 128, 2048)?;
        let (mut iqnw, mut iknw) = (self.qsa.idx_q_norm.ptr, self.qsa.idx_k_norm.ptr);
        let (mut pkring, mut piqqs, mut piqds) = (self.idx_k_ring.ptr, engine.d_idx_q_qs.ptr, engine.d_idx_q_ds.ptr);
        let (mut ppool_qs, mut ppool_d, mut pscores) = (self.idx_pool_qs.ptr, self.idx_pool_d.ptr, engine.d_idx_scores.ptr);
        let (mut phist, mut pcandu, mut pcandb, mut pcandcnt, mut ptlow) = (
            engine.d_idx_hist256.ptr, engine.d_idx_cand_u.ptr, engine.d_idx_cand_b.ptr,
            engine.d_idx_cand_cnt.ptr, engine.d_idx_t_low.ptr,
        );
        engine.fn_qsa_idx_prep_g.launch((5, 1, 1), (128, 1, 1), 0, &engine.stream, &mut [
            &mut pidx_q as *mut _ as *mut c_void, &mut pidx_k as *mut _ as *mut c_void,
            &mut iqnw as *mut _ as *mut c_void, &mut iknw as *mut _ as *mut c_void,
            &mut pstate as *mut _ as *mut c_void, &mut pkring as *mut _ as *mut c_void,
            &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
            &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
        ])?;
        engine.fn_qsa_idx_score_g.launch((120, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut piqqs as *mut _ as *mut c_void, &mut piqds as *mut _ as *mut c_void,
            &mut ppool_qs as *mut _ as *mut c_void, &mut ppool_d as *mut _ as *mut c_void,
            &mut pstate as *mut _ as *mut c_void, &mut pscores as *mut _ as *mut c_void,
            &mut phist as *mut _ as *mut c_void,
        ])?;
        engine.fn_qsa_idx_filter_g.launch((60, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut pscores as *mut _ as *mut c_void, &mut phist as *mut _ as *mut c_void,
            &mut pstate as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
            &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
            &mut ptlow as *mut _ as *mut c_void,
        ])?;
        let mut psel = engine.d_sel_idxs.ptr;
        engine.fn_qsa_idx_top_g.launch((1, 1, 1), (1024, 1, 1), 0, &engine.stream, &mut [
            &mut pscores as *mut _ as *mut c_void, &mut pcandu as *mut _ as *mut c_void,
            &mut pcandb as *mut _ as *mut c_void, &mut pcandcnt as *mut _ as *mut c_void,
            &mut phist as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
            &mut psel as *mut _ as *mut c_void,
        ])?;

        let (mut p_m, mut p_l, mut p_acc) = (engine.d_part_m.ptr, engine.d_part_l.ptr, engine.d_part_acc.ptr);
        let (mut psqs, mut psds) = (engine.d_ssm_qs.ptr, engine.d_ssm_ds.ptr);
        engine.fn_qsa_attn_split_g.launch((16, 32, 1), (64, 1, 1), 0, &engine.stream, &mut [
            &mut pqo as *mut _ as *mut c_void, &mut pkc as *mut _ as *mut c_void,
            &mut pvc as *mut _ as *mut c_void, &mut psel as *mut _ as *mut c_void,
            &mut pstate as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
        ])?;
        engine.fn_qsa_attn_reduce_q8_g.launch((16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut p_m as *mut _ as *mut c_void, &mut p_l as *mut _ as *mut c_void, &mut p_acc as *mut _ as *mut c_void,
            &mut pgo as *mut _ as *mut c_void, &mut pstate as *mut _ as *mut c_void,
            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
        ])?;
        let (mut wqs, mut wdm, mut pinj, mut r2048, mut kb128) = (
            self.qsa.out_proj.qs_ptr, self.qsa.out_proj.scale_ptr, engine.d_inject.ptr, 2048i32, 128i32
        );
        engine.fn_q4_soa_hc_lds.launch((2048 / 16, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wqs as *mut _ as *mut c_void, &mut wdm as *mut _ as *mut c_void,
            &mut psqs as *mut _ as *mut c_void, &mut psds as *mut _ as *mut c_void,
            &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
            &mut r2048 as *mut _ as *mut c_void, &mut kb128 as *mut _ as *mut c_void,
        ])?;

        if !with_head {
            return Ok(());
        }

        // MoE (blk.40) + Output Head servono SOLO quando emettiamo il token draft d1!
        engine.run_hc_mix(self.hc_ffn.norm.ptr, &self.hc_ffn.down_inject, &self.hc_ffn.up, true)?;
        let (mut wgi, mut wgish, mut peids, mut pew, mut prlog) = (
            self.ffn_gate_inp.ptr, self.ffn_gate_inp_shexp.ptr, engine.d_exp_ids.ptr, engine.d_exp_w.ptr, engine.d_router_logits.ptr
        );
        let fn_rgemv = if self.ffn_gate_inp_dtype == 1 { &engine.fn_router_gemv_f16 } else { &engine.fn_router_gemv };
        fn_rgemv.launch((32, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wgi as *mut _ as *mut c_void, &mut wgish as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut prlog as *mut _ as *mut c_void,
        ])?;
        engine.fn_router_sel_w64.launch((1, 1, 1), (64, 1, 1), 0, &engine.stream, &mut [
            &mut prlog as *mut _ as *mut c_void, &mut peids as *mut _ as *mut c_void,
            &mut pew as *mut _ as *mut c_void,
        ])?;
        let (mut pmid_qs, mut pmid_ds) = (engine.d_moe_mid_qs.ptr, engine.d_moe_mid_ds.ptr);
        let (mut wg_qs, mut wg_dm) = (self.ffn_gate_exps.qs_ptr, self.ffn_gate_exps.scale_ptr);
        let (mut wu_qs, mut wu_dm) = (self.ffn_up_exps.qs_ptr, self.ffn_up_exps.scale_ptr);
        let (mut wd_qs, mut wd_dm) = (self.ffn_down_exps.qs_ptr, self.ffn_down_exps.scale_ptr);
        let (mut wgsh_qs, mut wgsh_d) = (self.ffn_gate_shexp.qs_ptr, self.ffn_gate_shexp.scale_ptr);
        let (mut wush_qs, mut wush_d) = (self.ffn_up_shexp.qs_ptr, self.ffn_up_shexp.scale_ptr);
        let (mut wdsh_qs, mut wdsh_d) = (self.ffn_down_shexp.qs_ptr, self.ffn_down_shexp.scale_ptr);
        let fn_gu = if self.ffn_gate_shexp.dtype == 4 { &engine.fn_moe_gu_q4_all } else { &engine.fn_moe_gu_q8 };
        fn_gu.launch((16, 9, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wg_qs as *mut _ as *mut c_void, &mut wg_dm as *mut _ as *mut c_void,
            &mut wu_qs as *mut _ as *mut c_void, &mut wu_dm as *mut _ as *mut c_void,
            &mut wgsh_qs as *mut _ as *mut c_void, &mut wgsh_d as *mut _ as *mut c_void,
            &mut wush_qs as *mut _ as *mut c_void, &mut wush_d as *mut _ as *mut c_void,
            &mut pqs as *mut _ as *mut c_void, &mut pds as *mut _ as *mut c_void,
            &mut peids as *mut _ as *mut c_void, &mut pmid_qs as *mut _ as *mut c_void,
            &mut pmid_ds as *mut _ as *mut c_void,
        ])?;
        let fn_dn = if self.ffn_down_shexp.dtype == 4 { &engine.fn_moe_down_hc_q4 } else { &engine.fn_moe_down_hc };
        fn_dn.launch((128, 1, 1), (256, 1, 1), 0, &engine.stream, &mut [
            &mut wd_qs as *mut _ as *mut c_void, &mut wd_dm as *mut _ as *mut c_void,
            &mut wdsh_qs as *mut _ as *mut c_void, &mut wdsh_d as *mut _ as *mut c_void,
            &mut pmid_qs as *mut _ as *mut c_void, &mut pmid_ds as *mut _ as *mut c_void,
            &mut peids as *mut _ as *mut c_void, &mut pew as *mut _ as *mut c_void,
            &mut pinj as *mut _ as *mut c_void, &mut pr as *mut _ as *mut c_void,
        ])?;

        engine.run_hc_mix(self.hc_head_norm.ptr, &self.hc_head_down, &self.hc_head_up, false)?;
        let plog = engine.d_logits.ptr;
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
        Ok(())
    }

    fn upload_inputs(&mut self, engine: &Qwen4Engine, next_token: i32, pos: i32) -> mi50_hal::Result<()> {
        let emb_slice = self.h_emb_pinned.as_slice_mut::<f32>(2048);
        let off = (next_token as usize) * engine.tok_embd_row_bytes;
        dequantize_row(&engine.tok_embd_bytes[off..off + engine.tok_embd_row_bytes], engine.tok_embd_type, emb_slice);
        engine.d_emb_2048.copy_from_host(emb_slice, &engine.stream)?;

        let n_sel = (pos + 1).min(2048);
        let n_split = ((n_sel + 127) / 128).clamp(1, 32);
        let st = self.h_state_pinned.as_slice_mut::<i32>(9);
        let tyx = [engine.rope_pos, engine.rope_pos, engine.rope_pos];
        let blk0_tyx = engine.pos_tyx_history.get((pos & !3) as usize).copied().unwrap_or([pos & !3; 3]);
        st[0] = pos;
        st[1] = pos % 3;
        st[2] = pos % 9;
        st[3] = n_sel;
        st[4] = n_split;
        st[5] = engine.rope_pos;
        st[6] = blk0_tyx[0];
        st[7] = blk0_tyx[1];
        st[8] = blk0_tyx[2];
        let _ = tyx;
        engine.d_step_state.copy_from_host(st, &engine.stream)?;
        Ok(())
    }

    pub fn draft_step(&mut self, engine: &mut Qwen4Engine, next_token: i32, pos: i32) -> mi50_hal::Result<i32> {
        self.upload_inputs(engine, next_token, pos)?;
        if self.draft_graph.is_none() {
            engine.stream.synchronize()?;
            let exec = GraphExec::capture(&engine.stream, || unsafe { self.encode_blk40_graph(engine, true) })?;
            self.draft_graph = Some(exec);
        }
        self.draft_graph.as_ref().unwrap().launch(&engine.stream)?;
        engine.stream.synchronize()?;
        Ok(engine.d_sample_out.as_slice_mut::<i32>(1)[0])
    }

    /// Aggiorna solo la KV cache + indexer pool di blk.40 (salta MoE + lm_head) quando un draft e' accettato o durante prompt step.
    pub fn advance_kv(&mut self, engine: &mut Qwen4Engine, token: i32, pos: i32) -> mi50_hal::Result<()> {
        self.upload_inputs(engine, token, pos)?;
        if self.kv_graph.is_none() {
            engine.stream.synchronize()?;
            let exec = GraphExec::capture(&engine.stream, || unsafe { self.encode_blk40_graph(engine, false) })?;
            self.kv_graph = Some(exec);
        }
        self.kv_graph.as_ref().unwrap().launch(&engine.stream)?;
        Ok(())
    }
}
