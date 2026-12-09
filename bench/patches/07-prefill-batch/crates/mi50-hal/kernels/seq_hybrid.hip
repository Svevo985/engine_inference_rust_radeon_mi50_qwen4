#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}
__device__ __forceinline__ float softplus_stable(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

// Wave64 full-sum via DPP row shifts (risultato broadcast su tutte le lane).
__device__ __forceinline__ float wave64_sum_dpp_seq(float v) {
    float t;
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        : "+v"(v), "=&v"(t)
    );
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
}

// ============================================================================
// 1. GATED DELTANET STATE STEP (32 value heads, hk = h % 16, state M[128,128] FP32)
// Launch: grid(32, 1, 1), block(128, 1, 1) -> 1 workgroup per value head
// ============================================================================
extern "C" __global__ void gdn_state_step(
    const float* __restrict__ q_all,      // [16 * 128] (L2-normalized)
    const float* __restrict__ k_all,      // [16 * 128] (L2-normalized)
    const float* __restrict__ v_all,      // [32 * 128]
    const float* __restrict__ z_all,      // [32 * 128]
    const float* __restrict__ beta_all,   // [32] (already sigmoid)
    const float* __restrict__ gate_all,   // [32] (already softplus * ssm_a)
    const float* __restrict__ ssm_norm,   // [128]
    float*       __restrict__ state_m,    // [32 * 128 * 128] FP32
    float*       __restrict__ out_all     // [32 * 128]
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_out[128];

    int h = blockIdx.x;       // 0..31
    int j = threadIdx.x;      // 0..127 (row j of M_h)
    int hk = h & 15;          // TRAPPOLA #5: hk = h % 16!

    s_k[j] = k_all[hk * 128 + j];
    s_q[j] = q_all[hk * 128 + j];
    __syncthreads();

    float decay = __expf(gate_all[h]);
    float beta  = beta_all[h];
    float vj    = v_all[h * 128 + j];

    float* M_row = state_m + ((size_t)h * 128 + j) * 128;

    // 1. Decay + dot(M[j, :], k)
    float mk = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float m_val = M_row[i] * decay;
        M_row[i] = m_val;
        mk += m_val * s_k[i];
    }

    // 2. Delta update + readout dot(M[j, :], q)
    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float m_new = M_row[i] + delta * s_k[i];
        M_row[i] = m_new;
        mq += m_new * s_q[i];
    }

    const float scale = 0.0883883476f; // 1 / sqrt(128)
    float o_val = mq * scale;
    s_out[j] = o_val * o_val;
    __syncthreads();

    // 3. RMSNorm_128(out) * sigmoid(z) (TRAPPOLA #6: sigmoid!)
    if (j < 64) s_out[j] += s_out[j + 64]; __syncthreads();
    if (j < 32) s_out[j] += s_out[j + 32]; __syncthreads();
    if (j < 16) s_out[j] += s_out[j + 16]; __syncthreads();
    if (j < 8)  s_out[j] += s_out[j + 8];  __syncthreads();
    if (j < 4)  s_out[j] += s_out[j + 4];  __syncthreads();
    if (j < 2)  s_out[j] += s_out[j + 2];  __syncthreads();
    if (j == 0) s_out[0] += s_out[1];
    __syncthreads();

    float rms_inv = rsqrtf(s_out[0] / 128.0f + 1e-6f);
    float zj = z_all[h * 128 + j];
    out_all[h * 128 + j] = (o_val * rms_inv * ssm_norm[j]) * fast_sigmoid(zj);
}

// ============================================================================
// 2. QSA FLASH DECODE GQA 8:1 — P05 SPLIT-K SU POSIZIONI
// Launch fase 1: grid(16, S, 1), block(64, 1, 1) -> 1 wave per (Q head, split).
//   Ogni thread possiede 4 dim (lane*4..lane*4+3): QK dot via wave64_sum_dpp
//   (ZERO __syncthreads nel loop), acc online-softmax in registro.
// Launch fase 2: grid(16, 1, 1), block(256, 1, 1) -> merge degli S partial
//   (max globale + rescale) e write out = acc/l * sigmoid(gate).
// S = ceil(n_sel / 128) clampato a [1, 32]: a pos 2048 -> 16 split da 128 pos.
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 16)
void qsa_flash_decode_split(
    const float* __restrict__ q_all,      // [16 * 256] (normed + IMRoPE)
    const half*  __restrict__ k_cache,    // [max_ctx, 2, 256] FP16
    const half*  __restrict__ v_cache,    // [max_ctx, 2, 256] FP16
    const int*   __restrict__ sel_idxs,   // [n_sel]
    int                       n_sel,
    int                       n_split,
    float*       __restrict__ part_m,     // [16 * 32]
    float*       __restrict__ part_l,     // [16 * 32]
    float*       __restrict__ part_acc    // [16 * 32 * 256]
) {
    int h    = blockIdx.x;   // 0..15
    int s    = blockIdx.y;   // 0..S-1
    int kv   = h >> 3;       // GQA 8:1
    int lane = threadIdx.x;  // 0..63, possiede dim lane*4 .. lane*4+3
    int d0   = lane * 4;

    const float* qh = q_all + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end   = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f; // 1 / sqrt(256)

    for (int i = start; i < end; ++i) {
        int pos = sel_idxs[i];
        const half* kp = k_cache + ((size_t)pos * 2 + kv) * 256 + d0;
        const half* vp = v_cache + ((size_t)pos * 2 + kv) * 256 + d0;

        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_seq(qk) * kq_scale;

        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float p     = __expf(score - m_new);
        float2 vf01 = __half22float2(*(const half2*)vp);
        float2 vf23 = __half22float2(*(const half2*)(vp + 2));

        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * vf01.x;
        a1 = a1 * alpha + p * vf01.y;
        a2 = a2 * alpha + p * vf23.x;
        a3 = a3 * alpha + p * vf23.y;
        m_max = m_new;
    }

    int out_i = h * 32 + s;
    part_m[out_i] = m_max;
    part_l[out_i] = l_sum;
    float* pa = part_acc + (size_t)out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_reduce(
    const float* __restrict__ part_m,     // [16 * 32]
    const float* __restrict__ part_l,     // [16 * 32]
    const float* __restrict__ part_acc,   // [16 * 32 * 256]
    const float* __restrict__ gate_all,   // [16 * 256]
    int                       n_split,
    float*       __restrict__ out_all     // [16 * 256]
) {
    int h   = blockIdx.x;
    int tid = threadIdx.x;

    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m[h * 32 + s]);

    float l_g = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        float m_s = part_m[h * 32 + s];
        float alpha = __expf(m_s - m_g);
        l_g += part_l[h * 32 + s] * alpha;
        acc += part_acc[(size_t)(h * 32 + s) * 256 + tid] * alpha;
    }

    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    out_all[h * 256 + tid] = o * fast_sigmoid(gate_all[h * 256 + tid]);
}

// ============================================================================
// 3. GENERIC Q8_MI50 GEMV (64 threads/row, Wave64 DPP)
// Launch: grid((rows + 3) / 4, 1, 1), block(256, 1, 1) -> 4 waves/block = 4 rows/block
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void q8_mi50_gemv(
    const unsigned char* __restrict__ w_q8, // Q8_MI50 [K, rows] (34B per 32-elem block)
    const float*         __restrict__ x,    // F32 [K]
    float*               __restrict__ y,    // F32 [rows]
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const unsigned char* row_ptr = w_q8 + (size_t)row * (size_t)k_blocks * 34;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        const unsigned char* blk = row_ptr + b * 34;
        float d = __half2float(*(const __half*)(blk + 32));
        const float* xp = x + b * 32;
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            s += (float)((signed char)blk[i]) * xp[i];
        }
        acc += s * d;
    }

    float sum = wave64_sum_dpp_seq(acc);
    if (lane_id == 0) y[row] = sum;
}

// ============================================================================
// 4. QSA QKV SPLIT + RMSNORM + IMROPE(64) + KV CACHE STORE
// ============================================================================
extern "C" __global__ void qsa_qkv_rope_store(
    const float* __restrict__ q_full,   // [8192] ([Q(256)|Gate(256)] x 16)
    const float* __restrict__ k_raw,    // [512] (2 x 256)
    const float* __restrict__ v_raw,    // [512] (2 x 256)
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    int                       pos,
    float*       __restrict__ q_out,    // [16 * 256]
    float*       __restrict__ gate_out, // [16 * 256]
    half*        __restrict__ k_cache,  // [max_ctx, 2, 256]
    half*        __restrict__ v_cache   // [max_ctx, 2, 256]
) {
    // Grid: (18, 1, 1), Block: (256, 1, 1). blockIdx.x 0..15 = Q heads, 16..17 = K/V heads
    __shared__ float s_buf[256];
    __shared__ float s_red[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;

    const float* src = (b < 16) ? (q_full + b * 512) : (k_raw + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;

    if (b < 16) {
        gate_out[b * 256 + tid] = q_full[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        v_cache[((size_t)pos * 2 + kv) * 256 + tid] = __float2half(v_raw[kv * 256 + tid]);
    }

    float val = src[tid];
    s_buf[tid] = val;
    s_red[tid] = val * val;
    __syncthreads();

    if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
    if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
    if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
    if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
    if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
    if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
    if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
    if (tid == 0)  s_red[0]   += s_red[1];
    __syncthreads();

    float rms = rsqrtf(s_red[0] / 256.0f + 1e-6f);
    s_buf[tid] = s_buf[tid] * rms * nw[tid];
    __syncthreads();

    // IMRoPE on first 64 dims (NeoX pairs: i, i+32)
    float out_v = s_buf[tid];
    if (tid < 64) {
        int pair = tid & 31;
        float freq = (float)pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(freq);
        float s = sinf(freq);
        float x0 = s_buf[pair];
        float x1 = s_buf[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (b < 16) {
        q_out[b * 256 + tid] = out_v;
    } else {
        int kv = b - 16;
        k_cache[((size_t)pos * 2 + kv) * 256 + tid] = __float2half(out_v);
    }
}

// ============================================================================
// 5. GDN CONV1D (k=4, d=1) + SILU + L2-NORM + BETA/GATE
// ============================================================================
extern "C" __global__ void gdn_conv_l2_norm(
    const float* __restrict__ qkv_mixed, // [8192]
    const float* __restrict__ ba_raw,    // [64] (32 beta + 32 alpha)
    const float* __restrict__ conv_w,    // [4 * 8192] (layout [k=4, ch=8192])
    const float* __restrict__ ssm_dt,    // [32]
    const float* __restrict__ ssm_a,     // [32]
    float*       __restrict__ conv_hist, // [3 * 8192]
    int                       hist_pos,  // 0, 1, 2
    float*       __restrict__ q_out,     // [16 * 128]
    float*       __restrict__ k_out,     // [16 * 128]
    float*       __restrict__ v_out,     // [32 * 128]
    float*       __restrict__ beta_out,  // [32]
    float*       __restrict__ gate_out   // [32]
) {
    // Grid: (64, 1, 1), Block: (128, 1, 1) -> 1 block per 128-ch head (16 Q, 16 K, 32 V)
    __shared__ float s_x[128];
    __shared__ float s_red[128];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int u = b * 128 + tid;

    int h0 = hist_pos;
    int h1 = (hist_pos + 1) % 3;
    int h2 = (hist_pos + 2) % 3;

    float x0 = conv_hist[h0 * 8192 + u];
    float x1 = conv_hist[h1 * 8192 + u];
    float x2 = conv_hist[h2 * 8192 + u];
    float x3 = qkv_mixed[u];
    conv_hist[h0 * 8192 + u] = x3;

    const float* wp = conv_w + u * 4;
    float cv = fast_silu(wp[0] * x0 + wp[1] * x1 + wp[2] * x2 + wp[3] * x3);

    if (b < 32) {
        s_x[tid] = cv;
        s_red[tid] = cv * cv;
        __syncthreads();
        if (tid < 64) s_red[tid] += s_red[tid + 64]; __syncthreads();
        if (tid < 32) s_red[tid] += s_red[tid + 32]; __syncthreads();
        if (tid < 16) s_red[tid] += s_red[tid + 16]; __syncthreads();
        if (tid < 8)  s_red[tid] += s_red[tid + 8];  __syncthreads();
        if (tid < 4)  s_red[tid] += s_red[tid + 4];  __syncthreads();
        if (tid < 2)  s_red[tid] += s_red[tid + 2];  __syncthreads();
        if (tid == 0) s_red[0]   += s_red[1];
        __syncthreads();
        float inv = rsqrtf(s_red[0] + 1e-6f);
        if (b < 16) q_out[b * 128 + tid] = s_x[tid] * inv;
        else        k_out[(b - 16) * 128 + tid] = s_x[tid] * inv;
    } else {
        v_out[(b - 32) * 128 + tid] = cv;
    }

    if (b == 0 && tid < 32) {
        beta_out[tid] = fast_sigmoid(ba_raw[tid]);
        gate_out[tid] = softplus_stable(ba_raw[32 + tid] + ssm_dt[tid]) * ssm_a[tid];
    }
}

// ============================================================================
// 6. EMBED INIT HC (copia token_embd[2048] nei 4 stream res_hc[8192])
// ============================================================================
extern "C" __global__ void embed_init_hc(
    const float* __restrict__ emb_2048,
    float*       __restrict__ res_hc_8192
) {
    int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += 256) {
        float v = emb_2048[i];
        res_hc_8192[i]        = v;
        res_hc_8192[2048 + i] = v;
        res_hc_8192[4096 + i] = v;
        res_hc_8192[6144 + i] = v;
    }
}

// ============================================================================
// 7. QSA INDEXER SELECT (Top-512 blocks of 4 + tail)
// ============================================================================
extern "C" __global__ void qsa_indexer_select(
    int   pos,
    int*  __restrict__ sel_idxs,
    int*  __restrict__ out_n_sel
) {
    // Fast-path: for pos < 2048, select all [0..=pos]
    int tid = threadIdx.x;
    int n_sel = pos + 1;
    if (n_sel > 2048) n_sel = 2048;
    int start = (pos + 1 > 2048) ? (pos + 1 - 2048) : 0;
    for (int i = tid; i < n_sel; i += 256) {
        sel_idxs[i] = start + i;
    }
    if (tid == 0) *out_n_sel = n_sel;
}

// ============================================================================
// 8. PLE INJECT LAYER 1 (signed-sqrt gate + dilated conv1d d=3, hist=9)
// ============================================================================
extern "C" __global__ void ple_inject_layer1(
    const float* __restrict__ ple_key_f32,   // [8192] (già proiettato)
    const float* __restrict__ ple_val_f32,   // [2048] (già proiettato)
    const float* __restrict__ norm_key_w,    // [8192]
    const float* __restrict__ norm_qry_w,    // [8192]
    const float* __restrict__ norm_conv_w,   // [8192]
    const half*  __restrict__ conv1d_w,      // [4 * 8192] F16
    float*       __restrict__ conv_hist,     // [9 * 8192]
    int                       hist_pos,      // step % 9
    float*       __restrict__ res_hc         // [8192]
) {
    __shared__ float s_red[256];
    int tid = threadIdx.x;

    // Grouped RMSNorm + dot per stream c=0..3
    float gates[4];
    for (int c = 0; c < 4; ++c) {
        const float* kc = ple_key_f32 + c * 2048;
        const float* qc = res_hc + c * 2048;
        float sk = 0.0f, sq = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            sk += kc[i] * kc[i];
            sq += qc[i] * qc[i];
        }
        s_red[tid] = sk; __syncthreads();
        if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
        if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
        if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
        if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
        if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
        if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
        if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
        if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
        float rk = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

        s_red[tid] = sq; __syncthreads();
        if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
        if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
        if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
        if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
        if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
        if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
        if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
        if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
        float rq = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

        float dot = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float kn = kc[i] * rk * norm_key_w[c * 2048 + i];
            float qn = qc[i] * rq * norm_qry_w[c * 2048 + i];
            dot += kn * qn;
        }
        s_red[tid] = dot; __syncthreads();
        if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
        if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
        if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
        if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
        if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
        if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
        if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
        if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();

        float sc = s_red[0] * 0.0220970869f; __syncthreads(); // 1 / sqrt(2048)
        float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        gates[c] = fast_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }

    // Gated value + norm_conv + dilated conv1d (d=3) + double residual
    for (int c = 0; c < 4; ++c) {
        float g = gates[c];
        float sg = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float gv = ple_val_f32[i] * g;
            sg += gv * gv;
        }
        s_red[tid] = sg; __syncthreads();
        if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
        if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
        if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
        if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
        if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
        if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
        if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
        if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
        float rconv = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

        int h_m9 = (hist_pos + 0) % 9;
        int h_m6 = (hist_pos + 3) % 9;
        int h_m3 = (hist_pos + 6) % 9;
        for (int i = tid; i < 2048; i += 256) {
            int u = c * 2048 + i;
            float gv = ple_val_f32[i] * g;
            float x_cur = gv * rconv * norm_conv_w[u];
            float x9 = conv_hist[h_m9 * 8192 + u];
            float x6 = conv_hist[h_m6 * 8192 + u];
            float x3 = conv_hist[h_m3 * 8192 + u];
            conv_hist[h_m9 * 8192 + u] = x_cur;
            const half* wp = conv1d_w + u * 4;
            float cv = fast_silu(
                __half2float(wp[0]) * x9 +
                __half2float(wp[1]) * x6 +
                __half2float(wp[2]) * x3 +
                __half2float(wp[3]) * x_cur
            );
            res_hc[u] += gv + cv;
        }
    }
}

// ============================================================================
// 9. F16 GEMV (PLE key/value + HC down_inject/up) — P03: uint4/float4 vectorized
// 8 half per carico (uint4) + 8 float per carico (2x float4): 4x meno transazioni
// della versione scalare. K e' sempre multiplo di 512 (8192 o 256) => k4 multipla
// di 128, quindi il loop lane-stride 64 coprxe esattamente K senza code.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemv(
    const half*  __restrict__ w_f16,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int rows,
    int k
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* row_ptr = (const uint4*)(w_f16 + (size_t)row * (size_t)k);
    const float4* x_ptr = (const float4*)x;
    int k4 = k >> 2; // float4 per riga di x (K/4)
    float acc = 0.0f;
    for (int i = lane_id; i < k4; i += 64) {
        uint4 wv = row_ptr[i];
        float4 x0 = x_ptr[i << 1];
        float4 x1 = x_ptr[(i << 1) + 1];
        const half2* h = (const half2*)&wv;
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]);
        float2 f3 = __half22float2(h[3]);
        acc += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
             + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
    }
    float sum = wave64_sum_dpp_seq(acc);
    if (lane_id == 0) y[row] = sum;
}

// ============================================================================
// P07 — PREFILL BATCHATO: kernel su B token alla volta.
// ============================================================================

// embed_init batchato: emb[B,2048] -> res[B,8192] (4 stream). grid(B), block(256).
extern "C" __global__ void embed_init_hc_batch(
    const float* __restrict__ emb_b,
    float*       __restrict__ res_b
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x;
    const float* src = emb_b + (size_t)b * 2048;
    float* dst = res_b + (size_t)b * 8192;
    for (int i = tid; i < 2048; i += 256) {
        float v = src[i];
        dst[i] = v; dst[2048 + i] = v; dst[4096 + i] = v; dst[6144 + i] = v;
    }
}

// GDN conv1d + L2 norm batchato. grid(64), block(128): 1 block per head da 128
// channel; loop sequenziale sui B token (l'anello conv_hist e' temporale).
// qkv_b[B,8192], ba_b[B,64] -> q_b[B,2048], k_b[B,2048], v_b[B,4096],
// beta_b[B,32], gate_b[B,32]. conv_hist[3,8192] aggiornato in coda.
extern "C" __global__ void gdn_conv_l2_norm_batch(
    const float* __restrict__ qkv_b,    // [B * 8192]
    const float* __restrict__ ba_b,     // [B * 64]
    const float* __restrict__ conv_w,   // [4 * 8192]
    const float* __restrict__ ssm_dt,   // [32]
    const float* __restrict__ ssm_a,    // [32]
    float*       __restrict__ conv_hist,// [3 * 8192]
    int                       hist_pos0,// pos0 % 3
    int                       B,
    float*       __restrict__ q_out,    // [B * 2048]
    float*       __restrict__ k_out,    // [B * 2048]
    float*       __restrict__ v_out,    // [B * 32 * 128]
    float*       __restrict__ beta_out, // [B * 32]
    float*       __restrict__ gate_out  // [B * 32]
) {
    __shared__ float s_x[128];
    __shared__ float s_red[128];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int u = b * 128 + tid;

    const float* wp = conv_w + u * 4;
    float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

    for (int t = 0; t < B; ++t) {
        int hp = (hist_pos0 + t) % 3;
        int h1 = (hp + 1) % 3;
        int h2 = (hp + 2) % 3;
        float x0 = conv_hist[hp * 8192 + u];
        float x1 = conv_hist[h1 * 8192 + u];
        float x2 = conv_hist[h2 * 8192 + u];
        float x3 = qkv_b[(size_t)t * 8192 + u];
        conv_hist[hp * 8192 + u] = x3;

        float cv = fast_silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);

        if (b < 32) {
            s_x[tid] = cv;
            s_red[tid] = cv * cv;
            __syncthreads();
            if (tid < 64) s_red[tid] += s_red[tid + 64]; __syncthreads();
            if (tid < 32) s_red[tid] += s_red[tid + 32]; __syncthreads();
            if (tid < 16) s_red[tid] += s_red[tid + 16]; __syncthreads();
            if (tid < 8)  s_red[tid] += s_red[tid + 8];  __syncthreads();
            if (tid < 4)  s_red[tid] += s_red[tid + 4];  __syncthreads();
            if (tid < 2)  s_red[tid] += s_red[tid + 2];  __syncthreads();
            if (tid == 0) s_red[0]   += s_red[1];
            __syncthreads();
            float inv = rsqrtf(s_red[0] + 1e-6f);
            if (b < 16) q_out[(size_t)t * 2048 + b * 128 + tid] = s_x[tid] * inv;
            else        k_out[(size_t)t * 2048 + (b - 16) * 128 + tid] = s_x[tid] * inv;
        } else {
            v_out[((size_t)t * 32 + (b - 32)) * 128 + tid] = cv;
        }

        if (b == 0 && tid < 32) {
            beta_out[t * 32 + tid] = fast_sigmoid(ba_b[t * 64 + tid]);
            gate_out[t * 32 + tid] = softplus_stable(ba_b[t * 64 + 32 + tid] + ssm_dt[tid]) * ssm_a[tid];
        }
    }
}

// GDN state step batchato: stato M[32,128,128] sequenziale sui token.
// grid(32), block(128): 1 WG per value head; loop t con float4 sulle righe di M.
extern "C" __global__ void gdn_state_step_batch(
    const float* __restrict__ q_all,   // [B * 16 * 128]
    const float* __restrict__ k_all,   // [B * 16 * 128]
    const float* __restrict__ v_all,   // [B * 32 * 128]
    const float* __restrict__ z_all,   // [B * 32 * 128]
    const float* __restrict__ beta_all,// [B * 32]
    const float* __restrict__ gate_all,// [B * 32]
    const float* __restrict__ ssm_norm,// [128]
    float*       __restrict__ state_m, // [32 * 128 * 128]
    float*       __restrict__ out_all, // [B * 32 * 128]
    int B
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_out[128];

    int h = blockIdx.x;
    int j = threadIdx.x;
    int hk = h & 15;

    const float scale = 0.0883883476f;

    for (int t = 0; t < B; ++t) {
        s_k[j] = k_all[((size_t)t * 16 + hk) * 128 + j];
        s_q[j] = q_all[((size_t)t * 16 + hk) * 128 + j];
        __syncthreads();

        float decay = __expf(gate_all[t * 32 + h]);
        float beta  = beta_all[t * 32 + h];
        float vj    = v_all[((size_t)t * 32 + h) * 128 + j];

        float* M_row = state_m + ((size_t)h * 128 + j) * 128;

        float mk = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i += 4) {
            float4 m4 = *(float4*)(M_row + i);
            float4 k4 = *(float4*)(s_k + i);
            m4.x *= decay; m4.y *= decay; m4.z *= decay; m4.w *= decay;
            *(float4*)(M_row + i) = m4;
            mk += m4.x * k4.x + m4.y * k4.y + m4.z * k4.z + m4.w * k4.w;
        }

        float delta = (vj - mk) * beta;
        float mq = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; i += 4) {
            float4 m4 = *(float4*)(M_row + i);
            float4 k4 = *(float4*)(s_k + i);
            float4 q4 = *(float4*)(s_q + i);
            m4.x += delta * k4.x; m4.y += delta * k4.y; m4.z += delta * k4.z; m4.w += delta * k4.w;
            *(float4*)(M_row + i) = m4;
            mq += m4.x * q4.x + m4.y * q4.y + m4.z * q4.z + m4.w * q4.w;
        }

        float o_val = mq * scale;
        s_out[j] = o_val * o_val;
        __syncthreads();

        if (j < 64) s_out[j] += s_out[j + 64]; __syncthreads();
        if (j < 32) s_out[j] += s_out[j + 32]; __syncthreads();
        if (j < 16) s_out[j] += s_out[j + 16]; __syncthreads();
        if (j < 8)  s_out[j] += s_out[j + 8];  __syncthreads();
        if (j < 4)  s_out[j] += s_out[j + 4];  __syncthreads();
        if (j < 2)  s_out[j] += s_out[j + 2];  __syncthreads();
        if (j == 0) s_out[0] += s_out[1];
        __syncthreads();

        float rms_inv = rsqrtf(s_out[0] / 128.0f + 1e-6f);
        // z vive dentro qkv_b: stride 12288 per token, offset 8192 (righe 8192..12288)
        float zj = z_all[(size_t)t * 12288 + 8192 + h * 128 + j];
        out_all[((size_t)t * 32 + h) * 128 + j] = (o_val * rms_inv * ssm_norm[j]) * fast_sigmoid(zj);
        __syncthreads();
    }
}

// QSA QKV split + RMSNorm + IMRoPE + KV store batchato.
// grid(18, B), block(256): blockIdx.y = token. Come la versione single ma su
// q_full_b[B,8192], k_raw_b[B,512], v_raw_b[B,512], pos = pos0 + t.
extern "C" __global__ void qsa_qkv_rope_store_batch(
    const float* __restrict__ q_full_b, // [B * 8192]
    const float* __restrict__ k_raw_b,  // [B * 512]
    const float* __restrict__ v_raw_b,  // [B * 512]
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    int                       pos0,
    int                       B,
    float*       __restrict__ q_out,    // [B * 16 * 256]
    float*       __restrict__ gate_out, // [B * 16 * 256]
    half*        __restrict__ k_cache,  // [max_ctx, 2, 256]
    half*        __restrict__ v_cache
) {
    __shared__ float s_buf[256];
    __shared__ float s_red[256];
    int b = blockIdx.x;
    int t = blockIdx.y;
    int pos = pos0 + t;
    int tid = threadIdx.x;

    const float* src = (b < 16) ? (q_full_b + (size_t)t * 8192 + b * 512) : (k_raw_b + (size_t)t * 512 + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;

    if (b < 16) {
        gate_out[((size_t)t * 16 + b) * 256 + tid] = q_full_b[(size_t)t * 8192 + b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        v_cache[((size_t)pos * 2 + kv) * 256 + tid] = __float2half(v_raw_b[(size_t)t * 512 + kv * 256 + tid]);
    }

    float val = src[tid];
    s_buf[tid] = val;
    s_red[tid] = val * val;
    __syncthreads();

    if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
    if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
    if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
    if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
    if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
    if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
    if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
    if (tid == 0)  s_red[0]   += s_red[1];
    __syncthreads();

    float rms = rsqrtf(s_red[0] / 256.0f + 1e-6f);
    s_buf[tid] = s_buf[tid] * rms * nw[tid];
    __syncthreads();

    float out_v = s_buf[tid];
    if (tid < 64) {
        int pair = tid & 31;
        float freq = (float)pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(freq);
        float s = sinf(freq);
        float x0 = s_buf[pair];
        float x1 = s_buf[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (b < 16) {
        q_out[((size_t)t * 16 + b) * 256 + tid] = out_v;
    } else {
        int kv = b - 16;
        k_cache[((size_t)pos * 2 + kv) * 256 + tid] = __float2half(out_v);
    }
}

// QSA causal attention batchata: grid(16, B), block(64). Token t attende le
// pos 0..pos0+t (prefisso pieno, come l'indexer identity del decode).
// 4 dim per lane, zero sync nel loop, online softmax in registro.
extern "C" __global__ __launch_bounds__(64, 16)
void qsa_attn_causal_batch(
    const float* __restrict__ q_all,   // [B * 16 * 256]
    const float* __restrict__ gate_all,// [B * 16 * 256]
    const half*  __restrict__ k_cache, // [max_ctx, 2, 256]
    const half*  __restrict__ v_cache,
    int                       pos0,
    float*       __restrict__ out_all  // [B * 16 * 256]
) {
    int h    = blockIdx.x;
    int t    = blockIdx.y;
    int kv   = h >> 3;
    int lane = threadIdx.x;
    int d0   = lane * 4;
    int n_sel = pos0 + t + 1;

    const float* qh = q_all + ((size_t)t * 16 + h) * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;

    for (int p = 0; p < n_sel; ++p) {
        const half* kp = k_cache + ((size_t)p * 2 + kv) * 256 + d0;
        const half* vp = v_cache + ((size_t)p * 2 + kv) * 256 + d0;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_seq(qk) * kq_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float pval  = __expf(score - m_new);
        float2 vf01 = __half22float2(*(const half2*)vp);
        float2 vf23 = __half22float2(*(const half2*)(vp + 2));
        l_sum = l_sum * alpha + pval;
        a0 = a0 * alpha + pval * vf01.x;
        a1 = a1 * alpha + pval * vf01.y;
        a2 = a2 * alpha + pval * vf23.x;
        a3 = a3 * alpha + pval * vf23.y;
        m_max = m_new;
    }

    float o0 = (l_sum > 0.0f) ? a0 / l_sum : 0.0f;
    float o1 = (l_sum > 0.0f) ? a1 / l_sum : 0.0f;
    float o2 = (l_sum > 0.0f) ? a2 / l_sum : 0.0f;
    float o3 = (l_sum > 0.0f) ? a3 / l_sum : 0.0f;
    const float* gp = gate_all + ((size_t)t * 16 + h) * 256 + d0;
    float* op = out_all + ((size_t)t * 16 + h) * 256 + d0;
    op[0] = o0 * fast_sigmoid(gp[0]);
    op[1] = o1 * fast_sigmoid(gp[1]);
    op[2] = o2 * fast_sigmoid(gp[2]);
    op[3] = o3 * fast_sigmoid(gp[3]);
}

// PLE inject batchato: key_b[B,8192], val_b[B,2048] -> res_b[B,8192] += gated
// value + dilated conv1d(d=3, hist=9). grid(1), block(256): loop sequenziale sui
// token (l'anello conv_hist e' temporale), come la versione single-token.
extern "C" __global__ void ple_inject_layer1_batch(
    const float* __restrict__ ple_key_b,  // [B * 8192]
    const float* __restrict__ ple_val_b,  // [B * 2048]
    const float* __restrict__ norm_key_w, // [8192]
    const float* __restrict__ norm_qry_w, // [8192]
    const float* __restrict__ norm_conv_w,// [8192]
    const half*  __restrict__ conv1d_w,   // [4 * 8192] F16
    float*       __restrict__ conv_hist,  // [9 * 8192]
    int                       hist_pos0,  // pos0 % 9
    int                       B,
    float*       __restrict__ res_b       // [B * 8192]
) {
    __shared__ float s_red[256];
    int tid = threadIdx.x;

    for (int t = 0; t < B; ++t) {
        const float* key_t = ple_key_b + (size_t)t * 8192;
        const float* val_t = ple_val_b + (size_t)t * 2048;
        float* res_t = res_b + (size_t)t * 8192;

        float gates[4];
        for (int c = 0; c < 4; ++c) {
            const float* kc = key_t + c * 2048;
            const float* qc = res_t + c * 2048;
            float sk = 0.0f, sq = 0.0f;
            for (int i = tid; i < 2048; i += 256) { sk += kc[i] * kc[i]; sq += qc[i] * qc[i]; }
            s_red[tid] = sk; __syncthreads();
            if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
            if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
            if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
            if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
            if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
            if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
            if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
            if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
            float rk = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

            s_red[tid] = sq; __syncthreads();
            if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
            if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
            if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
            if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
            if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
            if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
            if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
            if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
            float rq = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

            float dot = 0.0f;
            for (int i = tid; i < 2048; i += 256) {
                float kn = kc[i] * rk * norm_key_w[c * 2048 + i];
                float qn = qc[i] * rq * norm_qry_w[c * 2048 + i];
                dot += kn * qn;
            }
            s_red[tid] = dot; __syncthreads();
            if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
            if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
            if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
            if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
            if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
            if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
            if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
            if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();

            float sc = s_red[0] * 0.0220970869f; __syncthreads();
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            gates[c] = fast_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
        }

        for (int c = 0; c < 4; ++c) {
            float g = gates[c];
            float sg = 0.0f;
            for (int i = tid; i < 2048; i += 256) { float gv = val_t[i] * g; sg += gv * gv; }
            s_red[tid] = sg; __syncthreads();
            if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
            if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
            if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
            if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
            if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
            if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
            if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
            if (tid == 0)  s_red[0]   += s_red[1];         __syncthreads();
            float rconv = rsqrtf(s_red[0] / 2048.0f + 1e-6f); __syncthreads();

            int hp = (hist_pos0 + t) % 9;
            int h_m9 = hp;
            int h_m6 = (hp + 3) % 9;
            int h_m3 = (hp + 6) % 9;
            for (int i = tid; i < 2048; i += 256) {
                int u = c * 2048 + i;
                float gv = val_t[i] * g;
                float x_cur = gv * rconv * norm_conv_w[u];
                float x9 = conv_hist[h_m9 * 8192 + u];
                float x6 = conv_hist[h_m6 * 8192 + u];
                float x3 = conv_hist[h_m3 * 8192 + u];
                conv_hist[h_m9 * 8192 + u] = x_cur;
                const half* wp = conv1d_w + u * 4;
                float cv = fast_silu(
                    __half2float(wp[0]) * x9 +
                    __half2float(wp[1]) * x6 +
                    __half2float(wp[2]) * x3 +
                    __half2float(wp[3]) * x_cur
                );
                res_t[u] += gv + cv;
            }
        }
    }
}
