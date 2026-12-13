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
__device__ __forceinline__ int paged_kv_pos_seq(const int* __restrict__ page_table, int logical_pos) {
    return (page_table[logical_pos >> 8] << 8) | (logical_pos & 255);
}
__device__ __forceinline__ int paged_pool_blk_seq(const int* __restrict__ page_table, int logical_blk) {
    return (page_table[logical_blk >> 6] << 6) | (logical_blk & 63);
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
    half*        __restrict__ state_m,    // [32 * 128 * 128] FP16 (U3.1: -50% banda HBM2)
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

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128);
    const float2* sk2 = (const float2*)s_k;
    const float2* sq2 = (const float2*)s_q;

    // Step X2.4: Single-pass in VGPR (64 half2 in registri -> 1 sola Read + 1 sola Write HBM2!)
    half2 m_reg[64];
    float mk = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        float2 mv = __half22float2(M_row2[i]);
        mv.x *= decay; mv.y *= decay;
        m_reg[i] = __float22half2_rn(mv);
        float2 kv = sk2[i];
        mk += mv.x * kv.x + mv.y * kv.y;
    }

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        float2 mv = __half22float2(m_reg[i]);
        float2 kv = sk2[i];
        float2 qv = sq2[i];
        mv.x += delta * kv.x;
        mv.y += delta * kv.y;
        M_row2[i] = __float22half2_rn(mv);
        mq += mv.x * qv.x + mv.y * qv.y;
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

// Helper Fase A2.2: Quantizzazione Q8_1 cooperativa su 32 lane per fusione epilogo SSM e QSA
__device__ __forceinline__ void quantize_q8_32lanes_seq(
    float val,
    int sub32,
    int* __restrict__ out_qs_blk,
    half2* __restrict__ out_ds_blk
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    float sum_x = (float)q * d;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_x += __shfl_xor(sum_x, off, 64);
    int qb = (int)(unsigned char)(signed char)q;
    int qb1 = __shfl_xor(qb, 1, 64);
    int w2 = qb | (qb1 << 8);
    int w2_hi = __shfl_xor(w2, 2, 64);
    if ((sub32 & 3) == 0) out_qs_blk[sub32 >> 2] = w2 | (w2_hi << 16);
    if (sub32 == 0) *out_ds_blk = __halves2half2(__float2half(d), __float2half(sum_x));
}

// Fase A2.3: gdn_state_step_q8 (grid(32), block(512)) -> 4 thread per riga (16 half2/thread con #pragma unroll completo => ZERO scratch spill!)
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_state_step_q8(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ z_all,
    const float* __restrict__ beta_all,
    const float* __restrict__ gate_all,
    const float* __restrict__ ssm_norm,
    half*        __restrict__ state_m,
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j = tid >> 2;       // 0..127 (riga j di M_h)
    int q_col = tid & 3;    // 0..3 -> 16 half2 ciascuno
    int hk = h & 15;

    if (tid < 128) {
        s_k[tid] = k_all[hk * 128 + tid];
        s_q[tid] = q_all[hk * 128 + tid];
    }
    __syncthreads();

    float decay = __expf(gate_all[h]);
    float beta  = beta_all[h];
    float vj    = v_all[h * 128 + j];

    int col_base = q_col * 16;
    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    const float2* sk2 = (const float2*)s_k + col_base;
    const float2* sq2 = (const float2*)s_q + col_base;

    half2 m_reg[16];
    float mk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(M_row2[i]);
        mv.x *= decay; mv.y *= decay;
        m_reg[i] = __float22half2_rn(mv);
        float2 kv = sk2[i];
        mk += mv.x * kv.x + mv.y * kv.y;
    }
    mk += __shfl_xor(mk, 1, 64);
    mk += __shfl_xor(mk, 2, 64);

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(m_reg[i]);
        float2 kv = sk2[i];
        float2 qv = sq2[i];
        mv.x += delta * kv.x;
        mv.y += delta * kv.y;
        M_row2[i] = __float22half2_rn(mv);
        mq += mv.x * qv.x + mv.y * qv.y;
    }
    mq += __shfl_xor(mq, 1, 64);
    mq += __shfl_xor(mq, 2, 64);

    if (q_col == 0) {
        s_oval[j] = mq * 0.0883883476f;
    }
    __syncthreads();

    if (tid < 128) {
        float o_val = s_oval[tid];
        float wsum = wave64_sum_dpp_seq(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();

    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid(z_all[h * 128 + tid]);
        int gb = h * 4 + (tid >> 5);
        quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

// ============================================================================
// 2. QSA FLASH DECODE GQA 8:1 â€” P05 SPLIT-K SU POSIZIONI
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
    float*       __restrict__ part_acc,   // [16 * 32 * 256]
    const int*   __restrict__ page_table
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
        int pos = paged_kv_pos_seq(page_table, sel_idxs[i]);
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
    const float* __restrict__ ple_key_f32,   // [8192] (giÃ  proiettato)
    const float* __restrict__ ple_val_f32,   // [2048] (giÃ  proiettato)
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
    // Fix U1: uint4 contiene 8 half, quindi il numero di uint4 per riga e' k >> 3 (K/8)
    int k8 = k >> 3;
    float acc = 0.0f;
    for (int i = lane_id; i < k8; i += 64) {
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
// FASE U3: Wrapper statici per HIP Graph Capture (parametri da DeviceStepState)
// state[0]=pos, state[1]=hist_pos_3, state[2]=hist_pos_9, state[3]=n_sel, state[4]=n_split
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 16)
void qsa_flash_decode_split_g(
    const float* __restrict__ q_all,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ sel_idxs,
    const int*   __restrict__ state,
    float*       __restrict__ part_m,
    float*       __restrict__ part_l,
    float*       __restrict__ part_acc,
    const int*   __restrict__ page_table
) {
    int n_sel   = state[3];
    int n_split = state[4];
    int h = blockIdx.x;
    int s = blockIdx.y;
    if (s >= n_split) return;
    int kv = h >> 3;
    int lane = threadIdx.x;
    int d0 = lane * 4;
    const float* qh = q_all + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    int i = start;
    for (; i + 3 < end; i += 4) {
        int p0 = paged_kv_pos_seq(page_table, sel_idxs[i + 0]);
        int p1 = paged_kv_pos_seq(page_table, sel_idxs[i + 1]);
        int p2 = paged_kv_pos_seq(page_table, sel_idxs[i + 2]);
        int p3 = paged_kv_pos_seq(page_table, sel_idxs[i + 3]);
        uint2 ku0 = *(const uint2*)(k_cache + ((size_t)p0 * 2 + kv) * 256 + d0);
        uint2 ku1 = *(const uint2*)(k_cache + ((size_t)p1 * 2 + kv) * 256 + d0);
        uint2 ku2 = *(const uint2*)(k_cache + ((size_t)p2 * 2 + kv) * 256 + d0);
        uint2 ku3 = *(const uint2*)(k_cache + ((size_t)p3 * 2 + kv) * 256 + d0);
        uint2 vu0 = *(const uint2*)(v_cache + ((size_t)p0 * 2 + kv) * 256 + d0);
        uint2 vu1 = *(const uint2*)(v_cache + ((size_t)p1 * 2 + kv) * 256 + d0);
        uint2 vu2 = *(const uint2*)(v_cache + ((size_t)p2 * 2 + kv) * 256 + d0);
        uint2 vu3 = *(const uint2*)(v_cache + ((size_t)p3 * 2 + kv) * 256 + d0);

        uint2 kus[4] = { ku0, ku1, ku2, ku3 };
        uint2 vus[4] = { vu0, vu1, vu2, vu3 };
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const half* kp = (const half*)&kus[u];
            const half* vp = (const half*)&vus[u];
            float2 kf01 = __half22float2(*(const half2*)kp);
            float2 kf23 = __half22float2(*(const half2*)(kp + 2));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_seq(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)vp);
            float2 vf23 = __half22float2(*(const half2*)(vp + 2));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
    }
    for (; i < end; ++i) {
        int pos = paged_kv_pos_seq(page_table, sel_idxs[i]);
        uint2 ku = *(const uint2*)(k_cache + ((size_t)pos * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + ((size_t)pos * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_seq(qk) * kq_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float p = __expf(score - m_new);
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
void qsa_flash_decode_reduce_g(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    const float* __restrict__ gate_all,
    const int*   __restrict__ state,
    float*       __restrict__ out_all
) {
    int n_split = state[4];
    int h = blockIdx.x;
    int tid = threadIdx.x;
    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m[h * 32 + s]);
    float l_g = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        float m_s = part_m[h * 32 + s];
        float alpha = __expf(m_s - m_g);
        l_g += part_l[h * 32 + s] * alpha;
        acc += part_acc[(size_t)(h * 32 + s) * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    out_all[h * 256 + tid] = o * fast_sigmoid(gate_all[h * 256 + tid]);
}

// Fase A2.2: qsa_flash_decode_reduce_q8_g â€” uscita Q8 diretta in-kernel (elimina 10 chiamate/token a quantize_f32_to_q8_lin!)
extern "C" __global__ void qsa_flash_decode_reduce_q8_g(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    const float* __restrict__ gate_all,
    const int*   __restrict__ state,
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds
) {
    int n_split = state[4];
    int h = blockIdx.x;
    int tid = threadIdx.x;
    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m[h * 32 + s]);
    float l_g = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        float m_s = part_m[h * 32 + s];
        float alpha = __expf(m_s - m_g);
        l_g += part_l[h * 32 + s] * alpha;
        acc += part_acc[(size_t)(h * 32 + s) * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float out_v = o * fast_sigmoid(gate_all[h * 256 + tid]);
    int gb = h * 8 + (tid >> 5);
    quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

extern "C" __global__ void qsa_qkv_rope_store_g(
    const float* __restrict__ q_full, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int*   __restrict__ state,
    float*       __restrict__ q_out, float* __restrict__ gate_out,
    half*        __restrict__ k_cache, half* __restrict__ v_cache,
    const int*   __restrict__ page_table
) {
    int kv_pos = paged_kv_pos_seq(page_table, state[0]);
    int rope_pos = state[5];
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int b = blockIdx.x, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const float* src = (b < 16) ? (q_full + b * 512) : (k_raw + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;
    float x = src[tid];
    float wsum = wave64_sum_dpp_seq(x * x);
    if (lane == 0) s_red[wave_id] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 256.0f + 1e-6f);
    s_vec[tid] = x * rms * nw[tid];
    __syncthreads();
    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        float theta = (float)rope_pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    if (b < 16) {
        q_out[b * 256 + tid] = out_v;
        gate_out[b * 256 + tid] = q_full[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        size_t coff = ((size_t)kv_pos * 2 + kv) * 256 + tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(v_raw[kv * 256 + tid]);
    }
}

extern "C" __global__ void gdn_conv_l2_norm_g(
    const float* __restrict__ qkv_12288, const float* __restrict__ ba_64,
    const float* __restrict__ conv1d_w, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    float*       __restrict__ conv_hist, const int* __restrict__ state,
    float*       __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float*       __restrict__ beta_out, float* __restrict__ gate_out
) {
    int hist_pos = state[1];
    __shared__ float s_q[128], s_k[128];
    int b = blockIdx.x, tid = threadIdx.x;
    int p1 = (hist_pos + 2) % 3, p2 = (hist_pos + 1) % 3;
    for (int i = tid; i < 128; i += 128) {
        int ch = b * 128 + i;
        float x = qkv_12288[ch];
        float c0 = conv_hist[p2 * 8192 + ch], c1 = conv_hist[p1 * 8192 + ch];
        conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu(conv1d_w[ch * 4 + 0] * 0.0f + conv1d_w[ch * 4 + 1] * c0 + conv1d_w[ch * 4 + 2] * c1 + conv1d_w[ch * 4 + 3] * x);
        if (b < 16) s_q[i] = y;
        else if (b < 32) s_k[i] = y;
        else v_out[(b - 32) * 128 + i] = y;
    }
    __syncthreads();
    if (b < 32) {
        float* buf = (b < 16) ? s_q : s_k;
        float val = buf[tid];
        float ss = wave64_sum_dpp_seq(val * val);
        __shared__ float s_w[2];
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        __syncthreads();
        float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        if (b < 16) q_out[b * 128 + tid] = val * inv;
        else k_out[(b - 16) * 128 + tid] = val * inv;
    }
    if (b == 0 && tid < 32) {
        float b_raw = ba_64[tid], a_raw = ba_64[32 + tid];
        beta_out[tid] = fast_sigmoid(b_raw);
        float sp = log1pf(__expf(a_raw + dt_bias[tid]));
        gate_out[tid] = ssm_a[tid] * sp;
    }
}

extern "C" __global__ void qsa_indexer_select_g(
    const int* __restrict__ state, int* __restrict__ out_idxs, int* __restrict__ out_n_sel
) {
    int pos = state[0];
    int n_sel = (pos + 1 < 2048) ? (pos + 1) : 2048;
    int start = (pos + 1 > 2048) ? (pos + 1 - 2048) : 0;
    for (int i = threadIdx.x; i < n_sel; i += blockDim.x) out_idxs[i] = start + i;
    if (threadIdx.x == 0) *out_n_sel = n_sel;
}

// Step X1: wrapper Graph per PLE Layer 1
extern "C" __global__ void ple_inject_layer1_g(
    const float* __restrict__ ple_key_f32,   // [8192] (giÃ  proiettato)
    const float* __restrict__ ple_val_f32,   // [2048] (giÃ  proiettato)
    const float* __restrict__ norm_key_w,    // [8192]
    const float* __restrict__ norm_qry_w,    // [8192]
    const float* __restrict__ norm_conv_w,   // [8192]
    const half*  __restrict__ conv1d_w,      // [4 * 8192] F16
    float*       __restrict__ conv_hist,     // [9 * 8192]
    const int*   __restrict__ state,         // state[2] = step % 9
    float*       __restrict__ res_hc         // [8192]
) {
    int hist_pos = state[2];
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
// FASE B3: QSA Sparse Indexer Top-2048 (per contesto reale fino a 200K+ token!)
// 1. qsa_indexer_prep_g (grid(5, 1, 1), block(128, 1, 1)):
//    - block 0..3: RMSNorm + NeoX RoPE(64) + Q8_1 su q_idx[4][128]
//    - block 4: salva k_raw in ring [4, 128]; al completamento blocco da 4 ((pos&3)==3)
//      media i 4 k_raw, applica RMSNorm + NeoX RoPE(64) @ (pos&~3) -> Q8_0 in pool_cache!
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_prep_g(
    const float* __restrict__ q_idx,       // [4 * 128]
    const float* __restrict__ k_raw,       // [128]
    const float* __restrict__ q_norm_w,    // [128]
    const float* __restrict__ k_norm_w,    // [128]
    const int*   __restrict__ state,       // state[0] = pos
    float*       __restrict__ k_raw_ring,  // [4 * 128]
    int*         __restrict__ out_q_qs,    // [16 * 8]
    half2*       __restrict__ out_q_ds,    // [16]
    int*         __restrict__ pool_qs,     // [max_blocks * 4 * 8]
    half*        __restrict__ pool_d,      // [max_blocks * 4]
    const int*   __restrict__ page_table
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int b = blockIdx.x;
    int tid = threadIdx.x;

    if (b < 4) {
        float x = q_idx[b * 128 + tid];
        float wsum = wave64_sum_dpp_seq(x * x);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = x * rms * q_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            float theta = (float)state[5] * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        int gb = b * 4 + (tid >> 5);
        quantize_q8_32lanes_seq(out_v, tid & 31, out_q_qs + gb * 8, out_q_ds + gb);
        return;
    }

    int pos = state[0];
    int slot = pos & 3;
    float kv = k_raw[tid];
    k_raw_ring[slot * 128 + tid] = kv;
    if (slot != 3) return;

    float mean_k = 0.25f * (
        k_raw_ring[0 * 128 + tid] +
        k_raw_ring[1 * 128 + tid] +
        k_raw_ring[2 * 128 + tid] +
        kv
    );
    float wsum = wave64_sum_dpp_seq(mean_k * mean_k);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = mean_k * rms * k_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = (pair % 3 == 1 && pair < 33) ? state[7]
                 : (pair % 3 == 2 && pair < 30) ? state[8]
                 : state[6];
        float theta = (float)mpos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    // Quantizza in Q8_0 (4 sub-blocchi da 32 per blocco da 128)
    int sub32 = tid & 31;
    float amax = fabsf(out_v);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(out_v * id)));
    int qb = (int)(unsigned char)(signed char)q;
    int qb1 = __shfl_xor(qb, 1, 64);
    int w2 = qb | (qb1 << 8);
    int w2_hi = __shfl_xor(w2, 2, 64);

    int blk_idx = paged_pool_blk_seq(page_table, pos >> 2);
    size_t gb = (size_t)blk_idx * 4 + (tid >> 5);
    if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
    if (sub32 == 0) pool_d[gb] = __float2half(d);
}

// Helper monotonico 1024-bin per pre-filtraggio ultra-fine su 60 CU
__device__ __forceinline__ int idx_score_to_bin(unsigned int u) {
    if (u == 0u) return 0;
    int exp = (int)((u >> 23) & 0xFFu);
    if (exp < 119) return 1;
    if (exp <= 133) return 2 + (exp - 119) * 64 + (int)((u >> 17) & 63u); // 2..961
    int off = exp - 134;
    return 962 + (off < 61 ? off : 61); // 962..1023
}

__device__ __forceinline__ unsigned int idx_bin_to_umin(int bin) {
    if (bin <= 0) return 0u;
    if (bin == 1) return 1u;
    if (bin <= 961) {
        int d = bin - 2;
        int exp = 119 + (d >> 6);
        int sub = d & 63;
        return ((unsigned int)exp << 23) | ((unsigned int)sub << 17);
    }
    int exp = 134 + (bin - 962);
    return (unsigned int)exp << 23;
}

// 2. qsa_indexer_score_blocks_g (grid(120, 1, 1), block(256, 1, 1)):
//    Calcola score ReLU-dot via sdot4 E accumula istogramma 1024-bin in global L2!
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_score_blocks_g(
    const int*   __restrict__ q_qs,        // [4 * 4 * 8]
    const half2* __restrict__ q_ds,        // [4 * 4]
    const int*   __restrict__ pool_qs,     // [max_blocks * 4 * 8]
    const half*  __restrict__ pool_d,      // [max_blocks * 4]
    const int*   __restrict__ state,       // state[0] = pos
    float*       __restrict__ out_scores,  // [max_blocks]
    int*         __restrict__ out_hist1024,// [1024] (azzerato dal select precedente)
    const int*   __restrict__ page_table
) {
    int pos = state[0];
    if (pos < 2048) return;
    int n_pool = (pos + 1) >> 2;

    __shared__ int   s_qqs[16 * 8];
    __shared__ half2 s_qds[16];
    __shared__ int   s_hist[1024];

    int tid = threadIdx.x;
    if (tid < 128) s_qqs[tid] = q_qs[tid];
    if (tid < 16)  s_qds[tid] = q_ds[tid];
    s_hist[tid + 0]   = 0;
    s_hist[tid + 256] = 0;
    s_hist[tid + 512] = 0;
    s_hist[tid + 768] = 0;
    __syncthreads();

    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk_in_wave = lane >> 2; // 0..15
    int k4 = lane & 3;           // 0..3

    int g_wave = blockIdx.x * 4 + wave_id;
    int stride = 120 * 4 * 16; // 7680 blocchi per pass

    int qv[4][8];
    float qd[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int qb = h * 4 + k4;
        qd[h] = __half2float(s_qds[qb].x);
        const int* qp = s_qqs + qb * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) qv[h][j] = qp[j];
    }

    for (int b = g_wave * 16 + blk_in_wave; b < n_pool; b += stride) {
        size_t gb = (size_t)paged_pool_blk_seq(page_table, b) * 4 + k4;
        int4 k0 = ((const int4*)pool_qs)[gb * 2];
        int4 k1 = ((const int4*)pool_qs)[gb * 2 + 1];
        float kd = __half2float(pool_d[gb]);

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(k0.x, qv[h][0], dot, false);
            dot = __builtin_amdgcn_sdot4(k0.y, qv[h][1], dot, false);
            dot = __builtin_amdgcn_sdot4(k0.z, qv[h][2], dot, false);
            dot = __builtin_amdgcn_sdot4(k0.w, qv[h][3], dot, false);
            dot = __builtin_amdgcn_sdot4(k1.x, qv[h][4], dot, false);
            dot = __builtin_amdgcn_sdot4(k1.y, qv[h][5], dot, false);
            dot = __builtin_amdgcn_sdot4(k1.z, qv[h][6], dot, false);
            dot = __builtin_amdgcn_sdot4(k1.w, qv[h][7], dot, false);
            float hs = qd[h] * kd * (float)dot;
            hs += __shfl_xor(hs, 1, 64);
            hs += __shfl_xor(hs, 2, 64);
            if (k4 == 0) total += fmaxf(0.0f, hs);
        }
        if (k4 == 0) {
            float sc = total * 0.0883883476f;
            out_scores[b] = sc;
            int bin = idx_score_to_bin(__float_as_uint(sc));
            atomicAdd(&s_hist[bin], 1);
        }
    }
    __syncthreads();
    for (int k = tid; k < 1024; k += 256) {
        int hc = s_hist[k];
        if (hc > 0) atomicAdd(&out_hist1024[k], hc);
    }
}

// 3a. qsa_indexer_cand_filter_g (grid(60, 1, 1), block(256, 1, 1)):
//     Estrae da 50.000 blocchi solo i <=16384 candidati >= T_low in un singolo pass su 60 CU!
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_cand_filter_g(
    const float* __restrict__ scores,       // [max_blocks]
    const int*   __restrict__ hist1024,     // [1024]
    const int*   __restrict__ state,        // state[0] = pos
    unsigned int* __restrict__ cand_u,      // [16384]
    int*         __restrict__ cand_b,       // [16384]
    int*         __restrict__ cand_cnt,     // [1] (azzerato prima del lancio)
    unsigned int* __restrict__ out_t_low    // [1]
) {
    int pos = state[0];
    if (pos < 2048) return;
    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;

    __shared__ int s_bin[1024];
    __shared__ unsigned int s_tlow;
    __shared__ int s_chosen_bin;
    __shared__ int s_rem_zero;

    int tid = threadIdx.x;
    s_bin[tid + 0]   = hist1024[tid + 0];
    s_bin[tid + 256] = hist1024[tid + 256];
    s_bin[tid + 512] = hist1024[tid + 512];
    s_bin[tid + 768] = hist1024[tid + 768];
    __syncthreads();

    if (tid == 0) {
        int r = n_top;
        int ch = 0;
        for (int bin = 1023; bin >= 0; --bin) {
            int c = s_bin[bin];
            if (c >= r) { ch = bin; break; }
            r -= c;
        }
        s_chosen_bin = ch;
        s_tlow = idx_bin_to_umin(ch);
        s_rem_zero = (ch == 0) ? r : 0;
        if (blockIdx.x == 0) *out_t_low = s_tlow;
    }
    __syncthreads();

    unsigned int t_low = s_tlow;
    int chosen_bin = s_chosen_bin;
    int stride = 60 * 256;

    for (int b_base = blockIdx.x * 256; b_base < n_pool; b_base += stride) {
        int b = b_base + tid;
        unsigned int u = 0u;
        bool take = false;
        if (b < n_pool) {
            u = __float_as_uint(fmaxf(0.0f, scores[b]));
            if (chosen_bin == 0) {
                take = (u > 0u || b < s_rem_zero + 512);
            } else {
                take = (u >= t_low);
            }
        }
        unsigned long long mask = __ballot(take);
        if (mask != 0ULL) {
            int n_wave = __popcll(mask);
            int base_slot = 0;
            if ((tid & 63) == 0) base_slot = atomicAdd(cand_cnt, n_wave);
            base_slot = __shfl(base_slot, 0, 64);
            if (take) {
                unsigned long long lt_mask = mask & ((1ULL << (tid & 63)) - 1ULL);
                int slot = base_slot + __popcll(lt_mask);
                if (slot < 16384) {
                    cand_u[slot] = u;
                    cand_b[slot] = b;
                }
            }
        }
    }
}

// 3b. qsa_indexer_select_top2048_g (grid(1, 1, 1), block(1024, 1, 1)):
//     Azzera hist1024[0..1023] e cand_cnt[0] a fine kernel per il layer successivo!
extern "C" __global__ __launch_bounds__(1024, 1)
void qsa_indexer_select_top2048_g(
    const float*        __restrict__ scores,
    const unsigned int* __restrict__ cand_u,
    const int*          __restrict__ cand_b,
    int*                __restrict__ cand_cnt_ptr,
    int*                __restrict__ hist1024,
    const int*          __restrict__ state,
    int*                __restrict__ out_sel_idxs
) {
    int pos = state[0];
    int tid = threadIdx.x;
    hist1024[tid] = 0;

    if (pos < 2048) {
        if (tid == 0) *cand_cnt_ptr = 0;
        for (int i = tid; i <= pos; i += 1024) out_sel_idxs[i] = i;
        return;
    }

    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;
    int total_cands = *cand_cnt_ptr;
    bool use_cands = (total_cands > 0 && total_cands <= 16384);
    int n_items = use_cands ? total_cands : n_pool;

    __shared__ int s_hist[4][256];
    __shared__ int s_bin[256];
    __shared__ int s_chosen;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ int s_tie_cnt;

    unsigned int prefix = 0u;
    unsigned int mask = 0u;
    int rem = n_top;
    int sub_h = tid >> 8;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[sub_h][tid & 255] = 0;
        __syncthreads();

        for (int idx = tid; idx < n_items; idx += 1024) {
            unsigned int u = use_cands ? cand_u[idx] : __float_as_uint(fmaxf(0.0f, scores[idx]));
            if ((u & mask) == prefix) {
                atomicAdd(&s_hist[sub_h][(u >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        if (tid < 256) {
            s_bin[tid] = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
        }
        __syncthreads();

        if (tid == 0) {
            int r = rem;
            int ch = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int c = s_bin[bin];
                if (c >= r) { ch = bin; break; }
                r -= c;
            }
            s_chosen = ch;
            s_rem = r;
        }
        __syncthreads();

        prefix |= ((unsigned int)s_chosen << shift);
        mask |= (0xFFu << shift);
        rem = s_rem;
    }

    if (tid == 0) {
        s_out_cnt = 0;
        s_tie_cnt = 0;
        *cand_cnt_ptr = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < n_items; idx += 1024) {
        unsigned int u = use_cands ? cand_u[idx] : __float_as_uint(fmaxf(0.0f, scores[idx]));
        int b = use_cands ? cand_b[idx] : idx;
        bool take = (u > prefix);
        if (u == prefix) {
            if (atomicAdd(&s_tie_cnt, 1) < rem) take = true;
        }
        if (take) {
            int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < n_top) {
                int base = b * 4;
                out_sel_idxs[slot * 4 + 0] = base + 0;
                out_sel_idxs[slot * 4 + 1] = base + 1;
                out_sel_idxs[slot * 4 + 2] = base + 2;
                out_sel_idxs[slot * 4 + 3] = base + 3;
            }
        }
    }
    if (tid < tail_len) {
        out_sel_idxs[n_top * 4 + tid] = n_pool * 4 + tid;
    }
}



// ============================================================================
// T02-Q5: GDN State Step splittato su 128 WG (60 CU sature) + OutNorm Q8
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gdn_state_update_s4(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ beta_all,
    const float* __restrict__ gate_all,
    half*        __restrict__ state_m,
    float*       __restrict__ out_oval
) {
    // Grid: (32, 4, 1) -> 128 WG su 60 CU, 8 thread/riga, 8 half2/thread
    __shared__ float s_k[128];
    __shared__ float s_q[128];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j = (blockIdx.y << 5) + (tid >> 3);
    int q_col = tid & 7;
    int hk = h & 15;
    int col_base = q_col * 8;

    if (tid < 128) {
        s_k[tid] = k_all[hk * 128 + tid];
        s_q[tid] = q_all[hk * 128 + tid];
    }
    __syncthreads();

    float decay = __expf(gate_all[h]);
    float beta  = beta_all[h];
    float vj    = v_all[h * 128 + j];

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    const float2* sk2 = (const float2*)s_k + col_base;
    const float2* sq2 = (const float2*)s_q + col_base;

    half2 m_reg[8];
    float mk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 mv = __half22float2(M_row2[i]);
        mv.x *= decay; mv.y *= decay;
        m_reg[i] = __float22half2_rn(mv);
        float2 kv = sk2[i];
        mk += mv.x * kv.x + mv.y * kv.y;
    }
    mk += __shfl_xor(mk, 1, 64);
    mk += __shfl_xor(mk, 2, 64);
    mk += __shfl_xor(mk, 4, 64);

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 mv = __half22float2(m_reg[i]);
        float2 kv = sk2[i];
        float2 qv = sq2[i];
        mv.x += delta * kv.x;
        mv.y += delta * kv.y;
        M_row2[i] = __float22half2_rn(mv);
        mq += mv.x * qv.x + mv.y * qv.y;
    }
    mq += __shfl_xor(mq, 1, 64);
    mq += __shfl_xor(mq, 2, 64);
    mq += __shfl_xor(mq, 4, 64);

    if (q_col == 0) {
        out_oval[h * 128 + j] = mq * 0.0883883476f;
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void gdn_out_norm_q8_s4(
    const float* __restrict__ oval,
    const float* __restrict__ z_all,
    const float* __restrict__ ssm_norm,
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds
) {
    __shared__ float s_w[2];
    int h = blockIdx.x;
    int tid = threadIdx.x;

    float o_val = oval[h * 128 + tid];
    float wsum = wave64_sum_dpp_seq(o_val * o_val);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();

    float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
    float out_v = (o_val * rms_inv * ssm_norm[tid]) * fast_sigmoid(z_all[h * 128 + tid]);
    int gb = h * 4 + (tid >> 5);
    quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

// ============================================================================
// PATCH P3: Dual-Graph QSA Dense Fast-Path (< 2048 token)
// Popola solo k_ring/pool_qs senza scoring/filtering Sparse Indexer e legge KV contiguo.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_idx_k_pool_only_g(
    const float* __restrict__ k_raw,       // [128]
    const float* __restrict__ k_norm_w,    // [128]
    const int*   __restrict__ state,       // state[0] = pos
    float*       __restrict__ k_raw_ring,  // [4 * 128]
    int*         __restrict__ pool_qs,     // [max_blocks * 4 * 8]
    half*        __restrict__ pool_d,      // [max_blocks * 4]
    const int*   __restrict__ page_table
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int tid = threadIdx.x;
    int pos = state[0];
    int slot = pos & 3;
    float kv = k_raw[tid];
    k_raw_ring[slot * 128 + tid] = kv;
    if (slot != 3) return;

    float mean_k = 0.25f * (
        k_raw_ring[0 * 128 + tid] +
        k_raw_ring[1 * 128 + tid] +
        k_raw_ring[2 * 128 + tid] +
        kv
    );
    float wsum = wave64_sum_dpp_seq(mean_k * mean_k);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = mean_k * rms * k_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = (pair % 3 == 1 && pair < 33) ? state[7]
                 : (pair % 3 == 2 && pair < 30) ? state[8]
                 : state[6];
        float theta = (float)mpos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    int sub32 = tid & 31;
    float amax = fabsf(out_v);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(out_v * id)));
    int qb = (int)(unsigned char)(signed char)q;
    int qb1 = __shfl_xor(qb, 1, 64);
    int w2 = qb | (qb1 << 8);
    int w2_hi = __shfl_xor(w2, 2, 64);

    int blk_idx = paged_pool_blk_seq(page_table, pos >> 2);
    size_t gb = (size_t)blk_idx * 4 + (tid >> 5);
    if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
    if (sub32 == 0) pool_d[gb] = __float2half(d);
}

extern "C" __global__ __launch_bounds__(64, 4)
void qsa_flash_decode_dense_split_g(
    const float* __restrict__ q_all,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ state,
    float*       __restrict__ part_m,
    float*       __restrict__ part_l,
    float*       __restrict__ part_acc,
    const int*   __restrict__ page_table
) {
    int n_sel   = state[3];
    int n_split = state[4];
    int h = blockIdx.x;
    int s = blockIdx.y;
    if (s >= n_split) return;
    int kv = h >> 3;
    int lane = threadIdx.x;
    int d0 = lane * 4;
    const float* qh = q_all + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    for (int i = start; i < end; ++i) {
        int pp = paged_kv_pos_seq(page_table, i);
        uint2 ku = *(const uint2*)(k_cache + ((size_t)pp * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + ((size_t)pp * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_seq(qk) * kq_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float p = __expf(score - m_new);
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

// ============================================================================
// PATCH T07A: embed_init_hc_sq, ple_inject_layer1_g_sq, gdn_state_step_q8_64, qsa_flash_decode_dense_1step_g
// ============================================================================

// Inizializza res_hc[4, 2048] dall'embedding e scrive direttamente d_hc_sumsq[0..3]
extern "C" __global__ void embed_init_hc_sq(
    const float* __restrict__ emb_2048,
    float*       __restrict__ res_hc_8192,
    float*       __restrict__ out_sumsq
) {
    __shared__ float s_red[4];
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float v = emb_2048[i];
        res_hc_8192[i]        = v;
        res_hc_8192[2048 + i] = v;
        res_hc_8192[4096 + i] = v;
        res_hc_8192[6144 + i] = v;
        sq += v * v;
    }
    float wsum = wave64_sum_dpp_seq(sq);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    if (tid < 4) {
        out_sumsq[tid] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

// PLE Layer 1 con aggiornamento diretto di out_sumsq[0..3] dopo la modifica di res_hc
extern "C" __global__ void ple_inject_layer1_g_sq(
    const float* __restrict__ ple_key_f32,
    const float* __restrict__ ple_val_f32,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_qry_w,
    const float* __restrict__ norm_conv_w,
    const half*  __restrict__ conv1d_w,
    float*       __restrict__ conv_hist,
    const int*   __restrict__ state,
    float*       __restrict__ res_hc,
    float*       __restrict__ out_sumsq
) {
    int hist_pos = state[2];
    __shared__ float s_red[256];
    int tid = threadIdx.x;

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

        float sc = s_red[0] * 0.0220970869f; __syncthreads();
        float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        gates[c] = fast_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }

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
        float sq_new = 0.0f;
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
            float nv = res_hc[u] + gv + cv;
            res_hc[u] = nv;
            sq_new += nv * nv;
        }
        s_red[tid] = sq_new; __syncthreads();
        if (tid < 128) s_red[tid] += s_red[tid + 128]; __syncthreads();
        if (tid < 64)  s_red[tid] += s_red[tid + 64];  __syncthreads();
        if (tid < 32)  s_red[tid] += s_red[tid + 32];  __syncthreads();
        if (tid < 16)  s_red[tid] += s_red[tid + 16];  __syncthreads();
        if (tid < 8)   s_red[tid] += s_red[tid + 8];   __syncthreads();
        if (tid < 4)   s_red[tid] += s_red[tid + 4];   __syncthreads();
        if (tid < 2)   s_red[tid] += s_red[tid + 2];   __syncthreads();
        if (tid == 0) {
            out_sumsq[c] = s_red[0] + s_red[1];
        }
        __syncthreads();
    }
}

// P4.3: GDN State Step su 64 WG (grid(32, 2, 1), block(256, 1, 1)) in 1 solo kernel!
// bounds(256, 2) concede fino a 128 VGPR/thread azzerando lo spill di half2 m_reg[16].
extern "C" __global__ __launch_bounds__(256, 2)
void gdn_state_step_q8_64(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ z_all,
    const float* __restrict__ beta_all,
    const float* __restrict__ gate_all,
    const float* __restrict__ ssm_norm,
    half*        __restrict__ state_m,
    float*       __restrict__ d_gdn_oval, // [32 * 128]
    float*       __restrict__ d_gdn_sq,   // [32 * 2]
    unsigned int* __restrict__ d_gdn_flag,// [32] (inizializzato a 0)
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_oval64[64];
    __shared__ int   s_is_last;

    int h = blockIdx.x;
    int half_id = blockIdx.y; // 0 -> righe 0..63, 1 -> righe 64..127
    int tid = threadIdx.x;
    int j_loc = tid >> 2;
    int j = (half_id << 6) + j_loc;
    int q_col = tid & 3;
    int hk = h & 15;

    if (tid < 128) {
        s_k[tid] = k_all[hk * 128 + tid];
        s_q[tid] = q_all[hk * 128 + tid];
    }
    __syncthreads();

    float decay = __expf(gate_all[h]);
    float beta  = beta_all[h];
    float vj    = v_all[h * 128 + j];

    int col_base = q_col * 16;
    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    const float2* sk2 = (const float2*)s_k + col_base;
    const float2* sq2 = (const float2*)s_q + col_base;

    half2 m_reg[16];
    float mk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(M_row2[i]);
        mv.x *= decay; mv.y *= decay;
        m_reg[i] = __float22half2_rn(mv);
        float2 kv = sk2[i];
        mk += mv.x * kv.x + mv.y * kv.y;
    }
    mk += __shfl_xor(mk, 1, 64);
    mk += __shfl_xor(mk, 2, 64);

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(m_reg[i]);
        float2 kv = sk2[i];
        float2 qv = sq2[i];
        mv.x += delta * kv.x;
        mv.y += delta * kv.y;
        M_row2[i] = __float22half2_rn(mv);
        mq += mv.x * qv.x + mv.y * qv.y;
    }
    mq += __shfl_xor(mq, 1, 64);
    mq += __shfl_xor(mq, 2, 64);

    if (q_col == 0) {
        float ov = mq * 0.0883883476f;
        s_oval64[j_loc] = ov;
        d_gdn_oval[h * 128 + j] = ov;
    }
    __syncthreads();

    if (tid < 64) {
        float ov = s_oval64[tid];
        float sq_half = wave64_sum_dpp_seq(ov * ov);
        if (tid == 0) {
            d_gdn_sq[h * 2 + half_id] = sq_half;
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        unsigned int prev = atomicXor(d_gdn_flag + h, 1u);
        s_is_last = (prev == 1u) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last && tid < 128) {
        float tot_sq = d_gdn_sq[h * 2 + 0] + d_gdn_sq[h * 2 + 1];
        float rms_inv = rsqrtf(tot_sq / 128.0f + 1e-6f);
        float out_v = (d_gdn_oval[h * 128 + tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid(z_all[h * 128 + tid]);
        int gb = h * 4 + (tid >> 5);
        quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

// QSA Dense 1-Step (< 2048): fonde Flash-Decode + Reduce + Gate + Quantize Q8 in 1 solo kernel!
// Grid (16, 1, 1), block (256, 1, 1): 4 wave/WG (split-4 in LDS), elimina 10 lanci reduce_q8 e traffico part_acc.
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_dense_1step_g(
    const float* __restrict__ q_all,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const float* __restrict__ gate_all,
    const int*   __restrict__ state,
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds,
    const int*   __restrict__ page_table
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_a[4][256]; // 4 KB

    int h = blockIdx.x;
    int kv = h >> 3;
    int tid = threadIdx.x;
    int wave_id = tid >> 6; // 0..3
    int lane = tid & 63;
    int d0 = lane << 2;

    int n_sel = state[3];
    int chunk = (n_sel + 3) >> 2;
    int start = wave_id * chunk;
    int end = start + chunk;
    if (end > n_sel) end = n_sel;

    const float* qh = q_all + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;

    for (int i = start; i < end; ++i) {
        int pp = paged_kv_pos_seq(page_table, i);
        uint2 ku = *(const uint2*)(k_cache + ((size_t)pp * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + ((size_t)pp * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_seq(qk) * kq_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float p = __expf(score - m_new);
        float2 vf01 = __half22float2(*(const half2*)vp);
        float2 vf23 = __half22float2(*(const half2*)(vp + 2));
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * vf01.x;
        a1 = a1 * alpha + p * vf01.y;
        a2 = a2 * alpha + p * vf23.x;
        a3 = a3 * alpha + p * vf23.y;
        m_max = m_new;
    }

    if (lane == 0) {
        s_m[wave_id] = m_max;
        s_l[wave_id] = l_sum;
    }
    s_a[wave_id][d0 + 0] = a0;
    s_a[wave_id][d0 + 1] = a1;
    s_a[wave_id][d0 + 2] = a2;
    s_a[wave_id][d0 + 3] = a3;
    __syncthreads();

    float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - m_all) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - m_all) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - m_all) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - m_all) : 0.0f;
    float l_tot = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float o = (s_a[0][tid] * w0 + s_a[1][tid] * w1 + s_a[2][tid] * w2 + s_a[3][tid] * w3) * inv_l;
    float out_v = o * fast_sigmoid(gate_all[h * 256 + tid]);

    int gb = h * 8 + (tid >> 5);
    quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

// ============================================================================
// PATCH T08: embed_init_from_tok_q8_p256, ple_inject_layer1_g_p256, gdn_conv_and_state_step_q8
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4)
void embed_init_from_tok_q8_p256(
    const unsigned char* __restrict__ tok_q8,
    const int*           __restrict__ state,      // state[9] = tok_id
    float*               __restrict__ res_hc_8192,
    float*               __restrict__ out_part256 // [4 * 256]
) {
    __shared__ float s_w[4];
    int tid = threadIdx.x;
    int tok_id = state[9];
    const unsigned char* row = tok_q8 + (size_t)tok_id * 2176;

    int blk = tid >> 2;          // 0..63
    int sub = (tid & 3) * 8;     // 0, 8, 16, 24
    const unsigned char* bp = row + blk * 34;
    float d = __half2float(*(const half*)bp);
    const signed char* qp = (const signed char*)(bp + 2 + sub);

    int base = blk * 32 + sub;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = (float)qp[k] * d;
        int idx = base + k;
        res_hc_8192[idx]        = v;
        res_hc_8192[2048 + idx] = v;
        res_hc_8192[4096 + idx] = v;
        res_hc_8192[6144 + idx] = v;
        sq += v * v;
    }
    float wsum = wave64_sum_dpp_seq(sq);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();

    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        out_part256[0 * 256] = tot;
        out_part256[1 * 256] = tot;
        out_part256[2 * 256] = tot;
        out_part256[3 * 256] = tot;
    } else {
        out_part256[0 * 256 + tid] = 0.0f;
        out_part256[1 * 256 + tid] = 0.0f;
        out_part256[2 * 256 + tid] = 0.0f;
        out_part256[3 * 256 + tid] = 0.0f;
    }
}

extern "C" __global__ void ple_inject_layer1_g_p256(
    const float* __restrict__ ple_key_f32,
    const float* __restrict__ ple_val_f32,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_qry_w,
    const float* __restrict__ norm_conv_w,
    const half*  __restrict__ conv1d_w,
    float*       __restrict__ conv_hist,
    const int*   __restrict__ state,
    float*       __restrict__ res_hc,
    float*       __restrict__ out_part256
) {
    int hist_pos = state[2];
    __shared__ float s_red[256];
    int tid = threadIdx.x;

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

        float sc = s_red[0] * 0.0220970869f; __syncthreads();
        float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        gates[c] = fast_sigmoid(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    }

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
        float sq_new = 0.0f;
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
            float nv = res_hc[u] + gv + cv;
            res_hc[u] = nv;
            sq_new += nv * nv;
        }
        out_part256[c * 256 + tid] = sq_new;
    }
}

// T08.3: Fused GDN Conv1D + L2 Norm + State Step Q8 (-30 kernel/tok, -1.1 MB VRAM traffic)
// Grid (32, 1, 1), block (512, 1, 1)
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_conv_and_state_step_q8(
    const float* __restrict__ qkv_12288,
    const float* __restrict__ ba_64,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float*       __restrict__ conv_hist,
    const int*   __restrict__ state,
    const float* __restrict__ ssm_norm,
    half*        __restrict__ state_m,
    int*         __restrict__ out_qs,
    half2*       __restrict__ out_ds
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_v[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];
    __shared__ float s_beta;
    __shared__ float s_decay;

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int hk = h & 15;
    int hist_pos = state[1];
    int p1 = (hist_pos + 2) % 3;
    int p2 = (hist_pos + 1) % 3;

    if (tid < 128) {
        int ch = hk * 128 + tid;
        float x = qkv_12288[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu(conv1d_w[ch * 4 + 0] * 0.0f + conv1d_w[ch * 4 + 1] * c0 + conv1d_w[ch * 4 + 2] * c1 + conv1d_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_seq(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_q[tid] = y;
    } else if (tid < 256) {
        int i = tid - 128;
        int ch = 2048 + hk * 128 + i;
        float x = qkv_12288[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu(conv1d_w[ch * 4 + 0] * 0.0f + conv1d_w[ch * 4 + 1] * c0 + conv1d_w[ch * 4 + 2] * c1 + conv1d_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_seq(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_k[i] = y;
    } else if (tid < 384) {
        int i = tid - 256;
        int ch = 4096 + h * 128 + i;
        float x = qkv_12288[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        conv_hist[hist_pos * 8192 + ch] = x;
        s_v[i] = fast_silu(conv1d_w[ch * 4 + 0] * 0.0f + conv1d_w[ch * 4 + 1] * c0 + conv1d_w[ch * 4 + 2] * c1 + conv1d_w[ch * 4 + 3] * x);
    } else if (tid == 384) {
        s_beta = fast_sigmoid(ba_64[h]);
        float sp = log1pf(__expf(ba_64[32 + h] + dt_bias[h]));
        s_decay = __expf(ssm_a[h] * sp);
    }
    __syncthreads();

    if (tid < 128) {
        s_q[tid] *= rsqrtf(s_w[0] + s_w[1] + 1e-6f);
    } else if (tid < 256) {
        s_k[tid - 128] *= rsqrtf(s_w[2] + s_w[3] + 1e-6f);
    }
    __syncthreads();

    int j = tid >> 2;
    int q_col = tid & 3;
    float decay = s_decay;
    float beta  = s_beta;
    float vj    = s_v[j];

    int col_base = q_col * 16;
    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    const float2* sk2 = (const float2*)s_k + col_base;
    const float2* sq2 = (const float2*)s_q + col_base;

    half2 m_reg[16];
    float mk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(M_row2[i]);
        mv.x *= decay; mv.y *= decay;
        m_reg[i] = __float22half2_rn(mv);
        float2 kv = sk2[i];
        mk += mv.x * kv.x + mv.y * kv.y;
    }
    mk += __shfl_xor(mk, 1, 64);
    mk += __shfl_xor(mk, 2, 64);

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 mv = __half22float2(m_reg[i]);
        float2 kv = sk2[i];
        float2 qv = sq2[i];
        mv.x += delta * kv.x;
        mv.y += delta * kv.y;
        M_row2[i] = __float22half2_rn(mv);
        mq += mv.x * qv.x + mv.y * qv.y;
    }
    mq += __shfl_xor(mq, 1, 64);
    mq += __shfl_xor(mq, 2, 64);

    if (q_col == 0) {
        s_oval[j] = mq * 0.0883883476f;
    }
    __syncthreads();

    if (tid < 128) {
        float o_val = s_oval[tid];
        float wsum = wave64_sum_dpp_seq(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();

    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        const float* z_all = qkv_12288 + 8192;
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid(z_all[h * 128 + tid]);
        int gb = h * 4 + (tid >> 5);
        quantize_q8_32lanes_seq(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}
