#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// ============================================================================
// T06: Kernel Multi-Agente Weight-Shared per Continuous Batching (-np 3..8)
// I 24.1 GB di pesi Q5 vengono letti UNA SOLA VOLTA da HBM2 per tutti i B slot
// attivi nello step di decode, ammortizzando la banda memoria su MI50 gfx906.
// ============================================================================

__device__ __forceinline__ float fast_sigmoid_mb(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu_mb(float x) {
    return x / (1.0f + __expf(-x));
}
__device__ __forceinline__ int paged_kv_pos_mb(const int* __restrict__ pt, int logical_pos) {
    return (pt[logical_pos >> 8] << 8) | (logical_pos & 255);
}
__device__ __forceinline__ int paged_pool_blk_mb(const int* __restrict__ pt, int logical_blk) {
    return (pt[logical_blk >> 6] << 6) | (logical_blk & 63);
}
__device__ __forceinline__ float softplus_stable_mb(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float wave64_sum_dpp_mb(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8,  64);
    v += __shfl_xor(v, 4,  64);
    v += __shfl_xor(v, 2,  64);
    v += __shfl_xor(v, 1,  64);
    return v;
}

__device__ __forceinline__ float wave64_max_dpp_mb(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8,  64));
    v = fmaxf(v, __shfl_xor(v, 4,  64));
    v = fmaxf(v, __shfl_xor(v, 2,  64));
    v = fmaxf(v, __shfl_xor(v, 1,  64));
    return v;
}

__device__ __forceinline__ float row16_sum_dpp_mb(float v) {
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float row8_sum_dpp_mb(float v) {
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ void quantize_q8_32lanes_mb(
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

__device__ __forceinline__ void q5_unpack_i8_mb(uint4 wq, unsigned int qh, int out_w[8]) {
    unsigned int h0 = (((qh      ) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h4 = (((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h1 = (((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h5 = (((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h2 = (((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h6 = (((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h3 = (((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h7 = (((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u;
    out_w[0] = (int)((wq.x & 0x0F0F0F0Fu) | h0);
    out_w[1] = (int)((wq.y & 0x0F0F0F0Fu) | h1);
    out_w[2] = (int)((wq.z & 0x0F0F0F0Fu) | h2);
    out_w[3] = (int)((wq.w & 0x0F0F0F0Fu) | h3);
    out_w[4] = (int)(((wq.x >> 4) & 0x0F0F0F0Fu) | h4);
    out_w[5] = (int)(((wq.y >> 4) & 0x0F0F0F0Fu) | h5);
    out_w[6] = (int)(((wq.z >> 4) & 0x0F0F0F0Fu) | h6);
    out_w[7] = (int)(((wq.w >> 4) & 0x0F0F0F0Fu) | h7);
}

// 1. Embed init multi-slot: grid(8, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void embed_init_hc_mb(
    const float* __restrict__ emb_batch,    // [B, 2048]
    float*       __restrict__ res_hc_batch  // [B, 8192]
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    float v = emb_batch[(size_t)b * 2048 + i];
    float* dst = res_hc_batch + (size_t)b * 8192;
    dst[0 * 2048 + i] = v;
    dst[1 * 2048 + i] = v;
    dst[2 * 2048 + i] = v;
    dst[3 * 2048 + i] = v;
}

// 2. PLE inject layer 1 multi-slot: grid(1, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void ple_inject_layer1_mb(
    const float*  __restrict__ ple_key_batch,   // [B, 8192]
    const float*  __restrict__ ple_val_batch,   // [B, 2048]
    const float*  __restrict__ norm_key_w,
    const float*  __restrict__ norm_qry_w,
    const float*  __restrict__ norm_conv_w,
    const half*   __restrict__ conv1d_w,
    float* const* __restrict__ conv_hist_ptrs,  // [n_slots]
    const int*    __restrict__ slot_ids,        // [B]
    const int*    __restrict__ step_states,     // [B, 9]
    float*        __restrict__ res_hc_batch     // [B, 8192]
) {
    __shared__ float s_red[256];
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int slot_id = slot_ids[b];
    int hist_pos = step_states[b * 9 + 2];
    float* conv_hist = conv_hist_ptrs[slot_id];
    const float* ple_key_f32 = ple_key_batch + (size_t)b * 8192;
    const float* ple_val_f32 = ple_val_batch + (size_t)b * 2048;
    float* res_hc = res_hc_batch + (size_t)b * 8192;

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
        gates[c] = fast_sigmoid_mb(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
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
        for (int i = tid; i < 2048; i += 256) {
            int u = c * 2048 + i;
            float gv = ple_val_f32[i] * g;
            float x_cur = gv * rconv * norm_conv_w[u];
            float x9 = conv_hist[h_m9 * 8192 + u];
            float x6 = conv_hist[h_m6 * 8192 + u];
            float x3 = conv_hist[h_m3 * 8192 + u];
            conv_hist[h_m9 * 8192 + u] = x_cur;
            const half* wp = conv1d_w + u * 4;
            float cv = fast_silu_mb(
                __half2float(wp[0]) * x9 +
                __half2float(wp[1]) * x6 +
                __half2float(wp[2]) * x3 +
                __half2float(wp[3]) * x_cur
            );
            res_hc[u] += gv + cv;
        }
    }
}

// 3. HC RMSNorm + Q8 multi-slot: grid(4, B, 1), block(512, 1, 1)
extern "C" __global__ __launch_bounds__(512, 2)
void hc_rms_norm_q8_mb(
    const float* __restrict__ res_hc_batch, // [B, 8192]
    const float* __restrict__ w_norm,       // [8192]
    float*       __restrict__ out_xn_batch, // [B, 8192]
    int*         __restrict__ out_qs_batch, // [B, 256 * 8]
    half2*       __restrict__ out_ds_batch  // [B, 256]
) {
    __shared__ float s_w[8];
    int c = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    int off_c = b * 8192 + c * 2048;
    float x0 = res_hc_batch[off_c + tid * 4 + 0];
    float x1 = res_hc_batch[off_c + tid * 4 + 1];
    float x2 = res_hc_batch[off_c + tid * 4 + 2];
    float x3 = res_hc_batch[off_c + tid * 4 + 3];
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    float wsum = wave64_sum_dpp_mb(ss);
    if (lane == 0) s_w[wave_id] = wsum;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7]) / 2048.0f + 1e-6f);

    int base_w = c * 2048 + tid * 4;
    float y0 = x0 * inv * w_norm[base_w + 0];
    float y1 = x1 * inv * w_norm[base_w + 1];
    float y2 = x2 * inv * w_norm[base_w + 2];
    float y3 = x3 * inv * w_norm[base_w + 3];
    out_xn_batch[off_c + tid * 4 + 0] = y0;
    out_xn_batch[off_c + tid * 4 + 1] = y1;
    out_xn_batch[off_c + tid * 4 + 2] = y2;
    out_xn_batch[off_c + tid * 4 + 3] = y3;

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    float sum_x = (float)(q0 + q1 + q2 + q3) * d;
    sum_x += __shfl_xor(sum_x, 4, 64);
    sum_x += __shfl_xor(sum_x, 2, 64);
    sum_x += __shfl_xor(sum_x, 1, 64);
    int packed = ((q0 & 0xFF) << 0) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    int gb = b * 256 + c * 64 + (tid >> 3);
    out_qs_batch[gb * 8 + (tid & 7)] = packed;
    if ((tid & 7) == 0) out_ds_batch[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
}

// 4. Q5SoA GEMV weight-shared multi-slot (B <= 8) con K-tiling in LDS (supporta K=2048, K=8192, ecc.)
//    Grid: (ceil(rows/4), 1, 1), Block: (256, 1, 1) -> 1 row/wave, B<=8 in registri
extern "C" __global__ __launch_bounds__(256, 4)
void q5_soa_gemv_smallb(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs_batch, // [B, k_blocks * 8]
    const half2*        __restrict__ x_ds_batch, // [B, k_blocks]
    float*              __restrict__ y_batch,    // [B, rows]
    int rows,
    int k_blocks,
    int B
) {
    __shared__ int   s_xqs[8][64][8]; // 16 KB
    __shared__ half2 s_xds[8][64];    //  1 KB

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int row = (blockIdx.x << 2) + wave_id;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int b_swz = lane_id ^ ((row & 15) << 2);

    for (int k0 = 0; k0 < k_blocks; k0 += 64) {
        int kb_rem = k_blocks - k0;
        if (kb_rem > 64) kb_rem = 64;

        for (int bi = wave_id; bi < B; bi += 4) {
            if (lane_id < kb_rem) {
                int x_off = bi * k_blocks + k0 + lane_id;
                const int* xp = x_qs_batch + (x_off << 3);
                int4 v0 = ((const int4*)xp)[0];
                int4 v1 = ((const int4*)xp)[1];
                s_xqs[bi][lane_id][0] = v0.x; s_xqs[bi][lane_id][1] = v0.y;
                s_xqs[bi][lane_id][2] = v0.z; s_xqs[bi][lane_id][3] = v0.w;
                s_xqs[bi][lane_id][4] = v1.x; s_xqs[bi][lane_id][5] = v1.y;
                s_xqs[bi][lane_id][6] = v1.z; s_xqs[bi][lane_id][7] = v1.w;
                s_xds[bi][lane_id] = x_ds_batch[x_off];
            }
        }
        __syncthreads();

        if (row < rows && b_swz < kb_rem) {
            size_t wo = (size_t)row * (size_t)k_blocks + k0 + b_swz;
            int w[8];
            q5_unpack_i8_mb(w_qs[wo], w_qh[wo], w);
            float2 wf = __half22float2(w_dm[wo]);

            for (int bi = 0; bi < B; ++bi) {
                float2 xf = __half22float2(s_xds[bi][b_swz]);
                const int* xp = s_xqs[bi][b_swz];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                acc[bi] += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        for (int bi = 0; bi < B; ++bi) {
            float sum = wave64_sum_dpp_mb(acc[bi]);
            if (lane_id == 0) y_batch[(size_t)bi * rows + row] = sum;
        }
    }
}

// 4b. Q5SoA GEMV weight-shared multi-slot fast-path per K=2048 (k_blocks=64)
//     Grid: (ceil(rows/16), 1, 1), Block: (256, 1, 1) -> 4 righe/wave (16 righe/WG)
//     Ripristinato swizzle XOR su channel HBM2 (anti-camping su lm_head/ssm_qkv) + 0 LDS per 204+ agg tok/s!
extern "C" __global__ __launch_bounds__(256, 6)
void q5_soa_gemv_k64_mr4_smallb(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs_batch, // [B, 64 * 8]
    const half2*        __restrict__ x_ds_batch, // [B, 64]
    float*              __restrict__ y_batch,    // [B, rows]
    int rows,
    int B
) {
    __shared__ int   s_xqs[4][64][8]; // 8 KB
    __shared__ half2 s_xds[4][64];    // 512 B

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int base_row = (blockIdx.x << 4) + (wave_id << 2);
    int b = lane_id ^ (((base_row >> 2) & 15) << 2);

    if (B <= 4) {
        if (tid < B * 64) {
            int bi = tid >> 6;
            int kb = tid & 63;
            const int* xp = x_qs_batch + (tid << 3);
            int4 v0 = ((const int4*)xp)[0];
            int4 v1 = ((const int4*)xp)[1];
            s_xqs[bi][kb][0] = v0.x; s_xqs[bi][kb][1] = v0.y;
            s_xqs[bi][kb][2] = v0.z; s_xqs[bi][kb][3] = v0.w;
            s_xqs[bi][kb][4] = v1.x; s_xqs[bi][kb][5] = v1.y;
            s_xqs[bi][kb][6] = v1.z; s_xqs[bi][kb][7] = v1.w;
            s_xds[bi][kb] = x_ds_batch[tid];
        }
        __syncthreads();

        uint4 wq_nxt = make_uint4(0, 0, 0, 0);
        unsigned int qh_nxt = 0u;
        half2 dm_nxt = __float2half2_rn(0.0f);
        if (base_row < rows) {
            size_t wo0 = ((size_t)base_row << 6) + b;
            wq_nxt = w_qs[wo0];
            qh_nxt = w_qh[wo0];
            dm_nxt = w_dm[wo0];
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = base_row + r;
            if (row < rows) {
                uint4 wq_cur = wq_nxt;
                unsigned int qh_cur = qh_nxt;
                float2 wf = __half22float2(dm_nxt);
                if (r + 1 < 4 && row + 1 < rows) {
                    size_t won = ((size_t)(row + 1) << 6) + b;
                    wq_nxt = w_qs[won];
                    qh_nxt = w_qh[won];
                    dm_nxt = w_dm[won];
                }
                int w[8];
                q5_unpack_i8_mb(wq_cur, qh_cur, w);

                for (int bi = 0; bi < B; ++bi) {
                    float2 xf = __half22float2(s_xds[bi][b]);
                    const int* xp = s_xqs[bi][b];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    float sum = wave64_sum_dpp_mb(wf.x * xf.x * (float)dot + wf.y * xf.y);
                    if (lane_id == 0) y_batch[(size_t)bi * rows + row] = sum;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r;
        if (row < rows) {
            size_t wo = ((size_t)row << 6) + b;
            int w[8];
            q5_unpack_i8_mb(w_qs[wo], w_qh[wo], w);
            float2 wf = __half22float2(w_dm[wo]);

            for (int bi = 0; bi < B; ++bi) {
                int x_off = bi * 64 + b;
                float2 xf = __half22float2(x_ds_batch[x_off]);
                const int* xp = x_qs_batch + (x_off << 3);
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                float sum = wave64_sum_dpp_mb(wf.x * xf.x * (float)dot + wf.y * xf.y);
                if (lane_id == 0) y_batch[(size_t)bi * rows + row] = sum;
            }
        }
    }
}

// 5. Q8SoA GEMV weight-shared multi-slot (ssm_beta_alpha [64, 2048])
//    Grid: (ceil(rows/32), 1, 1), Block: (256, 1, 1) -> 8 rows/wave (ksub=lane&7)
extern "C" __global__ __launch_bounds__(256, 4)
void q8_soa_gemv_smallb(
    const int*   __restrict__ w_qs,
    const half*  __restrict__ w_d,
    const int*   __restrict__ x_qs_batch, // [B, k_blocks * 8]
    const half2* __restrict__ x_ds_batch, // [B, k_blocks]
    float*       __restrict__ y_batch,    // [B, rows]
    int rows,
    int k_blocks,
    int B
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row_sub = lane_id >> 3;
    int ksub    = lane_id & 7;
    int row = (blockIdx.x << 5) + (wave_id << 3) + row_sub;
    if (row >= rows) return;

    const int* rq = w_qs + (size_t)row * (size_t)k_blocks * 8;
    const half* rd = w_d + (size_t)row * (size_t)k_blocks;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = ksub; b < k_blocks; b += 8) {
        const int* wbp = rq + (b << 3);
        int w0 = wbp[0], w1 = wbp[1], w2 = wbp[2], w3 = wbp[3];
        int w4 = wbp[4], w5 = wbp[5], w6 = wbp[6], w7 = wbp[7];
        float wd = __half2float(rd[b]);
        for (int bi = 0; bi < B; ++bi) {
            int xb = bi * k_blocks + b;
            const int* xbp = x_qs_batch + (xb << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w0, xbp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w1, xbp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w2, xbp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w3, xbp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w4, xbp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w5, xbp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w6, xbp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w7, xbp[7], dot, false);
            acc[bi] += wd * __half2float(x_ds_batch[xb].x) * (float)dot;
        }
    }
    for (int bi = 0; bi < B; ++bi) {
        float sum = row8_sum_dpp_mb(acc[bi]);
        if (ksub == 7) y_batch[(size_t)bi * rows + row] = sum;
    }
}

// 6. F16 GEMV weight-shared multi-slot (K=2048: ple_key, ple_val, idx_q, idx_k)
//    Grid: (ceil(rows/4), 1, 1), Block: (256, 1, 1) -> 1 row/wave, tile 512 in LDS
extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemv_smallb(
    const half*  __restrict__ w_f16,
    const float* __restrict__ x_batch, // [B, k]
    float*       __restrict__ y_batch, // [B, rows]
    int rows,
    int k,
    int B
) {
    __shared__ float s_x[8][512]; // 16 KB
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int row = (blockIdx.x << 2) + wave_id;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < k; k0 += 512) {
        int rem = k - k0;
        if (rem > 512) rem = 512;
        for (int bi = 0; bi < B; ++bi) {
            for (int i = tid; i < rem; i += 256) {
                s_x[bi][i] = x_batch[(size_t)bi * k + k0 + i];
            }
        }
        __syncthreads();
        if (row < rows && lane_id * 8 < rem) {
            const uint4* wr = (const uint4*)(w_f16 + (size_t)row * k + k0);
            uint4 wv = wr[lane_id];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]);
            float2 f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]);
            float2 f3 = __half22float2(h[3]);
            for (int bi = 0; bi < B; ++bi) {
                const float4* sx = (const float4*)(s_x[bi] + lane_id * 8);
                float4 x0 = sx[0], x1 = sx[1];
                acc[bi] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                         + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
            }
        }
        __syncthreads();
    }
    if (row < rows) {
        for (int bi = 0; bi < B; ++bi) {
            float sum = wave64_sum_dpp_mb(acc[bi]);
            if (lane_id == 0) y_batch[(size_t)bi * rows + row] = sum;
        }
    }
}

// 7. HC fused SiLU + up GEMV Q5 + gate mix + Q8 quantize multi-slot
//    Grid: (64, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void hc_fused_silu_up_mix_q5_smallb(
    const uint4*        __restrict__ w_up_qs,
    const unsigned int* __restrict__ w_up_qh,
    const half2*        __restrict__ w_up_dm,
    const float*        __restrict__ raw_260_batch,    // [B, raw_stride]
    float*              __restrict__ out_inject_batch, // [B, 4] o nullptr
    const float*        __restrict__ xn_batch,         // [B, 8192]
    float*              __restrict__ out_f32_batch,    // [B, 2048]
    int*                __restrict__ out_qs_batch,     // [B, 64 * 8]
    half2*              __restrict__ out_ds_batch,     // [B, 64]
    int raw_stride,
    int B
) {
    __shared__ int   s_xqs[8][64];    // 2 KB
    __shared__ half2 s_xds[8][8];     // 64 B
    __shared__ float s_terms[8][128]; // 4 KB

    int tid = threadIdx.x;
    int g = tid >> 5;
    int lane32 = tid & 31;
    if (g < B) {
        const float* raw_260 = raw_260_batch + (size_t)g * (size_t)raw_stride;
        if (blockIdx.x == 0 && lane32 < 4 && out_inject_batch != nullptr) {
            out_inject_batch[g * 4 + lane32] = 0.25f * raw_260[256 + lane32];
        }
        #pragma unroll
        for (int blk_id = 0; blk_id < 8; ++blk_id) {
            float v_raw = fast_silu_mb(0.25f * raw_260[blk_id * 32 + lane32]);
            quantize_q8_32lanes_mb(v_raw, lane32, s_xqs[g] + blk_id * 8, s_xds[g] + blk_id);
        }
    }
    __syncthreads();

    int wave_id = tid >> 6;
    int lane    = tid & 63;
    int row_sub = lane >> 3;
    int ksub    = lane & 7;
    int i_base  = blockIdx.x << 5;

    // PATCH T09.1: Software prefetching _nxt su w_up_qs/qh/dm
    int lrow0 = (wave_id << 3) + row_sub;
    size_t off0 = (size_t)((blockIdx.x << 7) + lrow0) * 8 + ksub;
    uint4 wq_nxt = w_up_qs[off0];
    unsigned int qh_nxt = w_up_qh[off0];
    half2 dm_nxt = w_up_dm[off0];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 5) + lrow0;
        uint4 wq_cur = wq_nxt;
        unsigned int qh_cur = qh_nxt;
        float2 wf = __half22float2(dm_nxt);
        if (it + 1 < 4) {
            size_t onxt = (size_t)((blockIdx.x << 7) + ((it + 1) << 5) + lrow0) * 8 + ksub;
            wq_nxt = w_up_qs[onxt];
            qh_nxt = w_up_qh[onxt];
            dm_nxt = w_up_dm[onxt];
        }
        int w[8];
        q5_unpack_i8_mb(wq_cur, qh_cur, w);

        for (int bi = 0; bi < B; ++bi) {
            float2 xf = __half22float2(s_xds[bi][ksub]);
            const int* xp = s_xqs[bi] + (ksub << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
            float acc = wf.x * xf.x * (float)dot + wf.y * xf.y;
            float sum = row8_sum_dpp_mb(acc);
            if (ksub == 7) {
                int i_local = local_row >> 2;
                int c = local_row & 3;
                s_terms[bi][local_row] = xn_batch[(size_t)bi * 8192 + c * 2048 + i_base + i_local] * fast_sigmoid_mb(sum);
            }
        }
    }
    __syncthreads();

    if (g < B) {
        float m = 0.25f * (
            s_terms[g][lane32 * 4 + 0] + s_terms[g][lane32 * 4 + 1] +
            s_terms[g][lane32 * 4 + 2] + s_terms[g][lane32 * 4 + 3]
        );
        out_f32_batch[(size_t)g * 2048 + i_base + lane32] = m;
        int gb = g * 64 + blockIdx.x;
        quantize_q8_32lanes_mb(m, lane32, out_qs_batch + gb * 8, out_ds_batch + gb);
    }
}

// 8. GDN Conv1D + L2Norm + Beta/Gate multi-slot: grid(64, B, 1), block(128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void gdn_conv_l2_norm_mb(
    const float*  __restrict__ qkv_batch,       // [B, 12288]
    const float*  __restrict__ ba_batch,        // [B, 64]
    const float*  __restrict__ conv_w,          // [4 * 8192]
    const float*  __restrict__ ssm_dt,          // [32]
    const float*  __restrict__ ssm_a,           // [32]
    float* const* __restrict__ conv_hist_ptrs,  // [n_slots]
    const int*    __restrict__ slot_ids,        // [B]
    const int*    __restrict__ step_states,     // [B, 9]
    float*        __restrict__ q_batch,         // [B, 16 * 128]
    float*        __restrict__ k_batch,         // [B, 16 * 128]
    float*        __restrict__ v_batch,         // [B, 32 * 128]
    float*        __restrict__ beta_batch,      // [B, 32]
    float*        __restrict__ gate_batch       // [B, 32]
) {
    __shared__ float s_x[128];
    __shared__ float s_red[128];
    int b_blk = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int u = b_blk * 128 + tid;
    int slot_id = slot_ids[bi];
    int hist_pos = step_states[bi * 9 + 1]; // pos % 3
    float* conv_hist = conv_hist_ptrs[slot_id];
    const float* qkv_mixed = qkv_batch + (size_t)bi * 12288;
    const float* ba_raw = ba_batch + (size_t)bi * 64;

    int h0 = hist_pos;
    int h1 = (hist_pos + 1) % 3;
    int h2 = (hist_pos + 2) % 3;
    float x0 = conv_hist[h0 * 8192 + u];
    float x1 = conv_hist[h1 * 8192 + u];
    float x2 = conv_hist[h2 * 8192 + u];
    float x3 = qkv_mixed[u];
    conv_hist[h0 * 8192 + u] = x3;

    const float* wp = conv_w + u * 4;
    float cv = fast_silu_mb(wp[0] * x0 + wp[1] * x1 + wp[2] * x2 + wp[3] * x3);

    if (b_blk < 32) {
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
        if (b_blk < 16) q_batch[(size_t)bi * 2048 + b_blk * 128 + tid] = s_x[tid] * inv;
        else            k_batch[(size_t)bi * 2048 + (b_blk - 16) * 128 + tid] = s_x[tid] * inv;
    } else {
        v_batch[(size_t)bi * 4096 + (b_blk - 32) * 128 + tid] = cv;
    }

    if (b_blk == 0 && tid < 32) {
        beta_batch[(size_t)bi * 32 + tid] = fast_sigmoid_mb(ba_raw[tid]);
        gate_batch[(size_t)bi * 32 + tid] = softplus_stable_mb(ba_raw[32 + tid] + ssm_dt[tid]) * ssm_a[tid];
    }
}

// 9. GDN State Step Q8 multi-slot: grid(32, B, 1), block(512, 1, 1) -> 0 spill!
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_state_step_q8_mb(
    const float*  __restrict__ q_batch,     // [B, 16 * 128]
    const float*  __restrict__ k_batch,     // [B, 16 * 128]
    const float*  __restrict__ v_batch,     // [B, 32 * 128]
    const float*  __restrict__ qkv_batch,   // [B, 12288] (z a +8192)
    const float*  __restrict__ beta_batch,  // [B, 32]
    const float*  __restrict__ gate_batch,  // [B, 32]
    const float*  __restrict__ ssm_norm,    // [128]
    half* const*  __restrict__ m_ptrs,      // [n_slots]
    const int*    __restrict__ slot_ids,    // [B]
    int*          __restrict__ out_qs_batch,// [B, 128 * 8]
    half2*        __restrict__ out_ds_batch // [B, 128]
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];

    int h = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int j = tid >> 2;
    int q_col = tid & 3;
    int hk = h & 15;
    int slot_id = slot_ids[bi];
    half* state_m = m_ptrs[slot_id];

    const float* q_all = q_batch + (size_t)bi * 2048;
    const float* k_all = k_batch + (size_t)bi * 2048;
    const float* v_all = v_batch + (size_t)bi * 4096;
    const float* z_all = qkv_batch + (size_t)bi * 12288 + 8192;

    if (tid < 128) {
        s_k[tid] = k_all[hk * 128 + tid];
        s_q[tid] = q_all[hk * 128 + tid];
    }
    __syncthreads();

    float decay = __expf(gate_batch[(size_t)bi * 32 + h]);
    float beta  = beta_batch[(size_t)bi * 32 + h];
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
        float wsum = wave64_sum_dpp_mb(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();

    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_mb(z_all[h * 128 + tid]);
        int gb = bi * 128 + h * 4 + (tid >> 5);
        quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
    }
}

// 10. Q5SoA GEMV + HC residual inject multi-slot (ssm_out / qsa_out [2048, 4096], k_blocks=128)
//     Grid: (128, 1, 1), Block: (256, 1, 1) -> per B<=4 carica tutti i 128 blocchi in un solo pass LDS (1 sync invece di 4).
extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemv_sdot4_hc_smallb(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs_batch,   // [B, 128 * 8]
    const half2*        __restrict__ x_ds_batch,   // [B, 128]
    const float*        __restrict__ inject_batch, // [B, 4]
    float*              __restrict__ res_hc_batch, // [B, 8192]
    int rows,
    int k_blocks, // 128
    int B
) {
    __shared__ int   s_xqs[8][64][8]; // 16 KB (riusato come [4][128][8] quando B<=4 && k_blocks==128)
    __shared__ half2 s_xds[8][64];    //  1 KB (riusato come [4][128])
    __shared__ float s_out[8][16];    // 512 B
    __shared__ float s_inj[8][4];     // 128 B

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int base_row = blockIdx.x << 4;
    int row = base_row + (wave_id << 2) + (lane_id >> 4);
    int b16 = lane_id & 15;

    if (tid < B * 4) {
        int bi = tid >> 2;
        int c  = tid & 3;
        s_inj[bi][c] = 2.0f * fast_sigmoid_mb(inject_batch[bi * 4 + c]);
    }

    int local_r = (wave_id << 2) + (lane_id >> 4);
    if (B <= 4 && k_blocks == 128) {
        int (*s_xqs4)[128][8] = (int (*)[128][8])s_xqs;
        half2 (*s_xds4)[128] = (half2 (*)[128])s_xds;
        int kb_ld = tid & 127;
        int g_ld = tid >> 7;
        for (int bi = g_ld; bi < B; bi += 2) {
            int xo = bi * 128 + kb_ld;
            const int* xp = x_qs_batch + (xo << 3);
            int4 v0 = ((const int4*)xp)[0];
            int4 v1 = ((const int4*)xp)[1];
            s_xqs4[bi][kb_ld][0] = v0.x; s_xqs4[bi][kb_ld][1] = v0.y;
            s_xqs4[bi][kb_ld][2] = v0.z; s_xqs4[bi][kb_ld][3] = v0.w;
            s_xqs4[bi][kb_ld][4] = v1.x; s_xqs4[bi][kb_ld][5] = v1.y;
            s_xqs4[bi][kb_ld][6] = v1.z; s_xqs4[bi][kb_ld][7] = v1.w;
            s_xds4[bi][kb_ld] = x_ds_batch[xo];
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (row < rows) {
            size_t row_off = (size_t)row * 128;
            for (int kk = b16; kk < 128; kk += 16) {
                size_t wo = row_off + kk;
                int w[8];
                q5_unpack_i8_mb(w_qs[wo], w_qh[wo], w);
                float2 wf = __half22float2(w_dm[wo]);
                {
                    float2 xf = __half22float2(s_xds4[0][kk]);
                    const int* xp = s_xqs4[0][kk];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    acc0 += wf.x * xf.x * (float)dot + wf.y * xf.y;
                }
                if (B > 1) {
                    float2 xf = __half22float2(s_xds4[1][kk]);
                    const int* xp = s_xqs4[1][kk];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    acc1 += wf.x * xf.x * (float)dot + wf.y * xf.y;
                }
                if (B > 2) {
                    float2 xf = __half22float2(s_xds4[2][kk]);
                    const int* xp = s_xqs4[2][kk];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    acc2 += wf.x * xf.x * (float)dot + wf.y * xf.y;
                }
                if (B > 3) {
                    float2 xf = __half22float2(s_xds4[3][kk]);
                    const int* xp = s_xqs4[3][kk];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    acc3 += wf.x * xf.x * (float)dot + wf.y * xf.y;
                }
            }
        }
        float r0 = row16_sum_dpp_mb(acc0); if (b16 == 15) s_out[0][local_r] = r0;
        if (B > 1) { float r1 = row16_sum_dpp_mb(acc1); if (b16 == 15) s_out[1][local_r] = r1; }
        if (B > 2) { float r2 = row16_sum_dpp_mb(acc2); if (b16 == 15) s_out[2][local_r] = r2; }
        if (B > 3) { float r3 = row16_sum_dpp_mb(acc3); if (b16 == 15) s_out[3][local_r] = r3; }
        __syncthreads();

        if (tid < 64) {
            int c = tid >> 4;
            int r = tid & 15;
            int grow = base_row + r;
            if (grow < rows) {
                for (int bi = 0; bi < B; ++bi) {
                    res_hc_batch[(size_t)bi * 8192 + c * 2048 + grow] += s_out[bi][r] * s_inj[bi][c];
                }
            }
        }
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < k_blocks; k0 += 64) {
        int kb_rem = k_blocks - k0;
        if (kb_rem > 64) kb_rem = 64;

        for (int bi = wave_id; bi < B; bi += 4) {
            if (lane_id < kb_rem) {
                int xo = bi * k_blocks + k0 + lane_id;
                const int* xp = x_qs_batch + (xo << 3);
                int4 v0 = ((const int4*)xp)[0];
                int4 v1 = ((const int4*)xp)[1];
                s_xqs[bi][lane_id][0] = v0.x; s_xqs[bi][lane_id][1] = v0.y;
                s_xqs[bi][lane_id][2] = v0.z; s_xqs[bi][lane_id][3] = v0.w;
                s_xqs[bi][lane_id][4] = v1.x; s_xqs[bi][lane_id][5] = v1.y;
                s_xqs[bi][lane_id][6] = v1.z; s_xqs[bi][lane_id][7] = v1.w;
                s_xds[bi][lane_id] = x_ds_batch[xo];
            }
        }
        __syncthreads();

        if (row < rows) {
            size_t row_off = (size_t)row * (size_t)k_blocks + k0;
            for (int kk = b16; kk < kb_rem; kk += 16) {
                size_t wo = row_off + kk;
                int w[8];
                q5_unpack_i8_mb(w_qs[wo], w_qh[wo], w);
                float2 wf = __half22float2(w_dm[wo]);
                for (int bi = 0; bi < B; ++bi) {
                    float2 xf = __half22float2(s_xds[bi][kk]);
                    const int* xp = s_xqs[bi][kk];
                    int dot = 0;
                    dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                    dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                    acc[bi] += wf.x * xf.x * (float)dot + wf.y * xf.y;
                }
            }
        }
        __syncthreads();
    }

    for (int bi = 0; bi < B; ++bi) {
        float rs = row16_sum_dpp_mb(acc[bi]);
        if (b16 == 15) s_out[bi][local_r] = rs;
    }
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        int grow = base_row + r;
        if (grow < rows) {
            for (int bi = 0; bi < B; ++bi) {
                res_hc_batch[(size_t)bi * 8192 + c * 2048 + grow] += s_out[bi][r] * s_inj[bi][c];
            }
        }
    }
}

// 11. Router F16 GEMV multi-slot (grid(32, 1, 1), block(256, 1, 1))
extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_gemv_f16_smallb(
    const half*  __restrict__ w_gate_inp,
    const half*  __restrict__ w_gate_inp_sh,
    const float* __restrict__ cur_f32_batch,    // [B, 2048]
    float*       __restrict__ out_logits_batch, // [B, 257]
    int B
) {
    __shared__ float s_x[8][512]; // 16 KB
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int base_e = blockIdx.x * 8;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    float acc_sh[8] = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < 2048; k0 += 512) {
        for (int bi = 0; bi < B; ++bi) {
            for (int i = tid; i < 512; i += 256) {
                s_x[bi][i] = cur_f32_batch[(size_t)bi * 2048 + k0 + i];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int expert = base_e + wave_id * 2 + r;
            const uint4* wr = (const uint4*)(w_gate_inp + (size_t)expert * 2048 + k0);
            uint4 wv = wr[lane];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
            for (int bi = 0; bi < B; ++bi) {
                const float4* sx = (const float4*)(s_x[bi] + lane * 8);
                float4 x0 = sx[0], x1 = sx[1];
                float v = f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                        + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
                if (r == 0) acc0[bi] += v; else acc1[bi] += v;
            }
        }
        if (blockIdx.x == 0 && wave_id == 0) {
            const uint4* wr = (const uint4*)(w_gate_inp_sh + k0);
            uint4 wv = wr[lane];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
            for (int bi = 0; bi < B; ++bi) {
                const float4* sx = (const float4*)(s_x[bi] + lane * 8);
                float4 x0 = sx[0], x1 = sx[1];
                acc_sh[bi] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                            + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
            }
        }
        __syncthreads();
    }

    for (int bi = 0; bi < B; ++bi) {
        float s0 = wave64_sum_dpp_mb(acc0[bi]);
        float s1 = wave64_sum_dpp_mb(acc1[bi]);
        if (lane == 0) {
            out_logits_batch[(size_t)bi * 257 + base_e + wave_id * 2 + 0] = s0;
            out_logits_batch[(size_t)bi * 257 + base_e + wave_id * 2 + 1] = s1;
        }
    }
    if (blockIdx.x == 0 && wave_id == 0) {
        for (int bi = 0; bi < B; ++bi) {
            float ss = wave64_sum_dpp_mb(acc_sh[bi]);
            if (lane == 0) out_logits_batch[(size_t)bi * 257 + 256] = ss;
        }
    }
}

// 12. Router top-8 select multi-slot: grid(B, 1, 1), block(64, 1, 1)
extern "C" __global__ __launch_bounds__(64, 4)
void moe_router_top8_select_w64_mb(
    const float* __restrict__ in_logits_batch,   // [B, 257]
    int*         __restrict__ out_exp_ids_batch, // [B, 8]
    float*       __restrict__ out_exp_w_batch    // [B, 9]
) {
    int bi = blockIdx.x;
    int lane = threadIdx.x;
    const float* in_logits = in_logits_batch + (size_t)bi * 257;
    int* out_exp_ids = out_exp_ids_batch + (size_t)bi * 8;
    float* out_exp_weights = out_exp_w_batch + (size_t)bi * 9;

    float v0 = in_logits[lane];
    float v1 = in_logits[64 + lane];
    float v2 = in_logits[128 + lane];
    float v3 = in_logits[192 + lane];
    float sh_logit = (lane == 0) ? in_logits[256] : 0.0f;

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float gmax = wave64_max_dpp_mb(lmax);

    float e0 = __expf(v0 - gmax);
    float e1 = __expf(v1 - gmax);
    float e2 = __expf(v2 - gmax);
    float e3 = __expf(v3 - gmax);
    float gsum = wave64_sum_dpp_mb(e0 + e1 + e2 + e3);
    float inv_sum = 1.0f / gsum;

    float p[4] = { e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum };
    float top_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bval = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
        float g_bv = wave64_max_dpp_mb(bval);
        int cand = (p[0] == g_bv) ? lane
                 : (p[1] == g_bv) ? (64 + lane)
                 : (p[2] == g_bv) ? (128 + lane)
                 : (p[3] == g_bv) ? (192 + lane) : 999999;
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            int o = __shfl_xor(cand, off, 64);
            if (o < cand) cand = o;
        }
        if ((cand & 63) == lane) p[cand >> 6] = -1.0f;
        if (lane == 0) {
            out_exp_ids[k] = cand;
            out_exp_weights[k] = g_bv;
        }
        top_sum += g_bv;
    }

    if (lane == 0) {
        out_exp_weights[8] = fast_sigmoid_mb(sh_logit);
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
    }
}

// 13. Deduplicazione parallela esperti attivi su B<=8 agenti in Wave64 + LDS (grid(1,1,1), block(64,1,1))
//     Elimina il bottleneck seriale global memory di thread 0 (2.31 ms/step -> ~0.04 ms/step).
extern "C" __global__ __launch_bounds__(64, 1)
void moe_build_unique_smallb(
    const int* __restrict__ exp_ids_batch, // [B, 8]
    int                     B,
    int*       __restrict__ uniq_eids,     // [64]
    int*       __restrict__ uniq_cnts,     // [64]
    int*       __restrict__ uniq_items,    // [64 * 8]
    int*       __restrict__ out_n_uniq     // [1]
) {
    __shared__ int s_eids[64];
    __shared__ int s_u[64];
    __shared__ int s_cnt[64];
    __shared__ int s_items[64][8];

    int lane = threadIdx.x;
    int total = B * 8;
    int my_eid = (lane < total) ? exp_ids_batch[lane] : -1;
    s_eids[lane] = my_eid;
    s_cnt[lane] = 0;
    __syncthreads();

    int first = lane;
    if (lane < total) {
        for (int j = 0; j < lane; ++j) {
            if (s_eids[j] == my_eid) { first = j; break; }
        }
    }
    bool is_new = (lane < total) && (first == lane);
    unsigned long long mask = __ballot(is_new);
    int n_uniq = __popcll(mask);
    unsigned long long lower = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    int u_idx = __popcll(mask & lower);

    if (is_new) {
        s_u[lane] = u_idx;
        uniq_eids[u_idx] = my_eid;
    }
    __syncthreads();

    if (lane < total) {
        int u = s_u[first];
        int pos = atomicAdd(&s_cnt[u], 1);
        if (pos < 8) {
            s_items[u][pos] = ((lane >> 3) << 8) | (lane & 7);
        }
    }
    __syncthreads();

    if (lane < n_uniq) {
        int cnt = s_cnt[lane];
        uniq_cnts[lane] = cnt;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uniq_items[lane * 8 + j] = s_items[lane][j];
        }
    }
    if (lane == 0) *out_n_uniq = n_uniq;
}

// 13b. PATCH P4 Multi-Slot: Fonde moe_router_top8_select_w64_mb + moe_build_unique_smallb (-40 lanci/step!)
//      Grid: (1, 1, 1), Block: (256, 1, 1) -> supporta B <= 8
extern "C" __global__ __launch_bounds__(256, 2)
void moe_router_top8_and_unique_mb(
    const float* __restrict__ in_logits_batch, // [B, 257]
    int                       B,
    int*         __restrict__ out_exp_ids,     // [B, 8]
    float*       __restrict__ out_exp_weights, // [B, 9]
    int*         __restrict__ uniq_eids,       // [64]
    int*         __restrict__ uniq_cnts,       // [64]
    int*         __restrict__ uniq_items,      // [64 * 8]
    int*         __restrict__ out_n_uniq       // [1]
) {
    __shared__ int s_eids[64];
    __shared__ int s_u[64];
    __shared__ int s_cnt[64];
    __shared__ int s_items[64][8];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    if (tid < 64) {
        s_eids[tid] = -1;
        s_cnt[tid] = 0;
    }

    for (int bi = wave_id; bi < B; bi += 4) {
        const float* in_logits = in_logits_batch + (size_t)bi * 257;
        int* eids_bi = out_exp_ids + bi * 8;
        float* ewts_bi = out_exp_weights + bi * 9;

        float v0 = in_logits[lane];
        float v1 = in_logits[64 + lane];
        float v2 = in_logits[128 + lane];
        float v3 = in_logits[192 + lane];
        float sh_logit = (lane == 0) ? in_logits[256] : 0.0f;

        float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        float gmax = wave64_max_dpp_mb(lmax);

        float e0 = __expf(v0 - gmax);
        float e1 = __expf(v1 - gmax);
        float e2 = __expf(v2 - gmax);
        float e3 = __expf(v3 - gmax);
        float gsum = wave64_sum_dpp_mb(e0 + e1 + e2 + e3);
        float inv_sum = 1.0f / gsum;

        float p[4] = { e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum };
        float top_sum = 0.0f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bval = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
            float g_bv = wave64_max_dpp_mb(bval);
            int cand = (p[0] == g_bv) ? lane
                     : (p[1] == g_bv) ? (64 + lane)
                     : (p[2] == g_bv) ? (128 + lane)
                     : (p[3] == g_bv) ? (192 + lane) : 999999;
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                int o = __shfl_xor(cand, off, 64);
                if (o < cand) cand = o;
            }
            if ((cand & 63) == lane) p[cand >> 6] = -1.0f;
            if (lane == 0) {
                eids_bi[k] = cand;
                s_eids[bi * 8 + k] = cand;
                ewts_bi[k] = g_bv;
            }
            top_sum += g_bv;
        }
        if (lane == 0) {
            ewts_bi[8] = fast_sigmoid_mb(sh_logit);
            float inv_top = 1.0f / top_sum;
            for (int k = 0; k < 8; ++k) ewts_bi[k] *= inv_top;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    int total = B * 8;
    int my_eid = (lane < total) ? s_eids[lane] : -1;
    int first = lane;
    if (lane < total) {
        for (int j = 0; j < lane; ++j) {
            if (s_eids[j] == my_eid) { first = j; break; }
        }
    }
    bool is_new = (lane < total) && (first == lane);
    unsigned long long mask = __ballot(is_new);
    int n_uniq = __popcll(mask);
    unsigned long long lower = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    int u_idx = __popcll(mask & lower);

    if (is_new) {
        s_u[lane] = u_idx;
        uniq_eids[u_idx] = my_eid;
    }
    __syncthreads(); // all threads in wave 0 (single-wave sync within wave64)

    if (lane < total) {
        int u = s_u[first];
        int pos = atomicAdd(&s_cnt[u], 1);
        if (pos < 8) {
            s_items[u][pos] = ((lane >> 3) << 8) | (lane & 7);
        }
    }

    if (lane < n_uniq) {
        uniq_cnts[lane] = s_cnt[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uniq_items[lane * 8 + j] = s_items[lane][j];
        }
    }
    if (lane == 0) *out_n_uniq = n_uniq;
}

// 14. MoE Gate+Up+SwiGLU Q5 deduplicato multi-slot: grid(16, B*8 + 1, 1), block(256, 1, 1)
//     9.5 KB LDS -> 5+ WG/CU per B<=4! Carica x_qs/x_ds attivi in LDS una volta sola per block.
// PATCH T09.1: Software prefetching _nxt + __launch_bounds__(256, 3) zero-spill
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q5_smallb(
    const uint4*        __restrict__ wg_qs,   const unsigned int* __restrict__ wg_qh,   const half2* __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs,   const unsigned int* __restrict__ wu_qh,   const half2* __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs, const unsigned int* __restrict__ wgsh_qh, const half2* __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs, const unsigned int* __restrict__ wush_qh, const half2* __restrict__ wush_dm,
    const int*          __restrict__ x_qs_batch,   // [B, 64 * 8]
    const half2*        __restrict__ x_ds_batch,   // [B, 64]
    const int*          __restrict__ uniq_eids,    // [64]
    const int*          __restrict__ uniq_cnts,    // [64]
    const int*          __restrict__ uniq_items,   // [64 * 8]
    const int*          __restrict__ n_uniq_ptr,   // [1]
    int                              B,
    int*                __restrict__ out_mid_qs,   // [B, 9, 16, 8]
    half2*              __restrict__ out_mid_ds    // [B, 9, 16]
) {
    bool is_sh = (blockIdx.y == 0);
    int u = (int)blockIdx.y - 1;
    int n_uniq = *n_uniq_ptr;
    if (!is_sh && u >= n_uniq) return;

    __shared__ float s_mid[8][33];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int b = lane_id;
    int base_row = blockIdx.x << 5;

    int eid = is_sh ? 0 : uniq_eids[u];
    int cnt = is_sh ? B : uniq_cnts[u];

    size_t base_off = is_sh
        ? (size_t)base_row * 64 + b
        : ((size_t)eid * 512 + base_row) * 64 + b;
    const uint4*        bg_qs = is_sh ? (wgsh_qs + base_off) : (wg_qs + base_off);
    const unsigned int* bg_qh = is_sh ? (wgsh_qh + base_off) : (wg_qh + base_off);
    const half2*        bg_dm = is_sh ? (wgsh_dm + base_off) : (wg_dm + base_off);
    const uint4*        bu_qs = is_sh ? (wush_qs + base_off) : (wu_qs + base_off);
    const unsigned int* bu_qh = is_sh ? (wush_qh + base_off) : (wu_qh + base_off);
    const half2*        bu_dm = is_sh ? (wush_dm + base_off) : (wu_dm + base_off);

    size_t roff0 = (size_t)wave_id * 64;
    uint4 wgq_nxt = bg_qs[roff0]; unsigned int wgh_nxt = bg_qh[roff0]; half2 gdm_nxt = bg_dm[roff0];
    uint4 wuq_nxt = bu_qs[roff0]; unsigned int wuh_nxt = bu_qh[roff0]; half2 udm_nxt = bu_dm[roff0];

    for (int it = 0; it < 8; ++it) {
        int r_loc = (it << 2) + wave_id;
        uint4 wgq_cur = wgq_nxt; unsigned int wgh_cur = wgh_nxt; float2 gf = __half22float2(gdm_nxt);
        uint4 wuq_cur = wuq_nxt; unsigned int wuh_cur = wuh_nxt; float2 uf = __half22float2(udm_nxt);
        if (it + 1 < 8) {
            size_t roff_n = (size_t)(((it + 1) << 2) + wave_id) * 64;
            wgq_nxt = bg_qs[roff_n]; wgh_nxt = bg_qh[roff_n]; gdm_nxt = bg_dm[roff_n];
            wuq_nxt = bu_qs[roff_n]; wuh_nxt = bu_qh[roff_n]; udm_nxt = bu_dm[roff_n];
        }
        int wg[8], wu[8];
        q5_unpack_i8_mb(wgq_cur, wgh_cur, wg);
        q5_unpack_i8_mb(wuq_cur, wuh_cur, wu);

        for (int j = 0; j < cnt; ++j) {
            int bi = is_sh ? j : (uniq_items[u * 8 + j] >> 8);
            int xb = bi * 64 + b;
            float2 xf = __half22float2(x_ds_batch[xb]);
            const int* xp = x_qs_batch + (xb << 3);
            int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(wg[0], x0, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[4], x4, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[1], x1, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[5], x5, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[2], x2, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[6], x6, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[3], x3, dg, false);
            dg = __builtin_amdgcn_sdot4(wg[7], x7, dg, false);

            du = __builtin_amdgcn_sdot4(wu[0], x0, du, false);
            du = __builtin_amdgcn_sdot4(wu[4], x4, du, false);
            du = __builtin_amdgcn_sdot4(wu[1], x1, du, false);
            du = __builtin_amdgcn_sdot4(wu[5], x5, du, false);
            du = __builtin_amdgcn_sdot4(wu[2], x2, du, false);
            du = __builtin_amdgcn_sdot4(wu[6], x6, du, false);
            du = __builtin_amdgcn_sdot4(wu[3], x3, du, false);
            du = __builtin_amdgcn_sdot4(wu[7], x7, du, false);

            float sg = gf.x * xf.x * (float)dg + gf.y * xf.y;
            float su = uf.x * xf.x * (float)du + uf.y * xf.y;
            float g_sum = wave64_sum_dpp_mb(sg);
            float u_sum = wave64_sum_dpp_mb(su);
            if (lane_id == 0) s_mid[j][r_loc] = fast_silu_mb(g_sum) * u_sum;
        }
    }
    __syncthreads();

    int j_grp = tid >> 5;
    int lane32 = tid & 31;
    if (j_grp < cnt) {
        int bi = is_sh ? j_grp : (uniq_items[u * 8 + j_grp] >> 8);
        int k_idx = is_sh ? 8 : (uniq_items[u * 8 + j_grp] & 255);
        int gb = (bi * 9 + k_idx) * 16 + blockIdx.x;
        quantize_q8_32lanes_mb(s_mid[j_grp][lane32], lane32, out_mid_qs + gb * 8, out_mid_ds + gb);
    }
}

// 15. MoE Down Q5 + HC residual inject deduplicato multi-slot: grid(128, 1, 1), block(256, 1, 1)
//     Pre-carica gli input intermedi mid_qs/mid_ds in LDS per B<=4 e usa 4 accumulatori scalari espliciti (0 spill).
extern "C" __global__ __launch_bounds__(256, 3)
void moe_down_sdot4_hc_q5_smallb(
    const uint4*        __restrict__ wd_qs,   const unsigned int* __restrict__ wd_qh,   const half2* __restrict__ wd_dm,
    const uint4*        __restrict__ wdsh_qs, const unsigned int* __restrict__ wdsh_qh, const half2* __restrict__ wdsh_dm,
    const int*          __restrict__ mid_qs_batch,    // [B, 9, 16, 8]
    const half2*        __restrict__ mid_ds_batch,    // [B, 9, 16]
    const float*        __restrict__ exp_w_batch,     // [B, 9]
    const int*          __restrict__ uniq_eids,       // [64]
    const int*          __restrict__ uniq_cnts,       // [64]
    const int*          __restrict__ uniq_items,      // [64 * 8]
    const int*          __restrict__ n_uniq_ptr,      // [1]
    const float*        __restrict__ inject_batch,    // [B, 4]
    float*              __restrict__ res_hc_batch,    // [B, 8192]
    int                              B
) {
    __shared__ int   s_mqs[36][16][8]; // 18 KB per B <= 4
    __shared__ half2 s_mds[36][16];    // ~1.1 KB
    __shared__ float s_out[8][16];
    __shared__ float s_inj[8][4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int base_row = blockIdx.x << 4;
    int row      = base_row + (wave_id << 2) + sub_row;

    if (tid < B * 4) {
        int bi = tid >> 2;
        int c  = tid & 3;
        s_inj[bi][c] = 2.0f * fast_sigmoid_mb(inject_batch[bi * 4 + c]);
    }

    int n_uniq = *n_uniq_ptr;
    if (B <= 4) {
        int m_grp = tid >> 4;
        int kb_ld = tid & 15;
        for (int mb = m_grp; mb < B * 9; mb += 16) {
            int g_mb = mb * 16 + kb_ld;
            const int* mp = mid_qs_batch + (g_mb << 3);
            int4 v0 = ((const int4*)mp)[0];
            int4 v1 = ((const int4*)mp)[1];
            s_mqs[mb][kb_ld][0] = v0.x; s_mqs[mb][kb_ld][1] = v0.y;
            s_mqs[mb][kb_ld][2] = v0.z; s_mqs[mb][kb_ld][3] = v0.w;
            s_mqs[mb][kb_ld][4] = v1.x; s_mqs[mb][kb_ld][5] = v1.y;
            s_mqs[mb][kb_ld][6] = v1.z; s_mqs[mb][kb_ld][7] = v1.w;
            s_mds[mb][kb_ld] = mid_ds_batch[g_mb];
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int u = 0; u < n_uniq; ++u) {
            int eid = uniq_eids[u];
            int cnt = uniq_cnts[u];
            size_t off = ((size_t)eid * 2048 + row) * 16 + b;
            int w[8];
            q5_unpack_i8_mb(wd_qs[off], wd_qh[off], w);
            float2 df = __half22float2(wd_dm[off]);

            for (int j = 0; j < cnt; ++j) {
                int item = uniq_items[u * 8 + j];
                int bi = item >> 8;
                int k_idx = item & 255;
                int mb = bi * 9 + k_idx;
                float wt = exp_w_batch[mb];
                float2 xf = __half22float2(s_mds[mb][b]);
                const int* mp = s_mqs[mb][b];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
                float term = wt * (df.x * xf.x * (float)dot + df.y * xf.y);
                if (bi == 0) acc0 += term;
                else if (bi == 1) acc1 += term;
                else if (bi == 2) acc2 += term;
                else acc3 += term;
            }
        }
        {
            size_t off = (size_t)row * 16 + b;
            int w[8];
            q5_unpack_i8_mb(wdsh_qs[off], wdsh_qh[off], w);
            float2 df = __half22float2(wdsh_dm[off]);
            {
                int mb = 8;
                float wt = exp_w_batch[mb];
                float2 xf = __half22float2(s_mds[mb][b]);
                const int* mp = s_mqs[mb][b];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
                acc0 += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            }
            if (B > 1) {
                int mb = 17;
                float wt = exp_w_batch[mb];
                float2 xf = __half22float2(s_mds[mb][b]);
                const int* mp = s_mqs[mb][b];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
                acc1 += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            }
            if (B > 2) {
                int mb = 26;
                float wt = exp_w_batch[mb];
                float2 xf = __half22float2(s_mds[mb][b]);
                const int* mp = s_mqs[mb][b];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
                acc2 += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            }
            if (B > 3) {
                int mb = 35;
                float wt = exp_w_batch[mb];
                float2 xf = __half22float2(s_mds[mb][b]);
                const int* mp = s_mqs[mb][b];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
                acc3 += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            }
        }
        int lr = (wave_id << 2) + sub_row;
        float r0 = row16_sum_dpp_mb(acc0); if (b == 15) s_out[0][lr] = r0;
        if (B > 1) { float r1 = row16_sum_dpp_mb(acc1); if (b == 15) s_out[1][lr] = r1; }
        if (B > 2) { float r2 = row16_sum_dpp_mb(acc2); if (b == 15) s_out[2][lr] = r2; }
        if (B > 3) { float r3 = row16_sum_dpp_mb(acc3); if (b == 15) s_out[3][lr] = r3; }
        __syncthreads();

        if (tid < 64) {
            int c = tid >> 4;
            int r = tid & 15;
            for (int bi = 0; bi < B; ++bi) {
                res_hc_batch[(size_t)bi * 8192 + c * 2048 + base_row + r] += s_out[bi][r] * s_inj[bi][c];
            }
        }
        return;
    }

    float total_acc[8] = {0,0,0,0,0,0,0,0};

    for (int u = 0; u < n_uniq; ++u) {
        int eid = uniq_eids[u];
        int cnt = uniq_cnts[u];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        int w[8];
        q5_unpack_i8_mb(wd_qs[off], wd_qh[off], w);
        float2 df = __half22float2(wd_dm[off]);

        for (int j = 0; j < cnt; ++j) {
            int item = uniq_items[u * 8 + j];
            int bi = item >> 8;
            int k_idx = item & 255;
            float wt = exp_w_batch[bi * 9 + k_idx];
            int mb = (bi * 9 + k_idx) * 16 + b;
            float2 xf = __half22float2(mid_ds_batch[mb]);
            const int* mp = mid_qs_batch + (mb << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
            total_acc[bi] += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
        }
    }

    {
        size_t off = (size_t)row * 16 + b;
        int w[8];
        q5_unpack_i8_mb(wdsh_qs[off], wdsh_qh[off], w);
        float2 df = __half22float2(wdsh_dm[off]);
        for (int bi = 0; bi < B; ++bi) {
            float wt = exp_w_batch[bi * 9 + 8];
            int mb = (bi * 9 + 8) * 16 + b;
            float2 xf = __half22float2(mid_ds_batch[mb]);
            const int* mp = mid_qs_batch + (mb << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
            total_acc[bi] += wt * (df.x * xf.x * (float)dot + df.y * xf.y);
        }
    }

    for (int bi = 0; bi < B; ++bi) {
        float row_sum = row16_sum_dpp_mb(total_acc[bi]);
        if (b == 15) s_out[bi][(wave_id << 2) + sub_row] = row_sum;
    }
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        for (int bi = 0; bi < B; ++bi) {
            res_hc_batch[(size_t)bi * 8192 + c * 2048 + base_row + r] += s_out[bi][r] * s_inj[bi][c];
        }
    }
}

// ============================================================================
// 16..22: Kernel QSA Multi-Slot Batched 100% Catturabili in HIP Graph (M-RoPE + Sparse Indexer Top-2048)
// Leggono slot_ids[bi] e step_states[bi * 9] da device memory evitando indirizzi host per-slot.
// ============================================================================

__device__ __forceinline__ int idx_score_to_bin_mb(unsigned int u) {
    if (u == 0u) return 0;
    int exp = (int)((u >> 23) & 0xFFu);
    if (exp < 119) return 1;
    if (exp <= 133) return 2 + (exp - 119) * 64 + (int)((u >> 17) & 63u);
    int off = exp - 134;
    return 962 + (off < 61 ? off : 61);
}

__device__ __forceinline__ unsigned int idx_bin_to_umin_mb(int bin) {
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

// 16. QSA QKV RMSNorm + M-RoPE + store KV in slot partizionato: grid(18, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_qkv_rope_store_mrope_mb(
    const float* __restrict__ qkv_or_q_batch, // [B, 9216] se use_fused else [B, 8192]
    const float* __restrict__ k_raw_batch,    // [B, 512] se !use_fused
    const float* __restrict__ v_raw_batch,    // [B, 512] se !use_fused
    const float* __restrict__ q_norm_w,       // [256]
    const float* __restrict__ k_norm_w,       // [256]
    const int*   __restrict__ slot_ids,       // [B]
    const int*   __restrict__ step_states,    // [B, 9]
    float*       __restrict__ q_out_batch,    // [B, 4096]
    float*       __restrict__ gate_out_batch, // [B, 4096]
    half*        __restrict__ k_cache,
    half*        __restrict__ v_cache,
    const int*   __restrict__ page_table,
    int                       max_pages,
    int                       use_fused
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int b = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    int slot_id = slot_ids[bi];
    int kv_pos = step_states[bi * 9 + 0];
    int rope_pos = step_states[bi * 9 + 5];

    const float* qf = use_fused ? (qkv_or_q_batch + (size_t)bi * 9216) : (qkv_or_q_batch + (size_t)bi * 8192);
    const float* kr = use_fused ? (qf + 8192) : (k_raw_batch + (size_t)bi * 512);
    const float* vr = use_fused ? (qf + 8704) : (v_raw_batch + (size_t)bi * 512);

    const float* src = (b < 16) ? (qf + b * 512) : (kr + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;
    float x = src[tid];
    float wsum = wave64_sum_dpp_mb(x * x);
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
        q_out_batch[(size_t)bi * 4096 + b * 256 + tid] = out_v;
        gate_out_batch[(size_t)bi * 4096 + b * 256 + tid] = qf[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
        size_t g_kv_pos = (size_t)paged_kv_pos_mb(pt, kv_pos);
        size_t coff = (g_kv_pos * 2 + (size_t)kv) * 256 + (size_t)tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(vr[kv * 256 + tid]);
    }
}

// 17. QSA Indexer Prep multi-slot: grid(5, B, 1), block(128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_prep_mrope_mb(
    const float*  __restrict__ q_idx_batch,  // [B, 512]
    const float*  __restrict__ k_raw_batch,  // [B, 128]
    const float*  __restrict__ q_norm_w,     // [128]
    const float*  __restrict__ k_norm_w,     // [128]
    const int*    __restrict__ slot_ids,     // [B]
    const int*    __restrict__ step_states,  // [B, 9]
    float* const* __restrict__ k_ring_ptrs,  // [n_slots]
    int*          __restrict__ out_q_qs,     // [B, 16 * 8]
    half2*        __restrict__ out_q_ds,     // [B, 16]
    int*          __restrict__ pool_qs,      // [total_pages * 64 * 4 * 8]
    half*         __restrict__ pool_d,       // [total_pages * 64 * 4]
    const int*    __restrict__ page_table,
    int                        max_pages
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int b = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;

    int slot_id = slot_ids[bi];
    const int* st = step_states + bi * 9;

    if (b < 4) {
        float x = q_idx_batch[(size_t)bi * 512 + b * 128 + tid];
        float wsum = wave64_sum_dpp_mb(x * x);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = x * rms * q_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            float theta = (float)st[5] * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        int gb = bi * 16 + b * 4 + (tid >> 5);
        quantize_q8_32lanes_mb(out_v, tid & 31, out_q_qs + gb * 8, out_q_ds + gb);
        return;
    }

    int pos = st[0];
    int slot4 = pos & 3;
    float* k_raw_ring = k_ring_ptrs[slot_id];
    float kv = k_raw_batch[(size_t)bi * 128 + tid];
    k_raw_ring[slot4 * 128 + tid] = kv;
    if (slot4 != 3) return;

    float mean_k = 0.25f * (
        k_raw_ring[0 * 128 + tid] +
        k_raw_ring[1 * 128 + tid] +
        k_raw_ring[2 * 128 + tid] +
        kv
    );
    float wsum = wave64_sum_dpp_mb(mean_k * mean_k);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = mean_k * rms * k_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = (pair % 3 == 1 && pair < 33) ? st[7]
                 : (pair % 3 == 2 && pair < 30) ? st[8]
                 : st[6];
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

    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    size_t blk_idx = (size_t)paged_pool_blk_mb(pt, pos >> 2);
    size_t gb = blk_idx * 4 + (size_t)(tid >> 5);
    if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
    if (sub32 == 0) pool_d[gb] = __float2half(d);
}

// 18. QSA Indexer Score Blocks multi-slot: grid(120, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_score_blocks_mb(
    const int*   __restrict__ q_qs_batch,    // [B, 16 * 8]
    const half2* __restrict__ q_ds_batch,    // [B, 16]
    const int*   __restrict__ pool_qs,
    const half*  __restrict__ pool_d,
    const int*   __restrict__ slot_ids,      // [B]
    const int*   __restrict__ step_states,   // [B, 9]
    float*       __restrict__ out_scores_b,  // [B, slot_max_blocks]
    int*         __restrict__ out_hist1024_b,// [B, 1024]
    int                       slot_max_blocks,
    const int*   __restrict__ page_table,
    int                       max_pages
) {
    int bi = blockIdx.y;
    int slot_id = slot_ids[bi];
    int pos = step_states[bi * 9 + 0];
    if (pos < 2048) return;
    int n_pool = (pos + 1) >> 2;

    const int* q_qs = q_qs_batch + (size_t)bi * 16 * 8;
    const half2* q_ds = q_ds_batch + (size_t)bi * 16;
    float* out_scores = out_scores_b + (size_t)bi * (size_t)slot_max_blocks;
    int* out_hist1024 = out_hist1024_b + (size_t)bi * 1024;
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;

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
    int blk_in_wave = lane >> 2;
    int k4 = lane & 3;
    int g_wave = blockIdx.x * 4 + wave_id;
    int stride = 120 * 4 * 16;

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
        size_t gb = (size_t)paged_pool_blk_mb(pt, b) * 4 + (size_t)k4;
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
            int bin = idx_score_to_bin_mb(__float_as_uint(sc));
            atomicAdd(&s_hist[bin], 1);
        }
    }
    __syncthreads();
    for (int k = tid; k < 1024; k += 256) {
        int hc = s_hist[k];
        if (hc > 0) atomicAdd(&out_hist1024[k], hc);
    }
}

// 19. QSA Indexer Cand Filter multi-slot: grid(60, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_cand_filter_mb(
    const float*  __restrict__ scores_b,       // [B, slot_max_blocks]
    const int*    __restrict__ hist1024_b,     // [B, 1024]
    const int*    __restrict__ step_states,    // [B, 9]
    unsigned int* __restrict__ cand_u_b,       // [B, 16384]
    int*          __restrict__ cand_b_b,       // [B, 16384]
    int*          __restrict__ cand_cnt_b,     // [B]
    int                        slot_max_blocks
) {
    int bi = blockIdx.y;
    int pos = step_states[bi * 9 + 0];
    if (pos < 2048) return;
    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;

    const float* scores = scores_b + (size_t)bi * (size_t)slot_max_blocks;
    const int* hist1024 = hist1024_b + (size_t)bi * 1024;
    unsigned int* cand_u = cand_u_b + (size_t)bi * 16384;
    int* cand_b = cand_b_b + (size_t)bi * 16384;
    int* cand_cnt = cand_cnt_b + bi;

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
        s_tlow = idx_bin_to_umin_mb(ch);
        s_rem_zero = (ch == 0) ? r : 0;
    }
    __syncthreads();

    unsigned int t_low = s_tlow;
    int chosen_bin = s_chosen_bin;
    int stride = 60 * 256;
    int gid = blockIdx.x * 256 + tid;

    if (chosen_bin == 0) {
        for (int b = gid; b < n_pool; b += stride) {
            unsigned int u = __float_as_uint(fmaxf(0.0f, scores[b]));
            if (u > 0u || b < s_rem_zero + 512) {
                int slot = atomicAdd(cand_cnt, 1);
                if (slot < 16384) {
                    cand_u[slot] = u;
                    cand_b[slot] = b;
                }
            }
        }
        return;
    }

    for (int b = gid; b < n_pool; b += stride) {
        unsigned int u = __float_as_uint(fmaxf(0.0f, scores[b]));
        if (u >= t_low) {
            int slot = atomicAdd(cand_cnt, 1);
            if (slot < 16384) {
                cand_u[slot] = u;
                cand_b[slot] = b;
            }
        }
    }
}

// 20. QSA Indexer Select Top-2048 multi-slot: grid(1, B, 1), block(1024, 1, 1)
//     Azzera hist1024 e cand_cnt per bi per il layer QSA successivo.
extern "C" __global__ __launch_bounds__(1024, 1)
void qsa_indexer_select_top2048_mb(
    const float*        __restrict__ scores_b,       // [B, slot_max_blocks]
    const unsigned int* __restrict__ cand_u_b,       // [B, 16384]
    const int*          __restrict__ cand_b_b,       // [B, 16384]
    int*                __restrict__ cand_cnt_b,     // [B]
    int*                __restrict__ hist1024_b,     // [B, 1024]
    const int*          __restrict__ step_states,    // [B, 9]
    int*                __restrict__ out_sel_idxs_b, // [B, 2048]
    int                              slot_max_blocks
) {
    int bi = blockIdx.y;
    int pos = step_states[bi * 9 + 0];
    int tid = threadIdx.x;
    int* hist1024 = hist1024_b + (size_t)bi * 1024;
    int* cand_cnt_ptr = cand_cnt_b + bi;
    int* out_sel_idxs = out_sel_idxs_b + (size_t)bi * 2048;

    hist1024[tid] = 0;

    if (pos < 2048) {
        if (tid == 0) *cand_cnt_ptr = 0;
        for (int i = tid; i <= pos; i += 1024) out_sel_idxs[i] = i;
        return;
    }

    const float* scores = scores_b + (size_t)bi * (size_t)slot_max_blocks;
    const unsigned int* cand_u = cand_u_b + (size_t)bi * 16384;
    const int* cand_b = cand_b_b + (size_t)bi * 16384;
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

// 21. QSA Flash Decode Split-K multi-slot: grid(16, 32, B), block(64, 1, 1)
extern "C" __global__ __launch_bounds__(64, 16)
void qsa_flash_decode_split_mb(
    const float* __restrict__ q_all_b,      // [B, 4096]
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ sel_idxs_b,   // [B, 2048]
    const int*   __restrict__ slot_ids,     // [B]
    const int*   __restrict__ step_states,  // [B, 9]
    float*       __restrict__ part_m_b,     // [B, 16 * 32]
    float*       __restrict__ part_l_b,     // [B, 16 * 32]
    float*       __restrict__ part_acc_b,   // [B, 16 * 32 * 256]
    const int*   __restrict__ page_table,
    int                       max_pages
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int bi = blockIdx.z;
    const int* st = step_states + bi * 9;
    int n_sel = st[3];
    int n_split = st[4];
    if (s >= n_split) return;

    int slot_id = slot_ids[bi];
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    int kv = h >> 3;
    int lane = threadIdx.x;
    int d0 = lane * 4;

    const float* qh = q_all_b + (size_t)bi * 4096 + h * 256 + d0;
    const int* sel_idxs = sel_idxs_b + (size_t)bi * 2048;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;

    int i = start;
    for (; i + 3 < end; i += 4) {
        size_t p0 = (size_t)paged_kv_pos_mb(pt, sel_idxs[i + 0]);
        size_t p1 = (size_t)paged_kv_pos_mb(pt, sel_idxs[i + 1]);
        size_t p2 = (size_t)paged_kv_pos_mb(pt, sel_idxs[i + 2]);
        size_t p3 = (size_t)paged_kv_pos_mb(pt, sel_idxs[i + 3]);
        uint2 ku0 = *(const uint2*)(k_cache + (p0 * 2 + kv) * 256 + d0);
        uint2 ku1 = *(const uint2*)(k_cache + (p1 * 2 + kv) * 256 + d0);
        uint2 ku2 = *(const uint2*)(k_cache + (p2 * 2 + kv) * 256 + d0);
        uint2 ku3 = *(const uint2*)(k_cache + (p3 * 2 + kv) * 256 + d0);
        uint2 vu0 = *(const uint2*)(v_cache + (p0 * 2 + kv) * 256 + d0);
        uint2 vu1 = *(const uint2*)(v_cache + (p1 * 2 + kv) * 256 + d0);
        uint2 vu2 = *(const uint2*)(v_cache + (p2 * 2 + kv) * 256 + d0);
        uint2 vu3 = *(const uint2*)(v_cache + (p3 * 2 + kv) * 256 + d0);
        uint2 kus[4] = { ku0, ku1, ku2, ku3 };
        uint2 vus[4] = { vu0, vu1, vu2, vu3 };
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const half* kp = (const half*)&kus[u];
            const half* vp = (const half*)&vus[u];
            float2 kf01 = __half22float2(*(const half2*)kp);
            float2 kf23 = __half22float2(*(const half2*)(kp + 2));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_mb(qk) * kq_scale;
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
        size_t kp_pos = (size_t)paged_kv_pos_mb(pt, sel_idxs[i]);
        uint2 ku = *(const uint2*)(k_cache + (kp_pos * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + (kp_pos * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_mb(qk) * kq_scale;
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

    int out_i = (bi * 16 + h) * 32 + s;
    part_m_b[out_i] = m_max;
    part_l_b[out_i] = l_sum;
    float* pa = part_acc_b + (size_t)out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

// 22. QSA Flash Decode Reduce -> Q8_1 multi-slot: grid(16, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_reduce_q8_mb(
    const float* __restrict__ part_m_b,      // [B, 16 * 32]
    const float* __restrict__ part_l_b,      // [B, 16 * 32]
    const float* __restrict__ part_acc_b,    // [B, 16 * 32 * 256]
    const float* __restrict__ gate_all_b,    // [B, 4096]
    const int*   __restrict__ step_states,   // [B, 9]
    int*         __restrict__ out_qs_b,      // [B, 128 * 8]
    half2*       __restrict__ out_ds_b       // [B, 128]
) {
    int h = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int n_split = step_states[bi * 9 + 4];
    int base_hs = (bi * 16 + h) * 32;

    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m_b[base_hs + s]);
    float l_g = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        int idx = base_hs + s;
        float alpha = __expf(part_m_b[idx] - m_g);
        l_g += part_l_b[idx] * alpha;
        acc += part_acc_b[(size_t)idx * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float out_v = o * fast_sigmoid_mb(gate_all_b[(size_t)bi * 4096 + h * 256 + tid]);
    int gb = bi * 128 + h * 8 + (tid >> 5);
    quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_b + gb * 8, out_ds_b + gb);
}

// ============================================================================
// PATCH P2 & P3 Multi-Slot: HC RMSNorm 60-CU (64*B WG) & QSA Dense Fast-Path (< 2048)
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 8)
void hc_rms_norm_q8_mb_s1(
    const float* __restrict__ res_hc_batch, // [B, 8192]
    float*       __restrict__ out_part      // [B * 4 * 16]
) {
    int bx = blockIdx.x;
    int cy = blockIdx.y; // bi * 4 + c
    int bi = cy >> 2;
    int c  = cy & 3;
    int lane = threadIdx.x;
    const float2* x2 = (const float2*)(res_hc_batch + (size_t)bi * 8192 + (size_t)c * 2048 + (size_t)bx * 128);
    float2 v = x2[lane];
    float wsum = wave64_sum_dpp_mb(v.x * v.x + v.y * v.y);
    if (lane == 0) out_part[cy * 16 + bx] = wsum;
}

extern "C" __global__ __launch_bounds__(128, 8)
void hc_rms_norm_q8_mb_s2(
    const float* __restrict__ res_hc_batch, // [B, 8192]
    const float* __restrict__ w_norm,       // [8192]
    const float* __restrict__ in_part,      // [B * 4 * 16]
    float*       __restrict__ out_xn_batch, // [B, 8192]
    int*         __restrict__ out_qs_batch, // [B, 256 * 8]
    half2*       __restrict__ out_ds_batch  // [B, 256]
) {
    __shared__ float s_inv;
    int bx = blockIdx.x;
    int cy = blockIdx.y; // bi * 4 + c
    int bi = cy >> 2;
    int c  = cy & 3;
    int tid = threadIdx.x;
    if (tid < 64) {
        float p = (tid < 16) ? in_part[cy * 16 + tid] : 0.0f;
        p += __shfl_xor(p, 8, 64);
        p += __shfl_xor(p, 4, 64);
        p += __shfl_xor(p, 2, 64);
        p += __shfl_xor(p, 1, 64);
        if (tid == 0) s_inv = rsqrtf(p / 2048.0f + 1e-6f);
    }
    __syncthreads();
    size_t w_off = (size_t)c * 2048 + (size_t)bx * 128 + tid;
    size_t b_off = (size_t)bi * 8192 + w_off;
    float y = res_hc_batch[b_off] * s_inv * w_norm[w_off];
    out_xn_batch[b_off] = y;
    int gb = bi * 256 + c * 64 + bx * 4 + (tid >> 5);
    quantize_q8_32lanes_mb(y, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
}

// Grid: (1, B, 1), Block: (128, 1, 1) -> popola k_raw_ring & pool_qs/d senza idx_q
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_idx_k_pool_only_mb(
    const float*  __restrict__ k_raw_batch,  // [B, 128]
    const float*  __restrict__ k_norm_w,     // [128]
    const int*    __restrict__ slot_ids,     // [B]
    const int*    __restrict__ step_states,  // [B, 9]
    float* const* __restrict__ k_ring_ptrs,  // [n_slots]
    int*          __restrict__ pool_qs,
    half*         __restrict__ pool_d,
    const int*    __restrict__ page_table,
    int                        max_pages
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int slot_id = slot_ids[bi];
    const int* st = step_states + bi * 9;
    int pos = st[0];
    int slot4 = pos & 3;
    float* k_raw_ring = k_ring_ptrs[slot_id];
    float kv = k_raw_batch[(size_t)bi * 128 + tid];
    k_raw_ring[slot4 * 128 + tid] = kv;
    if (slot4 != 3) return;

    float mean_k = 0.25f * (
        k_raw_ring[0 * 128 + tid] +
        k_raw_ring[1 * 128 + tid] +
        k_raw_ring[2 * 128 + tid] +
        kv
    );
    float wsum = wave64_sum_dpp_mb(mean_k * mean_k);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = mean_k * rms * k_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = (pair % 3 == 1 && pair < 33) ? st[7]
                 : (pair % 3 == 2 && pair < 30) ? st[8]
                 : st[6];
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

    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    size_t blk_idx = (size_t)paged_pool_blk_mb(pt, pos >> 2);
    size_t gb = blk_idx * 4 + (size_t)(tid >> 5);
    if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
    if (sub32 == 0) pool_d[gb] = __float2half(d);
}

// Grid: (16, 16, B), Block: (64, 1, 1) -> attenzione diretta senza sel_idxs per pos < 2048
extern "C" __global__ __launch_bounds__(64, 6)
void qsa_flash_decode_dense_split_mb(
    const float* __restrict__ q_all_b,      // [B, 4096]
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ slot_ids,     // [B]
    const int*   __restrict__ step_states,  // [B, 9]
    float*       __restrict__ part_m_b,     // [B, 16 * 32]
    float*       __restrict__ part_l_b,     // [B, 16 * 32]
    float*       __restrict__ part_acc_b,   // [B, 16 * 32 * 256]
    const int*   __restrict__ page_table,
    int                       max_pages
) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int bi = blockIdx.z;
    const int* st = step_states + bi * 9;
    int n_sel = st[3];
    int n_split = st[4];
    if (s >= n_split) return;

    int slot_id = slot_ids[bi];
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    int kv = h >> 3;
    int lane = threadIdx.x;
    int d0 = lane * 4;

    const float* qh = q_all_b + (size_t)bi * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;

    int i = start;
    for (; i + 3 < end; i += 4) {
        size_t p0 = (size_t)paged_kv_pos_mb(pt, i + 0);
        size_t p1 = (size_t)paged_kv_pos_mb(pt, i + 1);
        size_t p2 = (size_t)paged_kv_pos_mb(pt, i + 2);
        size_t p3 = (size_t)paged_kv_pos_mb(pt, i + 3);
        uint2 ku0 = *(const uint2*)(k_cache + (p0 * 2 + kv) * 256 + d0);
        uint2 ku1 = *(const uint2*)(k_cache + (p1 * 2 + kv) * 256 + d0);
        uint2 ku2 = *(const uint2*)(k_cache + (p2 * 2 + kv) * 256 + d0);
        uint2 ku3 = *(const uint2*)(k_cache + (p3 * 2 + kv) * 256 + d0);
        uint2 vu0 = *(const uint2*)(v_cache + (p0 * 2 + kv) * 256 + d0);
        uint2 vu1 = *(const uint2*)(v_cache + (p1 * 2 + kv) * 256 + d0);
        uint2 vu2 = *(const uint2*)(v_cache + (p2 * 2 + kv) * 256 + d0);
        uint2 vu3 = *(const uint2*)(v_cache + (p3 * 2 + kv) * 256 + d0);
        uint2 kus[4] = { ku0, ku1, ku2, ku3 };
        uint2 vus[4] = { vu0, vu1, vu2, vu3 };
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const half* kp = (const half*)&kus[u];
            const half* vp = (const half*)&vus[u];
            float2 kf01 = __half22float2(*(const half2*)kp);
            float2 kf23 = __half22float2(*(const half2*)(kp + 2));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_mb(qk) * kq_scale;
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
        size_t kp_pos = (size_t)paged_kv_pos_mb(pt, i);
        uint2 ku = *(const uint2*)(k_cache + (kp_pos * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + (kp_pos * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_mb(qk) * kq_scale;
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

    int out_i = (bi * 16 + h) * 32 + s;
    part_m_b[out_i] = m_max;
    part_l_b[out_i] = l_sum;
    float* pa = part_acc_b + (size_t)out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

// ============================================================================
// PATCH T09.1 & T09.2: Multi-Slot B<=4 Zero-Atomic 60-CU + QSA 1step + Fused GDN
// ============================================================================

// T09: Embed init da tok_q8 VRAM per B slot: grid(1, B, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void embed_init_from_tok_q8_mb_p256(
    const unsigned char* __restrict__ tok_q8,
    const int*           __restrict__ tok_ids,     // [B]
    float*               __restrict__ res_hc_batch,// [B, 8192]
    float*               __restrict__ out_part256  // [B, 4, 256]
) {
    __shared__ float s_w[4];
    int tid = threadIdx.x;
    int bi = blockIdx.y;
    int tok_id = tok_ids[bi];
    const unsigned char* row = tok_q8 + (size_t)tok_id * 2176;

    int blk = tid >> 2;
    int sub = (tid & 3) * 8;
    const unsigned char* bp = row + blk * 34;
    float d = __half2float(*(const half*)bp);
    const signed char* qp = (const signed char*)(bp + 2 + sub);

    float* dst = res_hc_batch + (size_t)bi * 8192;
    int base = blk * 32 + sub;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = (float)qp[k] * d;
        int idx = base + k;
        dst[idx]        = v;
        dst[2048 + idx] = v;
        dst[4096 + idx] = v;
        dst[6144 + idx] = v;
        sq += v * v;
    }
    float wsum = wave64_sum_dpp_mb(sq);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();

    float* p_bi = out_part256 + (size_t)bi * 1024;
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        p_bi[0 * 256] = tot;
        p_bi[1 * 256] = tot;
        p_bi[2 * 256] = tot;
        p_bi[3 * 256] = tot;
    } else {
        p_bi[0 * 256 + tid] = 0.0f;
        p_bi[1 * 256 + tid] = 0.0f;
        p_bi[2 * 256 + tid] = 0.0f;
        p_bi[3 * 256 + tid] = 0.0f;
    }
}

// T09.2: PLE inject layer 1 con scrittura partizioni out_part256[B, 4, 256]
extern "C" __global__ __launch_bounds__(256, 4)
void ple_inject_layer1_mb_p256(
    const float*  __restrict__ ple_key_batch,
    const float*  __restrict__ ple_val_batch,
    const float*  __restrict__ norm_key_w,
    const float*  __restrict__ norm_qry_w,
    const float*  __restrict__ norm_conv_w,
    const half*   __restrict__ conv1d_w,
    float* const* __restrict__ conv_hist_ptrs,
    const int*    __restrict__ slot_ids,
    const int*    __restrict__ step_states,
    float*        __restrict__ res_hc_batch,
    float*        __restrict__ out_part256
) {
    __shared__ float s_red[256];
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int slot_id = slot_ids[b];
    int hist_pos = step_states[b * 9 + 2];
    float* conv_hist = conv_hist_ptrs[slot_id];
    const float* ple_key_f32 = ple_key_batch + (size_t)b * 8192;
    const float* ple_val_f32 = ple_val_batch + (size_t)b * 2048;
    float* res_hc = res_hc_batch + (size_t)b * 8192;
    float* p_bi = out_part256 + (size_t)b * 1024;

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
        gates[c] = fast_sigmoid_mb(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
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
            float cv = fast_silu_mb(
                __half2float(wp[0]) * x9 +
                __half2float(wp[1]) * x6 +
                __half2float(wp[2]) * x3 +
                __half2float(wp[3]) * x_cur
            );
            float nv = res_hc[u] + gv + cv;
            res_hc[u] = nv;
            sq_new += nv * nv;
        }
        p_bi[c * 256 + tid] = sq_new;
    }
}

// T09.2: HC Apply Norm Q8 su 60 CU (grid(64, B, 1), block(128, 1, 1)) = 256 WG a B=4!
extern "C" __global__ __launch_bounds__(128, 8)
void hc_apply_norm_q8_64_mb_p256(
    const float* __restrict__ res_hc_batch, // [B, 8192]
    const float* __restrict__ w_norm,       // [8192]
    const float* __restrict__ hc_part256,   // [B, 4, 256]
    float*       __restrict__ out_xn_batch, // [B, 8192]
    int*         __restrict__ out_qs_batch, // [B, 256 * 8]
    half2*       __restrict__ out_ds_batch  // [B, 256]
) {
    __shared__ float s_w[2];
    int c   = blockIdx.x >> 4;
    int sub = blockIdx.x & 15;
    int bi  = blockIdx.y;
    int tid = threadIdx.x;

    const float* pc = hc_part256 + (size_t)bi * 1024 + (c << 8);
    float p = pc[tid] + pc[128 + tid];
    float wsum = wave64_sum_dpp_mb(p);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();

    float tot_sq = s_w[0] + s_w[1];
    float rms_inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + 1e-6f);

    int idx = (sub << 7) + tid;
    size_t w_off = (size_t)(c << 11) + idx;
    size_t b_off = (size_t)bi * 8192 + w_off;
    float v = res_hc_batch[b_off] * rms_inv * w_norm[w_off];
    out_xn_batch[b_off] = v;

    int gb = bi * 256 + (c << 6) + (sub << 2) + (tid >> 5);
    quantize_q8_32lanes_mb(v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
}

// T09: Fused GDN Conv1D + L2 Norm + State Step Q8 multi-slot (-30 kernel/step)
// Grid: (32, B, 1), Block: (512, 1, 1)
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_conv_and_state_step_q8_mb(
    const float*  __restrict__ qkv_batch,      // [B, 12288]
    const float*  __restrict__ ba_batch,       // [B, 64]
    const float*  __restrict__ conv_w,         // [4 * 8192]
    const float*  __restrict__ ssm_dt,         // [32]
    const float*  __restrict__ ssm_a,          // [32]
    float* const* __restrict__ conv_hist_ptrs, // [n_slots]
    const float*  __restrict__ ssm_norm,       // [128]
    half* const*  __restrict__ m_ptrs,         // [n_slots]
    const int*    __restrict__ slot_ids,       // [B]
    const int*    __restrict__ step_states,    // [B, 9]
    int*          __restrict__ out_qs_batch,   // [B, 128 * 8]
    half2*        __restrict__ out_ds_batch    // [B, 128]
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_v[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];
    __shared__ float s_beta;
    __shared__ float s_decay;

    int h = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int hk = h & 15;
    int slot_id = slot_ids[bi];
    int hist_pos = step_states[bi * 9 + 1];
    int p1 = (hist_pos + 2) % 3;
    int p2 = (hist_pos + 1) % 3;

    float* conv_hist = conv_hist_ptrs[slot_id];
    half* state_m = m_ptrs[slot_id];
    const float* qkv_raw = qkv_batch + (size_t)bi * 12288;
    const float* ba_raw  = ba_batch + (size_t)bi * 64;

    if (tid < 128) {
        int ch = hk * 128 + tid;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_mb(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_q[tid] = y;
    } else if (tid < 256) {
        int i = tid - 128;
        int ch = 2048 + hk * 128 + i;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_mb(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_k[i] = y;
    } else if (tid < 384) {
        int i = tid - 256;
        int ch = 4096 + h * 128 + i;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        conv_hist[hist_pos * 8192 + ch] = x;
        s_v[i] = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
    } else if (tid == 384) {
        s_beta = fast_sigmoid_mb(ba_raw[h]);
        s_decay = __expf(softplus_stable_mb(ba_raw[32 + h] + ssm_dt[h]) * ssm_a[h]);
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
        float wsum = wave64_sum_dpp_mb(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();

    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        const float* z_all = qkv_raw + 8192;
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_mb(z_all[h * 128 + tid]);
        int gb = bi * 128 + h * 4 + (tid >> 5);
        quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
    }
}

// T09.2: ssm_out/qsa_out multi-slot B<=4 con scrittura partizioni out_part256[B, 4, 256]
extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemv_sdot4_hc_smallb_p256(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs_batch,   // [B, 128 * 8]
    const half2*        __restrict__ x_ds_batch,   // [B, 128]
    const float*        __restrict__ inject_batch, // [B, 4]
    float*              __restrict__ res_hc_batch, // [B, 8192]
    int rows,
    int k_blocks, // 128
    int B,
    float*              __restrict__ out_part256   // [B, 4, 256]
) {
    __shared__ int   s_xqs[4][128][8];
    __shared__ half2 s_xds[4][128];
    __shared__ float s_out[4][16];
    __shared__ float s_inj[4][4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int base_row = blockIdx.x << 4;
    int row = base_row + (wave_id << 2) + (lane_id >> 4);
    int b16 = lane_id & 15;

    if (tid < B * 4) {
        int bi = tid >> 2;
        int c  = tid & 3;
        s_inj[bi][c] = 2.0f * fast_sigmoid_mb(inject_batch[bi * 4 + c]);
    }

    int local_r = (wave_id << 2) + (lane_id >> 4);
    int kb_ld = tid & 127;
    int g_ld = tid >> 7;
    for (int bi = g_ld; bi < B; bi += 2) {
        int xo = bi * 128 + kb_ld;
        const int* xp = x_qs_batch + (xo << 3);
        int4 v0 = ((const int4*)xp)[0];
        int4 v1 = ((const int4*)xp)[1];
        s_xqs[bi][kb_ld][0] = v0.x; s_xqs[bi][kb_ld][1] = v0.y;
        s_xqs[bi][kb_ld][2] = v0.z; s_xqs[bi][kb_ld][3] = v0.w;
        s_xqs[bi][kb_ld][4] = v1.x; s_xqs[bi][kb_ld][5] = v1.y;
        s_xqs[bi][kb_ld][6] = v1.z; s_xqs[bi][kb_ld][7] = v1.w;
        s_xds[bi][kb_ld] = x_ds_batch[xo];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (row < rows) {
        size_t row_off = (size_t)row * (size_t)k_blocks;
        for (int kk = b16; kk < 128; kk += 16) {
            size_t wo = row_off + kk;
            int w[8];
            q5_unpack_i8_mb(w_qs[wo], w_qh[wo], w);
            float2 wf = __half22float2(w_dm[wo]);
            {
                float2 xf = __half22float2(s_xds[0][kk]);
                const int* xp = s_xqs[0][kk];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                acc0 += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
            if (B > 1) {
                float2 xf = __half22float2(s_xds[1][kk]);
                const int* xp = s_xqs[1][kk];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                acc1 += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
            if (B > 2) {
                float2 xf = __half22float2(s_xds[2][kk]);
                const int* xp = s_xqs[2][kk];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                acc2 += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
            if (B > 3) {
                float2 xf = __half22float2(s_xds[3][kk]);
                const int* xp = s_xqs[3][kk];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(w[0], xp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(w[4], xp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(w[1], xp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(w[5], xp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(w[2], xp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(w[6], xp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(w[3], xp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(w[7], xp[7], dot, false);
                acc3 += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
        }
    }
    float r0 = row16_sum_dpp_mb(acc0); if (b16 == 15) s_out[0][local_r] = r0;
    if (B > 1) { float r1 = row16_sum_dpp_mb(acc1); if (b16 == 15) s_out[1][local_r] = r1; }
    if (B > 2) { float r2 = row16_sum_dpp_mb(acc2); if (b16 == 15) s_out[2][local_r] = r2; }
    if (B > 3) { float r3 = row16_sum_dpp_mb(acc3); if (b16 == 15) s_out[3][local_r] = r3; }
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        int grow = base_row + r;
        for (int bi = 0; bi < B; ++bi) {
            float nv = 0.0f;
            if (grow < rows) {
                int idx = c * 2048 + grow;
                nv = res_hc_batch[(size_t)bi * 8192 + idx] + s_out[bi][r] * s_inj[bi][c];
                res_hc_batch[(size_t)bi * 8192 + idx] = nv;
            }
            float sq = nv * nv;
            sq += __shfl_xor(sq, 8, 64);
            sq += __shfl_xor(sq, 4, 64);
            sq += __shfl_xor(sq, 2, 64);
            sq += __shfl_xor(sq, 1, 64);
            if (r == 0) out_part256[(size_t)bi * 1024 + (c << 8) + blockIdx.x] = sq;
            if (r == 1) out_part256[(size_t)bi * 1024 + (c << 8) + 128 + blockIdx.x] = 0.0f;
        }
    }
}

// T09.2: MoE Down Q5 multi-slot B<=4 con scrittura partizioni out_part256[B, 4, 256]
extern "C" __global__ __launch_bounds__(256, 3)
void moe_down_sdot4_hc_q5_smallb_p256(
    const uint4*        __restrict__ wd_qs,   const unsigned int* __restrict__ wd_qh,   const half2* __restrict__ wd_dm,
    const uint4*        __restrict__ wdsh_qs, const unsigned int* __restrict__ wdsh_qh, const half2* __restrict__ wdsh_dm,
    const int*          __restrict__ mid_qs_batch,
    const half2*        __restrict__ mid_ds_batch,
    const float*        __restrict__ exp_w_batch,
    const int*          __restrict__ uniq_eids,
    const int*          __restrict__ uniq_cnts,
    const int*          __restrict__ uniq_items,
    const int*          __restrict__ n_uniq_ptr,
    const float*        __restrict__ inject_batch,
    float*              __restrict__ res_hc_batch,
    int                              B,
    float*              __restrict__ out_part256
) {
    __shared__ int   s_mqs[36][16][8];
    __shared__ half2 s_mds[36][16];
    __shared__ float s_out[4][16];
    __shared__ float s_inj[4][4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int base_row = blockIdx.x << 4;
    int row      = base_row + (wave_id << 2) + sub_row;

    if (tid < B * 4) {
        int bi = tid >> 2;
        int c  = tid & 3;
        s_inj[bi][c] = 2.0f * fast_sigmoid_mb(inject_batch[bi * 4 + c]);
    }

    int n_uniq = *n_uniq_ptr;
    int m_grp = tid >> 4;
    int kb_ld = tid & 15;
    for (int mb = m_grp; mb < B * 9; mb += 16) {
        int g_mb = mb * 16 + kb_ld;
        const int* mp = mid_qs_batch + (g_mb << 3);
        int4 v0 = ((const int4*)mp)[0];
        int4 v1 = ((const int4*)mp)[1];
        s_mqs[mb][kb_ld][0] = v0.x; s_mqs[mb][kb_ld][1] = v0.y;
        s_mqs[mb][kb_ld][2] = v0.z; s_mqs[mb][kb_ld][3] = v0.w;
        s_mqs[mb][kb_ld][4] = v1.x; s_mqs[mb][kb_ld][5] = v1.y;
        s_mqs[mb][kb_ld][6] = v1.z; s_mqs[mb][kb_ld][7] = v1.w;
        s_mds[mb][kb_ld] = mid_ds_batch[g_mb];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int u = 0; u < n_uniq; ++u) {
        int eid = uniq_eids[u];
        int cnt = uniq_cnts[u];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        int w[8];
        q5_unpack_i8_mb(wd_qs[off], wd_qh[off], w);
        float2 df = __half22float2(wd_dm[off]);

        for (int j = 0; j < cnt; ++j) {
            int item = uniq_items[u * 8 + j];
            int bi = item >> 8;
            int k_idx = item & 255;
            int mb = bi * 9 + k_idx;
            float wt = exp_w_batch[mb];
            float2 xf = __half22float2(s_mds[mb][b]);
            const int* mp = s_mqs[mb][b];
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
            float term = wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            if (bi == 0) acc0 += term;
            else if (bi == 1) acc1 += term;
            else if (bi == 2) acc2 += term;
            else acc3 += term;
        }
    }
    {
        size_t off = (size_t)row * 16 + b;
        int w[8];
        q5_unpack_i8_mb(wdsh_qs[off], wdsh_qh[off], w);
        float2 df = __half22float2(wdsh_dm[off]);
        for (int bi = 0; bi < B; ++bi) {
            int mb = bi * 9 + 8;
            float wt = exp_w_batch[mb];
            float2 xf = __half22float2(s_mds[mb][b]);
            const int* mp = s_mqs[mb][b];
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w[0], mp[0], dot, false);
            dot = __builtin_amdgcn_sdot4(w[4], mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(w[1], mp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w[5], mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w[2], mp[2], dot, false);
            dot = __builtin_amdgcn_sdot4(w[6], mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(w[3], mp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w[7], mp[7], dot, false);
            float term = wt * (df.x * xf.x * (float)dot + df.y * xf.y);
            if (bi == 0) acc0 += term;
            else if (bi == 1) acc1 += term;
            else if (bi == 2) acc2 += term;
            else acc3 += term;
        }
    }
    int lr = (wave_id << 2) + sub_row;
    float r0 = row16_sum_dpp_mb(acc0); if (b == 15) s_out[0][lr] = r0;
    if (B > 1) { float r1 = row16_sum_dpp_mb(acc1); if (b == 15) s_out[1][lr] = r1; }
    if (B > 2) { float r2 = row16_sum_dpp_mb(acc2); if (b == 15) s_out[2][lr] = r2; }
    if (B > 3) { float r3 = row16_sum_dpp_mb(acc3); if (b == 15) s_out[3][lr] = r3; }
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        for (int bi = 0; bi < B; ++bi) {
            int idx = c * 2048 + base_row + r;
            float nv = res_hc_batch[(size_t)bi * 8192 + idx] + s_out[bi][r] * s_inj[bi][c];
            res_hc_batch[(size_t)bi * 8192 + idx] = nv;
            float sq = nv * nv;
            sq += __shfl_xor(sq, 8, 64);
            sq += __shfl_xor(sq, 4, 64);
            sq += __shfl_xor(sq, 2, 64);
            sq += __shfl_xor(sq, 1, 64);
            if (r == 0) out_part256[(size_t)bi * 1024 + (c << 8) + blockIdx.x] = sq;
            if (r == 1) out_part256[(size_t)bi * 1024 + (c << 8) + 128 + blockIdx.x] = 0.0f;
        }
    }
}

// T09.1: QSA Dense 1-Step Multi-Slot (< 2048): fonde Flash-Decode + Reduce + Gate + Quantize Q8!
// Grid: (16, B, 1), Block: (256, 1, 1) -> elimina fn_mb_qsa_attn_reduce_q8 (-10 kernel/step)
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_dense_1step_mb(
    const float* __restrict__ q_all_b,      // [B, 4096]
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const float* __restrict__ gate_all_b,   // [B, 4096]
    const int*   __restrict__ slot_ids,     // [B]
    const int*   __restrict__ step_states,  // [B, 9]
    int*         __restrict__ out_qs_b,     // [B, 128 * 8]
    half2*       __restrict__ out_ds_b,     // [B, 128]
    const int*   __restrict__ page_table,
    int                       max_pages
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_a[4][256];

    int h = blockIdx.x;
    int bi = blockIdx.y;
    int kv = h >> 3;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int d0 = lane << 2;

    int slot_id = slot_ids[bi];
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    int n_sel = step_states[bi * 9 + 3];
    int chunk = (n_sel + 3) >> 2;
    int start = wave_id * chunk;
    int end = start + chunk;
    if (end > n_sel) end = n_sel;

    const float* qh = q_all_b + (size_t)bi * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;

    for (int i = start; i < end; ++i) {
        size_t p_pos = (size_t)paged_kv_pos_mb(pt, i);
        uint2 ku = *(const uint2*)(k_cache + (p_pos * 2 + kv) * 256 + d0);
        uint2 vu = *(const uint2*)(v_cache + (p_pos * 2 + kv) * 256 + d0);
        const half* kp = (const half*)&ku;
        const half* vp = (const half*)&vu;
        float2 kf01 = __half22float2(*(const half2*)kp);
        float2 kf23 = __half22float2(*(const half2*)(kp + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp_mb(qk) * kq_scale;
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
    float out_v = o * fast_sigmoid_mb(gate_all_b[(size_t)bi * 4096 + h * 256 + tid]);

    int gb = bi * 128 + h * 8 + (tid >> 5);
    quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_b + gb * 8, out_ds_b + gb);
}

// ============================================================================
// T12.3: Prompt-Lookup Speculative Decoding (PLD) K=3 (B=4 sequential on 1 slot)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4)
void ple_inject_layer1_seq4(
    const float*  __restrict__ ple_key_batch,    // [4, 8192]
    const float*  __restrict__ ple_val_batch,    // [4, 2048]
    const float*  __restrict__ norm_key_w,       // [8192]
    const float*  __restrict__ norm_qry_w,       // [8192]
    const float*  __restrict__ norm_conv_w,      // [8192]
    const half*   __restrict__ conv1d_w,         // [8192, 4]
    float* const* __restrict__ conv_hist_ptrs,   // [n_slots]
    const int*    __restrict__ slot_ids,         // [4] (all == slot_id)
    const int*    __restrict__ step_states,      // [4, 9]
    float*        __restrict__ res_hc_batch,     // [4, 8192]
    float*        __restrict__ out_part256,      // [4, 4, 256]
    float*        __restrict__ snap_ple_hist_3   // [3, 9 * 8192]
) {
    __shared__ float s_red[256];
    int tid = threadIdx.x;
    int slot_id = slot_ids[0];
    float* conv_hist = conv_hist_ptrs[slot_id];

    for (int b = 0; b < 4; ++b) {
        int hist_pos = step_states[b * 9 + 2];
        const float* ple_key_f32 = ple_key_batch + (size_t)b * 8192;
        const float* ple_val_f32 = ple_val_batch + (size_t)b * 2048;
        float* res_hc = res_hc_batch + (size_t)b * 8192;
        float* p_bi = out_part256 + (size_t)b * 1024;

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
            gates[c] = fast_sigmoid_mb(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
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
                float cv = fast_silu_mb(
                    __half2float(wp[0]) * x9 +
                    __half2float(wp[1]) * x6 +
                    __half2float(wp[2]) * x3 +
                    __half2float(wp[3]) * x_cur
                );
                float nv = res_hc[u] + gv + cv;
                res_hc[u] = nv;
                sq_new += nv * nv;
            }
            p_bi[c * 256 + tid] = sq_new;
        }
        if (b < 3) {
            float* sn = snap_ple_hist_3 + (size_t)b * (9 * 8192);
            for (int k = tid; k < 9 * 8192; k += 256) {
                sn[k] = conv_hist[k];
            }
        }
    }
}

// Grid: (32, 1, 1), Block: (512, 1, 1) -> 4 step causali sequenziali sullo stesso slot con snapshot m=0,1,2
extern "C" __global__ __launch_bounds__(512, 1)
void gdn_conv_and_state_step_q8_seq4(
    const float*  __restrict__ qkv_batch,      // [4, 12288]
    const float*  __restrict__ ba_batch,       // [4, 64]
    const float*  __restrict__ conv_w,         // [4 * 8192]
    const float*  __restrict__ ssm_dt,         // [32]
    const float*  __restrict__ ssm_a,          // [32]
    float* const* __restrict__ conv_hist_ptrs, // [n_slots]
    const float*  __restrict__ ssm_norm,       // [128]
    half* const*  __restrict__ m_ptrs,         // [n_slots]
    const int*    __restrict__ slot_ids,       // [4]
    const int*    __restrict__ step_states,    // [4, 9]
    int*          __restrict__ out_qs_batch,   // [4, 128 * 8]
    half2*        __restrict__ out_ds_batch,   // [4, 128]
    half*         __restrict__ snap_m_3,       // [3, 32 * 128 * 128]
    float*        __restrict__ snap_conv_3     // [3, 3 * 8192]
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
    int slot_id = slot_ids[0];

    float* conv_hist = conv_hist_ptrs[slot_id];
    half* state_m = m_ptrs[slot_id];

    int hist_pos0 = step_states[0 * 9 + 1];
    int p1_0 = (hist_pos0 + 2) % 3;
    int p2_0 = (hist_pos0 + 1) % 3;

    int ch_conv = 0;
    float c0_reg = 0.0f, c1_reg = 0.0f;
    if (tid < 128) {
        ch_conv = hk * 128 + tid;
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    } else if (tid < 256) {
        ch_conv = 2048 + hk * 128 + (tid - 128);
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    } else if (tid < 384) {
        ch_conv = 4096 + h * 128 + (tid - 256);
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    }

    int j = tid >> 2;
    int q_col = tid & 3;
    int col_base = q_col * 16;
    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;

    for (int bi = 0; bi < 4; ++bi) {
        int hist_pos = step_states[bi * 9 + 1];
        int p1 = (hist_pos + 2) % 3;
        int p2 = (hist_pos + 1) % 3;
        const float* qkv_raw = qkv_batch + (size_t)bi * 12288;
        const float* ba_raw  = ba_batch + (size_t)bi * 64;

        float x_cur = 0.0f;
        if (tid < 128) {
            x_cur = qkv_raw[ch_conv];
            if (h < 16) conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            float y = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
            float ss = wave64_sum_dpp_mb(y * y);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            s_q[tid] = y;
        } else if (tid < 256) {
            int i = tid - 128;
            x_cur = qkv_raw[ch_conv];
            if (h < 16) conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            float y = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
            float ss = wave64_sum_dpp_mb(y * y);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            s_k[i] = y;
        } else if (tid < 384) {
            int i = tid - 256;
            x_cur = qkv_raw[ch_conv];
            conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            s_v[i] = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
        } else if (tid == 384) {
            s_beta = fast_sigmoid_mb(ba_raw[h]);
            s_decay = __expf(softplus_stable_mb(ba_raw[32 + h] + ssm_dt[h]) * ssm_a[h]);
        }
        __syncthreads();

        if (bi < 3) {
            float* sn_c = snap_conv_3 + (size_t)bi * (3 * 8192);
            if ((tid < 256 && h < 16) || (tid >= 256 && tid < 384)) {
                sn_c[p2 * 8192 + ch_conv] = c0_reg;
                sn_c[p1 * 8192 + ch_conv] = c1_reg;
                sn_c[hist_pos * 8192 + ch_conv] = x_cur;
            }
        }
        c0_reg = c1_reg;
        c1_reg = x_cur;

        if (tid < 128) {
            s_q[tid] *= rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        } else if (tid < 256) {
            s_k[tid - 128] *= rsqrtf(s_w[2] + s_w[3] + 1e-6f);
        }
        __syncthreads();

        float decay = s_decay;
        float beta  = s_beta;
        float vj    = s_v[j];
        const float2* sk2 = (const float2*)s_k + col_base;
        const float2* sq2 = (const float2*)s_q + col_base;

        float mk = 0.0f;
        #pragma unroll 2
        for (int i = 0; i < 16; ++i) {
            float2 mv = __half22float2(M_row2[i]);
            mv.x *= decay; mv.y *= decay;
            float2 kv = sk2[i];
            mk += mv.x * kv.x + mv.y * kv.y;
        }
        mk += __shfl_xor(mk, 1, 64);
        mk += __shfl_xor(mk, 2, 64);

        float delta = (vj - mk) * beta;
        float mq = 0.0f;
        half2* sn_m_row2 = (bi < 3) ? ((half2*)(snap_m_3 + (size_t)bi * (32 * 128 * 128) + ((size_t)h * 128 + j) * 128) + col_base) : nullptr;
        #pragma unroll 2
        for (int i = 0; i < 16; ++i) {
            float2 mv = __half22float2(M_row2[i]);
            mv.x *= decay; mv.y *= decay;
            float2 kv = sk2[i];
            float2 qv = sq2[i];
            mv.x += delta * kv.x;
            mv.y += delta * kv.y;
            half2 mh = __float22half2_rn(mv);
            M_row2[i] = mh;
            if (bi < 3) {
                sn_m_row2[i] = mh;
            }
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
            float wsum = wave64_sum_dpp_mb(o_val * o_val);
            if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
        }
        __syncthreads();

        if (tid < 128) {
            float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
            const float* z_all = qkv_raw + 8192;
            float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_mb(z_all[h * 128 + tid]);
            int gb = bi * 128 + h * 4 + (tid >> 5);
            quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
        }
        __syncthreads();
    }
}

// Grid: (1, 1, 1), Block: (128, 1, 1) -> sequential k_raw_ring update for 4 tokens on 1 slot
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_idx_k_pool_only_seq4(
    const float*  __restrict__ k_raw_batch,  // [4, 128]
    const float*  __restrict__ k_norm_w,     // [128]
    const int*    __restrict__ slot_ids,     // [4]
    const int*    __restrict__ step_states,  // [4, 9]
    float* const* __restrict__ k_ring_ptrs,  // [n_slots]
    int*          __restrict__ pool_qs,
    half*         __restrict__ pool_d,
    const int*    __restrict__ page_table,
    int                        max_pages
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int tid = threadIdx.x;
    int slot_id = slot_ids[0];
    float* k_raw_ring = k_ring_ptrs[slot_id];
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;

    for (int bi = 0; bi < 4; ++bi) {
        const int* st = step_states + bi * 9;
        int pos = st[0];
        int slot4 = pos & 3;
        float kv = k_raw_batch[(size_t)bi * 128 + tid];
        k_raw_ring[slot4 * 128 + tid] = kv;
        if (slot4 != 3) continue;

        float mean_k = 0.25f * (
            k_raw_ring[0 * 128 + tid] +
            k_raw_ring[1 * 128 + tid] +
            k_raw_ring[2 * 128 + tid] +
            kv
        );
        float wsum = wave64_sum_dpp_mb(mean_k * mean_k);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = mean_k * rms * k_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            int mpos = (pair % 3 == 1 && pair < 33) ? st[7]
                     : (pair % 3 == 2 && pair < 30) ? st[8]
                     : st[6];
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

        size_t blk_idx = (size_t)paged_pool_blk_mb(pt, pos >> 2);
        size_t gb = blk_idx * 4 + (size_t)(tid >> 5);
        if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
        if (sub32 == 0) pool_d[gb] = __float2half(d);
    }
}

// Grid: (5, 1, 1), Block: (128, 1, 1) -> q_idx parallel for 4 tokens, k_raw_ring sequential
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_prep_mrope_seq4(
    const float*  __restrict__ q_idx_batch,  // [4, 512]
    const float*  __restrict__ k_raw_batch,  // [4, 128]
    const float*  __restrict__ q_norm_w,     // [128]
    const float*  __restrict__ k_norm_w,     // [128]
    const int*    __restrict__ slot_ids,     // [4]
    const int*    __restrict__ step_states,  // [4, 9]
    float* const* __restrict__ k_ring_ptrs,  // [n_slots]
    int*          __restrict__ out_q_qs,     // [4, 16 * 8]
    half2*        __restrict__ out_q_ds,     // [4, 16]
    int*          __restrict__ pool_qs,
    half*         __restrict__ pool_d,
    const int*    __restrict__ page_table,
    int                        max_pages
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int slot_id = slot_ids[0];

    if (b < 4) {
        for (int bi = 0; bi < 4; ++bi) {
            const int* st = step_states + bi * 9;
            float x = q_idx_batch[(size_t)bi * 512 + b * 128 + tid];
            float wsum = wave64_sum_dpp_mb(x * x);
            if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
            __syncthreads();
            float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
            s_vec[tid] = x * rms * q_norm_w[tid];
            __syncthreads();

            float out_v = s_vec[tid];
            if (tid < 64) {
                int pair = tid & 31;
                float theta = (float)st[5] * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
                float c = cosf(theta), s = sinf(theta);
                float x0 = s_vec[pair], x1 = s_vec[pair + 32];
                out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            int gb = bi * 16 + b * 4 + (tid >> 5);
            quantize_q8_32lanes_mb(out_v, tid & 31, out_q_qs + gb * 8, out_q_ds + gb);
            __syncthreads();
        }
        return;
    }

    float* k_raw_ring = k_ring_ptrs[slot_id];
    const int* pt = page_table + (size_t)slot_id * (size_t)max_pages;
    for (int bi = 0; bi < 4; ++bi) {
        const int* st = step_states + bi * 9;
        int pos = st[0];
        int slot4 = pos & 3;
        float kv = k_raw_batch[(size_t)bi * 128 + tid];
        k_raw_ring[slot4 * 128 + tid] = kv;
        if (slot4 != 3) continue;

        float mean_k = 0.25f * (
            k_raw_ring[0 * 128 + tid] +
            k_raw_ring[1 * 128 + tid] +
            k_raw_ring[2 * 128 + tid] +
            kv
        );
        float wsum = wave64_sum_dpp_mb(mean_k * mean_k);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = mean_k * rms * k_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            int mpos = (pair % 3 == 1 && pair < 33) ? st[7]
                     : (pair % 3 == 2 && pair < 30) ? st[8]
                     : st[6];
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

        size_t blk_idx = (size_t)paged_pool_blk_mb(pt, pos >> 2);
        size_t gb = blk_idx * 4 + (size_t)(tid >> 5);
        if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
        if (sub32 == 0) pool_d[gb] = __float2half(d);
    }
}


// ============================================================================
// T15: Vectorized uint4 Coalesced GDN for Multi-Slot B<=4 & Lossless PLD seq4 (idx4<<3 fixed)
// ============================================================================

extern "C" __global__ __launch_bounds__(512, 2)
void gdn_conv_and_state_step_q8_mb_v2(
    const float*  __restrict__ qkv_batch,
    const float*  __restrict__ ba_batch,
    const float*  __restrict__ conv_w,
    const float*  __restrict__ ssm_dt,
    const float*  __restrict__ ssm_a,
    float* const* __restrict__ conv_hist_ptrs,
    const float*  __restrict__ ssm_norm,
    half* const*  __restrict__ m_ptrs,
    const int*    __restrict__ slot_ids,
    const int*    __restrict__ step_states,
    int*          __restrict__ out_qs_batch,
    half2*        __restrict__ out_ds_batch
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_v[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];
    __shared__ float s_beta;
    __shared__ float s_decay;

    int h = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x;
    int hk = h & 15;
    int slot_id = slot_ids[bi];
    int hist_pos = step_states[bi * 9 + 1];
    int p1 = (hist_pos + 2) % 3;
    int p2 = (hist_pos + 1) % 3;

    float* conv_hist = conv_hist_ptrs[slot_id];
    half* state_m = m_ptrs[slot_id];
    const float* qkv_raw = qkv_batch + (size_t)bi * 12288;
    const float* ba_raw  = ba_batch + (size_t)bi * 64;

    if (tid < 128) {
        int ch = hk * 128 + tid;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_mb(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_q[tid] = y;
    } else if (tid < 256) {
        int i = tid - 128;
        int ch = 2048 + hk * 128 + i;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        if (h < 16) conv_hist[hist_pos * 8192 + ch] = x;
        float y = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
        float ss = wave64_sum_dpp_mb(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        s_k[i] = y;
    } else if (tid < 384) {
        int i = tid - 256;
        int ch = 4096 + h * 128 + i;
        float x = qkv_raw[ch];
        float c0 = conv_hist[p2 * 8192 + ch];
        float c1 = conv_hist[p1 * 8192 + ch];
        conv_hist[hist_pos * 8192 + ch] = x;
        s_v[i] = fast_silu_mb(conv_w[ch * 4 + 1] * c0 + conv_w[ch * 4 + 2] * c1 + conv_w[ch * 4 + 3] * x);
    } else if (tid == 384) {
        s_beta = fast_sigmoid_mb(ba_raw[h]);
        s_decay = __expf(softplus_stable_mb(ba_raw[32 + h] + ssm_dt[h]) * ssm_a[h]);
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

    uint4* M_row4 = (uint4*)(state_m + ((size_t)h * 128 + j) * 128);
    uint4 m_reg[4];
    float mk = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx4 = q_col + (i << 2);
        uint4 u = M_row4[idx4];
        const half2* h2 = (const half2*)&u;
        const float2* sk2 = (const float2*)(s_k + (idx4 << 3));
        half2 out_h2[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float2 mv = __half22float2(h2[c]);
            mv.x *= decay; mv.y *= decay;
            out_h2[c] = __float22half2_rn(mv);
            float2 kv = sk2[c];
            mk += mv.x * kv.x + mv.y * kv.y;
        }
        m_reg[i] = *(const uint4*)out_h2;
    }
    mk += __shfl_xor(mk, 1, 64);
    mk += __shfl_xor(mk, 2, 64);

    float delta = (vj - mk) * beta;
    float mq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx4 = q_col + (i << 2);
        uint4 u = m_reg[i];
        const half2* h2 = (const half2*)&u;
        const float2* sk2 = (const float2*)(s_k + (idx4 << 3));
        const float2* sq2 = (const float2*)(s_q + (idx4 << 3));
        half2 out_h2[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float2 mv = __half22float2(h2[c]);
            float2 kv = sk2[c];
            float2 qv = sq2[c];
            mv.x += delta * kv.x;
            mv.y += delta * kv.y;
            out_h2[c] = __float22half2_rn(mv);
            mq += mv.x * qv.x + mv.y * qv.y;
        }
        M_row4[idx4] = *(const uint4*)out_h2;
    }
    mq += __shfl_xor(mq, 1, 64);
    mq += __shfl_xor(mq, 2, 64);

    if (q_col == 0) {
        s_oval[j] = mq * 0.0883883476f;
    }
    __syncthreads();

    if (tid < 128) {
        float o_val = s_oval[tid];
        float wsum = wave64_sum_dpp_mb(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();

    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        const float* z_all = qkv_raw + 8192;
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_mb(z_all[h * 128 + tid]);
        int gb = bi * 128 + h * 4 + (tid >> 5);
        quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
    }
}

extern "C" __global__ __launch_bounds__(512, 1)
void gdn_conv_and_state_step_q8_seq4_v2(
    const float*  __restrict__ qkv_batch,
    const float*  __restrict__ ba_batch,
    const float*  __restrict__ conv_w,
    const float*  __restrict__ ssm_dt,
    const float*  __restrict__ ssm_a,
    float* const* __restrict__ conv_hist_ptrs,
    const float*  __restrict__ ssm_norm,
    half* const*  __restrict__ m_ptrs,
    const int*    __restrict__ slot_ids,
    const int*    __restrict__ step_states,
    int*          __restrict__ out_qs_batch,
    half2*        __restrict__ out_ds_batch,
    half*         __restrict__ snap_m_3,
    float*        __restrict__ snap_conv_3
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
    int slot_id = slot_ids[0];

    float* conv_hist = conv_hist_ptrs[slot_id];
    half* state_m = m_ptrs[slot_id];

    int hist_pos0 = step_states[0 * 9 + 1];
    int p1_0 = (hist_pos0 + 2) % 3;
    int p2_0 = (hist_pos0 + 1) % 3;

    int ch_conv = 0;
    float c0_reg = 0.0f, c1_reg = 0.0f;
    if (tid < 128) {
        ch_conv = hk * 128 + tid;
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    } else if (tid < 256) {
        ch_conv = 2048 + hk * 128 + (tid - 128);
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    } else if (tid < 384) {
        ch_conv = 4096 + h * 128 + (tid - 256);
        c0_reg = conv_hist[p2_0 * 8192 + ch_conv];
        c1_reg = conv_hist[p1_0 * 8192 + ch_conv];
    }

    int j = tid >> 2;
    int q_col = tid & 3;
    uint4* M_row4 = (uint4*)(state_m + ((size_t)h * 128 + j) * 128);

    #pragma unroll 1
    for (int bi = 0; bi < 4; ++bi) {
        int hist_pos = step_states[bi * 9 + 1];
        int p1 = (hist_pos + 2) % 3;
        int p2 = (hist_pos + 1) % 3;
        const float* qkv_raw = qkv_batch + (size_t)bi * 12288;
        const float* ba_raw  = ba_batch + (size_t)bi * 64;

        float x_cur = 0.0f;
        if (tid < 128) {
            x_cur = qkv_raw[ch_conv];
            if (h < 16) conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            float y = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
            float ss = wave64_sum_dpp_mb(y * y);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            s_q[tid] = y;
        } else if (tid < 256) {
            int i = tid - 128;
            x_cur = qkv_raw[ch_conv];
            if (h < 16) conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            float y = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
            float ss = wave64_sum_dpp_mb(y * y);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            s_k[i] = y;
        } else if (tid < 384) {
            int i = tid - 256;
            x_cur = qkv_raw[ch_conv];
            conv_hist[hist_pos * 8192 + ch_conv] = x_cur;
            s_v[i] = fast_silu_mb(conv_w[ch_conv * 4 + 1] * c0_reg + conv_w[ch_conv * 4 + 2] * c1_reg + conv_w[ch_conv * 4 + 3] * x_cur);
        } else if (tid == 384) {
            s_beta = fast_sigmoid_mb(ba_raw[h]);
            s_decay = __expf(softplus_stable_mb(ba_raw[32 + h] + ssm_dt[h]) * ssm_a[h]);
        }
        __syncthreads();

        if (bi < 3) {
            float* sn_c = snap_conv_3 + (size_t)bi * (3 * 8192);
            if ((tid < 256 && h < 16) || (tid >= 256 && tid < 384)) {
                sn_c[p2 * 8192 + ch_conv] = c0_reg;
                sn_c[p1 * 8192 + ch_conv] = c1_reg;
                sn_c[hist_pos * 8192 + ch_conv] = x_cur;
            }
        }
        c0_reg = c1_reg;
        c1_reg = x_cur;

        if (tid < 128) {
            s_q[tid] *= rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        } else if (tid < 256) {
            s_k[tid - 128] *= rsqrtf(s_w[2] + s_w[3] + 1e-6f);
        }
        __syncthreads();

        float decay = s_decay;
        float beta  = s_beta;
        float vj    = s_v[j];

        float mk = 0.0f;
        #pragma unroll 2
        for (int i = 0; i < 4; ++i) {
            int idx4 = q_col + (i << 2);
            uint4 u = M_row4[idx4];
            const half2* h2 = (const half2*)&u;
            const float2* sk2 = (const float2*)(s_k + (idx4 << 3));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 mv = __half22float2(h2[c]);
                float2 kv = sk2[c];
                mk += (mv.x * decay) * kv.x + (mv.y * decay) * kv.y;
            }
        }
        mk += __shfl_xor(mk, 1, 64);
        mk += __shfl_xor(mk, 2, 64);

        float delta = (vj - mk) * beta;
        float mq = 0.0f;
        uint4* sn_m_row4 = (bi < 3) ? (uint4*)(snap_m_3 + (size_t)bi * (32 * 128 * 128) + ((size_t)h * 128 + j) * 128) : nullptr;
        #pragma unroll 2
        for (int i = 0; i < 4; ++i) {
            int idx4 = q_col + (i << 2);
            uint4 u = M_row4[idx4];
            const half2* h2 = (const half2*)&u;
            const float2* sk2 = (const float2*)(s_k + (idx4 << 3));
            const float2* sq2 = (const float2*)(s_q + (idx4 << 3));
            half2 out_h2[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float2 mv = __half22float2(h2[c]);
                mv.x = mv.x * decay + delta * sk2[c].x;
                mv.y = mv.y * decay + delta * sk2[c].y;
                out_h2[c] = __float22half2_rn(mv);
                float2 qv = sq2[c];
                mq += mv.x * qv.x + mv.y * qv.y;
            }
            uint4 out_u = *(const uint4*)out_h2;
            M_row4[idx4] = out_u;
            if (bi < 3) sn_m_row4[idx4] = out_u;
        }
        mq += __shfl_xor(mq, 1, 64);
        mq += __shfl_xor(mq, 2, 64);

        if (q_col == 0) {
            s_oval[j] = mq * 0.0883883476f;
        }
        __syncthreads();

        if (tid < 128) {
            float o_val = s_oval[tid];
            float wsum = wave64_sum_dpp_mb(o_val * o_val);
            if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
        }
        __syncthreads();

        if (tid < 128) {
            float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
            const float* z_all = qkv_raw + 8192;
            float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_mb(z_all[h * 128 + tid]);
            int gb = bi * 128 + h * 4 + (tid >> 5);
            quantize_q8_32lanes_mb(out_v, tid & 31, out_qs_batch + gb * 8, out_ds_batch + gb);
        }
        __syncthreads();
    }
}
