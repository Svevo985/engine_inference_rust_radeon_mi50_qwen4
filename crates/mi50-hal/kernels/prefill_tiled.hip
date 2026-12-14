#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ __forceinline__ float fast_sigmoid_pt(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu_pt(float x) {
    return x * fast_sigmoid_pt(x);
}
__device__ __forceinline__ int paged_kv_pos_pt(const int* __restrict__ page_table, int logical_pos) {
    return (page_table[logical_pos >> 8] << 8) | (logical_pos & 255);
}
__device__ __forceinline__ int paged_pool_blk_pt(const int* __restrict__ page_table, int logical_blk) {
    return (page_table[logical_blk >> 6] << 6) | (logical_blk & 63);
}

__device__ __forceinline__ float wave64_sum_dpp_pt(float v) {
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

__device__ __forceinline__ float wave64_max_dpp_pt(float v) {
    float t;
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_bcast:31 row_mask:0xc bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        : "+v"(v), "=&v"(t)
    );
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
}

__device__ __forceinline__ float row8_sum_dpp_pt(float v) {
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
        : "+v"(v), "=&v"(t)
    );
    return v;
}

__device__ __forceinline__ float row16_sum_dpp_pt(float v) {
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
        : "+v"(v), "=&v"(t)
    );
    return v;
}

__device__ __forceinline__ void quantize_q8_32lanes_pt(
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

// ============================================================================
// 1. EMBED + QUANTIZE + HC BATCH KERNELS
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void embed_init_hc_batch(
    const float* __restrict__ emb_in,  // [B, 2048]
    float*       __restrict__ res_hc   // [B, 4, 2048]
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float4* src = (const float4*)(emb_in + (size_t)t * 2048);
    float4* dst = (float4*)(res_hc + (size_t)t * 8192);
    for (int i = tid; i < 512; i += 256) {
        float4 v = src[i];
        dst[0 * 512 + i] = v;
        dst[1 * 512 + i] = v;
        dst[2 * 512 + i] = v;
        dst[3 * 512 + i] = v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void quantize_f32_to_q8_batch(
    const float* __restrict__ x,       // [B, K]
    int*         __restrict__ out_qs,  // [B * n_blk * 8]
    half2*       __restrict__ out_ds,  // [B * n_blk]
    int n_blk_per_row
) {
    int t = blockIdx.x;
    int blk = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (blk >= n_blk_per_row) return;
    int sub32 = threadIdx.x & 31;
    int gb = t * n_blk_per_row + blk;
    float v = x[(size_t)gb * 32 + sub32];
    quantize_q8_32lanes_pt(v, sub32, out_qs + gb * 8, out_ds + gb);
}

extern "C" __global__ __launch_bounds__(512, 2)
void hc_rms_norm_q8_batch(
    const float* __restrict__ res_hc,   // [B, 8192]
    const float* __restrict__ w_norm,   // [8192]
    float*       __restrict__ out_xn,   // [B, 8192]
    int*         __restrict__ xn_qs,    // [B, 256 * 8]
    half2*       __restrict__ xn_ds     // [B, 256]
) {
    __shared__ float s_red[8];
    int c = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float4* xc4 = (const float4*)(res_hc + (size_t)t * 8192 + c * 2048);
    const float4* wc4 = (const float4*)(w_norm + c * 2048);
    float4* xnc4 = (float4*)(out_xn + (size_t)t * 8192 + c * 2048);

    float4 xv = xc4[tid];
    float4 wv = wc4[tid];
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float wsum = wave64_sum_dpp_pt(ss);
    if (lane_id == 0) s_red[wave_id] = wsum;
    __syncthreads();

    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
              + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    float rms_inv = rsqrtf(tot / 2048.0f + 1e-6f);

    float v0 = xv.x * rms_inv * wv.x;
    float v1 = xv.y * rms_inv * wv.y;
    float v2 = xv.z * rms_inv * wv.z;
    float v3 = xv.w * rms_inv * wv.w;
    xnc4[tid] = make_float4(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));

    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * id)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * id)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * id)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * id)));

    int w = ((int)(unsigned char)(signed char)q0)
          | (((int)(unsigned char)(signed char)q1) << 8)
          | (((int)(unsigned char)(signed char)q2) << 16)
          | (((int)(unsigned char)(signed char)q3) << 24);
    int gb = t * 256 + c * 64 + (tid >> 3);
    int sub8 = tid & 7;
    xn_qs[gb * 8 + sub8] = w;

    float sum_x = (float)(q0 + q1 + q2 + q3) * d;
    sum_x += __shfl_xor(sum_x, 4, 64);
    sum_x += __shfl_xor(sum_x, 2, 64);
    sum_x += __shfl_xor(sum_x, 1, 64);
    if (sub8 == 0) {
        xn_ds[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q4_batch(
    const uint4* __restrict__ w_up_qs,    // [2048 * 4 * 8] Q4SoA [2048, 4, 256]
    const half2* __restrict__ w_up_dm,    // [2048 * 4 * 8]
    const float* __restrict__ raw_260,    // [B, 260]
    int                       raw_stride, // 260 or 256
    float*       __restrict__ out_inject, // [B, 4] or nullptr
    const float* __restrict__ xn,         // [B, 8192]
    float*       __restrict__ out_f32,    // [B, 2048]
    int*         __restrict__ out_qs,     // [B, 64 * 8]
    half2*       __restrict__ out_ds      // [B, 64]
) {
    __shared__ int   s_x_qs[64];
    __shared__ half2 s_x_ds[8];
    __shared__ float s_terms[256];

    int t = blockIdx.y;
    int tid = threadIdx.x;
    const float* rt = raw_260 + (size_t)t * raw_stride;
    if (tid < 256) {
        if (blockIdx.x == 0 && tid < 4 && out_inject != nullptr) {
            out_inject[t * 4 + tid] = 0.25f * rt[256 + tid];
        }
        float v_raw = fast_silu_pt(0.25f * rt[tid]);
        int blk_id = tid >> 5;
        quantize_q8_32lanes_pt(v_raw, tid & 31, s_x_qs + blk_id * 8, s_x_ds + blk_id);
    }
    __syncthreads();

    int wave_id = tid >> 6;
    int lane    = tid & 63;
    int row_sub = lane >> 3;
    int ksub    = lane & 7;
    int i_base  = blockIdx.x << 6;

    float2 xf = __half22float2(s_x_ds[ksub]);
    const int* xp = s_x_qs + (ksub << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

    const float* xnt = xn + (size_t)t * 8192;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 6) + (wave_id << 3) + row_sub;
        int row = (blockIdx.x << 8) + local_row;
        size_t off = (size_t)row * 8 + ksub;
        uint4 wq = w_up_qs[off];
        float2 wf = __half22float2(w_up_dm[off]);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        x0, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, x4, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        x1, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, x5, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        x2, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, x6, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        x3, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, x7, dot, false);
        float acc = wf.x * xf.x * (float)dot + wf.y * xf.y;
        float sum = row8_sum_dpp_pt(acc);
        if (ksub == 7) {
            int i_local = local_row >> 2;
            int c = local_row & 3;
            s_terms[local_row] = xnt[c * 2048 + i_base + i_local] * fast_sigmoid_pt(sum);
        }
    }
    __syncthreads();

    if (tid < 64) {
        float m = 0.25f * (s_terms[tid * 4 + 0] + s_terms[tid * 4 + 1] + s_terms[tid * 4 + 2] + s_terms[tid * 4 + 3]);
        out_f32[(size_t)t * 2048 + i_base + tid] = m;
        int gb = t * 64 + blockIdx.x * 2 + (tid >> 5);
        quantize_q8_32lanes_pt(m, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

// Step 1 di Tiled64 HC mix: quantizza silu(0.25 * raw[0..255]) in Q8 + salva inject[0..3]
// Grid: (1, B, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void hc_prep_silu_q8_batch(
    const float* __restrict__ raw_260,    // [B, 260]
    float*       __restrict__ out_inject, // [B, 4]
    int*         __restrict__ out_silu_qs,// [B, 8 * 8]
    half2*       __restrict__ out_silu_ds // [B, 8]
) {
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const float* rt = raw_260 + (size_t)t * 260;
    if (tid < 4) out_inject[(size_t)t * 4 + tid] = 0.25f * rt[256 + tid];
    float v_raw = fast_silu_pt(0.25f * rt[tid]);
    int gb = t * 8 + (tid >> 5);
    quantize_q8_32lanes_pt(v_raw, tid & 31, out_silu_qs + gb * 8, out_silu_ds + gb);
}

// Step 2 di Tiled64 HC mix: 64-token tiled w_up[8192, 256] * silu_q8 -> mix con xn -> out_f32[B, 2048]
// Grid: (256, ceil(B/64), 1), Block: (256, 1, 1) -> 64x meno HBM reads di w_up!
extern "C" __global__ __launch_bounds__(256, 3)
void hc_up_mix_q4_tiled64(
    const uint4* __restrict__ w_up_qs,   // [2048 * 4 * 8]
    const half2* __restrict__ w_up_dm,   // [2048 * 4 * 8]
    const int*   __restrict__ silu_qs,   // [B, 8 * 8]
    const half2* __restrict__ silu_ds,   // [B, 8]
    const float* __restrict__ xn,        // [B, 8192]
    float*       __restrict__ out_f32,   // [B, 2048]
    int                       B
) {
    __shared__ uint4 s_wqs[32][4];
    __shared__ half2 s_wdm[32][4];
    __shared__ int   s_xqs[4][8][64];
    __shared__ half2 s_xds[4][64];

    int tid = threadIdx.x;
    int i_base = blockIdx.x * 8;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;

    int lr_w = tid >> 2;
    int lk_w = tid & 3;
    int lm_x = tid >> 2;
    int lk_x = tid & 3;
    int grow_load = row_base + lr_w;
    int gtok_load = tok_base + lm_x;

    int r_sub = tid >> 5; // i_loc = 0..7
    int m_sub = tid & 31;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < 8; kb0 += 4) {
        if (tid < 128) {
            size_t wo = (size_t)grow_load * 8 + (kb0 + lk_w);
            s_wqs[lr_w][lk_w] = w_up_qs[wo];
            s_wdm[lr_w][lk_w] = w_up_dm[wo];
        }
        if (gtok_load < B) {
            size_t xo = (size_t)gtok_load * 8 + (kb0 + lk_x);
            int4 v0 = ((const int4*)(silu_qs + xo * 8))[0];
            int4 v1 = ((const int4*)(silu_qs + xo * 8))[1];
            s_xqs[lk_x][0][lm_x] = v0.x; s_xqs[lk_x][1][lm_x] = v0.y;
            s_xqs[lk_x][2][lm_x] = v0.z; s_xqs[lk_x][3][lm_x] = v0.w;
            s_xqs[lk_x][4][lm_x] = v1.x; s_xqs[lk_x][5][lm_x] = v1.y;
            s_xqs[lk_x][6][lm_x] = v1.z; s_xqs[lk_x][7][lm_x] = v1.w;
            s_xds[lk_x][lm_x] = silu_ds[xo];
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_xqs[lk_x][k][lm_x] = 0;
            s_xds[lk_x][lm_x] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            int a0 = s_xqs[lk][0][m_sub], a1 = s_xqs[lk][1][m_sub], a2 = s_xqs[lk][2][m_sub], a3 = s_xqs[lk][3][m_sub];
            int a4 = s_xqs[lk][4][m_sub], a5 = s_xqs[lk][5][m_sub], a6 = s_xqs[lk][6][m_sub], a7 = s_xqs[lk][7][m_sub];
            float2 xf0 = __half22float2(s_xds[lk][m_sub]);
            int m2 = m_sub + 32;
            int b0 = s_xqs[lk][0][m2], b1 = s_xqs[lk][1][m2], b2 = s_xqs[lk][2][m2], b3 = s_xqs[lk][3][m2];
            int b4 = s_xqs[lk][4][m2], b5 = s_xqs[lk][5][m2], b6 = s_xqs[lk][6][m2], b7 = s_xqs[lk][7][m2];
            float2 xf1 = __half22float2(s_xds[lk][m2]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int lr = r_sub * 4 + c;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int wx0 = wq.x & 0x0F0F0F0Fu, wx4 = (wq.x >> 4) & 0x0F0F0F0Fu;
                int wy1 = wq.y & 0x0F0F0F0Fu, wy5 = (wq.y >> 4) & 0x0F0F0F0Fu;
                int wz2 = wq.z & 0x0F0F0F0Fu, wz6 = (wq.z >> 4) & 0x0F0F0F0Fu;
                int ww3 = wq.w & 0x0F0F0F0Fu, ww7 = (wq.w >> 4) & 0x0F0F0F0Fu;

                int d0 = 0;
                d0 = __builtin_amdgcn_sdot4(wx0, a0, d0, false);
                d0 = __builtin_amdgcn_sdot4(wx4, a4, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy1, a1, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy5, a5, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz2, a2, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz6, a6, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww3, a3, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww7, a7, d0, false);
                acc0[c] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;

                int d1 = 0;
                d1 = __builtin_amdgcn_sdot4(wx0, b0, d1, false);
                d1 = __builtin_amdgcn_sdot4(wx4, b4, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy1, b1, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy5, b5, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz2, b2, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz6, b6, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww3, b3, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww7, b7, d1, false);
                acc1[c] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            }
        }
        __syncthreads();
    }

    int gi = i_base + r_sub;
    int gtok0 = tok_base + m_sub;
    if (gtok0 < B) {
        const float* xnt = xn + (size_t)gtok0 * 8192 + gi;
        float m = 0.25f * (
            xnt[0 * 2048] * fast_sigmoid_pt(acc0[0]) +
            xnt[1 * 2048] * fast_sigmoid_pt(acc0[1]) +
            xnt[2 * 2048] * fast_sigmoid_pt(acc0[2]) +
            xnt[3 * 2048] * fast_sigmoid_pt(acc0[3])
        );
        out_f32[(size_t)gtok0 * 2048 + gi] = m;
    }
    int gtok1 = gtok0 + 32;
    if (gtok1 < B) {
        const float* xnt = xn + (size_t)gtok1 * 8192 + gi;
        float m = 0.25f * (
            xnt[0 * 2048] * fast_sigmoid_pt(acc1[0]) +
            xnt[1 * 2048] * fast_sigmoid_pt(acc1[1]) +
            xnt[2 * 2048] * fast_sigmoid_pt(acc1[2]) +
            xnt[3 * 2048] * fast_sigmoid_pt(acc1[3])
        );
        out_f32[(size_t)gtok1 * 2048 + gi] = m;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void hc_combine_batch(
    float*       __restrict__ res_hc,    // [B, 8192]
    const float* __restrict__ block_out, // [B, 2048]
    const float* __restrict__ inject     // [B, 4]
) {
    int t = blockIdx.y;
    int idx = blockIdx.x * 256 + threadIdx.x; // 0..2047
    float bo = block_out[(size_t)t * 2048 + idx];
    float* rh = res_hc + (size_t)t * 8192 + idx;
    const float* inj = inject + (size_t)t * 4;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        rh[c * 2048] += bo * (2.0f * fast_sigmoid_pt(inj[c]));
    }
}

// ============================================================================
// 2. TILED LDS GEMM KERNELS (Q4SoA & F16) — Tile 32x32, TK=8 -> 14 KB LDS!
//    Grid: (ceil(rows/32), ceil(B/32), 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void q4_soa_gemm_tiled_sdot4(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,     // [B, k_blocks * 8]
    const half2*  __restrict__ x_ds,     // [B, k_blocks]
    float*        __restrict__ y,        // [B, rows]
    int B,
    int rows,
    int k_blocks
) {
    __shared__ uint4 s_wqs[32][8];
    __shared__ half2 s_wdm[32][8];
    __shared__ int   s_xqs[32][8][8];
    __shared__ half2 s_xds[32][8];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;

    int lr_load = tid >> 3; // 0..31
    int lk_load = tid & 7;  // 0..7
    int grow_load = row_base + lr_load;
    int gtok_load = tok_base + lr_load;

    int r_sub = tid >> 5;   // 0..7 (computa righe r_sub + 0, 8, 16, 24)
    int m_sub = tid & 31;   // 0..31 (1 token per thread)

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < k_blocks; kb0 += 8) {
        int kb_idx = kb0 + lk_load;
        if (grow_load < rows && kb_idx < k_blocks) {
            size_t wo = (size_t)grow_load * k_blocks + kb_idx;
            s_wqs[lr_load][lk_load] = w_qs[wo];
            s_wdm[lr_load][lk_load] = w_dm[wo];
        } else {
            s_wqs[lr_load][lk_load] = make_uint4(0, 0, 0, 0);
            s_wdm[lr_load][lk_load] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }

        if (gtok_load < B && kb_idx < k_blocks) {
            size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
            ((int4*)s_xqs[lr_load][lk_load])[0] = ((const int4*)(x_qs + xo * 8))[0];
            ((int4*)s_xqs[lr_load][lk_load])[1] = ((const int4*)(x_qs + xo * 8))[1];
            s_xds[lr_load][lk_load] = x_ds[xo];
        } else {
            ((int4*)s_xqs[lr_load][lk_load])[0] = make_int4(0, 0, 0, 0);
            ((int4*)s_xqs[lr_load][lk_load])[1] = make_int4(0, 0, 0, 0);
            s_xds[lr_load][lk_load] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

        #pragma unroll
        for (int lk = 0; lk < 8; ++lk) {
            const int* xp = s_xqs[m_sub][lk];
            int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float2 xf = __half22float2(s_xds[m_sub][lk]);

            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        x0, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, x4, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        x1, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, x5, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        x2, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, x6, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        x3, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, x7, dot, false);
                acc[ri] += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
        }
        __syncthreads();
    }

    int gtok = tok_base + m_sub;
    if (gtok < B) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                y[(size_t)gtok * rows + grow] = acc[ri];
            }
        }
    }
}

// 32 rows x 64 tokens Q4SoA GEMM con supporto split-K (grid.z = split_k)
extern "C" __global__ __launch_bounds__(256, 3)
void q4_soa_gemm_tiled64_sdot4(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,     // [B, k_blocks * 8]
    const half2*  __restrict__ x_ds,     // [B, k_blocks]
    float*        __restrict__ y,        // [B, rows] (must be zeroed if split_k > 1)
    int B,
    int rows,
    int k_blocks,
    int split_k
) {
    __shared__ uint4 s_wqs[32][4];     // 2 KB
    __shared__ half2 s_wdm[32][4];     // 512 B
    __shared__ int   s_xqs[4][8][64];  // 8 KB (bank-conflict-free!)
    __shared__ half2 s_xds[4][64];     // 512 B

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;
    int kz = blockIdx.z;

    int k_chunk = (k_blocks + split_k - 1) / split_k;
    int k_start = kz * k_chunk;
    int k_end = k_start + k_chunk;
    if (k_end > k_blocks) k_end = k_blocks;
    if (k_start >= k_end) return;

    int lr_w = tid >> 2;
    int lk_w = tid & 3;
    int lm_x = tid >> 2;
    int lk_x = tid & 3;
    int grow_load = row_base + lr_w;
    int gtok_load = tok_base + lm_x;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = k_start; kb0 < k_end; kb0 += 4) {
        int kb_rem = k_end - kb0;
        if (kb_rem > 4) kb_rem = 4;

        if (tid < 128) {
            int kb_idx = kb0 + lk_w;
            if (grow_load < rows && lk_w < kb_rem) {
                size_t wo = (size_t)grow_load * k_blocks + kb_idx;
                s_wqs[lr_w][lk_w] = w_qs[wo];
                s_wdm[lr_w][lk_w] = w_dm[wo];
            } else {
                s_wqs[lr_w][lk_w] = make_uint4(0, 0, 0, 0);
                s_wdm[lr_w][lk_w] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        {
            int kb_idx = kb0 + lk_x;
            if (gtok_load < B && lk_x < kb_rem) {
                size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
                int4 v0 = ((const int4*)(x_qs + xo * 8))[0];
                int4 v1 = ((const int4*)(x_qs + xo * 8))[1];
                s_xqs[lk_x][0][lm_x] = v0.x; s_xqs[lk_x][1][lm_x] = v0.y;
                s_xqs[lk_x][2][lm_x] = v0.z; s_xqs[lk_x][3][lm_x] = v0.w;
                s_xqs[lk_x][4][lm_x] = v1.x; s_xqs[lk_x][5][lm_x] = v1.y;
                s_xqs[lk_x][6][lm_x] = v1.z; s_xqs[lk_x][7][lm_x] = v1.w;
                s_xds[lk_x][lm_x] = x_ds[xo];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_xqs[lk_x][i][lm_x] = 0;
                s_xds[lk_x][lm_x] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            int a0 = s_xqs[lk][0][m_sub], a1 = s_xqs[lk][1][m_sub], a2 = s_xqs[lk][2][m_sub], a3 = s_xqs[lk][3][m_sub];
            int a4 = s_xqs[lk][4][m_sub], a5 = s_xqs[lk][5][m_sub], a6 = s_xqs[lk][6][m_sub], a7 = s_xqs[lk][7][m_sub];
            float2 xf0 = __half22float2(s_xds[lk][m_sub]);
            int m2 = m_sub + 32;
            int b0 = s_xqs[lk][0][m2], b1 = s_xqs[lk][1][m2], b2 = s_xqs[lk][2][m2], b3 = s_xqs[lk][3][m2];
            int b4 = s_xqs[lk][4][m2], b5 = s_xqs[lk][5][m2], b6 = s_xqs[lk][6][m2], b7 = s_xqs[lk][7][m2];
            float2 xf1 = __half22float2(s_xds[lk][m2]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int wx0 = wq.x & 0x0F0F0F0Fu, wx4 = (wq.x >> 4) & 0x0F0F0F0Fu;
                int wy1 = wq.y & 0x0F0F0F0Fu, wy5 = (wq.y >> 4) & 0x0F0F0F0Fu;
                int wz2 = wq.z & 0x0F0F0F0Fu, wz6 = (wq.z >> 4) & 0x0F0F0F0Fu;
                int ww3 = wq.w & 0x0F0F0F0Fu, ww7 = (wq.w >> 4) & 0x0F0F0F0Fu;

                int d0 = 0;
                d0 = __builtin_amdgcn_sdot4(wx0, a0, d0, false);
                d0 = __builtin_amdgcn_sdot4(wx4, a4, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy1, a1, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy5, a5, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz2, a2, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz6, a6, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww3, a3, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww7, a7, d0, false);
                acc0[ri] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;

                int d1 = 0;
                d1 = __builtin_amdgcn_sdot4(wx0, b0, d1, false);
                d1 = __builtin_amdgcn_sdot4(wx4, b4, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy1, b1, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy5, b5, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz2, b2, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz6, b6, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww3, b3, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww7, b7, d1, false);
                acc1[ri] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            }
        }
        __syncthreads();
    }

    int gtok0 = tok_base + m_sub;
    int gtok1 = gtok0 + 32;
    if (split_k == 1) {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok0 * rows + grow] = acc0[ri];
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok1 * rows + grow] = acc1[ri];
            }
        }
    } else {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok0 * rows + grow], acc0[ri]);
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok1 * rows + grow], acc1[ri]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void q8_soa_gemm_tiled_sdot4(
    const int*    __restrict__ w_qs,     // [rows * k_blocks * 8]
    const half*   __restrict__ w_d,      // [rows * k_blocks]
    const int*    __restrict__ x_qs,     // [B * k_blocks * 8]
    const half2*  __restrict__ x_ds,     // [B * k_blocks]
    float*        __restrict__ y,        // [B * rows]
    int B,
    int rows,
    int k_blocks
) {
    __shared__ int  s_wqs[32][4][8]; // 4 KB
    __shared__ half s_wd[32][4];     // 256 B
    __shared__ int  s_xqs[32][4][8]; // 4 KB
    __shared__ half s_xd[32][4];     // 256 B

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;

    int lr_load = tid >> 2; // 0..63 -> 2 iter per 32? No: tid 0..127 -> 32 * 4 = 128 blocks!
    int r_sub = tid >> 5;
    int m_sub = tid & 31;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
        if (tid < 128) {
            int lr = tid >> 2; // 0..31
            int lk = tid & 3;  // 0..3
            int grow = row_base + lr;
            int kb_idx = kb0 + lk;
            if (grow < rows && kb_idx < k_blocks) {
                size_t wo = (size_t)grow * k_blocks + kb_idx;
                ((int4*)s_wqs[lr][lk])[0] = ((const int4*)(w_qs + wo * 8))[0];
                ((int4*)s_wqs[lr][lk])[1] = ((const int4*)(w_qs + wo * 8))[1];
                s_wd[lr][lk] = w_d[wo];
            } else {
                ((int4*)s_wqs[lr][lk])[0] = make_int4(0, 0, 0, 0);
                ((int4*)s_wqs[lr][lk])[1] = make_int4(0, 0, 0, 0);
                s_wd[lr][lk] = __float2half(0.0f);
            }
        } else {
            int t2 = tid - 128;
            int lm = t2 >> 2; // 0..31
            int lk = t2 & 3;  // 0..3
            int gtok = tok_base + lm;
            int kb_idx = kb0 + lk;
            if (gtok < B && kb_idx < k_blocks) {
                size_t xo = (size_t)gtok * k_blocks + kb_idx;
                ((int4*)s_xqs[lm][lk])[0] = ((const int4*)(x_qs + xo * 8))[0];
                ((int4*)s_xqs[lm][lk])[1] = ((const int4*)(x_qs + xo * 8))[1];
                s_xd[lm][lk] = x_ds[xo].x;
            } else {
                ((int4*)s_xqs[lm][lk])[0] = make_int4(0, 0, 0, 0);
                ((int4*)s_xqs[lm][lk])[1] = make_int4(0, 0, 0, 0);
                s_xd[lm][lk] = __float2half(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int lk = 0; lk < 4; ++lk) {
            const int* xp = s_xqs[m_sub][lk];
            int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float xd = __half2float(s_xd[m_sub][lk]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                const int* wp = s_wqs[lr][lk];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(wp[0], x0, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[1], x1, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[2], x2, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[3], x3, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[4], x4, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[5], x5, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[6], x6, dot, false);
                dot = __builtin_amdgcn_sdot4(wp[7], x7, dot, false);
                acc[ri] += __half2float(s_wd[lr][lk]) * xd * (float)dot;
            }
        }
        __syncthreads();
    }
    (void)lr_load;

    int gtok = tok_base + m_sub;
    if (gtok < B) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                y[(size_t)gtok * rows + grow] = acc[ri];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void q4_soa_gemm_tiled_sdot4_hc(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,     // [B, k_blocks * 8]
    const half2*  __restrict__ x_ds,     // [B, k_blocks]
    const float*  __restrict__ inject,   // [B, 4]
    float*        __restrict__ res_hc,   // [B, 4, 2048]
    int B,
    int rows,
    int k_blocks
) {
    __shared__ uint4 s_wqs[32][8];
    __shared__ half2 s_wdm[32][8];
    __shared__ int   s_xqs[32][8][8];
    __shared__ half2 s_xds[32][8];
    __shared__ float s_inj[32][4];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;

    if (tid < 128) {
        int lm = tid >> 2;
        int c  = tid & 3;
        int gt = tok_base + lm;
        s_inj[lm][c] = (gt < B) ? (2.0f * fast_sigmoid_pt(inject[gt * 4 + c])) : 0.0f;
    }

    int lr_load = tid >> 3;
    int lk_load = tid & 7;
    int grow_load = row_base + lr_load;
    int gtok_load = tok_base + lr_load;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < k_blocks; kb0 += 8) {
        int kb_idx = kb0 + lk_load;
        if (grow_load < rows && kb_idx < k_blocks) {
            size_t wo = (size_t)grow_load * k_blocks + kb_idx;
            s_wqs[lr_load][lk_load] = w_qs[wo];
            s_wdm[lr_load][lk_load] = w_dm[wo];
        } else {
            s_wqs[lr_load][lk_load] = make_uint4(0, 0, 0, 0);
            s_wdm[lr_load][lk_load] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }

        if (gtok_load < B && kb_idx < k_blocks) {
            size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
            ((int4*)s_xqs[lr_load][lk_load])[0] = ((const int4*)(x_qs + xo * 8))[0];
            ((int4*)s_xqs[lr_load][lk_load])[1] = ((const int4*)(x_qs + xo * 8))[1];
            s_xds[lr_load][lk_load] = x_ds[xo];
        } else {
            ((int4*)s_xqs[lr_load][lk_load])[0] = make_int4(0, 0, 0, 0);
            ((int4*)s_xqs[lr_load][lk_load])[1] = make_int4(0, 0, 0, 0);
            s_xds[lr_load][lk_load] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

        #pragma unroll
        for (int lk = 0; lk < 8; ++lk) {
            const int* xp = s_xqs[m_sub][lk];
            int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            float2 xf = __half22float2(s_xds[m_sub][lk]);

            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        x0, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, x4, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        x1, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, x5, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        x2, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, x6, dot, false);
                dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        x3, dot, false);
                dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, x7, dot, false);
                acc[ri] += wf.x * xf.x * (float)dot + wf.y * xf.y;
            }
        }
        __syncthreads();
    }

    int gtok = tok_base + m_sub;
    if (gtok < B) {
        float* rh = res_hc + (size_t)gtok * 8192;
        float i0 = s_inj[m_sub][0], i1 = s_inj[m_sub][1], i2 = s_inj[m_sub][2], i3 = s_inj[m_sub][3];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc[ri];
                rh[0 * 2048 + grow] += v * i0;
                rh[1 * 2048 + grow] += v * i1;
                rh[2 * 2048 + grow] += v * i2;
                rh[3 * 2048 + grow] += v * i3;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void q4_soa_gemm_tiled64_sdot4_hc(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,     // [B, k_blocks * 8]
    const half2*  __restrict__ x_ds,     // [B, k_blocks]
    const float*  __restrict__ inject,   // [B, 4]
    float*        __restrict__ res_hc,   // [B, 4, 2048]
    int B,
    int rows,
    int k_blocks
) {
    __shared__ uint4 s_wqs[32][4];
    __shared__ half2 s_wdm[32][4];
    __shared__ int   s_xqs[4][8][64];
    __shared__ half2 s_xds[4][64];
    __shared__ float s_inj[64][4];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;

    {
        int lm = tid >> 2;
        int c  = tid & 3;
        int gt = tok_base + lm;
        s_inj[lm][c] = (gt < B) ? (2.0f * fast_sigmoid_pt(inject[gt * 4 + c])) : 0.0f;
    }

    int lr_w = tid >> 2;
    int lk_w = tid & 3;
    int lm_x = tid >> 2;
    int lk_x = tid & 3;
    int grow_load = row_base + lr_w;
    int gtok_load = tok_base + lm_x;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < k_blocks; kb0 += 4) {
        if (tid < 128) {
            int kb_idx = kb0 + lk_w;
            if (grow_load < rows && kb_idx < k_blocks) {
                size_t wo = (size_t)grow_load * k_blocks + kb_idx;
                s_wqs[lr_w][lk_w] = w_qs[wo];
                s_wdm[lr_w][lk_w] = w_dm[wo];
            } else {
                s_wqs[lr_w][lk_w] = make_uint4(0, 0, 0, 0);
                s_wdm[lr_w][lk_w] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        {
            int kb_idx = kb0 + lk_x;
            if (gtok_load < B && kb_idx < k_blocks) {
                size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
                int4 v0 = ((const int4*)(x_qs + xo * 8))[0];
                int4 v1 = ((const int4*)(x_qs + xo * 8))[1];
                s_xqs[lk_x][0][lm_x] = v0.x; s_xqs[lk_x][1][lm_x] = v0.y;
                s_xqs[lk_x][2][lm_x] = v0.z; s_xqs[lk_x][3][lm_x] = v0.w;
                s_xqs[lk_x][4][lm_x] = v1.x; s_xqs[lk_x][5][lm_x] = v1.y;
                s_xqs[lk_x][6][lm_x] = v1.z; s_xqs[lk_x][7][lm_x] = v1.w;
                s_xds[lk_x][lm_x] = x_ds[xo];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_xqs[lk_x][i][lm_x] = 0;
                s_xds[lk_x][lm_x] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            int a0 = s_xqs[lk][0][m_sub], a1 = s_xqs[lk][1][m_sub], a2 = s_xqs[lk][2][m_sub], a3 = s_xqs[lk][3][m_sub];
            int a4 = s_xqs[lk][4][m_sub], a5 = s_xqs[lk][5][m_sub], a6 = s_xqs[lk][6][m_sub], a7 = s_xqs[lk][7][m_sub];
            float2 xf0 = __half22float2(s_xds[lk][m_sub]);
            int m2 = m_sub + 32;
            int b0 = s_xqs[lk][0][m2], b1 = s_xqs[lk][1][m2], b2 = s_xqs[lk][2][m2], b3 = s_xqs[lk][3][m2];
            int b4 = s_xqs[lk][4][m2], b5 = s_xqs[lk][5][m2], b6 = s_xqs[lk][6][m2], b7 = s_xqs[lk][7][m2];
            float2 xf1 = __half22float2(s_xds[lk][m2]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int wx0 = wq.x & 0x0F0F0F0Fu, wx4 = (wq.x >> 4) & 0x0F0F0F0Fu;
                int wy1 = wq.y & 0x0F0F0F0Fu, wy5 = (wq.y >> 4) & 0x0F0F0F0Fu;
                int wz2 = wq.z & 0x0F0F0F0Fu, wz6 = (wq.z >> 4) & 0x0F0F0F0Fu;
                int ww3 = wq.w & 0x0F0F0F0Fu, ww7 = (wq.w >> 4) & 0x0F0F0F0Fu;

                int d0 = 0;
                d0 = __builtin_amdgcn_sdot4(wx0, a0, d0, false);
                d0 = __builtin_amdgcn_sdot4(wx4, a4, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy1, a1, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy5, a5, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz2, a2, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz6, a6, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww3, a3, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww7, a7, d0, false);
                acc0[ri] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;

                int d1 = 0;
                d1 = __builtin_amdgcn_sdot4(wx0, b0, d1, false);
                d1 = __builtin_amdgcn_sdot4(wx4, b4, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy1, b1, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy5, b5, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz2, b2, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz6, b6, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww3, b3, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww7, b7, d1, false);
                acc1[ri] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            }
        }
        __syncthreads();
    }

    int gtok0 = tok_base + m_sub;
    if (gtok0 < B) {
        float* rh = res_hc + (size_t)gtok0 * 8192;
        float i0 = s_inj[m_sub][0], i1 = s_inj[m_sub][1], i2 = s_inj[m_sub][2], i3 = s_inj[m_sub][3];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc0[ri];
                rh[0 * 2048 + grow] += v * i0;
                rh[1 * 2048 + grow] += v * i1;
                rh[2 * 2048 + grow] += v * i2;
                rh[3 * 2048 + grow] += v * i3;
            }
        }
    }
    int gtok1 = gtok0 + 32;
    if (gtok1 < B) {
        float* rh = res_hc + (size_t)gtok1 * 8192;
        float i0 = s_inj[m_sub + 32][0], i1 = s_inj[m_sub + 32][1], i2 = s_inj[m_sub + 32][2], i3 = s_inj[m_sub + 32][3];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc1[ri];
                rh[0 * 2048 + grow] += v * i0;
                rh[1 * 2048 + grow] += v * i1;
                rh[2 * 2048 + grow] += v * i2;
                rh[3 * 2048 + grow] += v * i3;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemm_tiled(
    const half*  __restrict__ w_f16,     // [rows, k]
    const float* __restrict__ x,         // [B, k]
    float*       __restrict__ y,         // [B, y_stride]
    int B,
    int rows,
    int k,
    int y_stride,
    int y_col_offset
) {
    __shared__ half2  s_w[32][16]; // 32 rows * 32 halfs (16 half2)
    __shared__ float2 s_x[32][16]; // 32 toks * 32 floats (16 float2)

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;

    int lr_load = tid >> 3; // 0..31
    int lk_load = tid & 7;  // 0..7 -> loads 2 half2 (4 half) and 2 float2 (4 float)!
    int grow_load = row_base + lr_load;
    int gtok_load = tok_base + lr_load;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int k2 = k >> 1;

    for (int k0 = 0; k0 < k; k0 += 32) {
        int k_elem = k0 + lk_load * 4;
        if (grow_load < rows && k_elem < k) {
            const half2* wp = (const half2*)(w_f16 + (size_t)grow_load * k + k_elem);
            s_w[lr_load][lk_load * 2 + 0] = wp[0];
            s_w[lr_load][lk_load * 2 + 1] = wp[1];
        } else {
            s_w[lr_load][lk_load * 2 + 0] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            s_w[lr_load][lk_load * 2 + 1] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }

        if (gtok_load < B && k_elem < k) {
            const float2* xp = (const float2*)(x + (size_t)gtok_load * k + k_elem);
            s_x[lr_load][lk_load * 2 + 0] = xp[0];
            s_x[lr_load][lk_load * 2 + 1] = xp[1];
        } else {
            s_x[lr_load][lk_load * 2 + 0] = make_float2(0.0f, 0.0f);
            s_x[lr_load][lk_load * 2 + 1] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (int lk = 0; lk < 16; ++lk) {
            float2 xv = s_x[m_sub][lk];
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                float2 wv = __half22float2(s_w[r_sub + ri * 8][lk]);
                acc[ri] += wv.x * xv.x + wv.y * xv.y;
            }
        }
        __syncthreads();
    }
    (void)k2;

    int gtok = tok_base + m_sub;
    if (gtok < B) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                y[(size_t)gtok * y_stride + y_col_offset + grow] = acc[ri];
            }
        }
    }
}

// 32 rows x 64 tokens F16 GEMM con split-K (grid.z = split_k)
extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemm_tiled64_splitk(
    const half*  __restrict__ w_f16,     // [rows, k]
    const float* __restrict__ x,         // [B, k]
    float*       __restrict__ y,         // [B, y_stride] (must be zeroed if split_k > 1)
    int B,
    int rows,
    int k,
    int y_stride,
    int y_col_offset,
    int split_k
) {
    __shared__ half2 s_w[32][16]; // 2 KB
    __shared__ float s_xx[16][64]; // 4 KB (0 bank conflicts!)
    __shared__ float s_xy[16][64]; // 4 KB

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;
    int kz = blockIdx.z;

    int total_steps = (k + 31) >> 5;
    int step_chunk = (total_steps + split_k - 1) / split_k;
    int s_start = kz * step_chunk;
    int s_end = s_start + step_chunk;
    if (s_end > total_steps) s_end = total_steps;
    if (s_start >= s_end) return;

    int lr_load = tid >> 3;
    int lk_load = tid & 7;
    int grow_load = row_base + lr_load;
    int gtok0_load = tok_base + lr_load;
    int gtok1_load = gtok0_load + 32;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int st = s_start; st < s_end; ++st) {
        int k_elem = (st << 5) + lk_load * 4;
        if (grow_load < rows && k_elem < k) {
            const half2* wp = (const half2*)(w_f16 + (size_t)grow_load * k + k_elem);
            s_w[lr_load][lk_load * 2 + 0] = wp[0];
            s_w[lr_load][lk_load * 2 + 1] = wp[1];
        } else {
            s_w[lr_load][lk_load * 2 + 0] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            s_w[lr_load][lk_load * 2 + 1] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }

        if (gtok0_load < B && k_elem < k) {
            const float2* xp = (const float2*)(x + (size_t)gtok0_load * k + k_elem);
            float2 v0 = xp[0], v1 = xp[1];
            s_xx[lk_load * 2 + 0][lr_load] = v0.x; s_xy[lk_load * 2 + 0][lr_load] = v0.y;
            s_xx[lk_load * 2 + 1][lr_load] = v1.x; s_xy[lk_load * 2 + 1][lr_load] = v1.y;
        } else {
            s_xx[lk_load * 2 + 0][lr_load] = 0.0f; s_xy[lk_load * 2 + 0][lr_load] = 0.0f;
            s_xx[lk_load * 2 + 1][lr_load] = 0.0f; s_xy[lk_load * 2 + 1][lr_load] = 0.0f;
        }

        if (gtok1_load < B && k_elem < k) {
            const float2* xp = (const float2*)(x + (size_t)gtok1_load * k + k_elem);
            float2 v0 = xp[0], v1 = xp[1];
            s_xx[lk_load * 2 + 0][lr_load + 32] = v0.x; s_xy[lk_load * 2 + 0][lr_load + 32] = v0.y;
            s_xx[lk_load * 2 + 1][lr_load + 32] = v1.x; s_xy[lk_load * 2 + 1][lr_load + 32] = v1.y;
        } else {
            s_xx[lk_load * 2 + 0][lr_load + 32] = 0.0f; s_xy[lk_load * 2 + 0][lr_load + 32] = 0.0f;
            s_xx[lk_load * 2 + 1][lr_load + 32] = 0.0f; s_xy[lk_load * 2 + 1][lr_load + 32] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int lk = 0; lk < 16; ++lk) {
            float x0x = s_xx[lk][m_sub], x0y = s_xy[lk][m_sub];
            float x1x = s_xx[lk][m_sub + 32], x1y = s_xy[lk][m_sub + 32];
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                float2 wv = __half22float2(s_w[r_sub + ri * 8][lk]);
                acc0[ri] += wv.x * x0x + wv.y * x0y;
                acc1[ri] += wv.x * x1x + wv.y * x1y;
            }
        }
        __syncthreads();
    }

    int gtok0 = tok_base + m_sub;
    int gtok1 = gtok0 + 32;
    if (split_k == 1) {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok0 * y_stride + y_col_offset + grow] = acc0[ri];
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok1 * y_stride + y_col_offset + grow] = acc1[ri];
            }
        }
    } else {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok0 * y_stride + y_col_offset + grow], acc0[ri]);
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok1 * y_stride + y_col_offset + grow], acc1[ri]);
            }
        }
    }
}

// ============================================================================
// 3. PLE LAYER 1 BATCH KERNEL (sequenziale su conv_hist 1 WG per stream c=0..3)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void ple_inject_layer1_batch(
    const float* __restrict__ ple_key_f32, // [B, 8192]
    const float* __restrict__ ple_val_f32, // [B, 2048]
    const float* __restrict__ norm_key_w,  // [8192]
    const float* __restrict__ norm_qry_w,  // [8192]
    const float* __restrict__ norm_conv_w, // [8192]
    const half*  __restrict__ conv1d_w,    // [4 * 8192]
    float*       __restrict__ conv_hist,   // [9 * 8192]
    int                       start_pos,
    int                       B,
    float*       __restrict__ res_hc       // [B, 8192]
) {
    __shared__ float s_red[4];
    int c = blockIdx.x; // 0..3
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    for (int t = 0; t < B; ++t) {
        const float* kc = ple_key_f32 + (size_t)t * 8192 + c * 2048;
        float* qc = res_hc + (size_t)t * 8192 + c * 2048;
        const float* pv = ple_val_f32 + (size_t)t * 2048;

        float sk = 0.0f, sq = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float vk = kc[i], vq = qc[i];
            sk += vk * vk; sq += vq * vq;
        }
        float wk = wave64_sum_dpp_pt(sk);
        if (lane == 0) s_red[wave_id] = wk;
        __syncthreads();
        float rk = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 2048.0f + 1e-6f);

        float wq = wave64_sum_dpp_pt(sq);
        if (lane == 0) s_red[wave_id] = wq;
        __syncthreads();
        float rq = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 2048.0f + 1e-6f);

        float dot = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float kn = kc[i] * rk * norm_key_w[c * 2048 + i];
            float qn = qc[i] * rq * norm_qry_w[c * 2048 + i];
            dot += kn * qn;
        }
        float wd = wave64_sum_dpp_pt(dot);
        if (lane == 0) s_red[wave_id] = wd;
        __syncthreads();
        float sc = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.0220970869f;
        float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        float g = fast_sigmoid_pt(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));

        float sg = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float gv = pv[i] * g;
            sg += gv * gv;
        }
        float wg = wave64_sum_dpp_pt(sg);
        if (lane == 0) s_red[wave_id] = wg;
        __syncthreads();
        float rconv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 2048.0f + 1e-6f);

        int hist_pos = (start_pos + t) % 9;
        int h_m9 = (hist_pos + 0) % 9;
        int h_m6 = (hist_pos + 3) % 9;
        int h_m3 = (hist_pos + 6) % 9;
        for (int i = tid; i < 2048; i += 256) {
            int u = c * 2048 + i;
            float gv = pv[i] * g;
            float x_cur = gv * rconv * norm_conv_w[u];
            float x9 = conv_hist[h_m9 * 8192 + u];
            float x6 = conv_hist[h_m6 * 8192 + u];
            float x3 = conv_hist[h_m3 * 8192 + u];
            conv_hist[h_m9 * 8192 + u] = x_cur;
            const half* wp = conv1d_w + u * 4;
            float cv = fast_silu_pt(
                __half2float(wp[0]) * x9 +
                __half2float(wp[1]) * x6 +
                __half2float(wp[2]) * x3 +
                __half2float(wp[3]) * x_cur
            );
            qc[i] += gv + cv;
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. SSM (GDN) BATCH KERNELS (Conv1D + State Step 64x reuse di state_m in VGPR!)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gdn_conv_l2_norm_batch(
    const float* __restrict__ qkv_batch,  // [B, 12288]
    const float* __restrict__ ba_batch,   // [B, 64]
    const float* __restrict__ conv1d_w,   // [8192, 4]
    const float* __restrict__ dt_bias,    // [32]
    const float* __restrict__ ssm_a,      // [32]
    float*       __restrict__ conv_hist,  // [3, 8192]
    int                       start_pos,
    int                       B,
    float*       __restrict__ q_batch,    // [B, 16 * 128]
    float*       __restrict__ k_batch,    // [B, 16 * 128]
    float*       __restrict__ v_batch,    // [B, 32 * 128]
    float*       __restrict__ beta_batch, // [B, 32]
    float*       __restrict__ gate_batch  // [B, 32]
) {
    __shared__ float s_w[2];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int ch = b * 128 + tid;

    int hp0 = start_pos % 3;
    float h0 = conv_hist[((hp0 + 1) % 3) * 8192 + ch];
    float h1 = conv_hist[((hp0 + 2) % 3) * 8192 + ch];
    float w0 = conv1d_w[ch * 4 + 0];
    float w1 = conv1d_w[ch * 4 + 1];
    float w2 = conv1d_w[ch * 4 + 2];
    float w3 = conv1d_w[ch * 4 + 3];

    for (int t = 0; t < B; ++t) {
        float x = qkv_batch[(size_t)t * 12288 + ch];
        float y = fast_silu_pt(w0 * 0.0f + w1 * h0 + w2 * h1 + w3 * x);
        h0 = h1;
        h1 = x;

        if (b < 32) {
            float ss = wave64_sum_dpp_pt(y * y);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            __syncthreads();
            float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
            if (b < 16) q_batch[(size_t)t * 2048 + b * 128 + tid] = y * inv;
            else k_batch[(size_t)t * 2048 + (b - 16) * 128 + tid] = y * inv;
        } else {
            v_batch[(size_t)t * 4096 + (b - 32) * 128 + tid] = y;
        }
    }

    int end_hp = (start_pos + B - 1) % 3;
    conv_hist[((end_hp + 2) % 3) * 8192 + ch] = h0;
    conv_hist[end_hp * 8192 + ch] = h1;

    if (b == 0 && tid < 32) {
        for (int t = 0; t < B; ++t) {
            float b_raw = ba_batch[(size_t)t * 64 + tid];
            float a_raw = ba_batch[(size_t)t * 64 + 32 + tid];
            beta_batch[(size_t)t * 32 + tid] = fast_sigmoid_pt(b_raw);
            float sp = log1pf(__expf(a_raw + dt_bias[tid]));
            gate_batch[(size_t)t * 32 + tid] = ssm_a[tid] * sp;
        }
    }
}

// T10: Parallel GDN Conv1D + L2 Norm across all B tokens (Grid: (64, B, 1), Block: (128, 1, 1))
extern "C" __global__ __launch_bounds__(128, 8)
void gdn_conv_l2_norm_batch_v2(
    const float* __restrict__ qkv_batch,  // [B, 12288]
    const float* __restrict__ conv1d_w,   // [8192, 4]
    const float* __restrict__ conv_hist,  // [3, 8192]
    int                       start_pos,
    int                       B,
    float*       __restrict__ q_batch,    // [B, 16 * 128]
    float*       __restrict__ k_batch,    // [B, 16 * 128]
    float*       __restrict__ v_batch     // [B, 32 * 128]
) {
    __shared__ float s_w[2];
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int ch = b * 128 + tid;

    int hp0 = start_pos % 3;
    float h0 = (t >= 2) ? qkv_batch[(size_t)(t - 2) * 12288 + ch] :
               (t == 1) ? conv_hist[((hp0 + 2) % 3) * 8192 + ch] :
                          conv_hist[((hp0 + 1) % 3) * 8192 + ch];
    float h1 = (t >= 1) ? qkv_batch[(size_t)(t - 1) * 12288 + ch] :
                          conv_hist[((hp0 + 2) % 3) * 8192 + ch];
    float x  = qkv_batch[(size_t)t * 12288 + ch];

    float w1 = conv1d_w[ch * 4 + 1];
    float w2 = conv1d_w[ch * 4 + 2];
    float w3 = conv1d_w[ch * 4 + 3];
    float y = fast_silu_pt(w1 * h0 + w2 * h1 + w3 * x);

    if (b < 32) {
        float ss = wave64_sum_dpp_pt(y * y);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        __syncthreads();
        float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        if (b < 16) q_batch[(size_t)t * 2048 + b * 128 + tid] = y * inv;
        else k_batch[(size_t)t * 2048 + (b - 16) * 128 + tid] = y * inv;
    } else {
        v_batch[(size_t)t * 4096 + (b - 32) * 128 + tid] = y;
    }
}

// T10: Save trailing conv_hist + parallel beta/gate computation (Grid: (64 + (B+1)/2, 1, 1) -> or two tiny kernels)
extern "C" __global__ __launch_bounds__(128, 8)
void gdn_conv_hist_beta_gate_batch(
    const float* __restrict__ qkv_batch,
    const float* __restrict__ ba_batch,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float*       __restrict__ conv_hist,
    int                       start_pos,
    int                       B,
    float*       __restrict__ beta_batch,
    float*       __restrict__ gate_batch
) {
    int bx = blockIdx.x;
    int tid = threadIdx.x;
    if (bx < 64) {
        int ch = bx * 128 + tid;
        int hp0 = start_pos % 3;
        int end_hp = (start_pos + B - 1) % 3;
        float h0 = (B >= 2) ? qkv_batch[(size_t)(B - 2) * 12288 + ch] : conv_hist[((hp0 + 2) % 3) * 8192 + ch];
        float h1 = qkv_batch[(size_t)(B - 1) * 12288 + ch];
        conv_hist[((end_hp + 2) % 3) * 8192 + ch] = h0;
        conv_hist[end_hp * 8192 + ch] = h1;
    } else {
        int tb = bx - 64;
        int t = tb * 4 + (tid >> 5);
        int h = tid & 31;
        if (t < B) {
            float b_raw = ba_batch[(size_t)t * 64 + h];
            float a_raw = ba_batch[(size_t)t * 64 + 32 + h];
            beta_batch[(size_t)t * 32 + h] = fast_sigmoid_pt(b_raw);
            float sp = log1pf(__expf(a_raw + dt_bias[h]));
            gate_batch[(size_t)t * 32 + h] = ssm_a[h] * sp;
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void gdn_state_step_q8_batch(
    const float* __restrict__ q_batch,    // [B, 16 * 128]
    const float* __restrict__ k_batch,    // [B, 16 * 128]
    const float* __restrict__ v_batch,    // [B, 32 * 128]
    const float* __restrict__ qkv_batch,  // [B, 12288] (z sta a offset +8192)
    const float* __restrict__ beta_batch, // [B, 32]
    const float* __restrict__ gate_batch, // [B, 32]
    const float* __restrict__ ssm_norm,   // [128]
    half*        __restrict__ state_m,    // [32, 128, 128]
    int                       B,
    int*         __restrict__ out_qs,     // [B, 128 * 8]
    half2*       __restrict__ out_ds      // [B, 128]
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[2];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j = tid >> 2;
    int q_col = tid & 3;
    int hk = h & 15;
    int col_base = q_col * 16;

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    half2 m_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) m_reg[i] = M_row2[i];

    const float2* sk2 = (const float2*)s_k + col_base;
    const float2* sq2 = (const float2*)s_q + col_base;

    for (int t = 0; t < B; ++t) {
        if (tid < 128) {
            s_k[tid] = k_batch[(size_t)t * 2048 + hk * 128 + tid];
            s_q[tid] = q_batch[(size_t)t * 2048 + hk * 128 + tid];
        }
        __syncthreads();

        float decay = __expf(gate_batch[(size_t)t * 32 + h]);
        float beta  = beta_batch[(size_t)t * 32 + h];
        float vj    = v_batch[(size_t)t * 4096 + h * 128 + j];

        float mk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float2 mv = __half22float2(m_reg[i]);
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
            m_reg[i] = __float22half2_rn(mv);
            mq += mv.x * qv.x + mv.y * qv.y;
        }
        mq += __shfl_xor(mq, 1, 64);
        mq += __shfl_xor(mq, 2, 64);

        if (q_col == 0) s_oval[j] = mq * 0.0883883476f;
        __syncthreads();

        if (tid < 128) {
            float o_val = s_oval[tid];
            float wsum = wave64_sum_dpp_pt(o_val * o_val);
            if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
        }
        __syncthreads();

        if (tid < 128) {
            float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
            float zj = qkv_batch[(size_t)t * 12288 + 8192 + h * 128 + tid];
            float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid_pt(zj);
            int gb = t * 128 + h * 4 + (tid >> 5);
            quantize_q8_32lanes_pt(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) M_row2[i] = m_reg[i];
}

// Split 128-WG GDN state update (Grid: (32, 4, 1), Block: (256, 1, 1) -> 8 threads/row, all 60 CUs saturated!)
extern "C" __global__ __launch_bounds__(256, 4)
// PATCH P5.3: GDN State Prefill con sub-chunking 16 step temporali in LDS (16x meno __syncthreads() e load v_batch coalescente)
extern "C" __global__ __launch_bounds__(256, 2)
void gdn_state_update_batch(
    const float* __restrict__ q_batch,    // [B, 16 * 128]
    const float* __restrict__ k_batch,    // [B, 16 * 128]
    const float* __restrict__ v_batch,    // [B, 32 * 128]
    const float* __restrict__ beta_batch, // [B, 32]
    const float* __restrict__ gate_batch, // [B, 32]
    half*        __restrict__ state_m,    // [32, 128, 128]
    int                       B,
    float*       __restrict__ oval_qkv    // [B, 12288] (scrive offset 0..4096 = h*128+j)
) {
    __shared__ float s_k[16][128];  //  8 KB
    __shared__ float s_q[16][128];  //  8 KB
    __shared__ float s_v[16][32];   //  2 KB
    __shared__ float s_dec[16];
    __shared__ float s_bet[16];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j_base = blockIdx.y << 5;
    int j = j_base + (tid >> 3); // 32 rows/WG * 4 WGs = 128 rows
    int q_col = tid & 7;         // 8 threads/row
    int hk = h & 15;
    int col_base = q_col * 8;    // 8 half2 = 16 floats/thread

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    half2 m_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) m_reg[i] = M_row2[i];

    for (int t0 = 0; t0 < B; t0 += 16) {
        int rem = B - t0;
        if (rem > 16) rem = 16;

        // Caricamento cooperativo di <=16 step temporali di k, q, v, decay, beta (1 sola barriera ogni 16 step)
        for (int idx = tid; idx < rem * 128; idx += 256) {
            int tt = idx >> 7;
            int d  = idx & 127;
            size_t t = (size_t)(t0 + tt);
            s_k[tt][d] = k_batch[t * 2048 + hk * 128 + d];
            s_q[tt][d] = q_batch[t * 2048 + hk * 128 + d];
        }
        for (int idx = tid; idx < rem * 32; idx += 256) {
            int tt = idx >> 5;
            int r  = idx & 31;
            s_v[tt][r] = v_batch[(size_t)(t0 + tt) * 4096 + h * 128 + j_base + r];
        }
        if (tid < rem) {
            size_t t = (size_t)(t0 + tid);
            s_dec[tid] = __expf(gate_batch[t * 32 + h]);
            s_bet[tid] = beta_batch[t * 32 + h];
        }
        __syncthreads();

        for (int tt = 0; tt < rem; ++tt) {
            const float2* sk2 = (const float2*)s_k[tt] + col_base;
            const float2* sq2 = (const float2*)s_q[tt] + col_base;
            float decay = s_dec[tt];
            float beta  = s_bet[tt];
            float vj    = s_v[tt][tid >> 3];

            float mk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 mv = __half22float2(m_reg[i]);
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
                m_reg[i] = __float22half2_rn(mv);
                mq += mv.x * qv.x + mv.y * qv.y;
            }
            mq += __shfl_xor(mq, 1, 64);
            mq += __shfl_xor(mq, 2, 64);
            mq += __shfl_xor(mq, 4, 64);

            if (q_col == 0) oval_qkv[(size_t)(t0 + tt) * 12288 + h * 128 + j] = mq * 0.0883883476f;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) M_row2[i] = m_reg[i];
}

// T10: GDN State Update 8 row-blocks x 32 heads = 256 WGs (m_reg[4], 16 rows/WG, 3 WGs/CU)
extern "C" __global__ __launch_bounds__(256, 3)
void gdn_state_update_batch_v2(
    const float* __restrict__ q_batch,    // [B, 16 * 128]
    const float* __restrict__ k_batch,    // [B, 16 * 128]
    const float* __restrict__ v_batch,    // [B, 32 * 128]
    const float* __restrict__ beta_batch, // [B, 32]
    const float* __restrict__ gate_batch, // [B, 32]
    half*        __restrict__ state_m,    // [32, 128, 128]
    int                       B,
    float*       __restrict__ oval_qkv    // [B, 12288]
) {
    __shared__ float s_k[16][128];  //  8 KB
    __shared__ float s_q[16][128];  //  8 KB
    __shared__ float s_v[16][16];   //  1 KB
    __shared__ float s_dec[16];
    __shared__ float s_bet[16];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j_base = blockIdx.y << 4;
    int j = j_base + (tid >> 4); // 16 rows/WG * 8 WGs = 128 rows
    int q_col = tid & 15;        // 16 threads/row
    int hk = h & 15;
    int col_base = q_col * 4;    // 4 half2 = 8 floats/thread

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    float2 m_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) m_reg[i] = __half22float2(M_row2[i]);

    for (int t0 = 0; t0 < B; t0 += 16) {
        int rem = B - t0;
        if (rem > 16) rem = 16;

        for (int idx = tid; idx < rem * 128; idx += 256) {
            int tt = idx >> 7;
            int d  = idx & 127;
            size_t t = (size_t)(t0 + tt);
            s_k[tt][d] = k_batch[t * 2048 + hk * 128 + d];
            s_q[tt][d] = q_batch[t * 2048 + hk * 128 + d];
        }
        if (tid < rem * 16) {
            int tt = tid >> 4;
            int r  = tid & 15;
            s_v[tt][r] = v_batch[(size_t)(t0 + tt) * 4096 + h * 128 + j_base + r];
        }
        if (tid < rem) {
            size_t t = (size_t)(t0 + tid);
            s_dec[tid] = __expf(gate_batch[t * 32 + h]);
            s_bet[tid] = beta_batch[t * 32 + h];
        }
        __syncthreads();

        for (int tt = 0; tt < rem; ++tt) {
            const float2* sk2 = (const float2*)s_k[tt] + col_base;
            const float2* sq2 = (const float2*)s_q[tt] + col_base;
            float decay = s_dec[tt];
            float beta  = s_bet[tt];
            float vj    = s_v[tt][tid >> 4];

            float mk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                m_reg[i].x *= decay;
                m_reg[i].y *= decay;
                float2 kv = sk2[i];
                mk += m_reg[i].x * kv.x + m_reg[i].y * kv.y;
            }
            mk += __shfl_xor(mk, 1, 64);
            mk += __shfl_xor(mk, 2, 64);
            mk += __shfl_xor(mk, 4, 64);
            mk += __shfl_xor(mk, 8, 64);

            float delta = (vj - mk) * beta;
            float mq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 kv = sk2[i];
                float2 qv = sq2[i];
                m_reg[i].x += delta * kv.x;
                m_reg[i].y += delta * kv.y;
                mq += m_reg[i].x * qv.x + m_reg[i].y * qv.y;
            }
            mq += __shfl_xor(mq, 1, 64);
            mq += __shfl_xor(mq, 2, 64);
            mq += __shfl_xor(mq, 4, 64);
            mq += __shfl_xor(mq, 8, 64);

            if (q_col == 0) oval_qkv[(size_t)(t0 + tt) * 12288 + h * 128 + j] = mq * 0.0883883476f;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) M_row2[i] = __float22half2_rn(m_reg[i]);
}

// Grid: (32, B, 1), Block: (128, 1, 1) -> 1-pass RMSNorm + sigmoid gate + Q8
extern "C" __global__ __launch_bounds__(128, 8)
void gdn_out_norm_q8_batch(
    const float* __restrict__ oval_z_qkv, // [B, 12288] (0..4096 oval, 8192..12288 z)
    const float* __restrict__ ssm_norm,   // [128]
    int*         __restrict__ out_qs,     // [B, 128 * 8]
    half2*       __restrict__ out_ds      // [B, 128]
) {
    __shared__ float s_w[2];
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..127

    const float* base = oval_z_qkv + (size_t)t * 12288 + h * 128;
    float o_val = base[tid];
    float wsum = wave64_sum_dpp_pt(o_val * o_val);
    if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    __syncthreads();

    float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
    float zj = base[8192 + tid];
    float out_v = (o_val * rms_inv * ssm_norm[tid]) * fast_sigmoid_pt(zj);
    int gb = t * 128 + h * 4 + (tid >> 5);
    quantize_q8_32lanes_pt(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

// ============================================================================
// 5. QSA BATCH KERNELS (QKV+RoPE, Indexer Batch, Attention Batch)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_qkv_rope_store_batch(
    const float* __restrict__ qkv_batch, // [B, 9216] (0..8192 Q+Gate, 8192..8704 K, 8704..9216 V)
    const float* __restrict__ q_norm_w,  // [256]
    const float* __restrict__ k_norm_w,  // [256]
    int                       start_pos,
    float*       __restrict__ q_batch,   // [B, 16 * 256]
    float*       __restrict__ gate_batch,// [B, 16 * 256]
    half*        __restrict__ k_cache,   // [max_ctx, 2, 256]
    half*        __restrict__ v_cache    // [max_ctx, 2, 256]
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int b = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    const float* row_qkv = qkv_batch + (size_t)t * 9216;
    const float* src = (b < 16) ? (row_qkv + b * 512) : (row_qkv + 8192 + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;

    float x = src[tid];
    float wsum = wave64_sum_dpp_pt(x * x);
    if (lane == 0) s_red[wave_id] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 256.0f + 1e-6f);
    s_vec[tid] = x * rms * nw[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        float theta = (float)pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (b < 16) {
        q_batch[(size_t)t * 4096 + b * 256 + tid] = out_v;
        gate_batch[(size_t)t * 4096 + b * 256 + tid] = row_qkv[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        size_t coff = ((size_t)pos * 2 + kv) * 256 + tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(row_qkv[8704 + kv * 256 + tid]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_q_prep_batch(
    const float* __restrict__ q_idx_batch, // [B, 4 * 128]
    const float* __restrict__ q_norm_w,    // [128]
    int                       start_pos,
    int*         __restrict__ out_q_qs,    // [B, 16 * 8]
    half2*       __restrict__ out_q_ds     // [B, 16]
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int b = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..B-1
    int tid = threadIdx.x;
    int pos = start_pos + t;

    float x = q_idx_batch[(size_t)t * 512 + b * 128 + tid];
    float wsum = wave64_sum_dpp_pt(x * x);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = x * rms * q_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        float theta = (float)pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    int gb = t * 16 + b * 4 + (tid >> 5);
    quantize_q8_32lanes_pt(out_v, tid & 31, out_q_qs + gb * 8, out_q_ds + gb);
}

extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_k_pool_batch(
    const float* __restrict__ k_raw_batch, // [B, 128]
    const float* __restrict__ k_norm_w,    // [128]
    int                       start_pos,
    int                       B,
    float*       __restrict__ k_raw_ring,  // [4 * 128]
    int*         __restrict__ pool_qs,     // [max_blocks * 4 * 8]
    half*        __restrict__ pool_d       // [max_blocks * 4]
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int tid = threadIdx.x;

    for (int t = 0; t < B; ++t) {
        int pos = start_pos + t;
        int slot = pos & 3;
        float kv = k_raw_batch[(size_t)t * 128 + tid];
        k_raw_ring[slot * 128 + tid] = kv;
        __syncthreads();
        if (slot != 3) continue;

        float mean_k = 0.25f * (
            k_raw_ring[0 * 128 + tid] +
            k_raw_ring[1 * 128 + tid] +
            k_raw_ring[2 * 128 + tid] +
            kv
        );
        float wsum = wave64_sum_dpp_pt(mean_k * mean_k);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = mean_k * rms * k_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            int pool_pos = pos & ~3;
            float theta = (float)pool_pos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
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

        int blk_idx = pos >> 2;
        int gb = blk_idx * 4 + (tid >> 5);
        if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
        if (sub32 == 0) pool_d[gb] = __float2half(d);
    }
}

// Batch Scoring: legge pool_qs[b] UNA SOLA VOLTA per fino a 16 token del chunk (16x reuse!)
// Grid: (120, ceil(B/16), 1), Block: (256, 1, 1) -> out_scores[B, score_stride]
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_score_blocks_batch(
    const int*   __restrict__ q_qs,        // [B, 16 * 8]
    const half2* __restrict__ q_ds,        // [B, 16]
    const int*   __restrict__ pool_qs,     // [total_pages * 64 * 4 * 8]
    const half*  __restrict__ pool_d,      // [total_pages * 64 * 4]
    int                       start_pos,
    int                       B,
    int                       score_stride,
    float*       __restrict__ out_scores,  // [B, score_stride]
    const int*   __restrict__ page_table
) {
    int t_base = blockIdx.y * 16;
    int t_cnt = B - t_base;
    if (t_cnt > 16) t_cnt = 16;
    int max_pos = start_pos + t_base + t_cnt - 1;
    if (max_pos < 2048) return;
    int n_pool_max = (max_pos + 1) >> 2;

    __shared__ int   s_qqs[16][16 * 8]; // 8192 B
    __shared__ half2 s_qds[16][16];     // 512 B

    int tid = threadIdx.x;
    for (int i = tid; i < t_cnt * 128; i += 256) {
        int lt = i >> 7;
        int li = i & 127;
        s_qqs[lt][li] = q_qs[(size_t)(t_base + lt) * 128 + li];
    }
    for (int i = tid; i < t_cnt * 16; i += 256) {
        int lt = i >> 4;
        int li = i & 15;
        s_qds[lt][li] = q_ds[(size_t)(t_base + lt) * 16 + li];
    }
    __syncthreads();

    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk_in_wave = lane >> 2;
    int k4 = lane & 3;

    int g_wave = blockIdx.x * 4 + wave_id;
    int stride = 120 * 4 * 16;

    for (int b = g_wave * 16 + blk_in_wave; b < n_pool_max; b += stride) {
        size_t gb = (size_t)paged_pool_blk_pt(page_table, b) * 4 + k4;
        int4 k0 = ((const int4*)pool_qs)[gb * 2];
        int4 k1 = ((const int4*)pool_qs)[gb * 2 + 1];
        float kd = __half2float(pool_d[gb]);

        for (int lt = 0; lt < t_cnt; ++lt) {
            int pos = start_pos + t_base + lt;
            if (pos < 2048 || b >= ((pos + 1) >> 2)) continue;
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                int qb = h * 4 + k4;
                const int* qp = s_qqs[lt] + qb * 8;
                float qd = __half2float(s_qds[lt][qb].x);
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(k0.x, qp[0], dot, false);
                dot = __builtin_amdgcn_sdot4(k0.y, qp[1], dot, false);
                dot = __builtin_amdgcn_sdot4(k0.z, qp[2], dot, false);
                dot = __builtin_amdgcn_sdot4(k0.w, qp[3], dot, false);
                dot = __builtin_amdgcn_sdot4(k1.x, qp[4], dot, false);
                dot = __builtin_amdgcn_sdot4(k1.y, qp[5], dot, false);
                dot = __builtin_amdgcn_sdot4(k1.z, qp[6], dot, false);
                dot = __builtin_amdgcn_sdot4(k1.w, qp[7], dot, false);
                float hs = qd * kd * (float)dot;
                hs += __shfl_xor(hs, 1, 64);
                hs += __shfl_xor(hs, 2, 64);
                if (k4 == 0) total += fmaxf(0.0f, hs);
            }
            if (k4 == 0) out_scores[(size_t)(t_base + lt) * score_stride + b] = total * 0.0883883476f;
        }
    }
}

// Batch Selection: tutti i B token girano IN PARALLELO su grid(B, 1, 1) -> 60 CU attive!
extern "C" __global__ __launch_bounds__(1024, 1)
void qsa_indexer_select_top2048_batch(
    const float* __restrict__ scores_batch, // [B, score_stride]
    int                       start_pos,
    int                       score_stride,
    int*         __restrict__ out_sel_idxs  // [B, 2048]
) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int tid = threadIdx.x;
    int* sel = out_sel_idxs + (size_t)t * 2048;

    if (pos < 2048) {
        for (int i = tid; i <= pos; i += 1024) sel[i] = i;
        return;
    }

    const float* scores = scores_batch + (size_t)t * score_stride;
    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;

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

        for (int b = tid; b < n_pool; b += 1024) {
            float sc = fmaxf(0.0f, scores[b]);
            unsigned int u = __float_as_uint(sc);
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
    }
    __syncthreads();

    for (int b = tid; b < n_pool; b += 1024) {
        float sc = fmaxf(0.0f, scores[b]);
        unsigned int u = __float_as_uint(sc);
        bool take = (u > prefix);
        if (u == prefix) {
            if (atomicAdd(&s_tie_cnt, 1) < rem) take = true;
        }
        if (take) {
            int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < n_top) {
                int base = b * 4;
                sel[slot * 4 + 0] = base + 0;
                sel[slot * 4 + 1] = base + 1;
                sel[slot * 4 + 2] = base + 2;
                sel[slot * 4 + 3] = base + 3;
            }
        }
    }
    if (tid < tail_len) {
        sel[n_top * 4 + tid] = n_pool * 4 + tid;
    }
}

// T10: Indexer select block bitmask per 4-token GQA-8 sparse flash prefill (pos < 32768)
extern "C" __global__ __launch_bounds__(1024, 1)
void qsa_indexer_select_top2048_mask_batch(
    const float*  __restrict__ scores_batch, // [B, score_stride]
    int                        start_pos,
    int                        score_stride,
    int                        mask_stride,
    unsigned int* __restrict__ sel_mask      // [ceil(B/32), mask_stride]
) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int tid = threadIdx.x;
    int word_row = t >> 5;
    unsigned int bit = 1u << (t & 31);

    if (pos < 2048) {
        int nb = (pos + 4) >> 2;
        for (int b = tid; b < nb; b += 1024) {
            atomicOr(&sel_mask[(size_t)word_row * mask_stride + b], bit);
        }
        return;
    }

    const float* scores = scores_batch + (size_t)t * score_stride;
    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;

    __shared__ int s_hist[4][256];
    __shared__ int s_bin[256];
    __shared__ int s_chosen;
    __shared__ int s_rem;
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

        for (int b = tid; b < n_pool; b += 1024) {
            float sc = fmaxf(0.0f, scores[b]);
            unsigned int u = __float_as_uint(sc);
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

    if (tid == 0) s_tie_cnt = 0;
    __syncthreads();

    for (int b = tid; b < n_pool; b += 1024) {
        float sc = fmaxf(0.0f, scores[b]);
        unsigned int u = __float_as_uint(sc);
        bool take = (u > prefix);
        if (u == prefix) {
            if (atomicAdd(&s_tie_cnt, 1) < rem) take = true;
        }
        if (take) {
            atomicOr(&sel_mask[(size_t)word_row * mask_stride + b], bit);
        }
    }
    if (tid == 0 && tail_len > 0) {
        atomicOr(&sel_mask[(size_t)word_row * mask_stride + n_pool], bit);
    }
}

// Shared 8-head GQA KV-shared FlashAttention prefill (Grid: (2, 8, B), Block: (512, 1, 1))
// 16-key cooperative LDS load + 4-key online softmax batching!
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_split_batch(
    const float* __restrict__ q_batch,   // [B, 16 * 256]
    const half*  __restrict__ k_cache,   // [max_ctx, 2, 256]
    const half*  __restrict__ v_cache,   // [max_ctx, 2, 256]
    const int*   __restrict__ sel_batch, // [B, 2048]
    int                       start_pos,
    float*       __restrict__ part_m,    // [B, 16, 8]
    float*       __restrict__ part_l,    // [B, 16, 8]
    float*       __restrict__ part_acc   // [B, 16, 8, 256]
) {
    __shared__ int  s_p[16];
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..7
    int t  = blockIdx.z; // 0..B-1
    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos = start_pos + t;
    int n_sel = (pos < 2048) ? (pos + 1) : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));

    const float* qh = q_batch + (size_t)t * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    const int* sel_idxs = sel_batch + (size_t)t * 2048;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;
        if (tid < cnt) s_p[tid] = sel_idxs[i + tid];
        __syncthreads();

        for (int idx = tid; idx < cnt * 128; idx += 512) {
            int u = idx >> 7;
            int dh = (idx & 127) << 1;
            int p = s_p[u];
            *(uint*)(&s_k[u][dh]) = *(const uint*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh);
            *(uint*)(&s_v[u][dh]) = *(const uint*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh);
        }
        __syncthreads();

        int u = 0;
        for (; u + 3 < cnt; u += 4) {
            float sc[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u + k][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u + k][d0 + 2]));
                float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
                sc[k] = wave64_sum_dpp_pt(qk) * kq_scale;
            }
            float m4 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m4);
            float alpha = __expf(m_max - m_new);
            float p0 = __expf(sc[0] - m_new);
            float p1 = __expf(sc[1] - m_new);
            float p2 = __expf(sc[2] - m_new);
            float p3 = __expf(sc[3] - m_new);
            l_sum = l_sum * alpha + (p0 + p1 + p2 + p3);
            float2 v0a = __half22float2(*(const half2*)(&s_v[u + 0][d0]));
            float2 v0b = __half22float2(*(const half2*)(&s_v[u + 0][d0 + 2]));
            float2 v1a = __half22float2(*(const half2*)(&s_v[u + 1][d0]));
            float2 v1b = __half22float2(*(const half2*)(&s_v[u + 1][d0 + 2]));
            float2 v2a = __half22float2(*(const half2*)(&s_v[u + 2][d0]));
            float2 v2b = __half22float2(*(const half2*)(&s_v[u + 2][d0 + 2]));
            float2 v3a = __half22float2(*(const half2*)(&s_v[u + 3][d0]));
            float2 v3b = __half22float2(*(const half2*)(&s_v[u + 3][d0 + 2]));
            a0 = a0 * alpha + (p0 * v0a.x + p1 * v1a.x + p2 * v2a.x + p3 * v3a.x);
            a1 = a1 * alpha + (p0 * v0a.y + p1 * v1a.y + p2 * v2a.y + p3 * v3a.y);
            a2 = a2 * alpha + (p0 * v0b.x + p1 * v1b.x + p2 * v2b.x + p3 * v3b.x);
            a3 = a3 * alpha + (p0 * v0b.y + p1 * v1b.y + p2 * v2b.y + p3 * v3b.y);
            m_max = m_new;
        }
        for (; u < cnt; ++u) {
            float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_pt(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
        __syncthreads();
    }

    size_t out_i = ((size_t)t * 16 + h) * 8 + s;
    part_m[out_i] = m_max;
    part_l[out_i] = l_sum;
    float* pa = part_acc + out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_prefill_reduce_q8_batch(
    const float* __restrict__ part_m,     // [B, 16, 8]
    const float* __restrict__ part_l,     // [B, 16, 8]
    const float* __restrict__ part_acc,   // [B, 16, 8, 256]
    const float* __restrict__ gate_batch, // [B, 16 * 256]
    int*         __restrict__ out_qs,     // [B, 128 * 8]
    half2*       __restrict__ out_ds      // [B, 128]
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    size_t base_hs = ((size_t)t * 16 + h) * 8;
    float m_g = -1e30f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) m_g = fmaxf(m_g, part_m[base_hs + s]);
    float l_g = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        float m_s = part_m[base_hs + s];
        float alpha = __expf(m_s - m_g);
        l_g += part_l[base_hs + s] * alpha;
        acc += part_acc[(base_hs + s) * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float out_v = o * fast_sigmoid_pt(gate_batch[(size_t)t * 4096 + h * 256 + tid]);
    int gb = t * 128 + h * 8 + (tid >> 5);
    quantize_q8_32lanes_pt(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

// T10: Reduce 4-split QSA output + sigmoid gate + Q8 quant
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_prefill_reduce4_q8_batch(
    const float* __restrict__ part_m,     // [B, 16, 8]
    const float* __restrict__ part_l,     // [B, 16, 8]
    const float* __restrict__ part_acc,   // [B, 16, 8, 256]
    const float* __restrict__ gate_batch, // [B, 16 * 256]
    int*         __restrict__ out_qs,     // [B, 128 * 8]
    half2*       __restrict__ out_ds      // [B, 128]
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    size_t base_hs = ((size_t)t * 16 + h) * 8;
    float m_g = -1e30f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) m_g = fmaxf(m_g, part_m[base_hs + s]);
    float l_g = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float m_s = part_m[base_hs + s];
        float alpha = __expf(m_s - m_g);
        l_g += part_l[base_hs + s] * alpha;
        acc += part_acc[(base_hs + s) * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float out_v = o * fast_sigmoid_pt(gate_batch[(size_t)t * 4096 + h * 256 + tid]);
    int gb = t * 128 + h * 8 + (tid >> 5);
    quantize_q8_32lanes_pt(out_v, tid & 31, out_qs + gb * 8, out_ds + gb);
}

// T10: QSA Flash Prefill GQA-8 4-token block-mask sparse (Grid: (2, 4, ceil(B/4)), Block: (512, 1, 1))
// Sequential coalesced K/V reads across 4 tokens x 8 Q heads!
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_gqa8_4tok_sparse_batch(
    const float*        __restrict__ q_batch,   // [B, 16 * 256]
    const half*         __restrict__ k_cache,   // [max_ctx, 2, 256]
    const half*         __restrict__ v_cache,   // [max_ctx, 2, 256]
    const unsigned int* __restrict__ sel_mask,  // [ceil(B/32), mask_stride]
    int                              mask_stride,
    int                              start_pos,
    int                              B,
    float*              __restrict__ part_m,    // [B, 16, 8]
    float*              __restrict__ part_l,    // [B, 16, 8]
    float*              __restrict__ part_acc   // [B, 16, 8, 256]
) {
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB
    __shared__ int  s_act_blk[64];
    __shared__ unsigned char s_act_m4[64];
    __shared__ int  s_n_act;

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..3
    int tb = (int)blockIdx.z * 4;

    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int n_tok = B - tb;
    if (n_tok > 4) n_tok = 4;
    int pos0 = start_pos + tb;
    int max_pos = start_pos + tb + n_tok - 1;
    int n_blk_total = (max_pos + 4) >> 2;

    float qv[4][4];
    float mv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float av[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            const float* qh = q_batch + (size_t)(tb + k) * 4096 + h * 256 + d0;
            qv[k][0] = qh[0]; qv[k][1] = qh[1]; qv[k][2] = qh[2]; qv[k][3] = qh[3];
        } else {
            qv[k][0] = qv[k][1] = qv[k][2] = qv[k][3] = 0.0f;
        }
        av[k][0] = av[k][1] = av[k][2] = av[k][3] = 0.0f;
    }

    int b_chunk = (n_blk_total + 3) >> 2;
    int b_start = s * b_chunk;
    int b_end = b_start + b_chunk;
    if (b_end > n_blk_total) b_end = n_blk_total;

    const float kq_scale = 0.0625f;
    int word_row = tb >> 5;
    int bit_off  = tb & 31;
    int bl_ld = tid >> 7;        // 0..3
    int u_ld  = (tid >> 5) & 3;  // 0..3
    int dh_ld = (tid & 31) << 3; // 0..248

    for (int b0 = b_start; b0 < b_end; b0 += 64) {
        if (tid < 64) {
            int bc = b0 + tid;
            unsigned int m4 = (bc < b_end) ? ((sel_mask[(size_t)word_row * mask_stride + bc] >> bit_off) & 0xFu) : 0u;
            unsigned long long abits = __ballot(m4 != 0u);
            unsigned long long mask_lo = (tid == 0) ? 0ULL : ((~0ULL) >> (64 - tid));
            if (m4 != 0u) {
                int idx = __popcll(abits & mask_lo);
                s_act_blk[idx] = bc;
                s_act_m4[idx] = (unsigned char)m4;
            }
            if (tid == 0) s_n_act = __popcll(abits);
        }
        __syncthreads();

        int n_act = s_n_act;
        for (int ab = 0; ab < n_act; ab += 4) {
            int nb = n_act - ab;
            if (nb > 4) nb = 4;

            if (bl_ld < nb) {
                int p = s_act_blk[ab + bl_ld] * 4 + u_ld;
                int dst_u = bl_ld * 4 + u_ld;
                if (p <= max_pos) {
                    *(uint4*)(&s_k[dst_u][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
                    *(uint4*)(&s_v[dst_u][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
                }
            }
            __syncthreads();

            for (int bl = 0; bl < nb; ++bl) {
                int p_base = s_act_blk[ab + bl] * 4;
                unsigned int m4 = (unsigned int)s_act_m4[ab + bl];
                bool all4 = (m4 == 0xFu) && (n_tok == 4) && (p_base + 3 <= pos0);
                if (all4) {
                    float sc0[4], sc1[4], sc2[4], sc3[4];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        int su = bl * 4 + u;
                        float2 kf01 = __half22float2(*(const half2*)(&s_k[su][d0]));
                        float2 kf23 = __half22float2(*(const half2*)(&s_k[su][d0 + 2]));
                        sc0[u] = wave64_sum_dpp_pt(qv[0][0]*kf01.x + qv[0][1]*kf01.y + qv[0][2]*kf23.x + qv[0][3]*kf23.y) * kq_scale;
                        sc1[u] = wave64_sum_dpp_pt(qv[1][0]*kf01.x + qv[1][1]*kf01.y + qv[1][2]*kf23.x + qv[1][3]*kf23.y) * kq_scale;
                        sc2[u] = wave64_sum_dpp_pt(qv[2][0]*kf01.x + qv[2][1]*kf01.y + qv[2][2]*kf23.x + qv[2][3]*kf23.y) * kq_scale;
                        sc3[u] = wave64_sum_dpp_pt(qv[3][0]*kf01.x + qv[3][1]*kf01.y + qv[3][2]*kf23.x + qv[3][3]*kf23.y) * kq_scale;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    float2 v0a = __half22float2(*(const half2*)(&s_v[bl*4 + 0][d0]));
                    float2 v0b = __half22float2(*(const half2*)(&s_v[bl*4 + 0][d0 + 2]));
                    float2 v1a = __half22float2(*(const half2*)(&s_v[bl*4 + 1][d0]));
                    float2 v1b = __half22float2(*(const half2*)(&s_v[bl*4 + 1][d0 + 2]));
                    float2 v2a = __half22float2(*(const half2*)(&s_v[bl*4 + 2][d0]));
                    float2 v2b = __half22float2(*(const half2*)(&s_v[bl*4 + 2][d0 + 2]));
                    float2 v3a = __half22float2(*(const half2*)(&s_v[bl*4 + 3][d0]));
                    float2 v3b = __half22float2(*(const half2*)(&s_v[bl*4 + 3][d0 + 2]));
                    #define UPDATE_ALL4(K_IDX, SC) do { \
                        float m4v = fmaxf(fmaxf(SC[0], SC[1]), fmaxf(SC[2], SC[3])); \
                        float mn = fmaxf(mv[K_IDX], m4v); \
                        float al = __expf(mv[K_IDX] - mn); \
                        float p0 = __expf(SC[0] - mn), p1 = __expf(SC[1] - mn), p2 = __expf(SC[2] - mn), p3 = __expf(SC[3] - mn); \
                        lv[K_IDX] = lv[K_IDX] * al + (p0 + p1 + p2 + p3); \
                        av[K_IDX][0] = av[K_IDX][0] * al + (p0*v0a.x + p1*v1a.x + p2*v2a.x + p3*v3a.x); \
                        av[K_IDX][1] = av[K_IDX][1] * al + (p0*v0a.y + p1*v1a.y + p2*v2a.y + p3*v3a.y); \
                        av[K_IDX][2] = av[K_IDX][2] * al + (p0*v0b.x + p1*v1b.x + p2*v2b.x + p3*v3b.x); \
                        av[K_IDX][3] = av[K_IDX][3] * al + (p0*v0b.y + p1*v1b.y + p2*v2b.y + p3*v3b.y); \
                        mv[K_IDX] = mn; \
                    } while(0)
                    UPDATE_ALL4(0, sc0);
                    UPDATE_ALL4(1, sc1);
                    __builtin_amdgcn_sched_barrier(0);
                    UPDATE_ALL4(2, sc2);
                    UPDATE_ALL4(3, sc3);
                    #undef UPDATE_ALL4
                } else {
                    for (int u = 0; u < 4; ++u) {
                        int p_kv = p_base + u;
                        if (p_kv <= max_pos) {
                            int su = bl * 4 + u;
                            float2 kf01 = __half22float2(*(const half2*)(&s_k[su][d0]));
                            float2 kf23 = __half22float2(*(const half2*)(&s_k[su][d0 + 2]));
                            float2 vf01 = __half22float2(*(const half2*)(&s_v[su][d0]));
                            float2 vf23 = __half22float2(*(const half2*)(&s_v[su][d0 + 2]));
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                if ((m4 & (1u << k)) && k < n_tok && p_kv <= (pos0 + k)) {
                                    float qk = qv[k][0] * kf01.x + qv[k][1] * kf01.y + qv[k][2] * kf23.x + qv[k][3] * kf23.y;
                                    float sc = wave64_sum_dpp_pt(qk) * kq_scale;
                                    float mn = fmaxf(mv[k], sc);
                                    float al = __expf(mv[k] - mn);
                                    float pr = __expf(sc - mn);
                                    lv[k] = lv[k] * al + pr;
                                    av[k][0] = av[k][0] * al + pr * vf01.x;
                                    av[k][1] = av[k][1] * al + pr * vf01.y;
                                    av[k][2] = av[k][2] * al + pr * vf23.x;
                                    av[k][3] = av[k][3] * al + pr * vf23.y;
                                    mv[k] = mn;
                                }
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            size_t out_i = ((size_t)(tb + k) * 16 + h) * 8 + s;
            part_m[out_i] = mv[k];
            part_l[out_i] = lv[k];
            float* pa = part_acc + out_i * 256 + d0;
            pa[0] = av[k][0]; pa[1] = av[k][1]; pa[2] = av[k][2]; pa[3] = av[k][3];
        }
    }
}

// PATCH P5.2: QSA Flash Prefill denso 2-token x 8-head GQA condiviso (< 2048 token)
// Grid: (2, 8, (B + 1) / 2), Block: (512, 1, 1) -> dimezza letture KV e elimina qsa_idx_select_batch!
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_dense_2tok_batch(
    const float* __restrict__ q_batch,   // [B, 16 * 256]
    const half*  __restrict__ k_cache,   // [total_pages * 256, 2, 256]
    const half*  __restrict__ v_cache,   // [total_pages * 256, 2, 256]
    int                       start_pos,
    int                       B,
    float*       __restrict__ part_m,    // [B, 16, 8]
    float*       __restrict__ part_l,    // [B, 16, 8]
    float*       __restrict__ part_acc,  // [B, 16, 8, 256]
    const int*   __restrict__ page_table
) {
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..7
    int t0 = (int)blockIdx.z * 2;
    int t1 = t0 + 1;
    bool has1 = (t1 < B);

    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos0 = start_pos + t0;
    int pos1 = has1 ? (start_pos + t1) : pos0;
    int max_end = (has1 ? pos1 : pos0) + 1;

    const float* qh0 = q_batch + (size_t)t0 * 4096 + h * 256 + d0;
    float q0_0 = qh0[0], q0_1 = qh0[1], q0_2 = qh0[2], q0_3 = qh0[3];
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    if (has1) {
        const float* qh1 = q_batch + (size_t)t1 * 4096 + h * 256 + d0;
        q1_0 = qh1[0]; q1_1 = qh1[1]; q1_2 = qh1[2]; q1_3 = qh1[3];
    }

    int chunk = (max_end + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > max_end) end = max_end;

    float m0 = -1e30f, l0 = 0.0f, a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const float kq_scale = 0.0625f;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;

        int u_ld = tid >> 5;
        int dh_ld = (tid & 31) << 3;
        if (u_ld < cnt) {
            int p = paged_kv_pos_pt(page_table, i + u_ld);
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        for (int u = 0; u < cnt; ++u) {
            int p_kv = i + u;
            float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
            float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));

            if (p_kv <= pos0) {
                float qk0 = q0_0 * kf01.x + q0_1 * kf01.y + q0_2 * kf23.x + q0_3 * kf23.y;
                float sc0 = wave64_sum_dpp_pt(qk0) * kq_scale;
                float mn0 = fmaxf(m0, sc0);
                float al0 = __expf(m0 - mn0);
                float pr0 = __expf(sc0 - mn0);
                l0 = l0 * al0 + pr0;
                a0_0 = a0_0 * al0 + pr0 * vf01.x;
                a0_1 = a0_1 * al0 + pr0 * vf01.y;
                a0_2 = a0_2 * al0 + pr0 * vf23.x;
                a0_3 = a0_3 * al0 + pr0 * vf23.y;
                m0 = mn0;
            }
            if (has1 && p_kv <= pos1) {
                float qk1 = q1_0 * kf01.x + q1_1 * kf01.y + q1_2 * kf23.x + q1_3 * kf23.y;
                float sc1 = wave64_sum_dpp_pt(qk1) * kq_scale;
                float mn1 = fmaxf(m1, sc1);
                float al1 = __expf(m1 - mn1);
                float pr1 = __expf(sc1 - mn1);
                l1 = l1 * al1 + pr1;
                a1_0 = a1_0 * al1 + pr1 * vf01.x;
                a1_1 = a1_1 * al1 + pr1 * vf01.y;
                a1_2 = a1_2 * al1 + pr1 * vf23.x;
                a1_3 = a1_3 * al1 + pr1 * vf23.y;
                m1 = mn1;
            }
        }
        __syncthreads();
    }

    size_t out0 = ((size_t)t0 * 16 + h) * 8 + s;
    part_m[out0] = m0;
    part_l[out0] = l0;
    float* pa0 = part_acc + out0 * 256 + d0;
    pa0[0] = a0_0; pa0[1] = a0_1; pa0[2] = a0_2; pa0[3] = a0_3;

    if (has1) {
        size_t out1 = ((size_t)t1 * 16 + h) * 8 + s;
        part_m[out1] = m1;
        part_l[out1] = l1;
        float* pa1 = part_acc + out1 * 256 + d0;
        pa1[0] = a1_0; pa1[1] = a1_1; pa1[2] = a1_2; pa1[3] = a1_3;
    }
}

// T10.1: QSA Flash Prefill GQA-8 sparse con load vettorizzato uint4 (16B) e ordine u=0..cnt identico
// Grid: (2, 8, B), Block: (512, 1, 1), LDS: 16.1 KB
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_gqa8_tile_batch(
    const float* __restrict__ q_batch,   // [B, 16 * 256]
    const half*  __restrict__ k_cache,   // [total_pages * 256, 2, 256]
    const half*  __restrict__ v_cache,   // [total_pages * 256, 2, 256]
    const int*   __restrict__ sel_batch, // [B, 2048]
    int                       start_pos,
    float*       __restrict__ part_m,    // [B, 16, 8]
    float*       __restrict__ part_l,    // [B, 16, 8]
    float*       __restrict__ part_acc,  // [B, 16, 8, 256]
    const int*   __restrict__ page_table
) {
    __shared__ int  s_p[16];
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..7
    int t  = blockIdx.z; // 0..B-1
    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos = start_pos + t;
    int n_sel = (pos < 2048) ? (pos + 1) : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));

    const float* qh = q_batch + (size_t)t * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    const int* sel_idxs = sel_batch + (size_t)t * 2048;

    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;
        if (tid < cnt) s_p[tid] = sel_idxs[i + tid];
        __syncthreads();

        if (u_ld < cnt) {
            int p = paged_kv_pos_pt(page_table, s_p[u_ld]);
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        int u = 0;
        for (; u + 3 < cnt; u += 4) {
            float sc[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u + k][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u + k][d0 + 2]));
                float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
                sc[k] = wave64_sum_dpp_pt(qk) * kq_scale;
            }
            float m4 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m4);
            float alpha = __expf(m_max - m_new);
            float p0 = __expf(sc[0] - m_new);
            float p1 = __expf(sc[1] - m_new);
            float p2 = __expf(sc[2] - m_new);
            float p3 = __expf(sc[3] - m_new);
            l_sum = l_sum * alpha + (p0 + p1 + p2 + p3);
            float2 v0a = __half22float2(*(const half2*)(&s_v[u + 0][d0]));
            float2 v0b = __half22float2(*(const half2*)(&s_v[u + 0][d0 + 2]));
            float2 v1a = __half22float2(*(const half2*)(&s_v[u + 1][d0]));
            float2 v1b = __half22float2(*(const half2*)(&s_v[u + 1][d0 + 2]));
            float2 v2a = __half22float2(*(const half2*)(&s_v[u + 2][d0]));
            float2 v2b = __half22float2(*(const half2*)(&s_v[u + 2][d0 + 2]));
            float2 v3a = __half22float2(*(const half2*)(&s_v[u + 3][d0]));
            float2 v3b = __half22float2(*(const half2*)(&s_v[u + 3][d0 + 2]));
            a0 = a0 * alpha + (p0 * v0a.x + p1 * v1a.x + p2 * v2a.x + p3 * v3a.x);
            a1 = a1 * alpha + (p0 * v0a.y + p1 * v1a.y + p2 * v2a.y + p3 * v3a.y);
            a2 = a2 * alpha + (p0 * v0b.x + p1 * v1b.x + p2 * v2b.x + p3 * v3b.x);
            a3 = a3 * alpha + (p0 * v0b.y + p1 * v1b.y + p2 * v2b.y + p3 * v3b.y);
            m_max = m_new;
        }
        for (; u < cnt; ++u) {
            float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_pt(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
        __syncthreads();
    }

    size_t out_i = ((size_t)t * 16 + h) * 8 + s;
    part_m[out_i] = m_max;
    part_l[out_i] = l_sum;
    float* pa = part_acc + out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

// T10.1: QSA Flash Prefill GQA-8 sparse 4-split (Grid: (2, 4, B), Block: (512, 1, 1))
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_gqa8_tile4_batch(
    const float* __restrict__ q_batch,   // [B, 16 * 256]
    const half*  __restrict__ k_cache,   // [total_pages * 256, 2, 256]
    const half*  __restrict__ v_cache,   // [total_pages * 256, 2, 256]
    const int*   __restrict__ sel_batch, // [B, 2048]
    int                       start_pos,
    float*       __restrict__ part_m,    // [B, 16, 8]
    float*       __restrict__ part_l,    // [B, 16, 8]
    float*       __restrict__ part_acc,  // [B, 16, 8, 256]
    const int*   __restrict__ page_table
) {
    __shared__ int  s_p[16];
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..3
    int t  = blockIdx.z; // 0..B-1
    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos = start_pos + t;
    int n_sel = (pos < 2048) ? (pos + 1) : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));

    const float* qh = q_batch + (size_t)t * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + 3) >> 2;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    const int* sel_idxs = sel_batch + (size_t)t * 2048;

    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;
        if (tid < cnt) s_p[tid] = sel_idxs[i + tid];
        __syncthreads();

        if (u_ld < cnt) {
            int p = paged_kv_pos_pt(page_table, s_p[u_ld]);
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        int u = 0;
        for (; u + 3 < cnt; u += 4) {
            float sc[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u + k][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u + k][d0 + 2]));
                float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
                sc[k] = wave64_sum_dpp_pt(qk) * kq_scale;
            }
            float m4 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m4);
            float alpha = __expf(m_max - m_new);
            float p0 = __expf(sc[0] - m_new);
            float p1 = __expf(sc[1] - m_new);
            float p2 = __expf(sc[2] - m_new);
            float p3 = __expf(sc[3] - m_new);
            l_sum = l_sum * alpha + (p0 + p1 + p2 + p3);
            float2 v0a = __half22float2(*(const half2*)(&s_v[u + 0][d0]));
            float2 v0b = __half22float2(*(const half2*)(&s_v[u + 0][d0 + 2]));
            float2 v1a = __half22float2(*(const half2*)(&s_v[u + 1][d0]));
            float2 v1b = __half22float2(*(const half2*)(&s_v[u + 1][d0 + 2]));
            float2 v2a = __half22float2(*(const half2*)(&s_v[u + 2][d0]));
            float2 v2b = __half22float2(*(const half2*)(&s_v[u + 2][d0 + 2]));
            float2 v3a = __half22float2(*(const half2*)(&s_v[u + 3][d0]));
            float2 v3b = __half22float2(*(const half2*)(&s_v[u + 3][d0 + 2]));
            a0 = a0 * alpha + (p0 * v0a.x + p1 * v1a.x + p2 * v2a.x + p3 * v3a.x);
            a1 = a1 * alpha + (p0 * v0a.y + p1 * v1a.y + p2 * v2a.y + p3 * v3a.y);
            a2 = a2 * alpha + (p0 * v0b.x + p1 * v1b.x + p2 * v2b.x + p3 * v3b.x);
            a3 = a3 * alpha + (p0 * v0b.y + p1 * v1b.y + p2 * v2b.y + p3 * v3b.y);
            m_max = m_new;
        }
        for (; u < cnt; ++u) {
            float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_pt(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
        __syncthreads();
    }

    size_t out_i = ((size_t)t * 16 + h) * 8 + s;
    part_m[out_i] = m_max;
    part_l[out_i] = l_sum;
    float* pa = part_acc + out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

// T10.1: QSA Flash Prefill denso 4-token x 8-head GQA condiviso (< 2048 token) con uint4 load
// Grid: (2, 8, (B + 3) / 4), Block: (512, 1, 1) -> 4x meno letture KV ed elimina qsa_idx_select_batch!
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_dense_4tok_batch(
    const float* __restrict__ q_batch,   // [B, 16 * 256]
    const half*  __restrict__ k_cache,   // [max_ctx, 2, 256]
    const half*  __restrict__ v_cache,   // [max_ctx, 2, 256]
    int                       start_pos,
    int                       B,
    float*       __restrict__ part_m,    // [B, 16, 8]
    float*       __restrict__ part_l,    // [B, 16, 8]
    float*       __restrict__ part_acc   // [B, 16, 8, 256]
) {
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x; // 0..1
    int s  = blockIdx.y; // 0..7
    int tb = (int)blockIdx.z * 4;

    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int n_tok = B - tb;
    if (n_tok > 4) n_tok = 4;
    int max_end = start_pos + tb + n_tok;

    float qv[4][4];
    float mv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float av[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            const float* qh = q_batch + (size_t)(tb + k) * 4096 + h * 256 + d0;
            qv[k][0] = qh[0]; qv[k][1] = qh[1]; qv[k][2] = qh[2]; qv[k][3] = qh[3];
        } else {
            qv[k][0] = qv[k][1] = qv[k][2] = qv[k][3] = 0.0f;
        }
        av[k][0] = av[k][1] = av[k][2] = av[k][3] = 0.0f;
    }

    int chunk = (max_end + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > max_end) end = max_end;
    int pos0 = start_pos + tb;
    const float kq_scale = 0.0625f;
    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;

        if (u_ld < cnt) {
            int p = i + u_ld;
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        bool all_causal = (i + cnt - 1 <= pos0) && (n_tok == 4);
        if (all_causal) {
            for (int u = 0; u < cnt; ++u) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
                float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
                float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float qk = qv[k][0] * kf01.x + qv[k][1] * kf01.y + qv[k][2] * kf23.x + qv[k][3] * kf23.y;
                    float sc = wave64_sum_dpp_pt(qk) * kq_scale;
                    float mn = fmaxf(mv[k], sc);
                    float al = __expf(mv[k] - mn);
                    float pr = __expf(sc - mn);
                    lv[k] = lv[k] * al + pr;
                    av[k][0] = av[k][0] * al + pr * vf01.x;
                    av[k][1] = av[k][1] * al + pr * vf01.y;
                    av[k][2] = av[k][2] * al + pr * vf23.x;
                    av[k][3] = av[k][3] * al + pr * vf23.y;
                    mv[k] = mn;
                }
            }
        } else {
            for (int u = 0; u < cnt; ++u) {
                int p_kv = i + u;
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
                float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
                float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < n_tok && p_kv <= (pos0 + k)) {
                        float qk = qv[k][0] * kf01.x + qv[k][1] * kf01.y + qv[k][2] * kf23.x + qv[k][3] * kf23.y;
                        float sc = wave64_sum_dpp_pt(qk) * kq_scale;
                        float mn = fmaxf(mv[k], sc);
                        float al = __expf(mv[k] - mn);
                        float pr = __expf(sc - mn);
                        lv[k] = lv[k] * al + pr;
                        av[k][0] = av[k][0] * al + pr * vf01.x;
                        av[k][1] = av[k][1] * al + pr * vf01.y;
                        av[k][2] = av[k][2] * al + pr * vf23.x;
                        av[k][3] = av[k][3] * al + pr * vf23.y;
                        mv[k] = mn;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            size_t out_i = ((size_t)(tb + k) * 16 + h) * 8 + s;
            part_m[out_i] = mv[k];
            part_l[out_i] = lv[k];
            float* pa = part_acc + out_i * 256 + d0;
            pa[0] = av[k][0]; pa[1] = av[k][1]; pa[2] = av[k][2]; pa[3] = av[k][3];
        }
    }
}

// T10.1: QSA Flash Prefill GQA-8 1-Pass Fused (sparse >= 2048): zero part_acc HBM2 traffic e zero reduce kernel!
// Grid: (2, 1, B), Block: (512, 1, 1), LDS: 16.1 KB (union s_out per quantize Q8)
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_gqa8_1pass_batch(
    const float* __restrict__ q_batch,    // [B, 16 * 256]
    const half*  __restrict__ k_cache,    // [max_ctx, 2, 256]
    const half*  __restrict__ v_cache,    // [max_ctx, 2, 256]
    const int*   __restrict__ sel_batch,  // [B, 2048]
    const float* __restrict__ gate_batch, // [B, 16 * 256]
    int                       start_pos,
    int*         __restrict__ out_qs,     // [B, 128 * 8]
    half2*       __restrict__ out_ds      // [B, 128]
) {
    __shared__ int s_p[16];
    __shared__ union {
        struct {
            half s_k[16][256]; // 8 KB
            half s_v[16][256]; // 8 KB
        } kv;
        float s_out[8][256];   // 8 KB
    } lds;

    int kv = blockIdx.x; // 0..1
    int t  = blockIdx.z; // 0..B-1
    int tid = threadIdx.x;
    int h_loc = tid >> 6; // 0..7
    int lane  = tid & 63; // 0..63
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos = start_pos + t;
    int n_sel = (pos < 2048) ? (pos + 1) : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));

    const float* qh = q_batch + (size_t)t * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    const int* sel_idxs = sel_batch + (size_t)t * 2048;

    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = 0; i < n_sel; i += 16) {
        int cnt = n_sel - i;
        if (cnt > 16) cnt = 16;
        if (tid < cnt) s_p[tid] = sel_idxs[i + tid];
        __syncthreads();

        if (u_ld < cnt) {
            int p = s_p[u_ld];
            *(uint4*)(&lds.kv.s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&lds.kv.s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        int u = 0;
        for (; u + 3 < cnt; u += 4) {
            float sc[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf01 = __half22float2(*(const half2*)(&lds.kv.s_k[u + k][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&lds.kv.s_k[u + k][d0 + 2]));
                float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
                sc[k] = wave64_sum_dpp_pt(qk) * kq_scale;
            }
            float m4 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m4);
            float alpha = __expf(m_max - m_new);
            float p0 = __expf(sc[0] - m_new);
            float p1 = __expf(sc[1] - m_new);
            float p2 = __expf(sc[2] - m_new);
            float p3 = __expf(sc[3] - m_new);
            l_sum = l_sum * alpha + (p0 + p1 + p2 + p3);
            float2 v0a = __half22float2(*(const half2*)(&lds.kv.s_v[u + 0][d0]));
            float2 v0b = __half22float2(*(const half2*)(&lds.kv.s_v[u + 0][d0 + 2]));
            float2 v1a = __half22float2(*(const half2*)(&lds.kv.s_v[u + 1][d0]));
            float2 v1b = __half22float2(*(const half2*)(&lds.kv.s_v[u + 1][d0 + 2]));
            float2 v2a = __half22float2(*(const half2*)(&lds.kv.s_v[u + 2][d0]));
            float2 v2b = __half22float2(*(const half2*)(&lds.kv.s_v[u + 2][d0 + 2]));
            float2 v3a = __half22float2(*(const half2*)(&lds.kv.s_v[u + 3][d0]));
            float2 v3b = __half22float2(*(const half2*)(&lds.kv.s_v[u + 3][d0 + 2]));
            a0 = a0 * alpha + (p0 * v0a.x + p1 * v1a.x + p2 * v2a.x + p3 * v3a.x);
            a1 = a1 * alpha + (p0 * v0a.y + p1 * v1a.y + p2 * v2a.y + p3 * v3a.y);
            a2 = a2 * alpha + (p0 * v0b.x + p1 * v1b.x + p2 * v2b.x + p3 * v3b.x);
            a3 = a3 * alpha + (p0 * v0b.y + p1 * v1b.y + p2 * v2b.y + p3 * v3b.y);
            m_max = m_new;
        }
        for (; u < cnt; ++u) {
            float2 kf01 = __half22float2(*(const half2*)(&lds.kv.s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&lds.kv.s_k[u][d0 + 2]));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_pt(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)(&lds.kv.s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&lds.kv.s_v[u][d0 + 2]));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float* gh = gate_batch + (size_t)t * 4096 + h * 256 + d0;
    lds.s_out[h_loc][d0 + 0] = (a0 * inv_l) * fast_sigmoid_pt(gh[0]);
    lds.s_out[h_loc][d0 + 1] = (a1 * inv_l) * fast_sigmoid_pt(gh[1]);
    lds.s_out[h_loc][d0 + 2] = (a2 * inv_l) * fast_sigmoid_pt(gh[2]);
    lds.s_out[h_loc][d0 + 3] = (a3 * inv_l) * fast_sigmoid_pt(gh[3]);
    __syncthreads();

    int col = tid & 255;
    int sub32 = col & 31;
    int h_base_tid = tid >> 8;
    #pragma unroll
    for (int p = 0; p < 8; p += 2) {
        int hl = p + h_base_tid;
        int hg = (kv << 3) + hl;
        int gb = t * 128 + hg * 8 + (col >> 5);
        quantize_q8_32lanes_pt(lds.s_out[hl][col], sub32, out_qs + gb * 8, out_ds + gb);
    }
}

// ============================================================================
// 6. MOE GROUPED BATCH KERNELS (Router Top-8, Group CSR, GateUp, Down+HC)
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 4)
void moe_router_top8_batch(
    const float* __restrict__ logits_batch, // [B, 257]
    int*         __restrict__ exp_ids,      // [B, 8]
    float*       __restrict__ exp_weights   // [B, 9]
) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    const float* in_logits = logits_batch + (size_t)t * 257;
    int* oids = exp_ids + (size_t)t * 8;
    float* owts = exp_weights + (size_t)t * 9;

    float v0 = in_logits[lane];
    float v1 = in_logits[64 + lane];
    float v2 = in_logits[128 + lane];
    float v3 = in_logits[192 + lane];
    float sh_logit = (lane == 0) ? in_logits[256] : 0.0f;

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float gmax = wave64_max_dpp_pt(lmax);

    float e0 = __expf(v0 - gmax);
    float e1 = __expf(v1 - gmax);
    float e2 = __expf(v2 - gmax);
    float e3 = __expf(v3 - gmax);
    float gsum = wave64_sum_dpp_pt(e0 + e1 + e2 + e3);
    float inv_sum = 1.0f / gsum;

    float p[4] = { e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum };
    float top_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bval = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
        float g_bv = wave64_max_dpp_pt(bval);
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
            oids[k] = cand;
            owts[k] = g_bv;
        }
        top_sum += g_bv;
    }

    if (lane == 0) {
        owts[8] = fast_sigmoid_pt(sh_logit);
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) owts[k] *= inv_top;
    }
}

extern "C" __global__ __launch_bounds__(256, 1)
void moe_build_expert_groups(
    const int*   __restrict__ exp_ids,     // [B, 8]
    const float* __restrict__ exp_weights, // [B, 9]
    int                       B,
    int*         __restrict__ exp_counts,  // [256]
    int*         __restrict__ exp_offsets, // [256]
    int*         __restrict__ pair_tok,    // [B * 8]
    int*         __restrict__ pair_k,      // [B * 8]
    float*       __restrict__ pair_wt      // [B * 8]
) {
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    int total_pairs = B * 8;
    for (int p = tid; p < total_pairs; p += 256) {
        int eid = exp_ids[p];
        atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 256; ++e) {
            s_off[e] = acc;
            acc += s_cnt[e];
            exp_offsets[e] = s_off[e];
            exp_counts[e] = s_cnt[e];
        }
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int t = p >> 3;
        int k = p & 7;
        int eid = exp_ids[p];
        int slot = atomicAdd(&s_off[eid], 1);
        pair_tok[slot] = t;
        pair_k[slot] = k;
        pair_wt[slot] = exp_weights[t * 9 + k];
    }
}

// Grid: (16, 257, 1), Block: (256, 1, 1)
// slot 0..255 = routed expert eid, slot 256 = shared expert per tutti i B token!
// Ogni expert attivo legge i propri pesi Q4SoA UNA SOLA VOLTA per tutti i suoi token!
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q4_batch(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const uint4* __restrict__ wgsh_qs, const half2* __restrict__ wgsh_dm,
    const uint4* __restrict__ wush_qs, const half2* __restrict__ wush_dm,
    const int*   __restrict__ x_qs,     // [B, 64 * 8]
    const half2* __restrict__ x_ds,     // [B, 64]
    const int*   __restrict__ exp_counts,
    const int*   __restrict__ exp_offsets,
    const int*   __restrict__ pair_tok,
    int                       B,
    int*         __restrict__ out_mid_qs,    // [B * 8 * 16 * 8] (indicizzato per slot CSR!)
    half2*       __restrict__ out_mid_ds,    // [B * 8 * 16]
    int*         __restrict__ out_sh_mid_qs, // [B * 16 * 8]
    half2*       __restrict__ out_sh_mid_ds  // [B * 16]
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt == 0) return;

    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int base_row = blockIdx.x << 5;
    int b = lane_id;

    size_t base_off = (slot < 256)
        ? ((size_t)slot * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4* bg_qs = (slot < 256) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const half2* bg_dm = (slot < 256) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4* bu_qs = (slot < 256) ? (wu_qs + base_off) : (wush_qs + base_off);
    const half2* bu_dm = (slot < 256) ? (wu_dm + base_off) : (wush_dm + base_off);

    __shared__ int   s_xqs[8][8][64]; // 16 KB -> high occupancy (3-4 WGs/CU)!
    __shared__ half2 s_xds[8][64];
    __shared__ float s_mid[8][33];

    for (int k0 = 0; k0 < cnt; k0 += 13) {
        int k_rem = cnt - k0;
        if (k_rem > 13) k_rem = 13;

        for (int kt = wave_id; kt < k_rem; kt += 4) {
            int tok = (slot < 256) ? pair_tok[base_pair + k0 + kt] : (k0 + kt);
            int xb = tok * 64 + b;
            int4 v0 = ((const int4*)(x_qs + xb * 8))[0];
            int4 v1 = ((const int4*)(x_qs + xb * 8))[1];
            s_xqs[kt][0][b] = v0.x; s_xqs[kt][1][b] = v0.y;
            s_xqs[kt][2][b] = v0.z; s_xqs[kt][3][b] = v0.w;
            s_xqs[kt][4][b] = v1.x; s_xqs[kt][5][b] = v1.y;
            s_xqs[kt][6][b] = v1.z; s_xqs[kt][7][b] = v1.w;
            s_xds[kt][b] = x_ds[xb];
        }
        __syncthreads();

        // Software-pipelined weight prefetch across it=0..7
        size_t roff_0 = (size_t)wave_id * 64;
        uint4 wqg_nxt = bg_qs[roff_0]; half2 gdm_nxt = bg_dm[roff_0];
        uint4 wqu_nxt = bu_qs[roff_0]; half2 udm_nxt = bu_dm[roff_0];

        for (int it = 0; it < 8; ++it) {
            int r_loc = (it << 2) + wave_id;
            uint4 wqg = wqg_nxt; float2 gf = __half22float2(gdm_nxt);
            uint4 wqu = wqu_nxt; float2 uf = __half22float2(udm_nxt);
            if (it + 1 < 8) {
                size_t roff_n = (size_t)(((it + 1) << 2) + wave_id) * 64;
                wqg_nxt = bg_qs[roff_n]; gdm_nxt = bg_dm[roff_n];
                wqu_nxt = bu_qs[roff_n]; udm_nxt = bu_dm[roff_n];
            }

            int wgx0 = wqg.x & 0x0F0F0F0Fu, wgx4 = (wqg.x >> 4) & 0x0F0F0F0Fu;
            int wgy1 = wqg.y & 0x0F0F0F0Fu, wgy5 = (wqg.y >> 4) & 0x0F0F0F0Fu;
            int wgz2 = wqg.z & 0x0F0F0F0Fu, wgz6 = (wqg.z >> 4) & 0x0F0F0F0Fu;
            int wgw3 = wqg.w & 0x0F0F0F0Fu, wgw7 = (wqg.w >> 4) & 0x0F0F0F0Fu;

            int wux0 = wqu.x & 0x0F0F0F0Fu, wux4 = (wqu.x >> 4) & 0x0F0F0F0Fu;
            int wuy1 = wqu.y & 0x0F0F0F0Fu, wuy5 = (wqu.y >> 4) & 0x0F0F0F0Fu;
            int wuz2 = wqu.z & 0x0F0F0F0Fu, wuz6 = (wqu.z >> 4) & 0x0F0F0F0Fu;
            int wuw3 = wqu.w & 0x0F0F0F0Fu, wuw7 = (wqu.w >> 4) & 0x0F0F0F0Fu;

            for (int kt = 0; kt < k_rem; ++kt) {
                int x0 = s_xqs[kt][0][b], x1 = s_xqs[kt][1][b], x2 = s_xqs[kt][2][b], x3 = s_xqs[kt][3][b];
                int x4 = s_xqs[kt][4][b], x5 = s_xqs[kt][5][b], x6 = s_xqs[kt][6][b], x7 = s_xqs[kt][7][b];
                float2 txf = __half22float2(s_xds[kt][b]);
                int dg = 0, du = 0;
                dg = __builtin_amdgcn_sdot4(wgx0, x0, dg, false);
                dg = __builtin_amdgcn_sdot4(wgx4, x4, dg, false);
                dg = __builtin_amdgcn_sdot4(wgy1, x1, dg, false);
                dg = __builtin_amdgcn_sdot4(wgy5, x5, dg, false);
                dg = __builtin_amdgcn_sdot4(wgz2, x2, dg, false);
                dg = __builtin_amdgcn_sdot4(wgz6, x6, dg, false);
                dg = __builtin_amdgcn_sdot4(wgw3, x3, dg, false);
                dg = __builtin_amdgcn_sdot4(wgw7, x7, dg, false);

                du = __builtin_amdgcn_sdot4(wux0, x0, du, false);
                du = __builtin_amdgcn_sdot4(wux4, x4, du, false);
                du = __builtin_amdgcn_sdot4(wuy1, x1, du, false);
                du = __builtin_amdgcn_sdot4(wuy5, x5, du, false);
                du = __builtin_amdgcn_sdot4(wuz2, x2, du, false);
                du = __builtin_amdgcn_sdot4(wuz6, x6, du, false);
                du = __builtin_amdgcn_sdot4(wuw3, x3, du, false);
                du = __builtin_amdgcn_sdot4(wuw7, x7, du, false);

                float gs = wave64_sum_dpp_pt(gf.x * txf.x * (float)dg + gf.y * txf.y);
                float us = wave64_sum_dpp_pt(uf.x * txf.x * (float)du + uf.y * txf.y);
                if (lane_id == 0) s_mid[kt][r_loc] = fast_silu_pt(gs) * us;
            }
        }
        __syncthreads();

        {
            int g = tid >> 5;
            int lane32 = tid & 31;
            if (g < k_rem) {
                int out_slot = (slot < 256) ? (base_pair + k0 + g) : (k0 + g);
                int gb = out_slot * 16 + blockIdx.x;
                int* oqs = (slot < 256) ? out_mid_qs : out_sh_mid_qs;
                half2* ods = (slot < 256) ? out_mid_ds : out_sh_mid_ds;
                quantize_q8_32lanes_pt(s_mid[g][lane32], lane32, oqs + gb * 8, ods + gb);
            }
        }
        __syncthreads();
    }
}

// Grid: (128, 257, 1), Block: (256, 1, 1) -> 16 righe/WG, atomicAdd su res_hc
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_hc_q4_batch(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const uint4* __restrict__ wdsh_qs, const half2* __restrict__ wdsh_dm,
    const int*   __restrict__ mid_qs,
    const half2* __restrict__ mid_ds,
    const int*   __restrict__ sh_mid_qs,
    const half2* __restrict__ sh_mid_ds,
    const int*   __restrict__ exp_counts,
    const int*   __restrict__ exp_offsets,
    const int*   __restrict__ pair_tok,
    const float* __restrict__ pair_wt,
    const float* __restrict__ exp_weights, // [B, 9]
    const float* __restrict__ inject,      // [B, 4]
    int                       B,
    float*       __restrict__ res_hc       // [B, 8192]
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt == 0) return;

    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int row     = (blockIdx.x << 4) + (wave_id << 2) + sub_row;

    size_t off = (slot < 256) ? (((size_t)slot * 2048 + row) * 16 + b) : ((size_t)row * 16 + b);
    uint4 wq = (slot < 256) ? wd_qs[off] : wdsh_qs[off];
    float2 df = __half22float2((slot < 256) ? wd_dm[off] : wdsh_dm[off]);

    int wx0 = wq.x & 0x0F0F0F0Fu, wx4 = (wq.x >> 4) & 0x0F0F0F0Fu;
    int wy1 = wq.y & 0x0F0F0F0Fu, wy5 = (wq.y >> 4) & 0x0F0F0F0Fu;
    int wz2 = wq.z & 0x0F0F0F0Fu, wz6 = (wq.z >> 4) & 0x0F0F0F0Fu;
    int ww3 = wq.w & 0x0F0F0F0Fu, ww7 = (wq.w >> 4) & 0x0F0F0F0Fu;

    for (int k = 0; k < cnt; ++k) {
        int tok = (slot < 256) ? pair_tok[base_pair + k] : k;
        float w = (slot < 256) ? pair_wt[base_pair + k] : exp_weights[tok * 9 + 8];
        int mb = ((slot < 256) ? (base_pair + k) : k) * 16 + b;
        float2 xf = __half22float2((slot < 256) ? mid_ds[mb] : sh_mid_ds[mb]);
        const int* mp = ((slot < 256) ? mid_qs : sh_mid_qs) + (mb << 3);

        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wx0, mp[0], dot, false);
        dot = __builtin_amdgcn_sdot4(wx4, mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wy1, mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4(wy5, mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wz2, mp[2], dot, false);
        dot = __builtin_amdgcn_sdot4(wz6, mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(ww3, mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4(ww7, mp[7], dot, false);

        float val = w * (df.x * xf.x * (float)dot + df.y * xf.y);
        float row_sum = row16_sum_dpp_pt(val);
        if (b == 15) {
            float* rh = res_hc + (size_t)tok * 8192 + row;
            const float* inj = inject + (size_t)tok * 4;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                atomicAdd(rh + c * 2048, row_sum * (2.0f * fast_sigmoid_pt(inj[c])));
            }
        }
    }
}

// ============================================================================
// 7. TURBO SHARED EXPERT TILED + L2-RESIDENT ROUTED ACCUM + HC COMBINE
// ============================================================================

// Shared Expert Gate+Up+SwiGLU+Q8 tiled (32 rows x 32 toks per WG)
// Grid: (16, ceil(B/32), 1), Block: (256, 1, 1) -> saturates all 60 CUs!
extern "C" __global__ __launch_bounds__(256, 4)
void shexp_gate_up_swiglu_q4_batch(
    const uint4* __restrict__ wgsh_qs,
    const half2* __restrict__ wgsh_dm,
    const uint4* __restrict__ wush_qs,
    const half2* __restrict__ wush_dm,
    const int*   __restrict__ x_qs,         // [B, 64 * 8]
    const half2* __restrict__ x_ds,         // [B, 64]
    int                       B,
    int*         __restrict__ out_sh_qs,    // [B, 16 * 8]
    half2*       __restrict__ out_sh_ds     // [B, 16]
) {
    __shared__ uint4 s_wgqs[32][4];
    __shared__ half2 s_wgdm[32][4];
    __shared__ uint4 s_wuqs[32][4];
    __shared__ half2 s_wudm[32][4];
    __shared__ int   s_xqs[4][8][32];
    __shared__ half2 s_xds[4][32];
    __shared__ float s_mid[32][33];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;

    int lr = tid >> 2;
    int lk = tid & 3;
    int grow = row_base + lr;
    int gtok = tok_base + lr;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < 64; kb0 += 4) {
        if (tid < 128) {
            int kb_idx = kb0 + lk;
            size_t wo = (size_t)grow * 64 + kb_idx;
            s_wgqs[lr][lk] = wgsh_qs[wo];
            s_wgdm[lr][lk] = wgsh_dm[wo];
            s_wuqs[lr][lk] = wush_qs[wo];
            s_wudm[lr][lk] = wush_dm[wo];
            if (gtok < B) {
                size_t xo = (size_t)gtok * 64 + kb_idx;
                int4 v0 = ((const int4*)(x_qs + xo * 8))[0];
                int4 v1 = ((const int4*)(x_qs + xo * 8))[1];
                s_xqs[lk][0][lr] = v0.x; s_xqs[lk][1][lr] = v0.y;
                s_xqs[lk][2][lr] = v0.z; s_xqs[lk][3][lr] = v0.w;
                s_xqs[lk][4][lr] = v1.x; s_xqs[lk][5][lr] = v1.y;
                s_xqs[lk][6][lr] = v1.z; s_xqs[lk][7][lr] = v1.w;
                s_xds[lk][lr] = x_ds[xo];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_xqs[lk][i][lr] = 0;
                s_xds[lk][lr] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            int x0 = s_xqs[kk][0][m_sub], x1 = s_xqs[kk][1][m_sub], x2 = s_xqs[kk][2][m_sub], x3 = s_xqs[kk][3][m_sub];
            int x4 = s_xqs[kk][4][m_sub], x5 = s_xqs[kk][5][m_sub], x6 = s_xqs[kk][6][m_sub], x7 = s_xqs[kk][7][m_sub];
            float2 xf = __half22float2(s_xds[kk][m_sub]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int rloc = r_sub + ri * 8;
                uint4 wqg = s_wgqs[rloc][kk];
                float2 gf = __half22float2(s_wgdm[rloc][kk]);
                uint4 wqu = s_wuqs[rloc][kk];
                float2 uf = __half22float2(s_wudm[rloc][kk]);
                int dg = 0, du = 0;
                dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu,        x0, dg, false);
                dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, x4, dg, false);
                dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu,        x1, dg, false);
                dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, x5, dg, false);
                dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu,        x2, dg, false);
                dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, x6, dg, false);
                dg = __builtin_amdgcn_sdot4(wqg.w & 0x0F0F0F0Fu,        x3, dg, false);
                dg = __builtin_amdgcn_sdot4((wqg.w >> 4) & 0x0F0F0F0Fu, x7, dg, false);

                du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu,        x0, du, false);
                du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, x4, du, false);
                du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu,        x1, du, false);
                du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, x5, du, false);
                du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu,        x2, du, false);
                du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, x6, du, false);
                du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu,        x3, du, false);
                du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, x7, du, false);

                acc_g[ri] += gf.x * xf.x * (float)dg + gf.y * xf.y;
                acc_u[ri] += uf.x * xf.x * (float)du + uf.y * xf.y;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        s_mid[m_sub][r_sub + ri * 8] = fast_silu_pt(acc_g[ri]) * acc_u[ri];
    }
    __syncthreads();

    int g = tid >> 5;      // 0..7
    int lane32 = tid & 31; // 0..31
    #pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
        int lt = tp * 8 + g;
        int tok = tok_base + lt;
        if (tok < B) {
            int gb = tok * 16 + blockIdx.x;
            quantize_q8_32lanes_pt(s_mid[lt][lane32], lane32, out_sh_qs + gb * 8, out_sh_ds + gb);
        }
    }
}

// Shared Expert Down [2048, 512] -> inizializza moe_accum[B, 2048] (ZERO memset!)
// Grid: (64, ceil(B/64), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3)
void shexp_down_q4_batch(
    const uint4* __restrict__ wdsh_qs,
    const half2* __restrict__ wdsh_dm,
    const int*   __restrict__ sh_mid_qs,   // [B, 16 * 8]
    const half2* __restrict__ sh_mid_ds,   // [B, 16]
    const float* __restrict__ exp_weights, // [B, 9]
    float*       __restrict__ moe_accum,   // [B, 2048]
    int                       B
) {
    __shared__ uint4 s_wqs[32][4];
    __shared__ half2 s_wdm[32][4];
    __shared__ int   s_xqs[4][8][64];
    __shared__ half2 s_xds[4][64];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;

    int lr_w = tid >> 2;
    int lk_w = tid & 3;
    int lm_x = tid >> 2;
    int lk_x = tid & 3;
    int grow_load = row_base + lr_w;
    int gtok_load = tok_base + lm_x;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < 16; kb0 += 4) {
        if (tid < 128) {
            size_t wo = (size_t)grow_load * 16 + (kb0 + lk_w);
            s_wqs[lr_w][lk_w] = wdsh_qs[wo];
            s_wdm[lr_w][lk_w] = wdsh_dm[wo];
        }
        if (gtok_load < B) {
            size_t xo = (size_t)gtok_load * 16 + (kb0 + lk_x);
            int4 v0 = ((const int4*)(sh_mid_qs + xo * 8))[0];
            int4 v1 = ((const int4*)(sh_mid_qs + xo * 8))[1];
            s_xqs[lk_x][0][lm_x] = v0.x; s_xqs[lk_x][1][lm_x] = v0.y;
            s_xqs[lk_x][2][lm_x] = v0.z; s_xqs[lk_x][3][lm_x] = v0.w;
            s_xqs[lk_x][4][lm_x] = v1.x; s_xqs[lk_x][5][lm_x] = v1.y;
            s_xqs[lk_x][6][lm_x] = v1.z; s_xqs[lk_x][7][lm_x] = v1.w;
            s_xds[lk_x][lm_x] = sh_mid_ds[xo];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_xqs[lk_x][i][lm_x] = 0;
            s_xds[lk_x][lm_x] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            int a0 = s_xqs[lk][0][m_sub], a1 = s_xqs[lk][1][m_sub], a2 = s_xqs[lk][2][m_sub], a3 = s_xqs[lk][3][m_sub];
            int a4 = s_xqs[lk][4][m_sub], a5 = s_xqs[lk][5][m_sub], a6 = s_xqs[lk][6][m_sub], a7 = s_xqs[lk][7][m_sub];
            float2 xf0 = __half22float2(s_xds[lk][m_sub]);
            int m2 = m_sub + 32;
            int b0 = s_xqs[lk][0][m2], b1 = s_xqs[lk][1][m2], b2 = s_xqs[lk][2][m2], b3 = s_xqs[lk][3][m2];
            int b4 = s_xqs[lk][4][m2], b5 = s_xqs[lk][5][m2], b6 = s_xqs[lk][6][m2], b7 = s_xqs[lk][7][m2];
            float2 xf1 = __half22float2(s_xds[lk][m2]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = r_sub + ri * 8;
                uint4 wq = s_wqs[lr][lk];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int wx0 = wq.x & 0x0F0F0F0Fu, wx4 = (wq.x >> 4) & 0x0F0F0F0Fu;
                int wy1 = wq.y & 0x0F0F0F0Fu, wy5 = (wq.y >> 4) & 0x0F0F0F0Fu;
                int wz2 = wq.z & 0x0F0F0F0Fu, wz6 = (wq.z >> 4) & 0x0F0F0F0Fu;
                int ww3 = wq.w & 0x0F0F0F0Fu, ww7 = (wq.w >> 4) & 0x0F0F0F0Fu;

                int d0 = 0;
                d0 = __builtin_amdgcn_sdot4(wx0, a0, d0, false);
                d0 = __builtin_amdgcn_sdot4(wx4, a4, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy1, a1, d0, false);
                d0 = __builtin_amdgcn_sdot4(wy5, a5, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz2, a2, d0, false);
                d0 = __builtin_amdgcn_sdot4(wz6, a6, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww3, a3, d0, false);
                d0 = __builtin_amdgcn_sdot4(ww7, a7, d0, false);
                acc0[ri] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;

                int d1 = 0;
                d1 = __builtin_amdgcn_sdot4(wx0, b0, d1, false);
                d1 = __builtin_amdgcn_sdot4(wx4, b4, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy1, b1, d1, false);
                d1 = __builtin_amdgcn_sdot4(wy5, b5, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz2, b2, d1, false);
                d1 = __builtin_amdgcn_sdot4(wz6, b6, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww3, b3, d1, false);
                d1 = __builtin_amdgcn_sdot4(ww7, b7, d1, false);
                acc1[ri] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            }
        }
        __syncthreads();
    }

    int gtok0 = tok_base + m_sub;
    int gtok1 = gtok0 + 32;
    if (gtok0 < B) {
        float w0 = exp_weights[(size_t)gtok0 * 9 + 8];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            moe_accum[(size_t)gtok0 * 2048 + grow] = acc0[ri] * w0;
        }
    }
    if (gtok1 < B) {
        float w1 = exp_weights[(size_t)gtok1 * 9 + 8];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            moe_accum[(size_t)gtok1 * 2048 + grow] = acc1[ri] * w1;
        }
    }
}

// Routed-only MoE Down -> 32 rows/WG (Grid: (64, 256, 1)) -> 2x mid reuse, L2-resident moe_accum
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_accum_q4_batch(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const int*   __restrict__ mid_qs,
    const half2* __restrict__ mid_ds,
    const int*   __restrict__ exp_counts,
    const int*   __restrict__ exp_offsets,
    const int*   __restrict__ pair_tok,
    const float* __restrict__ pair_wt,
    float*       __restrict__ moe_accum   // [B, 2048]
) {
    int slot = blockIdx.y;
    int cnt = exp_counts[slot];
    if (cnt == 0) return;

    int base_pair = exp_offsets[slot];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int row0    = (blockIdx.x << 5) + (wave_id << 2) + sub_row;
    int row1    = row0 + 16;

    size_t off0 = ((size_t)slot * 2048 + row0) * 16 + b;
    uint4 wq0 = wd_qs[off0];
    float2 df0 = __half22float2(wd_dm[off0]);

    size_t off1 = ((size_t)slot * 2048 + row1) * 16 + b;
    uint4 wq1 = wd_qs[off1];
    float2 df1 = __half22float2(wd_dm[off1]);

    int a0 = wq0.x & 0x0F0F0F0Fu, a4 = (wq0.x >> 4) & 0x0F0F0F0Fu;
    int a1 = wq0.y & 0x0F0F0F0Fu, a5 = (wq0.y >> 4) & 0x0F0F0F0Fu;
    int a2 = wq0.z & 0x0F0F0F0Fu, a6 = (wq0.z >> 4) & 0x0F0F0F0Fu;
    int a3 = wq0.w & 0x0F0F0F0Fu, a7 = (wq0.w >> 4) & 0x0F0F0F0Fu;

    int c0 = wq1.x & 0x0F0F0F0Fu, c4 = (wq1.x >> 4) & 0x0F0F0F0Fu;
    int c1 = wq1.y & 0x0F0F0F0Fu, c5 = (wq1.y >> 4) & 0x0F0F0F0Fu;
    int c2 = wq1.z & 0x0F0F0F0Fu, c6 = (wq1.z >> 4) & 0x0F0F0F0Fu;
    int c3 = wq1.w & 0x0F0F0F0Fu, c7 = (wq1.w >> 4) & 0x0F0F0F0Fu;

    for (int k = 0; k < cnt; ++k) {
        int tok = pair_tok[base_pair + k];
        float w = pair_wt[base_pair + k];
        int mb = (base_pair + k) * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int m0 = mp[0], m1 = mp[1], m2 = mp[2], m3 = mp[3];
        int m4 = mp[4], m5 = mp[5], m6 = mp[6], m7 = mp[7];

        int d0 = 0, d1 = 0;
        d0 = __builtin_amdgcn_sdot4(a0, m0, d0, false);
        d0 = __builtin_amdgcn_sdot4(a4, m4, d0, false);
        d0 = __builtin_amdgcn_sdot4(a1, m1, d0, false);
        d0 = __builtin_amdgcn_sdot4(a5, m5, d0, false);
        d0 = __builtin_amdgcn_sdot4(a2, m2, d0, false);
        d0 = __builtin_amdgcn_sdot4(a6, m6, d0, false);
        d0 = __builtin_amdgcn_sdot4(a3, m3, d0, false);
        d0 = __builtin_amdgcn_sdot4(a7, m7, d0, false);

        d1 = __builtin_amdgcn_sdot4(c0, m0, d1, false);
        d1 = __builtin_amdgcn_sdot4(c4, m4, d1, false);
        d1 = __builtin_amdgcn_sdot4(c1, m1, d1, false);
        d1 = __builtin_amdgcn_sdot4(c5, m5, d1, false);
        d1 = __builtin_amdgcn_sdot4(c2, m2, d1, false);
        d1 = __builtin_amdgcn_sdot4(c6, m6, d1, false);
        d1 = __builtin_amdgcn_sdot4(c3, m3, d1, false);
        d1 = __builtin_amdgcn_sdot4(c7, m7, d1, false);

        float rs0 = row16_sum_dpp_pt(w * (df0.x * xf.x * (float)d0 + df0.y * xf.y));
        float rs1 = row16_sum_dpp_pt(w * (df1.x * xf.x * (float)d1 + df1.y * xf.y));
        if (b == 15) {
            float* dst = moe_accum + (size_t)tok * 2048;
            atomicAdd(dst + row0, rs0);
            atomicAdd(dst + row1, rs1);
        }
    }
}

// Grid: (8, B, 1), Block: (256, 1, 1) -> coalesced 4-stream HC broadcast add
extern "C" __global__ __launch_bounds__(256, 4)
void hc_accum_to_res_batch(
    const float* __restrict__ moe_accum, // [B, 2048]
    const float* __restrict__ inject,    // [B, 4]
    float*       __restrict__ res_hc     // [B, 8192]
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int tok = blockIdx.y;
    float v = moe_accum[(size_t)tok * 2048 + i];
    const float* inj = inject + (size_t)tok * 4;
    float* rh = res_hc + (size_t)tok * 8192 + i;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        rh[c * 2048] += v * (2.0f * fast_sigmoid_pt(inj[c]));
    }
}

// T10: Zero-Atomic HC Accumulate da [B, 8, 2048] + shexp moe_accum [B, 2048]
extern "C" __global__ __launch_bounds__(256, 4)
void hc_accum_to_res_batch_v2(
    const float* __restrict__ moe_accum,   // [B, 2048] (shexp)
    const float* __restrict__ moe_accum_8, // [B, 8, 2048] (routed 0..7)
    const float* __restrict__ inject,      // [B, 4]
    float*       __restrict__ res_hc       // [B, 8192]
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int tok = blockIdx.y;
    float v = moe_accum[(size_t)tok * 2048 + i];
    const float* m8 = moe_accum_8 + (size_t)tok * 8 * 2048 + i;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v += m8[(size_t)k * 2048];
    }
    const float* inj = inject + (size_t)tok * 4;
    float* rh = res_hc + (size_t)tok * 8192 + i;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        rh[c * 2048] += v * (2.0f * fast_sigmoid_pt(inj[c]));
    }
}

// ============================================================================
// Q5_MI50_SOA (dtype = 5) & IMRoPE Multimodal Prefill Kernels
// ============================================================================

__device__ __forceinline__ int q5_sdot4_regs_pt(
    uint4 wq, unsigned int qh,
    int x0, int x1, int x2, int x3, int x4, int x5, int x6, int x7
) {
    int dot = 0;
    unsigned int h0 = (((qh      ) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h4 = (((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h1 = (((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h5 = (((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h2 = (((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h6 = (((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h3 = (((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u;
    unsigned int h7 = (((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u;
    dot = __builtin_amdgcn_sdot4((int)((wq.x & 0x0F0F0F0Fu) | h0),        x0, dot, false);
    dot = __builtin_amdgcn_sdot4((int)(((wq.x >> 4) & 0x0F0F0F0Fu) | h4), x4, dot, false);
    dot = __builtin_amdgcn_sdot4((int)((wq.y & 0x0F0F0F0Fu) | h1),        x1, dot, false);
    dot = __builtin_amdgcn_sdot4((int)(((wq.y >> 4) & 0x0F0F0F0Fu) | h5), x5, dot, false);
    dot = __builtin_amdgcn_sdot4((int)((wq.z & 0x0F0F0F0Fu) | h2),        x2, dot, false);
    dot = __builtin_amdgcn_sdot4((int)(((wq.z >> 4) & 0x0F0F0F0Fu) | h6), x6, dot, false);
    dot = __builtin_amdgcn_sdot4((int)((wq.w & 0x0F0F0F0Fu) | h3),        x3, dot, false);
    dot = __builtin_amdgcn_sdot4((int)(((wq.w >> 4) & 0x0F0F0F0Fu) | h7), x7, dot, false);
    return dot;
}

// T05: Dequantizza 32 pesi Q5 (uint4 + qh) in 8 int32 packed INT8x4 una volta sola fuori dai loop K/token.
__device__ __forceinline__ void q5_unpack_i8_pt(uint4 wq, unsigned int qh, int out_w[8]) {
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

__device__ __forceinline__ int imrope_pos_pt(int pair, const int* tyx) {
    if ((pair % 3) == 1 && pair < 33) return tyx[1];
    if ((pair % 3) == 2 && pair < 30) return tyx[2];
    return tyx[0];
}

// T04: Pre-unpack Q5 -> int8x4 una sola volta in LDS durante il load tile (elimina 64x bitwise VALU per blocco).
__device__ __forceinline__ void q5_gemm_tiled64_core(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    int B, int rows, int k_blocks, int k_start, int k_end,
    bool row_major_lr,
    float acc0[4], float acc1[4]
) {
    __shared__ int   s_wi8[32][4][8];
    __shared__ half2 s_wdm[32][4];
    __shared__ int   s_xqs[4][8][64];
    __shared__ half2 s_xds[4][64];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;
    int lr_w = tid >> 2, lk_w = tid & 3;
    int lm_x = tid >> 2, lk_x = tid & 3;
    int grow_load = row_base + lr_w;
    int gtok_load = tok_base + lm_x;
    int r_sub = tid >> 5, m_sub = tid & 31;

    for (int i = 0; i < 4; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    for (int kb0 = k_start; kb0 < k_end; kb0 += 4) {
        int kb_rem = k_end - kb0;
        if (kb_rem > 4) kb_rem = 4;

        if (tid < 128) {
            int kb_idx = kb0 + lk_w;
            if (grow_load < rows && lk_w < kb_rem) {
                size_t wo = (size_t)grow_load * k_blocks + kb_idx;
                uint4 wq = w_qs[wo];
                unsigned int qh = w_qh[wo];
                s_wdm[lr_w][lk_w] = w_dm[wo];
                unsigned int h0 = (((qh      ) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h4 = (((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h1 = (((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h5 = (((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h2 = (((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h6 = (((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h3 = (((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u;
                unsigned int h7 = (((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u;
                s_wi8[lr_w][lk_w][0] = (int)((wq.x & 0x0F0F0F0Fu) | h0);
                s_wi8[lr_w][lk_w][1] = (int)((wq.y & 0x0F0F0F0Fu) | h1);
                s_wi8[lr_w][lk_w][2] = (int)((wq.z & 0x0F0F0F0Fu) | h2);
                s_wi8[lr_w][lk_w][3] = (int)((wq.w & 0x0F0F0F0Fu) | h3);
                s_wi8[lr_w][lk_w][4] = (int)(((wq.x >> 4) & 0x0F0F0F0Fu) | h4);
                s_wi8[lr_w][lk_w][5] = (int)(((wq.y >> 4) & 0x0F0F0F0Fu) | h5);
                s_wi8[lr_w][lk_w][6] = (int)(((wq.z >> 4) & 0x0F0F0F0Fu) | h6);
                s_wi8[lr_w][lk_w][7] = (int)(((wq.w >> 4) & 0x0F0F0F0Fu) | h7);
            } else {
                #pragma unroll
                for (int wi = 0; wi < 8; ++wi) s_wi8[lr_w][lk_w][wi] = 0;
                s_wdm[lr_w][lk_w] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        {
            int kb_idx = kb0 + lk_x;
            if (gtok_load < B && lk_x < kb_rem) {
                size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
                int4 v0 = ((const int4*)(x_qs + xo * 8))[0];
                int4 v1 = ((const int4*)(x_qs + xo * 8))[1];
                s_xqs[lk_x][0][lm_x] = v0.x; s_xqs[lk_x][1][lm_x] = v0.y;
                s_xqs[lk_x][2][lm_x] = v0.z; s_xqs[lk_x][3][lm_x] = v0.w;
                s_xqs[lk_x][4][lm_x] = v1.x; s_xqs[lk_x][5][lm_x] = v1.y;
                s_xqs[lk_x][6][lm_x] = v1.z; s_xqs[lk_x][7][lm_x] = v1.w;
                s_xds[lk_x][lm_x] = x_ds[xo];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_xqs[lk_x][i][lm_x] = 0;
                s_xds[lk_x][lm_x] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            int a0 = s_xqs[lk][0][m_sub], a1 = s_xqs[lk][1][m_sub], a2 = s_xqs[lk][2][m_sub], a3 = s_xqs[lk][3][m_sub];
            int a4 = s_xqs[lk][4][m_sub], a5 = s_xqs[lk][5][m_sub], a6 = s_xqs[lk][6][m_sub], a7 = s_xqs[lk][7][m_sub];
            float2 xf0 = __half22float2(s_xds[lk][m_sub]);
            int m2 = m_sub + 32;
            int b0 = s_xqs[lk][0][m2], b1 = s_xqs[lk][1][m2], b2 = s_xqs[lk][2][m2], b3 = s_xqs[lk][3][m2];
            int b4 = s_xqs[lk][4][m2], b5 = s_xqs[lk][5][m2], b6 = s_xqs[lk][6][m2], b7 = s_xqs[lk][7][m2];
            float2 xf1 = __half22float2(s_xds[lk][m2]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int lr = row_major_lr ? (r_sub * 4 + ri) : (r_sub + ri * 8);
                const int* wp = s_wi8[lr][lk];
                int w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
                int w4 = wp[4], w5 = wp[5], w6 = wp[6], w7 = wp[7];
                float2 wf = __half22float2(s_wdm[lr][lk]);
                int d0 = 0;
                d0 = __builtin_amdgcn_sdot4(w0, a0, d0, false);
                d0 = __builtin_amdgcn_sdot4(w4, a4, d0, false);
                d0 = __builtin_amdgcn_sdot4(w1, a1, d0, false);
                d0 = __builtin_amdgcn_sdot4(w5, a5, d0, false);
                d0 = __builtin_amdgcn_sdot4(w2, a2, d0, false);
                d0 = __builtin_amdgcn_sdot4(w6, a6, d0, false);
                d0 = __builtin_amdgcn_sdot4(w3, a3, d0, false);
                d0 = __builtin_amdgcn_sdot4(w7, a7, d0, false);
                int d1 = 0;
                d1 = __builtin_amdgcn_sdot4(w0, b0, d1, false);
                d1 = __builtin_amdgcn_sdot4(w4, b4, d1, false);
                d1 = __builtin_amdgcn_sdot4(w1, b1, d1, false);
                d1 = __builtin_amdgcn_sdot4(w5, b5, d1, false);
                d1 = __builtin_amdgcn_sdot4(w2, b2, d1, false);
                d1 = __builtin_amdgcn_sdot4(w6, b6, d1, false);
                d1 = __builtin_amdgcn_sdot4(w3, b3, d1, false);
                d1 = __builtin_amdgcn_sdot4(w7, b7, d1, false);
                acc0[ri] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;
                acc1[ri] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void hc_up_mix_q5_tiled64(
    const uint4*        __restrict__ w_up_qs,
    const unsigned int* __restrict__ w_up_qh,
    const half2*        __restrict__ w_up_dm,
    const int*          __restrict__ silu_qs,
    const half2*        __restrict__ silu_ds,
    const float*        __restrict__ xn,
    float*              __restrict__ out_f32,
    int                              B
) {
    float acc0[4], acc1[4];
    q5_gemm_tiled64_core(w_up_qs, w_up_qh, w_up_dm, silu_qs, silu_ds, B, 8192, 8, 0, 8, true, acc0, acc1);

    int tid = threadIdx.x;
    int r_sub = tid >> 5, m_sub = tid & 31;
    int gi = blockIdx.x * 8 + r_sub;
    int gtok0 = blockIdx.y * 64 + m_sub;
    if (gtok0 < B) {
        const float* xnt = xn + (size_t)gtok0 * 8192 + gi;
        out_f32[(size_t)gtok0 * 2048 + gi] = 0.25f * (
            xnt[0 * 2048] * fast_sigmoid_pt(acc0[0]) +
            xnt[1 * 2048] * fast_sigmoid_pt(acc0[1]) +
            xnt[2 * 2048] * fast_sigmoid_pt(acc0[2]) +
            xnt[3 * 2048] * fast_sigmoid_pt(acc0[3])
        );
    }
    int gtok1 = gtok0 + 32;
    if (gtok1 < B) {
        const float* xnt = xn + (size_t)gtok1 * 8192 + gi;
        out_f32[(size_t)gtok1 * 2048 + gi] = 0.25f * (
            xnt[0 * 2048] * fast_sigmoid_pt(acc1[0]) +
            xnt[1 * 2048] * fast_sigmoid_pt(acc1[1]) +
            xnt[2 * 2048] * fast_sigmoid_pt(acc1[2]) +
            xnt[3 * 2048] * fast_sigmoid_pt(acc1[3])
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemm_tiled64_sdot4(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    float*              __restrict__ y,
    int B, int rows, int k_blocks, int split_k
) {
    int kz = blockIdx.z;
    int k_chunk = (k_blocks + split_k - 1) / split_k;
    int k_start = kz * k_chunk;
    int k_end = k_start + k_chunk;
    if (k_end > k_blocks) k_end = k_blocks;
    if (k_start >= k_end) return;

    float acc0[4], acc1[4];
    q5_gemm_tiled64_core(w_qs, w_qh, w_dm, x_qs, x_ds, B, rows, k_blocks, k_start, k_end, false, acc0, acc1);

    int tid = threadIdx.x;
    int r_sub = tid >> 5, m_sub = tid & 31;
    int row_base = blockIdx.x * 32;
    int gtok0 = blockIdx.y * 64 + m_sub;
    int gtok1 = gtok0 + 32;
    if (split_k == 1) {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok0 * rows + grow] = acc0[ri];
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) y[(size_t)gtok1 * rows + grow] = acc1[ri];
            }
        }
    } else {
        if (gtok0 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok0 * rows + grow], acc0[ri]);
            }
        }
        if (gtok1 < B) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_sub + ri * 8;
                if (grow < rows) atomicAdd(&y[(size_t)gtok1 * rows + grow], acc1[ri]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemm_tiled64_sdot4_hc(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const float*        __restrict__ inject,
    float*              __restrict__ res_hc,
    int B, int rows, int k_blocks
) {
    float acc0[4], acc1[4];
    q5_gemm_tiled64_core(w_qs, w_qh, w_dm, x_qs, x_ds, B, rows, k_blocks, 0, k_blocks, false, acc0, acc1);

    int tid = threadIdx.x;
    int r_sub = tid >> 5, m_sub = tid & 31;
    int row_base = blockIdx.x * 32;
    int gtok0 = blockIdx.y * 64 + m_sub;
    if (gtok0 < B) {
        float* rh = res_hc + (size_t)gtok0 * 8192;
        float i0 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok0 * 4 + 0]);
        float i1 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok0 * 4 + 1]);
        float i2 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok0 * 4 + 2]);
        float i3 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok0 * 4 + 3]);
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc0[ri];
                rh[0 * 2048 + grow] += v * i0;
                rh[1 * 2048 + grow] += v * i1;
                rh[2 * 2048 + grow] += v * i2;
                rh[3 * 2048 + grow] += v * i3;
            }
        }
    }
    int gtok1 = gtok0 + 32;
    if (gtok1 < B) {
        float* rh = res_hc + (size_t)gtok1 * 8192;
        float i0 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok1 * 4 + 0]);
        float i1 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok1 * 4 + 1]);
        float i2 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok1 * 4 + 2]);
        float i3 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok1 * 4 + 3]);
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc1[ri];
                rh[0 * 2048 + grow] += v * i0;
                rh[1 * 2048 + grow] += v * i1;
                rh[2 * 2048 + grow] += v * i2;
                rh[3 * 2048 + grow] += v * i3;
            }
        }
    }
}

// T10: Q5 64x64 Tiled GEMM core (4 rows x 4 tokens = 16 outputs/thread, 100% coalesced int4 ds_read_b128, 3 WGs/CU)
__device__ __forceinline__ void q5_gemm_tiled64x64_core(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    int B, int rows, int k_blocks, int k_start, int k_end,
    float acc[4][4]
) {
    __shared__ int4  s_wi8[4][2][64]; // 8192 B (0..3 in [0], 4..7 in [1])
    __shared__ half2 s_wdm[4][64];    // 1024 B
    __shared__ int4  s_xqs[4][2][64]; // 8192 B
    __shared__ half2 s_xds[4][64];    //  512 B

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;
    int l_id = tid >> 2;
    int lk_ld = tid & 3;
    int grow_load = row_base + l_id;
    int gtok_load = tok_base + l_id;

    int r_g = tid >> 4; // 0..15
    int m_g = tid & 15; // 0..15

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            acc[ri][mi] = 0.0f;

    uint4 wq_cur = make_uint4(0, 0, 0, 0);
    unsigned int qh_cur = 0u;
    half2 wdm_cur = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    if (k_start < k_end && grow_load < rows && (k_start + lk_ld) < k_end) {
        size_t wo0 = (size_t)grow_load * k_blocks + (k_start + lk_ld);
        wq_cur = w_qs[wo0];
        qh_cur = w_qh[wo0];
        wdm_cur = w_dm[wo0];
    }

    for (int kb0 = k_start; kb0 < k_end; kb0 += 4) {
        int kb_idx = kb0 + lk_ld;
        if (grow_load < rows && kb_idx < k_end) {
            uint4 wq = wq_cur;
            unsigned int qh = qh_cur;
            s_wdm[lk_ld][l_id] = wdm_cur;
            unsigned int h0 = (((qh      ) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h4 = (((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h1 = (((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h5 = (((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h2 = (((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h6 = (((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h3 = (((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u;
            unsigned int h7 = (((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u;
            s_wi8[lk_ld][0][l_id] = make_int4(
                (int)((wq.x & 0x0F0F0F0Fu) | h0),
                (int)((wq.y & 0x0F0F0F0Fu) | h1),
                (int)((wq.z & 0x0F0F0F0Fu) | h2),
                (int)((wq.w & 0x0F0F0F0Fu) | h3)
            );
            s_wi8[lk_ld][1][l_id] = make_int4(
                (int)(((wq.x >> 4) & 0x0F0F0F0Fu) | h4),
                (int)(((wq.y >> 4) & 0x0F0F0F0Fu) | h5),
                (int)(((wq.z >> 4) & 0x0F0F0F0Fu) | h6),
                (int)(((wq.w >> 4) & 0x0F0F0F0Fu) | h7)
            );
        } else {
            s_wi8[lk_ld][0][l_id] = make_int4(0, 0, 0, 0);
            s_wi8[lk_ld][1][l_id] = make_int4(0, 0, 0, 0);
            s_wdm[lk_ld][l_id] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        if (gtok_load < B && kb_idx < k_end) {
            size_t xo = (size_t)gtok_load * k_blocks + kb_idx;
            s_xqs[lk_ld][0][l_id] = ((const int4*)(x_qs + xo * 8))[0];
            s_xqs[lk_ld][1][l_id] = ((const int4*)(x_qs + xo * 8))[1];
            s_xds[lk_ld][l_id] = x_ds[xo];
        } else {
            s_xqs[lk_ld][0][l_id] = make_int4(0, 0, 0, 0);
            s_xqs[lk_ld][1][l_id] = make_int4(0, 0, 0, 0);
            s_xds[lk_ld][l_id] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

        int kb_nxt = kb0 + 4 + lk_ld;
        if (grow_load < rows && kb_nxt < k_end) {
            size_t wn = (size_t)grow_load * k_blocks + kb_nxt;
            wq_cur = w_qs[wn];
            qh_cur = w_qh[wn];
            wdm_cur = w_dm[wn];
        }

        #pragma unroll 1
        for (int lk = 0; lk < 4; ++lk) {
            {
                int4 x0 = s_xqs[lk][0][m_g],      x1 = s_xqs[lk][1][m_g];
                float2 xf0 = __half22float2(s_xds[lk][m_g]);
                int4 y0 = s_xqs[lk][0][m_g + 16], y1 = s_xqs[lk][1][m_g + 16];
                float2 xf1 = __half22float2(s_xds[lk][m_g + 16]);
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int rL = r_g + ri * 16;
                    int4 w0 = s_wi8[lk][0][rL], w1 = s_wi8[lk][1][rL];
                    float2 wf = __half22float2(s_wdm[lk][rL]);
                    int d0 = 0;
                    d0 = __builtin_amdgcn_sdot4(w0.x, x0.x, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w1.x, x1.x, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w0.y, x0.y, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w1.y, x1.y, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w0.z, x0.z, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w1.z, x1.z, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w0.w, x0.w, d0, false);
                    d0 = __builtin_amdgcn_sdot4(w1.w, x1.w, d0, false);
                    int d1 = 0;
                    d1 = __builtin_amdgcn_sdot4(w0.x, y0.x, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w1.x, y1.x, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w0.y, y0.y, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w1.y, y1.y, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w0.z, y0.z, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w1.z, y1.z, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w0.w, y0.w, d1, false);
                    d1 = __builtin_amdgcn_sdot4(w1.w, y1.w, d1, false);
                    acc[ri][0] += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;
                    acc[ri][1] += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int4 x2 = s_xqs[lk][0][m_g + 32], x3 = s_xqs[lk][1][m_g + 32];
                float2 xf2 = __half22float2(s_xds[lk][m_g + 32]);
                int4 y2 = s_xqs[lk][0][m_g + 48], y3 = s_xqs[lk][1][m_g + 48];
                float2 xf3 = __half22float2(s_xds[lk][m_g + 48]);
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int rL = r_g + ri * 16;
                    int4 w0 = s_wi8[lk][0][rL], w1 = s_wi8[lk][1][rL];
                    float2 wf = __half22float2(s_wdm[lk][rL]);
                    int d2 = 0;
                    d2 = __builtin_amdgcn_sdot4(w0.x, x2.x, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w1.x, x3.x, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w0.y, x2.y, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w1.y, x3.y, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w0.z, x2.z, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w1.z, x3.z, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w0.w, x2.w, d2, false);
                    d2 = __builtin_amdgcn_sdot4(w1.w, x3.w, d2, false);
                    int d3 = 0;
                    d3 = __builtin_amdgcn_sdot4(w0.x, y2.x, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w1.x, y3.x, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w0.y, y2.y, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w1.y, y3.y, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w0.z, y2.z, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w1.z, y3.z, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w0.w, y2.w, d3, false);
                    d3 = __builtin_amdgcn_sdot4(w1.w, y3.w, d3, false);
                    acc[ri][2] += wf.x * xf2.x * (float)d2 + wf.y * xf2.y;
                    acc[ri][3] += wf.x * xf3.x * (float)d3 + wf.y * xf3.y;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemm_tiled64x64_sdot4(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    float*              __restrict__ y,
    int B, int rows, int k_blocks, int split_k
) {
    int kz = blockIdx.z;
    int k_chunk = (k_blocks + split_k - 1) / split_k;
    int k_start = kz * k_chunk;
    int k_end = k_start + k_chunk;
    if (k_end > k_blocks) k_end = k_blocks;
    if (k_start >= k_end) return;

    float acc[4][4];
    q5_gemm_tiled64x64_core(w_qs, w_qh, w_dm, x_qs, x_ds, B, rows, k_blocks, k_start, k_end, acc);

    int tid = threadIdx.x;
    int r_g = tid >> 4;
    int m_g = tid & 15;
    int row_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;

    if (split_k == 1) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int gtok = tok_base + m_g + mi * 16;
            if (gtok < B) {
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int grow = row_base + r_g + ri * 16;
                    if (grow < rows) y[(size_t)gtok * rows + grow] = acc[ri][mi];
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int gtok = tok_base + m_g + mi * 16;
            if (gtok < B) {
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int grow = row_base + r_g + ri * 16;
                    if (grow < rows) atomicAdd(&y[(size_t)gtok * rows + grow], acc[ri][mi]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void q5_soa_gemm_tiled64x64_sdot4_hc(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const float*        __restrict__ inject,
    float*              __restrict__ res_hc,
    int B, int rows, int k_blocks
) {
    float acc[4][4];
    q5_gemm_tiled64x64_core(w_qs, w_qh, w_dm, x_qs, x_ds, B, rows, k_blocks, 0, k_blocks, acc);

    int tid = threadIdx.x;
    int r_g = tid >> 4;
    int m_g = tid & 15;
    int row_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int gtok = tok_base + m_g + mi * 16;
        if (gtok < B) {
            float* rh = res_hc + (size_t)gtok * 8192;
            float i0 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok * 4 + 0]);
            float i1 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok * 4 + 1]);
            float i2 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok * 4 + 2]);
            float i3 = 2.0f * fast_sigmoid_pt(inject[(size_t)gtok * 4 + 3]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int grow = row_base + r_g + ri * 16;
                if (grow < rows) {
                    float v = acc[ri][mi];
                    rh[0 * 2048 + grow] += v * i0;
                    rh[1 * 2048 + grow] += v * i1;
                    rh[2 * 2048 + grow] += v * i2;
                    rh[3 * 2048 + grow] += v * i3;
                }
            }
        }
    }
}

// T05: Shared Expert Gate+Up con pre-unpack parallelo Gate (tid<128) e Up (tid>=128) in LDS int8x4.
extern "C" __global__ __launch_bounds__(256, 3)
void shexp_gate_up_swiglu_q5_batch(
    const uint4*        __restrict__ wgsh_qs,
    const unsigned int* __restrict__ wgsh_qh,
    const half2*        __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs,
    const unsigned int* __restrict__ wush_qh,
    const half2*        __restrict__ wush_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    int                              B,
    int*                __restrict__ out_sh_qs,
    half2*              __restrict__ out_sh_ds
) {
    __shared__ int   s_wgi8[32][4][8];
    __shared__ int   s_wui8[32][4][8];
    __shared__ half2 s_wgdm[32][4], s_wudm[32][4];
    __shared__ int   s_xqs[4][8][32];
    __shared__ half2 s_xds[4][32];
    __shared__ float s_mid[32][33];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 32;
    int lr = (tid & 127) >> 2, lk = tid & 3;
    int grow = row_base + lr;
    int gtok = tok_base + lr;
    int r_sub = tid >> 5, m_sub = tid & 31;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = 0; kb0 < 64; kb0 += 4) {
        int kb_idx = kb0 + lk;
        size_t wo = (size_t)grow * 64 + kb_idx;
        if (tid < 128) {
            int wg[8];
            q5_unpack_i8_pt(wgsh_qs[wo], wgsh_qh[wo], wg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_wgi8[lr][lk][i] = wg[i];
            s_wgdm[lr][lk] = wgsh_dm[wo];
            if (gtok < B) {
                size_t xo = (size_t)gtok * 64 + kb_idx;
                int4 v0 = ((const int4*)(x_qs + xo * 8))[0];
                int4 v1 = ((const int4*)(x_qs + xo * 8))[1];
                s_xqs[lk][0][lr] = v0.x; s_xqs[lk][1][lr] = v0.y;
                s_xqs[lk][2][lr] = v0.z; s_xqs[lk][3][lr] = v0.w;
                s_xqs[lk][4][lr] = v1.x; s_xqs[lk][5][lr] = v1.y;
                s_xqs[lk][6][lr] = v1.z; s_xqs[lk][7][lr] = v1.w;
                s_xds[lk][lr] = x_ds[xo];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_xqs[lk][i][lr] = 0;
                s_xds[lk][lr] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            }
        } else {
            int wu[8];
            q5_unpack_i8_pt(wush_qs[wo], wush_qh[wo], wu);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_wui8[lr][lk][i] = wu[i];
            s_wudm[lr][lk] = wush_dm[wo];
        }
        __syncthreads();

        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            int x0 = s_xqs[kk][0][m_sub], x1 = s_xqs[kk][1][m_sub], x2 = s_xqs[kk][2][m_sub], x3 = s_xqs[kk][3][m_sub];
            int x4 = s_xqs[kk][4][m_sub], x5 = s_xqs[kk][5][m_sub], x6 = s_xqs[kk][6][m_sub], x7 = s_xqs[kk][7][m_sub];
            float2 xf = __half22float2(s_xds[kk][m_sub]);
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int rloc = r_sub + ri * 8;
                float2 gf = __half22float2(s_wgdm[rloc][kk]);
                float2 uf = __half22float2(s_wudm[rloc][kk]);
                const int* wgp = s_wgi8[rloc][kk];
                const int* wup = s_wui8[rloc][kk];
                int dg = 0;
                dg = __builtin_amdgcn_sdot4(wgp[0], x0, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[4], x4, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[1], x1, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[5], x5, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[2], x2, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[6], x6, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[3], x3, dg, false);
                dg = __builtin_amdgcn_sdot4(wgp[7], x7, dg, false);
                int du = 0;
                du = __builtin_amdgcn_sdot4(wup[0], x0, du, false);
                du = __builtin_amdgcn_sdot4(wup[4], x4, du, false);
                du = __builtin_amdgcn_sdot4(wup[1], x1, du, false);
                du = __builtin_amdgcn_sdot4(wup[5], x5, du, false);
                du = __builtin_amdgcn_sdot4(wup[2], x2, du, false);
                du = __builtin_amdgcn_sdot4(wup[6], x6, du, false);
                du = __builtin_amdgcn_sdot4(wup[3], x3, du, false);
                du = __builtin_amdgcn_sdot4(wup[7], x7, du, false);
                acc_g[ri] += gf.x * xf.x * (float)dg + gf.y * xf.y;
                acc_u[ri] += uf.x * xf.x * (float)du + uf.y * xf.y;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        s_mid[m_sub][r_sub + ri * 8] = fast_silu_pt(acc_g[ri]) * acc_u[ri];
    }
    __syncthreads();

    int g_base = tid >> 5, lane32 = tid & 31;
    for (int g = g_base; g < 32; g += 8) {
        int gt = tok_base + g;
        if (gt < B) {
            int gb = gt * 16 + blockIdx.x;
            quantize_q8_32lanes_pt(s_mid[g][lane32], lane32, out_sh_qs + gb * 8, out_sh_ds + gb);
        }
    }
}

// T06C Fix: MoE Gate+Up Q5 con K-tiling in LDS da 8 token (0 spill, 8x riuso pesi, 0 bank conflict).
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q5_batch(
    const uint4*        __restrict__ wg_qs,
    const unsigned int* __restrict__ wg_qh,
    const half2*        __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs,
    const unsigned int* __restrict__ wu_qh,
    const half2*        __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs,
    const unsigned int* __restrict__ wgsh_qh,
    const half2*        __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs,
    const unsigned int* __restrict__ wush_qh,
    const half2*        __restrict__ wush_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    int                              B,
    int*                __restrict__ out_mid_qs,
    half2*              __restrict__ out_mid_ds,
    int*                __restrict__ out_sh_mid_qs,
    half2*              __restrict__ out_sh_mid_ds
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt == 0) return;

    // Tile K da 13 token (~31.7 KB LDS < 32 KB -> 2 WG/CU): riduce del 38% le riletture dei pesi MoE Gate+Up in HBM2
    __shared__ int   s_xqs[13][8][64];
    __shared__ half2 s_xds[13][64];
    __shared__ float s_mid[13][33];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int b = lane_id;
    int base_row = blockIdx.x << 5;
    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;

    size_t base_off = (slot < 256)
        ? ((size_t)slot * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4*        bg_qs = (slot < 256) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const unsigned int* bg_qh = (slot < 256) ? (wg_qh + base_off) : (wgsh_qh + base_off);
    const half2*        bg_dm = (slot < 256) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4*        bu_qs = (slot < 256) ? (wu_qs + base_off) : (wush_qs + base_off);
    const unsigned int* bu_qh = (slot < 256) ? (wu_qh + base_off) : (wush_qh + base_off);
    const half2*        bu_dm = (slot < 256) ? (wu_dm + base_off) : (wush_dm + base_off);

    for (int k0 = 0; k0 < cnt; k0 += 13) {
        int k_rem = cnt - k0;
        if (k_rem > 13) k_rem = 13;

        for (int kt = wave_id; kt < k_rem; kt += 4) {
            int tok = (slot < 256) ? pair_tok[base_pair + k0 + kt] : (k0 + kt);
            int xb = tok * 64 + b;
            int4 v0 = ((const int4*)(x_qs + xb * 8))[0];
            int4 v1 = ((const int4*)(x_qs + xb * 8))[1];
            s_xqs[kt][0][b] = v0.x; s_xqs[kt][1][b] = v0.y;
            s_xqs[kt][2][b] = v0.z; s_xqs[kt][3][b] = v0.w;
            s_xqs[kt][4][b] = v1.x; s_xqs[kt][5][b] = v1.y;
            s_xqs[kt][6][b] = v1.z; s_xqs[kt][7][b] = v1.w;
            s_xds[kt][b] = x_ds[xb];
        }
        __syncthreads();

        for (int it = 0; it < 8; ++it) {
            int r_loc = (it << 2) + wave_id;
            size_t roff = (size_t)r_loc * 64;
            int wg[8], wu[8];
            q5_unpack_i8_pt(bg_qs[roff], bg_qh[roff], wg);
            float2 gf = __half22float2(bg_dm[roff]);
            q5_unpack_i8_pt(bu_qs[roff], bu_qh[roff], wu);
            float2 uf = __half22float2(bu_dm[roff]);

            for (int kt = 0; kt < k_rem; ++kt) {
                int x0 = s_xqs[kt][0][b], x1 = s_xqs[kt][1][b], x2 = s_xqs[kt][2][b], x3 = s_xqs[kt][3][b];
                int x4 = s_xqs[kt][4][b], x5 = s_xqs[kt][5][b], x6 = s_xqs[kt][6][b], x7 = s_xqs[kt][7][b];
                float2 txf = __half22float2(s_xds[kt][b]);
                int dg = 0;
                dg = __builtin_amdgcn_sdot4(wg[0], x0, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[4], x4, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[1], x1, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[5], x5, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[2], x2, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[6], x6, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[3], x3, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[7], x7, dg, false);
                int du = 0;
                du = __builtin_amdgcn_sdot4(wu[0], x0, du, false);
                du = __builtin_amdgcn_sdot4(wu[4], x4, du, false);
                du = __builtin_amdgcn_sdot4(wu[1], x1, du, false);
                du = __builtin_amdgcn_sdot4(wu[5], x5, du, false);
                du = __builtin_amdgcn_sdot4(wu[2], x2, du, false);
                du = __builtin_amdgcn_sdot4(wu[6], x6, du, false);
                du = __builtin_amdgcn_sdot4(wu[3], x3, du, false);
                du = __builtin_amdgcn_sdot4(wu[7], x7, du, false);
                float gs = wave64_sum_dpp_pt(gf.x * txf.x * (float)dg + gf.y * txf.y);
                float us = wave64_sum_dpp_pt(uf.x * txf.x * (float)du + uf.y * txf.y);
                if (lane_id == 0) s_mid[kt][r_loc] = fast_silu_pt(gs) * us;
            }
        }
        __syncthreads();

        for (int g = tid >> 5; g < k_rem; g += 8) {
            int lane32 = tid & 31;
            int out_slot = (slot < 256) ? (base_pair + k0 + g) : (k0 + g);
            int gb = out_slot * 16 + blockIdx.x;
            int* oqs = (slot < 256) ? out_mid_qs : out_sh_mid_qs;
            half2* ods = (slot < 256) ? out_mid_ds : out_sh_mid_ds;
            quantize_q8_32lanes_pt(s_mid[g][lane32], lane32, oqs + gb * 8, ods + gb);
        }
        __syncthreads();
    }
}

// T10.2: MoE Gate+Up Q5 2D LDS INT8x4 Zero-DPP Zero-Spill (M=32, N=16, BK=4, 11.4 KB LDS -> 3 WGs/CU)
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q5_batch_v2(
    const uint4*        __restrict__ wg_qs,
    const unsigned int* __restrict__ wg_qh,
    const half2*        __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs,
    const unsigned int* __restrict__ wu_qh,
    const half2*        __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs,
    const unsigned int* __restrict__ wgsh_qh,
    const half2*        __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs,
    const unsigned int* __restrict__ wush_qh,
    const half2*        __restrict__ wush_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    int                              B,
    int*                __restrict__ out_mid_qs,
    half2*              __restrict__ out_mid_ds,
    int*                __restrict__ out_sh_mid_qs,
    half2*              __restrict__ out_sh_mid_ds
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt == 0) return;

    __shared__ union {
        struct {
            int   s_wgi8[4][32][8]; // 4096 B
            int   s_wui8[4][32][8]; // 4096 B
            half2 s_wgdm[4][32];    // 512 B
            half2 s_wudm[4][32];    // 512 B
            int   s_xqs[4][8][16];  // 2048 B
            half2 s_xds[4][16];     // 128 B
        } g;
        float s_mid[16][33];        // 2112 B
    } lds;

    int tid = threadIdx.x;
    int base_row = blockIdx.x << 5;
    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;

    size_t base_off = (slot < 256)
        ? ((size_t)slot * 512 + base_row) * 64
        : (size_t)base_row * 64;
    const uint4*        bg_qs = (slot < 256) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const unsigned int* bg_qh = (slot < 256) ? (wg_qh + base_off) : (wgsh_qh + base_off);
    const half2*        bg_dm = (slot < 256) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4*        bu_qs = (slot < 256) ? (wu_qs + base_off) : (wush_qs + base_off);
    const unsigned int* bu_qh = (slot < 256) ? (wu_qh + base_off) : (wush_qh + base_off);
    const half2*        bu_dm = (slot < 256) ? (wu_dm + base_off) : (wush_dm + base_off);

    int lw = tid & 3;
    int rw = (tid & 127) >> 2;
    int m_t = tid & 15;
    int r0 = tid >> 4;
    int r1 = r0 + 16;

    for (int k0 = 0; k0 < cnt; k0 += 16) {
        int k_rem = cnt - k0;
        if (k_rem > 16) k_rem = 16;

        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;

        for (int kb0 = 0; kb0 < 64; kb0 += 4) {
            size_t wo = (size_t)rw * 64 + kb0 + lw;
            if (tid < 128) {
                int wg[8];
                q5_unpack_i8_pt(bg_qs[wo], bg_qh[wo], wg);
                *(int4*)(&lds.g.s_wgi8[lw][rw][0]) = *(const int4*)(&wg[0]);
                *(int4*)(&lds.g.s_wgi8[lw][rw][4]) = *(const int4*)(&wg[4]);
                lds.g.s_wgdm[lw][rw] = bg_dm[wo];

                if (tid < 64) {
                    int tx = tid >> 2;
                    int kx = tid & 3;
                    if (tx < k_rem) {
                        int tok = (slot < 256) ? pair_tok[base_pair + k0 + tx] : (k0 + tx);
                        int xb = tok * 64 + kb0 + kx;
                        int4 v0 = ((const int4*)(x_qs + xb * 8))[0];
                        int4 v1 = ((const int4*)(x_qs + xb * 8))[1];
                        lds.g.s_xqs[kx][0][tx] = v0.x; lds.g.s_xqs[kx][1][tx] = v0.y;
                        lds.g.s_xqs[kx][2][tx] = v0.z; lds.g.s_xqs[kx][3][tx] = v0.w;
                        lds.g.s_xqs[kx][4][tx] = v1.x; lds.g.s_xqs[kx][5][tx] = v1.y;
                        lds.g.s_xqs[kx][6][tx] = v1.z; lds.g.s_xqs[kx][7][tx] = v1.w;
                        lds.g.s_xds[kx][tx] = x_ds[xb];
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) lds.g.s_xqs[kx][i][tx] = 0;
                        lds.g.s_xds[kx][tx] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                    }
                }
            } else {
                int wu[8];
                q5_unpack_i8_pt(bu_qs[wo], bu_qh[wo], wu);
                *(int4*)(&lds.g.s_wui8[lw][rw][0]) = *(const int4*)(&wu[0]);
                *(int4*)(&lds.g.s_wui8[lw][rw][4]) = *(const int4*)(&wu[4]);
                lds.g.s_wudm[lw][rw] = bu_dm[wo];
            }
            __syncthreads();

            #pragma unroll 1
            for (int lk = 0; lk < 4; ++lk) {
                int x0 = lds.g.s_xqs[lk][0][m_t], x1 = lds.g.s_xqs[lk][1][m_t];
                int x2 = lds.g.s_xqs[lk][2][m_t], x3 = lds.g.s_xqs[lk][3][m_t];
                int x4 = lds.g.s_xqs[lk][4][m_t], x5 = lds.g.s_xqs[lk][5][m_t];
                int x6 = lds.g.s_xqs[lk][6][m_t], x7 = lds.g.s_xqs[lk][7][m_t];
                float2 xf = __half22float2(lds.g.s_xds[lk][m_t]);

                {
                    int4 w0 = *(const int4*)(&lds.g.s_wgi8[lk][r0][0]);
                    int4 w1 = *(const int4*)(&lds.g.s_wgi8[lk][r0][4]);
                    float2 gf = __half22float2(lds.g.s_wgdm[lk][r0]);
                    int dg = 0;
                    dg = __builtin_amdgcn_sdot4(w0.x, x0, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.x, x4, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.y, x1, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.y, x5, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.z, x2, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.z, x6, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.w, x3, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.w, x7, dg, false);
                    ag0 += gf.x * xf.x * (float)dg + gf.y * xf.y;
                }
                {
                    int4 w0 = *(const int4*)(&lds.g.s_wgi8[lk][r1][0]);
                    int4 w1 = *(const int4*)(&lds.g.s_wgi8[lk][r1][4]);
                    float2 gf = __half22float2(lds.g.s_wgdm[lk][r1]);
                    int dg = 0;
                    dg = __builtin_amdgcn_sdot4(w0.x, x0, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.x, x4, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.y, x1, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.y, x5, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.z, x2, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.z, x6, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.w, x3, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.w, x7, dg, false);
                    ag1 += gf.x * xf.x * (float)dg + gf.y * xf.y;
                }
                {
                    int4 w0 = *(const int4*)(&lds.g.s_wui8[lk][r0][0]);
                    int4 w1 = *(const int4*)(&lds.g.s_wui8[lk][r0][4]);
                    float2 uf = __half22float2(lds.g.s_wudm[lk][r0]);
                    int du = 0;
                    du = __builtin_amdgcn_sdot4(w0.x, x0, du, false);
                    du = __builtin_amdgcn_sdot4(w1.x, x4, du, false);
                    du = __builtin_amdgcn_sdot4(w0.y, x1, du, false);
                    du = __builtin_amdgcn_sdot4(w1.y, x5, du, false);
                    du = __builtin_amdgcn_sdot4(w0.z, x2, du, false);
                    du = __builtin_amdgcn_sdot4(w1.z, x6, du, false);
                    du = __builtin_amdgcn_sdot4(w0.w, x3, du, false);
                    du = __builtin_amdgcn_sdot4(w1.w, x7, du, false);
                    au0 += uf.x * xf.x * (float)du + uf.y * xf.y;
                }
                {
                    int4 w0 = *(const int4*)(&lds.g.s_wui8[lk][r1][0]);
                    int4 w1 = *(const int4*)(&lds.g.s_wui8[lk][r1][4]);
                    float2 uf = __half22float2(lds.g.s_wudm[lk][r1]);
                    int du = 0;
                    du = __builtin_amdgcn_sdot4(w0.x, x0, du, false);
                    du = __builtin_amdgcn_sdot4(w1.x, x4, du, false);
                    du = __builtin_amdgcn_sdot4(w0.y, x1, du, false);
                    du = __builtin_amdgcn_sdot4(w1.y, x5, du, false);
                    du = __builtin_amdgcn_sdot4(w0.z, x2, du, false);
                    du = __builtin_amdgcn_sdot4(w1.z, x6, du, false);
                    du = __builtin_amdgcn_sdot4(w0.w, x3, du, false);
                    du = __builtin_amdgcn_sdot4(w1.w, x7, du, false);
                    au1 += uf.x * xf.x * (float)du + uf.y * xf.y;
                }
            }
            __syncthreads();
        }

        if (m_t < k_rem) {
            lds.s_mid[m_t][r0] = fast_silu_pt(ag0) * au0;
            lds.s_mid[m_t][r1] = fast_silu_pt(ag1) * au1;
        }
        __syncthreads();

        int g0 = tid >> 5;
        int lane32 = tid & 31;
        for (int g = g0; g < k_rem; g += 8) {
            int out_slot = (slot < 256) ? (base_pair + k0 + g) : (k0 + g);
            int gb = out_slot * 16 + blockIdx.x;
            int* oqs = (slot < 256) ? out_mid_qs : out_sh_mid_qs;
            half2* ods = (slot < 256) ? out_mid_ds : out_sh_mid_ds;
            quantize_q8_32lanes_pt(lds.s_mid[g][lane32], lane32, oqs + gb * 8, ods + gb);
        }
        __syncthreads();
    }
}

// T10.2 v3: MoE Gate+Up Q5 2D LDS int4 Zero-DPP (M=32, N=32, BK=4, 13.3 KB LDS -> 3-4 WGs/CU, ZERO weight reload up to cnt=32!)
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q5_batch_v3(
    const uint4*        __restrict__ wg_qs,
    const unsigned int* __restrict__ wg_qh,
    const half2*        __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs,
    const unsigned int* __restrict__ wu_qh,
    const half2*        __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs,
    const unsigned int* __restrict__ wgsh_qh,
    const half2*        __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs,
    const unsigned int* __restrict__ wush_qh,
    const half2*        __restrict__ wush_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    int                              B,
    int*                __restrict__ out_mid_qs,
    half2*              __restrict__ out_mid_ds,
    int*                __restrict__ out_sh_mid_qs,
    half2*              __restrict__ out_sh_mid_ds
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt == 0) return;

    __shared__ union {
        struct {
            int4  s_wgi8[4][2][32]; // 4096 B
            int4  s_wui8[4][2][32]; // 4096 B
            half2 s_wgdm[4][32];    //  512 B
            half2 s_wudm[4][32];    //  512 B
            int4  s_xqs[4][2][32];  // 4096 B
            half2 s_xds[4][32];     //  256 B
        } g;
        float s_mid[32][33];        // 4224 B
    } lds;

    int tid = threadIdx.x;
    int base_row = blockIdx.x << 5;
    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;

    size_t base_off = (slot < 256)
        ? ((size_t)slot * 512 + base_row) * 64
        : (size_t)base_row * 64;
    const uint4*        bg_qs = (slot < 256) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const unsigned int* bg_qh = (slot < 256) ? (wg_qh + base_off) : (wgsh_qh + base_off);
    const half2*        bg_dm = (slot < 256) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4*        bu_qs = (slot < 256) ? (wu_qs + base_off) : (wush_qs + base_off);
    const unsigned int* bu_qh = (slot < 256) ? (wu_qh + base_off) : (wush_qh + base_off);
    const half2*        bu_dm = (slot < 256) ? (wu_dm + base_off) : (wush_dm + base_off);

    int lw = tid & 3;
    int rw = (tid & 127) >> 2;
    int m_t = tid & 31;
    int r_sub = tid >> 5; // 0..7 -> rows r_sub + ri*8 (ri=0..3)

    for (int k0 = 0; k0 < cnt; k0 += 32) {
        int k_rem = cnt - k0;
        if (k_rem > 32) k_rem = 32;

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        size_t wo0 = (size_t)rw * 64 + lw;
        uint4 w_cur = (tid < 128) ? bg_qs[wo0] : bu_qs[wo0];
        unsigned int qh_cur = (tid < 128) ? bg_qh[wo0] : bu_qh[wo0];
        half2 dm_cur = (tid < 128) ? bg_dm[wo0] : bu_dm[wo0];

        for (int kb0 = 0; kb0 < 64; kb0 += 4) {
            if (tid < 128) {
                int wg[8];
                q5_unpack_i8_pt(w_cur, qh_cur, wg);
                lds.g.s_wgi8[lw][0][rw] = make_int4(wg[0], wg[1], wg[2], wg[3]);
                lds.g.s_wgi8[lw][1][rw] = make_int4(wg[4], wg[5], wg[6], wg[7]);
                lds.g.s_wgdm[lw][rw] = dm_cur;

                if (rw < k_rem) {
                    int tok = (slot < 256) ? pair_tok[base_pair + k0 + rw] : (k0 + rw);
                    int xb = tok * 64 + kb0 + lw;
                    lds.g.s_xqs[lw][0][rw] = ((const int4*)(x_qs + xb * 8))[0];
                    lds.g.s_xqs[lw][1][rw] = ((const int4*)(x_qs + xb * 8))[1];
                    lds.g.s_xds[lw][rw] = x_ds[xb];
                } else {
                    lds.g.s_xqs[lw][0][rw] = make_int4(0, 0, 0, 0);
                    lds.g.s_xqs[lw][1][rw] = make_int4(0, 0, 0, 0);
                    lds.g.s_xds[lw][rw] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                }
            } else {
                int wu[8];
                q5_unpack_i8_pt(w_cur, qh_cur, wu);
                lds.g.s_wui8[lw][0][rw] = make_int4(wu[0], wu[1], wu[2], wu[3]);
                lds.g.s_wui8[lw][1][rw] = make_int4(wu[4], wu[5], wu[6], wu[7]);
                lds.g.s_wudm[lw][rw] = dm_cur;
            }
            __syncthreads();

            if (kb0 + 4 < 64) {
                size_t won = (size_t)rw * 64 + kb0 + 4 + lw;
                w_cur = (tid < 128) ? bg_qs[won] : bu_qs[won];
                qh_cur = (tid < 128) ? bg_qh[won] : bu_qh[won];
                dm_cur = (tid < 128) ? bg_dm[won] : bu_dm[won];
            }

            #pragma unroll 1
            for (int lk = 0; lk < 4; ++lk) {
                int4 x0 = lds.g.s_xqs[lk][0][m_t];
                int4 x1 = lds.g.s_xqs[lk][1][m_t];
                float2 xf = __half22float2(lds.g.s_xds[lk][m_t]);
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    int rl = r_sub + ri * 8;
                    int4 w0 = lds.g.s_wgi8[lk][0][rl];
                    int4 w1 = lds.g.s_wgi8[lk][1][rl];
                    float2 gf = __half22float2(lds.g.s_wgdm[lk][rl]);
                    int dg = 0;
                    dg = __builtin_amdgcn_sdot4(w0.x, x0.x, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.x, x1.x, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.y, x0.y, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.y, x1.y, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.z, x0.z, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.z, x1.z, dg, false);
                    dg = __builtin_amdgcn_sdot4(w0.w, x0.w, dg, false);
                    dg = __builtin_amdgcn_sdot4(w1.w, x1.w, dg, false);
                    ag[ri] += gf.x * xf.x * (float)dg + gf.y * xf.y;

                    int4 u0 = lds.g.s_wui8[lk][0][rl];
                    int4 u1 = lds.g.s_wui8[lk][1][rl];
                    float2 uf = __half22float2(lds.g.s_wudm[lk][rl]);
                    int du = 0;
                    du = __builtin_amdgcn_sdot4(u0.x, x0.x, du, false);
                    du = __builtin_amdgcn_sdot4(u1.x, x1.x, du, false);
                    du = __builtin_amdgcn_sdot4(u0.y, x0.y, du, false);
                    du = __builtin_amdgcn_sdot4(u1.y, x1.y, du, false);
                    du = __builtin_amdgcn_sdot4(u0.z, x0.z, du, false);
                    du = __builtin_amdgcn_sdot4(u1.z, x1.z, du, false);
                    du = __builtin_amdgcn_sdot4(u0.w, x0.w, du, false);
                    du = __builtin_amdgcn_sdot4(u1.w, x1.w, du, false);
                    au[ri] += uf.x * xf.x * (float)du + uf.y * xf.y;
                }
            }
            __syncthreads();
        }

        if (m_t < k_rem) {
            #pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                lds.s_mid[m_t][r_sub + ri * 8] = fast_silu_pt(ag[ri]) * au[ri];
            }
        }
        __syncthreads();

        int g0 = tid >> 5;
        int lane32 = tid & 31;
        for (int g = g0; g < k_rem; g += 8) {
            int out_slot = (slot < 256) ? (base_pair + k0 + g) : (k0 + g);
            int gb = out_slot * 16 + blockIdx.x;
            int* oqs = (slot < 256) ? out_mid_qs : out_sh_mid_qs;
            half2* ods = (slot < 256) ? out_mid_ds : out_sh_mid_ds;
            quantize_q8_32lanes_pt(lds.s_mid[g][lane32], lane32, oqs + gb * 8, ods + gb);
        }
        __syncthreads();
    }
}

// T10.2 tail8: Fast low-LDS tail kernel per k_start_idx..cnt (3 WGs/CU, int4, zero second reload per 8 tok)
extern "C" __global__ __launch_bounds__(256, 3)
void moe_gate_up_swiglu_q5_tail8_batch(
    const uint4*        __restrict__ wg_qs,
    const unsigned int* __restrict__ wg_qh,
    const half2*        __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs,
    const unsigned int* __restrict__ wu_qh,
    const half2*        __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs,
    const unsigned int* __restrict__ wgsh_qh,
    const half2*        __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs,
    const unsigned int* __restrict__ wush_qh,
    const half2*        __restrict__ wush_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    int                              B,
    int*                __restrict__ out_mid_qs,
    half2*              __restrict__ out_mid_ds,
    int*                __restrict__ out_sh_mid_qs,
    half2*              __restrict__ out_sh_mid_ds,
    int                              k_start_idx
) {
    int slot = blockIdx.y;
    int cnt = (slot < 256) ? exp_counts[slot] : B;
    if (cnt <= k_start_idx) return;

    __shared__ int4  s_xqs[8][2][64]; // 16384 B
    __shared__ half2 s_xds[8][64];    //  1024 B
    __shared__ float s_mid[8][33];    //  1056 B

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int b = lane_id;
    int base_row = blockIdx.x << 5;
    int base_pair = (slot < 256) ? exp_offsets[slot] : 0;

    size_t base_off = (slot < 256)
        ? ((size_t)slot * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4*        bg_qs = (slot < 256) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const unsigned int* bg_qh = (slot < 256) ? (wg_qh + base_off) : (wgsh_qh + base_off);
    const half2*        bg_dm = (slot < 256) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4*        bu_qs = (slot < 256) ? (wu_qs + base_off) : (wush_qs + base_off);
    const unsigned int* bu_qh = (slot < 256) ? (wu_qh + base_off) : (wush_qh + base_off);
    const half2*        bu_dm = (slot < 256) ? (wu_dm + base_off) : (wush_dm + base_off);

    for (int k0 = k_start_idx; k0 < cnt; k0 += 8) {
        int k_rem = cnt - k0;
        if (k_rem > 8) k_rem = 8;

        for (int kt = wave_id; kt < k_rem; kt += 4) {
            int tok = (slot < 256) ? pair_tok[base_pair + k0 + kt] : (k0 + kt);
            int xb = tok * 64 + b;
            s_xqs[kt][0][b] = ((const int4*)(x_qs + xb * 8))[0];
            s_xqs[kt][1][b] = ((const int4*)(x_qs + xb * 8))[1];
            s_xds[kt][b] = x_ds[xb];
        }
        __syncthreads();

        for (int it = 0; it < 8; ++it) {
            int r_loc = (it << 2) + wave_id;
            size_t roff = (size_t)r_loc * 64;
            int wg[8], wu[8];
            q5_unpack_i8_pt(bg_qs[roff], bg_qh[roff], wg);
            float2 gf = __half22float2(bg_dm[roff]);
            q5_unpack_i8_pt(bu_qs[roff], bu_qh[roff], wu);
            float2 uf = __half22float2(bu_dm[roff]);

            for (int kt = 0; kt < k_rem; ++kt) {
                int4 xv0 = s_xqs[kt][0][b];
                int4 xv1 = s_xqs[kt][1][b];
                float2 txf = __half22float2(s_xds[kt][b]);
                int dg = 0;
                dg = __builtin_amdgcn_sdot4(wg[0], xv0.x, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[4], xv1.x, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[1], xv0.y, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[5], xv1.y, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[2], xv0.z, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[6], xv1.z, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[3], xv0.w, dg, false);
                dg = __builtin_amdgcn_sdot4(wg[7], xv1.w, dg, false);
                int du = 0;
                du = __builtin_amdgcn_sdot4(wu[0], xv0.x, du, false);
                du = __builtin_amdgcn_sdot4(wu[4], xv1.x, du, false);
                du = __builtin_amdgcn_sdot4(wu[1], xv0.y, du, false);
                du = __builtin_amdgcn_sdot4(wu[5], xv1.y, du, false);
                du = __builtin_amdgcn_sdot4(wu[2], xv0.z, du, false);
                du = __builtin_amdgcn_sdot4(wu[6], xv1.z, du, false);
                du = __builtin_amdgcn_sdot4(wu[3], xv0.w, du, false);
                du = __builtin_amdgcn_sdot4(wu[7], xv1.w, du, false);
                float gs = wave64_sum_dpp_pt(gf.x * txf.x * (float)dg + gf.y * txf.y);
                float us = wave64_sum_dpp_pt(uf.x * txf.x * (float)du + uf.y * txf.y);
                if (lane_id == 0) s_mid[kt][r_loc] = fast_silu_pt(gs) * us;
            }
        }
        __syncthreads();

        int g = tid >> 5;
        if (g < k_rem) {
            int lane32 = tid & 31;
            int out_slot = (slot < 256) ? (base_pair + k0 + g) : (k0 + g);
            int gb = out_slot * 16 + blockIdx.x;
            int* oqs = (slot < 256) ? out_mid_qs : out_sh_mid_qs;
            half2* ods = (slot < 256) ? out_mid_ds : out_sh_mid_ds;
            quantize_q8_32lanes_pt(s_mid[g][lane32], lane32, oqs + gb * 8, ods + gb);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void shexp_down_q5_batch(
    const uint4*        __restrict__ wdsh_qs,
    const unsigned int* __restrict__ wdsh_qh,
    const half2*        __restrict__ wdsh_dm,
    const int*          __restrict__ sh_mid_qs,
    const half2*        __restrict__ sh_mid_ds,
    const float*        __restrict__ exp_weights,
    float*              __restrict__ moe_accum,
    int                              B
) {
    float acc0[4], acc1[4];
    q5_gemm_tiled64_core(wdsh_qs, wdsh_qh, wdsh_dm, sh_mid_qs, sh_mid_ds, B, 2048, 16, 0, 16, false, acc0, acc1);

    int tid = threadIdx.x;
    int r_sub = tid >> 5, m_sub = tid & 31;
    int row_base = blockIdx.x * 32;
    int gtok0 = blockIdx.y * 64 + m_sub;
    int gtok1 = gtok0 + 32;
    if (gtok0 < B) {
        float w0 = exp_weights[(size_t)gtok0 * 9 + 8];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            moe_accum[(size_t)gtok0 * 2048 + grow] = acc0[ri] * w0;
        }
    }
    if (gtok1 < B) {
        float w1 = exp_weights[(size_t)gtok1 * 9 + 8];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            moe_accum[(size_t)gtok1 * 2048 + grow] = acc1[ri] * w1;
        }
    }
}

// T06C Fix: Rimozione s_wi8 (che causava 205 VGPR spill!), K-tiling 8-token in LDS (4.4 KB, 0 spill).
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_accum_q5_batch(
    const uint4*        __restrict__ wd_qs,
    const unsigned int* __restrict__ wd_qh,
    const half2*        __restrict__ wd_dm,
    const int*          __restrict__ mid_qs,
    const half2*        __restrict__ mid_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    const float*        __restrict__ pair_wt,
    float*              __restrict__ moe_accum
) {
    int slot = blockIdx.y;
    int cnt = exp_counts[slot];
    if (cnt == 0) return;

    // Tile K da 16 token (~8.6 KB LDS): usa tutti i 256 thread al caricamento LDS e dimezza le barriere
    __shared__ int   s_mqs[16][16][8];
    __shared__ half2 s_mds[16][16];
    __shared__ int   s_tok[16];
    __shared__ float s_wt[16];

    int base_pair = exp_offsets[slot];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int base_row = blockIdx.x << 5;
    int row0 = base_row + (wave_id << 2) + sub_row;
    int row1 = row0 + 16;

    size_t off0 = ((size_t)slot * 2048 + row0) * 16 + b;
    int w0[8], w1[8];
    q5_unpack_i8_pt(wd_qs[off0], wd_qh[off0], w0);
    float2 df0 = __half22float2(wd_dm[off0]);
    size_t off1 = ((size_t)slot * 2048 + row1) * 16 + b;
    q5_unpack_i8_pt(wd_qs[off1], wd_qh[off1], w1);
    float2 df1 = __half22float2(wd_dm[off1]);

    int kt_load = tid >> 4;
    int kb_load = tid & 15;

    for (int k0 = 0; k0 < cnt; k0 += 16) {
        int k_rem = cnt - k0;
        if (k_rem > 16) k_rem = 16;

        if (tid < k_rem) {
            s_tok[tid] = pair_tok[base_pair + k0 + tid];
            s_wt[tid]  = pair_wt[base_pair + k0 + tid];
        }
        if (kt_load < k_rem) {
            int mb = (base_pair + k0 + kt_load) * 16 + kb_load;
            const int* mp = mid_qs + (mb << 3);
            int4 mv0 = ((const int4*)mp)[0];
            int4 mv1 = ((const int4*)mp)[1];
            s_mqs[kt_load][kb_load][0] = mv0.x; s_mqs[kt_load][kb_load][1] = mv0.y;
            s_mqs[kt_load][kb_load][2] = mv0.z; s_mqs[kt_load][kb_load][3] = mv0.w;
            s_mqs[kt_load][kb_load][4] = mv1.x; s_mqs[kt_load][kb_load][5] = mv1.y;
            s_mqs[kt_load][kb_load][6] = mv1.z; s_mqs[kt_load][kb_load][7] = mv1.w;
            s_mds[kt_load][kb_load] = mid_ds[mb];
        }
        __syncthreads();

        for (int kt = 0; kt < k_rem; ++kt) {
            int tok = s_tok[kt];
            float w = s_wt[kt];
            float2 xf = __half22float2(s_mds[kt][b]);
            const int* mp = s_mqs[kt][b];
            int m0 = mp[0], m1 = mp[1], m2 = mp[2], m3 = mp[3];
            int m4 = mp[4], m5 = mp[5], m6 = mp[6], m7 = mp[7];
            int d0 = 0;
            d0 = __builtin_amdgcn_sdot4(w0[0], m0, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[4], m4, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[1], m1, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[5], m5, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[2], m2, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[6], m6, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[3], m3, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[7], m7, d0, false);
            int d1 = 0;
            d1 = __builtin_amdgcn_sdot4(w1[0], m0, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[4], m4, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[1], m1, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[5], m5, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[2], m2, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[6], m6, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[3], m3, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[7], m7, d1, false);
            float rs0 = row16_sum_dpp_pt(w * (df0.x * xf.x * (float)d0 + df0.y * xf.y));
            float rs1 = row16_sum_dpp_pt(w * (df1.x * xf.x * (float)d1 + df1.y * xf.y));
            if (b == 15) {
                float* dst = moe_accum + (size_t)tok * 2048;
                atomicAdd(dst + row0, rs0);
                atomicAdd(dst + row1, rs1);
            }
        }
        __syncthreads();
    }
}

// T10: MoE Down Q5 Zero-Atomic + Coalesced Store su [B, 8, 2048]
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_q5_zero_atomic_batch(
    const uint4*        __restrict__ wd_qs,
    const unsigned int* __restrict__ wd_qh,
    const half2*        __restrict__ wd_dm,
    const int*          __restrict__ mid_qs,
    const half2*        __restrict__ mid_ds,
    const int*          __restrict__ exp_counts,
    const int*          __restrict__ exp_offsets,
    const int*          __restrict__ pair_tok,
    const int*          __restrict__ pair_k,
    const float*        __restrict__ pair_wt,
    float*              __restrict__ moe_accum_8
) {
    int slot = blockIdx.y;
    int cnt = exp_counts[slot];
    if (cnt == 0) return;

    __shared__ int4  s_mqs[16][2][16];
    __shared__ half2 s_mds[16][16];
    __shared__ int   s_tok[16];
    __shared__ int   s_k[16];
    __shared__ float s_wt[16];
    __shared__ float s_out[16][32];

    int base_pair = exp_offsets[slot];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int base_row = blockIdx.x << 5;
    int r0_loc = (wave_id << 2) + sub_row;
    int r1_loc = r0_loc + 16;
    int row0 = base_row + r0_loc;
    int row1 = base_row + r1_loc;

    size_t off0 = ((size_t)slot * 2048 + row0) * 16 + b;
    int w0[8], w1[8];
    q5_unpack_i8_pt(wd_qs[off0], wd_qh[off0], w0);
    float2 df0 = __half22float2(wd_dm[off0]);
    size_t off1 = ((size_t)slot * 2048 + row1) * 16 + b;
    q5_unpack_i8_pt(wd_qs[off1], wd_qh[off1], w1);
    float2 df1 = __half22float2(wd_dm[off1]);

    int kt_load = tid >> 4;
    int kb_load = tid & 15;

    for (int k0 = 0; k0 < cnt; k0 += 16) {
        int k_rem = cnt - k0;
        if (k_rem > 16) k_rem = 16;

        if (tid < k_rem) {
            s_tok[tid] = pair_tok[base_pair + k0 + tid];
            s_k[tid]   = pair_k[base_pair + k0 + tid];
            s_wt[tid]  = pair_wt[base_pair + k0 + tid];
        }
        if (kt_load < k_rem) {
            int mb = (base_pair + k0 + kt_load) * 16 + kb_load;
            const int4* mp4 = (const int4*)(mid_qs + (mb << 3));
            s_mqs[kt_load][0][kb_load] = mp4[0];
            s_mqs[kt_load][1][kb_load] = mp4[1];
            s_mds[kt_load][kb_load] = mid_ds[mb];
        }
        __syncthreads();

        for (int kt = 0; kt < k_rem; ++kt) {
            float w = s_wt[kt];
            float2 xf = __half22float2(s_mds[kt][b]);
            int4 mv0 = s_mqs[kt][0][b];
            int4 mv1 = s_mqs[kt][1][b];
            int d0 = 0;
            d0 = __builtin_amdgcn_sdot4(w0[0], mv0.x, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[4], mv1.x, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[1], mv0.y, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[5], mv1.y, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[2], mv0.z, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[6], mv1.z, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[3], mv0.w, d0, false);
            d0 = __builtin_amdgcn_sdot4(w0[7], mv1.w, d0, false);
            int d1 = 0;
            d1 = __builtin_amdgcn_sdot4(w1[0], mv0.x, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[4], mv1.x, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[1], mv0.y, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[5], mv1.y, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[2], mv0.z, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[6], mv1.z, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[3], mv0.w, d1, false);
            d1 = __builtin_amdgcn_sdot4(w1[7], mv1.w, d1, false);
            float rs0 = row16_sum_dpp_pt(w * (df0.x * xf.x * (float)d0 + df0.y * xf.y));
            float rs1 = row16_sum_dpp_pt(w * (df1.x * xf.x * (float)d1 + df1.y * xf.y));
            if (b == 15) {
                s_out[kt][r0_loc] = rs0;
                s_out[kt][r1_loc] = rs1;
            }
        }
        __syncthreads();

        int wt = tid >> 5;
        int ro = tid & 31;
        for (int kt = wt; kt < k_rem; kt += 8) {
            size_t d_off = ((size_t)s_tok[kt] * 8 + (size_t)s_k[kt]) * 2048 + (size_t)(base_row + ro);
            moe_accum_8[d_off] = s_out[kt][ro];
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_qkv_rope_store_mrope_batch(
    const float* __restrict__ qkv_batch,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int                       start_kv_pos,
    const int*   __restrict__ pos_tyx,    // [B, 3]
    float*       __restrict__ q_batch,
    float*       __restrict__ gate_batch,
    half*        __restrict__ k_cache,
    half*        __restrict__ v_cache,
    const int*   __restrict__ page_table
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int b = blockIdx.x, t = blockIdx.y;
    int kv_pos = paged_kv_pos_pt(page_table, start_kv_pos + t);
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    const float* row_qkv = qkv_batch + (size_t)t * 9216;
    const float* src = (b < 16) ? (row_qkv + b * 512) : (row_qkv + 8192 + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;

    float x = src[tid];
    float wsum = wave64_sum_dpp_pt(x * x);
    if (lane == 0) s_red[wave_id] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 256.0f + 1e-6f);
    s_vec[tid] = x * rms * nw[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = imrope_pos_pt(pair, pos_tyx + t * 3);
        float theta = (float)mpos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (b < 16) {
        q_batch[(size_t)t * 4096 + b * 256 + tid] = out_v;
        gate_batch[(size_t)t * 4096 + b * 256 + tid] = row_qkv[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        size_t coff = ((size_t)kv_pos * 2 + kv) * 256 + tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(row_qkv[8704 + kv * 256 + tid]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_q_prep_mrope_batch(
    const float* __restrict__ q_idx_batch,
    const float* __restrict__ q_norm_w,
    const int*   __restrict__ pos_tyx,    // [B, 3]
    int*         __restrict__ out_q_qs,
    half2*       __restrict__ out_q_ds
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;

    float x = q_idx_batch[(size_t)t * 512 + b * 128 + tid];
    float wsum = wave64_sum_dpp_pt(x * x);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = x * rms * q_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = imrope_pos_pt(pair, pos_tyx + t * 3);
        float theta = (float)mpos * powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair], x1 = s_vec[pair + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    int gb = t * 16 + b * 4 + (tid >> 5);
    quantize_q8_32lanes_pt(out_v, tid & 31, out_q_qs + gb * 8, out_q_ds + gb);
}

extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_k_pool_mrope_batch(
    const float* __restrict__ k_raw_batch,
    const float* __restrict__ k_norm_w,
    int                       start_kv_pos,
    const int*   __restrict__ blk0_tyx,   // [B, 3] (valid when (start_kv_pos + t) & 3 == 3)
    int                       B,
    float*       __restrict__ k_raw_ring,
    int*         __restrict__ pool_qs,
    half*        __restrict__ pool_d
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int tid = threadIdx.x;

    for (int t = 0; t < B; ++t) {
        int kv_pos = start_kv_pos + t;
        int slot = kv_pos & 3;
        float kv = k_raw_batch[(size_t)t * 128 + tid];
        k_raw_ring[slot * 128 + tid] = kv;
        __syncthreads();
        if (slot != 3) continue;

        float mean_k = 0.25f * (
            k_raw_ring[0 * 128 + tid] +
            k_raw_ring[1 * 128 + tid] +
            k_raw_ring[2 * 128 + tid] +
            kv
        );
        float wsum = wave64_sum_dpp_pt(mean_k * mean_k);
        if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
        __syncthreads();
        float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
        s_vec[tid] = mean_k * rms * k_norm_w[tid];
        __syncthreads();

        float out_v = s_vec[tid];
        if (tid < 64) {
            int pair = tid & 31;
            int mpos = imrope_pos_pt(pair, blk0_tyx + t * 3);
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

        int blk_idx = kv_pos >> 2;
        int gb = blk_idx * 4 + (tid >> 5);
        if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
        if (sub32 == 0) pool_d[gb] = __float2half(d);
    }
}

// T05: Calcola in parallelo su tutti i blocchi completi da 4 token il K-pool dell'indexer QSA (sostituisce loop seriale 1-WG).
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_k_pool_complete_mrope_batch(
    const float* __restrict__ k_raw_batch, // [B, 128]
    const float* __restrict__ k_norm_w,    // [128]
    int                       start_kv_pos,
    const int*   __restrict__ blk0_tyx,    // [B, 3]
    const float* __restrict__ k_raw_ring,  // [4, 128] (sola lettura per blocco iniziale parziale)
    int*         __restrict__ pool_qs,
    half*        __restrict__ pool_d,
    const int*   __restrict__ page_table
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int tid = threadIdx.x;
    int blk_idx = (start_kv_pos >> 2) + blockIdx.x;
    int kv0 = blk_idx << 2;

    int t0 = kv0 + 0 - start_kv_pos;
    int t1 = kv0 + 1 - start_kv_pos;
    int t2 = kv0 + 2 - start_kv_pos;
    int t3 = kv0 + 3 - start_kv_pos;

    float k0 = (t0 >= 0) ? k_raw_batch[(size_t)t0 * 128 + tid] : k_raw_ring[0 * 128 + tid];
    float k1 = (t1 >= 0) ? k_raw_batch[(size_t)t1 * 128 + tid] : k_raw_ring[1 * 128 + tid];
    float k2 = (t2 >= 0) ? k_raw_batch[(size_t)t2 * 128 + tid] : k_raw_ring[2 * 128 + tid];
    float k3 = k_raw_batch[(size_t)t3 * 128 + tid];

    float mean_k = 0.25f * (((k0 + k1) + k2) + k3);
    float wsum = wave64_sum_dpp_pt(mean_k * mean_k);
    if ((tid & 63) == 0) s_red[tid >> 6] = wsum;
    __syncthreads();
    float rms = rsqrtf((s_red[0] + s_red[1]) / 128.0f + 1e-6f);
    s_vec[tid] = mean_k * rms * k_norm_w[tid];
    __syncthreads();

    float out_v = s_vec[tid];
    if (tid < 64) {
        int pair = tid & 31;
        int mpos = imrope_pos_pt(pair, blk0_tyx + t3 * 3);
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

    int pblk = paged_pool_blk_pt(page_table, blk_idx);
    size_t gb = (size_t)pblk * 4 + (tid >> 5);
    if ((sub32 & 3) == 0) pool_qs[gb * 8 + (sub32 >> 2)] = w2 | (w2_hi << 16);
    if (sub32 == 0) pool_d[gb] = __float2half(d);
}

// T05: Aggiorna il ring buffer k_raw_ring con gli ultimi min(B, 4) token per continuità sul chunk/decode successivo.
extern "C" __global__ __launch_bounds__(128, 4)
void qsa_k_ring_update_tail(
    const float* __restrict__ k_raw_batch, // [B, 128]
    int                       start_kv_pos,
    int                       B,
    float*       __restrict__ k_raw_ring   // [4, 128]
) {
    int tid = threadIdx.x;
    int t_start = (B > 4) ? (B - 4) : 0;
    for (int t = t_start; t < B; ++t) {
        int slot = (start_kv_pos + t) & 3;
        k_raw_ring[slot * 128 + tid] = k_raw_batch[(size_t)t * 128 + tid];
    }
}


// ============================================================================
// T16: Prefill Optimizations (Zero-Bank-Conflict uint4 GDN v3 + Sparse Tile8 -1-Barrier + Paged Dense-4Tok)
// ============================================================================

// T16-A: GDN State Update v3: Zero LDS bank conflicts (float2[16][4][16]) + coalesced uint4 state_m load/store
extern "C" __global__ __launch_bounds__(256, 3)
void gdn_state_update_batch_v3(
    const float* __restrict__ q_batch,
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    const float* __restrict__ beta_batch,
    const float* __restrict__ gate_batch,
    half*        __restrict__ state_m,
    int                       B,
    float*       __restrict__ oval_qkv
) {
    __shared__ float2 s_k2[16][4][16]; // 8 KB (0 bank conflicts su q_col=0..15)
    __shared__ float2 s_q2[16][4][16]; // 8 KB
    __shared__ float  s_v[16][16];     // 1 KB
    __shared__ float  s_dec[16];
    __shared__ float  s_bet[16];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j_base = blockIdx.y << 4;
    int j = j_base + (tid >> 4);
    int q_col = tid & 15;
    int hk = h & 15;

    uint4* M_row4 = (uint4*)(state_m + ((size_t)h * 128 + j) * 128) + q_col;
    uint4 u_init = *M_row4;
    const half2* h_init = (const half2*)&u_init;
    float2 m_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) m_reg[i] = __half22float2(h_init[i]);

    for (int t0 = 0; t0 < B; t0 += 16) {
        int rem = B - t0;
        if (rem > 16) rem = 16;

        for (int idx = tid; idx < rem * 64; idx += 256) {
            int tt = idx >> 6;
            int d2 = idx & 63;
            int col = d2 >> 2;
            int sub = d2 & 3;
            size_t t = (size_t)(t0 + tt);
            s_k2[tt][sub][col] = ((const float2*)(k_batch + t * 2048 + hk * 128))[d2];
            s_q2[tt][sub][col] = ((const float2*)(q_batch + t * 2048 + hk * 128))[d2];
        }
        if (tid < rem * 16) {
            int tt = tid >> 4;
            int r  = tid & 15;
            s_v[tt][r] = v_batch[(size_t)(t0 + tt) * 4096 + h * 128 + j_base + r];
        }
        if (tid < rem) {
            size_t t = (size_t)(t0 + tid);
            s_dec[tid] = __expf(gate_batch[t * 32 + h]);
            s_bet[tid] = beta_batch[t * 32 + h];
        }
        __syncthreads();

        for (int tt = 0; tt < rem; ++tt) {
            float decay = s_dec[tt];
            float beta  = s_bet[tt];
            float vj    = s_v[tt][tid >> 4];

            float mk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                m_reg[i].x *= decay;
                m_reg[i].y *= decay;
                float2 kv = s_k2[tt][i][q_col];
                mk += m_reg[i].x * kv.x + m_reg[i].y * kv.y;
            }
            mk += __shfl_xor(mk, 1, 64);
            mk += __shfl_xor(mk, 2, 64);
            mk += __shfl_xor(mk, 4, 64);
            mk += __shfl_xor(mk, 8, 64);

            float delta = (vj - mk) * beta;
            float mq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 kv = s_k2[tt][i][q_col];
                float2 qv = s_q2[tt][i][q_col];
                m_reg[i].x += delta * kv.x;
                m_reg[i].y += delta * kv.y;
                mq += m_reg[i].x * qv.x + m_reg[i].y * qv.y;
            }
            mq += __shfl_xor(mq, 1, 64);
            mq += __shfl_xor(mq, 2, 64);
            mq += __shfl_xor(mq, 4, 64);
            mq += __shfl_xor(mq, 8, 64);

            if (q_col == 0) oval_qkv[(size_t)(t0 + tt) * 12288 + h * 128 + j] = mq * 0.0883883476f;
        }
        __syncthreads();
    }

    half2 h_out[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) h_out[i] = __float22half2_rn(m_reg[i]);
    *M_row4 = *(const uint4*)h_out;
}

// T16-B: QSA Flash Prefill GQA-8 sparse 8-split (Grid: (2, 8, B)) + ZERO first __syncthreads (eliminates s_p barrier!)
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_gqa8_tile8_batch(
    const float* __restrict__ q_batch,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ sel_batch,
    int                       start_pos,
    float*       __restrict__ part_m,
    float*       __restrict__ part_l,
    float*       __restrict__ part_acc,
    const int*   __restrict__ page_table
) {
    __shared__ half s_k[16][256]; // 8 KB
    __shared__ half s_v[16][256]; // 8 KB

    int kv = blockIdx.x;
    int s  = blockIdx.y; // 0..7
    int t  = blockIdx.z;
    int tid = threadIdx.x;
    int h_loc = tid >> 6;
    int lane  = tid & 63;
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int pos = start_pos + t;
    int n_sel = (pos < 2048) ? (pos + 1) : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));

    const float* qh = q_batch + (size_t)t * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float kq_scale = 0.0625f;
    const int* sel_idxs = sel_batch + (size_t)t * 2048;

    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;

        if (u_ld < cnt) {
            int p = paged_kv_pos_pt(page_table, sel_idxs[i + u_ld]);
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        int u = 0;
        for (; u + 3 < cnt; u += 4) {
            float sc[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u + k][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u + k][d0 + 2]));
                float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
                sc[k] = wave64_sum_dpp_pt(qk) * kq_scale;
            }
            float m4 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m4);
            float alpha = __expf(m_max - m_new);
            float p0 = __expf(sc[0] - m_new);
            float p1 = __expf(sc[1] - m_new);
            float p2 = __expf(sc[2] - m_new);
            float p3 = __expf(sc[3] - m_new);
            l_sum = l_sum * alpha + (p0 + p1 + p2 + p3);
            float2 v0a = __half22float2(*(const half2*)(&s_v[u + 0][d0]));
            float2 v0b = __half22float2(*(const half2*)(&s_v[u + 0][d0 + 2]));
            float2 v1a = __half22float2(*(const half2*)(&s_v[u + 1][d0]));
            float2 v1b = __half22float2(*(const half2*)(&s_v[u + 1][d0 + 2]));
            float2 v2a = __half22float2(*(const half2*)(&s_v[u + 2][d0]));
            float2 v2b = __half22float2(*(const half2*)(&s_v[u + 2][d0 + 2]));
            float2 v3a = __half22float2(*(const half2*)(&s_v[u + 3][d0]));
            float2 v3b = __half22float2(*(const half2*)(&s_v[u + 3][d0 + 2]));
            a0 = a0 * alpha + (p0 * v0a.x + p1 * v1a.x + p2 * v2a.x + p3 * v3a.x);
            a1 = a1 * alpha + (p0 * v0a.y + p1 * v1a.y + p2 * v2a.y + p3 * v3a.y);
            a2 = a2 * alpha + (p0 * v0b.x + p1 * v1b.x + p2 * v2b.x + p3 * v3b.x);
            a3 = a3 * alpha + (p0 * v0b.y + p1 * v1b.y + p2 * v2b.y + p3 * v3b.y);
            m_max = m_new;
        }
        for (; u < cnt; ++u) {
            float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
            float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
            float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
            float score = wave64_sum_dpp_pt(qk) * kq_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
            float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x;
            a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x;
            a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
        __syncthreads();
    }

    size_t out_i = ((size_t)t * 16 + h) * 8 + s;
    part_m[out_i] = m_max;
    part_l[out_i] = l_sum;
    float* pa = part_acc + out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

// T16-C: QSA Flash Prefill denso Paged KV 4-token x 8-head (<2048 token) -> 2x meno traffico KV rispetto a 2tok!
extern "C" __global__ __launch_bounds__(512, 2)
void qsa_flash_prefill_dense_4tok_paged_batch(
    const float* __restrict__ q_batch,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    int                       start_pos,
    int                       B,
    float*       __restrict__ part_m,
    float*       __restrict__ part_l,
    float*       __restrict__ part_acc,
    const int*   __restrict__ page_table
) {
    __shared__ half s_k[16][256];
    __shared__ half s_v[16][256];

    int kv = blockIdx.x;
    int s  = blockIdx.y;
    int tb = (int)blockIdx.z * 4;

    int tid = threadIdx.x;
    int h_loc = tid >> 6;
    int lane  = tid & 63;
    int h = (kv << 3) + h_loc;
    int d0 = lane << 2;

    int n_tok = B - tb;
    if (n_tok > 4) n_tok = 4;
    int max_end = start_pos + tb + n_tok;

    float qv[4][4];
    float mv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float av[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            const float* qh = q_batch + (size_t)(tb + k) * 4096 + h * 256 + d0;
            qv[k][0] = qh[0]; qv[k][1] = qh[1]; qv[k][2] = qh[2]; qv[k][3] = qh[3];
        } else {
            qv[k][0] = qv[k][1] = qv[k][2] = qv[k][3] = 0.0f;
        }
        av[k][0] = av[k][1] = av[k][2] = av[k][3] = 0.0f;
    }

    int chunk = (max_end + 7) >> 3;
    int start = s * chunk;
    int end = start + chunk; if (end > max_end) end = max_end;
    int pos0 = start_pos + tb;
    const float kq_scale = 0.0625f;
    int u_ld = tid >> 5;
    int dh_ld = (tid & 31) << 3;

    for (int i = start; i < end; i += 16) {
        int cnt = end - i;
        if (cnt > 16) cnt = 16;

        if (u_ld < cnt) {
            int p = paged_kv_pos_pt(page_table, i + u_ld);
            *(uint4*)(&s_k[u_ld][dh_ld]) = *(const uint4*)(k_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
            *(uint4*)(&s_v[u_ld][dh_ld]) = *(const uint4*)(v_cache + ((size_t)p * 2 + kv) * 256 + dh_ld);
        }
        __syncthreads();

        bool all_causal = (i + cnt - 1 <= pos0) && (n_tok == 4);
        if (all_causal) {
            for (int u = 0; u < cnt; ++u) {
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
                float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
                float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float qk = qv[k][0] * kf01.x + qv[k][1] * kf01.y + qv[k][2] * kf23.x + qv[k][3] * kf23.y;
                    float sc = wave64_sum_dpp_pt(qk) * kq_scale;
                    float mn = fmaxf(mv[k], sc);
                    float al = __expf(mv[k] - mn);
                    float pr = __expf(sc - mn);
                    lv[k] = lv[k] * al + pr;
                    av[k][0] = av[k][0] * al + pr * vf01.x;
                    av[k][1] = av[k][1] * al + pr * vf01.y;
                    av[k][2] = av[k][2] * al + pr * vf23.x;
                    av[k][3] = av[k][3] * al + pr * vf23.y;
                    mv[k] = mn;
                }
            }
        } else {
            for (int u = 0; u < cnt; ++u) {
                int p_kv = i + u;
                float2 kf01 = __half22float2(*(const half2*)(&s_k[u][d0]));
                float2 kf23 = __half22float2(*(const half2*)(&s_k[u][d0 + 2]));
                float2 vf01 = __half22float2(*(const half2*)(&s_v[u][d0]));
                float2 vf23 = __half22float2(*(const half2*)(&s_v[u][d0 + 2]));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < n_tok && p_kv <= (pos0 + k)) {
                        float qk = qv[k][0] * kf01.x + qv[k][1] * kf01.y + qv[k][2] * kf23.x + qv[k][3] * kf23.y;
                        float sc = wave64_sum_dpp_pt(qk) * kq_scale;
                        float mn = fmaxf(mv[k], sc);
                        float al = __expf(mv[k] - mn);
                        float pr = __expf(sc - mn);
                        lv[k] = lv[k] * al + pr;
                        av[k][0] = av[k][0] * al + pr * vf01.x;
                        av[k][1] = av[k][1] * al + pr * vf01.y;
                        av[k][2] = av[k][2] * al + pr * vf23.x;
                        av[k][3] = av[k][3] * al + pr * vf23.y;
                        mv[k] = mn;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_tok) {
            size_t out_i = ((size_t)(tb + k) * 16 + h) * 8 + s;
            part_m[out_i] = mv[k];
            part_l[out_i] = lv[k];
            float* pa = part_acc + out_i * 256 + d0;
            pa[0] = av[k][0]; pa[1] = av[k][1]; pa[2] = av[k][2]; pa[3] = av[k][3];
        }
    }
}
