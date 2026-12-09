#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ __forceinline__ float wave64_sum_dpp(float v) {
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

__device__ __forceinline__ float wave64_max_dpp(float v) {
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

__device__ __forceinline__ float row16_sum_dpp(float v) {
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

__device__ __forceinline__ float row8_sum_dpp(float v) {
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

__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_silu(float x) { return x * fast_sigmoid(x); }
__device__ __forceinline__ float softplus_stable(float x) { return (x > 20.0f) ? x : __logf(1.0f + __expf(x)); }

__device__ __forceinline__ void quantize_q8_32lanes(
    float val, int lane32, int* __restrict__ out_qs, half2* __restrict__ out_ds
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    }
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    int qb = (int)(unsigned char)(signed char)q;
    int qb1 = __shfl_xor(qb, 1, 64);
    int w2 = qb | (qb1 << 8);
    int w2_hi = __shfl_xor(w2, 2, 64);
    int w4 = w2 | (w2_hi << 16);
    if ((lane32 & 3) == 0) out_qs[lane32 >> 2] = w4;

    float sum_x = (float)q * d;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sum_x += __shfl_xor(sum_x, off, 64);
    }
    if (lane32 == 0) {
        *out_ds = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

__device__ __forceinline__ int idx_score_to_bin(unsigned int u) {
    if (u == 0u) return 0;
    int exp = (int)((u >> 23) & 0xFFu);
    if (exp < 119) return 1;
    if (exp <= 133) return 2 + (exp - 119) * 64 + (int)((u >> 17) & 63u);
    int off = exp - 134;
    return 962 + (off < 61 ? off : 61);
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
    int off = bin - 962;
    return (unsigned int)(134 + off) << 23;
}

// ============================================================================
// 1. embed_init_hc_m2: grid(2, 1, 1), block(256)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void embed_init_hc_m2(const float* __restrict__ emb_2, float* __restrict__ res_hc_2) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float* emb = emb_2 + m * 2048;
    float* res = res_hc_2 + m * 8192;
    for (int i = tid; i < 2048; i += 256) {
        float v = emb[i];
        res[0 * 2048 + i] = v;
        res[1 * 2048 + i] = v;
        res[2 * 2048 + i] = v;
        res[3 * 2048 + i] = v;
    }
}

// ============================================================================
// 2. hc_rms_norm_q8_m2: grid(4, 2, 1), block(512)
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2)
void hc_rms_norm_q8_m2(
    const float* __restrict__ res_hc_2,
    const float* __restrict__ w_norm,
    float*       __restrict__ out_xn_2,
    int*         __restrict__ xn_qs_2,
    half2*       __restrict__ xn_ds_2
) {
    __shared__ float s_red[8];
    int c = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float4* xc4 = (const float4*)(res_hc_2 + m * 8192 + c * 2048);
    const float4* wc4 = (const float4*)(w_norm + c * 2048);
    float4* xnc4 = (float4*)(out_xn_2 + m * 8192 + c * 2048);

    float4 xv = xc4[tid];
    float4 wv = wc4[tid];
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float wsum = wave64_sum_dpp(ss);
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
    int gb = m * 256 + c * 64 + (tid >> 3);
    int sub8 = tid & 7;
    xn_qs_2[gb * 8 + sub8] = w;

    float sum_x = (float)(q0 + q1 + q2 + q3) * d;
    sum_x += __shfl_xor(sum_x, 4, 64);
    sum_x += __shfl_xor(sum_x, 2, 64);
    sum_x += __shfl_xor(sum_x, 1, 64);
    if (sub8 == 0) {
        xn_ds_2[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// ============================================================================
// 3a. q4_soa_gemv_5row_m2: grid((rows+4)/5), block(320) -> K qualunque (hc down k_blocks=256, ecc.)
// ============================================================================
extern "C" __global__ __launch_bounds__(320, 3)
void q4_soa_gemv_5row_m2(
    const uint4* __restrict__ w_qs,
    const half2* __restrict__ w_dm,
    const int*   __restrict__ x_qs_2,
    const half2* __restrict__ x_ds_2,
    float*       __restrict__ y_2,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = blockIdx.x * 5 + wave_id;
    if (row >= rows) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
    const int*   x1_qs = x_qs_2 + (size_t)k_blocks * 8;
    const half2* x1_ds = x_ds_2 + k_blocks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        float2 wf = __half22float2(rd[b]);
        int w_lo0 = wq.x & 0x0F0F0F0Fu, w_hi0 = (wq.x >> 4) & 0x0F0F0F0Fu;
        int w_lo1 = wq.y & 0x0F0F0F0Fu, w_hi1 = (wq.y >> 4) & 0x0F0F0F0Fu;
        int w_lo2 = wq.z & 0x0F0F0F0Fu, w_hi2 = (wq.z >> 4) & 0x0F0F0F0Fu;
        int w_lo3 = wq.w & 0x0F0F0F0Fu, w_hi3 = (wq.w >> 4) & 0x0F0F0F0Fu;

        float2 xf0 = __half22float2(x_ds_2[b]);
        const int* xp0 = x_qs_2 + (b << 3);
        int dot0 = 0;
        dot0 = __builtin_amdgcn_sdot4(w_lo0, xp0[0], dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi0, xp0[4], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(w_lo1, xp0[1], dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi1, xp0[5], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(w_lo2, xp0[2], dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi2, xp0[6], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(w_lo3, xp0[3], dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi3, xp0[7], dot0, false);
        acc0 += wf.x * xf0.x * (float)dot0 + wf.y * xf0.y;

        float2 xf1 = __half22float2(x1_ds[b]);
        const int* xp1 = x1_qs + (b << 3);
        int dot1 = 0;
        dot1 = __builtin_amdgcn_sdot4(w_lo0, xp1[0], dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi0, xp1[4], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(w_lo1, xp1[1], dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi1, xp1[5], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(w_lo2, xp1[2], dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi2, xp1[6], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(w_lo3, xp1[3], dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi3, xp1[7], dot1, false);
        acc1 += wf.x * xf1.x * (float)dot1 + wf.y * xf1.y;
    }

    float s0 = wave64_sum_dpp(acc0);
    float s1 = wave64_sum_dpp(acc1);
    if (lane_id == 0) {
        y_2[row] = s0;
        y_2[rows + row] = s1;
    }
}

// ============================================================================
// 3b. q4_soa_gemv_5row_k64_m2 -> 16 righe/WG (4 righe/wave), x_qs_2 cached in VGPR!
// Riduce di 4x i lanci workgroup (es. 248320: 62080 -> 15520 WG) e di 4x le letture di x_qs_2,
// mantenendo coalescenza HBM2 piena (1024B/wave) e ordine DPP bit-exact con B=1.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemv_5row_k64_m2(
    const uint4* __restrict__ w_qs,
    const half2* __restrict__ w_dm,
    const int*   __restrict__ x_qs_2,
    const half2* __restrict__ x_ds_2,
    float*       __restrict__ y_2,
    int rows
) {
    int wave_id = threadIdx.x >> 6;
    int b = threadIdx.x & 63;
    int row_base = (blockIdx.x << 4) + (wave_id << 2);
    if (row_base >= rows) return;

    // Carica attivazioni Q8_1 per m=0 e m=1 una sola volta in registri per tutte le 4 righe della wave
    float2 xf0 = __half22float2(x_ds_2[b]);
    const int* xp0 = x_qs_2 + (b << 3);
    int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
    int x04 = xp0[4], x05 = xp0[5], x06 = xp0[6], x07 = xp0[7];

    float2 xf1 = __half22float2(x_ds_2[64 + b]);
    const int* xp1 = x_qs_2 + ((64 + b) << 3);
    int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
    int x14 = xp1[4], x15 = xp1[5], x16 = xp1[6], x17 = xp1[7];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row_base + r;
        if (row < rows) {
            size_t idx = ((size_t)row << 6) + b;
            uint4 wq = w_qs[idx];
            float2 wf = __half22float2(w_dm[idx]);

            int w_lo0 = wq.x & 0x0F0F0F0Fu, w_hi0 = (wq.x >> 4) & 0x0F0F0F0Fu;
            int w_lo1 = wq.y & 0x0F0F0F0Fu, w_hi1 = (wq.y >> 4) & 0x0F0F0F0Fu;
            int w_lo2 = wq.z & 0x0F0F0F0Fu, w_hi2 = (wq.z >> 4) & 0x0F0F0F0Fu;
            int w_lo3 = wq.w & 0x0F0F0F0Fu, w_hi3 = (wq.w >> 4) & 0x0F0F0F0Fu;

            int dot0 = 0;
            dot0 = __builtin_amdgcn_sdot4(w_lo0, x00, dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi0, x04, dot0, false);
            dot0 = __builtin_amdgcn_sdot4(w_lo1, x01, dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi1, x05, dot0, false);
            dot0 = __builtin_amdgcn_sdot4(w_lo2, x02, dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi2, x06, dot0, false);
            dot0 = __builtin_amdgcn_sdot4(w_lo3, x03, dot0, false); dot0 = __builtin_amdgcn_sdot4(w_hi3, x07, dot0, false);
            float acc0 = wf.x * xf0.x * (float)dot0 + wf.y * xf0.y;

            int dot1 = 0;
            dot1 = __builtin_amdgcn_sdot4(w_lo0, x10, dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi0, x14, dot1, false);
            dot1 = __builtin_amdgcn_sdot4(w_lo1, x11, dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi1, x15, dot1, false);
            dot1 = __builtin_amdgcn_sdot4(w_lo2, x12, dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi2, x16, dot1, false);
            dot1 = __builtin_amdgcn_sdot4(w_lo3, x13, dot1, false); dot1 = __builtin_amdgcn_sdot4(w_hi3, x17, dot1, false);
            float acc1 = wf.x * xf1.x * (float)dot1 + wf.y * xf1.y;

            float s0 = wave64_sum_dpp(acc0);
            float s1 = wave64_sum_dpp(acc1);
            if (b == 0) {
                y_2[row] = s0;
                y_2[rows + row] = s1;
            }
        }
    }
}

// ============================================================================
// 4. hc_fused_silu_up_mix_q4_m2: grid(32, 1, 1), block(512)
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q4_m2(
    const uint4* __restrict__ w_up_qs,
    const half2* __restrict__ w_up_dm,
    const float* __restrict__ raw_260_2,
    float*       __restrict__ out_inject_2,
    const float* __restrict__ xn_2,
    float*       __restrict__ out_f32_2,
    int*         __restrict__ out_qs_2,
    half2*       __restrict__ out_ds_2,
    int                       raw_stride
) {
    __shared__ int   s_xqs[2][64];
    __shared__ half2 s_xds[2][8];
    __shared__ float s_terms[2][256];

    int tid = threadIdx.x;
    int m_in = tid >> 8;     // 0 or 1
    int i256 = tid & 255;
    if (blockIdx.x == 0 && i256 < 4 && out_inject_2 != nullptr) {
        out_inject_2[m_in * 4 + i256] = 0.25f * raw_260_2[m_in * raw_stride + 256 + i256];
    }
    float v_raw = fast_silu(0.25f * raw_260_2[m_in * raw_stride + i256]);
    int blk_id = i256 >> 5;
    quantize_q8_32lanes(v_raw, i256 & 31, s_xqs[m_in] + blk_id * 8, s_xds[m_in] + blk_id);
    __syncthreads();

    int wave_id = tid >> 6;
    int lane    = tid & 63;
    int row_sub = lane >> 3;
    int ksub    = lane & 7;
    int i_base  = blockIdx.x << 6;

    float2 xf0 = __half22float2(s_xds[0][ksub]);
    const int* xp0 = s_xqs[0] + (ksub << 3);
    int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
    int x04 = xp0[4], x05 = xp0[5], x06 = xp0[6], x07 = xp0[7];

    float2 xf1 = __half22float2(s_xds[1][ksub]);
    const int* xp1 = s_xqs[1] + (ksub << 3);
    int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
    int x14 = xp1[4], x15 = xp1[5], x16 = xp1[6], x17 = xp1[7];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 6) + (wave_id << 3) + row_sub;
        int row = (blockIdx.x << 8) + local_row;
        size_t off = (size_t)row * 8 + ksub;
        uint4 wq = w_up_qs[off];
        float2 wf = __half22float2(w_up_dm[off]);

        int wl0 = wq.x & 0x0F0F0F0Fu, wh0 = (wq.x >> 4) & 0x0F0F0F0Fu;
        int wl1 = wq.y & 0x0F0F0F0Fu, wh1 = (wq.y >> 4) & 0x0F0F0F0Fu;
        int wl2 = wq.z & 0x0F0F0F0Fu, wh2 = (wq.z >> 4) & 0x0F0F0F0Fu;
        int wl3 = wq.w & 0x0F0F0F0Fu, wh3 = (wq.w >> 4) & 0x0F0F0F0Fu;

        int dot0 = 0;
        dot0 = __builtin_amdgcn_sdot4(wl0, x00, dot0, false); dot0 = __builtin_amdgcn_sdot4(wh0, x04, dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl1, x01, dot0, false); dot0 = __builtin_amdgcn_sdot4(wh1, x05, dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl2, x02, dot0, false); dot0 = __builtin_amdgcn_sdot4(wh2, x06, dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl3, x03, dot0, false); dot0 = __builtin_amdgcn_sdot4(wh3, x07, dot0, false);
        float sum0 = row8_sum_dpp(wf.x * xf0.x * (float)dot0 + wf.y * xf0.y);

        int dot1 = 0;
        dot1 = __builtin_amdgcn_sdot4(wl0, x10, dot1, false); dot1 = __builtin_amdgcn_sdot4(wh0, x14, dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl1, x11, dot1, false); dot1 = __builtin_amdgcn_sdot4(wh1, x15, dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl2, x12, dot1, false); dot1 = __builtin_amdgcn_sdot4(wh2, x16, dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl3, x13, dot1, false); dot1 = __builtin_amdgcn_sdot4(wh3, x17, dot1, false);
        float sum1 = row8_sum_dpp(wf.x * xf1.x * (float)dot1 + wf.y * xf1.y);

        if (ksub == 7) {
            int i_local = local_row >> 2;
            int c = local_row & 3;
            s_terms[0][local_row] = xn_2[0 * 8192 + c * 2048 + i_base + i_local] * fast_sigmoid(sum0);
            s_terms[1][local_row] = xn_2[1 * 8192 + c * 2048 + i_base + i_local] * fast_sigmoid(sum1);
        }
    }
    __syncthreads();

    if (tid < 128) {
        int m_out = tid >> 6;
        int j = tid & 63;
        float avg = 0.25f * (s_terms[m_out][j * 4 + 0] + s_terms[m_out][j * 4 + 1] + s_terms[m_out][j * 4 + 2] + s_terms[m_out][j * 4 + 3]);
        out_f32_2[m_out * 2048 + i_base + j] = avg;
        int gb = m_out * 64 + blockIdx.x * 2 + (j >> 5);
        quantize_q8_32lanes(avg, j & 31, out_qs_2 + gb * 8, out_ds_2 + gb);
    }
}

// ============================================================================
// 5. q4_soa_gemv_sdot4_hc_lds_m2: grid(128, 1, 1), block(256)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 3)
void q4_soa_gemv_sdot4_hc_lds_m2(
    const uint4* __restrict__ w_qs,
    const half2* __restrict__ w_dm,
    const int*   __restrict__ x_qs_2,
    const half2* __restrict__ x_ds_2,
    const float* __restrict__ inject_2,
    float*       __restrict__ res_hc_2,
    int rows,
    int k_blocks
) {
    __shared__ int   s_xqs[2][128 * 8];
    __shared__ half2 s_xds[2][128];
    __shared__ float s_out[2][16];
    __shared__ float s_inj[2][4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    ((int4*)s_xqs[0])[tid] = ((const int4*)x_qs_2)[tid];
    ((int4*)s_xqs[1])[tid] = ((const int4*)(x_qs_2 + 128 * 8))[tid];
    if (tid < 256) {
        int m = tid >> 7;
        s_xds[m][tid & 127] = x_ds_2[tid];
    }
    if (tid < 8) {
        s_inj[tid >> 2][tid & 3] = 2.0f * fast_sigmoid(inject_2[tid]);
    }
    __syncthreads();

    int base_row = blockIdx.x << 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + wave_id * 4 + r;
        const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
        const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
        int b0 = (lane_id + ((row & 15) << 2)) & 63;
        int b1 = b0 + 64;

        uint4 wq0 = rq[b0]; float2 wf0 = __half22float2(rd[b0]);
        uint4 wq1 = rq[b1]; float2 wf1 = __half22float2(rd[b1]);

        float acc0 = 0.0f, acc1 = 0.0f;
        // b0
        {
            int wl0 = wq0.x & 0x0F0F0F0Fu, wh0 = (wq0.x >> 4) & 0x0F0F0F0Fu;
            int wl1 = wq0.y & 0x0F0F0F0Fu, wh1 = (wq0.y >> 4) & 0x0F0F0F0Fu;
            int wl2 = wq0.z & 0x0F0F0F0Fu, wh2 = (wq0.z >> 4) & 0x0F0F0F0Fu;
            int wl3 = wq0.w & 0x0F0F0F0Fu, wh3 = (wq0.w >> 4) & 0x0F0F0F0Fu;

            float2 xf0 = __half22float2(s_xds[0][b0]); const int* xp0 = s_xqs[0] + (b0 << 3);
            int d0 = 0;
            d0 = __builtin_amdgcn_sdot4(wl0, xp0[0], d0, false); d0 = __builtin_amdgcn_sdot4(wh0, xp0[4], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl1, xp0[1], d0, false); d0 = __builtin_amdgcn_sdot4(wh1, xp0[5], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl2, xp0[2], d0, false); d0 = __builtin_amdgcn_sdot4(wh2, xp0[6], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl3, xp0[3], d0, false); d0 = __builtin_amdgcn_sdot4(wh3, xp0[7], d0, false);
            acc0 += wf0.x * xf0.x * (float)d0 + wf0.y * xf0.y;

            float2 xf1 = __half22float2(s_xds[1][b0]); const int* xp1 = s_xqs[1] + (b0 << 3);
            int d1 = 0;
            d1 = __builtin_amdgcn_sdot4(wl0, xp1[0], d1, false); d1 = __builtin_amdgcn_sdot4(wh0, xp1[4], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl1, xp1[1], d1, false); d1 = __builtin_amdgcn_sdot4(wh1, xp1[5], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl2, xp1[2], d1, false); d1 = __builtin_amdgcn_sdot4(wh2, xp1[6], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl3, xp1[3], d1, false); d1 = __builtin_amdgcn_sdot4(wh3, xp1[7], d1, false);
            acc1 += wf0.x * xf1.x * (float)d1 + wf0.y * xf1.y;
        }
        // b1
        {
            int wl0 = wq1.x & 0x0F0F0F0Fu, wh0 = (wq1.x >> 4) & 0x0F0F0F0Fu;
            int wl1 = wq1.y & 0x0F0F0F0Fu, wh1 = (wq1.y >> 4) & 0x0F0F0F0Fu;
            int wl2 = wq1.z & 0x0F0F0F0Fu, wh2 = (wq1.z >> 4) & 0x0F0F0F0Fu;
            int wl3 = wq1.w & 0x0F0F0F0Fu, wh3 = (wq1.w >> 4) & 0x0F0F0F0Fu;

            float2 xf0 = __half22float2(s_xds[0][b1]); const int* xp0 = s_xqs[0] + (b1 << 3);
            int d0 = 0;
            d0 = __builtin_amdgcn_sdot4(wl0, xp0[0], d0, false); d0 = __builtin_amdgcn_sdot4(wh0, xp0[4], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl1, xp0[1], d0, false); d0 = __builtin_amdgcn_sdot4(wh1, xp0[5], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl2, xp0[2], d0, false); d0 = __builtin_amdgcn_sdot4(wh2, xp0[6], d0, false);
            d0 = __builtin_amdgcn_sdot4(wl3, xp0[3], d0, false); d0 = __builtin_amdgcn_sdot4(wh3, xp0[7], d0, false);
            acc0 += wf1.x * xf0.x * (float)d0 + wf1.y * xf0.y;

            float2 xf1 = __half22float2(s_xds[1][b1]); const int* xp1 = s_xqs[1] + (b1 << 3);
            int d1 = 0;
            d1 = __builtin_amdgcn_sdot4(wl0, xp1[0], d1, false); d1 = __builtin_amdgcn_sdot4(wh0, xp1[4], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl1, xp1[1], d1, false); d1 = __builtin_amdgcn_sdot4(wh1, xp1[5], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl2, xp1[2], d1, false); d1 = __builtin_amdgcn_sdot4(wh2, xp1[6], d1, false);
            d1 = __builtin_amdgcn_sdot4(wl3, xp1[3], d1, false); d1 = __builtin_amdgcn_sdot4(wh3, xp1[7], d1, false);
            acc1 += wf1.x * xf1.x * (float)d1 + wf1.y * xf1.y;
        }

        float sum0 = wave64_sum_dpp(acc0);
        float sum1 = wave64_sum_dpp(acc1);
        if (lane_id == 0) {
            s_out[0][wave_id * 4 + r] = sum0;
            s_out[1][wave_id * 4 + r] = sum1;
        }
    }
    __syncthreads();

    if (tid < 128) {
        int m = tid >> 6;
        int j = tid & 63;
        int c = j >> 4;
        int r = j & 15;
        res_hc_2[m * 8192 + c * 2048 + base_row + r] += s_out[m][r] * s_inj[m][c];
    }
}

// ============================================================================
// 6. f16_gemv_m2: grid((rows+3)/4, 1, 1), block(256)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemv_m2(
    const half*  __restrict__ w_f16,
    const float* __restrict__ x_2,
    float*       __restrict__ y_2,
    int rows,
    int k
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* row_ptr = (const uint4*)(w_f16 + (size_t)row * (size_t)k);
    const float4* x0_ptr = (const float4*)x_2;
    const float4* x1_ptr = (const float4*)(x_2 + k);
    int k8 = k >> 3;
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane_id; i < k8; i += 64) {
        uint4 wv = row_ptr[i];
        const half2* h = (const half2*)&wv;
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]);
        float2 f3 = __half22float2(h[3]);

        float4 xa0 = x0_ptr[i << 1], xa1 = x0_ptr[(i << 1) + 1];
        a0 += f0.x * xa0.x + f0.y * xa0.y + f1.x * xa0.z + f1.y * xa0.w
            + f2.x * xa1.x + f2.y * xa1.y + f3.x * xa1.z + f3.y * xa1.w;

        float4 xb0 = x1_ptr[i << 1], xb1 = x1_ptr[(i << 1) + 1];
        a1 += f0.x * xb0.x + f0.y * xb0.y + f1.x * xb0.z + f1.y * xb0.w
            + f2.x * xb1.x + f2.y * xb1.y + f3.x * xb1.z + f3.y * xb1.w;
    }
    float s0 = wave64_sum_dpp(a0);
    float s1 = wave64_sum_dpp(a1);
    if (lane_id == 0) {
        y_2[row] = s0;
        y_2[rows + row] = s1;
    }
}

// ============================================================================
// 7. gdn_conv_l2_norm_m2: grid(64, 1, 1), block(128)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void gdn_conv_l2_norm_m2(
    const float* __restrict__ qkv_2,     // [2 * 12288]
    const float* __restrict__ ba_2,      // [2 * 64]
    const float* __restrict__ conv1d_w,  // [8192 * 4]
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float*       __restrict__ conv_hist, // [3 * 8192]
    float*       __restrict__ conv_snap0,// [3 * 8192]
    const int*   __restrict__ state,     // state[1] = pos0 % 3
    float*       __restrict__ q_2,       // [2 * 2048]
    float*       __restrict__ k_2,       // [2 * 2048]
    float*       __restrict__ v_2,       // [2 * 4096]
    float*       __restrict__ beta_2,    // [2 * 32]
    float*       __restrict__ gate_2     // [2 * 32]
) {
    __shared__ float s_buf[128];
    __shared__ float s_w[2];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int ch = b * 128 + tid;
    int h0 = state[1];
    int h1 = (h0 + 1) % 3;
    int h2 = (h0 + 2) % 3;

    // TRAPPOLA #5: Conv1D ha 4 tap esatti! Carichiamo tutti e 3 gli slot storici [h0, h1, h2] + x_cur.
    float ch0 = conv_hist[h0 * 8192 + ch];
    float ch1 = conv_hist[h1 * 8192 + ch];
    float ch2 = conv_hist[h2 * 8192 + ch];
    float x0 = qkv_2[ch];
    float x1 = qkv_2[12288 + ch];

    // Snapshot post-m=0 conv_hist per rollback O(1) (slot h0 aggiornato a x0)
    conv_snap0[h0 * 8192 + ch] = x0;
    conv_snap0[h1 * 8192 + ch] = ch1;
    conv_snap0[h2 * 8192 + ch] = ch2;

    // Stato finale post-m=1 in conv_hist: slot h0=x0, slot h1=x1, slot h2=ch2 (immutato)
    conv_hist[h0 * 8192 + ch] = x0;
    conv_hist[h1 * 8192 + ch] = x1;

    const float* wp = conv1d_w + ch * 4;
    float w1 = wp[1], w2 = wp[2], w3 = wp[3];

    // m = 0: finestra 3-tap [ch1, ch2, x0] identica a gdn_conv_l2_norm_g e prefill_tiled
    float y0 = fast_silu(w1 * ch1 + w2 * ch2 + w3 * x0);
    if (b < 32) {
        s_buf[tid] = y0;
        __syncthreads();
        float ss = wave64_sum_dpp(y0 * y0);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        __syncthreads();
        float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        if (b < 16) q_2[b * 128 + tid] = s_buf[tid] * inv;
        else        k_2[(b - 16) * 128 + tid] = s_buf[tid] * inv;
        __syncthreads();
    } else {
        v_2[(b - 32) * 128 + tid] = y0;
    }

    // m = 1: finestra ruotata 3-tap [ch2, x0, x1] identica a B=1 al passo successivo
    float y1 = fast_silu(w1 * ch2 + w2 * x0 + w3 * x1);
    if (b < 32) {
        s_buf[tid] = y1;
        __syncthreads();
        float ss = wave64_sum_dpp(y1 * y1);
        if ((tid & 63) == 0) s_w[tid >> 6] = ss;
        __syncthreads();
        float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
        if (b < 16) q_2[2048 + b * 128 + tid] = s_buf[tid] * inv;
        else        k_2[2048 + (b - 16) * 128 + tid] = s_buf[tid] * inv;
    } else {
        v_2[4096 + (b - 32) * 128 + tid] = y1;
    }

    if (b == 0 && tid < 32) {
        float db = dt_bias[tid], sa = ssm_a[tid];
        float b0_raw = ba_2[tid], a0_raw = ba_2[32 + tid];
        beta_2[tid] = fast_sigmoid(b0_raw);
        // Allineamento IEEE-754 bit-exact con gdn_conv_l2_norm_g (log1pf vs __logf)
        gate_2[tid] = sa * log1pf(__expf(a0_raw + db));

        float b1_raw = ba_2[64 + tid], a1_raw = ba_2[64 + 32 + tid];
        beta_2[32 + tid] = fast_sigmoid(b1_raw);
        gate_2[32 + tid] = sa * log1pf(__expf(a1_raw + db));
    }
}

// ============================================================================
// 8. gdn_state_step_q8_m2: grid(32, 1, 1), block(512) -> 1 read, VGPR m_reg[16], zero spill!
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_state_step_q8_m2(
    const float* __restrict__ q_2,
    const float* __restrict__ k_2,
    const float* __restrict__ v_2,
    const float* __restrict__ qkv_2,        // z_m a qkv_2 + m*12288 + 8192
    const float* __restrict__ beta_2,
    const float* __restrict__ gate_2,
    const float* __restrict__ ssm_norm,
    half*        __restrict__ state_m,
    half*        __restrict__ state_m_snap0,
    int*         __restrict__ out_qs_2,     // [2 * 128 * 8]
    half2*       __restrict__ out_ds_2      // [2 * 128]
) {
    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_oval[128];
    __shared__ float s_w[4];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int j = tid >> 2;
    int q_col = tid & 3;
    int hk = h & 15;
    int col_base = q_col * 16;

    half2* M_row2 = (half2*)(state_m + ((size_t)h * 128 + j) * 128) + col_base;
    half2* S0_row2 = (half2*)(state_m_snap0 + ((size_t)h * 128 + j) * 128) + col_base;

    half2 m_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) m_reg[i] = M_row2[i];

    // m = 0
    if (tid < 128) {
        s_k[tid] = k_2[hk * 128 + tid];
        s_q[tid] = q_2[hk * 128 + tid];
    }
    __syncthreads();
    {
        float decay = __expf(gate_2[h]);
        float beta  = beta_2[h];
        float vj    = v_2[h * 128 + j];
        const float2* sk2 = (const float2*)s_k + col_base;
        const float2* sq2 = (const float2*)s_q + col_base;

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
            half2 hnew = __float22half2_rn(mv);
            m_reg[i] = hnew;
            S0_row2[i] = hnew;
            mq += mv.x * qv.x + mv.y * qv.y;
        }
        mq += __shfl_xor(mq, 1, 64);
        mq += __shfl_xor(mq, 2, 64);
        if (q_col == 0) s_oval[j] = mq * 0.0883883476f;
    }
    __syncthreads();
    if (tid < 128) {
        float o_val = s_oval[tid];
        float wsum = wave64_sum_dpp(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();
    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        float z = qkv_2[8192 + h * 128 + tid];
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid(z);
        int gb = h * 4 + (tid >> 5);
        quantize_q8_32lanes(out_v, tid & 31, out_qs_2 + gb * 8, out_ds_2 + gb);
    }
    __syncthreads();

    // m = 1
    if (tid < 128) {
        s_k[tid] = k_2[2048 + hk * 128 + tid];
        s_q[tid] = q_2[2048 + hk * 128 + tid];
    }
    __syncthreads();
    {
        float decay = __expf(gate_2[32 + h]);
        float beta  = beta_2[32 + h];
        float vj    = v_2[4096 + h * 128 + j];
        const float2* sk2 = (const float2*)s_k + col_base;
        const float2* sq2 = (const float2*)s_q + col_base;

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
            M_row2[i] = __float22half2_rn(mv);
            mq += mv.x * qv.x + mv.y * qv.y;
        }
        mq += __shfl_xor(mq, 1, 64);
        mq += __shfl_xor(mq, 2, 64);
        if (q_col == 0) s_oval[j] = mq * 0.0883883476f;
    }
    __syncthreads();
    if (tid < 128) {
        float o_val = s_oval[tid];
        float wsum = wave64_sum_dpp(o_val * o_val);
        if ((tid & 63) == 0) s_w[tid >> 6] = wsum;
    }
    __syncthreads();
    if (tid < 128) {
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        float z = qkv_2[12288 + 8192 + h * 128 + tid];
        float out_v = (s_oval[tid] * rms_inv * ssm_norm[tid]) * fast_sigmoid(z);
        int gb = 128 + h * 4 + (tid >> 5);
        quantize_q8_32lanes(out_v, tid & 31, out_qs_2 + gb * 8, out_ds_2 + gb);
    }
}

// ============================================================================
// 9. QSA RoPE (NeoX half-split!), Sparse Indexer 200K, Flash Decode Split & Reduce M=2
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void qsa_qkv_rope_store_m2(
    const float* __restrict__ qkv_9216_2,  // se stride=9216, altrimenti q_full_2
    const float* __restrict__ k_raw_2,     // usato solo se use_fused == 0
    const float* __restrict__ v_raw_2,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int*   __restrict__ state,       // state[0] = pos0
    float*       __restrict__ q_out_2,     // [2 * 4096]
    float*       __restrict__ gate_out_2,  // [2 * 4096]
    half*        __restrict__ k_cache,
    half*        __restrict__ v_cache,
    int                       use_fused
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int m = blockIdx.y;
    int pos = state[0] + m;
    int b = blockIdx.x, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    const float* qf = use_fused ? (qkv_9216_2 + m * 9216) : (qkv_9216_2 + m * 8192);
    const float* kr = use_fused ? (qkv_9216_2 + m * 9216 + 8192) : (k_raw_2 + m * 512);
    const float* vr = use_fused ? (qkv_9216_2 + m * 9216 + 8704) : (v_raw_2 + m * 512);

    const float* src = (b < 16) ? (qf + b * 512) : (kr + (b - 16) * 256);
    const float* nw  = (b < 16) ? q_norm_w : k_norm_w;
    float x = src[tid];
    float wsum = wave64_sum_dpp(x * x);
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
        q_out_2[m * 4096 + b * 256 + tid] = out_v;
        gate_out_2[m * 4096 + b * 256 + tid] = qf[b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        size_t coff = ((size_t)pos * 2 + kv) * 256 + tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(vr[kv * 256 + tid]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void qsa_indexer_prep_m2(
    const float* __restrict__ q_idx_2,      // [2 * 512]
    const float* __restrict__ k_raw_2,      // [2 * 128]
    const float* __restrict__ q_norm_w,     // [128]
    const float* __restrict__ k_norm_w,     // [128]
    const int*   __restrict__ state,        // state[0] = pos0
    float*       __restrict__ k_raw_ring,   // [4 * 128]
    float*       __restrict__ k_ring_snap0, // [4 * 128]
    int*         __restrict__ out_q_qs_2,   // [2 * 16 * 8]
    half2*       __restrict__ out_q_ds_2,   // [2 * 16]
    int*         __restrict__ pool_qs,      // [max_blocks * 4 * 8]
    half*        __restrict__ pool_d        // [max_blocks * 4]
) {
    __shared__ float s_red[2];
    __shared__ float s_vec[128];
    int blk = blockIdx.x; // 0..8: 0..3 -> m=0 q, 4..7 -> m=1 q, 8 -> k_ring & pool
    int tid = threadIdx.x;

    if (blk < 8) {
        int m = blk >> 2;
        int b = blk & 3;
        int pos = state[0] + m;
        float x = q_idx_2[m * 512 + b * 128 + tid];
        float wsum = wave64_sum_dpp(x * x);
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
        int gb = m * 16 + b * 4 + (tid >> 5);
        quantize_q8_32lanes(out_v, tid & 31, out_q_qs_2 + gb * 8, out_q_ds_2 + gb);
        return;
    }

    // blk == 8: aggiorna k_raw_ring per m=0 -> snapshot k_ring_snap0 -> aggiorna m=1
    int pos0 = state[0];
    for (int m = 0; m < 2; ++m) {
        int pos = pos0 + m;
        int slot = pos & 3;
        float kv = k_raw_2[m * 128 + tid];
        k_raw_ring[slot * 128 + tid] = kv;
        __syncthreads();
        if (slot == 3) {
            float mean_k = 0.25f * (
                k_raw_ring[0 * 128 + tid] + k_raw_ring[1 * 128 + tid] +
                k_raw_ring[2 * 128 + tid] + k_raw_ring[3 * 128 + tid]
            );
            float wsum = wave64_sum_dpp(mean_k * mean_k);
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
        if (m == 0) {
            for (int s = 0; s < 4; ++s) k_ring_snap0[s * 128 + tid] = k_raw_ring[s * 128 + tid];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void qsa_indexer_score_blocks_m2(
    const int*   __restrict__ q_qs_2,       // [2 * 16 * 8]
    const half2* __restrict__ q_ds_2,       // [2 * 16]
    const int*   __restrict__ pool_qs,
    const half*  __restrict__ pool_d,
    const int*   __restrict__ state,        // state[0] = pos0
    float*       __restrict__ out_scores_2, // [2 * max_blocks]
    int*         __restrict__ out_hist_2,   // [2 * 1024]
    int                       max_blocks
) {
    int pos0 = state[0];
    int pos1 = pos0 + 1;
    if (pos1 < 2048) return;
    int n_pool_0 = (pos0 >= 2048) ? ((pos0 + 1) >> 2) : 0;
    int n_pool_1 = (pos1 + 1) >> 2;

    __shared__ int   s_qqs[2][16 * 8];
    __shared__ half2 s_qds[2][16];
    __shared__ int   s_hist[2][1024];

    int tid = threadIdx.x;
    if (tid < 128) {
        s_qqs[0][tid] = q_qs_2[tid];
        s_qqs[1][tid] = q_qs_2[128 + tid];
    }
    if (tid < 32) {
        int m = tid >> 4;
        s_qds[m][tid & 15] = q_ds_2[tid];
    }
    for (int k = 0; k < 4; ++k) {
        s_hist[0][tid + k * 256] = 0;
        s_hist[1][tid + k * 256] = 0;
    }
    __syncthreads();

    int wave_id = tid >> 6;
    int lane = tid & 63;
    int blk_in_wave = lane >> 2;
    int k4 = lane & 3;
    int g_wave = blockIdx.x * 4 + wave_id;
    int stride = 120 * 4 * 16;

    float qd0[4], qd1[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int qb = h * 4 + k4;
        qd0[h] = __half2float(s_qds[0][qb].x);
        qd1[h] = __half2float(s_qds[1][qb].x);
    }

    for (int b = g_wave * 16 + blk_in_wave; b < n_pool_1; b += stride) {
        size_t gb = (size_t)b * 4 + k4;
        int4 k0 = ((const int4*)pool_qs)[gb * 2];
        int4 k1 = ((const int4*)pool_qs)[gb * 2 + 1];
        float kd = __half2float(pool_d[gb]);

        float tot1 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int4* qp1 = (const int4*)(s_qqs[1] + (h * 4 + k4) * 8);
            int4 q0 = qp1[0], q1 = qp1[1];
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(k0.x, q0.x, dot, false); dot = __builtin_amdgcn_sdot4(k0.y, q0.y, dot, false);
            dot = __builtin_amdgcn_sdot4(k0.z, q0.z, dot, false); dot = __builtin_amdgcn_sdot4(k0.w, q0.w, dot, false);
            dot = __builtin_amdgcn_sdot4(k1.x, q1.x, dot, false); dot = __builtin_amdgcn_sdot4(k1.y, q1.y, dot, false);
            dot = __builtin_amdgcn_sdot4(k1.z, q1.z, dot, false); dot = __builtin_amdgcn_sdot4(k1.w, q1.w, dot, false);
            float hs = qd1[h] * kd * (float)dot;
            hs += __shfl_xor(hs, 1, 64); hs += __shfl_xor(hs, 2, 64);
            if (k4 == 0) tot1 += fmaxf(0.0f, hs);
        }
        if (k4 == 0) {
            float sc1 = tot1 * 0.0883883476f;
            out_scores_2[(size_t)max_blocks + b] = sc1;
            atomicAdd(&s_hist[1][idx_score_to_bin(__float_as_uint(sc1))], 1);
        }

        if (b < n_pool_0) {
            float tot0 = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int4* qp0 = (const int4*)(s_qqs[0] + (h * 4 + k4) * 8);
                int4 q0 = qp0[0], q1 = qp0[1];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(k0.x, q0.x, dot, false); dot = __builtin_amdgcn_sdot4(k0.y, q0.y, dot, false);
                dot = __builtin_amdgcn_sdot4(k0.z, q0.z, dot, false); dot = __builtin_amdgcn_sdot4(k0.w, q0.w, dot, false);
                dot = __builtin_amdgcn_sdot4(k1.x, q1.x, dot, false); dot = __builtin_amdgcn_sdot4(k1.y, q1.y, dot, false);
                dot = __builtin_amdgcn_sdot4(k1.z, q1.z, dot, false); dot = __builtin_amdgcn_sdot4(k1.w, q1.w, dot, false);
                float hs = qd0[h] * kd * (float)dot;
                hs += __shfl_xor(hs, 1, 64); hs += __shfl_xor(hs, 2, 64);
                if (k4 == 0) tot0 += fmaxf(0.0f, hs);
            }
            if (k4 == 0) {
                float sc0 = tot0 * 0.0883883476f;
                out_scores_2[b] = sc0;
                atomicAdd(&s_hist[0][idx_score_to_bin(__float_as_uint(sc0))], 1);
            }
        }
    }
    __syncthreads();
    for (int k = tid; k < 1024; k += 256) {
        int h0 = s_hist[0][k]; if (h0 > 0) atomicAdd(&out_hist_2[k], h0);
        int h1 = s_hist[1][k]; if (h1 > 0) atomicAdd(&out_hist_2[1024 + k], h1);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_indexer_cand_filter_m2(
    const float*  __restrict__ scores_2,
    const int*    __restrict__ hist_2,
    const int*    __restrict__ state,
    unsigned int* __restrict__ cand_u_2,
    int*          __restrict__ cand_b_2,
    int*          __restrict__ cand_cnt_2,
    int                        max_blocks
) {
    int m = blockIdx.y;
    int pos = state[0] + m;
    if (pos < 2048) return;
    int n_pool = (pos + 1) >> 2;
    int tail_len = (pos + 1) & 3;
    int n_top = (tail_len == 0) ? 512 : 511;

    const float* scores = scores_2 + (size_t)m * (size_t)max_blocks;
    const int* hist1024 = hist_2 + m * 1024;
    unsigned int* cand_u = cand_u_2 + m * 16384;
    int* cand_b = cand_b_2 + m * 16384;
    int* cand_cnt = cand_cnt_2 + m;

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
        int r = n_top, ch = 0;
        for (int bin = 1023; bin >= 0; --bin) {
            int c = s_bin[bin];
            if (c >= r) { ch = bin; break; }
            r -= c;
        }
        s_chosen_bin = ch;
        s_tlow = idx_bin_to_umin(ch);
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
                if (slot < 16384) { cand_u[slot] = u; cand_b[slot] = b; }
            }
        }
        return;
    }
    for (int b = gid; b < n_pool; b += stride) {
        unsigned int u = __float_as_uint(fmaxf(0.0f, scores[b]));
        if (u >= t_low) {
            int slot = atomicAdd(cand_cnt, 1);
            if (slot < 16384) { cand_u[slot] = u; cand_b[slot] = b; }
        }
    }
}

extern "C" __global__ __launch_bounds__(1024, 1)
void qsa_indexer_select_top2048_m2(
    const float*        __restrict__ scores_2,
    const unsigned int* __restrict__ cand_u_2,
    const int*          __restrict__ cand_b_2,
    int*                __restrict__ cand_cnt_2,
    int*                __restrict__ hist_2,
    const int*          __restrict__ state,
    int*                __restrict__ out_sel_2,
    int                              max_blocks
) {
    int m = blockIdx.y;
    int pos = state[0] + m;
    int tid = threadIdx.x;
    int* hist1024 = hist_2 + m * 1024;
    int* cand_cnt_ptr = cand_cnt_2 + m;
    int* out_sel_idxs = out_sel_2 + m * 2048;

    hist1024[tid] = 0;

    if (pos < 2048) {
        if (tid == 0) *cand_cnt_ptr = 0;
        for (int i = tid; i <= pos; i += 1024) out_sel_idxs[i] = i;
        return;
    }

    const float* scores = scores_2 + (size_t)m * (size_t)max_blocks;
    const unsigned int* cand_u = cand_u_2 + m * 16384;
    const int* cand_b = cand_b_2 + m * 16384;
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

    unsigned int prefix = 0u, mask = 0u;
    int rem = n_top, sub_h = tid >> 8;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        s_hist[sub_h][tid & 255] = 0;
        __syncthreads();
        for (int idx = tid; idx < n_items; idx += 1024) {
            unsigned int u = use_cands ? cand_u[idx] : __float_as_uint(fmaxf(0.0f, scores[idx]));
            if ((u & mask) == prefix) atomicAdd(&s_hist[sub_h][(u >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid < 256) s_bin[tid] = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
        __syncthreads();
        if (tid == 0) {
            int r = rem, ch = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int c = s_bin[bin];
                if (c >= r) { ch = bin; break; }
                r -= c;
            }
            s_chosen = ch; s_rem = r;
        }
        __syncthreads();
        prefix |= ((unsigned int)s_chosen << shift);
        mask |= (0xFFu << shift);
        rem = s_rem;
    }

    if (tid == 0) { s_out_cnt = 0; s_tie_cnt = 0; *cand_cnt_ptr = 0; }
    __syncthreads();

    for (int idx = tid; idx < n_items; idx += 1024) {
        unsigned int u = use_cands ? cand_u[idx] : __float_as_uint(fmaxf(0.0f, scores[idx]));
        int b = use_cands ? cand_b[idx] : idx;
        bool take = (u > prefix);
        if (u == prefix && atomicAdd(&s_tie_cnt, 1) < rem) take = true;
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

extern "C" __global__ __launch_bounds__(64, 16)
void qsa_flash_decode_split_m2(
    const float* __restrict__ q_all_2,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ sel_idxs_2,
    const int*   __restrict__ state,
    float*       __restrict__ part_m_2,
    float*       __restrict__ part_l_2,
    float*       __restrict__ part_acc_2
) {
    int h = blockIdx.x, s = blockIdx.y, m = blockIdx.z;
    int pos = state[0] + m;
    // Allineamento bit-exact con Qwen4Engine::forward_token (n_sel tail-aware e n_split a blocchi di 32)
    int n_sel = (pos < 2048) ? (pos + 1)
              : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));
    int n_split = (n_sel + 31) / 32;
    if (n_split < 1) n_split = 1;
    if (n_split > 32) n_split = 32;
    if (s >= n_split) return;

    int kv = h >> 3, lane = threadIdx.x, d0 = lane * 4;
    const float* qh = q_all_2 + m * 4096 + h * 256 + d0;
    const int* sel_idxs = sel_idxs_2 + m * 2048;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];

    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = start;
    for (; i + 3 < end; i += 4) {
        int p0 = sel_idxs[i + 0], p1 = sel_idxs[i + 1], p2 = sel_idxs[i + 2], p3 = sel_idxs[i + 3];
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
            float score = wave64_sum_dpp(qk) * 0.0625f;
            float m_new = fmaxf(m_max, score);
            float alpha = __expf(m_max - m_new);
            float p = __expf(score - m_new);
            float2 vf01 = __half22float2(*(const half2*)vp);
            float2 vf23 = __half22float2(*(const half2*)(vp + 2));
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * vf01.x; a1 = a1 * alpha + p * vf01.y;
            a2 = a2 * alpha + p * vf23.x; a3 = a3 * alpha + p * vf23.y;
            m_max = m_new;
        }
    }
    for (; i < end; ++i) {
        int kp_pos = sel_idxs[i];
        size_t coff = ((size_t)kp_pos * 2 + kv) * 256 + d0;
        float2 kf01 = __half22float2(*(const half2*)(k_cache + coff));
        float2 kf23 = __half22float2(*(const half2*)(k_cache + coff + 2));
        float qk = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        float score = wave64_sum_dpp(qk) * 0.0625f;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float p = __expf(score - m_new);
        float2 vf01 = __half22float2(*(const half2*)(v_cache + coff));
        float2 vf23 = __half22float2(*(const half2*)(v_cache + coff + 2));
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * vf01.x; a1 = a1 * alpha + p * vf01.y;
        a2 = a2 * alpha + p * vf23.x; a3 = a3 * alpha + p * vf23.y;
        m_max = m_new;
    }
    int out_i = (m * 16 + h) * 32 + s;
    part_m_2[out_i] = m_max;
    part_l_2[out_i] = l_sum;
    float* pa = part_acc_2 + (size_t)out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_reduce_q8_m2(
    const float* __restrict__ part_m_2,
    const float* __restrict__ part_l_2,
    const float* __restrict__ part_acc_2,
    const float* __restrict__ gate_all_2,
    const int*   __restrict__ state,
    int*         __restrict__ out_qs_2,
    half2*       __restrict__ out_ds_2
) {
    int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    int pos = state[0] + m;
    int n_sel = (pos < 2048) ? (pos + 1)
              : ((((pos + 1) & 3) == 0) ? 2048 : (2044 + ((pos + 1) & 3)));
    int n_split = (n_sel + 31) / 32;
    if (n_split < 1) n_split = 1;
    if (n_split > 32) n_split = 32;

    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m_2[(m * 16 + h) * 32 + s]);
    float l_g = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        int idx = (m * 16 + h) * 32 + s;
        float alpha = __expf(part_m_2[idx] - m_g);
        l_g += part_l_2[idx] * alpha;
        acc += part_acc_2[(size_t)idx * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float out_v = o * fast_sigmoid(gate_all_2[m * 4096 + h * 256 + tid]);
    int gb = m * 128 + h * 8 + (tid >> 5);
    quantize_q8_32lanes(out_v, tid & 31, out_qs_2 + gb * 8, out_ds_2 + gb);
}

// ============================================================================
// 10. Router FP16 M=2 & Deduplicated Union Top-8 Selection
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_gemv_f16_m2(
    const half*  __restrict__ w_gate_inp,
    const half*  __restrict__ w_gate_inp_sh,
    const float* __restrict__ cur_2,
    float*       __restrict__ out_logits_2
) {
    __shared__ float s_x[2][2048];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    ((float4*)s_x[0])[tid]       = ((const float4*)cur_2)[tid];
    ((float4*)s_x[0])[tid + 256] = ((const float4*)cur_2)[tid + 256];
    ((float4*)s_x[1])[tid]       = ((const float4*)(cur_2 + 2048))[tid];
    ((float4*)s_x[1])[tid + 256] = ((const float4*)(cur_2 + 2048))[tid + 256];
    __syncthreads();

    const float4* sx0 = (const float4*)s_x[0];
    const float4* sx1 = (const float4*)s_x[1];
    int base_e = blockIdx.x * 8;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int expert = base_e + wave_id * 2 + r;
        const uint4* wr = (const uint4*)(w_gate_inp + (size_t)expert * 2048);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b = lane + (j << 6);
            uint4 wv = wr[b];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
            float4 x00 = sx0[b * 2], x01 = sx0[b * 2 + 1];
            float4 x10 = sx1[b * 2], x11 = sx1[b * 2 + 1];
            a0 += f0.x * x00.x + f0.y * x00.y + f1.x * x00.z + f1.y * x00.w
                + f2.x * x01.x + f2.y * x01.y + f3.x * x01.z + f3.y * x01.w;
            a1 += f0.x * x10.x + f0.y * x10.y + f1.x * x10.z + f1.y * x10.w
                + f2.x * x11.x + f2.y * x11.y + f3.x * x11.z + f3.y * x11.w;
        }
        float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1);
        if (lane == 0) {
            out_logits_2[expert] = s0;
            out_logits_2[257 + expert] = s1;
        }
    }
    if (blockIdx.x == 0 && wave_id == 0) {
        const uint4* wr = (const uint4*)w_gate_inp_sh;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b = lane + (j << 6);
            uint4 wv = wr[b];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
            float4 x00 = sx0[b * 2], x01 = sx0[b * 2 + 1];
            float4 x10 = sx1[b * 2], x11 = sx1[b * 2 + 1];
            a0 += f0.x * x00.x + f0.y * x00.y + f1.x * x00.z + f1.y * x00.w
                + f2.x * x01.x + f2.y * x01.y + f3.x * x01.z + f3.y * x01.w;
            a1 += f0.x * x10.x + f0.y * x10.y + f1.x * x10.z + f1.y * x10.w
                + f2.x * x11.x + f2.y * x11.y + f3.x * x11.z + f3.y * x11.w;
        }
        float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1);
        if (lane == 0) {
            out_logits_2[256] = s0;
            out_logits_2[257 + 256] = s1;
        }
    }
}

// Launch: grid(1, 1, 1), block(128, 1, 1) -> 2 wave parallele (wave 0 = m=0, wave 1 = m=1) + union in LDS!
// Elimina sia la serializzazione m=0/m=1 sia i load HBM2 non cachati nel loop di deduplicazione.
extern "C" __global__ __launch_bounds__(128, 4)
void moe_router_top8_union_m2(
    const float* __restrict__ in_logits_2,
    int*         __restrict__ out_exp_ids_2,   // [16]
    float*       __restrict__ out_exp_w_2,     // [18] (9 per token)
    int*         __restrict__ out_u_eids,      // [16] (-1 se padding)
    int*         __restrict__ out_u_slot0,     // [16] (-1 o 0..7)
    int*         __restrict__ out_u_slot1,     // [16] (-1 o 0..7)
    float*       __restrict__ out_u_w0,        // [16]
    float*       __restrict__ out_u_w1         // [16]
) {
    __shared__ int   s_ids[2][8];
    __shared__ float s_w[2][9];
    __shared__ int   s_ue[16], s_us0[16], s_us1[16];
    __shared__ float s_uw0[16], s_uw1[16];

    int tid = threadIdx.x;
    int m = tid >> 6;       // 0 o 1 in parallelo!
    int lane = tid & 63;

    const float* in_logits = in_logits_2 + m * 257;
    float v0 = in_logits[lane], v1 = in_logits[64 + lane];
    float v2 = in_logits[128 + lane], v3 = in_logits[192 + lane];
    float sh_logit = (lane == 0) ? in_logits[256] : 0.0f;
    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float gmax = wave64_max_dpp(lmax);
    float e0 = __expf(v0 - gmax), e1 = __expf(v1 - gmax), e2 = __expf(v2 - gmax), e3 = __expf(v3 - gmax);
    float inv_sum = 1.0f / wave64_sum_dpp(e0 + e1 + e2 + e3);
    float p[4] = { e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum };
    float top_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float g_bv = wave64_max_dpp(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])));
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
        if (lane == 0) { s_ids[m][k] = cand; s_w[m][k] = g_bv; }
        top_sum += g_bv;
    }
    if (lane == 0) {
        s_w[m][8] = fast_sigmoid(sh_logit);
        float inv_top = 1.0f / top_sum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s_w[m][k] *= inv_top;
    }
    __syncthreads();

    if (tid < 16) {
        int m_out = tid >> 3, k_out = tid & 7;
        out_exp_ids_2[tid] = s_ids[m_out][k_out];
    }
    if (tid < 18) {
        int m_out = (tid >= 9) ? 1 : 0;
        int k_out = (tid >= 9) ? (tid - 9) : tid;
        out_exp_w_2[tid] = s_w[m_out][k_out];
    }
    if (tid < 8) {
        s_ue[tid] = s_ids[0][tid];
        s_us0[tid] = tid;
        s_us1[tid] = -1;
        s_uw0[tid] = s_w[0][tid];
        s_uw1[tid] = 0.0f;
        s_ue[8 + tid] = -1;
        s_us0[8 + tid] = -1;
        s_us1[8 + tid] = -1;
        s_uw0[8 + tid] = 0.0f;
        s_uw1[8 + tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int u_cnt = 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int eid = s_ids[1][k];
            float w = s_w[1][k];
            int found = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (s_ue[j] == eid) { found = j; break; }
            }
            if (found >= 0) {
                s_us1[found] = k;
                s_uw1[found] = w;
            } else {
                s_ue[u_cnt] = eid;
                s_us1[u_cnt] = k;
                s_uw1[u_cnt] = w;
                u_cnt++;
            }
        }
    }
    __syncthreads();

    if (tid < 16) {
        out_u_eids[tid]  = s_ue[tid];
        out_u_slot0[tid] = s_us0[tid];
        out_u_slot1[tid] = s_us1[tid];
        out_u_w0[tid]    = s_uw0[tid];
        out_u_w1[tid]    = s_uw1[tid];
    }
}

// ============================================================================
// 11. moe_gate_up_swiglu_q4_m2: grid(16, 17, 1), block(256)
//     Union deduplicato su max 16 routed + 1 shared (peso wg/wu letto 1 volta!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_q4_m2(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const uint4* __restrict__ wgsh_qs, const half2* __restrict__ wgsh_dm,
    const uint4* __restrict__ wush_qs, const half2* __restrict__ wush_dm,
    const int*   __restrict__ x_qs_2,  const half2* __restrict__ x_ds_2,
    const int*   __restrict__ u_eids,
    const int*   __restrict__ u_slot0,
    const int*   __restrict__ u_slot1,
    int*         __restrict__ out_mid_qs_2, // [2 * 9 * 16 * 8]
    half2*       __restrict__ out_mid_ds_2  // [2 * 9 * 16]
) {
    int slot = blockIdx.y; // 0..15 routed union, 16 shared
    int eid = (slot < 16) ? u_eids[slot] : 0;
    if (eid < 0) return;

    int s0 = (slot < 16) ? u_slot0[slot] : 8;
    int s1 = (slot < 16) ? u_slot1[slot] : 8;

    __shared__ float s_mid[2][32];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int base_row = blockIdx.x << 5;
    int b = lane_id;

    float2 xf0 = __half22float2(x_ds_2[b]);
    const int* xp0 = x_qs_2 + (b << 3);
    int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
    int x04 = xp0[4], x05 = xp0[5], x06 = xp0[6], x07 = xp0[7];

    float2 xf1 = __half22float2(x_ds_2[64 + b]);
    const int* xp1 = x_qs_2 + ((64 + b) << 3);
    int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
    int x14 = xp1[4], x15 = xp1[5], x16 = xp1[6], x17 = xp1[7];

    size_t base_off = (slot < 16)
        ? ((size_t)eid * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4* bg_qs = (slot < 16) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const half2* bg_dm = (slot < 16) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4* bu_qs = (slot < 16) ? (wu_qs + base_off) : (wush_qs + base_off);
    const half2* bu_dm = (slot < 16) ? (wu_dm + base_off) : (wush_dm + base_off);

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r_loc = (it << 2) + wave_id;
        size_t roff = (size_t)r_loc * 64;
        uint4 wqg = bg_qs[roff]; float2 gf = __half22float2(bg_dm[roff]);
        uint4 wqu = bu_qs[roff]; float2 uf = __half22float2(bu_dm[roff]);

        int gl0 = wqg.x & 0x0F0F0F0Fu, gh0 = (wqg.x >> 4) & 0x0F0F0F0Fu;
        int gl1 = wqg.y & 0x0F0F0F0Fu, gh1 = (wqg.y >> 4) & 0x0F0F0F0Fu;
        int gl2 = wqg.z & 0x0F0F0F0Fu, gh2 = (wqg.z >> 4) & 0x0F0F0F0Fu;
        int gl3 = wqg.w & 0x0F0F0F0Fu, gh3 = (wqg.w >> 4) & 0x0F0F0F0Fu;
        int ul0 = wqu.x & 0x0F0F0F0Fu, uh0 = (wqu.x >> 4) & 0x0F0F0F0Fu;
        int ul1 = wqu.y & 0x0F0F0F0Fu, uh1 = (wqu.y >> 4) & 0x0F0F0F0Fu;
        int ul2 = wqu.z & 0x0F0F0F0Fu, uh2 = (wqu.z >> 4) & 0x0F0F0F0Fu;
        int ul3 = wqu.w & 0x0F0F0F0Fu, uh3 = (wqu.w >> 4) & 0x0F0F0F0Fu;

        if (s0 >= 0) {
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(gl0, x00, dg, false); dg = __builtin_amdgcn_sdot4(gh0, x04, dg, false);
            dg = __builtin_amdgcn_sdot4(gl1, x01, dg, false); dg = __builtin_amdgcn_sdot4(gh1, x05, dg, false);
            dg = __builtin_amdgcn_sdot4(gl2, x02, dg, false); dg = __builtin_amdgcn_sdot4(gh2, x06, dg, false);
            dg = __builtin_amdgcn_sdot4(gl3, x03, dg, false); dg = __builtin_amdgcn_sdot4(gh3, x07, dg, false);
            du = __builtin_amdgcn_sdot4(ul0, x00, du, false); du = __builtin_amdgcn_sdot4(uh0, x04, du, false);
            du = __builtin_amdgcn_sdot4(ul1, x01, du, false); du = __builtin_amdgcn_sdot4(uh1, x05, du, false);
            du = __builtin_amdgcn_sdot4(ul2, x02, du, false); du = __builtin_amdgcn_sdot4(uh2, x06, du, false);
            du = __builtin_amdgcn_sdot4(ul3, x03, du, false); du = __builtin_amdgcn_sdot4(uh3, x07, du, false);
            float gs = wave64_sum_dpp(gf.x * xf0.x * (float)dg + gf.y * xf0.y);
            float us = wave64_sum_dpp(uf.x * xf0.x * (float)du + uf.y * xf0.y);
            if (lane_id == 0) s_mid[0][r_loc] = fast_silu(gs) * us;
        }
        if (s1 >= 0) {
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(gl0, x10, dg, false); dg = __builtin_amdgcn_sdot4(gh0, x14, dg, false);
            dg = __builtin_amdgcn_sdot4(gl1, x11, dg, false); dg = __builtin_amdgcn_sdot4(gh1, x15, dg, false);
            dg = __builtin_amdgcn_sdot4(gl2, x12, dg, false); dg = __builtin_amdgcn_sdot4(gh2, x16, dg, false);
            dg = __builtin_amdgcn_sdot4(gl3, x13, dg, false); dg = __builtin_amdgcn_sdot4(gh3, x17, dg, false);
            du = __builtin_amdgcn_sdot4(ul0, x10, du, false); du = __builtin_amdgcn_sdot4(uh0, x14, du, false);
            du = __builtin_amdgcn_sdot4(ul1, x11, du, false); du = __builtin_amdgcn_sdot4(uh1, x15, du, false);
            du = __builtin_amdgcn_sdot4(ul2, x12, du, false); du = __builtin_amdgcn_sdot4(uh2, x16, du, false);
            du = __builtin_amdgcn_sdot4(ul3, x13, du, false); du = __builtin_amdgcn_sdot4(uh3, x17, du, false);
            float gs = wave64_sum_dpp(gf.x * xf1.x * (float)dg + gf.y * xf1.y);
            float us = wave64_sum_dpp(uf.x * xf1.x * (float)du + uf.y * xf1.y);
            if (lane_id == 0) s_mid[1][r_loc] = fast_silu(gs) * us;
        }
    }
    __syncthreads();

    if (tid < 32) {
        if (s0 >= 0) {
            int gb0 = s0 * 16 + blockIdx.x;
            quantize_q8_32lanes(s_mid[0][tid], tid, out_mid_qs_2 + gb0 * 8, out_mid_ds_2 + gb0);
        }
        if (s1 >= 0) {
            int gb1 = (9 + s1) * 16 + blockIdx.x;
            quantize_q8_32lanes(s_mid[1][tid], tid, out_mid_qs_2 + gb1 * 8, out_mid_ds_2 + gb1);
        }
    }
}

// ============================================================================
// 12. moe_down_sdot4_hc_q4_m2: grid(128, 1, 1), block(256)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc_q4_m2(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const uint4* __restrict__ wdsh_qs, const half2* __restrict__ wdsh_dm,
    const int*   __restrict__ mid_qs_2,
    const half2* __restrict__ mid_ds_2,
    const int*   __restrict__ u_eids,
    const int*   __restrict__ u_slot0,
    const int*   __restrict__ u_slot1,
    const float* __restrict__ u_w0,
    const float* __restrict__ u_w1,
    const float* __restrict__ exp_w_2,
    const float* __restrict__ inject_2,
    float*       __restrict__ res_hc_2
) {
    __shared__ float s_out[2][16];
    __shared__ float s_inj[2][4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6, lane_id = tid & 63;
    int sub_row = lane_id >> 4, b = lane_id & 15;
    int base_row = blockIdx.x << 4;
    int row = base_row + (wave_id << 2) + sub_row;

    if (tid < 8) s_inj[tid >> 2][tid & 3] = 2.0f * fast_sigmoid(inject_2[tid]);

    float acc0 = 0.0f;
    // Accumulatori ordinati per slot1 = 0..7 di m=1 per preservare l'ordine di somma FP32 identico a B=1
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float e1_4 = 0.0f, e1_5 = 0.0f, e1_6 = 0.0f, e1_7 = 0.0f;
    for (int k = 0; k < 16; ++k) {
        int eid = u_eids[k];
        if (eid < 0) break;
        int s0 = u_slot0[k], s1 = u_slot1[k];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        uint4 wq = wd_qs[off];
        float2 df = __half22float2(wd_dm[off]);
        int wl0 = wq.x & 0x0F0F0F0Fu, wh0 = (wq.x >> 4) & 0x0F0F0F0Fu;
        int wl1 = wq.y & 0x0F0F0F0Fu, wh1 = (wq.y >> 4) & 0x0F0F0F0Fu;
        int wl2 = wq.z & 0x0F0F0F0Fu, wh2 = (wq.z >> 4) & 0x0F0F0F0Fu;
        int wl3 = wq.w & 0x0F0F0F0Fu, wh3 = (wq.w >> 4) & 0x0F0F0F0Fu;

        if (s0 >= 0) {
            int mb = s0 * 16 + b;
            float2 xf = __half22float2(mid_ds_2[mb]);
            const int* mp = mid_qs_2 + (mb << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(wl0, mp[0], dot, false); dot = __builtin_amdgcn_sdot4(wh0, mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(wl1, mp[1], dot, false); dot = __builtin_amdgcn_sdot4(wh1, mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(wl2, mp[2], dot, false); dot = __builtin_amdgcn_sdot4(wh2, mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(wl3, mp[3], dot, false); dot = __builtin_amdgcn_sdot4(wh3, mp[7], dot, false);
            acc0 += u_w0[k] * (df.x * xf.x * (float)dot + df.y * xf.y);
        }
        if (s1 >= 0) {
            int mb = (9 + s1) * 16 + b;
            float2 xf = __half22float2(mid_ds_2[mb]);
            const int* mp = mid_qs_2 + (mb << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(wl0, mp[0], dot, false); dot = __builtin_amdgcn_sdot4(wh0, mp[4], dot, false);
            dot = __builtin_amdgcn_sdot4(wl1, mp[1], dot, false); dot = __builtin_amdgcn_sdot4(wh1, mp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(wl2, mp[2], dot, false); dot = __builtin_amdgcn_sdot4(wh2, mp[6], dot, false);
            dot = __builtin_amdgcn_sdot4(wl3, mp[3], dot, false); dot = __builtin_amdgcn_sdot4(wh3, mp[7], dot, false);
            float inner1 = df.x * xf.x * (float)dot + df.y * xf.y;
            e1_0 = (s1 == 0) ? inner1 : e1_0;
            e1_1 = (s1 == 1) ? inner1 : e1_1;
            e1_2 = (s1 == 2) ? inner1 : e1_2;
            e1_3 = (s1 == 3) ? inner1 : e1_3;
            e1_4 = (s1 == 4) ? inner1 : e1_4;
            e1_5 = (s1 == 5) ? inner1 : e1_5;
            e1_6 = (s1 == 6) ? inner1 : e1_6;
            e1_7 = (s1 == 7) ? inner1 : e1_7;
        }
    }
    float acc1 = 0.0f;
    acc1 += exp_w_2[9 + 0] * e1_0;
    acc1 += exp_w_2[9 + 1] * e1_1;
    acc1 += exp_w_2[9 + 2] * e1_2;
    acc1 += exp_w_2[9 + 3] * e1_3;
    acc1 += exp_w_2[9 + 4] * e1_4;
    acc1 += exp_w_2[9 + 5] * e1_5;
    acc1 += exp_w_2[9 + 6] * e1_6;
    acc1 += exp_w_2[9 + 7] * e1_7;

    // Shared expert (slot 8) letto 1 volta per entrambi
    {
        size_t off = (size_t)row * 16 + b;
        uint4 wq = wdsh_qs[off];
        float2 df = __half22float2(wdsh_dm[off]);
        int wl0 = wq.x & 0x0F0F0F0Fu, wh0 = (wq.x >> 4) & 0x0F0F0F0Fu;
        int wl1 = wq.y & 0x0F0F0F0Fu, wh1 = (wq.y >> 4) & 0x0F0F0F0Fu;
        int wl2 = wq.z & 0x0F0F0F0Fu, wh2 = (wq.z >> 4) & 0x0F0F0F0Fu;
        int wl3 = wq.w & 0x0F0F0F0Fu, wh3 = (wq.w >> 4) & 0x0F0F0F0Fu;

        int mb0 = 8 * 16 + b;
        float2 xf0 = __half22float2(mid_ds_2[mb0]);
        const int* mp0 = mid_qs_2 + (mb0 << 3);
        int dot0 = 0;
        dot0 = __builtin_amdgcn_sdot4(wl0, mp0[0], dot0, false); dot0 = __builtin_amdgcn_sdot4(wh0, mp0[4], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl1, mp0[1], dot0, false); dot0 = __builtin_amdgcn_sdot4(wh1, mp0[5], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl2, mp0[2], dot0, false); dot0 = __builtin_amdgcn_sdot4(wh2, mp0[6], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wl3, mp0[3], dot0, false); dot0 = __builtin_amdgcn_sdot4(wh3, mp0[7], dot0, false);
        acc0 += exp_w_2[8] * (df.x * xf0.x * (float)dot0 + df.y * xf0.y);

        int mb1 = (9 + 8) * 16 + b;
        float2 xf1 = __half22float2(mid_ds_2[mb1]);
        const int* mp1 = mid_qs_2 + (mb1 << 3);
        int dot1 = 0;
        dot1 = __builtin_amdgcn_sdot4(wl0, mp1[0], dot1, false); dot1 = __builtin_amdgcn_sdot4(wh0, mp1[4], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl1, mp1[1], dot1, false); dot1 = __builtin_amdgcn_sdot4(wh1, mp1[5], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl2, mp1[2], dot1, false); dot1 = __builtin_amdgcn_sdot4(wh2, mp1[6], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wl3, mp1[3], dot1, false); dot1 = __builtin_amdgcn_sdot4(wh3, mp1[7], dot1, false);
        acc1 += exp_w_2[9 + 8] * (df.x * xf1.x * (float)dot1 + df.y * xf1.y);
    }

    float r0 = row16_sum_dpp(acc0);
    float r1 = row16_sum_dpp(acc1);
    if (b == 15) {
        s_out[0][(wave_id << 2) + sub_row] = r0;
        s_out[1][(wave_id << 2) + sub_row] = r1;
    }
    __syncthreads();

    if (tid < 128) {
        int m = tid >> 6;
        int j = tid & 63;
        int c = j >> 4;
        int r = j & 15;
        res_hc_2[m * 8192 + c * 2048 + base_row + r] += s_out[m][r] * s_inj[m][c];
    }
}

// ============================================================================
// 13. gpu_argmax_stage1_m2 & stage2_m2
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gpu_argmax_stage1_m2(
    const float* __restrict__ logits_2,
    float*       __restrict__ part_val_2,
    int*         __restrict__ part_idx_2
) {
    __shared__ float s_val[4];
    __shared__ int   s_idx[4];
    int m = blockIdx.y;
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int gid = blockIdx.x * 256 + tid;
    const float* logits = logits_2 + m * 248320;
    float best_v = -3.0e38f; int best_i = 0;
    for (int i = gid; i < 248320; i += 60 * 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    float wmax = wave64_max_dpp(best_v);
    int widx = (best_v == wmax) ? best_i : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        int other = __shfl_xor(widx, off, 64);
        if (other < widx) widx = other;
    }
    if (lane == 0) { s_val[wave_id] = wmax; s_idx[wave_id] = widx; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0]; int bi = s_idx[0];
        for (int w = 1; w < 4; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        part_val_2[m * 60 + blockIdx.x] = bv;
        part_idx_2[m * 60 + blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(64, 4)
void gpu_argmax_stage2_m2(
    const float* __restrict__ part_val_2,
    const int*   __restrict__ part_idx_2,
    int*         __restrict__ out_ids_2
) {
    int m = blockIdx.y, lane = threadIdx.x;
    float v = (lane < 60) ? part_val_2[m * 60 + lane] : -3.0e38f;
    int idx = (lane < 60) ? part_idx_2[m * 60 + lane] : 0x7FFFFFFF;
    float wmax = wave64_max_dpp(v);
    int widx = (v == wmax) ? idx : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        int other = __shfl_xor(widx, off, 64);
        if (other < widx) widx = other;
    }
    if (lane == 0) out_ids_2[m] = widx;
}
