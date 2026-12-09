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
// Stabilita' numerica identica a seq_hybrid.hip: evita overflow di expf(x) per x > 20
__device__ __forceinline__ float softplus_stable(float x) { return (x > 20.0f) ? x : __logf(1.0f + __expf(x)); }

// 1. embed_init_hc_m3: grid(3, 1, 1), block(256, 1, 1)
extern "C" __global__ void embed_init_hc_m3(const float* __restrict__ emb_3, float* __restrict__ res_hc_3) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float* e = emb_3 + m * 2048;
    float* r = res_hc_3 + m * 8192;
    for (int i = tid; i < 2048; i += 256) {
        float v = e[i];
        r[i] = v; r[2048 + i] = v; r[4096 + i] = v; r[6144 + i] = v;
    }
}

// 2. hc_rms_norm_q8_m3: grid(4, 3, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void hc_rms_norm_q8_m3(
    const float* __restrict__ res_hc_3,
    const float* __restrict__ w_norm,
    float*       __restrict__ out_xn_3,
    int*         __restrict__ xn_qs_3,
    half2*       __restrict__ xn_ds_3
) {
    __shared__ float s_red[4];
    __shared__ float s_xn[2048];
    int c = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float* xc = res_hc_3 + m * 8192 + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* xnc = out_xn_3 + m * 8192 + c * 2048;

    float ss = 0.0f;
    for (int i = tid; i < 2048; i += 256) { float v = xc[i]; ss += v * v; }
    float wsum = wave64_sum_dpp(ss);
    if (lane_id == 0) s_red[wave_id] = wsum;
    __syncthreads();
    float rms_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 2048.0f + 1e-6f);

    for (int i = tid; i < 2048; i += 256) {
        float val = xc[i] * rms_inv * wc[i];
        s_xn[i] = val;
        xnc[i] = val;
    }
    __syncthreads();

    if (tid < 64) {
        int b = tid;
        int gb = m * 256 + c * 64 + b;
        const float* blk = s_xn + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(blk[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            xn_qs_3[gb * 8 + j] = w;
        }
        xn_ds_3[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// 3. q8_soa_gemv_5row_m3: legge W UNA SOLA VOLTA per 3 token! grid(52, 1, 1), block(320, 1, 1)
extern "C" __global__ __launch_bounds__(320, 3)
void q8_soa_gemv_5row_m3(
    const int*   __restrict__ w_qs,
    const half*  __restrict__ w_d,
    const int*   __restrict__ x_qs_3,
    const half2* __restrict__ x_ds_3,
    float*       __restrict__ y_3,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = blockIdx.x * 5 + wave_id;
    if (row >= rows) return;

    const int* rq = w_qs + (size_t)row * (size_t)k_blocks * 8;
    const half* rd = w_d + (size_t)row * (size_t)k_blocks;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        const int* wbp = rq + (b << 3);
        int w0 = wbp[0], w1 = wbp[1], w2 = wbp[2], w3 = wbp[3];
        int w4 = wbp[4], w5 = wbp[5], w6 = wbp[6], w7 = wbp[7];
        float wd = __half2float(rd[b]);

        const int* x0 = x_qs_3 + (b << 3);
        const int* x1 = x_qs_3 + ((k_blocks + b) << 3);
        const int* x2 = x_qs_3 + ((2 * k_blocks + b) << 3);

        int d0 = 0, d1 = 0, d2 = 0;
        d0 = __builtin_amdgcn_sdot4(w0, x0[0], d0, false); d0 = __builtin_amdgcn_sdot4(w1, x0[1], d0, false);
        d0 = __builtin_amdgcn_sdot4(w2, x0[2], d0, false); d0 = __builtin_amdgcn_sdot4(w3, x0[3], d0, false);
        d0 = __builtin_amdgcn_sdot4(w4, x0[4], d0, false); d0 = __builtin_amdgcn_sdot4(w5, x0[5], d0, false);
        d0 = __builtin_amdgcn_sdot4(w6, x0[6], d0, false); d0 = __builtin_amdgcn_sdot4(w7, x0[7], d0, false);

        d1 = __builtin_amdgcn_sdot4(w0, x1[0], d1, false); d1 = __builtin_amdgcn_sdot4(w1, x1[1], d1, false);
        d1 = __builtin_amdgcn_sdot4(w2, x1[2], d1, false); d1 = __builtin_amdgcn_sdot4(w3, x1[3], d1, false);
        d1 = __builtin_amdgcn_sdot4(w4, x1[4], d1, false); d1 = __builtin_amdgcn_sdot4(w5, x1[5], d1, false);
        d1 = __builtin_amdgcn_sdot4(w6, x1[6], d1, false); d1 = __builtin_amdgcn_sdot4(w7, x1[7], d1, false);

        d2 = __builtin_amdgcn_sdot4(w0, x2[0], d2, false); d2 = __builtin_amdgcn_sdot4(w1, x2[1], d2, false);
        d2 = __builtin_amdgcn_sdot4(w2, x2[2], d2, false); d2 = __builtin_amdgcn_sdot4(w3, x2[3], d2, false);
        d2 = __builtin_amdgcn_sdot4(w4, x2[4], d2, false); d2 = __builtin_amdgcn_sdot4(w5, x2[5], d2, false);
        d2 = __builtin_amdgcn_sdot4(w6, x2[6], d2, false); d2 = __builtin_amdgcn_sdot4(w7, x2[7], d2, false);

        a0 += wd * __half2float(x_ds_3[b].x) * (float)d0;
        a1 += wd * __half2float(x_ds_3[k_blocks + b].x) * (float)d1;
        a2 += wd * __half2float(x_ds_3[2 * k_blocks + b].x) * (float)d2;
    }

    float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
    if (lane_id == 0) { y_3[row] = s0; y_3[rows + row] = s1; y_3[2 * rows + row] = s2; }
}

// 4. hc_fused_silu_up_mix_q8_m3: grid(32, 1, 1), block(512, 1, 1)
extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q8_m3(
    const int*   __restrict__ w_up_qs,
    const half*  __restrict__ w_up_d,
    const float* __restrict__ raw_260_3,
    float*       __restrict__ out_inject_3,
    const float* __restrict__ xn_3,
    float*       __restrict__ out_f32_3,
    int*         __restrict__ out_qs_3,
    half2*       __restrict__ out_ds_3,
    int stride_raw
) {
    __shared__ float s_raw[3 * 256];
    __shared__ int   s_x_qs[3 * 64];
    __shared__ half2 s_x_ds[3 * 8];
    __shared__ float s_terms[3 * 256];
    __shared__ float s_mix[3 * 64];

    int tid = threadIdx.x;
    for (int m = 0; m < 3; ++m) {
        if (tid < 256) {
            if (blockIdx.x == 0 && tid < 4 && out_inject_3 != nullptr) {
                out_inject_3[m * 4 + tid] = 0.25f * raw_260_3[m * stride_raw + 256 + tid];
            }
            s_raw[m * 256 + tid] = fast_silu(0.25f * raw_260_3[m * stride_raw + tid]);
        }
    }
    __syncthreads();

    if (tid < 24) {
        int m = tid >> 3, tb = tid & 7;
        const float* blk = s_raw + m * 256 + tb * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(blk[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            s_x_qs[(m * 8 + tb) * 8 + j] = w;
        }
        s_x_ds[m * 8 + tb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
    __syncthreads();

    int wave_id = tid >> 6, lane = tid & 63, row_sub = lane >> 3, ksub = lane & 7;
    int i_base = blockIdx.x << 6;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 6) + (wave_id << 3) + row_sub;
        int row = (blockIdx.x << 8) + local_row;
        const int* wbp = w_up_qs + ((size_t)row * 8 + ksub) * 8;
        int w0 = wbp[0], w1 = wbp[1], w2 = wbp[2], w3 = wbp[3];
        int w4 = wbp[4], w5 = wbp[5], w6 = wbp[6], w7 = wbp[7];
        float wd = __half2float(w_up_d[(size_t)row * 8 + ksub]);

        int i_local = local_row >> 2;
        int c = local_row & 3;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int* xbp = s_x_qs + ((m * 8 + ksub) << 3);
            int dot = 0;
            dot = __builtin_amdgcn_sdot4(w0, xbp[0], dot, false); dot = __builtin_amdgcn_sdot4(w1, xbp[1], dot, false);
            dot = __builtin_amdgcn_sdot4(w2, xbp[2], dot, false); dot = __builtin_amdgcn_sdot4(w3, xbp[3], dot, false);
            dot = __builtin_amdgcn_sdot4(w4, xbp[4], dot, false); dot = __builtin_amdgcn_sdot4(w5, xbp[5], dot, false);
            dot = __builtin_amdgcn_sdot4(w6, xbp[6], dot, false); dot = __builtin_amdgcn_sdot4(w7, xbp[7], dot, false);
            float acc = wd * __half2float(s_x_ds[m * 8 + ksub].x) * (float)dot;
            float sum = row8_sum_dpp(acc);
            if (ksub == 7) s_terms[m * 256 + local_row] = xn_3[m * 8192 + c * 2048 + i_base + i_local] * fast_sigmoid(sum);
        }
    }
    __syncthreads();

    if (tid < 192) {
        int m = tid >> 6, l = tid & 63;
        float v = 0.25f * (s_terms[m * 256 + l * 4 + 0] + s_terms[m * 256 + l * 4 + 1]
                         + s_terms[m * 256 + l * 4 + 2] + s_terms[m * 256 + l * 4 + 3]);
        out_f32_3[m * 2048 + i_base + l] = v;
        s_mix[m * 64 + l] = v;
    }
    __syncthreads();

    if (tid < 6) {
        int m = tid >> 1, tb = tid & 1;
        const float* blk = s_mix + m * 64 + tb * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        int gb = m * 64 + blockIdx.x * 2 + tb;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(blk[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            out_qs_3[gb * 8 + j] = w;
        }
        out_ds_3[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// 5. q4_soa_gemv_m3: grid((rows+3)/4, 1, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemv_m3(
    const uint4* __restrict__ w_qs,
    const half2* __restrict__ w_dm,
    const int*   __restrict__ x_qs_3,
    const half2* __restrict__ x_ds_3,
    float*       __restrict__ y_3,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6, lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b]; float2 wf = __half22float2(rd[b]);
        int l0 = wq.x & 0x0F0F0F0Fu, h0 = (wq.x >> 4) & 0x0F0F0F0Fu;
        int l1 = wq.y & 0x0F0F0F0Fu, h1 = (wq.y >> 4) & 0x0F0F0F0Fu;
        int l2 = wq.z & 0x0F0F0F0Fu, h2 = (wq.z >> 4) & 0x0F0F0F0Fu;
        int l3 = wq.w & 0x0F0F0F0Fu, h3 = (wq.w >> 4) & 0x0F0F0F0Fu;

        const int* xp0 = x_qs_3 + (b << 3);
        const int* xp1 = x_qs_3 + ((k_blocks + b) << 3);
        const int* xp2 = x_qs_3 + ((2 * k_blocks + b) << 3);
        float2 xf0 = __half22float2(x_ds_3[b]);
        float2 xf1 = __half22float2(x_ds_3[k_blocks + b]);
        float2 xf2 = __half22float2(x_ds_3[2 * k_blocks + b]);

        int d0 = 0, d1 = 0, d2 = 0;
        d0 = __builtin_amdgcn_sdot4(l0, xp0[0], d0, false); d0 = __builtin_amdgcn_sdot4(h0, xp0[4], d0, false);
        d0 = __builtin_amdgcn_sdot4(l1, xp0[1], d0, false); d0 = __builtin_amdgcn_sdot4(h1, xp0[5], d0, false);
        d0 = __builtin_amdgcn_sdot4(l2, xp0[2], d0, false); d0 = __builtin_amdgcn_sdot4(h2, xp0[6], d0, false);
        d0 = __builtin_amdgcn_sdot4(l3, xp0[3], d0, false); d0 = __builtin_amdgcn_sdot4(h3, xp0[7], d0, false);

        d1 = __builtin_amdgcn_sdot4(l0, xp1[0], d1, false); d1 = __builtin_amdgcn_sdot4(h0, xp1[4], d1, false);
        d1 = __builtin_amdgcn_sdot4(l1, xp1[1], d1, false); d1 = __builtin_amdgcn_sdot4(h1, xp1[5], d1, false);
        d1 = __builtin_amdgcn_sdot4(l2, xp1[2], d1, false); d1 = __builtin_amdgcn_sdot4(h2, xp1[6], d1, false);
        d1 = __builtin_amdgcn_sdot4(l3, xp1[3], d1, false); d1 = __builtin_amdgcn_sdot4(h3, xp1[7], d1, false);

        d2 = __builtin_amdgcn_sdot4(l0, xp2[0], d2, false); d2 = __builtin_amdgcn_sdot4(h0, xp2[4], d2, false);
        d2 = __builtin_amdgcn_sdot4(l1, xp2[1], d2, false); d2 = __builtin_amdgcn_sdot4(h1, xp2[5], d2, false);
        d2 = __builtin_amdgcn_sdot4(l2, xp2[2], d2, false); d2 = __builtin_amdgcn_sdot4(h2, xp2[6], d2, false);
        d2 = __builtin_amdgcn_sdot4(l3, xp2[3], d2, false); d2 = __builtin_amdgcn_sdot4(h3, xp2[7], d2, false);

        a0 += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;
        a1 += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
        a2 += wf.x * xf2.x * (float)d2 + wf.y * xf2.y;
    }

    float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
    if (lane_id == 0) { y_3[row] = s0; y_3[rows + row] = s1; y_3[2 * rows + row] = s2; }
}

// 6. q4_soa_gemv_hc_m3: grid(128, 1, 1), block(256, 1, 1) (16 righe/WG, LDS x)
extern "C" __global__ __launch_bounds__(256, 3)
void q4_soa_gemv_hc_m3(
    const uint4* __restrict__ w_qs,
    const half2* __restrict__ w_dm,
    const int*   __restrict__ x_qs_3,
    const half2* __restrict__ x_ds_3,
    const float* __restrict__ inject_3,
    float*       __restrict__ res_hc_3,
    int rows,
    int k_blocks
) {
    __shared__ int   s_xqs[3 * 128 * 8];
    __shared__ half2 s_xds[3 * 128];
    __shared__ float s_inj[3 * 4];

    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    for (int i = tid; i < 3 * 256; i += 256) ((int4*)s_xqs)[i] = ((const int4*)x_qs_3)[i];
    for (int i = tid; i < 3 * 128; i += 256) s_xds[i] = x_ds_3[i];
    if (tid < 12) s_inj[tid] = 2.0f * fast_sigmoid(inject_3[tid]);
    __syncthreads();

    int base_row = blockIdx.x << 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + wave_id * 4 + r;
        const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
        const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            int b = ((lane_id + ((row & 15) << 2)) & 63) + (half_k << 6);
            uint4 wq = rq[b]; float2 wf = __half22float2(rd[b]);
            int l0 = wq.x & 0x0F0F0F0Fu, h0 = (wq.x >> 4) & 0x0F0F0F0Fu;
            int l1 = wq.y & 0x0F0F0F0Fu, h1 = (wq.y >> 4) & 0x0F0F0F0Fu;
            int l2 = wq.z & 0x0F0F0F0Fu, h2 = (wq.z >> 4) & 0x0F0F0F0Fu;
            int l3 = wq.w & 0x0F0F0F0Fu, h3 = (wq.w >> 4) & 0x0F0F0F0Fu;

            const int* xp0 = s_xqs + (b << 3);
            const int* xp1 = s_xqs + ((128 + b) << 3);
            const int* xp2 = s_xqs + ((256 + b) << 3);
            float2 xf0 = __half22float2(s_xds[b]);
            float2 xf1 = __half22float2(s_xds[128 + b]);
            float2 xf2 = __half22float2(s_xds[256 + b]);

            int d0 = 0, d1 = 0, d2 = 0;
            d0 = __builtin_amdgcn_sdot4(l0, xp0[0], d0, false); d0 = __builtin_amdgcn_sdot4(h0, xp0[4], d0, false);
            d0 = __builtin_amdgcn_sdot4(l1, xp0[1], d0, false); d0 = __builtin_amdgcn_sdot4(h1, xp0[5], d0, false);
            d0 = __builtin_amdgcn_sdot4(l2, xp0[2], d0, false); d0 = __builtin_amdgcn_sdot4(h2, xp0[6], d0, false);
            d0 = __builtin_amdgcn_sdot4(l3, xp0[3], d0, false); d0 = __builtin_amdgcn_sdot4(h3, xp0[7], d0, false);

            d1 = __builtin_amdgcn_sdot4(l0, xp1[0], d1, false); d1 = __builtin_amdgcn_sdot4(h0, xp1[4], d1, false);
            d1 = __builtin_amdgcn_sdot4(l1, xp1[1], d1, false); d1 = __builtin_amdgcn_sdot4(h1, xp1[5], d1, false);
            d1 = __builtin_amdgcn_sdot4(l2, xp1[2], d1, false); d1 = __builtin_amdgcn_sdot4(h2, xp1[6], d1, false);
            d1 = __builtin_amdgcn_sdot4(l3, xp1[3], d1, false); d1 = __builtin_amdgcn_sdot4(h3, xp1[7], d1, false);

            d2 = __builtin_amdgcn_sdot4(l0, xp2[0], d2, false); d2 = __builtin_amdgcn_sdot4(h0, xp2[4], d2, false);
            d2 = __builtin_amdgcn_sdot4(l1, xp2[1], d2, false); d2 = __builtin_amdgcn_sdot4(h1, xp2[5], d2, false);
            d2 = __builtin_amdgcn_sdot4(l2, xp2[2], d2, false); d2 = __builtin_amdgcn_sdot4(h2, xp2[6], d2, false);
            d2 = __builtin_amdgcn_sdot4(l3, xp2[3], d2, false); d2 = __builtin_amdgcn_sdot4(h3, xp2[7], d2, false);

            a0 += wf.x * xf0.x * (float)d0 + wf.y * xf0.y;
            a1 += wf.x * xf1.x * (float)d1 + wf.y * xf1.y;
            a2 += wf.x * xf2.x * (float)d2 + wf.y * xf2.y;
        }
        float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
        if (lane_id == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                res_hc_3[0 * 8192 + c * 2048 + row] += s0 * s_inj[0 * 4 + c];
                res_hc_3[1 * 8192 + c * 2048 + row] += s1 * s_inj[1 * 4 + c];
                res_hc_3[2 * 8192 + c * 2048 + row] += s2 * s_inj[2 * 4 + c];
            }
        }
    }
}

// 7. f16_gemv_m3: ssm_beta_alpha [64 x 2048]
extern "C" __global__ __launch_bounds__(256, 4)
void f16_gemv_m3(
    const half*  __restrict__ w_f16,
    const float* __restrict__ x_3,
    float*       __restrict__ y_3,
    int rows,
    int k
) {
    int wave_id = threadIdx.x >> 6, lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* row_ptr = (const uint4*)(w_f16 + (size_t)row * (size_t)k);
    const float4* x0p = (const float4*)(x_3);
    const float4* x1p = (const float4*)(x_3 + k);
    const float4* x2p = (const float4*)(x_3 + 2 * k);
    int k8 = k >> 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int i = lane_id; i < k8; i += 64) {
        uint4 wv = row_ptr[i];
        const half2* h = (const half2*)&wv;
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);

        float4 u0 = x0p[i << 1], v0 = x0p[(i << 1) + 1];
        a0 += f0.x*u0.x + f0.y*u0.y + f1.x*u0.z + f1.y*u0.w + f2.x*v0.x + f2.y*v0.y + f3.x*v0.z + f3.y*v0.w;
        float4 u1 = x1p[i << 1], v1 = x1p[(i << 1) + 1];
        a1 += f0.x*u1.x + f0.y*u1.y + f1.x*u1.z + f1.y*u1.w + f2.x*v1.x + f2.y*v1.y + f3.x*v1.z + f3.y*v1.w;
        float4 u2 = x2p[i << 1], v2 = x2p[(i << 1) + 1];
        a2 += f0.x*u2.x + f0.y*u2.y + f1.x*u2.z + f1.y*u2.w + f2.x*v2.x + f2.y*v2.y + f3.x*v2.z + f3.y*v2.w;
    }
    float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
    if (lane_id == 0) { y_3[row] = s0; y_3[rows + row] = s1; y_3[2 * rows + row] = s2; }
}

// 8. gdn_conv_l2_norm_m3: grid(64, 1, 1), block(128, 1, 1)
// Salva anche gli snapshot dello stato conv_hist dopo m=0 (conv_snap0) e m=1 (conv_snap1)
// per permettere rollback istantaneo DtoD (zero replay!) in caso di rifiuto draft MTP.
extern "C" __global__ void gdn_conv_l2_norm_m3(
    const float* __restrict__ qkv_3,
    const float* __restrict__ ba_3,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float*       __restrict__ conv_hist,
    float*       __restrict__ conv_snap0,
    float*       __restrict__ conv_snap1,
    const int*   __restrict__ state,
    float*       __restrict__ q_3,
    float*       __restrict__ k_3,
    float*       __restrict__ v_3,
    float*       __restrict__ beta_3,
    float*       __restrict__ gate_3
) {
    __shared__ float s_q[128], s_k[128], s_w[2];
    int b = blockIdx.x, tid = threadIdx.x;
    int pos0 = state[0];

    for (int m = 0; m < 3; ++m) {
        // Conv1D a 4 tap (x0, x1, x2 storici nel ring buffer + x3 corrente), identico a gdn_conv_l2_norm M=1
        int h0 = (pos0 + m) % 3;
        int h1 = (h0 + 1) % 3;
        int h2 = (h0 + 2) % 3;
        int ch = b * 128 + tid;
        float x0 = conv_hist[h0 * 8192 + ch];
        float x1 = conv_hist[h1 * 8192 + ch];
        float x2 = conv_hist[h2 * 8192 + ch];
        float x3 = qkv_3[m * 12288 + ch];
        conv_hist[h0 * 8192 + ch] = x3;
        // Salva snapshot ring-buffer conv_hist (3 slot per canale) dopo m=0 e m=1
        if (m == 0) {
            conv_snap0[h0 * 8192 + ch] = x3;
            conv_snap0[h1 * 8192 + ch] = x1;
            conv_snap0[h2 * 8192 + ch] = x2;
        } else if (m == 1) {
            conv_snap1[h0 * 8192 + ch] = x3;
            conv_snap1[h1 * 8192 + ch] = x1;
            conv_snap1[h2 * 8192 + ch] = x2;
        }
        const float* wp = conv1d_w + ch * 4;
        float y = fast_silu(wp[0] * x0 + wp[1] * x1 + wp[2] * x2 + wp[3] * x3);
        if (b < 16) s_q[tid] = y;
        else if (b < 32) s_k[tid] = y;
        else v_3[m * 4096 + (b - 32) * 128 + tid] = y;
        __syncthreads();

        if (b < 32) {
            float* buf = (b < 16) ? s_q : s_k;
            float val = buf[tid];
            float ss = wave64_sum_dpp(val * val);
            if ((tid & 63) == 0) s_w[tid >> 6] = ss;
            __syncthreads();
            float inv = rsqrtf(s_w[0] + s_w[1] + 1e-6f);
            if (b < 16) q_3[m * 2048 + b * 128 + tid] = val * inv;
            else k_3[m * 2048 + (b - 16) * 128 + tid] = val * inv;
        }
        if (b == 0 && tid < 32) {
            float b_raw = ba_3[m * 64 + tid], a_raw = ba_3[m * 64 + 32 + tid];
            beta_3[m * 32 + tid] = fast_sigmoid(b_raw);
            gate_3[m * 32 + tid] = ssm_a[tid] * softplus_stable(a_raw + dt_bias[tid]);
        }
        __syncthreads();
    }
}

// 9. gdn_state_step_m3: carica M_row2 1 sola volta nei VGPR, esegue m=0,1,2,
// salva snapshot m=0 in state_snap0 e m=1 in state_snap1 (zero-replay rollback!), scrive finale m=2 in state_m.
extern "C" __global__ void gdn_state_step_m3(
    const float* __restrict__ q_3,
    const float* __restrict__ k_3,
    const float* __restrict__ v_3,
    const float* __restrict__ qkv_3,
    const float* __restrict__ beta_3,
    const float* __restrict__ gate_3,
    const float* __restrict__ ssm_norm,
    half*        __restrict__ state_m,
    half*        __restrict__ state_snap0,
    half*        __restrict__ state_snap1,
    float*       __restrict__ out_3
) {
    __shared__ float s_k[128], s_q[128], s_out[128], s_w[2];
    int h = blockIdx.x, j = threadIdx.x, hk = h & 15;
    size_t row_off = ((size_t)h * 128 + j) * 128;
    half2* M_row2 = (half2*)(state_m + row_off);
    half2* S0_row2 = (half2*)(state_snap0 + row_off);
    half2* S1_row2 = (half2*)(state_snap1 + row_off);

    half2 m_reg[64];
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) m_reg[i] = M_row2[i];

    const float2* sk2 = (const float2*)s_k;
    const float2* sq2 = (const float2*)s_q;

    for (int m = 0; m < 3; ++m) {
        s_k[j] = k_3[m * 2048 + hk * 128 + j];
        s_q[j] = q_3[m * 2048 + hk * 128 + j];
        __syncthreads();

        float decay = __expf(gate_3[m * 32 + h]);
        float beta  = beta_3[m * 32 + h];
        float vj    = v_3[m * 4096 + h * 128 + j];

        float mk = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            float2 mv = __half22float2(m_reg[i]);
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
            mv.x += delta * kv.x; mv.y += delta * kv.y;
            half2 h2 = __float22half2_rn(mv);
            m_reg[i] = h2;
            // Salva snapshot coalesced in VRAM durante lo stesso pass VGPR (zero rilettura!)
            if (m == 0) S0_row2[i] = h2;
            else if (m == 1) S1_row2[i] = h2;
            else M_row2[i] = h2;
            mq += mv.x * qv.x + mv.y * qv.y;
        }

        float o_val = mq * 0.0883883476f;
        s_out[j] = o_val * o_val;
        __syncthreads();
        float ss = wave64_sum_dpp(s_out[j]);
        if ((j & 63) == 0) s_w[j >> 6] = ss;
        __syncthreads();
        float rms_inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + 1e-6f);
        float z_val = qkv_3[m * 12288 + 8192 + h * 128 + j];
        // TRAPPOLA #6: il gating SSM usa fast_sigmoid(z), non SiLU!
        out_3[m * 4096 + h * 128 + j] = (o_val * rms_inv * ssm_norm[j]) * fast_sigmoid(z_val);
        __syncthreads();
    }
}

// 10. qsa_qkv_rope_store_m3: grid(18, 3, 1), block(256, 1, 1)
extern "C" __global__ void qsa_qkv_rope_store_m3(
    const float* __restrict__ q_full_3, const float* __restrict__ k_raw_3, const float* __restrict__ v_raw_3,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int*   __restrict__ state,
    float*       __restrict__ q_out_3, float* __restrict__ gate_out_3,
    half*        __restrict__ k_cache, half* __restrict__ v_cache
) {
    int m = blockIdx.y;
    int pos = state[0] + m;
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    int b = blockIdx.x, tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const float* src = (b < 16) ? (q_full_3 + m * 8192 + b * 512) : (k_raw_3 + m * 512 + (b - 16) * 256);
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
        int pair = tid >> 1, is_odd = tid & 1;
        float theta = (float)pos * powf(10000000.0f, -(float)(2 * pair) / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_vec[pair * 2], x1 = s_vec[pair * 2 + 1];
        out_v = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
    }
    if (b < 16) {
        q_out_3[m * 4096 + b * 256 + tid] = out_v;
        gate_out_3[m * 4096 + b * 256 + tid] = q_full_3[m * 8192 + b * 512 + 256 + tid];
    } else {
        int kv = b - 16;
        size_t coff = ((size_t)pos * 2 + kv) * 256 + tid;
        k_cache[coff] = __float2half(out_v);
        v_cache[coff] = __float2half(v_raw_3[m * 512 + kv * 256 + tid]);
    }
}

// 11. qsa_flash_decode_split_m3 & reduce_m3
extern "C" __global__ __launch_bounds__(64, 16)
void qsa_flash_decode_split_m3(
    const float* __restrict__ q_all_3,
    const half*  __restrict__ k_cache,
    const half*  __restrict__ v_cache,
    const int*   __restrict__ state,
    float*       __restrict__ part_m_3,
    float*       __restrict__ part_l_3,
    float*       __restrict__ part_acc_3
) {
    int h = blockIdx.x, s = blockIdx.y, m = blockIdx.z;
    int pos = state[0] + m;
    int n_sel = (pos + 1 < 2048) ? (pos + 1) : 2048;
    int start_pos = (pos + 1 > 2048) ? (pos + 1 - 2048) : 0;
    int n_split = (n_sel + 127) / 128; if (n_split > 16) n_split = 16;
    if (s >= n_split) return;

    int kv = h >> 3, lane = threadIdx.x, d0 = lane * 4;
    const float* qh = q_all_3 + m * 4096 + h * 256 + d0;
    float q0 = qh[0], q1 = qh[1], q2 = qh[2], q3 = qh[3];
    int chunk = (n_sel + n_split - 1) / n_split;
    int start = s * chunk;
    int end = start + chunk; if (end > n_sel) end = n_sel;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = start; i < end; ++i) {
        int kp_pos = start_pos + i;
        const half* kp = k_cache + ((size_t)kp_pos * 2 + kv) * 256 + d0;
        const half* vp = v_cache + ((size_t)kp_pos * 2 + kv) * 256 + d0;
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
    int out_i = (m * 16 + h) * 32 + s;
    part_m_3[out_i] = m_max;
    part_l_3[out_i] = l_sum;
    float* pa = part_acc_3 + (size_t)out_i * 256 + d0;
    pa[0] = a0; pa[1] = a1; pa[2] = a2; pa[3] = a3;
}

extern "C" __global__ __launch_bounds__(256, 4)
void qsa_flash_decode_reduce_m3(
    const float* __restrict__ part_m_3,
    const float* __restrict__ part_l_3,
    const float* __restrict__ part_acc_3,
    const float* __restrict__ gate_all_3,
    const int*   __restrict__ state,
    float*       __restrict__ out_all_3
) {
    int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    int pos = state[0] + m;
    int n_sel = (pos + 1 < 2048) ? (pos + 1) : 2048;
    int n_split = (n_sel + 127) / 128; if (n_split > 16) n_split = 16;
    float m_g = -1e30f;
    for (int s = 0; s < n_split; ++s) m_g = fmaxf(m_g, part_m_3[(m * 16 + h) * 32 + s]);
    float l_g = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        int idx = (m * 16 + h) * 32 + s;
        float alpha = __expf(part_m_3[idx] - m_g);
        l_g += part_l_3[idx] * alpha;
        acc += part_acc_3[(size_t)idx * 256 + tid] * alpha;
    }
    float o = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    out_all_3[m * 4096 + h * 256 + tid] = o * fast_sigmoid(gate_all_3[m * 4096 + h * 256 + tid]);
}

// 12. moe_router_gemv_m3 & select_m3
extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_gemv_m3(
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ w_gate_inp_sh,
    const float* __restrict__ cur_3,
    float*       __restrict__ out_logits_3
) {
    __shared__ float s_x[3 * 2048];
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    for (int m = 0; m < 3; ++m) {
        ((float4*)(s_x + m * 2048))[tid]       = ((const float4*)(cur_3 + m * 2048))[tid];
        ((float4*)(s_x + m * 2048))[tid + 256] = ((const float4*)(cur_3 + m * 2048))[tid + 256];
    }
    __syncthreads();

    int base_e = blockIdx.x * 8;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int expert = base_e + wave_id * 2 + r;
        const float4* wr = (const float4*)(w_gate_inp + (size_t)expert * 2048);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = lane + (j << 6);
            float4 wv = wr[b];
            float4 x0 = ((const float4*)(s_x))[b];
            float4 x1 = ((const float4*)(s_x + 2048))[b];
            float4 x2 = ((const float4*)(s_x + 4096))[b];
            a0 += wv.x*x0.x + wv.y*x0.y + wv.z*x0.z + wv.w*x0.w;
            a1 += wv.x*x1.x + wv.y*x1.y + wv.z*x1.z + wv.w*x1.w;
            a2 += wv.x*x2.x + wv.y*x2.y + wv.z*x2.z + wv.w*x2.w;
        }
        float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
        if (lane == 0) { out_logits_3[expert] = s0; out_logits_3[257 + expert] = s1; out_logits_3[514 + expert] = s2; }
    }
    if (blockIdx.x == 0 && wave_id == 0) {
        const float4* wr = (const float4*)w_gate_inp_sh;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = lane + (j << 6);
            float4 wv = wr[b];
            float4 x0 = ((const float4*)(s_x))[b];
            float4 x1 = ((const float4*)(s_x + 2048))[b];
            float4 x2 = ((const float4*)(s_x + 4096))[b];
            a0 += wv.x*x0.x + wv.y*x0.y + wv.z*x0.z + wv.w*x0.w;
            a1 += wv.x*x1.x + wv.y*x1.y + wv.z*x1.z + wv.w*x1.w;
            a2 += wv.x*x2.x + wv.y*x2.y + wv.z*x2.z + wv.w*x2.w;
        }
        float s0 = wave64_sum_dpp(a0), s1 = wave64_sum_dpp(a1), s2 = wave64_sum_dpp(a2);
        if (lane == 0) { out_logits_3[256] = s0; out_logits_3[257 + 256] = s1; out_logits_3[514 + 256] = s2; }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_top8_select_m3(
    const float* __restrict__ in_logits_3,
    int*         __restrict__ out_exp_ids_3,
    float*       __restrict__ out_exp_weights_3
) {
    __shared__ float s_red[8];
    int m = blockIdx.y;
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const float* in_logits = in_logits_3 + m * 257;
    int* out_exp_ids = out_exp_ids_3 + m * 8;
    float* out_exp_weights = out_exp_weights_3 + m * 9;

    float val = in_logits[tid];
    float wmax = wave64_max_dpp(val);
    if (lane == 0) s_red[wave_id] = wmax;
    __syncthreads();
    float gmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float e = __expf(val - gmax);
    float wsum = wave64_sum_dpp(e);
    if (lane == 0) s_red[4 + wave_id] = wsum;
    __syncthreads();
    float p_val = e / (s_red[4] + s_red[5] + s_red[6] + s_red[7]);

    float top_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float w_bv = wave64_max_dpp(p_val);
        if (lane == 0) s_red[wave_id] = w_bv;
        __syncthreads();
        float g_bv = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        int cand = (p_val == g_bv) ? tid : 999999;
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            int o = __shfl_xor(cand, off, 64);
            if (o < cand) cand = o;
        }
        if (lane == 0) s_red[4 + wave_id] = __int_as_float(cand);
        __syncthreads();
        int best_i = min(min(__float_as_int(s_red[4]), __float_as_int(s_red[5])),
                         min(__float_as_int(s_red[6]), __float_as_int(s_red[7])));
        if (tid == best_i) p_val = -1.0f;
        if (tid == 0) { out_exp_ids[k] = best_i; out_exp_weights[k] = g_bv; }
        top_sum += g_bv;
    }
    if (tid == 0) {
        out_exp_weights[8] = fast_sigmoid(in_logits[256]);
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
    }
}

// 13. moe_gate_up_swiglu_q8_m3: grid(16, 9, 3), block(256)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_q8_m3(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const int*   __restrict__ wgsh_qs, const half* __restrict__ wgsh_d,
    const int*   __restrict__ wush_qs, const half* __restrict__ wush_d,
    const int*   __restrict__ x_qs_3,  const half2* __restrict__ x_ds_3,
    const int*   __restrict__ exp_ids_3,
    int*         __restrict__ out_mid_qs_3,
    half2*       __restrict__ out_mid_ds_3
) {
    __shared__ float s_mid[32];
    int tid = threadIdx.x, wave_id = tid >> 6, lane_id = tid & 63;
    int slot = blockIdx.y, m = blockIdx.z;
    int base_row = blockIdx.x << 5;

    int b = lane_id;
    float2 xf = __half22float2(x_ds_3[m * 64 + b]);
    const int* xp = x_qs_3 + ((m * 64 + b) << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    int eid = (slot < 8) ? exp_ids_3[m * 8 + slot] : 0;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r_loc = (it << 2) + wave_id;
        int row = base_row + r_loc;
        float sg = 0.0f, su = 0.0f;
        if (slot < 8) {
            size_t off = ((size_t)eid * 512 + row) * 64 + b;
            uint4 wqg = wg_qs[off]; float2 gf = __half22float2(wg_dm[off]);
            uint4 wqu = wu_qs[off]; float2 uf = __half22float2(wu_dm[off]);
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu, x0, dg, false); dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, x4, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu, x1, dg, false); dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, x5, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu, x2, dg, false); dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, x6, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.w & 0x0F0F0F0Fu, x3, dg, false); dg = __builtin_amdgcn_sdot4((wqg.w >> 4) & 0x0F0F0F0Fu, x7, dg, false);
            du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu, x0, du, false); du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, x4, du, false);
            du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu, x1, du, false); du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, x5, du, false);
            du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu, x2, du, false); du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, x6, du, false);
            du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu, x3, du, false); du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, x7, du, false);
            sg = gf.x * xf.x * (float)dg + gf.y * xf.y;
            su = uf.x * xf.x * (float)du + uf.y * xf.y;
        } else {
            size_t off_b = (size_t)row * 64 + b;
            const int* wgp = wgsh_qs + (off_b << 3);
            const int* wup = wush_qs + (off_b << 3);
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(wgp[0], x0, dg, false); dg = __builtin_amdgcn_sdot4(wgp[1], x1, dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[2], x2, dg, false); dg = __builtin_amdgcn_sdot4(wgp[3], x3, dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[4], x4, dg, false); dg = __builtin_amdgcn_sdot4(wgp[5], x5, dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[6], x6, dg, false); dg = __builtin_amdgcn_sdot4(wgp[7], x7, dg, false);
            du = __builtin_amdgcn_sdot4(wup[0], x0, du, false); du = __builtin_amdgcn_sdot4(wup[1], x1, du, false);
            du = __builtin_amdgcn_sdot4(wup[2], x2, du, false); du = __builtin_amdgcn_sdot4(wup[3], x3, du, false);
            du = __builtin_amdgcn_sdot4(wup[4], x4, du, false); du = __builtin_amdgcn_sdot4(wup[5], x5, du, false);
            du = __builtin_amdgcn_sdot4(wup[6], x6, du, false); du = __builtin_amdgcn_sdot4(wup[7], x7, du, false);
            sg = __half2float(wgsh_d[off_b]) * xf.x * (float)dg;
            su = __half2float(wush_d[off_b]) * xf.x * (float)du;
        }
        float g_sum = wave64_sum_dpp(sg), u_sum = wave64_sum_dpp(su);
        if (lane_id == 0) s_mid[r_loc] = fast_silu(g_sum) * u_sum;
    }
    __syncthreads();
    if (tid == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_mid[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        int gb = (m * 9 + slot) * 16 + blockIdx.x;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(s_mid[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            out_mid_qs_3[gb * 8 + j] = w;
        }
        out_mid_ds_3[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// 14. moe_down_sdot4_hc_m3: grid(128, 3, 1), block(256)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc_m3(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const int*   __restrict__ wdsh_qs, const half* __restrict__ wdsh_d,
    const int*   __restrict__ mid_qs_3,
    const half2* __restrict__ mid_ds_3,
    const int*   __restrict__ exp_ids_3,
    const float* __restrict__ exp_weights_3,
    const float* __restrict__ inject_3,
    float*       __restrict__ res_hc_3
) {
    int m = blockIdx.y;
    int wave_id = threadIdx.x >> 6, lane_id = threadIdx.x & 63;
    int sub_row = lane_id >> 4, b = lane_id & 15;
    int row = (blockIdx.x << 4) + (wave_id << 2) + sub_row;
    if (row >= 2048) return;

    const int* exp_ids = exp_ids_3 + m * 8;
    const float* exp_weights = exp_weights_3 + m * 9;
    const int* mid_qs = mid_qs_3 + m * 9 * 16 * 8;
    const half2* mid_ds = mid_ds_3 + m * 9 * 16;
    const float* inject = inject_3 + m * 4;
    float* res_hc = res_hc_3 + m * 8192;

    float total_acc = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int eid = exp_ids[k]; float w = exp_weights[k];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        uint4 wq = wd_qs[off]; float2 df = __half22float2(wd_dm[off]);
        int mb = k * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu, mp[0], dot, false); dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu, mp[1], dot, false); dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu, mp[2], dot, false); dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu, mp[3], dot, false); dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, mp[7], dot, false);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }
    {
        float w = exp_weights[8];
        size_t off_b = (size_t)row * 16 + b;
        const int* wdp = wdsh_qs + (off_b << 3);
        int mb = 8 * 16 + b;
        float xf = __half2float(mid_ds[mb].x);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wdp[0], mp[0], dot, false); dot = __builtin_amdgcn_sdot4(wdp[1], mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[2], mp[2], dot, false); dot = __builtin_amdgcn_sdot4(wdp[3], mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[4], mp[4], dot, false); dot = __builtin_amdgcn_sdot4(wdp[5], mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[6], mp[6], dot, false); dot = __builtin_amdgcn_sdot4(wdp[7], mp[7], dot, false);
        total_acc += w * (__half2float(wdsh_d[off_b]) * xf * (float)dot);
    }
    float row_sum = row16_sum_dpp(total_acc);
    if (b == 15) {
        for (int c = 0; c < 4; ++c) res_hc[c * 2048 + row] += row_sum * (2.0f * fast_sigmoid(inject[c]));
    }
}

// 15. gpu_argmax_stage1_m3 & stage2_m3
extern "C" __global__ __launch_bounds__(256, 4)
void gpu_argmax_stage1_m3(
    const float* __restrict__ logits_3,
    float*       __restrict__ part_val_3,
    int*         __restrict__ part_idx_3
) {
    __shared__ float s_val[4];
    __shared__ int   s_idx[4];
    int m = blockIdx.y;
    int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    int gid = blockIdx.x * 256 + tid;
    const float* logits = logits_3 + m * 248320;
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
        part_val_3[m * 60 + blockIdx.x] = bv;
        part_idx_3[m * 60 + blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(64, 4)
void gpu_argmax_stage2_m3(
    const float* __restrict__ part_val_3,
    const int*   __restrict__ part_idx_3,
    int*         __restrict__ out_ids_3
) {
    int m = blockIdx.y, lane = threadIdx.x;
    float v = (lane < 60) ? part_val_3[m * 60 + lane] : -3.0e38f;
    int idx = (lane < 60) ? part_idx_3[m * 60 + lane] : 0x7FFFFFFF;
    float wmax = wave64_max_dpp(v);
    int widx = (v == wmax) ? idx : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        int other = __shfl_xor(widx, off, 64);
        if (other < widx) widx = other;
    }
    if (lane == 0) out_ids_3[m] = widx;
}

