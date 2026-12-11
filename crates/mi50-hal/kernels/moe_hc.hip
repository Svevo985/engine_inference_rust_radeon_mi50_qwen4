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
    return v; // lane 15, 31, 47, 63 hold the 4 row sums!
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


__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

// 1a. HC Grouped RMSNorm + Quantize xn[8192] in Q8_1
// Helper Fase A2.1: Quantizzazione Q8_1 cooperativa su 32 lane (mezza Wave64: lane 0..31 e 32..63 indipendenti!).
// Zero LDS, zero loop da 32 iterazioni, 100% bit-exact rispetto alla quantizzazione scalare.
__device__ __forceinline__ void quantize_q8_32lanes(
    float val,
    int sub32,
    int* __restrict__ out_qs_blk,
    half2* __restrict__ out_ds_blk
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    }
    float d = amax / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * id)));
    float sum_x = (float)q * d;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sum_x += __shfl_xor(sum_x, off, 64);
    }
    int qb = (int)(unsigned char)(signed char)q;
    int qb1 = __shfl_xor(qb, 1, 64);
    int w2 = qb | (qb1 << 8);
    int w2_hi = __shfl_xor(w2, 2, 64);
    if ((sub32 & 3) == 0) {
        out_qs_blk[sub32 >> 2] = w2 | (w2_hi << 16);
    }
    if (sub32 == 0) {
        *out_ds_blk = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void hc_rms_norm_q8(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float*       __restrict__ out_xn,
    int*         __restrict__ xn_q8_qs,
    half2*       __restrict__ xn_q8_ds
) {
    __shared__ float s_red[8];
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float4* xc4 = (const float4*)(res_hc + c * 2048);
    const float4* wc4 = (const float4*)(w_norm + c * 2048);
    float4* xnc4 = (float4*)(out_xn + c * 2048);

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

    // 8 lane consecutive * 4 float = 32 elementi = 1 blocco Q8_1 (64 blocchi in 1 solo ciclo!)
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
    int gb = c * 64 + (tid >> 3);
    int sub8 = tid & 7;
    xn_q8_qs[gb * 8 + sub8] = w;

    float sum_x = (float)(q0 + q1 + q2 + q3) * d;
    sum_x += __shfl_xor(sum_x, 4, 64);
    sum_x += __shfl_xor(sum_x, 2, 64);
    sum_x += __shfl_xor(sum_x, 1, 64);
    if (sub8 == 0) {
        xn_q8_ds[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// 1b. Q8_SoA Wave64-Coalesced GEMV (w_qs plane separate from w_d plane!)
extern "C" __global__ __launch_bounds__(256, 4)
void q8_soa_gemv_sdot4(
    const int*    __restrict__ w_qs,   // [rows * k_blocks * 8]
    const half*   __restrict__ w_d,    // [rows * k_blocks]
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const int* rq = w_qs + (size_t)row * (size_t)k_blocks * 8;
    const half* rd = w_d + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        const int* wbp = rq + (b << 3);
        const int* xbp = x_qs + (b << 3);
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
        }
        acc += __half2float(rd[b]) * __half2float(x_ds[b].x) * (float)dot;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

// 1b-bis. P06: Q8_SoA GEMV multi-row per Wave64 â€” per k_blocks < 64 (es. up
// projection HC: 8192 righe x K=256 -> k_blocks=8). 8 righe per wave: lane
// l -> row_sub = l>>3, ksub = l&7; ogni lane copre i k-block b = ksub, ksub+8, ...
// Riduzione sugli 8 k-lane via DPP row_shr 1/2/4: dopo la catena la lane 8g
// contiene la somma del gruppo g (v0..v7 -> lane 0, v8..v15 -> lane 8, ...).
// Nessun readlane: chi scrive (ksub==0) legge il proprio registro.
// Launch: grid(ceil(rows/32)), block(256) -> 4 wave x 8 righe.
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

extern "C" __global__ __launch_bounds__(256, 4)
void q8_soa_gemv_multirow(
    const int*    __restrict__ w_qs,
    const half*   __restrict__ w_d,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row_sub = lane_id >> 3;      // 0..7
    int ksub    = lane_id & 7;       // 0..7
    int row = (blockIdx.x << 5) + (wave_id << 3) + row_sub;
    if (row >= rows) return;

    const int* rq = w_qs + (size_t)row * (size_t)k_blocks * 8;
    const half* rd = w_d + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = ksub; b < k_blocks; b += 8) {
        const int* wbp = rq + (b << 3);
        const int* xbp = x_qs + (b << 3);
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
        }
        acc += __half2float(rd[b]) * __half2float(x_ds[b].x) * (float)dot;
    }

    float sum = row8_sum_dpp(acc);
    // Fix U1: row_shr sposta verso lane piu' alte, la somma delle 8 lane sta in ksub == 7
    if (ksub == 7) y[row] = sum;
}

// 1c. Q4_SoA Wave64-Coalesced GEMV (833 GB/s layout!)
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemv_sdot4(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        float2 wf = __half22float2(rd[b]);
        float2 xf = __half22float2(x_ds[b]);
        const int* xp = x_qs + (b << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        xp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, xp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        xp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, xp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        xp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, xp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        xp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, xp[7], dot, false);
        acc += wf.x * xf.x * (float)dot + wf.y * xf.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

extern "C" __global__ __launch_bounds__(256, 4)
void quantize_f32_to_q8_lin(const float* __restrict__ x, int* __restrict__ out_qs, half2* __restrict__ out_ds, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* blk = x + b * 32;
    // P06: amax con carichi float4 (stesso risultato: fmaxf/fabsf associativi)
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 v = ((const float4*)blk)[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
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
        out_qs[b * 8 + j] = w;
    }
    out_ds[b] = __halves2half2(__float2half(d), __float2half(sum_x));
}

extern "C" __global__ __launch_bounds__(256, 4)
void hc_scale_silu_260(float* __restrict__ raw_260, float* __restrict__ out_inject) {
    int tid = threadIdx.x;
    raw_260[tid] = fast_silu(0.25f * raw_260[tid]);
    if (tid < 4 && out_inject != nullptr) out_inject[tid] = 0.25f * raw_260[256 + tid];
}

// P02: grid(8,1,1) block(256) â€” 1 workgroup per chunk di 256 elementi (8 WG su 60 CU
// invece di 1 sola). Niente piu' s_mix[2048] da 8 KB: ogni WG quantizza i propri
// 8 blocchi da 32 con s_blk[256] (1 KB).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_gate_mix_quant(
    const float* __restrict__ xn, const float* __restrict__ gate,
    float* __restrict__ out_f32, int* __restrict__ out_qs, half2* __restrict__ out_ds
) {
    __shared__ float s_blk[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * 256 + tid;
    float m = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = c * 2048 + i;
        m += xn[idx] * fast_sigmoid(gate[idx]);
    }
    m *= 0.25f;
    out_f32[i] = m;
    s_blk[tid] = m;
    __syncthreads();
    if (tid < 8) {
        int b = tid;
        const float* blk = s_blk + b * 32;
        float amax = 0.0f;
        for (int i2 = 0; i2 < 32; ++i2) amax = fmaxf(amax, fabsf(blk[i2]));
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
            out_qs[(blockIdx.x * 8 + b) * 8 + j] = w;
        }
        out_ds[blockIdx.x * 8 + b] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// 2. MoE Router Top-8 + Shared Gate â€” Multi-Wave LDS (P01: 15.5 ms -> ~0.3 ms)
// Launch: grid(1, 1, 1), block(1024, 1, 1) -> 16 Wave64, ognuna gestisce 16 expert.
// cur_f32[2048] cachato in LDS (8 KB): i pesi w_gate_inp [256x2048] si leggono
// una volta sola in float4 coalescenti (1 KB per iterazione di Wave64) invece del
// vecchio grid(1,1,1)/block(256) con 256 carichi scalari per thread su 1 sola CU.
extern "C" __global__ __launch_bounds__(1024, 1)
void moe_router_top8(
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ w_gate_inp_sh,
    const float* __restrict__ cur_f32,
    int*         __restrict__ out_exp_ids,
    float*       __restrict__ out_exp_weights
) {
    __shared__ float s_x[2048];
    __shared__ float s_logits[256];
    __shared__ float s_red[16];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    if (tid < 512) ((float4*)s_x)[tid] = ((const float4*)cur_f32)[tid];
    __syncthreads();

    // 16 wave x 16 expert = 256 expert; la lane splitta K=2048 in 8 chunk float4
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        int expert = wave_id * 16 + e;
        const float4* wr = (const float4*)(w_gate_inp + (size_t)expert * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = lane + (j << 6);
            float4 wv = wr[b];
            float4 xv = ((const float4*)s_x)[b];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) s_logits[expert] = sum;
    }

    // gate shared-expert: dot parallelo sui primi 256 thread (4 Wave64)
    float sh_acc = 0.0f;
    if (tid < 256) {
        const float4* wr = (const float4*)w_gate_inp_sh;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int b = tid + (j << 8);
            float4 wv = wr[b];
            float4 xv = ((const float4*)s_x)[b];
            sh_acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        sh_acc = wave64_sum_dpp(sh_acc);
        if (lane == 0) s_red[wave_id] = sh_acc;
    }
    __syncthreads();

    // U1.2: Softmax + Top-8 paralleli su 256 thread (4 Wave64) invece di 1 solo thread seriale
    if (tid < 256) {
        float val = s_logits[tid];
        float wmax = wave64_max_dpp(val);
        if (lane == 0) s_red[4 + wave_id] = wmax;
        __syncthreads();
        float gmax = fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]));
        float e = __expf(val - gmax);
        float wsum = wave64_sum_dpp(e);
        if (lane == 0) s_red[8 + wave_id] = wsum;
        __syncthreads();
        float inv_sum = 1.0f / (s_red[8] + s_red[9] + s_red[10] + s_red[11]);
        float p_val = e * inv_sum;

        float top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float w_bv = wave64_max_dpp(p_val);
            if (lane == 0) s_red[4 + wave_id] = w_bv;
            __syncthreads();
            float g_bv = fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]));
            int cand = (p_val == g_bv) ? tid : 999999;
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) {
                int o = __shfl_xor(cand, off, 64);
                if (o < cand) cand = o;
            }
            if (lane == 0) s_red[8 + wave_id] = __int_as_float(cand);
            __syncthreads();
            int best_i = min(min(__float_as_int(s_red[8]), __float_as_int(s_red[9])),
                             min(__float_as_int(s_red[10]), __float_as_int(s_red[11])));
            if (tid == best_i) p_val = -1.0f;
            if (tid == 0) {
                out_exp_ids[k] = best_i;
                out_exp_weights[k] = g_bv;
            }
            top_sum += g_bv;
        }
        if (tid == 0) {
            out_exp_weights[8] = fast_sigmoid(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
            float inv_top = 1.0f / top_sum;
            for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
        }
    }
}

// 3a. MoE Gate+Up+SwiGLU Wave64-Coalesced (ZERO duplicate computation!)
// Launch: grid(512/4 = 128, 9, 1), block(256, 1, 1) -> 1 Wave64 = 1 row (b=lane_id 0..63 = 1024B coalesced!)
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const int*   __restrict__ wgsh_qs, const half* __restrict__ wgsh_d,
    const int*   __restrict__ wush_qs, const half* __restrict__ wush_d,
    const int*   __restrict__ x_qs,  const half2* __restrict__ x_ds,
    const int*   __restrict__ exp_ids,
    float*       __restrict__ out_mid_f32 // [9 * 512]
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    int slot = blockIdx.y;
    if (row >= 512) return;

    int b = lane_id; // K=2048 -> 64 blocks = 1 iteration per Wave64!
    float2 xf = __half22float2(x_ds[b]);
    const int* xp = x_qs + (b << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

    float sg = 0.0f, su = 0.0f;
    if (slot < 8) {
        size_t off = ((size_t)exp_ids[slot] * 512 + row) * 64 + b;
        uint4 wqg = wg_qs[off]; float2 gf = __half22float2(wg_dm[off]);
        uint4 wqu = wu_qs[off]; float2 uf = __half22float2(wu_dm[off]);
        int dg = 0, du = 0;
        dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu, x0, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, x4, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu, x1, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, x5, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu, x2, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, x6, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.w & 0x0F0F0F0Fu, x3, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.w >> 4) & 0x0F0F0F0Fu, x7, dg, false);

        du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu, x0, du, false);
        du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, x4, du, false);
        du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu, x1, du, false);
        du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, x5, du, false);
        du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu, x2, du, false);
        du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, x6, du, false);
        du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu, x3, du, false);
        du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, x7, du, false);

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

    float g_sum = wave64_sum_dpp(sg);
    float u_sum = wave64_sum_dpp(su);
    if (lane_id == 0) {
        out_mid_f32[slot * 512 + row] = fast_silu(g_sum) * u_sum;
    }
}

// 3b. MoE Down Projection + HC Combine (ZERO atomicAdd! 4 rows per Wave64 = 16 lanes/row across K=512!)
// Launch: grid(2048/16 = 128, 1, 1), block(256, 1, 1) -> 16 rows/block, 4 rows/Wave64!
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const int*   __restrict__ wdsh_qs, const half* __restrict__ wdsh_d,
    const int*   __restrict__ mid_qs,  // [9 * 16 * 8]
    const half2* __restrict__ mid_ds,  // [9 * 16]
    const int*   __restrict__ exp_ids,     // [8]
    const float* __restrict__ exp_weights, // [9]
    const float* __restrict__ inject,      // [4]
    float*       __restrict__ res_hc       // [8192]
) {
    int wave_id = threadIdx.x >> 6; // 0..3
    int lane_id = threadIdx.x & 63; // 0..63
    int sub_row = lane_id >> 4;     // 0..3 (4 rows per Wave64!)
    int b       = lane_id & 15;     // 0..15 (16 blocks of 32 = 512!)
    int row     = (blockIdx.x << 4) + (wave_id << 2) + sub_row;
    if (row >= 2048) return;

    float total_acc = 0.0f;

    // 8 routed experts
    for (int k = 0; k < 8; ++k) {
        int eid = exp_ids[k];
        float w = exp_weights[k];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        uint4 wq = wd_qs[off];
        float2 df = __half22float2(wd_dm[off]);
        int mb = k * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        mp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        mp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, mp[7], dot, false);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }

    // 1 shared expert (slot 8)
    {
        float w = exp_weights[8];
        size_t off_b = (size_t)row * 16 + b;
        const int* wdp = wdsh_qs + (off_b << 3);
        int mb = 8 * 16 + b;
        float xf = __half2float(mid_ds[mb].x);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wdp[0], mp[0], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[1], mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[2], mp[2], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[3], mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[4], mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[5], mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[6], mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wdp[7], mp[7], dot, false);
        total_acc += w * (__half2float(wdsh_d[off_b]) * xf * (float)dot);
    }

    float row_sum = row16_sum_dpp(total_acc);
    if (b == 15) {
        for (int c = 0; c < 4; ++c) {
            res_hc[c * 2048 + row] += row_sum * (2.0f * fast_sigmoid(inject[c]));
        }
    }
}

// P02: grid(8,1,1) block(256) â€” 1 workgroup per chunk di 256 elementi (era 1 WG sola).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_combine(float* __restrict__ res_hc, const float* __restrict__ block_out, const float* __restrict__ inject) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float bo = block_out[i];
    #pragma unroll
    for (int c = 0; c < 4; ++c) res_hc[c * 2048 + i] += bo * (2.0f * fast_sigmoid(inject[c]));
}

// ============================================================================
// P04: GPU ARGMAX su 248320 logits -> UNICO i32 (4 byte) in pinned host RAM.
// Elimina il copy_to_host da 993 KB/token e il loop CPU su 248k float.
// grid(1,1,1) block(1024): 16 Wave64 con argmax locale + riduzione DPP sul valore,
// poi s_val/s_idx cross-wave e vincitore finale (tie: indice piu' basso, come il
// loop CPU originale).
// ============================================================================
extern "C" __global__ __launch_bounds__(1024, 1)
void gpu_argmax_logits(
    const float* __restrict__ logits, // [248320]
    int*         __restrict__ out_id  // [1] in pinned host RAM
) {
    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    float best_v = -3.0e38f;
    int best_i = 0;
    for (int i = tid; i < 248320; i += 1024) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    float wmax = wave64_max_dpp(best_v);
    // indice del valore massimo dentro la wave: il lane che lo possiede vince,
    // a parita' di valore vince l'indice piu' basso (confronto sequenziale LSU).
    int widx = 0x7FFFFFFF;
    if (best_v == wmax) widx = best_i;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        // Fix U1: firma HIP __shfl_xor(var, laneMask, width)
        int other = __shfl_xor(widx, off, 64);
        if (other < widx) widx = other;
    }
    if (lane == 0) { s_val[wave_id] = wmax; s_idx[wave_id] = widx; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0]; int bi = s_idx[0];
        for (int w = 1; w < 16; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        *out_id = bi;
    }
}

// ============================================================================
// FASE U2: Mega-Fusion Hyperconnections in LDS
// ============================================================================

// U2.2: Fonde hc_rms_norm_q8 + hc_down_inject (Q8SoA) + hc_scale_silu_260 + quantize(8)
// Launch: grid(1, 1, 1), block(1024, 1, 1) -> 16 Wave64
extern "C" __global__ __launch_bounds__(1024, 1)
void hc_fused_prep(
    const float* __restrict__ res_hc,      // [8192]
    const float* __restrict__ w_norm,      // [8192]
    const int*   __restrict__ w_di_qs,     // [rows_di * 256 * 8] Q8SoA
    const half*  __restrict__ w_di_d,      // [rows_di * 256]
    float*       __restrict__ out_xn,      // [8192]
    int*         __restrict__ raw256_qs,   // [64] (8 blocchi * 8 int)
    half2*       __restrict__ raw256_ds,   // [8]
    float*       __restrict__ out_inject,  // [4] o nullptr
    int rows_di                            // 260 o 256
) {
    __shared__ float s_red[16];
    __shared__ int   s_xn_qs[256 * 8];
    __shared__ half2 s_xn_ds[256];
    __shared__ float s_raw[260];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    // 1. 4 canali in parallelo (4 Wave64 per canale)
    int c = tid >> 8;
    int local_tid = tid & 255;
    const float* xc = res_hc + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* xnc = out_xn + c * 2048;

    float ss = 0.0f;
    for (int i = local_tid; i < 2048; i += 256) { float v = xc[i]; ss += v * v; }
    float wsum = wave64_sum_dpp(ss);
    if (lane == 0) s_red[wave_id] = wsum;
    __syncthreads();

    float rms_inv = rsqrtf((s_red[c * 4 + 0] + s_red[c * 4 + 1] + s_red[c * 4 + 2] + s_red[c * 4 + 3]) / 2048.0f + 1e-6f);
    for (int i = local_tid; i < 2048; i += 256) {
        xnc[i] = xc[i] * rms_inv * wc[i];
    }
    __syncthreads();

    // 2. Quantizzazione Q8 di xn[8192] direttamente in LDS (256 blocchi da 32)
    if (tid < 256) {
        const float* blk = out_xn + tid * 32;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 v = ((const float4*)blk)[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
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
            s_xn_qs[tid * 8 + j] = w;
        }
        s_xn_ds[tid] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
    __syncthreads();

    // 3. GEMV down_inject [rows_di x 8192] leggendo s_xn_qs/ds da LDS
    for (int row = wave_id; row < rows_di; row += 16) {
        const int* rq = w_di_qs + (size_t)row * 256 * 8;
        const half* rd = w_di_d + (size_t)row * 256;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b = lane + (j << 6);
            const int* wbp = rq + (b << 3);
            const int* xbp = s_xn_qs + (b << 3);
            int dot = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot = __builtin_amdgcn_sdot4(wbp[k], xbp[k], dot, false);
            acc += __half2float(rd[b]) * __half2float(s_xn_ds[b].x) * (float)dot;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) s_raw[row] = sum;
    }
    __syncthreads();

    // 4. Scale + SiLU + inject + quantize 256 -> raw256_qs/ds
    if (tid < 256) {
        if (tid < 4 && out_inject != nullptr) out_inject[tid] = 0.25f * s_raw[256 + tid];
        s_raw[tid] = fast_silu(0.25f * s_raw[tid]);
    }
    __syncthreads();

    if (tid < 8) {
        const float* blk = s_raw + tid * 32;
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
            raw256_qs[tid * 8 + j] = w;
        }
        raw256_ds[tid] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// U2.3: Fonde hc_up (Q8SoA [2048, 4, 256]) + hc_gate_mix_quant in 1 kernel
// Launch: grid(64, 1, 1), block(1024, 1, 1) -> 32 canali i per WG, 1 blocco Q8 per WG
extern "C" __global__ __launch_bounds__(1024, 1)
void hc_fused_up_mix_q8(
    const int*   __restrict__ w_up_qs,   // [2048 * 4 * 8 * 8] Q8SoA riordinato [2048, 4, 256]
    const half*  __restrict__ w_up_d,    // [2048 * 4 * 8]
    const int*   __restrict__ raw256_qs, // [64]
    const half2* __restrict__ raw256_ds, // [8]
    const float* __restrict__ xn,        // [8192]
    float*       __restrict__ out_f32,   // [2048]
    int*         __restrict__ out_qs,    // [64 * 8]
    half2*       __restrict__ out_ds     // [64]
) {
    __shared__ int   s_x_qs[64];
    __shared__ half2 s_x_ds[8];
    __shared__ float s_terms[128];
    __shared__ float s_mix[32];

    int tid = threadIdx.x;
    if (tid < 64) s_x_qs[tid] = raw256_qs[tid];
    if (tid < 8)  s_x_ds[tid] = raw256_ds[tid];
    __syncthreads();

    int wave_id = tid >> 6;   // 0..15
    int lane    = tid & 63;   // 0..63
    int row_sub = lane >> 3;  // 0..7
    int ksub    = lane & 7;   // 0..7
    int row     = (blockIdx.x << 7) + (wave_id << 3) + row_sub; // 0..8191

    const int* wbp = w_up_qs + ((size_t)row * 8 + ksub) * 8;
    const int* xbp = s_x_qs + (ksub << 3);
    int dot = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
    float acc = __half2float(w_up_d[(size_t)row * 8 + ksub]) * __half2float(s_x_ds[ksub].x) * (float)dot;
    float sum = row8_sum_dpp(acc);

    int i_base = blockIdx.x << 5;
    if (ksub == 7) {
        int i_local = (wave_id << 1) + (row_sub >> 2);
        int c = row_sub & 3;
        s_terms[i_local * 4 + c] = xn[c * 2048 + i_base + i_local] * fast_sigmoid(sum);
    }
    __syncthreads();

    if (tid < 32) {
        float m = 0.25f * (s_terms[tid * 4 + 0] + s_terms[tid * 4 + 1] + s_terms[tid * 4 + 2] + s_terms[tid * 4 + 3]);
        out_f32[i_base + tid] = m;
        s_mix[tid] = m;
    }
    __syncthreads();

    if (tid == 0) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_mix[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(s_mix[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            out_qs[blockIdx.x * 8 + j] = w;
        }
        out_ds[blockIdx.x] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void hc_scale_silu_quant256(
    float* __restrict__ raw_260,
    float* __restrict__ out_inject,
    int*   __restrict__ raw256_qs,
    half2* __restrict__ raw256_ds
) {
    __shared__ float s_raw[256];
    int tid = threadIdx.x;
    if (tid < 4 && out_inject != nullptr) out_inject[tid] = 0.25f * raw_260[256 + tid];
    float v = fast_silu(0.25f * raw_260[tid]);
    s_raw[tid] = v;
    __syncthreads();
    if (tid < 8) {
        const float* blk = s_raw + tid * 32;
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
            raw256_qs[tid * 8 + j] = w;
        }
        raw256_ds[tid] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// U3.2: Q4SoA GEMV + HC Combine fuso nell'epilogo (elimina 40 chiamate a hc_combine)
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemv_sdot4_hc(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    const float*  __restrict__ inject,
    float*        __restrict__ res_hc,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        float2 wf = __half22float2(rd[b]);
        float2 xf = __half22float2(x_ds[b]);
        const int* xp = x_qs + (b << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        xp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, xp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        xp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, xp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        xp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, xp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        xp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, xp[7], dot, false);
        acc += wf.x * xf.x * (float)dot + wf.y * xf.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) res_hc[c * 2048 + row] += sum * (2.0f * fast_sigmoid(inject[c]));
    }
}

// ============================================================================
// STEP X2.1: Router MoE su 32 CU (da 45 GB/s su 1 CU a ~700 GB/s su 32 CU!)
// Launch: grid(32, 1, 1), block(256, 1, 1) -> 4 Wave64/WG, 8 expert/WG
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_gemv(
    const float* __restrict__ w_gate_inp,     // [256 * 2048]
    const float* __restrict__ w_gate_inp_sh,  // [2048]
    const float* __restrict__ cur_f32,        // [2048]
    float*       __restrict__ out_logits      // [257] (0..255 experts, 256=shared)
) {
    __shared__ float s_x[2048];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    // Carica cur_f32[2048] in LDS con float4 coalescenti (512 float4 / 256 thread = 2 iter)
    ((float4*)s_x)[tid]       = ((const float4*)cur_f32)[tid];
    ((float4*)s_x)[tid + 256] = ((const float4*)cur_f32)[tid + 256];
    __syncthreads();

    int base_e = blockIdx.x * 8;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int expert = base_e + wave_id * 2 + r;
        const float4* wr = (const float4*)(w_gate_inp + (size_t)expert * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = lane + (j << 6);
            float4 wv = wr[b];
            float4 xv = ((const float4*)s_x)[b];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) out_logits[expert] = sum;
    }

    // WG 0 calcola anche il dot shared-expert
    if (blockIdx.x == 0 && wave_id == 0) {
        const float4* wr = (const float4*)w_gate_inp_sh;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int b = lane + (j << 6);
            float4 wv = wr[b];
            float4 xv = ((const float4*)s_x)[b];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) out_logits[256] = sum;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_top8_select(
    const float* __restrict__ in_logits,       // [257]
    int*         __restrict__ out_exp_ids,     // [8]
    float*       __restrict__ out_exp_weights  // [9]
) {
    __shared__ float s_red[8];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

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
        if (tid == 0) {
            out_exp_ids[k] = best_i;
            out_exp_weights[k] = g_bv;
        }
        top_sum += g_bv;
    }
    if (tid == 0) {
        out_exp_weights[8] = fast_sigmoid(in_logits[256]);
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
    }
}

// ============================================================================
// STEP X2.2: q4_soa_gemv_sdot4_hc_lds (16 righe/WG + LDS x + XOR Channel Swizzle)
// Launch: grid(rows / 16 = 128, 1, 1), block(256, 1, 1) per K=4096 (k_blocks=128)
// Risolve HBM2 Channel Partition Camping su stride 2048B e RMW sparso!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemv_sdot4_hc_lds(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,   // [128 * 8]
    const half2*  __restrict__ x_ds,   // [128]
    const float*  __restrict__ inject, // [4]
    float*        __restrict__ res_hc, // [4 * 2048]
    int rows,
    int k_blocks
) {
    __shared__ int   s_xqs[128 * 8];
    __shared__ half2 s_xds[128];
    __shared__ float s_out[16];
    __shared__ float s_inj[4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    // Carica x_qs (4 KB) e x_ds (512 B) una sola volta in LDS per tutte le 16 righe
    ((int4*)s_xqs)[tid] = ((const int4*)x_qs)[tid];
    if (tid < 128) s_xds[tid] = x_ds[tid];
    if (tid < 4)   s_inj[tid] = 2.0f * fast_sigmoid(inject[tid]);
    __syncthreads();

    int base_row = blockIdx.x << 4; // 16 righe per WG
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + wave_id * 4 + r;
        const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
        const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
        // XOR Channel Swizzling: distribuisce le lane su tutti i 16 canali HBM2
        int b0 = (lane_id + ((row & 15) << 2)) & 63;
        int b1 = b0 + 64;

        uint4 wq0 = rq[b0]; float2 wf0 = __half22float2(rd[b0]);
        float2 xf0 = __half22float2(s_xds[b0]);
        const int* xp0 = s_xqs + (b0 << 3);
        int dot0 = 0;
        dot0 = __builtin_amdgcn_sdot4(wq0.x & 0x0F0F0F0Fu,        xp0[0], dot0, false);
        dot0 = __builtin_amdgcn_sdot4((wq0.x >> 4) & 0x0F0F0F0Fu, xp0[4], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wq0.y & 0x0F0F0F0Fu,        xp0[1], dot0, false);
        dot0 = __builtin_amdgcn_sdot4((wq0.y >> 4) & 0x0F0F0F0Fu, xp0[5], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wq0.z & 0x0F0F0F0Fu,        xp0[2], dot0, false);
        dot0 = __builtin_amdgcn_sdot4((wq0.z >> 4) & 0x0F0F0F0Fu, xp0[6], dot0, false);
        dot0 = __builtin_amdgcn_sdot4(wq0.w & 0x0F0F0F0Fu,        xp0[3], dot0, false);
        dot0 = __builtin_amdgcn_sdot4((wq0.w >> 4) & 0x0F0F0F0Fu, xp0[7], dot0, false);
        float acc = wf0.x * xf0.x * (float)dot0 + wf0.y * xf0.y;

        uint4 wq1 = rq[b1]; float2 wf1 = __half22float2(rd[b1]);
        float2 xf1 = __half22float2(s_xds[b1]);
        const int* xp1 = s_xqs + (b1 << 3);
        int dot1 = 0;
        dot1 = __builtin_amdgcn_sdot4(wq1.x & 0x0F0F0F0Fu,        xp1[0], dot1, false);
        dot1 = __builtin_amdgcn_sdot4((wq1.x >> 4) & 0x0F0F0F0Fu, xp1[4], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wq1.y & 0x0F0F0F0Fu,        xp1[1], dot1, false);
        dot1 = __builtin_amdgcn_sdot4((wq1.y >> 4) & 0x0F0F0F0Fu, xp1[5], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wq1.z & 0x0F0F0F0Fu,        xp1[2], dot1, false);
        dot1 = __builtin_amdgcn_sdot4((wq1.z >> 4) & 0x0F0F0F0Fu, xp1[6], dot1, false);
        dot1 = __builtin_amdgcn_sdot4(wq1.w & 0x0F0F0F0Fu,        xp1[3], dot1, false);
        dot1 = __builtin_amdgcn_sdot4((wq1.w >> 4) & 0x0F0F0F0Fu, xp1[7], dot1, false);
        acc += wf1.x * xf1.x * (float)dot1 + wf1.y * xf1.y;

        float sum = wave64_sum_dpp(acc);
        if (lane_id == 0) s_out[wave_id * 4 + r] = sum;
    }
    __syncthreads();

    // Scrittura coalescente su res_hc: 64 thread scrivono 4 canali x 16 float contigui!
    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        res_hc[c * 2048 + base_row + r] += s_out[r] * s_inj[c];
    }
}

// ============================================================================
// STEP X2.5: gpu_argmax su 60 CU (da 96.6 us a ~5 us!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void gpu_argmax_stage1(
    const float* __restrict__ logits,     // [248320]
    float*       __restrict__ part_val,   // [60]
    int*         __restrict__ part_idx    // [60]
) {
    __shared__ float s_val[4];
    __shared__ int   s_idx[4];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;
    int gid = blockIdx.x * 256 + tid;
    int stride = 60 * 256;

    float best_v = -3.0e38f;
    int best_i = 0;
    for (int i = gid; i < 248320; i += stride) {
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
        part_val[blockIdx.x] = bv;
        part_idx[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(64, 4)
void gpu_argmax_stage2(
    const float* __restrict__ part_val, // [60]
    const int*   __restrict__ part_idx, // [60]
    int*         __restrict__ out_id    // [1] pinned host RAM
) {
    int lane = threadIdx.x;
    float v = (lane < 60) ? part_val[lane] : -3.0e38f;
    int idx = (lane < 60) ? part_idx[lane] : 0x7FFFFFFF;
    float wmax = wave64_max_dpp(v);
    int widx = (v == wmax) ? idx : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        int other = __shfl_xor(widx, off, 64);
        if (other < widx) widx = other;
    }
    if (lane == 0) *out_id = widx;
}

// ============================================================================
// STEP X2.3a: q8_soa_gemv_5row (grid(52,1,1), block(320,1,1) = 5 Wave64/WG)
// Elimina il tail-effect di grid(65) su 60 CU per hc_down_inject (260 righe = 52*5 esatti!)
// ============================================================================
extern "C" __global__ __launch_bounds__(320, 3)
void q8_soa_gemv_5row(
    const int*    __restrict__ w_qs,
    const half*   __restrict__ w_d,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6; // 0..4
    int lane_id = threadIdx.x & 63;
    int row = blockIdx.x * 5 + wave_id;
    if (row >= rows) return;

    const int* rq = w_qs + (size_t)row * (size_t)k_blocks * 8;
    const half* rd = w_d + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        const int* wbp = rq + (b << 3);
        const int* xbp = x_qs + (b << 3);
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
        acc += __half2float(rd[b]) * __half2float(x_ds[b].x) * (float)dot;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

// ============================================================================
// STEP X2.3b: hc_fused_silu_up_mix_q8 (grid(32,1,1), block(512,1,1) = 32 CU, 1 ondata!)
// Fonde hc_scale_silu_quant256 + hc_fused_up_mix_q8 in un solo lancio:
// - elimina 81 kernel hc_scale_silu_quant256
// - elimina tail-effect grid(64) su 60 CU (ora 32 WG = 64 canali/WG)
// - quantizza 2 blocchi Q8 in parallelo su 2 thread (zero barriera su 1024 thread)
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q8(
    const int*   __restrict__ w_up_qs,    // [2048 * 4 * 8 * 8] Q8SoA [2048, 4, 256]
    const half*  __restrict__ w_up_d,     // [2048 * 4 * 8]
    const float* __restrict__ raw_260,    // [260]
    float*       __restrict__ out_inject, // [4] o nullptr
    const float* __restrict__ xn,         // [8192]
    float*       __restrict__ out_f32,    // [2048]
    int*         __restrict__ out_qs,     // [64 * 8]
    half2*       __restrict__ out_ds      // [64]
) {
    __shared__ int   s_x_qs[64];
    __shared__ half2 s_x_ds[8];
    __shared__ float s_terms[256]; // 64 canali * 4 stream

    int tid = threadIdx.x;
    // Fase A2.1: 256 thread quantizzano direttamente in registri gli 8 blocchi di raw_260 (elimina s_raw[256] e 1 barriera!)
    if (tid < 256) {
        if (blockIdx.x == 0 && tid < 4 && out_inject != nullptr) {
            out_inject[tid] = 0.25f * raw_260[256 + tid];
        }
        float v_raw = fast_silu(0.25f * raw_260[tid]);
        int blk_id = tid >> 5;
        int sub32 = tid & 31;
        quantize_q8_32lanes(v_raw, sub32, s_x_qs + blk_id * 8, s_x_ds + blk_id);
    }
    __syncthreads();

    int wave_id = tid >> 6;   // 0..7
    int lane    = tid & 63;   // 0..63
    int row_sub = lane >> 3;  // 0..7 (8 righe/wave)
    int ksub    = lane & 7;   // 0..7
    int i_base  = blockIdx.x << 6; // 64 canali per WG

    // 8 wave * 8 righe = 64 righe per iter; 4 iter = 256 righe (64 canali * 4 stream)
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 6) + (wave_id << 3) + row_sub; // 0..255
        int row = (blockIdx.x << 8) + local_row;
        const int* wbp = w_up_qs + ((size_t)row * 8 + ksub) * 8;
        const int* xbp = s_x_qs + (ksub << 3);
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
        float acc = __half2float(w_up_d[(size_t)row * 8 + ksub]) * __half2float(s_x_ds[ksub].x) * (float)dot;
        float sum = row8_sum_dpp(acc);
        if (ksub == 7) {
            int i_local = local_row >> 2; // 0..63
            int c = local_row & 3;
            s_terms[local_row] = xn[c * 2048 + i_base + i_local] * fast_sigmoid(sum);
        }
    }
    __syncthreads();

    if (tid < 64) {
        float m = 0.25f * (s_terms[tid * 4 + 0] + s_terms[tid * 4 + 1] + s_terms[tid * 4 + 2] + s_terms[tid * 4 + 3]);
        out_f32[i_base + tid] = m;
        // Fase A2.1: 1 Wave64 (64 thread = 2 mezze-wave) quantizza in 1 ciclo i 2 blocchi Q8 senza s_mix[64] nÃ© barriera!
        int gb = blockIdx.x * 2 + (tid >> 5);
        quantize_q8_32lanes(m, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

// ============================================================================
// STEP X2.3c: moe_gate_up_swiglu_q8 (grid(16, 9, 1), block(256, 1, 1))
// Ogni WG calcola 32 righe (= 1 blocco Q8 esatto!) e quantizza in-kernel,
// eliminando 40 chiamate a quantize_f32_to_q8_lin + buffer d_moe_mid_f32!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_q8(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const int*   __restrict__ wgsh_qs, const half* __restrict__ wgsh_d,
    const int*   __restrict__ wush_qs, const half* __restrict__ wush_d,
    const int*   __restrict__ x_qs,  const half2* __restrict__ x_ds,
    const int*   __restrict__ exp_ids,
    int*         __restrict__ out_mid_qs, // [9 * 16 * 8]
    half2*       __restrict__ out_mid_ds  // [9 * 16]
) {
    __shared__ float s_mid[32];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int slot = blockIdx.y;
    int base_row = blockIdx.x << 5; // 32 righe per WG = 1 blocco Q8

    int b = lane_id;
    float2 xf = __half22float2(x_ds[b]);
    const int* xp = x_qs + (b << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

    int eid = (slot < 8) ? exp_ids[slot] : 0;

    // 4 wave * 8 iter = 32 righe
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
            dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu, x0, dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, x4, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu, x1, dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, x5, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu, x2, dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, x6, dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.w & 0x0F0F0F0Fu, x3, dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.w >> 4) & 0x0F0F0F0Fu, x7, dg, false);

            du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu, x0, du, false);
            du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, x4, du, false);
            du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu, x1, du, false);
            du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, x5, du, false);
            du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu, x2, du, false);
            du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, x6, du, false);
            du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu, x3, du, false);
            du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, x7, du, false);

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
        float g_sum = wave64_sum_dpp(sg);
        float u_sum = wave64_sum_dpp(su);
        if (lane_id == 0) s_mid[r_loc] = fast_silu(g_sum) * u_sum;
    }
    __syncthreads();

    // Fase A2.1: quantizzazione Q8 parallela su 32 lane invece di tid == 0 seriale!
    if (tid < 32) {
        int gb = slot * 16 + blockIdx.x;
        quantize_q8_32lanes(s_mid[tid], tid, out_mid_qs + gb * 8, out_mid_ds + gb);
    }
}

// ============================================================================
// FASE A2.4-v2: q4_soa_gemv_sdot4_k64_lds -> Zero-LDS, Zero-Barrier, Zero-Loop, 10 waves/SIMD + XOR Swizzle!
// Grid: (rows / 4, 1, 1), Block: (256, 1, 1) -> mantiene 128 WG su rows=512 (60 CU sempre sature!)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void q4_soa_gemv_sdot4_k64_lds(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,   // [64 * 8] in L2 TCC
    const half2*  __restrict__ x_ds,   // [64] in L2 TCC
    float*        __restrict__ y,
    int rows
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    // XOR Channel Swizzling gratuito (1 ciclo): rompe il partition camping HBM2 su stride 1024B!
    int b = lane_id ^ ((row & 15) << 2);
    size_t off = ((size_t)row << 6) + b;

    uint4 wq = w_qs[off];
    float2 wf = __half22float2(w_dm[off]);
    float2 xf = __half22float2(x_ds[b]);
    const int* xp = x_qs + (b << 3);

    int dot = 0;
    dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        xp[0], dot, false);
    dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, xp[4], dot, false);
    dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        xp[1], dot, false);
    dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, xp[5], dot, false);
    dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        xp[2], dot, false);
    dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, xp[6], dot, false);
    dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        xp[3], dot, false);
    dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, xp[7], dot, false);

    float sum = wave64_sum_dpp(wf.x * xf.x * (float)dot + wf.y * xf.y);
    if (lane_id == 0) y[row] = sum;
}

// ============================================================================
// STEP X3.1: MTP enorm(emb) + hnorm(h_trunk)_c -> concat [4096] -> Q8 [4 * 128 blocchi]
// Launch: grid(4, 1, 1), block(256, 1, 1) -> 1 WG per stream c=0..3
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void mtp_enorm_hnorm_q8(
    const float* __restrict__ emb_2048,   // [2048]
    const float* __restrict__ h_trunk,    // [4 * 2048]
    const float* __restrict__ enorm_w,    // [2048]
    const float* __restrict__ hnorm_w,    // [4 * 2048]
    int*         __restrict__ out_qs,     // [4 * 128 * 8]
    half2*       __restrict__ out_ds      // [4 * 128]
) {
    __shared__ float s_red[8];
    __shared__ float s_buf[4096];
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    const float* hc = h_trunk + c * 2048;
    const float* hw = hnorm_w + c * 2048;

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float ve = emb_2048[i]; se += ve * ve;
        float vh = hc[i];       sh += vh * vh;
    }
    float we = wave64_sum_dpp(se);
    float wh = wave64_sum_dpp(sh);
    if (lane == 0) { s_red[wave_id] = we; s_red[4 + wave_id] = wh; }
    __syncthreads();

    float re = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 2048.0f + 1e-6f);
    float rh = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) / 2048.0f + 1e-6f);

    for (int i = tid; i < 2048; i += 256) {
        s_buf[i]        = emb_2048[i] * re * enorm_w[i];
        s_buf[2048 + i] = hc[i] * rh * hw[i];
    }
    __syncthreads();

    // Quantizza i 128 blocchi da 32 di s_buf[4096]
    if (tid < 128) {
        const float* blk = s_buf + tid * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        float sum_x = 0.0f;
        int gb = c * 128 + tid;
        for (int j = 0; j < 8; ++j) {
            int w = 0;
            for (int bi = 0; bi < 4; ++bi) {
                int q = max(-127, min(127, __float2int_rn(blk[j * 4 + bi] * id)));
                sum_x += (float)q * d;
                w |= ((int)(unsigned char)(signed char)q) << (bi * 8);
            }
            out_qs[gb * 8 + j] = w;
        }
        out_ds[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// ============================================================================
// FASE A3 (Pack v4): Router FP16 + Wave64 Top-8 + Q4SoA per HC & Shared Expert
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_router_gemv_f16(
    const half*  __restrict__ w_gate_inp,     // [256 * 2048] FP16
    const half*  __restrict__ w_gate_inp_sh,  // [2048] FP16
    const float* __restrict__ cur_f32,        // [2048]
    float*       __restrict__ out_logits      // [257]
) {
    __shared__ float s_x[2048];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    ((float4*)s_x)[tid]       = ((const float4*)cur_f32)[tid];
    ((float4*)s_x)[tid + 256] = ((const float4*)cur_f32)[tid + 256];
    __syncthreads();

    const float4* sx = (const float4*)s_x;
    int base_e = blockIdx.x * 8;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int expert = base_e + wave_id * 2 + r;
        const uint4* wr = (const uint4*)(w_gate_inp + (size_t)expert * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b = lane + (j << 6); // 0..255 (8 half per iter * 256 = 2048)
            uint4 wv = wr[b];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]);
            float2 f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]);
            float2 f3 = __half22float2(h[3]);
            float4 x0 = sx[b * 2];
            float4 x1 = sx[b * 2 + 1];
            acc += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                 + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) out_logits[expert] = sum;
    }

    if (blockIdx.x == 0 && wave_id == 0) {
        const uint4* wr = (const uint4*)w_gate_inp_sh;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b = lane + (j << 6);
            uint4 wv = wr[b];
            const half2* h = (const half2*)&wv;
            float2 f0 = __half22float2(h[0]);
            float2 f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]);
            float2 f3 = __half22float2(h[3]);
            float4 x0 = sx[b * 2];
            float4 x1 = sx[b * 2 + 1];
            acc += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                 + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) out_logits[256] = sum;
    }
}

// 1 sola Wave64: zero __syncthreads, zero LDS -> 1-2 us invece di 9.45 us!
extern "C" __global__ __launch_bounds__(64, 4)
void moe_router_top8_select_w64(
    const float* __restrict__ in_logits,       // [257]
    int*         __restrict__ out_exp_ids,     // [8]
    float*       __restrict__ out_exp_weights  // [9]
) {
    int lane = threadIdx.x;
    float v0 = in_logits[lane];
    float v1 = in_logits[64 + lane];
    float v2 = in_logits[128 + lane];
    float v3 = in_logits[192 + lane];
    float sh_logit = (lane == 0) ? in_logits[256] : 0.0f;

    float lmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    float gmax = wave64_max_dpp(lmax);

    float e0 = __expf(v0 - gmax);
    float e1 = __expf(v1 - gmax);
    float e2 = __expf(v2 - gmax);
    float e3 = __expf(v3 - gmax);
    float gsum = wave64_sum_dpp(e0 + e1 + e2 + e3);
    float inv_sum = 1.0f / gsum;

    float p[4] = { e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum };
    float top_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bval = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
        float g_bv = wave64_max_dpp(bval);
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
        out_exp_weights[8] = fast_sigmoid(sh_logit);
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
    }
}

extern "C" __global__ __launch_bounds__(320, 3)
void q4_soa_gemv_5row(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6; // 0..4
    int lane_id = threadIdx.x & 63;
    int row = blockIdx.x * 5 + wave_id;
    if (row >= rows) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* rd = w_dm + (size_t)row * (size_t)k_blocks;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        float2 wf = __half22float2(rd[b]);
        float2 xf = __half22float2(x_ds[b]);
        const int* xp = x_qs + (b << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        xp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, xp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        xp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, xp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        xp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, xp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        xp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, xp[7], dot, false);
        acc += wf.x * xf.x * (float)dot + wf.y * xf.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q4(
    const uint4* __restrict__ w_up_qs,    // [2048 * 4 * 8] Q4SoA [2048, 4, 256]
    const half2* __restrict__ w_up_dm,    // [2048 * 4 * 8]
    const float* __restrict__ raw_260,    // [260]
    float*       __restrict__ out_inject, // [4] o nullptr
    const float* __restrict__ xn,         // [8192]
    float*       __restrict__ out_f32,    // [2048]
    int*         __restrict__ out_qs,     // [64 * 8]
    half2*       __restrict__ out_ds      // [64]
) {
    __shared__ int   s_x_qs[64];
    __shared__ half2 s_x_ds[8];
    __shared__ float s_terms[256];

    int tid = threadIdx.x;
    if (tid < 256) {
        if (blockIdx.x == 0 && tid < 4 && out_inject != nullptr) {
            out_inject[tid] = 0.25f * raw_260[256 + tid];
        }
        float v_raw = fast_silu(0.25f * raw_260[tid]);
        int blk_id = tid >> 5;
        quantize_q8_32lanes(v_raw, tid & 31, s_x_qs + blk_id * 8, s_x_ds + blk_id);
    }
    __syncthreads();

    int wave_id = tid >> 6;   // 0..7
    int lane    = tid & 63;   // 0..63
    int row_sub = lane >> 3;  // 0..7
    int ksub    = lane & 7;   // 0..7
    int i_base  = blockIdx.x << 6;

    float2 xf = __half22float2(s_x_ds[ksub]);
    const int* xp = s_x_qs + (ksub << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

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
        float sum = row8_sum_dpp(acc);
        if (ksub == 7) {
            int i_local = local_row >> 2;
            int c = local_row & 3;
            s_terms[local_row] = xn[c * 2048 + i_base + i_local] * fast_sigmoid(sum);
        }
    }
    __syncthreads();

    if (tid < 64) {
        float m = 0.25f * (s_terms[tid * 4 + 0] + s_terms[tid * 4 + 1] + s_terms[tid * 4 + 2] + s_terms[tid * 4 + 3]);
        out_f32[i_base + tid] = m;
        int gb = blockIdx.x * 2 + (tid >> 5);
        quantize_q8_32lanes(m, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

// Tutti i 9 slot (8 routed + 1 shared) in Q4SoA uniforme -> zero branch Q8!
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_q4_all(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const uint4* __restrict__ wgsh_qs, const half2* __restrict__ wgsh_dm,
    const uint4* __restrict__ wush_qs, const half2* __restrict__ wush_dm,
    const int*   __restrict__ x_qs,  const half2* __restrict__ x_ds,
    const int*   __restrict__ exp_ids,
    int*         __restrict__ out_mid_qs, // [9 * 16 * 8]
    half2*       __restrict__ out_mid_ds  // [9 * 16]
) {
    __shared__ float s_mid[32];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int slot = blockIdx.y;
    int base_row = blockIdx.x << 5;

    int b = lane_id;
    float2 xf = __half22float2(x_ds[b]);
    const int* xp = x_qs + (b << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

    size_t base_off = (slot < 8)
        ? ((size_t)exp_ids[slot] * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4* bg_qs = (slot < 8) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const half2* bg_dm = (slot < 8) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4* bu_qs = (slot < 8) ? (wu_qs + base_off) : (wush_qs + base_off);
    const half2* bu_dm = (slot < 8) ? (wu_dm + base_off) : (wush_dm + base_off);

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r_loc = (it << 2) + wave_id;
        size_t roff = (size_t)r_loc * 64;
        uint4 wqg = bg_qs[roff]; float2 gf = __half22float2(bg_dm[roff]);
        uint4 wqu = bu_qs[roff]; float2 uf = __half22float2(bu_dm[roff]);

        int dg = 0, du = 0;
        dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu, x0, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, x4, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu, x1, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, x5, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu, x2, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, x6, dg, false);
        dg = __builtin_amdgcn_sdot4(wqg.w & 0x0F0F0F0Fu, x3, dg, false);
        dg = __builtin_amdgcn_sdot4((wqg.w >> 4) & 0x0F0F0F0Fu, x7, dg, false);

        du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu, x0, du, false);
        du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, x4, du, false);
        du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu, x1, du, false);
        du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, x5, du, false);
        du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu, x2, du, false);
        du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, x6, du, false);
        du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu, x3, du, false);
        du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, x7, du, false);

        float sg = gf.x * xf.x * (float)dg + gf.y * xf.y;
        float su = uf.x * xf.x * (float)du + uf.y * xf.y;
        float g_sum = wave64_sum_dpp(sg);
        float u_sum = wave64_sum_dpp(su);
        if (lane_id == 0) s_mid[r_loc] = fast_silu(g_sum) * u_sum;
    }
    __syncthreads();

    if (tid < 32) {
        int gb = slot * 16 + blockIdx.x;
        quantize_q8_32lanes(s_mid[tid], tid, out_mid_qs + gb * 8, out_mid_ds + gb);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc_q4(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const uint4* __restrict__ wdsh_qs, const half2* __restrict__ wdsh_dm,
    const int*   __restrict__ mid_qs,      // [9 * 16 * 8]
    const half2* __restrict__ mid_ds,      // [9 * 16]
    const int*   __restrict__ exp_ids,     // [8]
    const float* __restrict__ exp_weights, // [9]
    const float* __restrict__ inject,      // [4]
    float*       __restrict__ res_hc       // [8192]
) {
    __shared__ float s_out[16];
    __shared__ float s_inj[4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6; // 0..3
    int lane_id = tid & 63; // 0..63
    int sub_row = lane_id >> 4; // 0..3
    int b       = lane_id & 15; // 0..15
    int base_row = blockIdx.x << 4;
    int row     = base_row + (wave_id << 2) + sub_row;

    if (tid < 4) s_inj[tid] = 2.0f * fast_sigmoid(inject[tid]);

    float total_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int eid = exp_ids[k];
        float w = exp_weights[k];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        uint4 wq = wd_qs[off];
        float2 df = __half22float2(wd_dm[off]);
        int mb = k * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        mp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        mp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, mp[7], dot, false);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }

    // Slot 8 (shared expert) in Q4SoA
    {
        float w = exp_weights[8];
        size_t off = (size_t)row * 16 + b;
        uint4 wq = wdsh_qs[off];
        float2 df = __half22float2(wdsh_dm[off]);
        int mb = 8 * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        mp[0], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, mp[4], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        mp[1], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, mp[5], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        mp[2], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, mp[6], dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        mp[3], dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, mp[7], dot, false);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }

    float row_sum = row16_sum_dpp(total_acc);
    if (b == 15) s_out[(wave_id << 2) + sub_row] = row_sum;
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        res_hc[c * 2048 + base_row + r] += s_out[r] * s_inj[c];
    }
}

// ============================================================================
// Q5_MI50_SOA (dtype = 5): 16B qs_lo + 4B qh_mask + 4B dm [d:f16, m:f16]
// ============================================================================
__device__ __forceinline__ int q5_sdot4_regs(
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

extern "C" __global__ __launch_bounds__(256, 4)
void q5_soa_gemv_sdot4(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    float*              __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    if (row >= rows) return;

    size_t row_off = (size_t)row * (size_t)k_blocks;
    const uint4* rq = w_qs + row_off;
    const unsigned int* rh = w_qh + row_off;
    const half2* rd = w_dm + row_off;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        unsigned int qh = rh[b];
        float2 wf = __half22float2(rd[b]);
        float2 xf = __half22float2(x_ds[b]);
        const int* xp = x_qs + (b << 3);
        int dot = q5_sdot4_regs(wq, qh, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7]);
        acc += wf.x * xf.x * (float)dot + wf.y * xf.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

extern "C" __global__ __launch_bounds__(320, 3)
void q5_soa_gemv_5row(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    float*              __restrict__ y,
    int rows,
    int k_blocks
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = blockIdx.x * 5 + wave_id;
    if (row >= rows) return;

    size_t row_off = (size_t)row * (size_t)k_blocks;
    const uint4* rq = w_qs + row_off;
    const unsigned int* rh = w_qh + row_off;
    const half2* rd = w_dm + row_off;
    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = rq[b];
        unsigned int qh = rh[b];
        float2 wf = __half22float2(rd[b]);
        float2 xf = __half22float2(x_ds[b]);
        const int* xp = x_qs + (b << 3);
        int dot = q5_sdot4_regs(wq, qh, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7]);
        acc += wf.x * xf.x * (float)dot + wf.y * xf.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) y[row] = sum;
}

extern "C" __global__ __launch_bounds__(512, 2)
void hc_fused_silu_up_mix_q5(
    const uint4*        __restrict__ w_up_qs,
    const unsigned int* __restrict__ w_up_qh,
    const half2*        __restrict__ w_up_dm,
    const float*        __restrict__ raw_260,
    float*              __restrict__ out_inject,
    const float*        __restrict__ xn,
    float*              __restrict__ out_f32,
    int*                __restrict__ out_qs,
    half2*              __restrict__ out_ds
) {
    __shared__ int   s_x_qs[64];
    __shared__ half2 s_x_ds[8];
    __shared__ float s_terms[256];

    int tid = threadIdx.x;
    if (tid < 256) {
        if (blockIdx.x == 0 && tid < 4 && out_inject != nullptr) {
            out_inject[tid] = 0.25f * raw_260[256 + tid];
        }
        float v_raw = fast_silu(0.25f * raw_260[tid]);
        int blk_id = tid >> 5;
        quantize_q8_32lanes(v_raw, tid & 31, s_x_qs + blk_id * 8, s_x_ds + blk_id);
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

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int local_row = (it << 6) + (wave_id << 3) + row_sub;
        int row = (blockIdx.x << 8) + local_row;
        size_t off = (size_t)row * 8 + ksub;
        uint4 wq = w_up_qs[off];
        unsigned int qh = w_up_qh[off];
        float2 wf = __half22float2(w_up_dm[off]);
        int dot = q5_sdot4_regs(wq, qh, x0, x1, x2, x3, x4, x5, x6, x7);
        float acc = wf.x * xf.x * (float)dot + wf.y * xf.y;
        float sum = row8_sum_dpp(acc);
        if (ksub == 7) {
            int i_local = local_row >> 2;
            int c = local_row & 3;
            s_terms[local_row] = xn[c * 2048 + i_base + i_local] * fast_sigmoid(sum);
        }
    }
    __syncthreads();

    if (tid < 64) {
        float m = 0.25f * (s_terms[tid * 4 + 0] + s_terms[tid * 4 + 1] + s_terms[tid * 4 + 2] + s_terms[tid * 4 + 3]);
        out_f32[i_base + tid] = m;
        int gb = blockIdx.x * 2 + (tid >> 5);
        quantize_q8_32lanes(m, tid & 31, out_qs + gb * 8, out_ds + gb);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void q5_soa_gemv_sdot4_hc_lds(
    const uint4*        __restrict__ w_qs,
    const unsigned int* __restrict__ w_qh,
    const half2*        __restrict__ w_dm,
    const int*          __restrict__ x_qs,
    const half2*        __restrict__ x_ds,
    const float*        __restrict__ inject,
    float*              __restrict__ res_hc,
    int rows,
    int k_blocks
) {
    __shared__ int   s_xqs[128 * 8];
    __shared__ half2 s_xds[128];
    __shared__ float s_out[16];
    __shared__ float s_inj[4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    ((int4*)s_xqs)[tid] = ((const int4*)x_qs)[tid];
    if (tid < 128) s_xds[tid] = x_ds[tid];
    if (tid < 4)   s_inj[tid] = 2.0f * fast_sigmoid(inject[tid]);
    __syncthreads();

    int base_row = blockIdx.x << 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + wave_id * 4 + r;
        size_t row_off = (size_t)row * (size_t)k_blocks;
        const uint4* rq = w_qs + row_off;
        const unsigned int* rh = w_qh + row_off;
        const half2* rd = w_dm + row_off;
        int b0 = (lane_id + ((row & 15) << 2)) & 63;
        int b1 = b0 + 64;

        const int* xp0 = s_xqs + (b0 << 3);
        float2 wf0 = __half22float2(rd[b0]);
        float2 xf0 = __half22float2(s_xds[b0]);
        int dot0 = q5_sdot4_regs(rq[b0], rh[b0], xp0[0], xp0[1], xp0[2], xp0[3], xp0[4], xp0[5], xp0[6], xp0[7]);
        float acc = wf0.x * xf0.x * (float)dot0 + wf0.y * xf0.y;

        const int* xp1 = s_xqs + (b1 << 3);
        float2 wf1 = __half22float2(rd[b1]);
        float2 xf1 = __half22float2(s_xds[b1]);
        int dot1 = q5_sdot4_regs(rq[b1], rh[b1], xp1[0], xp1[1], xp1[2], xp1[3], xp1[4], xp1[5], xp1[6], xp1[7]);
        acc += wf1.x * xf1.x * (float)dot1 + wf1.y * xf1.y;

        float sum = wave64_sum_dpp(acc);
        if (lane_id == 0) s_out[wave_id * 4 + r] = sum;
    }
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        res_hc[c * 2048 + base_row + r] += s_out[r] * s_inj[c];
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_q5_all(
    const uint4*        __restrict__ wg_qs, const unsigned int* __restrict__ wg_qh, const half2* __restrict__ wg_dm,
    const uint4*        __restrict__ wu_qs, const unsigned int* __restrict__ wu_qh, const half2* __restrict__ wu_dm,
    const uint4*        __restrict__ wgsh_qs, const unsigned int* __restrict__ wgsh_qh, const half2* __restrict__ wgsh_dm,
    const uint4*        __restrict__ wush_qs, const unsigned int* __restrict__ wush_qh, const half2* __restrict__ wush_dm,
    const int*          __restrict__ x_qs,  const half2* __restrict__ x_ds,
    const int*          __restrict__ exp_ids,
    int*                __restrict__ out_mid_qs,
    half2*              __restrict__ out_mid_ds
) {
    __shared__ float s_mid[32];
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int slot = blockIdx.y;
    int base_row = blockIdx.x << 5;

    int b = lane_id;
    float2 xf = __half22float2(x_ds[b]);
    const int* xp = x_qs + (b << 3);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

    size_t base_off = (slot < 8)
        ? ((size_t)exp_ids[slot] * 512 + base_row) * 64 + b
        : (size_t)base_row * 64 + b;
    const uint4* bg_qs        = (slot < 8) ? (wg_qs + base_off) : (wgsh_qs + base_off);
    const unsigned int* bg_qh = (slot < 8) ? (wg_qh + base_off) : (wgsh_qh + base_off);
    const half2* bg_dm        = (slot < 8) ? (wg_dm + base_off) : (wgsh_dm + base_off);
    const uint4* bu_qs        = (slot < 8) ? (wu_qs + base_off) : (wush_qs + base_off);
    const unsigned int* bu_qh = (slot < 8) ? (wu_qh + base_off) : (wush_qh + base_off);
    const half2* bu_dm        = (slot < 8) ? (wu_dm + base_off) : (wush_dm + base_off);

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r_loc = (it << 2) + wave_id;
        size_t roff = (size_t)r_loc * 64;
        float2 gf = __half22float2(bg_dm[roff]);
        float2 uf = __half22float2(bu_dm[roff]);
        int dg = q5_sdot4_regs(bg_qs[roff], bg_qh[roff], x0, x1, x2, x3, x4, x5, x6, x7);
        int du = q5_sdot4_regs(bu_qs[roff], bu_qh[roff], x0, x1, x2, x3, x4, x5, x6, x7);

        float sg = gf.x * xf.x * (float)dg + gf.y * xf.y;
        float su = uf.x * xf.x * (float)du + uf.y * xf.y;
        float g_sum = wave64_sum_dpp(sg);
        float u_sum = wave64_sum_dpp(su);
        if (lane_id == 0) s_mid[r_loc] = fast_silu(g_sum) * u_sum;
    }
    __syncthreads();

    if (tid < 32) {
        int gb = slot * 16 + blockIdx.x;
        quantize_q8_32lanes(s_mid[tid], tid, out_mid_qs + gb * 8, out_mid_ds + gb);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc_q5(
    const uint4*        __restrict__ wd_qs, const unsigned int* __restrict__ wd_qh, const half2* __restrict__ wd_dm,
    const uint4*        __restrict__ wdsh_qs, const unsigned int* __restrict__ wdsh_qh, const half2* __restrict__ wdsh_dm,
    const int*          __restrict__ mid_qs,
    const half2*        __restrict__ mid_ds,
    const int*          __restrict__ exp_ids,
    const float*        __restrict__ exp_weights,
    const float*        __restrict__ inject,
    float*              __restrict__ res_hc
) {
    __shared__ float s_out[16];
    __shared__ float s_inj[4];

    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;
    int sub_row = lane_id >> 4;
    int b       = lane_id & 15;
    int base_row = blockIdx.x << 4;
    int row     = base_row + (wave_id << 2) + sub_row;

    if (tid < 4) s_inj[tid] = 2.0f * fast_sigmoid(inject[tid]);

    float total_acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int eid = exp_ids[k];
        float w = exp_weights[k];
        size_t off = ((size_t)eid * 2048 + row) * 16 + b;
        float2 df = __half22float2(wd_dm[off]);
        int mb = k * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = q5_sdot4_regs(wd_qs[off], wd_qh[off], mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], mp[6], mp[7]);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }

    {
        float w = exp_weights[8];
        size_t off = (size_t)row * 16 + b;
        float2 df = __half22float2(wdsh_dm[off]);
        int mb = 8 * 16 + b;
        float2 xf = __half22float2(mid_ds[mb]);
        const int* mp = mid_qs + (mb << 3);
        int dot = q5_sdot4_regs(wdsh_qs[off], wdsh_qh[off], mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], mp[6], mp[7]);
        total_acc += w * (df.x * xf.x * (float)dot + df.y * xf.y);
    }

    float row_sum = row16_sum_dpp(total_acc);
    if (b == 15) s_out[(wave_id << 2) + sub_row] = row_sum;
    __syncthreads();

    if (tid < 64) {
        int c = tid >> 4;
        int r = tid & 15;
        res_hc[c * 2048 + base_row + r] += s_out[r] * s_inj[c];
    }
}

