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

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

// 1a. HC Grouped RMSNorm + Quantize xn[8192] in Q8_1
extern "C" __global__ __launch_bounds__(256, 4)
void hc_rms_norm_q8(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float*       __restrict__ out_xn,
    int*         __restrict__ xn_q8_qs,
    half2*       __restrict__ xn_q8_ds
) {
    __shared__ float s_red[4];
    __shared__ float s_xn[2048];
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float* xc = res_hc + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* xnc = out_xn + c * 2048;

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
        int gb = c * 64 + b;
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
            xn_q8_qs[gb * 8 + j] = w;
        }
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

// 1b-bis. P06: Q8_SoA GEMV multi-row per Wave64 — per k_blocks < 64 (es. up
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
    if (ksub == 0) y[row] = sum;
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

// P02: grid(8,1,1) block(256) — 1 workgroup per chunk di 256 elementi (8 WG su 60 CU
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

// 2. MoE Router Top-8 + Shared Gate — Multi-Wave LDS (P01: 15.5 ms -> ~0.3 ms)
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

    if (tid == 0) {
        out_exp_weights[8] = fast_sigmoid(s_red[0] + s_red[1] + s_red[2] + s_red[3]);

        float max_l = s_logits[0];
        for (int i = 1; i < 256; ++i) max_l = fmaxf(max_l, s_logits[i]);
        float sum_exp = 0.0f;
        for (int i = 0; i < 256; ++i) { s_logits[i] = __expf(s_logits[i] - max_l); sum_exp += s_logits[i]; }
        float inv_sum = 1.0f / sum_exp;
        for (int i = 0; i < 256; ++i) s_logits[i] *= inv_sum;

        float top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0; float best_v = -1.0f;
            for (int i = 0; i < 256; ++i) {
                if (s_logits[i] > best_v) { best_v = s_logits[i]; best_i = i; }
            }
            out_exp_ids[k] = best_i;
            out_exp_weights[k] = best_v;
            top_sum += best_v;
            s_logits[best_i] = -1.0f;
        }
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[k] *= inv_top;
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

// P02: grid(8,1,1) block(256) — 1 workgroup per chunk di 256 elementi (era 1 WG sola).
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
        int other = __shfl_xor(off, widx);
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
// P07 — PREFILL BATCHATO: kernel GEMM/elementwise su B token alla volta.
// Layout attivazioni batch: X qs [B * kb * 8] int, X ds [B * kb] half2.
// ============================================================================

// Q8SoA GEMM: W[rows,K] x X[B,K]^T -> Y[B,rows]. WG = 4 righe x 32 token.
// Launch: grid(ceil(rows/4), ceil(B/32)), block(256). Lane l: token b_sub=l>>1,
// parita' di blocco l&1; riduzione di coppia via DPP row_shr:1.
extern "C" __global__ __launch_bounds__(256, 4)
void q8_soa_gemm_batch(
    const int*   __restrict__ w_qs,
    const half*  __restrict__ w_d,
    const int*   __restrict__ x_qs,
    const half2* __restrict__ x_ds,
    float*       __restrict__ y,
    int rows, int B, int kb
) {
    int wave_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    int row     = (blockIdx.x << 2) + wave_id;
    int b_sub   = lane >> 1;
    int par     = lane & 1;
    int b       = (blockIdx.y << 5) + b_sub;
    if (row >= rows || b >= B) return;

    const int*   rq = w_qs + (size_t)row * (size_t)kb * 8;
    const half*  rd = w_d  + (size_t)row * (size_t)kb;
    const int*   xq = x_qs + (size_t)b * (size_t)kb * 8;
    const half2* xd = x_ds + (size_t)b * (size_t)kb;

    float acc = 0.0f;
    for (int c = par; c < kb; c += 2) {
        const int* wbp = rq + (c << 3);
        const int* xbp = xq + (c << 3);
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sdot4(wbp[j], xbp[j], dot, false);
        acc += __half2float(rd[c]) * __half2float(xd[c].x) * (float)dot;
    }
    // somma le 2 meta' di blocco (par 0 + par 1) della stessa token
    float t;
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        : "+v"(acc), "=&v"(t)
    );
    if (par == 0) y[(size_t)b * rows + row] = acc;
}

// Q4SoA GEMM: stessi indici di q8_soa_gemm_batch, pesi uint4+half2 per blocco.
extern "C" __global__ __launch_bounds__(256, 4)
void q4_soa_gemm_batch(
    const uint4*  __restrict__ w_qs,
    const half2*  __restrict__ w_dm,
    const int*    __restrict__ x_qs,
    const half2*  __restrict__ x_ds,
    float*        __restrict__ y,
    int rows, int B, int kb
) {
    int wave_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    int row     = (blockIdx.x << 2) + wave_id;
    int b_sub   = lane >> 1;
    int par     = lane & 1;
    int b       = (blockIdx.y << 5) + b_sub;
    if (row >= rows || b >= B) return;

    const uint4* rq = w_qs + (size_t)row * (size_t)kb;
    const half2* rd = w_dm + (size_t)row * (size_t)kb;
    const int*   xq = x_qs + (size_t)b * (size_t)kb * 8;
    const half2* xd = x_ds + (size_t)b * (size_t)kb;

    float acc = 0.0f;
    for (int c = par; c < kb; c += 2) {
        uint4 wq = rq[c];
        float2 wf = __half22float2(rd[c]);
        float2 xf = __half22float2(xd[c]);
        const int* xp = xq + (c << 3);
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
    float t;
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        : "+v"(acc), "=&v"(t)
    );
    if (par == 0) y[(size_t)b * rows + row] = acc;
}

// RMSNorm grouped + quant Q8 su [B, 8192]. Launch: grid(B*4), block(256).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_rms_norm_q8_batch(
    const float* __restrict__ res_b,     // [B * 8192]
    const float* __restrict__ w_norm,    // [8192]
    float*       __restrict__ out_xn,    // [B * 8192]
    int*         __restrict__ xn_q8_qs,  // [B * 256 * 8]
    half2*       __restrict__ xn_q8_ds   // [B * 256]
) {
    __shared__ float s_red[4];
    __shared__ float s_xn[2048];
    int token = blockIdx.x >> 2;
    int c     = blockIdx.x & 3;
    int tid   = threadIdx.x;
    int wave_id = tid >> 6;
    int lane_id = tid & 63;

    const float* xc = res_b + (size_t)token * 8192 + c * 2048;
    const float* wc = w_norm + c * 2048;
    float* xnc = out_xn + (size_t)token * 8192 + c * 2048;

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
        int gb = token * 256 + c * 64 + b;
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
            xn_q8_qs[gb * 8 + j] = w;
        }
        xn_q8_ds[gb] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// SiLU su raw[B,260] + inject[B,4]. Launch: grid(B), block(256).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_scale_silu_batch(float* __restrict__ raw_b, float* __restrict__ out_inject) {
    int b   = blockIdx.x;
    int tid = threadIdx.x;
    float* row = raw_b + (size_t)b * 260;
    row[tid] = fast_silu(0.25f * row[tid]);
    if (tid < 4) out_inject[(size_t)b * 4 + tid] = 0.25f * row[256 + tid];
}

// Gate mix + quant su [B, 2048]. Launch: grid(B*8), block(256).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_gate_mix_quant_batch(
    const float* __restrict__ xn_b,      // [B * 8192]
    const float* __restrict__ gate_b,    // [B * 8192]
    float*       __restrict__ out_f32,   // [B * 2048]
    int*         __restrict__ out_qs,    // [B * 64 * 8]
    half2*       __restrict__ out_ds     // [B * 64]
) {
    __shared__ float s_blk[256];
    int token = blockIdx.x >> 3;
    int chunk = blockIdx.x & 7;
    int tid   = threadIdx.x;
    int i = chunk * 256 + tid;

    const float* xnp = xn_b + (size_t)token * 8192;
    const float* gp  = gate_b + (size_t)token * 8192;
    float m = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = c * 2048 + i;
        m += xnp[idx] * fast_sigmoid(gp[idx]);
    }
    m *= 0.25f;
    out_f32[(size_t)token * 2048 + i] = m;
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
            out_qs[((size_t)token * 8 + chunk) * 8 + b] = w;
        }
        out_ds[(size_t)token * 64 + chunk * 8 + b] = __halves2half2(__float2half(d), __float2half(sum_x));
    }
}

// res_hc[B,8192] += block_out[B,2048] * 2*sigmoid(inject[B,4]). grid(B*8), block(256).
extern "C" __global__ __launch_bounds__(256, 4)
void hc_combine_batch(
    float*       __restrict__ res_b,
    const float* __restrict__ block_out,  // [B * 2048]
    const float* __restrict__ inject      // [B * 4]
) {
    int token = blockIdx.x >> 3;
    int i = (blockIdx.x & 7) * 256 + threadIdx.x;
    float bo = block_out[(size_t)token * 2048 + i];
    const float* inj = inject + (size_t)token * 4;
    float* rp = res_b + (size_t)token * 8192;
    #pragma unroll
    for (int c = 0; c < 4; ++c) rp[c * 2048 + i] += bo * (2.0f * fast_sigmoid(inj[c]));
}

// P07: router F32 GEMM weight-stationary. W[256,2048] f32 x X[B,2048]^T ->
// logits[B,256]. grid(64), block(256): 1 wave per expert; ogni lane cachezza in
// registro i suoi 8 chunk float4 di K (32 float) e scorre TUTTI i token B con
// una riduzione wave64 per token. Pesi letti una volta sola (2 MB per call).
extern "C" __global__ __launch_bounds__(256, 4)
void f32_router_gemv_batch(
    const float* __restrict__ w_gate_inp,   // [256 * 2048]
    const float* __restrict__ cur_b,        // [B * 2048]
    float*       __restrict__ logits_b,     // [B * 256]
    int B
) {
    int wave_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    int expert  = (blockIdx.x << 2) + wave_id;

    const float4* wr = (const float4*)(w_gate_inp + (size_t)expert * 2048);
    float4 w4[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w4[j] = wr[lane + (j << 6)];

    for (int t = 0; t < B; ++t) {
        const float4* xr = (const float4*)(cur_b + (size_t)t * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 xv = xr[lane + (j << 6)];
            acc += w4[j].x * xv.x + w4[j].y * xv.y + w4[j].z * xv.z + w4[j].w * xv.w;
        }
        float sum = wave64_sum_dpp(acc);
        if (lane == 0) logits_b[(size_t)t * 256 + expert] = sum;
    }
}

// Softmax + top-8 + shared gate da logits[B,256]. grid(ceil(B/4)), block(256):
// 1 wave per token. shared gate: dot su 2048 con riduzione wave64.
extern "C" __global__ __launch_bounds__(256, 4)
void router_top8_from_logits(
    const float* __restrict__ logits_b,     // [B * 256]
    const float* __restrict__ w_gate_inp_sh,// [2048]
    const float* __restrict__ cur_b,        // [B * 2048]
    int*         __restrict__ out_exp_ids,  // [B * 8]
    float*       __restrict__ out_exp_weights // [B * 9]
) {
    __shared__ float s_logits[4][256];
    int wave_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    int token   = (blockIdx.x << 2) + wave_id;

    // shared-expert gate: dot parallelo sui 64 lane
    {
        const float4* wr = (const float4*)w_gate_inp_sh;
        const float4* xr = (const float4*)(cur_b + (size_t)token * 2048);
        float sh_acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 wv = wr[lane + (j << 6)];
            float4 xv = xr[lane + (j << 6)];
            sh_acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        sh_acc = wave64_sum_dpp(sh_acc);
        if (lane == 0) out_exp_weights[(size_t)token * 9 + 8] = fast_sigmoid(sh_acc);
    }

    float* sl = s_logits[wave_id];
    if (lane < 256) {} // no-op per chiarezza
    for (int i = lane; i < 256; i += 64) sl[i] = logits_b[(size_t)token * 256 + i];
    __syncthreads();

    if (lane == 0) {
        float max_l = sl[0];
        for (int i = 1; i < 256; ++i) max_l = fmaxf(max_l, sl[i]);
        float sum_exp = 0.0f;
        for (int i = 0; i < 256; ++i) { sl[i] = __expf(sl[i] - max_l); sum_exp += sl[i]; }
        float inv_sum = 1.0f / sum_exp;
        for (int i = 0; i < 256; ++i) sl[i] *= inv_sum;
        float top_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0; float best_v = -1.0f;
            for (int i = 0; i < 256; ++i) {
                if (sl[i] > best_v) { best_v = sl[i]; best_i = i; }
            }
            out_exp_ids[(size_t)token * 8 + k] = best_i;
            out_exp_weights[(size_t)token * 9 + k] = best_v;
            top_sum += best_v;
            sl[best_i] = -1.0f;
        }
        float inv_top = 1.0f / top_sum;
        for (int k = 0; k < 8; ++k) out_exp_weights[(size_t)token * 9 + k] *= inv_top;
    }
    __syncthreads();
}

// MoE Gate+Up+SwiGLU batchato: grid(128, 9, ceil(B/16)), block(256).
// 64 lane = 16 token x 4 k-quarter (lane l -> token b0+(l>>2), quarter l&3);
// riduzione DPP row_shr 1,2 sui 4 quarter contigui. slot<8: expert da exp_ids;
// slot==8: shared expert. out_mid[B, 9*512] f32 = silu(gate)*up.
extern "C" __global__ __launch_bounds__(256, 4)
void moe_gate_up_swiglu_batch(
    const uint4* __restrict__ wg_qs, const half2* __restrict__ wg_dm,
    const uint4* __restrict__ wu_qs, const half2* __restrict__ wu_dm,
    const int*   __restrict__ wgsh_qs, const half* __restrict__ wgsh_d,
    const int*   __restrict__ wush_qs, const half* __restrict__ wush_d,
    const int*   __restrict__ x_qs,  const half2* __restrict__ x_ds, // [B*64*8], [B*64]
    const int*   __restrict__ exp_ids,      // [B * 8]
    float*       __restrict__ out_mid_b,    // [B * 9 * 512]
    int B
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int row = (blockIdx.x << 2) + wave_id;
    int slot = blockIdx.y;
    if (row >= 512) return;

    int b_sub = lane_id >> 2;
    int quarter = lane_id & 3;
    int b_tok = (blockIdx.z << 4) + b_sub;
    if (b_tok >= B) return;

    const int* xq = x_qs + (size_t)b_tok * 64 * 8;
    const half2* xd = x_ds + (size_t)b_tok * 64;

    float sg = 0.0f, su = 0.0f;
    if (slot < 8) {
        int eid = exp_ids[(size_t)b_tok * 8 + slot];
        size_t off = ((size_t)eid * 512 + row) * 64;
        for (int blk = quarter; blk < 64; blk += 4) {
            uint4 wqg = wg_qs[off + blk]; float2 gf = __half22float2(wg_dm[off + blk]);
            uint4 wqu = wu_qs[off + blk]; float2 uf = __half22float2(wu_dm[off + blk]);
            const int* xp = xq + (blk << 3);
            float2 xf = __half22float2(xd[blk]);
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(wqg.x & 0x0F0F0F0Fu, xp[0], dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.x >> 4) & 0x0F0F0F0Fu, xp[4], dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.y & 0x0F0F0F0Fu, xp[1], dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.y >> 4) & 0x0F0F0F0Fu, xp[5], dg, false);
            dg = __builtin_amdgcn_sdot4(wqg.z & 0x0F0F0F0Fu, xp[2], dg, false);
            dg = __builtin_amdgcn_sdot4((wqg.z >> 4) & 0x0F0F0F0Fu, xp[6], dg, false);
            dg = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu, xp[3], dg, false);
            dg = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, xp[7], dg, false);
            du = __builtin_amdgcn_sdot4(wqu.x & 0x0F0F0F0Fu, xp[0], du, false);
            du = __builtin_amdgcn_sdot4((wqu.x >> 4) & 0x0F0F0F0Fu, xp[4], du, false);
            du = __builtin_amdgcn_sdot4(wqu.y & 0x0F0F0F0Fu, xp[1], du, false);
            du = __builtin_amdgcn_sdot4((wqu.y >> 4) & 0x0F0F0F0Fu, xp[5], du, false);
            du = __builtin_amdgcn_sdot4(wqu.z & 0x0F0F0F0Fu, xp[2], du, false);
            du = __builtin_amdgcn_sdot4((wqu.z >> 4) & 0x0F0F0F0Fu, xp[6], du, false);
            du = __builtin_amdgcn_sdot4(wqu.w & 0x0F0F0F0Fu, xp[3], du, false);
            du = __builtin_amdgcn_sdot4((wqu.w >> 4) & 0x0F0F0F0Fu, xp[7], du, false);
            sg += gf.x * xf.x * (float)dg + gf.y * xf.y;
            su += uf.x * xf.x * (float)du + uf.y * xf.y;
        }
    } else {
        size_t off_b = (size_t)row * 64;
        for (int blk = quarter; blk < 64; blk += 4) {
            const int* wgp = wgsh_qs + ((off_b + blk) << 3);
            const int* wup = wush_qs + ((off_b + blk) << 3);
            const int* xp = xq + (blk << 3);
            float2 xf = __half22float2(xd[blk]);
            int dg = 0, du = 0;
            dg = __builtin_amdgcn_sdot4(wgp[0], xp[0], dg, false); dg = __builtin_amdgcn_sdot4(wgp[1], xp[1], dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[2], xp[2], dg, false); dg = __builtin_amdgcn_sdot4(wgp[3], xp[3], dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[4], xp[4], dg, false); dg = __builtin_amdgcn_sdot4(wgp[5], xp[5], dg, false);
            dg = __builtin_amdgcn_sdot4(wgp[6], xp[6], dg, false); dg = __builtin_amdgcn_sdot4(wgp[7], xp[7], dg, false);
            du = __builtin_amdgcn_sdot4(wup[0], xp[0], du, false); du = __builtin_amdgcn_sdot4(wup[1], xp[1], du, false);
            du = __builtin_amdgcn_sdot4(wup[2], xp[2], du, false); du = __builtin_amdgcn_sdot4(wup[3], xp[3], du, false);
            du = __builtin_amdgcn_sdot4(wup[4], xp[4], du, false); du = __builtin_amdgcn_sdot4(wup[5], xp[5], du, false);
            du = __builtin_amdgcn_sdot4(wup[6], xp[6], du, false); du = __builtin_amdgcn_sdot4(wup[7], xp[7], du, false);
            sg += __half2float(wgsh_d[off_b + blk]) * xf.x * (float)dg;
            su += __half2float(wush_d[off_b + blk]) * xf.x * (float)du;
        }
    }

    float t;
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        : "+v"(sg), "=&v"(t)
    );
    asm volatile(
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        "s_nop 1\n\t"
        "v_mov_b32_dpp %1, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_add_f32_e32 %0, %0, %1\n\t"
        : "+v"(su), "=&v"(t)
    );
    if ((lane_id & 3) == 0) {
        out_mid_b[((size_t)b_tok * 9 + slot) * 512 + row] = fast_silu(sg) * su;
    }
}

// MoE Down batchato + residuo HC: grid(128, ceil(B/16)), block(256).
// Speculare su moe_down_sdot4_hc single-token: lane -> sub_row=lane>>4 (0..3),
// b=lane&15 (blocco K da 32 di K=512); row = bx*16 + wave*4 + sub_row.
// Loop sui 16 token del tile: per ogni token le 16 lane della stessa row riducono
// via row16_sum_dpp e la lane b==15 somma il residuo HC in res_b.
// mid quantizzato Q8: mid_qs[B*9*16*8] int, mid_ds[B*9*16] half2.
extern "C" __global__ __launch_bounds__(256, 4)
void moe_down_sdot4_hc_batch(
    const uint4* __restrict__ wd_qs, const half2* __restrict__ wd_dm,
    const int*   __restrict__ wdsh_qs, const half* __restrict__ wdsh_d,
    const int*   __restrict__ mid_qs,  // [B * 9 * 16 * 8]
    const half2* __restrict__ mid_ds,  // [B * 9 * 16]
    const int*   __restrict__ exp_ids,     // [B * 8]
    const float* __restrict__ exp_weights, // [B * 9]
    const float* __restrict__ inject,      // [B * 4]
    float*       __restrict__ res_b,       // [B * 8192]
    int B
) {
    int wave_id = threadIdx.x >> 6;
    int lane_id = threadIdx.x & 63;
    int sub_row = lane_id >> 4;     // 0..3
    int b       = lane_id & 15;     // blocco K 0..15
    int row     = (blockIdx.x << 4) + (wave_id << 2) + sub_row;
    if (row >= 2048) return;

    int t0 = blockIdx.y << 4;
    int tmax = t0 + 16; if (tmax > B) tmax = B;

    for (int t = t0; t < tmax; ++t) {
        float total_acc = 0.0f;
        const int*   mqs_base = mid_qs + (size_t)t * 9 * 16 * 8;
        const half2* mds_base = mid_ds + (size_t)t * 9 * 16;

        for (int k = 0; k < 8; ++k) {
            int eid = exp_ids[(size_t)t * 8 + k];
            float w = exp_weights[(size_t)t * 9 + k];
            size_t off = ((size_t)eid * 2048 + row) * 16 + b;
            uint4 wq = wd_qs[off];
            float2 df = __half22float2(wd_dm[off]);
            int mb = k * 16 + b;
            float2 xf = __half22float2(mds_base[mb]);
            const int* mp = mqs_base + (mb << 3);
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
        {
            float w = exp_weights[(size_t)t * 9 + 8];
            size_t off_b = (size_t)row * 16 + b;
            const int* wdp = wdsh_qs + (off_b << 3);
            int mb = 8 * 16 + b;
            float xf = __half2float(mds_base[mb].x);
            const int* mp = mqs_base + (mb << 3);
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
            const float* inj = inject + (size_t)t * 4;
            float* rp = res_b + (size_t)t * 8192;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                rp[c * 2048 + row] += row_sum * (2.0f * fast_sigmoid(inj[c]));
            }
        }
    }
}

// P07: argmax per riga su logits[B, 248320] -> out_ids[B]. grid(B), block(1024).
// Come gpu_argmax_logits ma per token: ogni WG riduce una riga.
extern "C" __global__ __launch_bounds__(1024, 1)
void gpu_argmax_rows(
    const float* __restrict__ logits_b,  // [B * 248320]
    int*         __restrict__ out_ids,   // [B]
    int          n_cols
) {
    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    int wave_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    const float* row = logits_b + (size_t)blockIdx.x * n_cols;

    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = threadIdx.x; i < n_cols; i += 1024) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // riduzione wave64 sul valore, poi min sull'indice tra i holder del max
    float wmax;
    {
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
            : "+v"(best_v), "=&v"(t)
        );
        wmax = best_v;
    }
    int widx = 0x7FFFFFFF;
    if (best_v == wmax) widx = best_i;
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        int other = __shfl_xor(widx, off);
        if (other < widx) widx = other;
    }
    if (lane == 0) { s_val[wave_id] = wmax; s_idx[wave_id] = widx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0]; int bi = s_idx[0];
        for (int w = 1; w < 16; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        out_ids[blockIdx.x] = bi;
    }
}
