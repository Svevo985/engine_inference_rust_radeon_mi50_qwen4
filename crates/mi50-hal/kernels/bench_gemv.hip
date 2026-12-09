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

extern "C" __global__ void test_dpp_sum(float* out_ones, float* out_iota) {
    int tid = threadIdx.x;
    if (tid < 64) {
        out_ones[tid] = wave64_sum_dpp(1.0f);
        out_iota[tid] = wave64_sum_dpp((float)tid);
    }
}

// Q8_1 activation block (32 elements):
//   ds: half2 (d_x, sum_x) = 4 bytes
//   qs: int32_t[8]         = 32 bytes (32 x int8)
//
// Q4_MI50 weight layout (SoA, Wave64-coalesced):
//   For each row r in [0, rows) and K_blocks = K / 32 (multiple of 64):
//   w_qs[r * K_blocks + b] = uint4 (16 bytes = 32 x uint4 nibbles)
//   w_dm[r * K_blocks + b] = half2 (d_w, m_w)
//   Since 1 Wave64 processes 1 row, threads 0..63 read b = 0..63 contiguously (1024 bytes coalesced!).
extern "C" __global__ __launch_bounds__(256, 4)
void q4_mi50_gemv(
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

    const uint4* row_qs = w_qs + (size_t)row * (size_t)k_blocks;
    const half2* row_dm = w_dm + (size_t)row * (size_t)k_blocks;

    float acc = 0.0f;

    for (int b = lane_id; b < k_blocks; b += 64) {
        uint4 wq = row_qs[b];
        half2 dm = row_dm[b];
        half2 xd = x_ds[b];

        const int* xp = x_qs + (b << 3);
        int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        int dot = 0;
        dot = __builtin_amdgcn_sdot4(wq.x & 0x0F0F0F0Fu,        x0, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.x >> 4) & 0x0F0F0F0Fu, x4, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.y & 0x0F0F0F0Fu,        x1, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.y >> 4) & 0x0F0F0F0Fu, x5, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.z & 0x0F0F0F0Fu,        x2, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.z >> 4) & 0x0F0F0F0Fu, x6, dot, false);
        dot = __builtin_amdgcn_sdot4(wq.w & 0x0F0F0F0Fu,        x3, dot, false);
        dot = __builtin_amdgcn_sdot4((wq.w >> 4) & 0x0F0F0F0Fu, x7, dot, false);

        float2 w_f = __half22float2(dm);
        float2 x_f = __half22float2(xd);
        acc += w_f.x * x_f.x * (float)dot + w_f.y * x_f.y;
    }

    float sum = wave64_sum_dpp(acc);
    if (lane_id == 0) {
        y[row] = sum;
    }
}
