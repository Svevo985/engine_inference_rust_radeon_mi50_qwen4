#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ __forceinline__ float wave64_sum_dpp_vit(float v) {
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

__device__ __forceinline__ float gelu_exact_vit(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// Two-pass LayerNorm: grid(N, 1, 1), block(256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void vit_layernorm(
    const float* __restrict__ x,    // [N, D]
    const float* __restrict__ w,    // [D]
    const float* __restrict__ b,    // [D]
    float*       __restrict__ out,  // [N, D]
    float                     eps,
    int                       D
) {
    __shared__ float s_red[4];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    const float* xr = x + (size_t)row * D;
    float* yr = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += xr[i];
    float wsum = wave64_sum_dpp_vit(sum);
    if (lane == 0) s_red[wave_id] = wsum;
    __syncthreads();
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)D;
    __syncthreads();

    float vsum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float wvsum = wave64_sum_dpp_vit(vsum);
    if (lane == 0) s_red[wave_id] = wvsum;
    __syncthreads();
    float rstd = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)D + eps);

    for (int i = tid; i < D; i += 256) {
        float norm = (xr[i] - mean) * rstd;
        yr[i] = norm * w[i] + b[i];
    }
}

__device__ __forceinline__ half2 load_f16_pair_safe(const half* ptr, int k_base, int k_max) {
    if (k_base + 1 < k_max) {
        return *(const half2*)ptr;
    }
    half lo = (k_base < k_max) ? ptr[0] : __float2half(0.0f);
    return __halves2half2(lo, __float2half(0.0f));
}

__device__ __forceinline__ float2 load_f32_pair_safe(const float* ptr, int k_base, int k_max) {
    if (k_base + 1 < k_max) {
        return *(const float2*)ptr;
    }
    float lo = (k_base < k_max) ? ptr[0] : 0.0f;
    return make_float2(lo, 0.0f);
}

// Tiled 32 rows x 64 tokens F16-weight x F32-act GEMM + optional bias, residual, GELU
// Grid: (ceil(rows/32), ceil(B/64), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4)
void vit_f16_gemm_bias_act(
    const half*  __restrict__ w_f16,     // [rows, k]
    const float* __restrict__ bias_f32,  // [rows] or nullptr
    const float* __restrict__ x,         // [B, k]
    const float* __restrict__ res,       // [B, rows] or nullptr
    float*       __restrict__ y,         // [B, rows]
    int B,
    int rows,
    int k,
    int apply_gelu
) {
    __shared__ half2 s_w[32][16];
    __shared__ float s_xx[16][64];
    __shared__ float s_xy[16][64];

    int tid = threadIdx.x;
    int row_base = blockIdx.x * 32;
    int tok_base = blockIdx.y * 64;
    int total_steps = (k + 31) >> 5;

    int lr_load = tid >> 3;
    int lk_load = tid & 7;
    int grow_load = row_base + lr_load;
    int gtok0_load = tok_base + lr_load;
    int gtok1_load = gtok0_load + 32;

    int r_sub = tid >> 5;
    int m_sub = tid & 31;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const half2 zero_h2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));

    for (int st = 0; st < total_steps; ++st) {
        int k_elem = (st << 5) + lk_load * 4;
        if (grow_load < rows && k_elem < k) {
            const half* wp = w_f16 + (size_t)grow_load * k + k_elem;
            s_w[lr_load][lk_load * 2 + 0] = load_f16_pair_safe(wp, k_elem, k);
            s_w[lr_load][lk_load * 2 + 1] = load_f16_pair_safe(wp + 2, k_elem + 2, k);
        } else {
            s_w[lr_load][lk_load * 2 + 0] = zero_h2;
            s_w[lr_load][lk_load * 2 + 1] = zero_h2;
        }

        if (gtok0_load < B && k_elem < k) {
            const float* xp = x + (size_t)gtok0_load * k + k_elem;
            float2 v0 = load_f32_pair_safe(xp, k_elem, k);
            float2 v1 = load_f32_pair_safe(xp + 2, k_elem + 2, k);
            s_xx[lk_load * 2 + 0][lr_load] = v0.x; s_xy[lk_load * 2 + 0][lr_load] = v0.y;
            s_xx[lk_load * 2 + 1][lr_load] = v1.x; s_xy[lk_load * 2 + 1][lr_load] = v1.y;
        } else {
            s_xx[lk_load * 2 + 0][lr_load] = 0.0f; s_xy[lk_load * 2 + 0][lr_load] = 0.0f;
            s_xx[lk_load * 2 + 1][lr_load] = 0.0f; s_xy[lk_load * 2 + 1][lr_load] = 0.0f;
        }

        if (gtok1_load < B && k_elem < k) {
            const float* xp = x + (size_t)gtok1_load * k + k_elem;
            float2 v0 = load_f32_pair_safe(xp, k_elem, k);
            float2 v1 = load_f32_pair_safe(xp + 2, k_elem + 2, k);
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
    if (gtok0 < B) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc0[ri] + (bias_f32 ? bias_f32[grow] : 0.0f);
                if (apply_gelu) v = gelu_exact_vit(v);
                if (res) v += res[(size_t)gtok0 * rows + grow];
                y[(size_t)gtok0 * rows + grow] = v;
            }
        }
    }
    if (gtok1 < B) {
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int grow = row_base + r_sub + ri * 8;
            if (grow < rows) {
                float v = acc1[ri] + (bias_f32 ? bias_f32[grow] : 0.0f);
                if (apply_gelu) v = gelu_exact_vit(v);
                if (res) v += res[(size_t)gtok1 * rows + grow];
                y[(size_t)gtok1 * rows + grow] = v;
            }
        }
    }
}

// Split QKV [N, 3456] -> Q_h/K_h/V_h [16, N, 72] and apply Qwen3VL 2D Vision RoPE (d_head=72, n_dims=36)
// Grid: (16, N, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void vit_qkv_rope_2d(
    const float* __restrict__ qkv,       // [N, 3456]
    const int*   __restrict__ patch_yx,  // [N, 2] -> (y, x)
    float*       __restrict__ q_h,       // [16, N, 72]
    float*       __restrict__ k_h,       // [16, N, 72]
    float*       __restrict__ v_h,       // [16, N, 72]
    int                       N
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    if (t >= N || d >= 72) return;

    const float* row = qkv + (size_t)t * 3456;
    size_t dst_off = ((size_t)h * N + t) * 72;

    if (d < 36) {
        int coord = (d < 18) ? patch_yx[t * 2 + 0] : patch_yx[t * 2 + 1];
        int p = (d < 18) ? d : (d - 18);
        float theta = (float)coord * powf(10000.0f, -(float)p / 18.0f);
        float c = cosf(theta), s = sinf(theta);

        const float* qptr = row + h * 72;
        float q0 = qptr[d], q1 = qptr[d + 36];
        q_h[dst_off + d]      = q0 * c - q1 * s;
        q_h[dst_off + d + 36] = q0 * s + q1 * c;

        const float* kptr = row + 1152 + h * 72;
        float k0 = kptr[d], k1 = kptr[d + 36];
        k_h[dst_off + d]      = k0 * c - k1 * s;
        k_h[dst_off + d + 36] = k0 * s + k1 * c;
    }

    v_h[dst_off + d] = row[2304 + h * 72 + d];
}

// Full bidirectional ViT FlashAttention without N x N matrix materialization
// Grid: (16, ceil(N/16), 1), Block: (256, 1, 1) -> 4 waves x 4 queries = 16 queries/WG
extern "C" __global__ __launch_bounds__(256, 4)
void vit_flash_attn(
    const float* __restrict__ q_h,   // [16, N, 72]
    const float* __restrict__ k_h,   // [16, N, 72]
    const float* __restrict__ v_h,   // [16, N, 72]
    float*       __restrict__ out,   // [N, 1152]
    int                       N,
    float                     scale
) {
    __shared__ float s_K[16][72];
    __shared__ float s_V[16][72];

    int h = blockIdx.x;
    int q_base = blockIdx.y * 16;
    int tid = threadIdx.x;
    int wave_id = tid >> 6;
    int lane = tid & 63;

    float q0[4], q1[4], o0[4], o1[4], m_val[4], l_val[4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        int qt = q_base + wave_id * 4 + qi;
        if (qt < N) {
            size_t off = ((size_t)h * N + qt) * 72;
            q0[qi] = q_h[off + lane];
            q1[qi] = (lane < 8) ? q_h[off + 64 + lane] : 0.0f;
        } else {
            q0[qi] = 0.0f;
            q1[qi] = 0.0f;
        }
        o0[qi] = 0.0f;
        o1[qi] = 0.0f;
        m_val[qi] = -1e30f;
        l_val[qi] = 0.0f;
    }

    for (int kt_base = 0; kt_base < N; kt_base += 16) {
        int tile_n = N - kt_base;
        if (tile_n > 16) tile_n = 16;
        int total_elems = tile_n * 72;
        for (int idx = tid; idx < total_elems; idx += 256) {
            int jj = idx / 72;
            int dd = idx - jj * 72;
            size_t goff = ((size_t)h * N + kt_base + jj) * 72 + dd;
            s_K[jj][dd] = k_h[goff];
            s_V[jj][dd] = v_h[goff];
        }
        __syncthreads();

        for (int j = 0; j < tile_n; ++j) {
            float k0 = s_K[j][lane];
            float k1 = (lane < 8) ? s_K[j][64 + lane] : 0.0f;
            float v0 = s_V[j][lane];
            float v1 = (lane < 8) ? s_V[j][64 + lane] : 0.0f;

            #pragma unroll
            for (int qi = 0; qi < 4; ++qi) {
                float p = q0[qi] * k0 + ((lane < 8) ? (q1[qi] * k1) : 0.0f);
                float s = wave64_sum_dpp_vit(p) * scale;
                float m_new = fmaxf(m_val[qi], s);
                float alpha = expf(m_val[qi] - m_new);
                float w = expf(s - m_new);
                l_val[qi] = l_val[qi] * alpha + w;
                o0[qi] = o0[qi] * alpha + w * v0;
                if (lane < 8) o1[qi] = o1[qi] * alpha + w * v1;
                m_val[qi] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        int qt = q_base + wave_id * 4 + qi;
        if (qt < N) {
            float inv_l = (l_val[qi] > 0.0f) ? (1.0f / l_val[qi]) : 0.0f;
            size_t dst = (size_t)qt * 1152 + h * 72;
            out[dst + lane] = o0[qi] * inv_l;
            if (lane < 8) out[dst + 64 + lane] = o1[qi] * inv_l;
        }
    }
}
