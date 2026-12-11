# Qwen4 / Qwen3.5 Rust Inference Engine for AMD Radeon Instinct MI50

High-performance, zero-framework inference engine written in **Rust** with custom **ROCm / HIP** kernels (`gfx906`), designed specifically for **AMD Radeon Instinct MI50 (32 GB HBM2)** GPUs (60 CU, measured HBM2 bandwidth **832.49 GB/s**, hardware `v_dot4_i32_i8`).

The engine targets hybrid **Qwen4-35B-A3B** architectures (**30 Gated DeltaNet SSM $O(1)$ layers** + **10 QSA Sparse Attention Top-2048 layers**, **256 Routed Experts Top-8 + 1 Shared Expert**, **4-stream Hyperconnections**, and **20.5B PLE N-gram** parameters via `mmap` with `Advice::Random`), supporting up to **204,800 tokens** of context in VRAM (`24.54 GiB / 32.00 GiB`, `VmSwap = 0 kB`).

---

## Verified Performance (AMD Radeon Instinct MI50 32GB)

All numbers below are measured directly on MI50 silicon (`gfx906`, `VmSwap = 0 kB`, 100% coherent output):

| Milestone / Configuration | Decode (`batch = 1`) | Prefill | Notes |
| :--- | :---: | :---: | :--- |
| Initial Rust Baseline | `23.40 tok/s` | `22 tok/s` | Unoptimized initial kernels |
| `llama.cpp` reference on MI50 | `~39.0 tok/s` (`< 8â€“12 tok/s` @ 200K) | `717 tok/s` | Dense KV / framework overhead |
| `u1-final` (HIP kernel fixes + clock lock) | `70.85 tok/s` | `73.04 tok/s` | `sdot4` Q4SoA + clock stabilization |
| `u3-hipgraph` (HIP Graph Capture) | `77.13 tok/s` | `79.00 tok/s` | ~680 kernels/token in single `hipGraphExec_t` (`0.20 ms` CPU overhead) |
| `x2-madvise` (`v5.0-pre`) | `89.12 tok/s` sustained | `84.43 tok/s` | `PLE Layer 1` + `Advice::Random` + FP16 SSM state (`30 MiB`) |
| `check-s2` (Kernel fusion & occupancy) | `110.96 tok/s` | `113.37 tok/s` | Fused HC/SwiGLU Q8 & occupancy tuning |
| **`v4` Production (`batch = 1` + Tiled Prefill + 200K Sparse Indexer)** | **`132.2 â€“ 134.0 tok/s`** (`ctx <= 4K`)<br>**`127.4 tok/s`** via HTTP SSE `:8085` (`TTFT = 82.3 ms`)<br>**`112.76 tok/s` @ `200,000` ctx** (`8.86 ms/tok`) | **`1,001.0 tok/s`** (`4096 tok`)<br>**`908.3 tok/s`** (`150 tok`, `match=true`) | `qwen4-obliterated-v4.mi50q`, `8.33 s` load time, `24.54 GiB` VRAM @ 200K, `NIAH 32K PASS=true` (`957.3 tok/s`), Snapshot 4K `save=69 ms / load=51 ms` |
| `MTP K=1, M=2` *(Experimental, disabled in production)* | `149.5 â€“ 151.2 tok/s` (`Acc@1 = 80â€“83%`) | â€” | Kept disabled on `:8085` (`1 ULP` residual drift on `m=1` Layer 24 prevents 100% greedy invariance) |

### Residual Optimization Margin

- **Prefill (`1,001 tok/s` â†’ `~2,200â€“3,000+ tok/s`):** Token-grouped MoE GEMM and larger `64x64` LDS `sdot4` tiles.
- **Decode `batch = 1` (`133 tok/s` short / `112.8 tok/s` @ 200K â†’ `+10â€“15%`):** Fusing remaining small router/indexer kernels and trimming CPU PLE lookup jitter (`~145â€“155 tok/s` short, `~120â€“130 tok/s` @ 200K).
- **MTP `M=2` (`151 tok/s` â†’ `165â€“190+ tok/s`):** Resolving the `1 ULP` mismatch on `m=1` Layer 24 and optimizing `VerifyM2` below `9.0 ms/cycle`.

---

## Architecture

The workspace is organized into four crates:

| Crate | Role |
| :--- | :--- |
| `crates/mi50-hal` | Low-level ROCm/HIP hardware abstraction layer, `hipcc` build integration (`gfx906`), memory management, HIP Graph capture/replay, and custom `.hip` kernels. |
| `crates/qwen4-format` | Zero-copy GGUF parser, dequantization/repacking utilities, and the custom `.mi50q` packed binary format (`pack-mi50`) optimized for HBM2 coalesced `sdot4` reads. |
| `crates/qwen4-core` | Core inference engine (`Qwen4Engine`), BPE tokenizer, tiled prefill + context snapshots (`prefill.rs`), hybrid DeltaNet/QSA decode with 200K Top-2048 Sparse Indexer, MoE routing & fused kernels, and experimental MTP (`mtp.rs`, `verify_m2.rs`, `verify_m3.rs`). |
| `crates/qwen4-server` | Lightweight OpenAI-compatible HTTP/SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) with prefix snapshot cache, listening on port `8085`. |

### Custom HIP Kernels (`crates/mi50-hal/kernels/`)

- `seq_hybrid.hip` â€” Fused sequential hybrid layer kernels (RMSNorm, QKV/DeltaNet state update, RoPE, QSA Top-2048 Sparse Indexer & Flash-Decode, residual).
- `moe_hc.hip` â€” High-coalescence Mixture-of-Experts router, top-8 gating, and fused FFN GEMV kernels.
- `prefill_tiled.hip` â€” Tiled LDS prefill kernels for high-throughput prompt processing (`1,001 tok/s`).
- `verify_m2.hip` / `verify_m3.hip` â€” Experimental Multi-Token Prediction (MTP) parallel verification kernels.
- `bench_gemv.hip` â€” Micro-benchmark kernel for HBM2 GEMV bandwidth tuning.

---

## Requirements

- **GPU:** AMD Radeon Instinct MI50 (32 GB HBM2, `gfx906`)
- **ROCm / HIP:** `hipcc` and ROCm runtime libraries (`/opt/rocm`)
- **Toolchain:** Rust (2021 edition, `cargo`)

---

## Build

```bash
cargo build --release --target-dir target_vik
```

Key binaries produced in `target_vik/release/`:

- `qwen4-server` â€” OpenAI-compatible HTTP/SSE inference server (`0.0.0.0:8085`, `batch = 1` pure)
- `qwen4-cli` â€” Interactive/CLI inference runner
- `qwen4-bench` â€” Throughput, prefill, 200K scaling, and needle-in-a-haystack benchmark suite
- `pack-mi50` â€” GGUF to `.mi50q` converter (`--v3`, `--v4`, `--mtp`, `--mtp-v4`)
- `verify-golden` â€” Numerical parity verification against reference outputs
- `bench-hal` â€” Low-level HIP kernel & HBM2 bandwidth micro-benchmark

---

## Usage & Operational Scripts (`~/Scrivania/Ai/`)

### 1. Start the OpenAI-compatible HTTP server on port `8085` (200K context)

```bash
~/Scrivania/Ai/run_qwen4_rust_8085.sh
```

*(Optionally pass a custom context size, e.g. `~/Scrivania/Ai/run_qwen4_rust_8085.sh 65536`; default is `204800`.)*

Endpoints exposed on `http://0.0.0.0:8085`:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports both `stream: true` SSE and `stream: false`)

### 2. Run the Test & Benchmark Suite (`~/Scrivania/Ai/test_qwen4_rust.sh`)

```bash
~/Scrivania/Ai/test_qwen4_rust.sh api       # Live HTTP/SSE test against :8085
~/Scrivania/Ai/test_qwen4_rust.sh decode    # Short-context decode benchmark (~133 tok/s)
~/Scrivania/Ai/test_qwen4_rust.sh prefill   # Tiled prefill (~1,001 tok/s) + exact-match + snapshot
~/Scrivania/Ai/test_qwen4_rust.sh ctx200k   # Decode scaling from 2K up to 200K context (~112.8 tok/s)
~/Scrivania/Ai/test_qwen4_rust.sh niah      # Needle-in-a-Haystack 32K (Sparse Indexer Top-2048)
~/Scrivania/Ai/test_qwen4_rust.sh all       # Run full offline GPU benchmark suite
```
