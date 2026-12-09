# Qwen4 / Qwen3.5 Rust Inference Engine for AMD Radeon Instinct MI50

High-performance, zero-framework inference engine written in **Rust** with custom **ROCm / HIP** kernels (`gfx906`), designed specifically for **AMD Radeon Instinct MI50 (32 GB HBM2)** GPUs (60 CU, measured HBM2 bandwidth **832.49 GB/s**, hardware `v_dot4_i32_i8`).

The engine targets hybrid **Qwen4-35B-A3B** architectures (**30 Gated DeltaNet SSM $O(1)$ layers** + **10 QSA Sparse Attention Top-2048 layers**, **256 Routed Experts Top-8 + 1 Shared Expert**, **4-stream Hyperconnections**, and **20.5B PLE N-gram** parameters via `mmap` with `Advice::Random`), supporting up to **204,800 tokens** of context with `VmSwap = 0 kB`.

---

## Verified Performance (AMD Radeon Instinct MI50 32GB)

All numbers below are measured directly on MI50 silicon (`gfx906`, `VmSwap = 0 kB`, 100% coherent output):

| Milestone / Configuration | Decode (`batch = 1`) | Prefill | Notes |
| :--- | :---: | :---: | :--- |
| Initial Rust Baseline | `23.40 tok/s` | `22 tok/s` | Unoptimized initial kernels |
| `llama.cpp` reference on MI50 | `~39.0 tok/s` (`< 8–12 tok/s` @ 200K) | `717 tok/s` | Dense KV / framework overhead |
| `u1-final` (HIP kernel fixes + clock lock) | `70.85 tok/s` | `73.04 tok/s` | `sdot4` Q4SoA + clock stabilization |
| `u3-hipgraph` (HIP Graph Capture) | `77.13 tok/s` | `79.00 tok/s` | ~680 kernels/token in single `hipGraphExec_t` (`0.20 ms` CPU overhead) |
| `x2-madvise` (`v5.0-pre`) | **`89.12 tok/s`** sustained (1000 tok)<br>`100.4 tok/s` min-step / `105.1 tok/s` pure-GPU | `84.43 tok/s` | `PLE Layer 1` + `Advice::Random` + FP16 SSM state (`30 MiB`) |
| `check-s2` (Kernel fusion & occupancy) | **`110.96 tok/s`** | `113.37 tok/s` | Fused HC/SwiGLU Q8 & occupancy tuning |
| **`fase-a3-v4` (Current `v4` packed format)** | **`122.36 tok/s`** sustained (1000 tok, `ms_med = 7.86 ms`, `ms_min = 7.43 ms` $\approx$ **`134.5 tok/s`** peak step)<br>**`131.33 tok/s`** on 100-tok run | **`124.19 tok/s`** (150 tok) / **`128.85 tok/s`** | `qwen4-obliterated-v4.mi50q`, `8.36 s` load time, `VmSwap = 0 kB` |

### Roadmap Targets (`MASTER_PLAN v5.0`)

- **Phase A+B (`batch = 1` @ 200K context):** `>= 100–135 tok/s` sustained (`<= 9.8 ms/tok`)
- **Phase C (Tiled LDS Prefill GEMM + Prefix Snapshot):** `1,000–1,800+ tok/s` prefill
- **Phase D (MTP Speculative Decoding `+30%–+50%`):** `160–200+ tok/s`

---

## Architecture

The workspace is organized into four crates:

| Crate | Role |
| :--- | :--- |
| `crates/mi50-hal` | Low-level ROCm/HIP hardware abstraction layer, `hipcc` build integration (`gfx906`), memory management, HIP Graph capture/replay, and custom `.hip` kernels. |
| `crates/qwen4-format` | Zero-copy GGUF parser, dequantization/repacking utilities, and the custom `.mi50q` packed binary format (`pack-mi50`) optimized for HBM2 coalesced `sdot4` reads. |
| `crates/qwen4-core` | Core inference engine (`Qwen4Engine`), BPE tokenizer, tiled prefill (`prefill.rs`), hybrid DeltaNet/QSA decode, MoE routing & fused kernels, and MTP speculative verification (`mtp.rs`, `verify_m2.rs`, `verify_m3.rs`). |
| `crates/qwen4-server` | Lightweight OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) with prefix snapshot cache, listening on port `8085`. |

### Custom HIP Kernels (`crates/mi50-hal/kernels/`)

- `seq_hybrid.hip` — Fused sequential hybrid layer kernels (RMSNorm, QKV/DeltaNet state update, RoPE, QSA/GQA attention, residual).
- `moe_hc.hip` — High-coalescence Mixture-of-Experts router, top-8 gating, and fused FFN GEMV kernels.
- `prefill_tiled.hip` — Tiled prefill kernels for prompt processing.
- `verify_m2.hip` / `verify_m3.hip` — Multi-Token Prediction (MTP) parallel verification kernels.
- `bench_gemv.hip` — Micro-benchmark kernel for HBM2 GEMV bandwidth tuning.

---

## Requirements

- **GPU:** AMD Radeon Instinct MI50 (32 GB HBM2, `gfx906`)
- **ROCm / HIP:** `hipcc` and ROCm runtime libraries (`/opt/rocm`)
- **Toolchain:** Rust (2021 edition, `cargo`)

---

## Build

```bash
cargo build --release
```

Key binaries produced in `target/release/`:

- `qwen4-server` — OpenAI-compatible HTTP inference server (`0.0.0.0:8085`)
- `qwen4-cli` — Interactive/CLI inference runner
- `qwen4-bench` — Throughput, latency, and needle-in-a-haystack benchmark suite
- `pack-mi50` — GGUF to `.mi50q` converter (`--v3`, `--mtp`, `--mtp-v4`)
- `verify-golden` — Numerical parity verification against reference outputs
- `bench-hal` — Low-level HIP kernel & HBM2 bandwidth micro-benchmark

---

## Usage

### 1. Pack a GGUF model into `.mi50q`

```bash
./target/release/pack-mi50 <input.gguf> <output.mi50q>
```

### 2. Start the OpenAI-compatible HTTP server

```bash
./target/release/qwen4-server --max-ctx 204800
```

Endpoints exposed on `http://0.0.0.0:8085`:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

### 3. Run Benchmarks

```bash
./target/release/qwen4-bench
```
