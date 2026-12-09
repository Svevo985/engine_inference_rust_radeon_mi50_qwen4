# Qwen4 / Qwen3.5 Rust Inference Engine for AMD Radeon Instinct MI50

High-performance, zero-framework inference engine written in **Rust** with custom **ROCm / HIP** kernels (`gfx906`), designed specifically for **AMD Radeon Instinct MI50 (32 GB HBM2)** GPUs.

The engine targets hybrid **Qwen4 / Qwen3.5 MoE** architectures (Gated DeltaNet linear attention layers interleaved with Full GQA attention layers + Sparse Mixture-of-Experts and optional Multi-Token Prediction).

---

## Architecture

The workspace is organized into four focused crates:

| Crate | Role |
| :--- | :--- |
| `crates/mi50-hal` | Low-level ROCm/HIP hardware abstraction layer, `hipcc` build integration (`gfx906`), memory management, HIP Graph capture/replay, and custom `.hip` kernels. |
| `crates/qwen4-format` | Zero-copy GGUF parser, dequantization/repacking utilities, and the custom `.mi50q` packed binary format (`pack-mi50`) optimized for HBM2 coalesced reads. |
| `crates/qwen4-core` | Core inference engine (`Qwen4Engine`), BPE tokenizer, tiled prefill (`prefill.rs`), hybrid DeltaNet/GQA decode, MoE routing & fused kernels, and MTP speculative verification (`mtp.rs`, `verify_m2.rs`, `verify_m3.rs`). |
| `crates/qwen4-server` | Lightweight OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) listening on port `8085`. |

### Custom HIP Kernels (`crates/mi50-hal/kernels/`)

- `seq_hybrid.hip` — Fused sequential hybrid layer kernels (RMSNorm, QKV/DeltaNet state update, RoPE, GQA attention, residual).
- `moe_hc.hip` — High-coalescence Mixture-of-Experts router, top-k gating, and fused FFN GEMV kernels.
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
./target/release/qwen4-server --max-ctx 32768
```

Endpoints exposed on `http://0.0.0.0:8085`:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

### 3. Run Benchmarks

```bash
./target/release/qwen4-bench
```

---

## Benchmark Highlights (Radeon Instinct MI50)

Measured end-to-end decode throughput progression recorded in `bench/results/summary.csv` (150-token prompt, 1000 generated tokens):

| Stage | Throughput (tok/s) | Notes |
| :--- | :---: | :--- |
| Baseline (`u1-fix`) | ~60.4 tok/s | Initial HIP kernel & clock lock fixes |
| `u1-final` | ~70.8 tok/s | Kernel & clock stabilization |
| `u3-hipgraph` | ~77.1 tok/s | HIP Graph capture & replay |
| `x2-madvise` | ~89.1 tok/s | Memory layout & `madvise` tuning |
| `check-s2` | ~111.0 tok/s | Kernel fusion & occupancy optimization |
| `fase-a3-v4` | **~122.4 tok/s** (peak **131.3 tok/s** on 100-tok run) | Packed v4 format & decode pipeline optimization |

---

## License

See repository settings or contact the author.
