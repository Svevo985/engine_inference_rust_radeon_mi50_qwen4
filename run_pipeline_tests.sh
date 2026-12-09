#!/usr/bin/env bash
set -u
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/vik985/Documenti/mi50-qwen4-rs

LOG="/home/vik985/Documenti/mi50-qwen4-rs/pipeline_tests.log"
exec > >(tee "$LOG") 2>&1

echo "=== PIPELINE TEST MI50 START: $(date '+%Y-%m-%d %H:%M:%S') ==="

echo -e "\n[1/4] cargo test --release"
cargo test --release
echo "EXIT_CODE=$?"

echo -e "\n[2/4] bench-hal 1.5"
cargo run --release --bin bench-hal -- 1.5
echo "EXIT_CODE=$?"

echo -e "\n[3/4] verify-golden"
cargo run --release --bin verify-golden
echo "EXIT_CODE=$?"

echo -e "\n[4/4] qwen4-cli (bench + profiler + VmSwap)"
./target/release/qwen4-cli
echo "EXIT_CODE=$?"

echo -e "\n=== PIPELINE TEST MI50 END: $(date '+%Y-%m-%d %H:%M:%S') ==="
