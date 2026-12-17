#!/usr/bin/env bash
# =============================================================================
# run_opt_bench.sh — battery di ottimizzazione per mi50-qwen4-rs (target 300+ tok/s)
#
# Per OGNI patch (in ordine cumulativo 00 -> 04):
#   1. snapshot dei file correnti in bench/results/_snapshots/<run>/
#   2. copia i file della patch nel tree
#   3. cargo build --release --bin qwen4-bench
#   4. kill della porta 8085 (llama-server occupa VRAM/RAM)
#   5. qwen4-bench: STESSO prompt di coding (bench/prompt_coding.txt),
#      greedy, max --max-tokens token (default 1000)
#   6. salva bench/results/<run>.json + .tokens.txt + .out.txt + .log e una riga
#      in bench/results/summary.csv
#   7. se build o run falliscono: ripristina lo snapshot, marca run=error, continua
#
# Le patch sono CUMULATIVE: ogni stage contiene lo stato completo dei file dopo
# quella patch (02 include 01; 04 include 01+02). 00-baseline non tocca file.
#
# Uso:
#   ./bench/run_opt_bench.sh                 # batteria completa 00..04
#   ./bench/run_opt_bench.sh 01-router-multwave 03-f16-gemv-vec   # solo alcune
#   PROFILE=1 ./bench/run_opt_bench.sh       # + profiler kernel GPU per run
#   MAX_TOKENS=500 ./bench/run_opt_bench.sh  # generazione più corta
#   KEEP_PATCHED=1 ./bench/run_opt_bench.sh  # alla fine lascia l'ultima patch al tree
# =============================================================================
set -u
export PATH="$HOME/.cargo/bin:$PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$ROOT/bench"
RESULTS="$BENCH/results"
PATCHES_DIR="$BENCH/patches"
MAX_TOKENS="${MAX_TOKENS:-1000}"
cd "$ROOT"
mkdir -p "$RESULTS"

if [ ! -f "$RESULTS/summary.csv" ]; then
  echo "timestamp,run_name,patch,status,load_s,prefill_s,decode_s,total_s,prefill_tok_s,decode_tok_s,ms_med,ms_p95,ms_max,n_prefill,n_gen,stop_reason" > "$RESULTS/summary.csv"
fi

patch_files() { (cd "$1" && find . -type f ! -name meta.txt | sed 's|^\./||'); }

# Snapshot dei file correnti del tree per una patch (path crate-relative).
snapshot() {
  local name="$1" d="$PATCHES_DIR/$name" snap="$RESULTS/_snapshots/$name"
  rm -rf "$snap"; mkdir -p "$snap"
  local f
  for f in $(patch_files "$d"); do
    mkdir -p "$snap/$(dirname "$f")"
    cp "$ROOT/$f" "$snap/$f" 2>/dev/null || true
  done
}

# Snapshot _pre: stato corrente del tree per TUTTI i file toccati dalle patch
# selezionate (union). Usato per il restore finale a fine batteria.
snapshot_pre() {
  local snap="$RESULTS/_snapshots/_pre" f name
  rm -rf "$snap"; mkdir -p "$snap"
  for name in $SELECTED; do
    [ -d "$PATCHES_DIR/$name" ] || continue
    for f in $(patch_files "$PATCHES_DIR/$name"); do
      mkdir -p "$snap/$(dirname "$f")"
      [ -f "$snap/$f" ] || cp "$ROOT/$f" "$snap/$f" 2>/dev/null || true
    done
  done
}

restore_pre() {
  local snap="$RESULTS/_snapshots/_pre" f
  [ -d "$snap" ] || return 0
  while IFS= read -r f; do
    [ -f "$snap/$f" ] && cp "$snap/$f" "$ROOT/$f"
  done < <(cd "$snap" && find . -type f | sed 's|^\./||')
}

apply_patch() {
  local name="$1" d="$PATCHES_DIR/$name" f
  for f in $(patch_files "$d"); do
    mkdir -p "$ROOT/$(dirname "$f")"
    cp "$d/$f" "$ROOT/$f"
  done
}

restore() {
  local snap="$RESULTS/_snapshots/$1" f
  [ -d "$snap" ] || return 0
  for f in $(patch_files "$PATCHES_DIR/$1"); do
    [ -f "$snap/$f" ] && cp "$snap/$f" "$ROOT/$f"
  done
}

kill_port() {
  local pids
  pids=$(lsof -t -i :8085 -sTCP:LISTEN 2>/dev/null)
  if [ -n "$pids" ]; then
    echo "[orch] $(date '+%T') kill porta 8085 (pid: $pids)"
    echo "$pids" | xargs -r kill -9 2>/dev/null || true
    sleep 2
  else
    echo "[orch] porta 8085 gia' libera"
  fi
  # Clock pinning: senza llama-server warm la MI50 resta a clock basso
  # (med 42.6 ms vs 34.5 ms ad alto clock). Forziamo perf level high prima di ogni run.
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi -d 0 --setperflevel high >/dev/null 2>&1 || true
    sleep 1
  fi
}

run_one() {
  local name="$1"
  local log="$RESULTS/${name}.log"
  echo ""
  echo "======================================================================"
  echo " RUN $name"
  head -1 "$PATCHES_DIR/$name/meta.txt" 2>/dev/null
  echo "======================================================================"

  snapshot "$name"
  apply_patch "$name"

  echo "[orch] $(date '+%T') cargo build --release --bin qwen4-bench ..."
  if ! cargo build --release --bin qwen4-bench > "$log" 2>&1; then
    echo "[orch] BUILD FAILED per $name — ripristino snapshot"
    tail -30 "$log"
    echo "BUILD_ERROR" >> "$log"
    restore "$name"
    printf '{"run_name": "%s", "patch": "%s", "timestamp": "%s", "status": "build_error"}\n' \
      "$name" "$name" "$(date -Is)" > "$RESULTS/${name}.json"
    echo "$(date -Is),$name,$name,build_error,,,,,,,,,,,error" >> "$RESULTS/summary.csv"
    return 1
  fi

  kill_port

  local extra=""
  [ "${PROFILE:-0}" = "1" ] && extra="--profile"
  echo "[orch] $(date '+%T') bench: prompt coding, max $MAX_TOKENS token greedy..."
  ./target/release/qwen4-bench \
    --run-name "$name" --patch "$name" \
    --max-tokens "$MAX_TOKENS" \
    --results-dir "$RESULTS" $extra >> "$log" 2>&1
  local rc=$?
  echo "[orch] $(date '+%T') bench exit=$rc — log: $log"
  grep -E '^\[bench\]' "$log" || tail -5 "$log"
  return $rc
}

if [ $# -gt 0 ]; then
  SELECTED="$@"
else
  SELECTED=$(ls "$PATCHES_DIR" | sort)
fi

echo "=== OPT BENCH START $(date '+%F %T') — patches: $SELECTED ==="
snapshot_pre
for name in $SELECTED; do
  [ -d "$PATCHES_DIR/$name" ] || { echo "[orch] skip: $name non esiste"; continue; }
  run_one "$name" || true
done

if [ "${KEEP_PATCHED:-0}" != "1" ]; then
  echo "[orch] restore stato pre-batteria da snapshot _pre"
  restore_pre
fi

echo ""
echo "=== OPT BENCH END $(date '+%F %T') ==="
echo ""
echo "--- summary.csv ---"
if command -v column >/dev/null 2>&1; then column -s, -t "$RESULTS/summary.csv"; else cat "$RESULTS/summary.csv"; fi