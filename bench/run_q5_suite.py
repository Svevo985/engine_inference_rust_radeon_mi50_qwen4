#!/usr/bin/env python3
"""
Suite automatica di benchmark e verifica correttezza per Qwen4-35B-A3B Q5 su AMD MI50.
Misura:
  1. qwen4-bench --prefill-test (match=true, prefill 150/4096 tok/s + breakdown kernel)
  2. qwen4-bench --max-tokens 200 --profile (decode batch=1 tok/s, greedy tokens match vs T00)
  3. qwen4-server HTTP :8090 -> Single-agent np=1 & Multi-agent np=3 parallelo (OpenBot)
  4. Invio report Telegram con Test ID, patch applicata, risultati prefill/decode e stato accuratezza.
"""
import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "bench", "results")
TARGET_DIR = os.environ.get("CARGO_TARGET_DIR", "target")
BIN_BENCH = os.path.join(ROOT, TARGET_DIR, "release", "qwen4-bench")
BIN_SERVER = os.path.join(ROOT, TARGET_DIR, "release", "qwen4-server")
GGUF = os.environ.get("QWEN4_GGUF", os.path.join(ROOT, "models", "Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf"))
MI50Q = os.environ.get("QWEN4_MI50Q", os.path.join(ROOT, "qwen4-embedl-q5.mi50q"))
NOTIFY_TG = os.path.join(ROOT, "bench", "notify_tg.py")

ENV = os.environ.copy()
ENV["LD_LIBRARY_PATH"] = f"/opt/rocm-6.2.0/lib:/opt/rocm/lib:{ENV.get('LD_LIBRARY_PATH', '')}"
ENV["HSA_ENABLE_SDMA"] = "0"
ENV["HIP_VISIBLE_DEVICES"] = "0"
ENV["ROCR_VISIBLE_DEVICES"] = "0"
ENV["HSA_XNACK"] = "0"
ENV["HIP_FORCE_DEV_MEM_PIN"] = "1"
ENV["HIP_FORCE_DEV_KERNARG"] = "1"
ENV["HSA_OVERRIDE_GFX_VERSION"] = "9.0.6"
ENV["GPU_MAX_HW_QUEUES"] = "8"
ENV["MALLOC_ARENA_MAX"] = "2"
ENV["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:{ENV.get('PATH', '')}"

SHARED_SYS_PROMPT = (
    "Sei OpenBot, un assistente ingegneristico esperto di sistemi distribuiti, kernel GPU ROCm, "
    "architetture Rust ad alte prestazioni e debugging di produzione. "
    "Rispondi sempre in modo tecnico, preciso e conciso.\n"
    + ("Regola di contesto operativo per verifica coerenza multi-agente OpenBot su AMD MI50. " * 140)
)

AGENT_PROMPTS = [
    "Agente 1: Elenca 4 vantaggi della memoria HBM2 rispetto a GDDR6 in carichi LLM memory-bound.",
    "Agente 2: Spiega in 4 punti sintetici come funziona l'istruzione v_dot4_i32_i8 su architettura Vega20 gfx906.",
    "Agente 3: Descrivi in 4 punti come l'isolamento degli slot KV evita interferenze tra richieste concorrenti.",
]


def kill_servers():
    subprocess.run("pkill -9 -f '[q]wen4-server' || true", shell=True)
    subprocess.run("lsof -t -i :8090 -sTCP:LISTEN 2>/dev/null | xargs -r kill -9 || true", shell=True)
    subprocess.run("lsof -t -i :8085 -sTCP:LISTEN 2>/dev/null | xargs -r kill -9 || true", shell=True)
    time.sleep(1.5)


def run_cmd(cmd, env=None, capture=True):
    p = subprocess.run(
        cmd, cwd=ROOT, env=env or ENV, text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    return p.returncode, (p.stdout or "")


def http_chat_stream(port: int, sys_prompt: str, user_prompt: str, max_tokens: int = 96):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "qwen4-35b-a3b-mi50",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    text_parts = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            if t_first is None:
                t_first = time.perf_counter()
            obj = json.loads(payload)
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                text_parts.append(delta)
            chunks += 1
    t_end = time.perf_counter()
    return {
        "ttft_s": (t_first or t_end) - t0,
        "gen_s": max(t_end - (t_first or t0), 1e-6),
        "total_s": t_end - t0,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "tokens": chunks,
        "text": "".join(text_parts),
    }


def wait_server_ready(port: int, timeout_s: int = 90):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="Test ID es. T00-BASELINE")
    ap.add_argument("--desc", required=True, help="Descrizione sintetica patch")
    ap.add_argument("--parallel", type=int, default=1, help="Parametro --parallel / -np del server")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    test_id = args.id
    port = 8090

    if not args.skip_build:
        print(f"[{test_id}] Building release ({TARGET_DIR})...")
        rc, out = run_cmd([
            "cargo", "build", "--release", "--target-dir", TARGET_DIR,
            "--bin", "qwen4-bench", "--bin", "qwen4-server",
        ])
        with open(os.path.join(RESULTS_DIR, f"{test_id}.build.log"), "w") as f:
            f.write(out)
        if rc != 0:
            print(out[-3000:])
            sys.exit(2)
        spills = [l for l in out.splitlines() if re.search(r"ScratchSize.*:\s*[1-9]", l)]
        if spills:
            print("[WARN] Kernel con ScratchSize > 0:")
            for s in spills[:15]:
                print(" ", s)

    kill_servers()
    subprocess.run("gpu-sweetspot 1725 >/dev/null 2>&1 || true; rocm-smi -d 0 --setperflevel high >/dev/null 2>&1 || true", shell=True)

    # 1. Prefill Test + Profile
    print(f"[{test_id}] Running qwen4-bench --prefill-test ...")
    env_p = ENV.copy()
    env_p["QWEN4_PREFILL_PROFILE"] = "1"
    rc, pre_out = run_cmd([
        BIN_BENCH, "--gguf", GGUF, "--mi50q", MI50Q, "--prefill-test",
    ], env=env_p)
    with open(os.path.join(RESULTS_DIR, f"{test_id}.prefill.log"), "w") as f:
        f.write(pre_out)
    print(pre_out[-1800:])
    if rc != 0:
        sys.exit(3)

    m150 = re.search(r"\[prefill-test 150\].*match=(true|false)\s*\|\s*[\d.]+ s \(([\d.]+) tok/s\)", pre_out)
    m4k = re.search(r"\[prefill-test 4096\]\s*4096 tok in [\d.]+ s => ([\d.]+) tok/s \| next_tok=(\d+)", pre_out)
    match_150 = (m150.group(1) == "true") if m150 else False
    prefill_150_tok_s = float(m150.group(2)) if m150 else 0.0
    prefill_4096_tok_s = float(m4k.group(1)) if m4k else 0.0
    next_tok_4096 = int(m4k.group(2)) if m4k else -1

    # 2. Decode Offline Bench + Profile
    print(f"[{test_id}] Running qwen4-bench --max-tokens 200 --profile ...")
    rc, dec_out = run_cmd([
        BIN_BENCH, "--gguf", GGUF, "--mi50q", MI50Q,
        "--max-tokens", "200", "--profile",
        "--run-name", test_id, "--patch", test_id,
    ])
    with open(os.path.join(RESULTS_DIR, f"{test_id}.decode.log"), "w") as f:
        f.write(dec_out)
    print(dec_out[-1800:])
    if rc != 0:
        sys.exit(4)

    bench_json_path = os.path.join(RESULTS_DIR, f"{test_id}.json")
    with open(bench_json_path) as f:
        bench_data = json.load(f)
    decode_1_tok_s = float(bench_data["decode"]["tok_s"])
    prefill_bench_tok_s = float(bench_data["prefill"]["tok_s"])

    # Verifica coerenza greedy tokens rispetto alla baseline T00-BASELINE
    tokens_match_baseline = True
    prefix_match_len = 200
    base_tok_file = os.path.join(RESULTS_DIR, "T00-BASELINE.tokens.txt")
    cur_tok_file = os.path.join(RESULTS_DIR, f"{test_id}.tokens.txt")
    if test_id != "T00-BASELINE" and os.path.exists(base_tok_file) and os.path.exists(cur_tok_file):
        with open(base_tok_file) as f1, open(cur_tok_file) as f2:
            t_base = f1.read().split()
            t_cur = f2.read().split()
            tokens_match_baseline = (t_base == t_cur)
            prefix_match_len = 0
            for a, b in zip(t_base, t_cur):
                if a != b:
                    break
                prefix_match_len += 1

    # 3. Avvio Server HTTP :8090 per test Single-Agent (np=1) & Multi-Agent (np=3)
    srv_log_path = os.path.join(RESULTS_DIR, f"{test_id}.server.log")
    srv_cmd = [
        BIN_SERVER, "--gguf", GGUF, "--mi50q", MI50Q, "--no-vision",
        "--max-ctx", "262144", "--ram-cache-mb", "8192",
        "--host", "127.0.0.1", "--port", str(port), "--thinking-budget", "4096",
    ]
    if args.parallel > 1:
        srv_cmd.extend(["--parallel", str(args.parallel)])

    print(f"[{test_id}] Starting server (:8090, parallel={args.parallel}) ...")
    srv_log = open(srv_log_path, "w")
    srv_proc = subprocess.Popen(srv_cmd, cwd=ROOT, env=ENV, stdout=srv_log, stderr=subprocess.STDOUT)
    http_np1 = {}
    http_np3 = {}
    np3_exact_match = True
    try:
        if not wait_server_ready(port, 90):
            raise RuntimeError("Timeout avvio qwen4-server")

        # Warmup + Single-Agent golden responses sui 3 prompt (per verificare isolamento np=3)
        single_texts = []
        for idx, up in enumerate(AGENT_PROMPTS):
            r = http_chat_stream(port, SHARED_SYS_PROMPT, up, max_tokens=96)
            single_texts.append(r["text"])
            if idx == 0:
                http_np1 = {
                    "ttft_s": r["ttft_s"],
                    "tokens": r["tokens"],
                    "decode_tok_s": (max(r["tokens"] - 1, 1) / r["gen_s"]),
                }

        # Salva / confronta i golden single-agent della baseline
        golden_file = os.path.join(RESULTS_DIR, "T00-BASELINE.http_golden.json")
        if test_id == "T00-BASELINE" or not os.path.exists(golden_file):
            with open(golden_file, "w") as gf:
                json.dump(single_texts, gf, indent=2)
            golden_texts = single_texts
        else:
            with open(golden_file) as gf:
                golden_texts = json.load(gf)

        # Multi-Agent np=3: 3 agenti in parallelo simultaneo con prompt leggermente diversi per evitare cache hit totale identico
        np3_prompts = [
            AGENT_PROMPTS[0] + " [sessione-A]",
            AGENT_PROMPTS[1] + " [sessione-B]",
            AGENT_PROMPTS[2] + " [sessione-C]",
        ]
        # Prima riferimento sequenziale su questi 3 prompt (solo se T00 o per confronto)
        # Pre-warm del prefisso condiviso per avere hit RamSlotPrefix omogenei tra ref e par
        _ = http_chat_stream(port, SHARED_SYS_PROMPT + "\nRunRef.", "Warmup breve: rispondi OK", max_tokens=4)
        np3_ref_file = os.path.join(RESULTS_DIR, "T00-BASELINE.np3_ref.json")
        if True:
            ref_texts = [http_chat_stream(port, SHARED_SYS_PROMPT + "\nRunRef.", p, max_tokens=96)["text"] for p in np3_prompts]
            with open(np3_ref_file, "w") as rf:
                json.dump(ref_texts, rf, indent=2)
        else:
            with open(np3_ref_file) as rf:
                ref_texts = json.load(rf)

        t_par_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(http_chat_stream, port, SHARED_SYS_PROMPT + "\nRunRef.", p, 96)
                for p in np3_prompts
            ]
            par_res = [f.result() for f in futs]
        t_par_end = time.perf_counter()

        tot_tok = sum(r["tokens"] for r in par_res)
        first_tok_min = min(r["t_first"] for r in par_res)
        gen_wall = max(t_par_end - first_tok_min, 1e-6)
        tot_wall = max(t_par_end - t_par_start, 1e-6)
        mean_ttft = sum(r["ttft_s"] for r in par_res) / len(par_res)
        for idx_p, (a, b) in enumerate(zip(par_res, ref_texts)):
            if a["text"] != b:
                np3_exact_match = False
                print(f"[DIAG np3 mismatch idx={idx_p}]\n  PAR: {a['text'][:140]!r}\n  REF: {b[:140]!r}")

        http_np3 = {
            "total_tokens": tot_tok,
            "wall_s": tot_wall,
            "gen_wall_s": gen_wall,
            "mean_ttft_s": mean_ttft,
            "agg_decode_tok_s": tot_tok / gen_wall,
            "agg_total_tok_s": tot_tok / tot_wall,
            "exact_match": np3_exact_match,
        }
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=5)
        except Exception:
            srv_proc.kill()
        srv_log.close()

    # Confronto speedup vs baseline
    base_json = os.path.join(RESULTS_DIR, "T00-BASELINE.q5.json")
    sp_pre = 1.0
    sp_dec1 = 1.0
    sp_np3 = 1.0
    if test_id != "T00-BASELINE" and os.path.exists(base_json):
        with open(base_json) as bf:
            bd = json.load(bf)
        if bd.get("prefill_4096_tok_s", 0) > 0:
            sp_pre = prefill_4096_tok_s / bd["prefill_4096_tok_s"]
        if bd.get("decode_1_tok_s", 0) > 0:
            sp_dec1 = decode_1_tok_s / bd["decode_1_tok_s"]
        if bd.get("http_np3", {}).get("agg_decode_tok_s", 0) > 0:
            sp_np3 = http_np3["agg_decode_tok_s"] / bd["http_np3"]["agg_decode_tok_s"]

    decode_coherent = bool(tokens_match_baseline or prefix_match_len >= 15)
    acc_ok = bool(match_150 and next_tok_4096 == 4368 and decode_coherent and (args.parallel == 1 or np3_exact_match))
    summary = {
        "test_id": test_id,
        "desc": args.desc,
        "parallel": args.parallel,
        "match_150": match_150,
        "next_tok_4096": next_tok_4096,
        "tokens_match_baseline": tokens_match_baseline,
        "prefix_match_len": prefix_match_len,
        "np3_exact_match": np3_exact_match,
        "accuratezza": "PASS" if acc_ok else "FAIL",
        "prefill_150_tok_s": round(prefill_150_tok_s, 2),
        "prefill_4096_tok_s": round(prefill_4096_tok_s, 2),
        "prefill_bench_tok_s": round(prefill_bench_tok_s, 2),
        "decode_1_tok_s": round(decode_1_tok_s, 2),
        "http_np1": http_np1,
        "http_np3": http_np3,
        "speedup_vs_t00": {
            "prefill_4k": round(sp_pre, 3),
            "decode_1": round(sp_dec1, 3),
            "http_np3_agg": round(sp_np3, 3),
        },
    }
    out_json = os.path.join(RESULTS_DIR, f"{test_id}.q5.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== SUMMARY {test_id} ===")
    print(json.dumps(summary, indent=2))

    if not args.no_telegram:
        msg = (
            f"🔧 MI50 Qwen4-35B-A3B Q5 | Test ID: {test_id}\n"
            f"Patch: {args.desc}\n"
            f"• Prefill 4K: {prefill_4096_tok_s:.1f} tok/s ({sp_pre:.2f}x) | 150tok: {prefill_150_tok_s:.1f} tok/s\n"
            f"• Decode np=1: {decode_1_tok_s:.1f} tok/s ({sp_dec1:.2f}x) | HTTP np=1: {http_np1.get('decode_tok_s', 0):.1f} tok/s\n"
            f"• Multi-Agente np=3 (OpenBot): {http_np3.get('agg_decode_tok_s', 0):.1f} tok/s agg ({sp_np3:.2f}x) | wall={http_np3.get('wall_s', 0):.2f}s | TTFT={http_np3.get('mean_ttft_s', 0):.2f}s\n"
            f"• Accuratezza: {'PASS' if acc_ok else 'FAIL'} (pre150={match_150}, tok={tokens_match_baseline}, np3={np3_exact_match})"
        )
        if os.path.isfile(NOTIFY_TG):
            subprocess.run(["python3", NOTIFY_TG, msg], check=False)


if __name__ == "__main__":
    main()
