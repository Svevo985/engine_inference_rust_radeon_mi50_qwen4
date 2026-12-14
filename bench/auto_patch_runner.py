#!/usr/bin/env python3
"""
Pipeline automatizzata Patch -> Build -> Zero-Spill -> Multi-Slot -> Suite Prefill/Decode/HTTP -> Telegram -> Rollback/Next.
Eseguibile come root (gestisce lock clock GPU & servizio :8085; esegue cargo/bench come vik985).
"""
import argparse
import json
import os
import pwd
import re
import subprocess
import sys
import time
import urllib.request

ROOT = "/home/vik985/Documenti/mi50-qwen4-rs"
PATCHES_DIR = os.path.join(ROOT, "bench", "patches")
RESULTS_DIR = os.path.join(ROOT, "bench", "results")
QUEUE_DEFAULT = os.path.join(PATCHES_DIR, "queue.json")
STATE_DEFAULT = os.path.join(RESULTS_DIR, "auto_patch_state.json")
NOTIFY_TG = os.path.join(ROOT, "bench", "notify_tg.py")
RUN_SUITE = os.path.join(ROOT, "bench", "run_q5_suite.py")
BIN_BENCH = os.path.join(ROOT, "target_vik", "release", "qwen4-bench")
GGUF = "/home/vik985/.lmstudio/models/Local/Qwen4-35B-A3B-Embedl-Q5/Qwen4-35B-A3B-Embedl-Q5_K_XL.gguf"
MI50Q = os.path.join(ROOT, "qwen4-embedl-q5.mi50q")
START_8085 = "/home/vik985/Scrivania/Ai/run_qwen4_rust_8085.sh"
TEST_8085 = "/home/vik985/Scrivania/Ai/test_qwen4_rust.sh"


def notify_tg(msg: str) -> None:
    print(f"[TG] {msg}")
    subprocess.run(["python3", NOTIFY_TG, msg], cwd=ROOT, check=False)


def stop_servers() -> None:
    subprocess.run("pkill -9 -x qwen4-server || true", shell=True)
    subprocess.run("lsof -t -i :8085 -sTCP:LISTEN 2>/dev/null | xargs -r kill -9 || true", shell=True)
    subprocess.run("lsof -t -i :8090 -sTCP:LISTEN 2>/dev/null | xargs -r kill -9 || true", shell=True)
    time.sleep(1.5)


def lock_gpu_clocks() -> None:
    subprocess.run(
        "gpu-sweetspot 1725 >/dev/null 2>&1 || true; "
        "rocm-smi -d 0 --setperflevel high >/dev/null 2>&1 || true",
        shell=True,
    )


def run_as_vik(cmd_args, env_extra=None, timeout=1800):
    vik_pw = pwd.getpwnam("vik985")
    env = os.environ.copy()
    env["HOME"] = vik_pw.pw_dir
    env["USER"] = "vik985"
    env["LOGNAME"] = "vik985"
    env["PATH"] = f"{vik_pw.pw_dir}/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env["LD_LIBRARY_PATH"] = f"/opt/rocm-6.2.0/lib:/opt/rocm/lib:{env.get('LD_LIBRARY_PATH', '')}"
    env["HSA_ENABLE_SDMA"] = "0"
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    env["HSA_XNACK"] = "0"
    env["HIP_FORCE_DEV_MEM_PIN"] = "1"
    env["HIP_FORCE_DEV_KERNARG"] = "1"
    env["HSA_OVERRIDE_GFX_VERSION"] = "9.0.6"
    env["GPU_MAX_HW_QUEUES"] = "8"
    env["MALLOC_ARENA_MAX"] = "2"
    if env_extra:
        env.update(env_extra)

    if os.geteuid() == 0:
        env_args = [
            f"HOME={vik_pw.pw_dir}",
            "USER=vik985",
            "LOGNAME=vik985",
            f"PATH={env['PATH']}",
            f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}",
            f"CARGO_TARGET_DIR={ROOT}/target_vik",
            "HSA_ENABLE_SDMA=0",
            "HIP_VISIBLE_DEVICES=0",
            "ROCR_VISIBLE_DEVICES=0",
            "HSA_XNACK=0",
            "HIP_FORCE_DEV_MEM_PIN=1",
            "HIP_FORCE_DEV_KERNARG=1",
            "HSA_OVERRIDE_GFX_VERSION=9.0.6",
            "GPU_MAX_HW_QUEUES=8",
            "MALLOC_ARENA_MAX=2",
        ]
        if env_extra:
            for k, v in env_extra.items():
                env_args.append(f"{k}={v}")
        full_cmd = ["runuser", "-u", "vik985", "--", "env"] + env_args + cmd_args
    else:
        full_cmd = cmd_args

    p = subprocess.run(
        full_cmd,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    return p.returncode, (p.stdout or "")


def git_apply_check(patch_path: str, reverse: bool = False) -> bool:
    args = ["git", "apply"]
    if reverse:
        args.append("-R")
    args.extend(["--check", patch_path])
    p = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0


def git_apply(patch_path: str, reverse: bool = False):
    args = ["git", "apply"]
    if reverse:
        args.append("-R")
    args.append(patch_path)
    p = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0, (p.stdout or "")


def build_and_check_spill(test_id: str):
    cmd = [
        "cargo", "build", "--release", "--target-dir", "target_vik",
        "--bin", "qwen4-bench", "--bin", "qwen4-server",
    ]
    rc, out = run_as_vik(cmd, timeout=1800)
    log_path = os.path.join(RESULTS_DIR, f"{test_id}.build.log")
    with open(log_path, "w") as f:
        f.write(out)
    if rc != 0:
        return False, f"Build failed (rc={rc}): {out[-600:]}", []

    bad_spills = []
    seq_legacy_count = 0
    for line in out.splitlines():
        if not re.search(r"ScratchSize|VGPRs Spill", line):
            continue
        if re.search(r":\s*0\b", line):
            continue
        if "verify_m3.hip" in line:
            continue
        if "seq_hybrid.hip:" in line and "272" in line and seq_legacy_count == 0:
            # Singola kernel legacy gdn_state_step in seq_hybrid.hip (non usata in decode/prefill)
            seq_legacy_count += 1
            continue
        bad_spills.append(line.strip())

    if bad_spills:
        return False, "Unexpected kernel spill:\n" + "\n".join(bad_spills[:10]), bad_spills
    return True, "ZERO_SPILL_OK", []


def run_multi_slot_test(test_id: str):
    rc, out = run_as_vik([
        BIN_BENCH, "--gguf", GGUF, "--mi50q", MI50Q, "--multi-slot-test",
    ], timeout=600)
    log_path = os.path.join(RESULTS_DIR, f"{test_id}.multislot.log")
    with open(log_path, "w") as f:
        f.write(out)

    m = re.search(
        r"\[multi-slot SUMMARY\]\s+clone_ms=([\d.]+)\s+agg_tok_s=([\d.]+)\s+agg_sparse_tok_s=([\d.]+)\s+min_prefix_a=(\d+)\s+perm_all_match=(true|false)\s+match_lt2048=(true|false)\s+match_ge2048=(true|false)",
        out,
    )
    if not m:
        return False, {"error": f"multi-slot SUMMARY not found (rc={rc})"}
    data = {
        "clone_ms": float(m.group(1)),
        "agg_tok_s": float(m.group(2)),
        "agg_sparse_tok_s": float(m.group(3)),
        "min_prefix_a": int(m.group(4)),
        "perm_all_match": m.group(5) == "true",
        "match_lt2048": m.group(6) == "true",
        "match_ge2048": m.group(7) == "true",
        "rc": rc,
    }
    ok = data["perm_all_match"] and data["match_ge2048"] and data["min_prefix_a"] >= 18
    return ok, data


def run_q5_suite(test_id: str, desc: str, parallel: int, no_telegram: bool = False):
    cmd = [
        "python3", RUN_SUITE,
        "--id", test_id,
        "--desc", desc,
        "--parallel", str(parallel),
        "--skip-build",
    ]
    if no_telegram:
        cmd.append("--no-telegram")
    rc, out = run_as_vik(cmd, timeout=1800)
    suite_log = os.path.join(RESULTS_DIR, f"{test_id}.suite_runner.log")
    with open(suite_log, "w") as f:
        f.write(out)
    q5_json = os.path.join(RESULTS_DIR, f"{test_id}.q5.json")
    if rc != 0 or not os.path.exists(q5_json):
        return False, {"error": f"run_q5_suite rc={rc}", "tail": out[-600:]}
    with open(q5_json) as f:
        data = json.load(f)

    # Estrae GPU SUM dal decode log per diagnostica
    dec_log = os.path.join(RESULTS_DIR, f"{test_id}.decode.log")
    gpu_sum = None
    if os.path.exists(dec_log):
        with open(dec_log) as df:
            txt = df.read()
        mg = re.search(r"GPU SUM\s*:\s*([\d.]+)\s*ms", txt)
        if mg:
            gpu_sum = float(mg.group(1))
    data["gpu_sum_ms"] = gpu_sum
    return True, data


def evaluate_gate(entry, suite_data, ms_data, best_baseline):
    acc_ok = (
        suite_data.get("match_150") is True
        and suite_data.get("next_tok_4096") == 4368
        and suite_data.get("prefix_match_len", 0) >= 15
        and ms_data.get("perm_all_match") is True
        and ms_data.get("min_prefix_a", 0) >= 18
        and ms_data.get("match_ge2048") is True
    )
    if not acc_ok:
        return False, (
            f"Accuracy FAIL (pre150={suite_data.get('match_150')}, "
            f"tok4096={suite_data.get('next_tok_4096')}, "
            f"prefix={suite_data.get('prefix_match_len')}, "
            f"perm={ms_data.get('perm_all_match')}, "
            f"min_pref={ms_data.get('min_prefix_a')}, ge2k={ms_data.get('match_ge2048')})"
        )

    if not best_baseline or entry.get("mode") == "recover":
        # Per T13 recovery: verifica recupero rispetto ai ~116.25 tok/s di T12
        dec = suite_data.get("decode_1_tok_s", 0.0)
        if dec < 118.0:
            return False, f"Recovery gate failed: decode_1={dec:.2f} < 118.0 tok/s"
        return True, "Recovered accuracy & performance baseline"

    prev_dec = best_baseline["decode_1_tok_s"]
    prev_pre = best_baseline["prefill_4096_tok_s"]
    prev_np1 = best_baseline.get("http_np1_tok_s") or suite_data["http_np1"]["decode_tok_s"]
    prev_np3 = best_baseline["http_np3_agg"]
    prev_ms = best_baseline["ms_agg"]
    prev_ms_sp = best_baseline.get("ms_agg_sparse") or prev_ms
    prev_gsum = best_baseline.get("gpu_sum_ms")

    cur_dec = suite_data["decode_1_tok_s"]
    cur_pre = suite_data["prefill_4096_tok_s"]
    cur_np1 = suite_data["http_np1"]["decode_tok_s"]
    cur_np3 = suite_data["http_np3"]["agg_decode_tok_s"]
    cur_ms = ms_data["agg_tok_s"]
    cur_ms_sp = ms_data.get("agg_sparse_tok_s") or cur_ms
    cur_gsum = suite_data.get("gpu_sum_ms")

    d_dec = (cur_dec - prev_dec) / max(prev_dec, 1e-6) * 100.0
    d_pre = (cur_pre - prev_pre) / max(prev_pre, 1e-6) * 100.0
    d_np1 = (cur_np1 - prev_np1) / max(prev_np1, 1e-6) * 100.0
    d_np3 = (cur_np3 - prev_np3) / max(prev_np3, 1e-6) * 100.0
    d_ms = (cur_ms - prev_ms) / max(prev_ms, 1e-6) * 100.0
    d_ms_sp = (cur_ms_sp - prev_ms_sp) / max(prev_ms_sp, 1e-6) * 100.0
    d_gsum = ((cur_gsum - prev_gsum) / max(prev_gsum, 1e-6) * 100.0) if (prev_gsum and cur_gsum) else 0.0

    # Target-specific check + guard against regressions using deterministic gpu_sum_ms alongside host decode
    target = entry.get("target", "any")
    if target == "decode":
        if d_gsum > 0.8 or (d_dec < -1.0 and d_gsum > -0.15) or d_pre < -2.0:
            return False, f"Decode opt regression: dec={d_dec:+.2f}%, gsum={d_gsum:+.2f}%, pre={d_pre:+.2f}%"
        if d_dec < 0.2 and d_gsum > -0.35 and d_np3 < 0.5:
            return False, f"Decode opt no gain: dec={d_dec:+.2f}%, gsum={d_gsum:+.2f}%, np3={d_np3:+.2f}%"
    elif target == "multi":
        if d_gsum > 1.2 or (d_dec < -1.5 and d_gsum > 0.2) or d_pre < -2.0:
            return False, f"Multi-batch opt hurt single-stream: dec={d_dec:+.2f}%, gsum={d_gsum:+.2f}%, pre={d_pre:+.2f}%"
        if max(d_np3, d_ms, d_ms_sp) < 0.25 and d_dec < 0.3:
            return False, f"Multi-batch opt no gain: np3={d_np3:+.2f}%, B4={d_ms:+.2f}%, B4sp={d_ms_sp:+.2f}%"
    elif target == "prefill":
        if d_gsum > 1.5 or (d_dec < -3.5 and d_np1 < -1.5):
            return False, f"Prefill opt hurt decode: dec={d_dec:+.2f}%, np1={d_np1:+.2f}%, gsum={d_gsum:+.2f}%"
        if d_pre < 0.4:
            return False, f"Prefill opt no gain: pre4k={d_pre:+.2f}%"
    else:
        if (d_dec + d_pre + d_np3 + d_ms) <= 0.0:
            return False, f"No net gain: dec={d_dec:+.2f}% pre={d_pre:+.2f}% np3={d_np3:+.2f}% B4={d_ms:+.2f}%"

    return True, f"dec={d_dec:+.2f}% (gsum={d_gsum:+.2f}%) | pre4k={d_pre:+.2f}% | np3={d_np3:+.2f}% | B4={d_ms:+.2f}%"


def restart_8085_and_verify(no_telegram: bool = False):
    print("[SERVICE] Restarting qwen4-server on :8085 ...")
    stop_servers()
    log_path = "/tmp/qwen4_8085_auto.log"
    with open(log_path, "w") as lf:
        subprocess.Popen(
            ["bash", START_8085],
            cwd="/home/vik985/Scrivania/Ai",
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    t0 = time.perf_counter()
    ready = False
    while time.perf_counter() - t0 < 120:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8085/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(1.0)
    if not ready:
        notify_tg("❌ ERRORE riavvio servizio :8085 dopo pipeline patch!")
        return False

    p_api = subprocess.run(["bash", TEST_8085, "api"], cwd="/home/vik985/Scrivania/Ai", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p_mul = subprocess.run(["bash", TEST_8085, "multi"], cwd="/home/vik985/Scrivania/Ai", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(RESULTS_DIR, "final_8085_e2e.log"), "w") as f:
        f.write("=== API ===\n" + p_api.stdout + "\n=== MULTI ===\n" + p_mul.stdout)
    print(p_api.stdout[-800:])
    print(p_mul.stdout[-800:])
    ok = (p_api.returncode == 0 and p_mul.returncode == 0)
    if not no_telegram:
        m_api = re.search(r"Decode=([\d.]+)\s*tok/s", p_api.stdout)
        m_mul = re.search(r"Aggregato=(\d+)\s*tok in ([\d.]+) s => ([\d.]+) tok/s agg", p_mul.stdout)
        api_str = f"{m_api.group(1)} tok/s" if m_api else ("OK" if p_api.returncode == 0 else "FAIL")
        mul_str = f"{m_mul.group(3)} tok/s agg" if m_mul else ("OK" if p_mul.returncode == 0 else "FAIL")
        notify_tg(
            f"🏁 MI50 Pipeline Patch Completata!\n"
            f"• Servizio :8085 attivo ({'OK' if ok else 'ERR'})\n"
            f"• Test API :8085: {api_str}\n"
            f"• Test Multi 4x :8085: {mul_str}"
        )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=QUEUE_DEFAULT)
    ap.add_argument("--state", default=STATE_DEFAULT)
    ap.add_argument("--only", help="Esegui solo un Test ID specifico")
    ap.add_argument("--from-id", help="Riprendi da questo Test ID")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--no-restart-service", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.queue) as f:
        queue = json.load(f)

    state = {"history": [], "best": None}
    if os.path.exists(args.state):
        with open(args.state) as f:
            state = json.load(f)

    started = args.from_id is None
    for entry in queue:
        tid = entry["id"]
        if args.only and tid != args.only:
            continue
        if not started:
            if tid == args.from_id:
                started = True
            else:
                continue

        patch_path = os.path.join(ROOT, entry["patch_file"])
        if not os.path.exists(patch_path):
            print(f"[SKIP] Missing patch file: {patch_path}")
            continue

        if args.dry_run:
            can_fwd = git_apply_check(patch_path, reverse=False)
            can_rev = git_apply_check(patch_path, reverse=True)
            print(f"[DRY-RUN] {tid}: apply_ok={can_fwd} already_applied={can_rev} ({entry['patch_file']})")
            continue

        print(f"\n==================== {tid}: {entry['desc']} ====================")
        stop_servers()
        lock_gpu_clocks()

        already_applied = git_apply_check(patch_path, reverse=True)
        if not already_applied:
            ok_ap, msg_ap = git_apply(patch_path, reverse=False)
            if not ok_ap:
                err = f"❌ {tid}: git apply fallita: {msg_ap[:300]}"
                print(err)
                if not args.no_telegram:
                    notify_tg(err)
                state["history"].append({"id": tid, "status": "APPLY_FAIL", "reason": msg_ap[:300]})
                with open(args.state, "w") as sf:
                    json.dump(state, sf, indent=2)
                break
        else:
            print(f"[{tid}] Patch già applicata nel working tree, procedo con build/test...")

        ok_bld, bld_msg, _ = build_and_check_spill(tid)
        if not ok_bld:
            print(f"[{tid}] Build/Spill gate FAILED: {bld_msg}")
            if not already_applied:
                git_apply(patch_path, reverse=True)
                run_as_vik(["cargo", "build", "--release", "--target-dir", "target_vik", "--bin", "qwen4-bench", "--bin", "qwen4-server"])
            if not args.no_telegram:
                notify_tg(f"⚠️ ROLLBACK {tid} (Build/Spill FAIL):\n{bld_msg[:400]}")
            state["history"].append({"id": tid, "status": "ROLLED_BACK", "reason": bld_msg[:300]})
            with open(args.state, "w") as sf:
                json.dump(state, sf, indent=2)
            continue

        ok_ms, ms_data = run_multi_slot_test(tid)
        ok_suite, suite_data = run_q5_suite(tid, entry["desc"], entry.get("parallel", 4), no_telegram=args.no_telegram)
        if not ok_suite:
            print(f"[{tid}] Suite FAILED: {suite_data}")
            if not already_applied:
                git_apply(patch_path, reverse=True)
                run_as_vik(["cargo", "build", "--release", "--target-dir", "target_vik", "--bin", "qwen4-bench", "--bin", "qwen4-server"])
            if not args.no_telegram:
                notify_tg(f"⚠️ ROLLBACK {tid} (Suite FAIL): {suite_data.get('error')}")
            state["history"].append({"id": tid, "status": "ROLLED_BACK", "reason": str(suite_data)[:300]})
            with open(args.state, "w") as sf:
                json.dump(state, sf, indent=2)
            continue

        ok_gate, gate_msg = evaluate_gate(entry, suite_data, ms_data, state.get("best"))
        rec = {
            "id": tid,
            "status": "ACCEPTED" if ok_gate else "ROLLED_BACK",
            "reason": gate_msg,
            "prefill_4096_tok_s": suite_data.get("prefill_4096_tok_s"),
            "prefill_150_tok_s": suite_data.get("prefill_150_tok_s"),
            "decode_1_tok_s": suite_data.get("decode_1_tok_s"),
            "http_np1_tok_s": suite_data.get("http_np1", {}).get("decode_tok_s"),
            "http_np3_agg": suite_data.get("http_np3", {}).get("agg_decode_tok_s"),
            "ms_agg": ms_data.get("agg_tok_s"),
            "ms_agg_sparse": ms_data.get("agg_sparse_tok_s"),
            "gpu_sum_ms": suite_data.get("gpu_sum_ms"),
        }
        if ok_gate:
            state["best"] = {
                "id": tid,
                "prefill_4096_tok_s": suite_data["prefill_4096_tok_s"],
                "decode_1_tok_s": suite_data["decode_1_tok_s"],
                "http_np1_tok_s": suite_data["http_np1"]["decode_tok_s"],
                "http_np3_agg": suite_data["http_np3"]["agg_decode_tok_s"],
                "ms_agg": ms_data["agg_tok_s"],
                "ms_agg_sparse": ms_data.get("agg_sparse_tok_s"),
                "gpu_sum_ms": suite_data.get("gpu_sum_ms"),
            }
            delta_msg = (
                f"✅ PATCH ACCETTATA: {tid}\n"
                f"• Delta vs prev: {gate_msg}\n"
                f"• MultiSlot B=4: <2K={ms_data.get('agg_tok_s', 0):.1f} tok/s | >=2K={ms_data.get('agg_sparse_tok_s', 0):.1f} tok/s (perm={ms_data.get('perm_all_match')})\n"
                f"• GPU SUM 1-tok: {suite_data.get('gpu_sum_ms', 0) or 0:.3f} ms"
            )
            print(delta_msg)
            if not args.no_telegram:
                notify_tg(delta_msg)
        else:
            print(f"[{tid}] GATE FAILED -> ROLLBACK: {gate_msg}")
            if not already_applied:
                git_apply(patch_path, reverse=True)
                run_as_vik(["cargo", "build", "--release", "--target-dir", "target_vik", "--bin", "qwen4-bench", "--bin", "qwen4-server"])
            rb_msg = f"↩️ ROLLBACK {tid}: {gate_msg}"
            if not args.no_telegram:
                notify_tg(rb_msg)

        state["history"].append(rec)
        with open(args.state, "w") as sf:
            json.dump(state, sf, indent=2)

    if not args.dry_run and not args.no_restart_service:
        restart_8085_and_verify(no_telegram=args.no_telegram)


if __name__ == "__main__":
    main()
