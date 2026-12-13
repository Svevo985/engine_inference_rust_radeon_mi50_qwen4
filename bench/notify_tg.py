#!/usr/bin/env python3
"""
Helper per inviare notifiche Telegram di stato benchmark/patch senza esporre credenziali
e con fallback automatico a testo puro se Markdown causa errore HTTP 400.
"""
import importlib.util
import json
import sys
import urllib.parse
import urllib.request

SPEC = importlib.util.spec_from_file_location(
    "send_tg_orig", "/home/vik985/Scrivania/bench-qwen38-speed/send_telegram.py"
)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def send(text: str) -> bool:
    url = f"https://api.telegram.org/bot{MOD.BOT_TOKEN}/sendMessage"
    for pm in ("Markdown", None):
        payload = {"chat_id": MOD.CHAT_ID, "text": text}
        if pm is not None:
            payload["parse_mode"] = pm
        data = urllib.parse.urlencode(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("ok"):
                    print(f"[notify_tg] OK (parse_mode={pm})")
                    return True
        except Exception as e:
            if pm is None:
                print(f"[notify_tg] ERRORE invio Telegram: {e}", file=sys.stderr)
                return False
    return False


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    if msg.strip():
        sys.exit(0 if send(msg) else 1)
