"""Menjalankan base dan fine-tuned pada test set yang sama. Output disimpan apa adanya, tanpa penyuntingan.

    python scripts/predict.py --backend transformers     # di Colab setelah training
    python scripts/predict.py --backend ollama           # model GGUF yang benar-benar dipakai aplikasi
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.backends import get_backend  # noqa: E402
from slangify.config import DATA, RESULTS, app_config, load  # noqa: E402
from slangify.prompts import SYSTEM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama", "transformers"])
    ap.add_argument("--base")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = app_config()
    cfg.update({k: v for k, v in dict(backend=a.backend, hf_base=a.base, hf_adapter=a.adapter).items() if v})
    be = get_backend(cfg)
    st = be.status()
    if not st["ok"]:
        sys.exit("Tidak dapat dijalankan: " + st["pesan"])
    rows = list(csv.DictReader(open(DATA / "test.csv", encoding="utf-8")))[:a.limit]
    out, secs = {}, {}
    for w in ("base", "ft"):
        t0 = time.time()
        out[w] = be.batch([r["slang"] for r in rows], w, a.batch, on=lambda i, n, w=w: print(f"\r{w}: {i}/{n}", end="", flush=True))
        secs[w] = round(time.time() - t0, 1)
        print()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kategori", "slang", "referensi", "base", "ft"])
        w.writerows([r["id"], r["kategori"], r["slang"], r["baku"], b, t] for r, b, t in zip(rows, out["base"], out["ft"]))
    meta = dict(uji_asap=a.smoke, waktu=datetime.now(timezone.utc).isoformat(), backend=cfg["backend"], jumlah=len(rows), detik=secs,
                model=dict(base=cfg["hf_base"], ft=str(cfg["hf_adapter"])) if cfg["backend"] == "transformers" else dict(base=cfg["ollama_base"], ft=cfg["ollama_ft"]),
                inferensi=load("inference.yaml"), prompt_sistem=SYSTEM, sha256_test=hashlib.sha256((DATA / "test.csv").read_bytes()).hexdigest())
    (RESULTS / "predictions_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Tersimpan:", RESULTS / "predictions.csv")


if __name__ == "__main__":
    main()
