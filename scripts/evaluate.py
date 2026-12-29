"""Menghitung metrik dari results/predictions.csv -> results/metrics.json dan results/per_row.csv.

    python scripts/evaluate.py                 # termasuk kemiripan makna (mengunduh model embedding sekali)
    python scripts/evaluate.py --no-semantic
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.config import RESULTS  # noqa: E402
from slangify.metrics import corpus, embed_similarity, paired_ci, per_row, suspect  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--no-semantic", action="store_true")
    a = ap.parse_args()
    f = RESULTS / "predictions.csv"
    if not f.exists():
        sys.exit("results/predictions.csv belum ada. Jalankan scripts/predict.py dahulu.")
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    ref = [r["referensi"] for r in rows]
    systems = {"salin": [r["slang"] for r in rows], "base": [r["base"] for r in rows], "ft": [r["ft"] for r in rows]}
    res = dict(jumlah=len(rows), meta=json.loads((RESULTS / "predictions_meta.json").read_text(encoding="utf-8")), korpus={}, kategori={}, dugaan={})
    detail = {}
    for k, h in systems.items():
        res["korpus"][k] = corpus(h, ref)
        detail[k] = per_row(h, ref)
    res["semantik"] = None
    if not a.no_semantic:
        try:
            for k, h in systems.items():
                for d, s in zip(detail[k], embed_similarity(h, ref, a.semantic_model)):
                    d["semantik"] = 100 * s
            res["semantik"] = a.semantic_model
        except Exception as e:  # tanpa internet pada pemakaian pertama
            print(f"Kemiripan makna dilewati: {type(e).__name__}. Metrik lain tetap dihitung.")
            [d.pop("semantik", None) for k in detail for d in detail[k]]
    keys = ["chrf", "rougeL"] + (["semantik"] if res["semantik"] else [])
    if res["semantik"]:
        for k in systems:
            res["korpus"][k]["semantik"] = sum(d["semantik"] for d in detail[k]) / len(rows)
    res["selisih"] = {m: dict(zip(("rata", "bawah", "atas"), paired_ci([d[m] for d in detail["base"]], [d[m] for d in detail["ft"]]))) for m in keys}
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["kategori"]].append(i)
    for c, ii in sorted(idx.items()):
        res["kategori"][c] = dict(jumlah=len(ii), **{k: sum(detail[k][i]["chrf"] for i in ii) / len(ii) for k in systems})
    for k in ("base", "ft"):
        c = Counter()
        for r, d in zip(rows, detail[k]):
            d["dugaan"] = suspect(r["slang"], r[k], r["referensi"], r["kategori"], d["chrf"])
            c.update(d["dugaan"])
        res["dugaan"][k] = dict(c)
    (RESULTS / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(RESULTS / "per_row.csv", "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(list(rows[0]) + [f"{k}_{m}" for k in ("base", "ft") for m in keys + ["dugaan"]])
        for i, r in enumerate(rows):
            w.writerow(list(r.values()) + [("|".join(detail[k][i][m]) if m == "dugaan" else round(detail[k][i][m], 2)) for k in ("base", "ft") for m in keys + ["dugaan"]])
    print(f"{'':10}" + "".join(f"{m:>10}" for m in res["korpus"]["ft"]))
    for k, v in res["korpus"].items():
        print(f"{k:10}" + "".join(f"{x:10.2f}" for x in v.values()))
    print("Selisih ft - base (rata-rata per kalimat, 95% CI):", {m: tuple(round(x, 2) for x in v.values()) for m, v in res["selisih"].items()})


if __name__ == "__main__":
    main()
