"""Validasi otomatis dataset. Keluar dengan kode 1 bila ada pelanggaran keras.

Yang DAPAT diperiksa skrip: skema, duplikat, target ganda, angka, penyangkalan, tanda tanya,
kapital & tanda baca, sisa slang pada target, kata di luar kamus, serta kebocoran antarsplit.
Yang TIDAK dapat: kebenaran makna. Itu tugas peninjau manusia (data/review/lembar_tinjauan.csv).
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.textcheck import NEG_OUT, WORD, is_formal, lexicon, negated, norm, numbers, similarity  # noqa: E402

D = ROOT / "data/processed"


def main() -> int:
    parts = {s: list(csv.DictReader(open(D / f"{s}.csv", encoding="utf-8"))) for s in ("train", "validation", "test")}
    rows = [r for p in parts.values() for r in p]
    hard, soft, oov = [], [], Counter()
    seen = {}
    for r in rows:
        s, t, i = r["slang"], r["baku"], r["id"]
        if not s.strip() or not t.strip():
            hard.append((i, "teks kosong", s))
        if norm(s) in seen:
            hard.append((i, "input duplikat", s))
        seen[norm(s)] = t
        if not (t[0].isupper() or t[0] in '"0123456789') or t[-1] not in ".!?":
            hard.append((i, "kapital/tanda baca target", t))
        if re.search(r"\s{2,}|\s[,.!?]", t):
            hard.append((i, "spasi target", t))
        if numbers(s) != numbers(t):
            hard.append((i, "angka berbeda", f"{s} => {t}"))
        plain = re.sub(r'"[^"]*"', " ", t)
        words = [w.lower() for w in WORD.findall(plain)]
        bad = [w for w in words if w in lexicon()["slang_residual"]]
        if bad:
            hard.append((i, f"sisa slang {bad}", t))
        for w in words:
            if not is_formal(w):
                oov[w] += 1
        if "?" in s and "?" not in t:
            soft.append((i, "tanda tanya hilang", f"{s} => {t}"))
        if negated(s) and not NEG_OUT.search(t):
            soft.append((i, "penyangkalan berbeda", f"{s} => {t}"))
        ra = len(t.split()) / len(s.split())
        if not 0.45 <= ra <= 2.6:
            soft.append((i, f"rasio panjang {ra:.2f}", f"{s} => {t}"))
    leak = 0
    for a, b in (("test", "train"), ("validation", "train"), ("test", "validation")):
        for x in parts[a]:
            for y in parts[b]:
                m = max(similarity(x["slang"], y["slang"]), similarity(x["baku"], y["baku"]))
                if m >= 0.60:
                    leak += 1
                    hard.append((x["id"], f"bocor {a}/{b} {m:.2f}", x["slang"] + " ~ " + y["slang"]))
    if {r["grup"] for r in parts["train"]} & {r["grup"] for r in parts["test"]}:
        hard.append(("-", "grup sama di train dan test", ""))
    if any(r["asal"] != "tulisan" for r in parts["test"] + parts["validation"]):
        hard.append(("-", "val/test memuat data turunan", ""))

    rep = dict(jumlah=len(rows), pelanggaran_keras=len(hard), perlu_dicek_manusia=len(soft), pasangan_bocor=leak,
               kata_target_di_luar_kamus=dict(oov.most_common()), rincian_keras=hard[:50], rincian_perlu_dicek=soft)
    (D / "laporan_validasi.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")

    rv = ROOT / "data/review"
    rv.mkdir(exist_ok=True)
    sheet = rv / "lembar_tinjauan.csv"
    if not sheet.exists() or "--reset-review" in sys.argv:
        flagged = {x[0] for x in soft}
        must = parts["test"] + parts["validation"]
        train = [r for r in parts["train"] if r["asal"] != "variasi"]
        random.Random(42).shuffle(train)
        pick = must + [r for r in train if r["id"] in flagged] + [r for r in train if r["id"] not in flagged][:250]
        with open(sheet, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "split", "kategori", "slang", "baku", "makna_tepat(ya/tidak)", "tata_bahasa_tepat(ya/tidak)", "perbaikan", "peninjau"])
            w.writerows([r["id"], r["split"], r["kategori"], r["slang"], r["baku"], "", "", "", ""] for r in pick)
    print(f"{len(rows)} pasangan | keras: {len(hard)} | perlu dicek manusia: {len(soft)} | bocor: {leak} | kata target di luar kamus: {len(oov)}")
    for h in hard[:25]:
        print("  KERAS", *h, sep=" | ")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
