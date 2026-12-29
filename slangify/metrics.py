"""BLEU, chrF, ROUGE-L, kemiripan makna, dan dugaan jenis kesalahan."""
from __future__ import annotations

import random

from .textcheck import WORD, guard

ERRORS = {
    "distorsi_makna": "Distorsi makna", "penghilangan": "Penghilangan", "halusinasi": "Halusinasi",
    "salah_tafsir_slang": "Salah tafsir slang", "tata_bahasa": "Kesalahan tata bahasa",
}


def _rouge():
    from rouge_score import rouge_scorer

    class Tok:  # pemisah kata bawaan rouge_score membuang aksara non-ASCII
        def tokenize(self, t):
            return [w.lower() for w in WORD.findall(t)]
    return rouge_scorer.RougeScorer(["rougeL"], tokenizer=Tok())


def corpus(hyps: list[str], refs: list[str]) -> dict:
    import sacrebleu
    sc = _rouge()
    return dict(bleu=sacrebleu.corpus_bleu(hyps, [refs]).score, chrf=sacrebleu.corpus_chrf(hyps, [refs]).score,
                rougeL=100 * sum(sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)) / len(refs))


def per_row(hyps, refs) -> list[dict]:
    import sacrebleu
    sc = _rouge()
    return [dict(chrf=sacrebleu.sentence_chrf(h, [r]).score, rougeL=100 * sc.score(r, h)["rougeL"].fmeasure) for h, r in zip(hyps, refs)]


def paired_ci(a: list[float], b: list[float], n=2000, seed=42) -> tuple[float, float, float]:
    """Selisih rata-rata b - a dan selang kepercayaan 95% (bootstrap berpasangan)."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    m = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(.025 * n)], m[int(.975 * n)]


def embed_similarity(pairs_a: list[str], pairs_b: list[str], name: str) -> list[float]:
    """Cosine antara embedding kalimat (mean pooling) dari model multibahasa."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

    def enc(xs):
        out = []
        for i in range(0, len(xs), 32):
            e = tok([x or " " for x in xs[i:i + 32]], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.inference_mode():
                h = m(**e).last_hidden_state
            k = e["attention_mask"].unsqueeze(-1)
            out.append(torch.nn.functional.normalize((h * k).sum(1) / k.sum(1), dim=-1))
        return torch.cat(out)
    return (enc(pairs_a) * enc(pairs_b)).sum(-1).tolist()


def suspect(slang: str, hyp: str, ref: str, kategori: str, chrf: float) -> list[str]:
    """DUGAAN kesalahan lewat aturan, untuk memprioritaskan pemeriksaan. Keputusan akhir ada pada penilai manusia."""
    codes = {g["kode"] for g in guard(slang, hyp)}
    r, h = {w.lower() for w in WORD.findall(ref)}, {w.lower() for w in WORD.findall(hyp)}
    rec = len(r & h) / max(1, len(r))
    out = []
    if codes & {"negasi", "angka"}:
        out.append("distorsi_makna")
    if codes & {"hilang", "kosong"} or (rec < 0.5 and len(h) < 0.7 * len(r)):
        out.append("penghilangan")
    if "tambahan" in codes or len(hyp.split()) > 1.7 * len(ref.split()) + 2:
        out.append("halusinasi")
    if kategori in ("ambigu", "tak_dikenal") and chrf < 45:
        out.append("salah_tafsir_slang")
    if "sisa_slang" in codes:
        out.append("tata_bahasa")
    return out
