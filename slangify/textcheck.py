"""Pemeriksaan teks tanpa model: normalisasi, kemiripan, kata tak dikenal, slang ambigu, dan penjaga makna.

PENTING: kamus di sini TIDAK dipakai untuk menerjemahkan. Terjemahan sepenuhnya dari LLM.
Kamus hanya dipakai untuk memberi PERINGATAN kepada pengguna dan menandai dugaan kesalahan.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

LEX = Path(__file__).with_name("lexicon.json")
VOCAB = Path(__file__).with_name("vocab_train.json")
WORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


@lru_cache(maxsize=20000)
def _grams(s: str) -> frozenset:
    s = f" {norm(s)} "
    return frozenset(s[i:i + 4] for i in range(max(1, len(s) - 3)))


def similarity(a: str, b: str) -> float:
    """Jaccard 4-gram karakter, 0..1."""
    x, y = _grams(a), _grams(b)
    return len(x & y) / len(x | y)


@lru_cache(maxsize=1)
def lexicon() -> dict:
    d = json.loads(LEX.read_text(encoding="utf-8"))
    for k in ("slang", "formal_extra", "slang_residual"):
        d[k] = set(d[k])
    if VOCAB.exists():
        d["slang"] |= set(json.loads(VOCAB.read_text(encoding="utf-8")))
    return d


@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    f = StemmerFactory()
    words = set(f.get_words())
    return f.create_stemmer(), words, ArrayDictionary


@lru_cache(maxsize=20000)
def is_formal(w: str) -> bool:
    """Kata (atau kata dasarnya) ada di kamus kata dasar Sastrawi atau daftar tambahan."""
    st, words, _ = _stemmer()
    w = w.lower()
    if w in words or w in lexicon()["formal_extra"]:
        return True
    if "-" in w and all(is_formal(p) for p in w.split("-")):
        return True
    root = st.stem(w)
    if root in words or root in lexicon()["formal_extra"]:
        return True
    for suf in ("nya", "mu", "ku", "lah", "kah"):
        if w.endswith(suf) and w[:-len(suf)] in lexicon()["formal_extra"]:
            return True
    return False


@lru_cache(maxsize=20000)
def is_english(w: str) -> bool:
    from wordfreq import zipf_frequency
    return len(w) > 2 and zipf_frequency(w.lower(), "en") >= 3.0


@lru_cache(maxsize=1)
def _skeletons() -> set:
    """Kerangka konsonan kata yang dikenal, untuk mengenali singkatan seperti "smg" -> semoga."""
    ws = _stemmer()[1] | lexicon()["slang"] | lexicon()["formal_extra"]
    return {re.sub("[aiueo]", "", w) for w in ws if 3 < len(w) < 10}


def _informal_forms(w: str):
    """Kemungkinan bentuk dasar dari imbuhan cakapan: nyebut->sebut, milih->pilih, ninggalin->tinggal, pedes->pedas."""
    stems = {w}
    for suf in ("nya", "in", "an", "ku", "mu"):
        stems |= {x[:-len(suf)] for x in list(stems) if x.endswith(suf) and len(x) - len(suf) > 2}
    for pre in ("di", "ke", "ber", "ter", "k", "d"):
        stems |= {x[len(pre):] for x in list(stems) if x.startswith(pre) and len(x) - len(pre) > 2}
    for a, bs in (("nge", ("",)), ("ng", ("k", "", "h", "g")), ("ny", ("s", "c")), ("n", ("t",)), ("m", ("p",))):
        stems |= {b + x[len(a):] for x in list(stems) if x.startswith(a) for b in bs}
    out = set()
    for x in stems:
        out.add(x)
        i = x.rfind("e")
        if i > 0:
            y = x[:i] + "a" + x[i + 1:]
            out |= {y, y.replace("e", "a", 1)}
        if x.endswith("o"):
            out |= {x[:-1] + "uh", x[:-1] + "au"}
    return {x for x in out if len(x) > 2}


def is_known(w: str) -> bool:
    lw = w.lower()
    lex = lexicon()["slang"]
    if lw in lex or is_formal(lw):
        return True
    if len(lw) > 3 and len(set(lw)) == 1:
        return True
    parts = lw.split("-")
    if len(parts) > 1 and all(p in ("nya", "in", "an", "nge", "di", "ke", "se", "ter") or is_known(p) for p in parts):
        return True
    for suf in ("nya", "in", "an", "kan", "mu", "ku", "lah"):
        if lw.endswith(suf) and len(lw) - len(suf) > 2 and (lw[:-len(suf)] in lex or is_formal(lw[:-len(suf)])):
            return True
    for pre in ("nge", "di", "ke", "ny", "ng", "se", "ter"):
        rest = lw[len(pre):]
        if lw.startswith(pre) and len(rest) > 2 and (rest in lex or is_formal(rest)):
            return True
    collapsed = re.sub(r"(.)\1+", r"\1", lw)
    if collapsed != lw and (collapsed in lex or is_formal(collapsed)):
        return True
    if is_english(lw):
        return True
    if sum(c in "aiueo" for c in lw) <= (len(lw) - 1) // 4 and any(re.sub("[aiueo]", "", x) in _skeletons() for x in (lw, lw[1:])):
        return True
    return any(x in lex or x in _stemmer()[1] for x in _informal_forms(lw))


def unknown_words(text: str) -> list[str]:
    """Kata yang tidak dikenali. Kata berhuruf besar di tengah kalimat dianggap nama."""
    out = []
    for m in WORD.finditer(text):
        w = m[0]
        start = m.start() == 0 or re.search(r"[.!?]\s*$", text[:m.start()])
        if (w[0].isupper() and not start) or len(w) < 3:
            continue
        if not is_known(w) and w.lower() not in out:
            out.append(w.lower())
    return out


def ambiguous_terms(text: str) -> list[dict]:
    """Slang bermakna ganda beserta makna yang didukung konteks.

    status = 'jelas' bila tepat satu makna didukung petunjuk; selain itu 'belum_pasti'.
    """
    t = f" {norm(text)} "
    res = []
    for e in lexicon()["ambigu"]:
        m = re.search(rf"\b(?:{e['pola']})\b", t)
        if not m:
            continue
        ctx = t[:m.start()] + " " + t[m.end():]
        hits = [s["arti"] for s in e["makna"] if re.search(rf"\b(?:{s['petunjuk']})", ctx)]
        res.append(dict(kata=m[0], arti=[s["arti"] for s in e["makna"]], didukung=hits,
                        status="jelas" if len(hits) == 1 else "belum_pasti"))
    return res


NEG_IN = re.compile(r"\b(?:ng+a?k|g[ak]?k?|en+g+ak|ng+a|kagak|kaga|ogah|bukan|blm|belom|belum|jangan|jgn|tidak|tak|tanpa|tdk|bkn)\b", re.I)
NEG_OUT = re.compile(r"\b(?:tidak|bukan|belum|jangan|tanpa|enggan|tak|mustahil)\b|\btidaklah\b", re.I)


def numbers(s: str) -> list[str]:
    """Angka yang berdiri sendiri; angka penanda ulang ("barang2", "sm2") diabaikan."""
    return sorted(re.findall(r"(?<![A-Za-z\d])\d+", s))


def negated(s: str, pat=NEG_IN) -> bool:
    """Ada penyangkalan di luar pertanyaan ya/tidak ("jadi ikut gak?" bukan penyangkalan)."""
    s = re.sub(r"(?i)g?a?k ketulungan|kesel ga?k tuh|gak sengaja", " ", s)
    return any(pat.search(k) for k in re.split(r"(?<=[.!?,])\s+", s) if not k.endswith("?"))


def guard(src: str, out: str) -> list[dict]:
    """Dugaan masalah makna pada hasil terjemahan. Ini heuristik: menandai untuk diperiksa, bukan memvonis."""
    w = []
    s, o = src.strip(), out.strip()
    if not o:
        return [dict(kode="kosong", pesan="Model tidak menghasilkan terjemahan.")]
    a, b = numbers(s), numbers(o)
    if a != b:
        w.append(dict(kode="angka", pesan=f"Angka berubah: {', '.join(a) or 'tidak ada'} menjadi {', '.join(b) or 'tidak ada'}."))
    if negated(s) and not NEG_OUT.search(o):
        w.append(dict(kode="negasi", pesan="Kalimat asal mengandung penyangkalan, tetapi hasilnya tidak."))
    ns, no = len(s.split()), len(o.split())
    if no > 2.2 * ns + 4:
        w.append(dict(kode="tambahan", pesan="Hasil jauh lebih panjang dari kalimat asal, mungkin ada informasi tambahan."))
    if ns >= 6 and no < 0.45 * ns:
        w.append(dict(kode="hilang", pesan="Hasil jauh lebih pendek dari kalimat asal, mungkin ada informasi yang hilang."))
    quoted = set(re.findall(r'"([^"]+)"', o.lower()))
    left = [x for x in dict.fromkeys(m.lower() for m in WORD.findall(o)) if x in lexicon()["slang_residual"] and not any(x in q for q in quoted)]
    if left:
        w.append(dict(kode="sisa_slang", pesan=f"Masih ada kata tidak baku: {', '.join(left)}."))
    return w
