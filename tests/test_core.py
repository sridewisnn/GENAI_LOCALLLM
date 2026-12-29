"""pytest -q"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.config import DATA  # noqa: E402
from slangify.metrics import corpus, paired_ci, suspect  # noqa: E402
from slangify.prompts import messages  # noqa: E402
from slangify.textcheck import ambiguous_terms, guard, similarity, unknown_words  # noqa: E402

READ = lambda s: list(csv.DictReader(open(DATA / f"{s}.csv", encoding="utf-8")))  # noqa: E731


def test_dataset_size_and_no_leak():
    tr, va, te = map(READ, ("train", "validation", "test"))
    assert len(tr) + len(va) + len(te) >= 1500
    assert not {r["slang"].lower() for r in tr} & {r["slang"].lower() for r in va + te}
    assert max(similarity(a["slang"], b["slang"]) for a in te for b in tr) < 0.6


def test_hf_dataset_loads():
    from datasets import load_from_disk
    d = load_from_disk(str(DATA / "hf_dataset"))
    assert set(d) == {"train", "validation", "test"} and d["test"][0]["baku"]


def test_ambiguity_needs_context():
    assert ambiguous_terms("Gas dong")[0]["status"] == "belum_pasti"
    a = ambiguous_terms("Gas di dapur abis")[0]
    assert a["status"] == "jelas" and "bahan bakar" in a["didukung"][0]


def test_unknown_words():
    assert unknown_words("Gue lagi zorbi banget") == ["zorbi"]
    assert unknown_words("Gue lagi gabut banget, nongkrong kuy") == []
    assert unknown_words("Gue ketemu Zorbi di kampus") == []  # huruf besar di tengah kalimat = nama


def test_guard():
    code = lambda s, o: {g["kode"] for g in guard(s, o)}  # noqa: E731
    assert "negasi" in code("Gue gak mau ikut", "Saya mau ikut.")
    assert "angka" in code("bayar 50 ribu", "Bayar 15 ribu.")
    assert "sisa_slang" in code("gue laper", "Gue lapar.")
    assert "kosong" in code("gue laper", "")
    assert not guard("Lo jadi ikut gak?", "Apakah kamu jadi ikut?")


def test_reference_passes_guard():
    assert not [r for r in READ("test") if guard(r["slang"], r["baku"])]


def test_metrics():
    assert corpus(["Saya sangat lapar sekali hari ini."], ["Saya sangat lapar sekali hari ini."])["bleu"] > 99
    d, lo, hi = paired_ci([1, 2, 3, 4], [2, 3, 4, 5])
    assert (d, lo, hi) == (1, 1, 1)
    assert "penghilangan" in suspect("gue mau pergi ke pasar besok pagi", "Saya.", "Saya ingin pergi ke pasar besok pagi.", "informal", 5)


def test_prompt_context():
    assert "bermakna" in messages("Gas dong", "gas=ayo")[1]["content"]
    assert messages("Gas dong")[1]["content"] == "Kalimat: Gas dong"
