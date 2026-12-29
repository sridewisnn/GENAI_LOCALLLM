"""Menguji halaman dengan backend tiruan yang mengembalikan teks tetap. Tidak menguji mutu terjemahan."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import ui  # noqa: E402
from slangify import history  # noqa: E402
from slangify.backends import BackendError, Result  # noqa: E402


class Fake:
    label = "Tiruan"
    calls = []

    def __init__(self, ok=True, fail=False):
        self.ok, self.fail = ok, fail

    def status(self):
        return dict(ok=self.ok, base=self.ok, ft=self.ok, pesan="" if self.ok else "Model belum terpasang.")

    def generate(self, s, which, makna=None):
        Fake.calls.append((s, which, makna))
        if self.fail:
            raise BackendError("Ollama mati.")
        return Result(f"Hasil {which}.", 0.1)


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "DB", tmp_path / "h.db")

    def make(page, **k):
        Fake.calls = []
        f = Fake(**k)
        monkeypatch.setattr(ui, "backend", lambda: f)
        monkeypatch.setattr(ui, "status", f.status)
        at = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
        return at.switch_page(f"views/{page}.py").run() if page != "landing" else at
    return make


@pytest.mark.parametrize("page", ["landing", "workspace", "comparison", "history", "about"])
@pytest.mark.parametrize("ok", [True, False])
def test_pages_render(app, page, ok):
    assert not app(page, ok=ok).exception


def btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_translate_saves_history(app):
    at = app("workspace")
    at.text_area[0].set_value("Gue laper").run()
    btn(at, "Terjemahkan").click().run()
    assert not at.exception and Fake.calls == [("Gue laper", "ft", None)]
    assert history.search()[0]["baku"] == "Hasil ft."


def test_choose_meaning_is_sent(app):
    at = app("workspace")
    at.text_area[0].set_value("Gas dong").run()
    p = next(x for x in at.button_group if "ajakan segera melakukan" in x.options)
    p.set_value("ajakan segera melakukan").run()
    btn(at, "Terjemahkan ulang").click().run()
    assert not at.exception and Fake.calls[-1] == ("Gas dong", "ft", "gas=ajakan segera melakukan")


def test_backend_error_is_shown_not_raised(app):
    at = app("workspace", fail=True)
    at.text_area[0].set_value("Gue laper").run()
    btn(at, "Terjemahkan").click().run()
    assert not at.exception and history.search() == []


def test_compare_same_input(app):
    at = app("comparison")
    btn(at, "Bandingkan").click().run()
    assert not at.exception
    (s1, a, m1), (s2, b, m2) = Fake.calls
    assert s1 == s2 and m1 == m2 and [a, b] == ["base", "ft"]
