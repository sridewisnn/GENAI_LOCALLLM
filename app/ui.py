"""Komponen tampilan bersama."""
from __future__ import annotations

import difflib
import html
import sys
from pathlib import Path

import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.backends import BackendError, get_backend  # noqa: E402

BASE_C, FT_C = "#3E9BD6", "#6D3BFF"
KAT = {"percakapan": "Percakapan", "mahasiswa": "Mahasiswa", "medsos": "Media sosial", "singkatan": "Singkatan", "informal": "Informal",
       "campuran": "Indonesia-Inggris", "panjang": "Kalimat panjang", "ambigu": "Slang ambigu", "baku": "Sudah baku", "tak_dikenal": "Kata tak dikenal"}
esc = html.escape


@st.cache_resource(show_spinner=False)
def backend():
    return get_backend()


@st.cache_data(ttl=8, show_spinner=False)
def status() -> dict:
    return backend().status()


def md(s: str):
    st.html(s)


def css():
    st.html(f"<style>{(Path(__file__).with_name('style.css')).read_text(encoding='utf-8')}</style>")


def head(title: str, lead: str):
    st.title(title, anchor=False)
    md(f'<p class="lead">{lead}</p>')


def status_line():
    s = status()
    if s["ok"]:
        md(f'<div class="status"><i></i>Model lokal siap lewat {backend().label}</div>')
    else:
        md(f'<div class="status off"><i></i><span>{esc(s["pesan"])}</span></div>')
    return s


def generate(slang, which, makna=None):
    """Mengembalikan (Result|None, pesan_kesalahan|None)."""
    try:
        return backend().generate(slang, which, makna), None
    except BackendError as e:
        return None, str(e)


def empty(title, body):
    md(f'<div class="empty"><b>{title}</b><br>{body}</div>')


def diff_html(out: str, ref: str | None) -> str:
    """Menandai kata pada hasil yang tidak ada di posisi sepadan pada referensi."""
    if not ref:
        return esc(out)
    a, b = out.split(), ref.split()
    k = lambda w: w.lower().strip('.,!?"')  # noqa: E731
    parts = []
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, [k(x) for x in a], [k(x) for x in b]).get_opcodes():
        seg = esc(" ".join(a[i1:i2]))
        if seg:
            parts.append(seg if op == "equal" else f'<mark class="miss">{seg}</mark>')
    return " ".join(parts)


def style_chart(c, height=None):
    if height:
        c = c.properties(height=height)
    f = "Instrument Sans"
    return (c.properties(background="transparent").configure_view(stroke=None)
            .configure_axis(labelFont=f, titleFont=f, labelColor="#565D80", titleColor="#565D80", labelFontSize=13, titleFontSize=13, titleFontWeight=500,
                            gridColor="#E3E5F3", domain=False, ticks=False, labelPadding=8, labelLimit=220)
            .configure_legend(labelFont=f, titleFont=f, labelFontSize=13, labelColor="#171D3D", title=None, orient="top", symbolType="square"))


def grouped_bars(df, cat, val, fmt=".1f", xtitle="", domain=None, names=("Base", "Fine-tuned"), order=None):
    """df panjang: kolom cat, 'Model', val."""
    y = alt.Y(f"{cat}:N", title=None, sort=order)
    col = alt.Color("Model:N", scale=alt.Scale(domain=list(names), range=[BASE_C, FT_C]))
    base = alt.Chart(df).encode(y=y, x=alt.X(f"{val}:Q", title=xtitle, axis=alt.Axis(tickCount=5), scale=alt.Scale(domain=domain) if domain else alt.Undefined), yOffset=alt.YOffset("Model:N", sort=list(names)),
                                tooltip=[alt.Tooltip(f"{cat}:N", title="Kelompok"), "Model:N", alt.Tooltip(f"{val}:Q", format=fmt, title=xtitle or val)])
    bars = base.mark_bar(height=13, cornerRadiusEnd=4).encode(color=col)
    text = base.mark_text(align="left", dx=5, color="#171D3D", font="Instrument Sans", fontSize=12).encode(text=alt.Text(f"{val}:Q", format=fmt))
    n = df[cat].nunique()
    return style_chart(bars + text, n * 48 + 110)
