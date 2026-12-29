"""Slangify. Jalankan dari folder proyek:  streamlit run app/main.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import ui  # noqa: E402

st.set_page_config(page_title="Slangify", page_icon=str(Path(__file__).parent / "static/mark.svg"), layout="wide", initial_sidebar_state="collapsed")
P = {k: st.Page(f"views/{f}.py", title=t, default=k == "home", url_path=None if k == "home" else u) for k, f, t, u in (
    ("home", "landing", "Beranda", ""), ("work", "workspace", "Terjemahkan", "terjemahkan"), ("cmp", "comparison", "Perbandingan", "perbandingan"),
    ("hist", "history", "Riwayat", "riwayat"), ("about", "about", "Tentang model", "tentang"))}
st.session_state["_pages"] = P
S = Path(__file__).parent / "static"
st.logo(str(S / "logo.svg"), icon_image=str(S / "logo.svg"), size="large")
nav = st.navigation(list(P.values()), position="top")
ui.css()
nav.run()
