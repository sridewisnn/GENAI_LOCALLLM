import csv
import io

import streamlit as st
import ui
from slangify import history

ui.head("Riwayat", "Terjemahan yang pernah kamu buat. Disimpan di komputer ini saja.")
P = st.session_state["_pages"]
nm = {"ft": "Slangify", "base": "Model dasar"}
if not history.search(limit=1):
    ui.empty("Riwayat masih kosong", "Terjemahan pertamamu akan muncul di sini.")
    if st.button("Mulai menerjemahkan", type="primary"):
        st.switch_page(P["work"])
    st.stop()

a, b = st.columns([3, 1], vertical_alignment="bottom")
q = a.text_input("Cari", placeholder="Cari kata dalam kalimat gaul atau baku")
f = b.selectbox("Model", [None, "ft", "base"], format_func=lambda x: nm.get(x, "Semua"))
rows = history.search(q.strip(), f)


@st.dialog("Hapus semua riwayat?")
def wipe():
    st.write("Semua terjemahan yang tersimpan di komputer ini akan dihapus dan tidak bisa dikembalikan.")
    if st.button("Hapus semua", type="primary"):
        history.delete()
        st.rerun()


if not rows:
    ui.empty("Tidak ada yang cocok", "Coba kata lain atau pilih semua model.")
for r in rows[:100]:
    with st.container(border=True):
        x, y, z = st.columns([8, 1.6, 1.2], vertical_alignment="center")
        with x:
            k = f", dengan makna {ui.esc(r['konteks'].replace('=', ' = '))}" if r["konteks"] else ""
            ui.md(f'<div class="hist"><div class="a">{ui.esc(r["slang"])}</div><div class="b">{ui.esc(r["baku"])}</div><small>{r["waktu"].replace("T", " pukul ")[:-3]}, {nm.get(r["model"])}{k}</small></div>')
        if y.button("Pakai lagi", key=f"u{r['id']}", width="stretch"):
            st.session_state.src, st.session_state.res = r["slang"], None
            st.switch_page(P["work"])
        if z.button("Hapus", key=f"d{r['id']}", width="stretch"):
            history.delete(r["id"])
            st.rerun()
if len(rows) > 100:
    st.caption(f"Menampilkan 100 terbaru dari {len(rows)}. Unduh CSV untuk melihat semuanya.")
if rows:
    buf = io.StringIO()
    w = csv.DictWriter(buf, history.COLS)
    w.writeheader()
    w.writerows(rows)
    c, d, _ = st.columns([1.2, 1.4, 3])
    c.download_button("Unduh CSV", buf.getvalue().encode("utf-8-sig"), "riwayat_slangify.csv", "text/csv", width="stretch")
    if d.button("Hapus semua riwayat", width="stretch"):
        wipe()
