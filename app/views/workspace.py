import streamlit as st
import ui
from slangify import history
from slangify.textcheck import ambiguous_terms, guard, unknown_words

EX = ["Gue lagi gabut parah nih, nongkrong kuy", "bsk jd ngumpul jm brp? gw otw dr kosan", "Gas dong", "Honestly gue capek banget sama kerjaan ini", "Dia tuh orangnya zorbi banget"]
LIMIT = 600
ss = st.session_state
ss.setdefault("src", "")
ss.setdefault("res", None)


def pick():
    if ss.ex:
        ss.src, ss.res, ss.ex = ss.ex, None, None


ui.head("Terjemahkan", "Tulis kalimat gaul, dapatkan versi bakunya. Kalau ada kata yang maknanya belum pasti, kamu akan diberi tahu.")
c1, c2 = st.columns([3, 2], vertical_alignment="center")
with c1:
    s = ui.status_line()
with c2.container(key="pick"):
    which = st.segmented_control("Model", ["ft", "base"], default="ft", required=True, format_func={"ft": "Slangify", "base": "Model dasar"}.get, label_visibility="collapsed")


def run(makna=None):
    text = ss.src.strip()
    if not text:
        ss.res = dict(err="Tulis kalimatnya dahulu di kolom kiri.")
        return
    with st.spinner("Menerjemahkan…"):
        r, err = ui.generate(text, which, makna)
    if err:
        ss.res = dict(err=err)
        return
    ss.res = dict(src=text, out=r.text, sec=r.seconds, which=which, makna=makna, warn=guard(text, r.text))
    if r.text:
        history.add(text, r.text, which, makna, r.seconds)


with st.container(key="desk"):
    L, R = st.columns(2, gap="medium")
    with L:
        ui.md('<div class="side">Bahasa gaul</div>')
        st.text_area("Kalimat gaul", key="src", height=190, max_chars=LIMIT, placeholder="Tulis atau tempel kalimat di sini", label_visibility="collapsed")
        go = st.button("Terjemahkan", type="primary", disabled=not s.get(which))
    if go:
        run()
    if ss.pop("redo", None) is not None:
        run(ss.pop("redo_makna", None))
    with R, st.container(key="out"):
        ui.md('<div class="side">Bahasa Indonesia baku</div>')
        r = ss.res
        if not r:
            idle = "Hasil terjemahan muncul di sini." if s.get(which) else "Model belum terpasang, jadi belum ada terjemahan. Pemeriksaan kata di bawah tetap berjalan tanpa model."
            ui.md(f'<p class="idle">{idle}</p>')
        elif r.get("err"):
            ui.md(f'<p class="idle">{ui.esc(r["err"])}</p>')
        else:
            ui.md(f'<p class="res">{ui.esc(r["out"]) or "<i>Model tidak menghasilkan jawaban.</i>"}</p>')
            nama = "Slangify" if r["which"] == "ft" else "Model dasar"
            ui.md(f'<div class="side" style="font-weight:400">{nama}, {r["sec"]:.1f} detik</div>')
            if r["out"]:
                with st.popover("Salin teks"):
                    st.code(r["out"], language=None, wrap_lines=True)

st.pills("Coba contoh", EX, key="ex", on_change=pick)

text = ss.src.strip()
if text:
    amb, unk = ambiguous_terms(text), unknown_words(text)
    todo = [a for a in amb if a["status"] == "belum_pasti"]
    st.header("Catatan makna", anchor=False)
    if r and r.get("warn"):
        for w in r["warn"]:
            ui.md(f'<div class="note"><b>Periksa hasilnya.</b> {ui.esc(w["pesan"])}</div>')
    for w in unk:
        ui.md(f'<div class="note"><b>“{ui.esc(w)}”</b> tidak dikenali. Artinya belum dapat dipastikan, jadi jangan langsung percaya pada terjemahan kata ini.</div>')
    for i, a in enumerate(todo):
        ui.md(f'<div class="note"><b>“{ui.esc(a["kata"])}”</b> punya beberapa makna dan konteksnya belum cukup. Pilih yang kamu maksud, lalu terjemahkan ulang.</div>')
        x, y = st.columns([4, 1], vertical_alignment="bottom")
        m = x.pills(f"Makna “{a['kata']}”", a["arti"], key=f"m{i}{a['kata']}", label_visibility="collapsed")
        if y.button("Terjemahkan ulang", key=f"b{i}{a['kata']}", disabled=not (m and s.get(which)), width="stretch"):
            ss.redo, ss.redo_makna = True, f"{a['kata']}={m}"
            st.rerun()
    for a in amb:
        if a["status"] == "jelas":
            ui.md(f'<div class="ok">“{ui.esc(a["kata"])}” terbaca sebagai <b>{ui.esc(a["didukung"][0])}</b> dari kata di sekitarnya.</div>')
    if not (amb or unk or (r and r.get("warn"))):
        ui.md('<div class="ok">Tidak ada kata ambigu atau tak dikenal yang terdeteksi.</div>')
    st.caption("Catatan ini berasal dari pemeriksaan kata otomatis dan bisa luput. Terjemahannya sendiri sepenuhnya dari model bahasa.")
