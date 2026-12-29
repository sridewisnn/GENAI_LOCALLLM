import csv
import json
import random
from datetime import datetime

import pandas as pd
import streamlit as st
import ui
from slangify.config import DATA, RESULTS
from slangify.metrics import ERRORS, per_row

ui.head("Perbandingan", "Model dasar dan Slangify menerima kalimat, instruksi, dan pengaturan yang sama. Keluarannya ditampilkan tanpa disunting.")


@st.cache_data
def test_rows():
    return list(csv.DictReader(open(DATA / "test.csv", encoding="utf-8")))


def read_json(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pair(base, ft, ref=None, sb="", sf=""):
    ui.md(f'<div class="pair"><div><span class="side">Model dasar</span><p>{ui.diff_html(base, ref) or "<i>Tidak ada jawaban</i>"}</p><small>{sb}</small></div>'
          f'<div class="ft"><span class="side">Slangify, hasil fine-tuning</span><p>{ui.diff_html(ft, ref) or "<i>Tidak ada jawaban</i>"}</p><small>{sf}</small></div></div>')


def smoke_note(meta):
    if meta.get("uji_asap"):
        ui.md('<div class="note"><b>Ini hasil uji pipeline, bukan hasil penelitian.</b> Dihasilkan oleh model mini berbobot acak. Jangan dikutip di laporan.</div>')


live, ev, hu = st.tabs(["Bandingkan langsung", "Hasil evaluasi", "Penilaian manusia"])

with live:
    s = ui.status_line()
    mode = st.segmented_control("Sumber kalimat", ["Data uji", "Tulis sendiri"], default="Data uji", required=True)
    ref = None
    if mode == "Data uji":
        rows = test_rows()
        k = st.selectbox("Kategori", list(dict.fromkeys(r["kategori"] for r in rows)), format_func=ui.KAT.get)
        row = st.selectbox("Kalimat", [r for r in rows if r["kategori"] == k], format_func=lambda r: r["slang"])
        text, ref = row["slang"], row["baku"]
    else:
        text = st.text_area("Kalimat gaul", max_chars=600, height=90, placeholder="Tulis kalimat yang ingin dibandingkan").strip()
    if st.button("Bandingkan", type="primary", disabled=not (s["base"] and s["ft"] and text)):
        with st.spinner("Menjalankan kedua model bergantian…"):
            (b, e1), (f, e2) = ui.generate(text, "base"), ui.generate(text, "ft")
        st.session_state.cmp = dict(text=text, ref=ref, b=b.text if b else "", f=f.text if f else "", sb=b.seconds if b else 0, sf=f.seconds if f else 0, err=[x for x in (e1, e2) if x])
    c = st.session_state.get("cmp")
    if c and c["text"] == text:
        for e in dict.fromkeys(c["err"]):
            st.warning(e)
        sc = [f", chrF {x['chrf']:.1f}" for x in per_row([c["b"], c["f"]], [c["ref"]] * 2)] if c["ref"] else ["", ""]
        pair(c["b"], c["f"], c["ref"], f"{c['sb']:.1f} detik{sc[0]}", f"{c['sf']:.1f} detik{sc[1]}")
    if ref:
        ui.md(f'<div class="ref"><span class="side">Target referensi</span><p>{ui.esc(ref)}</p></div>')
        st.caption("Kata berlatar jingga pada hasil berbeda dari referensi. Berbeda tidak selalu salah: satu kalimat bisa punya beberapa bentuk baku.")

with ev:
    m = read_json("metrics.json")
    if not m:
        ui.empty("Belum ada hasil evaluasi", "Angka baru muncul setelah model dilatih dan diuji.<br>1. Latih model lewat notebook di Google Colab.<br>2. Jalankan <code>python scripts/predict.py</code>.<br>3. Jalankan <code>python scripts/evaluate.py</code>, lalu muat ulang halaman ini.")
    else:
        smoke_note(m["meta"])
        d = m["selisih"]["chrf"]
        verdict = "lebih tinggi" if d["bawah"] > 0 else "lebih rendah" if d["atas"] < 0 else "belum terbukti berbeda"
        st.header(f"chrF Slangify {verdict} dibanding model dasar", anchor=False)
        ui.md(f'<p class="lead">Selisih rata-rata per kalimat {d["rata"]:+.1f} poin, selang kepercayaan 95% dari {d["bawah"]:+.1f} sampai {d["atas"]:+.1f}, pada {m["jumlah"]} kalimat uji.</p>')
        lab = {"bleu": "BLEU", "chrf": "chrF", "rougeL": "ROUGE-L", "semantik": "Kemiripan makna"}
        nm = {"salin": "Menyalin input", "base": "Base", "ft": "Fine-tuned"}
        df = pd.DataFrame([dict(Metrik=lab[k], Model=nm[mod], Nilai=v) for mod in ("base", "ft") for k, v in m["korpus"][mod].items()])
        st.altair_chart(ui.grouped_bars(df, "Metrik", "Nilai", xtitle="Skor, 0 sampai 100", domain=[0, 100], order=list(lab.values())))
        st.dataframe(pd.DataFrame({nm[k]: {lab[a]: round(b, 2) for a, b in v.items()} for k, v in m["korpus"].items()}).T, width="stretch")
        st.caption("Baris “Menyalin input” adalah skor jika kalimat gaul tidak diubah sama sekali. Model baru berguna kalau melampauinya." + ("" if m["semantik"] else " Kemiripan makna belum dihitung: jalankan evaluate.py dengan koneksi internet."))
        st.header("Per kategori", anchor=False)
        df = pd.DataFrame([dict(Kategori=f"{ui.KAT[k]} ({v['jumlah']})", Model=nm[x], chrF=v[x]) for k, v in m["kategori"].items() for x in ("base", "ft")])
        st.altair_chart(ui.grouped_bars(df, "Kategori", "chrF", xtitle="chrF rata-rata per kalimat (jumlah kalimat dalam kurung)", domain=[0, 100]))
        st.header("Dugaan kesalahan", anchor=False)
        ui.md('<p class="lead">Ditandai otomatis oleh aturan sederhana untuk membantu memilih kalimat yang perlu diperiksa. Jumlah kesalahan yang sah berasal dari penilaian manusia.</p>')
        df = pd.DataFrame([dict(Jenis=v, Model=nm[x], Jumlah=m["dugaan"][x].get(k, 0)) for k, v in ERRORS.items() for x in ("base", "ft")])
        st.altair_chart(ui.grouped_bars(df, "Jenis", "Jumlah", fmt=".0f", xtitle="Kalimat yang ditandai", order=list(ERRORS.values())))
        st.header("Telusuri keluaran", anchor=False)
        pr = pd.read_csv(RESULTS / "per_row.csv", keep_default_na=False)
        pr["selisih"] = pr.ft_chrf - pr.base_chrf
        o1, o2 = st.columns(2)
        kat = o1.selectbox("Kategori", ["Semua", *pr.kategori.unique()], format_func=lambda k: ui.KAT.get(k, k), key="evk")
        urut = o2.selectbox("Urutkan", ["Slangify paling kalah", "Slangify paling unggul", "Skor Slangify terendah"])
        q = pr if kat == "Semua" else pr[pr.kategori == kat]
        q = q.sort_values({"Slangify paling kalah": "selisih", "Slangify paling unggul": "selisih", "Skor Slangify terendah": "ft_chrf"}[urut], ascending=urut != "Slangify paling unggul")
        for r in q.head(8).itertuples():
            ui.md(f'<div style="margin-top:1rem"><b>{ui.esc(r.slang)}</b></div>')
            t = lambda x: ", diduga " + ", ".join(ERRORS[e].lower() for e in x.split("|")) if x else ""  # noqa: E731
            pair(str(r.base), str(r.ft), r.referensi, f"chrF {r.base_chrf:.1f}{t(r.base_dugaan)}", f"chrF {r.ft_chrf:.1f}{t(r.ft_dugaan)}")
            ui.md(f'<div class="ref"><span class="side">Target referensi</span><p>{ui.esc(r.referensi)}</p></div>')
        st.download_button("Unduh semua hasil (CSV)", (RESULTS / "per_row.csv").read_bytes(), "slangify_per_kalimat.csv", "text/csv")

with hu:
    f, meta = RESULTS / "predictions.csv", read_json("predictions_meta.json")
    H = RESULTS / "human_eval.csv"
    if not f.exists():
        ui.empty("Belum ada keluaran untuk dinilai", "Jalankan <code>python scripts/predict.py</code> setelah training selesai. Penilai lalu memberi skor tanpa tahu keluaran mana milik model yang mana.")
    else:
        smoke_note(meta or {})
        preds = list(csv.DictReader(open(f, encoding="utf-8")))
        done = pd.read_csv(H, dtype={"kesalahan": str}, keep_default_na=False) if H.exists() else pd.DataFrame(columns=["penilai", "id"])
        ui.md('<p class="lead">Identitas model disembunyikan dan urutannya diacak untuk tiap kalimat. Sebaiknya minimal tiga penilai menilai kalimat yang sama.</p>')
        who = st.text_input("Nama penilai", max_chars=40).strip()
        if who:
            order = preds[:]
            random.Random(42).shuffle(order)  # urutan sama bagi semua penilai, supaya kalimatnya beririsan
            mine = set(done[done.penilai == who].id)
            left = [r for r in order if r["id"] not in mine]
            st.progress(len(mine) / len(preds), f"{len(mine)} dari {len(preds)} kalimat dinilai")
            if not left:
                st.success("Semua kalimat sudah kamu nilai. Terima kasih.")
            else:
                r = left[0]
                ab = ["base", "ft"]
                random.Random(f"{who}|{r['id']}").shuffle(ab)
                ui.md(f'<div class="ref"><span class="side">Kalimat gaul</span><p>{ui.esc(r["slang"])}</p><span class="side">Target referensi</span><p>{ui.esc(r["referensi"])}</p></div>')
                with st.form(f"h{r['id']}"):
                    rec = {}
                    for col, name, mod in zip(st.columns(2), "AB", ab):
                        with col:
                            ui.md(f'<div class="side">Hasil {name}</div><p style="font-size:1.1rem;line-height:1.55;overflow-wrap:anywhere">{ui.esc(r[mod]) or "<i>Tidak ada jawaban</i>"}</p>')
                            rec[mod] = dict(makna=st.radio("Makna terjaga", range(1, 6), horizontal=True, index=None, key=f"m{name}{r['id']}", help="1 = makna berubah total, 5 = makna sama persis"),
                                            baku=st.radio("Kebakuan dan tata bahasa", range(1, 6), horizontal=True, index=None, key=f"b{name}{r['id']}", help="1 = tidak baku, 5 = sepenuhnya baku"),
                                            salah=st.multiselect("Kesalahan yang ditemukan", ERRORS, format_func=ERRORS.get, key=f"e{name}{r['id']}", placeholder="Tidak ada"))
                    if st.form_submit_button("Simpan penilaian", type="primary"):
                        if any(v["makna"] is None or v["baku"] is None for v in rec.values()):
                            st.error("Isi skor makna dan kebakuan untuk kedua hasil dahulu.")
                        else:
                            new = not H.exists()
                            with open(H, "a", newline="", encoding="utf-8") as g:
                                w = csv.writer(g)
                                if new:
                                    w.writerow(["waktu", "penilai", "id", "model", "makna", "baku", "kesalahan"])
                                w.writerows([datetime.now().isoformat(timespec="seconds"), who, r["id"], k, v["makna"], v["baku"], "|".join(v["salah"])] for k, v in rec.items())
                            st.rerun()
        if len(done):
            st.header("Rekap penilaian", anchor=False)
            nm = {"base": "Base", "ft": "Fine-tuned"}
            g = done.assign(Model=done.model.map(nm)).groupby("Model")[["makna", "baku"]].mean().rename(columns={"makna": "Makna terjaga", "baku": "Kebakuan"})
            st.altair_chart(ui.grouped_bars(g.reset_index().melt("Model", var_name="Aspek", value_name="Skor"), "Aspek", "Skor", fmt=".2f", xtitle="Rata-rata, skala 1 sampai 5", domain=[0, 5]))
            e = done.assign(Model=done.model.map(nm), k=done.kesalahan.str.split("|")).explode("k")
            e = e[e.k != ""].groupby(["k", "Model"]).size().unstack(fill_value=0).rename(index=ERRORS)
            st.caption(f"{done.penilai.nunique()} penilai, {done.id.nunique()} kalimat.")
            if len(e):
                st.dataframe(e.rename_axis("Kesalahan yang ditemukan"), width="stretch")
            st.download_button("Unduh penilaian (CSV)", H.read_bytes(), "penilaian_manusia.csv", "text/csv")
