import json

import altair as alt
import pandas as pd
import streamlit as st
import ui
from slangify.config import RESULTS, load

ui.head("Tentang model", "Apa yang dilatih, dengan data apa, dan di mana batasnya.")
ui.status_line()
c, g = load("train.yaml"), load("inference.yaml")
lo, tr = c["lora"], c["training"]
st.header("Konfigurasi", anchor=False)
ui.md('<div class="facts">' + "".join(f"<div><span>{a}</span><strong>{b}</strong></div>" for a, b in [
    ("Model dasar", c["model_name"].split("/")[-1]), ("Metode", "QLoRA 4-bit NF4"), ("LoRA", f"r {lo['r']}, alpha {lo['lora_alpha']}, dropout {lo['lora_dropout']}"),
    ("Laju pembelajaran", tr["learning_rate"]), ("Epoch maksimum", tr["num_train_epochs"]), ("Batch efektif", tr["per_device_train_batch_size"] * tr["gradient_accumulation_steps"]),
    ("Inferensi", "Greedy, temperature 0"), ("Seed", c["seed"])]) + "</div>")

st.header("Proses training", anchor=False)
p = RESULTS / "log_history.json"
if not p.exists():
    ui.empty("Belum ada catatan training", "Setelah training di Colab, salin <code>log_history.json</code> dan <code>run_info.json</code> dari folder keluaran ke <code>results/</code>. Kurva loss akan tampil di sini.")
else:
    info = json.loads((RESULTS / "run_info.json").read_text(encoding="utf-8")) if (RESULTS / "run_info.json").exists() else {}
    if info.get("uji_asap"):
        ui.md('<div class="note"><b>Catatan ini berasal dari uji pipeline</b> dengan model mini berbobot acak, bukan training Slangify.</div>')
    h = json.loads(p.read_text())
    df = pd.DataFrame([dict(Langkah=x.get("step", 0), Loss=float(x[k]), Jenis=n) for x in h for k, n in (("loss", "Train"), ("eval_loss", "Validasi")) if k in x]).drop_duplicates(["Langkah", "Jenis"])
    ch = alt.Chart(df).encode(x=alt.X("Langkah:Q", title="Langkah optimasi"), y=alt.Y("Loss:Q", scale=alt.Scale(zero=False)),
                              color=alt.Color("Jenis:N", scale=alt.Scale(domain=["Train", "Validasi"], range=[ui.BASE_C, ui.FT_C])), tooltip=["Jenis", "Langkah", alt.Tooltip("Loss:Q", format=".4f")])
    st.altair_chart(ui.style_chart(ch.mark_line(strokeWidth=2) + ch.mark_circle(size=70, opacity=1), 300))
    if info:
        st.caption(f"{info['model']}, {info['langkah']} langkah, {info['detik'] / 60:.0f} menit di {info['gpu'] or 'CPU'}. Val loss {info['val_loss_awal']:.3f} menjadi {info['val_loss_akhir']:.3f}.")

s = json.loads((ui.ROOT / "data/processed/stats.json").read_text(encoding="utf-8"))
st.header("Dataset", anchor=False)
ui.md(f'<p class="lead">{s["total"]} pasangan: {s["split"]["train"]} untuk latihan, {s["split"]["validation"]} validasi, {s["split"]["test"]} uji. Data validasi dan uji seluruhnya kalimat yang ditulis satu per satu dan tidak punya kembaran di data latihan. Pemeriksaan otomatis sudah lolos, tetapi maknanya <b>belum ditinjau penutur manusia</b>.</p>')
df = pd.DataFrame([dict(Kategori=ui.KAT[k], Jumlah=v) for k, v in s["kategori"].items()])
b = alt.Chart(df).encode(y=alt.Y("Kategori:N", sort="-x", title=None), x=alt.X("Jumlah:Q", title="Pasangan kalimat", axis=alt.Axis(tickCount=6)), tooltip=["Kategori", "Jumlah"])
st.altair_chart(ui.style_chart(b.mark_bar(height=16, cornerRadiusEnd=4, color=ui.FT_C) + b.mark_text(align="left", dx=5, color="#171D3D").encode(text="Jumlah:Q"), 330))

st.header("Batasan", anchor=False)
st.markdown("""
- Slang berubah cepat. Kata yang muncul setelah data ini dibuat bisa disalahartikan, dan pendeteksi kata tak dikenal tidak menangkap semuanya.
- Data berpusat pada ragam gaul Jakarta. Campuran bahasa daerah hampir tidak terwakili.
- Kata seruan seperti “anjir”, “sih”, dan “deh” tidak punya padanan baku, jadi nuansanya bisa hilang.
- Pilihan sapaan diseragamkan: “gue” menjadi “saya”, “lo” menjadi “kamu”.
- Untuk dokumen resmi, hukum, atau medis, hasilnya tetap harus diperiksa manusia.
""")
