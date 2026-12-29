import base64
import json

import streamlit as st
import ui
from slangify.config import RESULTS

P = st.session_state["_pages"]


def weave(top, bot, links, w, cls, fs):
    """Kalimat gaul di atas, kalimat baku di bawah; garis menunjukkan kata mana menjadi apa. Token = (x, teks, titik garis)."""
    h, css = 190, "path{fill:none;stroke:#6F79C9;stroke-width:2.5;stroke-linecap:round}.k{stroke:#A583FF;stroke-width:5}"
    css += "@media (prefers-reduced-motion:no-preference){path{stroke-dasharray:900;animation:d 1.1s ease-out both}@keyframes d{from{stroke-dashoffset:900}to{stroke-dashoffset:0}}}"
    paths = "".join(f'<path class="{"k" if key else ""}" d="M{top[a][2]} 4 C{top[a][2]} {h * .55},{bot[b][2]} {h * .45},{bot[b][2]} {h - 4}"/>' for a, b, key in links)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><style>{css}</style>{paths}</svg>'
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    row = lambda ts, c: f'<div class="row {c}" style="font-size:{100 * fs / w:.2f}cqw">' + "".join(f'<span style="left:{100 * x / w:.2f}%">{t}</span>' for x, t, _ in ts) + "</div>"  # noqa: E731
    return f'<div class="weave {cls}">{row(top, "top")}<img src="{src}" alt="">{row(bot, "bot")}</div>'


big = weave([(0, "Gue", 28), (190, "lagi", 216), (400, "gabut", 440), (640, "parah nih", 700)],
            [(0, "Saya", 32), (112, "sedang", 160), (246, "sangat", 290), (370, "bosan karena tidak ada kegiatan.", 410)],
            [(0, 0, 0), (1, 1, 0), (2, 3, 1), (3, 2, 0)], 860, "big", 28)
small = weave([(0, "Gue", 20), (84, "lagi", 102), (166, "gabut", 194), (276, "parah", 304)],
              [(0, "Saya", 22), (72, "sedang", 104), (166, "sangat", 196), (262, "bosan …", 290)],
              [(0, 0, 0), (1, 1, 0), (2, 3, 1), (3, 2, 0)], 344, "small", 21)
ui.md(f"""<section class="hero"><h1>Bahasa tongkrongan, jadi bahasa baku.</h1>
<p>Slangify membaca seluruh kalimat, bukan mengganti kata satu per satu. Modelnya berjalan di komputermu, jadi isi obrolan tidak dikirim ke mana pun.</p>
{big}{small}</section>""")
a, b, _ = st.columns([1.1, 1.1, 2], vertical_alignment="center")
with a.container(key="cta"):
    if st.button("Mulai menerjemahkan", type="primary", width="stretch"):
        st.switch_page(P["work"])
if b.button("Lihat perbandingan model", width="stretch"):
    st.switch_page(P["cmp"])

st.write("")
st.header("Satu kata, tiga makna", anchor=False)
ui.md("""<p class="lead">Kamus akan menerjemahkan “gas” dengan cara yang sama di mana pun. Dataset Slangify mengajari model membaca kata di sekitarnya, dan aplikasinya memberi tahu kalau konteksnya belum cukup.</p>
<div class="senses">
<div><span><b>Gas</b>, kita berangkat sekarang!</span><span>Ayo, kita berangkat sekarang!</span><span>ajakan</span></div>
<div><span><b>Gas</b> di dapur abis, tolong beliin ya.</span><span>Gas di dapur habis, tolong belikan.</span><span>bahan bakar</span></div>
<div><span>Injek <b>gasnya</b> pelan-pelan, jalannya licin.</span><span>Injak pedal gasnya pelan-pelan, jalannya licin.</span><span>pedal kendaraan</span></div>
</div><p class="lead" style="margin-top:0;font-size:.95rem">Contoh diambil dari dataset, bukan keluaran model.</p>""")

s = json.loads((ui.ROOT / "data/processed/stats.json").read_text(encoding="utf-8"))
total = f"{s['total']:,}".replace(",", ".")
ri = RESULTS / "run_info.json"
trained = ri.exists() and not json.loads(ri.read_text(encoding="utf-8")).get("uji_asap")
qlora = "Fine-tuning QLoRA" if trained else "Siap dilatih dengan QLoRA"
st.header("Yang ada di dalamnya", anchor=False)
ui.md(f"""<div class="facts">
<div><strong>{total} pasangan kalimat</strong><span>{s['asal']['tulisan']} ditulis satu per satu, sisanya turunan untuk latihan</span></div>
<div><strong>{qlora}</strong><span>di atas Qwen 2.5 1.5B Instruct</span></div>
<div><strong>{s['split']['test']} kalimat uji</strong><span>tidak pernah dilihat model saat latihan</span></div>
<div><strong>Tanpa API berbayar</strong><span>berjalan lokal lewat Ollama</span></div></div>""")
