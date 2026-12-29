"""Membangun dataset Slangify dari sumber teks -> CSV, JSONL, dan Hugging Face Dataset.

Tiga asal data (kolom `asal`):
  tulisan  : pasangan yang ditulis satu per satu (data/source/*.txt)
  kerangka : kalimat dari kerangka bertipe (slot slang & baku selalu diisi berpasangan)
  variasi  : ejaan/singkatan lain dari pasangan `tulisan`, target sama. HANYA untuk train.

Val dan test hanya berisi `tulisan`, supaya skor tidak ditopang pola kerangka.
Jalankan:  python scripts/build_dataset.py
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.textcheck import WORD, norm, similarity  # noqa: E402

SEED = 42
SRC, OUT = ROOT / "data/source", ROOT / "data/processed"
PER_FRAME = 28
TEST_FRAC, VAL_FRAC = 0.18, 0.10
NEAR_DUP = 0.60  # kemiripan n-gram karakter; di atas ini dianggap satu keluarga
COLS = ["id", "slang", "baku", "kategori", "asal", "grup", "makna", "split", "status_tinjauan"]

# ------------------------------------------------------------------ slot bertipe
S = {
    "tempat": [("kampus", "kampus"), ("perpus", "perpustakaan"), ("kosan", "rumah indekos"), ("mall", "pusat perbelanjaan"),
               ("warkop", "warung kopi"), ("bengkel", "bengkel"), ("stasiun", "stasiun"), ("gym", "pusat kebugaran"),
               ("bandara", "bandara"), ("rumah temen", "rumah teman"), ("kantor", "kantor"), ("alun-alun", "alun-alun")],
    "orang": [("nyokap", "ibu"), ("bokap", "ayah"), ("abang gue", "kakak laki-laki saya"), ("adek gue", "adik saya"),
              ("temen gue", "teman saya"), ("sepupu gue", "sepupu saya"), ("dosen gue", "dosen saya"), ("bos gue", "atasan saya"),
              ("tetangga gue", "tetangga saya"), ("pacar gue", "pacar saya"), ("si Andi", "Andi"), ("si Rara", "Rara"),
              ("temen kosan gue", "teman indekos saya"), ("kakak gue", "kakak saya")],
    "aksi": [("nugas", "mengerjakan tugas"), ("nongkrong", "berkumpul bersama teman"), ("mabar", "bermain gim bersama"),
             ("rebahan", "berbaring santai"), ("masak", "memasak"), ("nyuci baju", "mencuci baju"), ("nonton film", "menonton film"),
             ("beresin kamar", "membereskan kamar"), ("bikin konten", "membuat konten"), ("olahraga", "berolahraga"),
             ("jajan bakso", "membeli bakso"), ("nyari kerja", "mencari pekerjaan"), ("ngerjain skripsi", "mengerjakan skripsi"),
             ("nyervis motor", "menyervis sepeda motor"), ("ngevlog", "membuat video blog"), ("ngopi", "minum kopi"),
             ("belanja online", "berbelanja daring"), ("nyetrika", "menyetrika"), ("main futsal", "bermain futsal"),
             ("nge-gym", "berolahraga di pusat kebugaran")],
    "aksi_bareng": [("nugas", "mengerjakan tugas"), ("nongkrong", "berkumpul bersama teman"), ("mabar", "bermain gim bersama"),
             ("masak", "memasak"), ("nonton film", "menonton film"), ("olahraga", "berolahraga"), ("jajan bakso", "membeli bakso"),
             ("ngopi", "minum kopi"), ("main futsal", "bermain futsal"), ("nge-gym", "berolahraga di pusat kebugaran"), ("karaokean", "berkaraoke")],
    "aksi_luar": [("nugas", "mengerjakan tugas"), ("nongkrong", "berkumpul bersama teman"), ("mabar", "bermain gim bersama"),
             ("bikin konten", "membuat konten"), ("ngevlog", "membuat video blog"), ("ngerjain skripsi", "mengerjakan skripsi"), ("nyari sarapan", "mencari sarapan")],
    "aksi_rumah": [("rebahan", "berbaring santai"), ("masak", "memasak"), ("nyuci baju", "mencuci baju"), ("nyetrika", "menyetrika"),
             ("beresin kamar", "membereskan kamar"), ("ngopi", "minum kopi"), ("nyarap", "sarapan"), ("nyapu", "menyapu")],
    "aksi_konten": [("masak", "memasak"), ("olahraga", "berolahraga"), ("main futsal", "bermain futsal"), ("beresin kamar", "membereskan kamar"),
             ("nyervis motor", "menyervis sepeda motor"), ("main gitar", "bermain gitar"), ("joget", "berjoget")],
    "tempat_rapat": [("kampus", "kampus"), ("perpus", "perpustakaan"), ("kosan gue", "rumah indekos saya"), ("kantor", "kantor"),
             ("warkop", "warung kopi"), ("rumah temen", "rumah teman"), ("kantin", "kantin"), ("sekre", "sekretariat")],
    "jam_pagi": [("jam satu", "pukul satu"), ("jam 2", "pukul 2"), ("jam tiga", "pukul tiga"), ("jam 4", "pukul 4"), ("jam setengah lima", "pukul setengah lima")],
    "harga_kecil": [("goceng", "lima ribu"), ("ceban", "sepuluh ribu"), ("noban", "dua puluh ribu"), ("15 ribu", "15 ribu"), ("dua belas ribu", "dua belas ribu"), ("gocap", "lima puluh ribu")],
    "benda": [("HP", "ponsel"), ("motor", "sepeda motor"), ("laptop", "laptop"), ("sepatu", "sepatu"), ("jaket", "jaket"),
              ("kamera", "kamera"), ("tas", "tas"), ("jam tangan", "jam tangan"), ("kipas angin", "kipas angin"),
              ("sepeda", "sepeda"), ("printer", "pencetak"), ("helm", "helm")],
    "lampau": [("kemaren", "kemarin"), ("tadi pagi", "tadi pagi"), ("semalem", "semalam"), ("minggu lalu", "minggu lalu"),
               ("tadi siang", "tadi siang"), ("bulan lalu", "bulan lalu"), ("dua hari lalu", "dua hari yang lalu")],
    "nanti": [("besok", "besok"), ("ntar sore", "nanti sore"), ("ntar malem", "nanti malam"), ("minggu depan", "minggu depan"),
              ("weekend ini", "akhir pekan ini"), ("lusa", "lusa"), ("abis lebaran", "setelah Lebaran"), ("hari Jumat", "hari Jumat")],
    "acara": [("filmnya", "filmnya"), ("konsernya", "konsernya"), ("acaranya", "acaranya"), ("seminarnya", "seminarnya"),
              ("pamerannya", "pamerannya"), ("pertandingannya", "pertandingannya"), ("game-nya", "gimnya"), ("kelasnya", "kelasnya")],
    "nilai": [("keren parah", "sangat keren"), ("biasa aja", "biasa saja"), ("ngebosenin", "membosankan"), ("gokil", "luar biasa"),
              ("ancur banget", "sangat buruk"), ("seru abis", "sangat seru"), ("gaje", "tidak jelas"), ("kece badai", "sangat bagus"),
              ("B aja", "biasa saja"), ("mantul", "sangat bagus")],
    "kesal": [("bete banget", "sangat kesal"), ("sedih banget", "sangat sedih"), ("stres parah", "sangat stres"),
              ("pusing banget", "sangat pusing"), ("badmood", "sedang tidak bersemangat"), ("galau", "sedang gelisah"),
              ("kesel abis", "sangat kesal"), ("down banget", "sangat terpuruk")],
    "sebab": [("tugasnya numpuk", "tugasnya menumpuk"), ("diomelin bokap", "dimarahi ayah"), ("HP gue ilang", "ponsel saya hilang"),
              ("nilai gue jelek", "nilai saya buruk"), ("dicuekin gebetan", "diabaikan oleh orang yang saya sukai"),
              ("rencananya batal lagi", "rencananya batal lagi"), ("duit gue abis", "uang saya habis"),
              ("diputusin pacar", "hubungan saya diakhiri oleh pacar"), ("laptop gue rusak", "laptop saya rusak"),
              ("ditinggalin temen-temen", "ditinggalkan oleh teman-teman"), ("revisinya gak kelar-kelar", "revisinya tidak kunjung selesai")],
    "senang": [("seneng banget", "sangat senang"), ("lega banget", "sangat lega"), ("hepi parah", "sangat bahagia"),
               ("terharu banget", "sangat terharu"), ("bangga banget", "sangat bangga")],
    "kabarbaik": [("skripsi gue di-acc", "skripsi saya disetujui"), ("keterima kerja", "diterima bekerja"),
                  ("adek gue lulus", "adik saya lulus"), ("dapet beasiswa", "mendapat beasiswa"), ("tim gue menang", "tim saya menang"),
                  ("nyokap udah sembuh", "ibu sudah sembuh"), ("IPK gue naik", "IPK saya naik"), ("dapet kado dari temen", "mendapat hadiah dari teman")],
    "sifat": [("baik banget", "sangat baik"), ("pelit abis", "sangat pelit"), ("cuek banget", "sangat acuh tak acuh"),
              ("rajin parah", "sangat rajin"), ("jutek", "ketus"), ("lemot", "lambat memahami sesuatu"), ("songong", "sombong"),
              ("humble", "rendah hati"), ("cerewet banget", "sangat cerewet"), ("jayus", "tidak lucu"), ("gaptek", "tidak paham teknologi"),
              ("receh banget", "mudah tertawa pada lelucon sederhana"), ("pinter banget", "sangat pandai")],
    "makanan": [("seblak", "seblak"), ("nasi padang", "nasi padang"), ("mi ayam", "mi ayam"), ("es kopi susu", "es kopi susu"),
                ("martabak", "martabak"), ("sate", "sate"), ("ayam geprek", "ayam geprek"), ("soto", "soto"), ("rujak", "rujak")],
    "rasa": [("enak parah", "sangat lezat"), ("mahal banget", "sangat mahal"), ("murah meriah", "sangat murah"), ("nagih banget", "sangat membuat ketagihan"),
             ("biasa aja", "biasa saja")],
    "harga": [("dua puluh ribu", "dua puluh ribu"), ("50 ribu", "50 ribu"), ("goceng", "lima ribu"), ("ceban", "sepuluh ribu"),
              ("seratus ribu", "seratus ribu"), ("gocap", "lima puluh ribu"), ("300 ribu", "300 ribu"), ("sejuta", "satu juta"), ("noban", "dua puluh ribu")],
    "jam": [("jam 7", "pukul 7"), ("jam delapan", "pukul delapan"), ("jam 10", "pukul 10"), ("jam tiga", "pukul tiga"),
            ("jam 5", "pukul 5"), ("jam satu", "pukul satu"), ("jam setengah 9", "pukul setengah 9")],
    "tugas": [("laporan", "laporan"), ("makalah", "makalah"), ("PPT", "salindia"), ("proposal", "proposal"), ("laprak", "laporan praktikum"),
              ("esai", "esai"), ("kodingan", "kode program"), ("revisian", "revisi")],
    "gangguan": [("ngadat", "bermasalah"), ("ngehang", "berhenti merespons"), ("lemot", "lambat"), ("error", "mengalami galat"), ("mati total", "mati total")],
    "alat": [("laptop", "laptop"), ("HP", "ponsel"), ("komputer", "komputer"), ("printer", "pencetak"), ("tablet", "tablet")],
    "medsos": [("IG", "Instagram"), ("TikTok", "TikTok"), ("YouTube", "YouTube"), ("Twitter", "Twitter"), ("grup WA", "grup WhatsApp")],
}

S["aksi_aktif"] = [a for a in S["aksi"] if a[0] != "rebahan"]

# ------------------------------------------------------------------ kerangka: (slang, baku, kategori)
F = [
    ("gue lagi {aksi_luar} di {tempat}, ntar gue bales chat lo", "saya sedang {aksi_luar} di {tempat}, nanti saya balas pesanmu", "percakapan"),
    ("gue mager banget {aksi_aktif} hari ini", "saya sangat malas {aksi_aktif} hari ini", "percakapan"),
    ("lo mau ikut {aksi_bareng} nggak {nanti}?", "apakah kamu mau ikut {aksi_bareng} {nanti}?", "percakapan"),
    ("{orang} ngajakin gue {aksi_bareng} {lampau}", "{orang} mengajak saya {aksi_bareng} {lampau}", "percakapan"),
    ("{orang} tuh orangnya {sifat}, serius deh", "{orang} orangnya {sifat}, saya serius", "percakapan"),
    ("gue {kesal} gara-gara {sebab}", "saya {kesal} karena {sebab}", "percakapan"),
    ("gue {senang} soalnya {kabarbaik}", "saya {senang} karena {kabarbaik}", "percakapan"),
    ("{acara} {lampau} {nilai}", "{acara} {lampau} {nilai}", "percakapan"),
    ("kata {orang} sih {acara} {nilai}", "menurut {orang}, {acara} {nilai}", "percakapan"),
    ("gue nggak jadi {aksi} {nanti}, {orang} minta ditemenin", "saya tidak jadi {aksi} {nanti} karena {orang} minta ditemani", "percakapan"),
    ("daripada {aksi} mulu, mending lo bantuin gue", "daripada terus-menerus {aksi}, sebaiknya kamu membantu saya", "percakapan"),
    ("udah {jam} nih, lo masih {aksi} aja", "sudah {jam}, kamu masih saja {aksi}", "percakapan"),
    ("{orang} udah nyampe {tempat} belom?", "apakah {orang} sudah sampai di {tempat}?", "percakapan"),
    ("abis {aksi_bareng} kita langsung cabut ke {tempat} yuk", "setelah {aksi_bareng}, mari kita langsung pergi ke {tempat}", "percakapan"),
    ("gue nyari {benda} yang murah tapi awet, ada saran nggak?", "saya mencari {benda} yang murah, tetapi awet. Apakah ada saran?", "informal"),
    ("{benda} gue rusak {lampau}, harus beli baru deh", "{benda} saya rusak {lampau}, saya harus membeli yang baru", "informal"),
    ("gue mau jual {benda} bekas, kondisinya masih oke", "saya ingin menjual {benda} bekas, kondisinya masih baik", "informal"),
    ("{benda} lo bagus banget, beli di mana?", "{benda}mu bagus sekali, beli di mana?", "informal"),
    ("pinjem {benda} lo dong buat {nanti}", "tolong pinjami saya {benda}mu untuk {nanti}", "informal"),
    ("{makanan} di deket {tempat} {rasa}, sumpah", "sungguh, {makanan} di dekat {tempat} {rasa}", "informal"),
    ("gue beli {makanan} cuma {harga_kecil}", "saya membeli {makanan} hanya {harga_kecil}", "informal"),
    ("harga {benda} naik {harga} dari {lampau}", "harga {benda} naik {harga} sejak {lampau}", "informal"),
    ("gue ngutang {harga} ke {orang}, belom gue bayar", "saya berutang {harga} kepada {orang}, belum saya bayar", "informal"),
    ("{orang} lagi nggak ada di rumah, dia ke {tempat} dari {jam}", "{orang} sedang tidak ada di rumah, dia ke {tempat} sejak {jam}", "informal"),
    ("kita ketemuan di {tempat} {jam} ya, jangan ngaret", "kita bertemu di {tempat} {jam}, jangan terlambat", "informal"),
    ("{tugas} gue belom kelar, padahal dikumpulin {nanti}", "{tugas} saya belum selesai, padahal dikumpulkan {nanti}", "mahasiswa"),
    ("lo udah ngumpulin {tugas} belom? deadline-nya {jam}", "apakah kamu sudah mengumpulkan {tugas}? Tenggatnya {jam}", "mahasiswa"),
    ("{tugas} kelompok kita diprotes dosen {lampau}", "{tugas} kelompok kita diprotes oleh dosen {lampau}", "mahasiswa"),
    ("gue begadang bikin {tugas} sampe {jam_pagi} pagi", "saya begadang membuat {tugas} sampai {jam_pagi} pagi", "mahasiswa"),
    ("{alat} gue {gangguan} pas lagi ngerjain {tugas}", "{alat} saya {gangguan} ketika sedang mengerjakan {tugas}", "mahasiswa"),
    ("kerkom {nanti} di {tempat_rapat} {jam}, jangan ada yang kabur", "kerja kelompok {nanti} di {tempat_rapat} {jam}, jangan ada yang menghindar", "mahasiswa"),
    ("kuliah {nanti} diganti jadi online, bisa sambil {aksi_rumah}", "kuliah {nanti} diganti menjadi daring, bisa sambil {aksi_rumah}", "mahasiswa"),
    ("temen sekelas gue ada yang bikin {tugas} cuma sejam, gila", "luar biasa, ada teman sekelas saya yang membuat {tugas} hanya dalam satu jam", "mahasiswa"),
    ("{orang} posting foto {makanan} di {medsos}, jadi ngiler gue", "{orang} mengunggah foto {makanan} di {medsos}, saya jadi tergiur", "medsos"),
    ("video {aksi_konten} gue di {medsos} rame banget yang nonton", "video saya {aksi_konten} di {medsos} ditonton sangat banyak orang", "medsos"),
    ("{orang} kena julid netizen di {medsos} {lampau}", "{orang} mendapat komentar sinis dari warganet di {medsos} {lampau}", "medsos"),
    ("gue liat {benda} itu di {medsos}, langsung pengen beli", "saya melihat {benda} itu di {medsos} dan langsung ingin membelinya", "medsos"),
    ("jangan kebanyakan scroll {medsos}, mending {aksi}", "jangan terlalu banyak menggulir {medsos}, lebih baik {aksi}", "medsos"),
    ("gw otw {tempat} skrg, tggu y", "saya sedang dalam perjalanan ke {tempat} sekarang, tunggu ya", "singkatan"),
    ("bsk kmpul d {tempat} {jam} jgn telat", "besok berkumpul di {tempat} {jam}, jangan terlambat", "singkatan"),
    ("sy blm bs {aksi_aktif} krn lg sakit", "saya belum bisa {aksi_aktif} karena sedang sakit", "singkatan"),
    ("tlg bilangin {orang} gw telat dtg", "tolong sampaikan kepada {orang} bahwa saya terlambat datang", "singkatan"),
    ("brp hrg {benda} nya kak? bs krg gk?", "berapa harga {benda} itu, Kak? Apakah bisa kurang?", "singkatan"),
    ("gw gk ikut {aksi_bareng} dlu y, lg bokek", "saya tidak ikut {aksi_bareng} dahulu karena sedang tidak punya uang", "singkatan"),
    ("actually gue lebih suka {aksi} daripada ke {tempat}", "sebenarnya saya lebih suka {aksi} daripada ke {tempat}", "campuran"),
    ("gue feeling guilty karena skip {aksi_aktif} {lampau}", "saya merasa bersalah karena tidak {aksi_aktif} {lampau}", "campuran"),
    ("meeting-nya {jam} di {tempat_rapat}, please on time", "rapatnya {jam} di {tempat_rapat}, mohon tepat waktu", "campuran"),
    ("{tugas}-nya udah gue submit {lampau}, tinggal nunggu review", "{tugas}nya sudah saya kirimkan {lampau}, tinggal menunggu tinjauan", "campuran"),
    ("{acara} so far {nilai}, menurut lo gimana?", "sejauh ini {acara} {nilai}, bagaimana menurutmu?", "campuran"),
    ("gue planning mau {aksi_bareng} bareng {orang} {nanti}", "saya berencana {aksi_bareng} bersama {orang} {nanti}", "campuran"),
]

VAR = {  # hanya mengganti ejaan/bentuk yang benar-benar semakna
    "gue": ["gw", "gua", "gue", "gue"], "lo": ["lu", "lo", "elo"], "nggak": ["gak", "ga", "ngga", "enggak"], "gak": ["nggak", "ga", "gk"],
    "banget": ["bgt", "banget", "bangett"], "udah": ["udh", "dah", "uda"], "aja": ["aj", "aja"], "sama": ["ama", "sm"], "kalo": ["klo", "kl", "kalau"],
    "tapi": ["tp", "tapi"], "yang": ["yg"], "belom": ["blm", "belum"], "karena": ["krn"], "dari": ["dr"], "bareng": ["brg", "bareng"], "orang": ["org"],
    "temen": ["tmn", "temen"], "jangan": ["jgn"], "sampe": ["smpe", "sampe"], "kemaren": ["kmrn", "kemarin"], "besok": ["bsk"], "sekarang": ["skrg"],
    "buat": ["bwt", "buat"], "lagi": ["lg", "lagi"], "abis": ["abis", "habis"], "dong": ["donk", "dong"], "gara-gara": ["gegara", "grgr"],
    "tolong": ["tlg"], "bisa": ["bs", "bisa"], "terus": ["trs", "terus"], "cuma": ["cm", "cuman"], "gimana": ["gmn", "gmna"], "kenapa": ["knp"],
}


def cap(s: str) -> str:
    s = re.sub(r"bersama(?: teman)? bersama", "bersama", re.sub(r"\s+", " ", s).strip())
    s = s[0].upper() + s[1:]
    s = re.sub(r"([.!?] )([a-z])", lambda m: m[1] + m[2].upper(), s)
    return s if s[-1] in ".!?" else s + "."


def vary(s: str, rng: random.Random, p: float) -> str:
    def rep(m):
        w = m[0]
        opts = VAR.get(w.lower())
        if not opts or rng.random() > p:
            return w
        v = rng.choice(opts)
        return v[0].upper() + v[1:] if w[0].isupper() else v
    s = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)*", rep, s)
    if rng.random() < 0.45:
        s = s if s[1:2].isupper() else s[0].lower() + s[1:]
        s = s.rstrip(".")
    return s


def load_written() -> list[dict]:
    rows = []
    for f in sorted(SRC.glob("*.txt")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            if line.count(" => ") != 1:
                raise ValueError(f"{f.name}:{n}: pemisah ' => ' harus tepat satu")
            sl, bk = line.split(" => ")
            bk, _, makna = bk.partition(" | ")
            rows.append(dict(slang=sl.strip(), baku=bk.strip(), kategori=f.stem, asal="tulisan", makna=makna.strip()))
    return rows


def build_frames(rng: random.Random) -> list[dict]:
    rows = []
    for i, (fs, fb, kat) in enumerate(F):
        slots = re.findall(r"{(\w+)}", fs)
        assert sorted(slots) == sorted(re.findall(r"{(\w+)}", fb)), fs
        seen, tries = set(), 0
        while len(seen) < PER_FRAME and tries < 800:
            tries += 1
            pick = {k: rng.choice(S[k]) for k in slots}
            tgt = cap(fb.format(**{k: v[1] for k, v in pick.items()}))
            if tgt in seen:
                continue
            seen.add(tgt)
            sl = fs.format(**{k: v[0] for k, v in pick.items()})
            sl = vary(cap(sl) if rng.random() < 0.6 else sl, rng, 0.35)
            rows.append(dict(slang=sl, baku=tgt, kategori=kat, asal="kerangka", makna="", grup=f"K{i:02d}"))
    return rows


def families(rows: list[dict]) -> None:
    """Union-find: pasangan yang mirip (input ATAU target) wajib berada di split yang sama."""
    par = list(range(len(rows)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i in range(len(rows)):
        for j in range(i):
            if max(similarity(rows[i]["slang"], rows[j]["slang"]), similarity(rows[i]["baku"], rows[j]["baku"])) >= NEAR_DUP:
                par[find(i)] = find(j)
    for i, r in enumerate(rows):
        r["grup"] = f"T{find(i):04d}"


def main() -> None:
    rng = random.Random(SEED)
    log = Counter()

    # 1. pasangan tulisan + dedup persis
    written, seen = [], {}
    for r in load_written():
        k = norm(r["slang"])
        if k in seen:
            if seen[k] != norm(r["baku"]):
                raise ValueError(f"Input sama tetapi target berbeda: {r['slang']}")
            log["duplikat_tulisan_dibuang"] += 1
            continue
        seen[k] = norm(r["baku"])
        written.append(r)
    families(written)

    # 2. split per keluarga, terstratifikasi per kategori
    by_cat = defaultdict(lambda: defaultdict(list))
    for r in written:
        by_cat[r["kategori"]][r["grup"]].append(r)
    done: dict[str, str] = {}
    for cat in sorted(by_cat):
        gs = sorted(by_cat[cat])
        rng.shuffle(gs)
        n = sum(len(by_cat[cat][g]) for g in gs)
        cnt = Counter()
        for g in gs:
            if g not in done:
                done[g] = "test" if cnt["test"] < round(n * TEST_FRAC) else "validation" if cnt["validation"] < round(n * VAL_FRAC) else "train"
            cnt[done[g]] += len(by_cat[cat][g])
    for r in written:
        r["split"] = done[r["grup"]]
    held = [r for r in written if r["split"] != "train"]

    # 3. kerangka & variasi hanya masuk train; buang yang mirip val/test
    extra = build_frames(rng)
    for r in written:
        if r["split"] == "train" and r["kategori"] not in ("baku", "singkatan"):
            v = vary(r["slang"], rng, 0.9)
            if norm(v) != norm(r["slang"]):
                extra.append({**r, "slang": v, "asal": "variasi"})
    train_extra = []
    for r in extra:
        k = norm(r["slang"])
        if k in seen:
            log["duplikat_turunan_dibuang"] += 1
            continue
        if any(similarity(r["slang"], h["slang"]) >= NEAR_DUP or similarity(r["baku"], h["baku"]) >= NEAR_DUP for h in held):
            log["dibuang_karena_mirip_val_test"] += 1
            continue
        seen[k] = norm(r["baku"])
        train_extra.append({**r, "split": "train"})

    rows = written + train_extra
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"slg-{i:05d}"
        r["status_tinjauan"] = "belum_ditinjau_manusia"

    # Kosakata input train: detektor "kata tak dikenal" menganggapnya pernah dilihat model
    vocab = sorted({w.lower() for r in rows if r["split"] == "train" and r["kategori"] != "tak_dikenal" for w in WORD.findall(r["slang"])})
    (ROOT / "slangify/vocab_train.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    # 4. simpan
    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, rs):
        with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows({c: r[c] for c in COLS} for r in rs)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({c: r[c] for c in COLS}, ensure_ascii=False) + "\n" for r in rs)
    dump("slangify_full", rows)
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    for s, rs in parts.items():
        dump(s, rs)
    try:
        from datasets import Dataset, DatasetDict
        DatasetDict({s: Dataset.from_list([{c: r[c] for c in COLS} for r in rs]) for s, rs in parts.items()}).save_to_disk(OUT / "hf_dataset")
    except ImportError:
        print("Peringatan: paket `datasets` tidak ada, format Hugging Face dilewati.")

    stats = dict(total=len(rows), split={s: len(r) for s, r in parts.items()}, asal=Counter(r["asal"] for r in rows),
                 kategori=Counter(r["kategori"] for r in rows), target_unik=len({norm(r["baku"]) for r in rows}),
                 kategori_test=Counter(r["kategori"] for r in parts["test"]), log=log, seed=SEED, ambang_kemiripan=NEAR_DUP)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
