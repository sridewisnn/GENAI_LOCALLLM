# Slangify

Penerjemah bahasa gaul Indonesia ke Bahasa Indonesia baku. Memakai Qwen 2.5 1.5B Instruct yang di-fine-tune dengan QLoRA, lalu dijalankan lokal lewat Ollama dan Streamlit, tanpa API berbayar.

Proyek 2 Local LLM, mata kuliah Generative AI (CAK4KBB3), S1 Informatika, Telkom University, 2026.

![Halaman Beranda Slangify](docs/screenshots/beranda.png)

## Hasil

Diuji pada 114 kalimat yang tidak dipakai saat training. Kedua model menerima kalimat, prompt, dan parameter yang sama.

| Sistem | BLEU | chrF | ROUGE-L | Kemiripan makna |
|---|---:|---:|---:|---:|
| Menyalin masukan | 16,41 | 41,19 | 34,44 | 70,57 |
| Model dasar | 24,61 | 49,41 | 49,98 | 78,86 |
| **Slangify** | **34,99** | **59,73** | **60,42** | **81,59** |

Selisih chrF rata-rata per kalimat adalah +10,91, dengan selang kepercayaan 95% dari +7,85 sampai +14,18. Kenaikan kemiripan makna belum terbukti secara statistik, karena selangnya memuat nol (-0,20 sampai +5,59).

| Bahasa gaul | Model dasar | Slangify |
|---|---|---|
| Gue belom siap ketemu calon mertua. | Gue belum siap bertemu calon mertua. | Saya belum siap bertemu calon mertua. |
| Pintunya dibanting keras banget. | Ia dipukul keras. | Pintunya dibanting sangat keras. |
| Yuk cabut, udah malem nih. | Ya, kita segera, sudah malam nanti. | Mari kita pergi, sudah malam. |

Angka dan contoh di atas berasal dari evaluasi di Google Colab. Versi GGUF 8-bit di Ollama bisa memberi keluaran yang sedikit berbeda.

## Fitur

- Penerjemahan dengan pilihan Slangify atau model dasar.
- Peringatan untuk slang ambigu dan kata yang tidak dikenal.
- Perbandingan langsung kedua model, dashboard evaluasi, dan formulir penilaian manusia.
- Riwayat terjemahan yang tersimpan di komputer sendiri.

## Cara menjalankan

Butuh Python 3.10 atau lebih baru dan [Ollama](https://ollama.com/download).

**1. Siapkan proyek**

```bash
git clone https://github.com/sridewisnn/GENAI_LOCALLLM.git
cd GENAI_LOCALLLM
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Di macOS atau Linux, ganti baris keempat dengan `source .venv/bin/activate`.

**2. Pasang model**

File GGUF berukuran 1,6 GB per model, jadi tidak disimpan di repositori ini. Unduh keempat filenya dari [Google Drive](https://drive.google.com/drive/folders/1dM4kN3quhurjkcBtLh5RfbiPb2YDl5cI), lalu letakkan di `outputs/gguf/`. Buat foldernya jika belum ada. Model juga bisa dibuat sendiri lewat notebook di `notebooks/`.

```bash
cd outputs/gguf
ollama create slangify-base -f Modelfile.slangify-base
ollama create slangify -f Modelfile.slangify
cd ../..
```

**3. Buka aplikasi**

```bash
streamlit run app/main.py
```

Aplikasi terbuka di http://localhost:8501. Langkah lengkapnya ada di [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), dan solusi masalah umum ada di [docs/ERROR_HANDLING.md](docs/ERROR_HANDLING.md).

## Mengulang training

Buka `notebooks/Slangify_FineTuning.ipynb` di Google Colab, pilih T4 GPU, lalu jalankan semua sel. Training kami berhenti pada langkah ke-200 dalam sekitar 10 menit.

| Pengaturan | Nilai |
|---|---|
| Metode | QLoRA, 4-bit NF4 |
| LoRA | r 16, alpha 32, dropout 0,05 |
| Learning rate | 2e-4, jadwal cosine |
| Batch efektif | 16 |
| Checkpoint terpilih | Langkah ke-50, loss validasi 0,867 |

Konfigurasi lengkap ada di `configs/train.yaml`.

## Dataset

2.148 pasangan kalimat dalam 10 kategori: 1.973 train, 61 validasi, dan 114 uji. Tersedia dalam format CSV, JSONL, dan Hugging Face Dataset di `data/processed/`. Sebanyak 630 pasangan ditulis satu per satu dengan bantuan AI, sisanya turunan untuk training. Rinciannya ada di [docs/DATASET.md](docs/DATASET.md).

## Struktur

```
app/          aplikasi Streamlit
slangify/     prompt, backend model, pemeriksa teks, metrik, riwayat
scripts/      dataset, training, prediksi, evaluasi, merge, ekspor Ollama
configs/      konfigurasi training, inferensi, dan aplikasi
data/         sumber, data olahan, lembar tinjauan
notebooks/    notebook fine-tuning Google Colab
results/      prediksi, metrik, log training
tests/        uji otomatis
docs/         dokumentasi
```

## Keterbatasan

- Slangify kadang salah menafsirkan slang atau mengubah fakta. Contohnya, "naik seribu" pernah menjadi "menurunkan 100 ribu". Hasilnya tetap perlu diperiksa.
- Dataset disusun dengan bantuan AI, bukan dari percakapan asli, dan berpusat pada ragam gaul Jakarta.
- Training dijalankan satu kali dengan satu seed, dan penilaian oleh manusia belum dilakukan.

## Tim Kelompok 4

| Anggota | NIM | Peran |
|---|---|---|
| Bianka Rosa | 103012300335 | Data Engineer & Prep Specialist |
| Sri Dewi Septiani Nur | 103012300360 | ML/Fine-Tuning Engineer |
| Axel Davin Lazar Panenggak | 103012330386 | Deployment & Integration Specialist |
| Alexandra Yohana Daris Naibaho | 103012330136 | Technical Writer & QA Engineer |

Kode, dataset, dan dokumentasi disusun dengan bantuan Claude. Training dan evaluasi dijalankan oleh kelompok di Google Colab.
