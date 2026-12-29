# Instalasi dan deployment lokal

Kebutuhan perkiraan: RAM 8 GB, ruang kosong 8 GB. GPU tidak wajib.

## 1. Pasang Ollama

Unduh dari https://ollama.com/download, lalu periksa dengan `ollama --version`. Alur ini diuji dengan versi 0.40.26.

## 2. Siapkan file GGUF

**Dari notebook (disarankan).** Salin isi folder `slangify` di Google Drive ke `outputs/gguf/`:

```
outputs/gguf/
  slangify-base-q8_0.gguf
  slangify-q8_0.gguf
  Modelfile.slangify-base
  Modelfile.slangify
```

**Atau buat sendiri** dari adapter:

```bash
pip install torch -r requirements-train.txt
git clone --depth 1 https://github.com/ggml-org/llama.cpp
python scripts/merge.py --adapter outputs/slangify-lora/adapter --out outputs/merged
python scripts/export_ollama.py --llama-cpp llama.cpp
```

Jangan memasang `requirements` milik llama.cpp di lingkungan yang sama, karena isinya mengunci versi torch lain. Paket `gguf` dan `sentencepiece` sudah cukup.

## 3. Daftarkan kedua model

```bash
cd outputs/gguf
ollama create slangify-base -f Modelfile.slangify-base
ollama create slangify -f Modelfile.slangify
ollama list
cd ../..
```

Kenapa base tidak diambil dengan `ollama pull qwen2.5:1.5b-instruct`? Kuantisasinya bisa berbeda dari model fine-tuned, sehingga perbandingannya tidak adil.

## 4. Jalankan

```bash
streamlit run app/main.py
```

Status di halaman Terjemahkan harus bertuliskan "Model lokal siap lewat Ollama".

## 5. Tampilkan hasil evaluasi dan training

Ekstrak `slangify_hasil.zip` di folder proyek. Folder `results/` akan terisi dan tab Hasil evaluasi serta halaman Tentang model menampilkannya. Untuk menguji model GGUF yang benar-benar dipakai aplikasi:

```bash
pip install torch -r requirements-train.txt
python scripts/predict.py --backend ollama
python scripts/evaluate.py
```

Perintah ini menimpa hasil dari Colab. Simpan salinannya jika keduanya diperlukan.

## Tanpa Ollama

Ubah `backend: transformers` di `configs/app.yaml`, letakkan adapter di `outputs/slangify-lora/adapter`, lalu pasang `requirements-train.txt` dan `torch`. Bobot dasar diunduh dari Hugging Face pada pemakaian pertama. Di CPU cara ini lebih lambat dan memakai RAM lebih besar.

## Membagikan aplikasi

Aplikasi tidak punya login. Jalankan hanya di komputer sendiri atau jaringan tepercaya: `streamlit run app/main.py --server.address localhost`.
