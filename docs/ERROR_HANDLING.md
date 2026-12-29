# Penanganan kesalahan

## Di aplikasi

| Kondisi | Yang terjadi | Solusi |
|---|---|---|
| Ollama mati | Status menampilkan alamat yang gagal, tombol terjemah nonaktif | Buka aplikasi Ollama atau jalankan `ollama serve` |
| Model belum didaftarkan | Status menyebut nama model yang hilang | DEPLOYMENT.md bagian 3 |
| Jawaban terlalu lama | Berhenti setelah `timeout_s` dengan pesan | Pendekkan kalimat atau naikkan `timeout_s` di `configs/app.yaml` |
| Model mengulang kata tanpa henti | Dihentikan, tidak masuk riwayat. Saat evaluasi dicatat sebagai jawaban kosong | Ubah atau pecah kalimat |
| Kolom kosong | Diminta menulis kalimat | - |
| Slang ambigu | Peringatan dan pilihan makna | Pilih makna, terjemahkan ulang |
| Kata tak dikenal | Peringatan bahwa arti belum dapat dipastikan | Periksa manual |
| Angka atau penyangkalan berubah | Peringatan "Periksa hasilnya" | Periksa manual |
| Belum ada hasil evaluasi | Petunjuk cara membuatnya, tanpa angka contoh | Jalankan notebook |

## Saat training

| Pesan | Sebab dan solusi |
|---|---|
| `Aktifkan GPU` | Runtime Colab masih CPU. Pilih T4 GPU |
| `CUDA out of memory` | Ubah `per_device_train_batch_size` ke 4 dan `gradient_accumulation_steps` ke 4. Batch efektif tetap 16 |
| Runtime terputus | Jalankan `python scripts/train.py --resume` selama folder `outputs/` masih ada |
| Val loss naik, train loss turun | Overfitting. Early stopping mengembalikan checkpoint terbaik |
| `No package metadata` atau galat impor setelah instalasi | Restart runtime Colab, jalankan ulang dari sel pertama |

## Saat ekspor

| Pesan | Sebab dan solusi |
|---|---|
| `create-time quantization is only supported for safetensors imports` | Ollama baru menolak `--quantize` untuk GGUF. Skrip proyek sudah mengkuantisasi saat konversi, jadi jangan menambahkan opsi itu |
| `unsupported MLX architecture: Qwen2ForCausalLM` | Folder safetensors diimpor langsung. Pakai file GGUF |
| Jawaban tidak berhenti atau memuat `<|im_end|>` | Modelfile tidak memakai `TEMPLATE` dan `PARAMETER stop`. Pakai Modelfile buatan skrip |
