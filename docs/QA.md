# Laporan pengujian

Tanggal: 29 Desember 2026.

| Yang diperiksa | Lingkungan | Hasil |
|---|---|---|
| 22 uji otomatis (`pytest -q`) | Linux, Python 3.13 | Lolos |
| Tampilan pada lebar 390, 820, dan 1280 piksel | Chrome | Lolos, tidak ada geser horizontal |
| Kebocoran, duplikat, angka, sisa slang pada dataset | Skrip validasi | 0 pelanggaran |
| Training QLoRA Qwen 2.5 1.5B | Google Colab, Tesla T4 | Selesai dalam 614 detik, berhenti di langkah 200 |
| Checkpoint terpilih | Google Colab | Langkah 50, loss validasi 1,187 menjadi 0,867 |
| Adapter disimpan, dimuat ulang, dan dipakai untuk 114 prediksi | Google Colab | Lolos |
| Konversi base dan Slangify ke GGUF q8_0 | Google Colab | Lolos, masing-masing 1,6 GB |
| Kedua model terdaftar di Ollama 0.40.26 | Laptop Windows | Lolos |
| Terjemahan dan perbandingan lewat aplikasi | Laptop Windows | Lolos, 1,5 sampai 6,3 detik |

## Belum diuji

- Skor versi GGUF di Ollama. Keluarannya bisa berbeda dari versi yang dievaluasi di Colab.
- Penilaian oleh manusia.
- Pemasangan di macOS.
