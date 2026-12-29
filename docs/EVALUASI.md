# Evaluasi

## Rancangan

Base dan fine-tuned menerima 114 kalimat uji, prompt sistem, dan parameter yang sama (`configs/inference.yaml`, greedy). Pada backend Transformers keduanya memakai bobot yang sama di memori; base adalah model dengan adapter dimatikan. Keluaran disimpan utuh di `results/predictions.csv`.

| Metrik | Yang diukur | Catatan |
|---|---|---|
| BLEU | Kesamaan n-gram kata | Menghukum parafrase yang benar |
| chrF | Kesamaan n-gram karakter | Paling cocok untuk bahasa berimbuhan seperti Indonesia |
| ROUGE-L | Urutan kata terpanjang yang sama | Rata-rata F1 per kalimat |
| Kemiripan makna | Cosine embedding kalimat | Lemah untuk mendeteksi penyangkalan yang hilang |
| Penilaian manusia | Makna dan kebakuan, skala 1 sampai 5 | Buta dan urutannya diacak |

Selisih base dan fine-tuned disertai selang kepercayaan 95% (bootstrap berpasangan). Jika selangnya memuat nol, jangan mengklaim peningkatan.

## Hasil

| Sistem | BLEU | chrF | ROUGE-L | Kemiripan makna |
|---|---:|---:|---:|---:|
| Menyalin masukan | 16,41 | 41,19 | 34,44 | 70,57 |
| Model dasar | 24,61 | 49,41 | 49,98 | 78,86 |
| Slangify | 34,99 | 59,73 | 60,42 | 81,59 |

Selisih per kalimat: chrF +10,91 (95% CI +7,85 sampai +14,18), ROUGE-L +10,44 (+6,50 sampai +14,30), kemiripan makna +2,73 (-0,20 sampai +5,59). Selang kemiripan makna memuat nol, jadi peningkatannya belum terbukti.

## Analisis kesalahan

| Jenis | Penanda otomatis (dugaan) | Kepastian |
|---|---|---|
| Distorsi makna | Angka berubah atau penyangkalan hilang | Penilai manusia |
| Penghilangan | Hasil jauh lebih pendek atau kata referensi banyak hilang | Penilai manusia |
| Halusinasi | Hasil jauh lebih panjang dari referensi | Penilai manusia |
| Salah tafsir slang | Skor rendah pada kategori ambigu dan tak dikenal | Penilai manusia |
| Tata bahasa | Masih ada kata tidak baku | Penilai manusia |

Penilaian manusia belum dilakukan. Penanda otomatis hanya membantu memilih kalimat yang perlu dibahas.

## Batas kesimpulan

Test set kecil dan ditulis dengan gaya yang sama dengan data latih, jadi skor pada percakapan nyata bisa lebih rendah. Kategori dengan sedikit kalimat (baku 4, tak dikenal 4) tidak cukup untuk disimpulkan sendiri. Untuk bukti yang lebih kuat, kumpulkan 50 sampai 100 kalimat asli dengan izin pemiliknya, lalu uji sebagai set terpisah.
