# Dataset

## Asal data

| Asal | Jumlah | Masuk ke | Penjelasan |
|---|---:|---|---|
| `tulisan` | 630 | train, validation, test | Ditulis satu per satu di `data/source/*.txt` |
| `kerangka` | 1.243 | train | Kalimat dari kerangka dengan slot berpasangan, misalnya `kosan` selalu berpasangan dengan `rumah indekos` |
| `variasi` | 275 | train | Pasangan `tulisan` dengan ejaan lain (`gue` menjadi `gw`), target sama |

Pasangan `tulisan` dan `kerangka` **ditulis dengan bantuan AI (Claude)**, bukan dikumpulkan dari percakapan asli. Cantumkan ini di laporan. Jumlah target unik 1.873, jadi syarat minimal 1.500 terpenuhi tanpa menghitung variasi.

Pembagian: train 1.973, validation 61, test 114. Validation dan test hanya berisi `tulisan`, sehingga skor tidak ditopang pola kerangka.

## Kolom

`id`, `slang` (input), `baku` (target), `kategori`, `asal`, `grup`, `makna` (khusus slang ambigu, format `kata=arti`), `split`, `status_tinjauan`.

## Aturan penulisan target

- `gue`, `aku` menjadi `saya`; `lo`, `kamu` menjadi `kamu`.
- Partikel tanpa makna leksikal (`sih`, `deh`, `dong`) dihilangkan atau diubah menjadi nada kalimat, misalnya `dong` pada permintaan menjadi `tolong`.
- `banget`, `parah`, `abis` sebagai penguat menjadi `sangat` atau `sekali`.
- Kata yang artinya tidak diketahui dipertahankan dalam tanda kutip. Kategori `tak_dikenal` memakai kata rekaan untuk melatih perilaku ini.
- Kalimat yang sudah baku tidak diubah.

## Pencegahan kebocoran

1. Pasangan yang mirip (Jaccard 4-gram karakter minimal 0,60 pada input atau target) digabung menjadi satu `grup`, dan satu grup hanya boleh ada di satu split.
2. Kerangka dan variasi dibuang jika mirip dengan kalimat validation atau test.
3. `validate_dataset.py` memeriksa ulang semua pasangan antarsplit dan gagal jika ada yang mirip.

Keterbatasan: kata slang yang sama tetap bisa muncul di train dan test dalam kalimat berbeda. Itu disengaja, karena yang diuji adalah pemahaman kata dalam kalimat baru.

## Yang sudah dan belum diperiksa

| Pemeriksaan | Status |
|---|---|
| Duplikat, target ganda, kapital, tanda baca, spasi | Otomatis, 0 pelanggaran |
| Sisa slang pada target, kata target di luar kamus kata dasar | Otomatis, hanya `OTP-nya` di luar kamus |
| Angka dan penyangkalan sama di kedua sisi | Otomatis, 8 pasangan ditandai untuk dibaca manusia |
| Kebocoran antarsplit | Otomatis, 0 pasangan |
| Makna 183 pasangan (seluruh uji, seluruh validasi, 8 yang ditandai) | Dibaca ulang dengan bantuan AI. Dua referensi uji menambah asumsi: "mbahnya" menjadi "kakeknya", dan "komentarnya" menjadi "komentar saya" |
| **Tinjauan penutur asli** | **Belum dilakukan** |

Untuk meninjau: buka `data/review/lembar_tinjauan.csv`. Isinya semua data validation dan test, pasangan yang ditandai, dan sampel acak 250 pasangan train. Isi kolom `makna_tepat` dan `tata_bahasa_tepat`. Perbaikan ditulis di `data/source/*.txt`, lalu:

```bash
python scripts/build_dataset.py
python scripts/validate_dataset.py --reset-review   # membuat lembar baru; simpan lembar lama dahulu
```

Bangun ulang menghasilkan pembagian baru, jadi lakukan sebelum training, bukan sesudahnya.
