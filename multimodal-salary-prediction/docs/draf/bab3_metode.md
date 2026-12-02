# Bab 3 — Metodologi (DRAF, pemilik: Catherine & Fauzan)

> Tulis ulang dengan bahasamu sendiri. Penjelasan "kenapa" untuk tiap keputusan ada di `docs/tugas/ANGGOTA_2_RQ1.md` bagian B.

## 3.1 Kelemahan rancangan awal dan perbaikannya
Rancangan awal kelompok (notebook 01–02) menghasilkan MAE $21.907, tetapi angka ini terlalu optimistis karena tiga sumber kebocoran:

| Masalah di rancangan awal | Dampak | Perbaikan |
|---|---|---|
| `views` dan `applies` dipakai sebagai fitur | Data ini baru ada setelah lowongan tayang, sehingga tidak tersedia saat prediksi | Masuk **daftar kolom terlarang** |
| Split acak 80/20 | Lowongan dari perusahaan yang sama (template deskripsi mirip) ada di train dan test | **Split per perusahaan** |
| Angka gaji di deskripsi tidak dibuang | Model membaca rentang gaji dari teks | **Masking** angka gaji |
| Tidak ada perbandingan teks vs tabular | RQ1 belum terjawab | **Ablation** 4 set fitur |
| Skill & industri digabung ke teks; nilai kosong diisi 0 | Modalitas tercampur; "kosong" diperlakukan sebagai "tidak" | Teks = judul + deskripsi saja; kosong = kategori Unknown |

## 3.2 Pembagian data
- **Test:** 20% lowongan, dipilih per perusahaan (GroupShuffleSplit, `random_state = 42`). Hasilnya 7.027 lowongan dari perusahaan yang tidak muncul di train. Lowongan tanpa `company_id` dianggap perusahaannya sendiri.
- **Validasi silang:** GroupKFold 5 lipatan di 26.986 lowongan train, juga per perusahaan.
- Pembagian ini **dibekukan** sekali (kolom `split` dan `fold` di `clean.parquet`) dan dipakai oleh semua eksperimen. Data test hanya dipakai sekali, di akhir.

## 3.3 Representasi fitur
| Set | Isi | Transformasi |
|---|---|---|
| **T** (tabular) | Senioritas, tipe kerja, remote, state, industri, ukuran perusahaan, pay_period | One-hot (kategori yang muncul < 20 kali digabung). Untuk HGB: kode kategori asli |
| **Judul** | Judul lowongan (angka gaji di-masking) | TF-IDF 1–2 kata, maks. 5.000 fitur. Untuk HGB: SVD 50 dimensi |
| **Teks** | Judul + deskripsi (angka gaji → token `salmask`) | TF-IDF 1–2 kata, maks. 20.000 fitur, `sublinear_tf`, tanpa stopword Inggris. Untuk HGB: SVD 100 dimensi |
| **Fusi** | Teks + T | Gabungan kedua blok |

Semua transformasi yang belajar dari data (TF-IDF, SVD, encoder) di-fit **hanya pada data train di tiap lipatan**.

## 3.4 Model dan target
- **Target:** log(1 + gaji), lalu dikembalikan ke dolar untuk evaluasi.
- **Baseline:** median gaji train.
- **Ridge regression:** regresi linear dengan regularisasi L2, cocok untuk TF-IDF yang lebar dan jarang. Grid alpha ∈ {0,3; 1; 3; 10}.
- **HistGradientBoostingRegressor:** pohon keputusan bertahap, menangkap interaksi non-linear. Grid learning rate ∈ {0,05; 0,1} × jumlah daun maksimum ∈ {31; 63}, 400 iterasi dengan early stopping.
- Setiap kombinasi (set fitur × model) mendapat grid dan anggaran tuning yang sama. Parameter terbaik = MAE CV terendah.

## 3.5 Evaluasi
- **Metrik:**
  - MAE (USD, metrik utama);
  - MedAE;
  - RMSE;
  - MdAPE (error relatif median);
  - R² pada skala log.
- **CV:** rata-rata ± simpangan baku dari 5 lipatan.
- **Test:** model dengan parameter terbaik dilatih ulang di seluruh train, lalu dievaluasi sekali di test.
- **Uji signifikansi:** bootstrap 2.000 kali **per perusahaan** pada data test untuk selisih MAE antar-set fitur. Kriteria "fusi lebih baik" adalah CI 95% selisih MAE seluruhnya di bawah nol.
- **Ablation tambahan** (di test):
  - fusi tanpa pay_period;
  - fusi tanpa masking (untuk mengukur besarnya kebocoran).
- **Analisis per kelompok:** MAE per pay_period dan per senioritas.

## 3.6 Reprodusibilitas
Semua langkah ada di skrip (`scripts/build_dataset.py`, `scripts/rq1_ablation.py`), dengan fungsi bersama di `src/salary_common.py` dan `random_state = 42`. Waktu jalan RQ1 penuh di laptop 20 core: ±13 menit.
