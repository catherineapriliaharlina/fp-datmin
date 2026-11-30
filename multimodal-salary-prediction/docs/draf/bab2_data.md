# Bab 2 — Data & Pembersihan (DRAF, pemilik: Rayyan)

## 2.1 Sumber data
| Sumber | Isi | Peran |
|---|---|---|
| Kaggle **LinkedIn Job Postings (2023–2024)** (arshkon) | `postings.csv` 123.849 lowongan × 31 kolom + tabel pendukung (perusahaan, industri, ukuran, kategori skill). Semua lowongan di AS; `listed_time` 24 Mar – 20 Apr 2024 | Data latih + data test |
| **MotherDuck `job_postings`** (sampel data publik) | 199.999 lowongan bidang data, 1 Jan 2025 – 23 Agu 2026, ±58 negara; kolom judul, lokasi, deskripsi, tanggal; **tanpa kolom gaji** | Hanya data uji RQ4 (Bab 6) |

Data LinkedIn tidak di-scraping sendiri karena User Agreement LinkedIn melarang scraping. Kedua sumber dipakai sebagaimana dipublikasikan.

## 2.2 Alur pembersihan (`scripts/build_dataset.py`)
| Tahap | Baris | Keterangan |
|---|---|---|
| Data mentah | 123.849 | — |
| Ada `normalized_salary` | 36.073 | 29% lowongan mencantumkan gaji |
| USD & gaji $15.000–$500.000 | 35.509 | Buang nilai ekstrem/tidak masuk akal |
| Buang label janggal | 35.486 | YEARLY dengan angka mentah < 1.000 atau HOURLY > 500: 23 baris (sebagian besar label janggal sudah terbuang oleh filter rentang) |
| Buang duplikat (judul + deskripsi + perusahaan) | **34.013** | 1.473 duplikat |
| Split per perusahaan (dibekukan) | train 26.986 / test 7.027 | 10.208 perusahaan; test berisi perusahaan yang tidak ada di train |

Fitur yang dibentuk:
- **Teks** = judul + deskripsi, dengan angka gaji di-masking.
- **Tabular** = senioritas, tipe kerja, remote, state (dari teks lokasi; area metro dipetakan ke state), industri, ukuran perusahaan, pay_period.
- Nilai kosong diberi kategori **Unknown**, bukan 0. Contoh: `remote_allowed` 87% kosong, dan kosong ≠ tidak remote.
- **Kolom terlarang** dibuang sebelum apa pun: views, applies, expiry, closed_time, min/med/max_salary.

## 2.3 Temuan EDA (`notebooks/03_eda.ipynb`, grafik di `results/eda/`)
- **Sebaran gaji** (Gambar `fig_sebaran_gaji.png`):
  - median $82.500;
  - skewness 1,68 pada skala asli dan 0,10 setelah log → target dimodelkan dalam log.
- **Senioritas** (`fig_gaji_senioritas.png`):
  - median naik dari Internship $47.840 dan Entry level $52.624, ke Mid-Senior $108.160, Director $165.350, dan Executive $193.750;
  - rentang di dalam tiap level tetap lebar.
- **Satuan gaji:**
  - 41,4% lowongan memakai gaji per jam (median setahun $53.040) dan 56,6% per tahun ($102.500);
  - lowongan per jam didominasi pekerjaan level awal/operasional.
- **Tipe kerja:** Part-time median $43.477, Full-time $85.000, Contract $98.800.
- **Lokasi:**
  - CA 17,6%, NY 10,4%, TX 6,2%;
  - 10,2% tidak bisa dipetakan ke state ("United States" saja) → Unknown.
- **Bias seleksi:**
  - porsi lowongan yang mencantumkan gaji ±50% di CA, NY, WA, CO (state dengan aturan transparansi gaji), dan ±27–32% di state lain;
  - komposisi senioritas sedikit berbeda (Associate 10,8% di lowongan bergaji vs 6,8% di yang tidak; Entry level 25,3% vs 31,4%);
  - **kesimpulan hanya berlaku untuk lowongan yang mencantumkan gaji.**
- **Teks:**
  - **71,9%** deskripsi memuat "$angka", sering rentang gaji itu sendiri → wajib di-masking (Bab 3);
  - kolom `skills_desc` 99% kosong dan `job_skills.csv` hanya 35 kategori kasar → RQ2 memakai kamus skill sendiri.

## 2.4 Data uji RQ4 (`scripts/build_motherduck_test.py`)
1. **Deduplikasi:** 199.999 → 164.602 lowongan (per `job_id`, lalu per judul + deskripsi).
2. **Negara/state** dari teks lokasi.
3. **Ekstraksi gaji** dari deskripsi dengan pola teks:
   - simbol mata uang + angka/rentang;
   - per jam ×2.080, per bulan ×12;
   - angka "million/billion", "+", dan tunjangan ("$20K bonus") dibuang;
   - nilai = titik tengah rentang.
4. **Filter:** AS + USD + $15.000–$500.000 + judul peran data → **29.928 lowongan** (2025 H1 8.746; 2025 H2 9.073; 2026 12.109). Inggris + GBP: 7.113.
5. Angka gaji di teks **di-masking** dengan fungsi yang sama seperti data latih.

**Validasi ekstraksi.** Karena label gaji RQ4 berasal dari teks, presisinya dicek manual: 3 sampel × 100 lowongan dibaca langsung dan gajinya dicatat (`config/rq4_manual_labels.csv`).

| Versi | Sampel | Benar (selisih ≤ 2%) | Catatan |
|---|---|---|---|
| v1 | A | 86 | Banyak kasus hanya batas bawah yang terambil |
| v2 | B (baru) | 90 | Setelah pemisah rentang diperbaiki ("/year to", "between … and", "--", "USD - $") |
| **v3 (final)** | C (baru) | **94** | Setelah format min/max, akhiran K, "up to", dan tunjangan diperbaiki |

Estimasi presisi yang dilaporkan: **±94%**, diukur di sampel yang tidak dipakai untuk memperbaiki ekstraktor. Kesalahan yang tersisa:
- rentang yang berjauhan ("from $X … up to $Y");
- satuan campuran;
- teks yang memuat total kompensasi.

*Catatan untuk penulisan:* sebut bahwa sumber asli dan lisensi korpus MotherDuck tidak dicantumkan di halamannya, sehingga data ini hanya dipakai sebagai data uji dan disebut terang di laporan.
