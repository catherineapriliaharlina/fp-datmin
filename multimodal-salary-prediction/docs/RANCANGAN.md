# Multimodal Salary Prediction — Tinjauan & Rancangan yang Disempurnakan

Dibuat: 2026-11-30. Basis: repo `fp-datmin` (notebook 01 & 02 milik tim), `catatan_proyek.md`, dan data `fp-datmin/archive/` (Kaggle arshkon, `postings.csv` 123.849 baris × 31 kolom).
Semua angka di dokumen ini dihitung ulang dari data asli (skrip uji: Ridge + TF-IDF, satu kali split 80/20). Angka ini **uji awal**, belum hasil final.

**Revisi 2026-12-01 (malam): hasil akhir RQ1–RQ4 ada di bagian 9.** Ekstraksi gaji RQ4 diperbaiki dan divalidasi (presisi ±94%); kesimpulan RQ4 berubah dari "error relatif naik 17% → 19%" menjadi "error relatif bertahan ±17,5%". Angka di bagian 4–5 adalah uji awal dan tidak dipakai lagi untuk laporan.

**Revisi 2026-12-01:** pembagian kerja disesuaikan untuk 3 orang, versi minimal untuk anggota (bagian 8).

**Revisi 2026-11-30 (sore):** ditambah **RQ4 — uji generalisasi ke data yang lebih baru dan negara lain** memakai korpus publik MotherDuck `job_postings` (lowongan bidang data, Jan 2025 – Agu 2026). Lihat bagian 5.

---

## 1. Tinjauan: apa yang sudah ada

| Bagian | Isi di repo | Status |
|---|---|---|
| Notebook 01 | Filter `normalized_salary` USD $15k–$500k → 35.509 baris; merge company_size, skill (35 kategori), industri; cek missing; 3 plot; teks gabungan; simpan CSV | Jalan |
| Notebook 02 | `train_test_split` acak 80/20; TF-IDF 3.000 + OneHot + Scaler; Ridge / RF / MLP; target log1p; plot aktual vs prediksi + koefisien Ridge; simpan joblib | Jalan |
| Hasil tim | Ridge MAE **$21.907**, R² 0,587 (terbaik); RF $21.959; MLP $22.711 (R² 0,19, belum konvergen) | — |
| app.py / requirements.txt | Kosong | Belum |

**Penilaian umum:** kerangka pipeline sudah benar arahnya (target log, ColumnTransformer, model disimpan). Tapi rancangan **belum menjawab RQ1** (tidak ada perbandingan tabular vs teks vs fusi), dan **cara evaluasinya bocor**, sehingga angka $21.907 terlalu optimistis.

## 2. Temuan dari data asli (Tahap 0)

| Cek | Hasil | Dampak |
|---|---|---|
| Lowongan bergaji | 36.073 dari 123.849 (29%) | Cukup (≥5.000), tapi ada bias seleksi |
| Setelah filter tim | 35.509; setelah buang duplikat persis **34.036** | 1.473 duplikat (judul+deskripsi+perusahaan) |
| `pay_period` | YEARLY 57%, HOURLY 41%, MONTHLY 1,4%, WEEKLY 0,5% | Gaji per jam dikali 2.080 → asumsi full-time |
| Label janggal | 419 YEARLY dengan angka < 1.000; 30 HOURLY > 500 | Perlu aturan pembersihan |
| Deskripsi memuat "$angka" | **72%** | Risiko kebocoran target lewat teks |
| Perusahaan unik | 10.223 (495 tanpa company_id); perusahaan terbesar 350 lowongan | Perlu split per perusahaan |
| Waktu posting | `listed_time` 24 Mar – 20 Apr 2024 (hanya 1 baris di Maret; 60% menumpuk di 17–19 Apr); `original_listed_time` Des 2023–Apr 2024 (98,5% April 2024) | **Tren bulanan tidak bisa dianalisis di data ini** → diuji lewat RQ4 |
| `skills_desc` | 99% kosong | Jangan diandalkan |
| `job_skills.csv` | Hanya 35 kategori kasar (IT, Sales, Management, …) | RQ2 butuh kamus skill dari deskripsi |
| `remote_allowed` | 87% kosong (hanya ada nilai 1) | Kosong ≠ tidak remote → kategori "Unknown" |
| Lokasi | 100% AS (data bergaji). 83% format "Kota, ST" → 50 state + DC; sisanya "United States" saja (2.552) atau nama area metro. CA 19,5%, NY 10,1%, TX 6,6% | Fitur state layak dipakai; area metro dipetakan ke state, sisanya "Unknown" |
| Skewness gaji | 1,68 (asli) → 0,10 (log) | Target log sudah tepat |

## 3. Kelemahan rancangan saat ini & solusi yang dipilih

| # | Kelemahan | Bukti | Solusi yang dipilih |
|---|---|---|---|
| 1 | **`views` & `applies` dipakai sebagai fitur.** Keduanya baru diketahui *setelah* lowongan tayang; di aplikasi pengguna tidak bisa mengisinya. | Contoh prediksi di notebook 02 harus mengisi views=50, applies=10 | Masuk daftar **kolom terlarang** bersama `expiry`, `closed_time`, `min/med/max_salary` |
| 2 | **Split acak** → lowongan dari perusahaan yang sama ada di train & test (template deskripsi mirip) | Split per perusahaan menaikkan MAE $21.907 → $23.684 (+8%) | `GroupShuffleSplit` (test 20%, dibekukan) + `GroupKFold(5)` per `company_id` |
| 3 | **Angka gaji di deskripsi tidak di-masking**; `clean_text` justru mempertahankan digit | 72% deskripsi memuat "$angka"; fusi tanpa masking MAE $21.551 vs dengan masking $22.153 | Regex masking angka gaji → token `salmask` sebelum TF-IDF; laporkan ablation dengan/tanpa masking |
| 4 | **Tidak ada ablation** → RQ1 belum terjawab | Hanya model fusi yang dilatih | Latih set fitur T, Judul, Teks, T+Teks dengan model & budget sama |
| 5 | **Fitur tabular di dalam teks** (`skill_name`, `industry_name` digabung ke combined_text) | Modalitas tercampur | Teks = judul + deskripsi saja; skill & industri masuk blok tabular |
| 6 | **Imputasi menyesatkan**: `remote_allowed` NaN→0, `company_size` NaN→0 diperlakukan angka | 87% remote kosong | Kategori "Unknown" eksplisit; company_size sebagai kategori |
| 7 | **Fitur penting belum dipakai**: state (lokasi), industri, pay_period | Tabular saja: MAE $30.136 dengan fitur ini | Tambahkan; pay_period diuji dengan/tanpa (ablation) |
| 8 | **Perbandingan model tidak adil**: MLP `max_iter=15` belum konvergen; tanpa tuning & CV | ConvergenceWarning di notebook | MLP dibuang (atau dilatih benar jika waktu cukup); tambah HistGradientBoosting/XGBoost; tuning 20–30 iterasi per model |
| 9 | **Tidak ada baseline** | — | Median global (MAE $41.821) & median per (experience × state) |
| 10 | **Evaluasi satu angka tanpa ketidakpastian** | — | CV mean ± std, test sekali, bootstrap CI 95% untuk ΔMAE (resampel per perusahaan) |
| 11 | **Interpretasi pakai koefisien Ridge mentah** pada fitur dengan skala berbeda (TF-IDF vs one-hot vs scaled) | Plot top fitur notebook 02 | SHAP pada model tree (tabular + flag skill); top term Ridge hanya di blok teks |
| 12 | **Duplikat & label gaji janggal tidak dibersihkan** | 1.473 duplikat; 419 YEARLY < 1.000 | Dedup + aturan cek label sebelum split |
| 13 | **Rencana tren bulanan AI** di catatan lama | Data hanya ±4 minggu, hanya AS | Diganti: premi skill AI/ML (cross-sectional) di RQ2 + **RQ4: uji model pada data 2025–2026 & Inggris** |

## 4. Rancangan yang disempurnakan

### Pertanyaan penelitian
- **RQ1 (utama):** Apakah fusi teks + tabular menurunkan MAE dibanding tabular saja dan teks saja? Kriteria: CI 95% bootstrap ΔMAE < 0.
- **RQ2:** Skill apa yang berasosiasi dengan premi gaji setelah dikontrol senioritas, lokasi, industri? (OLS log-gaji, premi = exp(β) − 1, koreksi FDR, support ≥ 50.) Asosiasi, bukan sebab.
- **RQ3:** Apakah cluster peran dari teks lowongan punya distribusi gaji yang berbeda? (KMeans, Kruskal–Wallis + ukuran efek.)
- **RQ4 (generalisasi):** Seberapa jauh akurasi model yang dilatih pada lowongan April 2024 turun saat dipakai untuk lowongan 2025–2026 (AS) dan negara lain (Inggris)? (MAE, MdAPE, Spearman ρ, bias median per periode; bootstrap CI.) Data uji dari MotherDuck, **tidak dipakai untuk melatih**.

### Alur
1. **Data & pembersihan** — USD, `normalized_salary` $15k–$500k, buang label janggal & duplikat, parse state, join industri & ukuran perusahaan, buang kolom terlarang. Output `clean.parquet`: **34.013 baris** (35.509 → buang 23 label janggal → buang 1.473 duplikat), split dibekukan 26.986 train / 7.027 test. Diimplementasikan di `fp-datmin/multimodal-salary-prediction/scripts/build_dataset.py`.
2. **EDA** — distribusi (asli & log), gaji per senioritas/state/industri/work type, bias seleksi (bergaji vs tidak), panjang teks, cek angka gaji di teks.
3. **Split dibekukan** — test 20% per perusahaan; 5-fold GroupKFold di train. Semua transformasi di-fit di dalam fold (Pipeline).
4. **Fitur** — T: experience, work type, remote, state, industri, ukuran perusahaan, pay_period. Teks: judul + deskripsi (masked), TF-IDF uni+bigram (opsional: embedding MiniLM 384-dim, dihitung sekali). Skill: flag dari kamus.
5. **Model** — baseline median; Ridge (teks TF-IDF); HistGradientBoosting / XGBoost (tabular + SVD teks/embedding). Budget tuning sama.
6. **Evaluasi** — MAE & MedAE (USD), RMSE, R² (log); per kelompok (pay_period, senioritas); bootstrap CI.
7. **RQ2 & RQ3** — kamus skill 150–300 istilah (+ sub-analisis skill AI/ML), OLS terkontrol (SHAP tidak dipakai: OLS sudah menjawab RQ2 dan lebih mudah dijelaskan); KMeans k=8–20 di TF-IDF-SVD/embedding, label cluster dari top term.
8. **RQ4 — uji generalisasi** — ekstraksi gaji dari teks MotherDuck (regex + cek manual 100 sampel), filter peran data yang sama di kedua sumber, model teks final (dan teks + state) diuji per periode (2025 H1, 2025 H2, 2026) dan di Inggris. Fusi penuh tidak bisa diuji di sini karena MotherDuck hanya punya judul, lokasi, deskripsi.
9. **Aplikasi Streamlit** — input: judul, deskripsi, senioritas, work type, state, remote, industri, ukuran perusahaan → estimasi gaji + rentang (quantile), skill yang menaikkan prediksi. **Tanpa views/applies.**

### Hasil uji awal (sudah dikoreksi, satu split)

| Set fitur | MAE (USD) | R² (log) |
|---|---|---|
| Baseline median | 41.821 | — |
| Tabular saja | 30.136 | 0,460 |
| Tabular tanpa pay_period | 31.740 | 0,386 |
| Teks: judul saja | 24.943 | 0,610 |
| Teks: judul + deskripsi | 22.661 | 0,694 |
| **Fusi tabular + teks** | **22.153** | **0,709** |
| Fusi tanpa pay_period | 22.328 | 0,705 |
| Fusi tanpa masking (cek kebocoran) | 21.551 | 0,727 |

Bacaan: teks memberi lompatan terbesar; fusi menambah sedikit (~$500) di atas teks saja — inilah yang harus diuji signifikansinya dengan CV + bootstrap.

### Pembagian kerja
Kelompok 3 orang → lihat **bagian 8**, versi minimal untuk anggota (Rayyan: persiapan, data, RQ4, integrasi · Anggota 2: RQ1 · Anggota 3: RQ2 + RQ3). Pembagian lama 5 orang (A–E) tidak dipakai lagi.

### Jadwal (versi 2 minggu, sesuai sisa waktu; rincian per orang di bagian 8)
| Waktu | Kegiatan | Output |
|---|---|---|
| Hari 1–3 | Pembersihan, EDA, split dibekukan; data uji 2025–26 (ekstraksi gaji + cek manual) | `clean.parquet`, `splits.parquet`, `test_2025_26.parquet`, notebook EDA |
| Hari 4–7 | Ablation T / Teks / Fusi × Ridge, HGB; tuning; kamus skill v1 | Tabel CV |
| Hari 8–10 | Test + bootstrap; RQ2 (OLS terkontrol); RQ3 (KMeans); RQ4 (uji 2025–26 & Inggris) | Tabel final, grafik |
| Hari 11–14 | Streamlit, laporan, slide, buffer | App, laporan, repo |

### Risiko tersisa
- Bias seleksi: hanya 29% lowongan mencantumkan gaji → hasil berlaku untuk lowongan yang transparan gaji.
- Gaji per jam dikonversi ×2.080 → part-time ikut "disetahunkan".
- Data latih hanya AS, April 2024 (24 Mar – 20 Apr) → diimbangi uji generalisasi RQ4, tapi itu hanya untuk lowongan bidang data.
- Masking regex tidak sempurna → laporkan dengan/tanpa masking.
- Label gaji data uji RQ4 hasil ekstraksi regex dari teks → lebih berisik dari kolom gaji resmi; wajib cek manual 100 sampel dan laporkan presisinya.
- Sumber asli & lisensi korpus MotherDuck tidak dicantumkan di halamannya → dipakai hanya sebagai data uji, disebut terang di laporan.
- Komposisi sumber berbeda (MotherDuck vs LinkedIn) → penurunan akurasi tidak murni efek waktu; bandingkan juga per periode di dalam MotherDuck (2025 H1 vs 2026).

## 5. RQ4 — Data uji 2025–2026 & uji awal

### Sumber data uji
- **MotherDuck `job_postings`** (dokumentasi: motherduck.com/docs/getting-started/sample-data-queries/job-postings/): 199.999 lowongan **bidang data** (analyst, data, BI, ML, engineer, dll.), tayang **1 Jan 2025 – 23 Agu 2026**, deskripsi lengkap, 20 file Parquet publik (231 MB). Kolom: `job_id, listed_date, title, location, description`. **Tidak ada kolom gaji, perusahaan, atau negara**; sumber asli & lisensi tidak disebut.
- Setelah dedup (job_id, lalu judul+deskripsi): 164.602 lowongan. Negara terbanyak: AS 30%, Inggris 19%, Singapura 9%, Prancis 8%, Australia 7%, Belanda 7%.
- Kenapa bukan scraping LinkedIn sendiri: dilarang User Agreement LinkedIn apa pun tujuannya.

### Cara membangun data uji
1. Negara/state dari teks lokasi ("Kota, ST" → AS + state; area metro besar dipetakan ke state).
2. Gaji dari deskripsi dengan regex: simbol mata uang + angka/rentang; per jam hanya jika ada kata "hour/hr" (×2.080), per bulan ×12, tahunan jika ≥ 15.000; angka yang diikuti "million/billion/M/B/+" dibuang. Nilai = titik tengah rentang.
3. Filter: AS + USD + $15k–$500k → **29.320 lowongan (59% lowongan AS)**; 88% tahunan, 12% per jam. Inggris + GBP: 6.086.
4. Filter peran data yang sama di kedua sumber (regex judul: data, analyst, analytics, scientist, ML, AI, BI, …): MotherDuck AS 28.442; LinkedIn 2024 2.576 (test: 559).
5. Angka gaji di teks **di-masking** dengan fungsi yang sama seperti data latih (labelnya berasal dari teks itu sendiri, jadi ini wajib).
6. **Sudah dilakukan (2026-12-01):** cek manual 3 × 100 sampel → ekstraktor diperbaiki v1 → v3; presisi v3 di sampel baru 94%. Lihat bagian 9.

### Hasil uji awal (Ridge + TF-IDF judul+deskripsi masked, dilatih di LinkedIn 2024 split per perusahaan)

> **Usang.** Tabel ini memakai ekstraktor gaji v1 yang sering hanya mengambil batas bawah rentang. Hasil akhir: bagian 9.

| Data uji | n | MAE (USD) | MdAPE | R² (log) | Spearman ρ | Bias median |
|---|---|---|---|---|---|---|
| LinkedIn 2024 test, semua peran | 7.089 | 22.661 | 18,9% | 0,694 | 0,845 | +1,2% |
| LinkedIn 2024 test, peran data | 559 | 23.057 | 16,9% | 0,547 | 0,729 | +1,0% |
| **MotherDuck AS 2025–26, peran data** | **28.442** | **33.495** | **19,2%** | **0,473** | **0,710** | +3,1% |
| · 2025 H1 | 8.287 | 33.020 | 19,1% | 0,481 | 0,712 | +2,6% |
| · 2025 H2 | 8.541 | 33.014 | 19,0% | 0,473 | 0,719 | +2,8% |
| · 2026 (Jan–Agu) | 11.614 | 34.189 | 19,5% | 0,466 | 0,702 | +3,7% |
| MotherDuck Inggris (GBP) | 5.948 | — | — | — | 0,641 | — |

Menambah fitur state hampir tidak mengubah hasil (MAE AS 2025–26 33.471).

**Bacaan:**
- MAE naik ±45% ($23k → $33k), tapi gaji lowongan data 2025–26 juga lebih tinggi (median $102k → $135k). **Error relatif (MdAPE) hanya naik 17% → 19%**, dan urutan gaji masih terbaca (ρ 0,73 → 0,71).
- Di dalam 2025–2026 penurunannya kecil dan konsisten (MAE $33,0k → $34,2k; bias makin positif) → indikasi awal *drift* waktu, perlu CI bootstrap.
- Inggris: ρ 0,64 → pola "peran mana lebih mahal" sebagian ikut, tapi lebih lemah. Nilai absolut tidak dibandingkan karena beda mata uang & pasar.
- Fusi penuh tidak bisa diuji di RQ4 (MotherDuck tidak punya senioritas, industri, ukuran perusahaan) → RQ4 menguji **komponen teks** model.
- Penurunan dari LinkedIn → MotherDuck mencampur efek waktu dan efek beda sumber; karena itu perbandingan antarperiode di dalam MotherDuck juga dilaporkan.

## 6. Aplikasi Streamlit — fitur & manfaat (disetujui 2026-11-30)

**Tujuan:** mengubah model menjadi alat untuk memperkirakan gaji wajar sebuah lowongan, lengkap dengan alasannya. Menjawab masalah utama: 71% lowongan tidak mencantumkan gaji.

### Siapa yang terbantu
| Pengguna | Manfaat |
|---|---|
| Pencari kerja | Perkiraan gaji untuk lowongan yang tidak menyebut gaji; cek apakah tawaran wajar; patokan negosiasi |
| Rekruter / HR | Rentang gaji wajar saat menulis lowongan (beberapa state AS mewajibkan rentang gaji di lowongan) |
| Mahasiswa / perencanaan karier | Skill apa yang berasosiasi dengan gaji lebih tinggi di bidangnya |
| Dosen / penilai | Bukti model bisa dipakai dengan input realistis (tanpa views/applies) dan bisa dijelaskan |

### Fitur
**Wajib (MVP, sudah jalan di repo; dipegang Rayyan):**
1. **Form input** — judul, deskripsi (tempel), senioritas, tipe kerja, state, remote, industri, ukuran perusahaan. Hanya kolom yang tersedia saat lowongan dibuat.
2. **Estimasi gaji + rentang** — per tahun dan per jam; rentang dari kuantil residual model di data validasi (atau model kuantil).
3. **"Kenapa angkanya segini" (XAI)** — kata/skill di deskripsi yang paling menaikkan/menurunkan prediksi + pengaruh fitur tabular.
4. **Posisi di pasar** — sebaran gaji lowongan sejenis (senioritas / state / cluster) dengan penanda posisi estimasi.
5. **Mode cek tawaran** — masukkan angka tawaran → di bawah / di dalam / di atas rentang wajar.

**Tambahan (jika waktu cukup):**
6. **Simulasi skill (RQ2)** — "tambah Python + AWS → prediksi naik berapa"; ditulis sebagai asosiasi, bukan jaminan.
7. **Lowongan serupa** — 5 lowongan dengan teks paling mirip (cosine TF-IDF) beserta gaji aslinya.
8. **Label cluster peran (RQ3)** — "lowongan ini masuk kelompok Data Engineering".

### Kaitan dengan RQ
RQ1 → input teks + tabular (fusi) · RQ2 → simulasi skill · RQ3 → label cluster & perbandingan pasar · RQ4 → peringatan akurasi untuk data terbaru.

### Batasan yang wajib tampil di aplikasi
- Dilatih dari lowongan **AS, April 2024**; RQ4 menunjukkan gaji bidang data 2025–26 lebih tinggi → estimasi bisa terlalu rendah untuk kondisi sekarang.
- Hanya gaji AS dalam USD, bukan pasar Indonesia.
- Perkiraan pasar, bukan nasihat keputusan gaji perorangan.

### Teknis
- Model TF-IDF + Ridge (ringan) → bisa deploy gratis di Streamlit Community Cloud. Embedding MiniLM tidak dipakai di aplikasi (terlalu berat).
- Kerangka kode: `fp-datmin/multimodal-salary-prediction/app.py` (MVP fitur 1–5), model dari `scripts/train_baseline.py`.
- Model dasar aplikasi (`scripts/train_baseline.py`, fusi TF-IDF + tabular, Ridge): test MAE $22.954, MdAPE 18,1%, R² log 0,717; rentang P10–P90 mencakup 80,5% gaji asli di test (target 80%). Baseline median: MAE $43.725. Ini model aplikasi, **bukan** jawaban final RQ1.

## 7. Implementasi di repo (`fp-datmin/multimodal-salary-prediction/`)

Arsitektur & urutan kerja: `docs/ARSITEKTUR.md`. Status per 2026-12-01:

| File | Isi | Status |
|---|---|---|
| `src/salary_common.py` | Aturan bersama: kolom terlarang, masking, split, metrik, bootstrap per grup, ekstraksi gaji v3, teks clustering | Selesai |
| `scripts/build_dataset.py` | Pembersihan + split beku → `clean.parquet` (34.013) | Selesai, teruji |
| `scripts/rq1_ablation.py` | RQ1: 4 set fitur × Ridge/HGB, CV GroupKFold, test, bootstrap → `results/rq1/` | Selesai, dijalankan penuh |
| `scripts/rq2_skills.py` + `config/skills.csv` | RQ2: kamus 171 skill, OLS terkontrol, SE cluster, FDR → `results/rq2/` | Selesai; kamus menunggu cek Anggota 3 |
| `scripts/rq3_clusters.py` + `config/cluster_labels.csv` | RQ3: KMeans k=17 tanpa kalimat template/EEO, Kruskal–Wallis → `results/rq3/`, model cluster untuk app | Selesai; nama menunggu cek Anggota 3 |
| `scripts/build_motherduck_test.py` | RQ4: data uji 2025–26, ekstraksi gaji v3 | Selesai |
| `scripts/rq4_eval.py` + `config/rq4_manual_labels.csv` | RQ4: evaluasi + drift + presisi ekstraksi (3×100 sampel dicek) → `results/rq4/` | Selesai; Rayyan verifikasi acak sampel cek manual |
| `notebooks/03_eda.ipynb` | EDA lengkap + bias seleksi → `results/eda/` | Selesai |
| `scripts/train_baseline.py` | Model aplikasi (alpha dari RQ1) → `models/` | Selesai (MAE 22.427) |
| `app.py` | Streamlit fitur 1–8, versi library dikunci | Selesai, teruji AppTest; **deploy menunggu login Rayyan** |
| `docs/tugas/ANGGOTA_2_RQ1.md`, `ANGGOTA_3_RQ2_RQ3.md` | Panduan anggota + latihan tanya-jawab | Selesai |
| `docs/LAPORAN_KERANGKA.md`, `docs/draf/bab1–bab8` | Kerangka laporan + draf semua bab | Selesai (draf) |
| `notebooks/01_*`, `02_*`, `models/salary_multimodal_pipeline.joblib` | Notebook & model lama tim | **Usang** (views/applies, split acak, tanpa masking) |

**Masih TODO:**
- Anggota 2: periksa hasil RQ1 + tulis ulang bab 3–4.
- Anggota 3: cek kamus skill & nama cluster + tulis ulang bab 5.
- Rayyan: verifikasi acak cek manual RQ4, deploy, satukan laporan, perbarui PPT (nama anggota, slide peran, angka RQ4 baru), push ke GitHub.

## 8. Pembagian kerja 3 orang, versi minimal untuk anggota (2026-12-01)

Menggantikan pembagian 5 orang (A–E) di bagian 4. Kelompok berisi 3 orang, dan hanya Rayyan yang punya Claude Code. Disepakati versi **minimal**: beban Anggota 2 dan 3 ditekan ke ±4–6 jam per orang.

### Prinsip
- **Rayyan (dibantu Claude Code) menyiapkan semuanya**:
  - skrip siap jalan, dan menjalankan komputasi yang berat;
  - hasil (tabel CSV + grafik PNG) di `results/`;
  - **usulan** kamus skill dan nama cluster;
  - **draf** setiap bab laporan.
- **Anggota 2 dan 3 memeriksa, menyetujui, dan memiliki bagiannya**:
  - menyetujui atau mengganti usulan;
  - **menulis ulang draf bab dengan bahasa sendiri**;
  - mempresentasikan bagiannya.
- **Batas bawah yang tidak dilepas**: setiap anggota paham alasan metodenya dan bisa menjawab pertanyaan dosen tentang bagiannya. Karena itu latihan tanya-jawab wajib.
- **Aturan bantuan AI**: cek aturan dosen soal bantuan AI dalam laporan. Jika dilarang, draf dari Rayyan hanya berupa **kerangka poin**, bukan kalimat jadi.
- **Anggota tidak perlu menjalankan kode.** Semua yang mereka baca dan edit berupa CSV/PNG, yang bisa dibuka langsung di GitHub, dan file teks.

### Peran

| | **Rayyan** (persiapan, data, RQ4, integrasi) | **Anggota 2** (RQ1: modeling) | **Anggota 3** (RQ2, RQ3) |
|---|---|---|---|
| Menyiapkan & menjalankan | Semua skrip, EDA, komputasi RQ1–RQ4, cek manual 100 sampel RQ4, fitur aplikasi 6–8 + deploy | — | — |
| Usulan untuk diperiksa | Draf bab Metode + RQ1 | — | Kamus skill v1, nama cluster, draf bab RQ2 + RQ3 |
| Tugas anggota | Memeriksa ulang semua hasil sebelum dikirim | Baca panduan & hasil → setujui/koreksi → tulis ulang bab Metode + RQ1 → latihan tanya-jawab | Baca panduan & hasil → setujui/ganti skill & nama cluster → tulis ulang bab RQ2 + RQ3 → latihan tanya-jawab |
| Bab laporan (versi akhir) | Pendahuluan, Data & pembersihan, RQ4, Aplikasi, Kesimpulan; menyatukan semua bab | Metode + Hasil RQ1 | Hasil RQ2 + RQ3 |
| Presentasi | Latar, data, RQ4, demo aplikasi | Metode + RQ1 | RQ2 + RQ3 |
| Perkiraan beban | ±30–35 jam (sebagian besar dikerjakan Claude Code; Rayyan memeriksa & menyatukan) | **±4–5 jam** | **±5–6 jam** |

Rincian beban anggota:

| Kegiatan | Anggota 2 | Anggota 3 |
|---|---|---|
| Baca panduan + hasil | 1–2 jam | 1–2 jam |
| Periksa usulan (skill, nama cluster) | — | ±1 jam |
| Tulis ulang draf bab dengan bahasa sendiri | ±2 jam | 2–3 jam |
| Latihan tanya-jawab | ±1 jam | ±1 jam |

### Paket yang disiapkan Rayyan

| Paket | Skrip | Hasil (di repo, kecil) | Untuk anggota |
|---|---|---|---|
| RQ1 | `scripts/rq1_ablation.py`: set fitur T / judul / judul+deskripsi / fusi × Ridge (+ HGB dengan teks diringkas SVD bila waktu cukup), GroupKFold 5 + tuning, test sekali, bootstrap per perusahaan untuk ΔMAE | `results/rq1/cv_table.csv`, `test_table.csv`, `bootstrap_delta.csv`, `per_group.csv`, `fig_ablation.png` | `docs/tugas/ANGGOTA_2_RQ1.md` + `docs/draf/bab_metode_rq1.md` |
| RQ2 | `scripts/rq2_skills.py`: kamus `config/skills.csv` → flag skill → OLS log-gaji (kontrol senioritas, state, industri, work type), premi = exp(β) − 1, FDR, support ≥ 50 | `results/rq2/premi_skill.csv`, `fig_top_skill.png`, `skill_contoh.csv` (cuplikan teks per skill untuk cek salah tangkap) | `docs/tugas/ANGGOTA_3_RQ2_RQ3.md` + `docs/draf/bab_rq2_rq3.md` |
| RQ3 | `scripts/rq3_clusters.py`: TF-IDF → SVD → KMeans (k = 8–20, silhouette), kata khas per cluster, Kruskal–Wallis + ε²; nama usulan di `config/cluster_labels.csv` | `results/rq3/cluster_terms.csv`, `cluster_salary.csv`, `fig_cluster_box.png` | sama |
| RQ4 | `scripts/rq4_eval.py`: metrik per periode & Inggris + bootstrap CI, presisi ekstraksi dari cek manual | `results/rq4/*.csv`, `fig_rq4.png` | — |
| Laporan | `docs/LAPORAN_KERANGKA.md`: urutan bab, tempat tabel/grafik | — | semua |

Isi panduan tiap anggota (`docs/tugas/`):
1. **Tujuan** bagian ini dalam satu paragraf.
2. **File yang dibaca** dan cara membukanya di GitHub.
3. **Daftar cek singkat**: apa yang harus disetujui atau dikoreksi, misalnya "semua model lebih baik dari baseline median" atau "skill yang cuplikannya salah tangkap dihapus".
4. **Penjelasan "kenapa begini"**:
   - split per perusahaan;
   - masking gaji;
   - log-gaji;
   - bootstrap;
   - asosiasi ≠ sebab.
5. **8–10 pertanyaan latihan presentasi** beserta poin jawabannya.

### Akses data
- `clean.parquet` (126 MB) dan `test_2025_26.parquet` (85 MB) melebihi batas GitHub (100 MB per file). File ini dibagikan lewat Google Drive kelompok, hanya jika ada anggota yang ingin menjalankan sendiri.
- Untuk tugas anggota, semua yang dibutuhkan ada di `results/`, `config/`, `docs/tugas/`, dan `docs/draf/`.

### Jadwal & serah terima (Hari 1 = hari pembagian disetujui)

| Hari | Rayyan | Anggota 2 | Anggota 3 |
|---|---|---|---|
| 1–3 | Paket RQ1 + panduan + jalankan penuh; paket RQ2/RQ3 + usulan skill & nama cluster; EDA | — | — |
| 4–5 | Cek manual RQ4; evaluasi RQ4; draf semua bab | Baca panduan & hasil RQ1, kirim koreksi | Periksa daftar skill & nama cluster, kirim persetujuan/koreksi |
| 6–8 | Jalankan ulang final; fitur aplikasi 6–8; kerangka laporan | Tulis ulang bab Metode + RQ1 | Tulis ulang bab RQ2 + RQ3 |
| 9–11 | Satukan laporan; deploy; slide final | — | — |
| 12–14 | Buffer; latihan presentasi bersama | Latihan tanya-jawab | Latihan tanya-jawab |

**Titik serah terima:**

| Hari | Yang harus selesai |
|---|---|
| 3 | Paket & draf diterima anggota |
| 5 | Persetujuan/koreksi dari anggota |
| 8 | Bab versi anggota masuk |
| 11 | Laporan & aplikasi final |

### Definisi "selesai"
- **Anggota 2:** bab Metode + RQ1 versi sendiri sudah masuk, dan bisa menjelaskan:
  - kenapa split dilakukan per perusahaan;
  - kenapa angka gaji di teks di-masking;
  - apakah fusi terbukti lebih baik, dan apa dasarnya (CI bootstrap).
- **Anggota 3:** daftar skill dan nama cluster sudah disetujui. Bab RQ2 + RQ3 versi sendiri sudah masuk. Bisa menjelaskan:
  - skill mana yang paling berasosiasi dengan gaji, dan kenapa itu bukan hubungan sebab;
  - apa beda gaji antar-cluster.
- **Rayyan:** semua skrip & hasil ada di repo, RQ4 selesai, aplikasi ter-deploy, laporan tersatukan.

### Jika waktu mepet (urutan pemotongan)
Tidak menambah beban anggota; memotong pekerjaan Rayyan:
1. Uji Inggris di RQ4.
2. Model HGB di RQ1 (Ridge saja sudah cukup menjawab RQ1).
3. Fitur aplikasi 7 (lowongan serupa).

## 9. Hasil akhir (2026-12-01)

Semua angka dari `fp-datmin/multimodal-salary-prediction/results/`. Rincian dan pembahasan: `docs/draf/bab4–bab6`.

### RQ1 — fusi vs teks vs tabular (test 7.027 lowongan, perusahaan belum pernah dilihat)
| Set fitur | Ridge MAE | Ridge MdAPE | HGB MAE |
|---|---|---|---|
| Baseline median | 43.725 | 41,3% | — |
| Tabular | 30.575 | 26,0% | 29.343 |
| Judul | 25.473 | 20,0% | 27.474 |
| Judul + deskripsi | 23.131 | 18,1% | 23.851 |
| **Fusi** | **22.427** | **17,6%** | **22.509** |

- Fusi − teks:
  - Ridge −$704, CI 95% [−1.070; −341];
  - HGB −$1.341, [−1.990; −712];
  - signifikan di kedua model, tetapi kecil.
- Teks − tabular: −$7.445, sumbangan terbesar.
- Tanpa masking: MAE $21.901 (lebih "baik" $526 karena bocor) → masking terbukti diperlukan.
- pay_period tidak menambah akurasi bila teks sudah ada.

### RQ2 — premi skill terkontrol
- 166 skill diuji, **77 signifikan** (FDR 5%): 53 positif, 24 negatif.
- R² log-gaji: 0,487 → 0,580 dengan skill.
- **Positif tertinggi:**
  - litigasi +24,5%, lisensi PE +20,1%, PhD +19,5%;
  - C++ +16,3%, GenAI/LLM +15,1%, MBA +14,3%, machine learning +12,1%.
- **Negatif:** phlebotomy −21,8%, kasir −16,6%, customer service −13,9%, forklift −10,0%.
- **Bidang data:** Python +7,3%, SQL +3,7%, AWS +7,9%; Tableau/Power BI tidak signifikan.
- **Premi terkontrol ≪ selisih mentah** (machine learning +12% vs +101%).

### RQ3 — cluster peran
- **17 cluster** setelah kalimat template & EEO dibuang. Silhouette 0,076.
- Kruskal–Wallis H = 13.779, **ε² = 0,40**.
- R² log-gaji senioritas + state 0,282 → ditambah cluster 0,512.
- **Median:**
  - tertinggi: bisnis/analitik/produk $137.500, software/IT $135.200;
  - terendah: ritel $42.640, gudang $44.408.

### RQ4 — generalisasi (model teks, lowongan bidang data)
| Data uji | n | MdAPE | Spearman | Bias median | Median gaji |
|---|---|---|---|---|---|
| LinkedIn 2024 test, peran data | 557 | 18,0% | 0,757 | +0,5% | $105.000 |
| MotherDuck AS 2025–26 | 29.928 | **17,5%** | **0,737** | −0,4% | $142.000 |
| · 2025 H1 / H2 / 2026 | 8.746 / 9.073 / 12.109 | 17,4 / 17,2 / 17,8% | 0,741 / 0,750 / 0,726 | −1,8 / −0,6 / +0,6% | — |
| MotherDuck Inggris (GBP) | 7.113 | — | 0,707 | — | £65.000 |

- **Error relatif bertahan**: selisih LinkedIn → MotherDuck tidak signifikan. MAE dolar naik karena gaji di data uji lebih tinggi.
- **Drift kecil tapi signifikan** dari 2025 H1 ke 2026: bias +2,3 poin [1,4; 3,1], Spearman −0,016.
- **Presisi ekstraksi gaji** (cek manual): v1 86% → v2 90% (sampel baru) → **v3 94%** (sampel baru). Label v1 yang bias ke batas bawah adalah penyebab "penurunan 17% → 19%" di uji awal.

### Model aplikasi
Fusi Ridge alpha 3: MAE $22.427, MdAPE 17,6%, R² log 0,730, rentang P10–P90 mencakup 81,2% gaji asli di test.
