# Bahan Presentasi Progres — 2 Desember 2026, 09.00

> **Untuk Catherine & Fauzan:** Rayyan sedang sakit dan tidak hadir. File ini berisi **semua bahan presentasi progres**, disusun mengikuti 11 poin wajib dari dosen. Setiap poin memuat isi slide, angka, letak grafiknya, dan catatan bicara.
> Semua angka diambil dari `results/` (hasil skrip, bukan ketikan ulang). Penjelasan lebih panjang ada di `docs/draf/bab1–bab8`.
> File PPT: `docs/PPT_Progres_Multimodal_Salary.pptx` (setelah selesai dibuat).

**Pembagian bicara (usulan, boleh ditukar):**

| Poin | Pembicara |
|---|---|
| 1–6: judul, latar, state of the art, dataset, EDA, preprocessing | **Catherine** |
| 7–11: metodologi, hasil, evaluasi, rencana, referensi | **Fauzan** |

Kalau ditanya soal hal teknis yang tidak ada di file ini, jawab: "detailnya ada di repo (`docs/draf/`) dan akan dijelaskan lengkap di laporan akhir".

---

## 1. Judul proyek, anggota, pembagian tugas

**Judul:** *Multimodal Salary Prediction: Fusi Teks dan Atribut Tabular untuk Prediksi Gaji dari Lowongan LinkedIn*

| Nama | NRP |
|---|---|
| Catherine Aprilia H | 5054251012 |
| Fauzan Tamma H.K | 5054251035 |
| Rayyan Muhtar Ali | 5054251051 |

**Pembagian tugas:**

| Anggota | Tugas |
|---|---|
| **Rayyan** | Data & pembersihan, EDA, skrip RQ1–RQ4, evaluasi RQ4 + cek manual label, aplikasi Streamlit, integrasi laporan |
| **Catherine & Fauzan** | Pemeriksaan & penulisan **RQ1** (metode + ablation teks vs tabular) dan **RQ2 + RQ3** (premi skill, cluster peran): cek hasil, setujui kamus skill & nama cluster, tulis bab, presentasi |
| Semua | Laporan akhir, presentasi, latihan tanya-jawab |

Catatan bicara: "Proyek awal tim dimulai dari notebook prediksi gaji (25 Nov). Sejak itu rancangannya kami sempurnakan dan dipecah menjadi 4 pertanyaan penelitian."

---

## 2. Latar belakang & domain masalah

- **Masalah:** gaji adalah informasi yang paling dicari pencari kerja, tetapi **hanya 29%** lowongan LinkedIn di dataset kami yang mencantumkan gaji (36.073 dari 123.849).
- **Urgensi:**
  - pencari kerja sulit menilai apakah lowongan/tawaran wajar;
  - perusahaan butuh patokan rentang gaji, terutama di state AS yang mewajibkan transparansi gaji (CA, NY, WA, CO);
  - deskripsi lowongan memuat informasi (tanggung jawab, skill, tingkat keahlian) yang tidak ada di kolom terstruktur, tetapi jarang dipakai secara adil dalam model prediksi gaji.
- **Tujuan:**
  1. Membangun model prediksi gaji yang **bebas kebocoran data** dari teks + atribut tabular.
  2. Mengukur sumbangan teks vs tabular secara adil.
  3. Mengukur premi skill secara terkontrol dan memetakan kelompok peran.
  4. Menguji apakah model masih akurat di data yang lebih baru (2025–2026) dan negara lain.
- **Rumusan masalah (RQ):**

  | RQ | Pertanyaan |
  |---|---|
  | **RQ1 (utama)** | Apakah fusi teks (judul + deskripsi) + tabular lebih akurat daripada tabular saja atau teks saja? |
  | RQ2 | Skill apa yang berasosiasi dengan premi gaji setelah senioritas, lokasi, industri dikontrol? |
  | RQ3 | Apakah kelompok peran yang terbentuk dari teks lowongan berbeda distribusi gajinya? |
  | RQ4 | Seberapa jauh akurasi model (dilatih April 2024) bertahan di lowongan 2025–2026 dan di Inggris? |

- **Potensi penerapan:** aplikasi web (Streamlit) untuk memperkirakan gaji wajar sebuah lowongan, lengkap dengan rentang, alasan prediksi, posisi di pasar, cek tawaran, simulasi skill, dan lowongan serupa. Pengguna: pencari kerja, HR/rekruter, mahasiswa.

---

## 3. State of the art / studi literatur

Semua paper di bawah terbit di **IEEE** atau **ScienceDirect (Elsevier)** pada 2022–2026. Isi tabel diambil dari **abstrak resmi** paper (dicek 2 Des 2026 lewat OpenAlex/Semantic Scholar); DOI lengkap di poin 11.

### 3a. Prediksi gaji

| Paper | Metode | Dataset | Hasil | Perbedaan dengan kami |
|---|---|---|---|---|
| Ather dkk., 2024 (IEEE IIPEM) | Analisis tren & skill; Logistic Regression untuk **kelas rentang** gaji dari deskripsi + pengalaman; model koordinat geografis | Lowongan AI/ML di AS, 2022–2024 | Python & ML paling dicari; disparitas antarwilayah besar; abstrak tidak menyebut angka akurasi | Kami memprediksi gaji **kontinu** untuk **semua bidang**, dengan ablation teks vs tabular dan evaluasi anti-kebocoran |
| Anderson dkk., 2024 (IEEE ICIC) | Random Forest, XGBoost, ensemble (stacking, bagging, voting) | Kaggle Glassdoor & DS Salaries | Glassdoor: MAE 15.376, MAPE 15,88%, R² 0,38. DS Salaries: MAE 38.361, R² 0,44 | Mereka hanya fitur tabular; kami menambahkan **teks deskripsi penuh** dan menguji di perusahaan yang tidak pernah dilihat model |
| Haseeb dkk., 2024 (IEEE ICCES) | Regresi linear, Random Forest, neural network; fitur skill data science (Python, SQL, ML) | Lowongan bidang data science (abstrak tidak merinci) | Random Forest terbaik, R² 0,971 | R² setinggi itu tanpa keterangan cara split; kami memakai split **per perusahaan** + masking angka gaji agar angka evaluasi jujur |
| Agarwal dkk., 2026 (Knowledge-Based Systems) | Dua tahap: klasifikasi kelas gaji → regresi (RF, XGBoost, AdaBoost, DT); interval **conformal** (MAPIE); SHAP; aplikasi web | Survei lulusan AS (NSCG 2003–2019), n = 25.614 | RF terbaik: R² 74,35%, RMSE $13.900 | Data survei tabular; kami memakai **teks lowongan** + tabular. Ide rentang prediksi + penjelasan + aplikasi web sejalan dengan aplikasi kami |
| Rahman dkk., 2023 (IEEE STI) | Sistem prediksi **judul pekerjaan** dari deskripsi teks + estimasi rentang gaji berbasis pengalaman | Lowongan IT | Akurasi prediksi judul 95,63% | Mereka memprediksi judul lalu menempelkan rentang gaji; kami memprediksi gaji langsung dari teks |

### 3b. Skill, okupasi, dan metodologi

| Paper | Metode | Dataset | Hasil | Relevansi |
|---|---|---|---|---|
| Stephany & Teutloff, 2024 (Research Policy) | Model nilai skill berbasis **komplementaritas** | 962 skill | Skill AI menaikkan upah rata-rata **21%** | Pembanding RQ2. Hasil kami (terkontrol): Generative AI/LLM +15,1%, machine learning +12,1% |
| Bone dkk., 2025 (Technological Forecasting & Social Change) | Regresi upah pada skill vs gelar | ±11 juta lowongan Inggris 2018–2024 | Premi skill AI 23%, gelar PhD 33%; syarat gelar untuk peran AI turun 15% | Pembanding RQ2 (kami: PhD +19,5%, MBA +14,3%) |
| Dixon dkk., 2023 (Patterns) | NLP: model asosiasi kode okupasi, skill, judul, deskripsi (paket `sockit`) | 42 juta lowongan AS (2019, 2021) | Model okupasi terbuka untuk lowongan & CV | Pembanding RQ3. Kami membuat kelompok peran tanpa label (TF-IDF + KMeans), ringan di CPU, dan mengaitkannya ke gaji |
| Kapoor & Narayanan, 2023 (Patterns) | Survei kebocoran data di sains berbasis ML | 294 paper di 17 bidang | 8 jenis kebocoran; setelah diperbaiki, model kompleks sering tidak lebih baik dari model sederhana | Dasar **aturan anti-kebocoran** kami (kolom terlarang, split per perusahaan, masking) |
| Shwartz-Ziv & Armon, 2022 (Information Fusion) | Perbandingan model deep learning vs XGBoost | Berbagai dataset tabular | XGBoost lebih baik dari model deep dan butuh tuning lebih sedikit | Alasan memakai model klasik (Ridge, gradient boosting), bukan deep learning |

### 3c. Celah penelitian (posisi kami)
1. Kebanyakan studi prediksi gaji memakai **fitur tabular saja** dan tidak mengukur sumbangan teks secara adil (model dan anggaran tuning sama).
2. Evaluasi sering **rentan bocor**: split acak (perusahaan sama di train & test), atau angka gaji yang tertulis di deskripsi ikut dibaca model.
3. Jarang ada **uji ke data waktu berbeda** (apakah model 2024 masih berlaku 2025–2026).

**Kontribusi kami:** ablation teks vs tabular vs fusi dengan evaluasi anti-kebocoran + uji bootstrap; premi skill terkontrol dari kamus 171 skill; uji generalisasi ke data 2025–2026 dan Inggris; aplikasi Streamlit.

---

## 4. Dataset & sumber data

| | Data utama | Data uji tambahan (RQ4) |
|---|---|---|
| **Sumber** | Kaggle *LinkedIn Job Postings (2023–2024)* (arshkon) | MotherDuck `job_postings` (data publik) |
| **Jenis** | Multimodal: **teks** (judul, deskripsi) + **tabular** | Teks (judul, lokasi, deskripsi), tanpa kolom gaji |
| **Jumlah** | 123.849 lowongan × 31 kolom; semua di AS; tayang 24 Mar – 20 Apr 2024. Setelah dibersihkan: **34.013** lowongan bergaji | 199.999 lowongan bidang data, Jan 2025 – Agu 2026, ±58 negara. Terpakai: **29.928** (AS) + **7.113** (Inggris) |
| **Tabel pendukung** | Perusahaan, ukuran perusahaan, industri, kategori skill | — |

**Fitur/atribut yang dipakai:**
- **Teks:** `title`, `description`.
- **Tabular:** senioritas (`formatted_experience_level`), tipe kerja (`formatted_work_type`), remote, state (dari `location`), industri, ukuran perusahaan, `pay_period`.
- **Target:** gaji tahunan USD (`normalized_salary`), dimodelkan dalam log.
- **Dibuang (bocor):** `views`, `applies`, `expiry`, `closed_time`, `min/med/max_salary`.

**Contoh data (1 baris):**

| title | company | location | senioritas | tipe | pay_period | min–max | gaji setahun |
|---|---|---|---|---|---|---|---|
| Inbound Call Center Specialist | TECHEAD | Richmond, VA | Associate | Contract | HOURLY | $18–$19 | $38.480 |

Deskripsi (potongan): *"Always Connecting, Always Evolving. If you are looking for a new opportunity and this position looks to be a fit, please apply…"*

**Alasan memilih dataset:**
- Lowongan asli (bukan sintetis), lengkap dengan **deskripsi panjang** dan atribut terstruktur → cocok untuk fusi teks + tabular.
- Cukup besar: 34 ribu lowongan bergaji dari 10.208 perusahaan.
- Tidak perlu scraping sendiri (User Agreement LinkedIn melarang scraping).
- Data MotherDuck menambah uji ke periode yang lebih baru; dataset Kaggle 2025–2026 yang kami temukan kebanyakan sintetis atau tanpa deskripsi.

---

## 5. Exploratory Data Analysis (EDA)

Notebook: `notebooks/03_eda.ipynb`. Grafik: `results/eda/`.

| Temuan | Angka | Grafik |
|---|---|---|
| Sebaran gaji miring ke kanan | Median $82.500; skewness 1,68 → **0,10 setelah log** → target dimodelkan dalam log | `results/eda/fig_sebaran_gaji.png` |
| Senioritas | Median naik dari Internship $47.840 → Entry $52.624 → Mid-Senior $108.160 → Director $165.350 → Executive $193.750; rentang di tiap level tetap lebar | `results/eda/fig_gaji_senioritas.png` |
| Satuan gaji | 41,4% per jam (median setahun $53.040), 56,6% per tahun ($102.500) | `results/eda/fig_gaji_pay_period.png` |
| Tipe kerja | Part-time $43.477, Full-time $85.000, Contract $98.800 | `results/eda/fig_gaji_tipe_kerja.png` |
| Lokasi | CA 17,6%, NY 10,4%, TX 6,2%; 10,2% hanya "United States" → Unknown | `results/eda/fig_gaji_state.png` |
| Industri | Perbedaan median gaji antarindustri | `results/eda/fig_gaji_industri.png` |
| Panjang teks | Median deskripsi **490 kata**; 90% lowongan di bawah 983 kata → informasi kaya | `results/eda/fig_panjang_teks.png` |

**Temuan penting yang mengubah rancangan:**
- **71,9% deskripsi memuat "$angka"**, sering rentang gaji itu sendiri → kalau tidak di-masking, model "mencontek" target.
- **Bias seleksi:** porsi lowongan bergaji ±50% di CA, NY, WA, CO (state dengan aturan transparansi gaji) vs ±27–32% di state lain → kesimpulan hanya berlaku untuk lowongan yang mencantumkan gaji.
- `skills_desc` 99% kosong dan `job_skills.csv` hanya 35 kategori kasar → RQ2 butuh kamus skill sendiri.
- `remote_allowed` 87% kosong (kosong ≠ tidak remote) → diberi kategori Unknown.
- Data hanya ±4 minggu → tren waktu tidak bisa dianalisis di data ini → diuji lewat RQ4 dengan data 2025–2026.

Ringkasan angka: `results/eda/ringkasan.csv`.

---

## 6. Preprocessing data

Skrip: `scripts/build_dataset.py`; aturan bersama: `src/salary_common.py`.

**Alur pembersihan (jumlah baris):**

| Tahap | Baris |
|---|---|
| Data mentah | 123.849 |
| Ada gaji (`normalized_salary`) | 36.073 |
| USD & gaji $15.000–$500.000 | 35.509 |
| Buang label janggal (YEARLY < 1.000 atau HOURLY > 500) | 35.486 |
| Buang duplikat (judul + deskripsi + perusahaan) | **34.013** |
| Split per perusahaan (dibekukan) | train 26.986 / test 7.027 |

**Penanganan sesuai karakteristik data:**

| Masalah | Penanganan |
|---|---|
| Missing value | Kategori **Unknown**, bukan 0 (kosong ≠ "tidak") |
| Noise / outlier gaji | Rentang $15k–$500k; buang label janggal |
| Duplikasi | 1.473 duplikat dibuang |
| Satuan gaji beda | Disetahunkan (per jam × 2.080, dsb.) |
| Skala target miring | Target = log(1 + gaji) |
| Kebocoran lewat teks | **Masking** angka gaji di teks → token `salmask` |
| Kebocoran lewat kolom | Kolom setelah-tayang (`views`, `applies`, dll.) dibuang |
| Lokasi tidak seragam | State diekstrak dari teks lokasi; area metro dipetakan ke state |
| Kategori jarang | Kategori < 20 kemunculan digabung |
| **Tokenisasi & vektorisasi teks** | TF-IDF unigram + bigram (maks. 20.000 fitur, `sublinear_tf`, tanpa stopword Inggris); judul saja: 5.000 fitur |
| Encoding tabular | One-hot encoding |
| Kebocoran saat transformasi | Semua transformasi di-fit **hanya di data train tiap fold** (scikit-learn Pipeline) |

Data uji RQ4 (MotherDuck): dedup 199.999 → 164.602; ekstraksi gaji dari teks deskripsi (pola teks); filter AS + USD + peran data → 29.928; masking dengan fungsi yang sama. Ekstraksi gaji dicek manual 3 × 100 lowongan → presisi **94%**.

---

## 7. Metodologi & rancangan model

**Alur penelitian:**

```
postings.csv ─► pembersihan & dedup ─► split per perusahaan (beku) ─► fitur teks (TF-IDF) + tabular (one-hot)
      │                                                                    │
      │                                     ┌──────────────────────────────┼─────────────────────┐
      ▼                                     ▼                              ▼                     ▼
     EDA                       RQ1: ablation T / Judul / Teks / Fusi   RQ2: OLS skill       RQ3: KMeans cluster
                               × Ridge & HGB, CV 5-fold, test,          terkontrol + FDR     + Kruskal–Wallis
                               bootstrap per perusahaan
                                                    │
                              RQ4: model dilatih 2024 → diuji MotherDuck 2025–2026 & Inggris
                                                    │
                                          Aplikasi Streamlit (fitur 1–8)
```

**Rancangan eksperimen RQ1 (ablation):**

| Set fitur | Isi |
|---|---|
| T | Tabular saja |
| Judul | TF-IDF judul |
| Teks | TF-IDF judul + deskripsi |
| **Fusi** | Teks + T |

**Model & alasan:**

| Model | Alasan |
|---|---|
| Baseline median | Patokan minimal |
| **Ridge regression** | Cocok untuk TF-IDF yang lebar & jarang; cepat; koefisien bisa dijelaskan (dipakai di fitur "kenapa angkanya segini") |
| **HistGradientBoosting** | Menangkap interaksi non-linear di data tabular; untuk teks dipakai ringkasan SVD 50–100 dimensi |
| Tanpa deep learning | Komputasi hanya CPU; literatur (Shwartz-Ziv & Armon, 2022) menunjukkan model pohon/klasik kuat di data tabular |

- Setiap kombinasi set fitur × model mendapat **grid tuning yang sama** (Ridge alpha ∈ {0,3; 1; 3; 10}; HGB learning rate × jumlah daun).
- **Split:** test 20% per perusahaan (GroupShuffleSplit) + GroupKFold 5 di train. Test dipakai sekali di akhir.
- **Uji signifikansi:** bootstrap 2.000× **per perusahaan** pada selisih MAE. "Fusi lebih baik" jika CI 95% selisih MAE seluruhnya < 0.
- **RQ2:** OLS log-gaji pada 171 flag skill + kontrol (senioritas, state, industri, tipe kerja, pay_period, ukuran perusahaan); premi = exp(β) − 1; SE cluster per perusahaan; koreksi FDR Benjamini–Hochberg.
- **RQ3:** TF-IDF (kalimat template/EEO dibuang) → SVD 100 → KMeans, k dipilih via silhouette (8–20); uji Kruskal–Wallis + ε².
- **RQ4:** model teks dari RQ1 diuji di MotherDuck per periode (2025 H1, 2025 H2, 2026) dan Inggris.

---

## 8. Implementasi & hasil sementara

**Implementasi:** Python 3.12, scikit-learn, pandas, statsmodels, Streamlit. Semua langkah berupa skrip yang bisa dijalankan ulang (`scripts/`), `random_state = 42`. RQ1 penuh ±13 menit di laptop (CPU).

### RQ1 — hasil di data test (7.027 lowongan dari perusahaan yang belum pernah dilihat)
Grafik: `results/rq1/fig_ablation.png`. Tabel: `results/rq1/test_table.csv`.

| Set fitur | Ridge MAE | Ridge MdAPE | R² log | HGB MAE |
|---|---|---|---|---|
| Baseline median | $43.725 | 41,3% | 0,00 | — |
| T (tabular) | $30.575 | 26,0% | 0,499 | $29.343 |
| Judul | $25.473 | 20,0% | 0,632 | $27.474 |
| Teks | $23.131 | 18,1% | 0,709 | $23.851 |
| **Fusi** | **$22.427** | **17,6%** | **0,730** | **$22.509** |

- Fusi − Teks (Ridge): **−$704**, CI 95% [−1.070; −341] → fusi lebih baik, signifikan tapi kecil.
- Teks − Tabular: −$7.445 → **teks menyumbang paling besar** (±27% MAE lebih kecil dari tabular).

### RQ2 — premi skill (terkontrol)
Grafik: `results/rq2/fig_top_skill.png`. Tabel: `results/rq2/premi_skill.csv`.
- **77 dari 166** skill signifikan (FDR 5%); R² log-gaji 0,487 → 0,580 setelah skill ditambahkan.
- Positif: Litigasi +24,5%, Lisensi PE +20,1%, PhD +19,5%, C++ +16,3%, Generative AI/LLM +15,1%, MBA +14,3%, Machine learning +12,1%.
- Negatif: Phlebotomy −21,8%, Kasir −16,6%, Customer service −13,9%.
- Selisih mentah ≠ premi: lowongan ber-"machine learning" bergaji +101% (mentah), tetapi premi terkontrol hanya +12%.

### RQ3 — cluster peran
Grafik: `results/rq3/fig_cluster_box.png`. Tabel: `results/rq3/cluster_salary.csv`.
- **17 cluster**; median gaji dari $42.640 (Ritel, toko & perhotelan) hingga $137.500 (Bisnis, analitik & produk).
- Kruskal–Wallis p < 0,001, **ε² = 0,40** (efek besar).
- Cluster menaikkan R² log-gaji dari 0,28 (senioritas + state) menjadi **0,51**.

### RQ4 — uji ke data 2025–2026
Grafik: `results/rq4/fig_rq4.png`. Tabel: `results/rq4/rq4_table.csv`.

| Data uji | n | MdAPE | Spearman ρ |
|---|---|---|---|
| LinkedIn 2024 test, peran data | 557 | 18,0% | 0,757 |
| **MotherDuck AS 2025–26, peran data** | 29.928 | **17,5%** | **0,737** |
| MotherDuck Inggris | 7.113 | — | 0,707 |

→ Error relatif **bertahan**; ada drift kecil di dalam 2025–2026 (bias naik +2,3 poin dari 2025 H1 ke 2026).

### Aplikasi Streamlit (`app.py`, sudah jalan lokal)
8 fitur: form input · estimasi + rentang 80% (di test mencakup 81,2% gaji asli) · "kenapa angkanya segini" · posisi di pasar · cek tawaran · simulasi skill (RQ2) · lowongan serupa · kelompok peran (RQ3).
Contoh: "Senior Data Analyst" (SQL, Python, Tableau) → estimasi $141.449, rentang $100.165–$200.542.

---

## 9. Evaluasi & analisis awal

**Metrik:**

| Metrik | Arti | Dipakai di |
|---|---|---|
| **MAE** (USD) | Rata-rata selisih absolut, metrik utama | RQ1, RQ4 |
| MedAE, RMSE | Median error; error yang menghukum kesalahan besar | RQ1 |
| **MdAPE** | Median error relatif (%), adil untuk gaji besar/kecil | RQ1, RQ4 |
| R² (log) | Proporsi variasi log-gaji yang terjelaskan | RQ1, RQ2, RQ3 |
| Spearman ρ | Apakah urutan gaji terbaca (bisa lintas mata uang) | RQ4 |
| CI 95% bootstrap | Apakah selisih antarmodel nyata | RQ1, RQ4 |
| FDR (Benjamini–Hochberg) | Mengendalikan salah temuan saat menguji 166 skill | RQ2 |
| Kruskal–Wallis + ε² | Beda distribusi gaji antar-cluster + besar efeknya | RQ3 |

**Analisis awal:**
- Semua model jauh lebih baik dari baseline (MAE $43.725 → $22.427).
- **Teks adalah sinyal terkuat**; tabular masih menambah sedikit (konteks pasar: state, ukuran perusahaan).
- Ridge ≈ HGB pada fusi (selisih +$83, tidak signifikan) → model linear sudah cukup untuk teks.
- Error terbesar di Director/Executive (data sedikit, gaji sangat bervariasi).
- **Evaluasi jujur mengubah angka:** notebook awal tim (MAE $21.907) tampak lebih baik hanya karena kebocoran. Tanpa masking saja, MAE "turun" $526 karena model membaca angka gaji di teks.

**Kendala yang ditemukan:**

| Kendala | Penanganan |
|---|---|
| Rancangan awal bocor (views/applies, split acak, angka gaji di teks) | Kolom terlarang, split per perusahaan, masking |
| Hanya 29% lowongan bergaji → bias seleksi | Disebut sebagai batasan; dibandingkan komposisinya di EDA |
| Data hanya ±4 minggu → tidak bisa lihat tren waktu | Tambah data uji MotherDuck 2025–2026 (RQ4) |
| Data RQ4 tidak punya kolom gaji | Ekstraksi gaji dari teks, divalidasi manual 3 × 100 sampel (presisi 86% → 90% → **94%**) |
| Kolom skill bawaan terlalu kasar | Kamus 171 skill sendiri |
| Cluster awal terbentuk dari template perusahaan | Kalimat template/EEO dibuang (16.947 kalimat) |
| Komputasi hanya CPU; file data > 100 MB tidak bisa di GitHub | Model ringan (TF-IDF + Ridge); data besar via Google Drive |

---

## 10. Rencana pengembangan selanjutnya

| Status | Pekerjaan |
|---|---|
| ✅ **Selesai** | Pembersihan data & split beku · EDA · RQ1 ablation · RQ2 premi skill · RQ3 cluster · RQ4 uji 2025–2026 + cek manual label · aplikasi Streamlit fitur 1–8 (lokal) · draf bab 1–8 · semua di repo |
| ⏳ **Sedang dikerjakan** | Pemeriksaan kamus skill & nama cluster · pemeriksaan hasil RQ1 · penulisan ulang bab oleh tiap pemilik · verifikasi isi paper referensi |
| 🎯 **Target berikutnya** | Deploy aplikasi ke Streamlit Community Cloud · laporan akhir · presentasi final · (opsional) uji embedding kalimat (MiniLM) sebagai pengganti TF-IDF |

**Timeline (menyesuaikan tenggat final dari dosen):**

| Tanggal | Kegiatan |
|---|---|
| 1 Des | ✅ Semua hasil RQ1–RQ4, aplikasi, draf bab |
| 2 Des | ✅ Presentasi progres (hari ini) |
| 3–5 Des | Cek & setujui kamus skill, nama cluster, hasil RQ1; jalankan ulang bila ada koreksi |
| 6–8 Des | Tulis ulang bab oleh tiap pemilik |
| 9–11 Des | Satukan laporan, deploy aplikasi, slide final |
| 12–14 Des | Cadangan waktu + latihan presentasi & tanya-jawab |

---

## 11. Referensi

**Dataset**
1. arshkon, "LinkedIn Job Postings (2023–2024)," Kaggle, 2024. [Online]. Available: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings
2. MotherDuck, "job_postings" sample dataset (parquet), 2025–2026. [Online]. Available: https://us.data.motherduck.com/job_postings/

**IEEE**

3. D. Ather, G. Singh, N. Chaudhary, P. Verma, R. Kler, and A. Gupta, "Analyzing Trends, Skills Demand, and Salary Prediction in the AI and ML Job Market," in *Proc. IIPEM*, IEEE, 2024, doi: 10.1109/IIPEM62726.2024.10925738.
4. H. Anderson, A. L. Wiranata, H. Lucky, and Meiliana, "Salary Prediction with Ensemble Regressor Model," in *Proc. 9th ICIC*, IEEE, 2024, doi: 10.1109/ICIC64337.2024.10956252.
5. M. A. Haseeb, R. Viswanathan, K. Iyer, A. R. Hota, and B. P. Prathaban, "Predictive Salary Modelling: Leveraging Data Science Skills and Machine Learning for Accurate Forecasting," in *Proc. 9th ICCES*, IEEE, 2024, doi: 10.1109/ICCES63552.2024.10859447.
6. S. Rahman, K. Habiba, S. Roy, and F. N. Nur, "Job Title Prediction and Recommendation System for IT Professionals," in *Proc. 5th STI*, IEEE, 2023, doi: 10.1109/STI59863.2023.10464457.

**ScienceDirect (Elsevier / Cell Press)**

7. P. Agarwal, M. S. Seyam, S. Chacon, and N. Mahbub, "Explainable salary forecasting for recent college graduates: A two-stage machine learning approach with uncertainty quantification," *Knowledge-Based Systems*, vol. 351, p. 116810, 2026, doi: 10.1016/j.knosys.2026.116810.
8. F. Stephany and O. Teutloff, "What is the price of a skill? The value of complementarity," *Research Policy*, vol. 53, no. 1, p. 104898, 2024, doi: 10.1016/j.respol.2023.104898.
9. M. Bone, E. González Ehlinger, and F. Stephany, "Skills or degree? The rise of skill-based hiring for AI and green jobs," *Technological Forecasting and Social Change*, vol. 214, p. 124042, 2025, doi: 10.1016/j.techfore.2025.124042.
10. N. Dixon et al., "Occupational models from 42 million unstructured job postings," *Patterns*, vol. 4, p. 100757, 2023, doi: 10.1016/j.patter.2023.100757.
11. S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, p. 100804, 2023, doi: 10.1016/j.patter.2023.100804.
12. R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Information Fusion*, vol. 81, 2022, doi: 10.1016/j.inffus.2021.11.011.

**Bacaan tambahan (abstrak belum dicek, belum dipakai di tabel state of the art)**

13. Z. Ao, G. Horváth, C. Sheng, Y. Song, and Y. Sun, "Skill requirements in job advertisements: A comparison of skill-categorization methods based on wage regressions," *Information Processing & Management*, vol. 60, no. 2, p. 103185, 2023, doi: 10.1016/j.ipm.2022.103185.
14. M. Duan et al., "Skill sets and wage premium: A network analysis based on Chinese agriculture online job offers," *Technological Forecasting and Social Change*, vol. 201, p. 123260, 2024, doi: 10.1016/j.techfore.2024.123260.
15. I. Rahhal, I. Kassou, and M. Ghogho, "Data science for job market analysis: A survey on applications and techniques," *Expert Systems with Applications*, vol. 251, p. 124101, 2024, doi: 10.1016/j.eswa.2024.124101.
16. L. Alekseeva, J. Azar, M. Giné, S. Samila, and B. Taska, "The demand for AI skills in the labor market," *Labour Economics*, vol. 71, p. 102002, 2021, doi: 10.1016/j.labeco.2021.102002.

---

## Lampiran: pertanyaan yang mungkin ditanya dosen

| Pertanyaan | Poin jawaban |
|---|---|
| Kenapa split per perusahaan, bukan acak? | Lowongan satu perusahaan memakai template deskripsi yang mirip. Kalau acak, model "hafal" template perusahaan yang sama di train dan test → angka terlalu bagus |
| Kenapa angka gaji di teks di-masking? | 72% deskripsi menulis "$angka", sering rentang gajinya sendiri. Tanpa masking model mencontek target (terbukti MAE turun $526 hanya karena itu) |
| Kenapa pakai log-gaji? | Gaji sangat miring (skewness 1,68 → 0,10 setelah log); error relatif lebih adil antara gaji kecil dan besar |
| Fusi hanya lebih baik $704, berarti tidak berguna? | Signifikan (CI seluruhnya < 0) tapi kecil. Temuan utamanya justru: **teks** adalah sumber informasi terbesar, jauh di atas tabular |
| Kenapa tidak pakai deep learning / BERT? | Komputasi CPU; TF-IDF + Ridge sudah kuat dan bisa dijelaskan. Embedding kalimat masuk rencana pengembangan |
| Premi skill = skill menyebabkan gaji naik? | Tidak; ini **asosiasi** setelah dikontrol senioritas, lokasi, industri, dll. |
| Label gaji RQ4 dari mana? | Diekstrak dari teks deskripsi; dicek manual 300 lowongan, presisi 94% |
| Kenapa notebook awal (MAE $21.907) lebih bagus? | Karena bocor: memakai views/applies, split acak, dan angka gaji di teks. Angka sekarang lebih jujur |
