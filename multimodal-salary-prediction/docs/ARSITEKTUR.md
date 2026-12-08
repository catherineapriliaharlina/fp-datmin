# Arsitektur & Rencana Kerja (bagian Rayyan)

Dokumen ini dipakai untuk memastikan semua skrip, hasil, dan dokumen saling cocok. Pembagian peran ada di [RANCANGAN.md bagian 8](RANCANGAN.md).

## 1. Alur data

```
archive/postings.csv (Kaggle, 123.849)          MotherDuck job_postings (2025–26, 20 parquet)
        │ scripts/build_dataset.py                       │ scripts/build_motherduck_test.py
        ▼                                                ▼
data/processed/clean.parquet (34.013,              data/processed/test_2025_26.parquet
  kolom split + fold sudah dibekukan)                + rq4_manual_check.csv
        │                                                │
        ├── scripts/rq1_ablation.py   → results/rq1/     │
        ├── scripts/rq2_skills.py     → results/rq2/  ◄── config/skills.csv (diperiksa Anggota 3)
        ├── scripts/rq3_clusters.py   → results/rq3/  ◄── config/cluster_labels.csv (diperiksa Anggota 3)
        │        └→ models/cluster_pipe.joblib, models/similar_index.npz (dipakai app)
        ├── scripts/rq4_eval.py ◄────────────────────────┘ → results/rq4/
        ├── notebooks/01_eda.ipynb    → results/eda/   (02_preprocessing, 03_rq1_ablation_model, 04_rq2_premi_skill,
        │                                                 05_rq3_klaster_profesi, 06_rq4_generalisasi
        │                                                 = versi langkah demi langkah; 03–06 dicocokkan dengan results/rq1–rq4)
        └── scripts/train_baseline.py → models/fusion_ridge.joblib, meta.json (dipakai app)

app.py  ← models/*, results/rq2/premi_skill.csv, config/cluster_labels.csv
docs/tugas/*  (panduan anggota)   docs/draf/* (draf bab)   docs/LAPORAN_KERANGKA.md
```

## 2. Aturan yang berlaku di semua skrip
- Fungsi bersama hanya dari `src/salary_common.py`: kolom terlarang, masking, split, metrik, bootstrap.
- Split dari kolom `split`/`fold` di `clean.parquet`; **tidak ada split baru**. Test dipakai sekali di akhir.
- Semua transformasi yang belajar dari data (TF-IDF, SVD, encoder) di-fit hanya di bagian train fold.
- `RANDOM_STATE = 42` di semua tempat.
- Hasil yang disimpan di `results/` kecil (CSV, PNG, JSON), supaya bisa dibuka anggota di GitHub tanpa menjalankan kode.
- Data besar (`*.parquet` di `data/processed/`) tidak masuk GitHub.

## 3. Rancangan per skrip

### RQ1: `scripts/rq1_ablation.py`
- **Set fitur:**
  - T: one-hot 7 kolom tabular;
  - Judul: TF-IDF judul;
  - Teks: TF-IDF judul + deskripsi masked;
  - Fusi: Teks + T.
- **Ablation tambahan, hanya di test:**
  - fusi tanpa `pay_period`;
  - fusi tanpa masking (cek kebocoran).
- **Model:**
  - Ridge, alpha ∈ {0,3; 1; 3; 10};
  - HistGradientBoosting: teks diringkas TruncatedSVD 100 dimensi, tabular sebagai kategori; grid learning_rate × max_leaf_nodes.
  - Baseline: median train.
- **CV:** GroupKFold dari kolom `fold`, TF-IDF/SVD di-fit per fold, parameter terbaik = MAE CV terendah.
- **Test:**
  - refit di seluruh train;
  - metrik: MAE, MedAE, RMSE, MdAPE, R² log;
  - bootstrap 2.000× **per perusahaan**, untuk ΔMAE fusi − teks, fusi − T, dan teks − T.
- **Output:**
  - `cv_table.csv`, `test_table.csv`, `bootstrap_delta.csv`, `per_group.csv`;
  - `best_params.json`, `fig_ablation.png`;
  - `test_predictions.csv`, dipakai untuk analisis per kelompok.
- **`--quick`:** 5.000 baris, 2 fold, tanpa HGB (±2–5 menit), untuk anggota yang ingin mencoba.

### RQ2: `scripts/rq2_skills.py`
- **Kamus:** `config/skills.csv`, berisi `skill, kategori, pola` (regex, tidak peka huruf besar/kecil) dan mencakup berbagai bidang, karena data berisi semua jenis pekerjaan. Flag skill dicari di judul + deskripsi.
- **Model:** OLS log-gaji = skill flags + kontrol, memakai seluruh 34.013 baris (inferensi, bukan prediksi).
  - Kontrol: senioritas, state, industri (top 30, sisanya Other), work type, pay_period, ukuran perusahaan.
  - SE robust **cluster per perusahaan**.
- **Premi** = exp(β) − 1 dengan CI 95%. Koreksi FDR Benjamini–Hochberg. Hanya skill dengan support ≥ 50 yang diuji.
- **Output:** `premi_skill.csv` (premi terkontrol + median gaji mentah dengan/tanpa skill), `skill_contoh.csv` (3 cuplikan teks per skill untuk cek salah tangkap), `fig_top_skill.png`.
- SHAP di rancangan lama tidak dipakai: OLS terkontrol sudah langsung menjawab RQ2 dan lebih mudah dijelaskan.

### RQ3: `scripts/rq3_clusters.py`
- **Pipeline:** TF-IDF (10k, judul + deskripsi masked) → SVD 100 → normalisasi → KMeans, k = 8–20.
- **Pemilihan k:** silhouette pada sampel 5.000, dengan k terkecil di antara yang hampir terbaik demi keterbacaan.
- **Isi tiap cluster:** 12 kata khas (selisih rata-rata TF-IDF terhadap keseluruhan), 5 judul tersering, dan ringkasan gaji (n, median, IQR).
- **Uji:** Kruskal–Wallis + ε².
- **Nama cluster:** usulan disimpan di `config/cluster_labels.csv` dan diperiksa Anggota 3.
- **Output:**
  - `cluster_terms.csv`, `cluster_salary.csv`, `kruskal.json`, `k_selection.csv`, `fig_cluster_box.png`;
  - `models/cluster_pipe.joblib` dan `models/similar_index.npz` (vektor SVD + gaji + judul), dipakai fitur aplikasi 7–8.

### RQ4: `scripts/rq4_eval.py`
- Model teks (dan teks + state) dilatih di split train LinkedIn dengan alpha terbaik RQ1 (fallback 1).
- **Uji pada:**
  - test LinkedIn, semua peran;
  - test LinkedIn, peran data;
  - MotherDuck AS 2025–26, total dan per periode;
  - Inggris (Spearman saja).
- **Metrik:** MAE, MdAPE, R² log, Spearman, bias median, masing-masing dengan CI bootstrap. Bootstrap per perusahaan untuk LinkedIn, per baris untuk MotherDuck karena tidak ada kolom perusahaan.
- Uji drift 2025 H1 vs 2026 (CI selisih MdAPE).
- Presisi ekstraksi gaji dari `config/rq4_manual_labels.csv`: 3 × 100 lowongan dibaca manual (oleh Claude, dari cuplikan teks asli; Rayyan memverifikasi sebagian secara acak). Set A dan B dipakai memperbaiki ekstraktor v1 → v3; set C (baru) menjadi estimasi presisi yang jujur (94%).
- **Output:** `rq4_table.csv`, `rq4_drift.csv`, `extraction_precision.json`, `fig_rq4.png`.

### EDA: `notebooks/01_eda.ipynb`
- Isi:
  - distribusi gaji asli vs log;
  - gaji per senioritas, state, industri, work type;
  - bias seleksi (bergaji vs tidak, dari `postings.csv`);
  - panjang teks;
  - porsi teks yang memuat angka gaji.
- Grafik disimpan ke `results/eda/`. Notebook disimpan beserta output-nya.

### Aplikasi: fitur tambahan 6–8 di `app.py`
- **6 Simulasi skill:** skill terdeteksi di deskripsi plus skill yang dipilih pengguna → premi terkontrol dari `premi_skill.csv` (hanya yang signifikan), ditulis sebagai asosiasi.
- **7 Lowongan serupa:** cosine pada vektor SVD (`similar_index.npz`); tampilkan 5 judul + senioritas + state + gaji asli.
- **8 Label cluster:** `cluster_pipe.joblib` + `cluster_labels.csv`.
- **Deploy:** siap untuk Streamlit Community Cloud. Semua file model < 25 MB dan masuk repo. Login/akun Streamlit dilakukan Rayyan.

## 4. Urutan kerja

| # | Pekerjaan | Bergantung pada | Status |
|---|---|---|---|
| 0 | Dokumen ini | — | ✅ |
| 1 | Helper bersama (`load_clean`, metrik, bootstrap per grup) | — | ✅ |
| 2 | RQ1 skrip → uji `--quick` → jalankan penuh di latar | 1 | ✅ |
| 3 | Kamus skill v1 + RQ2 skrip → jalankan | 1 | ✅ |
| 4 | RQ3 skrip → jalankan → usulan nama cluster | 1 | ✅ |
| 5 | Cuplikan cek manual RQ4 → usulan `benar` → RQ4 skrip → jalankan | 2 (alpha) | ✅ |
| 6 | Notebook EDA | — | ✅ |
| 7 | Fitur aplikasi 6–8 + uji AppTest + persiapan deploy | 3, 4 | ✅ (deploy menunggu login Rayyan) |
| 8 | Panduan anggota (`docs/tugas/`) | 2–4 | ✅ |
| 9 | Kerangka laporan + draf semua bab (`docs/draf/`) | 2–6 | ✅ |
| 10 | Sinkronisasi RANCANGAN, README, commit lokal | semua | ✅ |

Tidak dikerjakan tanpa Rayyan:
- push ke GitHub;
- login/deploy Streamlit;
- nama anggota dan slide PPT/Canva.
