# Multimodal Salary Prediction

Memprediksi gaji tahunan (USD) lowongan LinkedIn dengan menggabungkan **teks** (judul + deskripsi) dan **atribut tabular** (senioritas, tipe kerja, state, industri, ukuran perusahaan), lalu menjelaskan faktor penentunya.

Rancangan lengkap (temuan data, kelemahan & solusi, eksperimen, jadwal, peran): **[docs/RANCANGAN.md](docs/RANCANGAN.md)**.

## Pertanyaan penelitian
| | Pertanyaan | Cara jawab |
|---|---|---|
| **RQ1 (utama)** | Apakah fusi teks + tabular lebih akurat dari masing-masing? | Ablation T / judul / judul+deskripsi / fusi, model & tuning sama; CI 95% bootstrap ΔMAE < 0 |
| RQ2 | Skill apa yang membawa premi gaji? | Kamus skill dari deskripsi, OLS log-gaji terkontrol, exp(β) − 1, FDR |
| RQ3 | Apakah cluster peran berbeda gajinya? | KMeans pada vektor teks, Kruskal–Wallis + ukuran efek |
| RQ4 | Masih akuratkah model di data terbaru & negara lain? | Latih di LinkedIn Apr 2024, uji di lowongan bidang data 2025–26 (AS) & Inggris |

## Data
| Sumber | Peran | Lokasi |
|---|---|---|
| Kaggle **LinkedIn Job Postings (2023-2024)** (arshkon): `postings.csv` 123.849 lowongan, AS, tayang 24 Mar – 20 Apr 2024 | Latih + test | `postings.csv` (517 MB) **tidak ada di GitHub**: unduh dari Kaggle, simpan mis. di `../archive/`. Tabel pendukung ada di `data/raw/` |
| **MotherDuck `job_postings`**: ~200k lowongan bidang data, Jan 2025 – Agu 2026, banyak negara, tanpa kolom gaji | Uji RQ4 saja | Diunduh otomatis oleh `scripts/build_motherduck_test.py` ke `data/external/` |

## Aturan wajib (dipusatkan di `src/salary_common.py`)
1. **Kolom terlarang**: `views, applies, expiry, closed_time, min/med/max_salary` (baru ada setelah tayang / membocorkan target).
2. **Split per perusahaan**, dibekukan sekali: test 20% (GroupShuffleSplit) + GroupKFold(5) di train. Semua transformasi di-fit di dalam fold (Pipeline).
3. **Angka gaji di teks di-masking** (`mask_salary`) sebelum TF-IDF. 72% deskripsi menyebut "$angka".
4. Teks = judul + deskripsi saja; skill & industri masuk blok tabular. Nilai kosong → kategori `Unknown`, bukan 0.
5. Dedup (judul + deskripsi + perusahaan) dan buang label gaji janggal sebelum split.

## Cara menjalankan
```bash
pip install -r requirements.txt
python scripts/build_dataset.py --postings ../archive/postings.csv   # -> data/processed/clean.parquet (34.013 baris)
python scripts/train_baseline.py                                       # -> models/fusion_ridge.joblib, meta.json, reference.parquet
python scripts/build_motherduck_test.py                                # RQ4 -> data/processed/test_2025_26.parquet (unduh ~231 MB)
streamlit run app.py
```

## Struktur
```
src/salary_common.py          aturan bersama (pakai ini di semua notebook)
scripts/build_dataset.py      pembersihan + split beku
scripts/train_baseline.py     model aplikasi + rentang prediksi
scripts/build_motherduck_test.py  data uji RQ4
app.py                        Streamlit
docs/RANCANGAN.md             rancangan lengkap
notebooks/                    notebook lama (USANG, lihat di bawah)
models/                       fusion_ridge.joblib (model aplikasi), salary_multimodal_pipeline.joblib (lama, usang)
```

## Aplikasi Streamlit
Fitur wajib: form input (tanpa views/applies) → estimasi gaji + rentang 80% → "kenapa angkanya segini" (kata & atribut yang menaikkan/menurunkan) → posisi di pasar → cek tawaran. Tambahan bila sempat: simulasi skill (RQ2), lowongan serupa, label cluster (RQ3). Batasan tampil di aplikasi: data AS April 2024, USD, perkiraan pasar.

Model aplikasi saat ini (fusi TF-IDF + tabular, Ridge; test per perusahaan): MAE $22.954, error relatif median 18,1%, R² log 0,717, rentang P10–P90 mencakup 80,5% gaji asli. Baseline median: MAE $43.725.

## Status
| Bagian | Status |
|---|---|
| Pembersihan, split beku, model aplikasi, data uji RQ4, Streamlit MVP | ✅ ada skrip & teruji |
| Notebook EDA, ablation RQ1 + CV + bootstrap, RQ2, RQ3, evaluasi RQ4 + cek manual 100 sampel, fitur Streamlit tambahan, deploy, laporan | ⏳ dikerjakan tim |

## Pembagian kerja (3 orang)
Versi minimal untuk anggota. Rincian lengkap, jadwal per hari, dan titik serah terima: [docs/RANCANGAN.md bagian 8](docs/RANCANGAN.md#8-pembagian-kerja-3-orang-versi-minimal-untuk-anggota-2026-12-01).

| Anggota | Pegang | Yang perlu dikerjakan | Beban |
|---|---|---|---|
| **Rayyan** | Persiapan, data, RQ4, integrasi | Skrip & hasil semua RQ, EDA, cek manual RQ4, usulan skill & nama cluster, draf semua bab, aplikasi + deploy, satukan laporan | ±30–35 jam |
| **Anggota 2** | RQ1 (modeling) | Baca panduan & `results/rq1/` → setujui/koreksi → tulis ulang bab Metode + RQ1 dengan bahasa sendiri → latihan tanya-jawab | ±4–5 jam |
| **Anggota 3** | RQ2, RQ3 | Setujui/ganti `config/skills.csv` & `config/cluster_labels.csv` → tulis ulang bab RQ2 + RQ3 → latihan tanya-jawab | ±5–6 jam |

Anggota 2 dan 3 **tidak perlu menjalankan kode**. Hasil (CSV + grafik) ada di `results/`, panduan di `docs/tugas/`, dan draf bab di `docs/draf/`; ketiganya menyusul bersama paket tiap RQ. Cek aturan dosen soal bantuan AI: jika dilarang, draf hanya berupa kerangka poin.

**Catatan notebook lama** (`notebooks/01_*`, `02_*`): memakai views/applies sebagai fitur, split acak, dan tidak me-masking angka gaji. MAE $21.907 di sana terlalu optimistis; dengan evaluasi yang benar menjadi ±$24.000. Jangan dipakai untuk laporan.
