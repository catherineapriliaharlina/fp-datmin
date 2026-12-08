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

## Hasil utama (detail: `results/`, pembahasan: `docs/draf/`)
| RQ | Jawaban singkat |
|---|---|
| RQ1 | Fusi paling akurat (Ridge MAE $22.427, MdAPE 17,6%); lebih baik dari teks saja secara signifikan tapi kecil (−$704, CI [−1.070; −341]). Teks menyumbang paling besar (−27% MAE vs tabular). |
| RQ2 | 77/166 skill signifikan (FDR 5%). Premi positif: litigasi, lisensi PE, PhD, C++, MBA, deep learning, ML, GenAI/LLM. Negatif: phlebotomy, kasir, customer service. Premi terkontrol ≪ selisih mentah. |
| RQ3 | 17 cluster peran; gaji sangat berbeda (ε² 0,40); cluster menaikkan R² log-gaji 0,28 → 0,51 di atas senioritas + state. |
| RQ4 | Error relatif bertahan di lowongan bidang data AS 2025–26 (MdAPE 17,5% vs 18,0%), Spearman 0,74 (Inggris 0,71); drift kecil 2025 H1 → 2026. Presisi ekstraksi gaji 94%. |

## Cara menjalankan
```bash
pip install -r requirements.txt
python scripts/build_dataset.py --postings ../archive/postings.csv   # -> data/processed/clean.parquet (34.013 baris)
python scripts/rq1_ablation.py            # RQ1 (±13 menit; --quick untuk versi kecil)  -> results/rq1/
python scripts/rq2_skills.py              # RQ2 (±8 menit)                                -> results/rq2/
python scripts/rq2_skills.py --check "Excel"   # cek cuplikan teks satu skill
python scripts/rq3_clusters.py            # RQ3 (±3 menit)  -> results/rq3/, models/cluster_pipe.joblib, similar_index.npz
python scripts/build_motherduck_test.py   # data uji RQ4 (unduh ~231 MB) -> data/processed/test_2025_26.parquet
python scripts/rq4_eval.py                # RQ4 (±4 menit)  -> results/rq4/
python scripts/train_baseline.py          # model aplikasi (alpha dari RQ1) -> models/
python scripts/build_app_assets.py        # 20 kuantil error out-of-fold untuk plot aplikasi (±3 menit) -> models/app_assets.json
python scripts/build_hasil_penelitian.py  # bahan halaman Hasil penelitian: contoh iklan RQ1, penyusutan premi RQ2, peta 2D RQ3, konkordansi RQ4 (±12 menit)
streamlit run app.py
python tests/test_app.py                  # uji asap 3 halaman (AppTest)
```
Notebook (sudah berisi output, dibaca berurutan):
1. `notebooks/01_eda.ipynb`: EDA data mentah (dasar aturan pembersihan) + EDA data bersih (dasar keputusan modeling).
2. `notebooks/02_preprocessing.ipynb`: logika `build_dataset.py` langkah demi langkah + split per perusahaan; hasilnya dicocokkan dengan `clean.parquet`.
3. `notebooks/03_rq1_ablation_model.ipynb`: RQ1 dengan kode `rq1_ablation.py`: fitur, Ridge, CV, test, bootstrap, ablation masking (±4 menit; HGB dibaca dari `results/rq1/`).
4. `notebooks/04_rq2_premi_skill.ipynb`: RQ2 dengan kode `rq2_skills.py` + `config/skills.csv`: regex skill (termasuk perbaikan pola "LLM"), batas 50 iklan, OLS + SE cluster, FDR, penyusutan premi (±4 menit).
5. `notebooks/05_rq3_klaster_profesi.ipynb`: RQ3 dengan kode `rq3_clusters.py` + `config/cluster_labels.csv`: buang kalimat template/EEO, TF-IDF → SVD → KMeans, pilih k = 17 dengan silhouette, Kruskal–Wallis + ε² (±2 menit).
6. `notebooks/06_rq4_generalisasi.ipynb`: RQ4 dengan kode `build_motherduck_test.py` + `rq4_eval.py`: ekstraksi gaji v3, cek manual (`config/rq4_manual_labels.csv`), artefak "17% → 19%", MdAPE/Spearman + bootstrap, drift (±7 menit; unduhan MotherDuck ±231 MB bila belum ada).
Notebook 03–06 menjalankan ulang kode skripnya lalu mencocokkan hasilnya dengan `results/rq1`–`rq4/` di sel terakhir; notebook tidak menulis ke `results/`, `config/`, atau `models/`.

## Struktur
```
src/salary_common.py      aturan bersama (kolom terlarang, masking, split, metrik, bootstrap, ekstraksi gaji)
scripts/                  build_dataset, rq1_ablation, rq2_skills, rq3_clusters, build_motherduck_test, rq4_eval, train_baseline
config/                   skills.csv (kamus skill), cluster_labels.csv (nama cluster), rq4_manual_labels.csv (cek manual gaji)
results/                  eda/, rq1/, rq2/, rq3/, rq4/  (CSV + PNG kecil, bisa dibuka di GitHub)
models/                   model aplikasi + model cluster + indeks lowongan serupa
app.py                    Streamlit: menu 3 halaman (st.navigation)
halaman/                  cek_gaji.py (Gaji & profesi), hasil_penelitian.py (RQ1–RQ4)
src/tampilan.py           palet "Stabilo", format angka, label bahasa awam; src/penjelasan.py, src/app_data.py, src/profil.py
.streamlit/config.toml    tema (warna + font)
tests/test_app.py         uji asap aplikasi
notebooks/                01_eda, 02_preprocessing, 03_rq1_ablation_model, 04_rq2_premi_skill, 05_rq3_klaster_profesi, 06_rq4_generalisasi (berurutan, sudah berisi output)
docs/                     RANCANGAN.md, ARSITEKTUR.md, LAPORAN_KERANGKA.md, tugas/ (panduan anggota), draf/ (draf bab 1–8)
```

## Aplikasi Streamlit ("Gaji Wajar")
Dua halaman, bahasa awam, palet "Stabilo" (kuning hanya untuk hal yang berhubungan dengan iklan/tawaran pengguna):

| Halaman | Isi |
|---|---|
| **Gaji & profesi** | Satu form 3 langkah: nama posisi (wajib), deskripsi pekerjaan (opsional, bikin lebih tepat), level & lokasi, info tambahan → perkiraan gaji model (RQ1) + rentang 80% + plot 20 kemungkinan, cek tawaran, 4 alasan utama, kata distabilo (bila ada deskripsi), posisi di pasar; lalu **profil profesi** (`src/profil.py`): keahlian yang biasanya diminta (teknis / soft skill / pendidikan, lisensi & sertifikasi), posisi yang berkaitan, keahlian yang layak dipelajari (premi RQ2) |
| **Hasil penelitian** | 4 sub-halaman dengan garis 4 node: RQ1 info vs isi iklan (+ alur data & aturan anti-kebocoran), RQ2 keahlian & gaji, RQ3 17 jenis pekerjaan, RQ4 uji 2025–2026. Tiap RQ punya "Detail teknis" sendiri untuk penguji |

Batasan data selalu tampil (catatan kaki + halaman Hasil penelitian).

Model aplikasi: fusi TF-IDF + tabular, Ridge alpha 3. Di test: MAE $22.427, MdAPE 17,6%, R² log 0,730, rentang P10–P90 mencakup 81,2% gaji asli.

**Deploy (Streamlit Community Cloud):**
1. Push repo ke GitHub.
2. Di share.streamlit.io: *New app* → pilih repo, branch, dan file `multimodal-salary-prediction/app.py`.
3. Python 3.12+.
4. `requirements.txt` sudah mengunci versi library yang dipakai melatih model.

Semua file yang dibutuhkan aplikasi (`models/`, `config/`, `results/rq2/`, `results/rq3/`) ada di repo; data besar tidak diperlukan.

## Status
| Bagian | Status |
|---|---|
| Pembersihan, split beku, EDA, RQ1, RQ2, RQ3, RQ4 (+ cek manual 3×100), aplikasi fitur 1–8, draf bab 1–8 | ✅ selesai (skrip + hasil di repo) |
| Validasi kamus skill & nama cluster, validasi hasil RQ1, finalisasi bab, deploy, laporan final, PPT final | ⏳ |

## Pembagian kerja (3 orang)
Rincian dan jadwal: [docs/RANCANGAN.md bagian 8](docs/RANCANGAN.md#8-pembagian-kerja-3-orang).

| Anggota | Bagian |
|---|---|
| **Catherine Aprilia H** (5054251012) & **Fauzan Tamma H.K** (5054251035) | RQ1 (metodologi & ablation model), RQ2 (premi skill), RQ3 (cluster peran): analisis & validasi hasil, kurasi kamus skill & nama cluster, bab Metodologi + Hasil RQ1–RQ3 |
| **Rayyan Muhtar Ali** (5054251051) | Data & preprocessing, EDA, RQ4 (uji generalisasi 2025–2026), aplikasi Streamlit, integrasi laporan |
| Bersama | Pendahuluan & tinjauan pustaka, kesimpulan, presentasi |

Hasil (CSV + grafik) ada di `results/`, panduan per bagian di `docs/tugas/`, draf bab di `docs/draf/`, bahan presentasi progres di `docs/PRESENTASI_PROGRES.md`.

**Catatan notebook lama tim** (sudah dihapus dari repo, masih ada di riwayat git): memakai views/applies sebagai fitur, split acak, dan tidak me-masking angka gaji. MAE $21.907 di sana terlalu optimistis; dengan evaluasi yang benar menjadi ±$24.000. Jangan dipakai untuk laporan.
