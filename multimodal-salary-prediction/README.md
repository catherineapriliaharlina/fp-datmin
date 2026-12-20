# Multimodal Salary Prediction

Memprediksi gaji tahunan (USD) lowongan LinkedIn dengan menggabungkan teks (judul + deskripsi) dan atribut tabular (senioritas, tipe kerja, state, industri, ukuran perusahaan), lalu menjelaskan faktor penentunya.

Rancangan lengkap (temuan data, kelemahan & solusi, eksperimen, jadwal, peran): [docs/RANCANGAN.md](docs/RANCANGAN.md).

## Pertanyaan penelitian
| | Pertanyaan | Cara jawab |
|---|---|---|
| RQ1 (utama) | Apakah fusi teks + tabular lebih akurat dari masing-masing? | Ablation T / judul / judul+deskripsi / fusi, model & tuning sama; CI 95% bootstrap ΔMAE < 0 |
| RQ2 | Skill apa yang membawa premi gaji? | Kamus skill dari deskripsi, OLS log-gaji terkontrol, exp(β) − 1, FDR |
| RQ3 | Apakah cluster peran berbeda gajinya? | KMeans pada vektor teks, Kruskal–Wallis + ukuran efek |
| RQ4 | Masih akuratkah model di data terbaru & negara lain? | Latih di LinkedIn Apr 2024, uji di lowongan bidang data 2025–26 (AS) & Inggris |

## Data
| Sumber | Peran | Lokasi |
|---|---|---|
| Kaggle LinkedIn Job Postings (2023-2024) (arshkon): `postings.csv` 123.849 lowongan, AS, tayang 24 Mar – 20 Apr 2024 | Latih + test | `postings.csv` (517 MB) tidak ada di GitHub: unduh dari Kaggle, simpan mis. di `../archive/`. Tabel pendukung ada di `data/raw/` |
| MotherDuck `job_postings`: ~200k lowongan bidang data, Jan 2025 – Agu 2026, banyak negara, tanpa kolom gaji | Uji RQ4 saja | Diunduh otomatis oleh `scripts/build_motherduck_test.py` ke `data/external/` |

## Aturan wajib (dipusatkan di `src/salary_common.py`)
1. **Kolom terlarang**: `views, applies, expiry, closed_time, min/med/max_salary` (baru ada setelah tayang / membocorkan target).
2. **Split per perusahaan**, dibekukan sekali: test 20% (GroupShuffleSplit) + GroupKFold(5) di train. Semua transformasi di-fit di dalam fold (Pipeline).
3. **Angka gaji di teks di-masking** (`mask_salary`) sebelum TF-IDF. 72% deskripsi menyebut "$angka".
4. Teks = judul + deskripsi saja; skill & industri masuk blok tabular. Nilai kosong → kategori `Unknown`, bukan 0.
5. Dedup (judul + deskripsi + perusahaan) dan buang label gaji janggal sebelum split.

## Hasil utama (detail: `results/`, langkah demi langkah: notebook 03–06)
| RQ | Jawaban singkat |
|---|---|
| RQ1 | Fusi paling akurat (Ridge MAE $22.427, MdAPE 17,6%); lebih baik dari teks saja secara signifikan tapi kecil (−$704, CI [−1.070; −341]). Teks menyumbang paling besar (−27% MAE vs tabular). |
| RQ2 | 77/166 skill signifikan (FDR 5%). Premi positif: litigasi, lisensi PE, PhD, C++, MBA, deep learning, ML, GenAI/LLM. Negatif: phlebotomy, kasir, customer service. Setelah dikontrol, premi jauh lebih kecil dari selisih mentah. |
| RQ3 | 17 cluster peran; gaji sangat berbeda (ε² 0,40); cluster menaikkan R² log-gaji 0,28 → 0,51 di atas senioritas + state. |
| RQ4 | Error relatif bertahan di lowongan bidang data AS 2025–26 (MdAPE 17,5% vs 18,0%), Spearman 0,74 (Inggris 0,71); drift kecil 2025 H1 → 2026. Presisi ekstraksi gaji 94%. |

## Struktur
```
src/salary_common.py      aturan bersama (kolom terlarang, masking, split, metrik, bootstrap, ekstraksi gaji)
scripts/                  build_dataset, rq1_ablation, rq2_skills, rq3_clusters, build_motherduck_test, rq4_eval, train_baseline, build_laporan
config/                   skills.csv (kamus skill), cluster_labels.csv (nama cluster), rq4_manual_labels.csv (cek manual gaji)
results/                  eda/, rq1/, rq2/, rq3/, rq4/  (CSV + PNG kecil, bisa dibuka di GitHub)
models/                   model aplikasi + model cluster + indeks lowongan serupa
app.py                    aplikasi Streamlit (2 halaman)
halaman/                  cek_gaji.py (Gaji & profesi), hasil_penelitian.py (RQ1–RQ4)
src/                      tampilan.py, penjelasan.py, app_data.py, profil.py (pendukung aplikasi)
.streamlit/config.toml    tema (warna + font)
tests/test_app.py         tes aplikasi
notebooks/                01_eda, 02_preprocessing, 03_rq1_ablation_model, 04_rq2_premi_skill, 05_rq3_klaster_profesi, 06_rq4_generalisasi (berurutan, sudah berisi output)
docs/                     RANCANGAN.md, ARSITEKTUR.md, laporan/ (bab 1–8, abstrak, daftar pustaka, Laporan_Final_Kelompok4.docx/.pdf)
```

## Aplikasi Streamlit ("Gaji Wajar")
| Halaman | Isi |
|---|---|
| Gaji & profesi | Pengguna mengisi nama posisi, deskripsi (opsional), level, dan lokasi, lalu mendapat perkiraan gaji beserta rentangnya, alasan utama di balik angka itu, dan profil profesi: keahlian yang biasa diminta, posisi terkait, dan keahlian yang menaikkan gaji (RQ2). |
| Hasil penelitian | Ringkasan RQ1–RQ4 untuk pembaca awam, masing-masing dengan bagian "Detail teknis". |

Model aplikasi: fusi TF-IDF + tabular, Ridge alpha 3. Di test: MAE $22.427, MdAPE 17,6%, R² log 0,730, rentang P10–P90 mencakup 81,2% gaji asli.

Aplikasi online: https://fp-datmin-7frdvmaxugxfwzsflwhkuw.streamlit.app/

Deploy (Streamlit Community Cloud):
1. Push repo ke GitHub.
2. Di share.streamlit.io: *New app* → pilih repo, branch, dan file `multimodal-salary-prediction/app.py`.
3. Python 3.12+.
4. `requirements.txt` sudah mengunci versi library yang dipakai melatih model.

Semua file yang dibutuhkan aplikasi (`models/`, `config/`, `results/rq2/`, `results/rq3/`) ada di repo; data besar tidak diperlukan.

## Pembagian kerja
| Anggota | Bagian |
|---|---|
| Catherine Aprilia H (5054251012) | RQ3 (klaster profesi): analisis & validasi hasil, kurasi nama klaster, Bab 5 (RQ3), Bab 8 (kesimpulan) |
| Fauzan Tamma H.K (5054251035) | RQ2 (premi skill): analisis & validasi hasil, kurasi kamus skill, Bab 1 (pendahuluan & tinjauan pustaka), Bab 4 (RQ2) |
| Rayyan Muhtar Ali (5054251051) | Data & preprocessing, EDA, RQ1 (ablation model), RQ4 (uji generalisasi 2025–2026), aplikasi Streamlit, Bab 2, 3, 6, 7, integrasi laporan |
| Bersama | Presentasi, latihan tanya-jawab |

Rincian dan jadwal: [docs/RANCANGAN.md bagian 8](docs/RANCANGAN.md#8-pembagian-kerja).
