# Bab 4 — Hasil RQ1: teks vs tabular vs fusi (DRAF, pemilik: Catherine & Fauzan)

> Angka dari `results/rq1/`. Gambar utama: `results/rq1/fig_ablation.png`.

## 4.1 Hasil validasi silang
| Set fitur | Ridge MAE CV (mean ± std) | HGB MAE CV (mean ± std) |
|---|---|---|
| T (tabular) | 29.089 ± 980 | 28.622 ± 824 |
| Judul | 24.884 ± 708 | 26.578 ± 880 |
| Teks | 22.548 ± 984 | 24.012 ± 1.124 |
| **Fusi** | **21.523 ± 854** | **22.113 ± 798** |

Parameter terbaik:
- Ridge alpha = 3 (Teks, Fusi), 1 (Judul), 10 (T);
- HGB learning rate 0,05 dengan 63 daun (31 untuk T).

## 4.2 Hasil di data test (7.027 lowongan dari perusahaan yang belum pernah dilihat)
| Set fitur | Ridge MAE | Ridge MdAPE | Ridge R² log | HGB MAE | HGB MdAPE |
|---|---|---|---|---|---|
| Baseline median | 43.725 | 41,3% | 0,00 | — | — |
| T (tabular) | 30.575 | 26,0% | 0,499 | 29.343 | 23,3% |
| Judul | 25.473 | 20,0% | 0,632 | 27.474 | 21,7% |
| Teks | 23.131 | 18,1% | 0,709 | 23.851 | 18,8% |
| **Fusi** | **22.427** | **17,6%** | **0,730** | **22.509** | **17,0%** |

**Bacaan:**
- Urutan di test sama dengan di CV: T paling buruk, lalu Judul, Teks, dan Fusi paling baik.
- Semua model jauh lebih baik dari baseline median.

## 4.3 Uji signifikansi (bootstrap 2.000× per perusahaan)
| Perbandingan | Selisih MAE | CI 95% | Kesimpulan |
|---|---|---|---|
| Ridge: Fusi − Teks | −704 | [−1.070; −341] | Fusi lebih baik, signifikan |
| HGB: Fusi − Teks | −1.341 | [−1.990; −712] | Fusi lebih baik, signifikan |
| Ridge: Fusi − T | −8.149 | [−8.981; −7.342] | Fusi jauh lebih baik |
| Ridge: Teks − T | −7.445 | [−8.473; −6.424] | Teks saja sudah jauh lebih baik dari tabular |
| Ridge: Teks − Judul | −2.343 | [−3.011; −1.710] | Deskripsi menambah informasi di atas judul |
| HGB Fusi − Ridge Fusi | +83 | [−381; 568] | Tidak berbeda |
| Ridge Fusi − Fusi tanpa pay_period | −60 | [−301; 200] | pay_period tidak menambah akurasi |
| Ridge Fusi − Fusi tanpa masking | +526 | [363; 710] | Tanpa masking "lebih akurat" karena bocor |

## 4.4 Analisis per kelompok (`per_group.csv`, Ridge Fusi)
- **Per jam vs tahunan:**
  - lowongan per jam (HOURLY, 2.931): MAE $15.698;
  - lowongan tahunan (YEARLY, 4.014): MAE $27.187;
  - error dalam dolar lebih besar pada gaji tinggi; secara relatif keduanya lebih dekat.
- **Senioritas:** error terbesar di Director ($37.029) dan Executive ($46.494). Datanya sedikit (257 dan 69 lowongan) dan gajinya sangat bervariasi.

## 4.5 Pembahasan
- **Jawaban RQ1: ya.** Fusi teks + tabular paling akurat di kedua model, dan keunggulannya atas teks saja signifikan secara statistik.
  - Besarnya kecil: ±3% MAE ($704) untuk Ridge, ±6% ($1.341) untuk HGB.
  - Sumbangan terbesar berasal dari **teks**: tabular → fusi menurunkan MAE ±27%, dan judul saja sudah mengalahkan seluruh fitur tabular.
- **Kenapa teks begitu kuat:** deskripsi memuat peran, tanggung jawab, skill, dan tingkat keahlian, yaitu informasi yang di data tabular hanya terwakili kasar (senioritas, industri). Atribut tabular masih menambah konteks pasar yang tidak tertulis, terutama state dan ukuran perusahaan.
- **Ridge ≈ HGB:** untuk teks yang lebar dan jarang, model linear berregularisasi sudah cukup. HGB unggul di set tabular (bisa menangkap interaksi), tetapi kalah di set judul karena ringkasan SVD membuang informasi.
- **Pentingnya evaluasi bebas kebocoran:** tanpa masking, MAE turun $526, karena model membaca angka gaji di teks, bukan karena lebih pintar. Rancangan awal kelompok (MAE $21.907) tampak lebih baik daripada hasil ini justru karena kebocoran.
- **Keterbatasan:**
  - grid tuning HGB kecil (parameter terbaik berada di ujung grid);
  - satu kali split test (dikompensasi dengan CV + bootstrap);
  - hasil berlaku untuk lowongan AS yang mencantumkan gaji.
