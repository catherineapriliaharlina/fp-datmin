# BAB III — METODOLOGI DAN HASIL RQ1: TEKS, TABULAR, ATAU FUSI

RQ1 menanyakan sumber informasi mana yang paling membantu memperkirakan gaji: atribut lowongan yang terstruktur (tabular), teks lowongan, atau gabungan keduanya (fusi). Bab ini juga menjelaskan kerangka evaluasi yang dipakai bersama oleh RQ lain, yaitu pembagian data, metrik, dan uji signifikansi.

## 3.1 Perbaikan dari Rancangan Awal

Notebook awal kelompok menghasilkan MAE $21.907. Angka ini tampak bagus, tetapi terlalu optimistis karena beberapa sumber kebocoran informasi. Setelah semua sumber itu ditutup, model yang sama menghasilkan MAE $24.022. Tabel 3.1 merangkum perbaikannya.

**Tabel 3.1** Kelemahan rancangan awal dan perbaikannya

| Masalah di rancangan awal | Dampak | Perbaikan |
|---|---|---|
| `views` dan `applies` dipakai sebagai fitur | Kedua kolom baru terisi setelah lowongan tayang, sehingga tidak tersedia saat memperkirakan gaji lowongan baru | Dimasukkan ke daftar kolom terlarang (Bab 2.2) |
| Split acak 80/20 | Lowongan dari perusahaan yang sama, dengan templat deskripsi yang mirip, ada di train dan test | Split per perusahaan |
| Angka gaji di deskripsi tidak dibuang | Model bisa membaca rentang gaji langsung dari teks | Angka gaji diganti token `salmask` (*masking*) |
| Tidak ada perbandingan antarsumber fitur | RQ1 tidak bisa dijawab | *Ablation* empat set fitur |
| Skill dan industri digabung ke teks; nilai kosong diisi 0 | Sumber fitur tercampur, dan "kosong" diperlakukan sama dengan "tidak" | Teks = judul + deskripsi saja; nilai kosong = kategori `Unknown` |

## 3.2 Kerangka Evaluasi

**Pembagian data.** Sebanyak 20% lowongan dipisahkan sebagai data test berdasarkan perusahaan (`GroupShuffleSplit`, `random_state = 42`), sehingga 7.027 lowongan test berasal dari perusahaan yang tidak muncul di 26.986 lowongan train. Lowongan tanpa `company_id` dianggap sebagai perusahaannya sendiri. Data train dibagi lagi menjadi lima lipatan dengan `GroupKFold`, juga per perusahaan, untuk validasi silang (CV). Pembagian ini dibuat sekali, disimpan sebagai kolom `split` dan `fold` di `clean.parquet`, lalu dipakai oleh semua RQ. Data test hanya dipakai sekali, setelah semua pilihan parameter selesai dibuat.

**Target.** Model dilatih pada log(1 + gaji) karena sebaran gaji menceng ke kanan. Prediksi dikembalikan ke dolar sebelum dievaluasi.

**Metrik.** Metrik utama adalah MAE dalam dolar karena mudah dipahami: rata-rata selisih tebakan dengan gaji asli. Metrik pendukung adalah MedAE, RMSE, MdAPE (median error relatif), dan R² pada skala log.

**Uji signifikansi.** Selisih MAE antar-model diuji dengan bootstrap 2.000 kali pada data test. Yang di-resample adalah perusahaan, bukan baris, karena lowongan dari perusahaan yang sama tidak saling bebas. Sebuah model dinyatakan lebih baik jika seluruh selang kepercayaan (CI) 95% selisih MAE-nya berada di bawah nol.

## 3.3 Set Fitur dan Model

Empat set fitur dibandingkan (Tabel 3.2). Semua transformasi yang belajar dari data (TF-IDF, SVD, *encoder*) di-*fit* hanya pada bagian train di setiap lipatan, sehingga data validasi dan test tidak ikut memengaruhinya.

**Tabel 3.2** Set fitur pada *ablation* RQ1

| Set | Isi | Transformasi untuk Ridge | Transformasi untuk HGB |
|---|---|---|---|
| **T** (tabular) | Senioritas, tipe kerja, remote, state, industri, ukuran perusahaan, `pay_period` | *One-hot*; kategori yang muncul kurang dari 20 kali digabung | Kode kategori (*ordinal*) |
| **Judul** | Judul lowongan, angka gaji di-*masking* | TF-IDF unigram + bigram, maksimal 5.000 fitur | SVD 50 dimensi |
| **Teks** | Judul + deskripsi, angka gaji di deskripsi di-*masking* | TF-IDF unigram + bigram, maksimal 20.000 fitur, `min_df = 3`, `sublinear_tf`, tanpa *stopword* bahasa Inggris | SVD 100 dimensi |
| **Fusi** | Teks + T | Gabungan kedua blok | Gabungan kedua blok |

Ada dua model dan satu pembanding:

- **Baseline:** median gaji di data train, yaitu tebakan tanpa melihat isi lowongan.
- **Ridge regression:** regresi linear dengan regularisasi L2, yang cocok untuk matriks TF-IDF yang lebar dan jarang. Grid alpha ∈ {0,3; 1; 3; 10}.
- **HistGradientBoostingRegressor (HGB):** gabungan pohon keputusan yang dibangun bertahap dan dapat menangkap interaksi non-linear antarfitur. Grid *learning rate* ∈ {0,05; 0,1} × jumlah daun maksimum ∈ {31; 63}, maksimal 400 iterasi dengan *early stopping* (10% data train sebagai validasi, berhenti setelah 20 iterasi tanpa perbaikan).

Setiap kombinasi set fitur dan model mendapat grid yang sama. Parameter terbaik dipilih dari MAE CV terendah, lalu model dilatih ulang di seluruh data train dan dievaluasi sekali di test.

Sebagai tambahan, dua varian model Fusi (Ridge) diuji di test: tanpa `pay_period`, untuk melihat apakah satuan gaji di iklan menambah akurasi, dan tanpa *masking*, untuk mengukur besarnya kebocoran dari angka gaji di teks.

## 3.4 Hasil

### 3.4.1 Validasi silang

**Tabel 3.3** MAE validasi silang 5 lipatan (rata-rata ± simpangan baku), parameter terbaik

| Set fitur | Ridge | HGB |
|---|---|---|
| T | $29.089 ± 980 (alpha 10) | $28.622 ± 824 (lr 0,05; 31 daun) |
| Judul | $24.884 ± 708 (alpha 1) | $26.578 ± 880 (lr 0,05; 63 daun) |
| Teks | $22.548 ± 984 (alpha 3) | $24.012 ± 1.124 (lr 0,05; 63 daun) |
| **Fusi** | **$21.523 ± 854** (alpha 3) | **$22.113 ± 798** (lr 0,05; 63 daun) |

### 3.4.2 Data test

**Tabel 3.4** Hasil di 7.027 lowongan test dari perusahaan yang tidak ikut dilatih

| Set fitur | Ridge MAE | Ridge MdAPE | Ridge R² log | HGB MAE | HGB MdAPE |
|---|---|---|---|---|---|
| Baseline median | $43.725 | 41,3% | 0,00 | — | — |
| T | $30.575 | 26,0% | 0,499 | $29.343 | 23,3% |
| Judul | $25.473 | 20,0% | 0,632 | $27.474 | 21,7% |
| Teks | $23.131 | 18,1% | 0,709 | $23.851 | 18,8% |
| **Fusi** | **$22.427** | **17,6%** | **0,730** | **$22.509** | **17,0%** |

![Gambar 3.1](../../results/rq1/fig_ablation.png)

**Gambar 3.1** MAE test per set fitur untuk Ridge dan HGB. Garis hitam adalah CI 95% dari bootstrap per perusahaan, dan garis merah putus-putus adalah baseline median.

Urutan di data test sama dengan urutan di CV: T paling buruk, lalu Judul, Teks, dan Fusi paling baik. Semua model jauh lebih baik dari baseline. Untuk model Ridge Fusi, 29,7% tebakan meleset kurang dari 10%, 66,4% meleset kurang dari 25%, dan 14,5% meleset lebih dari 40%.

### 3.4.3 Uji signifikansi

**Tabel 3.5** Selisih MAE di data test (bootstrap 2.000 kali per perusahaan)

| Perbandingan | Selisih MAE | CI 95% | Kesimpulan |
|---|---|---|---|
| Ridge: Fusi − Teks | −$704 | [−1.070; −341] | Fusi lebih baik, signifikan |
| HGB: Fusi − Teks | −$1.341 | [−1.990; −712] | Fusi lebih baik, signifikan |
| Ridge: Fusi − T | −$8.149 | [−8.981; −7.342] | Fusi jauh lebih baik |
| Ridge: Teks − T | −$7.445 | [−8.473; −6.424] | Teks saja sudah jauh lebih baik dari tabular |
| Ridge: Teks − Judul | −$2.343 | [−3.011; −1.710] | Deskripsi menambah informasi di atas judul |
| HGB Fusi − Ridge Fusi | +$83 | [−381; 568] | Tidak berbeda |
| Ridge: Fusi − Fusi tanpa `pay_period` | −$60 | [−301; 200] | `pay_period` tidak menambah akurasi |
| Ridge: Fusi − Fusi tanpa *masking* | +$526 | [363; 710] | Tanpa *masking* tampak lebih akurat karena bocor |

### 3.4.4 Contoh satu lowongan

Tabel 3.6 memperlihatkan tebakan kelima cara untuk satu lowongan perawat dari data test (*Med Surg RN*, Florida, menengah-senior, dibayar per jam). Gaji aslinya $68.640 per tahun.

**Tabel 3.6** Tebakan untuk lowongan *Med Surg RN* (gaji asli $68.640)

| Cara | Tebakan | Meleset |
|---|---|---|
| Baseline median | $82.500 | 20% |
| T | $63.182 | 8% |
| Judul | $106.572 | 55% |
| Teks | $72.674 | 6% |
| Fusi | $72.257 | 5% |

Judul "Med Surg RN" saja membuat model menebak terlalu tinggi. Deskripsi memberi konteks yang hilang dari judul, misalnya jadwal *shift* 12 jam dan syarat pengalaman cukup satu tahun, sehingga tebakan Teks dan Fusi turun mendekati gaji asli. Contoh ini juga dipakai di halaman Hasil penelitian aplikasi (Bab 7.5).

### 3.4.5 Hasil per kelompok

**Tabel 3.7** MAE test model Ridge per kelompok

| Kelompok | n | Teks | Fusi | Selisih |
|---|---|---|---|---|
| Per jam (HOURLY) | 2.931 | $16.248 | $15.698 | −$550 |
| Tahunan (YEARLY) | 4.014 | $28.047 | $27.187 | −$860 |
| Pemula (Entry level) | 1.735 | $15.802 | $15.530 | −$272 |
| Menengah-senior | 2.552 | $26.409 | $25.813 | −$596 |
| Direktur | 257 | $41.347 | $37.029 | −$4.318 |
| Eksekutif | 69 | $60.318 | $46.494 | −$13.824 |

Error dalam dolar lebih besar pada lowongan tahunan dan level tinggi karena gajinya juga lebih besar dan lebih bervariasi. Atribut tabular paling membantu di level direktur dan eksekutif. Deskripsi lowongan untuk posisi ini sering samar soal pekerjaannya, sehingga informasi level jabatan memangkas error paling banyak. Untuk lowongan pemula, deskripsi saja sudah hampir cukup.

## 3.5 Pembahasan

**Jawaban RQ1.** Fusi teks dan tabular paling akurat pada kedua model, dan keunggulannya atas teks saja signifikan secara statistik. Namun, tambahannya kecil: $704 (±3% MAE) untuk Ridge dan $1.341 (±6%) untuk HGB. Sumbangan terbesar berasal dari teks. Mengganti fitur tabular dengan fitur fusi menurunkan MAE sekitar 27%, dan judul saja sudah mengalahkan seluruh fitur tabular.

**Kenapa teks begitu kuat.** Deskripsi memuat peran, tanggung jawab, keahlian, dan tingkat pengalaman yang diminta. Di data tabular, informasi ini hanya terwakili secara kasar oleh senioritas dan industri. Atribut tabular tetap menambah konteks pasar yang tidak tertulis di deskripsi, terutama lokasi dan level jabatan.

**Ridge setara dengan HGB.** Untuk teks yang lebar dan jarang, model linear dengan regularisasi sudah cukup, dan selisih Ridge Fusi dengan HGB Fusi tidak signifikan. HGB unggul pada set tabular karena dapat menangkap interaksi antar-atribut, tetapi kalah pada set judul karena ringkasan SVD 50 dimensi membuang sebagian informasi. Aplikasi memakai Ridge Fusi karena modelnya kecil (sekitar 0,4 MB) dan kontribusi setiap kata dapat dihitung langsung dari koefisiennya untuk fitur "Alasan perkiraan" (Bab 7.2).

**Pentingnya evaluasi tanpa kebocoran.** Tanpa *masking*, MAE turun $526 menjadi $21.901, karena model membaca angka gaji di teks, bukan karena model lebih pintar. Sebanyak 70,6% deskripsi di data test menyebut angka dolar. Pada lowongan baru yang tidak menyebut gaji, kemampuan membaca angka itu tidak berguna. Hal yang sama menjelaskan kenapa rancangan awal kelompok (MAE $21.907) tampak lebih baik daripada hasil akhir: angkanya bagus karena bocor. Temuan ini sejalan dengan Kapoor dan Narayanan [8], yang menunjukkan bahwa kebocoran data adalah penyebab umum hasil *machine learning* yang terlalu optimistis.

**Keterbatasan.**

- *Masking* belum sempurna. Pola seperti "$18-20/hour" hanya menyembunyikan angka pertama, sehingga angka kedua tanpa tanda dolar masih terbaca. Selain itu, pada set Teks dan Fusi hanya deskripsi yang di-*masking*, sedangkan judul tidak. Sebanyak 451 lowongan bersih (1,3%) memuat angka dolar di judulnya, dan sebagian adalah gaji. Dampaknya diperkirakan kecil, tetapi belum diukur.
- Kolom industri hanya mengambil industri pertama. Sebanyak 22% lowongan bersih tercatat di lebih dari satu industri, dan industri kedua serta ketiga tidak dipakai.
- Grid HGB kecil, dan parameter terbaiknya berada di ujung grid (*learning rate* 0,05 dan 63 daun), sehingga HGB mungkin masih bisa ditingkatkan.
- Test hanya dilakukan dengan satu kali split. Kelemahan ini dikurangi dengan CV lima lipatan dan bootstrap per perusahaan.
- Hasil hanya berlaku untuk lowongan AS yang mencantumkan gaji pada Maret–April 2024. Apakah model masih berlaku untuk lowongan yang lebih baru diuji di RQ4 (Bab 6).

**Reprodusibilitas.** Semua langkah ada di skrip `scripts/build_dataset.py` dan `scripts/rq1_ablation.py`, dengan fungsi bersama di `src/salary_common.py` dan `random_state = 42`. Notebook `notebooks/03_rq1_ablation_model.ipynb` menjalankan ulang langkah yang sama secara bertahap, dan hasilnya sama dengan `results/rq1/`.
