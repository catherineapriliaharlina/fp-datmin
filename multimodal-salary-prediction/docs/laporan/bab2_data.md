# BAB II — DATA DAN PRA-PEMROSESAN

## 2.1 Sumber Data

Penelitian ini memakai dua sumber data dengan peran yang berbeda (Tabel 2.1). Data utama untuk melatih dan menguji model adalah dataset Kaggle *LinkedIn Job Postings (2023–2024)* yang dipublikasikan oleh arshkon. Berkas `postings.csv` berisi 123.849 lowongan dengan 31 kolom, dilengkapi tabel pendukung berupa data perusahaan, industri, ukuran perusahaan, dan kategori skill. Seluruh lowongan berlokasi di Amerika Serikat dan diunggah antara 24 Maret dan 20 April 2024.

Sumber kedua adalah sampel publik `job_postings` dari MotherDuck yang berisi 199.999 lowongan bidang data dari sekitar 58 negara, diunggah antara 1 Januari 2025 dan 23 Agustus 2026. Data ini hanya memiliki judul, lokasi, deskripsi, dan tanggal, tanpa kolom gaji. Data MotherDuck tidak dipakai untuk pelatihan sama sekali; perannya hanya sebagai data uji generalisasi pada RQ4 (Bab 6). Halaman sumbernya tidak mencantumkan asal dan lisensi korpus, sehingga pemakaiannya dibatasi pada pengujian dan disebutkan secara terbuka di laporan ini.

Kami tidak mengumpulkan data LinkedIn sendiri dengan *scraping* karena User Agreement LinkedIn melarangnya. Kedua sumber dipakai sebagaimana dipublikasikan.

**Tabel 2.1** Sumber data

| Sumber | Isi | Peran |
|---|---|---|
| Kaggle LinkedIn Job Postings (2023–2024) | 123.849 lowongan × 31 kolom + tabel pendukung; AS; 24 Mar – 20 Apr 2024 | Data latih dan data test (RQ1–RQ3) |
| MotherDuck `job_postings` | 199.999 lowongan bidang data; ±58 negara; Jan 2025 – Agu 2026; tanpa kolom gaji | Data uji generalisasi saja (RQ4) |

## 2.2 Alur Pembersihan Data

Pembersihan dijalankan oleh skrip `scripts/build_dataset.py`. Tabel 2.2 merangkum jumlah baris di setiap tahap.

**Tabel 2.2** Alur pembersihan data LinkedIn

| Tahap | Jumlah baris | Keterangan |
|---|---|---|
| Data mentah | 123.849 | — |
| Memiliki `normalized_salary` | 36.073 | Hanya 29% lowongan mencantumkan gaji |
| Mata uang USD, gaji $15.000–$500.000 per tahun | 35.509 | Membuang nilai ekstrem yang tidak masuk akal |
| Membuang label satuan yang janggal | 35.486 | 23 baris: satuan YEARLY dengan angka mentah < 1.000, atau HOURLY > 500 |
| Membuang duplikat (judul + deskripsi + perusahaan) | **34.013** | 1.473 duplikat |
| Split per perusahaan | train 26.986 / test 7.027 | 10.208 perusahaan; perusahaan di test tidak muncul di train |

Langkah pertama dalam pembersihan adalah membuang kolom yang tidak boleh dipakai sebagai fitur. Kolom `views`, `applies`, `expiry`, dan `closed_time` baru terisi setelah lowongan tayang, sehingga tidak tersedia ketika seseorang ingin memperkirakan gaji sebuah lowongan baru. Kolom `min_salary`, `med_salary`, dan `max_salary` adalah bentuk lain dari target. Memakai kolom-kolom ini akan membuat performa model terlihat lebih baik dari kenyataannya (*data leakage*).

Target yang dipakai adalah kolom `normalized_salary`, yaitu gaji yang sudah disetahunkan oleh penyusun dataset, sehingga lowongan per jam dan per tahun bisa dibandingkan. Data kemudian dibagi menjadi train dan test **berdasarkan perusahaan**: semua lowongan dari satu perusahaan masuk ke sisi yang sama. Dengan cara ini model diuji pada perusahaan yang belum pernah dilihatnya, sehingga model tidak bisa sekadar menghafal pola gaji atau gaya penulisan lowongan dari perusahaan tertentu. Split ini dibekukan dan dipakai bersama oleh semua RQ.

Dari data bersih dibentuk dua kelompok fitur:

- **Teks**: gabungan judul dan deskripsi. Semua angka gaji di dalam teks diganti dengan token penanda (*masking*), karena 71,9% deskripsi memuat angka dolar yang sering kali adalah rentang gaji lowongan itu sendiri.
- **Tabular**: senioritas, tipe kerja, status remote, state, industri, ukuran perusahaan, dan satuan gaji (`pay_period`). State diambil dari teks lokasi, dan nama area metro dipetakan ke state-nya.

Nilai kosong pada fitur kategorikal diberi kategori tersendiri, yaitu `Unknown`, dan tidak diisi 0. Contohnya, kolom `remote_allowed` kosong pada 87% lowongan, dan kosong di sini tidak sama artinya dengan "tidak remote".

## 2.3 Analisis Data Eksploratif

Analisis eksploratif dijalankan di `notebooks/01_eda.ipynb`, dan grafiknya disimpan di `results/eda/`.

**Sebaran gaji.** Median gaji tahunan adalah $82.500. Sebarannya miring ke kanan dengan *skewness* 1,68, dan turun menjadi 0,10 setelah ditransformasi logaritma (Gambar 2.1). Karena itu target model adalah log-gaji, dan hasil prediksi dikembalikan ke skala dolar.

![Gambar 2.1](../../results/eda/fig_sebaran_gaji.png)

**Gambar 2.1** Sebaran gaji tahunan pada skala asli dan skala log. Setelah log, sebaran mendekati simetris.

**Senioritas.** Median gaji naik seiring senioritas: Internship $47.840, Entry level $52.624, Mid-Senior $108.160, Director $165.350, dan Executive $193.750 (Gambar 2.2). Meski begitu, rentang gaji di dalam setiap level tetap lebar, sehingga senioritas saja tidak cukup untuk memprediksi gaji.

![Gambar 2.2](../../results/eda/fig_gaji_senioritas.png)

**Gambar 2.2** Gaji per tingkat senioritas. Median naik bertahap, tetapi sebaran di dalam setiap level saling tumpang tindih.

**Satuan gaji dan tipe kerja.** Sebanyak 41,4% lowongan menyatakan gaji per jam (median setara tahunan $53.040), sedangkan 56,6% menyatakannya per tahun (median $102.500). Lowongan dengan gaji per jam didominasi pekerjaan level awal dan operasional, sehingga `pay_period` membawa informasi tentang jenis pekerjaan. Menurut tipe kerja, median gaji Part-time adalah $43.477, Full-time $85.000, dan Contract $98.800.

**Lokasi.** Lowongan terbanyak berada di California (17,6%), New York (10,4%), dan Texas (6,2%) (Gambar 2.3). Sebanyak 10,2% lowongan hanya mencantumkan "United States" sehingga state-nya diberi nilai `Unknown`.

![Gambar 2.3](../../results/eda/fig_gaji_state.png)

**Gambar 2.3** Gaji menurut state untuk state dengan jumlah lowongan terbanyak.

**Bias seleksi.** Hanya 29% lowongan yang mencantumkan gaji, dan kelompok ini tidak mewakili seluruh lowongan secara acak. Porsi lowongan bergaji sekitar 50% di CA, NY, WA, dan CO, yaitu state yang memiliki aturan transparansi gaji, dan hanya 27–32% di state lain. Komposisi senioritasnya juga sedikit berbeda: Associate mencakup 10,8% lowongan bergaji dibanding 6,8% lowongan tanpa gaji, sedangkan Entry level 25,3% dibanding 31,4%. Karena itu semua kesimpulan penelitian ini hanya berlaku untuk lowongan yang mencantumkan gaji.

**Teks.** Selain banyaknya angka gaji di deskripsi, kolom `skills_desc` kosong pada 99% lowongan, dan `job_skills.csv` hanya berisi 35 kategori yang sangat kasar (misalnya "Information Technology"). Oleh karena itu, untuk RQ2 kami menyusun kamus skill sendiri yang dicocokkan langsung ke teks deskripsi (Bab 5).

## 2.4 Data Uji RQ4

Data uji RQ4 dibangun dari data MotherDuck dengan skrip `scripts/build_motherduck_test.py` melalui lima langkah.

1. **Deduplikasi**: 199.999 lowongan menjadi 164.602, pertama berdasarkan `job_id`, lalu berdasarkan kombinasi judul dan deskripsi.
2. **Negara dan state** ditentukan dari teks lokasi.
3. **Ekstraksi gaji** dari deskripsi dengan pola teks: simbol mata uang diikuti angka atau rentang; gaji per jam dikali 2.080 dan per bulan dikali 12; angka berskala "million/billion", angka dengan "+", dan tunjangan (misalnya "$20K bonus") dibuang. Jika yang tertulis rentang, nilai yang dipakai adalah titik tengahnya.
4. **Filter**: lokasi AS, mata uang USD, gaji $15.000–$500.000, dan judul yang termasuk peran bidang data. Hasilnya **29.928 lowongan**, terdiri dari 8.746 pada semester pertama 2025, 9.073 pada semester kedua 2025, dan 12.109 pada Januari–Agustus 2026. Untuk uji lintas negara diperoleh 7.113 lowongan Inggris dengan gaji dalam GBP.
5. **Masking** angka gaji di teks dengan fungsi yang sama seperti pada data latih.

Karena label gaji RQ4 diambil dari teks dan tidak tersedia sebagai kolom terstruktur, ketepatan ekstraksinya diperiksa terhadap label acuan. Untuk tiga sampel acak berisi masing-masing 100 lowongan, gaji yang tertulis di teks dicatat sebagai label acuan (`config/rq4_manual_labels.csv`), dan sebagian label dicek ulang secara acak. Ekstraksi dianggap benar jika selisihnya dengan label acuan paling besar 2%. Setiap sampel baru dipakai untuk menguji versi ekstraktor terakhir sebelum ekstraktor diperbaiki lagi (Tabel 2.3).

**Tabel 2.3** Presisi ekstraksi gaji per versi

| Versi | Sampel | Benar | Perbaikan sesudahnya |
|---|---|---|---|
| v1 | A | 86/100 | Sering hanya batas bawah rentang yang terambil |
| v2 | B (baru) | 90/100 | Pemisah rentang diperbaiki ("/year to", "between … and", "--", "USD - $") |
| **v3 (final)** | C (baru) | **94/100** | Format min/max, akhiran K, "up to", dan tunjangan |

Presisi yang kami laporkan adalah **sekitar 94%**, diukur pada sampel C yang tidak dipakai untuk memperbaiki ekstraktor. Kesalahan yang tersisa umumnya berasal dari rentang yang ditulis berjauhan ("from $X … up to $Y"), satuan yang bercampur dalam satu teks, dan teks yang menyebut total kompensasi sebagai pengganti gaji pokok.
