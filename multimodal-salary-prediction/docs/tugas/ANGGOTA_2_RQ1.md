# Panduan Anggota 2 — RQ1 (Modeling)

**Perkiraan waktu: ±4–5 jam.** Kamu tidak perlu menjalankan kode. Semua hasil sudah ada di repo.

| Langkah | Waktu | Hasil |
|---|---|---|
| 1. Pahami tujuan & alasan metode (bagian A–B di bawah) | 1 jam | Paham |
| 2. Periksa hasil dengan daftar cek (bagian C) | 30 menit | Centang semua / catat yang janggal |
| 3. Tulis ulang draf bab Metode + RQ1 dengan bahasamu sendiri | 2 jam | `docs/draf/bab3_metode.md` & `bab4_rq1.md` versi kamu |
| 4. Latihan tanya-jawab (bagian E) | 1 jam | Bisa menjawab tanpa melihat catatan |

---

## A. Tujuan RQ1 (satu paragraf)

RQ1 bertanya: **apakah menggabungkan teks lowongan (judul + deskripsi) dengan atribut tabular (senioritas, tipe kerja, state, industri, ukuran perusahaan, satuan gaji) menghasilkan prediksi gaji yang lebih akurat daripada memakai salah satunya saja?** Kami membandingkan empat set fitur:
- **T** (tabular saja);
- **Judul** (judul saja);
- **Teks** (judul + deskripsi);
- **Fusi** (teks + tabular).

Semua set dibandingkan dengan dua model (Ridge dan HistGradientBoosting) dan cara evaluasi yang sama. Fusi dianggap lebih baik hanya jika selisih error-nya terhadap pembanding **signifikan secara statistik**, yaitu interval kepercayaan 95% bootstrap tidak memuat nol.

## B. Kenapa metodenya begini (wajib paham, ini yang biasanya ditanya)

| Keputusan | Alasan singkat |
|---|---|
| **Split per perusahaan** (test 20% berisi perusahaan yang tidak ada di train; CV GroupKFold 5) | Satu perusahaan sering memakai template deskripsi yang sama. Kalau lowongan dari perusahaan yang sama ada di train dan test, model "menghafal" template, sehingga akurasi terlihat bagus padahal tidak berlaku untuk perusahaan baru. Di uji awal, split acak memberi MAE ±8% lebih rendah (terlalu optimistis). |
| **Angka gaji di deskripsi di-masking** (diganti token `salmask`) | 72% deskripsi menyebut "$angka", sering rentang gaji itu sendiri. Tanpa masking, model membaca jawabannya dari teks (kebocoran target). Bukti: fusi tanpa masking MAE $21.901 vs dengan masking $22.427. Versi tanpa masking lebih "akurat" justru karena curang. |
| **Kolom terlarang**: views, applies, expiry, closed_time, min/med/max_salary | Views/applies baru diketahui *setelah* lowongan tayang, jadi tidak tersedia saat memprediksi. min/max salary = jawabannya sendiri. |
| **Target log(gaji)** | Gaji miring ke kanan (skewness 1,68). Setelah log hampir simetris (0,10), sehingga model linear bekerja lebih baik dan error menjadi relatif (persen). |
| **Semua transformasi di-fit di dalam fold** (TF-IDF, SVD, encoder) | Kalau TF-IDF dipelajari dari seluruh data, informasi dari data validasi bocor ke pelatihan. |
| **Dua model** (Ridge & HGB) | Supaya kesimpulan "fusi lebih baik" tidak bergantung pada satu jenis model. Ridge cocok untuk TF-IDF yang sangat lebar dan jarang; HGB menangkap interaksi non-linear (teks diringkas SVD 100 dimensi). |
| **Baseline median** | Patokan minimal: menebak median gaji untuk semua lowongan. Model yang tidak jauh lebih baik dari ini tidak berguna. |
| **Bootstrap per perusahaan** untuk selisih MAE | Satu angka MAE tidak menunjukkan ketidakpastian. Bootstrap mengambil ulang perusahaan di test 2.000 kali dan menghitung selisih MAE tiap kali. Kalau 95% hasilnya di bawah nol, fusi benar lebih baik. Resampling dilakukan per perusahaan (bukan per baris) karena lowongan dari perusahaan yang sama tidak independen. |
| **Tuning sama untuk semua set** | Perbandingan adil: setiap set fitur mendapat grid parameter yang sama (Ridge alpha 0,3/1/3/10; HGB learning rate × jumlah daun), dipilih dari MAE CV. |

## C. Daftar cek hasil (buka file ini di GitHub)

File: `results/rq1/`
- `test_table.csv`: metrik di data test;
- `cv_table.csv`: rata-rata ± std dari 5 fold;
- `bootstrap_delta.csv`: selisih MAE + CI;
- `per_group.csv`: MAE per kelompok;
- `fig_ablation.png`: grafik utama.

- [ ] Semua model lebih baik dari baseline median (MAE $43.725).
- [ ] Urutan di test sama dengan di CV: T paling buruk, lalu Judul, Teks, Fusi paling baik. Lihat `cv_table.csv` kolom `MAE_mean` pada baris `terbaik = True`.
- [ ] Di `bootstrap_delta.csv`, baris `ridge|Fusi` vs `ridge|Teks`: `ci_hi` < 0, artinya fusi signifikan lebih baik.
- [ ] Baris `hgb|Fusi` vs `hgb|Teks`: juga signifikan. Kesimpulan sama di dua model.
- [ ] Baris `hgb|Fusi` vs `ridge|Fusi`: CI memuat 0, artinya kedua model setara.
- [ ] Baris fusi vs fusi tanpa pay_period: CI memuat 0. Pay_period tidak menambah akurasi jika teks sudah ada (teks biasanya sudah menyebut "per hour").
- [ ] Baris fusi vs fusi tanpa masking: `B_lebih_baik_signifikan = True`. Versi tanpa masking "lebih baik" karena bocor; ini bukti masking diperlukan.
- [ ] `per_group.csv`: error terbesar ada di Director/Executive (sedikit data, gaji sangat bervariasi); lowongan per jam (HOURLY) error-nya jauh lebih kecil dalam dolar.

Kalau ada yang tidak sesuai, tulis di grup dan sebut file + baris.

## D. Angka kunci (untuk bab RQ1)

| Set fitur | Ridge MAE test | HGB MAE test | Ridge MAE CV (mean ± std) |
|---|---|---|---|
| Baseline median | 43.725 | — | — |
| T (tabular) | 30.575 | 29.343 | 29.089 ± 980 |
| Judul | 25.473 | 27.474 | 24.884 ± 708 |
| Teks (judul + deskripsi) | 23.131 | 23.851 | 22.548 ± 984 |
| **Fusi** | **22.427** | **22.509** | **21.523 ± 854** |

Fusi Ridge di test: MdAPE 17,6%, R² log 0,730.

**Selisih MAE, test, CI 95% bootstrap per perusahaan:**
- Ridge, fusi − teks: −$704 [−1.070; −341] → signifikan.
- HGB, fusi − teks: −$1.341 [−1.990; −712] → signifikan.
- Ridge, teks − tabular: −$7.445 [−8.473; −6.424]. Teks memberi lompatan terbesar.
- Ridge, teks − judul: −$2.343 [−3.011; −1.710]. Deskripsi menambah informasi di atas judul.
- HGB fusi − Ridge fusi: +$83 [−381; 568] → tidak berbeda.

**Jawaban RQ1 (satu kalimat):** Ya. Fusi teks + tabular paling akurat di kedua model, dan keunggulannya atas teks saja signifikan, tetapi kecil (±3% MAE). Sumbangan terbesar datang dari teks: menambah teks ke tabular menurunkan MAE ±27% ($30.575 → $22.427).

## E. Latihan tanya-jawab

1. **Kenapa tidak pakai split acak biasa?** Template deskripsi perusahaan yang sama bisa muncul di train dan test, sehingga hasilnya terlalu optimistis. Kami ingin tahu kinerja untuk perusahaan yang belum pernah dilihat.
2. **Apa itu masking dan kenapa perlu?** Angka gaji di deskripsi diganti token. Tanpa itu, model membaca jawabannya dari teks. Buktinya, MAE turun $526 tanpa masking, dan turunnya itu karena bocor.
3. **Kenapa selisih fusi vs teks cuma $704, apa itu berarti?** Kecil secara dolar (±3%), tapi konsisten: signifikan di bootstrap dan muncul di dua model. Artinya atribut tabular menambah sedikit informasi yang belum tertulis di teks (state, industri, ukuran perusahaan).
4. **Kenapa Ridge setara dengan HGB?** Teks TF-IDF sangat lebar dan jarang (20 ribu kata). Model linear dengan regularisasi bekerja baik di data seperti ini, sedangkan HGB harus memakai ringkasan SVD yang membuang sebagian informasi.
5. **Bagaimana bootstrap per perusahaan bekerja?** Ambil acak perusahaan dari test dengan pengembalian, hitung MAE kedua model di sampel itu, lalu catat selisihnya. Ulangi 2.000 kali. CI 95% = persentil 2,5% dan 97,5% dari selisih itu.
6. **Kenapa target pakai log?** Gaji miring ke kanan. Log membuat sebaran simetris dan error menjadi relatif: salah $10 ribu di gaji $40 ribu lebih parah daripada di gaji $200 ribu.
7. **Kenapa views/applies tidak dipakai, padahal mungkin menaikkan akurasi?** Keduanya baru ada setelah lowongan tayang, jadi tidak tersedia saat orang ingin memperkirakan gaji. Memakainya = kebocoran waktu.
8. **Kenapa pay_period tidak berpengaruh di fusi?** Informasi "per hour" atau jenis pekerjaan per jam sudah tersirat di teks, sehingga kolom pay_period menjadi berulang (redundan).
9. **Apa kelemahan hasil ini?** Data hanya AS, April 2024. Hanya 29% lowongan mencantumkan gaji (bias seleksi). Gaji per jam dikali 2.080 (asumsi full-time). Grid tuning HGB kecil.
10. **Apa hubungan RQ1 dengan aplikasi?** Aplikasi memakai model fusi Ridge yang sama (alpha 3, MAE $22.427), karena paling akurat dan cukup ringan untuk di-deploy.
