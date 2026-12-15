# BAB VI — HASIL RQ4: UJI GENERALISASI KE 2025–2026 DAN INGGRIS

RQ4 menanyakan apakah model yang dilatih dari lowongan April 2024 masih bisa dipakai untuk lowongan yang lebih baru. Pertanyaan ini penting karena aplikasi (Bab 7) akan dipakai untuk lowongan saat ini, sedangkan data latihnya hanya mencakup satu bulan pada 2024.

## 6.1 Metode

**Model.** Data MotherDuck hanya memiliki judul, lokasi, dan deskripsi; atribut seperti senioritas, industri, dan ukuran perusahaan tidak tersedia. Karena itu model fusi penuh dari RQ1 tidak bisa diuji di sini. Yang diuji adalah komponen teks dari model RQ1: TF-IDF atas judul dan deskripsi yang sudah di-*masking*, diikuti regresi Ridge dengan alpha = 3 (hasil validasi silang RQ1). Model dilatih pada 26.986 lowongan train LinkedIn 2024 dan tidak dilatih ulang sama sekali. Sebagai pembanding, kami juga menguji varian yang menambahkan state sebagai fitur.

**Data uji.** Model diuji pada tiga kelompok data:

1. test LinkedIn 2024 (7.027 lowongan), untuk semua peran dan untuk peran bidang data saja (557 lowongan);
2. MotherDuck AS 2025–2026 peran bidang data (29.928 lowongan), secara keseluruhan dan per periode;
3. MotherDuck Inggris peran bidang data (7.113 lowongan, gaji dalam GBP).

Perbandingan yang adil untuk data MotherDuck adalah dengan test LinkedIn **peran bidang data**, karena MotherDuck hanya berisi lowongan bidang data.

**Metrik.** Kami memakai MAE (dalam dolar), MdAPE (median error relatif), R² pada skala log, korelasi Spearman ρ (apakah urutan gaji dari rendah ke tinggi masih terbaca), dan bias median, yaitu median dari (prediksi/aktual − 1). Bias positif berarti model cenderung memprediksi terlalu tinggi. Selang kepercayaan 95% dihitung dengan bootstrap 1.000 kali: per perusahaan untuk data LinkedIn, dan per baris untuk MotherDuck karena data itu tidak memiliki kolom perusahaan. Untuk Inggris hanya Spearman yang dihitung. Model memprediksi gaji pasar AS dalam USD, sedangkan labelnya dalam GBP, sehingga yang masuk akal dibandingkan hanyalah urutannya.

## 6.2 Hasil

Hasil utama ada di Tabel 6.1 dan Gambar 6.1 (sumber: `results/rq4/rq4_table.csv`).

**Tabel 6.1** Kinerja model teks pada setiap data uji

| Data uji | n | MAE | MdAPE [CI 95%] | Spearman ρ [CI 95%] | Bias median | Median gaji aktual |
|---|---|---|---|---|---|---|
| LinkedIn 2024 test, semua peran | 7.027 | $23.131 | 18,1% [17,4; 18,9] | 0,863 [0,846; 0,876] | +1,7% | $83.200 |
| LinkedIn 2024 test, peran data | 557 | $27.793 | 18,0% [15,9; 20,0] | 0,757 [0,680; 0,810] | +0,5% | $105.000 |
| **MotherDuck AS 2025–26, peran data** | **29.928** | **$31.900** | **17,5% [17,3; 17,7]** | **0,737 [0,732; 0,743]** | **−0,4%** | **$142.000** |
| — 2025 semester 1 | 8.746 | $31.586 | 17,4% | 0,741 | −1,8% | $142.288 |
| — 2025 semester 2 | 9.073 | $31.259 | 17,2% | 0,750 | −0,6% | $140.000 |
| — 2026 (Jan–Agu) | 12.109 | $32.609 | 17,8% | 0,726 | +0,6% | $143.000 |
| MotherDuck Inggris (GBP), peran data | 7.113 | — | — | 0,707 [0,693; 0,720] | — | £65.000 |

Menambahkan state ke model hanya sedikit mengubah hasil: pada data AS 2025–2026, MdAPE menjadi 17,2% dan Spearman 0,746.

![Gambar 6.1](../../results/rq4/fig_rq4.png)

**Gambar 6.1** Kinerja model teks pada test LinkedIn 2024 dan data MotherDuck 2025–2026. Error relatif pada data baru setara dengan error pada data 2024.

Untuk melihat apakah perubahan antarperiode nyata atau hanya kebetulan sampel, selisih antarperiode dihitung beserta selang kepercayaannya (Tabel 6.2, sumber: `results/rq4/rq4_drift.csv`). Selisih dianggap signifikan jika selang kepercayaannya tidak memuat nol.

**Tabel 6.2** Selisih kinerja antarperiode (model teks)

| Perbandingan | Metrik | Selisih | CI 95% | Signifikan? |
|---|---|---|---|---|
| MotherDuck 2025–26 − LinkedIn 2024 (peran data) | MdAPE | −0,4 poin | [−2,6; 1,6] | Tidak |
| MotherDuck 2025–26 − LinkedIn 2024 (peran data) | Spearman | −0,019 | [−0,073; 0,059] | Tidak |
| 2026 − 2025 semester 1 | MdAPE | +0,45 poin | [−0,07; 0,94] | Tidak |
| 2026 − 2025 semester 1 | Spearman | −0,016 | [−0,029; −0,001] | Ya (kecil) |
| 2026 − 2025 semester 1 | Bias median | +2,3 poin | [1,4; 3,1] | Ya |

## 6.3 Pembahasan

**Error relatif tidak memburuk.** Pada lowongan bidang data 2025–2026, model yang dilatih dari data April 2024 memiliki MdAPE 17,5%, hampir sama dengan 18,0% pada test LinkedIn 2024 untuk peran yang sama. Selisihnya tidak signifikan. Urutan gaji juga masih terbaca dengan baik (ρ 0,74 dibanding 0,76). Artinya, hubungan antara isi teks lowongan dan tingkat gajinya cukup stabil selama sekitar dua tahun.

**MAE dalam dolar naik karena gajinya lebih tinggi.** MAE naik dari $27.793 menjadi $31.900. Kenaikan ini terutama disebabkan median gaji di data uji yang lebih tinggi ($142.000 dibanding $105.000). Dengan error relatif yang sama, gaji yang lebih besar menghasilkan error dalam dolar yang lebih besar pula. Karena itu MdAPE lebih tepat dipakai untuk membandingkan data dengan tingkat gaji yang berbeda.

**Bias hampir nol.** Bias median pada data 2025–2026 adalah −0,4%, sehingga model tidak secara sistematis meremehkan gaji lowongan baru, padahal median gajinya jauh lebih tinggi. Penjelasan yang paling mungkin adalah perbedaan komposisi: lowongan bidang data di MotherDuck tampaknya lebih banyak berisi peran senior dan teknis, dan teksnya dikenali oleh model sebagai peran bergaji tinggi. Jika benar, selisih median $142.000 dan $105.000 lebih banyak mencerminkan jenis lowongan yang berbeda daripada kenaikan gaji untuk peran yang sama. Penjelasan ini masih berupa interpretasi dan belum kami uji secara langsung.

**Ada tanda pergeseran kecil di dalam 2025–2026.** Dari semester pertama 2025 ke 2026, bias naik 2,3 poin dan Spearman turun 0,016; keduanya signifikan walaupun kecil. MdAPE naik 0,45 poin, tetapi belum signifikan. Dugaan kami, kata-kata yang pada 2024 menandai lowongan bergaji tinggi, seperti istilah AI dan *machine learning*, makin umum dipakai pada 2026, sehingga daya pembedanya melemah. Dugaan ini perlu diuji lebih lanjut. Untuk pemakaian praktis, hasil ini menunjukkan bahwa model perlu dilatih ulang secara berkala.

**Lintas negara.** Pada lowongan Inggris, urutan gaji masih terbaca dengan ρ 0,71, sedikit lebih lemah daripada AS. Pola "peran mana yang lebih mahal" sebagian besar berlaku juga di Inggris, tetapi nilai absolut prediksi tidak bisa dipakai karena mata uang dan pasarnya berbeda.

**Koreksi terhadap uji awal.** Uji awal yang memakai ekstraktor gaji versi pertama menunjukkan MdAPE naik dari 17% ke 19%, seolah-olah model memburuk pada data baru. Setelah ditelusuri, kenaikan itu sebagian besar berasal dari label yang terlalu rendah, karena ekstraktor v1 sering hanya mengambil batas bawah rentang gaji. Setelah ekstraktor diperbaiki dan divalidasi (presisi sekitar 94%, Bab 2.4), penurunan itu tidak lagi terlihat. Kejadian ini menunjukkan bahwa kualitas label data uji sama pentingnya dengan kualitas model; tanpa pemeriksaan manual, kami akan menarik kesimpulan yang salah.

**Keterbatasan.**

- Pengujian hanya mencakup lowongan bidang data, sehingga hasilnya belum tentu berlaku untuk bidang lain.
- Label gaji berasal dari ekstraksi teks, dengan sekitar 6% label yang salah.
- Sumber MotherDuck berbeda dari LinkedIn, sehingga efek waktu dan efek sumber data bercampur. Karena itu kami juga melaporkan perbandingan antarperiode di dalam MotherDuck, yang bebas dari efek sumber.
- Model fusi penuh tidak bisa diuji karena atribut tabularnya tidak tersedia.

**Jawaban RQ4.** Model teks yang dilatih dari lowongan April 2024 tetap memiliki error relatif sekitar 17–18% pada lowongan bidang data AS tahun 2025–2026 dan masih mampu mengurutkan gaji lowongan di Inggris. Ada tanda pergeseran kecil yang signifikan dari 2025 ke 2026, sehingga model sebaiknya dilatih ulang secara berkala jika dipakai jangka panjang.
