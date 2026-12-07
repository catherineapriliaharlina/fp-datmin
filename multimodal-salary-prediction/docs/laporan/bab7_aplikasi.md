# BAB 7 — APLIKASI STREAMLIT

## 7.1 Tujuan dan Pengguna

Sebanyak 71% lowongan dalam data kami tidak mencantumkan gaji. Aplikasi ini dibuat agar model hasil penelitian dapat dipakai untuk memperkirakan gaji wajar sebuah lowongan, lengkap dengan rentang ketidakpastian dan alasan di balik angkanya. Aplikasi dibangun dengan Streamlit (`app.py`) dan dapat diakses di **[URL aplikasi — diisi setelah deploy]**.

**Tabel 7.1** Pengguna dan manfaat aplikasi

| Pengguna | Manfaat |
|---|---|
| Pencari kerja | Memperkirakan gaji lowongan yang tidak menyebut gaji dan memeriksa apakah tawaran yang diterima wajar |
| Rekruter / HR | Mendapat patokan rentang gaji ketika menulis lowongan |
| Mahasiswa | Melihat skill dan kelompok peran yang berasosiasi dengan gaji lebih tinggi |

## 7.2 Fitur

Aplikasi memiliki delapan fitur. Setiap fitur memanfaatkan hasil dari salah satu bagian penelitian (Tabel 7.2).

**Tabel 7.2** Fitur aplikasi dan kaitannya dengan penelitian

| No | Fitur | Cara kerja | Kaitan |
|---|---|---|---|
| 1 | Form input | Judul, deskripsi, senioritas, tipe kerja, state, remote, industri, ukuran perusahaan, satuan gaji. Tidak meminta *views* atau *applies* | Aturan anti-kebocoran (Bab 2.2) |
| 2 | Estimasi dan rentang 80% | Model fusi Ridge dari RQ1. Rentang diambil dari kuantil 10% dan 90% error log *out-of-fold* di data train | RQ1 |
| 3 | "Kenapa angkanya segini?" | Kontribusi setiap kata dan atribut = nilai fitur × koefisien Ridge; ditampilkan 8 faktor penaik dan 8 faktor penurun | Interpretasi model |
| 4 | Posisi di pasar | Histogram gaji lowongan sejenis (senioritas dan state yang sama) di data latih, beserta persentil estimasi | EDA |
| 5 | Cek tawaran | Angka tawaran dibandingkan dengan rentang wajar: di bawah, di dalam, atau di atas | — |
| 6 | Simulasi skill | Skill yang terdeteksi di teks beserta premi terkontrolnya dari RQ2 (hanya yang signifikan); simulasi "bagaimana jika lowongan juga meminta skill X" | RQ2 |
| 7 | Lowongan serupa | 5 lowongan di data latih dengan teks paling mirip (kemiripan kosinus pada vektor SVD dari RQ3), beserta gaji aslinya | RQ3 |
| 8 | Kelompok peran | Lowongan ditempatkan ke cluster RQ3; ditampilkan median dan rentang antarkuartil gaji cluster | RQ3 |

## 7.3 Contoh Pemakaian

Gambar 7.1–7.5 memperlihatkan aplikasi dengan contoh lowongan *Senior Data Analyst* di California, Mid-Senior level, Full-time. Deskripsinya menyebut SQL, Python, Tableau, A/B testing, dan *data warehouse*. Sebagai contoh, pengguna juga mengisi angka tawaran $120.000.

![Gambar 7.1](../../results/app/fig_app_1_form.jpg)

**Gambar 7.1** Form input. Pengguna menempelkan judul dan deskripsi lowongan, lalu memilih atribut lowongan.

![Gambar 7.2](../../results/app/fig_app_2_estimasi.jpg)

**Gambar 7.2** Hasil estimasi, cek tawaran, penjelasan prediksi, dan posisi di pasar.

Model memperkirakan gaji tahunan **$129.485**, dengan rentang wajar **$91.693–$183.580**. Tawaran $120.000 berada di dalam rentang tersebut. Pada grafik penjelasan, faktor yang paling menaikkan prediksi adalah lokasi California, kata "senior", satuan gaji tahunan, dan kata "python". Faktor yang menurunkan prediksi antara lain kata "analyst" dan "junior" (yang muncul pada kalimat tentang membimbing analis junior), serta industri yang tidak diisi. Grafik ini menunjukkan asosiasi yang dipelajari model, bukan sebab-akibat. Di panel kanan, estimasi ini lebih tinggi dari 57% dari 2.236 lowongan Mid-Senior di California dalam data latih.

![Gambar 7.3](../../results/app/fig_app_3_skill.jpg)

**Gambar 7.3** Simulasi skill. Lima skill terdeteksi di deskripsi beserta premi terkontrolnya dari RQ2.

Skill yang terdeteksi adalah A/B testing (premi 9,6%), *data warehouse* (8,8%), Python (7,3%), kepemimpinan (7,0%), dan SQL (3,7%). Jika lowongan juga meminta *machine learning*, perkiraan kasar naik 12,1% menjadi $145.165. Angka ini adalah asosiasi dari data: lowongan yang meminta skill tersebut cenderung bergaji lebih tinggi, tetapi menambahkan satu kata ke lowongan tidak otomatis menaikkan gaji.

![Gambar 7.4](../../results/app/fig_app_4_serupa.jpg)

**Gambar 7.4** Lima lowongan dengan teks paling mirip di data latih, beserta gaji aslinya.

Lowongan yang paling mirip antara lain *Senior Data Analyst – Scientist* ($104.000), *Business Data Analyst* ($88.400 dan $93.600), dan *Data Analyst* ($135.200), dengan kemiripan 0,80–0,84. Fitur ini memberi pembanding nyata di samping angka prediksi model.

![Gambar 7.5](../../results/app/fig_app_5_cluster.jpg)

**Gambar 7.5** Kelompok peran hasil RQ3 dan kotak batasan model.

Lowongan contoh ditempatkan ke kelompok **Bisnis, analitik & produk** (3.811 lowongan di data latih), dengan median gaji $137.500 dan separuh lowongannya bergaji antara $104.000 dan $176.025.

## 7.4 Batasan yang Ditampilkan

Aplikasi selalu menampilkan kotak batasan yang terbuka secara default (Gambar 7.5), berisi:

- model dilatih dari lowongan AS pada April 2024, beserta ringkasan hasil RQ4;
- estimasi hanya berlaku untuk gaji AS dalam USD, bukan pasar Indonesia;
- estimasi adalah perkiraan pasar, bukan nasihat untuk keputusan gaji perorangan;
- kinerja di data test: MAE $22.427 dan error relatif median 17,6%.

Aplikasi juga memberi peringatan jika deskripsi kurang dari 30 kata, karena teks adalah sinyal terkuat bagi model.

## 7.5 Implementasi

- **Model ringan.** Model fusi (TF-IDF + Ridge) berukuran sekitar 0,4 MB dan model cluster sekitar 9 MB, sehingga aplikasi bisa dijalankan tanpa GPU dan di-deploy gratis di Streamlit Community Cloud.
- **Versi library dikunci** di `requirements.txt`. Model disimpan dengan *pickle* scikit-learn, yang tidak dijamin bisa dibuka oleh versi library yang berbeda.
- **Tidak ada data mentah yang dibawa.** Aplikasi hanya memuat model, ringkasan data latih untuk histogram dan lowongan serupa, serta tabel hasil RQ2 dan RQ3.
- **Pengujian.** Alur lengkap (isi form → estimasi → tiga tab fitur tambahan → mengubah pilihan skill) diuji otomatis dengan Streamlit AppTest dan secara manual di browser. Hasil tetap tampil ketika pilihan skill diubah, karena input disimpan di *session state*.
