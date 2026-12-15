# BAB VII — APLIKASI STREAMLIT

## 7.1 Tujuan dan Pengguna

Sebanyak 71% lowongan dalam data kami tidak mencantumkan gaji. Aplikasi **Gaji Wajar** dibuat agar model hasil penelitian dapat dipakai untuk memperkirakan gaji wajar sebuah posisi, lengkap dengan rentang ketidakpastian dan alasan di balik angkanya. Aplikasi dibangun dengan Streamlit (`app.py`) dan dapat diakses di https://fp-datmin-7frdvmaxugxfwzsflwhkuw.streamlit.app/.

**Tabel 7.1** Pengguna dan manfaat aplikasi

| Pengguna | Manfaat |
|---|---|
| Pencari kerja | Memperkirakan gaji lowongan yang tidak menyebut gaji dan memeriksa apakah tawaran yang diterima wajar |
| Rekruter / HR | Mendapat patokan rentang gaji ketika menulis lowongan |
| Mahasiswa | Melihat keahlian yang biasa diminta untuk suatu profesi dan keahlian yang berkaitan dengan gaji lebih tinggi |
| Dosen / penguji | Membaca ringkasan hasil RQ1–RQ4 beserta detail teknisnya |

Seluruh teks aplikasi ditulis dalam bahasa Indonesia sehari-hari. Istilah teknis seperti MAE, TF-IDF, atau FDR hanya muncul di bagian "Detail teknis" yang tertutup secara default, sehingga pengguna awam tidak harus memahaminya.

## 7.2 Struktur dan Fitur

Aplikasi terdiri atas dua halaman yang dipilih lewat menu di bagian atas:

1. **Gaji & profesi** (`halaman/cek_gaji.py`). Pengguna mengisi form, lalu mendapat perkiraan gaji dan profil profesi.
2. **Hasil penelitian** (`halaman/hasil_penelitian.py`). Ringkasan RQ1–RQ4, satu sub-halaman per RQ.

Setiap fitur memanfaatkan hasil dari salah satu bagian penelitian (Tabel 7.2).

**Tabel 7.2** Fitur aplikasi dan kaitannya dengan penelitian

| No | Fitur | Cara kerja | Kaitan |
|---|---|---|---|
| 1 | Form tiga langkah | (01) nama posisi (wajib) dan deskripsi pekerjaan (opsional); (02) level jabatan dan negara bagian; (03) tipe kerja, satuan gaji, industri, ukuran perusahaan, dan kerja remote (opsional). Angka gaji di dalam deskripsi otomatis disembunyikan. Tidak ada isian jumlah dilihat (*views*) atau pelamar (*applies*). Tersedia tiga contoh lowongan dan tiga tombol nama posisi untuk dicoba dengan satu klik | Aturan anti-kebocoran (Bab 2) |
| 2 | Perkiraan gaji dan rentang wajar | Model fusi TF-IDF + tabular (Ridge) dari RQ1. Rentang wajar adalah kuantil 10% dan 90% dari error log *out-of-fold* di data train, ditampilkan juga sebagai 20 titik "kemungkinan" | RQ1 |
| 3 | Posisi di pasar | Persentil perkiraan terhadap lowongan dengan level yang sama di negara bagian yang sama dalam data latih (seluruh AS jika lowongan pembandingnya kurang dari 30) | EDA |
| 4 | Cek tawaran | Angka tawaran dibandingkan dengan rentang wajar: di bawah, masih wajar, atau di atas | RQ1 |
| 5 | Alasan perkiraan | Kontribusi setiap kata dan atribut = nilai fitur × koefisien Ridge. Empat faktor terbesar ditampilkan sebagai ringkasan, kata yang paling menaikkan perkiraan ditandai di deskripsi, dan daftar lengkap tersedia di "Lihat semua faktor" | Interpretasi model RQ1 |
| 6 | Gaji di iklan yang mirip | 200 lowongan di data latih yang teksnya paling mirip (kemiripan kosinus pada vektor SVD dari RQ3), beserta median dan rentang antarkuartil gajinya | RQ3 |
| 7 | Jenis pekerjaan | Kelompok profesi RQ3 yang paling banyak muncul di antara 200 lowongan termirip, beserta median dan rentang antarkuartil gaji kelompok tersebut | RQ3 |
| 8 | Keahlian yang biasa diminta | Persentase lowongan termirip yang menyebut setiap keahlian dari kamus 171 keahlian, dibagi menjadi keahlian teknis, *soft skill*, serta pendidikan, lisensi & sertifikasi. Tanda ▲ menandai keahlian dengan premi RQ2 minimal 5% | RQ2, RQ3 |
| 9 | Posisi yang berkaitan | Nama posisi yang paling sering muncul di antara 200 lowongan termirip, beserta median gajinya | RQ3 |
| 10 | Layak dipelajari | Keahlian yang sering diminta di lowongan termirip, berpremi signifikan di RQ2, dan belum disebut di deskripsi pengguna, beserta perkiraan kasar gaji jika keahlian itu ditambahkan | RQ2 |
| 11 | Hasil penelitian | Empat sub-halaman RQ1–RQ4 yang dihubungkan oleh garis empat titik. Tiap sub-halaman berisi jawaban singkat, grafik, dan bagian "Detail teknis (untuk penguji)" | RQ1–RQ4 |

## 7.3 Contoh Pemakaian: Lowongan Lengkap

Gambar 7.1 menunjukkan form input. Panel kanan berisi contoh lowongan, tombol "Cukup nama posisi", daftar hasil yang akan ditampilkan, dan cakupan data model.

![Gambar 7.1](../../results/app/fig_app_1_form.jpg)

**Gambar 7.1** Form input tiga langkah dan panel contoh.

Sebagai contoh, kami memakai lowongan *Senior Data Analyst* di California, level menengah-senior, kerja penuh waktu, dengan gaji tahunan. Deskripsinya (94 kata) menyebut SQL, Python, Tableau, A/B testing, dan *data warehouse*. Pengguna juga mengisi tawaran $120.000.

![Gambar 7.2](../../results/app/fig_app_2_estimasi.jpg)

**Gambar 7.2** Perkiraan gaji, rentang wajar, cek tawaran, dan sebaran 20 kemungkinan.

Model memperkirakan gaji **$129.485** setahun (sekitar $62 per jam), dengan rentang wajar **$91.693–$183.580**. Perkiraan ini lebih tinggi dari 57% dari 2.236 lowongan menengah-senior di California dalam data latih. Tawaran $120.000 dinilai **masih wajar**: sekitar 4 dari 10 lowongan serupa membayar lebih rendah. Grafik titik menunjukkan 20 kemungkinan gaji, dan 16 di antaranya jatuh di area kuning (rentang wajar). Warna kuning hanya dipakai untuk hal yang berkaitan langsung dengan isian pengguna, yaitu rentang wajar dan posisi tawarannya.

![Gambar 7.3](../../results/app/fig_app_3_alasan.jpg)

**Gambar 7.3** Empat faktor yang paling memengaruhi perkiraan dan kata yang ditandai di deskripsi.

Faktor yang paling menaikkan perkiraan adalah lokasi di California (+13%), kata "senior" (+8%), dan gaji yang dihitung per tahun (+8%). Industri yang belum diisi menurunkan perkiraan 4%, dan tombol "Isi sekarang" membawa pengguna kembali ke form. Di bawahnya, kata-kata di deskripsi yang paling menaikkan perkiraan diberi warna, misalnya "Senior", "Data Analyst", "analytics", "Python", dan "leadership". Angka-angka ini menunjukkan pola yang dipelajari model, bukan hubungan sebab-akibat.

![Gambar 7.4](../../results/app/fig_app_4_profil.jpg)

**Gambar 7.4** Profil profesi dari 200 lowongan yang paling mirip.

Bagian profil profesi memberi pembanding dari lowongan nyata. Di 200 lowongan termirip, gaji tengahnya $107.967 (separuhnya antara $88.400 dan $130.000). Angka ini lebih rendah dari perkiraan model karena lowongan termirip juga mencakup posisi *Data Analyst* yang tidak senior (37 lowongan, median $87.360), sedangkan model memperhitungkan kata "senior" dan lokasi California. Lowongan contoh termasuk jenis pekerjaan **bisnis, analitik & produk** (median $137.500).

Keahlian teknis yang paling sering diminta adalah SQL (70% lowongan mirip), Tableau, Power BI, dan statistik (masing-masing 42%). *Soft skill* yang paling sering diminta adalah *stakeholder management* (45%), dan 43% lowongan meminta gelar S1. Aplikasi menyarankan tiga keahlian yang belum disebut di deskripsi: *stakeholder management* (+10%), SAS (+9%), dan *machine learning* (+13%). Jika lowongan juga meminta *machine learning*, perkiraan kasarnya menjadi $145.774. Premi ini berasal dari RQ2 dan merupakan asosiasi: lowongan yang meminta keahlian tersebut cenderung bergaji lebih tinggi dibanding lowongan selevel, tetapi menambahkan satu keahlian tidak otomatis menaikkan gaji.

## 7.4 Contoh Pemakaian: Cukup Nama Posisi

Deskripsi pekerjaan boleh dikosongkan, misalnya oleh mahasiswa yang hanya ingin melihat gambaran suatu profesi. Gambar 7.5 menunjukkan hasil untuk nama posisi *Registered Nurse* dengan isian bawaan (California, menengah-senior).

![Gambar 7.5](../../results/app/fig_app_5_judul_saja.jpg)

**Gambar 7.5** Hasil tanpa deskripsi pekerjaan. Kotak biru memberi tahu bahwa perkiraan hanya memakai nama posisi, level, dan lokasi.

Model memperkirakan $141.223 (rentang $100.006–$200.222), sedangkan median 200 lowongan termirip hanya $97.760 dan median kelompok perawat (RN) $97.500. Selisih sebesar ini menunjukkan keterbatasan perkiraan tanpa deskripsi: model hanya bersandar pada beberapa kata di nama posisi ("nurse", "registered nurse", masing-masing +17%) ditambah lokasi California dan level menengah-senior yang dipilih secara bawaan. Hal ini sejalan dengan RQ1, yaitu deskripsi adalah sumber informasi terkuat. Karena itu, aplikasi selalu menampilkan perkiraan model bersama gaji di lowongan termirip, dan memberi peringatan bila deskripsi kosong atau kurang dari 30 kata.

## 7.5 Halaman Hasil Penelitian

Halaman kedua merangkum keempat pertanyaan penelitian untuk pembaca awam (Gambar 7.6). Garis empat titik di bagian atas memuat jawaban singkat tiap RQ: RQ1 "Isi iklan", RQ2 "77 dari 166", RQ3 "28% → 51%", dan RQ4 "Masih". Pengguna berpindah antar-RQ dengan mengklik titiknya.

![Gambar 7.6](../../results/app/fig_app_6_hasil_penelitian.jpg)

**Gambar 7.6** Sub-halaman RQ1 di halaman Hasil penelitian.

Sub-halaman RQ1 memperlihatkan satu lowongan dari data uji yang ditebak dengan lima cara: tanpa melihat apa pun, info lowongan saja, nama posisi saja, nama posisi + deskripsi, dan semuanya. Bagian yang tidak dibaca oleh suatu cara ditampilkan pudar, dan angka gaji di deskripsi ditutup kotak hitam. Di bawahnya, grafik batang menunjukkan rata-rata meleset untuk seluruh 7.027 lowongan uji, dari $43.725 (tanpa melihat apa pun) sampai $22.427 (semuanya). Sub-halaman RQ2–RQ4 disusun dengan pola yang sama. Setiap sub-halaman juga memuat kotak "Yang sempat membuat kami ragu" yang menceritakan satu temuan yang mengubah analisis: skor RQ1 yang lebih bagus tetapi bocor karena angka gaji di deskripsi tidak disembunyikan, kata "LLM" yang ternyata juga berarti gelar hukum (RQ2), satu klaster yang ternyata berisi iklan sisa (RQ3), dan kesimpulan awal bahwa model memburuk yang ternyata disebabkan oleh ekstraktor gaji (RQ4).

## 7.6 Batasan yang Ditampilkan

Batasan model disampaikan di beberapa tempat, bukan dalam satu kotak peringatan saja:

- panel "Cakupan data" di form: model dilatih dari 34 ribu iklan LinkedIn di AS (2024), perkiraan dalam dolar AS, dan tidak berlaku untuk pasar kerja Indonesia;
- peringatan jika deskripsi kosong atau kurang dari 30 kata;
- catatan bahwa angka pada alasan perkiraan adalah pola di data, bukan sebab-akibat, dan bahwa premi pada saran keahlian bukan jaminan gaji naik;
- catatan bahwa daftar keahlian terbatas pada kamus 171 keahlian proyek ini;
- kaki halaman: separuh tebakan meleset kurang dari 18%, masih berlaku untuk iklan 2025–2026 (RQ4), dan perkiraan ini adalah gambaran pasar, bukan nasihat gaji perorangan.

Kinerja model aplikasi di data test adalah MAE $22.427, MdAPE 17,6%, R² skala log 0,730, dan rentang P10–P90 mencakup 81,2% gaji asli.

## 7.7 Implementasi

- **Model ringan.** Model fusi (TF-IDF + Ridge) berukuran sekitar 0,4 MB, model klaster sekitar 8,7 MB, dan indeks kemiripan sekitar 6,2 MB. Aplikasi berjalan tanpa GPU dan di-deploy gratis di Streamlit Community Cloud langsung dari branch `main` repositori GitHub tim.
- **Versi library dikunci** di `requirements.txt`. Model disimpan dengan *pickle* scikit-learn, yang tidak dijamin bisa dibuka oleh versi library yang berbeda.
- **Tidak ada data mentah yang dibawa.** Aplikasi hanya memuat model, ringkasan data latih (untuk posisi di pasar dan lowongan termirip), serta tabel hasil RQ1–RQ4 berukuran kecil di `results/`.
- **Pengujian.** `tests/test_app.py` menjalankan alur lengkap dengan Streamlit AppTest: mengisi form, mengisi tawaran, mencoba ketiga contoh lowongan dan ketiga tombol nama posisi, mengisi nama posisi tanpa deskripsi, lalu membuka keempat sub-halaman RQ. Seluruh langkah lulus. Gambar 7.1–7.6 diambil dari aplikasi yang dijalankan secara lokal dengan kode yang sama dengan versi yang di-deploy.
