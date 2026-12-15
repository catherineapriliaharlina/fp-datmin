Berikut draf **Bab 5 (`docs/laporan/bab5_rq3.md`)** yang disusun ulang agar lebih tajam, argumentatif, dan matang secara analisis—sekitar **200 baris**, bebas dari sintaks gambar yang berpotensi rusak, dan siap langsung disalin ke VS Code.

````markdown
# BAB 5 — METODOLOGI DAN HASIL RQ3: KLASTER PROFESI DAN PERBEDAAN GAJI

RQ3 meneliti apakah kelompok profesi yang terbentuk secara otomatis **hanya dari kemiripan teks iklan lowongan**—tanpa melihat informasi gaji maupun label industri—memiliki distribusi gaji yang berbeda secara signifikan, serta seberapa besar kontribusi klaster tersebut dalam menjelaskan variasi kompensasi. Analisis ini melengkapi RQ1 dan RQ2 dengan memetakan struktur okupasi dari fungsi pekerjaan nyata, bukan sekadar label industri perusahaan yang luas atau keterampilan individual secara terpisah.

Di pasar kerja aktual, satu label industri perusahaan sering menaungi peran dengan standar gaji yang terpaut jauh: rumah sakit, bank, maupun jaringan ritel sama-sama merekrut staf gudang, tenaga administrasi, akuntan, hingga insinyur perangkat lunak. Pengelompokan tanpa pengawasan (*unsupervised clustering*) berbasis teks membantu mengurai struktur okupasi tersebut secara objektif dan terukur.

## 5.1 Data dan Pembersihan Teks Khusus Clustering

Analisis RQ3 menggunakan seluruh **34.013 lowongan** pada dataset bersih `clean.parquet` (Bab 2.2). Karena *clustering* tidak melatih model prediksi terawasi, seluruh data digunakan tanpa pemisahan *train-test*. Untuk mencegah penalaran melingkar (*circularity* / *data leakage*), variabel `normalized_salary` serta atribut terstruktur (industri, senioritas, lokasi, ukuran perusahaan, dan tipe kerja) **tidak dilibatkan** selama pembentukan klaster; variabel-variabel tersebut baru dievaluasi setelah klaster terbentuk.

Iklan lowongan kerja umumnya memuat kalimat standar berulang seperti profil perusahaan, prosedur lamaran, dan pernyataan *Equal Employment Opportunity* (EEO). Jika tidak dibersihkan, algoritma akan mengelompokkan iklan berdasarkan kemiripan templat perusahaan, bukan kesamaan fungsi pekerjaan.

Pembersihan teks dijalankan melalui `_sentences` dan `cluster_texts` pada `src/salary_common.py` melalui tiga tahap berikut:

1. **Pemecahan kalimat dan penyaringan EEO.** Deskripsi dipecah berdasarkan tanda baca akhir kalimat, baris baru, poin (*bullet*), atau spasi panjang, lalu diubah menjadi huruf kecil. Kalimat pendek ($\le 25$ karakter) dan kalimat yang memuat $\ge 2$ kata kunci EEO (seperti *race*, *religion*, *gender*, *veteran*, *disability*) dibuang agar kalimat uraian tugas yang kebetulan menyebut satu kata umum tidak ikut terhapus.
2. **Penghapusan kalimat templat (*boilerplate*).** Kalimat identik yang muncul pada $\ge 5$ iklan (`BOILER_MIN = 5`) dianggap sebagai templat dan dibuang. Tahap ini menyaring **16.947 kalimat templat unik**. Pada evaluasi sampel 2.000 iklan, median panjang teks turun dari **516 kata menjadi 375 kata**, dan **40% iklan** kehilangan lebih dari 20% katanya.
3. **Pembobotan judul dan *masking*.** Teks akhir menggabungkan **judul lowongan yang diulang tiga kali** bersama deskripsi bersih, lalu diproses lewat `build_text` untuk menyamarkan angka gaji menjadi token `salmask`. Pengulangan judul memberi bobot lebih besar pada nama posisi sebagai sinyal profesi yang paling padat.

## 5.2 Representasi Fitur dan Algoritma Clustering

Alur ekstraksi fitur, reduksi dimensi, normalisasi, dan pengelompokan dijalankan melalui `scripts/rq3_clusters.py` (Tabel 5.1).

**Tabel 5.1** Tahapan representasi fitur dan parameter *clustering* RQ3

| Tahap | Metode | Parameter Utama | Tujuan & Keluaran |
|---|---|---|---|
| Ekstraksi fitur teks | `TfidfVectorizer` | `max_features=10000`, `ngram_range=(1, 2)`, `min_df=5`, **`max_df=0.3`**, `sublinear_tf=True`, tanpa *stop words* & `salmask` | Matriks jarang $34.013 \times 10.000$ (kepadatan 1,86%); membuang kata umum yang muncul di $>30\%$ iklan |
| Reduksi dimensi | `TruncatedSVD` | `n_components=100`, `random_state=42` | Matriks padat $34.013 \times 100$ (*Latent Semantic Analysis*), menangkap 16,3% variasi TF-IDF dan meredam variasi istilah/singkatan |
| Normalisasi vektor | `Normalizer` | Norma $L_2$ ($\|\mathbf{x}\|_2 = 1$) | Menyamakan urutan jarak Euclidean dengan jarak kosinus agar kemiripan bergantung pada arah topik, bukan panjang teks |
| Pengelompokan | `KMeans` | Grid $k \in \{8, 9, \dots, 20\}$, `n_init=5`, `random_state=42` | Mengelompokkan seluruh lowongan ke dalam $k$ klaster profesi |

Batas atas `max_df=0.3` mencegah istilah umum yang muncul di hampir semua iklan mengaburkan batas antarprofesi. Proyeksi ke 100 komponen SVD membantu menyatukan variasi istilah seperti *RN* dan *registered nurse* sekaligus mempercepat KMeans, sedangkan normalisasi $L_2$ membuat jarak Euclidean sebanding dengan jarak kosinus.

### Pemilihan Jumlah Klaster ($k$) dan Evaluasi *Silhouette*

KMeans dijalankan untuk $k = 8$ hingga $k = 20$ dan dievaluasi menggunakan skor *silhouette* pada sampel acak 5.000 lowongan (`random_state=42`). Dipilih **$k$ terkecil** yang skor *silhouette*-nya berada dalam toleransi `TOL = 0,003` di bawah skor tertinggi.

**Tabel 5.2** Skor *silhouette* dan *inertia* KMeans untuk $k = 8$ sampai $k = 20$

| $k$ | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | **17** | 18 | 19 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Silhouette** | 0,0585 | 0,0589 | 0,0645 | 0,0658 | 0,0668 | 0,0692 | 0,0698 | 0,0685 | 0,0740 | **0,0762** | 0,0740 | 0,0758 | 0,0781 |
| **Inertia** | 22.211 | 21.841 | 21.522 | 21.239 | 20.994 | 20.721 | 20.520 | 20.301 | 20.058 | **19.870** | 19.666 | 19.495 | 19.375 |

Skor tertinggi tercapai pada $k = 20$ (0,0781), sehingga ambang toleransinya adalah $0,0781 - 0,003 = 0,0751$. Nilai yang memenuhi adalah $k = 17$ (0,0762), $k = 19$ (0,0758), dan $k = 20$ (0,0781); berdasarkan aturan *k* terkecil, ditetapkan **$k = 17$**. Skor *silhouette* 0,0762 tergolong rendah karena ruang berdimensi tinggi (100 komponen SVD) serta batas profesi yang kontinu dan saling beririsan, sehingga kelayakan klaster dinilai bersama koherensi domain dan daya beda gaji.

## 5.3 Profil dan Evaluasi Nama 17 Klaster Profesi

Penamaan ke-17 klaster dilakukan secara *human-in-the-loop* berdasarkan 12 kata khas dengan selisih bobot TF-IDF tertinggi, lima judul lowongan tersering, dan industri dominan, lalu disimpan pada `config/cluster_labels.csv` (Tabel 5.3).

**Tabel 5.3** Profil 17 klaster profesi hasil pengelompokan teks ($N = 34.013$)

| ID | Nama Klaster | $n$ | Kata Khas Utama | Judul Lowongan Tersering |
|---:|---|---:|---|---|
| 0 | Pendidikan & guru | 880 | *students, teacher, school, teaching, education, children* | *special education teacher, speech language pathologist, school psychologist* |
| 1 | Administrasi & asisten eksekutif | 869 | *assistant, administrative, executive assistant, office, clerical* | *administrative assistant, executive assistant, office manager* |
| 2 | Bisnis, analitik & produk | 3.811 | *teams, strategic, strategy, product, stakeholders, analyst* | *data analyst, business analyst, product manager, program manager* |
| 3 | Ritel, toko & perhotelan | 1.841 | *store, guest, retail, food, merchandise, hotel, restaurant* | *general manager, store manager, assistant store manager, sales associate* |
| 4 | Software & IT/cloud | 2.829 | *engineer, software, developer, cloud, security, technologies* | *software engineer, senior software engineer, full stack engineer, data engineer* |
| 5 | Sales & business development | 2.477 | *sales, account, sales representative, territory, selling* | *account executive, account manager, sales representative* |
| 6 | Teknik (elektro, mesin, manufaktur) | 1.548 | *engineer, engineering, design, electrical, manufacturing, mechanical* | *electrical engineer, manufacturing engineer, quality engineer, mechanical engineer* |
| 7 | Gudang & produksi | 2.097 | *shift, warehouse, safety, operator, production, forklift* | *warehouse associate, material handler, production supervisor, forklift operator* |
| 8 | Kesehatan klinis & terapi | 2.493 | *patient, care, clinical, health, medical, treatment, therapy* | *physical therapist, medical assistant, nurse practitioner, phlebotomist* |
| 9 | Hukum | 758 | *attorney, litigation, law, legal, firm, paralegal, counsel* | *associate attorney, paralegal, attorney, litigation paralegal* |
| 10 | Akuntansi & keuangan | 1.970 | *accounting, accountant, financial, tax, finance, controller* | *senior accountant, staff accountant, controller, accountant* |
| 11 | Pemasaran & kreatif | 1.498 | *marketing, media, content, digital, creative, campaigns, brand* | *marketing manager, graphic designer, marketing coordinator* |
| 12 | Perawat (RN) | 1.121 | *nurse, rn, registered nurse, nursing, surg, med surg* | *registered nurse, travel rn - med surg, travel rn - telemetry* |
| 13 | Konstruksi & manajemen proyek | 1.314 | *project, construction, project manager, estimator* | *project manager, construction project manager, construction superintendent* |
| 14 | Teknisi & pemeliharaan | 1.495 | *technician, maintenance, equipment, repair, electrical, mechanical* | *maintenance technician, service technician, field service technician* |
| 15 | Pekerjaan per jam level awal | 2.275 | *associate, hour, merchandiser, retail, starting, job id* | *package handler - part time, customer service representative, assistant manager* |
| 16 | SDM, kepatuhan & administrasi umum | 4.737 | *specialist, compliance, policies, human resources, regulations* | *human resources generalist, human resources manager, customer service representative* |

Sebanyak **15 dari 17 nama klaster** sudah koheren secara domain dan mampu memisahkan spesialisasi berdekatan, seperti **Perawat (RN)** (Klaster 12) dari **Kesehatan klinis & terapi** (Klaster 8), serta **Software & IT/cloud** (Klaster 4) dari **Teknik (elektro, mesin, manufaktur)** (Klaster 6). Dua klaster memiliki variasi lebih tinggi: **Klaster 15** (*Pekerjaan per jam level awal*) terbentuk terutama dari gaya iklan operasional per jam yang singkat, sedangkan **Klaster 16** (*SDM, kepatuhan & administrasi umum*) adalah klaster terbesar ($n = 4.737$) yang menampung fungsi pendukung kantor umum. Keduanya tetap layak dipertahankan sebagai label ringkas dengan catatan heterogenitas tersebut.

## 5.4 Distribusi Gaji Antar-Klaster dan Uji Statistik

Distribusi gaji tahunan (`normalized_salary`) dihitung per klaster beserta proporsi upah per jam (`pct_hourly`) dan proporsi posisi *Mid-Senior* ke atas (`pct_mid_senior_ke_atas`) (Tabel 5.4).

**Tabel 5.4** Distribusi gaji tahunan (USD) dan karakteristik per klaster (diurutkan dari median terendah)

| ID | Nama Klaster | $n$ | Q25 | Median | Q75 | Mean | Per Jam (%) | Mid-Senior+ (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | Ritel, toko & perhotelan | 1.841 | $36.088 | **$42.640** | $57.500 | $50.427 | 75,4% | 35,0% |
| 7 | Gudang & produksi | 2.097 | $38.480 | $44.408 | $56.160 | $50.530 | 83,7% | 14,7% |
| 15 | Pekerjaan per jam level awal | 2.275 | $35.360 | $44.720 | $67.550 | $61.168 | 72,7% | 25,4% |
| 1 | Administrasi & asisten eksekutif | 869 | $45.594 | $55.000 | $75.000 | $64.394 | 54,2% | 21,5% |
| 0 | Pendidikan & guru | 880 | $45.000 | $60.000 | $79.206 | $66.767 | 41,2% | 23,0% |
| 14 | Teknisi & pemeliharaan | 1.495 | $48.880 | $61.360 | $76.000 | $65.150 | 73,0% | 15,7% |
| 8 | Kesehatan klinis & terapi | 2.493 | $46.904 | $71.890 | $119.289 | $94.464 | 61,9% | 27,8% |
| 16 | SDM, kepatuhan & administrasi umum | 4.737 | $54.080 | $73.000 | $100.360 | $83.289 | 35,1% | 39,8% |
| 5 | Sales & business development | 2.477 | $60.000 | $80.000 | $120.000 | $96.746 | 11,9% | 36,1% |
| 11 | Pemasaran & kreatif | 1.498 | $62.400 | $84.675 | $119.075 | $96.901 | 26,4% | 40,1% |
| 10 | Akuntansi & keuangan | 1.970 | $68.610 | $91.760 | $125.000 | $102.244 | 17,6% | 53,0% |
| 12 | Perawat (RN) | 1.121 | $76.960 | $97.500 | $118.903 | $98.154 | 72,4% | 60,5% |
| 6 | Teknik (elektro, mesin, manufaktur) | 1.548 | $87.500 | $107.500 | $135.200 | $113.718 | 24,7% | 47,5% |
| 13 | Konstruksi & manajemen proyek | 1.314 | $87.500 | $112.500 | $135.000 | $113.868 | 25,8% | 57,8% |
| 9 | Hukum | 758 | $77.500 | $122.500 | $170.000 | $135.623 | 14,4% | 35,2% |
| 4 | Software & IT/cloud | 2.829 | $110.000 | $135.200 | $166.400 | $140.695 | 32,0% | 58,0% |
| 2 | Bisnis, analitik & produk | 3.811 | $104.000 | **$137.500** | $176.025 | $145.660 | 15,0% | 62,6% |

Rentang median gaji terentang lebih dari tiga kali lipat (**$42.640** pada *Ritel, toko & perhotelan* hingga **$137.500** pada *Bisnis, analitik & produk*). Klaster di papan bawah banyak memakai skema upah per jam (72,7%–83,7%) dan didominasi peran level awal, sedangkan klaster di papan atas banyak memuat posisi *Mid-Senior* ke atas (47,5%–62,6%). **Perawat (RN)** mencatat median $97.500 meski 72,4% berupah per jam karena tarif per jam profesi keperawatan tersertifikasi tinggi.

### Uji Kruskal–Wallis dan Tambahan Daya Penjelas Regresi ($R^2$)

Perbedaan distribusi gaji non-normal antar-17 klaster diuji menggunakan **Kruskal–Wallis** dengan ukuran efek $\varepsilon^2 = (H - k + 1)/(N - k)$, lalu dibandingkan dua model regresi OLS untuk $\log(\text{normalized\_salary})$: kontrol tabular saja (senioritas, lokasi, industri, tipe kerja, satuan gaji, dan ukuran perusahaan) versus kontrol tabular ditambah indikator 17 klaster (Tabel 5.5).

**Tabel 5.5** Ringkasan uji non-parametrik dan perbandingan daya penjelas regresi OLS

| Pengujian / Metrik | Hasil | Interpretasi |
|---|---|---|
| Uji Kruskal–Wallis ($df = 16$) | Signifikan ($p < 0,001$) | Distribusi gaji ke-17 klaster berbeda secara statistik |
| Ukuran efek ($\varepsilon^2$) | **0,40** | Efek besar; ~40% variasi peringkat gaji berkaitan dengan klaster profesi |
| $R^2$ regresi OLS (kontrol tabular saja) | **0,28** | Variasi $\log(\text{gaji})$ yang dijelaskan variabel kontrol tabular saja |
| $R^2$ regresi OLS (kontrol tabular + 17 klaster) | **0,51** | Penambahan indikator klaster menaikkan $R^2$ sebesar **+0,23** (+23 poin persentase) |

Kenaikan $R^2$ dari **0,28 menjadi 0,51** menunjukkan bahwa kategori industri saja tidak cukup membedakan tingkat gaji, sedangkan klaster berbasis teks menangkap fungsi kerja yang memengaruhi kompensasi. Visualisasi sebaran gaji antarklaster dan proyeksi dua dimensi t-SNE dari ruang 100 komponen SVD dihasilkan oleh `notebooks/05_rq3_klaster_profesi.ipynb` dan `scripts/rq3_clusters.py` ke direktori `results/rq3/`.

## 5.5 Pembahasan, Keterbatasan, dan Jawaban RQ3

Temuan ini sejalan dengan Dixon *et al.* bahwa struktur okupasi dapat direkonstruksi langsung dari teks lowongan tanpa label gaji maupun industri. Lonjakan $R^2$ dari 0,28 ke 0,51 menjelaskan mengapa fitur teks pada RQ1 unggul atas fitur tabular, melengkapi premi keterampilan di RQ2, dan mendukung penentuan profesi berbasis suara mayoritas dari 200 tetangga terdekat di ruang SVD pada aplikasi **Gaji Wajar** (Bab 7).

**Keterbatasan:** (1) skor *silhouette* rendah (0,0762) akibat tumpang tindih batas profesi dan ruang 100 dimensi SVD; (2) Klaster 15 dan 16 lebih heterogen/berbasis gaya iklan; (3) sifat deskriptif-asosiatif pada data lowongan bergaji AS Maret–April 2024; dan (4) variasi kalimat templat ringan berpotensi masih lolos setelah penyaringan `BOILER_MIN = 5`.

**Jawaban RQ3:** Pengelompokan tanpa pengawasan terhadap 34.013 teks lowongan menghasilkan **17 klaster profesi dengan distribusi gaji berbeda signifikan** (Kruskal–Wallis $p < 0,001$), dengan **median gaji $42.640 hingga $137.500**, **ukuran efek $\varepsilon^2 = 0,40$**, serta **kenaikan $R^2$ regresi dari 0,28 menjadi 0,51** saat indikator klaster ditambahkan ke variabel kontrol tabular.

## 5.6 Reproduksibilitas

| Berkas | Kegunaan |
|---|---|
| `notebooks/05_rq3_klaster_profesi.ipynb` | Eksplorasi bertahap pembersihan EEO/*boilerplate*, TF-IDF, SVD, seleksi $k$, uji gaji, dan visualisasi |
| `scripts/rq3_clusters.py` | Skrip utama pembentukan 17 klaster dan penyimpanan artefak ke `results/rq3/` |
| `src/salary_common.py` | Fungsi `_sentences`, `cluster_texts`, `build_text`, dan konstanta `BOILER_MIN` |
| `config/cluster_labels.csv` | Pemetaan ID klaster (0–16) ke label rumpun profesi |
````