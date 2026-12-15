# BAB 5 — METODOLOGI DAN HASIL RQ3: KLASTER PROFESI DAN PERBEDAAN GAJI

Pertanyaan penelitian ketiga (**RQ3**) mengkaji apakah kelompok profesi yang dibentuk secara otomatis **hanya berdasarkan kemiripan teks iklan lowongan**—tanpa melibatkan informasi gaji maupun label industri—memiliki distribusi gaji yang berbeda secara signifikan, serta seberapa besar kontribusi pengelompokan tersebut dalam menjelaskan variasi kompensasi di pasar tenaga kerja.

Analisis RQ3 melengkapi RQ1 (prediksi gaji) dan RQ2 (ekstraksi premi keterampilan) dengan memetakan struktur okupasi laten dari teks tidak terstruktur. Di pasar kerja nyata, label industri perusahaan yang tersedia pada platform lowongan sering kali terlalu kasar: sebuah perusahaan rumah sakit, bank, maupun ritel sama-sama merekrut staf gudang, tenaga administrasi, akuntan, hingga insinyur perangkat lunak dengan standar kompensasi yang terpaut jauh. Pengelompokan berbasis isi pekerjaan (*unsupervised clustering*) memungkinkan pemisahan fungsi kerja tersebut secara objektif dan berbasis data.

---

## 5.1 Data dan Strategi Pembersihan Teks Khusus Clustering

### 5.1.1 Cakupan Dataset dan Pencegahan Kebocoran Informasi (*Anti-Circularity*)

Analisis RQ3 menggunakan keseluruhan **34.013 lowongan** pada dataset bersih `clean.parquet` (Bab 2.2). Berbeda dengan pemodelan prediktif pada RQ1, *clustering* termasuk dalam paradigma *unsupervised learning* yang bertujuan mengekstraksi struktur laten dari seluruh korpus sehingga tidak memerlukan pemisahan *train-test*.

Untuk menjamin validitas ilmiah dan mencegah penalaran melingkar (*circularity* / *data leakage*), variabel target gaji (`normalized_salary`) serta seluruh atribut terstruktur bawaan LinkedIn (industri, tingkat senioritas, lokasi, ukuran perusahaan, dan skema pembayaran) **dikeluarkan sepenuhnya** selama tahap prapemrosesan teks, ekstraksi fitur, dan pengelompokan. Variabel-variabel tersebut baru digabungkan kembali pada tahap evaluasi (Subbab 5.4) untuk menguji apakah klaster yang murni lahir dari teks benar-benar membedakan tingkat kompensasi.

### 5.1.2 Pembersihan Kalimat EEO dan Templat (*Boilerplate*)

Iklan lowongan kerja di LinkedIn memiliki karakteristik kebisingan (*noise*) yang khas: banyak perusahaan dan agensi rekrutmen menyalin-tempel paragraf profil perusahaan, prosedur pelamaran standar, serta pernyataan kesetaraan kesempatan kerja (*Equal Employment Opportunity* / EEO) ke ratusan iklan yang berbeda profesi. Apabila teks templat ini tidak disingkirkan, algoritma *clustering* akan mengelompokkan lowongan berdasarkan kemiripan perusahaan atau agensi perekrut, bukan berdasarkan kesamaan peran pekerjaan.

Pembersihan teks diimplementasikan melalui fungsi `_sentences` dan `cluster_texts` pada `src/salary_common.py` dalam tiga tahap berurutan:

1. **Segmentasi kalimat dan penyaringan pernyataan EEO.** Setiap deskripsi dipecah menjadi unit kalimat berdasarkan tanda baca akhir kalimat, baris baru, daftar poin (*bullet*), dan spasi beruntun, lalu dinormalisasi ke huruf kecil (*lowercasing*). Kalimat sangat pendek ($\le 25$ karakter) dibuang karena minim informasi semantik. Selanjutnya, kalimat yang mengandung $\ge 2$ kata kunci EEO (seperti *race*, *religion*, *gender*, *veteran*, *disability*, *equal opportunity*) dihapus. Ambang minimal dua kata kunci dipilih secara konservatif agar kalimat uraian tugas yang secara kebetulan memuat satu istilah umum tidak ikut terhapus.
2. **Penghapusan kalimat templat (*boilerplate removal*).** Seluruh kalimat yang muncul secara identik pada $\ge 5$ iklan berbeda (`BOILER_MIN = 5`) diklasifikasikan sebagai teks templat dan dihapus dari korpus. Tahap ini menyaring **16.947 kalimat templat unik**. Pada evaluasi sampel 2.000 iklan, median panjang teks menyusut dari **516 kata menjadi 375 kata**, dan **40% iklan** mengalami pengurangan panjang lebih dari 20%.
3. **Pembobotan judul dan penyamaran nominal gaji (*masking*).** Teks final tiap dokumen dibentuk dengan menggabungkan **judul lowongan yang diulang sebanyak tiga kali** bersama deskripsi yang telah bersih, lalu dilewatkan ke fungsi `build_text` untuk mengganti angka nominal gaji dengan token `salmask`. Pengulangan judul memberikan bobot lebih tinggi pada nama jabatan sebagai sinyal profesi yang paling padat informasi, sementara *masking* memastikan tidak ada kebocoran angka gaji secara implisit di dalam teks.

---

## 5.2 Representasi Fitur, Reduksi Dimensi, dan Algoritma Clustering

Pipeline representasi teks dan pengelompokan dijalankan melalui `scripts/rq3_clusters.py`. Ringkasan arsitektur dan hiperparameter setiap tahap disajikan pada Tabel 5.1.

**Tabel 5.1** Tahapan representasi fitur dan konfigurasi *clustering* RQ3

| Tahap | Metode | Parameter Utama | Keluaran & Tujuan |
|---|---|---|---|
| Ekstraksi fitur teks | `TfidfVectorizer` | `max_features=10000`, `ngram_range=(1, 2)`, `min_df=5`, **`max_df=0.3`**, `sublinear_tf=True`, tanpa *stop words* & `salmask` | Matriks jarang (*sparse*) berukuran $34.013 \times 10.000$ (kepadatan 1,86%); membuang istilah umum yang muncul di $>30\%$ iklan |
| Reduksi dimensi | `TruncatedSVD` | `n_components=100`, `random_state=42` | Matriks padat $34.013 \times 100$ (*Latent Semantic Analysis*) yang menangkap 16,3% variasi TF-IDF dan meredam sinonim |
| Normalisasi vektor | `Normalizer` | Norma $L_2$ ($\|\mathbf{x}\|_2 = 1$) | Menyamakan urutan jarak Euclidean dengan jarak kosinus agar kemiripan bergantung pada arah topik, bukan panjang dokumen |
| Pengelompokan | `KMeans` | Grid $k \in \{8, 9, \dots, 20\}$, `n_init=5`, `random_state=42` | Partisi seluruh lowongan ke dalam $k$ klaster profesi (aproksimasi *Spherical K-Means*) |

### 5.2.1 Justifikasi Desain Pipeline

Tiga keputusan teknis pada Tabel 5.1 berperan krusial terhadap kualitas klaster:

- **Batas atas frekuensi dokumen (`max_df=0.3`).** Berbeda dengan RQ1 yang masih mempertahankan kata-kata berfrekuensi tinggi, RQ3 memangkas istilah yang muncul di lebih dari 30% iklan (misalnya kata *experience*, *team*, atau *skills*) karena kata yang terlalu merata justru memperkecil jarak antarprofesi yang berbeda.
- **Latent Semantic Analysis (`TruncatedSVD`).** Pada ruang TF-IDF mentah, dua lowongan yang membahas profesi identik tetapi memakai singkatan berbeda (misalnya *RN* dan *registered nurse*, atau *SWE* dan *software engineer*) dapat terlihat ortogonal. Proyeksi ke 100 komponen SVD memetakan kata-kata yang sering muncul dalam konteks serupa ke sumbu laten yang sama, sekaligus mempercepat konvergensi KMeans.
- **Normalisasi $L_2$ sebelum KMeans.** Untuk dua vektor dokumen $\mathbf{u}$ dan $\mathbf{v}$ yang telah dinormalisasi sehingga $\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$, berlaku hubungan:
  $$\|\mathbf{u} - \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2 - 2\mathbf{u}^\top\mathbf{v} = 2\left(1 - \cos(\mathbf{u}, \mathbf{v})\right)$$
  Dengan demikian, meminimalkan jarak kuadrat Euclidean pada KMeans setelah normalisasi $L_2$ ekuivalen secara matematis dengan meminimalkan jarak kosinus (*Spherical K-Means*).

### 5.2.2 Seleksi Jumlah Klaster ($k$) dan Evaluasi *Silhouette*

Karena KMeans memerlukan penentuan jumlah klaster $k$ di awal, dilakukan pencarian grid untuk $k = 8$ hingga $k = 20$. Kualitas pemisahan dievaluasi menggunakan koefisien *silhouette* pada sampel acak 5.000 dokumen (`random_state=42`), di mana skor untuk setiap dokumen $i$ didefinisikan sebagai:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}$$

dengan $a(i)$ adalah rata-rata jarak dokumen $i$ ke anggota lain dalam klasternya dan $b(i)$ adalah rata-rata jarak ke klaster terdekat berikutnya. Untuk menjaga keseimbangan antara kualitas pemisahan dan parsimoni (kemudahan interpretasi), ditetapkan aturan seleksi: memilih **$k$ terkecil** yang skor *silhouette*-nya berada dalam batas toleransi `TOL = 0,003` di bawah skor maksimum.

**Tabel 5.2** Evaluasi skor *silhouette* dan *inertia* KMeans untuk $k = 8$ sampai $k = 20$

| $k$ | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | **17** | 18 | 19 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Silhouette** | 0,0585 | 0,0589 | 0,0645 | 0,0658 | 0,0668 | 0,0692 | 0,0698 | 0,0685 | 0,0740 | **0,0762** | 0,0740 | 0,0758 | 0,0781 |
| **Inertia** | 22.211 | 21.841 | 21.522 | 21.239 | 20.994 | 20.721 | 20.520 | 20.301 | 20.058 | **19.870** | 19.666 | 19.495 | 19.375 |

Skor *silhouette* tertinggi dicapai pada $k = 20$ sebesar **0,0781**, sehingga ambang toleransinya adalah $0,0781 - 0,003 = 0,0751$. Tiga kandidat memenuhi ambang tersebut: $k = 17$ (0,0762), $k = 19$ (0,0758), dan $k = 20$ (0,0781). Berdasarkan aturan parsimoni, ditetapkan **$k = 17$**. Sementara itu, *inertia* menurun secara monoton dari 22.211 menjadi 19.375 tanpa patahan siku (*elbow*) yang tajam, yang wajar pada korpus teks heterogen.

Secara geometris, nilai *silhouette* sebesar **0,0762** tergolong kecil apabila dibandingkan dengan data numerik berdimensi rendah. Namun, pada klasterisasi teks di ruang berdimensi tinggi (100 komponen SVD), nilai di bawah 0,10 merupakan perilaku yang lazim karena dua faktor: (1) fenomena konsentrasi jarak (*curse of dimensionality*) membuat rasio jarak antar-titik cenderung menyempit, dan (2) batas antarprofesi di dunia kerja bersifat kontinu serta saling beririsan (misalnya posisi *financial analyst* yang berbagi kosakata dengan akuntansi sekaligus analitik bisnis). Oleh sebab itu, validitas ke-17 klaster tidak dinilai dari *silhouette* semata, melainkan dikonfirmasi melalui koherensi semantik (Subbab 5.3) dan validitas eksternal terhadap gaji (Subbab 5.4).

---

## 5.3 Profil dan Audit Penamaan 17 Klaster Profesi

Penamaan ke-17 klaster dilakukan secara transparan dengan pendekatan *human-in-the-loop*. Untuk setiap klaster, peneliti menginspeksi: (1) 12 kata/frasa khas dengan selisih bobot TF-IDF rata-rata tertinggi dibandingkan rata-rata korpus global, (2) lima judul lowongan yang paling sering muncul, dan (3) distribusi industri dominan. Hasil pemetaan disimpan pada `config/cluster_labels.csv` dan dirangkum pada Tabel 5.3.

**Tabel 5.3** Profil lengkap ke-17 klaster profesi hasil pengelompokan teks ($N = 34.013$)

| ID | Nama Klaster | $n$ | Proporsi | Kata Khas Utama (TF-IDF) | Judul Lowongan Tersering |
|---:|---|---:|---:|---|---|
| 0 | Pendidikan & guru | 880 | 2,6% | *students, teacher, school, teaching, education, children* | *special education teacher, speech language pathologist, school psychologist* |
| 1 | Administrasi & asisten eksekutif | 869 | 2,6% | *assistant, administrative, executive assistant, office, clerical* | *administrative assistant, executive assistant, office manager* |
| 2 | Bisnis, analitik & produk | 3.811 | 11,2% | *teams, strategic, strategy, product, stakeholders, analyst* | *data analyst, business analyst, product manager, program manager* |
| 3 | Ritel, toko & perhotelan | 1.841 | 5,4% | *store, guest, retail, food, merchandise, hotel, restaurant* | *general manager, store manager, assistant store manager, sales associate* |
| 4 | Software & IT/cloud | 2.829 | 8,3% | *engineer, software, developer, cloud, security, technologies* | *software engineer, senior software engineer, full stack engineer, data engineer* |
| 5 | Sales & business development | 2.477 | 7,3% | *sales, account, sales representative, territory, selling* | *account executive, account manager, sales representative* |
| 6 | Teknik (elektro, mesin, manufaktur) | 1.548 | 4,6% | *engineer, engineering, design, electrical, manufacturing, mechanical* | *electrical engineer, manufacturing engineer, quality engineer, mechanical engineer* |
| 7 | Gudang & produksi | 2.097 | 6,2% | *shift, warehouse, safety, operator, production, forklift* | *warehouse associate, material handler, production supervisor, forklift operator* |
| 8 | Kesehatan klinis & terapi | 2.493 | 7,3% | *patient, care, clinical, health, medical, treatment, therapy* | *physical therapist, medical assistant, nurse practitioner, phlebotomist* |
| 9 | Hukum | 758 | 2,2% | *attorney, litigation, law, legal, firm, paralegal, counsel* | *associate attorney, paralegal, attorney, litigation paralegal* |
| 10 | Akuntansi & keuangan | 1.970 | 5,8% | *accounting, accountant, financial, tax, finance, controller* | *senior accountant, staff accountant, controller, accountant* |
| 11 | Pemasaran & kreatif | 1.498 | 4,4% | *marketing, media, content, digital, creative, campaigns, brand* | *marketing manager, graphic designer, marketing coordinator* |
| 12 | Perawat (RN) | 1.121 | 3,3% | *nurse, rn, registered nurse, nursing, surg, med surg* | *registered nurse, travel rn - med surg, travel rn - telemetry* |
| 13 | Konstruksi & manajemen proyek | 1.314 | 3,9% | *project, construction, project manager, estimator* | *project manager, construction project manager, construction superintendent* |
| 14 | Teknisi & pemeliharaan | 1.495 | 4,4% | *technician, maintenance, equipment, repair, electrical, mechanical* | *maintenance technician, service technician, field service technician* |
| 15 | Pekerjaan per jam level awal | 2.275 | 6,7% | *associate, hour, merchandiser, retail, starting, job id* | *package handler - part time, customer service representative, assistant manager* |
| 16 | SDM, kepatuhan & administrasi umum | 4.737 | 13,9% | *specialist, compliance, policies, human resources, regulations* | *human resources generalist, human resources manager, customer service representative* |

### Audit Kualitas dan Kelayakan Nama Klaster

Peninjauan kritis terhadap seluruh label pada `config/cluster_labels.csv` menunjukkan bahwa **15 dari 17 klaster** memiliki koherensi domain yang sangat kuat dan tidak memerlukan perubahan nama. Algoritma bahkan mampu menangkap pemisahan spesialisasi yang halus di dalam sektor yang sama:

- Di sektor kesehatan, KMeans memisahkan **Perawat (RN)** (Klaster 12, didominasi *registered nurse* dan *travel RN*) dari **Kesehatan klinis & terapi** (Klaster 8, mencakup *physical therapist*, *medical assistant*, dan *phlebotomist*).
- Di sektor rekayasa, KMeans memisahkan **Software & IT/cloud** (Klaster 4) dari **Teknik elektro, mesin, dan manufaktur** (Klaster 6), serta membedakannya lagi dari **Teknisi & pemeliharaan** (Klaster 14) yang berfokus pada perawatan lapangan dan perbaikan peralatan.

Sementara itu, **dua klaster** memiliki heterogenitas lebih tinggi dan memerlukan catatan interpretasi khusus dalam laporan:

1. **Klaster 15 (*Pekerjaan per jam level awal*, $n = 2.275$).** Kata khas utamanya (*hour*, *starting*, *job id*, *associate*) mencerminkan format iklan rekrutmen massal berupah per jam yang singkat, sehingga menghimpun peran lintas-sektor seperti *package handler*, *customer service representative*, hingga *assistant manager*. Label ini **layak dipertahankan** karena secara akurat menggambarkan segmen kontrak kerja yang disatukan oleh gaya penulisan iklan, bukan satu profesi tunggal.
2. **Klaster 16 (*SDM, kepatuhan & administrasi umum*, $n = 4.737$).** Merupakan klaster terbesar (13,9% dari korpus) yang berperan sebagai klaster penampung (*catch-all cluster*) bagi fungsi pendukung kantor (*back-office*) seperti *HR generalist*, *compliance specialist*, dan layanan pelanggan. Label ini **tetap memadai** selama pembacanya menyadari bahwa variasi peran di dalamnya lebih luas dibandingkan klaster terspesialisasi seperti *Hukum* atau *Perawat (RN)*.

---

## 5.4 Distribusi Gaji Antar-Klaster dan Uji Statistik

### 5.4.1 Pemetaan Distribusi Gaji Tahunan

Setelah keanggotaan klaster ditetapkan, distribusi gaji tahunan (`normalized_salary`) dihitung untuk setiap klaster (Tabel 5.4). Selain median dan rata-rata, ditampilkan pula kuartil bawah (Q25), kuartil atas (Q75), persentase lowongan berupah per jam (`pct_hourly`), dan proporsi posisi level *Mid-Senior* ke atas (`pct_mid_senior_ke_atas`).

**Tabel 5.4** Distribusi gaji tahunan (USD) dan karakteristik kontrak kerja per klaster (diurutkan dari median terendah ke tertinggi)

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

Berdasarkan Tabel 5.4, ke-17 klaster membentuk stratifikasi kompensasi yang sangat jelas dengan rentang median lebih dari tiga kali lipat (**rasio $3,22\times$**), dari **$42.640** (*Ritel, toko & perhotelan*) hingga **$137.500** (*Bisnis, analitik & produk*). Pola struktural penting yang teramati meliputi:

1. **Lapisan operasional per jam ($42.640–$61.360).** Tiga klaster terbawah (*Ritel*, *Gudang & produksi*, dan *Pekerjaan per jam level awal*) serta *Teknisi & pemeliharaan* memiliki proporsi skema upah per jam sangat tinggi (72,7%–83,7%) dan dominasi level pemula. Rentang antarkuartilnya (IQR) relatif sempit, misalnya hanya $17.680 pada *Gudang & produksi*, menandakan struktur upah yang terstandarisasi.
2. **Lapisan menengah dan fungsi bisnis ($71.890–$97.500).** Mencakup *Kesehatan klinis & terapi*, *SDM & administrasi umum*, *Sales*, *Pemasaran*, *Akuntansi*, hingga *Perawat (RN)*. Dua anomali menarik muncul di sini: pertama, *Kesehatan klinis & terapi* memiliki selisih *mean* terhadap *median* yang lebar ($94.464 vs $71.890, IQR $72.385) karena menggabungkan *medical assistant* berupah rendah dengan *nurse practitioner* dan terapis berlisensi tinggi; kedua, **Perawat (RN)** tetap mencatat median tinggi ($97.500) meski 72,4% dibayar per jam, mencerminkan tingginya tarif per jam tenaga keperawatan tersertifikasi (termasuk *travel RN*).
3. **Lapisan teknis, legal, dan strategis ($107.500–$137.500).** Lima klaster teratas (*Teknik*, *Konstruksi & manajemen proyek*, *Hukum*, *Software & IT/cloud*, serta *Bisnis, analitik & produk*) didominasi posisi *Mid-Senior* ke atas (47,5%–62,6%, kecuali *Hukum* di 35,2% yang tetap bergaji tinggi bahkan pada level *associate attorney*). Klaster *Hukum* mencatat penyebaran kuartil terlebar (IQR $92.500) akibat kesenjangan besar antara *paralegal* dan pengacara litigasi senior.

![Gambar 5.1](../../results/rq3/fig_gaji_klaster.png)

**Gambar 5.1** Perbandingan sebaran gaji tahunan (median dan rentang antarkuartil Q25–Q75) pada ke-17 klaster profesi hasil *clustering* teks.

### 5.4.2 Uji Kruskal–Wallis dan Tambahan Daya Penjelas Regresi ($R^2$)

Karena distribusi gaji bersifat miring ke kanan (*right-skewed*) dan melanggar asumsi normalitas ANOVA parametrik, pengujian perbedaan distribusi antarklaster dilakukan menggunakan uji non-parametrik **Kruskal–Wallis** dengan ukuran efek **epsilon-kuadrat**:

$$\varepsilon^2 = \frac{H - k + 1}{N - k}$$

dengan $H$ adalah statistik Kruskal–Wallis, $k = 17$ jumlah klaster, dan $N = 34.013$ total observasi. Selanjutnya, untuk memastikan bahwa perbedaan gaji antarklaster bukan sekadar cerminan dari perbedaan lokasi, senioritas, atau industri, dibandingkan dua model regresi *Ordinary Least Squares* (OLS):

- **Model Dasar (Kontrol Tabular Saja):**
  $$\log(\text{normalized\_salary}_i) = \beta_0 + \mathbf{X}_{i,\text{tabular}}\boldsymbol{\gamma} + u_i$$
  di mana $\mathbf{X}_{i,\text{tabular}}$ memuat variabel kontrol senioritas, lokasi, kategori industri, tipe pekerjaan, satuan pembayaran gaji, dan ukuran perusahaan.
- **Model Lengkap (Kontrol Tabular + 17 Klaster):**
  $$\log(\text{normalized\_salary}_i) = \beta_0 + \mathbf{X}_{i,\text{tabular}}\boldsymbol{\gamma} + \sum_{c=1}^{16} \delta_c \, \mathbb{I}(\text{klaster}_i = c) + u_i$$

**Tabel 5.5** Ringkasan uji signifikansi non-parametrik dan perbandingan daya penjelas regresi OLS

| Pengujian / Metrik | Hasil | Interpretasi |
|---|---|---|
| Uji Kruskal–Wallis ($df = 16$) | Signifikan ($p < 0,001$) | Menolak $H_0$; distribusi gaji ke-17 klaster berbeda secara statistik |
| Ukuran efek ($\varepsilon^2$) | **0,40** | Efek **sangat besar** (ambang efek besar $\ge 0,14$); ~40% variasi peringkat gaji berkaitan dengan klaster profesi |
| $R^2$ regresi OLS (kontrol tabular saja) | **0,28** | Variasi $\log(\text{gaji})$ yang dijelaskan atribut terstruktur bawaan LinkedIn |
| $R^2$ regresi OLS (kontrol tabular + 17 klaster) | **0,51** | Penambahan indikator klaster meningkatkan daya penjelas sebesar **$\Delta R^2 = +0,23$** (+23 poin persentase) |

Hasil pada Tabel 5.5 memberikan bukti kuantitatif yang kuat: kendati variabel industri, senioritas, dan lokasi sudah dikontrol, penambahan keanggotaan 17 klaster berbasis teks hampir menggandakan koefisien determinasi model dari **0,28 menjadi 0,51**. Hal ini mengonfirmasi bahwa teks deskripsi pekerjaan menyimpan informasi kompensasi yang tidak tertangkap oleh metadata terstruktur.

### 5.4.3 Proyeksi Visualisasi 2D (t-SNE)

Untuk memetakan kedekatan semantik antar-17 klaster secara visual, representasi 100 komponen SVD diproyeksikan ke bidang dua dimensi menggunakan algoritma **t-SNE** (*t-Distributed Stochastic Neighbor Embedding*).

![Gambar 5.2](../../results/rq3/fig_tsne_klaster.png)

**Gambar 5.2** Proyeksi dua dimensi (t-SNE) dari ruang laten 100 komponen SVD yang diwarnai menurut ke-17 klaster profesi.

Peta t-SNE memperlihatkan bahwa klaster dengan kosakata teknis dan regulasi yang sangat spesifik—seperti *Hukum*, *Perawat (RN)*, *Pendidikan & guru*, dan *Gudang & produksi*—membentuk pulau-pulau yang relatif kompak dan terpisah. Sebaliknya, klaster fungsi bisnis lintas-divisi (*Bisnis, analitik & produk*, *Pemasaran*, *Sales*, dan *SDM & administrasi umum*) terletak saling berdekatan di area tengah karena berbagi kosakata korporasi umum. Perlu dicatat bahwa t-SNE bersifat non-linear dan mengutamakan pelestarian ketetanggaan lokal, sehingga jarak absolut antarklaster yang berjauhan pada Gambar 5.2 ditafsirkan secara kualitatif, bukan sebagai jarak metrik eksak.

---

## 5.5 Pembahasan dan Integrasi Lintas-Bab

Temuan RQ3 mengonfirmasi penelitian Dixon *et al.* bahwa struktur okupasi dan segmentasi pasar tenaga kerja dapat direkonstruksi langsung dari teks iklan lowongan tanpa pengawasan. Selain menjawab RQ3 secara mandiri, hasil ini menghubungkan keseluruhan narasi penelitian:

- **Penjelasan atas keunggulan model teks pada RQ1 (Bab 3.4).** Lonjakan $R^2$ dari 0,28 menjadi 0,51 setelah memasukkan klaster profesi menjelaskan secara mekanistik mengapa model berbasis teks TF-IDF pada RQ1 jauh lebih akurat dibandingkan model tabular. Kategori industri perusahaan gagal membedakan profesi internal di dalam satu organisasi, sedangkan teks lowongan menangkap fungsi pekerjaan secara langsung.
- **Keselarasan dengan premi keterampilan pada RQ2 (Bab 4).** Klaster dengan median gaji tertinggi (*Bisnis, analitik & produk*, *Software & IT/cloud*, *Hukum*, dan *Teknik*) berkorespondensi langsung dengan rumpun keterampilan analitis, rekayasa perangkat lunak, dan kepakaran tersertifikasi yang menghasilkan premi gaji positif terbesar pada analisis ekstraksi keterampilan.
- **Pemanfaatan praktis pada aplikasi Gaji Wajar (Bab 7).** Representasi 100 komponen SVD dan label klaster digunakan untuk mengklasifikasikan profesi pengguna secara otomatis. Alih-alih menetapkan klaster secara kaku dari satu titik pusat (*centroid*) terdekat—yang rentan keliru pada input deskripsi singkat—aplikasi menentukan kategori profesi berdasarkan suara mayoritas (*majority vote*) dari 200 lowongan terdekat di ruang SVD.

---

## 5.6 Keterbatasan Analisis dan Arah Pengembangan

Beberapa keterbatasan metodologis yang perlu dicatat dalam menafsirkan hasil RQ3 adalah:

1. **Tumpang tindih batas klaster (*hard clustering*).** Skor *silhouette* sebesar 0,0762 mencerminkan bahwa KMeans memaksa setiap lowongan masuk ke tepat satu klaster, padahal banyak jabatan modern bersifat hibrida (misalnya *legal operations* atau *healthcare data analyst*). Pengembangan lanjutan dapat mengeksplorasi *soft clustering* (seperti *Gaussian Mixture Models* atau *Latent Dirichlet Allocation*).
2. **Keberadaan klaster penampung berbasis gaya penulisan.** Klaster 15 terbentuk karena kemiripan struktur iklan operasional per jam, sementara Klaster 16 menampung peran dukungan kantor yang heterogen. Penggunaan representasi *dense embeddings* berbasis Transformer (seperti *Sentence-BERT* atau *BERTopic*) berpotensi menangkap makna kontekstual yang lebih dalam dan mengurangi pengaruh gaya bahasa templat.
3. **Keterbatasan generalisasi geografis dan sifat asosiatif.** Rentang median gaji ($42.640 hingga $137.500) bersifat deskriptif-asosiatif untuk pasar kerja Amerika Serikat pada periode Maret–April 2024 dan tidak dapat digeneralisasikan secara langsung ke pasar kerja negara lain tanpa kalibrasi ulang.
4. **Sensitivitas ambang pembersihan templat.** Penghapusan kalimat identik dengan `BOILER_MIN = 5` efektif memangkas templat perusahaan besar, tetapi variasi kalimat templat dengan perbedaan kecil (misalnya nama cabang atau kota yang berbeda) masih dapat lolos dan memengaruhi kemiripan dokumen.

---

## 5.7 Jawaban RQ3

Pengelompokan tanpa pengawasan berbasis TF-IDF, TruncatedSVD, dan KMeans terhadap 34.013 teks lowongan yang telah dibersihkan dari pernyataan EEO dan templat menghasilkan **17 klaster profesi dengan distribusi gaji yang berbeda secara sangat signifikan** (uji Kruskal–Wallis, $df = 16$, $p < 0,001$). Besaran perbedaan tersebut tergolong sangat besar, ditunjukkan oleh:

- **Rentang median gaji tahunan lebih dari tiga kali lipat**, dari **$42.640** (*Ritel, toko & perhotelan*) hingga **$137.500** (*Bisnis, analitik & produk*);
- **Ukuran efek non-parametrik $\varepsilon^2 = 0,40$**, yang berarti sekitar 40% variasi peringkat gaji berkaitan dengan keanggotaan klaster profesi; serta
- **Peningkatan daya penjelas regresi OLS ($R^2$) dari 0,28 menjadi 0,51** ($\Delta R^2 = +0,23$) saat indikator klaster ditambahkan di atas seluruh variabel kontrol tabular.

---

## 5.8 Reproduksibilitas dan Berkas Pendukung

Seluruh eksperimen, tabel, dan grafik pada Bab 5 dapat direproduksi melalui berkas proyek berikut:

| Berkas | Kegunaan |
|---|---|
| [`notebooks/05_rq3_klaster_profesi.ipynb`](../../notebooks/05_rq3_klaster_profesi.ipynb) | Eksplorasi bertahap pembersihan EEO/*boilerplate*, TF-IDF, SVD, seleksi $k$, uji statistik gaji, dan visualisasi |
| [`scripts/rq3_clusters.py`](../../scripts/rq3_clusters.py) | Skrip produksi pembentukan 17 klaster dan penyimpanan seluruh artefak keluaran |
| [`src/salary_common.py`](../../src/salary_common.py) | Fungsi pembersihan teks (`_sentences`, `cluster_texts`, `build_text`) dan konstanta `BOILER_MIN` |
| [`config/cluster_labels.csv`](../../config/cluster_labels.csv) | Pemetaan ID klaster (0–16) ke label rumpun profesi final |
| [`results/rq3/fig_gaji_klaster.png`](../../results/rq3/fig_gaji_klaster.png) | Grafik sebaran gaji tahunan (median & IQR) antar-klaster |
| [`results/rq3/fig_tsne_klaster.png`](../../results/rq3/fig_tsne_klaster.png) | Visualisasi proyeksi 2D t-SNE dari ruang 100 komponen SVD |
