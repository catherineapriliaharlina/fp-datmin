# BAB 5 — METODOLOGI DAN HASIL RQ3: KLASTER PROFESI DAN PERBEDAAN GAJI

RQ3 menanyakan apakah kelompok profesi yang terbentuk secara otomatis **hanya dari kemiripan teks lowongan** (tanpa melihat informasi gaji) memiliki distribusi gaji yang berbeda, serta seberapa besar perbedaan tersebut. Analisis ini melengkapi RQ1 dan RQ2 dengan memetakan struktur pasar kerja berdasarkan isi pekerjaan, bukan sekadar label industri atau keterampilan individual.

## 5.1 Data dan Pembersihan Teks Khusus Clustering

Analisis RQ3 menggunakan seluruh **34.013 lowongan** pada dataset bersih `clean.parquet` (Bab 2.2). Karena *clustering* merupakan pendekatan *unsupervised learning* yang tidak melatih model prediksi, seluruh dataset digunakan tanpa pemisahan *train-test*. Informasi gaji (`normalized_salary`) tidak dilibatkan sama sekali selama proses pembentukan klaster; gaji baru dievaluasi setelah klaster terbentuk untuk menghindari penalaran melingkar (*circularity*).

Deskripsi lowongan umumnya mengandung kalimat standar yang berulang di ratusan iklan, seperti templat agensi rekrutmen, profil umum perusahaan, dan pernyataan kesetaraan kesempatan kerja atau *Equal Employment Opportunity* (EEO). Jika tidak dibersihkan, algoritma pengelompokan akan menyatukan lowongan berdasarkan kemiripan templat perusahaan, bukan kesamaan fungsi pekerjaan.

Pembersihan teks dijalankan melalui fungsi `cluster_texts` dan `_sentences` pada `src/salary_common.py` dengan tahapan berikut:

1. **Pemecahan kalimat dan penyaringan EEO.** Deskripsi dipecah berdasarkan tanda baca akhir kalimat, baris baru, poin (*bullet*), atau spasi panjang, lalu diubah menjadi huruf kecil. Kalimat pendek ($\le 25$ karakter) dan kalimat yang memuat $\ge 2$ kata kunci EEO (seperti *race*, *religion*, *gender*, *veteran*, *disability*) dibuang. Ambang minimal dua kata kunci diterapkan agar kalimat uraian tugas yang kebetulan menyebut satu kata umum tidak ikut terhapus.
2. **Penghapusan kalimat templat (*boilerplate*).** Kalimat yang muncul identik pada $\ge 5$ lowongan (`BOILER_MIN = 5`) dianggap sebagai templat dan dibuang. Tahap ini menyaring 16.947 kalimat templat unik. Pada sampel 2.000 iklan, median panjang teks menyusut dari 516 kata menjadi 375 kata, dan 40% iklan kehilangan lebih dari 20% katanya.
3. **Pembobotan judul dan *masking*.** Teks akhir dibentuk dengan menggabungkan **judul lowongan yang diulang sebanyak tiga kali** bersama deskripsi yang telah dibersihkan, lalu diproses dengan `build_text` untuk menyamarkan angka gaji menjadi token `salmask`. Pengulangan judul memberikan bobot lebih besar pada nama posisi sebagai indikator profesi yang paling padat.

## 5.2 Representasi Fitur dan Algoritma Clustering

Teks yang telah bersih diubah menjadi representasi numerik dan dikelompokkan melalui alur pada `scripts/rq3_clusters.py` (Tabel 5.1).

**Tabel 5.1** Tahapan representasi teks dan parameter *clustering* RQ3

| Tahap | Metode | Parameter utama | Tujuan |
|---|---|---|---|
| Ekstraksi fitur teks | `TfidfVectorizer` | `max_features=10000`, `ngram_range=(1, 2)`, `min_df=5`, **`max_df=0.3`**, `sublinear_tf=True`, tanpa *stop words* & `salmask` | Mengubah teks menjadi matriks $34.013 \times 10.000$ (kepadatan 1,86%) dan membuang kata umum yang muncul di $>30\%$ iklan |
| Reduksi dimensi | `TruncatedSVD` | `n_components=100`, `random_state=42` | Meringkas 10.000 kolom menjadi 100 komponen tema (*Latent Semantic Analysis*), menangkap 16,3% variasi TF-IDF |
| Normalisasi vektor | `Normalizer` | Norma L2 (panjang vektor = 1) | Membuat jarak Euclidean setara dengan jarak kosinus sehingga bergantung pada arah tema, bukan panjang teks |
| Pengelompokan | `KMeans` | Grid $k \in \{8, 9, \dots, 20\}$, `n_init=5`, `random_state=42` | Mengelompokkan lowongan ke dalam $k$ klaster profesi |

Berbeda dengan RQ1, ekstraksi TF-IDF pada RQ3 menetapkan batas atas `max_df=0.3` agar istilah umum yang muncul di hampir semua iklan tidak mengaburkan batas antarprofesi. Reduksi dimensi menggunakan 100 komponen SVD juga membantu mendekatkan iklan yang menggunakan variasi istilah atau singkatan berbeda untuk peran yang sama (misalnya *RN* dan *registered nurse*) sekaligus mempercepat komputasi KMeans.

### Pemilihan Jumlah Klaster ($k$)

Karena KMeans memerlukan jumlah klaster yang ditentukan di awal, algoritma dijalankan untuk $k = 8$ hingga $k = 20$. Kualitas pemisahan dievaluasi menggunakan skor *silhouette* pada sampel acak 5.000 lowongan (`random_state=42`). Untuk menjaga keseimbangan antara kualitas pemisahan dan kemudahan interpretasi, dipilih nilai **$k$ terkecil** yang skor *silhouette*-nya berada dalam toleransi `TOL = 0,003` di bawah skor tertinggi.

**Tabel 5.2** Evaluasi skor *silhouette* dan *inertia* KMeans untuk $k = 8$ sampai $k = 20$

| $k$ | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | **17** | 18 | 19 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Silhouette** | 0,0585 | 0,0589 | 0,0645 | 0,0658 | 0,0668 | 0,0692 | 0,0698 | 0,0685 | 0,0740 | **0,0762** | 0,0740 | 0,0758 | 0,0781 |
| **Inertia** | 22.211 | 21.841 | 21.522 | 21.239 | 20.994 | 20.721 | 20.520 | 20.301 | 20.058 | **19.870** | 19.666 | 19.495 | 19.375 |

Skor *silhouette* tertinggi dicapai pada $k = 20$ sebesar 0,0781, sehingga batas toleransinya adalah $0,0781 - 0,003 = 0,0751$. Tiga nilai memenuhi batas tersebut, yaitu $k = 17$ (0,0762), $k = 19$ (0,0758), dan $k = 20$ (0,0781). Sesuai aturan pemilihan, ditetapkan **$k = 17$**. Nilai *silhouette* sekitar 0,08 tergolong rendah dan mencerminkan sifat alami pasar kerja: batas antarprofesi bersifat kontinu dan saling tumpang tindih (misalnya posisi *financial analyst* yang berada di irisan klaster akuntansi dan analitik bisnis), bukan terpisah secara diskret.

## 5.3 Profil dan Evaluasi Nama 17 Klaster Profesi

Penamaan ke-17 klaster dilakukan secara manual berdasarkan pemeriksaan 12 kata khas dengan selisih bobot TF-IDF tertinggi terhadap rata-rata keseluruhan, lima judul lowongan tersering, serta industri dominan pada masing-masing klaster. Label disimpan pada `config/cluster_labels.csv`.

**Tabel 5.3** Profil ke-17 klaster profesi hasil pengelompokan teks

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

Evaluasi terhadap nama ke-17 klaster pada `config/cluster_labels.csv` menunjukkan bahwa sebagian besar klaster (15 klaster) merepresentasikan rumpun profesi yang koheren dan mudah dikenali, bahkan mampu memisahkan spesialisasi di bidang yang berdekatan—seperti membedakan **Perawat (RN)** (Klaster 12) dari **Kesehatan klinis & terapi** (Klaster 8), serta memisahkan **Software & IT/cloud** (Klaster 4) dari **Teknik elektro, mesin, dan manufaktur** (Klaster 6).

Dua klaster memiliki karakteristik khusus yang perlu dicatat dalam penamaan dan penafsirannya:

- **Klaster 15 (*Pekerjaan per jam level awal*):** Berfungsi sebagai klaster penampung bagi iklan pendek atau bertemplat rekrutmen massal yang didominasi kata kunci administratif seperti *hour*, *starting*, dan *job id*. Pengelompokannya lebih dipengaruhi oleh gaya penulisan iklan operasional per jam dibandingkan satu rumpun profesi tunggal, sehingga nama tersebut sudah tepat dipertahankan.
- **Klaster 16 (*SDM, kepatuhan & administrasi umum*):** Merupakan klaster terbesar ($n = 4.737$) dengan komposisi paling heterogen, menggabungkan fungsi sumber daya manusia (*HR generalist*), kepatuhan (*compliance*), dan layanan dukungan umum (*customer service*). Nama saat ini tetap memadai untuk mencerminkan fungsi dukungan organisasi secara umum.

## 5.4 Distribusi Gaji Antar-Klaster dan Uji Statistik

Setelah ke-17 klaster terbentuk, distribusi gaji tahunan (`normalized_salary`) dihitung pada masing-masing klaster. Tabel 5.4 menyajikan statistik gaji yang diurutkan dari median terendah hingga tertinggi, dilengkapi persentase lowongan dengan skema upah per jam (`pct_hourly`) dan proporsi posisi level menengah-senior ke atas (`pct_mid_senior_ke_atas`).

**Tabel 5.4** Distribusi gaji tahunan (USD) dan karakteristik pekerjaan per klaster (diurutkan berdasarkan median)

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

Rentang median gaji antarklaster terentang lebih dari tiga kali lipat, mulai dari **$42.640** pada klaster *Ritel, toko & perhotelan* hingga **$137.500** pada klaster *Bisnis, analitik & produk*. Pola ini selaras dengan struktur kontrak kerja: klaster di papan bawah didominasi sistem upah per jam (72,7%–83,7%) dan posisi level pemula, sedangkan klaster di papan atas didominasi posisi *Mid-Senior* ke atas (hingga 62,6% pada *Bisnis, analitik & produk* dan 58,0% pada *Software & IT/cloud*). Pengecualian menarik terlihat pada **Perawat (RN)** yang memiliki proporsi upah per jam tinggi (72,4%) namun mencatat median gaji tahunan sebesar $97.500 karena tarif per jam profesi keperawatan tersertifikasi jauh di atas rata-rata pekerja operasional.

![Gambar 5.1](../../results/rq3/fig_gaji_klaster.png)

**Gambar 5.1** Sebaran gaji tahunan (median dan rentang antarkuartil Q25–Q75) pada ke-17 klaster profesi yang terbentuk dari teks lowongan.

### Uji Signifikansi dan Tambahan Daya Penjelas ($R^2$)

Untuk menguji apakah perbedaan distribusi gaji antarklaster signifikan secara statistik serta mengukur seberapa besar informasi profesi menambah daya penjelas di atas atribut tabular standar, dilakukan dua pengujian kuantitatif (Tabel 5.5).

**Tabel 5.5** Ringkasan uji perbedaan distribusi gaji dan model regresi dengan indikator klaster

| Pengujian / Metrik | Hasil | Interpretasi |
|---|---|---|
| Uji Kruskal–Wallis ($H$) | Signifikan ($p < 0,001$) | Distribusi gaji ke-17 klaster tidak berasal dari populasi yang sama |
| Ukuran efek ($\varepsilon^2$) | **0,40** | Sekitar 40% variasi peringkat gaji berkaitan dengan keanggotaan klaster profesi |
| $R^2$ regresi OLS (kontrol tabular saja) | **0,28** | Variasi $\log(\text{gaji})$ yang dijelaskan oleh senioritas, lokasi, industri, tipe kerja, satuan gaji, dan ukuran perusahaan |
| $R^2$ regresi OLS (kontrol tabular + 17 klaster) | **0,51** | Penambahan indikator klaster meningkatkan daya penjelas model sebesar **+0,23** (+23 poin persentase) |

Nilai $\varepsilon^2 = 0,40$ menunjukkan ukuran efek yang besar dalam analisis non-parametrik. Selain itu, ketika indikator ke-17 klaster dimasukkan ke dalam model regresi OLS untuk memprediksi $\log(\text{gaji})$, nilai $R^2$ meningkat tajam dari **0,28 menjadi 0,51**. Kenaikan ini membuktikan bahwa kategori industri terstruktur bawaan LinkedIn terlalu kasar untuk menangkap perbedaan kompensasi antarprofesi, sedangkan pengelompokan berbasis teks mampu mengekstraksi informasi fungsi pekerjaan yang jauh lebih tajam.

### Visualisasi Peta Klaster 2D (t-SNE)

Untuk memvisualisasikan struktur kedekatan antarklaster, vektor 100 dimensi hasil TruncatedSVD diproyeksikan ke bidang dua dimensi menggunakan algoritma **t-SNE** (*t-Distributed Stochastic Neighbor Embedding*).

![Gambar 5.2](../../results/rq3/fig_tsne_klaster.png)

**Gambar 5.2** Proyeksi dua dimensi (t-SNE) dari representasi teks 100 komponen SVD yang diwarnai berdasarkan ke-17 klaster profesi.

Peta t-SNE memperlihatkan bahwa klaster dengan kosakata teknis yang sangat spesifik—seperti *Hukum*, *Perawat (RN)*, *Pendidikan & guru*, serta *Gudang & produksi*—membentuk area pengelompokan yang relatif terkonsentrasi, sementara klaster fungsi bisnis umum saling berdekatan di bagian tengah.

## 5.5 Pembahasan

Hasil RQ3 mengonfirmasi temuan Dixon *et al.* bahwa struktur okupasi dan segmentasi pasar tenaga kerja dapat direkonstruksi secara sistematis dari teks iklan lowongan yang tidak terstruktur. Meskipun tidak menerima masukan nominal gaji maupun label industri saat pelatihan, KMeans pada ruang TF-IDF + SVD berhasil memisahkan spektrum profesi dari pekerjaan operasional berupah per jam hingga peran teknis dan manajerial bergaji tinggi.

Peningkatan $R^2$ regresi dari 0,28 menjadi 0,51 juga menjelaskan mengapa model berbasis teks pada RQ1 (Bab 3.4) jauh mengungguli model berbasis fitur tabular saja. Informasi tentang *apa yang dikerjakan sehari-hari* tersimpan di dalam judul dan uraian tugas, bukan pada kolom industri perusahaan. Sebagai contoh, sebuah perusahaan ritel atau rumah sakit sama-sama merekrut staf gudang, perawat, akuntan, maupun insinyur perangkat lunak dengan standar gaji yang sangat berbeda.

Temuan ini turut dimanfaatkan secara praktis dalam pengembangan aplikasi **Gaji Wajar** (Bab 7). Alih-alih menetapkan label profesi secara kaku dari satu pusat klaster terdekat—yang berisiko bias pada iklan pendek—aplikasi menentukan kategori profesi pengguna berdasarkan suara mayoritas dari 200 iklan terdekat di ruang SVD.

## 5.6 Keterbatasan Analisis

Beberapa keterbatasan yang perlu diperhatikan dalam menafsirkan hasil RQ3 adalah sebagai berikut:

1. **Batas klaster tidak tajam (*low silhouette*).** Skor *silhouette* sebesar 0,0762 menunjukkan banyaknya posisi hibrida di perbatasan antarklaster, sehingga penetapan satu lowongan ke dalam satu klaster bersifat aproksimasi.
2. **Keberadaan klaster penampung berbasis gaya teks.** Klaster 15 terbentuk terutama karena kemiripan format iklan lowongan per jam yang singkat, sedangkan Klaster 16 menampung beragam peran administrasi dan kepatuhan yang tidak terserap ke klaster spesifik.
3. **Sifat deskriptif dan asosiatif.** Perbedaan median gaji ($42.640 hingga $137.500) mencerminkan variasi kompensasi antar-rumpun pekerjaan pada dataset lowongan bergaji di Amerika Serikat periode Maret–April 2024, dan tidak dapat digeneralisasikan secara langsung ke pasar kerja negara lain.
4. **Sensitivitas terhadap pembersihan templat.** Penghapusan kalimat identik dengan ambang `BOILER_MIN = 5` efektif membuang templat perusahaan besar, tetapi variasi templat dengan sedikit perbedaan kata masih berpotensi lolos dan memengaruhi kemiripan dokumen.

## 5.7 Jawaban RQ3

Berdasarkan pengelompokan tanpa pengawasan terhadap 34.013 teks lowongan yang telah dibersihkan dari kalimat EEO dan templat, terbentuk **17 klaster profesi yang memiliki distribusi gaji berbeda secara signifikan** ($p < 0,001$ pada uji Kruskal–Wallis). Besaran perbedaan tersebut tergolong besar, dengan **median gaji tahunan berkisar dari $42.640** (*Ritel, toko & perhotelan*) **hingga $137.500** (*Bisnis, analitik & produk*), ukuran efek **$\varepsilon^2 = 0,40$**, serta **peningkatan daya penjelas regresi $R^2$ dari 0,28 menjadi 0,51** ketika indikator klaster ditambahkan ke variabel kontrol tabular.

## 5.8 Reproduksibilitas dan Berkas Pendukung

Seluruh proses analisis RQ3 dapat ditelusuri dan dijalankan ulang melalui berkas proyek berikut:

| Berkas | Kegunaan |
|---|---|
| [`notebooks/05_rq3_klaster_profesi.ipynb`](../../notebooks/05_rq3_klaster_profesi.ipynb) | Penjelasan bertahap pembersihan EEO/*boilerplate*, TF-IDF, SVD, seleksi $k$, evaluasi gaji, dan visualisasi |
| [`scripts/rq3_clusters.py`](../../scripts/rq3_clusters.py) | Skrip utama pembentukan 17 klaster dan penyimpanan seluruh artefak hasil |
| [`src/salary_common.py`](../../src/salary_common.py) | Fungsi bersama pembersihan teks (`_sentences`, `cluster_texts`, `build_text`) dan konstanta `BOILER_MIN` |
| [`config/cluster_labels.csv`](../../config/cluster_labels.csv) | Pemetaan ID klaster (0–16) ke nama rumpun profesi |
| [`results/rq3/fig_gaji_klaster.png`](../../results/rq3/fig_gaji_klaster.png) | Grafik sebaran gaji antar-klaster |
| [`results/rq3/fig_tsne_klaster.png`](../../results/rq3/fig_tsne_klaster.png) | Peta proyeksi 2D t-SNE klaster profesi |
