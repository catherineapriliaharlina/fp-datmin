# BAB IV — ANALISIS PREMI GAJI BERDASARKAN KETERAMPILAN (RQ2)

## 4.1 Pendahuluan

RQ2 bertujuan mengidentifikasi keterampilan yang berasosiasi dengan premi gaji positif maupun negatif pada iklan lowongan pekerjaan. Pertanyaan penelitian yang digunakan adalah: **keterampilan apa saja yang berasosiasi dengan premi gaji setelah karakteristik pekerjaan dan perusahaan yang tersedia dikendalikan?**

Analisis ini berbeda dari prediksi gaji pada RQ1. RQ1 berfokus pada kemampuan model memperkirakan gaji pada data yang belum dilihat, sedangkan RQ2 berfokus pada estimasi hubungan statistik antara penyebutan suatu keterampilan dan tingkat gaji. Oleh karena itu, seluruh 34.013 lowongan pada dataset bersih digunakan dalam analisis RQ2. Hasilnya ditafsirkan sebagai asosiasi, bukan bukti bahwa suatu keterampilan secara langsung menyebabkan kenaikan atau penurunan gaji.

Pendekatan ini sejalan dengan penelitian yang menggunakan regresi upah untuk mengkaji keterampilan dalam iklan pekerjaan. Ao *et al.* membandingkan metode ekstraksi keterampilan berbasis kamus dan *topic modeling*, kemudian menilai keterampilan melalui variasi upah yang dapat dijelaskan [3]. Stephany dan Teutloff menunjukkan bahwa nilai ekonomi keterampilan dapat dipengaruhi oleh keterampilan lain yang melengkapinya [4]. Penelitian ini menggunakan pendekatan yang lebih langsung dan mudah ditafsirkan, yaitu pencocokan kamus regex dan regresi OLS dengan variabel kontrol.

## 4.2 Data dan Kamus Keterampilan

### 4.2.1 Sumber Data

Analisis RQ2 menggunakan dataset bersih `clean.parquet` yang berisi 34.013 lowongan setelah proses pembersihan pada Bab II. Teks yang diperiksa merupakan gabungan dari kolom `title` dan `description` asli. Teks asli digunakan karena proses pembersihan untuk model prediksi dapat menghapus simbol tertentu atau mengganti angka gaji dengan token `salmask`, sedangkan pencocokan keterampilan membutuhkan istilah dan simbol yang terdapat dalam teks lowongan.

Contoh sederhana teks yang diperiksa adalah sebagai berikut:

```text
Title: Data Scientist
Description: Experience with Python, SQL, and Machine Learning.
```

Sistem akan memeriksa apakah istilah yang mewakili keterampilan tertentu terdapat pada judul atau deskripsi tersebut.

### 4.2.2 Kamus Keterampilan

Kamus keterampilan disimpan pada `config/skills.csv`. Kamus ini dikembangkan secara manual karena tabel bawaan `data/raw/mappings/skills.csv` hanya menyediakan 35 kategori yang relatif luas, seperti *Information Technology*, *Analyst*, dan *Research*. Kategori tersebut belum cukup spesifik untuk menguji keterampilan individual seperti Python, SQL, Machine Learning, atau Deep Learning.

Kamus RQ2 memuat **171 keterampilan aktif dalam 20 kategori**. Setiap keterampilan memiliki nama, kategori, pola regex, status aktif, dan catatan bila diperlukan. Kategori yang digunakan mencakup pemrograman, framework, Data & AI, Cloud & DevOps, keamanan, perangkat lunak bisnis, kesehatan, manajemen dan bisnis, keuangan dan akuntansi, penjualan, operasional, sertifikasi, hukum, bahasa, teknik lapangan, pendidikan, dan *soft skill*.

Contoh keterampilan dan pola pencocokannya adalah sebagai berikut.

**Tabel 4.1** Contoh keterampilan dan pola regex

| Keterampilan | Contoh pola regex | Tujuan pencocokan |
|---|---|---|
| Python | `\bpython\b` | Mencari istilah Python sebagai kata utuh |
| SQL | `\bsql\b` | Mencari istilah SQL sebagai kata utuh |
| Java | `\bjava\b(?!\s*script)` | Mendeteksi Java tanpa menganggap JavaScript sebagai Java |
| JavaScript | `\bjavascript\b` | Mendeteksi JavaScript secara terpisah |
| Machine Learning | `\bmachine learning\b` | Mendeteksi frasa Machine Learning |
| Deep Learning | `\bdeep learning\b\|\bneural network` | Mendeteksi istilah Deep Learning atau Neural Network |
| Generative AI / LLM | Beberapa pola untuk GenAI, LLM, *large language model*, dan konteks AI | Mengurangi ambiguitas istilah LLM |

Pencocokan dilakukan tanpa membedakan huruf besar dan huruf kecil (*case-insensitive*). Regex digunakan agar pencocokan dapat memperhatikan batas kata, variasi istilah, dan konteks tertentu. Sebagai contoh, pola Java dirancang agar tidak salah menganggap kata JavaScript sebagai Java.

### 4.2.3 Pembentukan Fitur Keterampilan

Setiap keterampilan diubah menjadi variabel biner (*binary flag*) untuk setiap lowongan:

- Nilai **1** menunjukkan bahwa pola keterampilan ditemukan pada judul atau deskripsi.
- Nilai **0** menunjukkan bahwa pola keterampilan tidak ditemukan.

Dengan demikian, hasil ekstraksi membentuk matriks berukuran **34.013 baris × 171 kolom keterampilan**. Setiap kolom menunjukkan keberadaan satu keterampilan pada setiap iklan pekerjaan.

Jumlah lowongan yang menyebut suatu keterampilan disebut *support*. Agar keterampilan yang sangat jarang muncul tidak menghasilkan estimasi yang terlalu tidak stabil, hanya keterampilan dengan *support* minimal 50 lowongan yang dimasukkan ke regresi. Aturan tersebut menghasilkan:

**Tabel 4.2** Jumlah keterampilan pada setiap tahap seleksi *support*

| Tahapan | Jumlah |
|---|---:|
| Keterampilan aktif pada kamus | 171 |
| Keterampilan dengan *support* ≥ 50 dan diuji | 166 |
| Keterampilan yang tidak diuji karena *support* < 50 | 5 |

Lima keterampilan yang tidak memenuhi batas minimum adalah scikit-learn (24 lowongan), Kotlin (33), pandas (37), ServSafe (37), dan Django/Flask (43). Sebanyak 93,8% lowongan memiliki sekurang-kurangnya satu keterampilan yang terdeteksi dari 166 keterampilan yang diuji.

## 4.3 Pemeriksaan Kualitas Kamus Keterampilan

Kualitas hasil RQ2 bergantung pada ketepatan kamus. Pola regex yang terlalu luas dapat menghasilkan *false positive*, yaitu suatu istilah terdeteksi padahal konteksnya bukan keterampilan yang dimaksud. Sebaliknya, pola yang terlalu ketat dapat menghasilkan *false negative*, yaitu keterampilan benar-benar disebut tetapi tidak terdeteksi.

Notebook `04_rq2_premi_skill.ipynb` melakukan pemeriksaan melalui contoh kalimat dan cuplikan iklan yang cocok dengan pola. File `results/rq2/skill_contoh.csv` juga menyimpan tiga contoh iklan acak untuk setiap keterampilan yang memiliki kecocokan. Pemeriksaan tersebut menemukan beberapa hal penting.

### 4.3.1 Kasus LLM dan Master of Laws

Pada versi awal, pola Generative AI / LLM menggunakan pencarian `LLM` secara umum. Namun, singkatan LLM juga digunakan untuk gelar hukum *Master of Laws* (LL.M.). Akibatnya, iklan pekerjaan hukum dan perpajakan yang menyebut “LLM in Taxation” ikut dianggap sebagai iklan yang mensyaratkan Generative AI/LLM.

Pemeriksaan pada seluruh teks menemukan **44 iklan** yang hanya cocok dengan pola lama dan hampir seluruhnya berasal dari bidang hukum serta akuntansi/perpajakan. Pola kemudian diperbaiki agar LLM tunggal hanya diterima apabila terdapat konteks AI pada kalimat yang sama, atau berbentuk istilah seperti “LLM-based” dan “LLM models”. Bentuk jamak “LLMs” dan frasa “large language model” tetap dapat dikenali.

Setelah perbaikan, jumlah iklan yang terdeteksi untuk Generative AI/LLM turun dari 255 menjadi 211. Premi terkontrolnya berubah dari sekitar **+15,1% menjadi +10,5%**. Perubahan tersebut memperlihatkan bahwa kesalahan ekstraksi dapat memengaruhi estimasi statistik, sehingga cuplikan teks perlu diperiksa dan hasil regresi tidak cukup dinilai hanya berdasarkan angka akhir.

### 4.3.2 Kasus Excel

Pola Excel dibuat cukup ketat agar kata kerja “excel” yang berarti unggul tidak ikut dihitung sebagai keterampilan perangkat lunak. Akan tetapi, pola yang digunakan juga melewatkan contoh kalimat yang sebenarnya valid, yaitu:

```text
Must be proficient with Excel.
```

Kondisi ini merupakan contoh *false negative*. Pola dapat diperluas untuk menerima frasa seperti “proficient with Excel” atau “experience with Excel”, tetapi perlu disertai pemeriksaan konteks agar kata “excel” sebagai kata kerja tidak ikut terdeteksi.

### 4.3.3 Risiko Pencocokan Lain dan Rekomendasi Perbaikan

Selain dua kasus yang telah ditemukan, beberapa pola perlu tetap diperiksa secara berkala. Pola SQL dapat mencocokkan bagian “SQL” pada istilah “PL/SQL”; pencocokan Git yang juga menerima GitHub atau GitLab dapat menandai penyebutan platform, meskipun konteksnya belum tentu menunjukkan kemampuan menggunakan Git; dan keterampilan teknologi tertentu dapat ditulis dengan singkatan atau nama produk yang tidak tercakup dalam pola saat ini. Hal-hal tersebut merupakan risiko pencocokan yang perlu divalidasi melalui pembacaan contoh, bukan seluruhnya kesalahan yang telah terbukti pada hasil saat ini.

Kamus juga belum tentu mencakup semua keterampilan yang berkembang pada bidang AI dan data. Istilah seperti MLOps, LangChain sebagai keterampilan tersendiri, LLMOps, *vector database*, RAG, Hugging Face, Keras, MLflow, dan *feature engineering* dapat dipertimbangkan sebagai kandidat perluasan. Namun, penambahan istilah perlu didasarkan pada pemeriksaan frekuensi dan konteks kemunculannya di `title` serta `description`, bukan hanya karena istilah tersebut populer.

Pemeriksaan yang dilakukan dalam proyek ini belum menggunakan dataset berlabel manual (*gold standard*) untuk seluruh 171 keterampilan. Contoh yang disimpan membantu mengidentifikasi beberapa masalah, tetapi belum cukup untuk menghitung presisi, *recall*, dan F1-score seluruh kamus. Oleh karena itu, kamus tidak dapat dinyatakan bebas dari *false positive* dan *false negative*. Pengembangan selanjutnya disarankan membuat sampel iklan berlabel manual untuk istilah yang umum maupun ambigu, kemudian menghitung metrik kualitas ekstraksi per keterampilan.

## 4.4 Metode Estimasi Premi Gaji

### 4.4.1 Model Regresi OLS

Analisis menggunakan *Ordinary Least Squares* (OLS) dengan logaritma gaji sebagai variabel dependen. Untuk setiap keterampilan, variabel biner bernilai 1 apabila keterampilan tersebut ditemukan dan 0 apabila tidak ditemukan.

Model secara umum dituliskan sebagai berikut:

\[
\log(\text{Salary}_i) = \beta_0 + \sum_{s=1}^{166}\beta_s Skill_{is} + \boldsymbol{\gamma}^{T}\mathbf{X}_i + \varepsilon_i
\]

Keterangan:

- \(\text{Salary}_i\) adalah gaji tahunan lowongan ke-\(i\) dalam USD.
- \(Skill_{is}\) adalah indikator keberadaan keterampilan ke-\(s\) pada lowongan ke-\(i\).
- \(\beta_s\) adalah koefisien keterampilan yang diestimasi.
- \(\mathbf{X}_i\) merupakan vektor variabel kontrol.
- \(\varepsilon_i\) adalah komponen galat.

Seluruh 166 indikator keterampilan dimasukkan secara bersamaan ke dalam model. Dengan demikian, koefisien suatu keterampilan diestimasi dengan memperhitungkan keterampilan lain yang juga tercantum pada iklan serta variabel kontrol yang digunakan.

### 4.4.2 Variabel Kontrol

Variabel kontrol dimasukkan untuk mengurangi perbedaan karakteristik lowongan yang dapat berkaitan dengan gaji dan keterampilan. Variabel yang dikontrol meliputi:

**Tabel 4.3** Variabel kontrol pada regresi RQ2

| Variabel | Penjelasan |
|---|---|
| `exp` | Tingkat pengalaman atau senioritas pekerjaan |
| `state` | Negara bagian di Amerika Serikat |
| `industry` | Industri pekerjaan; 30 industri teratas dipertahankan dan sisanya digabung menjadi kategori `Other` |
| `work_type` | Jenis pekerjaan, misalnya full-time atau part-time |
| `pay_period` | Periode pembayaran, misalnya tahunan atau per jam |
| `company_size` | Kategori ukuran perusahaan |

Variabel kategorikal diubah menjadi variabel dummy menggunakan *one-hot encoding* dengan `drop_first=True`. Satu kategori pada setiap variabel dijadikan kategori pembanding untuk menghindari redundansi sempurna antar-dummy.

Penggunaan variabel kontrol penting karena keterampilan tertentu dapat lebih sering muncul pada kelompok pekerjaan dengan karakteristik tertentu. Sebagai contoh, iklan yang menyebut PhD dapat lebih sering berasal dari pekerjaan riset, level senior, atau industri tertentu. Tanpa kontrol, perbedaan gaji kelompok tersebut dapat keliru seluruhnya dikaitkan dengan penyebutan PhD.

### 4.4.3 Standard Error Berkelompok per Perusahaan

Lowongan yang berasal dari perusahaan yang sama tidak selalu merupakan observasi yang independen. Perusahaan dapat menggunakan format deskripsi, rentang gaji, dan kebijakan rekrutmen yang serupa pada banyak iklan. Jika seluruh iklan dianggap independen, ketidakpastian koefisien berpotensi diremehkan.

Untuk mengakomodasi kondisi tersebut, model menggunakan *cluster-robust standard errors* dengan pengelompokan berdasarkan perusahaan (`company_id`). Lowongan yang tidak memiliki `company_id` diperlakukan sebagai kelompok tersendiri. Pengelompokan ini menyesuaikan perhitungan ketidakpastian, tetapi tidak menghilangkan seluruh kemungkinan faktor perancu yang tidak tersedia pada dataset.

### 4.4.4 Perhitungan Premi Gaji

Karena variabel dependen menggunakan logaritma natural, koefisien keterampilan dikonversi menjadi persentase premi dengan rumus:

\[
\text{Premi}_s = \left(e^{\beta_s}-1\right)\times 100\%
\]

Sebagai contoh, apabila koefisien suatu keterampilan adalah \(\beta=0{,}1185\), maka premi yang diestimasi adalah:

\[
\left(e^{0{,}1185}-1\right)\times100\% \approx 12{,}6\%
\]

Nilai positif menunjukkan bahwa penyebutan keterampilan tersebut berasosiasi dengan gaji yang lebih tinggi, sedangkan nilai negatif menunjukkan asosiasi dengan gaji lebih rendah, setelah variabel lain dalam model diperhitungkan.

Interval kepercayaan 95% dihitung dari koefisien dan *standard error* berkelompok:

\[
CI_{95\%}=\left[\left(e^{\beta_s-1{,}96SE_s}-1\right),\left(e^{\beta_s+1{,}96SE_s}-1\right)\right]\times100\%
\]

### 4.4.5 Koreksi Pengujian Berganda

Sebanyak 166 keterampilan diuji secara bersamaan. Jika setiap pengujian menggunakan ambang *p-value* 0,05 tanpa koreksi, sebagian hasil dapat tampak signifikan hanya karena banyaknya pengujian. Untuk mengendalikan *False Discovery Rate* (FDR), penelitian menerapkan prosedur Benjamini–Hochberg.

Setiap *p-value* disesuaikan menjadi *q-value*. Keterampilan dinyatakan signifikan apabila `q_fdr < 0,05`. Dengan demikian, penentuan signifikansi akhir tidak hanya didasarkan pada *p-value* mentah.

## 4.5 Hasil Analisis

### 4.5.1 Ringkasan Model

Hasil pemodelan menggunakan 34.013 lowongan dan 166 indikator keterampilan. Ringkasan model ditampilkan pada tabel berikut.

**Tabel 4.4** Ringkasan model regresi RQ2

| Indikator | Hasil |
|---|---:|
| Jumlah lowongan | 34.013 |
| Jumlah keterampilan pada kamus | 171 |
| Jumlah keterampilan yang diuji | 166 |
| Keterampilan signifikan setelah koreksi FDR 5% | **77** |
| Premi positif signifikan | 53 |
| Premi negatif signifikan | 24 |
| R² model dengan keterampilan dan kontrol | 0,5796 |
| R² model dengan kontrol saja | 0,4871 |
| Persentase lowongan dengan minimal satu skill terdeteksi | 93,8% |

Dari 166 keterampilan yang diuji, 77 keterampilan atau sekitar 46,4% memiliki asosiasi yang signifikan setelah koreksi FDR. Sebanyak 53 keterampilan memiliki premi positif, sedangkan 24 keterampilan memiliki premi negatif. Sebelum koreksi FDR, terdapat 86 keterampilan dengan `p-value < 0,05`; setelah koreksi, jumlah tersebut menjadi 77.

Nilai R² model dengan keterampilan dan variabel kontrol adalah 0,5796, sedangkan model yang hanya memuat variabel kontrol memiliki R² sebesar 0,4871. Selisih tersebut menunjukkan bahwa indikator keterampilan memberikan tambahan kemampuan penjelasan terhadap variasi log-gaji pada data yang dianalisis. Nilai R² ini merupakan ukuran kecocokan model pada data analisis dan tidak boleh ditafsirkan sebagai bukti hubungan sebab-akibat.

### 4.5.2 Keterampilan dengan Premi Positif

Tabel berikut menampilkan beberapa keterampilan dengan premi positif yang signifikan. Nilai premi berasal dari `results/rq2/premi_skill.csv` dan telah dikoreksi menggunakan FDR.

**Tabel 4.5** Keterampilan dengan premi positif signifikan

| Keterampilan | Jumlah lowongan | Premi terkontrol | CI 95% |
|---|---:|---:|---:|
| Litigasi | 569 | +24,63% | [19,08%; 30,43%] |
| Lisensi PE | 200 | +20,04% | [14,79%; 25,52%] |
| Gelar S3 (PhD) | 818 | +19,58% | [15,57%; 23,74%] |
| C++ | 421 | +16,31% | [10,81%; 22,09%] |
| MBA | 571 | +14,32% | [9,24%; 19,63%] |
| Deep Learning | 122 | +14,04% | [4,48%; 24,48%] |
| Machine Learning | 579 | **+12,58%** | [7,08%; 18,35%] |
| Generative AI / LLM | 211 | **+10,46%** | [3,05%; 18,40%] |
| Python | 1.323 | +7,38% | [4,45%; 10,40%] |
| SQL | 1.421 | +3,64% | [0,89%; 6,46%] |

Premi positif tertinggi pada tabel tidak hanya berasal dari keterampilan teknologi. Litigasi, lisensi profesional, PhD, dan MBA juga memiliki premi positif yang besar. Hal tersebut menunjukkan bahwa dataset mencakup beragam jenis pekerjaan, sehingga keterampilan dan kualifikasi profesional dari bidang hukum, kesehatan, teknik, bisnis, dan teknologi dapat muncul sebagai faktor yang berasosiasi dengan gaji.

Untuk fokus keterampilan AI dan data, Machine Learning memiliki premi terkontrol sebesar **12,58%**, sedangkan Generative AI/LLM memiliki premi terkontrol sebesar **10,46%**. Interval kepercayaan keduanya tidak melintasi nol dan nilai `q_fdr` masing-masing berada di bawah 0,05. Namun, jumlah iklan yang menyebut Generative AI/LLM hanya 211 atau 0,62% dari seluruh lowongan, sehingga interval kepercayaannya relatif lebar.

### 4.5.3 Keterampilan dengan Premi Negatif

Beberapa keterampilan yang berasosiasi dengan premi negatif signifikan ditampilkan pada tabel berikut.

**Tabel 4.6** Keterampilan dengan premi negatif signifikan

| Keterampilan | Jumlah lowongan | Premi terkontrol | CI 95% |
|---|---:|---:|---:|
| Phlebotomy | 151 | −21,81% | [−29,02%; −13,86%] |
| Kasir / cash handling | 438 | −16,61% | [−20,31%; −12,73%] |
| Customer service | 6.083 | −13,87% | [−15,44%; −12,26%] |

Premi negatif tersebut tidak berarti keterampilan seperti pelayanan pelanggan atau phlebotomy secara intrinsik menurunkan gaji seseorang. Hasil tersebut menunjukkan bahwa lowongan yang menyebut keterampilan itu memiliki gaji lebih rendah dalam model, setelah variabel kontrol yang digunakan diperhitungkan. Keterampilan tersebut dapat menjadi penanda kelompok pekerjaan yang memiliki struktur kompensasi berbeda.

### 4.5.4 Perbedaan antara Beda Mentah dan Premi Terkontrol

Salah satu temuan utama RQ2 adalah perbedaan yang cukup besar antara beda median gaji tanpa kontrol (*raw difference*) dan premi hasil regresi setelah kontrol. Beda mentah dihitung dari median gaji lowongan yang menyebut keterampilan dibandingkan dengan median lowongan yang tidak menyebutnya. Perhitungan tersebut belum memperhitungkan senioritas, state, industri, tipe pekerjaan, periode pembayaran, ukuran perusahaan, dan keterampilan lain.

**Tabel 4.7** Beda median mentah dan premi terkontrol

| Keterampilan | Median dengan skill | Median tanpa skill | Beda mentah | Premi terkontrol |
|---|---:|---:|---:|---:|
| Machine Learning | $162.960 | $81.120 | **+100,9%** | **+12,58%** |
| Generative AI / LLM | $176.800 | $82.500 | +114,3% | +10,46% |

Sebagai contoh, median gaji lowongan yang menyebut Machine Learning sekitar dua kali median gaji lowongan yang tidak menyebutnya. Namun, setelah karakteristik lowongan, perusahaan, dan keterampilan lain diperhitungkan dalam regresi, premi terkontrolnya menjadi 12,58%.

Perbedaan ini terjadi karena lowongan yang menyebut Machine Learning atau Generative AI/LLM cenderung memiliki karakteristik lain yang juga berhubungan dengan gaji, seperti posisi teknis, senioritas, industri teknologi, dan keterampilan lain. Dengan demikian, beda mentah tidak dapat langsung dianggap sebagai besaran premi keterampilan. Premi terkontrol lebih sesuai untuk menjawab RQ2 sesuai rancangan model, meskipun tetap bergantung pada kelengkapan variabel kontrol yang tersedia.

### 4.5.5 Visualisasi Hasil

Visualisasi keterampilan dengan premi positif dan negatif yang signifikan disimpan pada `results/rq2/fig_top_skill.png`.

![Premi keterampilan RQ2](../../results/rq2/fig_top_skill.png)

**Gambar 4.1** Keterampilan dengan premi gaji terkontrol tertinggi dan terendah yang signifikan setelah koreksi FDR 5%. Garis pada setiap batang menunjukkan interval kepercayaan 95%.

## 4.6 Pembahasan

Hasil RQ2 memperlihatkan bahwa hubungan antara keterampilan dan gaji tidak hanya ditentukan oleh popularitas keterampilan tersebut. Beberapa keterampilan yang relatif jarang disebut, seperti Deep Learning dan Generative AI/LLM, memiliki premi positif yang cukup besar. Namun, jumlah iklan yang menyebutnya lebih sedikit dibandingkan Python atau SQL. Karena itu, estimasi untuk keterampilan dengan *support* lebih rendah cenderung memiliki ketidakpastian lebih besar.

Hasil Machine Learning (+12,58%) dan Generative AI/LLM (+10,46%) menunjukkan asosiasi positif dalam data yang dianalisis. Temuan ini searah secara umum dengan penelitian Stephany dan Teutloff yang menekankan nilai ekonomi keterampilan AI [4], serta Bone *et al.* yang melaporkan premi keterampilan AI pada data lowongan Inggris [5]. Akan tetapi, nilai persentase dari penelitian-penelitian tersebut tidak dapat dibandingkan secara langsung dengan hasil penelitian ini karena cakupan profesi, negara, periode, definisi skill, dan spesifikasi model berbeda.

Penelitian Ao *et al.* menunjukkan bahwa metode ekstraksi skill berbasis kamus dapat digunakan bersama regresi upah, tetapi kualitasnya bergantung pada cara skill dikategorikan dan diekstraksi [3]. Temuan audit LLM dan Excel dalam penelitian ini memperkuat pentingnya pemeriksaan konteks. Sebuah kata yang sama dapat memiliki makna berbeda di bidang pekerjaan yang berbeda, sehingga pencocokan kata kunci tidak selalu sama dengan identifikasi kompetensi secara semantik.

Nilai R² meningkat dari 0,4871 pada model kontrol saja menjadi 0,5796 setelah indikator keterampilan ditambahkan. Ini menunjukkan bahwa informasi keterampilan membawa informasi tambahan yang berhubungan dengan variasi gaji. Walaupun demikian, peningkatan tersebut tidak berarti setiap keterampilan mempunyai kontribusi yang sama atau bahwa penambahan skill secara langsung meningkatkan gaji.

## 4.7 Keterbatasan Analisis

Beberapa keterbatasan RQ2 adalah sebagai berikut.

1. **Asosiasi bukan kausalitas.** Premi positif tidak membuktikan bahwa mempelajari skill tertentu akan meningkatkan gaji sebesar nilai premi tersebut. Keterampilan dapat menjadi penanda profesi, tanggung jawab, atau karakteristik perusahaan yang tidak seluruhnya terukur.
2. **Kelengkapan variabel kontrol terbatas.** Model mengendalikan senioritas, state, industri, work type, pay period, dan ukuran perusahaan. Namun, jabatan atau kelompok profesi tidak dimasukkan sebagai kontrol eksplisit dalam regresi RQ2. Perbedaan komposisi profesi masih dapat memengaruhi koefisien keterampilan.
3. **Ekstraksi menggunakan regex.** Regex rentan terhadap *false positive* dan *false negative*. Kasus LLM telah diperbaiki, tetapi kasus Excel menunjukkan masih ada penyebutan valid yang terlewat.
4. **Belum ada *gold standard* untuk seluruh keterampilan.** Pemeriksaan cuplikan membantu mengidentifikasi kesalahan tertentu, tetapi belum mengukur presisi, *recall*, dan F1-score keseluruhan kamus.
5. **Kamus tidak sepenuhnya menyeluruh.** Variasi istilah dan keterampilan baru dapat belum tercakup. Selain itu, lima keterampilan tidak diuji karena jumlah kemunculannya kurang dari 50 lowongan.
6. **Tidak menguji komplementaritas secara eksplisit.** Model memasukkan indikator keterampilan secara aditif dan tidak mengestimasi interaksi pasangan atau kelompok keterampilan. Padahal, literatur menunjukkan bahwa kombinasi keterampilan dapat memengaruhi nilai ekonominya [4].
7. **Cakupan data terbatas.** Data utama hanya mencakup lowongan di Amerika Serikat pada periode akhir Maret hingga April 2024 dan hanya lowongan dengan gaji yang tercantum. Hasil tidak otomatis berlaku untuk seluruh pasar kerja atau pasar Indonesia.

Penelitian lanjutan dapat meningkatkan validitas kamus dengan anotasi manual dan pengukuran presisi/*recall*, menguji variasi istilah dan konteks, menambahkan kontrol kelompok profesi, serta mengevaluasi interaksi antar-skill untuk mengukur komplementaritas.

## 4.8 Jawaban RQ2

Berdasarkan analisis terhadap 34.013 lowongan, penelitian menemukan bahwa **77 dari 166 keterampilan yang diuji berasosiasi signifikan dengan gaji setelah pengendalian variabel dan koreksi FDR 5%**. Dari 77 keterampilan tersebut, 53 memiliki premi positif dan 24 memiliki premi negatif.

Untuk keterampilan AI dan data, Machine Learning memiliki premi terkontrol sebesar **+12,58%** dengan beda median mentah **+100,9%**, sedangkan Generative AI/LLM memiliki premi terkontrol sebesar **+10,46%** dengan beda median mentah **+114,3%**. Perbedaan antara nilai mentah dan nilai terkontrol menunjukkan bahwa karakteristik pekerjaan dan perusahaan menjelaskan sebagian besar selisih gaji yang terlihat pada perbandingan median sederhana.

Dengan demikian, keterampilan yang disebutkan dalam iklan pekerjaan memiliki informasi tambahan yang berasosiasi dengan gaji. Namun, hasil tersebut harus ditafsirkan sebagai hubungan statistik dalam dataset lowongan bergaji di Amerika Serikat, bukan sebagai bukti bahwa keterampilan tertentu secara langsung menyebabkan perubahan gaji.

## 4.9 Reproduksibilitas dan Berkas Pendukung

Analisis pada bab ini dapat ditelusuri melalui berkas proyek berikut.

**Tabel 4.8** Berkas pendukung analisis RQ2

| Berkas | Kegunaan |
|---|---|
| [`notebooks/04_rq2_premi_skill.ipynb`](../../notebooks/04_rq2_premi_skill.ipynb) | Penjelasan langkah demi langkah, contoh regex, audit LLM/Excel, estimasi OLS, dan interpretasi hasil |
| [`scripts/rq2_skills.py`](../../scripts/rq2_skills.py) | Implementasi ekstraksi skill dan estimasi model OLS |
| [`config/skills.csv`](../../config/skills.csv) | Kamus 171 keterampilan dan pola regex |
| [`results/rq2/premi_skill.csv`](../../results/rq2/premi_skill.csv) | Tabel premi, interval kepercayaan, *p-value*, *q-value*, dan status signifikansi |
| [`results/rq2/model_info.json`](../../results/rq2/model_info.json) | Ringkasan ukuran model, jumlah skill signifikan, R², dan variabel kontrol |
| [`results/rq2/skill_contoh.csv`](../../results/rq2/skill_contoh.csv) | Contoh cuplikan iklan untuk pemeriksaan hasil pencocokan |
| [`results/rq2/support_semua_skill.csv`](../../results/rq2/support_semua_skill.csv) | Jumlah lowongan yang cocok untuk setiap skill dan status kelayakan pengujian |
| [`results/rq2/fig_top_skill.png`](../../results/rq2/fig_top_skill.png) | Visualisasi premi skill signifikan |

## Referensi

Nomor referensi berikut mengikuti daftar pustaka Bab I.

[3] Z. Ao, G. Horváth, C. Sheng, Y. Song, and Y. Sun, “Skill requirements in job advertisements: A comparison of skill-categorization methods based on wage regressions,” *Information Processing & Management*, vol. 60, no. 2, Art. no. 103185, 2023, doi: [10.1016/j.ipm.2022.103185](https://doi.org/10.1016/j.ipm.2022.103185).

[4] F. Stephany and O. Teutloff, “What is the price of a skill? The value of complementarity,” *Research Policy*, vol. 53, no. 1, Art. no. 104898, 2024, doi: [10.1016/j.respol.2023.104898](https://doi.org/10.1016/j.respol.2023.104898).

[5] M. Bone, E. González Ehlinger, and F. Stephany, “Skills or degree? The rise of skill-based hiring for AI and green jobs,” *Technological Forecasting and Social Change*, vol. 214, Art. no. 124042, 2025, doi: [10.1016/j.techfore.2025.124042](https://doi.org/10.1016/j.techfore.2025.124042).
