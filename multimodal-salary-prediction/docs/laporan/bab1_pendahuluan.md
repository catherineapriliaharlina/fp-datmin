# BAB I — PENDAHULUAN DAN TINJAUAN PUSTAKA

## 1.1 Latar Belakang

Perkembangan teknologi digital mendorong perubahan pada kebutuhan tenaga kerja, jenis pekerjaan, dan kompetensi yang dicantumkan perusahaan dalam iklan lowongan. Informasi pada iklan pekerjaan tidak hanya memuat nama posisi dan lokasi, tetapi juga deskripsi pekerjaan, tingkat pengalaman, jenis hubungan kerja, keterampilan yang disyaratkan, serta informasi kompensasi. Kumpulan iklan pekerjaan daring dengan demikian dapat dimanfaatkan sebagai sumber data untuk mempelajari kebutuhan pasar tenaga kerja dan hubungan antara karakteristik pekerjaan dengan gaji.

Penelitian Ather *et al.* mengkaji pasar kerja *Artificial Intelligence* (AI) dan *Machine Learning* (ML) di Amerika Serikat pada periode 2022–2024. Penelitian tersebut menganalisis tren posisi, persebaran geografis, keterampilan yang dicari, dan prediksi gaji. Hasilnya menunjukkan bahwa keterampilan seperti Python, *machine learning*, dan analisis data banyak disebut dalam iklan pekerjaan AI/ML. Penelitian tersebut juga membandingkan beberapa pendekatan regresi untuk memperkirakan gaji berdasarkan karakteristik pekerjaan [1]. Temuan ini menunjukkan bahwa informasi di dalam iklan pekerjaan dapat digunakan bukan hanya untuk memetakan kebutuhan keterampilan, tetapi juga untuk mempelajari variasi kompensasi.

Meskipun demikian, analisis iklan pekerjaan memiliki tantangan. Sebagian informasi disimpan sebagai atribut terstruktur, misalnya tingkat pengalaman, lokasi, dan jenis pekerjaan, sedangkan informasi penting lain berada dalam teks bebas seperti judul dan deskripsi. Teks lowongan juga memiliki variasi istilah, singkatan, dan cara penulisan. Dixon *et al.* menunjukkan bahwa jutaan iklan pekerjaan yang tidak terstruktur dapat diolah untuk membangun hubungan antara jabatan, keterampilan, dan kelompok pekerjaan, tetapi variasi penamaan dan isi iklan perlu ditangani secara sistematis [7]. Rahhal *et al.* juga meninjau penggunaan teknik *data science*, termasuk pemrosesan bahasa alami (*Natural Language Processing*/NLP), untuk mengidentifikasi keterampilan dan menganalisis pasar kerja [6].

Prediksi gaji merupakan salah satu penerapan yang relevan. Gaji suatu pekerjaan dapat berhubungan dengan beberapa karakteristik sekaligus, antara lain nama posisi, deskripsi tugas, tingkat pengalaman, lokasi, industri, jenis pekerjaan, dan ukuran perusahaan. Oleh karena itu, penggunaan satu jenis informasi saja berpotensi mengabaikan konteks yang terkandung pada sumber informasi lain. Dalam penelitian ini, pendekatan **multimodal** mengacu pada penggabungan dua modalitas data, yaitu teks lowongan (judul dan deskripsi) serta atribut tabular (karakteristik pekerjaan yang terstruktur). Istilah multimodal dalam penelitian ini tidak merujuk pada penggabungan gambar, audio, atau video.

Selain prediksi gaji, keterampilan yang disebutkan dalam iklan pekerjaan juga penting untuk dikaji karena dapat memperlihatkan kompetensi yang berkaitan dengan tingkat kompensasi. Stephany dan Teutloff menjelaskan bahwa nilai ekonomi suatu keterampilan tidak selalu berdiri sendiri; nilainya juga dipengaruhi oleh keterampilan lain yang dapat dikombinasikan dengannya [4]. Penelitian Bone *et al.* pada jutaan iklan pekerjaan di Inggris menemukan peningkatan penggunaan pendekatan perekrutan berbasis keterampilan pada pekerjaan AI dan melaporkan adanya premi upah untuk keterampilan AI dalam konteks data yang mereka teliti [5]. Hasil penelitian tersebut tidak dapat langsung disamakan dengan hasil penelitian ini karena perbedaan negara, periode, populasi pekerjaan, dan metodologi, tetapi memberikan dasar bahwa hubungan keterampilan dan kompensasi merupakan topik yang relevan.

Berdasarkan kebutuhan tersebut, penelitian ini mengembangkan analisis data lowongan LinkedIn melalui empat pertanyaan penelitian. Pertama, penelitian membandingkan kontribusi atribut tabular, judul pekerjaan, teks lengkap, dan gabungan teks-tabular terhadap prediksi gaji. Kedua, penelitian mengestimasi asosiasi antara keterampilan yang disebutkan dalam iklan dengan premi gaji setelah sejumlah karakteristik pekerjaan dikendalikan. Ketiga, penelitian mengelompokkan lowongan berdasarkan kemiripan teks untuk mengamati perbedaan karakteristik gaji antarkelompok profesi. Keempat, penelitian menguji generalisasi model pada data lowongan yang lebih baru dan pada pasar kerja Inggris.

Data utama penelitian berasal dari *LinkedIn Job Postings (2023–2024)* yang dipublikasikan melalui Kaggle. Data mentah memuat 123.849 lowongan di Amerika Serikat. Setelah pemilihan lowongan yang memiliki informasi gaji, pembatasan mata uang dan rentang gaji, pemeriksaan label, serta penghapusan duplikasi, diperoleh 34.013 lowongan untuk analisis utama. Karena hanya sebagian lowongan yang mencantumkan gaji, hasil penelitian ini terutama menggambarkan lowongan bergaji yang tersedia dalam dataset, bukan keseluruhan populasi lowongan kerja. Pengujian generalisasi menggunakan sumber terpisah dari MotherDuck dan dijelaskan lebih lanjut pada bab metodologi serta hasil RQ4.

## 1.2 Identifikasi Permasalahan

Berdasarkan latar belakang tersebut, permasalahan yang menjadi dasar penelitian ini adalah sebagai berikut.

1. Informasi yang relevan untuk memperkirakan gaji tersebar pada teks bebas dan atribut tabular, sehingga perlu diketahui kontribusi masing-masing sumber informasi serta manfaat penggabungannya.
2. Deskripsi pekerjaan memuat keterampilan dalam bentuk istilah, singkatan, dan variasi penulisan. Oleh karena itu, keterampilan perlu diekstraksi dengan aturan yang konsisten sebelum hubungan keterampilan dan gaji dianalisis.
3. Perbedaan gaji antariklan tidak hanya berkaitan dengan keterampilan. Senioritas, lokasi, industri, jenis pekerjaan, periode pembayaran, dan ukuran perusahaan juga dapat berkaitan dengan gaji sehingga perlu diperhitungkan dalam analisis premi keterampilan.
4. Lowongan dari profesi yang berbeda dapat memiliki pola teks dan distribusi gaji yang berbeda. Pengelompokan berdasarkan teks dapat digunakan untuk mengeksplorasi pola tersebut.
5. Model yang dilatih menggunakan data dari periode tertentu perlu diuji pada data yang lebih baru agar diketahui apakah hubungan antara informasi teks dan gaji tetap terlihat pada data di luar periode pelatihan.

## 1.3 Rumusan Masalah

Penelitian ini dirumuskan ke dalam empat pertanyaan penelitian (*research questions*/RQ) berikut.

- **RQ1:** Apakah penggabungan fitur teks dan fitur tabular menghasilkan prediksi gaji yang lebih akurat dibandingkan penggunaan fitur teks atau tabular secara terpisah?
- **RQ2:** Keterampilan apa saja yang berasosiasi dengan premi gaji positif atau negatif setelah karakteristik pekerjaan dan perusahaan yang tersedia dikendalikan?
- **RQ3:** Apakah kelompok profesi yang terbentuk berdasarkan kemiripan teks lowongan memiliki distribusi gaji yang berbeda?
- **RQ4:** Seberapa baik model yang dilatih menggunakan lowongan LinkedIn tahun 2024 mempertahankan kinerjanya ketika diuji pada lowongan bidang data yang lebih baru di Amerika Serikat dan pada lowongan bidang data di Inggris?

## 1.4 Tujuan Penelitian

Tujuan penelitian ini adalah:

1. Mengukur dan membandingkan performa model yang menggunakan fitur tabular, judul pekerjaan, teks lengkap, serta fusi teks dan tabular.
2. Mengidentifikasi keterampilan yang berasosiasi dengan premi gaji melalui ekstraksi keterampilan dari judul dan deskripsi pekerjaan, kemudian mengestimasi hubungannya menggunakan regresi dengan variabel kontrol.
3. Membentuk kelompok profesi berdasarkan kemiripan teks lowongan dan mengevaluasi perbedaan distribusi gaji antarkelompok.
4. Menguji generalisasi model pada lowongan bidang data di periode 2025–2026 dan pada data lowongan bidang data di Inggris.
5. Menyajikan temuan penelitian melalui analisis dan aplikasi estimasi gaji yang tetap memperhatikan batasan sumber data dan model.

## 1.5 Manfaat Penelitian

### 1.5.1 Manfaat Akademis

Penelitian ini dapat menjadi contoh penerapan *data mining* pada data lowongan pekerjaan yang menggabungkan informasi teks dan tabular. Penelitian ini juga memperlihatkan penggunaan ekstraksi keterampilan berbasis kamus, regresi untuk mengestimasi asosiasi keterampilan dengan gaji, serta analisis klaster untuk mengeksplorasi kelompok profesi.

### 1.5.2 Manfaat Praktis

Bagi pencari kerja, hasil penelitian dapat memberikan gambaran mengenai keterampilan yang sering muncul dan keterampilan yang berasosiasi dengan tingkat gaji tertentu pada dataset yang dianalisis. Bagi perusahaan atau perekrut, hasil dapat menjadi informasi pendukung untuk memahami karakteristik pekerjaan dan kompensasi dalam iklan lowongan. Bagi institusi pendidikan, temuan dapat menjadi masukan awal untuk memahami keterampilan yang dicantumkan dalam kebutuhan industri.

Manfaat tersebut bersifat informatif. Hasil penelitian tidak dimaksudkan sebagai jaminan bahwa seseorang akan memperoleh kenaikan gaji setelah mempelajari keterampilan tertentu, maupun sebagai penentu tunggal besaran gaji yang seharusnya diberikan.

## 1.6 Batasan Penelitian

Batasan penelitian ini adalah sebagai berikut.

1. Data utama berasal dari *LinkedIn Job Postings (2023–2024)* yang tersedia melalui Kaggle dan mencakup lowongan di Amerika Serikat. Periode publikasi lowongan utama yang digunakan berada pada 24 Maret sampai 20 April 2024.
2. Analisis prediksi dan premi gaji menggunakan lowongan yang mencantumkan informasi gaji dan lolos proses pembersihan. Oleh karena itu, hasil tidak otomatis mewakili lowongan yang tidak mencantumkan gaji.
3. Target gaji utama adalah `normalized_salary` dalam USD per tahun. Lowongan non-USD dan nilai yang berada di luar rentang pembersihan tidak digunakan pada analisis utama.
4. Fitur teks berasal dari `title` dan `description`. Fitur tabular untuk eksperimen prediksi meliputi tingkat pengalaman, tipe pekerjaan, status remote, state, industri, ukuran perusahaan, dan periode pembayaran.
5. Analisis RQ2 memakai kamus keterampilan berbasis *regular expression* (regex) yang disusun dalam `config/skills.csv`. Kamus tersebut memuat 171 keterampilan dalam 20 kategori. Tidak semua variasi istilah dan konteks dapat ditangkap dengan sempurna.
6. Premi keterampilan ditafsirkan sebagai asosiasi statistik setelah pengendalian variabel yang tersedia, bukan sebagai hubungan sebab-akibat.
7. Data uji RQ4 dari MotherDuck memiliki karakteristik dan kelengkapan kolom yang berbeda dari data utama. Hasil pengujiannya memiliki batasan tersendiri dan tidak digunakan untuk melatih model utama.
8. Hasil penelitian tidak dapat langsung digeneralisasikan ke pasar kerja Indonesia karena data utama berasal dari Amerika Serikat dan menggunakan mata uang USD.

## 1.7 Tinjauan Pustaka

### 1.7.1 Analisis Pasar Kerja Berbasis Iklan Lowongan

Iklan lowongan daring menyediakan informasi mengenai jabatan, keterampilan, tugas, lokasi, dan karakteristik pekerjaan. Informasi tersebut dapat dimanfaatkan untuk menganalisis kebutuhan pasar kerja, tetapi sebagian besar deskripsi disajikan sebagai teks tidak terstruktur. Dixon *et al.* mengolah lebih dari 42 juta iklan pekerjaan untuk membangun hubungan antara kode pekerjaan, judul, dan keterampilan. Penelitian tersebut juga menekankan bahwa jumlah iklan pekerjaan merupakan proksi yang tidak sempurna untuk jumlah lowongan aktual di pasar kerja [7]. Dengan demikian, hasil analisis berbasis iklan pekerjaan perlu ditafsirkan sesuai cakupan dan proses pengumpulan datanya.

Rahhal *et al.* meninjau 101 penelitian mengenai analisis pasar kerja berbasis *data science*. Kajian tersebut mengidentifikasi penggunaan beragam sumber data dan teknik, termasuk NLP untuk identifikasi keterampilan dan normalisasi judul pekerjaan [6]. Literatur ini mendukung penggunaan teknik pengolahan teks untuk mengekstraksi informasi dari deskripsi pekerjaan.

### 1.7.2 Prediksi Gaji dari Karakteristik Pekerjaan

Prediksi gaji dapat dirumuskan sebagai permasalahan regresi, yaitu memperkirakan nilai gaji berdasarkan karakteristik suatu lowongan. Ather *et al.* menganalisis pasar kerja AI/ML di Amerika Serikat dan membandingkan beberapa model regresi untuk estimasi gaji berdasarkan atribut pekerjaan [1]. Rahman *et al.* mengembangkan sistem prediksi judul pekerjaan dan rekomendasi untuk profesional TI yang juga menyertakan estimasi rentang gaji berdasarkan pengetahuan, kebutuhan, deskripsi pekerjaan, dan pengalaman [2]. Kedua penelitian tersebut menunjukkan pemanfaatan informasi pekerjaan untuk mendukung sistem analisis dan rekomendasi karier.

Informasi tabular dan teks memiliki karakteristik berbeda. Fitur tabular biasanya mempunyai struktur kolom yang konsisten, sedangkan teks memuat konteks yang lebih kaya tetapi dimensinya tinggi dan tidak terstruktur. Shwartz-Ziv dan Armon membahas bahwa model *tree ensemble* seperti XGBoost tetap merupakan pendekatan kuat untuk banyak permasalahan data tabular, sehingga pemilihan algoritma sebaiknya didasarkan pada karakteristik data dan evaluasi empiris [9]. Dalam penelitian ini, pendekatan teks diubah menjadi representasi numerik TF-IDF, sedangkan fitur tabular kategorikal direpresentasikan menggunakan *one-hot encoding*. Kedua blok fitur kemudian dapat dievaluasi secara terpisah atau digabungkan.

### 1.7.3 Ekstraksi Keterampilan dan Analisis Premi Gaji

Keterampilan yang disyaratkan perusahaan sering dinyatakan melalui kata kunci atau frasa dalam deskripsi pekerjaan. Salah satu pendekatan untuk menemukannya adalah metode berbasis kamus (*dictionary-based word counting*), yaitu mencocokkan teks dengan daftar istilah yang telah didefinisikan. Ao *et al.* membandingkan metode penghitungan kata berbasis kamus dengan beberapa metode *topic modeling* untuk mengekstraksi keterampilan dari iklan pekerjaan. Penelitian tersebut menggunakan regresi upah dan variasi upah yang dapat dijelaskan sebagai salah satu cara untuk membandingkan metode ekstraksi [3]. Pendekatan berbasis kamus lebih mudah ditafsirkan, tetapi hasilnya bergantung pada kelengkapan kamus, variasi istilah, dan ketepatan aturan pencocokan.

Analisis premi gaji mengukur perbedaan kompensasi yang berasosiasi dengan keberadaan keterampilan tertentu. Stephany dan Teutloff menunjukkan bahwa nilai ekonomi suatu keterampilan juga bergantung pada komplementaritasnya dengan keterampilan lain; dalam penelitian mereka, keterampilan AI memiliki nilai yang tinggi karena kombinasi dan komplementaritas keterampilan [4]. Bone *et al.* menganalisis jutaan iklan pekerjaan di Inggris dan menemukan indikasi meningkatnya perekrutan berbasis keterampilan untuk pekerjaan AI serta adanya premi upah terkait keterampilan AI dalam konteks penelitian mereka [5]. Kedua studi tersebut menjadi landasan untuk mengkaji hubungan antara skill dan gaji, sekaligus mengingatkan bahwa nilai suatu skill dapat bergantung pada konteks pekerjaan dan kombinasi kompetensi.

### 1.7.4 Validitas Evaluasi dan Pencegahan *Data Leakage*

Evaluasi model harus merepresentasikan kondisi ketika model digunakan pada data yang belum pernah dilihat. Kapoor dan Narayanan menjelaskan bahwa *data leakage* dapat menghasilkan estimasi kinerja yang terlalu optimistis dan mengganggu reproduktibilitas hasil penelitian berbasis machine learning [8]. Dalam konteks prediksi gaji, kebocoran dapat terjadi apabila model menggunakan variabel yang baru tersedia setelah lowongan dipublikasikan atau membaca nominal gaji yang tertulis langsung di dalam deskripsi.

Untuk mengurangi risiko tersebut, penelitian ini mengecualikan variabel yang berpotensi membocorkan target, melakukan *salary masking* pada teks, serta membagi data latih dan uji berdasarkan perusahaan. Transformasi yang dipelajari dari data, seperti TF-IDF dan encoding, dipasang pada bagian data latih dalam setiap fold validasi silang.

## 1.8 Penelitian Terdahulu

**Tabel 1.1** Penelitian terdahulu

| No. | Peneliti dan tahun | Fokus penelitian | Relevansi terhadap penelitian ini |
|---|---|---|---|
| [1] | Ather *et al.* (2024), IEEE | Tren, kebutuhan skill, persebaran pekerjaan, dan prediksi gaji AI/ML di Amerika Serikat | Landasan utama analisis pasar kerja dan prediksi gaji dari iklan pekerjaan |
| [2] | Rahman *et al.* (2023), IEEE | Prediksi judul pekerjaan, rekomendasi, dan estimasi rentang gaji untuk profesional TI | Mendukung pemanfaatan teks pekerjaan dan pengalaman untuk sistem rekomendasi/estimasi |
| [3] | Ao *et al.* (2023), *Information Processing & Management* | Perbandingan metode ekstraksi skill dari iklan dan penggunaannya dalam regresi upah | Landasan metode kamus skill dan regresi untuk analisis premi |
| [4] | Stephany dan Teutloff (2024), *Research Policy* | Nilai ekonomi skill dan komplementaritas antar-keterampilan | Landasan bahwa premi skill dapat dipengaruhi oleh kombinasi kompetensi |
| [5] | Bone *et al.* (2025), *Technological Forecasting and Social Change* | Perekrutan berbasis skill dan premi upah AI/green jobs di Inggris | Bukti empiris terkini tentang nilai skill AI dalam pasar kerja |
| [6] | Rahhal *et al.* (2024), *Expert Systems with Applications* | Survei teknik *data science* untuk analisis pasar kerja | Landasan umum pemanfaatan NLP dan analitik data lowongan |
| [7] | Dixon *et al.* (2023), *Patterns* | Pemodelan okupasi dan skill dari 42 juta iklan pekerjaan tidak terstruktur | Landasan pengolahan teks lowongan berskala besar |
| [8] | Kapoor dan Narayanan (2023), *Patterns* | Kebocoran data dan reproduktibilitas penelitian machine learning | Landasan pencegahan *data leakage* dalam evaluasi model |
| [9] | Shwartz-Ziv dan Armon (2022), *Information Fusion* | Evaluasi model deep learning dan *tree ensemble* pada data tabular | Landasan pemilihan model sesuai karakteristik fitur tabular |

## 1.9 Posisi dan Kontribusi Penelitian

Penelitian terdahulu telah membahas prediksi gaji, ekstraksi skill, dan analisis iklan pekerjaan dari sudut pandang yang berbeda. Ather *et al.* [1] berfokus pada pasar kerja AI/ML, sedangkan penelitian Ao *et al.* [3] secara khusus membandingkan metode ekstraksi skill dan menghubungkannya dengan variasi upah. Penelitian Stephany dan Teutloff [4] serta Bone *et al.* [5] menunjukkan pentingnya hubungan antara keterampilan dan nilai ekonomi tenaga kerja.

Penelitian ini mengadaptasi landasan tersebut pada dataset lowongan LinkedIn yang mencakup berbagai jenis pekerjaan di Amerika Serikat. Kontribusinya terletak pada rangkaian analisis yang saling melengkapi: (1) membandingkan fitur teks, tabular, dan fusi untuk prediksi gaji; (2) mengestimasi asosiasi premi skill dengan kontrol karakteristik pekerjaan dan koreksi pengujian berganda; (3) mengeksplorasi kelompok profesi berdasarkan kemiripan teks; dan (4) menguji generalisasi pada data lowongan bidang data yang lebih baru. Penelitian ini bukan reproduksi langsung eksperimen Ather *et al.* karena sumber data, cakupan profesi, rancangan eksperimen, dan metode yang digunakan berbeda.

Khusus pada RQ2, pendekatan penelitian ini menggunakan kamus regex yang disusun untuk dataset dan regresi OLS pada log-gaji. Dengan demikian, hasil yang diperoleh merupakan asosiasi bersyarat pada variabel kontrol yang tersedia. Penelitian ini tidak mengestimasi efek kausal dari pelatihan atau penguasaan skill terhadap gaji, serta tidak menguji komplementaritas pasangan skill secara eksplisit.

## 1.10 Sistematika Penulisan

Laporan penelitian disusun dalam beberapa bab. Bab I memuat pendahuluan dan tinjauan pustaka yang menjelaskan latar belakang, rumusan masalah, tujuan, manfaat, batasan, serta penelitian terdahulu. Bab II menjelaskan sumber data, struktur dataset, proses pembersihan, dan hasil EDA. Bab III membahas metodologi dan hasil RQ1 mengenai kontribusi fitur teks, tabular, dan fusi terhadap prediksi gaji. Bab IV membahas RQ2 mengenai ekstraksi keterampilan dan estimasi premi gaji. Bab V membahas RQ3 mengenai klaster profesi dan perbedaan distribusi gaji. Bab VI membahas RQ4 mengenai pengujian generalisasi pada data lebih baru dan negara lain. Bab VII menjelaskan aplikasi estimasi gaji "Gaji Wajar" yang dibangun dari hasil penelitian. Bab VIII memuat kesimpulan dan saran.

## Daftar Pustaka

[1] D. Ather, G. Singh, N. Chaudhary, P. Verma, R. Kler, and A. Gupta, “Analyzing Trends, Skills Demand, and Salary Prediction in the AI and ML Job Market,” in *Proc. 2024 International Conference on Intelligent & Innovative Practices in Engineering & Management (IIPEM)*, IEEE, 2024, doi: [10.1109/IIPEM62726.2024.10925738](https://doi.org/10.1109/IIPEM62726.2024.10925738).

[2] S. Rahman, K. Habiba, S. Roy, and F. N. Nur, “Job Title Prediction and Recommendation System for IT Professionals,” in *Proc. 5th International Conference on Sustainable Technologies for Industry 5.0 (STI)*, IEEE, 2023, doi: [10.1109/STI59863.2023.10464457](https://doi.org/10.1109/STI59863.2023.10464457).

[3] Z. Ao, G. Horváth, C. Sheng, Y. Song, and Y. Sun, “Skill requirements in job advertisements: A comparison of skill-categorization methods based on wage regressions,” *Information Processing & Management*, vol. 60, no. 2, Art. no. 103185, 2023, doi: [10.1016/j.ipm.2022.103185](https://doi.org/10.1016/j.ipm.2022.103185).

[4] F. Stephany and O. Teutloff, “What is the price of a skill? The value of complementarity,” *Research Policy*, vol. 53, no. 1, Art. no. 104898, 2024, doi: [10.1016/j.respol.2023.104898](https://doi.org/10.1016/j.respol.2023.104898).

[5] M. Bone, E. González Ehlinger, and F. Stephany, “Skills or degree? The rise of skill-based hiring for AI and green jobs,” *Technological Forecasting and Social Change*, vol. 214, Art. no. 124042, 2025, doi: [10.1016/j.techfore.2025.124042](https://doi.org/10.1016/j.techfore.2025.124042).

[6] I. Rahhal, I. Kassou, and M. Ghogho, “Data science for job market analysis: A survey on applications and techniques,” *Expert Systems with Applications*, vol. 251, Art. no. 124101, 2024, doi: [10.1016/j.eswa.2024.124101](https://doi.org/10.1016/j.eswa.2024.124101).

[7] N. Dixon *et al*., “Occupational models from 42 million unstructured job postings,” *Patterns*, vol. 4, Art. no. 100757, 2023, doi: [10.1016/j.patter.2023.100757](https://doi.org/10.1016/j.patter.2023.100757).

[8] S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804).

[9] R. Shwartz-Ziv and A. Armon, “Tabular data: Deep learning is not all you need,” *Information Fusion*, vol. 81, pp. 84–90, 2022, doi: [10.1016/j.inffus.2021.11.011](https://doi.org/10.1016/j.inffus.2021.11.011).

### Sumber Dataset

[D1] arshkon, “LinkedIn Job Postings (2023–2024),” Kaggle, 2024. [Online]. Available: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings.

[D2] MotherDuck, “Job Postings” sample dataset, 2025–2026. [Online]. Available: https://motherduck.com/docs/getting-started/sample-data-queries/job-postings/.
