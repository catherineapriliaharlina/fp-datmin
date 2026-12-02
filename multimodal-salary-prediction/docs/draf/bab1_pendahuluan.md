# Bab 1 — Pendahuluan (DRAF, pemilik: bersama)

## 1.1 Latar belakang
- **Masalahnya:** gaji adalah informasi yang paling dicari pencari kerja, tetapi tidak selalu dicantumkan. Di dataset LinkedIn Job Postings (Kaggle, 123.849 lowongan AS, Maret–April 2024), hanya **29%** lowongan menyebut gaji. Pencari kerja jadi sulit menilai apakah sebuah lowongan atau tawaran wajar; perusahaan juga perlu patokan saat menyusun rentang gaji, terutama di state yang mewajibkan transparansi gaji.
- **Kenapa teks lowongan penting:** deskripsi lowongan memuat sinyal yang tidak ada di kolom terstruktur, yaitu tanggung jawab, skill yang diminta, tingkat keahlian, dan bidang. Atribut tabular (senioritas, lokasi, industri) memberi konteks pasar. Penelitian ini menguji apakah **gabungan (fusi) teks dan tabular** memperkirakan gaji lebih baik daripada masing-masing, dan apa yang bisa dipelajari dari teks tentang faktor penentu gaji.
- **Kenapa evaluasinya harus jujur:** model prediksi di data seperti ini mudah terlihat sangat akurat karena kebocoran data (data leakage), misalnya:
  - memakai jumlah views/applies yang baru ada setelah lowongan tayang;
  - angka gaji yang tertulis di deskripsi;
  - lowongan dari perusahaan yang sama di data latih dan uji.

  Kapoor & Narayanan (2023) membahas kebocoran sebagai salah satu sumber masalah reprodusibilitas di sains berbasis machine learning **[CEK ABSTRAK]**. Rancangan awal kelompok kami ternyata mengalami tiga kebocoran itu (lihat Bab 3).

## 1.2 Rumusan masalah
1. **RQ1:** Apakah fusi teks (judul + deskripsi) dan atribut tabular menghasilkan prediksi gaji yang lebih akurat daripada tabular saja atau teks saja?
2. **RQ2:** Skill/kualifikasi apa yang berasosiasi dengan premi gaji setelah senioritas, lokasi, industri, dan faktor lain dikontrol?
3. **RQ3:** Apakah kelompok (cluster) peran yang terbentuk dari teks lowongan memiliki distribusi gaji yang berbeda?
4. **RQ4:** Seberapa jauh akurasi model yang dilatih pada lowongan April 2024 bertahan ketika dipakai untuk lowongan 2025–2026 dan untuk negara lain (Inggris)?

## 1.3 Tujuan & manfaat
- Membangun model prediksi gaji yang **bebas kebocoran** dan mengukur sumbangan teks vs tabular secara adil.
- Mengukur premi skill secara terkontrol dan memetakan kelompok peran.
- Menguji apakah model masih berguna di data yang lebih baru (2025–2026).
- **Manfaat praktis:** aplikasi Streamlit untuk memperkirakan gaji wajar sebuah lowongan, lengkap dengan rentang, alasan prediksi, posisi di pasar, dan cek tawaran (Bab 7).

## 1.4 Batasan
- Data latih: lowongan **AS** yang mencantumkan gaji, tayang 24 Maret – 20 April 2024; gaji dinormalisasi ke USD per tahun ($15.000–$500.000).
- Gaji per jam disetahunkan dengan asumsi 2.080 jam (full-time).
- Data uji RQ4 hanya lowongan **bidang data** (analyst, data, BI, ML, …), dengan label gaji yang diekstraksi dari teks.
- Hasil RQ2/RQ3 bersifat asosiasi, bukan hubungan sebab-akibat.
- Komputasi hanya CPU, jadi model dipilih yang ringan (TF-IDF + Ridge/HistGradientBoosting).

## 1.5 Tinjauan pustaka singkat
> Semua sumber dari `referensi.bib` (metadata diverifikasi via Crossref). Kalimat bertanda [CEK ABSTRAK] harus dicocokkan dengan abstrak paper sebelum dipakai.

- **Prediksi gaji dengan machine learning:**
  - Ather dkk. (2024) menganalisis tren, permintaan skill, dan prediksi gaji di pasar kerja AI/ML **[CEK ABSTRAK]**.
  - Anderson dkk. (2024) memakai model regresi ensemble untuk prediksi gaji **[CEK ABSTRAK]**.
  - Haseeb dkk. (2024) memodelkan gaji bidang data science **[CEK ABSTRAK]**.
  - Agarwal dkk. (2026) membahas prediksi gaji lulusan baru yang dapat dijelaskan, dengan kuantifikasi ketidakpastian **[CEK ABSTRAK]**. Ini relevan dengan rentang prediksi dan penjelasan di aplikasi kami.
- **Skill di iklan lowongan dan premi gaji:**
  - Ao dkk. (2023) membandingkan metode pengelompokan skill dari iklan lowongan berdasarkan regresi upah **[CEK ABSTRAK]**. Pendekatan RQ2 kami (regresi log-gaji pada flag skill) sejalan dengan kerangka ini.
  - Alekseeva dkk. (2021) meneliti permintaan skill AI di pasar kerja **[CEK ABSTRAK]**.
  - Stephany & Teutloff (2024) membahas nilai skill dan efek komplementaritas **[CEK ABSTRAK]**.
  - Bone dkk. (2025) membahas perekrutan berbasis skill vs gelar untuk pekerjaan AI dan "hijau" **[CEK ABSTRAK]**.
  - Duan dkk. (2024) menganalisis set skill dan premi upah dengan analisis jaringan **[CEK ABSTRAK]**.
- **Teks lowongan untuk memetakan pekerjaan:**
  - Dixon dkk. (2023) membangun model okupasi dari 42 juta lowongan tidak terstruktur **[CEK ABSTRAK]**. Ini relevan dengan RQ3.
  - Rahman dkk. (2023) memprediksi judul pekerjaan untuk profesional TI **[CEK ABSTRAK]**.
  - Rahhal dkk. (2024) menyurvei penerapan data science untuk analisis pasar kerja **[CEK ABSTRAK]**.
- **Model untuk data tabular + teks:**
  - Shwartz-Ziv & Armon (2022) menunjukkan deep learning tidak selalu unggul di data tabular **[CEK ABSTRAK]**. Ini menjadi alasan kami memakai model klasik.
  - Shi dkk. (2021, arXiv, bukan IEEE/ScienceDirect) membuat benchmark AutoML multimodal untuk data tabular dengan kolom teks **[CEK ABSTRAK]**.
- **Posisi penelitian ini** (tulis 2–3 kalimat setelah membaca abstrak). Kontribusi kami adalah gabungan dari:
  1. ablation teks vs tabular vs fusi dengan evaluasi anti-kebocoran yang ketat (split per perusahaan, masking angka gaji, bootstrap);
  2. premi skill terkontrol dari kamus skill sendiri;
  3. uji generalisasi ke data 2025–2026 yang lebih baru dari data latih.
