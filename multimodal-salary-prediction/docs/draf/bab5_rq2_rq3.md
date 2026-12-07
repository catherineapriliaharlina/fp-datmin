# Bab 5 — Hasil RQ2 (premi skill) & RQ3 (cluster peran) (DRAF, pemilik: Catherine & Fauzan)

> Angka dari `results/rq2/` dan `results/rq3/`. Jika kamus skill atau nama cluster dikoreksi, skripnya dijalankan ulang, dan angka di bab ini perlu disesuaikan.

## 5.1 RQ2 — Metode singkat
- **Kamus skill:** 171 skill/kualifikasi dalam 19 kategori (pemrograman, data & AI, cloud, kesehatan, sertifikasi, pendidikan, soft skill, …), dicari di judul + deskripsi dengan pola teks (`config/skills.csv`). Kamus disusun sendiri karena kolom skill bawaan dataset hanya 35 kategori kasar. 93,8% lowongan memuat minimal satu skill dari kamus.
- **Model:** regresi OLS pada log(gaji) untuk seluruh 34.013 lowongan, dengan flag skill dan kontrol:
  - senioritas, state, industri (30 terbanyak, sisanya "Other");
  - tipe kerja, pay_period, ukuran perusahaan.
- **Premi:** exp(β) − 1, dengan CI 95%.
- **Inferensi:**
  - standard error robust **cluster per perusahaan**;
  - koreksi **FDR Benjamini–Hochberg** untuk 166 skill yang diuji;
  - hanya skill dengan support ≥ 50 lowongan yang diuji.
- Hasil dibaca sebagai **asosiasi**, bukan sebab.

## 5.2 RQ2 — Hasil
- **77 dari 166** skill signifikan setelah FDR 5%: 53 berpremi positif, 24 negatif.
- R² log-gaji naik dari 0,487 (kontrol saja) menjadi 0,580 (kontrol + skill).
- **Premi positif tertinggi** (Gambar `fig_top_skill.png`):

  | Skill | Premi | CI 95% |
  |---|---|---|
  | Litigasi | +24,6% | [19,1; 30,4] |
  | Lisensi PE (Professional Engineer) | +20,0% | [14,8; 25,5] |
  | Gelar S3 | +19,6% | [15,6; 23,7] |
  | BLS | +16,7% | [10,0; 23,7] |
  | C++ | +16,3% | [10,8; 22,1] |
  | ACLS | +15,6% | [7,0; 24,9] |
  | MBA | +14,3% | [9,2; 19,6] |
  | Deep learning | +14,0% | [4,5; 24,5] |
  | PLC | +13,2% | [8,6; 18,0] |
  | React | +13,2% | [7,6; 19,0] |
  | Machine learning | +12,6% | [7,1; 18,4] |
  | Figma | +11,7% | [6,1; 17,5] |

- **Perbaikan kamus (7 Des):** pola *Generative AI / LLM* semula ikut menangkap "LLM" sebagai gelar hukum *Master of Laws* (44 iklan hukum/pajak). Setelah pola diperketat, premi turun dari +15,1% menjadi +10,5% [3,0; 18,4], n = 211; skill lain berubah ≤ 1,2 poin dan jumlah skill signifikan tetap 77.
- **Premi negatif:**

  | Skill | Premi |
  |---|---|
  | Phlebotomy | −21,8% |
  | BCBA | −19,9% |
  | CNA | −19,2% |
  | Kasir | −16,6% |
  | Medical coding | −14,4% |
  | Customer service | −13,9% |
  | HubSpot | −11,7% |
  | Forklift | −10,0% |
  | Media sosial | −8,9% |
  | Bilingual / Spanyol | −8,6% |

- **Bidang data & teknologi:**
  - AWS +8,0%, Python +7,4%, Java +6,5%, SQL +3,6%;
  - alat BI seperti Tableau (−1,9%) dan Power BI (+0,2%) tidak signifikan.
- **Soft skill & pendidikan:**
  - Kepemimpinan +7,0% dan Presentasi +5,3%;
  - Teliti −5,5% dan Multitasking −6,4%;
  - Gelar S1 +2,4%, MBA +14,3%, S3 +19,6%.

## 5.3 RQ2 — Pembahasan
- **Kontrol mengubah gambaran secara besar.** Selisih median mentah lowongan yang menyebut *machine learning* +101%, tetapi premi terkontrolnya +13%. Sebagian besar "nilai" skill datang dari jenis pekerjaan, senioritas, dan lokasi tempat skill itu diminta.
- **Pola premi positif:** kualifikasi profesional & lisensi (litigasi, PE, PhD, MBA), AI/ML, dan pemrograman sistem (C++).
- **Pola premi negatif:** skill pekerjaan layanan, entry-level, atau administratif (kasir, customer service, forklift, multitasking).
- **Contoh perlu hati-hati:**
  - BCBA kemungkinan sering muncul sebagai "diawasi oleh BCBA" di lowongan *behavior technician*, bukan sebagai syarat (lihat hasil cek kamus);
  - BLS/ACLS bernilai positif karena membedakan peran klinis dari non-klinis di industri kesehatan.
- **Kaitan dengan literatur:** sejalan dengan pendekatan regresi upah pada skill dari iklan lowongan (Ao dkk., 2023) dan kajian permintaan skill AI (Alekseeva dkk., 2021) **[CEK ABSTRAK sebelum menulis perbandingan]**.
- **Keterbatasan:**
  - kamus berbasis kata kunci bisa salah tangkap;
  - skill yang sering muncul bersamaan saling berbagi efek (koefisien = efek tambahan saat skill lain tetap);
  - data hanya AS, April 2024.

## 5.4 RQ3 — Metode singkat
- **Teks clustering** = judul (bobot 3×) + deskripsi setelah dua jenis kalimat dibuang:
  - kalimat template, yaitu yang identik di ≥ 5 lowongan (16.947 kalimat unik dibuang);
  - kalimat EEO/anti-diskriminasi.
- **Pipeline:** TF-IDF (10.000 fitur, 1–2 kata) → TruncatedSVD 100 dimensi → normalisasi → KMeans.
- **Pemilihan k:** silhouette pada sampel 5.000 lowongan untuk k = 8–20 → **k = 17** (silhouette 0,076). Gaji tidak dipakai saat clustering.
- **Uji:** Kruskal–Wallis + ε², ditambah perbandingan R² regresi log-gaji (senioritas + state) dengan/tanpa cluster.
- **Penamaan:** dari 12 kata khas, 5 judul tersering, dan 3 industri tersering per cluster; diperiksa manual.

## 5.5 RQ3 — Hasil
Gambar `fig_cluster_box.png`.

| Cluster | n | Median gaji |
|---|---|---|
| Bisnis, analitik & produk | 3.811 | $137.500 |
| Software & IT/cloud | 2.829 | $135.200 |
| Hukum | 758 | $122.500 |
| Konstruksi & manajemen proyek | 1.314 | $112.500 |
| Teknik (elektro, mesin, manufaktur) | 1.548 | $107.500 |
| Perawat (RN) | 1.121 | $97.500 |
| Akuntansi & keuangan | 1.970 | $91.760 |
| Pemasaran & kreatif | 1.498 | $84.675 |
| Sales & business development | 2.477 | $80.000 |
| SDM, kepatuhan & administrasi umum | 4.737 | $73.000 |
| Kesehatan klinis & terapi | 2.493 | $71.890 |
| Teknisi & pemeliharaan | 1.495 | $61.360 |
| Pendidikan & guru | 880 | $60.000 |
| Administrasi & asisten eksekutif | 869 | $55.000 |
| Pekerjaan per jam level awal | 2.275 | $44.720 |
| Gudang & produksi | 2.097 | $44.408 |
| Ritel, toko & perhotelan | 1.841 | $42.640 |

- Kruskal–Wallis H = 13.779, p < 0,001; **ε² = 0,40** (efek besar).
- R² log-gaji: senioritas + state = 0,282 → ditambah cluster = **0,512**.

## 5.6 RQ3 — Pembahasan
- **Jawaban RQ3: ya.** Kelompok peran yang terbentuk hanya dari teks memiliki distribusi gaji yang sangat berbeda. Kelompok peran menjelaskan ±23 poin R² tambahan di atas senioritas dan lokasi, sehingga "jenis pekerjaan" adalah penentu gaji yang lebih kuat daripada senioritas yang tercatat. Ini sejalan dengan hasil RQ1: teks adalah sinyal terkuat.
- **Silhouette rendah (0,076)** wajar untuk teks berdimensi tinggi dengan peran yang saling tumpang tindih. Kegunaan cluster dinilai dari keterbacaan (kata khas konsisten) dan daya jelasnya untuk gaji.
- **Pembersihan template penting:** tanpa membuang kalimat template/EEO, beberapa cluster terbentuk dari template perusahaan atau agensi, bukan dari peran.
- **Kaitan dengan literatur:** Dixon dkk. (2023) membangun model okupasi dari lowongan tidak terstruktur dalam skala besar **[CEK ABSTRAK]**. Pendekatan kami versi sederhana yang dapat dijalankan dengan CPU.
- **Keterbatasan:**
  - dua cluster cukup campur ("Pekerjaan per jam level awal" dan "SDM, kepatuhan & administrasi umum");
  - KMeans memaksa tiap lowongan masuk satu cluster;
  - hasil bergantung pada k.
