# Panduan Anggota 3 — RQ2 (premi skill) & RQ3 (cluster peran)

File yang dikurasi: dua file CSV (bisa dibuka di Excel/Google Sheets) dan draf bab.

| Langkah | Waktu | Hasil |
|---|---|---|
| 1. Pahami tujuan & alasan metode (bagian A–B) | 1–2 jam | Paham |
| 2. Periksa kamus skill & nama cluster (bagian C) | ±1 jam | `config/skills.csv` & `config/cluster_labels.csv` disetujui/dikoreksi |
| 3. Tulis ulang draf bab RQ2 + RQ3 dengan bahasamu sendiri | 2–3 jam | `docs/draf/bab5_rq2_rq3.md` versi kamu |
| 4. Latihan tanya-jawab (bagian E) | 1 jam | Bisa menjawab tanpa melihat catatan |

Setelah koreksi masuk, skripnya dijalankan ulang (beberapa menit) dan angka di bab ikut diperbarui.

---

## A. Tujuan

**RQ2:** skill/kualifikasi apa yang berasosiasi dengan gaji lebih tinggi atau lebih rendah, **setelah** faktor lain dikontrol (senioritas, state, industri, tipe kerja, satuan gaji, ukuran perusahaan)?

**RQ3:** kalau lowongan dikelompokkan hanya dari isi teksnya, apakah kelompok-kelompok peran yang terbentuk punya gaji yang berbeda?

## B. Kenapa metodenya begini

### RQ2
| Keputusan | Alasan |
|---|---|
| **Kamus skill sendiri** (`config/skills.csv`, 171 skill, 19 kategori) | Kolom skill bawaan dataset hanya 35 kategori kasar (IT, Sales, …), terlalu umum. Kamus dicari di judul + deskripsi dengan pola teks (regex). |
| **Regresi OLS pada log(gaji)** dengan kontrol | Tanpa kontrol, skill tampak "bernilai" hanya karena muncul di pekerjaan yang memang mahal. Contoh: lowongan yang menyebut *machine learning* bergaji **+101%** lebih tinggi secara mentah, tapi setelah dikontrol premi-nya **+12%**. |
| **Premi = exp(β) − 1** | Karena target log, koefisien β dibaca sebagai persen. β = 0,114 → premi ≈ +12%. |
| **Standard error cluster per perusahaan** | Lowongan dari perusahaan yang sama mirip satu sama lain (tidak independen). Tanpa ini, CI terlalu sempit. |
| **Koreksi FDR (Benjamini–Hochberg)** | Kami menguji 166 skill sekaligus. Kalau tiap uji memakai p < 0,05, sekitar 8 skill akan "signifikan" hanya karena kebetulan. FDR mengendalikan proporsi temuan palsu. |
| **Support ≥ 50 lowongan** | Skill yang jarang muncul memberi estimasi yang tidak stabil. |
| **Asosiasi, bukan sebab** | Premi tidak berarti "belajar skill X menaikkan gaji X%". Yang benar: lowongan yang meminta skill X cenderung bergaji X% lebih tinggi dibanding lowongan sejenis yang tidak memintanya. |

### RQ3
| Keputusan | Alasan |
|---|---|
| **Teks clustering = judul (bobot 3×) + deskripsi tanpa kalimat template** | Kalimat yang identik di ≥ 5 lowongan (EEO/anti-diskriminasi, "apply via…", template agensi) dibuang. Tanpa ini, cluster terbentuk dari template, bukan dari peran. Ini sudah dicoba: tanpa pembersihan, muncul cluster "EEO" dan cluster "Jobot". |
| **TF-IDF → SVD 100 dimensi → KMeans** | TF-IDF mengubah teks jadi angka. SVD meringkasnya supaya KMeans bekerja lebih baik dan cepat. |
| **k dipilih dengan silhouette** (8–20 → k = 17) | Silhouette mengukur seberapa terpisah cluster. Nilainya rendah (0,076), wajar untuk teks yang perannya saling tumpang tindih. Karena itu nama cluster harus dicek manusia. |
| **Gaji tidak dipakai saat clustering** | Supaya uji "apakah cluster berbeda gajinya" tidak berputar-putar. |
| **Kruskal–Wallis + ε²** | Uji beda distribusi untuk banyak kelompok yang tidak mengasumsikan data normal (gaji miring). ε² = ukuran efek: seberapa besar perbedaannya, bukan hanya signifikan atau tidak. |

## C. Yang perlu kamu periksa

### C1. Kamus skill: `config/skills.csv` + `results/rq2/skill_contoh.csv`
`skill_contoh.csv` berisi 3 cuplikan teks per skill. Kata yang cocok diberi tanda `[[...]]`.

1. Untuk tiap skill, lihat cuplikannya: apakah benar yang dimaksud skill itu?
2. Kalau sering salah tangkap, di `skills.csv` isi kolom `catatan` (mis. "salah tangkap: 'leadership' sebagai audiens, bukan skill") atau set `aktif = 0` untuk membuangnya.
3. Kalau ada skill penting yang belum ada, tambahkan baris baru: isi `skill`, `kategori`, dan tulis contoh kata di `catatan`. Pola regex-nya lalu ditambahkan ke kamus.

Yang **sudah ketahuan perlu dicek** (contoh, bukan daftar lengkap):
- **BCBA** (premi −20%): banyak lowongan *behavior technician* menulis "diawasi oleh BCBA", jadi skill itu bukan syarat. Kemungkinan salah tangkap.
- **Kepemimpinan** ("leadership"): sering muncul sebagai "present to leadership" (audiens), bukan skill.
- **BLS** (+17%) & **ACLS** (+16%): sertifikat dasar tenaga medis. Premi positif kemungkinan karena membedakan lowongan klinis dari non-klinis di industri yang sama. Cukup dibahas, tidak perlu dibuang.
- **Komisi**, **Target penjualan**: ini sifat skema gaji, bukan skill. Keduanya tidak signifikan; pertimbangkan dibuang atau dibahas terpisah.

### C2. Nama cluster: `config/cluster_labels.csv` + `results/rq3/cluster_terms.csv`
`cluster_terms.csv` berisi 12 kata khas, 5 judul tersering, dan 3 industri tersering per cluster.

1. Baca kolom `nama_usulan` (usulan dari Claude) dan bandingkan dengan isi `cluster_terms.csv`.
2. Kalau setuju, kosongkan `nama_final` (usulan dipakai). Kalau tidak, tulis nama yang lebih tepat di `nama_final`, lalu isi `alasan`.
3. Perhatikan dua cluster yang paling campur:
   - **15 "Pekerjaan per jam level awal"**: campuran lowongan per jam bertemplate perusahaan besar/agensi;
   - **16 "SDM, kepatuhan & administrasi umum"**: cluster terbesar.

## D. Angka kunci

### RQ2 (`results/rq2/premi_skill.csv`, `model_info.json`)
- 166 skill diuji (support ≥ 50): **77 signifikan** setelah FDR 5%, 53 positif dan 24 negatif.
- R² log-gaji: kontrol saja 0,487 → kontrol + skill 0,580. Skill menambah daya jelas ±9 poin.
- **Premi positif tertinggi:**

  | Skill | Premi | CI 95% | n |
  |---|---|---|---|
  | Litigasi | +24,6% | [19,1; 30,4] | 569 |
  | Lisensi PE | +20,0% | [14,8; 25,5] | 200 |
  | Gelar S3 | +19,6% | [15,6; 23,7] | 818 |
  | BLS | +16,7% | [10,0; 23,7] | 950 |
  | C++ | +16,3% | [10,8; 22,1] | 421 |
  | ACLS | +15,6% | [7,0; 24,9] | 302 |
  | MBA | +14,3% | [9,2; 19,6] | 571 |
  | Deep learning | +14,0% | [4,5; 24,5] | 122 |
  | PLC | +13,2% | [8,6; 18,0] | 321 |
  | React | +13,2% | [7,6; 19,0] | 218 |
  | Machine learning | +12,6% | [7,1; 18,4] | 579 |
  | Figma | +11,7% | [6,1; 17,5] | 138 |

- **Perbaikan kamus (7 Des):** pola *Generative AI / LLM* semula ikut menangkap "LLM" sebagai gelar hukum *Master of Laws* (44 iklan hukum/pajak). Setelah pola diperketat, premi turun dari +15,1% menjadi +10,5% [3,0; 18,4], n = 211; skill lain berubah ≤ 1,2 poin dan jumlah skill signifikan tetap 77. Contoh pelajaran untuk kurasi kamus: singkatan bisa punya arti lain di bidang lain.
- **Premi negatif:**

  | Skill | Premi |
  |---|---|
  | Phlebotomy | −21,8% |
  | BCBA | −19,9% (cek salah tangkap) |
  | CNA | −19,2% |
  | Kasir | −16,6% |
  | Medical coding | −14,4% |
  | Customer service | −13,9% |
  | HubSpot | −11,7% |
  | Forklift | −10,0% |
  | Media sosial | −8,9% |
  | Bilingual / Spanyol | −8,6% |

- **Bidang data/teknologi:**
  - Python +7,3%, SQL +3,7%, AWS +7,9%;
  - Tableau −1,9% dan Power BI +0,2% (keduanya tidak signifikan).
  - Artinya, alat visualisasi BI tidak membawa premi setelah peran dikontrol, sedangkan skill AI/ML dan pemrograman sistem (C++) membawa premi.
- **Soft skill:**
  - Kepemimpinan +7,0% dan Presentasi +5,3%;
  - Teliti −5,5% dan Multitasking −6,4%.
  - Kata-kata seperti "multitasking" dan "attention to detail" lebih sering muncul di lowongan administratif/level awal.

### RQ3 (`results/rq3/cluster_salary.csv`, `kruskal.json`)
- 17 cluster. Kruskal–Wallis H = 13.779, p < 0,001, **ε² = 0,40 (efek besar)**.
- R² log-gaji dengan senioritas + state = 0,282, ditambah cluster menjadi 0,512. Cluster peran menjelaskan jauh lebih banyak variasi gaji daripada senioritas dan lokasi saja.
- **Median gaji tertinggi:**
  - Bisnis, analitik & produk: $137.500;
  - Software & IT/cloud: $135.200;
  - Hukum: $122.500;
  - Konstruksi & manajemen proyek: $112.500.
- **Median gaji terendah:**
  - Ritel, toko & perhotelan: $42.640;
  - Gudang & produksi: $44.408;
  - Pekerjaan per jam level awal: $44.720.

**Jawaban RQ2 (ringkas):** Ada skill yang konsisten berasosiasi dengan premi gaji setelah dikontrol:
- **positif:** kualifikasi profesional & lisensi (litigasi, PE, PhD, MBA), AI/ML, dan pemrograman sistem;
- **negatif:** skill pekerjaan layanan & entry-level (kasir, customer service, forklift).

Premi terkontrol jauh lebih kecil daripada selisih mentahnya, jadi sebagian besar "nilai" skill sebenarnya datang dari jenis pekerjaannya.

**Jawaban RQ3 (ringkas):** Ya. Cluster peran dari teks berbeda gajinya secara besar (ε² 0,40), dan menjelaskan variasi gaji jauh lebih banyak daripada senioritas + state.

## E. Latihan tanya-jawab

1. **Kenapa premi ML cuma 12% padahal selisih mentahnya 101%?** Lowongan ML kebanyakan peran teknologi senior di state mahal. Setelah senioritas, state, dan industri dikontrol, sisa yang bisa dikaitkan ke skill itu sendiri ±12%.
2. **Apakah belajar C++ pasti menaikkan gaji 16%?** Tidak. Ini asosiasi di data lowongan, bukan sebab. Bisa saja lowongan C++ kebetulan di jenis perusahaan tertentu yang tidak tertangkap oleh kontrol kami.
3. **Kenapa perlu koreksi FDR?** Karena 166 uji dilakukan sekaligus. Tanpa koreksi, beberapa skill akan tampak signifikan hanya karena kebetulan.
4. **Kenapa SE di-cluster per perusahaan?** Lowongan dari perusahaan yang sama tidak independen. Kalau dianggap independen, kepastian kami terlihat lebih tinggi dari seharusnya.
5. **Bagaimana kalian tahu pola skill tidak salah tangkap?** Tiap skill dicek lewat cuplikan teks (`skill_contoh.csv`). Skill yang sering salah tangkap dibuang atau polanya diperbaiki.
6. **Kenapa silhouette-nya rendah (0,076)? Bukankah itu berarti clustering-nya buruk?** Untuk teks berdimensi tinggi dengan peran yang saling tumpang tindih, silhouette memang rendah. Yang penting, cluster-nya bisa dibaca (kata khas & judul konsisten) dan berguna: menjelaskan 23 poin R² tambahan untuk gaji.
7. **Kenapa kalimat template dibuang?** Tanpa itu, KMeans mengelompokkan lowongan berdasarkan template perusahaan/agensi (mis. kalimat EEO), bukan berdasarkan perannya.
8. **Apa itu ε²?** Ukuran efek untuk Kruskal–Wallis: proporsi variasi peringkat gaji yang dijelaskan kelompok. 0,40 tergolong besar.
9. **Apa beda RQ2 dan RQ3?** RQ2 melihat skill satu per satu (setelah kontrol). RQ3 melihat profil peran secara utuh dari seluruh teks.
10. **Bagaimana hasil RQ2/RQ3 dipakai di aplikasi?** Tab "Simulasi skill" memakai premi RQ2 (hanya yang signifikan). Tab "Kelompok peran" menempatkan lowongan baru ke cluster RQ3 dan menunjukkan sebaran gaji cluster itu.
