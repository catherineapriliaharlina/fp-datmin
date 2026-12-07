# Kerangka Laporan

Draf tiap bab ada di `docs/draf/`. Pemilik bab **menulis ulang dengan bahasanya sendiri**, lalu semua bab disatukan dan formatnya disamakan.
Jika dosen melarang bantuan AI dalam penulisan, pakai draf hanya sebagai daftar poin dan tulis kalimatnya sendiri.

**Versi laporan (prosa) yang sudah jadi** ada di `docs/laporan/`: Bab 2, Bab 6, Bab 7 (bagian Rayyan, 7 Des). Tangkapan layar aplikasi untuk Bab 7 ada di `results/app/`. URL aplikasi di Bab 7.1 diisi setelah deploy.

| Bab | Judul | Pemilik | Draf | Tabel/grafik |
|---|---|---|---|---|
| 1 | Pendahuluan (latar, rumusan masalah RQ1–RQ4, tujuan, manfaat, batasan) + tinjauan pustaka | Bersama | `bab1_pendahuluan.md` | — |
| 2 | Data & pembersihan (sumber, alur pembersihan, EDA, data uji RQ4) | Rayyan | `bab2_data.md` | Tabel alur data; `results/eda/fig_sebaran_gaji.png`, `fig_gaji_senioritas.png`, `fig_gaji_state.png`; tabel bias seleksi (notebook 03) |
| 3 | Metodologi (aturan anti-kebocoran, split, fitur, model, evaluasi) | Catherine & Fauzan | `bab3_metode.md` | Diagram alur (opsional) |
| 4 | Hasil RQ1: ablation teks vs tabular vs fusi | Catherine & Fauzan | `bab4_rq1.md` | `results/rq1/fig_ablation.png`; tabel `test_table.csv`, `bootstrap_delta.csv`, `per_group.csv` |
| 5 | Hasil RQ2 & RQ3: premi skill & cluster peran | Catherine & Fauzan | `bab5_rq2_rq3.md` | `results/rq2/fig_top_skill.png`, `results/rq3/fig_cluster_box.png`; tabel premi & cluster |
| 6 | Hasil RQ4: uji generalisasi 2025–2026 & Inggris | Rayyan | `bab6_rq4.md` | `results/rq4/fig_rq4.png`; tabel `rq4_table.csv`, `rq4_drift.csv`; presisi ekstraksi |
| 7 | Aplikasi Streamlit | Rayyan | `bab7_aplikasi.md` | Tangkapan layar aplikasi |
| 8 | Kesimpulan, keterbatasan, saran | Bersama | `bab8_kesimpulan.md` | — |
| — | Daftar pustaka | Bersama | `docs/PRESENTASI_PROGRES.md` poin 11 | — |

## Aturan penulisan
- **Angka** selalu dari `results/` (jangan diketik ulang dari ingatan). Format Indonesia: 22.427; 17,6%.
- **Sitasi** hanya dari `referensi.bib`. Metadatanya sudah diverifikasi, tetapi **isi paper belum dibaca**. Jadi:
  - Sebelum menulis klaim tentang isi sebuah paper, baca minimal abstraknya.
  - Kalimat bertanda **[CEK ABSTRAK]** di draf wajib dicek dulu.
- Tulis "berasosiasi dengan", bukan "menyebabkan", untuk RQ2/RQ3.
- Setiap grafik diberi nomor, judul, dan satu kalimat bacaan di bawahnya.
- Keterbatasan ditulis jujur:
  - data hanya AS;
  - hanya lowongan bergaji (29%);
  - konversi per jam × 2.080;
  - label RQ4 dari ekstraksi teks (presisi ±94%).

## Presentasi
Pembagian pembicara disepakati bersama sebelum presentasi. Setiap anggota membawakan bagian yang ia pegang dan siap menjawab pertanyaan tentang bagian itu.
