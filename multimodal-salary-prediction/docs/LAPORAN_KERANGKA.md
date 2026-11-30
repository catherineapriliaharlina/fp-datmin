# Kerangka Laporan

Draf tiap bab ada di `docs/draf/`. Pemilik bab **menulis ulang dengan bahasanya sendiri**; Rayyan menyatukan dan menyamakan format.
Jika dosen melarang bantuan AI dalam penulisan, pakai draf hanya sebagai daftar poin dan tulis kalimatnya sendiri.

| Bab | Judul | Pemilik | Draf | Tabel/grafik |
|---|---|---|---|---|
| 1 | Pendahuluan (latar, rumusan masalah RQ1–RQ4, tujuan, manfaat, batasan) + tinjauan pustaka | Rayyan | `bab1_pendahuluan.md` | — |
| 2 | Data & pembersihan (sumber, alur pembersihan, EDA, data uji RQ4) | Rayyan | `bab2_data.md` | Tabel alur data; `results/eda/fig_sebaran_gaji.png`, `fig_gaji_senioritas.png`, `fig_gaji_state.png`; tabel bias seleksi (notebook 03) |
| 3 | Metodologi (aturan anti-kebocoran, split, fitur, model, evaluasi) | Anggota 2 | `bab3_metode.md` | Diagram alur (opsional) |
| 4 | Hasil RQ1: ablation teks vs tabular vs fusi | Anggota 2 | `bab4_rq1.md` | `results/rq1/fig_ablation.png`; tabel `test_table.csv`, `bootstrap_delta.csv`, `per_group.csv` |
| 5 | Hasil RQ2 & RQ3: premi skill & cluster peran | Anggota 3 | `bab5_rq2_rq3.md` | `results/rq2/fig_top_skill.png`, `results/rq3/fig_cluster_box.png`; tabel premi & cluster |
| 6 | Hasil RQ4: uji generalisasi 2025–2026 & Inggris | Rayyan | `bab6_rq4.md` | `results/rq4/fig_rq4.png`; tabel `rq4_table.csv`, `rq4_drift.csv`; presisi ekstraksi |
| 7 | Aplikasi Streamlit | Rayyan | `bab7_aplikasi.md` | Tangkapan layar aplikasi |
| 8 | Kesimpulan, keterbatasan, saran | Rayyan | `bab8_kesimpulan.md` | — |
| — | Daftar pustaka | Rayyan | `../../referensi.bib` (di folder proyek) | — |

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

## Pembagian presentasi (±12–15 menit)
| Bagian | Pembicara | Slide |
|---|---|---|
| Latar, data, kelemahan rancangan lama | Rayyan | 1–6 |
| Metode + hasil RQ1 | Anggota 2 | 7–11 |
| Hasil RQ2 + RQ3 | Anggota 3 | 12 (+ slide hasil baru) |
| RQ4, demo aplikasi, penutup | Rayyan | 13–15 |
