# Bab 6 — Hasil RQ4: uji generalisasi ke 2025–2026 dan Inggris (DRAF, pemilik: Rayyan)

> Angka dari `results/rq4/`. Gambar: `results/rq4/fig_rq4.png`. Data uji dijelaskan di Bab 2.4.

## 6.1 Metode singkat
- **Model:** komponen teks dari model RQ1 (TF-IDF judul + deskripsi masked → Ridge, alpha = 3 dari CV RQ1), dilatih di 26.986 lowongan train LinkedIn April 2024. Varian kedua menambah state.
- **Kenapa bukan fusi penuh:** MotherDuck hanya punya judul, lokasi, dan deskripsi; tidak ada senioritas, industri, atau ukuran perusahaan.
- **Data uji:**
  - test LinkedIn 2024 (semua peran; peran data saja);
  - MotherDuck AS 2025–2026 peran data (29.928), total dan per periode;
  - MotherDuck Inggris (7.113, GBP).
- **Metrik:** MAE, MdAPE, R² log, Spearman ρ (apakah urutan gaji terbaca), dan bias median (median prediksi/aktual − 1; positif = prediksi terlalu tinggi).
- **Bootstrap 1.000×:** per perusahaan untuk LinkedIn, per baris untuk MotherDuck (tidak ada kolom perusahaan).
- **Untuk Inggris** hanya Spearman yang dihitung, karena model memprediksi USD untuk pasar AS, sedangkan labelnya GBP.

## 6.2 Hasil (model teks)
| Data uji | n | MAE | MdAPE [CI 95%] | Spearman ρ [CI] | Bias median [CI] | Median gaji aktual |
|---|---|---|---|---|---|---|
| LinkedIn 2024 test, semua peran | 7.027 | $23.131 | 18,1% [17,4; 18,9] | 0,863 [0,846; 0,876] | +1,7% | $83.200 |
| LinkedIn 2024 test, peran data | 557 | $27.793 | 18,0% [15,9; 20,0] | 0,757 [0,680; 0,810] | +0,5% | $105.000 |
| **MotherDuck AS 2025–26, peran data** | **29.928** | **$31.900** | **17,5% [17,3; 17,7]** | **0,737 [0,732; 0,743]** | **−0,4%** | **$142.000** |
| · 2025 H1 | 8.746 | $31.586 | 17,4% | 0,741 | −1,8% [−2,3; −1,1] | $142.288 |
| · 2025 H2 | 9.073 | $31.259 | 17,2% | 0,750 | −0,6% | $140.000 |
| · 2026 (Jan–Agu) | 12.109 | $32.609 | 17,8% | 0,726 | +0,6% [−0,1; 1,1] | $143.000 |
| MotherDuck Inggris (GBP), peran data | 7.113 | — | — | 0,707 [0,693; 0,720] | — | £65.000 |

Menambah state hanya mengubah sedikit (MdAPE AS 2025–26 17,2%; Spearman 0,746).

**Perubahan antarperiode** (`rq4_drift.csv`, model teks):

| Perbandingan | Metrik | Selisih | CI 95% |
|---|---|---|---|
| MotherDuck 2025–26 − LinkedIn 2024 (peran data) | MdAPE | −0,4 poin | [−2,6; 1,6] |
| MotherDuck 2025–26 − LinkedIn 2024 (peran data) | Spearman | −0,019 | [−0,073; 0,059] |
| 2026 − 2025 H1 | MdAPE | +0,45 poin | [−0,07; 0,94] |
| 2026 − 2025 H1 | Spearman | −0,016 | [−0,029; −0,001] |
| 2026 − 2025 H1 | Bias | +2,3 poin | [1,4; 3,1] |

## 6.3 Pembahasan
- **Error relatif bertahan.** Model yang dilatih pada lowongan April 2024 memiliki error relatif yang sama pada lowongan bidang data 2025–2026 (±17,5% vs ±18,0%; selisih tidak signifikan). Urutan gaji juga tetap terbaca (ρ 0,74 vs 0,76).
- **MAE dalam dolar naik** ($27,8k → $31,9k) terutama karena gaji lowongan di data uji lebih tinggi (median $142k vs $105k), bukan karena model memburuk secara relatif.
- **Bias median hampir nol.** Model tidak sistematis meremehkan gaji 2025–2026. Lowongan bidang data di MotherDuck tampaknya lebih banyak peran senior/teknis, dan teks deskripsinya "terbaca" oleh model sebagai peran bergaji tinggi.
  - Artinya, perbedaan median $142k vs $105k sebagian besar adalah **perbedaan komposisi lowongan**, bukan kenaikan gaji untuk peran yang sama.
  - Ini interpretasi, belum diuji langsung.
- **Ada tanda drift kecil di dalam 2025–2026:**
  - dari 2025 H1 ke 2026, bias naik +2,3 poin (signifikan) dan Spearman turun 0,016 (signifikan, kecil);
  - MdAPE naik 0,45 poin, tetapi belum signifikan.
  - **Hipotesis:** kata-kata yang pada 2024 menandai lowongan bergaji tinggi (mis. istilah AI/ML) makin umum di 2026, sehingga sinyalnya melemah.
- **Lintas negara:** di Inggris urutan gaji masih terbaca (ρ 0,71), sedikit lebih lemah dari AS. Pola "peran mana yang lebih mahal" sebagian besar berlaku lintas negara, tetapi nilai absolutnya tidak bisa dipakai karena beda mata uang dan pasar.
- **Koreksi terhadap uji awal:** uji awal (sebelum ekstraksi gaji diperbaiki) menunjukkan MdAPE naik 17% → 19%. Kenaikan itu ternyata sebagian besar berasal dari label yang terlalu rendah, karena ekstraktor v1 sering hanya mengambil batas bawah rentang. Setelah ekstraktor diperbaiki dan divalidasi (presisi ±94%), penurunan itu tidak terlihat. Ini contoh bahwa kualitas label data uji sama pentingnya dengan model.
- **Keterbatasan:**
  - hanya bidang data;
  - label dari ekstraksi teks (±6% salah);
  - sumber MotherDuck berbeda dari LinkedIn (efek waktu dan efek sumber bercampur; karena itu perbandingan antarperiode di dalam MotherDuck juga dilaporkan);
  - fusi penuh tidak bisa diuji.
