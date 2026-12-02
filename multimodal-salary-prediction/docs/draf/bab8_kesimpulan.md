# Bab 8 — Kesimpulan, keterbatasan, saran (DRAF, pemilik: bersama)

## 8.1 Kesimpulan
1. **RQ1:** Fusi teks + tabular menghasilkan prediksi gaji paling akurat:
   - Ridge: MAE $22.427, MdAPE 17,6% pada lowongan dari perusahaan yang belum pernah dilihat;
   - keunggulannya atas teks saja signifikan (−$704, CI 95% [−1.070; −341]) tetapi kecil;
   - sumbangan utama berasal dari teks, yang menurunkan MAE ±27% dibanding tabular saja.
2. **RQ2:** 77 dari 166 skill berasosiasi signifikan dengan gaji setelah dikontrol:
   - **premi positif:** kualifikasi profesional dan lisensi (litigasi, PE, PhD, MBA), AI/ML, dan pemrograman sistem;
   - **premi negatif:** skill pekerjaan layanan dan entry-level;
   - premi terkontrol jauh lebih kecil daripada selisih mentahnya (mis. machine learning +12% vs +101%).
3. **RQ3:** 17 kelompok peran dari teks memiliki gaji yang sangat berbeda (ε² = 0,40), dari median $42.640 (ritel) hingga $137.500 (bisnis & analitik). Kelompok peran menambah R² log-gaji dari 0,28 menjadi 0,51 di atas senioritas dan state.
4. **RQ4:** Error relatif model teks bertahan pada lowongan bidang data AS 2025–2026:
   - MdAPE 17,5% vs 18,0% di 2024;
   - urutan gaji tetap terbaca (ρ 0,74; Inggris 0,71);
   - ada drift kecil yang signifikan di dalam 2025–2026 (bias +2,3 poin, ρ −0,016).
5. **Metodologis:** evaluasi bebas kebocoran mengubah kesimpulan:
   - rancangan awal (MAE $21.907) tampak lebih baik hanya karena memakai views/applies, split acak, dan angka gaji di teks;
   - pada RQ4, kualitas label data uji (ekstraksi gaji yang divalidasi) mengubah kesimpulan dari "akurasi turun" menjadi "akurasi relatif bertahan".

## 8.2 Keterbatasan
- Data latih hanya AS, ±4 minggu (Maret–April 2024), dan hanya 29% lowongan yang mencantumkan gaji (bias seleksi).
- Gaji per jam disetahunkan ×2.080 (asumsi full-time).
- Kamus skill berbasis kata kunci bisa salah tangkap; premi skill bersifat asosiasi.
- Data uji RQ4 hanya bidang data, dengan label dari ekstraksi teks (presisi ±94%), dan berasal dari sumber yang berbeda.
- Model sengaja ringan (CPU only); embedding/transformer tidak diuji.

## 8.3 Saran
- Uji embedding kalimat (mis. MiniLM) sebagai pengganti TF-IDF pada set Teks/Fusi.
- Perluas RQ4 ke bidang selain data, bila tersedia korpus lowongan bergaji yang lebih baru.
- Kalibrasi ulang model secara berkala (mis. tiap 6 bulan) karena ada tanda drift.
- Model kuantil langsung (bukan kuantil residual) untuk rentang prediksi per kelompok.
