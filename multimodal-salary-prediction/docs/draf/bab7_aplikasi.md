# Bab 7 — Aplikasi Streamlit (DRAF, pemilik: Rayyan)

> Tambahkan tangkapan layar setelah aplikasi di-deploy. Kode: `app.py`.

## 7.1 Tujuan dan pengguna
Aplikasi mengubah model menjadi alat untuk memperkirakan gaji wajar sebuah lowongan beserta alasannya. Masalah yang dijawab: 71% lowongan tidak mencantumkan gaji.

| Pengguna | Manfaat |
|---|---|
| Pencari kerja | Perkiraan gaji lowongan yang tidak menyebut gaji; cek apakah tawaran wajar |
| Rekruter / HR | Patokan rentang gaji saat menulis lowongan |
| Mahasiswa | Melihat skill dan kelompok peran yang berasosiasi dengan gaji lebih tinggi |

## 7.2 Fitur
| # | Fitur | Cara kerja | Kaitan |
|---|---|---|---|
| 1 | Form input | Judul, deskripsi, senioritas, tipe kerja, state, remote, industri, ukuran perusahaan, satuan gaji. **Tanpa views/applies** | Aturan anti-kebocoran |
| 2 | Estimasi + rentang 80% | Model fusi Ridge (RQ1, alpha 3). Rentang dari kuantil 10%–90% error log out-of-fold di train; di test mencakup 81,2% gaji asli | RQ1 |
| 3 | "Kenapa angkanya segini?" | Kontribusi tiap kata/atribut = nilai fitur × koefisien Ridge; ditampilkan 8 penaik & 8 penurun | Interpretasi |
| 4 | Posisi di pasar | Histogram gaji lowongan sejenis (senioritas + state) di data latih + persentil estimasi | EDA |
| 5 | Cek tawaran | Angka tawaran dibandingkan dengan rentang: di bawah / di dalam / di atas | — |
| 6 | Simulasi skill | Skill terdeteksi di teks + premi terkontrol RQ2 (hanya yang signifikan); "bagaimana jika ditambah skill X" | RQ2 |
| 7 | Lowongan serupa | 5 lowongan dengan teks paling mirip (cosine pada vektor SVD RQ3) beserta gaji aslinya | RQ3 |
| 8 | Kelompok peran | Lowongan ditempatkan ke cluster RQ3; ditampilkan median & IQR gaji cluster | RQ3 |

Batasan selalu tampil di aplikasi:
- data AS, April 2024;
- USD, bukan pasar Indonesia;
- perkiraan pasar, bukan nasihat keputusan gaji perorangan;
- ringkasan hasil RQ4.

## 7.3 Teknis
- Model ringan (TF-IDF + Ridge, ±0,4 MB; model cluster ±9 MB), sehingga bisa di-deploy gratis di Streamlit Community Cloud.
- Versi library dikunci di `requirements.txt` agar model tersimpan bisa dibuka.
- Diuji otomatis dengan Streamlit AppTest: isi form → estimasi → tiga tab fitur tambahan → ubah pilihan skill, dan hasilnya tetap tampil.
- **Contoh uji** ("Senior Data Analyst", deskripsi dengan SQL, Python, Tableau, A/B testing):
  - estimasi $141.449, rentang $100.165–$200.542;
  - kelompok "Bisnis, analitik & produk";
  - lowongan serupa: Senior/Business Data Analyst $88k–$146k.
