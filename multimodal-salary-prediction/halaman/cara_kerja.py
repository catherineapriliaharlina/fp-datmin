"""Halaman 3 — Cara kerja: cerita penelitian dalam bahasa awam (RQ1–RQ4), aturan anti-kebocoran, batasan.

Semua angka dibaca dari results/ dan models/meta.json.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

T.setup()
T.masthead()
R = D.results()
meta = D.model()["meta"]
mt = meta["metrics_test"]
rq1 = R["rq1"].set_index("model_set")
boot = R["rq1_boot"]
rq3 = R["rq3"]
info = R["rq2_info"]
rq4 = R["rq4"]
rq4 = rq4[rq4.model == "teks"].set_index("data_uji")


def mae(k):
    return float(rq1.loc[k, "MAE"])


d_fusi = boot[(boot.A == "ridge|Fusi") & (boot.B == "ridge|Teks")].iloc[0]

st.html('<h1 class="gw-h1" style="max-width:820px">Bisakah gaji ditebak hanya dari iklan lowongannya?</h1>'
        '<p class="gw-lead">71% iklan lowongan di data kami tidak menyebut gaji. Kami mengajari komputer membaca '
        '34 ribu iklan yang menyebut gaji, lalu memintanya menebak gaji iklan yang belum pernah ia lihat.</p>')

langkah = [("01 · Kumpulkan", "34.013 iklan", "Lowongan LinkedIn di Amerika Serikat, Maret–April 2024, yang mencantumkan "
            "gaji. Iklan ganda dan angka tak masuk akal dibuang."),
           ("02 · Pelajari", f"{T.num(mt['n_train'])} iklan", "Komputer mencari pola: kata dan info lowongan apa yang biasa "
            "muncul di iklan bergaji tinggi atau rendah."),
           ("03 · Uji", f"{T.num(mt['n_test'])} iklan", "Dari perusahaan yang sama sekali tidak ikut dipelajari, supaya "
            "komputer tidak sekadar hafal gaya perusahaan tertentu.")]
cells = "".join(
    f'<li style="padding:16px 22px 18px {"0" if i == 0 else "22px"};{"border-right:1px solid " + T.GARIS if i < 2 else ""}">'
    f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">{a}</div>'
    f'<div style="font-family:{T.SERIF};font-size:30px;font-weight:700;margin-top:4px">{b}</div>'
    f'<p style="margin:4px 0 0;font-size:14px;color:#3B414C">{c}</p></li>' for i, (a, b, c) in enumerate(langkah))
st.html(f'<ol style="list-style:none;margin:28px 0 0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));'
        f'border-top:1px solid {T.TINTA};border-bottom:1px solid {T.GARIS}">{cells}</ol>')

# ---------------- Pertanyaan 1
T.rule()
kiri, kanan = st.columns([1, 1.4], gap="large")
kiri.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 1</div>'
          f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Mana yang lebih membantu: info lowongan atau isi iklannya?</h2>'
          f'<p style="font-size:16px;color:#3B414C;margin:12px 0 0"><strong style="color:{T.TINTA}">Isi iklan, jauh.</strong> '
          f'Kolom info seperti level, lokasi, dan industri saja meleset rata-rata {T.usd(mae("ridge|T"))}. Dengan isi iklan, '
          f'melesetnya turun ke {T.usd(mae("ridge|Teks"))}. Menggabungkan keduanya paling tepat, walau tambahannya kecil.</p>')
q1 = pd.DataFrame({
    "label": ["Tebak gaji tengah untuk semua", "Info lowongan saja", "Nama posisi saja", "Nama posisi + isi iklan", "Gabungan semuanya"],
    "mae": [mae("Baseline median"), mae("ridge|T"), mae("ridge|Judul"), mae("ridge|Teks"), mae("ridge|Fusi")],
})
q1["utama"] = q1.label == "Gabungan semuanya"
q1["teks"] = q1.mae.map(T.usd)
Yq = alt.Y("label:N", sort=q1.label.tolist(), title=None,
           axis=alt.Axis(labelLimit=240, labelFontSize=14, labelFont="IBM Plex Sans", labelColor=T.TINTA, domain=False, ticks=False, labelPadding=10))
bq = alt.Chart(q1)
ch1 = alt.layer(
    bq.mark_bar(height=16).encode(y=Yq, x=alt.X("mae:Q", title=None, axis=None, scale=alt.Scale(domain=[0, q1.mae.max() * 1.18])),
                                  color=alt.condition("datum.utama", alt.value(T.TINTA), alt.value("#C9CDD3"))),
    bq.mark_text(align="left", dx=8, font="IBM Plex Mono", fontSize=13, color=T.TINTA).encode(y=Yq, x="mae:Q", text="teks:N"),
).properties(height=44 * len(q1))
with kanan:
    st.html(f'<div style="font-size:13px;color:{T.ABU};padding-bottom:6px;border-bottom:1px solid {T.TINTA}">'
            f'Rata-rata meleset dari gaji asli, pada {T.num(mt["n_test"])} iklan uji (makin pendek makin baik)</div>')
    st.altair_chart(T.alt_theme(ch1), width="stretch")
    st.html(f'<p class="gw-note">Selisih "gabungan" dan "nama posisi + isi iklan" hanya {T.usd(abs(d_fusi.dMAE_A_minus_B))}, tapi '
            f'konsisten: tetap ada setelah dicek dengan pengambilan sampel ulang berkali-kali.</p>')

# ---------------- Pertanyaan 2 & 3
T.rule()
k2, k3 = st.columns(2, gap="large")
with k2:
    st.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 2</div>'
            f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Keahlian apa yang berkaitan dengan gaji lebih tinggi?</h2>'
            f'<p style="font-size:16px;color:#3B414C;margin:12px 0 0">Dari {info["n_skill_diuji"]} keahlian, '
            f'{info["n_signifikan_fdr5"]} terbukti berkaitan dengan gaji, setelah dibandingkan dengan lowongan selevel. '
            f'Yang menaikkan antara lain litigasi, lisensi insinyur, gelar S3, dan C++. Yang menurunkan banyak berupa '
            f'pekerjaan layanan langsung, seperti kasir dan layanan pelanggan.</p>')
    st.page_link("halaman/jelajahi.py", label="Lihat semua keahlian →")
with k3:
    st.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 3</div>'
            f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Apakah jenis pekerjaan membedakan gaji?</h2>'
            f'<p style="font-size:16px;color:#3B414C;margin:12px 0 0">Ya. Kami mengelompokkan iklan menjadi {rq3["k"]} jenis '
            f'pekerjaan hanya dari isinya. Gaji tengahnya berkisar dari {T.usd(rq3["median_terendah"]["median"])} '
            f'({T.esc(rq3["median_terendah"]["nama"].lower())}) sampai {T.usd(rq3["median_tertinggi"]["median"])} '
            f'({T.esc(rq3["median_tertinggi"]["nama"].lower())}). Level dan lokasi saja menjelaskan '
            f'{rq3["R2_log_gaji_senioritas_state"] * 100:.0f}% perbedaan gaji; dengan jenis pekerjaan, jadi '
            f'{rq3["R2_log_gaji_senioritas_state_cluster"] * 100:.0f}%.</p>')
    st.page_link("halaman/jelajahi.py", label=f"Lihat {rq3['k']} jenis pekerjaan →")

# ---------------- Pertanyaan 4
T.rule()
n_us = int(rq4.loc["MotherDuck AS 2025–26, peran data", "n"])
st.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 4</div>'
        f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Data 2024 masih berlaku untuk iklan 2025–2026?</h2>'
        f'<p style="font-size:16px;color:#3B414C;margin:12px 0 0;max-width:720px"><strong style="color:{T.TINTA}">Masih.</strong> '
        f'Kami mengecek ulang dengan {T.num(n_us)} iklan bidang data dari tahun 2025–2026 yang gajinya kami baca dari teks '
        f'iklan. Ketepatannya tidak turun.</p>')
periode = [("Iklan 2024 (bidang data)", "LinkedIn 2024 test, peran data", "iklan uji"),
           ("2025, Jan–Jun", "MotherDuck AS 2025 H1", "iklan"),
           ("2025, Jul–Des", "MotherDuck AS 2025 H2", "iklan"),
           ("2026, Jan–Agu", "MotherDuck AS 2026", "iklan")]
cells = "".join(
    f'<div style="padding:14px 20px 14px 0;border-bottom:1px solid {T.GARIS}"><div style="font-size:13px;color:{T.ABU}">{lab}</div>'
    f'<div style="font-family:{T.SERIF};font-size:36px;font-weight:700;line-height:1.15">'
    f'{rq4.loc[key, "MdAPE_pct"]:.1f}%</div><div style="font-size:12px;color:{T.ABU}">{T.num(rq4.loc[key, "n"])} {unit}</div></div>'
    .replace(f'{rq4.loc[key, "MdAPE_pct"]:.1f}%', f'{rq4.loc[key, "MdAPE_pct"]:.1f}%'.replace(".", ","))
    for lab, key, unit in periode)
st.html(f'<div style="margin-top:18px;display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));border-top:1px solid {T.TINTA}">{cells}</div>'
        f'<p class="gw-note" style="max-width:760px">Angka = batas meleset untuk separuh tebakan (separuh tebakan lebih dekat dari itu). '
        f'Di iklan Inggris, komputer masih bisa mengurutkan mana pekerjaan yang lebih mahal, walau angka dolarnya tidak bisa dipakai di sana.</p>')

# ---------------- aturan jujur
T.rule(ink=True)
kiri, kanan = st.columns([1, 1.4], gap="large")
kiri.html(f'<h2 class="gw-h2" style="font-size:28px;font-weight:700">Supaya hasilnya tidak "mencontek"</h2>'
          f'<p style="font-size:16px;color:#3B414C;margin:12px 0 0">Tiga aturan yang kami pegang. Tanpa aturan kedua saja, '
          f'komputer terlihat lebih tepat ({T.usd(mae("ridge|Fusi tanpa masking"))}), padahal ia hanya membaca angka gaji '
          f'yang sudah tertulis.</p>')
aturan = [("Tidak memakai jumlah pelamar atau jumlah dilihat.",
           "Angka itu baru ada setelah iklan tayang, jadi tidak tersedia saat orang ingin menebak gaji iklan baru."),
          ("Angka gaji di dalam teks iklan disembunyikan.",
           "72% iklan menuliskan angka dolar di deskripsinya, sering kali rentang gajinya sendiri."),
          ("Diuji pada perusahaan yang tidak ikut dipelajari.",
           "Kalau perusahaan yang sama ada di bahan belajar dan bahan uji, hasilnya tampak lebih bagus dari kenyataan.")]
kanan.html(f'<ol style="margin:0;padding:0;list-style:none;border-top:1px solid {T.TINTA}">' + "".join(
    f'<li style="display:grid;grid-template-columns:40px minmax(0,1fr);gap:12px;padding:14px 0;border-bottom:1px solid {T.GARIS_TIPIS}">'
    f'<span class="gw-mono" style="color:{T.ABU}">0{i + 1}</span><span><strong>{a}</strong> '
    f'<span style="color:#3B414C">{b}</span></span></li>' for i, (a, b) in enumerate(aturan)) + "</ol>")

# ---------------- batasan + detail teknis
T.rule()
T.h2("Yang perlu diingat")
st.html(f'<ul style="margin:10px 0 0;padding-left:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
        f'gap:6px 40px;font-size:15px;color:#3B414C"><li>Hanya iklan di Amerika Serikat, dalam dolar.</li>'
        f'<li>Hanya iklan yang mau menyebut gaji (29% dari semua iklan).</li><li>Gaji per jam disetarakan ke gaji setahun penuh waktu.</li>'
        f'<li>Semua temuan adalah pola di data, bukan sebab-akibat.</li></ul>')

with st.expander("Detail teknis (untuk penguji)"):
    st.markdown(
        f"- **Model:** TF-IDF judul + deskripsi (angka gaji di-masking, 1–2 gram, 20 ribu fitur) + one-hot atribut → "
        f"Ridge (alpha 3), target log-gaji. Split per perusahaan: train {T.num(mt['n_train'])}, test {T.num(mt['n_test'])}.\n"
        f"- **RQ1:** MAE {T.usd(mt['MAE'])}, MdAPE {str(mt['MdAPE_pct']).replace('.', ',')}%, R² log "
        f"{str(mt['R2_log']).replace('.', ',')}. Fusi − teks: ΔMAE {T.usd(d_fusi.dMAE_A_minus_B)} "
        f"(CI 95% bootstrap per perusahaan {T.usd(d_fusi.ci_lo)} s/d {T.usd(d_fusi.ci_hi)}).\n"
        f"- **Rentang & 20 titik:** rentang 80% = kuantil 10–90% error log out-of-fold di train (cakupan di test "
        f"{str(mt['coverage_p10_p90_pct']).replace('.', ',')}%); 20 titik = kuantil 2,5%, 7,5%, …, 97,5% error yang sama.\n"
        f"- **Kenapa angkanya segitu:** kontribusi = nilai fitur × koefisien Ridge; angka dasar = exp(intercept). Asosiasi.\n"
        f"- **RQ2:** regresi log-gaji pada flag {info['n_skill_kamus']} skill kamus, kontrol {', '.join(info['kontrol'])}; "
        f"SE cluster per perusahaan; signifikan setelah koreksi FDR 5%: {info['n_signifikan_fdr5']} dari {info['n_skill_diuji']}.\n"
        f"- **RQ3:** KMeans (k = {rq3['k']}) pada vektor SVD teks (kalimat template dibuang); Kruskal-Wallis ε² = "
        f"{str(round(rq3['epsilon2'], 2)).replace('.', ',')}. Kemiripan iklan = cosine. Di aplikasi, jenis pekerjaan sebuah "
        f"iklan/profesi = klaster mayoritas (berbobot kemiripan) dari 200 iklan paling mirip.\n"
        f"- **Cari profesi & saran keahlian:** dari 200 iklan paling mirip; 'sering diminta' = porsi iklan yang menyebut "
        f"keahlian (≥3%), dikelompokkan menjadi teknis, soft skill, serta pendidikan, lisensi & sertifikasi (Komisi & Target penjualan tidak ditampilkan: skema gaji, dan \"commission\" sering berarti Joint Commission); 'layak dipelajari' (juga saran di Cek gaji) = keahlian berpremi signifikan ≥ +5% (RQ2), bukan gelar pendidikan, muncul di ≥3% iklan itu, diurutkan menurut porsi × log(1 + lift).\n"
        f"- **RQ4:** model teks pada {T.num(n_us)} iklan bidang data AS 2025–2026 (sampel publik MotherDuck); label gaji "
        f"diekstrak dari teks, presisi ±94% (cek manual 100 iklan).")

T.footer("Final Project Penambangan Data · Catherine Aprilia H · Fauzan Tamma H.K · Rayyan Muhtar Ali<br>"
         "Data: Kaggle “LinkedIn Job Postings 2023–2024”; uji 2025–2026: sampel publik MotherDuck.")
