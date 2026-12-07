"""Halaman 2 — Jelajahi data.

1. Cari profesi: posisi terkait, keahlian yang sering diminta, keahlian yang berpotensi menaikkan gaji
   (dari 200 iklan paling mirip; premi dari RQ2) — untuk memotivasi mahasiswa memilih keahlian yang dipelajari.
2. 17 jenis pekerjaan (RQ3).
3. Keahlian yang berkaitan dengan gaji (RQ2).
"""
from __future__ import annotations

import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

T.setup()
T.masthead()
R = D.results()
C = D.clusters()
saya = st.session_state.get("cluster_saya")
saya_label = "jenis pekerjaan iklan yang tadi kamu cek"

# =========================== cari profesi
N_MIRIP = 200
st.html('<h1 class="gw-h1">Profesi apa yang kamu incar?</h1>'
        '<p class="gw-lead">Ketik nama posisinya. Kami cari iklan yang paling mirip, lalu tunjukkan gajinya, posisi '
        'yang berkaitan, dan keahlian yang layak kamu pelajari.</p>')
ck, _ = st.columns([2, 1])
q = ck.text_input("Nama posisi", key="cari_profesi", placeholder="mis. Data Analyst, Registered Nurse, Accountant")
contoh = ck.pills("Contoh", ["Data Analyst", "Software Engineer", "Registered Nurse", "Accountant", "Marketing Manager"],
                  selection_mode="single", label_visibility="collapsed", key="cari_contoh")
q = (q or "").strip() or (contoh or "")


def judul_pendek(t: str) -> str:
    t = re.sub(r"\s*[\(\[|].*$", "", str(t))                 # buang "(Remote)", "| NYC", ...
    t = re.sub(r"\s+[-–—]\s+.*$", "", t)                     # buang " - Kota/Divisi"
    return re.sub(r"\s+", " ", t).strip(" ,-")


if q:
    sim = C["Z"] @ D.vektor_teks(q)
    top = np.argsort(sim)[::-1][:N_MIRIP]
    nb = C["sim_meta"].iloc[top].copy()
    gaji = nb.normalized_salary
    k_cari = D.klaster_dari_tetangga(sim)
    saya, saya_label = k_cari, f"jenis pekerjaan “{q}”"
    nama_k = C["salary"].loc[k_cari].nama

    st.html(f'<div style="margin-top:22px;padding-top:16px;border-top:1px solid {T.GARIS}">'
            f'<div style="font-size:15px;color:{T.ABU}">Gaji tengah iklan yang mirip “{T.esc(q)}”</div>'
            f'<div style="font-family:{T.SERIF};font-weight:700;font-size:56px;line-height:1.05;margin-top:4px">{T.usd(gaji.median())}</div>'
            f'<div style="font-size:17px;color:#3B414C;margin-top:6px">setahun · separuhnya antara <strong style="color:{T.TINTA}">'
            f'{T.usd(gaji.quantile(.25))}</strong> dan <strong style="color:{T.TINTA}">{T.usd(gaji.quantile(.75))}</strong> · '
            f'termasuk jenis pekerjaan <strong style="color:{T.TINTA}">{T.esc(nama_k.lower())}</strong></div>'
            f'<p class="gw-note">Dihitung dari {N_MIRIP} iklan dengan isi paling mirip. Untuk perkiraan satu iklan tertentu, pakai halaman Cek gaji.</p></div>')

    # ---- yang biasanya diminta: dikelompokkan teknis / soft skill / pendidikan & sertifikasi
    prem, _ = D.skills()
    fr = D.frekuensi_skill(top).merge(D.kamus()[["skill", "kategori"]], on="skill")
    fr = fr.merge(prem[["skill", "premi_pct"]], on="skill", how="left")
    SOFT = {"Soft skill", "Bahasa"}
    LISENSI = ["Registered nurse (RN)", "BLS", "ACLS", "PALS", "CNA", "BCBA"]          # lisensi/sertifikat kesehatan
    BUKAN_SKILL = ["Komisi", "Target penjualan (quota)"]   # skema gaji, bukan keahlian; "commission" juga sering
    fr = fr[~fr.skill.isin(BUKAN_SKILL)]                    # = "Joint Commission"/EEO Commission (salah tangkap)
    fr["kelompok"] = np.select(
        [fr.kategori.isin(SOFT) | fr.skill.isin(["Stakeholder management", "Negosiasi"]),
         fr.kategori.isin({"Pendidikan", "Sertifikasi"}) | fr.skill.isin(LISENSI)],
        ["soft", "didik"], "teknis")
    potensi = D.saran_skill(top, n=8)

    T.rule()
    T.h2(f"Yang biasanya diminta untuk posisi “{q}”",
         f"Persen = berapa banyak dari {N_MIRIP} iklan yang mirip menyebutnya. Tanda ▲ = biasanya bergaji lebih tinggi "
         f"dibanding lowongan selevel.")
    kolom3 = st.columns(3, gap="large")
    for col, (kode, judul) in zip(kolom3, [("teknis", "Keahlian teknis"), ("soft", "Soft skill"),
                                           ("didik", "Pendidikan, lisensi & sertifikasi")]):
        g = fr[(fr.kelompok == kode) & (fr.share >= 3)].sort_values("share", ascending=False).head(8)
        isi = "".join(
            f'<div class="gw-row" style="grid-template-columns:minmax(0,1fr) 70px 40px;min-height:36px;font-size:14px">'
            f'<span style="min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{T.esc(T.awam(r.skill))}'
            + (f' <span style="color:{T.NAIK};font-size:12px" title="Premi {T.pct(r.premi_pct)} dibanding lowongan selevel">▲</span>'
               if pd.notna(r.premi_pct) and r.premi_pct >= 5 else "")
            + f'</span><span style="height:6px;background:{T.GARIS_TIPIS}"><span style="display:block;height:6px;'
              f'width:{min(r.share, 100):.0f}%;background:{T.TINTA}"></span></span>'
              f'<span class="gw-mono" style="text-align:right;font-size:12px">{r.share:.0f}%</span></div>'
            for _, r in g.iterrows()) or f'<p class="gw-note">Jarang disebut di iklan sejenis.</p>'
        col.html(f'<div style="font-weight:600;font-size:15px;margin:8px 0 4px">{judul}</div>{isi}')
    st.html('<p class="gw-note" style="margin-top:10px">Daftar diambil dari kamus 171 keahlian proyek ini; keahlian di luar '
            'kamus tidak terhitung.</p>')

    T.rule()
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        nb["posisi"] = nb.title.map(judul_pendek)
        nb["kunci"] = nb.posisi.str.lower()
        tampil = nb.groupby("kunci").posisi.agg(lambda s: s.mode().iloc[0])     # ejaan yang paling sering dipakai
        pos = (nb.groupby("kunci").normalized_salary.agg(["size", "median"])
               .sort_values(["size", "median"], ascending=False).head(8))
        pos.index = pos.index.map(tampil)
        T.h2("Posisi yang berkaitan", "Nama posisi yang paling sering muncul di iklan yang mirip, beserta gaji tengahnya.")
        st.html("".join(
            f'<div class="gw-row" style="grid-template-columns:minmax(0,1fr) 64px 100px">'
            f'<span style="min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="{T.esc(p)}">{T.esc(p)}</span>'
            f'<span style="font-size:13px;color:{T.ABU};text-align:right">{int(r["size"])} iklan</span>'
            f'<span class="gw-mono" style="text-align:right">{T.usd(r["median"])}</span></div>' for p, r in pos.iterrows()))
    with kanan:
        if len(potensi):
            nama3 = [T.awam(s) for s in potensi.skill.head(3)]
            T.h2("Layak dipelajari: " + (", ".join(nama3[:-1]) + " dan " + nama3[-1] if len(nama3) > 1 else nama3[0]),
                 "Sering diminta di iklan sejenis dan biasanya bergaji lebih tinggi dibanding lowongan selevel.")
            mx = potensi.premi_pct.max()
            st.html("".join(
                f'<div class="gw-row" style="grid-template-columns:minmax(0,1fr) 90px 52px;min-height:52px">'
                f'<span style="min-width:0"><span style="display:block;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
                f'{T.esc(T.awam(r.skill))}</span><span style="display:block;font-size:13px;color:{T.ABU}">diminta di {r.share:.0f}% iklan ini</span></span>'
                f'<span style="height:8px;background:{T.GARIS_TIPIS}"><span style="display:block;height:8px;width:{r.premi_pct / mx * 100:.0f}%;'
                f'background:{T.NAIK}"></span></span>'
                f'<span class="gw-mono" style="text-align:right;color:{T.NAIK}">{T.pct(r.premi_pct)}</span></div>' for _, r in potensi.iterrows())
                + '<p class="gw-note">Persen = beda gaji dibanding lowongan selevel (level, lokasi, industri sama). Ini pola di data, '
                  'bukan jaminan gaji naik.</p>')
        else:
            T.h2("Belum ada keahlian berpremi yang khas untuk posisi ini")
    T.rule(ink=True)

# =========================== jenis pekerjaan
cs = C["salary"].reset_index().sort_values("median", ascending=False)
atas, bawah = cs.iloc[0], cs.iloc[-1]
r2a = R["rq3"]["R2_log_gaji_senioritas_state"] * 100
r2b = R["rq3"]["R2_log_gaji_senioritas_state_cluster"] * 100
kali = atas["median"] / bawah["median"]

kiri, kanan = st.columns([3, 1.3], gap="large", vertical_alignment="bottom")
kali_s = f"{kali:.1f}".replace(".", ",")
kiri.html(f'<h2 class="gw-h1" style="font-size:34px">Jenis pekerjaan menentukan banyak hal</h2>'
          f'<p class="gw-lead">Gaji tengah pekerjaan {T.esc(atas.nama.lower())}, {T.usd(atas["median"])}, sekitar '
          f'{kali_s} kali pekerjaan {T.esc(bawah.nama.lower())}, {T.usd(bawah["median"])}. '
          f'Kelompok ini kami bentuk hanya dari isi iklan, tanpa melihat gajinya.</p>')
kanan.html(f'<div style="border-left:2px solid {T.TINTA};padding-left:16px">'
           f'<div style="font-family:{T.SERIF};font-size:38px;font-weight:700;line-height:1">{r2a:.0f}% → {r2b:.0f}%</div>'
           f'<p style="margin:6px 0 0;font-size:14px;color:#3B414C">Bagian perbedaan gaji antar-lowongan yang bisa '
           f'dijelaskan oleh level &amp; lokasi saja, lalu setelah jenis pekerjaan ikut dihitung.</p></div>')

leg = (f'<span style="display:inline-flex;align-items:center;gap:8px"><span style="display:inline-block;width:36px;height:6px;background:#C9CDD3"></span>separuh lowongan di tengah</span>'
       f'<span style="display:inline-flex;align-items:center;gap:8px"><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{T.TINTA}"></span>gaji tengah</span>')
if saya is not None:
    leg += (f'<span style="display:inline-flex;align-items:center;gap:8px"><span style="display:inline-block;width:36px;height:6px;background:{T.STABILO}"></span>'
            f'{T.esc(saya_label)}</span>')
st.html(f'<div style="display:flex;flex-wrap:wrap;gap:6px 24px;font-size:13px;color:{T.ABU};margin-top:20px">{leg}</div>')

cs["saya"] = cs.cluster == saya
cs["label_med"] = cs["median"].map(T.usd)
urut = cs.nama.tolist()
Yj = alt.Y("nama:N", sort=urut, title=None, axis=alt.Axis(labelLimit=320, labelFontSize=14, labelFont="IBM Plex Sans",
                                                           labelColor=T.TINTA, domain=False, ticks=False, labelPadding=12))
Xj = alt.X("q25:Q", scale=alt.Scale(domain=[0, 200000]), title="Gaji setahun (USD)",
           axis=alt.Axis(labelExpr=T.AXIS_USD_K, grid=True, tickCount=5, orient="top"))
warna = alt.condition("datum.saya", alt.value(T.STABILO), alt.value("#C9CDD3"))
tip = [alt.Tooltip("nama:N", title="Jenis"), alt.Tooltip("median:Q", title="Gaji tengah", format="$,.0f"),
       alt.Tooltip("q25:Q", title="Kuartil bawah", format="$,.0f"), alt.Tooltip("q75:Q", title="Kuartil atas", format="$,.0f"),
       alt.Tooltip("n:Q", title="Jumlah lowongan", format=",")]
base = alt.Chart(cs)
jobs = alt.layer(
    base.mark_rule(strokeWidth=7).encode(y=Yj, x=Xj, x2="q75:Q", color=warna, tooltip=tip),
    base.mark_circle(size=130, color=T.TINTA, opacity=1).encode(y=Yj, x="median:Q", tooltip=tip),
    base.mark_text(align="left", dx=12, font="IBM Plex Mono", fontSize=12, color=T.ABU).encode(y=Yj, x="q75:Q", text="label_med:N"),
).properties(height=36 * len(cs))
st.altair_chart(T.alt_theme(jobs), width="stretch")
st.html('<p class="gw-note">Gaji setahun dalam dolar AS. Pekerjaan bergaji per jam (gudang, ritel, perawat) sudah '
        'disetarakan ke gaji setahun penuh waktu. Titik = gaji tengah; garis = separuh lowongan di tengah.</p>')

# =========================== keahlian
T.rule(ink=True)
_, allp = D.skills()
sig = allp[allp.signifikan].copy()
info = R["rq2_info"]
contoh = sig[sig.skill == "Generative AI / LLM"]
if len(contoh):
    g = contoh.iloc[0]
    kali_g = f"{g.beda_mentah_pct / 100 + 1:.1f}".replace(".", ",")
    lead = (f'Iklan yang meminta AI generatif punya gaji tengah {kali_g} kali iklan lain ({T.pct(g.beda_mentah_pct)}). Tapi sebagian besar beda itu datang dari level, lokasi, '
            f'dan industrinya. Setelah dibandingkan dengan lowongan yang selevel, bedanya tinggal '
            f'<strong style="color:{T.TINTA}">{T.pct(g.premi_pct)}</strong>.')
else:
    lead = "Beda gaji kasar sering menyesatkan; yang kami tampilkan adalah beda setelah dibandingkan dengan lowongan selevel."
st.html(f'<h2 class="gw-h1" style="font-size:34px">Keahlian yang berkaitan dengan gaji</h2><p class="gw-lead">{lead}</p>'
        f'<p class="gw-note">Dari {info["n_skill_diuji"]} keahlian yang kami uji, {info["n_signifikan_fdr5"]} terbukti '
        f'berkaitan dengan gaji: {info["n_premi_positif_signifikan"]} menaikkan, {info["n_premi_negatif_signifikan"]} menurunkan.</p>')

sig["nama"] = sig.skill.map(T.awam)
kat = sig.kategori.value_counts().head(8).index.tolist()
pilih = st.pills("Bidang", ["Semua"] + kat, default="Semua", selection_mode="single", label_visibility="collapsed")
pilih = pilih or "Semua"
if pilih == "Semua":
    d = pd.concat([sig.nlargest(10, "premi_pct"), sig.nsmallest(6, "premi_pct")])
else:
    d = sig[sig.kategori == pilih].sort_values("premi_pct", ascending=False).head(16)
d = d.sort_values("premi_pct", ascending=False).copy()
d["arah"] = d.premi_pct.map(lambda v: "naik" if v > 0 else "turun")
d["lab"] = d.premi_pct.map(lambda v: T.pct(v))
d["lo"] = d[["premi_pct", "beda_mentah_pct"]].min(axis=1)
d["hi"] = d[["premi_pct", "beda_mentah_pct"]].max(axis=1)
xmin = min(-60, d.beda_mentah_pct.min() - 5)
xmax = max(120, d.beda_mentah_pct.max() + 5)
st.html(f'<div style="display:flex;flex-wrap:wrap;gap:6px 24px;font-size:13px;color:{T.ABU};margin-top:6px">'
        f'<span style="display:inline-flex;align-items:center;gap:8px"><span style="display:inline-block;width:11px;height:11px;border-radius:50%;border:1.5px solid {T.ABU_MUDA}"></span>beda kasar, dibanding semua iklan</span>'
        f'<span style="display:inline-flex;align-items:center;gap:6px"><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{T.NAIK}"></span>'
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{T.TURUN}"></span>beda setelah dibanding lowongan selevel</span></div>')
SXs = alt.Scale(domain=[xmin, xmax], nice=False)
Ys = alt.Y("nama:N", sort=d.nama.tolist(), title=None,
           axis=alt.Axis(labelLimit=300, labelFontSize=14, labelFont="IBM Plex Sans", labelColor=T.TINTA,
                         domain=False, ticks=False, labelPadding=12))
tip = [alt.Tooltip("nama:N", title="Keahlian"), alt.Tooltip("premi_pct:Q", title="Selevel (%)", format="+.1f"),
       alt.Tooltip("beda_mentah_pct:Q", title="Kasar (%)", format="+.1f"), alt.Tooltip("n_lowongan:Q", title="Jumlah iklan", format=",")]
b = alt.Chart(d)
sk = alt.layer(
    alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#A8ADB6").encode(x=alt.X("x:Q", scale=SXs)),
    b.mark_rule(color="#C9CDD3", strokeWidth=2).encode(y=Ys, x=alt.X("lo:Q", scale=SXs), x2="hi:Q"),
    b.mark_point(size=110, filled=True, fill=T.KERTAS, stroke=T.ABU_MUDA, strokeWidth=1.5, opacity=1).encode(
        y=Ys, x=alt.X("beda_mentah_pct:Q", scale=SXs), tooltip=tip),
    b.mark_circle(size=130, opacity=1).encode(
        y=Ys, x=alt.X("premi_pct:Q", scale=SXs, title="Beda gaji (%)",
                      axis=alt.Axis(orient="top", labelExpr="(datum.value > 0 ? '+' : '') + datum.value + '%'", tickCount=8)),
        color=alt.Color("arah:N", scale=alt.Scale(domain=["naik", "turun"], range=[T.NAIK, T.TURUN]), legend=None),
        tooltip=tip),
).properties(height=34 * len(d))
st.altair_chart(T.alt_theme(sk), width="stretch")
st.html('<p class="gw-note">"Selevel" artinya dibandingkan dengan lowongan yang level, negara bagian, industri, ukuran '
        'perusahaan, tipe kerja, dan cara gajinya dihitung sama. Ini pola di data, bukan bukti bahwa keahlian itu yang '
        'membuat gaji naik.</p>')
with st.expander(f"Lihat semua {len(sig)} keahlian yang terbukti berkaitan"):
    tab = sig.sort_values("premi_pct", ascending=False)[["nama", "kategori", "premi_pct", "beda_mentah_pct", "n_lowongan"]]
    st.dataframe(tab.rename(columns={"nama": "Keahlian", "kategori": "Bidang", "premi_pct": "Selevel (%)",
                                     "beda_mentah_pct": "Kasar (%)", "n_lowongan": "Jumlah iklan"}).round(1),
                 hide_index=True, width="stretch")

T.footer("Sumber: 34.013 iklan lowongan LinkedIn di Amerika Serikat yang mencantumkan gaji, Maret–April 2024.")
st.page_link("halaman/cara_kerja.py", label="Cara kami menghitungnya →")
