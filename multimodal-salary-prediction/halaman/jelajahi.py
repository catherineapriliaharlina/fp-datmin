"""Halaman 2 — Jelajahi data: 17 jenis pekerjaan (RQ3) dan keahlian yang berkaitan dengan gaji (RQ2)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

T.setup()
T.masthead()
R = D.results()
C = D.clusters()
saya = st.session_state.get("cluster_saya")

# =========================== jenis pekerjaan
cs = C["salary"].reset_index().sort_values("median", ascending=False)
atas, bawah = cs.iloc[0], cs.iloc[-1]
r2a = R["rq3"]["R2_log_gaji_senioritas_state"] * 100
r2b = R["rq3"]["R2_log_gaji_senioritas_state_cluster"] * 100
kali = atas["median"] / bawah["median"]

kiri, kanan = st.columns([3, 1.3], gap="large", vertical_alignment="bottom")
kali_s = f"{kali:.1f}".replace(".", ",")
kiri.html(f'<h1 class="gw-h1">Jenis pekerjaan menentukan banyak hal</h1>'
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
            f'jenis pekerjaan iklan yang tadi kamu cek</span>')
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
