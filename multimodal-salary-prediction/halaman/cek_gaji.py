"""Halaman 1 — Gaji & profesi. Dua cara mulai:
  - "Saya punya iklan lowongan": (a) isi iklan -> (b) hasil prediksi model + profil profesi
  - "Saya baru punya nama posisi": ringkasan 200 iklan termirip + profil profesi

Lapisan isi (piramida terbalik): jawaban -> 4 alasan utama -> rincian (dibuka bila perlu).
"""
from __future__ import annotations

import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_data as D
import penjelasan as P
import profil
import tampilan as T
from salary_common import HOURS_PER_YEAR, TABULAR_CAT, TEXT_COL, build_text, cluster_texts

T.setup()
T.masthead()
m = D.model()
meta = m["meta"]
ch = meta["choices"]
ss = st.session_state

KOSONG = dict(title="", desc="", exp="Mid-Senior level", state="CA", work_type="Full-time", industry="Unknown",
              size="Unknown", period="YEARLY", remote="Unknown")

CONTOH = {
    "Data Analyst": dict(
        title="Senior Data Analyst", state="CA", exp="Mid-Senior level",
        desc="We are looking for a Senior Data Analyst to join our analytics team. You will partner with product and "
             "marketing to define KPIs, design and analyze A/B testing experiments, and build self-serve dashboards in "
             "Tableau. Responsibilities: write complex SQL queries against our data warehouse, automate reporting "
             "pipelines in Python, present insights to senior leadership, and mentor junior analysts. Requirements: "
             "5+ years of experience in data analytics, strong SQL and Python (pandas), experience with Tableau or "
             "Looker, solid understanding of statistics and experimentation, and excellent communication skills. "
             "Experience with Snowflake or dbt is a plus."),
    "Perawat": dict(
        title="Registered Nurse - Medical Surgical", state="TX", exp="Entry level", period="HOURLY",
        industry="Hospitals and Health Care",
        desc="Our hospital is hiring a Registered Nurse for the Medical Surgical unit. The RN provides direct patient "
             "care, administers medications, monitors patient conditions, and coordinates care with physicians and "
             "the care team. 12-hour shifts, nights and weekends rotation. Requirements: active RN license in Texas, "
             "BLS certification required, ACLS preferred, 1+ year of acute care experience preferred. New graduates "
             "are welcome to apply. We offer tuition reimbursement and a supportive team environment."),
    "Quant Researcher": dict(
        title="Quantitative Researcher", state="NY", exp="Mid-Senior level", industry="Financial Services",
        desc="A systematic trading firm in New York is seeking a Quantitative Researcher to develop and test trading "
             "signals across futures and equities markets. You will analyze large datasets, build statistical and "
             "machine learning models, and work closely with traders and engineers to bring strategies into "
             "production. Requirements: PhD or Master's in mathematics, statistics, physics, computer science or a "
             "related field; strong programming skills in Python and C++; experience with time series analysis and "
             "backtesting. Prior experience in high frequency trading is a plus."),
}


def pakai_contoh(nama: str):
    ss.iklan = {**KOSONG, **CONTOH[nama]}
    ss.mode = "hasil"


def ubah():
    ss.mode = "input"


ss.setdefault("mode", "input")

MODE_IKLAN, MODE_POSISI = "Saya punya iklan lowongan", "Saya baru punya nama posisi"
cara = st.segmented_control("Mulai dari", [MODE_IKLAN, MODE_POSISI], default=MODE_IKLAN, key="cara",
                            label_visibility="collapsed") or MODE_IKLAN

# =====================================================================================
# Mode "nama posisi": ringkasan 200 iklan termirip (tanpa prediksi model)
# =====================================================================================
if cara == MODE_POSISI:
    st.html('<h1 class="gw-h1">Profesi apa yang kamu incar?</h1>'
            '<p class="gw-lead">Ketik nama posisinya. Kami rangkum 200 iklan yang paling mirip: gajinya, keahlian yang '
            'biasanya diminta, posisi yang berkaitan, dan keahlian yang layak dipelajari.</p>')
    kq, _ = st.columns([2, 1])
    q = kq.text_input("Nama posisi", key="cari_profesi", placeholder="Contoh: Data Analyst, Registered Nurse, Accountant")
    contoh_q = kq.pills("Contoh", ["Data Analyst", "Software Engineer", "Registered Nurse", "Accountant",
                                   "Marketing Manager"], selection_mode="single", label_visibility="collapsed",
                        key="cari_contoh")
    q = (q or "").strip() or (contoh_q or "")
    if q:
        Cq = D.clusters()
        sim_q = Cq["Z"] @ D.vektor_teks(q)
        top_q = np.argsort(sim_q)[::-1][:200]
        gaji_q = Cq["sim_meta"].normalized_salary.values[top_q]
        nama_q = Cq["salary"].loc[D.klaster_dari_tetangga(sim_q)].nama
        st.html(f'<div style="margin-top:22px;padding-top:16px;border-top:1px solid {T.GARIS}">'
                f'<div style="font-size:15px;color:{T.ABU}">Gaji tengah iklan yang mirip “{T.esc(q)}”</div>'
                f'<div class="gw-big" style="font-size:60px;margin-top:4px">{T.usd(np.median(gaji_q))}</div>'
                f'<div style="font-size:17px;color:#3B414C;margin-top:8px">setahun · separuhnya antara <strong style="color:{T.TINTA}">'
                f'{T.usd(np.quantile(gaji_q, .25))}</strong> dan <strong style="color:{T.TINTA}">{T.usd(np.quantile(gaji_q, .75))}'
                f'</strong> · termasuk jenis pekerjaan <strong style="color:{T.TINTA}">{T.esc(nama_q.lower())}</strong></div>'
                f'<p class="gw-note">Ringkasan dari 200 iklan dengan isi paling mirip. Untuk menilai satu iklan atau tawaran '
                f'tertentu, pilih "{MODE_IKLAN}" di atas.</p></div>')
        T.rule()
        profil.tampilkan(top_q, q)
    T.footer("Sumber: 34.013 iklan lowongan LinkedIn di Amerika Serikat yang mencantumkan gaji, Maret–April 2024. "
             "Perkiraan pasar, bukan nasihat gaji perorangan.")
    st.page_link("halaman/hasil_penelitian.py", label="Hasil penelitian & batasan →")
    st.stop()

# =====================================================================================
# (a) Keadaan isi iklan
# =====================================================================================
if ss.mode == "input" or "iklan" not in ss:
    base = ss.get("iklan", KOSONG)
    st.html('<h1 class="gw-h1">Berapa gaji wajar untuk lowongan ini?</h1>'
            '<p class="gw-lead">Tempel iklan lowongan kerja di AS. Kami baca isinya, lalu tunjukkan perkiraan gaji, '
            'rentang wajarnya, dan apa yang membuat angkanya naik atau turun.</p>')

    def langkah(no: str, judul: str, catatan: str = ""):
        st.html(f'<div class="gw-step"><span class="gw-step-no">{no}</span><span class="gw-step-judul">{judul}</span>'
                + (f'<span class="gw-step-cat">{catatan}</span>' if catatan else "") + "</div>")

    kiri, kanan = st.columns([1.75, 1], gap="large")
    with kiri:
        with st.form("iklan_form", border=False):
            langkah("01", "Deskripsi lowongan", "wajib · paling menentukan hasil")
            title = st.text_input("Nama posisi", base["title"], placeholder="Contoh: Senior Data Analyst")
            desc = st.text_area("Isi iklan", base["desc"], height=240,
                                placeholder="Tempelkan bagian tanggung jawab (responsibilities) dan persyaratan "
                                            "(requirements) dari iklan, dalam bahasa Inggris sesuai aslinya.",
                                help="Kata-kata di iklan adalah petunjuk terkuat bagi model. Angka gaji yang tertulis "
                                     "di iklan otomatis disembunyikan, jadi tidak ikut dihitung.")
            st.html('<p class="gw-hint">Semakin lengkap deskripsinya, semakin akurat perkiraannya. Disarankan lebih dari 30 kata.</p>')

            langkah("02", "Jabatan dan lokasi", "wajib")
            c1, c2 = st.columns(2)
            levels = T.urut(ch["exp"], T.URUT_LEVEL)
            exp = c1.selectbox("Level jabatan", levels, index=levels.index(base["exp"]), format_func=T.LEVEL.get)
            states = sorted([s for s in ch["state"] if s != "Unknown"], key=lambda s: T.STATE_FULL.get(s, s)) + ["Unknown"]
            state = c2.selectbox("Negara bagian", states, index=states.index(base["state"]),
                                 format_func=lambda s: T.STATE_FULL.get(s, s))

            langkah("03", "Informasi tambahan", "opsional")
            d1, d2 = st.columns(2)
            kerja = T.urut(ch["work_type"], T.URUT_KERJA)
            work_type = d1.selectbox("Tipe kerja", kerja, index=kerja.index(base["work_type"]), format_func=T.KERJA.get)
            satuan = T.urut(ch["pay_period"], T.URUT_SATUAN)
            period = d2.selectbox("Gaji di iklan ditulis", satuan, index=satuan.index(base["period"]),
                                  format_func=T.SATUAN.get)
            inds = ["Unknown"] + sorted((i for i in ch["industry_top"] if i != "Unknown"), key=str.lower)
            industry = d1.selectbox("Industri perusahaan", inds,
                                    index=inds.index(base["industry"]) if base["industry"] in inds else 0,
                                    format_func=lambda v: "Belum dipilih" if v == "Unknown" else v,
                                    help="Bisa diketik untuk mencari, mis. 'health' atau 'software'.")
            ukuran = T.urut(ch["company_size"], T.URUT_UKURAN)
            size = d2.selectbox("Ukuran perusahaan", ukuran, index=ukuran.index(base["size"]), format_func=T.ukuran)
            remote = st.checkbox("Boleh kerja remote", value=base["remote"] == "Yes")
            st.html('<div style="height:6px"></div>')
            go = st.form_submit_button("Hitung gaji wajar", type="primary", width="stretch")
        if go:
            if not title.strip() and not desc.strip():
                st.warning("Isi minimal nama posisi atau isi iklannya dulu.")
            else:
                ss.iklan = dict(title=title.strip(), desc=desc.strip(), exp=exp, state=state, work_type=work_type,
                                industry=industry, size=size, period=period, remote="Yes" if remote else "Unknown")
                ss.mode = "hasil"
                st.rerun()

    with kanan:
        st.html('<div class="gw-aside"><div class="gw-aside-judul">Contoh lowongan</div>'
                '<p class="gw-hint" style="margin:2px 0 10px">Pilih salah satu untuk melihat cara kerja aplikasi.</p></div>')
        for nama, info in zip(CONTOH, ["Senior · California · tahunan", "Pemula · Texas · per jam", "Menengah-senior · New York"]):
            st.button(f"{CONTOH[nama]['title']}  \n{info}", on_click=pakai_contoh, args=(nama,), key=f"contoh_{nama}",
                      width="stretch")
        st.html('<div class="gw-aside" style="margin-top:22px"><div class="gw-aside-judul">Hasil yang ditampilkan</div>'
                '<ol class="gw-list"><li>Perkiraan gaji tahunan beserta rentang wajarnya</li>'
                '<li>Penilaian kewajaran tawaran gaji</li><li>Faktor dalam iklan yang menaikkan atau menurunkan perkiraan</li>'
                '<li>Keahlian yang berkaitan dengan gaji lebih tinggi untuk posisi ini</li></ol></div>'
                '<div class="gw-aside" style="margin-top:22px"><div class="gw-aside-judul">Cakupan data</div>'
                '<p class="gw-hint" style="margin-top:4px">Model dilatih dari 34 ribu iklan LinkedIn di Amerika Serikat yang mencantumkan '
                'gaji (2024). Perkiraan dalam dolar AS dan tidak berlaku untuk pasar kerja Indonesia.</p></div>')
    st.stop()

# =====================================================================================
# (b) Keadaan hasil
# =====================================================================================
ik = ss.iklan
row = pd.DataFrame([{TEXT_COL: build_text(ik["title"], ik["desc"]), "exp": ik["exp"], "work_type": ik["work_type"],
                     "remote": ik["remote"], "state": ik["state"], "industry": ik["industry"],
                     "company_size": ik["size"], "pay_period": ik["period"]}])
assert list(row.columns[1:]) == TABULAR_CAT
pred = float(m["pipe"].predict(row)[0])
q = meta["residual_log_quantiles"]
lo, hi = pred * np.exp(q["q10"]), pred * np.exp(q["q90"])
titik = np.sort(pred * np.exp(D.residual_quantiles()))
n_kata = len((ik["desc"] or "").split())

# ---- ringkasan iklan
a, b = st.columns([6, 1], vertical_alignment="center")
a.html(f'<div class="gw-summary"><span style="color:{T.ABU}">Iklan yang dicek:</span>'
       f'<strong>{T.esc(ik["title"] or "(tanpa nama posisi)")}</strong><span>· {T.esc(T.STATE_FULL.get(ik["state"], ik["state"]))}'
       f' · {T.esc(T.LEVEL.get(ik["exp"], ik["exp"]))} · {n_kata} kata</span></div>')
b.button("Ubah iklan", on_click=ubah, type="tertiary", key="ubah_atas")
if n_kata < 30:
    st.warning("Isi iklannya pendek (kurang dari 30 kata). Perkiraan kurang tepat karena isi iklan adalah petunjuk terkuat.")

# ---- posisi di pasar (fitur 4): dibanding lowongan selevel di negara bagian yang sama
ref = D.reference()
peer = ref[(ref.exp == ik["exp"]) & (ref.state == ik["state"])]
siapa = f'{T.LEVEL.get(ik["exp"], ik["exp"]).lower()} di {T.STATE_FULL.get(ik["state"], ik["state"])}'
if len(peer) < 30 or ik["state"] == "Unknown":
    peer, siapa = ref[ref.exp == ik["exp"]], f'{T.LEVEL.get(ik["exp"], ik["exp"]).lower()} di seluruh AS'
posisi = (peer.normalized_salary < pred).mean() * 100

# ---- jawaban + tawaran
kiri, kanan = st.columns([3, 2], gap="large", vertical_alignment="bottom")
kiri.html(f'<div style="padding-top:18px"><div style="font-size:16px;color:{T.ABU}">Gaji wajar untuk iklan ini</div>'
          f'<div class="gw-big" style="margin-top:6px">{T.usd(pred)}</div>'
          f'<div style="margin-top:10px;font-size:18px;color:#3B414C">setahun (≈ {T.usd(pred / HOURS_PER_YEAR)}/jam) · '
          f'biasanya antara <strong style="color:{T.TINTA}">{T.usd(lo)}</strong> dan '
          f'<strong style="color:{T.TINTA}">{T.usd(hi)}</strong></div>'
          f'<div style="margin-top:4px;font-size:15px;color:{T.ABU}">Lebih tinggi dari {posisi:.0f}% dari '
          f'{T.num(len(peer))} lowongan {T.esc(siapa)}.</div></div>')
with kanan:
    teks = st.text_input("Tawaran yang kamu terima (USD per tahun)", key="tawaran", placeholder="mis. 120.000")
    digit = re.sub(r"\D", "", teks or "")
    offer = float(digit) if digit else 0.0
    if not offer:
        vonis, warna, catatan = "Punya tawaran?", T.ABU, "Ketik angkanya, kami bandingkan dengan rentang wajar."
    elif offer < lo:
        vonis, warna = "Di bawah rentang wajar", T.TURUN
        catatan = f"Lebih rendah dari {int((titik > offer).sum())} dari 20 kemungkinan. Layak dinegosiasi."
    elif offer > hi:
        vonis, warna = "Di atas rentang wajar", T.NAIK
        catatan = f"Lebih tinggi dari {int((titik < offer).sum())} dari 20 kemungkinan."
    else:
        vonis, warna = "Masih wajar", T.TINTA
        catatan = f"Sekitar {round((titik < offer).sum() / 2)} dari 10 lowongan serupa membayar lebih rendah."
    st.html(f'<div style="border-left:2px solid {T.TINTA};padding-left:16px">'
            f'<div style="font-family:{T.SERIF};font-size:24px;font-weight:700;line-height:1.2;color:{warna}">{vonis}</div>'
            f'<div style="font-size:14px;color:#3B414C;margin-top:2px">{catatan}</div></div>')

# ---- plot 20 kemungkinan
T.rule()
n_dalam = int(((titik >= lo) & (titik <= hi)).sum())
T.h2(f"{n_dalam} dari 20 kemungkinan jatuh di area kuning")
xs = [titik.min(), lo] + ([offer] if offer else [])
xe = [titik.max(), hi] + ([offer] if offer else [])
xmin = max(0.0, np.floor(min(xs) * 0.92 / 10000) * 10000)
xmax = np.ceil(max(xe) * 1.05 / 10000) * 10000
span = xmax - xmin
last = [-1e18] * 4
dots = []
for v in titik:
    r = 0
    while r < 3 and v - last[r] < span * 0.017:
        r += 1
    last[r] = v
    dots.append({"x": v, "y": r})
dd = pd.DataFrame(dots)
SX = alt.Scale(domain=[xmin, xmax], nice=False)
SY = alt.Scale(domain=[-0.8, 4.2 if offer else 3.2])
X = alt.X("x:Q", scale=SX, axis=alt.Axis(labelExpr=T.AXIS_USD_K, title=None, grid=False, tickCount=6))
Y = alt.Y("y:Q", scale=SY, axis=None)
band = alt.Chart(pd.DataFrame({"x": [lo], "x2": [hi], "y": [-0.6], "y2": [3.0]})).mark_rect(color=T.STABILO_MUDA).encode(
    x=X, x2="x2:Q", y=Y, y2="y2:Q")
pts = alt.Chart(dd).mark_circle(size=150, color=T.TINTA, opacity=1).encode(
    x=X, y=Y, tooltip=[alt.Tooltip("x:Q", title="Kemungkinan", format="$,.0f")])
layers = [band, pts]
if offer and xmin <= offer <= xmax:
    lab = f"tawaranmu ${offer / 1000:,.0f}k"
    half = len(lab) * 3.9 * span / 1000
    od = pd.DataFrame({"x": [offer], "y": [-0.6], "y2": [3.3], "lx": [offer - half], "lx2": [offer + half],
                       "ly": [3.45], "ly2": [4.15], "ty": [3.8], "lab": [lab]})
    layers += [
        alt.Chart(od).mark_rule(color=T.TINTA, strokeWidth=2).encode(x=X, y=Y, y2="y2:Q"),
        alt.Chart(od).mark_rect(color=T.STABILO, cornerRadius=6).encode(x=alt.X("lx:Q", scale=SX), x2="lx2:Q",
                                                                         y=alt.Y("ly:Q", scale=SY, axis=None), y2="ly2:Q"),
        alt.Chart(od).mark_text(fontWeight=600, fontSize=13, color=T.TINTA).encode(
            x=X, y=alt.Y("ty:Q", scale=SY, axis=None), text="lab:N"),
    ]
st.altair_chart(T.alt_theme(alt.layer(*layers).properties(height=150)), width="stretch")
st.html('<p class="gw-note">Tiap titik = satu tebakan yang masuk akal untuk gaji iklan ini. Makin rapat, makin mungkin.</p>')

# ---- alasan
df, dasar = P.kontribusi(m, row)
utama = P.faktor_utama(df)
T.rule()
T.h2(P.judul_alasan(utama))
cols = st.columns(len(utama), gap="medium")
for col, u in zip(cols, utama):
    w = T.NAIK if u["naik"] else T.TURUN
    col.html(f'<div class="gw-factor" style="border-color:{w}"><div class="gw-mono" style="font-size:22px;color:{w}">'
             f'{T.pct(u["pct"])}</div><div style="font-weight:600">{T.esc(u["label"])}</div>'
             f'<div style="font-size:14px;color:{T.ABU}">{T.esc(u["alasan"])}</div></div>')
    if u["kosong"]:
        col.button("Isi sekarang", on_click=ubah, type="tertiary", key=f"isi_{u['label']}")

tanda = P.tandai_iklan(ik["desc"], df)
if tanda:
    st.html(f'<div style="margin-top:20px;max-width:840px"><div style="font-size:13px;font-weight:600;color:{T.ABU}">'
            f'Yang kami tandai di iklanmu</div><p style="margin:6px 0 0;font-size:16px;line-height:1.9;color:#3B414C">'
            f'{tanda}</p><div class="gw-note">Kata yang paling menaikkan perkiraan.</div></div>')

with st.expander("Lihat semua faktor"):
    rows = []
    rinci = P.rincian(df)
    mx = max(1e-9, rinci.pct.abs().max())
    for _, r in rinci.iterrows():
        w = T.NAIK if r.log > 0 else T.TURUN
        lebar = abs(r.pct) / mx * 70
        kiri_bar = "0%" if r.log > 0 else f"{-lebar:.1f}%"
        ink = T.ABU_MUDA if r.kosong else T.TINTA
        rows.append(f'<div class="gw-row" style="grid-template-columns:minmax(0,1fr) 140px 70px;color:{ink};font-size:14px;min-height:34px">'
                    f'<span>{T.esc(r.label)}</span><span style="position:relative;height:8px;border-left:1px solid #A8ADB6;margin-left:30%">'
                    f'<span style="position:absolute;top:0;height:8px;left:{kiri_bar};width:{lebar:.1f}%;background:{w}"></span></span>'
                    f'<span class="gw-mono" style="text-align:right;color:{w}">{T.pct(r.pct, 1)}</span></div>')
    st.html("".join(rows) + f'<p class="gw-note">Hitungan dimulai dari angka dasar {T.usd(dasar)}, lalu tiap hal di iklan '
            f'menaikkan atau menurunkannya (abu-abu = belum diisi). Ditambah puluhan kata lain yang pengaruhnya kecil. '
            f'Ini pola di data, bukan sebab-akibat.</p>')

# ---- profil profesi dari 200 iklan termirip (sama dengan mode "nama posisi")
C = D.clusters()
txt, _ = cluster_texts([ik["title"]], [ik["desc"]], C["cp"]["boiler"])
sim = C["Z"] @ np.asarray(C["cp"]["vec"].transform(txt)).ravel()
tetangga = np.argsort(sim)[::-1][:200]
klaster = D.klaster_dari_tetangga(sim)
ss.cluster_saya = klaster
cs = C["salary"].loc[klaster]
prem, _ = D.skills()
full = f"{ik['title']} . {ik['desc']}"
found = prem[[bool(r.search(full)) for r in prem.rx]]

T.rule(ink=True)
st.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Profil profesi</div>'
        f'<p class="gw-lead" style="margin-top:4px">Iklan ini termasuk jenis pekerjaan <strong style="color:{T.TINTA}">'
        f'{T.esc(cs.nama.lower())}</strong>: gaji tengahnya {T.usd(cs["median"])}, separuhnya antara {T.usd(cs.q25)} dan '
        f'{T.usd(cs.q75)}.' + (f' Keahlian yang sudah disebut di iklanmu: {T.esc(", ".join(map(T.awam, found.skill.head(8))))}.'
                               if len(found) else "") + '</p>')
T.rule()
profil.tampilkan(tetangga, ik["title"] or "ini", set(found.skill), pred=pred)

T.footer("Data AS 2024 · dolar AS · separuh tebakan meleset kurang dari 18% · masih berlaku di iklan 2025–2026. "
         "Perkiraan pasar, bukan nasihat gaji perorangan.")
st.page_link("halaman/hasil_penelitian.py", label="Hasil penelitian & batasan →")
