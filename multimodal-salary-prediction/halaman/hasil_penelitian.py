"""Halaman 2 — Hasil penelitian: 4 sub-halaman (RQ1–RQ4) dengan garis 4 node di atas. Tiap RQ berisi
jawaban dalam bahasa awam, grafik, dan detail teknis untuk penguji; RQ1 juga memuat alur data & aturan anti-kebocoran.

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
C = D.clusters()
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


# ---------------- garis 4 node: tiap RQ satu sub-halaman
ss = st.session_state
ss.setdefault("rq", 1)
NODES = [(1, "Info vs isi iklan"), (2, "Keahlian & gaji"), (3, "Jenis pekerjaan"), (4, "Masih berlaku?")]


def ke_rq(n: int):
    ss.rq = n


st.html(f"""<style>
.st-key-rq_stepper {{ position:relative; margin-top:26px; }}
.st-key-rq_stepper::before {{ content:""; position:absolute; left:12.5%; right:12.5%; top:21px;
    border-top:2px solid {T.TINTA}; z-index:0; }}
.st-key-rq_stepper [data-testid="stColumn"] {{ text-align:center; z-index:1; }}
.st-key-rq_stepper [data-testid="stColumn"] [data-testid="stVerticalBlock"] {{ align-items:center; gap:4px; }}
.st-key-rq_stepper [data-testid="stColumn"] [data-testid="stElementContainer"] {{ align-self:center; }}
.st-key-rq_stepper [data-testid="stButton"] {{ display:flex; justify-content:center; }}
.st-key-rq_stepper [data-testid="stButton"] button {{ width:44px; height:44px; min-height:44px; padding:0;
    border-radius:50% !important; border:2px solid {T.TINTA}; background:{T.KERTAS}; color:{T.TINTA};
    font-family:{T.MONO}; font-weight:600; }}
.st-key-rq_node_{ss.rq} button {{ background:{T.TINTA} !important; color:#FFFFFF !important; }}
.gw-node-lab {{ font-size:14px; line-height:1.3; color:{T.ABU}; margin-top:2px; }}
.gw-node-lab b {{ display:block; font-family:{T.MONO}; font-size:12px; font-weight:500; }}
</style>""")
with st.container(key="rq_stepper"):
    for col, (n, judul) in zip(st.columns(4), NODES):
        with col:
            st.button(str(n), key=f"rq_node_{n}", on_click=ke_rq, args=(n,), help=f"RQ{n}: {judul}")
            aktif = "color:" + T.TINTA + ";font-weight:600" if ss.rq == n else ""
            st.html(f'<div class="gw-node-lab" style="{aktif}"><b>RQ{n}</b>{judul}</div>')
rq = ss.rq

if rq == 1:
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

    T.rule()
    with st.expander("Detail teknis RQ1 (untuk penguji)"):
        st.markdown(
            f"- **Model:** TF-IDF judul + deskripsi (angka gaji di-masking, 1–2 gram, 20 ribu fitur) + one-hot atribut → "
            f"Ridge (alpha 3), target log-gaji. Split per perusahaan: train {T.num(mt['n_train'])}, test {T.num(mt['n_test'])}.\n"
            f"- **RQ1:** MAE {T.usd(mt['MAE'])}, MdAPE {str(mt['MdAPE_pct']).replace('.', ',')}%, R² log "
            f"{str(mt['R2_log']).replace('.', ',')}. Fusi − teks: ΔMAE {T.usd(d_fusi.dMAE_A_minus_B)} "
            f"(CI 95% bootstrap per perusahaan {T.usd(d_fusi.ci_lo)} s/d {T.usd(d_fusi.ci_hi)}).\n"
            f"- **Rentang & 20 titik:** rentang 80% = kuantil 10–90% error log out-of-fold di train (cakupan di test "
            f"{str(mt['coverage_p10_p90_pct']).replace('.', ',')}%); 20 titik = kuantil 2,5%, 7,5%, …, 97,5% error yang sama.\n"
            f"- **Kenapa angkanya segitu:** kontribusi = nilai fitur × koefisien Ridge; angka dasar = exp(intercept). Asosiasi.\n")

if rq == 2:
    # ---------------- Pertanyaan 2 (RQ2): keahlian & gaji
    T.rule()
    _, allp = D.skills()
    sig = allp[allp.signifikan].copy()
    contoh = sig[sig.skill == "Generative AI / LLM"]
    if len(contoh):
        g = contoh.iloc[0]
        kali_g = f"{g.beda_mentah_pct / 100 + 1:.1f}".replace(".", ",")
        lead = (f'Iklan yang meminta AI generatif punya gaji tengah {kali_g} kali iklan lain ({T.pct(g.beda_mentah_pct)}). Tapi sebagian besar beda itu datang dari level, lokasi, '
                f'dan industrinya. Setelah dibandingkan dengan lowongan yang selevel, bedanya tinggal '
                f'<strong style="color:{T.TINTA}">{T.pct(g.premi_pct)}</strong>.')
    else:
        lead = "Beda gaji kasar sering menyesatkan; yang kami tampilkan adalah beda setelah dibandingkan dengan lowongan selevel."
    st.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 2</div>'
            f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Keahlian apa yang berkaitan dengan gaji lebih tinggi?</h2>'
            f'<p class="gw-lead">{lead}</p>'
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

    T.rule()
    with st.expander("Detail teknis RQ2 (untuk penguji)"):
        st.markdown(
            f"- **RQ2:** regresi log-gaji pada flag {info['n_skill_kamus']} skill kamus, kontrol {', '.join(info['kontrol'])}; "
            f"SE cluster per perusahaan; signifikan setelah koreksi FDR 5%: {info['n_signifikan_fdr5']} dari {info['n_skill_diuji']}.\n"
            f"- **Profil profesi & saran keahlian:** dari 200 iklan paling mirip; 'sering diminta' = porsi iklan yang menyebut "
            f"keahlian (≥3%), dikelompokkan menjadi teknis, soft skill, serta pendidikan, lisensi & sertifikasi (Komisi & Target penjualan tidak ditampilkan: skema gaji, dan \"commission\" sering berarti Joint Commission); 'layak dipelajari' = keahlian berpremi signifikan ≥ +5% (RQ2), bukan gelar pendidikan, muncul di ≥3% iklan itu, diurutkan menurut porsi × log(1 + lift).\n")

if rq == 3:
    # ---------------- Pertanyaan 3 (RQ3): jenis pekerjaan
    T.rule()
    saya = st.session_state.get("cluster_saya")
    saya_label = "jenis pekerjaan iklan yang tadi kamu cek"
    cs = C["salary"].reset_index().sort_values("median", ascending=False)
    atas, bawah = cs.iloc[0], cs.iloc[-1]
    r2a = R["rq3"]["R2_log_gaji_senioritas_state"] * 100
    r2b = R["rq3"]["R2_log_gaji_senioritas_state_cluster"] * 100
    kali = atas["median"] / bawah["median"]

    kiri, kanan = st.columns([3, 1.3], gap="large", vertical_alignment="bottom")
    kali_s = f"{kali:.1f}".replace(".", ",")
    kiri.html(f'<div class="gw-mono" style="font-size:13px;color:{T.ABU}">Pertanyaan 3</div>'
              f'<h2 class="gw-h2" style="font-size:28px;font-weight:700;margin-top:4px">Apakah jenis pekerjaan membedakan gaji?</h2>'
              f'<p class="gw-lead"><strong style="color:{T.TINTA}">Ya.</strong> Gaji tengah pekerjaan {T.esc(atas.nama.lower())}, {T.usd(atas["median"])}, sekitar '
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

    T.rule()
    with st.expander("Detail teknis RQ3 (untuk penguji)"):
        st.markdown(
            f"- **RQ3:** KMeans (k = {rq3['k']}) pada vektor SVD teks (kalimat template dibuang); Kruskal-Wallis ε² = "
            f"{str(round(rq3['epsilon2'], 2)).replace('.', ',')}. Kemiripan iklan = cosine. Di aplikasi, jenis pekerjaan sebuah "
            f"iklan/profesi = klaster mayoritas (berbobot kemiripan) dari 200 iklan paling mirip.\n")

if rq == 4:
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

    T.rule()
    with st.expander("Detail teknis RQ4 (untuk penguji)"):
        st.markdown(
            f"- **RQ4:** model teks pada {T.num(n_us)} iklan bidang data AS 2025–2026 (sampel publik MotherDuck); label gaji "
            f"diekstrak dari teks, presisi ±94% (cek manual 100 iklan).")

# ---------------- sebelumnya / berikutnya
T.rule()
kb, _, kn = st.columns([1, 2, 1])
if rq > 1:
    kb.button(f"← RQ{rq - 1}: {NODES[rq - 2][1]}", on_click=ke_rq, args=(rq - 1,), key="rq_prev", width="stretch")
if rq < 4:
    kn.button(f"RQ{rq + 1}: {NODES[rq][1]} →", on_click=ke_rq, args=(rq + 1,), key="rq_next", width="stretch")

# ---------------- batasan + detail teknis
T.rule()
T.h2("Yang perlu diingat")
st.html('<ul style="margin:10px 0 0;padding-left:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
        'gap:6px 40px;font-size:15px;color:#3B414C"><li>Hanya iklan di Amerika Serikat, dalam dolar.</li>'
        '<li>Hanya iklan yang mau menyebut gaji (29% dari semua iklan).</li><li>Gaji per jam disetarakan ke gaji setahun penuh waktu.</li>'
        '<li>Semua temuan adalah pola di data, bukan sebab-akibat.</li></ul>')

T.footer("Final Project Penambangan Data · Catherine Aprilia H · Fauzan Tamma H.K · Rayyan Muhtar Ali<br>"
         "Data: Kaggle “LinkedIn Job Postings 2023–2024”; uji 2025–2026: sampel publik MotherDuck.")
