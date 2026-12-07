"""Halaman 2 — Hasil penelitian: 4 sub-halaman (RQ1–RQ4) dengan garis 4 node di atas.

Kerangka tiap RQ sama (pertanyaan + jawaban singkat → satu tampilan utama khas RQ itu → bukti pendukung →
"yang sempat membuat kami ragu" → kaitan dengan aplikasi → detail teknis), tapi tampilan utamanya berbeda:
  RQ1  Satu iklan, lima cara menebak   (teks iklan + garis angka)
  RQ2  Peta keahlian                   (sebaran: seberapa sering diminta × beda gaji selevel)
  RQ3  Peta 34 ribu iklan              (proyeksi 2D teks, warna = gaji) + kamus jenis pekerjaan
  RQ4  Garis waktu yang datar          (meleset per periode 2024 → 2026)

Semua angka dibaca dari results/ dan models/meta.json; bahan tambahan dari scripts/build_hasil_penelitian.py.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

T.setup()
T.masthead()
R = D.results()
B = D.bahan_penelitian()
C = D.clusters()
meta = D.model()["meta"]
mt = meta["metrics_test"]
rq1 = R["rq1"].set_index("model_set")
boot = R["rq1_boot"]
rq3 = R["rq3"]
info = R["rq2_info"]
rq4_all = R["rq4"]
rq4 = rq4_all[rq4_all.model == "teks"].set_index("data_uji")
_, ALLP = D.skills()
SIG = ALLP[ALLP.signifikan]


def mae(k):
    return float(rq1.loc[k, "MAE"])


def koma(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def ribu(x: float) -> str:
    return "$" + koma(x / 1000, 1).replace(",0", "") + " rb"


d_fusi = boot[(boot.A == "ridge|Fusi") & (boot.B == "ridge|Teks")].iloc[0]
R2A = rq3["R2_log_gaji_senioritas_state"] * 100
R2B = rq3["R2_log_gaji_senioritas_state_cluster"] * 100

st.html(f"""<style>
.rq-kicker {{ font-family:{T.MONO}; font-size:13px; color:{T.ABU}; }}
.rq-q {{ font-family:{T.SERIF}; font-size:24px; font-weight:600; line-height:1.3; margin:8px 0 0; color:#3B414C; max-width:760px; text-wrap:balance; }}
.rq-ans-word {{ font-family:{T.SERIF}; font-size:50px; font-weight:700; line-height:1.05; letter-spacing:-0.02em; color:{T.TINTA}; margin-top:10px; }}
.rq-ans-text {{ font-size:18px; line-height:1.6; color:#3B414C; max-width:680px; margin-top:12px; text-wrap:pretty; }}
@media (max-width:700px) {{ .rq-q {{ font-size:21px; }} .rq-ans-word {{ font-size:38px; }} .rq-ans-text {{ font-size:17px; }} }}
.rq-sec {{ display:flex; align-items:baseline; gap:12px; margin:46px 0 4px; padding-top:12px; border-top:1px solid {T.GARIS}; }}
.rq-sec-no {{ font-family:{T.MONO}; font-size:13px; color:{T.ABU}; }}
.rq-sec-h {{ font-family:{T.SERIF}; font-size:24px; font-weight:700; color:{T.TINTA}; margin:0; }}
.rq-sec-note {{ font-size:15px; color:#3B414C; margin:4px 0 0; max-width:760px; }}
.rq-iklan {{ border-top:2px solid {T.TINTA}; border-bottom:1px solid {T.GARIS}; padding:14px 0 16px; }}
.rq-iklan-judul {{ font-family:{T.SERIF}; font-size:24px; font-weight:700; line-height:1.2; transition:opacity .2s; }}
.rq-info {{ display:flex; flex-wrap:wrap; gap:4px 18px; margin:10px 0 12px; font-size:13px; transition:opacity .2s; }}
.rq-info span b {{ font-family:{T.MONO}; font-weight:500; color:{T.ABU}; font-size:11px; text-transform:uppercase;
                  letter-spacing:.04em; margin-right:5px; }}
.rq-desk {{ font-size:14.5px; line-height:1.65; color:#2B3038; transition:opacity .2s; }}
.rq-redup {{ opacity:.22; }}
.rq-coret {{ text-decoration:line-through; text-decoration-color:{T.ABU_MUDA}; }}
.rq-sensor {{ background:{T.TINTA}; color:{T.TINTA}; border-radius:2px; padding:0 2px; }}
.rq-angka-asli {{ color:{T.TURUN}; font-weight:600; border-bottom:2px solid {T.TURUN}; }}
.rq-jujur {{ border-left:3px solid {T.TINTA}; padding:4px 0 4px 20px; margin-top:46px; }}
.rq-jujur-lab {{ font-family:{T.MONO}; font-size:12px; color:{T.ABU}; text-transform:uppercase; letter-spacing:.06em; }}
.rq-jujur-h {{ font-family:{T.SERIF}; font-size:24px; font-weight:700; margin:4px 0 0; color:{T.TINTA}; }}
.rq-jujur p {{ font-size:15px; color:#3B414C; max-width:760px; margin:8px 0 0; }}
.rq-app {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 14px; margin-top:40px; padding:12px 0;
          border-top:1px solid {T.TINTA}; border-bottom:1px solid {T.GARIS}; font-size:15px; color:#3B414C; }}
.rq-app b {{ font-family:{T.MONO}; font-size:12px; font-weight:500; color:{T.ABU}; text-transform:uppercase; letter-spacing:.06em; }}
.rq-num {{ font-family:{T.SERIF}; font-weight:700; line-height:1.05; color:{T.TINTA}; }}
.rq-snip {{ font-size:14px; color:#3B414C; padding:8px 0; border-bottom:1px solid {T.GARIS_TIPIS}; }}
.rq-snip u {{ text-decoration-thickness:2px; text-underline-offset:3px; color:{T.TINTA}; font-weight:600; }}
.rq-kamus {{ border-top:2px solid {T.TINTA}; padding-top:12px; }}
.rq-kamus-h {{ font-family:{T.SERIF}; font-size:30px; font-weight:700; line-height:1.1; }}
.rq-kamus dl {{ padding:0; display:grid; grid-template-columns:112px minmax(0,1fr); gap:8px 18px; margin:14px 0 0; font-size:14.5px; }}
.rq-kamus dt {{ font-family:{T.MONO}; font-size:12px; color:{T.ABU}; padding-top:2px; }}
.rq-kamus dd {{ margin:0; color:#2B3038; }}
@media (max-width:700px) {{ .rq-kamus dl {{ grid-template-columns:1fr; gap:2px; }} .rq-kamus dd {{ margin-bottom:8px; }} }}
.rq-waffle {{ display:grid; grid-template-columns:repeat(10,9px); gap:2px; margin:10px 0 8px; }}
.rq-waffle i {{ width:9px; height:9px; background:{T.GARIS}; display:block; }}
.rq-waffle i.on {{ background:{T.TINTA}; }}
.rq-tabel {{ width:100%; border-collapse:collapse; font-size:14px; margin-top:12px; }}
.rq-tabel th {{ text-align:left; font-weight:500; font-size:12px; color:{T.ABU}; font-family:{T.MONO}; padding:6px 10px 6px 0;
               border-bottom:1px solid {T.TINTA}; }}
.rq-kv th {{ border-bottom:1px solid {T.GARIS_TIPIS}; vertical-align:top; padding-top:8px; }}
.rq-tabel td {{ padding:8px 10px 8px 0; border-bottom:1px solid {T.GARIS_TIPIS}; vertical-align:top; }}
</style>""")


# ---------------------------------------------------------------- potongan bersama
def kepala(n: int, tanya: str, jawab: str, kalimat: str):
    st.html(f'<div style="margin-top:34px"><div class="rq-kicker">Pertanyaan penelitian {n}</div>'
            f'<h2 class="rq-q">{tanya}</h2>'
            f'<div class="rq-ans-word">{jawab}</div><p class="rq-ans-text">{kalimat}</p></div>')


def bagian(no: str, judul: str, catatan: str | None = None):
    st.html(f'<div class="rq-sec"><span class="rq-sec-no">{no}</span><h3 class="rq-sec-h">{judul}</h3></div>'
            + (f'<p class="rq-sec-note">{catatan}</p>' if catatan else ""))


def ragu(judul: str, isi_html: str):
    st.html(f'<div class="rq-jujur"><div class="rq-jujur-lab">Yang sempat membuat kami ragu</div>'
            f'<h3 class="rq-jujur-h">{judul}</h3>{isi_html}</div>')


def di_aplikasi(teks: str):
    st.html(f'<div class="rq-app"><b>Di aplikasi</b><span>{teks}</span></div>')
    st.page_link("halaman/cek_gaji.py", label="Buka Gaji & profesi →")


def cek_sendiri(script: str, files: str):
    return f"- **Cek sendiri:** `python {script}` → `{files}`\n"


def leg(items: list[tuple[str, str]]) -> str:
    """Legenda kecil: [(swatch_html, teks)]."""
    return ('<div style="display:flex;flex-wrap:wrap;gap:6px 22px;font-size:13px;color:' + T.ABU + ';margin-top:10px">'
            + "".join(f'<span style="display:inline-flex;align-items:center;gap:8px">{sw}{t}</span>' for sw, t in items) + "</div>")


def bulat(warna: str, isi: bool = True, ukuran: int = 11) -> str:
    gaya = f"background:{warna}" if isi else f"border:1.5px solid {warna}"
    return f'<span style="display:inline-block;width:{ukuran}px;height:{ukuran}px;border-radius:50%;{gaya}"></span>'


def teks_segmen(seg: list[dict], sensor: bool) -> str:
    out = []
    for s in seg:
        t = T.esc(s["t"])
        if s["gaji"]:
            out.append(f'<span class="rq-sensor" title="Angka gaji disembunyikan dari komputer">{t}</span>' if sensor
                       else f'<span class="rq-angka-asli">{t}</span>')
        else:
            out.append(t)
    return "".join(out)


# ---------------------------------------------------------------- judul halaman + garis 4 node
st.html('<h1 class="gw-h1" style="max-width:820px">Bisakah gaji ditebak hanya dari iklan lowongannya?</h1>'
        '<p class="gw-lead">71% iklan lowongan di data kami tidak menyebut gaji. Kami mengajari komputer membaca '
        '34 ribu iklan yang menyebut gaji, lalu memintanya menebak gaji iklan yang belum pernah ia lihat. '
        'Empat pertanyaan, satu per halaman.</p>')

ss = st.session_state
ss.setdefault("rq", 1)
NODES = [(1, "Info vs isi iklan", "Isi iklan"),
         (2, "Keahlian & gaji", f"{info['n_signifikan_fdr5']} dari {info['n_skill_diuji']}"),
         (3, "Jenis pekerjaan", f"{R2A:.0f}% → {R2B:.0f}%"),
         (4, "Masih berlaku?", "Masih")]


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
.gw-node-lab i {{ display:block; font-style:normal; font-family:{T.SERIF}; font-size:17px; font-weight:700; color:{T.TINTA}; margin-top:2px; }}
</style>""")
with st.container(key="rq_stepper"):
    for col, (n, judul, jawab) in zip(st.columns(4), NODES):
        with col:
            st.button(str(n), key=f"rq_node_{n}", on_click=ke_rq, args=(n,), help=f"RQ{n}: {judul}")
            aktif = "color:" + T.TINTA + ";font-weight:600" if ss.rq == n else ""
            st.html(f'<div class="gw-node-lab" style="{aktif}"><b>RQ{n}</b>{judul}<i>{T.esc(jawab)}</i></div>')
rq = ss.rq


# =====================================================================================================================
# RQ1 — info lowongan vs isi iklan
# =====================================================================================================================
if rq == 1:
    kepala(1, "Mana yang lebih membantu menebak gaji: info lowongan atau isi iklannya?", "Isi iklan.",
           f'Info seperti level, lokasi, dan industri saja meleset rata-rata {T.usd(mae("ridge|T"))}. Dengan nama posisi '
           f'dan deskripsi pekerjaan, melesetnya turun ke {T.usd(mae("ridge|Teks"))}. Menggabungkan keduanya paling '
           f'tepat ({T.usd(mae("ridge|Fusi"))}), walau tambahannya kecil.')

    # ---------------- tampilan utama: satu iklan, lima cara menebak
    CJ = B["rq1_contoh"]
    TAHAP = [("Baseline median", "Tanpa melihat apa pun", set()),
             ("ridge|T", "Info lowongan saja", {"info"}),
             ("ridge|Judul", "Nama posisi saja", {"judul"}),
             ("ridge|Teks", "Nama posisi + deskripsi", {"judul", "desk"}),
             ("ridge|Fusi", "Semuanya", {"info", "judul", "desk"})]
    if CJ and CJ["contoh"]:
        bagian("01", "Satu iklan, lima cara menebak",
               "Ambil satu iklan dari data uji, yang belum pernah dilihat komputer. Lima cara menebak, masing-masing "
               "boleh membaca bagian iklan yang berbeda. Bagian yang pudar tidak dibaca oleh cara itu. "
               "Kotak hitam adalah angka gaji di deskripsi, yang selalu kami sembunyikan.")
        lab_contoh = {c["sebut"]: c for c in CJ["contoh"]}
        nama_pil = {"Perawat": "Perawat", "Software": "Programmer", "Ritel": "Ritel", "Hukum": "Pengacara",
                    "Meleset": "Yang meleset jauh"}
        pil = st.pills("Contoh iklan", list(lab_contoh), default=list(lab_contoh)[0], format_func=lambda s: nama_pil.get(s, s),
                       key="rq1_contoh")
        pil = pil or list(lab_contoh)[0]
        nomor = [f"{i + 1} · {t[1]}" for i, t in enumerate(TAHAP)]
        tahap = st.segmented_control("Cara menebak", nomor, default=nomor[-1], key="rq1_tahap") or nomor[-1]
        ti = nomor.index(tahap)
        c = lab_contoh[pil]
        lihat = TAHAP[ti][2]

        info_items = [("Level", T.LEVEL.get(c["level"], c["level"])), ("Negara bagian", T.STATE_FULL.get(c["state"], c["state"])),
                      ("Industri", c["industri"]), ("Tipe kerja", T.KERJA.get(c["tipe_kerja"], c["tipe_kerja"])),
                      ("Satuan gaji", T.SATUAN.get(c["satuan"], c["satuan"]))]
        info_html = "".join(f'<span class="{"" if "info" in lihat else "rq-coret"}"><b>{a}</b>{T.esc(b)}</span>'
                            for a, b in info_items)
        kiri, kanan = st.columns([1.25, 1], gap="large")
        kiri.html(f'<div class="rq-iklan">'
                  f'<div class="rq-iklan-judul {"" if "judul" in lihat else "rq-redup"}">{T.esc(c["judul"])}</div>'
                  f'<div class="rq-info {"" if "info" in lihat else "rq-redup"}">{info_html}</div>'
                  f'<div class="rq-desk {"" if "desk" in lihat else "rq-redup"}">{teks_segmen(c["deskripsi"], True)}</div>'
                  f'</div><p class="gw-note">Cuplikan awal deskripsi ({T.num(c["panjang_deskripsi"])} karakter penuh). '
                  f'Gaji per jam disetarakan ke gaji setahun penuh waktu.</p>')

        g = c["gaji"]
        tb = c["tebakan"]
        pts = pd.DataFrame({"i": range(1, 6), "nama": [t[1] for t in TAHAP], "x": [tb[t[0]] for t in TAHAP]})
        pts["aktif"] = pts.i == ti + 1
        pts["lab"] = pts.i.astype(str)
        sekarang = pts.iloc[ti]
        meleset = abs(sekarang.x - g) / g * 100
        xmax = max(pts.x.max(), g) * 1.15
        SX = alt.Scale(domain=[0, xmax], nice=False)
        base = alt.Chart(pts)
        garis = alt.layer(
            alt.Chart(pd.DataFrame({"a": [min(sekarang.x, g)], "b": [max(sekarang.x, g)]})).mark_rule(
                color=T.TURUN, strokeWidth=3).encode(x=alt.X("a:Q", scale=SX), x2="b:Q", y=alt.value(92)),
            alt.Chart(pd.DataFrame({"g": [g]})).mark_rule(color=T.TINTA, strokeWidth=2).encode(
                x=alt.X("g:Q", scale=SX), y=alt.value(30), y2=alt.value(120)),
            alt.Chart(pd.DataFrame({"g": [g], "t": ["gaji asli " + T.usd(g)]})).mark_text(
                align="center", dy=0, font="IBM Plex Mono", fontSize=12, fontWeight=600, color=T.TINTA).encode(
                x=alt.X("g:Q", scale=SX), y=alt.value(18), text="t:N"),
            base.transform_filter("!datum.aktif").mark_point(size=70, filled=True, fill=T.KERTAS, stroke=T.ABU_MUDA,
                                                            strokeWidth=1.5, opacity=1).encode(
                x=alt.X("x:Q", scale=SX, title=None, axis=alt.Axis(labelExpr=T.AXIS_USD_K, tickCount=5, grid=False, orient="bottom")),
                y=alt.value(92), tooltip=[alt.Tooltip("nama:N", title="Cara"), alt.Tooltip("x:Q", title="Tebakan", format="$,.0f")]),
            base.transform_filter("!datum.aktif").mark_text(font="IBM Plex Mono", fontSize=11, color=T.ABU, dy=-14).encode(
                x=alt.X("x:Q", scale=SX), y=alt.value(92), text="lab:N"),
            base.transform_filter("datum.aktif").mark_circle(size=220, color=T.TINTA, opacity=1).encode(
                x=alt.X("x:Q", scale=SX), y=alt.value(92),
                tooltip=[alt.Tooltip("nama:N", title="Cara"), alt.Tooltip("x:Q", title="Tebakan", format="$,.0f")]),
        ).properties(height=140)
        with kanan:
            st.html(f'<div class="rq-kicker">Cara {ti + 1}: {TAHAP[ti][1].lower()}</div>'
                    f'<div style="display:flex;gap:28px;flex-wrap:wrap;margin-top:6px">'
                    f'<div><div style="font-size:13px;color:{T.ABU}">Tebakan</div><div class="rq-num" style="font-size:40px">{T.usd(sekarang.x)}</div></div>'
                    f'<div><div style="font-size:13px;color:{T.ABU}">Meleset</div><div class="rq-num" style="font-size:40px;color:{T.TURUN if meleset > 25 else T.TINTA}">{koma(meleset, 0)}%</div></div></div>')
            st.altair_chart(T.alt_theme(garis), width="stretch")
            if ti == 0:
                st.html(f'<p class="gw-note">Tanpa membaca apa pun, tebakan terbaik adalah gaji tengah semua iklan bahan belajar: {T.usd(sekarang.x)}.</p>')
            if c["jenis"] == "meleset":
                st.html(f'<p class="gw-note"><strong style="color:{T.TINTA}">Tidak semua iklan bisa ditebak.</strong> '
                        f'Di iklan sales seperti ini, gaji sering bergantung pada komisi yang tidak tertulis jelas. '
                        f'Dari {T.num(mt["n_test"])} iklan uji, {koma(CJ["pct_lebih_40"])}% meleset lebih dari 40%; '
                        f'{koma(CJ["pct_dalam_25"])}% meleset kurang dari 25%.</p>')
            else:
                st.html('<p class="gw-note">Titik bernomor = keempat cara lain. Garis merah = jarak tebakan ke gaji asli. '
                        'Kelima cara adalah lima model terpisah, bukan satu model yang terus ditambah info.</p>')

    # ---------------- tangga
    bagian("02", "Rata-rata meleset untuk semua iklan uji",
           f"Dihitung pada {T.num(mt['n_test'])} iklan dari perusahaan yang tidak ikut dipelajari. Makin rendah makin baik.")
    tg = pd.DataFrame({"cara": [t[1] for t in TAHAP], "mae": [mae(t[0]) for t in TAHAP]})
    tg["i"] = range(5)
    tg["teks"] = tg.mae.map(T.usd)
    tg["selisih"] = [""] + [f"−{T.num(a - b)}" for a, b in zip(tg.mae[:-1], tg.mae[1:])]
    tg["akhir"] = tg.i == 4
    Xs = alt.X("cara:N", sort=tg.cara.tolist(), title=None, scale=alt.Scale(paddingInner=0.04, paddingOuter=0),
               axis=alt.Axis(labelAngle=0, labelFontSize=13, labelFont="IBM Plex Sans", labelColor=T.TINTA, labelLimit=170,
                             domain=True, ticks=False, labelPadding=8))
    SY = alt.Scale(domain=[0, tg.mae.max() * 1.22])
    tb_ = alt.Chart(tg)
    tangga = alt.layer(
        tb_.mark_bar().encode(x=Xs, y=alt.Y("mae:Q", scale=SY, axis=None),
                              color=alt.condition("datum.akhir", alt.value("#D5D8DE"), alt.value(T.GARIS_TIPIS))),
        tb_.mark_tick(thickness=3, bandSize=1, color=T.TINTA).encode(x=Xs, y="mae:Q"),
        tb_.mark_text(dy=-12, font="IBM Plex Mono", fontSize=14, fontWeight=600, color=T.TINTA).encode(x=Xs, y="mae:Q", text="teks:N"),
        tb_.mark_text(dy=-30, font="IBM Plex Mono", fontSize=12, color=T.NAIK).encode(x=Xs, y="mae:Q", text="selisih:N"),
    ).properties(height=300)
    st.altair_chart(T.alt_theme(tangga), width="stretch")
    st.html(f'<p class="gw-note">Angka biru = berapa dolar lebih dekat dibanding cara di kirinya. Selisih "semuanya" dan '
            f'"nama posisi + deskripsi" hanya {T.usd(abs(d_fusi.dMAE_A_minus_B))}, tapi konsisten: tetap ada setelah dicek '
            f'dengan pengambilan sampel ulang per perusahaan (95%: {T.usd(abs(d_fusi.ci_hi))} s/d {T.usd(abs(d_fusi.ci_lo))}).</p>')

    # ---------------- per level
    G = B["rq1_grup"]
    if G is not None:
        bagian("03", "Info lowongan paling menolong untuk posisi tinggi",
               "Iklan untuk direktur dan eksekutif cenderung samar soal pekerjaannya. Di situ, mengetahui level "
               "jabatannya memangkas meleset paling banyak. Untuk posisi pemula, deskripsi saja sudah cukup.")
        g = G[(G.kelompok == "exp") & (G.nilai != "Unknown")].copy()
        g["nama"] = g.nilai.map(T.LEVEL)
        g = g.set_index("nilai").loc[[x for x in T.URUT_LEVEL if x in set(g.nilai)]].reset_index()
        g["d"] = g["ridge|Teks"] - g["ridge|Fusi"]
        g["lab"] = g.apply(lambda r: f'{"−" if r.d > 0 else "+"}{T.num(abs(r.d))}  (n {T.num(r.n)})', axis=1)
        g["lo"] = g[["ridge|Teks", "ridge|Fusi"]].min(axis=1)
        g["hi"] = g[["ridge|Teks", "ridge|Fusi"]].max(axis=1)
        Yl = alt.Y("nama:N", sort=g.nama.tolist(), title=None,
                   axis=alt.Axis(labelLimit=220, labelFontSize=14, labelFont="IBM Plex Sans", labelColor=T.TINTA, domain=False, ticks=False, labelPadding=12))
        SXl = alt.Scale(domain=[0, g.hi.max() * 1.3])
        gb = alt.Chart(g)
        lv = alt.layer(
            gb.mark_rule(color="#C9CDD3", strokeWidth=2).encode(y=Yl, x=alt.X("lo:Q", scale=SXl), x2="hi:Q"),
            gb.mark_point(size=110, filled=True, fill=T.KERTAS, stroke=T.ABU_MUDA, strokeWidth=1.5, opacity=1).encode(
                y=Yl, x=alt.X("ridge|Teks:Q", scale=SXl)),
            gb.mark_circle(size=130, color=T.TINTA, opacity=1).encode(
                y=Yl, x=alt.X("ridge|Fusi:Q", scale=SXl, title="Rata-rata meleset",
                              axis=alt.Axis(labelExpr=T.AXIS_USD_K, orient="top", tickCount=6))),
            gb.mark_text(align="left", dx=12, font="IBM Plex Mono", fontSize=12, color=T.ABU).encode(y=Yl, x="hi:Q", text="lab:N"),
        ).properties(height=40 * len(g))
        st.html(leg([(bulat(T.ABU_MUDA, False), "nama posisi + deskripsi"), (bulat(T.TINTA), "semuanya (ditambah info lowongan)")]))
        st.altair_chart(T.alt_theme(lv), width="stretch")

    # ---------------- yang sempat membuat kami ragu
    bocor = CJ["bocor"] if CJ else None
    isi = (f'<p>Tanpa menyembunyikan angka gaji di deskripsi, komputer terlihat lebih tepat: rata-rata meleset '
           f'{T.usd(mae("ridge|Fusi tanpa masking"))}, bukan {T.usd(mae("ridge|Fusi"))}. Tapi itu bukan karena ia pintar. '
           f'{koma(CJ["pct_test_ada_dolar"]) if CJ else "70"}% iklan uji menulis angka dolar di deskripsinya, sering kali '
           f'rentang gajinya sendiri. Notebook awal tim kami juga begitu: $21.907 terlihat bagus, angka jujurnya $24.022.</p>')
    ragu("Angka yang lebih bagus, tapi kami tolak", isi)
    if bocor:
        k1, k2 = st.columns([1.3, 1], gap="large")
        k1.html(f'<div class="rq-kicker" style="margin-top:14px">Yang tertulis di iklan "{T.esc(bocor["judul"])}"</div>'
                f'<div class="rq-desk" style="margin-top:6px">{teks_segmen(bocor["cuplikan"], False)}</div>'
                f'<div class="rq-kicker" style="margin-top:14px">Yang dibaca komputer</div>'
                f'<div class="rq-desk" style="margin-top:6px">{teks_segmen(bocor["cuplikan"], True)}</div>')
        k2.html(f'<table class="rq-tabel rq-kv" style="margin-top:14px"><tr><th>Gaji asli</th><td class="gw-mono">{T.usd(bocor["gaji"])}</td></tr>'
                f'<tr><th>Komputer yang boleh membaca angka itu</th><td class="gw-mono" style="color:{T.TURUN}">{T.usd(bocor["tebakan_bocor"])}</td></tr>'
                f'<tr><th>Komputer yang jujur (angka disembunyikan)</th><td class="gw-mono">{T.usd(bocor["tebakan_jujur"])}</td></tr></table>'
                f'<p class="gw-note">Tebakan pertama hampir persis karena ia cukup mengambil nilai tengah rentang yang tertulis. '
                f'Pada iklan baru yang tidak menyebut gaji, kemampuan itu tidak ada gunanya.</p>')
    aturan = [("Jumlah pelamar dan jumlah dilihat tidak dipakai.",
               "Angka itu baru ada setelah iklan tayang, jadi tidak tersedia saat menebak gaji iklan baru."),
              ("Angka gaji di dalam teks iklan disembunyikan.", "Seperti contoh di atas."),
              ("Diuji pada perusahaan yang tidak ikut dipelajari.",
               "Kalau perusahaan yang sama ada di bahan belajar dan bahan uji, hasilnya tampak lebih bagus dari kenyataan.")]
    st.html(f'<div class="rq-kicker" style="margin-top:26px">Tiga aturan yang kami pegang</div>'
            f'<ol style="margin:6px 0 0;padding:0;list-style:none;border-top:1px solid {T.TINTA}">' + "".join(
                f'<li style="display:grid;grid-template-columns:40px minmax(0,1fr);gap:12px;padding:12px 0;border-bottom:1px solid {T.GARIS_TIPIS}">'
                f'<span class="gw-mono" style="color:{T.ABU}">0{i + 1}</span><span><strong>{a}</strong> '
                f'<span style="color:#3B414C">{b}</span></span></li>' for i, (a, b) in enumerate(aturan)) + "</ol>")

    di_aplikasi('Karena isi iklan paling membantu, form <em>Gaji &amp; profesi</em> menyediakan kolom '
                '"Deskripsi pekerjaan". Tanpa kolom itu, tebakan hanya memakai nama posisi dan info lowongan.')

    with st.expander("Detail teknis RQ1 (untuk penguji)"):
        st.markdown(
            f"- **Model:** TF-IDF judul + deskripsi (angka gaji di-masking, 1–2 gram, 20 ribu fitur) + one-hot atribut → "
            f"Ridge (alpha 3), target log-gaji. Split per perusahaan (GroupShuffleSplit): train {T.num(mt['n_train'])}, "
            f"test {T.num(mt['n_test'])}; tuning 5-fold GroupKFold di train.\n"
            f"- **Hasil:** MAE {T.usd(mt['MAE'])}, MdAPE {koma(mt['MdAPE_pct'])}%, R² log {koma(mt['R2_log'], 3)}. "
            f"Fusi − teks: ΔMAE {T.usd(d_fusi.dMAE_A_minus_B)} (CI 95% bootstrap per perusahaan {T.usd(d_fusi.ci_lo)} s/d "
            f"{T.usd(d_fusi.ci_hi)}). Iklan uji dengan galat ≤10%: {koma(CJ['pct_dalam_10']) if CJ else '-'}%.\n"
            f"- **Rentang & 20 titik:** rentang 80% = kuantil 10–90% error log out-of-fold di train (cakupan di test "
            f"{koma(mt['coverage_p10_p90_pct'])}%).\n"
            f"- **Contoh iklan di atas** dipilih otomatis dari data uji (kriteria di `scripts/build_hasil_penelitian.py`), "
            f"termasuk satu yang meleset jauh supaya tidak hanya menampilkan contoh bagus.\n"
            + cek_sendiri("scripts/rq1_ablation.py", "results/rq1/test_table.csv, bootstrap_delta.csv, per_group.csv"))
        tab = R["rq1"].copy()
        st.dataframe(tab[["model_set", "MAE", "MedAE", "MdAPE_pct", "R2_log"]].round(3), hide_index=True, width="stretch")


# =====================================================================================================================
# RQ2 — keahlian & gaji
# =====================================================================================================================
if rq == 2:
    kepala(2, "Keahlian apa yang berkaitan dengan gaji lebih tinggi?", f"{info['n_signifikan_fdr5']} dari {info['n_skill_diuji']} keahlian.",
           f'Terbukti berkaitan dengan gaji setelah dibandingkan dengan lowongan selevel: '
           f'{info["n_premi_positif_signifikan"]} menaikkan, {info["n_premi_negatif_signifikan"]} menurunkan. '
           f'Yang paling besar justru bukan keahlian teknologi, melainkan litigasi, lisensi insinyur, dan gelar doktor.')

    # ---------------- tampilan utama: peta keahlian
    bagian("01", "Peta keahlian",
           "Tiap titik satu keahlian. Ke kanan: makin sering diminta. Ke atas: makin tinggi gajinya dibanding lowongan "
           "selevel (level, negara bagian, industri, tipe kerja, cara gaji dihitung, dan ukuran perusahaan yang sama).")
    P = ALLP.copy()
    P["nama"] = P.skill.map(T.awam)
    P["arah"] = np.where(~P.signifikan, "tidak", np.where(P.premi_pct > 0, "naik", "turun"))
    opsi = SIG.sort_values("premi_pct", ascending=False).skill.tolist()
    pilih = st.selectbox("Cari keahlian", opsi, index=opsi.index("Generative AI / LLM") if "Generative AI / LLM" in opsi else 0,
                         format_func=T.awam, key="rq2_skill")
    sorot = set(pd.concat([SIG.nlargest(5, "premi_pct"), SIG.nsmallest(4, "premi_pct"), SIG.nlargest(3, "n_lowongan")]).skill) | {pilih}
    P["label"] = np.where(P.skill.isin(sorot), P.nama, "")
    P["dipilih"] = P.skill == pilih
    ymax = max(30, P.premi_pct.abs().max() + 3)
    SXp = alt.Scale(type="log", domain=[45, 12000], nice=False)
    SYp = alt.Scale(domain=[-ymax, ymax])
    tip = [alt.Tooltip("nama:N", title="Keahlian"), alt.Tooltip("premi_pct:Q", title="Selevel (%)", format="+.1f"),
           alt.Tooltip("ci_lo_pct:Q", title="CI bawah", format="+.1f"), alt.Tooltip("ci_hi_pct:Q", title="CI atas", format="+.1f"),
           alt.Tooltip("n_lowongan:Q", title="Jumlah iklan", format=",")]
    pb = alt.Chart(P)
    zona = pd.DataFrame({"x": [50, 11000, 50, 11000], "y": [ymax - 2, ymax - 2, -ymax + 2, -ymax + 2],
                         "t": ["jarang diminta · gaji lebih tinggi", "sering diminta · gaji lebih tinggi",
                               "jarang diminta · gaji lebih rendah", "sering diminta · gaji lebih rendah"],
                         "al": ["left", "right", "left", "right"]})
    lab_kw = dict(align="left", dx=8, dy=-6, font="IBM Plex Sans", fontSize=12)
    peta = alt.layer(
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#A8ADB6").encode(y=alt.Y("y:Q", scale=SYp)),
        alt.Chart(zona[zona.al == "left"]).mark_text(align="left", font="IBM Plex Mono", fontSize=11, color=T.ABU_MUDA).encode(
            x=alt.X("x:Q", scale=SXp), y=alt.Y("y:Q", scale=SYp), text="t:N"),
        alt.Chart(zona[zona.al == "right"]).mark_text(align="right", font="IBM Plex Mono", fontSize=11, color=T.ABU_MUDA).encode(
            x=alt.X("x:Q", scale=SXp), y=alt.Y("y:Q", scale=SYp), text="t:N"),
        pb.transform_filter("datum.dipilih").mark_rule(color=T.TINTA, strokeWidth=1.5).encode(
            x=alt.X("n_lowongan:Q", scale=SXp), y=alt.Y("ci_lo_pct:Q", scale=SYp), y2="ci_hi_pct:Q"),
        pb.transform_filter("datum.arah == 'tidak'").mark_point(size=34, filled=False, color="#B9BDC4", opacity=1).encode(
            x=alt.X("n_lowongan:Q", scale=SXp), y=alt.Y("premi_pct:Q", scale=SYp), tooltip=tip),
        pb.transform_filter("datum.arah != 'tidak'").mark_circle(size=70, opacity=0.9).encode(
            x=alt.X("n_lowongan:Q", scale=SXp, title="Jumlah iklan yang menyebut keahlian ini (skala log)",
                    axis=alt.Axis(values=[50, 100, 200, 500, 1000, 2000, 5000, 10000], format=",", grid=True)),
            y=alt.Y("premi_pct:Q", scale=SYp, title="Beda gaji selevel",
                    axis=alt.Axis(labelExpr="(datum.value > 0 ? '+' : '') + datum.value + '%'", grid=True)),
            color=alt.Color("arah:N", scale=alt.Scale(domain=["naik", "turun"], range=[T.NAIK, T.TURUN]), legend=None),
            tooltip=tip),
        pb.transform_filter("datum.dipilih").mark_point(size=360, filled=False, color=T.TINTA, strokeWidth=2, opacity=1).encode(
            x=alt.X("n_lowongan:Q", scale=SXp), y=alt.Y("premi_pct:Q", scale=SYp)),
        pb.transform_filter("datum.label != ''").mark_text(**lab_kw, stroke=T.KERTAS, strokeWidth=4, color=T.KERTAS).encode(
            x=alt.X("n_lowongan:Q", scale=SXp), y=alt.Y("premi_pct:Q", scale=SYp), text="label:N"),
        pb.transform_filter("datum.label != ''").mark_text(**lab_kw, color=T.TINTA).encode(
            x=alt.X("n_lowongan:Q", scale=SXp), y=alt.Y("premi_pct:Q", scale=SYp), text="label:N"),
    ).properties(height=520)
    st.html(leg([(bulat(T.NAIK), "gaji lebih tinggi, terbukti"), (bulat(T.TURUN), "gaji lebih rendah, terbukti"),
                 (bulat("#B9BDC4", False, 9), "belum terbukti (bisa kebetulan)")]))
    st.altair_chart(T.alt_theme(peta), width="stretch")

    # detail keahlian terpilih
    s = ALLP[ALLP.skill == pilih].iloc[0]
    arah = "lebih tinggi" if s.premi_pct > 0 else "lebih rendah"
    snip = B["rq2_contoh"]
    snip_html = ""
    if snip is not None:
        for r in snip[snip.skill == pilih].head(3).itertuples():
            t = T.esc(r.cuplikan).replace("[[", "<u>").replace("]]", "</u>")
            snip_html += f'<div class="rq-snip"><span class="gw-mono" style="font-size:12px;color:{T.ABU}">{T.esc(r.judul)}</span><br>…{t}…</div>'
    k1, k2 = st.columns([1, 1.3], gap="large")
    k1.html(f'<div class="rq-kicker">{T.esc(T.awam(pilih))} · {T.esc(s.kategori)}</div>'
            f'<div class="rq-num" style="font-size:56px;margin-top:4px;color:{T.NAIK if s.premi_pct > 0 else T.TURUN}">{T.pct(s.premi_pct, 1)}</div>'
            f'<p style="font-size:15px;color:#3B414C;margin:6px 0 0">Gaji iklan yang menyebut keahlian ini {arah} dibanding '
            f'lowongan selevel yang tidak menyebutnya. Rentang yang masuk akal: {T.pct(s.ci_lo_pct, 1)} s/d {T.pct(s.ci_hi_pct, 1)}.</p>'
            f'<table class="rq-tabel rq-kv"><tr><th>Jumlah iklan</th><td class="gw-mono">{T.num(s.n_lowongan)} ({koma(s.pct_lowongan)}%)</td></tr>'
            f'<tr><th>Gaji tengah, menyebut</th><td class="gw-mono">{T.usd(s.median_gaji_dengan)}</td></tr>'
            f'<tr><th>Gaji tengah, tidak menyebut</th><td class="gw-mono">{T.usd(s.median_gaji_tanpa)}</td></tr>'
            f'<tr><th>Beda kasar</th><td class="gw-mono">{T.pct(s.beda_mentah_pct, 1)}</td></tr></table>')
    k2.html(f'<div class="rq-kicker">Contoh kalimat di iklan</div>{snip_html or "<p class=gw-note>Belum ada contoh.</p>"}')

    # ---------------- penyusutan
    SU = B["rq2_susut"]
    if SU is not None:
        bagian("02", "Kenapa beda kasar menyesatkan",
               "Iklan yang meminta keahlian mahal biasanya juga untuk posisi senior, di kota besar, di industri bergaji "
               "tinggi. Setiap kali satu pembanding ditambahkan, sisa beda yang benar-benar menempel pada keahlian itu ikut berubah.")
        cerita = [x for x in SU.skill.unique()]
        sk2 = st.pills("Keahlian", cerita, default=cerita[0], format_func=T.awam, key="rq2_susut_pil") or cerita[0]
        d = SU[SU.skill == sk2].sort_values("urutan").copy()
        d["lab"] = d.premi_pct.map(lambda v: T.pct(v, 1))
        d["akhir"] = d.urutan == d.urutan.max()
        lo, hi = min(0, d.premi_pct.min()) - 8, max(0, d.premi_pct.max()) + 12
        SXs = alt.Scale(domain=[lo, hi])
        Ys = alt.Y("langkah:N", sort=d.langkah.tolist(), title=None,
                   axis=alt.Axis(labelLimit=320, labelFontSize=14, labelFont="IBM Plex Sans", labelColor=T.TINTA,
                                 domain=False, ticks=False, labelPadding=12))
        db = alt.Chart(d)
        warna_akhir = T.NAIK if d.premi_pct.iloc[-1] > 0 else T.TURUN
        susut = alt.layer(
            alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#A8ADB6").encode(x=alt.X("x:Q", scale=SXs)),
            db.mark_line(color="#B9BDC4", strokeWidth=2).encode(y=Ys, x=alt.X("premi_pct:Q", scale=SXs), order="urutan:Q"),
            db.mark_circle(size=120, opacity=1).encode(
                y=Ys, x=alt.X("premi_pct:Q", scale=SXs, title=None,
                              axis=alt.Axis(labelExpr="(datum.value > 0 ? '+' : '') + datum.value + '%'", orient="top")),
                color=alt.condition("datum.akhir", alt.value(warna_akhir), alt.value(T.ABU_MUDA))),
            db.mark_text(align="left", dx=12, font="IBM Plex Mono", fontSize=13).encode(
                y=Ys, x="premi_pct:Q", text="lab:N",
                color=alt.condition("datum.akhir", alt.value(T.TINTA), alt.value(T.ABU))),
        ).properties(height=44 * len(d))
        st.altair_chart(T.alt_theme(susut), width="stretch")
        st.html('<p class="gw-note">Baris terakhir sama dengan angka di peta. Baris pertama dihitung dengan regresi tanpa '
                'pembanding, jadi sedikit berbeda dari "beda kasar" berbasis gaji tengah di tabel di atas.</p>')

    # ---------------- cerita kesehatan
    kes = [("BLS", "perawat & tenaga medis berlisensi"), ("ACLS", "perawat IGD/ICU"),
           ("Phlebotomy", "petugas pengambil darah"), ("CNA", "asisten perawat")]
    kes = [(k, ket, ALLP[ALLP.skill == k].iloc[0]) for k, ket in kes if (ALLP.skill == k).any()]
    if len(kes) == 4:
        bagian("03", "Di bidang kesehatan, sertifikat bisa menaikkan atau menurunkan gaji",
               "Bidangnya sama, arahnya berlawanan. Sertifikat bantuan hidup biasanya diminta untuk perawat berlisensi; "
               "sertifikat pengambilan darah dan asisten perawat menandai posisi pendukung yang bergaji lebih rendah.")
        sel = "".join(
            f'<div style="padding:12px 18px 14px 0;border-top:2px solid {T.NAIK if r.premi_pct > 0 else T.TURUN}">'
            f'<div style="font-size:14px;font-weight:600">{T.esc(T.awam(k))}</div>'
            f'<div class="rq-num" style="font-size:38px;color:{T.NAIK if r.premi_pct > 0 else T.TURUN}">{T.pct(r.premi_pct, 1)}</div>'
            f'<div style="font-size:13px;color:{T.ABU}">biasanya untuk {ket} · {T.num(r.n_lowongan)} iklan</div></div>'
            for k, ket, r in kes)
        st.html(f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0 18px;margin-top:12px">{sel}</div>'
                f'<p class="gw-note">Secara keseluruhan, menambahkan {info["n_skill_diuji"]} keahlian ke pembanding menaikkan bagian '
                f'perbedaan gaji yang bisa dijelaskan dari {koma(info["R2_kontrol_saja"] * 100)}% menjadi {koma(info["R2"] * 100)}%.</p>')

    genai = ALLP[ALLP.skill == "Generative AI / LLM"]
    g_now = T.pct(genai.iloc[0].premi_pct, 1) if len(genai) else "+10,5%"
    g_n = T.num(genai.iloc[0].n_lowongan) if len(genai) else "211"
    ragu('"LLM" ternyata juga gelar hukum',
         f'<p>Pola pencarian untuk AI generatif awalnya juga menangkap kata "LLM" saja. Di 44 iklan hukum dan pajak, LLM '
         f'berarti <em>Master of Laws</em>, gelar magister hukum, yang memang bergaji tinggi. Akibatnya premi AI generatif '
         f'sempat terbaca +15,1%. Setelah "LLM" hanya dihitung bila ada konteks AI di sekitarnya, angkanya turun menjadi '
         f'<strong>{g_now}</strong> ({g_n} iklan). Keahlian lain berubah paling banyak 1,2 poin.</p>'
         f'<p>Pelajarannya: setiap pola keahlian kami cek dengan membaca contoh kalimatnya, seperti di panel '
         f'"Contoh kalimat di iklan" di atas.</p>')

    di_aplikasi('Daftar "Layak dipelajari" di profil profesi diambil dari keahlian di halaman ini: premi terbukti minimal '
                '+5%, bukan gelar pendidikan, dan sering muncul di 200 iklan yang paling mirip.')

    with st.expander(f"Semua {len(SIG)} keahlian yang terbukti berkaitan"):
        tab = SIG.assign(nama=SIG.skill.map(T.awam)).sort_values("premi_pct", ascending=False)[
            ["nama", "kategori", "premi_pct", "ci_lo_pct", "ci_hi_pct", "beda_mentah_pct", "n_lowongan"]]
        st.dataframe(tab.rename(columns={"nama": "Keahlian", "kategori": "Bidang", "premi_pct": "Selevel (%)", "ci_lo_pct": "CI bawah",
                                         "ci_hi_pct": "CI atas", "beda_mentah_pct": "Kasar (%)", "n_lowongan": "Jumlah iklan"}).round(1),
                     hide_index=True, width="stretch")
    with st.expander("Detail teknis RQ2 (untuk penguji)"):
        st.markdown(
            f"- **Model:** OLS log-gaji pada flag {info['n_skill_kamus']} skill kamus (regex di judul + deskripsi; diuji bila "
            f"≥{info['min_support']} iklan → {info['n_skill_diuji']}), kontrol {', '.join(info['kontrol'])} (industri: 30 teratas). "
            f"SE robust cluster per perusahaan; FDR Benjamini-Hochberg 5%: {info['n_signifikan_fdr5']} signifikan. "
            f"Premi = exp(β) − 1. R² {koma(info['R2'], 3)} (kontrol saja {koma(info['R2_kontrol_saja'], 3)}).\n"
            f"- **Penyusutan:** OLS bertahap (titik saja, tanpa SE); langkah terakhir = model penuh di atas.\n"
            f"- **Asosiasi, bukan sebab:** keahlian bisa menandai jenis posisi yang memang bergaji tinggi.\n"
            + cek_sendiri("scripts/rq2_skills.py", "results/rq2/premi_skill.csv, model_info.json")
            + cek_sendiri("scripts/build_hasil_penelitian.py --hanya rq2", "results/rq2/penyusutan.csv"))


# =====================================================================================================================
# RQ3 — jenis pekerjaan
# =====================================================================================================================
if rq == 3:
    cs = C["salary"].reset_index().sort_values("median", ascending=False)
    atas, bawah = cs.iloc[0], cs.iloc[-1]
    kali_s = koma(atas["median"] / bawah["median"])
    kepala(3, "Apakah jenis pekerjaan membedakan gaji?", "Ya, kuat.",
           f'Gaji tengah pekerjaan {T.esc(atas.nama.lower())} ({T.usd(atas["median"])}) sekitar {kali_s} kali pekerjaan '
           f'{T.esc(bawah.nama.lower())} ({T.usd(bawah["median"])}). Kelompok pekerjaan ini kami bentuk hanya dari isi '
           f'iklan, tanpa melihat gajinya.')

    saya = ss.get("cluster_saya")
    nama_cl = cs.set_index("cluster").nama
    opsi = [None] + cs.cluster.tolist()
    if "rq3_sorot" not in ss and saya is not None:
        ss.rq3_sorot = int(saya)

    # ---------------- tampilan utama: peta
    PT = B["rq3_peta"]
    bagian("01", "Peta 34 ribu iklan",
           "Tiap titik satu iklan (kami tampilkan 4.000 sampel). Iklan yang isinya mirip letaknya berdekatan. "
           "Posisi titik hanya ditentukan oleh teks, tetapi warnanya adalah gaji. Wilayah biru tua dan pucat terpisah "
           "dengan sendirinya.")
    sor = st.selectbox("Sorot jenis pekerjaan", opsi, key="rq3_sorot",
                       format_func=lambda v: "Tidak ada (warna = gaji)" if v is None else
                       nama_cl[v] + ("  · iklan yang tadi kamu cek" if saya is not None and v == saya else ""))
    if PT is not None:
        P = PT.copy()
        P["nama"] = P.cluster.map(nama_cl)
        cen = P.groupby("cluster").agg(x=("x", "median"), y=("y", "median")).reset_index()
        cen["nama"] = cen.cluster.map(nama_cl)
        ax = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
        SXm = alt.Scale(domain=[P.x.min() - 2, P.x.max() + 2], nice=False)
        SYm = alt.Scale(domain=[P.y.min() - 2, P.y.max() + 2], nice=False)
        tip = [alt.Tooltip("judul:N", title="Iklan"), alt.Tooltip("nama:N", title="Jenis"), alt.Tooltip("gaji:Q", title="Gaji", format="$,.0f")]
        pb = alt.Chart(P)
        if sor is None:
            titik = pb.mark_circle(size=16, opacity=0.8).encode(
                x=alt.X("x:Q", scale=SXm, axis=ax), y=alt.Y("y:Q", scale=SYm, axis=ax),
                color=alt.Color("gaji:Q", scale=alt.Scale(type="log", domain=[35000, 180000], range=["#E1E3E8", T.NAIK], clamp=True),
                                legend=None), tooltip=tip)
            lab_cen = cen
        else:
            warna = T.STABILO if saya is not None and sor == saya else T.TINTA
            P["kena"] = P.cluster == sor
            pb = alt.Chart(P)
            titik = alt.layer(
                pb.transform_filter("!datum.kena").mark_circle(size=14, color="#D5D8DE", opacity=0.7).encode(
                    x=alt.X("x:Q", scale=SXm, axis=ax), y=alt.Y("y:Q", scale=SYm, axis=ax), tooltip=tip),
                pb.transform_filter("datum.kena").mark_circle(size=22, color=warna, opacity=0.95,
                                                             stroke=T.TINTA if warna == T.STABILO else None,
                                                             strokeWidth=0.4).encode(
                    x=alt.X("x:Q", scale=SXm, axis=ax), y=alt.Y("y:Q", scale=SYm, axis=ax), tooltip=tip),
            )
            kena = P[P.kena]
            lab_cen = pd.DataFrame({"x": [kena.x.median()], "y": [kena.y.max() + 3], "nama": [nama_cl[sor]]})
        lk = dict(font="IBM Plex Sans", fontSize=12, fontWeight=600)
        peta = alt.layer(
            titik,
            alt.Chart(lab_cen).mark_text(**lk, stroke=T.KERTAS, strokeWidth=4, color=T.KERTAS).encode(
                x=alt.X("x:Q", scale=SXm), y=alt.Y("y:Q", scale=SYm), text="nama:N"),
            alt.Chart(lab_cen).mark_text(**lk, color=T.TINTA).encode(x=alt.X("x:Q", scale=SXm), y=alt.Y("y:Q", scale=SYm), text="nama:N"),
        ).properties(height=560)
        if sor is None:
            st.html(f'<div style="display:flex;align-items:center;gap:10px;font-size:13px;color:{T.ABU};margin-top:8px">'
                    f'<span class="gw-mono">$35 rb</span><span style="display:inline-block;width:160px;height:8px;'
                    f'background:linear-gradient(90deg,#E1E3E8,{T.NAIK})"></span><span class="gw-mono">$180 rb+</span>'
                    f'<span>gaji setahun</span></div>')
        st.altair_chart(T.alt_theme(peta), width="stretch")
        st.html('<p class="gw-note">Label diletakkan di tengah tiap kelompok. Kelompok-kelompoknya saling tumpang tindih di '
                'pinggiran: batas antarjenis pekerjaan memang tidak tegas.</p>')

    # ---------------- rentang + kamus
    bagian("02", "Rentang gaji 17 jenis pekerjaan",
           "Titik = gaji tengah; garis = separuh lowongan di tengah. Pekerjaan bergaji per jam sudah disetarakan ke gaji "
           "setahun penuh waktu. Pilih satu jenis di kotak di atas untuk membuka entrinya.")
    cs["sorot"] = cs.cluster == sor
    cs["label_med"] = cs["median"].map(T.usd)
    Yj = alt.Y("nama:N", sort=cs.nama.tolist(), title=None, axis=alt.Axis(labelLimit=320, labelFontSize=13, labelFont="IBM Plex Sans",
                                                                         labelColor=T.TINTA, domain=False, ticks=False, labelPadding=12))
    Xj = alt.X("q25:Q", scale=alt.Scale(domain=[0, 240000]), title="Gaji setahun (USD)",
               axis=alt.Axis(labelExpr=T.AXIS_USD_K, grid=True, tickCount=5, orient="top"))
    w_sorot = T.STABILO if saya is not None and sor == saya else T.TINTA
    tip = [alt.Tooltip("nama:N", title="Jenis"), alt.Tooltip("median:Q", title="Gaji tengah", format="$,.0f"),
           alt.Tooltip("q25:Q", title="Kuartil bawah", format="$,.0f"), alt.Tooltip("q75:Q", title="Kuartil atas", format="$,.0f"),
           alt.Tooltip("n:Q", title="Jumlah lowongan", format=",")]
    base = alt.Chart(cs)
    jobs = alt.layer(
        base.mark_rule(strokeWidth=7).encode(y=Yj, x=Xj, x2="q75:Q", tooltip=tip,
                                             color=alt.condition("datum.sorot", alt.value(w_sorot), alt.value("#C9CDD3"))),
        base.mark_circle(size=130, opacity=1).encode(y=Yj, x="median:Q", tooltip=tip,
                                                     color=alt.condition("datum.sorot", alt.value("#FFFFFF" if w_sorot == T.TINTA else T.TINTA),
                                                                         alt.value(T.TINTA))),
        base.mark_text(align="left", dx=12, font="IBM Plex Mono", fontSize=12, color=T.ABU).encode(y=Yj, x="q75:Q", text="label_med:N"),
    ).properties(height=36 * len(cs))
    kiri, kanan = st.columns([1.35, 1], gap="large")
    kiri.altair_chart(T.alt_theme(jobs), width="stretch")
    KT = B["rq3_kata"]
    entri = sor if sor is not None else int(atas.cluster)
    r = cs.set_index("cluster").loc[entri]
    kt = KT.set_index("cluster").loc[entri] if KT is not None and entri in set(KT.cluster) else None
    dl = ""
    if kt is not None:
        dl += f'<dt>kata paling khas</dt><dd class="gw-mono" style="font-size:13px">{T.esc(kt.kata_khas)}</dd>'
        dl += f'<dt>judul tersering</dt><dd>{T.esc(kt.judul_tersering.replace(" | ", " · "))}</dd>'
        dl += f'<dt>industri tersering</dt><dd>{T.esc(kt.industri_tersering.replace(" | ", " · "))}</dd>'
    dl += (f'<dt>gaji tengah</dt><dd><strong>{T.usd(r["median"])}</strong>; separuh lowongan antara '
           f'{T.usd(r.q25)} dan {T.usd(r.q75)}</dd>'
           f'<dt>digaji per jam</dt><dd>{koma(r.pct_hourly, 0)}% lowongan</dd>'
           f'<dt>menengah-senior ke atas</dt><dd>{koma(r.pct_mid_senior_ke_atas, 0)}% lowongan</dd>')
    kanan.html(f'<div class="rq-kamus"><div class="rq-kicker">Entri · kelompok {entri} · {T.num(r.n)} iklan</div>'
               f'<div class="rq-kamus-h">{T.esc(r.nama)}</div><dl>{dl}</dl></div>'
               + ('<p class="gw-note">Belum ada jenis yang disorot; yang ditampilkan jenis bergaji tertinggi.</p>' if sor is None else ""))

    # ---------------- seberapa banyak dijelaskan
    bagian("03", "Seberapa banyak perbedaan gaji yang dijelaskan jenis pekerjaan",
           "Bagian perbedaan gaji antar-lowongan yang bisa dijelaskan oleh level jabatan dan negara bagian saja, lalu "
           "setelah jenis pekerjaan ikut dihitung.")
    st.html(f'<div style="display:flex;height:34px;margin-top:14px;border:1px solid {T.TINTA}">'
            f'<div style="width:{R2A:.1f}%;background:{T.TINTA}"></div>'
            f'<div style="width:{R2B - R2A:.1f}%;background:{T.NAIK}"></div><div style="flex:1;background:{T.KERTAS}"></div></div>'
            f'<div style="display:grid;grid-template-columns:{R2A:.1f}% {R2B - R2A:.1f}% 1fr;font-size:13px;margin-top:6px">'
            f'<div><span class="rq-num" style="font-size:24px">{R2A:.0f}%</span><br><span style="color:{T.ABU}">level &amp; lokasi</span></div>'
            f'<div style="padding-left:8px"><span class="rq-num" style="font-size:24px;color:{T.NAIK}">+{R2B - R2A:.0f}%</span><br>'
            f'<span style="color:{T.ABU}">jenis pekerjaan</span></div>'
            f'<div style="padding-left:8px;text-align:right"><span class="rq-num" style="font-size:24px;color:{T.ABU}">{100 - R2B:.0f}%</span><br>'
            f'<span style="color:{T.ABU}">belum terjelaskan</span></div></div>')

    # kejutan: perawat
    rn = cs[cs.nama.str.contains("Perawat")]
    ak = cs[cs.nama.str.contains("Akuntansi")]
    if len(rn) and len(ak):
        rn, ak = rn.iloc[0], ak.iloc[0]
        st.html(f'<div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:24px;margin-top:30px;'
                f'padding-top:14px;border-top:1px solid {T.GARIS}"><div class="rq-num" style="font-size:30px">'
                f'Digaji per jam tidak berarti bergaji rendah.</div><p style="font-size:15px;color:#3B414C;margin:0">'
                f'{koma(rn.pct_hourly, 0)}% lowongan {T.esc(rn.nama.lower())} digaji per jam, tetapi gaji tengah setahunnya '
                f'{T.usd(rn["median"])}, lebih tinggi daripada {T.esc(ak.nama.lower())} ({T.usd(ak["median"])}) yang hanya '
                f'{koma(ak.pct_hourly, 0)}% digaji per jam. Karena itu "satuan gaji" saja bukan penanda tingkat gaji yang baik.</p></div>')

    nama15 = nama_cl.get(15, "kelompok 15")
    ragu("Satu kelompok ternyata keranjang sisa",
         f'<p><strong>{T.esc(nama15)}</strong> sebagian besar berisi iklan pendek atau bertemplat, yang mirip dengan '
         f'teks pendek apa pun. Karena itu, di aplikasi jenis pekerjaan sebuah iklan tidak ditentukan oleh satu kelompok '
         f'terdekat, melainkan oleh mayoritas dari 200 iklan yang paling mirip.</p>'
         f'<p>Sebelum dikelompokkan, {T.num(rq3["kalimat_template_dibuang"])} kalimat template (pernyataan kesetaraan '
         f'kesempatan kerja, tunjangan standar, dan sejenisnya) kami buang. Tanpa itu, kelompok terbentuk menurut gaya '
         f'tim HR, bukan menurut jenis pekerjaannya. Pemisahan antarkelompok tetap lemah (silhouette '
         f'{koma(rq3["silhouette"], 2)}), seperti yang terlihat di peta.</p>')

    di_aplikasi('Label "Jenis pekerjaan" di profil profesi berasal dari kelompok ini. Setelah kamu mengecek iklan di '
                '<em>Gaji &amp; profesi</em>, jenis pekerjaannya otomatis disorot kuning di peta dan rentang di atas.')

    with st.expander("Detail teknis RQ3 (untuk penguji)"):
        st.markdown(
            f"- **Klaster:** TF-IDF teks (kalimat template dibuang) → SVD 100 dimensi ({koma(rq3['svd_variance_explained'] * 100)}% "
            f"varians) → KMeans k = {rq3['k']} (dipilih dari silhouette + keterbacaan; tabel di bawah).\n"
            f"- **Uji:** Kruskal-Wallis H = {T.num(rq3['kruskal_H'])}, p < 0,001, ε² = {koma(rq3['epsilon2'], 2)} (efek besar). "
            f"R² log-gaji ~ senioritas + state: {koma(R2A)}% → + klaster: {koma(R2B)}%.\n"
            f"- **Peta:** t-SNE (cosine, perplexity 40) dari vektor SVD yang sama, 4.000 sampel acak; jarak antarkelompok yang "
            f"jauh di peta tidak bermakna kuantitatif.\n"
            + cek_sendiri("scripts/rq3_clusters.py", "results/rq3/cluster_salary.csv, cluster_terms.csv, kruskal.json")
            + cek_sendiri("scripts/build_hasil_penelitian.py --hanya rq3", "results/rq3/peta_2d.csv"))
        if B["rq3_k"] is not None:
            st.dataframe(B["rq3_k"].round(4), hide_index=True, width="stretch")


# =====================================================================================================================
# RQ4 — masih berlaku?
# =====================================================================================================================
if rq == 4:
    n_us = int(rq4.loc["MotherDuck AS 2025–26, peran data", "n"])
    kepala(4, "Apakah pola dari iklan 2024 masih berlaku untuk iklan 2025–2026?", "Masih.",
           f'Kami mengecek ulang dengan {T.num(n_us)} iklan bidang data dari 2025–2026, yang gajinya kami baca dari teks '
           f'iklannya. Ketepatan dalam persen tidak turun. Ini dicek untuk bidang data saja, karena hanya itu yang tersedia.')

    # ---------------- tampilan utama: garis waktu
    bagian("01", "Garis waktu yang datar",
           "Angka = batas meleset untuk separuh tebakan (separuh tebakan lebih dekat dari itu). Komputer hanya belajar "
           "dari iklan Maret–April 2024, lalu diuji pada iklan yang terbit sampai 2,5 tahun sesudahnya.")
    per = [("Iklan uji 2024", "LinkedIn 2024 test, peran data", "2024-04-07"),
           ("2025 Jan–Jun", "MotherDuck AS 2025 H1", "2025-04-01"),
           ("2025 Jul–Des", "MotherDuck AS 2025 H2", "2025-10-01"),
           ("2026 Jan–Agu", "MotherDuck AS 2026", "2026-04-30")]
    W = pd.DataFrame([{"lab": a, "t": pd.Timestamp(t), "m": rq4.loc[k, "MdAPE_pct"], "lo": rq4.loc[k, "MdAPE_pct_lo"],
                       "hi": rq4.loc[k, "MdAPE_pct_hi"], "n": int(rq4.loc[k, "n"])} for a, k, t in per])
    W["teks"] = W.m.map(lambda v: koma(v) + "%")
    W["bawah"] = W.lab + " · " + W.n.map(T.num) + " iklan"
    SXt = alt.Scale(domain=[pd.Timestamp("2024-01-01"), pd.Timestamp("2026-10-01")])
    SYt = alt.Scale(domain=[0, 30])
    wb = alt.Chart(W)
    Xt = alt.X("t:T", scale=SXt, title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False, labelFontSize=13))
    belajar = pd.DataFrame({"a": [pd.Timestamp("2024-03-24")], "b": [pd.Timestamp("2024-04-20")]})
    waktu = alt.layer(
        alt.Chart(belajar).mark_rect(color=T.GARIS, opacity=0.9).encode(x=alt.X("a:T", scale=SXt), x2="b:T"),
        alt.Chart(belajar.assign(t=["dipelajari: Mar–Apr 2024"])).mark_text(
            align="left", dx=8, font="IBM Plex Mono", fontSize=11, color=T.ABU).encode(x=alt.X("b:T", scale=SXt), y=alt.value(14), text="t:N"),
        wb.mark_errorbar(color=T.ABU_MUDA, thickness=2, ticks=True).encode(x=Xt, y=alt.Y("lo:Q", scale=SYt, title="Meleset, separuh tebakan (%)"), y2="hi:Q"),
        wb.transform_filter("datum.lab == 'Iklan uji 2024' || datum.lab == '2025 Jan–Jun'").mark_line(
            color=T.ABU_MUDA, strokeDash=[4, 4], strokeWidth=1.5).encode(x=Xt, y=alt.Y("m:Q", scale=SYt)),
        wb.transform_filter("datum.lab != 'Iklan uji 2024'").mark_line(color=T.TINTA, strokeWidth=2.5).encode(
            x=Xt, y=alt.Y("m:Q", scale=SYt)),
        wb.mark_circle(size=140, color=T.TINTA, opacity=1).encode(
            x=Xt, y=alt.Y("m:Q", scale=SYt, title="Meleset, separuh tebakan (%)",
                          axis=alt.Axis(labelExpr="datum.value + '%'", tickCount=4, grid=True)),
            tooltip=[alt.Tooltip("lab:N", title="Periode"), alt.Tooltip("m:Q", title="Meleset (%)", format=".1f"),
                     alt.Tooltip("lo:Q", title="CI bawah", format=".1f"), alt.Tooltip("hi:Q", title="CI atas", format=".1f"),
                     alt.Tooltip("n:Q", title="Jumlah iklan", format=",")]),
        wb.mark_text(dy=-22, font="IBM Plex Mono", fontSize=14, fontWeight=600, color=T.TINTA).encode(
            x=Xt, y=alt.Y("m:Q", scale=SYt), text="teks:N"),
        wb.mark_text(dy=26, font="IBM Plex Sans", fontSize=12, color=T.ABU).encode(x=Xt, y=alt.Y("m:Q", scale=SYt), text="bawah:N"),
    ).properties(height=340)
    st.altair_chart(T.alt_theme(waktu), width="stretch")
    st.html('<p class="gw-note">Garis putus-putus: tidak ada data antara April 2024 dan Januari 2025. Garis vertikal tipis = '
            'rentang 95% dari pengambilan sampel ulang.</p>')

    # ---------------- dolar vs persen
    a24 = rq4.loc["LinkedIn 2024 test, peran data"]
    a25 = rq4.loc["MotherDuck AS 2025–26, peran data"]
    bagian("02", "Meleset dalam dolar naik, dalam persen tidak",
           "Gaji iklan bidang data 2025–2026 jauh lebih tinggi daripada di data 2024 kami, sehingga selisih dolarnya "
           "otomatis ikut membesar. Yang menentukan adalah meleset relatif terhadap gajinya.")
    baris = [("Gaji tengah iklan", T.usd(a24.median_gaji_aktual), T.usd(a25.median_gaji_aktual)),
             ("Rata-rata meleset (dolar)", T.usd(a24.MAE), T.usd(a25.MAE)),
             ("Meleset, separuh tebakan (persen)", koma(a24.MdAPE_pct) + "%", koma(a25.MdAPE_pct) + "%")]
    st.html('<table class="rq-tabel"><tr><th></th><th>Iklan uji 2024, bidang data</th><th>2025–2026, bidang data</th></tr>' + "".join(
        f'<tr><td>{a}</td><td class="gw-mono">{b}</td><td class="gw-mono" style="font-weight:600">{c}</td></tr>' for a, b, c in baris)
        + "</table>")

    # ---------------- tanda awal
    DR = B["rq4_drift"]
    if DR is not None:
        bb = DR[(DR.model == "teks") & (DR.perbandingan == "2026 - 2025 H1") & (DR.metrik == "bias_median_pct")]
        if len(bb):
            bb = bb.iloc[0]
            b1 = rq4.loc["MotherDuck AS 2025 H1", "bias_median_pct"]
            b2 = rq4.loc["MotherDuck AS 2026", "bias_median_pct"]
            st.html(f'<div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:24px;margin-top:30px;'
                    f'padding-top:14px;border-top:1px solid {T.GARIS}"><div><div class="rq-kicker">Satu tanda awal</div>'
                    f'<div class="rq-num" style="font-size:34px;margin-top:4px">{T.pct(b1, 1)} → {T.pct(b2, 1)}</div></div>'
                    f'<p style="font-size:15px;color:#3B414C;margin:0">Pada awal 2025, tebakan komputer cenderung sedikit di '
                    f'bawah gaji asli; pada 2026 sedikit di atasnya. Pergeserannya {koma(bb.selisih)} poin (95%: '
                    f'{koma(bb.ci_lo)} s/d {koma(bb.ci_hi)}), kecil tetapi bukan kebetulan. Kalau aplikasi ini dipakai lebih '
                    f'lama, angka inilah yang perlu dipantau.</p></div>')

    # ---------------- Inggris: urutan
    K = B["rq4_konk"]
    if K:
        bagian("03", "Di Inggris, dolarnya tidak berlaku, tapi urutannya masih",
               "Gaji di Inggris dalam pound dan tingkatnya berbeda, jadi angka tebakan dolar tidak bisa dipakai di sana. "
               "Tapi apakah komputer masih tahu pekerjaan mana yang lebih mahal? Kami ambil pasangan iklan acak dan "
               "menghitung berapa pasang yang urutannya ditebak benar. Asal tebak = 50 dari 100.")
        blok = [("Iklan uji 2024, AS", K["LinkedIn 2024 test"]), ("Bidang data AS, 2025–26", K["US"]),
                ("Bidang data Inggris, 2025–26", K["UK"])]

        def waffle(p):
            on = int(round(p))
            return '<div class="rq-waffle">' + "".join(f'<i class="{"on" if i < on else ""}"></i>' for i in range(100)) + "</div>"

        st.html('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:18px;margin-top:14px">' + "".join(
            f'<div style="border-top:1px solid {T.TINTA};padding-top:10px"><div style="font-size:13px;color:{T.ABU}">{a}</div>'
            f'{waffle(p)}<div><span class="rq-num" style="font-size:30px">{p:.0f}</span>'
            f'<span style="font-size:14px;color:#3B414C"> dari 100 pasang benar</span></div></div>' for a, p in blok) + "</div>")

    # ---------------- yang sempat membuat kami ragu
    E = B["rq4_ekstraksi"]
    PR = B["rq4_presisi"]
    ragu("Kami hampir menyimpulkan bahwa modelnya memburuk",
         '<p>Uji coba pertama menunjukkan meleset naik dari 17% ke 19%. Ternyata penyebabnya bukan model, melainkan pembaca '
         'gaji kami sendiri. Iklan 2025–2026 tidak punya kolom gaji, jadi gajinya kami ambil dari teks. Versi pertama pembaca '
         'itu sering hanya mengambil batas bawah rentang, sehingga gaji "asli" terbaca terlalu rendah dan komputer terlihat '
         'meleset.</p>')
    if E is not None and len(E):
        e = E[E.pola.fillna("").str.contains(r"\$")].head(6)
        st.html('<table class="rq-tabel"><tr><th>Iklan</th><th>Rentang ditulis seperti</th><th>Versi 1 membaca</th>'
                '<th>Seharusnya (nilai tengah)</th></tr>' + "".join(
                    f'<tr><td>{T.esc(r.judul[:60])}</td><td class="gw-mono" style="font-size:13px">{T.esc(r.pola)}</td>'
                    f'<td class="gw-mono" style="color:{T.TURUN}">{T.usd(r.v1)}</td><td class="gw-mono">{T.usd(r.gaji_manual)}</td></tr>'
                    for r in e.itertuples()) + "</table>")
    if PR:
        ps = PR["per_set"]
        tahap = [("Versi 1", ps["A"].get("benar_v1"), "sampel A"), ("Versi 2", ps["B"].get("benar_v2"), "sampel B, baru"),
                 ("Versi 3 (dipakai)", ps["C"].get("benar_v3_sebelum_perbaikan_bug"), "sampel C, baru")]
        st.html(f'<p style="font-size:15px;color:#3B414C;margin:22px 0 0;max-width:760px">Pembaca gaji lalu kami perbaiki dua '
                f'kali. Setiap versi dinilai dengan 100 iklan baru yang kami baca manual, supaya tidak menilai diri sendiri '
                f'dengan contoh yang dipakai untuk memperbaikinya.</p>'
                f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;margin-top:10px;border-top:1px solid {T.TINTA}">'
                + "".join(f'<div style="padding:10px 14px 10px 0"><div style="font-size:13px;color:{T.ABU}">{a} · {c}</div>'
                          f'<div class="rq-num" style="font-size:34px">{b}<span style="font-family:IBM Plex Sans,sans-serif;font-weight:400;font-size:14px;color:{T.ABU}"> / 100 benar</span></div></div>'
                          for a, b, c in tahap) + "</div>")

    di_aplikasi('Estimasi di <em>Gaji &amp; profesi</em> memakai model yang dilatih dengan data 2024. Hasil di halaman ini '
                'adalah alasan kami menganggapnya masih layak untuk iklan hari ini, dengan catatan: yang dicek baru bidang data.')

    with st.expander("Detail teknis RQ4 (untuk penguji)"):
        st.markdown(
            f"- **Data uji:** sampel publik MotherDuck (iklan bidang data, 2025-01 s/d 2026-08), tidak pernah dipakai untuk "
            f"melatih. Gaji diekstrak dari teks (regex rentang → nilai tengah, disetahunkan); presisi ekstraksi 94% (v3, set C).\n"
            f"- **Model:** TF-IDF teks → Ridge (alpha sama dengan RQ1 'Teks'), dilatih di train LinkedIn 2024. Variasi + state "
            f"di tabel di bawah. CI = bootstrap 1.000×.\n"
            f"- **Urutan (konkordansi):** dari 300 ribu pasangan acak dengan gaji berbeda, % yang urutan tebakannya sama; "
            f"Spearman Inggris {koma(rq4.loc['MotherDuck Inggris 2025–26 (GBP), peran data', 'spearman'], 2)}.\n"
            + cek_sendiri("scripts/rq4_eval.py", "results/rq4/rq4_table.csv, rq4_drift.csv, extraction_precision.json")
            + cek_sendiri("scripts/build_hasil_penelitian.py --hanya rq4", "results/rq4/konkordansi.json, contoh_ekstraksi.csv"))
        st.dataframe(rq4_all[["model", "data_uji", "n", "MAE", "MdAPE_pct", "MdAPE_pct_lo", "MdAPE_pct_hi", "spearman",
                              "bias_median_pct"]].round(2), hide_index=True, width="stretch")


# ---------------- sebelumnya / berikutnya
T.rule()
kb, _, kn = st.columns([1, 2, 1])
if rq > 1:
    kb.button(f"← RQ{rq - 1}: {NODES[rq - 2][1]}", on_click=ke_rq, args=(rq - 1,), key="rq_prev", width="stretch")
if rq < 4:
    kn.button(f"RQ{rq + 1}: {NODES[rq][1]} →", on_click=ke_rq, args=(rq + 1,), key="rq_next", width="stretch")

# ---------------- batasan umum
T.rule()
T.h2("Yang perlu diingat")
st.html('<ul style="margin:10px 0 0;padding-left:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
        'gap:6px 40px;font-size:15px;color:#3B414C"><li>Hanya iklan di Amerika Serikat, dalam dolar.</li>'
        '<li>Hanya iklan yang mau menyebut gaji (29% dari semua iklan).</li><li>Gaji per jam disetarakan ke gaji setahun penuh waktu.</li>'
        '<li>Semua temuan adalah pola di data, bukan sebab-akibat.</li></ul>')

T.footer("Final Project Penambangan Data · Catherine Aprilia H · Fauzan Tamma H.K · Rayyan Muhtar Ali<br>"
         "Data: Kaggle “LinkedIn Job Postings 2023–2024”; uji 2025–2026: sampel publik MotherDuck.")
