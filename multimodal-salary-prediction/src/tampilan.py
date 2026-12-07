"""Tampilan bersama aplikasi Gaji Wajar: palet, format angka, label bahasa awam, potongan HTML, grafik Altair.

Palet "Stabilo": kuning HANYA untuk hal yang berhubungan langsung dengan iklan/tawaran pengguna.
"""
from __future__ import annotations

import html

import altair as alt
import streamlit as st

from salary_common import STATE_NAMES

# ---------------------------------------------------------------- palet
KERTAS = "#FBFBF8"
TINTA = "#15171C"
ABU = "#575E6B"
ABU_MUDA = "#8B9099"
GARIS = "#DEDED7"
GARIS_TIPIS = "#ECECE6"
STABILO = "#FFD43B"
STABILO_MUDA = "#FFF1A8"
NAIK = "#23408E"      # biru tinta: menaikkan
TURUN = "#C93C12"     # merah bata: menurunkan
SERIF = "'Source Serif 4', Georgia, serif"
MONO = "'IBM Plex Mono', ui-monospace, monospace"

# ---------------------------------------------------------------- label bahasa awam
LEVEL = {"Internship": "Magang", "Entry level": "Pemula", "Associate": "Staf (associate)",
         "Mid-Senior level": "Menengah-senior", "Director": "Direktur", "Executive": "Eksekutif",
         "Unknown": "Tidak disebut"}
KERJA = {"Full-time": "Penuh waktu", "Part-time": "Paruh waktu", "Contract": "Kontrak", "Temporary": "Sementara",
         "Internship": "Magang", "Volunteer": "Relawan", "Other": "Lainnya", "Unknown": "Tidak disebut"}
SATUAN = {"YEARLY": "Per tahun", "HOURLY": "Per jam", "MONTHLY": "Per bulan", "WEEKLY": "Per minggu",
          "BIWEEKLY": "Per dua minggu", "Unknown": "Tidak disebut"}
STATE_FULL = {v: k for k, v in STATE_NAMES.items()} | {"Unknown": "Tidak disebut"}

# urutan pilihan dropdown yang masuk akal (bukan abjad Inggris / frekuensi data)
URUT_LEVEL = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive", "Unknown"]
URUT_KERJA = ["Full-time", "Part-time", "Contract", "Temporary", "Internship", "Volunteer", "Other"]
URUT_SATUAN = ["YEARLY", "MONTHLY", "BIWEEKLY", "WEEKLY", "HOURLY"]
URUT_UKURAN = ["Unknown", "1", "2", "3", "4", "5", "6", "7"]


def urut(pilihan: list[str], urutan: list[str]) -> list[str]:
    """Susun pilihan mengikuti `urutan`; yang tidak tercantum ditaruh di akhir (abjad)."""
    ada = [x for x in urutan if x in pilihan]
    return ada + sorted(x for x in pilihan if x not in urutan)


# nama keahlian yang masih istilah teknis -> bahasa awam (sisanya tampil apa adanya)
NAMA_AWAM = {
    "BLS": "Sertifikat bantuan hidup dasar (BLS)", "ACLS": "Sertifikat bantuan hidup lanjutan (ACLS)",
    "PALS": "Sertifikat bantuan hidup anak (PALS)", "Lisensi PE": "Lisensi insinyur profesional (PE)",
    "PLC": "Pemrograman mesin industri (PLC)", "CNA": "Sertifikat asisten perawat (CNA)",
    "BCBA": "Sertifikat terapi perilaku (BCBA)", "Phlebotomy": "Pengambilan darah (phlebotomy)",
    "Medical coding": "Pengodean rekam medis", "Kasir / cash handling": "Kasir",
    "Customer service": "Layanan pelanggan", "Litigasi": "Litigasi (perkara hukum)",
    "Generative AI / LLM": "AI generatif / LLM",
}


def awam(skill: str) -> str:
    return NAMA_AWAM.get(skill, skill)


def ukuran(v: str) -> str:
    return "Belum dipilih" if v == "Unknown" else f"{v} dari 7" + (" (paling kecil)" if v in ("0", "1") else " (paling besar)" if v == "7" else "")


# ---------------------------------------------------------------- format angka (gaya Indonesia)
def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def usd(x: float) -> str:
    return "$" + num(x)


def usd_ribu(x: float) -> str:
    return f"${x / 1000:,.0f} ribu".replace(",", ".")


def pct(p: float, d: int = 0) -> str:
    s = f"{abs(p):.{d}f}".replace(".", ",")
    return ("+" if p > 0 else "−" if p < 0 else "") + s + "%"


def esc(s) -> str:
    return html.escape(str(s), quote=True)


# ---------------------------------------------------------------- gaya global + potongan HTML
CSS = f"""
<style>
.block-container {{ max-width: 1160px; padding-top: 4.2rem; padding-bottom: 3rem; }}
.gw-mast {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:4px 24px;
           padding-bottom:10px; border-bottom:2px solid {TINTA}; margin-bottom:8px; }}
.gw-word {{ font-family:{SERIF}; font-weight:700; font-size:28px; line-height:1.1; letter-spacing:-0.01em; color:{TINTA}; }}
.gw-sub {{ font-size:14px; color:{ABU}; }}
.gw-h1 {{ font-family:{SERIF}; font-weight:700; font-size:44px; line-height:1.12; letter-spacing:-0.015em; margin:8px 0 0; color:{TINTA}; }}
.gw-h2 {{ font-family:{SERIF}; font-weight:600; font-size:22px; line-height:1.25; margin:0; color:{TINTA}; }}
.gw-lead {{ font-size:18px; color:#3B414C; margin:12px 0 0; max-width:720px; }}
.gw-note {{ font-size:13px; color:{ABU}; margin:6px 0 0; }}
.gw-rule {{ border-top:1px solid {GARIS}; margin:28px 0 14px; }}
.gw-rule-ink {{ border-top:2px solid {TINTA}; margin:44px 0 16px; }}
.gw-big {{ font-family:{SERIF}; font-weight:700; font-size:84px; line-height:1; letter-spacing:-0.025em; color:{TINTA}; }}
.gw-mono {{ font-family:{MONO}; }}
.gw-mark {{ background:rgba(255,212,59,.8); color:{TINTA}; border-radius:.9em .25em .8em .3em; padding:.04em .28em; margin:0 -.08em; }}
.gw-mark:nth-of-type(2n) {{ border-radius:.3em .9em .25em .8em; background:rgba(255,212,59,.68); }}
.gw-mark:nth-of-type(3n) {{ border-radius:.8em .3em .9em .25em; background:rgba(255,212,59,.86); }}
.gw-factor {{ border-top:3px solid; padding-top:10px; }}
.gw-row {{ display:grid; align-items:center; gap:10px; min-height:42px; border-bottom:1px solid {GARIS_TIPIS}; font-size:15px; }}
.gw-summary {{ display:flex; flex-wrap:wrap; gap:4px 16px; font-size:14px; padding:6px 0; color:{TINTA}; }}
.gw-foot {{ border-top:1px solid {TINTA}; margin-top:40px; padding-top:10px; font-size:13px; color:{ABU}; }}
div[data-testid="stExpander"] details {{ border-radius:3px; }}
/* form: kotak isian putih bersih di atas kertas, garis tinta tipis */
[data-testid="stTextArea"] > div, [data-testid="stTextInput"] > div > div,
[data-testid="stSelectbox"] [role="group"] {{ background:#FFFFFF !important; border-color:#B9BBB3 !important; }}
[data-testid="stTextArea"] > div:focus-within, [data-testid="stTextInput"] > div > div:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {{ border-color:{TINTA} !important; }}
[data-testid="stButton"] button p {{ line-height:1.35; }}
[data-testid="stWidgetLabel"] p {{ font-weight:600; font-size:14px; color:{TINTA}; }}
.gw-step {{ display:flex; align-items:baseline; gap:10px; margin:22px 0 2px; padding-top:12px; border-top:1px solid {GARIS}; }}
.gw-step-no {{ font-family:{MONO}; font-size:13px; color:{ABU}; }}
.gw-step-judul {{ font-family:{SERIF}; font-size:21px; font-weight:600; color:{TINTA}; }}
.gw-step-cat {{ font-size:13px; color:{ABU}; }}
.gw-hint {{ font-size:13px; color:{ABU}; margin:-6px 0 0; }}
.gw-aside {{ border-left:2px solid {TINTA}; padding-left:16px; }}
.gw-aside-judul {{ font-family:{SERIF}; font-size:19px; font-weight:600; color:{TINTA}; }}
.gw-list {{ margin:8px 0 0; padding-left:18px; font-size:14px; color:#3B414C; line-height:1.7; }}
</style>
"""


def setup():
    st.html(CSS)


def masthead(sub: str = "Perkiraan gaji lowongan kerja di AS, dibaca dari teks iklannya."):
    st.html(f'<div class="gw-mast"><div><div class="gw-word">Gaji Wajar</div>'
            f'<div class="gw-sub">{esc(sub)}</div></div></div>')


def rule(ink: bool = False):
    st.html(f'<div class="{"gw-rule-ink" if ink else "gw-rule"}"></div>')


def h2(text: str, note: str | None = None):
    st.html(f'<h2 class="gw-h2">{esc(text)}</h2>' + (f'<p class="gw-note">{esc(note)}</p>' if note else ""))


def footer(text_html: str):
    st.html(f'<div class="gw-foot">{text_html}</div>')


# ---------------------------------------------------------------- Altair
def alt_theme(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(font="IBM Plex Sans", background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=ABU, titleColor=ABU, labelFontSize=12, titleFontSize=12,
                            gridColor=GARIS_TIPIS, domainColor=TINTA, tickColor=TINTA, labelFont="IBM Plex Mono"))


AXIS_USD_K = "datum.value == 0 ? '$0' : '$' + format(datum.value / 1000, ',.0f') + 'k'"
