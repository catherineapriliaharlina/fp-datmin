"""Bagian "Profil profesi" — dipakai di halaman Gaji & profesi, baik dari iklan maupun dari nama posisi.

Dari 200 iklan paling mirip: keahlian yang biasanya diminta (teknis / soft skill / pendidikan, lisensi &
sertifikasi), posisi yang berkaitan, dan keahlian yang layak dipelajari (premi RQ2).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

SOFT = {"Soft skill", "Bahasa"}
LISENSI = ["Registered nurse (RN)", "BLS", "ACLS", "PALS", "CNA", "BCBA"]      # lisensi/sertifikat kesehatan
BUKAN_SKILL = ["Komisi", "Target penjualan (quota)"]   # skema gaji, bukan keahlian; "commission" juga sering
                                                       # = "Joint Commission"/EEO Commission (salah tangkap)


def judul_pendek(t: str) -> str:
    t = re.sub(r"\s*[\(\[|].*$", "", str(t))            # buang "(Remote)", "| NYC", ...
    t = re.sub(r"\s+[-–—]\s+.*$", "", t)                # buang " - Kota/Divisi"
    return re.sub(r"\s+", " ", t).strip(" ,-")


def tampilkan(top: np.ndarray, label: str, sudah: set[str] = frozenset(), pred: float | None = None,
              sumber: str = "deskripsimu"):
    """Render profil profesi untuk tetangga `top`. `sudah` = keahlian yang sudah disebut di deskripsi (tidak disarankan
    lagi). `pred` = perkiraan gaji iklan (bila ada) untuk menunjukkan perkiraan kasar setelah keahlian ditambahkan."""
    C = D.clusters()
    n = len(top)
    prem, _ = D.skills()
    fr = D.frekuensi_skill(top).merge(D.kamus()[["skill", "kategori"]], on="skill")
    fr = fr.merge(prem[["skill", "premi_pct"]], on="skill", how="left")
    fr = fr[~fr.skill.isin(BUKAN_SKILL)].copy()
    fr["kelompok"] = np.select(
        [fr.kategori.isin(SOFT) | fr.skill.isin(["Stakeholder management", "Negosiasi"]),
         fr.kategori.isin({"Pendidikan", "Sertifikasi"}) | fr.skill.isin(LISENSI)],
        ["soft", "didik"], "teknis")

    # ---- yang biasanya diminta
    T.h2(f"Yang biasanya diminta untuk posisi “{label}”",
         f"Persen = berapa banyak dari {n} iklan yang mirip menyebutnya. Tanda ▲ = biasanya bergaji lebih tinggi "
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
            for _, r in g.iterrows()) or '<p class="gw-note">Jarang disebut di iklan sejenis.</p>'
        col.html(f'<div style="font-weight:600;font-size:15px;margin:8px 0 4px">{judul}</div>{isi}')
    st.html('<p class="gw-note" style="margin-top:10px">Daftar diambil dari kamus 171 keahlian proyek ini; keahlian di luar '
            'kamus tidak terhitung.</p>')

    # ---- posisi berkaitan + layak dipelajari
    T.rule()
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        nb = C["sim_meta"].iloc[top].copy()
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
        potensi = D.saran_skill(top, set(sudah), n=6)
        if len(potensi):
            nama3 = [T.awam(s) for s in potensi.skill.head(3)]
            T.h2("Layak dipelajari: " + (", ".join(nama3[:-1]) + " dan " + nama3[-1] if len(nama3) > 1 else nama3[0]),
                 "Sering diminta di iklan sejenis dan biasanya bergaji lebih tinggi dibanding lowongan selevel"
                 + (f", belum disebut di {sumber}." if sudah else "."))
            mx = potensi.premi_pct.max()
            baris = []
            for _, r in potensi.iterrows():
                ket = f"diminta di {r.share:.0f}% iklan mirip"
                if pred:
                    ket += f" · perkiraan jadi {T.usd(pred * (1 + r.premi_pct / 100))}"
                baris.append(
                    f'<div class="gw-row" style="grid-template-columns:minmax(0,1fr) 80px 52px;min-height:52px">'
                    f'<span style="min-width:0"><span style="display:block;font-weight:500;white-space:nowrap;overflow:hidden;'
                    f'text-overflow:ellipsis">{T.esc(T.awam(r.skill))}</span><span style="display:block;font-size:13px;'
                    f'color:{T.ABU}">{ket}</span></span>'
                    f'<span style="height:8px;background:{T.GARIS_TIPIS}"><span style="display:block;height:8px;'
                    f'width:{r.premi_pct / mx * 100:.0f}%;background:{T.NAIK}"></span></span>'
                    f'<span class="gw-mono" style="text-align:right;color:{T.NAIK}">{T.pct(r.premi_pct)}</span></div>')
            st.html("".join(baris) + '<p class="gw-note">Persen = beda gaji dibanding lowongan selevel (level, lokasi, industri '
                    'sama). Ini pola di data, bukan jaminan gaji naik.</p>')
        else:
            T.h2("Belum ada keahlian berpremi yang khas untuk posisi ini")
