"""Halaman 2 — Cari profesi (untuk mahasiswa / pencari kerja).

Ketik nama posisi -> gaji tengah 200 iklan termirip, keahlian yang biasanya diminta (teknis / soft skill /
pendidikan, lisensi & sertifikasi), posisi yang berkaitan, dan keahlian yang layak dipelajari (premi RQ2).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

import app_data as D
import tampilan as T

T.setup()
T.masthead()
C = D.clusters()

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
            for _, r in g.iterrows()) or '<p class="gw-note">Jarang disebut di iklan sejenis.</p>'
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

T.footer("Sumber: 34.013 iklan lowongan LinkedIn di Amerika Serikat yang mencantumkan gaji, Maret–April 2024. "
         "Keahlian dihitung dari kamus 171 keahlian proyek ini.")
st.page_link("halaman/hasil_penelitian.py", label="Gambaran gaji per jenis pekerjaan & cara kami menghitungnya →")
