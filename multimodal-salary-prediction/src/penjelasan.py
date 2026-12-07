"""Penjelasan prediksi Ridge dalam bahasa awam.

Kontribusi tiap fitur aktif ke log-gaji = nilai fitur x koefisien. Karena model linear di skala log,
efek tiap faktor bersifat perkalian: (exp(kontribusi) - 1) x 100% dari angka sementara.
Angka dasar = exp(intercept).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from salary_common import TABULAR_CAT
from tampilan import KERJA, LEVEL, SATUAN, STATE_FULL, esc

FIELD = {"exp": "Level", "work_type": "Tipe kerja", "remote": "Boleh remote", "state": "Negara bagian",
         "industry": "Industri", "company_size": "Ukuran perusahaan", "pay_period": "Cara gaji dihitung"}


def _tab_label(col: str, val: str) -> tuple[str, str, bool]:
    """(label panjang, label pendek, belum_diisi)"""
    if val == "Unknown":
        return f"{FIELD[col]} (belum diisi)", f"{FIELD[col].lower()} yang belum diisi", True
    if val == "infrequent_sklearn":
        return f"{FIELD[col]}: jarang muncul di data", FIELD[col].lower(), False
    if col == "exp":
        return f"Level {LEVEL.get(val, val).lower()}", f"level {LEVEL.get(val, val).lower()}", False
    if col == "work_type":
        return f"Kerja {KERJA.get(val, val).lower()}", f"kerja {KERJA.get(val, val).lower()}", False
    if col == "remote":
        return "Boleh remote", "boleh remote", False
    if col == "state":
        nama = STATE_FULL.get(val, val)
        return f"Lokasi di {nama}", nama, False
    if col == "industry":
        return f"Industri: {val}", f"industri {val}", False
    if col == "company_size":
        return f"Ukuran perusahaan {val} dari 7", "ukuran perusahaan", False
    if col == "pay_period":
        return f"Gaji dihitung {SATUAN.get(val, val).lower()}", f"gaji {SATUAN.get(val, val).lower()}", False
    return f"{col} = {val}", val, False


def _label(f: str) -> dict:
    if f.startswith("text__"):
        w = f[6:]
        return {"label": f"Kata “{w}”", "short": f"kata “{w}”", "jenis": "kata", "kosong": False, "kolom": None, "kata": w}
    body = f[5:]
    for c in sorted(TABULAR_CAT, key=len, reverse=True):
        if body.startswith(c + "_"):
            lab, short, kosong = _tab_label(c, body[len(c) + 1:])
            return {"label": lab, "short": short, "jenis": "info", "kosong": kosong, "kolom": c, "kata": None}
    return {"label": body, "short": body, "jenis": "info", "kosong": False, "kolom": None, "kata": None}


def kontribusi(m: dict, row: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Semua fitur aktif + efeknya, diurutkan dari paling menaikkan. Kembalikan juga angka dasar."""
    x = m["pre"].transform(row).tocsr()
    idx = x.indices
    c = x.data * m["coef"][idx]
    df = pd.DataFrame({"fitur": m["names"][idx], "log": c})
    df = df[~df.fitur.str.contains("salmask")].copy()
    lab = pd.DataFrame([_label(f) for f in df.fitur], index=df.index)
    df = pd.concat([df, lab], axis=1)
    df["pct"] = np.expm1(df.log) * 100
    return df.sort_values("log", ascending=False).reset_index(drop=True), float(np.exp(m["intercept"]))


def _alasan(r) -> str:
    if r.kosong:
        return "Isi di form supaya lebih tepat."
    naik = r.log > 0
    if r.jenis == "kata":
        return "Sering muncul di iklan bergaji lebih " + ("tinggi." if naik else "rendah.")
    if r.kolom == "state":
        return "Gaji di negara bagian ini umumnya lebih " + ("tinggi." if naik else "rendah.")
    if r.kolom == "pay_period":
        return "Iklan bergaji tahunan biasanya posisi tetap." if naik else "Iklan bergaji per jam biasanya level awal."
    return "Dibanding rata-rata iklan."


def faktor_utama(df: pd.DataFrame, n_naik: int = 3) -> list[dict]:
    """3 faktor yang paling menaikkan (bukan isian kosong) + 1 penurun (utamakan isian kosong yang bisa diperbaiki)."""
    naik = df[(df.log > 0) & ~df.kosong].head(n_naik)
    kosong = df[(df.log < 0) & df.kosong].sort_values("log")
    turun = kosong.head(1) if len(kosong) and kosong.pct.iloc[0] < -1 else df[df.log < 0].sort_values("log").head(1)
    out = []
    for _, r in pd.concat([naik, turun]).iterrows():
        out.append({"label": r.label, "short": r.short, "pct": r.pct, "naik": r.log > 0, "kosong": bool(r.kosong),
                    "alasan": _alasan(r)})
    return out


def judul_alasan(utama: list[dict]) -> str:
    naik = [u["short"] for u in utama if u["naik"]][:2]
    if len(naik) == 2:
        s = f"{naik[0]} dan {naik[1]} yang paling menaikkan"
    elif naik:
        s = f"{naik[0]} yang paling menaikkan"
    else:
        s = "Tidak ada faktor yang menaikkan secara berarti"
    return s[0].upper() + s[1:]


def rincian(df: pd.DataFrame, n: int = 16) -> pd.DataFrame:
    """Faktor dengan efek terbesar (positif dan negatif) untuk daftar 'Lihat semua'."""
    top = df.reindex(df.log.abs().sort_values(ascending=False).index).head(n)
    return top.sort_values("log", ascending=False)


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def tandai_iklan(desc: str, df: pd.DataFrame, n_kata: int = 6, max_kalimat: int = 3) -> str | None:
    """Potongan iklan (sudah di-escape) dengan kata yang paling menaikkan diberi tanda stabilo."""
    kata = df[(df.jenis == "kata") & (df.log > 0)].head(n_kata).kata.tolist()
    if not kata or not desc:
        return None
    kata = sorted(kata, key=len, reverse=True)
    rx = re.compile(r"\b(" + "|".join(r"\s+".join(map(re.escape, k.split())) for k in kata) + r")\b", re.I)
    pilih = [s for s in _SENT.split(desc) if s.strip() and rx.search(s)][:max_kalimat]
    if not pilih:
        return None
    out = [rx.sub(lambda mm: f'<mark class="gw-mark">{mm.group(0)}</mark>', esc(s.strip())) for s in pilih]
    return " … ".join(out)
