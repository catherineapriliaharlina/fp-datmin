"""Pemuat model & hasil untuk aplikasi (di-cache Streamlit). Tidak melatih apa pun."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def model():
    pipe = joblib.load(ROOT / "models" / "fusion_ridge.joblib")
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    pre = pipe.named_steps["pre"]
    reg = pipe.named_steps["model"].regressor_
    return {"pipe": pipe, "meta": meta, "pre": pre, "names": pre.get_feature_names_out(),
            "coef": reg.coef_, "intercept": float(reg.intercept_)}


@st.cache_resource
def residual_quantiles() -> np.ndarray:
    """20 kuantil error log out-of-fold (scripts/build_app_assets.py); cadangan: dari 4 kuantil meta."""
    p = ROOT / "models" / "app_assets.json"
    if p.exists():
        return np.array(json.loads(p.read_text(encoding="utf-8"))["log_residual_quantiles"])
    q = model()["meta"]["residual_log_quantiles"]
    return np.interp(np.arange(0.025, 1, 0.05), [0.10, 0.25, 0.5, 0.75, 0.90],
                     [q["q10"], q["q25"], 0.0, q["q75"], q["q90"]])


@st.cache_resource
def skills_per_cluster() -> dict:
    """{klaster(str): [{skill, share, lift}, ...]} dari scripts/build_app_assets.py; kosong bila belum dibuat."""
    p = ROOT / "models" / "app_assets.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("skills_per_cluster", {}).get("per_cluster", {})
    return {}


@st.cache_resource
def skills():
    """Premi skill RQ2 (hanya yang signifikan) + pola regex untuk mendeteksi skill di teks."""
    sk = pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")
    prem = pd.read_csv(ROOT / "results" / "rq2" / "premi_skill.csv")
    allp = prem.copy()
    prem = prem[prem.signifikan].merge(sk[["skill", "pola"]], on="skill")
    prem["rx"] = [re.compile(x, re.I) for x in prem.pola]
    return prem.reset_index(drop=True), allp


@st.cache_resource
def clusters():
    cp = joblib.load(ROOT / "models" / "cluster_pipe.joblib")
    Z = np.load(ROOT / "models" / "similar_index.npz")["Z"].astype(np.float32)
    sim_meta = pd.read_parquet(ROOT / "models" / "similar_meta.parquet")
    lab = pd.read_csv(ROOT / "config" / "cluster_labels.csv", dtype={"nama_final": str}).fillna("")
    lab["nama"] = np.where(lab.nama_final.str.strip() != "", lab.nama_final, lab.nama_usulan)
    cs = (pd.read_csv(ROOT / "results" / "rq3" / "cluster_salary.csv").drop(columns=["nama"], errors="ignore")
          .merge(lab[["cluster", "nama"]], on="cluster"))      # nama dari config (nama_final menang)
    return {"cp": cp, "Z": Z, "sim_meta": sim_meta, "salary": cs.set_index("cluster")}


def klaster_dari_tetangga(sim: np.ndarray, k: int = 200) -> int:
    """Jenis pekerjaan = klaster mayoritas (berbobot kemiripan) dari k iklan paling mirip.
    Lebih stabil daripada KMeans langsung untuk teks pendek (klaster 15 banyak berisi iklan pendek/bertemplat
    yang mirip dengan teks pendek apa pun, jadi k kecil mudah salah)."""
    C = clusters()
    top = np.argsort(sim)[::-1][:k]
    w = pd.Series(np.clip(sim[top], 0, None), index=C["sim_meta"].cluster.values[top])
    return int(w.groupby(level=0).sum().idxmax())


def vektor_teks(judul: str, isi: str = ""):
    from salary_common import cluster_texts
    C = clusters()
    txt, _ = cluster_texts([judul], [isi], C["cp"]["boiler"])
    return np.asarray(C["cp"]["vec"].transform(txt)).ravel()


@st.cache_resource
def skill_flags():
    """Matriks (iklan x skill kamus) boolean, urutan baris = similar_meta. Dari scripts/build_app_assets.py."""
    import scipy.sparse as sp
    p = ROOT / "models" / "skill_flags.npz"
    if not p.exists():
        return None, []
    names = json.loads((ROOT / "models" / "app_assets.json").read_text(encoding="utf-8"))["skill_flags_kolom"]
    return sp.load_npz(p).tocsr(), names


@st.cache_data
def kamus() -> pd.DataFrame:
    """Kamus skill lengkap (config/skills.csv): skill, kategori, pola."""
    return pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")


def frekuensi_skill(top: np.ndarray) -> pd.DataFrame:
    """Porsi (%) iklan di `top` yang menyebut tiap skill kamus + lift (porsi / porsi di semua iklan)."""
    M, kolom = skill_flags()
    if M is None:
        return pd.DataFrame(columns=["skill", "share", "lift"])
    semua = np.asarray(M.mean(axis=0)).ravel()
    sh = np.asarray(M[top].mean(axis=0)).ravel()
    return pd.DataFrame({"skill": kolom, "share": sh * 100, "lift": sh / np.clip(semua, 1e-6, None)})


def saran_skill(top: np.ndarray, sudah: set[str] = frozenset(), n: int = 4, min_share: float = 3.0,
                min_premi: float = 5.0) -> pd.DataFrame:
    """Keahlian yang layak dipelajari untuk iklan/profesi yang tetangganya `top` (200 iklan termirip).

    Syarat: premi positif & signifikan (RQ2) minimal `min_premi`%, muncul di >= `min_share`% iklan tetangga,
    bukan gelar pendidikan (bukan keahlian yang bisa dipelajari dalam waktu singkat), belum disebut di iklan.
    Urutan relevansi = porsi x log(1 + lift): sering diminta DAN khas untuk jenis iklan ini.
    """
    prem, _ = skills()
    f = frekuensi_skill(top).merge(prem[["skill", "kategori", "premi_pct", "n_lowongan"]], on="skill")
    f = f[(f.premi_pct >= min_premi) & (f.share >= min_share) & (f.kategori != "Pendidikan") & ~f.skill.isin(sudah)]
    f = f.assign(skor=f.share * np.log1p(f.lift)).sort_values("skor", ascending=False)
    return f.head(n).reset_index(drop=True)


@st.cache_data
def reference() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "models" / "reference.parquet")


@st.cache_data
def results() -> dict:
    r = ROOT / "results"
    return {
        "rq1": pd.read_csv(r / "rq1" / "test_table.csv"),
        "rq1_boot": pd.read_csv(r / "rq1" / "bootstrap_delta.csv"),
        "rq2_info": json.loads((r / "rq2" / "model_info.json").read_text()),
        "rq3": json.loads((r / "rq3" / "kruskal.json").read_text()),
        "rq4": pd.read_csv(r / "rq4" / "rq4_table.csv"),
        "eda": pd.read_csv(r / "eda" / "ringkasan.csv"),
    }


@st.cache_data
def bahan_penelitian() -> dict:
    """Bahan tambahan halaman Hasil penelitian (scripts/build_hasil_penelitian.py + hasil RQ yang sudah ada).
    File yang belum dibuat bernilai None, supaya halaman tetap jalan dan bagian itu dilewati."""
    r = ROOT / "results"

    def baca(p: Path, fn):
        return fn(p) if p.exists() else None

    js = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    return {
        "rq1_contoh": baca(r / "rq1" / "contoh_iklan.json", js),
        "rq1_grup": baca(r / "rq1" / "per_group.csv", pd.read_csv),
        "rq1_cv": baca(r / "rq1" / "cv_table.csv", pd.read_csv),
        "rq2_susut": baca(r / "rq2" / "penyusutan.csv", pd.read_csv),
        "rq2_contoh": baca(r / "rq2" / "skill_contoh.csv", pd.read_csv),
        "rq3_peta": baca(r / "rq3" / "peta_2d.csv", pd.read_csv),
        "rq3_kata": baca(r / "rq3" / "cluster_terms.csv", pd.read_csv),
        "rq3_k": baca(r / "rq3" / "k_selection.csv", pd.read_csv),
        "rq4_konk": baca(r / "rq4" / "konkordansi.json", js),
        "rq4_ekstraksi": baca(r / "rq4" / "contoh_ekstraksi.csv", pd.read_csv),
        "rq4_presisi": baca(r / "rq4" / "extraction_precision.json", js),
        "rq4_drift": baca(r / "rq4" / "rq4_drift.csv", pd.read_csv),
    }
