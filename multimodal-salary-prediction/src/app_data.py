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
        return np.array(json.loads(p.read_text())["log_residual_quantiles"])
    q = model()["meta"]["residual_log_quantiles"]
    return np.interp(np.arange(0.025, 1, 0.05), [0.10, 0.25, 0.5, 0.75, 0.90],
                     [q["q10"], q["q25"], 0.0, q["q75"], q["q90"]])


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
