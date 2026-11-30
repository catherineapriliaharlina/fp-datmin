"""Model dasar untuk aplikasi: fusi TF-IDF (judul + deskripsi masked) + tabular, Ridge, target log.

Ini BUKAN hasil akhir RQ1 (itu dari ablation + CV + bootstrap di notebook modeling);
ini model ringan untuk Streamlit, dilatih sesuai aturan rancangan:
split per perusahaan yang sudah dibekukan, tanpa kolom terlarang, angka gaji di teks di-masking.

Output:
    models/fusion_ridge.joblib   pipeline sklearn
    models/meta.json             metrik test, kuantil residual (untuk rentang), pilihan input
    models/reference.parquet     gaji train per senioritas/state/industri (untuk "posisi di pasar")

Pakai:
    python scripts/train_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import TABULAR_CAT, TARGET, TEXT_COL  # noqa: E402


def best_alpha() -> float:
    """Alpha Ridge terbaik untuk set Fusi dari hasil CV RQ1 (fallback 1.0)."""
    p = ROOT / "results" / "rq1" / "best_params.json"
    try:
        return float(json.loads(p.read_text())["ridge|Fusi"]["alpha"])
    except Exception:
        return 1.0


ALPHA = best_alpha()


def make_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                 stop_words="english"), TEXT_COL),
        ("tab", OneHotEncoder(handle_unknown="ignore", min_frequency=20), TABULAR_CAT),
    ])
    return Pipeline([("pre", pre), ("model", TransformedTargetRegressor(
        regressor=Ridge(alpha=ALPHA), func=np.log1p, inverse_func=np.expm1))])


def main():
    df = pd.read_parquet(ROOT / "data" / "processed" / "clean.parquet")
    tr, te = df[df.split == "train"], df[df.split == "test"]

    # residual out-of-fold di train -> rentang prediksi (log-scale)
    oof = np.zeros(len(tr))
    for k in range(5):
        m = (tr.fold == k).values
        p = make_pipeline().fit(tr[~m], tr[TARGET][~m])
        oof[m] = p.predict(tr[m])
    log_res = np.log(tr[TARGET].values) - np.log(np.clip(oof, 1, None))
    q = {f"q{int(x * 100)}": float(np.quantile(log_res, x)) for x in (0.10, 0.25, 0.75, 0.90)}

    pipe = make_pipeline().fit(tr, tr[TARGET])
    pred = pipe.predict(te)
    y = te[TARGET].values
    lo, hi = pred * np.exp(q["q10"]), pred * np.exp(q["q90"])
    metrics = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "MAE": round(float(mean_absolute_error(y, pred))),
        "MdAPE_pct": round(float(np.median(np.abs(pred / y - 1)) * 100), 1),
        "R2_log": round(float(r2_score(np.log(y), np.log(np.clip(pred, 1, None)))), 3),
        "coverage_p10_p90_pct": round(float(((y >= lo) & (y <= hi)).mean() * 100), 1),
        "baseline_median_MAE": round(float(mean_absolute_error(y, np.full(len(y), np.median(tr[TARGET]))))),
    }
    choices = {c: sorted(df[c].astype(str).unique().tolist()) for c in TABULAR_CAT}
    choices["industry_top"] = df.industry.value_counts().head(60).index.tolist()
    meta = {
        "model": f"TF-IDF(judul+deskripsi masked, 20k, 1-2gram) + OneHot tabular -> Ridge(alpha={ALPHA:g}, dari CV RQ1), target log1p",
        "trained_on": "LinkedIn Job Postings (Kaggle), AS, listed 2024-03-24..2024-04-20",
        "residual_log_quantiles": q, "metrics_test": metrics, "choices": choices,
        "rq4_note": "RQ4: pada 29.928 lowongan bidang data AS 2025-26 error relatif median model teks ~17,5% "
                    "(LinkedIn 2024: ~18%), urutan gaji sedikit melemah (Spearman 0,76 -> 0,74); median gaji "
                    "lowongan data 2025-26 $142k vs $105k di 2024. Lihat results/rq4/.",
    }
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(pipe, out / "fusion_ridge.joblib", compress=3)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    df[["exp", "state", "industry", "work_type", TARGET]].to_parquet(out / "reference.parquet", index=False)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
