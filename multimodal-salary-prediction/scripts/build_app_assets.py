"""Bahan tambahan untuk aplikasi (tidak mengubah model).

Menghitung 20 kuantil error log out-of-fold di data TRAIN (kuantil 2,5%, 7,5%, ..., 97,5%)
untuk plot "20 kemungkinan" di halaman Cek gaji. Data test tidak disentuh.

Output: models/app_assets.json

Pakai:
    python scripts/build_app_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from salary_common import TARGET  # noqa: E402
from train_baseline import make_pipeline  # noqa: E402

QS = [round(0.025 + 0.05 * i, 3) for i in range(20)]


def main():
    df = pd.read_parquet(ROOT / "data" / "processed" / "clean.parquet")
    tr = df[df.split == "train"]
    oof = np.zeros(len(tr))
    for k in range(5):
        m = (tr.fold == k).values
        oof[m] = make_pipeline().fit(tr[~m], tr[TARGET][~m]).predict(tr[m])
        print(f"fold {k} selesai")
    log_res = np.log(tr[TARGET].values) - np.log(np.clip(oof, 1, None))
    out = {
        "keterangan": "Kuantil error log out-of-fold (5 fold, train saja). Titik ke-i = prediksi x exp(q_i).",
        "quantiles": QS,
        "log_residual_quantiles": [float(np.quantile(log_res, q)) for q in QS],
        "n_train": int(len(tr)),
    }
    (ROOT / "models" / "app_assets.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
