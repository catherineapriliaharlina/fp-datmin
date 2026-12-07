"""Bahan tambahan untuk aplikasi (tidak mengubah model).

1. 20 kuantil error log out-of-fold di data TRAIN (kuantil 2,5%, 7,5%, ..., 97,5%)
   untuk plot "20 kemungkinan" di halaman Cek gaji. Data test tidak disentuh.
2. Keahlian khas per jenis pekerjaan (klaster RQ3), dari data TRAIN: untuk tiap klaster,
   keahlian berpremi positif & signifikan (RQ2) yang paling sering muncul dibanding rata-rata
   (lift = porsi di klaster / porsi di semua iklan; minimal muncul di 3% iklan klaster).
   Dipakai untuk saran "Kalau iklannya juga meminta..." agar relevan dengan jenis pekerjaannya.

Output: models/app_assets.json

Pakai:
    python scripts/build_app_assets.py                 # semua (±4 menit)
    python scripts/build_app_assets.py --skills-only   # hanya bagian 2 (±1 menit)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from salary_common import TARGET  # noqa: E402

QS = [round(0.025 + 0.05 * i, 3) for i in range(20)]
OUT = ROOT / "models" / "app_assets.json"


def residual_quantiles(df: pd.DataFrame) -> dict:
    from train_baseline import make_pipeline
    tr = df[df.split == "train"]
    oof = np.zeros(len(tr))
    for k in range(5):
        m = (tr.fold == k).values
        oof[m] = make_pipeline().fit(tr[~m], tr[TARGET][~m]).predict(tr[m])
        print(f"fold {k} selesai")
    log_res = np.log(tr[TARGET].values) - np.log(np.clip(oof, 1, None))
    return {
        "keterangan": "Kuantil error log out-of-fold (5 fold, train saja). Titik ke-i = prediksi x exp(q_i).",
        "quantiles": QS,
        "log_residual_quantiles": [float(np.quantile(log_res, q)) for q in QS],
        "n_train": int(len(tr)),
    }


def skills_per_cluster(df: pd.DataFrame, min_share: float = 0.03, top: int = 12) -> dict:
    tr = df[df.split == "train"][["job_id", "title", "description"]]
    tr = tr.merge(pd.read_parquet(ROOT / "models" / "similar_meta.parquet", columns=["job_id", "cluster"]), on="job_id")
    sk = pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")
    prem = pd.read_csv(ROOT / "results" / "rq2" / "premi_skill.csv")
    pos = prem[prem.signifikan & (prem.premi_pct > 0)].merge(sk[["skill", "pola"]], on="skill")
    text = tr.title.fillna("") + " . " + tr.description.fillna("")
    F = pd.DataFrame({s: text.str.contains(p, case=False, regex=True) for s, p in zip(pos.skill, pos.pola)})
    overall = F.mean().clip(lower=1e-6)
    by = F.groupby(tr.cluster.values).mean()
    out = {}
    for c, row in by.iterrows():
        cand = pd.DataFrame({"share": row, "lift": row / overall})
        cand = cand[cand.share >= min_share].sort_values("lift", ascending=False).head(top)
        out[str(int(c))] = [{"skill": s, "share": round(float(r.share), 4), "lift": round(float(r.lift), 2)}
                            for s, r in cand.iterrows()]
    return {"keterangan": f"Keahlian berpremi positif & signifikan (RQ2) yang khas per klaster RQ3 (train; "
                          f"lift = porsi klaster / porsi semua; porsi klaster >= {min_share:.0%}).",
            "per_cluster": out}


def skill_flags(df: pd.DataFrame) -> list[str]:
    """Matriks boolean (iklan x semua skill kamus), urutan baris = models/similar_meta.parquet.
    Dipakai fitur 'Cari profesi' (skill yang sering diminta di iklan sejenis). Disimpan sparse."""
    import scipy.sparse as sp
    meta = pd.read_parquet(ROOT / "models" / "similar_meta.parquet", columns=["job_id"])
    d = meta.merge(df[["job_id", "title", "description"]], on="job_id", how="left")
    assert len(d) == len(meta)
    sk = pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")
    text = d.title.fillna("") + " . " + d.description.fillna("")
    cols = [text.str.contains(p, case=False, regex=True).values for p in sk.pola]
    M = sp.csr_matrix(np.column_stack(cols).astype(np.uint8))
    sp.save_npz(ROOT / "models" / "skill_flags.npz", M)
    print(f"skill_flags: {M.shape}, nnz {M.nnz}")
    return sk.skill.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills-only", action="store_true")
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / "data" / "processed" / "clean.parquet")
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    if not args.skills_only or "log_residual_quantiles" not in out:
        out.update(residual_quantiles(df))
    out["skills_per_cluster"] = skills_per_cluster(df)
    out["skill_flags_kolom"] = skill_flags(df)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for c, v in out["skills_per_cluster"]["per_cluster"].items():
        print(c, [x["skill"] for x in v[:5]])


if __name__ == "__main__":
    main()
