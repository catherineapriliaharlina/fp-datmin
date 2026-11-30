"""Tahap 1-3 rancangan: pembersihan + fitur dasar + split per perusahaan yang DIBEKUKAN.

Output: data/processed/clean.parquet (satu baris per lowongan, kolom `split` = train/test,
`fold` = 0-4 untuk GroupKFold di train, -1 untuk test).

Pakai:
    python scripts/build_dataset.py --postings ../archive/postings.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import (  # noqa: E402
    FORBIDDEN_COLS, RANDOM_STATE, SALARY_MAX, SALARY_MIN, TEST_SIZE, build_text, company_groups, parse_state,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--postings", required=True, help="path ke postings.csv (Kaggle, tidak ada di GitHub)")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="folder companies/ jobs/ mappings/")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "clean.parquet"))
    a = ap.parse_args()
    raw = Path(a.raw)

    p = pd.read_csv(a.postings, low_memory=False)
    n0 = len(p)
    p = p[p.normalized_salary.notna()]
    n_sal = len(p)
    p = p[(p.currency.fillna("USD") == "USD") & p.normalized_salary.between(SALARY_MIN, SALARY_MAX)]
    n_usd = len(p)
    # label janggal
    raw_lo = p.min_salary.fillna(p.med_salary)
    raw_hi = p.max_salary.fillna(p.med_salary)
    bad = ((p.pay_period == "YEARLY") & (raw_lo < 1000)) | ((p.pay_period == "HOURLY") & (raw_hi > 500))
    p = p[~bad]
    n_label = len(p)
    p = p.drop_duplicates(["title", "description", "company_id"])
    n_dedup = len(p)

    # join tabel relasional
    comp = pd.read_csv(raw / "companies" / "companies.csv", usecols=["company_id", "company_size"])
    ji = pd.read_csv(raw / "jobs" / "job_industries.csv").merge(
        pd.read_csv(raw / "mappings" / "industries.csv"), on="industry_id", how="left")
    js = pd.read_csv(raw / "jobs" / "job_skills.csv").merge(
        pd.read_csv(raw / "mappings" / "skills.csv"), on="skill_abr", how="left")
    p = p.merge(comp, on="company_id", how="left")
    p = p.merge(ji.groupby("job_id").industry_name.first().rename("industry"), on="job_id", how="left")
    p = p.merge(js.groupby("job_id").skill_name.apply(lambda x: "|".join(sorted(x.dropna().unique())))
                .rename("skill_categories"), on="job_id", how="left")

    df = pd.DataFrame({
        "job_id": p.job_id.values,
        "company_id": p.company_id.values,
        "title": p.title.values,
        "description": p.description.values,
        "text_masked": [build_text(t, d) for t, d in zip(p.title, p.description)],
        "exp": p.formatted_experience_level.fillna("Unknown").values,
        "work_type": p.formatted_work_type.fillna("Unknown").values,
        "remote": np.where(p.remote_allowed == 1, "Yes", "Unknown"),   # kosong != tidak remote
        "state": p.location.map(parse_state).values,
        "industry": p.industry.fillna("Unknown").values,
        "company_size": p.company_size.map(lambda v: "Unknown" if pd.isna(v) else str(int(v))).values,
        "pay_period": p.pay_period.values,
        "skill_categories": p.skill_categories.fillna("").values,
        "listed_date": pd.to_datetime(p.listed_time, unit="ms").dt.date.values,
        "normalized_salary": p.normalized_salary.values,
    })
    assert not set(FORBIDDEN_COLS) & set(df.columns)

    # split dibekukan: test 20% per perusahaan + GroupKFold(5) di train
    groups = company_groups(df)
    tr, te = next(GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=RANDOM_STATE).split(df, groups=groups))
    df["split"] = "train"
    df.loc[df.index[te], "split"] = "test"
    df["fold"] = -1
    tr_idx = df.index[tr]
    for k, (_, va) in enumerate(GroupKFold(5).split(tr_idx, groups=groups.iloc[tr])):
        df.loc[tr_idx[va], "fold"] = k

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"postings {n0:,} -> bergaji {n_sal:,} -> USD $15k-500k {n_usd:,} -> label wajar {n_label:,} "
          f"-> dedup {n_dedup:,}")
    print(f"train {(df.split == 'train').sum():,} | test {(df.split == 'test').sum():,} | "
          f"state Unknown {(df.state == 'Unknown').mean():.1%} | ditulis ke {a.out}")


if __name__ == "__main__":
    main()
