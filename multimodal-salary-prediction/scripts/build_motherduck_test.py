"""RQ4: bangun data uji 2025-2026 dari korpus publik MotherDuck `job_postings`.

Korpus: ~200k lowongan bidang data, Jan 2025 - Agu 2026, kolom job_id/listed_date/title/location/description.
TIDAK ada kolom gaji -> gaji diekstrak dari teks (salary_common.extract_salary), lalu WAJIB dicek manual.
Data ini hanya untuk MENGUJI, tidak pernah untuk melatih.

Output:
    data/external/motherduck/jobs_YYYY_MM.parquet   (unduhan, 20 file, ~231 MB, tidak di-commit)
    data/processed/test_2025_26.parquet             (AS USD $15k-500k + Inggris GBP, peran data)
    data/processed/rq4_manual_check.csv             (100 sampel AS untuk cek manual presisi ekstraksi)

Pakai:
    python scripts/build_motherduck_test.py            # unduh bila belum ada
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import (  # noqa: E402
    DATA_ROLE_RE, SALARY_MAX, SALARY_MIN, build_text, extract_salary, parse_country, parse_state,
)

URL = "https://us.data.motherduck.com/job_postings/parquet/year={y}/month={m:02d}/jobs.parquet"
MONTHS = [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "external" / "motherduck"))
    a = ap.parse_args()
    src = Path(a.src)
    src.mkdir(parents=True, exist_ok=True)
    for y, m in MONTHS:
        f = src / f"jobs_{y}_{m:02d}.parquet"
        if not f.exists() or f.stat().st_size == 0:
            print("unduh", f.name)
            urllib.request.urlretrieve(URL.format(y=y, m=m), f)

    md = pd.concat([pd.read_parquet(f) for f in sorted(src.glob("jobs_*.parquet"))], ignore_index=True)
    n_raw = len(md)
    md = md.drop_duplicates("job_id").drop_duplicates(["title", "description"]).reset_index(drop=True)
    md["country"] = md.location.map(parse_country)
    md["state"] = md.location.map(parse_state)
    ex = md.description.map(extract_salary)
    md["currency"], md["period"], md["salary"] = ex.str[0], ex.str[1], ex.str[2].astype(float)
    md["is_data_role"] = md.title.fillna("").str.contains(DATA_ROLE_RE)

    us = (md.country == "United States") & (md.currency == "USD") & md.salary.between(SALARY_MIN, SALARY_MAX)
    uk = (md.country == "United Kingdom") & (md.currency == "GBP") & md.salary.between(10_000, 400_000)
    t = md[(us | uk) & md.is_data_role].copy()
    t["market"] = t.country.map({"United States": "US", "United Kingdom": "UK"})
    t["listed_date"] = pd.to_datetime(t.listed_date)
    t["period_bucket"] = pd.cut(t.listed_date, pd.to_datetime(["2024-12-31", "2025-06-30", "2025-12-31", "2026-12-31"]),
                                labels=["2025 H1", "2025 H2", "2026"])
    # teks model: angka gaji WAJIB di-masking (label berasal dari teks yang sama)
    t["text_masked"] = [build_text(a_, b_) for a_, b_ in zip(t.title, t.description)]

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["description"]).to_parquet(out / "test_2025_26.parquet", index=False)
    t[t.market == "US"].sample(100, random_state=0)[
        ["job_id", "listed_date", "title", "location", "currency", "period", "salary"]
    ].assign(benar=None, catatan=None).to_csv(out / "rq4_manual_check.csv", index=False)
    print(f"mentah {n_raw:,} -> dedup {len(md):,} | AS bergaji {us.sum():,} | Inggris bergaji {uk.sum():,}")
    print(t.groupby(["market", "period_bucket"], observed=True).size().to_string())


if __name__ == "__main__":
    main()
