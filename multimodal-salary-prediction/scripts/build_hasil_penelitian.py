"""Bahan tambahan untuk halaman "Hasil penelitian" (4 sub-halaman RQ). Tidak mengubah hasil RQ1–RQ4.

Output (kecil, ikut di-commit supaya aplikasi tidak butuh data/processed/):
  results/rq1/contoh_iklan.json      4 iklan uji asli + tebakan 5 cara menebak (dari test_predictions.csv)
                                     + 1 contoh kebocoran: angka gaji di teks, tebakan model tanpa masking
  results/rq2/penyusutan.csv         premi beberapa keahlian saat kontrol ditambah satu per satu (OLS, titik saja)
  results/rq3/peta_2d.csv            proyeksi t-SNE 2D dari vektor SVD teks, sampel 4.000 iklan (berstrata klaster)
  results/rq4/konkordansi.json       % pasangan iklan yang urutan gajinya ditebak benar (AS & Inggris 2025–26)
  results/rq4/contoh_ekstraksi.csv   iklan yang salah dibaca pembaca gaji versi 1 (cek manual set A)

Pakai:  python scripts/build_hasil_penelitian.py [--lewati-rq4]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from salary_common import _SALARY_IN_TEXT, RANDOM_STATE, TARGET, load_clean  # noqa: E402

TAHAP = ["Baseline median", "ridge|T", "ridge|Judul", "ridge|Teks", "ridge|Fusi"]


# ---------------------------------------------------------------- RQ1
def potong(teks: str, n: int = 700) -> str:
    teks = re.sub(r"\s+", " ", str(teks)).strip()
    if len(teks) <= n:
        return teks
    cut = teks[:n]
    return cut[: cut.rfind(" ")] + " …"


def segmen(teks: str) -> list[dict]:
    """Pecah teks jadi potongan biasa dan potongan angka gaji (yang disembunyikan dari model)."""
    out, pos = [], 0
    for m in _SALARY_IN_TEXT.finditer(teks):
        if m.start() > pos:
            out.append({"t": teks[pos:m.start()], "gaji": False})
        out.append({"t": m.group(0).strip(), "gaji": True})
        pos = m.end()
    if pos < len(teks):
        out.append({"t": teks[pos:], "gaji": False})
    return out


def rq1():
    df = load_clean()
    te = df[df.split == "test"].set_index("job_id")
    pr = pd.read_csv(ROOT / "results" / "rq1" / "test_predictions.csv").set_index("job_id")
    meta = pd.read_parquet(ROOT / "models" / "similar_meta.parquet").set_index("job_id")
    d = pr.join(te[["title", "description", "industry", "work_type", "company_size"]], how="inner")
    d = d.join(meta[["cluster", "state"]], how="left")
    d["L"] = d.description.fillna("").str.len()
    err = {k: (d[k] - d.y).abs() / d.y for k in TAHAP}
    d["e_fusi"] = err["ridge|Fusi"]
    rapi = (d.L.between(500, 4000) & ~d.title.str.contains(r"[^\x00-\x7F]") & (d.exp != "Unknown")
            & d.description.str.match(r"^[A-Za-z]"))
    khas = rapi & (err["ridge|Fusi"] < 0.06) & (err["Baseline median"] > 0.25) & (err["ridge|T"] > err["ridge|Teks"]) \
        & (err["ridge|Judul"] > err["ridge|Fusi"])
    pilihan = []
    for cl, sebut in [(12, "Perawat"), (4, "Software"), (3, "Ritel"), (9, "Hukum")]:
        c = d[khas & (d.cluster == cl)].sort_values("L")
        if not len(c):     # longgarkan bila tidak ada yang memenuhi semua syarat
            c = d[rapi & (d.cluster == cl) & (err["ridge|Fusi"] < 0.10) & (err["ridge|T"] > err["ridge|Fusi"])].sort_values("L")
        if len(c):
            pilihan.append((sebut, c.iloc[len(c) // 2], "khas"))
    gagal = d[rapi & (d.e_fusi.between(0.45, 0.9)) & (d.y > d["ridge|Fusi"])].sort_values("L")
    if len(gagal):
        pilihan.append(("Meleset", gagal.iloc[len(gagal) // 2], "meleset"))

    contoh = []
    for sebut, r, jenis in pilihan:
        teks = potong(r.description)
        contoh.append({
            "job_id": int(r.name), "sebut": sebut, "jenis": jenis, "judul": r.title.strip(), "level": r.exp,
            "state": r.state, "industri": r.industry, "tipe_kerja": r.work_type, "ukuran": str(r.company_size),
            "satuan": r.pay_period, "gaji": float(r.y), "panjang_deskripsi": int(r.L),
            "tebakan": {k: float(r[k]) for k in TAHAP},
            "deskripsi": segmen(teks),
        })

    # contoh kebocoran: angka gaji tertulis di deskripsi, model tanpa masking menebak jauh lebih dekat
    bocor = d[rapi & d.description.str.contains(r"\$\d{2,3},\d{3}\s*(?:-|–|to)\s*\$\d{2,3},\d{3}") & (d.pay_period == "YEARLY")].copy()
    bocor["e_bocor"] = (bocor["ridge|Fusi tanpa masking"] - bocor.y).abs() / bocor.y
    bocor = bocor[(bocor.e_bocor < 0.03) & (bocor.e_fusi > 0.12)].sort_values("L")
    leak = None
    if len(bocor):
        r = bocor.iloc[len(bocor) // 2]
        m = re.search(r"\$\d{2,3},\d{3}\s*(?:-|–|to)\s*\$\d{2,3},\d{3}", r.description)
        a = max(0, m.start() - 160)
        depan = r.description[a:m.start()]
        depan = depan[depan.find(" ") + 1:] if a else depan
        belakang = r.description[m.end():m.end() + 90]
        belakang = belakang[: belakang.rfind(" ")] if " " in belakang else ""
        # angka yang menempel ke kata berikutnya ("$200,000Exposure") dipisah supaya terbaca
        kal = re.sub(r"\s+", " ", ("… " if a else "") + depan + m.group(0) + " " + belakang + " …").strip()
        leak = {"job_id": int(r.name), "judul": r.title, "gaji": float(r.y), "cuplikan": segmen(kal),
                "tebakan_jujur": float(r["ridge|Fusi"]), "tebakan_bocor": float(r["ridge|Fusi tanpa masking"])}
    n_ada_angka = int(te.description.fillna("").str.contains(r"\$\s?\d").sum())
    e = err["ridge|Fusi"]
    out = {"contoh": contoh, "bocor": leak, "pct_test_ada_dolar": round(100 * n_ada_angka / len(te), 1),
           "pct_dalam_10": round(100 * float((e <= 0.10).mean()), 1),
           "pct_dalam_25": round(100 * float((e <= 0.25).mean()), 1),
           "pct_lebih_40": round(100 * float((e > 0.40).mean()), 1)}
    (ROOT / "results" / "rq1" / "contoh_iklan.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("RQ1:", [(c["sebut"], c["judul"]) for c in contoh], "| bocor:", leak and leak["judul"])


# ---------------------------------------------------------------- RQ2
SKILL_CERITA = ["Generative AI / LLM", "Litigasi", "Gelar S3 (PhD)", "C++", "Customer service", "Phlebotomy"]
LANGKAH = [("Tanpa pembanding", []), ("+ level jabatan", ["exp"]), ("+ negara bagian", ["exp", "state"]),
           ("+ industri", ["exp", "state", "industry"]),
           ("+ tipe kerja, satuan gaji, ukuran perusahaan", ["exp", "state", "industry", "work_type", "pay_period", "company_size"])]


def rq2():
    from rq2_skills import MIN_SUPPORT, load_skills, raw_text
    df = load_clean().reset_index(drop=True)
    texts = raw_text(df)
    sk = load_skills()
    F = pd.DataFrame({r.skill: [r.rx.search(t) is not None for t in texts] for r in sk.itertuples()}).astype(float)
    tested = [s for s in F.columns if F[s].sum() >= MIN_SUPPORT]
    c = df[["exp", "state", "industry", "work_type", "pay_period", "company_size"]].astype(str).copy()
    top = c.industry.value_counts().head(30).index
    c["industry"] = c.industry.where(c.industry.isin(top), "Other")
    y = np.log(df[TARGET].values)
    rows = []
    for nama, kol in LANGKAH:
        Xc = pd.get_dummies(c[kol], drop_first=True, dtype=float) if kol else pd.DataFrame(index=df.index)
        for s in SKILL_CERITA:
            X = sm.add_constant(pd.concat([Xc, F[[s]]], axis=1))
            b = sm.OLS(y, X).fit().params[s]
            rows.append({"skill": s, "langkah": nama, "premi_pct": 100 * (np.exp(b) - 1)})
    Xf = sm.add_constant(pd.concat([pd.get_dummies(c, drop_first=True, dtype=float), F[tested]], axis=1))
    fit = sm.OLS(y, Xf).fit()
    for s in SKILL_CERITA:
        rows.append({"skill": s, "langkah": "+ keahlian lain di iklan yang sama", "premi_pct": 100 * (np.exp(fit.params[s]) - 1)})
    out = pd.DataFrame(rows)
    out["urutan"] = out.groupby("skill").cumcount()
    out.round(2).to_csv(ROOT / "results" / "rq2" / "penyusutan.csv", index=False)
    print("RQ2:\n", out.pivot(index="urutan", columns="skill", values="premi_pct").round(1).to_string())


# ---------------------------------------------------------------- RQ3
def rq3(n: int = 4000):
    from sklearn.manifold import TSNE
    meta = pd.read_parquet(ROOT / "models" / "similar_meta.parquet")
    Z = np.load(ROOT / "models" / "similar_index.npz")["Z"].astype(np.float32)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.sort(rng.choice(len(meta), size=n, replace=False))
    xy = TSNE(n_components=2, perplexity=40, init="pca", random_state=RANDOM_STATE, metric="cosine").fit_transform(Z[idx])
    m = meta.iloc[idx]
    out = pd.DataFrame({"x": xy[:, 0].round(2), "y": xy[:, 1].round(2), "cluster": m.cluster.values,
                        "gaji": m.normalized_salary.round(0).values, "judul": m.title.str.slice(0, 70).values})
    out.to_csv(ROOT / "results" / "rq3" / "peta_2d.csv", index=False)
    print("RQ3: peta_2d", out.shape)


# ---------------------------------------------------------------- RQ4
def konkordansi(y, p, n_pair: int = 300_000, seed: int = RANDOM_STATE) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(y), n_pair), rng.integers(0, len(y), n_pair)
    ok = (y[i] != y[j]) & (p[i] != p[j])
    return float(np.mean(np.sign(y[i] - y[j])[ok] == np.sign(p[i] - p[j])[ok]) * 100)


def rq4():
    from rq4_eval import alpha_teks, make_model
    df = load_clean()
    tr = df[df.split == "train"]
    md = pd.read_parquet(ROOT / "data" / "processed" / "test_2025_26.parquet")
    model = make_model(False, alpha_teks()).fit(tr, np.log1p(tr[TARGET].values))
    out = {"definisi": "dari pasangan iklan acak yang gajinya berbeda: % yang urutannya (mana lebih tinggi) ditebak benar; 50% = asal tebak"}
    te = df[df.split == "test"]
    out["LinkedIn 2024 test"] = round(konkordansi(te[TARGET].values, model.predict(te)), 1)
    for mk in ["US", "UK"]:
        s = md[(md.market == mk) & md.is_data_role]
        out[mk] = round(konkordansi(s.salary.values, model.predict(s)), 1)
    (ROOT / "results" / "rq4" / "konkordansi.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("RQ4:", out)

    lab = pd.read_csv(ROOT / "config" / "rq4_manual_labels.csv")
    cur = md[["job_id", "salary"]].assign(job_id=lambda d: d.job_id.astype(str))
    lab = lab.assign(job_id=lab.job_id.astype(str)).merge(cur, on="job_id", how="left")
    salah = lab[(lab.set == "A") & lab.catatan.fillna("").str.contains("batas bawah")
                & ((lab.gaji_ekstraksi_v1 - lab.gaji_benar_tahunan).abs() / lab.gaji_benar_tahunan > 0.02)]
    salah = salah.assign(pola=salah.catatan.str.extract(r"batas bawah:\s*'(.+)'")[0])
    salah[["title", "period", "gaji_benar_tahunan", "gaji_ekstraksi_v1", "salary", "pola"]].rename(
        columns={"title": "judul", "period": "satuan", "gaji_benar_tahunan": "gaji_manual", "gaji_ekstraksi_v1": "v1",
                 "salary": "versi_akhir"}).to_csv(ROOT / "results" / "rq4" / "contoh_ekstraksi.csv", index=False)
    print("RQ4: contoh ekstraksi", len(salah))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lewati-rq4", action="store_true")
    ap.add_argument("--hanya", choices=["rq1", "rq2", "rq3", "rq4"])
    a = ap.parse_args()
    jobs = {"rq1": rq1, "rq2": rq2, "rq3": rq3, "rq4": rq4}
    for k, f in jobs.items():
        if (a.hanya and k != a.hanya) or (a.lewati_rq4 and k == "rq4"):
            continue
        f()
