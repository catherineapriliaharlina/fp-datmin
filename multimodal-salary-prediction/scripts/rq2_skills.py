"""RQ2 — Skill apa yang berasosiasi dengan premi gaji, setelah faktor lain dikontrol?

1. Kamus skill dari config/skills.csv (kolom: skill, kategori, pola regex, aktif, catatan).
   Pola dicari di judul + deskripsi (tidak peka huruf besar/kecil).
2. OLS:  log(gaji) = skill flags + kontrol (senioritas, state, industri top 30, work type,
   pay_period, ukuran perusahaan). Seluruh 34.013 lowongan (inferensi, bukan prediksi).
   Standard error robust cluster per perusahaan.
3. Premi = exp(beta) - 1 dengan CI 95%; koreksi FDR Benjamini-Hochberg; hanya skill dengan
   support >= 50 lowongan yang diuji. Hasil = ASOSIASI, bukan sebab.

Output results/rq2/: premi_skill.csv, skill_contoh.csv, model_info.json, fig_top_skill.png

Pakai:
    python scripts/rq2_skills.py
    python scripts/rq2_skills.py --check "Excel"     # 10 cuplikan teks yang cocok dengan pola skill
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import RANDOM_STATE, TARGET, company_groups, load_clean  # noqa: E402

MIN_SUPPORT = 50
CONTROLS = ["exp", "state", "industry", "work_type", "pay_period", "company_size"]


def load_skills():
    sk = pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")
    sk = sk[sk.aktif.str.strip().isin(["1", "ya", "Ya", "yes", "TRUE", "True"])]
    sk["rx"] = [re.compile(p, re.I) for p in sk.pola]
    return sk.reset_index(drop=True)


def raw_text(df):
    return (df.title.fillna("") + " . " + df.description.fillna("")).tolist()


def snippet(text, m, w=80):
    a, b = max(0, m.start() - w), min(len(text), m.end() + w)
    s = text[a:m.start()] + "[[" + text[m.start():m.end()] + "]]" + text[m.end():b]
    return re.sub(r"\s+", " ", s).strip()


def check(skill_name, n=10):
    sk = load_skills()
    row = sk[sk.skill.str.lower() == skill_name.lower()]
    if row.empty:
        print("Skill tidak ditemukan. Pilihan:", ", ".join(sk.skill))
        return
    rx = row.rx.iloc[0]
    df = load_clean().sample(frac=1, random_state=RANDOM_STATE)
    shown = 0
    for t, txt in zip(df.title, raw_text(df)):
        m = rx.search(txt)
        if m:
            print(f"- [{t}] ...{snippet(txt, m)}...")
            shown += 1
            if shown >= n:
                break


def main():
    out = ROOT / "results" / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    df = load_clean().reset_index(drop=True)
    texts = raw_text(df)
    sk = load_skills()

    flags = {}
    examples = []
    rng = np.random.default_rng(RANDOM_STATE)
    for r in sk.itertuples():
        hits = [r.rx.search(t) for t in texts]
        f = np.array([h is not None for h in hits])
        flags[r.skill] = f
        idx = np.flatnonzero(f)
        for i in rng.choice(idx, size=min(3, len(idx)), replace=False) if len(idx) else []:
            examples.append({"skill": r.skill, "judul": df.title[i], "cuplikan": snippet(texts[i], hits[i])})
    F = pd.DataFrame(flags).astype(int)
    support = F.sum()
    tested = [s for s in F.columns if support[s] >= MIN_SUPPORT]
    pd.DataFrame(examples).to_csv(out / "skill_contoh.csv", index=False)

    # ---- desain OLS ----
    c = df[CONTROLS].astype(str).copy()
    top_ind = c.industry.value_counts().head(30).index
    c["industry"] = c.industry.where(c.industry.isin(top_ind), "Other")
    X = pd.get_dummies(c, drop_first=True, dtype=float)
    X = pd.concat([X, F[tested].astype(float)], axis=1)
    X = sm.add_constant(X)
    y = np.log(df[TARGET].values)
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": company_groups(df).values})

    rows = []
    for s in tested:
        b, se, p = fit.params[s], fit.bse[s], fit.pvalues[s]
        has = F[s].values.astype(bool)
        rows.append({
            "skill": s, "kategori": sk.set_index("skill").kategori[s], "n_lowongan": int(support[s]),
            "pct_lowongan": round(100 * support[s] / len(df), 2),
            "median_gaji_dengan": round(float(np.median(df[TARGET][has]))),
            "median_gaji_tanpa": round(float(np.median(df[TARGET][~has]))),
            "premi_pct": 100 * (np.exp(b) - 1), "ci_lo_pct": 100 * (np.exp(b - 1.96 * se) - 1),
            "ci_hi_pct": 100 * (np.exp(b + 1.96 * se) - 1), "p": p,
        })
    res = pd.DataFrame(rows)
    res["q_fdr"] = multipletests(res.p, method="fdr_bh")[1]
    res["signifikan"] = res.q_fdr < 0.05
    res["beda_mentah_pct"] = 100 * (res.median_gaji_dengan / res.median_gaji_tanpa - 1)
    res = res.sort_values("premi_pct", ascending=False)
    res.round({"premi_pct": 2, "ci_lo_pct": 2, "ci_hi_pct": 2, "beda_mentah_pct": 1}).to_csv(
        out / "premi_skill.csv", index=False, float_format="%.4g")
    pd.DataFrame({"skill": support.index, "n_lowongan": support.values,
                  "diuji": support.values >= MIN_SUPPORT}).sort_values("n_lowongan").to_csv(
        out / "support_semua_skill.csv", index=False)

    info = {"n": int(len(df)), "n_skill_kamus": int(len(sk)), "n_skill_diuji": len(tested),
            "n_signifikan_fdr5": int(res.signifikan.sum()),
            "n_premi_positif_signifikan": int((res.signifikan & (res.premi_pct > 0)).sum()),
            "n_premi_negatif_signifikan": int((res.signifikan & (res.premi_pct < 0)).sum()),
            "R2": round(float(fit.rsquared), 4), "R2_adj": round(float(fit.rsquared_adj), 4),
            "kontrol": CONTROLS, "se": "cluster per perusahaan", "min_support": MIN_SUPPORT,
            "pct_lowongan_min1_skill": round(float((F[tested].sum(axis=1) > 0).mean() * 100), 1)}
    # R2 tanpa skill (kontrol saja) -> seberapa banyak skill menambah penjelasan
    Xc = sm.add_constant(pd.get_dummies(c, drop_first=True, dtype=float))
    info["R2_kontrol_saja"] = round(float(sm.OLS(y, Xc).fit().rsquared), 4)
    (out / "model_info.json").write_text(json.dumps(info, indent=1))
    plot(res, out / "fig_top_skill.png")
    print(json.dumps(info, indent=1))
    print(res.head(15)[["skill", "n_lowongan", "premi_pct", "ci_lo_pct", "ci_hi_pct", "q_fdr"]].round(3).to_string())
    print(res.tail(10)[["skill", "n_lowongan", "premi_pct", "ci_lo_pct", "ci_hi_pct", "q_fdr"]].round(3).to_string())


def plot(res, path):
    sig = res[res.signifikan]
    top = pd.concat([sig.head(15), sig[sig.premi_pct < 0].tail(10)]).drop_duplicates("skill")
    top = top.sort_values("premi_pct")
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(top) + 1.2), dpi=150)
    col = np.where(top.premi_pct > 0, "#0E7C7B", "#BE4B48")
    err = np.vstack([top.premi_pct - top.ci_lo_pct, top.ci_hi_pct - top.premi_pct])
    ax.barh(top.skill + "  (n=" + top.n_lowongan.astype(str) + ")", top.premi_pct, color=col, height=0.7,
            xerr=err, error_kw={"ecolor": "#334155", "lw": 0.8, "capsize": 1.5})
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set_xlabel("Premi gaji terkontrol (%), garis = CI 95%")
    ax.set_title("RQ2 — Skill dengan premi gaji tertinggi & terendah (signifikan, FDR 5%)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", help="nama skill untuk dicek cuplikannya")
    a = ap.parse_args()
    check(a.check) if a.check else main()
