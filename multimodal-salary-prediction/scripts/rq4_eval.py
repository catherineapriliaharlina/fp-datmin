"""RQ4 — Seberapa jauh akurasi turun saat model April 2024 dipakai untuk lowongan 2025–2026 dan negara lain?

Model: komponen teks dari model RQ1 (TF-IDF judul + deskripsi masked -> Ridge, alpha terbaik CV RQ1),
dilatih di split train LinkedIn. Varian kedua: teks + state. Fusi penuh tidak bisa diuji karena MotherDuck
tidak punya senioritas, industri, ukuran perusahaan.

Data uji:
    LinkedIn 2024 test (semua peran & peran data)        -> bootstrap per perusahaan
    MotherDuck AS 2025–26 peran data, total & per periode -> bootstrap per baris (tidak ada kolom perusahaan)
    MotherDuck Inggris (GBP)                              -> hanya Spearman (beda mata uang & pasar)
Metrik: MAE, MdAPE, R² log, Spearman rho, bias median (median pred/aktual - 1), CI 95% bootstrap 1.000x.
Drift: 2026 vs 2025 H1 (selisih MdAPE & bias, CI bootstrap).
Presisi ekstraksi gaji: config/rq4_manual_labels.csv (3 set x 100 lowongan, dicek manual).

Output results/rq4/: rq4_table.csv, rq4_drift.csv, extraction_precision.json, summary.json, fig_rq4.png

Pakai:
    python scripts/build_motherduck_test.py      # sekali, membuat data/processed/test_2025_26.parquet
    python scripts/rq4_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import (DATA_ROLE_RE, RANDOM_STATE, TARGET, TEXT_COL, company_groups,  # noqa: E402
                           load_clean)

N_BOOT = 1000


def alpha_teks():
    try:
        return float(json.loads((ROOT / "results" / "rq1" / "best_params.json").read_text())["ridge|Teks"]["alpha"])
    except Exception:
        return 1.0


def make_model(with_state: bool, alpha: float):
    tf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    parts = [("text", tf, TEXT_COL)]
    if with_state:
        parts.append(("state", OneHotEncoder(handle_unknown="ignore"), ["state"]))
    return Pipeline([("pre", ColumnTransformer(parts)), ("ridge", Ridge(alpha=alpha))])


def metrics(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1, None)
    ly, lp = np.log(y), np.log(p)
    return {"MAE": np.mean(np.abs(p - y)), "MdAPE_pct": np.median(np.abs(p / y - 1)) * 100,
            "R2_log": 1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2),
            "spearman": spearmanr(y, p).statistic, "bias_median_pct": np.median(p / y - 1) * 100}


def boot_indices(n, groups=None, n_boot=N_BOOT, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, n)
    else:
        codes, uniq = pd.factorize(pd.Series(np.asarray(groups)))
        members = pd.Series(np.arange(n)).groupby(codes).apply(np.asarray).tolist()
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            yield np.concatenate([members[g] for g in pick])


def evaluate(name, y, p, groups=None, only_rank=False):
    m = metrics(y, p)
    keys = ["spearman"] if only_rank else list(m)
    bs = {k: [] for k in keys}
    for idx in boot_indices(len(y), groups):
        mb = metrics(y[idx], p[idx]) if not only_rank else {"spearman": spearmanr(y[idx], p[idx]).statistic}
        for k in keys:
            bs[k].append(mb[k])
    row = {"data_uji": name, "n": len(y)}
    for k in keys:
        row[k] = m[k]
        row[k + "_lo"], row[k + "_hi"] = np.percentile(bs[k], [2.5, 97.5])
    row["median_gaji_aktual"] = float(np.median(y))
    return row, {k: np.array(v) for k, v in bs.items()}


def extraction_precision(test):
    lab = pd.read_csv(ROOT / "config" / "rq4_manual_labels.csv", dtype={"job_id": str})
    cur = test[["job_id", "salary"]].assign(job_id=lambda d: d.job_id.astype(str))
    m = lab.merge(cur, on="job_id", how="left")
    ok = ((m.salary - m.gaji_benar_tahunan).abs() / m.gaji_benar_tahunan <= 0.02) & m.gaji_benar_tahunan.notna()
    out = {"definisi": "benar jika gaji hasil ekstraksi (setahun) berbeda <= 2% dari gaji yang dibaca manual",
           "per_set": {}}
    for s, g in m.assign(ok=ok).groupby("set"):
        out["per_set"][s] = {"n": int(len(g)), "benar_versi_akhir": int(g.ok.sum())}
    out["per_set"]["A"]["peran"] = "dipakai untuk memperbaiki v1 -> v2 (bukan estimasi jujur)"
    out["per_set"]["A"]["benar_v1"] = int(((m.set == "A") & ((m.gaji_ekstraksi_v1 - m.gaji_benar_tahunan).abs()
                                                             / m.gaji_benar_tahunan <= 0.02)).sum())
    out["per_set"]["B"]["peran"] = "sampel baru untuk menguji v2 (estimasi jujur v2), lalu dipakai memperbaiki v2 -> v3"
    out["per_set"]["B"]["benar_v2"] = int(((m.set == "B") & ((m.gaji_ekstraksi_v2 - m.gaji_benar_tahunan).abs()
                                                             / m.gaji_benar_tahunan <= 0.02)).sum())
    out["per_set"]["C"]["peran"] = "sampel baru untuk menguji v3 (estimasi jujur versi akhir)"
    out["per_set"]["C"]["benar_v3_sebelum_perbaikan_bug"] = int(((m.set == "C") & ((m.gaji_ekstraksi_v3 - m.gaji_benar_tahunan).abs()
                                                                                   / m.gaji_benar_tahunan <= 0.02)).sum())
    out["catatan"] = ("Set C dinilai dengan v3 sebelum satu perbaikan bug ('+ bonus' setelah rentang); angka 'benar_versi_akhir' "
                      "di set C sudah memakai perbaikan itu sehingga sedikit optimistis. Estimasi presisi yang dilaporkan: "
                      "94% (v3, set C).")
    return out


def main():
    out = ROOT / "results" / "rq4"
    out.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    tr, te = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    md = pd.read_parquet(ROOT / "data" / "processed" / "test_2025_26.parquet")
    us = md[(md.market == "US") & md.is_data_role].reset_index(drop=True)
    uk = md[(md.market == "UK") & md.is_data_role].reset_index(drop=True)
    alpha = alpha_teks()
    y_tr = np.log1p(tr[TARGET].values)

    rows, boots = [], {}
    for variant, with_state in [("teks", False), ("teks+state", True)]:
        model = make_model(with_state, alpha).fit(tr, y_tr)
        pr = lambda d: np.expm1(model.predict(d))  # noqa: E731
        p_te = pr(te)
        is_data = te.title.fillna("").str.contains(DATA_ROLE_RE).values
        sets = [("LinkedIn 2024 test, semua peran", te[TARGET].values, p_te, company_groups(te).values),
                ("LinkedIn 2024 test, peran data", te[TARGET].values[is_data], p_te[is_data], company_groups(te).values[is_data])]
        p_us = pr(us)
        sets.append(("MotherDuck AS 2025–26, peran data", us.salary.values, p_us, None))
        for per in ["2025 H1", "2025 H2", "2026"]:
            mk = (us.period_bucket == per).values
            sets.append((f"MotherDuck AS {per}", us.salary.values[mk], p_us[mk], None))
        for name, y, p, g in sets:
            r, b = evaluate(name, y, p, g)
            rows.append({"model": variant, **r})
            boots[(variant, name)] = b
        if not with_state:
            r, _ = evaluate("MotherDuck Inggris 2025–26 (GBP), peran data", uk.salary.values, pr(uk), None, only_rank=True)
            rows.append({"model": variant, **r})
        print(variant, "selesai", flush=True)

    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(out / "rq4_table.csv", index=False)

    drift = []
    for variant in ["teks", "teks+state"]:
        a, b = boots[(variant, "MotherDuck AS 2025 H1")], boots[(variant, "MotherDuck AS 2026")]
        base = boots[(variant, "LinkedIn 2024 test, peran data")]
        md_all = boots[(variant, "MotherDuck AS 2025–26, peran data")]
        for k in ["MdAPE_pct", "bias_median_pct", "spearman", "MAE"]:
            for lbl, x, z in [("2026 - 2025 H1", b, a), ("MotherDuck 2025-26 - LinkedIn 2024 (peran data)", md_all, base)]:
                d = x[k] - z[k]
                drift.append({"model": variant, "perbandingan": lbl, "metrik": k, "selisih": float(np.median(d)),
                              "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5))})
    pd.DataFrame(drift).round(4).to_csv(out / "rq4_drift.csv", index=False)

    prec = extraction_precision(md)
    (out / "extraction_precision.json").write_text(json.dumps(prec, indent=1, ensure_ascii=False))
    summary = {"alpha_ridge": alpha, "n_train": int(len(tr)), "n_us_data": int(len(us)), "n_uk_data": int(len(uk)),
               "periode_us": us.period_bucket.value_counts().to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    plot(tab[tab.model == "teks"], out / "fig_rq4.png")
    pd.set_option("display.width", 250)
    print(tab[["model", "data_uji", "n", "MAE", "MdAPE_pct", "MdAPE_pct_lo", "MdAPE_pct_hi", "R2_log", "spearman",
               "bias_median_pct", "median_gaji_aktual"]].round(3).to_string())
    print(pd.DataFrame(drift).round(3).to_string())
    print(json.dumps(prec, indent=1, ensure_ascii=False))


def plot(t, path):
    order = ["LinkedIn 2024 test, peran data", "MotherDuck AS 2025 H1", "MotherDuck AS 2025 H2", "MotherDuck AS 2026"]
    lbl = ["LinkedIn\nApr 2024", "MotherDuck\n2025 H1", "MotherDuck\n2025 H2", "MotherDuck\n2026"]
    t = t.set_index("data_uji").loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), dpi=150)
    specs = [("MdAPE_pct", "Error relatif median (%)", "{:.1f}%"), ("spearman", "Spearman ρ (urutan gaji)", "{:.2f}"),
             ("bias_median_pct", "Bias median (%)\n(+ = prediksi terlalu tinggi)", "{:+.1f}%")]
    for ax, (k, title, fmt) in zip(axes, specs):
        v = t[k].values
        err = np.vstack([v - t[k + "_lo"].values, t[k + "_hi"].values - v])
        cols = ["#94A3B8"] + ["#0E7C7B"] * 3
        ax.bar(range(4), v, color=cols, width=0.6, yerr=err, error_kw={"ecolor": "#334155", "lw": 1, "capsize": 2})
        for i, x in enumerate(v):
            ax.text(i, (x if x >= 0 else 0) + (err[1][i] if x >= 0 else 0), fmt.format(x), ha="center", va="bottom",
                    fontsize=7.5, color="#334155")
        ax.set_xticks(range(4), lbl, fontsize=7.5)
        ax.set_title(title, fontsize=9, loc="left")
        ax.axhline(0, color="#334155", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E2E8F0", lw=0.6)
        ax.set_axisbelow(True)
        lo = min(0, (t[k + "_lo"].min()) * 1.15)
        ax.set_ylim(lo, max(t[k + "_hi"].max() * 1.18, 0.05))
    fig.suptitle("RQ4 — Model teks (dilatih LinkedIn Apr 2024) pada lowongan bidang data AS; garis = CI 95% bootstrap",
                 fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
