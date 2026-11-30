"""RQ1 — Ablation: apakah fusi teks + tabular lebih akurat dari masing-masing?

Set fitur (sama untuk semua model):
    T      one-hot 7 kolom tabular (exp, work_type, remote, state, industry, company_size, pay_period)
    Judul  TF-IDF judul saja
    Teks   TF-IDF judul + deskripsi (angka gaji di-masking)
    Fusi   Teks + T
Model: Ridge (TF-IDF langsung) dan HistGradientBoosting (teks diringkas TruncatedSVD), target log gaji.
CV: GroupKFold 5 dari kolom `fold` (split per perusahaan yang sudah dibekukan). TF-IDF/SVD/encoder
di-fit hanya di bagian train tiap fold. Parameter terbaik = MAE CV terendah.
Test: refit di seluruh train, evaluasi sekali di test, bootstrap 2.000x per perusahaan untuk selisih MAE.
Tambahan (test saja): fusi tanpa pay_period, fusi tanpa masking (cek kebocoran).

Output di results/rq1/ (lihat docs/ARSITEKTUR.md).

Pakai:
    python scripts/rq1_ablation.py            # penuh (puluhan menit, laptop 20 core)
    python scripts/rq1_ablation.py --quick    # 5.000 baris, 2 fold, tanpa HGB (beberapa menit)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import (RANDOM_STATE, TABULAR_CAT, TARGET, TEXT_COL, ci95, clean_text,  # noqa: E402
                           company_groups, group_bootstrap, load_clean, regression_metrics, title_text)

SETS = ["T", "Judul", "Teks", "Fusi"]
RIDGE_ALPHAS = [0.3, 1.0, 3.0, 10.0]
HGB_GRID = [{"learning_rate": lr, "max_leaf_nodes": ml} for lr, ml in itertools.product([0.05, 0.1], [31, 63])]
SVD_TEXT, SVD_TITLE = 100, 50


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Featurizer:
    """Semua transformasi yang belajar dari data; di-fit hanya pada baris train yang diberikan."""

    def __init__(self, with_hgb: bool, tab_cols=TABULAR_CAT, text_col="__text"):
        self.with_hgb, self.tab_cols, self.text_col = with_hgb, list(tab_cols), text_col

    def fit(self, d):
        self.tf_text = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                       stop_words="english").fit(d[self.text_col])
        self.tf_title = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
                                        ).fit(d["__title"])
        self.ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(d[self.tab_cols])
        if self.with_hgb:
            self.ord = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                      encoded_missing_value=-1, min_frequency=20).fit(d[self.tab_cols])
            self.svd_text = TruncatedSVD(SVD_TEXT, random_state=RANDOM_STATE).fit(self.tf_text.transform(d[self.text_col]))
            self.svd_title = TruncatedSVD(SVD_TITLE, random_state=RANDOM_STATE).fit(self.tf_title.transform(d["__title"]))
        return self

    def transform(self, d):
        Xt = self.tf_text.transform(d[self.text_col])
        Xj = self.tf_title.transform(d["__title"])
        Xo = self.ohe.transform(d[self.tab_cols])
        out = {"ridge": {"T": Xo.tocsr(), "Judul": Xj, "Teks": Xt, "Fusi": sparse.hstack([Xt, Xo]).tocsr()}}
        if self.with_hgb:
            o = self.ord.transform(d[self.tab_cols]).astype(float)
            o[o < 0] = np.nan
            st, sj = self.svd_text.transform(Xt), self.svd_title.transform(Xj)
            out["hgb"] = {"T": o, "Judul": sj, "Teks": st, "Fusi": np.hstack([st, o])}
        return out


def hgb_model(params, n_cat, n_total):
    cat = np.zeros(n_total, bool)
    if n_cat:
        cat[n_total - n_cat:] = True
    return HistGradientBoostingRegressor(max_iter=400, early_stopping=True, validation_fraction=0.1,
                                        n_iter_no_change=20, random_state=RANDOM_STATE,
                                        categorical_features=cat if n_cat else None, **params)


def n_cat_of(set_name, n_tab):
    return n_tab if set_name in ("T", "Fusi") else 0


def fit_predict(kind, set_name, params, Xtr, ytr, Xte, n_tab):
    ly = np.log1p(ytr)
    if kind == "ridge":
        m = Ridge(alpha=params["alpha"]).fit(Xtr, ly)
    else:
        m = hgb_model(params, n_cat_of(set_name, n_tab), Xtr.shape[1]).fit(Xtr, ly)
    return np.expm1(m.predict(Xte))


def add_text_cols(d, masked=True):
    d = d.copy()
    d["__title"] = d["title"].map(title_text)
    d["__text"] = d[TEXT_COL] if masked else [clean_text(f"{t or ''} . {s or ''}") for t, s in
                                              zip(d["title"], d["description"])]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="buat ulang grafik dari hasil yang sudah ada")
    args = ap.parse_args()
    out = ROOT / "results" / ("rq1_quick" if args.quick else "rq1")
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        return replot(out)

    df = add_text_cols(load_clean())
    tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    folds = range(5)
    with_hgb = not args.quick
    if args.quick:
        tr = tr.sample(5000, random_state=RANDOM_STATE).reset_index(drop=True)
        te = te.sample(2000, random_state=RANDOM_STATE).reset_index(drop=True)
        folds = range(2)
        tr["fold"] = tr["fold"] % 2
    n_tab = len(TABULAR_CAT)
    grids = {"ridge": [{"alpha": a} for a in RIDGE_ALPHAS]}
    if with_hgb:
        grids["hgb"] = HGB_GRID
    log(f"train {len(tr)} | test {len(te)} | model {list(grids)}")

    # ---------------- CV ----------------
    rows = []
    for k in folds:
        t0 = time.time()
        m = (tr.fold == k).values
        a, b = tr[~m], tr[m]
        fz = Featurizer(with_hgb).fit(a)
        XA, XB = fz.transform(a), fz.transform(b)
        for kind, grid in grids.items():
            for s in SETS:
                for p in grid:
                    pred = fit_predict(kind, s, p, XA[kind][s], a[TARGET].values, XB[kind][s], n_tab)
                    rows.append({"model": kind, "set": s, "params": json.dumps(p), "fold": k,
                                 **regression_metrics(b[TARGET].values, pred)})
        log(f"fold {k} selesai ({time.time() - t0:.0f} dtk)")
    cv = pd.DataFrame(rows)
    cv_sum = (cv.groupby(["model", "set", "params"])
              .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), MdAPE_mean=("MdAPE_pct", "mean"),
                   R2_log_mean=("R2_log", "mean")).reset_index())
    cv_sum["terbaik"] = cv_sum.groupby(["model", "set"]).MAE_mean.transform("min") == cv_sum.MAE_mean
    cv_sum.round(4).to_csv(out / "cv_table.csv", index=False)
    cv.round(4).to_csv(out / "cv_per_fold.csv", index=False)
    best = {f"{r.model}|{r.set}": json.loads(r.params) for r in cv_sum[cv_sum.terbaik].itertuples()}
    (out / "best_params.json").write_text(json.dumps(best, indent=1))
    log("CV selesai")

    # ---------------- Test ----------------
    fz = Featurizer(with_hgb).fit(tr)
    XA, XB = fz.transform(tr), fz.transform(te)
    y = te[TARGET].values
    preds = {"Baseline median": np.full(len(te), np.median(tr[TARGET]))}
    for kind in grids:
        for s in SETS:
            preds[f"{kind}|{s}"] = fit_predict(kind, s, best[f"{kind}|{s}"], XA[kind][s], tr[TARGET].values,
                                               XB[kind][s], n_tab)
    # ablation tambahan (Ridge, alpha terbaik Fusi)
    alpha_f = best["ridge|Fusi"]
    no_pp = [c for c in TABULAR_CAT if c != "pay_period"]
    fz2 = Featurizer(False, tab_cols=no_pp).fit(tr)
    preds["ridge|Fusi tanpa pay_period"] = fit_predict("ridge", "Fusi", alpha_f, fz2.transform(tr)["ridge"]["Fusi"],
                                                       tr[TARGET].values, fz2.transform(te)["ridge"]["Fusi"], n_tab)
    tr_u, te_u = add_text_cols(tr, masked=False), add_text_cols(te, masked=False)
    fz3 = Featurizer(False).fit(tr_u)
    preds["ridge|Fusi tanpa masking"] = fit_predict("ridge", "Fusi", alpha_f, fz3.transform(tr_u)["ridge"]["Fusi"],
                                                    tr[TARGET].values, fz3.transform(te_u)["ridge"]["Fusi"], n_tab)
    test_tab = pd.DataFrame([{"model_set": k, **regression_metrics(y, v)} for k, v in preds.items()])
    test_tab.round(4).to_csv(out / "test_table.csv", index=False)
    pd.DataFrame({"job_id": te.job_id, "y": y, "pay_period": te.pay_period, "exp": te.exp,
                  **{k: np.round(v) for k, v in preds.items()}}).to_csv(out / "test_predictions.csv", index=False)
    log("test selesai")

    # ---------------- Bootstrap per perusahaan ----------------
    groups = company_groups(te)
    abs_err = {k: np.abs(v - y) for k, v in preds.items()}
    boot = group_bootstrap(abs_err, groups, n_boot=500 if args.quick else 2000)
    pairs = []
    for kind in grids:
        pairs += [(f"{kind}|Fusi", f"{kind}|Teks"), (f"{kind}|Fusi", f"{kind}|T"),
                  (f"{kind}|Teks", f"{kind}|T"), (f"{kind}|Teks", f"{kind}|Judul")]
    if with_hgb:
        pairs += [("hgb|Fusi", "ridge|Fusi")]
    pairs += [("ridge|Fusi", "ridge|Fusi tanpa pay_period"), ("ridge|Fusi", "ridge|Fusi tanpa masking")]
    brow = []
    for a_, b_ in pairs:
        d = boot[a_] - boot[b_]
        lo, hi = ci95(d)
        brow.append({"A": a_, "B": b_, "dMAE_A_minus_B": abs_err[a_].mean() - abs_err[b_].mean(),
                     "ci_lo": lo, "ci_hi": hi, "A_lebih_baik_signifikan": hi < 0, "B_lebih_baik_signifikan": lo > 0})
    pd.DataFrame(brow).round(2).to_csv(out / "bootstrap_delta.csv", index=False)

    # ---------------- Per kelompok ----------------
    grp = []
    for col in ["pay_period", "exp"]:
        for val, idx in te.groupby(col).groups.items():
            idx = np.asarray(list(idx))
            if len(idx) < 30:
                continue
            r = {"kelompok": col, "nilai": val, "n": len(idx)}
            for k in ["Baseline median"] + [f"ridge|{s}" for s in SETS] + ([f"hgb|{s}" for s in SETS] if with_hgb else []):
                r[k] = round(float(abs_err[k][idx].mean()))
            grp.append(r)
    pd.DataFrame(grp).to_csv(out / "per_group.csv", index=False)

    # ---------------- Grafik ----------------
    plot_ablation(test_tab, boot, grids, out / "fig_ablation.png")
    summary = {"n_train": len(tr), "n_test": len(te), "best_params": best,
               "test_MAE": {r.model_set: round(r.MAE) for r in test_tab.itertuples()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary["test_MAE"], indent=1))


def replot(out):
    tp = pd.read_csv(out / "test_predictions.csv")
    te = load_clean().set_index("job_id").loc[tp.job_id].reset_index()
    test_tab = pd.read_csv(out / "test_table.csv")
    models = [c for c in tp.columns if c not in ("job_id", "y", "pay_period", "exp")]
    boot = group_bootstrap({m: np.abs(tp[m] - tp.y).values for m in models}, company_groups(te))
    grids = {k: None for k in ("ridge", "hgb") if f"{k}|Fusi" in models}
    plot_ablation(test_tab, boot, grids, out / "fig_ablation.png")


def plot_ablation(test_tab, boot, grids, path):
    labels = {"T": "Tabular saja", "Judul": "Judul saja", "Teks": "Judul + deskripsi", "Fusi": "Fusi (teks + tabular)"}
    colors = {"ridge": "#0E7C7B", "hgb": "#94A3B8"}
    names = {"ridge": "Ridge", "hgb": "HistGradientBoosting"}
    mae = test_tab.set_index("model_set").MAE
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    kinds = list(grids)
    h = 0.8 / len(kinds)
    for i, kind in enumerate(kinds):
        ys = np.arange(len(SETS)) + (i - (len(kinds) - 1) / 2) * h
        vals = [mae[f"{kind}|{s}"] for s in SETS]
        err = np.array([[mae[f"{kind}|{s}"] - ci95(boot[f"{kind}|{s}"])[0], ci95(boot[f"{kind}|{s}"])[1] - mae[f"{kind}|{s}"]]
                        for s in SETS]).T
        ax.barh(ys, vals, height=h * 0.85, color=colors[kind], label=names[kind], xerr=err,
                error_kw={"ecolor": "#334155", "lw": 1, "capsize": 2})
        for yv, v in zip(ys, vals):
            ax.text(v + err.max() + 300, yv, f"${v:,.0f}", va="center", fontsize=8, color="#334155")
    ax.axvline(mae["Baseline median"], color="#B91C1C", lw=1, ls="--")
    ax.text(mae["Baseline median"], -0.62, f"baseline median ${mae['Baseline median']:,.0f} ", color="#B91C1C",
            fontsize=8, ha="right", va="center")
    ax.set_yticks(range(len(SETS)), [labels[s] for s in SETS])
    ax.set_xlabel("MAE di data test (USD), garis = CI 95% bootstrap per perusahaan")
    ax.set_title("RQ1 — Akurasi tiap set fitur (semakin kecil semakin baik)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, mae["Baseline median"] * 1.08)
    ax.set_ylim(len(SETS) - 0.5, -0.85)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    if len(kinds) > 1:
        ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(0.9, 0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
