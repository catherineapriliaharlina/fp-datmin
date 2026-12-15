"""RQ3 — Apakah cluster peran (dari teks lowongan) punya distribusi gaji yang berbeda?

Teks clustering = judul (diulang 3x supaya bobotnya besar) + deskripsi yang sudah dibuang kalimat
template-nya (kalimat yang persis sama muncul di >= 5 lowongan: "apply via ...", rentang gaji standar
perusahaan, template agensi) dan kalimat EEO/anti-diskriminasi (lihat salary_common.cluster_texts). Tanpa ini cluster terbentuk dari template, bukan dari peran.
Pipeline: TF-IDF (10k kata, 1-2 gram, max_df 0,3) -> TruncatedSVD 100 -> normalisasi L2 -> KMeans.
k dipilih dari 8..20 dengan silhouette (sampel 5.000); bila beberapa k hampir sama baik (selisih < 0,003),
dipilih k terkecil supaya cluster mudah dibaca. Gaji TIDAK dipakai saat clustering.
Uji: Kruskal-Wallis + epsilon^2; tambahan: R^2 OLS log-gaji dengan/tanpa cluster (kontrol senioritas & state).

Nama cluster: config/cluster_labels.csv (nama_usulan diisi dari kata khas; nama_final hasil pemeriksaan manual).

Output:
    results/rq3/  k_selection.csv, cluster_terms.csv, cluster_salary.csv, kruskal.json, fig_cluster_box.png
    models/cluster_pipe.joblib     (vectorizer+SVD+normalizer+KMeans; untuk label cluster di aplikasi)
    models/similar_index.npz       (vektor SVD float16 semua lowongan; untuk "lowongan serupa")
    models/similar_meta.parquet    (judul, senioritas, state, gaji, cluster)

Pakai:
    python scripts/rq3_clusters.py            # pilih k otomatis
    python scripts/rq3_clusters.py --k 12     # paksa k tertentu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import kruskal  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import Normalizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from salary_common import RANDOM_STATE, TARGET, cluster_texts, load_clean  # noqa: E402

K_RANGE = range(8, 21)
TOL = 0.003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int)
    args = ap.parse_args()
    out = ROOT / "results" / "rq3"
    out.mkdir(parents=True, exist_ok=True)
    df = load_clean().reset_index(drop=True)

    vec_pipe = make_pipeline(
        TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=5, max_df=0.3, sublinear_tf=True,
                        stop_words=list(__import__("sklearn.feature_extraction.text", fromlist=["x"]).ENGLISH_STOP_WORDS) + ["salmask"]),
        TruncatedSVD(100, random_state=RANDOM_STATE), Normalizer())
    texts, boiler = cluster_texts(df.title.tolist(), df.description.tolist())
    print("kalimat template dibuang:", len(boiler), flush=True)
    Z = vec_pipe.fit_transform(texts)
    tfidf = vec_pipe[0].transform(texts)
    print("SVD selesai, variance explained", round(vec_pipe[1].explained_variance_ratio_.sum(), 3), flush=True)

    rng = np.random.default_rng(RANDOM_STATE)
    samp = rng.choice(len(df), 5000, replace=False)
    ks = []
    models = {}
    for k in ([args.k] if args.k else K_RANGE):
        km = KMeans(k, n_init=5, random_state=RANDOM_STATE).fit(Z)
        models[k] = km
        ks.append({"k": k, "silhouette": silhouette_score(Z[samp], km.labels_[samp]), "inertia": km.inertia_})
        print(k, round(ks[-1]["silhouette"], 4), flush=True)
    ksel = pd.DataFrame(ks)
    ksel.round(5).to_csv(out / "k_selection.csv", index=False)
    best = ksel.silhouette.max()
    k = int(ksel[ksel.silhouette >= best - TOL].k.min())
    km = models[k]
    lab = km.labels_
    df["cluster"] = lab

    # kata khas per cluster: rata-rata TF-IDF di cluster dikurangi rata-rata keseluruhan
    terms = np.array(vec_pipe[0].get_feature_names_out())
    overall = np.asarray(tfidf.mean(axis=0)).ravel()
    trows, srows = [], []
    for c in range(k):
        m = lab == c
        mean_c = np.asarray(tfidf[m].mean(axis=0)).ravel()
        top = np.argsort(mean_c - overall)[::-1][:12]
        titles = df.title[m].str.lower().value_counts().head(5).index.tolist()
        trows.append({"cluster": c, "n": int(m.sum()), "kata_khas": ", ".join(terms[top]),
                      "judul_tersering": " | ".join(titles),
                      "industri_tersering": " | ".join(df.industry[m].value_counts().head(3).index)})
        s = df[TARGET][m]
        srows.append({"cluster": c, "n": int(m.sum()), "median": round(float(s.median())),
                      "q25": round(float(s.quantile(.25))), "q75": round(float(s.quantile(.75))),
                      "mean": round(float(s.mean())),
                      "pct_hourly": round(float((df.pay_period[m] == "HOURLY").mean() * 100), 1),
                      "pct_mid_senior_ke_atas": round(float(df.exp[m].isin(["Mid-Senior level", "Director", "Executive"]).mean() * 100), 1)})
    labels = load_or_init_labels(trows)
    tdf = pd.DataFrame(trows).merge(labels[["cluster", "nama"]], on="cluster", how="left")
    sdf = pd.DataFrame(srows).merge(labels[["cluster", "nama"]], on="cluster", how="left").sort_values("median")
    tdf.to_csv(out / "cluster_terms.csv", index=False)
    sdf.to_csv(out / "cluster_salary.csv", index=False)

    groups = [df[TARGET][lab == c].values for c in range(k)]
    H, p = kruskal(*groups)
    n = len(df)
    eps2 = (H - k + 1) / (n - k)
    y = np.log(df[TARGET].values)
    base = pd.get_dummies(df[["exp", "state"]].astype(str), drop_first=True, dtype=float)
    r2_base = sm.OLS(y, sm.add_constant(base)).fit().rsquared
    withc = pd.concat([base, pd.get_dummies(df.cluster.astype(str), prefix="cl", drop_first=True, dtype=float)], axis=1)
    r2_cl = sm.OLS(y, sm.add_constant(withc)).fit().rsquared
    info = {"k": k, "kalimat_template_dibuang": len(boiler), "silhouette": round(float(ksel.set_index("k").silhouette[k]), 4),
            "svd_variance_explained": round(float(vec_pipe[1].explained_variance_ratio_.sum()), 3),
            "kruskal_H": round(float(H), 1), "p_value": float(p), "epsilon2": round(float(eps2), 4),
            "R2_log_gaji_senioritas_state": round(float(r2_base), 4),
            "R2_log_gaji_senioritas_state_cluster": round(float(r2_cl), 4),
            "median_tertinggi": sdf.iloc[-1][["cluster", "nama", "median"]].to_dict(),
            "median_terendah": sdf.iloc[0][["cluster", "nama", "median"]].to_dict()}
    info = json.loads(json.dumps(info, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (out / "kruskal.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))

    plot(df, sdf, out / "fig_cluster_box.png")

    mdir = ROOT / "models"
    joblib.dump({"vec": vec_pipe, "kmeans": km, "boiler": boiler}, mdir / "cluster_pipe.joblib", compress=3)
    np.savez_compressed(mdir / "similar_index.npz", Z=Z.astype(np.float16))
    df[["job_id", "title", "exp", "state", "industry", TARGET, "cluster"]].to_parquet(
        mdir / "similar_meta.parquet", index=False)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    print(tdf[["cluster", "n", "kata_khas", "judul_tersering"]].to_string())


def load_or_init_labels(trows):
    """Baca config/cluster_labels.csv. Jika belum ada / jumlah cluster berubah, buat baru (nama sementara)."""
    p = ROOT / "config" / "cluster_labels.csv"
    k = len(trows)
    if p.exists():
        lab = pd.read_csv(p, dtype={"nama_usulan": str, "nama_final": str}).fillna("")
        if len(lab) == k:
            lab["nama"] = np.where(lab.nama_final.str.strip() != "", lab.nama_final, lab.nama_usulan)
            return lab
    lab = pd.DataFrame({"cluster": range(k),
                        "nama_usulan": [f"Cluster {r['cluster']}: " + ", ".join(r["kata_khas"].split(", ")[:3]) for r in trows],
                        "nama_final": "", "alasan": ""})
    lab.to_csv(p, index=False)
    lab["nama"] = lab.nama_usulan
    return lab


def plot(df, sdf, path):
    order = sdf.cluster.tolist()
    names = dict(zip(sdf.cluster, sdf.nama))
    data = [df[TARGET][df.cluster == c].values / 1000 for c in order]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 1.2), dpi=150)
    bp = ax.boxplot(data, orientation="horizontal", showfliers=False, widths=0.6, patch_artist=True,
                    medianprops={"color": "#0F172A", "lw": 1.5})
    for b in bp["boxes"]:
        b.set(facecolor="#CCE7E6", edgecolor="#0E7C7B")
    ax.set_yticks(range(1, len(order) + 1), [f"{names[c]}  (n={int((df.cluster == c).sum()):,})" for c in order], fontsize=8)
    ax.set_xlabel("Gaji tahunan (ribu USD); kotak = kuartil 1–3, garis = median")
    ax.set_title("RQ3 — Sebaran gaji per cluster peran", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
