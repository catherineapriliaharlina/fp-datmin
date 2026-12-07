"""Streamlit: estimasi gaji wajar sebuah lowongan + alasannya (MVP sesuai docs/RANCANGAN.md bagian 6).

Fitur: (1) form input tanpa views/applies, (2) estimasi + rentang, (3) "kenapa angkanya segini",
(4) posisi di pasar, (5) cek tawaran, (6) simulasi skill (RQ2), (7) lowongan serupa, (8) kelompok peran (RQ3).

Jalankan:  streamlit run app.py
Butuh: models/ (train_baseline.py, rq3_clusters.py), results/rq2/premi_skill.csv, config/*.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from salary_common import HOURS_PER_YEAR, TABULAR_CAT, TEXT_COL, build_text, cluster_texts  # noqa: E402

st.set_page_config(page_title="Estimasi Gaji Lowongan", page_icon="💼", layout="wide")


@st.cache_resource
def load():
    pipe = joblib.load(ROOT / "models" / "fusion_ridge.joblib")
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    ref = pd.read_parquet(ROOT / "models" / "reference.parquet")
    pre = pipe.named_steps["pre"]
    names = pre.get_feature_names_out()
    coef = pipe.named_steps["model"].regressor_.coef_
    return pipe, meta, ref, pre, names, coef


@st.cache_resource
def load_extras():
    """Bahan fitur 6-8. Bagian yang filenya belum ada = None (fiturnya disembunyikan)."""
    ex = {}
    try:
        sk = pd.read_csv(ROOT / "config" / "skills.csv", dtype=str).fillna("")
        prem = pd.read_csv(ROOT / "results" / "rq2" / "premi_skill.csv")
        prem = prem[prem.signifikan].merge(sk[["skill", "pola"]], on="skill")
        prem["rx"] = [re.compile(x, re.I) for x in prem.pola]
        ex["premi"] = prem
    except FileNotFoundError:
        ex["premi"] = None
    try:
        cp = joblib.load(ROOT / "models" / "cluster_pipe.joblib")
        Z = np.load(ROOT / "models" / "similar_index.npz")["Z"].astype(np.float32)
        sim_meta = pd.read_parquet(ROOT / "models" / "similar_meta.parquet")
        lab = pd.read_csv(ROOT / "config" / "cluster_labels.csv", dtype={"nama_final": str}).fillna("")
        lab["nama"] = np.where(lab.nama_final.str.strip() != "", lab.nama_final, lab.nama_usulan)
        cs = pd.read_csv(ROOT / "results" / "rq3" / "cluster_salary.csv")
        ex["cluster"] = (cp, Z, sim_meta, lab.set_index("cluster").nama, cs.set_index("cluster"))
    except FileNotFoundError:
        ex["cluster"] = None
    return ex


def num(x: float) -> str:
    """Format angka gaya Indonesia: 3.811"""
    return f"{x:,.0f}".replace(",", ".")


def usd(x: float) -> str:
    return "$" + num(x)


def explain(pre, names, coef, row: pd.DataFrame, top: int = 8):
    """Kontribusi tiap fitur aktif ke log-gaji (Ridge linear): nilai fitur x koefisien."""
    x = pre.transform(row)
    x = x.tocsr() if hasattr(x, "tocsr") else x
    idx = x.indices
    contrib = x.data * coef[idx]
    df = pd.DataFrame({"fitur": names[idx], "log": contrib})
    df["efek_pct"] = (np.exp(df.log) - 1) * 100
    df["jenis"] = np.where(df.fitur.str.startswith("text__"), "Kata di teks", "Atribut lowongan")
    df = df[~df.fitur.str.contains("salmask")]           # token penanda angka gaji yang disamarkan

    def label(f: str) -> str:
        if f.startswith("text__"):
            return f"“{f[6:]}”"
        f = f[5:]
        for c in sorted(TABULAR_CAT, key=len, reverse=True):
            if f.startswith(c + "_"):
                return f"{c} = {f[len(c) + 1:]}"
        return f
    df["fitur"] = df.fitur.map(label)
    up = df.sort_values("log", ascending=False).head(top)
    down = df.sort_values("log").head(top)
    return up[up.log > 0], down[down.log < 0]


try:
    pipe, meta, ref, pre, names, coef = load()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan dulu: `python scripts/build_dataset.py --postings <postings.csv>` "
             "lalu `python scripts/train_baseline.py`.")
    st.stop()

ch = meta["choices"]
m = meta["metrics_test"]
extras = load_extras()

st.title("Estimasi gaji wajar sebuah lowongan")
st.caption("Model gabungan teks (judul + deskripsi) dan atribut lowongan. "
           f"Dilatih dari {meta['trained_on']}.")

# ---------------- (1) Form input ----------------
with st.form("input"):
    c1, c2 = st.columns([3, 2])
    with c1:
        title = st.text_input("Judul lowongan", "Senior Data Analyst")
        desc = st.text_area("Deskripsi lowongan (tempel teks lengkap)", height=260,
                            placeholder="Responsibilities, requirements, skills...")
    with c2:
        def pick(label, col, default):
            opts = ch[col]
            return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0)
        exp = pick("Senioritas", "exp", "Mid-Senior level")
        work_type = pick("Tipe kerja", "work_type", "Full-time")
        state = pick("State (AS)", "state", "CA")
        remote = "Yes" if st.checkbox("Boleh remote") else "Unknown"
        industry = st.selectbox("Industri", ["Unknown"] + [i for i in ch["industry_top"] if i != "Unknown"])
        size = pick("Ukuran perusahaan (1 kecil – 7 besar)", "company_size", "Unknown")
        period = st.radio("Gaji biasanya dinyatakan", ["YEARLY", "HOURLY"], horizontal=True,
                          format_func={"YEARLY": "per tahun", "HOURLY": "per jam"}.get)
    offer = st.number_input("Opsional: angka tawaran yang kamu terima (USD per tahun)", min_value=0, step=1000)
    go = st.form_submit_button("Hitung estimasi", type="primary")

if go:     # simpan input: hasil tetap tampil saat widget fitur 6-8 diubah (Streamlit menjalankan ulang skrip)
    st.session_state.inp = dict(title=title, desc=desc, exp=exp, work_type=work_type, state=state, remote=remote,
                                industry=industry, size=size, period=period, offer=offer)
if "inp" not in st.session_state:
    st.info("Isi form lalu tekan **Hitung estimasi**. Tidak perlu views/applies: model hanya memakai "
            "informasi yang tersedia saat lowongan dibuat.")
    st.stop()
inp = st.session_state.inp
title, desc, exp, work_type, state, remote, industry, size, period, offer = (
    inp[k] for k in ["title", "desc", "exp", "work_type", "state", "remote", "industry", "size", "period", "offer"])
if len((desc or "").split()) < 30:
    st.warning("Deskripsi pendek (< 30 kata): estimasi kurang andal karena teks adalah sinyal terkuat.")

row = pd.DataFrame([{TEXT_COL: build_text(title, desc), "exp": exp, "work_type": work_type, "remote": remote,
                     "state": state, "industry": industry, "company_size": size, "pay_period": period}])
assert list(row.columns[1:]) == TABULAR_CAT
pred = float(pipe.predict(row)[0])
q = meta["residual_log_quantiles"]
lo, hi = pred * np.exp(q["q10"]), pred * np.exp(q["q90"])

# ---------------- (2) Estimasi + rentang ----------------
a, b, c = st.columns(3)
a.metric("Estimasi gaji tahunan", usd(pred))
b.metric("Rentang wajar (80%)", f"{usd(lo)} – {usd(hi)}")
c.metric("Setara per jam", usd(pred / HOURS_PER_YEAR))
st.caption(f"Rentang dari sebaran error model pada data validasi: 8 dari 10 lowongan serupa berada di dalamnya "
           f"(di data test: {m['coverage_p10_p90_pct']}%). Error relatif median model ±{m['MdAPE_pct']}%.")

# ---------------- (5) Cek tawaran ----------------
if offer:
    if offer < lo:
        st.error(f"Tawaran {usd(offer)} **di bawah** rentang wajar ({usd(lo)} – {usd(hi)}).")
    elif offer > hi:
        st.success(f"Tawaran {usd(offer)} **di atas** rentang wajar ({usd(lo)} – {usd(hi)}).")
    else:
        st.info(f"Tawaran {usd(offer)} **di dalam** rentang wajar ({usd(lo)} – {usd(hi)}).")

left, right = st.columns(2)
# ---------------- (3) Kenapa angkanya segini ----------------
with left:
    st.subheader("Kenapa angkanya segini?")
    up, down = explain(pre, names, coef, row)
    show = pd.concat([up, down])
    if len(show):
        chart = alt.Chart(show).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("efek_pct:Q", title="Pengaruh ke prediksi (%)"),
            y=alt.Y("fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.efek_pct > 0", alt.value("#0D9488"), alt.value("#E11D48")),
            tooltip=["fitur", "jenis", alt.Tooltip("efek_pct:Q", format=".1f")],
        ).properties(height=28 * len(show))
        st.altair_chart(chart, width="stretch")
    st.caption("Hijau menaikkan, merah menurunkan prediksi, dibanding rata-rata model. Ini asosiasi dari data, "
               "bukan sebab-akibat.")

# ---------------- (4) Posisi di pasar ----------------
with right:
    st.subheader("Posisi di pasar")
    peer = ref[(ref.exp == exp) & (ref.state == state)]
    label = f"{exp}, {state}"
    if len(peer) < 30:
        peer, label = ref[ref.exp == exp], f"{exp}, semua state"
    st.caption(f"Sebaran gaji {num(len(peer))} lowongan sejenis ({label}) di data latih.")
    hist = alt.Chart(peer).mark_bar(color="#CBD5E1").encode(
        x=alt.X("normalized_salary:Q", bin=alt.Bin(maxbins=40), title="Gaji tahunan (USD)"),
        y=alt.Y("count():Q", title="Jumlah lowongan"))
    rule = alt.Chart(pd.DataFrame({"x": [pred]})).mark_rule(color="#0D9488", size=3).encode(x="x:Q")
    st.altair_chart(hist + rule, width="stretch")
    pct = (peer.normalized_salary < pred).mean() * 100
    st.write(f"Estimasi ini lebih tinggi dari **{pct:.0f}%** lowongan sejenis.")

# ---------------- (6)(7)(8) Fitur tambahan ----------------
tabs = st.tabs(["Simulasi skill", "Lowongan serupa", "Kelompok peran"])
with tabs[0]:
    prem = extras["premi"]
    if prem is None:
        st.caption("Hasil RQ2 belum ada (jalankan scripts/rq2_skills.py).")
    else:
        full = f"{title} . {desc}"
        found = prem[[bool(r.search(full)) for r in prem.rx]]
        if len(found):
            st.write("Skill/kualifikasi yang terdeteksi di lowongan ini, dan premi gajinya di data "
                     "(setelah senioritas, lokasi, industri, dll. dikontrol):")
            st.dataframe(found[["skill", "kategori", "premi_pct", "n_lowongan"]].rename(columns={
                "premi_pct": "premi (%)", "n_lowongan": "jumlah lowongan"}).round(1), hide_index=True, width="stretch")
        else:
            st.caption("Tidak ada skill dari kamus yang terdeteksi di teks.")
        cand = prem[(prem.premi_pct > 0) & ~prem.skill.isin(found.skill)].copy()
        cand["relevan"] = cand.kategori.isin(found.kategori)     # kategori yang sama dengan skill di lowongan dulu
        cand = cand.sort_values(["relevan", "premi_pct"], ascending=False)
        add = st.multiselect("Bagaimana jika lowongan ini juga meminta…", cand.skill.tolist(),
                             placeholder="Pilih satu atau beberapa skill")
        if add:
            f = float(np.prod(1 + cand.set_index("skill").premi_pct[add].values / 100))
            st.metric("Perkiraan kasar setelah ditambah", usd(pred * f), f"{(f - 1) * 100:+.1f}%")
        st.caption("Premi dari regresi RQ2 = **asosiasi**, bukan jaminan: lowongan yang meminta skill itu "
                   "cenderung bergaji lebih tinggi, tapi menambah satu kata ke lowongan tidak otomatis menaikkan gaji.")

clu = extras["cluster"]
zq = None
if clu is not None:
    cp, Z, sim_meta, cl_names, cl_sal = clu
    txt, _ = cluster_texts([title], [desc], cp["boiler"])
    zq = cp["vec"].transform(txt)
with tabs[1]:
    if zq is None:
        st.caption("Indeks lowongan belum ada (jalankan scripts/rq3_clusters.py).")
    else:
        sim = Z @ zq.ravel()
        top = np.argsort(sim)[::-1][:5]
        show = sim_meta.iloc[top][["title", "exp", "state", "industry", "normalized_salary"]].copy()
        show.insert(0, "kemiripan", sim[top].round(2))
        show["normalized_salary"] = show.normalized_salary.map(usd)
        st.write("5 lowongan di data latih yang teksnya paling mirip, beserta gaji aslinya:")
        st.dataframe(show.rename(columns={"title": "judul", "exp": "senioritas", "normalized_salary": "gaji"}),
                     hide_index=True, width="stretch")
with tabs[2]:
    if zq is None:
        st.caption("Model cluster belum ada (jalankan scripts/rq3_clusters.py).")
    else:
        c = int(cp["kmeans"].predict(zq)[0])
        r = cl_sal.loc[c]
        st.write(f"Lowongan ini paling dekat dengan kelompok **{cl_names[c]}** "
                 f"({num(r.n)} lowongan di data latih).")
        st.write(f"Gaji di kelompok ini: median **{usd(r['median'])}**, separuh lowongan berada antara "
                 f"{usd(r.q25)} dan {usd(r.q75)}.")
        st.caption("Kelompok dibentuk dari teks lowongan saja (KMeans, RQ3); gaji tidak dipakai saat "
                   "pengelompokan.")

# ---------------- Batasan ----------------
with st.expander("Batasan model (wajib dibaca)", expanded=True):
    st.markdown(
        f"- Dilatih dari lowongan **AS, April 2024**. {meta['rq4_note']} Untuk bidang lain belum diuji; "
        "gaji umumnya naik tiap tahun, jadi angka bisa sedikit tertinggal.\n"
        "- Hanya untuk gaji **AS dalam USD**, bukan pasar Indonesia.\n"
        "- Perkiraan pasar, **bukan** nasihat keputusan gaji perorangan.\n"
        f"- Kinerja di data test (perusahaan yang belum pernah dilihat model): MAE {usd(m['MAE'])}, "
        f"error relatif median {m['MdAPE_pct']}%.")
