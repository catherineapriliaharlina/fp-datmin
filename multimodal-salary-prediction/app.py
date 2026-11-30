"""Streamlit: estimasi gaji wajar sebuah lowongan + alasannya (MVP sesuai docs/RANCANGAN.md bagian 6).

Fitur wajib: (1) form input tanpa views/applies, (2) estimasi + rentang, (3) "kenapa angkanya segini",
(4) posisi di pasar, (5) cek tawaran.
Tambahan (TODO jika waktu cukup): simulasi skill (RQ2), lowongan serupa, label cluster peran (RQ3).

Jalankan:  streamlit run app.py   (butuh models/ dari scripts/train_baseline.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from salary_common import HOURS_PER_YEAR, TABULAR_CAT, TEXT_COL, build_text  # noqa: E402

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


def usd(x: float) -> str:
    return "$" + f"{x:,.0f}".replace(",", ".")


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

if not go:
    st.info("Isi form lalu tekan **Hitung estimasi**. Tidak perlu views/applies: model hanya memakai "
            "informasi yang tersedia saat lowongan dibuat.")
    st.stop()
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
            y=alt.Y("fitur:N", sort="-x", title=None),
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
    st.caption(f"Sebaran gaji {len(peer):,} lowongan sejenis ({label}) di data latih.")
    hist = alt.Chart(peer).mark_bar(color="#CBD5E1").encode(
        x=alt.X("normalized_salary:Q", bin=alt.Bin(maxbins=40), title="Gaji tahunan (USD)"),
        y=alt.Y("count():Q", title="Jumlah lowongan"))
    rule = alt.Chart(pd.DataFrame({"x": [pred]})).mark_rule(color="#0D9488", size=3).encode(x="x:Q")
    st.altair_chart(hist + rule, width="stretch")
    pct = (peer.normalized_salary < pred).mean() * 100
    st.write(f"Estimasi ini lebih tinggi dari **{pct:.0f}%** lowongan sejenis.")

# ---------------- Batasan ----------------
with st.expander("Batasan model (wajib dibaca)", expanded=True):
    st.markdown(
        f"- Dilatih dari lowongan **AS, April 2024**. {meta['rq4_note']} Estimasi bisa terlalu rendah untuk "
        "kondisi sekarang.\n"
        "- Hanya untuk gaji **AS dalam USD**, bukan pasar Indonesia.\n"
        "- Perkiraan pasar, **bukan** nasihat keputusan gaji perorangan.\n"
        f"- Kinerja di data test (perusahaan yang belum pernah dilihat model): MAE {usd(m['MAE'])}, "
        f"error relatif median {m['MdAPE_pct']}%.")
