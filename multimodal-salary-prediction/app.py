"""Gaji Wajar — aplikasi Streamlit (2 halaman).

Halaman:
  1. Gaji & profesi     (halaman/cek_gaji.py)          satu form (nama posisi wajib, deskripsi opsional) -> prediksi
                                                      model + profil profesi dari 200 iklan termirip (src/profil.py)
  2. Hasil penelitian   (halaman/hasil_penelitian.py)  4 sub-halaman RQ1–RQ4 dengan garis 4 node, detail teknis per RQ

Jalankan:  streamlit run app.py
Butuh: models/ (train_baseline.py, rq3_clusters.py, build_app_assets.py), results/ (+ build_hasil_penelitian.py), config/
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Gaji Wajar", page_icon=":material/payments:", layout="wide")

pg = st.navigation([
    st.Page("halaman/cek_gaji.py", title="Gaji & profesi", default=True),
    st.Page("halaman/hasil_penelitian.py", title="Hasil penelitian"),
], position="top")
pg.run()
