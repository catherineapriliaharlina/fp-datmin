"""Gaji Wajar — aplikasi Streamlit (3 halaman).

Halaman:
  1. Cek gaji        (halaman/cek_gaji.py)   estimasi + rentang + alasan + simulasi skill + iklan mirip
  2. Jelajahi data   (halaman/jelajahi.py)   17 jenis pekerjaan (RQ3) + keahlian & gaji (RQ2)
  3. Cara kerja      (halaman/cara_kerja.py) cerita penelitian RQ1–RQ4, aturan anti-kebocoran, batasan

Jalankan:  streamlit run app.py
Butuh: models/ (train_baseline.py, rq3_clusters.py, build_app_assets.py), results/, config/
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Gaji Wajar", page_icon=":material/payments:", layout="wide")

pg = st.navigation([
    st.Page("halaman/cek_gaji.py", title="Cek gaji", default=True),
    st.Page("halaman/jelajahi.py", title="Jelajahi data"),
    st.Page("halaman/cara_kerja.py", title="Cara kerja"),
], position="top")
pg.run()
