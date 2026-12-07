"""Gaji Wajar — aplikasi Streamlit (3 halaman).

Halaman:
  1. Cek gaji        (halaman/cek_gaji.py)   estimasi + rentang + alasan + simulasi skill + iklan mirip
  2. Cari profesi       (halaman/cari_profesi.py)     gaji, keahlian yang biasanya diminta & layak dipelajari, posisi terkait
  3. Hasil penelitian   (halaman/hasil_penelitian.py) RQ1–RQ4 + grafik keahlian & 17 jenis pekerjaan, batasan, detail teknis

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
    st.Page("halaman/cari_profesi.py", title="Cari profesi"),
    st.Page("halaman/hasil_penelitian.py", title="Hasil penelitian"),
], position="top")
pg.run()
