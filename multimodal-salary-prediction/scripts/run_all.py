"""Jalankan seluruh pipeline berurutan dan simpan lognya.

Jalankan dari folder multimodal-salary-prediction:
    python scripts/run_all.py                 # semua langkah (±50 menit)
    python scripts/run_all.py --lewati rq1    # lewati langkah tertentu (nama langkah, pisah koma)

Log: logs/run_all_YYYYMMDD_HHMMSS.log berisi lingkungan (Python, paket, CPU, commit),
keluaran tiap skrip dengan jam, durasi per langkah, ringkasan metrik dari results/,
dan daftar file results/ & models/ yang berubah dibanding commit (cek reproduksibilitas).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

LANGKAH = [
    ("dataset", "Bangun dataset bersih + split per perusahaan",
     ["scripts/build_dataset.py", "--postings", "../archive/postings.csv"]),
    ("rq1", "RQ1 ablation tabular/judul/teks/fusi (Ridge + HGB)", ["scripts/rq1_ablation.py"]),
    ("rq2", "RQ2 premi skill (OLS + SE cluster + FDR)", ["scripts/rq2_skills.py"]),
    ("rq3", "RQ3 klaster profesi (TF-IDF -> SVD -> KMeans)", ["scripts/rq3_clusters.py"]),
    ("rq4_data", "RQ4 data uji MotherDuck 2025-26", ["scripts/build_motherduck_test.py"]),
    ("rq4", "RQ4 evaluasi generalisasi", ["scripts/rq4_eval.py"]),
    ("model_app", "Latih model aplikasi (fusi Ridge alpha dari RQ1)", ["scripts/train_baseline.py"]),
    ("aset_app", "Aset aplikasi (kuantil error out-of-fold, skill)", ["scripts/build_app_assets.py"]),
    ("hasil", "Bahan halaman Hasil penelitian", ["scripts/build_hasil_penelitian.py"]),
    ("uji_app", "Uji asap aplikasi (AppTest)", ["tests/test_app.py"]),
]

PAKET = ["pandas", "numpy", "scikit-learn", "scipy", "statsmodels", "pyarrow", "joblib", "streamlit", "matplotlib"]


class Log:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, teks=""):
        print(teks, flush=True)
        self.f.write(teks + "\n")
        self.f.flush()


def durasi(detik):
    m, s = divmod(int(round(detik)), 60)
    return f"{m} mnt {s:02d} dtk"


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()
    except OSError:
        return ""


def lingkungan(log):
    log(f"Mulai        : {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"Python       : {sys.version.split()[0]} ({PY})")
    log(f"OS           : {platform.platform()}")
    log(f"CPU          : {platform.processor() or '-'} | {os.cpu_count()} logical core")
    log(f"Commit       : {git('rev-parse', '--short', 'HEAD')} ({git('rev-parse', '--abbrev-ref', 'HEAD')})")
    for p in PAKET:
        try:
            log(f"  {p:<13}: {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            log(f"  {p:<13}: (tidak terpasang)")


def jalankan(log, nama, ket, args):
    log("")
    log("=" * 78)
    log(f"[{nama}] {ket}")
    log(f"$ python {' '.join(args)}")
    log("=" * 78)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    proc = subprocess.Popen([PY, "-u", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    for baris in proc.stdout:
        log(f"{time.strftime('%H:%M:%S')} | {baris.rstrip()}")
    kode = proc.wait()
    dt = time.time() - t0
    log(f"-> [{nama}] {'SELESAI' if kode == 0 else f'GAGAL (exit {kode})'} dalam {durasi(dt)}")
    return kode, dt


def baca(path):
    try:
        return json.loads((ROOT / path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ringkasan_metrik(log):
    log("")
    log("RINGKASAN METRIK (dibaca dari results/ dan models/)")
    r1 = baca("results/rq1/summary.json")
    if r1:
        log(f"RQ1  n train {r1['n_train']:,} | n test {r1['n_test']:,}")
        for k, v in r1["test_MAE"].items():
            log(f"     MAE test {k:<28} ${v:,}")
    r2 = baca("results/rq2/model_info.json")
    if r2:
        log(f"RQ2  skill diuji {r2['n_skill_diuji']} | signifikan FDR 5% {r2['n_signifikan_fdr5']} "
            f"(+{r2['n_premi_positif_signifikan']} / -{r2['n_premi_negatif_signifikan']}) | "
            f"R2 {r2['R2_kontrol_saja']} (kontrol) -> {r2['R2']} (+skill)")
    r3 = baca("results/rq3/kruskal.json")
    if r3:
        log(f"RQ3  k {r3['k']} | silhouette {r3['silhouette']} | Kruskal H {r3['kruskal_H']:,} | "
            f"eps2 {r3['epsilon2']} | R2 log-gaji {r3['R2_log_gaji_senioritas_state']} -> "
            f"{r3['R2_log_gaji_senioritas_state_cluster']}")
    tab4 = ROOT / "results/rq4/rq4_table.csv"
    if tab4.exists():
        import pandas as pd
        t = pd.read_csv(tab4)
        kol = [c for c in ["model", "data_uji", "n", "MAE", "MdAPE_pct", "spearman"] if c in t.columns]
        log("RQ4")
        for baris in t[kol].round(3).to_string(index=False).splitlines():
            log("     " + baris)
    meta = baca("models/meta.json")
    if meta:
        m = meta["metrics_test"]
        log(f"App  MAE ${m['MAE']:,} | MdAPE {m['MdAPE_pct']}% | R2 log {m['R2_log']} | "
            f"cakupan P10-P90 {m['coverage_p10_p90_pct']}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lewati", default="", help="nama langkah dipisah koma, mis. rq4_data,uji_app")
    a = ap.parse_args()
    lewati = {s.strip() for s in a.lewati.split(",") if s.strip()}

    (ROOT / "logs").mkdir(exist_ok=True)
    path = ROOT / "logs" / f"run_all_{datetime.now():%Y%m%d_%H%M%S}.log"
    log = Log(path)
    log("LOG MENJALANKAN SELURUH PIPELINE - Multimodal Salary Prediction")
    lingkungan(log)

    hasil, t_total = [], time.time()
    for nama, ket, args in LANGKAH:
        if nama in lewati:
            hasil.append((nama, "dilewati", 0.0))
            continue
        kode, dt = jalankan(log, nama, ket, args)
        hasil.append((nama, "OK" if kode == 0 else f"GAGAL ({kode})", dt))
        if kode != 0:
            log("Berhenti: langkah berikutnya bergantung pada langkah ini.")
            break

    log("")
    log("=" * 78)
    log("RINGKASAN DURASI")
    for nama, status, dt in hasil:
        log(f"  {nama:<10} {status:<10} {durasi(dt):>14}")
    log(f"  {'TOTAL':<10} {'':<10} {durasi(time.time() - t_total):>14}")
    ringkasan_metrik(log)

    log("")
    log("CEK REPRODUKSIBILITAS: file results/ & models/ yang berbeda dari commit")
    beda = git("status", "--short", "--", "results", "models")
    log(beda if beda else "  (tidak ada: semua keluaran identik dengan yang sudah di-commit)")
    log("")
    log(f"Selesai      : {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"Log tersimpan: {path.relative_to(ROOT)}")
    sys.exit(0 if all(s in ("OK", "dilewati") for _, s, _ in hasil) else 1)


if __name__ == "__main__":
    main()
