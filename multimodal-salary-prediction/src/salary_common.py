"""Aturan bersama proyek Multimodal Salary Prediction.

Semua notebook/skrip WAJIB memakai fungsi di sini supaya pembersihan, masking,
split, dan fitur konsisten dengan rancangan (docs/RANCANGAN.md).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konstanta rancangan
# ---------------------------------------------------------------------------
SALARY_MIN, SALARY_MAX = 15_000, 500_000          # USD per tahun
HOURS_PER_YEAR = 2_080                             # asumsi full-time
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Kolom yang baru diketahui SETELAH lowongan tayang, atau membocorkan target.
FORBIDDEN_COLS = [
    "views", "applies", "expiry", "closed_time",
    "min_salary", "med_salary", "max_salary",
]
TARGET = "normalized_salary"                        # hanya sebagai target

TABULAR_CAT = ["exp", "work_type", "remote", "state", "industry", "company_size", "pay_period"]
TEXT_COL = "text_masked"

US_STATES = set(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
    "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()
)
# Area metro LinkedIn yang sering muncul -> state
METRO_TO_STATE = {
    "New York City Metropolitan Area": "NY", "San Francisco Bay Area": "CA",
    "Los Angeles Metropolitan Area": "CA", "Greater Seattle Area": "WA", "Greater Boston": "MA",
    "Washington DC-Baltimore Area": "DC", "Dallas-Fort Worth Metroplex": "TX",
    "Greater Chicago Area": "IL", "Atlanta Metropolitan Area": "GA",
    "Denver Metropolitan Area": "CO", "Austin, Texas Metropolitan Area": "TX",
}
STATE_NAMES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC",
}

# Filter "peran data" yang sama untuk LinkedIn & MotherDuck (RQ4)
DATA_ROLE_RE = re.compile(
    r"\b(?:data|analyst|analytics|scientist|machine learning|ml|ai|bi|business intelligence|statistician|quantitative)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Teks
# ---------------------------------------------------------------------------
_SALARY_IN_TEXT = re.compile(
    r"(\$|usd|us\$|£|€|gbp|eur)\s?\d[\d,\.]*\s?(k|K)?"
    r"|\d[\d,\.]*\s?(k|K)?\s?(usd|dollars|gbp|eur)"
    r"|\b\d{1,3}(,\d{3})+(\.\d+)?\b"
    r"|\b\d{2,3}(\.\d+)?\s?[kK]\b",
    re.I,
)


def mask_salary(text: str) -> str:
    """Ganti angka gaji di teks dengan token 'salmask' (cegah kebocoran target)."""
    return _SALARY_IN_TEXT.sub(" salmask ", str(text))


def clean_text(text: str) -> str:
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s\+\#]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def build_text(title, description) -> str:
    """Teks model = judul + deskripsi (masked). Skill/industri TIDAK digabung ke teks."""
    return clean_text(f"{title or ''} . {mask_salary(description or '')}")


# ---------------------------------------------------------------------------
# Lokasi
# ---------------------------------------------------------------------------
def parse_state(location) -> str:
    """'City, ST' -> 'ST'; area metro -> state; 'X, United States' -> state; selain itu 'Unknown'."""
    loc = (location or "").strip()
    m = re.search(r",\s*([A-Z]{2})$", loc)
    if m and m.group(1) in US_STATES:
        return m.group(1)
    if loc in METRO_TO_STATE:
        return METRO_TO_STATE[loc]
    m = re.match(r"^(.+?),\s*United States$", loc)
    if m and m.group(1) in STATE_NAMES:
        return STATE_NAMES[m.group(1)]
    return "Unknown"


def parse_country(location) -> str:
    loc = (location or "").strip()
    if parse_state(loc) != "Unknown" or loc == "United States" or loc.endswith("United States"):
        return "United States"
    return loc.split(",")[-1].strip() or "Unknown"


# ---------------------------------------------------------------------------
# Ekstraksi gaji dari teks (data uji RQ4 / MotherDuck)
# ---------------------------------------------------------------------------
_NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*([kK])?"
_CUR = r"(\$|£|€|USD|GBP|EUR)"
# Akhiran setelah batas bawah ("/year", " USD", " per year") dan pemisah rentang ("-", "--", "to", "and").
# v1 tidak mengenali ini sehingga sering hanya mengambil batas bawah (cek manual 100 sampel: 86% benar).
_GAP = r"(?:\s*(?:USD|GBP|EUR|/\s*(?:year|yr|annum|hour|hr)|per (?:year|annum|hour)|annually|a year|\((?:min|minimum)\)))?"
_SEP = r"\s*(?:--|-|–|—|up to|to|and)\s*"
_RANGE = re.compile(_CUR + r"\s?" + _NUM + r"(?:" + _GAP + _SEP + r"(?:USD|GBP|EUR)?\s*" + _CUR + r"?\s?" + _NUM + r")?", re.I)
_NOT_SALARY = re.compile(r"\s*(?:m\b|mm\b|b\b|bn\b|million|billion|trillion)")
# "$20K bonus", "$10K housing stipend": tunjangan, bukan gaji
_PERK = re.compile(r"\s*(?:[a-z\-]+\s)?(?:bonus|stipend|reimburs|allowance|relocation|credit)")
# "Min $80K - Max $90K", "Minimum: $82,000 ... Maximum: $124,000" (v3)
_MINMAX = re.compile(r"\bmin(?:imum)?\b[^$£€\n]{0,25}?" + _CUR + r"\s?" + _NUM + r"[\s\S]{0,80}?\bmax(?:imum)?\b[^$£€\n]{0,25}?"
                     + _CUR + r"\s?" + _NUM, re.I)


def _num(n, k):
    v = float(n.replace(",", ""))
    return v * 1000 if k else v


def extract_salary(text):
    """Ambil gaji pertama yang masuk akal dari teks.

    Return (currency, period, annual_value) atau (None, None, nan).
    Per jam hanya jika ada kata hour/hr (x2.080); per bulan x12; tahunan jika >= 15.000.
    Angka yang diikuti million/billion/M/B/+ atau kata bonus/stipend dibuang.
    Versi: v1 (cek manual 86%) -> v2 pemisah rentang (90% di sampel baru) -> v3 format min/max, akhiran K,
    "up to", tunjangan (lihat config/rq4_manual_labels.csv).
    """
    text = text or ""
    cands = sorted(list(_RANGE.finditer(text)) + list(_MINMAX.finditer(text)), key=lambda m: m.start())
    for m in cands:
        cur = {"$": "USD", "£": "GBP", "€": "EUR"}.get(m.group(1).upper(), m.group(1).upper())
        lo = _num(m.group(2), m.group(3))
        hi = _num(m.group(5), m.group(6)) if m.group(5) else lo
        if m.group(5) and m.group(6) and not m.group(3) and lo < 1000:    # "$110-130K"
            lo *= 1000
        if hi < lo:
            continue
        ctx = text[m.end():m.end() + 40].lower()
        # "+" tepat menempel di angka ("$5M+", "$100k+") = bukan gaji; "$225,000 + bonus" tetap gaji
        plus_adjacent = ctx.startswith("+") and not m.group(0)[-1].isspace()
        if plus_adjacent or _NOT_SALARY.match(ctx) or _PERK.match(ctx):
            continue
        if re.search(r"per\s*hour|/\s*h(ou)?r|hourly|an hour", ctx) and 7 <= hi <= 300:
            return cur, "HOURLY", (lo + hi) / 2 * HOURS_PER_YEAR
        if re.search(r"per\s*month|/\s*mo|monthly", ctx):
            return cur, "MONTHLY", (lo + hi) / 2 * 12
        if hi >= 15_000:
            return cur, "YEARLY", (lo + hi) / 2
    return None, None, np.nan


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def company_groups(df: pd.DataFrame) -> pd.Series:
    """Grup untuk split per perusahaan; lowongan tanpa company_id jadi grupnya sendiri."""
    return df["company_id"].fillna(-df["job_id"]).astype("int64")


# ---------------------------------------------------------------------------
# Data, metrik, bootstrap (dipakai skrip RQ1-RQ4)
# ---------------------------------------------------------------------------
def project_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[1]


def load_clean() -> pd.DataFrame:
    """clean.parquet hasil scripts/build_dataset.py (kolom split & fold sudah beku)."""
    return pd.read_parquet(project_root() / "data" / "processed" / "clean.parquet")


def title_text(title) -> str:
    """Teks judul saja (untuk ablation 'Judul')."""
    return clean_text(mask_salary(title or ""))


def regression_metrics(y, pred) -> dict:
    y = np.asarray(y, float)
    pred = np.clip(np.asarray(pred, float), 1, None)
    ly, lp = np.log(y), np.log(pred)
    return {
        "n": int(len(y)),
        "MAE": float(np.mean(np.abs(pred - y))),
        "MedAE": float(np.median(np.abs(pred - y))),
        "RMSE": float(np.sqrt(np.mean((pred - y) ** 2))),
        "MdAPE_pct": float(np.median(np.abs(pred / y - 1)) * 100),
        "R2_log": float(1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2)),
    }


def group_bootstrap(values_by_row: dict, groups, n_boot: int = 2000, seed: int = RANDOM_STATE) -> dict:
    """Bootstrap per grup (perusahaan) untuk rata-rata beberapa deret sekaligus.

    values_by_row: {nama: array per baris}, mis. error absolut tiap model.
    Grup di-resample dengan pengembalian; rata-rata dihitung ulang dari jumlah per grup.
    Return {nama: array n_boot rata-rata bootstrap}.
    """
    g = pd.Series(np.asarray(groups))
    codes, uniq = pd.factorize(g)
    cnt = np.bincount(codes)
    sums = {k: np.bincount(codes, weights=np.asarray(v, float)) for k, v in values_by_row.items()}
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in values_by_row}
    G = len(uniq)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        n = (w * cnt).sum()
        for k in values_by_row:
            out[k][b] = (w * sums[k]).sum() / n
    return out


def ci95(a) -> tuple[float, float]:
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ---------------------------------------------------------------------------
# Teks untuk clustering peran (RQ3) dan label cluster di aplikasi
# ---------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|•|\s{3,}")
_EEO_RE = re.compile(
    r"gender|race|religion|national origin|disabilit|veteran|sexual orientation|equal opportunity|"
    r"protected|marital|genetic information|ancestry|pregnan|creed", re.I)
BOILER_MIN = 5


def _sentences(desc):
    desc = desc if isinstance(desc, str) else ""
    out = []
    for x in _SENT_SPLIT.split(desc):
        x = re.sub(r"\s+", " ", x).strip().lower()
        if len(x) > 25 and len(_EEO_RE.findall(x)) < 2:      # buang kalimat EEO
            out.append(x)
    return out


def cluster_texts(titles, descs, boiler=None):
    """Teks clustering: judul x3 + deskripsi tanpa kalimat template & EEO.

    boiler=None -> kalimat template dihitung dari data ini (kalimat identik di >= 5 lowongan).
    Return (texts, boiler).
    """
    from collections import Counter
    sents = [_sentences(d) for d in descs]
    if boiler is None:
        cnt = Counter(x for ss in sents for x in set(ss))
        boiler = {x for x, c in cnt.items() if c >= BOILER_MIN}
    texts = []
    for t, ss in zip(titles, sents):
        t = t if isinstance(t, str) else ""
        body = " . ".join(x for x in ss if x not in boiler)
        texts.append(build_text(f"{t} . {t} . {t}", body))
    return texts, boiler
