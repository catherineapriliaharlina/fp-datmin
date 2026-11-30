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
_RANGE = re.compile(_CUR + r"\s?" + _NUM + r"(?:\s*(?:-|–|—|to)\s*" + _CUR + r"?\s?" + _NUM + r")?", re.I)
_NOT_SALARY = re.compile(r"\s*(m\b|mm\b|b\b|bn\b|million|billion|trillion|\+)")


def _num(n, k):
    v = float(n.replace(",", ""))
    return v * 1000 if k else v


def extract_salary(text):
    """Ambil gaji pertama yang masuk akal dari teks.

    Return (currency, period, annual_value) atau (None, None, nan).
    Per jam hanya jika ada kata hour/hr (x2.080); per bulan x12; tahunan jika >= 15.000.
    Angka yang diikuti million/billion/M/B/+ dibuang.
    """
    text = text or ""
    for m in _RANGE.finditer(text):
        cur = {"$": "USD", "£": "GBP", "€": "EUR"}.get(m.group(1).upper(), m.group(1).upper())
        lo = _num(m.group(2), m.group(3))
        hi = _num(m.group(5), m.group(6)) if m.group(5) else lo
        if hi < lo:
            continue
        ctx = text[m.end():m.end() + 40].lower()
        if _NOT_SALARY.match(ctx):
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
