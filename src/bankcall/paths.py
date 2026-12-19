"""Project paths. Everything is relative to the repo root so the project runs from a fresh checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_CSV = RAW / "bank-additional-full.csv"
CLEAN_PARQUET = PROCESSED / "bank_clean.parquet"
MACRO_CSV = EXTERNAL / "macro_monthly.csv"
