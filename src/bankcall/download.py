"""Step 2a: download the UCI Bank Marketing dataset and extract bank-additional-full.csv.

Usage:
    uv run bankcall-download                 # download from UCI
    uv run bankcall-download --from-file X   # use a zip/csv you downloaded by hand

The UCI archive is a zip that contains two inner zips (bank.zip and
bank-additional.zip). We search recursively for the target CSV so the script
keeps working if UCI repackages the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from bankcall.data import validate_raw
from bankcall.paths import RAW, RAW_CSV

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
TARGET_NAME = "bank-additional-full.csv"


def _find_in_zip(zf: zipfile.ZipFile, name: str, depth: int = 0) -> bytes | None:
    """Return the bytes of `name` inside `zf`, looking into nested zips (max depth 3)."""
    for info in zf.infolist():
        base = Path(info.filename).name
        if base == name and not info.filename.startswith("__MACOSX"):
            return zf.read(info)
    if depth >= 3:
        return None
    for info in zf.infolist():
        if info.filename.lower().endswith(".zip") and not info.filename.startswith("__MACOSX"):
            with zipfile.ZipFile(io.BytesIO(zf.read(info))) as inner:
                found = _find_in_zip(inner, name, depth + 1)
                if found is not None:
                    return found
    return None


def _download(url: str) -> bytes:
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "bankcall-course-project"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", type=Path, help="Local .zip or .csv to use instead of downloading")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing raw CSV")
    args = parser.parse_args(argv)

    if RAW_CSV.exists() and not args.force:
        print(f"{RAW_CSV} already exists (use --force to re-download).")
    else:
        RAW.mkdir(parents=True, exist_ok=True)
        if args.from_file and args.from_file.suffix.lower() == ".csv":
            shutil.copyfile(args.from_file, RAW_CSV)
        else:
            blob = args.from_file.read_bytes() if args.from_file else _download(UCI_URL)
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                data = _find_in_zip(zf, TARGET_NAME)
            if data is None:
                print(f"ERROR: {TARGET_NAME} not found inside the archive.", file=sys.stderr)
                return 1
            RAW_CSV.write_bytes(data)
        print(f"Saved {RAW_CSV}")

    sha = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    print(f"sha256 = {sha}")
    validate_raw(RAW_CSV)
    print("Validation passed: 41,188 rows x 21 columns with the expected schema.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
