"""Step 2b (optional): download monthly Portuguese / euro-area macro series.

Usage:
    uv run bankcall-macro

Writes data/external/macro_monthly.csv with one row per month (2006-01 .. 2011-12)
so that each campaign month can later be given the *preceding* 12-24 months
of macro history as a sequence input (Step 4).

Sources (public APIs, no key needed):
* Eurostat dissemination API (JSON-stat 2.0)
    - une_rt_m       Portugal unemployment rate, monthly, seasonally adjusted, % of labour force
    - prc_hicp_manr  Portugal HICP inflation, annual rate of change, all items
    - ei_bsco_m      Portugal consumer confidence indicator, balance, seasonally adjusted
* ECB Data Portal (SDMX, CSV)
    - FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA  3-month Euribor, monthly average

Each series is fetched independently; if one fails (e.g. Eurostat renamed a code)
the others are still saved and the error message lists the codes the API offered.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from bankcall.paths import EXTERNAL, MACRO_CSV

# 2006-01 gives >= 24 months of history before the first campaign month (2008-05);
# 2011-12 lets the timeline check compare every campaign month with the series 12 months later.
START, END = "2006-01", "2011-12"
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
ECB_BASE = "https://data-api.ecb.europa.eu/service/data/"

EUROSTAT_SERIES = {
    "unemployment": ("une_rt_m", {"geo": "PT", "s_adj": "SA", "age": "TOTAL", "sex": "T", "unit": "PC_ACT"}),
    "hicp_yoy": ("prc_hicp_manr", {"geo": "PT", "coicop": "CP00", "unit": "RCH_A"}),
    "consumer_confidence": ("ei_bsco_m", {"geo": "PT", "indic": "BS-CSMCI", "s_adj": "SA", "unit": "BAL"}),
}
ECB_SERIES = {
    "euribor3m_ecb": ("FM", "M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"),
}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "bankcall-course-project"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def decode_jsonstat(payload: dict) -> pd.DataFrame:
    """Decode a JSON-stat 2.0 dataset into a long DataFrame (one column per dimension + value)."""
    dims, sizes = payload["id"], payload["size"]
    codes = {}
    for d in dims:
        index = payload["dimension"][d]["category"]["index"]
        # index may be a {code: position} dict or a list of codes
        codes[d] = sorted(index, key=index.get) if isinstance(index, dict) else list(index)
    values = payload.get("value", {})
    items = values.items() if isinstance(values, dict) else enumerate(values)
    flat, vals = zip(*[(int(k), v) for k, v in items if v is not None]) if values else ((), ())
    positions = np.unravel_index(np.array(flat, dtype=int), sizes) if flat else [[] for _ in dims]
    df = pd.DataFrame({d: np.array(codes[d], dtype=object)[pos] for d, pos in zip(dims, positions)})
    df["value"] = list(vals)
    return df


def fetch_eurostat(dataset: str, filters: dict[str, str]) -> pd.Series:
    params = {"format": "JSON", "lang": "EN", "sinceTimePeriod": START, "untilTimePeriod": END, **filters}
    url = EUROSTAT_BASE + dataset + "?" + urllib.parse.urlencode(params)
    df = decode_jsonstat(json.loads(_get(url)))
    non_time = [c for c in df.columns if c not in ("time", "value")]
    ambiguous = {c: sorted(df[c].unique()) for c in non_time if df[c].nunique() > 1}
    if ambiguous:
        raise ValueError(f"{dataset}: filters left several values, add a filter for {ambiguous}")
    if df.empty:
        raise ValueError(f"{dataset}: no observations returned for {filters}")
    s = df.set_index("time")["value"].astype(float)
    s.index = pd.PeriodIndex(s.index.str.replace("M", "-", regex=False), freq="M").astype(str)
    return s.sort_index()


def fetch_ecb(flow: str, key: str) -> pd.Series:
    params = {"startPeriod": START, "endPeriod": END, "format": "csvdata"}
    url = f"{ECB_BASE}{flow}/{key}?" + urllib.parse.urlencode(params)
    df = pd.read_csv(io.BytesIO(_get(url)))
    s = df.set_index("TIME_PERIOD")["OBS_VALUE"].astype(float)
    s.index = pd.PeriodIndex(s.index, freq="M").astype(str)
    return s.sort_index()


def main(argv: list[str] | None = None) -> int:
    series: dict[str, pd.Series] = {}
    for name, (dataset, filters) in EUROSTAT_SERIES.items():
        try:
            series[name] = fetch_eurostat(dataset, filters)
            print(f"OK   {name:<20} Eurostat {dataset}: {len(series[name])} months")
        except Exception as exc:  # keep going; report at the end
            print(f"FAIL {name:<20} Eurostat {dataset}: {exc}", file=sys.stderr)
    for name, (flow, key) in ECB_SERIES.items():
        try:
            series[name] = fetch_ecb(flow, key)
            print(f"OK   {name:<20} ECB {flow}.{key}: {len(series[name])} months")
        except Exception as exc:
            print(f"FAIL {name:<20} ECB {flow}.{key}: {exc}", file=sys.stderr)

    if not series:
        print("No series could be downloaded.", file=sys.stderr)
        return 1
    full_index = pd.period_range(START, END, freq="M").astype(str)
    out = pd.DataFrame(series).reindex(full_index)
    out.index.name = "period"
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    out.to_csv(MACRO_CSV)
    print(f"Saved {MACRO_CSV} ({out.shape[0]} months x {out.shape[1]} series)")
    missing = out.isna().sum()
    if missing.any():
        print("Months missing per series:\n" + missing[missing > 0].to_string())
    return 0 if len(series) == len(EUROSTAT_SERIES) + len(ECB_SERIES) else 2


if __name__ == "__main__":
    raise SystemExit(main())
