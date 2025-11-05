# 01_panel_build_t_plus_1.py
# Build provider-day panel for t and t+1 with as-of features.

import os
import sys
import math
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# CONFIG / PATHS
# =============================================================================

# By default, the project root is inferred as the parent of this script's
# directory, assuming a layout like:
#   project_root/
#       Datasets/
#       Scripts2/
#           01_panel_build_t_plus_1.py
#       Outputs/
#
# You can override with environment variables:
#   PROJECT_ROOT, DATASETS_DIR, OUTPUTS_DIR.

try:
    import chardet
except ImportError:
    chardet = None

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", SCRIPT_PATH.parent.parent))

DATASETS_DIR = Path(os.environ.get("DATASETS_DIR", PROJECT_ROOT / "Datasets"))
OUTPUTS_ROOT = Path(os.environ.get("OUTPUTS_DIR", PROJECT_ROOT / "Outputs"))

DATA_SITREP = DATASETS_DIR / "Daily ADT-like flows_NHS England Acute Discharge Situation Report (SitRep)"
DATA_KH03   = DATASETS_DIR / "NHS England KH03 Bed Availability and Occupancy – Overnight"

OUT_DIR   = OUTPUTS_ROOT
OUT_DATA  = OUT_DIR / "data"
OUT_AUDIT = OUT_DIR / "audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_AUDIT.mkdir(parents=True, exist_ok=True)

# Panel output
PANEL_T_CSV        = OUT_DATA / "panel_provider_day_t.csv"
PANEL_T_PARQUET    = OUT_DATA / "panel_provider_day_t.parquet"
SITREP_SUMMARY_CSV = OUT_AUDIT / "sitrep_panel_summary.csv"

# =============================================================================
# HELPERS
# =============================================================================

def detect_encoding(path: Path, n_bytes: int = 50000) -> str:
    """Detect encoding of a CSV file, defaulting to 'utf-8'."""
    if chardet is None:
        return "utf-8"
    with open(path, "rb") as f:
        raw = f.read(n_bytes)
    result = chardet.detect(raw)
    return result.get("encoding") or "utf-8"


def read_csv_safely(path: Path, **kwargs) -> pd.DataFrame:
    enc = detect_encoding(path)
    try:
        return pd.read_csv(path, encoding=enc, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", **kwargs)


def parse_date_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        raise KeyError(f"Expected date column '{col}' not found.")
    df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def standardise_provider_code(df: pd.DataFrame, col_candidates: List[str]) -> pd.DataFrame:
    for c in col_candidates:
        if c in df.columns:
            df = df.rename(columns={c: "provider_id"})
            return df
    like = [c for c in df.columns if "code" in c.lower() or "provider" in c.lower()]
    if like:
        df = df.rename(columns={like[0]: "provider_id"})
        return df
    raise KeyError("Could not infer provider code column.")


def nearest_asof_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on_left: str,
    on_right: str,
    by: str,
    direction: str = "backward",
    tolerance_days: int = 400,
) -> pd.DataFrame:
    """Nearest as-of join on date with tolerance (in days) within provider groups."""
    tol = pd.Timedelta(days=tolerance_days)

    left_sorted = left.sort_values([by, on_left])
    right_sorted = right.sort_values([by, on_right])

    out = pd.merge_asof(
        left_sorted,
        right_sorted,
        left_on=on_left,
        right_on=on_right,
        by=by,
        direction=direction,
        tolerance=tol,
    )
    return out

# =============================================================================
# LOAD & CLEAN: SITREP (throughput / occupancy flow)
# =============================================================================

def load_sitrep_flows() -> pd.DataFrame:
    """Load NHS England daily discharge (SitRep-like) flows."""
    candidates = list(DATA_SITREP.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV files found in {DATA_SITREP}")
    f = candidates[0]
    print(f"[INFO] Loading SitRep flows from: {f}")

    df = read_csv_safely(f)
    df.columns = [c.strip() for c in df.columns]

    # Provider code
    df = standardise_provider_code(df, ["Provider code", "ProviderCode", "organisation_code", "org_code"])

    # Date
    df = parse_date_column(df, "Date")

    def find_col(patterns: List[str]) -> str:
        for c in df.columns:
            clen = c.lower()
            if any(p in clen for p in patterns):
                return c
        return ""

    discharge_col = find_col(["discharge", "disch"])
    nmlc_col      = find_col(["no longer meet", "criteria to reside", "nlmc"])
    occupied_col  = find_col(["occupied bed", "occupied_beds", "occ_beds"])
    available_col = find_col(["available bed", "available_beds", "beds available"])

    rename_map = {}
    if discharge_col:
        rename_map[discharge_col] = "patients_discharged_t"
    if nmlc_col:
        rename_map[nmlc_col] = "no_longer_meet_criteria_t"
    if occupied_col:
        rename_map[occupied_col] = "occupied_beds_t"
    if available_col:
        rename_map[available_col] = "available_beds_t"

    df = df.rename(columns=rename_map)

    keep_cols = ["Date", "provider_id"]
    keep_cols += [c for c in ["patients_discharged_t", "no_longer_meet_criteria_t",
                              "occupied_beds_t", "available_beds_t"] if c in df.columns]

    df = df[keep_cols].copy()

    for c in ["patients_discharged_t", "no_longer_meet_criteria_t", "occupied_beds_t", "available_beds_t"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.rename(columns={"Date": "date"})
    return df

# =============================================================================
# LOAD & CLEAN: KH03 (denominators / occupancy context)
# =============================================================================

def load_kh03_panel() -> pd.DataFrame:
    """Load KH03 bed availability/occupancy (overnight) as provider-date."""
    candidates = list(DATA_KH03.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV files found in {DATA_KH03}")
    f = candidates[0]
    print(f"[INFO] Loading KH03 beds from: {f}")

    df = read_csv_safely(f)
    df.columns = [c.strip() for c in df.columns]
    df = standardise_provider_code(df, ["Provider code", "provider_code", "organisation_code", "org_code"])

    date_candidates = ["Date", "date", "Period", "period"]
    date_col = None
    for c in date_candidates:
        if c in df.columns:
            date_col = c
            break
    if date_col is None:
        raise KeyError("Could not find a date/period column in KH03 file.")

    df = parse_date_column(df, date_col)
    df = df.rename(columns={date_col: "date"})

    occupied_col = None
    available_col = None
    for c in df.columns:
        clen = c.lower()
        if occupied_col is None and ("occupied" in clen and "overnight" in clen or "occupied beds" in clen):
            occupied_col = c
        if available_col is None and ("available" in clen and "overnight" in clen or "available beds" in clen):
            available_col = c

    rename_map = {}
    if occupied_col:
        rename_map[occupied_col] = "occupied_beds_latest_t"
    if available_col:
        rename_map[available_col] = "available_beds_latest_t"

    df = df.rename(columns=rename_map)

    keep_cols = ["date", "provider_id"]
    keep_cols += [c for c in ["occupied_beds_latest_t", "available_beds_latest_t"] if c in df.columns]

    df = df[keep_cols].copy()

    for c in ["occupied_beds_latest_t", "available_beds_latest_t"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["weekday_t"] = df["date"].dt.weekday
    df["month_t"] = df["date"].dt.month
    df["is_weekend_t"] = df["weekday_t"].isin([5, 6]).astype(int)
    return df


def add_occupancy_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"occupied_beds_t", "available_beds_t"}.issubset(df.columns):
        df["occupancy_rate_t"] = df["occupied_beds_t"] / df["available_beds_t"].replace(0, np.nan)
    elif {"occupied_beds_latest_t", "available_beds_latest_t"}.issubset(df.columns):
        df["occupancy_rate_t"] = df["occupied_beds_latest_t"] / df["available_beds_latest_t"].replace(0, np.nan)
    else:
        df["occupancy_rate_t"] = np.nan

    df["has_available_beds_latest_t"] = (
        ~df.get("available_beds_latest_t", pd.Series(np.nan)).isna()
    ).astype(int)

    return df


def add_lagged_throughput(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["provider_id", "date"]).copy()
    group = df.groupby("provider_id")

    for col in ["patients_discharged_t", "no_longer_meet_criteria_t"]:
        if col in df.columns:
            df[f"{col}_lag1"] = group[col].shift(1)
            df[f"{col}_lag7"] = group[col].shift(7)
            df[f"{col}_ma7"] = group[col].rolling(7, on="date")[col].mean()
            df[f"{col}_ma14"] = group[col].rolling(14, on="date")[col].mean()

    return df


def drop_obvious_leaks(df: pd.DataFrame) -> pd.DataFrame:
    # Placeholder for leak-prone columns; all constructed features are as-of t.
    return df

# =============================================================================
# MAIN PIPELINE
# =============================================================================

def build_panel() -> pd.DataFrame:
    sitrep = load_sitrep_flows()
    kh03 = load_kh03_panel()

    print(f"[INFO] SitRep rows: {len(sitrep):,}, KH03 rows: {len(kh03):,}")

    panel = nearest_asof_join(
        left=sitrep,
        right=kh03,
        on_left="date",
        on_right="date",
        by="provider_id",
        direction="backward",
        tolerance_days=400,
    )

    panel = add_calendar_features(panel)
    panel = add_occupancy_features(panel)
    panel = add_lagged_throughput(panel)
    panel = drop_obvious_leaks(panel)

    panel = panel.sort_values(["provider_id", "date"]).reset_index(drop=True)
    return panel


def main():
    print("[INFO] Building provider-day panel (t)...")
    panel = build_panel()
    print(f"[INFO] Final panel rows: {len(panel):,}, columns: {len(panel.columns)}")

    panel.to_csv(PANEL_T_CSV, index=False)
    try:
        panel.to_parquet(PANEL_T_PARQUET, index=False)
    except Exception as e:
        print(f"[WARN] Could not write Parquet: {e}")

    summary = (
        panel.groupby("provider_id")["date"]
        .agg(["min", "max", "count"])
        .reset_index()
        .rename(columns={"min": "first_date", "max": "last_date", "count": "n_days"})
    )
    summary.to_csv(SITREP_SUMMARY_CSV, index=False)

    print(f"[INFO] Panel written to:\n  {PANEL_T_CSV}\n  {PANEL_T_PARQUET}")
    print(f"[INFO] Summary written to:\n  {SITREP_SUMMARY_CSV}")
    print("[INFO] Done 01_panel_build_t_plus_1.py")


if __name__ == "__main__":
    main()
