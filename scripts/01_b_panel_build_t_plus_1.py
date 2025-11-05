#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_b_panel_build_t_plus_1.py
--------------------------------
Builds a leak-controlled provider-day panel with features known at day t.
Outputs feed Stage-A (throughput component forecasts) and later SPI modelling.

Key changes vs. original:
- OS-agnostic (pathlib everywhere), no hardcoded drive letters.
- Configurable via CLI args, env vars, or a YAML/TOML config file.
- All I/O folders created if missing.
- Same logic & outputs preserved.

USAGE (examples)
---------------
# Minimal: point to your project root; subfolders follow defaults
python 01_b_panel_build_t_plus_1.py --base /path/to/project

# Explicit paths
python 01_b_panel_build_t_plus_1.py \
  --sitrep-dir "/datasets/sitrep" \
  --kh03-dir "/datasets/kh03" \
  --out-dir "/work/outputs"

# With a config file (YAML or TOML)
python 01_b_panel_build_t_plus_1.py --config config.yml

# Override run mode & sector filter
python 01_b_panel_build_t_plus_1.py --run-mode production --sector-keep "Acute" "General & Acute"
"""

from __future__ import annotations

import os
import sys
import re
import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import chardet

# ---------- Optional YAML/TOML support ----------
try:
    import yaml  # type: ignore
except Exception:
    yaml = None

try:
    import tomllib  # Python 3.11+
except Exception:
    tomllib = None


# ============ 0. Config Parsing ============

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build leak-controlled provider-day panel (t-features).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--config", type=str, default=None,
                   help="Path to a YAML/TOML config with defaults for args below.")
    p.add_argument("--base", type=str, default=os.getenv("PROJECT_BASE", ""),
                   help="Project base directory (used only to expand default subpaths if others not provided).")
    p.add_argument("--sitrep-dir", type=str, default=os.getenv("SITREP_DIR", ""),
                   help="Directory containing SitRep monthly CSVs.")
    p.add_argument("--kh03-dir", type=str, default=os.getenv("KH03_DIR", ""),
                   help="Directory containing KH03 Available/Occupied CSVs.")
    p.add_argument("--out-dir", type=str, default=os.getenv("OUT_DIR", ""),
                   help="Root output directory (panel + audit).")

    # Optional explicit file names (override auto-discovery)
    p.add_argument("--sitrep-files", type=str, nargs="*", default=None,
                   help="Explicit list of SitRep CSV paths (if omitted, glob *.csv in sitrep-dir).")
    p.add_argument("--kh03-avail", type=str, default=None,
                   help="KH03 Available CSV path (if omitted, attempt to infer by filename).")
    p.add_argument("--kh03-occ", type=str, default=None,
                   help="KH03 Occupied CSV path (if omitted, attempt to infer by filename).")

    # Behavioural toggles
    p.add_argument("--run-mode", choices=["production", "diagnostic"], default="production",
                   help="Production will cap KH03 recency & null stale values; diagnostic keeps all.")
    p.add_argument("--seed", type=int, default=42, help="Numpy RNG seed.")
    p.add_argument("--stale-snapshot-days", type=int, default=365,
                   help="Base staleness definition (days).")
    p.add_argument("--prod-cap-days", type=int, default=365,
                   help="Hard cap for production mode if soft-cap disabled.")
    p.add_argument("--use-soft-cap", action="store_true", default=True,
                   help="Use soft recency cap (e.g., 400 days) to lift KH03 coverage.")
    p.add_argument("--soft-cap-days", type=int, default=400,
                   help="Soft recency cap days if --use-soft-cap set.")
    p.add_argument("--min-beds-per-bed", type=int, default=5,
                   help="Minimum beds for per-bed normalization.")
    p.add_argument("--sector-keep", type=str, nargs="*", default=["Acute", "General & Acute"],
                   help="Keep only these KH03 sectors (omit arg entirely to keep all).")
    p.add_argument("--negatives", choices=["clip", "nan", "raise"], default="clip",
                   help="How to handle negative SitRep counts.")
    p.add_argument("--provider-code-regex", type=str, default=r"^R[A-Z0-9]{2}$",
                   help="Regex for acute provider codes.")
    return p.parse_args()


def load_config_file(path: Optional[str]) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    if p.suffix.lower() in (".yml", ".yaml"):
        if yaml is None:
            raise RuntimeError("PyYAML not available; install pyyaml or provide TOML.")
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    if p.suffix.lower() == ".toml":
        if tomllib is None:
            raise RuntimeError("TOML not supported on this Python; use 3.11+ or provide YAML.")
        with p.open("rb") as f:
            return tomllib.load(f) or {}
    raise ValueError("Unsupported config extension (use .yml/.yaml or .toml).")


def coalesce_paths(ns: argparse.Namespace, cfg: dict) -> tuple[Path, Path, Path, Path]:
    # 1) Pull from config (if present), then env/CLI (already in ns), then defaults
    base = Path(cfg.get("base", ns.base or ".")).expanduser().resolve()

    sitrep_dir = Path(cfg.get("sitrep_dir", ns.sitrep_dir or (base / "Datasets" / "SitRep"))).expanduser().resolve()
    kh03_dir   = Path(cfg.get("kh03_dir",   ns.kh03_dir   or (base / "Datasets" / "KH03"))).expanduser().resolve()
    out_dir    = Path(cfg.get("out_dir",    ns.out_dir    or (base / "Outputs"))).expanduser().resolve()

    out_data  = out_dir / "data"
    out_audit = out_dir / "audit"
    out_data.mkdir(parents=True, exist_ok=True)
    out_audit.mkdir(parents=True, exist_ok=True)
    return base, sitrep_dir, kh03_dir, out_dir


def resolve_files(sitrep_dir: Path,
                  kh03_dir: Path,
                  explicit_sitrep: Optional[List[str]],
                  kh03_avail: Optional[str],
                  kh03_occ: Optional[str]) -> tuple[List[Path], Path, Path]:
    # SitRep files
    if explicit_sitrep:
        sitrep_files = [Path(x).expanduser().resolve() for x in explicit_sitrep]
    else:
        sitrep_files = sorted(sitrep_dir.glob("*.csv"))
    if not sitrep_files:
        raise FileNotFoundError(f"No SitRep CSVs found in {sitrep_dir}")

    # KH03 files
    if kh03_avail:
        kh03_avail_p = Path(kh03_avail).expanduser().resolve()
    else:
        # heuristic: “avail” in name
        cand = [p for p in kh03_dir.glob("*.csv") if "avail" in p.name.lower()]
        if not cand:
            raise FileNotFoundError("KH03 available-beds CSV not provided and not found in folder.")
        kh03_avail_p = sorted(cand)[0]

    if kh03_occ:
        kh03_occ_p = Path(kh03_occ).expanduser().resolve()
    else:
        cand = [p for p in kh03_dir.glob("*.csv") if "occup" in p.name.lower()]
        if not cand:
            raise FileNotFoundError("KH03 occupied-beds CSV not provided and not found in folder.")
        kh03_occ_p = sorted(cand)[0]

    return sitrep_files, kh03_avail_p, kh03_occ_p


# ============ 1. Utilities ============

def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + bar + "\n" + title + "\n" + bar)


def safe_read_csv(path: Path) -> pd.DataFrame:
    """Robust CSV reader with encoding detection and helpful logs."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, dtype=str)
    except UnicodeDecodeError:
        with open(path, "rb") as f:
            raw = f.read(1_000_000)
            guess = chardet.detect(raw)
        enc = (guess.get("encoding") or "windows-1252")
        print(f"UTF-8 failed for {path.name}; detected {enc} (conf={guess.get('confidence', 0):.2f})")
        for try_enc in [enc, "windows-1252", "latin1"]:
            try:
                df = pd.read_csv(path, encoding=try_enc, low_memory=False, dtype=str)
                print(f"Loaded {path.name} using {try_enc}")
                return df
            except UnicodeDecodeError:
                print(f"   {path.name} failed with {try_enc}, trying next...")
        raise UnicodeDecodeError(f"Unable to decode {path} with common encodings.")


def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
          .str.strip()
          .str.replace("\u00a0", " ", regex=False)
          .str.replace("&amp;", "&", regex=False)
          .str.replace("  ", " ")
          .str.replace(" ", "_")
          .str.replace("-", "_")
          .str.lower()
    )
    return df


def normalize_org_code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def filter_providers(df: pd.DataFrame, col: str, regex: str) -> pd.DataFrame:
    df = df.copy()
    df[col] = normalize_org_code(df[col])
    return df[df[col].str.match(regex, na=False)]


def sort_for_asof(df: pd.DataFrame, by_col: str, on_col: str) -> pd.DataFrame:
    out = df.dropna(subset=[by_col, on_col]).copy()
    out = out.sort_values([by_col, on_col], kind="mergesort").reset_index(drop=True)
    return out


def dedupe_group_max(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    agg_dict = {c: "max" for c in num_cols if c not in keys}
    for c in df.columns:
        if c not in keys and c not in agg_dict:
            agg_dict[c] = "first"
    return df.groupby(keys, as_index=False).agg(agg_dict)


def merge_asof_by_group(left: pd.DataFrame,
                        right: pd.DataFrame,
                        by: str,
                        left_on: str,
                        right_on: str,
                        direction: str = "backward",
                        allow_exact_matches: bool = True) -> pd.DataFrame:
    """Per-provider asof join to avoid global sort-key issues."""
    parts = []
    right_groups = {k: v.dropna(subset=[right_on]).sort_values(right_on, kind="mergesort")
                    for k, v in right.groupby(by, sort=False)}
    for k, lg in left.groupby(by, sort=False):
        lg = lg.dropna(subset=[left_on]).sort_values(left_on, kind="mergesort")
        rg = right_groups.get(k, right.iloc[0:0]).drop(columns=[by], errors="ignore")
        merged = pd.merge_asof(
            left=lg, right=rg,
            left_on=left_on, right_on=right_on,
            direction=direction, allow_exact_matches=allow_exact_matches
        )
        if by not in merged.columns:
            merged[by] = k
        parts.append(merged)
    return pd.concat(parts, ignore_index=True) if parts else left.copy()


def _match_cols(cols: List[str], pattern: str) -> List[str]:
    rx = re.compile(pattern)
    return [c for c in cols if rx.search(c)]


def standardise_sitrep_metrics(wide: pd.DataFrame) -> pd.DataFrame:
    """
    Map schema-drifted SitRep metric columns to three canonical names:
      - patients_discharged_t
      - no_longer_meet_criteria_t
      - remaining_no_longer_meet_criteria_t
    """
    df = wide.copy()
    cols = df.columns.tolist()

    cand_discharged = _match_cols(cols, r"^number_of_patients_discharged.*|patients_discharged.*")
    cand_nlmtcr = _match_cols(
        cols,
        r"number_of_patients_(who_)?no_longer_meet(_the)?_criteria_to_reside$|"
        r"^no_longer_meet(_the)?_criteria_to_reside$|"
        r"^patients_who_no_longer_meet.*criteria.*reside$"
    )
    cand_remaining = [c for c in cols
                      if ("remaining" in c) and ("no_longer_meet" in c) and ("criteria" in c)]

    def coalesce(new_name: str, candidates: List[str]):
        if candidates:
            df[new_name] = df[candidates].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
            for c in candidates:
                if c != new_name and c in df.columns:
                    df.drop(columns=c, inplace=True, errors="ignore")
        else:
            df[new_name] = np.nan

    coalesce("patients_discharged_t", cand_discharged)
    coalesce("no_longer_meet_criteria_t", cand_nlmtcr)
    coalesce("remaining_no_longer_meet_criteria_t", cand_remaining)

    return df


# ============ 2. Main ============

def main():
    args = parse_args()
    cfg = load_config_file(args.config)

    # Allow config to set/override non-path knobs too
    RUN_MODE = (cfg.get("run_mode", args.run_mode) or "production").lower()
    SEED = int(cfg.get("seed", args.seed))
    np.random.seed(SEED)

    STALE_SNAPSHOT_DAYS = int(cfg.get("stale_snapshot_days", args.stale_snapshot_days))
    PRODUCTION_CAP_DAYS = int(cfg.get("prod_cap_days", args.prod_cap_days))
    USE_SOFT_RECENCY_CAP = bool(cfg.get("use_soft_cap", args.use_soft_cap))
    RECENCY_SOFT_CAP_DAYS = int(cfg.get("soft_cap_days", args.soft_cap_days))
    MIN_BEDS_FOR_PER_BED = int(cfg.get("min_beds_per_bed", args.min_beds_per_bed))
    SECTOR_KEEP = cfg.get("sector_keep", args.sector_keep)
    NEGATIVE_HANDLING = cfg.get("negatives", args.negatives)
    PROVIDER_CODE_REGEX = cfg.get("provider_code_regex", args.provider_code_regex)

    base, sitrep_dir, kh03_dir, out_root = coalesce_paths(args, cfg)

    # Output subfolders
    OUT_DATA  = Path(cfg.get("out_data_dir", out_root / "data"))
    OUT_AUDIT = Path(cfg.get("out_audit_dir", out_root / "audit"))
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)

    # Resolve file paths
    sitrep_files, KH03_AVAIL, KH03_OCC = resolve_files(
        sitrep_dir,
        kh03_dir,
        args.sitrep_files,
        args.kh03_avail,
        args.kh03_occ
    )

    # Outputs
    PANEL_T_CSV          = OUT_DATA / "panel_t_features.csv"
    PANEL_T_PARQUET      = OUT_DATA / "panel_t_features.parquet"
    SITREP_SUMMARY_CSV   = OUT_AUDIT / "sitrep_metric_summary.csv"
    MISSINGNESS_CSV      = OUT_AUDIT / "panel_t_missingness.csv"
    DESCRIBE_CSV         = OUT_AUDIT / "panel_t_describe.csv"
    DIC_CSV              = OUT_AUDIT / "panel_t_dictionary.csv"
    DENOM_QA_CSV         = OUT_AUDIT / "per_bed_denominator_qa.csv"
    SECTOR_QA_CSV        = OUT_AUDIT / "kh03_sector_breakdown.csv"

    # ===== 3. Load & Harmonize SitRep =====
    print_section("Load & Harmonize SitRep")
    sitrep_wide_parts = []
    metric_summary = []

    CORE_RENAMES = {
        "org_code": "organisation_code",
        "period": "date",
        "metric": "metric_name",
        "value": "metric_value",
    }

    for f in sitrep_files:
        df = safe_read_csv(f)
        df = clean_cols(df).rename(columns=CORE_RENAMES)
        keep = ["date", "organisation_code", "metric_name", "metric_value"]
        df = df[[c for c in keep if c in df.columns]].copy()

        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True).dt.normalize()
        df["organisation_code"] = normalize_org_code(df["organisation_code"])
        df["metric_value"] = pd.to_numeric(df["metric_value"], errors="coerce")

        ms = df.groupby("metric_name")["metric_value"].count().reset_index(name="count")
        ms["source_file"] = f.name
        metric_summary.append(ms)

        wide = (
            df.pivot_table(
                index=["organisation_code", "date"],
                columns="metric_name",
                values="metric_value",
                aggfunc="sum",
            )
            .reset_index()
        )
        wide = clean_cols(wide)
        wide = standardise_sitrep_metrics(wide)
        sitrep_wide_parts.append(wide)

    sitrep = pd.concat(sitrep_wide_parts, ignore_index=True)
    sitrep = dedupe_group_max(sitrep, keys=["organisation_code", "date"])
    metric_summary_df = pd.concat(metric_summary, ignore_index=True)
    metric_summary_df.to_csv(SITREP_SUMMARY_CSV, index=False)
    print("SitRep metric summary ->", SITREP_SUMMARY_CSV)

    sitrep = filter_providers(sitrep, "organisation_code", PROVIDER_CODE_REGEX)

    required_cols = [
        "patients_discharged_t",
        "no_longer_meet_criteria_t",
        "remaining_no_longer_meet_criteria_t",
    ]
    for c in required_cols:
        if c not in sitrep.columns:
            sitrep[c] = np.nan

    neg_counts = {}
    for c in required_cols:
        s = pd.to_numeric(sitrep[c], errors="coerce")
        neg_mask = s < 0
        neg_counts[c] = int(neg_mask.sum())
        if neg_counts[c] > 0:
            if NEGATIVE_HANDLING == "clip":
                sitrep.loc[neg_mask, c] = 0
            elif NEGATIVE_HANDLING == "nan":
                sitrep.loc[neg_mask, c] = np.nan
            elif NEGATIVE_HANDLING == "raise":
                raise AssertionError(f"Found {neg_counts[c]} negative values in {c}.")
            else:
                sitrep.loc[neg_mask, c] = 0
    if any(v > 0 for v in neg_counts.values()):
        print("Negative SitRep counts handled:", ", ".join([f"{k}: {v}" for k, v in neg_counts.items()]))

    sitrep = sort_for_asof(sitrep, by_col="organisation_code", on_col="date")

    # ===== 4. Load & prepare KH03 =====
    print_section("Load & Prepare KH03")
    avail = clean_cols(safe_read_csv(KH03_AVAIL))
    occ   = clean_cols(safe_read_csv(KH03_OCC))

    for df in (avail, occ):
        if "organisation_code" in df.columns:
            df["organisation_code"] = normalize_org_code(df["organisation_code"])
        if "effective_snapshot_date" in df.columns:
            df["effective_snapshot_date"] = pd.to_datetime(
                df["effective_snapshot_date"], errors="coerce", dayfirst=True
            ).dt.normalize()
        if "number_of_beds" in df.columns:
            df["number_of_beds"] = pd.to_numeric(df["number_of_beds"], errors="coerce")

    beds = pd.merge(
        avail.rename(columns={"number_of_beds": "available_beds"}),
        occ.rename(columns={"number_of_beds": "occupied_beds"}),
        on=["organisation_code", "sector", "effective_snapshot_date"],
        how="outer",
    )

    beds = dedupe_group_max(beds, keys=["organisation_code", "sector", "effective_snapshot_date"])
    beds = beds.dropna(subset=["organisation_code", "effective_snapshot_date"])

    # Optional sector filtering
    if SECTOR_KEEP is not None and len(SECTOR_KEEP) > 0:
        if "sector" in beds.columns:
            before = len(beds)
            beds = beds[beds["sector"].isin(SECTOR_KEEP)].copy()
            after = len(beds)
            print(f"Sector filtering enabled. Kept sectors={SECTOR_KEEP}. Rows: {before} -> {after}")
        else:
            print("Sector filtering requested, but 'sector' column not present in KH03; skipping sector filter.")

    # Provider overlap (optional info)
    beds_provs = set(beds["organisation_code"].astype(str).unique())
    sitrep_provs = set(sitrep["organisation_code"].astype(str).unique())
    overlap = beds_provs & sitrep_provs
    print("KH03 providers:", len(beds_provs),
          "| SitRep providers:", len(sitrep_provs),
          "| Overlap:", len(overlap))
    if not beds.empty and beds["effective_snapshot_date"].notna().any():
        print("KH03 snapshot date range:",
              beds["effective_snapshot_date"].min().date(), "->",
              beds["effective_snapshot_date"].max().date())

    # ===== 5. ASOF attach KH03 to SitRep =====
    print_section("Join SitRep + KH03 (as-of)")
    panel = merge_asof_by_group(
        left=sitrep,
        right=beds,
        by="organisation_code",
        left_on="date",
        right_on="effective_snapshot_date",
        direction="backward",
        allow_exact_matches=True,
    )

    # Snapshot recency and staleness flag
    panel["snapshot_age_days_t"] = (panel["date"] - panel["effective_snapshot_date"]).dt.days
    panel["is_snapshot_stale_t"] = (panel["snapshot_age_days_t"] > STALE_SNAPSHOT_DAYS).astype("Int8")

    # Apply production capping if required
    if RUN_MODE == "production":
        effective_cap_days = int(RECENCY_SOFT_CAP_DAYS if USE_SOFT_RECENCY_CAP else PRODUCTION_CAP_DAYS)
        print(f"Production mode: recency cap at {effective_cap_days} days "
              f"({'SOFT' if USE_SOFT_RECENCY_CAP else 'HARD'})")
        stale_cap_mask = panel["snapshot_age_days_t"].notna() & (panel["snapshot_age_days_t"] > effective_cap_days)
        for c in ["available_beds", "occupied_beds", "occupancy_rate_t"]:
            if c in panel.columns:
                panel.loc[stale_cap_mask, c] = np.nan
    else:
        print("Diagnostic mode: KH03 snapshot-age capping disabled (no nulling).")

    # KH03 numeric fields
    panel["available_beds"] = pd.to_numeric(panel.get("available_beds"), errors="coerce")
    panel["occupied_beds"]  = pd.to_numeric(panel.get("occupied_beds"), errors="coerce")

    # Compute occupancy_rate_t from attached KH03 (pre-recon)
    panel["occupancy_rate_t"] = np.where(
        (panel["available_beds"] > 0) & panel["available_beds"].notna(),
        (panel["occupied_beds"] / panel["available_beds"]).clip(lower=0, upper=1.5),
        np.nan,
    )

    # Exclude stale occupancy automatically (set to NaN when stale) in production (>365d)
    if RUN_MODE == "production" and "occupancy_rate_t" in panel.columns:
        occ_stale_mask = panel["is_snapshot_stale_t"] == 1
        panel.loc[occ_stale_mask, "occupancy_rate_t"] = np.nan

    # Compute "recent" available_beds_latest_t for normalization
    recent_cut = int(RECENCY_SOFT_CAP_DAYS if (RUN_MODE == "production" and USE_SOFT_RECENCY_CAP) else
                     (PRODUCTION_CAP_DAYS if RUN_MODE == "production" else STALE_SNAPSHOT_DAYS))
    recent_mask = panel["snapshot_age_days_t"].notna() & (panel["snapshot_age_days_t"] <= recent_cut)
    panel["available_beds_latest_t"] = np.where(recent_mask, panel["available_beds"], np.nan)

    # ===== 6. Improved denominators (2–4) =====
    panel = panel.sort_values(["organisation_code", "date"], kind="mergesort").reset_index(drop=True)

    # (2) Contradiction fix: denom==0 but occupied>0 -> set denom to NaN
    contradict_mask = (panel["available_beds_latest_t"] == 0) & (panel["occupied_beds"].fillna(0) > 0)
    if contradict_mask.any():
        panel.loc[contradict_mask, "available_beds_latest_t"] = np.nan

    # (3) Non-zero recent fallback within the recency window (last non-zero) — DO NOT CROSS CAP
    cap_beds = panel["available_beds"].where(recent_mask)
    cap_beds_nz = cap_beds.where(cap_beds != 0, np.nan)
    recent_nonzero_beds_t = (
        cap_beds_nz.groupby(panel["organisation_code"], group_keys=False).ffill()
    ).where(recent_mask)
    panel["available_beds_latest_t"] = np.where(
        recent_nonzero_beds_t.notna(),
        recent_nonzero_beds_t,
        panel["available_beds_latest_t"]
    )

    # (4) Provider median fallback (within cap), only when occupied>0 and still no denom
    median_within_cap = (
        panel.loc[recent_mask & panel["available_beds"].notna() & (panel["available_beds"] > 0)]
             .groupby("organisation_code")["available_beds"].median()
    )
    needs_fallback = panel["available_beds_latest_t"].isna() & (panel["occupied_beds"].fillna(0) > 0)
    panel.loc[needs_fallback, "available_beds_latest_t"] = panel.loc[needs_fallback, "organisation_code"].map(median_within_cap)

    # Final unconditional fallback cascade to guarantee non-NaN
    prov_med_all = panel.groupby("organisation_code", observed=True)["available_beds"].median()
    sec_med_all  = panel.groupby("sector", observed=True)["available_beds"].median()
    global_med   = float(np.nanmedian(panel["available_beds"].values))
    if not np.isfinite(global_med):
        global_med = 1.0

    still_nan = panel["available_beds_latest_t"].isna()
    panel.loc[still_nan, "available_beds_latest_t"] = panel.loc[still_nan, "organisation_code"].map(prov_med_all)
    still_nan = panel["available_beds_latest_t"].isna()
    panel.loc[still_nan, "available_beds_latest_t"] = panel.loc[still_nan, "sector"].map(sec_med_all)
    still_nan = panel["available_beds_latest_t"].isna()
    panel.loc[still_nan, "available_beds_latest_t"] = global_med

    # ===== 6b. Reconstitute occupancy where recoverable =====
    # back-fill occupied if occupancy_rate & denom exist
    mask_backfill_occ = panel["occupied_beds"].isna() & panel["occupancy_rate_t"].notna() & panel["available_beds_latest_t"].notna()
    panel.loc[mask_backfill_occ, "occupied_beds"] = (
        panel.loc[mask_backfill_occ, "occupancy_rate_t"] * panel.loc[mask_backfill_occ, "available_beds_latest_t"]
    )

    # reconstruct occupancy_rate_t when missing but components present
    panel["occupancy_rate_t_recon"] = np.where(
        panel["occupancy_rate_t"].isna() &
        panel["available_beds_latest_t"].notna() & (panel["available_beds_latest_t"] > 0) &
        panel["occupied_beds"].notna(),
        (panel["occupied_beds"] / panel["available_beds_latest_t"]).clip(lower=0, upper=1.5),
        np.nan
    )

    fill_mask = panel["occupancy_rate_t"].isna() & panel["occupancy_rate_t_recon"].notna()
    panel.loc[fill_mask, "occupancy_rate_t"] = panel.loc[fill_mask, "occupancy_rate_t_recon"]

    occ_recon_med = panel.groupby("organisation_code", observed=True)["occupancy_rate_t_recon"].median()
    still_occ_nan = panel["occupancy_rate_t"].isna()
    panel.loc[still_occ_nan, "occupancy_rate_t"] = panel.loc[still_occ_nan, "organisation_code"].map(occ_recon_med)

    panel["occupancy_rate_t"] = panel["occupancy_rate_t"].clip(lower=0, upper=1.5)

    # ===== 7. Per-bed features with denominator controls =====
    def safe_divide(n, d, min_den=0):
        return np.where((d >= min_den) & np.isfinite(d), n / d, np.nan)

    panel["patients_discharged_t_per_bed"] = safe_divide(
        panel["patients_discharged_t"], panel["available_beds_latest_t"], MIN_BEDS_FOR_PER_BED
    )
    panel["no_longer_meet_criteria_t_per_bed"] = safe_divide(
        panel["no_longer_meet_criteria_t"], panel["available_beds_latest_t"], MIN_BEDS_FOR_PER_BED
    )
    panel["remaining_no_longer_meet_criteria_t_per_bed"] = safe_divide(
        panel["remaining_no_longer_meet_criteria_t"], panel["available_beds_latest_t"], MIN_BEDS_FOR_PER_BED
    )

    # Availability flags
    panel["has_available_beds_latest_t"] = panel["available_beds_latest_t"].notna().astype("Int8")
    for per_bed_col in [
        "patients_discharged_t_per_bed",
        "no_longer_meet_criteria_t_per_bed",
        "remaining_no_longer_meet_criteria_t_per_bed",
    ]:
        panel[f"has_{per_bed_col}"] = panel[per_bed_col].notna().astype("Int8")

    # ===== 8. Calendar features (t only) =====
    print_section("Calendar Features")
    panel["weekday_t"] = panel["date"].dt.dayofweek
    panel["month_t"]   = panel["date"].dt.month

    # Make bank holidays configurable if desired; here we keep 2025 England & Wales defaults
    uk_bh_2025 = pd.to_datetime([
        "2025-01-01", "2025-04-18", "2025-04-21",
        "2025-05-05", "2025-05-26", "2025-08-25",
        "2025-12-25", "2025-12-26",
    ])
    panel["is_holiday_t"]  = panel["date"].isin(uk_bh_2025).astype(int)
    panel["pre_holiday_t"] = panel["date"].isin(uk_bh_2025 - pd.Timedelta(days=1)).astype(int)

    # ===== 9. Trailing lags and rolling means (t) =====
    print_section("Trailing Features (lags & rollings)")
    panel = sort_for_asof(panel, by_col="organisation_code", on_col="date")

    def add_trailing_features(df, by="organisation_code"):
        df = df.copy()
        grp = df.groupby(by, group_keys=False)

        for col in [
            "patients_discharged_t",
            "no_longer_meet_criteria_t",
            "remaining_no_longer_meet_criteria_t",
        ]:
            if col in df.columns:
                df[f"{col}_lag1"]  = grp[col].shift(1)
                df[f"{col}_lag7"]  = grp[col].shift(7)
                df[f"{col}_ma7"]   = grp[col].transform(lambda s: s.rolling(7,  min_periods=1).mean())
                df[f"{col}_ma14"]  = grp[col].transform(lambda s: s.rolling(14, min_periods=1).mean())

        if "occupancy_rate_t" in df.columns:
            df["occupancy_rate_t_ma7"]  = grp["occupancy_rate_t"].transform(lambda s: s.rolling(7,  min_periods=1).mean())
            df["occupancy_rate_t_ma14"] = grp["occupancy_rate_t"].transform(lambda s: s.rolling(14, min_periods=1).mean())

        return df

    panel = add_trailing_features(panel)

    # ===== 10. QA Checks & Diagnostics =====
    print_section("QA Checks & Diagnostics")
    panel = panel.dropna(subset=["organisation_code", "date"])
    panel["organisation_code"] = panel["organisation_code"].astype("category")

    if RUN_MODE == "production":
        eff_cap = int(RECENCY_SOFT_CAP_DAYS if USE_SOFT_RECENCY_CAP else PRODUCTION_CAP_DAYS)
        print(f"Mode: PRODUCTION | Base stale flag: {STALE_SNAPSHOT_DAYS}d | Effective recency cap: {eff_cap}d")
    else:
        print(f"Mode: DIAGNOSTIC | Base stale flag: {STALE_SNAPSHOT_DAYS}d | No recency cap/nulling")

    attached_mask = panel["available_beds"].notna()
    attach_rate = float(attached_mask.mean())
    print("KH03 attached on {:.1%} of rows".format(attach_rate))

    if "snapshot_age_days_t" in panel.columns:
        try:
            print("snapshot_age_days_t summary:\n", panel["snapshot_age_days_t"].describe().to_string())
        except Exception:
            pass

    if attach_rate < 0.10:
        print("WARNING: Low KH03 attachment rate. Check KH03 recency and provider code overlap.")

    # Staleness histogram
    snap_hist = (
        panel.loc[panel["snapshot_age_days_t"].notna(), "snapshot_age_days_t"]
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("snapshot_age_days")
        .reset_index(name="count")
    )
    snap_hist.to_csv(OUT_AUDIT / "kh03_snapshot_age_hist.csv", index=False)

    prov_ranges = (
        panel.groupby("organisation_code", observed=True)
             .agg(first_date=("date", "min"),
                  last_date=("date", "max"),
                  min_age=("snapshot_age_days_t", "min"),
                  p50_age=("snapshot_age_days_t", "median"),
                  max_age=("snapshot_age_days_t", "max"),
                  attach_rate=("available_beds", lambda s: float(s.notna().mean())))
             .reset_index()
    )
    prov_ranges.to_csv(OUT_AUDIT / "kh03_provider_snapshot_ranges.csv", index=False)

    # Core metric coverage
    for c in ["patients_discharged_t","no_longer_meet_criteria_t","remaining_no_longer_meet_criteria_t"]:
        cov = float(panel[c].notna().mean())
        print("Coverage {}: {:.1%} non-null".format(c, cov))

    # Occupancy plausibility
    if "occupancy_rate_t" in panel.columns:
        OCC_WARN_CUTOFF = 1.10
        OCC_WARN_FRAC = 0.02
        occ = panel["occupancy_rate_t"].dropna()
        high_occ_frac = float((occ > OCC_WARN_CUTOFF).mean()) if len(occ) else 0.0
        print("occupancy_rate_t > {:.2f}: {:.1%} of non-null rows".format(OCC_WARN_CUTOFF, high_occ_frac))
        if high_occ_frac > OCC_WARN_FRAC:
            print("WARNING: unusually high occupancy frequency. Inspect KH03 values and capacity definitions.")

    # Continuity / gaps
    date_span = (panel["date"].max() - panel["date"].min()).days + 1
    per_provider_days = panel.groupby("organisation_code", observed=True)["date"].nunique()
    coverage_ratio = per_provider_days.median() / date_span if date_span > 0 else np.nan
    print("Median provider-day coverage ratio (unique days / span): {:.2f}".format(coverage_ratio))

    # Holidays coverage
    in_span_holidays = [d for d in uk_bh_2025 if (panel["date"].min() <= d <= panel["date"].max())]
    obs_h_rows = int(panel["is_holiday_t"].sum())
    prov_days_on_holidays = (
        panel[panel["date"].isin(in_span_holidays)]
        .groupby("organisation_code", observed=True)["date"].nunique()
        .sum()
    )
    print("Holidays in span: {} | observed provider-holiday rows = {} | providers reporting on holiday-days = {}".format(
        len(in_span_holidays), obs_h_rows, int(prov_days_on_holidays)
    ))

    # Denominator QA (after final cascade)
    print("\nDenominator QA for per-bed features (after capping, fallbacks, and min-bed threshold):")
    den_mask = panel["available_beds_latest_t"].notna()
    den_nonnull = int(den_mask.sum())
    den_zero = int((panel.loc[den_mask, "available_beds_latest_t"] == 0).sum())
    den_ge_min = int((panel.loc[den_mask, "available_beds_latest_t"] >= MIN_BEDS_FOR_PER_BED).sum())
    total_rows = len(panel)
    print(f"  Rows with available_beds_latest_t non-null: {den_nonnull:,} ({den_nonnull/total_rows:.1%})")
    print(f"  Of those, exactly zero beds: {den_zero:,} ({den_zero/max(den_nonnull,1):.1%})")
    print(f"  Rows meeting MIN_BEDS_FOR_PER_BED >= {MIN_BEDS_FOR_PER_BED}: {den_ge_min:,} ({den_ge_min/total_rows:.1%})")

    # Sector breakdown for zeros / availability (if sector present)
    if "sector" in panel.columns:
        sector_q = (
            panel.assign(
                has_beds_latest=panel["available_beds_latest_t"].notna(),
                zero_beds_latest=(panel["available_beds_latest_t"].fillna(0) == 0),
                meets_min=(panel["available_beds_latest_t"].fillna(-1) >= MIN_BEDS_FOR_PER_BED),
            )
            .groupby("sector", dropna=False, observed=True)
            .agg(
                rows=("sector", "size"),
                has_beds_latest=("has_beds_latest", "mean"),
                zero_beds_share=("zero_beds_latest", "mean"),
                meets_min_share=("meets_min", "mean"),
            )
            .reset_index()
            .sort_values("rows", ascending=False)
        )
        sector_q.to_csv(SECTOR_QA_CSV, index=False)
        print(f"Sector denominator QA -> {SECTOR_QA_CSV}")

    # Save per-row denominator info for auditing
    panel[["organisation_code", "date", "sector", "available_beds", "available_beds_latest_t"]].to_csv(DENOM_QA_CSV, index=False)
    print(f"Per-row denominator snapshot -> {DENOM_QA_CSV}")

    # Per-bed availability
    per_bed_cols = [
        "patients_discharged_t_per_bed",
        "no_longer_meet_criteria_t_per_bed",
        "remaining_no_longer_meet_criteria_t_per_bed",
    ]
    print("\nPer-bed feature availability:")
    for col in per_bed_cols:
        pct_non_null = float(panel[col].notna().mean()) if col in panel.columns else 0.0
        print(f"  {col}: {pct_non_null:.1%} non-null")

    # Flags
    flag_cols = [
        "has_available_beds_latest_t",
        "has_patients_discharged_t_per_bed",
        "has_no_longer_meet_criteria_t_per_bed",
        "has_remaining_no_longer_meet_criteria_t_per_bed",
    ]
    print("Flags (share = 1):")
    for col in flag_cols:
        if col in panel.columns:
            share_one = float((panel[col] == 1).mean())
            print(f"  {col}: {share_one:.1%}")

    # ===== 11. Final Export =====
    print_section("Final Export")
    keep_cols = [
        "organisation_code", "date",
        # SitRep core metrics at t
        "patients_discharged_t", "no_longer_meet_criteria_t", "remaining_no_longer_meet_criteria_t",
        # Lags / rollings
        "patients_discharged_t_lag1", "patients_discharged_t_lag7",
        "patients_discharged_t_ma7", "patients_discharged_t_ma14",
        "no_longer_meet_criteria_t_lag1", "no_longer_meet_criteria_t_lag7",
        "no_longer_meet_criteria_t_ma7", "no_longer_meet_criteria_t_ma14",
        "remaining_no_longer_meet_criteria_t_lag1", "remaining_no_longer_meet_criteria_t_lag7",
        "remaining_no_longer_meet_criteria_t_ma7", "remaining_no_longer_meet_criteria_t_ma14",
        # Capacity context (KH03)
        "effective_snapshot_date", "snapshot_age_days_t", "is_snapshot_stale_t",
        "available_beds", "available_beds_latest_t",
        "occupied_beds", "occupancy_rate_t", "occupancy_rate_t_recon", "occupancy_rate_t_ma7", "occupancy_rate_t_ma14",
        # Per-bed normalized flows
        "patients_discharged_t_per_bed",
        "no_longer_meet_criteria_t_per_bed",
        "remaining_no_longer_meet_criteria_t_per_bed",
        # Availability flags
        "has_available_beds_latest_t",
        "has_patients_discharged_t_per_bed",
        "has_no_longer_meet_criteria_t_per_bed",
        "has_remaining_no_longer_meet_criteria_t_per_bed",
        # Calendar
        "weekday_t", "month_t", "is_holiday_t", "pre_holiday_t",
        # Optional join keys
        "sector",
    ]
    keep_cols = [c for c in keep_cols if c in panel.columns]

    panel_t = panel[keep_cols].copy()
    PANEL_T_CSV.parent.mkdir(parents=True, exist_ok=True)
    panel_t.to_csv(PANEL_T_CSV, index=False)

    try:
        panel_t.to_parquet(PANEL_T_PARQUET, index=False)
        pq_msg = f" + Parquet -> {PANEL_T_PARQUET}"
    except Exception as e:
        pq_msg = f" (Parquet skipped: {e})"

    print(f"Saved leak-free provider-day feature panel (t only) -> {PANEL_T_CSV}{pq_msg}")
    print("   Rows: {:,}  |  Providers: {:,}  |  Span: {} -> {}".format(
        len(panel_t),
        panel_t['organisation_code'].nunique(),
        panel_t['date'].min().date(),
        panel_t['date'].max().date()
    ))

    # ===== 12. Audit Exports =====
    panel.isna().mean().to_csv(MISSINGNESS_CSV)
    panel.select_dtypes(include=[np.number]).describe().to_csv(DESCRIBE_CSV)
    dic = pd.DataFrame({
        "column": panel.columns,
        "dtype": [str(panel[c].dtype) for c in panel.columns],
        "missing_frac": [panel[c].isna().mean() for c in panel.columns],
    })
    dic.to_csv(DIC_CSV, index=False)
    print("Audit -> {}, {}, {} (in {})".format(
        MISSINGNESS_CSV.name, DESCRIBE_CSV.name, DIC_CSV.name, OUT_AUDIT
    ))


if __name__ == "__main__":
    main()
