# 02d_stageA_coverage_95.py
# -------------------------
# Compute Stage-A 95% interval coverage on the untouched hold-out.
# Uses per-target holdout files:
#   Outputs/data/stageA_holdout_preds_<target>.csv
# Each file must contain:
#   - y_true_tplus1
#   - yhat_q10, yhat_q50 (optional), yhat_q90
#   - forecast_date (parsed as datetime)
#
# Appends rows to Outputs/audit/stageA_interval_coverage.csv for 95% bands.
#
# Paths are OS-agnostic and configurable:
# - By default, PROJECT_ROOT is the directory containing this script.
# - Optionally override via the PROJECT_ROOT environment variable.

from pathlib import Path
import os
import numpy as np
import pandas as pd

# ---------------- Paths ----------------
# Project root: directory containing this script, unless overridden
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parent))

OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
DATA_DIR = OUTPUTS_DIR / "data"
AUDIT_DIR = OUTPUTS_DIR / "audit"

for p in (DATA_DIR, AUDIT_DIR):
    p.mkdir(parents=True, exist_ok=True)

P_OUT = AUDIT_DIR / "stageA_interval_coverage.csv"

TARGETS = [
    "patients_discharged_t",
    "no_longer_meet_criteria_t",
]

# ---------------- Helpers ----------------
Z10 = 1.2815515655446004  # Phi^{-1}(0.90) = +Z10; Phi^{-1}(0.10) = -Z10
Z02 = 2.05374891          # ~Phi^{-1}(0.98) = +Z02; Phi^{-1}(0.02) = -Z02


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction covered among rows where all three are finite."""
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])))


def find_col(df: pd.DataFrame, candidates) -> str | None:
    """Find the first matching column name from a candidate list (case-sensitive then case-insensitive)."""
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: case-insensitive search
    lc = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lc:
            return lc[c.lower()]
    return None


def derive_q02_q97(q10: np.ndarray, q50: np.ndarray | None, q90: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Derive Q02/Q97 from Q10/Q90 (and optionally Q50) under Normal assumption.
    sigma = (q90 - q10) / (2 * Z10); mu = q50 if provided else (q10 + q90)/2
    """
    q10 = np.asarray(q10, dtype=float)
    q90 = np.asarray(q90, dtype=float)
    sigma = (q90 - q10) / (2.0 * Z10 + 1e-12)
    sigma = np.clip(sigma, 1e-6, None)  # avoid zero/neg widths

    if q50 is not None:
        mu = np.asarray(q50, dtype=float)
    else:
        mu = (q10 + q90) / 2.0

    q02 = mu - Z02 * sigma
    q97 = mu + Z02 * sigma
    return q02, q97


def main():
    rows = []

    for tgt in TARGETS:
        f = DATA_DIR / f"stageA_holdout_preds_{tgt}.csv"
        if not f.exists():
            print(f"[WARN] Missing hold-out file for {tgt}: {f.name}")
            continue

        # Try to parse typical date columns if present
        # (no hard-coded knowledge of header order; robust to extra columns)
        with f.open("r", encoding="utf-8") as fh:
            header_cols = fh.readline().strip().split(",")
        parse_cols = [c for c in ["forecast_date", "date"] if c in header_cols]

        df = pd.read_csv(f, parse_dates=parse_cols if parse_cols else None)

        # Ensure forecast_date is parsed if present
        if "forecast_date" in df.columns and not np.issubdtype(df["forecast_date"].dtype, np.datetime64):
            df["forecast_date"] = pd.to_datetime(df["forecast_date"], errors="coerce")

        # Required columns
        y_col = find_col(df, ["y_true_tplus1"])
        q10_col = find_col(df, ["yhat_q10", "yhat_q10_tplus1"])
        q50_col = find_col(df, ["yhat_q50", "yhat_q50_tplus1"])  # optional
        q90_col = find_col(df, ["yhat_q90", "yhat_q90_tplus1"])

        missing = [
            name for name, col in {
                "y_true_tplus1": y_col,
                "yhat_q10": q10_col,
                "yhat_q90": q90_col,
            }.items() if col is None
        ]

        if missing:
            print(f"[WARN] {tgt}: missing required columns in {f.name} -> {missing}. Skipping.")
            continue

        y = df[y_col].to_numpy(dtype=float)
        q10 = df[q10_col].to_numpy(dtype=float)
        q50 = df[q50_col].to_numpy(dtype=float) if q50_col else None
        q90 = df[q90_col].to_numpy(dtype=float)

        # Derive 95% bounds row-wise
        q02, q97 = derive_q02_q97(q10, q50, q90)

        cov95 = coverage(y, q02, q97)
        n_used = int(np.isfinite(y).sum())

        print(f"{tgt} [Holdout] 95% coverage = {cov95:.3f}  (N={n_used})")

        rows.append({
            "target_name": tgt,
            "set": "Holdout",
            "band": "02-97",
            "coverage": cov95,
            "N": n_used,
        })

    # Append to existing coverage file if present
    if rows:
        df_out = pd.DataFrame(rows)
        if P_OUT.exists():
            old = pd.read_csv(P_OUT)
            out = pd.concat([old, df_out], ignore_index=True)
        else:
            out = df_out
        out.to_csv(P_OUT, index=False)
        print("\nSaved Stage-A interval coverage (95%) →", P_OUT)
    else:
        print("[WARN] No targets computed (e.g., missing holdout files or columns).")


if __name__ == "__main__":
    main()
