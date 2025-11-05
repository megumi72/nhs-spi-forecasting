# 02c_stageA_interval_coverage.py
# --------------------------------
# Stage-A interval coverage audit:
# - Computes 80% coverage (Q10–Q90) for CV and Hold-out
# - Optionally computes 95% coverage (Q02–Q97) if quantiles exist
# - Saves a compact table for manuscript / appendix
#
# Inputs (produced by 02_stageA_throughput_forecasts.py):
#   Outputs/data/stageA_cv_preds_{target}.csv
#   Outputs/data/stageA_holdout_preds_{target}.csv
# Targets:
#   patients_discharged_t
#   no_longer_meet_criteria_t
#
# Output:
#   Outputs/audit/stageA_interval_coverage.csv

import os
from pathlib import Path

import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# Project root & paths (OS-agnostic, configurable)
# -------------------------------------------------------------------
def get_project_root() -> Path:
    """
    Determine the project root.

    Priority:
      1. Environment variable PROJECT_ROOT (if set)
      2. Directory containing this script
    """
    env_root = os.getenv("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent


PROJECT_ROOT = get_project_root()

OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
OUTPUTS_DATA_DIR = OUTPUTS_DIR / "data"
OUTPUTS_AUDIT_DIR = OUTPUTS_DIR / "audit"
OUTPUTS_AUDIT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "patients_discharged_t",
    "no_longer_meet_criteria_t",
]


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def coverage(y, q_lo, q_hi):
    """Compute empirical coverage of y within [q_lo, q_hi]."""
    y = np.asarray(y, dtype=float)
    lo = np.asarray(q_lo, dtype=float)
    hi = np.asarray(q_hi, dtype=float)

    mask = (
        np.isfinite(y)
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (hi >= lo)
    )
    if not mask.any():
        return np.nan, 0

    cov = np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask]))
    return float(cov), int(mask.sum())


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    rows = []

    for tgt in TARGETS:
        # -----------------------------
        # CV coverage
        # -----------------------------
        cv_path = OUTPUTS_DATA_DIR / f"stageA_cv_preds_{tgt}.csv"
        if cv_path.exists():
            cv = pd.read_csv(cv_path)

            c80, n80 = coverage(
                cv["y_true_tplus1"],
                cv.get("yhat_q10"),
                cv.get("yhat_q90"),
            )

            # Optional 95% (if available)
            c95, n95 = (np.nan, 0)
            if "yhat_q02" in cv.columns and "yhat_q97" in cv.columns:
                c95, n95 = coverage(
                    cv["y_true_tplus1"],
                    cv["yhat_q02"],
                    cv["yhat_q97"],
                )

            rows += [
                {"Split": "CV", "Target": tgt, "Interval": "80%", "Coverage": c80, "N": n80},
                {"Split": "CV", "Target": tgt, "Interval": "95%", "Coverage": c95, "N": n95},
            ]
        else:
            rows += [
                {"Split": "CV", "Target": tgt, "Interval": "80%", "Coverage": np.nan, "N": 0},
                {"Split": "CV", "Target": tgt, "Interval": "95%", "Coverage": np.nan, "N": 0},
            ]

        # -----------------------------
        # Hold-out coverage
        # -----------------------------
        ho_path = OUTPUTS_DATA_DIR / f"stageA_holdout_preds_{tgt}.csv"
        if ho_path.exists():
            ho = pd.read_csv(ho_path)

            h80, hn80 = coverage(
                ho["y_true_tplus1"],
                ho.get("yhat_q10"),
                ho.get("yhat_q90"),
            )

            h95, hn95 = (np.nan, 0)
            if "yhat_q02" in ho.columns and "yhat_q97" in ho.columns:
                h95, hn95 = coverage(
                    ho["y_true_tplus1"],
                    ho["yhat_q02"],
                    ho["yhat_q97"],
                )

            rows += [
                {"Split": "Holdout", "Target": tgt, "Interval": "80%", "Coverage": h80, "N": hn80},
                {"Split": "Holdout", "Target": tgt, "Interval": "95%", "Coverage": h95, "N": hn95},
            ]
        else:
            rows += [
                {"Split": "Holdout", "Target": tgt, "Interval": "80%", "Coverage": np.nan, "N": 0},
                {"Split": "Holdout", "Target": tgt, "Interval": "95%", "Coverage": np.nan, "N": 0},
            ]

    out = pd.DataFrame(rows)
    out["Coverage_pct"] = (100.0 * out["Coverage"]).round(1)

    out_path = OUTPUTS_AUDIT_DIR / "stageA_interval_coverage.csv"
    out.to_csv(out_path, index=False)
    print("Saved Stage-A interval coverage →", out_path)


if __name__ == "__main__":
    main()
