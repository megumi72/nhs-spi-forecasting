# quick_verification_snippet.py
"""
Minimal verification of target availability windows.

Reads the panel_t_features.csv produced by the main pipeline and prints
the date range and non-missing counts for the key targets:
- patients_discharged_t
- no_longer_meet_criteria_t
"""

import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------
# Project root / paths
# ---------------------------------------------------------------------
# Option 1 (recommended for portability):
#   export PROJECT_ROOT=/path/to/project/root
#   and the script will use that.
#
# Option 2 (fallback):
#   infer project root as the parent of this script's directory.
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])
)

DATA_DIR = PROJECT_ROOT / "Outputs" / "data"
PANEL_PATH = DATA_DIR / "panel_t_features.csv"

if not PANEL_PATH.exists():
    raise FileNotFoundError(
        f"Could not find panel_t_features.csv at {PANEL_PATH}. "
        f"Check PROJECT_ROOT or generate the panel first."
    )

panel = pd.read_csv(PANEL_PATH, parse_dates=["date"])

cols = ["patients_discharged_t", "no_longer_meet_criteria_t"]

for c in cols:
    if c not in panel.columns:
        print(f"[WARN] Column '{c}' not found in panel_t_features.csv")
        continue

    s = panel.loc[panel[c].notna(), "date"]
    if s.empty:
        print(f"{c}: no non-missing values found.")
    else:
        print(
            f"{c}  min: {s.min().date()}  "
            f"max: {s.max().date()}  "
            f"N: {s.size}"
        )
