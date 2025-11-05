# -*- coding: utf-8 -*-
"""
03_stageB_spi_forecasts.py

Stage-B: propagate Stage-A throughput forecasts into next-day SPI
with Monte Carlo, intervals, and exceedance probabilities.

Assumes upstream scripts have created:
- panel_t_features.csv  (as-of features at day t)
- throughput_forecasts_tplus1.csv  (Stage-A Q10/50/90 at t+1)

I/O convention (relative to PROJECT_ROOT):
- PROJECT_ROOT/
    Scripts2/
        03_stageB_spi_forecasts.py
        ...
    Outputs/
        data/
            panel_t_features.csv
            throughput_forecasts_tplus1.csv
            spi_forecasts_tplus1.csv
        audit/
        figs/

You can override PROJECT_ROOT via the environment variable PROJECT_ROOT.
"""

import os
import sys
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
)

import matplotlib.pyplot as plt
import matplotlib as mpl

# ---------------------------
# Project root / paths
# ---------------------------
# By default, assume this script lives in <PROJECT_ROOT>/Scripts2
# and Outputs is <PROJECT_ROOT>/Outputs. Override via PROJECT_ROOT env var if needed.
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()

# Outputs (under PROJECT_ROOT/Outputs)
OUTPUTS = PROJECT_ROOT / "Outputs"
OUT_DIR_DATA = OUTPUTS / "data"
OUT_DIR_AUDIT = OUTPUTS / "audit"
OUT_DIR_FIGS = OUTPUTS / "figs"

# Inputs
IN_PANEL_T = OUT_DIR_DATA / "panel_t_features.csv"
IN_TP1 = OUT_DIR_DATA / "throughput_forecasts_tplus1.csv"

# Ensure output dirs exist
for p in [OUT_DIR_DATA, OUT_DIR_AUDIT, OUT_DIR_FIGS]:
    p.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"figure.dpi": 120})
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_SEED = 12345
np.random.seed(RANDOM_SEED)

# ---------------------------------
# Helpers
# ---------------------------------
def coerce_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _standardise_provider_date(df: pd.DataFrame) -> pd.DataFrame:
    prov_aliases = [
        "provider_id",
        "provider_code",
        "trust_code",
        "organisation_code",
        "org_code",
        "provider",
        "ods_code",
        "odscode",
        "ods",
        "ProviderCode",
        "TrustCode",
        "OrganisationCode",
    ]
    date_aliases = ["date", "t_date", "dt", "Day", "day", "Date", "tplus1_date"]

    prov_col = next((c for c in prov_aliases if c in df.columns), None)
    date_col = next((c for c in date_aliases if c in df.columns), None)

    if prov_col is not None and prov_col != "provider_id":
        df = df.rename(columns={prov_col: "provider_id"})
    if date_col is not None and date_col != "date":
        df = df.rename(columns={date_col: "date"})

    if "provider_id" not in df.columns:
        like_codes = [c for c in df.columns if "code" in c.lower() or "provider" in c.lower()]
        if like_codes:
            df = df.rename(columns={like_codes[0]: "provider_id"})

    if "date" in df.columns:
        df["date"] = coerce_date(df["date"])

    return df


def load_panel_t_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[ERROR] panel_t_features not found at {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    df = _standardise_provider_date(df)

    required = ["date", "provider_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[ERROR] panel_t_features missing columns: {missing}")
        sys.exit(1)

    df = df.dropna(subset=["date", "provider_id"]).copy()
    return df


def load_throughput_forecasts(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[ERROR] throughput_forecasts_tplus1 not found at {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    df = _standardise_provider_date(df)

    # Expect Q10/Q50/Q90 for both components at t+1
    # Example colnames used in upstream scripts (adjust if needed):
    expected = [
        "patients_discharged_tplus1_q10",
        "patients_discharged_tplus1_q50",
        "patients_discharged_tplus1_q90",
        "no_longer_meet_criteria_tplus1_q10",
        "no_longer_meet_criteria_tplus1_q50",
        "no_longer_meet_criteria_tplus1_q90",
    ]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        print(f"[WARN] throughput_forecasts missing expected columns: {missing}")
        # we do not exit outright, but downstream logic may fail if they're truly absent

    df = df.dropna(subset=["date", "provider_id"]).copy()
    return df


def approx_normal_from_quantiles(q10, q50, q90):
    """
    Given approximate 10/50/90% quantiles, solve for mean and sd of
    N(mu, sigma). For a normal, q10 ~ mu + z10*sd, where z10 ≈ -1.28155.
    We use symmetric constraints from q10 and q90, and centre at q50.
    """
    z10 = -1.2815515655446004
    z90 = 1.2815515655446004

    # handle arrays
    q10 = np.asarray(q10, dtype=float)
    q50 = np.asarray(q50, dtype=float)
    q90 = np.asarray(q90, dtype=float)

    # approximate sd from upper and lower
    sd_low = (q50 - q10) / (-z10)
    sd_high = (q90 - q50) / (z90)

    # average
    sd = 0.5 * (sd_low + sd_high)

    # some minimal regularisation
    sd = np.where(sd <= 0, np.nan, sd)

    mu = np.asarray(q50, dtype=float)
    return mu, sd


def simulate_components_to_spi(
    df: pd.DataFrame,
    n_mc: int = 1000,
    occ_cap_col: str = "available_beds_latest_t",
    occ_base_col: str = "occupancy_rate_t",
    discharge_qcols=("patients_discharged_tplus1_q10", "patients_discharged_tplus1_q50", "patients_discharged_tplus1_q90"),
    nlmc_qcols=("no_longer_meet_criteria_tplus1_q10", "no_longer_meet_criteria_tplus1_q50", "no_longer_meet_criteria_tplus1_q90"),
    rng=np.random,
):
    """
    Propagate Stage-A quantiles through to occupancy SPI with Monte Carlo.
    We treat each row independently; returns summary statistics per row.
    """
    required_cols = list(discharge_qcols) + list(nlmc_qcols) + [occ_cap_col, occ_base_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] simulate_components_to_spi: missing columns: {missing}")
        raise ValueError("Missing columns for Monte Carlo propagation")

    q10_d, q50_d, q90_d = [df[c].values for c in discharge_qcols]
    q10_n, q50_n, q90_n = [df[c].values for c in nlmc_qcols]

    mu_d, sd_d = approx_normal_from_quantiles(q10_d, q50_d, q90_d)
    mu_n, sd_n = approx_normal_from_quantiles(q10_n, q50_n, q90_n)

    cap = df[occ_cap_col].values.astype(float)
    occ_base = df[occ_base_col].values.astype(float)  # occupancy_t

    n = len(df)
    print(f"[INFO] Monte Carlo propagation over {n} rows with N={n_mc} samples each...")

    # Draw samples for discharges and NLMC
    # shape: (n, n_mc)
    z_d = rng.normal(size=(n, n_mc))
    z_n = rng.normal(size=(n, n_mc))

    samples_d = mu_d[:, None] + sd_d[:, None] * z_d
    samples_n = mu_n[:, None] + sd_n[:, None] * z_n

    # enforce non-negativity
    samples_d = np.clip(samples_d, a_min=0, a_max=None)
    samples_n = np.clip(samples_n, a_min=0, a_max=None)

    # occupancy_t+1 ~ occupancy_t + (admissions - discharges)
    # For this prototype, we approximate "admissions" via gamma * discharges or a proxy.
    gamma = 0.6  # default (overridden in gamma-sensitivity script)
    admissions_samples = gamma * samples_d

    # Convert occupancy_t into absolute bed counts:
    # occ_t * cap = occupied_t
    occ_t_abs = occ_base * cap

    # occupancy at t+1:
    occ_tplus1_abs = occ_t_abs[:, None] + admissions_samples - samples_d
    occ_tplus1_abs = np.clip(occ_tplus1_abs, a_min=0, a_max=cap[:, None])

    # occupancy rates at t+1:
    # handle division: if cap==0, treat as NaN then impute later or drop
    with np.errstate(divide="ignore", invalid="ignore"):
        occ_tplus1_rate = occ_tplus1_abs / cap[:, None]
    occ_tplus1_rate = np.where(np.isnan(occ_tplus1_rate), 0.0, occ_tplus1_rate)

    # define SPI as occupancy_tplus1_rate; we can also store as core measure
    spi_samples = occ_tplus1_rate

    # Summarise: Q10,50,90 and p(exceed threshold) for occ>=0.90
    thr = 0.90
    spi_q10 = np.percentile(spi_samples, 10, axis=1)
    spi_q50 = np.percentile(spi_samples, 50, axis=1)
    spi_q90 = np.percentile(spi_samples, 90, axis=1)

    prob_exceed_thr = (spi_samples >= thr).mean(axis=1)

    out = pd.DataFrame(
        {
            "spi_p10": spi_q10,
            "spi_p50": spi_q50,
            "spi_p90": spi_q90,
            "prob_occ_ge_90_raw": prob_exceed_thr,
        }
    )
    return out


def compute_label_occ_ge_90(df: pd.DataFrame, future_occ_col: str = "occupancy_rate_tplus1") -> pd.Series:
    """
    Label: 1 if next-day occupancy >= 0.90, else 0.
    """
    if future_occ_col not in df.columns:
        raise ValueError(f"future_occ_col {future_occ_col} not found in panel")
    s = (df[future_occ_col] >= 0.90).astype(int)
    return s


def calibration_summary(
    y_true,
    prob,
    n_bins: int = 10,
    label: str = "raw",
):
    """
    Compute Brier, ECE, calibration slope/intercept and PR-AUC.
    Returns dict and reliability-curve DataFrame.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)

    mask = ~np.isnan(prob)
    y_true = y_true[mask]
    prob = prob[mask]

    if len(y_true) == 0:
        raise ValueError("No non-NaN probabilities for calibration_summary")

    brier = brier_score_loss(y_true, prob)
    try:
        pr_auc = average_precision_score(y_true, prob)
    except Exception:
        pr_auc = np.nan

    # logistic regression for slope / intercept
    try:
        import statsmodels.api as sm

        X = sm.add_constant(prob)
        model = sm.Logit(y_true, X).fit(disp=False)
        intercept, slope = model.params
    except Exception:
        intercept, slope = np.nan, np.nan

    # ECE: bin-based
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(prob, bins) - 1
    ece_accum = 0.0
    bin_stats = []
    for b in range(n_bins):
        mask_b = idx == b
        if not np.any(mask_b):
            continue
        p_bin = prob[mask_b].mean()
        y_bin = y_true[mask_b].mean()
        w = mask_b.mean()
        ece_accum += w * abs(y_bin - p_bin)
        bin_stats.append(
            {
                "bin": b,
                "p_bin": p_bin,
                "y_bin": y_bin,
                "weight": w,
                "size": int(mask_b.sum()),
            }
        )
    ece = ece_accum

    rel_df = pd.DataFrame(bin_stats)

    out = {
        "label": label,
        "brier": brier,
        "ece": ece,
        "slope": slope,
        "intercept": intercept,
        "pr_auc": pr_auc,
        "n": int(len(y_true)),
    }
    return out, rel_df


# ---------------------------------
# Main
# ---------------------------------
def main():
    print("[INFO] 03_stageB_spi_forecasts.py starting...")

    panel_t = load_panel_t_features(IN_PANEL_T)
    tp1 = load_throughput_forecasts(IN_TP1)

    # Merge on provider_id + date
    # panel_t holds denominators at day t; tp1 holds Stage-A forecasts for t+1
    merged = pd.merge(
        panel_t,
        tp1,
        on=["provider_id", "date"],
        how="inner",
        suffixes=("", "_tp1"),
    )

    if merged.empty:
        print("[ERROR] Merge of panel_t_features and throughput_forecasts_tplus1 is empty.")
        sys.exit(1)

    print(f"[INFO] Merged rows: {len(merged):,}")

    # Monte Carlo propagation to SPI
    mc_out = simulate_components_to_spi(merged)

    spi_df = pd.concat([merged.reset_index(drop=True), mc_out.reset_index(drop=True)], axis=1)

    # Compute classification label from actual next-day occupancy (if available)
    if "occupancy_rate_tplus1" in spi_df.columns:
        spi_df["label_occ_ge_90"] = compute_label_occ_ge_90(spi_df, "occupancy_rate_tplus1")
    else:
        print("[WARN] occupancy_rate_tplus1 not found. label_occ_ge_90 will be NaN.")
        spi_df["label_occ_ge_90"] = np.nan

    # Save full SPI forecast panel
    out_path = OUT_DIR_DATA / "spi_forecasts_tplus1.csv"
    spi_df.to_csv(out_path, index=False)
    print(f"[INFO] Wrote SPI forecast panel to {out_path}")

    # Basic calibration summary (raw exceedance probabilities)
    if spi_df["label_occ_ge_90"].notna().any():
        mask = spi_df["label_occ_ge_90"].notna()
        y_true = spi_df.loc[mask, "label_occ_ge_90"].values
        prob_raw = spi_df.loc[mask, "prob_occ_ge_90_raw"].values

        summary_raw, rel_raw = calibration_summary(y_true, prob_raw, n_bins=10, label="raw")

        # Save audit summaries
        metrics_path = OUT_DIR_AUDIT / "spi_prob_metrics_summary.csv"
        pd.DataFrame([summary_raw]).to_csv(metrics_path, index=False)
        print(f"[INFO] Wrote calibration metrics summary to {metrics_path}")

        rel_path = OUT_DIR_AUDIT / "spi_reliability_bins_raw.csv"
        rel_raw.to_csv(rel_path, index=False)
        print(f"[INFO] Wrote reliability-bin summary to {rel_path}")
    else:
        print("[WARN] No non-NaN labels for calibration; skipping calibration summary.")

    print("[INFO] 03_stageB_spi_forecasts.py done.")


if __name__ == "__main__":
    main()
