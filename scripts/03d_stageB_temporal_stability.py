# 03d_stageB_temporal_stability.py
# --------------------------------
# Weekly stability (ECE, Brier, slope/intercept, PR-AUC, prevalence) on Sep-2025 hold-out.
# Uses observed occupancy>=0.90 as the main label and Platt-calibrated probabilities (with guards).
# Also reports a pseudo-external check: fit Platt on weeks 1–2, evaluate on the last week of Sep.
#
# Paths:
# - Set BMJ_HI_PROJECT_ROOT to the project root to override the default.
# - Expected structure under PROJECT_ROOT:
#     Outputs/
#       data/
#       audit/
#       figs/

import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression

# ---------------- Config / Paths ----------------

# Project root: use env var if set, else current working directory
PROJECT_ROOT = Path(os.getenv("BMJ_HI_PROJECT_ROOT", ".")).resolve()

BASE  = PROJECT_ROOT
DATA  = BASE / "Outputs" / "data"
AUDIT = BASE / "Outputs" / "audit"
FIGS  = BASE / "Outputs" / "figs"
for p in (DATA, AUDIT, FIGS):
    p.mkdir(parents=True, exist_ok=True)

P_SPI   = DATA  / "spi_forecasts_tplus1.csv"   # from Stage-B
P_PANEL = DATA  / "panel_t_features.csv"       # from Stage-A/B

OUT_WEEKLY   = AUDIT / "spi_weekly_metrics.csv"
OUT_WEEKONLY = AUDIT / "spi_week4_postcal_metrics.csv"
FIG_WEEKLY   = FIGS  / "figure_spi_weekly_calibration.png"

# ---------------- Utilities ----------------
def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + title + "\n" + bar)

def _iso_week(s: pd.Series) -> pd.Series:
    return s.dt.isocalendar().week.astype(int)

def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0,1]."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        p_hat = p[sel].mean()
        y_bar = y[sel].mean()
        ece += (sel.sum() / len(p)) * abs(float(p_hat) - float(y_bar))
    return float(ece)

def pr_auc(p: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve, auc
    prec, rec, _ = precision_recall_curve(y.astype(int), p)
    return float(auc(rec, prec))

def _logit_from_p(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def calibrate_platt(p_raw: np.ndarray, y: np.ndarray):
    """
    Platt scaling on probabilities: fit LogisticRegression on logit(p_raw).
    Returns (p_calibrated, fitted_model). If not enough class variation, falls back to raw p.
    """
    y = y.astype(int)
    # Need both classes for a stable fit
    if len(np.unique(y)) < 2 or np.allclose(p_raw.min(), p_raw.max()):
        return p_raw.copy(), None
    logits = _logit_from_p(p_raw)
    try:
        lr = LogisticRegression(max_iter=1000)
        lr.fit(logits.reshape(-1, 1), y)
        p_cal = lr.predict_proba(logits.reshape(-1, 1))[:, 1]
        return p_cal, lr
    except Exception:
        # fallback to raw
        return p_raw.copy(), None

def cal_slope_intercept(p: np.ndarray, y: np.ndarray):
    """
    Slope/intercept from logistic regression of y ~ logit(p).
    Returns (np.nan, np.nan) if not identifiable.
    """
    y = y.astype(int)
    if len(np.unique(y)) < 2 or np.allclose(p.min(), p.max()):
        return np.nan, np.nan
    logits = _logit_from_p(p)
    try:
        lr = LogisticRegression(max_iter=1000)
        lr.fit(logits.reshape(-1, 1), y)
        slope = float(lr.coef_.ravel()[0])
        intercept = float(lr.intercept_.ravel()[0])
        return slope, intercept
    except Exception:
        return np.nan, np.nan

def build_prob_proxy(df_spi: pd.DataFrame) -> np.ndarray:
    """
    If no explicit probability column exists, build a proxy using the SPI^ median
    vs the in-file threshold with a smooth logistic mapping. Completely local, rank-aware.
    """
    # Expect these columns from Stage-B:
    #  - 'spi_hat50_tplus1' (median)
    #  - 'spi_alert_threshold' (scalar or per-row; if missing, use 0.85-quantile of spi_hat50)
    s = df_spi.get("spi_hat50_tplus1")
    if s is None:
        # last resort: if an older column name is used
        for alt in ["spi_med", "spi50", "spi_hat_median"]:
            if alt in df_spi.columns:
                s = df_spi[alt]
                break
    if s is None:
        # still no go -> flat 0.5 (graceful fallback)
        return np.full(len(df_spi), 0.5, dtype=float)

    s = s.astype(float).values
    thr_col = df_spi.get("spi_alert_threshold")
    if thr_col is not None and pd.notna(thr_col).any():
        thr = np.asarray(thr_col, dtype=float)
        if np.isscalar(thr) or (thr.size == 1):
            thr = np.full_like(s, float(thr.ravel()[0]))
        else:
            thr = thr.astype(float)
    else:
        # compute a threshold from the empirical 85th percentile of the SPI^ median (in-file)
        thr = np.full_like(s, float(pd.Series(s).quantile(0.85)))

    # scale by robust spread (IQR); if degenerate, use SD or 1.0
    ser = pd.Series(s)
    iqr = float(ser.quantile(0.75) - ser.quantile(0.25))
    scale = iqr if np.isfinite(iqr) and iqr > 1e-6 else float(np.nanstd(s))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0

    z = (s - thr) / scale
    # map to [0,1] smoothly
    p = 1.0 / (1.0 + np.exp(-z))
    return p.astype(float)

# ---------------- Load & harmonize ----------------
print_section("Load SPI forecasts & observed occupancy (t+1)")

spi = pd.read_csv(P_SPI, parse_dates=["forecast_date"], dayfirst=False)
# Harmonize provider & date column names
prov_col = "organisation_code" if "organisation_code" in spi.columns else (
    "provider_code" if "provider_code" in spi.columns else None
)
if prov_col is None:
    raise RuntimeError(
        "No provider column found in spi_forecasts_tplus1.csv "
        "(expected organisation_code or provider_code)."
    )
date_col = "forecast_date" if "forecast_date" in spi.columns else (
    "date" if "date" in spi.columns else None
)
if date_col is None:
    raise RuntimeError(
        "No date/forecast_date column found in spi_forecasts_tplus1.csv."
    )

# Identify a probability column, else build proxy
prob_col = None
for cand in ["prob_spi_exceeds_thr", "prob_spi_exceed", "prob_occ90", "prob_exceed", "prob"]:
    if cand in spi.columns:
        prob_col = cand
        break

if prob_col is None:
    # build proxy
    spi["p_raw"] = build_prob_proxy(spi)
else:
    spi["p_raw"] = pd.to_numeric(spi[prob_col], errors="coerce").fillna(0.5)

spi = (
    spi[[prov_col, date_col, "p_raw"]]
    .rename(columns={prov_col: "provider_code", date_col: "date"})
    .copy()
)
spi["date"] = pd.to_datetime(spi["date"])

panel = pd.read_csv(P_PANEL, parse_dates=["date"])
# Harmonize provider col on panel
panel_prov = "organisation_code" if "organisation_code" in panel.columns else (
    "provider_code" if "provider_code" in panel.columns else None
)
if panel_prov is None:
    raise RuntimeError(
        "No provider column found in panel_t_features.csv "
        "(expected organisation_code or provider_code)."
    )

panel = (
    panel[[panel_prov, "date", "occupancy_rate_t"]]
    .rename(columns={panel_prov: "provider_code"})
    .copy()
)
panel["date"] = pd.to_datetime(panel["date"])

# Join: use forecast (t+1) date to pick observed occupancy at t+1
df = (
    spi.merge(panel, on=["provider_code", "date"], how="left")
       .dropna(subset=["occupancy_rate_t"])
)
df["y_obs"] = (df["occupancy_rate_t"] >= 0.90).astype(int)

if df.empty:
    raise RuntimeError("Joined dataframe is empty; check dates and provider_code keys.")

n_rows = len(df)
n_prov = df["provider_code"].nunique()
datespan = f"{df['date'].min().date()} – {df['date'].max().date()}"
print(f"Rows = {n_rows:,} | Providers = {n_prov} | Dates = {datespan}")

# Restrict explicitly to September 2025 (your hold-out month)
df = df[(df["date"] >= "2025-09-01") & (df["date"] <= "2025-09-30")].copy()
df["week"] = _iso_week(df["date"])

# ---------------- Fit Platt on first two ISO weeks present ----------------
print_section("Calibration fit (Platt) on early September (first two ISO weeks present)")
early_weeks = sorted(df["week"].unique())[:2]
df_fit = df[df["week"].isin(early_weeks)].copy()

p_cal, lr_platt = calibrate_platt(df_fit["p_raw"].values, df_fit["y_obs"].values)
# Place back into df for the fit rows (not strictly needed but clean)
df.loc[df_fit.index, "p_platt"] = p_cal

# Apply calibrated model to ALL rows (weeks in September) when available
if lr_platt is not None:
    logits_all = _logit_from_p(df["p_raw"].values)
    df["p_platt"] = lr_platt.predict_proba(logits_all.reshape(-1, 1))[:, 1]
else:
    df["p_platt"] = df["p_raw"].values  # fallback: raw

# ---------------- Weekly metrics ----------------
print_section("Weekly calibration & discrimination (Platt-calibrated)")
rows = []
for wk, g in df.groupby("week"):
    y = g["y_obs"].values.astype(int)
    p = g["p_platt"].values

    brier = brier_score_loss(y, p)
    ece = expected_calibration_error(p, y, n_bins=10)
    slope, intercept = cal_slope_intercept(p, y)
    pr = pr_auc(p, y)
    prev = float(y.mean())

    print(
        f"Week {wk}: Brier={brier:.4f}  ECE={ece:.4f}  "
        f"slope={slope:.3f}  intercept={intercept:.3f}  "
        f"PR-AUC={pr:.3f}  prev={prev:.3f}"
    )
    rows.append({
        "week": int(wk),
        "Brier": brier,
        "ECE": ece,
        "CalSlope": slope,
        "CalIntercept": intercept,
        "PR_AUC": pr,
        "Prevalence": prev,
        "N": len(g),
    })

weekly = pd.DataFrame(rows).sort_values("week")
weekly.to_csv(OUT_WEEKLY, index=False)
print("\nSaved weekly metrics →", OUT_WEEKLY)

# ---------------- Pseudo-external: fit on weeks 1–2, evaluate on the LAST week of Sep ----------------
late_weeks = sorted(df["week"].unique())[-1:]
wk_eval = int(late_weeks[0])
g = df[df["week"] == wk_eval].copy()
y = g["y_obs"].values.astype(int)
p = g["p_platt"].values

brier = brier_score_loss(y, p)
ece = expected_calibration_error(p, y, n_bins=10)
slope, intercept = cal_slope_intercept(p, y)
pr = pr_auc(p, y)
prev = float(y.mean())

wkrow = {
    "train_weeks": f"{early_weeks[0]}-{early_weeks[-1]}",
    "eval_week": wk_eval,
    "Brier": brier,
    "ECE": ece,
    "CalSlope": slope,
    "CalIntercept": intercept,
    "PR_AUC": pr,
    "Prevalence": prev,
    "N": len(g),
}
pd.DataFrame([wkrow]).to_csv(OUT_WEEKONLY, index=False)
print("\nSaved pseudo-external week metrics →", OUT_WEEKONLY)

# ---------------- Simple line figure (ECE, Brier, slope) ----------------
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 4.8))
    plt.plot(weekly["week"], weekly["ECE"], marker="o", label="ECE")
    plt.plot(weekly["week"], weekly["Brier"], marker="o", label="Brier")
    plt.plot(weekly["week"], weekly["CalSlope"], marker="o", label="Calibration slope")
    plt.xlabel("ISO week (September 2025)")
    plt.ylabel("Value")
    plt.title("Weekly calibration/discrimination (Platt-calibrated, observed occ≥0.90)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_WEEKLY, dpi=200)
    print("Saved weekly calibration figure →", FIG_WEEKLY)
except Exception as e:
    print("[WARN] Could not save weekly calibration figure:", e)

print("\nDone.")
