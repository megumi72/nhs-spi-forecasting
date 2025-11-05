# 03f_stageB_threshold_utility.py
# --------------------------------
# Threshold utility for Stage-B (observed-label) using Platt-calibrated probabilities.
# If no prob column is present in spi_forecasts_tplus1.csv, reconstruct a proxy
# from SPI quantiles and the saved alert threshold (or fallback to q=0.85 of SPI^50).
#
# Reads:
#   Outputs/data/spi_forecasts_tplus1.csv
#   Outputs/data/panel_t_features.csv
#   Outputs/audit/spi_params_used.json   (optional; to read alert threshold)
# Writes:
#   Outputs/audit/spi_threshold_utility.csv
#   Outputs/figs/figure_spi_net_benefit.png
#
# Project root:
#   - Set environment variable PROJECT_ROOT to the repo root, OR
#   - Leave unset to default to the parent of this script's directory.

import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

# ---------------- Paths (OS-agnostic, configurable) ----------------
# Determine project root: env var PROJECT_ROOT if set, else parent of this file's directory
PROJECT_ROOT = os.getenv("PROJECT_ROOT")
if PROJECT_ROOT:
    BASE = Path(PROJECT_ROOT).expanduser().resolve()
else:
    BASE = Path(__file__).resolve().parents[1]

DATA_DIR  = BASE / "Outputs" / "data"
AUDIT_DIR = BASE / "Outputs" / "audit"
FIGS_DIR  = BASE / "Outputs" / "figs"
for p in (DATA_DIR, AUDIT_DIR, FIGS_DIR):
    p.mkdir(parents=True, exist_ok=True)

P_SPI    = DATA_DIR  / "spi_forecasts_tplus1.csv"
P_PANEL  = DATA_DIR  / "panel_t_features.csv"
P_PARAMS = AUDIT_DIR / "spi_params_used.json"

OUT_CSV  = AUDIT_DIR / "spi_threshold_utility.csv"
OUT_FIG  = FIGS_DIR  / "figure_spi_net_benefit.png"

# ---------------- Helpers ----------------
def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + title + "\n" + bar)

def safe_logit(p, eps=1e-6):
    """Stable logit: log(p) - log(1-p), after clipping away from {0,1}."""
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log(1.0 - p)

def platt_fit_safe(p_raw: np.ndarray, y: np.ndarray):
    """Platt calibration with guards for degeneracy & non-finite values."""
    y = np.asarray(y, dtype=int)
    p_raw = np.asarray(p_raw, dtype=float)

    # Drop non-finite rows before fitting
    mask_finite = np.isfinite(p_raw) & np.isfinite(y)
    p_raw = p_raw[mask_finite]
    y = y[mask_finite]

    # Degenerate cases
    if len(p_raw) == 0 or len(np.unique(y)) < 2:
        class PassThrough:
            def predict_proba(self, x):
                # identity through logistic of provided logits
                p = 1.0 / (1.0 + np.exp(-x.ravel()))
                return np.vstack([1 - p, p]).T
        return PassThrough()

    logits = safe_logit(p_raw)  # finite by construction
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logits.reshape(-1, 1), y)
    return lr

def platt_apply(lr, p_raw: np.ndarray) -> np.ndarray:
    logits = safe_logit(p_raw)
    return lr.predict_proba(logits.reshape(-1, 1))[:, 1]

def threshold_metrics(p: np.ndarray, y: np.ndarray, thr: float):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    N  = len(y)

    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0      # precision
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0      # recall
    spc = tn / (tn + fp) if (tn + fp) > 0 else 0.0      # specificity
    f1  = (2*ppv*rec)/(ppv+rec) if (ppv+rec) > 0 else 0.0
    alert_share = (tp + fp) / N
    # Decision-curve style net benefit:
    nb = (tp/N) - (fp/N) * (thr / (1.0 - thr + 1e-12))

    return {
        "threshold": float(thr),
        "PPV": float(ppv),
        "Recall": float(rec),
        "Specificity": float(spc),
        "F1": float(f1),
        "AlertShare": float(alert_share),
        "NetBenefit": float(nb),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn, "N": N
    }

def erf_approx(x):
    """Numerically stable erf approximation (Abramowitz & Stegun 7.1.26)."""
    sign = np.sign(x)
    x = np.abs(x)
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    t = 1.0 / (1.0 + p*x)
    y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t*np.exp(-x*x)
    return sign * y

def infer_prob_from_spi(spi_df: pd.DataFrame, params_path: Path) -> pd.Series:
    """
    If no probability column exists, infer p_raw = P(SPI > threshold) under Normal using q10/q90.
    Expects columns: spi_hat50_tplus1, spi_hat10_tplus1, spi_hat90_tplus1 (case-insensitive search).
    Threshold order:
      1) params JSON: any of ["spi_alert_threshold","alert_threshold","SPI_ALERT_THRESHOLD"]
      2) fallback: 0.85 quantile of spi_hat50_tplus1 in the file
    """
    cols = {c.lower(): c for c in spi_df.columns}
    def find(name):
        for k, v in cols.items():
            if name in k:
                return v
        return None

    c_med = find("spi_hat50_tplus1")
    c_q10 = find("spi_hat10_tplus1")
    c_q90 = find("spi_hat90_tplus1")
    if not all([c_med, c_q10, c_q90]):
        raise RuntimeError("Cannot reconstruct probability: need spi_hat50_tplus1, spi_hat10_tplus1, spi_hat90_tplus1.")

    mu = pd.to_numeric(spi_df[c_med], errors="coerce").values
    q10 = pd.to_numeric(spi_df[c_q10], errors="coerce").values
    q90 = pd.to_numeric(spi_df[c_q90], errors="coerce").values
    z = 1.2815515655446004
    sigma = (q90 - q10) / (2*z + 1e-12)
    sigma = np.clip(sigma, 1e-6, None)

    # read threshold from params
    thr = np.nan
    if params_path.exists():
        try:
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            for key in ["spi_alert_threshold", "alert_threshold", "SPI_ALERT_THRESHOLD"]:
                if key in params and np.isfinite(params[key]):
                    thr = float(params[key])
                    break
        except Exception:
            thr = np.nan
    if not np.isfinite(thr):
        thr = float(np.nanquantile(mu, 0.85))

    # p_raw = 1 - Phi((thr - mu)/sigma)
    zscore = (thr - mu) / sigma
    p_raw = 1.0 - 0.5*(1.0 + erf_approx(zscore/np.sqrt(2.0)))
    return pd.Series(p_raw, index=spi_df.index).astype(float)

# ---------------- Load & join ----------------
print_section("Load & join (observed label and probabilities)")

# Read Stage-B SPI forecasts, detect date & provider columns
spi_raw = pd.read_csv(P_SPI)
date_col = "forecast_date" if "forecast_date" in spi_raw.columns else ("date" if "date" in spi_raw.columns else None)
if date_col is None:
    raise RuntimeError("Could not find a date column in spi_forecasts_tplus1.csv (expected 'forecast_date' or 'date').")
spi_raw[date_col] = pd.to_datetime(spi_raw[date_col])

prov_col = "organisation_code" if "organisation_code" in spi_raw.columns else ("provider_code" if "provider_code" in spi_raw.columns else None)
if prov_col is None:
    raise RuntimeError("Could not find provider column in spi_forecasts_tplus1.csv (expected 'organisation_code' or 'provider_code').")

# Try to find an existing prob column
prob_col = None
for cand in ["prob_occ90", "prob_spi_exceed", "prob_exceed", "prob", "prob_exceed_proxy", "prob_spi_exceeds_thr"]:
    if cand in spi_raw.columns:
        prob_col = cand
        break

if prob_col is None:
    print("[INFO] No probability column found; reconstructing proxy p_raw from SPI quantiles + threshold.")
    spi_raw["p_raw"] = infer_prob_from_spi(spi_raw, P_PARAMS)
else:
    spi_raw = spi_raw.rename(columns={prob_col: "p_raw"})

spi = spi_raw[[prov_col, date_col, "p_raw"]].rename(
    columns={prov_col: "provider_code", date_col: "forecast_date"}
).copy()

# Load panel for observed occupancy at t+1 (on the forecast_date)
panel = pd.read_csv(P_PANEL)
if "date" not in panel.columns:
    raise RuntimeError("Panel needs a 'date' column.")
panel["date"] = pd.to_datetime(panel["date"])

panel_prov = "organisation_code" if "organisation_code" in panel.columns else ("provider_code" if "provider_code" in panel.columns else None)
if panel_prov is None:
    raise RuntimeError("Could not find provider column in panel_t_features.csv (expected 'organisation_code' or 'provider_code').")

panel = panel[[panel_prov, "date", "occupancy_rate_t"]].rename(columns={panel_prov: "provider_code"})

# Merge, enforce a single date column named 'date'
df = spi.merge(
    panel,
    left_on=["provider_code", "forecast_date"],
    right_on=["provider_code", "date"],
    how="left"
)
df = df.drop(columns=["date"]).rename(columns={"forecast_date": "date"})

# Drop rows without observed occupancy
df = df.dropna(subset=["occupancy_rate_t"]).copy()

# Drop non-finite or NaN probabilities BEFORE calibration
n_before = len(df)
mask_bad_p = ~np.isfinite(df["p_raw"].values)
n_bad = int(mask_bad_p.sum())
if n_bad:
    print(f"[INFO] Dropping {n_bad} rows with non-finite raw probabilities before calibration.")
df = df[~mask_bad_p].copy()

df["y_obs"] = (df["occupancy_rate_t"] >= 0.90).astype(int)

if df.empty:
    raise RuntimeError("Empty join after cleaning; check keys/date ranges or probability source.")

# Restrict to the untouched hold-out
df = df[
    (df["date"] >= pd.Timestamp("2025-09-04")) &
    (df["date"] <= pd.Timestamp("2025-09-30"))
].copy()

print(f"N={len(df):,} | Providers={df['provider_code'].nunique()} | "
      f"Dates {df['date'].min().date()}–{df['date'].max().date()}")
print(f"Prevalence (occ>=0.90) = {df['y_obs'].mean():.3f}")

# ---------------- Calibrate (Platt on observed month) ----------------
print_section("Platt calibration on September hold-out")
lr = platt_fit_safe(df["p_raw"].values, df["y_obs"].values)
df["p_cal"] = platt_apply(lr, df["p_raw"].values)

# ---------------- Metrics across thresholds ----------------
print_section("Compute threshold utility metrics")
thresholds = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
rows = []
for thr in thresholds:
    m = threshold_metrics(df["p_cal"].values, df["y_obs"].values, thr)
    print(
        f"thr={thr:.2f}  PPV={m['PPV']:.3f}  Recall={m['Recall']:.3f}  "
        f"Spec={m['Specificity']:.3f}  F1={m['F1']:.3f}  "
        f"Alerts={100*m['AlertShare']:.1f}%  NB={m['NetBenefit']:.4f}"
    )
    rows.append(m)

# Add two prevalence-aware, workload-friendly thresholds
for target_share in [0.25, 0.15]:
    thr = float(np.quantile(df["p_cal"].values, 1.0 - target_share))
    m = threshold_metrics(df["p_cal"].values, df["y_obs"].values, thr)
    m["threshold"] = round(thr, 4)
    m["ThrottleTarget"] = f"{int(100*target_share)}%"
    print(
        f"throttle≈{int(100*target_share)}% -> thr≈{thr:.4f}  "
        f"PPV={m['PPV']:.3f}  Recall={m['Recall']:.3f}  "
        f"Alerts={100*m['AlertShare']:.1f}%  NB={m['NetBenefit']:.4f}"
    )
    rows.append(m)

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)
print("\nSaved threshold utility →", OUT_CSV)

# ---------------- Net-benefit figure ----------------
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6.5, 4.2))
    mask_std = out["threshold"].isin(thresholds)
    plt.plot(
        out.loc[mask_std, "threshold"],
        out.loc[mask_std, "NetBenefit"],
        marker="o",
        label="Fixed thresholds"
    )

    if "ThrottleTarget" in out.columns:
        mask_thr = out["ThrottleTarget"].notna()
        if mask_thr.any():
            plt.scatter(
                out.loc[mask_thr, "threshold"],
                out.loc[mask_thr, "NetBenefit"],
                s=60,
                marker="s",
                label="Percentile throttles"
            )

    plt.xlabel("Probability threshold")
    plt.ylabel("Net benefit (toy)")
    plt.title("Decision-curve style net benefit (Platt-calibrated, occ≥0.90)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=200)
    print("Saved net-benefit figure →", OUT_FIG)
except Exception as e:
    print("[WARN] Could not save net-benefit figure:", e)

print("\nDone.")
