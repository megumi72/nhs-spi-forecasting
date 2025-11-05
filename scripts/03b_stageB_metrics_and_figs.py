# 03b_stageB_metrics_and_figs.py
# ------------------------------
# Stage-B probability metrics & figures (proxy + observed outcomes) with calibration.
# - Reads Stage-B SPI outputs (probabilities) and panel_t_features for observed occupancy at t+1.
# - Computes metrics for:
#     (A) PROXY label: 1[spi_hat50_tplus1 > spi_alert_threshold] vs prob_spi_exceeds_thr
#     (B) OBSERVED label: 1[occ_rate_{t+1} >= 0.90] vs prob_occ90_tplus1 (raw + calibrated)
# - Calibration: 5-fold CV Platt scaling (logistic on logit(p)) and Isotonic Regression.
# - Saves:
#   * Outputs/audit/spi_prob_metrics_summary.csv   (multi-row table; proxy, observed-raw, observed-calibrated)
#   * Outputs/audit/spi_alert_day_counts.csv       (from prob_occ90_tplus1 thresholds)
#   * Outputs/figs/figure_spi_reliability.png      (overlay: proxy, observed raw, observed calibrated)
#   * Outputs/figs/figure_spi_pr_curve.png         (overlay: observed raw, observed calibrated)

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    brier_score_loss, average_precision_score, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

# ---------------- Paths (OS-agnostic, configurable) ----------------
# By default, assume this script lives in the project root (e.g. Scripts2/)
# and Outputs/ sits directly underneath it.
# Override with the PROJECT_ROOT environment variable if needed.
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parent))

OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
DATA = OUTPUTS_DIR / "data"
AUDIT = OUTPUTS_DIR / "audit"
FIGS = OUTPUTS_DIR / "figs"

AUDIT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

P_SPI = DATA / "spi_forecasts_tplus1.csv"
P_PANEL = DATA / "panel_t_features.csv"

P_SUMMARY = AUDIT / "spi_prob_metrics_summary.csv"
P_ALERTS = AUDIT / "spi_alert_day_counts.csv"
P_REL = FIGS / "figure_spi_reliability.png"
P_PR = FIGS / "figure_spi_pr_curve.png"

# ---------------- Small helpers ----------------
EPS = 1e-6


def logistic(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expected_calibration_error(y_true, p_pred, n_bins=10):
    y_true = np.asarray(y_true, float)
    p_pred = np.asarray(p_pred, float)
    # Bin by predicted prob
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p_pred, bins) - 1
    ece = 0.0
    total = len(p_pred)
    for b in range(n_bins):
        mask = (idx == b)
        if not np.any(mask):
            continue
        conf = p_pred[mask].mean()
        acc = y_true[mask].mean()
        ece += (np.sum(mask) / total) * abs(acc - conf)
    return float(ece)


def calib_slope_intercept(y_true, p_pred):
    """Fit y ~ intercept + slope * logit(p). Return (slope, intercept) in logit space."""
    y = np.asarray(y_true, float).ravel()
    lp = logit(np.asarray(p_pred, float).ravel()).reshape(-1, 1)
    try:
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(lp, y)
        # sklearn uses P(y=1|x) = sigmoid(b0 + b1*x)
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
        return slope, intercept
    except Exception:
        return np.nan, np.nan


def cv_calibrate_platt(y, p, n_splits=5, seed=42):
    """Cross-validated Platt scaling on logit(p). Returns calibrated probabilities for all rows."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_cal = np.zeros_like(p, dtype=float)
    for tr, te in skf.split(p, y):
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(logit(p[tr]).reshape(-1, 1), y[tr])
        p_cal[te] = lr.predict_proba(logit(p[te]).reshape(-1, 1))[:, 1]
    return p_cal


def cv_calibrate_isotonic(y, p, n_splits=5, seed=42):
    """Cross-validated isotonic regression on p. Returns calibrated probabilities for all rows."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_cal = np.zeros_like(p, dtype=float)
    for tr, te in skf.split(p, y):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p[tr], y[tr])
        p_cal[te] = iso.transform(p[te])
    return p_cal


def reliability_points(y, p, n_bins=10):
    """Return (bin_centers, mean_pred, observed_rate, counts) for reliability diagram."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    mids = 0.5 * (bins[:-1] + bins[1:])
    out_pred, out_obs, out_n = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p < b1)
        if not m.any():
            out_pred.append(np.nan)
            out_obs.append(np.nan)
            out_n.append(0)
        else:
            out_pred.append(p[m].mean())
            out_obs.append(y[m].mean())
            out_n.append(int(m.sum()))
    return mids, np.array(out_pred), np.array(out_obs), np.array(out_n)


# ---------------- Load ----------------
print("\n=============================================")
print("Load SPI forecasts & observed occupancy (t+1)")
print("=============================================")
spi = pd.read_csv(P_SPI, parse_dates=["forecast_date"])
panel = pd.read_csv(P_PANEL, parse_dates=["date"])

# Merge observed occupancy_{t+1}: we need occ_rate_{t+1} per row (provider, forecast_date)
# In panel, occupancy_rate_t is at 'date'; map to t+1 by aligning panel.date == spi.forecast_date
obs_cols = ["organisation_code", "date", "occupancy_rate_t"]
obs = panel[obs_cols].rename(
    columns={"date": "forecast_date", "occupancy_rate_t": "occupancy_rate_tplus1"}
)
df = spi.merge(obs, on=["organisation_code", "forecast_date"], how="left")

n_rows = len(df)
n_prov = df["organisation_code"].nunique()
n_days = df["forecast_date"].nunique()
print(f"Rows = {n_rows:,} | Providers = {n_prov} | Dates = {n_days}")

# ---------------- Labels & Probs ----------------
# A) PROXY: label derived from SPI itself (consistency check)
y_proxy = (df["spi_hat50_tplus1"].values > df["spi_alert_threshold"].values).astype(int)
p_proxy = df["prob_spi_exceeds_thr"].astype(float).values

# B) OBSERVED outcome: occupancy at t+1 >= 0.90
y_obs = (df["occupancy_rate_tplus1"].astype(float).values >= 0.90).astype(int)

# If prob_occ90_tplus1 not present (older runs), compute from draws is not available here.
# 03_stageB_spi_forecasts.py already saved it; assert presence.
if "prob_occ90_tplus1" not in df.columns:
    raise RuntimeError(
        "Expected 'prob_occ90_tplus1' in spi_forecasts_tplus1.csv. "
        "Re-run 03_stageB_spi_forecasts.py."
    )
p_obs_raw = df["prob_occ90_tplus1"].astype(float).values


# ---------------- Metrics function ----------------
def compute_block_metrics(label_name, y, p, note="raw"):
    prev = float(np.mean(y))
    brier = float(brier_score_loss(y, p))
    ece = float(expected_calibration_error(y, p, n_bins=10))
    slope, intercept = calib_slope_intercept(y, p)
    prauc = float(average_precision_score(y, p))
    return {
        "label_type": label_name if note == "raw" else f"{label_name}_{note}",
        "N": int(len(y)),
        "Prevalence": prev,
        "Brier": brier,
        "ECE": ece,
        "CalSlope": slope,
        "CalIntercept": intercept,
        "PR_AUC": prauc,
    }


# ---------------- Compute metrics ----------------
rows = []

print("\n===============================================")
print("Compute probability metrics (proxy vs observed)")
print("===============================================")

# Proxy block
m_proxy = compute_block_metrics("spi>thr_proxy", y_proxy, p_proxy, note="raw")
print(
    f"[proxy_threshold({df['spi_alert_threshold'].iloc[0]:.3f})] "
    f"Brier={m_proxy['Brier']:.4f}  ECE={m_proxy['ECE']:.4f}  "
    f"CalSlope={m_proxy['CalSlope']:.3f}  CalIntercept={m_proxy['CalIntercept']:.3f}  "
    f"PR-AUC={m_proxy['PR_AUC']:.3f}  Prev={m_proxy['Prevalence']:.3f}"
)
rows.append(m_proxy)

# Observed (raw)
m_obs_raw = compute_block_metrics("occ>=0.90_observed", y_obs, p_obs_raw, note="raw")
print(
    f"[observed_occ>=0.90] Brier={m_obs_raw['Brier']:.4f}  ECE={m_obs_raw['ECE']:.4f}  "
    f"CalSlope={m_obs_raw['CalSlope']:.3f}  CalIntercept={m_obs_raw['CalIntercept']:.3f}  "
    f"PR-AUC={m_obs_raw['PR_AUC']:.3f}  Prev={m_obs_raw['Prevalence']:.3f}"
)
rows.append(m_obs_raw)

# Observed (calibrated: Platt & Isotonic; cross-validated)
p_obs_platt = cv_calibrate_platt(y_obs, p_obs_raw, n_splits=5, seed=42)
m_obs_platt = compute_block_metrics(
    "occ>=0.90_observed", y_obs, p_obs_platt, note="calibrated_platt"
)
rows.append(m_obs_platt)

p_obs_iso = cv_calibrate_isotonic(y_obs, p_obs_raw, n_splits=5, seed=42)
m_obs_iso = compute_block_metrics(
    "occ>=0.90_observed", y_obs, p_obs_iso, note="calibrated_isotonic"
)
rows.append(m_obs_iso)

# Print calibrated summary
print(
    f"[observed_calibrated_platt] Brier={m_obs_platt['Brier']:.4f}  "
    f"ECE={m_obs_platt['ECE']:.4f}  CalSlope={m_obs_platt['CalSlope']:.3f}  "
    f"CalIntercept={m_obs_platt['CalIntercept']:.3f}  PR-AUC={m_obs_platt['PR_AUC']:.3f}"
)
print(
    f"[observed_calibrated_isotonic] Brier={m_obs_iso['Brier']:.4f}  "
    f"ECE={m_obs_iso['ECE']:.4f}  CalSlope={m_obs_iso['CalSlope']:.3f}  "
    f"CalIntercept={m_obs_iso['CalIntercept']:.3f}  PR-AUC={m_obs_iso['PR_AUC']:.3f}"
)

# ---------------- Reliability diagram ----------------
print("\n==========================")
print("Reliability diagram (both)")
print("==========================")
plt.figure(figsize=(6, 5))

# Observed: raw & calibrated
for name, probs, style in [
    ("Observed (raw)", p_obs_raw, dict(ls="-", lw=1.6)),
    ("Observed (Platt CV)", p_obs_platt, dict(ls="--", lw=1.6)),
    ("Observed (Isotonic CV)", p_obs_iso, dict(ls=":", lw=1.8)),
]:
    mids, mean_pred, mean_obs, n = reliability_points(y_obs, probs, n_bins=10)
    plt.plot(mean_pred, mean_obs, label=name, **style)

# Proxy (informative line; optional)
mids, mean_pred, mean_obs, n = reliability_points(y_proxy, p_proxy, n_bins=10)
plt.plot(mean_pred, mean_obs, ls="-.", lw=1.2, label="Proxy (spi>thr)")

# Diagonal
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.xlabel("Predicted probability")
plt.ylabel("Observed frequency")
plt.title("Reliability diagram")
plt.legend()
plt.tight_layout()
plt.savefig(P_REL, bbox_inches="tight")
plt.close()
print(f"Saved reliability diagram → {P_REL}")

# ---------------- Precision–Recall curves ----------------
print("\n==============================")
print("Precision–Recall curves (both)")
print("==============================")
plt.figure(figsize=(6, 5))
for name, probs, style in [
    ("Observed (raw)", p_obs_raw, dict(ls="-", lw=1.8)),
    ("Observed (Platt CV)", p_obs_platt, dict(ls="--", lw=1.8)),
    ("Observed (Isotonic CV)", p_obs_iso, dict(ls=":", lw=2.0)),
]:
    prec, rec, thr = precision_recall_curve(y_obs, probs)
    ap = average_precision_score(y_obs, probs)
    plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})", **style)

# Baseline prevalence
prev = float(np.mean(y_obs))
plt.hlines(
    prev, 0, 1, colors="gray", linestyles="--", linewidth=1, label=f"Prevalence={prev:.2f}"
)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall (observed outcome)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(P_PR, bbox_inches="tight")
plt.close()
print(f"Saved PR curve → {P_PR}")

# ---------------- Alert-day counts across thresholds (observed block) ----
print("\n=========================================")
print("Alert-day counts by probability threshold")
print("=========================================")
thresholds = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
rows_alert = []
df_alert = df[["organisation_code", "forecast_date"]].copy()
df_alert["prob"] = p_obs_raw
for thr in thresholds:
    tmp = df_alert.assign(flag=lambda x: (x["prob"] >= thr).astype(int))
    by_day = tmp.groupby("forecast_date", as_index=False).agg(
        n_flagged=("flag", "sum"),
        n_providers=("organisation_code", "nuniqu
::contentReference[oaicite:0]{index=0}
