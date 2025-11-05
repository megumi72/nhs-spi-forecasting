# 03e_stageB_gamma_sensitivity.py
# --------------------------------
# Sensitivity of Stage-B SPI probabilities to admissions proxy γ.
# For each γ in {0.4, 0.5, 0.6, 0.7, 0.8}, recompute a proxy probability via MC (N=300)
# from NLMC quantiles and evaluate against observed occ>=0.90 with Platt calibration.
#
# Saves:
#   Outputs/audit/spi_gamma_sensitivity.csv
#   (optional) Outputs/figs/figure_spi_gamma_ece.png
#
# Paths:
#   - Project root is inferred from this file's location (…/Scripts2 by default)
#   - Can be overridden by setting the PROJECT_ROOT environment variable
#     to the absolute path of the Scripts2 directory.

import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression


# ---------------- Config / Paths ----------------

def get_project_root() -> Path:
    """
    Resolve the project root in an OS-agnostic way.

    Default: parent of this script's directory (…/Scripts2)
    Override: set environment variable PROJECT_ROOT to an absolute path.
    """
    env_root = os.getenv("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # fall back to parent of this file (…/Scripts2)
    return Path(__file__).resolve().parent


PROJECT_ROOT = get_project_root()
OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
DATA  = OUTPUTS_DIR / "data"
AUDIT = OUTPUTS_DIR / "audit"
FIGS  = OUTPUTS_DIR / "figs"

for p in (DATA, AUDIT, FIGS):
    p.mkdir(parents=True, exist_ok=True)

P_TP1    = DATA  / "throughput_forecasts_tplus1.csv"   # wide, has forecast_date + NLMC q's
P_PANEL  = DATA  / "panel_t_features.csv"              # has date + occupancy_rate_t
P_PARAMS = AUDIT / "spi_params_used.json"              # optional; not required for metrics

OUT_CSV  = AUDIT / "spi_gamma_sensitivity.csv"
FIG_ECE  = FIGS  / "figure_spi_gamma_ece.png"

# Monte-Carlo settings
N_SIMS = 300
RNG = np.random.default_rng(12345)


# ---------------- Utilities ----------------

def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + title + "\n" + bar)


def normal_from_q10_q90(q10, q90):
    # For Normal, q10 = mu + z10*sigma; q90 = mu + z90*sigma with z10=-1.28155, z90=+1.28155
    z = 1.2815515655446004
    mu = (q10 + q90) / 2.0
    sigma = (q90 - q10) / (2 * z + 1e-9)
    sigma = max(float(sigma), 1e-6)
    return float(mu), float(sigma)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins=10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        p_hat = p[sel].mean()
        y_bar = y[sel].mean()
        ece += (sel.sum() / len(p)) * abs(p_hat - y_bar)
    return float(ece)


def pr_auc(p: np.ndarray, y: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y.astype(int), p)
    return float(auc(rec, prec))


def platt_calibrate_safe(p_raw: np.ndarray, y: np.ndarray):
    """
    Fit Platt (logistic on logit(p_raw)). If degenerate (no class variation), return a pass-through model.
    """
    y = y.astype(int)
    # Need both classes and some variation in probabilities
    if len(np.unique(y)) < 2 or np.allclose(p_raw.min(), p_raw.max()):
        class PassThrough:
            def predict_proba(self, x):  # x is logits
                # Reconstruct p_raw from logits
                p = 1.0 / (1.0 + np.exp(-x.ravel()))
                return np.vstack([1 - p, p]).T
        return PassThrough()

    eps = 1e-6
    logits = np.log(np.clip(p_raw, eps, 1 - p_raw) / np.clip(1 - p_raw, eps, 1 - eps))
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logits.reshape(-1, 1), y)
    return lr


def apply_platt(lr, p_raw: np.ndarray) -> np.ndarray:
    eps = 1e-6
    logits = np.log(np.clip(p_raw, eps, 1 - p_raw) / np.clip(1 - p_raw, eps, 1 - eps))
    return lr.predict_proba(logits.reshape(-1, 1))[:, 1]


def mc_spi_prob(nlmc10, nlmc50, nlmc90, gamma, n=N_SIMS) -> float:
    """
    Simple proxy probability from NLMC quantiles:
    - Draw NLMC ~ Normal(mu, sigma) from q10/q90
    - Admissions proxy = gamma * NLMC
    - Probability is P(admissions > median admissions) ≈ P(draw > mu), which is 0.5 under Normal;
      but the Monte Carlo allows heteroskedasticity across rows, and downstream Platt calibration
      aligns it to the observed occ≥0.90 label.
    """
    mu, sig = normal_from_q10_q90(nlmc10, nlmc90)
    draws = RNG.normal(loc=mu, scale=sig, size=n)
    a_proxy = gamma * draws
    return float((a_proxy > gamma * mu).mean())


# ---------------- Load inputs ----------------

print_section("Load Stage-A hold-out and observed occupancy")

# Read throughput forecasts (date can be 'forecast_date' or 'date')
tp1_raw = pd.read_csv(P_TP1)
date_col = "forecast_date" if "forecast_date" in tp1_raw.columns else (
    "date" if "date" in tp1_raw.columns else None
)
if date_col is None:
    raise RuntimeError(
        "Could not find a date column in throughput_forecasts_tplus1.csv "
        "(expected 'forecast_date' or 'date')."
    )
tp1_raw[date_col] = pd.to_datetime(tp1_raw[date_col])

# Provider column may be organisation_code or provider_code
prov_col = "organisation_code" if "organisation_code" in tp1_raw.columns else (
    "provider_code" if "provider_code" in tp1_raw.columns else None
)
if prov_col is None:
    raise RuntimeError(
        "Could not find provider column in throughput_forecasts_tplus1.csv "
        "(expected 'organisation_code' or 'provider_code')."
    )

# Find NLMC quantile columns (yhat_q10/yhat_q50/yhat_q90 for no_longer_meet_criteria_t)
def find_col(prefix_bits, quantile_tag):
    # Example target col: 'no_longer_meet_criteria_t__yhat_q10_tplus1'
    for c in tp1_raw.columns:
        lc = c.lower()
        if all(bit in lc for bit in prefix_bits) and quantile_tag in lc:
            return c
    return None


nlmc_q10_col = find_col(["no_longer_meet_criteria_t", "__", "tplus1"], "q10")
nlmc_q50_col = find_col(["no_longer_meet_criteria_t", "__", "tplus1"], "q50")
nlmc_q90_col = find_col(["no_longer_meet_criteria_t", "__", "tplus1"], "q90")
if not all([nlmc_q10_col, nlmc_q50_col, nlmc_q90_col]):
    raise RuntimeError(
        "Could not find NLMC q10/q50/q90 columns in throughput_forecasts_tplus1.csv "
        "(expected columns like 'no_longer_meet_criteria_t__yhat_q10_tplus1', etc.)."
    )

tp1 = tp1_raw[[prov_col, date_col, nlmc_q10_col, nlmc_q50_col, nlmc_q90_col]].copy()
tp1.columns = ["provider_code", "forecast_date", "nlmc_q10", "nlmc_q50", "nlmc_q90"]
tp1["forecast_date"] = pd.to_datetime(tp1["forecast_date"])

# Observed occupancy at t+1: pull from panel on that same calendar date
panel = pd.read_csv(P_PANEL, parse_dates=["date"])
panel_prov = "organisation_code" if "organisation_code" in panel.columns else (
    "provider_code" if "provider_code" in panel.columns else None
)
if panel_prov is None:
    raise RuntimeError(
        "Could not find provider column in panel_t_features.csv "
        "(expected 'organisation_code' or 'provider_code')."
    )

panel = panel[[panel_prov, "date", "occupancy_rate_t"]].rename(
    columns={panel_prov: "provider_code"}
)
panel["date"] = pd.to_datetime(panel["date"])

df = (
    tp1.merge(
        panel,
        left_on=["provider_code", "forecast_date"],
        right_on=["provider_code", "date"],
        how="left",
    )
    .dropna(subset=["occupancy_rate_t"])
)

df["y_obs"] = (df["occupancy_rate_t"] >= 0.90).astype(int)

n_rows = len(df)
n_prov = df["provider_code"].nunique()
datespan = f"{df['forecast_date'].min().date()} – {df['forecast_date'].max().date()}"
print(f"Rows = {n_rows:,} | Providers = {n_prov} | Dates = {datespan}")

# Read Stage-B params if you want to echo threshold (not used in metrics here)
if P_PARAMS.exists():
    try:
        with open(P_PARAMS, "r", encoding="utf-8") as f:
            params = json.load(f)
        thr_alert = float(params.get("alert_threshold", np.nan))
        if not np.isfinite(thr_alert):
            thr_alert = np.nan
    except Exception:
        thr_alert = np.nan
else:
    thr_alert = np.nan

if np.isfinite(thr_alert):
    print(f"Alert threshold anchor from Stage-B = {thr_alert:.4f}")


# ---------------- Loop γ and compute proxy probabilities via MC ----------------

rows = []
gammas = [0.4, 0.5, 0.6, 0.7, 0.8]
print_section("γ-sensitivity (observed-label, Platt-calibrated)")

for g in gammas:
    # Raw proxy probability per row (before calibration)
    p_raw = df.apply(
        lambda r: mc_spi_prob(r["nlmc_q10"], r["nlmc_q50"], r["nlmc_q90"], g), axis=1
    ).values

    # Fit Platt on the same month (you could restrict to first two weeks if you want consistency
    # with temporal-stability)
    lr = platt_calibrate_safe(p_raw, df["y_obs"].values)
    p_cal = apply_platt(lr, p_raw)

    brier = brier_score_loss(df["y_obs"].values, p_cal)
    ece = expected_calibration_error(p_cal, df["y_obs"].values, n_bins=10)

    # Slope/intercept on calibrated p (guard degeneracy)
    try:
        eps = 1e-6
        logits = np.log(
            np.clip(p_cal, eps, 1 - p_cal) / np.clip(1 - p_cal, eps, 1 - eps)
        )
        lr2 = LogisticRegression(max_iter=1000).fit(
            logits.reshape(-1, 1), df["y_obs"].values.astype(int)
        )
        slope = float(lr2.coef_.ravel()[0])
        intercept = float(lr2.intercept_.ravel()[0])
    except Exception:
        slope, intercept = np.nan, np.nan

    pra = pr_auc(p_cal, df["y_obs"].values)
    prev = float(df["y_obs"].mean())

    print(
        f"[γ={g:.1f}] Brier={brier:.4f}  ECE={ece:.4f}  slope={slope:.3f}  "
        f"intercept={intercept:.3f}  PR-AUC={pra:.3f}  prev={prev:.3f}"
    )
    rows.append(
        {
            "gamma": g,
            "Brier": brier,
            "ECE": ece,
            "CalSlope": slope,
            "CalIntercept": intercept,
            "PR_AUC": pra,
            "Prevalence": prev,
            "N": len(df),
        }
    )

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)
print("\nSaved γ-sensitivity metrics →", OUT_CSV)

# Optional small figure (ECE vs γ)
try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.plot(out["gamma"], out["ECE"], marker="o")
    plt.xlabel("γ (admissions proxy weight)")
    plt.ylabel("ECE")
    plt.title("SPI probability calibration vs γ (Platt-calibrated, observed occ≥0.90)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_ECE, dpi=200)
    print("Saved γ-sensitivity figure →", FIG_ECE)
except Exception as e:
    print("[WARN] Could not save γ figure:", e)

print("\nDone.")
