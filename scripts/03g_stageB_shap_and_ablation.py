# -*- coding: utf-8 -*-
"""
03g_stageB_shap_and_ablation.py
Adds SHAP & ablation artefacts for Stage-B interpretability.

Author: 
Repro: fixed seeds; deterministic scikit-learn models.

Configuration:
- PROJECT_ROOT taken from the environment variable PROJECT_ROOT if set,
  otherwise defaults to the parent of this script's parent directory.
- Outputs are expected under: <PROJECT_ROOT>/Scripts2/Outputs
  * data:  <PROJECT_ROOT>/Scripts2/Outputs/data
  * audit: <PROJECT_ROOT>/Scripts2/Outputs/audit
  * figs:  <PROJECT_ROOT>/Scripts2/Outputs/figs

Inputs (searched under OUTPUTS_DATA_DIR):
- spi_forecasts_tplus1.csv  (from 03_stageB_spi_forecasts.py) [expected]
- one of:
    - a panel/features file (e.g., panel_* .csv, *_features*.csv) with as-of
      features used by Stage-B
    - otherwise, we fall back to minimal features inside spi_forecasts_tplus1.csv
      if present

Outputs:
- Figures (TIFF):
    Outputs/figs/figure_spi_shap_summary.tiff
    Outputs/figs/figure_spi_shap_bar.tiff
- CSV/Parquet:
    Outputs/audit/ablation_metrics.csv
    Outputs/audit/shap_top_features.csv
    Outputs/audit/shap_raw_values_sample.parquet (or .csv if parquet not available)
    Outputs/audit/ablation_na_coverage_<variant>.csv
- Log:
    Prints concise progress and NA-coverage; exits gracefully if required inputs
    are missing.
"""

import os
import re
import sys
import math
import random
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

# ML / plots
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import shap
import matplotlib.pyplot as plt

# --------------------------
# Paths (OS-agnostic)
# --------------------------
# PROJECT_ROOT:
# - if PROJECT_ROOT env var is set, use that
# - otherwise, assume this file lives in <PROJECT_ROOT>/Scripts2 and go up one level
PROJECT_ROOT = Path(
    os.getenv("PROJECT_ROOT", Path(__file__).resolve().parent.parent)
).resolve()

SCRIPTS_DIR = PROJECT_ROOT / "Scripts2"
OUTPUTS_DIR = SCRIPTS_DIR / "Outputs"
OUTPUTS_DATA_DIR = OUTPUTS_DIR / "data"
OUTPUTS_AUDIT_DIR = OUTPUTS_DIR / "audit"
OUTPUTS_FIGS_DIR = OUTPUTS_DIR / "figs"

OUTPUTS_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_FIGS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------
# Config
# --------------------------
RANDOM_SEED = 12345
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

warnings.filterwarnings("ignore", category=FutureWarning)

# Availability threshold for keeping a feature (0..1)
AVAIL_THRESH = 0.85

# Hold-out window (used for consistency with Stage-B reporting)
HOLD_START = pd.Timestamp("2025-09-04")
HOLD_END = pd.Timestamp("2025-09-30")


# --------------------------
# Helpers
# --------------------------
def find_first(path_glob_list):
    """Return the first existing file matching any glob pattern in the list."""
    for g in path_glob_list:
        hits = glob(str(g))
        if hits:
            return hits[0]
    return None


def coerce_datetime_series(s: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return pd.to_datetime(s.astype(str), errors="coerce")


def _standardize_provider_date(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure columns: provider_id, date; try to infer from common alternatives."""
    # provider id candidates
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
    date_aliases = ["date", "tplus1_date", "t1_date", "dt", "Day", "day", "Date"]

    prov_col = next((c for c in prov_aliases if c in df.columns), None)
    date_col = next((c for c in date_aliases if c in df.columns), None)

    if prov_col is not None and prov_col != "provider_id":
        df = df.rename(columns={prov_col: "provider_id"})
    if date_col is not None and date_col != "date":
        df = df.rename(columns={date_col: "date"})

    if "provider_id" not in df.columns:
        # very generic fallback
        like_codes = [c for c in df.columns if "code" in c.lower() or "provider" in c.lower()]
        if like_codes:
            df = df.rename(columns={like_codes[0]: "provider_id"})
    if "date" in df.columns:
        df["date"] = coerce_datetime_series(df["date"])

    return df


def _infer_spi_p50(df: pd.DataFrame) -> pd.DataFrame:
    """Unify/derive spi_p50 from many aliases; if missing but q02/q97 exist, approximate."""
    if "spi_p50" in df.columns:
        return df

    # direct candidates: common medians
    median_aliases = [
        "SPI_p50",
        "spi50",
        "spi_median",
        "spi_q50",
        "SPI_median",
        "spi_hat50",
        "spi_hat50_tplus1",
        "SPI_hat50",
        "SPI_hat50_tplus1",
        "spi_p50_tplus1",
        "spi_q50_tplus1",
        "spiMedian",
        "median_spi",
    ]
    for a in median_aliases:
        if a in df.columns:
            df = df.rename(columns={a: "spi_p50"})
            return df

    # pattern-based median candidate
    pattern_cols = [c for c in df.columns if re.search(r"spi.*(q50|50)", c, re.I)]
    if pattern_cols:
        df = df.rename(columns={pattern_cols[0]: "spi_p50"})
        return df

    # derive from q02/q97 if available
    q02 = next((c for c in df.columns if re.search(r"spi.*(q02|02)", c, re.I)), None)
    q97 = next((c for c in df.columns if re.search(r"spi.*(q97|97)", c, re.I)), None)
    if q02 and q97:
        df["spi_p50"] = (
            pd.to_numeric(df[q02], errors="coerce")
            + pd.to_numeric(df[q97], errors="coerce")
        ) / 2.0
        print(
            "[WARN] spi_p50 not found; approximated as (q02+q97)/2 based on available "
            "SPI quantiles."
        )
        return df

    # last resort: generic 'spi' numeric column
    spi_like = [c for c in df.columns if c.lower().startswith("spi")]
    if spi_like:
        df = df.rename(columns={spi_like[0]: "spi_p50"})
        print(f"[WARN] spi_p50 not found; fell back to '{spi_like[0]}' as median proxy.")
        return df

    return df  # caller will validate and error if still missing


def load_spi_forecasts():
    # Expected output from 03_stageB_spi_forecasts.py
    candidates = [
        OUTPUTS_DATA_DIR / "spi_forecasts_tplus1.csv",
        OUTPUTS_DATA_DIR / "*spi*forecast*.csv",
    ]
    f = find_first(candidates)
    if f is None:
        print(
            "[ERROR] Could not find spi_forecasts_tplus1.csv in Outputs/data. "
            "Run 03_stageB_spi_forecasts.py first."
        )
        return None

    df = pd.read_csv(f)
    df = _standardize_provider_date(df)
    df = _infer_spi_p50(df)

    required = ["date", "provider_id", "spi_p50"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[ERROR] spi_forecasts file missing required columns: {missing}")
        return None

    # Drop rows with missing keys/target
    df = df.dropna(subset=["date", "provider_id", "spi_p50"]).copy()
    return df


def load_features_panel():
    # Try to find a features/panel CSV created in Stage-A or panel build scripts
    candidates = [
        OUTPUTS_DATA_DIR / "panel_*features*.csv",
        OUTPUTS_DATA_DIR / "*features*.csv",
        OUTPUTS_DATA_DIR / "panel_*.csv",
        OUTPUTS_DATA_DIR / "*model_matrix*.csv",
    ]
    f = find_first(candidates)
    if f is None:
        return None
    df = pd.read_csv(f)
    df = _standardize_provider_date(df)
    if "date" not in df.columns or "provider_id" not in df.columns:
        return None
    return df


def left_join_features(spi_df, feat_df):
    if feat_df is None:
        # try to use features already in spi_df
        return spi_df, "spi_only"
    # select non-duplicating columns
    common = set(spi_df.columns).intersection(set(feat_df.columns))
    keep_feat_cols = [c for c in feat_df.columns if c not in common or c in ["date", "provider_id"]]
    merged = pd.merge(
        spi_df,
        feat_df[keep_feat_cols],
        on=["date", "provider_id"],
        how="left",
    )
    return merged, "merged"


def infer_feature_groups(df):
    """
    Heuristically assign features to:
      - throughput features
      - calendar features
      - occupancy/denominator features

    Any other numeric columns may be included in 'other'.
    We also EXCLUDE any columns that look like SPI outputs or probabilities
    (leakage guard).
    """
    # hard exclusions by exact name
    non_features = set(
        [
            "date",
            "provider_id",
            "spi_p50",
            "label_occ_ge_90",
            # Stage-B probability columns we don't want as features:
            "prob_occ_ge_90_raw",
            "prob_occ_ge_90_calib",
            "prob_occ_ge_90",
            "prob_spi_exceeds_thr",
            "prob_spi_exceed",
            "prob_exceed",
            "prob",
        ]
    )
    # pattern exclusions (leakage guard)
    # - anything referencing spi, spi_hat, prob_spi
    # - anything ending with _tplus1 (typical output names)
    EXCLUDE_PATTERNS = re.compile(r"(?:^|_)spi(?:_|$)|spi_hat|prob_spi|prob.*spi|_tplus1$", re.I)

    # group regex
    regex_throughput = re.compile(r"(discharg|nlmc|throughput|adm|admit|flow)", re.I)
    regex_calendar = re.compile(r"(weekday|dow|month|is_bank_holiday|bankholiday|bh|holiday)", re.I)
    regex_occupancy = re.compile(
        r"(occup|available_beds|denom|turnover|bed|kh03|occupied_beds)", re.I
    )

    feature_cols = []
    for c in df.columns:
        if c in non_features:
            continue
        cname = c.lower()
        # exclude any SPI-derived / probability / output-ish columns
        if EXCLUDE_PATTERNS.search(cname):
            continue
        # numeric only
        if pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    groups = {"throughput": [], "calendar": [], "occupancy": [], "other": []}
    for c in feature_cols:
        cname = c.lower()
        if re.search(regex_throughput, cname):
            groups["throughput"].append(c)
        elif re.search(regex_calendar, cname):
            groups["calendar"].append(c)
        elif re.search(regex_occupancy, cname):
            groups["occupancy"].append(c)
        else:
            groups["other"].append(c)

    return groups


def build_variant_features(groups, variant):
    """
    Variants:
      - throughput_only
      - throughput_calendar
      - no_occupancy
      - full
    """
    if variant == "throughput_only":
        return groups["throughput"]
    if variant == "throughput_calendar":
        return groups["throughput"] + groups["calendar"]
    if variant == "no_occupancy":
        return groups["throughput"] + groups["calendar"] + groups["other"]
    if variant == "full":
        return groups["throughput"] + groups["calendar"] + groups["occupancy"] + groups["other"]
    raise ValueError("Unknown variant")


def na_coverage_table(df: pd.DataFrame, cols: list, denom_rows: int) -> pd.DataFrame:
    recs = []
    for c in cols:
        s = df[c]
        avail = float(s.notna().sum()) / float(max(denom_rows, 1))
        recs.append(
            {
                "feature": c,
                "available_frac": avail,
                "available_count": int(s.notna().sum()),
                "total_rows": int(denom_rows),
            }
        )
    cov = pd.DataFrame(recs).sort_values("available_frac", ascending=False)
    return cov


def apply_availability_filter(df: pd.DataFrame, feat_cols: list, denom_rows: int, variant_name: str) -> list:
    """Print NA coverage, write CSV, and return kept features after availability filter."""
    if not feat_cols:
        return []

    cov = na_coverage_table(df, feat_cols, denom_rows)
    # write csv
    cov_path = OUTPUTS_AUDIT_DIR / f"ablation_na_coverage_{variant_name}.csv"
    cov.to_csv(cov_path, index=False)

    # print top-5 to console
    print(f"[INFO] NA coverage (top-5 by availability) for '{variant_name}':")
    top = cov.head(5)
    for _, r in top.iterrows():
        print(
            f"  {r['feature']}: avail={r['available_frac']:.3f} "
            f"({int(r['available_count'])}/{int(r['total_rows'])})"
        )

    # filter by threshold
    kept = cov[cov["available_frac"] >= AVAIL_THRESH]["feature"].tolist()
    return kept


def impute_by_provider_then_global(df: pd.DataFrame, feat_cols: list) -> pd.DataFrame:
    """Impute NAs: provider-median, then global-median per feature."""
    if not feat_cols:
        return df
    # provider medians
    by_prov = df.groupby("provider_id")[feat_cols].transform("median")
    df[feat_cols] = df[feat_cols].where(df[feat_cols].notna(), by_prov)
    # global medians
    global_meds = df[feat_cols].median(numeric_only=True).to_dict()
    for c in feat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(global_meds.get(c, 0.0))
    return df


def fit_gbr(X, y):
    gbr = GradientBoostingRegressor(
        random_state=RANDOM_SEED,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
    )
    gbr.fit(X, y)
    return gbr


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def time_order_split(df: pd.DataFrame, date_col="date", min_train_days=14, test_days=7):
    """Expanding-ish split based on unique dates (works well on a month-long hold-out)."""
    dsorted = df.sort_values(date_col).reset_index(drop=True)
    udates = dsorted[date_col].drop_duplicates().sort_values().tolist()
    if len(udates) < (min_train_days + test_days):
        cutoff = int(len(udates) * 0.8)
    else:
        cutoff = min_train_days
        if len(udates) - cutoff < test_days:
            cutoff = len(udates) - test_days
    train_dates = set(udates[:cutoff])
    test_dates = set(udates[cutoff:])
    train = dsorted[dsorted[date_col].isin(train_dates)].copy()
    test = dsorted[dsorted[date_col].isin(test_dates)].copy()
    return train, test


# --------------------------
# Main
# --------------------------
def main():
    print("[INFO] 03g_stageB_shap_and_ablation.py starting…")

    spi = load_spi_forecasts()
    if spi is None:
        sys.exit(1)

    feat = load_features_panel()
    merged, how = left_join_features(spi, feat)
    print(f"[INFO] Feature source: {how}. Rows: {len(merged):,}")

    # Keep hold-out window if present, else keep all
    if "date" in merged.columns:
        mask = (merged["date"] >= HOLD_START) & (merged["date"] <= HOLD_END)
        hold_df = merged.loc[mask].copy()
        if hold_df.empty:
            hold_df = merged.copy()
            print("[WARN] Expected hold-out window not found; using all available rows.")
    else:
        hold_df = merged.copy()

    # Target (median SPI)
    if "spi_p50" not in hold_df.columns:
        print("[ERROR] spi_p50 not found after merge. Cannot run interpretability ablation.")
        sys.exit(1)

    # Infer groups with leakage guard
    groups = infer_feature_groups(hold_df)
    print(
        "[INFO] Feature groups:\n"
        f"  throughput: {len(groups['throughput'])}\n"
        f"  calendar:   {len(groups['calendar'])}\n"
        f"  occupancy:  {len(groups['occupancy'])}\n"
        f"  other:      {len(groups['other'])}"
    )

    variants = ["full", "throughput_calendar", "no_occupancy", "throughput_only"]
    ablation_rows = []
    variant_results = {}  # to hold metrics and trained model for SHAP fallback

    # Denominator for availability is the number of rows prior to dropping for NA
    denom_rows = len(hold_df)

    for variant in variants:
        base_cols = build_variant_features(groups, variant)
        if not base_cols:
            print(f"[WARN] Variant '{variant}' has no features; skipping.")
            continue

        # Print coverage + write CSV; keep only features meeting availability threshold
        kept_cols = apply_availability_filter(
            hold_df, base_cols, denom_rows, variant_name=variant
        )
        if not kept_cols:
            print(
                f"[WARN] Variant '{variant}' has no features after availability filter "
                f"(≥{AVAIL_THRESH:.2f}); skipping."
            )
            continue

        # Impute missing values for the kept features
        work_df = hold_df[["date", "provider_id", "spi_p50"] + kept_cols].copy()
        work_df = impute_by_provider_then_global(work_df, kept_cols)

        # Split (time-aware) and fit
        train, test = time_order_split(
            work_df, date_col="date", min_train_days=14, test_days=7
        )
        if train.empty or test.empty:
            print(
                f"[WARN] Variant '{variant}' has empty train/test after split; skipping."
            )
            continue

        X_train = train[kept_cols].values
        y_train = train["spi_p50"].values
        X_test = test[kept_cols].values
        y_test = test["spi_p50"].values

        model = fit_gbr(X_train, y_train)
        y_pred = model.predict(X_test)
        m = regression_metrics(y_test, y_pred)
        m["variant"] = variant
        m["n_train"] = len(train)
        m["n_test"] = len(test)
        m["n_features"] = len(kept_cols)
        m["kept_features"] = kept_cols
        ablation_rows.append(m)
        variant_results[variant] = {
            "metrics": m,
            "model": model,
            "kept_cols": kept_cols,
            "X_test": X_test,
        }

    # Write ablation metrics
    if ablation_rows:
        ablation_df = pd.DataFrame(ablation_rows)
        ablation_df = ablation_df[
            ["variant", "n_train", "n_test", "n_features", "MAE", "RMSE", "R2"]
        ]
        ablation_path = OUTPUTS_AUDIT_DIR / "ablation_metrics.csv"
        ablation_df.to_csv(ablation_path, index=False)
        print(f"[INFO] Ablation metrics written: {ablation_path}")
    else:
        print(
            "[WARN] No ablation rows were produced (likely no features survived "
            "availability or split)."
        )
        print("[INFO] Done 03g_stageB_shap_and_ablation.py")
        return

    # --------------------------
    # SHAP: prefer 'full', else fall back to best R2 variant
    # --------------------------
    shap_variant = (
        "full"
        if "full" in variant_results
        else max(variant_results.items(), key=lambda kv: kv[1]["metrics"]["R2"])[0]
    )

    vr = variant_results[shap_variant]
    model = vr["model"]
    kept_cols = vr["kept_cols"]
    X_test = vr["X_test"]

    try:
        explainer = shap.TreeExplainer(model)
        # Sample to speed up / reduce file size
        if len(X_test) > 2000:
            idx = np.random.choice(len(X_test), size=2000, replace=False)
            X_sample = X_test[idx]
        else:
            X_sample = X_test

        shap_values = explainer.shap_values(X_sample)

        # Compute mean |SHAP| table
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        shap_tbl = (
            pd.DataFrame(
                {
                    "feature": kept_cols,
                    "mean_abs_shap": mean_abs,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
        )

        shap_tbl.to_csv(OUTPUTS_AUDIT_DIR / "shap_top_features.csv", index=False)

        # Log top-10 to console
        print(
            f"[INFO] SHAP variant used: '{shap_variant}' "
            f"(R2={vr['metrics']['R2']:.3f}, n_features={len(kept_cols)})"
        )
        print("[INFO] Top-10 features by mean |SHAP|:")
        for _, row in shap_tbl.head(10).iterrows():
            print(f"  {row['feature']}: {row['mean_abs_shap']:.6f}")

        # Save a tiny raw sample (optional)
        shap_df = pd.DataFrame(shap_values, columns=kept_cols).head(1000)
        try:
            import pyarrow  # noqa: F401

            shap_df.to_parquet(
                OUTPUTS_AUDIT_DIR / "shap_raw_values_sample.parquet", index=False
            )
        except Exception:
            shap_df.to_csv(
                OUTPUTS_AUDIT_DIR / "shap_raw_values_sample.csv", index=False
            )

        # Plots (TIFF)
        shap.summary_plot(
            shap_values,
            features=X_sample,
            feature_names=kept_cols,
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(
            OUTPUTS_FIGS_DIR / "figure_spi_shap_summary.tiff",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        shap.summary_plot(
            shap_values,
            features=X_sample,
            feature_names=kept_cols,
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(
            OUTPUTS_FIGS_DIR / "figure_spi_shap_bar.tiff",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        print(
            "[INFO] SHAP outputs written: "
            "figure_spi_shap_summary.tiff, figure_spi_shap_bar.tiff, shap_top_features.csv"
        )
    except Exception as e:
        print(f"[WARN] SHAP computation failed: {e}")

    print("[INFO] Done 03g_stageB_shap_and_ablation.py")


if __name__ == "__main__":
    main()
