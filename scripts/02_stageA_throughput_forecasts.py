# 02_stageA_throughput_forecasts.py
# ---------------------------------
# Stage-A: forecast t+1 throughput components from leak-free t-only features.
#
# Inputs :
#   <PROJECT_ROOT>/Scripts2/Outputs/data/panel_t_features.csv
#   (from 01_b panel_build_t_plus_1.py)
#
# Outputs:
#   <PROJECT_ROOT>/Scripts2/Outputs/audit/
#       - stageA_cv_metrics_*.csv
#       - stageA_cv_metrics_summary_*.csv
#       - stageA_cv_metrics_summary_ALL.csv
#       - stageA_holdout_metrics_*.csv
#       - stageA_holdout_metrics_ALL.csv
#   <PROJECT_ROOT>/Scripts2/Outputs/data/
#       - stageA_cv_preds_*.csv
#       - stageA_holdout_preds_*.csv
#       - throughput_forecasts_tplus1.csv
#
# Project root can be overridden by setting the SPI_PROJECT_ROOT
# environment variable to the path of the repository root.

import os
from pathlib import Path
from typing import List, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------- Configuration -----------------------------

SEED = 42
np.random.seed(SEED)

# Resolve project root in an OS-agnostic way
_PROJECT_ROOT_ENV = os.getenv("SPI_PROJECT_ROOT")
if _PROJECT_ROOT_ENV:
    PROJECT_ROOT = Path(_PROJECT_ROOT_ENV).expanduser().resolve()
else:
    # Assume this file lives in <PROJECT_ROOT>/Scripts2/
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = PROJECT_ROOT / "Scripts2"
OUTPUTS_DIR = SCRIPTS_DIR / "Outputs"

OUT_DIR_DATA = OUTPUTS_DIR / "data"
OUT_DIR_AUDIT = OUTPUTS_DIR / "audit"
OUT_DIR_FIGS = OUTPUTS_DIR / "figs"

IN_PANEL = OUT_DIR_DATA / "panel_t_features.csv"

for p in [OUT_DIR_DATA, OUT_DIR_AUDIT, OUT_DIR_FIGS]:
    p.mkdir(parents=True, exist_ok=True)

# Which throughput series to forecast (t -> t+1).
TARGETS_T = [
    "patients_discharged_t",
    "no_longer_meet_criteria_t",
    # "remaining_no_longer_meet_criteria_t",
]

# CV & Holdout
N_FOLDS = 5
HOLDOUT_DAYS = 28  # last 28 days as untouched hold-out
MIN_FOLD_TEST_DAYS = 7  # minimum test window size in days for each fold

# Columns
ID_COLS = ["organisation_code", "date"]
DROP_COLS = [
    "effective_snapshot_date",
    "sector",
]

# ----------------------------- Utilities ---------------------------------


def rmse(y_true, y_pred):
    return float(np.sqrt(((y_true - y_pred) ** 2).mean()))


def smape(y_true, y_pred, eps=1e-8):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return float(np.mean(np.abs(y_true - y_pred) / (denom + eps)) * 100)


def mase(y_true, y_pred, y_seasonal_naive):
    mae_model = float(np.mean(np.abs(y_true - y_pred)))
    mae_base = float(np.mean(np.abs(y_true - y_seasonal_naive)))
    return float(mae_model / (mae_base + 1e-12))


def expanding_folds(
    sorted_dates: np.ndarray,
    n_folds: int,
    holdout_days: int,
    min_test_days: int = 7,
) -> Iterable[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Yield (train_end, test_start, test_end) for expanding-window CV,
    excluding the final holdout period. Robust to holdout_days == 0
    and short histories.
    """
    if holdout_days == 0:
        dates_cv = sorted_dates
    else:
        dates_cv = sorted_dates[:-holdout_days]

    dates_cv = np.array(dates_cv)
    if len(dates_cv) < (min_test_days + 7):
        raise ValueError(
            "Not enough dates for CV given holdout/min_test_days; "
            "reduce HOLDOUT_DAYS or folds."
        )

    test_len = max(min_test_days, int(np.ceil(len(dates_cv) / (n_folds + 1))))
    start_idx = test_len  # ensure at least one test segment with non-empty train

    folds = []
    while True:
        if start_idx >= len(dates_cv):
            break
        test_start_idx = start_idx
        test_end_idx = min(start_idx + test_len - 1, len(dates_cv) - 1)
        if test_end_idx <= test_start_idx:
            break
        train_end = pd.Timestamp(dates_cv[test_start_idx - 1])
        test_start = pd.Timestamp(dates_cv[test_start_idx])
        test_end = pd.Timestamp(dates_cv[test_end_idx])
        folds.append((train_end, test_start, test_end))
        start_idx = test_end_idx + 1
        if len(folds) >= n_folds:
            break

    if not folds:
        raise ValueError(
            "Unable to construct any CV folds. "
            "Try reducing N_FOLDS or HOLDOUT_DAYS."
        )
    return folds


def build_feature_matrix(df: pd.DataFrame, y_col_t: str):
    """
    Construct X (features at t) and y_target (y at t+1), per provider;
    drop rows lacking y_{t+1}. Adds simple baselines (persist/seasonal/
    trailing) for diagnostics and MASE denominator.
    """
    work = df.copy()

    # Target at t+1 aligned to row t
    work["y_target"] = work.groupby("organisation_code", observed=True)[y_col_t].shift(
        -1
    )

    # Baselines from t (<= t info)
    work["baseline_persist"] = work[y_col_t]

    # seasonal-naive weekly: y_{t+1} ~ y_{t-6}
    work["baseline_seasonal"] = work.groupby("organisation_code", observed=True)[
        y_col_t
    ].shift(6)

    # trailing mean (7-day up to t)
    ma7_col = f"{y_col_t}_ma7"
    if ma7_col in work.columns:
        work["baseline_trailing"] = work[ma7_col]
    else:
        work["baseline_trailing"] = (
            work.groupby("organisation_code", observed=True)[y_col_t]
            .transform(lambda s: s.rolling(7, min_periods=1).mean())
        )

    # Drop rows without y_{t+1}
    work = work.dropna(subset=["y_target"]).copy()

    # Build feature list: numeric, exclude IDs/targets/baselines/drop_cols
    numeric = work.select_dtypes(include=[np.number]).columns.tolist()
    block_exclude = set(
        ["y_target", "baseline_persist", "baseline_seasonal", "baseline_trailing"]
    )
    block_exclude |= set([y_col_t])
    block_exclude |= set(DROP_COLS)
    X_cols = [c for c in numeric if c not in block_exclude]

    # Remove columns that are entirely NaN or constant (zero variance)
    nunq = work[X_cols].nunique(dropna=True)
    good = nunq[nunq > 1].index.tolist()
    X_cols = [c for c in X_cols if c in good]

    X = work[X_cols].copy()
    y = work["y_target"].astype(float).copy()

    return work, X_cols, X, y


def point_model_pipeline_ridge():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("model", Ridge(alpha=1.0, random_state=SEED)),
        ]
    )


def point_model_pipeline_gbr():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model",
             GradientBoostingRegressor(
                 loss="squared_error",
                 learning_rate=0.05,
                 max_depth=3,
                 n_estimators=300,
                 random_state=SEED,
             )),
        ]
    )


def quantile_model_pipeline(quantile: float):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model",
             GradientBoostingRegressor(
                 loss="quantile",
                 alpha=quantile,
                 learning_rate=0.05,
                 max_depth=3,
                 n_estimators=300,
                 random_state=SEED,
             )),
        ]
    )


def _finite(a: np.ndarray) -> np.ndarray:
    """Return boolean mask for finite (non-NaN, non-inf) entries; handles None."""
    if a is None:
        return np.zeros(0, dtype=bool)
    a = np.asarray(a, dtype=float)
    return np.isfinite(a)


def evaluate_fold(
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    seasonal_naive_pred: np.ndarray,
) -> List[Dict]:
    """
    Compute metrics per model on rows where both y_true and model pred are finite.
    MASE is computed on rows where y_true, model pred, and seasonal_naive
    are all finite. If no valid rows for a metric, that metric is set to np.nan.
    """
    y_true = np.asarray(y_true, dtype=float)
    sea = np.asarray(seasonal_naive_pred, dtype=float)

    rows = []
    for name, y_hat in preds.items():
        y_hat = np.asarray(y_hat, dtype=float)

        mask_core = _finite(y_true) & _finite(y_hat)
        if not mask_core.any():
            rows.append(
                {
                    "Model": name,
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "SMAPE(%)": np.nan,
                    "R2": np.nan,
                    "MASE": np.nan,
                }
            )
            continue

        yt = y_true[mask_core]
        yh = y_hat[mask_core]

        # SMAPE / MAE / RMSE / R2 on valid rows
        mae = mean_absolute_error(yt, yh)
        rmse_val = rmse(yt, yh)
        smape_val = smape(yt, yh)
        try:
            r2 = r2_score(yt, yh)
        except Exception:
            r2 = np.nan

        # MASE on intersection with seasonal-naive availability
        mask_mase = mask_core.copy()
        mask_mase[mask_mase] &= _finite(sea[mask_core])
        if mask_mase.any():
            yt_m = y_true[mask_mase]
            yh_m = y_hat[mask_mase]
            sea_m = sea[mask_mase]
            mase_val = mase(yt_m, yh_m, sea_m)
        else:
            mase_val = np.nan

        rows.append(
            {
                "Model": name,
                "MAE": mae,
                "RMSE": rmse_val,
                "SMAPE(%)": smape_val,
                "R2": r2,
                "MASE": mase_val,
            }
        )
    return rows


def drop_all_nan_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame, X_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Remove any features that are entirely NaN in the *training* window.
    This silences imputer warnings and avoids passing dead columns to models.
    """
    keep = [c for c in X_cols if X_train[c].notna().any()]
    return X_train[keep], X_test[keep], keep


# ----------------------------- Main pipeline -----------------------------


def main():
    print("Loading panel:", IN_PANEL)
    df = pd.read_csv(IN_PANEL, parse_dates=["date"])
    df = df.sort_values(["organisation_code", "date"]).reset_index(drop=True)

    # Defensive: ensure dates non-decreasing within provider
    dcheck = df.groupby("organisation_code", observed=True)["date"].diff().dt.days
    if (dcheck is not None) and (dcheck.fillna(1) < 0).any():
        raise AssertionError(
            "Dates are not strictly non-decreasing within provider; "
            "please sort/clean panel."
        )

    all_dates = np.array(sorted(df["date"].unique()))
    if len(all_dates) <= HOLDOUT_DAYS + 21:
        raise ValueError(
            "Insufficient date span for CV + holdout. "
            "Extend data or reduce HOLDOUT_DAYS."
        )

    holdout_start = all_dates[-HOLDOUT_DAYS]
    print(f"Using final {HOLDOUT_DAYS} days as hold-out starting {holdout_start.date()}")

    # Containers across targets
    all_holdout_preds = []
    all_cv_metrics = []
    all_holdout_metrics = []

    for y_col_t in TARGETS_T:
        print("\n" + "=" * 80)
        print(f"Stage-A component: {y_col_t}  (t -> t+1)")
        print("=" * 80)

        work, X_cols, X, y = build_feature_matrix(df, y_col_t)
        print(f"Features: {len(X_cols)} numeric columns")

        # Split masks
        holdout_mask = work["date"] >= holdout_start
        cv_mask = ~holdout_mask

        # ----------------- Expanding-window CV -----------------
        cv_preds_store = []
        cv_metric_rows = []

        dates_cv = np.array(sorted(work.loc[cv_mask, "date"].unique()))
        try:
            folds = list(
                expanding_folds(
                    dates_cv,
                    N_FOLDS,
                    holdout_days=0,
                    min_test_days=MIN_FOLD_TEST_DAYS,
                )
            )
        except ValueError:
            if len(dates_cv) >= (MIN_FOLD_TEST_DAYS + 7):
                test_len = MIN_FOLD_TEST_DAYS
                test_start_idx = len(dates_cv) - test_len
                train_end = pd.Timestamp(dates_cv[test_start_idx - 1])
                test_start = pd.Timestamp(dates_cv[test_start_idx])
                test_end = pd.Timestamp(dates_cv[-1])
                folds = [(train_end, test_start, test_end)]
                print(
                    "CV fallback to 1 fold: "
                    f"Train≤{train_end.date()}  Test {test_start.date()}–{test_end.date()}"
                )
            else:
                raise

        for fold, (train_end, test_start, test_end) in enumerate(folds, start=1):
            train_mask = work["date"] <= train_end
            test_mask = (work["date"] >= test_start) & (work["date"] <= test_end)

            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue

            X_train, y_train = X.loc[train_mask, X_cols], y.loc[train_mask]
            X_test, y_test = X.loc[test_mask, X_cols], y.loc[test_mask]

            # Drop any columns that are all-NaN in the TRAIN window (per fold)
            X_train, X_test, valid_cols = drop_all_nan_features(X_train, X_test, X_cols)

            # Fit models with imputation inside pipelines
            ridge = point_model_pipeline_ridge()
            gbr = point_model_pipeline_gbr()
            q10 = quantile_model_pipeline(0.10)
            q50 = quantile_model_pipeline(0.50)
            q90 = quantile_model_pipeline(0.90)

            ridge.fit(X_train, y_train)
            gbr.fit(X_train, y_train)
            q10.fit(X_train, y_train)
            q50.fit(X_train, y_train)
            q90.fit(X_train, y_train)

            # Predictions
            preds = {
                "Ridge": ridge.predict(X_test),
                "GBR": gbr.predict(X_test),
                "Q50": q50.predict(X_test),
                "Baseline_Persist": work.loc[test_mask, "baseline_persist"].values,
                "Baseline_Seasonal": work.loc[test_mask, "baseline_seasonal"].values,
                "Baseline_Trailing": work.loc[test_mask, "baseline_trailing"].values,
            }
            seasonal_pred = preds["Baseline_Seasonal"]

            fold_metrics = evaluate_fold(
                y_test.values,
                {
                    "Ridge": preds["Ridge"],
                    "GBR": preds["GBR"],
                    "Baseline_Persist": preds["Baseline_Persist"],
                    "Baseline_Seasonal": preds["Baseline_Seasonal"],
                    "Baseline_Trailing": preds["Baseline_Trailing"],
                },
                seasonal_pred,
            )
            for row in fold_metrics:
                row.update({"Fold": fold, "Target": y_col_t})
            cv_metric_rows.extend(fold_metrics)

            # Store per-row predictions with dates and providers
            fold_out = work.loc[test_mask, ID_COLS].copy()
            fold_out["y_true_tplus1"] = y_test.values
            fold_out["yhat_ridge"] = preds["Ridge"]
            fold_out["yhat_gbr"] = gbr.predict(X_test)
            fold_out["yhat_q10"] = q10.predict(X_test)
            fold_out["yhat_q50"] = preds["Q50"]
            fold_out["yhat_q90"] = q90.predict(X_test)
            fold_out["baseline_persist"] = preds["Baseline_Persist"]
            fold_out["baseline_seasonal"] = preds["Baseline_Seasonal"]
            fold_out["baseline_trailing"] = preds["Baseline_Trailing"]
            fold_out["forecast_date"] = fold_out["date"] + pd.Timedelta(days=1)  # t+1
            fold_out["target_name"] = y_col_t
            fold_out["Fold"] = fold
            cv_preds_store.append(fold_out)

            print(
                f"  Fold {fold}: Train≤{train_end.date()}  "
                f"Test {test_start.date()}–{test_end.date()}  rows={len(fold_out)}"
            )

        cv_preds = (
            pd.concat(cv_preds_store, ignore_index=True) if cv_preds_store else pd.DataFrame()
        )
        cv_metrics_df = pd.DataFrame(cv_metric_rows)
        if not cv_metrics_df.empty:
            cv_metrics_summary = (
                cv_metrics_df.groupby(["Target", "Model"], as_index=False)[
                    ["MAE", "RMSE", "SMAPE(%)", "R2", "MASE"]
                ]
                .agg(["mean", "std"])
                .round(4)
            )
            cv_metrics_summary.columns = [
                "_".join(col).strip() for col in cv_metrics_summary.columns.values
            ]
            all_cv_metrics.append(cv_metrics_summary.reset_index())
            cv_metrics_summary.to_csv(
                OUT_DIR_AUDIT / f"stageA_cv_metrics_summary_{y_col_t}.csv",
                index=False,
            )

        # Save CV outputs per target
        cv_preds.to_csv(
            OUT_DIR_DATA / f"stageA_cv_preds_{y_col_t}.csv",
            index=False,
        )
        cv_metrics_df.to_csv(
            OUT_DIR_AUDIT / f"stageA_cv_metrics_{y_col_t}.csv",
            index=False,
        )

        # ----------------- Final hold-out (train on all pre-holdout) -----------------
        train_mask = ~(work["date"] >= holdout_start)
        test_mask = work["date"] >= holdout_start

        if test_mask.sum() == 0 or train_mask.sum() == 0:
            raise ValueError(
                "Holdout or training set is empty after alignment. "
                "Check HOLDOUT_DAYS and date span."
            )

        X_train, y_train = X.loc[train_mask, X_cols], y.loc[train_mask]
        X_test, y_test = X.loc[test_mask, X_cols], y.loc[test_mask]

        # Drop any columns that are all-NaN in the TRAIN window (final train)
        X_train, X_test, valid_cols = drop_all_nan_features(X_train, X_test, X_cols)

        ridge = point_model_pipeline_ridge()
        gbr = point_model_pipeline_gbr()
        q10 = quantile_model_pipeline(0.10)
        q50 = quantile_model_pipeline(0.50)
        q90 = quantile_model_pipeline(0.90)

        ridge.fit(X_train, y_train)
        gbr.fit(X_train, y_train)
        q10.fit(X_train, y_train)
        q50.fit(X_train, y_train)
        q90.fit(X_train, y_train)

        hold_preds = {
            "Ridge": ridge.predict(X_test),
            "GBR": gbr.predict(X_test),
            "Q10": q10.predict(X_test),
            "Q50": q50.predict(X_test),
            "Q90": q90.predict(X_test),
            "Baseline_Persist": work.loc[test_mask, "baseline_persist"].values,
            "Baseline_Seasonal": work.loc[test_mask, "baseline_seasonal"].values,
            "Baseline_Trailing": work.loc[test_mask, "baseline_trailing"].values,
        }

        hold_metrics = evaluate_fold(
            y.loc[test_mask].values,
            {
                "Ridge": hold_preds["Ridge"],
                "GBR": hold_preds["GBR"],
                "Baseline_Persist": hold_preds["Baseline_Persist"],
                "Baseline_Seasonal": hold_preds["Baseline_Seasonal"],
                "Baseline_Trailing": hold_preds["Baseline_Trailing"],
            },
            hold_preds["Baseline_Seasonal"],
        )
        hold_metrics_df = pd.DataFrame(hold_metrics)
        hold_metrics_df["Target"] = y_col_t
        hold_metrics_df["Set"] = "Holdout"
        hold_metrics_df.to_csv(
            OUT_DIR_AUDIT / f"stageA_holdout_metrics_{y_col_t}.csv",
            index=False,
        )
        all_holdout_metrics.append(hold_metrics_df)

        # Save per-row hold-out predictions with forecast_date = t+1
        hold_df = work.loc[test_mask, ID_COLS].copy()
        hold_df["forecast_date"] = hold_df["date"] + pd.Timedelta(days=1)
        hold_df["y_true_tplus1"] = y.loc[test_mask].values
        hold_df["yhat_ridge"] = hold_preds["Ridge"]
        hold_df["yhat_gbr"] = hold_preds["GBR"]
        hold_df["yhat_q10"] = hold_preds["Q10"]
        hold_df["yhat_q50"] = hold_preds["Q50"]
        hold_df["yhat_q90"] = hold_preds["Q90"]
        hold_df["baseline_persist"] = hold_preds["Baseline_Persist"]
        hold_df["baseline_seasonal"] = hold_preds["Baseline_Seasonal"]
        hold_df["baseline_trailing"] = hold_preds["Baseline_Trailing"]
        hold_df["target_name"] = y_col_t

        hold_df.to_csv(
            OUT_DIR_DATA / f"stageA_holdout_preds_{y_col_t}.csv",
            index=False,
        )

        # Tidy t+1 forecast table (Q10/Q50/Q90) for Stage-B
        tidy = hold_df.rename(
            columns={
                "yhat_q10": "yhat_q10_tplus1",
                "yhat_q50": "yhat_q50_tplus1",
                "yhat_q90": "yhat_q90_tplus1",
            }
        )[
            [
                "organisation_code",
                "forecast_date",
                "target_name",
                "yhat_q10_tplus1",
                "yhat_q50_tplus1",
                "yhat_q90_tplus1",
            ]
        ].copy()
        all_holdout_preds.append(tidy)

        print(
            f"Hold-out saved for {y_col_t}: rows={len(hold_df)}  "
            f"span={hold_df['forecast_date'].min().date()}–"
            f"{hold_df['forecast_date'].max().date()}"
        )

    # ----------------- Combine outputs across targets -----------------
    if all_holdout_preds:
        out_pred = pd.concat(all_holdout_preds, ignore_index=True)
        out_wide = (
            out_pred.pivot_table(
                index=["organisation_code", "forecast_date"],
                columns="target_name",
                values=[
                    "yhat_q10_tplus1",
                    "yhat_q50_tplus1",
                    "yhat_q90_tplus1",
                ],
            )
            .sort_index()
        )
        out_wide.columns = [f"{lvl2}__{lvl1}" for (lvl1, lvl2) in out_wide.columns]
        out_wide = out_wide.reset_index()
        out_wide.to_csv(
            OUT_DIR_DATA / "throughput_forecasts_tplus1.csv",
            index=False,
        )
        print(
            "\nSaved combined Stage-A forecasts (t+1):",
            OUT_DIR_DATA / "throughput_forecasts_tplus1.csv",
        )

    if all_cv_metrics:
        cv_sum_all = pd.concat(all_cv_metrics, ignore_index=True)
        cv_sum_all.to_csv(
            OUT_DIR_AUDIT / "stageA_cv_metrics_summary_ALL.csv",
            index=False,
        )
        print(
            "Saved CV summary (all targets):",
            OUT_DIR_AUDIT / "stageA_cv_metrics_summary_ALL.csv",
        )

    if all_holdout_metrics:
        hold_metrics_all = pd.concat(all_holdout_metrics, ignore_index=True)
        hold_metrics_all.to_csv(
            OUT_DIR_AUDIT / "stageA_holdout_metrics_ALL.csv",
            index=False,
        )
        print(
            "Saved hold-out metrics (all targets):",
            OUT_DIR_AUDIT / "stageA_holdout_metrics_ALL.csv",
        )

    print("\nStage-A complete.")


# ------------------------------------------------------------------------

if __name__ == "__main__":
    main()
