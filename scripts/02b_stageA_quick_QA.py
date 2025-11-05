"""
02b_stageA_quick_QA.py
----------------------
Quick QA for Stage-A outputs:

(1) CV/hold-out metrics sanity (MASE vs seasonal-naïve, SMAPE/RMSE stability)
(2) Forecast table integrity (t+1 dates, non-nulls, continuity)
(3) Baseline sanity (seasonal-naïve alignment check against panel)

Paths are OS-agnostic and relative to a configurable project root.

Project root resolution (in order of precedence):
- Environment variable PROJECT_ROOT (if set)
- Directory containing this script

Expected layout under PROJECT_ROOT:
- Outputs/data/...
- Outputs/audit/...

Inputs:
- Outputs/data/panel_t_features.csv
- Outputs/audit/stageA_cv_metrics_summary_ALL.csv
- Outputs/audit/stageA_holdout_metrics_ALL.csv
- Outputs/data/throughput_forecasts_tplus1.csv
- Outputs/data/stageA_holdout_preds_{target}.csv

Outputs:
- Printed summaries
- CSV audits in Outputs/audit/
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- Config / Paths ----------------


def get_project_root() -> Path:
    """
    Determine the project root:

    1) If PROJECT_ROOT env var is set, use that.
    2) Otherwise, use the directory containing this script.

    This keeps the code portable across OSes and machines.
    """
    env_root = os.getenv("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent


PROJECT_ROOT = get_project_root()
OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
DATA_DIR = OUTPUTS_DIR / "data"
AUDIT_DIR = OUTPUTS_DIR / "audit"

PANEL_T = DATA_DIR / "panel_t_features.csv"
CV_SUM_ALL = AUDIT_DIR / "stageA_cv_metrics_summary_ALL.csv"
HOLD_SUM_ALL = AUDIT_DIR / "stageA_holdout_metrics_ALL.csv"
THRU_TPLUS1 = DATA_DIR / "throughput_forecasts_tplus1.csv"
HOLD_PREDS_DIR = DATA_DIR  # where stageA_holdout_preds_{target}.csv live

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "patients_discharged_t",
    "no_longer_meet_criteria_t",
]

# -------------- Helpers -----------------


def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + bar + "\n" + title + "\n" + bar)


def pct(x):
    try:
        return f"{100 * float(x):.1f}%"
    except Exception:
        return "NA"


def _load_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"Missing file: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def _normalize_cv_columns(cv: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names from pandas-flattened MultiIndex outputs.
    Examples we handle:
      - 'Target_' -> 'Target'
      - 'Model_'  -> 'Model'
      - stray spaces, repeated underscores
      - accidental 'level_0', 'level_1' for group keys
    """
    if cv.empty:
        return cv.copy()

    cols = []
    for c in cv.columns:
        c2 = str(c).strip()
        if c2.endswith("_"):
            c2 = c2[:-1]
        while "__" in c2:
            c2 = c2.replace("__", "_")
        c2 = c2.strip()
        cols.append(c2)
    cv = cv.copy()
    cv.columns = cols

    # Try to repair group keys that came out as 'level_0' / 'level_1'
    candidates = [c for c in cv.columns if c.lower() in {"level_0", "level_1"}]
    if candidates:
        for c in candidates:
            vals = set(cv[c].astype(str).unique().tolist())
            looks_like_model = any(
                v.startswith("Baseline_") or v in {"GBR", "Ridge", "Q50"} for v in vals
            )
            looks_like_target = any(v in TARGETS for v in vals)
            if looks_like_model and "Model" not in cv.columns:
                cv = cv.rename(columns={c: "Model"})
            elif looks_like_target and "Target" not in cv.columns:
                cv = cv.rename(columns={c: "Target"})

    # Final fallback: common variants
    for raw, canon in [
        ("Target_", "Target"),
        ("Model_", "Model"),
        ("target", "Target"),
        ("model", "Model"),
    ]:
        if raw in cv.columns and canon not in cv.columns:
            cv = cv.rename(columns={raw: canon})

    return cv


def _normalize_hold_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    replacements = {
        "SMAPE(%)": "SMAPE(%)",
        "R2": "R2",
        "MAE": "MAE",
        "RMSE": "RMSE",
        "MASE": "MASE",
    }
    df = df.rename(columns=replacements)
    return df


# -------------- 1) Metrics sanity -----------------


def qa_metrics():
    print_section("Stage-A Metrics: CV & Hold-out sanity")
    cv = _load_csv_safe(CV_SUM_ALL)
    hold = _load_csv_safe(HOLD_SUM_ALL)
    if cv.empty:
        print(f"Missing or empty CV summary: {CV_SUM_ALL}")
        return
    if hold.empty:
        print(f"Missing or empty hold-out metrics: {HOLD_SUM_ALL}")
        return

    cv = _normalize_cv_columns(cv)
    hold = _normalize_hold_columns(hold)

    if "Target" not in cv.columns or "Model" not in cv.columns:
        print("Could not find 'Target'/'Model' columns in CV summary after normalization.")
        print("Columns present:", list(cv.columns))
        return

    if "Model" not in hold.columns or "Target" not in hold.columns:
        if "Target" not in hold.columns:
            hold["Target"] = "UNKNOWN"
        if "Model" not in hold.columns:
            print(
                "Hold-out metrics missing 'Model' column; columns present:",
                list(hold.columns),
            )
            return

    for tgt in TARGETS:
        sub_cv = cv[cv["Target"] == tgt].copy()
        sub_hold = hold[hold["Target"] == tgt].copy() if "Target" in hold.columns else hold.copy()

        print(f"\nTarget = {tgt}")
        if sub_cv.empty:
            print("  CV summary: not found for this target.")
        else:
            want = sub_cv[sub_cv["Model"].isin(
                ["GBR", "Ridge", "Baseline_Seasonal", "Baseline_Persist", "Baseline_Trailing"]
            )].copy()

            cols_pref = ["Model", "MAE_mean", "RMSE_mean", "SMAPE(%)_mean", "R2_mean", "MASE_mean"]
            cols_show = [c for c in cols_pref if c in want.columns]
            print("  CV (mean across folds):")
            if cols_show:
                print(want[cols_show].round(4).to_string(index=False))
            else:
                print("   (No expected metric columns found in CV summary)")

            for m in ["GBR", "Ridge"]:
                if "MASE_mean" in want.columns:
                    row = want[want["Model"] == m]
                    if not row.empty and pd.notna(row["MASE_mean"].iloc[0]):
                        flag = row["MASE_mean"].iloc[0] < 1.0
                        print(
                            f"   ▸ {m} MASE_mean < 1.0 ? "
                            f"{'PASS' if flag else 'FAIL'}  "
                            f"(MASE_mean={row['MASE_mean'].iloc[0]:.3f})"
                        )

        if sub_hold.empty:
            print("  Hold-out metrics: not found for this target.")
        else:
            want_h = sub_hold[sub_hold["Model"].isin(
                ["GBR", "Ridge", "Baseline_Seasonal", "Baseline_Persist", "Baseline_Trailing"]
            )].copy()
            cols_h_pref = ["Model", "MAE", "RMSE", "SMAPE(%)", "R2", "MASE"]
            cols_h = [c for c in cols_h_pref if c in want_h.columns]
            print("  Hold-out (untouched month):")
            if cols_h:
                print(want_h[cols_h].round(4).to_string(index=False))
            else:
                print("   (No expected metric columns found in hold-out metrics)")

            for m in ["GBR", "Ridge"]:
                if "MASE" in want_h.columns:
                    row = want_h[want_h["Model"] == m]
                    if not row.empty and pd.notna(row["MASE"].iloc[0]):
                        flag = row["MASE"].iloc[0] < 1.0
                        print(
                            f"   ▸ {m} MASE < 1.0 on hold-out ? "
                            f"{'PASS' if flag else 'FAIL'}  "
                            f"(MASE={row['MASE'].iloc[0]:.3f})"
                        )


# -------------- 2) Forecast table integrity -----------------


def qa_forecast_table():
    print_section("Forecast table integrity: throughput_forecasts_tplus1.csv")
    if not THRU_TPLUS1.exists():
        print(f"Missing throughput forecasts file: {THRU_TPLUS1}")
        return

    fw = pd.read_csv(THRU_TPLUS1, parse_dates=["forecast_date"])
    print(
        f"Rows: {len(fw):,}   "
        f"Providers: {fw['organisation_code'].nunique()}   "
        f"Span: {fw['forecast_date'].min().date()}–{fw['forecast_date'].max().date()}"
    )

    required_cols = []
    for tgt in TARGETS:
        for q in ["yhat_q10_tplus1", "yhat_q50_tplus1", "yhat_q90_tplus1"]:
            required_cols.append(f"{tgt}__{q}")
    missing = [c for c in required_cols if c not in fw.columns]
    if missing:
        print("  Missing required forecast columns:", missing)
    else:
        for tgt in TARGETS:
            nn = fw[f"{tgt}__yhat_q50_tplus1"].notna().mean()
            print(f"  Non-null {tgt}__yhat_q50_tplus1 = {pct(nn)}")

    cont_rows = []
    for prov, g in fw.groupby("organisation_code", observed=True):
        dates = g["forecast_date"].sort_values().unique()
        if len(dates) == 0:
            continue
        exp = pd.date_range(dates.min(), dates.max(), freq="D")
        gap_frac = 1.0 - (len(dates) / len(exp))
        cont_rows.append(
            {
                "organisation_code": prov,
                "min_date": dates.min(),
                "max_date": dates.max(),
                "n_dates": len(dates),
                "expected_days": len(exp),
                "gap_fraction": gap_frac,
            }
        )
    cont = pd.DataFrame(cont_rows).sort_values("gap_fraction", ascending=False)
    out_path = AUDIT_DIR / "stageA_holdout_continuity_by_provider.csv"
    cont.to_csv(out_path, index=False)
    gaps = (cont["gap_fraction"] > 0.05).sum()
    print(f"  Continuity audit saved → {out_path}")
    print(f"  Providers with >5% missing within hold-out span: {gaps} / {len(cont)}")


# -------------- 3) Baseline sanity (seasonal-naïve) -----------------


def qa_baseline_alignment():
    print_section("Baseline sanity: seasonal-naïve alignment check")
    if not PANEL_T.exists():
        print(f"Missing panel for baseline check: {PANEL_T}")
        return

    panel = pd.read_csv(PANEL_T, parse_dates=["date"]).sort_values(
        ["organisation_code", "date"]
    )
    for tgt in TARGETS:
        hold_file = HOLD_PREDS_DIR / f"stageA_holdout_preds_{tgt}.csv"
        if not hold_file.exists():
            print(f"  Missing hold-out preds for {tgt}: {hold_file.name}")
            continue

        hold = pd.read_csv(hold_file, parse_dates=["forecast_date", "date"])
        p = panel[["organisation_code", "date", tgt]].copy()
        p["y_t_minus6"] = p.groupby("organisation_code", observed=True)[tgt].shift(6)

        j = hold.merge(
            p[["organisation_code", "date", "y_t_minus6"]],
            on=["organisation_code", "date"],
            how="left",
        )
        j["diff"] = j["baseline_seasonal"] - j["y_t_minus6"]
        m = j["diff"].dropna()
        if len(m) == 0:
            print(f"  {tgt}: insufficient overlap to check seasonal baseline.")
            continue
        abs_med = float(m.abs().median())
        abs_p95 = float(m.abs().quantile(0.95))
        bad_rate = float((m.abs() > 1e-6).mean())
        print(
            f"  {tgt}: seasonal-naïve alignment | "
            f"median abs diff={abs_med:.6f}, 95th={abs_p95:.6f}, >1e-6 diffs={pct(bad_rate)}"
        )

        mism = j.loc[
            j["diff"].abs() > 1e-6,
            [
                "organisation_code",
                "date",
                "forecast_date",
                "baseline_seasonal",
                "y_t_minus6",
                "diff",
            ],
        ]
        if not mism.empty:
            out = AUDIT_DIR / f"baseline_seasonal_mismatches_{tgt}.csv"
            mism.to_csv(out, index=False)
            print(f"   ▸ Saved mismatches >1e-6 → {out} (rows={len(mism)})")
        else:
            print("   ▸ Alignment looks correct (no mismatches over tolerance).")


# ---------------- Main ----------------


def main():
    qa_metrics()
    qa_forecast_table()
    qa_baseline_alignment()
    print("\nQuick QA complete.")


if __name__ == "__main__":
    main()
