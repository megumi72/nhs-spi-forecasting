# 03c_quick_sanity_checks.py
# --------------------------
# Quick pass/fail sanity checks for Stage-A/Stage-B outputs.
# Now prefers observed+calibrated metrics (Platt) when available.
#
# Paths are now OS-agnostic and relative to the project root:
#   <project_root>/
#       Outputs/
#           audit/
#           figs/
#
# By default, project_root is the parent of the directory containing this file.
# If this file lives in a folder named "scripts" or "scripts2", that folder is
# treated as a code folder and its parent is used as the project root.

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ---------------- Paths ----------------

# Resolve project root relative to this file
HERE = Path(__file__).resolve().parent
if HERE.name.lower() in {"scripts", "scripts2"}:
    PROJECT_ROOT = HERE.parent
else:
    PROJECT_ROOT = HERE

OUTPUTS_DIR = PROJECT_ROOT / "Outputs"
AUDIT = OUTPUTS_DIR / "audit"
FIGS = OUTPUTS_DIR / "figs"

AUDIT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

P_SPI = AUDIT / "spi_prob_metrics_summary.csv"
P_COV = AUDIT / "stageA_interval_coverage.csv"
P_ALR = AUDIT / "spi_alert_day_counts.csv"

P_REL = FIGS / "figure_spi_reliability.png"
P_PR = FIGS / "figure_spi_pr_curve.png"

OUT_SUMMARY = AUDIT / "quick_sanity_report.csv"
OUT_MANIFEST = AUDIT / "quick_sanity_manifest.json"
OUT_MANIFEST_YAML = AUDIT / "quick_sanity_manifest.yaml"

# ---------------- Thresholds ----------------
ECE_MAX = 0.10
BRIER_MAX = 0.20
CAL_SLOPE_MIN, CAL_SLOPE_MAX = 0.80, 1.20
CAL_INT_ABS_MAX = 0.05
PR_AUC_MIN = 0.30
COV80_TOL = (0.75, 0.85)

# ---------------- Helpers ----------------
def print_section(title: str):
    bar = "=" * len(title)
    print("\n" + bar + "\n" + title + "\n" + bar)


def _exists_note(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def safe_load(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[WARN] Missing file: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[ERROR] Failed to read {path}: {e}")
        return pd.DataFrame()


def coerce_float(df: pd.DataFrame, col: str):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(dtype=float)


def fmt_pct(x: float) -> str:
    if not np.isfinite(x):
        return "N/A"
    return f"{100.0 * x:.1f}%"


def fmt_float(x: float, nd=4) -> str:
    if not np.isfinite(x):
        return "N/A"
    return f"{x:.{nd}f}"


def first_or_nan(s: pd.Series) -> float:
    return float(s.iloc[0]) if len(s) else np.nan


def round_threshold(x: float) -> float:
    if not np.isfinite(x):
        return x
    return float(f"{x:.2f}")


# ---------------- 1) Metrics sanity -----------------
def qa_metrics() -> Dict[str, float]:
    print_section("Stage-B probability sanity (calibration & discrimination)")
    spi = safe_load(P_SPI)
    label_choice = "occ>=0.90_observed_calibrated_platt"

    if spi.empty:
        ece_v = brier_v = slope_v = int_v = pr_v = prev_v = np.nan
        nrows = 0
        chosen_label = "MISSING"
    else:
        # Preferred row: observed calibrated platt; else observed raw; else first row
        row = None
        if "label_type" in spi.columns and (spi["label_type"] == label_choice).any():
            row = spi.loc[spi["label_type"] == label_choice].iloc[0]
            chosen_label = label_choice
        elif "label_type" in spi.columns and (spi["label_type"] == "occ>=0.90_observed").any():
            row = spi.loc[spi["label_type"] == "occ>=0.90_observed"].iloc[0]
            chosen_label = "occ>=0.90_observed"
        else:
            row = spi.iloc[0]
            chosen_label = str(row.get("label_type", "unknown"))

        ece_v = float(row.get("ECE", np.nan))
        brier_v = float(row.get("Brier", np.nan))
        slope_v = float(row.get("CalSlope", np.nan))
        int_v = float(row.get("CalIntercept", np.nan))
        pr_v = float(row.get("PR_AUC", np.nan))
        prev_v = float(row.get("Prevalence", np.nan))
        nrows = int(row.get("N", len(spi)))

    pr_min_target = max(PR_AUC_MIN, (prev_v + 0.05) if np.isfinite(prev_v) else PR_AUC_MIN)

    pass_ece = (ece_v <= ECE_MAX) if np.isfinite(ece_v) else False
    pass_brier = (brier_v <= BRIER_MAX) if np.isfinite(brier_v) else False
    pass_slope = (CAL_SLOPE_MIN <= slope_v <= CAL_SLOPE_MAX) if np.isfinite(slope_v) else None
    pass_int = (abs(int_v) <= CAL_INT_ABS_MAX) if np.isfinite(int_v) else None
    pass_pr = (pr_v >= pr_min_target) if np.isfinite(pr_v) else False

    print(f"Label type (MAIN) = {chosen_label}")
    print(f"ECE = {fmt_float(ece_v)}  (≤ {ECE_MAX:.2f})   -> {'PASS' if pass_ece else 'FAIL'}")
    print(f"Brier = {fmt_float(brier_v)}  (≤ {BRIER_MAX:.2f}) -> {'PASS' if pass_brier else 'FAIL'}")
    if pass_slope is None:
        print("Calibration slope = N/A (not provided) -> WARN")
    else:
        print(
            f"Calibration slope = {fmt_float(slope_v, 3)}  "
            f"(target {CAL_SLOPE_MIN:.2f}–{CAL_SLOPE_MAX:.2f}) -> "
            f"{'PASS' if pass_slope else 'FAIL'}"
        )
    if pass_int is None:
        print("Calibration intercept = N/A (not provided) -> WARN")
    else:
        print(
            f"Calibration intercept = {fmt_float(int_v, 3)}  "
            f"(|x| ≤ {CAL_INT_ABS_MAX:.2f}) -> {'PASS' if pass_int else 'FAIL'}"
        )
    if np.isfinite(prev_v):
        print(
            f"PR-AUC = {fmt_float(pr_v, 3)}  "
            f"(≥ max({PR_AUC_MIN:.2f}, prevalence+0.05={prev_v+0.05:.2f})) -> "
            f"{'PASS' if pass_pr else 'FAIL'}"
        )
    else:
        print(f"PR-AUC = {fmt_float(pr_v, 3)}  (≥ {PR_AUC_MIN:.2f}) -> {'PASS' if pass_pr else 'FAIL'}")
    print(f"N (rows contributing) = {nrows}")

    return {
        "label_type": chosen_label,
        "ECE": ece_v,
        "ECE_pass": bool(pass_ece),
        "Brier": brier_v,
        "Brier_pass": bool(pass_brier),
        "CalSlope": slope_v,
        "CalSlope_pass": (None if pass_slope is None else bool(pass_slope)),
        "CalIntercept": int_v,
        "CalIntercept_pass": (None if pass_int is None else bool(pass_int)),
        "PR_AUC": pr_v,
        "PR_AUC_min_target": pr_min_target,
        "PR_AUC_pass": bool(pass_pr),
        "N_rows": nrows,
        "Prevalence": prev_v,
    }


# ---------------- 2) Stage-A coverage -----------------
def qa_coverage() -> List[Tuple[str, str, float, bool]]:
    print_section("Stage-A interval coverage (80% band from Q10–Q90)")
    cov = safe_load(P_COV)
    rows: List[Tuple[str, str, float, bool]] = []
    if cov.empty:
        print(f"[WARN] Could not parse coverage table; check column names in: {P_COV}")
        return rows

    cols = set(cov.columns)

    if {"target_name", "set", "band", "coverage"}.issubset(cols):
        dfc = cov.copy()
        dfc["band"] = dfc["band"].astype(str)
        mask_1090 = dfc["band"].str.contains("10") & dfc["band"].str.contains("90")
        dfc = dfc[mask_1090]
        for (tgt, sett), g in dfc.groupby(["target_name", "set"]):
            c80 = float(pd.to_numeric(g["coverage"], errors="coerce").mean())
            ok = COV80_TOL[0] <= c80 <= COV80_TOL[1]
            rows.append((tgt, sett, c80, ok))

    elif {"Target", "Set", "Coverage80"}.issubset(cols):
        for (tgt, sett), g in cov.groupby(["Target", "Set"]):
            c80 = float(pd.to_numeric(g["Coverage80"], errors="coerce").mean())
            ok = COV80_TOL[0] <= c80 <= COV80_TOL[1]
            rows.append((tgt, sett, c80, ok))

    else:
        guess = None
        for c in cov.columns:
            cl = c.lower()
            if ("80" in cl or "ten_ninety" in cl) and ("cover" in cl):
                guess = c
                break
        if guess and {"Target", "Set"}.issubset(cols):
            for (tgt, sett), g in cov.groupby(["Target", "Set"]):
                c80 = float(pd.to_numeric(g[guess], errors="coerce").mean())
                ok = COV80_TOL[0] <= c80 <= COV80_TOL[1]
                rows.append((tgt, sett, c80, ok))

    if rows:
        for (tgt, sett, c80, ok) in rows:
            print(
                f"{tgt} [{sett}]  80% coverage = {fmt_pct(c80)}  "
                f"(target {fmt_pct(COV80_TOL[0])[:-1]}–{fmt_pct(COV80_TOL[1])}) -> "
                f"{'PASS' if ok else 'FAIL'}"
            )
    else:
        print(f"[WARN] Could not parse coverage table; check column names in: {P_COV}")
    return rows


# ---------------- 3) Alert-day counts -----------------
def qa_alert_counts() -> pd.DataFrame:
    print_section("Alert-day counts (operational thresholds)")
    alr = safe_load(P_ALR)
    if alr.empty:
        print(f"[WARN] Missing alert-day counts table: {P_ALR}")
        return pd.DataFrame()

    thr_col = None
    for c in ["threshold", "thr", "alert_threshold"]:
        if c in alr.columns:
            thr_col = c
            break
    if thr_col is None:
        print("[WARN] No 'threshold' column found in alert table.")
        return pd.DataFrame()

    frac_col = None
    for cand in ["frac_flagged", "share_flagged", "prop_flagged"]:
        if cand in alr.columns:
            frac_col = cand
            break
    if frac_col is None and {"n_flagged", "n_providers"}.issubset(set(alr.columns)):
        alr["frac_flagged"] = pd.to_numeric(alr["n_flagged"], errors="coerce") / pd.to_numeric(
            alr["n_providers"], errors="coerce"
        )
        frac_col = "frac_flagged"

    if frac_col is None:
        print("[WARN] Could not find/compute fraction flagged in alert-day table.")
        return pd.DataFrame()

    alr["_thr_display"] = pd.to_numeric(alr[thr_col], errors="coerce").apply(round_threshold)
    out_rows = []
    for thr, g in alr.groupby("_thr_display"):
        med = float(pd.to_numeric(g[frac_col], errors="coerce").median())
        p90 = float(pd.to_numeric(g[frac_col], errors="coerce").quantile(0.90))
        print(
            f"Threshold {thr:.2f}: median providers flagged/day = {fmt_pct(med)}  "
            f"(p90 = {fmt_pct(p90)})"
        )
        out_rows.append(
            {
                "threshold": thr,
                "median_frac_flagged": med,
                "p90_frac_flagged": p90,
                "n_days": len(g),
            }
        )

    return pd.DataFrame(out_rows)


# ---------------- Main ----------------
def main():
    # 1) Metrics
    metrics = qa_metrics()

    # 2) Coverage
    cov_rows = qa_coverage()

    # 3) Alert-day counts
    alr_summary = qa_alert_counts()
    if not alr_summary.empty:
        alr_summary.to_csv(AUDIT / "quick_alert_day_summary.csv", index=False)

    print_section("Figure existence check")
    print(f"Reliability diagram: {P_REL} -> {_exists_note(P_REL)}")
    print(f"PR curve         : {P_PR}  -> {_exists_note(P_PR)}")

    # Compact CSV summary
    summary = {
        "label_type": metrics["label_type"],
        "ECE": metrics["ECE"],
        "ECE_pass": metrics["ECE_pass"],
        "Brier": metrics["Brier"],
        "Brier_pass": metrics["Brier_pass"],
        "CalSlope": metrics["CalSlope"],
        "CalSlope_pass": metrics["CalSlope_pass"],
        "CalIntercept": metrics["CalIntercept"],
        "CalIntercept_pass": metrics["CalIntercept_pass"],
        "PR_AUC": metrics["PR_AUC"],
        "PR_AUC_min_target": metrics["PR_AUC_min_target"],
        "PR_AUC_pass": metrics["PR_AUC_pass"],
        "N_rows": metrics["N_rows"],
        "Prevalence": metrics["Prevalence"],
        "figure_reliability_exists": P_REL.exists(),
        "figure_pr_exists": P_PR.exists(),
    }
    for i, row in enumerate(cov_rows or []):
        tgt, sett, c80, ok = row
        summary[f"cov80_{tgt}_{sett}"] = c80
        summary[f"cov80_{tgt}_{sett}_pass"] = ok

    pd.DataFrame([summary]).to_csv(OUT_SUMMARY, index=False)
    print("\nSaved quick sanity summary →", OUT_SUMMARY)

    # Rich manifest
    manifest = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "project_root": str(PROJECT_ROOT),
        "outputs_dir": str(OUTPUTS_DIR),
        "inputs": {
            "spi_prob_metrics_summary": str(P_SPI),
            "stageA_interval_coverage": str(P_COV),
            "spi_alert_day_counts": str(P_ALR),
            "figure_reliability_png": str(P_REL),
            "figure_pr_png": str(P_PR),
        },
        "thresholds": {
            "ECE_MAX": ECE_MAX,
            "BRIER_MAX": BRIER_MAX,
            "CAL_SLOPE_MIN": CAL_SLOPE_MIN,
            "CAL_SLOPE_MAX": CAL_SLOPE_MAX,
            "CAL_INT_ABS_MAX": CAL_INT_ABS_MAX,
            "PR_AUC_MIN": PR_AUC_MIN,
            "COV80_TOL": COV80_TOL,
        },
        "metrics": metrics,
        "coverage": [
            {"target": tgt, "set": sett, "coverage80": cov, "pass": ok}
            for (tgt, sett, cov, ok) in (cov_rows or [])
        ],
        "alert_day_summary": (
            alr_summary.round(
                {"threshold": 2, "median_frac_flagged": 3, "p90_frac_flagged": 3}
            ).to_dict(orient="records")
            if not alr_summary.empty
            else []
        ),
        "figures_exist": {
            "reliability": P_REL.exists(),
            "pr_curve": P_PR.exists(),
        },
        "overall_pass_flags": {
            "probability_block": bool(
                metrics["ECE_pass"] and metrics["Brier_pass"] and metrics["PR_AUC_pass"]
            ),
            "probability_block_strict": bool(
                metrics["ECE_pass"]
                and metrics["Brier_pass"]
                and metrics["PR_AUC_pass"]
                and (metrics["CalSlope_pass"] is not False)
                and (metrics["CalIntercept_pass"] is not False)
            ),
            "coverage_block": all(ok for *_, ok in (cov_rows or [(None, None, np.nan, True)])),
        },
    }

    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    try:
        import yaml  # optional
        with open(OUT_MANIFEST_YAML, "w", encoding="utf-8") as f:
            yaml.safe_dump(manifest, f, sort_keys=False)
    except Exception:
        pass

    print("Saved quick sanity manifest →", OUT_MANIFEST)
    if OUT_MANIFEST_YAML.exists():
        print("Saved quick sanity manifest (YAML) →", OUT_MANIFEST_YAML)


if __name__ == "__main__":
    main()
