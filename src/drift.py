import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import chisquare, ks_2samp


NUMERIC_COLUMNS = ["demand"]
CATEGORICAL_COLUMNS = ["product_id", "region"]
DRIFT_REPORT_PATH = Path("reports/drift_report.json")


def _align_counts(reference: pd.Series, current: pd.Series) -> tuple[pd.Series, pd.Series]:
    labels = sorted(set(reference.dropna().unique()) | set(current.dropna().unique()))
    ref_counts = reference.value_counts().reindex(labels, fill_value=0) + 1
    cur_counts = current.value_counts().reindex(labels, fill_value=0) + 1
    cur_counts = cur_counts * (ref_counts.sum() / cur_counts.sum())
    return ref_counts, cur_counts


def detect_drift(
    baseline_path: str,
    current_path: str,
    p_value_threshold: float = 0.05,
) -> dict:
    baseline = pd.read_csv(baseline_path)
    current = pd.read_csv(current_path)

    report = {
        "threshold": p_value_threshold,
        "drift_detected": False,
        "features": {},
    }

    for column in NUMERIC_COLUMNS:
        if column not in baseline.columns or column not in current.columns:
            continue
        statistic, p_value = ks_2samp(baseline[column], current[column])
        drifted = p_value < p_value_threshold
        report["features"][column] = {
            "test": "kolmogorov_smirnov",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drifted": drifted,
        }
        report["drift_detected"] = report["drift_detected"] or drifted

    for column in CATEGORICAL_COLUMNS:
        if column not in baseline.columns or column not in current.columns:
            continue
        ref_counts, cur_counts = _align_counts(baseline[column], current[column])
        statistic, p_value = chisquare(f_obs=cur_counts, f_exp=ref_counts)
        drifted = p_value < p_value_threshold
        report["features"][column] = {
            "test": "chi_square",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drifted": drifted,
        }
        report["drift_detected"] = report["drift_detected"] or drifted

    DRIFT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="data/retail_demand.csv")
    parser.add_argument("--current", required=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()

    report = detect_drift(args.baseline, args.current, args.threshold)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
