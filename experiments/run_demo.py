"""End-to-end demo script.

Generates synthetic data, trains the baseline and calibrated models, evaluates them,
and writes a results table plus two plots into ./outputs/.

Usage:
    python experiments/run_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Make ``src`` importable when the script is run directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import generate_credit_data, split_features_target  # noqa: E402
from src.evaluation import evaluate_predictions  # noqa: E402
from src.model import build_baseline_model, build_calibrated_model  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_metric_comparison,
    plot_reliability_diagram,
)

OUTPUT_DIR = ROOT / "outputs"


def main(n_samples: int = 10_000, random_state: int = 42) -> None:
    print("Generating synthetic credit portfolio...")
    df = generate_credit_data(n_samples=n_samples, random_state=random_state)
    print(f"  rows={len(df):,}  default_rate={df['default'].mean():.3%}")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state,
    )

    print("\nFitting baseline (logistic regression)...")
    baseline = build_baseline_model(random_state=random_state)
    baseline.fit(X_train, y_train)
    p_baseline = baseline.predict_proba(X_test)[:, 1]

    print("Fitting improved model (calibrated gradient boosting)...")
    improved = build_calibrated_model(random_state=random_state)
    improved.fit(X_train, y_train)
    p_improved = improved.predict_proba(X_test)[:, 1]

    metrics = {
        "Logistic Regression": evaluate_predictions(y_test.values, p_baseline),
        "Calibrated GBM": evaluate_predictions(y_test.values, p_improved),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({name: m.as_dict() for name, m in metrics.items()}).T
    table.index.name = "model"
    table.to_csv(OUTPUT_DIR / "results_table.csv")

    print("\n=== Results ===")
    print(table.round(4).to_string())

    print("\nWriting plots...")
    plot_reliability_diagram(
        y_test.values,
        {"Logistic Regression": p_baseline, "Calibrated GBM": p_improved},
        OUTPUT_DIR / "reliability_diagram.png",
    )
    plot_metric_comparison(metrics, OUTPUT_DIR / "metric_comparison.png")

    print(f"\nDone. Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
