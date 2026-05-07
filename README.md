# Credit Risk Calibration Demo

A small research prototype comparing a logistic regression baseline against a calibrated
gradient boosting model for credit default prediction. The focus is on **probability
calibration quality**, not just discrimination.

In credit risk, a model with high AUC can still produce poorly calibrated default
probabilities, which leads to mispriced loans and incorrect capital reserves. This demo
quantifies that gap using Brier score, Expected Calibration Error (ECE), and reliability
diagrams alongside the usual AUC and KS statistic.

## What this project does

- Generates a synthetic credit portfolio with realistic feature correlations and a base
  default rate around 8%.
- Trains two models on the same data:
  - **Baseline:** logistic regression with standardized features.
  - **Improved:** gradient boosting wrapped in isotonic probability calibration.
- Evaluates both on a held-out test set using:
  - Discrimination: AUC, KS statistic.
  - Calibration: Brier score, Expected Calibration Error (10 bins).
- Produces a comparison table and a reliability diagram.

## Repository layout

```
credit-risk-calibration-demo/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py    # Synthetic credit portfolio
│   ├── model.py             # Baseline + calibrated GBM
│   ├── evaluation.py        # AUC, KS, Brier, ECE
│   └── visualization.py     # Reliability diagram + bar chart
├── experiments/
│   └── run_demo.py          # End-to-end demo entry point
├── docs/
│   └── methodology.md       # Design notes and metric definitions
└── tests/
    └── test_basic.py        # Smoke tests
```

## Quickstart

Tested on Python 3.10+. Runs in under a minute on a normal laptop.

```bash
git clone <your-fork-url>
cd credit-risk-calibration-demo
pip install -r requirements.txt
python experiments/run_demo.py
```

Outputs:

- `outputs/results_table.csv` — metrics for both models.
- `outputs/reliability_diagram.png` — calibration curves.
- `outputs/metric_comparison.png` — side-by-side metric bars.

## Running tests

```bash
pytest tests/
```

## What this project is not

- Not a production credit scoring system.
- Not a benchmark against state-of-the-art credit models.
- Not trained on real borrower data — the dataset is synthetic by design, so the absolute
  numbers are not meaningful. The point is the **comparison** between calibrated and
  uncalibrated approaches under a controlled data-generating process.

## License

MIT — see `LICENSE`.
