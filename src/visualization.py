"""Plotting helpers for the demo.

Two figures are produced:

  1. Reliability diagram — predicted probability vs. observed default rate per
     bin, with the diagonal as the perfect-calibration reference.
  2. Metric comparison bar chart — one bar per (model, metric) pair.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluation import MetricBundle, reliability_curve


def plot_reliability_diagram(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_path: Path,
    n_bins: int = 10,
) -> None:
    """Plot a reliability diagram comparing one or more models."""
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")

    markers = ["o", "s", "^", "D"]
    for i, (name, y_prob) in enumerate(predictions.items()):
        mean_pred, mean_actual, counts = reliability_curve(y_true, y_prob, n_bins=n_bins)
        ax.plot(
            mean_pred,
            mean_actual,
            marker=markers[i % len(markers)],
            linewidth=2,
            label=name,
        )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_metric_comparison(
    metrics: dict[str, MetricBundle],
    output_path: Path,
) -> None:
    """Grouped bar chart of the four metrics for each model."""
    metric_names = ["AUC", "KS", "Brier", "ECE"]
    model_names = list(metrics.keys())

    values = np.array([
        [metrics[m].as_dict()[k] for k in metric_names] for m in model_names
    ])

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(metric_names))
    width = 0.8 / len(model_names)

    for i, name in enumerate(model_names):
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, values[i], width, label=name)
        for rect, val in zip(bars, values[i]):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Value")
    ax.set_title("Metric comparison (AUC/KS: higher is better; Brier/ECE: lower is better)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
