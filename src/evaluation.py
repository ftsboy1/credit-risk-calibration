"""Evaluation metrics for credit risk models.

Discrimination metrics
----------------------
* AUC (ROC area under curve) — ranking quality.
* KS statistic — maximum separation between the cumulative distributions
  of predicted scores for defaulters vs. non-defaulters. Standard in credit risk.

Calibration metrics
-------------------
* Brier score — mean squared error between predicted probability and outcome.
  Lower is better.
* Expected Calibration Error (ECE) — average gap between predicted probability
  and empirical default rate, weighted by bin size. Lower is better.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass
class MetricBundle:
    """Container for the four metrics this project reports."""

    auc: float
    ks: float
    brier: float
    ece: float

    def as_dict(self) -> dict[str, float]:
        return {"AUC": self.auc, "KS": self.ks, "Brier": self.brier, "ECE": self.ece}


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic between defaulter and non-defaulter score CDFs.

    Returns a value in [0, 1]. Higher is better discrimination.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0

    # Use a shared grid of thresholds drawn from the data
    thresholds = np.unique(np.concatenate([pos, neg]))
    cdf_pos = np.searchsorted(np.sort(pos), thresholds, side="right") / len(pos)
    cdf_neg = np.searchsorted(np.sort(neg), thresholds, side="right") / len(neg)

    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error with equal-width probability bins.

    For each bin, compute |mean(predicted_prob) - mean(actual_outcome)| and
    weight by the share of samples in the bin.
    """
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize returns indices in [1, n_bins]; clip top edge into last bin
    bin_idx = np.clip(np.digitize(y_prob, bin_edges[1:-1], right=False), 0, n_bins - 1)

    total = len(y_prob)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        bin_conf = float(np.mean(y_prob[mask]))
        bin_acc = float(np.mean(y_true[mask]))
        weight = mask.sum() / total
        ece += weight * abs(bin_conf - bin_acc)

    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> MetricBundle:
    """Compute all four reporting metrics in one call."""
    return MetricBundle(
        auc=float(roc_auc_score(y_true, y_prob)),
        ks=ks_statistic(y_true, y_prob),
        brier=float(brier_score_loss(y_true, y_prob)),
        ece=expected_calibration_error(y_true, y_prob, n_bins=n_bins),
    )


def reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean_predicted_prob, mean_actual_outcome, bin_count) per bin.

    Empty bins are dropped from the output.
    """
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, bin_edges[1:-1], right=False), 0, n_bins - 1)

    mean_pred, mean_actual, counts = [], [], []
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        mean_pred.append(float(np.mean(y_prob[mask])))
        mean_actual.append(float(np.mean(y_true[mask])))
        counts.append(int(mask.sum()))

    return np.array(mean_pred), np.array(mean_actual), np.array(counts)
