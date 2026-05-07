"""Smoke tests covering the data generator, models, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import generate_credit_data, split_features_target
from src.evaluation import (
    evaluate_predictions,
    expected_calibration_error,
    ks_statistic,
    reliability_curve,
)
from src.model import build_baseline_model, build_calibrated_model


def test_data_generator_shape_and_label_balance():
    df = generate_credit_data(n_samples=2_000, random_state=0)
    assert len(df) == 2_000
    assert "default" in df.columns
    rate = df["default"].mean()
    # Default rate should be in a sensible range, not all-0 or all-1.
    assert 0.02 < rate < 0.30


def test_data_generator_is_reproducible():
    df1 = generate_credit_data(n_samples=500, random_state=123)
    df2 = generate_credit_data(n_samples=500, random_state=123)
    assert df1.equals(df2)


def test_split_features_target_returns_numeric_features():
    df = generate_credit_data(n_samples=500, random_state=1)
    X, y = split_features_target(df)
    assert "default" not in X.columns
    assert y.nunique() <= 2
    # All feature columns must be numeric for sklearn pipelines.
    assert all(np.issubdtype(dt, np.number) for dt in X.dtypes)


def test_ks_statistic_bounds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500)
    scores = rng.uniform(size=500)
    ks = ks_statistic(y, scores)
    assert 0.0 <= ks <= 1.0


def test_ece_perfect_when_predictions_match_rate():
    # If predictions equal the empirical rate everywhere, ECE should be ~0.
    y = np.array([0, 0, 0, 1, 1] * 20)
    p = np.full_like(y, fill_value=y.mean(), dtype=float)
    assert expected_calibration_error(y, p, n_bins=5) < 1e-9


def test_reliability_curve_returns_aligned_arrays():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=400)
    p = rng.uniform(size=400)
    mp, ma, counts = reliability_curve(y, p, n_bins=5)
    assert mp.shape == ma.shape == counts.shape
    assert counts.sum() == 400


def test_models_train_and_predict_probabilities():
    df = generate_credit_data(n_samples=1_500, random_state=7)
    X, y = split_features_target(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=7
    )

    baseline = build_baseline_model(random_state=7)
    baseline.fit(X_tr, y_tr)
    p_base = baseline.predict_proba(X_te)[:, 1]
    assert p_base.shape == (len(X_te),)
    assert np.all((p_base >= 0) & (p_base <= 1))

    improved = build_calibrated_model(random_state=7)
    improved.fit(X_tr, y_tr)
    p_imp = improved.predict_proba(X_te)[:, 1]
    assert p_imp.shape == (len(X_te),)
    assert np.all((p_imp >= 0) & (p_imp <= 1))


def test_evaluate_predictions_returns_finite_metrics():
    df = generate_credit_data(n_samples=1_500, random_state=9)
    X, y = split_features_target(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=9
    )
    baseline = build_baseline_model(random_state=9)
    baseline.fit(X_tr, y_tr)
    p = baseline.predict_proba(X_te)[:, 1]
    metrics = evaluate_predictions(y_te.values, p)
    for v in metrics.as_dict().values():
        assert np.isfinite(v)
