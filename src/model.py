"""Model definitions for the credit risk calibration demo.

Two models are exposed:

  * ``build_baseline_model`` — logistic regression with feature standardization.
    This is the conventional credit scoring baseline.

  * ``build_calibrated_model`` — gradient boosting wrapped in isotonic probability
    calibration via cross-validation. Gradient boosting alone tends to produce
    overconfident scores; isotonic calibration corrects that without changing
    the ranking.
"""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_model(random_state: int = 42) -> Pipeline:
    """Logistic regression baseline with standardized features."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_calibrated_model(random_state: int = 42) -> CalibratedClassifierCV:
    """Gradient boosting with isotonic probability calibration.

    The base estimator is fit and calibrated together via 5-fold CV inside
    ``CalibratedClassifierCV``, so no separate calibration set is required.
    """
    base = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.85,
        random_state=random_state,
    )
    return CalibratedClassifierCV(
        estimator=base,
        method="isotonic",
        cv=5,
    )
