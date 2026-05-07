"""Synthetic credit portfolio generator.

Produces a tabular dataset with borrower-level features and a binary default label.
The data-generating process is intentionally simple but includes:
  - correlated continuous features (income, debt, utilization)
  - a categorical employment status feature
  - a non-linear interaction between debt-to-income and credit history length
  - a base default rate around 8%

The point of using synthetic data is to keep the demo self-contained and to ensure
the calibration story is reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_credit_data(
    n_samples: int = 10_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic credit portfolio.

    Parameters
    ----------
    n_samples : int
        Number of borrowers to simulate.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: age, income, debt_to_income, credit_history_years,
        utilization, num_open_accounts, employment_status, default.
    """
    rng = np.random.default_rng(random_state)

    age = rng.normal(loc=42, scale=12, size=n_samples).clip(18, 80)

    # Income loosely correlates with age (capped log-normal-ish distribution)
    income_base = rng.lognormal(mean=10.8, sigma=0.45, size=n_samples)
    income = (income_base * (0.6 + 0.01 * age)).clip(15_000, 500_000)

    # Debt-to-income: most borrowers reasonable, fat right tail
    debt_to_income = rng.beta(a=2.0, b=5.0, size=n_samples) * 0.9

    credit_history_years = (age - 18 - rng.exponential(scale=4, size=n_samples)).clip(0, 60)

    utilization = rng.beta(a=2.0, b=4.0, size=n_samples)

    num_open_accounts = rng.poisson(lam=4.5, size=n_samples).clip(0, 25)

    employment_status = rng.choice(
        ["employed", "self_employed", "unemployed", "retired"],
        size=n_samples,
        p=[0.70, 0.15, 0.07, 0.08],
    )

    # Latent default risk: linear part + non-linear interaction + categorical effect
    employment_effect = pd.Series(employment_status).map({
        "employed": 0.0,
        "self_employed": 0.4,
        "unemployed": 1.6,
        "retired": -0.2,
    }).to_numpy()

    linear = (
        -3.2
        + 3.0 * debt_to_income
        + 1.8 * utilization
        - 0.015 * credit_history_years
        - 1.2e-6 * income
        + employment_effect
    )

    # Non-linear interaction: high DTI matters more for thin credit files
    interaction = 1.5 * debt_to_income * np.exp(-credit_history_years / 8.0)

    logit = linear + interaction
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    default = (rng.uniform(size=n_samples) < prob_default).astype(int)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "debt_to_income": debt_to_income,
        "credit_history_years": credit_history_years,
        "utilization": utilization,
        "num_open_accounts": num_open_accounts,
        "employment_status": employment_status,
        "default": default,
    })

    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the target column.

    Categorical columns are one-hot encoded with drop_first=True so that the
    resulting matrix is suitable for both linear and tree-based models.
    """
    target = df["default"].astype(int)
    features = df.drop(columns=["default"])
    features = pd.get_dummies(features, columns=["employment_status"], drop_first=True)
    # Ensure all columns are float for sklearn
    features = features.astype(float)
    return features, target


if __name__ == "__main__":
    sample = generate_credit_data(n_samples=2_000)
    print(sample.head())
    print(f"\nDefault rate: {sample['default'].mean():.3%}")
    print(f"Shape: {sample.shape}")
