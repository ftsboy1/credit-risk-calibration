# Methodology

## Why focus on calibration?

In credit risk, two models with the same AUC can produce very different downstream
decisions. A model that ranks borrowers correctly but assigns systematically inflated
default probabilities will:

- Overstate expected loss, leading to over-conservative pricing.
- Inflate required capital reserves under IFRS 9 / CECL-style frameworks.
- Mislead any decision rule that converts probability to dollar amounts.

Discrimination metrics (AUC, KS) ignore this. Calibration metrics (Brier score,
ECE) capture it. This demo treats both as first-class.

## Data-generating process

The synthetic portfolio in `src/data_generator.py` is intentionally simple but not
trivial. It contains:

- **Borrower features** drawn from realistic-looking distributions: lognormal
  income, beta-distributed debt-to-income and utilization, Poisson account counts,
  a categorical employment status.
- **Mild correlations**, e.g., income loosely tracks age.
- **A non-linear interaction**: high debt-to-income matters more for borrowers
  with shorter credit history. This is the structure a tree-based model can
  exploit but a plain logistic regression cannot.
- **A base default rate around 8%**, which is in the realistic range for an
  unsecured consumer portfolio.

The labels are sampled from the true probabilities, so there is genuine Bayes-optimal
uncertainty in the data — no perfect classifier is achievable.

## Models

### Baseline: logistic regression with standardization

Logistic regression is the workhorse of credit scoring. It is well-calibrated by
construction when the linear-logit assumption holds, interpretable via coefficients,
and easy to monitor in production. Features are standardized before fitting so that
L2 regularization treats all features on a comparable scale.

### Improved: gradient boosting + isotonic calibration

Gradient boosting captures the non-linear interaction the baseline cannot. However,
gradient boosting trained with log-loss on imbalanced data tends to produce
probabilities that are pushed toward 0 or 1 — sharper than reality.

To fix this, the model is wrapped in `CalibratedClassifierCV` with `method="isotonic"`
and 5-fold cross-validation. Isotonic regression is a non-parametric monotone
transform that re-maps raw scores onto well-calibrated probabilities without changing
the ranking. Cross-validation is used so no extra holdout is needed.

## Metrics

| Metric | Direction | What it measures |
| --- | --- | --- |
| AUC | higher is better | Probability that a random defaulter is ranked above a random non-defaulter. |
| KS | higher is better | Maximum gap between the score CDFs of defaulters and non-defaulters. Standard in credit risk. |
| Brier score | lower is better | Mean squared error between predicted probability and outcome. Decomposes into calibration + refinement. |
| Expected Calibration Error | lower is better | Average gap between predicted probability and observed default rate, weighted across 10 equal-width bins. |

## Reading the reliability diagram

The reliability diagram plots, for each probability bin, the **mean predicted
probability** on the x-axis against the **observed default rate** on the y-axis.
A perfectly calibrated model lies on the diagonal. A point that sits below the
diagonal indicates the model is overestimating risk in that bucket; above the
diagonal means underestimating.

The expected pattern in this demo is:

- The baseline tracks the diagonal reasonably but loses some discrimination on
  the non-linear interaction term.
- The calibrated GBM matches the diagonal closely while also separating
  defaulters from non-defaulters more sharply, yielding lower Brier and ECE.

## What this demo does not do

- It does not tune hyperparameters with a held-out validation set. The
  hyperparameters in `src/model.py` are fixed, sensible defaults.
- It does not evaluate sub-population fairness (e.g., across age bands or
  employment categories). That is a separate analysis worth doing on real data.
- It does not report confidence intervals on the metrics. With 3,000 test samples
  these would be informative; bootstrap CIs are a natural next step.
