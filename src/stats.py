"""Uncertainty estimates for the numbers the report publishes.

Every headline figure in this project is a point estimate on a single 50,736-row
test split. Without an interval a reader cannot tell which differences are real:
the gap between the two-question and seventeen-question models is roughly five
standard errors and clearly meaningful, while the gaps between consecutive
questions after the second are small enough to be noise. Reporting the first
without the second would be misleading.

The bootstrap is used rather than a closed form (Hanley-McNeil, DeLong) because
the same routine then applies unchanged to the screening-yield statistics, which
have no convenient analytic variance.

Paired comparisons resample *rows*, not models, so two models are always scored
on the same resampled people. That removes the shared sampling variation and is
why a paired interval on a difference is much tighter than the gap between two
independent intervals.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOTSTRAP = 1000
CONFIDENCE = 0.95


def _percentiles(samples: np.ndarray, confidence: float = CONFIDENCE) -> tuple:
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def auc_ci(
    y_true, probs, *, n_boot: int = N_BOOTSTRAP, seed: int = 42
) -> dict[str, float]:
    """Point estimate and percentile bootstrap interval for a single ROC-AUC."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)

    samples = []
    for idx in _resample_indices(len(y_true), n_boot, seed):
        resampled = y_true[idx]
        # A resample with only one class has no defined AUC; skip it.
        if resampled.min() == resampled.max():
            continue
        samples.append(roc_auc_score(resampled, probs[idx]))

    low, high = _percentiles(np.asarray(samples))
    return {
        "auc": float(roc_auc_score(y_true, probs)),
        "ci_low": low,
        "ci_high": high,
        "n_bootstrap": len(samples),
    }


def auc_difference_ci(
    y_true, probs_a, probs_b, *, n_boot: int = N_BOOTSTRAP, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap interval for AUC(a) - AUC(b).

    An interval excluding zero means the difference survives resampling; one
    straddling zero means the ordering of the two models is not established.
    """
    y_true = np.asarray(y_true)
    probs_a = np.asarray(probs_a)
    probs_b = np.asarray(probs_b)

    samples = []
    for idx in _resample_indices(len(y_true), n_boot, seed):
        resampled = y_true[idx]
        if resampled.min() == resampled.max():
            continue
        samples.append(
            roc_auc_score(resampled, probs_a[idx])
            - roc_auc_score(resampled, probs_b[idx])
        )

    samples_arr = np.asarray(samples)
    low, high = _percentiles(samples_arr)
    return {
        "difference": float(
            roc_auc_score(y_true, probs_a) - roc_auc_score(y_true, probs_b)
        ),
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0 or high < 0),
        "n_bootstrap": len(samples_arr),
    }


def yield_at_capacity(probs, actual, capacity: float) -> float:
    """Share of all positives found by testing the top-ranked `capacity` share."""
    probs = np.asarray(probs)
    actual = np.asarray(actual)
    total = actual.sum()
    if total == 0:
        return float("nan")

    n_tested = round(capacity * len(actual))
    ranked = actual[np.argsort(probs)[::-1]]
    return float(ranked[:n_tested].sum() / total)


def yield_ci(
    probs, actual, capacity: float, *, n_boot: int = N_BOOTSTRAP, seed: int = 42
) -> dict[str, float]:
    """Point estimate and bootstrap interval for the yield at a given capacity.

    This is the operational metric -- cases found per kit spent -- so it is the
    one a screening programme would actually plan against, and it deserves an
    interval at least as much as the AUC does.
    """
    probs = np.asarray(probs)
    actual = np.asarray(actual)

    samples = []
    for idx in _resample_indices(len(actual), n_boot, seed):
        if actual[idx].sum() == 0:
            continue
        samples.append(yield_at_capacity(probs[idx], actual[idx], capacity))

    low, high = _percentiles(np.asarray(samples))
    return {
        "capacity": capacity,
        "yield": yield_at_capacity(probs, actual, capacity),
        "ci_low": low,
        "ci_high": high,
        "n_bootstrap": len(samples),
    }
