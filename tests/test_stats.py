"""Tests for the bootstrap helpers.

These produce the intervals the report quotes, so an error here would not crash
anything — it would just publish confident-looking numbers that are wrong by a
predictable amount. That makes them worth checking against cases where the
right answer is known analytically.
"""

import numpy as np
import pytest

import parsimony
import stats
import train as T


class TestIntervalWidth:
    def test_percentiles_match_the_requested_confidence(self):
        """A uniform sample's 95% interval is [0.025, 0.975] by construction."""
        samples = np.linspace(0.0, 1.0, 100_001)
        low, high = stats._percentiles(samples, confidence=0.95)

        assert low == pytest.approx(0.025, abs=1e-3)
        assert high == pytest.approx(0.975, abs=1e-3)

    def test_a_wider_confidence_gives_a_wider_interval(self):
        samples = np.linspace(0.0, 1.0, 10_001)
        narrow = stats._percentiles(samples, confidence=0.50)
        wide = stats._percentiles(samples, confidence=0.99)

        assert wide[0] < narrow[0]
        assert wide[1] > narrow[1]

    def test_default_confidence_is_ninety_five_percent(self):
        assert stats.CONFIDENCE == 0.95


class TestAucInterval:
    def test_point_estimate_is_the_plain_auc(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 500)
        probs = rng.random(500)

        from sklearn.metrics import roc_auc_score

        assert stats.auc_ci(y, probs, n_boot=50)["auc"] == pytest.approx(
            roc_auc_score(y, probs)
        )

    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(1)
        y = np.concatenate([np.ones(200), np.zeros(800)])
        probs = rng.random(1000) + y * 0.5

        result = stats.auc_ci(y, probs, n_boot=200)
        assert result["ci_low"] < result["auc"] < result["ci_high"]

    def test_is_deterministic_under_a_fixed_seed(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 400)
        probs = rng.random(400)

        first = stats.auc_ci(y, probs, n_boot=100)
        second = stats.auc_ci(y, probs, n_boot=100)
        assert first == second


class TestPairedDifference:
    def test_identical_models_show_no_difference(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 500)
        probs = rng.random(500)

        result = stats.auc_difference_ci(y, probs, probs, n_boot=100)
        assert result["difference"] == pytest.approx(0.0)
        assert not result["excludes_zero"]

    def test_a_clearly_better_model_excludes_zero(self):
        rng = np.random.default_rng(4)
        y = np.concatenate([np.ones(300), np.zeros(700)])
        good = rng.random(1000) + y * 1.5
        noise = rng.random(1000)

        result = stats.auc_difference_ci(y, good, noise, n_boot=200)
        assert result["difference"] > 0
        assert result["excludes_zero"]


class TestYield:
    def test_perfect_ranking_finds_everything_at_prevalence(self):
        actual = np.array([1] * 20 + [0] * 80)
        probs = np.linspace(1.0, 0.0, 100)
        assert stats.yield_at_capacity(probs, actual, 0.2) == pytest.approx(1.0)

    def test_matches_the_evaluate_module(self):
        """Two implementations of the same statistic must not drift apart."""
        from evaluate import screening_yield

        rng = np.random.default_rng(5)
        actual = rng.integers(0, 2, 1000)
        probs = rng.random(1000)

        row = next(r for r in screening_yield(probs, actual, [0.2]))
        assert stats.yield_at_capacity(probs, actual, 0.2) == pytest.approx(
            row["share_of_all_cases_found"], abs=1e-4
        )


class TestEstimatorsAreNotConfused:
    """The parsimony ratio is only meaningful if both halves share a model.

    A refit alone cannot catch this: for two features the search and production
    configurations happen to agree to four decimal places. Comparing the
    parameters directly is what makes the distinction testable.
    """

    def test_production_estimator_matches_train(self):
        produced = parsimony.production_estimator().get_params()
        expected = T.build_estimators()["hist_gradient_boosting"].get_params()
        assert produced == expected

    def test_search_estimator_is_the_cheaper_one(self):
        search = parsimony.search_estimator().get_params()
        production = parsimony.production_estimator().get_params()
        assert search["max_iter"] < production["max_iter"]
        assert search != production

    def test_stopping_margin_is_pinned(self):
        """Loosening this silently would let the rule endorse any length."""
        assert parsimony.STOPPING_MARGIN == 0.005

    def test_reported_capacity_is_pinned(self):
        assert parsimony.REPORTED_CAPACITY == 0.20
