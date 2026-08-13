"""Tests for the screening yield curve.

This is the number the report leads with and the one a programme manager would
actually act on ("test the top 20%, find half the cases"). Its arithmetic is
simple enough to be checked against cases where the right answer is known
exactly, which is what these tests do.
"""

import numpy as np
import pytest

from evaluate import screening_yield


def _row(rows, capacity):
    return next(r for r in rows if r["capacity"] == capacity)


class TestScreeningYield:
    def test_perfect_ranking_finds_every_case_at_exactly_prevalence(self):
        """100 people, 20 cases, a model that sorts all of them first.

        Testing the top 20% must then find 100% of cases, at 5x random.
        """
        actual = np.array([1] * 20 + [0] * 80)
        probs = np.linspace(1.0, 0.0, 100)  # descending: cases rank first

        row = _row(screening_yield(probs, actual, [0.2]), 0.2)

        assert row["cases_found"] == 20
        assert row["share_of_all_cases_found"] == 1.0
        assert row["positive_rate_among_tested"] == 1.0
        assert row["lift_vs_random"] == pytest.approx(5.0)

    def test_worst_possible_ranking_finds_nothing(self):
        actual = np.array([1] * 20 + [0] * 80)
        probs = np.linspace(0.0, 1.0, 100)  # ascending: cases rank last

        row = _row(screening_yield(probs, actual, [0.2]), 0.2)

        assert row["cases_found"] == 0
        assert row["lift_vs_random"] == 0.0

    def test_uninformative_ranking_scores_about_one_lift(self):
        rng = np.random.default_rng(0)
        actual = rng.integers(0, 2, 4000)
        probs = rng.random(4000)

        row = _row(screening_yield(probs, actual, [0.5]), 0.5)

        assert row["lift_vs_random"] == pytest.approx(1.0, abs=0.1)

    def test_testing_everyone_finds_everyone(self):
        actual = np.array([1] * 30 + [0] * 70)
        probs = np.linspace(1.0, 0.0, 100)

        row = _row(screening_yield(probs, actual, [1.0]), 1.0)

        assert row["cases_found"] == 30
        assert row["share_of_all_cases_found"] == 1.0
        assert row["lift_vs_random"] == pytest.approx(1.0)

    def test_yield_never_decreases_as_capacity_grows(self):
        rng = np.random.default_rng(1)
        actual = rng.integers(0, 2, 1000)
        probs = rng.random(1000)

        rows = screening_yield(probs, actual, [0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
        found = [r["cases_found"] for r in rows]

        assert found == sorted(found)

    def test_lift_is_consistent_with_the_counts(self):
        """Guards the derived field against drifting from what it summarises."""
        rng = np.random.default_rng(2)
        actual = rng.integers(0, 2, 500)
        probs = rng.random(500)

        for row in screening_yield(probs, actual, [0.2, 0.5]):
            expected = row["cases_found"] / row["cases_found_if_random"]
            assert row["lift_vs_random"] == pytest.approx(expected, abs=1e-3)
            assert row["people_tested"] == round(row["capacity"] * len(actual))
