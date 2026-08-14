"""Tests for the subgroup equity audit.

The audit exists to catch a failure the average metrics cannot see: a group
whose diabetic members are reached less often than another's. These tests check
the arithmetic against cases with known answers, and assert the properties the
report's fairness claims depend on.
"""

import numpy as np
import pytest

import fairness


class TestAuditArithmetic:
    def test_perfect_parity_reports_no_gap(self, monkeypatch):
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_SIZE", 10)
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_CASES", 2)

        actual = np.array([1, 1, 0, 0] * 10)
        probs = np.array([0.9, 0.9, 0.1, 0.1] * 10)
        mask_a = np.array([True] * 20 + [False] * 20)

        result = fairness.audit(
            probs, actual, {"Axis": {"A": mask_a, "B": ~mask_a}}, threshold=0.5
        )
        assert result["Axis"]["recall_gap"] == 0.0
        for row in result["Axis"]["groups"].values():
            assert row["recall"] == 1.0

    def test_detects_a_group_that_is_never_reached(self, monkeypatch):
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_SIZE", 10)
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_CASES", 2)

        actual = np.array([1, 1, 0, 0] * 10)
        # Group A scores high, group B scores low, same underlying cases.
        probs = np.array([0.9, 0.9, 0.9, 0.9] * 5 + [0.1, 0.1, 0.1, 0.1] * 5)
        mask_a = np.array([True] * 20 + [False] * 20)

        result = fairness.audit(
            probs, actual, {"Axis": {"A": mask_a, "B": ~mask_a}}, threshold=0.5
        )
        assert result["Axis"]["groups"]["A"]["recall"] == 1.0
        assert result["Axis"]["groups"]["B"]["recall"] == 0.0
        assert result["Axis"]["recall_gap"] == 1.0

    def test_calibration_gap_sign_is_meaningful(self, monkeypatch):
        """Positive means risk overstated; negative means understated."""
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_SIZE", 10)
        monkeypatch.setattr(fairness, "MIN_SUBGROUP_CASES", 2)

        actual = np.array([1] * 5 + [0] * 15)  # true rate 0.25
        probs = np.full(20, 0.60)  # overstated
        mask = np.ones(20, dtype=bool)

        result = fairness.audit(
            probs, actual, {"Axis": {"A": mask, "B": mask}}, threshold=0.5
        )
        assert result["Axis"]["groups"]["A"]["calibration_gap"] == pytest.approx(0.35)

    def test_small_groups_are_dropped(self):
        """Reporting a recall gap from 12 people would be noise, not a finding."""
        actual = np.array([1] * 4 + [0] * 6)
        probs = np.linspace(0, 1, 10)
        mask = np.ones(10, dtype=bool)

        result = fairness.audit(
            probs, actual, {"Axis": {"A": mask, "B": mask}}, threshold=0.5
        )
        assert result == {}


class TestThresholds:
    def test_audit_capacity_is_pinned(self):
        assert fairness.CAPACITY == 0.20

    def test_audits_the_deployed_tier(self):
        """Auditing a tier the recommendation does not use would be theatre."""
        assert fairness.TIER == "conversation"

    def test_size_floors_are_not_trivially_low(self):
        assert fairness.MIN_SUBGROUP_SIZE >= 100
        assert fairness.MIN_SUBGROUP_CASES >= 20


class TestPublishedFairnessResults:
    def test_shipped_card_calibration_stays_within_a_stated_bound(
        self, results_fairness
    ):
        """The card is a two-question form, so its calibration is looser than
        the 17-question model's. The report states gaps reaching -0.0172; this
        pins a bound tight enough that a drift large enough to reorder a queue
        would fail, and honest about the short form's real cost."""
        for axis in results_fairness["axes"].values():
            for label, row in axis["groups"].items():
                assert abs(row["calibration_gap"]) < 0.02, (
                    f"{label} calibration gap is {row['calibration_gap']}"
                )

    def test_the_reference_model_is_better_calibrated_than_the_card(
        self, results_fairness
    ):
        """The report attributes the card's looser calibration to the short
        form rather than to the approach. That claim is checkable."""
        card = max(
            abs(row["calibration_gap"])
            for axis in results_fairness["axes"].values()
            for row in axis["groups"].values()
        )
        reference = max(
            abs(row["calibration_gap"])
            for axis in results_fairness["reference_axes"].values()
            for row in axis["groups"].values()
        )
        assert reference < card, (
            "the 17-question model is no longer better calibrated than the "
            "card, so the report's explanation for the gap is wrong"
        )

    def test_the_audit_covers_what_actually_ships(self, results_fairness):
        """Auditing the 17-question model would examine something no site runs."""
        assert "two-question card" in results_fairness["audited"]
        assert "reference_axes" in results_fairness

    def test_the_uninsured_gap_is_still_reported(self, results_fairness):
        """The report singles this out; if it closes, the prose must change."""
        care = results_fairness["axes"]["Access to care"]["groups"]
        assert care["No coverage"]["recall"] < care["Has coverage"]["recall"]

    def test_every_axis_has_at_least_two_comparable_groups(self, results_fairness):
        for axis, payload in results_fairness["axes"].items():
            assert len(payload["groups"]) >= 2, f"{axis} has nothing to compare"

    def test_audit_ran_at_the_documented_capacity(self, results_fairness):
        assert results_fairness["capacity"] == fairness.CAPACITY
