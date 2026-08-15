"""Tests for the NHANES external validation.

The validation is the only place the project checks itself against a
laboratory outcome, so the arithmetic that gets it there deserves the same
scrutiny as the model. Two things are easy to get silently wrong:

  * the age harmonisation, because an off-by-one in the band mapping shifts
    every NHANES respondent by five years and still produces a plausible AUC;
  * the undiagnosed comparison, because it is the project's headline negative
    result and a reversed subtraction would turn it into a positive one.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import external_validation as EV

ROOT = Path(__file__).resolve().parent.parent


class TestAgeToBand:
    """NHANES reports age in years; the card is indexed by BRFSS band."""

    def test_band_edges(self):
        # Band 1 is 18-24, band 2 starts at 25, and each band spans 5 years.
        assert EV.age_to_band(18) == 1
        assert EV.age_to_band(24) == 1
        assert EV.age_to_band(25) == 2
        assert EV.age_to_band(29) == 2
        assert EV.age_to_band(30) == 3

    def test_top_code(self):
        # NHANES top-codes at 80, and BRFSS band 13 is "80 or older", so the
        # top code costs nothing here.
        assert EV.age_to_band(79) == 12
        assert EV.age_to_band(80) == 13
        assert EV.age_to_band(99) == 13

    def test_monotonic_and_in_range(self):
        bands = [EV.age_to_band(age) for age in range(18, 101)]
        assert bands == sorted(bands)
        assert min(bands) == 1
        assert max(bands) == 13

    def test_every_band_reachable(self):
        # A mapping that skipped a band would send NHANES respondents to card
        # cells that were never exercised, and the lookup would raise.
        produced = {EV.age_to_band(age) for age in range(18, 101)}
        assert produced == set(range(1, 14))


class TestUndiagnosedTest:
    """The comparison that decides the project's headline limitation."""

    @staticmethod
    def frame(lab, self_reported):
        df = pd.DataFrame({"lab_positive": lab, "self_reported": self_reported})
        positive = (df.lab_positive == 1) & (df.self_reported == 0)
        df["undiagnosed"] = positive.astype(int)
        return df

    def test_counts_partition_the_lab_positive_group(self):
        df = self.frame([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
        probs = np.array([0.9, 0.8, 0.2, 0.5, 0.1])

        result = EV.undiagnosed_test(df, probs)

        assert result["n_lab_positive"] == 3
        total = result["n_diagnosed"] + result["n_undiagnosed"]
        assert total == result["n_lab_positive"]

    def test_gap_is_diagnosed_minus_undiagnosed(self):
        df = self.frame([1] * 10, [1] * 5 + [0] * 5)
        # The five diagnosed score highest, so they are caught and the
        # undiagnosed are not.
        probs = np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.05, 0.04, 0.03, 0.02, 0.01])

        result = EV.undiagnosed_test(df, probs)

        assert result["recall_gap"] == pytest.approx(
            result["caught_at_20pct_diagnosed"] - result["caught_at_20pct_undiagnosed"]
        )
        assert result["recall_gap"] > 0

    def test_no_gap_when_the_card_cannot_tell_them_apart(self):
        # Interleaved scores: being diagnosed carries no signal, so the AUC
        # separating the groups should sit at chance and the gap at zero.
        df = self.frame([1] * 10, [1, 0] * 5)
        probs = np.array([0.9, 0.9, 0.7, 0.7, 0.5, 0.5, 0.3, 0.3, 0.1, 0.1])

        result = EV.undiagnosed_test(df, probs)

        assert result["auc_separating_diagnosed_from_not"] == pytest.approx(0.5)
        assert result["recall_gap"] == pytest.approx(0.0)

    def test_reports_the_result_whichever_way_it_falls(self):
        """A reversed gap must be reported, not clamped or hidden.

        If the card ever ranked undiagnosed people *higher*, that is a finding.
        A test asserting the gap is positive would make the good outcome a
        failure, so the assertion is on the arithmetic instead.
        """
        df = self.frame([1] * 10, [0] * 5 + [1] * 5)
        probs = np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.05, 0.04, 0.03, 0.02, 0.01])

        result = EV.undiagnosed_test(df, probs)

        assert result["recall_gap"] < 0
        assert (
            result["caught_at_20pct_undiagnosed"]
            > result["caught_at_20pct_diagnosed"]
        )


class TestPublishedValidation:
    """Checks against the committed results file, when it exists."""

    @pytest.fixture
    def published(self):
        path = ROOT / "results" / "external_validation.json"
        if not path.exists():
            pytest.skip("run `python src/external_validation.py` first")
        return json.loads(path.read_text())

    def test_threshold_is_the_diagnostic_one(self, published):
        # 6.5% is the ADA diagnostic cut-point. Moving it would silently
        # redefine every case count in the validation.
        assert EV.HBA1C_DIABETES_THRESHOLD == 6.5
        assert "6.5" in published["lab_threshold"]

    def test_pooled_size_is_the_sum_of_the_cycles(self, published):
        per_cycle = sum(row["lab"]["n"] for row in published["per_cycle"])
        assert per_cycle == published["n_pooled"]
        assert published["pooled"]["lab"]["n"] == published["n_pooled"]

    def test_card_beats_chance_on_the_lab_outcome(self, published):
        lab = published["pooled"]["lab"]
        assert lab["ci_low"] > 0.5, "the interval should exclude chance"
        assert lab["lift_vs_random"] > 1.0

    def test_undiagnosed_group_is_non_empty(self, published):
        # The whole point of using NHANES is that this group exists. If a
        # merge change emptied it, the headline finding would vanish silently.
        test = published["undiagnosed_test"]
        assert test["n_undiagnosed"] > 0
        assert test["n_undiagnosed"] < test["n_lab_positive"]

    def test_recall_gap_matches_its_components(self, published):
        test = published["undiagnosed_test"]
        assert test["recall_gap"] == pytest.approx(
            test["caught_at_20pct_diagnosed"] - test["caught_at_20pct_undiagnosed"],
            abs=1e-4,
        )
