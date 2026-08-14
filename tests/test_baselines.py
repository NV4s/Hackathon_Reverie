"""Tests for the comparison against published screening guidelines.

This is the only place the project measures itself against something other than
its own choices, so the comparison has to be fair in a specific way: each model
must be scored at exactly the capacity the rule spends, or the headline
advantage is an artefact of giving the model more kits.
"""

import numpy as np
import pandas as pd
import pytest

import baselines


class TestRuleDefinitions:
    def _frame(self, ages, bmis):
        return pd.DataFrame({"Age": ages, "BMI": bmis})

    def test_uspstf_2021_needs_both_age_and_bmi(self):
        # Bands: 3 = 30-34 (too young), 4 = 35-39, 10 = 65-69, 11 = 70-74.
        X = self._frame([3, 4, 10, 11, 4], [30, 30, 30, 30, 20])
        mask = baselines.build_rules(X)["USPSTF 2021 (age 35-69, BMI>=25)"]["mask"]

        assert list(mask) == [False, True, True, False, False]

    def test_2021_rule_is_a_superset_of_the_2015_rule(self):
        """The 2021 update lowered the age floor; it did not narrow anything."""
        X = self._frame(list(range(1, 14)) * 3, [20, 26, 32] * 13)
        rules = baselines.build_rules(X)
        newer = rules["USPSTF 2021 (age 35-69, BMI>=25)"]["mask"]
        older = rules["USPSTF 2015 (age 40-69, BMI>=25)"]["mask"]

        assert (newer | older == newer).all()
        assert newer.sum() > older.sum()

    def test_age_rule_needs_no_equipment(self):
        rules = baselines.build_rules(self._frame([6], [20]))
        assert rules["Age 45 or over"]["equipment"] == "none"
        assert rules["USPSTF 2021 (age 35-69, BMI>=25)"]["equipment"] == "scale"

    def test_every_rule_cites_a_source(self):
        rules = baselines.build_rules(self._frame([6], [30]))
        for name, rule in rules.items():
            assert rule["source"], f"{name} has no cited source"


class TestMatchedCapacityComparison:
    def test_model_is_scored_at_the_rule_own_capacity(self):
        """The fairness of the whole comparison rests on this."""
        actual = np.array([1] * 20 + [0] * 80)
        # A rule that flags exactly the first 30 people.
        mask = np.array([True] * 30 + [False] * 70)
        rules = {"r": {"mask": mask, "equipment": "none", "source": "test"}}
        probs = {"m": np.linspace(1.0, 0.0, 100)}

        rows = baselines.compare(probs, rules, actual)
        assert rows[0]["share_flagged"] == pytest.approx(0.30)

    def test_model_recall_reflects_the_rule_capacity_not_a_larger_one(self):
        """Guards the comparison against quietly handing the model more kits.

        100 people, 20 cases, a perfect ranking, and a rule that flags only the
        first 10. At matched capacity the model can reach 10 of the 20 cases and
        no more. Scoring it at any wider capacity would inflate the advantage
        the report claims, so the expected recall is pinned exactly.
        """
        actual = np.array([1] * 20 + [0] * 80)
        mask = np.array([True] * 10 + [False] * 90)
        rules = {"r": {"mask": mask, "equipment": "none", "source": "test"}}
        probs = {"perfect": np.linspace(1.0, 0.0, 100)}

        row = baselines.compare(probs, rules, actual)[0]

        assert row["share_flagged"] == pytest.approx(0.10)
        assert row["models_at_same_capacity"]["perfect"]["recall"] == pytest.approx(0.5)

    def test_a_perfect_model_beats_a_blunt_rule(self):
        actual = np.array([1] * 20 + [0] * 80)
        # The rule flags half the queue and catches all 20 cases.
        mask = np.array([True] * 50 + [False] * 50)
        rules = {"r": {"mask": mask, "equipment": "none", "source": "test"}}
        # A perfect ranking also catches all 20, within the same 50 kits.
        probs = {"perfect": np.linspace(1.0, 0.0, 100)}

        row = baselines.compare(probs, rules, actual)[0]
        assert row["recall"] == 1.0
        assert row["models_at_same_capacity"]["perfect"]["recall"] == 1.0
        assert row["models_at_same_capacity"]["perfect"]["advantage_over_rule"] == 0.0

    def test_advantage_is_the_difference_in_recall(self):
        actual = np.array([1] * 10 + [0] * 90)
        mask = np.array([False] * 50 + [True] * 50)  # flags no cases at all
        rules = {"r": {"mask": mask, "equipment": "none", "source": "test"}}
        probs = {"good": np.linspace(1.0, 0.0, 100)}

        row = baselines.compare(probs, rules, actual)[0]
        assert row["recall"] == 0.0
        model = row["models_at_same_capacity"]["good"]
        assert model["advantage_over_rule"] == pytest.approx(model["recall"])


class TestPublishedBaselines:
    @pytest.fixture(scope="class")
    def published(self):
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parent.parent / "results" / "baselines.json"
        if not path.exists():
            pytest.skip("results/baselines.json missing -- run src/baselines.py")
        return json.loads(path.read_text())

    def test_compares_against_the_current_guideline(self, published):
        names = [row["rule"] for row in published["comparisons"]]
        assert any("USPSTF 2021" in name for name in names)

    def test_the_model_still_beats_the_current_guideline(self, published):
        """The report's strongest claim. If this reverses, the prose is wrong."""
        row = next(
            r for r in published["comparisons"] if "USPSTF 2021" in r["rule"]
        )
        for model, result in row["models_at_same_capacity"].items():
            assert result["advantage_over_rule"] > 0, (
                f"{model} no longer beats USPSTF 2021 at matched capacity"
            )

    def test_two_questions_beats_the_guideline_without_a_scale(self, published):
        """The guideline needs a scale; two spoken questions do not."""
        row = next(
            r for r in published["comparisons"] if "USPSTF 2021" in r["rule"]
        )
        assert row["equipment"] == "scale"
        assert row["models_at_same_capacity"]["two questions"]["recall"] > row["recall"]

    def test_capacity_matching_is_recorded(self, published):
        for row in published["comparisons"]:
            assert 0 < row["share_flagged"] <= 1
