"""Tests for the model exported to the browser.

The page scores people using coefficients rather than scikit-learn, so the
thing that can go wrong is not "the model is bad" but "the page is computing
something else and saying it confidently". These tests guard the join between
the two.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import export_model as EM
import preprocess as P

ROOT = Path(__file__).resolve().parent.parent


class TestFieldSpec:
    """The spec that decides what gets collected and how a CSV is read."""

    def test_covers_exactly_the_modelled_features(self):
        # Neither direction is harmless: a missing field is scored but never
        # asked, an extra one is asked but never scored.
        assert set(EM.FIELD_SPEC) == set(P.FEATURE_SETS[EM.TIER])

    def test_validate_accepts_the_real_feature_list(self):
        EM._validate_field_spec(P.FEATURE_SETS[EM.TIER])

    def test_rejects_a_missing_field(self):
        with pytest.raises(ValueError, match="no input field"):
            EM._validate_field_spec([*P.FEATURE_SETS[EM.TIER], "InventedFeature"])

    def test_rejects_a_field_for_an_unmodelled_feature(self):
        with pytest.raises(ValueError, match="unmodelled"):
            EM._validate_field_spec(P.FEATURE_SETS[EM.TIER][:-1])

    def test_aliases_are_unambiguous(self):
        """No alias may name two features.

        Duplicated aliases do not raise anywhere: the column simply routes to
        whichever feature is checked first, so an uploaded file would be
        scored against the wrong question.
        """
        seen = {}
        for feature, spec in EM.FIELD_SPEC.items():
            for alias in [*spec["aliases"], feature.lower()]:
                assert seen.setdefault(alias.lower(), feature) == feature

    def test_every_field_declares_a_kind_and_label(self):
        for feature, spec in EM.FIELD_SPEC.items():
            assert spec["kind"] in {"band", "number", "binary"}, feature
            assert spec["label"], feature


class TestPublishedWeights:
    """Checks against the exported JSON the page actually embeds."""

    @pytest.fixture
    def weights(self):
        path = ROOT / "results" / "model_weights.json"
        if not path.exists():
            pytest.skip("run `python src/export_model.py` first")
        return json.loads(path.read_text())

    def test_round_trip_error_is_negligible(self, weights):
        # export_model.py refuses to write above 1e-9. This pins that promise
        # to the committed file rather than to the run that produced it.
        assert weights["max_round_trip_error"] < 1e-9

    def test_one_field_per_feature(self, weights):
        names = [field["name"] for field in weights["fields"]]
        assert sorted(names) == sorted(P.FEATURE_SETS[EM.TIER])
        assert len(names) == len(set(names))

    def test_binary_fields_pass_through_unscaled(self, weights):
        for field in weights["fields"]:
            if field["kind"] == "binary":
                assert field["mean"] == 0.0
                assert field["scale"] == 1.0

    def test_population_mean_is_a_real_answer(self, weights):
        """The fallback for an unanswered question must be answerable.

        This is what stops a binary question defaulting to the scaler's mean
        of 0, which reads as "no" rather than "average".
        """
        for field in weights["fields"]:
            mean = field["populationMean"]
            if field["kind"] == "binary":
                assert 0.0 <= mean <= 1.0, field["name"]
            else:
                assert mean > 0, field["name"]

    def test_scales_are_usable_as_divisors(self, weights):
        for field in weights["fields"]:
            assert field["scale"] > 0, field["name"]

    def test_baseline_sits_between_zero_and_the_population_rate(self, weights):
        # Non-linearity puts the average person below the average risk; see
        # export_model.baseline_risk. What matters is that it is neither
        # collapsed to zero nor pinned at the prevalence by accident.
        assert 0.03 < weights["baseline_risk"] < weights["population_prevalence"]

    def test_baseline_recomputes_from_the_published_fields(self, weights):
        assert EM.baseline_risk(weights) == pytest.approx(
            weights["baseline_risk"], abs=5e-5
        )


class TestScoringMatchesTheBrowser:
    """The arithmetic the page runs, reproduced here on the published weights."""

    @pytest.fixture
    def weights(self):
        path = ROOT / "results" / "model_weights.json"
        if not path.exists():
            pytest.skip("run `python src/export_model.py` first")
        return json.loads(path.read_text())

    @staticmethod
    def score(weights, answers):
        logit = weights["intercept"]
        for field in weights["fields"]:
            value = answers.get(field["name"], field["populationMean"])
            logit += field["coefficient"] * (value - field["mean"]) / field["scale"]
        return 1.0 / (1.0 + np.exp(-logit))

    def test_worse_self_rated_health_never_lowers_the_estimate(self, weights):
        scores = [self.score(weights, {"GenHlth": g}) for g in range(1, 6)]
        assert scores == sorted(scores)

    def test_probabilities_stay_in_range_at_the_extremes(self, weights):
        extremes = {}
        for field in weights["fields"]:
            worst = field["max"] if field["kind"] == "number" else 1
            extremes[field["name"]] = worst
        assert 0.0 < self.score(weights, extremes) < 1.0
        assert 0.0 < self.score(weights, {}) < 1.0

    def test_answering_nothing_gives_the_published_baseline(self, weights):
        assert self.score(weights, {}) == pytest.approx(
            weights["baseline_risk"], abs=5e-5
        )
