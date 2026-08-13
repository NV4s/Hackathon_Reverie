"""Tests for the feature tiering, which is the project's central claim.

The whole argument rests on the tiers meaning what they say: that the
conversation tier really is answerable without equipment, and that each tier
strictly contains the one below it. If that breaks, every number in the report
becomes a comparison between two things that are not what they are labelled.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import preprocess as P


class TestFeatureTiers:
    def test_tiers_are_strictly_nested(self):
        """Each tier must add to the one below, never swap features out.

        The report reads tier differences as "what this equipment buys". That
        reading is only valid if the tiers are cumulative.
        """
        conversation = set(P.FEATURE_SETS["conversation"])
        plus_scale = set(P.FEATURE_SETS["plus_scale"])
        plus_clinical = set(P.FEATURE_SETS["plus_clinical"])

        assert conversation < plus_scale
        assert plus_scale < plus_clinical

    def test_tier_increments_are_what_they_claim(self):
        """plus_scale adds exactly BMI; plus_clinical adds exactly the 3 clinical."""
        added_by_scale = set(P.FEATURE_SETS["plus_scale"]) - set(
            P.FEATURE_SETS["conversation"]
        )
        added_by_clinical = set(P.FEATURE_SETS["plus_clinical"]) - set(
            P.FEATURE_SETS["plus_scale"]
        )

        assert added_by_scale == {"BMI"}
        assert added_by_clinical == {"HighBP", "HighChol", "CholCheck"}

    def test_no_duplicate_features_within_a_tier(self):
        for name, features in P.FEATURE_SETS.items():
            assert len(features) == len(set(features)), f"{name} has duplicates"

    def test_conversation_tier_needs_no_equipment(self):
        """BMI and the clinical measures must never leak into the free tier."""
        needs_equipment = {"BMI", "HighBP", "HighChol", "CholCheck"}
        assert not needs_equipment & set(P.FEATURE_SETS["conversation"])

    def test_every_feature_is_typed(self):
        """A feature in no type list would be silently dropped by the transformer.

        ColumnTransformer uses remainder="drop", so an unclassified column
        vanishes from the model without any error. This is the test that
        catches that.
        """
        typed = set(P.ORDINAL_FEATURES + P.CONTINUOUS_FEATURES + P.BINARY_FEATURES)
        for name, features in P.FEATURE_SETS.items():
            untyped = set(features) - typed
            assert not untyped, f"{name} has unclassified features: {untyped}"

    def test_type_lists_do_not_overlap(self):
        ordinal = set(P.ORDINAL_FEATURES)
        continuous = set(P.CONTINUOUS_FEATURES)
        binary = set(P.BINARY_FEATURES)
        assert not ordinal & continuous
        assert not ordinal & binary
        assert not continuous & binary


class TestPreprocessor:
    def _frame(self, features, rows=40):
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {f: rng.integers(0, 2, rows) if f in P.BINARY_FEATURES
                else rng.integers(1, 6, rows)
             for f in features}
        )

    def test_keeps_every_requested_column(self):
        """No feature should be dropped by remainder='drop'."""
        for name, features in P.FEATURE_SETS.items():
            X = self._frame(features)
            out = P.build_preprocessor(features).fit_transform(X)
            assert out.shape[1] == len(features), (
                f"{name}: {len(features)} in, {out.shape[1]} out"
            )

    def test_scales_numeric_but_not_binary(self):
        """Binary flags pass through as 0/1; numerics get standardised."""
        features = ["Age", "Sex"]
        X = pd.DataFrame({"Age": [1, 5, 9, 13] * 5, "Sex": [0, 1, 0, 1] * 5})
        out = P.build_preprocessor(features).fit_transform(X)

        # Column order is numeric-then-binary, per build_preprocessor.
        assert np.isclose(out[:, 0].mean(), 0, atol=1e-9)
        assert np.isclose(out[:, 0].std(), 1, atol=1e-9)
        assert set(np.unique(out[:, 1])) <= {0.0, 1.0}

    def test_pipeline_is_fittable(self):
        features = P.FEATURE_SETS["conversation"]
        X = self._frame(features)
        y = pd.Series([0, 1] * (len(X) // 2))
        pipeline = P.make_pipeline(features, LogisticRegression(max_iter=200))
        pipeline.fit(X, y)
        assert pipeline.predict_proba(X).shape == (len(X), 2)


class TestCodebookLabels:
    def test_label_maps_cover_their_full_code_range(self):
        assert set(P.AGE_BANDS) == set(range(1, 14))
        assert set(P.GENHLTH_LABELS) == set(range(1, 6))
        assert set(P.INCOME_BANDS) == set(range(1, 9))
        assert set(P.EDUCATION_LABELS) == set(range(1, 7))

    def test_labels_are_unique(self):
        for mapping in (P.AGE_BANDS, P.GENHLTH_LABELS, P.INCOME_BANDS):
            assert len(set(mapping.values())) == len(mapping)


@pytest.mark.slow
class TestAgainstRealData:
    def test_shape_and_cleanliness(self, dataset):
        assert len(dataset) == 253680
        assert P.TARGET in dataset.columns
        assert "ID" not in dataset.columns, "the row identifier must be dropped"
        assert dataset.isna().sum().sum() == 0

    def test_all_tier_features_exist_in_the_data(self, dataset):
        for name, features in P.FEATURE_SETS.items():
            missing = set(features) - set(dataset.columns)
            assert not missing, f"{name} references missing columns: {missing}"

    def test_split_is_stratified_and_deterministic(self, dataset):
        X_train, X_test, y_train, y_test = P.get_split(dataset)

        assert len(X_train) + len(X_test) == len(dataset)
        assert abs(y_train.mean() - y_test.mean()) < 0.001

        again = P.get_split(dataset)
        assert list(again[3].index) == list(y_test.index)

    def test_train_and_test_do_not_overlap(self, dataset):
        X_train, X_test, _, _ = P.get_split(dataset)
        assert not set(X_train.index) & set(X_test.index)
