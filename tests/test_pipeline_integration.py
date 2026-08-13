"""End-to-end checks that refit a model and compare against published results.

The rest of the suite reads results/*.json and checks the write-up agrees with
it. That cannot notice if the *model* changes, because a changed model does not
rewrite those files until the pipeline is rerun.

These tests close that gap. They refit the two-question model -- the cheapest
one in the project, a few seconds on the full dataset -- and assert it still
reproduces the number the report publishes. Anything that alters the seed, the
estimator, the split, or the preprocessing will move that number and fail here.

Marked slow: they need the downloaded dataset.
"""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import parsimony
import preprocess as P


class TestSeedIsPinned:
    """Cheap guard: the seed is a literal, so a mutation cannot move both sides."""

    def test_random_state(self):
        assert P.RANDOM_STATE == 42

    def test_test_size(self):
        assert P.TEST_SIZE == 0.2


QUESTIONS = ["GenHlth", "Age"]


@pytest.fixture(scope="module")
def two_question_fit(dataset):
    """Refit GenHlth + Age exactly as export_tool.py does."""
    X_train, X_test, y_train, y_test = P.get_split(dataset)

    pipeline = P.make_pipeline(QUESTIONS, parsimony.production_estimator())
    pipeline.fit(X_train[QUESTIONS], y_train)

    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test[QUESTIONS])[:, 1])
    return pipeline, auc


@pytest.fixture(scope="module")
def refit_auc(two_question_fit):
    return two_question_fit[1]


@pytest.mark.slow
class TestTwoQuestionModelReproduces:
    def test_matches_the_published_auc(self, refit_auc, results):
        """The headline two-question result must be reproducible on demand."""
        published = next(
            h
            for h in results["parsimony_results"]["history"]
            if h["n_questions"] == 2
        )["test_roc_auc"]

        assert refit_auc == pytest.approx(published, abs=1e-3), (
            f"refit gives {refit_auc:.4f}, report publishes {published:.4f}. "
            "Something changed the model, the split, or the preprocessing."
        )

    def test_beats_random_ranking_by_a_wide_margin(self, refit_auc):
        assert refit_auc > 0.70

    def test_lookup_table_scores_match_a_live_model(self, two_question_fit, results):
        """The shipped tool must agree with the model it claims to embed."""
        pipeline, _ = two_question_fit

        cells = results["lookup_table"]["table"]
        grid = pd.DataFrame(
            [{"GenHlth": c["genHlth"], "Age": c["age"]} for c in cells]
        )
        live = pipeline.predict_proba(grid[QUESTIONS])[:, 1]

        # Compared against rawScore: `score` carries the survivorship floor,
        # which is a deliberate post-hoc correction the model does not make.
        for cell, score in zip(cells, live, strict=True):
            assert score == pytest.approx(cell["rawScore"], abs=1e-3), (
                f"cell (GenHlth={cell['genHlth']}, Age={cell['age']}) "
                f"published raw {cell['rawScore']}, live model gives {score:.4f}"
            )
