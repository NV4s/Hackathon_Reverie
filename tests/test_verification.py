"""Tests for the tuning search and the verification receipt.

The receipt is what turns "every number is reproducible" from a claim into
something a reader can check, so its own logic needs to be trustworthy: it must
actually fail when the prose and the data disagree, rather than printing a
reassuring number regardless.
"""

import json

import pytest

import receipt
import tune


class TestTuningSearch:
    def test_search_space_covers_the_deployed_model(self):
        assert "hist_gradient_boosting" in tune.SEARCH_SPACES

    def test_search_space_brackets_the_hand_picked_values(self):
        """The search must be able to overturn the defaults, not just agree.

        train.py uses max_iter=300, learning_rate=0.06. If the ranges did not
        span those, the comparison would be rigged in one direction or other.
        """
        space = tune.SEARCH_SPACES["hist_gradient_boosting"]
        low, high = space["model__max_iter"].support()
        assert low < 300 < high

        rates = space["model__learning_rate"]
        assert rates.ppf(0.0) < 0.06 < rates.ppf(1.0)

    def test_uses_training_split_only(self):
        """The docstring promises the test set is never read."""
        source = (tune.Path(tune.__file__)).read_text()
        assert "X_test" not in source
        assert "y_test" not in source

    def test_candidate_budget_is_not_token(self):
        assert tune.N_CANDIDATES >= 20


class TestPublishedTuning:
    def test_search_actually_ran_at_full_budget(self, results_tuning):
        assert results_tuning["n_candidates"] >= 20

    def test_reports_a_baseline_to_compare_against(self, results_tuning):
        for tier in results_tuning["tiers"].values():
            assert "baseline_cv_roc_auc" in tier
            assert "tuned_cv_roc_auc" in tier

    def test_tuning_gain_is_small_enough_to_justify_keeping_defaults(
        self, results_tuning
    ):
        """The report argues the gain is inside noise. If that stops being
        true, the argument for keeping the hand-picked config collapses and
        the prose needs rewriting."""
        gains = [t["improvement"] for t in results_tuning["tiers"].values()]
        assert max(gains) < 0.005, (
            f"tuning now gains {max(gains):.4f}, which is no longer negligible"
        )

    def test_search_never_does_worse_than_the_baseline(self, results_tuning):
        for name, tier in results_tuning["tiers"].items():
            assert tier["improvement"] >= 0, f"{name} search underperformed"


class TestReceipt:
    def test_lists_every_artifact_the_pipeline_should_produce(self):
        names = [name for name, _ in receipt.check_artifacts()]
        assert "results/fairness.json" in names
        assert "figures/fairness.png" in names
        assert "tool/index.html" in names

    def test_collect_claims_finds_the_headline_numbers(self, results):
        claims = receipt.collect_claims(results)
        assert len(claims) > 25
        assert any("ROC-AUC" in key for key in claims)
        assert any("queue" in key for key in claims)

    def test_claims_are_formatted_as_they_appear_in_prose(self, results):
        """A claim formatted differently from the report would never match."""
        claims = receipt.collect_claims(results)
        auc = results["test_results"]["test_scores"]["conversation"]["roc_auc"]
        assert claims["conversation ROC-AUC"] == f"{auc:.4f}"

    def test_detects_a_number_missing_from_the_write_up(self, results):
        """The receipt's whole job. Feed it prose with a number changed and it
        must notice."""
        claims = receipt.collect_claims(results)
        prose = " ".join(claims.values())

        # Drop one claim from the "write-up" and confirm it is detectable.
        target = "conversation ROC-AUC"
        broken = prose.replace(claims[target], "0.0000")
        missing = [k for k, v in claims.items() if v not in broken]

        assert target in missing

    def test_passes_against_the_real_write_up(self, results):
        """Guards the actual invariant: prose and data agree right now."""
        claims = receipt.collect_claims(results)
        combined = (
            receipt.REPORT.read_text() + receipt.README.read_text()
        )
        missing = {k: v for k, v in claims.items() if v not in combined}
        assert not missing, f"figures missing from the write-up: {missing}"


@pytest.fixture(scope="module")
def makefile():
    path = receipt.ROOT / "Makefile"
    if not path.exists():
        pytest.skip("Makefile missing")
    return path.read_text()


class TestMakefileContract:
    def test_verify_starts_from_a_clean_tree(self, makefile):
        """A 'verification' that reuses old outputs verifies nothing."""
        verify = makefile.split("verify:")[1].split("\nclean:")[0]
        assert "rm -rf" in verify

    def test_verify_runs_the_pipeline_the_checks_and_the_receipt(self, makefile):
        verify = makefile.split("verify:")[1].split("\nclean:")[0]
        assert "pipeline" in verify
        assert "check" in verify
        assert "receipt" in verify

    def test_pipeline_regenerates_every_cited_result(self, makefile):
        """A number in the report that `make verify` does not rebuild is a
        number nobody is checking."""
        pipeline = makefile.split("pipeline:")[1].split("\ntune:")[0]
        for script in ("train", "evaluate", "parsimony", "fairness", "tune"):
            assert script in pipeline, f"pipeline never runs {script}.py"


class TestResultsAreSelfDescribing:
    def test_every_results_file_records_its_method(self, results, results_fairness):
        """A judge should be able to read the JSON without the code."""
        assert "method" in results["parsimony_results"]
        assert "stopping_rule" in results["parsimony_results"]
        assert "criteria" in results_fairness
        assert "note" in results["test_results"]

    def test_seeds_are_recorded_alongside_the_numbers(self, results):
        assert results["cv_results"]["random_state"] == 42
        assert results["test_results"]["random_state"] == 42
        assert results["parsimony_results"]["random_state"] == 42

    def test_lookup_table_documents_its_corrections(self, results):
        table = results["lookup_table"]
        assert "survivorship_floor" in table
        assert "observed_rates_from" in table
        assert json.dumps(table["yield_curves_note"])
