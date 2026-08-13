"""Guard the statistics published in reports/report.md and README.md.

Every number in the write-up is supposed to come from results/*.json. This
turns that promise into a test: it rebuilds each claim from the generated JSON
and asserts the text still contains it.

If a refactor changes a model, a split, or a rounding rule, the prose silently
becomes wrong. That is the failure this catches -- the report is the
deliverable, and a stale number in it is worse than a crash.
"""

from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "report.md"
README = ROOT / "README.md"

TIERS = ["conversation", "plus_scale", "plus_clinical"]


@pytest.fixture(scope="module")
def report_text():
    if not REPORT.exists():
        pytest.skip("reports/report.md missing")
    return REPORT.read_text()


@pytest.fixture(scope="module")
def readme_text():
    if not README.exists():
        pytest.skip("README.md missing")
    return README.read_text()


class TestReportMatchesResults:
    def test_headline_auc_per_tier(self, results, report_text):
        for tier in TIERS:
            auc = results["test_results"]["test_scores"][tier]["roc_auc"]
            assert f"{auc:.4f}" in report_text, f"{tier} AUC {auc:.4f} not in report"

    def test_pr_auc_and_brier_per_tier(self, results, report_text):
        for tier in TIERS:
            scores = results["test_results"]["test_scores"][tier]
            assert f"{scores['average_precision']:.4f}" in report_text
            assert f"{results['test_results']['brier_scores'][tier]:.4f}" in report_text

    def test_screening_yield_at_twenty_percent(self, results, report_text):
        """The report's central operational table."""
        for tier in TIERS:
            row = next(
                r
                for r in results["test_results"]["test_scores"][tier]["screening_yield"]
                if r["capacity"] == 0.20
            )
            assert f"{row['cases_found']:,}" in report_text
            assert f"{row['share_of_all_cases_found'] * 100:.1f}%" in report_text
            assert f"{row['positive_rate_among_tested'] * 100:.1f}%" in report_text

    def test_two_question_finding(self, results, report_text):
        """The project's headline claim: two questions, 83% of clinical skill."""
        history = results["parsimony_results"]["history"]
        two = next(h for h in history if h["n_questions"] == 2)

        assert f"{two['test_roc_auc']:.4f}" in report_text
        assert f"{two['share_of_clinical_skill'] * 100:.1f}%" in report_text

    def test_selected_question_order(self, results, report_text):
        """If greedy selection reorders, the narrative around it is wrong."""
        order = results["parsimony_results"]["selected_order"]
        assert order[0] == "GenHlth"
        assert order[1] == "Age"
        assert "self-rated" in report_text.lower()

    def test_split_sizes(self, results, report_text):
        cv = results["cv_results"]
        assert f"{cv['n_train']:,}" in report_text
        assert f"{cv['n_test']:,}" in report_text

    def test_equipment_gain_deltas(self, results, report_text):
        gain = results["test_results"]["equipment_gain"]
        assert f"{gain['scale_over_conversation']:.4f}" in report_text
        assert f"{gain['clinical_over_scale']:.4f}" in report_text

    def test_conversation_share_of_full_skill(self, results, report_text):
        share = results["test_results"]["equipment_gain"][
            "conversation_share_of_full_auc"
        ]
        assert f"{share * 100:.0f}%" in report_text


class TestUncertaintyIsPublished:
    """The report quotes intervals; they must come from the results file."""

    def test_tier_confidence_intervals(self, results, report_text):
        for tier in TIERS:
            auc = results["test_results"]["uncertainty"][tier]["auc"]
            assert f"{auc['ci_low']:.4f}-{auc['ci_high']:.4f}" in report_text

    def test_paired_differences(self, results, report_text):
        for key in (
            "plus_scale_minus_conversation",
            "plus_clinical_minus_plus_scale",
        ):
            diff = results["test_results"]["paired_comparisons"][key]
            assert f"{diff['ci_low']:+.4f}".replace("+", "+") in report_text
            assert diff["excludes_zero"], f"{key} no longer excludes zero"

    def test_every_tier_difference_is_established(self, results):
        """The equipment recommendation depends on these being real."""
        for key, diff in results["test_results"]["paired_comparisons"].items():
            assert diff["excludes_zero"], f"{key} interval now straddles zero"

    def test_duplicate_robustness_is_reported(self, results, report_text):
        dedup = results["test_results"]["duplicate_robustness"]
        assert f"{dedup['duplicate_rows']:,}" in report_text
        for tier in TIERS:
            auc = dedup["tiers"][tier]["dedup_auc"]
            assert f"{auc:.4f}" in report_text

    def test_deduplicated_gap_still_supports_the_conclusion(self, results):
        """Mild optimism is acceptable; a reversed ordering would not be."""
        tiers = results["test_results"]["duplicate_robustness"]["tiers"]
        assert (
            tiers["conversation"]["dedup_auc"]
            < tiers["plus_scale"]["dedup_auc"]
            < tiers["plus_clinical"]["dedup_auc"]
        )


class TestStoppingRuleIsHonest:
    def test_rule_based_length_is_published(self, results, report_text):
        """The report must state the rule's answer, not just the chosen one."""
        k = results["parsimony_results"]["rule_based_n_questions"]
        words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        assert words[k] in report_text.lower()

    def test_rule_is_declared_in_the_results(self, results):
        parsimony = results["parsimony_results"]
        assert "stopping_rule" in parsimony
        assert parsimony["stopping_margin"] > 0

    def test_two_question_yield_is_reported(self, results, report_text):
        """The operational metric, not only the flattering ratio."""
        two = next(
            h
            for h in results["parsimony_results"]["history"]
            if h["n_questions"] == 2
        )
        assert f"{two['yield_at_20pct'] * 100:.1f}%" in report_text

    def test_both_ratios_agree(self, results):
        """The 83% claim rests on two independent metrics agreeing."""
        two = next(
            h
            for h in results["parsimony_results"]["history"]
            if h["n_questions"] == 2
        )
        clinical_yield = next(
            r
            for r in results["test_results"]["test_scores"]["plus_clinical"][
                "screening_yield"
            ]
            if r["capacity"] == 0.20
        )["share_of_all_cases_found"]

        yield_ratio = two["yield_at_20pct"] / clinical_yield
        skill_ratio = two["share_of_clinical_skill"]

        assert abs(yield_ratio - skill_ratio) < 0.02, (
            f"the two ratios have diverged ({yield_ratio:.3f} vs {skill_ratio:.3f}); "
            "the report's claim that they agree is no longer true"
        )


class TestReadmeMatchesResults:
    def test_headline_table(self, results, readme_text):
        row = next(
            r
            for r in results["test_results"]["test_scores"]["conversation"][
                "screening_yield"
            ]
            if r["capacity"] == 0.20
        )
        assert f"{row['share_of_all_cases_found'] * 100:.1f}%" in readme_text
        assert f"{row['lift_vs_random']:.2f}" in readme_text

    def test_tier_auc_table(self, results, readme_text):
        for tier in TIERS:
            auc = results["test_results"]["test_scores"][tier]["roc_auc"]
            assert f"{auc:.4f}" in readme_text

    def test_dataset_link_is_present(self, readme_text):
        """The Datathon track requires the dataset link in the README."""
        assert "archive.ics.uci.edu/dataset/891" in readme_text


class TestLookupTableIntegrity:
    def test_covers_every_answer_combination(self, results):
        table = results["lookup_table"]["table"]
        assert len(table) == 5 * 13
        assert len({(c["genHlth"], c["age"]) for c in table}) == 65

    def test_tiers_are_ordered_by_score(self, results):
        """Priority 1 must never contain a lower score than Priority 4."""
        table = results["lookup_table"]["table"]
        by_tier = {}
        for cell in table:
            by_tier.setdefault(cell["tier"], []).append(cell["score"])

        ordered = ["Priority 1", "Priority 2", "Priority 3", "Priority 4"]
        present = [t for t in ordered if t in by_tier]
        for higher, lower in pairwise(present):
            assert min(by_tier[higher]) >= max(by_tier[lower])

    def test_scores_track_observed_rates(self, results):
        """The tool shows both numbers side by side; they must broadly agree.

        Compared on rawScore. Floored cells are deliberately raised above their
        observed rate, because the observed rate there is the survivorship
        artefact the floor exists to correct.
        """
        cells = [c for c in results["lookup_table"]["table"] if c["respondents"] >= 500]
        assert len(cells) > 30
        for cell in cells:
            assert abs(cell["rawScore"] - cell["observedRate"]) < 0.06

    def test_every_cell_is_labelled(self, results):
        for cell in results["lookup_table"]["table"]:
            assert cell["genHlthLabel"]
            assert cell["ageLabel"]
            assert cell["tier"].startswith("Priority ")
