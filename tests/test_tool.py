"""Tests for the shipped screening tool.

The tool is the only artifact an end user actually touches, and until these
tests existed it was the only one with no coverage. These check the two things
that would matter to someone opening `tool/index.html`: that it is a valid,
self-contained, mobile-usable document, and that the numbers embedded in it are
the numbers the pipeline produced.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STANDALONE = ROOT / "tool" / "index.html"
FRAGMENT = ROOT / "tool" / "_artifact.html"
LOOKUP = ROOT / "results" / "lookup_table.json"


@pytest.fixture(scope="module")
def html():
    if not STANDALONE.exists():
        pytest.skip("tool/index.html missing -- run `python src/build_tool.py`")
    return STANDALONE.read_text()


@pytest.fixture(scope="module")
def embedded(html):
    """The lookup table as the browser would actually receive it."""
    match = re.search(r"const DATA = (\{.*?\});", html, re.DOTALL)
    assert match, "could not find the embedded DATA object"
    return json.loads(match.group(1))


class TestDocumentValidity:
    def test_is_a_complete_document(self, html):
        assert html.lstrip().startswith("<!doctype html>")
        assert "<html lang=" in html
        assert "</html>" in html.rstrip()[-10:]

    def test_declares_a_character_encoding(self, html):
        """Without this the em-dashes and $ signs can render as mojibake."""
        assert '<meta charset="utf-8">' in html

    def test_is_usable_on_a_phone(self, html):
        """Missing this makes the page render at desktop width on mobile."""
        assert 'name="viewport"' in html
        assert "width=device-width" in html

    def test_has_a_title(self, html):
        assert "<title>" in html

    def test_is_printable(self, html):
        """The report recommends deploying this on paper."""
        assert "@media print" in html


class TestSelfContained:
    def test_loads_no_external_resources(self, html):
        """It must work offline, from a USB stick, with no network.

        What matters is where a resource is fetched *from*, not which tag asks
        for it. A <link rel="icon" href="data:..."> loads nothing and is fine;
        a <link href="https://fonts..."> is not. Only resource-loading tags are
        checked -- the footer's <a href="https://..."> citations are navigation
        and must keep working.
        """
        loaders = r"link|script|img|iframe|source|video|audio|embed|object|use"
        for match in re.finditer(
            rf"<(?:{loaders})\b[^>]*?\b(?:src|href|data)\s*=\s*[\"']([^\"']+)",
            html,
            re.IGNORECASE,
        ):
            url = match.group(1).strip()
            assert not re.match(r"(https?:)?//", url, re.IGNORECASE), (
                f"resource fetched over the network: {url[:80]}"
            )

        for pattern in ("@import", "url(http", "url(//"):
            assert pattern not in html, f"external resource: {pattern}"

    def test_makes_no_network_calls(self, html):
        for call in ("fetch(", "XMLHttpRequest", "WebSocket"):
            assert call not in html, f"network call: {call}"

    def test_supports_both_colour_schemes(self, html):
        assert "prefers-color-scheme: dark" in html
        assert '[data-theme="dark"]' in html

    def test_paints_its_own_background(self, html):
        """A transparent body borrows the host page's theme."""
        assert re.search(r"body\s*\{[^}]*background:\s*var\(", html, re.DOTALL)


class TestEmbeddedDataMatchesPipeline:
    def test_table_matches_the_results_file(self, embedded):
        if not LOOKUP.exists():
            pytest.skip("results/lookup_table.json missing")
        expected = json.loads(LOOKUP.read_text())
        assert embedded["table"] == expected["table"]

    def test_covers_every_answer_combination(self, embedded):
        assert len(embedded["table"]) == 65
        pairs = {(c["genHlth"], c["age"]) for c in embedded["table"]}
        assert len(pairs) == 65

    def test_every_cell_has_what_the_ui_renders(self, embedded):
        for cell in embedded["table"]:
            for key in ("score", "observedRate", "respondents", "tier", "floored"):
                assert key in cell, f"cell missing {key}"

    def test_labels_cover_the_answer_options(self, embedded):
        assert len(embedded["genHlthLabels"]) == 5
        assert len(embedded["ageLabels"]) == 13


class TestSurvivorshipFloorIsApplied:
    """The report promises this correction; the tool must actually make it."""

    def test_oldest_band_is_never_ranked_below_the_band_beneath_it(self, embedded):
        by_cell = {(c["genHlth"], c["age"]): c for c in embedded["table"]}
        oldest = max(int(a) for a in embedded["ageLabels"])

        for gen_health in range(1, 6):
            old = by_cell[(gen_health, oldest)]
            previous = by_cell[(gen_health, oldest - 1)]
            assert old["score"] >= previous["score"], (
                f"GenHlth={gen_health}: 80+ scores {old['score']} but "
                f"75-79 scores {previous['score']}; the floor is not applied"
            )

    def test_floored_cells_report_their_raw_value(self, embedded):
        floored = [c for c in embedded["table"] if c["floored"]]
        assert floored, "no cells floored -- the correction may have been dropped"
        for cell in floored:
            assert cell["score"] > cell["rawScore"]

    def test_unfloored_cells_are_untouched(self, embedded):
        for cell in embedded["table"]:
            if not cell["floored"]:
                assert cell["score"] == cell["rawScore"]

    def test_the_adjustment_is_disclosed_in_the_ui(self, html):
        assert "floor-note" in html


class TestAccessibility:
    def test_questions_use_real_radio_inputs(self, html):
        assert 'type = "radio"' in html or 'type="radio"' in html.replace("'", '"')

    def test_result_updates_are_announced(self, html):
        assert 'aria-live="polite"' in html

    def test_focus_is_visible_for_keyboard_users(self, html):
        assert ":focus-visible" in html

    def test_respects_reduced_motion(self, html):
        assert "prefers-reduced-motion" in html

    def test_sections_are_labelled_for_screen_readers(self, html):
        assert "aria-labelledby" in html

    def test_wide_table_scrolls_without_breaking_the_page(self, html):
        assert "overflow-x: auto" in html


class TestFragmentMatchesStandalone:
    def test_fragment_exists_and_omits_the_document_wrapper(self):
        if not FRAGMENT.exists():
            pytest.skip("tool/_artifact.html missing")
        fragment = FRAGMENT.read_text()
        assert "<!doctype html>" not in fragment
        assert "<html" not in fragment

    def test_both_builds_embed_identical_data(self, embedded):
        if not FRAGMENT.exists():
            pytest.skip("tool/_artifact.html missing")
        match = re.search(r"const DATA = (\{.*?\});", FRAGMENT.read_text(), re.DOTALL)
        assert match
        assert json.loads(match.group(1))["table"] == embedded["table"]
