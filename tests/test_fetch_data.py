"""Tests for the download and its integrity checks.

fetch_data.py is the only place the project trusts something it did not
compute. Its assertions are what stop a truncated or changed upstream file
from silently becoming "the results", so they are worth testing properly.
"""

import urllib.error
from unittest import mock

import pytest

import fetch_data


def _csv(rows, cols=fetch_data.EXPECTED_COLS):
    header = ",".join(f"c{i}" for i in range(cols))
    body = "\n".join(",".join("1" for _ in range(cols)) for _ in range(rows))
    return (header + "\n" + body).encode()


class TestExpectedShape:
    """Pin the constants to literals.

    The other tests build their fixtures from these constants, so on their own
    they would happily agree with a mutated value. These two assertions are
    what actually anchor the expected shape to the real UCI dataset.
    """

    def test_row_count_matches_the_published_dataset(self):
        assert fetch_data.EXPECTED_ROWS == 253680

    def test_column_count_matches_the_published_dataset(self):
        # ID + target + 21 features
        assert fetch_data.EXPECTED_COLS == 23


class TestVerify:
    def test_accepts_a_correctly_shaped_file(self):
        fetch_data.verify(_csv(fetch_data.EXPECTED_ROWS))

    def test_rejects_a_truncated_file(self):
        """The failure this actually guards against: a short read."""
        with pytest.raises(RuntimeError, match="rows"):
            fetch_data.verify(_csv(fetch_data.EXPECTED_ROWS - 1))

    def test_rejects_a_file_with_the_wrong_column_count(self):
        with pytest.raises(RuntimeError, match="columns"):
            fetch_data.verify(_csv(fetch_data.EXPECTED_ROWS, cols=5))

    def test_warns_but_does_not_raise_on_checksum_drift(self, capsys):
        """A changed upstream file should warn loudly, not halt the pipeline."""
        fetch_data.verify(_csv(fetch_data.EXPECTED_ROWS))
        assert "WARNING" in capsys.readouterr().err

    def test_tolerates_a_utf8_bom(self):
        fetch_data.verify(b"\xef\xbb\xbf" + _csv(fetch_data.EXPECTED_ROWS))


class TestDownload:
    def _response(self, payload):
        response = mock.MagicMock()
        response.read.return_value = payload
        response.__enter__.return_value = response
        return response

    def test_returns_payload_on_first_success(self):
        with mock.patch("urllib.request.urlopen", return_value=self._response(b"abc")):
            assert fetch_data.download() == b"abc"

    def test_retries_then_succeeds(self):
        """A transient reset must not end the run -- this happened in practice."""
        attempts = [
            urllib.error.URLError("reset"),
            urllib.error.URLError("reset"),
            self._response(b"ok"),
        ]
        with mock.patch("urllib.request.urlopen", side_effect=attempts) as opener, \
             mock.patch("time.sleep"):
            assert fetch_data.download(attempts=4) == b"ok"
        assert opener.call_count == 3

    def test_raises_once_attempts_are_exhausted(self):
        with mock.patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("down")
        ), mock.patch("time.sleep"), pytest.raises(urllib.error.URLError):
            fetch_data.download(attempts=2)

    def test_never_returns_none(self):
        """Regression: the earlier version could fall through with payload=None."""
        with mock.patch("urllib.request.urlopen", return_value=self._response(b"x")):
            assert fetch_data.download() is not None

    def test_rejects_a_nonsensical_attempt_count(self):
        with pytest.raises(ValueError):
            fetch_data.download(attempts=0)
