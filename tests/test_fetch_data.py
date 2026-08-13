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


def _shaped():
    """A correctly shaped file whose checksum will not match the pinned one."""
    return _csv(fetch_data.EXPECTED_ROWS)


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

    def test_checksum_is_pinned(self):
        assert len(fetch_data.EXPECTED_SHA256) == 64


class TestVerify:
    def test_accepts_a_correctly_shaped_file(self):
        fetch_data.verify(_shaped(), require_checksum=False)

    def test_rejects_a_truncated_file(self):
        """The failure this actually guards against: a short read."""
        short = _csv(fetch_data.EXPECTED_ROWS - 1)
        with pytest.raises(fetch_data.IntegrityError, match="rows"):
            fetch_data.verify(short, require_checksum=False)

    def test_rejects_a_file_with_the_wrong_column_count(self):
        with pytest.raises(fetch_data.IntegrityError, match="columns"):
            fetch_data.verify(
                _csv(fetch_data.EXPECTED_ROWS, cols=5), require_checksum=False
            )

    def test_rejects_an_empty_file(self):
        with pytest.raises(fetch_data.IntegrityError, match="empty"):
            fetch_data.verify(b"", require_checksum=False)

    def test_checksum_mismatch_is_fatal(self):
        """A changed upstream file must stop the run, not warn and continue.

        Every published number was computed from the pinned file. Carrying on
        with different data is the exact failure this module exists to prevent.
        """
        with pytest.raises(fetch_data.IntegrityError, match="sha256 mismatch"):
            fetch_data.verify(_shaped())

    def test_checksum_can_be_repinned_deliberately(self):
        fetch_data.verify(_shaped(), require_checksum=False)

    def test_tolerates_a_utf8_bom(self):
        fetch_data.verify(b"\xef\xbb\xbf" + _shaped(), require_checksum=False)

    def test_counts_columns_with_a_csv_reader_not_commas(self):
        """A quoted field containing a comma is one column, not two."""
        cols = fetch_data.EXPECTED_COLS
        header = ",".join(['"a,b"'] + [f"c{i}" for i in range(cols - 1)])
        body = "\n".join(",".join("1" for _ in range(cols)) for _ in range(2))
        raw = (header + "\n" + body).encode()

        # Shape check fails on rows, proving it got past the column check.
        with pytest.raises(fetch_data.IntegrityError, match="rows"):
            fetch_data.verify(raw, require_checksum=False)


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
        with (
            mock.patch("urllib.request.urlopen", side_effect=attempts) as opener,
            mock.patch("time.sleep"),
        ):
            assert fetch_data.download(attempts=4) == b"ok"
        assert opener.call_count == 3

    def test_raises_once_attempts_are_exhausted(self):
        with (
            mock.patch(
                "urllib.request.urlopen", side_effect=urllib.error.URLError("down")
            ),
            mock.patch("time.sleep"),
            pytest.raises(urllib.error.URLError),
        ):
            fetch_data.download(attempts=2)

    def test_never_returns_none(self):
        """Regression: the earlier version could fall through with payload=None."""
        with mock.patch("urllib.request.urlopen", return_value=self._response(b"x")):
            assert fetch_data.download() is not None

    def test_rejects_a_nonsensical_attempt_count(self):
        with pytest.raises(ValueError):
            fetch_data.download(attempts=0)


class TestAtomicWrite:
    def test_writes_the_payload(self, tmp_path):
        target = tmp_path / "nested" / "data.csv"
        fetch_data.write_atomically(b"hello", target)
        assert target.read_bytes() == b"hello"

    def test_creates_missing_parent_directories(self, tmp_path):
        target = tmp_path / "a" / "b" / "c.csv"
        fetch_data.write_atomically(b"x", target)
        assert target.exists()

    def test_leaves_no_partial_file_behind_on_failure(self, tmp_path):
        """An interrupted write must not leave something the next run reads."""
        target = tmp_path / "data.csv"
        with (
            mock.patch("os.fsync", side_effect=OSError("disk full")),
            pytest.raises(OSError),
        ):
            fetch_data.write_atomically(b"partial", target)

        assert not target.exists()
        assert list(tmp_path.iterdir()) == []

    def test_replaces_an_existing_file(self, tmp_path):
        target = tmp_path / "data.csv"
        target.write_bytes(b"old")
        fetch_data.write_atomically(b"new", target)
        assert target.read_bytes() == b"new"


class TestCaching:
    def test_reports_cached_when_the_checksum_matches(self, tmp_path, monkeypatch):
        path = tmp_path / "data.csv"
        path.write_bytes(b"payload")
        monkeypatch.setattr(fetch_data, "CSV_PATH", path)
        monkeypatch.setattr(
            fetch_data, "EXPECTED_SHA256", fetch_data.sha256_of(path)
        )
        assert fetch_data.is_cached()

    def test_reports_uncached_when_the_local_copy_is_corrupt(
        self, tmp_path, monkeypatch
    ):
        """A truncated earlier download must not be mistaken for a valid cache."""
        path = tmp_path / "data.csv"
        path.write_bytes(b"truncated")
        monkeypatch.setattr(fetch_data, "CSV_PATH", path)
        monkeypatch.setattr(fetch_data, "EXPECTED_SHA256", "0" * 64)
        assert not fetch_data.is_cached()

    def test_reports_uncached_when_absent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fetch_data, "CSV_PATH", tmp_path / "missing.csv")
        assert not fetch_data.is_cached()

    def test_main_skips_the_download_when_cached(self, monkeypatch):
        monkeypatch.setattr(fetch_data, "is_cached", lambda: True)
        with mock.patch("urllib.request.urlopen") as opener:
            fetch_data.main([])
        opener.assert_not_called()

    def test_force_redownloads_even_when_cached(self, monkeypatch):
        monkeypatch.setattr(fetch_data, "is_cached", lambda: True)
        monkeypatch.setattr(fetch_data, "download", lambda: _shaped())
        monkeypatch.setattr(fetch_data, "verify", lambda raw, **kw: None)
        written = {}
        monkeypatch.setattr(
            fetch_data, "write_atomically", lambda raw, path: written.update(n=len(raw))
        )

        fetch_data.main(["--force"])
        assert written["n"] > 0
