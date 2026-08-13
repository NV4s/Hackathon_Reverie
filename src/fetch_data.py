"""Download the CDC Diabetes Health Indicators dataset from the UCI repository.

The data is not committed to this repository. It is fetched here so provenance
is unambiguous and nobody has to trust a CSV of unknown origin checked into git.

Source: UCI ML Repository dataset 891, "CDC Diabetes Health Indicators"
(DOI 10.24432/C53919), CC BY 4.0. The underlying survey is the CDC's
Behavioral Risk Factor Surveillance System (BRFSS) 2015.

Kaggle hosts a mirror of the same data, but its API requires credentials.
UCI serves a direct unauthenticated download, so that is what we use.

Integrity is enforced, not merely reported: a checksum mismatch aborts the run
and nothing is written. A pipeline that keeps going on unverified data is
exactly the failure this module exists to prevent. If upstream has legitimately
republished the file, re-pin it deliberately with --allow-upstream-change.

Usage:
    python src/fetch_data.py
    python src/fetch_data.py --force                  # ignore the cache
    python src/fetch_data.py --allow-upstream-change  # re-pin a changed file
"""

import argparse
import csv
import hashlib
import io
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/891/data.csv"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "data.csv"

# sha256 of the downloaded CSV, recorded when this project was built.
EXPECTED_SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"

EXPECTED_ROWS = 253680
EXPECTED_COLS = 23  # ID + target + 21 features

CHUNK_SIZE = 8192


class IntegrityError(RuntimeError):
    """The downloaded file is not the file this analysis was built on."""


def sha256_of(path: Path) -> str:
    """Hash a file in chunks, so a large dataset never sits in memory twice."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_cached() -> bool:
    """True when a local copy already matches the pinned checksum.

    Re-verifying the bytes on disk (rather than trusting the file's existence)
    also catches a copy truncated by an interrupted earlier run.
    """
    return CSV_PATH.exists() and sha256_of(CSV_PATH) == EXPECTED_SHA256


def download(attempts: int = 4) -> bytes:
    """Fetch the CSV, retrying with exponential backoff on transient failures.

    Returns on the first success and re-raises once attempts are exhausted, so
    there is no path that reaches the caller without either bytes or an
    exception.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")

    print(f"Downloading {URL}")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(URL, timeout=180) as response:
                payload: bytes = response.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if attempt == attempts:
                raise
            delay = 2**attempt
            print(f"  attempt {attempt} failed ({exc}); retrying in {delay}s")
            time.sleep(delay)
            continue

        print(f"  received {len(payload):,} bytes")
        return payload

    raise AssertionError("unreachable: the loop above either returns or raises")


def verify(raw: bytes, *, require_checksum: bool = True) -> None:
    """Reject anything that is not the file the published results came from.

    Shape is checked with a real CSV reader rather than by counting commas, so
    a quoted field containing a comma cannot be mistaken for a column boundary.
    """
    digest = hashlib.sha256(raw).hexdigest()
    if require_checksum and digest != EXPECTED_SHA256:
        raise IntegrityError(
            f"sha256 mismatch.\n"
            f"  expected {EXPECTED_SHA256}\n"
            f"  received {digest}\n"
            "Upstream data has changed. Every published number in reports/ was "
            "computed from the expected file, so nothing is written.\n"
            "To re-pin deliberately, rerun with --allow-upstream-change, then "
            "rerun the whole pipeline and re-verify the report."
        )

    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    try:
        header = next(reader)
    except StopIteration:
        raise IntegrityError("file is empty") from None

    n_cols = len(header)
    n_rows = sum(1 for _ in reader)

    if n_rows != EXPECTED_ROWS:
        raise IntegrityError(f"expected {EXPECTED_ROWS:,} rows, found {n_rows:,}")
    if n_cols != EXPECTED_COLS:
        raise IntegrityError(f"expected {EXPECTED_COLS} columns, found {n_cols}")

    print(f"  verified: {n_rows:,} rows x {n_cols} columns")


def write_atomically(raw: bytes, path: Path) -> None:
    """Write via a temp file in the same directory, then move into place.

    A direct write leaves a truncated file if the process dies partway, and the
    next run would happily read it. Moving a fully-written file is atomic on the
    same filesystem, so the destination is either absent or complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".part"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if a verified local copy exists",
    )
    parser.add_argument(
        "--allow-upstream-change",
        action="store_true",
        help="accept a file whose checksum differs from the pinned one",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not args.force and is_cached():
        print(f"Using verified local copy at {CSV_PATH}")
        return

    raw = download()
    verify(raw, require_checksum=not args.allow_upstream_change)
    write_atomically(raw, CSV_PATH)
    print(f"Wrote {CSV_PATH}")


if __name__ == "__main__":
    main()
