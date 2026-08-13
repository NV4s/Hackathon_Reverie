"""Download the CDC Diabetes Health Indicators dataset from the UCI repository.

The data is not committed to this repository. It is fetched here so provenance
is unambiguous and nobody has to trust a CSV of unknown origin checked into git.

Source: UCI ML Repository dataset 891, "CDC Diabetes Health Indicators"
(DOI 10.24432/C53919), CC BY 4.0. The underlying survey is the CDC's
Behavioral Risk Factor Surveillance System (BRFSS) 2015.

Kaggle hosts a mirror of the same data, but its API requires credentials.
UCI serves a direct unauthenticated download, so that is what we use.

Usage:
    python src/fetch_data.py
"""

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/891/data.csv"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "data.csv"

# sha256 of the downloaded CSV, recorded when this project was built.
# A mismatch means upstream changed the file; it is a warning rather than a
# hard failure so the pipeline stays runnable, but any published result should
# be re-verified if it fires.
EXPECTED_SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"

EXPECTED_ROWS = 253680
EXPECTED_COLS = 23  # ID + target + 21 features


def download(attempts: int = 4) -> bytes:
    """Fetch the CSV, retrying on transient network failures.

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


def verify(raw: bytes) -> None:
    """Fail loudly if the file is not shaped the way the analysis assumes."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        print(
            f"  WARNING: sha256 is {digest}, expected {EXPECTED_SHA256}.\n"
            "  Upstream data may have changed. Re-verify any published numbers.",
            file=sys.stderr,
        )

    lines = raw.decode("utf-8-sig").strip().splitlines()
    n_rows = len(lines) - 1  # minus header
    n_cols = len(lines[0].split(","))

    if n_rows != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS:,} rows, found {n_rows:,}")
    if n_cols != EXPECTED_COLS:
        raise RuntimeError(f"expected {EXPECTED_COLS} columns, found {n_cols}")

    print(f"  verified: {n_rows:,} rows x {n_cols} columns")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    raw = download()
    verify(raw)
    CSV_PATH.write_bytes(raw)
    print(f"Wrote {CSV_PATH}")


if __name__ == "__main__":
    main()
