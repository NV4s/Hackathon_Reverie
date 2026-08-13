"""Download the student dropout dataset from the UCI ML Repository.

The dataset is not committed to this repository. It is fetched here so that
provenance is unambiguous and so nobody has to trust a CSV of unknown origin
checked into git.

Source: UCI ML Repository dataset 697, "Predict Students' Dropout and
Academic Success" (DOI 10.24432/C5MC89), CC BY 4.0.

Kaggle hosts a mirror of the same data, but its API requires credentials.
UCI serves a direct unauthenticated download, so that is what we use.

Usage:
    python src/fetch_data.py
"""

import hashlib
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "data.csv"

# sha256 of the extracted data.csv, recorded when this project was built.
# A mismatch means upstream changed the file; it is a warning rather than a
# hard failure so the pipeline stays runnable, but any published result should
# be re-verified if it fires.
EXPECTED_SHA256 = "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"

EXPECTED_ROWS = 4424
EXPECTED_COLS = 37  # 36 features + Target


def download(attempts: int = 4) -> bytes:
    """Fetch the archive, retrying on transient network failures."""
    print(f"Downloading {URL}")
    payload = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(URL, timeout=120) as response:
                payload = response.read()
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if attempt == attempts:
                raise
            delay = 2**attempt
            print(f"  attempt {attempt} failed ({exc}); retrying in {delay}s")
            time.sleep(delay)

    print(f"  received {len(payload):,} bytes")

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise RuntimeError(f"expected exactly one CSV in the archive, found {names}")
        return archive.read(names[0])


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
    n_cols = len(lines[0].split(";"))

    if n_rows != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} rows, found {n_rows}")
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
