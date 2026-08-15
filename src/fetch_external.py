"""Download the NHANES cycles used for external validation.

NHANES is an in-person examination survey with a laboratory HbA1c, so the card
can be scored against measured diabetes rather than self-reported diagnosis.
Three cycles (2013-2014 H, 2015-2016 I, 2017-2018 J), five SAS XPORT files
each: DEMO, HUQ, GHB, DIQ, BMX.

Public domain, no credentials. Files cache under data/nhanes/ with their sha256
recorded on first download, so changed upstream bytes fail rather than silently
revalidating against a different population.

Usage:
    python src/fetch_external.py [--force] [--allow-upstream-change]
"""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from fetch_data import IntegrityError, sha256_of, write_atomically

ROOT = Path(__file__).resolve().parent.parent
NHANES_DIR = ROOT / "data" / "nhanes"
MANIFEST_PATH = NHANES_DIR / "manifest.json"

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"

# (directory year, file suffix, human label)
CYCLES = [
    ("2013", "H", "2013-2014"),
    ("2015", "I", "2015-2016"),
    ("2017", "J", "2017-2018"),
]

COMPONENTS = ["DEMO", "HUQ", "GHB", "DIQ", "BMX"]

# Checksums are recorded into data/nhanes/manifest.json on the first successful
# download rather than pinned as literals here. NHANES files are versioned by
# cycle and CDC does revise them; pinning a hash written by hand would be a
# constant nobody could regenerate. Once the manifest exists, every later run is
# checked against it, so a silent upstream change still fails loudly.

# Smallest plausible XPORT payload. A CDC error page is served as 200 text/html
# and would otherwise be cached as though it were data.
MIN_BYTES = 10_000
XPORT_MAGIC = b"HEADER RECORD"


class MissingCycle(RuntimeError):
    """A required NHANES file could not be fetched."""


def local_path(component: str, suffix: str) -> Path:
    return NHANES_DIR / f"{component}_{suffix}.xpt"


def url_for(year: str, component: str, suffix: str) -> str:
    return BASE.format(year=year, name=f"{component}_{suffix}")


def verify_payload(raw: bytes, label: str) -> None:
    """Reject anything that is not actually a SAS XPORT file.

    CDC serves its 404 page with a 200 status and a text/plain content type for
    these paths, so status-code checking alone would cache an HTML error page
    under a .xpt name and fail much later inside the SAS reader.
    """
    if len(raw) < MIN_BYTES:
        raise IntegrityError(
            f"{label}: received {len(raw):,} bytes, too small to be NHANES data"
        )
    if not raw.startswith(XPORT_MAGIC):
        head = raw[:60].decode("latin-1", errors="replace")
        raise IntegrityError(
            f"{label}: not an XPORT file. First bytes: {head!r}. "
            "This is usually a CDC error page served with a 200 status."
        )


def download(url: str, label: str, attempts: int = 4) -> bytes:
    """Fetch one file, retrying with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                payload: bytes = response.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if attempt == attempts:
                raise MissingCycle(f"{label}: {exc}") from exc
            delay = 2**attempt
            print(f"    attempt {attempt} failed ({exc}); retrying in {delay}s")
            time.sleep(delay)
            continue
        return payload

    raise AssertionError("unreachable: the loop above either returns or raises")


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def fetch_all(*, force: bool = False, allow_change: bool = False) -> dict:
    """Download every cycle/component, returning the checksum manifest."""
    NHANES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    for year, suffix, label in CYCLES:
        print(f"NHANES {label}:")
        for component in COMPONENTS:
            key = f"{component}_{suffix}"
            path = local_path(component, suffix)

            if not force and path.exists():
                digest = sha256_of(path)
                if manifest.get(key) in (None, digest):
                    manifest[key] = digest
                    print(f"  cached   {key}")
                    continue
                if not allow_change:
                    raise IntegrityError(
                        f"{key}: local file no longer matches the recorded "
                        f"checksum. Delete it to re-download, or pass "
                        f"--allow-upstream-change to re-pin."
                    )

            raw = download(url_for(year, component, suffix), key)
            verify_payload(raw, key)

            digest = hashlib.sha256(raw).hexdigest()
            recorded = manifest.get(key)
            if recorded and recorded != digest and not allow_change:
                raise IntegrityError(
                    f"{key}: upstream bytes changed.\n"
                    f"  recorded {recorded}\n"
                    f"  received {digest}\n"
                    "Published validation numbers came from the recorded file. "
                    "Re-pin deliberately with --allow-upstream-change."
                )

            write_atomically(raw, path)
            manifest[key] = digest
            print(f"  fetched  {key}  {len(raw):,} bytes")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"\nWrote {MANIFEST_PATH} ({len(manifest)} files)")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download everything")
    parser.add_argument(
        "--allow-upstream-change",
        action="store_true",
        help="accept files whose checksum differs from the recorded one",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fetch_all(force=args.force, allow_change=args.allow_upstream_change)


if __name__ == "__main__":
    main()
