"""Check that the test suite actually fails when the code is broken.

A green test suite proves nothing on its own -- tests that assert little pass
just as readily as tests that assert a lot. This script seeds deliberate bugs
into `src/`, one at a time, and records whether any test noticed.

The README claims a number of mutations are caught. This is the script that
produces that number, so the claim can be checked instead of believed.

Each mutation is a specific, plausible mistake: a reversed comparison, an
off-by-one, a disabled safety check, a changed seed. A mutation that survives
means there is a real change to this project's behaviour that no test would
catch -- which is a gap to fix, not a curiosity.

Usage:
    python scripts/mutation_test.py
    python scripts/mutation_test.py --list
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# (file, find, replace, description)
MUTATIONS: list[tuple[str, str, str, str]] = [
    # --- Feature tiering: the project's central claim -----------------------
    (
        "preprocess.py",
        '    "NoDocbcCost",\n]',
        '    "NoDocbcCost",\n    "Ghost",\n]',
        "add an unclassified feature to a tier",
    ),
    (
        "preprocess.py",
        'SCALE_FEATURES = ["BMI"]',
        "SCALE_FEATURES = []",
        "break tier nesting so plus_scale adds nothing",
    ),
    (
        "preprocess.py",
        'CONTINUOUS_FEATURES = ["MentHlth", "PhysHlth", "BMI"]',
        'CONTINUOUS_FEATURES = ["MentHlth", "PhysHlth"]',
        "leave BMI untyped so the transformer silently drops it",
    ),
    (
        "preprocess.py",
        '("numeric", StandardScaler(), numeric),',
        '("numeric", "passthrough", numeric),',
        "disable scaling",
    ),
    # --- Reproducibility ----------------------------------------------------
    ("preprocess.py", "RANDOM_STATE = 42", "RANDOM_STATE = 7", "change the seed"),
    ("preprocess.py", "TEST_SIZE = 0.2", "TEST_SIZE = 0.3", "change the split ratio"),
    # --- Data integrity -----------------------------------------------------
    (
        "fetch_data.py",
        "EXPECTED_ROWS = 253680",
        "EXPECTED_ROWS = 999",
        "wrong expected row count",
    ),
    (
        "fetch_data.py",
        "EXPECTED_COLS = 23",
        "EXPECTED_COLS = 22",
        "wrong expected column count",
    ),
    (
        "fetch_data.py",
        "    if require_checksum and digest != EXPECTED_SHA256:",
        "    if False and digest != EXPECTED_SHA256:",
        "disable the checksum check",
    ),
    (
        "fetch_data.py",
        "        temp_path.replace(path)",
        "        pass  # mutated",
        "break the atomic write",
    ),
    (
        "fetch_data.py",
        "            if attempt == attempts:\n                raise",
        "            if attempt == attempts:\n                pass",
        "swallow the final download failure",
    ),
    # --- The operational metric --------------------------------------------
    (
        "evaluate.py",
        "    order = np.argsort(probs)[::-1]",
        "    order = np.argsort(probs)",
        "rank the queue worst-first",
    ),
    (
        "evaluate.py",
        "        found = int(ranked[:n_tested].sum())",
        "        found = int(ranked[:n_tested].sum()) + 1",
        "off-by-one in cases found",
    ),
    (
        "stats.py",
        "    ranked = actual[np.argsort(probs)[::-1]]",
        "    ranked = actual[np.argsort(probs)]",
        "reverse the yield ranking",
    ),
    # --- Uncertainty --------------------------------------------------------
    (
        "stats.py",
        "    alpha = (1.0 - confidence) / 2.0",
        "    alpha = 0.4",
        "quietly narrow the bootstrap interval",
    ),
    (
        "stats.py",
        "CONFIDENCE = 0.95",
        "CONFIDENCE = 0.80",
        "lower the confidence level",
    ),
    # --- The parsimony argument --------------------------------------------
    (
        "parsimony.py",
        '    return clone(T.build_estimators()["hist_gradient_boosting"])',
        "    return search_estimator()",
        "score short forms with the search estimator, not the production one",
    ),
    (
        "parsimony.py",
        "STOPPING_MARGIN = 0.005",
        "STOPPING_MARGIN = 0.5",
        "loosen the stopping rule until it endorses any length",
    ),
    (
        "parsimony.py",
        "REPORTED_CAPACITY = 0.20",
        "REPORTED_CAPACITY = 0.50",
        "change the reported capacity",
    ),
    # --- The equity audit ---------------------------------------------------
    (
        "fairness.py",
        "CAPACITY = 0.20",
        "CAPACITY = 0.60",
        "audit at the wrong capacity",
    ),
    (
        "fairness.py",
        'TIER = "conversation"',
        'TIER = "plus_clinical"',
        "audit a tier the recommendation does not deploy",
    ),
    (
        "fairness.py",
        "MIN_SUBGROUP_SIZE = 300",
        "MIN_SUBGROUP_SIZE = 5",
        "report subgroups too small to mean anything",
    ),
    # --- The external comparison --------------------------------------------
    (
        "baselines.py",
        "BAND_35 = 4",
        "BAND_35 = 1",
        "widen the USPSTF age floor to everyone",
    ),
    (
        "baselines.py",
        "            found = stats.yield_at_capacity(probs, actual, capacity)",
        "            found = stats.yield_at_capacity(probs, actual, 0.9)",
        "score the model at a capacity the rule never spends",
    ),
]


def run_suite() -> bool:
    """True if the suite passes (i.e. the mutation went unnoticed)."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", "-x"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return result.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--list", action="store_true", help="print the mutations without running them"
    )
    args = parser.parse_args()

    if args.list:
        for i, (fname, _, _, label) in enumerate(MUTATIONS, start=1):
            print(f"{i:3d}. [{fname}] {label}")
        return

    backup = Path(tempfile.mkdtemp()) / "src"
    shutil.copytree(SRC, backup)

    print(f"Seeding {len(MUTATIONS)} deliberate bugs, one at a time.\n")
    print(f"  {'#':>3s}  {'caught':7s} mutation")
    print("  " + "-" * 70)

    survived, skipped = [], []
    try:
        for i, (fname, old, new, label) in enumerate(MUTATIONS, start=1):
            path = SRC / fname
            source = path.read_text()

            if source.count(old) != 1:
                print(
                    f"  {i:3d}  SKIP    {label} "
                    f"(anchor matched {source.count(old)}x)"
                )
                skipped.append(label)
                continue

            path.write_text(source.replace(old, new))
            caught = not run_suite()
            shutil.copy(backup / fname, path)

            print(f"  {i:3d}  {'YES' if caught else 'NO ':7s} {label}")
            if not caught:
                survived.append(label)
    finally:
        for restored in backup.glob("*.py"):
            shutil.copy(restored, SRC / restored.name)

    tested = len(MUTATIONS) - len(skipped)
    print("  " + "-" * 70)
    print(f"\n  {tested - len(survived)}/{tested} mutations caught")

    if survived:
        print("\n  SURVIVED -- the suite is blind to these changes:")
        for label in survived:
            print(f"    - {label}")
    if skipped:
        print("\n  SKIPPED -- anchor text no longer matches, update this script:")
        for label in skipped:
            print(f"    - {label}")

    raise SystemExit(1 if survived or skipped else 0)


if __name__ == "__main__":
    main()
