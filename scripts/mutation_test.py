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

# Each mutation is tagged with what catching it actually proves.
#
#   "behaviour" -- the code computes something different, and a test notices
#                  because it checked the computation. This is real coverage.
#   "constant"  -- a pinned value changed and a test asserts the value back.
#                  Worth having: these constants are load-bearing, and pinning
#                  them is how a seed change or a loosened threshold gets
#                  caught. But it is not evidence that the behaviour is tested,
#                  and counting the two together would overstate the suite.
#
# The script reports the split rather than one flattering total.
#
# (file, find, replace, description, kind)
MUTATIONS: list[tuple[str, str, str, str, str]] = [
    # --- External validation: the only lab-confirmed check -------------------
    (
        "external_validation.py",
        "HBA1C_DIABETES_THRESHOLD = 6.5",
        "HBA1C_DIABETES_THRESHOLD = 7.0",
        "move the diagnostic HbA1c cut-point off the ADA threshold",
        "constant",
    ),
    (
        "external_validation.py",
        "    if years < 25:\n        return 1",
        "    if years < 25:\n        return 2",
        "shift the NHANES age harmonisation by one band",
        "behaviour",
    ),
    (
        "external_validation.py",
        "    return min(13, int((years - 25) // 5) + 2)",
        "    return min(13, int((years - 25) // 5) + 3)",
        "offset every harmonised NHANES age band",
        "behaviour",
    ),
    (
        "external_validation.py",
        '"recall_gap": round(caught_known - caught_unknown, 4),',
        '"recall_gap": round(caught_unknown - caught_known, 4),',
        "reverse the undiagnosed recall gap",
        "behaviour",
    ),
    # --- Exported model: what the browser actually runs -----------------------
    (
        "export_model.py",
        '"populationMean": float(X_train[feature].mean()),',
        '"populationMean": 0.0,',
        "make an unanswered question mean 'no' instead of 'average'",
        "behaviour",
    ),
    (
        "export_model.py",
        "    for index, feature in enumerate([*numeric, *binary]):",
        "    for index, feature in enumerate([*binary, *numeric]):",
        "attach every coefficient to the wrong question",
        "behaviour",
    ),
    # --- Feature tiering: the project's central claim -----------------------
    (
        "preprocess.py",
        '    "NoDocbcCost",\n]',
        '    "NoDocbcCost",\n    "Ghost",\n]',
        "add an unclassified feature to a tier",
        "behaviour",
    ),
    (
        "preprocess.py",
        'SCALE_FEATURES = ["BMI"]',
        "SCALE_FEATURES = []",
        "break tier nesting so plus_scale adds nothing",
        "behaviour",
    ),
    (
        "preprocess.py",
        'CONTINUOUS_FEATURES = ["MentHlth", "PhysHlth", "BMI"]',
        'CONTINUOUS_FEATURES = ["MentHlth", "PhysHlth"]',
        "leave BMI untyped so the transformer silently drops it",
        "behaviour",
    ),
    (
        "preprocess.py",
        '("numeric", StandardScaler(), numeric),',
        '("numeric", "passthrough", numeric),',
        "disable scaling",
        "behaviour",
    ),
    # --- Reproducibility ----------------------------------------------------
    (
        "preprocess.py",
        "RANDOM_STATE = 42",
        "RANDOM_STATE = 7",
        "change the seed",
        "constant",
    ),
    (
        "preprocess.py",
        "TEST_SIZE = 0.2",
        "TEST_SIZE = 0.3",
        "change the split ratio",
        "constant",
    ),
    # --- Data integrity -----------------------------------------------------
    (
        "fetch_data.py",
        "EXPECTED_ROWS = 253680",
        "EXPECTED_ROWS = 999",
        "wrong expected row count",
        "constant",
    ),
    (
        "fetch_data.py",
        "EXPECTED_COLS = 23",
        "EXPECTED_COLS = 22",
        "wrong expected column count",
        "constant",
    ),
    (
        "fetch_data.py",
        "    if require_checksum and digest != EXPECTED_SHA256:",
        "    if False and digest != EXPECTED_SHA256:",
        "disable the checksum check",
        "behaviour",
    ),
    (
        "fetch_data.py",
        "        temp_path.replace(path)",
        "        pass  # mutated",
        "break the atomic write",
        "behaviour",
    ),
    (
        "fetch_data.py",
        "            if attempt == attempts:\n                raise",
        "            if attempt == attempts:\n                pass",
        "swallow the final download failure",
        "behaviour",
    ),
    # --- The operational metric --------------------------------------------
    (
        "evaluate.py",
        "    order = np.argsort(probs)[::-1]",
        "    order = np.argsort(probs)",
        "rank the queue worst-first",
        "behaviour",
    ),
    (
        "evaluate.py",
        "        found = int(ranked[:n_tested].sum())",
        "        found = int(ranked[:n_tested].sum()) + 1",
        "off-by-one in cases found",
        "behaviour",
    ),
    (
        "stats.py",
        "    ranked = actual[np.argsort(probs)[::-1]]",
        "    ranked = actual[np.argsort(probs)]",
        "reverse the yield ranking",
        "behaviour",
    ),
    # --- Uncertainty --------------------------------------------------------
    (
        "stats.py",
        "    alpha = (1.0 - confidence) / 2.0",
        "    alpha = 0.4",
        "quietly narrow the bootstrap interval",
        "behaviour",
    ),
    (
        "stats.py",
        "CONFIDENCE = 0.95",
        "CONFIDENCE = 0.80",
        "lower the confidence level",
        "constant",
    ),
    # --- The parsimony argument --------------------------------------------
    (
        "parsimony.py",
        '    return clone(T.build_estimators()["hist_gradient_boosting"])',
        "    return search_estimator()",
        "score short forms with the search estimator, not the production one",
        "behaviour",
    ),
    (
        "parsimony.py",
        "STOPPING_MARGIN = 0.005",
        "STOPPING_MARGIN = 0.5",
        "loosen the stopping rule until it endorses any length",
        "constant",
    ),
    (
        "parsimony.py",
        "REPORTED_CAPACITY = 0.20",
        "REPORTED_CAPACITY = 0.50",
        "change the reported capacity",
        "constant",
    ),
    # --- The equity audit ---------------------------------------------------
    (
        "fairness.py",
        "CAPACITY = 0.20",
        "CAPACITY = 0.60",
        "audit at the wrong capacity",
        "constant",
    ),
    (
        "fairness.py",
        'TIER = "conversation"',
        'TIER = "plus_clinical"',
        "audit a tier the recommendation does not deploy",
        "constant",
    ),
    (
        "fairness.py",
        "MIN_SUBGROUP_SIZE = 300",
        "MIN_SUBGROUP_SIZE = 5",
        "report subgroups too small to mean anything",
        "constant",
    ),
    # --- The external comparison --------------------------------------------
    (
        "baselines.py",
        "BAND_35 = 4",
        "BAND_35 = 1",
        "widen the USPSTF age floor to everyone",
        "behaviour",
    ),
    (
        "baselines.py",
        "            found = stats.yield_at_capacity(probs, actual, capacity)",
        "            found = stats.yield_at_capacity(probs, actual, 0.9)",
        "score the model at a capacity the rule never spends",
        "behaviour",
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
        for i, (fname, _, _, label, kind) in enumerate(MUTATIONS, start=1):
            print(f"{i:3d}. [{kind:9s}] [{fname}] {label}")
        return

    # The suite must be green before anything is mutated. run_suite() reports
    # "caught" for any non-zero exit, so a single pre-existing failure makes
    # every mutation look caught and the whole score meaningless. This has
    # happened: an unrelated broken fixture once produced a spurious 30/30.
    print("Checking the suite is green before mutating anything...")
    if not run_suite():
        print(
            "\n  The test suite already fails. Every mutation would be scored\n"
            "  'caught' against a red baseline, which measures nothing.\n"
            "  Fix the suite, then rerun.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    print("  green.\n")

    backup = Path(tempfile.mkdtemp()) / "src"
    shutil.copytree(SRC, backup)

    print(f"Seeding {len(MUTATIONS)} deliberate bugs, one at a time.\n")
    print(f"  {'#':>3s}  {'caught':7s} {'kind':10s} mutation")
    print("  " + "-" * 70)

    survived, skipped = [], []
    try:
        for i, (fname, old, new, label, kind) in enumerate(MUTATIONS, start=1):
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

            print(f"  {i:3d}  {'YES' if caught else 'NO ':7s} {kind:10s} {label}")
            if not caught:
                survived.append(label)
    finally:
        for restored in backup.glob("*.py"):
            shutil.copy(restored, SRC / restored.name)

    tested = len(MUTATIONS) - len(skipped)
    behavioural = [m for m in MUTATIONS if m[4] == "behaviour"]
    constants = [m for m in MUTATIONS if m[4] == "constant"]

    print("  " + "-" * 70)
    print(f"\n  {tested - len(survived)}/{tested} mutations caught")
    print(
        f"    {len(behavioural)} change what the code computes "
        "-- catching these is behavioural coverage"
    )
    print(
        f"    {len(constants)} change a pinned constant "
        "-- catching these proves the value is guarded, not the behaviour"
    )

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
