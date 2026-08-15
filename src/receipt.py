"""Print a verification receipt for the whole project.

A submission can claim its numbers are reproducible and that its prose matches
its data. This prints the evidence, so a reader can check the claim in one
command instead of trusting it.

The receipt records what was actually produced on this machine, on this run:
which artifacts exist, the checksum of the input data, the headline figures as
read out of results/*.json, and whether every statistic quoted in the report
still matches the file it came from.

Usage:
    python src/receipt.py
    make verify           # rebuilds everything first, then prints this
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "report.md"
README = ROOT / "README.md"

REQUIRED_RESULTS = [
    "cv_results.json",
    "test_results.json",
    "parsimony_results.json",
    "fairness.json",
    "tuning.json",
    "baselines.json",
    "lookup_table.json",
    "external_validation.json",
    "model_weights.json",
]

REQUIRED_FIGURES = [
    "equipment_gain.png",
    "screening_yield.png",
    "calibration.png",
    "permutation_importance.png",
    "parsimony.png",
    "fairness.png",
    "baselines.png",
    "external_validation.png",
]

TIERS = ["conversation", "plus_scale", "plus_clinical"]


def tick(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_artifacts() -> list[tuple[str, bool]]:
    rows = []
    for name in REQUIRED_RESULTS:
        rows.append((f"results/{name}", (RESULTS / name).exists()))
    for name in REQUIRED_FIGURES:
        rows.append((f"figures/{name}", (ROOT / "figures" / name).exists()))
    for name in ("tool/index.html", "tool/_artifact.html"):
        rows.append((name, (ROOT / name).exists()))
    return rows


def collect_claims(results: dict) -> dict[str, str]:
    """Rebuild every headline figure as the string the write-up should contain."""
    test = results["test_results"]
    parsimony = results["parsimony_results"]
    claims = {}

    for tier in TIERS:
        scores = test["test_scores"][tier]
        claims[f"{tier} ROC-AUC"] = f"{scores['roc_auc']:.4f}"
        claims[f"{tier} PR-AUC"] = f"{scores['average_precision']:.4f}"

        ci = test["uncertainty"][tier]["auc"]
        claims[f"{tier} CI"] = f"{ci['ci_low']:.4f}-{ci['ci_high']:.4f}"

        at20 = next(
            r for r in scores["screening_yield"] if r["capacity"] == 0.20
        )
        claims[f"{tier} cases at 20%"] = f"{at20['cases_found']:,}"
        share = at20["share_of_all_cases_found"] * 100
        claims[f"{tier} share at 20%"] = f"{share:.1f}%"

        dedup = test["duplicate_robustness"]["tiers"][tier]
        claims[f"{tier} deduplicated"] = f"{dedup['dedup_auc']:.4f}"

        claims[f"{tier} Brier"] = f"{test['brier_scores'][tier]:.4f}"
        claims[f"{tier} kits per case"] = f"{at20['kits_per_case_found']:.2f}"

        yield20 = test["uncertainty"][tier]["yield_at_20pct"]
        claims[f"{tier} yield CI"] = (
            f"{yield20['ci_low'] * 100:.1f}-{yield20['ci_high'] * 100:.1f}%"
        )

    for key, diff in test["paired_comparisons"].items():
        claims[f"{key} difference"] = f"{diff['difference']:+.4f}"
        claims[f"{key} CI low"] = f"{diff['ci_low']:+.4f}"

    for row in parsimony["history"]:
        if row["n_questions"] in (1, 2, 3, 4, 5, 8):
            claims[f"{row['n_questions']}-question AUC"] = f"{row['test_roc_auc']:.4f}"

    for label, row in test["queue_sensitivity"].items():
        claims[f"queue: {label}"] = f"{row['lift_vs_random']:.2f}x"

    for tier, row in results["tuning"]["tiers"].items():
        claims[f"{tier} hand-picked CV"] = f"{row['baseline_cv_roc_auc']:.4f}"
        claims[f"{tier} tuned CV"] = f"{row['tuned_cv_roc_auc']:.4f}"

    # Fairness: every group the audit publishes, not a selected few.
    for axis, payload in results["fairness"]["axes"].items():
        for label, row in payload["groups"].items():
            claims[f"fairness {axis}/{label} recall"] = f"{row['recall'] * 100:.1f}%"
            claims[f"fairness {axis}/{label} AUC"] = f"{row['auc']:.4f}"

    # External baselines: the rule's own yield and our advantage over it.
    for row in results["baselines"]["comparisons"]:
        rule = row["rule"].split(" (")[0]
        claims[f"baseline {rule} flagged"] = f"{row['share_flagged'] * 100:.1f}%"
        claims[f"baseline {rule} recall"] = f"{row['recall'] * 100:.1f}%"
        for model, result in row["models_at_same_capacity"].items():
            claims[f"baseline {rule} vs {model}"] = f"{result['recall'] * 100:.1f}%"

    # External validation. These are the numbers a reader is most likely to
    # want to check, because they are the ones that could have gone badly.
    external = results["external_validation"]
    for name, row in external["pooled"].items():
        claims[f"NHANES pooled {name} AUC"] = f"{row['roc_auc']:.4f}"
        claims[f"NHANES pooled {name} yield"] = f"{row['yield_at_20pct'] * 100:.1f}%"
        claims[f"NHANES pooled {name} lift"] = f"{row['lift_vs_random']:.2f}"
    for row in external["per_cycle"]:
        claims[f"NHANES {row['cycle']} lab AUC"] = f"{row['lab']['roc_auc']:.4f}"

    undiagnosed = external["undiagnosed_test"]
    claims["NHANES undiagnosed count"] = str(undiagnosed["n_undiagnosed"])
    claims["NHANES lab-positive count"] = f"{undiagnosed['n_lab_positive']:,}"
    for key in ("caught_at_20pct_diagnosed", "caught_at_20pct_undiagnosed"):
        claims[f"NHANES {key}"] = f"{undiagnosed[key] * 100:.1f}%"
    claims["NHANES recall gap"] = f"{undiagnosed['recall_gap'] * 100:.1f}"

    weights = results["model_weights"]
    claims["intake model AUC"] = f"{weights['test_roc_auc']:.4f}"

    return claims


def main() -> None:
    missing_results = [n for n in REQUIRED_RESULTS if not (RESULTS / n).exists()]
    if missing_results:
        print(f"Cannot print a receipt: missing {missing_results}", file=sys.stderr)
        print("Run `make pipeline` first.", file=sys.stderr)
        raise SystemExit(1)

    results = {
        name.removesuffix(".json"): json.loads((RESULTS / name).read_text())
        for name in REQUIRED_RESULTS
    }

    print("=" * 72)
    print("  VERIFICATION RECEIPT")
    print("  Two Questions and a Clipboard -- ReverieHacks 2026 Datathon")
    print("=" * 72)
    print(f"  Generated   {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"  Python      {platform.python_version()} on {platform.system()}")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=ROOT, check=False,
        ).stdout.strip()
        if commit:
            print(f"  Commit      {commit}")
    except OSError:
        pass

    # --- Input data -------------------------------------------------------
    print("\n" + "-" * 72)
    print("  INPUT DATA")
    print("-" * 72)
    data_path = ROOT / "data" / "data.csv"
    if data_path.exists():
        import fetch_data

        digest = sha256_of(data_path)
        matches = digest == fetch_data.EXPECTED_SHA256
        print(f"  {tick(matches)}  sha256 {digest[:32]}...")
        print(
            f"        {fetch_data.EXPECTED_ROWS:,} rows expected "
            "from UCI dataset 891"
        )
    else:
        print("  FAIL  data/data.csv absent -- run `make data` before verifying")
        matches = False

    # --- Artifacts --------------------------------------------------------
    print("\n" + "-" * 72)
    print("  GENERATED ARTIFACTS")
    print("-" * 72)
    artifacts = check_artifacts()
    for name, exists in artifacts:
        print(f"  {tick(exists)}  {name}")
    all_present = all(exists for _, exists in artifacts)

    # --- Prose vs data ----------------------------------------------------
    print("\n" + "-" * 72)
    print("  PUBLISHED FIGURES, REBUILT FROM results/*.json AND SOUGHT IN THE PROSE")
    print("-" * 72)
    report_text = REPORT.read_text() if REPORT.exists() else ""
    readme_text = README.read_text() if README.exists() else ""
    combined = report_text + readme_text

    claims = collect_claims(results)
    missing = [label for label, value in claims.items() if value not in combined]

    for label, value in sorted(claims.items()):
        if value not in combined:
            print(f"  FAIL  {label}: {value} is not in the write-up")
    print(f"  {len(claims) - len(missing)}/{len(claims)} figures found in the write-up")

    # --- Headline ---------------------------------------------------------
    print("\n" + "-" * 72)
    print("  HEADLINE RESULTS")
    print("-" * 72)
    test = results["test_results"]
    two = next(
        r for r in results["parsimony_results"]["history"] if r["n_questions"] == 2
    )
    conv20 = next(
        r
        for r in test["test_scores"]["conversation"]["screening_yield"]
        if r["capacity"] == 0.20
    )
    conv_auc = test["test_scores"]["conversation"]["roc_auc"]
    print(f"  Conversation-only ROC-AUC        {conv_auc:.4f}")
    conv_share = conv20["share_of_all_cases_found"]
    print(f"  Cases found at 20% capacity      {conv_share:.1%}")
    print(
        f"  Kits per case found              "
        f"{conv20['kits_per_case_found']:.2f}  "
        f"(random {conv20['kits_per_case_if_random']:.2f})"
    )
    print(f"  Two-question ROC-AUC             {two['test_roc_auc']:.4f}")
    print(f"  Two-question yield at 20%        {two['yield_at_20pct']:.1%}")
    worst = results["fairness"]["largest_recall_gap"]
    print(
        f"  Largest fairness recall gap      "
        f"{worst['gap']:.1%} ({worst['axis']})"
    )

    # --- Verdict ----------------------------------------------------------
    print("\n" + "=" * 72)
    passed = matches and all_present and not missing
    if passed:
        print(
            f"  RESULT: every artifact rebuilt; all {len(claims)} checked figures\n"
            "          appear in the write-up with the value the data gives them."
        )
        print(
            "  SCOPE:  a substring search over report.md + README.md. It proves the\n"
            "          number is present and correct, not that it sits in the right\n"
            "          sentence. Prose claims with no number are not machine-checkable."
        )
    else:
        print("  RESULT: FAILED -- see the lines marked FAIL above.")
    print("=" * 72)

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
