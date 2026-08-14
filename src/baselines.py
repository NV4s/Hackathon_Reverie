"""How does the model compare against the rules clinics already use?

Until this existed, the project measured itself against random allocation and
against its own richer tiers. Neither is the real competitor. A screening site
deciding who to test today does not roll dice -- it applies a guideline, and the
relevant question is whether a model beats the guideline.

Three external baselines, all implementable exactly from this dataset:

  USPSTF 2021   Screen adults 35-70 with BMI >= 25. The current US Preventive
                Services Task Force recommendation. Needs a scale.
                https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes
  USPSTF 2015   The previous version: ages 40-70, BMI >= 25. Included to show
                what the 2021 expansion bought.
  Age >= 45     The oldest rule of thumb, and the only one of the three that
                needs no equipment at all.

The comparison is made at **matched capacity**. A threshold rule flags whatever
share of the queue it flags; comparing its recall against a model operating at
some other capacity would be meaningless. So for each rule we record how much of
the queue it selects, then ask what our model finds when handed exactly that
many test kits.

Usage:
    python src/baselines.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import evaluate as E
import parsimony
import preprocess as P
import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# BRFSS age bands are 5-year codes: 1 = 18-24, 4 = 35-39, 6 = 45-49,
# 10 = 65-69, 11 = 70-74. The guideline ages map onto band edges, so
# "35-70" is taken as bands 4-10 (35-69) and noted as such in the report.
BAND_35 = 4
BAND_40 = 5
BAND_45 = 6
BAND_69 = 10

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def build_rules(X_test):
    """Each rule as a boolean mask over the test rows, plus what it costs."""
    age = X_test["Age"]
    bmi = X_test["BMI"]

    return {
        "USPSTF 2021 (age 35-69, BMI>=25)": {
            "mask": ((age >= BAND_35) & (age <= BAND_69) & (bmi >= 25)).to_numpy(),
            "equipment": "scale",
            "source": "USPSTF 2021 recommendation statement",
        },
        "USPSTF 2015 (age 40-69, BMI>=25)": {
            "mask": ((age >= BAND_40) & (age <= BAND_69) & (bmi >= 25)).to_numpy(),
            "equipment": "scale",
            "source": "USPSTF 2015 recommendation statement (superseded)",
        },
        "Age 45 or over": {
            "mask": (age >= BAND_45).to_numpy(),
            "equipment": "none",
            "source": "long-standing clinical rule of thumb",
        },
    }


def compare(probs_by_model, rules, actual):
    """Score each rule, then each model at the same capacity that rule uses."""
    total_cases = int(actual.sum())
    rows = []

    for name, rule in rules.items():
        mask = rule["mask"]
        flagged = int(mask.sum())
        caught = int(actual[mask].sum())
        capacity = flagged / len(actual)

        entry = {
            "rule": name,
            "equipment": rule["equipment"],
            "source": rule["source"],
            "share_flagged": round(capacity, 4),
            "cases_found": caught,
            "recall": round(caught / total_cases, 4),
            "positive_rate_among_flagged": (
                round(caught / flagged, 4) if flagged else None
            ),
            "models_at_same_capacity": {},
        }

        # What each model finds when given exactly as many kits as the rule
        # would have spent.
        for model_name, probs in probs_by_model.items():
            found = stats.yield_at_capacity(probs, actual, capacity)
            entry["models_at_same_capacity"][model_name] = {
                "recall": round(found, 4),
                "cases_found": round(found * total_cases),
                "advantage_over_rule": round(found - caught / total_cases, 4),
            }
        rows.append(entry)

    return rows


def plot_comparison(rows, out_path):
    """One grouped bar per rule: the guideline against the model, same budget."""
    labels = [
        r["rule"].split(" (")[0] + f"\n({r['share_flagged']:.0%} of queue)"
        for r in rows
    ]
    rule_recall = [r["recall"] for r in rows]
    model_recall = [
        r["models_at_same_capacity"]["conversation (17 questions)"]["recall"]
        for r in rows
    ]
    two_recall = [
        r["models_at_same_capacity"]["two questions"]["recall"] for r in rows
    ]

    x = np.arange(len(rows))
    width = 0.27

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(x - width, rule_recall, width, label="The guideline rule", color="#8a8f99")
    ax.bar(x, two_recall, width, label="Two questions", color="#c9752f")
    ax.bar(x + width, model_recall, width, label="All 17 questions", color="#2b7a78")

    for i in range(len(rows)):
        trio = (
            (-width, rule_recall[i]),
            (0, two_recall[i]),
            (width, model_recall[i]),
        )
        for offset, value in trio:
            ax.text(
                i + offset, value + 0.012, f"{value:.0%}", ha="center", fontsize=7.5
            )

    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Share of all diabetes cases found")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Against the rules clinics already use, at the same number of kits",
        fontweight="bold",
    )
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    cv_results = E.load_cv_results()
    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)
    actual = y_test.to_numpy()

    print("Fitting the models to compare against the guidelines:")
    fitted = E.fit_selected_models(cv_results, X_train, y_train)

    questions = ["GenHlth", "Age"]
    two = P.make_pipeline(questions, parsimony.production_estimator())
    two.fit(X_train[questions], y_train)
    print("  fitted two questions: hist_gradient_boosting")

    probs_by_model = {
        "conversation (17 questions)": fitted["conversation"]["pipeline"].predict_proba(
            X_test[P.FEATURE_SETS["conversation"]]
        )[:, 1],
        "two questions": two.predict_proba(X_test[questions])[:, 1],
    }

    rules = build_rules(X_test)
    rows = compare(probs_by_model, rules, actual)

    print("\nEach guideline, and what our models find on the same budget:")
    for row in rows:
        print(f"\n  {row['rule']}  [{row['equipment']}]")
        print(
            f"    flags {row['share_flagged']:.1%} of the queue, "
            f"finds {row['recall']:.1%} of cases"
        )
        for model_name, result in row["models_at_same_capacity"].items():
            print(
                f"    {model_name:28s} {result['recall']:.1%} "
                f"({result['advantage_over_rule']:+.1%})"
            )

    plot_comparison(rows, FIGURES_DIR / "baselines.png")
    print("\n  figures/baselines.png")

    output = {
        "method": (
            "Each published screening rule is applied to the held-out test set. "
            "Because a threshold rule selects whatever share of the queue it "
            "selects, each model is then scored at exactly that capacity, so "
            "the comparison holds the number of test kits fixed."
        ),
        "n_test": len(X_test),
        "total_cases": int(actual.sum()),
        "comparisons": rows,
    }
    path = RESULTS_DIR / "baselines.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
