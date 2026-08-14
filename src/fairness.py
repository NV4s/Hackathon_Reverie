"""Does the triage work equally well for everyone it would be used on?

A screening tool that ranks well on average can still fail a subgroup, and the
failure mode here is specific and serious: if the model flags a smaller share of
the diabetic people in one group than another, that group gets fewer test kits
for the same underlying need. Average AUC cannot see that.

Three things are measured per subgroup:

  Discrimination  -- ROC-AUC within the subgroup. Can the model tell apart the
                     people who have diabetes from those who do not, *among
                     people like this*?
  Recall parity   -- at one global operating threshold, what share of the
                     subgroup's actual cases get flagged? This is the equal-
                     opportunity criterion, and it is the one that maps onto
                     "who gets a kit".
  Calibration     -- does a stated risk of 30% mean 30% for this group? A group
                     whose risk is systematically understated is pushed down
                     every queue the tool builds.

The subgroups are the axes a public-health reviewer would ask about, plus the
ones this project's own equity argument depends on.

Usage:
    python src/fairness.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

import evaluate as E
import preprocess as P

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# The richer model, audited as a reference point.
TIER = "conversation"

# What actually ships. Auditing only the 17-question model would examine
# something no site will ever run: the recommendation, the printed card and
# the tool all use two questions, and the card's scores carry the survivorship
# floor. So the primary audit reads scores straight out of the shipped lookup
# table -- the number a volunteer would actually write down.
SHIPPED_QUESTIONS = ["GenHlth", "Age"]

# Share of the queue a site can test. Sets the global threshold everything
# below is measured at.
CAPACITY = 0.20

MIN_SUBGROUP_SIZE = 300
MIN_SUBGROUP_CASES = 40

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def build_subgroups(X_test):
    """Axes a reviewer would ask about, described in plain language."""
    age = X_test["Age"]
    income = X_test["Income"]

    return {
        "Sex": {
            "Female": (X_test["Sex"] == 0).to_numpy(),
            "Male": (X_test["Sex"] == 1).to_numpy(),
        },
        "Age": {
            "18-44": (age <= 5).to_numpy(),
            "45-64": ((age >= 6) & (age <= 9)).to_numpy(),
            "65+": (age >= 10).to_numpy(),
        },
        "Household income": {
            "Under $25k": (income <= 4).to_numpy(),
            "$25k-50k": ((income >= 5) & (income <= 6)).to_numpy(),
            "Over $50k": (income >= 7).to_numpy(),
        },
        "Access to care": {
            "Has coverage": (X_test["AnyHealthcare"] == 1).to_numpy(),
            "No coverage": (X_test["AnyHealthcare"] == 0).to_numpy(),
            "Could not afford a doctor": (X_test["NoDocbcCost"] == 1).to_numpy(),
        },
        "Education": {
            "High school or less": (X_test["Education"] <= 4).to_numpy(),
            "Some college or more": (X_test["Education"] >= 5).to_numpy(),
        },
    }


def audit(probs, actual, subgroups, threshold):
    """Discrimination, recall parity, and calibration for each subgroup."""
    results = {}
    for axis, groups in subgroups.items():
        rows = {}
        for label, mask in groups.items():
            n, cases = int(mask.sum()), int(actual[mask].sum())
            if n < MIN_SUBGROUP_SIZE or cases < MIN_SUBGROUP_CASES:
                continue

            sub_actual, sub_probs = actual[mask], probs[mask]
            flagged = sub_probs >= threshold
            true_positive = int((flagged & (sub_actual == 1)).sum())

            rows[label] = {
                "n": n,
                "prevalence": round(float(sub_actual.mean()), 4),
                "auc": round(float(roc_auc_score(sub_actual, sub_probs)), 4),
                "share_flagged": round(float(flagged.mean()), 4),
                # Equal-opportunity criterion: of this group's real cases, how
                # many does the queue actually reach?
                "recall": round(true_positive / cases, 4),
                # Positive mean calibration error: >0 means risk is overstated
                # for this group, <0 means it is understated and they are
                # pushed down the queue.
                "calibration_gap": round(
                    float(sub_probs.mean() - sub_actual.mean()), 4
                ),
            }

        if len(rows) >= 2:
            recalls = [r["recall"] for r in rows.values()]
            aucs = [r["auc"] for r in rows.values()]
            results[axis] = {
                "groups": rows,
                "recall_gap": round(max(recalls) - min(recalls), 4),
                "auc_gap": round(max(aucs) - min(aucs), 4),
            }
    return results


def plot_recall_parity(results, out_path):
    """One bar per subgroup: the share of its cases the queue reaches."""
    labels, recalls, axis_of = [], [], []
    for axis, payload in results.items():
        for label, row in payload["groups"].items():
            labels.append(label)
            recalls.append(row["recall"])
            axis_of.append(axis)

    palette = {
        "Sex": "#3b5f8a",
        "Age": "#2b7a78",
        "Household income": "#c9752f",
        "Access to care": "#b0413e",
        "Education": "#6a5a8c",
    }
    colors = [palette.get(a, "#777") for a in axis_of]

    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    positions = range(len(labels))
    ax.barh(list(positions), recalls, color=colors)
    ax.set_yticks(list(positions), labels, fontsize=8)
    ax.invert_yaxis()

    overall = np.mean(recalls)
    ax.axvline(overall, ls="--", lw=1, color="#444")
    ax.text(overall + 0.008, len(labels) - 0.4, "mean", fontsize=8, color="#444")

    for i, value in enumerate(recalls):
        ax.text(value + 0.008, i, f"{value:.0%}", va="center", fontsize=8)

    ax.set_xlim(0, max(recalls) + 0.12)
    ax.set_xlabel(
        f"Share of the group's diabetes cases flagged at {CAPACITY:.0%} capacity"
    )
    ax.set_title(
        "Who the queue actually reaches",
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles, palette.keys(), fontsize=8, frameon=False, loc="lower right")

    fig.savefig(out_path)
    plt.close(fig)


def shipped_card_scores(X_test):
    """Score each test respondent by looking them up in the printed card.

    Not by re-running the model. The card carries a survivorship floor applied
    after fitting, so its scores and the model's differ for the oldest band --
    and the card is what a volunteer reads. Auditing the model instead would
    audit something nobody deploys.
    """
    path = RESULTS_DIR / "lookup_table.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/export_tool.py` first."
        )

    table = json.loads(path.read_text())["table"]
    lookup = {(cell["genHlth"], cell["age"]): cell["score"] for cell in table}

    pairs = zip(X_test["GenHlth"], X_test["Age"], strict=True)
    return np.array([lookup[(int(g), int(a))] for g, a in pairs])


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    cv_results = E.load_cv_results()
    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)
    actual = y_test.to_numpy()

    print("Refitting the reference model for the audit:")
    fitted = E.fit_selected_models(cv_results, X_train, y_train)

    features = P.FEATURE_SETS[TIER]
    reference_probs = fitted[TIER]["pipeline"].predict_proba(X_test[features])[:, 1]

    # The primary subject of the audit: the instrument that ships.
    probs = shipped_card_scores(X_test)
    print("\nAuditing the shipped two-question card (floored scores).")

    # The threshold a site would actually be operating at.
    threshold = float(np.quantile(probs, 1.0 - CAPACITY))
    print(f"\nOperating threshold at {CAPACITY:.0%} capacity: p >= {threshold:.4f}\n")

    subgroups = build_subgroups(X_test)
    results = audit(probs, actual, subgroups, threshold)

    for axis, payload in results.items():
        print(f"{axis}")
        print(
            f"  {'group':28s} {'n':>7s} {'prev':>6s} {'AUC':>7s} "
            f"{'flagged':>8s} {'recall':>7s} {'calib':>7s}"
        )
        for label, row in payload["groups"].items():
            print(
                f"  {label:28s} {row['n']:7,d} {row['prevalence']:6.1%} "
                f"{row['auc']:7.4f} {row['share_flagged']:8.1%} "
                f"{row['recall']:7.1%} {row['calibration_gap']:+7.3f}"
            )
        print(
            f"  -> recall gap {payload['recall_gap']:.3f}, "
            f"AUC gap {payload['auc_gap']:.3f}\n"
        )

    plot_recall_parity(results, FIGURES_DIR / "fairness.png")
    print("\n  figures/fairness.png\n")

    # Same audit on the richer model, so the report can say whether the
    # shipped card's gaps are its own or inherited from the whole approach.
    reference_threshold = float(np.quantile(reference_probs, 1.0 - CAPACITY))
    reference = audit(reference_probs, actual, subgroups, reference_threshold)

    print("Reference: the 17-question model, same axes and capacity")
    for axis, payload in reference.items():
        print(f"  {axis:20s} recall gap {payload['recall_gap']:.3f}")

    worst_axis = max(results.items(), key=lambda kv: kv[1]["recall_gap"])
    output = {
        "audited": (
            "the shipped two-question card, scored by lookup so the "
            "survivorship floor is included -- this is what a volunteer reads"
        ),
        "reference_tier": TIER,
        "capacity": CAPACITY,
        "operating_threshold": round(threshold, 4),
        "criteria": {
            "auc": "discrimination within the subgroup",
            "recall": (
                "equal-opportunity: share of the group's cases that get flagged"
            ),
            "calibration_gap": (
                "mean predicted minus observed; negative understates risk"
            ),
        },
        "largest_recall_gap": {
            "axis": worst_axis[0],
            "gap": worst_axis[1]["recall_gap"],
        },
        "axes": results,
        "reference_axes": reference,
    }
    path = RESULTS_DIR / "fairness.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")
    print(
        f"Largest recall gap: {worst_axis[0]} "
        f"({worst_axis[1]['recall_gap']:.1%} between best and worst group)"
    )


if __name__ == "__main__":
    main()
