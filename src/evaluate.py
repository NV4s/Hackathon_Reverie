"""Score the selected models on held-out data and build the figures.

train.py chose a model per equipment tier using cross-validation on the
training split only. This script fits those choices on the full training split
and touches the test set once.

Beyond the usual metrics it produces the number that actually matters to a
screening programme: the **screening yield curve**. A site with a fixed number
of test kits works down a risk-ranked list until the kits run out, so the
operational question is "of the people we test, how many turn out to have
diabetes?" -- compared against handing kits out at random.

Usage:
    python src/evaluate.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import preprocess as P
import stats
import train as T

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

TIER_LABELS = {
    "conversation": "Conversation only\n(17 questions, $0)",
    "plus_scale": "+ scale & tape measure\n(18 features, ~$30)",
    "plus_clinical": "+ BP cuff & lab history\n(21 features, clinic)",
}
TIER_COLORS = {
    "conversation": "#2b7a78",
    "plus_scale": "#c9752f",
    "plus_clinical": "#3b5f8a",
}

# Capacities to report in the yield table: share of attendees a site can test.
CAPACITIES = [0.05, 0.10, 0.20, 0.30, 0.50]

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def load_cv_results() -> dict:
    path = RESULTS_DIR / "cv_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python src/train.py` first.")
    return json.loads(path.read_text())


def fit_selected_models(cv_results, X_train, y_train):
    """Refit each tier's cross-validation winner on the full training split.

    The estimator is cloned per tier. Pipeline does not copy the steps handed
    to it, so reusing one estimator object across tiers would leave all three
    pipelines pointing at the same fitted model.
    """
    estimators = T.build_estimators()
    fitted = {}
    for tier_name, features in P.FEATURE_SETS.items():
        best_name = cv_results["feature_sets"][tier_name]["best_model"]
        pipeline = P.make_pipeline(features, clone(estimators[best_name]))
        pipeline.fit(X_train[features], y_train)
        fitted[tier_name] = {"name": best_name, "pipeline": pipeline}
        print(f"  fitted {tier_name}: {best_name}")
    return fitted


def screening_yield(probs, actual, capacities=CAPACITIES):
    """How many cases a site finds if it tests the top-ranked K% of attendees.

    This is the model's whole value proposition expressed in the units a
    programme manager works in: kits spent, cases found, and how much better
    that is than handing kits out at random.
    """
    order = np.argsort(probs)[::-1]
    ranked = actual[order]
    total_cases = int(actual.sum())
    prevalence = actual.mean()

    rows = []
    for capacity in capacities:
        n_tested = round(capacity * len(actual))
        found = int(ranked[:n_tested].sum())
        expected_random = prevalence * n_tested
        rows.append(
            {
                "capacity": capacity,
                "people_tested": n_tested,
                "cases_found": found,
                "share_of_all_cases_found": round(found / total_cases, 4),
                "positive_rate_among_tested": round(found / n_tested, 4),
                "cases_found_if_random": round(expected_random, 1),
                "lift_vs_random": round(found / expected_random, 3),
                # The unit a programme actually budgets in: how many kits does
                # it cost to find one case? Multiply by the price of a kit to
                # get cost per case detected, whatever that price happens to be.
                "kits_per_case_found": round(n_tested / found, 2) if found else None,
                "kits_per_case_if_random": round(1 / prevalence, 2),
            }
        )
    return rows


def plot_equipment_gain(test_scores, out_path):
    """The headline chart: what each piece of equipment actually buys."""
    tiers = list(P.FEATURE_SETS)
    scores = [test_scores[t]["roc_auc"] for t in tiers]

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    bars = ax.bar(
        range(len(tiers)),
        scores,
        color=[TIER_COLORS[t] for t in tiers],
        width=0.6,
    )
    for i, (bar, score) in enumerate(zip(bars, scores, strict=True)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.008,
            f"{score:.4f}",
            ha="center",
            fontweight="bold",
        )
        if i > 0:
            ax.annotate(
                f"+{score - scores[i - 1]:.4f}",
                xy=(i - 0.5, max(scores[i - 1], score) + 0.035),
                ha="center",
                fontsize=8,
                color="#444",
            )

    # A model that ranks at random scores 0.5, so that is the real floor.
    ax.axhline(0.5, ls="--", lw=1, color="#999")
    ax.text(2.42, 0.512, "random ranking", ha="right", fontsize=7.5, color="#777")

    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([TIER_LABELS[t] for t in tiers])
    ax.set_ylabel("ROC-AUC (held-out test set)")
    ax.set_ylim(0.45, max(scores) + 0.09)
    ax.set_title(
        "Most of the signal costs nothing to collect",
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)


def plot_screening_yield(fitted, X_test, y_test, out_path):
    """Cases found against kits spent, for each tier plus a random baseline."""
    actual = y_test.to_numpy()
    total_cases = int(actual.sum())
    grid = np.linspace(0.01, 1.0, 100)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    for tier_name, features in P.FEATURE_SETS.items():
        probs = fitted[tier_name]["pipeline"].predict_proba(X_test[features])[:, 1]
        ranked = actual[np.argsort(probs)[::-1]]
        cumulative = np.cumsum(ranked)
        found = [cumulative[round(g * len(actual)) - 1] / total_cases for g in grid]
        ax.plot(
            grid * 100,
            np.array(found) * 100,
            label=TIER_LABELS[tier_name].replace("\n", " "),
            color=TIER_COLORS[tier_name],
            lw=2,
        )

    ax.plot(
        grid * 100, grid * 100, ls="--", lw=1.2, color="#999", label="Random (no model)"
    )

    # Mark the 20%-capacity operating point discussed in the report.
    ax.axvline(20, ls=":", lw=1, color="#555")
    ax.annotate(
        "20% capacity",
        xy=(21, 92),
        fontsize=8,
        color="#555",
    )

    ax.set_xlabel("Share of attendees given a test kit (%)")
    ax.set_ylabel("Share of all diabetes cases found (%)")
    ax.set_title(
        "Risk-ranking finds far more cases per kit\nthan testing at random",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)


def plot_calibration(fitted, X_test, y_test, out_path):
    """Do the predicted probabilities mean what they say?

    The screening tool shows people a risk number, so systematic over- or
    under-statement is an honesty problem, not just a modelling one.
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color="#999", label="Perfect calibration")

    briers = {}
    for tier_name, features in P.FEATURE_SETS.items():
        probs = fitted[tier_name]["pipeline"].predict_proba(X_test[features])[:, 1]
        true_frac, pred_frac = calibration_curve(
            y_test, probs, n_bins=12, strategy="quantile"
        )
        ax.plot(
            pred_frac,
            true_frac,
            marker="o",
            ms=3.5,
            lw=1.6,
            color=TIER_COLORS[tier_name],
            label=TIER_LABELS[tier_name].split("\n")[0],
        )
        briers[tier_name] = float(brier_score_loss(y_test, probs))

    ax.set_xlabel("Predicted probability of diabetes")
    ax.set_ylabel("Observed rate")
    ax.set_title("Calibration on held-out data", fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)

    return briers


def plot_permutation_importance(fitted, X_test, y_test, out_path, sample=25000):
    """Permutation importance for the zero-equipment model.

    Computed on a random subsample of the test set purely for runtime; the
    ranking is stable well below this size.
    """
    features = P.FEATURE_SETS["conversation"]
    rng = np.random.default_rng(P.RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(sample, len(X_test)), replace=False)

    result = permutation_importance(
        fitted["conversation"]["pipeline"],
        X_test.iloc[idx][features],
        y_test.iloc[idx],
        n_repeats=8,
        random_state=P.RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )

    order = np.argsort(result.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(
        range(len(order)),
        result.importances_mean[order],
        xerr=result.importances_std[order],
        color="#2b7a78",
    )
    ax.set_yticks(range(len(order)), [features[i] for i in order], fontsize=8)
    ax.set_xlabel("Drop in ROC-AUC when the answer is shuffled")
    ax.set_title(
        "Which questions carry the zero-equipment model",
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)

    return {
        features[i]: {
            "mean": float(result.importances_mean[i]),
            "std": float(result.importances_std[i]),
        }
        for i in np.argsort(result.importances_mean)[::-1]
    }


def queue_sensitivity(fitted, X_test, y_test):
    """Does the lift survive when the queue is not a random draw from America?

    This is the most serious threat to the headline number. Every figure in the
    report is computed on a random 20% of a national telephone survey, but the
    people who actually queue at a free screening event are self-selected: older,
    poorer, sicker, and less likely to have a regular doctor.

    Lift over random depends on how much the ranked population varies. Compress
    that variation -- everyone in the queue is 60+, or everyone is uninsured --
    and a risk model has less to separate. Measuring the shrinkage matters more
    than asserting it does not happen.

    Each subgroup below is a proxy for a plausible screening-event population,
    evaluated with the already-fitted conversation-tier model.
    """
    features = P.FEATURE_SETS["conversation"]
    probs = fitted["conversation"]["pipeline"].predict_proba(X_test[features])[:, 1]
    actual = y_test.to_numpy()

    subgroups = {
        "whole test set": np.ones(len(X_test), dtype=bool),
        "could not afford a doctor": (X_test["NoDocbcCost"] == 1).to_numpy(),
        "no health coverage": (X_test["AnyHealthcare"] == 0).to_numpy(),
        "aged 50 or over": (X_test["Age"] >= 7).to_numpy(),
        "household income under $25k": (X_test["Income"] <= 4).to_numpy(),
        "aged 50+ and under $25k": (
            (X_test["Age"] >= 7) & (X_test["Income"] <= 4)
        ).to_numpy(),
    }

    rows = {}
    for label, mask in subgroups.items():
        n = int(mask.sum())
        cases = int(actual[mask].sum())
        if n < 200 or cases < 30:
            continue

        sub_actual, sub_probs = actual[mask], probs[mask]
        found = stats.yield_at_capacity(sub_probs, sub_actual, 0.20)
        prevalence = sub_actual.mean()

        rows[label] = {
            "n": n,
            "prevalence": round(float(prevalence), 4),
            "auc": float(roc_auc_score(sub_actual, sub_probs)),
            "share_of_cases_found_at_20pct": round(found, 4),
            # Testing 20% at random finds 20% of cases, whatever the prevalence.
            "lift_vs_random": round(found / 0.20, 3),
        }
    return rows


def duplicate_leakage_check(df, cv_results):
    """Quantify how much the headline AUCs depend on repeated answer patterns.

    Every feature here is a coarse category, so 24,206 rows (9.5%) share their
    complete answer pattern with another respondent. A random split lets some
    of those patterns appear in both train and test, and a model can memorise
    a pattern rather than generalise from it.

    Whether that counts as leakage is genuinely arguable: new people really do
    turn up with previously-seen answer patterns, and for the two-question model
    all 65 patterns are in training by construction. But the argument should be
    settled with a number rather than an opinion, so this refits on a split
    where no answer pattern straddles the boundary and reports the difference.

    A large drop would mean the reported figures are inflated by memorisation.
    """
    unique = df.drop_duplicates().reset_index(drop=True)
    X = unique.drop(columns=[P.TARGET])
    y = unique[P.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=P.TEST_SIZE, random_state=P.RANDOM_STATE, stratify=y
    )

    estimators = T.build_estimators()
    tiers = {}
    for tier_name, features in P.FEATURE_SETS.items():
        best_name = cv_results["feature_sets"][tier_name]["best_model"]
        pipeline = P.make_pipeline(features, clone(estimators[best_name]))
        pipeline.fit(X_train[features], y_train)
        dedup_auc = roc_auc_score(
            y_test, pipeline.predict_proba(X_test[features])[:, 1]
        )
        tiers[tier_name] = {
            "standard_auc": None,  # filled in by the caller's test_scores
            "dedup_auc": float(dedup_auc),
        }

    return {
        "duplicate_rows": int(len(df) - len(unique)),
        "duplicate_share": float((len(df) - len(unique)) / len(df)),
        "n_unique_rows": len(unique),
        "tiers": tiers,
    }


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    cv_results = load_cv_results()
    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)

    print("Refitting cross-validation winners on the full training split:")
    fitted = fit_selected_models(cv_results, X_train, y_train)

    print("\nHeld-out test performance:")
    test_scores = {}
    tier_probs = {}
    for tier_name, features in P.FEATURE_SETS.items():
        probs = fitted[tier_name]["pipeline"].predict_proba(X_test[features])[:, 1]
        tier_probs[tier_name] = probs
        test_scores[tier_name] = {
            "model": fitted[tier_name]["name"],
            "n_features": len(features),
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "average_precision": float(average_precision_score(y_test, probs)),
            "screening_yield": screening_yield(probs, y_test.to_numpy()),
        }
        s = test_scores[tier_name]
        print(
            f"  {tier_name:14s} ROC-AUC {s['roc_auc']:.4f}   "
            f"PR-AUC {s['average_precision']:.4f}"
        )

    print("\nScreening yield (share of all cases found at each testing capacity):")
    header = "  capacity  " + "".join(f"{t:>16s}" for t in P.FEATURE_SETS)
    print(header)
    for i, capacity in enumerate(CAPACITIES):
        row = f"  {capacity:>7.0%}   "
        for tier_name in P.FEATURE_SETS:
            y = test_scores[tier_name]["screening_yield"][i]
            row += f"{y['share_of_all_cases_found']:>15.1%} "
        print(row)

    conv = test_scores["conversation"]["screening_yield"]
    at20 = next(r for r in conv if r["capacity"] == 0.20)
    print(
        f"\n  At 20% capacity the zero-equipment model finds "
        f"{at20['share_of_all_cases_found']:.1%} of cases "
        f"({at20['lift_vs_random']}x random)."
    )

    print("\nUncertainty (1,000-sample bootstrap over test rows):")
    actual = y_test.to_numpy()
    uncertainty = {}
    for tier_name in P.FEATURE_SETS:
        auc = stats.auc_ci(actual, tier_probs[tier_name])
        yield_at = stats.yield_ci(tier_probs[tier_name], actual, 0.20)
        uncertainty[tier_name] = {"auc": auc, "yield_at_20pct": yield_at}
        print(
            f"  {tier_name:14s} AUC {auc['auc']:.4f} "
            f"[{auc['ci_low']:.4f}, {auc['ci_high']:.4f}]   "
            f"yield@20% {yield_at['yield']:.3f} "
            f"[{yield_at['ci_low']:.3f}, {yield_at['ci_high']:.3f}]"
        )

    print("\nPaired differences (same resampled people scored by both models):")
    comparisons = {}
    for higher, lower in [
        ("plus_scale", "conversation"),
        ("plus_clinical", "plus_scale"),
        ("plus_clinical", "conversation"),
    ]:
        diff = stats.auc_difference_ci(actual, tier_probs[higher], tier_probs[lower])
        comparisons[f"{higher}_minus_{lower}"] = diff
        verdict = "real" if diff["excludes_zero"] else "NOT ESTABLISHED"
        print(
            f"  {higher} - {lower}: {diff['difference']:+.4f} "
            f"[{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}]  {verdict}"
        )

    print("\nQueue sensitivity (does the lift survive a self-selected crowd?):")
    queue = queue_sensitivity(fitted, X_test, y_test)
    print(
        f"  {'subgroup':30s} {'n':>7s} {'prev':>7s} "
        f"{'AUC':>7s} {'found':>7s} {'lift':>6s}"
    )
    for label, row in queue.items():
        print(
            f"  {label:30s} {row['n']:7,d} {row['prevalence']:7.1%} "
            f"{row['auc']:7.4f} {row['share_of_cases_found_at_20pct']:7.1%} "
            f"{row['lift_vs_random']:6.2f}x"
        )

    print("\nDuplicate-row robustness check:")
    dedup = duplicate_leakage_check(df, cv_results)
    for tier_name in P.FEATURE_SETS:
        dedup["tiers"][tier_name]["standard_auc"] = test_scores[tier_name]["roc_auc"]
    print(
        f"  {dedup['duplicate_rows']:,} duplicate answer patterns "
        f"({dedup['duplicate_share']:.1%} of rows) can straddle the split."
    )
    for tier_name, scores in dedup["tiers"].items():
        print(
            f"  {tier_name:14s} standard {scores['standard_auc']:.4f}  "
            f"deduplicated {scores['dedup_auc']:.4f}  "
            f"({scores['dedup_auc'] - scores['standard_auc']:+.4f})"
        )

    print("\nBuilding figures...")
    plot_equipment_gain(test_scores, FIGURES_DIR / "equipment_gain.png")
    plot_screening_yield(fitted, X_test, y_test, FIGURES_DIR / "screening_yield.png")
    briers = plot_calibration(fitted, X_test, y_test, FIGURES_DIR / "calibration.png")
    importance = plot_permutation_importance(
        fitted, X_test, y_test, FIGURES_DIR / "permutation_importance.png"
    )
    figure_names = [
        "equipment_gain",
        "screening_yield",
        "calibration",
        "permutation_importance",
    ]
    for name in figure_names:
        print(f"  figures/{name}.png")

    print("\nBrier scores (lower is better):")
    for tier_name, score in briers.items():
        print(f"  {tier_name:14s} {score:.4f}")

    output = {
        "note": (
            "Test set scored once. "
            "Model choice came from CV on the training split only."
        ),
        "random_state": P.RANDOM_STATE,
        "n_test": len(X_test),
        "test_prevalence": float(y_test.mean()),
        "test_scores": test_scores,
        "equipment_gain": {
            "scale_over_conversation": round(
                test_scores["plus_scale"]["roc_auc"]
                - test_scores["conversation"]["roc_auc"],
                4,
            ),
            "clinical_over_scale": round(
                test_scores["plus_clinical"]["roc_auc"]
                - test_scores["plus_scale"]["roc_auc"],
                4,
            ),
            "conversation_share_of_full_auc": round(
                (test_scores["conversation"]["roc_auc"] - 0.5)
                / (test_scores["plus_clinical"]["roc_auc"] - 0.5),
                4,
            ),
        },
        "brier_scores": briers,
        "uncertainty": uncertainty,
        "paired_comparisons": comparisons,
        "duplicate_robustness": dedup,
        "queue_sensitivity": queue,
        "permutation_importance_conversation": importance,
    }
    path = RESULTS_DIR / "test_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
