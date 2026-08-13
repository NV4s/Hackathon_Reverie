"""How short can the screening questionnaire get before it stops working?

The permutation importance in evaluate.py showed the zero-equipment model
leaning heavily on a couple of questions. This script tests that directly by
building the questionnaire up one question at a time, always adding whichever
remaining question helps most.

Methodology note: question selection uses cross-validated ROC-AUC on the
**training split only**. Running the greedy search against the test set would
let the selection procedure peek at held-out data and would overstate how well
the short form generalises. The resulting instruments are scored once on the
test set at the end.

Usage:
    python src/parsimony.py
"""

import json
import time
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

import preprocess as P
import stats
import train as T

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

MAX_QUESTIONS = 8
CV_FOLDS = 3  # fewer folds than train.py: this runs hundreds of fits

# The capacity the report plans against: a site that can test 20% of its queue.
REPORTED_CAPACITY = 0.20

# Pre-declared stopping rule, applied to the *cross-validated* curve so that
# the choice of how many questions to recommend never consults the test set.
# "Smallest questionnaire whose CV AUC comes within this margin of asking all
# seventeen." Declared here rather than chosen after seeing the results.
STOPPING_MARGIN = 0.005

# Plain-English question wording, so the output reads as an instrument rather
# than a list of column names.
QUESTION_TEXT = {
    "GenHlth": (
        "Would you say your health in general is excellent, very good, good, "
        "fair, or poor?"
    ),
    "Age": "Which age band are you in?",
    "DiffWalk": "Do you have serious difficulty walking or climbing stairs?",
    "HeartDiseaseorAttack": (
        "Have you ever been told you had coronary heart disease or a heart attack?"
    ),
    "HvyAlcoholConsump": (
        "Are you a heavy drinker (>14 drinks/week for men, >7 for women)?"
    ),
    "Sex": "What is your sex?",
    "Income": "Which income band is your household in?",
    "PhysHlth": "In the past 30 days, how many days was your physical health not good?",
    "MentHlth": "In the past 30 days, how many days was your mental health not good?",
    "Education": "What is the highest grade or year of school you completed?",
    "Smoker": "Have you smoked at least 100 cigarettes in your life?",
    "PhysActivity": (
        "Have you done physical activity in the past 30 days outside of work?"
    ),
    "Fruits": "Do you eat fruit one or more times per day?",
    "Veggies": "Do you eat vegetables one or more times per day?",
    "Stroke": "Have you ever been told you had a stroke?",
    "AnyHealthcare": "Do you have any kind of health care coverage?",
    "NoDocbcCost": (
        "In the past 12 months, was there a time you needed a doctor but could "
        "not afford one?"
    ),
}

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def search_estimator():
    """A lighter configuration used only to *rank* candidate questions.

    The greedy search runs hundreds of fits, so it uses a cheaper model. No
    number produced by this estimator is reported: it decides the order in
    which questions are added, and nothing else.
    """
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        random_state=P.RANDOM_STATE,
    )


def production_estimator():
    """The exact estimator train.py uses, for every number that gets reported.

    This matters more than it looks. The short-form AUCs are divided by the
    full clinical model's AUC to express "share of ranking skill". That ratio
    is only meaningful if numerator and denominator come from the same model
    configuration -- otherwise the comparison silently conflates "fewer
    questions" with "different hyperparameters".
    """
    return clone(T.build_estimators()["hist_gradient_boosting"])


def greedy_forward_selection(X_train, y_train, pool, max_questions):
    """Add questions one at a time, choosing by cross-validated ROC-AUC."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=P.RANDOM_STATE)
    selected, history, remaining = [], [], list(pool)

    for step in range(1, max_questions + 1):
        best_feature, best_score = None, -np.inf

        for candidate in remaining:
            trial = [*selected, candidate]
            score = cross_val_score(
                P.make_pipeline(trial, search_estimator()),
                X_train[trial],
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
            ).mean()
            if score > best_score:
                best_feature, best_score = candidate, score

        selected.append(best_feature)
        remaining.remove(best_feature)
        history.append(
            {
                "n_questions": step,
                "added": best_feature,
                "question": QUESTION_TEXT.get(best_feature, best_feature),
                "cv_roc_auc": round(float(best_score), 4),
            }
        )
        print(f"  {step}: + {best_feature:22s} CV ROC-AUC {best_score:.4f}")

    return selected, history


def plot_parsimony(history, full_conversation_auc, clinical_auc, out_path):
    counts = [h["n_questions"] for h in history]
    scores = [h["test_roc_auc"] for h in history]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    ax.axhline(clinical_auc, ls="--", lw=1.3, color="#3b5f8a")
    ax.text(
        MAX_QUESTIONS, clinical_auc + 0.004,
        f"full clinical workup, 21 features ({clinical_auc:.3f})",
        ha="right", fontsize=8, color="#3b5f8a",
    )
    ax.axhline(full_conversation_auc, ls="--", lw=1.3, color="#2b7a78")
    ax.text(
        MAX_QUESTIONS, full_conversation_auc + 0.004,
        f"all 17 questions ({full_conversation_auc:.3f})",
        ha="right", fontsize=8, color="#2b7a78",
    )

    ax.plot(counts, scores, marker="o", ms=5, lw=2, color="#b0413e")
    for h in history[:3]:
        ax.annotate(
            h["added"],
            xy=(h["n_questions"], h["test_roc_auc"]),
            xytext=(h["n_questions"] + 0.12, h["test_roc_auc"] - 0.012),
            fontsize=8,
            color="#b0413e",
        )

    ax.set_xlabel("Number of questions asked")
    ax.set_ylabel("ROC-AUC (held-out test set)")
    ax.set_title(
        "Two questions do most of the work",
        fontweight="bold",
    )
    ax.set_xticks(counts)
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    test_results_path = RESULTS_DIR / "test_results.json"
    if not test_results_path.exists():
        raise FileNotFoundError(
            f"{test_results_path} not found. Run `python src/evaluate.py` first."
        )
    reference = json.loads(test_results_path.read_text())["test_scores"]

    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)

    n_pool = len(P.FEATURE_SETS["conversation"])
    print(f"Greedy forward selection over {n_pool} questions")
    print(f"(selection by {CV_FOLDS}-fold CV on the training split only)\n")

    start = time.perf_counter()
    selected, history = greedy_forward_selection(
        X_train, y_train, P.FEATURE_SETS["conversation"], MAX_QUESTIONS
    )
    print(f"\nSelection took {time.perf_counter() - start:.0f}s")

    # Apply the pre-declared stopping rule to the CV curve, before the test set
    # is touched. This is what makes the recommended length a train-side choice.
    full_cv_auc = max(h["cv_roc_auc"] for h in history)
    within_margin = [
        h["n_questions"]
        for h in history
        if h["cv_roc_auc"] >= full_cv_auc - STOPPING_MARGIN
    ]
    rule_based_k = min(within_margin) if within_margin else MAX_QUESTIONS
    print(
        f"\nStopping rule (declared before scoring): smallest k within "
        f"{STOPPING_MARGIN} CV AUC of the best observed ({full_cv_auc:.4f}) "
        f"-> k = {rule_based_k}"
    )

    print("\nScoring each short form once on the held-out test set:")
    print("(production estimator, matching train.py, so ratios are comparable)")
    actual = y_test.to_numpy()
    for i, entry in enumerate(history, start=1):
        subset = selected[:i]
        pipeline = P.make_pipeline(subset, production_estimator())
        pipeline.fit(X_train[subset], y_train)
        probs = pipeline.predict_proba(X_test[subset])[:, 1]

        auc = stats.auc_ci(actual, probs)
        yield_at = stats.yield_ci(probs, actual, REPORTED_CAPACITY)

        entry["test_roc_auc"] = round(auc["auc"], 4)
        entry["test_roc_auc_ci"] = [round(auc["ci_low"], 4), round(auc["ci_high"], 4)]
        entry["yield_at_20pct"] = round(yield_at["yield"], 4)
        entry["yield_at_20pct_ci"] = [
            round(yield_at["ci_low"], 4),
            round(yield_at["ci_high"], 4),
        ]
        print(
            f"  {i} question(s): ROC-AUC {auc['auc']:.4f} "
            f"[{auc['ci_low']:.4f}, {auc['ci_high']:.4f}]   "
            f"finds {yield_at['yield']:.1%} of cases at 20% capacity"
        )

    conversation_auc = reference["conversation"]["roc_auc"]
    clinical_auc = reference["plus_clinical"]["roc_auc"]

    # Express each short form as a share of the ranking skill of the full
    # clinical model, measured above the 0.5 floor of random ranking.
    #
    # This ratio flatters short forms: ROC-AUC is bounded well below 1 for this
    # problem, so a model far worse operationally can still post a high share.
    # It is reported alongside the yield above, never instead of it.
    for entry in history:
        entry["share_of_clinical_skill"] = round(
            (entry["test_roc_auc"] - 0.5) / (clinical_auc - 0.5), 4
        )

    print("\nMarginal gain per added question (paired, on the test set):")
    for previous, current in pairwise(history):
        delta = current["test_roc_auc"] - previous["test_roc_auc"]
        print(
            f"  question {current['n_questions']}: {delta:+.4f} AUC "
            f"({current['added']})"
        )

    recommended = history[rule_based_k - 1]
    two = history[1]
    print(
        f"\n  Rule-based length is {rule_based_k} questions "
        f"(ROC-AUC {recommended['test_roc_auc']:.4f}).\n"
        f"  Two questions ({', '.join(selected[:2])}) reach "
        f"ROC-AUC {two['test_roc_auc']:.4f} "
        f"[{two['test_roc_auc_ci'][0]:.4f}, {two['test_roc_auc_ci'][1]:.4f}] -- "
        f"{two['share_of_clinical_skill']:.1%} of the full clinical model's "
        f"ranking skill, finding {two['yield_at_20pct']:.1%} of cases at 20% "
        f"capacity."
    )

    plot_parsimony(
        history, conversation_auc, clinical_auc, FIGURES_DIR / "parsimony.png"
    )
    print("\n  figures/parsimony.png")

    output = {
        "method": (
            "Greedy forward selection. Questions chosen by "
            f"{CV_FOLDS}-fold cross-validated ROC-AUC on the training split "
            "using a lighter estimator; each resulting short form then refitted "
            "with the production estimator from train.py and scored once on the "
            "held-out test set, so short-form AUCs and the clinical reference "
            "come from the same model configuration."
        ),
        "stopping_rule": (
            f"Smallest k whose cross-validated AUC is within {STOPPING_MARGIN} "
            "of the best observed CV AUC. Applied to training-split CV only, "
            "so questionnaire length is never chosen by looking at the test set."
        ),
        "stopping_margin": STOPPING_MARGIN,
        "rule_based_n_questions": rule_based_k,
        "reported_capacity": REPORTED_CAPACITY,
        "random_state": P.RANDOM_STATE,
        "max_questions": MAX_QUESTIONS,
        "selected_order": selected,
        "reference_auc": {
            "all_17_questions": conversation_auc,
            "full_clinical_21_features": clinical_auc,
        },
        "caveat": (
            "share_of_clinical_skill is a Gini ratio ((AUC-0.5)/(ref-0.5)). It "
            "flatters short forms because achievable AUC here is well below 1. "
            "yield_at_20pct is the operational metric and should be read first."
        ),
        "history": history,
    }
    path = RESULTS_DIR / "parsimony_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
