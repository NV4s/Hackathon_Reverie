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
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import preprocess as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

MAX_QUESTIONS = 8
CV_FOLDS = 3  # fewer folds than train.py: this runs hundreds of fits

# Plain-English question wording, so the output reads as an instrument rather
# than a list of column names.
QUESTION_TEXT = {
    "GenHlth": "Would you say your health in general is excellent, very good, good, fair, or poor?",
    "Age": "Which age band are you in?",
    "DiffWalk": "Do you have serious difficulty walking or climbing stairs?",
    "HeartDiseaseorAttack": "Have you ever been told you had coronary heart disease or a heart attack?",
    "HvyAlcoholConsump": "Are you a heavy drinker (>14 drinks/week for men, >7 for women)?",
    "Sex": "What is your sex?",
    "Income": "Which income band is your household in?",
    "PhysHlth": "In the past 30 days, how many days was your physical health not good?",
    "MentHlth": "In the past 30 days, how many days was your mental health not good?",
    "Education": "What is the highest grade or year of school you completed?",
    "Smoker": "Have you smoked at least 100 cigarettes in your life?",
    "PhysActivity": "Have you done physical activity in the past 30 days outside of work?",
    "Fruits": "Do you eat fruit one or more times per day?",
    "Veggies": "Do you eat vegetables one or more times per day?",
    "Stroke": "Have you ever been told you had a stroke?",
    "AnyHealthcare": "Do you have any kind of health care coverage?",
    "NoDocbcCost": "In the past 12 months, was there a time you needed a doctor but could not afford one?",
}

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def estimator():
    """A lighter configuration than train.py, since this runs hundreds of fits."""
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        random_state=P.RANDOM_STATE,
    )


def greedy_forward_selection(X_train, y_train, pool, max_questions):
    """Add questions one at a time, choosing by cross-validated ROC-AUC."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=P.RANDOM_STATE)
    selected, history, remaining = [], [], list(pool)

    for step in range(1, max_questions + 1):
        best_feature, best_score = None, -np.inf

        for candidate in remaining:
            trial = selected + [candidate]
            score = cross_val_score(
                P.make_pipeline(trial, estimator()),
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

    print(f"Greedy forward selection over {len(P.FEATURE_SETS['conversation'])} questions")
    print(f"(selection by {CV_FOLDS}-fold CV on the training split only)\n")

    start = time.perf_counter()
    selected, history = greedy_forward_selection(
        X_train, y_train, P.FEATURE_SETS["conversation"], MAX_QUESTIONS
    )
    print(f"\nSelection took {time.perf_counter() - start:.0f}s")

    print("\nScoring each short form once on the held-out test set:")
    for i, entry in enumerate(history, start=1):
        subset = selected[:i]
        pipeline = P.make_pipeline(subset, estimator())
        pipeline.fit(X_train[subset], y_train)
        auc = roc_auc_score(y_test, pipeline.predict_proba(X_test[subset])[:, 1])
        entry["test_roc_auc"] = round(float(auc), 4)
        print(f"  {i} question(s): ROC-AUC {auc:.4f}")

    conversation_auc = reference["conversation"]["roc_auc"]
    clinical_auc = reference["plus_clinical"]["roc_auc"]

    # Express each short form as a share of the ranking skill of the full
    # clinical model, measured above the 0.5 floor of random ranking.
    for entry in history:
        entry["share_of_clinical_skill"] = round(
            (entry["test_roc_auc"] - 0.5) / (clinical_auc - 0.5), 4
        )

    two = history[1]
    print(
        f"\n  {two['n_questions']} questions ({', '.join(selected[:2])}) reach "
        f"ROC-AUC {two['test_roc_auc']:.4f} -- "
        f"{two['share_of_clinical_skill']:.1%} of the full clinical model's "
        f"ranking skill."
    )

    plot_parsimony(
        history, conversation_auc, clinical_auc, FIGURES_DIR / "parsimony.png"
    )
    print("\n  figures/parsimony.png")

    output = {
        "method": (
            "Greedy forward selection. Questions chosen by "
            f"{CV_FOLDS}-fold cross-validated ROC-AUC on the training split; "
            "each resulting short form scored once on the held-out test set."
        ),
        "random_state": P.RANDOM_STATE,
        "max_questions": MAX_QUESTIONS,
        "selected_order": selected,
        "reference_auc": {
            "all_17_questions": conversation_auc,
            "full_clinical_21_features": clinical_auc,
        },
        "history": history,
    }
    path = RESULTS_DIR / "parsimony_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
