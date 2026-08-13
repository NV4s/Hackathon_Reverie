"""Score the selected models on the held-out test set and build the figures.

train.py chose a model per feature set using cross-validation on the training
split only. This script fits those choices on the full training split and
touches the test set once.

It also runs two robustness checks that the report depends on:

  1. A leakage probe. 'Debtor' and 'Tuition fees up to date' are treated as
     admission-time features, but the upstream documentation does not say
     when they were recorded. If they actually reflect status later in the
     year, they smuggle future information into the admission model. Refitting
     without them bounds how much of that model's performance rests on them.

  2. A dropout-recall sweep. Macro-F1 treats all three classes alike, but an
     early-warning system lives or dies on catching students who leave, so
     recall on Dropout is reported separately at several alert thresholds.

Usage:
    python src/evaluate.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix,
    f1_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import preprocess as P  # noqa: E402
import train as T  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
SET_LABELS = {
    "admission": "At admission\n(24 features)",
    "after_sem1": "After semester 1\n(30 features)",
    "all": "After semester 2\n(36 features)",
}

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def load_cv_results() -> dict:
    path = RESULTS_DIR / "cv_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python src/train.py` first.")
    return json.loads(path.read_text())


def fit_selected_models(cv_results, X_train, y_train):
    """Refit each feature set's cross-validation winner on the full train split.

    The estimator is cloned per feature set. Pipeline does not copy the steps
    handed to it, so reusing one estimator object across the three sets would
    leave all three pipelines pointing at the same fitted model.
    """
    estimators = T.build_estimators()
    fitted = {}
    for set_name, features in P.FEATURE_SETS.items():
        best_name = cv_results["feature_sets"][set_name]["best_model"]
        pipeline = P.make_pipeline(features, clone(estimators[best_name]))
        pipeline.fit(X_train[features], y_train)
        fitted[set_name] = {"name": best_name, "pipeline": pipeline}
        print(f"  fitted {set_name}: {best_name}")
    return fitted


def plot_information_gain(test_scores, out_path):
    """The headline chart: what each semester of data actually buys."""
    names = list(P.FEATURE_SETS)
    scores = [test_scores[n]["f1_macro"] for n in names]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(
        range(len(names)),
        scores,
        color=["#b0413e", "#2b7a78", "#3b5f8a"],
        width=0.6,
    )
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.012,
            f"{score:.3f}",
            ha="center",
            fontweight="bold",
        )
        if i > 0:
            delta = score - scores[i - 1]
            ax.annotate(
                f"+{delta:.3f}",
                xy=(i - 0.5, max(scores[i - 1], score) + 0.055),
                ha="center",
                fontsize=8,
                color="#444",
            )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SET_LABELS[n] for n in names])
    ax.set_ylabel("Macro-F1 (held-out test set)")
    ax.set_ylim(0, max(scores) + 0.15)
    ax.set_title(
        "Most of the predictive signal arrives after semester 1",
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrices(fitted, X_test, y_test, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (set_name, features) in zip(axes, P.FEATURE_SETS.items()):
        y_pred = fitted[set_name]["pipeline"].predict(X_test[features])
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASS_ORDER)):
            for j in range(len(CLASS_ORDER)):
                ax.text(
                    j,
                    i,
                    f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )
        ax.set_xticks(range(3), CLASS_ORDER, rotation=30, ha="right")
        ax.set_yticks(range(3), CLASS_ORDER)
        ax.set_title(SET_LABELS[set_name].replace("\n", " "), fontsize=9)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    fig.colorbar(im, ax=axes, fraction=0.02, label="Row-normalised")
    fig.suptitle("Confusion matrices by information set", fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def plot_permutation_importance(fitted, X_test, y_test, out_path, top_n=15):
    """Permutation importance on the deployable (after_sem1) model.

    Permutation importance is used rather than the random forest's built-in
    impurity importance, which is biased toward high-cardinality features —
    and this dataset has several 30-plus-category columns.
    """
    features = P.FEATURE_SETS["after_sem1"]
    result = permutation_importance(
        fitted["after_sem1"]["pipeline"],
        X_test[features],
        y_test,
        n_repeats=10,
        random_state=P.RANDOM_STATE,
        scoring="f1_macro",
        n_jobs=-1,
    )

    order = np.argsort(result.importances_mean)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        range(len(order)),
        result.importances_mean[order],
        xerr=result.importances_std[order],
        color="#2b7a78",
    )
    ax.set_yticks(range(len(order)), [features[i] for i in order], fontsize=8)
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.set_title(
        "What the deployable model actually uses\n(after semester 1)",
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
        for i in np.argsort(result.importances_mean)[::-1][:top_n]
    }


def dropout_recall_sweep(fitted, X_test, y_test):
    """Precision/recall for flagging Dropout at a range of alert thresholds.

    A university choosing how many students to contact is really choosing a
    threshold, so this is the table that makes the model operational.
    """
    features = P.FEATURE_SETS["after_sem1"]
    pipeline = fitted["after_sem1"]["pipeline"]
    classes = list(pipeline.classes_)
    dropout_idx = classes.index("Dropout")

    probs = pipeline.predict_proba(X_test[features])[:, dropout_idx]
    actual = (y_test == "Dropout").to_numpy()

    sweep = []
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        flagged = probs >= threshold
        n_flagged = int(flagged.sum())
        true_positives = int((flagged & actual).sum())
        sweep.append(
            {
                "threshold": threshold,
                "students_flagged": n_flagged,
                "share_of_cohort_flagged": round(n_flagged / len(actual), 4),
                "dropouts_caught": true_positives,
                "recall": round(true_positives / actual.sum(), 4),
                "precision": round(true_positives / n_flagged, 4) if n_flagged else None,
            }
        )
    return sweep


def leakage_probe(X_train, y_train, X_test, y_test, cv_results):
    """Refit the admission model without the two ambiguously-timed features."""
    suspect = ["Debtor", "Tuition fees up to date"]
    reduced = [f for f in P.FEATURE_SETS["admission"] if f not in suspect]

    best_name = cv_results["feature_sets"]["admission"]["best_model"]
    estimator = clone(T.build_estimators()[best_name])
    pipeline = P.make_pipeline(reduced, estimator)
    pipeline.fit(X_train[reduced], y_train)

    score = f1_score(y_test, pipeline.predict(X_test[reduced]), average="macro")
    return {
        "removed_features": suspect,
        "n_features": len(reduced),
        "f1_macro_without": float(score),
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
    for set_name, features in P.FEATURE_SETS.items():
        y_pred = fitted[set_name]["pipeline"].predict(X_test[features])
        report = classification_report(
            y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        )
        test_scores[set_name] = {
            "model": fitted[set_name]["name"],
            "n_features": len(features),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            "accuracy": float(report["accuracy"]),
            "per_class": {
                cls: {
                    "precision": round(report[cls]["precision"], 4),
                    "recall": round(report[cls]["recall"], 4),
                    "f1": round(report[cls]["f1-score"], 4),
                    "support": int(report[cls]["support"]),
                }
                for cls in CLASS_ORDER
            },
        }
        s = test_scores[set_name]
        print(
            f"  {set_name:12s} macro-F1 {s['f1_macro']:.4f}  "
            f"accuracy {s['accuracy']:.4f}  "
            f"dropout-recall {s['per_class']['Dropout']['recall']:.4f}"
        )

    print("\nLeakage probe (admission model without Debtor / Tuition fees):")
    probe = leakage_probe(X_train, y_train, X_test, y_test, cv_results)
    baseline = test_scores["admission"]["f1_macro"]
    print(
        f"  {baseline:.4f} -> {probe['f1_macro_without']:.4f} "
        f"(delta {probe['f1_macro_without'] - baseline:+.4f})"
    )

    print("\nDropout alert threshold sweep (after_sem1 model):")
    sweep = dropout_recall_sweep(fitted, X_test, y_test)
    for row in sweep:
        print(
            f"  p>={row['threshold']:.1f}  flagged {row['students_flagged']:3d} "
            f"({row['share_of_cohort_flagged']:.1%})  "
            f"recall {row['recall']:.3f}  precision {row['precision']}"
        )

    print("\nBuilding figures...")
    plot_information_gain(test_scores, FIGURES_DIR / "information_gain.png")
    plot_confusion_matrices(fitted, X_test, y_test, FIGURES_DIR / "confusion_matrices.png")
    importance = plot_permutation_importance(
        fitted, X_test, y_test, FIGURES_DIR / "permutation_importance.png"
    )
    for name in ["information_gain", "confusion_matrices", "permutation_importance"]:
        print(f"  figures/{name}.png")

    output = {
        "note": "Test set scored once. Model choice came from CV on the training split only.",
        "random_state": P.RANDOM_STATE,
        "n_test": len(X_test),
        "test_scores": test_scores,
        "information_gain": {
            "sem1_over_admission": round(
                test_scores["after_sem1"]["f1_macro"] - test_scores["admission"]["f1_macro"], 4
            ),
            "sem2_over_sem1": round(
                test_scores["all"]["f1_macro"] - test_scores["after_sem1"]["f1_macro"], 4
            ),
        },
        "leakage_probe": probe,
        "dropout_threshold_sweep": sweep,
        "permutation_importance_after_sem1": importance,
    }
    path = RESULTS_DIR / "test_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
