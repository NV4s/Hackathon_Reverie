"""Train every (feature set x model) combination and record the results.

Three feature sets (admission, after_sem1, all) x three estimators
(logistic regression, random forest, gradient boosting) = nine fits.

Cross-validated macro-F1 on the training split drives model selection; the
held-out test split is scored once, in evaluate.py, and never used to choose
anything.

Usage:
    python src/train.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import preprocess as P  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CV_FOLDS = 5


def build_estimators() -> dict:
    """Three models spanning the bias/variance range.

    Every one gets balanced class weights. The target is skewed (50% Graduate,
    32% Dropout, 18% Enrolled) and the minority classes are the ones we care
    about, so leaving weights at default would buy accuracy by ignoring them.
    Class weighting is preferred over resampling here because it leaves the
    data untouched and keeps predicted probabilities interpretable, which the
    risk-tiering recommendation depends on.

    GradientBoostingClassifier has no class_weight parameter, so it is fitted
    unweighted and its behaviour on the minority classes is reported as-is
    rather than quietly patched.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=P.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=P.RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=P.RANDOM_STATE,
        ),
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)
    print(f"Train: {len(X_train):,} rows   Test: {len(X_test):,} rows\n")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=P.RANDOM_STATE)
    results = {}

    for set_name, features in P.FEATURE_SETS.items():
        print(f"[{set_name}] {len(features)} features")
        results[set_name] = {"n_features": len(features), "models": {}}

        for model_name, estimator in build_estimators().items():
            pipeline = P.make_pipeline(features, estimator)

            start = time.perf_counter()
            scores = cross_val_score(
                pipeline,
                X_train[features],
                y_train,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
            )
            elapsed = time.perf_counter() - start

            results[set_name]["models"][model_name] = {
                "cv_f1_macro_mean": float(np.mean(scores)),
                "cv_f1_macro_std": float(np.std(scores)),
                "cv_scores": [float(s) for s in scores],
                "fit_seconds": round(elapsed, 2),
            }
            print(
                f"  {model_name:20s} macro-F1 {np.mean(scores):.4f} "
                f"(+/- {np.std(scores):.4f})  [{elapsed:.1f}s]"
            )

        best = max(
            results[set_name]["models"].items(),
            key=lambda kv: kv[1]["cv_f1_macro_mean"],
        )
        results[set_name]["best_model"] = best[0]
        print(f"  -> best: {best[0]}\n")

    output = {
        "random_state": P.RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "test_size": P.TEST_SIZE,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "selection_metric": "f1_macro",
        "feature_sets": results,
    }

    path = RESULTS_DIR / "cv_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
