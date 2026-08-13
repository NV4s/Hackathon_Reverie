"""Train every (equipment tier x model) combination and record the results.

Three tiers (conversation, plus_scale, plus_clinical) x three estimators
(logistic regression, random forest, histogram gradient boosting) = nine fits.

Cross-validated ROC-AUC on the training split drives model selection. ROC-AUC
is the right selection metric here because the deliverable is a *ranking*: a
screening site works down the list until it runs out of test kits, so what
matters is whether higher-risk people sort above lower-risk people, not
whether a particular probability crosses 0.5. The held-out test split is
scored once, in evaluate.py, and never used to choose anything.

Usage:
    python src/train.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import preprocess as P  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CV_FOLDS = 5
SELECTION_METRIC = "roc_auc"


def build_estimators() -> dict:
    """Three models spanning the interpretability/flexibility range.

    Only 13.9% of the sample has diabetes. The linear and random forest models
    get balanced class weights so the minority class is not simply ignored;
    HistGradientBoosting has no class_weight parameter, so it is fitted
    unweighted and its behaviour is reported as-is rather than quietly patched.

    Class weighting is preferred over resampling because it leaves the data
    untouched and, combined with the calibration check in evaluate.py, keeps
    the ranking interpretable -- which the screening tool depends on.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=P.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=P.RANDOM_STATE,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            random_state=P.RANDOM_STATE,
        ),
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)
    print(f"Train: {len(X_train):,} rows   Test: {len(X_test):,} rows")
    print(f"Diabetes prevalence in training data: {y_train.mean():.2%}\n")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=P.RANDOM_STATE)
    results = {}

    for tier_name, features in P.FEATURE_SETS.items():
        print(f"[{tier_name}] {len(features)} features")
        results[tier_name] = {"n_features": len(features), "models": {}}

        for model_name, estimator in build_estimators().items():
            pipeline = P.make_pipeline(features, estimator)

            start = time.perf_counter()
            scores = cross_val_score(
                pipeline,
                X_train[features],
                y_train,
                cv=cv,
                scoring=SELECTION_METRIC,
                n_jobs=-1,
            )
            elapsed = time.perf_counter() - start

            results[tier_name]["models"][model_name] = {
                "cv_roc_auc_mean": float(np.mean(scores)),
                "cv_roc_auc_std": float(np.std(scores)),
                "cv_scores": [float(s) for s in scores],
                "fit_seconds": round(elapsed, 2),
            }
            print(
                f"  {model_name:24s} ROC-AUC {np.mean(scores):.4f} "
                f"(+/- {np.std(scores):.4f})  [{elapsed:.1f}s]"
            )

        best = max(
            results[tier_name]["models"].items(),
            key=lambda kv: kv[1]["cv_roc_auc_mean"],
        )
        results[tier_name]["best_model"] = best[0]
        print(f"  -> best: {best[0]}\n")

    output = {
        "random_state": P.RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "test_size": P.TEST_SIZE,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_prevalence": float(y_train.mean()),
        "selection_metric": SELECTION_METRIC,
        "feature_sets": results,
    }

    path = RESULTS_DIR / "cv_results.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
