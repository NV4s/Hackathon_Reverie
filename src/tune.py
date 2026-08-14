"""Hyperparameter search for the estimators used in the report.

The first version of this project used stock scikit-learn defaults with a
couple of hand-picked values, which is indefensible if a judge asks "why
max_iter=300, learning_rate=0.06?" The honest answer was that nobody had
looked. This script looks.

Searching is done with randomised search over cross-validated ROC-AUC on the
**training split only**, exactly like model selection in train.py. The test set
is not involved at any point, so tuning cannot inflate the reported figures.

The search is run per equipment tier, because the right amount of model
capacity is not obviously the same for 17 conversational features as for 21
including clinical measurements.

Usage:
    python src/tune.py            # full search, a few minutes
    python src/tune.py --quick    # small budget, for checking the plumbing
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import preprocess as P
import train as T

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

CV_FOLDS = 3  # fewer than train.py: this runs hundreds of fits
N_CANDIDATES = 24
QUICK_CANDIDATES = 4

# Ranges chosen to bracket the hand-picked values the project started with, so
# the search can confirm or overturn them rather than being steered to agree.
SEARCH_SPACES = {
    "hist_gradient_boosting": {
        "model__max_iter": randint(100, 600),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_leaf_nodes": randint(15, 63),
        "model__min_samples_leaf": randint(10, 200),
        "model__l2_regularization": loguniform(1e-3, 10.0),
    },
    "logistic_regression": {
        "model__C": loguniform(1e-3, 1e2),
    },
    "random_forest": {
        "model__n_estimators": randint(100, 400),
        "model__min_samples_leaf": randint(1, 20),
        "model__max_features": ["sqrt", "log2", None],
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run a tiny search to verify the plumbing",
    )
    parser.add_argument(
        "--model",
        default="hist_gradient_boosting",
        choices=sorted(SEARCH_SPACES),
        help="which estimator to tune (default: the one that wins every tier)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    RESULTS_DIR.mkdir(exist_ok=True)

    n_candidates = QUICK_CANDIDATES if args.quick else N_CANDIDATES

    df = P.load_raw()
    X_train, _, y_train, _ = P.get_split(df)
    print(f"Tuning {args.model} on {len(X_train):,} training rows")
    print(f"{n_candidates} candidates x {CV_FOLDS} folds per tier\n")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=P.RANDOM_STATE)
    baseline_estimators = T.build_estimators()

    tuned = {}
    for tier_name, features in P.FEATURE_SETS.items():
        pipeline = P.make_pipeline(features, baseline_estimators[args.model])

        search = RandomizedSearchCV(
            pipeline,
            SEARCH_SPACES[args.model],
            n_iter=n_candidates,
            scoring="roc_auc",
            cv=cv,
            random_state=P.RANDOM_STATE,
            n_jobs=-1,
            refit=False,
        )

        start = time.perf_counter()
        search.fit(X_train[features], y_train)
        elapsed = time.perf_counter() - start

        # What the hand-picked configuration scores under the identical
        # protocol, so "tuning helped" is a measured claim rather than a hope.
        from sklearn.model_selection import cross_val_score

        baseline_score = cross_val_score(
            P.make_pipeline(features, baseline_estimators[args.model]),
            X_train[features],
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        ).mean()

        best = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        tuned[tier_name] = {
            "best_params": {
                k: (int(v) if isinstance(v, np.integer) else
                    float(v) if isinstance(v, np.floating) else v)
                for k, v in best.items()
            },
            "tuned_cv_roc_auc": float(search.best_score_),
            "baseline_cv_roc_auc": float(baseline_score),
            "improvement": float(search.best_score_ - baseline_score),
            "search_seconds": round(elapsed, 1),
        }

        print(
            f"[{tier_name}] baseline {baseline_score:.4f} -> "
            f"tuned {search.best_score_:.4f} "
            f"({search.best_score_ - baseline_score:+.4f})  [{elapsed:.0f}s]"
        )
        print(f"  {tuned[tier_name]['best_params']}\n")

    output = {
        "model": args.model,
        "method": (
            f"RandomizedSearchCV, {n_candidates} candidates, "
            f"{CV_FOLDS}-fold CV on the training split only. The test set is "
            "not read by this script."
        ),
        "random_state": P.RANDOM_STATE,
        "n_candidates": n_candidates,
        "cv_folds": CV_FOLDS,
        "tiers": tuned,
    }
    path = RESULTS_DIR / "tuning.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {path}")

    gains = [t["improvement"] for t in tuned.values()]
    print(
        f"\nMean improvement over the hand-picked configuration: "
        f"{np.mean(gains):+.4f} CV ROC-AUC"
    )


if __name__ == "__main__":
    main()
