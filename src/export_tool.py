"""Export the two-question triage as a lookup table.

The report recommends a protocol that "fits on an index card". This script
produces that card: the two-question model has only 5 x 13 = 65 possible
inputs, so instead of shipping a model, we ship its complete output.

That choice is deliberate. A lookup table cannot drift from the model it came
from, needs no runtime, and can be printed and used when the power is out --
which is the deployment context the whole project is arguing for.

For each cell it records:
  - the model's predicted probability
  - the *observed* prevalence among real respondents in that cell, so the
    tool can be checked against reality rather than taken on faith
  - a priority tier, set so that tier 1 is roughly the highest-risk 20% of a
    representative population

Usage:
    python src/export_tool.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import parsimony
import preprocess as P

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

QUESTIONS = ["GenHlth", "Age"]

# Share of a representative population falling into each priority tier.
# Tier 1 is the group a site with 20% testing capacity would test.
TIER_CUTOFFS = [0.20, 0.40, 0.70]
TIER_NAMES = ["Priority 1", "Priority 2", "Priority 3", "Priority 4"]





def crowd_profiles(X_test):
    """Stand-ins for the kinds of crowd a screening event actually draws.

    The planner in the tool must not invent its numbers. Each profile is a real
    subgroup of the held-out test set, so the yield curve shown to a programme
    manager is measured on people the model never trained on.
    """
    return {
        "general": ("A general community crowd", np.ones(len(X_test), dtype=bool)),
        "older": ("Mostly aged 50 and over", (X_test["Age"] >= 7).to_numpy()),
        "lowincome": (
            "A low-income neighbourhood",
            (X_test["Income"] <= 4).to_numpy(),
        ),
        "uninsured": (
            "An uninsured or underserved crowd",
            (
                (X_test["AnyHealthcare"] == 0) | (X_test["NoDocbcCost"] == 1)
            ).to_numpy(),
        ),
    }


def yield_curves(pipeline, X_test, y_test):
    """Share of cases found against share of the queue tested, per crowd type.

    Sampled on a coarse grid: the planner interpolates, and a hundred points
    per profile would triple the size of the page for no visible benefit.
    """
    probs = pipeline.predict_proba(X_test[QUESTIONS])[:, 1]
    actual = y_test.to_numpy()
    grid = [round(0.02 * i, 2) for i in range(1, 51)]

    curves = {}
    for key, (label, mask) in crowd_profiles(X_test).items():
        sub_probs, sub_actual = probs[mask], actual[mask]
        total = int(sub_actual.sum())
        if total < 50:
            continue

        ranked = sub_actual[np.argsort(sub_probs)[::-1]]
        cumulative = np.cumsum(ranked)
        curves[key] = {
            "label": label,
            "n": int(mask.sum()),
            "prevalence": round(float(sub_actual.mean()), 4),
            "capacities": grid,
            "share_found": [
                round(
                    float(
                        cumulative[max(0, round(g * len(sub_actual)) - 1)] / total
                    ),
                    4,
                )
                for g in grid
            ],
        }
    return curves


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)

    print(f"Fitting the two-question model on {len(X_train):,} training rows")
    pipeline = P.make_pipeline(QUESTIONS, parsimony.production_estimator())
    pipeline.fit(X_train[QUESTIONS], y_train)

    # Every possible answer combination.
    grid = pd.DataFrame(
        [
            {"GenHlth": g, "Age": a}
            for g in sorted(P.GENHLTH_LABELS)
            for a in sorted(P.AGE_BANDS)
        ]
    )
    grid["raw_score"] = pipeline.predict_proba(grid[QUESTIONS])[:, 1]
    grid["score"] = grid["raw_score"]
    grid["floored"] = False

    # Survivorship correction, promised in the report and applied here.
    #
    # Observed prevalence falls after age 74 -- from 21.9% in the 70-74 band to
    # 18.5% at 80+. The most likely cause is not that risk declines but that
    # people with long-standing diabetes are less likely to reach 80 and answer
    # a telephone survey. A model trained on survey respondents learns "80+ is
    # lower risk", which is true of respondents and false of people.
    #
    # Deploying that would send the oldest attendees to the back of the queue on
    # the strength of an artefact. Instead the oldest band inherits the score of
    # the band below it whenever the raw estimate would otherwise drop.
    oldest, previous = max(P.AGE_BANDS), max(P.AGE_BANDS) - 1
    for gen_health in P.GENHLTH_LABELS:
        old_mask = (grid["Age"] == oldest) & (grid["GenHlth"] == gen_health)
        prev_mask = (grid["Age"] == previous) & (grid["GenHlth"] == gen_health)
        if not old_mask.any() or not prev_mask.any():
            continue

        prev_score = float(grid.loc[prev_mask, "score"].iloc[0])
        if float(grid.loc[old_mask, "raw_score"].iloc[0]) < prev_score:
            grid.loc[old_mask, "score"] = prev_score
            grid.loc[old_mask, "floored"] = True

    n_floored = int(grid["floored"].sum())
    print(f"Survivorship floor applied to {n_floored} of the oldest-band cells")

    # Observed prevalence and population weight per cell, from the *training*
    # rows only. The tool shows this next to the model's estimate as a reality
    # check, so computing it over the full dataset would quietly make that
    # check partly in-sample.
    train_rows = X_train.copy()
    train_rows[P.TARGET] = y_train
    observed = (
        train_rows.groupby(QUESTIONS)[P.TARGET]
        .agg(["mean", "size"])
        .rename(columns={"mean": "observed_rate", "size": "respondents"})
    )
    grid = grid.merge(observed, left_on=QUESTIONS, right_index=True, how="left")
    grid["respondents"] = grid["respondents"].fillna(0).astype(int)
    grid["observed_rate"] = grid["observed_rate"].astype(float)

    # Assign tiers by population share: walk cells from highest score down,
    # accumulating people, and cut at the configured shares.
    grid = grid.sort_values("score", ascending=False).reset_index(drop=True)
    cumulative_share = grid["respondents"].cumsum() / grid["respondents"].sum()
    tier_index = np.searchsorted(TIER_CUTOFFS, cumulative_share.to_numpy(), side="left")
    grid["tier"] = [TIER_NAMES[min(i, len(TIER_NAMES) - 1)] for i in tier_index]

    print("\nPriority tiers (by share of a representative population):")
    for tier in TIER_NAMES:
        rows = grid[grid["tier"] == tier]
        if rows.empty:
            continue
        share = rows["respondents"].sum() / grid["respondents"].sum()
        weighted_rate = np.average(rows["observed_rate"], weights=rows["respondents"])
        print(
            f"  {tier}: {len(rows):2d} cells, {share:5.1%} of people, "
            f"observed diabetes rate {weighted_rate:.1%}"
        )

    curves = yield_curves(pipeline, X_test, y_test)
    print(f"\nYield curves measured for {len(curves)} crowd profiles:")
    for curve in curves.values():
        at20 = curve["share_found"][curve["capacities"].index(0.20)]
        print(
            f"  {curve['label']:36s} n={curve['n']:6,d} "
            f"prev {curve['prevalence']:5.1%}  finds {at20:5.1%} at 20% capacity"
        )

    table = [
        {
            "genHlth": int(row.GenHlth),
            "genHlthLabel": P.GENHLTH_LABELS[int(row.GenHlth)],
            "age": int(row.Age),
            "ageLabel": P.AGE_BANDS[int(row.Age)],
            "score": round(float(row.score), 4),
            "rawScore": round(float(row.raw_score), 4),
            "floored": bool(row.floored),
            "observedRate": round(float(row.observed_rate), 4),
            "respondents": int(row.respondents),
            "tier": row.tier,
        }
        for row in grid.itertuples()
    ]

    output = {
        "generated_by": "src/export_tool.py",
        "model": "HistGradientBoostingClassifier on GenHlth + Age",
        "trained_on": f"{len(X_train)} BRFSS 2015 respondents (80% training split)",
        "observed_rates_from": (
            "training split only, so the reality check shown beside each "
            "estimate is not partly in-sample"
        ),
        "survivorship_floor": (
            "The oldest age band inherits the score of the band below whenever "
            "the raw estimate is lower. Falling prevalence after 74 reflects "
            "survey survivorship, not falling risk."
        ),
        "n_cells_floored": n_floored,
        "questions": [parsimony.QUESTION_TEXT[q] for q in QUESTIONS],
        "population_prevalence": round(float(df[P.TARGET].mean()), 4),
        "tier_cutoffs": TIER_CUTOFFS,
        "genHlthLabels": P.GENHLTH_LABELS,
        "ageLabels": P.AGE_BANDS,
        "table": table,
        "yield_curves": curves,
        "yield_curves_note": (
            "Measured with this same two-question model on held-out test rows, "
            "split into crowd profiles. Not simulated."
        ),
    }

    path = RESULTS_DIR / "lookup_table.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {path} ({len(table)} cells)")


if __name__ == "__main__":
    main()
