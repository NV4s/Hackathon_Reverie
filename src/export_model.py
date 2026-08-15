"""Export a full-intake model the browser can run offline.

The 65-cell card covers the two-question queue triage. This covers the other
case: someone who already has numbers -- a BMI, a blood pressure history, a
recent check-up -- and wants those numbers used.

Logistic regression is exported rather than the gradient boosting model that
scores highest. That costs 0.0070 cross-validated AUC (0.8233 against 0.8303),
and buys three things worth more than that margin here:

  1. It is exact in the browser. Forty-odd coefficients and the scaler's means
     reproduce scikit-learn's output to floating-point, so the page cannot
     silently disagree with the analysis in the report. Exporting a 300-tree
     ensemble would mean shipping a megabyte of thresholds and hoping the
     traversal matches.

  2. It decomposes. Each feature's contribution to the log-odds is just
     coefficient x scaled value, so the page can say *why* a score came out
     where it did rather than only what it is. For a tool asking people to act
     on a number, an unexplained number is close to useless.

  3. It is auditable. A reader can check the shipped JSON against the
     coefficients printed here.

Unlike the models in train.py this one is fitted **without** class weighting.
Balanced weights improve nothing about the ranking but shift every predicted
probability up toward a 50% base rate, which is right for a ranking and wrong
for a number displayed to a person as their risk. The exported model is
calibrated to the population it was measured on; the Brier score below records
how well.

Usage:
    python src/export_model.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import parsimony
import preprocess as P

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

TIER = "plus_clinical"

# What the page needs to render an input for each feature, and to recognise the
# column when it arrives in an uploaded CSV. Aliases are lowercased on both
# sides before matching.
FIELD_SPEC: dict[str, dict] = {
    "Age": {
        "kind": "band",
        "label": "Age",
        "options": P.AGE_BANDS,
        "aliases": ["age", "age_band", "ageband", "age_years", "years"],
        "years": True,
    },
    "GenHlth": {
        "kind": "band",
        "label": "General health",
        "options": P.GENHLTH_LABELS,
        "aliases": ["genhlth", "general_health", "health", "gen_hlth"],
    },
    "Income": {
        "kind": "band",
        "label": "Household income",
        "options": P.INCOME_BANDS,
        "aliases": ["income", "income_band", "household_income"],
    },
    "Education": {
        "kind": "band",
        "label": "Education",
        "options": P.EDUCATION_LABELS,
        "aliases": ["education", "edu", "education_level"],
    },
    "BMI": {
        "kind": "number",
        "label": "BMI",
        "min": 12,
        "max": 70,
        "step": 0.1,
        "unit": "kg/m²",
        "aliases": ["bmi", "body_mass_index"],
    },
    "MentHlth": {
        "kind": "number",
        "label": "Poor mental-health days (last 30)",
        "min": 0, "max": 30, "step": 1, "unit": "days",
        "aliases": ["menthlth", "mental_health_days", "ment_hlth"],
    },
    "PhysHlth": {
        "kind": "number",
        "label": "Poor physical-health days (last 30)",
        "min": 0, "max": 30, "step": 1, "unit": "days",
        "aliases": ["physhlth", "physical_health_days", "phys_hlth"],
    },
    "Sex": {
        "kind": "binary", "label": "Male", "yes": "Male", "no": "Female",
        "aliases": ["sex", "gender", "male"],
    },
    "HighBP": {
        "kind": "binary", "label": "Told you have high blood pressure",
        "aliases": ["highbp", "high_bp", "hypertension", "high_blood_pressure"],
    },
    "HighChol": {
        "kind": "binary", "label": "Told you have high cholesterol",
        "aliases": ["highchol", "high_chol", "high_cholesterol", "cholesterol"],
    },
    "CholCheck": {
        "kind": "binary", "label": "Cholesterol checked in last 5 years",
        "aliases": ["cholcheck", "chol_check"],
    },
    "DiffWalk": {
        "kind": "binary", "label": "Serious difficulty walking or climbing stairs",
        "aliases": ["diffwalk", "diff_walk", "difficulty_walking"],
    },
    "Stroke": {
        "kind": "binary", "label": "Ever told you had a stroke",
        "aliases": ["stroke"],
    },
    "HeartDiseaseorAttack": {
        "kind": "binary", "label": "Coronary heart disease or heart attack",
        "aliases": ["heartdiseaseorattack", "heart_disease", "chd", "heart"],
    },
    "Smoker": {
        "kind": "binary", "label": "Smoked 100+ cigarettes in your life",
        "aliases": ["smoker", "smoking", "smoke"],
    },
    "PhysActivity": {
        "kind": "binary", "label": "Physical activity in the last 30 days",
        "aliases": ["physactivity", "phys_activity", "exercise", "active"],
    },
    "Fruits": {
        "kind": "binary", "label": "Eats fruit daily",
        "aliases": ["fruits", "fruit"],
    },
    "Veggies": {
        "kind": "binary", "label": "Eats vegetables daily",
        "aliases": ["veggies", "vegetables", "veg"],
    },
    "HvyAlcoholConsump": {
        "kind": "binary", "label": "Heavy drinker",
        "aliases": ["hvyalcoholconsump", "heavy_alcohol", "alcohol"],
    },
    "AnyHealthcare": {
        "kind": "binary", "label": "Has health-care coverage",
        "aliases": ["anyhealthcare", "any_healthcare", "insurance", "insured"],
    },
    "NoDocbcCost": {
        "kind": "binary", "label": "Skipped a doctor visit over cost",
        "aliases": ["nodocbccost", "no_doc_bc_cost", "cost_barrier"],
    },
}


def _validate_field_spec(features: list[str]) -> None:
    """Every modelled feature needs a field, and no alias may be ambiguous.

    A feature with no spec would be scored by the browser but never collected,
    so it would silently take its default -- producing a confident number from
    an input the user was never shown. A duplicated alias would route an
    uploaded column to whichever feature happened to be checked first.
    """
    missing = sorted(set(features) - set(FIELD_SPEC))
    if missing:
        raise ValueError(f"features with no input field defined: {missing}")

    extra = sorted(set(FIELD_SPEC) - set(features))
    if extra:
        raise ValueError(f"input fields defined for unmodelled features: {extra}")

    seen: dict[str, str] = {}
    for feature, spec in FIELD_SPEC.items():
        for alias in [*spec["aliases"], feature.lower()]:
            key = alias.lower()
            if key in seen and seen[key] != feature:
                raise ValueError(
                    f"CSV alias {alias!r} claimed by both {seen[key]} and {feature}"
                )
            seen[key] = feature


def build_export(pipeline, features: list[str], X_train) -> dict:
    """Flatten the fitted pipeline into plain numbers the browser can apply.

    The ColumnTransformer emits the scaled numeric block first and the binary
    passthrough block second, so the coefficient vector is walked in that order
    rather than in the order of `features`. Getting this wrong would attach
    every coefficient to the wrong question, and the result would still look
    entirely plausible.
    """
    transformer = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    numeric = [f for f in features if f in P.ORDINAL_FEATURES + P.CONTINUOUS_FEATURES]
    binary = [f for f in features if f in P.BINARY_FEATURES]

    scaler = transformer.named_transformers_["numeric"]
    coefficients = model.coef_[0]

    if len(coefficients) != len(numeric) + len(binary):
        raise ValueError(
            f"coefficient count {len(coefficients)} does not match "
            f"{len(numeric)} numeric + {len(binary)} binary features"
        )

    fields = []
    for index, feature in enumerate([*numeric, *binary]):
        spec = dict(FIELD_SPEC[feature])
        is_numeric = index < len(numeric)
        options = spec.pop("options", None)

        fields.append({
            "name": feature,
            "coefficient": float(coefficients[index]),
            # Binary features are passed through unscaled, so a mean of 0 and a
            # scale of 1 lets the browser use one code path for every feature.
            "mean": float(scaler.mean_[index]) if is_numeric else 0.0,
            "scale": float(scaler.scale_[index]) if is_numeric else 1.0,
            # What an average respondent answers. This is what the page
            # substitutes for a question nobody answered, and it is NOT the
            # same as "mean" above: for a binary feature the scaler's mean is
            # 0 (it is passed through unscaled), so falling back to "mean"
            # would quietly record "no" for every unanswered yes/no question --
            # including the strongest one -- and return a confidently low risk.
            "populationMean": float(X_train[feature].mean()),
            "question": parsimony.QUESTION_TEXT.get(feature),
            "options": (
                [
                    {"value": int(v), "label": label}
                    for v, label in sorted(options.items())
                ]
                if options
                else None
            ),
            **spec,
        })

    return {"intercept": float(model.intercept_[0]), "fields": fields}


def verify_round_trip(export: dict, pipeline, X_test, features: list[str]) -> float:
    """Reproduce the browser's arithmetic in numpy and diff it against sklearn.

    This is the check that makes shipping coefficients safe. If the exported
    numbers are reassembled wrongly -- transposed, misordered, unscaled -- the
    page would still produce confident-looking risk scores. Comparing against
    the fitted pipeline on real rows is the only way to know they agree.
    """
    sample = X_test[features].head(2000)

    logits = np.full(len(sample), export["intercept"])
    for field in export["fields"]:
        values = sample[field["name"]].to_numpy(dtype=float)
        logits += field["coefficient"] * (values - field["mean"]) / field["scale"]
    ours = 1.0 / (1.0 + np.exp(-logits))

    theirs = pipeline.predict_proba(sample)[:, 1]
    return float(np.abs(ours - theirs).max())


def baseline_risk(export: dict) -> float:
    """Risk for someone who answered nothing, i.e. every field at its average.

    This deliberately does *not* equal the population prevalence, and expecting
    it to would be a mistake. The model is non-linear: the risk of the average
    person is sigmoid(mean of the inputs), while the prevalence is the mean of
    sigmoid over everyone. Because the risk distribution has a long upper tail,
    the second is the larger of the two -- here 13.9% against 8.2%. Both are
    correct answers to different questions.

    What it is good for is catching a broken fallback. If unanswered fields
    silently encoded "no" rather than "average", this would collapse toward
    zero; if they encoded the worst answer it would run toward one.
    """
    logit = export["intercept"]
    for field in export["fields"]:
        logit += (
            field["coefficient"]
            * (field["populationMean"] - field["mean"])
            / field["scale"]
        )
    return float(1.0 / (1.0 + np.exp(-logit)))


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    features = P.FEATURE_SETS[TIER]
    _validate_field_spec(features)

    df = P.load_raw()
    X_train, X_test, y_train, y_test = P.get_split(df)

    # Unweighted, so the probabilities mean what they appear to mean.
    pipeline = P.make_pipeline(
        features,
        LogisticRegression(max_iter=1000, random_state=P.RANDOM_STATE),
    )
    print(f"Fitting logistic regression on {len(features)} features, "
          f"{len(X_train):,} rows")
    pipeline.fit(X_train[features], y_train)

    probs = pipeline.predict_proba(X_test[features])[:, 1]
    auc = float(roc_auc_score(y_test, probs))
    brier = float(brier_score_loss(y_test, probs))
    print(f"  held-out ROC-AUC {auc:.4f}   Brier {brier:.4f}")

    export = build_export(pipeline, features, X_train)

    prevalence = float(y_train.mean())
    baseline = baseline_risk(export)
    print(f"  someone who answers nothing scores {baseline:.4f} "
          f"(population rate {prevalence:.4f})")

    # A wide band, because the gap between these two is real (see
    # baseline_risk). It is here to catch a fallback that has stopped meaning
    # "average", which would push this to an extreme rather than near it.
    if not 0.03 < baseline < prevalence * 1.5:
        raise ValueError(
            f"an all-defaults intake scores {baseline:.4f}, outside the "
            f"plausible range for an average respondent (population rate "
            f"{prevalence:.4f}). The fallback for an unanswered question is "
            f"probably no longer the population mean."
        )

    drift = verify_round_trip(export, pipeline, X_test, features)
    print(f"  browser arithmetic reproduces sklearn to {drift:.2e}")
    if drift > 1e-9:
        raise ValueError(
            f"exported coefficients do not reproduce the fitted pipeline "
            f"(max probability difference {drift:.2e}). The page would "
            f"disagree with the report."
        )

    print("\n  strongest coefficients (per standard deviation of the feature):")
    ranked = sorted(export["fields"], key=lambda f: -abs(f["coefficient"]))
    for field in ranked[:8]:
        print(f"    {field['label']:44s} {field['coefficient']:+.3f}")

    output = {
        "generated_by": "src/export_model.py",
        "model": "LogisticRegression, unweighted, on the plus_clinical tier",
        "why_not_the_best_model": (
            "Gradient boosting scores 0.8303 cross-validated against this "
            "model's 0.8233. Logistic regression is exported anyway because it "
            "reproduces exactly in the browser and decomposes into per-answer "
            "contributions, so the page can explain a score instead of only "
            "asserting one."
        ),
        "trained_on": f"{len(X_train):,} BRFSS 2015 respondents (80% training split)",
        "test_roc_auc": round(auc, 4),
        "test_brier": round(brier, 4),
        "population_prevalence": round(prevalence, 4),
        "baseline_risk": round(baseline, 4),
        "baseline_note": (
            "Risk for someone at the population average on every question. It "
            "is below the population prevalence because the model is "
            "non-linear and the risk distribution has a long upper tail, not "
            "because the defaults are biased downward."
        ),
        "max_round_trip_error": drift,
        "scoring": (
            "logit = intercept + sum over fields of "
            "coefficient * (value - mean) / scale;  risk = 1 / (1 + exp(-logit)). "
            "Each term is that field's contribution, which is what the page "
            "shows as the breakdown."
        ),
        "not_a_diagnosis": (
            "A probability estimated from survey answers, not a blood test. It "
            "is a reason to get tested, never a substitute for testing."
        ),
        **export,
    }

    path = RESULTS_DIR / "model_weights.json"
    path.write_text(json.dumps(output, indent=2))
    size = path.stat().st_size
    print(f"\nWrote {path} ({len(export['fields'])} fields, {size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
