"""Loading, cleaning, and the deployment-cost feature tiers.

The central design decision of this project lives here. Rather than throwing
every column at a classifier, features are grouped by *what a screening site
needs in order to collect them*:

    conversation  -> questions anyone can answer at a folding table. $0.
    plus_scale    -> the above, plus BMI. Needs a scale and a tape measure.
    plus_clinical -> the above, plus blood pressure and cholesterol history.
                     Needs a BP cuff and prior lab work.

A model that leans on cholesterol lab results can score well and still be
useless to a volunteer running a free screening event in a church basement,
because that volunteer does not have lab results. Defining the tiers
explicitly lets train.py fit the same pipeline at three equipment budgets and
measure what each piece of equipment actually buys.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "Diabetes_binary"
DROP_COLUMNS = ["ID"]  # a row identifier, not a feature

# --- Feature tiers, by what it costs a screening site to collect them -------

# Tier 1: things a person can answer out loud. No equipment, no records.
CONVERSATION_FEATURES = [
    # Demographics
    "Age",
    "Sex",
    "Education",
    "Income",
    # Self-reported health status
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    # Self-reported medical history
    "Stroke",
    "HeartDiseaseorAttack",
    # Lifestyle
    "Smoker",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    # Access to care
    "AnyHealthcare",
    "NoDocbcCost",
]

# Tier 2: one bathroom scale and a tape measure, roughly $30 of equipment.
SCALE_FEATURES = ["BMI"]

# Tier 3: a blood pressure cuff, plus the person knowing their cholesterol
# history -- which in practice means they already have a regular doctor.
CLINICAL_FEATURES = ["HighBP", "HighChol", "CholCheck"]

# Each tier adds to the one before it. Declaring the increments and deriving
# the cumulative sets means the nesting the report depends on cannot be broken
# by editing one list and forgetting another.
_TIER_INCREMENTS = [
    ("conversation", CONVERSATION_FEATURES),
    ("plus_scale", SCALE_FEATURES),
    ("plus_clinical", CLINICAL_FEATURES),
]


def _build_feature_sets() -> dict[str, list[str]]:
    """Accumulate the tiers, giving each one its own list.

    Assigning CONVERSATION_FEATURES directly would make FEATURE_SETS["conversation"]
    an alias of the module global while the other tiers were copies, so mutating
    the global would desync the tiers from each other asymmetrically.
    """
    feature_sets: dict[str, list[str]] = {}
    cumulative: list[str] = []
    for name, increment in _TIER_INCREMENTS:
        cumulative = [*cumulative, *increment]
        feature_sets[name] = cumulative
    return feature_sets


# The three equipment budgets the report compares.
FEATURE_SETS = _build_feature_sets()

# Ordinal codes where the ordering is real and monotonic: higher Age band is
# older, higher Income band is richer, higher GenHlth is worse self-rated
# health. These are left as numbers so models can use the ordering.
ORDINAL_FEATURES = ["Age", "Education", "Income", "GenHlth"]

# Counts of days in the last 30, and BMI. Continuous.
CONTINUOUS_FEATURES = ["MentHlth", "PhysHlth", "BMI"]

# Everything else in this dataset is already 0/1.
BINARY_FEATURES = [
    "Sex",
    "DiffWalk",
    "Stroke",
    "HeartDiseaseorAttack",
    "Smoker",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "HighBP",
    "HighChol",
    "CholCheck",
]

# Human-readable labels for the ordinal codes, taken from the BRFSS codebook.
# Used by the EDA notebook and the screening tool so that output reads as
# "age 45-49" rather than "age band 6".
AGE_BANDS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
    7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74",
    12: "75-79", 13: "80+",
}

GENHLTH_LABELS = {
    1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor",
}

INCOME_BANDS = {
    1: "<$10k", 2: "$10-15k", 3: "$15-20k", 4: "$20-25k",
    5: "$25-35k", 6: "$35-50k", 7: "$50-75k", 8: "$75k+",
}

EDUCATION_LABELS = {
    1: "No school", 2: "Elementary", 3: "Some high school",
    4: "High school graduate", 5: "Some college", 6: "College graduate",
}


def _typed_features() -> set[str]:
    return set(ORDINAL_FEATURES) | set(CONTINUOUS_FEATURES) | set(BINARY_FEATURES)


def _validate_feature_typing() -> None:
    """Check at import that the type lists are a disjoint cover of every tier.

    A feature in none of the lists is silently discarded by the transformer's
    remainder="drop"; a feature in two is scaled *and* passed through, entering
    the matrix twice. Both produce a model that quietly disagrees with the tier
    it claims to be, which would invalidate the equipment comparison without
    raising anything. Failing at import is the only way this stays visible.
    """
    counts: dict[str, int] = {}
    for group in (ORDINAL_FEATURES, CONTINUOUS_FEATURES, BINARY_FEATURES):
        for feature in group:
            counts[feature] = counts.get(feature, 0) + 1

    duplicated = sorted(f for f, n in counts.items() if n > 1)
    if duplicated:
        raise ValueError(f"features assigned more than one type: {duplicated}")

    orphans = sorted(set(FEATURE_SETS["plus_clinical"]) - _typed_features())
    if orphans:
        raise ValueError(f"features not assigned a type: {orphans}")


_validate_feature_typing()


def load_raw() -> pd.DataFrame:
    """Read the CSV and drop the row identifier."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/fetch_data.py` first."
        )

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Close the loop between the CSV header and the feature-name literals above.
    # The header has already needed normalising once (BOM, stray whitespace),
    # so a silent rename upstream is a live risk.
    required = {*FEATURE_SETS["plus_clinical"], TARGET}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"{DATA_PATH.name} is missing expected columns: {missing}. "
            "The dataset schema may have changed upstream."
        )
    return df


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """Scale the continuous and ordinal columns, pass the binaries through.

    Scaling matters for logistic regression and is harmless for the tree
    ensembles, so one shared pipeline serves every model. Nothing here needs
    one-hot encoding: every categorical in this dataset is either binary or a
    genuinely ordered scale.

    Raises on any feature with no assigned type. The columns are selected by
    filtering, and the transformer drops its remainder, so an unrecognised name
    would otherwise vanish twice over: the model would train on fewer features
    than the tier claims, and the equipment comparison would report a
    plausible-looking number for the wrong thing.
    """
    unknown = [f for f in features if f not in _typed_features()]
    if unknown:
        raise ValueError(
            f"features not assigned a type: {unknown}. "
            "Add them to ORDINAL_FEATURES, CONTINUOUS_FEATURES, or "
            "BINARY_FEATURES, or they will be silently dropped."
        )

    numeric = [f for f in features if f in ORDINAL_FEATURES + CONTINUOUS_FEATURES]
    binary = [f for f in features if f in BINARY_FEATURES]

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("binary", "passthrough", binary),
        ],
        remainder="drop",
    )


def make_pipeline(features: list[str], estimator) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(features)),
            ("model", estimator),
        ]
    )


def get_split(df: pd.DataFrame):
    """Stratified train/test split, held constant across every experiment.

    Splitting on the full frame and subsetting columns later means all three
    tiers are evaluated on exactly the same people, which is what makes the
    comparison in the report meaningful.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
