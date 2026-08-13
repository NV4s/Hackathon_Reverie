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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

# The three equipment budgets the report compares.
FEATURE_SETS = {
    "conversation": CONVERSATION_FEATURES,
    "plus_scale": CONVERSATION_FEATURES + SCALE_FEATURES,
    "plus_clinical": CONVERSATION_FEATURES + SCALE_FEATURES + CLINICAL_FEATURES,
}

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


def load_raw() -> pd.DataFrame:
    """Read the CSV and drop the row identifier."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/fetch_data.py` first."
        )

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]
    return df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """Scale the continuous and ordinal columns, pass the binaries through.

    Scaling matters for logistic regression and is harmless for the tree
    ensembles, so one shared pipeline serves every model. Nothing here needs
    one-hot encoding: every categorical in this dataset is either binary or a
    genuinely ordered scale.
    """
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
