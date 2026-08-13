"""Loading, cleaning, and feature-group definitions.

The central design decision of this project lives here. Rather than throwing
every column at a classifier, features are grouped by *when a university
actually knows them*:

    admission    -> known before the student sits a single exam
    sem1         -> known once first-semester results post
    sem2         -> known once second-semester results post

A model that leans on second-semester results can score well and still be
useless, because by the time those results exist the student is already
disengaging. Defining the groups explicitly lets train.py fit the same
pipeline on three different information sets and compare them honestly.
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
TARGET = "Target"

# --- Feature groups, by the point in time the institution learns them -------

# Demographics, background, and application details. All fixed at enrollment.
ADMISSION_FEATURES = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    # Macroeconomic context for the enrollment cohort.
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

SEM1_FEATURES = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]

SEM2_FEATURES = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]

# The three information sets the report compares.
FEATURE_SETS = {
    "admission": ADMISSION_FEATURES,
    "after_sem1": ADMISSION_FEATURES + SEM1_FEATURES,
    "all": ADMISSION_FEATURES + SEM1_FEATURES + SEM2_FEATURES,
}

# Integer-coded nominal categories. These are lookup codes, not magnitudes:
# course 17 is not "more" than course 9, so they must be one-hot encoded
# rather than fed to a model as numbers.
NOMINAL_FEATURES = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

# Already 0/1. Passed through untouched.
BINARY_FEATURES = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]


def load_raw() -> pd.DataFrame:
    """Read the CSV and normalise column names.

    The upstream file is semicolon-delimited, carries a UTF-8 BOM, and has a
    stray trailing tab in the 'Daytime/evening attendance' header.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/fetch_data.py` first."
        )

    df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]
    return df


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """One-hot the nominal codes, scale the continuous columns, pass binaries.

    Scaling matters for logistic regression and is harmless for the tree
    ensembles, so one shared pipeline serves every model.
    """
    nominal = [f for f in features if f in NOMINAL_FEATURES]
    binary = [f for f in features if f in BINARY_FEATURES]
    numeric = [f for f in features if f not in NOMINAL_FEATURES and f not in BINARY_FEATURES]

    return ColumnTransformer(
        transformers=[
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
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
    feature sets are evaluated on exactly the same students, which is what
    makes the comparison in the report meaningful.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
