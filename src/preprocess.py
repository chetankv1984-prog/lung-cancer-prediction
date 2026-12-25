"""Loading, cleaning, encoding and feature engineering.

The same code is used for training and by the Flask app, so a patient typed into
the website is processed exactly like a row of the training data.
"""
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "survey_lung_cancer.csv")
RANDOM_STATE = 42
TARGET = "lung_cancer"

# Yes/No survey answers (stored as 1 = No, 2 = Yes in the CSV)
SYMPTOMS = ["smoking", "yellow_fingers", "anxiety", "peer_pressure", "chronic_disease",
            "fatigue", "allergy", "wheezing", "alcohol_consuming", "coughing",
            "shortness_of_breath", "swallowing_difficulty", "chest_pain"]
RAW_FEATURES = ["gender", "age"] + SYMPTOMS
ENGINEERED = ["smoking_risk", "lifestyle_risk", "respiratory_risk", "psychological_risk",
              "physical_risk", "age_risk", "total_risk_score"]
ALL_FEATURES = RAW_FEATURES + ENGINEERED

AGE_MIN, AGE_MAX = 1, 120
AGE_BINS = [-np.inf, 49, 59, 69, np.inf]      # <50, 50-59, 60-69, 70+  ->  0, 1, 2, 3
MAX_RISK_SCORE = 20.0

ALIASES = {"alcohol": "alcohol_consuming", "alcohol_consumption": "alcohol_consuming",
           "sex": "gender"}


def standardize_columns(df):
    """'CHRONIC DISEASE', 'FATIGUE ' ... -> 'chronic_disease', 'fatigue'."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return df.rename(columns={k: v for k, v in ALIASES.items() if v not in df.columns})


def _to_number(series, name):
    """Convert to numbers; blanks stay missing, any other text is an error."""
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(["", "nan", "na", "n/a", "none"]))
    num = pd.to_numeric(text, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    bad = text.notna() & num.isna()
    if bad.any():
        raise ValueError(f"Column '{name}' has an invalid value: {text[bad].iloc[0]!r}")
    return num


def encode_features(df):
    """Encode gender (M=0, F=1) and the Yes/No answers (0/1). Missing values stay NaN.

    Answers may be coded 1/2 (as in the dataset), 0/1 or YES/NO. A file holding only
    1s is ambiguous (all 'No' or all 'Yes'?), so it is rejected rather than guessed.
    """
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    out = pd.DataFrame(index=df.index)

    g = df["gender"].astype("string").str.strip().str.upper()
    g = g.mask(g.isin(["", "NAN", "NA", "N/A", "NONE"]))
    out["gender"] = g.map({"M": 0, "MALE": 0, "0": 0, "F": 1, "FEMALE": 1, "1": 1}).astype(float)
    bad = g.notna() & out["gender"].isna()
    if bad.any():
        raise ValueError(f"Column 'gender' has an invalid value: {g[bad].iloc[0]!r} (use M or F)")

    out["age"] = _to_number(df["age"], "age")
    if ((out["age"] < AGE_MIN) | (out["age"] > AGE_MAX)).any():
        raise ValueError(f"Column 'age' must be between {AGE_MIN} and {AGE_MAX}")

    is_text, numbers = {}, {}
    for c in SYMPTOMS:
        t = df[c].astype("string").str.strip().str.upper()
        words = t.map({"YES": 1.0, "Y": 1.0, "NO": 0.0, "N": 0.0}).astype(float)
        is_text[c] = words
        numbers[c] = _to_number(df[c].astype("string").mask(words.notna()), c)
    vals = set(pd.concat(numbers.values()).dropna().unique())
    if not vals <= {0.0, 1.0, 2.0}:
        raise ValueError("Yes/No columns may only contain 1/2, 0/1 or YES/NO")
    if {0.0, 2.0} <= vals:
        raise ValueError("Yes/No columns mix 0/1 and 1/2 coding; use one of them")
    if vals == {1.0}:
        raise ValueError("Every Yes/No answer is 1, so 1/2 and 0/1 coding cannot be told apart; "
                         "please write YES / NO instead")
    shift = 1.0 if 2.0 in vals else 0.0
    for c in SYMPTOMS:
        out[c] = is_text[c].fillna(numbers[c] - shift)
    return out[RAW_FEATURES]


def load_dataset(path=DATA_PATH):
    """Return (raw dataframe, encoded X, y) with y: YES = 1, NO = 0."""
    raw = pd.read_csv(path)
    df = standardize_columns(raw)
    y = df[TARGET].astype("string").str.strip().str.upper().map({"NO": 0, "YES": 1})
    if y.isna().any():
        raise ValueError("LUNG_CANCER must be YES or NO in every row")
    return raw, encode_features(df), y.astype(int)


def add_risk_features(X):
    """Clinical risk features. All weights are fixed in advance, never learned from the target."""
    X = X.copy()
    X["smoking_risk"] = X.smoking + X.yellow_fingers
    X["lifestyle_risk"] = X.smoking + X.alcohol_consuming + X.yellow_fingers
    X["respiratory_risk"] = X.coughing + X.shortness_of_breath + X.wheezing
    X["psychological_risk"] = X.anxiety + X.peer_pressure
    X["physical_risk"] = X.fatigue + X.chest_pain + X.swallowing_difficulty
    X["age_risk"] = pd.cut(X.age, AGE_BINS, labels=False).astype(float)
    # Weighted sum of every risk factor, range 0-20
    X["total_risk_score"] = (2.0 * X.smoking_risk + 1.5 * X.respiratory_risk
                             + 1.0 * X.physical_risk + 0.5 * X.psychological_risk
                             + 1.0 * (X.alcohol_consuming + X.chronic_disease + X.allergy)
                             + 1.5 * X.age_risk)
    return X[ALL_FEATURES]


class RiskFeatureBuilder(TransformerMixin, BaseEstimator):
    """Pipeline step: fill missing values, then add the risk features.

    Median (numeric) and mode (gender) are learned in fit(), i.e. from the training
    part of each fold only, so nothing leaks from validation or test rows.
    """

    def fit(self, X, y=None):
        self.fill_ = X[RAW_FEATURES].median().to_dict()
        self.fill_["gender"] = float(X["gender"].mode().iloc[0])
        return self

    def transform(self, X):
        return add_risk_features(X[RAW_FEATURES].fillna(self.fill_))

    def get_feature_names_out(self, input_features=None):
        return np.array(ALL_FEATURES)
