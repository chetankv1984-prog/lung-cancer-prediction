"""The two leak-free pipelines and the metric helper."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.preprocess import RANDOM_STATE, RiskFeatureBuilder

RF, XGB = "Random Forest", "XGBoost"


def make_classifier(name):
    if name == RF:
        return RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_split=5,
                                      min_samples_leaf=3, class_weight="balanced",
                                      max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1)
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss",
                         random_state=RANDOM_STATE, n_jobs=1)


def make_pipeline(name):
    """features -> StandardScaler -> SMOTE -> classifier.

    imblearn's Pipeline runs SMOTE only while fitting, so inside cross-validation it
    only ever sees the training part of a fold; validation rows are never resampled.
    """
    return Pipeline([("features", RiskFeatureBuilder()),
                     ("scaler", StandardScaler()),
                     ("smote", SMOTE(k_neighbors=5, random_state=RANDOM_STATE)),
                     ("clf", make_classifier(name))])


def score(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba),
            "specificity": recall_score(y, pred, pos_label=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred)}
