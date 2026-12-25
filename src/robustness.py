"""How far can the scores be trusted?   python -m src.robustness

1. Leaky vs leak-free CV: what happens if SMOTE is wrongly applied before the folds are made.
2. The 80/20 split repeated with 30 seeds, with and without the exact duplicate rows.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

from src.models import RF, XGB, make_classifier, make_pipeline, score
from src.plotting import BLUE, GRID, ORANGE, save
from src.preprocess import RANDOM_STATE, ROOT, add_risk_features, load_dataset

KEYS = ["accuracy", "f1", "roc_auc"]


def holdout(X, y, name, seed):
    a, b, c, d = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
    return score(d, make_pipeline(name).fit(a, c).predict_proba(b)[:, 1])


def main():
    _, X, y = load_dataset()
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    out = {"leakage": {}, "repeated": {}}
    # WRONG on purpose: scaling + SMOTE on all rows, so synthetic copies of validation rows reach training
    Xs, ys = SMOTE(random_state=RANDOM_STATE).fit_resample(StandardScaler().fit_transform(add_risk_features(X)), y)
    for n in (RF, XGB):
        leaky = cross_validate(make_classifier(n), Xs, ys, cv=cv, scoring=KEYS, n_jobs=2)
        clean = cross_validate(make_pipeline(n), X, y, cv=cv, scoring=KEYS, n_jobs=2)
        out["leakage"][n] = {t: {k: float(r[f"test_{k}"].mean()) for k in KEYS} for t, r in (("leaky", leaky), ("leak_free", clean))}
    u = ~X.assign(t=y).duplicated()
    for tag, (A, B) in {"all_rows": (X, y), "without_duplicates": (X[u], y[u])}.items():
        out["repeated"][tag] = {"rows": len(A)}
        for n in (RF, XGB):
            r = pd.DataFrame(Parallel(2)(delayed(holdout)(A, B, n, s) for s in range(30)))
            out["repeated"][tag][n] = {k: {"mean": r[k].mean(), "std": r[k].std(), "min": r[k].min(), "max": r[k].max()} for k in r}
            out["repeated"][tag][n]["share_accuracy_95"] = float((r.accuracy >= .95).mean())
            out["repeated"][tag][n]["share_all_targets"] = float(((r.accuracy >= .95) & (r.f1 >= .95) & (r.roc_auc >= .99)).mean())
            if tag == "all_rows":
                out["repeated"][tag][n]["values"] = r.accuracy.tolist()
    with open(os.path.join(ROOT, "models", "robustness.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k == "leakage"}, indent=1))
    for t, v in out["repeated"].items():
        for n in (RF, XGB):
            print(t, n, {k: f"{v[n][k]['mean']:.3f}±{v[n][k]['std']:.3f} [{v[n][k]['min']:.3f}-{v[n][k]['max']:.3f}]" for k in KEYS + ["balanced_accuracy"]},
                  "acc>=95%:", round(v[n]["share_accuracy_95"], 2), "all targets:", round(v[n]["share_all_targets"], 2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, n in zip(axes, (RF, XGB)):
        for i, (t, c, lb) in enumerate((("leak_free", BLUE, "SMOTE inside folds (correct)"), ("leaky", ORANGE, "SMOTE before folds (leaky)"))):
            v = [out["leakage"][n][t][k] for k in KEYS]
            ax.bar_label(ax.bar(np.arange(3) + (i - .5) * .4, v, .38, color=c, label=lb), [f"{q:.3f}" for q in v], padding=2, fontsize=8.5)
        ax.set_xticks(range(3), ["Accuracy", "F1-score", "ROC-AUC"]); ax.set(title=n, ylim=(0, 1.3)); ax.set_yticks(np.arange(0, 1.01, .2)); ax.legend(loc="upper center", fontsize=8.5); ax.grid(axis="y", color=GRID)
    fig.tight_layout(); save(fig, "18_leakage_comparison.png")

    fig, ax = plt.subplots(figsize=(9, 4.3)); bins = np.arange(.80, 1.001, .0161)
    ax.hist([out["repeated"]["all_rows"][n]["values"] for n in (RF, XGB)], bins, color=[BLUE, ORANGE], label=[RF, XGB], edgecolor="white")
    ax.axvline(max(y.mean(), 1 - y.mean()), color="#5f6b76", ls=":", label="Always answering 'YES'"); ax.axvline(.95, color="#1f2933", ls="--", label="95% target")
    ax.set(title="Test accuracy over 30 different random 80/20 splits", xlabel="Test accuracy", ylabel="Number of splits"); ax.legend(); ax.grid(axis="y", color=GRID)
    save(fig, "19_repeated_splits.png")


if __name__ == "__main__":
    main()
