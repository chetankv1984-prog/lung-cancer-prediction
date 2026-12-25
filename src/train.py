"""Train and evaluate Random Forest and XGBoost.   python -m src.train"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve, train_test_split

from src.models import RF, XGB, make_pipeline, score
from src.plotting import BLUE, GRID, INK, ORANGE, save
from src.preprocess import ALL_FEATURES, RANDOM_STATE, RAW_FEATURES, ROOT, load_dataset

MODELS = os.path.join(ROOT, "models")
COL = {RF: BLUE, XGB: ORANGE}
TARGETS = {"accuracy": 0.95, "f1": 0.95, "roc_auc": 0.99}      # from the project brief
LABEL = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
         "roc_auc": "ROC-AUC", "specificity": "Specificity", "balanced_accuracy": "Balanced accuracy"}


def main():
    raw, X, y = load_dataset()
    print(f"Dataset: {raw.shape[0]} x {raw.shape[1]} | missing: {int(raw.isna().sum().sum())} | "
          f"duplicate rows: {int(raw.duplicated().sum())} | YES: {int(y.sum())}  NO: {int((y == 0).sum())}")
    # ---- stratified 80/20 split, done before any fitting
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(Xtr)} (YES {ytr.sum()}) | Test: {len(Xte)} (YES {yte.sum()})")
    base = float(max(yte.mean(), 1 - yte.mean()))
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    res, pipes, proba, lc = {}, {}, {}, {}
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
               "roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"}
    for name in (RF, XGB):
        # ---- leak-free CV on the training part: SMOTE is refitted inside each fold
        c = cross_validate(make_pipeline(name), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=2)
        folds = {k: c[f"test_{k}"].tolist() for k in scoring}
        p = pipes[name] = make_pipeline(name).fit(Xtr, ytr)
        proba[name] = p.predict_proba(Xte)[:, 1]
        pred = (proba[name] >= .5).astype(int)
        perm = permutation_importance(p, Xtr, ytr, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=2)
        res[name] = {"test": score(yte, proba[name]), "train": score(ytr, p.predict_proba(Xtr)[:, 1]),
                     "cv": {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "folds": v} for k, v in folds.items()},
                     "confusion_matrix": confusion_matrix(yte, pred).tolist(),
                     "report": classification_report(yte, pred, target_names=["No cancer", "Lung cancer"], output_dict=True),
                     "importance": dict(zip(ALL_FEATURES, map(float, p.named_steps["clf"].feature_importances_))),
                     "permutation": dict(zip(RAW_FEATURES, perm.importances_mean.tolist()))}
        s, a, b = learning_curve(make_pipeline(name), Xtr, ytr, cv=cv, scoring="f1", train_sizes=np.linspace(.3, 1, 6),
                                 shuffle=True, random_state=RANDOM_STATE, n_jobs=2)
        lc[name] = (s, a, b)
        print(f"\n{name}\n  test : " + "  ".join(f"{k}={v:.4f}" for k, v in res[name]["test"].items()))
        print("  5-fold CV (SMOTE inside each fold): " + "  ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in res[name]["cv"].items()))
        print("  confusion matrix [[TN FP] [FN TP]]:", res[name]["confusion_matrix"])
    # ---- model selection uses cross-validation on training data, never the test set
    best = max(res, key=lambda k: res[k]["cv"]["roc_auc"]["mean"])
    print(f"\nBest model (highest CV ROC-AUC): {best}   | always-'YES' baseline accuracy: {base:.4f}")
    for k, t in TARGETS.items():
        v = res[best]["test"][k]
        print(f"  brief target {LABEL[k]} >= {t:.2f}: {v:.4f} -> {'met' if v >= t else 'NOT met'}")

    joblib.dump(pipes[RF], os.path.join(MODELS, "random_forest.joblib"))
    joblib.dump(pipes[XGB], os.path.join(MODELS, "xgboost.joblib"))
    joblib.dump(pipes[best], os.path.join(MODELS, "best_model.joblib"))     # full pipeline used by the app
    joblib.dump(pipes[best].named_steps["scaler"], os.path.join(MODELS, "scaler.joblib"))
    with open(os.path.join(MODELS, "metrics.json"), "w") as f:
        json.dump({"best_model": best, "models": res, "targets": TARGETS, "baseline_accuracy": base,
                   "data": {"rows": len(raw), "columns": raw.shape[1], "yes": int(y.sum()), "no": int((y == 0).sum()),
                            "missing": int(raw.isna().sum().sum()), "duplicates": int(raw.duplicated().sum()),
                            "train": len(Xtr), "test": len(Xte), "test_yes": int(yte.sum()), "test_no": int((yte == 0).sum()),
                            "train_yes": int(ytr.sum()), "train_no": int((ytr == 0).sum()),
                            "median_age_yes": float(X.age[y == 1].median()), "median_age_no": float(X.age[y == 0].median())}}, f, indent=2)

    # ------------------------------------------------------------------ charts
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for n in res:
        fpr, tpr, _ = roc_curve(yte, proba[n])
        ax.plot(fpr, tpr, color=COL[n], lw=2, label=f"{n} (AUC = {res[n]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9aa5b1", lw=1, label="Random guess (0.500)")
    ax.set(title="ROC curves on the test set", xlabel="False positive rate", ylabel="True positive rate"); ax.legend(loc="lower right"); ax.grid(color=GRID)
    save(fig, "12_roc_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, n in zip(axes, res):
        cm = np.array(res[n]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.25)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n{[['TN', 'FP'], ['FN', 'TP']][i][j]}", ha="center", va="center", fontsize=13, color="white" if v > cm.max() * .6 else INK)
        ax.set_xticks([0, 1], ["No cancer", "Lung cancer"]); ax.set_yticks([0, 1], ["No cancer", "Lung cancer"])
        ax.set(title=f"{n} (accuracy {res[n]['test']['accuracy']:.1%})", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); save(fig, "13_confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, n in zip(axes, lc):
        s, a, b = lc[n]
        for d, col, lb, mk in ((a, BLUE, "Training", "o"), (b, ORANGE, "Validation (5-fold)", "s")):
            ax.plot(s, d.mean(1), color=col, marker=mk, lw=2, label=lb)
            ax.fill_between(s, d.mean(1) - d.std(1), d.mean(1) + d.std(1), color=col, alpha=.15)
        ax.set(title=n, xlabel="Training records"); ax.grid(color=GRID); ax.legend(loc="lower right")
    axes[0].set_ylabel("F1-score"); fig.tight_layout(); save(fig, "14_learning_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, n in zip(axes, res):
        s = pd.Series(res[n]["importance"]).nlargest(15)[::-1]
        ax.bar_label(ax.barh([i.replace("_", " ").capitalize() for i in s.index], s, .65, color=COL[n]), fmt="%.3f", padding=3, fontsize=8)
        ax.set(title=f"{n}: top 15 features", xlabel="Importance"); ax.margins(x=.13); ax.grid(axis="x", color=GRID)
    fig.tight_layout(); save(fig, "15_feature_importance.png")

    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8)); xx = np.arange(len(keys))
    for i, n in enumerate(res):
        v = [res[n]["test"][k] for k in keys]
        ax.bar_label(ax.bar(xx + (i - .5) * .4, v, .38, color=COL[n], label=n), [f"{t:.3f}" for t in v], padding=2, fontsize=8.5)
    ax.set_xticks(xx, [LABEL[k] for k in keys]); ax.set(title="Test-set performance", ylabel="Score", ylim=(0, 1.15)); ax.legend(ncol=2, loc="upper right"); ax.grid(axis="y", color=GRID)
    save(fig, "16_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, k in zip(axes, ("f1", "roc_auc")):
        for i, n in enumerate(res):
            v = res[n]["cv"][k]
            ax.bar(np.arange(5) + (i - .5) * .4, v["folds"], .38, color=COL[n], label=f"{n} ({v['mean']:.3f} ± {v['std']:.3f})")
        ax.set_xticks(range(5), [f"Fold {i}" for i in range(1, 6)]); ax.set(title=f"{LABEL[k]} in each fold", ylim=(0, 1.3)); ax.set_yticks(np.arange(0, 1.01, .2)); ax.legend(loc="upper center", fontsize=8.5); ax.grid(axis="y", color=GRID)
    fig.tight_layout(); save(fig, "17_cross_validation.png")


if __name__ == "__main__":
    main()
