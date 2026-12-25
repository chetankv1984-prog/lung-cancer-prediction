"""Flowchart and architecture diagram for the report."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.plotting import BLUE, INK, ORANGE, save  # noqa: E402


def box(ax, x, y, w, h, t, fc="white", ec=BLUE, fs=9.5, **k):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.012", fc=fc, ec=ec, lw=1.6))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=INK, **k)


def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#4a5a60", lw=1.5, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    return fig, ax


fig, ax = canvas(8, 10)
top = ["Load survey_lung_cancer.csv\n(309 records x 16 columns)", "Standardise column names, check missing values,\nencode Gender, Yes/No answers and target",
       "Exploratory data analysis (11 charts)", "Stratified 80/20 split\n247 training / 62 test records"]
ys = [.955, .865, .775, .685]
for t, y in zip(top, ys):
    box(ax, .5, y, .58, .06, t)
for a, b in zip(ys, ys[1:]):
    arrow(ax, (.5, a - .03), (.5, b + .03))
arrow(ax, (.5, .655), (.5, .625))
ax.add_patch(FancyBboxPatch((.05, .335), .9, .288, boxstyle="round,pad=0,rounding_size=.012", fc="#fdf3ee", ec=ORANGE, lw=1.6, ls="--"))
ax.text(.5, .603, "Leak-free pipeline, refitted inside every CV fold (training rows only)", ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
for i, t in enumerate(["Impute +\nrisk features", "Standard\nScaler", "SMOTE\n(fit only)"]):
    box(ax, .2 + .3 * i, .545, .22, .062, t, ec=ORANGE)
    if i:
        arrow(ax, (.2 + .3 * i - .19, .545), (.2 + .3 * i - .11, .545))
for x, t in ((.3, "Random Forest\n300 trees, depth 12"), (.7, "XGBoost\n300 trees, depth 6")):
    box(ax, x, .44, .3, .06, t, ec=ORANGE); arrow(ax, (x, .494), (x, .47))
    arrow(ax, (x, .41), (.5 + (x - .5) * .5, .392))
ax.plot([.8, .8, .3], [.514, .494, .494], color="#4a5a60", lw=1.5)      # SMOTE output feeds both models
box(ax, .5, .365, .7, .05, "5-fold stratified CV: mean ± std, choose best by ROC-AUC", ec=ORANGE)
low = ["Evaluate once on the 62 test records\n(accuracy, precision, recall, F1, ROC-AUC, confusion matrix)", "Save model + scaler with Joblib", "Flask app: single and batch prediction\nHigh/Low risk + confidence + HTML report"]
yl = [.265, .175, .085]
arrow(ax, (.5, .34), (.5, .298))
for t, y in zip(low, yl):
    box(ax, .5, y, .74, .062, t)
for a, b in zip(yl, yl[1:]):
    arrow(ax, (.5, a - .031), (.5, b + .031))
save(fig, "20_flowchart.png")

fig, ax = canvas(10, 7)
layers = [(.87, "Presentation layer (browser)", BLUE, ["Patient form", "CSV upload", "Model results\nand data charts", "HTML / CSV\ndownloads"]),
          (.62, "Application layer (Flask, app/app.py)", BLUE, ["Input checks", "/predict and\n/api/predict", "/batch", "Report writer"]),
          (.37, "Model layer (src/)", ORANGE, ["Encoding +\nrisk features", "StandardScaler", "Best classifier\n(saved pipeline)", "Training and\nevaluation"]),
          (.12, "Data layer (files)", "#5f6b76", ["survey_lung_\ncancer.csv", "models/*.joblib", "metrics.json", "generated_reports/"])]
for y, t, c, items in layers:
    ax.add_patch(FancyBboxPatch((.02, y - .095), .96, .19, boxstyle="round,pad=0,rounding_size=.012", fc="#f8fafb", ec=c, lw=1.6))
    ax.text(.04, y + .068, t, fontsize=10.5, weight="bold", va="center")
    for i, s in enumerate(items):
        box(ax, .14 + .24 * i, y - .02, .2, .1, s, ec=c)
for a, b in zip(layers, layers[1:]):
    ax.annotate("", (.5, b[0] + .095), (.5, a[0] - .095), arrowprops=dict(arrowstyle="<|-|>", color="#4a5a60", lw=1.6, shrinkA=0, shrinkB=0))
save(fig, "21_architecture.png")
