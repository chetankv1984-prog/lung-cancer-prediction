"""Shared chart style (colour-blind-safe pair, checked with a palette validator)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocess import ROOT

FIG = os.path.join(ROOT, "reports", "figures")
BLUE, ORANGE = "#2a78d6", "#eb6834"      # No cancer / Cancer, and Random Forest / XGBoost
INK, MUTED, GRID = "#1f2933", "#5f6b76", "#e6e9ec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c5ccd3",
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.axisbelow": True,
                     "legend.frameon": False})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved figure", name)
