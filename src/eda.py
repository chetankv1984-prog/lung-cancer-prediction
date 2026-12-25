"""Exploratory data analysis: 11 charts.   python -m src.eda"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from src.plotting import BLUE, GRID, INK, ORANGE, save
from src.preprocess import ENGINEERED, SYMPTOMS, TARGET, add_risk_features, load_dataset

_, X, y = load_dataset()
D = add_risk_features(X).assign(**{TARGET: y})
NAMES = {0: "No cancer", 1: "Lung cancer"}
COL = {0: BLUE, 1: ORANGE}
DIV = LinearSegmentedColormap.from_list("div", [BLUE, "#f3f3f3", ORANGE])
SEQ = LinearSegmentedColormap.from_list("seq", ["#fdeee6", ORANGE, "#8a2f0c"])
label = lambda c: c.replace("_", " ").capitalize()  # noqa: E731


def rate_bars(ax, groups, title, xlabel):
    """Share of lung-cancer rows per group, with group sizes on the axis."""
    g = D.groupby(groups)[TARGET].agg(["mean", "size"])
    b = ax.bar(range(len(g)), g["mean"], 0.55, color=ORANGE)
    ax.bar_label(b, [f"{v:.0%}" for v in g["mean"]], label_type="center", color="white", fontweight="bold")
    ax.axhline(y.mean(), color=INK, lw=1, ls="--")
    ax.set(title=title, xlabel=xlabel, ylim=(0, 1.12), ylabel="Share with lung cancer")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID)
    return g


def main():
    n = y.value_counts().sort_index()
    # 1 target
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].pie(n, labels=[NAMES[i] for i in n.index], colors=[COL[i] for i in n.index],
              autopct="%.1f%%", startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax[0].set_title("Share of records")
    ax[1].bar_label(ax[1].bar([NAMES[i] for i in n.index], n, 0.55, color=[COL[i] for i in n.index]), padding=3)
    ax[1].set(title="Number of records", ylabel="Records"); ax[1].grid(axis="y", color=GRID); ax[1].margins(y=.1)
    save(fig, "01_target_distribution.png")
    # 2 age
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.arange(20, 95, 5)
    ax[0].hist([D.age[y == 0], D.age[y == 1]], bins, stacked=True, color=[BLUE, ORANGE],
               label=list(NAMES.values()), edgecolor="white")
    ax[0].set(title="Age distribution (stacked)", xlabel="Age (years)", ylabel="Records"); ax[0].legend(); ax[0].grid(axis="y", color=GRID)
    bp = ax[1].boxplot([D.age[y == 0], D.age[y == 1]], tick_labels=list(NAMES.values()), widths=.45,
                       patch_artist=True, medianprops={"color": INK, "lw": 2})
    for p, k in zip(bp["boxes"], (0, 1)):
        p.set(facecolor=COL[k], alpha=.75)
    ax[1].set(title="Age by cancer status", ylabel="Age (years)"); ax[1].grid(axis="y", color=GRID)
    save(fig, "02_age_distribution.png")
    # 3 heatmap
    c = D[["gender", "age"] + SYMPTOMS + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(c, mask=np.triu(np.ones_like(c, bool), 1), cmap=DIV, center=0, vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 7.5}, linewidths=1, linecolor="white", ax=ax,
                xticklabels=[label(i) for i in c], yticklabels=[label(i) for i in c])
    ax.set_title("Correlation between survey attributes")
    save(fig, "03_correlation_heatmap.png")
    # 4 correlation with target
    s = D.corr()[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6.6))
    b = ax.barh([label(i) for i in s.index], s, .65, color=[ORANGE if v > 0 else BLUE for v in s])
    ax.bar_label(b, [f"{v:+.2f}" for v in s], padding=3, fontsize=8.5)
    ax.axvline(0, color=INK, lw=.8); ax.grid(axis="x", color=GRID); ax.margins(x=.12)
    ax.set(title="Correlation of every feature with lung cancer", xlabel="Pearson correlation")
    save(fig, "04_risk_factor_correlation.png")
    # 5 smoking / yellow fingers
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for a, col in zip(ax, ("smoking", "yellow_fingers")):
        g = rate_bars(a, col, label(col), "")
        a.set_xticks(range(2), [f"{t}\n(n = {k})" for t, k in zip(("No", "Yes"), g["size"])])
    ax[1].set_ylabel("")
    fig.suptitle("Lung cancer share by smoking and yellow fingers (dashed line = overall)", fontsize=11); fig.tight_layout()
    save(fig, "05_smoking_yellow_fingers.png")
    # 6 symptom prevalence
    p = D.groupby(TARGET)[SYMPTOMS].mean().T
    p = p.loc[(p[1] - p[0]).sort_values().index]
    fig, ax = plt.subplots(figsize=(9.5, 6)); yy = np.arange(len(p))
    ax.hlines(yy, p[0], p[1], color="#c5ccd3", lw=2)
    for k in (0, 1):
        ax.scatter(p[k], yy, s=70, color=COL[k], label=NAMES[k], zorder=3, edgecolor="white")
    ax.set_yticks(yy, [label(i) for i in p.index]); ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("How often each answer is 'Yes'", loc="left"); ax.set_xlabel("Share answering Yes")
    ax.grid(axis="x", color=GRID); ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    save(fig, "06_symptom_analysis.png")
    # 7 gender
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ct = D.groupby(["gender", TARGET]).size().unstack()
    for k in (0, 1):
        ax[0].bar_label(ax[0].bar(np.arange(2) + (k - .5) * .38, ct[k], .36, color=COL[k], label=NAMES[k]), padding=3)
    ax[0].set_xticks([0, 1], ["Male", "Female"]); ax[0].set(title="Records by gender", ylabel="Records")
    ax[0].grid(axis="y", color=GRID); ax[0].margins(y=.22); ax[0].legend(ncol=2, loc="upper center")
    rate_bars(ax[1], "gender", "Lung cancer share by gender", ""); ax[1].set_xticks([0, 1], ["Male", "Female"])
    fig.tight_layout(); save(fig, "07_gender_analysis.png")
    # 8 risk score
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k in (0, 1):
        sns.kdeplot(D.total_risk_score[y == k], color=COL[k], fill=True, alpha=.25, lw=2, label=NAMES[k], ax=ax, cut=0)
        ax.axvline(D.total_risk_score[y == k].mean(), color=COL[k], ls="--", lw=1.3)
    ax.set(title="Total risk score by cancer status (dashed = mean)", xlabel="Total risk score (0-20)", ylabel="Density")
    ax.legend(); ax.grid(axis="y", color=GRID)
    save(fig, "08_risk_score_distribution.png")
    # 9 engineered means (as % of maximum)
    mx = dict(smoking_risk=2, lifestyle_risk=3, respiratory_risk=3, psychological_risk=2, physical_risk=3, age_risk=3, total_risk_score=20)
    m = D.groupby(TARGET)[ENGINEERED].mean() / [mx[c] for c in ENGINEERED]
    fig, ax = plt.subplots(figsize=(10, 4.6)); xx = np.arange(len(ENGINEERED))
    for k in (0, 1):
        ax.bar_label(ax.bar(xx + (k - .5) * .4, m.loc[k], .38, color=COL[k], label=NAMES[k]), [f"{v:.0%}" for v in m.loc[k]], padding=2, fontsize=8)
    ax.set_xticks(xx, [label(c).replace(" ", "\n", 1) for c in ENGINEERED]); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Average engineered risk feature (percent of its maximum)", ylim=(0, 1)); ax.legend(ncol=2); ax.grid(axis="y", color=GRID)
    save(fig, "09_engineered_features.png")
    # 10 age group
    fig, ax = plt.subplots(figsize=(8, 4.2))
    g = rate_bars(ax, "age_risk", "Lung cancer share by age-risk category", "Age group")
    names = ["Under 50", "50-59", "60-69", "70 and over"]
    ax.set_xticks(range(len(g)), [f"{names[int(i)]}\n(n = {k})" for i, k in zip(g.index, g["size"])])
    save(fig, "10_age_risk.png")
    # 11 respiratory x smoking heatmap
    pv = D.pivot_table(index="smoking_risk", columns="respiratory_risk", values=TARGET, aggfunc=["mean", "size"])
    pv.index, pv.columns = pv.index.astype(int), pv.columns.set_levels(pv.columns.levels[1].astype(int), level=1)
    lab = pv["mean"].map(lambda v: "" if np.isnan(v) else f"{v:.0%}") + pv["size"].map(lambda v: "" if np.isnan(v) else f"\nn={v:.0f}")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(pv["mean"], annot=lab, fmt="", cmap=SEQ, vmin=.4, vmax=1, linewidths=2, linecolor="white", ax=ax)
    ax.set(title="Lung cancer share: smoking risk x respiratory risk", xlabel="Respiratory risk (0-3)", ylabel="Smoking risk (0-2)")
    save(fig, "11_smoking_respiratory.png")


if __name__ == "__main__":
    main()
