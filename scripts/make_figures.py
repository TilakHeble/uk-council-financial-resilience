"""Static figures for the README and documents (outputs/figures)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from council_resilience.clustering import FEATURES_UPPER, LABELS  # noqa: E402

T, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
FIG.mkdir(parents=True, exist_ok=True)

# Validated categorical slots (first three pass all-pairs CVD checks); text stays in ink colours.
COL = {"Running down reserves": "#eb6834", "Big balance sheet": "#2a78d6", "Low-debt, tax-funded": "#1baf7a"}
ORDER = list(COL)
DCOL = {"Indebted": "#eb6834", "Property investors": "#2a78d6", "Thin reserves, little debt": "#1baf7a",
        "Cash-rich, debt-free": "#b4b2a9"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
                     "legend.frameon": False})
meta = json.loads((T / "meta.json").read_text())


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def archetype_map():
    r = pd.read_parquet(T / "reference_upper.parquet")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for a in ORDER:
        g = r[r.archetype == a]
        ax.scatter(g.umap1, g.umap2, s=42, c=COL[a], edgecolor="white", linewidth=1.2, label=f"{a} ({len(g)})", zorder=2)
    d = r[r.new]
    ax.scatter(d.umap1, d.umap2, s=120, facecolor="none", edgecolor=INK, linewidth=1.3, zorder=3,
               label="Needed a bailout or issued s114 later (from 2023-24)")
    p = r[r.prior]
    ax.scatter(p.umap1, p.umap2, s=60, marker="x", c=INK, linewidth=1.2, zorder=3, label="Already in distress by early 2023")
    for n in ["Birmingham", "Croydon", "Thurrock UA", "Slough UA", "Bradford", "Kent CC", "Surrey CC", "Westminster",
              "Nottingham City UA", "Halton UA", "Southampton UA", "Manchester", "Hampshire CC"]:
        row = r[r.name == n]
        if len(row):
            ax.annotate(n.replace(" UA", "").replace(" CC", " CC"), (row.umap1.iloc[0], row.umap2.iloc[0]),
                        xytext=(5, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    ax.set_title("Three financial archetypes of England's 150 upper-tier councils, 2022-23")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5)
    save(fig, "archetype_map.png")


def profiles():
    z = pd.read_csv(T / "profile_z_upper.csv", index_col=0).loc[ORDER, FEATURES_UPPER]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(FEATURES_UPPER))[::-1]
    for i, a in enumerate(ORDER):
        ax.scatter(z.loc[a].values, y + (1 - i) * 0.22, s=55, c=COL[a], edgecolor="white", linewidth=1.2, label=a, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([LABELS[f] for f in FEATURES_UPPER])
    ax.set_xlabel("Cluster centre, standard deviations from the England average")
    ax.set_title("What defines each archetype")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "archetype_profiles.png")


def validation():
    v = pd.read_csv(T / "validation_upper.csv").set_index("archetype").loc[ORDER]
    q = pd.read_csv(T / "fragility_quintiles_upper.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.bar(range(3), v.new_distress_rate * 100, color=[COL[a] for a in ORDER], width=0.6)
    for i, (a, row) in enumerate(v.iterrows()):
        ax.text(i, row.new_distress_rate * 100 + 1, f"{row.new_distress_rate:.0%}\n{int(row.new_distress)} of {int(row.at_risk)}",
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([a.replace(", ", ",\n").replace(" reserves", "\nreserves") for a in ORDER])
    ax.set_ylim(0, 45); ax.set_ylabel("% needing a bailout or s114 later")
    ax.set_title("By archetype (k-means, 2022-23)")
    ax = axes[1]
    ax.bar(range(5), q["mean"] * 100, color="#2a78d6", width=0.6)
    for i, row in q.iterrows():
        ax.text(i, row["mean"] * 100 + 1, f"{row['mean']:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(["Q1\nmost steady", "Q2", "Q3", "Q4", "Q5\nmost fragile"])
    ax.set_ylim(0, 60); ax.set_title("By fifth of the fragility index")
    fig.suptitle("Councils that later needed Exceptional Financial Support or issued a s114 notice "
                 f"({meta['n_new']} of {meta['n_reference'] - meta['n_prior']})", x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, "validation.png")


def auc():
    a = pd.read_csv(T / "score_auc_upper.csv").sort_values("auc")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(a))
    c = a.type.map({"unsupervised": "#2a78d6", "single ratio": "#8a8984", "supervised": "#eb6834"})
    ax.hlines(y, a.ci_low, a.ci_high, color=c, lw=2)
    ax.scatter(a.auc, y, c=c, s=50, zorder=3, edgecolor="white", linewidth=1.2)
    for yi, v in zip(y, a.auc):
        ax.text(v, yi + 0.25, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(a.score, fontsize=8.5)
    ax.set_xlabel("ROC AUC for later distress, with 95% bootstrap interval")
    ax.set_title("Ranking councils without ever seeing the outcome")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in
                       {"Unsupervised": "#2a78d6", "Single ratio": "#8a8984", "Supervised (ceiling)": "#eb6834"}.items()],
              loc="lower right", fontsize=8)
    save(fig, "score_auc.png")


def share_by_year():
    s = pd.read_csv(T / "archetype_share_by_year_upper.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for a in ORDER:
        ax.plot(s.index, s[a] * 100, color=COL[a], lw=2, marker="o", ms=5, label=a)
        ax.text(s.index[-1] + 0.12, s[a].iloc[-1] * 100, a, va="center", fontsize=8.5, color=INK)
    ax.axvspan(2020.5, 2022.5, color=GRID, alpha=0.6, lw=0)
    ax.text(2021.5, 97, "COVID grants\nswell reserves", ha="center", fontsize=8, color=MUTED, va="top")
    ax.set_xticks(s.index); ax.set_xticklabels([f"{y-1}-{str(y)[2:]}" for y in s.index])
    ax.set_ylim(0, 100); ax.set_ylabel("% of upper-tier councils")
    ax.set_xlim(s.index[0] - 0.3, s.index[-1] + 1.6)
    ax.set_title("The sector drifted into the 'Running down reserves' archetype")
    ax.set_xlabel("Financial year (2025-26 provisional: not all councils have filed)")
    save(fig, "archetype_share_by_year.png")


def selection():
    s = pd.read_csv(T / "selection_upper.csv")
    crit = [("silhouette", "Silhouette (higher better)"), ("gap", "Gap statistic (rule over k>=2: 3)"),
            ("bic_gmm_diag", "GMM BIC (lower better)"), ("mean_cluster_jaccard", "Bootstrap Jaccard (higher better)")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (c, t) in zip(axes, crit):
        ax.plot(s.k, s[c], color="#2a78d6", marker="o", lw=2, ms=5)
        ax.scatter([3], s.loc[s.k == 3, c], s=110, facecolor="none", edgecolor="#eb6834", lw=1.5, zorder=3)
        ax.set_title(t, fontsize=9); ax.set_xlabel("k")
    fig.suptitle("Choosing the number of archetypes without the outcome (orange ring: k = 3)", x=0.01, ha="left",
                 fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, "model_selection.png")


def districts():
    r = pd.read_parquet(T / "reference_district.parquet")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for a, c in DCOL.items():
        g = r[r.archetype == a]
        ax.scatter(g.umap1, g.umap2, s=34, c=c, edgecolor="white", linewidth=1.1, label=f"{a} ({len(g)})", zorder=2)
    for _, row in r[r.new | r.prior | r.name.isin(["Spelthorne", "Runnymede", "Eastleigh", "Thurrock"])].iterrows():
        ax.annotate(row["name"].replace(" BC", ""), (row.umap1, row.umap2), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=MUTED)
    d = r[r.new | r.prior]
    ax.scatter(d.umap1, d.umap2, s=110, facecolor="none", edgecolor=INK, lw=1.3, zorder=3, label="Bailout or s114")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("Shire districts, 2022-23: four balance-sheet types")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5)
    save(fig, "district_map.png")


if __name__ == "__main__":
    archetype_map(); profiles(); validation(); auc(); share_by_year(); selection(); districts()
