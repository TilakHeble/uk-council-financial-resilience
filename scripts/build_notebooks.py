"""Build and execute the analysis notebooks in notebooks/.

    python scripts/build_notebooks.py            # all
    python scripts/build_notebooks.py 03 05      # selected
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import code, md, write_and_run  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
T = ROOT / "outputs" / "tables"; FIG = ROOT / "outputs" / "figures"; PROC = ROOT / "data" / "processed"
from council_resilience.clustering import FEATURES_UPPER, FEATURES_DISTRICT, LABELS
meta = json.loads((T / "meta.json").read_text())
""")

# ----------------------------------------------------------------------------- 01
N01 = [
    md("""
# 01. Data: what councils' accounts say, 2017-18 to 2025-26

**Question for the project:** English councils are running out of money. Since 2018, a string of councils have issued
section 114 notices (Northamptonshire, Croydon, Slough, Thurrock, Woking, Birmingham, Nottingham), and the number
needing **Exceptional Financial Support** (EFS: permission to borrow or sell assets to pay day-to-day costs) has risen
every year. Are there recognisable *types* of council finances, and did those types show who was heading for trouble?

**Why clustering?** A bailout list is short, political and late. A typology built only from the accounts:
* works for every council, every year;
* has no labels to overfit;
* describes *how* a council is exposed, not just *how much*.

The bailouts are then held back as an outside test.

**Sources:** all from GOV.UK, Open Government Licence.

| Source | What it gives | Years |
|---|---|---|
| Revenue Outturn multi-year data set (MHCLG) | spending by service, income, reserves, schools (DSG) deficits, interest | 2017-18 to 2025-26 |
| Capital Outturn Return section C | gross and net debt, investments, capital financing requirement | 2017-18 to 2025-26 |
| Exceptional Financial Support pages | every council agreed EFS, by decision year | 2020-21 to 2026-27 |
| Section 114 notices (compiled list) | 10 notices at 7 councils since 2018 | 2018-2023 |
| English Indices of Deprivation 2025 | average deprivation score | 2025 |
"""),
    SETUP,
    code("""
panel = pd.read_parquet(PROC / "panel.parquet")
dist = pd.read_parquet(PROC / "distress.parquet")
print(f"{len(panel):,} council-years, {panel.ons.nunique()} councils")
panel.groupby(["year", "tier"]).size().unstack()
"""),
    md("""
Councils come and go: Dorset and BCP were formed in 2019, Buckinghamshire in 2020, and North and West Northamptonshire in 2021.
Cumbria, North Yorkshire and Somerset were reorganised in 2023. The 2025-26 year is provisional: not every council has filed yet.
The City of London and the Isles of Scilly are left out because their finances are unlike any other council's.

## The indicators

Everything is a ratio to **net revenue expenditure** (NRE, a council's day-to-day budget after specific grants), so a
county with £1bn of spending can be compared with a unitary with £150m. The list follows CIPFA's
Financial Resilience Index and was fixed **before** looking at any outcome.
"""),
    code("""
u = panel[(panel.year == 2023) & (panel.tier == "upper")]
desc = u[FEATURES_UPPER].describe(percentiles=[.1, .5, .9]).T[["10%", "50%", "90%"]]
desc.index = [LABELS[f] for f in desc.index]
desc
"""),
    md("""
Reading a few rows:
* **Reserves:** the median upper-tier council held usable reserves worth about 44% of a year's net spending in March 2023.
* **Debt:** median net debt was about 1.1 years of spending, with a long tail above 3.
* **Schools (SEND) deficit:** one in ten councils had an accumulated high-needs deficit of more than 9% of their budget.
  This deficit sits off the main balance sheet under a statutory override.

## Distress: who needed a bailout, and when
"""),
    code("""
d = dist[dist.first_efs_year.notna() | dist.first_s114.notna()].copy()
d["first_efs"] = d.first_efs_year.map(lambda y: f"{int(y)-1}-{str(int(y))[2:]}" if pd.notna(y) else "")
print(f"{len(d)} councils have had EFS or a s114 notice (counting reorganised predecessors once each)")
d.groupby("tier").size()
"""),
    code("""
yr = dist.dropna(subset=["first_efs_year"]).groupby("first_efs_year").size()
yr.index = [f"{int(y)-1}-{str(int(y))[2:]}" for y in yr.index]
ax = yr.plot.bar(color="#2a78d6", width=0.6, figsize=(7, 3), rot=0)
ax.set_title("Councils receiving Exceptional Financial Support for the first time, by year", loc="left")
ax.set_ylabel("councils"); plt.show()
"""),
    md("""
The wave starts in February 2024: 13 councils received support for the first time for 2024-25, 13 more for 2025-26 and 11 for 2026-27 (counting a reorganised county and its successor separately).
That timing gives a natural test. The **2022-23 accounts** (to March 2023) were published in autumn 2023,
before that wave. So we fit the archetypes on 2022-23 and ask whether they anticipated who came next.

## How the sector has moved
"""),
    code("""
up = panel[panel.tier == "upper"]
trend = up.groupby("year")[["reserves_ratio", "net_debt_ratio", "dsg_deficit_ratio", "social_care_share"]].median()
fig, axes = plt.subplots(1, 4, figsize=(13, 2.8))
for ax, c in zip(axes, trend.columns):
    ax.plot(trend.index, trend[c], marker="o", color="#2a78d6"); ax.set_title(LABELS[c], fontsize=9, loc="left")
    ax.set_xticks(trend.index[::2])
plt.tight_layout(); plt.show()
"""),
    md("""
COVID grants arrived in 2020-21 and were often spent the next year, so reserves jumped and then fell back below their
pre-pandemic level. Schools deficits have grown steadily. Any typology fitted in 2020-21 or 2021-22 would partly be
measuring the timing of COVID money. This is one reason the main fit uses 2022-23 (and why the back-test in notebook 04
on 2020-21 is weaker).
"""),
]

# ----------------------------------------------------------------------------- 02
N02 = [
    md("""
# 02. How many archetypes? Choosing k without looking at the outcome

The number of clusters is the main modelling decision. It is made here only from the shape of the data:
* silhouette;
* Calinski-Harabasz;
* Davies-Bouldin;
* gap statistic;
* Gaussian-mixture BIC;
* **bootstrap stability**: refit on resampled councils and check the same groups reappear.

The distress outcomes are not used.

**Preprocessing.** Financial ratios are skewed with extreme tails (Thurrock's gross debt is ten times its budget).
Each indicator is median-imputed, winsorised at its 1st and 99th percentiles, Yeo-Johnson transformed and
standardised. Notebook 04 shows what happens with plain standardisation: k-means spends a whole cluster on one council.
"""),
    SETUP,
    code("""
sel = pd.read_csv(T / "selection_upper.csv")
sel[["k", "silhouette", "calinski_harabasz", "davies_bouldin", "gap", "gap_se", "bic_gmm_diag",
     "bootstrap_ari", "mean_cluster_jaccard", "min_cluster_jaccard", "smallest_cluster"]]
"""),
    code("""display(Image(FIG / "model_selection.png"))"""),
    md("""
The criteria point the same way:
* **gap statistic:** among k >= 2, Tibshirani's rule (smallest k whose gap is within one standard error of the next) picks
  **k = 3**. With k = 1 included, the rule would choose a single cluster (learn/02 shows this);
* **Gaussian-mixture BIC** (diagonal covariance) is lowest at k = 3;
* **Davies-Bouldin** is lowest at k = 3;
* **stability:** bootstrap ARI (0.62) and every cluster's Jaccard (>= 0.72) are highest at k = 3. Above k = 4, clusters
  fall below Hennig's 0.6 "dissolving" threshold.

Silhouette prefers k = 2, and **all silhouettes are low (0.11-0.15)**. That is the honest headline: council finances
are a continuum, not well-separated islands. The archetypes are useful summaries of regions of that continuum, not
natural kinds. This is why the project also builds a continuous *fragility index* (notebook 04).

## What the space looks like: PCA
"""),
    code("""
var = pd.read_csv(T / "pca_variance_upper.csv")
load = pd.read_csv(T / "pca_loadings_upper.csv", index_col=0); load.index = [LABELS[i] for i in load.index]
print("variance explained:", (var.explained.head(5) * 100).round(1).tolist(), "%")
load.round(2)
"""),
    md("""
No single direction dominates: the first two components carry 42% of the variance.
* **PC1** is a *reserves trajectory* axis: high and rising reserves against heavy drawdown and fast social-care growth.
* **PC2** is a *leverage* axis: net debt and debt service against council-tax reliance.

These are the two dimensions the archetypes separate on.
"""),
]

# ----------------------------------------------------------------------------- 03
N03 = [
    md("""
# 03. The three archetypes: who is in them and what defines them

k-means with k = 3 (500 restarts) on the 11 transformed indicators for 150 upper-tier councils in 2022-23.
Names were given after reading the centroids.
"""),
    SETUP,
    code("""
ref = pd.read_parquet(T / "reference_upper.parquet")
display(Image(FIG / "archetype_profiles.png"))
med = pd.read_csv(T / "profile_median_upper.csv", index_col=0)
med.index = [LABELS.get(i, i) for i in med.index]
med.round(3)
"""),
    md("""
| Archetype | Councils | Typical member | What it looks like |
|---|---|---|---|
| **Running down reserves** | 71 | metropolitan districts, cities and unitaries | Reserves a third of a year's spending and falling; using 12% of the budget from reserves in a single year; fastest social-care growth; least able to raise council tax |
| **Big balance sheet** | 31 | London boroughs and northern cities | High reserves *and* high borrowing (net debt about 2 years of spending); debt service 18% of the budget; big fee income |
| **Low-debt, tax-funded** | 48 | 22 of the 24 shire counties and affluent unitaries | Little debt, three quarters of spending paid by council tax, rising reserves, but the largest schools (SEND) deficits |
"""),
    code("""
pd.read_csv(T / "archetype_by_type_upper.csv", index_col=0)
"""),
    code("""
for a, g in ref.groupby("archetype"):
    print(f"{a} ({len(g)}):", ", ".join(sorted(g.name.str.replace(" UA", "").str.replace(" CC", " CC"))), "\\n")
"""),
    md("""
## Do other algorithms find the same groups?

Agreement with k-means, measured by the adjusted Rand index (ARI):
* **Spectral clustering** recovers it reasonably well (ARI 0.57).
* **Ward linkage** agrees partly (0.35).
* **Average linkage** collapses into one giant cluster plus singletons.
* **A diagonal Gaussian mixture** prefers a different split (0.11). It models variance differences, such as
  "unusually spread on debt", rather than mean differences.

Low cross-method agreement is what a continuum looks like.
"""),
    code("""pd.read_csv(T / "method_agreement_upper.csv", index_col=0).round(2)"""),
    code("""pd.read_csv(T / "stability_upper.csv")"""),
    md("""
Every archetype's bootstrap Jaccard is above 0.72: when councils are resampled, each group reappears with more than 70% of the same members.

## Density-based clustering (HDBSCAN)

HDBSCAN looks for dense regions separated by sparse ones. In the raw 11 dimensions it labels **every** council as noise:
with 150 points in 11 dimensions, distances concentrate and nothing is dense. Run on a 5-dimensional UMAP embedding,
it finds 2-8 clusters depending on `min_cluster_size`, with 16-40% of councils left as noise.
"""),
    code("""pd.read_csv(T / "hdbscan_upper.csv")"""),
    md("""
## Explaining the clusters

**1. A surrogate decision tree** of depth 3 reproduces 88% of the k-means assignments from raw ratios. That gives
rules a finance officer can apply by hand.
"""),
    code("""print((T / "surrogate_tree_upper.txt").read_text())"""),
    md("""
**2. SHAP on a boosted classifier** trained to predict the archetype. Mean |SHAP| for members of each archetype shows which
indicators place a council there.
"""),
    code("""
imp = pd.read_csv(T / "shap_by_archetype_upper.csv", index_col=0); imp.index = [LABELS[i] for i in imp.index]
ax = imp.plot.barh(figsize=(8, 5), color=["#2a78d6", "#1baf7a", "#eb6834"], width=0.75)
ax.set_xlabel("mean |SHAP| (log-odds) for members"); ax.invert_yaxis(); plt.tight_layout(); plt.show()
"""),
    md("""
* **Running down reserves:** membership is driven by **reserve drawdown and the 3-year fall in reserves**.
* **Big balance sheet:** membership comes from **debt service** and **reserves level**.
* **Low-debt, tax-funded:** membership comes from **council tax reliance** and **low debt**.
"""),
]

# ----------------------------------------------------------------------------- 04
N04 = [
    md("""
# 04. Did the archetypes see it coming?

The archetypes were fitted on 2022-23 accounts without the distress outcomes. Now the outcomes come back.
* **Already distressed (11):** EFS agreed by spring 2023 or a s114 notice before April 2023 (Croydon, Slough, Thurrock, ...).
  They are excluded from the test, since the accounts already reflect their rescue.
* **New distress (33 of 139):** first EFS decision from February 2024 onwards (support for 2024-25 to 2026-27), or a
  s114 notice from April 2023 (Woking, Birmingham). Successor unitaries pass outcomes back to their predecessor county
  (Somerset to Somerset CC).
"""),
    SETUP,
    code("""
display(Image(FIG / "validation.png"))
pd.read_csv(T / "validation_upper.csv")
"""),
    md("""
* **Running down reserves:** a third (32%) of these councils later needed a bailout, twice the rate elsewhere (odds ratio 2.5, Fisher p = 0.03).
* **Low-debt, tax-funded:** half the rate elsewhere (12%, p = 0.04). Its six cases are counties and unitaries pushed over by
  social care and schools deficits: Norfolk, Worcestershire, East Sussex, Somerset, Cheshire East and Hillingdon.
* **Big balance sheet:** in the middle (23%), but it contains **Birmingham**, the largest failure.

## A continuous score

Clusters throw away position *within* a cluster. The **fragility index** projects each council onto the line from the
Low-debt centre to the Running-down centre: 0 = typical Low-debt, 1 = typical Running-down. It is still unsupervised.
"""),
    code("""
display(Image(FIG / "score_auc.png"))
pd.read_csv(T / "score_auc_upper.csv")
"""),
    md("""
Three things stand out:
1. **The unsupervised fragility index (AUC 0.71) ranks later distress as well as a logistic regression trained on the
   outcome itself** (0.72, cross-validated). The typology captures almost all of the signal in these 11 indicators.
2. **It does not beat the simplest ratio.** Low usable reserves alone also scores 0.71: the headline indicator in CIPFA's index
   is hard to improve on. The clustering adds *description* (three different routes into trouble), not extra ranking power.
3. **Not every unsupervised score works.**
   * The isolation-forest anomaly score and the Gaussian-mixture posterior are close to chance. Being *unusual* is not the
     same as being *fragile*: many unusual councils are unusually rich.
   * The yes/no cluster label (0.61) loses information against the continuous index.

Confidence intervals are wide (33 events): a difference of less than about 0.1 AUC is not distinguishable.
"""),
    code("""pd.read_csv(T / "fragility_quintiles_upper.csv")"""),
    md("""
Half the councils in the most fragile fifth later needed a bailout, against one in fourteen in the least fragile fifth.

## Back-test: the same pipeline on 2020-21
"""),
    code("""
display(pd.read_csv(T / "validation_backtest.csv"))
display(pd.read_csv(T / "score_auc_backtest.csv"))
pd.read_csv(T / "backtest_agreement.csv")
"""),
    md("""
Fitted on 2020-21 accounts, the archetypes barely separate later distress. Rates are 27%, 30% and 19%, and the
fragility index scores an AUC of only 0.56. Reserves alone still manage 0.64. Two reasons:
1. **COVID money.** In 2020-21 reserves were swollen by emergency grants that councils had not yet spent. The "reserves" axis
   then measured grant timing, not resilience: almost no council looked like it was running down reserves (3% on the
   frozen 2022-23 scale, see notebook 05).
2. **A longer, noisier horizon.** Outcomes span 2022-2027.

The lesson for anyone building such a tool: **refit when the accounting environment changes, and check the reference
year is not distorted by one-off flows.**

## Robustness
"""),
    code("""pd.read_csv(T / "robustness_upper.csv").round(3)"""),
    md("""
* **Scaling matters most.** With plain z-scores or robust scaling, k-means gives one cluster to a single outlier council
  (fragile cluster size 1). Yeo-Johnson and rank scaling both recover the main structure (ARI 0.77 for rank).
* **Dropping any one indicator** keeps the fragile cluster at 28-37% distress against 9-17% in the safest cluster.
  The finding does not hinge on one ratio. Agreement with the main partition stays at ARI 0.61-0.92.
* **Random restarts:** 3 of 4 seeds give essentially the same partition (ARI >= 0.96). The fourth (ARI 0.82) moves a few
  border councils, as expected near cluster boundaries in a continuum.
* **Finer partitions.** At k = 5-6 (shown for interest; criteria favour k = 3), a sub-group of about 40 councils
  appears with a 45% later-distress rate. This is the sharpest corner of "Running down reserves". Choosing k because it
  gives the best separation would use the outcome, so it is reported, not adopted.
"""),
]

# ----------------------------------------------------------------------------- 05
N05 = [
    md("""
# 05. Movement between archetypes, a current watchlist, and the districts

The 2022-23 preprocessing and centroids are **frozen** and every other year is placed on the same scale, so a council
moving archetype means its finances changed, not that the scale moved.
"""),
    SETUP,
    code("""
display(Image(FIG / "archetype_share_by_year.png"))
pd.read_csv(T / "archetype_share_by_year_upper.csv", index_col=0).round(3)
"""),
    md("""
In 2020-21, flush with COVID grants, only 3% of upper-tier councils looked like *Running down reserves*. By 2024-25 two
thirds did. The *Big balance sheet* group shrank from 38% to 8% as reserves were used up. 2025-26 is provisional (not
all councils have filed), but shows some councils rebuilding reserves, helped by the first multi-year settlement and EFS itself.
"""),
    code("""pd.read_csv(T / "transitions_upper.csv", index_col=0)"""),
    md("""
From 2022-23 to 2025-26:
* **Big balance sheet:** 19 of its 30 councils with 2025-26 accounts moved into Running down reserves.
* **Low-debt, tax-funded:** 17 of 46 did the same.
* **Running down reserves:** 23 of its 67 recovered to Low-debt.

## Watchlist, 2025-26

Councils ranked by the fragility index on their latest (provisional) accounts. **This is a screening list, not a
prediction of failure**: it is built from published returns that may be revised, and it cannot see local plans,
asset sales or the 2026-27 settlement.
"""),
    code("""
lat = pd.read_csv(T / "latest_year_upper.csv")
cols = ["name", "archetype", "fragility_index", "reserves_ratio", "reserve_drawdown", "net_debt_ratio",
        "dsg_deficit_ratio", "social_care_growth_3y", "efs_years"]
print("Top 25 by fragility index; efs_years shows any support already agreed")
lat[cols].head(25).round(2)
"""),
    code("""
top = lat.head(30)
print(f"Of the 30 most fragile councils in 2025-26, {top.ever_efs_or_s114.sum()} have already had EFS or a s114 notice;")
print("not yet:", ", ".join(top[~top.ever_efs_or_s114].name))
"""),
    md("""
## Shire districts

Districts collect council tax and run housing, planning and waste, but not social care or schools. Their balance
sheets range from debt-free to borrowing 90 times their budget for commercial property. They are clustered separately
with their own indicators.

Model selection is less clear-cut here:
* gap and stability prefer k = 2 ("indebted" against "not indebted");
* BIC prefers 6.

The most stable k in the 3-6 range is 4, which is used.
"""),
    code("""
display(Image(FIG / "district_map.png"))
pd.read_csv(T / "profile_median_district.csv", index_col=0).round(2)
"""),
    code("""
dr = pd.read_parquet(T / "reference_district.parquet")
display(pd.read_csv(T / "validation_district.csv"))
for a, g in dr.groupby("archetype"):
    print(f"{a} ({len(g)}):", ", ".join(sorted(g.name))[:600], "\\n")
"""),
    md("""
* **Property investors (8):** big borrowers (gross debt about 23 times budget) who also hold large reserves and investments.
  Most are in Surrey and Hampshire: Runnymede, Eastleigh, Waverley, Surrey Heath, Guildford, Fareham.
* **Indebted (51):** all three districts with new distress are here: **Woking** (debt about 92 times its budget),
  **Worthing** and **Gloucester**. That is 3 of 51, against 0 of 128 in the other groups (Fisher p = 0.02).
* **Thin reserves, little debt (72):** includes the two earlier EFS cases, Eastbourne and Copeland. Their trouble came from
  temporary accommodation and a small tax base rather than borrowing.
* **Cash-rich, debt-free (50).**

With only five distress events among 181 districts, this part is mainly descriptive.
"""),
]

ALL = {"01": ("01_data_and_indicators.ipynb", N01), "02": ("02_choosing_k.ipynb", N02),
       "03": ("03_archetypes.ipynb", N03), "04": ("04_did_they_see_it_coming.ipynb", N04),
       "05": ("05_movement_watchlist_districts.ipynb", N05)}

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        name, cells = ALL[k]
        write_and_run(cells, NB / name)
