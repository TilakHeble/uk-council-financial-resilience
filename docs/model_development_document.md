# Model development document: council financial-resilience archetypes

| | |
|---|---|
| **Purpose** | Group English councils into financial-resilience archetypes from published accounts, and provide a continuous fragility index for screening |
| **Model type** | Unsupervised: k-means (k = 3) on 11 transformed ratios; projection index between cluster centres |
| **Population** | 150 upper-tier councils (unitary, metropolitan, London boroughs, shire counties) and 181 shire districts, analysed separately |
| **Reference year** | 2022-23 (financial year ending March 2023) |
| **Code** | `src/council_resilience/` (`download`, `build`, `clustering`, `experiments`) |
| **Outcome used for validation only** | Exceptional Financial Support decisions (2020-21 to 2026-27) and section 114 notices (2018-2023) |

## 1. Business problem

Section 114 notices and Exceptional Financial Support (EFS) are the end points of council financial failure. EFS is a
"capitalisation direction" letting a council fund revenue costs by borrowing or asset sales. Both arrive late. Existing
early-warning tools are:
* CIPFA's Financial Resilience Index, which ranks councils indicator by indicator;
* auditors' going-concern reviews, council by council.

This project asks whether councils' finances fall into recognisable *types*, and whether those types, found without any
knowledge of who failed, anticipated who would.

Clustering suits the question because:
1. **Labels are few and biased.** About 50 councils have needed EFS, and approval depends on politics and negotiation as
   much as on finances. A supervised model would learn the approval process.
2. **Types explain routes.** "Low reserves" says how much risk; an archetype says which mechanism.
3. **It works every year for every council**, including years with no bailouts.

## 2. Data

| Source | Content | Notes |
|---|---|---|
| MHCLG *Revenue Outturn multi-year data set* (v4.1, September 2026) | 2,586 data items per council-year, 2017-18 to 2025-26 | Only `status == "submitted"` rows; 2025-26 is provisional (36 authorities not yet submitted) |
| MHCLG *Capital Outturn Return* section C, one file per year | Gross and net debt, investments, capital financing requirement at 31 March | Columns found by pattern because headers changed in 2020-21 and 2023-24 |
| GOV.UK *Exceptional Financial Support* pages, 2020-21 to 2026-27 | Council, amount, withdrawn requests | Parsed from the Content API's HTML tables; police and combined authorities dropped |
| Section 114 notices | 10 notices at 7 councils, 2018-2023 | Compiled from council and press sources (`data/reference/s114_notices.csv`); Northumberland's 2020 governance notice is excluded |
| English Indices of Deprivation 2025 | Average IMD score by upper-tier and lower-tier authority | Context only, not a clustering input |

**Exclusions:**
* City of London and Isles of Scilly: their finances have no comparators;
* police, fire, national park, waste and combined authorities.

**Reorganisations:**
* Successor unitaries pass their EFS history back to the predecessor county: Cumberland and Westmorland & Furness to
  Cumbria CC; Somerset to Somerset CC; North Yorkshire to North Yorkshire CC; North and West Northamptonshire to
  Northamptonshire CC; Buckinghamshire to Buckinghamshire CC.
* This lets distress after reorganisation be traced back to the pre-reorganisation finances.

## 3. Indicators

All money is a ratio to **net revenue expenditure** (NRE). The list follows CIPFA's Financial Resilience Index and was fixed
before any outcome was examined.

| Indicator | Definition | CIPFA analogue |
|---|---|---|
| Usable reserves ratio | (unallocated + earmarked reserves, COVID-timing-adjusted where MHCLG provides it) / NRE | Level of reserves |
| Unallocated reserves ratio | unallocated reserves / NRE | Unallocated reserves |
| Change in reserves, 3 years | reserves ratio (t) - reserves ratio (t-3) | Change in reserves |
| Reserve drawdown | net appropriations from reserves in the year / NRE | Reserves sustainability |
| Schools (SEND) deficit | accumulated negative DSG balance (statutory override account from 2022-23) / NRE | (not in CIPFA index) |
| Net debt ratio | (gross external debt - investments) / NRE | Gross external debt |
| Debt service ratio | (interest payable + minimum revenue provision) / NRE | Interest payable / NRE |
| Social care share | (adult + children's social care net spend) / net service spend | Social care ratio |
| Social care growth, 3 years | growth in social care net spend over three years | Growth above baseline |
| Council tax ratio | council tax requirement / NRE | Council tax requirement / NRE |
| Fees and charges ratio | sales, fees and charges / gross service spend | Fees and charges to service expenditure |

Districts use a separate set (no social care or schools). They add the investments ratio, housing share and NRE growth.

## 4. Preprocessing

1. Median imputation, which affects 0.4% of values: mostly 3-year changes for the 3 councils created in 2019-21.
2. Winsorisation at the 1st and 99th percentiles.
3. Yeo-Johnson power transform with standardisation.
4. Clip to [-4, 4].

The parameters are fitted on the 2022-23 upper-tier councils and **frozen**, so other years are placed on the same scale.

**Why not plain z-scores?** Reserve drawdown has skewness 5.4 and reserves 2.3. With z-scores or robust scaling,
k-means gives an entire cluster to one council (robustness table). Rank scaling reproduces the main structure (ARI 0.77).

## 5. Choosing the number of clusters

Model selection used only the indicators (`outputs/tables/selection_upper.csv`):

| k | Silhouette | Gap | GMM BIC (diag) | Bootstrap ARI | Min cluster Jaccard |
|---|---|---|---|---|---|
| 2 | **0.148** | 0.831 | 4,746 | 0.51 | 0.67 |
| **3** | 0.133 | **0.857** | **4,134** | **0.62** | **0.72** |
| 4 | 0.110 | 0.852 | 4,145 | 0.51 | 0.52 |
| 5 | 0.107 | 0.851 | 4,210 | 0.53 | 0.45 |
| 6 | 0.105 | 0.840 | 4,287 | 0.45 | 0.41 |

Most criteria agree on **k = 3**:
* the gap statistic, using Tibshirani's one-standard-error rule over k >= 2;
* the minimum BIC of a diagonal Gaussian mixture;
* the lowest Davies-Bouldin index;
* the highest bootstrap stability (Hennig cluster-wise Jaccard, 100 resamples).

Silhouette prefers 2.

**Caveat:**
* every silhouette is low (< 0.15);
* with k = 1 allowed, the gap rule prefers a single cluster.

The data are a continuum. The three archetypes are a stable, interpretable *partition* of it, not discovered natural
groups. This motivates the continuous fragility index (section 7).

## 6. Final model

k-means, k = 3, 500 restarts, seed 0, inertia 1,238. Names were assigned from centroids by a fixed rule:
* most fragile = lowest reserves + reserve change - drawdown;
* most leveraged of the rest = net debt + debt service.

| Archetype | n | Centre (standard deviations from average) | Medians |
|---|---|---|---|
| Running down reserves | 71 | reserves -0.57, 3-year change -0.63, drawdown +0.64, social care growth +0.40, council tax -0.41 | reserves 33% of NRE, drawdown 12%, net debt 1.5x |
| Big balance sheet | 31 | reserves +0.98, debt service +1.17, net debt +0.64, fees +0.67, social care growth -0.85 | reserves 71%, net debt 2.1x, debt service 18% |
| Low-debt, tax-funded | 48 | council tax +0.75, net debt -0.73, debt service -0.74, DSG deficit +0.37 | council tax 78% of NRE, net debt 0.3x, DSG deficit 4.3% |

Membership by council type:
* **Running down reserves:** 27 of 36 metropolitan districts and 33 of 58 unitaries;
* **Low-debt, tax-funded:** 22 of 24 shire counties;
* **Big balance sheet:** 15 of 32 London boroughs.

**Alternative methods** (adjusted Rand index with k-means):
* spectral clustering 0.57;
* Ward 0.35;
* diagonal GMM 0.11, which splits on variance rather than mean;
* average linkage 0.01, which collapses into one cluster.

**HDBSCAN** labels every council as noise in 11 dimensions. On a 5-d UMAP embedding it finds 2-8 clusters depending on
`min_cluster_size`, with 16-40% noise.

**Explanation:**
* a depth-3 surrogate tree reproduces 88% of assignments, with first split "reserves used this year above 8% of NRE";
* SHAP on a LightGBM surrogate shows membership of *Running down reserves* driven mainly by drawdown and reserve trajectory,
  *Big balance sheet* by debt service and reserves level, and *Low-debt* by council tax reliance and low debt.

## 7. Fragility index

Each council's transformed vector is projected onto the line from the *Low-debt, tax-funded* centre (0) to the
*Running down reserves* centre (1):

    fragility = (z - c_steady) · (c_fragile - c_steady) / ||c_fragile - c_steady||²

It is unsupervised (it uses only the cluster centres), continuous, and on the frozen scale comparable across years.

## 8. Back-test and tracking

* **Back-test:** the identical pipeline fitted on 2020-21 is scored against distress first seen from 2022-23 onwards.
* **Tracking:** all council-years from 2020-21 (the first with 3-year changes) are assigned with the frozen 2022-23
  model, giving `outputs/tables/archetypes_by_year_upper.parquet`, transition matrices and the latest-year watchlist.

## 9. Shire districts

There is no clear choice of k for districts:
* gap and stability prefer k = 2 (indebted / not);
* BIC prefers 6.

The most stable k in 3-6 by mean bootstrap Jaccard is **4**:
* **Property investors (8):** median gross debt 23x NRE with large reserves and investments, for example Runnymede and Eastleigh;
* **Indebted (51):** median net debt 7.9x, includes Woking and Spelthorne;
* **Thin reserves, little debt (72);**
* **Cash-rich, debt-free (50).**

## 10. Limitations

* **Outcomes are policy decisions.** EFS approval reflects negotiation, and some distressed councils manage without it.
  The outcome is an imperfect proxy for distress.
* **Accounting noise.** Returns are unaudited at submission, and 2025-26 is provisional. Earmarked-reserve definitions vary
  between councils, and some councils' commercial exposures sit in companies outside these returns.
* **Few events:** 33 upper-tier and 3 district events, so intervals are wide.
* **Not causal.** The archetypes describe associations in the accounts. They do not show that a policy lever would change outcomes.
* **Reference-year sensitivity.** COVID grant timing makes 2020-21 and 2021-22 poor reference years. Rerun the pipeline
  when a new year changes the accounting environment.

## 11. Reproduction

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m council_resilience.download      # ~30 MB from GOV.UK
PYTHONPATH=src python -m council_resilience.build         # panel + distress tables
PYTHONPATH=src python -m council_resilience.experiments   # ~3 minutes
python scripts/validate.py && python scripts/make_figures.py
```
