# Validation report: council financial-resilience archetypes

This report covers:
1. data checks;
2. internal validity (stability, method agreement);
3. external validity against later bailouts, including a back-test;
4. robustness;
5. known weaknesses.

All tables are in `outputs/tables/`.

## 1. Data checks (`data_checks.csv`, 26 of 26 pass)

* **Revenue outturn:** for 2022-23 and 2024-25, the sum of councils in each class (unitary, district, metropolitan,
  London, county) matches MHCLG's own class-total rows for net revenue expenditure and earmarked reserves within 0.5%.
  The one exception is 2024-25 unitaries: Cumberland did not file, and MHCLG's total includes its estimate.
* **Coverage:** all 150 upper-tier councils in 2022-23 have both revenue and capital (debt) data.
* **EFS parsing:** the number of councils agreed per year matches the counts stated in the GOV.UK page text (7 in 2020-21,
  8 in 2023-24, 30 in 2025-26).
* **Section 114 list:** every s114 council is matched to a panel council by ONS code.
* **Unit tests (`tests/test_core.py`):**
  * indicator arithmetic on a toy council;
  * name matching across MHCLG spellings;
  * frozen preprocessing;
  * label alignment;
  * gap statistic and stability on synthetic blobs;
  * outcome windows;
  * consistency of the saved archetype names with their medians.

## 2. Internal validity

| Check | Result |
|---|---|
| Silhouette, k = 3 | 0.133 (low: a continuum, not separated groups) |
| Councils with negative silhouette | 4 of 150 |
| Bootstrap stability (Hennig Jaccard, 200 resamples) | Running down reserves 0.77, Big balance sheet 0.75, Low-debt 0.72 (all above the 0.6 "dissolving" line) |
| Restarts | 3 of 4 seeds give ARI >= 0.96 with the main partition; one gives 0.82 |
| Agreement with other methods (ARI) | spectral 0.57, Ward 0.35, diagonal GMM 0.11, average linkage 0.01 |
| Surrogate tree fidelity (depth 3) | 88% |

**Interpretation:**
* The k-means partition is reproducible under resampling and restarts, and similar to spectral and Ward clustering.
* It is not the only reasonable partition: the GMM, for example, groups councils by variance.
* Users should treat archetype boundaries as soft and use the fragility index for borderline councils.

## 3. External validity: later distress

**Design.**
* The clusters were fitted on 2022-23 accounts.
* *Already distressed* (11, excluded) means EFS agreed in decisions up to spring 2023 or a s114 notice before April 2023.
* *New distress* (33 of 139) means a first EFS decision from February 2024 (support for 2024-25 onwards) or a s114 notice
  from April 2023.
* Nothing about distress was used to fit, choose or name clusters.

### By archetype (`validation_upper.csv`)

| Archetype | At risk | New distress | Rate | Rate elsewhere | Odds ratio | Fisher p |
|---|---|---|---|---|---|---|
| Running down reserves | 65 | 21 | 32% | 16% | 2.47 | 0.030 |
| Big balance sheet | 26 | 6 | 23% | 24% | 0.96 | 1.000 |
| Low-debt, tax-funded | 48 | 6 | 12% | 30% | 0.34 | 0.035 |

**By method** (`validation_by_method_upper.csv`), the fragile cluster's rate against the rest:
* spectral 32% vs 18% (p = 0.10);
* Ward 29% vs 21%;
* GMM 27% vs 22%.

The k-means partition separates outcomes most clearly. Comparing methods by outcome is reported, not used to choose.

### Continuous scores (`score_auc_upper.csv`; 95% bootstrap intervals)

| Score | Type | AUC |
|---|---|---|
| Logistic regression on the 11 indicators, trained on the outcome (5-fold CV x 20) | supervised ceiling | 0.72 (0.62-0.81) |
| Low usable reserves alone | single ratio | 0.71 (0.60-0.80) |
| **Fragility index** | unsupervised | **0.71 (0.59-0.81)** |
| First principal component | unsupervised | 0.68 (0.57-0.79) |
| High net debt alone | single ratio | 0.66 (0.56-0.76) |
| In the fragile cluster (yes/no) | unsupervised | 0.61 (0.51-0.71) |
| Isolation-forest anomaly score | unsupervised | 0.56 (0.44-0.66) |
| GMM probability of the fragile component | unsupervised | 0.53 (0.43-0.64) |

By fifth of the fragility index, the later-distress rate rises from 7% to 21%, 15%, 25% and **50%**.

**Interpretation:**
* The unsupervised index captures about all the signal a supervised model finds in these indicators.
* Reserves alone are as good a ranking.
* Anomaly scores fail because unusual is not the same as fragile: many outliers are unusually rich.

### Back-test on 2020-21 (`validation_backtest.csv`, `score_auc_backtest.csv`)

Same pipeline, fitted on 2020-21 and scored against distress first seen from 2022-23 onwards:
* 37 events among 142 at risk;
* model-selection criteria on that year favoured k = 2. k = 3 was kept for comparability;
* archetype rates 27% / 30% / 19%, none significant;
* fragility index AUC 0.56 (0.45-0.67), reserves alone 0.64 (0.52-0.75).

**Interpretation.** COVID emergency grants inflated 2020-21 reserves: on the frozen scale only 3% of councils sat in
*Running down reserves* that year, against 48% in 2022-23. Reserves then measured grant timing rather than resilience.
The method is sensitive to the reference year, and should not be fitted on years distorted by one-off flows.

## 4. Robustness (`robustness_upper.csv`)

| Variant | ARI with main | Fragile cluster rate | Safest cluster rate |
|---|---|---|---|
| Main (re-run, 200 restarts) | 0.97 | 31% | 13% |
| Standard z-scores / robust scaling | 0.35 / 0.34 | one-council cluster | – |
| Rank scaling | 0.77 | 31% | 12% |
| Drop any one indicator (11 variants) | 0.61-0.92 | 28-37% | 9-17% |
| Add gross debt and investments | 0.57 | 36% | 8% |
| Add housing share | 0.70 | 32% | 14% |
| k = 5 / 6 (exploratory only) | 0.40 / 0.35 | 45% / 45% (cluster of 36 / 40) | 7% / 0% |

The direction of the result does not depend on any single indicator or on the transform, as long as skewness is handled.
Finer partitions sharpen the gradient. Adopting them would mean choosing k by the outcome, so they are not used.

## 5. Districts (`validation_district.csv`)

There were five distress events among 181 districts: two prior (Eastbourne, Copeland) and three new (Woking, Worthing,
Gloucester). All three new cases fall in the **Indebted** group: 3 of 51 against 0 of 128 elsewhere (Fisher p = 0.02).
With so few events this is descriptive only.

## 6. Known weaknesses and monitoring

1. **Outcome validity:** EFS is a negotiated decision. Some financially fragile councils avoid it (for example through asset
   sales), and some councils obtain it partly for one-off reasons (Lambeth's 2025-26 support is for its Housing Revenue Account).
2. **Provisional data:** 2025-26 returns are incomplete (148 upper-tier councils have filed; Dudley and Sandwell are among those missing) and subject to revision. The
   watchlist should be refreshed when MHCLG publishes final figures.
3. **Hidden exposures:** commercial property and companies held off balance sheet (Thurrock's solar investments, Woking's
   regeneration companies) are only partly visible in these returns.
4. **Recommended monitoring:**
   * re-run each September when MHCLG updates the outturn data set;
   * track the share of councils in each archetype on the frozen scale;
   * refit the reference year when the median reserves ratio moves by more than 0.1 in a year (it rose by 0.18 in 2020-21).
