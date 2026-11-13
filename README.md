# Council financial resilience: which councils are heading for trouble?

[![tests](https://github.com/TilakHeble/uk-council-financial-resilience/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/uk-council-financial-resilience/actions/workflows/tests.yml)

**Live dashboard:** https://uk-council-financial-resilience.streamlit.app/

English councils are running out of money:
* seven councils have issued section 114 "bankruptcy" notices since 2018;
* 30 needed **Exceptional Financial Support** (EFS) for 2025-26, permission to borrow or sell assets to pay day-to-day costs.

This project clusters every English council's published accounts (2017-18 to 2025-26) into **financial-resilience
archetypes**, without ever showing the model who was bailed out. It then uses the later bailouts as an outside test:
did the archetypes found in 2022-23 see the 2024-26 wave coming?

![Archetypes](outputs/figures/archetype_map.png)

## Key results

| Archetype (150 upper-tier councils, 2022-23) | Councils | Later bailout or s114 |
|---|---|---|
| **Running down reserves**: thin and falling reserves, 12% of budget drawn from reserves in a year, fastest social-care growth | 71 | **32%** (21 of 65) |
| **Big balance sheet**: high reserves *and* high debt, mostly London and big cities | 31 | 23% (6 of 26) |
| **Low-debt, tax-funded**: mostly shire counties, little debt, three-quarters funded by council tax | 48 | 12% (6 of 48) |

* **Trajectory beats level.** The riskiest archetype is defined by *falling* reserves and heavy in-year drawdown. Its
  councils were twice as likely to need a bailout (odds ratio 2.5, p = 0.03).
* **Unsupervised ≈ supervised.** A *fragility index* (position between the safest and riskiest archetype centres) ranks
  later distress with AUC **0.71**. A logistic regression trained on the outcomes scores 0.72. Half of the most fragile fifth
  later needed a bailout, against 7% of the least fragile fifth.
* **But reserves alone do as well (0.71).** Clustering adds *explanation* (three routes into trouble), not ranking power.
* **The sector slid into fragility.** On a frozen 2022-23 scale, 3% of councils were "running down reserves" in 2020-21
  (COVID grants in the bank) and two-thirds by 2024-25.
* **Honest about structure:**
  * silhouette is 0.13, so council finances are a continuum;
  * k = 3 is chosen by the gap statistic, BIC and bootstrap stability, never by the outcome;
  * a 2020-21 back-test (COVID-distorted) barely works (AUC 0.56), and the reasons are explained.
* **Districts:** all three districts with new distress (Woking, Worthing, Gloucester) are in the "Indebted" group of
  51, against none of the other 128.

![Validation](outputs/figures/validation.png)

Read the [executive summary](docs/executive_summary.md), the [model development document](docs/model_development_document.md)
and the [validation report](docs/validation_report.md).

## What makes it different

* **An outside test for an unsupervised model.** Most clustering projects stop at a silhouette score. Here, held-back
  government bailout decisions (EFS 2020-21 to 2026-27, parsed from GOV.UK) and s114 notices test whether the clusters
  mean anything. The test uses proper time ordering, excludes councils already rescued, and compares against a supervised
  ceiling and single-ratio baselines.
* **Every clustering family, compared honestly:**
  * k-means;
  * Ward, average and single linkage;
  * Gaussian mixtures by BIC;
  * spectral clustering;
  * HDBSCAN, raw and on UMAP;
  * isolation-forest anomaly scores.

  The project also reports where methods disagree and why (a continuum, curse of dimensionality, variance-driven mixtures).
* **Model selection without the label:**
  * silhouette, Calinski-Harabasz, Davies-Bouldin;
  * gap statistic, including what happens at k = 1;
  * GMM BIC;
  * Hennig bootstrap Jaccard stability.
* **Tracking on a frozen scale.** Preprocessing and centroids are frozen at 2022-23, so movement between archetypes is real
  change. Refitting each year would hide the sector-wide slide (shown in `learn/04`).
* **Explainable:** a depth-3 surrogate tree (88% fidelity) gives rules a finance officer can apply, and SHAP explains each
  council's assignment.
* **Real public-sector data engineering:**
  * MHCLG's 2,586-column outturn file;
  * nine years of capital returns whose headers change between years;
  * HTML tables of bailout decisions;
  * council reorganisations mapped so a successor's bailout is traced to its predecessor's accounts;
  * data checks against MHCLG's own class totals.

## Repository

```
src/council_resilience/  download (GOV.UK Content API), build (panel + distress), clustering, experiments
scripts/                 figures, data checks, notebook builders
notebooks/               01-05: data -> choosing k -> archetypes -> did they see it coming? -> movement, watchlist, districts
learn/                   01-04: clustering from scratch to advanced practice
app/                     Streamlit dashboard: archetype map, council explorer, watchlist, validation
docs/                    executive summary, model development document, validation report
outputs/                 tables, figures, saved models
tests/                   unit tests
```

## Learn: clustering from first principles

[`learn/`](learn/README.md) teaches unsupervised learning on this data:
* **k-means from scratch:** Lloyd's algorithm, k-means++, local minima, and why scaling decides the answer;
* **choosing k:** silhouette and the gap statistic from scratch, bootstrap stability, external validation, and the trap of
  choosing k by the outcome;
* **beyond k-means:** linkage methods and the cophenetic correlation, EM for Gaussian mixtures from scratch, BIC, and
  density clustering with the curse of dimensionality;
* **seeing, explaining and tracking clusters:** PCA by SVD, t-SNE vs UMAP (good pictures, bad rulers), surrogate trees,
  SHAP, and frozen vs refitted scales.

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m council_resilience.download      # ~30 MB from GOV.UK
PYTHONPATH=src python -m council_resilience.build         # council-year panel and distress table
PYTHONPATH=src python -m council_resilience.experiments   # all clustering experiments (~3 min)
python scripts/validate.py && python scripts/make_figures.py
python scripts/build_notebooks.py && python scripts/build_learn.py
pytest
streamlit run app/streamlit_app.py
```

Raw downloads are not committed. `data/processed/` and `outputs/` are, so the notebooks, documents and dashboard run without them.

## Data

All sources are published under the Open Government Licence v3.0:
* Ministry of Housing, Communities and Local Government (MHCLG): *Local authority revenue expenditure and financing:
  Revenue Outturn multi-year data set* (2017-18 to 2025-26);
* MHCLG: *Capital Outturn Return* section C (prudential system information), 2017-18 to 2025-26;
* MHCLG: *Exceptional Financial Support for local authorities*, 2020-21 to 2026-27;
* MHCLG: *English Indices of Deprivation 2025*.

Section 114 notices are compiled from council announcements (`data/reference/s114_notices.csv`).

## Related projects

* [MOT failure risk](https://github.com/TilakHeble/uk-mot-failure-risk): gradient-boosted trees on 39 million MOT tests.
* [England river health](https://github.com/TilakHeble/england-river-health): tree-based models of what drives river ecological status.
* [Cancer drug response](https://github.com/TilakHeble/cancer-drug-response): regularised regression when genes outnumber samples.
* [UK GDP nowcast](https://github.com/TilakHeble/uk-gdp-nowcast): regularised regression in real time.
* [NHS readmission risk](https://github.com/TilakHeble/nhs-readmission-risk): logistic regression for 30-day emergency readmissions.
* [UK credit stress engine](https://github.com/TilakHeble/uk-credit-stress-engine): linear regression for bank credit losses.
