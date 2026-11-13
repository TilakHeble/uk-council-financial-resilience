# Which councils are heading for financial trouble?

*Executive summary. Details in the [model development document](model_development_document.md) and
[validation report](validation_report.md).*

## The question

English councils are running out of money:
* since 2018, seven councils have issued section 114 notices, which effectively declare that the budget cannot be balanced;
* 30 councils needed **Exceptional Financial Support** (EFS) for 2025-26, permission to borrow or sell assets to pay
  day-to-day costs.

Government, auditors, lenders and the councils themselves would like to know **which kinds of finances lead to trouble**
before the bailout request arrives. Bailout lists are short, late and political. Can councils' own published accounts,
grouped without any knowledge of who was rescued, show who was heading for trouble?

## How it was tested

* **Data:** every English council's revenue and capital outturn returns from 2017-18 to 2025-26 (MHCLG), giving 2,962 council-years.
  Eleven indicators were fixed in advance from CIPFA's Financial Resilience Index:
  * reserves: level, change and use;
  * schools (SEND) deficits;
  * debt and debt service;
  * social care: share and growth;
  * council tax and fee self-reliance.
* **Clustering:**
  * k-means on the 150 upper-tier councils (those responsible for social care) using 2022-23 accounts, published before
    the wave of bailouts in 2024-26;
  * the number of groups chosen from the data alone (gap statistic, mixture-model BIC, bootstrap stability);
  * compared with Ward, spectral, Gaussian-mixture and HDBSCAN clustering;
  * explained with a surrogate decision tree and SHAP.
* **Outside test:** the EFS decisions and s114 notices were never used to build or choose anything. Councils already rescued
  by spring 2023 were set aside (11). For the other 139, did they later need EFS or issue a s114 notice? 33 did.

## The answer

| Archetype (2022-23) | Councils | Typical member | Later bailout or s114 |
|---|---|---|---|
| **Running down reserves** | 71 | cities, metropolitan districts, unitaries | **32%** (21 of 65) |
| **Big balance sheet** | 31 | London boroughs, big northern cities | 23% (6 of 26) |
| **Low-debt, tax-funded** | 48 | shire counties, affluent unitaries | 12% (6 of 48) |

**Six findings:**

1. **The warning sign was the trajectory, not the level.** The most at-risk archetype was defined by reserves falling
   over three years and by using 12% of the budget from reserves in a single year, alongside the fastest social-care growth.
   Its councils were twice as likely to need a bailout as the rest (odds ratio 2.5, p = 0.03).
2. **A score built without the answers matches one trained on them.** A *fragility index* measures where a council sits
   between the safest and riskiest archetype centres. It ranks later distress with an AUC of 0.71, the same as a logistic
   regression trained on the outcomes (0.72). **Half** the councils in its most fragile fifth later needed a bailout,
   against **7%** in the least fragile fifth.
3. **But it does not beat the simplest ratio.** Usable reserves divided by spending alone also scores 0.71. The archetypes
   add explanation (three different routes into trouble), not extra ranking power.
4. **There are three routes into trouble:**
   * running down reserves to fund social care (Bradford, Southampton, Stoke-on-Trent);
   * a big balance sheet that hides a large liability (Birmingham's equal pay);
   * low-debt counties tipped over by social care and schools deficits (Norfolk, Worcestershire, East Sussex, Somerset).
5. **The whole sector drifted towards fragility.** On the 2022-23 scale, 3% of councils looked like *Running down reserves*
   in 2020-21, when COVID grants were still in the bank. By 2024-25 two-thirds did.
6. **Indebted districts are where district trouble came from.** All three districts with new distress (Woking, Worthing,
   Gloucester) were in the "Indebted" group of 51, against none of the other 128.

## How much to trust it

* **Council finances are a continuum, not islands.** The silhouette score is 0.13 (low). Over k >= 2 the criteria agree on
  three groups, but with k = 1 allowed, the gap statistic would not split the data at all. The archetypes are useful
  summaries; the continuous index is the better tool for ranking.
* **Stable:** each archetype reappears with about 72-77% of the same members when councils are resampled. The distress
  gradient survives dropping any single indicator (28-37% in the riskiest group against 9-17% in the safest).
* **Time-sensitive:** fitted on 2020-21 accounts, inflated by COVID grants, the same method barely separated later
  distress (AUC 0.56). Refit when one-off flows distort the reference year.
* **Small numbers:** 33 events. The AUC's 95% interval is 0.59-0.81.
* **Associations, not causes.** The accounts cannot see governance failures, local politics or decisions not yet taken.

## Recommendations

1. **Use the trajectory of reserves, not just their level.** Three-year change and in-year drawdown separate the riskiest
   group better than the stock of reserves.
2. **Track councils on a frozen scale.** Refitting every year hides a sector-wide slide. Hold the 2022-23 centres fixed and
   watch movement towards the *Running down reserves* centre.
3. **Screen with the fragility index; diagnose with the archetype.** The index ranks; the archetype says which route
   (social care, leverage, or schools deficits) a council is exposed to.
4. **2025-26 watchlist.** On provisional accounts, the most fragile councils without EFS so far include:
   * London: Westminster, Southwark, Barking & Dagenham, Tower Hamlets, Hounslow, Brent;
   * the North and Midlands: South Tyneside, Blackpool, Manchester, Hull, Bury, North Tyneside, Darlington, Leeds;
   * elsewhere: Southend-on-Sea, Reading, Cornwall, Telford & Wrekin.

   This is a screening list for a closer look, not a forecast of failure.

*Data: MHCLG Revenue Outturn multi-year data set and Capital Outturn Returns 2017-18 to 2025-26; MHCLG Exceptional
Financial Support decisions 2020-21 to 2026-27; English Indices of Deprivation 2025. Open Government Licence v3.0.*
