# Trends Across Loan Application Outcomes

**DATASCI 347: Machine Learning, Fall 2026, Final Project**

**Team:** Landon Minkow, Nathaniel Schrader, Aryn Xing, Lola Pawar

## Abstract

We use the 2016 HMDA records of 9.4 million mortgage applications that reached a lender decision (first-lien, owner-occupied, 1–4 family homes). We study which applications are approved and whether approval patterns differ by applicant demographics and geography.

On a stratified 200,000-application sample we compare linear classifiers (logit, LDA, ridge/lasso/elastic net) with tree-based models (pruned classification tree, bagging, random forest, gradient boosting, AdaBoost, XGBoost), all taken from DATASCI 347. XGBoost has the lowest test error, **19.0%**, against **19.8%** for the logit and **21.8%** for always predicting approval. Without credit data, though, every model misses most denials.

Holding income, loan size, loan-to-income, loan type and purpose, lender type, neighborhood and state fixed, Black and American Indian/Alaska Native applicants have about **half the odds of approval** of otherwise-similar White applicants (OR 0.54 and 0.49). A PCA plus k-means analysis finds the same 12–17 point Black–White denial gap *within* clusters of similar applicants. Loan purpose (refinancing), loan-to-income, lender type and state are the other strongest factors.

Following our instructor's suggestion after the presentation, we also compare prediction errors across groups. Both the logit and XGBoost predict that **13–17% of approved Black and American Indian applicants would be denied, against 1.6–2.6% of approved White applicants**. Removing race, sex and ethnicity from the features shrinks that gap to about 4–5 points for Black applicants but does not close it.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Setup](#2-setup)
3. [Results](#3-results)
4. [Discussion](#4-discussion)
5. [Conclusion](#5-conclusion)
6. [References](#6-references)
- [Repository Structure](#repository-structure)
- [How to Reproduce](#how-to-reproduce)
- [Timeline and Division of Work](#timeline-and-division-of-work)

---

## 1. Introduction

### 1.1 What is the problem?

**Research question:** Are there predictable biases or patterns behind which loans get approved in a year without major economic shocks (2016), and how do those findings compare to the loan market today?

Areas we explore:

- Potential bias tied to the demographics of the loan applicant
- Geographic trends in approval
- Predicting the outcome of a loan application from key inputs

### 1.2 Why is this problem interesting?

We chose 2016 because it reflects the mortgage market in a "stable" year:

- It falls well after the 2008 recession.
- It falls well before the pandemic.

The question is still relevant now: mortgage yields are at record highs and interest rates keep rising. Understanding what drove approvals in a stable year gives us a baseline for comparing against today's market.

The same analysis is useful outside this class:

- **Fair-lending audits.** HMDA exists so that regulators and the public can check whether lenders serve their communities and treat applicants equally. Regulators and researchers screen lenders with this kind of model: control for the loan and applicant features the file has, then look for remaining gaps by race, sex or ethnicity.
- **Lender risk models.** Lenders increasingly use machine-learning models to screen applications. Comparing a flexible model (XGBoost) with a logit, and checking errors group by group, shows whether a more accurate model treats some groups worse.
- **Policy.** Gaps that remain after controls, and differences between lender types and states, point regulators toward where closer review or outreach may be needed.

### 1.3 Proposed approach

| # | Approach | Purpose |
|---|----------|---------|
| 01 | EDA / Clustering | An exploratory look at variable distributions and at whether certain applicant profiles are associated with different approval rates |
| 02 | Logistic Regression (Logit) | Estimates how each applicant characteristic shifts the odds of approval for the binary outcome, which gives an interpretable baseline |
| 03 | Classification Tree, Random Forest & Boosting | Predicts the loan outcome category from demographic and geographic features, and captures interactions that logit misses |
| 04 | 2026 External Articles for Context | Compares the historical relationships with the current mortgage market, using qualitative sources to interpret our results. This part was presented separately by Lola Pawar and is not included in this repository |

### 1.4 Why this approach?

The best-known HMDA study is the Boston Fed study (Munnell et al., 1996). It added credit-history variables from loan files to the 1990 Boston HMDA data and found that Black and Hispanic applicants were still more likely to be denied after those controls. More recent work asks whether new lending technology changes this. Bartlett et al. (2022) find that both face-to-face and algorithmic lenders charge Latinx and African-American borrowers more, though algorithmic lenders discriminate less. Fuster et al. (2022) show that switching from a logit to a more flexible machine-learning model for default prediction raises predicted accuracy overall but can widen differences between racial groups.

Our approach differs in three ways:

- **Nationwide, in one stable year.** We use all 2016 applications that reached a decision, not one city, and a year well away from the 2008 crisis and the pandemic.
- **Many model types side by side.** We fit the full set of DATASCI 347 classifiers, from the logit and LDA to random forests and XGBoost, on the same split, so differences between them are not due to different samples.
- **Explanation and prediction together.** We read the logit's odds ratios and a PCA + k-means clustering for *who* gets denied, compare test errors for *how predictable* denial is, and check model errors group by group (§3.3).

Unlike the Boston Fed study, we have no credit data, so we cannot rule out that missing credit information explains part of the gaps (§1.5).

### 1.5 Key components and limitations

**Limitations:**

- Credit scores and related information are mostly missing from the dataset.
- Current (2026) census and mortgage data are not all published yet.
- Logistic regression misses interactions between features.
- Random forest / boosting: less interpretable than the logit (we rely on variable importance). Gini importance favors continuous variables. Run time limited us to tuning gradient boosting on a 60k-row subset.
- The 2016 public HMDA file has no credit score, debt-to-income ratio or property value, so all models miss most denials.
- All models show correlation, not causation.
- The classes are imbalanced: approvals outnumber denials.
- Our "correct" labels are the lenders' actual decisions. If those decisions were biased, a model that matches them well reproduces the bias, so low error is not the same as fairness (§3.3).
- With more time, we might survey homeowners for a broader perspective.

---

## 2. Setup

### 2.1 Dataset

**Source:** [Home Mortgage Disclosure Act (HMDA) Loan Application Register](https://www.consumerfinance.gov/data-research/hmda/), 2016 data. See [`data/README.md`](data/README.md) for download instructions.

| Statistic | Value |
|-----------|-------|
| Rows in the raw 2016 file | 16,332,987 |
| Rows in our subset (first-lien, owner-occupied, 1–4 family) | 11,656,020 |
| …that reached a lender decision (originated / approved / denied) | 9,434,423 |
| …originated loans only | 7,036,352 |
| Cleaned for modeling | 8,680,176 |
| Shared modeling sample (stratified on the target) | 200,000 |
| Columns (HMDA codes) per application | 45 (loan, applicant, location, lender, census tract) |
| Reporting lenders | 6,772 (banks, savings associations, credit unions, mortgage companies) |

**Target, Action Taken:** approved (originated or approved) vs. denied. We drop withdrawn applications, incomplete files, and purchased loans.

**Features:** mostly categorical codes, plus loan amount and income. Features of interest:

- Loan type and loan amount
- Loan purpose (purchase / home improvement / refinancing)
- Property type
- State and county codes (location)
- Applicant demographics (ethnicity, race, sex, income)
- Reasons for denial
- Population information for the property's census tract

**Class balance:** 78.3% of decided applications are approved (74.6% originated, 3.7% approved but not accepted) and 21.7% are denied.

**Missingness:** applicant income is missing for 7.5% of rows. Tract variables (income, minority share, MSA income) and state are each missing for under 0.5%. We drop those rows (see `data/README.md`).

**Raw denial rates (all 8.68M cleaned applications; charts and more groups in `notebooks/01_eda.ipynb`):**

| Group | Denial rate |
|---|---|
| American Indian/Alaska Native | 36.1% |
| Black or African American | 35.9% |
| Race not provided | 28.9% |
| Native Hawaiian/Pacific Islander | 28.6% |
| White | 19.6% |
| Asian | 18.5% |
| Female / Male primary applicant | 23.0% / 20.7% |
| Refinancing / Home improvement / Home purchase | 31.6% / 24.1% / 10.9% |
| Non-bank mortgage companies (HUD) vs. FDIC-supervised banks | 25.7% vs. 11.5% |

In the preliminary 3,000-row sample, some applicant/co-applicant race pairs showed 100% denial rates. On the full data those pairs are denied 19.5% (Black + White, 21,933 applications) and 32.5% (AIAN + AIAN, 7,899 applications) of the time.

### 2.2 Experimental setup

Every method comes from the DATASCI 347 lectures:

| Model | Lecture | Tuning (chosen by) |
|---|---|---|
| Logit (statsmodels) with odds ratios and 95% CIs | 03 | n/a |
| Bootstrap standard errors of the logit coefficients (B = 100) | 08 | n/a |
| LDA | 04–05 | n/a |
| Ridge / lasso / elastic-net logit | 09–10 | α ∈ {0 (ridge), 0.5 (elastic net), 1 (lasso)}, 11 values of λ; 5-fold CV + one-SE rule |
| Classification tree (Gini splits, min 6 per leaf) | 11–12 | cost-complexity α, 10-fold CV + one-SE rule |
| Bagging | 13 | B by OOB error (300 trees) |
| Random forest | 14 | m ∈ {3, 8, 16, 39, 79} by OOB error |
| Gradient boosting | 14 | d ∈ {1, 2, 4}, B ≤ 500, λ = 0.1; 5-fold CV (60k-row subset) + one-SE rule |
| AdaBoost (stumps, discrete SAMME, no shrinkage) | 15 | B by 5-fold CV + one-SE rule |
| XGBoost | 15 | depth ∈ {2, 4, 6, 8}, λ = 0.05; B by 5-fold CV with early stopping |
| PCA + k-means | 16–17, 00 | M by cumulative variance (≥ 75%); k = 5 |
| Error rates by race, sex and ethnicity, with and without those features; bootstrap SEs (B = 1,000) | 03, 08 | Reuses the tuned logit and XGBoost |

- **Split:** one stratified 75/25 train/test split of the 200k sample (150k / 50k rows), shared by every model. All tuning uses CV or OOB error on the training set only.
- **Metric:** test **classification error rate** at the 0.5 threshold (Lecture 3). We also report the error *within* denied and within approved applications, and the null classifier's error (21.8%). The bootstrap SE of each test error is about 0.18 percentage points.
- **Environment:** Python 3 (pandas, scikit-learn, statsmodels, xgboost), run locally on an 8-core laptop. The full pipeline takes about 45 minutes.

### 2.3 Problem setup

- **Binary classification:** `approved` = 1 (originated, or approved but not accepted) vs. 0 (denied).
- **Features:**
  - Numeric: log loan amount, log income, loan-to-income (capped at 10), MSA median family income, tract income relative to the MSA, tract minority %. These are standardized for the logit and PCA.
  - Categorical (dummy-coded against a reference group): race, sex, ethnicity, co-applicant, loan purpose, loan type, preapproval, lender's regulator, state.
  - `denial_reason` and `purchaser_type` are excluded because they leak the outcome.
- **Class imbalance:** handled by stratified sampling and splitting, and by reporting per-class error alongside overall error. We keep the lecture's 0.5 threshold and discuss what a different cutoff would trade off in §4.

---

## 3. Results

### 3.1 Main results

**Model comparison** (50,000-row test set; [`results/tables/model_comparison.csv`](results/tables/model_comparison.csv)):

| Model | CV / OOB error | Test error | Error on denied apps | Error on approved apps |
|---|---|---|---|---|
| Null (always approve) | n/a | 21.78% | 100% | 0% |
| Logit | 19.82% | 19.82% | 81.1% | 2.8% |
| Ridge logit (α = 0, λ = 0.001; chosen by CV over lasso and elastic net) | 19.83% | 19.85% | 81.5% | 2.7% |
| Lasso logit (α = 1, λ = 0.0001; best lasso by CV + one-SE rule) | 19.82% | 19.81% | 81.2% | 2.7% |
| LDA | 19.79% | 19.84% | 80.2% | 3.0% |
| Classification tree (pruned to 218 leaves) | 19.95% | 19.87% | 77.4% | 3.8% |
| Bagging (300 trees) | 20.05% | 19.95% | 71.8% | 5.5% |
| Random forest (m = 8, 300 trees) | 19.47% | 19.55% | 74.4% | 4.3% |
| Gradient boosting (d = 4, B = 246, λ = 0.1) | 19.40% | 19.23% | 74.6% | 3.8% |
| AdaBoost (stumps, B = 387) | 19.93% | 20.00% | 84.4% | 2.1% |
| **XGBoost (depth 4, B = 1,021, λ = 0.05)** | **18.97%** | **19.04%** | 73.8% | 3.8% |

![Model comparison](results/figures/03_model_comparison.png)

**Logit odds ratios** (an OR below 1 means lower odds of approval than the reference group; all p < 0.05 unless noted; [`results/tables/02_logit_odds_ratios.csv`](results/tables/02_logit_odds_ratios.csv)):

| Feature (reference) | Odds ratio (95% CI) |
|---|---|
| Black or African American (White) | 0.54 (0.51–0.57) |
| American Indian/Alaska Native (White) | 0.49 (0.43–0.57) |
| Native Hawaiian/Pacific Islander (White) | 0.64 (0.53–0.77) |
| Race not provided (White) | 0.65 (0.60–0.70) |
| Asian (White) | 0.92 (0.87–0.98) |
| Hispanic or Latino (not Hispanic) | 0.90 (0.86–0.95) |
| Female (male) | 1.10 (1.07–1.13) |
| Co-applicant (none) | 1.24 (1.21–1.28) |
| Refinancing (home purchase) | 0.24 (0.23–0.25) |
| Home improvement (home purchase) | 0.34 (0.32–0.37) |
| FHA-insured (conventional) | 0.79 (0.76–0.82) |
| +1 SD loan-to-income | 0.49 (0.48–0.51) |
| Non-bank mortgage company / HUD (large bank / CFPB) | 0.87 (0.84–0.90) |
| FDIC-supervised bank (large bank / CFPB) | 1.97 (1.85–2.09) |

![Odds ratios](results/figures/02_logit_odds_ratios.png)

**Clusters of similar applicants (PCA + k-means):** five applicant/loan/neighborhood profiles, found without using the outcome, have denial rates from 14.4% (high income, affluent tracts) to 37.4% (low income, loan-to-income near 4.8). Inside every cluster, Black applicants are denied 12–17 percentage points more often than White applicants (16.3 points overall).

![Denial by cluster and race](results/figures/04_denial_by_cluster_race.png)

### 3.2 Supplementary results

- **Regularization does not help** (`02`). Ridge, lasso and elastic net tie at the smallest λ (about 19.8% CV error), and every curve rises once the penalty adds bias. The lasso rises first, so the one-SE rule picks a light ridge penalty (α = 0, λ = 0.001). The best lasso on its own (λ = 0.0001) keeps all 79 features and gets 19.81% test error, the same as the plain logit. The lasso path still tells us something: at λ ≈ 0.03 only five features are left (income, loan-to-income, refinancing, non-bank lender, and Black applicant), so race survives almost to the end of variable selection. With n = 150k ≫ p = 79, the unpenalized logit already has low variance (Lecture 9). The bootstrap SEs (B = 100) match the formula SEs.
- **Pruning matters** (`03`). The unpruned tree (12,344 leaves) has 26.8% test error, worse than the null classifier. Pruning by CV gives 218 leaves and 19.9%.
- **Random forest vs. bagging.** OOB error is lowest at m = 8 ≈ √p (19.6%), against 20.1% for m = p (bagging). Error levels off after about 150 trees.
- **Boosting depth.** For boosting, d = 4 beats d = 1 and d = 2, which suggests interactions (for example, loan purpose × income). XGBoost picked depth 4 and about 1,000 trees at λ = 0.05.
- **Variable importance.** Loan purpose, income, loan-to-income, loan amount and lender type rank at the top. Race is mid-ranked in both RF and XGBoost.
- **PCA.** The scree plot has no sharp elbow. 4 PCs explain 82% of the variance: size/affluence, tract size, stretched borrowers in minority tracts, and minority lower-income neighborhoods.
- **State effects** (`02`). 46 of 51 states differ significantly from California after controls. California is the reference state because it has the most applications (about 14% of the sample), so this count is about California specifically. Only Utah is significantly above California (OR 1.26), and several Northeastern states (CT, ME, NH, NJ, NY, DE) have about half of California's approval odds.

### 3.3 Prediction errors across demographic groups

*Our instructor suggested this analysis after our presentation.* Notebook `05_group_errors.ipynb` refits the logit and XGBoost on the same split (their test errors match the table above exactly). It then computes three error rates inside each race, sex and ethnicity group: overall test error; **wrongly denied**, the share of actually approved applications predicted denied; and **wrongly approved**, the share of actually denied applications predicted approved. We also refit both models **blind**, without the race, sex and ethnicity dummies. SEs come from 1,000 bootstrap resamples of the test set ([`results/tables/05_group_errors.csv`](results/tables/05_group_errors.csv)).

| Group (test n) | Actual denial rate | Test error, logit / XGB | Wrongly denied, logit / XGB | Wrongly denied, blind logit / blind XGB |
|---|---|---|---|---|
| White (37,430) | 19.5% | 18.3% / 17.6% | 1.6% / 2.6% | 2.2% / 3.3% |
| Black (3,163) | 36.4% | 28.0% / 27.2% | 13.1% / 14.6% | 6.1% / 8.4% |
| American Indian/Alaska Native (351) | 39.9% | 28.5% / 27.1% | 17.5% / 16.6% | 1.9% / 6.6% |
| Native Hawaiian/Pacific Islander (236) | 27.5% | 28.8% / 26.3% | 8.8% / 9.9% | 2.3% / 6.4% |
| Asian (2,994) | 18.4% | 17.2% / 16.8% | 1.5% / 2.0% | 1.7% / 2.2% |
| Race not provided (5,826) | 28.6% | 25.5% / 24.4% | 6.2% / 7.2% | 4.0% / 6.3% |
| Male / Female (32,500 / 14,017) | 20.6% / 23.3% | 18.8 / 20.8% (logit) | 2.2 / 3.5% (logit) | 1.9 / 3.7% (blind logit) |
| Not Hispanic / Hispanic (39,766 / 4,889) | 20.6% / 25.8% | 18.7 / 23.3% (logit) | 2.3 / 4.4% (logit) | 2.2 / 4.1% (blind logit) |

![Errors by group](results/figures/05_group_errors.png)

- **Test error follows each group's denial rate.** Every model misses most denials, so groups with more denials (Black, American Indian, Native Hawaiian) get about 27–29% error against about 18% for White applicants. Gaps by sex (about 2 points) and Hispanic ethnicity (about 4.5 points) are much smaller.
- **The models make different kinds of errors by race.** Approved Black applicants are predicted denied 11.5 ± 0.8 (logit) and 12.0 ± 0.8 (XGBoost) points more often than approved White applicants, and American Indian applicants 16.0 ± 2.6 and 14.0 ± 2.6 points more often. Denied Black applicants are wrongly predicted approved about 30 points *less* often. The models predict denial for 25–33% of Black and American Indian applications against 4–6% of White ones, which is the prediction-side version of the odds ratios of about 0.5 in §3.1.
- **Blind models shrink the wrongly-denied gaps but do not close them.** Without race, sex and ethnicity, the Black–White gap falls to 3.9 ± 0.6 (logit) and 5.1 ± 0.6 (XGBoost) points. Income, loan-to-income, neighborhood minority share, state and lender type still carry part of the same information. The cost: overall test error rises (logit 19.82% → 20.07%, XGBoost 19.04% → 19.25%), and the *test-error* gap for Black applicants grows (logit 9.7 → 12.9 points), because the blind models now predict approval for more denied Black applicants. For women the wrongly-denied gap rises slightly when sex is removed (logit 1.2 → 1.7 points).

![Blind vs. full gaps](results/figures/05_blind_vs_full_gaps.png)

---

## 4. Discussion

- **Prediction is limited by the data, not the model.** Moving from the logit to XGBoost lowers test error by only 0.8 points, so most of the predictable signal is captured by a linear model. Every model still misses about 72–84% of denials at the 0.5 threshold. The strongest drivers of a denial (credit score, debt-to-income, appraisal) are not in the 2016 public HMDA file, and credit history and debt-to-income are the two most common reported denial reasons. The 0.5 cutoff (Lecture 3) minimizes overall error. An auditor who wanted to flag likely denials would lower it and accept more false alarms on approvals.
- **Racial disparities persist after controls.** The logit (Black OR 0.54, American Indian/Alaska Native OR 0.49), the within-cluster comparison (a 12–17 point gap) and the raw rates all agree. The gaps for Asian applicants are small, and the raw female–male gap reverses once income and co-applicant are controlled for. These are **associations, not causal estimates**: unobserved credit history could explain part of the gap.
- **The models inherit the lenders' racial gap.** Both the logit and XGBoost flag qualified Black and American Indian applicants as likely denials 5.6 to 11 times as often as qualified White applicants (§3.3). Removing race from the model, the usual first fix, leaves a gap of about 4–5 points for Black applicants because other features act as proxies, and it makes overall predictions a little worse. A lender using either model as a screening tool would need to audit errors group by group, not only overall error.
- **Loan and lender matter as much as the applicant.** Refinance and home-improvement applications are approved far less often than purchase loans, and non-bank mortgage companies deny more often than banks and credit unions. Some of this may reflect who applies where, not lender behavior alone.
- **Geography.** State effects remain after controls, with several Northeastern states well below California. This partly answers our geographic question, but state may also stand in for local housing markets.

---

## 5. Conclusion

In a stable year (2016), mortgage approval in the public HMDA data is driven mainly by loan purpose, loan size relative to income, and lender type. Race is still significantly associated with denial after all of those are controlled for: Black and American Indian/Alaska Native applicants have about half the approval odds of similar White applicants. Tree-based ensembles (XGBoost, gradient boosting, random forest) predict slightly better than the logit (19.0% vs. 19.8% error), but no model can reliably flag denials without credit information. Both models also wrongly flag qualified Black and American Indian applicants as denials far more often than qualified White applicants, and leaving race out of the model narrows but does not remove that gap. Next steps: with more time, add more recent HMDA years, which include credit-score and debt-to-income fields.

---

## 6. References

- CFPB, HMDA data: https://www.consumerfinance.gov/data-research/hmda/
- FFIEC announces availability of 2016 data on mortgage lending: https://www.consumerfinance.gov/archive/newsroom/ffiec-announces-availability-2016-data-mortgage-lending/
- FFIEC publishes 2023 data on mortgage lending: https://www.consumerfinance.gov/archive/newsroom/ffiec-publishes-2023-data-on-mortgage-lending/
- James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning* (ISL), Ch. 4–6, 8, 12: the course text behind every method used.
- Munnell, A. H., Tootell, G. M. B., Browne, L. E., & McEneaney, J. (1996). Mortgage lending in Boston: Interpreting HMDA data. *American Economic Review*, 86(1), 25–53.
- Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2022). Consumer-lending discrimination in the FinTech era. *Journal of Financial Economics*, 143(1), 30–56.
- Fuster, A., Goldsmith-Pinkham, P., Ramadorai, T., & Walther, A. (2022). Predictably unequal? The effects of machine learning on credit markets. *Journal of Finance*, 77(1), 5–47.
- DATASCI 347 lecture slides, Lectures 00–17 (R. Xiong, Fall 2026).

---

## Repository Structure

```
.
├── README.md            # Project documentation (this file)
├── requirements.txt     # Python dependencies
├── data/
│   ├── README.md        # How to download and subset the HMDA 2016 data
│   ├── raw/             # Raw downloaded data (not committed)
│   └── processed/       # Cleaned data (not committed)
├── notebooks/
│   ├── 00_data_prep.ipynb           # Download, subset, target, cleaning, 200k shared sample
│   ├── 01_eda.ipynb                 # EDA on all 8.68M cleaned applications: denial rates by group, joint race, denial reasons, loan/lender/state
│   ├── 02_logit.ipynb               # Logit, odds ratios, bootstrap SEs, ridge/lasso/elastic net, LDA
│   ├── 03_trees_rf_boosting.ipynb   # Pruned tree, bagging, random forest, gradient boosting, AdaBoost, XGBoost, comparison
│   ├── 04_pca_clustering.ipynb      # PCA + k-means applicant profiles; racial gap within clusters
│   ├── 05_group_errors.ipynb        # Prediction errors by race, sex and ethnicity; full vs. blind models
│   └── archive/
│       └── 01_eda_and_logit_preliminary.ipynb  # Team's first Colab EDA + logit (3,000-row sample), kept for reference
├── src/
│   └── hmda.py          # Shared paths, code labels, subset/target, features, train/test split, error metric
├── results/
│   ├── figures/         # Every saved plot (prefixed by notebook number)
│   └── tables/          # model_comparison.csv, odds ratios, variable importance, cluster profiles, errors by group
└── docs/                # Proposal slides, data dictionary notes
```

## How to Reproduce

```bash
git clone https://github.com/Nathaniel567/datasci347-hmda-project.git
cd datasci347-hmda-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

1. Run `notebooks/00_data_prep.ipynb`. It downloads the 2016 HMDA file into `data/raw/` if it is missing (384 MB zipped, 2.8 GB unzipped) and writes the shared sample to `data/processed/`. It takes about 4 minutes.
2. Run `01_eda.ipynb` (about 1 min), `02_logit.ipynb` (about 5 min), `03_trees_rf_boosting.ipynb` (about 35 min on 8 cores) `04_pca_clustering.ipynb` (about 1 min) and `05_group_errors.ipynb` (about 1 min). `03` reads `results/tables/02_linear_model_errors.csv`, so run `02` first; `05` checks its refit models against `model_comparison.csv`, so run it after `03`.
3. `archive/01_eda_and_logit_preliminary.ipynb` is the team's original Colab exploration. It runs on its own and is kept for reference.

All random steps use the seed 347, so re-running reproduces the numbers above.

## Timeline and Division of Work

| Phase | Target date | Tasks |
|-------|-------------|-------|
| Acquire & Clean | ~Nov 8 | Download the 2016 subset and decode fields; build the approved/denied target; handle missing values |
| Explore & Cluster | ~Nov 15 | Visualize approval trends across demographics and loan characteristics; cluster applicants by shared characteristics; compare approval rates across groups to find potential disparities |
| Model | ~Nov 30 | Train a random forest classifier to predict the loan outcome; use gradient boosting to improve performance |
| Compare & Present | ~Dec 1–5 | Interpret model outputs in light of macroeconomic and social trends; put the findings in a presentable format; prepare the final presentation and required uploads |

**Division of work:** Landon Minkow: data prep and EDA (`00`, `01`). Aryn Xing: logit and other linear models (`02`). Nathaniel Schrader: trees, ensembles, PCA and clustering (`03`, `04`), and errors by group (`05`). Lola Pawar: comparison with 2026 articles (presented separately; not in this repository).
