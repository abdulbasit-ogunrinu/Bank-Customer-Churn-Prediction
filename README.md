# Predicting Bank Customer Churn

**Who is leaving, what it is worth, and which customers the bank should actually call.**

An end-to-end predictive analytics project on 10,000 retail banking customers: exploratory analysis → three candidate classifiers → probability calibration → financial exposure → cost-sensitive threshold → retention playbook.

> **Quick facts** — 20.4% churn · $185.6m of deposits held by churners · XGBoost ROC-AUC **0.869** · cost-optimal threshold **0.21** · value-weighted policy nets **$102,525** per 2,000 customers.

---

## Contents

- [Executive summary](#executive-summary)
- [1. Problem and research questions](#1-problem-and-research-questions)
- [2. Data](#2-data)
- [3. Exploratory analysis](#3-exploratory-analysis)
- [4. Methodology](#4-methodology)
- [5. Model performance](#5-model-performance)
- [6. What drives the predictions](#6-what-drives-the-predictions)
- [7. Financial exposure](#7-financial-exposure)
- [8. Cost matrix and the classification threshold](#8-cost-matrix-and-the-classification-threshold)
- [9. Retention strategy](#9-retention-strategy)
- [10. Limitations](#10-limitations)
- [11. Reproducibility](#11-reproducibility)
- [Repository layout](#repository-layout)
- [About the `reports/` folder](#about-the-reports-folder)

---

## Executive summary

One in five customers in this book left the bank (20.4%), and those leavers held **$185.6m of deposits — 24.3% of the total book** — despite being only a fifth of the customer base. Churn is not evenly spread: it is concentrated in a small set of identifiable segments, and a gradient-boosted model can rank customers by risk well enough to find most of that exposure while contacting a minority of the book.

**What we found**

1. **Churn is concentrated, not diffuse.** Germany churns at 32.4% versus 16.2% in France and 16.7% in Spain. Inactive customers churn at 26.9% versus 14.3% for active ones. Customers holding three products churn at 82.7% and those holding four at 100.0% — against 7.6% for two products.

2. **Age is the strongest single signal.** Churners average 45 years against 37 for customers who stay, and the effect survives every control we applied.

3. **Gradient boosting clearly outperforms logistic regression.** The calibrated XGBoost reached **ROC-AUC 0.869** and **PR-AUC 0.705**, against 0.835 and 0.611 for calibrated logistic regression — a 3.4 point gain in AUC and a 9.4 point gain in PR-AUC.

4. **Probabilities had to be fixed before they could be used for money.** The tuned booster's raw probabilities were badly miscalibrated — a mean predicted probability of 0.37 against a 0.20 base rate, and a Brier score of 0.136. Out-of-fold isotonic calibration cut that to 0.099. That matters because every financial number downstream is a probability multiplied by a balance.

5. **The 0.50 threshold is expensive.** At 0.50 the model catches 43.7% of churners. At the cost-optimal threshold of **0.21** it catches 73.0%, and the modelled net benefit rises from $64,776 to **$85,521** on the 2,000-customer test set.

6. **A single threshold is the wrong tool.** Because break-even probability is `C / (s x V)`, the threshold that makes sense for a customer in the $150,000–$200,000 balance band (11.9% on this book) is nothing like the one for a zero-balance customer (never worth a $100 contact). Applying the value-weighted rule instead of one flat cut-off raised net benefit to **$102,525** on the same test set.

7. **Capacity, not the cost curve, is the binding constraint.** Net benefit peaks when roughly 30% of the book is contacted; beyond that, low-risk contacts cost more than they save. Contacting everyone destroys value (−$11,371).

**Recommendation**

Operate a two-speed retention programme rather than one universal cut-off:

- **High-touch (top 10% of the book):** relationship-manager calls with a fee waiver or rate uplift. This group contains 41.5% of all churners and 43.8% of churned deposits, at 84.5% precision.
- **Digital nudge (next 20 percentage points):** automated, low-cost contact. Adding this band lifts churner capture to 74.9%.
- **No human contact below 30%.** A cheaper digital nudge can justify wider automated coverage (Section 8.5), but only where that channel's economics hold; do not staff calls for the rest of the book.

The headline exposure figure is **$98.8m of account balance** held by customers the model scores at 0.50 or above — 12.8% of the book. This is *balance exposure*, not revenue: the dataset contains no profitability, fee or margin data, so it cannot support a revenue-at-risk claim. Section 7 explains the distinction and gives a clearly-labelled contribution proxy.

---

## 1. Problem and research questions

Customer churn erodes deposits, product adoption and lifetime value. The commercial question is not simply *who will leave* but *which at-risk customers are worth saving, and at what price*. A model that flags 40% of the book is useless if the retention team can call 200 people a week.

This project answers seven questions:

| # | Question | Where it is answered |
|---|---|---|
| 1 | What proportion of customers churn, and which groups churn most? | Section 3 |
| 2 | Which characteristics are most strongly associated with churn? | Sections 3.3, 6 |
| 3 | How accurately can models identify likely churners? | Section 5 |
| 4 | Which model best balances catching churners against false alarms? | Sections 5.1, 8 |
| 5 | What financial exposure sits with high-risk customers? | Section 7 |
| 6 | How should customers be prioritised for retention? | Section 9 |
| 7 | Which probability threshold best balances retention cost against loss? | Section 8 |

## 2. Data

### 2.1 Source and scope

The Bank Customer Churn Modelling dataset contains **10,000 customers** from France, Germany and Spain, with 10 behavioural, demographic and account attributes plus the binary target `Exited` (20.4% positive).

### 2.2 Data quality

| Check | Result |
|---|---|
| Missing values | 0 across all 14 columns |
| Duplicate customer IDs | 0 of 10,000 |
| Target coding | Binary 0/1 only, no nulls |
| Age range | 18–92, no implausible values |
| Product range | 1–4, matching the documented schema |
| Class balance | 20.4% churned / 79.6% retained |

No imputation or outlier removal was required. The dataset is clean, which means the analytical effort goes into modelling and decision design rather than repair.

### 2.3 Variables

| Variable | Type | Role |
|---|---|---|
| `CreditScore` | numeric | Predictor |
| `Geography` | categorical (3 levels) | Predictor |
| `Gender` | categorical (2 levels) | Predictor |
| `Age` | numeric | Predictor |
| `Tenure` | numeric (0–10 yrs) | Predictor |
| `Balance` | numeric | Predictor and exposure measure |
| `NumOfProducts` | ordinal (1–4) | Predictor |
| `HasCrCard` | binary | Predictor |
| `IsActiveMember` | binary | Predictor |
| `EstimatedSalary` | numeric | Predictor |
| `Exited` | binary | **Target** |
| `RowNumber`, `CustomerId`, `Surname` | identifiers | **Dropped** — no generalisable signal |

A full data dictionary — raw fields, engineered features, modelling roles and the business-case assumptions — is maintained in [`reports/DATA_DICTIONARY.md`](reports/DATA_DICTIONARY.md).

## 3. Exploratory analysis

### 3.1 The headline

Of 10,000 customers, **2,037 churned (20.4%)**. They held $185.6m of $764.9m in deposits — 24.3% of the book from 20.4% of the customers. The average churner carried $91,109 against $72,745 for a customer who stayed, so churn is disproportionately a **deposit-rich** problem.

![Figure 1 — Overall class balance and churn rate by country, gender and their interaction.](outputs/figures/01_churn_overview.png)

*Figure 1 — Overall class balance and churn rate by country, gender and their interaction.*

### 3.2 Who churns

| Segment | Customers | Churn rate | 95% CI (Wilson) | vs base rate |
|:---|---:|---:|:---:|---:|
| Country: France | 5,014 | 16.2% | 15.2% – 17.2% | 0.79x |
| Country: Germany | 2,509 | 32.4% | 30.6% – 34.3% | 1.59x |
| Country: Spain | 2,477 | 16.7% | 15.3% – 18.2% | 0.82x |
| Gender: Female | 4,543 | 25.1% | 23.8% – 26.4% | 1.23x |
| Gender: Male | 5,457 | 16.5% | 15.5% – 17.5% | 0.81x |
| Age band: 18-29 | 1,641 | 7.6% | 6.4% – 8.9% | 0.37x |
| Age band: 30-39 | 4,346 | 10.9% | 10.0% – 11.8% | 0.53x |
| Age band: 40-49 | 2,618 | 30.8% | 29.0% – 32.6% | 1.51x |
| Age band: 50-59 | 869 | 56.0% | 52.7% – 59.3% | 2.75x |
| Age band: 60+ | 526 | 27.9% | 24.3% – 31.9% | 1.37x |
| Products: 1 | 5,084 | 27.7% | 26.5% – 29.0% | 1.36x |
| Products: 2 | 4,590 | 7.6% | 6.9% – 8.4% | 0.37x |
| Products: 3 | 266 | 82.7% | 77.7% – 86.8% | 4.06x |
| Products: 4 | 60 | 100.0% | 94.0% – 100.0% | 4.91x |
| Activity: inactive | 4,849 | 26.9% | 25.6% – 28.1% | 1.32x |
| Activity: active | 5,151 | 14.3% | 13.3% – 15.3% | 0.70x |

Three patterns dominate. **Geography:** Germany churns at 32.4%, roughly double France and Spain — and the gap is not explained by age or balance, since it survives in the multivariate models. **Activity:** inactive customers churn at almost twice the rate of active ones. **Product depth:** the relationship is sharply non-monotonic. Two products is the safest state in the book (7.6%); three products jumps to 82.7% and four to 100.0%. The 3–4 product segments are tiny (326 customers) but almost entirely lost.

Age is the strongest single signal but it is not linear: churn climbs steeply through the forties and peaks in the 50–59 band at 56.0%, then falls back to 27.9% for customers aged 60 and over. A linear model would miss that reversal.

![Figure 2 — Product depth dominates churn risk, and interacts with activity status.](outputs/figures/03_products_activity.png)

*Figure 2 — Product depth dominates churn risk, and interacts with activity status.*

![Figure 3 — Age is the strongest demographic gradient; tenure is almost flat.](outputs/figures/02_age_and_tenure.png)

*Figure 3 — Age is the strongest demographic gradient; tenure is almost flat.*

Tenure is the surprise: churn does not fall with loyalty. New and long-standing customers churn at similar rates, which argues against a purely onboarding-driven retention strategy.

### 3.3 What is associated with churn

| Feature | Measure | Effect size | Mutual info | p-value |
|:---|:---|---:|---:|---:|
| Age | \|Cohen's d\| | 0.739 | 0.075 | < 0.001 |
| Active member | \|Cohen's d\| | 0.392 | 0.017 | < 0.001 |
| Products (binned) | Cramer's V | 0.387 | 0.069 | < 0.001 |
| Balance | \|Cohen's d\| | 0.296 | 0.009 | < 0.001 |
| Geography | Cramer's V | 0.174 | 0.014 | < 0.001 |
| Number of products | \|Cohen's d\| | 0.119 | 0.070 | < 0.001 |
| Gender | Cramer's V | 0.107 | 0.006 | < 0.001 |
| Credit score | \|Cohen's d\| | 0.067 | 0.000 | 0.007 |
| Tenure | \|Cohen's d\| | 0.035 | 0.011 | 0.162 |
| Estimated salary | \|Cohen's d\| | 0.030 | 0.003 | 0.226 |

![Figure 4 — Univariate effect sizes and non-linear mutual information agree on the same leaders.](outputs/figures/05_feature_association.png)

*Figure 4 — Univariate effect sizes and non-linear mutual information agree on the same leaders.*

`Age` is the clear leader on both measures. Product depth and activity follow: activity has the larger univariate effect size, but product depth carries substantially more mutual information. `Balance` looks weak in a linear correlation but carries real signal non-linearly — the zero-balance segment behaves completely differently from the deposit-holding segment.

![Figure 5 — Churn is concentrated among deposit holders, while zero-balance customers churn at 13.8% versus 24.1%.](outputs/figures/04_balance.png)

*Figure 5 — Churn is concentrated among deposit holders, while zero-balance customers churn at 13.8% versus 24.1%.*

### 3.4 The high-value churner

The churners in the top balance quartile — the 25% of customers with the largest balances — are **not a different kind of customer**. Compared with all churners they are the same age (44.3 versus 44.8), hold a similar product mix (14.0% versus 13.7% hold three or more), and are only slightly more often German (46.3% versus 40.0%). What sets them apart is the balance itself — $149,755 on average against $91,109 across all churners.

That is the commercial point. The drivers of churn risk do not identify the most valuable churners: within churners, the high-balance group looks demographically like the rest. A risk-only ranking is therefore not a money ranking — probability has to be multiplied by balance to produce a targeting list, which is exactly what Section 8 does.

![Figure 6 — High-balance churners versus all churners: the profile is flat, the balance is not.](outputs/figures/06_high_value_churners.png)

*Figure 6 — High-balance churners versus all churners: the profile is flat, the balance is not.*

## 4. Methodology

### 4.1 Validation protocol

- One stratified **80/20** split (8,000 train / 2,000 test), stratified on the target.
- **5-fold stratified cross-validation inside the training set only** for hyper-parameter search and for generating out-of-fold (OOF) probabilities.
- The test set was scored **once**, at the end. No decision — feature choice, hyper-parameter, calibration or threshold — was made by looking at test performance.
- Thresholds were selected on **OOF training predictions**, then applied unchanged to the test set.

### 4.2 Leakage controls

| Risk | Control |
|---|---|
| Identifier leakage | `RowNumber`, `CustomerId`, `Surname` dropped before modelling |
| Target leakage | `Exited` never used to construct a feature |
| Post-outcome information | No feature requires knowledge of the churn event |
| Preprocessing leakage | Scaling and encoding live inside the pipeline, so they are fitted per CV fold |
| Threshold overfitting | Threshold chosen on OOF training predictions, not on test |
| Calibration leakage | Isotonic map fitted on OOF predictions, then frozen for the test set |

### 4.3 Features

Eight raw numeric attributes and two categorical attributes were used, plus four engineered features shared by every model and a binned product variable for the linear model — all computable from information available *before* a churn decision:

| Feature | Rationale |
|---|---|
| `ZeroBalance` | 36% of customers hold exactly zero; that is a different relationship, not a low balance |
| `BalanceToSalary` | Deposit intensity relative to income |
| `TenureRatio` | Tenure relative to age — ten years at 25 means something different from ten years at 60 |
| `Active_x_Products` | Activity only matters through relationship depth, so the interaction is explicit |
| `ProductsBin` (linear model only) | Lets logistic regression represent the non-monotonic 1/2/3+ effect; trees find it unaided |

### 4.4 Models

| Model | Why it is here |
|---|---|
| **Logistic regression** | Interpretable benchmark; coefficients read directly as odds ratios |
| **HistGradientBoosting** | Non-linear benchmark with early stopping and L2 regularisation |
| **XGBoost** | Strongest tabular learner; regularised, handles interactions and non-linear effects |
| Dummy (base rate) | Sanity floor for every metric |

Tuning used randomised search with **40 draws** and 5-fold CV, optimising ROC-AUC. Search space covered regularisation strength, tree depth and leaf size, learning rate, subsampling, L1/L2 penalties, class weighting and `scale_pos_weight`. Class weighting was offered as a hyper-parameter rather than imposed, so the data decided whether rebalancing helped.

### 4.5 Calibration

Isotonic regression was fitted on OOF training probabilities and then applied to the test set. Isotonic is preferred to Platt scaling here because the miscalibration is non-linear (the booster compresses mid-range probabilities) and the sample is large enough (8,000) to support a flexible map.

## 5. Model performance

### 5.1 Comparison

Model selection used **cross-validated ROC-AUC on the training set**, never test performance. XGBoost won on CV (0.8659 ± 0.0109).

| Model | CV AUC | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (predict base rate) | 0.5000 | 0.5000 | 0.2035 | 0.0% | 0.0% | 0.000 | 0.1621 |
| Logistic Regression | 0.8320 | 0.8356 | 0.6276 | 45.0% | 75.7% | 0.564 | 0.1623 |
| Logistic Regression (calibrated) | 0.8320 | 0.8350 | 0.6112 | 70.1% | 42.0% | 0.525 | 0.1146 |
| HistGradientBoosting | 0.8630 | 0.8673 | 0.7155 | 76.8% | 48.9% | 0.598 | 0.1001 |
| HistGradientBoosting (calibrated) | 0.8630 | 0.8655 | 0.6897 | 77.0% | 48.4% | 0.594 | 0.1011 |
| XGBoost | 0.8659 | 0.8701 | 0.7213 | 52.8% | 75.7% | 0.622 | 0.1365 |
| XGBoost (calibrated) | 0.8659 | 0.8686 | 0.7047 | 84.4% | 43.7% | 0.576 | 0.0988 |

*Precision, recall and F1 are reported at a 0.50 cut-off purely for comparability; the operating threshold is chosen in Section 8. Brier score is lower-is-better.*

For the calibrated versions used operationally, the gap between the two families is substantial and consistent: 0.869 versus 0.835 ROC-AUC, and 0.705 versus 0.611 PR-AUC. On a 20% positive rate, PR-AUC is the more honest discriminator, and the booster more than triples the no-skill baseline of 0.204.

![Figure 7 — ROC and precision-recall curves on the held-out test set.](outputs/figures/07_roc_pr_curves.png)

*Figure 7 — ROC and precision-recall curves on the held-out test set.*

### 5.2 Calibration

| Model | OOF Brier | Test Brier | Test log-loss | ECE (10 bins) | Calibration slope |
|:---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1642 | 0.1623 | 0.4949 | 0.198 | 1.04 |
| Logistic Regression (calibrated) | 0.1152 | 0.1146 | 0.3782 | 0.010 | 0.99 |
| HistGradientBoosting | 0.1022 | 0.1001 | 0.3295 | 0.016 | 1.05 |
| HistGradientBoosting (calibrated) | 0.1010 | 0.1011 | 0.3320 | 0.021 | 1.05 |
| XGBoost | 0.1364 | 0.1365 | 0.4264 | 0.167 | 1.15 |
| XGBoost (calibrated) | 0.1009 | 0.0988 | 0.3278 | 0.012 | 1.04 |

A calibration slope of 1.0 means predicted probabilities match observed frequencies. Both uncalibrated models are shifted high — class weighting and `scale_pos_weight` move the level without changing the ranking. The logistic regression predicts a mean of 0.40 against a 0.20 base rate, and its Brier score (0.162) is *no better than simply predicting the base rate* (0.162), despite an ROC-AUC of 0.835. The booster is shifted too (mean 0.37) and its Brier score of 0.136 is far worse than a model with the same ranking could achieve. Ranking ability and probability quality are different things, and only the second can be multiplied by a balance. Isotonic calibration repairs the level — Brier falls to 0.115 and 0.099 — while ROC-AUC barely moves.

![Figure 8 — Reliability curves before and after isotonic calibration, plus the score distribution.](outputs/figures/08_calibration.png)

*Figure 8 — Reliability curves before and after isotonic calibration, plus the score distribution.*

### 5.3 Confusion at the default cut-off

![Figure 9 — Confusion matrices for logistic regression and XGBoost at 0.50, and XGBoost at the cost-optimal threshold.](outputs/figures/09_confusion_matrices.png)

*Figure 9 — Confusion matrices for logistic regression and XGBoost at 0.50, and XGBoost at the cost-optimal threshold.*

At 0.50 the final model finds 43.7% of churners while raising 33 false alarms on 2,000 customers — 84.4% precision. That is a defensible operating point if retention capacity is scarce, but it leaves well over half of churners untouched, and Section 8 shows it is not the value-maximising choice.

### 5.4 Does feature engineering help?

| Feature set | Model | Features | CV ROC-AUC | CV PR-AUC |
|:---|:---|---:|---:|---:|
| Raw | Logistic Regression | 10 | 0.7659 | 0.4523 |
| Raw | XGBoost | 10 | 0.8631 | 0.6970 |
| Engineered | Logistic Regression | 15 | 0.8317 | 0.6149 |
| Engineered | XGBoost | 14 | 0.8608 | 0.6938 |

The asymmetry is the point. Engineering lifts logistic regression by 6.6 AUC points — because a linear model cannot represent "two products is safe, three is fatal" without being told — while gradient boosting is essentially unmoved. The booster was already finding those shapes. That is a useful diagnostic: if a simple model with good features closes most of the gap to a complex one, the signal is real rather than an artefact of model capacity.

## 6. What drives the predictions

### 6.1 Logistic regression coefficients

| Feature | Odds ratio | Change in odds |
|:---|---:|---:|
| Products = 2 | 0.09 | -91% |
| Country: Germany | 2.67 | +167% |
| Products = 3+ | 2.35 | +135% |
| Age | 1.91 | +91% |
| Active member | 0.56 | -44% |
| Gender: male | 0.58 | -42% |
| Number of products | 1.55 | +55% |
| Tenure / age | 0.72 | -28% |
| Tenure (years) | 1.29 | +29% |
| Active x products | 1.16 | +16% |

Numeric predictors are standardised, so each coefficient is the effect of a one-standard-deviation move. Categorical effects are relative to the reference level (France, female, one product). Holding everything else constant, a German customer has **167% higher odds** of churn and a customer with two products has **91% lower odds** than one with a single product.

![Figure 10 — Logistic regression odds ratios, ranked by absolute effect.](outputs/figures/14_logistic_odds_ratios.png)

*Figure 10 — Logistic regression odds ratios, ranked by absolute effect.*

### 6.2 SHAP on the boosted model

| Feature | Mean \|SHAP\| | Share of total signal |
|:---|---:|---:|
| Age | 0.789 | 26.8% |
| Number of products | 0.692 | 23.5% |
| Gender: male | 0.244 | 8.3% |
| Active member | 0.215 | 7.3% |
| Country: Germany | 0.214 | 7.3% |
| Active x products | 0.208 | 7.1% |
| Account balance | 0.122 | 4.2% |
| Balance / salary | 0.103 | 3.5% |
| Tenure / age | 0.085 | 2.9% |
| Estimated salary | 0.079 | 2.7% |

![Figure 11 — SHAP summary: direction, magnitude and spread of each driver.](outputs/figures/16_shap_beeswarm.png)

*Figure 11 — SHAP summary: direction, magnitude and spread of each driver.*

![Figure 12 — SHAP dependence for four leading features: age, product depth, balance and activity.](outputs/figures/17_shap_dependence.png)

*Figure 12 — SHAP dependence for four leading features: age, product depth, balance and activity.*

The SHAP view agrees with the univariate screen but adds shape. Age rises steeply to a peak in the late fifties and then falls back — the oldest customers in this book are *less* likely to leave than customers in their fifties, which is worth checking against a live portfolio before acting on it. Product count is a step function with a cliff between two and three products. Balance is non-monotonic: zero-balance customers sit below the line, mid-range balances are roughly neutral, and only the largest balances push risk up. `Active_x_Products` appearing in its own right confirms that activity is not a standalone effect — an active customer with four products is still in deep trouble.

![Figure 13 — Local explanations: the highest-risk true churner and a churner the model missed.](outputs/figures/18_shap_local_explanations.png)

*Figure 13 — Local explanations: the highest-risk true churner and a churner the model missed.*

![Figure 14 — Permutation importance on the test set corroborates the SHAP ranking.](outputs/figures/19_permutation_importance.png)

*Figure 14 — Permutation importance on the test set corroborates the SHAP ranking.*

> **Interpretation caution.** These are associations in observational data. Nothing here establishes that age *causes* churn, or that removing a product would reduce risk. The three-to-four product pattern in particular may reflect a product mix sold to customers already disengaging, rather than a product effect.

## 7. Financial exposure

### 7.1 Balance exposure — no profitability assumptions

| Measure | Test set (2,000) | Scaled to the full 10,000-customer book |
|---|---:|---:|
| Total deposits | $153,809,233 | $769,046,164 |
| Deposits held by actual churners | $36,708,331 | $183,541,654 |
| Deposits held by high-risk customers (p ≥ 0.50) | $19,759,025 | **$98,795,123** |
| — of which actually churned | $16,730,191 | $83,650,956 |
| Probability-weighted expected exposure | $38,107,474 | $190,537,371 |

Customers the model scores at 0.50 or above hold **$98.8m** — 12.8% of the deposit book — while representing only 10.5% of customers. The probability-weighted figure of $190.5m is the statistically expected exposure across the whole book, which is the right number for provisioning-style planning.

**These are account balances, not revenue.** The dataset contains no interest margin, fee income, deposit cost or customer profitability. A balance is a stock the bank holds, not a flow it earns. Every figure in this subsection is therefore labelled *balance exposure*; treating it as revenue at risk would overstate the loss by an order of magnitude.

### 7.2 Expected contribution at risk — stated assumptions

To reach a decision-grade number we need a value per customer. The model below is deliberately simple, transparent and stress-tested rather than precise:

```
V_i = (net_margin_rate x Balance_i + annual_fee_income) x horizon_years
```

| Assumption | Base case | Why this value |
|---|---:|---|
| Contact / incentive cost | $100 | Blended cost of a call, a fee review and a modest offer |
| Retention success rate | 25% | Share of contacted genuine churners who stay; conservative versus vendor claims |
| Net interest margin on deposits | 2.0% | Plausible retail deposit margin in a low-rate environment |
| Annual fee income | $50 | Card, account and payments income independent of balance |
| Horizon | 1 year | Matches an annual retention budget; avoids capitalising an unproven lifetime |
| Mean contribution per customer | $1,588 | Derived from the above |
| Median contribution per customer | $1,999 | Above the mean, because more than a third of customers hold a zero balance |

On this basis the expected contribution at risk across the book is **$3.9m per year**, against $3.8m of realised contribution from the customers who actually left (test-set loss scaled to the book). The two numbers being almost identical is a useful portfolio-level check: the model's probabilities, weighted by customer value, reproduce the loss that actually occurred. It is not evidence that the model is *causally* right, only that it is calibrated against reality.

### 7.3 Where the money sits

| Risk tier | Band | Customers | Share of test set | Actual churn | Lift | Balance held | Expected exposure |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Very High | 60%-100% | 185 | 9.2% | 87.0% | 4.3x | $17.7m | $15.0m |
| High | 40%-60% | 130 | 6.5% | 52.3% | 2.6x | $11.3m | $5.6m |
| Medium | 20%-40% | 402 | 20.1% | 24.4% | 1.2x | $38.7m | $10.3m |
| Low | 0%-20% | 1,283 | 64.1% | 6.2% | 0.3x | $86.1m | $7.2m |

The table is computed on the 2,000-customer test set, so the counts and balances are a 20% sample; Section 7.1 scales the exposure totals to the full 10,000-customer book.

![Figure 15 — Customer share versus balance share, expected exposure by tier, and the capture curve for churned deposits.](outputs/figures/12_financial_exposure.png)

*Figure 15 — Customer share versus balance share, expected exposure by tier, and the capture curve for churned deposits.*

The capture curve is the commercially important panel: contacting the riskiest 10% of the book reaches 44% of the deposits that were actually lost, and the top 20% reaches 63%. Risk ranking is far more efficient at finding money than it is at finding customers, because high-risk customers hold larger balances.

## 8. Cost matrix and the classification threshold

### 8.1 The decision rule

Contacting customer *i* costs `C` and, with probability `s`, saves contribution `V_i`. The expected net benefit of contacting them is:

```
E[net benefit] = p_i x s x V_i - C
```

So contact only when the churn probability clears that customer's own break-even point:

```
p*_i = C / (s x V_i)
```

This is the value-weighted threshold. A flat threshold is only correct if every customer is worth the same — which is plainly false when balances range from zero to $250,898.

The equivalent cost matrix, expressed as **incremental cost against a do-nothing baseline**:

| Outcome | Business meaning | Incremental cost |
|---|---|---:|
| True positive (churner, contacted, saved) | Retention works, contribution preserved | `C - s x V` |
| True positive (churner, contacted, not saved) | Contact cost spent, customer still leaves | `C` |
| False positive (stayer, contacted) | Retention budget wasted on someone who was staying | `C` |
| False negative (churner, not contacted) | Customer lost, no contact cost incurred | `0` (the `V` is already in the baseline) |
| True negative (stayer, not contacted) | Correctly left alone | `0` |

With the base case (`C = $100`, `s = 25%`), the break-even probability for an average-value customer is **0.252**. Because `p*` is inversely proportional to `V`, a flat cut-off of 0.50 is far too conservative for deposit-rich customers and far too aggressive for zero-balance ones.

### 8.2 Break-even probability by balance

The bands below are computed on the 2,000-customer test set; the pattern reflects the economics, not the sample.

| Balance band | Customers | Mean balance | Contribution at risk | Break-even p* | Share clearing p* |
|:---|---:|---:|---:|---:|---:|
| Zero | 726 | $0 | $50 | never | 0.0% |
| <75k | 74 | $61,409 | $1,278 | 31.3% | 33.8% |
| 75-100k | 229 | $89,272 | $1,835 | 21.8% | 25.3% |
| 100-125k | 413 | $112,537 | $2,301 | 17.4% | 47.2% |
| 125-150k | 358 | $136,570 | $2,781 | 14.4% | 50.6% |
| 150-200k | 191 | $165,124 | $3,352 | 11.9% | 52.4% |
| 200k+ | 9 | $212,593 | $4,302 | 9.3% | 88.9% |

This table is the operational heart of the analysis. A zero-balance customer contributes only the fee income and can never justify a personal contact. A customer holding $150,000 of deposits clears the bar at a probability of roughly one in eight. **The same model probability means different things for different customers, and the retention policy should reflect that.**

### 8.3 Comparing thresholds on the test set

| Policy | Threshold | Contacted | TP | FP | FN | Precision | Recall | Net benefit |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Cost-optimal flat threshold | 0.210 | 537 | 297 | 240 | 110 | 55.3% | 73.0% | $85,521 |
| Naive 0.50 threshold | 0.500 | 211 | 178 | 33 | 229 | 84.4% | 43.7% | $64,776 |
| Analytic break-even (mean customer) | 0.252 | 537 | 297 | 240 | 110 | 55.3% | 73.0% | $85,521 |
| Value-weighted (per-customer threshold) | per-customer | 571 | 252 | 319 | 155 | 44.1% | 61.9% | $102,525 |

Every alternative beats the naive 0.50 cut-off. The cost-optimal flat threshold (0.21) improves net benefit by $20,745 on 2,000 customers, and the value-weighted rule improves it by $37,750 — roughly $188,748 scaled to the full book. The value-weighted policy achieves this at a similar contact volume (571 vs 537) but with a different composition: it trades away low-balance churners to concentrate on high-balance ones, which is why its precision is lower and its net benefit higher.

![Figure 16 — Precision/recall/F1 against threshold, and net benefit against threshold on OOF predictions.](outputs/figures/10_threshold_analysis.png)

*Figure 16 — Precision/recall/F1 against threshold, and net benefit against threshold on OOF predictions.*

### 8.4 Sensitivity to the assumptions

A threshold recommendation is only as good as the cost assumptions behind it. The grid below shows the cost-optimal flat threshold for each combination of contact cost and retention success rate.

| Contact cost | s = 0.10 | s = 0.15 | s = 0.25 | s = 0.35 | s = 0.45 |
|:---|---:|---:|---:|---:|---:|
| $25 | 0.12 | 0.09 | 0.05 | 0.05 | 0.04 |
| $50 | 0.21 | 0.16 | 0.09 | 0.09 | 0.07 |
| $100 | 0.50 | 0.31 | 0.21 | 0.14 | 0.11 |
| $150 | 0.76 | 0.50 | 0.31 | 0.21 | 0.16 |
| $250 | 0.89 | 0.81 | 0.50 | 0.31 | 0.21 |

The optimal threshold ranges from **0.04 to 0.89** across plausible assumptions. That is the most important methodological finding in the project: *the threshold is a property of the intervention and the customer's value, not of the model.* Anyone who reports a single "best" threshold without stating the cost assumptions is hiding the decision.

### 8.5 Intervention design

Different retention channels have different economics, and therefore different thresholds. The table is computed on out-of-fold training predictions (8,000 customers), where thresholds are selected; the net-benefit figures are therefore on that scale, not the 2,000-customer test set.

| Channel | Cost | Success | Break-even p* | Optimal threshold | Contacted (OOF) | Net benefit (flat) | Net benefit (value-weighted) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Digital nudge (email / app) | $25 | 15% | 10.6% | 0.09 | 4,319 | $316,964 | $338,305 |
| Blended programme (base case) | $100 | 25% | 25.4% | 0.21 | 2,085 | $339,921 | $393,321 |
| Assisted call + fee waiver | $250 | 45% | 35.2% | 0.21 | 2,085 | $465,907 | $585,919 |

A cheap digital nudge justifies a low threshold (0.09) and broad coverage (54.0% of the training set); an expensive assisted call justifies a higher one (0.21) and narrower coverage (26.1%). In all three cases the value-weighted rule outperforms the flat cut-off. This is why the recommendation is a **two-speed programme** rather than a single threshold.

## 9. Retention strategy

### 9.1 Capacity is the real constraint

Capacity binds for the base-case $100 contact. The table uses the 2,000-customer test set, ranked by predicted risk; a cheaper channel shifts the curve.

| Capacity | Contacted | Churners caught | Capture rate | Precision | Churned deposits reached | Net benefit |
|:---|---:|---:|---:|---:|---:|---:|
| 5% | 100 | 93 | 22.9% | 93.0% | $8.7m | $34,875 |
| 10% | 200 | 169 | 41.5% | 84.5% | $16.1m | $62,431 |
| 20% | 400 | 255 | 62.7% | 63.7% | $23.2m | $79,035 |
| 30% | 600 | 305 | 74.9% | 50.8% | $27.9m | $83,368 |
| 40% | 800 | 342 | 84.0% | 42.8% | $31.1m | $79,824 |
| 50% | 1,000 | 363 | 89.2% | 36.3% | $33.3m | $70,941 |
| 100% | 2,000 | 407 | 100.0% | 20.3% | $36.7m | −$11,371 |

![Figure 17 — Net benefit against operational capacity: value peaks near 30% coverage.](outputs/figures/13_capacity_curve.png)

*Figure 17 — Net benefit against operational capacity: value peaks near 30% coverage.*

Net benefit peaks at about 30% coverage and turns negative at full coverage. Past the peak, each additional contact costs $100 to chase a customer whose expected contribution is smaller than that.

### 9.2 Risk segmentation

![Figure 18 — Predicted risk tiers, decile lift, and cumulative capture of churners.](outputs/figures/11_risk_segmentation.png)

*Figure 18 — Predicted risk tiers, decile lift, and cumulative capture of churners.*

The top decile of predicted risk churns at about 86% against a 20.4% base rate — a lift of roughly four times. Capture is steep and then flattens: the model finds most of the churners early, which is exactly what a capacity-constrained operation needs.

### 9.3 Recommended playbook

| Tier | Risk band | Action | Channel | Rationale |
|---|---|---|---|---|
| 1 | p ≥ 0.60 | Relationship-manager call, fee review, rate uplift | Human | 87.0% observed churn; $17.7m of balance |
| 2 | 0.40 – 0.60 | Assisted call with a standard offer | Human / hybrid | 52.3% observed churn |
| 3 | 0.20 – 0.40 | Automated nudge: product review, engagement prompt | Digital | 24.4% observed churn; high volume |
| 4 | < 0.20 | Monitor; low-cost digital only where it pays | None / digital | 6.2% observed churn; human contact cost exceeds expected value for most |

**Operational rules**

1. **Score weekly and re-score after every contact.** Probabilities drift; a customer who received an offer last month is not the same prospect this month.
2. **Rank by expected net benefit, not by probability.** Sort on `p_i x s x V_i - C` so that a 40%-likely customer with $200,000 of deposits outranks a 70%-likely customer with $2,000.
3. **Cap human volume at capacity.** At $100 per contact and 25% success, the value-maximising human-contact volume is around 30% of the book per cycle; a cheaper digital channel can support wider coverage (Section 8.5).
4. **Run a holdout.** Withhold 10% of each risk tier from contact so the retention lift and the 25% success assumption can be measured rather than assumed.
5. **Fix the product-depth problem separately.** The 3–4 product segments churn at 82.7%–100.0%. That is a product-design and onboarding issue, not a retention-campaign issue, and no amount of calling will fix it.

## 10. Limitations

| Limitation | Consequence |
|---|---|
| **Balance is not revenue** | All balance figures are deposit exposure. Revenue at risk needs margin, fee, cost-to-serve and lifetime-value data that this dataset does not contain. |
| **Static, single snapshot** | There is no time dimension, so the model cannot capture trajectory, seasonality or the effect of prior interventions. |
| **No intervention history** | The retention success rate is an assumption, not a measurement. A holdout experiment is the only way to pin it down. |
| **Three European markets** | The model should not be assumed to transfer to Nigeria or any other market without local revalidation. Behaviour, product structures and regulation differ. |
| **Observational data** | Associations are not causal. Age and product count may proxy for unmeasured disengagement. |
| **Small high-risk tail** | The 3–4 product segments contain only 326 customers, so their estimates are noisy despite the dramatic rates. |
| **Selection effects in the test set** | The 20% holdout is random, so it is representative of this book — but not of a different book. |

The financial model is deliberately conservative: a one-year horizon, a 25% success rate and a modest margin. The sensitivity grid in Section 8.4 shows how much the conclusions move if those beliefs are wrong. They move a lot — which is the honest answer.

## 11. Reproducibility

```bash
# install
pip install -r requirements.txt

# run the whole pipeline (downloads data, trains, evaluates, writes this report)
python -m src.run_all
```

| Stage | Module | Output |
|---|---|---|
| Download | `src/download.py` | `data/raw/Churn_Modelling.csv` |
| Prepare | `src/data_prep.py` | `data/processed/churn_clean.csv` |
| EDA | `src/eda.py` | `outputs/figures/01–06`, `outputs/tables/t02–t05` |
| Modelling | `src/modeling.py` | tuned models, `outputs/tables/t06–t09` |
| Financial | `src/financial.py` | `outputs/tables/t10–t19`, `financial_results.json` |
| Evaluation | `src/evaluate.py` | `outputs/figures/07–13`, `t23` |
| Interpretation | `src/interpret.py` | `outputs/figures/14–19`, SHAP tables |
| Report | `src/report.py` | `reports/REPORT.md` |

All randomness is seeded (`SEED = 42`). The pipeline is reproducible on the same environment; results can still move in the fourth decimal across library versions and hardware.

**Environment:** Python 3.14, scikit-learn 1.9, XGBoost 3.4, pandas 3.0, SHAP 0.54.

---

*Analysis produced for portfolio purposes. The dataset is a public Kaggle teaching dataset covering customers in France, Germany and Spain; it is not actual Nigerian banking data and should not be presented as such.*

## Repository layout

```
.
├── .editorconfig
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── data/
│   ├── raw/Churn_Modelling.csv          # source data (auto-downloaded, gitignored)
│   └── processed/churn_clean.csv        # cleaned + engineered, gitignored
├── src/
│   ├── config.py          # paths, seeds, business assumptions
│   ├── download.py        # data acquisition
│   ├── data_prep.py       # validation, cleaning, feature engineering
│   ├── eda.py             # descriptive tables and charts
│   ├── modeling.py        # tuning, calibration, evaluation
│   ├── financial.py       # exposure, cost matrix, threshold, sensitivity
│   ├── evaluate.py        # ROC / PR / calibration / confusion / segmentation
│   ├── interpret.py       # coefficients, permutation importance, SHAP
│   ├── report.py          # generates reports/REPORT.md from results
│   └── run_all.py         # one-command pipeline
├── outputs/
│   ├── figures/           # 19 generated charts (18 embedded above)
│   ├── tables/            # 22 result tables
│   ├── models/            # fitted pipelines + calibrators (gitignored)
│   └── *.json             # machine-readable results
└── reports/
    ├── REPORT.md          # standalone copy of the report above
    └── DATA_DICTIONARY.md # fields, features and business assumptions
```

Data files and fitted models are rebuilt by the pipeline and intentionally excluded from version control; figures, tables and result JSONs are committed so the README renders and every number stays auditable.

## About the `reports/` folder

The full report above is also kept as `reports/REPORT.md`, regenerated by `src/report.py` on every pipeline run, for readers who want a single file to export or print. `reports/DATA_DICTIONARY.md` holds the supporting reference — raw fields, dropped identifiers, engineered features, modelling roles and business assumptions — so the data decisions sit next to the analysis rather than being buried in code.
