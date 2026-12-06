# Data dictionary

## Source

**Bank Customer Churn Modelling** — a public teaching dataset of 10,000 retail banking customers in France, Germany and Spain. Downloaded from the `sharmaroshan/Churn-Modelling-Dataset` GitHub mirror of the Kaggle dataset (`Churn_Modelling.csv`), so no Kaggle credentials are required.

The data is a single cross-sectional snapshot. There is no time dimension, no transaction history and no intervention history.

---

## Raw columns

| Column | Type | Range / levels | Role | Notes |
|---|---|---|---|---|
| `RowNumber` | integer | 1–10,000 | **Dropped** | Row index, no signal |
| `CustomerId` | integer | 15,565,701–15,815,690 | **Dropped** | Identifier |
| `Surname` | string | 2,932 distinct | **Dropped** | Identifier, and a proxy for national origin — not a legitimate predictor |
| `CreditScore` | integer | 350–850 | Predictor | No missing or out-of-range values |
| `Geography` | categorical | France (5,014), Germany (2,509), Spain (2,477) | Predictor | |
| `Gender` | categorical | Female (4,543), Male (5,457) | Predictor | |
| `Age` | integer | 18–92 | Predictor | Churners mean 44.8, stayers 37.4 |
| `Tenure` | integer | 0–10 years | Predictor | Churn is almost flat in tenure |
| `Balance` | float | 0–250,898 | Predictor + exposure | 36% hold exactly zero |
| `NumOfProducts` | integer | 1–4 | Predictor | Strongly non-monotonic (see below) |
| `HasCrCard` | binary | 0 / 1 | Predictor | Weak |
| `IsActiveMember` | binary | 0 / 1 | Predictor | Strong |
| `EstimatedSalary` | float | 11.58–199,992 | Predictor | Weak on its own |
| `Exited` | binary | 0 / 1 | **Target** | 2,037 churned (20.37%) |

### Why the identifiers are dropped

`CustomerId` and `RowNumber` carry no generalisable information, and including them invites leakage. `Surname` is worse: it encodes national origin, and a model that learns "customers called X churn" is both useless out of sample and ethically indefensible. Dropping it also avoids a proxy-discrimination problem that the `Geography` variable already covers in an explicit, auditable way.

### The `NumOfProducts` anomaly

| Products | Customers | Churn rate |
|---:|---:|---:|
| 1 | 5,084 | 27.7% |
| 2 | 4,590 | 7.6% |
| 3 | 266 | 82.7% |
| 4 | 60 | 100.0% |

The relationship is not monotonic: two products is the safest state in the book, and three or four products is close to a death sentence. The 3–4 segments contain only 326 customers, so the estimates are noisy despite the dramatic rates. This pattern is preserved deliberately — a linear model is given a binned version of the variable so it can represent the shape, while the tree models find it unaided.

---

## Engineered features

All are computable from information available **before** any churn decision, so none leaks the target.

| Feature | Definition | Rationale |
|---|---|---|
| `ZeroBalance` | `Balance == 0` | A zero balance is a different relationship, not a small balance. Zero-balance customers churn at 13.8% versus 24.1% for deposit holders. |
| `BalanceToSalary` | `Balance / (EstimatedSalary + 1)` | Deposit intensity relative to income |
| `TenureRatio` | `Tenure / Age` | Tenure relative to age — ten years at 25 means something different from ten years at 60 |
| `Active_x_Products` | `IsActiveMember * NumOfProducts` | Activity matters through relationship depth; the interaction makes that explicit |
| `ProductsBin` | `1`, `2`, `3+` | **Logistic regression only.** Lets the linear model represent the non-monotonic product effect. Trees receive the ordinal `NumOfProducts` instead. |

---

## Modelling roles

| Role | Columns |
|---|---|
| Numeric predictors | `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `ZeroBalance`, `BalanceToSalary`, `TenureRatio`, `Active_x_Products` |
| Categorical predictors | `Geography`, `Gender` (+ `ProductsBin` for the linear model) |
| Target | `Exited` |
| Exposure measure | `Balance` (account balance — **not** revenue or profit) |

Preprocessing (standardisation for the linear model, one-hot encoding with the first level dropped) is fitted **inside** each cross-validation fold, so no information from the validation fold reaches the model.

---

## Business-case assumptions

Defined in `src/config.py` as `BusinessCase`. They are assumptions, not data — every financial result is conditional on them.

| Parameter | Value | Meaning |
|---|---:|---|
| `contact_cost` | $100 | Blended cost of a call, a fee review and a modest retention offer |
| `retention_success_rate` | 25% | Share of contacted genuine churners who stay |
| `net_margin_rate` | 2.0% | Annual net interest margin on deposits |
| `annual_fee_income` | $50 | Card, account and payments income independent of balance |
| `horizon_years` | 1 | One-year contribution horizon |

Per-customer contribution at risk:

```
V_i = (net_margin_rate × Balance_i + annual_fee_income) × horizon_years
```

---

## Known limitations

| Limitation | Consequence |
|---|---|
| Balance is a stock, not a flow | All exposure figures are deposit balances. Revenue at risk needs margin, fee, cost-to-serve and lifetime-value data. |
| Single snapshot | No trajectory, seasonality or prior-intervention effects |
| No intervention history | The 25% success rate is assumed, not measured; only a holdout experiment can pin it down |
| Three European markets | Must be revalidated locally before use in any other market, including Nigeria |
| Observational data | Associations, not causal effects |
| Small high-risk tail | 326 customers in the 3–4 product segments |
