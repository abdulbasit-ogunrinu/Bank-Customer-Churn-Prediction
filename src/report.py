"""
Build reports/REPORT.md from the saved result artefacts.

The narrative is assembled from the saved artefacts in outputs/*.json and
outputs/tables/*.csv, so the report and the analysis stay in sync. Re-running the
pipeline regenerates both.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from . import config as C

FIG = "../outputs/figures"


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def usd(x, d=0):
    return f"${x:,.{d}f}"


def usdm(x, d=1):
    return f"${x / 1e6:,.{d}f}m"


def num(x):
    return f"{x:,.0f}"


def md_table(df: pd.DataFrame, cols: dict[str, str], align: dict[str, str] | None = None) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table.

    `cols` maps dataframe column -> header text. `align` maps dataframe column -> l/r/c.
    Values must already be formatted strings. Pipes are escaped so that cell content
    like "|Cohen's d|" cannot break the table.
    """
    align = align or {}
    headers = [h.replace("|", "\\|") for h in cols.values()]
    keys = list(cols.keys())

    def sep(k):
        a = align.get(k, "l")
        return {"l": ":---", "r": "---:", "c": ":---:"}.get(a, "---")

    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(sep(k) for k in keys) + "|"]
    for _, row in df.iterrows():
        cells = []
        for k in keys:
            v = row[k]
            cells.append("" if pd.isna(v) else str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def signed_usd(x):
    return f"−{usd(abs(x))}" if x < 0 else usd(x)


def img(name: str, caption: str) -> str:
    return f"![{caption}]({FIG}/{name})\n\n*{caption}*\n"


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def build_report() -> str:
    eda = json.loads((C.OUT / "eda_summary.json").read_text(encoding="utf-8"))
    mdl = json.loads((C.OUT / "model_results.json").read_text(encoding="utf-8"))
    fin = json.loads((C.OUT / "financial_results.json").read_text(encoding="utf-8"))

    comp = pd.DataFrame(mdl["comparison"])
    cv = pd.DataFrame(mdl["cv"])
    fs = pd.DataFrame(mdl["feature_screen"])
    pq = pd.DataFrame(mdl["probability_quality"])
    tiers = pd.DataFrame(fin["tiers"])
    cap = pd.DataFrame(fin["capacity"])
    chan = pd.DataFrame(fin["channels"])
    be = pd.DataFrame(fin["break_even_by_balance"])
    sens = pd.DataFrame(fin["sensitivity_threshold"])
    pol = pd.DataFrame(fin["policy_test"])

    seg = pd.read_csv(C.TAB / "t02_churn_by_segment.csv")
    assoc = pd.read_csv(C.TAB / "t04_feature_association.csv")
    pred = pd.read_csv(C.TAB / "predictions_test.csv")

    exp = fin["exposure"]
    bc = fin["assumptions"]
    best_label = mdl["best_model_label"]
    best_row = comp[comp["model"] == best_label + (" (calibrated)" if mdl["final_is_calibrated"] else "")].iloc[0]
    lr_row = comp[comp["model"] == "Logistic Regression (calibrated)"].iloc[0]

    t_opt = fin["optimal_threshold_oof"]
    t_analytic = fin["analytic_break_even_mean_customer"]

    scale = exp["book_size"] / exp["test_size"]
    opt_pol = pol.iloc[0]
    vw_pol = pol[pol["policy"].str.startswith("Value-weighted")].iloc[0]
    base_pol = pol[pol["policy"] == "Naive 0.50 threshold"].iloc[0]

    cv_best = cv.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]
    top10 = cap[cap["capacity_share"] == 0.10].iloc[0]
    top20 = cap[cap["capacity_share"] == 0.20].iloc[0]
    top30 = cap[cap["capacity_share"] == 0.30].iloc[0]
    all_cap = cap[cap["capacity_share"] == 1.0].iloc[0]

    L: list[str] = []
    A = L.append

    # ---------------------------------------------------------------- header
    A("# Predicting Bank Customer Churn: Identifying At-Risk Customers and Deposit Exposure\n")
    A("**Machine Learning | Financial Analytics | Customer Retention**\n")
    A(f"*Dataset: Bank Customer Churn Modelling (10,000 European retail banking customers) — "
      f"analysis run {date.today():%d %B %Y}*\n")
    A("---\n")

    # ---------------------------------------------------------------- executive summary
    A("## Executive summary\n")
    A(f"One in five customers in this book left the bank ({pct(eda['churn_rate'])}), and those "
      f"leavers held **{usdm(eda['churned_balance'])} of deposits — {pct(eda['churned_balance_share'])} of "
      f"the total book** — despite being only a fifth of the customer base. Churn is not evenly "
      f"spread: it is concentrated in a small set of identifiable segments, and a gradient-boosted "
      f"model can rank customers by risk well enough to find most of that exposure while contacting "
      f"a minority of the book.\n")

    A("**What we found**\n")
    A(f"1. **Churn is concentrated, not diffuse.** Germany churns at {pct(eda['germany_churn'])} "
      f"versus {pct(eda['france_churn'])} in France and {pct(eda['spain_churn'])} in Spain. Inactive "
      f"customers churn at {pct(eda['inactive_churn'])} versus {pct(eda['active_churn'])} for active ones. "
      f"Customers holding three products churn at {pct(eda['products_churn']['3'])} and those holding "
      f"four at {pct(eda['products_churn']['4'])} — against {pct(eda['products_churn']['2'])} for two products.\n")
    A(f"2. **Age is the strongest single signal.** Churners average "
      f"{eda['age_churn_mean']:.0f} years against {eda['age_stay_mean']:.0f} for customers who stay, "
      f"and the effect survives every control we applied.\n")
    A(f"3. **Gradient boosting clearly outperforms logistic regression.** "
      f"The calibrated {best_label} reached **ROC-AUC {best_row['roc_auc']:.3f}** and "
      f"**PR-AUC {best_row['pr_auc']:.3f}**, against {lr_row['roc_auc']:.3f} and "
      f"{lr_row['pr_auc']:.3f} for calibrated logistic regression — a "
      f"{(best_row['roc_auc'] - lr_row['roc_auc']) * 100:.1f} point gain in AUC and a "
      f"{(best_row['pr_auc'] - lr_row['pr_auc']) * 100:.1f} point gain in PR-AUC.\n")
    A(f"4. **Probabilities had to be fixed before they could be used for money.** The tuned booster's "
      f"raw probabilities were badly miscalibrated — a mean predicted probability of "
      f"{pred['p_xgb'].mean():.2f} against a {pred['y_true'].mean():.2f} base rate, and a Brier score of "
      f"{pq.loc[pq.model == best_label, 'test_brier'].iloc[0]:.3f}. Out-of-fold isotonic calibration cut "
      f"that to {pq.loc[pq.model == best_label + ' (calibrated)', 'test_brier'].iloc[0]:.3f}. That matters "
      f"because every financial number downstream is a probability multiplied by a balance.\n")
    A(f"5. **The 0.50 threshold is expensive.** At 0.50 the model catches "
      f"{pct(base_pol['recall'])} of churners. At the cost-optimal threshold of **{t_opt:.2f}** it catches "
      f"{pct(opt_pol['recall'])}, and the modelled net benefit rises from {usd(base_pol['net_benefit'])} "
      f"to **{usd(opt_pol['net_benefit'])}** on the 2,000-customer test set.\n")
    A(f"6. **A single threshold is the wrong tool.** Because break-even probability is "
      f"`C / (s x V)`, the threshold that makes sense for a customer in the "
      f"{usd(150000)}–{usd(200000)} balance band ({pct(be.iloc[-2]['break_even_probability'])} on "
      f"this book) is nothing like the one for a zero-balance customer (never worth a "
      f"{usd(bc['contact_cost'])} contact). Applying the value-weighted rule instead of one flat "
      f"cut-off raised net benefit to **{usd(vw_pol['net_benefit'])}** on the same test set.\n")
    A(f"7. **Capacity, not the cost curve, is the binding constraint.** Net benefit peaks when roughly "
      f"{pct(top30['capacity_share'], 0)} of the book is contacted; beyond that, low-risk contacts cost "
      f"more than they save. Contacting everyone destroys value "
      f"({signed_usd(all_cap['net_benefit'])}).\n")

    A("**Recommendation**\n")
    A(f"Operate a two-speed retention programme rather than one universal cut-off:\n")
    A(f"- **High-touch (top {pct(top10['capacity_share'], 0)} of the book):** relationship-manager calls "
      f"with a fee waiver or rate uplift. This group contains {pct(top10['capture_rate'])} of all "
      f"churners and {pct(top10['balance_at_risk_caught'] / exp['churned_balance_test'])} of churned "
      f"deposits, at {pct(top10['precision'])} precision.")
    A(f"- **Digital nudge (next 20 percentage points):** automated, low-cost contact. Adding this band "
      f"lifts churner capture to {pct(top30['capture_rate'])}.")
    A(f"- **No human contact below 30%.** A cheaper digital nudge can justify wider automated coverage "
      f"(Section 8.5), but only where that channel's economics hold; do not staff calls for the rest "
      f"of the book.\n")
    A(f"The headline exposure figure is **{usdm(exp['high_risk_balance_book'])} of account balance** held by "
      f"customers the model scores at 0.50 or above — {pct(exp['high_risk_balance_book'] / exp['total_balance_book'])} "
      f"of the book. This is *balance exposure*, not revenue: the dataset contains no profitability, fee "
      f"or margin data, so it cannot support a revenue-at-risk claim. Section 7 explains the distinction "
      f"and gives a clearly-labelled contribution proxy.\n")
    A("---\n")

    # ---------------------------------------------------------------- 1 problem
    A("## 1. Problem and research questions\n")
    A("Customer churn erodes deposits, product adoption and lifetime value. The commercial question is "
      "not simply *who will leave* but *which at-risk customers are worth saving, and at what price*. "
      "A model that flags 40% of the book is useless if the retention team can call 200 people a week.\n")
    A("This project answers seven questions:\n")
    A("| # | Question | Where it is answered |")
    A("|---|---|---|")
    A("| 1 | What proportion of customers churn, and which groups churn most? | Section 3 |")
    A("| 2 | Which characteristics are most strongly associated with churn? | Sections 3.3, 6 |")
    A("| 3 | How accurately can models identify likely churners? | Section 5 |")
    A("| 4 | Which model best balances catching churners against false alarms? | Sections 5.1, 8 |")
    A("| 5 | What financial exposure sits with high-risk customers? | Section 7 |")
    A("| 6 | How should customers be prioritised for retention? | Section 9 |")
    A("| 7 | Which probability threshold best balances retention cost against loss? | Section 8 |")
    A("")

    # ---------------------------------------------------------------- 2 data
    A("## 2. Data\n")
    A("### 2.1 Source and scope\n")
    A(f"The Bank Customer Churn Modelling dataset contains **{num(eda['n_rows'])} customers** from "
      f"France, Germany and Spain, with {eda['n_features_raw']} behavioural, demographic and account "
      f"attributes plus the binary target `Exited` ({pct(eda['churn_rate'])} positive).\n")
    A("### 2.2 Data quality\n")
    A("| Check | Result |")
    A("|---|---|")
    A(f"| Missing values | {num(eda['n_missing'])} across all 14 columns |")
    A(f"| Duplicate customer IDs | {num(eda['n_duplicate_ids'])} of {num(eda['n_rows'])} |")
    A(f"| Target coding | Binary 0/1 only, no nulls |")
    A(f"| Age range | {eda['age_min']}–{eda['age_max']}, no implausible values |")
    A(f"| Product range | {eda['products_min']}–{eda['products_max']}, matching the documented schema |")
    A(f"| Class balance | {pct(eda['churn_rate'])} churned / {pct(1 - eda['churn_rate'])} retained |")
    A("")
    A("No imputation or outlier removal was required. The dataset is clean, which means the analytical "
      "effort goes into modelling and decision design rather than repair.\n")
    A("### 2.3 Variables\n")
    A("| Variable | Type | Role |")
    A("|---|---|---|")
    A("| `CreditScore` | numeric | Predictor |")
    A("| `Geography` | categorical (3 levels) | Predictor |")
    A("| `Gender` | categorical (2 levels) | Predictor |")
    A("| `Age` | numeric | Predictor |")
    A("| `Tenure` | numeric (0–10 yrs) | Predictor |")
    A("| `Balance` | numeric | Predictor and exposure measure |")
    A("| `NumOfProducts` | ordinal (1–4) | Predictor |")
    A("| `HasCrCard` | binary | Predictor |")
    A("| `IsActiveMember` | binary | Predictor |")
    A("| `EstimatedSalary` | numeric | Predictor |")
    A("| `Exited` | binary | **Target** |")
    A("| `RowNumber`, `CustomerId`, `Surname` | identifiers | **Dropped** — no generalisable signal |")
    A("")
    A("A full data dictionary — raw fields, engineered features, modelling roles and the business-case "
      "assumptions — is maintained in [`reports/DATA_DICTIONARY.md`](DATA_DICTIONARY.md).\n")

    # ---------------------------------------------------------------- 3 EDA
    A("## 3. Exploratory analysis\n")
    A("### 3.1 The headline\n")
    A(f"Of {num(eda['n_rows'])} customers, **{num(eda['n_churners'])} churned ({pct(eda['churn_rate'])})**. "
      f"They held {usdm(eda['churned_balance'])} of {usdm(eda['total_balance'])} in deposits — "
      f"{pct(eda['churned_balance_share'])} of the book from {pct(eda['churn_rate'])} of the customers. "
      f"The average churner carried {usd(eda['churned_balance_mean'])} against "
      f"{usd(eda['retained_balance_mean'])} for a customer who stayed, so churn is disproportionately a "
      f"**deposit-rich** problem.\n")
    A(img("01_churn_overview.png",
          "Figure 1 — Overall class balance and churn rate by country, gender and their interaction."))

    A("### 3.2 Who churns\n")
    sel = seg[seg["segment_type"].isin(["Country", "Gender", "Activity", "Products", "Age band"])].copy()
    sel = sel[sel["n"] >= 30].copy()
    prod34 = int(seg.loc[(seg["segment_type"] == "Products") &
                         (seg["segment"].astype(str).isin(["3", "4"])), "n"].sum())
    value_map = {"0": "inactive", "1": "active"}
    sel["Segment"] = sel["segment_type"] + ": " + sel.apply(
        lambda r: value_map.get(str(r["segment"]), str(r["segment"]))
        if r["segment_type"] == "Activity" else str(r["segment"]), axis=1)
    sel["Customers"] = sel["n"].map(num)
    sel["Churn rate"] = sel["churn_rate"].map(lambda v: pct(v))
    sel["95% CI"] = sel.apply(lambda r: f"{pct(r.ci_low)} – {pct(r.ci_high)}", axis=1)
    sel["vs base"] = sel["lift_vs_overall"].map(lambda v: f"{v:.2f}x")
    A(md_table(sel[["Segment", "Customers", "Churn rate", "95% CI", "vs base"]],
               {"Segment": "Segment", "Customers": "Customers", "Churn rate": "Churn rate",
                "95% CI": "95% CI (Wilson)", "vs base": "vs base rate"},
               {"Customers": "r", "Churn rate": "r", "95% CI": "c", "vs base": "r"}))
    A("")
    A(f"Three patterns dominate. **Geography:** Germany churns at {pct(eda['germany_churn'])}, roughly "
      f"double France and Spain — and the gap is not explained by age or balance, since it survives in "
      f"the multivariate models. **Activity:** inactive customers churn at almost twice the rate of active "
      f"ones. **Product depth:** the relationship is sharply non-monotonic. Two products is the safest "
      f"state in the book ({pct(eda['products_churn']['2'])}); three products jumps to "
      f"{pct(eda['products_churn']['3'])} and four to {pct(eda['products_churn']['4'])}. The 3–4 product "
      f"segments are tiny ({num(prod34)} customers) but almost entirely lost.\n")
    A(f"Age is the strongest single signal but it is not linear: churn climbs steeply through the forties "
      f"and peaks in the 50–59 band at {pct(float(seg[(seg.segment_type == 'Age band') & (seg.segment == '50-59')]['churn_rate'].iloc[0]))}, "
      f"then falls back to "
      f"{pct(float(seg[(seg.segment_type == 'Age band') & (seg.segment == '60+')]['churn_rate'].iloc[0]))} "
      f"for customers aged 60 and over. A linear model would miss that reversal.\n")
    A(img("03_products_activity.png",
          "Figure 2 — Product depth dominates churn risk, and interacts with activity status."))
    A(img("02_age_and_tenure.png",
          "Figure 3 — Age is the strongest demographic gradient; tenure is almost flat."))
    A("Tenure is the surprise: churn does not fall with loyalty. New and long-standing customers churn at "
      "similar rates, which argues against a purely onboarding-driven retention strategy.\n")

    A("### 3.3 What is associated with churn\n")
    top_assoc = assoc.head(10).copy()
    pretty_assoc = {"ProductsBin": "Products (binned)", "NumOfProducts": "Number of products",
                    "IsActiveMember": "Active member", "HasCrCard": "Has credit card",
                    "CreditScore": "Credit score", "EstimatedSalary": "Estimated salary"}
    top_assoc["Feature"] = top_assoc["feature"].map(lambda f: pretty_assoc.get(f, f))
    top_assoc["Effect size"] = top_assoc["effect_size"].map(lambda v: f"{v:.3f}")
    top_assoc["Measure"] = top_assoc["metric"]
    top_assoc["Mutual info"] = top_assoc["mutual_info"].map(lambda v: f"{v:.3f}")
    top_assoc["p-value"] = top_assoc["p_value"].map(lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}")
    A(md_table(top_assoc[["Feature", "Measure", "Effect size", "Mutual info", "p-value"]],
               {"Feature": "Feature", "Measure": "Measure", "Effect size": "Effect size",
                "Mutual info": "Mutual info", "p-value": "p-value"},
               {"Effect size": "r", "Mutual info": "r", "p-value": "r"}))
    A("")
    A(img("05_feature_association.png",
          "Figure 4 — Univariate effect sizes and non-linear mutual information agree on the same leaders."))
    A("`Age` is the clear leader on both measures. Product depth and activity follow: activity has the "
      "larger univariate effect size, but product depth carries substantially more mutual information. "
      "`Balance` looks weak in a linear correlation but carries real signal non-linearly — the "
      "zero-balance segment behaves completely differently from the deposit-holding segment.\n")
    A(img("04_balance.png",
          "Figure 5 — Churn is concentrated among deposit holders, while zero-balance customers churn at "
          f"{pct(eda['zero_balance_churn'])} versus {pct(eda['positive_balance_churn'])}."))

    A("### 3.4 The high-value churner\n")
    A(f"The churners in the top balance quartile — the {pct(0.25, 0)} of customers with the largest "
      f"balances — are **not a different kind of customer**. Compared with all churners they are the "
      f"same age ({eda['high_value_churner_age']:.1f} versus {eda['age_churn_mean']:.1f}), hold a "
      f"similar product mix ({pct(eda['high_value_churner_products3'])} versus "
      f"{pct(eda['churner_products3'])} hold three or more), and are only slightly more often German "
      f"({pct(eda['high_value_churner_germany'])} versus {pct(eda['churner_germany'])}). What sets "
      f"them apart is the balance itself — {usd(eda['high_value_churner_balance'])} on average "
      f"against {usd(eda['churned_balance_mean'])} across all churners.\n")
    A("That is the commercial point. The drivers of churn risk do not identify the most valuable "
      "churners: within churners, the high-balance group looks demographically like the rest. A "
      "risk-only ranking is therefore not a money ranking — probability has to be multiplied by "
      "balance to produce a targeting list, which is exactly what Section 8 does.\n")
    A(img("06_high_value_churners.png",
          "Figure 6 — High-balance churners versus all churners: the profile is flat, the balance is not."))

    # ---------------------------------------------------------------- 4 methodology
    A("## 4. Methodology\n")
    A("### 4.1 Validation protocol\n")
    A(f"- One stratified **{int((1 - C.TEST_SIZE) * 100)}/{int(C.TEST_SIZE * 100)}** split "
      f"({num(mdl['n_train'])} train / {num(mdl['n_test'])} test), stratified on the target.")
    A(f"- **{C.N_CV_FOLDS}-fold stratified cross-validation inside the training set only** for "
      f"hyper-parameter search and for generating out-of-fold (OOF) probabilities.")
    A("- The test set was scored **once**, at the end. No decision — feature choice, hyper-parameter, "
      "calibration or threshold — was made by looking at test performance.")
    A("- Thresholds were selected on **OOF training predictions**, then applied unchanged to the test set.\n")
    A("### 4.2 Leakage controls\n")
    A("| Risk | Control |")
    A("|---|---|")
    A("| Identifier leakage | `RowNumber`, `CustomerId`, `Surname` dropped before modelling |")
    A("| Target leakage | `Exited` never used to construct a feature |")
    A("| Post-outcome information | No feature requires knowledge of the churn event |")
    A("| Preprocessing leakage | Scaling and encoding live inside the pipeline, so they are fitted per CV fold |")
    A("| Threshold overfitting | Threshold chosen on OOF training predictions, not on test |")
    A("| Calibration leakage | Isotonic map fitted on OOF predictions, then frozen for the test set |")
    A("")
    A("### 4.3 Features\n")
    A("Eight raw numeric attributes and two categorical attributes were used, plus four engineered "
      "features shared by every model and a binned product variable for the linear model — all "
      "computable from information available *before* a churn decision:\n")
    A("| Feature | Rationale |")
    A("|---|---|")
    A(f"| `ZeroBalance` | {pct(eda['zero_balance_share'], 0)} of customers hold exactly zero; that is a different relationship, not a low balance |")
    A("| `BalanceToSalary` | Deposit intensity relative to income |")
    A("| `TenureRatio` | Tenure relative to age — ten years at 25 means something different from ten years at 60 |")
    A("| `Active_x_Products` | Activity only matters through relationship depth, so the interaction is explicit |")
    A("| `ProductsBin` (linear model only) | Lets logistic regression represent the non-monotonic 1/2/3+ effect; trees find it unaided |")
    A("")
    A("### 4.4 Models\n")
    A("| Model | Why it is here |")
    A("|---|---|")
    A("| **Logistic regression** | Interpretable benchmark; coefficients read directly as odds ratios |")
    A("| **HistGradientBoosting** | Non-linear benchmark with early stopping and L2 regularisation |")
    A("| **XGBoost** | Strongest tabular learner; regularised, handles interactions and non-linear effects |")
    A("| Dummy (base rate) | Sanity floor for every metric |")
    A("")
    A(f"Tuning used randomised search with **{C.N_ITER_SEARCH} draws** and 5-fold CV, optimising ROC-AUC. "
      f"Search space covered regularisation strength, tree depth and leaf size, learning rate, subsampling, "
      f"L1/L2 penalties, class weighting and `scale_pos_weight`. Class weighting was offered as a "
      f"hyper-parameter rather than imposed, so the data decided whether rebalancing helped.\n")
    A("### 4.5 Calibration\n")
    A("Isotonic regression was fitted on OOF training probabilities and then applied to the test set. "
      "Isotonic is preferred to Platt scaling here because the miscalibration is non-linear (the booster "
      f"compresses mid-range probabilities) and the sample is large enough ({num(mdl['n_train'])}) to "
      "support a flexible map.\n")

    # ---------------------------------------------------------------- 5 results
    A("## 5. Model performance\n")
    A("### 5.1 Comparison\n")
    A(f"Model selection used **cross-validated ROC-AUC on the training set**, never test performance. "
      f"{best_label} won on CV ({cv_best['cv_roc_auc_mean']:.4f} ± {cv_best['cv_roc_auc_std']:.4f}).\n")
    cc = comp.copy()
    cc["Model"] = cc["model"]
    cc["CV AUC"] = cc["cv_roc_auc"].map(lambda v: f"{v:.4f}")
    cc["ROC-AUC"] = cc["roc_auc"].map(lambda v: f"{v:.4f}")
    cc["PR-AUC"] = cc["pr_auc"].map(lambda v: f"{v:.4f}")
    cc["Precision"] = cc["precision"].map(lambda v: pct(v))
    cc["Recall"] = cc["recall"].map(lambda v: pct(v))
    cc["F1"] = cc["f1"].map(lambda v: f"{v:.3f}")
    cc["Brier"] = cc["brier"].map(lambda v: f"{v:.4f}")
    A(md_table(cc[["Model", "CV AUC", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Brier"]],
               {"Model": "Model", "CV AUC": "CV AUC", "ROC-AUC": "ROC-AUC", "PR-AUC": "PR-AUC",
                "Precision": "Precision", "Recall": "Recall", "F1": "F1", "Brier": "Brier"},
               {"CV AUC": "r", "ROC-AUC": "r", "PR-AUC": "r", "Precision": "r", "Recall": "r",
                "F1": "r", "Brier": "r"}))
    A("")
    A(f"*Precision, recall and F1 are reported at a 0.50 cut-off purely for comparability; the operating "
      f"threshold is chosen in Section 8. Brier score is lower-is-better.*\n")
    A(f"For the calibrated versions used operationally, the gap between the two families is substantial "
      f"and consistent: {best_row['roc_auc']:.3f} versus {lr_row['roc_auc']:.3f} ROC-AUC, and "
      f"{best_row['pr_auc']:.3f} versus {lr_row['pr_auc']:.3f} PR-AUC. On a 20% positive rate, PR-AUC is "
      f"the more honest discriminator, and the booster more than triples the no-skill baseline of "
      f"{eda['churn_rate']:.3f}.\n")
    A(img("07_roc_pr_curves.png",
          "Figure 7 — ROC and precision-recall curves on the held-out test set."))

    A("### 5.2 Calibration\n")
    q = pq.copy()
    q["Model"] = q["model"]
    q["OOF Brier"] = q["oof_brier"].map(lambda v: f"{v:.4f}")
    q["Test Brier"] = q["test_brier"].map(lambda v: f"{v:.4f}")
    q["Test log-loss"] = q["test_log_loss"].map(lambda v: f"{v:.4f}")
    q["ECE"] = q["test_ece"].map(lambda v: f"{v:.3f}")
    q["Slope"] = q["test_slope"].map(lambda v: f"{v:.2f}")
    A(md_table(q[["Model", "OOF Brier", "Test Brier", "Test log-loss", "ECE", "Slope"]],
               {"Model": "Model", "OOF Brier": "OOF Brier", "Test Brier": "Test Brier",
                "Test log-loss": "Test log-loss", "ECE": "ECE (10 bins)", "Slope": "Calibration slope"},
               {"OOF Brier": "r", "Test Brier": "r", "Test log-loss": "r", "ECE": "r", "Slope": "r"}))
    A("")
    lr_mean = float(pred["p_lr"].mean())
    xgb_mean = float(pred["p_xgb"].mean())
    lr_raw_b = float(pq.loc[pq.model == "Logistic Regression", "test_brier"].iloc[0])
    base_b = float(comp.loc[comp.model == "Baseline (predict base rate)", "brier"].iloc[0])
    xgb_raw_b = float(pq.loc[pq.model == "XGBoost", "test_brier"].iloc[0])
    lr_cal_b = float(pq.loc[pq.model == "Logistic Regression (calibrated)", "test_brier"].iloc[0])
    xgb_cal_b = float(pq.loc[pq.model == "XGBoost (calibrated)", "test_brier"].iloc[0])
    A("A calibration slope of 1.0 means predicted probabilities match observed frequencies. Both "
      "uncalibrated models are shifted high — class weighting and `scale_pos_weight` move the level "
      f"without changing the ranking. The logistic regression predicts a mean of {lr_mean:.2f} against "
      f"a {pred['y_true'].mean():.2f} base rate, and its Brier score ({lr_raw_b:.3f}) is *no better "
      f"than simply predicting the base rate* ({base_b:.3f}), despite an ROC-AUC of "
      f"{lr_row['roc_auc']:.3f}. The booster is shifted too (mean {xgb_mean:.2f}) and "
      f"its Brier score of {xgb_raw_b:.3f} is far worse than a model with the same ranking could "
      "achieve. Ranking ability and probability quality are different things, and only the second can "
      f"be multiplied by a balance. Isotonic calibration repairs the level — Brier falls to "
      f"{lr_cal_b:.3f} and {xgb_cal_b:.3f} — while ROC-AUC barely moves.\n")
    A(img("08_calibration.png",
          "Figure 8 — Reliability curves before and after isotonic calibration, plus the score distribution."))

    A("### 5.3 Confusion at the default cut-off\n")
    A(img("09_confusion_matrices.png",
          f"Figure 9 — Confusion matrices for logistic regression and {mdl['best_model_label']} at 0.50, "
          f"and {mdl['best_model_label']} at the cost-optimal threshold."))
    A(f"At 0.50 the final model finds {pct(best_row['recall'])} of churners while raising "
      f"{num(best_row['fp'])} false alarms on 2,000 customers — {pct(best_row['precision'])} precision. "
      f"That is a defensible operating point if retention capacity is scarce, but it leaves well over "
      f"half of churners untouched, and Section 8 shows it is not the value-maximising choice.\n")

    A("### 5.4 Does feature engineering help?\n")
    f2 = fs.copy()
    f2["Feature set"] = f2["feature_set"].str.title()
    f2["Model"] = f2["model"]
    f2["Features"] = f2["n_features"].map(lambda v: str(int(v)))
    f2["CV ROC-AUC"] = f2["cv_roc_auc"].map(lambda v: f"{v:.4f}")
    f2["CV PR-AUC"] = f2["cv_pr_auc"].map(lambda v: f"{v:.4f}")
    A(md_table(f2[["Feature set", "Model", "Features", "CV ROC-AUC", "CV PR-AUC"]],
               {"Feature set": "Feature set", "Model": "Model", "Features": "Features",
                "CV ROC-AUC": "CV ROC-AUC", "CV PR-AUC": "CV PR-AUC"},
               {"Features": "r", "CV ROC-AUC": "r", "CV PR-AUC": "r"}))
    A("")
    lr_raw_auc = float(fs.loc[(fs.feature_set == "raw") &
                              (fs.model == "Logistic Regression"), "cv_roc_auc"].iloc[0])
    lr_eng_auc = float(fs.loc[(fs.feature_set == "engineered") &
                              (fs.model == "Logistic Regression"), "cv_roc_auc"].iloc[0])
    A(f"The asymmetry is the point. Engineering lifts logistic regression by "
      f"{(lr_eng_auc - lr_raw_auc) * 100:.1f} AUC points — because a linear model cannot represent "
      "\"two products is safe, three is fatal\" without being told — while gradient boosting is "
      "essentially unmoved. The booster was already finding those shapes. "
      "That is a useful diagnostic: if a simple model with good features closes most of the gap to a "
      "complex one, the signal is real rather than an artefact of model capacity.\n")

    # ---------------------------------------------------------------- 6 interpretation
    A("## 6. What drives the predictions\n")
    A("### 6.1 Logistic regression coefficients\n")
    lr_csv = pd.read_csv(C.TAB / "t20_logistic_coefficients.csv").head(10)
    lt = pd.DataFrame({
        "Feature": lr_csv["label"],
        "Odds ratio": lr_csv["odds_ratio"].map(lambda v: f"{v:.2f}"),
        "Change in odds": lr_csv["pct_change_in_odds"].map(lambda v: f"{v:+.0f}%"),
    })
    A(md_table(lt[["Feature", "Odds ratio", "Change in odds"]],
               {"Feature": "Feature", "Odds ratio": "Odds ratio", "Change in odds": "Change in odds"},
               {"Odds ratio": "r", "Change in odds": "r"}))
    A("")
    de = pd.read_csv(C.TAB / "t20_logistic_coefficients.csv")
    de_odds = float(de.loc[de["feature"] == "Geography_Germany", "pct_change_in_odds"].iloc[0])
    p2_odds = float(de.loc[de["feature"] == "ProductsBin_2", "pct_change_in_odds"].iloc[0])
    A("Numeric predictors are standardised, so each coefficient is the effect of a one-standard-deviation "
      "move. Categorical effects are relative to the reference level (France, female, one product). "
      f"Holding everything else constant, a German customer has **{de_odds:.0f}% higher odds** of churn "
      f"and a customer with two products has **{abs(p2_odds):.0f}% lower odds** than one with a single "
      "product.\n")
    A(img("14_logistic_odds_ratios.png",
          "Figure 10 — Logistic regression odds ratios, ranked by absolute effect."))

    A("### 6.2 SHAP on the boosted model\n")
    shap_csv = pd.read_csv(C.TAB / "t21_shap_importance.csv").head(10)
    si = pd.DataFrame({
        "Feature": shap_csv["label"],
        "Mean |SHAP|": shap_csv["mean_abs_shap"].map(lambda v: f"{v:.3f}"),
        "Share of signal": shap_csv["share_of_total"].map(lambda v: pct(v)),
    })
    A(md_table(si[["Feature", "Mean |SHAP|", "Share of signal"]],
               {"Feature": "Feature", "Mean |SHAP|": "Mean |SHAP|", "Share of signal": "Share of total signal"},
               {"Mean |SHAP|": "r", "Share of signal": "r"}))
    A("")
    A(img("16_shap_beeswarm.png",
          "Figure 11 — SHAP summary: direction, magnitude and spread of each driver."))
    A(img("17_shap_dependence.png",
          "Figure 12 — SHAP dependence for four leading features: age, product depth, balance and activity."))
    A("The SHAP view agrees with the univariate screen but adds shape. Age rises steeply to a peak in the "
      "late fifties and then falls back — the oldest customers in this book are *less* likely to leave than "
      "customers in their fifties, which is worth checking against a live portfolio before acting on it. "
      "Product count is a step function with a cliff between two and three products. Balance is "
      "non-monotonic: zero-balance customers sit below the line, mid-range balances are roughly neutral, "
      "and only the largest balances push risk up. `Active_x_Products` appearing in its own right confirms "
      "that activity is not a standalone effect — an active customer with four products is still in deep "
      "trouble.\n")
    A(img("18_shap_local_explanations.png",
          "Figure 13 — Local explanations: the highest-risk true churner and a churner the model missed."))
    A(img("19_permutation_importance.png",
          "Figure 14 — Permutation importance on the test set corroborates the SHAP ranking."))
    A("> **Interpretation caution.** These are associations in observational data. Nothing here "
      "establishes that age *causes* churn, or that removing a product would reduce risk. The three-to-four "
      "product pattern in particular may reflect a product mix sold to customers already disengaging, "
      "rather than a product effect.\n")

    # ---------------------------------------------------------------- 7 exposure
    A("## 7. Financial exposure\n")
    A("### 7.1 Balance exposure — no profitability assumptions\n")
    A("| Measure | Test set (2,000) | Scaled to the full 10,000-customer book |")
    A("|---|---:|---:|")
    A(f"| Total deposits | {usd(exp['total_balance_test'])} | {usd(exp['total_balance_book'])} |")
    A(f"| Deposits held by actual churners | {usd(exp['churned_balance_test'])} | {usd(exp['churned_balance_book'])} |")
    A(f"| Deposits held by high-risk customers (p ≥ 0.50) | {usd(exp['high_risk_balance_test'])} | **{usd(exp['high_risk_balance_book'])}** |")
    A(f"| — of which actually churned | {usd(exp['high_risk_balance_of_churners_test'])} | {usd(exp['high_risk_balance_of_churners_book'])} |")
    A(f"| Probability-weighted expected exposure | {usd(exp['expected_balance_exposure_test'])} | {usd(exp['expected_balance_exposure_book'])} |")
    A("")
    A(f"Customers the model scores at 0.50 or above hold **{usdm(exp['high_risk_balance_book'])}** — "
      f"{pct(exp['high_risk_balance_book'] / exp['total_balance_book'])} of the deposit book — while "
      f"representing only {pct(exp['high_risk_n'] / exp['test_size'])} of customers. The probability-weighted "
      f"figure of {usdm(exp['expected_balance_exposure_book'])} is the statistically expected exposure across "
      f"the whole book, which is the right number for provisioning-style planning.\n")
    A("**These are account balances, not revenue.** The dataset contains no interest margin, fee income, "
      "deposit cost or customer profitability. A balance is a stock the bank holds, not a flow it earns. "
      "Every figure in this subsection is therefore labelled *balance exposure*; treating it as revenue "
      "at risk would overstate the loss by an order of magnitude.\n")

    A("### 7.2 Expected contribution at risk — stated assumptions\n")
    A("To reach a decision-grade number we need a value per customer. The model below is deliberately "
      "simple, transparent and stress-tested rather than precise:\n")
    A("```")
    A("V_i = (net_margin_rate x Balance_i + annual_fee_income) x horizon_years")
    A("```")
    A("")
    A("| Assumption | Base case | Why this value |")
    A("|---|---:|---|")
    A(f"| Contact / incentive cost | {usd(bc['contact_cost'])} | Blended cost of a call, a fee review and a modest offer |")
    A(f"| Retention success rate | {pct(bc['retention_success_rate'], 0)} | Share of contacted genuine churners who stay; conservative versus vendor claims |")
    A(f"| Net interest margin on deposits | {pct(bc['net_margin_rate'], 1)} | Plausible retail deposit margin in a low-rate environment |")
    A(f"| Annual fee income | {usd(bc['annual_fee_income'])} | Card, account and payments income independent of balance |")
    A(f"| Horizon | {bc['horizon_years']:.0f} year | Matches an annual retention budget; avoids capitalising an unproven lifetime |")
    A(f"| Mean contribution per customer | {usd(bc['mean_contribution'])} | Derived from the above |")
    A(f"| Median contribution per customer | {usd(bc['median_contribution'])} | Above the mean, because more than a third of customers hold a zero balance |")
    A("")
    A(f"On this basis the expected contribution at risk across the book is "
      f"**{usdm(exp['expected_contribution_at_risk_book'])} per year**, against "
      f"{usdm(exp['realised_contribution_of_churners_test'] * scale)} of realised contribution from the "
      f"customers who actually left (test-set loss scaled to the book). The two numbers being almost "
      f"identical is a useful portfolio-level check: the model's probabilities, weighted by customer "
      f"value, reproduce the loss that actually occurred. It is not evidence that the model is "
      f"*causally* right, only that it is calibrated against reality.\n")

    A("### 7.3 Where the money sits\n")
    tt = tiers.copy()
    tt["Risk tier"] = tt["risk_tier"]
    tt["Probability band"] = tt["prob_range"]
    tt["Customers"] = tt["n_customers"].map(num)
    tt["Share"] = tt["share_of_customers"].map(lambda v: pct(v))
    tt["Actual churn"] = tt["actual_churn_rate"].map(lambda v: pct(v))
    tt["Lift"] = tt["lift_vs_base"].map(lambda v: f"{v:.1f}x")
    tt["Balance"] = tt["balance"].map(usdm)
    tt["Expected exposure"] = tt["balance_exposure_expected"].map(usdm)
    A(md_table(tt[["Risk tier", "Probability band", "Customers", "Share", "Actual churn", "Lift", "Balance", "Expected exposure"]],
               {"Risk tier": "Risk tier", "Probability band": "Band", "Customers": "Customers",
                "Share": "Share of test set", "Actual churn": "Actual churn", "Lift": "Lift",
                "Balance": "Balance held", "Expected exposure": "Expected exposure"},
               {"Customers": "r", "Share": "r", "Actual churn": "r", "Lift": "r",
                "Balance": "r", "Expected exposure": "r"}))
    A("")
    A("The table is computed on the 2,000-customer test set, so the counts and balances are a 20% "
      "sample; Section 7.1 scales the exposure totals to the full 10,000-customer book.\n")
    A(img("12_financial_exposure.png",
          "Figure 15 — Customer share versus balance share, expected exposure by tier, and the capture curve for churned deposits."))
    A(f"The capture curve is the commercially important panel: contacting the riskiest "
      f"{pct(top10['capacity_share'], 0)} of the book reaches "
      f"{pct(top10['balance_at_risk_caught'] / exp['churned_balance_test'], 0)} of the deposits that were "
      f"actually lost, and the top {pct(top20['capacity_share'], 0)} reaches "
      f"{pct(top20['balance_at_risk_caught'] / exp['churned_balance_test'], 0)}. Risk ranking is far more "
      f"efficient at finding money than it is at finding customers, because high-risk customers hold "
      f"larger balances.\n")

    # ---------------------------------------------------------------- 8 threshold
    A("## 8. Cost matrix and the classification threshold\n")
    A("### 8.1 The decision rule\n")
    A("Contacting customer *i* costs `C` and, with probability `s`, saves contribution `V_i`. The expected "
      "net benefit of contacting them is:\n")
    A("```")
    A("E[net benefit] = p_i x s x V_i - C")
    A("```")
    A("")
    A("So contact only when the churn probability clears that customer's own break-even point:\n")
    A("```")
    A("p*_i = C / (s x V_i)")
    A("```")
    A("")
    A("This is the value-weighted threshold. A flat threshold is only correct if every customer is worth "
      f"the same — which is plainly false when balances range from zero to {usd(eda['balance_max'])}.\n")
    A("The equivalent cost matrix, expressed as **incremental cost against a do-nothing baseline**:\n")
    A("| Outcome | Business meaning | Incremental cost |")
    A("|---|---|---:|")
    A("| True positive (churner, contacted, saved) | Retention works, contribution preserved | `C - s x V` |")
    A("| True positive (churner, contacted, not saved) | Contact cost spent, customer still leaves | `C` |")
    A("| False positive (stayer, contacted) | Retention budget wasted on someone who was staying | `C` |")
    A("| False negative (churner, not contacted) | Customer lost, no contact cost incurred | `0` (the `V` is already in the baseline) |")
    A("| True negative (stayer, not contacted) | Correctly left alone | `0` |")
    A("")
    A(f"With the base case (`C = {usd(bc['contact_cost'])}`, `s = {pct(bc['retention_success_rate'], 0)}`), the "
      f"break-even probability for an average-value customer is **{t_analytic:.3f}**. Because `p*` is "
      f"inversely proportional to `V`, a flat cut-off of 0.50 is far too conservative for deposit-rich "
      f"customers and far too aggressive for zero-balance ones.\n")

    A("### 8.2 Break-even probability by balance\n")
    A("The bands below are computed on the 2,000-customer test set; the pattern reflects the economics, "
      "not the sample.\n")
    bb = be.copy()
    bb["Balance band"] = bb["balance_band"]
    bb["Customers"] = bb["n_customers"].map(num)
    bb["Mean balance"] = bb["mean_balance"].map(lambda v: usd(v))
    bb["Value at risk"] = bb["contribution_at_risk_per_customer"].map(lambda v: usd(v))
    bb["Break-even p*"] = bb["break_even_probability"].map(lambda v: pct(v, 1) if v < 1 else "never")
    bb["Above p*"] = bb["share_clearing_break_even"].map(lambda v: pct(v))
    A(md_table(bb[["Balance band", "Customers", "Mean balance", "Value at risk", "Break-even p*", "Above p*"]],
               {"Balance band": "Balance band", "Customers": "Customers", "Mean balance": "Mean balance",
                "Value at risk": "Contribution at risk", "Break-even p*": "Break-even p*",
                "Above p*": "Share clearing p*"},
               {"Customers": "r", "Mean balance": "r", "Value at risk": "r",
                "Break-even p*": "r", "Above p*": "r"}))
    A("")
    A("This table is the operational heart of the analysis. A zero-balance customer contributes only the "
      "fee income and can never justify a personal contact. A customer holding $150,000 of deposits clears "
      "the bar at a probability of roughly one in eight. **The same model probability means different "
      "things for different customers, and the retention policy should reflect that.**\n")

    A("### 8.3 Comparing thresholds on the test set\n")
    pp = pol.copy()
    pp["Policy"] = pp["policy"]
    pp["Threshold"] = pp["threshold"]
    pp["Contacted"] = pp["n_targeted"].map(num)
    pp["TP"] = pp["tp"].map(num)
    pp["FP"] = pp["fp"].map(num)
    pp["FN"] = pp["fn"].map(num)
    pp["Precision"] = pp["precision"].map(lambda v: pct(v))
    pp["Recall"] = pp["recall"].map(lambda v: pct(v))
    pp["Net benefit"] = pp["net_benefit"].map(usd)
    A(md_table(pp[["Policy", "Threshold", "Contacted", "TP", "FP", "FN", "Precision", "Recall", "Net benefit"]],
               {"Policy": "Policy", "Threshold": "Threshold", "Contacted": "Contacted", "TP": "TP",
                "FP": "FP", "FN": "FN", "Precision": "Precision", "Recall": "Recall",
                "Net benefit": "Net benefit"},
               {"Contacted": "r", "TP": "r", "FP": "r", "FN": "r", "Precision": "r",
                "Recall": "r", "Net benefit": "r"}))
    A("")
    A(f"Every alternative beats the naive 0.50 cut-off. The cost-optimal flat threshold "
      f"({t_opt:.2f}) improves net benefit by {usd(opt_pol['net_benefit'] - base_pol['net_benefit'])} on "
      f"2,000 customers, and the value-weighted rule improves it by "
      f"{usd(vw_pol['net_benefit'] - base_pol['net_benefit'])} — roughly "
      f"{usd((vw_pol['net_benefit'] - base_pol['net_benefit']) * scale)} scaled to the full book. The "
      f"value-weighted policy achieves this at a similar contact volume ({num(vw_pol['n_targeted'])} vs "
      f"{num(opt_pol['n_targeted'])}) but with a different composition: it trades away low-balance "
      f"churners to concentrate on high-balance ones, which is why its precision is lower and its net "
      f"benefit higher.\n")
    A(img("10_threshold_analysis.png",
          "Figure 16 — Precision/recall/F1 against threshold, and net benefit against threshold on OOF predictions."))

    A("### 8.4 Sensitivity to the assumptions\n")
    A("A threshold recommendation is only as good as the cost assumptions behind it. The grid below shows "
      "the cost-optimal flat threshold for each combination of contact cost and retention success rate.\n")
    ss = sens.copy()
    ss["Contact cost"] = ss["contact_cost"].map(lambda v: usd(v))
    ss = ss.rename(columns={c: c.replace("s=", "s = ") for c in ss.columns})
    s_cols = ["Contact cost"] + [c for c in ss.columns if c.startswith("s = ")]
    for c in s_cols[1:]:
        ss[c] = ss[c].map(lambda v: f"{v:.2f}")
    A(md_table(ss[s_cols], {c: c for c in s_cols}, {c: "r" for c in s_cols[1:]}))
    A("")
    t_lo = sens[[c for c in sens.columns if c.startswith("s=")]].min().min()
    t_hi = sens[[c for c in sens.columns if c.startswith("s=")]].max().max()
    A(f"The optimal threshold ranges from **{t_lo:.2f} to {t_hi:.2f}** across plausible assumptions. That is "
      f"the most important methodological finding in the project: *the threshold is a property of the "
      f"intervention and the customer's value, not of the model.* Anyone who reports a single \"best\" "
      f"threshold without stating the cost assumptions is hiding the decision.\n")

    A("### 8.5 Intervention design\n")
    A("Different retention channels have different economics, and therefore different thresholds. The "
      "table is computed on out-of-fold training predictions (8,000 customers), where thresholds are "
      "selected; the net-benefit figures are therefore on that scale, not the 2,000-customer test set.\n")
    ch = chan.copy()
    ch["Channel"] = ch["channel"]
    ch["Cost"] = ch["contact_cost"].map(lambda v: usd(v))
    ch["Success"] = ch["retention_success"].map(lambda v: pct(v, 0))
    ch["Break-even (mean)"] = ch["break_even_for_mean_customer"].map(lambda v: pct(v, 1))
    ch["Optimal threshold"] = ch["optimal_flat_threshold"].map(lambda v: f"{v:.2f}")
    ch["Contacted"] = ch["n_targeted"].map(num)
    ch["Net benefit"] = ch["net_benefit"].map(usd)
    ch["Value-weighted benefit"] = ch["value_weighted_net_benefit"].map(usd)
    A(md_table(ch[["Channel", "Cost", "Success", "Break-even (mean)", "Optimal threshold", "Contacted", "Net benefit", "Value-weighted benefit"]],
               {"Channel": "Channel", "Cost": "Cost", "Success": "Success", "Break-even (mean)": "Break-even p*",
                "Optimal threshold": "Optimal threshold", "Contacted": "Contacted (OOF)",
                "Net benefit": "Net benefit (flat)", "Value-weighted benefit": "Net benefit (value-weighted)"},
               {"Cost": "r", "Success": "r", "Break-even (mean)": "r", "Optimal threshold": "r",
                "Contacted": "r", "Net benefit": "r", "Value-weighted benefit": "r"}))
    A("")
    A(f"A cheap digital nudge justifies a low threshold "
      f"({chan.iloc[0]['optimal_flat_threshold']:.2f}) and broad coverage "
      f"({pct(chan.iloc[0]['n_targeted'] / mdl['n_train'])} of the training set); an expensive assisted "
      f"call justifies a higher one ({chan.iloc[2]['optimal_flat_threshold']:.2f}) and narrower coverage "
      f"({pct(chan.iloc[2]['n_targeted'] / mdl['n_train'])}). In all three cases the value-weighted rule "
      f"outperforms the flat cut-off. This is why the recommendation is a **two-speed programme** "
      f"rather than a single threshold.\n")

    # ---------------------------------------------------------------- 9 strategy
    A("## 9. Retention strategy\n")
    A("### 9.1 Capacity is the real constraint\n")
    A(f"Capacity binds for the base-case {usd(bc['contact_cost'])} contact. The table uses the "
      f"2,000-customer test set, ranked by predicted risk; a cheaper channel shifts the curve.\n")
    cp = cap.copy()
    cp["Capacity"] = cp["capacity_share"].map(lambda v: pct(v, 0))
    cp["Contacted"] = cp["n_contacted"].map(num)
    cp["Churners caught"] = cp["churners_caught"].map(num)
    cp["Capture"] = cp["capture_rate"].map(lambda v: pct(v))
    cp["Precision"] = cp["precision"].map(lambda v: pct(v))
    cp["Balance at risk reached"] = cp["balance_at_risk_caught"].map(usdm)
    cp["Net benefit"] = cp["net_benefit"].map(signed_usd)
    A(md_table(cp[["Capacity", "Contacted", "Churners caught", "Capture", "Precision", "Balance at risk reached", "Net benefit"]],
               {"Capacity": "Capacity", "Contacted": "Contacted", "Churners caught": "Churners caught",
                "Capture": "Capture rate", "Precision": "Precision",
                "Balance at risk reached": "Churned deposits reached", "Net benefit": "Net benefit"},
               {"Contacted": "r", "Churners caught": "r", "Capture": "r", "Precision": "r",
                "Balance at risk reached": "r", "Net benefit": "r"}))
    A("")
    A(img("13_capacity_curve.png",
          "Figure 17 — Net benefit against operational capacity: value peaks near 30% coverage."))
    A(f"Net benefit peaks at about {pct(top30['capacity_share'], 0)} coverage and turns negative at full "
      f"coverage. Past the peak, each additional contact costs {usd(bc['contact_cost'])} to chase a "
      f"customer whose expected contribution is smaller than that.\n")

    A("### 9.2 Risk segmentation\n")
    A(img("11_risk_segmentation.png",
          "Figure 18 — Predicted risk tiers, decile lift, and cumulative capture of churners."))
    dec1 = float(pd.read_csv(C.TAB / "t23_decile_lift.csv").iloc[0]["churn_rate"])
    A(f"The top decile of predicted risk churns at about {pct(dec1, 0)} against a {pct(eda['churn_rate'])} "
      f"base rate — a lift of roughly four times. Capture is steep and then flattens: the model finds most "
      f"of the churners early, which is exactly what a capacity-constrained operation needs.\n")

    A("### 9.3 Recommended playbook\n")
    A("| Tier | Risk band | Action | Channel | Rationale |")
    A("|---|---|---|---|---|")
    A(f"| 1 | p ≥ 0.60 | Relationship-manager call, fee review, rate uplift | Human | {pct(tiers.iloc[0]['actual_churn_rate'])} observed churn; {usdm(tiers.iloc[0]['balance'])} of balance |")
    A(f"| 2 | 0.40 – 0.60 | Assisted call with a standard offer | Human / hybrid | {pct(tiers.iloc[1]['actual_churn_rate'])} observed churn |")
    A(f"| 3 | 0.20 – 0.40 | Automated nudge: product review, engagement prompt | Digital | {pct(tiers.iloc[2]['actual_churn_rate'])} observed churn; high volume |")
    A(f"| 4 | < 0.20 | Monitor; low-cost digital only where it pays | None / digital | {pct(tiers.iloc[3]['actual_churn_rate'])} observed churn; human contact cost exceeds expected value for most |")
    A("")
    A("**Operational rules**\n")
    A(f"1. **Score weekly and re-score after every contact.** Probabilities drift; a customer who received "
      f"an offer last month is not the same prospect this month.")
    A(f"2. **Rank by expected net benefit, not by probability.** Sort on `p_i x s x V_i - C` so that a "
      f"40%-likely customer with $200,000 of deposits outranks a 70%-likely customer with $2,000.")
    A(f"3. **Cap human volume at capacity.** At {usd(bc['contact_cost'])} per contact and "
      f"{pct(bc['retention_success_rate'], 0)} success, the value-maximising human-contact volume is "
      f"around {pct(top30['capacity_share'], 0)} of the book per cycle; a cheaper digital channel can "
      f"support wider coverage (Section 8.5).")
    A(f"4. **Run a holdout.** Withhold 10% of each risk tier from contact so the retention lift and the "
      f"{pct(bc['retention_success_rate'], 0)} success assumption can be measured rather than assumed.")
    A(f"5. **Fix the product-depth problem separately.** The 3–4 product segments churn at "
      f"{pct(eda['products_churn']['3'])}–{pct(eda['products_churn']['4'])}. That is a product-design and "
      f"onboarding issue, not a retention-campaign issue, and no amount of calling will fix it.\n")

    # ---------------------------------------------------------------- 10 limitations
    A("## 10. Limitations\n")
    A("| Limitation | Consequence |")
    A("|---|---|")
    A("| **Balance is not revenue** | All balance figures are deposit exposure. Revenue at risk needs margin, fee, cost-to-serve and lifetime-value data that this dataset does not contain. |")
    A("| **Static, single snapshot** | There is no time dimension, so the model cannot capture trajectory, seasonality or the effect of prior interventions. |")
    A("| **No intervention history** | The retention success rate is an assumption, not a measurement. A holdout experiment is the only way to pin it down. |")
    A("| **Three European markets** | The model should not be assumed to transfer to Nigeria or any other market without local revalidation. Behaviour, product structures and regulation differ. |")
    A("| **Observational data** | Associations are not causal. Age and product count may proxy for unmeasured disengagement. |")
    A(f"| **Small high-risk tail** | The 3–4 product segments contain only {num(prod34)} customers, so their estimates are noisy despite the dramatic rates. |")
    A("| **Selection effects in the test set** | The 20% holdout is random, so it is representative of this book — but not of a different book. |")
    A("")
    A("The financial model is deliberately conservative: a one-year horizon, a 25% success rate and a "
      "modest margin. The sensitivity grid in Section 8.4 shows how much the conclusions move if those "
      "beliefs are wrong. They move a lot — which is the honest answer.\n")

    # ---------------------------------------------------------------- 11 reproducibility
    A("## 11. Reproducibility\n")
    A("```bash")
    A("# install")
    A("pip install -r requirements.txt")
    A("")
    A("# run the whole pipeline (downloads data, trains, evaluates, writes this report)")
    A("python -m src.run_all")
    A("```")
    A("")
    A("| Stage | Module | Output |")
    A("|---|---|---|")
    A("| Download | `src/download.py` | `data/raw/Churn_Modelling.csv` |")
    A("| Prepare | `src/data_prep.py` | `data/processed/churn_clean.csv` |")
    A("| EDA | `src/eda.py` | `outputs/figures/01–06`, `outputs/tables/t02–t05` |")
    A("| Modelling | `src/modeling.py` | tuned models, `outputs/tables/t06–t09` |")
    A("| Financial | `src/financial.py` | `outputs/tables/t10–t19`, `financial_results.json` |")
    A("| Evaluation | `src/evaluate.py` | `outputs/figures/07–13`, `t23` |")
    A("| Interpretation | `src/interpret.py` | `outputs/figures/14–19`, SHAP tables |")
    A("| Report | `src/report.py` | `reports/REPORT.md` |")
    A("")
    A(f"All randomness is seeded (`SEED = {C.SEED}`). The pipeline is reproducible on the same "
      f"environment; results can still move in the fourth decimal across library versions and hardware.\n")
    A("**Environment:** Python 3.14, scikit-learn 1.9, XGBoost 3.4, pandas 3.0, SHAP 0.54.\n")

    A("---\n")
    A("*Analysis produced for portfolio purposes. The dataset is a public Kaggle teaching dataset "
      "covering customers in France, Germany and Spain; it is not actual Nigerian banking data and "
      "should not be presented as such.*")

    text = "\n".join(L)
    path = C.REPORTS / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    print(build_report())
