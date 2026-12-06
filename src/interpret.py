"""
Model interpretation: coefficients, permutation importance and SHAP.

Two complementary views are produced on purpose:
* Logistic regression coefficients give a signed, direction-aware benchmark
  ("holding everything else constant, a one-SD older customer has X% higher odds").
* SHAP values on the gradient-boosted model show where the flexible model actually
  spends its signal, including non-linear shapes and interactions.

Neither establishes causation. They describe associations learned from observational data.
"""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from . import config as C
from . import viz
from .data_prep import build_dataset

PRETTY = {
    "CreditScore": "Credit score",
    "Age": "Age",
    "Tenure": "Tenure (years)",
    "Balance": "Account balance",
    "NumOfProducts": "Number of products",
    "HasCrCard": "Has credit card",
    "IsActiveMember": "Active member",
    "EstimatedSalary": "Estimated salary",
    "Geography_Germany": "Country: Germany",
    "Geography_Spain": "Country: Spain",
    "Geography_France": "Country: France",
    "Gender_Male": "Gender: male",
    "Gender_Female": "Gender: female",
    "ZeroBalance": "Zero balance flag",
    "BalanceToSalary": "Balance / salary",
    "TenureRatio": "Tenure / age",
    "Active_x_Products": "Active x products",
    "ProductsBin_1": "Products = 1",
    "ProductsBin_2": "Products = 2",
    "ProductsBin_3+": "Products = 3+",
}


def pretty(name: str) -> str:
    return PRETTY.get(name, name.replace("_", " "))


# --------------------------------------------------------------------------------------
def lr_coefficients() -> pd.DataFrame:
    pipe = joblib.load(C.MODELS / "lr_tuned.joblib")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = prep.get_feature_names_out()
    coef = model.coef_[0]
    numeric = set(C.NUMERIC) | {"ZeroBalance", "BalanceToSalary", "TenureRatio", "Active_x_Products"}

    df = pd.DataFrame({"feature": names, "coefficient": coef})
    df["odds_ratio"] = np.exp(df["coefficient"])
    df["pct_change_in_odds"] = (df["odds_ratio"] - 1) * 100
    df["unit"] = np.where(df["feature"].isin(numeric), "per 1 SD", "vs reference")
    df["direction"] = np.where(df["coefficient"] > 0, "raises churn odds", "lowers churn odds")
    df = df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    df["label"] = df["feature"].map(pretty)
    return df


def fig_lr_odds(lr_df: pd.DataFrame) -> None:
    top = lr_df.head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    colors = [C.PALETTE["coral"] if v > 0 else C.PALETTE["teal"] for v in top["coefficient"]]
    ax.barh(top["label"], top["pct_change_in_odds"], color=colors, height=0.66)
    for y, v in enumerate(top["pct_change_in_odds"]):
        ax.text(v + (7 if v >= 0 else -7), y, f"{v:+.0f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.8, color="#2A3540",
                fontweight="bold")
    ax.axvline(0, color="#3D4A54", lw=1.0)
    ax.set_xlabel("Change in churn odds (%)")
    ax.set_title("Logistic regression: what moves the odds of churn\n"
                 "red = raises churn risk, teal = lowers it", loc="left")
    lo, hi = top["pct_change_in_odds"].min(), top["pct_change_in_odds"].max()
    ax.set_xlim(lo * 1.30 - 5, hi * 1.22 + 5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    viz.footer(fig, "Numeric predictors are standardised, so effects are per 1 standard deviation. Categorical effects are relative to the dropped reference level (France, female, 1 product).")
    viz.save(fig, "14_logistic_odds_ratios.png")


# --------------------------------------------------------------------------------------
def shap_analysis(X_test: pd.DataFrame, y_test: pd.Series, X_train: pd.DataFrame):
    pipe = joblib.load(C.MODELS / "xgb_tuned.joblib")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = list(prep.get_feature_names_out())

    Xt = pd.DataFrame(prep.transform(X_test), columns=names, index=X_test.index)
    Xtr = pd.DataFrame(prep.transform(X_train), columns=names, index=X_train.index)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]

    imp = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["label"] = imp["feature"].map(pretty)
    imp["share_of_total"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp, sv, Xt, explainer, model


def fig_shap_importance(imp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    top = imp.head(14).iloc[::-1]
    ax.barh(top["label"], top["mean_abs_shap"], color=C.PALETTE["navy"], height=0.66)
    for y, v in enumerate(top["mean_abs_shap"]):
        ax.text(v, y, f"  {v:.3f}", va="center", fontsize=8.3, color="#2A3540")
    ax.set_xlabel("Mean |SHAP value| (log-odds contribution)")
    ax.set_title("SHAP importance: age and product depth dominate, then activity and country",
                 loc="left")
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    viz.footer(fig, "Test set. SHAP values are in log-odds units; the bar is the average absolute effect across customers.")
    viz.save(fig, "15_shap_importance.png")


def fig_shap_beeswarm(sv, Xt) -> None:
    plt.figure(figsize=(10.4, 6.4))
    shap.summary_plot(sv, Xt, max_display=12, show=False, color_bar_label="Feature value")
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel("SHAP value (impact on churn log-odds)")
    ax.set_yticklabels([pretty(t.get_text()) for t in ax.get_yticklabels()])
    fig.suptitle("SHAP summary: direction and spread of each driver",
                 x=0.02, y=1.0, ha="left", fontsize=13, fontweight="bold", color=C.PALETTE["navy"])
    fig.subplots_adjust(left=0.24, right=0.87, top=0.92, bottom=0.12)
    viz.footer(fig, "Each dot is a customer. Right of centre pushes predicted churn up; colour shows the feature value.")
    viz.save(fig, "16_shap_beeswarm.png")


def fig_shap_dependence(sv, Xt) -> None:
    feats = [f for f in ["Age", "NumOfProducts", "Balance", "IsActiveMember"] if f in Xt.columns]
    fig, axes = plt.subplots(1, len(feats), figsize=(15, 4.4))
    fig.suptitle("SHAP dependence: age peaks near 60, product count is a cliff, balance is non-monotonic",
                 fontsize=13, fontweight="bold", color=C.PALETTE["navy"], y=1.03)
    for ax, f in zip(np.atleast_1d(axes), feats):
        j = list(Xt.columns).index(f)
        ax.scatter(Xt[f], sv[:, j], s=9, alpha=0.45, color=C.PALETTE["teal"], edgecolors="none")
        ax.axhline(0, color="#B0BAC2", lw=1)
        ax.set_xlabel(pretty(f))
        ax.set_ylabel("SHAP value")
        ax.set_title(f"({'abcd'[feats.index(f)]}) {pretty(f)}", loc="left", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    viz.footer(fig, "Scatter of feature value vs its SHAP contribution. Vertical spread indicates interaction with other features.")
    viz.save(fig, "17_shap_dependence.png")


def fig_shap_waterfall(explainer, sv, Xt, y_test, pred: pd.DataFrame) -> dict:
    """Explain one representative high-risk customer and one missed churner."""
    # pick the highest-risk customer who genuinely churned, and a confident false negative
    order = pred.sort_values("p_final", ascending=False)
    tp_idx = order[(order["y_true"] == 1)].index[0]
    fn_pool = pred[(pred["y_true"] == 1) & (pred["p_final"] < 0.2)]
    fn_idx = fn_pool.index[0] if len(fn_pool) else order.index[-1]

    base = explainer.expected_value
    base = float(base[0] if isinstance(base, (list, np.ndarray)) else base)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.4))
    fig.suptitle("Why the model flags a customer - and why it misses one",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    picked = []
    for ax, idx, title in [
        (axes[0], tp_idx, "(a) Highest-risk customer who did churn"),
        (axes[1], fn_idx, "(b) A churner the model missed"),
    ]:
        pos = list(Xt.index).index(idx)
        vals = sv[pos]
        order_f = np.argsort(np.abs(vals))[::-1][:8][::-1]
        labels = [_local_label(Xt.columns[j], Xt.iloc[pos, j]) for j in order_f]
        ax.barh(labels, vals[order_f],
                color=[C.PALETTE["coral"] if v > 0 else C.PALETTE["teal"] for v in vals[order_f]])
        ax.axvline(0, color="#3D4A54", lw=1)
        p = float(pred.loc[idx, "p_final"])
        p_txt = ">99%" if p >= 0.995 else f"{p:.0%}"
        ax.set_title(f"{title}\npredicted churn probability {p_txt}", loc="left", fontsize=10.5)
        ax.set_xlabel("SHAP value (log-odds)")
        ax.spines[["top", "right"]].set_visible(False)
        picked.append({"customer_index": int(idx), "p": p,
                       "actual": int(y_test.loc[idx]),
                       "top_drivers": [pretty(Xt.columns[j]) for j in order_f[::-1]]})

    fig.tight_layout()
    viz.footer(fig, "Local explanations for individual customers on the test set.")
    viz.save(fig, "18_shap_local_explanations.png")
    return {"base_value": base, "examples": picked}


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}"
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer():
            return f"{int(v)}"
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"
    return str(v)


def _local_label(name: str, value) -> str:
    """Readable label for one row of the transformed feature matrix.

    One-hot dummies are rendered as a yes/no statement about the level, so a zero
    reads as "Country: Germany = no" rather than the opaque "Germany = 0".
    """
    for prefix, base in (("Geography_", "Country"), ("Gender_", "Gender")):
        if name.startswith(prefix):
            level = name[len(prefix):]
            if prefix == "Gender_":
                level = level.lower()
            return f"{base}: {level} = {'yes' if float(value) == 1 else 'no'}"
    return f"{pretty(name)} = {_fmt(value)}"


# --------------------------------------------------------------------------------------
def fig_permutation(X_test, y_test) -> pd.DataFrame:
    from .data_prep import feature_columns

    pipe = joblib.load(C.MODELS / "xgb_tuned.joblib")
    numeric, categorical = feature_columns(engineered=True, linear=False)
    cols = numeric + categorical
    r = permutation_importance(pipe, X_test[cols], y_test, n_repeats=8, random_state=C.SEED,
                               scoring="roc_auc", n_jobs=-1)
    df = pd.DataFrame({"feature": cols, "importance": r.importances_mean,
                       "std": r.importances_std}).sort_values("importance", ascending=False)
    df["label"] = df["feature"].map(pretty)

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    top = df.head(12).iloc[::-1]
    ax.barh(top["label"], top["importance"], xerr=top["std"], color=C.PALETTE["teal"],
            height=0.66, error_kw={"elinewidth": 1, "capsize": 2.5})
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation importance on the test set confirms the same ranking", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    viz.footer(fig, "8 shuffles per feature; error bars are one standard deviation.")
    viz.save(fig, "19_permutation_importance.png")
    return df


# --------------------------------------------------------------------------------------
def run_interpretation() -> dict:
    print("Interpretation")
    X, y, _ = build_dataset()
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)

    lr_df = lr_coefficients()
    lr_df.to_csv(C.TAB / "t20_logistic_coefficients.csv", index=False)
    fig_lr_odds(lr_df)

    imp, sv, Xt, explainer, model = shap_analysis(X_test, y_test, X_train)
    imp.to_csv(C.TAB / "t21_shap_importance.csv", index=False)
    fig_shap_importance(imp)
    fig_shap_beeswarm(sv, Xt)
    fig_shap_dependence(sv, Xt)

    pred = pd.read_csv(C.TAB / "predictions_test.csv", index_col="customer_index")
    local = fig_shap_waterfall(explainer, sv, Xt, y_test, pred)

    perm = fig_permutation(X_test, y_test)
    perm.to_csv(C.TAB / "t22_permutation_importance.csv", index=False)

    out = {
        "top_shap": imp.head(10)[["feature", "mean_abs_shap", "share_of_total"]].to_dict(orient="records"),
        "top_lr": lr_df.head(10)[["feature", "coefficient", "odds_ratio", "pct_change_in_odds"]].to_dict(orient="records"),
        "top_permutation": perm.head(10)[["feature", "importance", "std"]].to_dict(orient="records"),
        "local_examples": local["examples"],
        "base_value": local["base_value"],
    }
    (C.OUT / "interpretation_results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"  top SHAP drivers: {', '.join(imp.head(5)['feature'])}")
    return out
