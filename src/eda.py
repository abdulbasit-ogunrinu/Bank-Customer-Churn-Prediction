"""
Exploratory data analysis.

Produces every descriptive table and chart needed before modelling:
overall churn, churn by age / geography / gender / tenure / products / balance /
activity, the profile of high-value churners, and a ranked screen of which features
are associated with churn.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from . import config as C
from . import viz
from .data_prep import add_eda_bands

T = C.TARGET


# --------------------------------------------------------------------------------------
# Table helpers
# --------------------------------------------------------------------------------------
def _segment_table(df: pd.DataFrame, col: str, label: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)[T].agg(n="size", churners="sum")
    g["churn_rate"] = g["churners"] / g["n"]
    ci = [viz.churn_rate_ci(int(k), int(n)) for k, n in zip(g["churners"], g["n"])]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    overall = df[T].mean()
    g["lift_vs_overall"] = g["churn_rate"] / overall
    g.insert(0, "segment_type", label)
    g.index.name = "segment"
    return g.reset_index()


def _cohens_d(a: pd.Series, b: pd.Series) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return float(np.sqrt((chi2 / n) / max(1, min(r - 1, k - 1))))


def feature_association_table(df: pd.DataFrame) -> pd.DataFrame:
    """Rank features by strength of association with churn, using three complementary views."""
    rows = []
    y = df[T]

    for col in C.NUMERIC:
        churn, stay = df.loc[y == 1, col], df.loc[y == 0, col]
        r, p = stats.pointbiserialr(y, df[col])
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "effect_size": abs(_cohens_d(churn, stay)),
                "metric": "|Cohen's d|",
                "p_value": p,
                "direction": "higher when churned" if churn.mean() > stay.mean() else "lower when churned",
            }
        )

    for col in C.CATEGORICAL + ["ProductsBin"]:
        v = _cramers_v(df[col], y)
        chi2_p = stats.chi2_contingency(pd.crosstab(df[col], y), correction=False)[1]
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "effect_size": v,
                "metric": "Cramer's V",
                "p_value": chi2_p,
                "direction": "see segment table",
            }
        )

    # Model-agnostic non-linear dependence, in nats.
    mi_cols = C.NUMERIC + C.CATEGORICAL + ["ProductsBin", "ZeroBalance"]
    mi_X = df[mi_cols].copy()
    discrete = [c not in C.NUMERIC for c in mi_cols]
    for c in mi_cols:  # MI needs numeric input; label-encode the categoricals
        if not pd.api.types.is_numeric_dtype(mi_X[c]):
            mi_X[c] = mi_X[c].astype("category").cat.codes
    mi = mutual_info_classif(mi_X, y, discrete_features=discrete, random_state=C.SEED)
    mi_s = pd.Series(mi, index=mi_cols)
    out = pd.DataFrame(rows)
    out["mutual_info"] = out["feature"].map(mi_s)
    return out.sort_values("effect_size", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _fig_overview(df, overall, path_name="01_churn_overview.png"):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.suptitle("Churn is a minority outcome, but highly uneven across markets and gender",
                 fontsize=14, fontweight="bold", color=C.PALETTE["navy"], y=0.98)

    # (a) donut
    ax = axes[0, 0]
    counts = df[T].value_counts().sort_index()
    wedges, _, autot = ax.pie(
        counts, labels=["Retained", "Churned"], autopct="%1.1f%%", startangle=90,
        colors=[C.PALETTE["light"], C.PALETTE["coral"]], explode=(0, 0.06),
        pctdistance=0.79,
        textprops={"fontsize": 10, "color": "#2A3540"},
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
    )
    autot[1].set_color("white")
    autot[1].set_fontweight("bold")
    ax.text(0, 0, f"{overall:.1%}\nchurn", ha="center", va="center",
            fontsize=17, fontweight="bold", color=C.PALETTE["coral"])
    ax.set_title("(a) Overall class balance", loc="left")

    # (b) geography
    ax = axes[0, 1]
    g = df.groupby("Geography")[T].agg(["mean", "size"]).sort_values("mean")
    viz.bar_with_ci(ax, g.index, g["mean"].values, g["size"].values, overall=overall)
    ax.set_title("(b) Churn rate by country", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    # (c) gender
    ax = axes[1, 0]
    g = df.groupby("Gender")[T].agg(["mean", "size"]).sort_values("mean")
    viz.bar_with_ci(ax, g.index, g["mean"].values, g["size"].values,
                    color=C.PALETTE["amber"], overall=overall)
    ax.set_title("(c) Churn rate by gender", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    # (d) geography x gender heatmap
    ax = axes[1, 1]
    pivot = df.pivot_table(index="Geography", columns="Gender", values=T, aggfunc="mean")
    n_piv = df.pivot_table(index="Geography", columns="Gender", values=T, aggfunc="size")
    im = ax.imshow(pivot.values, cmap="OrRd", vmin=0, vmax=pivot.values.max() * 1.15)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.1%}\n(n={int(n_piv.values[i, j]):,})", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if val > pivot.values.max() * 0.62 else "#2A3540")
    ax.set_title("(d) Churn rate by country and gender", loc="left", fontsize=11)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03, format=lambda v, _: f"{v:.0%}")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    viz.footer(fig, "Source: Bank Customer Churn Modelling dataset (n=10,000). Error bars = Wilson 95% CI; dashed line = overall churn rate.")
    viz.save(fig, path_name)


def _fig_age(df, overall, path_name="02_age_and_tenure.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Age is the single strongest demographic signal; tenure barely moves churn",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    ax = axes[0]
    g = df.groupby("AgeBand", observed=True)[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, [str(i) for i in g.index], g["mean"].values, g["size"].values, overall=overall)
    ax.set_title("(a) Churn rate by age band", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    ax = axes[1]
    bins = np.arange(18, 95, 4)
    for lab, sub, col in [("Retained", df[df[T] == 0], C.PALETTE["slate"]),
                          ("Churned", df[df[T] == 1], C.PALETTE["coral"])]:
        ax.hist(sub["Age"], bins=bins, density=True, alpha=0.55, label=lab, color=col, edgecolor="white")
    ax.set_title("(b) Age distribution by outcome", loc="left")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.axvline(df.loc[df[T] == 1, "Age"].median(), color=C.PALETTE["coral"], ls="--", lw=1.2)
    ax.annotate(f"churner median\n{df.loc[df[T] == 1, 'Age'].median():.0f} yrs",
                (df.loc[df[T] == 1, "Age"].median(), ax.get_ylim()[1] * 0.72),
                xytext=(8, 0), textcoords="offset points", fontsize=8.5, color=C.PALETTE["coral"])

    ax = axes[2]
    g = df.groupby("TenureBand", observed=True)[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, [str(i) for i in g.index], g["mean"].values, g["size"].values,
                    color=C.PALETTE["teal"], overall=overall)
    ax.set_title("(c) Churn rate by tenure band", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    fig.tight_layout()
    viz.footer(fig, "Error bars = Wilson 95% CI; dashed line = overall churn rate.")
    viz.save(fig, path_name)


def _fig_relationship(df, overall, path_name="03_products_activity.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Product depth dominates: customers with 3-4 products churn at 4-5x the base rate",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    ax = axes[0]
    g = df.groupby("NumOfProducts")[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, [f"{int(i)} product" + ("s" if i > 1 else "") for i in g.index],
                    g["mean"].values, g["size"].values, color=C.PALETTE["coral"], overall=overall)
    ax.set_title("(a) Churn rate by number of products", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    ax = axes[1]
    g = df.groupby("IsActiveMember")[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, ["Inactive", "Active"], g["mean"].values, g["size"].values,
                    color=C.PALETTE["teal"], overall=overall)
    ax.set_title("(b) Churn rate by activity status", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    ax = axes[2]
    g = df.groupby(["NumOfProducts", "IsActiveMember"])[T].agg(["mean", "size"]).reset_index()
    prods = sorted(g["NumOfProducts"].unique())
    w = 0.36
    for k, (flag, lab, col) in enumerate([(0, "Inactive", C.PALETTE["amber"]), (1, "Active", C.PALETTE["teal"])]):
        sub = g[g["IsActiveMember"] == flag].set_index("NumOfProducts").reindex(prods)
        xs = np.arange(len(prods)) + (k - 0.5) * w
        ax.bar(xs, sub["mean"].values, w, label=lab, color=col, zorder=3)
        for xi, r, n in zip(xs, sub["mean"].values, sub["size"].values):
            if np.isnan(r):
                continue
            ax.annotate(f"{r:.0%}", (xi, r), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=7.8, color="#2A3540", fontweight="bold")
    ax.axhline(overall, color=C.PALETTE["coral"], ls="--", lw=1.3, zorder=4)
    ax.set_xticks(np.arange(len(prods)), [f"{p} product" + ("s" if p > 1 else "") for p in prods])
    ax.set_ylim(0, 1.18)
    ax.set_title("(c) Products x activity (interaction)", loc="left")
    ax.set_ylabel("Churn rate")
    ax.legend(loc="upper left")
    viz.pct_axis(ax)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Error bars = Wilson 95% CI; dashed line = overall churn rate.")
    viz.save(fig, path_name)


def _fig_balance(df, overall, path_name="04_balance.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Churn is concentrated in the deposit-holding segment - and in a spike at zero balance",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    ax = axes[0]
    bins = np.linspace(0, df["Balance"].max(), 45)
    weights = np.full(len(df), 100.0 / len(df))
    for lab, sub, col in [("Retained", df[df[T] == 0], C.PALETTE["slate"]),
                          ("Churned", df[df[T] == 1], C.PALETTE["coral"])]:
        ax.hist(sub["Balance"], bins=bins, weights=weights[sub.index],
                alpha=0.55, label=lab, color=col, edgecolor="white")
    ax.set_title("(a) Balance distribution by outcome", loc="left")
    ax.set_xlabel("Account balance")
    ax.set_ylabel("Share of customers (%)")
    ax.legend()
    viz.money_axis(ax, "x", scale=1e3, unit="k")

    ax = axes[1]
    g = df.groupby("BalanceBand", observed=True)[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, [str(i) for i in g.index], g["mean"].values, g["size"].values,
                    color=C.PALETTE["amber"], overall=overall)
    ax.set_title("(b) Churn rate by balance band", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)
    ax.tick_params(axis="x", rotation=20)

    ax = axes[2]
    sub = df.copy()
    sub["BalanceGroup"] = np.where(sub["Balance"] == 0, "Zero balance", "Positive balance")
    g = sub.groupby("BalanceGroup")[T].agg(["mean", "size"])
    viz.bar_with_ci(ax, g.index, g["mean"].values, g["size"].values,
                    color=C.PALETTE["navy"], overall=overall)
    ax.set_title("(c) Zero-balance vs deposit-holding customers", loc="left")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)

    fig.tight_layout()
    viz.footer(fig, "Error bars = Wilson 95% CI; dashed line = overall churn rate.")
    viz.save(fig, path_name)


def _fig_drivers(assoc, path_name="05_feature_association.png"):
    top = assoc.head(10).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.suptitle("Ranked association with churn: age, product count and activity lead",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    ax = axes[0]
    colors = [C.PALETTE["coral"] if t == "numeric" else C.PALETTE["teal"] for t in top["type"]]
    ax.barh(top["feature"], top["effect_size"], color=colors, height=0.68)
    for y, v in enumerate(top["effect_size"]):
        ax.text(v, y, f"  {v:.2f}", va="center", fontsize=8.5, color="#2A3540")
    ax.set_xlabel("Effect size (Cohen's d for numeric, Cramer's V for categorical)")
    ax.set_title("(a) Univariate effect size", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    mi = assoc.set_index("feature")["mutual_info"].sort_values().tail(10)
    ax.barh(mi.index, mi.values, color=C.PALETTE["amber"], height=0.68)
    ax.set_xlabel("Mutual information (nats)")
    ax.set_title("(b) Non-linear dependence with churn", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Mutual information captures non-linear and interaction effects that univariate effect sizes miss.")
    viz.save(fig, path_name)


def _fig_high_value(df, path_name="06_high_value_churners.png"):
    """Who are the churners who actually cost the bank money?"""
    hv = df[df["Balance"] >= df["Balance"].quantile(0.75)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("High-balance churners are not a distinct profile - the balance is the difference",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    comps = [("Geography", "Country mix"), ("AgeBand", "Age band"), ("NumOfProducts", "Products held")]
    for ax, (col, title) in zip(axes, comps):
        a = hv[hv[T] == 1][col].value_counts(normalize=True)
        b = df[df[T] == 1][col].value_counts(normalize=True)
        idx = a.index if col != "NumOfProducts" else sorted(set(a.index) | set(b.index))
        a, b = a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)
        x = np.arange(len(idx))
        ax.bar(x - 0.2, b.values, 0.38, label="All churners", color=C.PALETTE["slate"])
        ax.bar(x + 0.2, a.values, 0.38, label="High-balance churners", color=C.PALETTE["coral"])
        ax.set_xticks(x, [str(i) for i in idx])
        ax.set_title(f"({chr(97 + comps.index((col, title)) )}) {title}", loc="left")
        ax.set_ylabel("Share of churners")
        viz.pct_axis(ax)
        ax.spines[["top", "right"]].set_visible(False)
        if col == "Geography":
            ax.legend()

    fig.tight_layout()
    viz.footer(fig, "High-balance = top quartile of account balance (>= $%.0fk). Shares are within-group; the two groups are demographically almost identical." % (df["Balance"].quantile(0.75) / 1000))
    viz.save(fig, path_name)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def run_eda(df: pd.DataFrame | None = None) -> dict:
    from .data_prep import build_dataset

    if df is None:
        _, _, df = build_dataset()
    df = add_eda_bands(df)
    overall = df[T].mean()
    print("EDA")
    print(f"  rows={len(df):,}  churn={overall:.2%}  total balance=${df['Balance'].sum():,.0f}")

    # ---- descriptive tables ---------------------------------------------------------
    seg_frames = []
    for col, label in [
        ("Geography", "Country"),
        ("Gender", "Gender"),
        ("AgeBand", "Age band"),
        ("TenureBand", "Tenure band"),
        ("NumOfProducts", "Products"),
        ("BalanceBand", "Balance band"),
        ("CreditBand", "Credit band"),
        ("IsActiveMember", "Activity"),
        ("HasCrCard", "Credit card"),
    ]:
        seg_frames.append(_segment_table(df, col, label))
    seg = pd.concat(seg_frames, ignore_index=True)
    seg.to_csv(C.TAB / "t02_churn_by_segment.csv", index=False)

    # numeric profile by outcome
    prof = []
    for col in C.NUMERIC:
        a, b = df.loc[df[T] == 1, col], df.loc[df[T] == 0, col]
        prof.append({
            "feature": col,
            "churned_mean": a.mean(), "retained_mean": b.mean(),
            "churned_median": a.median(), "retained_median": b.median(),
            "cohens_d": _cohens_d(a, b),
            "p_value": stats.mannwhitneyu(a, b, alternative="two-sided").pvalue,
        })
    prof = pd.DataFrame(prof).sort_values("cohens_d", key=np.abs, ascending=False)
    prof.to_csv(C.TAB / "t03_numeric_profile_by_outcome.csv", index=False)

    assoc = feature_association_table(df)
    assoc.to_csv(C.TAB / "t04_feature_association.csv", index=False)

    # high-value churner profile
    q75 = df["Balance"].quantile(0.75)
    hv = df[df["Balance"] >= q75]
    hv_rows = []
    for col in ["Geography", "Gender", "AgeBand", "NumOfProducts", "IsActiveMember"]:
        for val, sub in hv.groupby(col, observed=True):
            hv_rows.append({
                "dimension": col, "value": str(val), "n": len(sub),
                "churn_rate": sub[T].mean(), "churners": int(sub[T].sum()),
                "balance_exposure": sub.loc[sub[T] == 1, "Balance"].sum(),
            })
    hv_df = pd.DataFrame(hv_rows)
    hv_df.to_csv(C.TAB / "t05_high_value_segments.csv", index=False)

    # ---- headline facts -------------------------------------------------------------
    churned_balance = df.loc[df[T] == 1, "Balance"].sum()
    hv = df[df["Balance"] >= df["Balance"].quantile(0.75)]
    hv_churners = hv[hv[T] == 1]
    churners = df[df[T] == 1]
    summary = {
        "n_rows": int(len(df)),
        "n_features_raw": len(C.NUMERIC) + len(C.CATEGORICAL),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicate_ids": int(df["CustomerId"].duplicated().sum()),
        "age_min": int(df["Age"].min()),
        "age_max": int(df["Age"].max()),
        "products_min": int(df["NumOfProducts"].min()),
        "products_max": int(df["NumOfProducts"].max()),
        "churn_rate": float(overall),
        "n_churners": int(df[T].sum()),
        "n_retained": int((1 - df[T]).sum()),
        "total_balance": float(df["Balance"].sum()),
        "churned_balance": float(churned_balance),
        "churned_balance_share": float(churned_balance / df["Balance"].sum()),
        "churned_balance_mean": float(df.loc[df[T] == 1, "Balance"].mean()),
        "retained_balance_mean": float(df.loc[df[T] == 0, "Balance"].mean()),
        "high_value_churner_age": float(hv_churners["Age"].mean()),
        "high_value_churner_products3": float((hv_churners["NumOfProducts"] >= 3).mean()),
        "high_value_churner_germany": float((hv_churners["Geography"] == "Germany").mean()),
        "high_value_churner_balance": float(hv_churners["Balance"].mean()),
        "churner_products3": float((churners["NumOfProducts"] >= 3).mean()),
        "churner_germany": float((churners["Geography"] == "Germany").mean()),
        "germany_churn": float(df.loc[df["Geography"] == "Germany", T].mean()),
        "france_churn": float(df.loc[df["Geography"] == "France", T].mean()),
        "spain_churn": float(df.loc[df["Geography"] == "Spain", T].mean()),
        "female_churn": float(df.loc[df["Gender"] == "Female", T].mean()),
        "male_churn": float(df.loc[df["Gender"] == "Male", T].mean()),
        "inactive_churn": float(df.loc[df["IsActiveMember"] == 0, T].mean()),
        "active_churn": float(df.loc[df["IsActiveMember"] == 1, T].mean()),
        "age_churn_mean": float(df.loc[df[T] == 1, "Age"].mean()),
        "age_stay_mean": float(df.loc[df[T] == 0, "Age"].mean()),
        "age_corr": float(stats.pointbiserialr(df[T], df["Age"])[0]),
        "products_churn": {str(int(k)): float(v) for k, v in df.groupby("NumOfProducts")[T].mean().items()},
        "zero_balance_churn": float(df.loc[df["Balance"] == 0, T].mean()),
        "zero_balance_share": float((df["Balance"] == 0).mean()),
        "balance_max": float(df["Balance"].max()),
        "positive_balance_churn": float(df.loc[df["Balance"] > 0, T].mean()),
        "top_drivers": assoc.head(6)["feature"].tolist(),
        "top_driver_effect": {r.feature: round(float(r.effect_size), 3) for r in assoc.head(6).itertuples()},
    }

    # ---- figures ---------------------------------------------------------------------
    _fig_overview(df, overall)
    _fig_age(df, overall)
    _fig_relationship(df, overall)
    _fig_balance(df, overall)
    _fig_drivers(assoc)
    _fig_high_value(df)

    (C.OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  tables  -> {C.TAB.name}/*.csv")
    print(f"  top drivers: {', '.join(summary['top_drivers'])}")
    return summary


if __name__ == "__main__":
    viz.apply_style()
    run_eda()
