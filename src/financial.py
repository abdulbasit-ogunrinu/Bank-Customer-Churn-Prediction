"""
Financial exposure and cost-sensitive decision analysis.

Two deliberately separated tiers
--------------------------------
Tier A - Balance exposure. Requires no assumption about profitability:
         "customers the model flags as high-risk hold $X of deposits."
Tier B - Expected contribution at risk and cost-optimal targeting. Requires explicit
         assumptions (contact cost, retention success rate, margin, fee income), which
         are stated in config.BusinessCase and stress-tested in a sensitivity grid.

Decision rule
-------------
Targeting customer i costs C and, with probability s, saves contribution V_i.
Expected net benefit of targeting = p_i * s * V_i - C.

So the break-even probability is  p*_i = C / (s * V_i).

Because p*_i falls as V_i rises, high-value customers justify a *lower* probability
threshold. A single flat threshold is only correct if every customer is worth the same,
which is emphatically not true here. Both are reported so the difference is visible.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

BC = C.BASE_CASE


# --------------------------------------------------------------------------------------
# Core economics
# --------------------------------------------------------------------------------------
def contribution(balance, bc: C.BusinessCase = BC):
    return bc.contribution(np.asarray(balance, dtype=float))


def net_benefit(y, p, balance, threshold: float, bc: C.BusinessCase = BC) -> float:
    """Realised net benefit of targeting everyone with p >= threshold.

    net benefit = s * (contribution of churners caught) - C * (customers contacted)
    """
    y = np.asarray(y)
    targeted = np.asarray(p) >= threshold
    V = contribution(balance, bc)
    caught = V[(y == 1) & targeted].sum()
    return bc.retention_success_rate * caught - bc.contact_cost * targeted.sum()


def policy_cost(y, p, balance, threshold: float, bc: C.BusinessCase = BC) -> dict:
    """Full cost decomposition for one threshold (realised, not expected)."""
    y = np.asarray(y)
    targeted = np.asarray(p) >= threshold
    V = contribution(balance, bc)

    n_targeted = int(targeted.sum())
    tp = int((targeted & (y == 1)).sum())
    fp = int((targeted & (y == 0)).sum())
    fn = int((~targeted & (y == 1)).sum())

    contact = bc.contact_cost * n_targeted
    lost_saved = (1 - bc.retention_success_rate) * V[targeted & (y == 1)].sum()
    lost_missed = V[~targeted & (y == 1)].sum()
    total = contact + lost_saved + lost_missed

    do_nothing = V[y == 1].sum()
    return {
        "threshold": threshold,
        "n_targeted": n_targeted,
        "targeted_share": n_targeted / len(y),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / n_targeted if n_targeted else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "contact_cost": contact,
        "value_lost_from_unsaved_targeted": lost_saved,
        "value_lost_from_missed_churners": lost_missed,
        "total_cost": total,
        "cost_do_nothing": do_nothing,
        "net_benefit": do_nothing - total,
        "value_caught": V[targeted & (y == 1)].sum(),
        "balance_targeted": float(np.asarray(balance)[targeted].sum()),
        "balance_caught": float(np.asarray(balance)[(targeted) & (y == 1)].sum()),
    }


def sweep_thresholds(y, p, balance, bc: C.BusinessCase = BC,
                     grid=None) -> pd.DataFrame:
    grid = grid if grid is not None else C.THRESHOLD_GRID
    return pd.DataFrame([policy_cost(y, p, balance, t, bc) for t in grid])


def optimal_threshold(y, p, balance, bc: C.BusinessCase = BC, grid=None) -> tuple[float, float]:
    sw = sweep_thresholds(y, p, balance, bc, grid)
    i = sw["net_benefit"].idxmax()
    return float(sw.loc[i, "threshold"]), float(sw.loc[i, "net_benefit"])


def value_weighted_policy(y, p, balance, bc: C.BusinessCase = BC) -> dict:
    """Target exactly those customers whose own break-even probability is cleared."""
    y = np.asarray(y)
    p = np.asarray(p)
    V = contribution(balance, bc)
    p_star = bc.contact_cost / (bc.retention_success_rate * np.maximum(V, 1e-9))
    targeted = p >= p_star

    n_targeted = int(targeted.sum())
    tp = int((targeted & (y == 1)).sum())
    fp = int((targeted & (y == 0)).sum())
    fn = int((~targeted & (y == 1)).sum())
    contact = bc.contact_cost * n_targeted
    lost_saved = (1 - bc.retention_success_rate) * V[targeted & (y == 1)].sum()
    lost_missed = V[~targeted & (y == 1)].sum()
    total = contact + lost_saved + lost_missed
    do_nothing = V[y == 1].sum()

    return {
        "policy": "value-weighted",
        "n_targeted": n_targeted,
        "targeted_share": n_targeted / len(y),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / n_targeted if n_targeted else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "contact_cost": contact,
        "total_cost": total,
        "net_benefit": do_nothing - total,
        "balance_targeted": float(np.asarray(balance)[targeted].sum()),
        "mean_break_even_prob": float(p_star[targeted].mean()) if n_targeted else np.nan,
    }


# --------------------------------------------------------------------------------------
# Exposure & segmentation
# --------------------------------------------------------------------------------------
def exposure_by_tier(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tiers = C.RISK_TIERS
    for name, lo, hi in tiers:
        if name == "Very High":
            m = pred["p_final"] >= lo
        else:
            m = (pred["p_final"] >= lo) & (pred["p_final"] < hi)
        sub = pred[m]
        if len(sub) == 0:
            continue
        V = contribution(sub["balance"])
        rows.append({
            "risk_tier": name,
            "prob_range": f"{lo:.0%}-{hi:.0%}",
            "n_customers": len(sub),
            "share_of_customers": len(sub) / len(pred),
            "actual_churn_rate": sub["y_true"].mean(),
            "lift_vs_base": sub["y_true"].mean() / pred["y_true"].mean(),
            "balance": sub["balance"].sum(),
            "share_of_balance": sub["balance"].sum() / pred["balance"].sum(),
            "mean_balance": sub["balance"].mean(),
            "expected_churners": float(sub["p_final"].sum()),
            "actual_churners": int(sub["y_true"].sum()),
            "expected_contribution_at_risk": float((sub["p_final"] * V).sum()),
            "balance_exposure_expected": float((sub["p_final"] * sub["balance"]).sum()),
        })
    return pd.DataFrame(rows)


def decile_lift(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred.copy()
    d["decile"] = pd.qcut(d["p_final"].rank(method="first", ascending=False), 10,
                          labels=[f"D{i}" for i in range(1, 11)])
    g = d.groupby("decile", observed=True).agg(
        n=("p_final", "size"),
        churners=("y_true", "sum"),
        mean_p=("p_final", "mean"),
        balance=("balance", "sum"),
    )
    g["churn_rate"] = g["churners"] / g["n"]
    g["lift"] = g["churn_rate"] / pred["y_true"].mean()
    g["cum_churners"] = g["churners"].cumsum()
    g["cum_capture"] = g["cum_churners"] / pred["y_true"].sum()
    g["cum_balance"] = g["balance"].cumsum()
    return g.reset_index()


def capacity_table(pred: pd.DataFrame, shares=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1.0)) -> pd.DataFrame:
    """If the bank can only contact the top X% by risk, what does it get?"""
    d = pred.sort_values("p_final", ascending=False).reset_index(drop=True)
    rows = []
    n = len(d)
    for share in shares:
        k = max(1, int(round(share * n)))
        sub = d.iloc[:k]
        V = contribution(sub["balance"])
        caught = V[sub["y_true"] == 1].sum()
        nb = BC.retention_success_rate * caught - BC.contact_cost * k
        rows.append({
            "capacity_share": share,
            "n_contacted": k,
            "churners_caught": int(sub["y_true"].sum()),
            "capture_rate": sub["y_true"].sum() / d["y_true"].sum(),
            "precision": sub["y_true"].mean(),
            "balance_contacted": sub["balance"].sum(),
            "balance_at_risk_caught": sub.loc[sub["y_true"] == 1, "balance"].sum(),
            "contact_cost": BC.contact_cost * k,
            "net_benefit": nb,
        })
    return pd.DataFrame(rows)


def sensitivity_grid(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optimal flat threshold and its net benefit across cost / success assumptions."""
    thr = C.THRESHOLD_GRID
    t_rows, b_rows = [], []
    for cost in C.CONTACT_COST_GRID:
        t_row, b_row = {"contact_cost": cost}, {"contact_cost": cost}
        for s in C.RETENTION_SUCCESS_GRID:
            bc = C.BusinessCase(contact_cost=cost, retention_success_rate=s,
                                net_margin_rate=BC.net_margin_rate,
                                annual_fee_income=BC.annual_fee_income,
                                horizon_years=BC.horizon_years)
            t, nb = optimal_threshold(oof["y_true"], oof["p"], oof["balance"], bc, thr)
            t_row[f"s={s:.2f}"] = t
            b_row[f"s={s:.2f}"] = nb
        t_rows.append(t_row)
        b_rows.append(b_row)
    return pd.DataFrame(t_rows), pd.DataFrame(b_rows)


def channel_scenarios(oof: pd.DataFrame) -> pd.DataFrame:
    """How the optimal threshold moves when the intervention itself changes."""
    rows = []
    for name, cost, s in C.CHANNELS:
        bc = C.BusinessCase(contact_cost=cost, retention_success_rate=s,
                            net_margin_rate=BC.net_margin_rate,
                            annual_fee_income=BC.annual_fee_income,
                            horizon_years=BC.horizon_years)
        t, _ = optimal_threshold(oof["y_true"], oof["p"], oof["balance"], bc)
        pol = policy_cost(oof["y_true"], oof["p"], oof["balance"], t, bc)
        vw = value_weighted_policy(oof["y_true"], oof["p"], oof["balance"], bc)
        rows.append({
            "channel": name,
            "contact_cost": cost,
            "retention_success": s,
            "optimal_flat_threshold": t,
            "n_targeted": pol["n_targeted"],
            "targeted_share": pol["targeted_share"],
            "precision": pol["precision"],
            "recall": pol["recall"],
            "net_benefit": pol["net_benefit"],
            "value_weighted_targeted_share": vw["targeted_share"],
            "value_weighted_net_benefit": vw["net_benefit"],
            "break_even_for_mean_customer": bc.break_even_probability(
                bc.contribution(oof["balance"].mean())),
        })
    return pd.DataFrame(rows)


def break_even_by_balance(pred: pd.DataFrame, bc: C.BusinessCase = BC) -> pd.DataFrame:
    """Show that the break-even probability falls as account balance rises."""
    edges = [-1, 0, 75_000, 100_000, 125_000, 150_000, 200_000, 1e9]
    labels = ["Zero", "<75k", "75-100k", "100-125k", "125-150k", "150-200k", "200k+"]
    d = pred.copy()
    d["band"] = pd.cut(d["balance"], bins=edges, labels=labels)
    rows = []
    for band, sub in d.groupby("band", observed=True):
        V = bc.contribution(sub["balance"].mean())
        p_star = bc.break_even_probability(V)
        rows.append({
            "balance_band": str(band),
            "n_customers": len(sub),
            "mean_balance": sub["balance"].mean(),
            "contribution_at_risk_per_customer": V,
            "break_even_probability": p_star,
            "share_clearing_break_even": (sub["p_final"] >= p_star).mean(),
            "churners": int(sub["y_true"].sum()),
            "balance_exposure": sub.loc[sub["y_true"] == 1, "balance"].sum(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def run_financial() -> dict:
    print("Financial exposure & decision analysis")
    pred = pd.read_csv(C.TAB / "predictions_test.csv")
    oof = pd.read_csv(C.TAB / "oof_train_predictions.csv")

    n_test, n_book = len(pred), 10_000
    scale = n_book / n_test

    # ---- Tier A: balance exposure (no profitability assumptions) --------------------
    tiers = exposure_by_tier(pred)
    tiers.to_csv(C.TAB / "t10_exposure_by_risk_tier.csv", index=False)

    high_risk = pred[pred["p_final"] >= 0.5]
    bal_exposure = {
        "book_size": n_book,
        "test_size": n_test,
        "total_balance_test": float(pred["balance"].sum()),
        "total_balance_book": float(pred["balance"].sum() * scale),
        "churned_balance_test": float(pred.loc[pred["y_true"] == 1, "balance"].sum()),
        "churned_balance_book": float(pred.loc[pred["y_true"] == 1, "balance"].sum() * scale),
        "high_risk_n": int(len(high_risk)),
        "high_risk_balance_test": float(high_risk["balance"].sum()),
        "high_risk_balance_book": float(high_risk["balance"].sum() * scale),
        "high_risk_actual_churners": int(high_risk["y_true"].sum()),
        "high_risk_balance_of_churners_test": float(high_risk.loc[high_risk["y_true"] == 1, "balance"].sum()),
        "high_risk_balance_of_churners_book": float(high_risk.loc[high_risk["y_true"] == 1, "balance"].sum() * scale),
        "expected_balance_exposure_test": float((pred["p_final"] * pred["balance"]).sum()),
        "expected_balance_exposure_book": float((pred["p_final"] * pred["balance"]).sum() * scale),
        "high_value_threshold": 150_000,
        "high_value_n": int((pred["balance"] >= 150_000).sum()),
        "high_value_churners": int(((pred["balance"] >= 150_000) & (pred["y_true"] == 1)).sum()),
        "high_value_high_risk": int(((pred["balance"] >= 150_000) & (pred["p_final"] >= 0.5)).sum()),
    }

    # ---- Tier B: expected contribution at risk -------------------------------------
    V = contribution(pred["balance"])
    bal_exposure["expected_contribution_at_risk_test"] = float((pred["p_final"] * V).sum())
    bal_exposure["expected_contribution_at_risk_book"] = float((pred["p_final"] * V).sum() * scale)
    bal_exposure["realised_contribution_of_churners_test"] = float(V[pred["y_true"] == 1].sum())

    # ---- threshold sweep on OOF (validation) ----------------------------------------
    sweep = sweep_thresholds(oof["y_true"], oof["p"], oof["balance"])
    sweep.to_csv(C.TAB / "t11_threshold_sweep_oof.csv", index=False)

    t_opt, nb_opt = optimal_threshold(oof["y_true"], oof["p"], oof["balance"])
    t_flat_analytic = BC.break_even_probability(BC.contribution(pred["balance"].mean()))

    pol_opt = policy_cost(oof["y_true"], oof["p"], oof["balance"], t_opt)
    pol_50 = policy_cost(oof["y_true"], oof["p"], oof["balance"], 0.50)
    pol_vw = value_weighted_policy(oof["y_true"], oof["p"], oof["balance"])

    # ---- apply the chosen policies to the untouched test set -----------------------
    test_policies = []
    for name, t in [("Cost-optimal flat threshold", t_opt),
                    ("Naive 0.50 threshold", 0.50),
                    ("Analytic break-even (mean customer)", t_flat_analytic)]:
        d = policy_cost(pred["y_true"], pred["p_final"], pred["balance"], t)
        d["policy"] = name
        test_policies.append(d)

    vw_test = value_weighted_policy(pred["y_true"], pred["p_final"], pred["balance"])
    vw_test["policy"] = "Value-weighted (per-customer threshold)"
    test_policies.append(vw_test)
    pol_df = pd.DataFrame(test_policies)
    pol_df = pol_df[["policy", "threshold", "n_targeted", "targeted_share", "tp", "fp", "fn",
                     "precision", "recall", "contact_cost", "total_cost", "cost_do_nothing",
                     "net_benefit", "balance_targeted"]]
    pol_df["threshold"] = pol_df["threshold"].apply(
        lambda v: "per-customer" if pd.isna(v) else f"{v:.3f}")
    pol_df["cost_do_nothing"] = pol_df["cost_do_nothing"].fillna(
        float(contribution(pred["balance"])[pred["y_true"] == 1].sum()))
    pol_df.to_csv(C.TAB / "t12_policy_comparison_test.csv", index=False)

    # ---- capacity-constrained retention -------------------------------------------
    cap = capacity_table(pred)
    cap.to_csv(C.TAB / "t13_capacity_curve_test.csv", index=False)

    # ---- intervention design & break-even by balance -------------------------------
    channels = channel_scenarios(oof)
    channels.to_csv(C.TAB / "t14_channel_scenarios.csv", index=False)

    be_bal = break_even_by_balance(pred)
    be_bal.to_csv(C.TAB / "t15_break_even_by_balance.csv", index=False)

    # ---- sensitivity ---------------------------------------------------------------
    t_grid, b_grid = sensitivity_grid(oof)
    t_grid.to_csv(C.TAB / "t16_sensitivity_threshold.csv", index=False)
    b_grid.to_csv(C.TAB / "t17_sensitivity_net_benefit.csv", index=False)

    horizon_rows = []
    for h in (1, 2, 3, 5):
        bc = C.BusinessCase(horizon_years=h)
        t, nb = optimal_threshold(oof["y_true"], oof["p"], oof["balance"], bc)
        p_star = bc.break_even_probability(bc.contribution(pred["balance"].mean()))
        horizon_rows.append({"horizon_years": h, "optimal_flat_threshold": t,
                             "net_benefit_oof": nb, "analytic_mean_threshold": p_star})
    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df.to_csv(C.TAB / "t18_horizon_sensitivity.csv", index=False)

    # ---- high-value focus list -----------------------------------------------------
    hv = pred[pred["balance"] >= 150_000].copy()
    hv["contribution_at_risk"] = contribution(hv["balance"])
    hv["expected_loss"] = hv["p_final"] * hv["contribution_at_risk"]
    hv = hv.sort_values(["p_final", "balance"], ascending=False)
    hv.head(200).to_csv(C.TAB / "t19_priority_contact_list_test.csv", index=False)

    out = {
        "assumptions": {
            "contact_cost": BC.contact_cost,
            "retention_success_rate": BC.retention_success_rate,
            "net_margin_rate": BC.net_margin_rate,
            "annual_fee_income": BC.annual_fee_income,
            "horizon_years": BC.horizon_years,
            "mean_contribution": float(contribution(pred["balance"].mean())),
            "median_contribution": float(np.median(contribution(pred["balance"]))),
        },
        "exposure": bal_exposure,
        "optimal_threshold_oof": t_opt,
        "optimal_net_benefit_oof": nb_opt,
        "analytic_break_even_mean_customer": t_flat_analytic,
        "policy_oof": {"optimal": pol_opt, "at_0.50": pol_50, "value_weighted": pol_vw},
        "policy_test": pol_df.to_dict(orient="records"),
        "tiers": tiers.to_dict(orient="records"),
        "capacity": cap.to_dict(orient="records"),
        "channels": channels.to_dict(orient="records"),
        "break_even_by_balance": be_bal.to_dict(orient="records"),
        "horizon": horizon_df.to_dict(orient="records"),
        "sensitivity_threshold": t_grid.to_dict(orient="records"),
        "sensitivity_net_benefit": b_grid.to_dict(orient="records"),
    }
    (C.OUT / "financial_results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    print(f"  balance exposure (high-risk, p>=0.50): ${bal_exposure['high_risk_balance_book']:,.0f} on a ${n_book:,} book")
    print(f"  expected balance exposure (all customers): ${bal_exposure['expected_balance_exposure_book']:,.0f}")
    print(f"  cost-optimal flat threshold (OOF): {t_opt:.2f}  |  analytic break-even: {t_flat_analytic:.3f}")
    print(f"  net benefit OOF: ${nb_opt:,.0f} vs ${pol_50['net_benefit']:,.0f} at 0.50")
    print(f"  value-weighted policy targets {pol_vw['n_targeted']:,} ({pol_vw['targeted_share']:.1%}) "
          f"for ${pol_vw['net_benefit']:,.0f} net benefit")
    return out


if __name__ == "__main__":
    run_financial()
