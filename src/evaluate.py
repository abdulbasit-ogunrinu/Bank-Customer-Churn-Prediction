"""
Model evaluation visuals: discrimination, calibration, confusion and threshold behaviour.

All plots are produced from the held-out test set (discrimination / calibration) or from
out-of-fold training predictions (threshold selection curves), never a mixture.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from . import config as C
from . import viz

MODEL_STYLE = {
    "Logistic Regression": (C.PALETTE["slate"], "-"),
    "HistGradientBoosting": (C.PALETTE["amber"], "-"),
    "XGBoost": (C.PALETTE["teal"], "-"),
}


# --------------------------------------------------------------------------------------
def fig_roc_pr(pred: pd.DataFrame) -> None:
    y = pred["y_true"].values
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    fig.suptitle("Gradient boosting separates churners clearly better than logistic regression",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    variants = [("Logistic Regression", "p_lr_cal"), ("HistGradientBoosting", "p_hgb_cal"),
                ("XGBoost", "p_xgb_cal")]

    ax = axes[0]
    for label, col in variants:
        fpr, tpr, _ = roc_curve(y, pred[col])
        colr, ls = MODEL_STYLE[label]
        ax.plot(fpr, tpr, color=colr, ls=ls, lw=2.1, label=f"{label}  (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="#B0BAC2", ls=":", lw=1.4, label="Random (AUC 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("(a) ROC curves", loc="left")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0, 1.01)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    base = y.mean()
    for label, col in variants:
        prec, rec, _ = precision_recall_curve(y, pred[col])
        ap = average_precision_score(y, pred[col])
        colr, ls = MODEL_STYLE[label]
        ax.plot(rec, prec, color=colr, ls=ls, lw=2.1, label=f"{label}  (PR-AUC {ap:.3f})")
    ax.axhline(base, color=C.PALETTE["coral"], ls="--", lw=1.3, label=f"No-skill ({base:.1%})")
    ax.set_xlabel("Recall (share of churners found)")
    ax.set_ylabel("Precision (share of alerts that are real)")
    ax.set_title("(b) Precision-recall curves", loc="left")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Held-out test set (n=2,000). Curves use isotonic-calibrated probabilities, which are monotone transforms and therefore leave ROC/PR unchanged.")
    viz.save(fig, "07_roc_pr_curves.png")


def fig_calibration(pred: pd.DataFrame) -> None:
    y = pred["y_true"].values
    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.28)
    fig.suptitle("Isotonic calibration repairs over-confident probabilities - and Brier scores confirm it",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    pairs = [("Logistic Regression", "p_lr", "p_lr_cal"), ("XGBoost", "p_xgb", "p_xgb_cal")]
    for k, (label, raw, cal) in enumerate(pairs):
        ax = fig.add_subplot(gs[0, k])
        ax.plot([0, 1], [0, 1], color="#B0BAC2", ls=":", lw=1.4, label="Perfect calibration")
        for col, ls, name, alpha in [(raw, "--", "raw", 0.85), (cal, "-", "isotonic", 1.0)]:
            frac, mean_pred = calibration_curve(y, pred[col], n_bins=10, strategy="quantile")
            brier = np.mean((pred[col] - y) ** 2)
            ax.plot(mean_pred, frac, ls, marker="o", ms=4.5, lw=2.0, alpha=alpha,
                    color=C.PALETTE["coral"] if ls == "--" else C.PALETTE["teal"],
                    label=f"{name} (Brier {brier:.4f})")
        ax.set_xlabel("Predicted churn probability")
        ax.set_ylabel("Observed churn rate")
        ax.set_title(f"({'ab'[k]}) {label}", loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(pred.loc[pred["y_true"] == 0, "p_final"], bins=30, alpha=0.7, label="Retained",
            color=C.PALETTE["slate"])
    ax.hist(pred.loc[pred["y_true"] == 1, "p_final"], bins=30, alpha=0.7, label="Churned",
            color=C.PALETTE["coral"])
    ax.set_xlabel("Predicted churn probability (final model)")
    ax.set_ylabel("Customers")
    ax.set_title("(c) Score distribution by outcome", loc="left")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Reliability curves use 10 quantile bins on the test set. A point on the diagonal means predicted = observed.")
    viz.save(fig, "08_calibration.png")


def _draw_cm(ax, cm, title, note):
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()
    ax.imshow([[tn, fp], [fn, tp]], cmap="Blues", vmin=0, vmax=cm.max() * 1.05)
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            share = v / total
            ax.text(j, i, f"{labels[i][j]}\n{v:,}  ({share:.1%})", ha="center", va="center",
                    fontsize=10.5, fontweight="bold",
                    color="white" if v > cm.max() * 0.55 else "#1F2A33")
    ax.set_xticks([0, 1], ["Predicted\nstays", "Predicted\nchurns"])
    ax.set_yticks([0, 1], ["Actually\nstayed", "Actually\nchurned"])
    ax.set_title(title, loc="left")
    ax.grid(False)


def fig_confusion(pred: pd.DataFrame, t_opt: float, best_label: str) -> None:
    y = pred["y_true"].values
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2))
    fig.suptitle("The 0.50 cut-off is not neutral: it misses a large share of churners",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    col_for = {
        "Logistic Regression": "p_lr_cal",
        "HistGradientBoosting": "p_hgb_cal",
        "XGBoost": "p_xgb_cal",
    }
    specs = [
        ("p_lr_cal", 0.50, "(a) Logistic regression @ 0.50", "Default cut-off"),
        (col_for[best_label], 0.50, f"(b) {best_label} @ 0.50", "Default cut-off"),
        ("p_final", t_opt, f"(c) {best_label} @ {t_opt:.2f}", "Cost-optimal cut-off"),
    ]
    for ax, (col, t, title, note) in zip(axes, specs):
        yhat = (pred[col].values >= t).astype(int)
        cm = confusion_matrix(y, yhat, labels=[0, 1])
        _draw_cm(ax, cm, title, note)

    fig.tight_layout()
    viz.footer(fig, "Test set, n=2,000; probabilities isotonic-calibrated. Rows are actual outcomes; columns are predictions.")
    viz.save(fig, "09_confusion_matrices.png")


def fig_threshold_curves(oof: pd.DataFrame, t_opt: float, t_analytic: float) -> None:
    from .financial import policy_cost

    grid = np.round(np.arange(0.02, 0.96, 0.01), 3)
    rows = [policy_cost(oof["y_true"], oof["p"], oof["balance"], t) for t in grid]
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))
    fig.suptitle("Threshold choice trades recall against precision - and the cost curve is not minimised at 0.50",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.02)

    ax = axes[0]
    ax.plot(df["threshold"], df["precision"], lw=2.1, color=C.PALETTE["teal"], label="Precision")
    ax.plot(df["threshold"], df["recall"], lw=2.1, color=C.PALETTE["coral"], label="Recall")
    ax.plot(df["threshold"], 2 * df["precision"] * df["recall"] / (df["precision"] + df["recall"]),
            lw=1.8, ls="--", color=C.PALETTE["amber"], label="F1")
    ax.axvline(0.50, color=C.PALETTE["slate"], ls=":", lw=1.6, label="0.50 default")
    ax.axvline(t_opt, color=C.PALETTE["navy"], ls="-.", lw=1.6, label=f"Cost-optimal {t_opt:.2f}")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Score")
    ax.set_title("(a) Precision, recall and F1 vs threshold", loc="left")
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.plot(df["threshold"], df["net_benefit"] / 1000, lw=2.2, color=C.PALETTE["navy"],
            label="Net benefit")
    ax.axhline(0, color="#B0BAC2", lw=1)
    ax.axvline(t_opt, color=C.PALETTE["teal"], ls="-.", lw=1.6,
               label=f"Cost-optimal {t_opt:.2f}")
    ax.axvline(0.50, color=C.PALETTE["slate"], ls=":", lw=1.6, label="0.50 default")
    ax.axvline(t_analytic, color=C.PALETTE["amber"], ls="--", lw=1.4,
               label=f"Analytic break-even {t_analytic:.2f}")

    ymax = df["net_benefit"].max() / 1000
    ax.set_ylim(-12, ymax * 1.06)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8.8)
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Net benefit vs no action ($ thousands)")
    ax.set_title("(b) Expected business value vs threshold", loc="left")
    ax.set_xlim(0, 0.95)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Out-of-fold training predictions (n=8,000) - the threshold is chosen here, never on the test set.")
    viz.save(fig, "10_threshold_analysis.png")


def fig_segments(pred: pd.DataFrame, tiers: pd.DataFrame) -> None:
    from .financial import decile_lift

    lift = decile_lift(pred)
    lift.to_csv(C.TAB / "t23_decile_lift.csv", index=False)
    base = float(pred["y_true"].mean())
    d1_lift = float(lift["churn_rate"].iloc[0]) / base
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(f"Risk ranking is highly concentrated: the top decile churns at {d1_lift:.1f}x the base rate",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.03)

    ax = axes[0]
    ax.bar(tiers["risk_tier"], tiers["n_customers"], color=C.PALETTE["light"], label="Customers")
    ax2 = ax.twinx()
    ax2.plot(tiers["risk_tier"], tiers["actual_churn_rate"], "o-", color=C.PALETTE["coral"], lw=2.2, ms=7,
             label="Actual churn rate")
    for x, r, n in zip(tiers["risk_tier"], tiers["actual_churn_rate"], tiers["n_customers"]):
        ax2.annotate(f"{r:.0%}", (x, r), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=9, color=C.PALETTE["coral"], fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax2.set_ylim(0, 1.05)
    viz.pct_axis(ax2)
    ax.set_title("(a) Predicted risk tier vs realised churn", loc="left")
    ax.set_ylabel("Customers")
    ax2.set_ylabel("Actual churn rate", color=C.PALETTE["coral"])
    ax.grid(False)
    ax.spines[["top"]].set_visible(False)

    ax = axes[1]
    colors = [C.PALETTE["coral"] if i < 2 else C.PALETTE["teal"] for i in range(len(lift))]
    ax.bar(lift["decile"], lift["churn_rate"], color=colors, width=0.72)
    ax.axhline(pred["y_true"].mean(), color=C.PALETTE["navy"], ls="--", lw=1.4)
    ax.annotate(f"base rate {base:.1%}", (9.4, base), xytext=(0, 6), ha="right",
                textcoords="offset points", fontsize=8.5, color=C.PALETTE["navy"])
    for x, v in zip(lift["decile"], lift["churn_rate"]):
        ax.annotate(f"{v:.0%}", (x, v), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color="#2A3540")
    ax.set_title("(b) Actual churn rate by risk decile", loc="left")
    ax.set_xlabel("Decile of predicted risk (D1 = highest)")
    ax.set_ylabel("Churn rate")
    viz.pct_axis(ax)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    ax.plot(np.arange(1, 11) / 10, lift["cum_capture"], "o-", color=C.PALETTE["navy"], lw=2.2, ms=6,
            label="Model")
    ax.plot([0, 1], [0, 1], ls=":", color="#B0BAC2", lw=1.5, label="Random targeting")
    ax.fill_between(np.arange(1, 11) / 10, lift["cum_capture"], np.arange(1, 11) / 10,
                    color=C.PALETTE["teal"], alpha=0.12)
    for x, v in zip(np.arange(1, 11) / 10, lift["cum_capture"]):
        if round(x * 10) in (1, 2, 3, 5):
            ax.annotate(f"{v:.0%}", (x, v), textcoords="offset points", xytext=(4, -12),
                        fontsize=8.5, color=C.PALETTE["navy"], fontweight="bold")
    ax.set_title("(c) Cumulative capture of churners", loc="left")
    ax.set_xlabel("Share of book contacted (highest risk first)")
    ax.set_ylabel("Share of churners captured")
    viz.pct_axis(ax)
    viz.pct_axis(ax, "x")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Test set, n=2,000. Tiers are absolute probability bands; deciles are rank-based.")
    viz.save(fig, "11_risk_segmentation.png")


def fig_exposure(pred: pd.DataFrame, tiers: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("Risk-based targeting finds churned deposits far faster than chance",
                 fontsize=13.5, fontweight="bold", color=C.PALETTE["navy"], y=1.03)

    ax = axes[0]
    x = np.arange(len(tiers))
    ax.bar(x - 0.2, tiers["share_of_customers"], 0.38, label="Share of customers",
           color=C.PALETTE["light"])
    ax.bar(x + 0.2, tiers["share_of_balance"], 0.38, label="Share of balance",
           color=C.PALETTE["navy"])
    ax.set_xticks(x, tiers["risk_tier"])
    ax.set_title("(a) Customer share vs balance share", loc="left")
    viz.pct_axis(ax)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.bar(tiers["risk_tier"], tiers["balance_exposure_expected"] / 1e6,
           color=[C.PALETTE["coral"], C.PALETTE["amber"], C.PALETTE["teal"], C.PALETTE["slate"]])
    for i, v in enumerate(tiers["balance_exposure_expected"] / 1e6):
        ax.annotate(f"${v:,.1f}m", (i, v), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9, fontweight="bold", color="#2A3540")
    ax.set_title("(b) Expected balance exposure by tier", loc="left")
    ax.set_ylabel("$ millions (probability-weighted)")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    d = pred.sort_values("p_final", ascending=False).reset_index(drop=True)
    churn_bal = np.where(d["y_true"].values == 1, d["balance"].values, 0.0)
    cum = np.cumsum(churn_bal)
    xs = np.arange(1, len(d) + 1) / len(d)
    ax.plot(xs, cum / cum[-1], lw=2.2, color=C.PALETTE["coral"],
            label="Churned balance captured")
    ax.plot([0, 1], [0, 1], ls=":", color="#B0BAC2", lw=1.5, label="Proportional")
    for frac in (0.1, 0.2, 0.3):
        idx = int(frac * len(d))
        cap = cum[idx - 1] / cum[-1]
        ax.plot([frac], [cap], "o", color=C.PALETTE["navy"], ms=6)
        ax.annotate(f"{cap:.0%}", (frac, cap), xytext=(7, -13), textcoords="offset points",
                    fontsize=8.5, fontweight="bold", color=C.PALETTE["navy"])
    ax.set_title("(c) Share of churned deposits found", loc="left")
    ax.set_xlabel("Share of book contacted (highest risk first)")
    ax.set_ylabel("Cumulative share of churned balance")
    viz.pct_axis(ax)
    viz.pct_axis(ax, "x")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    viz.footer(fig, "Test set. Balance is account balance, not bank revenue or profit.")
    viz.save(fig, "12_financial_exposure.png")


def fig_capacity(pred: pd.DataFrame) -> None:
    from .financial import capacity_table

    cap = capacity_table(pred)
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    vals = cap["net_benefit"] / 1000
    x = np.arange(len(cap))
    peak = int(np.argmax(vals.values))
    ax.bar(x, vals, width=0.68,
           color=[C.PALETTE["teal"] if i == peak else C.PALETTE["navy"] for i in range(len(cap))])
    for i, r in cap.iterrows():
        v = r.net_benefit / 1000
        ax.annotate(f"${v:,.0f}k\n{r.capture_rate:.0%} of churners",
                    (i, v), xytext=(0, 7 if v >= 0 else -7),
                    textcoords="offset points", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.2, color="#2A3540",
                    linespacing=1.35)
    ax.axhline(0, color="#B0BAC2", lw=1)
    ax.set_xlabel("Operational capacity: share of book contacted")
    ax.set_ylabel("Net benefit vs no action ($ thousands)")
    ax.set_title("Net benefit peaks at ~30% coverage - contacting the whole book destroys value",
                 loc="left")
    ax.set_xticks(x, [f"{v:.0%}" for v in cap["capacity_share"]])
    ax.set_xlim(-0.6, len(cap) - 0.4)
    ax.set_ylim(min(vals.min() * 1.75, -22), vals.max() * 1.30)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    viz.footer(fig, "Test set. Contact cost $100, retention success 25%, one-year contribution horizon.")
    viz.save(fig, "13_capacity_curve.png")


# --------------------------------------------------------------------------------------
def run_evaluation() -> dict:
    print("Evaluation visuals")
    pred = pd.read_csv(C.TAB / "predictions_test.csv")
    oof = pd.read_csv(C.TAB / "oof_train_predictions.csv")
    fin = json.loads((C.OUT / "financial_results.json").read_text(encoding="utf-8"))
    mdl = json.loads((C.OUT / "model_results.json").read_text(encoding="utf-8"))
    t_opt = fin["optimal_threshold_oof"]
    t_analytic = fin["analytic_break_even_mean_customer"]
    tiers = pd.DataFrame(fin["tiers"])

    fig_roc_pr(pred)
    fig_calibration(pred)
    fig_confusion(pred, t_opt, mdl["best_model_label"])
    fig_threshold_curves(oof, t_opt, t_analytic)
    fig_segments(pred, tiers)
    fig_exposure(pred, tiers)
    fig_capacity(pred)

    return {"optimal_threshold": t_opt}
