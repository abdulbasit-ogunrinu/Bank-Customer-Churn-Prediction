"""
Model training, tuning and probability calibration.

Protocol (deliberately strict, to avoid optimistic bias)
--------------------------------------------------------
1. One stratified 80/20 split. The 20% test set is untouched until final evaluation.
2. Hyper-parameters are tuned with 5-fold stratified CV *inside the training set only*.
3. Thresholds are chosen from out-of-fold (OOF) training predictions, never from test.
4. Calibration is fitted on OOF training predictions (isotonic), then frozen and applied
   to the test set. This is the same information CalibratedClassifierCV would use, but
   far cheaper for gradient-boosted models.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier

from . import config as C
from .data_prep import build_dataset, feature_columns

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_LABELS = {
    "dummy": "Baseline (predict base rate)",
    "lr": "Logistic Regression",
    "hgb": "HistGradientBoosting",
    "xgb": "XGBoost",
}


# --------------------------------------------------------------------------------------
# Pipeline construction
# --------------------------------------------------------------------------------------
def make_preprocessor(numeric, categorical, scale: bool, drop_first: bool = True) -> ColumnTransformer:
    # Dropping the first level of each categorical is a full-rank reparameterisation:
    # no information is lost, but the resulting columns are no longer perfectly
    # collinear. That matters for interpretation — with every level retained, a
    # three-level geography produces three dummy columns whose SHAP values split the
    # same effect three ways, so the importance table understates the categorical and
    # local explanations show "Germany = 0" next to "France = 1".
    num_steps = [("scale", StandardScaler())] if scale else []
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  drop="first" if drop_first else None), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_estimator(kind: str, **params):
    if kind == "lr":
        base = dict(C=1.0, l1_ratio=0.0, solver="liblinear", max_iter=3000,
                    class_weight="balanced", random_state=C.SEED)
        base.update(params)
        return LogisticRegression(**base)
    if kind == "hgb":
        base = dict(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=0.5, max_depth=None, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=30, random_state=C.SEED,
        )
        base.update(params)
        return HistGradientBoostingClassifier(**base)
    if kind == "xgb":
        base = dict(
            n_estimators=400, learning_rate=0.05, max_depth=4, min_child_weight=5.0,
            subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=1.0,
            tree_method="hist", eval_metric="logloss", n_jobs=1,
            random_state=C.SEED, verbosity=0,
        )
        base.update(params)
        return XGBClassifier(**base)
    raise ValueError(f"Unknown model kind: {kind}")


def make_pipeline(kind: str, engineered: bool = True, **params) -> Pipeline:
    numeric, categorical = feature_columns(engineered, linear=(kind == "lr"))
    return Pipeline(
        [
            ("prep", make_preprocessor(numeric, categorical, scale=(kind == "lr"),
                                       drop_first=True)),
            ("model", make_estimator(kind, **params)),
        ]
    )


SEARCH_SPACES = {
    "lr": {
        "model__C": loguniform(1e-3, 1e2),
        "model__l1_ratio": [0.0, 1.0],  # 0 = ridge, 1 = lasso (replaces deprecated penalty)
        "model__class_weight": [None, "balanced"],
    },
    "hgb": {
        "model__learning_rate": loguniform(0.01, 0.25),
        "model__max_iter": randint(200, 700),
        "model__max_leaf_nodes": randint(7, 64),
        "model__min_samples_leaf": randint(10, 120),
        "model__l2_regularization": loguniform(1e-3, 10.0),
        "model__max_depth": [None, 3, 4, 5, 6],
        "model__class_weight": [None, "balanced"],
    },
    "xgb": {
        "model__n_estimators": randint(200, 800),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": loguniform(0.5, 20.0),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(1e-2, 10.0),
        "model__scale_pos_weight": [1.0, 3.9],
    },
}


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def binary_metrics(y_true, p, threshold: float = 0.5, prefix: str = "") -> dict:
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()

    eps = 1e-9
    out = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, yhat),
        "precision": precision_score(y_true, yhat, zero_division=0),
        "recall": recall_score(y_true, yhat, zero_division=0),
        "f1": f1_score(y_true, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "brier": brier_score_loss(y_true, np.clip(p, eps, 1 - eps)),
        "log_loss": log_loss(y_true, np.clip(p, eps, 1 - eps)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n_targeted": int(tp + fp),
        "targeted_rate": (tp + fp) / len(y_true),
        "churners_caught": tp / (tp + fn) if (tp + fn) else np.nan,
        "churners_missed": int(fn),
    }
    out = {f"{prefix}{k}": v for k, v in out.items()}
    return out


def calibration_slope(y_true, p) -> float:
    """Slope of y ~ logit(p). 1.0 = perfect calibration, <1 = over-confident."""
    from sklearn.linear_model import LogisticRegression as LR

    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LR(penalty=None, solver="lbfgs").fit(z.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0])


def expected_calibration_error(y_true, p, n_bins: int = 10) -> float:
    """Sample-weighted |observed - predicted| across equal-width probability bins."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    total = len(p)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / total) * abs(y_true[m].mean() - p[m].mean())
    return float(ece)


# --------------------------------------------------------------------------------------
# Feature-set screen
# --------------------------------------------------------------------------------------
def feature_set_screen(X_train, y_train) -> pd.DataFrame:
    """Does feature engineering actually help? Compare base vs engineered with CV."""
    cv = StratifiedKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for engineered in (False, True):
        for kind in ("lr", "xgb"):
            num, cat = feature_columns(engineered, linear=(kind == "lr"))
            pipe = make_pipeline(kind, engineered)
            oof = cross_val_predict(pipe, X_train, y_train, cv=cv,
                                    method="predict_proba", n_jobs=-1)[:, 1]
            rows.append({
                "feature_set": "engineered" if engineered else "raw",
                "model": MODEL_LABELS[kind],
                "n_features": len(num) + len(cat),
                "cv_roc_auc": roc_auc_score(y_train, oof),
                "cv_pr_auc": average_precision_score(y_train, oof),
                "cv_brier": brier_score_loss(y_train, oof),
                "cv_log_loss": log_loss(y_train, np.clip(oof, 1e-9, 1 - 1e-9)),
            })
            print(f"    {rows[-1]['feature_set']:>10s} | {kind.upper():<3s} "
                  f"AUC={rows[-1]['cv_roc_auc']:.4f}  PR-AUC={rows[-1]['cv_pr_auc']:.4f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Main run
# --------------------------------------------------------------------------------------
def run_modeling(verbose: bool = True) -> dict:
    X, y, df = build_dataset()
    feats = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED
    )
    if verbose:
        print(f"Modelling: train={len(X_train):,} (churn {y_train.mean():.2%}) | "
              f"test={len(X_test):,} (churn {y_test.mean():.2%})")

    cv = StratifiedKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)

    # ---- 0. feature engineering screen -------------------------------------------
    if verbose:
        print("  [1/6] feature-set screen")
    fs = feature_set_screen(X_train, y_train)
    fs.to_csv(C.TAB / "t06_feature_set_screen.csv", index=False)

    # ---- 1. baseline --------------------------------------------------------------
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    dummy_p = dummy.predict_proba(X_test)[:, 1]

    # ---- 2. tuning ----------------------------------------------------------------
    if verbose:
        print("  [2/6] hyper-parameter search (5-fold, train only)")
    tuned: dict[str, Pipeline] = {}
    cv_rows = []
    for kind in ("lr", "hgb", "xgb"):
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            make_pipeline(kind),
            SEARCH_SPACES[kind],
            n_iter=C.N_ITER_SEARCH,
            scoring="roc_auc",
            cv=cv,
            random_state=C.SEED,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        tuned[kind] = search.best_estimator_
        dt = time.perf_counter() - t0
        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        cv_rows.append({
            "model": MODEL_LABELS[kind],
            "cv_roc_auc_mean": search.cv_results_["mean_test_score"][search.best_index_],
            "cv_roc_auc_std": search.cv_results_["std_test_score"][search.best_index_],
            "fit_seconds": round(dt, 1),
            "best_params": json.dumps(best, default=str),
        })
        joblib.dump(tuned[kind], C.MODELS / f"{kind}_tuned.joblib")
        if verbose:
            print(f"    {kind.upper():<3s} best CV AUC={cv_rows[-1]['cv_roc_auc_mean']:.4f} "
                  f"({dt:.0f}s)  {best}")

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False)
    cv_df.to_csv(C.TAB / "t07_cv_results.csv", index=False)

    # ---- 3. OOF probabilities + isotonic calibration -------------------------------
    if verbose:
        print("  [3/6] out-of-fold predictions + isotonic calibration")
    oof, test_p = {}, {}
    calibrators = {}
    prob_quality = []
    for kind, pipe in tuned.items():
        oof[kind] = cross_val_predict(pipe, X_train, y_train, cv=cv,
                                      method="predict_proba", n_jobs=-1)[:, 1]
        test_p[kind] = pipe.predict_proba(X_test)[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(oof[kind], y_train)
        calibrators[kind] = iso
        oof[f"{kind}_cal"] = np.clip(iso.predict(oof[kind]), 0, 1)
        test_p[f"{kind}_cal"] = np.clip(iso.predict(test_p[kind]), 0, 1)
        joblib.dump(iso, C.MODELS / f"{kind}_isotonic.joblib")

        for suffix, calibrated in (("", False), ("_cal", True)):
            key = f"{kind}{suffix}"
            prob_quality.append({
                "model": MODEL_LABELS[kind] + (" (calibrated)" if calibrated else ""),
                "family": kind, "calibrated": calibrated,
                "oof_brier": brier_score_loss(y_train, oof[key]),
                "oof_log_loss": log_loss(y_train, np.clip(oof[key], 1e-9, 1 - 1e-9)),
                "oof_ece": expected_calibration_error(y_train.values, oof[key]),
                "test_brier": brier_score_loss(y_test, test_p[key]),
                "test_log_loss": log_loss(y_test, np.clip(test_p[key], 1e-9, 1 - 1e-9)),
                "test_ece": expected_calibration_error(y_test.values, test_p[key]),
                "test_slope": calibration_slope(y_test, test_p[key]),
            })
    prob_df = pd.DataFrame(prob_quality)
    prob_df.to_csv(C.TAB / "t09_probability_quality.csv", index=False)

    # ---- 4. comparison table ------------------------------------------------------
    if verbose:
        print("  [4/6] evaluation on the held-out test set")
    rows = []
    rows.append({"model": MODEL_LABELS["dummy"], "family": "baseline", "calibrated": False,
                 **binary_metrics(y_test, dummy_p, 0.5)})
    for kind in ("lr", "hgb", "xgb"):
        for suffix, calibrated in (("", False), ("_cal", True)):
            key = f"{kind}{suffix}"
            m = binary_metrics(y_test, test_p[key], 0.5)
            m.update({
                "model": MODEL_LABELS[kind] + (" (calibrated)" if calibrated else ""),
                "family": kind,
                "calibrated": calibrated,
                "calibration_slope": calibration_slope(y_test, test_p[key]),
                "ece_10bin": expected_calibration_error(y_test.values, test_p[key]),
            })
            rows.append(m)
    comp = pd.DataFrame(rows)

    # CV AUC for reference (model selection uses this, not the test set)
    cv_map = {r["model"]: r["cv_roc_auc_mean"] for r in cv_rows}
    comp["cv_roc_auc"] = comp["model"].str.replace(" (calibrated)", "", regex=False).map(cv_map)
    comp["cv_roc_auc"] = comp["cv_roc_auc"].fillna(comp["roc_auc"])

    ordered = ["model", "family", "calibrated", "cv_roc_auc", "roc_auc", "pr_auc", "accuracy",
               "precision", "recall", "f1", "specificity", "brier", "log_loss",
               "calibration_slope", "ece_10bin", "tp", "fp", "tn", "fn",
               "n_targeted", "targeted_rate"]
    comp = comp[[c for c in ordered if c in comp.columns]]
    comp.to_csv(C.TAB / "t08_model_comparison.csv", index=False)
    if verbose:
        print(comp[["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "brier"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- 5. select final model ----------------------------------------------------
    # Rule (validation data only): highest mean CV ROC-AUC wins the family. Within that
    # family, prefer the isotonic-calibrated version only if it lowers out-of-fold
    # Brier score - probability quality matters because probabilities feed the
    # financial model. The test set plays no part in this choice.
    label_to_kind = {v: k for k, v in MODEL_LABELS.items()}
    best_label = max(cv_map, key=cv_map.get)
    best_family = label_to_kind[best_label]
    pq = prob_df.set_index("model")
    raw_brier = pq.loc[MODEL_LABELS[best_family], "oof_brier"]
    cal_brier = pq.loc[MODEL_LABELS[best_family] + " (calibrated)", "oof_brier"]
    best_key = f"{best_family}_cal" if cal_brier < raw_brier else best_family
    if verbose:
        print(f"  selected final model: {MODEL_LABELS[best_family]} "
              f"({'calibrated' if best_key.endswith('_cal') else 'raw'}; "
              f"OOF Brier {raw_brier:.4f} raw vs {cal_brier:.4f} calibrated)")

    # ---- 6. persist predictions ---------------------------------------------------
    pred = pd.DataFrame({
        "customer_index": X_test.index,
        "y_true": y_test.values,
        "balance": df.loc[X_test.index, "Balance"].values,
        "estimated_salary": df.loc[X_test.index, "EstimatedSalary"].values,
        "age": df.loc[X_test.index, "Age"].values,
        "tenure": df.loc[X_test.index, "Tenure"].values,
        "num_products": df.loc[X_test.index, "NumOfProducts"].values,
        "is_active": df.loc[X_test.index, "IsActiveMember"].values,
        "geography": df.loc[X_test.index, "Geography"].values,
        "gender": df.loc[X_test.index, "Gender"].values,
        "p_lr": test_p["lr"],
        "p_lr_cal": test_p["lr_cal"],
        "p_hgb": test_p["hgb"],
        "p_hgb_cal": test_p["hgb_cal"],
        "p_xgb": test_p["xgb"],
        "p_xgb_cal": test_p["xgb_cal"],
        "p_final": test_p[best_key],
    })
    pred.to_csv(C.TAB / "predictions_test.csv", index=False)

    # OOF frame for threshold selection (training customers only)
    oof_frame = pd.DataFrame({
        "customer_index": X_train.index,
        "y_true": y_train.values,
        "p": oof[best_key],
        "balance": df.loc[X_train.index, "Balance"].values,
        "num_products": df.loc[X_train.index, "NumOfProducts"].values,
        "is_active": df.loc[X_train.index, "IsActiveMember"].values,
        "age": df.loc[X_train.index, "Age"].values,
        "geography": df.loc[X_train.index, "Geography"].values,
        "gender": df.loc[X_train.index, "Gender"].values,
    })
    oof_frame.to_csv(C.TAB / "oof_train_predictions.csv", index=False)

    results = {
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_churn_rate": float(y_train.mean()), "test_churn_rate": float(y_test.mean()),
        "best_family": best_family,
        "best_key": best_key,
        "best_model_label": MODEL_LABELS[best_family],
        "final_is_calibrated": best_key.endswith("_cal"),
        "cv": cv_df.to_dict(orient="records"),
        "feature_screen": fs.to_dict(orient="records"),
        "probability_quality": prob_df.to_dict(orient="records"),
        "comparison": comp.to_dict(orient="records"),
        "test_index": X_test.index.tolist(),
        "features": feats,
        "numeric": list(C.NUMERIC),
        "categorical": list(C.CATEGORICAL),
        "lr_features": feature_columns(True, linear=True),
    }
    (C.OUT / "model_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    joblib.dump({"features": feats, "numeric": list(C.NUMERIC), "categorical": list(C.CATEGORICAL)},
                C.MODELS / "feature_spec.joblib")
    return results


if __name__ == "__main__":
    run_modeling()
