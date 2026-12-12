"""Nested Ridge evaluation adapted from source excerpts supplied in chat."""

import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .settings import ALPHA_GRID, DOMAINS, INNER_FOLDS, MODEL_FEATURES, OUTER_FOLDS, require


def validate_outer_splits(splits, n):
    coverage = np.zeros(n, dtype=int)
    for fit, check in splits:
        fit, check = np.asarray(fit), np.asarray(check)
        require(fit.ndim == check.ndim == 1 and fit.dtype.kind in "iu" and check.dtype.kind in "iu",
                "Fold indices must be integer vectors.")
        require(len(fit) >= INNER_FOLDS and len(check) > 0, "Fold is too small.")
        require(((fit >= 0) & (fit < n)).all() and ((check >= 0) & (check < n)).all(), "Fold index outside training cohort.")
        require(len(set(fit)) == len(fit) and len(set(check)) == len(check), "Duplicate fold index.")
        require(not set(fit) & set(check) and set(fit) | set(check) == set(range(n)), "Fold fit/validation rows overlap or omit cases.")
        coverage[check] += 1
    require((coverage == 1).all(), "Each training person must receive exactly one outer validation prediction.")


def ridge_nested_cv(x, y, outer_splits, seed, alpha_grid=ALPHA_GRID):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(x.ndim == 2 and y.ndim == 1 and len(x) == len(y), "Incompatible feature/target shapes.")
    require(np.isfinite(y).all() and not np.isinf(x).any(), "Invalid evaluation array values.")
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    require(alpha_grid.ndim == 1 and len(alpha_grid) > 0 and np.isfinite(alpha_grid).all()
            and (alpha_grid > 0).all(), "Ridge alpha grid must be positive and finite.")
    outer_splits = list(outer_splits)
    validate_outer_splits(outer_splits, len(y))
    pred = np.full(len(y), np.nan)
    folds = []
    for fold_number, (outer_train, outer_valid) in enumerate(outer_splits, 1):
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()), ("model", Ridge()),
        ])
        inner = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed + 10000 + fold_number)
        tuner = GridSearchCV(pipeline, {"model__alpha": alpha_grid}, scoring="neg_mean_absolute_error",
                             cv=inner, n_jobs=1, error_score="raise", refit=True)
        tuner.fit(x[outer_train], y[outer_train])
        fold_preds = tuner.predict(x[outer_valid])
        require(np.isfinite(fold_preds).all(), "Nonfinite outer-fold prediction.")
        pred[outer_valid] = fold_preds
        folds.append({"outer_fold": fold_number, "n_validation": len(outer_valid),
                      "outer_fold_mae": float(mean_absolute_error(y[outer_valid], fold_preds)),
                      "selected_alpha_inner_cv": float(tuner.best_params_["model__alpha"])})
    require(np.isfinite(pred).all(), "Incomplete out-of-fold predictions.")
    return pred, folds


def score_out_of_fold(y, pred):
    pearson, spearman = None, None
    if np.ptp(y) > 1e-10 and np.ptp(pred) > 1e-10:
        pearson, spearman = float(pearsonr(y, pred)[0]), float(spearmanr(y, pred)[0])
    return {"nested_cv_mae": float(mean_absolute_error(y, pred)),
            "nested_cv_rmse": math.sqrt(float(mean_squared_error(y, pred))),
            "nested_cv_r2": float(r2_score(y, pred)),
            "nested_cv_pearson": pearson, "nested_cv_spearman": spearman}


def run_ablation(predictors, targets, seed, alpha_grid=ALPHA_GRID):
    require(len(predictors) == len(targets) and predictors.index.is_unique, "Unaligned or repeated training people.")
    outer = list(KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed).split(predictors))
    metric_rows, fold_rows, comparisons = [], [], []
    for j, domain in enumerate(DOMAINS):
        y = targets[:, j]
        maes = {}
        for name, features in MODEL_FEATURES.items():
            x = predictors[list(features)].to_numpy(dtype=float)
            predicted, folds = ridge_nested_cv(x, y, outer, seed, alpha_grid=alpha_grid)
            score = score_out_of_fold(y, predicted)
            maes[name] = score["nested_cv_mae"]
            metric_rows.append(dict(domain=domain, model=name, n_train_only=len(y),
                                    n_predictors=len(features), n_outer_folds=OUTER_FOLDS,
                                    n_inner_folds=INNER_FOLDS, **score, data_status="SYNTHETIC_ONLY"))
            fold_rows.extend(dict(domain=domain, model=name, **fold) for fold in folds)
        current, control = maes["M1_ALL_CURRENT"], maes["BDI_HISTORY_CONTROL"]
        hsi, sas, both = (maes[k] for k in ("PLUS_HSI_HISTORY", "PLUS_SAS_HISTORY", "PLUS_HSI_SAS_HISTORY"))
        comparisons.append(dict(domain=domain, n_train_only=len(y),
            M1_CURRENT_CV_MAE=current, BDI_HISTORY_CONTROL_CV_MAE=control,
            PLUS_HSI_HISTORY_CV_MAE=hsi, PLUS_SAS_HISTORY_CV_MAE=sas, PLUS_HSI_SAS_HISTORY_CV_MAE=both,
            BDI_minus_CURRENT_CV_MAE=control-current, HSI_increment_vs_BDI_CV_MAE=hsi-control,
            SAS_increment_vs_BDI_CV_MAE=sas-control, BOTH_increment_vs_BDI_CV_MAE=both-control,
            BOTH_minus_HSI_CV_MAE=both-hsi, BOTH_minus_SAS_CV_MAE=both-sas,
            lower_CV_MAE_is_better="YES", data_status="SYNTHETIC_ONLY"))
        print(f"Completed fictional outcome {domain}: five model comparisons.", flush=True)
    return pd.DataFrame(comparisons), pd.DataFrame(metric_rows), pd.DataFrame(fold_rows)
