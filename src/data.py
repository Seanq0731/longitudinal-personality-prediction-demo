"""Load this demo's fictional train cohort; no lab-path defaults or cluster APIs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_predictors
from .settings import ALL_FEATURES, MARKER, OUTCOME_WAVE, W11, require


def checked_ids(values):
    require(isinstance(values, list) and bool(values), "Missing fictional split IDs.")
    require(all(isinstance(v, str) and v.strip() == v and v for v in values), "Invalid fictional split ID.")
    require(len(set(values)) == len(values), "Duplicate fictional split ID.")
    return set(values)


def load_training(directory):
    directory = Path(directory).expanduser().resolve()
    with (directory / "synthetic_manifest.json").open(encoding="utf-8") as f:
        manifest = json.load(f)
    require(manifest.get("data_origin") == MARKER, "Use inputs produced by the synthetic generator.")
    with (directory / "split.json").open(encoding="utf-8") as f:
        split = json.load(f)
    train, test = checked_ids(split.get("train_ids")), checked_ids(split.get("test_ids"))
    require(not train & test, "Train and reserved test IDs overlap.")
    require(len(train) >= 100 and len(test) >= 10, "Fictional split is too small.")
    require(type(split.get("seed")) is int, "Missing integer split seed.")
    measurements = pd.read_csv(directory / "measurements.csv", dtype=str, keep_default_na=False)
    outcomes = pd.read_csv(directory / "outcomes.csv", dtype=str, keep_default_na=False)
    require("person_id" in measurements and set(outcomes.columns) == {"person_id", "outcome_wave", *W11},
            "Unexpected fictional input schema.")
    require(outcomes.columns.is_unique and not outcomes.person_id.duplicated().any(), "Duplicate outcome ID.")
    require(set(measurements.person_id) == train | test and set(outcomes.person_id) == train | test,
            "Input IDs do not match the declared fictional cohort.")
    # Shared CSVs are initially read as strings. Only training rows are converted
    # to scores, summarized or evaluated; reserved rows are not numerically parsed.
    measurements = measurements.loc[measurements.person_id.isin(train)].copy()
    outcomes = outcomes.loc[outcomes.person_id.isin(train)].copy()
    require(pd.to_numeric(outcomes.outcome_wave, errors="raise").eq(OUTCOME_WAVE).all(),
            "Unexpected outcome wave.")
    predictors = build_predictors(measurements).set_index("person_id").sort_index()
    targets = outcomes.set_index("person_id").loc[predictors.index, list(W11)].apply(pd.to_numeric, errors="raise")
    y = targets.to_numpy(dtype=float)
    require(np.isfinite(y).all() and ((y >= 0) & (y <= 192)).all(), "Invalid fictional outcome scores.")
    require(set(predictors.index) == train and len(predictors) == len(train), "Incomplete training cohort.")
    require(not np.isinf(predictors[list(ALL_FEATURES)].to_numpy(dtype=float)).any(), "Infinite predictor value.")
    audit = {"n_train": len(train), "n_reserved_test_excluded": len(test),
             "n_predictors_full_history": len(ALL_FEATURES),
             "missing_training_predictor_cells": int(predictors.isna().sum().sum()),
             "predictor_cutoff_wave": 6, "outcome_wave": OUTCOME_WAVE}
    return predictors, y, audit, split["seed"]
