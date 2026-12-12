"""Local synthetic-only entry point and aggregate report writing."""

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from .data import load_training
from .evaluation import run_ablation
from .settings import ALPHA_GRID, DOMAIN_LABELS, INNER_FOLDS, MARKER, MODEL_FEATURES, OUTER_FOLDS, OUTPUT_NAMES, require
from .synthetic import INPUT_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/demo")
    args = parser.parse_args(argv)
    source, dest = args.input_dir.expanduser().resolve(), args.out_dir.expanduser().resolve()
    require(not dest.exists(), "Output directory already exists; choose a new --out-dir.")
    require(dest != source and source not in dest.parents and dest not in source.parents,
            "Inputs and reports must be separate directories.")
    os.umask(0o077)
    print("SYNTHETIC longitudinal demonstration — no human records or lab findings", flush=True)
    predictors, targets, audit, seed = load_training(source)
    print(f"Fictional training cases: {audit['n_train']}; reserved test cases excluded: {audit['n_reserved_test_excluded']}", flush=True)
    comparisons, metrics, folds = run_ablation(predictors, targets, seed)
    config = {
        "status": "SYNTHETIC_DOMAIN_ABLATION_COMPLETE", "data_origin": MARKER,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "audit": audit,
        "seed": seed, "models": MODEL_FEATURES, "domain_labels": DOMAIN_LABELS,
        "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
        "alpha_grid": [float(a) for a in ALPHA_GRID], "selection_metric": "negative MAE",
        "preprocessing": "Median imputation + missing indicators + scaling, fitted inside each inner/outer training split",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "input_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in INPUT_NAMES},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((ROOT / "src").glob("*.py"))},
        "limitations": [
            "All cases, parameters and outcomes are invented; results do not reproduce the research report.",
            "Questionnaire-like column names are retained for schema illustration, not clinical scoring or interpretation.",
            "History aggregation is a new demo convention: observed means, latest observed values, population SD, counts.",
            "Only ordered predictor waves 1–6 are used; calendar timing is not modeled.",
            "One predictor row per fictional person; this is not repeated-window grouped CV.",
            "This five-model ablation omits the standalone M0 model and the report's other analyses.",
            "Reserved CSV rows are read as text for ID checks but not numerically parsed, fitted or scored.",
            "Method comparisons are exploratory; no winner, causal inference, or independent confirmation is claimed.",
        ],
        "lab_data_accessed": False, "real_research_results_reproduced": False,
        "row_level_predictions_exported": False,
    }
    dest.mkdir(parents=True, mode=0o700)
    for name, frame in zip(OUTPUT_NAMES[:3], (comparisons, metrics, folds)):
        frame.to_csv(dest / name, index=False, float_format="%.8f")
    (dest / OUTPUT_NAMES[3]).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("\nSYNTHETIC comparisons (negative differences favor the added history):")
    print(comparisons[["domain", "BDI_minus_CURRENT_CV_MAE", "HSI_increment_vs_BDI_CV_MAE", "SAS_increment_vs_BDI_CV_MAE", "BOTH_increment_vs_BDI_CV_MAE"]].to_string(index=False))
    print("Saved three aggregate CSVs and one configuration JSON. No case-level predictions exported.")
    return dest
