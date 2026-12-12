"""Use only newly generated fictional cases and temporary local files."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold

from src import evaluation
from src.cli import main
from src.data import load_training
from src.evaluation import ridge_nested_cv, run_ablation, score_out_of_fold
from src.features import RAW_COLUMNS, build_predictors
from src.settings import ALL_FEATURES, AblationError, DOMAINS, MODEL_FEATURES, W11
from src.synthetic import INPUT_NAMES, generate_synthetic


class Features(unittest.TestCase):
    def make_measurements(self):
        rows = []
        for wave in range(1, 7):
            row = {column: np.nan for column in RAW_COLUMNS}
            row.update(person_id="FICTION_EXAMPLE", wave=wave)
            row["BDI"] = {1: 1, 2: 3, 6: 63}.get(wave, np.nan)
            row["HSI_PHC_T"] = {1: 999, 2: 40, 3: 60, 6: 100}.get(wave, np.nan)
            if wave == 6:
                row.update({f"NEO_{domain}": 100 for domain in DOMAINS})
            rows.append(row)
        return pd.DataFrame(rows)

    def test_history_excludes_cutoff_and_uses_observed_wave_order(self):
        row = build_predictors(self.make_measurements()).iloc[0]
        self.assertEqual(row.BDI_PRIOR_MEAN, 2)
        self.assertEqual(row.BDI_PRIOR_LAST, 3)
        self.assertEqual(row.BDI_PRIOR_SD, 1)
        self.assertEqual(row.BDI_PRIOR_N, 2)
        self.assertEqual(row.HSI_PHC_T_PRIOR_MEAN, 50)
        self.assertEqual(row.HSI_PHC_T_PRIOR_N, 2)
        self.assertTrue(np.isnan(row.SAS_C134_PRIOR_MEAN))
        self.assertEqual(row.SAS_C134_PRIOR_N, 0)
        self.assertEqual(row.BDI_W06, 63)

    def test_future_measurements_rejected(self):
        measurements = self.make_measurements()
        future = measurements.iloc[[-1]].copy()
        future["wave"] = 11
        with self.assertRaisesRegex(AblationError, "future"):
            build_predictors(pd.concat([measurements, future], ignore_index=True))

    def test_duplicate_person_wave_rejected(self):
        measurements = self.make_measurements()
        with self.assertRaisesRegex(AblationError, "Duplicate"):
            build_predictors(pd.concat([measurements, measurements.iloc[[0]]], ignore_index=True))

    def test_verified_feature_counts_and_target_exclusion(self):
        self.assertEqual([len(v) for v in MODEL_FEATURES.values()], [9, 13, 21, 17, 25])
        self.assertEqual(len(set(ALL_FEATURES)), 25)
        self.assertTrue(all(not set(features) & set(W11) for features in MODEL_FEATURES.values()))


class SyntheticInputs(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.inputs = generate_synthetic(self.root / "inputs", n_train=100, n_test=10)

    def tearDown(self):
        self.temporary.cleanup()

    def test_reproducible_inputs_and_refusal_to_overwrite(self):
        second = generate_synthetic(self.root / "second", n_train=100, n_test=10)
        for name in INPUT_NAMES:
            self.assertEqual((self.inputs / name).read_bytes(), (second / name).read_bytes())
        with self.assertRaises(AblationError):
            generate_synthetic(self.inputs)

    def test_reserved_rows_never_numerically_parsed(self):
        x, y, audit, seed = load_training(self.inputs)
        reserved = set(json.loads((self.inputs / "split.json").read_text())["test_ids"])
        for name in ("measurements.csv", "outcomes.csv"):
            frame = pd.read_csv(self.inputs / name, dtype=str, keep_default_na=False)
            columns = [column for column in frame if column != "person_id"]
            frame.loc[frame.person_id.isin(reserved), columns] = "NOT_NUMERIC_RESERVED_ROW"
            frame.to_csv(self.inputs / name, index=False)
        new_x, new_y, new_audit, new_seed = load_training(self.inputs)
        pd.testing.assert_frame_equal(x, new_x)
        np.testing.assert_array_equal(y, new_y)
        self.assertEqual(audit, new_audit)
        self.assertEqual(seed, new_seed)
        self.assertEqual(audit["n_reserved_test_excluded"], 10)

    def test_future_outcomes_cannot_change_predictors(self):
        x, y, _, _ = load_training(self.inputs)
        outcomes = pd.read_csv(self.inputs / "outcomes.csv")
        outcomes[list(W11)] += 0.5
        outcomes.to_csv(self.inputs / "outcomes.csv", index=False)
        new_x, new_y, _, _ = load_training(self.inputs)
        pd.testing.assert_frame_equal(x, new_x)
        np.testing.assert_allclose(new_y, y + 0.5, atol=1e-9)

    def test_split_overlap_rejected(self):
        path = self.inputs / "split.json"
        split = json.loads(path.read_text())
        split["test_ids"][0] = split["train_ids"][0]
        path.write_text(json.dumps(split))
        with self.assertRaisesRegex(AblationError, "overlap"):
            load_training(self.inputs)

    def test_duplicate_outcome_id_rejected(self):
        frame = pd.read_csv(self.inputs / "outcomes.csv")
        frame.loc[1, "person_id"] = frame.loc[0, "person_id"]
        frame.to_csv(self.inputs / "outcomes.csv", index=False)
        with self.assertRaisesRegex(AblationError, "Duplicate"):
            load_training(self.inputs)

    def test_cli_refuses_existing_output_directory_before_fitting(self):
        output = self.root / "existing"
        output.mkdir()
        (output / "keep.txt").write_text("keep")
        with self.assertRaises(AblationError):
            main(["--input-dir", str(self.inputs), "--out-dir", str(output)])
        self.assertEqual((output / "keep.txt").read_text(), "keep")

    def test_all_models_and_traits_share_outer_folds(self):
        predictors, targets, _, seed = load_training(self.inputs)
        original = evaluation.ridge_nested_cv
        seen = []

        def record(x, y, outer, split_seed, alpha_grid):
            seen.append([(fit.copy(), check.copy()) for fit, check in outer])
            self.assertEqual(split_seed, seed)
            return original(x, y, outer, split_seed, alpha_grid=alpha_grid)

        with patch.object(evaluation, "ridge_nested_cv", side_effect=record), contextlib.redirect_stdout(io.StringIO()):
            comparison, metrics, folds = run_ablation(predictors, targets, seed, alpha_grid=[1.0])
        self.assertEqual((len(comparison), len(metrics), len(folds)), (5, 25, 125))
        self.assertEqual(len(seen), 25)
        for split_list in seen:
            for (fit, check), (expected_fit, expected_check) in zip(split_list, seen[0]):
                np.testing.assert_array_equal(fit, expected_fit)
                np.testing.assert_array_equal(check, expected_check)
        for table in (comparison, metrics, folds):
            self.assertNotIn("person_id", table.columns)
        self.assertTrue(np.isfinite(metrics.nested_cv_mae).all())
        for _, row in comparison.iterrows():
            self.assertAlmostEqual(row.BDI_minus_CURRENT_CV_MAE,
                                   row.BDI_HISTORY_CONTROL_CV_MAE-row.M1_CURRENT_CV_MAE)


class NestedEvaluation(unittest.TestCase):
    def toy_arrays(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(40, 4))
        x[:, 0] = np.arange(40)
        x[::3, 1] = np.nan
        x[:, 3] = np.nan
        y = np.arange(40) * 0.1 + rng.normal(size=40)
        return x, y

    def test_tuner_only_receives_outer_training_rows_and_handles_missing_columns(self):
        x, y = self.toy_arrays()
        outer = list(KFold(5, shuffle=True, random_state=42).split(x))
        seen = []

        def tuner_factory(*args, **kwargs):
            tuner = GridSearchCV(*args, **kwargs)
            original_fit = tuner.fit

            def fit(train_x, train_y, **fit_kwargs):
                seen.append((train_x.copy(), train_y.copy()))
                return original_fit(train_x, train_y, **fit_kwargs)
            tuner.fit = fit
            return tuner

        with patch.object(evaluation, "GridSearchCV", side_effect=tuner_factory):
            predicted, folds = ridge_nested_cv(x, y, outer, 42, alpha_grid=[0.1, 1.0])
        self.assertEqual(len(seen), 5)
        for (train_x, train_y), (fit, check) in zip(seen, outer):
            np.testing.assert_array_equal(train_x, x[fit])
            np.testing.assert_array_equal(train_y, y[fit])
            self.assertFalse(set(train_x[:, 0]) & set(x[check, 0]))
        self.assertTrue(np.isfinite(predicted).all())
        self.assertEqual(sum(f["n_validation"] for f in folds), len(y))

    def test_overlapping_or_repeated_validation_splits_rejected(self):
        x, y = self.toy_arrays()
        outer = list(KFold(5).split(x))
        with self.assertRaises(AblationError):
            ridge_nested_cv(x, y, [outer[0]] * 5, 42, alpha_grid=[1.0])
        fit, check = outer[0]
        outer[0] = (np.append(fit, check[0]), check)
        with self.assertRaises(AblationError):
            ridge_nested_cv(x, y, outer, 42, alpha_grid=[1.0])

    def test_constant_correlations_are_undefined_and_metrics_correct(self):
        result = score_out_of_fold(np.arange(5, dtype=float), np.ones(5))
        self.assertIsNone(result["nested_cv_pearson"])
        self.assertIsNone(result["nested_cv_spearman"])
        self.assertAlmostEqual(result["nested_cv_mae"], 1.4)


if __name__ == "__main__":
    unittest.main()
