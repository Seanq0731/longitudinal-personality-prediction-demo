# Local synthetic-demo verification

Completed successfully using only newly generated fictional inputs:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/generate_synthetic_data.py
python3 scripts/run_demo.py
```

- All 14 behavioral tests passed.
- The default generator created 250 fictional cases, with 1,500 predictor-wave
  rows: 200 training cases and 50 reserved test cases.
- The full benchmark completed all five models and five outcomes using five
  outer folds, four inner folds, and the original 16-value Ridge grid.
- Predictor counts verified: 9, 13, 21, 17, 25.
- Report schemas verified: five comparison rows, 25 model/outcome metric rows,
  125 outer-fold metric rows, and one JSON configuration.
- Every model/outcome has 200 outer validation predictions across its folds;
  all chosen Ridge alphas belong to the configured grid.
- Aggregate CSV reports contain no case-identifier column.
- No RIS connection, lab-data read, or inherited research-module import was
  performed. Local construction and verification preceded the separately
  authorized private GitHub upload.
- All 10 Python source files compile.

Tests include rejection of future predictor waves, histories excluding the
cutoff wave, missing-history behavior, reserved-row exclusion before numerical
processing, target-independent predictors, split/identity checks, disjoint and
complete outer folds, outer-training-only tuning, identical folds across model
comparisons, deterministic generation, and output overwrite protection.

Numerical values under `outputs/demo/` are synthetic demonstration results.
They do not reproduce or validate historical SPAN findings. Full provenance,
configuration and limitations are described in `README.md`, `CONTRIBUTIONS.md`,
and `outputs/demo/run_details_SYNTHETIC.json`.
