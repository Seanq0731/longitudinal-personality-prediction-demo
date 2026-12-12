"""Generate arbitrary fictional longitudinal cases; never read external data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import DOMAINS, MARKER, OUTCOME_WAVE, SEED, W11, require

INPUT_NAMES = ("measurements.csv", "outcomes.csv", "split.json", "synthetic_manifest.json")


def generate_synthetic(directory, seed=SEED, n_train=200, n_test=50):
    require(type(n_train) is int and n_train >= 100 and type(n_test) is int and n_test >= 10,
            "Use at least 100 fictional training and 10 reserved test cases.")
    directory = Path(directory).expanduser().resolve()
    require(not any((directory / name).exists() for name in INPUT_NAMES),
            "Synthetic inputs already exist; choose another output directory.")
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    ids = [f"FICTION_{i:05d}" for i in range(n)]
    latent = rng.normal(size=(n, 5))
    earlier = np.clip(100 + 20 * latent, 0, 192)
    bdi = np.clip(17 + 5 * latent[:, 3, None] + rng.normal(0, 4, (n, 1))
                  + rng.normal(0, 1.3, (n, 1)) * (np.arange(6) - 2.5)
                  + rng.normal(0, 3, (n, 6)), 0, 63)
    phc = 52 + rng.normal(0, 7, (n, 1)) + rng.normal(0, 3, (n, 6))
    mhc = 50 - 3 * latent[:, 3, None] + rng.normal(0, 6, (n, 1)) + rng.normal(0, 3, (n, 6))
    social = np.clip(2.5 - 0.2 * latent[:, 2, None] + rng.normal(0, 0.4, (n, 1))
                     + rng.normal(0, 0.2, (n, 6)), 0, 5)
    # Toy outcomes contain hand-chosen prior/current associations and noise.
    # These effects are illustrative, not clinical or research-derived estimates.
    history_signal = (bdi[:, :5].mean(axis=1) - 17) / 8
    health_signal = (mhc[:, 1:5].mean(axis=1) - 50) / 8
    later = 25 + 0.75 * earlier + rng.normal(0, 7, size=earlier.shape)
    later += history_signal[:, None] * np.array([0, 0, 0, 3, 0])
    later += health_signal[:, None] * np.array([0, 0, 1, -1, 0])
    later = np.clip(later, 0, 192)
    for array in (bdi, phc, mhc, social):
        array[:, :5][rng.random((n, 5)) < 0.2] = np.nan
    for array in (phc, mhc, social):
        array[rng.random(n) < 0.1, 5] = np.nan
        array[:, 0] = np.nan  # HSI/SAS demo histories start at wave 2.
    for array in (bdi, phc, mhc, social):
        array[0, :5] = np.nan  # Demonstrate a person without observed history.
    rows = []
    for i, person_id in enumerate(ids):
        for w in range(6):
            row = dict(person_id=person_id, wave=w + 1, BDI=bdi[i, w],
                       HSI_PHC_T=phc[i, w], HSI_MHC_T=mhc[i, w], SAS_C134=social[i, w])
            row.update({f"NEO_{d}": earlier[i, j] if w == 5 else np.nan for j, d in enumerate(DOMAINS)})
            rows.append(row)
    outcomes = pd.DataFrame({"person_id": ids, "outcome_wave": OUTCOME_WAVE})
    for j, name in enumerate(W11):
        outcomes[name] = later[:, j]
    order = rng.permutation(n)
    split = {"train_ids": [ids[i] for i in order[:n_train]],
             "test_ids": [ids[i] for i in order[n_train:]], "seed": seed}
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / INPUT_NAMES[0], index=False, float_format="%.10f")
    outcomes.to_csv(directory / INPUT_NAMES[1], index=False, float_format="%.10f")
    (directory / INPUT_NAMES[2]).write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "data_origin": MARKER, "seed": seed, "n_train": n_train, "n_reserved_test": n_test,
        "description": "Invented people, ordered waves and scores. No lab records or participant-derived parameters.",
        "measurement_convention": "Waves 1–6 ordered only; future outcomes at wave 11. No real dates assumed.",
        "files_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in INPUT_NAMES[:3]},
    }
    (directory / INPUT_NAMES[3]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return directory
