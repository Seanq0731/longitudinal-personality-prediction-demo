"""New demo-only feature construction, not the lab's questionnaire-scoring code."""

import numpy as np
import pandas as pd

from .settings import ALL_FEATURES, CONSTRUCTS, CUTOFF_WAVE, DOMAINS, STATS, W06, require

RAW_COLUMNS = ("person_id", "wave", "BDI", *CONSTRUCTS, *(f"NEO_{d}" for d in DOMAINS))


def history_summary(values):
    observed = np.asarray(values, dtype=float)
    observed = observed[np.isfinite(observed)]
    if not len(observed):
        return (np.nan, np.nan, np.nan, 0.0)
    # Population SD is an explicit demo convention; original aggregation was not audited.
    return (float(observed.mean()), float(observed[-1]), float(observed.std(ddof=0)), float(len(observed)))


def build_predictors(measurements):
    require(set(measurements.columns) == set(RAW_COLUMNS) and measurements.columns.is_unique,
            "Unexpected synthetic measurement schema.")
    data = measurements.copy()
    data["person_id"] = data["person_id"].astype(str).str.strip()
    require(not data.person_id.eq("").any(), "Missing fictional person ID.")
    data["wave"] = pd.to_numeric(data.wave, errors="raise")
    require(data.wave.isin(range(1, CUTOFF_WAVE + 1)).all(),
            "Only predictor waves 1 through 6 are allowed; future waves are excluded.")
    require(not data.duplicated(["person_id", "wave"]).any(), "Duplicate person/wave measurement.")
    numeric_columns = [c for c in RAW_COLUMNS if c not in ("person_id", "wave")]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column].replace("", np.nan), errors="raise")
    require(not np.isinf(data[numeric_columns].to_numpy(dtype=float)).any(), "Infinite measurement value.")
    records = []
    for person_id, group in data.groupby("person_id", sort=True):
        group = group.sort_values("wave")
        current = group.loc[group.wave.eq(CUTOFF_WAVE)]
        require(len(current) == 1, "Exactly one cutoff-wave row is required per fictional person.")
        current = current.iloc[0]
        record = {"person_id": person_id}
        for domain, name in zip(DOMAINS, W06):
            value = float(current[f"NEO_{domain}"])
            require(np.isfinite(value) and 0 <= value <= 192, "Invalid earlier-personality demo score.")
            record[name] = value
        bdi = float(current.BDI)
        require(np.isfinite(bdi) and 0 <= bdi <= 63, "Invalid cutoff-wave BDI demo score.")
        record["BDI_W06"] = bdi
        for construct, name in zip(CONSTRUCTS, ("HSI_PHC_W06_T", "HSI_MHC_W06_T", "SAS_C134_W06")):
            record[name] = float(current[construct])
        # Wave order only: no inferred calendar dates or assumed elapsed intervals.
        for construct, prefix, first_wave in (("BDI", "BDI", 1), *((c, c, 2) for c in CONSTRUCTS)):
            prior = group.loc[group.wave.between(first_wave, CUTOFF_WAVE - 1), construct]
            if construct == "BDI":
                valid = prior.dropna()
                require(valid.between(0, 63).all(), "Invalid prior BDI demo measurement.")
            for stat, value in zip(STATS, history_summary(prior)):
                record[f"{prefix}_{stat}"] = value
        records.append(record)
    require(bool(records), "No fictional predictor rows.")
    return pd.DataFrame(records, columns=["person_id", *ALL_FEATURES])
