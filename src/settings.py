"""Feature groups reconstructed from Sean's chat-supplied definitions."""

import numpy as np

DOMAINS = tuple("ACENO")
DOMAIN_LABELS = dict(zip(DOMAINS, (
    "Agreeableness", "Conscientiousness", "Extraversion",
    "Negative Emotionality", "Openness",
)))
W06 = tuple(f"NEO_W06__{d}" for d in DOMAINS)
W11 = tuple(f"NEO_W11_PROVISIONAL__{d}" for d in DOMAINS)
BDI_HISTORY = tuple(f"BDI_{s}" for s in ("PRIOR_MEAN", "PRIOR_LAST", "PRIOR_SD", "PRIOR_N"))
FEATURE_CURRENT = ("HSI_PHC_W06_T", "HSI_MHC_W06_T", "SAS_C134_W06")
CONSTRUCTS = ("HSI_PHC_T", "HSI_MHC_T", "SAS_C134")
STATS = ("PRIOR_MEAN", "PRIOR_LAST", "PRIOR_SD", "PRIOR_N")
HISTORY = tuple(f"{c}_{s}" for c in CONSTRUCTS for s in STATS)
HSI_HISTORY = tuple(k for k in HISTORY if k.startswith("HSI_"))
SAS_HISTORY = tuple(k for k in HISTORY if k.startswith("SAS_"))
CURRENT = (*W06, "BDI_W06", *FEATURE_CURRENT)
BDI_CONTROL = (*CURRENT, *BDI_HISTORY)
MODEL_FEATURES = {
    "M1_ALL_CURRENT": CURRENT,
    "BDI_HISTORY_CONTROL": BDI_CONTROL,
    "PLUS_HSI_HISTORY": (*BDI_CONTROL, *HSI_HISTORY),
    "PLUS_SAS_HISTORY": (*BDI_CONTROL, *SAS_HISTORY),
    "PLUS_HSI_SAS_HISTORY": (*BDI_CONTROL, *HISTORY),
}
ALL_FEATURES = MODEL_FEATURES["PLUS_HSI_SAS_HISTORY"]
ALPHA_GRID = np.logspace(-3, 4, 16)
OUTER_FOLDS, INNER_FOLDS, SEED = 5, 4, 42
CUTOFF_WAVE, OUTCOME_WAVE = 6, 11
MARKER = "independently_generated_longitudinal_synthetic_demo"
OUTPUT_NAMES = (
    "domain_ablation_nested_cv_SYNTHETIC.csv",
    "metrics_nested_cv_SYNTHETIC.csv",
    "fold_metrics_nested_cv_SYNTHETIC.csv",
    "run_details_SYNTHETIC.json",
)


class AblationError(ValueError):
    """Validation failure reported without including case-level values."""


def require(condition, message):
    if not condition:
        raise AblationError(message)
