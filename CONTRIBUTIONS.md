# Contribution and adaptation record

Sean Qin stated that the files in his longitudinal-study folder were created
during his work. Exact line-level history has not been independently verified.

The local demonstration adapts source and feature definitions supplied in chat:

- `span_history_domain_ablation_cv.py`: five model comparisons, nested Ridge
  evaluation, aggregate metrics, and comparison formulas.
- `span_bdi_elasticnet_from_ridge.py`: supplied domain/column declarations only.
- `span_multidomain_ridge_from_bdi.py`: supplied current/history feature-group
  declarations only.

Only these excerpts were used; no RIS connection, cluster file fetch, original
feature-table read, or other research-script copying occurred.

New demonstration components include independently generated fictional
measurements, past-only feature construction with documented aggregation
conventions, a local synthetic loader, modular packaging, reproducibility
metadata, tests, and documentation. The original loader's private-run metadata
requirements were replaced with clearly synthetic provenance; no lab-scoring
validation or completion status is fabricated.

The selected original script consumes an already constructed feature table.
Recreating the feature names does not establish equivalence to the original
questionnaire scoring, missingness conventions, or history aggregation. The
new demo does not reproduce the complete longitudinal study or its findings.

Methods implemented by standard scientific libraries are credited through
dependencies, rather than claimed as newly invented algorithms. This
demonstration publishes no research results. Initially prepared privately, the
repository was made public at Sean Qin's direction for portfolio review. No
project-wide open-source license has been added; third-party rights and
collaborator attribution remain distinct from these demonstration methods.
