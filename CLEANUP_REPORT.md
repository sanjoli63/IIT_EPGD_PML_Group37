# Repository Cleanup Report

## Audit baseline

The repository has duplicated Track A implementations. The working source
implementation is `track_a_detector.py`; `track_a_kaggle_notebook.py` has been
changed into a thin wrapper that imports the shared module. The separate
`track_a_kaggle_inference.ipynb` contains its own inference code so it can be
uploaded without the project Python files; its parity tests should be run
whenever the shared detector changes.

The person-independent baseline is:

- `person_disjoint_svm_baseline/svm.joblib`
- `person_disjoint_svm_baseline/config.json`
- `person_disjoint_svm_baseline/svm_train_users.csv`
- `person_disjoint_svm_baseline/svm_train_images.csv`
- `person_disjoint_svm_baseline/heldout_users.csv`
- `person_disjoint_svm_validation/predictions.csv`

This baseline excludes held-out people and recorded 500-image validation
personnel. It should be used for reproducible comparisons until a better
model passes the same split.

## Preserved results

- Dense and selective-search candidate oracle:
  `archive/experiment_outputs/classical_proposal_benchmark_500/` and
  `archive/experiment_outputs/classical_selective_search_500/`
- Rich-classifier and regression comparison:
  `archive/experiment_outputs/classical_classifier_validation/`
- Candidate-IoU ranking implementation: `track_a_iou_ranker.py`
- Checkpointed ranker mining: `track_a_iou_rankers_mining_checkpoint.npz`
- Split manifests and validation predictions
- Unit tests and shared chunk/merge utilities

## Archive policy

Experiment scripts, old CSV reports, overlay folders, and cached legacy models
should be moved to `archive/` instead of deleted until the competition
submission is finalized. The archive preserves Git-independent reproducibility
information while keeping the repository root maintainable.

## Latest cleanup

Deleted `tempCodeRunnerFile.py`, a temporary editor scratch file. Existing
models, archived experiments, results, datasets and partial training
checkpoints were retained because their reproducibility value is uncertain.
The cleanup is conservative; these files have not been certified as unused.
The duplicate experimental Kaggle validation script, earlier submission CSV,
five-image runtime profile, and completed comparison reports were moved into
`archive/`. The evaluation and training scripts still at the root are retained
because their imports, tests, and reproducibility workflows depend on them.

## Verified candidate oracle

- Original stride-80 dense proposals: mean best IoU 0.6106
- Dense stride-40 aspect proposals: mean best IoU 0.7144
- Selective search: mean best IoU 0.7354

These are oracle values, not achievable detection claims.
