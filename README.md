# Hand Gesture Detection Project

## 1. Install dependencies

Open PowerShell in this folder:

```powershell
cd C:\Users\hp\Downloads\Hand_Gesture_Detection_Project
python -m pip install -r requirements_track_a.txt
```

## 2. Configure Kaggle authentication once

Do not paste the API token into Python source code or commit it to this project.

1. Log in to Kaggle and open <https://www.kaggle.com/settings/api>.
2. Generate a new API token. If an old token was exposed, revoke it first.
3. Save the new token persistently from PowerShell:

```powershell
$token = Read-Host "Paste your new Kaggle API token"
$kaggleDir = Join-Path $env:USERPROFILE ".kaggle"
New-Item -ItemType Directory -Force $kaggleDir | Out-Null
Set-Content -Path (Join-Path $kaggleDir "access_token") -Value $token -NoNewline
Remove-Variable token
```

The token is saved at:

```text
C:\Users\hp\.kaggle\access_token
```

This avoids authenticating every time. Do not upload or share this file.

## 3. Verify authentication

```powershell
python authenticate.py
```

Expected output:

```text
Authenticated as: your_kaggle_username
```

If Kaggle returns an access error, open both competition pages in a browser and accept their rules before downloading.

## 4. Download the competitions

```powershell
python download_competitions.py
```

The script downloads:

- `e-pgd-pml-fall-2026_a` — Track A hand detection
- `hand-gesture-recognition-competition-track-b` — Track B gesture classification

KaggleHub stores the files in its cache. Track A is normally located at:

```text
C:\Users\hp\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data
```

## 5. Run Track A

The portable notebook and chunked inference workflow are described below.
The detector's final-training mode can also be started explicitly:

```powershell
python track_a_detector.py --train-final
```

Training and inference can be computationally expensive.
The default `rich` feature mode combines HOG, uniform LBP, HSV/YCrCb histograms, edge-orientation histograms, and gradient statistics. Use `--feature-mode hog` to reproduce the HOG-only baseline. The selected feature mode is saved with the model.

## 6. Run internal validation

```powershell
python track_a_detector.py `
  --validation `
  --output validation_predictions.csv `
  --max-train-images 10000 `
  --max-validation-images 1000
```

Validation reports mean IoU using people held out from training. Track A's Kaggle metric is mean box IoU.

Analyze validation failures:

```powershell
python analyze_validation_errors.py validation_predictions.csv
```

The report categorizes missed/false-positive detections, poor localization, and acceptable detections, and summarizes IoU by ground-truth hand area.

## Compare classical CV changes

To compare colour spaces, thresholding, morphology, contours, and HOG on the same validation images:

```powershell
python run_classical_experiments.py --limit 50
```

The report is saved as `classical_experiment_results.csv`. Compare `mean_iou` first, then `iou_ge_0_50` and `iou_ge_0_75`. Only keep a change if its score improves on the same fixed validation set.

## Frozen-SVM quality-ranking experiment

The separate experiment compares SVM confidence, predicted localization quality,
and a fixed combination of the two on the same sliding-window candidates. It
does not retrain or overwrite the SVM. Training candidates come only from the
non-held-out people; hard negatives have no pixel overlap with any annotated
hand. The ranker uses the existing rich crop descriptor and image-relative box
geometry.

```powershell
python quality_ranking_experiment.py `
  --model track_a_hog_linearsvc_v2_rich_d121cd465f7c_validation.joblib `
  --validation-csv quality_ranker_validation.csv `
  --output-dir quality_ranking_experiment_results
```

The validation CSV must contain exactly 500 distinct IDs from the configured
person split. The output directory must not already exist. The script writes
per-image predictions as it runs, plus a final summary and the first 30
side-by-side overlays (green is the annotated hand, red is the selected box).
Candidate recall is the fraction of images with at least one candidate at the
stated IoU threshold; it bounds what any ranker of these candidates can do.
The low-IoU and no-hand-overlap rates are **not** face false-positive rates:
the dataset does not label faces or background regions.

The provided SVM artifact does not record its training person IDs. Its
validation-split provenance therefore cannot be independently established from
the artifact. For a verifiable person-disjoint comparison, supply
`--svm-train-users` with a CSV containing a `user_id` column documenting the
SVM's training people. The script checks this manifest against all held-out
people. It saves the new ranker only when this manifest is supplied, all 500
images were evaluated, and a new ranking beats SVM ranking by mean IoU.
Selecting a winner on those same 500 images is optimistic; confirm it on
additional held-out people before deployment.

## Person-disjoint classical baseline and proposal study

The following commands create new output directories and leave older models
unchanged. The validation ID file must contain the same 500 person-held-out
images. Training records, training-person IDs, all held-out-person IDs, seed,
configuration, and dataset hashes are saved with the new model.

```powershell
python track_a_person_baseline.py --output-dir person_disjoint_svm_baseline
python evaluate_person_baseline.py --model-dir person_disjoint_svm_baseline `
  --output-dir person_disjoint_svm_validation
python track_a_proposal_benchmark.py --output-dir classical_proposal_benchmark_recheck
python track_a_proposal_benchmark.py --output-dir classical_selective_search_recheck `
  --methods selective_search_fast
python train_track_a_hard_negative.py --baseline-dir person_disjoint_svm_baseline `
  --output-dir classical_hard_negative_classifier
python train_track_a_box_regressor.py --baseline-dir person_disjoint_svm_baseline `
  --output-dir classical_box_regressor
python evaluate_classical_candidates.py --baseline-dir person_disjoint_svm_baseline `
  --classifier-dir classical_hard_negative_classifier `
  --regressor-dir classical_box_regressor --output-dir classical_classifier_validation_recheck
```

The hard-negative classifier uses only the baseline training images and excludes
windows overlapping any annotated hand. It combines HOG, LBP, colour, edge,
and contour-shape features; it is an unvalidated experiment until evaluated on
the held-out images. Face annotations are unavailable, so mined background
cannot be reliably subdivided into faces and other regions. Selective search
requires the contrib OpenCV package listed in `requirements_track_a.txt`; avoid
installing both `opencv-python` and `opencv-contrib-python` in one environment.
The comparison tests the classifier on the top 100 SVM windows and reports
recall for that reduced pool. Coarse-to-fine refinement uses the top SVM window
as its seed. Regression is fitted only on annotated training proposals; its
reported candidate recall describes the **pre-regression** pool.

## Candidate IoU regression and pairwise ranking

Train candidate-level regressors and a within-image pairwise ranker from the
documented non-held-out training people:

```powershell
$env:PYTHONPATH = "C:\path\to\opencv-contrib-python"
python track_a_iou_ranker.py train `
  --baseline-dir person_disjoint_svm_baseline `
  --output track_a_iou_rankers.joblib `
  --train-images 100
python track_a_iou_ranker.py evaluate `
  --baseline-dir person_disjoint_svm_baseline `
  --rankers track_a_iou_rankers.joblib `
  --output-dir track_a_iou_ranker_validation
```

Training samples are selected per image from high-IoU, medium-IoU,
high-confidence hand-free negatives, and additional candidates. The saved
`*_dataset.npz` retains per-candidate feature vectors, IoUs, boxes, source
flags, image IDs, and person IDs. Validation prediction uses image features and
proposal sources only; annotation boxes are used after ranking solely to score
the evaluation. The evaluator compares SVM order, five IoU regressors,
pairwise ranking, their SVM-score combinations, and box voting/weighted box
fusion. It reports top-1 IoU, per-method top-5 oracle IoU, full-pool candidate
recall, ranking regret, person-macro IoU, and end-to-end per-image inference
time. Resume a checkpointed 500-image evaluation with `--resume`.

This is still an experimental ranker; use the fixed validation summary to
decide whether it improves the detector. Face-specific false-positive
frequencies cannot be computed without face annotations.

For the fixed seed-42 split, the original stride-80 candidate generator's mean
best IoU was 0.6106, recall at 0.50 was 83.0%, and recall at 0.75 was 11.8%.
The stride-40 generator reached 0.7144, 96.6%, and 41.2%, respectively. These
are **oracle candidate** statistics, not detection performance. Choosing a
proposal method using the 500-image set also makes it a development set; an
additional person-disjoint test set is needed for an unbiased final claim.

## Runtime profile

Profile the fixed person-independent baseline on a held-out subset:

```powershell
python track_a_profile.py `
  --model-dir person_disjoint_svm_baseline `
  --limit 20 `
  --output track_a_runtime_profile.json
```

The output reports load, candidate generation/feature/classifier time,
candidate count, peak RSS, traced Python memory, median latency, and p95
latency.

## Portable notebook and chunked inference

Open `track_a_kaggle_inference.ipynb` in VS Code/Jupyter or Kaggle. The
notebook contains its own inference code and does not train a model. On Kaggle,
attach the competition data and a Kaggle Dataset containing the three
compatible model files: `svm.joblib`, `classifier.joblib`, and
`regressor.joblib`. You do not need to upload any project Python files.
The notebook finds uniquely named model and sample-submission files under
`/kaggle/input`; when paths are ambiguous, set `MODEL_PATH`, `CLASSIFIER_PATH`,
`REGRESSOR_PATH`, `TEST_DIR`, and `SAMPLE_SUBMISSION` explicitly in the
configuration cell. For local use, set these paths explicitly. Do not upload
credentials or private data. Only load trusted joblib models.

In a fresh Kaggle session, select **Run All**. The notebook processes every
chunk and automatically validates and writes `submission.csv` after all
images finish. It checks for scikit-learn 1.7.2 and installs that version
before importing it if necessary. Installation requires Kaggle internet
access unless the version is already present. If an incompatible version has
already been imported, start a fresh session before running the notebook.
The installed version is printed; incompatible model-version warnings are
treated as errors. The new default output folder is
`/kaggle/working/track_a_chunks_sklearn172_auto`, separate from earlier runs.
Keep the same models, image filenames, notebook code, dependency versions,
chunk size and settings when resuming.

The notebook uses the documented person-disjoint HOG SVM, the hard-negative
classifier, and the box regressor with the evaluated top 100 candidates.
Their previous comparison measured 0.1179 mean IoU on 500 held-out images,
versus 0.0825 for the SVM alone. This is not a Kaggle score; the new notebook
path and its runtime have **not** been measured. The aspirational 0.70 target
is not established. The classifier and regressor add work per image and may
make inference slower than SVM alone. Use the same held-out people to compare
any setting changes, and attach all three matching model artifacts. The
notebook checks their baseline hash and training-person provenance.

Alternatively, the separate command-line utility can run the same detector.
Its chunks are not compatible with the notebook. A PowerShell command for one
chunk is:

```powershell
$data = "$env:USERPROFILE\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data"
python track_a_chunk_inference.py infer `
  --model person_disjoint_svm_baseline\svm.joblib `
  --classifier classical_hard_negative_classifier\classifier.joblib `
  --regressor classical_box_regressor\regressor.joblib `
  --test-dir "$data\test" `
  --output track_a_chunks\chunk_0000.csv `
  --chunk-index 0 `
  --chunk-size 1000 `
  --checkpoint-every 100 `
  --workers 2 `
  --resume
```

Repeat with chunk indices 1 through 8 and filenames `chunk_0001.csv` through
`chunk_0008.csv`, then merge:

```powershell
python track_a_chunk_inference.py merge `
  --chunks track_a_chunks\chunk_0000.csv track_a_chunks\chunk_0001.csv track_a_chunks\chunk_0002.csv track_a_chunks\chunk_0003.csv track_a_chunks\chunk_0004.csv track_a_chunks\chunk_0005.csv track_a_chunks\chunk_0006.csv track_a_chunks\chunk_0007.csv track_a_chunks\chunk_0008.csv `
  --test-dir "$data\test" `
  --sample-submission "$data\sample_submission.csv" `
  --output track_a_chunks\submission.csv
```

The notebook and the separate command-line utility use different checkpoint
formats; do not mix their chunks. Each writes atomic JSON checkpoints every
100 completed images and a metadata sidecar. Restore the checkpoint for an
interrupted chunk, and both `.csv` and
`.csv.meta.json` for each completed chunk. Download them or save them as a
Kaggle dataset before the session ends; `/kaggle/working` is not durable across
session resets. Restore the files to `OUTPUT_DIR` in the next session. Source
and all three model byte hashes and test filenames must match; image contents
are not hashed. Checkpoints or chunks from the earlier SVM-only notebook are
incompatible with this pipeline and cannot be mixed. Older `.partial.csv`
checkpoints cannot be resumed by this utility.
For an explicit reset, move that chunk's CSV, metadata, and checkpoint aside
after preserving them; rerun the chunk from the beginning.

The merge rejects duplicate, missing, extra, invalid or changed chunk data.
Unreadable images stop processing rather than creating a partial submission.
The classifier features are reused for the selected box's regression. The
notebook uses bounded worker threads and limits native-library threads; the
separate command-line utility uses worker processes. Models are loaded once
per notebook session. HOG and rich feature extraction remain expensive.
Parallel workers may increase memory use or be slower, so compare
`WORKERS = 1` and `2` on your own hardware.
Chunking allows recovery; it does not guarantee completion before a Kaggle
timeout.

Run the focused tests manually when ready:

```powershell
python -m unittest test_track_a_chunk_inference test_track_a_notebook
```

To repeat the prior person-disjoint 500-image comparison manually, use a
new output directory (this is computationally expensive):

```powershell
python evaluate_classical_candidates.py `
  --baseline-dir person_disjoint_svm_baseline `
  --classifier-dir classical_hard_negative_classifier `
  --regressor-dir classical_box_regressor `
  --output-dir classical_classifier_validation_recheck
```

The original measured summary is preserved in
`archive\experiment_outputs\classical_classifier_validation\summary.json`.
The comparison evaluates several methods; the notebook uses the
`hard_negative_regressed` method. Check prediction equivalence and benchmark
the notebook path separately before submitting.
