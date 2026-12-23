# Hand Gesture Detection Project — Developer Handoff

## Project objective

This is a classical computer-vision project based on the HaGRID hand dataset.

- **Track A:** Detect the hand bounding box from a full image. Metric: mean box IoU.
- **Track B:** Classify a cropped hand into one of 15 gesture classes. Metric: Macro-F1.
- The two tracks are independent for normal evaluation.
- An optional end-to-end pipeline can connect Track A detection to Track B classification.

Deep learning, CNNs, YOLO, MediaPipe, pretrained models, transfer learning, and external vision APIs are prohibited by the project brief.

## Local project

Project directory:

```text
C:\Users\hp\Downloads\Hand_Gesture_Detection_Project
```

Important files:

- `track_a_detector.py` — Track A detector and validation script.
- `download_competitions.py` — Downloads both Kaggle competitions using KaggleHub.
- `authenticate.py` — Checks persistent Kaggle authentication.
- `kaggle_auth.py` — Loads the persistent Kaggle token before importing KaggleHub.
- `requirements_track_a.txt` — Python dependencies.

## Dataset

KaggleHub stores Track A at:

```text
C:\Users\hp\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data
```

Relevant files:

```text
train.csv                 82,500 labelled rows
photos\train              training images
test                      9,000 test images
sample_submission.csv     expected Kaggle format
```

`train.csv` columns:

```text
image_id, sign, x, y, w, h, user_id
```

The coordinates are normalized values between 0 and 1. The split must be person-independent: the same `user_id` must not occur in both training and validation.

## Track A implementation

`track_a_detector.py` currently uses:

- HOG features from scikit-image.
- LinearSVC from scikit-learn.
- Random negative windows.
- Image-pyramid sliding-window search.
- 64×64, 96×64, and 64×96 detection windows.
- HSV/YCrCb colour segmentation and contour proposals.
- Non-maximum suppression.
- Box tightening to remove the 10% positive-crop margin.
- Checkpoint files every 100 test images.

The model is classical and does not use prohibited pretrained or deep-learning components.

## Authentication

Create a Kaggle API token and save it once at:

```text
C:\Users\hp\.kaggle\access_token
```

Then test:

```powershell
python authenticate.py
```

## Internal validation

Validation trains on one group of users and evaluates on held-out users:

```powershell
python track_a_detector.py `
  --validation `
  --output validation_predictions.csv `
  --max-train-images 10000 `
  --max-validation-images 1000
```

The output reports mean IoU, IoU ≥ 0.50, and IoU ≥ 0.75. The previous baseline result was approximately:

```text
Mean IoU: 0.0883
IoU >= 0.50: 7.50%
IoU >= 0.75: 2.50%
```

This is too low for the desired target of mean IoU around 0.5. The detector needs further improvement before final submission.

## Kaggle prediction

The default command trains on `photos\train` and predicts on `test`:

```powershell
python track_a_detector.py
```

The Kaggle submission file is:

```text
track_a_predictions.csv
```

It must contain:

```text
id,x,y,w,h
```

The `.partial.csv` file is an intermediate checkpoint and should not be submitted.

## Recommended next work

1. Visualize predicted boxes against ground-truth boxes.
2. Add hard-negative mining to reduce face/background false positives.
3. Tune colour segmentation thresholds using validation data.
4. Add local box refinement around the best HOG/contour candidate.
5. Compare square and rectangular proposal performance separately.
6. Train with more than 10,000 images after the pipeline is stable.
7. Do not submit to Kaggle until the person-independent validation score improves substantially.

