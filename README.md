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

```powershell
python track_a_detector.py
```

The script trains using `photos\train` and `train.csv`, then predicts the 9,000 images in `test`. The Kaggle submission is:

```text
track_a_predictions.csv
```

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
