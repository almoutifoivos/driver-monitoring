# Reproduce the WF-ML experiment from the repository root (deep-learning-model).
# Run with: powershell -ExecutionPolicy Bypass -File experiments\whole_frame_multilabel\run_pipeline.ps1

$ErrorActionPreference = "Stop"
$python = "..\venv-dl\Scripts\python.exe"

Write-Host "1/10 Folds"
& $python src\wfml_folds.py

Write-Host "2/10 Extraction"
& $python src\wfml_prepare.py

Write-Host "3/10 V2-style eye labels"
& $python src\wfml_eye_labels.py

Write-Host "4/10 Manifest validation"
& $python src\wfml_validate.py

Write-Host "5/10 Frozen features"
& $python src\wfml_features.py --batch-size 64

Write-Host "6/10 WF-ML arms"
& $python src\wfml_train.py

Write-Host "7/10 Retrained V2 baseline"
& $python src\wfml_baseline.py

Write-Host "8/10 Frozen current-checkpoint reference"
& $python src\wfml_reference.py

Write-Host "9/10 Evaluation"
& $python src\wfml_evaluate.py

Write-Host "10/10 Latency, final fit and report"
& $python src\wfml_latency.py
& $python src\wfml_finalize.py
& $python src\wfml_report.py
