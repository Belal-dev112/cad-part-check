# Windows PowerShell runner for Problem 1 and Problem 2 pipelines
# Usage: .\code\run_all.ps1
$ErrorActionPreference = "Stop"
$Py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

Write-Host "=== Problem 1: Generating synthetic data and stand-in masks ==="
& $Py code/generate_synthetic_data.py data
& $Py code/make_standin_masks.py data

Write-Host "=== Problem 1: Running part presence checks ==="
foreach ($img in "Real", "Test1", "Test2", "Test3") {
    & $Py code/detect.py --cad data/tc1/CAD.png --mask data/tc1/standin_mask.png `
        --json data/tc1/standin_parts.json --real "data/tc1/$img.png" --out "output/tc1_$img"
}
& $Py code/detect.py --cad data/tc2/CAD.png --mask data/tc2/standin_mask.png `
    --json data/tc2/standin_parts.json --real data/tc2/Real.png --out output/tc2_Real
& $Py code/evaluate.py output

Write-Host "=== Problem 2: Running calibrated location & dimension verification ==="
& $Py code/run_p2.py --demo

Write-Host "=== Composing OpenCV overview images directly to disk ==="
& $Py code/cv_display.py --compose-all output

Write-Host "=== Running automated test suite ==="
& $Py -m pytest -v
