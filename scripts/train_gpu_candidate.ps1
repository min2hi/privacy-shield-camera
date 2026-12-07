param(
    [Parameter(Mandatory=$true)][string]$Dataset,
    [Parameter(Mandatory=$true)][string]$Output,
    [int]$Epochs = 40,
    [int]$Batch = 4,
    [int]$ImageSize = 416
)
$ErrorActionPreference = "Stop"
$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtime = Join-Path $project "artifacts/gpu-training-runtime"
$interpreter = Join-Path $project ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath (Join-Path $runtime "torch"))) {
    throw "Run scripts/setup_gpu_training.ps1 first."
}
Push-Location $project
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $runtime
    & $interpreter scripts/train_privacy_detector.py $Dataset --train --output $Output --device 0 --epochs $Epochs --batch $Batch --image-size $ImageSize
    if ($LASTEXITCODE -ne 0) { throw "Candidate training failed" }
}
finally {
    $env:PYTHONPATH = $previous
    Pop-Location
}
