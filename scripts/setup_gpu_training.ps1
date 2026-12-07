param(
    [string]$Python = ".venv/Scripts/python.exe",
    [string]$Pool = "datasets/public-card-v03-train"
)
$ErrorActionPreference = "Stop"
$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtime = Join-Path $project "artifacts/gpu-training-runtime"
$requirements = Join-Path $project "requirements-gpu-training-win-x64-py312.txt"
Push-Location $project
try {
    $interpreter = (Resolve-Path -LiteralPath $Python).Path
    & $interpreter -c "import sys; assert sys.version_info[:2] == (3, 12), 'Python 3.12 required'"
    if ($LASTEXITCODE -ne 0) { throw "Incompatible Python environment" }
    if (-not (Test-Path -LiteralPath $runtime)) {
        uv pip install --python $interpreter --target $runtime --no-deps --require-hashes --only-binary :all: --index-url https://download.pytorch.org/whl/cu130 --cache-dir (Join-Path $project "artifacts/gpu-training-cache") -r $requirements
        if ($LASTEXITCODE -ne 0) { throw "GPU training setup failed" }
    }
    $previous = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = $runtime
        & $interpreter scripts/check_training_runtime.py --pool $Pool
        if ($LASTEXITCODE -ne 0) { throw "CUDA training smoke test failed" }
    }
    finally {
        $env:PYTHONPATH = $previous
    }
}
finally {
    Pop-Location
}
