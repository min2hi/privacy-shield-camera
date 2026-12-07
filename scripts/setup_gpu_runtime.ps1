param(
    [string]$Python = ".venv/Scripts/python.exe"
)
$ErrorActionPreference = "Stop"
$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtime = Join-Path $project "artifacts/gpu-runtime"
$requirements = Join-Path $project "requirements-gpu-runtime-win-x64-py312.txt"
Push-Location $project
try {
    $interpreter = (Resolve-Path -LiteralPath $Python).Path
    & $interpreter -c "import sys; assert sys.version_info[:2] == (3, 12), 'Python 3.12 required'"
    if ($LASTEXITCODE -ne 0) { throw "Incompatible Python environment" }
    if (-not (Test-Path -LiteralPath $runtime)) {
        uv pip install --python $interpreter --target $runtime --no-deps --require-hashes --only-binary :all: --cache-dir (Join-Path $project "artifacts/gpu-runtime-cache") -r $requirements
        if ($LASTEXITCODE -ne 0) { throw "GPU runtime setup failed" }
    }
    $previous = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = $runtime
        & $interpreter scripts/check_gpu_runtime.py
        if ($LASTEXITCODE -ne 0) { throw "GPU runtime could not run the model" }
    }
    finally {
        $env:PYTHONPATH = $previous
    }
}
finally {
    Pop-Location
}
