@echo off
setlocal
set "PSC_PROJECT=%~dp0"
set "PSC_PYTHON=%PSC_PROJECT%.venv\Scripts\python.exe"
set "PSC_GPU_RUNTIME=%PSC_PROJECT%artifacts\gpu-runtime"
if not exist "%PSC_PYTHON%" (
    echo The project environment is missing. See README.md to set up .venv.
    exit /b 1
)
if not exist "%PSC_GPU_RUNTIME%\onnxruntime" (
    echo The GPU runtime is missing. Run scripts\setup_gpu_runtime.ps1 first.
    exit /b 1
)
set "PYTHONPATH=%PSC_GPU_RUNTIME%"
set "PATH=%PSC_GPU_RUNTIME%\nvidia\cudnn\bin;%PSC_GPU_RUNTIME%\nvidia\cu13\bin\x86_64;%PATH%"
"%PSC_PYTHON%" "%PSC_PROJECT%privacy-shield-app\main.py" --device cuda %*
exit /b %ERRORLEVEL%
