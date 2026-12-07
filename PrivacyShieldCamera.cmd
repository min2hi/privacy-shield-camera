@echo off
setlocal
set "PSC_PROJECT=%~dp0"
set "PSC_PYTHON=%PSC_PROJECT%.venv\Scripts\python.exe"
if not exist "%PSC_PYTHON%" (
    echo The project environment is missing. See README.md to set up .venv.
    exit /b 1
)
"%PSC_PYTHON%" "%PSC_PROJECT%privacy-shield-app\main.py" %*
exit /b %ERRORLEVEL%
