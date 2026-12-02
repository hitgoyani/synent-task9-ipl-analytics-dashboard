@echo off
setlocal
cd /d "%~dp0"
set "PY_EXE="
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if not defined PY_EXE if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PY_EXE=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined PY_EXE if exist "..\.venv\Scripts\python.exe" set "PY_EXE=..\.venv\Scripts\python.exe"
if defined PY_EXE (
    "%PY_EXE%" -m streamlit run app.py %*
) else (
    python -m streamlit run app.py %*
)
exit /b %errorlevel%
