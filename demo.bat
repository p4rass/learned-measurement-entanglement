@echo off
REM One-click demo: (1) small end-to-end training run, (2) main result from the saved full runs.
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
echo.
echo === STEP 1: build data, then a small training run through the noisy simulator (2-3 min) ===
echo     (tiny data, 2 epochs: it only shows the pipeline works, accuracy here is low on purpose)
del /q results\learn_main_w0_quick.json 2>nul
%PY% run.py smoke
echo.
echo === STEP 2: main result from the 10+10 full runs done on Kaggle (k=4, 40,000 copies, 2026 chips) ===
%PY% results\main_k4\summarise.py
echo.
pause
