@echo off
REM ==========================================================================
REM STEP 3 of 4  -  VERIFY the recomputed metrics match the training runs
REM
REM Every run records its test metrics in runs\<tag>.json (computed inside the
REM training process); step 2 recomputes them from the saved best.pth. This
REM compares the two: accuracy, macro-F1, the full confusion matrix and the
REM per-class table must be identical, or the checkpoint on disk is not the
REM model the paper reports.
REM
REM Needs at least one eval_*.json (step 2). Exit code 1 = mismatch found.
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d %~dp0

set OUT=outputs\clean_split_v2

echo ============================================================
echo  STEP 3/4  verify eval_*.json against runs\*.json
echo ============================================================
echo.

set N=0
if exist "%OUT%\eval_*.json" for %%f in (%OUT%\eval_*.json) do set /a N+=1
if !N! EQU 0 (
    echo  No eval_*.json files yet - click 2_evaluate.bat first.
    echo.
    pause
    exit /b 0
)

".venv\Scripts\python.exe" scripts\compare_eval.py
if errorlevel 1 (
    echo.
    echo  MISMATCH - a recomputed metric disagrees with its run JSON.
    echo  Treat those numbers as unusable until the cause is found.
    echo.
    pause
    endlocal
    exit /b 1
)

echo.
echo  All compared metrics agree.
echo.
pause
endlocal
exit /b 0
