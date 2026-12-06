@echo off
REM ==========================================================================
REM STEP 1 of 4  -  TRAIN the full certified grid
REM
REM   9 models x 3 pre-registered seeds (42, 1337, 2024) = 27 runs, ~13-17 min
REM   each. Outputs land in outputs\clean_split_v2\.
REM
REM It is safe to click repeatedly and safe to close:
REM   * a model/seed that already has runs\<tag>.json is SKIPPED;
REM   * one interrupted part-way RESUMES from checkpoints\<tag>\epoch\ (the
REM     newest 3 epochs are kept), so a crash or a closed window costs at most
REM     one epoch, not the model;
REM   * a crash inside python is retried (up to 100 times, 30 s apart).
REM Add --rerun in the command below only to throw checkpoints away and start
REM from scratch.
REM
REM Protocol pinned in this command (see also PARTIAL_RUN.md):
REM   training.precision=bf16, training.matmul_precision=high, batch 32,
REM   dataloader.num_workers=8 + persistent_workers=true from configs\default.yaml,
REM   outputs and checkpoints under outputs\clean_split_v2.
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d %~dp0

set OUT=outputs\clean_split_v2
set MODELS=hybridseednet_v2 hybridseednet_v1 mobilenet_v2 mobilenet_v3_small resnet50 resnext50 efficientnet_b0 swin_t maxvit_t
set EXPECTED=27
set ATTEMPTS=0
set MAX_ATTEMPTS=100

if not exist %OUT% mkdir %OUT%
if not exist %OUT%\runs mkdir %OUT%\runs
if not exist %OUT%\suite_all.out.log echo. > %OUT%\suite_all.out.log

echo ============================================================
echo  STEP 1/4  training: 9 models x 3 seeds = 27 runs
echo ============================================================
echo.

REM One trainer at a time: a second one would resume the same checkpoints and
REM corrupt them. Checked by command line, because tasklist only reports names.
powershell -NoProfile -Command "$p=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object CommandLine -match 'hybridseednet.training.train'); if($p.Count -gt 0){Write-Host ('A trainer is already running (pid ' + ($p.ProcessId -join ',') + ').'); exit 1}"
if errorlevel 1 (
    echo  Nothing started - training is already in progress elsewhere.
    echo  Click 4_status.bat to see where it has got to.
    echo.
    pause
    exit /b 1
)

set COUNT=0
for %%f in (%OUT%\runs\*.json) do set /a COUNT+=1
if !COUNT! GEQ %EXPECTED% (
    echo  Training is already complete: !COUNT! of %EXPECTED% runs written.
    echo  Click 2_evaluate.bat next.
    echo.
    pause
    exit /b 0
)
echo  Starting at !COUNT! of %EXPECTED% runs. This window will stay open.
echo  Live progress (one line per epoch): outputs\clean_split_v2\suite_all.out.log
echo  Close it whenever you like - the next click resumes where it stopped.
echo.

REM Follow the log in its own window so this one can manage retries; it is
REM read-only and can simply be closed when the run is over.
start "training progress - close me when done" powershell -NoProfile -Command "Get-Content -LiteralPath '%OUT%\suite_all.out.log' -Wait -Tail 25"

:retry
set /a ATTEMPTS+=1
echo [%date% %time%] --- attempt !ATTEMPTS! of %MAX_ATTEMPTS% >> %OUT%\suite_all.out.log

REM python.exe, not pythonw.exe: pythonw detaches with no stderr and no way to
REM catch a traceback, which is how an earlier attempt failed silently.
".venv\Scripts\python.exe" -m hybridseednet.training.train ^
  --config configs/default.yaml ^
  --suite ^
  --models %MODELS% ^
  --set training.precision=bf16 ^
  --set training.matmul_precision=high ^
  --set logging.output_dir=./outputs/clean_split_v2 ^
  --set checkpoint.dir=./outputs/clean_split_v2/checkpoints ^
  >> %OUT%\suite_all.out.log 2>> %OUT%\suite_all.err.log

echo [%date% %time%] --- attempt !ATTEMPTS! exited with code !errorlevel! >> %OUT%\suite_all.out.log

set COUNT=0
for %%f in (%OUT%\runs\*.json) do set /a COUNT+=1
echo [%date% %time%] result JSONs: !COUNT! of %EXPECTED% >> %OUT%\suite_all.out.log
echo   attempt !ATTEMPTS!: !COUNT! of %EXPECTED% runs finished
if !COUNT! GEQ %EXPECTED% goto :complete
if !ATTEMPTS! GEQ %MAX_ATTEMPTS% goto :giveup

echo   not finished yet - resuming in 30 s (progress is kept)
ping -n 31 127.0.0.1 >nul
goto :retry

:complete
echo.
echo ============================================================
echo  TRAINING COMPLETE - all %EXPECTED% runs written to %OUT%\runs
echo  Next: click 2_evaluate.bat
echo ============================================================
echo [%date% %time%] SUITE FINISHED - all %EXPECTED% result JSONs present >> %OUT%\suite_all.out.log
echo.
pause
endlocal
exit /b 0

:giveup
echo.
echo  GAVE UP after %MAX_ATTEMPTS% attempts with !COUNT! of %EXPECTED% runs.
echo  Click 1_train.bat again to continue - nothing is lost.
echo.
pause
endlocal
exit /b 1
