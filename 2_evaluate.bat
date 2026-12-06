@echo off
REM ==========================================================================
REM STEP 2 of 4  -  EVALUATE every finished checkpoint
REM
REM For each model/seed that has both runs\<tag>.json and checkpoints\<tag>\best.pth
REM this reloads best.pth cold and recomputes the whole metric bundle on the test
REM split, writing:
REM
REM   outputs\clean_split_v2\eval_<tag>.json        accuracy, macro/weighted
REM                                                 precision-recall-F1, per-class
REM                                                 table, bootstrap 95% CIs, ROC-AUC
REM   outputs\clean_split_v2\confusion_matrix_<tag>.png
REM
REM Idempotent: a tag whose eval_<tag>.json exists is skipped, so an interrupted
REM pass is finished by clicking again. Steps can be run in any order as long as
REM the run it needs exists.
REM
REM   2_evaluate.bat          one pass over whatever has finished (default)
REM   2_evaluate.bat watch    keep polling every 5 min until all 27 are done
REM
REM dataloader.num_workers=0 is deliberate: one pass over 421 test images is
REM quicker single-threaded than starting 8 workers (measured 97 s of torch
REM re-import before the first batch came back).
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d %~dp0

set OUT=outputs\clean_split_v2
set MODELS=hybridseednet_v2 hybridseednet_v1 mobilenet_v2 mobilenet_v3_small resnet50 resnext50 efficientnet_b0 swin_t maxvit_t
set SEEDS=42 1337 2024
set EXPECTED=27
set WATCH=0
if /I "%~1"=="watch" set WATCH=1

if not exist %OUT% mkdir %OUT%

echo ============================================================
echo  STEP 2/4  evaluation ^(watch=%WATCH%^)
echo ==================================================

:loop
set DONE=0
set PENDING=0
set FAILED=0

for %%m in (%MODELS%) do (
  for %%s in (%SEEDS%) do (
    set "TAG=%%m_seed%%s"
    REM Flat state tests, not nested if/else: cmd binds an else to the nearest
    REM if, so `if runs if best (eval) else (pending)` never reaches the else
    REM when the runs file is absent - the pending count silently stayed 0.
    REM Order matters too: ready is decided first, done is written last so an
    REM already-evaluated tag keeps "done" instead of being re-evaluated on
    REM every pass.
    set "STATE=pending"
    if exist "%OUT%\runs\!TAG!.json" if exist "%OUT%\checkpoints\!TAG!\best.pth" set "STATE=ready"
    if exist "%OUT%\eval_!TAG!.json" set "STATE=done"
    if "!STATE!"=="done" set /a DONE+=1
    if "!STATE!"=="pending" set /a PENDING+=1
    if "!STATE!"=="ready" (
      echo   evaluating !TAG!
      echo [!date! !time!] evaluating !TAG! >> %OUT%\eval_all.out.log
      ".venv\Scripts\python.exe" -m hybridseednet.training.evaluate ^
        --config configs/default.yaml ^
        --checkpoint "%OUT%\checkpoints\!TAG!\best.pth" ^
        --set dataloader.num_workers=0 ^
        --set logging.output_dir=./%OUT% ^
        >> %OUT%\eval_all.out.log 2>> %OUT%\eval_all.err.log
      if !errorlevel! EQU 0 (
        set /a DONE+=1
      ) else (
        echo   FAILED !TAG! - see %OUT%\eval_all.err.log
        echo [!date! !time!] !TAG! EVALUATION FAILED - see eval_all.err.log >> %OUT%\eval_all.out.log
        set /a FAILED+=1
      )
    )
  )
)

echo [%date% %time%] evaluated !DONE! of %EXPECTED% ^(^!PENDING! not finished yet, !FAILED! failed^) >> %OUT%\eval_all.out.log
echo.
echo   evaluated !DONE! of %EXPECTED%   ^(not trained yet: !PENDING!, failed: !FAILED!^)
if !DONE! GEQ %EXPECTED% goto :complete

if "%WATCH%"=="1" (
  echo   sleeping 5 minutes, then checking again...
  ping -n 301 127.0.0.1 >nul
  goto :loop
)
if !FAILED! GTR 0 (
  echo.
  echo  !FAILED! evaluation^(s^) failed - click 2_evaluate.bat again to retry them.
  echo.
  pause
  endlocal
  exit /b 1
)
echo.
if !DONE! EQU 0 (
  echo  Nothing evaluated yet: train a model first with 1_train.bat.
) else (
  echo  Next: click 3_verify.bat to confirm the numbers match the runs.
)
echo.
pause
endlocal
exit /b 0

:complete
echo.
echo ============================================================
echo  EVALUATION COMPLETE - all %EXPECTED% eval JSONs present
echo  Next: click 3_verify.bat
echo ============================================================
echo [%date% %time%] EVALUATION COMPLETE - all %EXPECTED% eval JSONs present >> %OUT%\eval_all.out.log
echo.
pause
endlocal
exit /b 0
