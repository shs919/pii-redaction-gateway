@echo off
cd /d "%~dp0"
title PII project - running experiments (do not close)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo ============================================================
echo  PII project: installing and running everything.
echo  This can take 1-2 hours. Leave this window open.
echo  Full details are saved in run_log.txt
echo ============================================================
set "PY="
for %%v in (3.13 3.12 3.11) do (
  if not defined PY (
    py -%%v --version >nul 2>&1 && set "PY=py -%%v"
  )
)
if not defined PY (
  echo Python 3.11 or newer was not found. Installing Python 3.12 now...
  winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
  echo Python is installed. Close this window and double-click run_all.bat again.
  pause
  exit /b
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
set "VP=.venv\Scripts\python.exe"
echo Run started %DATE% %TIME% > run_log.txt

echo [1/7] Installing packages (a few minutes)...
echo. >> run_log.txt
echo ===== [1/7] Installing packages (a few minutes)... ===== >> run_log.txt
"%VP%" -m pip install -q --upgrade pip >> run_log.txt 2>&1 || goto fail
"%VP%" -m pip install -q -r requirements-run.txt >> run_log.txt 2>&1 || goto fail
"%VP%" -m spacy download en_core_web_lg -q >> run_log.txt 2>&1 || goto fail

echo [2/7] Running tests...
echo. >> run_log.txt
echo ===== [2/7] Running tests... ===== >> run_log.txt
"%VP%" -m pytest -q -p no:cacheprovider >> run_log.txt 2>&1 || goto fail

echo [3/7] Trial with 5 prompts...
echo. >> run_log.txt
echo ===== [3/7] Trial with 5 prompts... ===== >> run_log.txt
"%VP%" -m llm.llm_detector --provider anthropic --limit 5 >> run_log.txt 2>&1 || goto fail

echo [4/7] Experiment 1: LLM as a PII detector (longest step)...
echo. >> run_log.txt
echo ===== [4/7] Experiment 1: LLM as a PII detector (longest step)... ===== >> run_log.txt
"%VP%" -m llm.llm_detector --provider anthropic >> run_log.txt 2>&1 || goto fail

echo [5/7] Experiment 2: answer quality after redaction...
echo. >> run_log.txt
echo ===== [5/7] Experiment 2: answer quality after redaction... ===== >> run_log.txt
"%VP%" -m llm.utility_test --provider anthropic >> run_log.txt 2>&1 || goto fail

echo [6/7] Experiment 3: re-identification...
echo. >> run_log.txt
echo ===== [6/7] Experiment 3: re-identification... ===== >> run_log.txt
"%VP%" -m llm.reidentification_test --provider anthropic >> run_log.txt 2>&1 || goto fail

echo [7/7] Scoring and charts...
echo. >> run_log.txt
echo ===== [7/7] Scoring and charts... ===== >> run_log.txt
"%VP%" -m eval.score >> run_log.txt 2>&1 || goto fail
"%VP%" -m eval.make_charts >> run_log.txt 2>&1 || goto fail

echo ALL DONE >> run_log.txt
echo.
echo ============================================================
echo  ALL DONE. Go back to Claude and say "finished".
echo ============================================================
pause
exit /b

:fail
echo FAILED >> run_log.txt
echo.
echo ============================================================
echo  Something failed. Go back to Claude and say "failed" -
echo  Claude can read run_log.txt to see why.
echo ============================================================
pause
