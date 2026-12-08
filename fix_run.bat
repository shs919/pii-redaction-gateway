@echo off
cd /d "%~dp0"
title PII project - re-running the judge and the attacker (do not close)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VP=.venv\Scripts\python.exe"
echo ============================================================
echo  Fix run: re-judging answer quality and re-running the
echo  re-identification attack. About 30-40 minutes.
echo  Full details are saved in fix_log.txt
echo ============================================================
echo Fix run started %DATE% %TIME% > fix_log.txt
echo [1/3] Re-judging the 100 answer pairs...
"%VP%" -m llm.rejudge_utility --provider anthropic >> fix_log.txt 2>&1 || goto fail
echo [2/3] Re-running the re-identification attack...
"%VP%" -m llm.reidentification_test --provider anthropic >> fix_log.txt 2>&1 || goto fail
echo [3/3] Scoring and charts...
"%VP%" -m eval.score >> fix_log.txt 2>&1 || goto fail
"%VP%" -m eval.make_charts >> fix_log.txt 2>&1 || goto fail
echo ALL DONE >> fix_log.txt
echo.
echo ============================================================
echo  ALL DONE. Go back to Claude and say "finished".
echo ============================================================
pause
exit /b
:fail
echo FAILED >> fix_log.txt
echo.
echo  Something failed. Go back to Claude and say "failed".
pause
