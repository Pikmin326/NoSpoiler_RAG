@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] Preparing novel (structure + summaries, resumes if already done)...
echo       Paid steps run only with flags: "prepare --embed" (embeddings), "--extract" (character dictionary),
echo       "--summarize" (Claude summaries). Without them only the estimate is shown; existing results are still used.
".conda\python.exe" -m spoiler_rag.prepare
echo.
echo [2/2] Starting app... (close this window to stop)
".conda\python.exe" -m streamlit run app.py
pause
