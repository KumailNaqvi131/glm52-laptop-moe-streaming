@echo off
rem Download GLM-5.2 UD-IQ2_M (2-bit, ~239 GB) to D:\models\GLM-5.2-GGUF
rem Run from the Anaconda Prompt with glm-env active:  download_q4.bat
rem Xet is turned off (its token expired after ~1 h on 11 Dec 2026); plain HTTPS resumes cleanly.
rem Retries automatically after any error. Ctrl+C to stop.

set HF_HUB_DISABLE_XET=1

:retry
hf download unsloth/GLM-5.2-GGUF --include "UD-IQ2_M/*" --local-dir D:\models\GLM-5.2-GGUF
if errorlevel 1 (
    echo.
    echo Download stopped with an error. Retrying in 30 s...
    timeout /t 30 /nobreak >nul
    goto retry
)

echo.
echo Download complete. Files:
dir D:\models\GLM-5.2-GGUF\UD-IQ2_M\*.gguf
