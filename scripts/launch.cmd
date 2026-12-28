@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONEXE="
if defined RSW_PYTHON (
  if not exist "%RSW_PYTHON%" (
    echo Invalid RSW_PYTHON. Set it to the full path of python.exe. 1>&2
    exit /b 2
  )
  set "PYTHONEXE=%RSW_PYTHON%"
  goto ready
)
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "PYTHONEXE=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined PYTHONEXE if exist ".venv\Scripts\python.exe" set "PYTHONEXE=%CD%\.venv\Scripts\python.exe"
if not defined PYTHONEXE if exist ".env\python.exe" set "PYTHONEXE=%CD%\.env\python.exe"
if not defined PYTHONEXE if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PYTHONEXE=%CONDA_PREFIX%\python.exe"
if not defined PYTHONEXE for %%D in ("%~d0\anaconda" "%~d0\anaconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\.conda") do (
  if not defined PYTHONEXE if exist "%%~D\envs\pytorch\python.exe" set "PYTHONEXE=%%~D\envs\pytorch\python.exe"
)
if not defined PYTHONEXE for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /i /v WindowsApps') do if not defined PYTHONEXE set "PYTHONEXE=%%P"
if not defined PYTHONEXE (
  echo Activate a Python 3.11 environment or set RSW_PYTHON. See README.md. 1>&2
  exit /b 2
)
:ready
for %%I in ("%PYTHONEXE%") do set "PYDIR=%%~dpI"
set "PATH=%PYDIR%;%PYDIR%Library\bin;%PYDIR%Scripts;%PATH%"
if not exist "work\ui_temp" mkdir "work\ui_temp"
set "TEMP=%CD%\work\ui_temp"
set "TMP=%TEMP%"
set "MPLCONFIGDIR=%TEMP%\mpl"
"%PYTHONEXE%" -B -u -m %*
exit /b %errorlevel%
