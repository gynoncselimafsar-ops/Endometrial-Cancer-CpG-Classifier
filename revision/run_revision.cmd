@echo off
setlocal
cd /d "%~dp0"
echo.
echo Cancers 4804053 - TCGA expanded nested validation
echo This installs dependencies into a project-only Python environment.
echo It retrieves 4.87 GB of historical public GDC source files and may run for many hours.
echo No CPTAC data are accessed and no original model is changed.
echo.
set /p "CONFIRM=Type YES to start, or press Enter to cancel: "
if /I not "%CONFIRM%"=="YES" exit /b 0
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist ".venv\Scripts\python.exe" goto install
if exist "%PY%" (
  "%PY%" -m venv .venv
) else (
  py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
:install
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_PROGRESS_BAR=off"
set "PIP_DEFAULT_TIMEOUT=180"
set "PIP_RETRIES=8"
set "PYTHONUNBUFFERED=1"
echo Installing dependencies separately; successfully installed packages will be reused.
if exist dependency_install.log copy /y dependency_install.log dependency_install_previous.log >nul
>dependency_install.log echo Installation started %DATE% %TIME%
for /f "usebackq delims=" %%P in ("requirements.txt") do (
  call :install_one "%%P"
  if errorlevel 1 goto failed
)
echo Checking package consistency...
".venv\Scripts\python.exe" -m pip check >> dependency_install.log 2>&1
if errorlevel 1 (
  type dependency_install.log
  goto failed
)
echo Dependencies ready.
echo Retrieving and verifying TCGA beta measurements...
".venv\Scripts\python.exe" -u run_logged.py prepare_tcga.py
if errorlevel 1 goto failed
echo Running the three additional machine-learning algorithms...
".venv\Scripts\python.exe" -u run_logged.py benchmark.py
if errorlevel 1 goto failed
echo.
echo FINISHED. Results are in benchmark_results.
echo Send six_algorithm_summary.csv and six_algorithm_by_repeat.csv to ChatGPT.
pause
exit /b 0
:failed
echo.
echo Run stopped. Existing verified rows and completed folds are retained.
echo See prepare_tcga.log, benchmark.log or dependency_install.log for details. You may rerun to resume.
pause
exit /b 1

:install_one
echo.
echo Installing "%~1" ...
>>dependency_install.log echo [%DATE% %TIME%] Installing "%~1"
".venv\Scripts\python.exe" -m pip install "%~1" >> dependency_install.log 2>&1
set "PACKAGE_EXIT=%ERRORLEVEL%"
>>dependency_install.log echo Package exit code: %PACKAGE_EXIT%
if not "%PACKAGE_EXIT%"=="0" (
  echo FAILED: "%~1" ^(exit code %PACKAGE_EXIT% ^)
  type dependency_install.log
  exit /b 1
)
echo OK: "%~1"
exit /b 0
