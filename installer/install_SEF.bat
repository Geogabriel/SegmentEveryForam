@echo off
rem SegmentEveryForam one-click installer for Windows.
rem Double-click this file. It installs SegmentEveryForam for this Windows user,
rem in %LOCALAPPDATA%\SegmentEveryForam, without administrator rights, and puts a
rem SegmentEveryForam shortcut on the desktop. Run it again to update.
rem It downloads about 1-2 GB (Python, PyTorch, the app and its models) and
rem takes 10-20 minutes the first time.
setlocal
set "SEF_HOME=%LOCALAPPDATA%\SegmentEveryForam"
set "MAMBA_ROOT_PREFIX=%SEF_HOME%\mamba"
set "MAMBA=%SEF_HOME%\micromamba.exe"
set "ENV=%SEF_HOME%\env"
set "REPO=%SEF_HOME%\SegmentEveryForam"
set "REPO_URL=https://github.com/Geogabriel/SegmentEveryForam.git"
if not defined SEF_BRANCH set "SEF_BRANCH=main"

echo.
echo   SegmentEveryForam installer
echo   Installing into %SEF_HOME%
echo   This takes 10-20 minutes the first time. Keep this window open.
echo.
if not exist "%SEF_HOME%" mkdir "%SEF_HOME%"

if not exist "%MAMBA%" (
  echo === Downloading micromamba, a small installer for Python
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64' -OutFile '%MAMBA%'"
  if errorlevel 1 goto failed
)

if not exist "%ENV%\python.exe" (
  echo === Making a private Python environment
  "%MAMBA%" create -y -p "%ENV%" -c conda-forge python=3.10 git pip
  if errorlevel 1 goto failed
)

if exist "%REPO%\.git" (
  echo === Updating SegmentEveryForam
  rem Fetch the chosen branch and move the installed copy to it, whatever it followed before.
  "%MAMBA%" run -p "%ENV%" git -C "%REPO%" fetch --depth 1 origin "%SEF_BRANCH%"
  if errorlevel 1 goto failed
  "%MAMBA%" run -p "%ENV%" git -C "%REPO%" reset --hard FETCH_HEAD
) else (
  echo === Downloading SegmentEveryForam
  "%MAMBA%" run -p "%ENV%" git clone --depth 1 --branch "%SEF_BRANCH%" "%REPO_URL%" "%REPO%"
)
if errorlevel 1 goto failed

"%MAMBA%" run -p "%ENV%" python "%REPO%\tools\install_app.py"
if errorlevel 1 goto failed

echo.
echo   Done. Double-click SegmentEveryForam on your desktop to start it.
echo.
pause
exit /b 0

:failed
echo.
echo   The installation stopped with an error (see the messages above).
echo   Check your internet connection and run this installer again; it continues where it stopped.
echo   If it keeps failing, please open an issue at https://github.com/Geogabriel/SegmentEveryForam/issues
echo.
pause
exit /b 1
