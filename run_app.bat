@echo off
setlocal
title FoodLens
cd /d "%~dp0"
echo Starting FoodLens. The browser opens by itself when it is ready.
echo The first start can take a few minutes.
echo.

rem Find Python: the "py" launcher first, then "python".
set "PY="
py -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=py"
if not defined PY (
    python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Python 3.10 or newer was not found.
    echo Install it from https://www.python.org/downloads/ and tick
    echo "Add python.exe to PATH" during setup, then run this file again.
    echo.
    pause
    exit /b 1
)

rem Install the packages the first time only. Looking for them is much faster than importing them.
%PY% -c "import sys; from importlib.util import find_spec; sys.exit(not all(map(find_spec, sys.argv[1:])))" fastapi uvicorn multipart ultralytics torch torchvision PIL >nul 2>&1
if errorlevel 1 (
    echo Installing the packages FoodLens needs. This only happens once and can take a few minutes...
    echo.
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Installing the packages failed. See the messages above.
        pause
        exit /b 1
    )
)

%PY% app.py
if errorlevel 1 pause
endlocal
