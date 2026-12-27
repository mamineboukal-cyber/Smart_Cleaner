@echo off
rem Starts Smart Cleaner: the FastAPI backend (port 8000) and the Vite frontend (port 5173).
rem On the first run it also creates backend\.venv and installs the frontend packages.
setlocal
cd /d "%~dp0"

rem --- Backend setup (first run only) ---
if not exist "backend\.venv\Scripts\python.exe" (
    echo Creating the Python virtual environment...
    where py >nul 2>nul && (py -3.12 -m venv backend\.venv || py -m venv backend\.venv) || python -m venv backend\.venv
    if not exist "backend\.venv\Scripts\python.exe" (
        echo Could not create backend\.venv. Install Python 3.12 and try again.
        pause
        exit /b 1
    )
)
backend\.venv\Scripts\python -c "import imblearn" >nul 2>&1
if errorlevel 1 (
    backend\.venv\Scripts\python -m ensurepip --default-pip
    backend\.venv\Scripts\python -m pip install -r backend\requirements.txt
    if errorlevel 1 (
        echo Installing the backend requirements failed.
        pause
        exit /b 1
    )
)

rem --- Frontend setup (first run only) ---
if not exist "frontend\node_modules" (
    where npm >nul 2>nul || (
        echo npm was not found. Install Node 24 and try again.
        pause
        exit /b 1
    )
    echo Installing the frontend packages...
    pushd frontend
    call npm install
    if errorlevel 1 (
        popd
        echo npm install failed.
        pause
        exit /b 1
    )
    popd
)

rem --- Start both servers, each in its own window ---
rem No --reload: it misses edits inside OneDrive folders, so restart the backend by hand.
start "Smart Cleaner - backend" /d "%~dp0backend" cmd /k ".venv\Scripts\python -m uvicorn app.main:app --port 8000"
start "Smart Cleaner - frontend" /d "%~dp0frontend" cmd /k "npm run dev"

rem Wait for the backend to answer (pandas and scikit-learn take a while to load), max ~90 s.
echo Waiting for the backend to start...
set /a tries=0
:wait_backend
curl -s -o nul http://localhost:8000/docs && goto open_app
set /a tries+=1
if %tries% geq 45 (
    echo The backend did not answer in time. Check the "Smart Cleaner - backend" window.
    goto open_app
)
ping -n 3 127.0.0.1 >nul
goto wait_backend

:open_app
start "" http://localhost:5173

echo Smart Cleaner is running. Close the two server windows to stop it.
endlocal
