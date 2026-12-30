# Launcher script for Smart Face Recognition Attendance System
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
    & ".venv\Scripts\python.exe" -m pip install -r requirements.txt
}

Write-Host "Starting Smart Face Recognition Attendance System on http://127.0.0.1:5050 ..."
& ".venv\Scripts\python.exe" app.py
