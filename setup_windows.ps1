# Creates an isolated Python environment for this project and installs everything into it.
# Run from inside the project folder:
#   powershell -ExecutionPolicy Bypass -File setup_windows.ps1

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv ..."
    python -m venv .venv
}

$py = ".\.venv\Scripts\python.exe"

Write-Host "Installing packages into the virtual environment ..."
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt

Write-Host "Registering the Jupyter kernel 'Python (intent project)' ..."
& $py -m ipykernel install --user --name intent-project --display-name "Python (intent project)"

Write-Host "Checking for dependency conflicts ..."
& $py -m pip check

Write-Host ""
Write-Host "Done. Start the notebook with:"
Write-Host "  .\.venv\Scripts\python.exe -m jupyter notebook intent_recognition_clinc150.ipynb"
