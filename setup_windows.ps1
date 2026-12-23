param(
    [switch]$WithDeepLearning
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$Python = Get-Command py -ErrorAction SilentlyContinue
if ($Python) {
    & py -3 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Install Python 3 and retry.' }
    $VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
} else {
    $Python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $Python) { throw 'Python 3 was not found. Install Python and enable Add Python to PATH.' }
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Install Python 3 and retry.' }
    $VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not update pip.' }
& $VenvPython -m pip install -r requirements-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install Windows dependencies.' }

$HasNvidia = [bool](Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' })
if ($WithDeepLearning) {
    if ($HasNvidia) {
        # The default PyPI wheel for Windows is CPU-only, and pip keeps an
        # already installed one, so remove any non-CUDA build first.
        & $VenvPython -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('torch') and __import__('torch').cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) {
            & $VenvPython -m pip uninstall -y torch
            & $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu126
        }
    } else {
        Write-Warning 'No NVIDIA GPU found. Installing the CPU build of PyTorch.'
        & $VenvPython -m pip install torch
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not install PyTorch.' }
}

& $VenvPython -B -c "import cv2, mss, numpy; print('Windows dependencies OK')"
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
if ($WithDeepLearning) {
    & $VenvPython -B -c "import torch; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch check failed.' }
    if ($HasNvidia) {
        & $VenvPython -B -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch cannot see the NVIDIA GPU. Update the NVIDIA driver and run this again.' }
    }
}

Write-Host ''
Write-Host 'Setup complete. Start the game, leave it visible, then check the speed with:'
Write-Host '.\.venv\Scripts\python.exe -B .\check_setup.py'
Write-Host 'Then train with:'
if ($WithDeepLearning) {
    Write-Host '.\.venv\Scripts\python.exe -B -u .\train_agent.py --full-run --deep-learning'
} else {
    Write-Host '.\.venv\Scripts\python.exe -B -u .\train_agent.py --full-run'
    Write-Host 'Run setup_windows.ps1 -WithDeepLearning to install PyTorch for DQN mode.'
}

