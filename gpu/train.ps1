param(
    [ValidateSet('foundation','chronos2','tirex2','all','tcn','node_tcn')][string]$Engine = 'foundation',
    [string]$Python = 'python',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu128',
    [switch]$SkipInstall,
    [switch]$CpuSmoke,
    [string]$ResumeCheckpoint = ''
)
$ErrorActionPreference = 'Stop'
$TrainingRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $TrainingRoot
if (-not (Test-Path -LiteralPath (Join-Path $TrainingRoot 'training_package.json'))) {
    throw 'Run this script from the exported GPU training package; local test labels must not be added.'
}
$TrainingPython = Join-Path $TrainingRoot '.gpu-venv\Scripts\python.exe'
if (-not $SkipInstall) {
    if (-not (Test-Path -LiteralPath $TrainingPython)) {
        & $Python -m venv (Join-Path $TrainingRoot '.gpu-venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create GPU virtual environment; Python 3.11/3.12 recommended.' }
    }
    if ($CpuSmoke) { $TorchIndex = 'https://download.pytorch.org/whl/cpu' }
    & $TrainingPython -m pip install 'torch==2.8.0' --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch install failed; check NVIDIA driver and selected wheel index.' }
    & $TrainingPython -m pip install -r (Join-Path $TrainingRoot 'gpu\requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed.' }
    & $TrainingPython -m pip install -e . --no-deps
    if ($LASTEXITCODE -ne 0) { throw 'Project installation failed.' }
} elseif (-not (Test-Path -LiteralPath $TrainingPython)) {
    $TrainingPython = $Python
}
$TrainingArguments = @('-u','-m','scripts.power_engineering','train-gpu','--package',$TrainingRoot,'--engine',$Engine)
if ($CpuSmoke) { $TrainingArguments += '--cpu-smoke' }
if ($ResumeCheckpoint) { $TrainingArguments += @('--resume-checkpoint', $ResumeCheckpoint) }
& $TrainingPython @TrainingArguments
if ($LASTEXITCODE -ne 0) { throw 'Training failed; no completed GPU model should be reported.' }
