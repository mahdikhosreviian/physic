$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$Python = $env:SPL_PYTHON
if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = "C:\ProgramData\anaconda3\python.exe"
}
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = "python"
}

$env:PYTHONPATH = Join-Path $root "src"
Push-Location $root
try {
    & $Python -m smart_physics_lab.cli analyze @args
} finally {
    Pop-Location
}
