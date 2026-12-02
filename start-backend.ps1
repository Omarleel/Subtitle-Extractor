$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\backend"

$condaBase = if (Get-Command conda -ErrorAction SilentlyContinue) {
    (& conda info --base 2>$null).Trim()
} elseif (Test-Path "$env:USERPROFILE\anaconda3\Scripts\conda.exe") {
    "$env:USERPROFILE\anaconda3"
} elseif (Test-Path "$env:USERPROFILE\miniconda3\Scripts\conda.exe") {
    "$env:USERPROFILE\miniconda3"
}

$condaEnv = if ($condaBase) { Join-Path $condaBase 'envs\subtitle-extractor' } else { $null }
$condaPython = if ($condaEnv) { Join-Path $condaEnv 'python.exe' } else { $null }

$port = if ($env:SUBEXTRACT_PORT) { $env:SUBEXTRACT_PORT } else { '8001' }

if ($condaPython -and (Test-Path $condaPython)) {
    $env:PATH = "$condaEnv;$condaEnv\Library\mingw-w64\bin;$condaEnv\Library\usr\bin;$condaEnv\Library\bin;$condaEnv\Scripts;$env:PATH"
    $env:CONDA_PREFIX = $condaEnv
    $env:CONDA_DEFAULT_ENV = 'subtitle-extractor'
    & $condaPython -m uvicorn subextract.main:app --host 127.0.0.1 --port $port
} elseif (Test-Path '.venv\Scripts\python.exe') {
    & .\.venv\Scripts\python.exe -m uvicorn subextract.main:app --host 127.0.0.1 --port $port
} else {
    throw 'No se encontró el entorno conda "subtitle-extractor" ni .venv. Instala las dependencias siguiendo README.md.'
}
