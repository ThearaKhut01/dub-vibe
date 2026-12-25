$ErrorActionPreference = "Stop"
$rustBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $rustBin) {
  $env:PATH = "$rustBin;$env:PATH"
}

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$projectPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (Test-Path $projectPython) {
  $env:PYTHON = $projectPython
} else {
  throw "DubVibe Python environment not found. Run npm run setup:backend first."
}

# tauri-build requires the declared bundle resource folder to exist even in dev mode.
$sidecarDir = Join-Path $projectRoot "src-tauri\target\sidecar-dist\dubvibe-backend-complete"
if (-not (Test-Path $sidecarDir)) {
  New-Item -ItemType Directory -Path $sidecarDir -Force | Out-Null
}

$tauriCmd = Join-Path $projectRoot "node_modules\.bin\tauri.cmd"
if (Test-Path $tauriCmd) {
  & $tauriCmd dev @args
} else {
  npx.cmd tauri dev @args
}
