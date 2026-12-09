$ErrorActionPreference = "Stop"
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$rustBin = Join-Path $env:USERPROFILE ".cargo\bin"
if (Test-Path $rustBin) {
  $env:PATH = "$rustBin;$env:PATH"
}
$localEsbuild = Join-Path $projectRoot "tools\esbuild\esbuild.exe"
if ((Test-Path $localEsbuild) -and (-not $env:ESBUILD_BINARY_PATH)) {
  $env:ESBUILD_BINARY_PATH = $localEsbuild
}

$tauriCmd = Join-Path $projectRoot "node_modules\.bin\tauri.cmd"
if (Test-Path $tauriCmd) {
  & $tauriCmd build @args
} else {
  npx.cmd tauri build @args
}
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
