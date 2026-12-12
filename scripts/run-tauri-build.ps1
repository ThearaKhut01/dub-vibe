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
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if (Test-Path $tauriCmd) {
  & $tauriCmd build --bundles nsis @args
} else {
  npx.cmd tauri build --bundles nsis @args
}
$tauriExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($tauriExit -ne 0) {
  exit $tauriExit
}
