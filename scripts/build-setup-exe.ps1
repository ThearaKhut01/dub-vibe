param(
  [switch]$SkipSidecar,
  [switch]$BundleBaseModel
)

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

if (-not $SkipSidecar) {
  $sidecarArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $projectRoot "scripts\build-backend-sidecar.ps1"))
  if ($BundleBaseModel) { $sidecarArgs += "-BundleBaseModel" }
  powershell @sidecarArgs
  if ($LASTEXITCODE -ne 0) { throw "Backend sidecar build failed (exit $LASTEXITCODE)" }
}

# Build frontend + Rust release executable without running 32-bit NSIS.
$env:CARGO_TARGET_DIR = Join-Path $projectRoot "src-tauri\target-release"
$tauriCmd = Join-Path $projectRoot "node_modules\.bin\tauri.cmd"
& $tauriCmd build --no-bundle
if ($LASTEXITCODE -ne 0) { throw "Tauri release exe build failed (exit $LASTEXITCODE)" }

$iscc = @(
  "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
  "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
  "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
  throw "Inno Setup 6 (ISCC.exe) not found. Install with: winget install JRSoftware.InnoSetup"
}

& $iscc (Join-Path $projectRoot "scripts\installer.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup build failed (exit $LASTEXITCODE)" }

Write-Output "Installer ready: $(Join-Path $projectRoot 'dist-installer\DubVibe Studio_0.1.0_x64-setup.exe')"
