param(
  [switch]$SkipSidecar,
  [switch]$BundleBaseModel,
  [switch]$RebuildReleaseVenv,
  [switch]$SkipVerify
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
  if ($RebuildReleaseVenv) { $sidecarArgs += "-RebuildReleaseVenv" }
  powershell @sidecarArgs
  if ($LASTEXITCODE -ne 0) { throw "Backend sidecar build failed (exit $LASTEXITCODE)" }
}

# Build frontend + Rust release executable + NSIS installer.
$tauriCmd = Join-Path $projectRoot "node_modules\.bin\tauri.cmd"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
if (Test-Path $tauriCmd) {
  & $tauriCmd build --bundles nsis
} else {
  npx.cmd tauri build --bundles nsis
}
$tauriExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($tauriExit -ne 0) { throw "Tauri NSIS build failed (exit $tauriExit)" }

$nsisDir = Join-Path $projectRoot "src-tauri\target\release\bundle\nsis"
$nsisExe = Get-ChildItem -Path $nsisDir -Filter "*-setup.exe" -ErrorAction SilentlyContinue |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1
if (-not $nsisExe) {
  throw "NSIS installer not found in $nsisDir"
}

$distDir = Join-Path $projectRoot "dist-installer"
New-Item -ItemType Directory -Path $distDir -Force | Out-Null
$outExe = Join-Path $distDir $nsisExe.Name
Copy-Item -Path $nsisExe.FullName -Destination $outExe -Force

$hash = (Get-FileHash -Path $outExe -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Path (Join-Path $distDir "SHA256SUMS.txt") -Value "$hash  $($nsisExe.Name)" -Encoding ASCII
$sizeMb = [math]::Round((Get-Item $outExe).Length / 1MB, 2)
Write-Output "NSIS installer built: $outExe ($sizeMb MB)"
Write-Output "SHA-256: $hash"

if (-not $SkipVerify) {
  Write-Output "Verifying NSIS installer via silent install..."
  $testDir = Join-Path $env:TEMP "dubvibe-nsis-verify"
  Remove-Item -Recurse -Force $testDir -ErrorAction SilentlyContinue
  # NSIS /D=<path> must be the last argument and unquoted.
  $p = Start-Process -FilePath $outExe -ArgumentList "/S /D=$testDir" -Wait -PassThru
  if ($p.ExitCode -ne 0) {
    throw "NSIS silent install failed with exit code $($p.ExitCode)"
  }
  $instApp = Join-Path $testDir "dub-vibe.exe"
  $instSidecar = Join-Path $testDir "binaries\dubvibe-backend-complete\dubvibe-backend-complete.exe"
  $instFfmpeg = Join-Path $testDir "binaries\dubvibe-backend-complete\_internal\ffmpeg.exe"
  $instFfprobe = Join-Path $testDir "binaries\dubvibe-backend-complete\_internal\ffprobe.exe"
  foreach ($f in @($instApp, $instSidecar, $instFfmpeg, $instFfprobe)) {
    if (-not (Test-Path $f)) { throw "Expected installed file missing after NSIS install: $f" }
  }
  foreach ($tool in @($instFfmpeg, $instFfprobe)) {
    if ((Get-Item $tool).Length -le 5MB) {
      throw "Bundled media tool looks like a shim: $tool"
    }
  }
  Write-Output "NSIS silent install verified OK ($testDir)."
  Remove-Item -Recurse -Force $testDir -ErrorAction SilentlyContinue
}
