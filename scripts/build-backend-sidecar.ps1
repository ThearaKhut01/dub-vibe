param(
  [switch]$BundleBaseModel,
  [switch]$RebuildReleaseVenv,
  [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

# Ensure user/machine PATH updates (Python 3.12, FFmpeg) are visible even in older terminals.
$machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -or $machinePath) {
  $env:PATH = "$userPath;$machinePath;$env:PATH"
}

function Ensure-CpuReleaseVenv {
  param([string]$Root)

  $venvRoot = Join-Path $env:LOCALAPPDATA "DubVibe-Build\venv-release"
  $vpy = Join-Path $venvRoot "Scripts\python.exe"
  $stampFile = Join-Path $venvRoot ".dubvibe-release-stamp.txt"

  $reqFiles = @(
    (Join-Path $Root "backend\requirements.txt"),
    (Join-Path $Root "backend\requirements-resemblyzer.txt"),
    (Join-Path $Root "backend\requirements-voxcpm.txt")
  )
  $hashBuilder = "cpu-torch-v3:"
  foreach ($rf in $reqFiles) {
    $hashBuilder += (Get-FileHash -Path $rf -Algorithm SHA256).Hash + ":"
  }

  $needsBuild = $RebuildReleaseVenv -or (-not (Test-Path $vpy)) -or (-not (Test-Path $stampFile))
  if (-not $needsBuild) {
    $existingStamp = (Get-Content -Path $stampFile -Raw -ErrorAction SilentlyContinue)
    if (($existingStamp -as [string]).Trim() -ne $hashBuilder.Trim()) {
      $needsBuild = $true
    }
  }

  if (-not $needsBuild) {
    # Quick sanity check that CPU torch (not CUDA) and pyinstaller are intact.
    $probe = & $vpy -c "import torch, PyInstaller, tkinter, onnxruntime, tokenizers, sherpa_onnx, transformers, safetensors; print('OK' if '+cu' not in torch.__version__ else 'CUDA')" 2>$null
    if ($LASTEXITCODE -eq 0 -and ($probe -as [string]).Trim() -eq "OK") {
      Write-Host "Reusing cached CPU-only release venv: $venvRoot"
      return $vpy
    }
    $needsBuild = $true
  }

  # If the venv already has all packages installed (e.g. from an interrupted run),
  # verify imports first so we don't needlessly re-download everything.
  if (-not $RebuildReleaseVenv -and (Test-Path $vpy)) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $probe = & $vpy -c "import torch, torchaudio, keyring, fastapi, tkinter, PyInstaller, voxcpm, resemblyzer, faster_whisper, demucs, llama_cpp, playwright, librosa, sklearn, narwhals, threadpoolctl, llvmlite, onnxruntime, tokenizers, sherpa_onnx, transformers, safetensors; assert '+cu' not in torch.__version__; print('CPU_RELEASE_VENV_OK')" 2>$null
    $probeExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($probeExit -eq 0 -and ($probe -as [string]).Trim() -eq "CPU_RELEASE_VENV_OK") {
      Set-Content -Path $stampFile -Value $hashBuilder -Encoding ASCII
      Write-Host "Verified existing CPU-only release venv: $venvRoot"
      return $vpy
    }
  }

  Write-Host "Creating compact CPU-only release venv at $venvRoot (keeps NSIS under 2 GB)..."
  New-Item -ItemType Directory -Path (Split-Path $venvRoot -Parent) -Force | Out-Null
  if (Test-Path $venvRoot) {
    Remove-Item -Recurse -Force $venvRoot -ErrorAction SilentlyContinue
  }

  $py312Direct = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 -m venv --clear $venvRoot | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.12 release venv via 'py -3.12'." }
  } elseif (Test-Path $py312Direct) {
    & $py312Direct -m venv --clear $venvRoot | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.12 release venv via $py312Direct." }
  } else {
    throw "Python 3.12 is required to build the release venv. Install Python 3.12 first."
  }

  # Strip CUDA-only lines from requirements.txt so we never download 3.8 GB of CUDA wheels
  # only to uninstall them right after.
  $tempCpuReq = Join-Path $venvRoot "requirements-cpu.txt"
  $reqLines = Get-Content -Path (Join-Path $Root "backend\requirements.txt") | Where-Object {
    $_ -notmatch 'download\.pytorch\.org/whl/cu' -and
    $_ -notmatch '^\s*torch==' -and
    $_ -notmatch '^\s*nvidia-cublas-cu12' -and
    $_ -notmatch '^\s*nvidia-cudnn-cu12' -and
    $_ -notmatch '^\s*bitsandbytes'
  }
  Set-Content -Path $tempCpuReq -Value $reqLines -Encoding UTF8

  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $vpy -m pip install --upgrade pip | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed in release venv." }

    & $vpy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "CPU torch/torchaudio install failed." }

    & $vpy -m pip install -r $tempCpuReq pyinstaller | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "CPU backend requirements install failed." }

    & $vpy -m pip install -r (Join-Path $Root "backend\requirements-resemblyzer.txt") --no-deps | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Resemblyzer install failed." }

    & $vpy -m pip install --no-deps voxcpm==2.0.3 | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "VoxCPM install failed." }

    # Exclude torchaudio==... from requirements-voxcpm.txt so CPU torchaudio stays intact.
    $tempVoxReq = Join-Path $venvRoot "requirements-voxcpm-cpu.txt"
    $voxLines = Get-Content -Path (Join-Path $Root "backend\requirements-voxcpm.txt") | Where-Object {
      $_ -notmatch '^\s*torchaudio=='
    }
    Set-Content -Path $tempVoxReq -Value $voxLines -Encoding UTF8
    & $vpy -m pip install -r $tempVoxReq --no-deps | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "VoxCPM runtime dependencies install failed." }

    if (Test-Path (Join-Path $venvRoot "Lib\site-packages\typing")) {
      & $vpy -m pip uninstall -y typing | Out-Host
    }

    & $vpy -c "import torch, torchaudio, keyring, fastapi, tkinter, PyInstaller, librosa, sklearn, narwhals, threadpoolctl, llvmlite, onnxruntime, tokenizers, sherpa_onnx, transformers, safetensors; assert '+cu' not in torch.__version__, torch.__version__; print('CPU_RELEASE_VENV_OK', torch.__version__, torchaudio.__version__)" | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "CPU release venv verification failed." }
  } finally {
    $ErrorActionPreference = $prevEap
  }

  Set-Content -Path $stampFile -Value $hashBuilder -Encoding ASCII
  return $vpy
}

if ($PythonExe) {
  $python = $PythonExe
} else {
  $python = Ensure-CpuReleaseVenv -Root $projectRoot
}
if (-not (Test-Path $python)) {
  throw "DubVibe release Python environment not found: $python"
}
Write-Output "Using Python for sidecar build: $python"

$localFfmpegBin = Join-Path $projectRoot "tools\ffmpeg\bin"
if (Test-Path $localFfmpegBin) {
  $env:PATH = "$localFfmpegBin;$env:PATH"
}
$ffmpeg = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
$ffprobe = Get-Command ffprobe.exe -ErrorAction SilentlyContinue
if (-not $ffmpeg -or -not $ffprobe) {
  throw "FFmpeg and FFprobe must be installed and available on PATH (or tools\ffmpeg\bin) to build the desktop app."
}
foreach ($tool in @($ffmpeg, $ffprobe)) {
  $item = Get-Item $tool.Source
  if ($tool.Source -match '\\chocolatey\\bin\\' -or $item.Length -lt 1MB) {
    throw "Refusing to bundle shim/stub binary ($($item.Length) bytes): $($tool.Source). Place the real ffmpeg.exe and ffprobe.exe in tools\ffmpeg\bin."
  }
}

$binaryDir = Join-Path $projectRoot "src-tauri\target\sidecar-dist"
$workDir = Join-Path $projectRoot "src-tauri\target\pyinstaller"
New-Item -ItemType Directory -Path $binaryDir -Force | Out-Null
New-Item -ItemType Directory -Path $workDir -Force | Out-Null

# resemblyzer's metadata declares the obsolete 'typing' backport; PyInstaller
# refuses to build while it is present.
$sitePackages = Split-Path (Split-Path $python -Parent) -Parent
$typingPkg = Join-Path $sitePackages "Lib\site-packages\typing"
if (Test-Path $typingPkg) {
  Write-Output "Removing obsolete 'typing' backport (incompatible with PyInstaller)..."
  & $python -m pip uninstall typing -y | Out-Null
}

# llama.cpp must be a CPU build for the bundle so it loads on every Windows PC;
# NVIDIA machines download the CUDA llama backend on demand via GPU Acceleration Pack.
$llamaLib = Join-Path $sitePackages "Lib\site-packages\llama_cpp\lib"
if (Test-Path (Join-Path $llamaLib "ggml-cuda.dll")) {
  $llamaVersion = (& $python -c "import importlib.metadata; print(importlib.metadata.version('llama-cpp-python'))").Trim()
  if (-not $llamaVersion) { throw "llama-cpp-python is not installed in the build venv." }
  Write-Output "Replacing CUDA llama.cpp $llamaVersion with CPU wheel for the bundle..."
  & $python -m pip install --force-reinstall --no-deps --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu "llama-cpp-python==$llamaVersion"
  if ($LASTEXITCODE -ne 0) { throw "CPU llama.cpp install failed (pip exit $LASTEXITCODE)." }
}

$arguments = @(
  "--noconfirm",
  "--clean",
  "--onedir",
  "--name", "dubvibe-backend-complete",
  "--distpath", $binaryDir,
  "--workpath", $workDir,
  "--specpath", $workDir,
  "--exclude-module", "pytest",
  "--exclude-module", "_pytest",
  "--exclude-module", "httpx",
  "--hidden-import", "backend.app.local_picker",
  "--hidden-import", "backend.app.account_router",
  "--hidden-import", "backend.app.edge_egress",
  "--hidden-import", "backend.app.edge_dual_dub",
  "--hidden-import", "backend.app.sensevoice_local",
  "--hidden-import", "backend.app.gender_classifier",
  "--hidden-import", "backend.app.ecapa_gender",
  "--hidden-import", "backend.app.export_design",
  "--hidden-import", "backend.app.storage_cleaner",
  "--hidden-import", "tkinter",
  "--hidden-import", "tkinter.filedialog",
  "--collect-all", "faster_whisper",
  "--collect-all", "ctranslate2",
  "--collect-all", "av",
  "--collect-all", "onnxruntime",
  "--collect-all", "sherpa_onnx",
  "--collect-all", "tokenizers",
  "--collect-all", "edge_tts",
  "--collect-all", "argostranslate",
  "--collect-all", "demucs",
  "--collect-all", "resemblyzer",
  "--collect-all", "webrtcvad",
  "--collect-all", "einops",
  "--collect-all", "julius",
  "--collect-all", "lameenc",
  "--collect-all", "sphn",
  "--collect-all", "torch",
  "--collect-all", "tqdm",
  "--collect-all", "llama_cpp",
  "--collect-all", "huggingface_hub",
  # Khmer MMS-VITS and NLLB are loaded lazily through transformers; the
  # tokenizers need sentencepiece, and the .bin checkpoints are read with soundfile/yaml.
  "--collect-all", "transformers",
  "--collect-all", "safetensors",
  "--collect-all", "sentencepiece",
  "--collect-all", "soundfile",
  "--collect-all", "yaml",
  "--collect-all", "voxcpm",
  "--collect-all", "librosa",
  "--collect-all", "numba",
  "--collect-all", "llvmlite",
  "--hidden-import", "narwhals",
  "--hidden-import", "threadpoolctl",
  "--collect-all", "wetext",
  "--collect-all", "keyring",
  "--collect-all", "playwright",
  "--add-binary", "$($ffmpeg.Source);.",
  "--add-binary", "$($ffprobe.Source);."
)
$builtinVoicesDir = Join-Path $projectRoot "backend\assets\voices"
if (Test-Path $builtinVoicesDir) {
  $arguments += @("--add-data", "$builtinVoicesDir;backend\assets\voices")
}
$ffmpegToolDir = Split-Path $ffmpeg.Source -Parent
Get-ChildItem -Path $ffmpegToolDir -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
  $arguments += @("--add-binary", "$($_.FullName);.")
}
$arguments += (Join-Path $projectRoot "backend\run_server.py")

$prevEapPyI = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $python -m PyInstaller @arguments
$pyiExit = $LASTEXITCODE
$ErrorActionPreference = $prevEapPyI
if ($pyiExit -ne 0) {
  throw "PyInstaller failed with exit code $pyiExit."
}

$sidecar = Join-Path $binaryDir "dubvibe-backend-complete\dubvibe-backend-complete.exe"
if (-not (Test-Path $sidecar)) {
  throw "PyInstaller finished without creating $sidecar."
}

# Do NOT bundle AI models by default — users download whichever models they want
# inside the in-app AI Models manager. Pass -BundleBaseModel to include Whisper base.
$bundleDir = Split-Path $sidecar -Parent
$bundleModelsRoot = Join-Path $bundleDir "models"
if ($BundleBaseModel) {
  $baseSource = Join-Path $env:LOCALAPPDATA "DubVibe Studio\models\faster-whisper\base"
  $bundleModels = Join-Path $bundleModelsRoot "faster-whisper"
  $baseTarget = Join-Path $bundleModels "base"
  $baseSourceNested = (Test-Path $baseSource) -and ((Get-ChildItem -Path $baseSource -Recurse -Filter "model.bin" | Measure-Object).Count -gt 0)
  if ($baseSourceNested) {
    Remove-Item -Recurse -Force $baseTarget -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Path $bundleModels -Force | Out-Null
    Copy-Item -Recurse -Force $baseSource $baseTarget
    Write-Output "Bundled Base transcription model: $baseTarget"
  } else {
    Write-Warning "Base model not found in AppData - the app will download it on first transcription."
  }
} else {
  Remove-Item -Recurse -Force $bundleModelsRoot -ErrorAction SilentlyContinue
  Write-Output "Skipped bundling AI models (users download models inside AI Models)."
}

# Prune redundant heavy folders so NSIS stays compact and well below the 32-bit
# makensis 2 GB data limit.
$internal = Join-Path $bundleDir "_internal"
Remove-Item -Recurse -Force (Join-Path $internal "nvidia") -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force (Join-Path $internal "torch\include") -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force (Join-Path $internal "torch\share") -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force (Join-Path $internal "torch\test") -ErrorAction SilentlyContinue
Write-Output "Pruned nvidia/ and torch headers/tests from the bundle."

$bundleBytes = (Get-ChildItem -Path $bundleDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$bundleMb = [math]::Round($bundleBytes / 1MB, 1)
Write-Output "Bundled backend ready: $sidecar ($bundleMb MB uncompressed)"
if ($bundleBytes -gt 1.6GB) {
  throw "Sidecar bundle is too large for 32-bit NSIS ($bundleMb MB > 1600 MB). Ensure CPU-only PyTorch is installed in the release venv."
}
Write-Output "Bundle folder (ship as a whole): $bundleDir"
