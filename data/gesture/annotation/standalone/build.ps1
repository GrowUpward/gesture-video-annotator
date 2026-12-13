$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildEnv = Join-Path $ScriptDir ".build-venv"
$BuildDir = Join-Path $ScriptDir "build"
$DistDir = Join-Path $ScriptDir "dist"

Write-Host "build_environment=$BuildEnv"
Write-Host "build_workpath=$BuildDir"
Write-Host "dist_path=$DistDir"
Write-Host "estimated_total_size=less_than_700_MiB"
Get-PSDrive -PSProvider FileSystem

python -m venv $BuildEnv
$BuildPython = Join-Path $BuildEnv "Scripts\python.exe"
$PyInstaller = Join-Path $BuildEnv "Scripts\pyinstaller.exe"
& $BuildPython -m pip install --upgrade pip
& $BuildPython -m pip install -r (Join-Path $ScriptDir "requirements-build.txt")
& $PyInstaller `
  --noconfirm `
  --distpath $DistDir `
  --workpath $BuildDir `
  (Join-Path $ScriptDir "video_annotator.spec")

Write-Host "完成：$DistDir\GestureVideoAnnotator"
