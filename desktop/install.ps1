# Windows 11 x64, per-user source install. Run in Windows PowerShell 5.1 or newer.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [switch]$Offline
)
$ErrorActionPreference = "Stop"
if ($env:OS -ne "Windows_NT") { throw "Run this installer on Windows 11." }

function Invoke-DesktopBuildStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}

$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $PSScriptRoot ".venv"
$bin = Join-Path $venv "Scripts"
$target = Join-Path $PSScriptRoot "target"
$window = Join-Path $target "release\inquiry-loop-window.exe"
Push-Location -LiteralPath $root
try {
    foreach ($tool in "cargo", "rustc") {
        $version = & $tool --version
        if ($version -notmatch '^\S+ (\d+\.\d+\.\d+)' -or [version]$Matches[1] -lt [version]"1.97.0") {
            throw "Install Rust 1.97 or newer using rustup (x86_64-pc-windows-msvc)."
        }
    }
    if ((& rustc -vV) -notcontains 'host: x86_64-pc-windows-msvc') {
        throw "M1 requires the x86_64-pc-windows-msvc Rust toolchain."
    }
    Invoke-DesktopBuildStep $Python @("-c", "import tkinter, sys; sys.exit(0 if sys.version_info >= (3,11) and sys.maxsize > 2**32 else 1)")
    Invoke-DesktopBuildStep $Python @("-m", "venv", $venv)
    $interpreter = Join-Path $bin "python.exe"
    Invoke-DesktopBuildStep $interpreter @("-m", "pip", "install", "-r", "requirements-web.txt")
    Invoke-DesktopBuildStep "cargo" @("build", "--locked", "--release", "--manifest-path", "desktop/Cargo.toml", "--target-dir", $target)
    if (!(Test-Path -LiteralPath $window)) { throw "Missing Tauri window executable at $window" }

    $programs = [Environment]::GetFolderPath("Programs")
    $link = Join-Path $programs "Inquiry Loop.lnk"
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($link)
    $shortcut.TargetPath = Join-Path $bin "pythonw.exe"
    $arguments = '-I "' + (Join-Path $PSScriptRoot 'launch_windows.py') + '"'
    if ($Offline) { $arguments += ' --llm stub' }
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $root
    $shortcut.IconLocation = "$window,0"
    $shortcut.Save()
    Write-Host "Installed $link"
} finally {
    Pop-Location
}
