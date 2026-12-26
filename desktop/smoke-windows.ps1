# Run interactively on Windows after install.ps1 -Offline.
$ErrorActionPreference = 'Stop'
$programs = [Environment]::GetFolderPath('Programs')
$link = Join-Path $programs 'Inquiry Loop.lnk'
if (!(Test-Path -LiteralPath $link)) { throw 'Run desktop\install.ps1 -Offline first.' }
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($link)
$expected = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
$launcher = Join-Path $PSScriptRoot 'launch_windows.py'
if ($shortcut.TargetPath -ne $expected -or $shortcut.Arguments -ne ('-I "' + $launcher + '" --llm stub')) {
    throw 'The shortcut does not match this checkout in offline mode. Run desktop\install.ps1 -Offline.'
}
if (Get-Process -Name 'inquiry-loop-window' -ErrorAction SilentlyContinue) {
    throw 'Close other Inquiry Loop windows before this test.'
}
$log = Join-Path $env:LOCALAPPDATA 'Inquiry Loop\desktop.log'
$start = Get-Date
Start-Process -FilePath $link
Write-Host 'Select a folder. In Chat send Hello, check for Offline stub reply., then close the window.'
$answer = Read-Host 'Did you see one taskbar icon and the expected reply? (y/n)'
if ($answer -ne 'y') { throw "Window check failed. See $log" }
$deadline = (Get-Date).AddSeconds(15)
do {
    Start-Sleep -Milliseconds 500
    if ((Test-Path -LiteralPath $log) -and (Get-Item -LiteralPath $log).LastWriteTime -ge $start) {
        $text = Get-Content -LiteralPath $log -Raw
        if ($text -match 'GET /api/state HTTP/1.1" 200' -and
            $text -match 'POST /api/commands HTTP/1.1" 202' -and
            $text -match 'Finished server process \[(\d+)\]') {
            $serverId = [int]$Matches[1]
            if (!(Get-Process -Id $serverId -ErrorAction SilentlyContinue) -and
                !(Get-Process -Name 'inquiry-loop-window' -ErrorAction SilentlyContinue)) {
                Write-Host 'PASS: Start menu, offline chat, window and backend shutdown.'
                return
            }
        }
    }
} while ((Get-Date) -lt $deadline)
throw "Could not confirm startup, request and shutdown. See $log"
