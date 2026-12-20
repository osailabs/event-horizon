# Event Horizon — 1-Command Easy Windows Setup & Launcher
# Builds (if needed), installs Start Menu & Desktop shortcuts, and launches Event Horizon!
param(
    [switch]$SkipBuild,
    [switch]$NoShortcut
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$AppExe = Join-Path $Root "target\release\event-horizon.exe"
$DaemonExe = Join-Path $Root "target\release\ehd.exe"

if (-not $SkipBuild -and (-not (Test-Path $AppExe) -or -not (Test-Path $DaemonExe))) {
    Write-Host "Building Event Horizon desktop app (release)..." -ForegroundColor Cyan
    cargo build --release -p ehd -p eh-app -p eh-cli
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Test-Path $AppExe)) {
    Write-Error "Could not find $AppExe. Run without -SkipBuild to compile first."
    exit 1
}

if (-not $NoShortcut) {
    $WshShell = New-Object -ComObject WScript.Shell
    $Targets = @(
        (Join-Path ([Environment]::GetFolderPath("Desktop")) "Event Horizon.lnk"),
        (Join-Path ([Environment]::GetFolderPath("Programs")) "Event Horizon.lnk")
    )
    foreach ($lnkPath in $Targets) {
        try {
            $sc = $WshShell.CreateShortcut($lnkPath)
            $sc.TargetPath = $AppExe
            $sc.WorkingDirectory = $Root
            $sc.Description = "Event Horizon — Local Voice & Visual Desktop Control"
            $sc.Save()
            Write-Host "Created shortcut: $lnkPath" -ForegroundColor Green
        } catch {
            Write-Warning "Could not create shortcut at ${lnkPath}: $_"
        }
    }
}

Write-Host "Launching Event Horizon..." -ForegroundColor Green
Write-Host "  Ctrl+Shift+Space : Focus / show Floating Command Bar" -ForegroundColor DarkGray
Write-Host "  Alt+Shift+Space  : Toggle Microphone Listening" -ForegroundColor DarkGray
Write-Host "  Esc x 2          : Instant Emergency Stop" -ForegroundColor DarkGray
Start-Process -FilePath $AppExe -WorkingDirectory $Root
