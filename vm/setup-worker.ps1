<#
Set up a Windows machine (or the Windows VM) as an unattended study worker.

Run once in an administrator PowerShell, after Ansys Student is installed and Workbench has been
started once by hand:

    Set-ExecutionPolicy -Scope Process Bypass
    .\setup-worker.ps1                                   # study sm-naca2412-search (SM project search)
    .\setup-worker.ps1 -Study naca2412-mesh-v1 -StudyFile studies\naca2412_mesh.toml -KeepUpdates

What it does: installs Git and Python (winget), clones ansys-workbench-mcp and ansys-study-runner
to C:\ansys-study, creates the venv, asks for the Supabase secret key, turns off sleep/hibernate,
stops Windows Update from restarting on its own (unless -KeepUpdates), and registers a scheduled
task that starts the worker at logon and restarts it if it stops.
#>
param(
    [string]$Study = "sm-naca2412-search",
    [string]$StudyFile = "studies\sm_naca2412.toml",
    [string]$Root = "C:\ansys-study",
    [switch]$KeepUpdates
)

$ErrorActionPreference = "Stop"

function Step($msg) { Write-Host ">> $msg" -ForegroundColor Cyan }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw "Run this script in an administrator PowerShell." }

# --- Ansys -------------------------------------------------------------------
$fluent = Get-ChildItem "C:\Program Files\ANSYS Inc" -Recurse -Filter fluent.exe -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "\\fluent\\ntbin\\win64\\" } | Select-Object -First 1
if (-not $fluent) {
    throw "Ansys not found under C:\Program Files\ANSYS Inc. Install Ansys Student first and start Workbench once."
}
Step "Ansys found: $($fluent.FullName)"

# --- Git and Python ----------------------------------------------------------
function Ensure-Winget($id, $cmd) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Step "Installing $id"
        winget install --id $id -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    }
}
Ensure-Winget "Git.Git" "git"
$hasPy = $false
if (Get-Command py -ErrorAction SilentlyContinue) { py -3.13 -c "pass" 2>$null; $hasPy = ($LASTEXITCODE -eq 0) }
if (-not $hasPy) {
    Step "Installing Python 3.13"
    winget install --id Python.Python.3.13 -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

# --- Repositories --------------------------------------------------------------
New-Item -ItemType Directory -Force $Root | Out-Null
foreach ($repo in "ansys-workbench-mcp", "ansys-study-runner") {
    $dir = Join-Path $Root $repo
    if (Test-Path (Join-Path $dir ".git")) {
        Step "Updating $repo"
        git -C $dir pull --ff-only | Out-Host
    } else {
        Step "Cloning $repo"
        git clone "https://github.com/htxy992/$repo" $dir | Out-Host
    }
}
$runner = Join-Path $Root "ansys-study-runner"
$venv = Join-Path $runner ".venv"
if (-not (Test-Path $venv)) {
    Step "Creating Python environment"
    py -3.13 -m venv $venv
}
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -e (Join-Path $Root "ansys-workbench-mcp") -e "$runner[optimize]"
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

# --- Supabase key ----------------------------------------------------------------
$envFile = Join-Path $runner ".env"
if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $runner ".env.example") $envFile }
if (-not (Select-String -Path $envFile -Pattern '^SUPABASE_SECRET_KEY=\S+' -Quiet)) {
    Write-Host "Supabase: Project Settings > API Keys > secret key (input stays hidden)"
    $sec = Read-Host -AsSecureString "SUPABASE_SECRET_KEY"
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
    (Get-Content $envFile) -replace '^SUPABASE_SECRET_KEY=.*$', "SUPABASE_SECRET_KEY=$plain" | Set-Content $envFile -Encoding ascii
    Remove-Variable plain
    # only this user and administrators may read the key
    icacls $envFile /inheritance:r /grant:r "$($env:USERNAME):(R,W)" "Administrators:F" | Out-Null
}
$env:STUDY_WORKDIR = Join-Path $Root "runs"
[Environment]::SetEnvironmentVariable("STUDY_WORKDIR", $env:STUDY_WORKDIR, "User")

# --- Power and updates -------------------------------------------------------------
Step "Power: no sleep, no hibernate"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change monitor-timeout-ac 0
powercfg /hibernate off

if (-not $KeepUpdates) {
    Step "Windows Update: download on request, never restart by itself"
    $au = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU"
    New-Item -Path $au -Force | Out-Null
    Set-ItemProperty $au -Name NoAutoRebootWithLoggedOnUsers -Value 1 -Type DWord
    Set-ItemProperty $au -Name AUOptions -Value 2 -Type DWord   # notify before download
}

# --- Worker task ---------------------------------------------------------------------
Step "Registering the worker task"
$loop = Join-Path $runner "vm\run-worker.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$loop`" -Study $Study -StudyFile `"$StudyFile`"" `
    -WorkingDirectory $runner
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "ansys-study-worker" -Action $action -Trigger $trigger -Settings $settings `
    -Description "ansys-study-runner worker for $Study" -Force | Out-Null

Step "Installing Sysinternals Autologon (so the VM logs in by itself after a restart)"
winget install --id Microsoft.Sysinternals.Autologon -e --silent --accept-package-agreements --accept-source-agreements | Out-Null

Step "Check"
& (Join-Path $venv "Scripts\ansys-study.exe") check

Write-Host ""
Write-Host "Done. Two things left:" -ForegroundColor Green
Write-Host "  1. Run 'Autologon' once and enter your Windows password (it is stored encrypted)."
Write-Host "  2. Sign out and in again (or restart): the worker starts by itself."
Write-Host "Logs: $Root\logs    Results: Supabase dashboard    Stop: Disable-ScheduledTask ansys-study-worker"
