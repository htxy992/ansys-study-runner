<#
Worker loop started by the scheduled task from setup-worker.ps1.
Pulls the latest code, makes sure the study exists in Supabase, then works through the queue.
If the worker stops (crash, network outage), it starts again after a minute.
#>
param(
    [string]$Study = "naca2412-mesh-v1",
    [string]$StudyFile = "studies\naca2412_mesh.toml",
    [string]$Root = "C:\ansys-study"
)

$runner = Join-Path $Root "ansys-study-runner"
$exe = Join-Path $runner ".venv\Scripts\ansys-study.exe"
$logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $runner
$env:STUDY_WORKDIR = Join-Path $Root "runs"
$env:PYTHONUNBUFFERED = "1"

function Log($msg) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path (Join-Path $logs "worker.log") -Value $line
}

Log "worker starting ($env:COMPUTERNAME, study $Study)"
git pull --ff-only 2>&1 | ForEach-Object { Log "git: $_" }

# creates the study and its queue only if they do not exist yet
& $exe init $StudyFile 2>&1 | ForEach-Object { Log "init: $_" }

while ($true) {
    $log = Join-Path $logs ("run-{0}.log" -f (Get-Date -Format "yyyyMMdd"))
    Log "run: starting"
    & $exe run $Study 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ }
    Log "run: stopped with exit code $LASTEXITCODE; restarting in 60 s"
    Start-Sleep -Seconds 60
}
