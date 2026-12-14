<#
.SYNOPSIS
    Standalone PowerShell wrapper to run AI Sentinel 5-Stage Hyperparameter Tuning locally
    on Windows 11 Native (RTX 3050 6GB) with automatic resume & file logging.

.DESCRIPTION
    - Auto-detects project virtual environment (`.venv` or `venv`).
    - Runs `python -u src/run_tuning_experiments.py --resume` plus any extra CLI arguments.
    - Streams live progress to the terminal AND appends timestamped logs to
      `experiments/tuning_runs/runner.log` without consuming AI agent quota.

.EXAMPLE
    .\scripts\run_tuning.ps1
    .\scripts\run_tuning.ps1 --stage 1
    .\scripts\run_tuning.ps1 --dry-run
#>

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot

try {
    # 1. Auto-detect local Python virtual environment (.venv or venv)
    $VenvCandidates = @(
        (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
        (Join-Path $ProjectRoot "venv\Scripts\python.exe")
    )
    $PythonExe = $null
    foreach ($Candidate in $VenvCandidates) {
        if (Test-Path $Candidate) {
            $PythonExe = $Candidate
            break
        }
    }

    if (-not $PythonExe) {
        $Cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($Cmd) {
            $PythonExe = $Cmd.Source
            Write-Warning "No .venv or venv found in project root; falling back to PATH python: $PythonExe"
        } else {
            Write-Error "Python interpreter not found! Please create `.venv` in $ProjectRoot."
            exit 1
        }
    }

    $ActivateScript = Join-Path (Split-Path -Parent $PythonExe) "Activate.ps1"
    if (Test-Path $ActivateScript) {
        . $ActivateScript
    }

    # 2. Prepare isolated tuning runs directory & runner.log
    $RunsDir = Join-Path $ProjectRoot "experiments\tuning_runs"
    if (-not (Test-Path $RunsDir)) {
        New-Item -ItemType Directory -Path $RunsDir -Force | Out-Null
    }
    $LogFile = Join-Path $RunsDir "runner.log"

    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $ExtraArgsStr = if ($args.Count -gt 0) { $args -join " " } else { "(none)" }
    $Banner = "================================================================================`r`n" +
              "[$Timestamp] AI SENTINEL TUNING RUNNER START`r`n" +
              "Python : $PythonExe`r`n" +
              "Args   : --resume $ExtraArgsStr`r`n" +
              "Log    : $LogFile`r`n" +
              "================================================================================"
    Write-Host $Banner -ForegroundColor Cyan
    Add-Content -Path $LogFile -Value $Banner -Encoding UTF8

    # 3. Execute Python tuning runner unbuffered (-u) with live Tee logging
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $env:PYTHONUNBUFFERED = "1"

    & $PythonExe -u "src\run_tuning_experiments.py" --resume @args 2>&1 |
        ForEach-Object { "$_" } |
        Tee-Object -FilePath $LogFile -Append

    $ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PrevEAP

    $EndTime = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    if ($ExitCode -eq 0) {
        $Footer = "[$EndTime] TUNING RUNNER FINISHED CLEANLY (ExitCode=0)"
        Write-Host $Footer -ForegroundColor Green
    } else {
        $Footer = "[$EndTime] TUNING RUNNER STOPPED WITH ERROR (ExitCode=$ExitCode). Re-run .\scripts\run_tuning.ps1 to auto-resume."
        Write-Host $Footer -ForegroundColor Yellow
    }
    Add-Content -Path $LogFile -Value $Footer -Encoding UTF8
    exit $ExitCode
}
finally {
    Pop-Location
}
