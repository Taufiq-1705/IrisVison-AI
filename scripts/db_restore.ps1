<#
.SYNOPSIS
    PostgreSQL restore helper for IrisVision AI backup `.dump` files.

.DESCRIPTION
    Creates the target database (optionally dropping it first with `-DropIfExists`)
    and runs `pg_restore --no-owner --no-privileges`.

.EXAMPLE
    .\scripts\db_restore.ps1 -DumpFile .\backups\irisvision_ai_v2_20261216_150000.dump
    .\scripts\db_restore.ps1 -DumpFile .\backups\irisvision_ai_v2_20261216_150000.dump -TargetDatabase irisvision_ai_v2_restore -DropIfExists
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$DumpFile,
    [string]$TargetDatabase = "irisvision_ai_v2_restore",
    [string]$PgHost = "localhost",
    [int]$PgPort = 5432,
    [string]$PgUser = "postgres",
    [switch]$DropIfExists
)

if (-not (Test-Path $DumpFile)) {
    Write-Error "File dump tidak ditemukan: $DumpFile"
    exit 1
}

foreach ($Tool in @("psql", "pg_restore")) {
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        $PgBins = Get-ChildItem "C:\Program Files\PostgreSQL\*\bin" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending
        foreach ($BinDir in $PgBins) {
            if (Test-Path (Join-Path $BinDir.FullName "$Tool.exe")) {
                $env:Path = "$($BinDir.FullName);$env:Path"
                break
            }
        }
    }
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        Write-Error "$Tool tidak ditemukan di PATH maupun C:\Program Files\PostgreSQL\*\bin. Pastikan PostgreSQL client tools terpasang."
        exit 1
    }
}

if ($DropIfExists) {
    Write-Host "[INFO] Menghapus database target jika sudah ada: $TargetDatabase"
    & psql -h $PgHost -p $PgPort -U $PgUser -d postgres -v ON_ERROR_STOP=1 -c "DROP DATABASE IF EXISTS $TargetDatabase;"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Gagal menghapus database '$TargetDatabase'."
        exit $LASTEXITCODE
    }
}

$DbExists = & psql -h $PgHost -p $PgPort -U $PgUser -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname = '$TargetDatabase';"
if ($DbExists -ne "1") {
    Write-Host "[INFO] Membuat database target: $TargetDatabase"
    & psql -h $PgHost -p $PgPort -U $PgUser -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE $TargetDatabase;"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Gagal membuat database '$TargetDatabase'."
        exit $LASTEXITCODE
    }
}

Write-Host "[INFO] Merestore '$DumpFile' ke '$TargetDatabase'..."
& pg_restore -h $PgHost -p $PgPort -U $PgUser -d $TargetDatabase --no-owner --no-privileges $DumpFile
if ($LASTEXITCODE -ne 0) {
    Write-Error "pg_restore gagal dengan exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

Write-Host "[PASS] Restore selesai ke database '$TargetDatabase'."
