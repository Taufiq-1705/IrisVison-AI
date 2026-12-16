<#
.SYNOPSIS
    Automated PostgreSQL backup wrapper for IrisVision AI (`irisvision_ai_v2`).

.DESCRIPTION
    - Runs `pg_dump -F c` (custom compressed format) into `backups/` (git-ignored).
    - Applies retention cleanup for `.dump` files older than `-RetentionDays`.
    - Optionally performs a smoke-test restore into `<DatabaseName>_restore_verify`
      when `-VerifyRestore` is passed.

.EXAMPLE
    .\scripts\db_backup.ps1
    .\scripts\db_backup.ps1 -PgUser postgres -RetentionDays 14 -VerifyRestore
#>

param(
    [string]$DatabaseName = "irisvision_ai_v2",
    [string]$PgHost = "localhost",
    [int]$PgPort = 5432,
    [string]$PgUser = "postgres",
    [string]$BackupDir = "",
    [int]$RetentionDays = 14,
    [switch]$VerifyRestore
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($BackupDir)) {
    $BackupDir = Join-Path $ProjectRoot "backups"
}

$PgDumpCmd = Get-Command pg_dump -ErrorAction SilentlyContinue
if (-not $PgDumpCmd) {
    $PgBins = Get-ChildItem "C:\Program Files\PostgreSQL\*\bin" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending
    foreach ($BinDir in $PgBins) {
        if (Test-Path (Join-Path $BinDir.FullName "pg_dump.exe")) {
            $env:Path = "$($BinDir.FullName);$env:Path"
            $PgDumpCmd = Get-Command pg_dump -ErrorAction SilentlyContinue
            break
        }
    }
}
if (-not $PgDumpCmd) {
    Write-Error "pg_dump tidak ditemukan di PATH maupun C:\Program Files\PostgreSQL\*\bin. Pastikan PostgreSQL client tools terpasang."
    exit 1
}

if (-not (Test-Path $BackupDir)) {
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$DumpFile = Join-Path $BackupDir "${DatabaseName}_${Timestamp}.dump"

Write-Host "[INFO] Memulai backup database '$DatabaseName' -> $DumpFile"
& pg_dump -h $PgHost -p $PgPort -U $PgUser -F c -f $DumpFile $DatabaseName
if ($LASTEXITCODE -ne 0) {
    Write-Error "pg_dump gagal dengan exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

$FileInfo = Get-Item $DumpFile
Write-Host "[PASS] Backup selesai: $($FileInfo.FullName) ($([Math]::Round($FileInfo.Length / 1KB, 2)) KB)"

if ($RetentionDays -gt 0) {
    $Cutoff = (Get-Date).AddDays(-$RetentionDays)
    $Expired = Get-ChildItem -Path $BackupDir -Filter "${DatabaseName}_*.dump" |
        Where-Object { $_.LastWriteTime -lt $Cutoff }
    foreach ($OldFile in $Expired) {
        Remove-Item -Path $OldFile.FullName -Force
        Write-Host "[CLEANUP] Menghapus backup kadaluarsa (> $RetentionDays hari): $($OldFile.Name)"
    }
}

if ($VerifyRestore) {
    $RestoreScript = Join-Path $PSScriptRoot "db_restore.ps1"
    $VerifyDb = "${DatabaseName}_restore_verify"
    Write-Host "[INFO] Menjalankan uji restore ke database sementara '$VerifyDb'..."
    & $RestoreScript -DumpFile $DumpFile -TargetDatabase $VerifyDb -PgHost $PgHost -PgPort $PgPort -PgUser $PgUser -DropIfExists
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Verifikasi restore ke '$VerifyDb' gagal."
        exit $LASTEXITCODE
    }

    $PsqlCmd = Get-Command psql -ErrorAction SilentlyContinue
    if ($PsqlCmd) {
        Write-Host "[INFO] Mengecek jumlah tabel di '$VerifyDb'..."
        & psql -h $PgHost -p $PgPort -U $PgUser -d $VerifyDb -c "SELECT COUNT(*) AS total_tables FROM information_schema.tables WHERE table_schema = 'public';"
        & psql -h $PgHost -p $PgPort -U $PgUser -d postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '$VerifyDb' AND pid <> pg_backend_pid();" | Out-Null
        & psql -h $PgHost -p $PgPort -U $PgUser -d postgres -c "DROP DATABASE IF EXISTS $VerifyDb;"
        Write-Host "[PASS] Uji restore selesai dan database sementara dibersihkan."
    }
}
