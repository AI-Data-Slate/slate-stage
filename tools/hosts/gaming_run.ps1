# Invoke from a media-run session with --free-gpu (restore is automatic).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& python (Join-Path $root 'bench/batch.py') gaming
exit $LASTEXITCODE
