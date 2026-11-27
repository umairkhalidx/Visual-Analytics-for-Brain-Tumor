$ErrorActionPreference = "Stop"
Start-Process -FilePath (Join-Path $PSScriptRoot "start.bat") -WorkingDirectory $PSScriptRoot
