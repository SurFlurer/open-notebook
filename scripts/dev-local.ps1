param(
  [int]$SurrealPort = 8000,
  [int]$ApiPort = 5055,
  [int]$WorkerHealthPort = 8502,
  [string]$SurrealUser = "root",
  [string]$SurrealPass = "root",
  [string]$SurrealNamespace = "open_notebook",
  [string]$SurrealDatabase = "open_notebook"
)

$ErrorActionPreference = "Stop"

function Write-Info($msg) { Write-Host "[open-notebook] $msg" }

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot ".."))
Set-Location $repoRoot

# Data dir matches open_notebook/config.py default (./data)
$dataDir = Join-Path $repoRoot "data"
$surrealDir = Join-Path $dataDir "surreal"
$dbPath = Join-Path $surrealDir "surrealdb.db"
New-Item -ItemType Directory -Force -Path $surrealDir | Out-Null

# 1) Ensure .env exists (local dev uses .env)
if (-not (Test-Path (Join-Path $repoRoot ".env"))) {
  Write-Info "Creating .env from .env.example (please add your AI keys afterwards)"
  Copy-Item (Join-Path $repoRoot ".env.example") (Join-Path $repoRoot ".env")
}

# 2) Start SurrealDB without Docker
# We download the SurrealDB binary into ./data/surreal/bin/surreal.exe
$binDir = Join-Path $surrealDir "bin"
$surrealExe = Join-Path $binDir "surreal.exe"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null

if (-not (Test-Path $surrealExe)) {
  Write-Info "SurrealDB binary not found; downloading latest surreal.exe..."

  try {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/surrealdb/surrealdb/releases/latest"

    # Current releases ship an .exe directly (no zip)
    $exeAsset = $release.assets | Where-Object {
      $_.name -match "windows" -and $_.name -match "amd64" -and $_.name -match "\.exe$"
    } | Select-Object -First 1

    if ($null -ne $exeAsset) {
      Invoke-WebRequest -Uri $exeAsset.browser_download_url -OutFile $surrealExe
    } else {
      # Older releases may ship a zip
      $zipAsset = $release.assets | Where-Object {
        $_.name -match "windows" -and $_.name -match "amd64" -and $_.name -match "zip"
      } | Select-Object -First 1

      if ($null -eq $zipAsset) {
        throw "Could not find a Windows AMD64 SurrealDB asset in the latest release."
      }

      $zipPath = Join-Path $binDir $zipAsset.name
      Invoke-WebRequest -Uri $zipAsset.browser_download_url -OutFile $zipPath
      Expand-Archive -Path $zipPath -DestinationPath $binDir -Force

      $found = Get-ChildItem -Path $binDir -Recurse -Filter "surreal.exe" | Select-Object -First 1
      if ($null -eq $found) {
        throw "Downloaded SurrealDB archive, but surreal.exe was not found in $binDir"
      }
      Copy-Item $found.FullName $surrealExe -Force
      Remove-Item $zipPath -Force
    }
  } catch {
    throw "Failed to download SurrealDB binary. Please download SurrealDB for Windows manually and place surreal.exe at: $surrealExe"
  }
}

Write-Info "Starting SurrealDB on port $SurrealPort (DB: $dbPath)"
$surrealArgs = @(
  "start",
  "--log", "info",
  "--user", $SurrealUser,
  "--pass", $SurrealPass,
  "--bind", "0.0.0.0:$SurrealPort",
  "file:$dbPath"
)

$surrealProc = Start-Process -FilePath $surrealExe -ArgumentList $surrealArgs -PassThru -WindowStyle Hidden

# Wait until SurrealDB is reachable (simple TCP check)
$deadline = (Get-Date).AddSeconds(20)
while ((Get-Date) -lt $deadline) {
  try {
    $req = [System.Net.WebRequest]::Create("http://127.0.0.1:$SurrealPort/")
    $req.Method = "GET"
    $req.Timeout = 1000
    $resp = $req.GetResponse()
    $resp.Close()
    break
  } catch {
    Start-Sleep -Milliseconds 500
  }
}

# 3) Export env vars for this session (API will also load .env via python-dotenv)
$env:SURREAL_URL = "ws://127.0.0.1:$SurrealPort/rpc"
$env:SURREAL_USER = $SurrealUser
$env:SURREAL_PASSWORD = $SurrealPass
$env:SURREAL_NAMESPACE = $SurrealNamespace
$env:SURREAL_DATABASE = $SurrealDatabase
$env:API_PORT = "$ApiPort"
$env:API_HOST = "127.0.0.1"
$env:API_RELOAD = "true"
$env:OPEN_NOTEBOOK_DEBUG_EMBEDDING_URL="true"

# Worker health port (used by surreal-commands worker)
if (-not $env:SURREAL_COMMANDS_API_PORT) {
  $env:SURREAL_COMMANDS_API_PORT = "$WorkerHealthPort"
}

function Get-WorkerCommand {
  $uv = Get-Command uv -ErrorAction SilentlyContinue
  if ($null -ne $uv) {
    return @(
      "uv",
      "run",
      "--env-file",
      ".env",
      "surreal-commands-worker",
      "--import-modules",
      "commands"
    )
  }

  # Fallback (less reliable): run the entrypoint directly via python -m.
  # This assumes surreal_commands is installed in the current environment.
  return @(
    "python",
    "-m",
    "surreal_commands.worker",
    "--import-modules",
    "commands"
  )
}

# function Wait-ForWorkerHealth {
#   param(
#     [int]$Port,
#     [int]$TimeoutSeconds = 20
#   )

#   $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
#   while ((Get-Date) -lt $deadline) {
#     try {
#       $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
#       if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
#         return $true
#       }
#     } catch {
#       Start-Sleep -Milliseconds 500
#     }
#   }

#   return $false
# }

# 4) Start background worker (required for async source processing)
Write-Info "Starting surreal-commands worker (health: http://127.0.0.1:$env:SURREAL_COMMANDS_API_PORT/health)"
$workerCmd = Get-WorkerCommand
$workerExe = $workerCmd[0]
$workerArgs = $workerCmd[1..($workerCmd.Length - 1)]

$workerProc = Start-Process -FilePath $workerExe -ArgumentList $workerArgs -PassThru # -WindowStyle Hidden
# if (-not (Wait-ForWorkerHealth -Port ([int]$env:SURREAL_COMMANDS_API_PORT))) {
#   Write-Info "WARNING: Worker health check did not become ready in time. Async source processing may not complete."
# }

Write-Info "Starting API on http://127.0.0.1:$ApiPort (Ctrl+C stops API; SurrealDB will keep running)"
try {
  # Prefer uv if installed; fall back to python -m uvicorn
  $uv = Get-Command uv -ErrorAction SilentlyContinue
  if ($null -ne $uv) {
    Write-Info "Launching API in a new PowerShell window (uv run run_api.py)"

    # Run in a new terminal window so this script doesn't block the current one.
    # Inherit environment variables from this session (SURREAL_*, API_*, etc.).
    $apiProc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-NoExit",
      "-Command",
      "Set-Location -LiteralPath '$repoRoot'; uv run run_api.py"
    ) -PassThru

    Write-Info "API process started (pid: $($apiProc.Id))"
  } else {
    Write-Info "uv not found on PATH; falling back to python -m uvicorn"

    Write-Info "Launching API in a new PowerShell window (python -m uvicorn ...)"
    $apiProc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-NoExit",
      "-Command",
      "Set-Location -LiteralPath '$repoRoot'; python -m uvicorn api.main:app --host 127.0.0.1 --port $ApiPort --reload"
    ) -PassThru
    Write-Info "API process started (pid: $($apiProc.Id))"
  }
} finally {
  Write-Info "API stopped. SurrealDB process id: $($surrealProc.Id)"
  if ($null -ne $workerProc) {
    Write-Info "Worker process id: $($workerProc.Id)"
  }
  if ($null -ne $apiProc) {
    Write-Info "API process id: $($apiProc.Id)"
  }

  # 5) Start frontend (Next.js) in a new terminal window
  # This keeps the current terminal free and makes it easy to see frontend logs.
  $frontendDir = Join-Path $repoRoot "frontend"
  if (Test-Path $frontendDir) {
    Write-Info "Launching frontend in a new PowerShell window (cd frontend; npm run dev)"
    $frontendProc = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-NoExit",
      "-Command",
      "Set-Location -LiteralPath '$frontendDir'; npm run dev"
    ) -PassThru
    Write-Info "Frontend process started (pid: $($frontendProc.Id))"
  } else {
    Write-Info "Frontend folder not found at: $frontendDir (skipping)"
  }

  Write-Info "If you want to stop SurrealDB too, run: Stop-Process -Id $($surrealProc.Id)"
  if ($null -ne $workerProc) {
    Write-Info "If you want to stop the worker too, run: Stop-Process -Id $($workerProc.Id)"
  }
  if ($null -ne $apiProc) {
    Write-Info "If you want to stop the API too, run: Stop-Process -Id $($apiProc.Id)"
  }
  if ($null -ne $frontendProc) {
    Write-Info "If you want to stop the frontend too, run: Stop-Process -Id $($frontendProc.Id)"
  }
}
