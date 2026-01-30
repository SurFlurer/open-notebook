param(
  [int]$SurrealPort = 8000,
  [string]$SurrealUser = "root",
  [string]$SurrealPass = "root",
  [string]$SurrealNamespace = "open_notebook",
  [string]$SurrealDatabase = "open_notebook"
)

$ErrorActionPreference = "Stop"

function Write-Info($msg) { Write-Host "[open-notebook] $msg" }

# Retrieve the process ID occupying the specified port
$netstatOutput = netstat -ano | findstr ":$SurrealPort"
if ($netstatOutput) {
    # Parse the PID from the output (last column)
    $processId = ($netstatOutput -split '\s+')[-1]
    Write-Info "Found process ID $processId occupying port $SurrealPort"
    
    # Stop the process
    try {
        Stop-Process -Id $processId -Force
        Write-Info "Successfully stopped SurrealDB process (PID: $processId)"
    } catch {
        Write-Info "Failed to stop process ID $processId : $_"
    }
} else {
    Write-Info "No process found occupying port $SurrealPort"
}