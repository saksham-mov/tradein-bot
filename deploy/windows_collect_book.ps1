# Windows Task Scheduler setup for QuantLab X L2 Order-Book Collector
# Run from an elevated PowerShell prompt inside the repo root:
$RepoRoot = (Get-Location).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ScriptArgs = "scripts\collect_book.py --symbol btcusdt"

schtasks /create `
  /tn "QuantLabCollectBook" `
  /sc ONSTART `
  /ru SYSTEM `
  /rl HIGHEST `
  /tr "cmd /c cd /d `"$RepoRoot`" && `"$PythonExe`" $ScriptArgs >> results\collect_book.log 2>&1" `
  /f
