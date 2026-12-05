# Windows PowerShell: 격리 환경에서 Teul 설치·테스트·예제까지 한 번에 확인
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip --quiet
.\.venv\Scripts\pip install -e ".[dev]" --quiet

Write-Host "`n[env]" -ForegroundColor Cyan
.\.venv\Scripts\python -c "import sys, torch, teul; print('python', sys.version.split()[0]); print('torch ', torch.__version__); print('teul  ', teul.__version__)"

Write-Host "`n[tests]" -ForegroundColor Cyan
.\.venv\Scripts\python -m pytest tests/ -q

Write-Host "`n[examples]" -ForegroundColor Cyan
.\.venv\Scripts\python examples/demo.py
.\.venv\Scripts\python examples/sim2real_walk.py

Write-Host "`n모두 통과했습니다." -ForegroundColor Green
