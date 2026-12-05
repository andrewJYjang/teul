#!/usr/bin/env bash
# macOS/Linux: 격리 환경에서 Teul 설치·테스트·예제까지 한 번에 확인
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip --quiet
./.venv/bin/pip install -e ".[dev]" --quiet

echo -e "\n[env]"
./.venv/bin/python -c "import sys, torch, teul; print('python', sys.version.split()[0]); print('torch ', torch.__version__); print('teul  ', teul.__version__)"

echo -e "\n[tests]"
./.venv/bin/python -m pytest tests/ -q

echo -e "\n[examples]"
./.venv/bin/python examples/demo.py
./.venv/bin/python examples/sim2real_walk.py

echo -e "\n모두 통과했습니다."
