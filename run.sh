#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 508 AI Evaluation Platform – Server Launcher
#
# Starts the FastAPI server with uvicorn.
# Run from the 508_eval_platform/ directory.
#
# Usage:
#   ./run.sh
#   bash run.sh
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

echo "=== 508 AI Evaluation Platform ==="
echo "Project root: ${PROJECT_ROOT}"

cd "${PROJECT_ROOT}"

# Activate a virtual environment if one exists
if [ -f "${PROJECT_ROOT}/venv/bin/activate" ]; then
    echo "Activating virtual environment …"
    source "${PROJECT_ROOT}/venv/bin/activate"
elif [ -f "${PROJECT_ROOT}/.venv/bin/activate" ]; then
    echo "Activating virtual environment (.venv) …"
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

# Default configuration (override via environment variables)
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

echo "Starting server on http://${HOST}:${PORT} …"
echo "Health check: http://localhost:${PORT}/api/health"
echo "UI:           http://localhost:${PORT}/"
echo ""

python -m uvicorn eval_ui.api:app \
    --host "${HOST}" \
    --port "${PORT}" \
    --reload
