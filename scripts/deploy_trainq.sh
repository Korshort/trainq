#!/usr/bin/env bash
# Deploy the trainq queue system to a GPU server and (re)start the daemon.
# Running jobs are not touched — after restart the server re-tracks them by PID.
#
# Usage:
#   bash scripts/deploy_trainq.sh <host> [remote_user] [remote_dir]
#   bash scripts/deploy_trainq.sh gpu-server-01
#   bash scripts/deploy_trainq.sh gpu-server-01 alice /home/alice/trainq
#
# Requires: ssh access to <host>, and python3 + sudo (apt) on the remote.

set -euo pipefail

HOST="${1:?Usage: deploy_trainq.sh <host> [remote_user] [remote_dir]}"
REMOTE_USER="${2:-$(ssh "${HOST}" whoami)}"
REMOTE_DIR="${3:-/home/${REMOTE_USER}/trainq}"
VENV="${REMOTE_DIR}/.venv"

echo "=== Deploying trainq to ${HOST}:${REMOTE_DIR} (user: ${REMOTE_USER}) ==="

# 1) create the remote directory + rsync the source (package + packaging files)
ssh "${HOST}" "mkdir -p ${REMOTE_DIR}"
rsync -avz --delete --exclude='__pycache__' --exclude='*.pyc' \
    trainq/ "${HOST}:${REMOTE_DIR}/trainq/"
rsync -avz pyproject.toml README.md "${HOST}:${REMOTE_DIR}/"

# 2) remote: check redis + venv + install + (re)start the daemon
ssh "${HOST}" REMOTE_DIR="${REMOTE_DIR}" VENV="${VENV}" bash -s <<'REMOTE'
set -euo pipefail

# --- Install / start Redis ---
if ! command -v redis-server &>/dev/null; then
    echo "Installing redis-server..."
    sudo apt-get update -qq && sudo apt-get install -y -qq redis-server
fi
if ! redis-cli ping &>/dev/null; then
    echo "Starting redis-server..."
    sudo systemctl start redis-server 2>/dev/null || redis-server --daemonize yes
fi
echo "Redis: $(redis-cli ping)"

# --- venv + install (creates the trainq console command) ---
cd "${REMOTE_DIR}"
[ -d "${VENV}" ] || python3 -m venv "${VENV}"
source "${VENV}/bin/activate"
pip install -q -e . || pip install -q "redis>=5.0"

# --- Install a CLI wrapper (so any user can run trainq) ---
sudo tee /usr/local/bin/trainq >/dev/null <<WRAP
#!/bin/bash
source ${VENV}/bin/activate
exec python -m trainq.client "\$@"
WRAP
sudo chmod +x /usr/local/bin/trainq
echo "CLI wrapper: /usr/local/bin/trainq"

# --- Stop only the existing daemon (jobs are not touched) ---
EXISTING=$(pgrep -f 'python.*trainq\.server' || true)
if [ -n "${EXISTING}" ]; then
    echo "Stopping existing trainq server (PID: ${EXISTING})..."
    echo "  (running jobs are NOT affected)"
    kill ${EXISTING}; sleep 1; kill -9 ${EXISTING} 2>/dev/null || true
fi

# --- Restart the daemon (running jobs are re-tracked by PID) ---
cd "${REMOTE_DIR}"
nohup "${VENV}/bin/python" -m trainq.server >> trainq_server.log 2>&1 &
sleep 1
NEW_PID=$(pgrep -f 'python.*trainq\.server' | head -1 || true)
if [ -n "${NEW_PID}" ]; then
    echo "trainq server started (PID: ${NEW_PID})"
    echo "Log: ${REMOTE_DIR}/trainq_server.log"
else
    echo "ERROR: trainq server failed to start. Check ${REMOTE_DIR}/trainq_server.log" >&2
    exit 1
fi
REMOTE

echo ""
echo "=== Deploy complete ==="
