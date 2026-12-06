#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

BACKEND_PID_FILE="/tmp/codemonk-backend.pid"
FRONTEND_PID_FILE="/tmp/codemonk-frontend.pid"
BACKEND_LOG="/tmp/codemonk-backend.log"
FRONTEND_LOG="/tmp/codemonk-frontend.log"

is_running() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_port_listeners() {
  local port="$1"
  local pids
  pids="$(lsof -ti :"$port" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "$pids" ]]; then
    echo "$pids" | xargs kill 2>/dev/null || true
    sleep 0.5
    pids="$(lsof -ti :"$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
      echo "$pids" | xargs kill -9 2>/dev/null || true
    fi
  fi
}

stop_service() {
  local name="$1"
  local pid_file="$2"
  local port="$3"

  if is_running "$pid_file"; then
    local pid
    pid="$(cat "$pid_file")"
    kill "$pid" 2>/dev/null || true
    for _ in {1..10}; do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.3
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pid_file"
  stop_port_listeners "$port"
  echo "$name stopped."
}

start_servers() {
  if [[ ! -x "$BACKEND_DIR/.venv/bin/uvicorn" ]]; then
    echo "Error: $BACKEND_DIR/.venv/bin/uvicorn not found. Create venv and install backend/requirements.txt first." >&2
    exit 1
  fi
  if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
    echo "Error: $FRONTEND_DIR/node_modules not found. Run 'npm install' inside frontend/ first." >&2
    exit 1
  fi

  if is_running "$BACKEND_PID_FILE" || lsof -ti :8000 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Backend already running on port 8000."
  else
    (
      cd "$BACKEND_DIR"
      nohup "$BACKEND_DIR/.venv/bin/uvicorn" main:app --host :: --port 8000 >"$BACKEND_LOG" 2>&1 &
      echo $! >"$BACKEND_PID_FILE"
    )
    echo "Starting backend on http://localhost:8000 (log: $BACKEND_LOG)..."
  fi

  if is_running "$FRONTEND_PID_FILE" || lsof -ti :5173 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Frontend already running on port 5173."
  else
    (
      cd "$FRONTEND_DIR"
      nohup npm run dev -- --port 5173 >"$FRONTEND_LOG" 2>&1 &
      echo $! >"$FRONTEND_PID_FILE"
    )
    echo "Starting frontend on http://localhost:5173 (log: $FRONTEND_LOG)..."
  fi

  for _ in {1..30}; do
    if curl -sf http://localhost:8000/health >/dev/null 2>&1 && lsof -ti :5173 -sTCP:LISTEN >/dev/null 2>&1; then
      echo "Both servers are up:"
      echo "  Frontend: http://localhost:5173"
      echo "  Backend:  http://localhost:8000"
      return 0
    fi
    sleep 0.5
  done

  echo "Warning: Servers started in background, but health check timed out. Check $BACKEND_LOG and $FRONTEND_LOG." >&2
  return 1
}

stop_servers() {
  stop_service "Frontend" "$FRONTEND_PID_FILE" 5173
  stop_service "Backend" "$BACKEND_PID_FILE" 8000
}

status_servers() {
  if lsof -ti :8000 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Backend:  RUNNING (http://localhost:8000)"
  else
    echo "Backend:  STOPPED"
  fi
  if lsof -ti :5173 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Frontend: RUNNING (http://localhost:5173)"
  else
    echo "Frontend: STOPPED"
  fi
}

case "${1:-}" in
  start)
    start_servers
    ;;
  stop)
    stop_servers
    ;;
  restart)
    stop_servers
    start_servers
    ;;
  status)
    status_servers
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status}" >&2
    exit 1
    ;;
esac
