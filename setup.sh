#!/usr/bin/env bash
# Event Horizon — 1-Command Linux Setup, Build & Launcher
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SKIP_BUILD=0
NO_SHORTCUT=0
NO_LAUNCH=0

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --no-shortcut) NO_SHORTCUT=1 ;;
    --no-launch) NO_LAUNCH=1 ;;
    *) echo "Unknown option: $arg (supported: --skip-build, --no-shortcut, --no-launch)"; exit 2 ;;
  esac
done

APP_BIN="$ROOT/target/release/event-horizon"
DAEMON_BIN="$ROOT/target/release/ehd"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "Building Event Horizon for Linux (release)..."
  cargo build --release -p ehd -p eh-app -p eh-cli
fi

if [[ ! -x "$APP_BIN" ]]; then
  echo "Error: could not find $APP_BIN. Run without --skip-build to compile first." >&2
  exit 1
fi

# Helpful Linux desktop readiness hints
if command -v gsettings >/dev/null 2>&1; then
  A11Y="$(gsettings get org.gnome.desktop.interface toolkit-accessibility 2>/dev/null || echo false)"
  if [[ "$A11Y" != "true" ]]; then
    echo "Tip: Enable GNOME accessibility for rich #1..#N DOM snapshots:"
    echo "  gsettings set org.gnome.desktop.interface toolkit-accessibility true"
  fi
fi

if [[ "$NO_SHORTCUT" -eq 0 ]]; then
  APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  mkdir -p "$APP_DIR"
  DESKTOP_FILE="$APP_DIR/event-horizon.desktop"
  cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Event Horizon
Comment=Local Voice, Multi-Model & ACP Desktop Control
Exec=$APP_BIN
Path=$ROOT
Terminal=false
Categories=Utility;Accessibility;
StartupNotify=false
EOF
  echo "Installed desktop shortcut: $DESKTOP_FILE"
fi

if [[ "$NO_LAUNCH" -eq 0 ]]; then
  LOG_FILE="${XDG_RUNTIME_DIR:-/tmp}/event-horizon-app.log"
  echo "Launching Event Horizon (log: $LOG_FILE)..."
  echo "  Ctrl+Shift+Space : Focus / show Floating Command Bar"
  echo "  Alt+Shift+Space  : Toggle Microphone Listening"
  echo "  Esc x 2          : Instant Emergency Stop"
  if command -v setsid >/dev/null 2>&1; then
    setsid "$APP_BIN" >"$LOG_FILE" 2>&1 </dev/null &
  else
    nohup "$APP_BIN" >"$LOG_FILE" 2>&1 </dev/null &
  fi
  APP_PID=$!
  sleep 1.2
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    echo "Event Horizon exited unexpectedly (pid $APP_PID). Log output:" >&2
    cat "$LOG_FILE" >&2 || true
    exit 1
  fi
  echo "Event Horizon is running (pid $APP_PID)."
fi
