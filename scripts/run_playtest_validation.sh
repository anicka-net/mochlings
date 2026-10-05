#!/usr/bin/env bash
set -e

mkdir -p saves
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99 || true
fuser -k 8765/tcp 2>/dev/null || true
pkill -f "mochi.terrarium.cli" 2>/dev/null || true

echo "[+] Starting Xvfb on display :99..."
Xvfb :99 -screen 0 1280x800x24 &
XVFB_PID=$!
sleep 1

cleanup() {
    echo "[*] Cleaning up processes..."
    kill $SERVER_PID 2>/dev/null || true
    kill $XVFB_PID 2>/dev/null || true
    rm -f /tmp/.X99-lock /tmp/.X11-unix/X99 || true
}
trap cleanup EXIT

echo "[+] Starting headless Python terrarium server..."
python3 -m mochi.terrarium.cli --headless --port 8765 > saves/playtest_server.log 2>&1 &
SERVER_PID=$!

echo "[*] Waiting for server port 8765 to open..."
for i in {1..40}; do
    if nc -z 127.0.0.1 8765 2>/dev/null; then
        echo "[+] Server is listening on 127.0.0.1:8765!"
        break
    fi
    sleep 0.5
done
sleep 1

echo "[+] Running Godot in-engine playtest validator..."
DISPLAY=:99 godot --path terrarium -s res://scripts/playtest_validator.gd
echo "[+] Godot validator finished successfully."
