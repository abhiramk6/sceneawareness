#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/.env"
  set +a
fi
JETSON_HOST_PRIMARY="${JETSON_HOST_PRIMARY:-}"
JETSON_HOST_FALLBACK="${JETSON_HOST_FALLBACK:-}"
JETSON_USER="${JETSON_USER:-${USER}}"
JETSON_REMOTE_DIR="${JETSON_REMOTE_DIR:-/home/${JETSON_USER}/sceneawareness-camera}"
JETSON_PYTHON="${JETSON_PYTHON:-/usr/bin/python3}"
SERVER_PORT="${SERVER_PORT:-8000}"
SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video2}"
CAPTURE_WIDTH="${CAPTURE_WIDTH:-640}"
CAPTURE_HEIGHT="${CAPTURE_HEIGHT:-480}"
CAPTURE_INTERVAL="${CAPTURE_INTERVAL:-6.0}"
JPEG_QUALITY="${JPEG_QUALITY:-5}"
AUDIO_DEVICE="${AUDIO_DEVICE:-plughw:CARD=UC02,DEV=0}"
BUILTIN_AUDIO_DEVICE="${BUILTIN_AUDIO_DEVICE:-plughw:CARD=tegrasndt210ref,DEV=0}"
AUDIO_MIXER_CARD="${AUDIO_MIXER_CARD:-UC02}"
AUDIO_MIXER_CONTROL="${AUDIO_MIXER_CONTROL:-PCM}"
AUDIO_VOLUME="${AUDIO_VOLUME:-100%}"
AUDIO_POLL_INTERVAL="${AUDIO_POLL_INTERVAL:-1.0}"
AUDIO_RETRY_INTERVAL="${AUDIO_RETRY_INTERVAL:-5.0}"
AUDIO_LOCK="${AUDIO_LOCK:-/tmp/sceneawareness-audio-output.lock}"
DEPTH_WIDTH="${DEPTH_WIDTH:-640}"
DEPTH_HEIGHT="${DEPTH_HEIGHT:-480}"
DEPTH_FPS="${DEPTH_FPS:-30}"
DEPTH_WARN_METERS="${DEPTH_WARN_METERS:-0.9}"
DEPTH_CLEAR_METERS="${DEPTH_CLEAR_METERS:-1.2}"
DEPTH_ROI_TOP="${DEPTH_ROI_TOP:-0.25}"
DEPTH_ROI_BOTTOM="${DEPTH_ROI_BOTTOM:-0.80}"
DEPTH_ROI_LEFT="${DEPTH_ROI_LEFT:-0.35}"
DEPTH_ROI_RIGHT="${DEPTH_ROI_RIGHT:-0.65}"
DEPTH_MIN_VALID_PIXELS="${DEPTH_MIN_VALID_PIXELS:-500}"
DEPTH_NEAR_RATIO="${DEPTH_NEAR_RATIO:-0.04}"
DEPTH_CLEAR_RATIO="${DEPTH_CLEAR_RATIO:-0.02}"
DEPTH_CONFIRM_FRAMES="${DEPTH_CONFIRM_FRAMES:-3}"
DEPTH_CLEAR_FRAMES="${DEPTH_CLEAR_FRAMES:-5}"
DEPTH_ALERT_INTERVAL="${DEPTH_ALERT_INTERVAL:-5.0}"
DEPTH_REPORT_INTERVAL="${DEPTH_REPORT_INTERVAL:-5.0}"
DEPTH_AUDIO_LOCK="${DEPTH_AUDIO_LOCK:-${AUDIO_LOCK}}"
JETSON_DEPTH_PACKAGE_VERSION="${JETSON_DEPTH_PACKAGE_VERSION:-2.55.1.6486}"

JETSON_HOST="${JETSON_HOST_PRIMARY}"
TARGET="${JETSON_USER}@${JETSON_HOST}"
LOCAL_URL="http://127.0.0.1:${SERVER_PORT}"
CONTROL_PATH="/tmp/sceneawareness-ssh-${UID}-$$.sock"
REMOTE_INSTALLER="${TMPDIR:-/tmp}/sceneawareness-jetson-install-${UID}.sh"
SSH_OPTS=(
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=8
  -o ControlMaster=auto
  -o ControlPersist=90
  -o "ControlPath=${CONTROL_PATH}"
)

cleanup() {
  ssh "${SSH_OPTS[@]}" -O exit "$TARGET" >/dev/null 2>&1 || true
}
trap cleanup EXIT

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

[[ "$(uname -s)" == "Darwin" ]] || fail "Run this file on the Mac that hosts the Scene Understanding app."
[[ -n "$JETSON_HOST_PRIMARY" ]] || fail "Set JETSON_HOST_PRIMARY in .env (copy .env.example and add the Nano's current address)."
[[ -x "${PROJECT_DIR}/run.sh" ]] || fail "run.sh was not found beside this file."
[[ -f "${PROJECT_DIR}/device/jetson/jetson_camera_sender.py" ]] || fail "Jetson sender source is missing."
[[ -f "${PROJECT_DIR}/device/jetson/sceneawareness-camera.service" ]] || fail "Jetson systemd unit is missing."
[[ -f "${PROJECT_DIR}/device/jetson/depth_obstacle_monitor.py" ]] || fail "Jetson depth monitor source is missing."
[[ -f "${PROJECT_DIR}/device/jetson/sceneawareness-depth-monitor.service" ]] || fail "Jetson depth monitor unit is missing."

printf 'Checking SSH access to primary Jetson address %s. Enter the Jetson password if prompted.\n' "$TARGET"
if ! ssh "${SSH_OPTS[@]}" "$TARGET" true; then
  [[ -n "$JETSON_HOST_FALLBACK" ]] || fail "Primary address is unavailable and JETSON_HOST_FALLBACK is not configured."
  JETSON_HOST="$JETSON_HOST_FALLBACK"
  TARGET="${JETSON_USER}@${JETSON_HOST}"
  printf 'Primary address was unavailable; trying fallback %s.\n' "$TARGET"
  ssh "${SSH_OPTS[@]}" "$TARGET" true || fail "Could not reach either Jetson address (${JETSON_HOST_PRIMARY}, ${JETSON_HOST_FALLBACK}). Check the network and device power."
fi

route_info="$(route -n get "$JETSON_HOST" 2>/dev/null || true)"
network_interface="$(printf '%s\n' "$route_info" | awk '$1 == "interface:" { print $2; exit }')"
[[ -n "$network_interface" ]] || fail "Could not find the network interface used to reach the Jetson."
server_ip="$(ipconfig getifaddr "$network_interface" 2>/dev/null || true)"
[[ -n "$server_ip" ]] || fail "Could not determine the Mac's IPv4 address on ${network_interface}."
SERVER_URL="http://${server_ip}:${SERVER_PORT}"
printf 'The Jetson will use the laptop server at %s.\n' "$SERVER_URL"

api_has_audio_routes() {
  curl -fsS --max-time 2 "${LOCAL_URL}/openapi.json" 2>/dev/null | grep -q '"/api/audio/next"'
}

if ! api_has_audio_routes; then
  # Replace an older instance of this project so the audio endpoints are loaded.
  old_pids="$(pgrep -f '[u]vicorn smart_glasses.main:app' || true)"
  if [[ -n "$old_pids" ]]; then
    while IFS= read -r pid; do
      [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done <<< "$old_pids"
    sleep 1
  fi

  mkdir -p "${PROJECT_DIR}/smart_glasses/logs"
  printf 'Starting the laptop app server...\n'
  (cd "$PROJECT_DIR" && SERVER_HOST="$SERVER_HOST" SERVER_PORT="$SERVER_PORT" nohup ./run.sh >> smart_glasses/logs/server.log 2>&1 </dev/null &)
  server_ready=false
  for ((attempt = 1; attempt <= 90; attempt++)); do
    if api_has_audio_routes; then
      server_ready=true
      break
    fi
    sleep 1
  done
  [[ "$server_ready" == true ]] || {
    tail -40 "${PROJECT_DIR}/smart_glasses/logs/server.log" >&2 || true
    fail "The laptop app server did not become ready."
  }
fi

printf 'Copying the camera and headphone worker to the Jetson...\n'
CAMERA_ENV="${TMPDIR:-/tmp}/sceneawareness-camera-env-${UID}-$$"
DEPTH_ENV="${TMPDIR:-/tmp}/sceneawareness-depth-env-${UID}-$$"
CAMERA_UNIT="${TMPDIR:-/tmp}/sceneawareness-camera-unit-${UID}-$$"
DEPTH_UNIT="${TMPDIR:-/tmp}/sceneawareness-depth-unit-${UID}-$$"
write_env() {
  local path="$1" key value
  shift
  : > "$path"
  while (($#)); do
    key="$1"; value="$2"; shift 2
    printf '%s=%q\n' "$key" "$value" >> "$path"
  done
}
write_env "$CAMERA_ENV" \
  SCENE_SERVER_URL "$SERVER_URL" CAMERA_DEVICE "$CAMERA_DEVICE" CAPTURE_WIDTH "$CAPTURE_WIDTH" \
  CAPTURE_HEIGHT "$CAPTURE_HEIGHT" CAPTURE_INTERVAL "$CAPTURE_INTERVAL" JPEG_QUALITY "$JPEG_QUALITY" \
  AUDIO_DEVICE "$AUDIO_DEVICE" AUDIO_MIXER_CARD "$AUDIO_MIXER_CARD" AUDIO_MIXER_CONTROL "$AUDIO_MIXER_CONTROL" \
  AUDIO_VOLUME "$AUDIO_VOLUME" AUDIO_POLL_INTERVAL "$AUDIO_POLL_INTERVAL" AUDIO_RETRY_INTERVAL "$AUDIO_RETRY_INTERVAL" AUDIO_LOCK "$AUDIO_LOCK"
write_env "$DEPTH_ENV" \
  AUDIO_DEVICE "$AUDIO_DEVICE" BUILTIN_AUDIO_DEVICE "$BUILTIN_AUDIO_DEVICE" DEPTH_AUDIO_LOCK "$DEPTH_AUDIO_LOCK" \
  DEPTH_WIDTH "$DEPTH_WIDTH" DEPTH_HEIGHT "$DEPTH_HEIGHT" DEPTH_FPS "$DEPTH_FPS" \
  DEPTH_WARN_METERS "$DEPTH_WARN_METERS" DEPTH_CLEAR_METERS "$DEPTH_CLEAR_METERS" \
  DEPTH_ROI_TOP "$DEPTH_ROI_TOP" DEPTH_ROI_BOTTOM "$DEPTH_ROI_BOTTOM" DEPTH_ROI_LEFT "$DEPTH_ROI_LEFT" DEPTH_ROI_RIGHT "$DEPTH_ROI_RIGHT" \
  DEPTH_MIN_VALID_PIXELS "$DEPTH_MIN_VALID_PIXELS" DEPTH_NEAR_RATIO "$DEPTH_NEAR_RATIO" DEPTH_CLEAR_RATIO "$DEPTH_CLEAR_RATIO" \
  DEPTH_CONFIRM_FRAMES "$DEPTH_CONFIRM_FRAMES" DEPTH_CLEAR_FRAMES "$DEPTH_CLEAR_FRAMES" \
  DEPTH_ALERT_INTERVAL "$DEPTH_ALERT_INTERVAL" DEPTH_REPORT_INTERVAL "$DEPTH_REPORT_INTERVAL"
sed -e "s|__JETSON_USER__|${JETSON_USER}|g" -e "s|__JETSON_REMOTE_DIR__|${JETSON_REMOTE_DIR}|g" -e "s|__JETSON_PYTHON__|${JETSON_PYTHON}|g" \
  "${PROJECT_DIR}/device/jetson/sceneawareness-camera.service" > "$CAMERA_UNIT"
sed -e "s|__JETSON_USER__|${JETSON_USER}|g" -e "s|__JETSON_REMOTE_DIR__|${JETSON_REMOTE_DIR}|g" -e "s|__JETSON_PYTHON__|${JETSON_PYTHON}|g" \
  "${PROJECT_DIR}/device/jetson/sceneawareness-depth-monitor.service" > "$DEPTH_UNIT"
cat > "$REMOTE_INSTALLER" <<REMOTE_INSTALL
#!/usr/bin/env bash
set -Eeuo pipefail
systemctl stop sceneawareness-camera 2>/dev/null || true
install -d -m 755 '${JETSON_REMOTE_DIR}'
install -m 755 /tmp/jetson_camera_sender.py '${JETSON_REMOTE_DIR}/jetson_camera_sender.py'
install -m 755 /tmp/depth_obstacle_monitor.py '${JETSON_REMOTE_DIR}/depth_obstacle_monitor.py'
install -m 644 /tmp/sceneawareness-camera-unit-${UID}-$$ /etc/systemd/system/sceneawareness-camera.service
install -m 644 /tmp/sceneawareness-depth-unit-${UID}-$$ /etc/systemd/system/sceneawareness-depth-monitor.service
install -m 644 /tmp/sceneawareness-camera-env-${UID}-$$ /etc/default/sceneawareness-camera
install -m 644 /tmp/sceneawareness-depth-env-${UID}-$$ /etc/default/sceneawareness-depth-monitor
chown -R '${JETSON_USER}':'${JETSON_USER}' '${JETSON_REMOTE_DIR}'
if ! runuser -u '${JETSON_USER}' -- env HOME='$(dirname "${JETSON_REMOTE_DIR}")' '${JETSON_PYTHON}' -c 'import pyrealsense2' >/dev/null 2>&1; then
  if ! command -v pip3 >/dev/null 2>&1; then apt-get update; apt-get install -y python3-pip; fi
  runuser -u '${JETSON_USER}' -- env HOME='$(dirname "${JETSON_REMOTE_DIR}")' '${JETSON_PYTHON}' -m pip install --user --no-cache-dir pyrealsense2==${JETSON_DEPTH_PACKAGE_VERSION}
fi
if ! command -v espeak-ng >/dev/null 2>&1; then apt-get update; apt-get install -y espeak-ng; fi
systemctl daemon-reload
systemctl enable sceneawareness-camera
systemctl start sceneawareness-camera
systemctl enable sceneawareness-depth-monitor
systemctl restart sceneawareness-depth-monitor
systemctl is-active sceneawareness-camera sceneawareness-depth-monitor
REMOTE_INSTALL

scp "${SSH_OPTS[@]}" \
  "${PROJECT_DIR}/device/jetson/jetson_camera_sender.py" \
  "${PROJECT_DIR}/device/jetson/depth_obstacle_monitor.py" \
  "${PROJECT_DIR}/device/jetson/sceneawareness-camera.service" \
  "${PROJECT_DIR}/device/jetson/sceneawareness-depth-monitor.service" \
  "$CAMERA_UNIT" "$DEPTH_UNIT" "$CAMERA_ENV" "$DEPTH_ENV" \
  "$REMOTE_INSTALLER" \
  "${TARGET}:/tmp/"
printf 'Installing and starting the complete Jetson service. Enter the Jetson sudo password if prompted.\n'
ssh -tt "${SSH_OPTS[@]}" "$TARGET" "sudo -v && sudo bash /tmp/$(basename "$REMOTE_INSTALLER")"

open -a "Google Chrome" "${LOCAL_URL}/"
printf '\nStarted. Chrome is opening %s\n' "$LOCAL_URL"
printf 'The Jetson sends one frame every six seconds, polls for answer audio, and runs a local D455 near-path warning.\n'
printf 'Check service logs on the Jetson with: sudo journalctl -u sceneawareness-camera -f\n'
rm -f "$CAMERA_ENV" "$DEPTH_ENV" "$CAMERA_UNIT" "$DEPTH_UNIT" "$REMOTE_INSTALLER"
