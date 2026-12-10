#!/usr/bin/env bash
# Serve a checkpoint with sglang and score it on GSM8K (sglang.test.few_shot_gsm8k).
#
#   MODEL_PATH=... TP=8 IMAGE=... MOUNT=... RESULTS_DIR=... ./run_gsm8k.sh
#
# Optional: GPUS (else TP idle GPUs are picked), PORT (30000), SGLANG_ARGS (extra server flags),
# NUM_QUESTIONS (200: the first 200 test questions, gsm8k-200), NUM_SHOTS (5), PARALLEL (128), MAX_NEW_TOKENS (512),
# SERVER_TIMEOUT seconds (3600). Writes server.log, gsm8k.log and conditions.json to RESULTS_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

: "${MODEL_PATH:?set MODEL_PATH}" "${TP:?set TP}" "${RESULTS_DIR:?set RESULTS_DIR}"
PORT="${PORT:-30000}"
NUM_QUESTIONS="${NUM_QUESTIONS:-200}"
NUM_SHOTS="${NUM_SHOTS:-5}"
PARALLEL="${PARALLEL:-128}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-3600}"
mkdir -p "$RESULTS_DIR"
# The server shares the host network: a server already on PORT would pass the health check below and
# get the questions. Checked before the trap is set, so that refusing never removes a running eval.
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  aq_die "port $PORT is already in use on this host; set PORT to a free port"
fi
[ -z "${GPUS:-}" ] || aq_need_idle "$GPUS"
gpus="${GPUS:-$(aq_pick_gpus "$TP")}"
name="aq-gsm8k-$PORT"

cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "== gsm8k: $MODEL_PATH on GPUs $gpus (TP $TP), port $PORT =="
# shellcheck disable=SC2086
AQ_DOCKER_NAME="$name" AQ_DOCKER_DETACH=1 aq_docker "$gpus" \
  python3 -m sglang.launch_server --model-path "$MODEL_PATH" --tp "$TP" --port "$PORT" --host 127.0.0.1 \
  --trust-remote-code ${SGLANG_ARGS:-} >/dev/null

waited=0
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
    docker logs "$name" > "$RESULTS_DIR/server.log" 2>&1 || true
    aq_die "server exited during startup; see $RESULTS_DIR/server.log"
  fi
  [ "$waited" -lt "$SERVER_TIMEOUT" ] || { docker logs "$name" > "$RESULTS_DIR/server.log" 2>&1; aq_die "server not healthy after ${SERVER_TIMEOUT}s"; }
  sleep 10; waited=$((waited + 10))
done
echo "server healthy after ${waited}s"

docker exec "$name" python3 -m sglang.test.few_shot_gsm8k --num-questions "$NUM_QUESTIONS" --num-shots "$NUM_SHOTS" \
  --parallel "$PARALLEL" --max-new-tokens "$MAX_NEW_TOKENS" --port "$PORT" 2>&1 | tee "$RESULTS_DIR/gsm8k.log"
docker logs "$name" > "$RESULTS_DIR/server.log" 2>&1 || true
sglang_version="$(docker exec "$name" python3 -c 'import sglang; print(sglang.__version__)' 2>/dev/null || echo unknown)"

python3 - "$RESULTS_DIR/conditions.json" <<EOF
import json, sys
json.dump({"tp": int("$TP"), "gpus": "$gpus", "image": "$IMAGE", "sglang_version": "$sglang_version",
           "server_args": "${SGLANG_ARGS:-}", "num_questions": int("$NUM_QUESTIONS"), "shots": int("$NUM_SHOTS"),
           "parallel": int("$PARALLEL"), "max_new_tokens": int("$MAX_NEW_TOKENS"), "startup_seconds": $waited},
          open(sys.argv[1], "w"), indent=2)
EOF
echo "results in $RESULTS_DIR"
