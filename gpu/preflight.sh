#!/usr/bin/env bash
# Check the GPU host before a job runs: tools, image, idle GPUs, paths, disk space, and that the
# container can write the cache directories under WORK_DIR.
#
#   MODEL_PATH=... OUTPUT_PATH=... NEED_BYTES=... GPUS_NEEDED=1 IMAGE=... MOUNT=... ./preflight.sh
#
# Exits 1 on the first blocking problem. Prints what it found otherwise.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
. "$HERE/common.sh"

for tool in docker rocm-smi python3 df; do
  command -v "$tool" >/dev/null || aq_die "$tool is not installed"
done
py="$(aq_python)"
[ -n "${IMAGE:-}" ] || aq_die "set IMAGE"
docker image inspect "$IMAGE" >/dev/null 2>&1 || aq_die "image $IMAGE is not on this host (docker pull it first)"
[ -n "${MOUNT:-}" ] || aq_die "set MOUNT to the host directory the container sees"
[ -z "${GPUS:-}" ] || aq_need_idle "$GPUS"

if [ "${PIPELINE:-}" = eval ]; then
  # An accuracy test reads the checkpoint at OUTPUT_PATH, and the source model when SOURCE_EVAL=1 runs it too.
  [ -f "${OUTPUT_PATH:?set OUTPUT_PATH}/config.json" ] || aq_die "$OUTPUT_PATH has no config.json: the checkpoint to test is not there"
  if [ "${SOURCE_EVAL:-0}" = 1 ]; then
    [ -f "${MODEL_PATH:?set MODEL_PATH}/config.json" ] || aq_die "$MODEL_PATH has no config.json: the source model to run once is not there"
  fi
elif [ "${PIPELINE:-}" != existing ]; then
  [ -f "${MODEL_PATH:?set MODEL_PATH}/config.json" ] || aq_die "$MODEL_PATH has no config.json"
fi
[ "${PIPELINE:-}" = eval ] || aq_need_absent "${OUTPUT_PATH:?set OUTPUT_PATH}"
for p in "${MODEL_PATH:-}" "$OUTPUT_PATH" "${REFERENCE_PATH:-}" "${AQ_REPO:-$PWD}"; do
  [ -z "$p" ] && continue
  # Every job container mounts MOUNT and shares the host's /dev/shm (docker run --ipc=host).
  case "$p" in "$MOUNT"/*|/dev/shm/*) ;; *) aq_die "$p is outside MOUNT=$MOUNT and /dev/shm, so the container cannot see it" ;; esac
done
need=$(( ${NEED_BYTES:-0} * 11 / 10 ))
[ "${PIPELINE:-}" != eval ] || need=0
free_gb="$(aq_need_space "$(dirname "$OUTPUT_PATH")" "$need")"
for var in TMPDIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR; do
  [ -n "${!var:-}" ] || aq_warn "$var is not set: caches go to the container's default location"
done
work=""
if [ -n "${WORK_DIR:-}" ]; then
  work="$WORK_DIR ($(aq_need_space "$WORK_DIR" 0) GB free)"
  # The container can run as another user than this shell (root squash on NFS), so write from inside it.
  probe="$(aq_docker "" sh -c 'for d in "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"; do
    [ -n "$d" ] || continue
    f="$d/.aq-probe.$$"
    { mkdir -p "$d" && : > "$f" && mv -f "$f" "$f.moved" && rm -f "$f.moved"; } 2>/dev/null || { echo "$d"; exit 1; }
  done')" || aq_die "the container cannot write ${probe:-the cache directories}; pass another --work-dir to generate or set WORK_DIR"
fi
gpus="${GPUS:-$(aq_pick_gpus "${GPUS_NEEDED:-1}")}"
versions=""
case "${PIPELINE:-}" in
  quark_*)
    # amd-quark has to import with the image's torch (0.11.2 does not on torch 2.12).
    versions="$(aq_docker "" python3 -c 'import quark, torch; print("amd-quark", quark.__version__, "torch", torch.__version__)' 2>&1)" \
      || aq_die "amd-quark does not import in $IMAGE: $versions"
    if [ "$PIPELINE" = quark_ptq ]; then
      # quark-cli imports all its subcommands when it starts, the ONNX ones too: without amd-quark's
      # cli extra (docker/quark.Dockerfile) it stops at `import onnxruntime`.
      cli="$(aq_docker "" quark-cli torch-llm-ptq --help 2>&1)" \
        || aq_die "quark-cli does not start in $IMAGE: $(printf '%s\n' "$cli" | grep . | tail -n 1)"
    fi
    ;;
esac

echo "preflight ok"
echo "  image      : $IMAGE${versions:+ ($versions)}"
echo "  gpus       : $gpus"
echo "  python     : $py (min and check)"
echo "  model      : ${MODEL_PATH:-}"
echo "  output     : $OUTPUT_PATH (${free_gb} GB free, need $(( ${NEED_BYTES:-0} / 1000000000 )) GB)"
[ -z "$work" ] || echo "  work dir   : $work"
