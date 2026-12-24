#!/usr/bin/env bash
# Check the GPU host before an evaluation runs: tools, image, idle GPUs, paths, disk space, the GPU lock tool, and that the
# container can write the cache directories under WORK_DIR.
#
#   CHECKPOINT_PATH=... MODEL_PATH=... SOURCE_EVAL=0 TP=1 IMAGE=... MOUNT=... ./preflight.sh
#
# Optional: GPUS (else TP idle GPUs are picked), GPUS_ALLOWED, WORK_DIR, AQ_GPU_LOCK and AQ_GPU_LOCK_SHA256 (the lock tool on
# this host must have that sha256). Exits 1 on the first blocking problem. Prints what it found otherwise.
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

[ -f "${CHECKPOINT_PATH:?set CHECKPOINT_PATH}/config.json" ] || aq_die "$CHECKPOINT_PATH has no config.json: the checkpoint to test is not there"
if [ "${SOURCE_EVAL:-0}" = 1 ]; then
  [ -f "${MODEL_PATH:?set MODEL_PATH}/config.json" ] || aq_die "$MODEL_PATH has no config.json: the source model to run once is not there"
fi
for p in "$CHECKPOINT_PATH" "${MODEL_PATH:-}" "${RESULTS_DIR:-}" "${AQ_REPO:-$PWD}"; do
  [ -z "$p" ] && continue
  # Every job container mounts MOUNT and shares the host's /dev/shm (docker run --ipc=host).
  case "$p" in "$MOUNT"/*|/dev/shm/*) ;; *) aq_die "$p is outside MOUNT=$MOUNT and /dev/shm, so the container cannot see it" ;; esac
done
free_gb="$(aq_need_space "${RESULTS_DIR:-$PWD}" 1000000000)"

lock="none (no GPU lock configured)"
if [ -n "${AQ_GPU_LOCK:-}" ]; then
  [ -x "$AQ_GPU_LOCK" ] || aq_die "the GPU lock tool $AQ_GPU_LOCK is not executable on this host"
  have="$("$AQ_GPU_LOCK" sha256)"
  [ -z "${AQ_GPU_LOCK_SHA256:-}" ] || [ "$have" = "$AQ_GPU_LOCK_SHA256" ] \
    || aq_die "the GPU lock tool on this host has sha256 $have, not $AQ_GPU_LOCK_SHA256: deploy gpu/aq-gpu-lock again"
  lock="$AQ_GPU_LOCK (sha256 ${have:0:12})"
fi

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
  done')" || aq_die "the container cannot write ${probe:-the cache directories}; set another WORK_DIR"
fi
gpus="${GPUS:-$(aq_pick_gpus "${TP:-1}")}"

echo "preflight ok"
echo "  image      : $IMAGE"
echo "  gpus       : $gpus"
echo "  python     : $py (min and check)"
echo "  checkpoint : $CHECKPOINT_PATH"
echo "  gpu lock   : $lock"
echo "  free space : ${free_gb} GB"
[ -z "$work" ] || echo "  work dir   : $work"
