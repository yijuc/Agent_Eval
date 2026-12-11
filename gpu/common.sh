# Shared helpers for the GPU-host scripts. Source it; do not run it.
# Nothing here stores credentials: HF_TOKEN is passed to containers by name only.

aq_die() { echo "error: $*" >&2; exit 1; }
aq_warn() { echo "warning: $*" >&2; }

# Idle GPU ids (use 0% and VRAM <= 5%), highest first, one per line. With GPUS_ALLOWED set to
# comma-separated ids only those count, so no step picks a GPU outside them.
aq_idle_gpus() {
  rocm-smi --showuse --showmemuse --json 2>/dev/null | python3 -c '
import json, re, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit()
allowed = set(int(x) for x in re.findall(r"\d+", sys.argv[1])) if sys.argv[1].strip() else None
def num(info, keys):
    for k, v in info.items():
        if any(s in k for s in keys):
            m = re.search(r"[-+]?\d+", str(v))
            return int(m.group()) if m else 999
    return 999
idle = []
for card, info in data.items():
    m = re.search(r"\d+", card)
    if m and (allowed is None or int(m.group()) in allowed) and num(info, ["GPU use"]) == 0 \
            and num(info, ["VRAM", "Memory Allocated"]) <= 5:
        idle.append(int(m.group()))
for gid in sorted(idle, reverse=True):
    print(gid)
' "${GPUS_ALLOWED:-}"
}

# aq_need_idle IDS: every GPU in the comma-separated IDS is idle and, with GPUS_ALLOWED set, one of
# those, or stop. A shared host's busy GPU belongs to someone else's job; AQ_ALLOW_BUSY_GPUS=1 skips
# the idle check but not GPUS_ALLOWED.
aq_need_idle() {
  local idle gpu allowed="${GPUS_ALLOWED:-}"
  allowed=",${allowed// /},"
  for gpu in ${1//,/ }; do
    if [ -n "${GPUS_ALLOWED:-}" ]; then
      case "$allowed" in
        *",$gpu,"*) ;;
        *) aq_die "GPU $gpu is not one of GPUS_ALLOWED ($GPUS_ALLOWED)" ;;
      esac
    fi
  done
  [ -z "${AQ_ALLOW_BUSY_GPUS:-}" ] || return 0
  idle=",$(aq_idle_gpus | paste -sd, -),"
  for gpu in ${1//,/ }; do
    case "$idle" in
      *",$gpu,"*) ;;
      *) aq_die "GPU $gpu is not idle (use above 0% or VRAM above 5%); choose idle GPUs from rocm-smi --showuse --showmemuse" ;;
    esac
  done
}

# Comma-separated list of N idle GPUs (among GPUS_ALLOWED when set), or fail. Assign the result on a
# line of its own: set -e does not stop on a failed command substitution inside another command.
aq_pick_gpus() {
  local n="$1" ids
  ids="$(aq_idle_gpus | head -n "$n" | sort -n | paste -sd, -)"
  local got
  got="$(echo "$ids" | tr ',' '\n' | grep -c . || true)"
  [ "$got" -ge "$n" ] || aq_die "need $n idle GPU(s)${GPUS_ALLOWED:+ among GPUS_ALLOWED=$GPUS_ALLOWED}, found $got (${ids:-none}); wait until enough GPUs are idle"
  echo "$ids"
}

aq_need_absent() { [ ! -e "$1" ] || aq_die "$1 exists; refusing to overwrite"; }

# The version of the Python at $1, or "not runnable".
aq_python_version() {
  local v
  v="$("$1" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" || true
  echo "${v:-not runnable}"
}

# The host interpreter for the job's own Python scripts, Python 3.10 or later like the repository's:
# AQ_PYTHON when set, else the interpreter that ran generate (AQ_GENERATE_PYTHON in env.sh) when this
# host has it, else python3 when it is new enough, else the newest python3.X on PATH. The GPU
# machines' python3 is 3.6, the worker's PATH does not have to hold a newer one, and the steps run
# from the job directory, where a relative path to a checkout's .venv finds nothing. Assign the
# result on a line of its own, like aq_pick_gpus.
aq_python() {
  local py check='import sys; sys.exit(sys.version_info < (3, 10))'
  if [ -n "${AQ_PYTHON:-}" ]; then
    "$AQ_PYTHON" -c "$check" 2>/dev/null \
      || aq_die "AQ_PYTHON=$AQ_PYTHON is not Python 3.10 or later ($(aq_python_version "$AQ_PYTHON"))"
    echo "$AQ_PYTHON"
    return 0
  fi
  for py in "${AQ_GENERATE_PYTHON:-}" python3 python3.14 python3.13 python3.12 python3.11 python3.10; do
    if [ -n "$py" ] && command -v "$py" >/dev/null 2>&1 && "$py" -c "$check" 2>/dev/null; then
      echo "$py"
      return 0
    fi
  done
  aq_die "no Python 3.10 or later on this host (python3: $(aq_python_version python3)${AQ_GENERATE_PYTHON:+; $AQ_GENERATE_PYTHON, which ran generate: $(aq_python_version "$AQ_GENERATE_PYTHON")}); set AQ_PYTHON to the absolute path of one, such as the checkout's .venv/bin/python3"
}

# aq_work_dir DIR...: print the first DIR that can be created, entered and written (a probe file is
# created, renamed and removed). Empty arguments are skipped. Returns 1 when none works.
aq_work_dir() {
  local dir probe
  for dir in "$@"; do
    [ -n "$dir" ] || continue
    mkdir -p "$dir" 2>/dev/null && [ -d "$dir" ] && [ -w "$dir" ] && [ -x "$dir" ] || continue
    probe="$dir/.aq-probe.$$"
    if { : > "$probe" && mv -f "$probe" "$probe.moved" && rm -f "$probe.moved"; } 2>/dev/null; then
      echo "$dir"
      return 0
    fi
    rm -f "$probe" "$probe.moved" 2>/dev/null
  done
  echo "error: no writable work directory among: $*" >&2
  return 1
}

# aq_need_space DIR BYTES: the filesystem holding DIR has at least BYTES free.
aq_need_space() {
  local dir="$1" bytes="$2" probe="$1"
  while [ ! -d "$probe" ]; do probe="$(dirname "$probe")"; done
  local free
  free="$(df -PB1 "$probe" | awk 'NR==2 {print $4}')"
  [ "$free" -ge "$bytes" ] || aq_die "$probe has $((free / 1000000000)) GB free; need $((bytes / 1000000000)) GB"
  echo "$((free / 1000000000))"
}

# aq_docker GPUS CMD...: run CMD in $IMAGE with the ROCm devices, the mount and the cache dirs.
# WORK_DIR is mounted too when it is outside MOUNT, so the caches under it reach the container.
# AQ_DOCKER_DETACH=1 keeps the container (named AQ_DOCKER_NAME) after it exits so its log survives.
aq_docker() {
  local gpus="$1"; shift
  [ -n "${IMAGE:-}" ] || aq_die "set IMAGE to a ROCm docker image"
  local mode=(--rm)
  [ -n "${AQ_DOCKER_DETACH:-}" ] && mode=(-d)
  local extra=()
  [ -n "${AQ_DOCKER_ENV:-}" ] && read -r -a extra <<< "$AQ_DOCKER_ENV"
  case "${WORK_DIR:-}" in
    ""|"${MOUNT:-}"|"${MOUNT:-}"/*) ;;
    *) extra+=(-v "$WORK_DIR":"$WORK_DIR") ;;
  esac
  docker run "${mode[@]}" ${AQ_DOCKER_NAME:+--name "$AQ_DOCKER_NAME"} --network host \
    --device /dev/kfd --device /dev/dri --group-add video --ipc=host --shm-size 32g \
    --security-opt seccomp=unconfined \
    -e HIP_VISIBLE_DEVICES="$gpus" -e HF_TOKEN -e HF_HOME \
    -e TMPDIR -e TORCH_EXTENSIONS_DIR -e TRITON_CACHE_DIR \
    "${extra[@]}" \
    -v "${MOUNT:?set MOUNT}":"$MOUNT" -w "${AQ_REPO:-$PWD}" \
    "$IMAGE" "$@"
}
