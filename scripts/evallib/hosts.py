"""The machine table (infra/hosts.yml): validation and the lookups the intake check and the job generator use."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from . import yamlio
from .common import REPO_ROOT, EvalError

HOSTS_PATH = "infra/hosts.yml"
ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,38}")
RUN_KEYS = ("gpus", "eval_images", "source_dirs", "output_dirs", "source", "work_dir", "port", "lock_dir")
SAFE_ROOTS = ("/mnt/md0", "/dev/shm")


def load(root: Path = REPO_ROOT) -> dict:
    path = Path(root) / HOSTS_PATH
    if not path.is_file():
        raise EvalError(f"{HOSTS_PATH} is missing")
    data = yamlio.load(path) or {}
    if not isinstance(data.get("machines"), dict) or not data["machines"]:
        raise EvalError(f"{HOSTS_PATH}: needs a machines mapping")
    return data


def plain_path(path: Any) -> bool:
    return (isinstance(path, str) and path.startswith("/") and re.fullmatch(r"(/[A-Za-z0-9._{}-]+)+/?", path) is not None
            and not {".", ".."} & set(path.split("/")))


def under(path: str, dirs: list[str]) -> bool:
    path = path.rstrip("/")
    return any(path == d.rstrip("/") or path.startswith(d.rstrip("/") + "/") for d in dirs)


def has_run_settings(machine: dict) -> bool:
    return any(k in machine for k in RUN_KEYS)


def with_run_settings(hosts: dict) -> list[str]:
    return [name for name, m in hosts["machines"].items() if has_run_settings(m)]


def problems(hosts: dict, database=None) -> list[str]:
    out = []
    seen_ids: dict[str, str] = {}
    for name, m in hosts["machines"].items():
        where = f"machines.{name}"
        if not ALIAS_RE.fullmatch(str(name)):
            out.append(f"{where}: the alias must be letters, digits, '_' and '-'")
        if not isinstance(m, dict):
            out.append(f"{where}: must be a mapping")
            continue
        for field in ("device", "ssh_user", "host_ids"):
            if not m.get(field):
                out.append(f"{where}.{field}: is required")
        if database is not None and m.get("device") and database.get("device", m["device"]) is None:
            out.append(f"{where}.device: {m['device']} is not a device of db/gpus.yml")
        for host_id in m.get("host_ids") or []:
            if not re.fullmatch(r"[0-9a-f]{16}", str(host_id)):
                out.append(f"{where}.host_ids: '{host_id}' is not 16 hex digits")
            elif host_id in seen_ids:
                out.append(f"{where}.host_ids: {host_id} is also machine {seen_ids[host_id]}'s")
            seen_ids[host_id] = name
        if not has_run_settings(m):
            continue
        for field in RUN_KEYS:
            if field not in m:
                out.append(f"{where}.{field}: a machine with run settings needs it")
        gpus = m.get("gpus")
        if not isinstance(gpus, list) or not gpus or not all(isinstance(g, int) and g >= 0 for g in gpus):
            out.append(f"{where}.gpus: must be a non-empty list of GPU indices")
        if not isinstance(m.get("eval_images"), list) or not m.get("eval_images"):
            out.append(f"{where}.eval_images: must be a non-empty list")
        for field in ("source_dirs", "output_dirs"):
            for d in m.get(field) or []:
                if not plain_path(d) or not under(d, list(SAFE_ROOTS)):
                    out.append(f"{where}.{field}: {d} must be a plain path under {' or '.join(SAFE_ROOTS)}")
        for field in ("source", "work_dir", "lock_dir"):
            if field in m and not plain_path(m[field]):
                out.append(f"{where}.{field}: must be a plain absolute path")
        if not isinstance(m.get("port"), int):
            out.append(f"{where}.port: must be an integer")
    return out


def machine(hosts: dict, name: str) -> dict:
    found = hosts["machines"].get(name)
    if found is None:
        raise EvalError(f"machine '{name}' is not in {HOSTS_PATH} (known: {', '.join(hosts['machines'])})")
    return found


def model_listed(model: str, listed: list[str], m: dict) -> bool:
    return model in listed or any(fnmatch.fnmatchcase(model, p) for p in m.get("models") or [])


def source_path(m: dict, hf_id: str) -> str:
    return m["source"].format(model=hf_id.split("/")[-1])


def work_dir(m: dict, issue: int | str) -> str:
    return m["work_dir"].format(issue=issue)
