"""Turn a finished job directory into a database proposal (nothing changes until a person applies it).

Reads job.yml and the results/ folder the GPU run wrote, builds a trial entry in the shape
docs/database.md describes and passes it through the same checks as `db ingest-trial`: missing
conditions, unknown schemes or a failed checkpoint check become open problems on the proposal.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import db as dbm
from . import proposals, trial, yamlio
from .common import QuantError, slug, today
from .evaluate import parse_gsm8k


def _json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _date_of(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).date().isoformat()


def build_entry(job_dir: Path, hf_id: str | None = None) -> tuple[dict, list[str]]:
    job_path = job_dir / "job.yml"
    if not job_path.exists():
        raise QuantError(f"{job_dir} has no job.yml (was it made by quant_cli.py generate?)")
    job = yamlio.load(job_path)
    res = job_dir / (job.get("results_dir") or "results")
    problems: list[str] = []
    entry: dict = {
        "model": job["model"]["id"], "device": job["target"].get("device"), "arch": job["target"]["arch"],
        "schemes": job["schemes"], "pipeline": job["pipeline"]["kind"],
        "checkpoint": {k: v for k, v in {"path": job["paths"]["output_path"], "hf_id": hf_id}.items() if v},
        "command": f"run/{job['name']}/run.sh all",
    }
    if job["pipeline"].get("checkpoint") and not hf_id:
        entry["checkpoint"].update({"hf_id": job["pipeline"]["checkpoint"]["hf_id"],
                                    "revision": job["pipeline"]["checkpoint"].get("revision")})
    conditions = _json(res / "conditions.json") or {}
    log = res / "gsm8k.log"
    if log.exists():
        gsm = parse_gsm8k(log.read_text(errors="replace"))
        measured = _date_of(log)
        cond = {k: conditions.get(k) for k in ("tp", "shots", "num_questions", "parallel", "max_new_tokens", "server_args") if conditions.get(k) not in (None, "")}
        if gsm["accuracy"] is None:
            problems.append(f"{log}: no 'Accuracy:' line; did the run finish?")
        else:
            entry["accuracy"] = [{"name": "gsm8k", "value": gsm["accuracy"], "n": conditions.get("num_questions"),
                                  "conditions": cond, "measured": measured,
                                  **({"note": f"runs in the log: {gsm['all_accuracy']}"} if gsm["runs"] > 1 else {})}]
        if gsm["output_throughput"] is not None:
            entry["performance"] = [{"name": "output_throughput", "value": gsm["output_throughput"],
                                     "conditions": {**cond, "workload": "gsm8k-client"},
                                     "measured": measured,
                                     "note": "throughput of the GSM8K client run, not a serving benchmark"}]
        if conditions.get("image"):
            entry["image"] = conditions["image"]
        if conditions.get("sglang_version"):
            entry["sglang"] = conditions["sglang_version"]
    else:
        problems.append(f"{log} is missing: run ./run.sh eval on the GPU host first")
    validate = _json(res / "validate.json")
    if validate is None:
        problems.append("results/validate.json is missing: run ./run.sh check")
    elif not validate.get("ok"):
        problems.append("checkpoint check failed: " + "; ".join(validate.get("problems", [])[:5]))
    compare = _json(res / "compare.json")
    notes = []
    if compare is not None:
        notes.append(f"Compared with {compare.get('reference')}: layout {'matches' if compare.get('layout_matches') else 'differs'}, "
                     f"{compare.get('identical_bytes')} tensors byte-identical, {compare.get('different_bytes')} differ.")
    if validate:
        notes.append(f"Checkpoint check: {validate.get('tensors')} tensors, {validate.get('bytes')} bytes, quant_method {validate.get('quant_method')}.")
    if notes:
        entry["notes"] = " ".join(notes)
    return entry, problems


def record(job_dir: Path, database: dbm.Database, hf_id: str | None = None, proposal_id: str | None = None) -> dict:
    entry, problems = build_entry(job_dir, hf_id)
    name = job_dir.name
    result, found = trial.result_from_entry(entry, database, str(job_dir), f"job-{slug(name)}", 1)
    result["id"] = slug(f"{result['model']}-{(entry.get('device') or entry['arch'])}-{entry['pipeline']}-{today()}")
    pid = proposal_id or slug(f"{today()}-record-{name}")
    return proposals.new_proposal(pid, f"Measured results of job {name} ({entry['pipeline']} on {entry.get('device') or entry['arch']}).",
                                  [{"op": "add", "kind": "result", "record": result}], created_by="quant_cli.py record",
                                  problems=problems + found)
