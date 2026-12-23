"""Turn a finished job directory into a database proposal (nothing changes until a person applies it).

Reads job.yml and the results/ folder the GPU run wrote, builds a trial entry in the shape
docs/database.md describes and passes it through the same checks as `db ingest-trial`: missing
conditions, unknown schemes or a failed checkpoint check become open problems on the proposal.

The GSM8K metric keeps every question's result in a file next to the result record, and its paired
comparison with the accuracy baseline of the source model (vs_baseline). A run of the source model
(results/source/, or the whole run of an accuracy test of the source model) becomes a baseline record
with its own items file. The files travel with the proposal (proposals.staged_dir) until it is applied.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import baseline as bl
from . import db as dbm
from . import evalcompare, proposals, trial, yamlio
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


def build_eval_entry(job_dir: Path, job: dict) -> tuple[dict, list[str]]:
    """The trial entry of an accuracy test of a checkpoint: the checkpoint as a published one (pipeline existing), with
    the GSM8K metric of its run. Its schemes are not known from the run, so the proposal asks for them."""
    res = job_dir / (job.get("results_dir") or "results")
    test = job["test"]
    checkpoint = ({"hf_id": test["hf_id"], "revision": test.get("revision")} if test["kind"] == "hub"
                  else {"path": job["paths"]["output_path"]})
    entry: dict = {"model": job["model"]["id"], "device": job["target"].get("device"), "arch": job["target"]["arch"],
                   "pipeline": "existing", "checkpoint": checkpoint, "command": f"run/{job['name']}/run.sh all"}
    problems = []
    conditions = _json(res / "conditions.json") or {}
    log = res / "gsm8k.log"
    if log.exists():
        gsm = parse_gsm8k(log.read_text(errors="replace"))
        cond = {k: conditions.get(k) for k in ("tp", "shots", "num_questions", "parallel", "max_new_tokens", "server_args")
                if conditions.get(k) not in (None, "")}
        if gsm["accuracy"] is None:
            problems.append(f"{log}: no 'Accuracy:' line; did the run finish?")
        else:
            entry["accuracy"] = [{"name": "gsm8k", "value": gsm["accuracy"], "n": conditions.get("num_questions"),
                                  "conditions": cond, "measured": _date_of(log)}]
        for key, name in (("image", "image"), ("sglang_version", "sglang")):
            if conditions.get(key):
                entry[name] = conditions[key]
    else:
        problems.append(f"{log} is missing: run ./run.sh eval on the GPU host first")
    entry["notes"] = ("Accuracy test of a checkpoint made outside this repository's jobs: the schemes of its layer groups "
                      "come from its config, not from a plan.")
    return entry, problems


def _source_ref(job: dict, where: str, date: str) -> dict:
    return {"id": f"job-{slug(job['name'])}", "kind": "measurement", "ref": f"run/{job['name']}/{where}", "date": date}


def _baseline_of(job: dict, run: dict, where: str, fp: dict, database: dbm.Database) -> tuple[dict, bytes]:
    """A baseline record of the job's run of the source model."""
    measured = _date_of(run["items_path"])
    cond, summary_data = run["conditions"], run["summary"]
    device = job["target"].get("device")
    metadata = {"device": device if database.get("device", device or "") else None, "tp": cond.get("tp"),
                "gpus": cond.get("gpus"), "parallel": summary_data.get("parallel") or cond.get("parallel"),
                "server_args": cond.get("server_args"), "latency_s": summary_data.get("latency_s"), "job": job["name"],
                "checkpoint": job["paths"]["model_path"]}
    return bl.new_record(fp, run, measured, today(), _source_ref(job, where, measured), metadata,
                         notes=f"The source model run of job {job['name']} ({where}).")


def build(job_dir: Path, database: dbm.Database, hf_id: str | None = None,
          proposal_id: str | None = None) -> tuple[dict, dict[str, bytes], list[str]]:
    """(proposal, files it adds next to its records, lines on the accuracy comparison)."""
    job_dir = Path(job_dir)
    job = evalcompare.load_job(job_dir)
    name = job_dir.name
    changes: list[dict] = []
    files: dict[str, bytes] = {}
    found = evalcompare.compare(job_dir, database)
    lines = evalcompare.lines(found, job_dir)
    problems: list[str] = []
    baseline_record = found["baseline"]
    if evalcompare.tests_source(job):
        if found["test"] is None:
            problems.append(f"{job_dir}/results/gsm8k-items.jsonl is missing: run ./run.sh eval on the GPU host first")
        elif baseline_record is not None:
            problems.append(f"baseline {baseline_record['id']} already has this run's fingerprint; reject this proposal, or "
                            "supersede that baseline with a proposal of its own")
        record, data = _baseline_of(job, found["test"], "results", found["fingerprint"], database)
        changes.append({"op": "add", "kind": "baseline", "record": record, "files": [record["items"]["file"]]})
        files[record["items"]["file"]] = data
        pid = proposal_id or slug(f"{today()}-record-{name}")
        reason = f"Accuracy baseline of {job['model']['id']} measured by job {name} on {job['target'].get('device')}."
        return (proposals.new_proposal(pid, reason, changes, created_by="quant_cli.py record", problems=problems),
                files, lines)
    if job.get("kind") == "eval":
        entry, problems = build_eval_entry(job_dir, job)
        kind = "accuracy"
    else:
        entry, problems = build_entry(job_dir, hf_id)
        kind = entry["pipeline"]
    result, open_points = trial.result_from_entry(entry, database, str(job_dir), f"job-{slug(name)}", 1)
    result["id"] = slug(f"{result['model']}-{(entry.get('device') or entry['arch'])}-{kind}-{today()}")
    source_rows = None
    if found["source_run"] is not None and baseline_record is None:
        baseline_record, data = _baseline_of(job, found["source_run"], "results/source", found["source_fingerprint"],
                                             database)
        changes.append({"op": "add", "kind": "baseline", "record": baseline_record, "files": [baseline_record["items"]["file"]]})
        files[baseline_record["items"]["file"]] = data
        source_rows = bl.normalize(found["source_run"]["rows"])
        differs = bl.differences(found["fingerprint"], found["source_fingerprint"]) if found["fingerprint"] else []
        if differs:
            problems.append("the source run (results/source) was not made like the checkpoint's run, so they are not "
                            "compared: " + "; ".join(f"{d['field']} {bl.shown(d['have'])} vs {bl.shown(d['wanted'])}"
                                                     for d in differs))
            baseline_record = None
    elif baseline_record is not None:
        source_rows = bl.baseline_rows(database, baseline_record)
    metric = next((m for m in result.get("accuracy") or [] if m["name"] == "gsm8k"), None)
    if found["test"] is not None and metric is not None:
        rows = found["test"]["rows"]
        data = bl.pack(rows)
        item_name = bl.metric_items_file(result["id"], "gsm8k")
        metric.update(value=bl.summary(rows)["accuracy"], n=len(rows), items=bl.items_entry(item_name, data, rows))
        files[item_name] = data
        if baseline_record is not None:
            metric["vs_baseline"] = bl.vs_baseline(baseline_record, bl.paired(source_rows, rows))
        else:
            note = ("No accuracy baseline of the source model matches this run, so the GSM8K value has no paired "
                    "comparison: run eval-source and record again.")
            result["notes"] = f"{result['notes']} {note}" if result.get("notes") else note
    changes.append({"op": "add", "kind": "result", "record": result,
                    **({"files": [n for n in files if n.startswith(result["id"] + ".")]}
                       if any(n.startswith(result["id"] + ".") for n in files) else {})})
    pid = proposal_id or slug(f"{today()}-record-{name}")
    what = f"accuracy test on {entry.get('device') or entry['arch']}" if kind == "accuracy" \
        else f"{entry['pipeline']} on {entry.get('device') or entry['arch']}"
    proposal = proposals.new_proposal(pid, f"Measured results of job {name} ({what}).", changes,
                                      created_by="quant_cli.py record", problems=problems + open_points)
    return proposal, files, lines


def record(job_dir: Path, database: dbm.Database, hf_id: str | None = None, proposal_id: str | None = None) -> dict:
    return build(job_dir, database, hf_id, proposal_id)[0]
