"""`record`: turn a finished eval job into a database change proposal.

The proposal holds the eval of the tested checkpoint (with its per-item file and the paired comparison against the baseline
it matches or the job's own source run) and, when the job ran the source model, that run's baseline. Nothing is written to
db/ here: a person reviews the proposal and applies it (`db apply`), and only then does the eval exist.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import baseline as bl
from . import db as dbm
from . import evalcompare, proposals
from .common import REPO_ROOT, EvalError, slug, today


def _date_of(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).date().isoformat()


def eval_id(database: dbm.Database, job: dict, bench: str, date: str, taken: set[str] = frozenset()) -> str:
    short = slug(job["test"].get("hf_id", job["model"]["id"]).split("/")[-1] if job["test"]["kind"] == "hub"
                 else Path(job["paths"]["checkpoint_path"]).name if job["test"]["kind"] == "path"
                 else job["model"]["id"].split("/")[-1])
    prefix = f"ev-{date.replace('-', '')}-{short}-{bench}-"
    used = {rid for rid in database.records.get("eval", {}) if rid.startswith(prefix)} | {t for t in taken if t.startswith(prefix)}
    return f"{prefix}{len(used) + 1:04d}"


def subject_of(job: dict) -> dict:
    test = job["test"]
    found = dict(job.get("subject") or {})
    if test["kind"] == "source":
        return {"kind": "source_model", "model": job["model"]["id"], "model_revision": job["model"].get("revision"),
                "checkpoint": None, "manifest_sha256": found.get("manifest_sha256"), "quant_ref": None}
    checkpoint = f"{test['hf_id']}@{test.get('revision')}" if test["kind"] == "hub" else job["paths"]["checkpoint_path"]
    return {"kind": "quantized_checkpoint", "model": job["model"]["id"], "model_revision": job["model"].get("revision"),
            "checkpoint": checkpoint, "manifest_sha256": found.get("manifest_sha256"),
            "quant_ref": ({"repo": job["requested_by"]["repo"], "issue": job["requested_by"]["issue"],
                           "plan": job["requested_by"].get("plan")} if (job.get("requested_by") or {}).get("repo") else None)}


def build(job_dir: Path, database: dbm.Database, bench: str = "gsm8k") -> tuple[dict, dict[str, bytes], list[str]]:
    """(proposal changes' records and files, problems): the changes list, the files it adds, and what is missing."""
    job_dir = Path(job_dir)
    found = evalcompare.compare(job_dir, database, bench)
    job, test = found["job"], found["test"]
    if test is None:
        raise EvalError(f"no {bench} results in {job_dir}/{job.get('results_dir') or 'results'}: run ./run.sh on the GPU host first")
    changes: list[dict] = []
    files: dict[str, bytes] = {}
    problems: list[str] = []
    measured = _date_of(test["items_path"])
    conditions = {"tp": test["conditions"].get("tp"), "gpus": test["conditions"].get("gpus"),
                  "image": test["conditions"].get("image") or job.get("eval_image"),
                  "sglang": test["conditions"].get("sglang_version"), "server_args": test["conditions"].get("server_args"),
                  "parallel": test["summary"].get("parallel"), "latency_s": test["summary"].get("latency_s"),
                  "startup_seconds": test["conditions"].get("startup_seconds"), "job": job.get("name"),
                  "machine": job["target"].get("machine")}
    conditions = {k: v for k, v in conditions.items() if v not in (None, "")}
    fp = found["fingerprint"]
    source_run = found["source_run"]
    baseline_id = None
    if evalcompare.tests_source(job):
        if found["baseline"] is None:
            record, data = bl.new_record(fp, test, measured, today(), _source_ref(job, "results"), _metadata(job, test))
            changes.append({"op": "add", "kind": "baseline", "record": record, "files": [record["items"]["file"]]})
            files[record["items"]["file"]] = data
        else:
            problems.append(f"baseline {found['baseline']['id']} already has this fingerprint: nothing to record")
        return {"changes": changes}, files, problems
    if source_run is not None:
        sfp = found["source_fingerprint"]
        if bl.find(database, sfp) is None:
            record, data = bl.new_record(sfp, source_run, _date_of(source_run["items_path"]), today(),
                                         _source_ref(job, "results/source"), _metadata(job, source_run),
                                         notes=f"The source model run of job {job['name']}.")
            changes.append({"op": "add", "kind": "baseline", "record": record, "files": [record["items"]["file"]]})
            files[record["items"]["file"]] = data
            baseline_record = record
        else:
            baseline_record = bl.find(database, sfp)
        baseline_id = baseline_record
    elif found["baseline"] is not None:
        baseline_id = found["baseline"]
    rid = eval_id(database, job, bench, measured)
    rows = bl.normalize(test["rows"])
    data = bl.pack(rows)
    got = bl.summary(rows)
    record = {"id": rid, "benchmark": bench, "status": "trial", "source": "live", "subject": subject_of(job),
              "key": bl.key(fp), "fingerprint": fp,
              "score": {"accuracy": got["accuracy"], "n": got["n"], "truncated": got["truncated"],
                        "invalid": test["summary"].get("invalid")},
              "items": bl.items_entry(bl.items_file(rid), data, rows), "conditions": conditions,
              "requested_by": job.get("requested_by") or {"repo": "yijuc/Agent_Eval", "issue": job.get("issue")},
              "measured": measured, "recorded": today(),
              "sources": [_source_ref(job, "results")]}
    if baseline_id is not None:
        stats = bl.paired(bl.unpack(files[baseline_id["items"]["file"]]) if baseline_id["items"]["file"] in files
                          else bl.baseline_rows(database, baseline_id), rows)
        record["vs_baseline"] = bl.vs_baseline(baseline_id, stats)
    else:
        problems.append("no baseline matches and the job has no source run: the eval has no paired comparison "
                        "(run `./run.sh eval-source` with SOURCE_EVAL=1 and record again)")
    changes.append({"op": "add", "kind": "eval", "record": record, "files": [record["items"]["file"]]})
    files[record["items"]["file"]] = data
    return {"changes": changes}, files, problems


def _source_ref(job: dict, where: str) -> dict:
    return {"id": f"job-{slug(job['name'])}", "kind": "measurement", "ref": f"run/{job['name']}/{where}", "date": job["created"]}


def _metadata(job: dict, run: dict) -> dict:
    cond, summary_data = run["conditions"], run["summary"]
    meta = {"device": job["target"].get("device"), "tp": cond.get("tp"), "gpus": cond.get("gpus"),
            "parallel": summary_data.get("parallel") or cond.get("parallel"), "server_args": cond.get("server_args"),
            "latency_s": summary_data.get("latency_s"), "job": job["name"], "checkpoint": job["paths"]["model_path"]}
    return {k: v for k, v in meta.items() if v not in (None, "")}


def record(job_dir: Path, database: dbm.Database, proposal_id: str | None = None, root: Path = REPO_ROOT) -> dict:
    """Write the proposal of a job into db/proposals/ and return {path, problems, summary lines}."""
    built, files, problems = build(job_dir, database)
    job = evalcompare.load_job(job_dir)
    pid = proposal_id or slug(f"{today()}-{job['name']}")
    proposal = proposals.new_proposal(pid, f"Eval job {job['name']}: the results of {', '.join(job['benchmarks'])}.",
                                      built["changes"], "eval_cli.py record", problems)
    path = proposals.write(proposal, root=root, files=files)
    return {"path": path, "problems": problems, "proposal": proposal}
