"""Compare a finished job's benchmark run with the accuracy baseline of its source model (`eval compare`, `record`).

A job's results/ holds the run of the checkpoint it tested (gsm8k-items.jsonl, gsm8k-summary.json, conditions.json) and,
when no baseline matched at generate time, results/source/ the run of the source model with the same settings. The
checkpoint's run is compared, item by item, with the job's own source run when there is one, else with the baseline in
db/baselines whose fingerprint is the run's with the source model in place of the checkpoint. With neither, nothing is
compared, and the lines say which fingerprint fields kept each stored baseline from matching.
"""

from __future__ import annotations

from pathlib import Path

from . import baseline as bl
from . import db as dbm
from . import yamlio
from .common import QuantError

BENCHMARKS = ("gsm8k",)


def load_job(job_dir: Path) -> dict:
    path = Path(job_dir) / "job.yml"
    if not path.is_file():
        raise QuantError(f"{job_dir} has no job.yml (was it made by quant_cli.py generate?)")
    return yamlio.load(path)


def tests_source(job: dict) -> bool:
    """Whether the job's checkpoint is the source model itself: an accuracy test of the model as published."""
    return job.get("kind") == "eval" and (job.get("test") or {}).get("kind") == "source"


def _sglang(run: dict) -> str:
    return str(run["conditions"].get("sglang_version") or "unknown")


def _image(job: dict, run: dict) -> str:
    return str(run["conditions"].get("image") or job.get("eval_image") or "")


def compare(job_dir: Path, database: dbm.Database, bench: str = "gsm8k") -> dict:
    """What ``eval compare`` reports for one benchmark of a job: the checkpoint's run (``test``), the job's own source
    run (``source_run``), the stored baseline it matches (``baseline``) or the closest one and the fields that differ,
    and the paired statistics (``stats``) against the source run, else the baseline."""
    job_dir = Path(job_dir)
    job = load_job(job_dir)
    results = job_dir / (job.get("results_dir") or "results")
    test = bl.load_run(results, bench)
    out: dict = {"job": job, "benchmark": bench, "test": test, "source_run": None, "baseline": None, "closest": None,
                 "differs": [], "fingerprint": None, "stats": None, "against": None}
    if test is None:
        return out
    model = job["model"]
    arch = job["target"]["arch"]
    fp = bl.run_fingerprint(database, test["summary"], model["id"], model.get("revision"), arch, _image(job, test),
                            _sglang(test))
    out["fingerprint"] = fp
    source = bl.load_run(results / "source", bench)
    if source is not None:
        out["source_run"] = source
        out["source_fingerprint"] = bl.run_fingerprint(database, source["summary"], model["id"], model.get("revision"), arch,
                                                       _image(job, source), _sglang(source))
    found = bl.find(database, fp)
    if found is not None:
        out["baseline"] = found
    else:
        near = bl.closest(database, fp)
        out.update(closest=near["baseline"], differs=near["differs"])
    if tests_source(job):
        return out
    if source is not None:
        out.update(stats=bl.paired(source["rows"], test["rows"]), against="source run")
    elif found is not None:
        out.update(stats=bl.paired(bl.baseline_rows(database, found), test["rows"]), against="baseline")
    return out


def label(job: dict) -> str:
    return "checkpoint" if job.get("kind") == "eval" else "quantized"


def lines(found: dict, job_dir: Path) -> list[str]:
    job, bench = found["job"], found["benchmark"]
    title = bl.benchmark(bench)["title"]
    model = job["model"]
    tested = job["paths"].get("output_path") if job.get("kind") != "eval" else job["test"].get("hf_id") or job["paths"]["output_path"]
    target = job["target"]
    out = [f"job {job.get('name')}: {tested} on {target.get('device') or target['arch']} ({target['arch']})"]
    test = found["test"]
    if test is None:
        return out + [f"no {title} results in {job_dir}/{job.get('results_dir') or 'results'}: run ./run.sh eval on the GPU "
                      "host and bring results/ back"]
    summary = bl.summary(test["rows"])
    what = "checkpoint" if job.get("kind") == "eval" else "quantized checkpoint"
    out.append(f"{title} run of the {what}: accuracy {summary['accuracy']:.4f} ({summary['correct']}/{summary['n']}, "
               f"{summary['truncated']} truncated), measured on {target.get('device') or target['arch']}, "
               f"image {_image(job, test)}, sglang {_sglang(test)}")
    fp = found["fingerprint"]
    out.append(f"source model {model['id']}@{str(model.get('revision'))[:12]}: the run's fingerprint with the source model in "
               f"place of the checkpoint has key {bl.key(fp)}")
    if tests_source(job):
        if found["baseline"] is not None:
            out.append(f"baseline {found['baseline']['id']} already has this fingerprint; record proposes no second one")
        else:
            out.append(f"no stored baseline has this fingerprint: record proposes this run as the baseline "
                       f"{bl.record_id(fp)}")
            out += [f"  {line}" for line in bl.explain({"baseline": found["closest"], "differs": found["differs"]}, "this run")]
        return out
    if found["against"] == "source run":
        out.append("compared with the source run of this job (results/source), which record proposes as a baseline")
    elif found["against"] == "baseline":
        b = found["baseline"]
        out.append(f"baseline {b['id']} ({b['status']}, measured {b['measured']} on "
                   f"{(b.get('metadata') or {}).get('device') or b['arch']}, key {b['key']}) read from "
                   f"db/baselines/{b['items']['file']}: the source model is not run again")
    else:
        out.append("no stored baseline matches this run's fingerprint, so there is nothing to compare with:")
        out += [f"  {line}" for line in bl.explain({"baseline": found["closest"], "differs": found["differs"]}, "this run")]
        out.append(f"Run the source model once with the same settings: on the GPU host, `SOURCE_EVAL=1 ./run.sh eval-source` "
                   f"in run/{job.get('name')}, bring results/ back, then `python3 scripts/quant_cli.py record "
                   f"run/{job.get('name')}` proposes its baseline and compares with it.")
        return out
    out += bl.paired_lines(found["stats"], title, label(job))
    return out
