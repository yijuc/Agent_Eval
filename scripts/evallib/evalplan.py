"""Evaluation plans: what a request runs, and the baseline its result is compared with.

An evaluation serves one checkpoint on the target machine and scores it on the requested benchmarks, keeping every
item's result. The checkpoint is the request's Model as published, or the checkpoint the request names (a HuggingFace
repository or a path on the machine). For each benchmark the plan names the stored baseline of the source model whose
fingerprint the run will have, or says why none matches; then the run also serves the source model once (`eval-source`)
and `record` proposes its baseline. A test of the source model itself records its baseline, and has nothing to run when
the database has it already.

The plan hash covers the whole plan without its date, so a baseline added to the database changes the plan.
"""

from __future__ import annotations

import re

from . import baseline as bl
from . import db as dbmod
from . import hosts as hostmod
from . import planrecord, yamlio
from .common import EvalError, slug, today

KIND = "eval"
HF_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"
HUB_RE = re.compile(rf"({HF_ID})(?:@([A-Za-z0-9._/-]+))?")
PATH_RE = re.compile(r"(/[A-Za-z0-9._-]+)+/?")
SHA_RE = re.compile(r"[0-9a-f]{40}")


def parse_checkpoint(text: str | None) -> dict:
    """The checkpoint a request names: ``{"kind": "source"}`` when it names none, ``{"kind": "hub", "hf_id", "revision"}``
    for ``owner/name[@revision]``, ``{"kind": "path", "path"}`` for an absolute path on the target machine."""
    text = (text or "").strip()
    if not text:
        return {"kind": "source"}
    match = HUB_RE.fullmatch(text)
    if match:
        return {"kind": "hub", "hf_id": match.group(1), "revision": match.group(2)}
    if PATH_RE.fullmatch(text) and not {".", ".."} & set(text.split("/")):
        return {"kind": "path", "path": text.rstrip("/")}
    raise EvalError("the checkpoint must be owner/name[@revision] or an absolute path of letters, digits, '.', '_', '-'")


def hub_revision(hf_id: str, revision: str | None) -> str:
    """The commit of ``hf_id`` at ``revision`` (else the main branch), asked of the Hub."""
    import json
    import urllib.request

    url = f"https://huggingface.co/api/models/{hf_id}" + (f"/revision/{revision}" if revision else "")
    with urllib.request.urlopen(url, timeout=60) as response:
        sha = str(json.load(response).get("sha") or "")
    if not SHA_RE.fullmatch(sha):
        raise EvalError(f"the HuggingFace Hub gave no commit for {hf_id}")
    return sha


def resolve_revision(hf_id: str, revision: str | None, known: dict | None, offline: bool) -> str:
    """A commit: the revision when it is one, else the commit ``known`` (a map of ``id`` or ``id@revision`` to commit) has,
    else the Hub's unless ``offline``."""
    if SHA_RE.fullmatch(revision or ""):
        return revision
    for name in (f"{hf_id}@{revision}" if revision else None, hf_id):
        if name and (known or {}).get(name):
            return known[name]
    if offline:
        raise EvalError(f"the revision of {hf_id} is not a commit, and nothing known gives it (offline)")
    return hub_revision(hf_id, revision)


def build(req: dict, database: dbmod.Database, hosts: dict, revision: str | None, revision_of=None) -> dict:
    """The plan of a checked request. ``revision`` is the source model's commit; ``revision_of(hf_id, revision)`` resolves a
    Hub checkpoint's."""
    m = hostmod.machine(hosts, req["machine"])
    arch = (database.get("device", m["device"]) or {}).get("arch")
    if arch is None:
        raise EvalError(f"device {m['device']} of machine {req['machine']} is not in db/gpus.yml")
    image = req.get("image") or m["eval_images"][0]
    test = parse_checkpoint(req.get("checkpoint"))
    if test["kind"] == "hub":
        if test.get("revision") is None or not SHA_RE.fullmatch(test["revision"]):
            if revision_of is None:
                raise EvalError(f"the revision of {test['hf_id']} is not a commit, and nothing asked the Hub for it")
            test = {**test, "revision": revision_of(test["hf_id"], test.get("revision"))}
        if test["hf_id"] == req["model"] and test["revision"] == revision:
            test = {"kind": "source"}
    source_dir = req.get("source_path") or hostmod.source_path(m, req["model"])
    if test["kind"] == "hub":
        tested_path = hostmod.source_path(m, test["hf_id"])
    elif test["kind"] == "path":
        tested_path = test["path"]
    else:
        tested_path = source_dir
    benchmarks = list(req.get("benchmarks") or [])
    if not benchmarks:
        raise EvalError("an evaluation needs at least one benchmark")
    settings = {"shots": int(req["shots"]), "max_new_tokens": int(req["max_new_tokens"])}
    rows = []
    for name in benchmarks:
        decision = bl.decide(database, name, req["model"], revision, arch, image, int(req["questions"]), settings)
        rows.append({"name": name, "questions": int(req["questions"]), "baseline": decision["baseline"],
                     "key": decision["key"], "closest": decision["closest"], "differs": decision["differs"]})
    missing = any(r["baseline"] is None for r in rows)
    source = test["kind"] == "source"
    plan = {"kind": KIND, "created": today(), "origin": req.get("origin", "form"),
            "model": {"id": req["model"], "revision": revision or "unknown"},
            "test": test,
            "target": {"machine": req["machine"], "arch": arch, "device": m["device"], "fp8": bl.arch_fp8(database, arch),
                       "tp": int(req["tp"]), "gpus": str(req.get("gpus") or "")},
            "serving": {"image": image, "port": m["port"]},
            "eval": {**settings, "parallel": int(req["parallel"]), "questions": int(req["questions"])},
            "paths": {"model_path": source_dir, "checkpoint_path": tested_path},
            "benchmarks": rows,
            "run": {"test": missing if source else True, "source": missing and not source},
            "records": "baseline" if source else "eval"}
    if req.get("requested_by"):
        plan["requested_by"] = req["requested_by"]
    if req.get("subject"):
        plan["subject"] = req["subject"]
    return plan


def is_eval(plan: dict) -> bool:
    return isinstance(plan, dict) and plan.get("kind") == KIND


def save(plan: dict, path) -> None:
    yamlio.write(path, plan, header="Evaluation plan written by eval_cli.py.")


def nothing_to_run(plan: dict) -> bool:
    return not plan["run"]["test"]


def job_name(plan: dict, issue: int | None = None) -> str:
    model = plan["model"]["id"].split("/")[-1]
    suffix = f"-issue{int(issue)}" if issue else ""
    return slug(f"{model}-{plan['target']['device']}-eval{suffix}")


def _tested(plan: dict) -> str:
    test = plan["test"]
    if test["kind"] == "hub":
        return f"`{test['hf_id']}` at revision `{test.get('revision')}`"
    if test["kind"] == "path":
        return f"`{test['path']}` on the target machine"
    return "the source model as published"


def _baseline_cell(row: dict, source: bool) -> str:
    if row["baseline"]:
        return f"baseline `{row['baseline']}` matches: the source model is not run again"
    fields = ", ".join(d["field"] for d in row["differs"]) or "none"
    closest = f" (closest `{row['closest']}` differs in {fields})" if row["closest"] else ""
    if source:
        return f"no baseline matches{closest}: this run is the source model's baseline"
    return f"no baseline matches{closest}: the run measures the source model once and proposes its baseline"


def rows(plan: dict) -> list[str]:
    m, target, source = plan["model"], plan["target"], plan["test"]["kind"] == "source"
    out = [f"| Source model | `{m['id']}`, revision `{m['revision']}` |",
           f"| Checkpoint tested | {_tested(plan)} |",
           f"| Target | {target['machine']}: {target['device']} ({target['arch']}, FP8 {target['fp8']}), TP {target['tp']} |",
           f"| Eval image | `{plan['serving']['image']}` |"]
    out += [f"| {bl.benchmark(r['name'])['title']} ({r['questions']} questions, {plan['eval']['shots']} shots) | "
            f"{_baseline_cell(r, source)} |" for r in plan["benchmarks"]]
    out.append("| Records | " + ("the source model's baseline" if source else
                                 "an eval with its paired comparison against the source model's baseline") + " |")
    return out


def render(record: dict, plan: dict, doc: str = "docs/launching-agent.md") -> str:
    """The plan comment, with the marker of planrecord. It is posted once and never edited."""
    head = [planrecord.marker(record), f"## Evaluation plan {record['id']}", "",
            f"Version {record['seq']} of this issue's plan. A changed plan gets a new comment with the next id.", "",
            "| | |", "|---|---|", f"| Plan id | `{record['id']}` |",
            f"| Plan hash | `{record['hash']}` (first {planrecord.HASH_LEN} hex digits of the sha256 of the plan) |",
            f"| Issue body hash | `{record['body']}` |", *rows(plan), ""]
    folded = ["<details><summary>Plan YAML</summary>", "", "```yaml", yamlio.dumps(plan, width=1000).rstrip(), "```", "",
              "</details>", ""]
    if nothing_to_run(plan):
        tail = ["Nothing to run: the database has the baseline of the source model for every benchmark, with the fingerprint "
                "this run would have."]
    else:
        tail = [f"To run it, an owner comments only `{planrecord.start_comment(record['id'])}` on this issue ({doc}). A request "
                "from Agent_Quant whose plan an owner started there runs without it."]
    return "\n".join(head + folded + tail) + "\n"


def report(plan: dict) -> list[str]:
    lines = ["### Evaluation", "", "| | |", "|---|---|", *rows(plan), ""]
    for r in plan["benchmarks"]:
        if r["baseline"] is None and r["differs"]:
            lines.append(f"Why baseline `{r['closest']}` does not match for {bl.benchmark(r['name'])['title']}:")
            lines += [f"- `{d['field']}`: baseline `{bl.shown(d['have'])}`, this run `{bl.shown(d['wanted'])}`" for d in r["differs"]]
            lines.append("")
    return lines
