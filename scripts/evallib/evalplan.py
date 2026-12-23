"""Accuracy test plans: what a request for an accuracy test runs, and the baseline its results are compared with.

An accuracy test serves one checkpoint on the target machine and scores it on the requested benchmarks, keeping every
item's result. The checkpoint is the request's Model as published, or the checkpoint the request names (a HuggingFace
repository, or a path on the machine), such as a PTPC checkpoint made from that model. Nothing is quantized and there is
no layer plan. For each benchmark the plan names the stored baseline of the source model whose fingerprint the run will
have, or says why none matches; then the run also serves the source model once, and `record` proposes its baseline. A test
of the source model itself records its baseline, and has nothing to run when the database has it already.

The plan hash covers the whole plan without its date, so a baseline added to the database changes the plan, as a changed
rule changes a quantization plan. See docs/launching-agent.md, "Accuracy tests".
"""

from __future__ import annotations

import re

from . import baseline as bl
from . import db as dbmod
from . import planrecord, yamlio
from .common import QuantError, slug, today

KIND = "eval"
HF_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"
HUB_RE = re.compile(rf"({HF_ID})(?:@([A-Za-z0-9._/-]+))?")
PATH_RE = re.compile(r"(/[A-Za-z0-9._-]+)+/?")
SHA_RE = re.compile(r"[0-9a-f]{40}")

TEXT = {
    "en": {
        "title": "## Accuracy test plan {id}",
        "intro": "Version {n} of this issue's plan. This comment is not edited after it is posted; a changed plan gets a new "
                 "comment with the next id.",
        "model": "Source model", "tested": "Checkpoint tested", "target": "Target", "image": "Eval image",
        "records": "Records",
        "source": "the source model as published",
        "hub": "`{id}` at revision `{rev}`", "path": "`{path}` on the target machine",
        "target_row": "{device} ({arch}, FP8 {fp8}), TP {tp}",
        "match": "baseline `{id}` matches: the source model is not run again",
        "nomatch": "no baseline matches{closest}: the run measures the source model once and proposes its baseline",
        "nomatch_source": "no baseline matches{closest}: this run is the source model's baseline",
        "closest": " (closest `{id}` differs in {fields})",
        "records_result": "a result with its paired comparison against the source model's baseline",
        "records_baseline": "the source model's baseline",
        "nothing": "Nothing to run: the database has the baseline of the source model for every benchmark, with the "
                   "fingerprint this run would have.",
        "go": "To run this accuracy test, an owner comments only `{start}` on this issue ({doc}). The run serves the checkpoint "
              "and scores it: no layer plan, no quantization.",
        "yaml": "Plan YAML",
        "run": "Run this accuracy test",
        "go_plan": "the newest plan is **{id}**. To run it, an owner comments only `{start}` on this issue, which starts while "
                   "the plan rebuilds to its hash ({doc}).",
        "plan_new": " This check posted plan {id} as a comment of its own.",
        "go_no_id": "no plan id this time ({why}), so nothing can be started from this report; see {doc}.",
        "plan_why": {"no_record": "the issue's comments were not read", "unreadable": "the issue's comments could not be read"},
        "no_image": "not named: the request names none and its Target machine is not on the whitelist, so no baseline matches",
    },
}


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
    raise QuantError("the checkpoint must be owner/name[@revision] or an absolute path of letters, digits, '.', '_', '-'")


def resolve(test: dict, revision_of=None) -> dict:
    """The checkpoint with a Hub checkpoint's revision as a commit: ``revision_of(hf_id, revision)`` asks the Hub unless the
    request gave a commit already."""
    if test["kind"] != "hub" or SHA_RE.fullmatch(test.get("revision") or ""):
        return dict(test)
    if revision_of is None:
        raise QuantError(f"the revision of {test['hf_id']} is not a commit, and nothing asked the Hub for it")
    return {**test, "revision": revision_of(test["hf_id"], test.get("revision"))}


def hub_revision(hf_id: str, revision: str | None) -> str:
    from .hf import HubClient

    sha = str(HubClient().model_info(hf_id, revision).get("sha") or "")
    if not SHA_RE.fullmatch(sha):
        raise QuantError(f"the HuggingFace Hub gave no commit for {hf_id}")
    return sha


def tp_for(req: dict, source_bytes: int | None, database: dbmod.Database) -> int:
    """The request's TP, else the number of GPUs it lists, else the smallest TP that holds the source model's weights
    (a checkpoint made from it is not bigger)."""
    from .generate import source_tp

    if req.get("tp"):
        return int(req["tp"])
    if req.get("gpus"):
        return len(req["gpus"].split(","))
    return source_tp(source_bytes, database, req["device"], 1)


def build(req: dict, database: dbmod.Database, revision: str | None, source_bytes: int | None, eval_image: str,
          revision_of=None) -> dict:
    """The accuracy test plan of a checked request: ``revision`` is the source model's commit on the Hub, ``source_bytes``
    the size of its weights, ``eval_image`` the image that serves the checkpoint (the request's, else the machine's)."""
    test = resolve(parse_checkpoint(req.get("checkpoint")), revision_of)
    if test["kind"] == "hub" and test["hf_id"] == req["model"] and test.get("revision") == revision:
        test = {"kind": "source"}
    benchmarks = list(req.get("benchmarks") or [])
    if not benchmarks:
        raise QuantError("an accuracy test needs at least one benchmark")
    rows = []
    for name in benchmarks:
        decision = bl.decide(database, name, req["model"], revision, req["arch"], eval_image)
        rows.append({"name": name, "questions": bl.benchmark(name)["questions"], "baseline": decision["baseline"],
                     "key": decision["key"], "closest": decision["closest"], "differs": decision["differs"]})
    missing = any(r["baseline"] is None for r in rows)
    source = test["kind"] == "source"
    return {"kind": KIND, "created": today(),
            "model": {"id": req["model"], "revision": revision or "unknown", "total_bytes": source_bytes},
            "test": test,
            "target": {"arch": req["arch"], "device": req["device"], "fp8": bl.arch_fp8(database, req["arch"]),
                       "tp": tp_for(req, source_bytes, database)},
            "serving": {"image": eval_image},
            "benchmarks": rows,
            "run": {"test": missing if source else True, "source": missing and not source},
            "records": "baseline" if source else "result"}


def is_eval(plan: dict) -> bool:
    return isinstance(plan, dict) and plan.get("kind") == KIND


def save(plan: dict, path) -> None:
    yamlio.write(path, plan, header="Accuracy test plan written by quant_cli.py; nothing in it quantizes.")


def load_any(path) -> dict:
    """A quantization plan or an accuracy test plan."""
    from . import plan as planm

    data = yamlio.load(path)
    if is_eval(data):
        return data
    return planm.load(path)


def nothing_to_run(plan: dict) -> bool:
    return not plan["run"]["test"]


def job_name(plan: dict, issue: int | None = None) -> str:
    model = plan["model"]["id"].split("/")[-1]
    suffix = f"-issue{int(issue)}" if issue else ""
    return slug(f"{model}-{plan['target']['device']}-accuracy{suffix}")


def _tested(plan: dict, t: dict) -> str:
    test = plan["test"]
    if test["kind"] == "hub":
        return t["hub"].format(id=test["hf_id"], rev=test.get("revision"))
    if test["kind"] == "path":
        return t["path"].format(path=test["path"])
    return t["source"]


def _baseline_cell(row: dict, source: bool, t: dict) -> str:
    if row["baseline"]:
        return t["match"].format(id=row["baseline"])
    fields = ", ".join(d["field"] for d in row["differs"]) or "none"
    closest = t["closest"].format(id=row["closest"], fields=fields) if row["closest"] else ""
    return (t["nomatch_source"] if source else t["nomatch"]).format(closest=closest)


def rows(plan: dict, lang: str = "en") -> list[str]:
    """The plan as table rows: model, checkpoint, target, image, each benchmark's baseline and what is recorded."""
    t = TEXT.get(lang, TEXT["en"])
    m, target = plan["model"], plan["target"]
    source = plan["test"]["kind"] == "source"
    out = [f"| {t['model']} | `{m['id']}`, revision `{m['revision']}` |",
           f"| {t['tested']} | {_tested(plan, t)} |",
           f"| {t['target']} | {t['target_row'].format(device=target['device'], arch=target['arch'], fp8=target['fp8'], tp=target['tp'])} |",
           f"| {t['image']} | " + (f"`{plan['serving']['image']}`" if plan["serving"]["image"] else t["no_image"]) + " |"]
    out += [f"| {bl.benchmark(r['name'])['title']} ({r['questions']} questions) | {_baseline_cell(r, source, t)} |"
            for r in plan["benchmarks"]]
    out.append(f"| {t['records']} | {t['records_baseline'] if source else t['records_result']} |")
    return out


def render(record: dict, plan: dict, lang: str = "en", doc: str = "docs/launching-agent.md") -> str:
    """The plan comment of an accuracy test plan, with the marker of planrecord."""
    t = TEXT.get(lang, TEXT["en"])
    tt = planrecord.TEXT[lang] if lang in planrecord.TEXT else planrecord.TEXT["en"]
    head = [planrecord.marker(record), t["title"].format(id=record["id"]), "", t["intro"].format(n=record["seq"]), "",
            "| | |", "|---|---|",
            f"| {tt['id']} | `{record['id']}` |",
            f"| {tt['hash']} | `{record['hash']}`{tt['paren'].format(c=tt['hash_note'].format(n=planrecord.HASH_LEN))} |",
            f"| {tt['body']} | `{record['body']}`{tt['paren'].format(c=tt['body_note'].format(n=planrecord.HASH_LEN))} |",
            f"| {tt['db']} | {tt['db_note'].format(sha='`' + record['db'] + '`')} |",
            *rows(plan, lang), ""]
    folded = [f"<details><summary>{t['yaml']}</summary>", ""] + planrecord._fence(yamlio.dumps(plan, width=1000), "yaml") \
        + ["", "</details>"]
    tail = ["", t["nothing"] if nothing_to_run(plan) else t["go"].format(start=planrecord.start_comment(record["id"]), doc=doc)]
    return "\n".join(head + folded + tail) + "\n"


def report(plan: dict, lang: str = "en", plan_id: str | None = None, new: bool = False, note: str | None = None,
           doc: str = "docs/launching-agent.md") -> list[str]:
    """The intake-check comment's lines on an accuracy test plan: the plan, why a baseline does not match, what the run
    does, and the start comment of ``plan_id`` (``new`` when this check posted it; ``note`` says why there is none)."""
    t = TEXT.get(lang, TEXT["en"])
    lines = ["### Accuracy test", "", "| | |", "|---|---|", *rows(plan, lang), ""]
    for r in plan["benchmarks"]:
        if r["baseline"] is None and r["differs"]:
            lines.append(f"Why baseline `{r['closest']}` does not match for {bl.benchmark(r['name'])['title']}:")
            lines += [f"- `{d['field']}`: baseline `{bl.shown(d['have'])}`, this run `{bl.shown(d['wanted'])}`" for d in r["differs"]]
            lines.append("")
    if nothing_to_run(plan):
        lines.append(t["nothing"])
    else:
        what = "serves the checkpoint" + (" and, once, the source model" if plan["run"]["source"] else "")
        lines.append(f"The run {what} with sglang on the target machine and asks each benchmark's questions, keeping every "
                     f"question's result. Nothing is quantized. `record` proposes "
                     f"{t['records_baseline'] if plan['records'] == 'baseline' else t['records_result']}.")
        lines.append("")
        if plan_id:
            lines.append(f"- **{t['run']}**: " + t["go_plan"].format(id=plan_id, start=planrecord.start_comment(plan_id), doc=doc)
                         + (t["plan_new"].format(id=plan_id) if new else ""))
        else:
            lines.append(f"- **{t['run']}**: " + t["go_no_id"].format(why=t["plan_why"][note or "no_record"], doc=doc))
    return lines
