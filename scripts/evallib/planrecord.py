"""Plan records: the comment the intake-check workflow posts once for each new version of a request's plan, and what ties
a start comment to one of them. See docs/launching-agent.md.

A plan record is a comment by github-actions[bot] that nobody edited, whose first line is the marker
``<!-- agent-quant:plan id=<issue>-<n> hash=... body=... db=... revision=... -->``. The id's sequence number is one more
than the highest one on the issue, so the ids are rebuilt from the comments and nothing else keeps state. The hash covers
the plan without its dates; the other fields are the inputs that made it: the issue body, the commit of main whose database
was used, and the model's revision on the HuggingFace Hub. A run rebuilds the plan from those inputs and starts only when
the hash matches. The YAML the comment shows is for people; nothing reads it back.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import db as dbmod
from . import l10n, yamlio
from .common import REPO_ROOT, QuantError

BOT = "github-actions[bot]"
TAG = "agent-quant:plan"
HASH_LEN = 12
DATE_KEYS = ("created", "date")
MARKER_RE = re.compile(rf"<!-- {TAG} id=(\d+)-(\d+) hash=([0-9a-f]{{{HASH_LEN}}}) body=([0-9a-f]{{{HASH_LEN}}}) "
                       r"db=([0-9a-f]{40}|unknown) revision=([0-9a-f]{40}|unknown) -->")
START_KEYWORD = "/run-quant"
# The start comment that skips the soft items of the launch whitelist (docs/launching-agent.md). It contains START_KEYWORD,
# so whatever refuses or makes inert the start keyword covers it too.
FORCE_KEYWORD = f"{START_KEYWORD}-force"
START_RE = re.compile(rf"{re.escape(START_KEYWORD)}(-force)? plan (\d+)-(\d+)", re.I)
SHA_RE = re.compile(r"[0-9a-f]{40}")

TEXT = {
    "en": {
        "title": "## Quantization plan {id}",
        "intro": "Version {n} of this issue's plan. This comment is not edited after it is posted; a changed plan gets a new "
                 "comment with the next id.",
        "id": "Plan id", "hash": "Plan hash", "hash_note": "first {n} hex digits of the sha256 of the plan without its dates",
        "body": "Issue body", "body_note": "first {n} hex digits of the sha256",
        "db": "Database", "db_note": "db/ at commit {sha} of main", "model": "Model", "revision": "revision {sha}",
        "edits": "Plan edits applied", "none": "none", "edit": "{layer}={scheme} (comment {id})",
        "pipeline": "Pipeline", "pipeline_problem": "{kind} cannot do this plan, so the plan keeps {auto}",
        "yaml": "Plan YAML", "too_long": "The plan YAML is too long for a comment. It is the artifact of this workflow run: {url}",
        "no_artifact": "The plan YAML is too long for a comment, and this run has no artifact link.",
        "go": "To quantize with this plan, an owner comments only `{start}` on this issue ({doc}).",
        "unknown": "unknown", "paren": " ({c})", "comma": ", ",
    },
}
TEXT.update(l10n.extra("plan"))


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in DATE_KEYS}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def plan_hash(plan: dict) -> str:
    """The first HASH_LEN hex digits of the sha256 of the plan as canonical JSON, without its dates."""
    text = json.dumps(_strip(plan), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LEN]


def body_hash(body: str) -> str:
    return hashlib.sha256(body.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:HASH_LEN]


def marker(record: dict) -> str:
    return (f"<!-- {TAG} id={record['id']} hash={record['hash']} body={record['body']} db={record['db']} "
            f"revision={record['revision']} -->")


def records(facts: dict) -> list[dict]:
    """The issue's plan records, oldest first: comments by github-actions[bot] that nobody edited, whose first line is a
    marker for this issue. A marker in anyone else's comment, or in an edited one, is no record."""
    out = []
    for c in facts["comments"]:
        first = (c["body"] or "").split("\n", 1)[0].strip()
        match = MARKER_RE.fullmatch(first)
        if not match or c["author"] != BOT or not c["bot"] or c["editor"] or int(match.group(1)) != facts.get("number"):
            continue
        out.append({"id": f"{int(match.group(1))}-{int(match.group(2))}", "seq": int(match.group(2)), "hash": match.group(3),
                    "body": match.group(4), "db": match.group(5), "revision": match.group(6), "comment": c["id"], "at": c["at"]})
    return out


def next_id(found: list[dict], issue: int) -> str:
    """One more than the highest sequence number on the issue. Only deleting the newest plan comment lets its id be given
    again, and a start comment counts only for a plan comment older than itself, so an earlier start never names the new one."""
    return f"{int(issue)}-{max((r['seq'] for r in found), default=0) + 1}"


def latest(found: list[dict]) -> dict | None:
    return max(found, key=lambda r: r["seq"]) if found else None


def start_comment(plan_id: str) -> str:
    """The start comment that names a plan id, as an owner writes it."""
    return f"{START_KEYWORD} plan {plan_id}"


def force_comment(plan_id: str) -> str:
    """The force start comment that names a plan id, as an owner writes it."""
    return f"{FORCE_KEYWORD} plan {plan_id}"


def _start_match(text: str) -> re.Match | None:
    return START_RE.fullmatch((text or "").replace("\r\n", "\n").strip())


def parse_start(text: str) -> tuple[int, int] | None:
    """(issue, sequence) of a start comment that is exactly ``/run-quant plan <issue>-<n>`` or
    ``/run-quant-force plan <issue>-<n>``, else None."""
    match = _start_match(text)
    return (int(match.group(2)), int(match.group(3))) if match else None


def forced(text: str) -> bool:
    """Whether a start comment is exactly ``/run-quant-force plan <issue>-<n>``, a force start."""
    match = _start_match(text)
    return bool(match and match.group(1))


def db_commit(root: Path = REPO_ROOT) -> str:
    """The commit checked out at ``root``, or "unknown" when git cannot tell."""
    try:
        got = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
    except OSError:
        return "unknown"
    sha = got.stdout.strip()
    return sha if got.returncode == 0 and SHA_RE.fullmatch(sha) else "unknown"


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def same_database(a: Path, b: Path) -> bool:
    return _tree(Path(a) / "db") == _tree(Path(b) / "db")


def database_at(commit: str, root: Path = REPO_ROOT) -> tuple[dbmod.Database, Path]:
    """The database as it was at a commit, read with ``git archive`` from the repository that holds ``root``, and the
    directory it was unpacked to (the caller removes it). A run's export of main lies inside the worker's checkout, so
    git finds the commit there once main is fetched."""
    if not SHA_RE.fullmatch(commit or ""):
        raise QuantError("the plan records no database commit")
    tmp = Path(tempfile.mkdtemp(prefix="aq-db-"))
    try:
        # git archive reads `db` relative to the directory it runs in, and a run's export lies below the top of the checkout.
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=30)
        where = top.stdout.strip() if top.returncode == 0 else str(root)
        archive = subprocess.run(["git", "-C", where, "archive", "--format=tar", commit, "db"], capture_output=True, timeout=120)
        if archive.returncode != 0:
            raise QuantError(f"commit {commit[:12]} of the database is not in this checkout; fetch main and try again")
        unpack = subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive.stdout, capture_output=True, timeout=120)
        if unpack.returncode != 0:
            raise QuantError(f"the database of commit {commit[:12]} could not be unpacked")
        return dbmod.load(tmp), tmp
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise QuantError("git is needed to read the database of the plan's commit") from exc
    except QuantError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _fence(text: str, lang: str) -> list[str]:
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return [f"{fence}{lang}", text.rstrip("\n"), fence]


def render(record: dict, plan: dict, applied: list[dict], pipeline_problem: str | None, lang: str = "en",
           artifact_url: str = "", doc: str = "docs/launching-agent.md", max_len: int = 60000) -> str:
    """The plan comment. Every value in it is the marker's, a database id, a GitHub login or a comment id; with the YAML
    over ``max_len`` the comment links the workflow's artifact instead."""
    t = TEXT[lang]
    m = plan["model"]
    rev = record["revision"]
    edits = ", ".join(t["edit"].format(layer=e["layer"], scheme=e["scheme"], id=e["id"]) for e in applied) or t["none"]
    pipeline = (plan.get("pipeline") or {}).get("kind") or t["unknown"]
    if pipeline_problem:
        pipeline = t["pipeline_problem"].format(kind=pipeline_problem, auto=pipeline)
    head = [marker(record), t["title"].format(id=record["id"]), "", t["intro"].format(n=record["seq"]), "",
            "| | |", "|---|---|",
            f"| {t['id']} | `{record['id']}` |",
            f"| {t['hash']} | `{record['hash']}`{t['paren'].format(c=t['hash_note'].format(n=HASH_LEN))} |",
            f"| {t['body']} | `{record['body']}`{t['paren'].format(c=t['body_note'].format(n=HASH_LEN))} |",
            f"| {t['db']} | {t['db_note'].format(sha='`' + record['db'] + '`')} |",
            f"| {t['model']} | `{m.get('id')}`{t['comma']}{t['revision'].format(sha='`' + rev + '`')} |",
            f"| {t['edits']} | {edits} |",
            f"| {t['pipeline']} | {pipeline} |", ""]
    tail = ["", t["go"].format(start=start_comment(record["id"]), doc=doc)]
    folded = [f"<details><summary>{t['yaml']}</summary>", ""] + _fence(yamlio.dumps(plan, width=1000), "yaml") + ["", "</details>"]
    text = "\n".join(head + folded + tail) + "\n"
    if len(text) <= max_len:
        return text
    link = t["too_long"].format(url=artifact_url) if artifact_url else t["no_artifact"]
    return "\n".join(head + [link] + tail) + "\n"
