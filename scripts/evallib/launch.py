"""The launch check: whether an evaluation starts, and who started it.

An evaluation starts in one of two ways, and never from text of an issue:

* an owner (intake/owners.yml) comments exactly `/run-eval plan <issue>-<n>` on the Agent_Eval issue, after the plan comment of
  that id, and the plan rebuilds to the hash the comment carries (the database and the issue body have not changed);
* the request is an `aeval-request` block of Agent_Quant, its `requested_by.plan_hash` equals the hash in the plan comment of
  the Quant issue's plan, an owner started that plan on the Quant issue (`/run-quant plan <issue>-<n>` after the plan
  comment), and the request fits intake/launch.yml (model, machine, benchmark, question count).

Every other request, a human-filed issue included, waits for the approver. The decision comes from the record GitHub keeps
(who wrote each comment, who last edited it), never from what a comment says about itself. See docs/launching-agent.md.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import hosts as hostmod
from . import planrecord, yamlio
from .common import REPO_ROOT, EvalError

LAUNCH_PATH = "intake/launch.yml"
OWNERS_PATH = "intake/owners.yml"
LOGIN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}")
QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      number state body createdAt lastEditedAt
      comments(last: 100) {
        nodes { databaseId body createdAt author { __typename login } editor { __typename login } }
      }
    }
  }
}
"""

Runner = Callable[..., subprocess.CompletedProcess]


def load_settings(root: Path = REPO_ROOT) -> dict:
    data = yamlio.load(Path(root) / LAUNCH_PATH) or {}
    wl = data.get("whitelist")
    if not isinstance(wl, dict):
        raise EvalError(f"{LAUNCH_PATH}: needs a whitelist")
    for name in ("models", "machines", "benchmarks"):
        if not isinstance(wl.get(name), list) or not wl[name]:
            raise EvalError(f"{LAUNCH_PATH}: whitelist.{name} must be a non-empty list")
    if not LOGIN_RE.fullmatch(str(data.get("approver") or "")):
        raise EvalError(f"{LAUNCH_PATH}: approver must be a GitHub login")
    for name in ("quant", "eval"):
        if not isinstance(data.get(name), dict) or not data[name].get("start") or not data[name].get("plan_tag"):
            raise EvalError(f"{LAUNCH_PATH}: {name} needs start and plan_tag")
    if not isinstance(data["quant"].get("repos"), list) or not data["quant"]["repos"]:
        raise EvalError(f"{LAUNCH_PATH}: quant.repos must be a non-empty list")
    return data


def settings_problems(settings: dict, hosts: dict) -> list[str]:
    out = []
    runnable = hostmod.with_run_settings(hosts)
    for name in settings["whitelist"]["machines"]:
        if name not in runnable:
            out.append(f"{LAUNCH_PATH}: whitelist.machines has {name}, which has no run settings in infra/hosts.yml")
    return out


def load_owners(root: Path = REPO_ROOT) -> list[str]:
    data = yamlio.load(Path(root) / OWNERS_PATH) or {}
    owners = data.get("owners")
    if not isinstance(owners, list) or not owners or not all(isinstance(o, str) and LOGIN_RE.fullmatch(o) for o in owners):
        raise EvalError(f"{OWNERS_PATH}: owners must be a non-empty list of GitHub logins; a bot cannot be an owner")
    if data.get("trusted_reporters"):
        raise EvalError(f"{OWNERS_PATH}: trusted_reporters must stay empty: nothing starts a run without an owner's start comment")
    return owners


def _actor(node: Any) -> tuple[str, bool]:
    if not isinstance(node, dict) or not isinstance(node.get("login"), str):
        return "", False
    login = node["login"]
    bot = node.get("__typename") == "Bot" or login.endswith("[bot]")
    return (f"{login}[bot]" if bot and not login.endswith("[bot]") else login), bot


def _comment_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).isdigit():
        raise EvalError(f"the issue record has a comment without a numeric id: {value!r}")
    return int(value)


def facts_from_graphql(issue: dict) -> dict:
    comments = []
    for node in (issue.get("comments") or {}).get("nodes") or []:
        author, bot = _actor(node.get("author"))
        editor, _ = _actor(node.get("editor"))
        comments.append({"id": _comment_id(node.get("databaseId")), "author": author, "bot": bot, "editor": editor,
                         "at": node.get("createdAt") or "", "body": node.get("body") or ""})
    return {"number": issue.get("number"), "state": str(issue.get("state") or "").lower(), "body": issue.get("body") or "",
            "created_at": issue.get("createdAt") or "", "edited_at": issue.get("lastEditedAt") or "", "comments": comments}


def load_facts(path: Path) -> dict:
    """An issue's record from a file: the issue node of the GraphQL query, the whole response, or facts with a comments list
    of ``{id, author, bot, editor, at, body}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = ((data["data"].get("repository") or {}).get("issue")) or {}
    if isinstance(data, dict) and isinstance(data.get("comments"), dict):
        return facts_from_graphql(data)
    if not isinstance(data, dict) or not isinstance(data.get("comments"), list):
        raise EvalError(f"{path}: not an issue record (expected the GraphQL issue node or facts with a comments list)")
    facts = {"number": data.get("number"), "state": str(data.get("state") or "").lower(), "body": data.get("body") or "",
             "created_at": data.get("created_at") or "", "edited_at": data.get("edited_at") or "", "comments": []}
    for c in data["comments"]:
        author = str(c.get("author") or "")
        facts["comments"].append({"id": _comment_id(c.get("id")), "author": author,
                                  "bot": bool(c.get("bot")) or author.endswith("[bot]"), "editor": str(c.get("editor") or ""),
                                  "at": c.get("at") or "", "body": c.get("body") or ""})
    return facts


def fetch_facts(repo: str, number: int, run: Runner = subprocess.run) -> dict:
    """The issue's record, read with gh as the account gh is logged in with (GH_TOKEN)."""
    owner, name = repo.split("/", 1)
    result = run(["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"owner={owner}", "-f", f"name={name}",
                  "-F", f"number={number}"], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        last = [x for x in (result.stderr or "").splitlines() if x.strip()]
        raise EvalError(f"gh api graphql could not read {repo}#{number}: {last[-1] if last else 'no error message'}")
    try:
        data = json.loads(result.stdout)
    except ValueError as exc:
        raise EvalError(f"gh api graphql returned something other than JSON for {repo}#{number}") from exc
    issue = (((data.get("data") or {}).get("repository") or {}).get("issue")) if isinstance(data, dict) else None
    if not isinstance(issue, dict):
        raise EvalError(f"{repo}#{number}: no such issue, or gh cannot read it")
    return facts_from_graphql(issue)


def _time(stamp: Any) -> datetime:
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvalError(f"the issue record has a time that is not ISO 8601: {stamp!r}") from exc
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def counts(comment: dict, owners: list[str]) -> bool:
    """Whether a comment can start a run: an owner wrote it, no bot, and nobody else edited it."""
    folded = {o.casefold() for o in owners}
    author = comment["author"]
    if comment["bot"] or author.endswith("[bot]") or author.casefold() not in folded:
        return False
    return not comment["editor"] or comment["editor"].casefold() == author.casefold()


def owner_start(facts: dict, owners: list[str], record: dict | None, keyword: str) -> dict | None:
    """The newest start comment of an owner that names ``record``'s plan and was written after the plan comment."""
    if record is None:
        return None
    best = None
    for c in facts["comments"]:
        parsed = planrecord.parse_start(c["body"], keyword)
        if parsed is None or f"{parsed[0]}-{parsed[1]}" != record["id"] or not counts(c, owners):
            continue
        if _time(c["at"]) <= _time(record["at"]):
            continue
        best = c
    return best


def whitelist_problems(req: dict, settings: dict, hosts: dict) -> list[str]:
    wl, out = settings["whitelist"], []
    machine = hosts["machines"].get(req["machine"]) or {}
    if not hostmod.model_listed(req["model"], wl["models"], machine):
        out.append(f"the model {req['model']} is not on the whitelist")
    if req["machine"] not in wl["machines"]:
        out.append(f"the machine {req['machine']} is not on the whitelist")
    for b in req["benchmarks"]:
        if b not in wl["benchmarks"]:
            out.append(f"the benchmark {b} is not on the whitelist")
    if int(req["questions"]) > int(wl.get("max_questions", 0)):
        out.append(f"{req['questions']} questions are more than the whitelist's {wl.get('max_questions')}")
    return out


def quant_reasons(req: dict, settings: dict, owners: list[str], quant_facts: dict | None) -> tuple[list[str], dict | None]:
    """Why a Quant request does not start by itself ([] when it does) and the Quant start comment that started its plan."""
    by, quant = req["requested_by"], settings["quant"]
    if by["repo"] not in quant["repos"]:
        return [f"{by['repo']} is not a repository whose requests may start by themselves"], None
    if quant_facts is None:
        return [f"the Quant issue {by['repo']}#{by['issue']} could not be read, so its plan and start comment are not verified"], None
    records = [r for r in planrecord.records(quant_facts, quant["plan_tag"]) if r["id"] == by["plan"]]
    if not records:
        return [f"the Quant issue has no plan comment {by['plan']} by github-actions[bot]"], None
    record = records[-1]
    if record["hash"] != by["plan_hash"]:
        return [f"requested_by.plan_hash {by['plan_hash']} is not the hash {record['hash']} of Quant plan {by['plan']}"], None
    start = owner_start(quant_facts, owners, record, quant["start"])
    if start is None:
        return [f"no owner started Quant plan {by['plan']} on the Quant issue (a comment `{planrecord.start_comment(by['plan'], quant['start'])}` after the plan comment)"], None
    return [], start


def decide(issue: dict, facts: dict, req: dict, plan: dict, settings: dict, hosts: dict, owners: list[str],
           quant_facts: dict | None) -> dict:
    """The decision: ``run`` (with how it was started) or ``wait`` (for whom, and why)."""
    ev = settings["eval"]
    plan_hash = planrecord.plan_hash(plan)
    records = planrecord.records(facts, ev["plan_tag"])
    waiting = {"action": "wait", "plan_hash": plan_hash, "approver": settings["approver"], "reasons": [], "trigger": None,
               "plan_id": None}
    if not plan["run"]["test"]:
        return {**waiting, "action": "none", "reasons": ["the database already has every baseline asked for: nothing to run"]}
    bad = whitelist_problems(req, settings, hosts)
    # 1. An owner's start comment on this issue, for the newest plan record that still equals the plan.
    for record in sorted(records, key=lambda r: r["seq"], reverse=True):
        start = owner_start(facts, owners, record, ev["start"])
        if start is None:
            continue
        if record["hash"] != plan_hash:
            waiting["reasons"].append(f"an owner started plan {record['id']}, but the plan now has hash {plan_hash}, not "
                                      f"{record['hash']}: the database or the issue changed; the check posts a new plan")
            break
        if record["body"] != planrecord.body_hash(issue["body"]):
            waiting["reasons"].append(f"the issue body changed after plan {record['id']} was posted")
            break
        return {**waiting, "action": "run", "trigger": "owner-start", "plan_id": record["id"], "reasons": [],
                "started_by": start["author"]}
    # 2. A Quant request that an owner already started on the Quant issue.
    if req["origin"] == "quant":
        why, start = quant_reasons(req, settings, owners, quant_facts)
        why += bad
        if not why:
            return {**waiting, "action": "run", "trigger": "quant-start", "plan_id": req["requested_by"]["plan"],
                    "started_by": start["author"], "reasons": []}
        waiting["reasons"] += why
    else:
        waiting["reasons"].append("a request filed by a person waits for the approver: an owner starts it with "
                                  f"`{planrecord.start_comment(planrecord.latest(records)['id'] if records else '<issue>-<n>', ev['start'])}`")
    return waiting


def neutralize(text: str) -> str:
    """Issue text shown in a comment: no mention, no start keyword, no markup that reaches a shell or a parser."""
    return re.sub(r"[`@<>\\\n\r]", " ", text or "")[:200]


def summary(decision: dict) -> list[str]:
    if decision["action"] == "run":
        return [f"start: plan {decision['plan_id']} (hash {decision['plan_hash']}), started by {decision['started_by']} "
                f"({decision['trigger']})"]
    if decision["action"] == "none":
        return ["nothing to run: " + decision["reasons"][0]]
    return [f"wait for the approver {decision['approver']}: " + "; ".join(decision["reasons"])]


def load_addresses(root: Path = REPO_ROOT) -> dict[str, str]:
    path = Path(root) / ".aq-hosts.yml"
    return {str(k): str(v) for k, v in (yamlio.load(path) or {}).items()} if path.is_file() else {}


def machines_lines(hosts: dict, settings: dict, addresses: dict[str, str]) -> list[str]:
    jump = hosts.get("jump_host") or {}
    out = [f"jump host {jump.get('alias')} (worker {jump.get('worker')}); machines:"]
    for name, m in hosts["machines"].items():
        run = "run settings" if hostmod.has_run_settings(m) else "machine only"
        auto = "unattended" if name in settings["whitelist"]["machines"] else "approver"
        out.append(f"  {name:11} {m['device']:7} {m['ssh_user']}@{addresses.get(name, '(address in .aq-hosts.yml)')}  {run}"
                   + (f", {auto}, GPUs {','.join(map(str, m['gpus']))}" if hostmod.has_run_settings(m) else ""))
    return out
