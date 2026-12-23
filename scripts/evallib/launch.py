"""The launch check: whether a start comment on a request issue starts a run, waits for the approver, or starts
nothing, and the guard that every comment a run posts goes through. See docs/launching-agent.md.

The check decides from the record GitHub keeps: who wrote each comment, who last edited it, and when the issue body
was last edited. No text from the issue reaches the comments it writes, which hold only fixed sentences, field
labels and values that matched the whitelist exactly.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
import string
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import db as dbmod
from . import evalplan, intake, l10n, planrecord, planreport, yamlio
from . import plan as planm
from .common import REPO_ROOT, QuantError

START_KEYWORD = planrecord.START_KEYWORD
FORCE_KEYWORD = planrecord.FORCE_KEYWORD
# Words that start an agent when a comment contains them; no comment a run posts may contain one. FORCE_KEYWORD contains
# START_KEYWORD.
TRIGGER_WORDS = (START_KEYWORD, "@cursor", "@codex", "@claude")
# The start comments the intake-check comments write in backticks for an owner to copy, plain or force. github-actions[bot]
# posts them, and neither the Automation nor the launch check counts a bot's comment.
COPY_START_RE = re.compile(rf"`{re.escape(START_KEYWORD)}(?:-force)? plan \d+-\d+`")
SOFT_ITEMS = ("the model list, the machine's source and output directories (for a plain path under /mnt/md0 or /dev/shm), "
              "the pipeline and image lists, Constraints and notes, and plan edits")
ANSWER_TAG = "agent-quant:launch"
ANSWER_RE = re.compile(r"<!-- agent-quant:launch answered=(\d+) -->")
LOGIN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}")
REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}")
RUN_URL_RE = re.compile(r"https://cursor\.com/agents/[A-Za-z0-9_-]+")
PLACEHOLDERS = {"model", "device", "pipeline", "issue"}
FREE_TEXT = ("revision", "preferences", "acceptance", "paths", "images", "notes")
# An accuracy test pins the source model's revision in its plan, so its request may name one.
ACCURACY_TEXT = ("revision",)
# Every job container mounts MOUNT and shares the host's /dev/shm (docker run --ipc=host).
SEEN_DIRS = (intake.MOUNT + "/", "/dev/shm/")
SEEN_ROOTS = (intake.MOUNT, "/dev/shm")
# Every machine has the route keys and may have host_ids; only a machine on whitelist.machines needs the run keys.
ROUTE_KEYS = ("device", "ssh_user")
RUN_KEYS = ("models", "gpus", "quant_images", "eval_images", "source_dirs", "output_dirs", "source", "output", "work_dir",
            "port")
MACHINE_KEYS = ("host_ids", *ROUTE_KEYS, *RUN_KEYS)
JUMP_KEYS = ("alias", "worker", "identity_file")
HOST_ID_RE = re.compile(r"[0-9a-f]{16}")
SSH_USER_RE = re.compile(r"[a-z_][a-z0-9_.-]{0,31}")
WORKER_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?")
KEY_PATH_RE = re.compile(r"~?(/[A-Za-z0-9._-]+)+")
HOST_NAME_RE = re.compile(r"(?=.{1,253}\Z)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*")
# The untracked file of the checkout that gives `launch machines` the addresses (.gitignore lists it).
HOSTS_FILE = ".aq-hosts.yml"
# Names that other machines have too, so they never identify a machine.
LOOPBACK_NAMES = {"localhost", "localhost4", "localhost6", "ip6-localhost", "ip6-loopback"}
PLAIN_PATH_RE = re.compile(r"(/[A-Za-z0-9._-]+)+")
MAX_COMMENT = 60000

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
Verifier = Callable[[dict, dict], dict]


class Soft(str):
    """A reason that a force start skips (SOFT_ITEMS): the model is not on the model list; a path lies outside the
    machine's source_dirs or output_dirs but is a plain path under /mnt/md0 or /dev/shm; a pipeline or an image is not on
    its list; Constraints and notes is not empty; a plan edit is not on whitelist.plan_edits. Every other reason holds a
    force start as it holds any start."""


def load_owners(root: Path = REPO_ROOT) -> list[str]:
    data = yamlio.load(root / intake.OWNERS_PATH) or {}
    owners = data.get("owners")
    if not isinstance(owners, list) or not owners or not all(isinstance(o, str) and LOGIN_RE.fullmatch(o) for o in owners):
        raise QuantError(f"{intake.OWNERS_PATH}: owners must be a non-empty list of GitHub logins; a bot cannot be an owner")
    if data.get("trusted_reporters"):
        raise QuantError(f"{intake.OWNERS_PATH}: trusted_reporters must stay empty: nothing starts a run without an "
                         "owner's start comment")
    return owners


def _template_problems(name: str, template: Any) -> list[str]:
    if not isinstance(template, str) or not template.startswith("/") or any(c.isspace() for c in template):
        return [f"{name} must be an absolute path without whitespace"]
    try:
        used = {field for _, field, _, _ in string.Formatter().parse(template) if field is not None}
    except ValueError:
        return [f"{name} has an unbalanced brace"]
    return [f"{name} may use only {{{'}, {'.join(sorted(PLACEHOLDERS))}}}"] if used - PLACEHOLDERS else []


def plain_path(path: str) -> bool:
    """An absolute path of letters, digits, '.', '_' and '-' between single slashes, with no . or .. part."""
    return bool(PLAIN_PATH_RE.fullmatch(path)) and not {".", ".."} & set(path.split("/"))


def under(path: str, dirs: list[str]) -> bool:
    """Whether ``path``, less a trailing slash, is a plain path inside one of ``dirs``."""
    path = path.rstrip("/")
    return plain_path(path) and any(path.startswith(d + "/") for d in dirs)


def _images(value: Any, spec: dict) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) and re.fullmatch(spec["pattern"], v) for v in value)


def _machine_problems(name: str, machine: dict, specs: dict, pipelines: list[str], taken: dict | None = None,
                      runs: bool = True) -> list[str]:
    """What is wrong with one entry under machines; ``pipelines`` are the whitelisted ones, which each need an image.
    ``taken`` maps each host id seen so far to the entry that lists it, so that no id names two machines. A machine that
    ``runs`` (one on whitelist.machines) needs the run settings; any other may leave them all out."""
    out = []
    unknown = sorted(str(k) for k in set(machine) - set(MACHINE_KEYS))
    if "image" in unknown:
        out.append(f"{name}.image was split into quant_images, per pipeline, and eval_images")
    elif unknown:
        out.append(f"{name} has settings that intake/launch.yml does not use: {', '.join(unknown)}")
    devices = intake.option_values(specs["device"])
    if machine.get("device") not in devices:
        out.append(f"{name}.device must be the machine's GPU as a value of the {specs['device']['label']} field: "
                   f"{', '.join(devices)}")
    user = machine.get("ssh_user")
    if not isinstance(user, str) or not SSH_USER_RE.fullmatch(user):
        out.append(f"{name}.ssh_user must be the user the jump host logs in as: lowercase letters, digits, '_', '.' and '-'")
    ids = machine.get("host_ids")
    if ids is not None:
        if not isinstance(ids, list) or not ids or len(set(map(str, ids))) != len(ids) \
                or not all(isinstance(i, str) and HOST_ID_RE.fullmatch(i) for i in ids):
            out.append(f"{name}.host_ids must list distinct host ids, each the first 16 hex digits (lowercase) of the sha256 "
                       "of a host name")
        elif taken is not None:
            for i in ids:
                if taken.setdefault(i, name) != name:
                    out.append(f"{name}.host_ids lists {i}, which {taken[i]}.host_ids lists too")
    if runs or set(machine) & set(RUN_KEYS):
        out += _run_problems(name, machine, specs, pipelines)
    return out


def _run_problems(name: str, machine: dict, specs: dict, pipelines: list[str]) -> list[str]:
    """What is wrong with the run settings of one entry under machines."""
    out = []
    models = machine.get("models")
    if models is not None and models != ["*"] \
            and not (isinstance(models, list) and all(isinstance(m, str) and intake.HF_ID_RE.fullmatch(m) for m in models)):
        out.append(f"{name}.models must be [\"*\"] or list HuggingFace ids")
    gpus = machine.get("gpus")
    if not isinstance(gpus, list) or not gpus or len(set(map(str, gpus))) != len(gpus) \
            or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g <= 7 for g in gpus):
        out.append(f"{name}.gpus must list distinct GPU indices from 0 to 7")
    quant = machine.get("quant_images")
    if not isinstance(quant, dict) \
            or not all(k in planm.QUANTIZING and _images(v, specs["quant_image"]) for k, v in quant.items()):
        out.append(f"{name}.quant_images must map pipelines ({', '.join(planm.QUANTIZING)}) to lists of image names")
    elif [p for p in pipelines if p not in quant]:
        out.append(f"{name}.quant_images needs images for {', '.join(p for p in pipelines if p not in quant)}")
    if not _images(machine.get("eval_images"), specs["eval_image"]):
        out.append(f"{name}.eval_images must list image names")
    for key in ("source_dirs", "output_dirs"):
        dirs = machine.get(key)
        if not isinstance(dirs, list) or not dirs \
                or not all(isinstance(d, str) and plain_path(d) and (d in SEEN_ROOTS or d.startswith(SEEN_DIRS)) for d in dirs):
            out.append(f"{name}.{key} must list directories under {intake.MOUNT} or /dev/shm, the directories the job's "
                       "containers see")
    for key in ("source", "output", "work_dir"):
        out += _template_problems(f"{name}.{key}", machine.get(key))
    for key, dirs in (("source", "source_dirs"), ("output", "output_dirs")):
        template, inside = machine.get(key), machine.get(dirs)
        if isinstance(template, str) and isinstance(inside, list) \
                and not any(isinstance(d, str) and template.startswith(d + "/") for d in inside):
            out.append(f"{name}.{key} must lie under one of {name}.{dirs}")
    port = machine.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 1024 <= port <= 65535:
        out.append(f"{name}.port must be a port number from 1024 to 65535")
    return out


def _jump_problems(jump: Any, specs: dict, machines: dict) -> list[str]:
    """What is wrong with jump_host, the host that reaches every machine with ssh."""
    if not isinstance(jump, dict):
        return ["jump_host must hold the alias, worker and identity_file of the host that reaches the machines with ssh"]
    out = []
    unknown = sorted(str(k) for k in set(jump) - set(JUMP_KEYS))
    if unknown:
        out.append(f"jump_host has settings that intake/launch.yml does not use: {', '.join(unknown)}")
    alias = jump.get("alias")
    if not isinstance(alias, str) or not re.fullmatch(specs["machine"]["pattern"], alias):
        out.append("jump_host.alias must be an SSH alias")
    elif alias in machines:
        out.append(f"jump_host.alias {alias} must not be one of the machines: no job runs on the jump host")
    worker = jump.get("worker")
    if not isinstance(worker, str) or not WORKER_RE.fullmatch(worker):
        out.append("jump_host.worker must be the jump host's Cursor worker id: its first 8 hex digits (lowercase), "
                   "or the whole id")
    key = jump.get("identity_file")
    if not isinstance(key, str) or not KEY_PATH_RE.fullmatch(key) or key.endswith(".pub"):
        out.append("jump_host.identity_file must be the path of the private key on the jump host, absolute or under ~/, "
                   "of letters, digits, '.', '_', '-' and '/'")
    return out


def load_settings(schema: dict, root: Path = REPO_ROOT) -> dict:
    """intake/launch.yml, checked against the form: every whitelisted value must be one the form can produce, every
    whitelisted pipeline one whose job quantizes (the plan chooses it), each machine names its GPU and the user the jump
    host logs in as, and each whitelisted machine's defaults must be values its own settings allow."""
    data = yamlio.load(root / intake.LAUNCH_PATH) or {}
    specs = {f["id"]: f for f in intake.fields(schema)}
    problems: list[str] = []
    if not isinstance(data.get("approver"), str) or not LOGIN_RE.fullmatch(data["approver"]):
        problems.append("approver must be one name of letters, digits and hyphens")
    whitelist = data.get("whitelist") if isinstance(data.get("whitelist"), dict) else {}
    for key, field in (("devices", "device"), ("goals", "goal"), ("objectives", "objective"),
                       ("actions", "action"), ("validation", "validation"), ("allowed_ops", "allowed_ops")):
        allowed = intake.option_values(specs[field])
        got = whitelist.get(key)
        if not isinstance(got, list) or not all(v in allowed for v in got):
            problems.append(f"whitelist.{key} must list values of the {specs[field]['label']} field: {', '.join(allowed)}")
    got = whitelist.get("pipelines")
    if not isinstance(got, list) or not all(v in planm.QUANTIZING for v in got):
        problems.append(f"whitelist.pipelines must list pipelines whose job quantizes: {', '.join(planm.QUANTIZING)}")
    benchmarks = whitelist.get("benchmarks", [])
    if not isinstance(benchmarks, list) or not all(v in intake.option_values(specs["benchmarks"]) for v in benchmarks):
        problems.append(f"whitelist.benchmarks must list values of the {specs['benchmarks']['label']} field: "
                        f"{', '.join(intake.option_values(specs['benchmarks']))}")
    ops = specs["allowed_ops"]
    flagged = {intake.option_values(ops)[ops["options"].index(o)] for o in ops.get("flagged_options", [])}
    if flagged & set(whitelist.get("allowed_ops") or []):
        problems.append("whitelist.allowed_ops cannot hold an operation the form flags")
    edits = whitelist.get("plan_edits") if isinstance(whitelist.get("plan_edits"), dict) else {}
    layers, schemes = edits.get("layers"), edits.get("schemes")
    if not isinstance(layers, list) or not all(v in planreport.EDIT_LAYERS for v in layers):
        problems.append(f"whitelist.plan_edits.layers must list layers from: {', '.join(planreport.EDIT_LAYERS)}")
    if not isinstance(schemes, list) or not all(isinstance(v, str) and re.fullmatch(r"[a-z0-9_]+", v) for v in schemes):
        problems.append("whitelist.plan_edits.schemes must list scheme ids from db/schemes.yml, or keep")
    models = whitelist.get("models")
    if not isinstance(models, list) or not all(isinstance(m, str) and intake.HF_ID_RE.fullmatch(m) for m in models):
        problems.append("whitelist.models must list HuggingFace ids")
    repos = whitelist.get("upload_repos")
    if not isinstance(repos, list) or not all(isinstance(r, str) and intake.HF_ID_RE.fullmatch(r) for r in repos):
        problems.append("whitelist.upload_repos must list HuggingFace repository ids")
    if "gpus" in whitelist:
        problems.append("whitelist.gpus moved to machines.<name>.gpus: each machine lists the GPUs a run may use")
    machines = data.get("machines") if isinstance(data.get("machines"), dict) else {}
    names = whitelist.get("machines")
    if not isinstance(names, list) or not all(isinstance(m, str) and re.fullmatch(specs["machine"]["pattern"], m) for m in names):
        problems.append("whitelist.machines must list SSH aliases")
        names = []
    pipelines = [p for p in whitelist.get("pipelines") or [] if isinstance(p, str)]
    for name in names:
        if not isinstance(machines.get(name), dict):
            problems.append(f"machines.{name} is missing")
    taken: dict[str, str] = {}
    for name, machine in machines.items():
        if not isinstance(name, str) or not re.fullmatch(specs["machine"]["pattern"], name):
            problems.append(f"machines must be named by SSH aliases, not {name!r}")
        elif isinstance(machine, dict):
            problems += _machine_problems(f"machines.{name}", machine, specs, pipelines, taken, runs=name in names)
        elif name not in names:
            problems.append(f"machines.{name} must hold settings")
    problems += _jump_problems(data.get("jump_host"), specs, machines)
    if problems:
        raise QuantError(f"{intake.LAUNCH_PATH}: " + "; ".join(problems))
    return data


def _actor(node: Any) -> tuple[str, bool]:
    """(login, whether it is a bot). GraphQL gives a bot's login without the "[bot]" that GitHub shows."""
    if not isinstance(node, dict) or not isinstance(node.get("login"), str):
        return "", False
    login = node["login"]
    bot = node.get("__typename") == "Bot" or login.endswith("[bot]")
    return (f"{login}[bot]" if bot and not login.endswith("[bot]") else login), bot


def _comment_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).isdigit():
        raise QuantError(f"the issue record has a comment without a numeric id: {value!r}")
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
    """An issue's record from a file: the issue node of the GraphQL query, the whole response, or facts as
    ``facts_from_graphql`` returns them."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = ((data["data"].get("repository") or {}).get("issue")) or {}
    if isinstance(data, dict) and isinstance(data.get("comments"), dict):
        return facts_from_graphql(data)
    if not isinstance(data, dict) or not isinstance(data.get("comments"), list):
        raise QuantError(f"{path}: not an issue record (expected the GraphQL issue node or facts with a comments list)")
    facts = {"number": data.get("number"), "state": str(data.get("state") or "").lower(), "body": data.get("body") or "",
             "created_at": data.get("created_at") or "", "edited_at": data.get("edited_at") or "", "comments": []}
    for c in data["comments"]:
        author = str(c.get("author") or "")
        facts["comments"].append({"id": _comment_id(c.get("id")), "author": author, "bot": bool(c.get("bot")) or author.endswith("[bot]"),
                                  "editor": str(c.get("editor") or ""), "at": c.get("at") or "", "body": c.get("body") or ""})
    return facts


def _last_line(text: str) -> str:
    lines = [line for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else "no error message"


def fetch_facts(repo: str, number: int, run: Runner = subprocess.run) -> dict:
    """The issue's record, read with gh as the account gh is logged in with."""
    owner, name = repo.split("/", 1)
    result = run(["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"owner={owner}", "-f", f"name={name}",
                  "-F", f"number={number}"], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise QuantError(f"gh api graphql could not read {repo}#{number}: {_last_line(result.stderr)}")
    try:
        data = json.loads(result.stdout)
    except ValueError as exc:
        raise QuantError(f"gh api graphql returned something other than JSON for {repo}#{number}") from exc
    issue = (((data.get("data") or {}).get("repository") or {}).get("issue")) if isinstance(data, dict) else None
    if not isinstance(issue, dict):
        raise QuantError(f"{repo}#{number}: no such issue, or gh cannot read it")
    return facts_from_graphql(issue)


def _time(stamp: Any) -> datetime:
    try:
        moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError as exc:
        raise QuantError(f"the issue record has a time that is not ISO 8601: {stamp!r}") from exc
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def answered(facts: dict) -> set[int]:
    """Start comments that a run has answered already, by the marker its first comment carries."""
    return {int(m) for c in facts["comments"] for m in ANSWER_RE.findall(c["body"])}


def _copies_start(comment: dict) -> bool:
    """A bot's comment whose only start keyword is in the start comment it writes for an owner to copy (COPY_START_RE),
    as the intake-check and plan comments do: no attempt to start, so no reason to give about it."""
    bot = comment["bot"] or comment["author"].endswith("[bot]")
    return bot and START_KEYWORD not in COPY_START_RE.sub("", comment["body"]).casefold()


def counts(comment: dict, owners: list[str]) -> bool:
    """Whether a comment can start a run: an owner wrote it, no bot, and nobody else edited it."""
    folded = {o.casefold() for o in owners}
    author = comment["author"]
    if comment["bot"] or author.endswith("[bot]") or author.casefold() not in folded:
        return False
    return not comment["editor"] or comment["editor"].casefold() == author.casefold()


def layout_reasons(body: str, schema: dict) -> list[str]:
    """Text a whitelisted request may not have: anything outside the form's sections, and lines in a checkbox
    section that are not its checkboxes."""
    out = []
    text = body.replace("\r\n", "\n")
    if "<!--" in text:
        out.append("The body has an HTML comment, which GitHub does not show")
    specs = intake.headings(schema)
    found, _ = intake.sections(text)
    first = next((i for i, line in enumerate(text.split("\n")) if intake._HEADING_RE.match(line)), None)
    if any(line.strip() for line in text.split("\n")[:first]):
        out.append("The body has text above its first ### heading")
    if any(label not in specs for label in found):
        out.append("The body has a ### section that the form does not have")
    for label, section in found.items():
        spec = specs.get(label)
        if not spec or spec["type"] != "checkboxes":
            continue
        for line in intake._COMMENT_RE.sub("", section).splitlines():
            match = intake._TICK_RE.match(line)
            if line.strip() and not (match and match.group(2) in spec["options"]):
                out.append(f"{label}: has lines other than its checkboxes")
                break
    return out


def _listed(items: list, word: str = "or") -> str:
    """``items`` in a sentence: "a", "a or b", "a, b or c"; "none" for no items."""
    items = [str(i) for i in items]
    return f"{', '.join(items[:-1])} {word} {items[-1]}" if len(items) > 1 else (items[0] if items else "none")


def _labels(schema: dict) -> tuple[Callable[[str], str], Callable[[str, list], str]]:
    """A field's label, and the form's option texts for a list of its values."""
    specs = {f["id"]: f for f in intake.fields(schema)}

    def label(fid: str) -> str:
        return specs[fid]["label"]

    def options(fid: str, allowed: list) -> str:
        spec = specs[fid]
        return "; ".join(spec["options"][intake.option_values(spec).index(v)] for v in allowed) or "none"

    return label, options


def machine_settings(values: dict, settings: dict) -> dict | None:
    """The intake/launch.yml settings of the request's Target machine, when the whitelist has it."""
    name = values.get("machine")
    return settings["machines"].get(name) if name in settings["whitelist"]["machines"] else None


def _gpu_list(machine: dict) -> str:
    return ", ".join(str(g) for g in machine["gpus"])


def _quant_image_reasons(values: dict, machine: dict, pipeline: str, label: Callable[[str], str]) -> list[str]:
    images = machine["quant_images"].get(pipeline) or []
    if values.get("quant_image") and values["quant_image"] not in images:
        return [Soft(f"{label('quant_image')}: for {pipeline}, {values['machine']} allows only {'; '.join(images) or 'no image'}"
                     + (f"; empty means {images[0]}" if images else ""))]
    if not values.get("quant_image") and not images:
        return [f"{label('quant_image')}: {values['machine']} has no image for {pipeline} in {intake.LAUNCH_PATH}; name one"]
    return []


def model_allowed(values: dict, wl: dict, machine: dict | None) -> bool:
    """Whether the request's model is whitelisted: on the machine's own ``models`` when it has them (["*"] is any model),
    else on the whitelist's."""
    models = (machine or {}).get("models")
    if models is not None:
        return models == ["*"] or values.get("model") in models
    return values.get("model") in wl["models"]


def _shown(values: dict, wl: dict, issue: Any) -> dict:
    """What a reason fills into a machine's path templates: the request's model and device where they matched the
    whitelist exactly, and the issue number; else the template's own placeholder, which the pipeline always keeps, since
    the plan chooses it. So a reason never repeats text from the issue, and holds no <tag> for GitHub to drop."""
    known = {"model": values.get("model") in wl["models"] and str(values["model"]).split("/")[-1],
             "device": values.get("device") in wl["devices"] and values["device"],
             "pipeline": None,
             "issue": isinstance(issue, int) and not isinstance(issue, bool) and str(issue)}
    return {key: value or f"{{{key}}}" for key, value in known.items()}


def scope(body: str, values: dict, settings: dict, schema: dict, issue: int | None = None) -> list[str]:
    """Why a request that passes the check does not fit the launch whitelist; empty when it fits as far as the request
    shows. The plan's pipeline, and the TP when the request leaves it to the plan, are checked by ``plan_scope``.
    ``issue`` is the issue number, which the path defaults in the reasons show."""
    wl = settings["whitelist"]
    label, options = _labels(schema)
    out = layout_reasons(body, schema)
    machine = machine_settings(values, settings)
    if not model_allowed(values, wl, machine):
        listed = machine.get("models") if machine and machine.get("models") else wl["models"]
        out.append(Soft(f"{label('model')}: not on the whitelist, which has only {_listed(listed, 'and')}"))
    accuracy = values.get("action") == intake.ACCURACY
    goal = ("objective", "objectives") if values.get("objective") else ("goal", "goals")
    for fid, key in (("device", "devices"), *(() if accuracy else (goal,)), ("action", "actions")):
        if values.get(fid) not in wl[key]:
            out.append(f"{label(fid)}: {'empty' if not values.get(fid) else 'not on the whitelist'}; choose {options(fid, wl[key])}")
    if machine is None:
        out.append(f"{label('machine')}: not on the whitelist, which has only {_listed(wl['machines'], 'and')}")
    else:
        name, allowed = values["machine"], _gpu_list(machine)
        gpus = [int(g) for g in values["gpus"].split(",")] if values.get("gpus") else []
        tp = int(values["tp"]) if values.get("tp") else None
        if not set(gpus) <= set(machine["gpus"]):
            out.append(f"{label('gpus')}: {name} lets a run use only GPUs {allowed}; list some of them, or leave it empty "
                       "for idle ones among them")
        elif len(set(gpus)) != len(gpus):
            out.append(f"{label('gpus')}: lists a GPU more than once")
        elif tp and gpus and tp != len(gpus):
            out.append(f"{label('tp')}: leave it empty or give the number of GPUs listed")
        elif tp and tp > len(machine["gpus"]):
            out.append(f"{label('tp')}: {name} lets a run use {len(machine['gpus'])} GPU(s) ({allowed})")
        shown = _shown(values, wl, issue)
        for fid, key, dirs in (("source_path", "source", "source_dirs"), ("output_path", "output", "output_dirs")):
            if values.get(fid) and not under(values[fid], machine[dirs]):
                text = (f"{label(fid)}: {name} allows only paths under {_listed(machine[dirs])}, of letters, digits, "
                        f"'.', '_', '-' and '/'; empty means {machine[key].format(**shown)}")
                out.append(Soft(text) if under(values[fid], list(SEEN_ROOTS)) else text)
        images = machine["eval_images"]
        if values.get("eval_image") and values["eval_image"] not in images:
            out.append(Soft(f"{label('eval_image')}: {name} allows only {'; '.join(images)}; empty means {images[0]}"))
    for fid, key in (("validation", "validation"), ("allowed_ops", "allowed_ops")):
        if not set(values.get(fid) or []) <= set(wl[key]):
            out.append(f"{label(fid)}: only these may be ticked: {options(fid, wl[key])}")
    if "run" not in (values.get("allowed_ops") or []):
        what = "runs the accuracy test" if accuracy else "quantizes"
        out.append(f"{label('allowed_ops')}: tick {options('allowed_ops', ['run'])}; a run started from a comment {what}, "
                   "and without it every job step is not allowed")
    repo, upload = values.get("upload_repo"), "upload" in (values.get("allowed_ops") or [])
    if repo and not upload:
        out.append(f"{label('upload_repo')}: must be empty unless {options('allowed_ops', ['upload'])} is ticked")
    elif upload and repo not in wl["upload_repos"]:
        out.append(f"{label('upload_repo')}: {'empty' if not repo else 'not on the whitelist'}; an upload may go only to "
                   f"{'; '.join(wl['upload_repos']) or 'no repository'}")
    for fid in FREE_TEXT:
        if values.get(fid) and not (accuracy and fid in ACCURACY_TEXT):
            out.append(Soft(f"{label(fid)}: must be empty") if fid == "notes" else f"{label(fid)}: must be empty")
    if accuracy:
        out += accuracy_scope(values, settings, schema, machine)
    return out


def accuracy_scope(values: dict, settings: dict, schema: dict, machine: dict | None) -> list[str]:
    """Why the fields of an accuracy test do not fit the whitelist: the benchmarks, the checkpoint to test, and the fields
    of a quantization, which an accuracy test has no use for."""
    wl = settings["whitelist"]
    label, options = _labels(schema)
    out = []
    allowed = wl.get("benchmarks") or []
    if not set(values.get("benchmarks") or []) <= set(allowed):
        out.append(f"{label('benchmarks')}: only these may be ticked: {options('benchmarks', allowed)}")
    for fid, why in (("output_path", "writes no checkpoint; name the checkpoint to test under " + label("checkpoint")),
                     ("quant_image", "quantizes nothing")):
        if values.get(fid):
            out.append(f"{label(fid)}: must be empty for an accuracy test, which {why}")
    try:
        test = evalplan.parse_checkpoint(values.get("checkpoint"))
    except QuantError as exc:
        return out + [f"{label('checkpoint')}: {exc}"]
    if test["kind"] == "hub":
        if planreport.DOWNLOAD not in (values.get("allowed_ops") or []):
            out.append(f"{label('checkpoint')}: a HuggingFace checkpoint is downloaded, but "
                       f"{options('allowed_ops', [planreport.DOWNLOAD])} is not ticked; tick it, or name a path on the machine")
        if not model_allowed({"model": test["hf_id"]}, wl, machine):
            listed = machine.get("models") if machine and machine.get("models") else wl["models"]
            out.append(Soft(f"{label('checkpoint')}: not on the whitelist, which has only {_listed(listed, 'and')}"))
    elif test["kind"] == "path" and machine is not None:
        dirs = machine["source_dirs"] + [d for d in machine["output_dirs"] if d not in machine["source_dirs"]]
        if not under(test["path"], dirs):
            text = (f"{label('checkpoint')}: {values['machine']} allows only paths under {_listed(dirs)}, of letters, digits, "
                    "'.', '_', '-' and '/'")
            out.append(Soft(text) if under(test["path"], list(SEEN_ROOTS)) else text)
    return out


def accuracy_image(values: dict, settings: dict) -> str | None:
    """The image an accuracy test serves its checkpoint with: the request's, else the first eval image of its Target
    machine when the whitelist has that machine. Its plan, and so the baseline it is matched with, names this image."""
    if values.get("eval_image"):
        return values["eval_image"]
    machine = machine_settings(values, settings)
    return (machine or {}).get("eval_images", [None])[0]


def accuracy_plan_scope(values: dict, settings: dict, schema: dict, plan: dict, plan_id: str | None = None) -> list[str]:
    """Why the run of an accuracy test plan does not fit the whitelist, for what the plan decides: the TP, when the request
    leaves it to the plan."""
    machine = machine_settings(values, settings)
    tp = plan["target"].get("tp")
    if machine and tp and not values.get("tp") and not values.get("gpus") and tp > len(machine["gpus"]):
        return [f"{_labels(schema)[0]('tp')}: empty, and the TP {int(tp)} of plan {plan_id or ''} needs more GPUs than "
                f"{values['machine']} lets a run use ({_gpu_list(machine)}); give a smaller size"]
    return []


def plan_scope(values: dict, settings: dict, schema: dict, pipeline: str | None, tp: int | None,
               plan_id: str | None = None, plan_pipeline: dict | None = None) -> list[str]:
    """Why the run of a plan with ``pipeline`` and TP ``tp`` does not fit the whitelist, for what the plan decides: its
    pipeline and the Quantization image that needs, and with Tensor parallel size and the GPU field empty, how many GPUs
    the TP needs. ``pipeline`` is None when there is no plan, and ``tp`` when the plan's TP is not known. ``plan_id`` names
    the plan in the reasons.

    A plan that downloads a published checkpoint (``existing``) runs only when the request ticks Download, whichever plan
    it is and however it is started; ``plan_pipeline``, the plan's pipeline entry, names the checkpoint and the pipeline
    that would make it instead."""
    wl = settings["whitelist"]
    label, options = _labels(schema)
    machine = machine_settings(values, settings)
    plan = f"plan {plan_id}" if plan_id else "the plan"
    out = []
    if pipeline == "existing" and planreport.DOWNLOAD not in (values.get("allowed_ops") or []):
        entry = plan_pipeline or {}
        repo = (entry.get("checkpoint") or {}).get("hf_id")
        what = f"the published checkpoint {repo}" if isinstance(repo, str) and intake.HF_ID_RE.fullmatch(repo) \
            else "a published checkpoint"
        reproduce = (entry.get("reproduce") or {}).get("kind")
        instead = f"converts the source ({reproduce})" if reproduce in wl["pipelines"] else "quantizes the source"
        out.append(f"{label('allowed_ops')}: {plan} downloads {what}, but "
                   f"{options('allowed_ops', [planreport.DOWNLOAD])} is not ticked; tick it, or comment "
                   f"{planreport.REFRESH_COMMAND} for a plan that {instead}, then start again")
    if pipeline == "none":
        out.append(f"Pipeline: {plan} keeps every layer in its source format, so there is nothing to quantize; "
                   f"comment one of the plan report's {planreport.PLAN_KEYWORD} lines that quantizes a layer type, or "
                   f"{planreport.RESET_COMMAND} for the recommended plan, then start the new plan")
    elif pipeline == "existing":
        pass
    elif pipeline not in wl["pipelines"]:
        text = (f"Pipeline: {plan} uses {pipeline}, and the whitelist has only {_listed(wl['pipelines'], 'and')}"
                if pipeline else "Pipeline: there is no plan to take it from")
        # Only a pipeline that quantizes in a job has images; the plan's "manual" has neither.
        if pipeline in planm.QUANTIZING:
            out.append(Soft(text))
            if machine:
                out += _quant_image_reasons(values, machine, pipeline, label)
        else:
            out.append(text)
    elif machine:
        out += _quant_image_reasons(values, machine, pipeline, label)
    if machine and tp and not values.get("tp") and not values.get("gpus") and tp > len(machine["gpus"]):
        out.append(f"{label('tp')}: empty, and the plan's TP {int(tp)} needs more GPUs than {values['machine']} lets a run use "
                   f"({_gpu_list(machine)}); give a smaller size, or edit the plan")
    return out


def _parent_exists(path: str) -> bool:
    return Path(path).parent.is_dir()


def run_request(req: dict, settings: dict, issue: int, pipeline: str, tp: int | None = None) -> dict:
    """The request with what a whitelisted run takes from intake/launch.yml where the request leaves it empty: the paths,
    the images, the GPUs the steps pick from (``gpus_allowed``), and the work directory and port. ``pipeline`` and ``tp``
    are the plan's (``plan_tp``)."""
    machine = settings["machines"][req["machine"]]
    fill = {"model": req["model"].split("/")[-1], "device": req["device"], "pipeline": pipeline, "issue": int(issue)}
    out = dict(req)
    out.update(pipeline=pipeline, plan_tp=tp,
               source_path=(req.get("source_path") or "").rstrip("/") or machine["source"].format(**fill),
               output_path=(req.get("output_path") or "").rstrip("/") or machine["output"].format(**fill),
               image=req.get("quant_image") or machine["quant_images"][
                   "ptpc_convert" if pipeline == "existing" else pipeline][0],
               eval_image=req.get("eval_image") or machine["eval_images"][0],
               gpus_allowed=None if req.get("gpus") else ",".join(str(g) for g in machine["gpus"]),
               work_dir=machine["work_dir"].format(**fill), port=machine["port"])
    return out


def accuracy_run_request(req: dict, settings: dict, issue: int, plan: dict) -> dict:
    """The request of an accuracy test with what a whitelisted run takes from intake/launch.yml and from its plan: the
    source model's path (the machine's default when the request has none), where a HuggingFace checkpoint is downloaded
    (next to it), the eval image and TP of the plan, what the plan runs, and the GPUs, work directory and port."""
    machine = settings["machines"][req["machine"]]
    fill = {"model": req["model"].split("/")[-1], "device": req["device"], "pipeline": intake.ACCURACY, "issue": int(issue)}
    test = plan["test"]
    out = dict(req)
    out.update(pipeline=None, plan_tp=plan["target"]["tp"], plan_runs=dict(plan["run"]),
               source_path=(req.get("source_path") or "").rstrip("/") or machine["source"].format(**fill),
               checkpoint_path=machine["source"].format(**{**fill, "model": test["hf_id"].split("/")[-1]})
               if test["kind"] == "hub" else None,
               checkpoint_revision=test.get("revision") if test["kind"] == "hub" else None,
               image=None, eval_image=plan["serving"]["image"],
               gpus_allowed=None if req.get("gpus") else ",".join(str(g) for g in machine["gpus"]),
               work_dir=machine["work_dir"].format(**fill), port=machine["port"])
    return out


def plan_edits(facts: dict, owners: list[str], database: dbmod.Database, until: dict | None = None) -> tuple[list[dict], dict[str, int]]:
    """The plan edits that count, as ``[{layer, group, scheme, by, id}]``, and how many comments did not count, by reason.

    A plan-edit comment counts like a start comment: an owner wrote it, no bot, nobody else edited it, and it came after the
    last edit of the issue body. With ``until`` (``{"at", "id"}`` of a comment) only earlier comments count: the launch check
    passes the plan comment of the plan it starts, so an edit posted after a plan was made changes nothing in that plan. A
    later edit of a layer replaces an earlier one; ``reset`` drops them all. The comment text is never kept: only a layer
    name from ``EDIT_LAYERS`` and a scheme id found in the database."""
    edited = _time(facts["edited_at"] or facts["created_at"])
    horizon = (_time(until["at"]), until["id"]) if until else None
    ignored: dict[str, int] = {}
    applied: dict[str, dict] = {}

    def skip(reason: str) -> None:
        ignored[reason] = ignored.get(reason, 0) + 1

    for c in sorted(facts["comments"], key=lambda c: (_time(c["at"]), c["id"])):
        if c["bot"] or c["author"].endswith("[bot]") or planreport.PLAN_KEYWORD not in c["body"].casefold():
            continue
        if not counts(c, owners):
            skip("not_owner")
        elif _time(c["at"]) <= edited:
            skip("stale")
        elif horizon and (_time(c["at"]), c["id"]) >= horizon:
            skip("after_start")
        else:
            parsed = planreport.parse_command(c["body"])
            if parsed is None:
                skip("malformed")
            elif parsed == "reset":
                applied.clear()
            elif parsed == "refresh":
                continue
            elif any(sid != "keep" and (database.get("scheme", sid) or {}).get("applies_to") != "weights" for _, sid in parsed):
                skip("scheme")
            else:
                for layer, sid in parsed:
                    applied[layer] = {"layer": layer, "group": planreport.EDIT_LAYERS[layer], "scheme": sid,
                                      "by": c["author"], "id": c["id"]}
    return list(applied.values()), ignored


def edit_reasons(edits: list[dict], settings: dict) -> list[str]:
    """Why plan edits do not fit the whitelist; each reason is a fixed sentence with a layer name and a database scheme id."""
    allowed = (settings["whitelist"].get("plan_edits") or {})
    out = []
    for e in edits:
        if e["layer"] not in (allowed.get("layers") or []):
            out.append(Soft(f"Plan edit {e['layer']}={e['scheme']}: the layer is not on the whitelist "
                            f"({', '.join(allowed.get('layers') or []) or 'none'})"))
        elif e["scheme"] not in (allowed.get("schemes") or []):
            out.append(Soft(f"Plan edit {e['layer']}={e['scheme']}: the scheme is not on the whitelist "
                            f"({', '.join(allowed.get('schemes') or []) or 'none'})"))
    return out


def plan_reason(start: dict, facts: dict) -> tuple[dict | None, str | None]:
    """The plan record a start comment names, or the fixed sentence why it names none that can start."""
    ref = planrecord.parse_start(start["body"])
    if ref is None:
        return None, ("The start comment must be the start keyword, then plan and a plan id from the intake-check comment "
                      "(for example plan 7-1), and nothing else")
    issue, seq = ref
    wanted = f"{issue}-{seq}"
    if issue != facts.get("number"):
        return None, f"The start comment names plan {wanted}, which belongs to another issue"
    found = [r for r in planrecord.records(facts) if r["id"] == wanted]
    if not found:
        return None, (f"Plan {wanted} does not exist on this issue: no unedited plan comment by {planrecord.BOT} has that id "
                      "among the newest 100 comments")
    if len(found) > 1:
        return None, f"More than one plan comment has the id {wanted}, so the start comment does not say which plan to run"
    record = found[0]
    if (_time(start["at"]), start["id"]) <= (_time(record["at"]), record["comment"]):
        return None, f"The start comment is older than plan {wanted}, so it cannot be about that plan"
    return record, None


def made_at(record: dict) -> dict:
    """The plan comment of a plan record, as ``plan_edits`` takes ``until``: the plan edits in effect for a plan are those
    posted before its plan comment."""
    return {"at": record["at"], "id": record["comment"]}


def body_reason(record: dict, start: dict, facts: dict) -> str | None:
    """Why a plan cannot start on the issue body as it is now, or None. An earlier plan, one with a newer plan posted before
    the start comment, starts only on the body it was made from (the body hash of its marker). The newest plan keeps its id
    when a body edit leaves the plan as it is, so its body hash can be older; it is rebuilt from the body as it is now, like
    every plan."""
    found = planrecord.records(facts)
    seen = planrecord.latest([r for r in found if (_time(r["at"]), r["comment"]) < (_time(start["at"]), start["id"])])
    now = planrecord.body_hash(facts["body"])
    if seen is None or record["id"] == seen["id"] or record["body"] == now:
        return None
    return (f"plan {record['id']} was made from another version of the issue body (body hash {record['body']}, now {now}), "
            "and an earlier plan starts only on the body it was made from; an owner starts the newest plan, "
            f"{planrecord.latest(found)['id']}")


def load_addresses(path: Path, settings: dict) -> dict[str, str]:
    """The addresses that ``path`` (an untracked .aq-hosts.yml) gives the machines and the jump host of intake/launch.yml:
    ``{alias: address}``. The repository holds no machine address, so only this file has them."""
    try:
        data = yamlio.load(path)
    except Exception as exc:  # yaml.YAMLError and decoding errors both land here
        mark = getattr(exc, "problem_mark", None)
        raise QuantError(f"{path}: not valid YAML" + (f" (line {mark.line + 1})" if mark else "")) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise QuantError(f"{path}: must map SSH aliases to addresses, one '<alias>: <address>' line per machine")
    known = [*settings["machines"], settings["jump_host"]["alias"]]
    out: dict[str, str] = {}
    for alias, address in data.items():
        if alias not in known:
            raise QuantError(f"{path}: {alias!r} is neither a machine of {intake.LAUNCH_PATH} nor its jump host "
                             f"({', '.join(known)})")
        if not isinstance(address, str) or not (_address(address) or HOST_NAME_RE.fullmatch(address)):
            raise QuantError(f"{path}: the address of {alias} must be a host name or an IP address")
        out[alias] = address
    return out


def routes(settings: dict, addresses: dict[str, str]) -> list[dict]:
    """How the jump host reaches each machine of intake/launch.yml, in the file's order: the machine's GPU, the user it
    logs in as, whether it is on whitelist.machines (so a start comment may run there), its address from ``addresses``
    (None when they lack it) and the ssh command that logs in from the jump host, with <alias address> for a missing
    address."""
    key = settings["jump_host"]["identity_file"]
    out = []
    for name, machine in settings["machines"].items():
        address = addresses.get(name)
        out.append({"machine": name, "device": machine["device"], "user": machine["ssh_user"],
                    "whitelisted": name in settings["whitelist"]["machines"], "address": address,
                    "ssh": f"ssh -i {key} -o BatchMode=yes {machine['ssh_user']}@{address or f'<{name} address>'}"})
    return out


def host_id(name: str) -> str:
    """How intake/launch.yml lists a host name under host_ids: the first 16 hex digits of the sha256 of the name,
    lowercased and stripped. The repository and the comments hold the id, never the name."""
    return hashlib.sha256(name.strip().lower().encode("utf-8")).hexdigest()[:16]


def host_ids(names: list[str]) -> list[str]:
    return list(dict.fromkeys(host_id(n) for n in names))


def _address(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def host_names(run: Runner = subprocess.run) -> list[str]:
    """This host's names, from socket.gethostname(), socket.getfqdn() and `hostname -f` when it answers, lowercased and
    stripped, each followed by its first label. Loopback names and addresses are left out: other machines have them too."""
    found = [socket.gethostname(), socket.getfqdn()]
    try:
        result = run(["hostname", "-f"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            found.append(result.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    names: list[str] = []
    for name in found:
        name = (name or "").strip().lower().rstrip(".")
        label = name.split(".")[0]
        if name and label not in LOOPBACK_NAMES and not _address(name):
            names += [n for n in dict.fromkeys((name, label)) if n not in names]
    return names


def host_machines(settings: dict, names: list[str]) -> list[str]:
    """The SSH aliases of the machines whose host_ids hold the id of one of ``names``."""
    ids = set(host_ids(names))
    return sorted(m for m, s in settings["machines"].items() if isinstance(s, dict) and ids & set(s.get("host_ids") or []))


def host_machine(settings: dict, names: list[str] | None = None) -> str | None:
    """The SSH alias of the one machine whose host_ids hold the id of one of ``names`` (default: ``host_names()``); None
    when no machine or more than one does."""
    found = host_machines(settings, host_names() if names is None else names)
    return found[0] if len(found) == 1 else None


def locate(settings: dict, claimed: str = "", names: list[str] | None = None) -> dict:
    """Where this run is, as ``decide`` takes it: ``{"machine": the SSH alias, or None when no run may start here, "where":
    how a comment says it}``.

    The machine is the one whose host_ids match this host's names, so a copied or shared checkout cannot move it.
    ``claimed`` is AQ_MACHINE, which the Automation's instructions read from the checkout's .aq-machine file: only a
    cross-check, skipped when it is empty or "-". The sentences name aliases and host ids, never a host name."""
    machine = host_machine(settings, names)
    if machine is None:
        names = host_names() if names is None else names
        found = host_machines(settings, names)
        if found:
            where = (f"this run's host names match the host_ids of more than one machine in {intake.LAUNCH_PATH} "
                     f"({', '.join(found)})")
        else:
            where = (f"this run's host name is not listed under any machine's host_ids in {intake.LAUNCH_PATH} (its host "
                     f"ids: {', '.join(host_ids(names)) or 'none'})")
        return {"machine": None, "where": where}
    claimed = (claimed or "").strip()
    if claimed not in ("", "-", machine):
        said = claimed if claimed in settings["machines"] else f"a machine that {intake.LAUNCH_PATH} does not list"
        return {"machine": None, "where": f"the checkout's .aq-machine (or AQ_MACHINE) says {said}, but the host name says "
                                          f"{machine} (fix or delete a shared or copied .aq-machine: the host name is enough)"}
    return {"machine": machine, "where": f"this run is on {machine}, found from its host name"}


def _here(here: str | dict, settings: dict) -> tuple[str | None, str]:
    """This run's machine and how a comment says where the run is, from ``here`` as ``decide`` takes it. Only a machine
    that intake/launch.yml lists is named: an alias given as a string can be a host name, which a comment must never show."""
    if isinstance(here, dict):
        return here["machine"], here["where"]
    if here in settings["machines"]:
        return here, f"this run is on {here}"
    if here and here != "-":
        return here, "this run is on a machine that intake/launch.yml does not list"
    return here, "this run does not know which machine it is on (neither the checkout's .aq-machine file nor AQ_MACHINE names one)"


def elsewhere(target: Any, here: str | dict, settings: dict) -> str:
    """Why a request that fits starts nothing where this run is (``here``, as ``decide`` takes it). The request fits, so
    its Target machine ``target`` is on the whitelist."""
    return f"{_here(here, settings)[1]}; a run starts only on the machine the request names, {target}"


def _elsewhere_reason(values: dict, here: str | dict | None, settings: dict, schema: dict) -> list[str]:
    """The extra reason of a request that waits while this run is not on its Target machine: an approval in this run's
    conversation cannot run it. The Target machine is issue text, so it is named only when intake/launch.yml lists it."""
    target = values.get("machine")
    if here is None:
        return []
    machine, where = _here(here, settings)
    if machine == target:
        return []
    there = target if target in settings["machines"] else "the request's Target machine"
    return [f"{_labels(schema)[0]('machine')}: {where}, so even an approval here runs nothing; only a run on {there} can"]


def decide(facts: dict, owners: list[str], settings: dict, schema: dict, database: dbmod.Database,
           verify: Verifier | None = None, here: str | dict | None = None) -> dict:
    """``outcome`` is "start", "wait" (an owner's start comment that does not fit the whitelist or names no plan that can
    start) or "none".

    A start comment names a plan record (``/run-quant plan 7-2``), the newest of the issue or an earlier one. The plan edits
    in effect for it are those posted before its plan comment, so a later edit changes no plan that exists. An earlier plan
    starts only on the issue body it was made from (``body_reason``). Once everything else fits, ``verify(record, req)``
    rebuilds that plan from the record's inputs and those plan edits and returns ``{"hash", "current_hash", "plan", "tp",
    "db_note"}``: the hash with the database of the record's commit (None when that database cannot be read, and
    ``db_note`` says why), the hash with the database of this checkout, the plan to run, and the TP its report shows
    (optional). A hash differing from the record means the plan changed, and nothing starts; without the record's database,
    the database of this checkout must give the record's hash. ``verify`` raises QuantError with a fixed sentence when it
    cannot rebuild the plan. What the plan decides, its pipeline and the TP the request leaves to it, must then fit too
    (``plan_scope``).

    ``here`` is where this run is: what ``locate`` returns, which finds the machine from the host name; an SSH alias
    the caller found itself; or None when the caller does not check it. A request that fits starts only when that
    machine is its Target machine; anywhere else, or when ``locate`` found no machine, nothing starts, and a request that
    waits gets one more reason, since an approval there cannot run it.

    A force start comment (``/run-quant-force plan 7-2``) counts under the same rules and starts the plan it names the same
    way, except that the reasons of the whitelist's soft items (``Soft``) do not hold it: they are the decision's
    ``skipped``. The reason that a plan downloads a published checkpoint without Download ticked (``plan_scope``) is no
    soft item, so it holds a force start too. When the check runs on the machine, a force start that skips one also needs
    a Model output path outside the machine's output_dirs to be in a directory that exists."""
    def result(outcome: str, reasons: list[str], start: dict | None = None, req: dict | None = None, plan: dict | None = None,
               skipped: list[str] | None = None) -> dict:
        return {"outcome": outcome, "reasons": reasons, "comment": start, "request": req, "plan": plan,
                "force": bool(start) and planrecord.forced(start["body"]), "skipped": skipped or []}

    def soft(found: list[str]) -> list[str]:
        """The reasons that hold this start: all of them, or for a force start those of no soft item."""
        if not force:
            return found
        skipped.extend(r for r in found if isinstance(r, Soft))
        return [r for r in found if not isinstance(r, Soft)]

    if facts["state"] != "open":
        return result("none", ["the issue is closed"])
    keyword = [c for c in facts["comments"] if START_KEYWORD in c["body"].casefold() and not _copies_start(c)]
    by_owner = [c for c in keyword if counts(c, owners)]
    edited = _time(facts["edited_at"] or facts["created_at"])
    fresh = [c for c in by_owner if _time(c["at"]) > edited]
    if not fresh:
        if not keyword:
            why = "the issue has no start comment"
        elif not by_owner:
            why = f"a start comment counts only from an owner listed in {intake.OWNERS_PATH}, and only if nobody else edited it"
        else:
            why = "the issue body was edited after the last start comment from an owner, so an owner reads it and comments again"
        return result("none", [why])
    start = max(fresh, key=lambda c: _time(c["at"]))
    if start["id"] in answered(facts):
        return result("none", ["the latest start comment from an owner has been answered already; "
                               "an owner comments again to start another run"], start)
    values, problems = intake.check(facts["body"], schema)
    if problems:
        return result("none", ["the request does not pass the request check, whose comment on the issue lists what to fix"], start)
    req = intake.request(values, database)
    req["issue"] = facts["number"]
    record, why = plan_reason(start, facts)
    force, skipped = planrecord.forced(start["body"]), []
    req["plan_edits"], _ = plan_edits(facts, owners, database, until=made_at(record) if record else start)
    reasons = soft(scope(facts["body"], values, settings, schema, facts["number"]) + edit_reasons(req["plan_edits"], settings))
    if why:
        reasons.append(why)
    if reasons:
        return result("wait", reasons + _elsewhere_reason(values, here, settings, schema), start, req)
    other_body = body_reason(record, start, facts)
    if other_body:
        return result("none", [other_body], start, req)
    if verify is None:
        raise QuantError("the launch check needs a way to rebuild the plan it starts")
    try:
        rebuilt = verify(record, req)
    except QuantError as exc:
        return result("none", [f"plan {record['id']} could not be rebuilt: {exc}"], start, req)
    if rebuilt["hash"] is not None and rebuilt["hash"] != record["hash"]:
        return result("none", [f"plan {record['id']} has changed: rebuilt from its recorded inputs and the plan edits posted "
                               f"before its plan comment, it hashes to {rebuilt['hash']}, not {record['hash']}. An owner starts "
                               f"another plan of the issue, or comments {planreport.REFRESH_COMMAND} for a new plan id"],
                      start, req)
    if rebuilt["current_hash"] != record["hash"]:
        if rebuilt["hash"] is None:
            return result("none", [f"plan {record['id']} could not be rebuilt: with the database on main it hashes to "
                                   f"{rebuilt['current_hash']}, not {record['hash']}, and "
                                   f"{rebuilt.get('db_note') or 'the database of its commit cannot be read here'}"], start, req)
        return result("none", [f"plan {record['id']} has changed: the database on main now makes it hash to "
                               f"{rebuilt['current_hash']}, not {record['hash']}. An owner comments {planreport.REFRESH_COMMAND} "
                               "for a new plan id and starts that one"], start, req)
    if evalplan.is_eval(rebuilt["plan"]):
        return _accuracy_decision(result, soft, rebuilt["plan"], record, values, req, settings, schema, here, facts, start,
                                  skipped)
    pipeline = (rebuilt["plan"].get("pipeline") or {}).get("kind")
    late = soft(plan_scope(values, settings, schema, pipeline, rebuilt.get("tp"), record["id"], rebuilt["plan"].get("pipeline")))
    if late:
        return result("wait", late + _elsewhere_reason(values, here, settings, schema), start, req)
    if here is not None and _here(here, settings)[0] != req.get("machine"):
        return result("none", [elsewhere(req.get("machine"), here, settings)], start, req)
    out = run_request(req, settings, facts["number"], pipeline, rebuilt.get("tp"))
    machine = settings["machines"][req["machine"]]
    if skipped and here is not None and values.get("output_path") and not under(values["output_path"], machine["output_dirs"]) \
            and not _parent_exists(out["output_path"]):
        return result("none", [f"{_labels(schema)[0]('output_path')}: the directory it would be made in does not exist on "
                               f"{req['machine']}; outside the machine's output_dirs a force start writes only into a "
                               "directory that exists"], start, req)
    out.update(action="quantize", revision=record["revision"], plan_id=record["id"], plan_hash=record["hash"])
    return result("start", [], start, out, rebuilt["plan"], skipped)


def _accuracy_decision(result: Callable, soft: Callable, plan: dict, record: dict, values: dict, req: dict, settings: dict,
                       schema: dict, here: str | dict | None, facts: dict, start: dict, skipped: list[str]) -> dict:
    """The rest of ``decide`` for an accuracy test plan, which the launch check has rebuilt to its recorded hash."""
    if evalplan.nothing_to_run(plan):
        return result("none", [f"plan {record['id']} has nothing to run: the database has the source model's baseline for "
                               "every benchmark it names, with the fingerprint the run would have"], start, req)
    late = soft(accuracy_plan_scope(values, settings, schema, plan, record["id"]))
    if late:
        return result("wait", late + _elsewhere_reason(values, here, settings, schema), start, req)
    if here is not None and _here(here, settings)[0] != req.get("machine"):
        return result("none", [elsewhere(req.get("machine"), here, settings)], start, req)
    out = accuracy_run_request(req, settings, facts["number"], plan)
    out.update(action=intake.ACCURACY, revision=record["revision"], plan_id=record["id"], plan_hash=record["hash"])
    return result("start", [], start, out, plan, skipped)


def _checked_start(start: str | tuple[str, ...]) -> tuple[str, ...]:
    """The start comments to copy in ``start`` (one, or a tuple), each checked against COPY_START_RE."""
    starts = tuple(s for s in ((start,) if isinstance(start, str) else start) if s)
    if not all(COPY_START_RE.fullmatch(s) for s in starts):
        raise QuantError("only a start comment in backticks, such as `/run-quant plan 7-1`, may be written for an owner to copy")
    return starts


def guard(text: str, answer: bool = False, start: str | tuple[str, ...] = "") -> str:
    """The text, if a run may post it: never a word that starts an agent, and the answer marker only from
    ``launch check`` (``answer``). ``start`` lets a comment of github-actions[bot] write those start comments
    (COPY_START_RE); a run never passes it."""
    folded = text
    for line in _checked_start(start):
        folded = folded.replace(line, "")
    folded = folded.casefold()
    found = [w for w in TRIGGER_WORDS if w in folded] + ([] if answer or ANSWER_TAG not in folded else [ANSWER_TAG])
    if found:
        raise QuantError(f"refusing to post a comment that contains {', '.join(found)}: a comment from a run must "
                         "not start another run or another agent")
    if not text.strip():
        raise QuantError("refusing to post an empty comment")
    if len(text) > MAX_COMMENT:
        raise QuantError(f"refusing to post a comment longer than {MAX_COMMENT} characters; put details in a file")
    return text


def neutralize(text: str, keep: str | tuple[str, ...] = "") -> str:
    """Text that quotes the issue, with the start keyword (also inside FORCE_KEYWORD) and the mentions in TRIGGER_WORDS
    made inert, except ``keep``: the start comments an intake-check comment writes for an owner to copy (COPY_START_RE),
    one or a tuple of them."""
    keeps = _checked_start(keep)
    parts = re.split("(" + "|".join(re.escape(k) for k in keeps) + ")", text) if keeps else [text]
    # re.split with one group puts the kept lines at the odd indices.
    text = "".join(part if i % 2 else re.sub(re.escape(START_KEYWORD), "[start keyword]", part, flags=re.I)
                   for i, part in enumerate(parts))
    return re.sub(r"@(?=cursor|codex|claude)", "", text, flags=re.I)


def _edits(req: dict) -> str:
    return ", ".join(f"{e['layer']}={e['scheme']}" for e in req.get("plan_edits") or []) or "none"


def _gpus(req: dict) -> str:
    if req.get("gpus"):
        return "GPUs " + ", ".join(req["gpus"].split(","))
    return "idle GPUs among " + ", ".join((req.get("gpus_allowed") or "").split(","))


def _tested(req: dict) -> str:
    return req.get("checkpoint") or f"{req['model']} (the source model)"


def _source_run(req: dict) -> str:
    runs = req.get("plan_runs") or {}
    if not req.get("checkpoint"):
        return "this test is its baseline run"
    return "once, no baseline matched" if runs.get("source") else "no, its baseline is in the database"


def _tp(req: dict) -> str:
    return f", TP {int(req['plan_tp'])}" if req.get("plan_tp") else ""


def render(decision: dict, settings: dict, run_url: str = "") -> str:
    """The comment that answers the trigger."""
    approver = settings["approver"]
    where = f" ({run_url})" if run_url else ""
    if decision["outcome"] == "none":
        return guard(f"Not started: {'; '.join(decision['reasons'])}. See {intake.LAUNCH_DOC}.\n")
    start = decision["comment"]
    lines = [f"<!-- {ANSWER_TAG} answered={int(start['id'])} -->"]
    if decision["outcome"] == "wait":
        lines += [f"## Waiting for {approver}", ""]
        if decision.get("force"):
            lines += [f"Nothing was run. The start comment is a force start, which skips only {SOFT_ITEMS} of the launch "
                      f"whitelist in {intake.LAUNCH_PATH}, and these hold it, so it waits for {approver}:", ""]
        else:
            lines += [f"Nothing was run. This request, or its start comment, is outside the launch whitelist in "
                      f"{intake.LAUNCH_PATH} or names no plan that can start, so it waits for {approver}:", ""]
        lines += [f"- {r}" for r in decision["reasons"]]
        lines += ["", f"To go ahead, {approver} approves it in the conversation of this run{where}, or edits the request "
                      "to fit the whitelist and posts a new start comment. A comment on this issue approves nothing. "
                      f"See {intake.LAUNCH_DOC}."]
    else:
        req = decision["request"]
        if decision.get("skipped"):
            lines += ["## Run started with force", "", "Started with force: whitelist skipped for:", ""]
            lines += [f"- {r}" for r in decision["skipped"]]
            lines += ["", f"The start comment by {start['author']} is a force start, so this run started without further "
                          f"approval; every other item of the launch whitelist in {intake.LAUNCH_PATH} fits.", ""]
        else:
            lines += ["## Run started", "",
                      f"The request fits the launch whitelist in {intake.LAUNCH_PATH}, so this run started on the start "
                      f"comment by {start['author']} without further approval.", ""]
        # Off the model list, the model is the request's own text, which may hold the start keyword.
        if req.get("action") == intake.ACCURACY:
            lines += ["| | |", "|---|---|", f"| Plan | {req['plan_id']} (hash {req['plan_hash']}) |",
                      f"| Model | {neutralize(req['model'])} |", f"| Machine | {req['machine']}, {_gpus(req)}{_tp(req)} |",
                      f"| Accuracy test | {neutralize(_tested(req))}; {', '.join(req.get('benchmarks') or [])} |",
                      f"| Source model run | {_source_run(req)} |", "",
                      "Progress and results follow as comments from this run. Edits to the issue from now on do not change "
                      f"it; to stop it, {approver} says so in the conversation of this run{where}."]
            return guard("\n".join(lines) + "\n", answer=True)
        lines += ["| | |", "|---|---|", f"| Plan | {req['plan_id']} (hash {req['plan_hash']}) |", f"| Model | {neutralize(req['model'])} |",
                  f"| Machine | {req['machine']}, {_gpus(req)}{_tp(req)} |",
                  f"| Pipeline | {req['pipeline']} |", f"| GSM8K | {'yes' if 'gsm8k' in req['validation'] else 'no'} |",
                  *([f"| Plan edits | {_edits(req)} |"] if req.get("plan_edits") else []), "",
                  "Progress and results follow as comments from this run. Edits to the issue from now on do not change "
                  f"it; to stop it, {approver} says so in the conversation of this run{where}."]
    return guard("\n".join(lines) + "\n", answer=True)


def summary(decision: dict, settings: dict) -> list[str]:
    """What `launch check` prints: the decision, then for a start the commands to run."""
    if decision["outcome"] == "none":
        return [f"Not started: {'; '.join(decision['reasons'])}.", "Run nothing for this request."]
    start = decision["comment"]
    if decision["outcome"] == "wait":
        what = (f"the force start comment {start['id']} skips only the soft whitelist items, and these hold it"
                if decision.get("force") else f"the request or its start comment {start['id']} is outside the launch whitelist")
        return ([f"Waiting for {settings['approver']}: {what}:"] + [f"  - {r}" for r in decision["reasons"]]
                + ["Run nothing for this request: no download, no job, no GPU, no other machine."])
    req = decision["request"]
    if req.get("action") == intake.ACCURACY:
        line = (f"Start: plan {req['plan_id']} (hash {req['plan_hash']}), accuracy test of {_tested(req)} on {req['machine']} "
                f"{_gpus(req)}{_tp(req)}, benchmarks {', '.join(req.get('benchmarks') or [])}, source model run: "
                f"{_source_run(req)}; no quantization; start comment {start['id']} by {start['author']}")
        if decision.get("skipped"):
            return [f"{line}, a force start; whitelist skipped for:"] + [f"  - {r}" for r in decision["skipped"]]
        return [f"{line}."]
    plan_note = f", plan edits {_edits(req)}" if req.get("plan_edits") else ""
    line = (f"Start: plan {req['plan_id']} (hash {req['plan_hash']}), {req['model']} on {req['machine']} {_gpus(req)}{_tp(req)}, "
            f"pipeline {req['pipeline']}, GSM8K {'yes' if 'gsm8k' in req['validation'] else 'no'}{plan_note}; "
            f"start comment {start['id']} by {start['author']}")
    if decision.get("skipped"):
        return [f"{line}, a force start; whitelist skipped for:"] + [f"  - {r}" for r in decision["skipped"]]
    return [f"{line}."]


PREVIEW_TEXT = {
    "en": ("Launch whitelist: this request fits {path}, so an owner's start comment would run it without further approval.",
           "Launch whitelist: this request does not fit {path}, so an owner's start comment would make it wait for {approver}:",
           "To start it anyway, skipping these whitelist items: {start}",
           f"A force start would wait for {{approver}} too: it skips only {SOFT_ITEMS}, and needs every other item to fit."),
}


PREVIEW_TEXT.update({lang: tuple(lines) for lang, lines in l10n.extra("preview").items()})


def preview(reasons: list[str], settings: dict, lang: str = "en", plan_id: str | None = None,
            held: list[str] | None = None) -> list[str]:
    """The intake-check comment's lines on whether a start comment would run the request as it stands. With the id of the
    plan the comment reports, a request held only by soft items gets the force start comment to copy, and any other
    request that does not fit a line saying that a force start would wait too, followed by ``held``, reasons that would
    hold only a force start."""
    fits, waits, force, no_force = PREVIEW_TEXT[lang]
    if not reasons:
        return [fits.format(path=intake.LAUNCH_PATH)]
    lines = [waits.format(path=intake.LAUNCH_PATH, approver=settings["approver"]), ""] + [f"- {r}" for r in reasons]
    if not plan_id:
        return lines
    if held or not all(isinstance(r, Soft) for r in reasons):
        return lines + ["", no_force.format(approver=settings["approver"])] + ([""] + [f"- {r}" for r in held] if held else [])
    return lines + ["", force.format(start=f"`{planrecord.force_comment(plan_id)}`")]


def post_comment(repo: str, number: int, text: str, run: Runner = subprocess.run) -> str:
    """Post a comment with gh and return its URL. The caller has passed the text through ``guard``."""
    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / "comment.json"
        payload.write_text(json.dumps({"body": text}), encoding="utf-8")
        result = run(["gh", "api", "--method", "POST", f"repos/{repo}/issues/{int(number)}/comments", "--input", str(payload),
                      "--jq", ".html_url"], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise QuantError(f"gh could not post the comment on {repo}#{number}: {_last_line(result.stderr)}")
    return result.stdout.strip()
