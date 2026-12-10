"""The quantization request: the schema, the files generated from it, and the check of a filled-in body."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from . import db as dbmod
from . import yamlio
from .common import REPO_ROOT, QuantError, slug

SCHEMA_PATH = "intake/schema.yml"
TEMPLATE_PATH = "intake/templates/request.md"
REGENERATE = "python3 scripts/quant_cli.py intake generate"
TYPES = ("input", "textarea", "dropdown", "checkboxes")
CLI = "python3 scripts/quant_cli.py"
MOUNT = "/mnt/md0"
HF_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HEADING_RE = re.compile(r"^###\s+(.+?)\s*$")
_TICK_RE = re.compile(r"^\s*[-*]\s*\[([ xX])\]\s*(.+?)\s*$")
_PATH_LINE_RE = re.compile(r"^[ \t]*(source|output)[ \t]*:[ \t]*(/\S+)[ \t]*$", re.I | re.M)


def fields(schema: dict) -> list[dict]:
    return [f for group in schema["issue_form"]["groups"] for f in group["fields"]]


def option_values(spec: dict) -> list[str]:
    return list(spec.get("values") or spec.get("options") or [])


def _option_for(spec: dict, value: str) -> str:
    return spec["options"][option_values(spec).index(value)]


def schema_problems(schema: dict) -> list[str]:
    problems: list[str] = []
    flat = fields(schema)
    by_id = {f.get("id"): f for f in flat}
    ids: set = set()
    labels: set = set()
    for spec in flat:
        where = f"field {spec.get('id')}"
        for key in ("id", "label", "type", "description"):
            if not spec.get(key):
                problems.append(f"{where}: {key} is missing")
        if spec.get("id") in ids:
            problems.append(f"{where}: duplicate id")
        if spec.get("label") in labels:
            problems.append(f"{where}: duplicate label {spec.get('label')!r}")
        ids.add(spec.get("id"))
        labels.add(spec.get("label"))
        if spec.get("type") not in TYPES:
            problems.append(f"{where}: type must be one of {', '.join(TYPES)}")
        options = spec.get("options")
        if spec.get("type") in ("dropdown", "checkboxes"):
            if not options:
                problems.append(f"{where}: options are missing")
            elif "values" in spec and len(spec["values"]) != len(options):
                problems.append(f"{where}: values must match options one to one")
            for option in spec.get("flagged_options", []):
                if option not in (options or []):
                    problems.append(f"{where}: flagged option {option!r} is not an option")
        elif options:
            problems.append(f"{where}: only dropdown and checkboxes fields take options")
        if spec.get("pattern"):
            try:
                re.compile(spec["pattern"])
            except re.error as exc:
                problems.append(f"{where}: pattern does not compile: {exc}")
        for other, value in (spec.get("required_when") or {}).items():
            target = by_id.get(other)
            if not target or target.get("type") != "dropdown":
                problems.append(f"{where}: required_when names {other}, which is not a dropdown field")
            elif value not in option_values(target):
                problems.append(f"{where}: required_when value {value!r} is not a value of {other}")
    return problems


def load_schema(root: Path = REPO_ROOT) -> dict:
    schema = yamlio.load(root / SCHEMA_PATH)
    problems = schema_problems(schema)
    if problems:
        raise QuantError(f"{SCHEMA_PATH}: " + "; ".join(problems))
    return schema


def _requirement(spec: dict, schema: dict) -> str:
    if spec.get("required_when"):
        by_id = {f["id"]: f for f in fields(schema)}
        parts = [f"{by_id[k]['label']} is \"{_option_for(by_id[k], v)}\"" for k, v in spec["required_when"].items()]
        return "Required when " + " and ".join(parts) + "."
    return "Required." if spec.get("required") else "Optional."


def build_form(schema: dict) -> dict[str, Any]:
    spec_form = schema["issue_form"]
    form: dict[str, Any] = {"name": spec_form["name"], "description": spec_form["description"]}
    if spec_form.get("title"):
        form["title"] = spec_form["title"]
    body: list[dict[str, Any]] = []
    if spec_form.get("intro"):
        body.append({"type": "markdown", "attributes": {"value": spec_form["intro"]}})
    for group in spec_form["groups"]:
        if group.get("title"):
            body.append({"type": "markdown", "attributes": {"value": f"## {group['title']}"}})
        for spec in group["fields"]:
            if spec["type"] == "checkboxes":
                minimum = f"Required: tick at least {spec['min_checked']}. " if spec.get("min_checked") else ""
                description = minimum + spec["description"]
            else:
                description = f"{_requirement(spec, schema)} {spec['description']}"
            attributes: dict[str, Any] = {"label": spec["label"], "description": description}
            if spec.get("placeholder") and spec["type"] in ("input", "textarea"):
                attributes["placeholder"] = spec["placeholder"]
            if spec["type"] == "dropdown":
                attributes["options"] = list(spec["options"])
            elif spec["type"] == "checkboxes":
                attributes["options"] = [{"label": option} for option in spec["options"]]
            element: dict[str, Any] = {"type": spec["type"], "id": spec["id"], "attributes": attributes}
            # On a checkboxes element `required` would force a tick; here an empty selection is valid.
            if spec["type"] != "checkboxes":
                element["validations"] = {"required": bool(spec.get("required"))}
            body.append(element)
    form["body"] = body
    return form


def render_form(schema: dict) -> str:
    header = (
        f"# Generated from {SCHEMA_PATH}. Do not edit by hand.\n"
        f"# To change a field, edit {SCHEMA_PATH} and run: {REGENERATE}\n"
        "# A private repository does not enforce validations.required; `quant_cli.py intake check` is the gate.\n"
    )
    return header + yamlio.dumps(build_form(schema), width=1000)


def _comment(text: str) -> str:
    if "--" in text:
        raise QuantError(f"text cannot go inside an HTML comment because it contains '--': {text!r}")
    return f"<!-- {text} -->"


def render_template(schema: dict) -> str:
    lines = [
        "<!--",
        f"Generated from {SCHEMA_PATH}. Do not edit by hand. Regenerate with: {REGENERATE}",
        "Purpose: the request body for opening a quantization request through the API or from an agent.",
        "Usage: keep every ### heading and replace the hint comment under it with the content.",
        "Check before submitting: python3 scripts/quant_cli.py intake check --body-file <file>",
        "-->",
    ]
    for spec in fields(schema):
        requirement = _requirement(spec, schema)
        if requirement == "Optional.":
            requirement = "Optional; delete the whole section if it has no content."
        lines += ["", f"### {spec['label']}", ""]
        if spec["type"] == "checkboxes":
            minimum = f" Tick at least {spec['min_checked']}." if spec.get("min_checked") else ""
            lines.append(_comment(f"{spec['description']} Change the items you choose to [x] and leave the rest as [ ].{minimum}"))
            lines += [f"- [ ] {option}" for option in spec["options"]]
        elif spec["type"] == "dropdown":
            lines.append(_comment(f"{requirement} {spec['description']} Enter one of: {'; '.join(spec['options'])}"))
        else:
            lines.append(_comment(f"{requirement} {spec.get('expect') or spec['description']}"))
    return "\n".join(lines) + "\n"


def render_all(schema: dict) -> dict[str, str]:
    """``{repo-relative path: content}`` for every generated file."""
    return {schema["issue_form"]["file"]: render_form(schema), TEMPLATE_PATH: render_template(schema)}


def stale(schema: dict, root: Path = REPO_ROOT) -> list[str]:
    return [rel for rel, text in render_all(schema).items()
            if not (root / rel).exists() or (root / rel).read_text(encoding="utf-8") != text]


def write_all(schema: dict, root: Path = REPO_ROOT) -> list[str]:
    written = stale(schema, root)
    for rel, text in render_all(schema).items():
        if rel in written:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
    return written


def sections(body: str) -> tuple[dict[str, str], list[str]]:
    """The text under each ``### heading``, and the headings that appear more than once."""
    found: dict[str, list[str]] = {}
    repeated: list[str] = []
    current = None
    for line in body.replace("\r\n", "\n").split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            current = match.group(1)
            if current in found:
                repeated.append(current)
            found[current] = []
        elif current is not None:
            found[current].append(line)
    return {k: "\n".join(v) for k, v in found.items()}, repeated


def check(body: str, schema: dict) -> tuple[dict[str, Any], list[str]]:
    """The value of every field, and what the reporter has to fix. Issue text is data: nothing here runs it."""
    markers = {m.casefold() for m in schema["checker"]["empty_markers"]}
    found, repeated = sections(body)
    flat = fields(schema)
    values: dict[str, Any] = {}
    problems = [f"### {label} appears more than once; keep one" for label in repeated]
    for spec in flat:
        label, expect = spec["label"], spec.get("expect") or spec["description"]
        empty: Any = [] if spec["type"] == "checkboxes" else None
        if label not in found:
            values[spec["id"]] = empty
            if spec.get("required"):
                problems.append(f"{label}: the section is missing; keep the heading \"### {label}\"")
            continue
        text = _COMMENT_RE.sub("", found[label]).strip()
        if text.casefold() in markers:
            text = ""
        if spec["type"] == "checkboxes":
            ticked, unknown = [], []
            for line in text.splitlines():
                match = _TICK_RE.match(line)
                if match and match.group(1) != " ":
                    (ticked if match.group(2) in spec["options"] else unknown).append(match.group(2))
            if unknown:
                problems.append(f"{label}: not an option: {'; '.join(unknown)}")
            if len(ticked) < spec.get("min_checked", 0):
                problems.append(f"{label}: {expect}")
            values[spec["id"]] = [option_values(spec)[spec["options"].index(o)] for o in ticked]
            continue
        values[spec["id"]] = empty
        if not text:
            if spec.get("required"):
                problems.append(f"{label}: required. {expect}")
            continue
        if spec["type"] == "dropdown":
            if text in spec["options"]:
                values[spec["id"]] = option_values(spec)[spec["options"].index(text)]
            else:
                problems.append(f"{label}: {text!r} is not one of: {'; '.join(spec['options'])}")
            continue
        if spec["type"] == "input" and "\n" in text:
            problems.append(f"{label}: one line only. {expect}")
        elif spec.get("pattern") and not re.fullmatch(spec["pattern"], text):
            problems.append(f"{label}: {expect}")
        elif len(text) < spec.get("min_length", 0):
            problems.append(f"{label}: write at least {spec['min_length']} characters. {expect}")
        else:
            values[spec["id"]] = text
    by_id = {f["id"]: f for f in flat}
    for spec in flat:
        for other, value in (spec.get("required_when") or {}).items():
            if values.get(other) == value and not values.get(spec["id"]):
                problems.append(f"{spec['label']}: required when {by_id[other]['label']} is "
                                f"\"{_option_for(by_id[other], value)}\". {spec.get('expect') or spec['description']}")
    return values, problems


def flagged(values: dict[str, Any], schema: dict) -> list[str]:
    """Ticked options that affect other people, for the owner to see before the agent acts."""
    out = []
    for spec in fields(schema):
        for option in spec.get("flagged_options", []):
            if option_values(spec)[spec["options"].index(option)] in (values.get(spec["id"]) or []):
                out.append(option)
    return out


def request(values: dict[str, Any], database: dbmod.Database) -> dict[str, Any]:
    """The checked values the commands use. ``image``, ``work_dir``, ``port``, ``by`` and ``note`` are not request
    fields: a run started from a comment sets them from intake/launch.yml."""
    device = database.require("device", values["device"])
    return {
        "model": values["model"], "revision": values.get("revision"), "device": device["id"], "arch": device["arch"],
        "tp": int(values["tp"]) if values.get("tp") else None, "objective": values["objective"], "action": values["action"],
        "pipeline": values.get("pipeline"), "preferences": values.get("preferences"), "acceptance": values.get("acceptance"),
        "validation": values.get("validation") or [], "reference": values.get("reference"), "machine": values.get("machine"),
        "gpus": values.get("gpus"), "paths": values.get("paths"), "images": values.get("images"),
        "allowed": values.get("allowed_ops") or [], "notes": values.get("notes"),
        "image": None, "work_dir": None, "port": None, "by": None, "note": None,
    }


def request_paths(text: str | None) -> dict[str, str]:
    """The ``Source: /path`` and ``Output: /path`` lines of the paths field. Other wording is left to the agent."""
    return {m.group(1).lower(): m.group(2) for m in _PATH_LINE_RE.finditer(text or "")}


def commands(req: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's next commands for a checked request. ``needs`` names the allowed operation a step requires."""
    q = shlex.quote
    name = slug(req["model"])
    short = req["model"].split("/")[-1]
    hub, analysis, plan = f"run/hub/{name}.json", f"run/analysis/{name}.json", f"run/plans/{name}-{req['device']}.yml"
    revision = f" --revision {q(req['revision'])}" if req.get("revision") else ""
    # Without a TP, generate falls back to TP 8; listed GPUs bound what the job may use.
    tp_size = req.get("tp") or (len(req["gpus"].split(",")) if req.get("gpus") else None)
    tp = f" --tp {tp_size}" if tp_size else ""
    steps = [
        {"where": "local", "needs": None, "command": f"{CLI} hf search {q(req['model'])} --arch {req['arch']} --layout 3 --out {hub}"},
        {"where": "local", "needs": None, "command": f"{CLI} analyze --model {q(req['model'])}{revision} --out {analysis}"},
        {"where": "local", "needs": None, "command": f"{CLI} recommend --analysis {analysis} --arch {req['arch']} "
                                                     f"--device {req['device']}{tp} --objective {req['objective']} --hub {hub} --out {plan}"},
    ]
    if req.get("pipeline"):
        steps.append({"where": "local", "needs": None,
                      "command": f"{CLI} plan set-pipeline {plan} --kind {req['pipeline']} --by {q(req.get('by') or 'the request')} "
                                 f"--note {q(req.get('note') or 'the Pipeline field of the request')}"})
    steps.append({"where": "local", "needs": None, "command": f"{CLI} estimate {plan} --analysis {analysis}"})
    if "compat" in req["validation"]:
        steps.append({"where": "local", "needs": None, "command": f"{CLI} compat {plan} --analysis {analysis}"})
    if req["action"] != "quantize":
        return steps
    given = request_paths(req.get("paths"))
    source = q(given.get("source") or f"{MOUNT}/{short}")
    output = q(given.get("output") or f"{MOUNT}/{short}-{req['device']}")
    reference = ""
    if "compare" in req["validation"] and req.get("reference"):
        reference = req["reference"]
        if HF_ID_RE.fullmatch(reference):
            local = f"{MOUNT}/{reference.split('/')[-1]}"
            steps.append({"where": "host", "needs": "download", "command": f"hf download {q(reference)} --local-dir {local}"})
            reference = local
    steps.append({"where": "host", "needs": "download", "command": f"hf download {q(req['model'])}{revision} --local-dir {source}"})
    job = f"run/{name}-{req['device']}"
    flags = (f" --reference {q(reference)}" if reference else "") + (f" --image {q(req['image'])}" if req.get("image") else "") \
        + (f" --work-dir {q(req['work_dir'])}" if req.get("work_dir") else "")
    steps.append({"where": "local", "needs": None, "command": f"{CLI} generate {plan} --analysis {analysis} --model-path {source} "
                                                              f"--output-path {output} --job-dir {job}{flags}"})
    host = ["preflight"] + (["min"] if req.get("pipeline") in ("ptpc_convert", "quark_file2file") else []) + ["quantize", "check"] \
        + (["compare"] if reference else []) + (["eval"] if "gsm8k" in req["validation"] else [])
    gpus = f"GPUS={req['gpus']} " if req.get("gpus") else ""
    port = f"PORT={int(req['port'])} " if req.get("port") else ""
    steps += [{"where": "host", "needs": "run", "command": f"{gpus}{port if step == 'eval' else ''}./run.sh {step}"} for step in host]
    steps.append({"where": "local", "needs": None, "command": f"{CLI} record {job}"})
    return steps


def blocked(req: dict[str, Any], steps: list[dict[str, Any]]) -> list[str]:
    """Steps whose operation is not ticked under Allowed operations."""
    return [s["command"] for s in steps if s["needs"] and s["needs"] not in req["allowed"]]


COMMENT_MARKER = "<!-- agent-quant:intake-check -->"
GUIDE_PATH = "docs/user-guide.md"
LAUNCH_DOC = "docs/launching-agent.md"
OWNERS_PATH = "intake/owners.yml"
LAUNCH_PATH = "intake/launch.yml"


def _fence(lines: list[str]) -> list[str]:
    """A text block that no backtick run inside it can close, so issue text shows as typed and mentions nobody."""
    text = "\n".join(lines)
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return [f"{fence}text", text, fence]


def comment(problems: list[str], flagged_ops: list[str], plan: list[str] | None,
            issue: int | None = None, repo: str | None = None, launch: list[str] | None = None) -> str:
    """The issue comment the intake-check workflow keeps up to date. Text from the issue appears only in code blocks;
    ``launch`` is fixed text about the launch whitelist."""
    out = [COMMENT_MARKER]
    if problems:
        out += [f"## Request check: {len(problems)} problem(s)", "",
                "Edit the issue body to fix them, keeping the `###` headings. The check runs again after each edit.", ""]
        out += _fence(problems)
    else:
        out.append("## Request check: passes")
    if flagged_ops:
        out += ["", "Ticked operations that affect other people. The repository owner confirms them before the agent does them:", ""]
        out += _fence(flagged_ops)
    if plan:
        out += ["", "### Next commands", "",
                "What the agent runs, in order. A step marked [not allowed] needs its operation ticked under Allowed operations.", ""]
        out += _fence(plan)
    target = (f"issue #{issue}" + (f" of {repo}" if repo else "")) if issue else "this issue"
    guide, launch_doc = (f"https://github.com/{repo}/blob/HEAD/{p}" if repo else p for p in (GUIDE_PATH, LAUNCH_DOC))
    out += ["", "### What happens next", "",
            "This check does not start an agent, and nothing runs on a GPU yet. Once a Cursor Automation watches this "
            f"repository (none does yet), an owner listed in {OWNERS_PATH} starts a run with the start comment described "
            f"in {launch_doc}. Until then, ask an agent in Cursor or Claude Code, for example:", ""]
    out += _fence([f"Handle the quantization request in {target}. Follow AGENTS.md and agent/rules.md, "
                   "reply with the sections of templates/request-reply.md, and stop after the plan."])
    if launch:
        out += [""] + launch
    out += ["", "When you agree with the plan, tell the agent to go ahead. GPU steps run only on the machine the request "
                "names, from an agent session that can reach it, and only those whose operation is ticked. "
                f"The user guide covers each step through the database proposal: {guide}"]
    return "\n".join(out) + "\n"
