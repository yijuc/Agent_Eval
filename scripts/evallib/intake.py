"""The quantization request: the schema, the files generated from it, and the check of a filled-in body."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from . import db as dbmod
from . import l10n, yamlio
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

# The objective each Deployment goal plans with. The rules of `recommend` know objectives only, so until the search over
# parallel layouts reads the goal itself, a goal's plan is the plan of its objective (docs/user-guide.md lists why).
GOAL_OBJECTIVES = {"max_throughput": "balanced", "min_latency": "memory", "min_gpus": "memory", "fixed_tp": "balanced"}


def fields(schema: dict) -> list[dict]:
    """Every field a body may hold, including those the form no longer shows."""
    return [f for group in schema["issue_form"]["groups"] for f in group["fields"]]


def _on_form(spec: dict) -> bool:
    """Whether the form and the template show the field: one that newer fields replaced (``legacy_of``) or that is
    ``retired`` only stays readable in requests filed earlier."""
    return not spec.get("legacy_of") and not spec.get("retired")


def form_fields(schema: dict) -> list[dict]:
    """The fields the form and the template show."""
    return [f for f in fields(schema) if _on_form(f)]


def _replaces(spec: dict) -> list:
    """The ids of the fields that replaced a field the form no longer shows."""
    newer = spec.get("legacy_of") or []
    return list(newer) if isinstance(newer, list) else [newer]


def _labels(spec: dict) -> list:
    """Every heading the field may have in a body: its label, then the headings it had before."""
    return [spec.get("label"), *(spec.get("legacy_labels") or [])]


def headings(schema: dict) -> dict[str, dict]:
    """``{heading: field}`` for every heading a body may hold, the earlier ones included."""
    return {heading: spec for spec in fields(schema) for heading in _labels(spec)}


def _heading(spec: dict, found: dict[str, str]) -> str | None:
    """The heading a body uses for the field: its label, or else one it had before."""
    return next((h for h in _labels(spec) if h in found), None)


def option_values(spec: dict) -> list[str]:
    """The values of the options the form offers."""
    return list(spec.get("values") or spec.get("options") or [])


def _choices(spec: dict) -> list[tuple[str, str]]:
    """(option, value) of each choice a body may hold: the form's options, then those of requests filed earlier."""
    legacy = spec.get("legacy_options") or []
    return list(zip(spec.get("options") or [], option_values(spec))) + list(zip(legacy, spec.get("legacy_values") or legacy))


def _option_for(spec: dict, value: str) -> str:
    return next(option for option, v in _choices(spec) if v == value)


def schema_problems(schema: dict) -> list[str]:
    problems: list[str] = []
    flat = fields(schema)
    by_id = {f.get("id"): f for f in flat}
    ids: set = set()
    labels: set = set()
    replaced: set = set()
    for spec in flat:
        where = f"field {spec.get('id')}"
        for key in ("id", "label", "type", "description"):
            if not spec.get(key):
                problems.append(f"{where}: {key} is missing")
        if spec.get("id") in ids:
            problems.append(f"{where}: duplicate id")
        before = spec.get("legacy_labels")
        if before is not None and (not isinstance(before, list) or not before or not all(isinstance(h, str) and h for h in before)):
            problems.append(f"{where}: legacy_labels must list the headings the field had before")
        else:
            for heading in _labels(spec):
                if heading in labels:
                    problems.append(f"{where}: duplicate label {heading!r}")
                labels.add(heading)
        ids.add(spec.get("id"))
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
        legacy = spec.get("legacy_options")
        if legacy is not None:
            if spec.get("type") != "dropdown" or not isinstance(legacy, list) or not legacy:
                problems.append(f"{where}: legacy_options must list choices of a dropdown field")
            elif "legacy_values" in spec and len(spec["legacy_values"]) != len(legacy):
                problems.append(f"{where}: legacy_values must match legacy_options one to one")
            elif set(legacy) & set(options or []):
                problems.append(f"{where}: an option of the form cannot also be a legacy option")
        elif "legacy_values" in spec:
            problems.append(f"{where}: legacy_values needs legacy_options")
        if "legacy_of" in spec:
            if not _replaces(spec):
                problems.append(f"{where}: legacy_of must name the field or fields that replaced it")
            for newer_id in _replaces(spec):
                newer = by_id.get(newer_id) if isinstance(newer_id, str) else None
                if not newer or newer is spec or not _on_form(newer):
                    problems.append(f"{where}: legacy_of names {newer_id}, which is not a field of the form")
                elif newer_id in replaced:
                    problems.append(f"{where}: legacy_of names {newer_id}, which another field names already")
                replaced.add(newer_id)
        if "retired" in spec and (spec["retired"] is not True or "legacy_of" in spec):
            problems.append(f"{where}: retired must be true, on a field that no field replaced (no legacy_of)")
        if not _on_form(spec) and (spec.get("required") or spec.get("required_when")):
            problems.append(f"{where}: a field the form no longer shows cannot be required")
        if spec.get("pattern"):
            try:
                re.compile(spec["pattern"])
            except re.error as exc:
                problems.append(f"{where}: pattern does not compile: {exc}")
        for other, value in (spec.get("required_when") or {}).items():
            target = by_id.get(other)
            if not target or target.get("type") != "dropdown":
                problems.append(f"{where}: required_when names {other}, which is not a dropdown field")
            elif not _on_form(target):
                problems.append(f"{where}: required_when names {other}, which the form no longer shows")
            elif not _when(value) or any(v not in [c for _, c in _choices(target)] for v in _when(value)):
                problems.append(f"{where}: required_when value {value!r} is not a value of {other}, or a list of them")
    return problems


def _when(value: Any) -> list:
    """The values of a required_when condition: one value, or a list of them."""
    return list(value) if isinstance(value, list) else [value]


def load_schema(root: Path = REPO_ROOT) -> dict:
    schema = yamlio.load(root / SCHEMA_PATH)
    problems = schema_problems(schema)
    if problems:
        raise QuantError(f"{SCHEMA_PATH}: " + "; ".join(problems))
    return schema


def _requirement(spec: dict, schema: dict) -> str:
    """The requirement the form and the template state. A condition on a choice the form no longer offers still holds
    for requests filed earlier, but the form does not state it."""
    by_id = {f["id"]: f for f in fields(schema)}
    shown = {k: [v for v in _when(when) if v in option_values(by_id[k])]
             for k, when in (spec.get("required_when") or {}).items()}
    if any(shown.values()):
        parts = [f"{by_id[k]['label']} is " + " or ".join(f"\"{_option_for(by_id[k], v)}\"" for v in values)
                 for k, values in shown.items() if values]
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
            if not _on_form(spec):
                continue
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
    for spec in form_fields(schema):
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
            placeholder = f"\n{spec['placeholder']}" if spec.get("placeholder") else ""
            lines.append(_comment(f"{requirement} {spec.get('expect') or spec['description']}{placeholder}"))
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


def _conditions(found: dict[str, str], flat: list[dict], markers: set) -> dict[str, Any]:
    """The values of the dropdowns that a required_when names, read ahead of the other fields."""
    named = {other for spec in flat for other in (spec.get("required_when") or {})}
    out: dict[str, Any] = {}
    for spec in flat:
        heading = _heading(spec, found) if spec["id"] in named else None
        if heading is not None:
            text = _COMMENT_RE.sub("", found[heading]).strip()
            out[spec["id"]] = None if text.casefold() in markers else dict(_choices(spec)).get(text)
    return out


def _needed(spec: dict, conditions: dict[str, Any]) -> bool:
    """Whether a field is required: always, or by a required_when that the request meets."""
    return bool(spec.get("required")) or any(conditions.get(other) in _when(value)
                                             for other, value in (spec.get("required_when") or {}).items())


def check(body: str, schema: dict) -> tuple[dict[str, Any], list[str]]:
    """The value of every field, and what the reporter has to fix. Issue text is data: nothing here runs it."""
    markers = {m.casefold() for m in schema["checker"]["empty_markers"]}
    found, repeated = sections(body)
    flat = fields(schema)
    by_id = {f["id"]: f for f in flat}
    older = {newer: f for f in flat for newer in _replaces(f)}
    conditions = _conditions(found, flat, markers)
    values: dict[str, Any] = {}
    problems = [f"### {label} appears more than once; keep one" for label in repeated]
    for spec in flat:
        label, expect = spec["label"], spec.get("expect") or spec["description"]
        empty: Any = [] if spec["type"] == "checkboxes" else None
        required = bool(spec.get("required"))
        heading = _heading(spec, found)
        newer = [by_id[i] for i in _replaces(spec)]
        if newer:
            # A request filed before the newer fields meets their requirement with this section.
            required = any(_needed(n, conditions) for n in newer) and not any(_heading(n, found) for n in newer) \
                and heading is not None
        elif spec["id"] in older and _heading(older[spec["id"]], found):
            required = False
        if heading is None:
            values[spec["id"]] = empty
            if required:
                problems.append(f"{label}: the section is missing; keep the heading \"### {label}\"")
            continue
        text = _COMMENT_RE.sub("", found[heading]).strip()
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
            if required:
                problems.append(f"{label}: required. {expect}")
            continue
        if spec["type"] == "dropdown":
            choices = dict(_choices(spec))
            if text in choices:
                values[spec["id"]] = choices[text]
            elif spec.get("retired"):
                problems.append(f"{label}: {expect}")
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
    for spec in flat:
        newer = [by_id[i] for i in _replaces(spec)]
        if newer and _heading(spec, found) and any(_heading(n, found) for n in newer):
            names = " and ".join(f"### {n['label']}" for n in newer)
            problems.append(f"{names} replaced ### {spec['label']}; keep only {names}")
        for before in _labels(spec)[1:]:
            if before in found and spec["label"] in found:
                problems.append(f"### {spec['label']} replaced ### {before}; keep only ### {spec['label']}")
        if spec.get("retired"):
            values[spec["id"]] = [] if spec["type"] == "checkboxes" else None
    for spec in flat:
        if spec["id"] in older and _heading(older[spec["id"]], found):
            # A request filed before this field meets its requirement with the section of the field it replaced.
            continue
        for other, value in (spec.get("required_when") or {}).items():
            if values.get(other) in _when(value) and not values.get(spec["id"]):
                problems.append(f"{spec['label']}: required when {by_id[other]['label']} is "
                                f"\"{_option_for(by_id[other], values[other])}\". {spec.get('expect') or spec['description']}")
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
    """The checked values the commands use. ``image``, ``gpus_allowed``, ``work_dir`` and ``port`` are not request
    fields: a run started from a comment sets them from intake/launch.yml, ``pipeline`` and ``plan_tp`` from its plan,
    and ``issue``, ``plan_id`` and ``plan_hash`` from the issue and the plan record its start comment names. Such a run
    also fills empty paths and images with the machine's defaults. The plan always chooses the pipeline: the Pipeline
    section of a request filed while the form had it is ignored.
    ``objective`` is the one the plan is made with: a request filed before the Deployment goal field keeps its
    Objective, and a goal plans with its GOAL_OBJECTIVES entry.
    ``source_path`` and ``output_path`` come from the two path fields, or from the "Source:" and "Output:" lines of a
    request filed before them; ``paths`` and ``images`` are the text of the sections such a request has instead of the
    path and image fields. An accuracy test (action ``accuracy``) has no goal or objective; ``benchmarks`` and
    ``checkpoint`` are its fields, and ``plan_runs`` is what its plan runs (``{"test", "source"}``), which a run started
    from a comment takes from the plan."""
    device = database.require("device", values["device"])
    objective = values.get("objective") or GOAL_OBJECTIVES.get(values.get("goal") or "")
    given = request_paths(values.get("paths"))
    return {
        "model": values["model"], "revision": values.get("revision"), "device": device["id"], "arch": device["arch"],
        "tp": int(values["tp"]) if values.get("tp") else None, "goal": values.get("goal"), "objective": objective,
        "action": values["action"],
        "pipeline": None, "preferences": values.get("preferences"), "acceptance": values.get("acceptance"),
        "validation": values.get("validation") or [], "machine": values.get("machine"), "gpus": values.get("gpus"),
        "source_path": values.get("source_path") or given.get("source"),
        "output_path": values.get("output_path") or given.get("output"), "paths": values.get("paths"),
        "quant_image": values.get("quant_image"), "eval_image": values.get("eval_image"), "images": values.get("images"),
        "allowed": values.get("allowed_ops") or [], "upload_repo": values.get("upload_repo"), "notes": values.get("notes"),
        "benchmarks": values.get("benchmarks") or [], "checkpoint": values.get("checkpoint"),
        "image": None, "gpus_allowed": None, "plan_tp": None, "work_dir": None, "port": None,
        "plan_edits": [], "issue": None, "plan_id": None, "plan_hash": None, "plan_runs": None,
    }


def request_paths(text: str | None) -> dict[str, str]:
    """The ``Source: /path`` and ``Output: /path`` lines of the Paths on the target machine section of a request filed
    before the two path fields. Other wording is left to the agent."""
    return {m.group(1).lower(): m.group(2) for m in _PATH_LINE_RE.finditer(text or "")}


def _issue_suffix(req: dict[str, Any]) -> str:
    return f"-issue{int(req['issue'])}" if req.get("issue") else ""


def files(req: dict[str, Any]) -> tuple[str, str, str]:
    """The run's Hub report, analysis and plan paths. A request from an issue has the issue number in each, so two issues
    for the same model never write the same file."""
    name, suffix = slug(req["model"]), _issue_suffix(req)
    kind = "-accuracy" if req.get("action") == ACCURACY else ""
    return (f"run/hub/{name}{suffix}.json", f"run/analysis/{name}{suffix}.json",
            f"run/plans/{name}-{req['device']}{kind}{suffix}.yml")


ACCURACY = "accuracy"


def checkpoint_paths(req: dict[str, Any]) -> tuple[str, str, str | None]:
    """(source model path, path of the checkpoint tested, HuggingFace id to download it from or None) on the GPU host, for
    an accuracy test. With no Checkpoint to test the source model is tested; a HuggingFace checkpoint is downloaded next
    to the source model's default place."""
    short = req["model"].split("/")[-1]
    source = req.get("source_path") or f"{MOUNT}/{short}"
    checkpoint = req.get("checkpoint") or ""
    if not checkpoint:
        return source, source, None
    if checkpoint.startswith("/"):
        return source, checkpoint.rstrip("/"), None
    repo = checkpoint.split("@", 1)[0]
    return source, req.get("checkpoint_path") or f"{MOUNT}/{repo.split('/')[-1]}", checkpoint


def accuracy_commands(req: dict[str, Any]) -> list[dict[str, Any]]:
    """The commands of an accuracy test: the plan, the downloads it needs, the evaluation-only job and its record. Nothing
    quantizes. ``plan_runs`` (from the plan) says whether the checkpoint and the source model are run; without it, as
    before a plan exists, both downloads are listed with a note."""
    q = shlex.quote
    _, analysis, plan = files(req)
    revision = f" --revision {q(req['revision'])}" if req.get("revision") else ""
    tp_size = req.get("tp") or (len(req["gpus"].split(",")) if req.get("gpus") else None)
    source, tested, hub = checkpoint_paths(req)
    runs = req.get("plan_runs")
    image = req.get("eval_image")
    steps: list[dict[str, Any]] = []
    if req.get("plan_hash"):
        # A run started on a plan record: the launch check rebuilt the accuracy test plan, checked its hash and wrote it.
        steps.append({"where": "local", "needs": None, "command": f"{CLI} plan hash {plan} --expect {req['plan_hash']}"})
    else:
        steps.append({"where": "local", "needs": None, "command": (
            f"{CLI} eval plan --model {q(req['model'])}{revision} --device {req['device']}"
            + (f" --tp {tp_size}" if tp_size else "") + (f" --gpus {q(req['gpus'])}" if req.get("gpus") else "")
            + (f" --checkpoint {q(req['checkpoint'])}" if req.get("checkpoint") else "")
            + f" --benchmarks {','.join(req.get('benchmarks') or ['gsm8k'])}"
            + (f" --eval-image {q(image)}" if image else "") + f" --out {plan}")})
    test_runs = runs is None or runs.get("test")
    source_runs = runs is None or runs.get("source")
    unknown = "only when the plan runs the source model" if runs is None else ""
    if (test_runs and not req.get("checkpoint")) or (source_runs and req.get("checkpoint")):
        steps.append({"where": "host", "needs": "download", "note": unknown if req.get("checkpoint") else "",
                      "command": f"hf download {q(req['model'])}{revision} --local-dir {q(source)}"})
    if hub and test_runs:
        repo, _, rev = hub.partition("@")
        rev = req.get("checkpoint_revision") or rev
        steps.append({"where": "host", "needs": "download", "note": "",
                      "command": f"hf download {q(repo)}" + (f" --revision {q(rev)}" if rev else "")
                                 + f" --local-dir {q(tested)}"})
    job = f"run/{slug(req['model'])}-{req['device']}-accuracy{_issue_suffix(req)}"
    flags = (f" --eval-image {q(image)}" if image else "") + (f" --work-dir {q(req['work_dir'])}" if req.get("work_dir") else "")
    steps.append({"where": "local", "needs": None, "command": f"{CLI} generate {plan} --model-path {q(source)} "
                                                              f"--output-path {q(tested)} --job-dir {job}{flags}"})
    gpus = f"GPUS={req['gpus']} " if req.get("gpus") else (f"GPUS_ALLOWED={q(req['gpus_allowed'])} " if req.get("gpus_allowed") else "")
    tp = f"TP={int(req['plan_tp'])} " if req.get("plan_tp") else ""
    port = f"PORT={int(req['port'])} " if req.get("port") else ""
    host = ["preflight"] + (["eval"] if test_runs else []) + (["eval-source"] if source_runs and req.get("checkpoint") else [])
    for step in host:
        env = gpus + (tp + port if step != "preflight" else "")
        steps.append({"where": "host", "needs": "run", "note": unknown if step == "eval-source" else "",
                      "command": f"{env}./run.sh {step}"})
    steps.append({"where": "local", "needs": None, "command": f"{CLI} record {job}"})
    return steps


def commands(req: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's next commands for a checked request. ``needs`` names the allowed operation a step requires, and
    ``note``, when there is one, when the step applies."""
    if req.get("action") == ACCURACY:
        return accuracy_commands(req)
    q = shlex.quote
    hub, analysis, plan = files(req)
    name = slug(req["model"])
    short = req["model"].split("/")[-1]
    revision = f" --revision {q(req['revision'])}" if req.get("revision") else ""
    # Without a TP, generate falls back to TP 8; listed GPUs bound what the job may use.
    tp_size = req.get("tp") or (len(req["gpus"].split(",")) if req.get("gpus") else None)
    tp = f" --tp {tp_size}" if tp_size else ""
    steps = [
        {"where": "local", "needs": None, "command": f"{CLI} analyze --model {q(req['model'])}{revision} --out {analysis}"},
    ]
    if req.get("plan_hash"):
        # A run started on a plan record: the launch check rebuilt the plan with its plan edits, checked its hash and
        # wrote it to `plan`.
        steps.append({"where": "local", "needs": None, "command": f"{CLI} plan hash {plan} --expect {req['plan_hash']}"})
    else:
        steps.insert(0, {"where": "local", "needs": None,
                         "command": f"{CLI} hf search {q(req['model'])} --arch {req['arch']} --layout 3 --out {hub}"})
        steps.append({"where": "local", "needs": None, "command": f"{CLI} recommend --analysis {analysis} --arch {req['arch']} "
                                                                  f"--device {req['device']}{tp} --objective {req['objective']} "
                                                                  f"--hub {hub} --out {plan}"})
    steps.append({"where": "local", "needs": None, "command": f"{CLI} estimate {plan} --analysis {analysis}"})
    if "compat" in req["validation"]:
        steps.append({"where": "local", "needs": None, "command": f"{CLI} compat {plan} --analysis {analysis}"})
    if req["action"] != "quantize":
        return steps
    source = q(req.get("source_path") or f"{MOUNT}/{short}")
    output = q(req.get("output_path") or f"{MOUNT}/{short}-{req['device']}")
    # A plan that takes a published checkpoint (existing) downloads it in its quantize step and never reads the source.
    existing = req.get("pipeline") == "existing"
    if not existing:
        steps.append({"where": "host", "needs": "download", "command": f"hf download {q(req['model'])}{revision} --local-dir {source}"})
    job = f"run/{name}-{req['device']}{_issue_suffix(req)}"
    # The image fields of a request are the agent's to weigh; only a run started from a comment, which sets ``image``,
    # takes the images as they are.
    flags = (f" --image {q(req['image'])}" if req.get("image") else "") \
        + (f" --eval-image {q(req['eval_image'])}" if req.get("image") and req.get("eval_image") else "") \
        + (f" --work-dir {q(req['work_dir'])}" if req.get("work_dir") else "")
    steps.append({"where": "local", "needs": None, "command": f"{CLI} generate {plan} --analysis {analysis} --model-path {source} "
                                                              f"--output-path {output} --job-dir {job}{flags}"})
    host = ["preflight"] + (["min"] if req.get("pipeline") in ("ptpc_convert", "quark_file2file") else []) + ["quantize", "check"] \
        + (["eval"] if "gsm8k" in req["validation"] else [])
    gpus = f"GPUS={req['gpus']} " if req.get("gpus") else (f"GPUS_ALLOWED={q(req['gpus_allowed'])} " if req.get("gpus_allowed") else "")
    # The job's TP falls back to 8 when the plan has none; the run's TP is the one its plan report shows.
    tp = f"TP={int(req['plan_tp'])} " if req.get("plan_tp") else ""
    port = f"PORT={int(req['port'])} " if req.get("port") else ""
    steps += [{"where": "host", "needs": "download" if existing and step == "quantize" else "run",
               "command": f"{gpus}{tp + port if step == 'eval' else ''}./run.sh {step}"} for step in host]
    steps.append({"where": "local", "needs": None, "command": f"{CLI} record {job}"})
    return steps


def blocked(req: dict[str, Any], steps: list[dict[str, Any]]) -> list[str]:
    """Steps whose operation is not ticked under Allowed operations."""
    return [s["command"] for s in steps if s["needs"] and s["needs"] not in req["allowed"]]


COMMENT_MARKER = "<!-- agent-quant:intake-check -->"
PLAN_ID_RE = re.compile(r"\d+-\d+")
_COMMENT_TEXT: dict[str, dict] = {
    "en": {
        "problems": "Request check: {n} problem(s)", "passes": "Request check: passed",
        "problems_plan": "Request check (plan {id}): {n} problem(s)", "passes_plan": "Request check (plan {id}): passed",
        "fix": "Edit the issue body to fix them, keeping the `###` headings. The check runs again after each edit.",
        "flagged": "Ticked operations that affect other people. The repository owner confirms them before the agent does them:",
        "no_report": "No plan report this time: {why}.",
        "why": {"not_read": "the model was not read in this run",
                "hub": "the HuggingFace Hub could not be read for this model (not found, gated, or unreachable)",
                "analysis": "the model could not be analyzed or planned"},
        "why_unexpected": "unexpected {name} while reading the model",
        "next_head": "### What happens next",
        "next": "Nothing starts from this comment, and nothing runs on a GPU. When an owner starts the run it follows the plan "
                "above ({doc}).",
        "fix_next": "Fix the problems above, then ask an agent in Cursor or Claude Code, for example: "
                    "\"Handle the quantization request in {target}. Follow AGENTS.md and agent/rules.md, and stop after the plan.\" "
                    "The user guide covers each step through the database proposal: {guide}",
    },
}
GUIDE_PATH = "docs/user-guide.md"
LAUNCH_DOC = "docs/launching-agent.md"
OWNERS_PATH = "intake/owners.yml"
LAUNCH_PATH = "intake/launch.yml"


_COMMENT_TEXT.update(l10n.extra("comment"))


def _fence(lines: list[str]) -> list[str]:
    """A text block that no backtick run inside it can close, so issue text shows as typed and mentions nobody."""
    text = "\n".join(lines)
    fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", text)), default=0))
    return [f"{fence}text", text, fence]


def comment_marker(plan_id: str | None = None) -> str:
    """The first line of an intake-check comment. The workflow edits the bot's comment that has the same first line, or
    posts a new one: each plan id keeps a comment of its own, and the checks before the issue's first plan share one."""
    if plan_id is None:
        return COMMENT_MARKER
    if not PLAN_ID_RE.fullmatch(plan_id):
        raise QuantError(f"not a plan id: {plan_id!r}")
    return f"<!-- agent-quant:intake-check plan={plan_id} -->"


def comment(problems: list[str], flagged_ops: list[str], report: list[str] | None, issue: int | None = None,
            repo: str | None = None, launch: list[str] | None = None, lang: str = "en", unavailable: str | None = None,
            plan_id: str | None = None) -> str:
    """The issue comment the intake-check workflow keeps up to date for a plan id. Text from the issue appears only in code
    blocks; ``report`` is the plan report (``planreport.render``) of plan ``plan_id``, ``unavailable`` says why there is none
    for a request that passes the check, and ``launch`` is fixed text about the launch whitelist."""
    t = _COMMENT_TEXT[lang]
    out = [comment_marker(plan_id)]
    if problems:
        title = t["problems_plan"].format(id=plan_id, n=len(problems)) if plan_id else t["problems"].format(n=len(problems))
        out += [f"## {title}", "", t["fix"], ""]
        out += _fence(problems)
    else:
        out.append(f"## {t['passes_plan'].format(id=plan_id) if plan_id else t['passes']}")
    if flagged_ops:
        out += ["", t["flagged"], ""]
        out += _fence(flagged_ops)
    if report:
        out += [""] + report
    elif unavailable and not problems:
        why = t["why_unexpected"].format(name=unavailable.split(":", 1)[1]) if unavailable.startswith("unexpected:") else t["why"][unavailable]
        out += ["", t["no_report"].format(why=why)]
    launch_doc = f"https://github.com/{repo}/blob/HEAD/{LAUNCH_DOC}" if repo else LAUNCH_DOC
    if launch:
        out += [""] + launch
    if not problems:
        out += ["", t["next_head"], "", t["next"].format(doc=launch_doc)]
    else:
        target = (f"issue #{issue}" + (f" of {repo}" if repo else "")) if issue else "this issue"
        guide = f"https://github.com/{repo}/blob/HEAD/{GUIDE_PATH}" if repo else GUIDE_PATH
        out += ["", t["next_head"], "", t["fix_next"].format(guide=guide, target=target)]
    return "\n".join(out) + "\n"
