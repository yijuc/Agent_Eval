"""Database change proposals.

Tools never edit db/ directly. They write a proposal under db/proposals/; a person reviews it and
applies it with `db apply --proposal <file> --confirm --by <name>`. Applying first replays the
change on a scratch copy of db/ and refuses if the result fails `db check`.

An added record may come with files of its own, such as the per-question results of an accuracy
baseline (`<id>.items.jsonl.gz`). The change lists them under `files`, the proposal keeps them in
`<proposal id>.files/` next to it, and applying copies them next to the record.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from . import db as dbmod
from . import yamlio
from .common import ID_RE, REPO_ROOT, QuantError, today

PROPOSAL_DIR = Path("db") / "proposals"
OPS = ("add", "update", "supersede")
# A file that comes with an added record: the record id, then a dot and lowercase words, as in <id>.items.jsonl.gz.
FILE_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


def new_proposal(proposal_id: str, reason: str, changes: list[dict], created_by: str, problems: list[str] | None = None) -> dict:
    if not ID_RE.match(proposal_id):
        raise QuantError(f"'{proposal_id}' is not a valid proposal id")
    return {
        "id": proposal_id,
        "status": "pending",
        "created": today(),
        "created_by": created_by,
        "reason": reason,
        "problems": list(problems or []),
        "changes": changes,
        "approved_by": None,
        "applied": None,
    }


def staged_dir(path: Path) -> Path:
    """Where a proposal keeps the files of the records it adds: ``<proposal id>.files/`` next to it."""
    path = Path(path)
    return path.parent / f"{path.stem}.files"


def write(proposal: dict, root: Path = REPO_ROOT, directory: Path | None = None,
          files: dict[str, bytes] | None = None) -> Path:
    """Write the proposal, and ``files`` (``{name: content}``, the files its added records list) into its staged_dir."""
    target_dir = Path(directory) if directory else Path(root) / PROPOSAL_DIR
    path = target_dir / f"{proposal['id']}.yml"
    if path.exists():
        raise QuantError(f"{path} already exists; pick another proposal id")
    listed = sorted(name for change in proposal.get("changes") or [] for name in change.get("files") or [])
    if sorted(files or {}) != listed:
        raise QuantError(f"the proposal lists the files {', '.join(listed) or 'none'} but was given "
                         f"{', '.join(sorted(files or {})) or 'none'}")
    if files:
        staged = staged_dir(path)
        if staged.exists():
            raise QuantError(f"{staged} already exists; pick another proposal id")
        staged.mkdir(parents=True)
        for name, data in files.items():
            (staged / name).write_bytes(data)
    yamlio.write(path, proposal, header=(
        "Database change proposal. Review it, then apply with\n"
        f"  python3 scripts/quant_cli.py db apply --proposal {path.name} --confirm --by <your name>"
        + (f"\nThe files its records add are in {staged_dir(path).name}/." if files else "")
    ))
    return path


def load(path: Path) -> dict:
    data = yamlio.load(path)
    if not isinstance(data, dict) or "changes" not in data:
        raise QuantError(f"{path} is not a proposal")
    return data


def _dir_kinds(schema: dict) -> dict[str, str]:
    return {k: v["location"]["dir"] for k, v in schema["kinds"].items() if "dir" in v["location"]}


def structure_problems(proposal: dict, schema: dict) -> list[str]:
    problems = list(proposal.get("problems") or [])
    kinds = _dir_kinds(schema)
    if proposal.get("status") != "pending":
        problems.append(f"status is '{proposal.get('status')}', not pending")
    for i, change in enumerate(proposal.get("changes") or []):
        where = f"changes[{i}]"
        op, kind = change.get("op"), change.get("kind")
        if op not in OPS:
            problems.append(f"{where}: op must be one of {', '.join(OPS)}")
        if kind not in kinds:
            problems.append(f"{where}: kind must be one of {', '.join(sorted(kinds))} (one file per record)")
        if op == "add" and not isinstance(change.get("record"), dict):
            problems.append(f"{where}: add needs a record")
        if op in ("update", "supersede") and not change.get("id"):
            problems.append(f"{where}: {op} needs an id")
        if op == "update" and not (change.get("set") or change.get("unset")):
            problems.append(f"{where}: update needs set or unset")
        if op == "supersede" and not change.get("by"):
            problems.append(f"{where}: supersede needs by (the id of the result that replaces it)")
        names = change.get("files")
        if names is not None:
            rid = str((change.get("record") or {}).get("id") or "")
            if op != "add":
                problems.append(f"{where}: only an add brings files")
            elif not isinstance(names, list) or not names or not all(
                    isinstance(n, str) and FILE_RE.fullmatch(n) and n.startswith(rid + ".") and not n.endswith(".yml")
                    for n in names):
                problems.append(f"{where}: files must list file names that start with the record id and a dot, "
                                "such as <id>.items.jsonl.gz")
    if not proposal.get("changes"):
        problems.append("no changes")
    return problems


def _apply_changes(root: Path, proposal: dict, schema: dict, staged: Path | None = None) -> list[Path]:
    kinds = _dir_kinds(schema)
    written = []
    header = f"Changed by proposal {proposal['id']}."
    for change in proposal["changes"]:
        directory = root / kinds[change["kind"]]
        if change["op"] == "add":
            record = change["record"]
            path = directory / f"{record.get('id')}.yml"
            if path.exists():
                raise QuantError(f"cannot add {change['kind']} '{record.get('id')}': it already exists")
            for name in change.get("files") or []:
                source, target = (staged / name) if staged else None, directory / name
                if source is None or not source.is_file():
                    raise QuantError(f"the file {name} of {change['kind']} '{record.get('id')}' is not in "
                                     f"{staged.name if staged else 'the proposal'}/")
                if target.exists():
                    raise QuantError(f"cannot add {name}: it already exists")
                directory.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                written.append(target)
            yamlio.write(path, record, header=f"Added by proposal {proposal['id']}.")
        else:
            path = directory / f"{change['id']}.yml"
            if not path.exists():
                raise QuantError(f"no {change['kind']} '{change['id']}' to {change['op']}")
            record = yamlio.load(path)
            if change["op"] == "update":
                record.update(change.get("set") or {})
                for name in change.get("unset") or []:
                    record.pop(name, None)
            else:
                record["status"] = "superseded"
                record["superseded_by"] = change["by"]
                record.pop("preferred", None)
            yamlio.write(path, record, header=header)
        written.append(path)
    return written


def dry_run(proposal: dict, root: Path = REPO_ROOT, staged: Path | None = None) -> list[str]:
    """Problems the proposal would cause, found by applying it to a scratch copy of db/. ``staged`` is the proposal's
    staged_dir, which holds the files its added records list."""
    root = Path(root)
    schema = dbmod.load_schema(root)
    problems = structure_problems(proposal, schema)
    if problems:
        return problems
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        shutil.copytree(root / "db", scratch / "db")
        try:
            _apply_changes(scratch, proposal, schema, staged)
        except QuantError as exc:
            return [str(exc)]
        return [str(p) for p in dbmod.check(scratch)]


def summarize(proposal: dict) -> list[str]:
    lines = [f"Proposal {proposal['id']} ({proposal.get('status')}): {proposal.get('reason', '').strip()}"]
    for change in proposal.get("changes") or []:
        if change.get("op") == "add":
            rec = change.get("record") or {}
            lines.append(f"  add {change.get('kind')} {rec.get('id')}: {rec.get('title', '')}")
            lines += [f"    with file {name}" for name in change.get("files") or []]
        elif change.get("op") == "update":
            fields = ", ".join(sorted((change.get("set") or {}).keys()) + [f"-{f}" for f in change.get("unset") or []])
            lines.append(f"  update {change.get('kind')} {change.get('id')}: {fields}")
        else:
            lines.append(f"  supersede {change.get('kind')} {change.get('id')} by {change.get('by')}")
    for problem in proposal.get("problems") or []:
        lines.append(f"  open problem: {problem}")
    return lines


def apply(path: Path, confirm: bool, by: str | None, root: Path = REPO_ROOT) -> tuple[bool, list[str]]:
    """Apply a proposal. Without ``confirm`` it only reports what would change."""
    root = Path(root)
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = root / PROPOSAL_DIR / path
    proposal = load(path)
    lines = summarize(proposal)
    problems = dry_run(proposal, root, staged_dir(path))
    if problems:
        return False, lines + ["Not applied. Fix these first:"] + [f"  {p}" for p in problems]
    if not confirm:
        return False, lines + ["Not applied: rerun with --confirm --by <name> after a person has reviewed it."]
    if not by or not by.strip():
        return False, lines + ["Not applied: --by must name the person who approved it."]
    written = _apply_changes(root, proposal, dbmod.load_schema(root), staged_dir(path))
    proposal["status"] = "applied"
    proposal["approved_by"] = by.strip()
    proposal["applied"] = today()
    yamlio.write(path, proposal, header="Database change proposal (applied).")
    return True, lines + ["Applied. Files written:"] + [f"  {p.relative_to(root)}" for p in written]


def reject(path: Path, by: str, note: str, root: Path = REPO_ROOT) -> None:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = Path(root) / PROPOSAL_DIR / path
    proposal = load(path)
    proposal["status"] = "rejected"
    proposal["approved_by"] = by
    proposal["rejected_note"] = note
    yamlio.write(path, proposal, header="Database change proposal (rejected).")
