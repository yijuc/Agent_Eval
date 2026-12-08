"""Database change proposals.

Tools never edit db/ directly. They write a proposal under db/proposals/; a person reviews it and
applies it with `db apply --proposal <file> --confirm --by <name>`. Applying first replays the
change on a scratch copy of db/ and refuses if the result fails `db check`.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from . import db as dbmod
from . import yamlio
from .common import ID_RE, REPO_ROOT, QuantError, today

PROPOSAL_DIR = Path("db") / "proposals"
OPS = ("add", "update", "supersede")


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


def write(proposal: dict, root: Path = REPO_ROOT, directory: Path | None = None) -> Path:
    target_dir = Path(directory) if directory else Path(root) / PROPOSAL_DIR
    path = target_dir / f"{proposal['id']}.yml"
    if path.exists():
        raise QuantError(f"{path} already exists; pick another proposal id")
    yamlio.write(path, proposal, header=(
        "Database change proposal. Review it, then apply with\n"
        f"  python3 scripts/quant_cli.py db apply --proposal {path.name} --confirm --by <your name>"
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
    if not proposal.get("changes"):
        problems.append("no changes")
    return problems


def _apply_changes(root: Path, proposal: dict, schema: dict) -> list[Path]:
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


def dry_run(proposal: dict, root: Path = REPO_ROOT) -> list[str]:
    """Problems the proposal would cause, found by applying it to a scratch copy of db/."""
    root = Path(root)
    schema = dbmod.load_schema(root)
    problems = structure_problems(proposal, schema)
    if problems:
        return problems
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        shutil.copytree(root / "db", scratch / "db")
        try:
            _apply_changes(scratch, proposal, schema)
        except QuantError as exc:
            return [str(exc)]
        return [str(p) for p in dbmod.check(scratch)]


def summarize(proposal: dict) -> list[str]:
    lines = [f"Proposal {proposal['id']} ({proposal.get('status')}): {proposal.get('reason', '').strip()}"]
    for change in proposal.get("changes") or []:
        if change.get("op") == "add":
            rec = change.get("record") or {}
            lines.append(f"  add {change.get('kind')} {rec.get('id')}: {rec.get('title', '')}")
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
    problems = dry_run(proposal, root)
    if problems:
        return False, lines + ["Not applied. Fix these first:"] + [f"  {p}" for p in problems]
    if not confirm:
        return False, lines + ["Not applied: rerun with --confirm --by <name> after a person has reviewed it."]
    if not by or not by.strip():
        return False, lines + ["Not applied: --by must name the person who approved it."]
    written = _apply_changes(root, proposal, dbmod.load_schema(root))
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
