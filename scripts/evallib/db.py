"""Load and check the evaluation database under db/.

db/schema.yml defines every record kind. Loading never stops at the first problem: it collects all of them, so one
`db check` run lists everything that needs fixing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import yamlio
from .common import ID_RE, REPO_ROOT, EvalError, is_date

STATUS_RANK = {"confirmed": 0, "trial": 1, "superseded": 2}


@dataclass(frozen=True)
class Problem:
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


@dataclass
class Database:
    root: Path
    schema: dict
    records: dict[str, dict[str, dict]] = field(default_factory=dict)
    origin: dict[tuple[str, str], Path] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)

    def get(self, kind: str, record_id: str) -> dict | None:
        return self.records.get(kind, {}).get(record_id)

    def all(self, kind: str) -> list[dict]:
        return list(self.records.get(kind, {}).values())

    def location(self, kind: str) -> dict:
        return self.schema["kinds"][kind]["location"]


def load_schema(root: Path = REPO_ROOT) -> dict:
    path = Path(root) / "db" / "schema.yml"
    if not path.is_file():
        raise EvalError(f"{path} is missing")
    return yamlio.load(path)


class _Checker:
    def __init__(self, schema: dict, problems: list[Problem]):
        self.schema, self.problems = schema, problems
        self.refs: list[tuple[str, str, str]] = []

    def bad(self, where: str, message: str) -> None:
        self.problems.append(Problem(where, message))

    def fields(self, value: Any, specs: dict, where: str) -> None:
        if not isinstance(value, dict):
            return self.bad(where, "must be a mapping")
        for name in value:
            if name not in specs:
                self.bad(f"{where}.{name}", "is not a field of this record")
        for name, spec in specs.items():
            if name not in value:
                if spec.get("required"):
                    self.bad(f"{where}.{name}", "is required")
                continue
            self.one(value[name], spec, f"{where}.{name}")

    def one(self, value: Any, spec: dict, where: str) -> None:
        kind = spec["type"]
        if value is None:
            if not spec.get("nullable"):
                self.bad(where, "must not be null")
            return
        if kind == "id":
            if not isinstance(value, str) or not ID_RE.match(value):
                self.bad(where, f"'{value}' is not a lowercase id")
        elif kind == "str":
            if not isinstance(value, str):
                self.bad(where, "must be a string")
        elif kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                self.bad(where, "must be an integer")
        elif kind == "num":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                self.bad(where, "must be a number")
        elif kind == "bool":
            if not isinstance(value, bool):
                self.bad(where, "must be true or false")
        elif kind == "date":
            if not is_date(value):
                self.bad(where, "must be a YYYY-MM-DD date")
        elif kind == "enum":
            allowed = spec.get("values") or self.schema.get(spec.get("values_from"), [])
            if value not in allowed:
                self.bad(where, f"'{value}' is not one of {', '.join(map(str, allowed))}")
        elif kind == "ref":
            if not isinstance(value, str):
                self.bad(where, "must be a string")
            else:
                self.refs.append((where, spec["kind"], value))
        elif kind == "object":
            self.fields(value, spec["fields"], where)
        elif kind == "list":
            if not isinstance(value, list):
                return self.bad(where, "must be a list")
            for i, item in enumerate(value):
                self.one(item, spec.get("of", {"type": "any"}), f"{where}[{i}]")
        elif kind == "map":
            if not isinstance(value, dict):
                self.bad(where, "must be a mapping")
        elif kind != "any":
            self.bad(where, f"schema uses unknown type '{kind}'")


def _iter_location(root: Path, location: dict, problems: list[Problem]):
    if "file" in location:
        path = root / location["file"]
        if not path.exists():
            problems.append(Problem(location["file"], "file is missing"))
            return
        try:
            data = yamlio.load(path) or {}
        except Exception as exc:
            problems.append(Problem(location["file"], f"not valid YAML: {exc}"))
            return
        entries = data.get(location["key"]) if isinstance(data, dict) else None
        if not isinstance(entries, list):
            problems.append(Problem(location["file"], f"needs a list under '{location['key']}'"))
            return
        for i, entry in enumerate(entries):
            yield path, f"{location['file']}:{location['key']}[{i}]", entry
        return
    directory = root / location["dir"]
    for path in sorted(directory.glob("*.yml")):
        rel = str(path.relative_to(root))
        try:
            entry = yamlio.load(path)
        except Exception as exc:
            problems.append(Problem(rel, f"not valid YAML: {exc}"))
            continue
        if isinstance(entry, dict) and entry.get("id") != path.stem:
            problems.append(Problem(rel, f"file name must match the record id '{entry.get('id')}'"))
        yield path, rel, entry


def load(root: Path | str = REPO_ROOT) -> Database:
    root = Path(root)
    schema = load_schema(root)
    db = Database(root=root, schema=schema)
    checker = _Checker(schema, db.problems)
    for kind, spec in schema["kinds"].items():
        db.records[kind] = {}
        for path, where, entry in _iter_location(root, spec["location"], db.problems):
            if not isinstance(entry, dict):
                db.problems.append(Problem(where, "record must be a mapping"))
                continue
            checker.fields(entry, spec["fields"], where)
            record_id = entry.get("id")
            if not isinstance(record_id, str):
                continue
            if record_id in db.records[kind]:
                db.problems.append(Problem(where, f"duplicate {kind} id '{record_id}'"))
                continue
            db.records[kind][record_id] = entry
            db.origin[(kind, record_id)] = path
    for where, kind, value in checker.refs:
        if value not in db.records.get(kind, {}):
            db.problems.append(Problem(where, f"no {kind} with id '{value}'"))
    _cross_checks(db)
    return db


def _cross_checks(db: Database) -> None:
    pattern = re.compile(db.schema.get("eval_id_pattern", ".*"))
    for rid, record in db.records.get("eval", {}).items():
        where = f"db/evals/{rid}.yml"
        if not pattern.match(rid):
            db.problems.append(Problem(where, "id must be ev-<YYYYMMDD>-<model short name>-<benchmark>-<4 digit number>"))
        if record.get("status") == "superseded" and not record.get("superseded_by"):
            db.problems.append(Problem(where, "a superseded eval needs superseded_by"))
        legacy = record.get("source") == "legacy-handoff"
        if legacy and (record.get("key") is not None or record.get("fingerprint") is not None):
            db.problems.append(Problem(where, "a legacy-handoff eval has no fingerprint: it cannot be paired with a baseline"))
        if not legacy and record.get("key") is None:
            db.problems.append(Problem(where, "a live eval needs its fingerprint key"))


def check(root: Path | str = REPO_ROOT) -> list[Problem]:
    from . import baseline as bl

    database = load(root)
    problems = list(database.problems)
    problems += [Problem(where, message) for where, message in bl.check(database)]
    return problems
