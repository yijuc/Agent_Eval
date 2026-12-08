"""Shared paths, errors and small helpers."""

from __future__ import annotations

import datetime as _dt
import fnmatch
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class QuantError(Exception):
    """An error the CLI reports as one line instead of a traceback."""


def today() -> str:
    return _dt.date.today().isoformat()


def is_date(value) -> bool:
    if isinstance(value, _dt.date):
        return True
    if not isinstance(value, str) or not DATE_RE.match(value):
        return False
    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def human_bytes(n: float | int | None) -> str:
    """Decimal units, the convention Hugging Face and GPU memory specs use."""
    if n is None:
        return "unknown"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def human_count(n: float | int | None) -> str:
    if n is None:
        return "unknown"
    value = float(n)
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{value:.0f}"


def glob_match(name: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")
    return re.sub(r"-{2,}", "-", value)
