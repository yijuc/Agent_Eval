"""Plan records: the hash of a plan, the marker of a plan comment and the start comment an owner writes.

An evaluation plan is posted once as a comment of github-actions[bot] on the issue; its first line is a marker with the
plan id (`<issue>-<n>`), the plan hash and the hash of the issue body it was made from. An owner starts the plan with a
comment that is exactly `/run-eval plan <issue>-<n>`. Agent_Quant uses the same shape with its own tag and keyword
(`agent-quant:plan`, `/run-quant`), which is how `launch check` verifies a Quant plan on the Quant issue.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

HASH_LEN = 12
BOT = "github-actions[bot]"
EVAL_TAG = "agent-eval:plan"
EVAL_START = "/run-eval"
DATE_KEYS = ("created", "date")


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
    return hashlib.sha256((body or "").replace("\r\n", "\n").encode("utf-8")).hexdigest()[:HASH_LEN]


def _marker_re(tag: str) -> re.Pattern:
    return re.compile(rf"<!-- {re.escape(tag)} id=(\d+)-(\d+) hash=([0-9a-f]{{{HASH_LEN}}}) body=([0-9a-f]{{{HASH_LEN}}})"
                      r"(?: db=(?:[0-9a-f]{40}|unknown) revision=(?:[0-9a-f]{40}|unknown))? -->")


def marker(record: dict, tag: str = EVAL_TAG) -> str:
    return f"<!-- {tag} id={record['id']} hash={record['hash']} body={record['body']} -->"


def records(facts: dict, tag: str = EVAL_TAG) -> list[dict]:
    """The issue's plan records, oldest first: comments by github-actions[bot] that nobody edited, whose first line is a
    marker for this issue. A marker in anyone else's comment, or in an edited one, is no record."""
    out = []
    pattern = _marker_re(tag)
    for c in facts["comments"]:
        first = (c["body"] or "").split("\n", 1)[0].strip()
        match = pattern.fullmatch(first)
        if not match or c["author"] != BOT or not c["bot"] or c["editor"] or int(match.group(1)) != facts.get("number"):
            continue
        out.append({"id": f"{int(match.group(1))}-{int(match.group(2))}", "seq": int(match.group(2)), "hash": match.group(3),
                    "body": match.group(4), "comment": c["id"], "at": c["at"]})
    return out


def next_id(found: list[dict], issue: int) -> str:
    return f"{int(issue)}-{max((r['seq'] for r in found), default=0) + 1}"


def latest(found: list[dict]) -> dict | None:
    return max(found, key=lambda r: r["seq"]) if found else None


def start_comment(plan_id: str, keyword: str = EVAL_START) -> str:
    return f"{keyword} plan {plan_id}"


def parse_start(text: str, keyword: str = EVAL_START) -> tuple[int, int] | None:
    """(issue, sequence) of a comment that is exactly ``<keyword> plan <issue>-<n>``, else None."""
    match = re.fullmatch(rf"{re.escape(keyword)} plan (\d+)-(\d+)", (text or "").replace("\r\n", "\n").strip(), re.I)
    return (int(match.group(1)), int(match.group(2))) if match else None
