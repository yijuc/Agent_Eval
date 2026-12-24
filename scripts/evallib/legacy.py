"""Legacy imports: the GSM8K scores of Agent_Quant's result records that no run of ours produced.

The dsv41 FP4PTPC hand-off scores and the Kimi K2.5 FP8 KV-cache study are copied as `legacy-handoff` evals: the score, n and
the conditions the source recorded, nothing else. They have no per-item results and a null fingerprint, so they cannot be
paired with a baseline or stand in for one, and they are never rerun (docs/design-zh.md, decision Q5). Agent_Quant's records
keep referring to them by `accuracy_ref` once Quant has migrated. The import is deterministic: the same source records give the
same files.
"""

from __future__ import annotations

from pathlib import Path

from . import yamlio
from .common import REPO_ROOT, EvalError, today

# result record -> (short name in the eval id, the quantized checkpoint's description)
SOURCES = {
    "dsv41-flash-1017-fp4ptpc-mi308x": "dsv41-flash-1017-fp4ptpc",
    "kimi-k2.5-w4a8-kvfp8-mi325x": "kimi-k2.5-w4a8",
}
RECORDED = "2026-12-24"
# The source model of a record that does not name it (Quant's db/models/kimi-k2.5.yml has this Hub id).
SOURCE_MODELS = {"kimi-k2.5-w4a8-kvfp8-mi325x": "moonshotai/Kimi-K2.5"}


def _checkpoint(result: dict) -> str | None:
    c = result.get("checkpoint") or {}
    hf_id, revision = c.get("hf_id"), c.get("revision")
    if not hf_id:
        return None
    return f"{hf_id}@{revision}" if revision and not str(revision).startswith("not recorded") else hf_id


def _model(result: dict) -> tuple[str, str | None]:
    src = result.get("source_checkpoint") or {}
    if src.get("hf_id"):
        return src["hf_id"], src.get("revision")
    if result["id"] in SOURCE_MODELS:
        return SOURCE_MODELS[result["id"]], None
    raise EvalError(f"{result['id']}: the record names no source model")


def entries(result: dict) -> list[dict]:
    """The legacy eval records of one Quant result record, in the order of its accuracy list."""
    name = SOURCES[result["id"]]
    model, revision = _model(result)
    sources = {s["id"]: s for s in result.get("sources") or []}
    out = []
    per_date: dict[str, int] = {}
    for metric in result.get("accuracy") or []:
        if metric.get("name") != "gsm8k":
            continue
        date = str(metric["measured"])
        per_date[date] = per_date.get(date, 0) + 1
        rid = f"ev-{date.replace('-', '')}-{name}-gsm8k-{per_date[date]:04d}"
        cond = dict(metric.get("conditions") or {})
        runs = [float(x) for x in str(cond.pop("runs", "")).replace(" ", "").split(",") if x]
        score = {"accuracy": float(metric["value"]), "n": int(metric["n"]), "truncated": None, "invalid": None,
                 "repeats": int(metric.get("repeats") or 1)}
        if runs:
            score["runs"] = runs
        notes = [f"Imported from Agent_Quant's result record {result['id']} (legacy-handoff): the score as that record has it, "
                 "never rerun here; it has no per-item results and no fingerprint, so it is not comparable with a baseline."]
        if metric.get("note"):
            notes.append(str(metric["note"]))
        ref = sources.get(metric.get("source"), {"id": metric.get("source")})
        out.append({"id": rid, "benchmark": "gsm8k", "status": "trial", "source": "legacy-handoff",
                    "subject": {"kind": "quantized_checkpoint", "model": model, "model_revision": revision,
                                "checkpoint": _checkpoint(result), "manifest_sha256": None,
                                "quant_ref": {"repo": "yijuc/Agent_Quant", "result": result["id"]}},
                    "key": None, "fingerprint": None, "score": score, "conditions": cond,
                    "requested_by": {"repo": "yijuc/Agent_Quant", "result": result["id"]},
                    "measured": date, "recorded": RECORDED, "notes": " ".join(notes),
                    "sources": [ref]})
    return out


def import_all(source: Path, root: Path = REPO_ROOT) -> list[Path]:
    written = []
    for rid in SOURCES:
        path = Path(source) / f"{rid}.yml"
        if not path.is_file():
            raise EvalError(f"{path} is missing: give --source the db/results directory of Agent_Quant")
        for record in entries(yamlio.load(path)):
            target = Path(root) / "db" / "evals" / f"{record['id']}.yml"
            yamlio.write(target, record, header="Legacy import from Agent_Quant; see docs/database.md (Legacy evals).")
            written.append(target)
    return written
