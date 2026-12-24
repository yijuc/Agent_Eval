"""Accuracy baselines of source models, the fingerprint that keys them, their per-item files and the paired comparison.

A baseline (db/baselines/<id>.yml) is one benchmark run of a source model, the model as its publisher released it, with
its per-item results in a compressed file next to the record (<id>.items.jsonl.gz). A checkpoint made from that source is
compared with the baseline whose fingerprint is the one its own run has with the source model in its place: the same model
revision, benchmark data, eval settings, the harness (gpu/eval_bench.py's sha256), GPU architecture (and so FP8 encoding),
serving image and sglang version, under the same schema_version. The device, TP size and client parallelism are metadata. Nothing here reads the network or the clock, and ties go to the id,
so the same database always gives the same answer. See docs/database.md.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

from . import db as dbm
from .common import REPO_ROOT, EvalError, slug

KEY_LEN = 16
# Bumped when the fingerprint's own structure changes, so an old key never matches a new fingerprint.
SCHEMA_VERSION = 2
HARNESS_FILE = REPO_ROOT / "gpu" / "eval_bench.py"
ITEMS_SUFFIX = ".items.jsonl.gz"
ITEM_KEYS = ("id", "correct", "score", "truncated")
# Filled in from the run: a fingerprint built before the run leaves these out, and they then match any value.
RUN_FIELDS = (("serving", "sglang"),)
# The benchmarks a run can measure. gpu/eval_bench.py holds the same dataset pin and prompt format (a test checks it).
# MMMU-Pro and HLE get an entry here, a runner there and an option of the request's Benchmarks field; HLE's entry sets
# judge, whose model and prompt hash then join the fingerprint's eval part.
BENCHMARKS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "metric": "gsm8k",
        "dataset": {"name": "gsm8k", "dataset": "openai/grade-school-math", "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
                    "file": "grade_school_math/data/test.jsonl",
                    "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14", "split": "test"},
        "eval": {"shots": 5, "max_new_tokens": 512, "sampling": {"temperature": 0.0}, "prompt": "few-shot-completion",
                 "stop": ["Question", "Assistant:", "<|separator|>"], "judge": None},
        "questions": 200,
        "title": "GSM8K",
    },
}


def harness_sha() -> str:
    """The sha256 of gpu/eval_bench.py: a change to its prompts or scoring makes older baselines not comparable."""
    return hashlib.sha256(HARNESS_FILE.read_bytes()).hexdigest()


def benchmark(name: str) -> dict:
    if name not in BENCHMARKS:
        raise EvalError(f"unknown benchmark '{name}' (known: {', '.join(BENCHMARKS)})")
    return BENCHMARKS[name]


def subset(questions: int) -> str:
    return f"first-{int(questions)}"


def fingerprint(bench: str, model: str, revision: str | None, arch: str, fp8: str, image: str, sglang: str | None = None,
                questions: int | None = None, settings: dict | None = None, harness: str | None = None) -> dict:
    """The fingerprint of a run of ``bench`` on ``model`` at ``revision``. ``settings`` overrides the benchmark's eval
    settings (the run's own, read from its summary); ``sglang`` None leaves the version out, for a run not made yet."""
    spec = benchmark(bench)
    count = int(questions if questions is not None else spec["questions"])
    evaluation = {"questions": count, **{k: v for k, v in spec["eval"].items()}, **(settings or {})}
    data = {**spec["dataset"], "subset": subset(count)}
    out = {"schema_version": SCHEMA_VERSION, "model": {"repo": model, "revision": revision or "unknown"}, "benchmark": data,
           "eval": evaluation, "harness": {"eval_bench_sha256": harness or harness_sha()},
           "gpu": {"arch": arch, "fp8": fp8}, "serving": {"image": image}}
    if sglang is not None:
        out["serving"]["sglang"] = sglang
    return out


def arch_fp8(database: dbm.Database, arch: str) -> str:
    return str((database.get("arch", arch) or {}).get("fp8_format") or "unknown")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def key(fp: dict) -> str:
    """The first KEY_LEN hex digits of the sha256 of the fingerprint as canonical JSON."""
    return hashlib.sha256(canonical(fp).encode("utf-8")).hexdigest()[:KEY_LEN]


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict) and value:
        out: dict[str, Any] = {}
        for k in sorted(value):
            out.update(_flat(value[k], f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


def differences(wanted: dict, have: dict) -> list[dict]:
    """The fields where ``have`` differs from ``wanted``, as ``{field, wanted, have}``, in field order. A field that
    ``wanted`` leaves out (RUN_FIELDS of a run not made yet) matches any value."""
    want, got = _flat(wanted), _flat(have)
    out = []
    for name in sorted(set(want) | set(got)):
        if name not in want and any(name == ".".join(f) for f in RUN_FIELDS):
            continue
        if want.get(name, "(absent)") != got.get(name, "(absent)"):
            out.append({"field": name, "wanted": want.get(name, "(absent)"), "have": got.get(name, "(absent)")})
    return out


def candidates(database: dbm.Database, bench: str) -> list[dict]:
    """The baselines of a benchmark that can be compared with: confirmed before trial, newer first, then by id."""
    found = [b for b in database.all("baseline") if b.get("benchmark") == bench and b.get("status") != "superseded"]
    found.sort(key=lambda r: str(r.get("id", "")))
    found.sort(key=lambda r: str(r.get("measured") or ""), reverse=True)
    found.sort(key=lambda r: dbm.STATUS_RANK.get(r.get("status"), 9))
    return found


def find(database: dbm.Database, wanted: dict) -> dict | None:
    """The baseline whose fingerprint matches ``wanted``, or None."""
    name = (wanted.get("benchmark") or {}).get("name")
    for record in candidates(database, name):
        if not differences(wanted, record.get("fingerprint") or {}):
            return record
    return None


def closest(database: dbm.Database, wanted: dict) -> dict:
    """Why no baseline matches: the baseline with the fewest differing fields (ties by ``candidates`` order) and those
    fields, or None and the number of baselines of the benchmark."""
    name = (wanted.get("benchmark") or {}).get("name")
    found = candidates(database, name)
    if not found:
        return {"baseline": None, "differs": [], "count": 0}
    best = min(found, key=lambda r: len(differences(wanted, r.get("fingerprint") or {})))
    return {"baseline": best["id"], "differs": differences(wanted, best.get("fingerprint") or {}), "count": len(found)}


def shown(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def explain(found: dict, wanted_label: str = "this run") -> list[str]:
    """Lines that say why no baseline matched, from ``closest``."""
    if not found["baseline"]:
        return ["no baseline of this benchmark is in the database"]
    lines = [f"closest baseline {found['baseline']} differs in {len(found['differs'])} field(s):"]
    lines += [f"  {d['field']}: baseline {shown(d['have'])}, {wanted_label} {shown(d['wanted'])}" for d in found["differs"]]
    return lines


def decide(database: dbm.Database, bench: str, model: str, revision: str | None, arch: str, image: str,
           questions: int | None = None, settings: dict | None = None) -> dict:
    """Before a run: the baseline of the source model that the run's results will be compared with, or why there is
    none (the closest baseline and the fields where it differs). The sglang version is left out until the run gives it."""
    fp = fingerprint(bench, model, revision, arch, arch_fp8(database, arch), image, questions=questions, settings=settings)
    found = find(database, fp)
    near = closest(database, fp) if found is None else {"baseline": None, "differs": [], "count": 0}
    return {"benchmark": bench, "fingerprint": fp, "baseline": found["id"] if found else None,
            "key": found["key"] if found else None, "closest": near["baseline"], "differs": near["differs"]}


def decision_lines(decision: dict, wanted_label: str = "this job") -> list[str]:
    title = benchmark(decision["benchmark"])["title"]
    model = decision["fingerprint"]["model"]["repo"]
    if decision["baseline"]:
        return [f"{title} baseline of {model}: {decision['baseline']} (key {decision['key']}) matches, so the source model "
                "is not run again; the results are compared with it"]
    return ([f"{title} baseline of {model}: none matches, so the source model is run once (eval-source) and record "
             "proposes its baseline"]
            + [f"  {line}" for line in explain({"baseline": decision["closest"], "differs": decision["differs"]},
                                               wanted_label)])


def run_fingerprint(database: dbm.Database, summary_data: dict, model: str, revision: str | None, arch: str, image: str,
                    sglang: str) -> dict:
    """The fingerprint of a finished run, from the summary gpu/eval_bench.py wrote and the run's conditions, with
    ``model`` at ``revision`` as the model: the source model's, to find the baseline a checkpoint made from it is
    compared with."""
    bench = summary_data.get("benchmark")
    spec = benchmark(bench)
    data, settings = summary_data.get("dataset") or {}, summary_data.get("eval") or {}
    return {"schema_version": SCHEMA_VERSION, "model": {"repo": model, "revision": revision or "unknown"},
            "harness": {"eval_bench_sha256": summary_data.get("harness_sha256") or harness_sha()},
            "benchmark": {name: data.get(name) for name in ("name", *spec["dataset"], "subset")},
            "eval": {name: settings.get(name) for name in ("questions", *spec["eval"])},
            "gpu": {"arch": arch, "fp8": arch_fp8(database, arch)}, "serving": {"image": image, "sglang": sglang}}


def load_run(results_dir: Path, bench: str) -> dict | None:
    """A finished run in ``results_dir``: its summary, per-item rows and conditions, or None when it has no items file."""
    results_dir = Path(results_dir)
    items, summary_path = results_dir / f"{bench}-items.jsonl", results_dir / f"{bench}-summary.json"
    if not items.is_file():
        return None
    if not summary_path.is_file():
        raise EvalError(f"{summary_path} is missing next to {items.name}")
    conditions_path = results_dir / "conditions.json"
    conditions = json.loads(conditions_path.read_text(encoding="utf-8")) if conditions_path.is_file() else {}
    return {"dir": results_dir, "summary": json.loads(summary_path.read_text(encoding="utf-8")),
            "rows": read_items(items), "conditions": conditions, "items_path": items}


def new_record(fp: dict, run: dict, measured: str, recorded: str, source: dict, metadata: dict,
               notes: str = "") -> tuple[dict, bytes]:
    """A baseline record of a finished run of the source model (status trial: a person confirms it), and its items file."""
    rows = normalize(run["rows"])
    data = pack(rows)
    rid = record_id(fp)
    spec = benchmark(fp["benchmark"]["name"])
    record = {"id": rid, "title": f"{spec['title']} baseline of {fp['model']['repo']} on {fp['gpu']['arch']}",
              "benchmark": fp["benchmark"]["name"], "arch": fp["gpu"]["arch"], "status": "trial", "fingerprint": fp,
              "key": key(fp), "summary": summary(rows), "items": items_entry(items_file(rid), data, rows),
              "metadata": {k: v for k, v in metadata.items() if v not in (None, "")}, "measured": measured,
              **({"notes": notes} if notes else {}), "sources": [source], "recorded": recorded}
    return record, data


def baseline_rows(database: dbm.Database, record: dict) -> list[dict]:
    path = database.root / database.location("baseline")["dir"] / record["items"]["file"]
    data = path.read_bytes()
    if sha256(data) != record["items"]["sha256"]:
        raise EvalError(f"{path.name} does not have the sha256 baseline {record['id']} records")
    return unpack(data)


def record_id(fp: dict) -> str:
    model = str(fp["model"]["repo"]).split("/")[-1]
    return slug(f"{model}-{fp['benchmark']['name']}-{fp['gpu']['arch']}-{key(fp)[:8]}")


def items_file(record_id_: str) -> str:
    return f"{record_id_}{ITEMS_SUFFIX}"


def normalize(rows: list[dict]) -> list[dict]:
    """The rows as the database keeps them: id, correct, score, truncated, sorted by id. Raises on a bad row."""
    out, seen = [], set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise EvalError(f"item {i}: needs a string id")
        if row["id"] in seen:
            raise EvalError(f"item {row['id']}: appears more than once")
        seen.add(row["id"])
        correct, truncated = row.get("correct"), row.get("truncated", False)
        score = row.get("score", 1.0 if correct else 0.0)
        if not isinstance(correct, bool) or not isinstance(truncated, bool):
            raise EvalError(f"item {row['id']}: correct and truncated must be true or false")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
            raise EvalError(f"item {row['id']}: score must be a number from 0 to 1")
        out.append({"id": row["id"], "correct": correct, "score": float(score), "truncated": truncated})
    return sorted(out, key=lambda r: r["id"])


def pack(rows: list[dict]) -> bytes:
    """The rows as gzip-compressed JSON Lines with no file name or time in the header, so the same rows give the same
    bytes and the same sha256."""
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in normalize(rows))
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buf, mtime=0) as fh:
        fh.write(text.encode("utf-8"))
    return buf.getvalue()


def unpack(data: bytes) -> list[dict]:
    rows = [json.loads(line) for line in gzip.decompress(data).decode("utf-8").splitlines() if line.strip()]
    return normalize(rows)


def read_items(path: Path) -> list[dict]:
    """Per-item results from a database file (.jsonl.gz) or a run's items.jsonl."""
    data = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        return unpack(data)
    return normalize([json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()])


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 6) if n else 0.0,
            "truncated": sum(1 for r in rows if r["truncated"])}


def items_entry(name: str, data: bytes, rows: list[dict]) -> dict:
    return {"file": name, "sha256": sha256(data), "count": len(rows)}


def item_problems(directory: Path, entry: Any, where: str) -> tuple[list[str], list[dict] | None]:
    """What is wrong with an ``items`` entry and the file it names, and the rows when the file reads."""
    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
        return [], None
    path = Path(directory) / entry["file"]
    if "/" in entry["file"] or not entry["file"].endswith(ITEMS_SUFFIX):
        return [f"{where}: file must be a name ending in {ITEMS_SUFFIX} in {directory.name}/"], None
    if not path.is_file():
        return [f"{where}: {entry['file']} is not next to the record"], None
    data = path.read_bytes()
    problems = []
    if sha256(data) != entry.get("sha256"):
        problems.append(f"{where}: sha256 of {entry['file']} is {sha256(data)}, not {entry.get('sha256')}")
    try:
        rows = unpack(data)
    except (OSError, ValueError, EvalError) as exc:
        return problems + [f"{where}: {entry['file']} does not read: {exc}"], None
    if len(rows) != entry.get("count"):
        problems.append(f"{where}: {entry['file']} has {len(rows)} items, not {entry.get('count')}")
    return problems, rows


def paired(source: list[dict], test: list[dict]) -> dict:
    """The paired comparison of two runs over the same items: delta = mean(test score - source score) with the standard
    error of that mean (sample standard deviation of the per-item differences over sqrt(n)), the counts of items right in
    both, neither, the source only and the test only, and the exact two-sided McNemar p-value of the discordant items."""
    base = {r["id"]: r for r in source}
    other = {r["id"]: r for r in test}
    if set(base) != set(other):
        only_base, only_test = len(set(base) - set(other)), len(set(other) - set(base))
        raise EvalError(f"the two runs have different items ({only_base} only in the source run, {only_test} only in "
                         "the other); a paired comparison needs the same items")
    ids = sorted(base)
    n = len(ids)
    if n == 0:
        raise EvalError("no items to compare")
    diffs = [other[i]["score"] - base[i]["score"] for i in ids]
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    source_only = sum(1 for i in ids if base[i]["correct"] and not other[i]["correct"])
    test_only = sum(1 for i in ids if other[i]["correct"] and not base[i]["correct"])
    both = sum(1 for i in ids if base[i]["correct"] and other[i]["correct"])
    discordant = source_only + test_only
    low = min(source_only, test_only)
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(low + 1)) / 2 ** discordant) if discordant else 1.0
    return {"n": n, "source": sum(base[i]["score"] for i in ids) / n, "test": sum(other[i]["score"] for i in ids) / n,
            "delta": mean, "se": se, "both": both, "neither": n - both - discordant, "source_only": source_only,
            "test_only": test_only, "mcnemar_p": p,
            "source_truncated": sum(1 for i in ids if base[i]["truncated"]),
            "test_truncated": sum(1 for i in ids if other[i]["truncated"])}


def paired_lines(stats: dict, title: str, test_label: str = "quantized") -> list[str]:
    pts = 100.0
    low, high = stats["delta"] - 1.96 * stats["se"], stats["delta"] + 1.96 * stats["se"]
    return [
        f"{title}, paired over {stats['n']} items: {test_label} {stats['test']:.4f} vs source {stats['source']:.4f}",
        f"  delta {stats['delta'] * pts:+.2f} ± {stats['se'] * pts:.2f} points (± is the standard error of the paired "
        f"difference; 95% interval {low * pts:+.2f} to {high * pts:+.2f})",
        f"  discordant items: {stats['source_only']} right only in the source run, {stats['test_only']} right only in the "
        f"{test_label} run (exact McNemar p = {stats['mcnemar_p']:.3f}); {stats['both']} right in both, {stats['neither']} in neither",
        f"  truncated at max_new_tokens: source {stats['source_truncated']}, {test_label} {stats['test_truncated']}",
    ]


def vs_baseline(record: dict, stats: dict) -> dict:
    """The ``vs_baseline`` entry of an eval: the paired delta with its standard error, the discordant items and the
    exact McNemar p-value."""
    return {"baseline": record["id"], "key": record["key"], "n": stats["n"], "delta": round(stats["delta"], 6),
            "se": round(stats["se"], 6), "source_only": stats["source_only"], "test_only": stats["test_only"],
            "mcnemar_p": round(stats["mcnemar_p"], 6)}


def check(database: dbm.Database) -> list[tuple[str, str]]:
    """(where, message) for every baseline and every eval whose items or comparison do not hold."""
    out: list[tuple[str, str]] = []
    bdir = database.root / database.location("baseline")["dir"]
    edir = database.root / database.location("eval")["dir"]
    rows_of: dict[str, list[dict] | None] = {}
    seen_keys: dict[str, str] = {}
    referenced: dict[Path, set[str]] = {bdir: set(), edir: set()}
    for rid, record in database.records.get("baseline", {}).items():
        where = f"baseline {rid}"
        fp = record.get("fingerprint") or {}
        if not isinstance(fp, dict):
            continue
        if record.get("key") != key(fp):
            out.append((where, f"key {record.get('key')} is not the fingerprint's ({key(fp)})"))
        if fp.get("schema_version") != SCHEMA_VERSION:
            out.append((where, f"fingerprint schema_version is {fp.get('schema_version')}, not {SCHEMA_VERSION}"))
        gpu = fp.get("gpu") or {}
        if gpu.get("arch") != record.get("arch"):
            out.append((where, f"fingerprint gpu.arch {gpu.get('arch')} is not the record's arch {record.get('arch')}"))
        elif gpu.get("fp8") != arch_fp8(database, record.get("arch")):
            out.append((where, f"fingerprint gpu.fp8 {gpu.get('fp8')} is not {record.get('arch')}'s fp8_format "
                               f"{arch_fp8(database, record.get('arch'))}"))
        bench = (fp.get("benchmark") or {}).get("name")
        if bench != record.get("benchmark"):
            out.append((where, f"fingerprint benchmark.name {bench} is not the record's benchmark {record.get('benchmark')}"))
        items = record.get("items") or {}
        if isinstance(items, dict) and isinstance(items.get("file"), str):
            referenced[bdir].add(items["file"])
            if items["file"] != items_file(rid):
                out.append((f"{where}.items", f"file must be {items_file(rid)}"))
        problems, rows = item_problems(bdir, items, f"{where}.items")
        out += [(where, p) for p in problems]
        rows_of[rid] = rows
        if rows is not None:
            out += _summary_problems(where, record.get("summary") or {}, rows)
        if record.get("status") == "superseded":
            if record.get("superseded_by") not in database.records.get("baseline", {}):
                out.append((where, "a superseded baseline needs superseded_by naming an existing baseline"))
        elif record.get("key") in seen_keys:
            out.append((where, f"has the fingerprint of baseline {seen_keys[record['key']]}; supersede one of them"))
        else:
            seen_keys[record.get("key")] = rid
    for rid, record in database.records.get("eval", {}).items():
        where = f"eval {rid}"
        rows = None
        if isinstance(record.get("items"), dict):
            referenced[edir].add(str(record["items"].get("file")))
            if record["items"].get("file") != items_file(rid):
                out.append((f"{where}.items", f"file must be {items_file(rid)}"))
            problems, rows = item_problems(edir, record["items"], f"{where}.items")
            out += [(where, p) for p in problems]
            if rows is not None:
                out += _summary_problems(where, record.get("score") or {}, rows)
        elif record.get("source") == "live":
            out.append((where, "a live eval needs its items, the per-item results"))
        entry = record.get("vs_baseline")
        if not isinstance(entry, dict):
            continue
        base = database.get("baseline", str(entry.get("baseline")))
        if base is None:
            out.append((where, f"vs_baseline: no baseline {entry.get('baseline')}"))
            continue
        if base.get("benchmark") != record.get("benchmark"):
            out.append((where, f"vs_baseline: baseline {base['id']} is {base.get('benchmark')}, not {record.get('benchmark')}"))
        if entry.get("key") != base.get("key"):
            out.append((where, f"vs_baseline: key {entry.get('key')} is not baseline {base['id']}'s ({base.get('key')})"))
        if rows is None:
            out.append((where, "vs_baseline needs the eval's items, the per-item results it was computed from"))
        elif rows_of.get(base["id"]) is not None:
            try:
                stats = paired(rows_of[base["id"]], rows)
            except EvalError as exc:
                out.append((where, f"vs_baseline: {exc}"))
                continue
            want = vs_baseline(base, stats)
            for name in ("n", "source_only", "test_only"):
                if entry.get(name) != want[name]:
                    out.append((where, f"vs_baseline: {name} is {entry.get(name)}, the items give {want[name]}"))
            for name in ("delta", "se", "mcnemar_p"):
                if abs(float(entry.get(name) or 0) - want[name]) > 1e-6:
                    out.append((where, f"vs_baseline: {name} is {entry.get(name)}, the items give {want[name]}"))
    for directory, names in referenced.items():
        if directory.is_dir():
            for path in sorted(directory.glob(f"*{ITEMS_SUFFIX}")):
                if path.name not in names:
                    out.append((str(path.relative_to(database.root)), "no record names this items file"))
    return out


def _summary_problems(where: str, got_summary: dict, rows: list[dict]) -> list[tuple[str, str]]:
    got = summary(rows)
    out = []
    for name in ("n", "correct", "truncated"):
        if name in got_summary and got_summary.get(name) != got[name]:
            out.append((f"{where}.summary", f"{name} is {got_summary.get(name)}, the items give {got[name]}"))
    if abs(float(got_summary.get("accuracy") or 0) - got["accuracy"]) > 1e-6:
        out.append((f"{where}.summary", f"accuracy is {got_summary.get('accuracy')}, the items give {got['accuracy']}"))
    return out
