#!/usr/bin/env python3
"""Score a served model on a benchmark and keep the result of every item (gpu/run_gsm8k.sh runs it on the host).

GSM8K asks the first --num-questions questions of the test set in file order, each after the first --num-shots solved
examples of that file, with the prompt, stop strings, greedy sampling and last-number answer rule of sglang's
sglang.test.few_shot_gsm8k, through the server's native /generate endpoint. Writes to --out-dir:

  <name>-items.jsonl    one line per question: id, correct, score, truncated (stopped at --max-new-tokens),
                        pred, label, finish, completion_tokens
  <name>-summary.json   accuracy, invalid, truncated, latency, throughput, the dataset pin and the eval settings

and prints the Accuracy / Invalid / Latency / Output throughput lines of few_shot_gsm8k. Standard library only.
MMMU-Pro and HLE are to be added as further benchmarks (HLE with a judge model whose name and prompt hash go into the
summary's eval settings); scripts/evallib/baseline.py lists the benchmarks the database knows.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INVALID = -9999999
# The GSM8K test set at a fixed commit of openai/grade-school-math; scripts/evallib/baseline.py pins the same file.
GSM8K = {
    "dataset": "openai/grade-school-math",
    "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
    "file": "grade_school_math/data/test.jsonl",
    "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "split": "test",
}
GSM8K_URL = "https://raw.githubusercontent.com/{dataset}/{revision}/{file}"
STOP = ["Question", "Assistant:", "<|separator|>"]
PROMPT = "few-shot-completion"


def die(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(2)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gsm8k_data(data: str | None, cache_dir: str | None) -> tuple[Path, dict]:
    """The test file and its pin: the given file as it is, or the pinned file, downloaded once into cache_dir."""
    if data:
        path = Path(data)
        if not path.is_file():
            die(f"--data {data}: no such file")
        sha = sha256_file(path)
        pin = dict(GSM8K)
        if sha != GSM8K["sha256"]:
            pin.update(revision="local file", sha256=sha)
        return path, pin
    cache = Path(cache_dir or ".")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"gsm8k-test-{GSM8K['sha256'][:12]}.jsonl"
    if not path.is_file() or sha256_file(path) != GSM8K["sha256"]:
        url = GSM8K_URL.format(**GSM8K)
        tmp = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                fh.write(resp.read())
        except (urllib.error.URLError, OSError) as exc:
            die(f"cannot download the GSM8K test set from {url}: {exc}")
        if sha256_file(tmp) != GSM8K["sha256"]:
            tmp.unlink()
            die(f"the downloaded GSM8K test set does not have sha256 {GSM8K['sha256']}")
        tmp.replace(path)
    return path, dict(GSM8K)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def one_example(lines: list[dict], i: int, include_answer: bool) -> str:
    text = "Question: " + lines[i]["question"] + "\nAnswer:"
    if include_answer:
        text += " " + lines[i]["answer"]
    return text


def few_shot(lines: list[dict], k: int) -> str:
    return "".join(one_example(lines, i, True) + "\n\n" for i in range(k))


def answer_value(text: str) -> int:
    numbers = re.findall(r"\d+", text.replace(",", ""))
    if not numbers:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except (SyntaxError, ValueError):
        return INVALID


def generate(url: str, prompt: str, max_new_tokens: int, timeout: float, tries: int = 3) -> dict:
    body = json.dumps({"text": prompt, "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens,
                                                           "stop": STOP}}).encode("utf-8")
    last = None
    for attempt in range(tries):
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"request to {url} failed {tries} times: {last}")


def finish_type(meta: dict) -> str:
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        return str(finish.get("type") or "unknown")
    return str(finish or "unknown")


def run_gsm8k(args) -> int:
    path, pin = gsm8k_data(args.data, args.cache_dir)
    lines = read_jsonl(path)
    if args.num_questions > len(lines):
        die(f"--num-questions {args.num_questions} is more than the {len(lines)} questions of the test set")
    shots = few_shot(lines, args.num_shots)
    asked = lines[:args.num_questions]
    labels = [answer_value(line["answer"]) for line in asked]
    if any(label == INVALID for label in labels):
        die("a GSM8K answer has no number")
    url = f"http://{args.host}:{args.port}/generate"
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        replies = list(pool.map(lambda i: generate(url, shots + one_example(lines, i, False), args.max_new_tokens,
                                                   args.timeout), range(len(asked))))
    latency = time.perf_counter() - start
    rows, tokens = [], 0
    for i, reply in enumerate(replies):
        meta = reply.get("meta_info") or {}
        pred = answer_value(str(reply.get("text") or ""))
        finish = finish_type(meta)
        used = int(meta.get("completion_tokens") or 0)
        tokens += used
        correct = pred == labels[i]
        rows.append({"id": f"test-{i:04d}", "correct": correct, "score": 1.0 if correct else 0.0,
                     "truncated": finish == "length", "pred": pred, "label": labels[i], "finish": finish,
                     "completion_tokens": used})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}-items.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    invalid = sum(1 for r in rows if r["pred"] == INVALID)
    summary = {
        "benchmark": "gsm8k", "client": "gpu/eval_bench.py", "n": n, "correct": correct, "accuracy": correct / n,
        "invalid": invalid / n, "truncated": sum(1 for r in rows if r["truncated"]), "latency_s": round(latency, 3),
        "output_throughput": round(tokens / latency, 3) if latency > 0 else None, "completion_tokens": tokens,
        "parallel": args.parallel, "harness_sha256": sha256_file(Path(__file__).resolve()),
        "dataset": {"name": "gsm8k", **pin, "subset": f"first-{n}"},
        "eval": {"questions": n, "shots": args.num_shots, "max_new_tokens": args.max_new_tokens,
                 "sampling": {"temperature": 0.0}, "prompt": PROMPT, "stop": STOP, "judge": None},
    }
    (out / f"{args.name}-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Accuracy: {correct / n:.3f}")
    print(f"Invalid: {invalid / n:.3f}")
    print(f"Latency: {latency:.3f} s")
    print(f"Output throughput: {tokens / latency if latency > 0 else 0:.3f} token/s")
    print(f"Truncated: {summary['truncated']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=["gsm8k"], default="gsm8k")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--num-questions", type=int, default=200)
    parser.add_argument("--num-shots", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--parallel", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("AQ_EVAL_TIMEOUT", "1800")),
                        help="seconds to wait for one answer")
    parser.add_argument("--data", help="the benchmark's file, instead of downloading the pinned one")
    parser.add_argument("--cache-dir", help="where the pinned file is downloaded once")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--name", default="gsm8k", help="prefix of the files written to --out-dir")
    args = parser.parse_args(argv)
    if args.num_questions < 1 or args.num_shots < 0 or args.max_new_tokens < 1:
        die("--num-questions and --max-new-tokens must be positive, --num-shots zero or more")
    return run_gsm8k(args)


if __name__ == "__main__":
    sys.exit(main())
