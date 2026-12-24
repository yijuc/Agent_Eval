# The database

`db/schema.yml` defines every record; `eval_cli.py db check` holds the files to it, and `baseline.check` to the rules a schema
cannot say.

* `db/gpus.yml`: architectures (the FP8 encoding is part of the fingerprint) and devices.
* `db/baselines/<id>.yml` + `<id>.items.jsonl.gz`: one benchmark run of a source model, keyed by the fingerprint.
* `db/evals/<eval-id>.yml` + `<eval-id>.items.jsonl.gz`: an evaluation of any checkpoint. Eval id:
  `ev-<YYYYMMDD>-<model short name>-<benchmark>-<4 digit number>`, never changed. Fields: `subject` (a source model, or a
  quantized checkpoint with `manifest_sha256` and `quant_ref`), `score`, `vs_baseline` (paired delta with its standard error,
  the items right only in one run, exact McNemar p), `items`, `conditions`, `status` (trial, confirmed, superseded),
  `requested_by`, `source` (`live` or `legacy-handoff`).
* `db/proposals/`: changes waiting for a person (`record` writes them, `db apply` applies them).

## Fingerprint

`key` = first 16 hex digits of the sha256 of the canonical JSON of: `schema_version`, `model` (repo, revision), `benchmark`
(dataset, pinned revision, file, sha256, split, subset), `eval` (questions, shots, sampling, max_new_tokens, prompt, stop,
judge), `harness` (the sha256 of `gpu/eval_bench.py`), `gpu` (arch, FP8 encoding) and `serving` (image, sglang version; a plan
leaves the sglang version out and matches any). Device, TP, GPU ids, client concurrency, server flags and latency are metadata.
A match is the confirmed baseline, else the newest measured, else the smallest id; a superseded one is never matched; without a
match the plan names the closest baseline and the fields that differ. Nothing reads the network or the clock.

## Legacy evals

The dsv41 FP4PTPC (hand-off 1129) and Kimi K2.5 FP8 KV-cache GSM8K scores of Agent_Quant's result records are imported as
`source: legacy-handoff`, `status: trial`, with `key` and `fingerprint` null and no items: they never pair with a baseline and
are not rerun (`eval_cli.py legacy import --source <db/results>`). Agent_Quant's Qwen3-0.6B int4 score is not imported: it is
measured again here.
