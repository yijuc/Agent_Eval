# The quantization database

`db/` is a set of YAML files. [`db/schema.yml`](../db/schema.yml) defines every record kind and
field; `python3 scripts/quant_cli.py db check` validates all files against it, checks every
reference between records, and runs in CI.

## Record kinds

| Kind | Location | One record is |
|---|---|---|
| `arch` | `db/gpus.yml` (`archs`) | A GPU architecture: FP8 flavor (FNUZ on gfx942, OCP on gfx950), whether MX scaled MFMA exists, native matrix dtypes |
| `device` | `db/gpus.yml` (`devices`) | A GPU: CU count (the `cu_num` aiter tuned tables use), HBM size and bandwidth, dense peak TFLOPS per dtype, how sure we are of those numbers, and optionally `interconnect`: GPU-to-GPU copy, all-to-all and all-reduce metrics measured on one machine, whose conditions name the machine and the GPU count |
| `workload` | `db/workloads.yml` | A named benchmark workload, so results can say `workload: 2c-request` |
| `scheme` | `db/schemes.yml` | A quantization scheme: weight and activation dtype and granularity, bits per weight including scales, the Quark scheme that writes it, what loads it in sglang |
| `kernel` | `db/kernels/<id>.yml` | The kernel path for one (arch, op, scheme): library, entry points, `upstream`, `fork`, `open_pr` or `unsupported`, when it is selected, tuned tables |
| `model` | `db/models/<id>.yml` | A model architecture: layer groups with patterns and parameter counts, source format, special ops, and the server flags known to work per device and TP size (`serving`) |
| `result` | `db/results/<id>.yml` | A quantized checkpoint on one architecture: scheme per layer group, kernels used, software, accuracy and performance metrics |

Kinds stored one record per file (`kernel`, `model`, `result`) are the ones proposals change;
the file name must equal the record id.

## Provenance

Every record has `sources`, each with a `kind` (`vendor`, `hf`, `github`, `report`,
`measurement`, `file`, `url`, `derived`), a reference and a date. Every metric names one of
those sources and carries:

- `measured`: the date of the measurement;
- `conditions`: what the number depends on (TP, concurrency, workload, KV dtype, ...);
- `n` and `repeats` where they apply.

A number without conditions or without a source does not pass `db check`. Derived numbers
(for example MI308X peak TFLOPS, which AMD does not publish) say how they were derived and the
device record carries `confidence: low`.

No recommendation or estimate reads a device's `interconnect` metrics yet; they are stored for
a communication model to calibrate against.

## What "best" means

`db best --model <id> --arch <arch>` ranks the results for that model and architecture:

1. `confirmed` before `trial`; `superseded` results are hidden;
2. within a status, the result marked `preferred: true` first (at most one per model and arch);
3. then the most recently measured.

Accuracy and performance are not folded into one score: the ranking shows every metric with its
conditions, because a TPOT at concurrency 8 and a GSM8K score are not comparable. A person
marks `preferred` when a result becomes the recommendation.

`db kernels --arch <arch> [--op <op>] [--scheme <scheme>]` lists kernel paths; the recommendation
rules use the best status per (arch, op, scheme): upstream, then fork, then open PR, then
unsupported.

## Server flags

A model's `serving` entries hold sglang flags for one device list and TP size, a confidence, and
the source they came from. `generate` writes them into the job's `env.sh`, one set per TP size,
then the plan's KV cache flag, then `--sglang-args`; a later flag replaces the same flag before
it. Entries leave out what the job passes itself (`--model-path`, `--tp`, `--port`, `--host`,
`--trust-remote-code`) and `--kv-cache-dtype`, which follows the plan; `kv_cache_dtype` records
what the server picks when no flag is given. `db check` refuses those flags and a second entry
for the same device and TP size. A job whose model has no entry for its device and TP size gets
a warning and only the plan's flags.

## Changing the database

Edit records by hand in a pull request, or let a tool write a proposal:

```bash
python3 scripts/quant_cli.py db ingest-trial --dir <directory>     # writes db/proposals/<id>.yml
python3 scripts/quant_cli.py db apply --proposal <id>.yml          # dry run: shows the changes
python3 scripts/quant_cli.py db apply --proposal <id>.yml --confirm --by "<name>"
python3 scripts/quant_cli.py db reject --proposal <id>.yml --by "<name>" --note "<why>"
```

A proposal lists changes (`add` a record, `update` fields of a record, `supersede` a result by
another). `apply` replays them on a scratch copy of `db/` and refuses when the result fails
`db check` or when the proposal still lists open problems; only then, and only with
`--confirm` and `--by`, does it write the files and mark the proposal applied.

## Trial results

A trial directory holds one or more YAML or JSON files in the shape below, plus any raw logs.
`db ingest-trial` turns each entry into a `trial` result inside a proposal. Fields it cannot map
become open problems in the proposal rather than guesses.

```yaml
model: deepseek-ai/DeepSeek-V4.1-Flash-1017   # HF id or database model id
device: mi308x                                 # a device id from db/gpus.yml
machine: hjbog1
tool: {name: amd-quark, version: "0.13", command: "quark-cli torch-llm-ptq ..."}
checkpoint: {path: /models/out, hf_id: org/name, revision: abc123}
schemes:                                       # scheme id per layer group
  attn_proj: fp8_ptpc
  routed_expert: mxfp4_w4a8
# or: quant_scheme: ptpc_fp8                   # one Quark scheme for every quantized layer
measured: "2026-12-09"                         # default for the metrics below
conditions: {tp: 8, image: "<image>"}          # default for the metrics below
accuracy:
  - {name: gsm8k, value: 0.912, n: 1319}
performance:
  - {name: tpot_ms, value: 8.4, conditions: {tp: 8, concurrency: 4, workload: 2c-request}}
```

Shortcuts: a top-level `gsm8k: 91.2` (percent is converted), `tpot_ms`, `ttft_ms` or
`throughput`; a file may also hold `results: [ ... ]` with several entries.

Checkpoint comparison reports in the same directory (the JSON that `compare_vs_reference.py --out`
writes: `ref`, `cand`, `summary`, `tensors`) are summarized in each result's notes, for example
"main layers 23/23 weights and 23/23 scales bit-exact". A comparison alone is evidence for a
result, not a result, so a directory with only comparison reports is refused.
