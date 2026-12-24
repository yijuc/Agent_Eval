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
| `baseline` | `db/baselines/<id>.yml` | One benchmark run of a source model (the model as published) on one architecture, keyed by a fingerprint, with its per-item results in `<id>.items.jsonl.gz` next to it ([Accuracy baselines](#accuracy-baselines)) |

Kinds stored one record per file (`kernel`, `model`, `result`, `baseline`) are the ones proposals
change; the file name must equal the record id.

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

## Accuracy baselines

A quantized checkpoint's accuracy means little without its source model's score under the same
conditions. A `baseline` record is one benchmark run of the source model, so each quantization
runs only the quantized checkpoint and compares with the stored run, item by item.

**Fingerprint.** A baseline is keyed by the fingerprint of its run; `key` is the first 16 hex
digits of the sha256 of the fingerprint as canonical JSON (sorted keys). Two runs are comparable
when their fingerprints are equal:

| Part | Fields |
|---|---|
| `model` | `repo` (HuggingFace id) and `revision` (commit) of the source model |
| `benchmark` | `name`, `dataset`, its pinned `revision`, `file` and `sha256`, `split`, `subset` (`first-200`: the first 200 items in file order) |
| `eval` | `questions`, `shots`, `sampling`, `max_new_tokens`, `prompt` (the prompt or chat template mode), `stop`, and `judge` (the judge model and the sha256 of its prompt for a benchmark a model grades, such as HLE; `null` for GSM8K) |
| `gpu` | `arch` (gfx942 or gfx950) and `fp8`, the FP8 encoding of that architecture (`e4m3fnuz` on gfx942, `e4m3fn` on gfx950, from `db/gpus.yml`) |
| `serving` | `image` and the `sglang` version the run reported |

The device (MI300X, MI308X and MI325X are all gfx942), TP size, GPU ids, client parallelism,
server flags and latency are `metadata`: they do not change which answers greedy decoding gives
on one architecture and image, so a baseline measured on MI308X at TP 1 serves an MI300X job at
TP 8. The GSM8K test file is pinned to a commit of `openai/grade-school-math` and its sha256 in
`scripts/quantlib/baseline.py` (`BENCHMARKS`) and `gpu/eval_bench.py`; a run on any other file
records that file's sha256, and no baseline of the published file matches it.

**Per-item results.** `<id>.items.jsonl.gz` holds one JSON line per item, sorted by id: `id`
(`test-0000` is the first test question), `correct`, `score` (0 to 1) and `truncated` (stopped at
`max_new_tokens`). It is written without a file name or time in the gzip header, so the same
results give the same bytes; the record keeps its `sha256` and `count`, and `summary` keeps `n`,
`correct`, `accuracy` and `truncated`. A result's accuracy metric keeps its own items the same
way (`items`, a file `<result id>.<metric>.items.jsonl.gz` in `db/results/`) and the comparison
with the baseline (`vs_baseline`):

```yaml
accuracy:
  - name: gsm8k
    value: <accuracy of the items>
    n: 200
    items: {file: <result id>.gsm8k.items.jsonl.gz, sha256: <sha256>, count: 200}
    vs_baseline: {baseline: <baseline id>, key: <key>, n: 200, delta: <fraction>, se: <fraction>,
                  source_only: <items>, quantized_only: <items>}
```

`delta` is the mean over items of (quantized score - source score), `se` the standard error of
that mean (the sample standard deviation of the per-item differences over the square root of n),
and `source_only` and `quantized_only` the discordant items, right in one run only. `eval
compare` and `record` also print the 95% interval and the exact McNemar p-value of the
discordant items.

**Which baseline a run uses.** A baseline of the same fingerprint, with `serving.sglang` left out
before the run gives it: confirmed before trial, then the newest measured, then by id; a
superseded baseline is never used. Nothing reads the network or the clock, so the same database
gives the same answer and the plan hash stays reproducible. When none matches, the tools name the
closest baseline (fewest differing fields) and each field that differs, such as
`eval.shots: baseline 5, this run 8`.

**Flow.** `generate` looks the baseline up for the job's GSM8K settings, architecture and eval
image. When one matches, the job's `eval-source` step is skipped (`SOURCE_EVAL=0` in `env.sh`)
and the README names the baseline. When none matches, `eval-source` serves the source model once
at `MODEL_PATH`, with the model record's server flags for its own TP (`SOURCE_TP`, the smallest
that holds its weights) and without the plan's KV cache flag, writing `results/source/`. After the
run:

```bash
python3 scripts/quant_cli.py eval compare run/<job>        # paired delta ± SE, or why no baseline matches
python3 scripts/quant_cli.py record run/<job>              # proposal: the result, and a baseline of results/source
python3 scripts/quant_cli.py db baselines [--model <HF id>] [--benchmark gsm8k] [--arch gfx942]
python3 scripts/quant_cli.py db show baseline <id>
```

`eval compare` reads the run's own `gsm8k-summary.json`, so a changed setting (for example
`NUM_SHOTS` edited in `env.sh`) shows up as a differing field and the command asks for a source
run with the same settings (`SOURCE_EVAL=1 ./run.sh eval-source`). `record` proposes the source
run as a `trial` baseline with its items file, and the result with `items` and `vs_baseline`; a
source run whose fingerprint differs from the checkpoint run's is an open problem, not a
comparison. An accuracy test of a source model ([docs/launching-agent.md](launching-agent.md#accuracy-tests))
proposes its baseline the same way. A person confirms a baseline with an `update` proposal
(`status: confirmed`), and a second baseline of the same fingerprint needs the first one
`superseded` (`superseded_by`).

**What `db check` holds them to.** The key is the fingerprint's; `gpu.arch` is the record's arch
and `gpu.fp8` that arch's encoding; the device in `metadata` is of that arch; the items file is
next to the record with the recorded name, sha256 and count, and `summary` is what it gives; two
baselines that are not superseded have different keys; and every items file in `db/baselines/`
or `db/results/` is named by a record. For a result metric, `value` is the accuracy of its items,
and `vs_baseline` names a baseline of that benchmark with its key and is what the two items files
give.

**Adding a benchmark.** MMMU-Pro and HLE each need an entry in `benchmarks` of
[db/schema.yml](../db/schema.yml) and in `BENCHMARKS` (dataset pin, eval settings, questions),
a runner in `gpu/eval_bench.py` that writes the same items and summary files, and an option of
the request form's "Accuracy test benchmarks" field (`intake/schema.yml`, then
`intake generate`). HLE sets `judge` to the judge model and the sha256 of its prompt, which then
join the fingerprint.

**Questions of the results-database design this settles.** The design draft
(`docs/results-db-design-zh.md` in the Project store) left these open; baselines take these
answers:

- Storage (its question 1): YAML under `db/`, through proposals, like every other kind.
- Stored pointer or query (question 2): which baseline a run uses is computed at query time from
  the fingerprint, as the design does for kernels; no pointer record is kept.
- The relative accuracy limit (question 5): not decided. `vs_baseline` records the paired delta
  and its standard error, the basis such a limit needs; nothing passes or fails on it yet.
- Trial records (question 7): a trial baseline can be compared with, as the only one there is at
  first; a confirmed one of the same fingerprint is used first.
- Configurations (question 8): TP size, device and parallelism are metadata. A baseline measured
  at one TP serves every TP on the same architecture and image.
- Raw logs (question 12): the per-item results are evidence a comparison needs, so they are
  committed next to the record, compressed (under 1 KB for 200 items, about 4 KB for all 1319
  GSM8K test questions); server logs stay in the job directory.
- Older versions (question 13): the image and sglang version are in the fingerprint, so a baseline
  stays valid for its own image; a job on a newer image finds no match and runs the source once.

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

An added record may bring files of its own, such as the per-item results of a baseline. Its
change lists them under `files` (names that start with the record id and a dot), the proposal
keeps them in `db/proposals/<proposal id>.files/`, and `apply` copies them next to the record.
A proposal whose listed files are missing does not apply.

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
