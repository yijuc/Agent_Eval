# Starting a run from an issue

A Cursor Automation starts a run when an owner comments the start keyword on an issue
([Setting up the Automation](#setting-up-the-automation)). To quantize, its runs need a self-hosted
machine whose worker serves this repository. While no worker does, every run fails before it starts
and nothing answers on the issue; you can still hand a request to an agent as the
[user guide](user-guide.md#3-hand-the-request-to-an-agent) says. This page describes the launch
check that every run started from an issue goes through, the whitelist it applies, the test machines
with the jump host that reaches them, and the Automation.

## How a run starts

1. Someone files a request with the form. The `intake-check` workflow posts the plan as a comment
   of its own, with a plan id such as `7-1` (issue 7, first version), and under it the check
   comment of that plan, "Request check (plan 7-1)": whether the request passes the check and
   whether it fits the launch whitelist, and the plan report; see
   [Plan comments and plan ids](#plan-comments-and-plan-ids).
2. An owner reads the plan and comments on the issue, with nothing else in the comment than the
   start keyword and the plan id:

   ```text
   /run-quant plan 7-1
   ```

   A request outside the launch whitelist only in its soft items starts with `/run-quant-force plan 7-1`
   instead ([The force start](#the-force-start)).

3. The Automation starts an agent with the instructions in
   [agent/automation-instructions.md](../agent/automation-instructions.md), on Cursor's cloud or on
   a self-hosted machine, as its settings say. Its first real step is `launch check`, which reads the
   issue's record with `gh`, rebuilds the named plan, decides, and answers on the issue. The run
   quantizes only on a machine that can run the job
   ([What a run that starts does](#what-a-run-that-starts-does)).

The comment only asks for a start. The launch check decides from the record GitHub keeps: who wrote
each comment, who edited it, and when the issue body was last edited. It never quotes the issue
in what it posts. Nobody edits the issue body to start a run: the start comment names the plan.

## Plan comments and plan ids

Each time the `intake-check` workflow makes a plan that differs from the issue's newest plan comment,
it posts a new plan comment and never edits it afterwards. Its first line is a hidden marker:

```text
<!-- agent-quant:plan id=7-2 hash=<12 hex> body=<12 hex> db=<40 hex> revision=<40 hex> -->
```

- `id` is `<issue>-<n>`. `n` is one more than the highest `n` among the issue's plan comments, so the
  ids are rebuilt from the comments and nothing else keeps state. Only deleting the newest plan
  comment lets its id be given again; a start comment counts only for a plan comment older than
  itself, so an earlier start comment never names the new one.
- `hash` is the first 12 hex digits of the sha256 of the plan as canonical JSON, without its dates
  (`created` and the `date` of each edit).
- `body`, `db` and `revision` are the inputs that made the plan: the sha256 of the issue body (first
  12 digits), the commit of `main` whose `db/` the workflow read, and the model's revision on the
  HuggingFace Hub.

The comment also shows these as a table and the plan YAML folded under it. When the comment would
be longer than the limit of `launch.MAX_COMMENT`, the YAML is left out and the comment links the
workflow run, which keeps it as an artifact for 90 days. Nothing reads the YAML back: the launch
check rebuilds the plan.

A plan comment counts only when `github-actions[bot]` wrote it, nobody edited it, and its marker is
the first line and names this issue. The plan for the report and the plan comment is built the same
way the launch check builds it: `recommend` for the request's device, objective (the one its Deployment goal plans with, or
the Objective of a request filed before that field) and TP (the request's TP, else the number of GPUs it lists), then the
plan edits. The plan chooses the pipeline: the form has no Pipeline field, and the Pipeline section of a request filed
while it had one is accepted, empty or with one of the field's choices, and ignored. A plan whose layout is exactly that
of a confirmed database result with a published checkpoint, which `recommend` would download (pipeline `existing`), keeps
that download when the request ticks Download under Allowed operations. Without Download it takes the pipeline that makes
that checkpoint instead, `ptpc_convert` for `dsv41-flash-1017-fp4ptpc-mi308x`, and the download stays in the plan YAML as
the alternative. The goal itself is not part of the plan, so it does not change the hash. The model is
analyzed from the files of its Hub repository only, never with a local transformers install, so the
workflow and the run get the same plan, wherever the run is.

The workflow's concurrency group (`intake-check-<issue>`) runs one job per issue at a time, and the
job posts the plan comment before it posts or edits the check comment of that plan. A job cancelled
after it posted the plan comment leaves a plan comment that the next job finds with the same hash, so
it posts no second one, and it posts the missing check comment.

Each plan id has its own check comment, whose first line is `<!-- agent-quant:intake-check plan=7-1 -->`
and whose title is "Request check (plan 7-1): passed" or "... N problem(s)". The workflow edits the
comment of `github-actions[bot]` with the same first line, or posts a new one: a new plan gets a new
check comment, and a job that makes no new plan (an edit that leaves the plan as it is, a body with
problems, a model the Hub cannot give) edits the check comment of the newest plan. The comments of
older plans stay as they were. Before the issue's first plan, for example when the first body has
problems, the check keeps one comment without a plan id (`<!-- agent-quant:intake-check -->`).

## Changing the plan before a run

The check comment ends with a plan report: each layer type of the model, its source size and format, the planned
scheme and size, and the share of the target GPUs' memory it takes, with whether the plan fits
([Reading the plan report](#reading-the-plan-report)). Under it, "Change a layer type" has one row per weight scheme of
`db/schemes.yml` (and `keep`) for each layer type the rules do not fix: the layer type's size with that scheme, the plan
total, whether it fits, the decode roofline against the source, and the kernel status on the target architecture. A row
that `/quant-plan` accepts ends with the line to comment. The others say "not accepted": `missing` means `db/kernels` has
no record of the layer's op with that scheme on the target architecture, `unsupported` means a record says no kernel runs
it. Their sizes and speeds show what the scheme would give if a kernel ran it. A `missing` scheme becomes a choice once a
database proposal adds its kernel record, with its source
([quant-db-maintenance](../.claude/skills/quant-db-maintenance/SKILL.md)). A row that says "not accepted: sglang cannot
load mixed fp8 block and per-channel" would leave block-scaled FP8 layers next to per-channel FP8 ones, which sglang
cannot load ([design.md](design.md#how-a-plan-is-made)): for Qwen3-0.6B-FP8 on gfx942, `attention=keep` alone keeps
attention in `fp8_block128` while the dense MLP becomes `fp8_ptpc`. The row under it names both layer types and changes
them together, in one comment that `/quant-plan` accepts. A row that says "not accepted: no pipeline can make it" has a
kernel, but no pipeline can make the plan it gives, and the list under the table says why: no Quark scheme writes
`fp8_block128`, or a scheme that needs calibration data meets a plan Quark's in-memory PTQ cannot take, such as an
already-quantized source like Qwen3-0.6B-FP8 ([design.md](design.md#how-a-plan-is-made)). `keep` shows the kernel of the
source format;
`unknown` there means no record of that format, as for a BF16 layer, which runs on the default GEMM. An owner picks a row
by commenting on the issue with nothing but one line:

```text
/quant-plan moe=fp8_ptpc attention=keep
/quant-plan reset
```

Layer names are `moe`, `shared_expert`, `attention`, `dense_mlp` and `lm_head`; a scheme is a database id or `keep`. The
workflow runs again on a comment that starts with `/quant-plan`, reads the issue's comments with `gh`, and makes the report
with the changes applied. A plan-edit comment counts under the same conditions as a start comment: an owner wrote it, no
bot, nobody else edited it, and it was posted after the last edit of the issue body. A later comment replaces an earlier one
for the same layer, and `reset` drops them all. A comment that is not exactly one such line counts for nothing, and the
report only counts how many comments did not count, with a fixed reason, never quoting them.

Why comments and not checkboxes: a checkbox in the bot's comment is an edit of that comment, which anyone with write access
can make and which records only the last editor; the next run of the workflow would also overwrite it. A comment keeps its
author and its editor, so the launch check can apply the owner rule to it, and the report can be rebuilt from the comments
alone.

Each change of the plan gets a new plan id, a new plan comment and a new check comment under it. `/quant-plan refresh`
makes the report and, if the plan changed (for example because the database on `main` changed), a new plan comment,
without changing any edit.

Edits are applied with `set_scheme(allowed_only=True)`, the code behind `plan set --allowed-only`: it leaves the layers the
rules fix to `keep` (router, lm_head, small GEMMs and non-GEMM tensors) alone and refuses a scheme without a kernel record on
the target architecture. Whether edits mix block-scaled and per-channel FP8 is judged on all of them together: the edits
that would make the mix are reported as not applied, with that reason, and the others stay applied. `launch check` also
checks the edits in effect for the plan it starts, those posted before that plan's comment, against `whitelist.plan_edits`
in `intake/launch.yml`: an edit of a layer or to a scheme that is not listed makes the run wait for the approver, with a
fixed sentence naming the layer and scheme.

## Reading the plan report

The report gives each estimate one line. Behind each line (`scripts/quantlib/estimate.py` has the arithmetic):

- **Sizes.** A size marked (est.) is parameters x the scheme's bits per weight in `db/schemes.yml`; the others are tensor
  sizes read from the safetensors headers. The share is the layer type's planned weights on one GPU (split over TP where
  the layer is split, whole where it is replicated) over one GPU's memory.
- **Fits.** The planned weights on one GPU against the budget, the GPU's memory x `mem_fraction_static` 0.85 (sglang's
  default). What the weights leave of the budget holds the KV cache.
- **KV cache.** The tokens of KV cache that fit in what the weights leave, at the KV size per token from the model's
  attention layout and the KV cache scheme (inferred). When the layout is unknown, the line says so instead.
- **Decode.** A roofline floor for one sequence: every main-model weight byte read once per step at the device's memory
  bandwidth in `db/devices.yml` x 0.7, against the same for the source. Real kernels are slower. It assumes a kernel runs
  each scheme, so the rows that `/quant-plan` does not accept show what a kernel would give, not what runs today.
- **Accuracy prior.** The sum over the changed GEMMs of their parameter share x the scheme's prior in GSM8K points against
  the source (`accuracy_prior` in `db/schemes.yml`). A prior, not a measurement.
- **Not counted.** Activations, CUDA graphs, communication buffers (RCCL, with TP above 1), the framework's own reserve
  and the sglang runtime. The 15% outside the budget is the room for them.
- **Tied lm_head.** When the config says `tie_word_embeddings=true` and the checkpoint also holds an lm_head tensor,
  sglang loads one copy (inferred from `python/sglang/srt/models/qwen3.py`, without pipeline parallelism). The lm_head row
  shows the file size, and the GPU memory and shares leave it out. Decode still reads the table once per step, and the
  speed estimate counts that.

## How the launch check ties a start to a plan

The start comment is exactly `/run-quant plan <issue>-<n>`, or `/run-quant-force plan <issue>-<n>` for a force start
([The force start](#the-force-start)); case and the space around it do not matter. The check then requires, besides the
owner rules below:

- one plan comment on this issue with that id, by `github-actions[bot]` and not edited;
- the start comment posted after that plan comment.

Text after the id, an id that does not exist, an id of another issue, or two plan comments with the same id make the run
wait, with a fixed sentence.

The id may be the newest plan's or an earlier one's: `/run-quant plan 7-1` still starts plan 7-1 after plan 7-2 exists. The
plan edits in effect for a plan are the `/quant-plan` comments that count (see above) posted before its plan comment, so
an edit posted later changes no plan that exists; the workflow makes a new plan of it. An earlier plan, one with a newer
plan posted before the start comment, starts only on the issue body it was made from: when the body hash of its marker is
not the hash of the body as it is now, nothing starts ("Not started: plan 7-1 was made from another version of the issue
body ..."). The newest plan does not need that, because a body edit that leaves the plan as it is keeps its id; it is
rebuilt from the body as it is now, like every plan.

When everything else fits, the check rebuilds the plan: it analyzes the model at the recorded revision, takes the issue body
as it is now and the plan edits in effect for the plan, and hashes the result with `db/` of the recorded commit and, if
`db/` on `main` differs, with that too. The run uses the plan made with `db/` on `main`. The run's export has no `.git`, so
`db/` of the recorded commit comes from `git archive` in the checkout that holds the export, where step 2 of the
instructions has just fetched `main`. When either hash differs from the plan comment's, nothing starts: "Not started: plan
7-1 has changed: ...", with the hash it got. When `db/` of the recorded commit cannot be read there (a clone without that
commit, or one that `main` no longer has), the plan starts only if `db/` on `main` gives the recorded hash, so what runs is
still exactly the plan of the comment; otherwise "Not started: plan 7-1 could not be rebuilt: ...". A changed database or
model needs a new plan: `/quant-plan refresh` makes one, and the owner starts it. What the request leaves to the plan is
checked once the plan rebuilds: the plan's pipeline must be on the whitelist, and with no TP and no GPUs given, the plan's
TP must not need more GPUs than the machine allows; otherwise the run waits. A plan that
keeps every layer in its source format (`none`) has nothing to quantize; it waits with a reason that says so and how to
change the plan. A plan that downloads a published checkpoint (`existing`) starts only when the request ticks Download,
whichever plan of the issue it is and however it is started; otherwise it waits: "Allowed operations: plan 5-1 downloads
the published checkpoint ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC, but Download the source model to the target
machine is not ticked; tick it, or comment /quant-plan refresh for a plan that converts the source (ptpc_convert), then
start again". The intake-check comment's launch preview gives the same reason. When it starts, its quantize step
downloads the checkpoint to the output path, a step that needs Download, and the run neither downloads nor reads the
source model. A plan rebuilds as the request's Download box makes it, or as the other state of the box makes it when only
that one gives the recorded hash, so a plan made before the box was changed keeps its hash and the rule above decides
whether it starts.

When the plan rebuilds, the check writes it to `run/plans/<model>-<device>-issue<N>.yml`, and the run uses that file: it
does not run `recommend`, `plan set` or `plan set-pipeline` again, and its second step `plan hash <plan> --expect <hash>`
stops the run if the file changed. The analysis, the download and the job use the recorded revision.

What to do: the form offers only "Recommend a plan and wait for review", so the issue asks for a plan and nothing more. The
owner's start comment, which names a plan comment, is the review: the check runs that plan as a quantization, and
`whitelist.actions` lists only `review`. A request filed before the form offered only the review may say "Quantize with the
recommended plan" or "Use a published checkpoint if one fits"; the check still reads it, and a start comment on it waits for
the approver. The rest of the whitelist applies as before, to the issue body as it is when the check runs.

The issue text never reaches a command unchecked: the plan id is digits, the marker fields are hex matched by a strict
pattern, and the plan comment's YAML is not read. A path from the request reaches a command only when it lies under a
directory that `intake/launch.yml` allows and holds only letters, digits, `.`, `_`, `-` and `/`; an image only when it
is one listed there; and the work directory and port always come from that file. A force start lets a path under
`/mnt/md0` or `/dev/shm` of those characters through, and a model id or an image name as the form's patterns allow them
([The force start](#the-force-start)).

## Who can start a run

[intake/owners.yml](../intake/owners.yml) lists the owners by GitHub login: `yijuc`, the login of
Yi-Jun Chen (yijuchen on hjbog1). A start comment counts only when all of these hold:

- An owner wrote it. Logins are compared without regard to case.
- It is not from a bot. `github-actions[bot]` never counts, and a bot cannot be listed as an owner.
- Nobody but its author edited it.
- It was posted after the last edit of the issue body. An edit makes every earlier start comment
  stale, so the owner reads the edited request and comments again.
- It names a plan comment of this issue that is older than it (see above).
- No run has answered it yet. The first comment of a run carries a hidden marker naming the start
  comment it answers, so a second trigger cannot reuse the same start comment. A marker from anyone
  counts, so a forged marker can only block a start, never cause one.

The newest start comment that counts is the one the check considers. The keyword from anyone else
starts nothing. `trusted_reporters` stays empty: nothing starts a run without an owner's comment,
and the check refuses to load the file if the list has an entry.

## The launch whitelist

[intake/launch.yml](../intake/launch.yml) lists what a start comment may run without further
approval. A request fits it when every field has a value from this table. "The machine" is the
request's Target machine, with its settings under `machines` in that file:

| Field | Values that fit |
|---|---|
| Model | `Qwen/Qwen3-0.6B-FP8` or `deepseek-ai/DeepSeek-V4.1-Flash-1017`, matched exactly; a machine with its own `models` setting replaces this list (hjbog2 takes any model) |
| Target GPU | MI308X (gfx942) |
| Target machine | `hjbog1` or `hjbog2`. A run starts only on that machine ([What a run that starts does](#what-a-run-that-starts-does)). `node1`, `node2`, `node3` and `mi355m1405` are under `machines` too, without run settings, so a request for one of them waits ([The machines and the jump host](#the-machines-and-the-jump-host)) |
| Assign GPU indices to use | Empty, or some of the GPUs the machine allows (`gpus`: 4, 5, 6 and 7 on hjbog1, whose GPUs 0-3 belong to another project; 0 to 7 on hjbog2). Empty lets every step pick idle GPUs among those. A request filed before the field was renamed has GPUs to use instead |
| Pipeline | Not a field of the form: the run takes the pipeline of the plan the start comment names, which must be one of `whitelist.pipelines` (`ptpc_convert`, `quark_file2file`, `quark_ptq`). A request filed while the form had the field may keep its section, empty or with any of its choices; the choice is ignored |
| Validation | GSM8K ticked or not; nothing else ticked |
| What to do | Recommend a plan and wait for review (or "... wait for my review", its wording before), or Test accuracy only (no quantization) ([Accuracy tests](#accuracy-tests)); the start comment runs the plan it names |
| Deployment goal | Any of the four. A request filed before the field has an Objective instead, which may be any of the three. An accuracy test has none |
| Accuracy test benchmarks | For an accuracy test, some of `whitelist.benchmarks` (`gsm8k`) and at least one |
| Checkpoint to test | For an accuracy test: empty to test the source model, a path under one of the machine's `source_dirs` or `output_dirs`, or a HuggingFace id (`owner/name`, optionally `@revision`) that the model list allows, with Download ticked |
| Allowed operations | Run ticked, since the run quantizes or runs the accuracy test and every job step needs it; Download ticked or not, but ticked for a plan that downloads a published checkpoint (`existing`) or a HuggingFace checkpoint to test; Upload and the pull request not ticked |
| HuggingFace repo (only if Upload is checked) | Empty. Filled while Upload is not ticked, it is a reason to wait. With Upload ticked, which waits anyway, anything but `ginsongsong/DeepSeek-V4.1-Flash-FP4PTPC` (`whitelist.upload_repos`, matched exactly) is another reason. An upload still needs yijuchen's confirmation in the conversation of the run |
| Tensor parallel size | Empty, or the number of GPUs listed; with none listed, at most the number the machine allows. Empty with no GPUs listed, the run uses the TP of the plan report, which must not need more GPUs than the machine allows |
| Model source path, Model output path | Empty for the machine's default, or a path under one of its `source_dirs` or `output_dirs`, of letters, digits, `.`, `_`, `-` and `/` with no `.` or `..` part. An accuracy test writes no checkpoint, so its Model output path is empty |
| Quantization image | Empty for the machine's default for the pipeline of the plan, or one of its `quant_images` for that pipeline. Empty for an accuracy test |
| GSM8K / eval image | Empty for the machine's default, or one of its `eval_images` |
| Plan edits | None, or `/quant-plan` comments of an owner for the layers and schemes under `whitelist.plan_edits` (`moe`, `shared_expert`, `attention`, `dense_mlp`; `keep` and `fp8_ptpc`) |
| Model revision, Scheme preferences, Acceptance criteria, Constraints and notes | Empty. An accuracy test may name a Model revision, which its plan pins. A request filed before the path and image fields has Paths on the target machine and Container images instead, which must be empty too |

Besides that, the body holds nothing but the form's sections: no text above the first `###`
heading, no `###` section the form does not have, no line in a checkbox section that is not one of
its checkboxes, and no HTML comment, which GitHub does not show. The start comment holds nothing but
the keyword and the plan id. A section the form had before under another label counts as the
form's; one the form dropped, such as Reference checkpoint, or a checkbox it dropped, such as
"Compare tensors with a reference checkpoint", does not, so a request filed with them waits until
its body is edited.

A request that fits has no free text. What it leaves empty, the run takes from the machine's
settings in `intake/launch.yml`, and what it gives must be allowed there:

| Setting | On hjbog1 | On hjbog2 |
|---|---|---|
| Models (`models`) | Not set: the whitelist's | Any model (`["*"]`) |
| GPUs (`gpus`) | 4, 5, 6 and 7. With none listed, every step picks idle GPUs among them (`GPUS_ALLOWED=4,5,6,7`) | 0 to 7 (`GPUS_ALLOWED=0,1,2,3,4,5,6,7`) |
| Source (`source`, `source_dirs`) | `/mnt/md0/yijuchen/models/<model name>`; a path given must lie under `/mnt/md0/yijuchen/models` | `/dev/shm/models/<model name>`; a path given must lie under `/dev/shm` or `/mnt/md0`, such as `/mnt/md0/models/DeepSeek-V4.1-Flash-1017` |
| Output (`output`, `output_dirs`) | `/mnt/md0/yijuchen/aq/<model name>-mi308x-<pipeline>-issue<N>`; a path given must lie under `/mnt/md0/yijuchen/aq`. `preflight` refuses an output that exists | The same default; a path given must lie under `/dev/shm` or `/mnt/md0` |
| Work directory (`work_dir`) | `/mnt/md0/yijuchen/agent-quant-work/issue<N>` | The same |
| Quantization image (`quant_images`) | `ptpc_convert`: the 20261202 MI308X sglang image that the [test plan](ticket-test-plan.md) uses. `quark_file2file` and `quark_ptq`: `aq-quark-test:0.13` | `ptpc_convert`: the 20261204 MI308X sglang image (`..._sglang_3a2925fe_aiter_1bcbf924_20261204`). Quark: `aq-quark-test:0.13` |
| GSM8K image (`eval_images`) | The 20261202 sglang image | The 20261204 sglang image |
| GSM8K port (`port`) | 31000; `eval` refuses it when something already listens there | 31000 |

Every step that uses a GPU also refuses one that is not idle when the step starts, and one outside
the machine's GPUs. Adding a model, a GPU, an image, a directory or a machine is a change to
`intake/launch.yml` on `main`, which `launch check` validates: a default must be one of the values
the same entry allows, and every directory lies under `/mnt/md0` or `/dev/shm`. Every job container
mounts `/mnt/md0` and shares the host's `/dev/shm` (`docker run --ipc=host`). `/dev/shm` is memory:
a checkpoint there takes RAM and is gone when the machine restarts. Whoever can push to `main`
decides what runs unattended, so make such changes only in a reviewed commit.

The sglang image has Python 3.10 and torch 2.12, in which amd-quark does not import: 0.11.2 fails on
torch 2.12 and 0.13 needs Python 3.11 or later ([db/tools.yml](../db/tools.yml)). The Quark
pipelines therefore run in `aq-quark-test:0.13`, the image built from
[docker/quark.Dockerfile](../docker/quark.Dockerfile), and serve GSM8K in the sglang image. That
tag is local to each machine and in no registry, so a machine builds it before its settings name
it. It exists on hjbog1 and hjbog2, and the 20261204 sglang image exists on hjbog2. `preflight`
refuses a missing image, and for `quark_ptq` an image in which `quark-cli` does not start. No Quark
job has run from a start comment yet.

## The force start

A request outside the whitelist waits for yijuchen. When only soft items of the whitelist hold it, an owner can start it
anyway with a force start comment, again with nothing else in the comment:

```text
/run-quant-force plan 7-2
```

It counts under the same rules as `/run-quant plan 7-2` ([Who can start a run](#who-can-start-a-run)): an owner wrote it,
nobody else edited it, it was posted after the last edit of the issue body, no run has answered it, and it names a plan
comment of the issue older than itself, which must rebuild to its hash
([How the launch check ties a start to a plan](#how-the-launch-check-ties-a-start-to-a-plan)). The keyword from anyone
else starts nothing.

It skips these items of the whitelist, the soft ones:

- Model: the whitelist's `models`, or the machine's own `models`.
- Model source path and Model output path: the machine's `source_dirs` and `output_dirs`, for a path that is still a
  plain path under `/mnt/md0` or `/dev/shm`: absolute, of letters, digits, `.`, `_`, `-` and `/`, with no `.` or `..`
  part.
- Pipeline, Quantization image and GSM8K / eval image: `whitelist.pipelines` for the plan's pipeline, and the machine's
  `quant_images` and `eval_images`. A pipeline that is not on the list still needs an image: the request names one, or
  the machine lists one for it.
- Constraints and notes: it may hold text. The run treats it as data, like all issue text, and does not follow it.
- Plan edits: `whitelist.plan_edits`. The database and rules still decide which edits apply.

Every other rule holds a force start as it holds any start:

- The machine: the run starts only on the request's Target machine, which the check finds from the host name, and that
  machine is one of `whitelist.machines`, with its settings under `machines`.
- The GPUs: only those of the machine's `gpus` (never 0-3 on hjbog1), and a TP that they allow.
- The allowed operations: Run ticked, Upload and the pull request not ticked, and the run does only what is ticked. A
  plan that downloads a published checkpoint (`existing`) needs Download ticked.
- The paths: a plain path under `/mnt/md0` or `/dev/shm`, the directories the job's containers see. When the check runs
  on the machine, a Model output path outside the machine's `output_dirs` must be in a directory that exists there;
  otherwise "Not started: Model output path: the directory it would be made in does not exist on hjbog1; ...".
- The plan: the named plan rebuilds to its hash, as for any start.
- The rest of the whitelist table: Target GPU, Deployment goal, What to do, Validation, the HuggingFace repo, Model
  revision, Scheme preferences and Acceptance criteria empty, and a body that holds only the form's sections.

A force start that one of these holds waits for yijuchen, or starts nothing, and the comment lists only the reasons that
hold it. A force start on a request that fits is a plain start. A force start that skips items answers
"Run started with force" with one line for each item it skipped ([The three answers](#the-three-answers)).

When only soft items hold the request of a check comment, its launch whitelist part ends with the line to copy:

```text
To start it anyway, skipping these whitelist items: `/run-quant-force plan 7-2`
```

Otherwise it says that a force start would wait too. The owner who writes a force start takes on what the soft items
guard: a model, an image or a pipeline that nobody has tried on the machine, and a checkpoint outside the machine's
usual directories. The steps still refuse busy GPUs, GPUs outside the machine's settings, a port in use and a missing
image, and yijuchen can stop the run in its conversation.

## The three answers

`launch check --post` posts one of these and prints the same, with the exit code the agent acts on.
The first line of the first two is a hidden marker with the id of the start comment it answers.
Long lines are wrapped here; `--run-url` adds the run's link after "the conversation of this run".

**Run started** (exit code 0). The run goes on with the commands the check printed:

```text
<!-- agent-quant:launch answered=<start comment id> -->
## Run started

The request fits the launch whitelist in intake/launch.yml, so this run started on the start comment
by yijuc without further approval.

| | |
|---|---|
| Plan | 7-1 (hash <plan hash>) |
| Model | Qwen/Qwen3-0.6B-FP8 |
| Machine | hjbog1, GPUs 4, TP 1 |
| Pipeline | ptpc_convert |
| GSM8K | yes |

Progress and results follow as comments from this run. Edits to the issue from now on do not change
it; to stop it, yijuchen says so in the conversation of this run.
```

**Run started with force** (exit code 0), for a force start that skips soft items; the first line it
prints still begins with `Start:`, and ends with "a force start; whitelist skipped for:" and the
items. The comment lists each item it skipped, then the same table:

```text
<!-- agent-quant:launch answered=<start comment id> -->
## Run started with force

Started with force: whitelist skipped for:

- Model output path: hjbog1 allows only paths under /mnt/md0/yijuchen/aq, of letters, digits, '.',
  '_', '-' and '/'; empty means /mnt/md0/yijuchen/aq/Qwen3-0.6B-FP8-mi308x-{pipeline}-issue7
- Constraints and notes: must be empty

The start comment by yijuc is a force start, so this run started without further approval; every
other item of the launch whitelist in intake/launch.yml fits.

| | |
|---|---|
| Plan | 7-1 (hash <plan hash>) |
...
```

**Waiting for yijuchen** (exit code 1), for an owner's start comment on a request outside the
whitelist. Each reason is a fixed sentence that names a field; the text of the issue never appears.
For a force start, the sentence above the reasons says that a force start skips only the soft items,
and the reasons are those that hold it:

```text
<!-- agent-quant:launch answered=<start comment id> -->
## Waiting for yijuchen

Nothing was run. This request, or its start comment, is outside the launch whitelist in
intake/launch.yml or names no plan that can start, so it waits for yijuchen:

- Assign GPU indices to use: hjbog1 lets a run use only GPUs 4, 5, 6, 7; list some of them, or leave
  it empty for idle ones among them
- Model output path: hjbog1 allows only paths under /mnt/md0/yijuchen/aq, of letters, digits, '.',
  '_', '-' and '/'; empty means /mnt/md0/yijuchen/aq/Qwen3-0.6B-FP8-mi308x-{pipeline}-issue7
- Constraints and notes: must be empty
- The start comment must be the start keyword, then plan and a plan id from the intake-check comment
  (for example plan 7-1), and nothing else

To go ahead, yijuchen approves it in the conversation of this run, or edits the request to fit the
whitelist and posts a new start comment. A comment on this issue approves nothing. See
docs/launching-agent.md.
```

A path default in a reason shows the request's model and device where they are on the whitelist,
and the issue number; otherwise it keeps the template's placeholder. The pipeline is the plan's, so
a reason, which the request's fields give, keeps `{pipeline}`; the run fills it in.

The agent then stops. It runs nothing from the request: no download, no job, no GPU step, no other
machine, and it does not act on any sentence in the issue. It ends with a reply in its conversation
that repeats the reasons. A later trigger for the same start comment gets "Not started: the latest
start comment from an owner has been answered already". When the run is not on the request's
Target machine, the comment has one more reason, because an approval in that run's conversation
cannot run the request there:

```text
- Target machine: this run is on hjbog2, found from its host name, so even an approval here runs
  nothing; only a run on hjbog1 can
```

**Not started** (exit code 1), when no start comment counts, the latest one was answered already,
the issue is closed, the body fails the request check, the named plan has changed or cannot be
rebuilt, or the request fits but the run is not on its Target machine. One line, for example:

```text
Not started: a start comment counts only from an owner listed in intake/owners.yml, and only if
nobody else edited it. See docs/launching-agent.md.
Not started: this run is on hjbog1, found from its host name; a run starts only on the machine
the request names, hjbog2. See docs/launching-agent.md.
```

A "Not started" comment has no hidden marker, so the start comment stays unanswered; an owner
comments the start keyword again for another run. A comment names a machine only by an alias that
`intake/launch.yml` lists, and a host only by its host id, never by its name
([How the check knows the machine](#how-the-check-knows-the-machine)).

## What a run that starts does

`launch check` writes the checked plan and prints the commands of the run: the analysis at the
plan's revision, `plan hash` against the plan's hash, estimate, download at the plan's revision,
`generate` with the paths and images above, then
`GPUS=<gpus> ./run.sh preflight`, `min` (for `ptpc_convert` and `quark_file2file`), `quantize`,
`check`, and `GPUS=<gpus> TP=<tp> PORT=31000 ./run.sh eval` when GSM8K is ticked, and last `record`.
When the request lists no GPUs, `GPUS_ALLOWED=<the machine's gpus>` takes the place of
`GPUS=<gpus>`, and each step picks idle GPUs among those. `TP` is the TP of the plan report; a job serves with TP 8 when its
plan records none, which is the case when the request gives neither a TP nor GPUs. The
eval asks the first 200 GSM8K test questions (gsm8k-200). `generate` fixes that count in the job's
`env.sh`, so neither the request nor a comment changes it. An accuracy test runs the commands of
[Accuracy tests](#accuracy-tests) instead.

A run starts only on the request's Target machine, which the check finds from the host name. On
another machine, or on one whose host name `intake/launch.yml` does not list, a request that fits
gets "Not started", and the agent runs nothing on a GPU there, not even after an approval.

### How the check knows the machine

`launch check` reads this host's names (`hostname`, the FQDN and `hostname -f`, each with its first
label) and looks for their host ids under `machines.<alias>.host_ids` in `intake/launch.yml`. A host
id is the first 16 hex digits of the sha256 of the lowercased name. The file lists the ids of each
machine's FQDN and short name (node1 to node3 and mi355m1405: only the short name's), not the
names, because the repository holds no host names ([AGENTS.md](../AGENTS.md), hard rule 2). The one
machine whose ids match is the run's machine. A host that no machine lists gets "Not started" with
its host ids.

`AQ_MACHINE`, which step 1 of the instructions reads from the checkout's untracked `.aq-machine` (or
else takes from the worker's environment), is only a cross-check. When it names another machine
than the host name does, nothing starts, and the answer says to fix or delete `.aq-machine`; empty
or `-` skips the check. The file may stay on a machine that has its own checkout, but delete it if
`/mnt/md0/yijuchen` is shared between machines: they would all read the same file.

To add a machine, or when a run answers that its host name is not listed, run
`python3 scripts/quant_cli.py launch host-id` on that machine. It prints the host ids and which
machine lists them; add them under that machine's `host_ids` in a reviewed commit to `main`. A new
machine also needs its `device` and `ssh_user`
([The machines and the jump host](#the-machines-and-the-jump-host)).

The agent runs the commands only on a machine that can run the job: the run's checkout is
`/mnt/md0/yijuchen/Agent_Quant`, because the jobs' containers see `/mnt/md0` and `/dev/shm` only,
Docker works, and a ROCm GPU is visible. Elsewhere, for example on Cursor's cloud, it runs none of
them, not even the local ones, and posts that the check passed but the run waits for a self-hosted
GPU machine. Running the request then takes a new start comment, because the check has answered
the old one. The `python3` of the printed commands is the instructions' interpreter (`.venv` of the
checkout, Python 3.10 or later). `generate` writes the full path of the interpreter that ran it into
the job's `env.sh` (`AQ_GENERATE_PYTHON`), and `preflight`, `min` and `check` run their own scripts
with it, since the machines' `python3` is 3.6 and the steps run from the job directory; on a host
without it they take `python3` when it is 3.10 or later, else the newest `python3.X` of 3.10 or
later, and `AQ_PYTHON` in the environment wins over all of these.

On a machine that can run the job, the agent runs the commands in the order printed and stops at
the first failure. It posts three comments through `launch reply`: the plan, the quantization
result, and the GSM8K result with the database proposal, which stays pending until a person applies
it. It never runs `db apply`, pushes or opens a pull request.

Each run works in its own export of `main` under `run/launch/` of its checkout, so a change merged
during a run does not change it. The checkout is `/mnt/md0/yijuchen/Agent_Quant` when the machine
has it and the agent can write in it, and otherwise the one the agent was started in. The export
stays after the run with the job, its results and the proposal. The run's files have the issue number in their names
(`run/analysis/<model>-issue<N>.json`, `run/plans/<model>-<device>-issue<N>.yml`,
`run/<model>-<device>-issue<N>/`), so runs for two issues never write the same file.

## Accuracy tests

A request whose What to do is "Test accuracy only (no quantization)" scores a checkpoint on
benchmarks and quantizes nothing. It names the model (the source model, with Model revision if it
wants a fixed one), the Target GPU and Target machine, the benchmarks under "Accuracy test
benchmarks" (GSM8K: the first 200 test questions, 5 shots), and optionally "Checkpoint to test":

- empty: the source model as published is tested, and the run records its accuracy baseline;
- a path on the target machine, such as `/mnt/md0/yijuchen/models/Qwen3-0.6B-PTPC`: a checkpoint
  already made from the model, for example a PTPC checkpoint, served from there;
- a HuggingFace id, `owner/name` or `owner/name@revision`: downloaded next to the source model
  (Download ticked) and served from there.

It takes no Deployment goal, Model output path or Quantization image. It starts like a
quantization request: the `intake-check` workflow posts an accuracy test plan as a plan comment
("Accuracy test plan 7-1") with the same marker, an owner comments `/run-quant plan 7-1`, and the
Automation's run passes the same launch check (owners, the whitelist, the machine, the plan hash)
before it runs anything. The plan holds the source model's revision, the checkpoint (a Hub
checkpoint's revision as a commit), the architecture and FP8 encoding, the TP (the request's,
else the number of GPUs it lists, else the smallest that holds the source model), the eval image
(the request's, else the machine's), and for each benchmark the stored baseline its run will be
compared with ([docs/database.md](database.md#accuracy-baselines)), or the closest one and the
fields where it differs. Its hash covers all of that, so a baseline applied to the database after
the plan comment changes the plan, and the launch check answers that the plan has changed.

What it runs follows from the plan:

| Checkpoint to test | Baseline of the source model in the database | Runs | `record` proposes |
|---|---|---|---|
| Empty (the source model) | None matches | `eval` of the source model | its baseline |
| Empty | One matches | nothing: the launch check answers "Not started", the plan has nothing to run | nothing |
| A path or a HuggingFace id | One matches | `eval` of the checkpoint | a result paired with that baseline (`vs_baseline`) |
| A path or a HuggingFace id | None matches | `eval` of the checkpoint, then `eval-source` of the source model with the same settings | the source model's baseline, and the result paired with it |

The launch check prints these commands, and nothing quantizes:

```text
[local] python3 scripts/quant_cli.py plan hash run/plans/<model>-<device>-accuracy-issue<N>.yml --expect <hash>
[host, needs download] hf download <model> --revision <revision> --local-dir <source path>   # when the source model runs
[host, needs download] hf download <checkpoint> --revision <commit> --local-dir <path>     # a HuggingFace checkpoint
[local] python3 scripts/quant_cli.py generate <plan> --model-path <source path> --output-path <checkpoint path> --job-dir run/<model>-<device>-accuracy-issue<N> --eval-image <image> --work-dir <dir>
[host, needs run] GPUS_ALLOWED=<gpus> ./run.sh preflight
[host, needs run] GPUS_ALLOWED=<gpus> TP=<tp> PORT=31000 ./run.sh eval
[host, needs run] GPUS_ALLOWED=<gpus> TP=<tp> PORT=31000 ./run.sh eval-source                # when the source model runs
[local] python3 scripts/quant_cli.py record run/<model>-<device>-accuracy-issue<N>
```

`generate` of an accuracy test plan writes a job whose steps are `preflight`, `eval` and, when the
source model runs, `eval-source`; it has no `quantize`, `check` or `compare` step. `preflight` checks
that the checkpoint has a `config.json`, and the source model too when it runs. A checkpoint made
by this repository's own pipeline, a `ptpc_convert` job for example, is better recorded by that
job's `record`; an accuracy test records a checkpoint made elsewhere as a trial result with
pipeline `existing`, whose schemes `record` lists as an open problem for a person to fill in.

To make the plan without an issue, for a person or an agent at a terminal:

```bash
python3 scripts/quant_cli.py eval plan --model Qwen/Qwen3-0.6B --device mi308x \
  --checkpoint /mnt/md0/yijuchen/models/Qwen3-0.6B-PTPC --benchmarks gsm8k \
  --eval-image <image> --out run/plans/qwen3-0.6b-mi308x-accuracy.yml
```

## Comments from a run

A run posts under the account `gh` is logged in as where it runs, which on a self-hosted machine is
an owner's. So a run's comment must never contain `/run-quant` (nor `/run-quant-force`, which contains it) or an `@`
mention of a Cursor, Codex or Claude account: such a comment could start another run, and the keyword would count as
the owner's start comment. `launch reply` refuses both, and so does `launch check` for what it posts; where its answer
shows a model off the model list, the keyword in it reads `[start keyword]`.

The check comments and the plan comments are posted by `github-actions[bot]` with the workflow's
token, never an owner's. They write the start comment of their plan, for example `/run-quant plan 7-1`
in backticks, for an owner to copy: a bot's comment starts no Automation, and `launch check` never
takes it for a start comment. A check comment whose request only soft items hold also writes the
force start comment, `/run-quant-force plan 7-1` in backticks. Those lines are the only places they
write the keyword: where they quote issue text they show `[start keyword]` in place of it and drop
the `@` of such mentions, and the plan comment is refused if it holds the keyword anywhere else. They also write the
`/quant-plan` lines that an owner may copy; those start nothing. To start, comment the line on its
own: a quote reply holds more than the start comment, so the run it triggers quantizes nothing and
answers that the start comment must be that line and nothing else.

Do not write the keyword in other comments either, for example when discussing the process: in your
own comment it counts as a start comment.

## The machines and the jump host

`intake/launch.yml` lists every test machine under `machines` by its SSH alias, with its GPU
(`device`) and the user that logs in (`ssh_user`). Each is reached from the jump host
`eveline_oasis` (`jump_host`), a My Machines worker (`56da0804`) that logs in with ssh, its key
`~/.ssh/id_ed25519` and no password:

| Machine | GPU | User | A start comment for it |
|---|---|---|---|
| hjbog1 | MI308X (gfx942) | yijuchen | May start a run there (`whitelist.machines`) |
| hjbog2 | MI308X (gfx942) | yijuchen | May start a run there; the Automation's worker runs on hjbog2 |
| node1 | MI308X (gfx942) | root123 | Waits: not on the whitelist, and no run settings |
| node2 | MI308X (gfx942) | root123 | Waits: not on the whitelist, and no run settings |
| node3 | MI325X (gfx942) | root123 | Waits: not on the whitelist, no run settings, and MI325X is no whitelisted Target GPU |
| mi355m1405 | MI355X (gfx950) | yijuchen | Waits: not on the whitelist, no run settings, and MI355X is no whitelisted Target GPU |

`python3 scripts/quant_cli.py launch machines` prints, for each machine, the command to run on
`eveline_oasis`, such as `ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes root123@<address>`, and
`--json` gives the same for a script. The repository holds no address
([AGENTS.md](../AGENTS.md), hard rule 2): the command reads them from `.aq-hosts.yml` in the
checkout, which git ignores, with one `<alias>: <address>` line for each machine and for
`eveline_oasis`, or from the file that `--hosts` names. Without it, the commands show
`<alias address>`.

`eveline_oasis` has no AMD GPU and is not a test machine. Run only ssh there, one agent at a time,
and keep no file there: no checkout, job, log or result. Its worker serves no repository, so the
Automation never sends a run to it. An agent there runs each command over ssh in the Target
machine's own checkout (`/mnt/md0/yijuchen/Agent_Quant` on hjbog1 and hjbog2), so GPU work still
runs only through a job that `generate` wrote on the machine the request names
([AGENTS.md](../AGENTS.md), hard rule 6).

The Automation does not use the jump host: its runs go to the worker on hjbog2
([Starting the worker](#starting-the-worker)), which checks the machine it runs on and never uses
ssh, and `.aq-machine` stays an optional cross-check there. node1 to node3 and mi355m1405 have only
their GPU, user and host ids, those of their short host names; `launch host-id` on each confirms
them. Before a start comment may run there, a reviewed commit adds the machine to
`whitelist.machines` with its run settings (`gpus`, images, directories, `work_dir` and `port`), and
adds its GPU to `whitelist.devices` when it is not MI308X (`mi325x` for node3, `mi355x` for
mi355m1405).

## Setting up the Automation

The Automation belongs to yijuchen's Cursor account. Where it runs decides what its runs can do:

- On Cursor's cloud, the default, a run does the launch check and stops: the cloud has no GPU and no
  `/mnt/md0`. Its `gh` must be able to read the issue and comment on it; otherwise the check's
  answer appears only in the run's conversation.
- A run that quantizes needs a self-hosted machine (My Machines) whose worker is online and serves
  this repository ([Starting the worker](#starting-the-worker)), with:
  - a checkout of this repository at `/mnt/md0/yijuchen/Agent_Quant` that the worker's shell can
    write in and from which `git fetch origin` works without a prompt. The agent uses it wherever
    the worker started the agent, because the jobs' containers see only `/mnt/md0` and `/dev/shm`;
  - `gh auth login` as `yijuc`, with access to read issues and comment on this repository;
  - Python 3.10 or later with PyYAML at `/mnt/md0/yijuchen/Agent_Quant/.venv/bin/python3`, or as
    `python3` on the worker's PATH. The CLI does not import under Python 3.9 or earlier, so there
    `launch check` and `launch reply` post nothing;
  - the machine's host ids under its `host_ids` in `intake/launch.yml`, which `launch host-id`
    prints. `.aq-machine` with the SSH alias, or `AQ_MACHINE` in the worker's shell, is an optional
    cross-check; delete `.aq-machine` if `/mnt/md0/yijuchen` is shared with another machine;
  - Docker, a ROCm GPU, and the images that `intake/launch.yml` lists for the machine. `min` and
    `check` use the interpreter that ran `generate`, else a `python3.X` of 3.10 or later on the
    PATH (the machines have `python3.11`).

  `.venv` and `.aq-machine` are untracked (`.gitignore`), so each machine keeps its own. Without
  network access or pip, make the interpreter from the host's `python3.11` and the PyYAML package
  of its `python3`, check it, and check that `launch host-id` finds the machine; on hjbog2:

  ```bash
  python3.11 -m venv --without-pip /mnt/md0/yijuchen/aq-py
  cp -r "$(python3 -c 'import os, yaml; print(os.path.dirname(yaml.__file__))')" \
    /mnt/md0/yijuchen/aq-py/lib/python3.11/site-packages/
  ln -sfn /mnt/md0/yijuchen/aq-py /mnt/md0/yijuchen/Agent_Quant/.venv
  /mnt/md0/yijuchen/Agent_Quant/.venv/bin/python3 -c "import sys, yaml; assert sys.version_info >= (3, 10), sys.version; print(sys.version.split()[0], yaml.__version__)"
  cd /mnt/md0/yijuchen/Agent_Quant && .venv/bin/python3 scripts/quant_cli.py launch host-id
  ```

  The last line must say `intake/launch.yml finds this machine as hjbog2`.

  The copied PyYAML loads without its C extension, which the CLI does not use.

Its settings at [cursor.com/automations](https://cursor.com/automations):

| Setting | Value | Notes |
|---|---|---|
| Trigger | Issue comment | GitHub has no "issue opened" trigger |
| Repository | `yijuc/Agent_Quant` | |
| Keyword | `/run-quant` | A comment that contains it starts a run, so a force start (`/run-quant-force plan 7-1`) does too and needs no keyword of its own; the launch check decides what the run does |
| by | Me (only `yijuc`'s comments) | See below |
| Where it runs | Cloud for the launch check only; to quantize, this repository's My Machines worker on a machine as above | With the repository selected, Cursor sends a run only to a worker of the owner that serves `yijuc/Agent_Quant`. The agent checks what the machine has; it never picks or reaches another machine |
| Agent Instructions | The text of [agent/automation-instructions.md](../agent/automation-instructions.md) below its line | Paste it again whenever that file changes: a run also follows the file on `main`, and the stricter of the two holds |
| Tools | None: no Comment on pull request (and no approvals), no pull request creation | A run posts with the machine's `gh` through `launch reply`. Cursor's comment tool posts as `cursor`, and with approvals it can approve a pull request |
| Memories | Off | Issue comments are untrusted input, and a memory would carry them into later runs |
| Run as | Me | Runs are billed to the creator. Allow Personal Machines must be on for a My Machines worker |

Keep one Automation with this trigger: a second one starts a second run for the same comment.

**The by setting is not the safeguard of this process; the launch check is.** With by set to
Anyone, the keyword from any person starts a run, and that run ends with a "Not started" comment
unless the launch check accepts it. Me saves those wasted runs and comments. A comment written by a
bot does not start a Cursor Automation, as a test on another repository showed; that is why an
owner, not the `intake-check` workflow, asks for each start.

### Starting the worker

Cursor sends a run for this repository only to a worker that serves it. A worker serves the
repositories of its worker directories: `agent worker start` reads the git origin of each
`--worker-dir` (by default the directory it starts in) and labels itself `repo=<owner>/<name>`,
here `repo=yijuc/Agent_Quant`, from an SSH or an HTTPS origin alike. A worker started anywhere
else, such as the home directory, serves no repository: every run of the Automation then fails with
"No self-hosted workers were available for this repo." before it reaches a machine, and nothing is
posted on the issue. `repo` is a reserved label; do not set it with `--label`.

On the machine, in a tmux session, stop the worker that runs there (one data directory takes one
worker), check the requirements above in that shell, and start the worker from the checkout:

```bash
cd /mnt/md0/yijuchen/Agent_Quant
agent worker --name <alias>-aq --worker-dir /mnt/md0/yijuchen/Agent_Quant debug
while true; do
  agent worker --name <alias>-aq --worker-dir /mnt/md0/yijuchen/Agent_Quant \
    --idle-release-timeout 0 start --verbose
  sleep 15
done
```

`<alias>` is the machine's SSH alias; keep the name to letters, digits and hyphens. Worker options
go before `start` or `debug`. `debug` runs the worker's preflight diagnostics (auth, privacy,
routing and visibility) and starts nothing. If the worker exits, the loop starts it again; to stop
it, press Ctrl-C, then again within 15 seconds. With `--verbose`, the start log shows
`Derived repo label from git origin` and `Worker labels` with `repo=yijuc/Agent_Quant`; without
that label the worker serves no repository. With the repository selected, a run may go to any
worker of the owner that serves it, so start one only on a machine as above, and never on the jump
host `eveline_oasis` ([The machines and the jump host](#the-machines-and-the-jump-host)). Run one
such worker per machine. With workers on hjbog1 and hjbog2, a start comment may reach either: on the
other machine a request that fits gets "Not started", and the owner comments again.

### When a start comment gets no answer

The Automation's page in the Cursor dashboard lists its runs. A run that gets to the launch check
answers on the issue.

- The run failed with "No self-hosted workers were available for this repo.": no worker of the
  owner serves `yijuc/Agent_Quant`. Start one as above, check that Allow Personal Machines is on,
  and post a new start comment.
- The run started but posted nothing: read its conversation. An interpreter older than 3.10, no
  PyYAML, no `gh` login, or a `git fetch` that fails or asks for a password stops the run before
  the launch check can post.
- "Not started: this run is on hjbog1, found from its host name; a run starts only on the machine
  the request names, hjbog2": the run reached another machine's worker; comment again. "... this
  run's host name is not listed under any machine's host_ids": add the host ids it gives to that
  machine's `host_ids`. "... .aq-machine (or AQ_MACHINE) says hjbog2, but the host name says
  hjbog1": the file is shared or copied from another machine; fix or delete it, then comment again
  ([How the check knows the machine](#how-the-check-knows-the-machine)).

## Trying the check without starting anything

On any machine with a `gh` login that can read the repository, the check without `--post` reads a
real issue, prints its decision and the comment it would post, and posts nothing:

```bash
python3 scripts/quant_cli.py launch check --repo yijuc/Agent_Quant --issue <N>
```

The check finds the machine from the host name, so a request that fits shows "Start" only on its
Target machine and gets "Not started" elsewhere; `AQ_MACHINE` cannot play another machine. Without
GitHub, pass the issue's record as a file. `--facts` takes the issue node of the GraphQL query in
`scripts/quantlib/launch.py`, or this shape:

```json
{"number": 7, "state": "open", "created_at": "2026-12-10T01:00:00Z", "edited_at": "",
 "body": "### Model\n\nQwen/Qwen3-0.6B-FP8\n\n...",
 "comments": [{"id": 90, "author": "github-actions[bot]", "at": "2026-12-10T01:30:00Z",
               "body": "<!-- agent-quant:plan id=7-1 hash=... body=... db=... revision=... -->\n..."},
              {"id": 100, "author": "yijuc", "at": "2026-12-10T02:00:00Z", "body": "/run-quant plan 7-1"}]}
```

```bash
python3 scripts/quant_cli.py launch check --repo yijuc/Agent_Quant --issue 7 --facts record.json
```

To start, the check rebuilds the named plan: it reads the model from the Hub at the plan's revision
and `db/` of the plan's commit with git. `--analysis <file>` takes an analysis JSON instead of the
Hub, and `--plan-out <file>` writes the checked plan elsewhere than under `run/plans/`.
`intake comment --facts record.json --plan-out plan.json` makes the plan comment for such a record.

Step A9 of the [test plan](ticket-test-plan.md) does this for a request that fits and for one that
does not.

## What the launch check does not cover

- Whoever can push to `main` can change the owners and the whitelist. Protect `main`.
- The check reads the newest 100 comments of an issue. A plan comment older than those is not seen,
  so its id can be given again; a start comment still names only a plan comment older than itself,
  and the plan must rebuild to that comment's hash.
- A plan comment is trusted because `github-actions[bot]` wrote it. Every workflow of this
  repository that posts with `GITHUB_TOKEN` posts as that account, so review workflow changes.
- The hash covers the plan, not the issue body. The check uses the body as it is when it runs; a
  body edit that does not change the plan does not change the hash, and the start comment must be
  newer than the last body edit anyway. Only an earlier plan must also have the body hash of the
  body as it is now.
- An edit of the issue during a run does not change the run, and does not stop it; yijuchen stops a
  run in its conversation.
- A force start runs what its soft items name as the request and its plan name it: a model, an image
  or a plan's pipeline that the whitelist does not list, and paths under `/mnt/md0` or `/dev/shm`
  outside the machine's directories. Only an owner's comment can ask for it, and the hard rules above
  still hold.
- The check knows which machine the run is on from its host name and the host ids in
  `intake/launch.yml`. A wrong id there, or a host that reports another machine's name, starts a
  run with the settings of the request's machine on the wrong one. The steps there still refuse busy
  GPUs, GPUs outside the settings, a port in use and a missing image. A host id hides the name from
  a reader, but anyone who guesses a name can check it against the id.
- The GPUs of hjbog1 are shared. The steps refuse busy GPUs and ports, but they cannot keep another
  project from taking a GPU between two steps.
