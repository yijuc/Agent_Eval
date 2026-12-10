# Starting a run from an issue

No Cursor Automation watches this repository yet, so today nothing starts a run from an issue; you
hand a request to an agent as the [user guide](user-guide.md#3-hand-the-request-to-an-agent) says.
This page describes the launch check that every run started from an issue goes through, the
whitelist it applies, and the Automation that would start such runs once it is set up
([Setting up the Automation](#setting-up-the-automation)).

## How a run starts

1. Someone files a request with the form. The `intake-check` comment says whether the request
   passes the check and whether it fits the launch whitelist.
2. An owner reads the request and comments on the issue, with nothing else in the comment:

   ```text
   /run-quant
   ```

3. The Automation starts an agent on hjbog1 with the instructions in
   [agent/automation-instructions.md](../agent/automation-instructions.md). Its first real step is
   `launch check`, which reads the issue's record with `gh`, decides, and answers on the issue.

The comment only asks for a start. The launch check decides from the record GitHub keeps: who wrote
each comment, who edited it, and when the issue body was last edited. It never quotes the issue
in what it posts.

## Changing the plan before a run

The `intake-check` comment ends with a plan report: each layer type of the model, its source size and format, the planned
scheme and size, and the share of the target GPUs' memory it takes, with whether the plan fits. Under the table it lists
the changes the database and the rules allow for each layer type, with their effect on the total. An owner picks one by
commenting on the issue with nothing but one line:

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

The start comment applies the plan edits posted before it; later ones change nothing. `launch check` checks them against
`whitelist.plan_edits` in `intake/launch.yml`: an edit of a layer or to a scheme that is not listed makes the run wait for the
approver, with a fixed sentence naming the layer and scheme. The run then writes one `plan set --allowed-only` step per edit
right after `recommend`. That option leaves the layers the rules fix to `keep` (router, lm_head, small GEMMs and non-GEMM
tensors) alone and refuses a scheme without a kernel record on the target architecture, so a scheme the database does not
allow stops the run before any download.

## Who can start a run

[intake/owners.yml](../intake/owners.yml) lists the owners by GitHub login: `yijuc`, the login of
Yi-Jun Chen (yijuchen on hjbog1). A start comment counts only when all of these hold:

- An owner wrote it. Logins are compared without regard to case.
- It is not from a bot. `github-actions[bot]` never counts, and a bot cannot be listed as an owner.
- Nobody but its author edited it.
- It was posted after the last edit of the issue body. An edit makes every earlier start comment
  stale, so the owner reads the edited request and comments again.
- No run has answered it yet. The first comment of a run carries a hidden marker naming the start
  comment it answers, so a second trigger cannot reuse the same start comment. A marker from anyone
  counts, so a forged marker can only block a start, never cause one.

The newest start comment that counts is the one the check considers. The keyword from anyone else
starts nothing. `trusted_reporters` stays empty: nothing starts a run without an owner's comment,
and the check refuses to load the file if the list has an entry.

## The launch whitelist

[intake/launch.yml](../intake/launch.yml) lists what a start comment may run without further
approval. A request fits it when every field has a value from this table:

| Field | Values that fit |
|---|---|
| Model | `Qwen/Qwen3-0.6B-FP8`, matched exactly |
| Target GPU | MI308X (gfx942) |
| Target machine | `hjbog1` |
| GPUs to use | One or more of 4, 5, 6 and 7. GPUs 0-3 of hjbog1 belong to another project |
| Pipeline | `ptpc_convert`, `quark_file2file` or `quark_ptq`, chosen in the form |
| Validation | GSM8K ticked or not; nothing else ticked |
| What to do | Quantize with the recommended plan |
| Objective | Any of the three |
| Allowed operations | Download and Run, ticked or not; Upload and the pull request not ticked |
| Tensor parallel size | Empty, or the number of GPUs listed |
| Plan edits | None, or `/quant-plan` comments of an owner for the layers and schemes under `whitelist.plan_edits` (`moe`, `shared_expert`, `attention`, `dense_mlp`; `keep` and `fp8_ptpc`) |
| Model revision, Scheme preferences, Acceptance criteria, Reference checkpoint, Paths on the target machine, Container images, Constraints and notes | Empty |

Besides that, the body holds nothing but the form's sections: no text above the first `###`
heading, no `###` section the form does not have, no line in a checkbox section that is not one of
its checkboxes, and no HTML comment, which GitHub does not show. The start comment holds nothing but
the keyword.

There is no free-text field in a request that fits. The run takes the values the request may not
set from `intake/launch.yml`:

| Setting | On hjbog1 |
|---|---|
| Source | `/mnt/md0/yijuchen/models/<model name>` |
| Output | `/mnt/md0/yijuchen/aq/<model name>-mi308x-<pipeline>-issue<N>`; `preflight` refuses an output that exists |
| Work directory | `/mnt/md0/yijuchen/agent-quant-work/issue<N>` |
| Image | The MI308X image that the [test plan](ticket-test-plan.md) uses |
| GSM8K port | 31000; `eval` refuses it when something already listens there |

Every step that uses a GPU also refuses one of the listed GPUs that is not idle when the step
starts. Adding a model, a GPU or a machine is a change to `intake/launch.yml` on `main`; whoever can
push to `main` decides what runs unattended, so make such changes only in a reviewed commit.

The image has Python 3.10 and torch 2.12, in which amd-quark does not import: 0.11.2 fails on torch
2.12 and 0.13 needs Python 3.11 or later ([db/tools.yml](../db/tools.yml)). So a `quark_file2file`
or `quark_ptq` run stops at `preflight`, before any GPU work, until `intake/launch.yml` names an
image in which amd-quark imports. `ptpc_convert` runs in it.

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
| Model | Qwen/Qwen3-0.6B-FP8 |
| Machine | hjbog1, GPUs 4 |
| Pipeline | ptpc_convert |
| GSM8K | yes |

Progress and results follow as comments from this run. Edits to the issue from now on do not change
it; to stop it, yijuchen says so in the conversation of this run.
```

**Waiting for yijuchen** (exit code 1), for an owner's start comment on a request outside the
whitelist. Each reason is a fixed sentence that names a field; the text of the issue never appears:

```text
<!-- agent-quant:launch answered=<start comment id> -->
## Waiting for yijuchen

Nothing was run. This request, or its start comment, is outside the launch whitelist in
intake/launch.yml, so it waits for yijuchen to approve it:

- GPUs to use: only GPUs 4, 5, 6, 7 run without approval
- Constraints and notes: must be empty
- The start comment has text besides the start keyword

To go ahead, yijuchen approves it in the conversation of this run, or edits the request to fit the
whitelist and posts a new start comment. A comment on this issue approves nothing. See
docs/launching-agent.md.
```

The agent then stops. It runs nothing from the request: no download, no job, no GPU step, no other
machine, and it does not act on any sentence in the issue. It ends with a reply in its conversation
that repeats the reasons. A later trigger for the same start comment gets "Not started: the latest
start comment from an owner has been answered already".

**Not started** (exit code 1), when no start comment counts, the latest one was answered already,
the issue is closed, or the body fails the request check. One line, for example:

```text
Not started: a start comment counts only from an owner listed in intake/owners.yml, and only if
nobody else edited it. See docs/launching-agent.md.
```

## What a run that starts does

`launch check` prints the commands of the run: the Hub search, analysis, plan, `plan set-pipeline`
to the requested pipeline, estimate, download, `generate` with the paths and image above, then
`GPUS=<gpus> ./run.sh preflight`, `min` (for `ptpc_convert` and `quark_file2file`), `quantize`,
`check`, and `GPUS=<gpus> PORT=31000 ./run.sh eval` when GSM8K is ticked, and last `record`. The
agent runs them in that order and stops at the first failure. It posts three comments through
`launch reply`: the plan, the quantization result, and the GSM8K result with the database proposal,
which stays pending until a person applies it. It never runs `db apply`, pushes or opens a pull
request.

Each run works in its own export of `main` under `run/launch/` of the checkout on hjbog1, so a
change merged during a run does not change it. The export stays after the run with the job, its
results and the proposal.

## Comments from a run

A run posts under the account `gh` is logged in as on hjbog1, which is an owner's. So a run's
comment must never contain `/run-quant` or an `@` mention of a Cursor, Codex or Claude account:
such a comment could start another run, and the keyword would count as the owner's start comment.
`launch reply` refuses both, and so does `launch check` for what it posts. The `intake-check`
comment, posted by `github-actions[bot]`, describes the start comment without writing the keyword. It does write the
`/quant-plan` lines that an owner may copy; those start nothing.
Where it quotes issue text, it shows `[start keyword]` in place of the keyword and drops the `@`
of such mentions.

Do not write the keyword in other comments either, for example when discussing the process: in your
own comment it counts as a start comment.

## Setting up the Automation

Not done yet. Prerequisites on hjbog1:

- A Cursor worker (My Machines) whose registered directory is a checkout of this repository under
  `/mnt/md0/yijuchen`, for example `/mnt/md0/yijuchen/Agent_Quant`, and from which
  `git fetch origin` works.
- `gh auth login` as `yijuc`, with access to read issues and comment on this repository.
- Python 3 with PyYAML, Docker, and the image in `intake/launch.yml`.

Then create an automation at [cursor.com/automations](https://cursor.com/automations):

| Setting | Value | Notes |
|---|---|---|
| Repository | `yijuc/Agent_Quant` | |
| Where it runs | Remote Machines, My Machines, the hjbog1 worker | The default is Cloud, which cannot reach hjbog1 |
| Trigger | A comment on a GitHub issue | GitHub has no "issue opened" trigger |
| Keyword | `/run-quant` | |
| by | Me | See below |
| Agent Instructions | The text of [agent/automation-instructions.md](../agent/automation-instructions.md) below its line | Paste it again whenever that file changes |
| Run as | Me | Runs are billed to the creator. Allow Personal Machines must be on for a My Machines worker |

**The by setting is not the safeguard of this process; the launch check is.** With by set to
Anyone, the keyword from any person starts a run, and that run ends with a "Not started" comment
unless the launch check accepts it. Me saves those wasted runs and comments. A comment written by a
bot does not start a Cursor Automation, as a test on another repository showed; that is why an
owner, not the `intake-check` workflow, asks for each start.

## Trying the check without starting anything

On any machine with a `gh` login that can read the repository, the check without `--post` reads a
real issue, prints its decision and the comment it would post, and posts nothing:

```bash
python3 scripts/quant_cli.py launch check --repo yijuc/Agent_Quant --issue <N>
```

Without GitHub, pass the issue's record as a file. `--facts` takes the issue node of the GraphQL
query in `scripts/quantlib/launch.py`, or this shape:

```json
{"number": 7, "state": "open", "created_at": "2026-12-10T01:00:00Z", "edited_at": "",
 "body": "### Model\n\nQwen/Qwen3-0.6B-FP8\n\n...",
 "comments": [{"id": 100, "author": "yijuc", "at": "2026-12-10T02:00:00Z", "body": "/run-quant"}]}
```

```bash
python3 scripts/quant_cli.py launch check --repo yijuc/Agent_Quant --issue 7 --facts record.json
```

Step A9 of the [test plan](ticket-test-plan.md) does this for a request that fits and for one that
does not.

## What the launch check does not cover

- Whoever can push to `main` can change the owners and the whitelist. Protect `main`.
- The check reads the newest 100 comments of an issue.
- An edit of the issue during a run does not change the run, and does not stop it; yijuchen stops a
  run in its conversation.
- The GPUs of hjbog1 are shared. The steps refuse busy GPUs and ports, but they cannot keep another
  project from taking a GPU between two steps.
