# Launching an evaluation

## The two request shapes

* **Short form** (people). `.github/ISSUE_TEMPLATE/eval.yml`, generated from `intake/schema.yml`: Model, Checkpoint (empty =
  the source model), Target machine (only machines with run settings in `infra/hosts.yml`), Benchmark. Revision, image, TP,
  GPUs, questions (200), shots (5), parallel and max new tokens come from `intake/defaults.yml`. Agent_Eval owns that file.
* **`aeval-request` block** (Agent_Quant). The full request, appended to the end of the issue Quant files here
  (`intake/templates/aeval-request.md`): `version`, `requested_by` (repo, issue, plan id, plan hash), `subject` (kind, model,
  revision, checkpoint path on the target machine, `manifest_sha256`), `target` (machine, device), `benchmarks`, `eval_image`,
  `callback`, and optional `settings` overriding the defaults. The block wins; the form's answers only fill what it leaves out.

`intake check` refuses what does not hold: the version, a machine without run settings, a checkpoint outside the machine's
`source_dirs`, a benchmark not in the list, an image that is not one of the machine's `eval_images`, GPUs outside `gpus`.

## Who starts a run

`launch check` (`intake/launch.yml`, `intake/owners.yml`) decides from the record GitHub keeps: who wrote each comment, who last
edited it, and when.

| Request | Starts when |
|---|---|
| Any | an owner comments exactly `/run-eval plan <issue>-<n>` after that plan comment, and the plan still rebuilds to its hash (database and issue body unchanged) |
| Agent_Quant block | `requested_by.plan_hash` equals the hash in the Quant plan comment of `requested_by.plan` (a comment of github-actions[bot] on the Quant issue), an owner started that plan there (`/run-quant plan <issue>-<n>` after the plan comment), and the model, machine, benchmark and question count are on the whitelist |
| Human-filed issue, or a Quant request outside the whitelist | waits for the approver (`approver` in `intake/launch.yml`) |

## The job

`python3 scripts/eval_cli.py intake generate --event event.json` (or `--body issue.md --number N`) writes `run/<job>/`:
`job.yml`, `plan.yml`, `env.sh` and `run.sh`. Steps: `preflight`, `eval`, `eval-source` (only when no stored baseline has the
fingerprint), `record`. `./run.sh all` holds the GPU lock once for `eval` and `eval-source`.

## GPU lock

`gpu/aq-gpu-lock` (standard library, Python 3.6) on each machine: a ticket in `queue/` (FIFO), then `flock` on `gpu<N>.lock`
for each needed GPU in ascending order. The lock goes with the process; stale tickets (dead process, older than 12 hours) are
removed by the next waiter. `preflight` compares the tool's sha256 with the one `env.sh` records. The idle check of
`gpu/common.sh` stays: the lock orders our jobs, it cannot see other projects. `eval_cli.py lock status --dir DIR` lists holders
and the queue.

## Results

`record` proposes the eval (and the source model's baseline); a person applies it with `db apply`. Once applied, a workflow
may post the `aeval-result` comment on the callback issue (`eval_id`, the commit that holds the record, `record_sha256`,
`status`); the comment is the only thing Agent_Eval writes to Agent_Quant.
