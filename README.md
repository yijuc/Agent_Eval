# Agent_Eval

Accuracy evaluations as issues. One issue is one evaluation: a model or a checkpoint is served with sglang on one of our GPU
machines and scored on a benchmark (GSM8K first; HLE and MMMU-Pro later), and every question's result is kept. The scores in
`db/` are the only source of accuracy numbers; [Agent_Quant](https://github.com/yijuc/Agent_Quant) keeps references to them,
not scores. The design is in [docs/design-zh.md](docs/design-zh.md); this repository is its first step.

The history of `scripts/evallib/baseline.py`, `evalcompare.py`, `gpu/eval_bench.py`, `gpu/run_gsm8k.sh` and the rest of the
accuracy-baseline code comes from Agent_Quant's branch `cursor/accuracy-baselines-fe9d` (e354b34), imported with
`git filter-repo`.

## How a request becomes a run

1. A person files the short issue form (`.github/ISSUE_TEMPLATE/eval.yml`: model, checkpoint, target machine, benchmark; the
   rest comes from `intake/defaults.yml`), or Agent_Quant files an issue with an `aeval-request` block (the full request,
   `intake/templates/aeval-request.md`).
2. The `intake-check` workflow checks the request and posts the evaluation plan as a comment: the baseline it will compare
   with (or why none matches), the plan hash and the start comment.
3. A run starts only when an owner comments `/run-eval plan <issue>-<n>`, or, for an Agent_Quant request, when an owner already
   started that plan on the Quant issue and its plan hash matches (`launch check`, `intake/launch.yml`). Everything else waits
   for the approver.
4. `intake generate` turns the issue into an eval job (`job.yml`, `env.sh`, `run.sh`); the job runs `preflight`, `eval`,
   `eval-source` (only when no stored baseline matches) and `record`, holding the GPU lock (`gpu/aq-gpu-lock`).
5. `record` writes a proposal; a person applies it (`db apply`). Nothing writes to `db/` otherwise.

```bash
python3 scripts/eval_cli.py intake generate --check          # the generated forms are up to date
python3 scripts/eval_cli.py intake generate --body issue.md --number 7 --out run/job   # an issue -> an eval job
python3 scripts/eval_cli.py launch check --event event.json --facts comments.json      # start, or wait for the approver
python3 scripts/eval_cli.py db check
python3 -m unittest discover
```

Machines: `infra/hosts.yml` (no addresses; `.aq-hosts.yml` is untracked). Docs: [docs/launching-agent.md](docs/launching-agent.md),
[docs/database.md](docs/database.md).
