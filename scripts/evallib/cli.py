"""The command line: `python3 scripts/eval_cli.py <command>`. Every command that reads an issue reads it from a file."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import baseline as bl
from . import db as dbm
from . import evalcompare, evalplan, generate, hosts as hostmod, intake, launch, legacy, planrecord, proposals, record, yamlio
from .common import REPO_ROOT, EvalError

LOCK = REPO_ROOT / "gpu" / "aq-gpu-lock"


def _issue_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--event", help="the GitHub issue event payload (or an issue object) as a JSON file")
    p.add_argument("--body", help="the issue body as a text file (with --title, --number, --author)")
    p.add_argument("--title", default="[eval] ")
    p.add_argument("--number", type=int, default=0)
    p.add_argument("--author", default="")
    p.add_argument("--revisions", help="a YAML map of `owner/name[@revision]` to commit, for a run without the Hub")
    p.add_argument("--offline", action="store_true", help="never ask the Hub for a commit")


def _load_issue(args) -> dict:
    if args.event:
        return intake.issue_from_event(Path(args.event))
    if args.body:
        return {"number": args.number, "title": args.title, "author": args.author,
                "body": Path(args.body).read_text(encoding="utf-8")}
    raise EvalError("give the issue as --event FILE or --body FILE")


def _plan_of(args, root: Path):
    """(issue, request, plan, info, database, hosts) of an issue file, or raises with what is wrong with the request."""
    issue = _load_issue(args)
    hosts = hostmod.load(root)
    database = dbm.load(root)
    req, problems, info = intake.request(issue, root, hosts)
    if req is None or problems:
        raise EvalError("the request is not valid: " + "; ".join(problems))
    known = (yamlio.load(args.revisions) or {}) if args.revisions else {}
    revision = evalplan.resolve_revision(req["model"], req.get("revision") or None, known, args.offline)
    plan = evalplan.build(req, database, hosts, revision,
                          revision_of=lambda hf, rev: evalplan.resolve_revision(hf, rev, known, args.offline))
    return issue, req, plan, info, database, hosts


def cmd_db_check(args) -> int:
    database = dbm.load(args.root)
    hosts = hostmod.load(args.root)
    problems = dbm.check(args.root)
    problems += [dbm.Problem(hostmod.HOSTS_PATH, m) for m in hostmod.problems(hosts, database)]
    problems += [dbm.Problem(launch.LAUNCH_PATH, m) for m in launch.settings_problems(launch.load_settings(args.root), hosts)]
    problems += [dbm.Problem(intake.DEFAULTS_PATH, m) for m in intake.defaults_problems(intake.load_defaults(args.root))]
    launch.load_owners(args.root)
    for p in problems:
        print(f"error: {p}")
    if problems:
        print(f"{len(problems)} problem(s)")
        return 1
    counts = {k: len(v) for k, v in database.records.items()}
    print("db check: ok (" + ", ".join(f"{n} {k}" for k, n in counts.items()) + ")")
    return 0


def cmd_db_apply(args) -> int:
    ok, lines = proposals.apply(Path(args.proposal), args.confirm, args.by, args.root)
    print("\n".join(lines))
    return 0 if ok else 1


def cmd_intake_generate(args) -> int:
    if not (args.event or args.body):
        if args.check:
            old = intake.stale(args.root)
            if old:
                print("out of date: " + ", ".join(old) + "; run `python3 scripts/eval_cli.py intake generate`")
                return 1
            print("intake generate --check: the generated files are up to date")
            return 0
        changed = intake.write_all(args.root)
        print("wrote " + ", ".join(changed) if changed else "the generated files are up to date")
        return 0
    issue, req, plan, info, database, hosts = _plan_of(args, args.root)
    print(f"request: {info['shape']} request of issue #{issue['number']}: {req['model']} "
          f"{'(checkpoint ' + req['checkpoint'] + ')' if req['checkpoint'] else '(source model)'} on {req['machine']}, "
          f"{', '.join(req['benchmarks'])}")
    for line in evalplan.report(plan):
        print(line)
    if evalplan.nothing_to_run(plan):
        print("no job: nothing to run")
        return 0
    out = Path(args.out or f"run/{evalplan.job_name(plan, issue['number'])}")
    job = generate.generate(plan, hosts, out, issue=issue["number"], plan_id=args.plan_id, trigger=args.trigger, request=req,
                            force=args.force)
    print(f"job {job['name']} written to {out}: steps {', '.join(job['steps'])}; plan hash {job['plan_hash']}")
    return 0


def cmd_intake_check(args) -> int:
    root = args.root
    issue = _load_issue(args)
    req, problems, info = intake.request(issue, root)
    lines = []
    if req is None or problems:
        lines = ["### Request check", ""] + [f"- {p}" for p in problems]
        _emit(lines, args.summary)
        return 1
    _, _, plan, _, _, _ = _plan_of(args, root)
    lines = ["### Request check", "", f"A valid {info['shape']} request.", ""] + evalplan.report(plan) + \
        ["", f"Plan hash `{planrecord.plan_hash(plan)}`."]
    _emit(lines, args.summary)
    return 0


def _emit(lines: list[str], summary: str | None) -> None:
    print("\n".join(lines))
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def _eval_facts(args, issue: dict) -> dict:
    """The Eval issue's comments: from a file, from GitHub with --live and --repo, or none."""
    if args.facts:
        facts = launch.load_facts(Path(args.facts))
    elif getattr(args, "live", False) and getattr(args, "repo", None):
        facts = launch.fetch_facts(args.repo, issue["number"])
    else:
        facts = {"comments": []}
    return {**facts, "number": issue["number"], "body": issue["body"]}


def cmd_intake_comment(args) -> int:
    """The comments the intake-check workflow posts: the check comment, and a plan comment for a new plan."""
    root = args.root
    issue = _load_issue(args)
    facts = _eval_facts(args, issue)
    req, problems, info = intake.request(issue, root)
    if req is None or problems:
        body = "\n".join(["### Request check", ""] + [f"- {p}" for p in problems]) + "\n"
        Path(args.out).write_text(json.dumps({"body": body}), encoding="utf-8")
        return 1
    _, _, plan, _, _, _ = _plan_of(args, root)
    found = planrecord.records(facts)
    digest, body_digest = planrecord.plan_hash(plan), planrecord.body_hash(issue["body"])
    latest = planrecord.latest(found)
    check = "\n".join(["### Request check", "", f"A valid {info['shape']} request.", "", *evalplan.report(plan), ""]) + "\n"
    if latest and latest["hash"] == digest and latest["body"] == body_digest:
        check += f"The newest plan is **{latest['id']}**.\n"
    else:
        pid = planrecord.next_id(found, issue["number"])
        rec = {"id": pid, "seq": int(pid.split("-")[1]), "hash": digest, "body": body_digest}
        Path(args.plan_out).write_text(json.dumps({"body": evalplan.render(rec, plan)}), encoding="utf-8")
        check += f"This check posted plan **{pid}** as a comment of its own.\n"
    Path(args.out).write_text(json.dumps({"body": check}), encoding="utf-8")
    return 0


def cmd_launch_check(args) -> int:
    root = args.root
    settings, hosts, owners = launch.load_settings(root), hostmod.load(root), launch.load_owners(root)
    issue, req, plan, _, _, _ = _plan_of(args, root)
    facts = _eval_facts(args, issue)
    quant = None
    if req["origin"] == "quant":
        by = req["requested_by"]
        if args.quant_facts:
            quant = launch.load_facts(Path(args.quant_facts))
        elif args.live:
            quant = launch.fetch_facts(by["repo"], by["issue"])
    decision = launch.decide(issue, facts, req, plan, settings, hosts, owners, quant)
    if args.json:
        print(json.dumps(decision, sort_keys=True, indent=2))
    else:
        print("\n".join(launch.summary(decision)))
    if args.out:
        Path(args.out).write_text(json.dumps(decision, sort_keys=True), encoding="utf-8")
    return 0


def cmd_launch_machines(args) -> int:
    print("\n".join(launch.machines_lines(hostmod.load(args.root), launch.load_settings(args.root),
                                          launch.load_addresses(args.root))))
    return 0


def cmd_compare(args) -> int:
    database = dbm.load(args.root)
    found = evalcompare.compare(Path(args.job), database, args.benchmark)
    print("\n".join(evalcompare.lines(found, Path(args.job))))
    return 0


def cmd_record(args) -> int:
    database = dbm.load(args.root)
    result = record.record(Path(args.job), database, args.proposal_id, args.root)
    print("\n".join(proposals.summarize(result["proposal"])))
    print(f"wrote {result['path']}")
    return 0


def cmd_lock_status(args) -> int:
    cmd = [sys.executable, str(LOCK), "--dir", args.dir, "status"] + (["--json"] if args.json else [])
    return subprocess.call(cmd)


def cmd_legacy(args) -> int:
    written = legacy.import_all(Path(args.source), args.root)
    print("\n".join(f"wrote {p}" for p in written))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval_cli.py", description="Agent_Eval: accuracy evaluations as issues.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    top = parser.add_subparsers(dest="cmd", required=True)

    db = top.add_parser("db").add_subparsers(dest="sub", required=True)
    db.add_parser("check").set_defaults(func=cmd_db_check)
    p = db.add_parser("apply")
    p.add_argument("--proposal", required=True)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--by")
    p.set_defaults(func=cmd_db_apply)

    it = top.add_parser("intake").add_subparsers(dest="sub", required=True)
    p = it.add_parser("generate", help="regenerate the issue form, or turn an issue into an eval job")
    p.add_argument("--check", action="store_true", help="only check that the generated files are up to date")
    _issue_args(p)
    p.add_argument("--out", help="the job directory (default run/<job name>)")
    p.add_argument("--plan-id")
    p.add_argument("--trigger")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_intake_generate)
    p = it.add_parser("check")
    _issue_args(p)
    p.add_argument("--summary")
    p.set_defaults(func=cmd_intake_check)
    p = it.add_parser("comment")
    _issue_args(p)
    p.add_argument("--facts")
    p.add_argument("--repo", help="owner/name of this repository, to read the issue's comments with --live")
    p.add_argument("--live", action="store_true", help="read comments with gh (needs GH_TOKEN)")
    p.add_argument("--out", required=True)
    p.add_argument("--plan-out", required=True)
    p.set_defaults(func=cmd_intake_comment)

    la = top.add_parser("launch").add_subparsers(dest="sub", required=True)
    p = la.add_parser("check")
    _issue_args(p)
    p.add_argument("--facts", help="the Eval issue's record (comments) as a JSON file")
    p.add_argument("--repo", help="owner/name of this repository, to read the issue's comments with --live")
    p.add_argument("--quant-facts", help="the Quant issue's record as a JSON file")
    p.add_argument("--live", action="store_true", help="read the Quant issue with gh (needs GH_TOKEN)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(func=cmd_launch_check)
    la.add_parser("machines").set_defaults(func=cmd_launch_machines)

    ev = top.add_parser("eval").add_subparsers(dest="sub", required=True)
    p = ev.add_parser("compare")
    p.add_argument("job")
    p.add_argument("--benchmark", default="gsm8k")
    p.set_defaults(func=cmd_compare)

    p = top.add_parser("record")
    p.add_argument("job")
    p.add_argument("--proposal-id")
    p.set_defaults(func=cmd_record)

    lk = top.add_parser("lock").add_subparsers(dest="sub", required=True)
    p = lk.add_parser("status")
    p.add_argument("--dir", default="/mnt/md0/yijuchen/agent-locks")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_lock_status)

    lg = top.add_parser("legacy").add_subparsers(dest="sub", required=True)
    p = lg.add_parser("import", help="import the dsv41 and kimi scores of Agent_Quant's result records as legacy evals")
    p.add_argument("--source", required=True, help="a directory with Agent_Quant's db/results/*.yml")
    p.set_defaults(func=cmd_legacy)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
