"""The accuracy-test-only request: its form fields, its evaluation-only commands and plan record, and the launch check
that starts it like a quantization request, with the same owners, whitelist and machine checks, and no quantize step."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from quantlib import analyze, db, evalplan, intake, launch, planrecord, yamlio
from quantlib import baseline as bl
from tests import synthetic
from tests.helpers import ScratchRepo, run_cli
from tests.test_intake import ALLOWED, UPLOAD_REPO
from tests.test_launch import CREATED, FAKE_GH, HJBOG2_IMAGE, Fixture, comment

GSM8K = "- [X] GSM8K (first 200 test questions, 5 shots)"
NO_VALIDATION = "- [ ] GSM8K on the quantized checkpoint\n- [ ] Check that the sglang and aiter checkouts can serve it"
CHECKPOINT = "/mnt/md0/yijuchen/models/Qwen3-0.6B-PTPC"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DOWNLOAD_ONLY_RUN = ("- [ ] Download the source model to the target machine\n"
                     "- [X] Run quantization and evaluation jobs on the target machine's GPUs\n"
                     "- [ ] Upload the quantized checkpoint to HuggingFace\n"
                     "- [ ] Open a pull request that proposes the database result")


def accuracy_body(**overrides) -> str:
    """An accuracy test request for hjbog2 as GitHub renders it, in the form's order; a None value drops the section."""
    sections = {"Model": "Qwen/Qwen3-0.6B", "Model revision": "_No response_", "Target GPU": "MI308X (gfx942)",
                "Tensor parallel size": "_No response_", "Deployment goal": "_No response_",
                "What to do": "Test accuracy only (no quantization)", "Scheme preferences": "_No response_",
                "Acceptance criteria": "_No response_", "Validation": NO_VALIDATION, "Accuracy test benchmarks": GSM8K,
                "Target machine": "hjbog2", "Assign GPU indices to use": "_No response_",
                "Model source path": "_No response_", "Model output path": "_No response_", "Checkpoint to test": CHECKPOINT,
                "Quantization image": "_No response_", "GSM8K / eval image": "_No response_", "Allowed operations": ALLOWED,
                UPLOAD_REPO: "_No response_", "Constraints and notes": "_No response_"}
    sections.update(overrides)
    return "\n\n".join(f"### {k}\n\n{v}" for k, v in sections.items() if v is not None) + "\n"


def eval_plan_comment(digest: str, seq: int = 1) -> dict:
    marker = planrecord.marker({"id": f"7-{seq}", "hash": digest, "body": "0" * 12, "db": "1" * 40, "revision": REVISION})
    return {"id": 90 + seq, "author": planrecord.BOT, "bot": True, "editor": "", "at": "2026-12-10T01:30:00Z",
            "body": f"{marker}\n## Accuracy test plan 7-{seq}\n"}


class AccuracyIntakeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = intake.load_schema()
        cls.database = db.load()

    def check(self, **overrides) -> tuple[dict, list[str]]:
        return intake.check(accuracy_body(**overrides), self.schema)

    def test_an_accuracy_test_needs_a_benchmark_and_no_deployment_goal(self):
        values, problems = self.check()
        self.assertEqual(problems, [])
        req = intake.request(values, self.database)
        self.assertEqual((req["action"], req["benchmarks"], req["checkpoint"], req["objective"]),
                         ("accuracy", ["gsm8k"], CHECKPOINT, None))
        for overrides in ({"Accuracy test benchmarks": "- [ ] GSM8K (first 200 test questions, 5 shots)"},
                          {"Accuracy test benchmarks": None}):
            self.assertEqual(self.check(**overrides)[1], [
                'Accuracy test benchmarks: required when What to do is "Test accuracy only (no quantization)". Tick at '
                'least one benchmark with "- [x] option" when What to do is "Test accuracy only (no quantization)"'])
        [problem] = self.check(**{"What to do": "Recommend a plan and wait for review"})[1]
        self.assertTrue(problem.startswith('Deployment goal: required when What to do is "Recommend a plan and wait for '
                                           'review".'), problem)
        [problem] = self.check(**{"Checkpoint to test": "models/../x"})[1]
        self.assertTrue(problem.startswith("Checkpoint to test: One HuggingFace id (owner/name, optionally @revision) or "
                                           "one absolute path"), problem)
        self.assertEqual(self.check(**{"Checkpoint to test": "Qwen/Qwen3-0.6B-FP8@main"})[1], [])

    def test_the_commands_score_the_checkpoint_and_quantize_nothing(self):
        values, _ = self.check()
        steps = intake.commands(intake.request(values, self.database))
        commands = [s["command"] for s in steps]
        self.assertEqual(commands[0], "python3 scripts/quant_cli.py eval plan --model Qwen/Qwen3-0.6B --device mi308x "
                                      f"--checkpoint {CHECKPOINT} --benchmarks gsm8k --out "
                                      "run/plans/qwen-qwen3-0.6b-mi308x-accuracy.yml")
        self.assertIn(f"python3 scripts/quant_cli.py generate run/plans/qwen-qwen3-0.6b-mi308x-accuracy.yml --model-path "
                      f"/mnt/md0/Qwen3-0.6B --output-path {CHECKPOINT} --job-dir run/qwen-qwen3-0.6b-mi308x-accuracy", commands)
        self.assertEqual([c for c in commands if c.startswith("./run.sh")], ["./run.sh preflight", "./run.sh eval",
                                                                             "./run.sh eval-source"])
        self.assertEqual(commands[-1], "python3 scripts/quant_cli.py record run/qwen-qwen3-0.6b-mi308x-accuracy")
        self.assertFalse([c for c in commands if "quantize" in c or "recommend" in c or "analyze" in c], commands)
        notes = {s["command"]: s.get("note") for s in steps}
        self.assertEqual(notes["./run.sh eval-source"], "only when the plan runs the source model")

        values, _ = self.check(**{"Checkpoint to test": "Qwen/Qwen3-0.6B-FP8@main"})
        commands = [s["command"] for s in intake.commands(intake.request(values, self.database))]
        self.assertIn("hf download Qwen/Qwen3-0.6B-FP8 --revision main --local-dir /mnt/md0/Qwen3-0.6B-FP8", commands)
        values, _ = self.check(**{"Checkpoint to test": "_No response_"})
        commands = [s["command"] for s in intake.commands(intake.request(values, self.database))]
        self.assertIn("--model-path /mnt/md0/Qwen3-0.6B --output-path /mnt/md0/Qwen3-0.6B --job-dir", " ".join(commands),
                      "a test of the source model serves the source model")
        self.assertNotIn("./run.sh eval-source", commands)


class AccuracyLaunchTest(Fixture):
    def plan(self, database=None, **req) -> dict:
        request = {"model": "Qwen/Qwen3-0.6B", "device": "mi308x", "arch": "gfx942", "benchmarks": ["gsm8k"],
                   "checkpoint": CHECKPOINT, **req}
        return evalplan.build(request, database or self.database, REVISION, 1503264768, HJBOG2_IMAGE)

    def record(self, plan: dict, text: str | None = None, comments: list[dict] | None = None) -> dict:
        digest = planrecord.plan_hash(plan)
        return {"number": 7, "state": "open", "body": accuracy_body() if text is None else text, "created_at": CREATED,
                "edited_at": "", "comments": [eval_plan_comment(digest)] + ([comment(0)] if comments is None else comments)}

    def decide_plan(self, plan: dict, record: dict | None = None, here: str | None = "hjbog2") -> dict:
        def verify(rec: dict, req: dict) -> dict:
            return {"hash": rec["hash"], "current_hash": rec["hash"], "plan": plan, "tp": plan["target"]["tp"], "db_note": None}
        return launch.decide(record or self.record(plan), self.owners, self.settings, self.schema, self.database, verify, here)

    def test_an_owner_starts_the_accuracy_test_on_the_named_machine(self):
        plan = self.plan()
        decision = self.decide_plan(plan)
        self.assertEqual(decision["outcome"], "start", decision["reasons"])
        req = decision["request"]
        self.assertEqual((req["action"], req["plan_id"], req["eval_image"], req["plan_tp"], req["checkpoint"]),
                         ("accuracy", "7-1", HJBOG2_IMAGE, 1, CHECKPOINT))
        self.assertEqual(req["plan_runs"], {"test": True, "source": True})
        line = launch.summary(decision, self.settings)[0]
        self.assertTrue(line.startswith(f"Start: plan 7-1 (hash {planrecord.plan_hash(plan)}), accuracy test of {CHECKPOINT} "
                                        "on hjbog2 idle GPUs among 0, 1, 2, 3, 4, 5, 6, 7, TP 1, benchmarks gsm8k, source "
                                        "model run: once, no baseline matched; no quantization;"), line)
        commands = [s["command"] for s in intake.commands(req)]
        self.assertEqual(commands[0], "python3 scripts/quant_cli.py plan hash run/plans/qwen-qwen3-0.6b-mi308x-accuracy-issue7.yml "
                                      f"--expect {planrecord.plan_hash(plan)}")
        self.assertIn("GPUS_ALLOWED=0,1,2,3,4,5,6,7 TP=1 PORT=31000 ./run.sh eval-source", commands)
        self.assertFalse([c for c in commands if "quantize" in c], commands)
        self.assertIn("| Accuracy test | /mnt/md0/yijuchen/models/Qwen3-0.6B-PTPC; gsm8k |", launch.render(decision, self.settings))

        elsewhere = self.decide_plan(plan, here="hjbog1")
        self.assertEqual(elsewhere["outcome"], "none")
        self.assertIn("hjbog2", "; ".join(elsewhere["reasons"]))

    def test_the_whitelist_holds_an_accuracy_test_to_its_fields(self):
        plan = self.plan()
        for overrides, reason in (
                ({"Model output path": "/mnt/md0/yijuchen/aq/out"}, "Model output path: must be empty for an accuracy test"),
                ({"Quantization image": HJBOG2_IMAGE}, "Quantization image: must be empty for an accuracy test"),
                ({"Checkpoint to test": "Qwen/Qwen3-0.6B-FP8", "Allowed operations": DOWNLOAD_ONLY_RUN},
                 "Checkpoint to test: a HuggingFace checkpoint is downloaded, but"),
                ({"Checkpoint to test": "/home/yijuchen/ckpt"}, "Checkpoint to test: hjbog2 allows only paths under")):
            with self.subTest(overrides):
                decision = self.decide_plan(plan, self.record(plan, accuracy_body(**overrides)))
                self.assertEqual(decision["outcome"], "wait", decision["reasons"])
                self.assertIn(reason, "; ".join(decision["reasons"]))
        settings = json.loads(json.dumps(self.settings))
        settings["whitelist"]["benchmarks"] = []
        decision = launch.decide(self.record(plan), self.owners, settings, self.schema, self.database,
                                 lambda rec, req: {"hash": rec["hash"], "current_hash": rec["hash"], "plan": plan, "tp": 1,
                                                   "db_note": None}, "hjbog2")
        self.assertEqual(decision["outcome"], "wait")
        self.assertIn("Accuracy test benchmarks: only these may be ticked", "; ".join(decision["reasons"]))
        decision = self.decide_plan(plan, self.record(plan, comments=[comment(0, author="octocat")]))
        self.assertEqual(decision["outcome"], "none")


class NothingToRunTest(ScratchRepo):
    def test_a_test_of_the_source_model_with_its_baseline_stored_has_nothing_to_run(self):
        database = db.load(self.root)
        fp = bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", REVISION, "gfx942", "e4m3fnuz", HJBOG2_IMAGE, "0.5.6")
        rows = [{"id": f"test-{i:04d}", "correct": i % 2 == 0, "score": float(i % 2 == 0), "truncated": False} for i in range(4)]
        record, data = bl.new_record(fp, {"rows": rows}, "2026-12-20", "2026-12-20",
                                     {"id": "test-run", "kind": "measurement", "ref": "a test", "date": "2026-12-20"},
                                     {"device": "mi308x", "tp": 1})
        self.write_yaml(f"db/baselines/{record['id']}.yml", record)
        (self.root / "db" / "baselines" / record["items"]["file"]).write_bytes(data)
        database = db.load(self.root)
        req = {"model": "Qwen/Qwen3-0.6B", "device": "mi308x", "arch": "gfx942", "benchmarks": ["gsm8k"], "checkpoint": None}
        plan = evalplan.build(req, database, REVISION, 1503264768, HJBOG2_IMAGE)
        self.assertEqual((plan["run"], plan["records"], plan["benchmarks"][0]["baseline"]),
                         ({"test": False, "source": False}, "baseline", record["id"]))
        self.assertIn("Nothing to run: the database has the baseline of the source model", "\n".join(evalplan.report(plan)))
        ptpc = evalplan.build({**req, "checkpoint": CHECKPOINT}, database, REVISION, 1503264768, HJBOG2_IMAGE)
        self.assertEqual(ptpc["run"], {"test": True, "source": False}, "the stored baseline stands in for the source run")
        other = evalplan.build({**req, "checkpoint": CHECKPOINT}, database, REVISION, 1503264768, "rocm/sgl-dev:other")
        self.assertEqual(other["run"], {"test": True, "source": True})
        self.assertEqual([d["field"] for d in other["benchmarks"][0]["differs"]], ["serving.image"])
        self.assertIn(f"Why baseline `{record['id']}` does not match for GSM8K:\n- `serving.image`: baseline "
                      f"`{HJBOG2_IMAGE}`, this run `rocm/sgl-dev:other`", "\n".join(evalplan.report(other)))


@unittest.skipIf(planrecord.db_commit() == "unknown", "the plan records the git commit of db/")
class AccuracyCliTest(unittest.TestCase):
    def setUp(self):
        for patcher in (mock.patch.dict(os.environ, {"AQ_MACHINE": "hjbog2"}),
                        mock.patch("quantlib.launch.host_machine", return_value="hjbog2")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        gh = self.tmp / "bin" / "gh"
        gh.parent.mkdir()
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        self.log = self.tmp / "gh.log"
        env = mock.patch.dict(os.environ, {"PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
                                           "FAKE_GH_LOG": str(self.log), "FAKE_GH_GRAPHQL": str(self.tmp / "graphql.json")})
        env.start()
        self.addCleanup(env.stop)
        config, tensors = synthetic.qwen3_block_fp8(layers=2)
        self.analysis = self.tmp / "analysis.json"
        self.analysis.write_text(json.dumps(analyze.analyze(config, tensors, model_id="Qwen/Qwen3-0.6B", revision=REVISION)))

    def test_the_plan_record_and_the_launch_check_make_an_evaluation_only_job(self):
        (self.tmp / "body.md").write_text(accuracy_body())
        issue = {"number": 7, "state": "open", "body": accuracy_body(), "created_at": CREATED, "edited_at": "", "comments": []}
        (self.tmp / "issue.json").write_text(json.dumps(issue))
        code, out, err = run_cli("intake", "comment", "--body-file", str(self.tmp / "body.md"), "--analysis",
                                 str(self.analysis), "--facts", str(self.tmp / "issue.json"), "--plan-out",
                                 str(self.tmp / "plan-comment.json"))
        self.assertEqual(code, 0, err)
        self.assertIn("### Accuracy test", out)
        self.assertIn("Launch whitelist: this request fits intake/launch.yml", out)
        posted = json.loads((self.tmp / "plan-comment.json").read_text())["body"]
        self.assertIn("## Accuracy test plan 7-1", posted)
        self.assertIn("`/run-quant plan 7-1`", posted)
        [made] = planrecord.records({**issue, "comments": [{"id": 91, "author": planrecord.BOT, "bot": True, "editor": "",
                                                           "at": "2026-12-10T01:30:00Z", "body": posted}]})
        issue["comments"] = [{"id": 91, "author": planrecord.BOT, "bot": True, "editor": "", "at": "2026-12-10T01:30:00Z",
                              "body": posted}, comment(0)]
        (self.tmp / "facts.json").write_text(json.dumps(issue))
        plan_out = self.tmp / "plan.yml"
        code, out, _ = run_cli("launch", "check", "--repo", "yijuc/Agent_Quant", "--issue", "7", "--facts",
                               str(self.tmp / "facts.json"), "--analysis", str(self.analysis), "--plan-out", str(plan_out))
        self.assertEqual(code, 0, out)
        self.assertTrue(out.startswith(f"Start: plan 7-1 (hash {made['hash']}), accuracy test of {CHECKPOINT} on hjbog2 "), out)
        self.assertIn("no quantization; start comment 100 by yijuc.", out.splitlines()[0])
        self.assertNotIn("quantize", "\n".join(line for line in out.splitlines() if line.startswith("  [")))
        self.assertEqual(yamlio.load(plan_out)["kind"], "eval")
        self.assertFalse(self.log.exists(), "a dry run calls no gh")

        job = self.tmp / "job"
        code, out, err = run_cli("generate", str(plan_out), "--model-path", "/dev/shm/models/Qwen3-0.6B", "--output-path",
                                 CHECKPOINT, "--job-dir", str(job), "--eval-image", HJBOG2_IMAGE)
        self.assertEqual(code, 0, err)
        self.assertIn("steps: preflight eval eval-source (no quantize step: an accuracy test serves the checkpoint as it is)", out)
        run_sh = (job / "run.sh").read_text()
        self.assertNotIn("  quantize)", run_sh)
        self.assertIn('"all" runs: preflight eval eval-source.', run_sh)
        self.assertEqual(yamlio.load(job / "job.yml")["kind"], "eval")
        self.assertIn('SOURCE_EVAL="${SOURCE_EVAL:-1}"', (job / "env.sh").read_text())


if __name__ == "__main__":
    unittest.main()
