"""The issue forms, the two shapes of request (short form, aeval-request block) and the job `intake generate` makes."""

import json
import tempfile
import unittest
from pathlib import Path

from evallib import baseline as bl
from evallib import evalplan, generate, intake, yamlio
from evallib import hosts as hostmod
from evallib import db as dbm
from evallib.common import REPO_ROOT
from tests.helpers import ScratchRepo, run_cli

REVISION = "e5be08033360965ceca7b0ffd72d521a51331ce0"
CHECKPOINT = "/mnt/md0/yijuchen/aq/Qwen3-0.6B-mi308x-quark_ptq-issue42"

FORM = """### Model

Qwen/Qwen3-0.6B

### Checkpoint

{checkpoint}

### Target machine

hjbog2

### Benchmark

gsm8k
"""

BLOCK = """Asking for the GSM8K score.

### Machine-readable request
```aeval-request
version: 1
requested_by: {{repo: yijuc/Agent_Quant, issue: 42, plan: 42-2, plan_hash: 5f3a9c1e2b7d}}
subject:
  kind: {kind}
  model: Qwen/Qwen3-0.6B
  model_revision: {rev}
  checkpoint: {checkpoint}
  manifest_sha256: {sha}
target: {{machine: hjbog2, device: mi308x}}
benchmarks: [gsm8k]
eval_image: ""
callback: {{repo: yijuc/Agent_Quant, issue: 42}}
settings: {{questions: 100}}
```
"""


def issue(body: str, number: int = 7, title: str = "[eval] Qwen3 accuracy") -> dict:
    return {"number": number, "title": title, "body": body, "author": "someone"}


def block(**kw) -> str:
    values = {"kind": "quantized_checkpoint", "rev": REVISION, "checkpoint": CHECKPOINT, "sha": "a" * 64}
    values.update(kw)
    return BLOCK.format(**values)


class GeneratedFilesTest(unittest.TestCase):
    def test_the_generated_form_and_template_are_up_to_date(self):
        self.assertEqual(intake.stale(), [])

    def test_the_form_asks_four_things_and_offers_the_machines_with_run_settings(self):
        form = yamlio.load(REPO_ROOT / ".github/ISSUE_TEMPLATE/eval.yml")
        inputs = [b for b in form["body"] if b["type"] != "markdown"]
        self.assertEqual([b["id"] for b in inputs], ["model", "checkpoint", "machine", "benchmarks"])
        machine = next(b for b in inputs if b["id"] == "machine")
        self.assertEqual(machine["attributes"]["options"], ["hjbog1", "hjbog2"])

    def test_a_changed_default_makes_the_form_stale(self):
        class Scratch(ScratchRepo):
            def runTest(self):
                pass

        case = Scratch()
        case.setUp()
        try:
            case.edit_yaml("intake/defaults.yml", lambda d: d["request"].update(questions=300))
            self.assertEqual(intake.stale(case.root), [".github/ISSUE_TEMPLATE/eval.yml"])
            case_code, out, _ = run_cli("intake", "generate", "--check", root=case.root)
            self.assertEqual(case_code, 1)
        finally:
            case.tearDown()


class RequestTest(unittest.TestCase):
    def test_a_short_form_takes_everything_else_from_the_defaults(self):
        req, problems, info = intake.request(issue(FORM.format(checkpoint=CHECKPOINT)))
        self.assertEqual((problems, info["shape"], req["origin"]), ([], "form", "form"))
        defaults = intake.load_defaults()
        for name in ("tp", "questions", "shots", "parallel", "max_new_tokens"):
            self.assertEqual(req[name], defaults[name])
        self.assertEqual((req["model"], req["machine"], req["benchmarks"]), ("Qwen/Qwen3-0.6B", "hjbog2", ["gsm8k"]))

    def test_an_empty_checkpoint_is_the_source_model(self):
        req, problems, _ = intake.request(issue(FORM.format(checkpoint="_No response_")))
        self.assertEqual((problems, req["checkpoint"]), ([], ""))

    def test_the_form_refuses_a_machine_without_run_settings_and_a_path_outside_source_dirs(self):
        body = FORM.format(checkpoint="/home/x/model").replace("hjbog2", "node1")
        req, problems, _ = intake.request(issue(body))
        self.assertIsNone(req)
        self.assertIn("Target machine 'node1' must be one of hjbog1, hjbog2", problems)

        req, problems, _ = intake.request(issue(FORM.format(checkpoint="/home/x/model")))
        self.assertTrue(any("source_dirs" in p for p in problems))

    def test_the_block_is_the_full_request_and_its_settings_override_the_defaults(self):
        req, problems, info = intake.request(issue(block(), number=11))
        self.assertEqual((problems, info["shape"], req["origin"]), ([], "block", "quant"))
        self.assertEqual((req["questions"], req["tp"]), (100, intake.load_defaults()["tp"]))
        self.assertEqual(req["requested_by"], {"repo": "yijuc/Agent_Quant", "issue": 42, "plan": "42-2", "plan_hash": "5f3a9c1e2b7d"})
        self.assertEqual(req["callback"], {"repo": "yijuc/Agent_Quant", "issue": 42})

    def test_a_source_model_block_tests_the_source_at_its_path(self):
        req, problems, _ = intake.request(issue(block(kind="source_model", checkpoint="/dev/shm/models/Qwen3-0.6B")))
        self.assertEqual((problems, req["checkpoint"], req["source_path"]), ([], "", "/dev/shm/models/Qwen3-0.6B"))

    def test_the_block_is_checked_field_by_field(self):
        for change, expect in (({"sha": "zz"}, "manifest_sha256"), ({"checkpoint": "/etc/passwd"}, "source_dirs"),
                               ({"rev": "main"}, "model_revision")):
            req, problems, _ = intake.request(issue(block(**change)))
            self.assertIsNone(req)
            self.assertTrue(any(expect in p for p in problems), problems)
        req, problems, _ = intake.request(issue(block().replace("version: 1", "version: 2")))
        self.assertIn("version must be 1", problems[0])

    def test_text_around_the_block_is_data_and_the_last_block_wins(self):
        body = "```aeval-request\nversion: 9\n```\n" + block()
        req, problems, _ = intake.request(issue(body))
        self.assertEqual(problems, [])
        self.assertEqual(req["requested_by"]["issue"], 42)
        req, problems, _ = intake.request(issue("```aeval-request\n- not: [a mapping\n```"))
        self.assertIsNone(req)
        self.assertIn("not valid YAML", problems[0])

    def test_the_title_prefix_is_required(self):
        req, problems, _ = intake.request(issue(FORM.format(checkpoint=""), title="Qwen3 accuracy"))
        self.assertIsNone(req)
        self.assertIn("[eval]", problems[0])


class JobTest(unittest.TestCase):
    """`intake generate` turns an issue into an eval job."""

    def make(self, body: str, number: int, *extra: str) -> tuple[int, str, Path]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        (out / "issue.md").write_text(body, encoding="utf-8")
        (out / "revisions.yml").write_text(f"Qwen/Qwen3-0.6B: {REVISION}\n", encoding="utf-8")
        code, text, err = run_cli("intake", "generate", "--body", str(out / "issue.md"), "--number", str(number),
                                  "--revisions", str(out / "revisions.yml"), "--offline", "--out", str(out / "job"), *extra)
        self.assertEqual(code, 0, err)
        return code, text, out / "job"

    def test_a_short_human_issue_becomes_a_job_with_the_four_steps(self):
        _, text, job_dir = self.make(FORM.format(checkpoint=CHECKPOINT), 7)
        job = yamlio.load(job_dir / "job.yml")
        self.assertEqual(job["steps"], ["preflight", "eval", "eval-source", "record"])
        self.assertEqual((job["issue"], job["model"]["revision"], job["target"]["machine"]), (7, REVISION, "hjbog2"))
        self.assertEqual((job["eval"]["questions"], job["eval"]["shots"], job["target"]["tp"]), (200, 5, 1))
        self.assertEqual(job["paths"]["checkpoint_path"], CHECKPOINT)
        self.assertIsNone(job["requested_by"]["repo"])
        self.assertIn("no baseline matches", text)
        for name in ("job.yml", "plan.yml", "env.sh", "run.sh"):
            self.assertTrue((job_dir / name).is_file(), name)

    def test_a_quant_block_becomes_a_job_that_keeps_who_asked(self):
        _, _, job_dir = self.make(block(), 11)
        job = yamlio.load(job_dir / "job.yml")
        self.assertEqual(job["requested_by"]["plan"], "42-2")
        self.assertEqual(job["callback"], {"repo": "yijuc/Agent_Quant", "issue": 42})
        self.assertEqual(job["subject"]["manifest_sha256"], "a" * 64)
        self.assertEqual(job["eval"]["questions"], 100)

    def test_the_plan_hash_does_not_change_with_the_date_and_does_with_the_request(self):
        _, _, a = self.make(FORM.format(checkpoint=CHECKPOINT), 7)
        _, _, b = self.make(FORM.format(checkpoint=CHECKPOINT), 7)
        _, _, c = self.make(FORM.format(checkpoint=CHECKPOINT).replace("hjbog2", "hjbog1"), 7)
        self.assertEqual(yamlio.load(a / "job.yml")["plan_hash"], yamlio.load(b / "job.yml")["plan_hash"])
        self.assertNotEqual(yamlio.load(a / "job.yml")["plan_hash"], yamlio.load(c / "job.yml")["plan_hash"])

    def test_the_env_file_holds_the_job_and_the_lock_for_the_gpus_it_uses(self):
        _, _, job_dir = self.make(FORM.format(checkpoint=CHECKPOINT), 7)
        env = (job_dir / "env.sh").read_text(encoding="utf-8")
        for line in ("export TP=1", "export GPUS=0", "export LOCK_GPUS=0", "export LOCK_REPO=yijuc/Agent_Eval",
                     "export CHECKPOINT_PATH=" + CHECKPOINT, "export SOURCE_EVAL=1"):
            self.assertIn(line, env)
        self.assertIn(generate.hashlib.sha256((REPO_ROOT / "gpu" / "aq-gpu-lock").read_bytes()).hexdigest(), env)
        run = (job_dir / "run.sh").read_text(encoding="utf-8")
        self.assertIn("--held", run)

    def test_a_matching_baseline_means_no_source_step(self):
        class Scratch(ScratchRepo):
            def runTest(self):
                pass

        case = Scratch()
        case.setUp()
        self.addCleanup(case.tearDown)
        database = dbm.load(case.root)
        fp = bl.fingerprint("gsm8k", "Qwen/Qwen3-0.6B", REVISION, "gfx942", "e4m3fnuz",
                            hostmod.load(case.root)["machines"]["hjbog2"]["eval_images"][0], "0.5.6")
        rows = [{"id": f"test-{i:04d}", "correct": i % 2 == 0, "score": 1.0 if i % 2 == 0 else 0.0, "truncated": False}
                for i in range(200)]
        record, data = bl.new_record(fp, {"rows": rows}, "2026-12-20", "2026-12-20",
                                     {"id": "t", "kind": "measurement", "ref": "test", "date": "2026-12-20"}, {"tp": 1})
        case.write_yaml(f"db/baselines/{record['id']}.yml", record)
        (case.root / "db" / "baselines" / record["items"]["file"]).write_bytes(data)
        self.assertEqual(dbm.check(case.root), [])
        issue_file = case.root / "issue.md"
        issue_file.write_text(FORM.format(checkpoint=CHECKPOINT), encoding="utf-8")
        (case.root / "rev.yml").write_text(f"Qwen/Qwen3-0.6B: {REVISION}\n", encoding="utf-8")
        code, text, err = run_cli("intake", "generate", "--body", str(issue_file), "--number", "7", "--revisions",
                                  str(case.root / "rev.yml"), "--offline", "--out", str(case.root / "job"), root=case.root)
        self.assertEqual(code, 0, err)
        job = yamlio.load(case.root / "job" / "job.yml")
        self.assertEqual(job["steps"], ["preflight", "eval", "record"])
        self.assertIn(f"baseline `{record['id']}` matches", text)


if __name__ == "__main__":
    unittest.main()
